#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Single radial bubble: plan, preparation, native integration and evidence.

The state is nondimensionalized with inertial scales and integrated in a single
pass with `solver.solve_differential`. Terminal guards are native
`HybridGuardPlan` events and piecewise interface regime switches (Marmottant)
are non-terminal `HybridEventPlan` transitions localized by TOMS748 root
finding with exact implicit event-time differentiation.
"""

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import fixed_field
from ..nonlinear import NonlinearTermination, TOMS748
from ..solver import (
    AbstractTemporalAdjoint,
    AbstractTemporalSolver,
    DifferentialEvent,
    DifferentialEventCondition,
    DifferentialProblem,
    DifferentialSolution,
    ForwardModeAdjoint,
    HybridEventPlan,
    HybridEventTape,
    HybridGuardPlan,
    Kvaerno5,
    OnlineBinomialAdjoint,
    solve_differential,
    TemporalStatus,
    Tsit5,
)
from ..typing import checked, parse
from ._contracts import AbstractBubblePressureDrive, BubbleScales
from ._events import BubbleEventPolicy, BubbleRegimeTape
from ._gas import sphere_volume
from ._radial import BubbleEquilibrium, BubbleState, RadialBubbleModel, RadialBubbleRates
from ._status import bubble_status_successful, BubbleDynamicsStatus, BubbleEventKind
from ._validity import BubbleValidityEvidence, BubbleValidityPolicy, neglected_terms


SingleBubbleIntegrator: TypeAlias = Literal["auto", "explicit", "stiff"]
ResolvedBubbleIntegrator: TypeAlias = Literal["explicit", "stiff"]
BubbleDifferentiation: TypeAlias = Literal["reverse", "forward"]
_ConditionKind: TypeAlias = Literal[
    "regime",
    "regime_capacity",
    "minimum_radius",
    "hard_core",
    "mach",
    "invalid",
    "support",
]

_KIND_STATUS = (
    BubbleDynamicsStatus.SUCCESS,
    BubbleDynamicsStatus.MINIMUM_RADIUS,
    BubbleDynamicsStatus.HARD_CORE,
    BubbleDynamicsStatus.MACH_LIMIT,
    BubbleDynamicsStatus.INVALID_STATE,
    BubbleDynamicsStatus.SUPPORT_EXIT,
    BubbleDynamicsStatus.SUCCESS,
    BubbleDynamicsStatus.DISSOLVED,
)


def _resolve_integrator(
    integrator: SingleBubbleIntegrator, model: RadialBubbleModel, /
) -> ResolvedBubbleIntegrator:
    match integrator:
        case "auto":
            return "stiff" if model.requires_stiff_integration else "explicit"
        case "explicit":
            return "explicit"
        case "stiff":
            return "stiff"
        case _:
            assert_never(integrator)


def _validated_save_times(save_times: ArrayLike, /) -> np.ndarray:
    times = np.asarray(save_times, dtype=np.float64)
    if times.ndim != 1 or times.shape[0] == 0:
        raise ValueError("save_times must be a non-empty rank-1 array.")
    if not np.all(np.isfinite(times)) or times[0] < 0.0 or times[-1] <= 0.0:
        raise ValueError("save_times must be finite, nonnegative and end after t = 0.")
    if times.shape[0] > 1 and not np.all(np.diff(times) > 0.0):
        raise ValueError("save_times must be strictly increasing.")
    return times


def _positive_float(value: float, name: str, /) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return number


class SingleBubblePlan(StrictModule):
    """Static structure, save schedule, tolerances and event policy of one solve.

    `save_times` are absolute times in seconds measured from the initial state
    at `t = 0`; the solve ends at the last save time. `integrator="auto"` selects
    the stiff implicit route (Kvaerno5) when a composed law declares stiff
    internal dynamics and Tsit5 otherwise. The model and drive carry the
    trainable coefficients; replace them with `eqx.tree_at` to differentiate.
    `differentiation="reverse"` (online binomial checkpointing) supports
    gradients and VJPs; `"forward"` supports JVPs and `jax.linearize`.
    """

    model: RadialBubbleModel
    drive: AbstractBubblePressureDrive
    save_times: Array = fixed_field()
    events: BubbleEventPolicy
    validity: BubbleValidityPolicy
    integrator: ResolvedBubbleIntegrator = eqx.field(static=True)
    differentiation: BubbleDifferentiation = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: RadialBubbleModel,
        drive: AbstractBubblePressureDrive,
        save_times: ArrayLike,
        /,
        *,
        integrator: SingleBubbleIntegrator = "auto",
        differentiation: BubbleDifferentiation = "reverse",
        relative_tolerance: float = 1.0e-8,
        absolute_tolerance: float = 1.0e-10,
        maximum_steps: int = 16384,
        events: BubbleEventPolicy | None = None,
        validity: BubbleValidityPolicy | None = None,
    ) -> None:
        times = _validated_save_times(save_times)
        selected = parse(integrator, SingleBubbleIntegrator, "integrator")
        policy = BubbleEventPolicy() if events is None else events
        if not isinstance(policy, BubbleEventPolicy):
            raise TypeError("events must be a BubbleEventPolicy or None.")
        support = BubbleValidityPolicy() if validity is None else validity
        if not isinstance(support, BubbleValidityPolicy):
            raise TypeError("validity must be a BubbleValidityPolicy or None.")
        rtol = _positive_float(relative_tolerance, "relative_tolerance")
        atol = _positive_float(absolute_tolerance, "absolute_tolerance")
        steps = int(maximum_steps)
        if steps <= 0:
            raise ValueError("maximum_steps must be positive.")
        resolved = _resolve_integrator(selected, model)
        mode = parse(differentiation, BubbleDifferentiation, "differentiation")
        self.model = model
        self.drive = drive
        self.save_times = jnp.asarray(times, dtype=jnp.float64)
        self.events = policy
        self.validity = support
        self.integrator = resolved
        self.differentiation = mode
        self.relative_tolerance = rtol
        self.absolute_tolerance = atol
        self.maximum_steps = steps
        self.plan_id = canonical_fingerprint(
            {
                "kind": "single-bubble-plan",
                "model": model.model_id,
                "drive": drive.drive_id,
                "save_times": times,
                "integrator": resolved,
                "differentiation": mode,
                "relative_tolerance": rtol,
                "absolute_tolerance": atol,
                "maximum_steps": steps,
                "events": policy.policy_id,
                "validity": support.policy_id,
            }
        )

    def prepare(
        self,
        equilibrium_radius: ArrayLike,
        /,
        *,
        initial_radius: ArrayLike | None = None,
        initial_wall_velocity: ArrayLike = 0.0,
    ) -> PreparedSingleBubble:
        """Equilibrium, initial state and nondimensional scales.

        The gas content is fixed by the Laplace balance at `equilibrium_radius`.
        With `initial_radius` the bubble starts displaced from equilibrium with
        the same gas state (polytropic laws follow their adiabat; caloric laws
        keep the ambient temperature).
        """
        model = self.model
        equilibrium = model.equilibrium(equilibrium_radius)
        radius = (
            equilibrium.state.radius
            if initial_radius is None
            else jnp.asarray(initial_radius, dtype=jnp.float64)
        )
        velocity = jnp.asarray(initial_wall_velocity, dtype=jnp.float64)
        state = BubbleState(
            radius,
            velocity,
            equilibrium.state.gas,
            equilibrium.state.liquid,
            equilibrium.state.interface,
        )
        regime = model.interface.initial_regime(radius, equilibrium.state.interface)
        scales = model.characteristic_scales(
            equilibrium, self.drive.characteristic_pressure(), velocity
        )
        state_scale = model.state_scale(equilibrium.state.gas, scales)
        initial_wall = model.wall_pressure(
            state, regime, jnp.zeros_like(radius), self.drive
        )
        admissible = (
            equilibrium.admissible
            & initial_wall.admissible
            & (radius > 0.0)
            & jnp.isfinite(velocity)
            & (scales.pressure > 0.0)
        )
        return PreparedSingleBubble(
            self, equilibrium, state, regime, scales, state_scale, admissible
        )


class PreparedSingleBubble(StrictModule):
    """Equilibrium, initial state, scales and admissibility of one solve."""

    plan: SingleBubblePlan
    equilibrium: BubbleEquilibrium
    initial_state: BubbleState
    initial_regime: Array
    scales: BubbleScales
    state_scale: BubbleState
    admissible: Array

    def parameter_id(self) -> str:
        """Host fingerprint of every dynamic model and drive coefficient.

        This is an explicit host boundary; call it outside traced code.
        """
        leaves = jax.tree.leaves(
            eqx.filter((self.plan.model, self.plan.drive), eqx.is_array)
        )
        return canonical_fingerprint(
            {
                "kind": "single-bubble-parameters",
                "plan": self.plan.plan_id,
                "leaves": [np.asarray(leaf) for leaf in leaves],
            }
        )


class SingleBubbleTrajectory(StrictModule):
    """Requested saved trajectory; entries at unreached save times are NaN."""

    times: Array
    radius: Array
    wall_velocity: Array
    acceleration: Array
    gas_pressure: Array
    gas_temperature: Array
    wall_pressure: Array
    far_field_pressure: Array
    surface_tension: Array
    regime: Array
    states: BubbleState
    valid: Array


class BubbleDynamicsEvidence(StrictModule):
    """Solver work, events, energy ledger, validity and derivative evidence.

    `work_residual = ΔK − W` compares the liquid kinetic energy change
    `K = 2πρR³Ṙ²` with the integrated wall work `W = ∫ 4πR²Ṙ (p_L − p_∞) dt`.
    It is an exact identity of Rayleigh–Plesset (`work_identity_exact`), so it
    measures the time-integration error there; for the compressible equations
    `−work_residual` is the energy radiated acoustically.
    """

    solver_successful: Array
    accepted_steps: Array
    rejected_steps: Array
    segment_count: Array
    event_kind: Array
    event_time: Array
    regime_tape: BubbleRegimeTape
    wall_work: Array
    kinetic_energy_change: Array
    work_residual: Array
    dissipated_energy: Array
    gas_heat: Array
    min_inertia_fraction: Array
    validity: BubbleValidityEvidence
    derivative_available: Array
    work_identity_exact: bool = eqx.field(static=True)
    integrator: ResolvedBubbleIntegrator = eqx.field(static=True)
    equation: str = eqx.field(static=True)


class SingleBubbleResult(StrictModule):
    """Trajectory, exact terminal state, status and evidence of one solve."""

    trajectory: SingleBubbleTrajectory
    terminal_state: BubbleState
    terminal_time: Array
    terminal_regime: Array
    status: Array
    evidence: BubbleDynamicsEvidence
    plan_id: str = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        """Whether the solve reached a physical endpoint without refusal."""
        return bubble_status_successful(self.status) & self.evidence.solver_successful

    @property
    def completed(self) -> Array:
        """Whether the solve reached the final save time."""
        return self.status == int(BubbleDynamicsStatus.SUCCESS)

    def realization_id(self) -> str:
        """Host fingerprint of the computed realization (explicit host boundary)."""
        return canonical_fingerprint(
            {
                "kind": "single-bubble-realization",
                "plan": self.plan_id,
                "model": self.model_id,
                "status": int(self.status),
                "terminal_time": np.asarray(self.terminal_time),
                "radius": np.asarray(self.trajectory.radius),
                "wall_velocity": np.asarray(self.trajectory.wall_velocity),
            }
        )


@final
class _SolveOutcome(StrictModule):
    time: Array
    state: Array
    status: Array
    event_kind: Array
    tape: BubbleRegimeTape
    saved: Array
    saved_valid: Array
    accepted: Array
    rejected: Array
    segments: Array
    solver_ok: Array


@final
class _SolveContext(StrictModule):
    """Nondimensional maps shared by the vector field, events and evidence."""

    prepared: PreparedSingleBubble
    template: tuple[BubbleState, Array]
    has_regimes: bool = eqx.field(static=True)

    def split(self, flat: Array, /) -> tuple[Array, Array]:
        if self.has_regimes:
            return flat[:-2], jnp.rint(jax.lax.stop_gradient(flat[-1])).astype(jnp.int32)
        return flat, self.prepared.initial_regime.astype(jnp.int32)

    def physical(self, flat: Array, /) -> tuple[BubbleState, Array]:
        body, _ = self.split(flat)
        _, unravel = ravel_pytree(self.template)
        scaled, ledger = unravel(body)
        state = jax.tree.map(jnp.multiply, scaled, self.prepared.state_scale)
        return state, ledger * self.prepared.scales.energy

    def rates(self, time: Array, flat: Array, /) -> RadialBubbleRates:
        state, _ = self.physical(flat)
        _, regime = self.split(flat)
        prepared = self.prepared
        return prepared.plan.model.rates(
            state, regime, time * prepared.scales.time, prepared.plan.drive
        )

    def vector_field(self, time: Array, flat: Array, args: None, /) -> Array:
        del args
        rates = self.rates(time, flat)
        scales = self.prepared.scales
        derivative = jax.tree.map(
            lambda rate, scale: rate * scales.time / scale,
            rates.derivative,
            self.prepared.state_scale,
        )
        ledger = (
            jnp.stack((rates.wall_work_rate, rates.dissipation_rate, rates.gas_heat_rate))
            * scales.time
            / scales.energy
        )
        body = ravel_pytree((derivative, ledger))[0]
        if self.has_regimes:
            return jnp.concatenate((body, jnp.zeros((2,), dtype=body.dtype)))
        return body


@final
class _BubbleEventCondition(StrictModule):
    """One native hybrid guard on the nondimensional flat bubble state."""

    context: _SolveContext
    kind: _ConditionKind = eqx.field(static=True)
    guard: int = eqx.field(static=True)

    def __call__(self, t: Array, y: Array, args: None) -> Array:
        del args
        prepared = self.context.prepared
        plan = prepared.plan
        model = plan.model
        policy = plan.events
        state, _ = self.context.physical(y)
        _, regime = self.context.split(y)
        match self.kind:
            case "regime" | "regime_capacity":
                guards = model.interface.regime_guards(
                    state.radius, state.interface, regime
                )
                count = jax.lax.stop_gradient(y[-2])
                at_capacity = count >= policy.regime_capacity
                active = at_capacity if self.kind == "regime_capacity" else ~at_capacity
                margin = guards[self.guard] + policy.regime_hysteresis
                return jnp.where(active, margin, jnp.ones_like(margin))
            case "minimum_radius":
                if policy.minimum_radius_ratio is None:
                    raise ValueError(
                        "Minimum-radius event requires minimum_radius_ratio."
                    )
                ratio = state.radius / prepared.equilibrium.state.radius
                return ratio - policy.minimum_radius_ratio
            case "hard_core":
                gas = model.gas.evaluate(
                    sphere_volume(state.radius),
                    4.0 * jnp.pi * state.radius**2 * state.wall_velocity,
                    state.gas,
                    model.environment,
                )
                return gas.hard_core_margin - policy.hard_core_margin
            case "mach":
                if policy.mach_limit is None:
                    raise ValueError("Mach event requires mach_limit.")
                rates = self.context.rates(t, y)
                return (
                    1.0
                    - (state.wall_velocity / (policy.mach_limit * rates.wall_sound_speed))
                    ** 2
                )
            case "invalid":
                wall = model.wall_pressure(
                    state, regime, t * prepared.scales.time, plan.drive
                )
                return ~wall.admissible
            case "support":
                wall = model.wall_pressure(
                    state, regime, t * prepared.scales.time, plan.drive
                )
                return ~wall.drive.in_support
            case _:
                assert_never(self.kind)


@final
class _BubbleRegimeReset(StrictModule):
    """Non-terminal hybrid reset advancing the piecewise interface regime."""

    context: _SolveContext
    guard: int = eqx.field(static=True)

    def __call__(self, t: Array, y: Array, args: None) -> Array:
        del t, args
        state, _ = self.context.physical(y)
        _, regime = self.context.split(y)
        next_regime = self.context.prepared.plan.model.interface.regime_after_crossing(
            state.radius,
            state.wall_velocity,
            state.interface,
            regime,
            jnp.asarray(self.guard, dtype=jnp.int32),
        )
        return y.at[-2].add(1.0).at[-1].set(next_regime.astype(y.dtype))


def _bubble_event(context: _SolveContext, /) -> tuple[DifferentialEvent, tuple[int, ...]]:
    plan = context.prepared.plan
    policy = plan.events
    guard_count = plan.model.interface.guard_count
    tolerance = policy.event_tolerance
    grazing = min(1.0e-8, policy.transversality_tolerance)
    conditions: list[DifferentialEventCondition] = []
    for guard in range(guard_count):
        guard_plan = HybridGuardPlan(
            _BubbleEventCondition(context, "regime", guard),
            direction=-1,
            terminal=False,
            guard_id=f"{plan.plan_id}:regime-{guard}",
        )
        hybrid_plan = HybridEventPlan(
            guard_plan,
            _BubbleRegimeReset(context, guard),
            context.vector_field,
            context.vector_field,
            grazing_tolerance=grazing,
            event_tolerance=tolerance,
            dense_diagnostics=False,
            plan_id=f"{plan.plan_id}:regime-hybrid-{guard}",
        )
        conditions.append(
            DifferentialEventCondition.from_guard_plan(
                guard_plan, hybrid_plan=hybrid_plan
            )
        )
    for guard in range(guard_count):
        conditions.append(
            DifferentialEventCondition(
                _BubbleEventCondition(context, "regime_capacity", guard),
                direction=-1,
                terminal=True,
                condition_id=f"{plan.plan_id}:regime-capacity-{guard}",
            )
        )
    terminal_entries: list[tuple[_ConditionKind, int, BubbleEventKind]] = []
    if policy.minimum_radius_ratio is not None:
        terminal_entries.append(("minimum_radius", -1, BubbleEventKind.MINIMUM_RADIUS))
    terminal_entries.append(("hard_core", -1, BubbleEventKind.HARD_CORE))
    if policy.mach_limit is not None:
        terminal_entries.append(("mach", -1, BubbleEventKind.MACH_LIMIT))
    terminal_entries.append(("invalid", 1, BubbleEventKind.INVALID_STATE))
    terminal_entries.append(("support", 1, BubbleEventKind.SUPPORT_EXIT))
    for kind, direction, _ in terminal_entries:
        guard_plan = HybridGuardPlan(
            _BubbleEventCondition(context, kind, 0),
            direction=direction,
            terminal=True,
            guard_id=f"{plan.plan_id}:{kind}",
        )
        conditions.append(DifferentialEventCondition.from_guard_plan(guard_plan))
    step_tol = min(1.0e-15, tolerance)
    event = DifferentialEvent(
        tuple(conditions),
        root_method=TOMS748(),
        root_termination=NonlinearTermination(
            absolute_residual=tolerance,
            relative_residual=tolerance,
            absolute_step=step_tol,
            relative_step=step_tol,
            maximum_steps=100,
        ),
        grazing_tolerance=grazing,
        # Reserve one slot for the terminal event without charging it to the regime budget.
        maximum_events=policy.regime_capacity + 1 if guard_count > 0 else 1,
    )
    terminal_kinds = (int(BubbleEventKind.REGIME_TRANSITION),) * guard_count + tuple(
        int(event_kind) for _, _, event_kind in terminal_entries
    )
    return event, terminal_kinds


def _native_solver(
    integrator: ResolvedBubbleIntegrator, rtol: float, atol: float, /
) -> AbstractTemporalSolver:
    match integrator:
        case "explicit":
            return Tsit5()
        case "stiff":
            return Kvaerno5(rtol=rtol, atol=atol)
        case _:
            assert_never(integrator)


def _native_adjoint(mode: BubbleDifferentiation, /) -> AbstractTemporalAdjoint:
    match mode:
        case "reverse":
            return OnlineBinomialAdjoint()
        case "forward":
            return ForwardModeAdjoint()
        case _:
            assert_never(mode)


def _empty_regime_tape(initial_regime: Array, capacity: int, /) -> BubbleRegimeTape:
    regime = initial_regime.astype(jnp.int32)
    return BubbleRegimeTape(
        jnp.zeros((capacity,), dtype=jnp.float64),
        jnp.full((capacity,), regime, dtype=jnp.int32),
        jnp.full((capacity,), regime, dtype=jnp.int32),
        jnp.zeros((capacity,), dtype=jnp.int32),
        jnp.zeros((capacity,), dtype=jnp.float64),
        jnp.zeros((capacity,), dtype=jnp.float64),
        jnp.zeros((capacity,), dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False, dtype=jnp.bool_),
    )


def _regime_tape(
    context: _SolveContext,
    solution: DifferentialSolution,
    initial_flat: Array,
    cap_exceeded: Array,
    /,
) -> BubbleRegimeTape:
    prepared = context.prepared
    if not context.has_regimes:
        return _empty_regime_tape(prepared.initial_regime, 0)
    raw = solution.stats.get("event_tape")
    if not isinstance(raw, HybridEventTape):
        raise TypeError("Piecewise interface solve requires a native HybridEventTape.")
    guard_count = prepared.plan.model.interface.guard_count
    initial_regime = prepared.initial_regime.astype(jnp.int32)
    capacity = prepared.plan.events.regime_capacity
    indices = raw.event_indices[:capacity]
    states_before = raw.states_before[:capacity]
    states_after = raw.states_after[:capacity]
    active = raw.active[:capacity] & (indices >= 0) & (indices < guard_count)
    safe_before = jnp.where(active[:, None], states_before, initial_flat[None, :])
    before_states, _ = jax.vmap(context.physical)(safe_before)
    zero_f = jnp.asarray(0.0, dtype=jnp.float64)
    return BubbleRegimeTape(
        jnp.where(active, raw.event_times[:capacity] * prepared.scales.time, zero_f),
        jnp.where(
            active, jnp.rint(states_before[:, -1]).astype(jnp.int32), initial_regime
        ),
        jnp.where(
            active, jnp.rint(states_after[:, -1]).astype(jnp.int32), initial_regime
        ),
        jnp.where(active, indices, jnp.int32(0)).astype(jnp.int32),
        jnp.where(active, before_states.radius, zero_f),
        jnp.where(
            active,
            jnp.abs(before_states.wall_velocity) / prepared.scales.velocity,
            zero_f,
        ),
        active,
        jnp.sum(active, dtype=jnp.int32),
        cap_exceeded,
    )


def _run_single_pass(
    context: _SolveContext,
    event: DifferentialEvent,
    terminal_kinds: tuple[int, ...],
    save_times: Array,
    flat: Array,
    /,
) -> _SolveOutcome:
    prepared = context.prepared
    plan = prepared.plan
    guard_count = plan.model.interface.guard_count
    problem = DifferentialProblem(
        context.vector_field,
        flat,
        t0=jnp.asarray(0.0, dtype=jnp.float64),
        t1=save_times[-1],
        args=None,
        problem_id=f"{plan.plan_id}:single",
    )
    solution = solve_differential(
        problem,
        save_times=save_times,
        solver=_native_solver(
            plan.integrator, plan.relative_tolerance, plan.absolute_tolerance
        ),
        adjoint=_native_adjoint(plan.differentiation),
        event=event,
        rtol=plan.relative_tolerance,
        atol=plan.absolute_tolerance,
        dense=False,
        max_steps=plan.maximum_steps,
        throw=False,
        solver_configuration_id=f"{plan.plan_id}:{plan.integrator}",
    )
    backend_status = jnp.asarray(solution.backend_result, dtype=jnp.int32)
    exhausted = backend_status == jnp.int32(TemporalStatus.MAX_STEPS_REACHED)
    failed = ~solution.backend_successful
    mask = jnp.stack(
        tuple(jnp.asarray(value, dtype=jnp.bool_) for value in solution.event_mask)
    )
    terminal_mask = mask[guard_count:]
    terminal_hit = solution.event_terminated & jnp.any(terminal_mask) & (~failed)
    terminal_kind = jnp.where(
        terminal_hit,
        jnp.asarray(terminal_kinds, dtype=jnp.int32)[jnp.argmax(terminal_mask)],
        int(BubbleEventKind.NONE),
    ).astype(jnp.int32)
    cap_exceeded = terminal_kind == int(BubbleEventKind.REGIME_TRANSITION)
    kind_status = jnp.asarray([int(value) for value in _KIND_STATUS], dtype=jnp.int32)[
        terminal_kind
    ]
    status = jnp.where(
        cap_exceeded,
        int(BubbleDynamicsStatus.REGIME_CAPACITY),
        jnp.where(
            failed,
            jnp.where(
                exhausted,
                int(BubbleDynamicsStatus.MAX_STEPS),
                int(BubbleDynamicsStatus.SOLVER_FAILURE),
            ),
            kind_status,
        ),
    ).astype(jnp.int32)
    terminal_ok = solution.terminal_valid & jnp.all(jnp.isfinite(solution.terminal_state))
    end_time = jnp.where(terminal_ok, solution.terminal_time, 0.0)
    end_state = jnp.where(terminal_ok, solution.terminal_state, flat)
    saved_valid = solution.valid
    saved = jnp.where(saved_valid[:, None], solution.states, flat[None, :])
    tape = _regime_tape(context, solution, flat, cap_exceeded)
    return _SolveOutcome(
        end_time,
        end_state,
        status,
        terminal_kind,
        tape,
        saved,
        saved_valid,
        jnp.asarray(solution.stats["num_accepted_steps"], dtype=jnp.int32),
        jnp.asarray(solution.stats["num_rejected_steps"], dtype=jnp.int32),
        tape.count + jnp.int32(1),
        solution.backend_successful,
    )


def _refused_outcome(
    prepared: PreparedSingleBubble, flat: Array, save_count: int, /
) -> _SolveOutcome:
    guard_count = prepared.plan.model.interface.guard_count
    capacity = prepared.plan.events.regime_capacity if guard_count > 0 else 0
    zero_int = jnp.asarray(0, dtype=jnp.int32)
    regime = prepared.initial_regime.astype(jnp.int32)
    return _SolveOutcome(
        jnp.asarray(0.0, dtype=jnp.float64),
        flat,
        jnp.asarray(int(BubbleDynamicsStatus.INVALID_EQUILIBRIUM), dtype=jnp.int32),
        jnp.asarray(int(BubbleEventKind.NONE), dtype=jnp.int32),
        _empty_regime_tape(regime, capacity),
        jnp.broadcast_to(flat, (save_count, flat.shape[0])),
        jnp.zeros((save_count,), dtype=jnp.bool_),
        zero_int,
        zero_int,
        zero_int,
        jnp.asarray(True),
    )


def _integrate(prepared: PreparedSingleBubble, /) -> tuple[_SolveContext, _SolveOutcome]:
    plan = prepared.plan
    has_regimes = plan.model.interface.guard_count > 0
    initial_scaled = (
        jax.tree.map(jnp.divide, prepared.initial_state, prepared.state_scale),
        jnp.zeros((3,), dtype=jnp.float64),
    )
    body, _ = ravel_pytree(initial_scaled)
    flat = (
        jnp.concatenate(
            (
                body,
                jnp.stack(
                    (
                        jnp.zeros((), body.dtype),
                        prepared.initial_regime.astype(body.dtype),
                    )
                ),
            )
        )
        if has_regimes
        else body
    )
    context = _SolveContext(prepared, initial_scaled, has_regimes=has_regimes)
    event, terminal_kinds = _bubble_event(context)
    safe_time_scale = jnp.where(prepared.admissible, prepared.scales.time, 1.0)
    save_times = plan.save_times / safe_time_scale
    outcome = jax.lax.cond(
        prepared.admissible,
        lambda value: _run_single_pass(context, event, terminal_kinds, save_times, value),
        lambda value: _refused_outcome(prepared, value, save_times.shape[0]),
        flat,
    )
    return context, outcome


def _masked(values: Array, valid: Array, /) -> Array:
    shape = valid.shape + (1,) * (values.ndim - valid.ndim)
    return jnp.where(valid.reshape(shape), values, jnp.nan)


def _masked_extreme(values: Array, valid: Array, *, maximum: bool) -> Array:
    if maximum:
        return jnp.max(jnp.where(valid, values, -jnp.inf))
    return jnp.min(jnp.where(valid, values, jnp.inf))


def _validity_evidence(
    plan: SingleBubblePlan,
    equilibrium_radius: Array,
    states: BubbleState,
    rates: RadialBubbleRates,
    valid: Array,
    /,
) -> BubbleValidityEvidence:
    policy = plan.validity
    wall = rates.wall
    radius = states.radius
    mach = jnp.abs(states.wall_velocity) / rates.wall_sound_speed
    ambient = plan.model.environment.ambient_pressure
    laplace = jnp.where(
        ambient > 0.0,
        wall.interface.capillary_pressure / jnp.where(ambient > 0.0, ambient, 1.0),
        jnp.inf,
    )
    knudsen = policy.knudsen_number(wall.gas.temperature, wall.gas.pressure, radius)
    tolman = policy.tolman_ratio(radius)
    max_mach = _masked_extreme(mach, valid, maximum=True)
    max_knudsen = (
        None if knudsen is None else _masked_extreme(knudsen, valid, maximum=True)
    )
    max_tolman = None if tolman is None else _masked_extreme(tolman, valid, maximum=True)
    within = max_mach <= policy.mach_limit
    if max_knudsen is not None:
        within = within & (max_knudsen <= policy.knudsen_limit)
    if max_tolman is not None:
        within = within & (max_tolman <= policy.tolman_ratio_limit)
    return BubbleValidityEvidence(
        max_mach,
        _masked_extreme(wall.wall_pressure, valid, maximum=True),
        _masked_extreme(radius / equilibrium_radius, valid, maximum=False),
        _masked_extreme(radius / equilibrium_radius, valid, maximum=True),
        _masked_extreme(wall.gas.temperature, valid, maximum=True),
        _masked_extreme(wall.gas.hard_core_margin, valid, maximum=False),
        _masked_extreme(laplace, valid, maximum=True),
        max_knudsen,
        max_tolman,
        within,
        neglected_terms=neglected_terms(plan.model.equation),
    )


@eqx.filter_jit
def solve_single_bubble(prepared: PreparedSingleBubble, /) -> SingleBubbleResult:
    """Integrate one prepared bubble and return its trajectory and evidence."""
    if not isinstance(prepared, PreparedSingleBubble):
        raise TypeError("prepared must be a PreparedSingleBubble.")
    # Nondimensionalization scales are a coordinate preconditioning choice; the
    # physical trajectory is invariant to them, so freezing their tangents avoids
    # spurious parameter dependence on the nondimensional end time across events.
    prepared = eqx.tree_at(
        lambda current: (current.scales, current.state_scale),
        prepared,
        (
            jax.lax.stop_gradient(prepared.scales),
            jax.lax.stop_gradient(prepared.state_scale),
        ),
    )
    plan = prepared.plan
    model = plan.model
    context, final = _integrate(prepared)
    rows = jnp.concatenate((final.saved, final.state[None]), axis=0)
    row_regimes = jax.vmap(lambda row: context.split(row)[1])(rows)
    terminal_time = final.time * prepared.scales.time
    row_times = jnp.concatenate((plan.save_times, terminal_time[None]))
    row_valid = jnp.concatenate((final.saved_valid, jnp.asarray([True])))
    states, ledgers = jax.vmap(context.physical)(rows)
    rates = jax.vmap(
        lambda state, regime, time: model.rates(state, regime, time, plan.drive)
    )(states, row_regimes, row_times)
    count = plan.save_times.shape[0]
    saved_valid = row_valid[:count]
    saved_states = jax.tree.map(lambda leaf: _masked(leaf[:count], saved_valid), states)
    trajectory = SingleBubbleTrajectory(
        plan.save_times,
        saved_states.radius,
        saved_states.wall_velocity,
        _masked(rates.acceleration[:count], saved_valid),
        _masked(rates.wall.gas.pressure[:count], saved_valid),
        _masked(rates.wall.gas.temperature[:count], saved_valid),
        _masked(rates.wall.wall_pressure[:count], saved_valid),
        _masked(rates.wall.far_field_pressure[:count], saved_valid),
        _masked(rates.wall.interface.surface_tension[:count], saved_valid),
        jnp.where(saved_valid, row_regimes[:count], -1).astype(jnp.int32),
        saved_states,
        saved_valid,
    )
    terminal_state = jax.tree.map(lambda leaf: leaf[-1], states)
    terminal_ledger = ledgers[-1]
    density = model.far_field_density()
    kinetic = 2.0 * jnp.pi * density * states.radius**3 * states.wall_velocity**2
    initial_kinetic = (
        2.0
        * jnp.pi
        * density
        * prepared.initial_state.radius**3
        * prepared.initial_state.wall_velocity**2
    )
    kinetic_change = kinetic[-1] - initial_kinetic
    tape = final.tape
    transversal = jnp.all(
        jnp.where(
            tape.active, tape.transversality >= plan.events.transversality_tolerance, True
        )
    )
    validity = _validity_evidence(
        plan, prepared.equilibrium.state.radius, states, rates, row_valid
    )
    successful = bubble_status_successful(final.status) & final.solver_ok
    evidence = BubbleDynamicsEvidence(
        final.solver_ok,
        final.accepted,
        final.rejected,
        final.segments,
        final.event_kind,
        terminal_time,
        tape,
        terminal_ledger[0],
        kinetic_change,
        kinetic_change - terminal_ledger[0],
        terminal_ledger[1],
        terminal_ledger[2],
        _masked_extreme(rates.inertia_fraction, row_valid, maximum=False),
        validity,
        successful & transversal,
        work_identity_exact=model.equation == "rayleigh_plesset",
        integrator=plan.integrator,
        equation=model.equation,
    )
    return SingleBubbleResult(
        trajectory,
        terminal_state,
        terminal_time,
        row_regimes[-1],
        final.status,
        evidence,
        plan_id=plan.plan_id,
        model_id=model.model_id,
    )


__all__ = [
    "BubbleDifferentiation",
    "BubbleDynamicsEvidence",
    "PreparedSingleBubble",
    "SingleBubbleIntegrator",
    "SingleBubblePlan",
    "SingleBubbleResult",
    "SingleBubbleTrajectory",
    "solve_single_bubble",
]
