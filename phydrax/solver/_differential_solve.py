#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified native differential-equation driver for ODEs, split IMEX, SDEs, and geometric flows."""

from __future__ import annotations

import functools
from collections.abc import Callable
from math import isfinite, prod
from typing import (
    Any,
    assert_never,
    final,
    Literal,
    Protocol,
    runtime_checkable,
    TypeAlias,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.interpreters import ad as jax_ad
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._iteration import (
    bind_iteration_scope,
    finalize_iteration,
    initialize_iteration,
    IterationCapabilities,
    IterationCoordinates,
    IterationEvidence,
    IterationPhase,
    IterationPlan,
    IterationRecord,
    IterationRuntimeState,
    IterationScope,
    update_iteration,
)
from .._numerics._online_checkpoint import unvmap_any, write_once
from .._precision import PrecisionEvidenceEnvelope
from .._strict import StrictModule
from .._temporal_precision import TemporalPrecisionPolicy
from .._tree_math import tree_add, tree_where, validate_inexact_tree
from ..linalg import AbstractRealCoordinateMap
from ..metrix import AbstractStateGeometry
from ..stochastic._brownian_tree import LevyAreaKind
from ..stochastic._wiener import WienerRealization
from ._differential import (
    DifferentialProblem,
    DifferentialSolution,
    DifferentialVectorField,
    WienerTerm,
)
from ._differential_ir import lower_deterministic_problem
from ._geometric import (
    _physical_tangent,
    AbstractGeometricSolver,
    RKMK,
    SeparableHamiltonianVectorField,
    SRKMK,
    StormerVerlet,
)
from ._hybrid_event import HybridEventTape, HybridGuardPlan, HybridReplayPolicy
from ._save_schedule import validate_save_times
from ._split_differential import SplitDifferentialProblem
from ._ssp_runge_kutta import SSPRK33, SSPRK54
from ._state_packing import (
    _PreparedStateAdapter,
    ComplexStatePolicy,
    prepare_state_adapter,
    validate_real_backend_tree,
)
from ._temporal_adjoint import (
    _BacksolvePrimalOutput,
    AbstractTemporalAdjoint,
    AdaptiveStepOutcome,
    backsolve_augmented_rhs,
    BacksolveAdjoint,
    BacksolveSaveRecord,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    ImplicitAdjoint,
    OnlineBinomialAdjoint,
    run_backsolve_adjoint,
    run_forward_mode_loop,
    run_frozen_schedule_replay,
    run_implicit_steady_state,
    run_online_binomial_loop,
    SteadyStatePrimalResult,
)
from ._temporal_controllers import (
    _reset_pid_on_jump,
    AbstractDifferentialStepController,
    ClipStepSizeController,
    ConstantStepSize,
    DynamicBreakpointController,
    PIDController,
    StepAdaptation,
    StepTo,
)
from ._temporal_events import (
    _resolve_initial_events,
    detect_and_resolve_events,
    DifferentialEvent,
    DifferentialEventCondition,
    EventResolution,
    rollback_saves_and_dense,
    SteadyStateCondition,
)
from ._temporal_interpolation import (
    AbstractLocalInterpolation,
    NativeDenseInterpolation,
)
from ._temporal_method import (
    configuration_id,
    temporal_differentiation_evidence,
    temporal_method_capabilities,
    TemporalEquationForm,
    TemporalSolveEvidence,
)
from ._temporal_solvers import (
    _apply_wiener_term,
    AbstractAdaptiveTemporalSolver,
    AbstractStochasticTemporalSolver,
    AbstractTemporalSolver,
    build_wiener_diffusion_apply,
    DiffusionApply,
    Euler,
    EulerHeun,
    evaluate_vector_field,
    KenCarp4,
    SemiImplicitEuler,
    SolverStepOutcome,
    TemporalStepContext,
    Tsit5,
    VectorFieldLike,
)
from ._temporal_status import (
    is_temporal_event,
    is_temporal_okay,
    temporal_status_array,
    TemporalStatus,
)


type NativeEventInput = (
    DifferentialEvent
    | DifferentialEventCondition
    | HybridGuardPlan
    | SteadyStateCondition
    | None
)

_DEFAULT_PRECISION_ID: str = TemporalPrecisionPolicy().policy_id
_LEVY_RANK: dict[LevyAreaKind, int] = {
    "brownian": 0,
    "space_time": 1,
    "space_time_time": 2,
}
_NATIVE_ITERATION_CAPABILITIES = IterationCapabilities(
    ("terminal", "output", "step", "attempt"),
    device_stop=True,
    host_streaming=True,
    mapped_records=True,
    checkpointable=True,
)


# ---------------------------------------------------------------------------
# Public telemetry & internal loop carry / buffer containers
# ---------------------------------------------------------------------------


@final
class DifferentialIterationMetrics(StrictModule):
    """Typed per-step and terminal telemetry emitted by native differential solves."""

    time: Array
    dt: Array
    error_ratio: Array
    accepted: Array
    event_triggered: Array
    nonlinear_iterations: Array
    linear_iterations: Array
    valid: Array


@final
class _DenseBuffers(StrictModule):
    """Write-once dense interpolation buffers populated on accepted steps."""

    knot_ts: Array
    step_t0: Array
    step_t1: Array
    local_data: PyTree[Array]


@final
class _EventTapeBuffers(StrictModule):
    """Write-once fixed-capacity event arrays assembled into ``HybridEventTape``."""

    event_indices: Array
    event_times: Array
    states_before: Array
    states_after: Array
    guard_residuals: Array
    transversality: Array
    saltation_valid: Array
    determinant_signs: Array
    log_abs_determinants: Array
    log_jacobian_valid: Array
    active: Array


@final
class _LoopBuffers(StrictModule):
    """Write-once buffers kept outside online-binomial checkpoint slots."""

    save_ts_out: Array
    save_ys: PyTree[Array]
    dense: _DenseBuffers | None
    event_tape: _EventTapeBuffers | None


@final
class _LoopState(StrictModule):
    """Compact checkpointable state carried across temporal step iterations."""

    t_prev: Array
    t_next: Array
    y: PyTree[Array]
    solver_state: Any
    controller_state: Any
    made_jump: Array
    status: Array
    done: Array
    num_steps: Array
    num_accepted: Array
    num_rejected: Array
    num_nl: Array
    num_lin: Array
    num_events: Array
    save_index: Array
    dense_index: Array
    last_event_time: Array
    event_mask: Any
    event_terminal: Array
    event_cap_exceeded: Array
    iter_state: IterationRuntimeState | None


@final
class _StaticFlag(StrictModule):
    """Zero-leaf static carrier for trace-time metadata inside custom VJP residuals."""

    value: Any = eqx.field(static=True)


@final
class _ReplayState(StrictModule):
    """Controller-free state carried during ``FrozenScheduleReplayAdjoint`` replay."""

    t_curr: Array
    y: PyTree[Array]
    solver_state: Any
    dense_index: Array
    num_events: Array
    last_event_time: Array
    event_mask: Any
    event_terminal: Array


@final
class _FrozenSegmentOutputs(StrictModule):
    """Per-step scan outputs collected outside checkpointed replay carries."""

    step_t0: Array
    step_t1: Array
    t_seg_end: Array
    dense_info: Any
    y1: PyTree[Array]
    ev_recorded: Array


_SaveWriteMode: TypeAlias = Literal["while", "vjp", "scan"]


@runtime_checkable
class _ParentedTrace(Protocol):
    parent_trace: Any


def _has_active_jvp_trace(tree: Any, /) -> bool:
    """Return True when any leaf in ``tree`` lies under an active forward-mode JVP trace."""
    for leaf in jax.tree_util.tree_leaves(tree):
        if not isinstance(leaf, jax_core.Tracer):
            continue
        tr: Any = leaf._trace
        while tr is not None:
            if isinstance(tr, jax_ad.JVPTrace):
                return True
            tr = tr.parent_trace if isinstance(tr, _ParentedTrace) else None
    return False


@final
class _NativeStepSpec(StrictModule):
    """Immutable configuration shared across all iterations of one native solve."""

    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    ctx: TemporalStepContext
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]]
    t1_clock: Array
    direction: Array
    args: Any
    save_ts: Array
    event: DifferentialEvent | None
    decision_dtype: np.dtype[Any] = eqx.field(static=True)
    iteration: IterationPlan | None
    need_dense: bool = eqx.field(static=True)
    save_write_mode: _SaveWriteMode = eqx.field(static=True)


@final
class _PreparedNativeSolve(StrictModule):
    """Validated single/ensemble native solve preparation bundle."""

    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    adjoint: AbstractTemporalAdjoint
    precision: TemporalPrecisionPolicy
    state_adapter: _PreparedStateAdapter
    event: DifferentialEvent | None
    evidence: TemporalSolveEvidence
    t0_clock: Array
    t1_clock: Array
    save_ts: Array
    decision_dtype: np.dtype[Any] = eqx.field(static=True)
    iter_scope: IterationScope | None
    compute_extra_dense_stages: Array
    default_rtol: float = eqx.field(static=True)
    default_atol: float = eqx.field(static=True)


@final
class _RawSolveOutput(StrictModule):
    """Canonical single-path numerical output prior to public solution assembly."""

    save_ts_out: Array
    save_ys: PyTree[Array]
    terminal_time: Array
    terminal_state: PyTree[Array]
    dense_buffers: _DenseBuffers | None
    dense_segments: Array
    status: Array
    num_steps: Array
    num_accepted: Array
    num_rejected: Array
    num_nl: Array
    num_lin: Array
    num_events: Array
    event_mask: Any
    event_tape_buffers: _EventTapeBuffers | None
    event_terminal: Array
    event_cap_exceeded: Array
    iter_state: IterationRuntimeState | None


# ---------------------------------------------------------------------------
# Problem, solver, controller, adjoint, and event validation & resolution
# ---------------------------------------------------------------------------


def _normalize_event(event: NativeEventInput, /) -> DifferentialEvent | None:
    """Normalize any native event specification into ``DifferentialEvent | None``."""
    if event is None or isinstance(event, DifferentialEvent):
        return event
    if isinstance(event, HybridGuardPlan):
        return DifferentialEvent(DifferentialEventCondition.from_guard_plan(event))
    if isinstance(event, (DifferentialEventCondition, SteadyStateCondition)):
        return DifferentialEvent(event)
    raise TypeError(
        "event must be DifferentialEvent, DifferentialEventCondition, "
        f"HybridGuardPlan, SteadyStateCondition, or None; got {type(event).__name__}."
    )


def _requires_geometric_solver(
    problem: DifferentialProblem | SplitDifferentialProblem, /
) -> bool:
    geometry = problem.state_geometry
    if geometry is None:
        return False
    if not geometry.trivial:
        return True
    if not isinstance(problem, DifferentialProblem):
        return False
    if not eqx.is_array_like(problem.initial_state):
        return False
    point_shape = tuple(jnp.asarray(problem.initial_state).shape)
    return problem.local_shape != point_shape or problem.tangent_shape != point_shape


def _equation_form(
    problem: DifferentialProblem | SplitDifferentialProblem, /
) -> TemporalEquationForm:
    if isinstance(problem, SplitDifferentialProblem):
        return "additive-ode"
    if problem.stochastic:
        return "geometric-sde" if _requires_geometric_solver(problem) else "sde"
    return "geometric-ode" if _requires_geometric_solver(problem) else "explicit-ode"


def _resolve_solver(
    problem: DifferentialProblem | SplitDifferentialProblem,
    solver: AbstractTemporalSolver | None,
    /,
) -> AbstractTemporalSolver:
    """Resolve the default native solver for ``problem`` when ``solver is None``."""
    if solver is not None:
        if not isinstance(solver, AbstractTemporalSolver):
            raise TypeError(
                "solver must be an AbstractTemporalSolver (or DiffraxMethod) or None; "
                f"got {type(solver).__name__}."
            )
        return solver
    if isinstance(problem, SplitDifferentialProblem):
        return KenCarp4()
    geometry = problem.state_geometry
    if geometry is not None and _requires_geometric_solver(problem):
        if problem.stochastic:
            if problem.interpretation == "ito":
                raise ValueError(
                    "Intrinsic Itô geometry is not implemented; state geometry "
                    "supports explicit Stratonovich dynamics only."
                )
            return SRKMK(geometry)
        return RKMK(geometry)
    if not problem.stochastic:
        return Tsit5()
    return Euler() if problem.interpretation == "ito" else EulerHeun()


def _solver_precision(
    solver: AbstractTemporalSolver,
    requested: TemporalPrecisionPolicy | None,
    /,
) -> TemporalPrecisionPolicy:
    embedded = (
        solver.precision
        if isinstance(solver, (SSPRK33, SSPRK54))
        else TemporalPrecisionPolicy()
    )
    if requested is None:
        return embedded
    if not isinstance(requested, TemporalPrecisionPolicy):
        raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
    if (
        isinstance(solver, (SSPRK33, SSPRK54))
        and embedded.policy_id != _DEFAULT_PRECISION_ID
        and requested.policy_id != embedded.policy_id
    ):
        raise ValueError(
            "Explicit temporal precision must match the precision embedded in SSPRK."
        )
    return requested


def _validate_state_geometry_solver(
    problem: DifferentialProblem | SplitDifferentialProblem,
    solver: AbstractTemporalSolver,
    /,
) -> None:
    geometry = problem.state_geometry
    geometric = isinstance(solver, AbstractGeometricSolver)
    if geometry is None:
        if geometric and not (
            isinstance(solver, StormerVerlet)
            and isinstance(problem, DifferentialProblem)
            and isinstance(problem.drift, SeparableHamiltonianVectorField)
        ):
            raise ValueError(
                "A geometric solver requires DifferentialProblem state_geometry."
            )
        return
    requires_geometric = _requires_geometric_solver(problem)
    if requires_geometric and not geometric:
        raise ValueError(
            "A nontrivial state_geometry or unequal point/local/tangent spaces "
            f"require an AbstractGeometricSolver; got {type(solver).__name__}."
        )
    if geometric and solver.geometry.geometry_id != geometry.geometry_id:
        raise ValueError(
            "Geometric solver and DifferentialProblem must carry the same state_geometry_id."
        )
    if problem.stochastic and requires_geometric:
        if problem.interpretation == "ito":
            raise ValueError(
                "Intrinsic Itô geometry is not implemented; state geometry "
                "supports explicit Stratonovich dynamics only."
            )
        if not isinstance(solver, SRKMK):
            raise ValueError("A stochastic intrinsic state_geometry requires SRKMK.")
    if not problem.stochastic and isinstance(solver, SRKMK):
        raise ValueError("SRKMK requires a stochastic DifferentialProblem.")


def _validate_stochastic_solver(
    problem: DifferentialProblem,
    solver: AbstractTemporalSolver,
    realization: WienerRealization,
    /,
) -> None:
    if not isinstance(solver, AbstractStochasticTemporalSolver):
        raise ValueError(
            "A stochastic problem requires an AbstractStochasticTemporalSolver; "
            f"got {type(solver).__name__}."
        )
    if not problem.additive_noise:
        if problem.interpretation == "ito" and not solver.ito:
            raise ValueError("An Itô problem requires an Itô-compatible solver.")
        if problem.interpretation == "stratonovich" and not solver.stratonovich:
            raise ValueError(
                "A Stratonovich problem requires a Stratonovich-compatible solver."
            )
    if _LEVY_RANK[realization.levy_area] < _LEVY_RANK[solver.minimal_levy_area]:
        raise ValueError(
            f"{type(solver).__name__} requires levy_area>={solver.minimal_levy_area!r}, "
            f"but WienerRealization provides {realization.levy_area!r}."
        )
    structures = tuple(term.structure for term in problem.wiener_terms)
    req = solver.capabilities.noise_requirement
    if req == "additive" and any(s != "additive" for s in structures):
        raise ValueError(f"{type(solver).__name__} requires explicitly additive noise.")
    if req == "commutative" and any(s == "general" for s in structures):
        raise ValueError(
            f"{type(solver).__name__} requires explicitly commutative noise."
        )


def _validate_method_form(
    problem: DifferentialProblem | SplitDifferentialProblem,
    solver: AbstractTemporalSolver,
    /,
) -> None:
    form = _equation_form(problem)
    caps = temporal_method_capabilities(solver)
    if form in caps.equation_forms:
        return
    if (
        isinstance(solver, SemiImplicitEuler)
        and isinstance(problem, DifferentialProblem)
        and not problem.stochastic
        and (
            isinstance(problem.drift, SeparableHamiltonianVectorField)
            or (
                isinstance(problem.initial_state, tuple)
                and len(problem.initial_state) == 2
            )
        )
    ):
        return
    raise ValueError(
        f"{type(solver).__name__} does not accept temporal equation form "
        f"{form!r}; supported forms are {caps.equation_forms}."
    )


def _validate_realization_interval(
    problem: DifferentialProblem,
    realization: WienerRealization,
    /,
) -> tuple[Array, Array]:
    if problem.noise_shape != realization.noise_shape:
        raise ValueError(
            "Wiener realization noise_shape must match the problem's combined "
            f"noise shape; got {realization.noise_shape} and {problem.noise_shape}."
        )
    if problem.noise_id is not None and realization.noise_id != problem.noise_id:
        raise ValueError(
            "Wiener realization noise_id must match the problem's stochastic basis."
        )
    support_start, support_end = realization.support
    t_lo = jnp.minimum(problem.t0, problem.t1)
    t_hi = jnp.maximum(problem.t0, problem.t1)
    start = eqx.error_if(
        problem.t0,
        t_lo < support_start,
        "DifferentialProblem t0 lies before the Wiener realization support.",
    )
    end = eqx.error_if(
        problem.t1,
        t_hi > support_end,
        "DifferentialProblem t1 lies after the Wiener realization support.",
    )
    return start, end


def _resolve_controller(
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController | None,
    /,
    *,
    rtol: float,
    atol: float,
) -> AbstractDifferentialStepController:
    """Resolve and validate the step-size controller for ``solver``."""
    relative = float(rtol)
    absolute = float(atol)
    if (
        not isfinite(relative)
        or not isfinite(absolute)
        or relative <= 0.0
        or absolute <= 0.0
    ):
        raise ValueError("rtol and atol must be finite and positive.")
    if controller is not None and not isinstance(
        controller, AbstractDifferentialStepController
    ):
        raise TypeError(
            "stepsize_controller must be an AbstractDifferentialStepController or None; "
            f"got {type(controller).__name__}."
        )
    if controller is None:
        if isinstance(solver, AbstractGeometricSolver) or not isinstance(
            solver, AbstractAdaptiveTemporalSolver
        ):
            resolved: AbstractDifferentialStepController = ConstantStepSize()
        else:
            with jax.ensure_compile_time_eval():
                resolved = PIDController(rtol=relative, atol=absolute)
    else:
        resolved = controller
    if resolved.is_adaptive and isinstance(solver, AbstractGeometricSolver):
        raise ValueError("Geometric solvers require a fixed-step controller.")
    if resolved.is_adaptive and not isinstance(solver, AbstractAdaptiveTemporalSolver):
        raise ValueError(
            f"{type(solver).__name__} does not provide an embedded error estimate "
            "required by an adaptive step-size controller."
        )
    return resolved


def _is_step_to_controller(controller: AbstractDifferentialStepController, /) -> bool:
    if isinstance(controller, StepTo):
        return True
    if isinstance(controller, ClipStepSizeController):
        return _is_step_to_controller(controller.controller)
    return False


def _resolve_adjoint(
    adjoint: AbstractTemporalAdjoint | None,
    *,
    stochastic: bool,
    has_event: bool,
    dense: bool,
    max_steps: int | None,
) -> AbstractTemporalAdjoint:
    """Resolve and validate the native differentiation policy."""
    if adjoint is None:
        resolved: AbstractTemporalAdjoint = OnlineBinomialAdjoint()
    else:
        if not isinstance(adjoint, AbstractTemporalAdjoint):
            raise TypeError(
                "adjoint must be an AbstractTemporalAdjoint or None; "
                f"got {type(adjoint).__name__}."
            )
        resolved = adjoint
    if isinstance(resolved, BacksolveAdjoint):
        if stochastic:
            raise ValueError(
                "BacksolveAdjoint does not support stochastic differential problems."
            )
        if has_event:
            raise ValueError(
                "BacksolveAdjoint does not support event termination or resets."
            )
        if dense:
            raise ValueError(
                "BacksolveAdjoint does not support dense=True; use "
                "OnlineBinomialAdjoint or FrozenScheduleReplayAdjoint."
            )
    if isinstance(resolved, ImplicitAdjoint) and stochastic:
        raise ValueError(
            "ImplicitAdjoint does not support stochastic differential problems."
        )
    if isinstance(resolved, FrozenScheduleReplayAdjoint) and max_steps is None:
        raise ValueError(
            "FrozenScheduleReplayAdjoint requires a bounded max_steps (got None)."
        )
    if dense and max_steps is None:
        raise ValueError("dense=True requires a bounded max_steps (got None).")
    return resolved


def _solver_provenance(solver: AbstractTemporalSolver, /) -> tuple[str, str]:
    if isinstance(solver, AbstractGeometricSolver):
        return solver.solver_id, solver.resolved_method
    return solver.solver_id, type(solver).__name__


def _build_solve_evidence(
    problem: DifferentialProblem | SplitDifferentialProblem,
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController,
    adjoint: AbstractTemporalAdjoint,
    event: DifferentialEvent | None,
    precision: TemporalPrecisionPolicy,
    state_adapter: _PreparedStateAdapter,
    /,
    *,
    rtol: float,
    atol: float,
    dt0: ArrayLike | None,
    dense: bool,
    max_steps: int | None,
    explicit_configuration_id: str | None,
    precision_evidence: PrecisionEvidenceEnvelope | None = None,
) -> TemporalSolveEvidence:
    if explicit_configuration_id is not None and (
        not isinstance(explicit_configuration_id, str) or not explicit_configuration_id
    ):
        raise ValueError("solver_configuration_id must be non-empty or None.")
    diff_evidence = temporal_differentiation_evidence(
        adjoint,
        adaptive=controller.is_adaptive,
        has_event=event is not None,
        event_aware=event is not None,
        stochastic=problem.stochastic,
        maximum_steps=max_steps,
    )
    adapter_cfg = (
        () if state_adapter.evidence is None else (state_adapter.evidence.evidence_id,)
    )
    cfg_id = (
        explicit_configuration_id
        if explicit_configuration_id is not None
        else configuration_id(
            (
                solver.solver_id,
                controller.controller_id,
                adjoint.adjoint_id,
                None if event is None else event.event_id,
                float(rtol),
                float(atol),
                None if dt0 is None else repr(dt0),
                bool(dense),
                max_steps,
                precision.policy_id,
            )
            + adapter_cfg,
            prefix="temporal-configuration",
        )
    )
    resolved_prec = (
        precision.evidence_for(problem.initial_state, problem.t0)
        if precision_evidence is None
        else precision_evidence
    )
    return TemporalSolveEvidence(
        temporal_method_capabilities(solver),
        diff_evidence,
        equation_form=_equation_form(problem),
        backend_id="backend:native",
        configuration_id=cfg_id,
        controller_id=controller.controller_id,
        event_id=None if event is None else event.event_id,
        adaptive=controller.is_adaptive,
        dense=dense,
        maximum_steps=max_steps,
        precision_evidence=resolved_prec,
        state_coordinates=state_adapter.evidence,
    )


# ---------------------------------------------------------------------------
# Vector-field & diffusion context builders
# ---------------------------------------------------------------------------


@final
class _StateAdaptedVectorField(StrictModule):
    function: DifferentialVectorField
    state_adapter: _PreparedStateAdapter
    geometry: AbstractStateGeometry | None
    tangent_shape: tuple[int, ...] | None = eqx.field(static=True)

    def __call__(self, t: Array, state: PyTree[Any], args: Any) -> PyTree[Any]:
        return self.evaluate_sided(
            t, state, args, right=jnp.asarray(True, dtype=jnp.bool_)
        )

    def evaluate_sided(
        self, t: Array, state: PyTree[Any], args: Any, /, *, right: Array
    ) -> PyTree[Any]:
        public_state = self.state_adapter.unpack_state(state)
        public_args = self.state_adapter.unpack_args(args)
        value = evaluate_vector_field(
            self.function, t, public_state, public_args, right=right
        )
        if self.geometry is None:
            return self.state_adapter.pack_state(value, owner="Vector field")
        if self.tangent_shape is None:
            raise RuntimeError("Geometric vector field lacks a prepared tangent shape.")
        tangent = _physical_tangent(
            self.geometry, jnp.asarray(public_state), jnp.asarray(value), "Vector field"
        )
        return self.state_adapter.pack_tangent(
            tangent, self.tangent_shape, owner="Vector field"
        )


def _wrap_vector_field(
    function: DifferentialVectorField,
    state_adapter: _PreparedStateAdapter,
    geometry: AbstractStateGeometry | None,
    tangent_shape: tuple[int, ...] | None,
    /,
) -> VectorFieldLike:
    if not state_adapter.active and geometry is None:
        return function
    return _StateAdaptedVectorField(function, state_adapter, geometry, tangent_shape)


def _eval_single_wiener_term_action(
    term: WienerTerm,
    t: Array,
    pub_y: Array,
    pub_args: Any,
    dw_real: Array,
    tangent_shape: tuple[int, ...],
    state_is_complex: bool,
    /,
) -> Array:
    contrib = _apply_wiener_term(term, t, pub_y, pub_args, dw_real, tangent_shape)
    if not state_is_complex and jnp.iscomplexobj(contrib):
        raise TypeError(
            f"WienerTerm {term.name!r} cannot return complex diffusion for a real-valued state."
        )
    return contrib


def _build_diffusion_apply(
    problem: DifferentialProblem,
    state_adapter: _PreparedStateAdapter,
    /,
) -> DiffusionApply:
    """Build native ``diffusion_apply`` supporting dense, diagonal, operator, and tangent shapes."""
    tangent_shape = problem.tangent_shape
    if tangent_shape is None:
        raise RuntimeError("Stochastic array problem lacks a tangent shape.")
    state_shape = tuple(jnp.asarray(problem.initial_state).shape)
    if not state_adapter.active and tangent_shape == state_shape:
        return build_wiener_diffusion_apply(problem.wiener_terms, problem.noise_layout)

    layout = problem.noise_layout
    if layout is None:
        raise RuntimeError("Stochastic problem lacks a prepared WienerNoiseLayout.")
    terms = problem.wiener_terms
    blocks = tuple(layout.block(term.name) for term in terms)
    total_size = layout.total_size

    def apply_diffusion(t: Array, y: PyTree[Any], args: Any, dW: Array) -> Array:
        pub_y = jnp.asarray(state_adapter.unpack_state(y))
        pub_args = state_adapter.unpack_args(args)
        dw_flat = jnp.asarray(dW).reshape((total_size,))
        real_dtype = np.empty((), dtype=pub_y.dtype).real.dtype
        state_is_complex = jnp.iscomplexobj(pub_y)
        acc = jnp.zeros(tangent_shape, dtype=pub_y.dtype)
        for term, block in zip(terms, blocks, strict=True):
            dw_real = (
                dw_flat[block.start : block.stop].reshape(block.shape).astype(real_dtype)
            )
            contrib = _eval_single_wiener_term_action(
                term, t, pub_y, pub_args, dw_real, tangent_shape, state_is_complex
            )
            acc = acc + contrib.astype(pub_y.dtype)
        return state_adapter.pack_tangent(acc, tangent_shape, owner="Diffusion action")

    return apply_diffusion


def _build_step_context(
    problem: DifferentialProblem | SplitDifferentialProblem,
    *,
    state_adapter: _PreparedStateAdapter,
    precision: TemporalPrecisionPolicy,
    realization: WienerRealization | None,
    path_key: Array | None,
    path_sign: Array | None,
    initial_state_public: Any,
    default_rtol: float | None = None,
    default_atol: float | None = None,
    compute_extra_dense_stages: Array | None = None,
) -> tuple[TemporalStepContext, Callable[[Array, PyTree[Array], Any], PyTree[Array]]]:
    """Construct ``TemporalStepContext`` and the combined deterministic RHS."""
    if isinstance(problem, SplitDifferentialProblem):
        lowered = lower_deterministic_problem(problem)
        if lowered.implicit_rhs is None:
            raise RuntimeError("Split problem lowering lacks implicit_rhs.")
        exp_vf = _wrap_vector_field(lowered.explicit_rhs, state_adapter, None, None)
        imp_vf = _wrap_vector_field(lowered.implicit_rhs, state_adapter, None, None)

        def combined_rhs(t: Array, y: PyTree[Array], args: Any) -> PyTree[Array]:
            return tree_add(
                evaluate_vector_field(exp_vf, t, y, args, right=True),
                evaluate_vector_field(imp_vf, t, y, args, right=True),
            )

        ctx = TemporalStepContext(
            drift=exp_vf,
            implicit_rhs=imp_vf,
            precision=precision,
            default_rtol=default_rtol,
            default_atol=default_atol,
            compute_extra_dense_stages=compute_extra_dense_stages,
        )
        return ctx, combined_rhs

    if problem.stochastic:
        if realization is None or path_key is None or path_sign is None:
            raise ValueError("Stochastic problems require a WienerRealization.")
        real_dtype = jnp.asarray(jax.tree.leaves(initial_state_public)[0]).real.dtype
        brownian_dtype = (
            jnp.float32 if real_dtype == jnp.dtype(jnp.float32) else jnp.float64
        )
        brownian = realization.brownian_tree(path_key, dtype=brownian_dtype)
        drift_vf = _wrap_vector_field(
            problem.drift, state_adapter, problem.state_geometry, problem.tangent_shape
        )
        diff_apply = _build_diffusion_apply(problem, state_adapter)
        ctx = TemporalStepContext(
            drift=drift_vf,
            diffusion_apply=diff_apply,
            brownian=brownian,
            path_sign=path_sign,
            precision=precision,
            default_rtol=default_rtol,
            default_atol=default_atol,
            compute_extra_dense_stages=compute_extra_dense_stages,
        )
        return ctx, lambda t, y, a: evaluate_vector_field(drift_vf, t, y, a, right=True)

    if isinstance(problem.drift, SeparableHamiltonianVectorField):
        if state_adapter.active:
            raise TypeError(
                "Separable Hamiltonian solves require native real state storage."
            )
        ctx = TemporalStepContext(
            drift=problem.drift,
            hamiltonian=problem.drift,
            precision=precision,
            default_rtol=default_rtol,
            default_atol=default_atol,
            compute_extra_dense_stages=compute_extra_dense_stages,
        )
        return ctx, problem.drift

    lowered = lower_deterministic_problem(problem)
    drift_vf = _wrap_vector_field(
        lowered.explicit_rhs,
        state_adapter,
        problem.state_geometry,
        problem.tangent_shape,
    )
    ctx = TemporalStepContext(
        drift=drift_vf,
        precision=precision,
        default_rtol=default_rtol,
        default_atol=default_atol,
        compute_extra_dense_stages=compute_extra_dense_stages,
    )
    return ctx, lambda t, y, a: evaluate_vector_field(drift_vf, t, y, a, right=True)


# ---------------------------------------------------------------------------
# Core single-path native step-loop helpers (shared by all 5 adjoints)
# ---------------------------------------------------------------------------


def _retarget_after_nonterminal_event(
    spec: _NativeStepSpec,
    state: _LoopState,
    outcome: SolverStepOutcome,
    adapt: StepAdaptation,
    t_star: Array,
    trigger: Array,
    /,
) -> StepAdaptation:
    """Ask the controller to propose from the committed rather than trial endpoint."""
    error_order = (
        spec.solver.capabilities.embedded_order or spec.solver.capabilities.order or 1
    )

    def retarget() -> StepAdaptation:
        t_end = jnp.where(trigger, t_star, state.t_next)
        updated = spec.controller.adapt_step_size(
            state.t_prev,
            t_end,
            state.y,
            outcome.y1,
            outcome.y_error,
            state.controller_state,
            error_order=error_order,
            t_final=spec.t1_clock,
            made_jump=state.made_jump,
            decision_dtype=spec.decision_dtype,
        )
        updated = eqx.tree_at(
            lambda proposal: proposal.controller_state,
            updated,
            _reset_pid_on_jump(updated.controller_state, trigger),
            is_leaf=lambda value: value is None,
        )
        updated_dyn, _ = eqx.partition(updated, eqx.is_array)
        adapt_dyn, adapt_static = eqx.partition(adapt, eqx.is_array)
        return eqx.combine(tree_where(trigger, updated_dyn, adapt_dyn), adapt_static)

    return jax.lax.cond(unvmap_any(trigger), retarget, lambda: adapt)


def _effective_solve_tolerances(
    controller: AbstractDifferentialStepController,
    stepsize_controller: AbstractDifferentialStepController | None,
    rtol: float,
    atol: float,
    /,
) -> tuple[float, float]:
    if stepsize_controller is None:
        return float(rtol), float(atol)
    inner = controller
    while isinstance(inner, (ClipStepSizeController, DynamicBreakpointController)):
        inner = inner.controller
    if isinstance(inner, PIDController):
        r_leaves = jax.tree.leaves(inner.rtol)
        a_leaves = jax.tree.leaves(inner.atol)
        if (
            len(r_leaves) == 1
            and len(a_leaves) == 1
            and r_leaves[0].ndim == 0
            and a_leaves[0].ndim == 0
            and not isinstance(r_leaves[0], jax_core.Tracer)
            and not isinstance(a_leaves[0], jax_core.Tracer)
        ):
            return float(np.asarray(r_leaves[0])), float(np.asarray(a_leaves[0]))
    return float(rtol), float(atol)


def _init_save_buffers(
    t0: Array,
    y0_tree: PyTree[Array],
    save_ts: Array,
    /,
) -> tuple[Array, PyTree[Array], Array]:
    num_saves = save_ts.shape[0]
    clock_dtype = t0.dtype
    at_start = save_ts[0] == t0
    init_save_ts = jnp.full((num_saves,), jnp.nan, dtype=clock_dtype)
    init_save_ts = write_once(init_save_ts, jnp.int32(0), t0, at_start)
    init_save_ys = jax.tree.map(
        lambda leaf: jnp.full((num_saves,) + leaf.shape, jnp.nan, dtype=leaf.dtype),
        y0_tree,
    )
    init_save_ys = jax.tree.map(
        lambda buf, leaf: write_once(buf, jnp.int32(0), leaf, at_start),
        init_save_ys,
        y0_tree,
    )
    init_save_idx = jnp.where(at_start, jnp.int32(1), jnp.int32(0))
    return init_save_ts, init_save_ys, init_save_idx


def _init_dense_buffers(
    solver: AbstractTemporalSolver,
    t0: Array,
    y0_tree: PyTree[Array],
    precision: TemporalPrecisionPolicy,
    *,
    dense: bool,
    max_steps: int | None,
) -> _DenseBuffers | None:
    if not dense:
        return None
    if max_steps is None:
        raise ValueError("dense=True requires bounded max_steps.")
    cap = max_steps
    clock_dtype = t0.dtype
    knots = jnp.full((cap + 1,), jnp.inf, dtype=clock_dtype).at[0].set(t0)
    s_t0 = jnp.zeros((cap,), dtype=clock_dtype)
    s_t1 = jnp.zeros((cap,), dtype=clock_dtype)
    spec = solver._dense_info_spec(y0_tree, precision)
    local_data = jax.tree.map(
        lambda leaf: jnp.zeros((cap,) + leaf.shape, dtype=leaf.dtype), spec
    )
    return _DenseBuffers(knot_ts=knots, step_t0=s_t0, step_t1=s_t1, local_data=local_data)


def _init_event_buffers(
    event: DifferentialEvent | None,
    y0_tree: PyTree[Array],
    clock_dtype: np.dtype[Any],
    /,
) -> _EventTapeBuffers | None:
    if event is None or not eqx.is_array_like(y0_tree):
        return None
    y0_arr = jnp.asarray(y0_tree)
    cap_ev = event.maximum_events
    unavailable = jnp.full((cap_ev,), jnp.nan, dtype=jnp.float64)
    return _EventTapeBuffers(
        event_indices=jnp.full((cap_ev,), -1, dtype=jnp.int32),
        event_times=jnp.zeros((cap_ev,), dtype=clock_dtype),
        states_before=jnp.zeros((cap_ev,) + y0_arr.shape, dtype=y0_arr.dtype),
        states_after=jnp.zeros((cap_ev,) + y0_arr.shape, dtype=y0_arr.dtype),
        guard_residuals=unavailable,
        transversality=unavailable,
        saltation_valid=jnp.zeros((cap_ev,), dtype=jnp.bool_),
        determinant_signs=unavailable,
        log_abs_determinants=unavailable,
        log_jacobian_valid=jnp.zeros((cap_ev,), dtype=jnp.bool_),
        active=jnp.zeros((cap_ev,), dtype=jnp.bool_),
    )


def _init_iteration_state(
    iteration: IterationPlan | None,
    t0: Array,
    decision_dtype: np.dtype[Any],
    /,
) -> IterationRuntimeState | None:
    if iteration is None:
        return None
    zero_i = jnp.int32(0)
    zero_f = jnp.asarray(0.0, dtype=t0.dtype)
    init_rec = IterationRecord(
        IterationCoordinates(IterationPhase.START, 0, active=True),
        temporal_status_array(TemporalStatus.SUCCESS),
        DifferentialIterationMetrics(
            time=t0,
            dt=zero_f,
            error_ratio=jnp.asarray(0.0, dtype=decision_dtype),
            accepted=jnp.asarray(True, dtype=jnp.bool_),
            event_triggered=jnp.asarray(False, dtype=jnp.bool_),
            nonlinear_iterations=zero_i,
            linear_iterations=zero_i,
            valid=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return initialize_iteration(iteration, init_rec)


def _init_loop_state_and_buffers(
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController,
    ctx: TemporalStepContext,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    t1: Array,
    y0: PyTree[Array],
    args: Any,
    save_ts: Array,
    *,
    dt0: ArrayLike | None,
    event: DifferentialEvent | None,
    dense: bool,
    max_steps: int | None,
    decision_dtype: np.dtype[Any],
    iteration: IterationPlan | None,
) -> tuple[_LoopState, _LoopBuffers]:
    clock_dtype = t0.dtype
    y0_tree = validate_inexact_tree(y0, name="y0")
    s_state = solver.init(ctx, t0, t1, y0_tree, args)
    if dt0 is None and controller.is_adaptive:
        f0 = combined_rhs(t0, y0_tree, args)
        prop = controller.init(
            t0,
            t1,
            y0_tree,
            None,
            rhs=combined_rhs,
            f0=f0,
            args=args,
            order=solver.capabilities.order or 1,
            decision_dtype=decision_dtype,
        )
    else:
        dt0_arg = None if dt0 is None else jnp.asarray(dt0, dtype=clock_dtype)
        prop = controller.init(t0, t1, y0_tree, dt0_arg, decision_dtype=decision_dtype)

    init_save_ts, init_save_ys, init_save_idx = _init_save_buffers(t0, y0_tree, save_ts)
    dense_buf = _init_dense_buffers(
        solver, t0, y0_tree, ctx.precision, dense=dense, max_steps=max_steps
    )
    event_tape_buf = _init_event_buffers(event, y0_tree, clock_dtype)
    iter_state = _init_iteration_state(iteration, t0, decision_dtype)

    zero_i = jnp.int32(0)
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    status = temporal_status_array(TemporalStatus.SUCCESS)
    event_terminal = false_b
    event_mask = None
    last_event_time = jnp.asarray(-jnp.inf, dtype=clock_dtype)
    initial_state = y0_tree
    if event is not None:
        resolved = _resolve_initial_events(event, t0, y0_tree, args, combined_rhs)
        event_terminal = resolved.triggered
        event_mask = resolved.event_mask
        initial_state = resolved.post_state
        status = jnp.where(
            event_terminal, temporal_status_array(TemporalStatus.EVENT_OCCURRED), status
        )
        last_event_time = jnp.where(event_terminal, t0, last_event_time)
        event_tape_buf = _record_event_tape_slot(
            event_tape_buf, zero_i, event_terminal, resolved
        )
    state = _LoopState(
        t_prev=t0,
        t_next=jnp.asarray(prop.t1, dtype=clock_dtype),
        y=initial_state,
        solver_state=s_state,
        controller_state=prop.controller_state,
        made_jump=false_b,
        status=status,
        done=(t0 == t1) | event_terminal,
        num_steps=zero_i,
        num_accepted=zero_i,
        num_rejected=zero_i,
        num_nl=zero_i,
        num_lin=zero_i,
        num_events=event_terminal.astype(jnp.int32),
        save_index=init_save_idx,
        dense_index=zero_i,
        last_event_time=last_event_time,
        event_mask=event_mask,
        event_terminal=event_terminal,
        event_cap_exceeded=false_b,
        iter_state=iter_state,
    )
    buffers = _LoopBuffers(
        save_ts_out=init_save_ts,
        save_ys=init_save_ys,
        dense=dense_buf,
        event_tape=event_tape_buf,
    )
    return state, buffers


def _emit_output_iteration(
    iteration: IterationPlan | None,
    it_st: IterationRuntimeState | None,
    s_idx: Array,
    t_q: Array,
    accepted: Array,
    ev_recorded: Array,
    decision_dtype: jnp.dtype,
    /,
) -> IterationRuntimeState | None:
    """Emit one ``granularity='output'`` iteration record for a written save point."""
    if iteration is None or it_st is None or iteration.granularity != "output":
        return it_st
    zero_i = jnp.int32(0)
    rec = IterationRecord(
        IterationCoordinates(
            IterationPhase.COMMIT,
            s_idx + jnp.int32(1),
            attempt=s_idx + jnp.int32(1),
            accepted=s_idx + jnp.int32(1),
            active=accepted,
            committed=accepted,
        ),
        temporal_status_array(TemporalStatus.SUCCESS),
        DifferentialIterationMetrics(
            time=t_q,
            dt=jnp.asarray(0.0, dtype=t_q.dtype),
            error_ratio=jnp.asarray(0.0, dtype=decision_dtype),
            accepted=accepted,
            event_triggered=ev_recorded,
            nonlinear_iterations=zero_i,
            linear_iterations=zero_i,
            valid=accepted,
        ),
    )
    return update_iteration(iteration, it_st, rec, allow_stop=accepted)


def _write_saves_while(
    local_cls: type[AbstractLocalInterpolation],
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    dense_info: Any,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: PyTree[Array],
    direction: Array,
    *,
    iteration: IterationPlan | None,
    iter_state: IterationRuntimeState | None,
    decision_dtype: np.dtype[Any],
) -> tuple[Array, Array, PyTree[Array], IterationRuntimeState | None]:
    """O(1)-amortized ``lax.while_loop`` save writer advancing only pending slots."""
    num_saves = save_ts.shape[0]
    interp = local_cls.from_local_data(t_prev, t_next, dense_info)

    def _can_write(s_idx: Array, it_st: IterationRuntimeState | None) -> Array:
        not_stopped = (
            jnp.asarray(True, dtype=jnp.bool_) if it_st is None else ~it_st.stop_requested
        )
        in_bounds = s_idx < jnp.int32(num_saves)
        safe_idx = jnp.minimum(s_idx, jnp.int32(num_saves - 1))
        return (
            accepted
            & not_stopped
            & in_bounds
            & (direction * save_ts[safe_idx] <= direction * t_seg_end)
        )

    def _cond(
        carry: tuple[Array, Array, PyTree[Array], IterationRuntimeState | None],
    ) -> Array:
        s_idx, _, _, it_st = carry
        return unvmap_any(_can_write(s_idx, it_st))

    def _body(
        carry: tuple[Array, Array, PyTree[Array], IterationRuntimeState | None],
    ) -> tuple[Array, Array, PyTree[Array], IterationRuntimeState | None]:
        s_idx, ts_buf, ys_buf, it_st = carry
        should_write = _can_write(s_idx, it_st)
        safe_idx = jnp.minimum(s_idx, jnp.int32(num_saves - 1))
        t_q = save_ts[safe_idx]
        t_safe = jnp.where(should_write, t_q, t_prev)
        exact_end = (~ev_recorded) & (t_q == t_next)
        y_q = tree_where(exact_end, y1_full, interp.evaluate(t_safe))
        next_ts = write_once(ts_buf, safe_idx, t_q, should_write)
        next_ys = jax.tree.map(
            lambda b, v: write_once(b, safe_idx, v, should_write), ys_buf, y_q
        )
        next_it = _emit_output_iteration(
            iteration, it_st, s_idx, t_q, should_write, ev_recorded, decision_dtype
        )
        if next_it is not None and it_st is not None:
            next_it_dyn, next_it_static = eqx.partition(next_it, eqx.is_array)
            cur_it_dyn, _ = eqx.partition(it_st, eqx.is_array)
            next_it = eqx.combine(
                tree_where(should_write, next_it_dyn, cur_it_dyn), next_it_static
            )
        next_idx = jnp.where(should_write, s_idx + jnp.int32(1), s_idx)
        return next_idx, next_ts, next_ys, next_it

    return jax.lax.while_loop(
        _cond, _body, (save_index, save_ts_out, save_ys, iter_state)
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3))
def _write_saves_vjp(
    local_cls: type[AbstractLocalInterpolation],
    iteration: IterationPlan | None,
    it_static: Any,
    decision_dtype: np.dtype[Any],
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    dense_info: Any,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: PyTree[Array],
    direction: Array,
    it_dyn: Any,
) -> tuple[Array, Array, PyTree[Array], Any]:
    iter_state = None if it_static is None else eqx.combine(it_dyn, it_static)
    end_idx, next_ts, next_ys, next_it = _write_saves_while(
        local_cls,
        t_prev,
        t_next,
        t_seg_end,
        dense_info,
        y1_full,
        ev_recorded,
        accepted,
        save_ts,
        save_index,
        save_ts_out,
        save_ys,
        direction,
        iteration=iteration,
        iter_state=iter_state,
        decision_dtype=decision_dtype,
    )
    next_it_dyn = None if next_it is None else eqx.partition(next_it, eqx.is_array)[0]
    return end_idx, next_ts, next_ys, next_it_dyn


def _write_saves_vjp_fwd(
    local_cls: type[AbstractLocalInterpolation],
    iteration: IterationPlan | None,
    it_static: Any,
    decision_dtype: np.dtype[Any],
    t_prev_p: Any,
    t_next_p: Any,
    t_seg_end_p: Any,
    dense_info_p: Any,
    y1_full_p: Any,
    ev_recorded_p: Any,
    accepted_p: Any,
    save_ts_p: Any,
    save_index_p: Any,
    save_ts_out_p: Any,
    save_ys_p: Any,
    direction_p: Any,
    it_dyn_p: Any,
) -> tuple[tuple[Array, Array, PyTree[Array], Any], tuple[Any, ...]]:
    t_prev = t_prev_p.value
    t_next = t_next_p.value
    t_seg_end = t_seg_end_p.value
    dense_info = jax.tree.map(lambda p: p.value, dense_info_p)
    y1_full = jax.tree.map(lambda p: p.value, y1_full_p)
    ev_recorded = ev_recorded_p.value
    accepted = accepted_p.value
    save_ts = save_ts_p.value
    save_index = save_index_p.value
    save_ts_out = save_ts_out_p.value
    save_ys = jax.tree.map(lambda p: p.value, save_ys_p)
    direction = direction_p.value
    it_dyn = jax.tree.map(lambda p: p.value, it_dyn_p)

    iter_state = None if it_static is None else eqx.combine(it_dyn, it_static)
    end_idx, next_ts, next_ys, next_it = _write_saves_while(
        local_cls,
        t_prev,
        t_next,
        t_seg_end,
        dense_info,
        y1_full,
        ev_recorded,
        accepted,
        save_ts,
        save_index,
        save_ts_out,
        save_ys,
        direction,
        iteration=iteration,
        iter_state=iter_state,
        decision_dtype=decision_dtype,
    )
    next_it_dyn = None if next_it is None else eqx.partition(next_it, eqx.is_array)[0]
    residuals = (
        save_index,
        end_idx,
        t_prev,
        t_next,
        dense_info,
        y1_full,
        ev_recorded,
        save_ts,
        _StaticFlag(bool(save_ts_p.perturbed)),
    )
    return (end_idx, next_ts, next_ys, next_it_dyn), residuals


def _extract_slot_cotangent(
    ct_ys_out: Any,
    y1_full: PyTree[Array],
    safe_k: Array,
    in_range: Array,
    /,
) -> PyTree[Array]:
    sz = jax.custom_derivatives.SymbolicZero

    def _one_leaf(c: Any, ref: Array) -> Array:
        if isinstance(c, sz):
            return jnp.zeros_like(ref)
        return jnp.where(
            in_range,
            jax.lax.dynamic_index_in_dim(c, safe_k, axis=0, keepdims=False),
            jnp.zeros_like(ref),
        )

    return jax.tree.map(
        _one_leaf, ct_ys_out, y1_full, is_leaf=lambda x: isinstance(x, sz)
    )


def _vjp_save_slot_eval(
    local_cls: type[AbstractLocalInterpolation],
    t_prev: Array,
    t_next: Array,
    dense_info: Any,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    t_q: Array,
    in_range: Array,
    ct_y_k: PyTree[Array],
    /,
) -> tuple[Array, Array, Any, PyTree[Array], Array]:
    def _eval_slot(
        tp: Array, tn: Array, di: Any, y1v: PyTree[Array], tqv: Array
    ) -> PyTree[Array]:
        interp_k = local_cls.from_local_data(tp, tn, di)
        t_safe = jnp.where(in_range, tqv, tp)
        exact_end = (~ev_recorded) & (tqv == tn)
        return tree_where(exact_end, y1v, interp_k.evaluate(t_safe))

    _, vjp_k = jax.vjp(_eval_slot, t_prev, t_next, dense_info, y1_full, t_q)
    return vjp_k(ct_y_k)


def _write_saves_vjp_bwd(
    local_cls: type[AbstractLocalInterpolation],
    iteration: IterationPlan | None,
    it_static: Any,
    decision_dtype: np.dtype[Any],
    residuals: tuple[Any, ...],
    cts: tuple[Any, Any, Any, Any],
) -> tuple[Any, ...]:
    del iteration, it_static, decision_dtype
    sz = jax.custom_derivatives.SymbolicZero
    _, ct_ts_out, ct_ys_out, _ = cts
    (
        start_idx,
        end_idx,
        t_prev,
        t_next,
        dense_info,
        y1_full,
        ev_recorded,
        save_ts,
        save_ts_pert_flag,
    ) = residuals
    save_ts_pert = bool(save_ts_pert_flag.value)
    ys_leaves = jax.tree.leaves(ct_ys_out, is_leaf=lambda x: isinstance(x, sz))
    ys_active = any(not isinstance(leaf, sz) for leaf in ys_leaves)
    ts_active = not isinstance(ct_ts_out, sz)
    if not ys_active and not ts_active:
        return (None,) * 13

    num_saves = save_ts.shape[0]
    acc_sts = jnp.zeros_like(save_ts) if save_ts_pert else None

    def _cond(carry: tuple[Array, Array, Array, Any, PyTree[Array], Any]) -> Array:
        return unvmap_any(carry[0] < end_idx)

    def _body(
        carry: tuple[Array, Array, Array, Any, PyTree[Array], Any],
    ) -> tuple[Array, Array, Array, Any, PyTree[Array], Any]:
        k, c_tp, c_tn, c_di, c_y1, c_sts = carry
        in_range = k < end_idx
        safe_k = jnp.minimum(k, jnp.int32(num_saves - 1))
        t_q = save_ts[safe_k]
        if ys_active:
            ct_y_k = _extract_slot_cotangent(ct_ys_out, y1_full, safe_k, in_range)
            g_tp, g_tn, g_di, g_y1, g_tq = _vjp_save_slot_eval(
                local_cls,
                t_prev,
                t_next,
                dense_info,
                y1_full,
                ev_recorded,
                t_q,
                in_range,
                ct_y_k,
            )
            c_tp = jnp.where(in_range, c_tp + g_tp, c_tp)
            c_tn = jnp.where(in_range, c_tn + g_tn, c_tn)
            c_di = tree_where(in_range, tree_add(c_di, g_di), c_di)
            c_y1 = tree_where(in_range, tree_add(c_y1, g_y1), c_y1)
        else:
            g_tq = jnp.asarray(0.0, dtype=save_ts.dtype)
        if c_sts is not None:
            ct_t_k = (
                jax.lax.dynamic_index_in_dim(ct_ts_out, safe_k, axis=0, keepdims=False)
                if ts_active
                else jnp.asarray(0.0, dtype=save_ts.dtype)
            )
            c_sts = write_once(c_sts, safe_k, g_tq + ct_t_k, in_range)
        return jnp.where(in_range, k + jnp.int32(1), k), c_tp, c_tn, c_di, c_y1, c_sts

    init_carry = (
        start_idx,
        jnp.zeros_like(t_prev),
        jnp.zeros_like(t_next),
        jax.tree.map(jnp.zeros_like, dense_info),
        jax.tree.map(jnp.zeros_like, y1_full),
        acc_sts,
    )
    _, f_tp, f_tn, f_di, f_y1, f_sts = jax.lax.while_loop(_cond, _body, init_carry)
    # Write-once buffer pass-through: ct_ys_out stays read-only across steps.
    ct_save_ts_out = None if isinstance(ct_ts_out, sz) else ct_ts_out
    ct_save_ys = jax.tree.map(
        lambda c: None if isinstance(c, sz) else c,
        ct_ys_out,
        is_leaf=lambda x: isinstance(x, sz),
    )
    return (
        f_tp if ys_active else None,
        f_tn if ys_active else None,
        None,
        f_di if ys_active else None,
        f_y1 if ys_active else None,
        None,
        None,
        f_sts,
        None,
        ct_save_ts_out,
        ct_save_ys,
        None,
        None,
    )


_write_saves_vjp.defvjp(_write_saves_vjp_fwd, _write_saves_vjp_bwd, symbolic_zeros=True)


def _write_one_save_slot(
    interp: AbstractLocalInterpolation,
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    s_idx: Array,
    ts_buf: Array,
    ys_buf: PyTree[Array],
    direction: Array,
    *,
    iteration: IterationPlan | None,
    it_st: IterationRuntimeState | None,
    decision_dtype: np.dtype[Any],
) -> tuple[Array, Array, PyTree[Array], IterationRuntimeState | None]:
    num_saves = save_ts.shape[0]
    not_stopped = (
        jnp.asarray(True, dtype=jnp.bool_) if it_st is None else ~it_st.stop_requested
    )
    in_bounds = s_idx < jnp.int32(num_saves)
    safe_idx = jnp.minimum(s_idx, jnp.int32(num_saves - 1))
    t_q = save_ts[safe_idx]
    should_write = (
        accepted & not_stopped & in_bounds & (direction * t_q <= direction * t_seg_end)
    )
    t_safe = jnp.where(should_write, t_q, t_prev)
    exact_end = (~ev_recorded) & (t_q == t_next)
    y_q = tree_where(exact_end, y1_full, interp.evaluate(t_safe))
    next_ts = write_once(ts_buf, safe_idx, t_q, should_write)
    next_ys = jax.tree.map(
        lambda b, v: write_once(b, safe_idx, v, should_write), ys_buf, y_q
    )
    next_it = _emit_output_iteration(
        iteration, it_st, s_idx, t_q, should_write, ev_recorded, decision_dtype
    )
    if next_it is not None and it_st is not None:
        next_it_dyn, next_it_static = eqx.partition(next_it, eqx.is_array)
        cur_it_dyn, _ = eqx.partition(it_st, eqx.is_array)
        next_it = eqx.combine(
            tree_where(should_write, next_it_dyn, cur_it_dyn), next_it_static
        )
    next_idx = jnp.where(should_write, s_idx + jnp.int32(1), s_idx)
    return next_idx, next_ts, next_ys, next_it


def _write_saves_scan(
    local_cls: type[AbstractLocalInterpolation],
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    dense_info: Any,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: PyTree[Array],
    direction: Array,
    *,
    iteration: IterationPlan | None,
    iter_state: IterationRuntimeState | None,
    decision_dtype: np.dtype[Any],
) -> tuple[Array, Array, PyTree[Array], IterationRuntimeState | None]:
    """Higher-order-AD-compatible scan fallback used only under nested JVP-over-VJP."""
    num_saves = save_ts.shape[0]
    interp = local_cls.from_local_data(t_prev, t_next, dense_info)

    def _scan_step(
        carry: tuple[Array, Array, PyTree[Array], IterationRuntimeState | None],
        _slot: Array,
    ) -> tuple[tuple[Array, Array, PyTree[Array], IterationRuntimeState | None], None]:
        s_idx, ts_buf, ys_buf, it_st = carry
        nxt = _write_one_save_slot(
            interp,
            t_prev,
            t_next,
            t_seg_end,
            y1_full,
            ev_recorded,
            accepted,
            save_ts,
            s_idx,
            ts_buf,
            ys_buf,
            direction,
            iteration=iteration,
            it_st=it_st,
            decision_dtype=decision_dtype,
        )
        return nxt, None

    final_carry, _ = jax.lax.scan(
        _scan_step,
        (save_index, save_ts_out, save_ys, iter_state),
        jnp.arange(num_saves, dtype=jnp.int32),
    )
    return final_carry


def _write_saves_up_to(
    local_cls: type[AbstractLocalInterpolation],
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    dense_info: Any,
    y1_full: PyTree[Array],
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: PyTree[Array],
    direction: Array,
    *,
    iteration: IterationPlan | None,
    iter_state: IterationRuntimeState | None,
    decision_dtype: np.dtype[Any],
    save_write_mode: _SaveWriteMode,
) -> tuple[Array, Array, PyTree[Array], IterationRuntimeState | None]:
    """Interpolate and write all pending ``save_ts`` up to ``t_seg_end`` in O(1) amortized."""
    if save_ts.shape[0] == 1:
        interp = local_cls.from_local_data(t_prev, t_next, dense_info)
        return _write_one_save_slot(
            interp,
            t_prev,
            t_next,
            t_seg_end,
            y1_full,
            ev_recorded,
            accepted,
            save_ts,
            save_index,
            save_ts_out,
            save_ys,
            direction,
            iteration=iteration,
            it_st=iter_state,
            decision_dtype=decision_dtype,
        )
    match save_write_mode:
        case "while":
            return _write_saves_while(
                local_cls,
                t_prev,
                t_next,
                t_seg_end,
                dense_info,
                y1_full,
                ev_recorded,
                accepted,
                save_ts,
                save_index,
                save_ts_out,
                save_ys,
                direction,
                iteration=iteration,
                iter_state=iter_state,
                decision_dtype=decision_dtype,
            )
        case "scan":
            return _write_saves_scan(
                local_cls,
                t_prev,
                t_next,
                t_seg_end,
                dense_info,
                y1_full,
                ev_recorded,
                accepted,
                save_ts,
                save_index,
                save_ts_out,
                save_ys,
                direction,
                iteration=iteration,
                iter_state=iter_state,
                decision_dtype=decision_dtype,
            )
        case "vjp":
            if iter_state is None:
                it_dyn: Any = None
                it_static: Any = None
            else:
                it_dyn, it_static = eqx.partition(iter_state, eqx.is_array)
            end_idx, next_ts, next_ys, next_it_dyn = _write_saves_vjp(
                local_cls,
                iteration,
                it_static,
                decision_dtype,
                t_prev,
                t_next,
                t_seg_end,
                dense_info,
                y1_full,
                ev_recorded,
                accepted,
                save_ts,
                save_index,
                save_ts_out,
                save_ys,
                direction,
                it_dyn,
            )
            next_it = None if it_static is None else eqx.combine(next_it_dyn, it_static)
            return end_idx, next_ts, next_ys, next_it
        case _:
            assert_never(save_write_mode)


def _record_dense_segment(
    dense_buf: _DenseBuffers | None,
    dense_index: Array,
    t_prev: Array,
    t_next: Array,
    t_seg_end: Array,
    ev_recorded: Array,
    dense_info: Any,
    accepted: Array,
    /,
) -> tuple[_DenseBuffers | None, Array, Array]:
    """Write one accepted dense segment and truncate its knot endpoint on event."""
    if dense_buf is None:
        return None, dense_index, jnp.asarray(False, dtype=jnp.bool_)
    cap = dense_buf.step_t0.shape[0]
    has_room = dense_index < jnp.int32(cap)
    overflow = accepted & (~has_room)
    do_write = accepted & has_room
    safe_idx = jnp.minimum(dense_index, jnp.int32(cap - 1))
    next_t0 = write_once(dense_buf.step_t0, safe_idx, t_prev, do_write)
    next_t1 = write_once(dense_buf.step_t1, safe_idx, t_next, do_write)
    next_local = jax.tree.map(
        lambda b, v: write_once(b, safe_idx, v, do_write),
        dense_buf.local_data,
        dense_info,
    )
    next_knots = write_once(dense_buf.knot_ts, safe_idx + jnp.int32(1), t_next, do_write)
    next_idx = dense_index + do_write.astype(jnp.int32)
    rb = rollback_saves_and_dense(
        event_time=t_seg_end,
        t_prev=t_prev,
        t_next=t_next,
        triggered=do_write & ev_recorded,
        knot_ts=next_knots,
        step_t0=next_t0,
        step_t1=next_t1,
        dense_index=next_idx,
    )
    out_knots = next_knots if rb.knot_ts is None else rb.knot_ts
    return (
        _DenseBuffers(
            knot_ts=out_knots, step_t0=next_t0, step_t1=next_t1, local_data=next_local
        ),
        next_idx,
        overflow,
    )


def _record_event_tape_slot(
    tape_buf: _EventTapeBuffers | None,
    num_events: Array,
    ev_recorded: Array,
    resolved: EventResolution,
    /,
) -> _EventTapeBuffers | None:
    if tape_buf is None:
        return None
    cap = tape_buf.event_indices.shape[0]
    safe_slot = jnp.minimum(num_events, jnp.int32(cap - 1))
    return _EventTapeBuffers(
        event_indices=write_once(
            tape_buf.event_indices, safe_slot, resolved.winning_index, ev_recorded
        ),
        event_times=write_once(
            tape_buf.event_times,
            safe_slot,
            resolved.event_time.astype(tape_buf.event_times.dtype),
            ev_recorded,
        ),
        states_before=write_once(
            tape_buf.states_before,
            safe_slot,
            jnp.asarray(resolved.pre_state),
            ev_recorded,
        ),
        states_after=write_once(
            tape_buf.states_after,
            safe_slot,
            jnp.asarray(resolved.post_state),
            ev_recorded,
        ),
        guard_residuals=write_once(
            tape_buf.guard_residuals, safe_slot, resolved.guard_residual, ev_recorded
        ),
        transversality=write_once(
            tape_buf.transversality, safe_slot, resolved.transversality, ev_recorded
        ),
        saltation_valid=write_once(
            tape_buf.saltation_valid, safe_slot, resolved.saltation_valid, ev_recorded
        ),
        determinant_signs=write_once(
            tape_buf.determinant_signs, safe_slot, resolved.determinant_sign, ev_recorded
        ),
        log_abs_determinants=write_once(
            tape_buf.log_abs_determinants,
            safe_slot,
            resolved.saltation_logdet,
            ev_recorded,
        ),
        log_jacobian_valid=write_once(
            tape_buf.log_jacobian_valid,
            safe_slot,
            resolved.log_jacobian_valid,
            ev_recorded,
        ),
        active=write_once(
            tape_buf.active,
            safe_slot,
            jnp.asarray(True, dtype=jnp.bool_),
            ev_recorded,
        ),
    )


def _update_step_iteration(
    iteration: IterationPlan | None,
    iter_state: IterationRuntimeState | None,
    *,
    active: Array,
    accepted: Array,
    num_steps_next: Array,
    num_accepted_next: Array,
    num_rejected_next: Array,
    step_status: Array,
    t_reported: Array,
    dt_val: Array,
    error_ratio: Array,
    ev_recorded: Array,
    nl_iters: Array,
    lin_iters: Array,
) -> IterationRuntimeState | None:
    if iteration is None or iter_state is None:
        return iter_state
    if iteration.granularity not in ("step", "attempt"):
        return iter_state
    emit = active if iteration.granularity == "attempt" else accepted
    ordinal = num_steps_next if iteration.granularity == "attempt" else num_accepted_next
    phase = jnp.where(
        accepted,
        jnp.int32(IterationPhase.COMMIT),
        jnp.int32(IterationPhase.ATTEMPT),
    )
    rec = IterationRecord(
        IterationCoordinates(
            phase,
            ordinal,
            attempt=num_steps_next,
            accepted=num_accepted_next,
            rejected=num_rejected_next,
            active=emit,
            committed=accepted,
        ),
        step_status,
        DifferentialIterationMetrics(
            time=t_reported,
            dt=dt_val,
            error_ratio=error_ratio,
            accepted=accepted,
            event_triggered=ev_recorded,
            nonlinear_iterations=nl_iters,
            linear_iterations=lin_iters,
            valid=is_temporal_okay(step_status),
        ),
    )
    allow_stop = active if iteration.granularity == "attempt" else accepted
    return update_iteration(iteration, iter_state, rec, allow_stop=allow_stop)


def _resolve_step_event_phase(
    event: DifferentialEvent | None,
    interp: Any,
    t_prev: Array,
    t_next: Array,
    y_prev: PyTree[Array],
    y1: PyTree[Array],
    args: Any,
    made_jump: Array,
    last_event_time: Array,
    num_events: Array,
    event_mask: Any,
    accepted: Array,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    tape_buf: _EventTapeBuffers | None,
    /,
) -> tuple[
    Array,
    PyTree[Array],
    Array,
    Array,
    Array,
    Array,
    Array,
    Any,
    _EventTapeBuffers | None,
]:
    """Run event detection, arbitration, reset, and tape recording for one step."""
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    if event is None:
        return (
            t_next,
            y1,
            false_b,
            false_b,
            false_b,
            false_b,
            last_event_time,
            event_mask,
            tape_buf,
        )
    ev_res = detect_and_resolve_events(
        event,
        interp,
        t_prev,
        t_next,
        y_prev,
        y1,
        args,
        made_jump=made_jump,
        last_event_time=last_event_time,
        vector_field=combined_rhs,
    )
    ev_triggered = accepted & ev_res.triggered
    ev_root_failed = accepted & ev_res.root_failed
    ev_cap_exceeded = ev_triggered & (num_events >= jnp.int32(event.maximum_events))
    ev_recorded = ev_triggered & (~ev_root_failed) & (~ev_cap_exceeded)
    ev_terminal = ev_recorded & ev_res.terminal
    t_star = ev_res.event_time.astype(t_next.dtype)
    t_seg_end = jnp.where(ev_recorded, t_star, t_next)
    y_after = tree_where(ev_recorded, ev_res.post_state, y1)
    next_last_ev = jnp.where(ev_recorded, t_star, last_event_time)
    next_mask = jax.tree.map(
        lambda old_m, new_m: old_m | (ev_recorded & new_m),
        event_mask,
        ev_res.event_mask,
    )
    next_tape = _record_event_tape_slot(tape_buf, num_events, ev_recorded, ev_res)
    return (
        t_seg_end,
        y_after,
        ev_recorded,
        ev_terminal,
        ev_root_failed,
        ev_cap_exceeded,
        next_last_ev,
        next_mask,
        next_tape,
    )


def _compute_step_status_and_done(
    *,
    hard_fail: Array,
    fail_status: Array,
    ev_root_failed: Array,
    ev_cap_exceeded: Array,
    dense_overflow: Array,
    ev_terminal: Array,
    iter_stopped: Array,
    reached_end: Array,
) -> tuple[Array, Array]:
    status = jnp.where(
        hard_fail,
        fail_status,
        jnp.where(
            ev_root_failed,
            temporal_status_array(TemporalStatus.EVENT_ROOT_FAILED),
            jnp.where(
                ev_cap_exceeded,
                temporal_status_array(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
                jnp.where(
                    dense_overflow,
                    temporal_status_array(TemporalStatus.SEGMENT_LIMIT_REACHED),
                    jnp.where(
                        ev_terminal,
                        temporal_status_array(TemporalStatus.EVENT_OCCURRED),
                        jnp.where(
                            iter_stopped,
                            temporal_status_array(TemporalStatus.ITERATION_STOPPED),
                            temporal_status_array(TemporalStatus.SUCCESS),
                        ),
                    ),
                ),
            ),
        ),
    )
    done = (
        hard_fail
        | ev_root_failed
        | ev_cap_exceeded
        | dense_overflow
        | ev_terminal
        | iter_stopped
        | reached_end
    )
    return status, done


def _evaluate_step_and_adapt(
    spec: _NativeStepSpec,
    state: _LoopState,
    active: Array,
    error_order: int,
    r_start: Array,
    r_end: Array,
    /,
) -> tuple[Any, Any, Array, Array, Array]:
    outcome = spec.solver.step(
        spec.ctx,
        state.t_prev,
        state.t_next,
        state.y,
        spec.args,
        state.solver_state,
        state.made_jump,
        right_at_start=r_start,
        right_at_end=r_end,
        dense=spec.need_dense,
    )
    step_failed = outcome.status != jnp.int32(TemporalStatus.SUCCESS)
    adapt = spec.controller.adapt_step_size(
        state.t_prev,
        state.t_next,
        state.y,
        outcome.y1,
        outcome.y_error,
        state.controller_state,
        error_order=error_order,
        t_final=spec.t1_clock,
        made_jump=state.made_jump,
        nonlinear_failed=step_failed,
        decision_dtype=spec.decision_dtype,
    )
    if spec.controller.is_adaptive:
        hard_fail = active & (adapt.status != jnp.int32(TemporalStatus.SUCCESS))
        fail_status = adapt.status
    else:
        hard_fail = active & (
            step_failed | (adapt.status != jnp.int32(TemporalStatus.SUCCESS))
        )
        fail_status = jnp.where(step_failed, outcome.status, adapt.status)
    accepted = active & adapt.keep_step & (~hard_fail)
    return outcome, adapt, hard_fail, fail_status, accepted


def _resolve_commit_status_and_iteration(
    spec: _NativeStepSpec,
    state: _LoopState,
    it_after_save: IterationRuntimeState | None,
    *,
    active: Array,
    commit_step: Array,
    outcome: Any,
    adapt: Any,
    hard_fail: Array,
    fail_status: Array,
    ev_recorded: Array,
    ev_terminal: Array,
    ev_root_failed: Array,
    ev_cap_exceeded: Array,
    dense_overflow: Array,
    next_t_prev: Array,
) -> tuple[Array, Array, Array, Array, Array, IterationRuntimeState | None]:
    zero_clock = jnp.asarray(0.0, dtype=spec.t1_clock.dtype)
    num_steps_next = state.num_steps + active.astype(jnp.int32)
    num_acc_next = state.num_accepted + commit_step.astype(jnp.int32)
    num_rej_next = state.num_rejected + (active & (~commit_step)).astype(jnp.int32)
    prelim_status, _ = _compute_step_status_and_done(
        hard_fail=hard_fail,
        fail_status=fail_status,
        ev_root_failed=ev_root_failed,
        ev_cap_exceeded=ev_cap_exceeded,
        dense_overflow=dense_overflow,
        ev_terminal=ev_terminal,
        iter_stopped=jnp.asarray(False, dtype=jnp.bool_),
        reached_end=jnp.asarray(False, dtype=jnp.bool_),
    )
    next_iter = _update_step_iteration(
        spec.iteration,
        it_after_save,
        active=active,
        accepted=commit_step,
        num_steps_next=num_steps_next,
        num_accepted_next=num_acc_next,
        num_rejected_next=num_rej_next,
        step_status=prelim_status,
        t_reported=jnp.where(commit_step, next_t_prev, state.t_next),
        dt_val=state.t_next - state.t_prev,
        error_ratio=jnp.asarray(adapt.error_ratio, dtype=spec.decision_dtype),
        ev_recorded=ev_recorded,
        nl_iters=outcome.nonlinear_iterations,
        lin_iters=outcome.linear_iterations,
    )
    iter_stopped = (
        jnp.asarray(False, dtype=jnp.bool_)
        if next_iter is None
        else (active & next_iter.stop_requested)
    )
    reached_end = commit_step & (
        spec.direction * (spec.t1_clock - next_t_prev) <= zero_clock
    )
    step_status, step_done = _compute_step_status_and_done(
        hard_fail=hard_fail,
        fail_status=fail_status,
        ev_root_failed=ev_root_failed,
        ev_cap_exceeded=ev_cap_exceeded,
        dense_overflow=dense_overflow,
        ev_terminal=ev_terminal,
        iter_stopped=iter_stopped,
        reached_end=reached_end,
    )
    return (
        step_status,
        step_done,
        num_steps_next,
        num_acc_next,
        num_rej_next,
        next_iter,
    )


def _commit_native_step(
    spec: _NativeStepSpec,
    state: _LoopState,
    buffers: _LoopBuffers,
    active: Array,
    outcome: Any,
    adapt: Any,
    hard_fail: Array,
    fail_status: Array,
    event_phase: tuple[Array, PyTree[Array], Array, Array, Array, Array, Array, Any, Any],
    commit_step: Array,
    /,
) -> tuple[_LoopState, _LoopBuffers]:
    (
        t_seg_end,
        y_after,
        ev_recorded,
        ev_terminal,
        ev_root_failed,
        ev_cap_exceeded,
        next_last_ev,
        next_mask,
        next_tape,
    ) = event_phase
    clock_dtype = spec.t1_clock.dtype
    next_save_idx, next_save_ts, next_save_ys, it_after_save = _write_saves_up_to(
        spec.solver.interpolation_cls,
        state.t_prev,
        state.t_next,
        t_seg_end,
        outcome.dense_info,
        outcome.y1,
        ev_recorded,
        commit_step,
        spec.save_ts,
        state.save_index,
        buffers.save_ts_out,
        buffers.save_ys,
        spec.direction,
        iteration=spec.iteration,
        iter_state=state.iter_state,
        decision_dtype=spec.decision_dtype,
        save_write_mode=spec.save_write_mode,
    )
    next_dense, next_dense_idx, dense_overflow = _record_dense_segment(
        buffers.dense,
        state.dense_index,
        state.t_prev,
        state.t_next,
        t_seg_end,
        ev_recorded,
        outcome.dense_info,
        commit_step,
    )
    next_adapt = (
        adapt
        if spec.event is None
        else _retarget_after_nonterminal_event(
            spec, state, outcome, adapt, t_seg_end, ev_recorded & (~ev_terminal)
        )
    )
    next_t_prev = jnp.where(
        commit_step,
        jnp.where(ev_recorded, t_seg_end, adapt.t0_next.astype(clock_dtype)),
        state.t_prev,
    )
    step_status, step_done, num_steps_next, num_acc_next, num_rej_next, next_iter = (
        _resolve_commit_status_and_iteration(
            spec,
            state,
            it_after_save,
            active=active,
            commit_step=commit_step,
            outcome=outcome,
            adapt=adapt,
            hard_fail=hard_fail,
            fail_status=fail_status,
            ev_recorded=ev_recorded,
            ev_terminal=ev_terminal,
            ev_root_failed=ev_root_failed,
            ev_cap_exceeded=ev_cap_exceeded,
            dense_overflow=dense_overflow,
            next_t_prev=next_t_prev,
        )
    )
    next_state = _LoopState(
        t_prev=next_t_prev,
        t_next=next_adapt.t1_next.astype(clock_dtype),
        y=tree_where(commit_step, y_after, state.y),
        solver_state=tree_where(commit_step, outcome.solver_state, state.solver_state),
        controller_state=next_adapt.controller_state,
        made_jump=adapt.made_jump | ev_recorded,
        status=step_status,
        done=step_done,
        num_steps=num_steps_next,
        num_accepted=num_acc_next,
        num_rejected=num_rej_next,
        num_nl=state.num_nl
        + jnp.where(active, outcome.nonlinear_iterations, jnp.int32(0)),
        num_lin=state.num_lin
        + jnp.where(active, outcome.linear_iterations, jnp.int32(0)),
        num_events=state.num_events + ev_recorded.astype(jnp.int32),
        save_index=next_save_idx,
        dense_index=next_dense_idx,
        last_event_time=next_last_ev,
        event_mask=next_mask,
        event_terminal=state.event_terminal | ev_terminal,
        event_cap_exceeded=state.event_cap_exceeded | ev_cap_exceeded,
        iter_state=next_iter,
    )
    next_buffers = _LoopBuffers(
        save_ts_out=next_save_ts,
        save_ys=next_save_ys,
        dense=next_dense,
        event_tape=next_tape,
    )
    return next_state, next_buffers


def _make_native_step_fn(
    spec: _NativeStepSpec, /
) -> Callable[[_LoopState, _LoopBuffers, Array], tuple[_LoopState, _LoopBuffers, Array]]:
    """Build the single-step transition returning ``(next_state, next_buffers, committed)``."""
    error_order = (
        spec.solver.capabilities.embedded_order or spec.solver.capabilities.order or 1
    )
    zero_clock = jnp.asarray(0.0, dtype=spec.t1_clock.dtype)
    forward = spec.direction >= zero_clock
    r_start = forward
    r_end = ~forward

    def step_with_accept(
        state: _LoopState,
        buffers: _LoopBuffers,
        active: Array,
    ) -> tuple[_LoopState, _LoopBuffers, Array]:
        outcome, adapt, hard_fail, fail_status, accepted = _evaluate_step_and_adapt(
            spec, state, active, error_order, r_start, r_end
        )
        interp = spec.solver.interpolation_cls.from_local_data(
            state.t_prev, state.t_next, outcome.dense_info
        )
        event_phase = _resolve_step_event_phase(
            spec.event,
            interp,
            state.t_prev,
            state.t_next,
            state.y,
            outcome.y1,
            spec.args,
            state.made_jump,
            state.last_event_time,
            state.num_events,
            state.event_mask,
            accepted,
            spec.combined_rhs,
            buffers.event_tape,
        )
        # Never commit state, saves, or dense segments past an unapplied/failed event.
        commit_step = accepted & ~(event_phase[5] | event_phase[4])
        next_state, next_buffers = _commit_native_step(
            spec,
            state,
            buffers,
            active,
            outcome,
            adapt,
            hard_fail,
            fail_status,
            event_phase,
            commit_step,
        )
        return next_state, next_buffers, commit_step

    return step_with_accept


def _extract_raw_output(
    final_state: _LoopState,
    final_buffers: _LoopBuffers,
    t1_clock: Array,
    direction: Array,
    /,
) -> _RawSolveOutput:
    zero_clock = jnp.asarray(0.0, dtype=t1_clock.dtype)
    hit_max = (
        (~final_state.done)
        & (final_state.status == jnp.int32(TemporalStatus.SUCCESS))
        & (direction * (t1_clock - final_state.t_prev) > zero_clock)
    )
    final_status = jnp.where(
        hit_max,
        temporal_status_array(TemporalStatus.MAX_STEPS_REACHED),
        final_state.status,
    )
    return _RawSolveOutput(
        save_ts_out=final_buffers.save_ts_out,
        save_ys=final_buffers.save_ys,
        terminal_time=final_state.t_prev,
        terminal_state=final_state.y,
        dense_buffers=final_buffers.dense,
        dense_segments=final_state.dense_index,
        status=final_status,
        num_steps=final_state.num_steps,
        num_accepted=final_state.num_accepted,
        num_rejected=final_state.num_rejected,
        num_nl=final_state.num_nl,
        num_lin=final_state.num_lin,
        num_events=final_state.num_events,
        event_mask=final_state.event_mask,
        event_tape_buffers=final_buffers.event_tape,
        event_terminal=final_state.event_terminal,
        event_cap_exceeded=final_state.event_cap_exceeded,
        iter_state=final_state.iter_state,
    )


def _evaluate_saves_from_segments(
    local_cls: type[AbstractLocalInterpolation],
    t0: Array,
    y0: PyTree[Array],
    save_ts: Array,
    direction: Array,
    final_t: Array,
    num_segs: Array,
    segments: _FrozenSegmentOutputs,
    *,
    dense: bool,
) -> tuple[Array, PyTree[Array], _DenseBuffers | None]:
    """Evaluate all ``save_ts`` in one vectorized pass from recorded replay segments."""
    cap = segments.step_t0.shape[0]
    clock_dtype = t0.dtype
    seg_active = jnp.arange(cap, dtype=jnp.int32) < num_segs
    knot_ts = jnp.concatenate(
        (
            jnp.reshape(t0, (1,)),
            jnp.where(
                seg_active,
                segments.t_seg_end,
                jnp.asarray(jnp.inf, dtype=clock_dtype),
            ),
        ),
        axis=0,
    )
    active_knots = jnp.arange(cap + 1, dtype=jnp.int32) <= num_segs
    signed_knots = jnp.where(
        active_knots,
        direction * knot_ts,
        jnp.asarray(jnp.inf, dtype=clock_dtype),
    )
    raw_idx = jnp.searchsorted(signed_knots, direction * save_ts, side="left").astype(
        jnp.int32
    )
    max_seg = jnp.maximum(num_segs - jnp.int32(1), jnp.int32(0))
    seg_indices = jnp.clip(raw_idx - jnp.int32(1), jnp.int32(0), max_seg)

    def eval_one(t_q: Array, idx: Array) -> tuple[Array, PyTree[Array]]:
        at_start = t_q == t0
        in_interval = at_start | (
            (num_segs > jnp.int32(0)) & (direction * t_q <= direction * final_t)
        )
        y1_i = jax.tree.map(lambda a: a[idx], segments.y1)
        if segments.dense_info is None:
            y_val = tree_where(at_start, y0, y1_i)
        else:
            t0_i = segments.step_t0[idx]
            t1_i = segments.step_t1[idx]
            ev_i = segments.ev_recorded[idx]
            di_i = jax.tree.map(lambda a: a[idx], segments.dense_info)
            interp_i = local_cls.from_local_data(t0_i, t1_i, di_i)
            t_safe = jnp.where(in_interval & (~at_start), t_q, t0_i)
            exact_end = (~ev_i) & (t_q == t1_i)
            y_seg = tree_where(exact_end, y1_i, interp_i.evaluate(t_safe))
            y_val = tree_where(at_start, y0, y_seg)
        t_out = jnp.where(in_interval, t_q, jnp.asarray(jnp.nan, dtype=clock_dtype))
        y_out = jax.tree.map(
            lambda v: jnp.where(in_interval, v, jnp.asarray(jnp.nan, dtype=v.dtype)),
            y_val,
        )
        return t_out, y_out

    save_ts_out, save_ys = jax.vmap(eval_one)(save_ts, seg_indices)
    dense_buf = (
        _DenseBuffers(
            knot_ts=knot_ts,
            step_t0=segments.step_t0,
            step_t1=segments.step_t1,
            local_data=segments.dense_info,
        )
        if dense
        else None
    )
    return save_ts_out, save_ys, dense_buf


def _make_frozen_replay_step(
    spec: _NativeStepSpec,
    t1_clock: Array,
    /,
) -> Callable[
    [tuple[_ReplayState, _EventTapeBuffers | None], Array, Array, Array, Array],
    tuple[tuple[_ReplayState, _EventTapeBuffers | None], _FrozenSegmentOutputs],
]:
    forward = spec.direction >= jnp.asarray(0.0, dtype=t1_clock.dtype)
    r_start = forward
    r_end = ~forward

    def replay_step(
        carry: tuple[_ReplayState, _EventTapeBuffers | None],
        t0_k: Array,
        t1_k: Array,
        active_k: Array,
        jump_k: Array,
    ) -> tuple[tuple[_ReplayState, _EventTapeBuffers | None], _FrozenSegmentOutputs]:
        rst, tape_buf = carry
        # Keep start time live from t0 / event roots, and end time live at t1.
        # Compute stop_gradient(t1_clock) inside replay_step so eager and traced
        # linearizations close over identical constant lists.
        t0_eff = jnp.where(active_k, rst.t_curr, t0_k)
        is_final_step = active_k & (t1_k == jax.lax.stop_gradient(t1_clock))
        t1_eff = jnp.where(is_final_step, t1_clock, t1_k)
        outcome = spec.solver.step(
            spec.ctx,
            t0_eff,
            t1_eff,
            rst.y,
            spec.args,
            rst.solver_state,
            jump_k,
            right_at_start=r_start,
            right_at_end=r_end,
            dense=spec.need_dense,
        )
        interp = spec.solver.interpolation_cls.from_local_data(
            t0_eff, t1_eff, outcome.dense_info
        )
        (
            t_seg_end,
            y_after,
            ev_rec,
            ev_term,
            _,
            _,
            next_last_ev,
            next_mask,
            next_tape,
        ) = _resolve_step_event_phase(
            spec.event,
            interp,
            t0_eff,
            t1_eff,
            rst.y,
            outcome.y1,
            spec.args,
            jump_k,
            rst.last_event_time,
            rst.num_events,
            rst.event_mask,
            active_k,
            spec.combined_rhs,
            tape_buf,
        )
        next_rst = _ReplayState(
            t_curr=jnp.where(active_k, t_seg_end, rst.t_curr),
            y=tree_where(active_k, y_after, rst.y),
            solver_state=tree_where(active_k, outcome.solver_state, rst.solver_state),
            dense_index=rst.dense_index + active_k.astype(jnp.int32),
            num_events=rst.num_events + ev_rec.astype(jnp.int32),
            last_event_time=next_last_ev,
            event_mask=next_mask,
            event_terminal=rst.event_terminal | ev_term,
        )
        seg_out = _FrozenSegmentOutputs(
            step_t0=t0_eff,
            step_t1=t1_eff,
            t_seg_end=t_seg_end,
            dense_info=outcome.dense_info if spec.need_dense else None,
            y1=outcome.y1,
            ev_recorded=ev_rec,
        )
        return (next_rst, next_tape), seg_out

    return replay_step


def _run_frozen_replay_single(
    adjoint: FrozenScheduleReplayAdjoint,
    spec: _NativeStepSpec,
    t0: Array,
    init_state: _LoopState,
    init_buffers: _LoopBuffers,
    step_with_accept: Callable[
        [_LoopState, _LoopBuffers, Array], tuple[_LoopState, _LoopBuffers, Array]
    ],
    *,
    dense: bool,
    max_steps: int | None,
) -> _RawSolveOutput:
    def cond_fn(carry: tuple[_LoopState, _LoopBuffers]) -> Array:
        st, _ = carry
        return (~st.done) & (st.status == jnp.int32(TemporalStatus.SUCCESS))

    def adaptive_step(
        carry: tuple[_LoopState, _LoopBuffers], active: Array
    ) -> AdaptiveStepOutcome:
        st, bufs = carry
        next_st, next_bufs, accepted = step_with_accept(st, bufs, active)
        return AdaptiveStepOutcome(
            carry=(next_st, next_bufs),
            t0=st.t_prev,
            t1=st.t_next,
            accepted=accepted,
            made_jump=st.made_jump,
        )

    init_replay_state = _ReplayState(
        t_curr=t0,
        y=init_state.y,
        solver_state=init_state.solver_state,
        dense_index=init_state.dense_index,
        num_events=init_state.num_events,
        last_event_time=init_state.last_event_time,
        event_mask=init_state.event_mask,
        event_terminal=init_state.event_terminal,
    )
    replay_step = _make_frozen_replay_step(spec, spec.t1_clock)

    def extract_primal(carry: tuple[_LoopState, _LoopBuffers]) -> _RawSolveOutput:
        return _extract_raw_output(carry[0], carry[1], spec.t1_clock, spec.direction)

    def extract_replay(
        carry: tuple[_ReplayState, _EventTapeBuffers | None],
        segments: _FrozenSegmentOutputs,
    ) -> _RawSolveOutput:
        rst, tape_buf = carry
        save_ts_out, save_ys, dense_buf = _evaluate_saves_from_segments(
            spec.solver.interpolation_cls,
            t0,
            # At t0 requested history retains the pre-reset state, even if the
            # initial predicate has already changed the replay's terminal state.
            jax.tree.map(lambda leaf: leaf[0], init_buffers.save_ys),
            spec.save_ts,
            spec.direction,
            rst.t_curr,
            rst.dense_index,
            segments,
            dense=dense,
        )
        zero_i = jnp.int32(0)
        false_b = jnp.asarray(False, dtype=jnp.bool_)
        return _RawSolveOutput(
            save_ts_out=save_ts_out,
            save_ys=save_ys,
            terminal_time=rst.t_curr,
            terminal_state=rst.y,
            dense_buffers=dense_buf,
            dense_segments=rst.dense_index,
            status=temporal_status_array(TemporalStatus.SUCCESS),
            num_steps=zero_i,
            num_accepted=zero_i,
            num_rejected=zero_i,
            num_nl=zero_i,
            num_lin=zero_i,
            num_events=rst.num_events,
            event_mask=rst.event_mask,
            event_tape_buffers=tape_buf,
            event_terminal=rst.event_terminal,
            event_cap_exceeded=false_b,
            iter_state=init_state.iter_state if spec.iteration is not None else None,
        )

    return run_frozen_schedule_replay(
        cond_fn,
        adaptive_step,
        (init_state, init_buffers),
        replay_step,
        (init_replay_state, init_buffers.event_tape),
        max_steps=max_steps,
        replay_mode=adjoint.replay_mode,
        block_size=adjoint.block_size,
        schedule=adjoint.schedule,
        extract_primal_output=extract_primal,
        extract_replay_output=extract_replay,
        adaptive=True,
        collect_step_outputs=True,
    )


def _run_forward_only_single(
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController,
    ctx: TemporalStepContext,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    t1: Array,
    y0: PyTree[Array],
    args: Any,
    save_ts: Array,
    *,
    dt0: ArrayLike | None,
    event: DifferentialEvent | None,
    dense: bool,
    need_dense: bool,
    max_steps: int | None,
    decision_dtype: np.dtype[Any],
    iteration: IterationPlan | None,
) -> _RawSolveOutput:
    direction = jnp.where(
        t1 >= t0,
        jnp.asarray(1.0, dtype=t0.dtype),
        jnp.asarray(-1.0, dtype=t0.dtype),
    )
    init_state, init_buffers = _init_loop_state_and_buffers(
        solver,
        controller,
        ctx,
        combined_rhs,
        t0,
        t1,
        y0,
        args,
        save_ts,
        dt0=dt0,
        event=event,
        dense=dense,
        max_steps=max_steps,
        decision_dtype=decision_dtype,
        iteration=iteration,
    )
    spec = _NativeStepSpec(
        solver=solver,
        controller=controller,
        ctx=ctx,
        combined_rhs=combined_rhs,
        t1_clock=t1,
        direction=direction,
        args=args,
        save_ts=save_ts,
        event=event,
        decision_dtype=decision_dtype,
        iteration=iteration,
        need_dense=need_dense,
        save_write_mode="while",
    )
    step_with_accept = _make_native_step_fn(spec)

    def cond_fn(st: _LoopState) -> Array:
        return (~st.done) & (st.status == jnp.int32(TemporalStatus.SUCCESS))

    def step_fn(
        st: _LoopState, bufs: _LoopBuffers, active: Array
    ) -> tuple[_LoopState, _LoopBuffers]:
        next_st, next_bufs, _ = step_with_accept(st, bufs, active)
        return next_st, next_bufs

    final_st, final_bufs = run_forward_mode_loop(
        cond_fn, step_fn, init_state, init_buffers, max_steps=max_steps
    )
    return _extract_raw_output(final_st, final_bufs, t1, direction)


def _run_backsolve_single(
    adjoint: BacksolveAdjoint,
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController,
    ctx: TemporalStepContext,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    t1: Array,
    y0: PyTree[Array],
    args: Any,
    save_ts: Array,
    *,
    dt0: ArrayLike | None,
    need_dense: bool,
    max_steps: int | None,
    decision_dtype: np.dtype[Any],
    precision: TemporalPrecisionPolicy,
    iteration: IterationPlan | None,
) -> _RawSolveOutput:
    stopped_save_ts = jax.lax.stop_gradient(save_ts)
    rev_solver: AbstractTemporalSolver = (
        solver if adjoint.solver is None else adjoint.solver
    )
    rev_controller: AbstractDifferentialStepController = (
        controller if adjoint.stepsize_controller is None else adjoint.stepsize_controller
    )
    rev_dt0 = dt0 if adjoint.dt0 is None else adjoint.dt0
    rev_max_steps = max_steps if adjoint.max_steps is None else adjoint.max_steps
    aug_rhs = backsolve_augmented_rhs(combined_rhs)
    rev_ctx = TemporalStepContext(drift=aug_rhs, precision=precision)

    def solve_primal(
        t0_v: Array, t1_v: Array, y0_v: PyTree[Array], args_v: Any
    ) -> _BacksolvePrimalOutput:
        raw = _run_forward_only_single(
            solver,
            controller,
            ctx,
            combined_rhs,
            t0_v,
            t1_v,
            y0_v,
            args_v,
            stopped_save_ts,
            dt0=dt0,
            event=None,
            dense=False,
            need_dense=need_dense,
            max_steps=max_steps,
            decision_dtype=decision_dtype,
            iteration=iteration,
        )
        return _BacksolvePrimalOutput(
            records={
                "requested": BacksolveSaveRecord(ts=raw.save_ts_out, ys=raw.save_ys),
                "terminal": BacksolveSaveRecord(
                    ts=raw.terminal_time, ys=raw.terminal_state
                ),
            },
            aux=raw,
        )

    def integrate_reverse(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[PyTree[Array], PyTree[Array], Any],
        args_v: Any,
    ) -> tuple[PyTree[Array], PyTree[Array], Any]:
        rev_raw = _run_forward_only_single(
            rev_solver,
            rev_controller,
            rev_ctx,
            aug_rhs,
            t_hi,
            t_lo,
            aug_state,
            args_v,
            jnp.reshape(t_lo, (1,)),
            dt0=rev_dt0,
            event=None,
            dense=False,
            need_dense=False,
            max_steps=rev_max_steps,
            decision_dtype=decision_dtype,
            iteration=None,
        )
        return jax.tree.map(
            lambda leaf: eqx.error_if(
                leaf,
                ~is_temporal_okay(rev_raw.status),
                "BacksolveAdjoint reverse integration did not reach the previous saved time.",
            ),
            rev_raw.terminal_state,
        )

    result: _BacksolvePrimalOutput = run_backsolve_adjoint(
        solve_primal, integrate_reverse, t0, t1, y0, args, rhs=combined_rhs
    )
    requested = result.records["requested"]
    terminal = result.records["terminal"]
    return eqx.tree_at(
        lambda raw: (raw.save_ts_out, raw.save_ys, raw.terminal_time, raw.terminal_state),
        result.aux,
        (requested.ts, requested.ys, terminal.ts, terminal.ys),
    )


def _run_implicit_single(
    adjoint: ImplicitAdjoint,
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController,
    ctx: TemporalStepContext,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: Array,
    t1: Array,
    y0: PyTree[Array],
    args: Any,
    save_ts: Array,
    *,
    dt0: ArrayLike | None,
    event: DifferentialEvent | None,
    dense: bool,
    need_dense: bool,
    max_steps: int | None,
    decision_dtype: np.dtype[Any],
    iteration: IterationPlan | None,
) -> _RawSolveOutput:
    def solve_primal(y0_s: PyTree[Array], args_s: Any) -> SteadyStatePrimalResult:
        raw = _run_forward_only_single(
            solver,
            controller,
            ctx,
            combined_rhs,
            t0,
            t1,
            y0_s,
            args_s,
            save_ts,
            dt0=dt0,
            event=event,
            dense=dense,
            need_dense=need_dense,
            max_steps=max_steps,
            decision_dtype=decision_dtype,
            iteration=iteration,
        )
        return SteadyStatePrimalResult(
            y_star=raw.terminal_state, t_star=raw.terminal_time, aux=raw
        )

    res: SteadyStatePrimalResult = run_implicit_steady_state(
        combined_rhs,
        solve_primal,
        y0,
        args,
        linear_policy=adjoint.linear_policy,
    )
    raw_aux: _RawSolveOutput = res.aux
    # Preserve exact IFT sensitivity on any save slot matching the terminal equilibrium time.
    at_terminal = raw_aux.save_ts_out == res.t_star

    def attach_terminal_grad(saved_leaf: Array, term_leaf: Array) -> Array:
        mask = at_terminal.reshape((at_terminal.shape[0],) + (1,) * (saved_leaf.ndim - 1))
        return jnp.where(mask, term_leaf[None, ...], saved_leaf)

    save_ys = jax.tree.map(attach_terminal_grad, raw_aux.save_ys, res.y_star)
    return eqx.tree_at(
        lambda out: (out.save_ys, out.terminal_time, out.terminal_state),
        raw_aux,
        (save_ys, res.t_star, res.y_star),
    )


def _replace_loop_y(st: _LoopState, new_y: PyTree[Array], /) -> _LoopState:
    return _LoopState(
        t_prev=st.t_prev,
        t_next=st.t_next,
        y=new_y,
        solver_state=st.solver_state,
        controller_state=st.controller_state,
        made_jump=st.made_jump,
        status=st.status,
        done=st.done,
        num_steps=st.num_steps,
        num_accepted=st.num_accepted,
        num_rejected=st.num_rejected,
        num_nl=st.num_nl,
        num_lin=st.num_lin,
        num_events=st.num_events,
        save_index=st.save_index,
        dense_index=st.dense_index,
        last_event_time=st.last_event_time,
        event_mask=st.event_mask,
        event_terminal=st.event_terminal,
        event_cap_exceeded=st.event_cap_exceeded,
        iter_state=st.iter_state,
    )


def _build_checkpoint_cast_restore(
    precision: TemporalPrecisionPolicy,
    init_state: _LoopState,
    /,
) -> tuple[Callable[[Any], Any] | None, Callable[[Any], Any] | None]:
    """Build checkpoint dtype cast/restore closures when ``checkpoint_dtype`` differs."""
    if precision.checkpoint_dtype is None:
        return None, None

    def _cast_leaf(leaf: Array) -> Array:
        casted = precision.checkpoint(leaf)
        if not jnp.iscomplexobj(leaf) and jnp.iscomplexobj(casted):
            return leaf.astype(np.empty((), dtype=casted.dtype).real.dtype)
        return casted

    y_leaves = jax.tree.leaves(init_state.y)
    cast_leaves = [_cast_leaf(leaf) for leaf in y_leaves]
    if all(
        orig.dtype == cast.dtype for orig, cast in zip(y_leaves, cast_leaves, strict=True)
    ):
        return None, None

    y_dtypes = jax.tree.map(lambda leaf: leaf.dtype, init_state.y)

    def _cast_loop_state(st: _LoopState) -> _LoopState:
        return _replace_loop_y(st, jax.tree.map(_cast_leaf, st.y))

    def _restore_loop_state(st: _LoopState) -> _LoopState:
        restored_y = jax.tree.map(
            lambda leaf, dt: jnp.asarray(leaf, dtype=dt), st.y, y_dtypes
        )
        return _replace_loop_y(st, restored_y)

    return _cast_loop_state, _restore_loop_state


def _run_online_binomial_single(
    adjoint: OnlineBinomialAdjoint,
    precision: TemporalPrecisionPolicy,
    t1_clock: Array,
    direction: Array,
    init_state: _LoopState,
    init_buffers: _LoopBuffers,
    step_with_accept: Callable[
        [_LoopState, _LoopBuffers, Array], tuple[_LoopState, _LoopBuffers, Array]
    ],
    *,
    max_steps: int | None,
) -> _RawSolveOutput:
    def cond_fn(st: _LoopState) -> Array:
        return (~st.done) & (st.status == jnp.int32(TemporalStatus.SUCCESS))

    def step_fn(
        st: _LoopState, bufs: _LoopBuffers, active: Array
    ) -> tuple[_LoopState, _LoopBuffers]:
        next_st, next_bufs, _ = step_with_accept(st, bufs, active)
        return next_st, next_bufs

    ckpt_cast, ckpt_restore = _build_checkpoint_cast_restore(precision, init_state)
    final_st, final_bufs = run_online_binomial_loop(
        cond_fn,
        step_fn,
        init_state,
        init_buffers,
        max_steps=max_steps,
        checkpoints=adjoint.checkpoints,
        budget_strategy=adjoint.budget_strategy,
        checkpoint_cast=ckpt_cast,
        checkpoint_restore=ckpt_restore,
    )
    return _extract_raw_output(final_st, final_bufs, t1_clock, direction)


def _select_save_write_mode(
    adjoint: AbstractTemporalAdjoint,
    max_steps: int | None,
    init_state: _LoopState,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0_clock: Array,
    t1_clock: Array,
    y0: PyTree[Array],
    args: Any,
    save_ts: Array,
    /,
) -> _SaveWriteMode:
    if (
        not isinstance(adjoint, OnlineBinomialAdjoint)
        or adjoint.resolve_checkpoints(max_steps) is None
    ):
        return "while"
    if save_ts.shape[0] <= 1:
        return "vjp"
    if _has_active_jvp_trace((init_state, t0_clock, t1_clock, y0, args, save_ts)):
        return "scan"
    rhs_cc = eqx.filter_closure_convert(combined_rhs, t0_clock, y0, args)
    rhs_dyn, _ = eqx.partition(rhs_cc, eqx.is_array)
    if _has_active_jvp_trace(rhs_dyn):
        return "scan"
    return "vjp"


def _integrate_native_single(
    prepared: _PreparedNativeSolve,
    ctx: TemporalStepContext,
    combined_rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    y0: PyTree[Array],
    args: Any,
    backend_event: DifferentialEvent | None,
    *,
    dt0: ArrayLike | None,
    dense: bool,
    max_steps: int | None,
    iteration: IterationPlan | None,
) -> _RawSolveOutput:
    """Execute one single-path native solve across all five differentiation policies."""
    adjoint = prepared.adjoint
    base = (
        prepared.solver,
        prepared.controller,
        ctx,
        combined_rhs,
        prepared.t0_clock,
        prepared.t1_clock,
        y0,
        args,
        prepared.save_ts,
    )
    common_kw: dict[str, Any] = {
        "dt0": dt0,
        "need_dense": True,
        "max_steps": max_steps,
        "decision_dtype": prepared.decision_dtype,
    }
    if isinstance(adjoint, BacksolveAdjoint):
        return _run_backsolve_single(
            adjoint, *base, precision=prepared.precision, iteration=iteration, **common_kw
        )
    if isinstance(adjoint, ImplicitAdjoint):
        return _run_implicit_single(
            adjoint,
            *base,
            event=backend_event,
            dense=dense,
            iteration=iteration,
            **common_kw,
        )
    if isinstance(adjoint, ForwardModeAdjoint):
        return _run_forward_only_single(
            *base, event=backend_event, dense=dense, iteration=iteration, **common_kw
        )

    direction = jnp.where(
        prepared.t1_clock >= prepared.t0_clock,
        jnp.asarray(1.0, dtype=prepared.t0_clock.dtype),
        jnp.asarray(-1.0, dtype=prepared.t0_clock.dtype),
    )
    init_state, init_buffers = _init_loop_state_and_buffers(
        *base,
        dt0=dt0,
        event=backend_event,
        dense=dense,
        max_steps=max_steps,
        decision_dtype=prepared.decision_dtype,
        iteration=iteration,
    )
    save_write_mode = _select_save_write_mode(
        adjoint,
        max_steps,
        init_state,
        combined_rhs,
        prepared.t0_clock,
        prepared.t1_clock,
        y0,
        args,
        prepared.save_ts,
    )
    spec = _NativeStepSpec(
        solver=prepared.solver,
        controller=prepared.controller,
        ctx=ctx,
        combined_rhs=combined_rhs,
        t1_clock=prepared.t1_clock,
        direction=direction,
        args=args,
        save_ts=prepared.save_ts,
        event=backend_event,
        decision_dtype=prepared.decision_dtype,
        iteration=iteration,
        need_dense=True,
        save_write_mode=save_write_mode,
    )
    step_with_accept = _make_native_step_fn(spec)
    if isinstance(adjoint, FrozenScheduleReplayAdjoint):
        return _run_frozen_replay_single(
            adjoint,
            spec,
            prepared.t0_clock,
            init_state,
            init_buffers,
            step_with_accept,
            dense=dense,
            max_steps=max_steps,
        )
    if isinstance(adjoint, OnlineBinomialAdjoint):
        return _run_online_binomial_single(
            adjoint,
            prepared.precision,
            prepared.t1_clock,
            direction,
            init_state,
            init_buffers,
            step_with_accept,
            max_steps=max_steps,
        )
    raise TypeError(f"Unsupported native temporal adjoint {type(adjoint).__name__}.")


# ---------------------------------------------------------------------------
# Solution assembly helpers
# ---------------------------------------------------------------------------


def _valid_state_mask(times: Array, states: Any, /, *, sample_ndim: int) -> Array:
    if eqx.is_array_like(states):
        arr = jnp.asarray(states)
        state_axes = tuple(range(sample_ndim + 1, arr.ndim))
        finite = jnp.isfinite(arr)
        if state_axes:
            finite = jnp.all(finite, axis=state_axes)
        return jnp.isfinite(times) & finite
    leaf_ok = tuple(
        jnp.all(jnp.isfinite(leaf), axis=tuple(range(sample_ndim + 1, leaf.ndim)))
        for leaf in jax.tree.leaves(states)
    )
    return jnp.isfinite(times) & jnp.all(jnp.stack(leaf_ok), axis=0)


def _assemble_hybrid_event_tape(
    raw: _RawSolveOutput,
    event: DifferentialEvent | None,
    state_adapter: _PreparedStateAdapter,
    precision: TemporalPrecisionPolicy,
    sample_shape: tuple[int, ...],
    /,
) -> HybridEventTape | None:
    if event is None or raw.event_tape_buffers is None or state_adapter.tree_mode:
        return None
    tb = raw.event_tape_buffers
    rank = len(sample_shape) + 1
    before = precision.output(state_adapter.unpack_values(tb.states_before, rank))
    after = precision.output(state_adapter.unpack_values(tb.states_after, rank))
    policy = HybridReplayPolicy(
        event.maximum_events,
        grazing_tolerance=event.grazing_tolerance,
        simultaneous_tolerance=event.simultaneous_tolerance,
    )
    return HybridEventTape(
        event_indices=tb.event_indices,
        event_times=tb.event_times,
        states_before=jnp.asarray(before),
        states_after=jnp.asarray(after),
        guard_residuals=tb.guard_residuals,
        transversality=tb.transversality,
        saltation_valid=tb.saltation_valid,
        determinant_signs=tb.determinant_signs,
        log_abs_determinants=tb.log_abs_determinants,
        log_jacobian_valid=tb.log_jacobian_valid,
        active=tb.active,
        event_count=raw.num_events,
        terminal=raw.event_terminal,
        capacity_exceeded=raw.event_cap_exceeded,
        status=raw.status,
        policy_id=policy.policy_id,
        schedule_id=event.event_id,
    )


def _finalize_single_iteration(
    iteration: IterationPlan,
    scope: IterationScope,
    iter_state: IterationRuntimeState,
    status: Array,
    terminal_time: Array,
    num_steps: Array,
    num_accepted: Array,
    num_rejected: Array,
    num_nl: Array,
    num_lin: Array,
    decision_dtype: jnp.dtype,
    /,
) -> IterationEvidence:
    zero_f = jnp.asarray(0.0, dtype=terminal_time.dtype)
    zero_err = jnp.asarray(0.0, dtype=decision_dtype)
    ok = is_temporal_okay(status)
    terminal_rec = IterationRecord(
        IterationCoordinates(
            IterationPhase.TERMINAL,
            num_steps,
            attempt=num_steps,
            accepted=num_accepted,
            rejected=num_rejected,
            active=jnp.asarray(True, dtype=jnp.bool_),
            committed=ok,
            terminal=True,
        ),
        status,
        DifferentialIterationMetrics(
            time=terminal_time,
            dt=zero_f,
            error_ratio=zero_err,
            accepted=ok,
            event_triggered=is_temporal_event(status),
            nonlinear_iterations=num_nl,
            linear_iterations=num_lin,
            valid=ok & jnp.isfinite(terminal_time),
        ),
    )
    return finalize_iteration(
        iteration,
        scope,
        _NATIVE_ITERATION_CAPABILITIES,
        iter_state,
        terminal_rec,
    )


def _finalize_native_iteration(
    iteration: IterationPlan | None,
    scope: IterationScope | None,
    raw: _RawSolveOutput,
    sample_shape: tuple[int, ...],
    decision_dtype: jnp.dtype,
    /,
) -> IterationEvidence | None:
    if iteration is None or scope is None or raw.iter_state is None:
        return None
    if not sample_shape:
        return _finalize_single_iteration(
            iteration,
            scope,
            raw.iter_state,
            raw.status,
            raw.terminal_time,
            raw.num_steps,
            raw.num_accepted,
            raw.num_rejected,
            raw.num_nl,
            raw.num_lin,
            decision_dtype,
        )
    count = prod(sample_shape)
    batch_ndim = len(sample_shape)

    def flatten_batch(tree: Any) -> Any:
        return jax.tree.map(
            lambda leaf: (
                leaf.reshape((count,) + leaf.shape[batch_ndim:])
                if eqx.is_array(leaf)
                else leaf
            ),
            tree,
            is_leaf=eqx.is_array,
        )

    flat_ev = jax.vmap(
        lambda it_s, st, tt, ns, na, nr, nnl, nlin: _finalize_single_iteration(
            iteration, scope, it_s, st, tt, ns, na, nr, nnl, nlin, decision_dtype
        )
    )(
        flatten_batch(raw.iter_state),
        raw.status.reshape((count,)),
        raw.terminal_time.reshape((count,)),
        raw.num_steps.reshape((count,)),
        raw.num_accepted.reshape((count,)),
        raw.num_rejected.reshape((count,)),
        raw.num_nl.reshape((count,)),
        raw.num_lin.reshape((count,)),
    )
    return jax.tree.map(
        lambda leaf: (
            leaf.reshape(sample_shape + leaf.shape[1:]) if eqx.is_array(leaf) else leaf
        ),
        flat_ev,
        is_leaf=eqx.is_array,
    )


def _build_native_solution(
    problem: DifferentialProblem | SplitDifferentialProblem,
    raw: _RawSolveOutput,
    *,
    solver: AbstractTemporalSolver,
    precision: TemporalPrecisionPolicy,
    state_adapter: _PreparedStateAdapter,
    evidence: TemporalSolveEvidence,
    realization: WienerRealization | None,
    sample_shape: tuple[int, ...],
    event: DifferentialEvent | None,
    dense: bool,
    max_steps: int | None,
    throw: bool,
    iteration: IterationPlan | None,
    iter_scope: IterationScope | None,
    decision_dtype: jnp.dtype,
) -> DifferentialSolution:
    sample_ndim = len(sample_shape)
    states = precision.output(state_adapter.unpack_values(raw.save_ys, sample_ndim + 1))
    terminal_state = precision.output(
        state_adapter.unpack_values(raw.terminal_state, sample_ndim)
    )
    status = raw.status
    if throw:
        ok = jnp.all(is_temporal_okay(status))
        states = jax.tree.map(
            lambda leaf: eqx.error_if(
                leaf,
                ~ok,
                "Native differential solve failed; inspect backend_result for TemporalStatus.",
            ),
            states,
        )
        terminal_state = jax.tree.map(
            lambda leaf: eqx.error_if(
                leaf,
                ~ok,
                "Native differential solve failed; inspect backend_result for TemporalStatus.",
            ),
            terminal_state,
        )
    interpolation: NativeDenseInterpolation | None = None
    if dense and raw.dense_buffers is not None:
        db = raw.dense_buffers
        interpolation = NativeDenseInterpolation(
            db.knot_ts,
            db.step_t0,
            db.step_t1,
            db.local_data,
            raw.dense_segments,
            solver.interpolation_cls,
            precision=precision,
            sample_shape=sample_shape,
            state_adapter=state_adapter if state_adapter.active else None,
            initial_state=raw.terminal_state,
        )
    stats: dict[str, Any] = {
        "num_steps": raw.num_steps,
        "num_accepted_steps": raw.num_accepted,
        "num_rejected_steps": raw.num_rejected,
        "num_nonlinear_iterations": raw.num_nl,
        "num_linear_iterations": raw.num_lin,
        "num_events": raw.num_events,
        "max_steps": max_steps,
    }
    tape = _assemble_hybrid_event_tape(raw, event, state_adapter, precision, sample_shape)
    if tape is not None:
        stats["event_tape"] = tape
    solver_id, resolved_method = _solver_provenance(solver)
    iter_evidence = _finalize_native_iteration(
        iteration, iter_scope, raw, sample_shape, decision_dtype
    )
    return DifferentialSolution(
        times=raw.save_ts_out,
        states=states,
        valid=_valid_state_mask(raw.save_ts_out, states, sample_ndim=sample_ndim),
        terminal_time=raw.terminal_time,
        terminal_state=terminal_state,
        sample_shape=sample_shape,
        interpolation=interpolation,
        backend_result=status,
        stats=stats,
        event_mask=raw.event_mask,
        realization=realization,
        wiener_term_slices=problem.wiener_term_slices,
        solver_name=type(solver).__name__,
        interpretation=problem.interpretation,
        state_geometry_id=problem.state_geometry_id,
        solver_id=solver_id,
        resolved_method=resolved_method,
        discretization_bundle=problem.discretization_bundle,
        backend_successful=is_temporal_okay(status),
        event_terminated=is_temporal_event(status),
        temporal_evidence=evidence,
        problem_id=problem.problem_id,
        iteration_evidence=iter_evidence,
    )


# ---------------------------------------------------------------------------
# Shared pre-execution validation for single & ensemble entry points
# ---------------------------------------------------------------------------


def _resolve_evidence_dtype(
    prec_evidence: PrecisionEvidenceEnvelope,
    role: str,
    /,
) -> np.dtype[Any]:
    observed_map = dict(prec_evidence.observed)
    fmt = observed_map.get(role)
    if not isinstance(fmt, str):
        raise ValueError(
            f"Temporal precision role {role!r} requires a scalar dtype; got {fmt!r}."
        )
    return np.dtype(jnp.dtype(fmt))


def _prepare_native_solve(
    problem: DifferentialProblem | SplitDifferentialProblem,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None,
    solver: AbstractTemporalSolver | None,
    stepsize_controller: AbstractDifferentialStepController | None,
    adjoint: AbstractTemporalAdjoint | None,
    dt0: ArrayLike | None,
    event: NativeEventInput,
    rtol: float,
    atol: float,
    dense: bool,
    max_steps: int | None,
    solver_configuration_id: str | None,
    precision: TemporalPrecisionPolicy | None,
    complex_state_policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
    iteration: IterationPlan | None,
) -> _PreparedNativeSolve:
    if not isinstance(dense, bool):
        raise TypeError("dense must be a bool.")
    selected_solver = _resolve_solver(problem, solver)
    precision_ = _solver_precision(selected_solver, precision)
    precision_.validate_temporal_state(problem.initial_state)
    _validate_state_geometry_solver(problem, selected_solver)
    state_adapter = prepare_state_adapter(
        problem.initial_state,
        complex_state_policy,
        state_coordinates,
        problem.state_geometry,
        default_complex_strategy="native",
    )
    if realization is not None and isinstance(problem, DifferentialProblem):
        _validate_stochastic_solver(problem, selected_solver, realization)
    _validate_method_form(problem, selected_solver)
    controller = _resolve_controller(
        selected_solver, stepsize_controller, rtol=rtol, atol=atol
    )
    if (
        not controller.is_adaptive
        and not _is_step_to_controller(controller)
        and dt0 is None
    ):
        raise ValueError("Fixed-step temporal controllers require an explicit dt0.")
    normalized_event = _normalize_event(event)
    selected_adjoint = _resolve_adjoint(
        adjoint,
        stochastic=problem.stochastic,
        has_event=normalized_event is not None,
        dense=dense,
        max_steps=max_steps,
    )
    if realization is not None and isinstance(problem, DifferentialProblem):
        start_bound, end_bound = _validate_realization_interval(problem, realization)
    else:
        start_bound, end_bound = problem.t0, problem.t1

    validated_times = validate_save_times(start_bound, end_bound, save_times)
    prec_evidence = precision_.evidence_for(problem.initial_state, problem.t0)
    clock_dtype = _resolve_evidence_dtype(prec_evidence, "coefficient")
    decision_dtype = _resolve_evidence_dtype(prec_evidence, "certification")
    t0_clock = jnp.asarray(start_bound, dtype=clock_dtype)
    t1_clock = jnp.asarray(end_bound, dtype=clock_dtype)
    if t1_clock.dtype != end_bound.dtype:
        t1_clock = eqx.error_if(
            t1_clock,
            ~(jnp.isfinite(t0_clock) & jnp.isfinite(t1_clock)) | (t0_clock >= t1_clock),
            "Problem time bounds must remain finite and distinct in coefficient precision.",
        )
    save_ts = jnp.asarray(validated_times, dtype=clock_dtype)
    if save_ts.shape[0] > 1 and save_ts.dtype != validated_times.dtype:
        save_ts = eqx.error_if(
            save_ts,
            ~jnp.all(save_ts[1:] > save_ts[:-1]),
            "save_times must remain strictly increasing in coefficient precision.",
        )
    compute_extra_dense_stages = jnp.asarray(
        dense or (normalized_event is not None), dtype=jnp.bool_
    ) | jnp.any((save_ts != t0_clock) & (save_ts != t1_clock))
    eff_rtol, eff_atol = _effective_solve_tolerances(
        controller, stepsize_controller, rtol, atol
    )

    evidence = _build_solve_evidence(
        problem,
        selected_solver,
        controller,
        selected_adjoint,
        normalized_event,
        precision_,
        state_adapter,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        dense=dense,
        max_steps=max_steps,
        explicit_configuration_id=solver_configuration_id,
        precision_evidence=prec_evidence,
    )
    iter_scope: IterationScope | None = None
    if iteration is not None:
        if not isinstance(iteration, IterationPlan):
            raise TypeError("iteration must be IterationPlan or None.")
        solver_id, _ = _solver_provenance(selected_solver)
        iter_scope = bind_iteration_scope(
            iteration, _NATIVE_ITERATION_CAPABILITIES, solver_id
        )
    return _PreparedNativeSolve(
        solver=selected_solver,
        controller=controller,
        adjoint=selected_adjoint,
        precision=precision_,
        state_adapter=state_adapter,
        event=normalized_event,
        evidence=evidence,
        t0_clock=t0_clock,
        t1_clock=t1_clock,
        save_ts=save_ts,
        decision_dtype=decision_dtype,
        iter_scope=iter_scope,
        compute_extra_dense_stages=compute_extra_dense_stages,
        default_rtol=eff_rtol,
        default_atol=eff_atol,
    )


# ---------------------------------------------------------------------------
# Public entry points: solve_differential & solve_differential_ensemble
# ---------------------------------------------------------------------------


def _validate_single_solve_inputs(
    problem: DifferentialProblem | SplitDifferentialProblem,
    realization: WienerRealization | None,
    /,
) -> None:
    if not isinstance(problem, (DifferentialProblem, SplitDifferentialProblem)):
        raise TypeError(
            "solve_differential requires DifferentialProblem or SplitDifferentialProblem."
        )
    if realization is not None and not isinstance(realization, WienerRealization):
        raise TypeError("realization must be a WienerRealization or None.")
    if problem.stochastic:
        if realization is None:
            raise ValueError("Stochastic problems require a WienerRealization.")
        if realization.sample_shape:
            raise ValueError(
                "solve_differential requires a scalar realization; "
                "use solve_differential_ensemble for a realization batch."
            )
    elif realization is not None:
        raise ValueError("Deterministic problems do not accept a WienerRealization.")


def solve_differential(
    problem: DifferentialProblem | SplitDifferentialProblem,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None = None,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: AbstractTemporalAdjoint | None = None,
    dt0: ArrayLike | None = None,
    event: NativeEventInput = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    max_steps: int | None = 4096,
    throw: bool = False,
    solver_configuration_id: str | None = None,
    precision: TemporalPrecisionPolicy | None = None,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
    iteration: IterationPlan | None = None,
) -> DifferentialSolution:
    """Solve an ODE, additive-split IMEX, stochastic, or geometric differential problem."""
    _validate_single_solve_inputs(problem, realization)

    from ._diffrax_interop import DiffraxMethod, execute_diffrax_method

    if isinstance(solver, DiffraxMethod):
        return execute_diffrax_method(
            problem,
            solver,
            save_times=save_times,
            realization=realization,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt0,
            event=event,
            rtol=rtol,
            atol=atol,
            dense=dense,
            max_steps=max_steps,
            throw=throw,
            solver_configuration_id=solver_configuration_id,
            precision=precision,
            complex_state_policy=complex_state_policy,
            state_coordinates=state_coordinates,
            iteration=iteration,
        )

    prepared = _prepare_native_solve(
        problem,
        save_times=save_times,
        realization=realization,
        solver=solver,
        stepsize_controller=stepsize_controller,
        adjoint=adjoint,
        dt0=dt0,
        event=event,
        rtol=rtol,
        atol=atol,
        dense=dense,
        max_steps=max_steps,
        solver_configuration_id=solver_configuration_id,
        precision=precision,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
        iteration=iteration,
    )
    adapter = prepared.state_adapter
    y0_backend = adapter.pack_state(problem.initial_state, owner="Initial state")
    args_backend = adapter.pack_args(problem.args)
    backend_event = adapter.wrap_event(prepared.event)
    if adapter.active:
        validate_real_backend_tree((y0_backend, args_backend))

    ctx, combined_rhs = _build_step_context(
        problem,
        state_adapter=adapter,
        precision=prepared.precision,
        realization=realization,
        path_key=None if realization is None else realization.path_keys,
        path_sign=None if realization is None else realization.path_signs,
        initial_state_public=problem.initial_state,
        default_rtol=prepared.default_rtol,
        default_atol=prepared.default_atol,
        compute_extra_dense_stages=prepared.compute_extra_dense_stages,
    )
    raw = _integrate_native_single(
        prepared,
        ctx,
        combined_rhs,
        y0_backend,
        args_backend,
        backend_event,
        dt0=dt0,
        dense=dense,
        max_steps=max_steps,
        iteration=iteration,
    )
    return _build_native_solution(
        problem,
        raw,
        solver=prepared.solver,
        precision=prepared.precision,
        state_adapter=adapter,
        evidence=prepared.evidence,
        realization=realization,
        sample_shape=(),
        event=prepared.event,
        dense=dense,
        max_steps=max_steps,
        throw=throw,
        iteration=iteration,
        iter_scope=prepared.iter_scope,
        decision_dtype=prepared.decision_dtype,
    )


def _validate_ensemble_initial_states(
    problem: DifferentialProblem,
    realization: WienerRealization,
    initial_states: ArrayLike | None,
    /,
) -> Array:
    base_state = jnp.asarray(problem.initial_state)
    expected_shape = realization.sample_shape + tuple(base_state.shape)
    if initial_states is None:
        ensemble_initials = jnp.broadcast_to(base_state, expected_shape)
    else:
        ensemble_initials = jnp.asarray(initial_states)
        if tuple(ensemble_initials.shape) != expected_shape:
            raise ValueError(
                f"initial_states must have shape {expected_shape}; "
                f"got {ensemble_initials.shape}."
            )
        if ensemble_initials.dtype != base_state.dtype:
            raise TypeError(
                "initial_states dtype must match DifferentialProblem.initial_state."
            )
    if problem.state_geometry is not None:
        flat_init = ensemble_initials.reshape(
            (realization.num_paths,) + tuple(base_state.shape)
        )
        membership = jax.vmap(problem.state_geometry.contains)(flat_init)
        ensemble_initials = eqx.error_if(
            ensemble_initials,
            jnp.any(~jnp.asarray(membership, dtype=jnp.bool_)),
            "At least one ensemble initial state lies outside state_geometry.",
        )
    return ensemble_initials


def _reshape_ensemble_raw(
    batched: _RawSolveOutput, sample_shape: tuple[int, ...], /
) -> _RawSolveOutput:
    count = prod(sample_shape)

    def reshape_leaf(value: Any) -> Any:
        if eqx.is_array(value):
            if value.ndim == 0 or value.shape[0] != count:
                raise ValueError(
                    "Vectorized native output does not align with sample_shape "
                    f"{sample_shape}; got leaf shape {value.shape}."
                )
            return value.reshape(sample_shape + value.shape[1:])
        return value

    return jax.tree.map(reshape_leaf, batched, is_leaf=eqx.is_array)


def _validate_ensemble_solve_inputs(
    problem: DifferentialProblem,
    realization: WienerRealization,
    initial_states: ArrayLike | None,
    /,
) -> Array:
    if not isinstance(problem, DifferentialProblem):
        raise TypeError("solve_differential_ensemble requires a DifferentialProblem.")
    if not problem.stochastic:
        raise ValueError("solve_differential_ensemble requires a stochastic problem.")
    if not isinstance(realization, WienerRealization):
        raise TypeError("realization must be a WienerRealization.")
    if not realization.sample_shape:
        raise ValueError(
            "solve_differential_ensemble requires a realization with non-empty sample_shape."
        )
    return _validate_ensemble_initial_states(problem, realization, initial_states)


def _run_native_ensemble_vmap(
    problem: DifferentialProblem,
    prepared: _PreparedNativeSolve,
    realization: WienerRealization,
    ensemble_initials: Array,
    *,
    dt0: ArrayLike | None,
    dense: bool,
    max_steps: int | None,
    iteration: IterationPlan | None,
) -> _RawSolveOutput:
    adapter = prepared.state_adapter
    args_backend = adapter.pack_args(problem.args)
    backend_event = adapter.wrap_event(prepared.event)
    count = realization.num_paths
    keys = realization.path_keys.reshape((count,) + tuple(realization.root_key.shape))
    signs = realization.path_signs.reshape((count,))
    flat_initials = ensemble_initials.reshape(
        (count,) + tuple(jnp.asarray(problem.initial_state).shape)
    )

    def solve_one(key: Array, sign: Array, y0_pub: Array) -> _RawSolveOutput:
        y0_b = adapter.pack_state(y0_pub, owner="Initial state")
        if adapter.active:
            validate_real_backend_tree((y0_b, args_backend))
        ctx, combined_rhs = _build_step_context(
            problem,
            state_adapter=adapter,
            precision=prepared.precision,
            realization=realization,
            path_key=key,
            path_sign=sign,
            initial_state_public=y0_pub,
            default_rtol=prepared.default_rtol,
            default_atol=prepared.default_atol,
            compute_extra_dense_stages=prepared.compute_extra_dense_stages,
        )
        return _integrate_native_single(
            prepared,
            ctx,
            combined_rhs,
            y0_b,
            args_backend,
            backend_event,
            dt0=dt0,
            dense=dense,
            max_steps=max_steps,
            iteration=iteration,
        )

    batched = jax.vmap(solve_one)(keys, signs, flat_initials)
    return _reshape_ensemble_raw(batched, realization.sample_shape)


def solve_differential_ensemble(
    problem: DifferentialProblem,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization,
    initial_states: ArrayLike | None = None,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: AbstractTemporalAdjoint | None = None,
    dt0: ArrayLike | None = None,
    event: NativeEventInput = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int | None = 4096,
    dense: bool = False,
    throw: bool = False,
    solver_configuration_id: str | None = None,
    precision: TemporalPrecisionPolicy | None = None,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
    iteration: IterationPlan | None = None,
) -> DifferentialSolution:
    """Solve the coupled stochastic ensemble encoded by a batched ``WienerRealization``."""
    ensemble_initials = _validate_ensemble_solve_inputs(
        problem, realization, initial_states
    )

    from ._diffrax_interop import DiffraxMethod, execute_diffrax_ensemble

    if isinstance(solver, DiffraxMethod):
        return execute_diffrax_ensemble(
            problem,
            solver,
            save_times=save_times,
            realization=realization,
            initial_states=ensemble_initials,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt0,
            event=event,
            rtol=rtol,
            atol=atol,
            dense=dense,
            max_steps=max_steps,
            throw=throw,
            solver_configuration_id=solver_configuration_id,
            precision=precision,
            complex_state_policy=complex_state_policy,
            state_coordinates=state_coordinates,
            iteration=iteration,
        )

    prepared = _prepare_native_solve(
        problem,
        save_times=save_times,
        realization=realization,
        solver=solver,
        stepsize_controller=stepsize_controller,
        adjoint=adjoint,
        dt0=dt0,
        event=event,
        rtol=rtol,
        atol=atol,
        dense=dense,
        max_steps=max_steps,
        solver_configuration_id=solver_configuration_id,
        precision=precision,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
        iteration=iteration,
    )
    raw = _run_native_ensemble_vmap(
        problem,
        prepared,
        realization,
        ensemble_initials,
        dt0=dt0,
        dense=dense,
        max_steps=max_steps,
        iteration=iteration,
    )
    return _build_native_solution(
        problem,
        raw,
        solver=prepared.solver,
        precision=prepared.precision,
        state_adapter=prepared.state_adapter,
        evidence=prepared.evidence,
        realization=realization,
        sample_shape=realization.sample_shape,
        event=prepared.event,
        dense=dense,
        max_steps=max_steps,
        throw=throw,
        iteration=iteration,
        iter_scope=prepared.iter_scope,
        decision_dtype=prepared.decision_dtype,
    )


__all__ = [
    "DifferentialIterationMetrics",
    "NativeEventInput",
    "solve_differential",
    "solve_differential_ensemble",
]
