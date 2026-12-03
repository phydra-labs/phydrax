#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Static capability planning and solver resolution for native delay execution."""

from __future__ import annotations

from math import ceil, isfinite
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from ..typing import parse
from ._delay import (
    ConstantDelay,
    DelayDifferentialProblem,
    DerivativeDelay,
    DistributedDelay,
    FunctionalDelay,
    NeutralDelayProblem,
    StateDependentDelay,
)
from ._geometric import AbstractGeometricSolver, RKMK, SRKMK
from ._temporal_solvers import (
    AbstractTemporalSolver,
    Euler,
    EulerHeun,
    Tsit5,
)


DelayExecutionMode: TypeAlias = Literal["whole", "segmented"]
DelayHistoryMode: TypeAlias = Literal["full", "rolling"]

type _DelayProblemContract = DelayDifferentialProblem | NeutralDelayProblem


@final
class DelayHistoryRequirements(StrictModule):
    """Static channels required from every accepted delay-history entry."""

    values: bool = eqx.field(static=True)
    derivatives: bool = eqx.field(static=True)
    increments: bool = eqx.field(static=True)
    jump_limits: bool = eqx.field(static=True)


@final
class DelayExecutionPlan(StrictModule):
    """Compiled, immutable capabilities for one native delay solve.

    This object contains no mutable numerical state. Delay engines construct it
    once before tracing and use it as the single source of truth for solver,
    history, geometry, discontinuity, and driver requirements.
    """

    minimum_delay: Array
    maximum_delay: Array | None
    stage_time_extent: Array
    constant_lags: tuple[Array, ...]
    state_dependent_delays: tuple[StateDependentDelay, ...]
    history: DelayHistoryRequirements
    execution: DelayExecutionMode = eqx.field(static=True)
    history_mode: DelayHistoryMode = eqx.field(static=True)
    equation_kind: str = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)
    delay_names: tuple[str, ...] = eqx.field(static=True)
    delay_types: tuple[str, ...] = eqx.field(static=True)
    stochastic: bool = eqx.field(static=True)
    interpretation: str = eqx.field(static=True)
    geometric: bool = eqx.field(static=True)
    state_geometry_id: str | None = eqx.field(static=True)
    has_distributed_delays: bool = eqx.field(static=True)
    has_functional_delays: bool = eqx.field(static=True)
    has_infinite_memory: bool = eqx.field(static=True)
    supports_rolling: bool = eqx.field(static=True)
    supports_segmented: bool = eqx.field(static=True)


def _validate_stage_abscissae(
    nodes: tuple[float, ...],
    extent: float,
    owner: str,
    /,
    *,
    floor_one: bool,
) -> Array:
    if not nodes or any(not isfinite(node) or node < 0.0 for node in nodes):
        raise ValueError(f"{owner} stage_abscissae must be finite and nonnegative.")
    if not isfinite(extent) or extent <= 0.0 or any(node > extent for node in nodes):
        raise ValueError(
            f"{owner} causal_stage_extent must be finite, positive, and bound every stage abscissa."
        )
    resolved = max(1.0, extent) if floor_one else extent
    return jnp.asarray(resolved, dtype=jnp.float64)


def stage_time_extent(solver: AbstractTemporalSolver, /) -> Array:
    """Return a certified positive bound for every solver stage abscissa."""
    if not isinstance(solver, AbstractTemporalSolver):
        raise TypeError(
            "solver must be a native AbstractTemporalSolver; "
            f"got {type(solver).__name__}."
        )
    if isinstance(solver, AbstractGeometricSolver):
        return _validate_stage_abscissae(
            solver.stage_abscissae,
            solver.causal_stage_extent,
            "Geometric solver",
            floor_one=False,
        )
    capabilities = solver.capabilities
    if capabilities.history_depth != 1 or not capabilities.stage_abscissae:
        raise ValueError(
            "Delay execution requires a one-step solver with declared causal stage times."
        )
    return _validate_stage_abscissae(
        capabilities.stage_abscissae,
        capabilities.causal_stage_extent,
        type(solver).__name__,
        floor_one=True,
    )


def _requires_geometric_solver(problem: _DelayProblemContract, /) -> bool:
    geometry = problem.state_geometry
    if geometry is None:
        return False
    if not geometry.trivial:
        return True
    if not isinstance(problem, DelayDifferentialProblem):
        return False
    return (
        problem.local_shape != problem.state_shape
        or problem.tangent_shape != problem.state_shape
    )


def resolve_delay_solver(
    problem: _DelayProblemContract,
    solver: Any | None,
    /,
) -> AbstractTemporalSolver:
    """Resolve the default native temporal solver for a delay problem."""
    if solver is None:
        geometry = problem.state_geometry
        if geometry is not None and _requires_geometric_solver(problem):
            if not problem.stochastic:
                return RKMK(geometry)
            if problem.interpretation == "ito":
                raise ValueError(
                    "Intrinsic Itô geometry requires an explicit second-order geometric interpretation."
                )
            return SRKMK(geometry)
        if problem.stochastic:
            return Euler() if problem.interpretation == "ito" else EulerHeun()
        return Tsit5()
    if not isinstance(solver, AbstractTemporalSolver):
        raise TypeError("solver must be a native AbstractTemporalSolver or None.")
    return solver


def _validate_geometry(
    problem: _DelayProblemContract,
    solver: AbstractTemporalSolver,
    /,
) -> None:
    geometry = problem.state_geometry
    geometric = isinstance(solver, AbstractGeometricSolver)
    if geometry is None:
        if geometric:
            raise ValueError(
                "A geometric solver requires the delay problem to declare state_geometry."
            )
        return
    intrinsic = _requires_geometric_solver(problem)
    if intrinsic and not geometric:
        raise ValueError(
            "A nontrivial state_geometry or unequal point/local/tangent spaces "
            f"require an AbstractGeometricSolver; got {type(solver).__name__}."
        )
    if geometric and solver.geometry.geometry_id != geometry.geometry_id:
        raise ValueError(
            "Geometric solver and delay problem must carry the same state_geometry_id."
        )
    if problem.stochastic and intrinsic:
        if problem.interpretation == "ito":
            raise ValueError(
                "Intrinsic Itô geometry requires an explicit second-order geometric interpretation."
            )
        if not isinstance(solver, SRKMK):
            raise ValueError(
                "Intrinsic Stratonovich delay execution requires phydrax.solver.SRKMK."
            )


def _collect_delay_metadata(
    problem: _DelayProblemContract,
    /,
) -> tuple[
    tuple[Array, ...],
    tuple[StateDependentDelay, ...],
    bool,
    bool,
    bool,
]:
    constant_lags: list[Array] = []
    state_dependent: list[StateDependentDelay] = []
    has_distributed = False
    has_functional = False
    requires_derivatives = False
    for term in problem.delay_terms:
        if isinstance(term, ConstantDelay):
            constant_lags.append(term.delay)
        elif isinstance(term, StateDependentDelay):
            state_dependent.append(term)
        elif isinstance(term, DistributedDelay):
            constant_lags.extend(tuple(term.nodes))
            has_distributed = True
        elif isinstance(term, FunctionalDelay):
            constant_lags.extend(tuple(term.discontinuity_lags))
            has_functional = True
        elif isinstance(term, DerivativeDelay):
            requires_derivatives = True
            if isinstance(term.delay, ConstantDelay):
                constant_lags.append(term.delay.delay)
            else:
                state_dependent.append(term.delay)
        else:
            raise TypeError(f"Unsupported delay term {type(term).__name__}.")
    return (
        tuple(constant_lags),
        tuple(state_dependent),
        has_distributed,
        has_functional,
        requires_derivatives,
    )


def compile_delay_execution_plan(
    problem: _DelayProblemContract,
    solver: AbstractTemporalSolver,
    /,
    *,
    execution: DelayExecutionMode,
    history_mode: DelayHistoryMode,
    allow_unbounded_override: bool = False,
) -> DelayExecutionPlan:
    """Validate and compile all static capabilities for one native delay solve."""
    execution = parse(execution, DelayExecutionMode, "execution")
    history_mode = parse(history_mode, DelayHistoryMode, "history_mode")
    _validate_geometry(problem, solver)

    (
        constant_lags,
        state_dependent,
        has_distributed,
        has_functional,
        requires_derivatives,
    ) = _collect_delay_metadata(problem)

    maximum_delay = problem.maximum_delay
    has_infinite_memory = any(
        isinstance(term, FunctionalDelay) and term.infinite_memory
        for term in problem.delay_terms
    )
    bounded = (
        maximum_delay is not None and not has_infinite_memory
    ) or allow_unbounded_override
    if (history_mode == "rolling" or execution == "segmented") and not bounded:
        raise ValueError(
            "Rolling and segmented delay execution require every term to declare a finite maximum delay."
        )

    base_equation_kind = (
        "neutral"
        if problem.neutral
        else "functional-retarded"
        if has_functional
        else "retarded"
    )
    equation_kind = (
        f"stochastic-{base_equation_kind}" if problem.stochastic else base_equation_kind
    )

    return DelayExecutionPlan(
        minimum_delay=jnp.asarray(problem.minimum_delay),
        maximum_delay=(None if maximum_delay is None else jnp.asarray(maximum_delay)),
        stage_time_extent=stage_time_extent(solver),
        constant_lags=constant_lags,
        state_dependent_delays=state_dependent,
        history=DelayHistoryRequirements(
            values=True,
            derivatives=requires_derivatives,
            increments=bool(problem.stochastic),
            jump_limits=False,
        ),
        execution=execution,
        history_mode=history_mode,
        equation_kind=equation_kind,
        solver_name=type(solver).__name__,
        delay_names=problem.delay_names,
        delay_types=tuple(type(term).__name__ for term in problem.delay_terms),
        stochastic=bool(problem.stochastic),
        interpretation=problem.interpretation,
        geometric=isinstance(solver, AbstractGeometricSolver),
        state_geometry_id=problem.state_geometry_id,
        has_distributed_delays=has_distributed,
        has_functional_delays=has_functional,
        supports_rolling=bounded,
        has_infinite_memory=has_infinite_memory,
        supports_segmented=bounded,
    )


def _prepare_host_scalar(value: ArrayLike, name: str, /) -> float:
    host = float(jax.device_get(jnp.asarray(value, dtype=jnp.float64)))
    if not np.isfinite(host):
        raise ValueError(f"{name} must be finite.")
    return host


def _prepare_breakpoint_extra(
    breakpoints: ArrayLike,
    origin: float,
    step: float,
    lag: float,
    /,
) -> int:
    values = np.asarray(jax.device_get(jnp.asarray(breakpoints, dtype=jnp.float64)))
    if values.ndim != 1:
        raise ValueError("history-capacity breakpoints must be rank-1.")
    finite = np.unique(values[np.isfinite(values) & (values > origin)])
    additional: list[float] = []
    previous = origin
    epsilon = 100.0 * np.finfo(np.float64).eps
    for breakpoint in finite:
        bp = float(breakpoint)
        step_count = (bp - previous) / step
        tolerance = epsilon * max(1.0, abs(step_count))
        if abs(step_count - round(step_count)) > tolerance:
            additional.append(bp)
        previous = bp
    if not additional:
        return 0
    additional_array = np.asarray(additional, dtype=np.float64)
    left = np.searchsorted(
        additional_array,
        additional_array - lag,
        side="left",
    )
    return int(np.max(np.arange(1, additional_array.size + 1) - left))


def fixed_delay_history_capacity(
    maximum_lag: ArrayLike,
    nominal_step: ArrayLike,
    /,
    *,
    margin: int = 2,
    breakpoints: ArrayLike | None = None,
    initial_time: ArrayLike = 0.0,
) -> int:
    """Exact fixed-step lag-window count including declared step breakpoints."""
    if not isinstance(margin, int) or isinstance(margin, bool) or margin < 1:
        raise ValueError("history margin must be a positive integer.")
    lag = _prepare_host_scalar(maximum_lag, "maximum_lag")
    step = _prepare_host_scalar(nominal_step, "nominal_step")
    if lag <= 0.0:
        raise ValueError("maximum_lag must be finite and positive.")
    if step <= 0.0:
        raise ValueError("nominal_step must be finite and positive.")
    origin = _prepare_host_scalar(initial_time, "initial_time")
    extra = (
        0
        if breakpoints is None
        else _prepare_breakpoint_extra(breakpoints, origin, step, lag)
    )
    return ceil(lag / step) + extra + margin


__all__: list[str] = []
