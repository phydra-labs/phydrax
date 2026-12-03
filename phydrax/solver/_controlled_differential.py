#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from .._frozendict import frozendict
from .._strict import StrictModule
from ..linalg import AbstractRealCoordinateMap
from ..stochastic import AbstractRoughControl
from ..typing import checked
from ._differential import DifferentialProblem, DifferentialSolution
from ._differential_solve import NativeEventInput, solve_differential
from ._driving_path import (
    AbstractDifferentiableDrivingPath,
    CallableDrivingPath,
    DrivingPathSide,
)
from ._rough import RoughDifferentialProblem
from ._state_packing import ComplexStatePolicy
from ._temporal_adjoint import (
    AbstractTemporalAdjoint,
    FrozenScheduleReplayAdjoint,
    OnlineBinomialAdjoint,
)
from ._temporal_controllers import (
    AbstractAdaptiveDifferentialStepController,
    AbstractDifferentialStepController,
    ClipStepSizeController,
    PIDController,
)
from ._temporal_solvers import AbstractTemporalSolver


@final
class _ControlledVectorField(StrictModule):
    problem: RoughDifferentialProblem
    path: AbstractDifferentiableDrivingPath

    def _evaluate(
        self,
        time: Array,
        state: Array,
        args: Any,
        side: DrivingPathSide,
        /,
    ) -> Array:
        drift = jnp.asarray(self.problem.drift(time, state, args))
        fields = jnp.asarray(self.problem.vector_fields(time, state, args))
        derivative = jnp.asarray(self.path.derivative(time, side))
        out_dtype = np.result_type(drift.dtype, fields.dtype, derivative.dtype)
        return drift.astype(out_dtype) + jnp.tensordot(
            fields.astype(out_dtype),
            derivative.astype(out_dtype),
            axes=((-1,), (0,)),
        )

    def __call__(self, time: Array, state: Array, args: Any) -> Array:
        return self._evaluate(time, state, args, "right")

    def evaluate_sided(
        self,
        time: Array,
        state: Array,
        args: Any,
        /,
        *,
        right: Array,
    ) -> Array:
        return jax.lax.cond(
            jnp.asarray(right, dtype=jnp.bool_),
            lambda _: self._evaluate(time, state, args, "right"),
            lambda _: self._evaluate(time, state, args, "left"),
            None,
        )


@final
class ControlledDifferentialSolution(StrictModule):
    """A native differential solution with its differentiable control and provenance."""

    differential_solution: DifferentialSolution
    path: AbstractDifferentiableDrivingPath
    derivative_discontinuities: Array
    derivative_discontinuity_mask: Array
    metadata: frozendict[str, Any]
    path_id: str = eqx.field(static=True)
    path_interpolation: str = eqx.field(static=True)
    control_dimension: int = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    _state_geometry_id: str | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        differential_solution: DifferentialSolution,
        path: AbstractDifferentiableDrivingPath,
        /,
        *,
        problem_id: str,
        metadata: Mapping[str, Any] | None = None,
        state_geometry_id: str | None = None,
    ) -> None:
        identifier = str(problem_id)
        if not identifier:
            raise ValueError("problem_id must be non-empty.")
        breakpoints = jnp.asarray(path.breakpoints, dtype=jnp.float64)
        breakpoint_mask = jnp.asarray(path.breakpoint_mask, dtype=jnp.bool_)
        if breakpoints.ndim != 1 or breakpoint_mask.shape != breakpoints.shape:
            raise ValueError(
                "Path derivative-discontinuity arrays must be aligned rank-1 arrays."
            )
        self.differential_solution = differential_solution
        self.path = path
        self.derivative_discontinuities = breakpoints
        self.derivative_discontinuity_mask = breakpoint_mask
        self.metadata = frozendict({} if metadata is None else dict(metadata))
        self.path_id = path.path_id
        self.path_interpolation = type(path).__name__
        self.control_dimension = path.value_shape[0]
        self.problem_id = identifier
        self._state_geometry_id = (
            differential_solution.state_geometry_id
            if state_geometry_id is None
            else str(state_geometry_id)
        )

    @property
    def times(self) -> Array:
        return self.differential_solution.times

    @property
    def states(self) -> Array:
        return self.differential_solution.states

    @property
    def valid(self) -> Array:
        return self.differential_solution.valid

    @property
    def sample_shape(self) -> tuple[int, ...]:
        return self.differential_solution.sample_shape

    @property
    def num_times(self) -> int:
        return self.differential_solution.num_times

    @property
    def interpolation(self) -> Any | None:
        return self.differential_solution.interpolation

    @property
    def backend_result(self) -> Any:
        return self.differential_solution.backend_result

    @property
    def stats(self) -> frozendict[str, Any]:
        return self.differential_solution.stats

    @property
    def event_mask(self) -> Any:
        return self.differential_solution.event_mask

    @property
    def realization(self) -> Any | None:
        return self.differential_solution.realization

    @property
    def wiener_term_slices(self) -> frozendict[str, tuple[int, int]]:
        return self.differential_solution.wiener_term_slices

    @property
    def solver_name(self) -> str:
        return self.differential_solution.solver_name

    @property
    def solver_id(self) -> str:
        return self.differential_solution.solver_id

    @property
    def resolved_method(self) -> str:
        return self.differential_solution.resolved_method

    @property
    def interpretation(self) -> str:
        return self.differential_solution.interpretation

    @property
    def state_geometry_id(self) -> str | None:
        return self._state_geometry_id

    @property
    def successful(self) -> Array:
        return self.differential_solution.successful

    @property
    def has_dense_interpolation(self) -> bool:
        return self.differential_solution.has_dense_interpolation

    def evaluate(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> Array:
        """Evaluate the wrapped dense native interpolation."""
        return self.differential_solution.evaluate(query_times, left=left)


def _continuity_checked_initial_state(
    initial_state: Array,
    path: AbstractDifferentiableDrivingPath,
    /,
) -> Array:
    if not isinstance(path, CallableDrivingPath) or path.breakpoints.size == 0:
        return initial_state
    breakpoints = jax.lax.stop_gradient(jnp.asarray(path.breakpoints, dtype=jnp.float64))
    active = jax.lax.stop_gradient(jnp.asarray(path.breakpoint_mask, dtype=jnp.bool_))
    start, end = path.support
    safe_points = jnp.where(active, breakpoints, 0.5 * (start + end))
    left_values = tuple(jnp.asarray(path.value(point, "left")) for point in safe_points)
    right_values = tuple(jnp.asarray(path.value(point, "right")) for point in safe_points)
    if any(
        value.shape != tuple(path.value_shape) for value in left_values + right_values
    ):
        raise ValueError(
            "Callable driving-path values at breakpoints must return value_shape."
        )
    left = jnp.stack(left_values)
    right = jnp.stack(right_values)
    invalid = active & (
        jnp.any(~jnp.isfinite(left), axis=tuple(range(1, left.ndim)))
        | jnp.any(~jnp.isfinite(right), axis=tuple(range(1, right.ndim)))
        | jnp.any(left != right, axis=tuple(range(1, left.ndim)))
    )
    return eqx.error_if(
        initial_state,
        jnp.any(invalid),
        "Active callable driving-path breakpoint values must have finite matching left/right limits.",
    )


def _active_interior_breakpoints(
    path: AbstractDifferentiableDrivingPath, /
) -> np.ndarray | None:
    if path.breakpoints.size == 0:
        return None
    start, end = path.support
    if any(
        isinstance(value, jax_core.Tracer)
        for value in (path.breakpoints, path.breakpoint_mask, start, end)
    ):
        raise ValueError(
            "Active driving-path breakpoints and support must be concrete host values."
        )
    breakpoints = np.asarray(jax.device_get(path.breakpoints), dtype=np.float64)
    mask = np.asarray(jax.device_get(path.breakpoint_mask), dtype=np.bool_)
    start_host = float(np.asarray(jax.device_get(start), dtype=np.float64))
    end_host = float(np.asarray(jax.device_get(end), dtype=np.float64))
    active = breakpoints[mask]
    interior = active[np.isfinite(active) & (active > start_host) & (active < end_host)]
    if interior.size == 0:
        return None
    return np.unique(interior)


def _discontinuity_controller(
    path: AbstractDifferentiableDrivingPath,
    controller: AbstractDifferentialStepController | None,
    /,
    *,
    rtol: float,
    atol: float,
) -> AbstractDifferentialStepController | None:
    schedule = _active_interior_breakpoints(path)
    if schedule is None:
        return controller
    with jax.ensure_compile_time_eval():
        inner: AbstractDifferentialStepController = (
            PIDController(rtol=float(rtol), atol=float(atol))
            if controller is None
            else controller
        )
        if not isinstance(inner, AbstractAdaptiveDifferentialStepController):
            raise TypeError(
                "solve_controlled_differential requires an adaptive native stepsize "
                "controller so every path-derivative discontinuity is treated as an "
                "exact jump; use PIDController."
            )
        return ClipStepSizeController(
            inner,
            step_ts=schedule,
            jump_ts=schedule,
        )


def _resolve_cde_adjoint(
    adjoint: AbstractTemporalAdjoint | None,
    max_steps: int | None,
    /,
) -> AbstractTemporalAdjoint:
    if adjoint is not None:
        return adjoint
    if max_steps is not None:
        return FrozenScheduleReplayAdjoint()
    return OnlineBinomialAdjoint(checkpoints=64)


def solve_controlled_differential(
    problem: RoughDifferentialProblem,
    path: AbstractDifferentiableDrivingPath | AbstractRoughControl,
    /,
    *,
    save_times: ArrayLike,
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
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
) -> ControlledDifferentialSolution:
    """Solve a smooth controlled differential equation through ``solve_differential``.

    Only differentiable first-level controls belong on this execution path. Finite
    rough controls carry nontrivial second-level information and must instead be
    integrated with :func:`solve_rough_differential`.
    """
    if not isinstance(problem, RoughDifferentialProblem):
        raise TypeError(
            "solve_controlled_differential requires a RoughDifferentialProblem."
        )
    if isinstance(path, AbstractRoughControl):
        raise TypeError(
            "solve_controlled_differential accepts differentiable first-level paths "
            "only; pass rough or second-level controls to solve_rough_differential."
        )
    if not isinstance(path, AbstractDifferentiableDrivingPath):
        raise TypeError(
            "path must be an AbstractDifferentiableDrivingPath; rough controls belong "
            "in solve_rough_differential."
        )
    if tuple(path.value_shape) != (problem.driver_dimension,):
        raise ValueError(
            "Path value_shape must be the one-dimensional rough driver shape "
            f"({problem.driver_dimension},); got {path.value_shape}."
        )

    start, end = path.support
    trivial_euclidean = (
        problem.geometry.trivial
        and problem.state_shape == problem.local_shape == problem.tangent_shape
    )
    lowered = DifferentialProblem(
        _ControlledVectorField(problem, path),
        _continuity_checked_initial_state(problem.initial_state, path),
        t0=start,
        t1=end,
        args=problem.args,
        state_geometry=None if trivial_euclidean else problem.geometry,
    )
    controller = _discontinuity_controller(
        path,
        stepsize_controller,
        rtol=rtol,
        atol=atol,
    )
    selected_adjoint = _resolve_cde_adjoint(adjoint, max_steps)
    solution = solve_differential(
        lowered,
        save_times=save_times,
        solver=solver,
        stepsize_controller=controller,
        adjoint=selected_adjoint,
        dt0=dt0,
        event=event,
        rtol=rtol,
        atol=atol,
        dense=dense,
        max_steps=max_steps,
        throw=throw,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
    )
    return ControlledDifferentialSolution(
        solution,
        path,
        problem_id=problem.problem_id,
        state_geometry_id=problem.geometry.geometry_id,
        metadata={
            "lowering": "differentiable-control-to-ode",
            "control_level": 1,
            "driver_dimension": problem.driver_dimension,
            "path_id": path.path_id,
            "path_interpolation": type(path).__name__,
            "derivative_discontinuity_policy": "native-jump-landing",
        },
    )


__all__ = ["ControlledDifferentialSolution", "solve_controlled_differential"]
