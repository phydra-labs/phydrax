#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any, final, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._strict import StrictModule

from ..linalg import (
    ArraySpace,
    FunctionLinearOperator,
    matrix_exponential_action,
    MatrixFunctionPolicy,
)
from ..linalg.krylov import KrylovBreakdownStatus
from ..metrix import LocalRetraction
from ..stochastic import AbstractRoughControl, LogSignatureControl, PrimitiveBasis
from ._differential import DifferentialProblem
from ._differential_solve import solve_differential
from ._rough import (
    _fractional_hurst,
    AbstractRoughSolver,
    RoughDifferentialProblem,
)
from ._rough_lift import lift_rough_vector_fields, LiftedRoughVectorFields
from ._temporal_adjoint import AbstractTemporalAdjoint, OnlineBinomialAdjoint
from ._temporal_controllers import (
    AbstractDifferentialStepController,
    ConstantStepSize,
    PIDController,
)
from ._temporal_solvers import (
    AbstractAdaptiveTemporalSolver,
    AbstractTemporalSolver,
    Tsit5,
)


_LINEAR_LOGODE_SUCCESS = 0
_LINEAR_LOGODE_UNCONVERGED = 1
_LINEAR_LOGODE_BREAKDOWN = 2
_LINEAR_LOGODE_NONFINITE = 3

_LogODEIntervalStats: TypeAlias = tuple[Array, Array, Array]
_LogODEScanItem: TypeAlias = tuple[Array, Array, Array]
_LogODEScanOutput: TypeAlias = tuple[Array, Array, _LogODEIntervalStats]


def _class_identifier(value: Any, /) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _callable_identifier(value: Callable[..., Any], /) -> str:
    if isinstance(value, (types.FunctionType, types.BuiltinFunctionType)):
        return f"{value.__module__}.{value.__qualname__}"
    return _class_identifier(value)


def _logode_solver_id(
    ode_solver: AbstractTemporalSolver,
    stepsize_controller: AbstractDifferentialStepController,
    adjoint: AbstractTemporalAdjoint,
    dt0: float | None,
    max_steps: int,
    explicit_fields: LiftedRoughVectorFields | None,
    /,
) -> str:
    digest = hashlib.sha256(b"phydrax-rough-solver:logode\0")
    digest.update(ode_solver.solver_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(stepsize_controller.controller_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(adjoint.adjoint_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(repr(dt0).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(max_steps).encode("ascii"))
    digest.update(b"\0")
    if explicit_fields is None:
        digest.update(b"automatic-lift")
    else:
        digest.update(b"explicit-lift\0")
        digest.update(_callable_identifier(explicit_fields).encode("utf-8"))
    return f"rough-solver:logode:{digest.hexdigest()}"


def _validate_log_control(
    problem: RoughDifferentialProblem,
    control: AbstractRoughControl,
    /,
) -> LogSignatureControl:
    if not isinstance(control, LogSignatureControl):
        raise TypeError("Log-ODE solvers require a LogSignatureControl.")
    expected_dimension = problem.driver_dimension + int(control.joint_time)
    if control.dimension != expected_dimension:
        raise ValueError(
            "Log-signature dimension must equal the problem driver dimension plus its optional time channel."
        )
    if not control.joint_time and (problem.has_drift or problem.time_dependent):
        raise ValueError(
            "Drift or time-dependent fields require a joint-time log-signature control."
        )
    hurst = _fractional_hurst(control)
    threshold = 1.0 / float(control.depth + 1)
    if hurst is not None and hurst <= threshold:
        raise ValueError(
            f"Control depth {control.depth} requires fractional Gaussian Hurst > "
            f"1/(depth + 1) = {threshold:g}; got {hurst:g}."
        )
    return control


def _local_field(retraction: LocalRetraction, local: Array, tangent: Array, /) -> Array:
    point = retraction(local)
    return retraction.inverse_jvp(point, tangent)


def _automatic_log_field(
    problem: RoughDifferentialProblem,
    control: LogSignatureControl,
    retraction: LocalRetraction,
    left_time: Array,
    coordinates: Array,
    coefficients: Array,
    /,
) -> Array:
    local_size = int(np.prod(problem.local_shape))
    if control.joint_time:

        def augmented_fields(_time: Array, augmented: Array, _args: object) -> Array:
            physical_time = augmented[0]
            local = augmented[1:].reshape(problem.local_shape)
            state = retraction(local)
            rough_fields = jnp.asarray(
                problem.vector_fields(physical_time, state, problem.args)
            )
            drift = jnp.asarray(problem.drift(physical_time, state, problem.args))
            ambient = jnp.concatenate((drift[..., None], rough_fields), axis=-1)
            local_fields = jax.vmap(
                lambda tangent: _local_field(retraction, local, tangent),
                in_axes=-1,
                out_axes=-1,
            )(ambient)
            time_fields = jnp.concatenate(
                (
                    jnp.ones((1,), dtype=augmented.dtype),
                    jnp.zeros((problem.driver_dimension,), dtype=augmented.dtype),
                )
            )
            return jnp.concatenate(
                (time_fields[None, :], local_fields.reshape((local_size, -1))),
                axis=0,
            )

        lifted = lift_rough_vector_fields(
            augmented_fields,
            control.primitive_basis,
            jnp.asarray(0.0),
            coordinates,
            None,
        )
    else:

        def local_fields(_time: Array, local_flat: Array, _args: object) -> Array:
            local = local_flat.reshape(problem.local_shape)
            state = retraction(local)
            ambient = jnp.asarray(problem.vector_fields(left_time, state, problem.args))
            pulled_back = jax.vmap(
                lambda tangent: _local_field(retraction, local, tangent),
                in_axes=-1,
                out_axes=-1,
            )(ambient)
            return pulled_back.reshape((local_size, control.dimension))

        lifted = lift_rough_vector_fields(
            local_fields,
            control.primitive_basis,
            jnp.asarray(0.0),
            coordinates,
            None,
        )
    return jnp.tensordot(lifted, coefficients, axes=((-1,), (0,)))


def _explicit_log_field(
    problem: RoughDifferentialProblem,
    control: LogSignatureControl,
    retraction: LocalRetraction,
    left_time: Array,
    coordinates: Array,
    coefficients: Array,
    explicit_fields: LiftedRoughVectorFields,
    /,
) -> Array:
    local_size = int(np.prod(problem.local_shape))
    if control.joint_time:
        physical_time = coordinates[0]
        local = coordinates[1:].reshape(problem.local_shape)
    else:
        physical_time = left_time
        local = coordinates.reshape(problem.local_shape)
    state = retraction(local)
    tangents = jnp.asarray(explicit_fields(physical_time, state, problem.args))
    expected = problem.tangent_shape + (control.primitive_basis.size,)
    if tangents.shape != expected:
        raise ValueError(
            f"explicit_fields must return physical tangent shape {expected}; got {tangents.shape}."
        )
    local_fields = jax.vmap(
        lambda tangent: _local_field(retraction, local, tangent),
        in_axes=-1,
        out_axes=-1,
    )(tangents)
    if control.joint_time:
        time_components = jnp.asarray(
            [1.0 if word == (0,) else 0.0 for word in control.primitive_basis.words],
            dtype=coordinates.dtype,
        )
        lifted = jnp.concatenate(
            (time_components[None, :], local_fields.reshape((local_size, -1))),
            axis=0,
        )
    else:
        lifted = local_fields.reshape((local_size, -1))
    return jnp.tensordot(lifted, coefficients, axes=((-1,), (0,)))


@final
class LogODE(AbstractRoughSolver):
    """Solve each log-signature interval as a configurable native ODE."""

    ode_solver: AbstractTemporalSolver
    stepsize_controller: AbstractDifferentialStepController
    adjoint: AbstractTemporalAdjoint
    explicit_fields: LiftedRoughVectorFields | None
    dt0: float | None = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    required_depth: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        ode_solver: AbstractTemporalSolver | None = None,
        stepsize_controller: AbstractDifferentialStepController | None = None,
        adjoint: AbstractTemporalAdjoint | None = None,
        dt0: float | None = None,
        max_steps: int = 4096,
        explicit_fields: LiftedRoughVectorFields | None = None,
    ) -> None:
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be positive.")
        if explicit_fields is not None and not callable(explicit_fields):
            raise TypeError("explicit_fields must be callable or None.")
        resolved_solver: AbstractTemporalSolver = (
            Tsit5() if ode_solver is None else ode_solver
        )
        if not isinstance(resolved_solver, AbstractTemporalSolver):
            raise TypeError(
                "ode_solver must be an AbstractTemporalSolver or None; "
                f"got {type(resolved_solver).__name__}."
            )
        if stepsize_controller is None:
            resolved_controller: AbstractDifferentialStepController = (
                PIDController(rtol=1e-7, atol=1e-9)
                if isinstance(resolved_solver, AbstractAdaptiveTemporalSolver)
                else ConstantStepSize()
            )
        else:
            if not isinstance(stepsize_controller, AbstractDifferentialStepController):
                raise TypeError(
                    "stepsize_controller must be an AbstractDifferentialStepController "
                    f"or None; got {type(stepsize_controller).__name__}."
                )
            resolved_controller = stepsize_controller
        resolved_adjoint: AbstractTemporalAdjoint = (
            OnlineBinomialAdjoint() if adjoint is None else adjoint
        )
        if not isinstance(resolved_adjoint, AbstractTemporalAdjoint):
            raise TypeError(
                "adjoint must be an AbstractTemporalAdjoint or None; "
                f"got {type(resolved_adjoint).__name__}."
            )
        resolved_dt0 = None if dt0 is None else float(dt0)
        resolved_max_steps = int(max_steps)
        self.ode_solver = resolved_solver
        self.stepsize_controller = resolved_controller
        self.adjoint = resolved_adjoint
        self.explicit_fields = explicit_fields
        self.dt0 = resolved_dt0
        self.max_steps = resolved_max_steps
        self.solver_name = "LogODE"
        self.solver_id = _logode_solver_id(
            resolved_solver,
            resolved_controller,
            resolved_adjoint,
            resolved_dt0,
            resolved_max_steps,
            explicit_fields,
        )
        self.required_depth = 1

    def integrate(
        self,
        problem: RoughDifferentialProblem,
        control: AbstractRoughControl,
        /,
    ) -> tuple[Array, Array, Mapping[str, Array]]:
        log_control = _validate_log_control(problem, control)
        local_size = int(np.prod(problem.local_shape))

        def one_path(
            path_coefficients: Array,
        ) -> tuple[Array, Array, _LogODEIntervalStats]:
            def advance(
                state: Array, item: _LogODEScanItem
            ) -> tuple[Array, _LogODEScanOutput]:
                left_time, _right_time, coefficients = item
                retraction = problem.geometry.local_retraction(state)
                local_zero = jnp.zeros(problem.local_shape, dtype=state.dtype).reshape(
                    (local_size,)
                )
                if log_control.joint_time:
                    initial_coordinates = jnp.concatenate(
                        (jnp.asarray(left_time).reshape((1,)), local_zero)
                    )
                else:
                    initial_coordinates = local_zero

                def vector_field(
                    _artificial_time: object, coordinates: Array, _args: object
                ) -> Array:
                    if self.explicit_fields is None:
                        return _automatic_log_field(
                            problem,
                            log_control,
                            retraction,
                            left_time,
                            coordinates,
                            coefficients,
                        )
                    return _explicit_log_field(
                        problem,
                        log_control,
                        retraction,
                        left_time,
                        coordinates,
                        coefficients,
                        self.explicit_fields,
                    )

                inner_problem = DifferentialProblem(
                    vector_field,
                    initial_coordinates,
                    t0=0.0,
                    t1=1.0,
                )
                native = solve_differential(
                    inner_problem,
                    save_times=jnp.asarray([1.0], dtype=jnp.float64),
                    solver=self.ode_solver,
                    stepsize_controller=self.stepsize_controller,
                    adjoint=self.adjoint,
                    dt0=self.dt0,
                    max_steps=self.max_steps,
                    throw=False,
                )
                final_coordinates = native.states[0]
                final_local = (
                    final_coordinates[1:].reshape(problem.local_shape)
                    if log_control.joint_time
                    else final_coordinates.reshape(problem.local_shape)
                )
                next_state = retraction(final_local)
                status = jnp.asarray(native.backend_result, dtype=jnp.int32)
                stats = (
                    jnp.asarray(native.stats["num_steps"], dtype=jnp.int32),
                    jnp.asarray(native.stats["num_accepted_steps"], dtype=jnp.int32),
                    jnp.asarray(native.stats["num_rejected_steps"], dtype=jnp.int32),
                )
                return next_state, (next_state, status, stats)

            _, (stepped, statuses, stats) = jax.lax.scan(
                advance,
                problem.initial_state,
                (
                    log_control.times[:-1],
                    log_control.times[1:],
                    path_coefficients,
                ),
            )
            states = jnp.concatenate((problem.initial_state[None, ...], stepped), axis=0)
            return states, statuses, stats

        if log_control.sample_shape:
            path_count = int(np.prod(log_control.sample_shape))
            coefficients = log_control.log_coefficients.reshape(
                (path_count, log_control.num_steps, log_control.primitive_basis.size)
            )
            states, statuses, stats = jax.vmap(one_path)(coefficients)
            states = states.reshape(
                log_control.sample_shape
                + (log_control.num_steps + 1,)
                + problem.state_shape
            )
            statuses = statuses.reshape(
                log_control.sample_shape + (log_control.num_steps,)
            )
            stats = tuple(
                value.reshape(log_control.sample_shape + (log_control.num_steps,))
                for value in stats
            )
        else:
            states, statuses, stats = one_path(log_control.log_coefficients)
        statistics = {
            "num_steps": stats[0],
            "num_accepted_steps": stats[1],
            "num_rejected_steps": stats[2],
        }
        return states, statuses, statistics


class _MatrixOperator(StrictModule):
    matrix: Array

    def __call__(self, value: Array, /) -> Array:
        return (self.matrix @ value.reshape((-1,))).reshape(value.shape)


class _CommutatorOperator(StrictModule):
    left: Callable[[Array], ArrayLike]
    right: Callable[[Array], ArrayLike]

    def __call__(self, value: Array, /) -> Array:
        return jnp.asarray(self.right(jnp.asarray(self.left(value)))) - jnp.asarray(
            self.left(jnp.asarray(self.right(value)))
        )


class _WeightedOperator(StrictModule):
    operators: tuple[Callable[[Array], ArrayLike], ...]
    coefficients: Array

    def __call__(self, value: Array, /) -> Array:
        images = jnp.stack(
            tuple(jnp.asarray(operator(value)) for operator in self.operators), axis=0
        )
        return jnp.tensordot(self.coefficients, images, axes=((0,), (0,)))


def _operator(value: Any, /) -> Callable[[Array], ArrayLike]:
    if callable(value):
        return value
    matrix = jnp.asarray(value)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A matrix linear operator must be square.")
    return _MatrixOperator(matrix)


def _lift_linear_operators(
    operators: tuple[Callable[[Array], ArrayLike], ...], basis: PrimitiveBasis, /
) -> tuple[Callable[[Array], ArrayLike], ...]:
    lifted: list[Callable[[Array], ArrayLike]] = []
    for word, children in zip(basis.words, basis.children):
        if children is None:
            lifted.append(operators[word[0]])
        else:
            left_index, right_index = children
            lifted.append(_CommutatorOperator(lifted[left_index], lifted[right_index]))
    return tuple(lifted)


@final
class LinearLogODE(AbstractRoughSolver):
    """Explicit linear/operator log-ODE specialization using commutator lifts."""

    operators: tuple[Callable[[Array], ArrayLike], ...]
    matrix_function_policy: MatrixFunctionPolicy
    solver_name: str = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    required_depth: int = eqx.field(static=True)

    def __init__(
        self,
        operators: Sequence[Any],
        /,
        *,
        matrix_function_policy: MatrixFunctionPolicy | None = None,
    ) -> None:
        resolved = tuple(_operator(operator) for operator in operators)
        if not resolved:
            raise ValueError("operators must be non-empty.")
        if matrix_function_policy is not None and not isinstance(
            matrix_function_policy, MatrixFunctionPolicy
        ):
            raise TypeError(
                "matrix_function_policy must be a MatrixFunctionPolicy or None."
            )
        resolved_policy = (
            MatrixFunctionPolicy()
            if matrix_function_policy is None
            else matrix_function_policy
        )
        self.operators = resolved
        self.matrix_function_policy = resolved_policy
        self.solver_name = "LinearLogODE"
        self.solver_id = (
            "rough-solver:linear-logode:"
            f"{resolved_policy.method}:{resolved_policy.max_dimension}:"
            f"{resolved_policy.orthogonalization}:"
            f"{resolved_policy.error_tolerance}"
        )
        self.required_depth = 1

    def integrate(
        self,
        problem: RoughDifferentialProblem,
        control: AbstractRoughControl,
        /,
    ) -> tuple[Array, Array, Mapping[str, Array]]:
        log_control = _validate_log_control(problem, control)
        if problem.time_dependent:
            raise ValueError("LinearLogODE only supports autonomous explicit operators.")
        if (
            not problem.geometry.trivial
            or problem.state_shape != problem.local_shape
            or problem.state_shape != problem.tangent_shape
        ):
            raise ValueError(
                "LinearLogODE requires equal point, local, and tangent spaces with trivial Euclidean geometry."
            )
        if len(self.operators) != log_control.dimension:
            raise ValueError(
                "LinearLogODE requires one explicit operator per control channel."
            )
        for operator in self.operators:
            image = jnp.asarray(operator(problem.initial_state))
            if image.shape != problem.state_shape:
                raise ValueError("Each linear operator must preserve the state shape.")
        lifted = _lift_linear_operators(self.operators, log_control.primitive_basis)

        def one_path(path_coefficients: Array) -> tuple[Array, Array]:
            def advance(
                state: Array, coefficients: Array
            ) -> tuple[Array, tuple[Array, Array]]:
                combined = _WeightedOperator(lifted, coefficients)
                space = ArraySpace(state.shape, dtype=state.dtype)
                canonical_operator = FunctionLinearOperator(
                    combined,
                    source=space,
                    target=space,
                    closure_convert=False,
                )
                result = matrix_exponential_action(
                    canonical_operator,
                    state,
                    jnp.asarray(1.0, dtype=state.dtype),
                    policy=self.matrix_function_policy,
                )
                finite = (
                    jnp.all(jnp.isfinite(result.value))
                    & jnp.all(jnp.isfinite(result.diagnostics.error_estimate))
                    & jnp.all(jnp.isfinite(result.diagnostics.residual_estimate))
                )
                admissible_breakdown = (
                    (
                        result.diagnostics.breakdown_status
                        == int(KrylovBreakdownStatus.NONE)
                    )
                    | (
                        result.diagnostics.breakdown_status
                        == int(KrylovBreakdownStatus.HAPPY)
                    )
                    | (
                        result.diagnostics.breakdown_status
                        == int(KrylovBreakdownStatus.RANK_DEFICIENT_START)
                    )
                )
                status = jnp.where(
                    ~finite,
                    _LINEAR_LOGODE_NONFINITE,
                    jnp.where(
                        ~admissible_breakdown,
                        _LINEAR_LOGODE_BREAKDOWN,
                        jnp.where(
                            result.successful,
                            _LINEAR_LOGODE_SUCCESS,
                            _LINEAR_LOGODE_UNCONVERGED,
                        ),
                    ),
                ).astype(jnp.int32)
                return result.value, (result.value, status)

            _, (stepped, statuses) = jax.lax.scan(
                advance, problem.initial_state, path_coefficients
            )
            states = jnp.concatenate((problem.initial_state[None, ...], stepped), axis=0)
            return states, statuses

        if log_control.sample_shape:
            path_count = int(np.prod(log_control.sample_shape))
            coefficients = log_control.log_coefficients.reshape(
                (path_count, log_control.num_steps, log_control.primitive_basis.size)
            )
            flat_states, flat_statuses = jax.vmap(one_path)(coefficients)
            states = flat_states.reshape(
                log_control.sample_shape
                + (log_control.num_steps + 1,)
                + problem.state_shape
            )
            statuses = flat_statuses.reshape(
                log_control.sample_shape + (log_control.num_steps,)
            )
        else:
            states, statuses = one_path(log_control.log_coefficients)
        interval_shape = log_control.sample_shape + (log_control.num_steps,)
        accepted = statuses == _LINEAR_LOGODE_SUCCESS
        statistics = {
            "num_steps": jnp.ones(interval_shape, dtype=jnp.int32),
            "num_accepted_steps": accepted.astype(jnp.int32),
            "num_rejected_steps": (~accepted).astype(jnp.int32),
        }
        return states, statuses, statistics


__all__ = [
    "LinearLogODE",
    "LogODE",
]
