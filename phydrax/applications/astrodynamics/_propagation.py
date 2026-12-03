#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...dynamics import ContinuousSystem
from ...solver import (
    AbstractDifferentialStepController,
    AbstractTemporalAdjoint,
    AbstractTemporalSolver,
    DifferentialProblem,
    DifferentialSolution,
    SeparableHamiltonianVectorField,
    solve_differential,
    StormerVerlet,
    TemporalStatus,
)
from ...typing import checked
from ._forces import (
    AbstractAstrodynamicsForce,
    astrodynamics_continuous_system,
    PointMassGravity,
)
from ._state import CartesianOrbitState, CartesianOrbitTrajectory
from ._status import AstrodynamicsStatus
from ._two_body import propagate_universal_kepler, UniversalKeplerPolicy


def _norm(value: Array, /) -> Array:
    return jnp.sqrt(jnp.sum(value * value, axis=-1))


class AstrodynamicsPropagationDiagnostics(StrictModule):
    specific_energy: Array
    angular_momentum: Array
    energy_drift: Array
    angular_momentum_drift: Array


class AstrodynamicsPropagationResult(StrictModule):
    solution: DifferentialSolution | None
    trajectory: CartesianOrbitTrajectory
    diagnostics: AstrodynamicsPropagationDiagnostics
    successful: Array
    plan_id: str = eqx.field(static=True)


class _PointMassPotentialGradient(StrictModule):
    mu: Array

    def __call__(self, time: Array, position: Array, args: Any, /) -> Array:
        del time, args
        radius = jnp.sqrt(jnp.sum(position * position))
        return self.mu * position / jnp.where(radius > 0.0, radius**3, 1.0)


class _UnitKineticGradient(StrictModule):
    def __call__(self, time: Array, momentum: Array, args: Any, /) -> Array:
        del time, args
        return momentum


class AstrodynamicsPropagationPlan(StrictModule):
    """Thin astrodynamics assembly over native analytic and solver substrates."""

    force: AbstractAstrodynamicsForce
    save_times: Array
    solver: AbstractTemporalSolver | None
    stepsize_controller: AbstractDifferentialStepController | None
    adjoint: AbstractTemporalAdjoint | None
    dt0: Array | None
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        force: AbstractAstrodynamicsForce,
        save_times: ArrayLike,
        /,
        *,
        solver: AbstractTemporalSolver | None = None,
        stepsize_controller: AbstractDifferentialStepController | None = None,
        adjoint: AbstractTemporalAdjoint | None = None,
        dt0: ArrayLike | None = None,
        relative_tolerance: float = 1.0e-9,
        absolute_tolerance: float = 1.0e-11,
        max_steps: int = 4096,
        dense: bool = False,
        solver_id: str | None = None,
        stepsize_controller_id: str | None = None,
        adjoint_id: str | None = None,
    ) -> None:
        times = jnp.asarray(save_times, dtype=jnp.float64)
        if times.ndim != 1 or times.size < 2:
            raise ValueError(
                "save_times must be a rank-one array with at least two nodes."
            )
        times_host = np.asarray(times)
        if np.any(~np.isfinite(times_host)) or np.any(np.diff(times_host) <= 0.0):
            raise ValueError("save_times must be finite and strictly increasing.")
        rtol = float(relative_tolerance)
        atol = float(absolute_tolerance)
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an integer.")
        steps = max_steps
        if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0.0 or atol <= 0.0:
            raise ValueError("Propagation tolerances must be finite and positive.")
        if steps <= 0:
            raise ValueError("max_steps must be positive.")
        if not isinstance(dense, bool):
            raise TypeError("dense must be a bool.")
        component_ids = []
        for name, component, identifier in (
            ("solver", solver, solver_id),
            ("stepsize_controller", stepsize_controller, stepsize_controller_id),
            ("adjoint", adjoint, adjoint_id),
        ):
            if component is None:
                if identifier is not None:
                    raise ValueError(f"{name}_id requires a configured {name}.")
                component_ids.append("default")
            else:
                normalized = "" if identifier is None else str(identifier).strip()
                if not normalized:
                    raise ValueError(f"{name}_id is required for a configured {name}.")
                component_ids.append(normalized)
        dt0_value = None if dt0 is None else np.asarray(dt0, dtype=np.float64)
        if dt0_value is not None and (
            dt0_value.shape != () or not np.isfinite(dt0_value) or dt0_value <= 0.0
        ):
            raise ValueError("dt0 must be a finite positive scalar or None.")
        self.force = force
        self.save_times = times
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.adjoint = adjoint
        self.dt0 = (
            None if dt0_value is None else jnp.asarray(dt0_value, dtype=times.dtype)
        )
        self.relative_tolerance = rtol
        self.absolute_tolerance = atol
        self.max_steps = steps
        self.dense = dense
        self.plan_id = canonical_fingerprint(
            {
                "kind": "astrodynamics-propagation-plan",
                "force": force.force_id,
                "save_times": array_tree_fingerprint(times_host),
                "solver": component_ids[0],
                "stepsize_controller": component_ids[1],
                "adjoint": component_ids[2],
                "dt0": None if dt0_value is None else array_tree_fingerprint(dt0_value),
                "rtol": rtol,
                "atol": atol,
                "max_steps": steps,
                "dense": dense,
            }
        )

    def _drift(self) -> SeparableHamiltonianVectorField | ContinuousSystem:
        if isinstance(self.solver, StormerVerlet):
            if not isinstance(self.force, PointMassGravity):
                raise TypeError("StormerVerlet currently requires PointMassGravity.")
            return SeparableHamiltonianVectorField(
                _PointMassPotentialGradient(self.force.mu),
                _UnitKineticGradient(),
                3,
            )
        return astrodynamics_continuous_system(self.force)

    def _diagnostics(
        self, states: Array, args: Any, /
    ) -> AstrodynamicsPropagationDiagnostics:
        times = self.save_times
        evaluations = jax.vmap(
            lambda time, state: self.force.evaluate(time, state, args)
        )(times, states)
        speed_squared = jnp.sum(states[:, 3:] ** 2, axis=-1)
        specific_energy = 0.5 * speed_squared + evaluations.potential
        angular_momentum = jnp.cross(states[:, :3], states[:, 3:])
        energy_drift = specific_energy - specific_energy[0]
        angular_momentum_drift = _norm(angular_momentum - angular_momentum[0])
        return AstrodynamicsPropagationDiagnostics(
            specific_energy,
            angular_momentum,
            energy_drift,
            angular_momentum_drift,
        )

    @checked
    def solve(
        self,
        initial_state: CartesianOrbitState,
        args: Any = None,
        /,
    ) -> AstrodynamicsPropagationResult:
        self.force.context.require_compatible(initial_state.context)
        drift = self._drift()
        problem = DifferentialProblem(
            drift,
            initial_state.packed(),
            t0=self.save_times[0],
            t1=self.save_times[-1],
            args=args,
            state_geometry=(
                self.solver.geometry if isinstance(self.solver, StormerVerlet) else None
            ),
            problem_id=f"astrodynamics-problem:{self.plan_id}",
        )
        solution = solve_differential(
            problem,
            save_times=self.save_times,
            solver=self.solver,
            stepsize_controller=self.stepsize_controller,
            adjoint=self.adjoint,
            dt0=self.dt0,
            rtol=self.relative_tolerance,
            atol=self.absolute_tolerance,
            dense=self.dense,
            max_steps=self.max_steps,
            throw=False,
            solver_configuration_id=self.plan_id,
        )
        valid = solution.valid
        solver_ok = (
            solution.backend_result == jnp.int32(TemporalStatus.SUCCESS)
        ) & solution.backend_successful
        status = jnp.where(
            valid & solver_ok,
            int(AstrodynamicsStatus.SUCCESS),
            int(AstrodynamicsStatus.NONCONVERGED),
        ).astype(jnp.int32)
        trajectory = CartesianOrbitTrajectory(
            solution.times,
            solution.states,
            valid,
            status,
            initial_state.context,
            trajectory_id=f"trajectory:{self.plan_id}",
        )
        diagnostics = self._diagnostics(solution.states, args)
        return AstrodynamicsPropagationResult(
            solution,
            trajectory,
            diagnostics,
            solution.successful,
            self.plan_id,
        )

    def solve_analytic_two_body(
        self,
        initial_state: CartesianOrbitState,
        /,
        *,
        policy: UniversalKeplerPolicy | None = None,
    ) -> AstrodynamicsPropagationResult:
        force = self.force
        if not isinstance(force, PointMassGravity):
            raise TypeError("Analytic propagation requires PointMassGravity.")
        force.context.require_compatible(initial_state.context)
        elapsed = self.save_times - self.save_times[0]

        def one(delta: Array) -> tuple[Array, Array, Array]:
            result = propagate_universal_kepler(
                initial_state,
                delta,
                force.mu,
                policy=policy,
            )
            return result.state.packed(), result.valid, result.status

        states, valid, status = jax.vmap(one)(elapsed)
        trajectory = CartesianOrbitTrajectory(
            self.save_times,
            states,
            valid,
            status,
            initial_state.context,
            trajectory_id=f"analytic-trajectory:{self.plan_id}",
        )
        diagnostics = self._diagnostics(states, None)
        return AstrodynamicsPropagationResult(
            None,
            trajectory,
            diagnostics,
            jnp.all(valid),
            self.plan_id,
        )


__all__ = [
    "AstrodynamicsPropagationDiagnostics",
    "AstrodynamicsPropagationPlan",
    "AstrodynamicsPropagationResult",
]
