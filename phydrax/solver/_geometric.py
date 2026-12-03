#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native retraction, Lie-group, and symplectic geometric temporal solvers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import checked, parse, PyTree

from .._strict import StrictModule
from .._temporal_precision import TemporalPrecisionPolicy
from .._tree_math import tree_allfinite
from ..metrix import AbstractStateGeometry, EuclideanStateGeometry
from ..stochastic._brownian_tree import LevyAreaKind
from ._temporal_interpolation import AbstractLocalInterpolation
from ._temporal_method import TemporalMethodCapabilities
from ._temporal_solvers import (
    _sample_brownian,
    AbstractStochasticTemporalSolver,
    AbstractTemporalSolver,
    evaluate_vector_field,
    SolverStepOutcome,
    TemporalStepContext,
)
from ._temporal_status import temporal_status_array, TemporalStatus


def _clock_scalar(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array):
        raise TypeError(f"{name} must be real-valued.")
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    return array


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    """Cast a real clock scalar to match a leaf without upcasting its precision."""
    real_dtype = np.empty((), dtype=jnp.dtype(leaf.dtype)).real.dtype
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _resolve_geometric_clock(
    t0: ArrayLike,
    t1: ArrayLike,
    precision: TemporalPrecisionPolicy,
    /,
) -> tuple[Array, Array, Array]:
    t0_arr = precision.coefficient(_clock_scalar(t0, "t0"))
    if not jnp.issubdtype(t0_arr.dtype, jnp.floating):
        t0_arr = t0_arr.astype(jnp.float64)
    t1_arr = precision.coefficient(_clock_scalar(t1, "t1").astype(t0_arr.dtype))
    return t0_arr, t1_arr, t1_arr - t0_arr


def _normalized_coordinate(t: ArrayLike, t0: Array, t1: Array, /) -> tuple[Array, Array]:
    query = _clock_scalar(t, "t").astype(t0.dtype)
    dt = t1 - t0
    zero_width = dt == jnp.asarray(0.0, dtype=dt.dtype)
    safe_dt = jnp.where(zero_width, jnp.ones_like(dt), dt)
    theta = jnp.where(zero_width, jnp.zeros_like(dt), (query - t0) / safe_dt)
    inv_dt = jnp.where(zero_width, jnp.zeros_like(dt), jnp.ones_like(dt) / safe_dt)
    return theta, inv_dt


def _resolve_start_side(right_at_start: Array | None, /) -> Array:
    return (
        jnp.asarray(True, dtype=jnp.bool_)
        if right_at_start is None
        else jnp.asarray(right_at_start, dtype=jnp.bool_)
    )


def _finite_status(state: Array, /) -> Array:
    return jnp.where(
        tree_allfinite(state),
        temporal_status_array(TemporalStatus.SUCCESS),
        temporal_status_array(TemporalStatus.NONFINITE_STATE),
    )


@final
class GeometricDensePayload(StrictModule):
    """Per-step retraction payload stored in dense segment buffers."""

    y0: Array
    y1: Array
    local_increment: Array
    geometry: AbstractStateGeometry


@final
class GeometricLocalInterpolation(AbstractLocalInterpolation):
    """One-step interpolation that evaluates through a state retraction."""

    t0: Array
    t1: Array
    y0: Array
    y1: Array
    local_increment: Array
    geometry: AbstractStateGeometry

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: ArrayLike,
        y1: ArrayLike,
        local_increment: ArrayLike,
        geometry: AbstractStateGeometry,
    ) -> None:
        if not isinstance(geometry, AbstractStateGeometry):
            raise TypeError("geometry must be an AbstractStateGeometry.")
        start = _clock_scalar(t0, "t0")
        end = _clock_scalar(t1, "t1").astype(start.dtype)
        self.t0 = start
        self.t1 = end
        self.y0 = jnp.asarray(y0)
        self.y1 = jnp.asarray(y1)
        self.local_increment = jnp.asarray(local_increment)
        self.geometry = geometry

    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> Array:
        if not isinstance(left, bool):
            raise TypeError("left must be a bool.")
        if t1 is not None:
            return self.evaluate(t1, left=left) - self.evaluate(t, left=left)
        theta, _ = _normalized_coordinate(t, self.t0, self.t1)
        weight = _scalar_for_leaf(theta, self.local_increment)
        interior = self.geometry.retract(self.y0, weight * self.local_increment)
        zero = jnp.asarray(0.0, dtype=theta.dtype)
        one = jnp.asarray(1.0, dtype=theta.dtype)
        return jnp.where(
            theta <= zero,
            self.y0,
            jnp.where(theta >= one, self.y1, interior),
        )

    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> Array:
        if not isinstance(left, bool):
            raise TypeError("left must be a bool.")
        theta, inv_dt = _normalized_coordinate(t, self.t0, self.t1)
        weight = _scalar_for_leaf(theta, self.local_increment)
        inv = _scalar_for_leaf(inv_dt, self.local_increment)
        local = weight * self.local_increment
        local_velocity = inv * self.local_increment
        return jnp.asarray(
            self.geometry.retraction_jvp(
                self.y0,
                local,
                local_velocity,
            )
        )

    @classmethod
    def from_local_data(
        cls, t0: Array, t1: Array, local_data: Any, /
    ) -> GeometricLocalInterpolation:
        if not isinstance(local_data, GeometricDensePayload):
            raise TypeError(
                "GeometricLocalInterpolation local_data must be a GeometricDensePayload."
            )
        return cls(
            t0,
            t1,
            local_data.y0,
            local_data.y1,
            local_data.local_increment,
            local_data.geometry,
        )

    def to_local_data(self) -> GeometricDensePayload:
        return GeometricDensePayload(
            y0=self.y0,
            y1=self.y1,
            local_increment=self.local_increment,
            geometry=self.geometry,
        )


class AbstractGeometricSolver(AbstractTemporalSolver):
    """Native temporal solver contract for explicit retraction and symplectic stages.

    ``stage_abscissae`` statically enumerates every time coefficient used by
    ``step``. ``causal_stage_extent`` is a finite positive static bound on those
    coefficients; delay backends use it to certify fixed steps before tracing
    the numerical loop.
    """

    geometry: eqx.AbstractVar[AbstractStateGeometry]
    resolved_method: eqx.AbstractVar[str]
    stage_abscissae: eqx.AbstractVar[tuple[float, ...]]
    causal_stage_extent: eqx.AbstractVar[float]


def _require_exact_differential(
    geometry: AbstractStateGeometry,
    owner: str,
    /,
) -> None:
    if not geometry.supports_exact_differential:
        raise ValueError(
            f"{owner} requires geometry with exact retraction differential capability."
        )


def _physical_tangent(
    geometry: AbstractStateGeometry,
    state: Array,
    value: Array,
    owner: str,
    /,
) -> Array:
    point = jnp.asarray(state)
    candidate = jnp.asarray(value)
    tangent_zero = jnp.asarray(geometry.project_tangent(point, jnp.zeros_like(point)))
    if candidate.shape != tangent_zero.shape:
        raise ValueError(
            f"{owner} must have physical tangent shape {tangent_zero.shape}; got {candidate.shape}."
        )
    if candidate.shape != point.shape:
        return candidate
    return jnp.asarray(geometry.project_tangent(point, candidate))


def _local_zero(geometry: AbstractStateGeometry, state: Array, /) -> Array:
    point = jnp.asarray(state)
    tangent_zero = jnp.asarray(geometry.project_tangent(point, jnp.zeros_like(point)))
    return jnp.asarray(geometry.retraction_inverse_jvp(point, point, tangent_zero))


def _local_velocity(
    geometry: AbstractStateGeometry,
    state: Array,
    point: Array,
    tangent: Array,
    /,
) -> Array:
    return jnp.asarray(geometry.retraction_inverse_jvp(state, point, tangent))


def _geometric_dense_spec(geometry: AbstractStateGeometry, y0: PyTree[Any], /) -> Any:
    y0_arr = jnp.asarray(y0)
    local_zero = _local_zero(geometry, y0_arr)
    template = GeometricDensePayload(
        y0=y0_arr,
        y1=y0_arr,
        local_increment=local_zero,
        geometry=geometry,
    )
    return jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
        template,
    )


def _geometric_outcome(
    geometry: AbstractStateGeometry,
    y0: Array,
    y1: Array,
    local_increment: Array,
    /,
) -> SolverStepOutcome:
    zero = jnp.int32(0)
    return SolverStepOutcome(
        y1=y1,
        y_error=None,
        dense_info=GeometricDensePayload(
            y0=y0,
            y1=y1,
            local_increment=local_increment,
            geometry=geometry,
        ),
        solver_state=None,
        status=_finite_status(y1),
        nonlinear_iterations=zero,
        linear_iterations=zero,
    )


@final
class GeometricEuler(AbstractGeometricSolver):
    """First-order retraction Euler method for deterministic dynamics."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        GeometricLocalInterpolation
    )
    geometry: AbstractStateGeometry
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)

    @checked
    def __init__(self, geometry: AbstractStateGeometry, /) -> None:
        _require_exact_differential(geometry, "GeometricEuler")
        solver_id = f"solver:geometric-euler:{geometry.geometry_id}"
        abscissae = (0.0,)
        extent = 1.0
        self.geometry = geometry
        self.solver_id = solver_id
        self.resolved_method = f"euler:{geometry.retraction_method}"
        self.stage_abscissae = abscissae
        self.causal_stage_extent = extent
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode", "geometric-ode"),
            method_class="geometric",
            order=1,
            dense_order=1,
            adaptive=False,
            stage_abscissae=abscissae,
            causal_stage_extent=extent,
            verified=True,
            method_id=solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_end, dense
        if ctx.drift is None:
            raise ValueError("GeometricEuler requires ctx.drift.")
        y0_arr = jnp.asarray(y0)
        t0_c, _, dt_c = _resolve_geometric_clock(t0, t1, ctx.precision)
        r_start = _resolve_start_side(right_at_start)
        raw = jnp.asarray(
            evaluate_vector_field(ctx.drift, t0_c, y0_arr, args, right=r_start)
        )
        value = _scalar_for_leaf(dt_c, raw) * raw
        tangent = _physical_tangent(
            self.geometry,
            y0_arr,
            value,
            "GeometricEuler vector field",
        )
        local = _local_velocity(self.geometry, y0_arr, y0_arr, tangent)
        y1 = jnp.asarray(self.geometry.retract(y0_arr, local))
        return _geometric_outcome(self.geometry, y0_arr, y1, local)

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _geometric_dense_spec(self.geometry, y0)


class SeparableHamiltonianVectorField(StrictModule):
    """Canonical vector field for ``H(q, p) = V(q) + T(p)``."""

    potential_gradient: Callable[[Array, Array, Any], Array]
    kinetic_gradient: Callable[[Array, Array, Any], Array]
    configuration_dimension: int = eqx.field(static=True)

    def __init__(
        self,
        potential_gradient: Callable[[Array, Array, Any], Array],
        kinetic_gradient: Callable[[Array, Array, Any], Array],
        configuration_dimension: int,
        /,
    ) -> None:
        if not callable(potential_gradient) or not callable(kinetic_gradient):
            raise TypeError("Hamiltonian gradients must be callable.")
        if int(configuration_dimension) <= 0:
            raise ValueError("configuration_dimension must be positive.")
        self.potential_gradient = potential_gradient
        self.kinetic_gradient = kinetic_gradient
        self.configuration_dimension = int(configuration_dimension)

    def split(self, state: Array, /) -> tuple[Array, Array]:
        state_array = jnp.asarray(state)
        expected = 2 * self.configuration_dimension
        if state_array.shape[-1] != expected:
            raise ValueError(
                f"Canonical phase state must have trailing dimension {expected}; got {state_array.shape[-1]}."
            )
        return (
            state_array[..., : self.configuration_dimension],
            state_array[..., self.configuration_dimension :],
        )

    def __call__(self, time: Array, state: Array, args: Any, /) -> Array:
        configuration, momentum = self.split(state)
        velocity = jnp.asarray(self.kinetic_gradient(time, momentum, args))
        force = -jnp.asarray(self.potential_gradient(time, configuration, args))
        if velocity.shape != configuration.shape or force.shape != momentum.shape:
            raise ValueError(
                "Hamiltonian gradients must have the corresponding phase-state shape."
            )
        return jnp.concatenate((velocity, force), axis=-1)


def _separable_hamiltonian_from_context(
    ctx: TemporalStepContext, /
) -> SeparableHamiltonianVectorField:
    if isinstance(ctx.hamiltonian, SeparableHamiltonianVectorField):
        return ctx.hamiltonian
    if isinstance(ctx.drift, SeparableHamiltonianVectorField):
        return ctx.drift
    raise TypeError(
        "StormerVerlet requires a SeparableHamiltonianVectorField in ctx.hamiltonian or ctx.drift."
    )


@final
class StormerVerlet(AbstractGeometricSolver):
    """Second-order symplectic integrator for separable canonical Hamiltonians."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        GeometricLocalInterpolation
    )
    configuration_dimension: int = eqx.field(static=True)
    geometry: AbstractStateGeometry
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)

    def __init__(self, configuration_dimension: int, /) -> None:
        if int(configuration_dimension) <= 0:
            raise ValueError("configuration_dimension must be positive.")
        solver_id = "solver:stormer-verlet:canonical"
        abscissae = (0.0, 0.5, 1.0)
        extent = 1.0
        self.configuration_dimension = int(configuration_dimension)
        self.geometry = EuclideanStateGeometry(
            geometry_id="state-geometry:canonical-phase"
        )
        self.solver_id = solver_id
        self.resolved_method = "kick-drift-kick"
        self.stage_abscissae = abscissae
        self.causal_stage_extent = extent
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode", "geometric-ode"),
            method_class="geometric",
            order=2,
            dense_order=1,
            adaptive=False,
            stage_abscissae=abscissae,
            causal_stage_extent=extent,
            symplectic=True,
            reversible=True,
            verified=True,
            method_id=solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del t0, t1, args
        vector_field = _separable_hamiltonian_from_context(ctx)
        if vector_field.configuration_dimension != self.configuration_dimension:
            raise ValueError(
                "Solver and Hamiltonian vector field configuration dimensions differ."
            )
        vector_field.split(jnp.asarray(y0))
        return None

    def step(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_start, right_at_end, dense
        vector_field = _separable_hamiltonian_from_context(ctx)
        y0_arr = jnp.asarray(y0)
        configuration, momentum = vector_field.split(y0_arr)
        t0_c, t1_c, dt_c = _resolve_geometric_clock(t0, t1, ctx.precision)
        half = jnp.asarray(0.5, dtype=t0_c.dtype)
        t_mid = t0_c + half * dt_c
        half_dt = _scalar_for_leaf(half * dt_c, y0_arr)
        full_dt = _scalar_for_leaf(dt_c, y0_arr)
        half_momentum = momentum - half_dt * jnp.asarray(
            vector_field.potential_gradient(t0_c, configuration, args)
        )
        next_configuration = configuration + full_dt * jnp.asarray(
            vector_field.kinetic_gradient(t_mid, half_momentum, args)
        )
        next_momentum = half_momentum - half_dt * jnp.asarray(
            vector_field.potential_gradient(t1_c, next_configuration, args)
        )
        y1 = jnp.concatenate((next_configuration, next_momentum), axis=-1)
        return _geometric_outcome(self.geometry, y0_arr, y1, y1 - y0_arr)

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _geometric_dense_spec(self.geometry, y0)


RKMKMethod: TypeAlias = Literal["midpoint", "rk4"]


@final
class RKMK(AbstractGeometricSolver):
    """Explicit Runge--Kutta--Munthe-Kaas method in retraction coordinates."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        GeometricLocalInterpolation
    )
    method: RKMKMethod = eqx.field(static=True)
    geometry: AbstractStateGeometry
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: AbstractStateGeometry,
        /,
        *,
        method: RKMKMethod = "rk4",
    ) -> None:
        _require_exact_differential(geometry, "RKMK")
        resolved_method = parse(method, RKMKMethod, "method")
        solver_id = f"solver:rkmk:{resolved_method}:{geometry.geometry_id}"
        abscissae = (0.0, 0.5) if resolved_method == "midpoint" else (0.0, 0.5, 0.5, 1.0)
        extent = max(abscissae)
        self.geometry = geometry
        self.method = resolved_method
        self.solver_id = solver_id
        self.resolved_method = f"{resolved_method}:{geometry.retraction_method}"
        self.stage_abscissae = abscissae
        self.causal_stage_extent = extent
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode", "geometric-ode"),
            method_class="geometric",
            order=2 if resolved_method == "midpoint" else 4,
            dense_order=1,
            adaptive=False,
            stage_abscissae=abscissae,
            causal_stage_extent=extent,
            verified=True,
            method_id=solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def _tableau(
        self,
    ) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...], tuple[float, ...]]:
        if self.method == "midpoint":
            return (
                self.stage_abscissae,
                ((), (0.5,)),
                (0.0, 1.0),
            )
        return (
            self.stage_abscissae,
            ((), (0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)),
            (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        )

    def step(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> SolverStepOutcome:
        del solver_state, made_jump, dense
        if ctx.drift is None:
            raise ValueError("RKMK requires ctx.drift.")
        y0_arr = jnp.asarray(y0)
        t0_c, t1_c, dt_c = _resolve_geometric_clock(t0, t1, ctx.precision)
        r_start = _resolve_start_side(right_at_start)
        r_end = (
            jnp.asarray(True, dtype=jnp.bool_)
            if right_at_end is None
            else jnp.asarray(right_at_end, dtype=jnp.bool_)
        )
        abscissae, coefficients, weights = self._tableau()
        local_zero = _local_zero(self.geometry, y0_arr)
        stages: list[Array] = []
        for abscissa, row in zip(abscissae, coefficients, strict=True):
            local = jnp.zeros_like(local_zero)
            for coeff, stage in zip(row, stages, strict=True):
                scale = _scalar_for_leaf(
                    jnp.asarray(coeff, dtype=t0_c.dtype) * dt_c, stage
                )
                local = local + scale * stage
            point = jnp.asarray(self.geometry.retract(y0_arr, local))
            side = (
                r_start
                if abscissa == 0.0
                else (r_end if abscissa == 1.0 else jnp.asarray(True, dtype=jnp.bool_))
            )
            t_stage = (
                t1_c
                if abscissa == 1.0
                else t0_c + jnp.asarray(abscissa, dtype=t0_c.dtype) * dt_c
            )
            value = jnp.asarray(
                evaluate_vector_field(ctx.drift, t_stage, point, args, right=side)
            )
            tangent = _physical_tangent(
                self.geometry,
                point,
                value,
                "RKMK vector field",
            )
            stages.append(_local_velocity(self.geometry, y0_arr, point, tangent))
        local_increment = jnp.zeros_like(local_zero)
        for weight, stage in zip(weights, stages, strict=True):
            scale = _scalar_for_leaf(jnp.asarray(weight, dtype=t0_c.dtype) * dt_c, stage)
            local_increment = local_increment + scale * stage
        y1 = jnp.asarray(self.geometry.retract(y0_arr, local_increment))
        return _geometric_outcome(self.geometry, y0_arr, y1, local_increment)

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _geometric_dense_spec(self.geometry, y0)


class CommutatorFreeTableau(StrictModule):
    """Explicit stages and exponential compositions for a CF Lie integrator."""

    abscissae: tuple[float, ...] = eqx.field(static=True)
    stage_coefficients: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    composition_coefficients: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    order: int = eqx.field(static=True)
    tableau_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        abscissae: Sequence[float],
        stage_coefficients: Sequence[Sequence[float]],
        composition_coefficients: Sequence[Sequence[float]],
        order: int,
        tableau_id: str,
    ) -> None:
        nodes = tuple(float(value) for value in abscissae)
        stages = tuple(tuple(float(value) for value in row) for row in stage_coefficients)
        compositions = tuple(
            tuple(float(value) for value in row) for row in composition_coefficients
        )
        if not nodes or len(stages) != len(nodes):
            raise ValueError("A commutator-free tableau needs one row per stage.")
        if any(not isfinite(node) or node < 0.0 for node in nodes):
            raise ValueError(
                "Commutator-free stage abscissae must be finite and nonnegative."
            )
        if any(len(row) != index for index, row in enumerate(stages)):
            raise ValueError("Stage coefficient rows must be strictly lower triangular.")
        if not compositions or any(len(row) != len(nodes) for row in compositions):
            raise ValueError(
                "Every composition row must provide one coefficient per stage."
            )
        if int(order) <= 0:
            raise ValueError("Commutator-free tableau order must be positive.")
        if not isinstance(tableau_id, str) or not tableau_id:
            raise ValueError("tableau_id must be a non-empty string.")
        self.abscissae = nodes
        self.stage_coefficients = stages
        self.composition_coefficients = compositions
        self.order = int(order)
        self.tableau_id = tableau_id


def commutator_free_midpoint_tableau() -> CommutatorFreeTableau:
    """Return the explicit two-stage, second-order CF midpoint tableau."""
    return CommutatorFreeTableau(
        abscissae=(0.0, 1.0),
        stage_coefficients=((), (1.0,)),
        composition_coefficients=((0.5, 0.5),),
        order=2,
        tableau_id="tableau:commutator-free-midpoint",
    )


@final
class CommutatorFreeSolver(AbstractGeometricSolver):
    """Tableau-driven composition method requiring no commutator evaluation."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        GeometricLocalInterpolation
    )
    tableau: CommutatorFreeTableau
    geometry: AbstractStateGeometry
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: AbstractStateGeometry,
        /,
        *,
        tableau: CommutatorFreeTableau | None = None,
    ) -> None:
        _require_exact_differential(geometry, "CommutatorFreeSolver")
        if not geometry.supports_exact_inverse:
            raise ValueError(
                "CommutatorFreeSolver requires exact inverse-retraction capability."
            )
        if not geometry.supports_commutator_free:
            raise ValueError(
                "CommutatorFreeSolver requires shared-trivialization capability."
            )
        resolved = commutator_free_midpoint_tableau() if tableau is None else tableau
        if not isinstance(resolved, CommutatorFreeTableau):
            raise TypeError("tableau must be a CommutatorFreeTableau or None.")
        solver_id = f"solver:commutator-free:{resolved.tableau_id}:{geometry.geometry_id}"
        extent = max(resolved.abscissae) or 1.0
        self.geometry = geometry
        self.tableau = resolved
        self.solver_id = solver_id
        self.resolved_method = f"{resolved.tableau_id}:{geometry.retraction_method}"
        self.stage_abscissae = resolved.abscissae
        self.causal_stage_extent = extent
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("explicit-ode", "geometric-ode"),
            method_class="geometric",
            order=resolved.order,
            dense_order=1,
            adaptive=False,
            stage_abscissae=resolved.abscissae,
            causal_stage_extent=extent,
            verified=resolved.tableau_id == "tableau:commutator-free-midpoint",
            method_id=solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> SolverStepOutcome:
        del solver_state, made_jump, dense
        if ctx.drift is None:
            raise ValueError("CommutatorFreeSolver requires ctx.drift.")
        y0_arr = jnp.asarray(y0)
        t0_c, t1_c, dt_c = _resolve_geometric_clock(t0, t1, ctx.precision)
        r_start = _resolve_start_side(right_at_start)
        r_end = (
            jnp.asarray(True, dtype=jnp.bool_)
            if right_at_end is None
            else jnp.asarray(right_at_end, dtype=jnp.bool_)
        )
        local_zero = _local_zero(self.geometry, y0_arr)
        stages: list[Array] = []
        for abscissa, row in zip(
            self.tableau.abscissae,
            self.tableau.stage_coefficients,
            strict=True,
        ):
            local = jnp.zeros_like(local_zero)
            for coeff, stage in zip(row, stages, strict=True):
                scale = _scalar_for_leaf(
                    jnp.asarray(coeff, dtype=t0_c.dtype) * dt_c, stage
                )
                local = local + scale * stage
            point = jnp.asarray(self.geometry.retract(y0_arr, local))
            side = (
                r_start
                if abscissa == 0.0
                else (r_end if abscissa == 1.0 else jnp.asarray(True, dtype=jnp.bool_))
            )
            t_stage = (
                t1_c
                if abscissa == 1.0
                else t0_c + jnp.asarray(abscissa, dtype=t0_c.dtype) * dt_c
            )
            value = jnp.asarray(
                evaluate_vector_field(ctx.drift, t_stage, point, args, right=side)
            )
            tangent = _physical_tangent(
                self.geometry,
                point,
                value,
                "Commutator-free vector field",
            )
            stages.append(_local_velocity(self.geometry, point, point, tangent))
        y1 = y0_arr
        for row in self.tableau.composition_coefficients:
            local = jnp.zeros_like(local_zero)
            for coeff, stage in zip(row, stages, strict=True):
                scale = _scalar_for_leaf(
                    jnp.asarray(coeff, dtype=t0_c.dtype) * dt_c, stage
                )
                local = local + scale * stage
            y1 = jnp.asarray(self.geometry.retract(y1, local))
        local_increment = jnp.asarray(self.geometry.inverse_retract(y0_arr, y1))
        return _geometric_outcome(self.geometry, y0_arr, y1, local_increment)

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _geometric_dense_spec(self.geometry, y0)


@final
class SRKMK(AbstractGeometricSolver, AbstractStochasticTemporalSolver):
    """Explicit first-order Stratonovich RKMK method for drift plus diffusion."""

    interpolation_cls: ClassVar[type[AbstractLocalInterpolation]] = (
        GeometricLocalInterpolation
    )
    ito: ClassVar[bool] = False
    stratonovich: ClassVar[bool] = True
    minimal_levy_area: ClassVar[LevyAreaKind] = "brownian"

    geometry: AbstractStateGeometry
    capabilities: TemporalMethodCapabilities = eqx.field(static=True)
    solver_id: str = eqx.field(static=True)
    resolved_method: str = eqx.field(static=True)
    stage_abscissae: tuple[float, ...] = eqx.field(static=True)
    causal_stage_extent: float = eqx.field(static=True)

    @checked
    def __init__(self, geometry: AbstractStateGeometry, /) -> None:
        _require_exact_differential(geometry, "SRKMK")
        solver_id = f"solver:srkmk:{geometry.geometry_id}"
        abscissae = (0.0, 1.0)
        extent = 1.0
        self.geometry = geometry
        self.solver_id = solver_id
        self.resolved_method = f"stratonovich-heun:{geometry.retraction_method}"
        self.stage_abscissae = abscissae
        self.causal_stage_extent = extent
        self.capabilities = TemporalMethodCapabilities(
            equation_forms=("sde", "geometric-sde"),
            method_class="geometric",
            order=1,
            dense_order=1,
            strong_orders=(("general", 0.5),),
            adaptive=False,
            stage_abscissae=abscissae,
            causal_stage_extent=extent,
            noise_requirement="general",
            verified=True,
            method_id=solver_id,
        )

    def init(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del ctx, t0, t1, y0, args
        return None

    def step(
        self,
        ctx: TemporalStepContext,
        t0: Array,
        t1: Array,
        y0: PyTree[Any],
        args: Any,
        solver_state: Any,
        made_jump: Array,
        /,
        *,
        right_at_start: Array | None = None,
        right_at_end: Array | None = None,
        dense: bool = True,
    ) -> SolverStepOutcome:
        del solver_state, made_jump, right_at_end, dense
        if ctx.drift is None or ctx.diffusion_apply is None:
            raise ValueError("SRKMK requires ctx.drift and ctx.diffusion_apply.")
        y0_arr = jnp.asarray(y0)
        t0_c, t1_c, dt_c = _resolve_geometric_clock(t0, t1, ctx.precision)
        r_start = _resolve_start_side(right_at_start)
        dw = _sample_brownian(ctx, t0_c, t1_c, require_levy="brownian").W

        drift_raw = jnp.asarray(
            evaluate_vector_field(ctx.drift, t0_c, y0_arr, args, right=r_start)
        )
        drift_value = _scalar_for_leaf(dt_c, drift_raw) * drift_raw
        diffusion_value = jnp.asarray(ctx.diffusion_apply(t0_c, y0_arr, args, dw))
        drift_tangent = _physical_tangent(
            self.geometry,
            y0_arr,
            drift_value,
            "SRKMK drift",
        )
        diffusion_tangent = _physical_tangent(
            self.geometry,
            y0_arr,
            diffusion_value,
            "SRKMK diffusion",
        )
        drift_local = _local_velocity(self.geometry, y0_arr, y0_arr, drift_tangent)
        diffusion_local = _local_velocity(
            self.geometry, y0_arr, y0_arr, diffusion_tangent
        )
        predictor = jnp.asarray(self.geometry.retract(y0_arr, diffusion_local))
        corrected_value = jnp.asarray(ctx.diffusion_apply(t1_c, predictor, args, dw))
        corrected_tangent = _physical_tangent(
            self.geometry,
            predictor,
            corrected_value,
            "SRKMK corrected diffusion",
        )
        corrected_local = _local_velocity(
            self.geometry,
            y0_arr,
            predictor,
            corrected_tangent,
        )
        half = _scalar_for_leaf(jnp.asarray(0.5, dtype=t0_c.dtype), drift_local)
        local_increment = drift_local + half * (diffusion_local + corrected_local)
        y1 = jnp.asarray(self.geometry.retract(y0_arr, local_increment))
        return _geometric_outcome(self.geometry, y0_arr, y1, local_increment)

    def dense_info_spec(self, y0: PyTree[Any], /) -> Any:
        return _geometric_dense_spec(self.geometry, y0)


def solver_state_geometry(
    solver: AbstractGeometricSolver,
    /,
) -> AbstractStateGeometry:
    """Resolve the geometry through the explicit geometric-solver contract."""
    if not isinstance(solver, AbstractGeometricSolver):
        raise TypeError("solver does not implement the geometric-solver contract.")
    return solver.geometry


__all__ = [
    "AbstractGeometricSolver",
    "CommutatorFreeSolver",
    "CommutatorFreeTableau",
    "GeometricDensePayload",
    "GeometricEuler",
    "GeometricLocalInterpolation",
    "RKMK",
    "RKMKMethod",
    "SeparableHamiltonianVectorField",
    "SRKMK",
    "StormerVerlet",
    "commutator_free_midpoint_tableau",
    "solver_state_geometry",
]
