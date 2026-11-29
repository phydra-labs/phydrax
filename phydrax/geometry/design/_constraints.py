#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._mass import require_exact_mass
from ..._strict import StrictModule
from ...typing import checked, PRNGKey
from .._capabilities import (
    GeometryCapability,
    SeamDiagnosticsProvider,
)
from .._contracts import CompiledGeometry, GeometryKernel
from ._schema import DesignState, ParameterId, ParameterSchema
from ._sketch_certificate import RootDOFEvidence
from ._solve import solve_design_residual


if TYPE_CHECKING:
    from ...optim import DifferentialEvolutionSearch
    from ._search import DesignSearchResult


class AbstractDesignConstraint(StrictModule):
    """Residual constraint evaluated against a compiled geometry state."""

    weight: Array

    def __init__(self, weight: float = 1.0) -> None:
        if not np.isfinite(weight) or weight <= 0.0:
            raise ValueError("constraint weight must be finite and positive.")
        self.weight = jnp.asarray(weight, dtype=jnp.float64).reshape(())

    @abstractmethod
    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        raise NotImplementedError

    def _weighted(self, value: Array) -> Array:
        return jnp.sqrt(self.weight) * jnp.atleast_1d(value)


@final
class ParameterTarget(AbstractDesignConstraint):
    parameter_id: ParameterId = eqx.field(static=True)
    target: Array
    scale: Array

    @checked
    def __init__(
        self,
        parameter_id: ParameterId,
        target: Array,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.parameter_id = parameter_id
        self.target = jnp.asarray(target, dtype=jnp.float64)
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del kernel
        value = state.values[schema.index(self.parameter_id)]
        return self._weighted((value - self.target) / self.scale).reshape((-1,))


@final
class ParameterEquality(AbstractDesignConstraint):
    first: ParameterId = eqx.field(static=True)
    second: ParameterId = eqx.field(static=True)
    scale: Array

    def __init__(
        self,
        first: ParameterId,
        second: ParameterId,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        if not isinstance(first, ParameterId) or not isinstance(second, ParameterId):
            raise TypeError("first and second must be ParameterId objects.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.first = first
        self.second = second
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del kernel
        first = state.values[schema.index(self.first)]
        second = state.values[schema.index(self.second)]
        return self._weighted((first - second) / self.scale).reshape((-1,))


@final
class MeasureTarget(AbstractDesignConstraint):
    target: Array
    scale: Array

    def __init__(
        self,
        target: float,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        if not np.isfinite(target):
            raise ValueError("target must be finite.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.target = jnp.asarray(target, dtype=jnp.float64).reshape(())
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        mass = require_exact_mass(
            kernel.interior_mass(state),
            operation="Geometry measure target",
        )
        return self._weighted((mass - self.target) / self.scale)


@final
class BoundaryMeasureTarget(AbstractDesignConstraint):
    target: Array
    scale: Array

    def __init__(
        self,
        target: float,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        if not np.isfinite(target):
            raise ValueError("target must be finite.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.target = jnp.asarray(target, dtype=jnp.float64).reshape(())
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        mass = require_exact_mass(
            kernel.boundary_mass(state),
            operation="Geometry boundary-measure target",
        )
        return self._weighted((mass - self.target) / self.scale)


@final
class BoundaryPoints(AbstractDesignConstraint):
    points: Array
    scale: Array

    def __init__(
        self,
        points: Array,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        points_ = jnp.asarray(points, dtype=jnp.float64)
        if points_.ndim != 2:
            raise ValueError("points must have shape (num_points, ambient_dimension).")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.points = points_
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        return self._weighted(kernel.boundary_field(state, self.points) / self.scale)


@final
class InteriorClearance(AbstractDesignConstraint):
    points: Array
    clearance: Array
    scale: Array

    def __init__(
        self,
        points: Array,
        clearance: float = 0.0,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        points_ = jnp.asarray(points, dtype=jnp.float64)
        if points_.ndim != 2:
            raise ValueError("points must have shape (num_points, ambient_dimension).")
        if not np.isfinite(clearance) or clearance < 0.0:
            raise ValueError("clearance must be finite and non-negative.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.points = points_
        self.clearance = jnp.asarray(clearance, dtype=jnp.float64).reshape(())
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        field = kernel.boundary_field(state, self.points)
        return self._weighted(jax.nn.relu(field + self.clearance) / self.scale)


@final
class ExteriorClearance(AbstractDesignConstraint):
    points: Array
    clearance: Array
    scale: Array

    def __init__(
        self,
        points: Array,
        clearance: float = 0.0,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        points_ = jnp.asarray(points, dtype=jnp.float64)
        if points_.ndim != 2:
            raise ValueError("points must have shape (num_points, ambient_dimension).")
        if not np.isfinite(clearance) or clearance < 0.0:
            raise ValueError("clearance must be finite and non-negative.")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive.")
        self.points = points_
        self.clearance = jnp.asarray(clearance, dtype=jnp.float64).reshape(())
        self.scale = jnp.asarray(scale, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        field = kernel.boundary_field(state, self.points)
        return self._weighted(jax.nn.relu(self.clearance - field) / self.scale)


@final
class BRepSeamCompatibility(AbstractDesignConstraint):
    tolerance: Array

    def __init__(self, tolerance: float = 1e-8, *, weight: float = 1.0) -> None:
        super().__init__(weight)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive.")
        self.tolerance = jnp.asarray(tolerance, dtype=jnp.float64).reshape(())

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        del schema
        if not isinstance(kernel, SeamDiagnosticsProvider):
            raise TypeError(
                "BRepSeamCompatibility requires a seam-diagnostics geometry kernel."
            )
        return self._weighted(kernel.seam_residual(state) / self.tolerance)


@final
class ConstraintSolveResult(StrictModule):
    state: DesignState
    residual: Array
    residual_norm: Array
    converged: Array
    iterations: Array
    root_evidence: RootDOFEvidence
    status: Array

    def __init__(
        self,
        *,
        state: DesignState,
        residual: ArrayLike,
        residual_norm: ArrayLike,
        converged: ArrayLike,
        iterations: ArrayLike,
        root_evidence: RootDOFEvidence,
        status: ArrayLike,
    ) -> None:
        if not isinstance(root_evidence, RootDOFEvidence):
            raise TypeError("root_evidence must be RootDOFEvidence.")
        self.state = state
        self.residual = jnp.asarray(residual, dtype=jnp.float64)
        self.residual_norm = jnp.asarray(residual_norm, dtype=jnp.float64).reshape(())
        self.converged = jnp.asarray(converged, dtype=jnp.bool_).reshape(())
        self.iterations = jnp.asarray(iterations, dtype=jnp.int32).reshape(())
        self.root_evidence = root_evidence
        self.status = jnp.asarray(status, dtype=jnp.int32).reshape(())


@final
class DesignConstraintSystem(StrictModule):
    """Bound JAX residual system over trainable compiled-geometry parameters."""

    geometry: CompiledGeometry
    constraints: tuple[AbstractDesignConstraint, ...]
    trainable_indices: tuple[int, ...] = eqx.field(static=True)
    slices: tuple[tuple[int, int, tuple[int, ...]], ...] = eqx.field(static=True)
    lower_bounds: Array
    upper_bounds: Array

    @checked
    def __init__(
        self,
        geometry: CompiledGeometry,
        constraints: Sequence[AbstractDesignConstraint],
    ) -> None:
        constraints_ = tuple(constraints)
        if not constraints_:
            raise ValueError("At least one design constraint is required.")
        if any(not isinstance(item, AbstractDesignConstraint) for item in constraints_):
            raise TypeError("constraints must contain design constraint objects.")
        self._validate_constraints(geometry, constraints_)
        indices = tuple(
            index for index, spec in enumerate(geometry.schema.specs) if spec.trainable
        )
        if not indices:
            raise ValueError("The compiled geometry has no trainable parameters.")
        slices: list[tuple[int, int, tuple[int, ...]]] = []
        lower: list[np.ndarray] = []
        upper: list[np.ndarray] = []
        offset = 0
        for index in indices:
            spec = geometry.schema.specs[index]
            size = math.prod(spec.shape)
            slices.append((offset, offset + size, spec.shape))
            low = -np.inf if spec.bounds[0] is None else spec.bounds[0]
            high = np.inf if spec.bounds[1] is None else spec.bounds[1]
            lower.append(np.full((size,), low, dtype=np.float64))
            upper.append(np.full((size,), high, dtype=np.float64))
            offset += size
        self.geometry = geometry
        self.constraints = constraints_
        self.trainable_indices = indices
        self.slices = tuple(slices)
        self.lower_bounds = jnp.asarray(np.concatenate(lower), dtype=jnp.float64)
        self.upper_bounds = jnp.asarray(np.concatenate(upper), dtype=jnp.float64)

    @staticmethod
    def _validate_constraints(
        geometry: CompiledGeometry,
        constraints: tuple[AbstractDesignConstraint, ...],
    ) -> None:
        schema = geometry.schema
        for constraint in constraints:
            if isinstance(constraint, ParameterTarget):
                index = schema.index(constraint.parameter_id)
                if constraint.target.shape != schema.specs[index].shape:
                    raise ValueError(
                        "ParameterTarget shape does not match its parameter."
                    )
            elif isinstance(constraint, ParameterEquality):
                first = schema.specs[schema.index(constraint.first)]
                second = schema.specs[schema.index(constraint.second)]
                if first.shape != second.shape:
                    raise ValueError("ParameterEquality requires matching shapes.")
            elif isinstance(constraint, MeasureTarget):
                geometry.require(GeometryCapability.INTERIOR_MEASURE)
                require_exact_mass(
                    geometry.interior_mass,
                    operation="Geometry measure target",
                )
            elif isinstance(constraint, BoundaryMeasureTarget):
                geometry.require(GeometryCapability.BOUNDARY_MEASURE)
                require_exact_mass(
                    geometry.boundary_mass,
                    operation="Geometry boundary-measure target",
                )
            elif isinstance(
                constraint,
                (BoundaryPoints, InteriorClearance, ExteriorClearance),
            ):
                geometry.require(GeometryCapability.SIGNED_DISTANCE)
                if constraint.points.shape[1] != geometry.ambient_dimension:
                    raise ValueError(
                        "Constraint point dimension does not match geometry."
                    )
            elif isinstance(constraint, BRepSeamCompatibility):
                geometry.require(GeometryCapability.SEAM_DIAGNOSTICS)
                if not isinstance(geometry.kernel, SeamDiagnosticsProvider):
                    raise TypeError(
                        "BRepSeamCompatibility requires a seam-diagnostics geometry."
                    )

    def pack(self, state: DesignState, /) -> Array:
        if state.schema != self.geometry.schema:
            raise ValueError("state schema does not match the constraint system.")
        return jnp.concatenate(
            tuple(state.values[index].reshape((-1,)) for index in self.trainable_indices)
        )

    def unpack(
        self,
        vector: Array,
        /,
        *,
        base_state: DesignState | None = None,
    ) -> DesignState:
        vector_ = jnp.asarray(vector, dtype=jnp.float64).reshape((-1,))
        if vector_.shape != self.lower_bounds.shape:
            raise ValueError(
                "vector has the wrong number of trainable degrees of freedom."
            )
        state = self.geometry.state if base_state is None else base_state
        if not isinstance(state, DesignState):
            raise TypeError("base_state must be a DesignState or None.")
        if state.schema != self.geometry.schema:
            raise ValueError("base_state schema does not match the constraint system.")
        values = list(state.values)
        for index, (start, stop, shape) in zip(
            self.trainable_indices, self.slices, strict=True
        ):
            values[index] = vector_[start:stop].reshape(shape)
        return DesignState(self.geometry.schema, tuple(values))

    def residual(self, state: DesignState, /) -> Array:
        values = tuple(
            constraint.residual(
                self.geometry.kernel,
                self.geometry.schema,
                state,
            ).reshape((-1,))
            for constraint in self.constraints
        )
        return jnp.concatenate(values)

    def _problem_id(self) -> str:
        return canonical_fingerprint(
            {
                "kind": "compiled-design-constraint-system",
                "parameter_ids": [
                    str(value) for value in self.geometry.schema.parameter_ids
                ],
                "kernel_type": type(self.geometry.kernel).__qualname__,
                "constraints": [type(value).__qualname__ for value in self.constraints],
            }
        )

    def search(
        self,
        search: DifferentialEvolutionSearch,
        /,
        *,
        key: PRNGKey,
        bounds: Mapping[ParameterId, tuple[ArrayLike, ArrayLike]] | None = None,
        initial_state: DesignState | None = None,
        root_tolerance: float = 1e-9,
    ) -> DesignSearchResult:
        """Search globally over a finite box of trainable geometry parameters."""
        from ._search import search_design_constraints

        return search_design_constraints(
            self,
            search,
            key=key,
            bounds=bounds,
            initial_state=initial_state,
            root_tolerance=root_tolerance,
        )

    def solve(
        self,
        *,
        initial_state: DesignState | None = None,
        max_iterations: int = 32,
        tolerance: float = 1e-9,
        damping: float = 1e-8,
    ) -> ConstraintSolveResult:
        state = self.geometry.state if initial_state is None else initial_state
        if not isinstance(state, DesignState):
            raise TypeError("initial_state must be a DesignState or None.")
        initial = self.pack(state)

        def residual_vector(vector: Array) -> Array:
            return self.residual(self.unpack(vector, base_state=state))

        problem_id = self._problem_id()
        solve_result = solve_design_residual(
            residual_vector,
            initial,
            max_iterations=max_iterations,
            tolerance=tolerance,
            damping=damping,
            problem_id=problem_id,
            bounds=(self.lower_bounds, self.upper_bounds),
        )
        state = self.unpack(solve_result.coordinates, base_state=state)
        jacobian = jax.jacfwd(residual_vector)(solve_result.coordinates)
        root_evidence = RootDOFEvidence(
            problem_id,
            solve_result.coordinates,
            solve_result.residual,
            jacobian,
            residual_tolerance=tolerance,
        )
        return ConstraintSolveResult(
            state=state,
            residual=solve_result.residual,
            residual_norm=solve_result.residual_norm,
            converged=solve_result.converged,
            iterations=solve_result.iterations,
            status=solve_result.status,
            root_evidence=root_evidence,
        )


__all__ = [
    "AbstractDesignConstraint",
    "BRepSeamCompatibility",
    "BoundaryMeasureTarget",
    "BoundaryPoints",
    "ConstraintSolveResult",
    "DesignConstraintSystem",
    "ExteriorClearance",
    "InteriorClearance",
    "MeasureTarget",
    "ParameterEquality",
    "ParameterTarget",
]
