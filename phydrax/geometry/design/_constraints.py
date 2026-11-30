#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import assert_never, final, Literal, Protocol, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._mass import require_exact_mass
from ..._strict import StrictModule
from ..._validation import finite_real_scalar
from ...typing import checked, parse, PRNGKey
from .._capabilities import (
    GeometryCapability,
    SeamDiagnosticsProvider,
)
from .._contracts import CompiledGeometry, GeometryKernel
from ..brep._nurbs_quadrature import NURBSQuadraturePlan, NURBSQuadratureState
from ._schema import DesignState, ParameterId, ParameterSchema
from ._sketch_certificate import RootDOFEvidence
from ._solve import solve_design_residual


type SurfaceCurvatureKind = Literal["mean", "principal", "gaussian"]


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

    def signed_margin(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        """Return smooth inequality margin ``(field + clearance) / scale <= 0``."""
        del schema
        field = kernel.boundary_field(state, self.points)
        return (field + self.clearance) / self.scale

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        return self._weighted(jax.nn.relu(self.signed_margin(kernel, schema, state)))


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

    def signed_margin(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        """Return smooth inequality margin ``(clearance - field) / scale <= 0``."""
        del schema
        field = kernel.boundary_field(state, self.points)
        return (self.clearance - field) / self.scale

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        return self._weighted(jax.nn.relu(self.signed_margin(kernel, schema, state)))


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


_NURBS_ORIENTATION_ERROR = (
    "NURBS quadrature requires body-outward oriented patches (orientation == +1); "
    "untrim via untrim_brep_model."
)


def _finite_real_bound(value: float, name: str, /, *, strictly_positive: bool) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar <= 0.0 if strictly_positive else scalar < 0.0:
        qualifier = "positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return scalar


def _active_quadrature_indices(quadrature: NURBSQuadraturePlan, /) -> Array:
    active = np.flatnonzero(np.asarray(quadrature.active_mask, dtype=np.bool_))
    if active.size == 0:
        raise ValueError("quadrature plan must contain at least one active node.")
    return jnp.asarray(active, dtype=jnp.int32)


def _require_outward_nurbs_orientation(orientation: Array, /) -> None:
    if isinstance(orientation, jax_core.Tracer):
        return
    if np.any(np.asarray(orientation, dtype=np.float64) != 1.0):
        raise ValueError(_NURBS_ORIENTATION_ERROR)


class _HasControlPoints(Protocol):
    @property
    def control_points(self) -> Array: ...


def _guard_nurbs_patches_orientation[T: _HasControlPoints](
    patches: tuple[T, ...], orientation: Array, /
) -> tuple[T, ...]:
    if isinstance(orientation, jax_core.Tracer):
        bad = jnp.any(orientation != jnp.asarray(1.0, dtype=orientation.dtype))
        return tuple(
            eqx.tree_at(
                lambda p: p.control_points,
                patch,
                eqx.error_if(patch.control_points, bad, _NURBS_ORIENTATION_ERROR),
            )
            for patch in patches
        )
    _require_outward_nurbs_orientation(orientation)
    return patches


def _evaluate_nurbs_quadrature(
    kernel: GeometryKernel,
    state: DesignState,
    quadrature: NURBSQuadraturePlan,
    /,
    *,
    compute_curvatures: bool,
) -> NURBSQuadratureState:
    from ..brep._differentiable import _RealizedBSplineSurfacePatch
    from ..brep._model import BRepBoundaryMap
    from ..brep._patches import BSplineSurfacePatch

    atlas = kernel.boundary_atlas(state)
    if not isinstance(atlas.mapping, BRepBoundaryMap):
        raise TypeError(
            "NURBS surface design constraints require a geometry kernel whose "
            "boundary_atlas uses BRepBoundaryMap."
        )
    patches: list[BSplineSurfacePatch | _RealizedBSplineSurfacePatch] = []
    for patch in atlas.mapping.patches:
        if not isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
            raise TypeError(
                "NURBS surface design constraints require BSplineSurfacePatch or "
                f"realized NURBS surface patches; got {type(patch).__name__}."
            )
        patches.append(patch)
    guarded = _guard_nurbs_patches_orientation(tuple(patches), atlas.orientation)
    return quadrature.evaluate(guarded, compute_curvatures=compute_curvatures)


@final
class SurfaceVolumeLowerBound(AbstractDesignConstraint):
    """Smooth lower bound on divergence-theorem enclosed volume ``V(state) >= V_min``."""

    minimum_volume: Array
    quadrature: NURBSQuadraturePlan
    scale: Array

    @checked
    def __init__(
        self,
        minimum_volume: float,
        quadrature: NURBSQuadraturePlan,
        /,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        min_vol = _finite_real_bound(
            minimum_volume, "minimum_volume", strictly_positive=False
        )
        scale_val = _finite_real_bound(scale, "scale", strictly_positive=True)
        self.minimum_volume = jnp.asarray(min_vol, dtype=jnp.float64).reshape(())
        self.quadrature = quadrature
        self.scale = jnp.asarray(scale_val, dtype=jnp.float64).reshape(())

    def _signed_margin_from_quadrature(self, q_state: NURBSQuadratureState, /) -> Array:
        return ((self.minimum_volume - q_state.enclosed_volume) / self.scale).reshape(())

    def signed_margin(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        """Return smooth inequality margin ``(minimum_volume - V(state)) / scale <= 0``."""
        del schema
        q_state = _evaluate_nurbs_quadrature(
            kernel, state, self.quadrature, compute_curvatures=False
        )
        return self._signed_margin_from_quadrature(q_state)

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        return self._weighted(jax.nn.relu(self.signed_margin(kernel, schema, state)))


@final
class SurfaceRegularityLowerBound(AbstractDesignConstraint):
    """Smooth per-node lower bound on surface Jacobian ``J_q(state) >= J_min``."""

    minimum_jacobian: Array
    quadrature: NURBSQuadraturePlan
    active_indices: Array
    scale: Array

    @checked
    def __init__(
        self,
        minimum_jacobian: float,
        quadrature: NURBSQuadraturePlan,
        /,
        *,
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        min_jac = _finite_real_bound(
            minimum_jacobian, "minimum_jacobian", strictly_positive=False
        )
        scale_val = _finite_real_bound(scale, "scale", strictly_positive=True)
        self.minimum_jacobian = jnp.asarray(min_jac, dtype=jnp.float64).reshape(())
        self.quadrature = quadrature
        self.active_indices = _active_quadrature_indices(quadrature)
        self.scale = jnp.asarray(scale_val, dtype=jnp.float64).reshape(())

    def _signed_margin_from_quadrature(self, q_state: NURBSQuadratureState, /) -> Array:
        active_jac = q_state.jacobian[self.active_indices]
        return (self.minimum_jacobian - active_jac) / self.scale

    def signed_margin(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        """Return smooth per-node margin ``(minimum_jacobian - J_q(state)) / scale <= 0``."""
        del schema
        q_state = _evaluate_nurbs_quadrature(
            kernel, state, self.quadrature, compute_curvatures=False
        )
        return self._signed_margin_from_quadrature(q_state)

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        return self._weighted(jax.nn.relu(self.signed_margin(kernel, schema, state)))


@final
class SurfaceCurvatureUpperBound(AbstractDesignConstraint):
    """Smooth per-node upper bound on surface curvature ``|kappa_q(state)| <= kappa_max``."""

    maximum_curvature: Array
    quadrature: NURBSQuadraturePlan
    active_indices: Array
    scale: Array
    kind: SurfaceCurvatureKind = eqx.field(static=True)

    @checked
    def __init__(
        self,
        maximum_curvature: float,
        quadrature: NURBSQuadraturePlan,
        /,
        *,
        kind: SurfaceCurvatureKind = "principal",
        scale: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight)
        max_curv = _finite_real_bound(
            maximum_curvature, "maximum_curvature", strictly_positive=False
        )
        scale_val = _finite_real_bound(scale, "scale", strictly_positive=True)
        parsed_kind = parse(kind, SurfaceCurvatureKind, "kind")
        self.maximum_curvature = jnp.asarray(max_curv, dtype=jnp.float64).reshape(())
        self.quadrature = quadrature
        self.active_indices = _active_quadrature_indices(quadrature)
        self.scale = jnp.asarray(scale_val, dtype=jnp.float64).reshape(())
        self.kind = parsed_kind

    def _signed_margin_from_quadrature(self, q_state: NURBSQuadratureState, /) -> Array:
        if q_state.mean_curvature is None or q_state.gaussian_curvature is None:
            raise ValueError(
                "SurfaceCurvatureUpperBound requires quadrature evaluation with "
                "compute_curvatures=True."
            )
        match self.kind:
            case "mean":
                kappa_mag = jnp.abs(q_state.mean_curvature[self.active_indices])
            case "gaussian":
                kappa_mag = jnp.abs(q_state.gaussian_curvature[self.active_indices])
            case "principal":
                mean_k = q_state.mean_curvature[self.active_indices]
                gauss_k = q_state.gaussian_curvature[self.active_indices]
                disc = jnp.maximum(mean_k * mean_k - gauss_k, 0.0)
                # Double-where avoids reverse-mode sqrt'(0) = inf on planar/umbilic nodes.
                pos_disc = disc > 1.0e-24
                sqrt_disc = jnp.where(
                    pos_disc,
                    jnp.sqrt(jnp.where(pos_disc, disc, 1.0)),
                    0.0,
                )
                kappa_mag = jnp.abs(mean_k) + sqrt_disc
            case _:
                assert_never(self.kind)
        return (kappa_mag - self.maximum_curvature) / self.scale

    def signed_margin(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        """Return per-node margin ``(|kappa_q(state)| - maximum_curvature) / scale <= 0``."""
        del schema
        q_state = _evaluate_nurbs_quadrature(
            kernel, state, self.quadrature, compute_curvatures=True
        )
        return self._signed_margin_from_quadrature(q_state)

    def residual(
        self,
        kernel: GeometryKernel,
        schema: ParameterSchema,
        state: DesignState,
        /,
    ) -> Array:
        return self._weighted(jax.nn.relu(self.signed_margin(kernel, schema, state)))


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


def _validate_nurbs_surface_constraint(
    geometry: CompiledGeometry,
    constraint: SurfaceVolumeLowerBound
    | SurfaceRegularityLowerBound
    | SurfaceCurvatureUpperBound,
    /,
) -> None:
    from ..brep._differentiable import _RealizedBSplineSurfacePatch
    from ..brep._model import BRepBoundaryMap
    from ..brep._patches import BSplineSurfacePatch

    geometry.require(GeometryCapability.BOUNDARY_ATLAS)
    atlas = geometry.kernel.boundary_atlas(geometry.state)
    if not isinstance(atlas.mapping, BRepBoundaryMap):
        raise TypeError(
            "NURBS surface design constraints require a geometry kernel whose "
            "boundary_atlas uses BRepBoundaryMap."
        )
    patches = atlas.mapping.patches
    for patch in patches:
        if not isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
            raise TypeError(
                "NURBS surface design constraints require BSplineSurfacePatch or "
                f"realized NURBS surface patches; got {type(patch).__name__}."
            )
    if len(patches) != constraint.quadrature.num_patches:
        raise ValueError(
            "NURBS surface constraint quadrature patch count "
            f"({constraint.quadrature.num_patches}) must match geometry patch count "
            f"({len(patches)})."
        )
    _require_outward_nurbs_orientation(atlas.orientation)


def _validate_single_constraint(
    geometry: CompiledGeometry,
    constraint: AbstractDesignConstraint,
    /,
) -> None:
    schema = geometry.schema
    if isinstance(constraint, ParameterTarget):
        index = schema.index(constraint.parameter_id)
        if constraint.target.shape != schema.specs[index].shape:
            raise ValueError("ParameterTarget shape does not match its parameter.")
    elif isinstance(constraint, ParameterEquality):
        first = schema.specs[schema.index(constraint.first)]
        second = schema.specs[schema.index(constraint.second)]
        if first.shape != second.shape:
            raise ValueError("ParameterEquality requires matching shapes.")
    elif isinstance(constraint, MeasureTarget):
        geometry.require(GeometryCapability.INTERIOR_MEASURE)
        require_exact_mass(geometry.interior_mass, operation="Geometry measure target")
    elif isinstance(constraint, BoundaryMeasureTarget):
        geometry.require(GeometryCapability.BOUNDARY_MEASURE)
        require_exact_mass(
            geometry.boundary_mass, operation="Geometry boundary-measure target"
        )
    elif isinstance(constraint, (BoundaryPoints, InteriorClearance, ExteriorClearance)):
        geometry.require(GeometryCapability.SIGNED_DISTANCE)
        if constraint.points.shape[1] != geometry.ambient_dimension:
            raise ValueError("Constraint point dimension does not match geometry.")
    elif isinstance(constraint, BRepSeamCompatibility):
        geometry.require(GeometryCapability.SEAM_DIAGNOSTICS)
        if not isinstance(geometry.kernel, SeamDiagnosticsProvider):
            raise TypeError("BRepSeamCompatibility requires a seam-diagnostics geometry.")
    elif isinstance(
        constraint,
        (
            SurfaceVolumeLowerBound,
            SurfaceRegularityLowerBound,
            SurfaceCurvatureUpperBound,
        ),
    ):
        _validate_nurbs_surface_constraint(geometry, constraint)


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
        for constraint in constraints:
            _validate_single_constraint(geometry, constraint)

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
    "SurfaceCurvatureKind",
    "SurfaceCurvatureUpperBound",
    "SurfaceRegularityLowerBound",
    "SurfaceVolumeLowerBound",
]
