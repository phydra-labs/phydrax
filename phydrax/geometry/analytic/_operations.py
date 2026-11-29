#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from typing import Any, final, Literal, NoReturn, TypeAlias
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp

import phydrax.ein as ein
import phydrax.linalg as la
from phydrax._strict import StrictModule

from ..._mass import EstimatedMass, Mass, scale_mass
from ..._numerics._quadrature_rules import gauss_legendre_data
from ..._polynomial._cubature import CubatureReference
from ...typing import checked, parse, PRNGKey
from .._atlas import AbstractBoundaryMap, BoundaryAtlas
from .._capabilities import (
    ClosestPointProvider,
    ContactCurvatureProvider,
    GeometryCapability,
    SeamDiagnosticsProvider,
    SupportMapProvider,
)
from .._certificate import (
    DistanceSemantics,
    FieldCertificate,
    FieldRegularity,
    SignReliability,
    ZeroSetAccuracy,
)
from .._contracts import (
    ClosestPointResult,
    ContactCurvatureResult,
    GeometryKernel,
    GeometryKind,
    GeometrySource,
)
from .._cubature import (
    AbstractCubatureMap,
    CubatureAtlas,
    CubatureComponent,
    CubatureMapEvaluation,
)
from .._sampling import (
    bounded_rejection_sample,
    RejectionSamplingPlan,
    SamplingResult,
)
from .._validity import (
    combine_validity,
    GeometryValidityEvidence,
    representation_validity,
)
from ..design._schema import (
    _ParameterCollector,
    DesignState,
    ParameterBinding,
    ParameterId,
)


@final
class RigidFrame(StrictModule):
    """Validated right-handed rigid frame represented by rotation and translation."""

    rotation: Array
    translation: Array

    def __init__(self, rotation: Any, translation: Any) -> None:
        rotation_host = np.asarray(rotation, dtype=np.float64)
        translation_host = np.asarray(translation, dtype=np.float64)
        if rotation_host.ndim != 2 or rotation_host.shape[0] != rotation_host.shape[1]:
            raise ValueError("rotation must be a square matrix.")
        dimension = rotation_host.shape[0]
        if translation_host.shape != (dimension,):
            raise ValueError(f"translation must have shape ({dimension},).")
        if not np.all(np.isfinite(rotation_host)) or not np.all(
            np.isfinite(translation_host)
        ):
            raise ValueError("RigidFrame values must be finite.")
        identity = np.eye(dimension)
        if not np.allclose(
            rotation_host.T @ rotation_host, identity, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("rotation must be orthogonal.")
        if not np.isclose(np.linalg.det(rotation_host), 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("rotation must be right-handed with determinant one.")
        self.rotation = jnp.asarray(rotation_host, dtype=jnp.float64)
        self.translation = jnp.asarray(translation_host, dtype=jnp.float64)

    @property
    def dimension(self) -> int:
        return self.translation.shape[0]

    @classmethod
    def identity(cls, dimension: int) -> RigidFrame:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        return cls(np.eye(dimension), np.zeros((dimension,)))

    @classmethod
    def from_axis_angle(
        cls,
        axis: Any,
        angle: float,
        *,
        translation: Any = (0.0, 0.0, 0.0),
    ) -> RigidFrame:
        axis_host = np.asarray(axis, dtype=np.float64)
        if axis_host.shape != (3,) or not np.all(np.isfinite(axis_host)):
            raise ValueError("axis must be a finite three-vector.")
        norm = np.linalg.norm(axis_host)
        if norm <= 0.0:
            raise ValueError("axis must have non-zero length.")
        angle_ = float(angle)
        if not math.isfinite(angle_):
            raise ValueError("angle must be finite.")
        x, y, z = axis_host / norm
        skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        rotation = (
            np.eye(3) + math.sin(angle_) * skew + (1.0 - math.cos(angle_)) * (skew @ skew)
        )
        return cls(rotation, translation)

    def apply(self, points: Array, /) -> Array:
        return jnp.asarray(points) @ self.rotation.T + self.translation

    def inverse_apply(self, points: Array, /) -> Array:
        return (jnp.asarray(points) - self.translation) @ self.rotation

    def inverse(self) -> RigidFrame:
        inverse_rotation = self.rotation.T
        return RigidFrame(inverse_rotation, -inverse_rotation @ self.translation)


@final
class _AffineBoundaryMap(AbstractBoundaryMap):
    base: AbstractBoundaryMap
    linear: Array
    offset: Array

    def __init__(self, base: AbstractBoundaryMap, linear: Array, offset: Array) -> None:
        self.base = base
        self.linear = jnp.asarray(linear, dtype=jnp.float64)
        self.offset = jnp.asarray(offset, dtype=jnp.float64)

    @property
    def num_charts(self) -> int:
        return self.base.num_charts

    @property
    def reference_dimension(self) -> int:
        return self.base.reference_dimension

    @property
    def ambient_dimension(self) -> int:
        return self.base.ambient_dimension

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.map(chart_indices, reference) @ self.linear.T + self.offset

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        indices = jnp.asarray(chart_indices, dtype=jnp.int32)
        reference_ = jnp.asarray(reference, dtype=jnp.float64)
        leading = reference_.shape[:-1]
        flat_indices = indices.reshape((-1,))
        flat_reference = reference_.reshape((-1, self.reference_dimension))

        def differential(index: Array, coordinate: Array) -> Array:
            return jax.jacfwd(lambda value: self.base.map(index, value))(coordinate)

        base_differential = jax.vmap(differential)(flat_indices, flat_reference)
        transformed = ein.contract("ij,njk->nik", self.linear, base_differential)
        gram = jnp.swapaxes(transformed, -1, -2) @ transformed
        if 1 <= self.reference_dimension <= 4:
            gram_det = la.determinant_small_linear(
                la.SmallLinearSolvePlan(self.reference_dimension), gram
            )
        else:
            gram_det = jnp.linalg.det(gram)
        measure = jnp.sqrt(jnp.maximum(gram_det, 0.0))
        return measure.reshape(leading)


@final
class _AffineCubatureMap(AbstractCubatureMap):
    base: AbstractCubatureMap
    linear: Array
    offset: Array

    def __init__(
        self,
        base: AbstractCubatureMap,
        linear: Array,
        offset: Array,
    ) -> None:
        self.base = base
        self.linear = jnp.asarray(linear, dtype=jnp.float64)
        self.offset = jnp.asarray(offset, dtype=jnp.float64)

    @property
    def num_charts(self) -> int:
        return self.base.num_charts

    @property
    def reference_domain(self) -> CubatureReference:
        return self.base.reference_domain

    @property
    def ambient_dimension(self) -> int:
        return self.base.ambient_dimension

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.map(chart_indices, reference) @ self.linear.T + self.offset

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.evaluate(chart_indices, reference).measure_scale

    def reference_mask(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.reference_mask(chart_indices, reference)

    def evaluate(
        self,
        chart_indices: Array,
        reference: Array,
        /,
    ) -> CubatureMapEvaluation:
        indices = jnp.asarray(chart_indices, dtype=jnp.int32)
        reference_ = jnp.asarray(reference, dtype=jnp.float64)
        leading = reference_.shape[:-1]
        flat_indices = indices.reshape((-1,))
        flat_reference = reference_.reshape((-1, self.reference_dimension))
        base_evaluation = self.base.evaluate(indices, reference_)

        base_normal = base_evaluation.normal
        if base_normal is None and self.reference_domain in ("circle", "sphere"):
            normal_norm = jnp.linalg.norm(reference_, axis=-1, keepdims=True)
            base_normal = reference_ / normal_norm

        normal = None
        linear_determinant: Array | None = None
        if base_normal is not None:
            flat_normal = base_normal.reshape((-1, self.ambient_dimension))
            if 1 <= self.ambient_dimension <= 4:
                solve = la.solve_small_linear(
                    la.SmallLinearSolvePlan(self.ambient_dimension),
                    self.linear.T,
                    flat_normal.T,
                )
                nanson = solve.value.T
                linear_determinant = solve.determinant
            else:
                nanson = jax.vmap(lambda value: jnp.linalg.solve(self.linear.T, value))(
                    flat_normal
                )
                linear_determinant = jnp.linalg.det(self.linear)
            nanson_norm = jnp.linalg.norm(nanson, axis=-1)
            determinant = jnp.abs(linear_determinant)
            measure_scale = (
                base_evaluation.measure_scale * determinant * nanson_norm.reshape(leading)
            )
            normal = (nanson / nanson_norm[:, None]).reshape(base_normal.shape)
        else:
            base_differential = jax.vmap(
                lambda index, coordinate: jax.jacfwd(
                    lambda value: self.base.map(index, value)
                )(coordinate)
            )(flat_indices, flat_reference)
            transformed = ein.contract("ij,njk->nik", self.linear, base_differential)
            gram = ein.contract("nji,njk->nik", jnp.conj(transformed), transformed)
            sign, logdet = jnp.linalg.slogdet(gram)
            measure_scale = jnp.where(
                sign > 0,
                jnp.exp(0.5 * jnp.real(logdet)),
                jnp.asarray(jnp.nan, dtype=jnp.real(logdet).dtype),
            ).reshape(leading)
        points = base_evaluation.points @ self.linear.T + self.offset
        orientation = base_evaluation.orientation
        if self.ambient_dimension == self.reference_dimension:
            if linear_determinant is None:
                if 1 <= self.ambient_dimension <= 4:
                    linear_determinant = la.determinant_small_linear(
                        la.SmallLinearSolvePlan(self.ambient_dimension), self.linear
                    )
                else:
                    linear_determinant = jnp.linalg.det(self.linear)
            orientation = orientation * jnp.sign(jnp.real(linear_determinant))
        finite_points = jnp.all(jnp.isfinite(points), axis=-1)
        admissible = (
            base_evaluation.admissible
            & finite_points
            & jnp.isfinite(measure_scale)
            & (measure_scale > 0)
            & (orientation != 0)
        )
        return CubatureMapEvaluation(
            points,
            measure_scale,
            admissible,
            orientation,
            normal,
        )


@final
class RigidTransform(GeometrySource):
    """Rigid transform expression with trainable frame values."""

    child: GeometrySource
    frame: RigidFrame
    feature_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, child: GeometrySource, frame: RigidFrame, *, feature_id: str | None = None
    ) -> None:
        self.child = child
        self.frame = frame
        self.feature_id = feature_id or f"rigid-transform-{uuid4().hex}"
        if not self.feature_id:
            raise ValueError("feature_id must be non-empty.")

    def _compile(self, context: _ParameterCollector, /) -> GeometryKernel:
        child = self.child._compile(context)
        if child.ambient_dimension != self.frame.dimension:
            raise ValueError("Rigid frame dimension must match child ambient dimension.")
        rotation = context.bind(
            ParameterId(self.feature_id, "rotation"),
            self.frame.rotation,
            role="rotation_matrix",
        )
        translation = context.bind(
            ParameterId(self.feature_id, "translation"),
            self.frame.translation,
            role="position_offset",
        )
        return _RigidTransformKernel(
            child,
            rotation,
            translation,
            source_id=self.feature_id,
        )


@final
class _RigidTransformKernel(GeometryKernel):
    child: GeometryKernel
    rotation: ParameterBinding = eqx.field(static=True)
    translation: ParameterBinding = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        child: GeometryKernel,
        rotation: ParameterBinding,
        translation: ParameterBinding,
        *,
        source_id: str,
    ) -> None:
        self.child = child
        self.rotation = rotation
        self.translation = translation
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return self.child.ambient_dimension

    @property
    def intrinsic_dimension(self) -> int:
        return self.child.intrinsic_dimension

    @property
    def kind(self) -> GeometryKind:
        return self.child.kind

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return self.child.capabilities

    @property
    def field_certificate(self) -> FieldCertificate:
        certificate = self.child.field_certificate
        return replace(
            certificate,
            provenance=(*certificate.provenance, "rigid_transform"),
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        rotation, _ = self._parameters(state)
        identity = jnp.eye(rotation.shape[0], dtype=rotation.dtype)
        tolerance = 10.0 * jnp.sqrt(jnp.finfo(rotation.dtype).eps)
        orthogonality_error = jnp.max(jnp.abs(rotation.T @ rotation - identity))
        determinant_error = jnp.abs(jnp.linalg.det(rotation) - 1.0)
        local = GeometryValidityEvidence(
            finite=(
                jnp.all(jnp.isfinite(rotation))
                & jnp.isfinite(orthogonality_error)
                & jnp.isfinite(determinant_error)
            ),
            conditions_satisfied=(
                (orthogonality_error <= tolerance) & (determinant_error <= tolerance)
            ),
            resolved=True,
            margins=jnp.stack(
                (
                    tolerance - orthogonality_error,
                    tolerance - determinant_error,
                )
            ),
            margin_names=("rotation_orthogonality", "rotation_determinant"),
            contract_id="rigid_transform_frame",
        )
        return combine_validity(
            (representation_validity(self.child, state), local),
            contract_id="rigid_transform",
        )

    def _parameters(self, state: DesignState) -> tuple[Array, Array]:
        return self.rotation.read(state), self.translation.read(state)

    def _local(self, state: DesignState, points: Array) -> Array:
        rotation, translation = self._parameters(state)
        return (jnp.asarray(points) - translation) @ rotation

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        return self.child.boundary_field(state, self._local(state, points))

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.child.contains(state, self._local(state, points))

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        rotation, _ = self._parameters(state)
        return self.child.boundary_normal(state, self._local(state, points)) @ rotation.T

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        if not isinstance(self.child, ClosestPointProvider):
            raise TypeError("Transformed child lacks a closest-point provider.")
        rotation, translation = self._parameters(state)
        result = self.child.closest_point(state, self._local(state, points))
        if not isinstance(result, ClosestPointResult):
            raise TypeError("Child closest-point query returned an invalid result.")
        physical_id = (
            self.source_id if result.exact_to_physical else result.physical_geometry_id
        )
        return ClosestPointResult(
            closest_point=result.closest_point @ rotation.T + translation,
            normal_coordinate=result.normal_coordinate,
            oriented_normal=result.oriented_normal @ rotation.T,
            source_entity_id=result.source_entity_id,
            unique=result.unique,
            regular=result.regular,
            margin=result.margin,
            normal_coordinate_valid=result.normal_coordinate_valid,
            represented_geometry_id=self.source_id,
            physical_geometry_id=physical_id,
            exact_to_physical=result.exact_to_physical,
        )

    def contact_curvature(
        self, state: DesignState, points: Array, /
    ) -> ContactCurvatureResult:
        if not isinstance(self.child, ContactCurvatureProvider):
            raise TypeError("Transformed child lacks contact-curvature provider.")
        result = self.child.contact_curvature(state, self._local(state, points))
        if not isinstance(result, ContactCurvatureResult):
            raise TypeError("Child curvature query returned an invalid result.")
        return result

    def support_map(self, state: DesignState, directions: Array, /) -> Array:
        if not isinstance(self.child, SupportMapProvider):
            raise TypeError("Transformed child lacks a support-map provider.")
        rotation, translation = self._parameters(state)
        directions_ = jnp.asarray(directions)
        support = self.child.support_map(state, directions_ @ rotation)
        return support @ rotation.T + translation

    def seam_residual(self, state: DesignState, /) -> Array:
        if not isinstance(self.child, SeamDiagnosticsProvider):
            raise TypeError("Transformed child lacks a seam-diagnostics provider.")
        return self.child.seam_residual(state)

    def bounds(self, state: DesignState, /) -> Array:
        rotation, translation = self._parameters(state)
        bounds = self.child.bounds(state)
        center = 0.5 * (bounds[0] + bounds[1])
        half_extent = 0.5 * (bounds[1] - bounds[0])
        transformed_center = rotation @ center + translation
        transformed_extent = jnp.abs(rotation) @ half_extent
        return jnp.stack(
            (
                transformed_center - transformed_extent,
                transformed_center + transformed_extent,
            )
        )

    def measure(self, state: DesignState, /) -> Array:
        return self.child.measure(state)

    def boundary_measure(self, state: DesignState, /) -> Array:
        return self.child.boundary_measure(state)

    def interior_mass(self, state: DesignState, /) -> Mass:
        return self.child.interior_mass(state)

    def boundary_mass(self, state: DesignState, /) -> Mass:
        return self.child.boundary_mass(state)

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        rotation, translation = self._parameters(state)
        result = self.child.sample_interior(state, num_points, key=key, plan=plan)
        return SamplingResult(
            result.points @ rotation.T + translation,
            result.valid,
            result.report,
            weights=result.weights,
            strata=result.strata,
        )

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> SamplingResult:
        rotation, translation = self._parameters(state)
        result = self.child.sample_boundary(state, num_points, key=key)
        return SamplingResult(
            result.points @ rotation.T + translation,
            result.valid,
            result.report,
            weights=result.weights,
            strata=result.strata,
        )

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        rotation, translation = self._parameters(state)
        atlas = self.child.boundary_atlas(state)
        return BoundaryAtlas(
            _AffineBoundaryMap(atlas.mapping, rotation, translation),
            source_entity_ids=atlas.source_entity_ids,
            source_id=atlas.source_id,
            physical_tags=atlas.physical_tags,
            orientation=atlas.orientation,
            seam_owner=atlas.seam_owner,
            trim_domains=atlas.trim_domains,
        )

    def cubature_atlas(
        self, state: DesignState, component: CubatureComponent, /
    ) -> CubatureAtlas:
        rotation, translation = self._parameters(state)
        atlas = self.child.cubature_atlas(state, component)
        return CubatureAtlas(
            _AffineCubatureMap(
                atlas.mapping,
                rotation,
                translation,
            ),
            source_entity_ids=atlas.source_entity_ids,
            source_id=atlas.source_id,
            physical_tags=atlas.physical_tags,
        )


@final
class Scaling(GeometrySource):
    """Positive affine scaling about a fixed or trainable center."""

    child: GeometrySource
    scale: Array
    center: Array
    uniform: bool = eqx.field(static=True)
    feature_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        child: GeometrySource,
        scale: Any,
        *,
        center: Any | None = None,
        feature_id: str | None = None,
    ) -> None:
        scale_host = np.asarray(scale, dtype=np.float64)
        if scale_host.ndim == 0:
            if not np.isfinite(scale_host) or float(scale_host) <= 0.0:
                raise ValueError("scale must be finite and positive.")
            scale_host = np.asarray([float(scale_host)])
            uniform = True
            scalar_scale = True
        elif scale_host.ndim == 1 and scale_host.size > 0:
            if not np.all(np.isfinite(scale_host)) or np.any(scale_host <= 0.0):
                raise ValueError("scale entries must be finite and positive.")
            uniform = bool(np.all(scale_host == scale_host[0]))
            scalar_scale = False
        else:
            raise ValueError("scale must be a positive scalar or vector.")
        if center is None:
            center_host = np.zeros(
                (1 if scalar_scale else scale_host.size,), dtype=np.float64
            )
        else:
            center_host = np.asarray(center, dtype=np.float64)
        if (
            center_host.ndim != 1
            or center_host.size == 0
            or not np.all(np.isfinite(center_host))
        ):
            raise ValueError("center must be a finite vector.")
        self.child = child
        self.scale = jnp.asarray(scale_host, dtype=jnp.float64)
        self.center = jnp.asarray(center_host, dtype=jnp.float64)
        self.uniform = uniform
        self.feature_id = feature_id or f"scaling-{uuid4().hex}"

    def _compile(self, context: _ParameterCollector) -> GeometryKernel:
        child = self.child._compile(context)
        scale = self.scale
        center = self.center
        if scale.shape == (1,):
            scale = jnp.repeat(scale, child.ambient_dimension)
            center = (
                jnp.zeros((child.ambient_dimension,), dtype=scale.dtype)
                if center.shape == (1,)
                else center
            )
        if scale.shape != (child.ambient_dimension,) or center.shape != (
            child.ambient_dimension,
        ):
            raise ValueError(
                "scale and center dimensions must match child ambient dimension."
            )
        scale_binding = context.bind(
            ParameterId(self.feature_id, "scale"), scale, role="scale", bounds=(0.0, None)
        )
        center_binding = context.bind(
            ParameterId(self.feature_id, "center"), center, role="position"
        )
        return _ScalingKernel(
            child,
            scale_binding,
            center_binding,
            uniform=self.uniform,
            source_id=self.feature_id,
        )


@final
class _ScalingKernel(GeometryKernel):
    child: GeometryKernel
    scale: ParameterBinding = eqx.field(static=True)
    center: ParameterBinding = eqx.field(static=True)
    uniform: bool = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        child: GeometryKernel,
        scale: ParameterBinding,
        center: ParameterBinding,
        *,
        uniform: bool,
        source_id: str,
    ) -> None:
        self.child = child
        self.scale = scale
        self.center = center
        self.uniform = uniform
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return self.child.ambient_dimension

    @property
    def intrinsic_dimension(self) -> int:
        return self.child.intrinsic_dimension

    @property
    def kind(self) -> GeometryKind:
        return self.child.kind

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        if self.uniform:
            return self.child.capabilities
        unsupported = {
            GeometryCapability.CLOSEST_POINT,
            GeometryCapability.CONTACT_CURVATURE,
            GeometryCapability.SEAM_DIAGNOSTICS,
            GeometryCapability.SIGNED_DISTANCE,
        }
        return frozenset(
            capability
            for capability in self.child.capabilities
            if capability not in unsupported
        )

    @property
    def field_certificate(self) -> FieldCertificate:
        certificate = self.child.field_certificate
        return FieldCertificate(
            certificate.zero_set_accuracy,
            certificate.sign_reliability,
            certificate.distance_semantics
            if self.uniform
            else DistanceSemantics.LEVEL_SET,
            certificate.regularity,
            certificate.safe_step_factor if self.uniform else None,
            certificate.validity_region,
            certificate.parameter_differentiable,
            (
                *certificate.provenance,
                "uniform_scale" if self.uniform else "nonuniform_scale",
            ),
            # The scaled field min(s) phi(c + (x - c) / s) keeps the child's
            # Lipschitz bound; only an exact zero evaluation error survives the
            # state-dependent factor min(s).
            lipschitz_upper_bound=certificate.lipschitz_upper_bound,
            evaluation_error=0.0 if certificate.evaluation_error == 0.0 else None,
            topology_identity=certificate.topology_identity,
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        scale = self.scale.read(state)
        spread = jnp.max(jnp.abs(scale - scale[0]))
        classification_valid = spread == 0.0 if self.uniform else jnp.asarray(True)
        minimum_scale = jnp.min(scale)
        local = GeometryValidityEvidence(
            finite=jnp.all(jnp.isfinite(scale)),
            conditions_satisfied=(minimum_scale > 0.0) & classification_valid,
            resolved=True,
            margins=(
                jnp.stack((minimum_scale, -spread))
                if self.uniform
                else minimum_scale[None]
            ),
            margin_names=(
                ("minimum_scale_positive", "uniform_scale_classification")
                if self.uniform
                else ("minimum_scale_positive",)
            ),
            contract_id="scaling_topology_classification",
        )
        return combine_validity(
            (representation_validity(self.child, state), local),
            contract_id="scaling",
        )

    def _parameters(self, state: DesignState) -> tuple[Array, Array]:
        scale = self.scale.read(state)
        center = self.center.read(state)
        invalid = (
            jnp.any(~jnp.isfinite(scale))
            | jnp.any(scale <= 0.0)
            | (jnp.any(scale != scale[0]) if self.uniform else jnp.asarray(False))
        )
        scale = eqx.error_if(
            scale,
            invalid,
            "Scaling state crossed its compiled uniformity or positivity contract.",
        )
        return scale, center

    def _local(self, state: DesignState, points: Array) -> Array:
        scale, center = self._parameters(state)
        return center + (jnp.asarray(points) - center) / scale

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        scale, _ = self._parameters(state)
        return self.child.boundary_field(state, self._local(state, points)) * jnp.min(
            scale
        )

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.child.contains(state, self._local(state, points))

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        scale, _ = self._parameters(state)
        normal = self.child.boundary_normal(state, self._local(state, points)) / scale
        return normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        if not self.uniform:
            raise NotImplementedError(
                "Nonuniform scaling does not preserve closest-point maps."
            )
        if not isinstance(self.child, ClosestPointProvider):
            raise TypeError("Scaled child lacks a closest-point provider.")
        scale, center = self._parameters(state)
        result = self.child.closest_point(state, self._local(state, points))
        if not isinstance(result, ClosestPointResult):
            raise TypeError("Child closest-point query returned an invalid result.")
        factor = scale[0]
        physical_id = (
            self.source_id if result.exact_to_physical else result.physical_geometry_id
        )
        return ClosestPointResult(
            closest_point=center + (result.closest_point - center) * scale,
            normal_coordinate=factor * result.normal_coordinate,
            oriented_normal=result.oriented_normal,
            source_entity_id=result.source_entity_id,
            unique=result.unique,
            regular=result.regular,
            margin=factor * result.margin,
            normal_coordinate_valid=result.normal_coordinate_valid,
            represented_geometry_id=self.source_id,
            physical_geometry_id=physical_id,
            exact_to_physical=result.exact_to_physical,
        )

    def contact_curvature(
        self, state: DesignState, points: Array, /
    ) -> ContactCurvatureResult:
        if not self.uniform:
            raise NotImplementedError(
                "Nonuniform scaling does not preserve principal curvatures."
            )
        if not isinstance(self.child, ContactCurvatureProvider):
            raise TypeError("Scaled child lacks a contact-curvature provider.")
        result = self.child.contact_curvature(state, self._local(state, points))
        if not isinstance(result, ContactCurvatureResult):
            raise TypeError("Child contact-curvature query returned an invalid result.")
        scale, _ = self._parameters(state)
        factor = scale[0]
        return ContactCurvatureResult(
            result.principal_curvatures / factor,
            result.valid,
            result.regularity_margin * factor,
            ambient_dimension=result.ambient_dimension,
        )

    def support_map(self, state: DesignState, directions: Array, /) -> Array:
        if not isinstance(self.child, SupportMapProvider):
            raise TypeError("Scaled child lacks a support-map provider.")
        scale, center = self._parameters(state)
        support = self.child.support_map(state, jnp.asarray(directions) * scale)
        return center + (support - center) * scale

    def seam_residual(self, state: DesignState, /) -> Array:
        if not self.uniform:
            raise NotImplementedError(
                "Nonuniform scaling does not preserve scalar seam residuals."
            )
        if not isinstance(self.child, SeamDiagnosticsProvider):
            raise TypeError("Scaled child lacks a seam-diagnostics provider.")
        scale, _ = self._parameters(state)
        return scale[0] * self.child.seam_residual(state)

    def bounds(self, state: DesignState, /) -> Array:
        scale, center = self._parameters(state)
        bounds = self.child.bounds(state)
        return center + (bounds - center) * scale

    def measure(self, state: DesignState, /) -> Array:
        scale, _ = self._parameters(state)
        return self.child.measure(state) * jnp.prod(scale)

    def interior_mass(self, state: DesignState, /) -> Mass:
        scale, _ = self._parameters(state)
        return scale_mass(
            self.child.interior_mass(state),
            jnp.prod(scale),
            provenance="affine_volume_scale",
        )

    def _boundary_measure_rule(self, state: DesignState, order: int) -> Array:
        atlas = self.boundary_atlas(state)
        rule = gauss_legendre_data(order)
        reference_axis = jnp.asarray(0.5 * (rule.nodes + 1.0))
        weights_axis = jnp.asarray(0.5 * rule.weights)
        if atlas.reference_dimension == 1:
            charts = jnp.repeat(jnp.arange(atlas.num_charts), reference_axis.size)
            reference = jnp.tile(reference_axis, atlas.num_charts)[:, None]
            quadrature = jnp.tile(weights_axis, atlas.num_charts)
        else:
            u, v = jnp.meshgrid(reference_axis, reference_axis, indexing="ij")
            wu, wv = jnp.meshgrid(weights_axis, weights_axis, indexing="ij")
            cell_reference = jnp.stack((u.reshape(-1), v.reshape(-1)), axis=-1)
            cell_weights = (wu * wv).reshape(-1)
            charts = jnp.repeat(jnp.arange(atlas.num_charts), cell_reference.shape[0])
            reference = jnp.tile(cell_reference, (atlas.num_charts, 1))
            quadrature = jnp.tile(cell_weights, atlas.num_charts)
        return jnp.sum(atlas.jacobian(charts, reference) * quadrature)

    def boundary_measure(self, state: DesignState, /) -> Array:
        scale, _ = self._parameters(state)
        if self.uniform:
            return self.child.boundary_measure(state) * scale[0] ** (
                self.intrinsic_dimension - 1
            )
        return self._boundary_measure_rule(state, 24)

    def boundary_mass(self, state: DesignState, /) -> Mass:
        scale, _ = self._parameters(state)
        if self.uniform:
            return scale_mass(
                self.child.boundary_mass(state),
                scale[0] ** (self.intrinsic_dimension - 1),
                provenance="uniform_boundary_scale",
            )
        low = self._boundary_measure_rule(state, 12)
        high = self._boundary_measure_rule(state, 24)
        reference_dimension = self.intrinsic_dimension - 1
        evaluations = self.child.boundary_atlas(state).num_charts * (
            12**reference_dimension + 24**reference_dimension
        )
        return EstimatedMass(
            high,
            jnp.abs(high - low),
            evaluations=evaluations,
            provenance="nonuniform_scaled_boundary_gauss_legendre",
        )

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        scale, center = self._parameters(state)
        result = self.child.sample_interior(state, num_points, key=key, plan=plan)
        return SamplingResult(
            center + (result.points - center) * scale,
            result.valid,
            result.report,
            weights=result.weights,
            strata=result.strata,
        )

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> SamplingResult:
        atlas = self.boundary_atlas(state)
        candidate_count = max(8 * int(num_points), 64)
        chart_key, reference_key, choice_key = jr.split(key, 3)
        charts = jr.randint(chart_key, (candidate_count,), 0, atlas.num_charts)
        reference = jr.uniform(
            reference_key, (candidate_count, atlas.reference_dimension)
        )
        weights = atlas.jacobian(charts, reference)
        selected = jr.choice(
            choice_key,
            candidate_count,
            (int(num_points),),
            p=weights / jnp.sum(weights),
            replace=True,
        )
        points = atlas.map(charts[selected], reference[selected])
        from .._sampling import complete_sampling_result

        return complete_sampling_result(points)

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        scale, center = self._parameters(state)
        atlas = self.child.boundary_atlas(state)
        offset = center - scale * center
        return BoundaryAtlas(
            _AffineBoundaryMap(atlas.mapping, jnp.diag(scale), offset),
            source_entity_ids=atlas.source_entity_ids,
            source_id=atlas.source_id,
            physical_tags=atlas.physical_tags,
            orientation=atlas.orientation,
            seam_owner=atlas.seam_owner,
            trim_domains=atlas.trim_domains,
        )

    def cubature_atlas(
        self, state: DesignState, component: CubatureComponent, /
    ) -> CubatureAtlas:
        scale, center = self._parameters(state)
        atlas = self.child.cubature_atlas(state, component)
        offset = center - scale * center
        return CubatureAtlas(
            _AffineCubatureMap(
                atlas.mapping,
                jnp.diag(scale),
                offset,
            ),
            source_entity_ids=atlas.source_entity_ids,
            source_id=atlas.source_id,
            physical_tags=atlas.physical_tags,
        )


_CSGOperation: TypeAlias = Literal["intersection", "difference"]


@final
class SharpCSG(GeometrySource):
    """Sharp intersection or difference with exact set semantics."""

    children: tuple[GeometrySource, ...]
    operation: _CSGOperation = eqx.field(static=True)

    def __init__(
        self, children: tuple[GeometrySource, ...], operation: _CSGOperation
    ) -> None:
        children_ = tuple(children)
        minimum = 2
        if len(children_) < minimum or not all(
            isinstance(child, GeometrySource) for child in children_
        ):
            raise ValueError("Sharp CSG requires at least two geometry sources.")
        operation = parse(operation, _CSGOperation, "operation")
        self.children = children_
        self.operation = operation

    def _compile(self, context: _ParameterCollector) -> GeometryKernel:
        children = tuple(child._compile(context) for child in self.children)
        dimension = children[0].ambient_dimension
        if any(
            child.kind is not GeometryKind.REGION or child.ambient_dimension != dimension
            for child in children
        ):
            raise ValueError("CSG children must be regions in one ambient dimension.")
        return _SharpCSGKernel(children, operation=self.operation)


@final
class _SharpCSGKernel(GeometryKernel):
    children: tuple[GeometryKernel, ...]
    operation: _CSGOperation = eqx.field(static=True)

    def __init__(
        self, children: tuple[GeometryKernel, ...], *, operation: _CSGOperation
    ) -> None:
        self.children, self.operation = children, operation

    @property
    def ambient_dimension(self) -> int:
        return self.children[0].ambient_dimension

    @property
    def intrinsic_dimension(self) -> int:
        return self.children[0].intrinsic_dimension

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        shared = set(self.children[0].capabilities)
        for child in self.children[1:]:
            shared.intersection_update(child.capabilities)
        shared.difference_update(
            {
                GeometryCapability.SIGNED_DISTANCE,
                GeometryCapability.INTERIOR_MEASURE,
                GeometryCapability.BOUNDARY_MEASURE,
                GeometryCapability.BOUNDARY_SAMPLING,
                GeometryCapability.BOUNDARY_ATLAS,
            }
        )
        shared.update(
            {
                GeometryCapability.REGION_QUERY,
                GeometryCapability.BOUNDARY_NORMAL,
                GeometryCapability.INTERIOR_SAMPLING,
            }
        )
        return frozenset(shared)

    @property
    def field_certificate(self) -> FieldCertificate:
        certificates = tuple(child.field_certificate for child in self.children)
        return FieldCertificate(
            max(
                (item.zero_set_accuracy for item in certificates),
                key=lambda item: list(ZeroSetAccuracy).index(item),
            ),
            max(
                (item.sign_reliability for item in certificates),
                key=lambda item: list(SignReliability).index(item),
            ),
            DistanceSemantics.LEVEL_SET,
            FieldRegularity.NONSMOOTH,
            None,
            "all_space",
            all(item.parameter_differentiable for item in certificates),
            (
                *(entry for item in certificates for entry in item.provenance),
                f"sharp_{self.operation}",
            ),
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        return combine_validity(
            tuple(representation_validity(child, state) for child in self.children),
            contract_id=f"sharp_{self.operation}",
        )

    def _fields(self, state: DesignState, points: Array) -> Array:
        return jnp.stack(
            tuple(child.boundary_field(state, points) for child in self.children), axis=-1
        )

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        fields = self._fields(state, points)
        if self.operation == "intersection":
            return jnp.max(fields, axis=-1)
        return jnp.maximum(fields[..., 0], jnp.max(-fields[..., 1:], axis=-1))

    def contains(self, state: DesignState, points: Array, /) -> Array:
        values = jnp.stack(
            tuple(child.contains(state, points) for child in self.children), axis=-1
        )
        if self.operation == "intersection":
            return jnp.all(values, axis=-1)
        return values[..., 0] & ~jnp.any(values[..., 1:], axis=-1)

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        fields = self._fields(state, points)
        normals = jnp.stack(
            tuple(child.boundary_normal(state, points) for child in self.children),
            axis=-2,
        )
        if self.operation == "intersection":
            active = jnp.argmax(fields, axis=-1)
            signed_normals = normals
        else:
            transformed = jnp.concatenate((fields[..., :1], -fields[..., 1:]), axis=-1)
            active = jnp.argmax(transformed, axis=-1)
            signed_normals = normals.at[..., 1:, :].multiply(-1.0)
        return jnp.take_along_axis(signed_normals, active[..., None, None], axis=-2)[
            ..., 0, :
        ]

    def bounds(self, state: DesignState, /) -> Array:
        bounds = jnp.stack(tuple(child.bounds(state) for child in self.children))
        if self.operation == "intersection":
            return jnp.stack(
                (jnp.max(bounds[:, 0], axis=0), jnp.min(bounds[:, 1], axis=0))
            )
        return bounds[0]

    def measure(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Sharp CSG measure requires a realization.")

    def boundary_measure(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Sharp CSG boundary measure requires a realization.")

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        bounds = self.bounds(state)
        plan_ = RejectionSamplingPlan() if plan is None else plan
        return bounded_rejection_sample(
            lambda proposal_key, count: jr.uniform(
                proposal_key,
                (count, self.ambient_dimension),
                minval=bounds[0],
                maxval=bounds[1],
                dtype=bounds.dtype,
            ),
            lambda points: self.contains(state, points),
            num_points=num_points,
            point_dimension=self.ambient_dimension,
            key=key,
            plan=plan_,
            dtype=bounds.dtype,
        )

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> NoReturn:
        del state, num_points, key
        raise NotImplementedError("Sharp CSG boundary sampling requires realization.")

    def boundary_atlas(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Sharp CSG boundary atlas requires realization.")


@final
class BlendCSG(GeometrySource):
    """Smooth CSG expression with deliberately approximate zero-set semantics."""

    children: tuple[GeometrySource, ...]
    width: Array
    operation: Literal["union", "intersection", "difference"] = eqx.field(static=True)
    feature_id: str = eqx.field(static=True)

    def __init__(
        self,
        children: Iterable[GeometrySource],
        width: Any,
        operation: Literal["union", "intersection", "difference"] = "union",
        *,
        feature_id: str | None = None,
    ) -> None:
        children_ = tuple(children)
        if len(children_) < 2 or not all(
            isinstance(child, GeometrySource) for child in children_
        ):
            raise ValueError("Blend CSG requires at least two geometry sources.")
        width_ = float(np.asarray(width))
        if not math.isfinite(width_) or width_ <= 0.0:
            raise ValueError("blend width must be finite and positive.")
        if operation not in ("union", "intersection", "difference"):
            raise ValueError("Unsupported blend operation.")
        self.children = children_
        self.width = jnp.asarray(width_, dtype=jnp.float64)
        self.operation = operation
        self.feature_id = feature_id or f"blend-{uuid4().hex}"

    def _compile(self, context: _ParameterCollector) -> GeometryKernel:
        children = tuple(child._compile(context) for child in self.children)
        dimension = children[0].ambient_dimension
        if any(
            child.kind is not GeometryKind.REGION or child.ambient_dimension != dimension
            for child in children
        ):
            raise ValueError("Blend children must be regions in one ambient dimension.")
        width = context.bind(
            ParameterId(self.feature_id, "width"),
            self.width,
            role="blend_width",
            bounds=(0.0, None),
        )
        return _BlendCSGKernel(children, width, operation=self.operation)


@final
class _BlendCSGKernel(GeometryKernel):
    children: tuple[GeometryKernel, ...]
    width: ParameterBinding = eqx.field(static=True)
    operation: Literal["union", "intersection", "difference"] = eqx.field(static=True)

    def __init__(
        self,
        children: tuple[GeometryKernel, ...],
        width: ParameterBinding,
        *,
        operation: Literal["union", "intersection", "difference"],
    ) -> None:
        self.children, self.width, self.operation = children, width, operation

    @property
    def ambient_dimension(self) -> int:
        return self.children[0].ambient_dimension

    @property
    def intrinsic_dimension(self) -> int:
        return self.children[0].intrinsic_dimension

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return frozenset(
            {
                GeometryCapability.REGION_QUERY,
                GeometryCapability.BOUNDARY_NORMAL,
                GeometryCapability.INTERIOR_SAMPLING,
            }
        )

    @property
    def field_certificate(self) -> FieldCertificate:
        return FieldCertificate(
            ZeroSetAccuracy.APPROXIMATE,
            SignReliability.RELIABLE,
            DistanceSemantics.LEVEL_SET,
            FieldRegularity.SMOOTH,
            None,
            "all_space",
            True,
            (f"blend_{self.operation}",),
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        return combine_validity(
            tuple(representation_validity(child, state) for child in self.children),
            contract_id=f"blend_{self.operation}",
        )

    def _fields(self, state: DesignState, points: Array) -> Array:
        return jnp.stack(
            tuple(child.boundary_field(state, points) for child in self.children), axis=-1
        )

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        fields = self._fields(state, points)
        width = self.width.read(state)
        if self.operation == "union":
            return -width * logsumexp(-fields / width, axis=-1)
        if self.operation == "intersection":
            return width * logsumexp(fields / width, axis=-1)
        transformed = jnp.concatenate((fields[..., :1], -fields[..., 1:]), axis=-1)
        return width * logsumexp(transformed / width, axis=-1)

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.boundary_field(state, points) <= 0.0

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        points_ = jnp.asarray(points)
        flat = points_.reshape((-1, self.ambient_dimension))
        gradient = jax.vmap(jax.grad(lambda point: self.boundary_field(state, point)))(
            flat
        )
        gradient = gradient / jnp.maximum(
            jnp.linalg.norm(gradient, axis=-1, keepdims=True),
            jnp.finfo(points_.dtype).eps,
        )
        return gradient.reshape(points_.shape)

    def bounds(self, state: DesignState, /) -> Array:
        bounds = jnp.stack(tuple(child.bounds(state) for child in self.children))
        if self.operation == "union":
            return jnp.stack(
                (jnp.min(bounds[:, 0], axis=0), jnp.max(bounds[:, 1], axis=0))
            )
        if self.operation == "intersection":
            return jnp.stack(
                (jnp.max(bounds[:, 0], axis=0), jnp.min(bounds[:, 1], axis=0))
            )
        return bounds[0]

    def measure(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Blend measure is estimator-only.")

    def boundary_measure(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Blend boundary measure is estimator-only.")

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        bounds = self.bounds(state)
        plan_ = RejectionSamplingPlan() if plan is None else plan
        return bounded_rejection_sample(
            lambda proposal_key, count: jr.uniform(
                proposal_key,
                (count, self.ambient_dimension),
                minval=bounds[0],
                maxval=bounds[1],
                dtype=bounds.dtype,
            ),
            lambda points: self.contains(state, points),
            num_points=num_points,
            point_dimension=self.ambient_dimension,
            key=key,
            plan=plan_,
            dtype=bounds.dtype,
        )

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> NoReturn:
        del state, num_points, key
        raise NotImplementedError("Blend boundary sampling requires realization.")

    def boundary_atlas(self, state: DesignState, /) -> NoReturn:
        del state
        raise NotImplementedError("Blend boundary atlas requires realization.")


def Intersection(*children: GeometrySource) -> SharpCSG:
    return SharpCSG(tuple(children), "intersection")


def Difference(base: GeometrySource, *subtract: GeometrySource) -> SharpCSG:
    return SharpCSG((base, *subtract), "difference")


def BlendUnion(*children: GeometrySource, width: float) -> BlendCSG:
    return BlendCSG(tuple(children), width, "union")


def BlendIntersection(*children: GeometrySource, width: float) -> BlendCSG:
    return BlendCSG(tuple(children), width, "intersection")


def BlendDifference(
    base: GeometrySource, *subtract: GeometrySource, width: float
) -> BlendCSG:
    return BlendCSG((base, *subtract), width, "difference")


__all__ = [
    "BlendCSG",
    "BlendDifference",
    "BlendIntersection",
    "BlendUnion",
    "Difference",
    "Intersection",
    "RigidFrame",
    "RigidTransform",
    "Scaling",
    "SharpCSG",
]
