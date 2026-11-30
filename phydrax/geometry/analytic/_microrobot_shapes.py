#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Analytic microrobotics geometry primitives and vessel lumens."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._interpolation import linear_interpolate

from ..._admissibility import guard_derivative_validity
from ..._polynomial._orthogonal import _gauss_legendre_host_table
from ...typing import ConvertibleToArray, parse, PRNGKey
from .._atlas import AbstractBoundaryMap, BoundaryAtlas
from .._capabilities import GeometryCapability
from .._certificate import (
    DistanceSemantics,
    exact_signed_distance_certificate,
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
    GeometryMassProperties,
    GeometrySource,
)
from .._sampling import (
    complete_sampling_result,
    RejectionSamplingPlan,
    SamplingResult,
)
from .._validity import GeometryValidityEvidence
from ..design._schema import (
    _ParameterCollector,
    DesignState,
    ParameterBinding,
    ParameterId,
)
from ._extended import _axis_frame, _uniform_in_bounds
from ._primitives import (
    _check_points,
    _feature_id,
    _finite_norm,
    _validate_positive_scalar,
    _validate_vector,
)
from ._superquadric import quaternion_rotation_matrix


type HelicalScrewStarts = Literal[2, 3, 4]
type FilamentHandedness = Literal[-1, 1]
type FilamentCapKind = Literal["hemisphere", "flat"]
type VesselLumenKind = Literal["straight-cylinder", "curved-spline"]

_TWO_PI = 2.0 * math.pi
_SUPPORT_INSIDE = 1.0e-3
_FOCAL_EIGENVALUE_TOL = 1.0e-7
_TIE_DISTANCE_TOL = 1.0e-9
_TIE_SEPARATION_TOL = 1.0e-3
_SCREW_AREA_SAMPLES = 128
_FILAMENT_GL_ORDER = 64
_VESSEL_ARC_GL_ORDER = 16


# ---------------------------------------------------------------------------
# Shared validation and coordinate helpers
# ---------------------------------------------------------------------------


def _validate_nonnegative_scalar(value: ArrayLike, *, name: str) -> Array:
    host = np.asarray(value, dtype=np.float64)
    if host.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {host.shape}.")
    scalar = float(host)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return jnp.asarray(scalar, dtype=jnp.float64)


def _validate_finite_scalar(value: ArrayLike, *, name: str) -> Array:
    host = np.asarray(value, dtype=np.float64)
    if host.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {host.shape}.")
    scalar = float(host)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return jnp.asarray(scalar, dtype=jnp.float64)


def _validate_unit_axis(value: ConvertibleToArray, *, name: str = "axis") -> Array:
    host = np.asarray(value, dtype=np.float64)
    if host.shape != (3,) or not np.all(np.isfinite(host)):
        raise ValueError(f"{name} must be a finite three-vector.")
    norm = float(np.linalg.norm(host))
    if norm <= 0.0:
        raise ValueError(f"{name} must have non-zero length.")
    return jnp.asarray(host / norm, dtype=jnp.float64)


def _validate_quaternion(
    value: ConvertibleToArray, *, name: str = "orientation"
) -> Array:
    host = np.asarray(value, dtype=np.float64)
    if host.shape != (4,) or not np.all(np.isfinite(host)):
        raise ValueError(f"{name} must be a finite four-vector quaternion.")
    norm = float(np.linalg.norm(host))
    if norm <= 0.0:
        raise ValueError(f"{name} quaternion must have non-zero norm.")
    return jnp.asarray(host / norm, dtype=jnp.float64)


def _safe_sqrt_nonnegative(arg: Array) -> Array:
    """Double-where sqrt with exact zero value and finite zero derivative for arg <= 0."""
    zero = jnp.zeros_like(arg)
    positive = arg > zero
    safe = jnp.where(positive, arg, jnp.ones_like(arg))
    return jnp.where(positive, jnp.sqrt(safe), zero)


def _safe_unit_vector(vector: Array, fallback: Array) -> Array:
    norm = _finite_norm(vector)
    nonzero = norm > jnp.finfo(vector.dtype).eps
    safe_norm = jnp.where(nonzero, norm, jnp.ones_like(norm))
    return jnp.where(
        nonzero[..., None],
        vector / safe_norm[..., None],
        jnp.broadcast_to(fallback, vector.shape),
    )


def _point_tolerance(points: Array) -> Array:
    scale = jnp.maximum(jnp.max(jnp.abs(points), axis=-1), 1.0)
    return 64.0 * jnp.finfo(points.dtype).eps * scale


def _world_to_local(points: Array, center: Array, rotation: Array) -> Array:
    return (points - jnp.broadcast_to(center, points.shape)) @ rotation


def _local_to_world(local: Array, center: Array, rotation: Array) -> Array:
    return jnp.broadcast_to(center, local.shape) + local @ rotation.T


def _symmetric_2x2_min_eig(a: Array, b: Array, c: Array) -> Array:
    """Smallest eigenvalue of symmetric 2x2 matrix [[a, b], [b, c]]."""
    half_trace = 0.5 * (a + c)
    half_diff = 0.5 * (a - c)
    radius = jnp.sqrt(half_diff * half_diff + b * b)
    return half_trace - radius


def _clamped_bspline_knots(num_control: int, degree: int) -> Array:
    num_interior = num_control - degree - 1
    interior = jnp.linspace(0.0, 1.0, num_interior + 2, dtype=jnp.float64)[1:-1]
    return jnp.concatenate(
        (
            jnp.zeros((degree + 1,), dtype=jnp.float64),
            interior,
            jnp.ones((degree + 1,), dtype=jnp.float64),
        )
    )


def _safe_div(num: Array, den: Array) -> Array:
    nonzero = den > 0.0
    safe_den = jnp.where(nonzero, den, jnp.ones_like(den))
    return jnp.where(nonzero, num / safe_den, jnp.zeros_like(num))


def _bspline_basis_step(
    knots: Array, span: Array, t: Array, prev: Array, deg: int
) -> Array:
    """One Cox-de Boor recurrence step from degree deg-1 to degree deg."""
    values: list[Array] = []
    for r in range(deg + 1):
        j = span - deg + r
        acc = jnp.zeros((), dtype=knots.dtype)
        if r > 0:
            acc = acc + _safe_div(t - knots[j], knots[j + deg] - knots[j]) * prev[r - 1]
        if r < deg:
            acc = (
                acc
                + _safe_div(knots[j + deg + 1] - t, knots[j + deg + 1] - knots[j + 1])
                * prev[r]
            )
        values.append(acc)
    return jnp.stack(values)


def _bspline_deriv_step(knots: Array, span: Array, prev: Array, deg: int) -> Array:
    """Exact Piegl-Tiller Eq. 2.7 derivative step from degree deg-1 to degree deg."""
    values: list[Array] = []
    scale = jnp.asarray(float(deg), dtype=knots.dtype)
    for r in range(deg + 1):
        j = span - deg + r
        acc = jnp.zeros((), dtype=knots.dtype)
        if r > 0:
            acc = acc + _safe_div(prev[r - 1], knots[j + deg] - knots[j])
        if r < deg:
            acc = acc - _safe_div(prev[r], knots[j + deg + 1] - knots[j + 1])
        values.append(scale * acc)
    return jnp.stack(values)


def _bspline_eval_single_jet(
    knots: Array, control: Array, u_scalar: Array, degree: int
) -> tuple[Array, Array, Array]:
    """Evaluate (c(u), c'(u), c''(u)) at one scalar parameter u for degree in {1, 2, 3}."""
    num_ctrl = control.shape[0]
    t = jnp.clip(u_scalar, knots[degree], knots[num_ctrl])
    span = jax.lax.stop_gradient(
        jnp.clip(
            jnp.searchsorted(knots, t, side="right") - 1,
            degree,
            num_ctrl - 1,
        ).astype(jnp.int32)
    )
    basis_levels: list[Array] = [jnp.ones((1,), dtype=knots.dtype)]
    for d in range(1, degree + 1):
        basis_levels.append(_bspline_basis_step(knots, span, t, basis_levels[-1], d))

    n_p = basis_levels[degree]
    d1_p = _bspline_deriv_step(knots, span, basis_levels[degree - 1], degree)
    if degree >= 2:
        d1_prev = _bspline_deriv_step(knots, span, basis_levels[degree - 2], degree - 1)
        d2_p = _bspline_deriv_step(knots, span, d1_prev, degree)
    else:
        d2_p = jnp.zeros_like(n_p)

    offsets = jnp.arange(degree + 1, dtype=jnp.int32)
    ctrl_local = control[span - degree + offsets]
    if ctrl_local.ndim == 1:
        return (
            jnp.sum(n_p * ctrl_local),
            jnp.sum(d1_p * ctrl_local),
            jnp.sum(d2_p * ctrl_local),
        )
    return (
        jnp.sum(n_p[:, None] * ctrl_local, axis=0),
        jnp.sum(d1_p[:, None] * ctrl_local, axis=0),
        jnp.sum(d2_p[:, None] * ctrl_local, axis=0),
    )


def _bspline_eval_jet(
    knots: Array, control: Array, query: Array, degree: int
) -> tuple[Array, Array, Array]:
    """Strict-JAX exact B-spline jet (c, c', c'') for arbitrary query batch shape."""
    u = jnp.asarray(query, dtype=knots.dtype)
    if u.ndim == 0:
        return _bspline_eval_single_jet(knots, control, u, degree)
    leading = u.shape
    flat = u.reshape((-1,))
    c0, c1, c2 = jax.vmap(lambda t: _bspline_eval_single_jet(knots, control, t, degree))(
        flat
    )
    tail = control.shape[1:]
    return (
        c0.reshape((*leading, *tail)),
        c1.reshape((*leading, *tail)),
        c2.reshape((*leading, *tail)),
    )


# ---------------------------------------------------------------------------
# 1. Capsule
# ---------------------------------------------------------------------------

_CAPSULE_CAPABILITIES = frozenset(
    {
        GeometryCapability.REGION_QUERY,
        GeometryCapability.SIGNED_DISTANCE,
        GeometryCapability.CLOSEST_POINT,
        GeometryCapability.BOUNDARY_NORMAL,
        GeometryCapability.CONTACT_CURVATURE,
        GeometryCapability.SUPPORT_MAP,
        GeometryCapability.INTERIOR_MEASURE,
        GeometryCapability.BOUNDARY_MEASURE,
        GeometryCapability.MASS_PROPERTIES,
        GeometryCapability.INTERIOR_SAMPLING,
        GeometryCapability.BOUNDARY_SAMPLING,
        GeometryCapability.BOUNDARY_ATLAS,
    }
)


@final
class _CapsuleBoundaryMap(AbstractBoundaryMap):
    """3-chart equal-area boundary atlas for a 3D capsule."""

    base_center: Array
    unit_axis: Array
    length: Array
    radius: Array

    def __init__(
        self,
        base_center: Array,
        unit_axis: Array,
        length: Array,
        radius: Array,
    ) -> None:
        self.base_center = base_center
        self.unit_axis = unit_axis
        self.length = length
        self.radius = radius

    @property
    def num_charts(self) -> int:
        return 3

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        first, second, direction, _ = _axis_frame(self.unit_axis)
        shape = (*reference.shape[:-1], 3)
        base_b = jnp.broadcast_to(self.base_center, shape)
        first_b = jnp.broadcast_to(first, shape)
        second_b = jnp.broadcast_to(second, shape)
        dir_b = jnp.broadcast_to(direction, shape)

        u = reference[..., 0]
        v = reference[..., 1]
        theta = _TWO_PI * u
        radial_dir = (
            jnp.cos(theta)[..., None] * first_b + jnp.sin(theta)[..., None] * second_b
        )

        side = base_b + (self.length * v)[..., None] * dir_b + self.radius * radial_dir
        sin_colat = _safe_sqrt_nonnegative(1.0 - v * v)
        base_cap = base_b + self.radius * (
            sin_colat[..., None] * radial_dir - v[..., None] * dir_b
        )
        top_cap = (
            base_b
            + self.length * dir_b
            + self.radius * (sin_colat[..., None] * radial_dir + v[..., None] * dir_b)
        )
        result = jnp.where((chart_indices == 0)[..., None], side, base_cap)
        return jnp.where((chart_indices == 2)[..., None], top_cap, result)

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del reference
        side = jnp.broadcast_to(_TWO_PI * self.radius * self.length, chart_indices.shape)
        cap = jnp.broadcast_to(_TWO_PI * self.radius * self.radius, chart_indices.shape)
        return jnp.where(chart_indices == 0, side, cap)


@final
class Capsule(GeometrySource):
    """Analytic 3D capsule: cylinder of ``length`` along unit ``axis`` plus end hemispheres.

    ``base_center`` is the center of the start hemisphere and ``base_center + length * unit(axis)``
    is the center of the end hemisphere. Total tip-to-tip length is ``length + 2 * radius``;
    ``length == 0`` smoothly reduces to a sphere of ``radius`` centered at ``base_center``.
    """

    base_center: Array
    axis: Array
    length: Array
    radius: Array
    feature_id: str = eqx.field(static=True)

    def __init__(
        self,
        base_center: ConvertibleToArray,
        axis: ConvertibleToArray,
        length: ArrayLike,
        radius: ArrayLike,
        *,
        feature_id: str | None = None,
    ) -> None:
        self.base_center = _validate_vector(base_center, 3, name="base_center")
        self.axis = _validate_unit_axis(axis, name="axis")
        self.length = _validate_nonnegative_scalar(length, name="length")
        self.radius = _validate_positive_scalar(radius, name="radius")
        self.feature_id = _feature_id(feature_id, "capsule")

    def _compile(self, context: _ParameterCollector, /) -> GeometryKernel:
        base_center = context.bind(
            ParameterId(self.feature_id, "base_center"),
            self.base_center,
            role="position",
        )
        axis = context.bind(
            ParameterId(self.feature_id, "axis"),
            self.axis,
            role="direction",
        )
        scale_length = max(float(self.length), float(self.radius))
        length = context.bind(
            ParameterId(self.feature_id, "length"),
            self.length,
            role="length",
            physical_scale=scale_length,
            bounds=(0.0, None),
        )
        radius = context.bind(
            ParameterId(self.feature_id, "radius"),
            self.radius,
            role="length",
            physical_scale=float(self.radius),
            bounds=(0.0, None),
        )
        return _CapsuleKernel(
            base_center,
            axis,
            length,
            radius,
            source_id=self.feature_id,
        )


@final
class _CapsuleKernel(GeometryKernel):
    base_center: ParameterBinding = eqx.field(static=True)
    axis: ParameterBinding = eqx.field(static=True)
    length: ParameterBinding = eqx.field(static=True)
    radius: ParameterBinding = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        base_center: ParameterBinding,
        axis: ParameterBinding,
        length: ParameterBinding,
        radius: ParameterBinding,
        *,
        source_id: str,
    ) -> None:
        self.base_center = base_center
        self.axis = axis
        self.length = length
        self.radius = radius
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def intrinsic_dimension(self) -> int:
        return 3

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return _CAPSULE_CAPABILITIES

    @property
    def field_certificate(self) -> FieldCertificate:
        return exact_signed_distance_certificate(smooth=False)

    def _parameters(self, state: DesignState) -> tuple[Array, Array, Array, Array]:
        axis_raw = self.axis.read(state)
        axis_norm = _finite_norm(axis_raw)
        unit_axis = axis_raw / jnp.maximum(axis_norm, jnp.finfo(axis_raw.dtype).eps)
        return (
            self.base_center.read(state),
            unit_axis,
            self.length.read(state),
            self.radius.read(state),
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        base = self.base_center.read(state)
        axis_raw = self.axis.read(state)
        length = self.length.read(state)
        radius = self.radius.read(state)
        axis_norm = _finite_norm(axis_raw)
        finite = (
            jnp.all(jnp.isfinite(base))
            & jnp.all(jnp.isfinite(axis_raw))
            & jnp.isfinite(length)
            & jnp.isfinite(radius)
        )
        return GeometryValidityEvidence(
            finite=finite,
            conditions_satisfied=(axis_norm > 0.0) & (length >= 0.0) & (radius > 0.0),
            resolved=True,
            margins=jnp.stack((axis_norm, length, radius)),
            margin_names=("axis_norm_positive", "length_nonnegative", "radius_positive"),
            contract_id="capsule_geometry",
        )

    def _segment_projection(
        self, state: DesignState, points: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        base, unit_axis, length, radius = self._parameters(state)
        base_b = jnp.broadcast_to(base, points.shape)
        axis_b = jnp.broadcast_to(unit_axis, points.shape)
        rel = points - base_b
        t_raw = jnp.sum(rel * axis_b, axis=-1)
        t_clamped = jnp.clip(t_raw, 0.0, length)
        center_pt = base_b + t_clamped[..., None] * axis_b
        diff = points - center_pt
        return diff, center_pt, t_raw, unit_axis, length, radius

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        points_ = _check_points(points, 3)
        diff, _, _, _, _, radius = self._segment_projection(state, points_)
        return _finite_norm(diff) - radius

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.boundary_field(state, points) <= 0.0

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        points_ = _check_points(points, 3)
        diff, _, _, unit_axis, _, _ = self._segment_projection(state, points_)
        first, _, _, _ = _axis_frame(unit_axis)
        return _safe_unit_vector(diff, first)

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        points_ = _check_points(points, 3)
        diff, center_pt, t_raw, unit_axis, length, radius = self._segment_projection(
            state, points_
        )
        dist = _finite_norm(diff)
        tol = _point_tolerance(points_)
        unique = dist > tol
        first, _, _, _ = _axis_frame(unit_axis)
        safe_dist = jnp.where(unique, dist, jnp.ones_like(dist))
        normal = jnp.where(
            unique[..., None],
            diff / safe_dist[..., None],
            jnp.broadcast_to(first, points_.shape),
        )
        closest = center_pt + radius * normal
        coordinate = dist - radius
        inward_margin = radius + jnp.minimum(coordinate, 0.0)
        margin = jnp.where(unique, jnp.maximum(inward_margin, 0.0), jnp.zeros_like(dist))
        entity = jnp.where(
            t_raw < 0.0,
            jnp.ones(t_raw.shape, dtype=jnp.int32),
            jnp.where(
                t_raw > length,
                jnp.full(t_raw.shape, 2, dtype=jnp.int32),
                jnp.zeros(t_raw.shape, dtype=jnp.int32),
            ),
        )
        return ClosestPointResult(
            closest_point=closest,
            normal_coordinate=coordinate,
            oriented_normal=normal,
            source_entity_id=entity,
            unique=unique,
            regular=unique,
            margin=margin,
            normal_coordinate_valid=unique,
            represented_geometry_id=self.source_id,
            physical_geometry_id=self.source_id,
            exact_to_physical=True,
        )

    def contact_curvature(
        self, state: DesignState, points: Array, /
    ) -> ContactCurvatureResult:
        points_ = _check_points(points, 3)
        if points_.ndim != 2:
            raise ValueError(
                "contact_curvature expects points with shape (num_points, 3)."
            )
        _, _, t_raw, _, length, radius = self._segment_projection(state, points_)
        inv_r = 1.0 / radius
        is_barrel = (length > 0.0) & (t_raw > 0.0) & (t_raw < length)
        k1 = jnp.where(is_barrel, jnp.zeros_like(t_raw), jnp.full_like(t_raw, inv_r))
        k2 = jnp.full_like(t_raw, inv_r)
        principal = jnp.stack((k1, k2), axis=-1)
        tol = _point_tolerance(points_)
        seam_gap = jnp.minimum(jnp.abs(t_raw), jnp.abs(t_raw - length))
        regular_seam = (length == 0.0) | (seam_gap > tol)
        valid = jnp.isfinite(radius) & (radius > 0.0) & regular_seam
        margin = jnp.where(
            length == 0.0,
            jnp.broadcast_to(radius, t_raw.shape),
            jnp.minimum(radius, seam_gap),
        )
        return ContactCurvatureResult(
            principal,
            valid,
            margin,
            ambient_dimension=3,
        )

    def support_map(self, state: DesignState, directions: Array, /) -> Array:
        direction = _check_points(directions, 3)
        base, unit_axis, length, radius = self._parameters(state)
        midpoint = base + 0.5 * length * unit_axis
        axis_b = jnp.broadcast_to(unit_axis, direction.shape)
        d_axial = jnp.sum(direction * axis_b, axis=-1)
        seg_point = (
            jnp.broadcast_to(midpoint, direction.shape)
            + (0.5 * length * jnp.sign(d_axial))[..., None] * axis_b
        )
        unit_dir = _safe_unit_vector(direction, unit_axis)
        return seg_point + radius * unit_dir

    def bounds(self, state: DesignState, /) -> Array:
        base, unit_axis, length, radius = self._parameters(state)
        top = base + length * unit_axis
        return jnp.stack(
            (jnp.minimum(base, top) - radius, jnp.maximum(base, top) + radius)
        )

    def measure(self, state: DesignState, /) -> Array:
        _, _, length, radius = self._parameters(state)
        return jnp.pi * radius * radius * length + (4.0 / 3.0) * jnp.pi * radius**3

    def boundary_measure(self, state: DesignState, /) -> Array:
        _, _, length, radius = self._parameters(state)
        return _TWO_PI * radius * length + 4.0 * jnp.pi * radius * radius

    def mass_properties(self, state: DesignState, /) -> GeometryMassProperties:
        base, unit_axis, length, radius = self._parameters(state)
        r2 = radius * radius
        v_cyl = jnp.pi * r2 * length
        v_sph = (4.0 / 3.0) * jnp.pi * r2 * radius
        volume = v_cyl + v_sph
        centroid = base + 0.5 * length * unit_axis
        i_par = 0.5 * v_cyl * r2 + 0.4 * v_sph * r2
        i_perp = v_cyl * (0.25 * r2 + (length * length) / 12.0) + v_sph * (
            0.4 * r2 + 0.375 * length * radius + 0.25 * length * length
        )
        inertia = i_perp * jnp.eye(3, dtype=radius.dtype) + (i_par - i_perp) * jnp.outer(
            unit_axis, unit_axis
        )
        return GeometryMassProperties(volume, centroid, inertia)

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        del plan
        base, unit_axis, length, radius = self._parameters(state)
        first, second, direction, _ = _axis_frame(unit_axis)
        count = int(num_points)
        k_part, k_cyl_r, k_cyl_t, k_cyl_z, k_sph_d, k_sph_r = jr.split(key, 6)
        v_cyl = jnp.pi * radius * radius * length
        v_sph = (4.0 / 3.0) * jnp.pi * radius**3
        p_cyl = v_cyl / (v_cyl + v_sph)
        in_cyl = jr.uniform(k_part, (count,), dtype=base.dtype) < p_cyl

        rho = radius * jnp.sqrt(jr.uniform(k_cyl_r, (count,), dtype=base.dtype))
        theta = _TWO_PI * jr.uniform(k_cyl_t, (count,), dtype=base.dtype)
        axial = length * jr.uniform(k_cyl_z, (count,), dtype=base.dtype)
        shape = (count, 3)
        base_b = jnp.broadcast_to(base, shape)
        first_b = jnp.broadcast_to(first, shape)
        second_b = jnp.broadcast_to(second, shape)
        dir_b = jnp.broadcast_to(direction, shape)
        cyl_pts = (
            base_b
            + axial[:, None] * dir_b
            + rho[:, None]
            * (jnp.cos(theta)[:, None] * first_b + jnp.sin(theta)[:, None] * second_b)
        )

        raw_dir = jr.normal(k_sph_d, shape, dtype=base.dtype)
        sph_dir = _safe_unit_vector(raw_dir, first)
        sph_r = radius * jr.uniform(k_sph_r, (count,), dtype=base.dtype) ** (1.0 / 3.0)
        on_top = jnp.sum(sph_dir * dir_b, axis=-1) >= 0.0
        cap_center = jnp.where(on_top[:, None], base_b + length * dir_b, base_b)
        sph_pts = cap_center + sph_r[:, None] * sph_dir
        return complete_sampling_result(jnp.where(in_cyl[:, None], cyl_pts, sph_pts))

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> SamplingResult:
        atlas = self.boundary_atlas(state)
        count = int(num_points)
        ref_key, chart_key = jr.split(key)
        reference = jr.uniform(ref_key, (count, 2), dtype=jnp.float64)
        _, _, length, radius = self._parameters(state)
        areas = jnp.stack(
            (
                _TWO_PI * radius * length,
                _TWO_PI * radius * radius,
                _TWO_PI * radius * radius,
            )
        )
        charts = jr.choice(chart_key, 3, (count,), p=areas / jnp.sum(areas)).astype(
            jnp.int32
        )
        return complete_sampling_result(atlas.map(charts, reference))

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        base, unit_axis, length, radius = self._parameters(state)
        return BoundaryAtlas(
            _CapsuleBoundaryMap(base, unit_axis, length, radius),
            physical_tags=("side", "base_cap", "top_cap"),
            orientation=jnp.asarray([1.0, -1.0, 1.0], dtype=jnp.float64),
            source_entity_ids=jnp.arange(3, dtype=jnp.int32),
            source_id=self.source_id,
        )


# ---------------------------------------------------------------------------
# 2. HelicalScrew (de Jongh et al. 2025 Eq. 1)
# ---------------------------------------------------------------------------

_HELICAL_SCREW_CAPABILITIES = frozenset(
    {
        GeometryCapability.REGION_QUERY,
        GeometryCapability.SIGNED_DISTANCE,
        GeometryCapability.CLOSEST_POINT,
        GeometryCapability.BOUNDARY_NORMAL,
        GeometryCapability.SUPPORT_MAP,
        GeometryCapability.INTERIOR_MEASURE,
        GeometryCapability.BOUNDARY_MEASURE,
        GeometryCapability.MASS_PROPERTIES,
        GeometryCapability.INTERIOR_SAMPLING,
        GeometryCapability.BOUNDARY_SAMPLING,
        GeometryCapability.BOUNDARY_ATLAS,
    }
)


def _screw_profile_jet(
    theta: Array,
    x: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Evaluate rho and all first/second partial derivatives wrt (x, theta)."""
    n_float = float(starts)
    phi = n_float * (theta - (wavenumber / radius) * (x + 0.5 * length))
    sin_p = jnp.sin(phi)
    cos_p = jnp.cos(phi)
    rho = radius * (1.0 + modulation * sin_p)
    rho_x = -n_float * modulation * wavenumber * cos_p
    rho_t = n_float * modulation * radius * cos_p
    n2_alpha = (n_float * n_float) * modulation
    rho_xx = -(n2_alpha * wavenumber * wavenumber / radius) * sin_p
    rho_xt = (n2_alpha * wavenumber) * sin_p
    rho_tt = -(n2_alpha * radius) * sin_p
    return rho, rho_x, rho_t, rho_xx, rho_xt, rho_tt


def _screw_surface_point(
    theta: Array,
    x: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> Array:
    phi = float(starts) * (theta - (wavenumber / radius) * (x + 0.5 * length))
    rho = radius * (1.0 + modulation * jnp.sin(phi))
    return jnp.stack((x, rho * jnp.cos(theta), rho * jnp.sin(theta)), axis=-1)


def _screw_lateral_outward_normal(
    theta: Array,
    x: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> Array:
    rho, rho_x, rho_t, _, _, _ = _screw_profile_jet(
        theta, x, radius, length, wavenumber, modulation, starts
    )
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    raw = jnp.stack(
        (
            -rho * rho_x,
            rho * cos_t + rho_t * sin_t,
            rho * sin_t - rho_t * cos_t,
        ),
        axis=-1,
    )
    norm = _finite_norm(raw)
    return raw / jnp.maximum(norm[..., None], jnp.finfo(raw.dtype).eps)


def _screw_lateral_energy_jet(
    x: Array,
    theta: Array,
    q: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Half squared distance E(x, theta) to q, gradient (Ex, Et), and Hessian."""
    rho, rho_x, rho_t, rho_xx, rho_xt, rho_tt = _screw_profile_jet(
        theta, x, radius, length, wavenumber, modulation, starts
    )
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    qx, qy, qz = q[0], q[1], q[2]
    cq = qy * cos_t + qz * sin_t
    sq = -qy * sin_t + qz * cos_t
    dx = x - qx
    dy = rho * cos_t - qy
    dz = rho * sin_t - qz
    energy = 0.5 * (dx * dx + dy * dy + dz * dz)
    diff_r = rho - cq
    gx = dx + diff_r * rho_x
    gt = diff_r * rho_t - rho * sq
    hxx = 1.0 + rho_x * rho_x + diff_r * rho_xx
    hxt = rho_x * rho_t + diff_r * rho_xt - rho_x * sq
    htt = rho_t * rho_t + diff_r * rho_tt - 2.0 * rho_t * sq + rho * cq
    return energy, gx, gt, hxx, hxt, htt


def _screw_lateral_newton_step_stopgrad(
    x: Array,
    theta: Array,
    q: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array]:
    half_l = 0.5 * length
    energy, gx, gt, hxx, hxt, htt = _screw_lateral_energy_jet(
        x, theta, q, radius, length, wavenumber, modulation, starts
    )
    inv_r = 1.0 / radius
    h00 = hxx
    h01 = hxt * inv_r
    h11 = htt * inv_r * inv_r
    lam_min = _symmetric_2x2_min_eig(h00, h01, h11)
    reg = jnp.maximum(0.0, 1.0e-4 - lam_min)
    m00 = h00 + reg
    m11 = h11 + reg
    det = m00 * m11 - h01 * h01
    safe_det = jnp.where(det > 1.0e-14, det, 1.0)
    g0 = gx
    g1 = gt * inv_r
    dx_free = -(m11 * g0 - h01 * g1) / safe_det
    dt_free = -((-h01 * g0 + m00 * g1) / safe_det) * inv_r

    at_low = (x <= -half_l + 1.0e-12 * length) & (gx >= 0.0)
    at_high = (x >= half_l - 1.0e-12 * length) & (gx <= 0.0)
    clamped = at_low | at_high
    htt_safe = jnp.maximum(htt, 1.0e-4 * radius * radius)
    dt_clamped = -gt / htt_safe
    dx = jnp.where(clamped, 0.0, dx_free)
    dt = jnp.where(clamped, dt_clamped, dt_free)

    dx = jnp.clip(dx, -0.25 * length, 0.25 * length)
    max_dt = math.pi / (2.0 * float(starts))
    dt = jnp.clip(dt, -max_dt, max_dt)

    x_full = jnp.clip(x + dx, -half_l, half_l)
    t_full = jnp.mod(theta + dt, _TWO_PI)
    e_full, _, _, _, _, _ = _screw_lateral_energy_jet(
        x_full, t_full, q, radius, length, wavenumber, modulation, starts
    )
    x_half = jnp.clip(x + 0.5 * dx, -half_l, half_l)
    t_half = jnp.mod(theta + 0.5 * dt, _TWO_PI)
    e_half, _, _, _, _, _ = _screw_lateral_energy_jet(
        x_half, t_half, q, radius, length, wavenumber, modulation, starts
    )
    use_full = e_full <= energy
    use_half = (~use_full) & (e_half < energy)
    x_next = jnp.where(use_full, x_full, jnp.where(use_half, x_half, x))
    t_next = jnp.where(use_full, t_full, jnp.where(use_half, t_half, theta))
    return x_next, t_next


def _screw_rim_closest_single(
    q: Array,
    x_cap: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array]:
    """Closest point on the flat cap rim x = x_cap via multi-seed + 1 flowing Newton step."""
    q_sg = jax.lax.stop_gradient(q)
    x_sg = jax.lax.stop_gradient(x_cap)
    r_sg = jax.lax.stop_gradient(radius)
    l_sg = jax.lax.stop_gradient(length)
    nu_sg = jax.lax.stop_gradient(wavenumber)
    a_sg = jax.lax.stop_gradient(modulation)

    seed_thetas = jnp.linspace(0.0, _TWO_PI, 32, endpoint=False, dtype=q.dtype)
    seed_e, _, _, _, _, _ = jax.vmap(
        lambda t: _screw_lateral_energy_jet(
            x_sg, t, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
        )
    )(seed_thetas)
    sector_e = seed_e.reshape((8, 4))
    sector_best = jnp.argmin(sector_e, axis=-1)
    init_thetas = seed_thetas.reshape((8, 4))[jnp.arange(8, dtype=jnp.int32), sector_best]

    def refine_one(t_init: Array) -> Array:
        def body(_iter: int, t: Array) -> Array:
            e, _, gt, _, _, htt = _screw_lateral_energy_jet(
                x_sg, t, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
            )
            step = jnp.clip(
                -gt / jnp.maximum(htt, 1.0e-4 * r_sg * r_sg),
                -math.pi / (2.0 * float(starts)),
                math.pi / (2.0 * float(starts)),
            )
            t_cand = jnp.mod(t + step, _TWO_PI)
            e_cand, _, _, _, _, _ = _screw_lateral_energy_jet(
                x_sg, t_cand, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
            )
            return jnp.where(e_cand <= e, t_cand, jnp.mod(t + 0.5 * step, _TWO_PI))

        return jax.lax.fori_loop(0, 8, body, t_init)

    refined = jax.vmap(refine_one)(init_thetas)
    refined_e, _, _, _, _, _ = jax.vmap(
        lambda t: _screw_lateral_energy_jet(
            x_sg, t, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
        )
    )(refined)
    best_idx = jnp.argmin(refined_e)
    t0 = jax.lax.stop_gradient(refined[best_idx])

    _, _, gt, _, _, htt = _screw_lateral_energy_jet(
        x_cap, t0, q, radius, length, wavenumber, modulation, starts
    )
    regular = (htt / (radius * radius)) > _FOCAL_EIGENVALUE_TOL
    safe_htt = jnp.where(regular, htt, jnp.ones_like(htt))
    step = jnp.where(regular, -gt / safe_htt, jnp.zeros_like(gt))
    t1 = t0 + step
    point = _screw_surface_point(
        t1, x_cap, radius, length, wavenumber, modulation, starts
    )
    dist = _finite_norm(q - point)
    return point, dist, regular, t1


def _screw_lateral_closest_single(
    q: Array,
    inside: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Lateral closest point with multi-start Newton and focal-set protection."""
    half_l = 0.5 * length
    q_sg = jax.lax.stop_gradient(q)
    r_sg = jax.lax.stop_gradient(radius)
    l_sg = jax.lax.stop_gradient(length)
    nu_sg = jax.lax.stop_gradient(wavenumber)
    a_sg = jax.lax.stop_gradient(modulation)
    half_l_sg = 0.5 * l_sg

    x_global = jnp.linspace(-half_l_sg, half_l_sg, 9, dtype=q.dtype)
    xc = jnp.clip(q_sg[0], -half_l_sg, half_l_sg)
    step_x = jnp.minimum(r_sg, 0.25 * l_sg)
    offsets = jnp.asarray([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=q.dtype) * step_x
    x_local = jnp.clip(xc + offsets, -half_l_sg, half_l_sg)
    x_grid = jnp.concatenate((x_global, x_local))  # (16,)
    t_grid = jnp.linspace(0.0, _TWO_PI, 32, endpoint=False, dtype=q.dtype)  # (32,)

    xx = jnp.broadcast_to(x_grid[:, None], (16, 32))
    tt = jnp.broadcast_to(t_grid[None, :], (16, 32))
    grid_e, _, _, _, _, _ = _screw_lateral_energy_jet(
        xx, tt, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
    )
    sector_e = grid_e.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    sector_x = xx.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    sector_t = tt.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    best_in_sector = jnp.argmin(sector_e, axis=-1)
    idx8 = jnp.arange(8, dtype=jnp.int32)
    seed_x = sector_x[idx8, best_in_sector]
    seed_t = sector_t[idx8, best_in_sector]

    def refine_seed(xi: Array, ti: Array) -> tuple[Array, Array]:
        def body(_iter: int, state: tuple[Array, Array]) -> tuple[Array, Array]:
            return _screw_lateral_newton_step_stopgrad(
                state[0], state[1], q_sg, r_sg, l_sg, nu_sg, a_sg, starts
            )

        return jax.lax.fori_loop(0, 8, body, (xi, ti))

    ref_x, ref_t = jax.vmap(refine_seed)(seed_x, seed_t)
    ref_e, _, _, _, _, _ = _screw_lateral_energy_jet(
        ref_x, ref_t, q_sg, r_sg, l_sg, nu_sg, a_sg, starts
    )
    ref_pts = _screw_surface_point(ref_t, ref_x, r_sg, l_sg, nu_sg, a_sg, starts)

    best_seed = jnp.argmin(ref_e)
    x0 = jax.lax.stop_gradient(ref_x[best_seed])
    t0 = jax.lax.stop_gradient(ref_t[best_seed])
    best_pt_sg = ref_pts[best_seed]
    best_d_sg = jnp.sqrt(jnp.maximum(2.0 * ref_e[best_seed], 0.0))

    all_d_sg = jnp.sqrt(jnp.maximum(2.0 * ref_e, 0.0))
    sep_sg = _finite_norm(ref_pts - jnp.broadcast_to(best_pt_sg, ref_pts.shape))
    has_distinct_tie = jnp.any(
        (sep_sg > _TIE_SEPARATION_TOL * r_sg)
        & (jnp.abs(all_d_sg - best_d_sg) <= _TIE_DISTANCE_TOL * r_sg)
    )

    _, gx, gt, hxx, hxt, htt = _screw_lateral_energy_jet(
        x0, t0, q, radius, length, wavenumber, modulation, starts
    )
    inv_r = 1.0 / radius
    h00 = hxx
    h01 = hxt * inv_r
    h11 = htt * inv_r * inv_r
    lam_min = _symmetric_2x2_min_eig(h00, h01, h11)
    det = h00 * h11 - h01 * h01
    lat_interior_x = jnp.abs(x0) < half_l_sg * (1.0 - 1.0e-9)
    hessian_regular_2d = (lam_min > _FOCAL_EIGENVALUE_TOL) & (
        det > _FOCAL_EIGENVALUE_TOL * _FOCAL_EIGENVALUE_TOL
    )
    safe_det = jnp.where(hessian_regular_2d, det, jnp.ones_like(det))
    g0 = gx
    g1 = gt * inv_r
    dx_2d = jnp.where(
        hessian_regular_2d, -(h11 * g0 - h01 * g1) / safe_det, jnp.zeros_like(g0)
    )
    dt_2d = jnp.where(
        hessian_regular_2d,
        -((-h01 * g0 + h00 * g1) / safe_det) * inv_r,
        jnp.zeros_like(g1),
    )

    x_clamped = jnp.where(x0 > 0.0, half_l, -half_l)
    hessian_regular_1d = h11 > _FOCAL_EIGENVALUE_TOL
    safe_htt = jnp.where(hessian_regular_1d, htt, jnp.ones_like(htt))
    dt_1d = jnp.where(hessian_regular_1d, -gt / safe_htt, jnp.zeros_like(gt))

    x_lat = jnp.where(lat_interior_x, x0 + dx_2d, x_clamped)
    t_lat = jnp.where(lat_interior_x, t0 + dt_2d, t0 + dt_1d)
    lat_regular = jnp.where(lat_interior_x, hessian_regular_2d, hessian_regular_1d)

    lat_pt = _screw_surface_point(
        t_lat, x_lat, radius, length, wavenumber, modulation, starts
    )
    lat_norm_out = _screw_lateral_outward_normal(
        t_lat, x_lat, radius, length, wavenumber, modulation, starts
    )
    lat_diff = q - lat_pt
    lat_unsigned = _finite_norm(lat_diff)
    lat_signed = jnp.where(
        lat_interior_x,
        jnp.sum(lat_diff * lat_norm_out),
        jnp.where(inside, -lat_unsigned, lat_unsigned),
    )
    lat_normal = jnp.where(
        lat_interior_x | (lat_unsigned <= 1.0e-10 * radius),
        lat_norm_out,
        jnp.where(inside, -lat_diff, lat_diff)
        / jnp.maximum(lat_unsigned, jnp.finfo(q.dtype).eps),
    )
    return lat_pt, lat_signed, lat_normal, lat_regular, has_distinct_tie


def _screw_closest_point_single(
    q: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Exact closest point on HelicalScrew in local frame.

    Returns ``(closest, signed_dist, normal, entity_id, unique, deriv_valid)``.
    """
    half_l = 0.5 * length
    qx, qy, qz = q[0], q[1], q[2]
    r_q = _finite_norm(jnp.stack((qy, qz)))
    theta_q = jnp.arctan2(qz, qy)
    phi_q = float(starts) * (theta_q - (wavenumber / radius) * (qx + half_l))
    rho_q = radius * (1.0 + modulation * jnp.sin(phi_q))
    inside = (jnp.abs(qx) <= half_l) & (r_q <= rho_q)
    on_axis = r_q <= 1.0e-10 * radius

    lat_pt, lat_signed, lat_normal, lat_regular, has_distinct_tie = (
        _screw_lateral_closest_single(
            q, inside, radius, length, wavenumber, modulation, starts
        )
    )
    lat_dist = jnp.abs(lat_signed)

    # Dedicated rim checks at x = -L/2 and x = +L/2
    rim_m_pt, rim_m_d, rim_m_reg, _ = _screw_rim_closest_single(
        q, -half_l, radius, length, wavenumber, modulation, starts
    )
    rim_p_pt, rim_p_d, rim_p_reg, _ = _screw_rim_closest_single(
        q, half_l, radius, length, wavenumber, modulation, starts
    )
    rim_m_signed = jnp.where(inside, -rim_m_d, rim_m_d)
    rim_p_signed = jnp.where(inside, -rim_p_d, rim_p_d)
    rim_m_diff = jnp.where(inside, -(q - rim_m_pt), q - rim_m_pt)
    rim_p_diff = jnp.where(inside, -(q - rim_p_pt), q - rim_p_pt)
    rim_m_normal = _safe_unit_vector(
        rim_m_diff, jnp.asarray([-1.0, 0.0, 0.0], dtype=q.dtype)
    )
    rim_p_normal = _safe_unit_vector(
        rim_p_diff, jnp.asarray([1.0, 0.0, 0.0], dtype=q.dtype)
    )

    # Flat caps at x = -L/2 and x = +L/2 (interior projection)
    rho_m = radius * (1.0 + modulation * jnp.sin(float(starts) * theta_q))
    rho_p = radius * (
        1.0
        + modulation * jnp.sin(float(starts) * (theta_q - wavenumber * length / radius))
    )
    in_cap_m = r_q <= rho_m
    in_cap_p = r_q <= rho_p
    cap_m_pt = jnp.stack((-half_l, qy, qz))
    cap_p_pt = jnp.stack((half_l, qy, qz))
    cap_m_signed = -half_l - qx  # outward normal (-1, 0, 0): (q - p) . (-1, 0, 0)
    cap_p_signed = qx - half_l  # outward normal (+1, 0, 0): (q - p) . (+1, 0, 0)
    big = jnp.asarray(1.0e30, dtype=q.dtype)
    cap_m_d = jnp.where(in_cap_m, jnp.abs(cap_m_signed), big)
    cap_p_d = jnp.where(in_cap_p, jnp.abs(cap_p_signed), big)
    cap_m_normal = jnp.asarray([-1.0, 0.0, 0.0], dtype=q.dtype)
    cap_p_normal = jnp.asarray([1.0, 0.0, 0.0], dtype=q.dtype)

    # Compare the 5 candidates: 0=lat, 1=cap_m, 2=cap_p, 3=rim_m, 4=rim_p
    cand_dists = jnp.stack((lat_dist, cap_m_d, cap_p_d, rim_m_d, rim_p_d))
    cand_signed = jnp.stack(
        (lat_signed, cap_m_signed, cap_p_signed, rim_m_signed, rim_p_signed)
    )
    cand_pts = jnp.stack((lat_pt, cap_m_pt, cap_p_pt, rim_m_pt, rim_p_pt))
    cand_normals = jnp.stack(
        (lat_normal, cap_m_normal, cap_p_normal, rim_m_normal, rim_p_normal)
    )
    cand_entities = jnp.asarray([0, 1, 2, 1, 2], dtype=jnp.int32)

    winner = jnp.argmin(cand_dists)
    best_d = cand_dists[winner]
    best_signed = cand_signed[winner]
    best_pt = cand_pts[winner]
    best_normal = cand_normals[winner]
    best_entity = cand_entities[winner]

    # Check ties between distinct geometric pieces (e.g. cap vs lateral ridge)
    piece_sep = jax.vmap(lambda p: _finite_norm(p - best_pt))(cand_pts)
    piece_tie = jnp.any(
        (piece_sep > _TIE_SEPARATION_TOL * radius)
        & (jnp.abs(cand_dists - best_d) <= _TIE_DISTANCE_TOL * radius)
    )
    on_rim_edge = (jnp.abs(jnp.abs(qx) - half_l) <= 1.0e-10 * length) & (
        jnp.abs(r_q - rho_q) <= 1.0e-10 * radius
    )
    cand_reg = jnp.stack(
        (
            lat_regular & (~on_axis) & (~has_distinct_tie),
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
            rim_m_reg & (rim_m_d > 1.0e-10 * radius),
            rim_p_reg & (rim_p_d > 1.0e-10 * radius),
        )
    )
    deriv_valid = cand_reg[winner] & (~piece_tie) & (~on_rim_edge)
    unique = (~on_axis) & (~has_distinct_tie) & (~piece_tie)
    return best_pt, best_signed, best_normal, best_entity, unique, deriv_valid


def _screw_support_objective_jet(
    x: Array,
    theta: Array,
    direction: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Support dot product F(x, theta) = d . s(x, theta), gradient, and Hessian."""
    rho, rho_x, rho_t, rho_xx, rho_xt, rho_tt = _screw_profile_jet(
        theta, x, radius, length, wavenumber, modulation, starts
    )
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    dx, dy, dz = direction[0], direction[1], direction[2]
    cd = dy * cos_t + dz * sin_t
    sd = -dy * sin_t + dz * cos_t
    val = dx * x + rho * cd
    fx = dx + rho_x * cd
    ft = rho_t * cd + rho * sd
    hxx = rho_xx * cd
    hxt = rho_xt * cd + rho_x * sd
    htt = (rho_tt - rho) * cd + 2.0 * rho_t * sd
    return val, fx, ft, hxx, hxt, htt


def _screw_lateral_support_step(
    x: Array,
    theta: Array,
    direction: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
    x_limit: Array,
) -> tuple[Array, Array]:
    """One trust-region Newton ascent step on the lateral screw surface."""
    val, fx, ft, hxx, hxt, htt = _screw_support_objective_jet(
        x, theta, direction, radius, length, wavenumber, modulation, starts
    )
    inv_r = 1.0 / radius
    # Maximize F => minimize -F with Hessian M = -H
    m00 = -hxx
    m01 = -hxt * inv_r
    m11 = -htt * inv_r * inv_r
    lam_min = _symmetric_2x2_min_eig(m00, m01, m11)
    reg = jnp.maximum(0.0, 1.0e-3 - lam_min)
    a00 = m00 + reg
    a11 = m11 + reg
    det = a00 * a11 - m01 * m01
    safe_det = jnp.where(det > 1.0e-14, det, 1.0)
    g0 = fx
    g1 = ft * inv_r
    dx_free = (a11 * g0 - m01 * g1) / safe_det
    dt_free = ((-m01 * g0 + a00 * g1) / safe_det) * inv_r

    at_low = (x <= -x_limit + 1.0e-12 * length) & (fx <= 0.0)
    at_high = (x >= x_limit - 1.0e-12 * length) & (fx >= 0.0)
    clamped = at_low | at_high
    dt_clamped = ft / jnp.maximum(-htt, 1.0e-3 * radius * radius)
    dx = jnp.where(clamped, 0.0, dx_free)
    dt = jnp.where(clamped, dt_clamped, dt_free)

    dx = jnp.clip(dx, -0.25 * length, 0.25 * length)
    max_dt = math.pi / (2.0 * float(starts))
    dt = jnp.clip(dt, -max_dt, max_dt)

    x_full = jnp.clip(x + dx, -x_limit, x_limit)
    t_full = jnp.mod(theta + dt, _TWO_PI)
    v_full, _, _, _, _, _ = _screw_support_objective_jet(
        x_full, t_full, direction, radius, length, wavenumber, modulation, starts
    )
    x_half = jnp.clip(x + 0.5 * dx, -x_limit, x_limit)
    t_half = jnp.mod(theta + 0.5 * dt, _TWO_PI)
    v_half, _, _, _, _, _ = _screw_support_objective_jet(
        x_half, t_half, direction, radius, length, wavenumber, modulation, starts
    )
    use_full = v_full >= val
    use_half = (~use_full) & (v_half > val)
    x_next = jnp.where(use_full, x_full, jnp.where(use_half, x_half, x))
    t_next = jnp.where(use_full, t_full, jnp.where(use_half, t_half, theta))
    return x_next, t_next


def _screw_rim_support_single(
    direction: Array,
    x_cap: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> tuple[Array, Array]:
    """Exact differentiable support maximizer on a flat cap rim x = x_cap."""
    d_sg = jax.lax.stop_gradient(direction)
    x_sg = jax.lax.stop_gradient(x_cap)
    r_sg = jax.lax.stop_gradient(radius)
    l_sg = jax.lax.stop_gradient(length)
    nu_sg = jax.lax.stop_gradient(wavenumber)
    a_sg = jax.lax.stop_gradient(modulation)

    d_perp = _finite_norm(jnp.stack((direction[1], direction[2])))
    seed_thetas = jnp.linspace(0.0, _TWO_PI, 64, endpoint=False, dtype=direction.dtype)
    seed_v, _, _, _, _, _ = jax.vmap(
        lambda t: _screw_support_objective_jet(
            x_sg, t, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
        )
    )(seed_thetas)
    sector_v = seed_v.reshape((8, 8))
    sector_best = jnp.argmax(sector_v, axis=-1)
    init_thetas = seed_thetas.reshape((8, 8))[jnp.arange(8, dtype=jnp.int32), sector_best]

    def refine_one(t_init: Array) -> Array:
        def body(_iter: int, t: Array) -> Array:
            val, _, ft, _, _, htt = _screw_support_objective_jet(
                x_sg, t, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
            )
            step = jnp.clip(
                ft / jnp.maximum(-htt, 1.0e-3 * r_sg * r_sg),
                -math.pi / (2.0 * float(starts)),
                math.pi / (2.0 * float(starts)),
            )
            t_cand = jnp.mod(t + step, _TWO_PI)
            v_cand, _, _, _, _, _ = _screw_support_objective_jet(
                x_sg, t_cand, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
            )
            return jnp.where(v_cand >= val, t_cand, jnp.mod(t + 0.5 * step, _TWO_PI))

        return jax.lax.fori_loop(0, 6, body, t_init)

    refined = jax.vmap(refine_one)(init_thetas)
    refined_v, _, _, _, _, _ = jax.vmap(
        lambda t: _screw_support_objective_jet(
            x_sg, t, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
        )
    )(refined)
    t0 = jax.lax.stop_gradient(refined[jnp.argmax(refined_v)])

    _, _, ft, _, _, htt = _screw_support_objective_jet(
        x_cap, t0, direction, radius, length, wavenumber, modulation, starts
    )
    concave = (-htt) > 1.0e-7 * radius * radius * jnp.maximum(d_perp, 1.0e-12)
    safe_neg_htt = jnp.where(concave, -htt, jnp.ones_like(htt))
    t1 = t0 + jnp.where(concave, ft / safe_neg_htt, jnp.zeros_like(ft))
    rim_pt = _screw_surface_point(
        t1, x_cap, radius, length, wavenumber, modulation, starts
    )
    cap_center = jnp.stack((x_cap, jnp.zeros_like(x_cap), jnp.zeros_like(x_cap)))
    pt = jnp.where(d_perp > 1.0e-12, rim_pt, cap_center)
    score = jnp.sum(direction * pt)
    return pt, score


def _screw_support_single(
    direction: Array,
    radius: Array,
    length: Array,
    wavenumber: Array,
    modulation: Array,
    starts: int,
) -> Array:
    """Differentiable support point of HelicalScrew in local coordinates."""
    d_norm = _finite_norm(direction)
    d_nonzero = d_norm > 0.0
    safe_d_norm = jnp.where(d_nonzero, d_norm, jnp.ones_like(d_norm))
    unit_d = jnp.where(
        d_nonzero,
        direction / safe_d_norm,
        jnp.asarray([1.0, 0.0, 0.0], dtype=direction.dtype),
    )

    half_l = 0.5 * length
    x_limit = half_l * (1.0 - _SUPPORT_INSIDE)

    d_sg = jax.lax.stop_gradient(unit_d)
    r_sg = jax.lax.stop_gradient(radius)
    l_sg = jax.lax.stop_gradient(length)
    nu_sg = jax.lax.stop_gradient(wavenumber)
    a_sg = jax.lax.stop_gradient(modulation)
    x_lim_sg = jax.lax.stop_gradient(x_limit)

    # Search the favored axial period (length <= min(L, 2 pi R / (n |nu|)))
    wavelength = _TWO_PI * r_sg / (float(starts) * jnp.maximum(jnp.abs(nu_sg), 1.0e-6))
    span = jnp.minimum(2.0 * x_lim_sg, wavelength)
    x_hi = jnp.where(d_sg[0] >= 0.0, x_lim_sg, -x_lim_sg + span)
    x_lo = jnp.where(d_sg[0] >= 0.0, x_lim_sg - span, -x_lim_sg)
    x_grid = jnp.linspace(x_lo, x_hi, 16, dtype=direction.dtype)
    t_grid = jnp.linspace(0.0, _TWO_PI, 32, endpoint=False, dtype=direction.dtype)
    xx = jnp.broadcast_to(x_grid[:, None], (16, 32))
    tt = jnp.broadcast_to(t_grid[None, :], (16, 32))
    grid_v, _, _, _, _, _ = _screw_support_objective_jet(
        xx, tt, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
    )
    sector_v = grid_v.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    sector_x = xx.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    sector_t = tt.reshape((16, 8, 4)).transpose((1, 0, 2)).reshape((8, 64))
    best_idx = jnp.argmax(sector_v, axis=-1)
    idx8 = jnp.arange(8, dtype=jnp.int32)
    seed_x = sector_x[idx8, best_idx]
    seed_t = sector_t[idx8, best_idx]

    # 4 stop-gradient trust-region Newton ascent steps
    def refine_seed(xi: Array, ti: Array) -> tuple[Array, Array]:
        def body(_iter: int, state: tuple[Array, Array]) -> tuple[Array, Array]:
            return _screw_lateral_support_step(
                state[0],
                state[1],
                d_sg,
                r_sg,
                l_sg,
                nu_sg,
                a_sg,
                starts,
                x_lim_sg,
            )

        return jax.lax.fori_loop(0, 4, body, (xi, ti))

    ref_x, ref_t = jax.vmap(refine_seed)(seed_x, seed_t)
    ref_v, _, _, _, _, _ = _screw_support_objective_jet(
        ref_x, ref_t, d_sg, r_sg, l_sg, nu_sg, a_sg, starts
    )
    win_seed = jnp.argmax(ref_v)
    x0 = jax.lax.stop_gradient(ref_x[win_seed])
    t0 = jax.lax.stop_gradient(ref_t[win_seed])

    # 1 flowing-gradient trust-region Newton step on lateral surface
    _, fx, ft, hxx, hxt, htt = _screw_support_objective_jet(
        x0, t0, unit_d, radius, length, wavenumber, modulation, starts
    )
    inv_r = 1.0 / radius
    m00 = -hxx
    m01 = -hxt * inv_r
    m11 = -htt * inv_r * inv_r
    lam_min = _symmetric_2x2_min_eig(m00, m01, m11)
    det = m00 * m11 - m01 * m01
    interior = jnp.abs(x0) < x_lim_sg * (1.0 - 1.0e-7)
    strictly_concave = (lam_min > 1.0e-7) & (det > 1.0e-14)
    safe_det = jnp.where(strictly_concave, det, jnp.ones_like(det))
    g0 = fx
    g1 = ft * inv_r
    dx_1 = jnp.where(
        interior & strictly_concave,
        (m11 * g0 - m01 * g1) / safe_det,
        jnp.zeros_like(g0),
    )
    dt_1 = jnp.where(
        interior & strictly_concave,
        ((-m01 * g0 + m00 * g1) / safe_det) * inv_r,
        jnp.zeros_like(g1),
    )
    x_lat = jnp.clip(x0 + dx_1, -x_limit, x_limit)
    t_lat = t0 + dt_1
    lat_pt = _screw_surface_point(
        t_lat, x_lat, radius, length, wavenumber, modulation, starts
    )
    lat_score = jnp.sum(unit_d * lat_pt)

    # Compare against exact flat cap rim maxima at x = -L/2 and x = +L/2
    minus_pt, minus_score = _screw_rim_support_single(
        unit_d, -half_l, radius, length, wavenumber, modulation, starts
    )
    plus_pt, plus_score = _screw_rim_support_single(
        unit_d, half_l, radius, length, wavenumber, modulation, starts
    )
    pts = jnp.stack((lat_pt, minus_pt, plus_pt))
    scores = jnp.stack((lat_score, minus_score, plus_score))
    return pts[jnp.argmax(scores)]


@final
class _HelicalScrewBoundaryMap(AbstractBoundaryMap):
    """3-chart boundary atlas for HelicalScrew: lateral (0), minus cap (1), plus cap (2)."""

    center: Array
    rotation: Array
    radius: Array
    length: Array
    wavenumber: Array
    modulation: Array
    starts: int = eqx.field(static=True)

    def __init__(
        self,
        center: Array,
        rotation: Array,
        radius: Array,
        length: Array,
        wavenumber: Array,
        modulation: Array,
        *,
        starts: int,
    ) -> None:
        self.center = center
        self.rotation = rotation
        self.radius = radius
        self.length = length
        self.wavenumber = wavenumber
        self.modulation = modulation
        self.starts = starts

    @property
    def num_charts(self) -> int:
        return 3

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        u = reference[..., 0]
        v = reference[..., 1]
        half_l = 0.5 * self.length

        # Chart 0: lateral (u -> x in [-L/2, L/2], v -> theta in [0, 2pi])
        x_lat = (u - 0.5) * self.length
        theta_lat = _TWO_PI * v
        lat_local = _screw_surface_point(
            theta_lat,
            x_lat,
            self.radius,
            self.length,
            self.wavenumber,
            self.modulation,
            self.starts,
        )

        # Charts 1, 2: flat caps (u -> theta in [0, 2pi], v -> (r / rho_rim)^2)
        theta_cap = _TWO_PI * u
        s_rad = _safe_sqrt_nonnegative(v)
        n_f = float(self.starts)
        rho_minus = self.radius * (1.0 + self.modulation * jnp.sin(n_f * theta_cap))
        rho_plus = self.radius * (
            1.0
            + self.modulation
            * jnp.sin(n_f * (theta_cap - (self.wavenumber / self.radius) * self.length))
        )
        r_m = s_rad * rho_minus
        r_p = s_rad * rho_plus
        cos_c = jnp.cos(theta_cap)
        sin_c = jnp.sin(theta_cap)
        minus_local = jnp.stack(
            (jnp.full_like(r_m, -half_l), r_m * cos_c, r_m * sin_c), axis=-1
        )
        plus_local = jnp.stack(
            (jnp.full_like(r_p, half_l), r_p * cos_c, r_p * sin_c), axis=-1
        )

        local = jnp.where((chart_indices == 0)[..., None], lat_local, minus_local)
        local = jnp.where((chart_indices == 2)[..., None], plus_local, local)
        return _local_to_world(local, self.center, self.rotation)

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        u = reference[..., 0]
        v = reference[..., 1]
        x_lat = (u - 0.5) * self.length
        theta_lat = _TWO_PI * v
        rho, rho_x, rho_t, _, _, _ = _screw_profile_jet(
            theta_lat,
            x_lat,
            self.radius,
            self.length,
            self.wavenumber,
            self.modulation,
            self.starts,
        )
        j_lat = (
            _TWO_PI
            * self.length
            * jnp.sqrt(rho * rho * (1.0 + rho_x * rho_x) + rho_t * rho_t)
        )
        theta_cap = _TWO_PI * u
        n_f = float(self.starts)
        rho_minus = self.radius * (1.0 + self.modulation * jnp.sin(n_f * theta_cap))
        rho_plus = self.radius * (
            1.0
            + self.modulation
            * jnp.sin(n_f * (theta_cap - (self.wavenumber / self.radius) * self.length))
        )
        j_minus = jnp.pi * rho_minus * rho_minus
        j_plus = jnp.pi * rho_plus * rho_plus
        val = jnp.where(chart_indices == 0, j_lat, j_minus)
        return jnp.where(chart_indices == 2, j_plus, val)


@final
class HelicalScrew(GeometrySource):
    """Multi-start sinusoidal helical screw (de Jongh et al. 2025 Eq. 1).

    In the local frame with axis along local ``x`` in ``[-length/2, +length/2]``:
    ``rho(theta, x) = R * (1 + alpha * sin(n * (theta - (nu / R) * (x + L / 2))))``
    closed by flat end caps at ``x = ±length/2``, rotated by unit scalar-first
    quaternion ``orientation`` and translated to ``center``.
    """

    radius: Array
    length: Array
    normalized_wavenumber: Array
    modulation: Array
    center: Array
    orientation: Array
    starts: HelicalScrewStarts = eqx.field(static=True)
    feature_id: str = eqx.field(static=True)

    def __init__(
        self,
        radius: ArrayLike,
        length: ArrayLike,
        normalized_wavenumber: ArrayLike,
        modulation: ArrayLike,
        starts: int,
        *,
        center: ConvertibleToArray = (0.0, 0.0, 0.0),
        orientation: ConvertibleToArray = (1.0, 0.0, 0.0, 0.0),
        feature_id: str | None = None,
    ) -> None:
        if isinstance(starts, bool):
            raise TypeError("starts must be an integer in (2, 3, 4), not bool.")
        starts_ = parse(starts, HelicalScrewStarts, "starts")
        radius_ = _validate_positive_scalar(radius, name="radius")
        length_ = _validate_positive_scalar(length, name="length")
        wavenumber_ = _validate_finite_scalar(
            normalized_wavenumber, name="normalized_wavenumber"
        )
        if abs(float(wavenumber_)) > 4.0:
            raise ValueError("normalized_wavenumber must satisfy |nu| <= 4.0.")
        modulation_ = _validate_positive_scalar(modulation, name="modulation")
        if float(modulation_) > 0.5:
            raise ValueError("modulation must satisfy 0 < modulation <= 0.5.")
        self.radius = radius_
        self.length = length_
        self.normalized_wavenumber = wavenumber_
        self.modulation = modulation_
        self.center = _validate_vector(center, 3, name="center")
        self.orientation = _validate_quaternion(orientation, name="orientation")
        self.starts = starts_
        self.feature_id = _feature_id(feature_id, "helical-screw")

    def _compile(self, context: _ParameterCollector, /) -> GeometryKernel:
        radius = context.bind(
            ParameterId(self.feature_id, "radius"),
            self.radius,
            role="length",
            physical_scale=float(self.radius),
            bounds=(0.0, None),
        )
        length = context.bind(
            ParameterId(self.feature_id, "length"),
            self.length,
            role="length",
            physical_scale=float(self.length),
            bounds=(0.0, None),
        )
        wavenumber = context.bind(
            ParameterId(self.feature_id, "normalized_wavenumber"),
            self.normalized_wavenumber,
            role="shape",
            bounds=(-4.0, 4.0),
        )
        modulation = context.bind(
            ParameterId(self.feature_id, "modulation"),
            self.modulation,
            role="shape",
            bounds=(0.0, 0.5),
        )
        center = context.bind(
            ParameterId(self.feature_id, "center"),
            self.center,
            role="position",
        )
        orientation = context.bind(
            ParameterId(self.feature_id, "orientation"),
            self.orientation,
            role="orientation",
        )
        return _HelicalScrewKernel(
            radius,
            length,
            wavenumber,
            modulation,
            center,
            orientation,
            starts=self.starts,
            source_id=self.feature_id,
        )


@final
class _HelicalScrewKernel(GeometryKernel):
    radius: ParameterBinding = eqx.field(static=True)
    length: ParameterBinding = eqx.field(static=True)
    normalized_wavenumber: ParameterBinding = eqx.field(static=True)
    modulation: ParameterBinding = eqx.field(static=True)
    center: ParameterBinding = eqx.field(static=True)
    orientation: ParameterBinding = eqx.field(static=True)
    starts: HelicalScrewStarts = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        radius: ParameterBinding,
        length: ParameterBinding,
        normalized_wavenumber: ParameterBinding,
        modulation: ParameterBinding,
        center: ParameterBinding,
        orientation: ParameterBinding,
        *,
        starts: HelicalScrewStarts,
        source_id: str,
    ) -> None:
        self.radius = radius
        self.length = length
        self.normalized_wavenumber = normalized_wavenumber
        self.modulation = modulation
        self.center = center
        self.orientation = orientation
        self.starts = starts
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def intrinsic_dimension(self) -> int:
        return 3

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return _HELICAL_SCREW_CAPABILITIES

    @property
    def field_certificate(self) -> FieldCertificate:
        return exact_signed_distance_certificate(smooth=False)

    def _parameters(
        self, state: DesignState
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        orientation = self.orientation.read(state)
        rotation = quaternion_rotation_matrix(orientation)
        return (
            self.radius.read(state),
            self.length.read(state),
            self.normalized_wavenumber.read(state),
            self.modulation.read(state),
            self.center.read(state),
            rotation,
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        radius = self.radius.read(state)
        length = self.length.read(state)
        wavenumber = self.normalized_wavenumber.read(state)
        modulation = self.modulation.read(state)
        center = self.center.read(state)
        orientation = self.orientation.read(state)
        q_norm = _finite_norm(orientation)
        margins = jnp.stack(
            (
                radius,
                length,
                modulation,
                0.5 - modulation,
                4.0 - jnp.abs(wavenumber),
                q_norm,
            )
        )
        finite = (
            jnp.all(jnp.isfinite(margins))
            & jnp.all(jnp.isfinite(center))
            & jnp.all(jnp.isfinite(orientation))
        )
        satisfied = (
            (radius > 0.0)
            & (length > 0.0)
            & (modulation > 0.0)
            & (modulation <= 0.5)
            & (jnp.abs(wavenumber) <= 4.0)
            & (q_norm > 0.0)
        )
        return GeometryValidityEvidence(
            finite=finite,
            conditions_satisfied=satisfied,
            resolved=True,
            margins=margins,
            margin_names=(
                "radius_positive",
                "length_positive",
                "modulation_positive",
                "modulation_upper",
                "wavenumber_bound",
                "orientation_norm_positive",
            ),
            contract_id="helical_screw_geometry",
        )

    def _query_batch(
        self, state: DesignState, points: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        points_ = _check_points(points, 3)
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        leading = points_.shape[:-1]
        local = _world_to_local(points_, center, rotation).reshape((-1, 3))
        closest_l, signed_d, normal_l, entity, unique, deriv_valid = jax.vmap(
            lambda q: _screw_closest_point_single(
                q, radius, length, wavenumber, modulation, self.starts
            )
        )(local)
        closest_w = _local_to_world(closest_l, center, rotation).reshape((*leading, 3))
        normal_w = (normal_l @ rotation.T).reshape((*leading, 3))
        signed_d = signed_d.reshape(leading)
        entity = entity.reshape(leading)
        unique = unique.reshape(leading)
        deriv_valid = deriv_valid.reshape(leading)
        return closest_w, signed_d, normal_w, entity, unique, deriv_valid

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        points_ = _check_points(points, 3)
        _, signed_d, _, _, _, deriv_valid = self._query_batch(state, points_)
        return guard_derivative_validity(
            signed_d,
            deriv_valid,
            dependencies=(points_, state),
            failure="status",
            message="HelicalScrew signed distance derivative is singular on focal set or seam.",
        )

    def contains(self, state: DesignState, points: Array, /) -> Array:
        points_ = _check_points(points, 3)
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        local = _world_to_local(points_, center, rotation)
        qx = local[..., 0]
        qy = local[..., 1]
        qz = local[..., 2]
        r_q = _finite_norm(jnp.stack((qy, qz), axis=-1))
        theta_q = jnp.arctan2(qz, qy)
        phi_q = float(self.starts) * (
            theta_q - (wavenumber / radius) * (qx + 0.5 * length)
        )
        rho_q = radius * (1.0 + modulation * jnp.sin(phi_q))
        return (jnp.abs(qx) <= 0.5 * length) & (r_q <= rho_q)

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        _, _, normal_w, _, _, _ = self._query_batch(state, points)
        return normal_w

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        points_ = _check_points(points, 3)
        closest_w, signed_d, normal_w, entity, unique, deriv_valid = self._query_batch(
            state, points_
        )
        radius, _, _, _, _, _ = self._parameters(state)
        margin = jnp.where(
            deriv_valid,
            jnp.maximum(radius * 0.1, jnp.abs(signed_d)),
            jnp.zeros_like(signed_d),
        )
        return ClosestPointResult(
            closest_point=closest_w,
            normal_coordinate=signed_d,
            oriented_normal=normal_w,
            source_entity_id=entity,
            unique=unique,
            regular=deriv_valid,
            margin=margin,
            normal_coordinate_valid=deriv_valid,
            represented_geometry_id=self.source_id,
            physical_geometry_id=self.source_id,
            exact_to_physical=True,
        )

    def support_map(self, state: DesignState, directions: Array, /) -> Array:
        directions_ = _check_points(directions, 3)
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        leading = directions_.shape[:-1]
        local_dirs = (directions_ @ rotation).reshape((-1, 3))
        local_support = jax.vmap(
            lambda d: _screw_support_single(
                d, radius, length, wavenumber, modulation, self.starts
            )
        )(local_dirs)
        return _local_to_world(local_support, center, rotation).reshape((*leading, 3))

    def bounds(self, state: DesignState, /) -> Array:
        radius, length, _, modulation, center, rotation = self._parameters(state)
        r_max = radius * (1.0 + modulation)
        half_ext = jnp.stack((0.5 * length, r_max, r_max))
        extent = jnp.abs(rotation) @ half_ext
        return jnp.stack((center - extent, center + extent))

    def measure(self, state: DesignState, /) -> Array:
        radius, length, _, modulation, _, _ = self._parameters(state)
        return jnp.pi * radius * radius * length * (1.0 + 0.5 * modulation * modulation)

    def boundary_measure(self, state: DesignState, /) -> Array:
        radius, length, wavenumber, modulation, _, _ = self._parameters(state)
        phi = jnp.linspace(
            0.0, _TWO_PI, _SCREW_AREA_SAMPLES, endpoint=False, dtype=radius.dtype
        )
        n_f = float(self.starts)
        rho = radius * (1.0 + modulation * jnp.sin(phi))
        rho_x = -n_f * modulation * wavenumber * jnp.cos(phi)
        rho_t = n_f * modulation * radius * jnp.cos(phi)
        integrand = jnp.sqrt(rho * rho * (1.0 + rho_x * rho_x) + rho_t * rho_t)
        lateral = length * (_TWO_PI / _SCREW_AREA_SAMPLES) * jnp.sum(integrand)
        caps = 2.0 * jnp.pi * radius * radius * (1.0 + 0.5 * modulation * modulation)
        return lateral + caps

    def mass_properties(self, state: DesignState, /) -> GeometryMassProperties:
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        a2 = modulation * modulation
        a4 = a2 * a2
        volume = jnp.pi * radius * radius * length * (1.0 + 0.5 * a2)
        i_xx = 0.5 * jnp.pi * (radius**4) * length * (1.0 + 3.0 * a2 + 0.375 * a4)
        i_trans = 0.5 * i_xx + (volume * length * length) / 12.0
        zero = jnp.zeros_like(i_xx)

        if self.starts == 2:
            # Exact harmonic-2 cross-section inertia coupling for 2-start screws
            half_twist = (wavenumber * length) / radius
            sinc_factor = jnp.sinc(half_twist / jnp.pi)
            c2 = length * sinc_factor * jnp.cos(half_twist)
            s2 = length * sinc_factor * jnp.sin(half_twist)
            d2 = (jnp.pi / 8.0) * (radius**4) * modulation * (4.0 + 3.0 * a2)
            i_yy = i_trans + d2 * s2
            i_zz = i_trans - d2 * s2
            i_yz = -d2 * c2
        else:
            i_yy = i_trans
            i_zz = i_trans
            i_yz = zero

        i_local = jnp.asarray(
            (
                (i_xx, zero, zero),
                (zero, i_yy, i_yz),
                (zero, i_yz, i_zz),
            ),
            dtype=radius.dtype,
        )
        inertia = rotation @ i_local @ rotation.T
        inertia = 0.5 * (inertia + inertia.T)
        return GeometryMassProperties(volume, center, inertia)

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        del plan
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        count = int(num_points)
        k_x, k_phi, k_lobe, k_r = jr.split(key, 4)
        x = (jr.uniform(k_x, (count,), dtype=radius.dtype) - 0.5) * length
        # Exact CDF inversion on phi in [0, 2pi] with density proportional to (1 + alpha sin phi)^2
        phi_grid = jnp.linspace(0.0, _TWO_PI, 257, dtype=radius.dtype)
        cdf = (
            (1.0 + 0.5 * modulation * modulation) * phi_grid
            - 2.0 * modulation * (jnp.cos(phi_grid) - 1.0)
            - 0.25 * modulation * modulation * jnp.sin(2.0 * phi_grid)
        )
        targets = jr.uniform(k_phi, (count,), dtype=radius.dtype) * cdf[-1]
        phi = linear_interpolate(cdf, phi_grid, targets).values
        lobe = jr.randint(k_lobe, (count,), 0, self.starts)
        theta = jnp.mod(
            (phi + _TWO_PI * lobe.astype(radius.dtype)) / float(self.starts)
            + (wavenumber / radius) * (x + 0.5 * length),
            _TWO_PI,
        )
        rho = radius * (1.0 + modulation * jnp.sin(phi))
        r = rho * jnp.sqrt(jr.uniform(k_r, (count,), dtype=radius.dtype))
        local = jnp.stack((x, r * jnp.cos(theta), r * jnp.sin(theta)), axis=-1)
        return complete_sampling_result(_local_to_world(local, center, rotation))

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> SamplingResult:
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        count = int(num_points)
        k_chart, k_u, k_v, k_lobe = jr.split(key, 4)
        phi_grid = jnp.linspace(0.0, _TWO_PI, 257, dtype=radius.dtype)
        n_f = float(self.starts)
        rho = radius * (1.0 + modulation * jnp.sin(phi_grid))
        rho_x = -n_f * modulation * wavenumber * jnp.cos(phi_grid)
        rho_t = n_f * modulation * radius * jnp.cos(phi_grid)
        speed = jnp.sqrt(rho * rho * (1.0 + rho_x * rho_x) + rho_t * rho_t)
        dphi = phi_grid[1] - phi_grid[0]
        cdf_lat = jnp.concatenate(
            (
                jnp.zeros((1,), dtype=radius.dtype),
                jnp.cumsum(0.5 * (speed[1:] + speed[:-1]) * dphi),
            )
        )
        a_lat = length * cdf_lat[-1]
        a_cap = jnp.pi * radius * radius * (1.0 + 0.5 * modulation * modulation)
        areas = jnp.stack((a_lat, a_cap, a_cap))
        charts = jr.choice(k_chart, 3, (count,), p=areas / jnp.sum(areas)).astype(
            jnp.int32
        )
        u_raw = jr.uniform(k_u, (count,), dtype=radius.dtype)
        v_raw = jr.uniform(k_v, (count,), dtype=radius.dtype)
        lobe_shift = _TWO_PI * jr.randint(k_lobe, (count,), 0, self.starts).astype(
            radius.dtype
        )

        # Lateral samples
        x_lat = (u_raw - 0.5) * length
        phi_lat = linear_interpolate(cdf_lat, phi_grid, v_raw * cdf_lat[-1]).values
        theta_lat = jnp.mod(
            (phi_lat + lobe_shift) / n_f + (wavenumber / radius) * (x_lat + 0.5 * length),
            _TWO_PI,
        )
        lat_local = _screw_surface_point(
            theta_lat, x_lat, radius, length, wavenumber, modulation, self.starts
        )

        # Cap samples with CDF inversion for (1 + alpha sin phi)^2
        cdf_cap = (
            (1.0 + 0.5 * modulation * modulation) * phi_grid
            - 2.0 * modulation * (jnp.cos(phi_grid) - 1.0)
            - 0.25 * modulation * modulation * jnp.sin(2.0 * phi_grid)
        )
        phi_cap = linear_interpolate(cdf_cap, phi_grid, u_raw * cdf_cap[-1]).values
        s_rad = jnp.sqrt(v_raw)
        rho_cap = radius * (1.0 + modulation * jnp.sin(phi_cap))
        r_cap = s_rad * rho_cap
        theta_m = jnp.mod((phi_cap + lobe_shift) / n_f, _TWO_PI)
        theta_p = jnp.mod(
            (phi_cap + lobe_shift) / n_f + (wavenumber / radius) * length, _TWO_PI
        )
        half_l = 0.5 * length
        minus_local = jnp.stack(
            (
                jnp.full_like(r_cap, -half_l),
                r_cap * jnp.cos(theta_m),
                r_cap * jnp.sin(theta_m),
            ),
            axis=-1,
        )
        plus_local = jnp.stack(
            (
                jnp.full_like(r_cap, half_l),
                r_cap * jnp.cos(theta_p),
                r_cap * jnp.sin(theta_p),
            ),
            axis=-1,
        )
        local = jnp.where((charts == 0)[:, None], lat_local, minus_local)
        local = jnp.where((charts == 2)[:, None], plus_local, local)
        return complete_sampling_result(_local_to_world(local, center, rotation))

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        radius, length, wavenumber, modulation, center, rotation = self._parameters(state)
        return BoundaryAtlas(
            _HelicalScrewBoundaryMap(
                center,
                rotation,
                radius,
                length,
                wavenumber,
                modulation,
                starts=self.starts,
            ),
            physical_tags=("lateral", "minus_cap", "plus_cap"),
            orientation=jnp.asarray([-1.0, 1.0, -1.0], dtype=jnp.float64),
            source_entity_ids=jnp.arange(3, dtype=jnp.int32),
            source_id=self.source_id,
        )


# ---------------------------------------------------------------------------
# 3. HelicalFilament
# ---------------------------------------------------------------------------

_FILAMENT_CAPABILITIES = frozenset(
    {
        GeometryCapability.REGION_QUERY,
        GeometryCapability.SIGNED_DISTANCE,
        GeometryCapability.CLOSEST_POINT,
        GeometryCapability.BOUNDARY_NORMAL,
        GeometryCapability.INTERIOR_MEASURE,
        GeometryCapability.BOUNDARY_MEASURE,
        GeometryCapability.MASS_PROPERTIES,
        GeometryCapability.INTERIOR_SAMPLING,
        GeometryCapability.BOUNDARY_SAMPLING,
        GeometryCapability.BOUNDARY_ATLAS,
    }
)


def _helix_frame_local(
    phi: Array,
    helix_radius: Array,
    pitch: Array,
    handedness: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Local centerline position, Frenet frame (T, N, B), speed v, and curvature kappa."""
    h = float(handedness)
    b = pitch / _TWO_PI
    speed = jnp.sqrt(helix_radius * helix_radius + b * b)
    kappa = helix_radius / (speed * speed)
    angle = h * phi
    cos_a = jnp.cos(angle)
    sin_a = jnp.sin(angle)
    pos = jnp.stack((helix_radius * cos_a, helix_radius * sin_a, b * phi), axis=-1)
    tangent = jnp.stack(
        (
            -h * helix_radius * sin_a / speed,
            h * helix_radius * cos_a / speed,
            jnp.full_like(phi, b / speed),
        ),
        axis=-1,
    )
    normal = jnp.stack((-cos_a, -sin_a, jnp.zeros_like(phi)), axis=-1)
    binormal = jnp.stack(
        (
            (b / speed) * sin_a,
            -(b / speed) * cos_a,
            jnp.full_like(phi, h * helix_radius / speed),
        ),
        axis=-1,
    )
    return pos, tangent, normal, binormal, speed, kappa


def _helix_closest_phi_single(
    q: Array,
    helix_radius: Array,
    pitch: Array,
    turns: Array,
    handedness: int,
) -> tuple[Array, Array, Array]:
    """Closest centerline parameter phi in [-pi*turns, pi*turns] via multi-seed Newton."""
    h = float(handedness)
    b = pitch / _TWO_PI
    half_phi = jnp.pi * turns

    q_sg = jax.lax.stop_gradient(q)
    rh_sg = jax.lax.stop_gradient(helix_radius)
    b_sg = jax.lax.stop_gradient(b)
    hp_sg = jax.lax.stop_gradient(half_phi)
    v2_sg = rh_sg * rh_sg + b_sg * b_sg

    def energy_jet(
        phi: Array, qv: Array, rh: Array, bv: Array
    ) -> tuple[Array, Array, Array]:
        ang = h * phi
        c = jnp.stack((rh * jnp.cos(ang), rh * jnp.sin(ang), bv * phi))
        c1 = jnp.stack((-h * rh * jnp.sin(ang), h * rh * jnp.cos(ang), bv))
        c2 = jnp.stack((-rh * jnp.cos(ang), -rh * jnp.sin(ang), jnp.zeros_like(bv)))
        diff = qv - c
        e = 0.5 * jnp.sum(diff * diff)
        g = -jnp.sum(diff * c1)
        hess = jnp.sum(c1 * c1) - jnp.sum(diff * c2)
        return e, g, hess

    phi_global = jnp.linspace(-hp_sg, hp_sg, 64, dtype=q.dtype)
    phi_z = jnp.clip(q_sg[2] / jnp.maximum(b_sg, 1.0e-12), -hp_sg, hp_sg)
    phi_local = jnp.clip(
        phi_z + jnp.linspace(-3.0 * math.pi, 3.0 * math.pi, 32, dtype=q.dtype),
        -hp_sg,
        hp_sg,
    )
    seeds = jnp.concatenate((phi_global, phi_local))  # (96,)
    seed_e, _, _ = jax.vmap(lambda p: energy_jet(p, q_sg, rh_sg, b_sg))(seeds)
    blocks = seed_e.reshape((6, 16))
    best_in_block = jnp.argmin(blocks, axis=-1)
    init_phis = seeds.reshape((6, 16))[jnp.arange(6, dtype=jnp.int32), best_in_block]

    def refine_one(phi_init: Array) -> Array:
        def body(_iter: int, phi: Array) -> Array:
            e, g, hess = energy_jet(phi, q_sg, rh_sg, b_sg)
            step = jnp.clip(
                -g / jnp.maximum(hess, 0.1 * v2_sg), -0.5 * math.pi, 0.5 * math.pi
            )
            p_full = jnp.clip(phi + step, -hp_sg, hp_sg)
            e_full, _, _ = energy_jet(p_full, q_sg, rh_sg, b_sg)
            p_half = jnp.clip(phi + 0.5 * step, -hp_sg, hp_sg)
            e_half, _, _ = energy_jet(p_half, q_sg, rh_sg, b_sg)
            return jnp.where(e_full <= e, p_full, jnp.where(e_half < e, p_half, phi))

        return jax.lax.fori_loop(0, 8, body, phi_init)

    refined = jax.vmap(refine_one)(init_phis)
    ref_e, _, _ = jax.vmap(lambda p: energy_jet(p, q_sg, rh_sg, b_sg))(refined)
    best_idx = jnp.argmin(ref_e)
    phi0 = jax.lax.stop_gradient(refined[best_idx])

    # Flowing-gradient 1-step Newton (endpoint-aware)
    _, g, hess = energy_jet(phi0, q, helix_radius, b)
    v2 = helix_radius * helix_radius + b * b
    interior = jnp.abs(phi0) < hp_sg * (1.0 - 1.0e-9)
    regular = (hess / v2) > _FOCAL_EIGENVALUE_TOL
    safe_hess = jnp.where(regular, hess, jnp.ones_like(hess))
    step = jnp.where(interior & regular, -g / safe_hess, jnp.zeros_like(g))
    clamped_end = jnp.where(phi0 >= 0.0, half_phi, -half_phi)
    phi1 = jnp.where(interior, phi0 + step, clamped_end)
    return phi1, interior, regular


def _filament_closest_single(
    q: Array,
    helix_radius: Array,
    pitch: Array,
    turns: Array,
    wire_radius: Array,
    handedness: int,
    cap_kind: FilamentCapKind,
) -> tuple[Array, Array, Array, Array, Array]:
    """Closest point on HelicalFilament in local coordinates.

    Returns ``(closest, signed_distance, normal, entity_id, unique)``.
    """
    phi, interior, regular = _helix_closest_phi_single(
        q, helix_radius, pitch, turns, handedness
    )
    c_pt, t_vec, n_vec, _, _, _ = _helix_frame_local(phi, helix_radius, pitch, handedness)
    diff = q - c_pt
    dist_cl = _finite_norm(diff)
    tol = 64.0 * jnp.finfo(q.dtype).eps * jnp.maximum(jnp.max(jnp.abs(q)), 1.0)
    radial_unit = _safe_unit_vector(diff, n_vec)

    match cap_kind:
        case "hemisphere":
            signed_d = dist_cl - wire_radius
            closest = c_pt + wire_radius * radial_unit
            entity = jnp.where(
                interior,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.where(
                    phi < 0.0,
                    jnp.asarray(1, dtype=jnp.int32),
                    jnp.asarray(2, dtype=jnp.int32),
                ),
            )
            unique = (dist_cl > tol) & regular
            return closest, signed_d, radial_unit, entity, unique
        case "flat":
            half_phi = jnp.pi * turns
            c_m, t_m, n_m, _, _, _ = _helix_frame_local(
                -half_phi, helix_radius, pitch, handedness
            )
            c_p, t_p, n_p, _, _, _ = _helix_frame_local(
                half_phi, helix_radius, pitch, handedness
            )

            # End cap projection helper for outward normal e_out
            def cap_proj(
                c_end: Array, e_out: Array, fallback_r: Array
            ) -> tuple[Array, Array, Array, Array]:
                delta = q - c_end
                axial = jnp.sum(delta * e_out)
                perp_v = delta - axial * e_out
                r_end = _finite_norm(perp_v)
                r_unit = _safe_unit_vector(perp_v, fallback_r)
                r_clamped = jnp.minimum(r_end, wire_radius)
                cap_pt = c_end + r_clamped * r_unit
                out_radial = jnp.maximum(r_end - wire_radius, 0.0)
                disk_d = _finite_norm(jnp.stack((axial, out_radial)))
                cap_n = jnp.where(
                    r_end <= wire_radius,
                    e_out,
                    _safe_unit_vector(q - cap_pt, e_out),
                )
                return cap_pt, disk_d, cap_n, axial

            cap_m_pt, cap_m_d, cap_m_n, ax_m = cap_proj(c_m, -t_m, n_m)
            cap_p_pt, cap_p_d, cap_p_n, ax_p = cap_proj(c_p, t_p, n_p)

            in_end_m = (ax_m <= 0.0) & (
                _finite_norm(q - c_m - ax_m * (-t_m)) <= wire_radius
            )
            in_end_p = (ax_p <= 0.0) & (_finite_norm(q - c_p - ax_p * t_p) <= wire_radius)
            inside = jnp.where(
                interior,
                dist_cl <= wire_radius,
                jnp.where(phi < 0.0, in_end_m, in_end_p),
            )

            lat_pt = c_pt + wire_radius * radial_unit
            lat_d = jnp.where(
                interior,
                jnp.abs(dist_cl - wire_radius),
                jnp.asarray(1.0e30, dtype=q.dtype),
            )
            cand_d = jnp.stack((lat_d, cap_m_d, cap_p_d))
            cand_pt = jnp.stack((lat_pt, cap_m_pt, cap_p_pt))
            cand_n = jnp.stack((radial_unit, cap_m_n, cap_p_n))
            winner = jnp.argmin(cand_d)
            best_d = cand_d[winner]
            signed_d = jnp.where(inside, -best_d, best_d)
            unique = (dist_cl > tol) & regular
            return (
                cand_pt[winner],
                signed_d,
                cand_n[winner],
                winner.astype(jnp.int32),
                unique,
            )
        case _:
            assert_never(cap_kind)


@final
class _HelicalFilamentBoundaryMap(AbstractBoundaryMap):
    """3-chart boundary atlas for HelicalFilament: tube (0), start_cap (1), end_cap (2)."""

    center: Array
    rotation: Array
    helix_radius: Array
    pitch: Array
    turns: Array
    wire_radius: Array
    handedness: int = eqx.field(static=True)
    cap_kind: FilamentCapKind = eqx.field(static=True)

    def __init__(
        self,
        center: Array,
        rotation: Array,
        helix_radius: Array,
        pitch: Array,
        turns: Array,
        wire_radius: Array,
        *,
        handedness: int,
        cap_kind: FilamentCapKind,
    ) -> None:
        self.center = center
        self.rotation = rotation
        self.helix_radius = helix_radius
        self.pitch = pitch
        self.turns = turns
        self.wire_radius = wire_radius
        self.handedness = handedness
        self.cap_kind = cap_kind

    @property
    def num_charts(self) -> int:
        return 3

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        u = reference[..., 0]
        v = reference[..., 1]
        total_phi = _TWO_PI * self.turns
        half_phi = 0.5 * total_phi

        # Chart 0: tubular surface
        phi_t = (u - 0.5) * total_phi
        theta_t = _TWO_PI * v
        c_t, _, n_t, b_t, _, _ = _helix_frame_local(
            phi_t, self.helix_radius, self.pitch, self.handedness
        )
        tube_local = c_t + self.wire_radius * (
            jnp.cos(theta_t)[..., None] * n_t + jnp.sin(theta_t)[..., None] * b_t
        )

        # Charts 1 and 2: start and end caps
        c_m, t_m, n_m, b_m, _, _ = _helix_frame_local(
            -half_phi, self.helix_radius, self.pitch, self.handedness
        )
        c_p, t_p, n_p, b_p, _, _ = _helix_frame_local(
            half_phi, self.helix_radius, self.pitch, self.handedness
        )
        shape = (*u.shape, 3)
        c_m_b = jnp.broadcast_to(c_m, shape)
        t_m_b = jnp.broadcast_to(t_m, shape)
        n_m_b = jnp.broadcast_to(n_m, shape)
        b_m_b = jnp.broadcast_to(b_m, shape)
        c_p_b = jnp.broadcast_to(c_p, shape)
        t_p_b = jnp.broadcast_to(t_p, shape)
        n_p_b = jnp.broadcast_to(n_p, shape)
        b_p_b = jnp.broadcast_to(b_p, shape)

        theta_c = _TWO_PI * u
        cos_c = jnp.cos(theta_c)[..., None]
        sin_c = jnp.sin(theta_c)[..., None]
        rad_m = cos_c * n_m_b + sin_c * b_m_b
        rad_p = cos_c * n_p_b + sin_c * b_p_b

        match self.cap_kind:
            case "hemisphere":
                sin_colat = _safe_sqrt_nonnegative(1.0 - v * v)[..., None]
                start_local = c_m_b + self.wire_radius * (
                    sin_colat * rad_m - v[..., None] * t_m_b
                )
                end_local = c_p_b + self.wire_radius * (
                    sin_colat * rad_p + v[..., None] * t_p_b
                )
            case "flat":
                r_disk = self.wire_radius * _safe_sqrt_nonnegative(v)[..., None]
                start_local = c_m_b + r_disk * rad_m
                end_local = c_p_b + r_disk * rad_p
            case _:
                assert_never(self.cap_kind)

        local = jnp.where((chart_indices == 0)[..., None], tube_local, start_local)
        local = jnp.where((chart_indices == 2)[..., None], end_local, local)
        return _local_to_world(local, self.center, self.rotation)

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        v = reference[..., 1]
        b = self.pitch / _TWO_PI
        speed = jnp.sqrt(self.helix_radius * self.helix_radius + b * b)
        kappa = self.helix_radius / (speed * speed)
        arc_length = _TWO_PI * self.turns * speed
        theta_t = _TWO_PI * v
        j_tube = (
            _TWO_PI
            * arc_length
            * self.wire_radius
            * (1.0 - kappa * self.wire_radius * jnp.cos(theta_t))
        )
        match self.cap_kind:
            case "hemisphere":
                j_cap = jnp.broadcast_to(
                    _TWO_PI * self.wire_radius * self.wire_radius, chart_indices.shape
                )
            case "flat":
                j_cap = jnp.broadcast_to(
                    jnp.pi * self.wire_radius * self.wire_radius, chart_indices.shape
                )
            case _:
                assert_never(self.cap_kind)
        return jnp.where(chart_indices == 0, j_tube, j_cap)


@final
class HelicalFilament(GeometrySource):
    """Swept circular wire along a 3D circular helix centerline.

    Local centerline is ``(R_h cos(h phi), R_h sin(h phi), (pitch / (2 pi)) phi)``
    for ``phi in [-pi * turns, +pi * turns]``, rotated by scalar-first unit
    quaternion ``orientation`` and translated to ``center``.
    """

    helix_radius: Array
    pitch: Array
    turns: Array
    wire_radius: Array
    center: Array
    orientation: Array
    handedness: FilamentHandedness = eqx.field(static=True)
    cap_kind: FilamentCapKind = eqx.field(static=True)
    feature_id: str = eqx.field(static=True)

    def __init__(
        self,
        helix_radius: ArrayLike,
        pitch: ArrayLike,
        turns: ArrayLike,
        wire_radius: ArrayLike,
        *,
        handedness: int = 1,
        cap_kind: FilamentCapKind = "hemisphere",
        center: ConvertibleToArray = (0.0, 0.0, 0.0),
        orientation: ConvertibleToArray = (1.0, 0.0, 0.0, 0.0),
        feature_id: str | None = None,
    ) -> None:
        if isinstance(handedness, bool):
            raise TypeError("handedness must be -1 or 1, not bool.")
        handedness_ = parse(handedness, FilamentHandedness, "handedness")
        cap_kind_ = parse(cap_kind, FilamentCapKind, "cap_kind")
        rh = _validate_positive_scalar(helix_radius, name="helix_radius")
        pitch_ = _validate_positive_scalar(pitch, name="pitch")
        turns_ = _validate_positive_scalar(turns, name="turns")
        rw = _validate_positive_scalar(wire_radius, name="wire_radius")
        b = float(pitch_) / _TWO_PI
        kappa = float(rh) / (float(rh) ** 2 + b * b)
        if kappa * float(rw) >= 1.0:
            raise ValueError(
                "HelicalFilament self-intersects locally: curvature * wire_radius >= 1."
            )
        if float(turns_) > 1.0 and 2.0 * float(rw) >= float(pitch_):
            raise ValueError(
                "HelicalFilament turns self-intersect: 2 * wire_radius >= pitch."
            )
        self.helix_radius = rh
        self.pitch = pitch_
        self.turns = turns_
        self.wire_radius = rw
        self.center = _validate_vector(center, 3, name="center")
        self.orientation = _validate_quaternion(orientation, name="orientation")
        self.handedness = handedness_
        self.cap_kind = cap_kind_
        self.feature_id = _feature_id(feature_id, "helical-filament")

    def _compile(self, context: _ParameterCollector, /) -> GeometryKernel:
        helix_radius = context.bind(
            ParameterId(self.feature_id, "helix_radius"),
            self.helix_radius,
            role="length",
            physical_scale=float(self.helix_radius),
            bounds=(0.0, None),
        )
        pitch = context.bind(
            ParameterId(self.feature_id, "pitch"),
            self.pitch,
            role="length",
            physical_scale=float(self.pitch),
            bounds=(0.0, None),
        )
        turns = context.bind(
            ParameterId(self.feature_id, "turns"),
            self.turns,
            role="shape",
            physical_scale=float(self.turns),
            bounds=(0.0, None),
        )
        wire_radius = context.bind(
            ParameterId(self.feature_id, "wire_radius"),
            self.wire_radius,
            role="length",
            physical_scale=float(self.wire_radius),
            bounds=(0.0, None),
        )
        center = context.bind(
            ParameterId(self.feature_id, "center"),
            self.center,
            role="position",
        )
        orientation = context.bind(
            ParameterId(self.feature_id, "orientation"),
            self.orientation,
            role="orientation",
        )
        return _HelicalFilamentKernel(
            helix_radius,
            pitch,
            turns,
            wire_radius,
            center,
            orientation,
            handedness=self.handedness,
            cap_kind=self.cap_kind,
            source_id=self.feature_id,
        )

    def centerline_frames(
        self, state: DesignState, s_fraction: ArrayLike, /
    ) -> tuple[Array, Array, Array, Array]:
        """Exact right-handed Frenet frames ``(positions, tangents, normals, binormals)``."""
        s = jnp.asarray(s_fraction, dtype=jnp.float64)
        rh = state.values[
            state.schema.index(ParameterId(self.feature_id, "helix_radius"))
        ]
        pitch = state.values[state.schema.index(ParameterId(self.feature_id, "pitch"))]
        turns = state.values[state.schema.index(ParameterId(self.feature_id, "turns"))]
        center = state.values[state.schema.index(ParameterId(self.feature_id, "center"))]
        orientation = state.values[
            state.schema.index(ParameterId(self.feature_id, "orientation"))
        ]
        rotation = quaternion_rotation_matrix(orientation)
        phi = (s - 0.5) * _TWO_PI * turns
        pos_l, tan_l, norm_l, binorm_l, _, _ = _helix_frame_local(
            phi, rh, pitch, self.handedness
        )
        return (
            _local_to_world(pos_l, center, rotation),
            tan_l @ rotation.T,
            norm_l @ rotation.T,
            binorm_l @ rotation.T,
        )


@final
class _HelicalFilamentKernel(GeometryKernel):
    helix_radius: ParameterBinding = eqx.field(static=True)
    pitch: ParameterBinding = eqx.field(static=True)
    turns: ParameterBinding = eqx.field(static=True)
    wire_radius: ParameterBinding = eqx.field(static=True)
    center: ParameterBinding = eqx.field(static=True)
    orientation: ParameterBinding = eqx.field(static=True)
    handedness: FilamentHandedness = eqx.field(static=True)
    cap_kind: FilamentCapKind = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        helix_radius: ParameterBinding,
        pitch: ParameterBinding,
        turns: ParameterBinding,
        wire_radius: ParameterBinding,
        center: ParameterBinding,
        orientation: ParameterBinding,
        *,
        handedness: FilamentHandedness,
        cap_kind: FilamentCapKind,
        source_id: str,
    ) -> None:
        self.helix_radius = helix_radius
        self.pitch = pitch
        self.turns = turns
        self.wire_radius = wire_radius
        self.center = center
        self.orientation = orientation
        self.handedness = handedness
        self.cap_kind = cap_kind
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def intrinsic_dimension(self) -> int:
        return 3

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return _FILAMENT_CAPABILITIES

    @property
    def field_certificate(self) -> FieldCertificate:
        return exact_signed_distance_certificate(smooth=False)

    def _parameters(
        self, state: DesignState
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        orientation = self.orientation.read(state)
        rotation = quaternion_rotation_matrix(orientation)
        return (
            self.helix_radius.read(state),
            self.pitch.read(state),
            self.turns.read(state),
            self.wire_radius.read(state),
            self.center.read(state),
            rotation,
        )

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        rh, pitch, turns, rw, center, _ = self._parameters(state)
        orientation = self.orientation.read(state)
        b = pitch / _TWO_PI
        kappa = rh / (rh * rh + b * b)
        curv_margin = 1.0 - kappa * rw
        turn_margin = jnp.where(turns > 1.0, pitch - 2.0 * rw, pitch)
        q_norm = _finite_norm(orientation)
        margins = jnp.stack((rh, pitch, turns, rw, curv_margin, turn_margin, q_norm))
        finite = jnp.all(jnp.isfinite(margins)) & jnp.all(jnp.isfinite(center))
        satisfied = (
            (rh > 0.0)
            & (pitch > 0.0)
            & (turns > 0.0)
            & (rw > 0.0)
            & (curv_margin > 0.0)
            & (turn_margin > 0.0)
            & (q_norm > 0.0)
        )
        return GeometryValidityEvidence(
            finite=finite,
            conditions_satisfied=satisfied,
            resolved=True,
            margins=margins,
            margin_names=(
                "helix_radius_positive",
                "pitch_positive",
                "turns_positive",
                "wire_radius_positive",
                "curvature_clearance",
                "turn_clearance",
                "orientation_norm_positive",
            ),
            contract_id="helical_filament_geometry",
        )

    def centerline_frames(
        self, state: DesignState, s_fraction: ArrayLike, /
    ) -> tuple[Array, Array, Array, Array]:
        """Exact right-handed Frenet frames ``(positions, tangents, normals, binormals)``."""
        s = jnp.asarray(s_fraction, dtype=jnp.float64)
        rh, pitch, turns, _, center, rotation = self._parameters(state)
        phi = (s - 0.5) * _TWO_PI * turns
        pos_l, tan_l, norm_l, binorm_l, _, _ = _helix_frame_local(
            phi, rh, pitch, self.handedness
        )
        positions = _local_to_world(pos_l, center, rotation)
        tangents = tan_l @ rotation.T
        normals = norm_l @ rotation.T
        binormals = binorm_l @ rotation.T
        return positions, tangents, normals, binormals

    def _query_batch(
        self, state: DesignState, points: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        points_ = _check_points(points, 3)
        rh, pitch, turns, rw, center, rotation = self._parameters(state)
        leading = points_.shape[:-1]
        local = _world_to_local(points_, center, rotation).reshape((-1, 3))
        closest_l, signed_d, normal_l, entity, unique = jax.vmap(
            lambda q: _filament_closest_single(
                q, rh, pitch, turns, rw, self.handedness, self.cap_kind
            )
        )(local)
        closest_w = _local_to_world(closest_l, center, rotation).reshape((*leading, 3))
        normal_w = (normal_l @ rotation.T).reshape((*leading, 3))
        return (
            closest_w,
            signed_d.reshape(leading),
            normal_w,
            entity.reshape(leading),
            unique.reshape(leading),
        )

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        _, signed_d, _, _, _ = self._query_batch(state, points)
        return signed_d

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.boundary_field(state, points) <= 0.0

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        _, _, normal_w, _, _ = self._query_batch(state, points)
        return normal_w

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        points_ = _check_points(points, 3)
        closest_w, signed_d, normal_w, entity, unique = self._query_batch(state, points_)
        _, _, _, rw, _, _ = self._parameters(state)
        margin = jnp.where(
            unique,
            jnp.maximum(rw + jnp.minimum(signed_d, 0.0), 0.0),
            jnp.zeros_like(signed_d),
        )
        return ClosestPointResult(
            closest_point=closest_w,
            normal_coordinate=signed_d,
            oriented_normal=normal_w,
            source_entity_id=entity,
            unique=unique,
            regular=unique,
            margin=margin,
            normal_coordinate_valid=unique,
            represented_geometry_id=self.source_id,
            physical_geometry_id=self.source_id,
            exact_to_physical=True,
        )

    def bounds(self, state: DesignState, /) -> Array:
        rh, pitch, turns, rw, center, rotation = self._parameters(state)
        half_z = 0.5 * pitch * turns + rw
        radial = rh + rw
        half_ext = jnp.stack((radial, radial, half_z))
        extent = jnp.abs(rotation) @ half_ext
        return jnp.stack((center - extent, center + extent))

    def measure(self, state: DesignState, /) -> Array:
        rh, pitch, turns, rw, _, _ = self._parameters(state)
        b = pitch / _TWO_PI
        arc_length = _TWO_PI * turns * jnp.sqrt(rh * rh + b * b)
        v_tube = jnp.pi * rw * rw * arc_length
        match self.cap_kind:
            case "hemisphere":
                return v_tube + (4.0 / 3.0) * jnp.pi * rw**3
            case "flat":
                return v_tube
            case _:
                assert_never(self.cap_kind)

    def boundary_measure(self, state: DesignState, /) -> Array:
        rh, pitch, turns, rw, _, _ = self._parameters(state)
        b = pitch / _TWO_PI
        arc_length = _TWO_PI * turns * jnp.sqrt(rh * rh + b * b)
        a_tube = _TWO_PI * rw * arc_length
        match self.cap_kind:
            case "hemisphere":
                return a_tube + 4.0 * jnp.pi * rw * rw
            case "flat":
                return a_tube + 2.0 * jnp.pi * rw * rw
            case _:
                assert_never(self.cap_kind)

    def mass_properties(self, state: DesignState, /) -> GeometryMassProperties:
        rh, pitch, turns, rw, center, rotation = self._parameters(state)
        nodes_h, weights_h = _gauss_legendre_host_table(_FILAMENT_GL_ORDER)
        nodes = jnp.asarray(nodes_h, dtype=rh.dtype)
        weights = jnp.asarray(weights_h, dtype=rh.dtype)
        half_phi = jnp.pi * turns
        phi = half_phi * nodes
        dphi = half_phi * weights

        c_l, _, n_l, b_l, speed, kappa = _helix_frame_local(
            phi, rh, pitch, self.handedness
        )
        rw2 = rw * rw
        dm = speed * jnp.pi * rw2 * dphi
        vol_tube = jnp.sum(dm)
        shift = -0.25 * kappa * rw2
        first_tube = jnp.sum(dm[:, None] * (c_l + shift * n_l), axis=0)

        def outer_batch(u: Array, v: Array) -> Array:
            return u[:, :, None] * v[:, None, :]

        sec_slice = (
            outer_batch(c_l, c_l)
            + shift * (outer_batch(c_l, n_l) + outer_batch(n_l, c_l))
            + 0.25 * rw2 * (outer_batch(n_l, n_l) + outer_batch(b_l, b_l))
        )
        second_tube = jnp.sum(dm[:, None, None] * sec_slice, axis=0)

        match self.cap_kind:
            case "hemisphere":
                v_h = (2.0 / 3.0) * jnp.pi * rw2 * rw
                c_m, t_m, _, _, _, _ = _helix_frame_local(
                    -half_phi, rh, pitch, self.handedness
                )
                c_p, t_p, _, _, _, _ = _helix_frame_local(
                    half_phi, rh, pitch, self.handedness
                )
                eye3 = jnp.eye(3, dtype=rh.dtype)

                def hemi_moments(c_end: Array, e_out: Array) -> tuple[Array, Array]:
                    p1 = v_h * (c_end + 0.375 * rw * e_out)
                    p2 = v_h * (
                        jnp.outer(c_end, c_end)
                        + 0.375 * rw * (jnp.outer(c_end, e_out) + jnp.outer(e_out, c_end))
                        + 0.2 * rw2 * eye3
                    )
                    return p1, p2

                p1_m, p2_m = hemi_moments(c_m, -t_m)
                p1_p, p2_p = hemi_moments(c_p, t_p)
                volume = vol_tube + 2.0 * v_h
                first_tot = first_tube + p1_m + p1_p
                second_tot = second_tube + p2_m + p2_p
            case "flat":
                volume = vol_tube
                first_tot = first_tube
                second_tot = second_tube
            case _:
                assert_never(self.cap_kind)

        centroid_local = first_tot / volume
        cov = second_tot - volume * jnp.outer(centroid_local, centroid_local)
        i_local = jnp.trace(cov) * jnp.eye(3, dtype=rh.dtype) - cov
        i_local = 0.5 * (i_local + i_local.T)
        centroid_world = center + centroid_local @ rotation.T
        inertia_world = rotation @ i_local @ rotation.T
        inertia_world = 0.5 * (inertia_world + inertia_world.T)
        return GeometryMassProperties(volume, centroid_world, inertia_world)

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        return _uniform_in_bounds(self, state, int(num_points), key, plan)

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> SamplingResult:
        atlas = self.boundary_atlas(state)
        rh, pitch, turns, rw, _, _ = self._parameters(state)
        count = int(num_points)
        k_chart, k_u, k_v = jr.split(key, 3)
        b = pitch / _TWO_PI
        speed = jnp.sqrt(rh * rh + b * b)
        kappa = rh / (speed * speed)
        arc_length = _TWO_PI * turns * speed
        a_tube = _TWO_PI * rw * arc_length
        match self.cap_kind:
            case "hemisphere":
                a_cap = _TWO_PI * rw * rw
            case "flat":
                a_cap = jnp.pi * rw * rw
            case _:
                assert_never(self.cap_kind)
        areas = jnp.stack((a_tube, a_cap, a_cap))
        charts = jr.choice(k_chart, 3, (count,), p=areas / jnp.sum(areas)).astype(
            jnp.int32
        )
        u = jr.uniform(k_u, (count,), dtype=rh.dtype)
        v_raw = jr.uniform(k_v, (count,), dtype=rh.dtype)
        # Invert tube density (1 - kappa * rw * cos(2 pi v)) on [0, 1]
        v_grid = jnp.linspace(0.0, 1.0, 257, dtype=rh.dtype)
        cdf_v = v_grid - (kappa * rw / _TWO_PI) * jnp.sin(_TWO_PI * v_grid)
        v_tube = linear_interpolate(cdf_v, v_grid, v_raw).values
        v = jnp.where(charts == 0, v_tube, v_raw)
        ref = jnp.stack((u, v), axis=-1)
        return complete_sampling_result(atlas.map(charts, ref))

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        rh, pitch, turns, rw, center, rotation = self._parameters(state)
        match self.cap_kind:
            case "hemisphere":
                orientation = jnp.asarray([-1.0, -1.0, 1.0], dtype=jnp.float64)
            case "flat":
                orientation = jnp.asarray([-1.0, 1.0, -1.0], dtype=jnp.float64)
            case _:
                assert_never(self.cap_kind)
        return BoundaryAtlas(
            _HelicalFilamentBoundaryMap(
                center,
                rotation,
                rh,
                pitch,
                turns,
                rw,
                handedness=self.handedness,
                cap_kind=self.cap_kind,
            ),
            physical_tags=("tube", "start_cap", "end_cap"),
            orientation=orientation,
            source_entity_ids=jnp.arange(3, dtype=jnp.int32),
            source_id=self.source_id,
        )


# ---------------------------------------------------------------------------
# 4. VesselLumen
# ---------------------------------------------------------------------------

_VESSEL_BASE_CAPABILITIES = frozenset(
    {
        GeometryCapability.REGION_QUERY,
        GeometryCapability.SIGNED_DISTANCE,
        GeometryCapability.CLOSEST_POINT,
        GeometryCapability.BOUNDARY_NORMAL,
        GeometryCapability.CONTACT_CURVATURE,
    }
)
_VESSEL_FINITE_CAPABILITIES = _VESSEL_BASE_CAPABILITIES | frozenset(
    {
        GeometryCapability.INTERIOR_MEASURE,
        GeometryCapability.BOUNDARY_MEASURE,
        GeometryCapability.BOUNDARY_ATLAS,
    }
)


def _spline_centerline_and_radius(
    u: Array,
    knots_c: Array,
    control_c: Array,
    knots_r: Array | None,
    control_r: Array | None,
    radius_const: Array,
    radius_degree: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Evaluate centerline (c, c', c'') and radius (R, R', R'') at parameter u."""
    c0, c1, c2 = _bspline_eval_jet(knots_c, control_c, u, degree=3)
    if knots_r is None or control_r is None:
        zeros = jnp.zeros(u.shape, dtype=c0.dtype)
        r0 = jnp.broadcast_to(radius_const, u.shape)
        return c0, c1, c2, r0, zeros, zeros
    r0, r1, r2 = _bspline_eval_jet(knots_r, control_r, u, degree=radius_degree)
    return c0, c1, c2, r0, r1, r2


def _spline_curvature_vector(c1: Array, c2: Array) -> tuple[Array, Array, Array]:
    """Return unit tangent T, speed v, and curvature vector kappa_vec."""
    speed = _finite_norm(c1)
    eps = jnp.finfo(c1.dtype).eps
    safe_speed = jnp.maximum(speed, eps)
    tangent = c1 / safe_speed[..., None]
    proj = jnp.sum(c2 * tangent, axis=-1, keepdims=True) * tangent
    kappa_vec = (c2 - proj) / (safe_speed * safe_speed)[..., None]
    return tangent, speed, kappa_vec


def _spline_closest_centerline_single(
    point: Array,
    knots_c: Array,
    control_c: Array,
) -> Array:
    """Closest centerline parameter u in [0, 1] minimizing ||point - c(u)||^2."""
    p_sg = jax.lax.stop_gradient(point)
    ctrl_sg = jax.lax.stop_gradient(control_c)

    def energy_jet(u: Array, pt: Array, ctrl: Array) -> tuple[Array, Array, Array]:
        c0, c1, c2 = _bspline_eval_jet(knots_c, ctrl, u, degree=3)
        diff = pt - c0
        e = 0.5 * jnp.sum(diff * diff)
        g = -jnp.sum(diff * c1)
        h = jnp.sum(c1 * c1) - jnp.sum(diff * c2)
        return e, g, h

    seeds = jnp.linspace(0.0, 1.0, 64, dtype=point.dtype)
    c0_all, _, _ = _bspline_eval_jet(knots_c, ctrl_sg, seeds, degree=3)
    diff_all = jnp.broadcast_to(p_sg, c0_all.shape) - c0_all
    e_all = 0.5 * jnp.sum(diff_all * diff_all, axis=-1)
    blocks = e_all.reshape((4, 16))
    init_u = seeds.reshape((4, 16))[
        jnp.arange(4, dtype=jnp.int32), jnp.argmin(blocks, axis=-1)
    ]

    def refine_one(u_init: Array) -> Array:
        def body(_iter: int, u: Array) -> Array:
            e, g, h = energy_jet(u, p_sg, ctrl_sg)
            step = jnp.clip(-g / jnp.maximum(h, 1.0e-6), -0.15, 0.15)
            u_full = jnp.clip(u + step, 0.0, 1.0)
            e_full, _, _ = energy_jet(u_full, p_sg, ctrl_sg)
            u_half = jnp.clip(u + 0.5 * step, 0.0, 1.0)
            e_half, _, _ = energy_jet(u_half, p_sg, ctrl_sg)
            return jnp.where(e_full <= e, u_full, jnp.where(e_half < e, u_half, u))

        return jax.lax.fori_loop(0, 8, body, u_init)

    refined = jax.vmap(refine_one)(init_u)
    ref_e, _, _ = jax.vmap(lambda u: energy_jet(u, p_sg, ctrl_sg))(refined)
    u0 = jax.lax.stop_gradient(refined[jnp.argmin(ref_e)])

    _, g, h = energy_jet(u0, point, control_c)
    interior = (u0 > 1.0e-9) & (u0 < 1.0 - 1.0e-9)
    regular = h > 1.0e-10
    safe_h = jnp.where(regular, h, jnp.ones_like(h))
    step = jnp.where(interior & regular, -g / safe_h, jnp.zeros_like(g))
    return jnp.clip(u0 + step, 0.0, 1.0)


def _bspline_eval_cubic_d3_single(knots: Array, control: Array, u_scalar: Array) -> Array:
    """Evaluate exact third derivative c'''(u) of a cubic B-spline at scalar u."""
    num_ctrl = control.shape[0]
    t = jnp.clip(u_scalar, knots[3], knots[num_ctrl])
    span = jax.lax.stop_gradient(
        jnp.clip(
            jnp.searchsorted(knots, t, side="right") - 1,
            3,
            num_ctrl - 1,
        ).astype(jnp.int32)
    )
    b0 = jnp.ones((1,), dtype=knots.dtype)
    d1_0 = _bspline_deriv_step(knots, span, b0, 1)
    d2_1 = _bspline_deriv_step(knots, span, d1_0, 2)
    d3_3 = _bspline_deriv_step(knots, span, d2_1, 3)
    ctrl_local = control[span - 3 + jnp.arange(4, dtype=jnp.int32)]
    return jnp.sum(d3_3[:, None] * ctrl_local, axis=0)


def _spline_weingarten_curvatures(
    c1: Array,
    c2: Array,
    c3: Array,
    r0: Array,
    r_s: Array,
    r_ss: Array,
    e_r: Array,
    /,
) -> Array:
    """Exact sorted principal curvatures of curved variable-radius spline wall."""
    (t_vec, speed, kappa_vec), (_, _, dkappa_du) = jax.jvp(
        _spline_curvature_vector, (c1, c2), (c2, c3)
    )
    eps = jnp.finfo(c1.dtype).eps
    safe_speed = jnp.maximum(speed, eps)
    k_r = jnp.sum(kappa_vec * e_r)
    e_theta = jnp.cross(t_vec, e_r)
    k_theta = jnp.sum(kappa_vec * e_theta)
    dk_r = jnp.sum((dkappa_du / safe_speed) * e_r)

    h = 1.0 - r0 * k_r
    cap_e = h * h + r_s * r_s
    safe_e = jnp.maximum(cap_e, eps * eps)
    sqrt_e = jnp.sqrt(safe_e)
    safe_g = jnp.maximum(r0 * r0, eps * eps)

    cap_l = ((h * h + 2.0 * r_s * r_s) * k_r + h * r_ss + r0 * r_s * dk_r) / sqrt_e
    cap_m = (r0 * r_s * k_theta) / sqrt_e
    cap_n = (-r0 * h) / sqrt_e

    # Similar symmetric shape operator -I^{-1/2} II I^{-1/2} (since F = 0).
    s_11 = -cap_l / safe_e
    s_12 = -cap_m / jnp.sqrt(safe_e * safe_g)
    s_22 = -cap_n / safe_g
    half_trace = 0.5 * (s_11 + s_22)
    half_diff = 0.5 * (s_11 - s_22)
    disc = _finite_norm(jnp.stack((half_diff, s_12)))
    return jnp.stack((half_trace - disc, half_trace + disc))


def _spline_wall_closest_single(
    point: Array,
    knots_c: Array,
    control_c: Array,
    knots_r: Array | None,
    control_r: Array | None,
    radius_const: Array,
    radius_degree: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Closest wall point on a curved variable-radius spline vessel lumen.

    Returns ``(closest, signed_dist, normal, curvatures, unique, regular)``.
    """
    u_cl = _spline_closest_centerline_single(point, knots_c, control_c)
    c_cl, _, _, r_cl, _, _ = _spline_centerline_and_radius(
        u_cl, knots_c, control_c, knots_r, control_r, radius_const, radius_degree
    )
    inside = _finite_norm(point - c_cl) <= r_cl

    def wall_dist_sq(
        u: Array, pt: Array, ctrl_c: Array, ctrl_r: Array | None, r_c: Array
    ) -> Array:
        c0, c1, _, r0, _, _ = _spline_centerline_and_radius(
            u, knots_c, ctrl_c, knots_r, ctrl_r, r_c, radius_degree
        )
        t_vec, _, _ = _spline_curvature_vector(c1, jnp.zeros_like(c1))
        delta = pt - c0
        axial = jnp.sum(delta * t_vec)
        perp = delta - axial * t_vec
        r_perp = _finite_norm(perp)
        return axial * axial + (r_perp - r0) * (r_perp - r0)

    p_sg = jax.lax.stop_gradient(point)
    cc_sg = jax.lax.stop_gradient(control_c)
    cr_sg = None if control_r is None else jax.lax.stop_gradient(control_r)
    rc_sg = jax.lax.stop_gradient(radius_const)

    seeds = jnp.linspace(0.0, 1.0, 64, dtype=point.dtype)
    g_seeds = jax.vmap(lambda u: wall_dist_sq(u, p_sg, cc_sg, cr_sg, rc_sg))(seeds)
    blocks = g_seeds.reshape((4, 16))
    init_u = seeds.reshape((4, 16))[
        jnp.arange(4, dtype=jnp.int32), jnp.argmin(blocks, axis=-1)
    ]

    val_and_grad = jax.value_and_grad(
        lambda u: wall_dist_sq(u, p_sg, cc_sg, cr_sg, rc_sg)
    )
    grad_fn = jax.grad(lambda u: wall_dist_sq(u, p_sg, cc_sg, cr_sg, rc_sg))

    def refine_one(u_init: Array) -> Array:
        def body(_iter: int, u: Array) -> Array:
            val, g1 = val_and_grad(u)
            eps_fd = 1.0e-5
            u_p = jnp.minimum(u + eps_fd, 1.0)
            u_m = jnp.maximum(u - eps_fd, 0.0)
            g2 = (grad_fn(u_p) - grad_fn(u_m)) / jnp.maximum(u_p - u_m, 1.0e-12)
            step = jnp.clip(-g1 / jnp.maximum(g2, 1.0e-4), -0.15, 0.15)
            u_full = jnp.clip(u + step, 0.0, 1.0)
            v_full = wall_dist_sq(u_full, p_sg, cc_sg, cr_sg, rc_sg)
            u_half = jnp.clip(u + 0.5 * step, 0.0, 1.0)
            v_half = wall_dist_sq(u_half, p_sg, cc_sg, cr_sg, rc_sg)
            return jnp.where(v_full <= val, u_full, jnp.where(v_half < val, u_half, u))

        return jax.lax.fori_loop(0, 8, body, u_init)

    refined = jax.vmap(refine_one)(init_u)
    ref_v = jax.vmap(lambda u: wall_dist_sq(u, p_sg, cc_sg, cr_sg, rc_sg))(refined)
    u0 = jax.lax.stop_gradient(refined[jnp.argmin(ref_v)])

    # 1 flowing-gradient Newton step for exact wall parameter sensitivity
    def live_g(u: Array) -> Array:
        return wall_dist_sq(u, point, control_c, control_r, radius_const)

    g1_live = jax.grad(live_g)(u0)
    g2_live = jax.grad(jax.grad(live_g))(u0)
    interior = (u0 > 1.0e-9) & (u0 < 1.0 - 1.0e-9)
    hess_reg = g2_live > 1.0e-8
    safe_g2 = jnp.where(hess_reg, g2_live, jnp.ones_like(g2_live))
    u1 = jnp.clip(
        u0 + jnp.where(interior & hess_reg, -g1_live / safe_g2, jnp.zeros_like(g1_live)),
        0.0,
        1.0,
    )

    c0, c1, c2, r0, r1, r2 = _spline_centerline_and_radius(
        u1, knots_c, control_c, knots_r, control_r, radius_const, radius_degree
    )
    t_vec, speed, kappa_vec = _spline_curvature_vector(c1, c2)
    delta = point - c0
    axial = jnp.sum(delta * t_vec)
    perp = delta - axial * t_vec
    r_perp = _finite_norm(perp)
    tol = 64.0 * jnp.finfo(point.dtype).eps * jnp.maximum(jnp.max(jnp.abs(point)), 1.0)
    first_f, _, _, _ = _axis_frame(t_vec)
    e_r = _safe_unit_vector(perp, first_f)
    closest = c0 + r0 * e_r

    r_s = r1 / jnp.maximum(speed, jnp.finfo(point.dtype).eps)
    r_ss = (r2 - r_s * jnp.sum(c2 * t_vec)) / jnp.maximum(
        speed * speed, jnp.finfo(point.dtype).eps
    )
    k_dot_er = jnp.sum(kappa_vec * e_r)
    tubular_factor = 1.0 - r0 * k_dot_er
    wall_normal_raw = tubular_factor * e_r - r_s * t_vec
    wall_normal = _safe_unit_vector(wall_normal_raw, e_r)

    diff_wall = point - closest
    unsigned_d = _finite_norm(diff_wall)
    signed_smooth = jnp.sum(diff_wall * wall_normal)
    signed_d = jnp.where(
        interior & (r_perp > tol),
        signed_smooth,
        jnp.where(inside, -unsigned_d, unsigned_d),
    )

    c3 = _bspline_eval_cubic_d3_single(knots_c, control_c, u1)
    curvatures = _spline_weingarten_curvatures(c1, c2, c3, r0, r_s, r_ss, e_r)

    unique = r_perp > tol
    regular = unique & (tubular_factor > 0.0) & hess_reg
    return closest, signed_d, wall_normal, curvatures, unique, regular


def _spline_parallel_frames(
    knots_c: Array, control_c: Array, sample_u: Array
) -> tuple[Array, Array, Array]:
    """Bishop parallel-transported frame (T, e1, e2) at a 1D monotone grid sample_u."""
    _, c1, _ = _bspline_eval_jet(knots_c, control_c, sample_u, degree=3)
    tangents, _, _ = _spline_curvature_vector(c1, jnp.zeros_like(c1))
    e1_0, _, _, _ = _axis_frame(tangents[0])

    def transport(
        carry: tuple[Array, Array], t_next: Array
    ) -> tuple[tuple[Array, Array], Array]:
        t_prev, e1_prev = carry
        axis = jnp.cross(t_prev, t_next)
        sin_a = _finite_norm(axis)
        cos_a = jnp.clip(jnp.sum(t_prev * t_next), -1.0, 1.0)
        nonzero = sin_a > 1.0e-12
        safe_sin = jnp.where(nonzero, sin_a, jnp.ones_like(sin_a))
        k = jnp.where(nonzero, axis / safe_sin, jnp.zeros_like(axis))
        # Rodrigues rotation of e1_prev from t_prev to t_next
        e1_rot = (
            e1_prev * cos_a
            + jnp.cross(k, e1_prev) * sin_a
            + k * jnp.sum(k * e1_prev) * (1.0 - cos_a)
        )
        e1_next = e1_rot - jnp.sum(e1_rot * t_next) * t_next
        e1_next = _safe_unit_vector(e1_next, e1_prev)
        return (t_next, e1_next), e1_next

    _, e1_rest = jax.lax.scan(transport, (tangents[0], e1_0), tangents[1:])
    e1_all = jnp.concatenate((e1_0[None, :], e1_rest), axis=0)
    e2_all = jnp.cross(tangents, e1_all)
    return tangents, e1_all, e2_all


@final
class _VesselStraightBoundaryMap(AbstractBoundaryMap):
    """Single-chart tubular boundary atlas for a finite straight VesselLumen."""

    center: Array
    unit_axis: Array
    length: Array
    radius: Array

    def __init__(
        self, center: Array, unit_axis: Array, length: Array, radius: Array
    ) -> None:
        self.center = center
        self.unit_axis = unit_axis
        self.length = length
        self.radius = radius

    @property
    def num_charts(self) -> int:
        return 1

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        del chart_indices
        first, second, direction, _ = _axis_frame(self.unit_axis)
        shape = (*reference.shape[:-1], 3)
        u = reference[..., 0]
        v = reference[..., 1]
        axial = (u - 0.5) * self.length
        theta = _TWO_PI * v
        radial = jnp.cos(theta)[..., None] * jnp.broadcast_to(first, shape) + jnp.sin(
            theta
        )[..., None] * jnp.broadcast_to(second, shape)
        return (
            jnp.broadcast_to(self.center, shape)
            + axial[..., None] * jnp.broadcast_to(direction, shape)
            + self.radius * radial
        )

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del reference
        return jnp.broadcast_to(_TWO_PI * self.radius * self.length, chart_indices.shape)


@final
class _VesselSplineBoundaryMap(AbstractBoundaryMap):
    """Single-chart Bishop-frame boundary atlas for a curved-spline VesselLumen."""

    knots_c: Array
    control_c: Array
    knots_r: Array | None
    control_r: Array | None
    radius_const: Array
    frame_u: Array
    frame_e1: Array
    radius_degree: int = eqx.field(static=True)

    def __init__(
        self,
        knots_c: Array,
        control_c: Array,
        knots_r: Array | None,
        control_r: Array | None,
        radius_const: Array,
        *,
        radius_degree: int,
    ) -> None:
        self.knots_c = knots_c
        self.control_c = control_c
        self.knots_r = knots_r
        self.control_r = control_r
        self.radius_const = radius_const
        self.radius_degree = radius_degree
        grid_u = jnp.linspace(0.0, 1.0, 65, dtype=control_c.dtype)
        _, e1_grid, _ = _spline_parallel_frames(knots_c, control_c, grid_u)
        self.frame_u = grid_u
        self.frame_e1 = e1_grid

    @property
    def num_charts(self) -> int:
        return 1

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def _frame_at(self, u: Array) -> tuple[Array, Array, Array]:
        flat_u = u.reshape((-1,))
        _, c1, _ = _bspline_eval_jet(self.knots_c, self.control_c, flat_u, degree=3)
        t_vec, _, _ = _spline_curvature_vector(c1, jnp.zeros_like(c1))
        e1_interp = jnp.stack(
            (
                linear_interpolate(self.frame_u, self.frame_e1[:, 0], flat_u).values,
                linear_interpolate(self.frame_u, self.frame_e1[:, 1], flat_u).values,
                linear_interpolate(self.frame_u, self.frame_e1[:, 2], flat_u).values,
            ),
            axis=-1,
        )
        e1_orth = e1_interp - jnp.sum(e1_interp * t_vec, axis=-1, keepdims=True) * t_vec
        e1 = _safe_unit_vector(e1_orth, self.frame_e1[0])
        e2 = jnp.cross(t_vec, e1)
        shape = (*u.shape, 3)
        return t_vec.reshape(shape), e1.reshape(shape), e2.reshape(shape)

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        del chart_indices
        u = reference[..., 0]
        v = reference[..., 1]
        c0, _, _, r0, _, _ = _spline_centerline_and_radius(
            u,
            self.knots_c,
            self.control_c,
            self.knots_r,
            self.control_r,
            self.radius_const,
            self.radius_degree,
        )
        _, e1, e2 = self._frame_at(u)
        theta = _TWO_PI * v
        radial = jnp.cos(theta)[..., None] * e1 + jnp.sin(theta)[..., None] * e2
        return c0 + r0[..., None] * radial

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del chart_indices
        u = reference[..., 0]
        v = reference[..., 1]
        _, c1, c2, r0, r1, _ = _spline_centerline_and_radius(
            u,
            self.knots_c,
            self.control_c,
            self.knots_r,
            self.control_r,
            self.radius_const,
            self.radius_degree,
        )
        _, speed, kappa_vec = _spline_curvature_vector(c1, c2)
        _, e1, e2 = self._frame_at(u)
        theta = _TWO_PI * v
        e_r = jnp.cos(theta)[..., None] * e1 + jnp.sin(theta)[..., None] * e2
        tubular = 1.0 - r0 * jnp.sum(kappa_vec * e_r, axis=-1)
        return _TWO_PI * r0 * jnp.sqrt((speed * tubular) ** 2 + r1 * r1)


def _validate_curved_spline_lumen(
    centerline_points: ConvertibleToArray | None,
    radius_samples: ConvertibleToArray | None,
    radius: Array,
    /,
) -> tuple[Array, Array | None]:
    if centerline_points is None:
        raise ValueError("curved-spline VesselLumen requires centerline_points.")
    ctrl_host = np.asarray(centerline_points, dtype=np.float64)
    if (
        ctrl_host.ndim != 2
        or ctrl_host.shape[1] != 3
        or ctrl_host.shape[0] < 4
        or not np.all(np.isfinite(ctrl_host))
    ):
        raise ValueError(
            "centerline_points must be finite with shape (num_points >= 4, 3)."
        )
    centerline_ = jnp.asarray(ctrl_host, dtype=jnp.float64)
    if radius_samples is None:
        radius_samples_: Array | None = None
        knots_r: Array | None = None
        r_deg = 0
    else:
        r_host = np.asarray(radius_samples, dtype=np.float64)
        if (
            r_host.ndim != 1
            or r_host.shape[0] < 2
            or not np.all(np.isfinite(r_host))
            or np.any(r_host <= 0.0)
        ):
            raise ValueError(
                "radius_samples must be a 1D array of >= 2 finite positive radii."
            )
        radius_samples_ = jnp.asarray(r_host, dtype=jnp.float64)
        r_deg = min(3, r_host.shape[0] - 1)
        knots_r = _clamped_bspline_knots(r_host.shape[0], r_deg)

    # Validate regularity and non-self-intersection max(kappa * R) < 1
    knots_c = _clamped_bspline_knots(ctrl_host.shape[0], 3)
    n_check = max(65, 16 * (ctrl_host.shape[0] - 3) + 1)
    u_check = jnp.linspace(0.0, 1.0, n_check, dtype=jnp.float64)
    _, c1, c2, r_vals, _, _ = _spline_centerline_and_radius(
        u_check,
        knots_c,
        centerline_,
        knots_r,
        radius_samples_,
        radius,
        r_deg,
    )
    _, speeds, kappa_vecs = _spline_curvature_vector(c1, c2)
    if float(jnp.min(speeds)) <= 1.0e-12:
        raise ValueError(
            "curved-spline VesselLumen centerline has degenerate zero speed."
        )
    max_kr = float(jnp.max(_finite_norm(kappa_vecs) * r_vals))
    if not math.isfinite(max_kr) or max_kr >= 1.0:
        raise ValueError(
            f"curved-spline VesselLumen self-intersects: max(kappa * R) = {max_kr:.6g} >= 1."
        )
    return centerline_, radius_samples_


@final
class VesselLumen(GeometrySource):
    """Fluid lumen of a straight or curved variable-radius blood vessel.

    Follows Phydrax's signed-distance sign convention: the lumen fluid region
    satisfies ``signed_distance <= 0`` (``contains == True`` inside the fluid),
    ``signed_distance > 0`` outside in the vessel wall, and ``boundary_normal``
    points outward from the fluid into the wall.
    """

    kind: VesselLumenKind = eqx.field(static=True)
    radius: Array
    length: Array | None
    axis: Array
    center: Array
    centerline_points: Array | None
    radius_samples: Array | None
    feature_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: VesselLumenKind,
        *,
        radius: ArrayLike,
        length: ArrayLike | None = None,
        axis: ConvertibleToArray = (0.0, 0.0, 1.0),
        center: ConvertibleToArray = (0.0, 0.0, 0.0),
        centerline_points: ConvertibleToArray | None = None,
        radius_samples: ConvertibleToArray | None = None,
        feature_id: str | None = None,
    ) -> None:
        kind_ = parse(kind, VesselLumenKind, "kind")
        radius_ = _validate_positive_scalar(radius, name="radius")
        axis_ = _validate_unit_axis(axis, name="axis")
        center_ = _validate_vector(center, 3, name="center")

        match kind_:
            case "straight-cylinder":
                if centerline_points is not None or radius_samples is not None:
                    raise ValueError(
                        "centerline_points and radius_samples are only valid for curved-spline lumens."
                    )
                length_ = (
                    None
                    if length is None
                    else _validate_positive_scalar(length, name="length")
                )
                centerline_ = None
                radius_samples_ = None
            case "curved-spline":
                centerline_, radius_samples_ = _validate_curved_spline_lumen(
                    centerline_points, radius_samples, radius_
                )
                length_ = None
            case _:
                assert_never(kind_)

        self.kind = kind_
        self.radius = radius_
        self.length = length_
        self.axis = axis_
        self.center = center_
        self.centerline_points = centerline_
        self.radius_samples = radius_samples_
        self.feature_id = _feature_id(feature_id, "vessel-lumen")

    def _compile(self, context: _ParameterCollector, /) -> GeometryKernel:
        radius = context.bind(
            ParameterId(self.feature_id, "radius"),
            self.radius,
            role="length",
            physical_scale=float(self.radius),
            bounds=(0.0, None),
        )
        match self.kind:
            case "straight-cylinder":
                axis = context.bind(
                    ParameterId(self.feature_id, "axis"),
                    self.axis,
                    role="direction",
                )
                center = context.bind(
                    ParameterId(self.feature_id, "center"),
                    self.center,
                    role="position",
                )
                length = (
                    None
                    if self.length is None
                    else context.bind(
                        ParameterId(self.feature_id, "length"),
                        self.length,
                        role="length",
                        physical_scale=float(self.length),
                        bounds=(0.0, None),
                    )
                )
                return _VesselLumenKernel(
                    lumen_kind="straight-cylinder",
                    radius=radius,
                    length=length,
                    axis=axis,
                    center=center,
                    centerline_points=None,
                    radius_samples=None,
                    knots_c=None,
                    knots_r=None,
                    radius_degree=0,
                    source_id=self.feature_id,
                )
            case "curved-spline":
                if self.centerline_points is None:
                    raise RuntimeError(
                        "curved-spline VesselLumen missing centerline_points."
                    )
                ctrl = context.bind(
                    ParameterId(self.feature_id, "centerline_points"),
                    self.centerline_points,
                    role="position",
                )
                knots_c = _clamped_bspline_knots(self.centerline_points.shape[0], 3)
                if self.radius_samples is None:
                    r_bind = None
                    knots_r = None
                    r_deg = 0
                else:
                    r_bind = context.bind(
                        ParameterId(self.feature_id, "radius_samples"),
                        self.radius_samples,
                        role="length",
                        physical_scale=float(jnp.min(self.radius_samples)),
                        bounds=(0.0, None),
                    )
                    r_deg = min(3, self.radius_samples.shape[0] - 1)
                    knots_r = _clamped_bspline_knots(self.radius_samples.shape[0], r_deg)
                return _VesselLumenKernel(
                    lumen_kind="curved-spline",
                    radius=radius,
                    length=None,
                    axis=None,
                    center=None,
                    centerline_points=ctrl,
                    radius_samples=r_bind,
                    knots_c=knots_c,
                    knots_r=knots_r,
                    radius_degree=r_deg,
                    source_id=self.feature_id,
                )
            case _:
                assert_never(self.kind)

    def axial_coordinate(self, state: DesignState, points: Array, /) -> Array:
        """Axial coordinate along centerline (signed projection or arc length)."""
        compiled_kernel = self._kernel_for_state(state)
        return compiled_kernel.axial_coordinate(state, points)

    def wall_curvatures(self, state: DesignState, points: Array, /) -> Array:
        """Return principal wall curvatures ``(..., 2)`` ordered ascending."""
        compiled_kernel = self._kernel_for_state(state)
        return compiled_kernel.wall_curvatures(state, points)

    def _kernel_for_state(self, state: DesignState) -> _VesselLumenKernel:
        schema = state.schema
        r_id = ParameterId(self.feature_id, "radius")
        r_bind = ParameterBinding(r_id, schema.index(r_id))
        match self.kind:
            case "straight-cylinder":
                a_id = ParameterId(self.feature_id, "axis")
                c_id = ParameterId(self.feature_id, "center")
                a_bind = ParameterBinding(a_id, schema.index(a_id))
                c_bind = ParameterBinding(c_id, schema.index(c_id))
                l_bind = (
                    None
                    if self.length is None
                    else ParameterBinding(
                        ParameterId(self.feature_id, "length"),
                        schema.index(ParameterId(self.feature_id, "length")),
                    )
                )
                return _VesselLumenKernel(
                    lumen_kind="straight-cylinder",
                    radius=r_bind,
                    length=l_bind,
                    axis=a_bind,
                    center=c_bind,
                    centerline_points=None,
                    radius_samples=None,
                    knots_c=None,
                    knots_r=None,
                    radius_degree=0,
                    source_id=self.feature_id,
                )
            case "curved-spline":
                if self.centerline_points is None:
                    raise RuntimeError(
                        "curved-spline VesselLumen missing centerline_points."
                    )
                cp_id = ParameterId(self.feature_id, "centerline_points")
                cp_bind = ParameterBinding(cp_id, schema.index(cp_id))
                knots_c = _clamped_bspline_knots(self.centerline_points.shape[0], 3)
                if self.radius_samples is None:
                    rs_bind = None
                    knots_r = None
                    r_deg = 0
                else:
                    rs_id = ParameterId(self.feature_id, "radius_samples")
                    rs_bind = ParameterBinding(rs_id, schema.index(rs_id))
                    r_deg = min(3, self.radius_samples.shape[0] - 1)
                    knots_r = _clamped_bspline_knots(self.radius_samples.shape[0], r_deg)
                return _VesselLumenKernel(
                    lumen_kind="curved-spline",
                    radius=r_bind,
                    length=None,
                    axis=None,
                    center=None,
                    centerline_points=cp_bind,
                    radius_samples=rs_bind,
                    knots_c=knots_c,
                    knots_r=knots_r,
                    radius_degree=r_deg,
                    source_id=self.feature_id,
                )
            case _:
                assert_never(self.kind)


@final
class _VesselLumenKernel(GeometryKernel):
    lumen_kind: VesselLumenKind = eqx.field(static=True)
    radius: ParameterBinding = eqx.field(static=True)
    length: ParameterBinding | None = eqx.field(static=True)
    axis: ParameterBinding | None = eqx.field(static=True)
    center: ParameterBinding | None = eqx.field(static=True)
    centerline_points: ParameterBinding | None = eqx.field(static=True)
    radius_samples: ParameterBinding | None = eqx.field(static=True)
    knots_c: Array | None
    knots_r: Array | None
    radius_degree: int = eqx.field(static=True)
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        lumen_kind: VesselLumenKind,
        radius: ParameterBinding,
        length: ParameterBinding | None,
        axis: ParameterBinding | None,
        center: ParameterBinding | None,
        centerline_points: ParameterBinding | None,
        radius_samples: ParameterBinding | None,
        knots_c: Array | None,
        knots_r: Array | None,
        radius_degree: int,
        source_id: str,
    ) -> None:
        self.lumen_kind = lumen_kind
        self.radius = radius
        self.length = length
        self.axis = axis
        self.center = center
        self.centerline_points = centerline_points
        self.radius_samples = radius_samples
        self.knots_c = knots_c
        self.knots_r = knots_r
        self.radius_degree = radius_degree
        self.source_id = source_id

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def intrinsic_dimension(self) -> int:
        return 3

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        match self.lumen_kind:
            case "straight-cylinder":
                return (
                    _VESSEL_FINITE_CAPABILITIES
                    if self.length is not None
                    else _VESSEL_BASE_CAPABILITIES
                )
            case "curved-spline":
                return _VESSEL_FINITE_CAPABILITIES
            case _:
                assert_never(self.lumen_kind)

    @property
    def field_certificate(self) -> FieldCertificate:
        match self.lumen_kind:
            case "straight-cylinder":
                return exact_signed_distance_certificate(smooth=False)
            case "curved-spline":
                return FieldCertificate(
                    zero_set_accuracy=ZeroSetAccuracy.EXACT,
                    sign_reliability=SignReliability.RELIABLE,
                    distance_semantics=DistanceSemantics.EXACT,
                    regularity=FieldRegularity.PIECEWISE_SMOOTH,
                    safe_step_factor=1.0,
                    validity_region="max(kappa * R) < 1",
                    parameter_differentiable=True,
                    provenance=("analytic_spline_vessel_lumen",),
                )
            case _:
                assert_never(self.lumen_kind)

    def _straight_params(
        self, state: DesignState
    ) -> tuple[Array, Array, Array, Array | None]:
        if self.axis is None or self.center is None:
            raise RuntimeError(
                "straight-cylinder kernel requires axis and center bindings."
            )
        axis_raw = self.axis.read(state)
        unit_axis = axis_raw / jnp.maximum(
            _finite_norm(axis_raw), jnp.finfo(axis_raw.dtype).eps
        )
        length = None if self.length is None else self.length.read(state)
        return self.radius.read(state), unit_axis, self.center.read(state), length

    def _spline_params(
        self, state: DesignState
    ) -> tuple[Array, Array, Array, Array | None, Array | None]:
        if self.centerline_points is None or self.knots_c is None:
            raise RuntimeError("curved-spline kernel requires centerline bindings.")
        ctrl_c = self.centerline_points.read(state)
        ctrl_r = None if self.radius_samples is None else self.radius_samples.read(state)
        return self.radius.read(state), self.knots_c, ctrl_c, self.knots_r, ctrl_r

    def geometry_validity(self, state: DesignState, /) -> GeometryValidityEvidence:
        match self.lumen_kind:
            case "straight-cylinder":
                if self.axis is None or self.center is None:
                    raise RuntimeError("straight-cylinder kernel missing bindings.")
                radius = self.radius.read(state)
                axis_raw = self.axis.read(state)
                center = self.center.read(state)
                axis_norm = _finite_norm(axis_raw)
                if self.length is None:
                    margins = jnp.stack((radius, axis_norm))
                    names = ("radius_positive", "axis_norm_positive")
                    satisfied = (radius > 0.0) & (axis_norm > 0.0)
                else:
                    length = self.length.read(state)
                    margins = jnp.stack((radius, axis_norm, length))
                    names = ("radius_positive", "axis_norm_positive", "length_positive")
                    satisfied = (radius > 0.0) & (axis_norm > 0.0) & (length > 0.0)
                finite = (
                    jnp.all(jnp.isfinite(margins))
                    & jnp.all(jnp.isfinite(center))
                    & jnp.all(jnp.isfinite(axis_raw))
                )
                return GeometryValidityEvidence(
                    finite=finite,
                    conditions_satisfied=satisfied,
                    resolved=True,
                    margins=margins,
                    margin_names=names,
                    contract_id="vessel_lumen_straight",
                )
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                n_check = max(65, 16 * (ctrl_c.shape[0] - 3) + 1)
                u_check = jnp.linspace(0.0, 1.0, n_check, dtype=ctrl_c.dtype)
                _, c1, c2, r_vals, _, _ = _spline_centerline_and_radius(
                    u_check,
                    knots_c,
                    ctrl_c,
                    knots_r,
                    ctrl_r,
                    radius,
                    self.radius_degree,
                )
                _, speeds, kappa_vecs = _spline_curvature_vector(c1, c2)
                min_speed = jnp.min(speeds)
                min_radius = jnp.min(r_vals)
                curvature_margin = 1.0 - jnp.max(_finite_norm(kappa_vecs) * r_vals)
                margins = jnp.stack((min_radius, min_speed, curvature_margin))
                finite = (
                    jnp.all(jnp.isfinite(margins))
                    & jnp.all(jnp.isfinite(ctrl_c))
                    & (
                        jnp.asarray(True)
                        if ctrl_r is None
                        else jnp.all(jnp.isfinite(ctrl_r))
                    )
                )
                satisfied = (
                    (min_radius > 0.0) & (min_speed > 1.0e-12) & (curvature_margin > 0.0)
                )
                return GeometryValidityEvidence(
                    finite=finite,
                    conditions_satisfied=satisfied,
                    resolved=True,
                    margins=margins,
                    margin_names=(
                        "radius_positive",
                        "centerline_speed_positive",
                        "curvature_non_self_intersection",
                    ),
                    contract_id="vessel_lumen_curved_spline",
                )
            case _:
                assert_never(self.lumen_kind)

    def axial_coordinate(self, state: DesignState, points: Array, /) -> Array:
        """Axial coordinate along centerline (signed projection or arc length)."""
        points_ = _check_points(points, 3)
        match self.lumen_kind:
            case "straight-cylinder":
                _, unit_axis, center, _ = self._straight_params(state)
                rel = points_ - jnp.broadcast_to(center, points_.shape)
                return jnp.sum(rel * jnp.broadcast_to(unit_axis, points_.shape), axis=-1)
            case "curved-spline":
                _, knots_c, ctrl_c, _, _ = self._spline_params(state)
                leading = points_.shape[:-1]
                flat = points_.reshape((-1, 3))
                u_cl = jax.vmap(
                    lambda pt: _spline_closest_centerline_single(pt, knots_c, ctrl_c)
                )(flat)
                nodes_h, weights_h = _gauss_legendre_host_table(_VESSEL_ARC_GL_ORDER)
                nodes = jnp.asarray(nodes_h, dtype=points_.dtype)
                weights = jnp.asarray(weights_h, dtype=points_.dtype)

                def arc_to(u_end: Array) -> Array:
                    t_eval = 0.5 * u_end * (nodes + 1.0)
                    _, c1, _ = _bspline_eval_jet(knots_c, ctrl_c, t_eval, degree=3)
                    return 0.5 * u_end * jnp.sum(weights * _finite_norm(c1))

                return jax.vmap(arc_to)(u_cl).reshape(leading)
            case _:
                assert_never(self.lumen_kind)

    def _query_batch(
        self, state: DesignState, points: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        points_ = _check_points(points, 3)
        match self.lumen_kind:
            case "straight-cylinder":
                radius, unit_axis, center, _ = self._straight_params(state)
                center_b = jnp.broadcast_to(center, points_.shape)
                axis_b = jnp.broadcast_to(unit_axis, points_.shape)
                rel = points_ - center_b
                s = jnp.sum(rel * axis_b, axis=-1)
                perp = rel - s[..., None] * axis_b
                rho = _finite_norm(perp)
                tol = _point_tolerance(points_)
                unique = rho > tol
                first, _, _, _ = _axis_frame(unit_axis)
                normal = _safe_unit_vector(perp, first)
                closest = center_b + s[..., None] * axis_b + radius * normal
                signed_d = rho - radius
                zeros = jnp.zeros(rho.shape, dtype=points_.dtype)
                inv_r = jnp.full(rho.shape, 1.0 / radius, dtype=points_.dtype)
                curvatures = jnp.stack((zeros, inv_r), axis=-1)
                return closest, signed_d, normal, curvatures, unique, unique
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                leading = points_.shape[:-1]
                flat = points_.reshape((-1, 3))
                closest, signed_d, normal, curvatures, unique, regular = jax.vmap(
                    lambda pt: _spline_wall_closest_single(
                        pt,
                        knots_c,
                        ctrl_c,
                        knots_r,
                        ctrl_r,
                        radius,
                        self.radius_degree,
                    )
                )(flat)
                return (
                    closest.reshape((*leading, 3)),
                    signed_d.reshape(leading),
                    normal.reshape((*leading, 3)),
                    curvatures.reshape((*leading, 2)),
                    unique.reshape(leading),
                    regular.reshape(leading),
                )
            case _:
                assert_never(self.lumen_kind)

    def wall_curvatures(self, state: DesignState, points: Array, /) -> Array:
        """Return principal wall curvatures ``(..., 2)`` ordered ascending."""
        _, _, _, curvatures, _, _ = self._query_batch(state, points)
        return curvatures

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        _, signed_d, _, _, _, _ = self._query_batch(state, points)
        return signed_d

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.boundary_field(state, points) <= 0.0

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        _, _, normal, _, _, _ = self._query_batch(state, points)
        return normal

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        points_ = _check_points(points, 3)
        closest, signed_d, normal, _, unique, regular = self._query_batch(state, points_)
        radius = self.radius.read(state)
        margin = jnp.where(
            regular,
            jnp.maximum(radius + jnp.minimum(signed_d, 0.0), 0.0),
            jnp.zeros_like(signed_d),
        )
        return ClosestPointResult(
            closest_point=closest,
            normal_coordinate=signed_d,
            oriented_normal=normal,
            source_entity_id=jnp.zeros(signed_d.shape, dtype=jnp.int32),
            unique=unique,
            regular=regular,
            margin=margin,
            normal_coordinate_valid=regular,
            represented_geometry_id=self.source_id,
            physical_geometry_id=self.source_id,
            exact_to_physical=True,
        )

    def contact_curvature(
        self, state: DesignState, points: Array, /
    ) -> ContactCurvatureResult:
        points_ = _check_points(points, 3)
        if points_.ndim != 2:
            raise ValueError(
                "contact_curvature expects points with shape (num_points, 3)."
            )
        _, signed_d, _, curvatures, _, regular = self._query_batch(state, points_)
        radius = self.radius.read(state)
        valid = regular & jnp.all(jnp.isfinite(curvatures), axis=-1)
        margin = jnp.where(
            valid,
            jnp.maximum(radius + jnp.minimum(signed_d, 0.0), 0.0),
            jnp.zeros_like(signed_d),
        )
        return ContactCurvatureResult(
            curvatures,
            valid,
            margin,
            ambient_dimension=3,
        )

    def bounds(self, state: DesignState, /) -> Array:
        match self.lumen_kind:
            case "straight-cylinder":
                radius, unit_axis, center, length = self._straight_params(state)
                if length is None:
                    radial_ext = radius * jnp.sqrt(
                        jnp.maximum(1.0 - unit_axis * unit_axis, 0.0)
                    )
                    inf_vec = jnp.where(jnp.abs(unit_axis) > 0.0, jnp.inf, radial_ext)
                    return jnp.stack((center - inf_vec, center + inf_vec))
                p0 = center - 0.5 * length * unit_axis
                p1 = center + 0.5 * length * unit_axis
                radial_ext = radius * jnp.sqrt(
                    jnp.maximum(1.0 - unit_axis * unit_axis, 0.0)
                )
                return jnp.stack(
                    (jnp.minimum(p0, p1) - radial_ext, jnp.maximum(p0, p1) + radial_ext)
                )
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                u_s = jnp.linspace(0.0, 1.0, 65, dtype=ctrl_c.dtype)
                c0, _, _, r0, _, _ = _spline_centerline_and_radius(
                    u_s, knots_c, ctrl_c, knots_r, ctrl_r, radius, self.radius_degree
                )
                lo = jnp.min(c0 - r0[:, None], axis=0)
                hi = jnp.max(c0 + r0[:, None], axis=0)
                return jnp.stack((lo, hi))
            case _:
                assert_never(self.lumen_kind)

    def measure(self, state: DesignState, /) -> Array:
        match self.lumen_kind:
            case "straight-cylinder":
                radius, _, _, length = self._straight_params(state)
                if length is None:
                    raise NotImplementedError(
                        "Infinite straight VesselLumen does not have finite interior measure."
                    )
                return jnp.pi * radius * radius * length
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                nodes_h, weights_h = _gauss_legendre_host_table(_FILAMENT_GL_ORDER)
                u = 0.5 * (jnp.asarray(nodes_h, dtype=ctrl_c.dtype) + 1.0)
                w = 0.5 * jnp.asarray(weights_h, dtype=ctrl_c.dtype)
                _, c1, _, r0, _, _ = _spline_centerline_and_radius(
                    u, knots_c, ctrl_c, knots_r, ctrl_r, radius, self.radius_degree
                )
                return jnp.pi * jnp.sum(w * r0 * r0 * _finite_norm(c1))
            case _:
                assert_never(self.lumen_kind)

    def boundary_measure(self, state: DesignState, /) -> Array:
        match self.lumen_kind:
            case "straight-cylinder":
                radius, _, _, length = self._straight_params(state)
                if length is None:
                    raise NotImplementedError(
                        "Infinite straight VesselLumen does not have finite boundary measure."
                    )
                return _TWO_PI * radius * length
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                nodes_h, weights_h = _gauss_legendre_host_table(_FILAMENT_GL_ORDER)
                u = 0.5 * (jnp.asarray(nodes_h, dtype=ctrl_c.dtype) + 1.0)
                w = 0.5 * jnp.asarray(weights_h, dtype=ctrl_c.dtype)
                _, c1, c2, r0, r1, _ = _spline_centerline_and_radius(
                    u, knots_c, ctrl_c, knots_r, ctrl_r, radius, self.radius_degree
                )
                _, speed, kappa_vec = _spline_curvature_vector(c1, c2)
                kappa = _finite_norm(kappa_vec)
                thetas = jnp.linspace(
                    0.0, _TWO_PI, 16, endpoint=False, dtype=ctrl_c.dtype
                )
                tubular = 1.0 - (r0 * kappa)[:, None] * jnp.cos(thetas)[None, :]
                integrand = jnp.sqrt((speed[:, None] * tubular) ** 2 + (r1 * r1)[:, None])
                return (_TWO_PI / 16.0) * jnp.sum(w[:, None] * r0[:, None] * integrand)
            case _:
                assert_never(self.lumen_kind)

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> NoReturn:
        del state, num_points, key, plan
        raise NotImplementedError(
            "VesselLumen interior sampling requires an explicit sampling plan."
        )

    def sample_boundary(
        self, state: DesignState, num_points: int, /, *, key: PRNGKey
    ) -> NoReturn:
        del state, num_points, key
        raise NotImplementedError(
            "VesselLumen boundary sampling requires an explicit sampling plan."
        )

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        match self.lumen_kind:
            case "straight-cylinder":
                radius, unit_axis, center, length = self._straight_params(state)
                if length is None:
                    raise NotImplementedError(
                        "Infinite straight VesselLumen does not provide a finite boundary atlas."
                    )
                return BoundaryAtlas(
                    _VesselStraightBoundaryMap(center, unit_axis, length, radius),
                    physical_tags=("wall",),
                    orientation=jnp.asarray([-1.0], dtype=jnp.float64),
                    source_entity_ids=jnp.asarray([0], dtype=jnp.int32),
                    source_id=self.source_id,
                )
            case "curved-spline":
                radius, knots_c, ctrl_c, knots_r, ctrl_r = self._spline_params(state)
                return BoundaryAtlas(
                    _VesselSplineBoundaryMap(
                        knots_c,
                        ctrl_c,
                        knots_r,
                        ctrl_r,
                        radius,
                        radius_degree=self.radius_degree,
                    ),
                    physical_tags=("wall",),
                    orientation=jnp.asarray([-1.0], dtype=jnp.float64),
                    source_entity_ids=jnp.asarray([0], dtype=jnp.int32),
                    source_id=self.source_id,
                )
            case _:
                assert_never(self.lumen_kind)


__all__ = [
    "Capsule",
    "FilamentCapKind",
    "FilamentHandedness",
    "HelicalFilament",
    "HelicalScrew",
    "HelicalScrewStarts",
    "VesselLumen",
    "VesselLumenKind",
]
