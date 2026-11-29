#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Per-carrier analytic curve and surface projection kernels and frame helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, floor, pi, tau
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from ...linalg._exact import (
    ExactLinearFactorization,
    factor_exact,
)
from ...linalg._hermitian_spectral import fraction_sqrt_interval
from .._atlas import _CoarseChordPlan, TrimEnclosures
from .._interval_enclosure import PreparedIntervalFunction
from .._planar_embedding import PlanarEmbedding
from .._rational import (
    binary64_dot,
    binary64_matmul,
    binary64_norm,
    fraction_endpoint,
    rational_cross,
    rational_dot,
    rational_vector,
)
from ._bspline_ops import eval_surface_patch_jacobian_host
from ._host_program import prepare_host_program
from ._intersection_projection import _IntersectionPreparation, _prepare_intersection
from ._model import BRepModel
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    ExactLineCurve,
    ExtrusionSurface,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._projection_contracts import (
    BRepProjectionPolicy,
    BRepProjectionStatus,
)
from ._tspline import TSplineSurfacePatch


_UNIQUE = int(BRepProjectionStatus.UNIQUE)
_SEAM = int(BRepProjectionStatus.SEAM)
_AMBIGUOUS = int(BRepProjectionStatus.AMBIGUOUS)
_SINGULAR = int(BRepProjectionStatus.SINGULAR)
_FAILED = int(BRepProjectionStatus.FAILED)
_UNRESOLVED = int(BRepProjectionStatus.UNRESOLVED)
_NON_ISOLATED = int(BRepProjectionStatus.NON_ISOLATED)
_NAN3 = np.full((3,), np.nan, dtype=np.float64)
_NAN2 = np.full((2,), np.nan, dtype=np.float64)
_NAN_FRAME3 = np.full((2, 3), np.nan, dtype=np.float64)

_IDENTITY_ROTATION = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_ZERO_TRANSLATION = (0.0, 0.0, 0.0)
_HOST_FAST_PATCHES = (
    PlanePatch,
    BSplineSurfacePatch,
)


def _evaluate_patch(patch: AbstractSurfacePatch, parameters: Array, /) -> Array:
    return patch.evaluate(parameters)


def _evaluate_curve(curve: AbstractCurve, parameter: Array, /) -> Array:
    return curve.evaluate(parameter)


_patch_jacobian = eqx.filter_jit(jax.jacfwd(_evaluate_patch, argnums=1))
_curve_derivative = eqx.filter_jit(jax.jacfwd(_evaluate_curve, argnums=1))


@dataclass(frozen=True, slots=True)
class _Occurrence:
    path: tuple[str, ...]
    solid: int
    rotation: tuple[tuple[float, ...], ...]
    translation: tuple[float, ...]
    exact_matrix: tuple[tuple[Fraction, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class _BoundaryEntity:
    entity_id: str
    dimension: int
    index: int
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _AffineProjectionFrame:
    origin: tuple[ExactScalar, ...]
    first: tuple[ExactScalar, ...]
    second: tuple[ExactScalar, ...]
    gram_determinant: ExactScalar
    factorization: ExactLinearFactorization[ExactScalar] | None


@dataclass(slots=True)
class _ProjectionPreparation:
    """Source-bound reusable proof preparation; no query coordinates are retained."""

    model: BRepModel
    boxes: dict[int, np.ndarray]
    enclosures: dict[int, TrimEnclosures] = field(default_factory=dict)
    coarse_chords: dict[int, _CoarseChordPlan | None] = field(default_factory=dict)
    torus_distances: dict[int, _TorusDistancePreparation | None] = field(
        default_factory=dict
    )
    lifts: dict[tuple[int, int], bool] = field(default_factory=dict)
    angle_bounds: dict[int, tuple[float, float] | None] = field(default_factory=dict)
    faces: dict[int, _PreparedFace] = field(default_factory=dict)
    orientations: dict[tuple[int, int], float] = field(default_factory=dict)
    edges: dict[int, _PreparedEdge] = field(default_factory=dict)
    segment_distances: dict[int, _SegmentDistancePreparation | None] = field(
        default_factory=dict
    )
    arc_distances: dict[int, _ArcDistancePreparation | None] = field(default_factory=dict)
    plane_jacobians: dict[int, np.ndarray] = field(default_factory=dict)
    line_derivatives: dict[int, np.ndarray] = field(default_factory=dict)
    circle_endpoints: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    circle_endpoint_derivatives: dict[tuple[int, bool], np.ndarray] = field(
        default_factory=dict
    )
    curve_programs: dict[int, PreparedIntervalFunction | None] = field(
        default_factory=dict
    )
    patch_programs: dict[int, PreparedIntervalFunction | None] = field(
        default_factory=dict
    )
    frame_programs: dict[int, PreparedIntervalFunction | None] = field(
        default_factory=dict
    )
    intersections: dict[int, _IntersectionPreparation | None] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class _PreparedEdge:
    ranges: tuple[float, float]
    origin: np.ndarray | None
    direction: np.ndarray | None
    squared: float
    axes: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True)
class _SegmentDistancePreparation:
    origin: tuple[ExactScalar, ...]
    direction: tuple[ExactScalar, ...]
    squared: ExactScalar
    first: Fraction
    last: Fraction


@dataclass(frozen=True, slots=True)
class _ArcDistancePreparation:
    center: tuple[Fraction, ...]
    first: tuple[Fraction, ...]
    normal: tuple[Fraction, ...]
    radius: Fraction
    deviation: Fraction
    normal_squared: Fraction
    first_squared: Fraction
    rejected: tuple[Fraction, ...]
    rejected_squared: Fraction
    endpoint_trig: tuple[tuple[Any, Any], tuple[Any, Any]]


@dataclass(frozen=True, slots=True)
class _PreparedFace:
    bounds: np.ndarray
    origin: np.ndarray | None
    axes: tuple[np.ndarray, ...]
    valid_frame: bool
    axis_squared: float
    radii: tuple[float, ...]
    full_rectangle: bool
    natural_rectangle: bool
    full_periods: tuple[bool, bool]
    circle_frame: _CircleRevolutionFrame | None


@dataclass(frozen=True, slots=True)
class _Hit:
    dimension: int
    index: int
    point: np.ndarray
    parameters: np.ndarray
    lower: float
    upper: float
    status: int
    normal: np.ndarray
    tangents: np.ndarray
    path: tuple[str, ...]
    piece_id: tuple[object, ...] | None = None
    root_id: tuple[object, ...] | None = None
    pending_frame: bool = False
    pending_point: bool = False
    unrealized_candidate: bool = False


@dataclass(frozen=True, slots=True)
class _ProjectionContext:
    """Per-face projection request context shared across carrier and trim helpers."""

    model: BRepModel
    face: int
    patch: AbstractSurfacePatch
    point: np.ndarray
    path: tuple[str, ...]
    orientation: float
    policy: BRepProjectionPolicy
    embedding: PlanarEmbedding | None
    affine_frame: _AffineProjectionFrame | None
    enclosures: dict[int, TrimEnclosures] | None
    lifts: dict[tuple[int, int], bool] | None
    boxes: dict[int, np.ndarray] | None
    distance_threshold: float | None
    angle_bounds: dict[int, tuple[float, float] | None] | None
    defer_frame: bool
    defer_candidate: bool
    prepared: _PreparedFace
    preparation: _ProjectionPreparation | None


@dataclass(frozen=True, slots=True)
class _CarrierCandidate:
    """Closest-point candidate produced by a surface carrier kernel before trim checks."""

    uv: np.ndarray
    candidate: np.ndarray
    carrier_distance: tuple[float, float]
    exact_uv: tuple[ExactScalar, ExactScalar] | None = None
    deferred_candidate_uv: np.ndarray | None = None
    nonisolated: bool = False
    affine_spline: bool = False
    rectangle_closest: bool = False
    affine_distance_squared: ExactScalar | None = None


def _distance_bounds(first: np.ndarray, second: np.ndarray, /) -> tuple[float, float]:
    """Enclose the distance between two binary64 points.

    The difference, squares, sum and square root are IEEE operations on the
    points themselves, a few rounding units of the distance; the absolute floor
    of the pad covers underflow. Only for points that are themselves the
    compared locations (vertices, box corners), never for evaluated candidates.
    """
    distance = float(binary64_norm(first - second))
    scale = max(
        1.0,
        float(np.max(np.abs(first), initial=0.0)),
        float(np.max(np.abs(second), initial=0.0)),
        distance,
    )
    error = 64.0 * np.finfo(np.float64).eps * scale
    return max(0.0, float(np.nextafter(distance - error, -np.inf))), float(
        np.nextafter(distance + error, np.inf)
    )


def _exact_point_distance_upper(first: np.ndarray, second: np.ndarray, /) -> float:
    """Outward upper distance between the exact values of two binary64 points."""
    squared = sum(
        (
            (Fraction.from_float(float(a)) - Fraction.from_float(float(b))) ** 2
            for a, b in zip(first, second, strict=True)
        ),
        Fraction(0),
    )
    upper = fraction_sqrt_interval(squared)[1]
    return fraction_endpoint(upper, upper=True, saturate=True)


def _map_frame(frame: np.ndarray, matrix: np.ndarray, /) -> np.ndarray:
    """Map each defined frame vector by ``matrix``; undefined vectors stay NaN.

    Frames are partially defined by contract: an edge hit carries its curve
    tangent and an undefined second slot, so definedness is per vector.
    """
    mapped = np.full((*frame.shape[:-1], matrix.shape[1]), np.nan, dtype=np.float64)
    defined = np.all(np.isfinite(frame), axis=-1)
    mapped[defined] = binary64_matmul(frame[defined], matrix)
    return mapped


def _unresolved(dimension: int, index: int, path: tuple[str, ...] = ()) -> _Hit:
    return _Hit(
        dimension,
        index,
        _NAN3.copy(),
        _NAN2.copy(),
        0.0,
        np.inf,
        _UNRESOLVED,
        _NAN3.copy(),
        _NAN_FRAME3.copy(),
        path,
    )


def _bounded_unresolved_face(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    previous: _Hit,
    source_box: np.ndarray | None,
    /,
) -> _Hit:
    """Retain distance proofs independently of nearest-point resolution."""
    from ._repair_annulus_projection import project_annulus, recognize_annulus
    from ._repair_torus_projection import (
        recognize_torus_strip,
        torus_strip_distance_bounds,
    )

    lower, upper = previous.lower, previous.upper
    if source_box is not None and np.all(np.isfinite(source_box)):
        closest = np.clip(point, source_box[0], source_box[1])
        lower = max(lower, _distance_bounds(point, closest)[0])
    bounds: tuple[float, float] | None = None
    patch = model.patches[face]
    if isinstance(patch, PlanePatch):
        annulus = recognize_annulus(model, face)
        if annulus is not None:
            evidence = project_annulus(annulus, point)
            if evidence is not None:
                bounds = evidence.lower, evidence.upper
    elif isinstance(patch, TorusPatch):
        strip = recognize_torus_strip(model, face)
        if strip is not None:
            bounds = torus_strip_distance_bounds(strip, point)
    if bounds is not None:
        lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
    if lower == previous.lower and upper == previous.upper:
        return previous
    return _Hit(
        2,
        face,
        _NAN3.copy(),
        _NAN2.copy(),
        lower,
        upper,
        _UNRESOLVED,
        _NAN3.copy(),
        _NAN_FRAME3.copy(),
        previous.path,
        previous.piece_id,
        previous.root_id,
    )


def _failed(ambient: int, /) -> _Hit:
    return _Hit(
        -1,
        -1,
        np.full((ambient,), np.nan, dtype=np.float64),
        _NAN2.copy(),
        0.0,
        np.inf,
        _FAILED,
        np.full((ambient,), np.nan, dtype=np.float64),
        np.full((2, ambient), np.nan, dtype=np.float64),
        (),
    )


@dataclass(frozen=True)
class _CircleRevolutionFrame:
    """Meridian coordinates of a circle profile whose plane contains the axis.

    A profile point is ``origin + x meridian + y axis`` with
    ``(x, y) = center + radius (cos t first + sin t second)``; the revolution
    turns it to ``origin + x (cos u meridian + sin u binormal) + y axis``.
    """

    origin: np.ndarray
    axis: np.ndarray
    meridian: np.ndarray
    binormal: np.ndarray
    center: np.ndarray
    first: np.ndarray
    second: np.ndarray
    radius: float

    def profile(self, parameter: float, /) -> np.ndarray:
        return self.center + self.radius * (
            np.cos(parameter) * self.first + np.sin(parameter) * self.second
        )

    def turned(self, angle: float, /) -> np.ndarray:
        return np.cos(angle) * self.meridian + np.sin(angle) * self.binormal


def _circle_revolution_frame(
    patch: RevolutionSurface, /
) -> _CircleRevolutionFrame | None:
    curve = patch.curve
    if not isinstance(curve, CircleCurve):
        return None
    tolerance = 256.0 * np.finfo(np.float64).eps
    axis = np.asarray(patch.axis_direction, dtype=np.float64)
    origin = np.asarray(patch.axis_origin, dtype=np.float64)
    first = np.asarray(curve.first_axis, dtype=np.float64)
    second = np.asarray(curve.second_axis, dtype=np.float64)
    center = np.asarray(curve.center, dtype=np.float64) - origin
    radius = float(np.asarray(curve.radius))
    normal = np.cross(first, second)
    scale = max(1.0, float(np.max(np.abs(center))), radius)
    if (
        not radius > 0.0
        or abs(float(binary64_dot(axis, axis)) - 1.0) > tolerance
        or abs(float(binary64_dot(first, first)) - 1.0) > tolerance
        or abs(float(binary64_dot(second, second)) - 1.0) > tolerance
        or abs(float(binary64_dot(first, second))) > tolerance
        or abs(float(binary64_dot(normal, axis))) > tolerance
        or abs(float(binary64_dot(normal, center))) > tolerance * scale
    ):
        return None
    meridian = np.cross(normal, axis)
    meridian /= binary64_norm(meridian)
    return _CircleRevolutionFrame(
        origin,
        axis,
        meridian,
        np.cross(axis, meridian),
        np.asarray((binary64_dot(center, meridian), binary64_dot(center, axis))),
        np.asarray((binary64_dot(first, meridian), binary64_dot(first, axis))),
        np.asarray((binary64_dot(second, meridian), binary64_dot(second, axis))),
        radius,
    )


def _circle_revolution_closest(
    patch: RevolutionSurface,
    bounds: np.ndarray,
    point: np.ndarray,
    frame: _CircleRevolutionFrame | None,
    /,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Closest point of a circle-profile revolution chart rectangle to ``point``.

    The distance from the point at meridian coordinates ``(rho, z)`` to the
    turned profile point ``(x(t), y(t))`` is least at the turn aligning their
    meridian half-planes, where it is the meridian distance from
    ``(sign(x(t)) rho, z)`` to the profile point. The closest point of the
    whole revolution is therefore the closer of the profile-circle points
    nearest to ``(rho, z)`` and ``(-rho, z)``. A tied closest point outside the
    chart's profile interval is not on the face; the face-closest point is a
    tied one inside it, and none inside leaves the query unresolved (the angle
    is checked against the rectangle by the caller). A point whose closest set
    is a circle about the axis or a whole profile returns a representative with
    the non-isolated flag.
    """
    if frame is None:
        return None
    relative = point - frame.origin
    height = float(binary64_dot(relative, frame.axis))
    radial = relative - height * frame.axis
    rho = float(binary64_norm(radial))
    angle = (
        float(bounds[0, 0])
        if rho == 0.0
        else float(
            np.arctan2(
                binary64_dot(radial, frame.binormal), binary64_dot(radial, frame.meridian)
            )
        )
    )
    period = patch.periods[1]
    first_parameter, last_parameter = (float(value) for value in bounds[:, 1])
    tolerance = (
        256.0
        * np.finfo(np.float64).eps
        * max(1.0, float(np.max(np.abs(relative))), frame.radius)
    )
    options: list[tuple[float, float | None, bool]] = []
    for sign in (1.0, -1.0):
        offset = np.asarray((sign * rho, height)) - frame.center
        length = float(binary64_norm(offset))
        if length == 0.0:
            # Every profile point is equidistant.
            options.append((frame.radius, first_parameter, True))
            continue
        parameter: float | None = float(
            np.arctan2(
                binary64_dot(offset, frame.second), binary64_dot(offset, frame.first)
            )
        )
        if period is not None:
            parameter = _periodic_parameter(
                parameter, first_parameter, last_parameter, period
            )
        elif not first_parameter <= parameter <= last_parameter:
            parameter = None
        options.append((abs(length - frame.radius), parameter, False))
    nearest = min(distance for distance, _, _ in options)
    closest = [
        (parameter, whole)
        for distance, parameter, whole in options
        if distance <= nearest + tolerance and parameter is not None
    ]
    if not closest:
        return None
    located: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for parameter, whole in closest:
        profile = frame.profile(parameter)
        turn = angle if rho == 0.0 or profile[0] >= 0.0 else angle + pi
        spatial = frame.origin + profile[0] * frame.turned(turn) + profile[1] * frame.axis
        around_axis = rho == 0.0 and abs(float(profile[0])) > tolerance
        located.append(
            (
                np.asarray((turn, parameter), dtype=np.float64),
                spatial,
                whole or around_axis,
            )
        )
    uv, expected, nonisolated = located[0]
    if any(binary64_norm(value - expected) > tolerance for _, value, _ in located[1:]):
        return None
    candidate = np.asarray(
        patch.evaluate(jnp.asarray(uv, dtype=jnp.float64)), dtype=np.float64
    )
    if binary64_norm(candidate - expected) > tolerance:
        return None
    return uv, candidate, nonisolated


def _circle_revolution_normal(
    patch: RevolutionSurface,
    parameters: np.ndarray,
    profile_interval: tuple[float, float],
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Regular normal and turn tangent of a circle-profile revolution chart.

    ``X_u x X_v`` is ``x(t)`` times the turned profile normal, which stays
    regular on the axis where ``x`` vanishes. ``x`` keeps one sign over the
    open profile interval of a chart that does not cross the axis; its sign at
    the interval midpoint orients the normal also at an axis point.
    """
    frame = _circle_revolution_frame(patch)
    if frame is None:
        return None
    angle, parameter = (float(value) for value in parameters)
    middle = 0.5 * (profile_interval[0] + profile_interval[1])
    side = float(np.sign(frame.profile(middle)[0]))
    if side == 0.0:
        return None
    derivative = frame.radius * (
        -np.sin(parameter) * frame.first + np.cos(parameter) * frame.second
    )
    # (a . q') w - (w . q') a in meridian coordinates, turned by the angle.
    turned = frame.turned(angle)
    normal = side * (derivative[1] * turned - derivative[0] * frame.axis)
    length = float(binary64_norm(normal))
    if not length > 0.0:
        return None
    tangent = -np.sin(angle) * frame.meridian + np.cos(angle) * frame.binormal
    return normal / length, tangent


def _face_normal_and_frame(
    patch: AbstractSurfacePatch,
    parameters: np.ndarray,
    orientation: float,
    /,
    *,
    embedding: PlanarEmbedding | None,
    profile_interval: tuple[float, float] | None = None,
    jacobian: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if jacobian is None:
        if isinstance(patch, _HOST_FAST_PATCHES):
            jacobian = eval_surface_patch_jacobian_host(
                patch, np.asarray(parameters, dtype=np.float64).reshape((1, 2))
            )[0]
        else:
            jacobian = np.asarray(
                _patch_jacobian(patch, jnp.asarray(parameters, dtype=jnp.float64)),
                dtype=np.float64,
            )
    normal = np.cross(jacobian[:, 0], jacobian[:, 1])
    length = float(binary64_norm(normal))
    if not np.isfinite(length) or length <= 128.0 * np.finfo(np.float64).eps:
        if isinstance(patch, SpherePatch):
            longitude, latitude = (float(value) for value in parameters)
            first_axis = np.asarray(patch.first_axis, dtype=np.float64)
            second_axis = np.asarray(patch.second_axis, dtype=np.float64)
            third_axis = np.asarray(patch.axis, dtype=np.float64)
            radial = (
                np.cos(latitude) * np.cos(longitude) * first_axis
                + np.cos(latitude) * np.sin(longitude) * second_axis
                + np.sin(latitude) * third_axis
            )
            radial_length = float(binary64_norm(radial))
            if radial_length > 0.0 and np.isfinite(radial_length):
                normal = orientation * radial / radial_length
                first = -np.sin(longitude) * first_axis + np.cos(longitude) * second_axis
                first /= binary64_norm(first)
                frame = np.stack((first, np.cross(normal, first)))
                if embedding is None:
                    return normal, frame, True
                basis = np.stack((embedding.x_axis, embedding.y_axis), axis=1)
                return np.full((2,), np.nan), binary64_matmul(frame, basis), True
        if isinstance(patch, RevolutionSurface) and profile_interval is not None:
            regular = _circle_revolution_normal(patch, parameters, profile_interval)
            if regular is not None:
                direction, first = regular
                normal = orientation * direction
                frame = np.stack((first, np.cross(normal, first)))
                if embedding is None:
                    return normal, frame, True
                basis = np.stack((embedding.x_axis, embedding.y_axis), axis=1)
                return np.full((2,), np.nan), binary64_matmul(frame, basis), True
        if embedding is not None:
            return np.full((2,), np.nan), np.full((2, 2), np.nan), False
        return _NAN3.copy(), _NAN_FRAME3.copy(), False
    normal = orientation * normal / length
    first_length = float(binary64_norm(jacobian[:, 0]))
    if first_length <= 128.0 * np.finfo(np.float64).eps:
        first = jacobian[:, 1] / binary64_norm(jacobian[:, 1])
    else:
        first = jacobian[:, 0] / first_length
    second = np.cross(normal, first)
    frame = np.stack((first, second))
    if embedding is None:
        return normal, frame, True
    return (
        np.full((2,), np.nan),
        binary64_matmul(frame, np.stack((embedding.x_axis, embedding.y_axis), axis=1)),
        True,
    )


def _regular_face_frames(
    jacobians: np.ndarray, orientation: float, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Batch regular frames whose operations cannot overflow or underflow."""
    if (
        jacobians.ndim != 3
        or jacobians.shape[1:] != (3, 2)
        or orientation not in (-1.0, 1.0)
        or not np.all(np.isfinite(jacobians))
    ):
        return None
    # A nonzero binary64 input in [2**-128, 2**128] is a multiple of
    # 2**-180. Cross-product components are therefore zero or at least
    # 2**-360; their squares are normal and cannot overflow. With regular
    # lengths, the normalized components' products and differences are zero
    # or above 2**-932, so the ordered scalar operations have no underflow.
    magnitude = np.abs(jacobians)
    eligible = np.all(
        (magnitude <= 2.0**128) & ((magnitude >= 2.0**-128) | (jacobians == 0.0)),
        axis=(1, 2),
    )
    selected = np.flatnonzero(eligible)
    if not selected.size:
        return None
    values = jacobians[selected]
    first, second = values[:, :, 0], values[:, :, 1]
    normal = np.stack(
        (
            first[:, 1] * second[:, 2] - first[:, 2] * second[:, 1],
            first[:, 2] * second[:, 0] - first[:, 0] * second[:, 2],
            first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0],
        ),
        axis=1,
    )
    squared = normal * normal
    length = np.sqrt((squared[:, 0] + squared[:, 1]) + squared[:, 2])
    first_squared = first * first
    first_length = np.sqrt(
        (first_squared[:, 0] + first_squared[:, 1]) + first_squared[:, 2]
    )
    tolerance = 128.0 * np.finfo(np.float64).eps
    regular = (length > tolerance) & (first_length > tolerance)
    eligible[selected[~regular]] = False
    selected = selected[regular]
    if not selected.size:
        return None
    normal = orientation * normal[regular] / length[regular, None]
    first = first[regular] / first_length[regular, None]
    normals = np.empty((len(jacobians), 3), dtype=np.float64)
    tangents = np.empty((len(jacobians), 2, 3), dtype=np.float64)
    normals[selected] = normal
    second = np.stack(
        (
            normal[:, 1] * first[:, 2] - normal[:, 2] * first[:, 1],
            normal[:, 2] * first[:, 0] - normal[:, 0] * first[:, 2],
            normal[:, 0] * first[:, 1] - normal[:, 1] * first[:, 0],
        ),
        axis=1,
    )
    tangents[selected] = np.stack((first, second), axis=1)
    return eligible, normals, tangents


def _periodic_parameter(
    value: float, first: float, last: float, period: float, /
) -> float | None:
    if last - first > period * (1.0 + 128.0 * np.finfo(np.float64).eps):
        return None
    low = ceil((first - value) / period)
    high = floor((last - value) / period)
    if low > high:
        return None
    return value + low * period


def _periodic_landmark(
    parameters: np.ndarray,
    bounds: np.ndarray,
    periods: tuple[float | None, float | None],
    /,
) -> bool:
    """Retain the original carrier point at periodic boundaries and neighbors."""
    for axis, period in enumerate(periods):
        if period is None:
            continue
        first, last = float(bounds[0, axis]), float(bounds[1, axis])
        anchors = (0.0, 0.5 * period, period, first, last, first + 0.5 * (last - first))
        for anchor in anchors:
            if parameters[axis] in (
                anchor,
                np.nextafter(anchor, -np.inf),
                np.nextafter(anchor, np.inf),
            ):
                return True
    return False


def _prepare_edge(model: BRepModel, edge: int, /) -> _PreparedEdge:
    geometry = model.geometry
    curve = geometry.curves[geometry.edge_curves[edge]]
    ranges = np.asarray(geometry.edge_ranges[edge], dtype=np.float64)
    origin = None
    direction = None
    squared = 0.0
    axes: tuple[np.ndarray, ...] = ()
    if isinstance(curve, LineCurve):
        origin = np.asarray(curve.origin, dtype=np.float64)
        direction = np.asarray(curve.direction, dtype=np.float64)
    elif isinstance(curve, ExactLineCurve):
        origin = np.asarray(curve.first, dtype=np.float64)
        direction = np.asarray(curve.last - curve.first, dtype=np.float64)
    elif isinstance(curve, CircleCurve):
        origin = np.asarray(curve.center, dtype=np.float64)
        axes = (np.asarray(curve.first_axis), np.asarray(curve.second_axis))
    if direction is not None:
        squared = float(binary64_dot(direction, direction))
    return _PreparedEdge(
        (float(ranges[0]), float(ranges[1])), origin, direction, squared, axes
    )


def _line_curve_hit(
    model: BRepModel,
    edge: int,
    point: np.ndarray,
    path: tuple[str, ...],
    policy: BRepProjectionPolicy,
    /,
    *,
    frame: bool = True,
    distance_threshold: float | None = None,
    preparation: _ProjectionPreparation | None = None,
    defer_point: bool = False,
) -> _Hit:
    geometry = model.geometry
    carrier = geometry.edge_curves[edge]
    if carrier < 0:
        vertex = geometry.edge_vertices[edge][0]
        closest = np.asarray(geometry.vertex_points[vertex], dtype=np.float64)
        lower, upper = _distance_bounds(point, closest)
        return _Hit(
            1,
            edge,
            closest,
            np.asarray((np.nan, np.nan)),
            lower,
            upper,
            _SEAM,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            path,
        )
    from ._intersection_curve import IntersectionCurve

    curve = geometry.curves[carrier]
    if (
        not isinstance(
            curve,
            (LineCurve, ExactLineCurve, CircleCurve, BSplineCurve, IntersectionCurve),
        )
        or curve.ambient_dimension != 3
    ):
        return _unresolved(1, edge, path)
    edge_data = None if preparation is None else preparation.edges.get(edge)
    if edge_data is None:
        edge_data = _prepare_edge(model, edge)
        if preparation is not None:
            preparation.edges[edge] = edge_data
    first, last = edge_data.ranges
    spline_projection = None
    pending_point = False
    if isinstance(curve, (BSplineCurve, IntersectionCurve)):
        if isinstance(curve, IntersectionCurve):
            from ._intersection_projection import project_intersection_curve

            source = None
            if preparation is not None:
                if edge not in preparation.intersections:
                    preparation.intersections[edge] = _prepare_intersection(curve)
                source = preparation.intersections[edge]
                if source is None:
                    return _unresolved(1, edge, path)
            spline_projection = project_intersection_curve(
                curve,
                (first, last),
                point,
                policy,
                edge_range=(first, last),
                preparation=source,
            )
        else:
            from ._spline_projection import project_bspline_curve

            spline_projection = project_bspline_curve(
                curve, (first, last), point, policy, edge_range=(first, last)
            )
        if spline_projection.status in (_UNRESOLVED, _FAILED):
            return _Hit(
                1,
                edge,
                _NAN3.copy(),
                _NAN2.copy(),
                spline_projection.lower,
                spline_projection.upper,
                spline_projection.status,
                _NAN3.copy(),
                _NAN_FRAME3.copy(),
                path,
            )
        if spline_projection.status == _NON_ISOLATED:
            return _Hit(
                1,
                edge,
                _NAN3.copy(),
                _NAN2.copy(),
                spline_projection.lower,
                spline_projection.upper,
                _NON_ISOLATED,
                _NAN3.copy(),
                _NAN_FRAME3.copy(),
                path,
            )
        parameter = spline_projection.parameter
        closest = spline_projection.point
        lower, upper = spline_projection.lower, spline_projection.upper
        status = spline_projection.status
    elif isinstance(curve, (LineCurve, ExactLineCurve)):
        origin, direction, squared = (
            edge_data.origin,
            edge_data.direction,
            edge_data.squared,
        )
        if origin is None or direction is None:
            return _unresolved(1, edge, path)
        if squared <= np.finfo(np.float64).tiny:
            return _unresolved(1, edge, path)
        parameter = float(
            np.clip(binary64_dot(point - origin, direction) / squared, first, last)
        )
        pending_point = defer_point
        closest = (
            _NAN3.copy()
            if pending_point
            else np.asarray(curve.evaluate(jnp.asarray(parameter)), dtype=np.float64)
        )
        segment = _segment_distance(
            curve, point, (first, last), edge=edge, preparation=preparation
        )
        if segment is None:
            return _unresolved(1, edge, path)
        lower, upper = segment
        status = _SEAM if parameter == first or parameter == last else _UNIQUE
    else:
        if edge_data.origin is None:
            return _unresolved(1, edge, path)
        relative = point - edge_data.origin
        x = float(binary64_dot(relative, edge_data.axes[0]))
        y = float(binary64_dot(relative, edge_data.axes[1]))
        if x == 0.0 and y == 0.0:
            around = _arc_distance(
                curve, point, (first, last, first), edge=edge, preparation=preparation
            )
            if around is None:
                return _unresolved(1, edge, path)
            return _Hit(
                1,
                edge,
                _NAN3.copy(),
                _NAN2.copy(),
                around[0],
                around[1],
                _NON_ISOLATED,
                _NAN3.copy(),
                _NAN_FRAME3.copy(),
                path,
            )
        candidate = float(np.arctan2(y, x))
        parameter = _periodic_parameter(candidate, first, last, tau)
        if parameter is None:
            endpoints = (first, last)
            values = (
                None if preparation is None else preparation.circle_endpoints.get(edge)
            )
            if values is None:
                # Endpoint comparisons choose the active trim; retain the fixed
                # scalar realization rather than substitute interval endpoints.
                values = tuple(
                    np.asarray(curve.evaluate(jnp.asarray(value)), dtype=np.float64)
                    for value in endpoints
                )
                if preparation is not None:
                    preparation.circle_endpoints[edge] = (values[0], values[1])
            offsets = tuple(value - point for value in values)
            nearest = int(np.argmin([binary64_dot(offset, offset) for offset in offsets]))
            parameter = endpoints[nearest]
            closest = values[nearest]
        else:
            pending_point = defer_point
            closest = (
                _NAN3.copy()
                if pending_point
                else np.asarray(curve.evaluate(jnp.asarray(parameter)), dtype=np.float64)
            )
        arc = _arc_distance(
            curve, point, (first, last, parameter), edge=edge, preparation=preparation
        )
        if arc is None:
            return _unresolved(1, edge, path)
        lower, upper = arc
        status = _SEAM if parameter == first or parameter == last else _UNIQUE
    parameter = float(parameter)
    tangents = _NAN_FRAME3.copy()
    # A hit certified beyond the caller's radius is discarded with its frame.
    if frame and not (distance_threshold is not None and lower > distance_threshold):
        derivative = (
            preparation.line_derivatives.get(edge)
            if preparation is not None and isinstance(curve, (LineCurve, ExactLineCurve))
            else None
        )
        endpoint_key = (
            (edge, parameter == last)
            if isinstance(curve, CircleCurve) and parameter in (first, last)
            else None
        )
        if derivative is None and preparation is not None and endpoint_key is not None:
            derivative = preparation.circle_endpoint_derivatives.get(endpoint_key)
        if (
            derivative is None
            and spline_projection is not None
            and spline_projection.tangent is not None
            and np.all(np.isfinite(spline_projection.tangent))
            and np.any(spline_projection.tangent != 0.0)
        ):
            derivative = spline_projection.tangent
        if derivative is None:
            derivative = np.asarray(
                _curve_derivative(curve, jnp.asarray(parameter)),
                dtype=np.float64,
            )
            if preparation is not None and isinstance(curve, (LineCurve, ExactLineCurve)):
                preparation.line_derivatives[edge] = derivative
            if preparation is not None and endpoint_key is not None:
                preparation.circle_endpoint_derivatives[endpoint_key] = derivative
        derivative_length = float(binary64_norm(derivative))
        tangent = derivative / derivative_length if derivative_length else _NAN3.copy()
        tangents = np.stack((tangent, _NAN3))
        if derivative_length == 0.0 and status != _AMBIGUOUS:
            status = _SINGULAR
    return _Hit(
        1,
        edge,
        closest,
        np.asarray((parameter, np.nan)),
        lower,
        upper,
        status,
        _NAN3.copy(),
        tangents,
        path,
        None if spline_projection is None else spline_projection.piece_id,
        None if spline_projection is None else spline_projection.root_id,
        pending_point=pending_point,
    )


def _tspline_affine_plane(
    patch: AbstractSurfacePatch, /
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]] | None:
    """Prove that every exact T-spline extraction piece is one affine map."""
    from ._tspline import TSplineSurfacePatch

    if not isinstance(patch, TSplineSurfacePatch):
        return None
    patch.validate_exact_transfer_chain()
    common_weight: Fraction | None = None
    affine: (
        tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]] | None
    ) = None
    for extraction in patch.realization.extractions:
        bounds = extraction.parameter_bounds
        u0, u1, v0, v1 = bounds
        if u0 >= u1 or v0 >= v1:
            return None
        coefficients = patch.realization.exact_homogeneous_piece(
            extraction.piece_id, patch.exact_target_homogeneous
        )
        weights = tuple(row[3] for row in coefficients)
        if (
            not weights
            or weights[0] <= 0
            or any(value != weights[0] for value in weights)
        ):
            return None
        if common_weight is None:
            common_weight = weights[0]
        elif common_weight != weights[0]:
            return None
        controls = tuple(
            tuple(value / weights[0] for value in row[:3]) for row in coefficients
        )
        origin_control = controls[0]
        u_axis = tuple(
            (controls[12][axis] - origin_control[axis]) / (u1 - u0) for axis in range(3)
        )
        v_axis = tuple(
            (controls[3][axis] - origin_control[axis]) / (v1 - v0) for axis in range(3)
        )
        origin = tuple(
            origin_control[axis] - u_axis[axis] * u0 - v_axis[axis] * v0
            for axis in range(3)
        )
        candidate = origin, u_axis, v_axis
        if affine is None:
            affine = candidate
        elif affine != candidate:
            return None
        for index, control in enumerate(controls):
            u = u0 + Fraction(index // 4, 3) * (u1 - u0)
            v = v0 + Fraction(index % 4, 3) * (v1 - v0)
            expected = tuple(
                origin[axis] + u_axis[axis] * u + v_axis[axis] * v for axis in range(3)
            )
            if control != expected:
                return None
    if affine is None:
        return None
    _, first, second = affine
    first_norm = sum((value * value for value in first), Fraction(0))
    second_norm = sum((value * value for value in second), Fraction(0))
    mixed = sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))
    if first_norm * second_norm - mixed * mixed <= 0:
        return None
    return affine


def _prepare_affine_projection_frame(
    patch: AbstractSurfacePatch, /
) -> _AffineProjectionFrame | None:
    if isinstance(patch, PlanePatch):
        origin, first, second = (
            tuple(Fraction.from_float(float(value)) for value in np.asarray(vector))
            for vector in (patch.origin, patch.first_axis, patch.second_axis)
        )
    elif isinstance(patch, TSplineSurfacePatch):
        frame = _tspline_affine_plane(patch)
        if frame is None:
            return None
        origin, first, second = frame
    elif isinstance(patch, ExtrusionSurface) and isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        if isinstance(patch.curve, LineCurve):
            origin, first = patch.curve.origin_exact, patch.curve.direction_exact
        else:
            origin = patch.curve.first_exact
            first = tuple(
                last - start
                for start, last in zip(
                    patch.curve.first_exact,
                    patch.curve.last_exact,
                    strict=True,
                )
            )
        second = tuple(
            Fraction.from_float(float(value)) for value in np.asarray(patch.direction)
        )
    else:
        return None

    def dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    gram = (
        (dot(first, first), dot(first, second)),
        (dot(first, second), dot(second, second)),
    )
    try:
        factorization = factor_exact(gram)
    except ValueError:
        return _AffineProjectionFrame(origin, first, second, Fraction(0), None)
    determinant = factorization.determinant
    if determinant <= 0:
        return _AffineProjectionFrame(origin, first, second, determinant, None)
    return _AffineProjectionFrame(origin, first, second, determinant, factorization)


def _project_affine_frame_exact(
    frame: _AffineProjectionFrame,
    query: tuple[ExactScalar, ExactScalar, ExactScalar],
    /,
) -> (
    tuple[
        tuple[ExactScalar, ExactScalar],
        tuple[ExactScalar, ExactScalar, ExactScalar],
        ExactScalar,
    ]
    | None
):
    if frame.factorization is None:
        return None
    relative = (
        query[0] - frame.origin[0],
        query[1] - frame.origin[1],
        query[2] - frame.origin[2],
    )
    right = (
        sum((a * b for a, b in zip(frame.first, relative, strict=True)), Fraction(0)),
        sum((a * b for a, b in zip(frame.second, relative, strict=True)), Fraction(0)),
    )
    solved = frame.factorization.solve(((right[0],), (right[1],)))
    uv = (solved[0][0], solved[1][0])
    closest = (
        frame.origin[0] + uv[0] * frame.first[0] + uv[1] * frame.second[0],
        frame.origin[1] + uv[0] * frame.first[1] + uv[1] * frame.second[1],
        frame.origin[2] + uv[0] * frame.first[2] + uv[1] * frame.second[2],
    )
    squared_distance = sum(
        ((query[axis] - closest[axis]) ** 2 for axis in range(3)),
        Fraction(0),
    )
    return (uv[0], uv[1]), closest, squared_distance


def _project_affine_frame(
    frame: _AffineProjectionFrame,
    point: np.ndarray,
    /,
) -> (
    tuple[
        tuple[ExactScalar, ExactScalar],
        tuple[ExactScalar, ExactScalar, ExactScalar],
        ExactScalar,
    ]
    | None
):
    query = (
        Fraction.from_float(float(point[0])),
        Fraction.from_float(float(point[1])),
        Fraction.from_float(float(point[2])),
    )
    return _project_affine_frame_exact(frame, query)


def _affine_distance_bounds(value: ExactScalar, /) -> tuple[float, float]:
    lower_squared, upper_squared = coefficient_interval(value)
    lower_squared = max(Fraction(0), lower_squared)
    upper_squared = max(Fraction(0), upper_squared)
    lower_root = fraction_sqrt_interval(lower_squared)[0]
    upper_root = fraction_sqrt_interval(upper_squared)[1]
    return (
        fraction_endpoint(lower_root, upper=False, saturate=True),
        fraction_endpoint(upper_root, upper=True, saturate=True),
    )


def _directed_distance(lower: Fraction, upper: Fraction, /) -> tuple[float, float]:
    return (
        fraction_endpoint(max(Fraction(0), lower), upper=False, saturate=True),
        fraction_endpoint(upper, upper=True, saturate=True),
    )


def _root_sum(first: ExactScalar, second: ExactScalar, /) -> tuple[Fraction, Fraction]:
    """Enclose ``sqrt(first) + sqrt(second)`` for nonnegative exact scalars."""
    lower = Fraction(0)
    upper = Fraction(0)
    for value in (first, second):
        value_lower, value_upper = coefficient_interval(value, bits=128)
        lower += fraction_sqrt_interval(max(Fraction(0), value_lower))[0]
        upper += fraction_sqrt_interval(max(Fraction(0), value_upper))[1]
    return lower, upper


def _root_difference(
    first: ExactScalar, second: ExactScalar, /
) -> tuple[Fraction, Fraction] | None:
    """Enclose ``sqrt(first) - sqrt(second)`` for nonnegative exact scalars.

    The conjugate quotient ``(first - second) / (sqrt(first) + sqrt(second))``
    keeps the enclosure width relative to the difference, not to the roots.
    """
    difference = first - second
    if difference == 0:
        return Fraction(0), Fraction(0)
    difference_lower, difference_upper = coefficient_interval(difference, bits=128)
    root_lower, root_upper = _root_sum(first, second)
    if root_lower == 0:
        return None
    quotients = tuple(
        numerator / denominator
        for numerator in (difference_lower, difference_upper)
        for denominator in (root_lower, root_upper)
    )
    return min(quotients), max(quotients)


def _hypotenuse(
    leg: tuple[Fraction, Fraction], other_squared: Fraction, /
) -> tuple[Fraction, Fraction]:
    """Enclose ``sqrt(x^2 + other_squared)`` over ``x`` in ``leg``.

    The root is 1-Lipschitz in ``x``: it is enclosed exactly at the lower leg
    endpoint and widened by the leg width.
    """
    width = leg[1] - leg[0]
    lower, upper = fraction_sqrt_interval(leg[0] * leg[0] + other_squared)
    return lower - width, upper + width


def _origin_segment_distance(
    radial: tuple[Fraction, Fraction],
    height: Fraction,
    rate: tuple[Fraction, Fraction],
    end_height: Fraction,
    /,
) -> tuple[Fraction, Fraction]:
    """Enclose the distance from ``(radial, height)`` to a segment from the origin.

    The segment ends at ``(rate, end_height)``. The distance is 1-Lipschitz in
    the point and in the segment end, so it is enclosed exactly at the lower
    first coordinates and widened by both widths.
    """
    length = rate[0] * rate[0] + end_height * end_height
    fraction = (
        Fraction(0)
        if length == 0
        else min(
            Fraction(1),
            max(Fraction(0), (radial[0] * rate[0] + height * end_height) / length),
        )
    )
    horizontal = radial[0] - fraction * rate[0]
    vertical = height - fraction * end_height
    lower, upper = fraction_sqrt_interval(horizontal * horizontal + vertical * vertical)
    width = radial[1] - radial[0] + rate[1] - rate[0]
    return lower - width, upper + width


def _meridian_segment_distance(
    point: tuple[ExactScalar, ExactScalar],
    start: tuple[ExactScalar, ExactScalar],
    end: tuple[ExactScalar, ExactScalar],
    /,
    *,
    crossing: bool,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction] | None] | None:
    """Enclose the distances from a point to the full turn of a profile segment.

    Each argument is a meridian ``(squared radius, axial height)``. In signed
    radial coordinates with ``start`` on the positive side, the segment ends at
    ``+sqrt(end)``, or at ``-sqrt(end)`` when it is ``crossing`` the axis.
    Turning a profile point at signed radius ``r`` toward the point's
    half-plane or away from it places it at ``|rho - r|`` or ``|-rho - r|`` from
    the point's radius ``rho``, so the full turn's distance is the smaller of
    the signed meridian distances from ``(rho, h)`` (first result) and
    ``(-rho, h)`` (second result). Without a crossing the second is never
    smaller and is ``None``. Radii enter only as conjugate differences or sums
    against ``start``; the distance moves by at most their enclosure widths.
    """
    point_radius = _root_difference(point[0], start[0])
    if crossing:
        end_sum = _root_sum(end[0], start[0])
        end_radius: tuple[Fraction, Fraction] | None = (-end_sum[1], -end_sum[0])
    else:
        end_radius = _root_difference(end[0], start[0])
    heights = tuple(
        coefficient_interval(value - start[1], bits=128) for value in (point[1], end[1])
    )
    if (
        point_radius is None
        or end_radius is None
        or any(lower != upper for lower, upper in heights)
    ):
        return None
    point_height, end_height = heights[0][0], heights[1][0]
    same = _origin_segment_distance(point_radius, point_height, end_radius, end_height)
    if not crossing:
        return same, None
    mirrored_sum = _root_sum(point[0], start[0])
    opposite = _origin_segment_distance(
        (-mirrored_sum[1], -mirrored_sum[0]), point_height, end_radius, end_height
    )
    return same, opposite


def _shadow(values: Sequence[ExactScalar], /) -> tuple[Fraction, ...]:
    """Rational stand-ins of exact scalars: rationals themselves, else a lower end."""
    return tuple(coefficient_interval(value, bits=128)[0] for value in values)


def _norm_upper(values: Sequence[ExactScalar], /) -> Fraction:
    """Rational upper bound of the Euclidean norm of an exact vector."""
    squared = Fraction(0)
    for value in values:
        lower, upper = coefficient_interval(value, bits=128)
        squared += max(-lower, upper) ** 2
    return fraction_sqrt_interval(squared)[1]


def _shadow_deviation(
    exact: Sequence[ExactScalar], shadow: Sequence[Fraction], /
) -> Fraction:
    """Upper bound of ``|exact - shadow|`` for equally long exact and rational vectors."""
    return _norm_upper(
        tuple(value - stand_in for value, stand_in in zip(exact, shadow, strict=True))
    )


def _frame_deviation(
    first: tuple[Fraction, ...],
    second: tuple[Fraction, ...],
    axis: tuple[Fraction, ...],
    /,
) -> Fraction | None:
    """Bound ``hypot(|f - f*|, |s - s*|)`` for an orthonormal frame normal to ``axis``.

    ``f*, s*`` is the Gram-Schmidt frame of ``f, s`` against ``a = axis/|axis|``:
    ``f' = f - (f.a) a``, ``f* = f'/|f'|``, ``s' = s - (s.a) a - (s.f*) f*``,
    ``s* = s'/|s'|``. The parts of ``f - f*`` along ``a`` and ``f'`` are orthogonal,
    so ``|f - f*|^2 = (f.a)^2 + (|f'| - 1)^2``, and ``| |f'| - 1 |`` is at most
    ``| |f'|^2 - 1 |``; likewise ``|s - s*|^2 = (s.a)^2 + (s.f*)^2 + (|s'| - 1)^2``.
    Every square is rational, so no cancellation is rounded. ``None`` when ``f``
    or ``s`` has no part normal to the axis and the preceding vectors.
    """
    axis_squared = rational_dot(axis, axis)
    if not axis_squared > 0:
        return None
    first_axis, second_axis = rational_dot(first, axis), rational_dot(second, axis)
    first_squared = rational_dot(first, first) - first_axis * first_axis / axis_squared
    if not first_squared > 0:
        return None
    cross = rational_dot(first, second) - first_axis * second_axis / axis_squared
    second_squared = (
        rational_dot(second, second)
        - second_axis * second_axis / axis_squared
        - cross * cross / first_squared
    )
    if not second_squared > 0:
        return None
    return fraction_sqrt_interval(
        (first_axis * first_axis + second_axis * second_axis) / axis_squared
        + cross * cross / first_squared
        + (first_squared - 1) ** 2
        + (second_squared - 1) ** 2
    )[1]


def _absolute(lower: Fraction, upper: Fraction, /) -> tuple[Fraction, Fraction]:
    return max(lower, -upper, Fraction(0)), max(abs(lower), abs(upper))


def _cylinder_distance(
    patch: CylinderPatch, point: np.ndarray, height: tuple[float, float], /
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to the cylinder over a height range.

    The exact chart ``o + R (cos u f + sin u s) + v a`` is compared with the
    circular chart ``o~ + R~ (cos u f* + sin u s*) + v a~``: rational stand-ins
    of the exact data and the orthonormal frame ``f*, s*`` of ``f~, s~`` normal
    to ``a~`` (``_frame_deviation``). Over every full-turn parameter pair the
    charts differ by at most ``|o - o~| + |(R f - R~ f~, R s - R~ s~)| +
    max|v| |a - a~| + R~ |(f~ - f*, s~ - s*)|``, which bounds the change of the
    distance to the image. The circular distance is
    ``hypot(rho - R~, (w - v |a~|^2) / |a~|)`` with ``w = (p - o~) . a~``,
    ``rho^2 = |p - o~|^2 - w^2 / |a~|^2`` and the clamped height ``v``.
    """
    origin = _shadow(patch.origin_exact)
    first = _shadow(patch.first_axis_exact)
    second = _shadow(patch.second_axis_exact)
    axis = _shadow(patch.axis_exact)
    (radius,) = _shadow((patch.radius_exact,))
    frame = _frame_deviation(first, second, axis)
    if frame is None or not radius > 0:
        return None
    reach = max(abs(Fraction(height[0])), abs(Fraction(height[1])))
    deviation = (
        _shadow_deviation(patch.origin_exact, origin)
        + _shadow_deviation(
            tuple(
                patch.radius_exact * value
                for value in (*patch.first_axis_exact, *patch.second_axis_exact)
            ),
            tuple(radius * value for value in (*first, *second)),
        )
        + reach * _shadow_deviation(patch.axis_exact, axis)
        + radius * frame
    )
    axis_squared = rational_dot(axis, axis)
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), origin, strict=True)
    )
    axial = rational_dot(relative, axis)
    radial = _root_difference(
        rational_dot(relative, relative) - axial * axial / axis_squared,
        radius * radius,
    )
    if radial is None:
        return None
    clamped = min(Fraction(height[1]), max(Fraction(height[0]), axial / axis_squared))
    offset = axial - clamped * axis_squared
    lower, upper = _hypotenuse(radial, offset * offset / axis_squared)
    return _directed_distance(lower - deviation, upper + deviation)


def _sphere_distance(
    patch: SpherePatch, point: np.ndarray, /
) -> tuple[float, float] | None:
    """Enclose ``| |p - c| - R |``, the distance from ``point`` to the sphere."""
    relative = tuple(
        value - base
        for value, base in zip(
            rational_vector(point),
            rational_vector(np.asarray(patch.center, dtype=np.float64)),
            strict=True,
        )
    )
    radius = Fraction(float(patch.radius))
    radial = _root_difference(rational_dot(relative, relative), radius * radius)
    return None if radial is None else _directed_distance(*_absolute(*radial))


@dataclass(frozen=True, slots=True)
class _TorusDistancePreparation:
    center: tuple[Fraction, ...]
    axis: tuple[Fraction, ...]
    major: Fraction
    minor: Fraction
    axis_squared: Fraction
    deviation: Fraction


def _prepare_torus_distance(patch: TorusPatch, /) -> _TorusDistancePreparation | None:
    center = _shadow(patch.center_exact)
    first = _shadow(patch.first_axis_exact)
    second = _shadow(patch.second_axis_exact)
    axis = _shadow(patch.axis_exact)
    major, minor = _shadow((patch.major_radius_exact, patch.minor_radius_exact))
    frame = _frame_deviation(first, second, axis)
    if frame is None or not major > minor > 0:
        return None
    axis_squared = rational_dot(axis, axis)
    exact_radial = (*patch.first_axis_exact, *patch.second_axis_exact)
    radial = (*first, *second)
    deviation = (
        _shadow_deviation(patch.center_exact, center)
        + _shadow_deviation(
            tuple(patch.major_radius_exact * value for value in exact_radial),
            tuple(major * value for value in radial),
        )
        + _shadow_deviation(
            tuple(patch.minor_radius_exact * value for value in exact_radial),
            tuple(minor * value for value in radial),
        )
        + _shadow_deviation(
            tuple(patch.minor_radius_exact * value for value in patch.axis_exact),
            tuple(minor * value for value in axis),
        )
        + (major + minor) * frame
        + minor * abs(axis_squared - 1)
    )
    return _TorusDistancePreparation(center, axis, major, minor, axis_squared, deviation)


def _torus_distance(
    patch: TorusPatch,
    point: np.ndarray,
    /,
    *,
    prepared: _TorusDistancePreparation | None = None,
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to the torus.

    The exact chart ``c + (M + m cos t)(cos u f + sin u s) + m sin t a`` is
    compared with the ring torus of rational stand-ins ``c~, M~, m~`` and the
    orthonormal frame ``f*, s*, a* = a~/|a~|`` (``_frame_deviation``). Over every
    parameter pair the charts differ by at most ``|c - c~| +
    |(M f - M~ f~, M s - M~ s~)| + |(m f - m~ f~, m s - m~ s~)| + |m a - m~ a~| +
    (M~ + m~) |(f~ - f*, s~ - s*)| + m~ | |a~|^2 - 1 |``, which bounds the change
    of the distance to the image. The ring torus distance is
    ``| hypot(rho - M~, z) - m~ |`` with ``z^2 = w^2 / |a~|^2``,
    ``w = (p - c~) . a~`` and ``rho^2 = |p - c~|^2 - z^2``.
    """
    if prepared is None:
        prepared = _prepare_torus_distance(patch)
    if prepared is None:
        return None
    center, axis = prepared.center, prepared.axis
    major, minor = prepared.major, prepared.minor
    axis_squared, deviation = prepared.axis_squared, prepared.deviation
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), center, strict=True)
    )
    axial = rational_dot(relative, axis)
    height_squared = axial * axial / axis_squared
    ring = _root_difference(
        rational_dot(relative, relative) - height_squared, major * major
    )
    if ring is None:
        return None
    tube_lower, tube_upper = _hypotenuse(ring, height_squared)
    lower, upper = _absolute(tube_lower - minor, tube_upper - minor)
    return _directed_distance(lower - deviation, upper + deviation)


def _rational_unit(vector: tuple[Fraction, ...], /) -> tuple[Fraction, ...] | None:
    """Exactly unit rational vector along ``vector`` up to its length defect.

    Stereographic projection from the pole ``n`` opposite the largest
    coordinate, ``w = (v - (v.n) n) / (1 - v.n)``, and its inverse
    ``(2 w + (|w|^2 - 1) n) / (|w|^2 + 1)`` return a unit vector unchanged and
    any other one exactly unit. ``None`` for the zero vector.
    """
    index = max(range(len(vector)), key=lambda axis: abs(vector[axis]))
    if vector[index] == 0:
        return None
    pole = tuple(
        Fraction(0) if axis != index else Fraction(-1 if vector[index] > 0 else 1)
        for axis in range(len(vector))
    )
    along = rational_dot(vector, pole)
    plane = tuple(
        (value - along * normal) / (1 - along)
        for value, normal in zip(vector, pole, strict=True)
    )
    squared = rational_dot(plane, plane)
    return tuple(
        (2 * value + (squared - 1) * normal) / (squared + 1)
        for value, normal in zip(plane, pole, strict=True)
    )


def _closer(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction] | None, /
) -> tuple[Fraction, Fraction]:
    """Enclose the smaller of two enclosed distances."""
    if second is None:
        return first
    return min(first[0], second[0]), min(first[1], second[1])


def _cone_distance(
    patch: ConePatch, point: np.ndarray, height: tuple[float, float], /
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to the cone over a height range.

    The patch's binary64 data are exact; its chart is
    ``o + v a + (R + v T)(cos u f + sin u s)`` with ``T = tan(semi_angle)``. The
    ideal chart ``o + v a* + (R + v T~)(cos u f* + sin u s*)`` uses an exactly
    unit rational ``a*`` (``_rational_unit``), the orthonormal frame ``f*, s*``
    of ``f, s`` normal to it (``_frame_deviation``) and the lower end ``T~`` of
    an outward interval enclosure ``[T~, T^]`` of ``T``. Over a full turn and the
    height range they differ by at most ``V |a - a*| + V (T^ - T~) |(f, s)| +
    max|R + v T~| |(f - f*, s - s*)|`` with ``V = max |v|``. The ideal cone's
    distance is the full turn of its meridian segment from
    ``(R + h0 T~, h0)`` to ``(R + h1 T~, h1)`` seen from ``(rho, w)``,
    ``w = (p - o) . a*``, ``rho^2 = |p - o|^2 - w^2``.
    """
    from ._intersection_curve import interval_context
    from ._intersection_projection import _bounds, _scalar

    context = interval_context(40)
    slope_bounds = _bounds(
        context.tan(_scalar(context, Fraction(float(patch.semi_angle))))
    )
    if not all(np.isfinite(slope_bounds)):
        return None
    slope_lower, slope_upper = (Fraction(value) for value in slope_bounds)
    origin, first, second, axis = (
        rational_vector(np.asarray(vector, dtype=np.float64))
        for vector in (patch.origin, patch.first_axis, patch.second_axis, patch.axis)
    )
    radius = Fraction(float(patch.reference_radius))
    unit = _rational_unit(axis)
    if unit is None:
        return None
    frame = _frame_deviation(first, second, unit)
    if frame is None:
        return None
    heights = (Fraction(height[0]), Fraction(height[1]))
    ends = tuple(radius + value * slope_lower for value in heights)
    reach = max(abs(value) for value in heights)
    deviation = (
        reach * _shadow_deviation(axis, unit)
        + reach * (slope_upper - slope_lower) * _norm_upper((*first, *second))
        + max(abs(value) for value in ends) * frame
    )
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), origin, strict=True)
    )
    axial = rational_dot(relative, unit)
    distances = _meridian_segment_distance(
        (rational_dot(relative, relative) - axial * axial, axial),
        (ends[0] * ends[0], heights[0]),
        (ends[1] * ends[1], heights[1]),
        crossing=ends[0] * ends[1] < 0,
    )
    if distances is None:
        return None
    lower, upper = _closer(*distances)
    return _directed_distance(lower - deviation, upper + deviation)


def _circle_revolution_distance(
    patch: RevolutionSurface, point: np.ndarray, /
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to the full turn of a profile circle.

    The exact chart turns ``X(t) = C + r (cos t e1 + sin t e2)`` about the
    binary64 axis ``(O, k)`` by the patch's map
    ``A_k(w, u) = k (w.k)(1 - cos u) + w cos u + (k x w) sin u``. The ideal
    surface turns ``X*(t) = C* + r~ (cos t e1* + sin t e2*)`` about ``(O, k*)``
    by the rotation ``A_k*``: ``k*`` exactly unit (``_rational_unit``), the
    circle moved into the meridian plane through the axis normal to
    ``n' = n - (n.k*) k*`` (``n = e1~ x e2~``), with center ``C*``, the
    projection of ``C~`` into it, and ``e1*, e2*`` the orthonormal frame of
    ``e1~, e2~`` in it (``_frame_deviation``). Since ``A_k*`` is an isometry and
    ``|A_k(w, u) - A_k*(w, u)| <= |w| |k - k*| (2 |k| + 3)``, the surfaces
    differ by at most ``W |k - k*| (2|k| + 3) + |X - X~| + |C~ - C*| +
    r~ |(e1~ - e1*, e2~ - e2*)|`` with ``W`` bounding ``|X(t) - O|``. A profile
    point at signed meridian radius ``m`` is closest to the point's radius
    ``rho`` at ``|rho - |m||``, so the ideal distance is the smaller circle
    distance ``| hypot(rho -+ |c_m|, h - c_h) - r~ |`` with the center's
    meridian coordinates ``c_h = (C* - O).k*``, ``c_m^2 = |C* - O|^2 - c_h^2``.
    """
    curve = patch.curve
    if not isinstance(curve, CircleCurve):
        return None
    center = _shadow(curve.center_exact)
    first = _shadow(curve.first_axis_exact)
    second = _shadow(curve.second_axis_exact)
    (radius,) = _shadow((curve.radius_exact,))
    origin = rational_vector(np.asarray(patch.axis_origin, dtype=np.float64))
    axis = rational_vector(np.asarray(patch.axis_direction, dtype=np.float64))
    unit = _rational_unit(axis)
    if unit is None or not radius > 0:
        return None
    normal = rational_cross(first, second)
    along = rational_dot(normal, unit)
    meridian_normal = tuple(
        value - along * base for value, base in zip(normal, unit, strict=True)
    )
    normal_squared = rational_dot(meridian_normal, meridian_normal)
    if not normal_squared > 0:
        return None
    frame = _frame_deviation(first, second, meridian_normal)
    if frame is None:
        return None
    offset = rational_dot(
        tuple(value - base for value, base in zip(center, origin, strict=True)),
        meridian_normal,
    )
    projected = tuple(
        value - offset / normal_squared * base
        for value, base in zip(center, meridian_normal, strict=True)
    )
    exact_scaled = tuple(
        curve.radius_exact * value
        for value in (*curve.first_axis_exact, *curve.second_axis_exact)
    )
    reach = _norm_upper(
        tuple(
            value - base for value, base in zip(curve.center_exact, origin, strict=True)
        )
    ) + _norm_upper(exact_scaled)
    deviation = (
        reach * _shadow_deviation(axis, unit) * (2 * _norm_upper(axis) + 3)
        + _shadow_deviation(curve.center_exact, center)
        + _shadow_deviation(
            exact_scaled, tuple(radius * value for value in (*first, *second))
        )
        + fraction_sqrt_interval(offset * offset / normal_squared)[1]
        + radius * frame
    )
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), origin, strict=True)
    )
    center_relative = tuple(
        value - base for value, base in zip(projected, origin, strict=True)
    )
    height = rational_dot(relative, unit)
    center_height = rational_dot(center_relative, unit)
    radial_squared = rational_dot(relative, relative) - height * height
    center_squared = rational_dot(center_relative, center_relative) - center_height**2
    lower, upper = _closer(
        *(
            _meridian_circle_distance(
                radial_squared + center_squared + (height - center_height) ** 2,
                radial_squared * center_squared,
                radius,
                sign,
            )
            for sign in (-1, 1)
        )
    )
    return _directed_distance(lower - deviation, upper + deviation)


def _meridian_circle_distance(
    squares: Fraction, product: Fraction, radius: Fraction, sign: int, /
) -> tuple[Fraction, Fraction]:
    """Enclose ``| sqrt(S) - radius |`` for ``S = squares + 2 sign sqrt(product)``.

    With ``A = squares - radius^2`` the numerator ``T = S - radius^2`` is
    ``A + 2 sign sqrt(product)``; when ``A`` and the root term have opposite
    signs it is the conjugate quotient ``(A^2 - 4 product) / (A - 2 sign
    sqrt(product))``, whose denominator has no cancellation. Then
    ``| sqrt(S) - radius | = |T| / (sqrt(S) + radius)``, so every enclosure width
    stays relative to the distance however large ``radius`` is.
    """
    excess = squares - radius * radius
    root_lower, root_upper = fraction_sqrt_interval(product)
    if sign * excess >= 0:
        ends = (excess + 2 * sign * root_lower, excess + 2 * sign * root_upper)
    else:
        numerator = excess * excess - 4 * product
        ends = tuple(
            numerator / (excess - 2 * sign * root) for root in (root_lower, root_upper)
        )
    numerator_lower, numerator_upper = _absolute(min(ends), max(ends))
    root_squares = (
        fraction_sqrt_interval(max(Fraction(0), min(ends) + radius * radius))[0],
        fraction_sqrt_interval(max(ends) + radius * radius)[1],
    )
    return (
        numerator_lower / (root_squares[1] + radius),
        numerator_upper / (root_squares[0] + radius),
    )


def _prepare_segment_distance(
    curve: LineCurve | ExactLineCurve, parameters: tuple[float, float], /
) -> _SegmentDistancePreparation | None:
    if isinstance(curve, LineCurve):
        origin, direction = curve.origin_exact, curve.direction_exact
    else:
        origin = curve.first_exact
        direction = tuple(
            last - first
            for first, last in zip(curve.first_exact, curve.last_exact, strict=True)
        )
    squared = _exact_dot(direction, direction)
    if squared == 0:
        return None
    return _SegmentDistancePreparation(
        origin, direction, squared, Fraction(parameters[0]), Fraction(parameters[1])
    )


def _segment_distance(
    curve: LineCurve | ExactLineCurve,
    point: np.ndarray,
    parameters: tuple[float, float],
    /,
    *,
    edge: int,
    preparation: _ProjectionPreparation | None,
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to the exact line segment of an edge.

    The segment is ``o + t d`` over the edge's parameter range; the clamped
    exact foot parameter gives the exact squared distance.
    """
    if preparation is None:
        prepared = _prepare_segment_distance(curve, parameters)
    else:
        if edge not in preparation.segment_distances:
            preparation.segment_distances[edge] = _prepare_segment_distance(
                curve, parameters
            )
        prepared = preparation.segment_distances[edge]
    if prepared is None:
        return None
    origin, direction, squared = prepared.origin, prepared.direction, prepared.squared
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), origin, strict=True)
    )
    parameter = min(
        prepared.last,
        max(prepared.first, _exact_dot(relative, direction) / squared),
    )
    offset = tuple(
        value - parameter * rate for value, rate in zip(relative, direction, strict=True)
    )
    return _affine_distance_bounds(_exact_dot(offset, offset))


def _prepare_arc_distance(
    curve: CircleCurve, parameters: tuple[float, float], /
) -> _ArcDistancePreparation | None:
    from ._intersection_curve import interval_context
    from ._intersection_projection import _scalar

    center = _shadow(curve.center_exact)
    first = _shadow(curve.first_axis_exact)
    second = _shadow(curve.second_axis_exact)
    (radius,) = _shadow((curve.radius_exact,))
    normal = rational_cross(first, second)
    frame = _frame_deviation(first, second, normal)
    if frame is None or not radius > 0:
        return None
    deviation = (
        _shadow_deviation(curve.center_exact, center)
        + _shadow_deviation(
            tuple(
                curve.radius_exact * value
                for value in (*curve.first_axis_exact, *curve.second_axis_exact)
            ),
            tuple(radius * value for value in (*first, *second)),
        )
        + radius * frame
    )
    first_squared = rational_dot(first, first)
    rejected = tuple(
        value - rational_dot(second, first) / first_squared * base
        for value, base in zip(second, first, strict=True)
    )
    context = interval_context(80)
    angles = tuple(_scalar(context, Fraction(value)) for value in parameters)
    endpoint_trig = (
        (context.cos(angles[0]), context.sin(angles[0])),
        (context.cos(angles[1]), context.sin(angles[1])),
    )
    return _ArcDistancePreparation(
        center,
        first,
        normal,
        radius,
        deviation,
        rational_dot(normal, normal),
        first_squared,
        rejected,
        rational_dot(rejected, rejected),
        endpoint_trig,
    )


def _arc_distance(
    curve: CircleCurve,
    point: np.ndarray,
    parameters: tuple[float, float, float],
    /,
    *,
    edge: int,
    preparation: _ProjectionPreparation | None,
) -> tuple[float, float] | None:
    """Enclose the distance from ``point`` to a circle arc.

    ``parameters`` are the arc's first and last parameter and one parameter on
    it. The exact chart ``c + r (cos t e1 + sin t e2)`` is compared with
    ``c~ + r~ (cos t e1* + sin t e2*)`` (stand-ins; ``e1*, e2*`` the orthonormal
    frame of ``e1~, e2~`` in their plane, ``_frame_deviation``), which differ by
    at most ``|c - c~| + |(r e1 - r~ e1~, r e2 - r~ e2~)| + r~ |(e1~ - e1*,
    e2~ - e2*)|`` at every ``t``. On the ideal circle the squared distance is
    ``|q|^2 + r~^2 - 2 r~ (x cos t + y sin t)`` with ``q = p - c~``,
    ``x = q.e1*``, ``y = q.e2*``, enclosed in an outward interval context. Every
    arc point bounds the arc distance from above and the full circle's
    ``hypot(rho - r~, h)`` from below; when the closest circle direction
    ``atan2(y, x)`` provably lies on the arc the circle's distance also bounds
    it from above, and when it provably misses the arc the nearer arc end bounds
    it from below.
    """
    from ._intersection_curve import interval_context
    from ._intersection_projection import _bounds, _scalar

    first_parameter, last_parameter, parameter = parameters
    if preparation is None:
        prepared = _prepare_arc_distance(curve, (first_parameter, last_parameter))
    else:
        if edge not in preparation.arc_distances:
            preparation.arc_distances[edge] = _prepare_arc_distance(
                curve, (first_parameter, last_parameter)
            )
        prepared = preparation.arc_distances[edge]
    if prepared is None:
        return None
    center, first, normal = prepared.center, prepared.first, prepared.normal
    radius, deviation = prepared.radius, prepared.deviation
    relative = tuple(
        value - base for value, base in zip(rational_vector(point), center, strict=True)
    )
    squared = rational_dot(relative, relative)
    height_squared = rational_dot(relative, normal) ** 2 / prepared.normal_squared
    radial = _root_difference(squared - height_squared, radius * radius)
    if radial is None:
        return None
    circle = _hypotenuse(radial, height_squared)
    # e1* = e1~/|e1~| and e2* = s'/|s'| with s' = e2~ - (e2~.e1~/|e1~|^2) e1~.
    first_squared, rejected = prepared.first_squared, prepared.rejected
    context = interval_context(80)
    x = _scalar(context, rational_dot(relative, first)) / context.sqrt(
        _scalar(context, first_squared)
    )
    y = _scalar(context, rational_dot(relative, rejected)) / context.sqrt(
        _scalar(context, prepared.rejected_squared)
    )

    def at(
        value: float, trig: tuple[Any, Any] | None = None, /
    ) -> tuple[Fraction, Fraction] | None:
        if trig is None:
            angle = _scalar(context, Fraction(value))
            trig = (context.cos(angle), context.sin(angle))
        alignment = x * trig[0] + y * trig[1]
        bounds = _bounds(
            _scalar(context, squared + radius * radius)
            - 2 * _scalar(context, radius) * alignment
        )
        if not all(np.isfinite(bounds)):
            return None
        lower, upper = (max(Fraction(0), Fraction(bound)) for bound in bounds)
        return fraction_sqrt_interval(lower)[0], fraction_sqrt_interval(upper)[1]

    samples = (
        at(first_parameter, prepared.endpoint_trig[0]),
        at(last_parameter, prepared.endpoint_trig[1]),
        at(parameter),
    )
    if any(sample is None for sample in samples):
        return None
    upper = min(sample[1] for sample in samples if sample is not None)
    lower = circle[0]
    if squared != height_squared:
        span = _bounds(
            _scalar(context, Fraction(last_parameter) - Fraction(first_parameter))
        )
        turn = _bounds(2 * context.pi)
        offset = context.atan2(y, x) - _scalar(context, Fraction(first_parameter))
        reduced = _bounds(offset - floor(float(offset.mid) / tau) * 2 * context.pi)
        if 0.0 <= reduced[0] and reduced[1] <= span[0]:
            # The closest circle direction lies on the arc.
            upper = min(upper, circle[1])
        elif (
            last_parameter - first_parameter < tau
            and span[1] < reduced[0]
            and reduced[1] < turn[0]
        ):
            # The closest circle direction misses the arc (a full-period range
            # is the closed circle and never misses); the distance grows with
            # the angle from it, so the nearer arc end is closest.
            lower = min(sample[0] for sample in samples[:2] if sample is not None)
    return _directed_distance(lower - deviation, upper + deviation)


_ExactVector = tuple[ExactScalar, ExactScalar, ExactScalar]


def _exact_dot(
    first: tuple[ExactScalar, ...], second: tuple[ExactScalar, ...], /
) -> ExactScalar:
    return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))


def _exact_cross(
    first: tuple[ExactScalar, ...], second: tuple[ExactScalar, ...], /
) -> _ExactVector:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _exact_sign(value: ExactScalar, /) -> int:
    return int(value > 0) - int(value < 0)


def _sign_of_root_sum(terms: tuple[tuple[ExactScalar, ExactScalar], ...], /) -> int:
    """Exact sign of ``sum(c * sqrt(p))`` over at most three ``(c, p)``, ``p >= 0``."""
    active = tuple((c, p) for c, p in terms if c != 0 and p != 0)
    if not active:
        return 0
    if len(active) == 1:
        return _exact_sign(active[0][0])
    if len(active) == 2:
        (c1, p1), (c2, p2) = active
        first, second = _exact_sign(c1), _exact_sign(c2)
        if first == second:
            return first
        return first * _exact_sign(c1 * c1 * p1 - c2 * c2 * p2)
    if len(active) != 3:
        raise ValueError("Root-sum signs take at most three terms.")
    (c1, p1), (c2, p2), (c3, p3) = active
    head = _sign_of_root_sum(((c1, p1), (c2, p2)))
    tail = _exact_sign(c3)
    if head == 0:
        return tail
    if head == tail:
        return head
    # sign(S + t) = sign(S) sign(S^2 - t^2) for opposite signs, with
    # S^2 - t^2 = (c1^2 p1 + c2^2 p2 - c3^2 p3) + 2 c1 c2 sqrt(p1 p2).
    return head * _sign_of_root_sum(
        (
            (c1 * c1 * p1 + c2 * c2 * p2 - c3 * c3 * p3, Fraction(1)),
            (2 * c1 * c2, p1 * p2),
        )
    )


# ---------------------------------------------------------------------------
# Per-carrier analytic surface projection kernels


def _project_affine_face(
    ctx: _ProjectionContext, /, *, affine_spline: bool = False
) -> _CarrierCandidate | _Hit:
    if ctx.affine_frame is None:
        return _unresolved(2, ctx.face, ctx.path)
    projection = _project_affine_frame(ctx.affine_frame, ctx.point)
    if projection is None:
        return _unresolved(2, ctx.face, ctx.path)
    exact_uv, exact_candidate, affine_distance_squared = projection
    uv = np.asarray(tuple(float(value) for value in exact_uv), dtype=np.float64)
    candidate = np.asarray(
        tuple(float(value) for value in exact_candidate), dtype=np.float64
    )
    if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(candidate)):
        return _unresolved(2, ctx.face, ctx.path)
    return _CarrierCandidate(
        uv=uv,
        candidate=candidate,
        carrier_distance=_affine_distance_bounds(affine_distance_squared),
        exact_uv=exact_uv,
        affine_spline=affine_spline,
        affine_distance_squared=affine_distance_squared,
    )


def _project_spline_face_hit(
    ctx: _ProjectionContext,
    /,
    *,
    trim_classify: Callable[[BRepModel, int, np.ndarray], int | None],
    full_rectangle: Callable[[BRepModel, int], bool],
) -> _Hit:
    from ._spline_projection import project_spline_face

    projected = project_spline_face(
        ctx.model,
        ctx.face,
        ctx.point,
        ctx.policy,
        trim_classify=trim_classify,
        full_rectangle=full_rectangle,
    )
    if projected.status in (_FAILED, _UNRESOLVED, _NON_ISOLATED):
        return _Hit(
            2,
            ctx.face,
            projected.point,
            projected.parameters,
            projected.lower,
            projected.upper,
            projected.status,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
            projected.piece_id,
            projected.root_id,
        )
    candidate = projected.point
    uv = np.array(projected.parameters, dtype=np.float64, copy=True)
    status = projected.status
    normal, tangents, regular = _face_normal_and_frame(
        ctx.patch, uv, ctx.orientation, embedding=ctx.embedding
    )
    if not regular and status != _SINGULAR:
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            projected.lower,
            projected.upper,
            _UNRESOLVED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
            projected.piece_id,
            projected.root_id,
        )
    parameter_bounds = ctx.prepared.bounds
    for axis, period in enumerate(ctx.patch.periods):
        if period is None:
            continue
        representative = _periodic_parameter(
            float(uv[axis]),
            parameter_bounds[0, axis],
            parameter_bounds[1, axis],
            period,
        )
        if representative is None:
            return _Hit(
                2,
                ctx.face,
                _NAN3.copy(),
                _NAN2.copy(),
                projected.lower,
                projected.upper,
                _UNRESOLVED,
                _NAN3.copy(),
                _NAN_FRAME3.copy(),
                ctx.path,
                projected.piece_id,
                projected.root_id,
            )
        uv[axis] = representative
        seam_tolerance = 128.0 * np.finfo(np.float64).eps * max(1.0, abs(float(uv[axis])))
        if (
            status == _UNIQUE
            and abs(float(uv[axis]) - parameter_bounds[0, axis]) <= seam_tolerance
        ):
            status = _SEAM
    if ctx.embedding is not None:
        candidate = ctx.embedding.to_planar(candidate)
    return _Hit(
        2,
        ctx.face,
        candidate,
        uv,
        projected.lower,
        projected.upper,
        status,
        normal,
        tangents,
        ctx.path,
        projected.piece_id,
        projected.root_id,
    )


def _project_cylinder_face(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit | None:
    """Project onto a ``CylinderPatch``; returns ``None`` for trimmed-axis fallback."""
    patch = ctx.patch
    if not isinstance(patch, CylinderPatch):
        return _unresolved(2, ctx.face, ctx.path)
    prepared = ctx.prepared
    bounds = prepared.bounds
    origin = prepared.origin
    first, second, axis = prepared.axes
    if origin is None or not prepared.valid_frame:
        return _unresolved(2, ctx.face, ctx.path)
    radius = prepared.radii[0]
    if not radius > 0.0:
        return _unresolved(2, ctx.face, ctx.path)
    relative = ctx.point - origin
    axial = float(binary64_dot(relative, axis)) / prepared.axis_squared
    x, y = float(binary64_dot(relative, first)), float(binary64_dot(relative, second))
    radial = float(np.hypot(x, y))
    carrier_distance = _cylinder_distance(
        patch, ctx.point, (float(bounds[0, 1]), float(bounds[1, 1]))
    )
    if carrier_distance is None:
        return _unresolved(2, ctx.face, ctx.path)
    if radial == 0.0:
        if (
            not prepared.full_rectangle
            or not prepared.full_periods[0]
            or axial < bounds[0, 1]
            or axial > bounds[1, 1]
        ):
            return None
        lower, upper = carrier_distance
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _NON_ISOLATED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    angle = float(np.arctan2(y, x))
    # Axial and angular distances separate on a cylinder: the free angle and
    # the height clamped to the authored range give the rectangle-closest
    # point, seam angles included.
    clamped = float(np.clip(axial, bounds[0, 1], bounds[1, 1]))
    uv = np.asarray((angle, clamped), dtype=np.float64)
    candidate = (
        origin
        + radius * (np.cos(angle) * first + np.sin(angle) * second)
        + clamped * axis
    )
    return _CarrierCandidate(
        uv=uv,
        candidate=candidate,
        carrier_distance=carrier_distance,
        rectangle_closest=True,
    )


def _project_sphere_face(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit:
    patch = ctx.patch
    if not isinstance(patch, SpherePatch):
        return _unresolved(2, ctx.face, ctx.path)
    prepared = ctx.prepared
    bounds = prepared.bounds
    center = prepared.origin
    axes = prepared.axes
    if center is None or not prepared.valid_frame:
        return _unresolved(2, ctx.face, ctx.path)
    radius = prepared.radii[0]
    if not radius > 0.0:
        return _unresolved(2, ctx.face, ctx.path)
    carrier_distance = _sphere_distance(patch, ctx.point)
    if carrier_distance is None:
        return _unresolved(2, ctx.face, ctx.path)
    relative = ctx.point - center
    coordinates = np.asarray(
        [binary64_dot(relative, axis) for axis in axes], dtype=np.float64
    )
    length = float(binary64_norm(coordinates))
    if length == 0.0:
        latitude_tolerance = 256.0 * np.finfo(np.float64).eps
        if (
            not prepared.full_rectangle
            or not prepared.full_periods[0]
            or bounds[0, 1] > -pi / 2.0 + latitude_tolerance
            or bounds[1, 1] < pi / 2.0 - latitude_tolerance
        ):
            return _unresolved(2, ctx.face, ctx.path)
        lower, upper = carrier_distance
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _NON_ISOLATED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    longitude = float(np.arctan2(coordinates[1], coordinates[0]))
    latitude = float(np.arctan2(coordinates[2], np.hypot(coordinates[0], coordinates[1])))
    if np.hypot(coordinates[0], coordinates[1]) == 0.0:
        longitude = float(bounds[0, 0])
    uv = np.asarray((longitude, latitude), dtype=np.float64)
    candidate = center + radius * relative / length
    # The radial point is the closest point of the whole sphere, so inside
    # the parameter rectangle it is also the rectangle's closest point,
    # including on the seam and at a pole.
    return _CarrierCandidate(
        uv=uv,
        candidate=candidate,
        carrier_distance=carrier_distance,
        rectangle_closest=True,
    )


def _project_cone_face(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit:
    patch = ctx.patch
    if not isinstance(patch, ConePatch):
        return _unresolved(2, ctx.face, ctx.path)
    prepared = ctx.prepared
    bounds = prepared.bounds
    origin = prepared.origin
    first, second, axis = prepared.axes
    if origin is None or not prepared.valid_frame:
        return _unresolved(2, ctx.face, ctx.path)
    relative = ctx.point - origin
    axial_point = float(binary64_dot(relative, axis))
    x, y = float(binary64_dot(relative, first)), float(binary64_dot(relative, second))
    radial_point = float(np.hypot(x, y))
    tangent, reference = prepared.radii
    axial = (axial_point + tangent * (radial_point - reference)) / (
        1.0 + tangent * tangent
    )
    radius = reference + axial * tangent
    carrier_distance = _cone_distance(
        patch, ctx.point, (float(bounds[0, 1]), float(bounds[1, 1]))
    )
    if carrier_distance is None:
        return _unresolved(2, ctx.face, ctx.path)
    if radial_point == 0.0 and radius != 0.0:
        if (
            not prepared.full_rectangle
            or not prepared.full_periods[0]
            or axial < bounds[0, 1]
            or axial > bounds[1, 1]
        ):
            return _unresolved(2, ctx.face, ctx.path)
        lower, upper = carrier_distance
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _NON_ISOLATED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    angle = 0.0 if radial_point == 0.0 else float(np.arctan2(y, x))
    uv = np.asarray((angle, axial), dtype=np.float64)
    candidate = (
        origin + axial * axis + radius * (np.cos(angle) * first + np.sin(angle) * second)
    )
    return _CarrierCandidate(
        uv=uv, candidate=candidate, carrier_distance=carrier_distance
    )


def _project_torus_face(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit:
    patch = ctx.patch
    if not isinstance(patch, TorusPatch):
        return _unresolved(2, ctx.face, ctx.path)
    prepared = ctx.prepared
    center = prepared.origin
    first, second, axis = prepared.axes
    if center is None or not prepared.valid_frame:
        return _unresolved(2, ctx.face, ctx.path)
    relative = ctx.point - center
    x, y, z = (
        float(binary64_dot(relative, first)),
        float(binary64_dot(relative, second)),
        float(binary64_dot(relative, axis)),
    )
    radial = float(np.hypot(x, y))
    major, minor = prepared.radii
    if not major > minor > 0.0:
        return _unresolved(2, ctx.face, ctx.path)
    torus_prepared = None
    if ctx.preparation is not None:
        if ctx.face not in ctx.preparation.torus_distances:
            ctx.preparation.torus_distances[ctx.face] = _prepare_torus_distance(patch)
        torus_prepared = ctx.preparation.torus_distances[ctx.face]
        if torus_prepared is None:
            return _unresolved(2, ctx.face, ctx.path)
    carrier_distance = _torus_distance(patch, ctx.point, prepared=torus_prepared)
    if carrier_distance is None:
        return _unresolved(2, ctx.face, ctx.path)
    tube_x, tube_y = radial - major, z
    tube_length = float(np.hypot(tube_x, tube_y))
    if tube_length == 0.0 or radial == 0.0:
        if (
            not prepared.full_rectangle
            or not prepared.full_periods[0]
            or not prepared.full_periods[1]
        ):
            return _unresolved(2, ctx.face, ctx.path)
        lower, upper = carrier_distance
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _NON_ISOLATED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    tube_angle = float(np.arctan2(tube_y, tube_x))
    ring_radius = major + minor * tube_x / tube_length
    height = minor * tube_y / tube_length
    longitude = float(np.arctan2(y, x))
    uv = np.asarray((longitude, tube_angle), dtype=np.float64)
    radial_direction = np.cos(longitude) * first + np.sin(longitude) * second
    candidate = center + ring_radius * radial_direction + height * axis
    return _CarrierCandidate(
        uv=uv, candidate=candidate, carrier_distance=carrier_distance
    )


def _check_deferred_revolution_candidate(
    ctx: _ProjectionContext,
    patch: RevolutionSurface,
    uv: np.ndarray,
    rho_point: float,
    axis_origin: np.ndarray,
    axis: np.ndarray,
    line_origin: np.ndarray,
    line_direction: np.ndarray,
    /,
) -> bool:
    bounds = ctx.prepared.bounds
    candidate_deferred = (
        ctx.defer_candidate
        and ctx.defer_frame
        and ctx.embedding is None
        and rho_point != 0.0
        and type(patch) is RevolutionSurface
        and type(patch.curve) in (LineCurve, ExactLineCurve)
        and np.geterr()["under"] == "ignore"
        and all(
            np.all(np.isfinite(value)) and np.max(np.abs(value), initial=0.0) <= 2.0**64
            for value in (uv, bounds, axis_origin, axis, line_origin, line_direction)
        )
    )
    if not candidate_deferred:
        return False
    candidate_uv = uv.copy()
    for coordinate, period in enumerate(patch.periods):
        if period is not None:
            representative = _periodic_parameter(
                float(candidate_uv[coordinate]),
                bounds[0, coordinate],
                bounds[1, coordinate],
                period,
            )
            if representative is None:
                return False
            candidate_uv[coordinate] = representative
    seam_tolerance = (
        128.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(candidate_uv))))
    )
    in_interior = (
        not np.any(candidate_uv < bounds[0])
        and not np.any(candidate_uv > bounds[1])
        and not any(
            period is not None
            and abs(candidate_uv[coordinate] - bounds[0, coordinate]) <= seam_tolerance
            for coordinate, period in enumerate(patch.periods)
        )
        and not _periodic_landmark(candidate_uv, bounds, patch.periods)
    )
    if not in_interior or ctx.preparation is None:
        return False
    if ctx.face not in ctx.preparation.patch_programs:
        ctx.preparation.patch_programs[ctx.face] = prepare_host_program(patch.evaluate, 2)
    return ctx.preparation.patch_programs[ctx.face] is not None


def _line_revolution_meridian_data(
    patch: RevolutionSurface,
    point: np.ndarray,
    bounds: np.ndarray,
    axis_origin: np.ndarray,
    axis: np.ndarray,
    line_origin: np.ndarray,
    line_direction: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, bool, bool, bool, tuple[float, float]] | None:
    """Certify coplanarity and meridian distance for a straight-ruled revolution."""
    if isinstance(patch.curve, LineCurve):
        exact_direction = patch.curve.direction_exact
        exact_line_origin = patch.curve.origin_exact
    elif isinstance(patch.curve, ExactLineCurve):
        exact_line_origin = patch.curve.first_exact
        exact_direction = tuple(
            last - first
            for first, last in zip(
                patch.curve.first_exact, patch.curve.last_exact, strict=True
            )
        )
    else:
        return None
    exact_axis = rational_vector(axis)
    exact_axis_origin = rational_vector(axis_origin)
    exact_origin = tuple(
        first - second
        for first, second in zip(exact_line_origin, exact_axis_origin, strict=True)
    )

    def dot_exact(a: tuple[ExactScalar, ...], b: tuple[ExactScalar, ...]) -> ExactScalar:
        return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))

    if dot_exact(exact_axis, exact_axis) != 1:
        return None
    axial_start = float(binary64_dot(line_origin - axis_origin, axis))
    radial_start = line_origin - axis_origin - axial_start * axis
    radial_rate = line_direction - float(binary64_dot(line_direction, axis)) * axis
    exact_axial_rate = dot_exact(exact_direction, exact_axis)
    exact_radial_start = tuple(
        value - dot_exact(exact_origin, exact_axis) * axis_value
        for value, axis_value in zip(exact_origin, exact_axis, strict=True)
    )
    exact_radial_rate = tuple(
        value - exact_axial_rate * axis_value
        for value, axis_value in zip(exact_direction, exact_axis, strict=True)
    )
    cross = (
        exact_radial_start[1] * exact_radial_rate[2]
        - exact_radial_start[2] * exact_radial_rate[1],
        exact_radial_start[2] * exact_radial_rate[0]
        - exact_radial_start[0] * exact_radial_rate[2],
        exact_radial_start[0] * exact_radial_rate[1]
        - exact_radial_start[1] * exact_radial_rate[0],
    )
    if any(value != 0 for value in cross):
        return None
    radial_norm = float(binary64_norm(radial_start))
    rate_norm = float(binary64_norm(radial_rate))
    if radial_norm > 0.0:
        radial_axis = radial_start / radial_norm
    elif rate_norm > 0.0:
        radial_axis = radial_rate / rate_norm
    else:
        return None
    second_axis = np.cross(axis, radial_axis)
    first_parameter, last_parameter = (float(value) for value in bounds[:, 1])
    segment_ends = tuple(
        tuple(
            start + Fraction(parameter) * rate
            for start, rate in zip(exact_origin, exact_direction, strict=True)
        )
        for parameter in (first_parameter, last_parameter)
    )
    radial_first, radial_last = (
        tuple(
            start + Fraction(parameter) * rate
            for start, rate in zip(exact_radial_start, exact_radial_rate, strict=True)
        )
        for parameter in (first_parameter, last_parameter)
    )
    crossing = dot_exact(radial_first, radial_last) < 0
    positive = radial_first if any(value != 0 for value in radial_first) else radial_last
    reversed_side = (
        dot_exact(
            positive, exact_radial_start if radial_norm > 0.0 else exact_radial_rate
        )
        < 0
    )

    def meridian(relative: tuple[ExactScalar, ...], /) -> tuple[ExactScalar, ExactScalar]:
        height = dot_exact(relative, exact_axis)
        return dot_exact(relative, relative) - height * height, height

    distances = _meridian_segment_distance(
        meridian(
            tuple(
                value - base
                for value, base in zip(
                    rational_vector(point), exact_axis_origin, strict=True
                )
            )
        ),
        meridian(segment_ends[0]),
        meridian(segment_ends[1]),
        crossing=crossing,
    )
    if distances is None:
        return None
    same, opposite = distances
    mirrored = False
    if opposite is not None:
        if opposite[1] < same[0]:
            same, mirrored = opposite, True
        elif not same[1] < opposite[0]:
            return None
    return (
        radial_axis,
        second_axis,
        crossing,
        reversed_side,
        mirrored,
        _directed_distance(*same),
    )


def _project_line_revolution_face(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit:
    patch = ctx.patch
    if not isinstance(patch, RevolutionSurface) or not isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        return _unresolved(2, ctx.face, ctx.path)
    bounds = ctx.prepared.bounds
    axis_origin = ctx.prepared.origin
    axis, line_origin, line_direction = ctx.prepared.axes
    if axis_origin is None:
        return _unresolved(2, ctx.face, ctx.path)
    meridian_data = _line_revolution_meridian_data(
        patch, ctx.point, bounds, axis_origin, axis, line_origin, line_direction
    )
    if meridian_data is None:
        return _unresolved(2, ctx.face, ctx.path)
    (
        radial_axis,
        second_axis,
        crossing,
        reversed_side,
        mirrored,
        carrier_distance,
    ) = meridian_data
    first_parameter, last_parameter = (float(value) for value in bounds[:, 1])
    profile_first = line_origin + first_parameter * line_direction
    profile_last = line_origin + last_parameter * line_direction
    relative_first = profile_first - axis_origin
    relative_last = profile_last - axis_origin
    z_first = float(binary64_dot(relative_first, axis))
    z_last = float(binary64_dot(relative_last, axis))
    rho_first = float(binary64_norm(relative_first - z_first * axis))
    rho_last = float(binary64_norm(relative_last - z_last * axis))
    if crossing:
        rho_last = -rho_last
    relative = ctx.point - axis_origin
    axial_point = float(binary64_dot(relative, axis))
    radial_point = relative - axial_point * axis
    rho_point = float(binary64_norm(radial_point))
    signed_point = -rho_point if mirrored else rho_point
    delta = np.asarray((rho_last - rho_first, z_last - z_first))
    squared = float(binary64_dot(delta, delta))
    if squared == 0.0:
        return _unresolved(2, ctx.face, ctx.path)
    phase = np.asarray((signed_point - rho_first, axial_point - z_first))
    fraction = float(np.clip(binary64_dot(phase, delta) / squared, 0.0, 1.0))
    profile_parameter = first_parameter + fraction * (last_parameter - first_parameter)
    if rho_point == 0.0:
        angle = float(bounds[0, 0])
    else:
        angle = float(
            np.arctan2(
                binary64_dot(radial_point, second_axis),
                binary64_dot(radial_point, radial_axis),
            )
        )
        if mirrored != reversed_side:
            angle += pi
    uv = np.asarray((angle, profile_parameter), dtype=np.float64)
    deferred_candidate_uv: np.ndarray | None = None
    nonisolated = False
    if _check_deferred_revolution_candidate(
        ctx, patch, uv, rho_point, axis_origin, axis, line_origin, line_direction
    ):
        deferred_candidate_uv = uv.copy()
        candidate = _NAN3.copy()
    else:
        candidate = np.asarray(
            patch.evaluate(jnp.asarray(uv, dtype=jnp.float64)), dtype=np.float64
        )
        candidate_relative = candidate - axis_origin
        candidate_height = float(binary64_dot(candidate_relative, axis))
        nonisolated = (
            rho_point == 0.0
            and float(binary64_norm(candidate_relative - candidate_height * axis)) > 0.0
        )
    return _CarrierCandidate(
        uv=uv,
        candidate=candidate,
        carrier_distance=carrier_distance,
        deferred_candidate_uv=deferred_candidate_uv,
        nonisolated=nonisolated,
        rectangle_closest=True,
    )


def _project_circle_revolution_face(
    ctx: _ProjectionContext, /
) -> _CarrierCandidate | _Hit:
    patch = ctx.patch
    if not isinstance(patch, RevolutionSurface) or not isinstance(
        patch.curve, CircleCurve
    ):
        return _unresolved(2, ctx.face, ctx.path)
    projected = _circle_revolution_closest(
        patch,
        ctx.prepared.bounds,
        ctx.point,
        ctx.prepared.circle_frame,
    )
    if projected is None:
        return _unresolved(2, ctx.face, ctx.path)
    carrier_distance = _circle_revolution_distance(patch, ctx.point)
    if carrier_distance is None:
        return _unresolved(2, ctx.face, ctx.path)
    uv, candidate, nonisolated = projected
    return _CarrierCandidate(
        uv=uv,
        candidate=candidate,
        carrier_distance=carrier_distance,
        nonisolated=nonisolated,
        rectangle_closest=True,
    )


def _finalize_in_trim_face_hit(
    ctx: _ProjectionContext, cand: _CarrierCandidate, trim: int, /
) -> _Hit:
    """Attach surface frame, seam status, and embedding projection for an in-trim hit."""
    lower, upper = cand.carrier_distance
    if cand.nonisolated and trim > 0:
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _NON_ISOLATED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    bounds = ctx.prepared.bounds
    uv = cand.uv
    candidate = cand.candidate
    if ctx.defer_frame:
        normal, tangents, regular = _NAN3.copy(), _NAN_FRAME3.copy(), True
    else:
        jacobian = None
        if ctx.preparation is not None and isinstance(ctx.patch, PlanePatch):
            jacobian = ctx.preparation.plane_jacobians.get(ctx.face)
            if jacobian is None:
                jacobian = eval_surface_patch_jacobian_host(
                    ctx.patch, np.asarray(uv, dtype=np.float64).reshape((1, 2))
                )[0]
                ctx.preparation.plane_jacobians[ctx.face] = jacobian
        normal, tangents, regular = _face_normal_and_frame(
            ctx.patch,
            uv,
            ctx.orientation,
            embedding=ctx.embedding,
            profile_interval=(float(bounds[0, 1]), float(bounds[1, 1])),
            jacobian=jacobian,
        )
    if not regular and cand.affine_distance_squared is not None:
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            lower,
            upper,
            _UNRESOLVED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    periods = ctx.patch.periods
    status = _SINGULAR if not regular else (_SEAM if trim < 0 else _UNIQUE)
    seam_tolerance = (
        128.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(uv))))
    )
    if status != _SINGULAR and any(
        period is not None and abs(uv[axis] - bounds[0, axis]) <= seam_tolerance
        for axis, period in enumerate(periods)
    ):
        status = _SEAM
    if cand.deferred_candidate_uv is not None and status == _SEAM:
        candidate = np.asarray(
            ctx.patch.evaluate(
                jnp.asarray(cand.deferred_candidate_uv, dtype=jnp.float64)
            ),
            dtype=np.float64,
        )
    if ctx.embedding is not None:
        candidate = ctx.embedding.to_planar(candidate)
    return _Hit(
        2,
        ctx.face,
        candidate,
        uv,
        lower,
        upper,
        status,
        normal,
        tangents,
        ctx.path,
        pending_frame=ctx.defer_frame,
        pending_point=(
            ctx.defer_frame
            and status != _SEAM
            and not _periodic_landmark(uv, bounds, periods)
        ),
        unrealized_candidate=cand.deferred_candidate_uv is not None and status != _SEAM,
    )
