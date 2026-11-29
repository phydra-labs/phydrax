#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified native B-Rep direct modeling: move, rotate, and offset face sets."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from numbers import Real
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...linalg._exact import determinant_exact
from ...typing import checked, ConvertibleToArray, parse
from .._cad_revision import AssociationGraph
from .._rational import binary64_norm, fraction_down, fraction_up
from ._assembly import BRepAffinePlacement
from ._boolean_core import PeriodicPCurve
from ._certified_approximation import CertifiedApproximationEvidence
from ._constructors import (
    _Builder as Builder,
    assemble_brep_model,
    brep_extrusion,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileArc,
    ProfileLine,
    ProfileLoop,
    ProfilePlane,
    ProfileSegment,
)
from ._defeature import _line_vector3, _revolved_hole_wall
from ._edge_classification import brep_edge_classification
from ._intersection import NativePeriodEndpoint, RootEndpoint
from ._measure import brep_mass_properties
from ._model import (
    _certify_edge_face_gap_bounds,
    _validate_degenerate_coedge_poles,
    BRepEntityId,
    BRepGeometry,
    BRepModel,
)
from ._offset_result import _association_graph_for_images
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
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
from ._planar_arrangement import (
    area as polygon_area,
    inside_loop,
    intersections,
    on_segment,
    Point as Point2F,
)
from ._planar_offset import _solve, planar_carrier
from ._planar_ops import cayley_rational_rotation, point_in_polygon_f64


DirectMoveConstraint: TypeAlias = Literal[
    "none", "preserve_concentric", "preserve_tangent"
]
DirectModelingStatus: TypeAlias = Literal[
    "certified", "unsupported", "unresolved", "topology_flip"
]
AnalyticAxisKind: TypeAlias = Literal["cylinder", "cone", "sphere", "torus"]

type _Vec3F = tuple[Fraction, Fraction, Fraction]
type _Vec2F = tuple[Fraction, Fraction]
type _Mat3F = tuple[_Vec3F, _Vec3F, _Vec3F]
type _PlaneF = tuple[_Vec3F, Fraction]
type _Shells = tuple[
    tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]
]

_ZERO_F = Fraction(0)
_ONE_F = Fraction(1)
_TWO_PI = 2.0 * math.pi
_EXACT_DIRECT_MODELING_POLICY_ID = canonical_fingerprint(
    {"kind": "exact-native-direct-modeling"}
)


class _DirectEditFailure(ValueError):
    """Structured refusal inside direct modeling construction."""

    def __init__(self, status: DirectModelingStatus, reason: str, /) -> None:
        self.status = status
        self.reason = reason
        super().__init__(reason)


@final
class BRepDirectEditResult(StrictModule):
    """Certified direct-modeling result or explicit refusal with exact lineage."""

    status: DirectModelingStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    moved_faces: tuple[BRepEntityId, ...] = eqx.field(static=True)
    model: BRepModel | None
    association_graph: AssociationGraph | None = eqx.field(static=True)
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        status: DirectModelingStatus,
        reason: str,
        source_model_id: str,
        moved_faces: tuple[BRepEntityId, ...],
        model: BRepModel | None,
        association_graph: AssociationGraph | None = None,
        evidence: CertifiedApproximationEvidence | None = None,
    ) -> None:
        parsed_status = parse(status, DirectModelingStatus, "BRepDirectEditResult.status")
        if not isinstance(reason, str) or not reason:
            raise ValueError("BRepDirectEditResult.reason must be a nonempty string.")
        if not isinstance(source_model_id, str) or not source_model_id:
            raise ValueError(
                "BRepDirectEditResult.source_model_id must be a nonempty string."
            )
        faces_tuple = tuple(moved_faces)
        if any(
            not isinstance(face, BRepEntityId)
            or face.kind != "face"
            or face.source_revision != source_model_id
            for face in faces_tuple
        ):
            raise ValueError(
                "BRepDirectEditResult.moved_faces must contain exact source face IDs."
            )
        if (parsed_status == "certified") != (
            model is not None and association_graph is not None
        ):
            raise ValueError(
                "BRepDirectEditResult must publish model and association_graph iff certified."
            )
        if association_graph is not None and (
            association_graph.source_revision.revision_id != source_model_id
            or model is None
            or association_graph.target_revision.revision_id != model.source_revision
        ):
            raise ValueError(
                "BRepDirectEditResult.association_graph must bind exact source and target revisions."
            )
        self.status = parsed_status
        self.reason = reason
        self.source_model_id = source_model_id
        self.moved_faces = faces_tuple
        self.model = model
        self.association_graph = association_graph
        self.evidence = evidence
        self.result_id = canonical_fingerprint(
            {
                "kind": "brep-direct-edit-result",
                "status": parsed_status,
                "reason": reason,
                "source_model_id": source_model_id,
                "moved_faces": tuple(
                    (face.source_id, face.index, face.occurrence_path)
                    for face in faces_tuple
                ),
                "target_model_id": None if model is None else model.model_id,
                "evidence_id": None if evidence is None else evidence.evidence_id,
            }
        )


# ---------------------------------------------------------------------------
# Exact rational 3D vector and rigid-motion algebra


def _add3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale3(factor: Fraction, v: _Vec3F, /) -> _Vec3F:
    return (factor * v[0], factor * v[1], factor * v[2])


def _dot3(a: _Vec3F, b: _Vec3F, /) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: _Vec3F, b: _Vec3F, /) -> _Vec3F:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _to_f3(v: _Vec3F, /) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _to_f2(v: _Vec2F, /) -> tuple[float, float]:
    return (float(v[0]), float(v[1]))


def _to_np3(v: _Vec3F, /) -> np.ndarray:
    return np.asarray(_to_f3(v), dtype=np.float64)


def _vec3_from_f64(values: np.ndarray, /) -> _Vec3F:
    arr = np.asarray(values, dtype=np.float64).reshape((3,))
    return (
        Fraction.from_float(float(arr[0])),
        Fraction.from_float(float(arr[1])),
        Fraction.from_float(float(arr[2])),
    )


def _fraction_vec3(value: object, /) -> _Vec3F | None:
    if not isinstance(value, tuple) or len(value) != 3:
        return None
    a, b, c = value
    if isinstance(a, Fraction) and isinstance(b, Fraction) and isinstance(c, Fraction):
        return (a, b, c)
    return None


def _exact_sqrt(value: Fraction, /) -> Fraction | None:
    if value < 0:
        return None
    num = math.isqrt(value.numerator)
    den = math.isqrt(value.denominator)
    if num * num == value.numerator and den * den == value.denominator:
        return Fraction(num, den)
    return None


def _exact_vertex(geometry: BRepGeometry, index: int, /) -> _Vec3F:
    exact = geometry.vertex_exact_points[index]
    if exact is not None:
        return exact
    return _vec3_from_f64(np.asarray(geometry.vertex_points[index], dtype=np.float64))


def _mat_vec(matrix: _Mat3F, vector: _Vec3F, /) -> _Vec3F:
    return (
        _dot3(matrix[0], vector),
        _dot3(matrix[1], vector),
        _dot3(matrix[2], vector),
    )


def _rational_cos_sin(angle: float, /) -> tuple[Fraction, Fraction]:
    """Exact rational point on the unit circle matching ``angle``."""
    reduced = math.remainder(angle, _TWO_PI)
    if abs(reduced) <= 1.0e-15:
        return _ONE_F, _ZERO_F
    if abs(reduced - 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, _ONE_F
    if abs(reduced + 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, Fraction(-1)
    if abs(abs(reduced) - math.pi) <= 1.0e-15:
        return Fraction(-1), _ZERO_F
    half_tan = math.tan(0.5 * reduced)
    t = Fraction.from_float(half_tan).limit_denominator(10**8)
    denom = _ONE_F + t * t
    return (_ONE_F - t * t) / denom, (2 * t) / denom


def _mat3_to_f64(matrix: _Mat3F, /) -> np.ndarray:
    return np.asarray(
        [[float(entry) for entry in row] for row in matrix], dtype=np.float64
    )


def _rodrigues_exact(axis: _Vec3F, angle: float, /) -> tuple[_Mat3F, np.ndarray]:
    """Exact rational SO(3) matrix and its consistent float64 realization."""
    axis_np = _to_np3(axis)
    axis_unit = axis_np / float(binary64_norm(axis_np))
    c_f = math.cos(angle)
    s_f = math.sin(angle)
    ux, uy, uz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    k_mat = np.asarray([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    r_f64 = (
        c_f * np.eye(3, dtype=np.float64)
        + s_f * k_mat
        + (1.0 - c_f) * np.outer(axis_unit, axis_unit)
    )
    axis_len = _exact_sqrt(_dot3(axis, axis))
    if axis_len is not None and axis_len > 0:
        u = _scale3(_ONE_F / axis_len, axis)
        c, s = _rational_cos_sin(angle)
        omc = _ONE_F - c
        r_exact: _Mat3F = (
            (
                c + u[0] * u[0] * omc,
                u[0] * u[1] * omc - u[2] * s,
                u[0] * u[2] * omc + u[1] * s,
            ),
            (
                u[1] * u[0] * omc + u[2] * s,
                c + u[1] * u[1] * omc,
                u[1] * u[2] * omc - u[0] * s,
            ),
            (
                u[2] * u[0] * omc - u[1] * s,
                u[2] * u[1] * omc + u[0] * s,
                c + u[2] * u[2] * omc,
            ),
        )
        return r_exact, _mat3_to_f64(r_exact)
    r_cayley = cayley_rational_rotation(r_f64, max_denominator=10**12, as_columns=False)
    return r_cayley, _mat3_to_f64(r_cayley)


@dataclass(frozen=True, slots=True)
class _RigidTransform:
    """Rigid motion x -> rotation_origin + R (x - rotation_origin) + translation."""

    rotation: _Mat3F
    rotation_f64: np.ndarray
    rotation_origin: _Vec3F
    translation: _Vec3F
    is_identity_rotation: bool
    is_identity: bool

    def apply_vector(self, vector: _Vec3F, /) -> _Vec3F:
        if self.is_identity_rotation:
            return vector
        return _mat_vec(self.rotation, vector)

    def apply_point(self, point: _Vec3F, /) -> _Vec3F:
        if self.is_identity_rotation:
            return _add3(point, self.translation)
        shifted = _sub3(point, self.rotation_origin)
        rotated = _mat_vec(self.rotation, shifted)
        return _add3(_add3(self.rotation_origin, rotated), self.translation)

    def apply_vector_f64(self, vector: np.ndarray, /) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float64).reshape((3,))
        if self.is_identity_rotation:
            return vec.copy()
        return self.rotation_f64 @ vec

    def apply_point_f64(self, point: np.ndarray, /) -> np.ndarray:
        pt = np.asarray(point, dtype=np.float64).reshape((3,))
        if self.is_identity_rotation:
            return pt + _to_np3(self.translation)
        orig = _to_np3(self.rotation_origin)
        return orig + self.rotation_f64 @ (pt - orig) + _to_np3(self.translation)


def _identity_mat3() -> _Mat3F:
    return (
        (_ONE_F, _ZERO_F, _ZERO_F),
        (_ZERO_F, _ONE_F, _ZERO_F),
        (_ZERO_F, _ZERO_F, _ONE_F),
    )


def _parse_vec3(value: ConvertibleToArray, name: str, /) -> tuple[np.ndarray, _Vec3F]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3D vector.")
    return arr, _vec3_from_f64(arr)


def _parse_rigid_transform(
    translation: ConvertibleToArray | None,
    rotation_axis_origin: ConvertibleToArray | None,
    rotation_axis_direction: ConvertibleToArray | None,
    rotation_angle: float,
    /,
) -> _RigidTransform:
    if isinstance(rotation_angle, bool) or not isinstance(rotation_angle, Real):
        raise TypeError("brep_move_faces.rotation_angle must be a finite real scalar.")
    angle = float(rotation_angle)
    if not math.isfinite(angle):
        raise ValueError("brep_move_faces.rotation_angle must be finite.")
    if translation is None:
        trans_exact: _Vec3F = (_ZERO_F, _ZERO_F, _ZERO_F)
    else:
        _, trans_exact = _parse_vec3(translation, "brep_move_faces.translation")
    has_rotation = angle != 0.0
    if has_rotation:
        if rotation_axis_origin is None or rotation_axis_direction is None:
            raise ValueError(
                "brep_move_faces requires both rotation_axis_origin and "
                "rotation_axis_direction when rotation_angle is nonzero."
            )
        _, rot_origin = _parse_vec3(
            rotation_axis_origin, "brep_move_faces.rotation_axis_origin"
        )
        axis_np, axis_exact = _parse_vec3(
            rotation_axis_direction, "brep_move_faces.rotation_axis_direction"
        )
        if float(binary64_norm(axis_np)) <= 0.0:
            raise ValueError("brep_move_faces.rotation_axis_direction must be nonzero.")
        rot_exact, rot_f64 = _rodrigues_exact(axis_exact, angle)
    else:
        if rotation_axis_origin is not None:
            _parse_vec3(rotation_axis_origin, "brep_move_faces.rotation_axis_origin")
        if rotation_axis_direction is not None:
            axis_np, _ = _parse_vec3(
                rotation_axis_direction, "brep_move_faces.rotation_axis_direction"
            )
            if float(binary64_norm(axis_np)) <= 0.0:
                raise ValueError(
                    "brep_move_faces.rotation_axis_direction must be nonzero."
                )
        rot_origin = (_ZERO_F, _ZERO_F, _ZERO_F)
        rot_exact = _identity_mat3()
        rot_f64 = np.eye(3, dtype=np.float64)
    is_id_rot = not has_rotation
    is_id = is_id_rot and trans_exact == (_ZERO_F, _ZERO_F, _ZERO_F)
    return _RigidTransform(
        rotation=rot_exact,
        rotation_f64=rot_f64,
        rotation_origin=rot_origin,
        translation=trans_exact,
        is_identity_rotation=is_id_rot,
        is_identity=is_id,
    )


# ---------------------------------------------------------------------------
# Face introspection and constraint expansion


def _require_single_solid(model: BRepModel, /) -> None:
    geometry = model.geometry
    occurrences = tuple(geometry.iter_occurrences())
    if (
        len(geometry.solid_shells) != 1
        or len(geometry.shell_faces) != 1
        or len(geometry.solid_shells[0]) != 1
        or len(occurrences) != 1
        or occurrences[0].solid_index != 0
        or occurrences[0].placement != BRepAffinePlacement.identity()
    ):
        raise _DirectEditFailure(
            "unsupported",
            "direct modeling requires one unplaced solid occurrence with one shell",
        )


def _effective_face_orientation(model: BRepModel, face: int, /) -> int:
    geometry = model.geometry
    shell_pos = geometry.shell_faces[0].index(face)
    return (
        int(np.asarray(model.orientation)[face])
        * geometry.shell_orientations[0][shell_pos]
    )


@dataclass(frozen=True, slots=True)
class _AxisInfo:
    """Extracted axis/center and radial orientation for curved analytic faces."""

    kind: AnalyticAxisKind
    origin: _Vec3F
    first_axis: _Vec3F
    second_axis: _Vec3F
    axis: _Vec3F
    radius: Fraction
    major_radius: Fraction | None
    slope: Fraction
    radial_sign: int
    is_revolved: bool


def _cylinder_radial_sign(
    model: BRepModel,
    face: int,
    first_axis: _Vec3F,
    second_axis: _Vec3F,
    axis: _Vec3F,
    /,
) -> int:
    handed = _dot3(_cross3(first_axis, second_axis), axis)
    if handed == 0:
        raise _DirectEditFailure(
            "unsupported", f"degenerate analytic frame on face {face}"
        )
    frame_sign = 1 if handed > 0 else -1
    return _effective_face_orientation(model, face) * frame_sign


def _axis_info(model: BRepModel, face: int, /) -> _AxisInfo | None:
    patch = model.patches[face]
    if isinstance(patch, CylinderPatch):
        origin = _fraction_vec3(patch.origin_exact)
        first = _fraction_vec3(patch.first_axis_exact)
        second = _fraction_vec3(patch.second_axis_exact)
        axis = _fraction_vec3(patch.axis_exact)
        radius = patch.radius_exact
        if (
            origin is None
            or first is None
            or second is None
            or axis is None
            or not isinstance(radius, Fraction)
        ):
            return None
        sign = _cylinder_radial_sign(model, face, first, second, axis)
        return _AxisInfo(
            kind="cylinder",
            origin=origin,
            first_axis=first,
            second_axis=second,
            axis=axis,
            radius=radius,
            major_radius=None,
            slope=_ZERO_F,
            radial_sign=sign,
            is_revolved=False,
        )
    if isinstance(patch, ConePatch):
        origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        axis = _vec3_from_f64(np.asarray(patch.axis, dtype=np.float64))
        radius = Fraction.from_float(float(np.asarray(patch.reference_radius)))
        slope = Fraction.from_float(math.tan(float(np.asarray(patch.semi_angle))))
        sign = _cylinder_radial_sign(model, face, first, second, axis)
        return _AxisInfo(
            kind="cone",
            origin=origin,
            first_axis=first,
            second_axis=second,
            axis=axis,
            radius=radius,
            major_radius=None,
            slope=slope,
            radial_sign=sign,
            is_revolved=False,
        )
    if isinstance(patch, SpherePatch):
        origin = _vec3_from_f64(np.asarray(patch.center, dtype=np.float64))
        first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        axis = _vec3_from_f64(np.asarray(patch.axis, dtype=np.float64))
        radius = Fraction.from_float(float(np.asarray(patch.radius)))
        sign = _cylinder_radial_sign(model, face, first, second, axis)
        return _AxisInfo(
            kind="sphere",
            origin=origin,
            first_axis=first,
            second_axis=second,
            axis=axis,
            radius=radius,
            major_radius=None,
            slope=_ZERO_F,
            radial_sign=sign,
            is_revolved=False,
        )
    if isinstance(patch, TorusPatch):
        origin = _fraction_vec3(patch.center_exact)
        first = _fraction_vec3(patch.first_axis_exact)
        second = _fraction_vec3(patch.second_axis_exact)
        axis = _fraction_vec3(patch.axis_exact)
        major = patch.major_radius_exact
        minor = patch.minor_radius_exact
        if (
            origin is None
            or first is None
            or second is None
            or axis is None
            or not isinstance(major, Fraction)
            or not isinstance(minor, Fraction)
        ):
            return None
        sign = _cylinder_radial_sign(model, face, first, second, axis)
        return _AxisInfo(
            kind="torus",
            origin=origin,
            first_axis=first,
            second_axis=second,
            axis=axis,
            radius=minor,
            major_radius=major,
            slope=_ZERO_F,
            radial_sign=sign,
            is_revolved=False,
        )
    if isinstance(patch, RevolutionSurface):
        wall = _revolved_hole_wall(model, face)
        if wall is not None:
            handed = _dot3(_cross3(wall.first_axis, wall.second_axis), wall.axis)
            sign = (
                _effective_face_orientation(model, face)
                * wall.orientation_sign
                * (1 if handed > 0 else -1)
            )
            return _AxisInfo(
                kind="cylinder" if wall.family == "revolved-cylinder" else "cone",
                origin=wall.origin,
                first_axis=wall.first_axis,
                second_axis=wall.second_axis,
                axis=wall.axis,
                radius=wall.reference_radius,
                major_radius=None,
                slope=wall.slope,
                radial_sign=sign,
                is_revolved=True,
            )
        if isinstance(patch.curve, CircleCurve):
            center = _fraction_vec3(patch.curve.center_exact)
            axis_dir = _vec3_from_f64(np.asarray(patch.axis_direction, dtype=np.float64))
            first = _fraction_vec3(patch.curve.first_axis_exact)
            second = _fraction_vec3(patch.curve.second_axis_exact)
            radius = patch.curve.radius_exact
            if (
                center is not None
                and first is not None
                and second is not None
                and isinstance(radius, Fraction)
            ):
                axis_orig = _vec3_from_f64(
                    np.asarray(patch.axis_origin, dtype=np.float64)
                )
                if not any(_cross3(_sub3(center, axis_orig), axis_dir)):
                    return _AxisInfo(
                        kind="sphere",
                        origin=center,
                        first_axis=first,
                        second_axis=second,
                        axis=axis_dir,
                        radius=radius,
                        major_radius=None,
                        slope=_ZERO_F,
                        radial_sign=_effective_face_orientation(model, face),
                        is_revolved=True,
                    )
    return None


def _axes_coaxial(first: _AxisInfo, second: _AxisInfo, /) -> bool:
    if first.kind == "sphere" and second.kind == "sphere":
        return first.origin == second.origin
    if first.kind == "sphere":
        return not any(_cross3(_sub3(first.origin, second.origin), second.axis))
    if second.kind == "sphere":
        return not any(_cross3(_sub3(second.origin, first.origin), first.axis))
    if any(_cross3(first.axis, second.axis)):
        return False
    return not any(_cross3(_sub3(second.origin, first.origin), first.axis))


def _is_planar_revolution(model: BRepModel, face: int, /) -> bool:
    patch = model.patches[face]
    if not isinstance(patch, RevolutionSurface):
        return False
    line = _line_vector3(patch.curve)
    if line is None:
        return False
    axis = _vec3_from_f64(np.asarray(patch.axis_direction, dtype=np.float64))
    return _dot3(line[1], axis) == 0


def _is_blend_or_curved_face(model: BRepModel, face: int, /) -> bool:
    return planar_carrier(model.patches[face]) is None and not _is_planar_revolution(
        model, face
    )


def _face_planar_carrier(model: BRepModel, face: int, /) -> PlanePatch | None:
    direct = planar_carrier(model.patches[face])
    if direct is not None:
        return direct
    patch = model.patches[face]
    if not isinstance(patch, RevolutionSurface):
        return None
    line = _line_vector3(patch.curve)
    if line is None:
        return None
    axis_origin = _vec3_from_f64(np.asarray(patch.axis_origin, dtype=np.float64))
    axis = _vec3_from_f64(np.asarray(patch.axis_direction, dtype=np.float64))
    if _dot3(axis, axis) != 1 or _dot3(line[1], axis) != 0 or not any(line[1]):
        return None
    second = _cross3(axis, line[1])
    if not any(second):
        return None
    height = _dot3(_sub3(line[0], axis_origin), axis)
    origin = _add3(axis_origin, _scale3(height, axis))
    return PlanePatch(_to_np3(origin), _to_np3(line[1]), _to_np3(second))


def _expand_face_selection(
    model: BRepModel,
    initial: set[int],
    constraint: DirectMoveConstraint,
    *,
    include_internal_caps: bool,
) -> set[int]:
    expanded = set(initial)
    match constraint:
        case "none":
            return expanded
        case "preserve_concentric":
            axis_bank = {
                face: info
                for face in range(len(model.patches))
                if (info := _axis_info(model, face)) is not None
            }
            seed_infos = [
                axis_bank[face] for face in sorted(expanded) if face in axis_bank
            ]
            if not seed_infos:
                return expanded
            for face, info in axis_bank.items():
                if any(_axes_coaxial(seed, info) for seed in seed_infos):
                    expanded.add(face)
            if include_internal_caps:
                changed = True
                while changed:
                    changed = False
                    for face in range(len(model.patches)):
                        if face in expanded:
                            continue
                        if _face_planar_carrier(model, face) is None:
                            continue
                        neighbors: set[int] = set()
                        for edge in model.topology.face_edges[face]:
                            for other in model.topology.edge_faces[edge]:
                                if other != face:
                                    neighbors.add(other)
                        if neighbors and neighbors <= expanded:
                            expanded.add(face)
                            changed = True
            return expanded
        case "preserve_tangent":
            edge_records = brep_edge_classification(model, model.geometry)
            queue: deque[int] = deque(sorted(expanded))
            while queue:
                current = queue.popleft()
                for edge in model.topology.face_edges[current]:
                    bounds = np.asarray(
                        edge_records[edge].dihedral_range, dtype=np.float64
                    )
                    if not (
                        bounds.shape == (2,)
                        and bounds[0] <= 1.0e-5
                        and bounds[1] >= -1.0e-5
                    ):
                        continue
                    for neighbor in model.topology.edge_faces[edge]:
                        if neighbor == current or neighbor in expanded:
                            continue
                        if _is_blend_or_curved_face(model, neighbor):
                            expanded.add(neighbor)
                            queue.append(neighbor)
            return expanded
        case _:
            assert_never(constraint)


# ---------------------------------------------------------------------------
# Staging, certification, and lineage publication


def _stage_and_assemble(
    source: BRepModel,
    builder: Builder,
    shells: _Shells,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> tuple[BRepModel, float]:
    shell_faces, shell_orientations, solid_shells = shells
    try:
        provisional = builder.geometry(
            solid=True,
            shell_faces=shell_faces,
            shell_orientations=shell_orientations,
            solid_shells=solid_shells,
            assembly_graph=source.geometry.assembly_graph,
        )
    except ValueError as error:
        raise _DirectEditFailure(
            "unresolved", f"direct edit endpoint gap certification failed: {error}"
        ) from error
    prov_geom, patches, prov_bounds, _, _, _ = provisional
    try:
        _validate_degenerate_coedge_poles(prov_geom, patches)
        face_gaps = _certify_edge_face_gap_bounds(
            prov_geom,
            patches,
            exact_unsupported=True,
            parameter_bounds=prov_bounds,
            certified_degenerate_coedges=True,
        )
    except ValueError as error:
        raise _DirectEditFailure(
            "unresolved", f"direct edit edge-face gap certification failed: {error}"
        ) from error
    staged = builder.geometry(
        solid=True,
        shell_faces=shell_faces,
        shell_orientations=shell_orientations,
        solid_shells=solid_shells,
        assembly_graph=source.geometry.assembly_graph,
        edge_vertex_gap_bounds=prov_geom.edge_vertex_gap_bounds,
        edge_face_gap_bounds=face_gaps,
    )
    target = assemble_brep_model(
        staged[0],
        staged[1],
        staged[2],
        staged[3],
        staged[4],
        coordinate_contract=source.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=staged[5],
    )
    mass = brep_mass_properties(target, relative_tolerance=1.0e-6)
    if not mass.status or mass.status[0] != "certified":
        reason = mass.reasons[0] if mass.reasons else "no solid occurrence"
        raise _DirectEditFailure(
            "unresolved",
            f"direct edit could not certify target volume via brep_mass_properties: {reason}",
        )
    if float(np.asarray(mass.volume_enclosures[0, 0])) <= 0.0:
        raise _DirectEditFailure(
            "topology_flip",
            "direct edit produced non-positive certified solid volume",
        )
    v_gap = (
        max((max(row) for row in prov_geom.edge_vertex_gap_bounds), default=0.0)
        if prov_geom.edge_vertex_gap_bounds is not None
        else 0.0
    )
    f_gap = max(face_gaps, default=0.0) if face_gaps is not None else 0.0
    max_gap = fraction_up(Fraction(v_gap) + Fraction(f_gap))
    return target, max_gap


def _build_direct_result(
    source: BRepModel,
    target: BRepModel,
    moved_indices: set[int],
    images: dict[str, dict[int, int]],
    *,
    operation: str,
    reason: str,
    position_bound: float,
    fixed_topology: bool,
) -> BRepDirectEditResult:
    graph = _association_graph_for_images(source, target, images, operation)
    evidence = CertifiedApproximationEvidence(
        status="certified",
        operation=operation,
        source_revisions=(source.source_revision,),
        target_revision=target.source_revision,
        policy_id=_EXACT_DIRECT_MODELING_POLICY_ID,
        position_bound=position_bound,
        angular_bound=0.0,
        minimum_jacobian_lower_bound=1.0,
        regularity_certified=True,
        non_self_intersection_certified=True,
        differentiable_fixed_topology=fixed_topology,
        reason=reason,
    )
    moved_ids = tuple(source.face_ids[index] for index in sorted(moved_indices))
    return BRepDirectEditResult(
        status="certified",
        reason=reason,
        source_model_id=source.source_revision,
        moved_faces=moved_ids,
        model=target,
        association_graph=graph,
        evidence=evidence,
    )


def _refusal_result(
    source: BRepModel,
    moved_indices: set[int],
    status: DirectModelingStatus,
    reason: str,
    /,
) -> BRepDirectEditResult:
    moved_ids = tuple(source.face_ids[index] for index in sorted(moved_indices))
    return BRepDirectEditResult(
        status=status,
        reason=reason,
        source_model_id=source.source_revision,
        moved_faces=moved_ids,
        model=None,
        association_graph=None,
        evidence=None,
    )


def _plane_uv_exact(
    origin: _Vec3F, first: _Vec3F, second: _Vec3F, point: _Vec3F, /
) -> _Vec2F:
    delta = _sub3(point, origin)
    g00 = _dot3(first, first)
    g01 = _dot3(first, second)
    g11 = _dot3(second, second)
    det = g00 * g11 - g01 * g01
    if det == 0:
        raise _DirectEditFailure("unresolved", "degenerate plane basis in chart solve")
    r0 = _dot3(delta, first)
    r1 = _dot3(delta, second)
    return ((r0 * g11 - r1 * g01) / det, (g00 * r1 - g01 * r0) / det)


def _plane_pcurve_exact(
    patch: PlanePatch, p0: _Vec3F, p1: _Vec3F, /
) -> tuple[LineCurve, _Vec2F, _Vec2F]:
    origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
    first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
    second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
    uv0 = _plane_uv_exact(origin, first, second, p0)
    uv1 = _plane_uv_exact(origin, first, second, p1)
    duv = (uv1[0] - uv0[0], uv1[1] - uv0[1])
    pcurve = LineCurve(
        _to_f2(uv0),
        _to_f2(duv),
        origin_exact=uv0,
        direction_exact=duv,
    )
    return pcurve, uv0, uv1


def _box_from_uvs(uvs: Sequence[_Vec2F], /) -> np.ndarray:
    u_lo = min(fraction_down(pt[0]) for pt in uvs)
    u_hi = max(fraction_up(pt[0]) for pt in uvs)
    v_lo = min(fraction_down(pt[1]) for pt in uvs)
    v_hi = max(fraction_up(pt[1]) for pt in uvs)
    return np.asarray([[u_lo, v_lo], [u_hi, v_hi]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Engine 1: Rigid whole-solid transform


def _transform_patch(
    patch: AbstractSurfacePatch, transform: _RigidTransform, /
) -> AbstractSurfacePatch:
    if isinstance(patch, PlanePatch):
        orig_ex = transform.apply_point(
            _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        )
        first_ex = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        )
        second_ex = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        )
        return PlanePatch(_to_np3(orig_ex), _to_np3(first_ex), _to_np3(second_ex))
    if isinstance(patch, CylinderPatch):
        origin = _fraction_vec3(patch.origin_exact)
        first = _fraction_vec3(patch.first_axis_exact)
        second = _fraction_vec3(patch.second_axis_exact)
        axis = _fraction_vec3(patch.axis_exact)
        if origin is None or first is None or second is None or axis is None:
            raise _DirectEditFailure(
                "unsupported", "cylinder transform requires rational exact coefficients"
            )
        new_o = transform.apply_point(origin)
        new_x = transform.apply_vector(first)
        new_y = transform.apply_vector(second)
        new_a = transform.apply_vector(axis)
        return CylinderPatch(
            _to_np3(new_o),
            _to_np3(new_x),
            _to_np3(new_y),
            _to_np3(new_a),
            float(np.asarray(patch.radius)),
            origin_exact=new_o,
            first_axis_exact=new_x,
            second_axis_exact=new_y,
            axis_exact=new_a,
            radius_exact=patch.radius_exact,
        )
    if isinstance(patch, ConePatch):
        new_o = transform.apply_point(
            _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        )
        new_x = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        )
        new_y = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        )
        new_a = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.axis, dtype=np.float64))
        )
        return ConePatch(
            _to_np3(new_o),
            _to_np3(new_x),
            _to_np3(new_y),
            _to_np3(new_a),
            float(np.asarray(patch.reference_radius)),
            float(np.asarray(patch.semi_angle)),
        )
    if isinstance(patch, SpherePatch):
        new_c = transform.apply_point(
            _vec3_from_f64(np.asarray(patch.center, dtype=np.float64))
        )
        new_x = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        )
        new_y = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        )
        new_a = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.axis, dtype=np.float64))
        )
        return SpherePatch(
            _to_np3(new_c),
            _to_np3(new_x),
            _to_np3(new_y),
            _to_np3(new_a),
            float(np.asarray(patch.radius)),
        )
    if isinstance(patch, TorusPatch):
        center = _fraction_vec3(patch.center_exact)
        first = _fraction_vec3(patch.first_axis_exact)
        second = _fraction_vec3(patch.second_axis_exact)
        axis = _fraction_vec3(patch.axis_exact)
        if center is None or first is None or second is None or axis is None:
            raise _DirectEditFailure(
                "unsupported", "torus transform requires rational exact coefficients"
            )
        new_c = transform.apply_point(center)
        new_x = transform.apply_vector(first)
        new_y = transform.apply_vector(second)
        new_a = transform.apply_vector(axis)
        return TorusPatch(
            _to_np3(new_c),
            _to_np3(new_x),
            _to_np3(new_y),
            _to_np3(new_a),
            float(np.asarray(patch.major_radius)),
            float(np.asarray(patch.minor_radius)),
            center_exact=new_c,
            first_axis_exact=new_x,
            second_axis_exact=new_y,
            axis_exact=new_a,
            major_radius_exact=patch.major_radius_exact,
            minor_radius_exact=patch.minor_radius_exact,
        )
    if isinstance(patch, RevolutionSurface):
        new_curve = _transform_curve(patch.curve, transform)
        new_o = transform.apply_point(
            _vec3_from_f64(np.asarray(patch.axis_origin, dtype=np.float64))
        )
        new_a = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.axis_direction, dtype=np.float64))
        )
        return RevolutionSurface(new_curve, _to_np3(new_o), _to_np3(new_a))
    if isinstance(patch, ExtrusionSurface):
        new_curve = _transform_curve(patch.curve, transform)
        new_d = transform.apply_vector(
            _vec3_from_f64(np.asarray(patch.direction, dtype=np.float64))
        )
        return ExtrusionSurface(new_curve, _to_np3(new_d))
    raise _DirectEditFailure(
        "unsupported",
        f"whole-solid rigid move does not support patch family {type(patch).__name__}",
    )


def _transform_curve(
    curve: AbstractCurve, transform: _RigidTransform, /
) -> AbstractCurve:
    if isinstance(curve, ExactLineCurve):
        if len(curve.first_exact) != 3 or len(curve.last_exact) != 3:
            raise _DirectEditFailure("unsupported", "expected 3D ExactLineCurve")
        p0 = transform.apply_point(
            (curve.first_exact[0], curve.first_exact[1], curve.first_exact[2])
        )
        p1 = transform.apply_point(
            (curve.last_exact[0], curve.last_exact[1], curve.last_exact[2])
        )
        return ExactLineCurve(p0, p1)
    if isinstance(curve, LineCurve):
        orig = _fraction_vec3(curve.origin_exact)
        direc = _fraction_vec3(curve.direction_exact)
        if orig is None or direc is None:
            raise _DirectEditFailure(
                "unsupported", "line transform requires rational exact coefficients"
            )
        new_o = transform.apply_point(orig)
        new_d = transform.apply_vector(direc)
        return LineCurve(
            _to_np3(new_o), _to_np3(new_d), origin_exact=new_o, direction_exact=new_d
        )
    if isinstance(curve, CircleCurve):
        center = _fraction_vec3(curve.center_exact)
        first = _fraction_vec3(curve.first_axis_exact)
        second = _fraction_vec3(curve.second_axis_exact)
        if center is None or first is None or second is None:
            raise _DirectEditFailure(
                "unsupported", "circle transform requires rational exact coefficients"
            )
        new_c = transform.apply_point(center)
        new_x = transform.apply_vector(first)
        new_y = transform.apply_vector(second)
        return CircleCurve(
            _to_np3(new_c),
            _to_np3(new_x),
            _to_np3(new_y),
            float(np.asarray(curve.radius)),
            center_exact=new_c,
            first_axis_exact=new_x,
            second_axis_exact=new_y,
            radius_exact=curve.radius_exact,
        )
    raise _DirectEditFailure(
        "unsupported",
        f"rigid curve transform does not support curve family {type(curve).__name__}",
    )


def _rebind_pcurve_patch(
    pcurve: AbstractCurve, new_patch: AbstractSurfacePatch, /
) -> AbstractCurve:
    if isinstance(pcurve, PeriodicPCurve):
        return PeriodicPCurve(pcurve.source_curve, new_patch, pcurve.period_shifts)
    return pcurve


def _rebind_period_roots_for_face(
    roots: tuple[RootEndpoint | None, RootEndpoint | None],
    old_patches: tuple[AbstractSurfacePatch, ...],
    new_patches: tuple[AbstractSurfacePatch, ...],
    pcurve: AbstractCurve,
    /,
) -> tuple[RootEndpoint | None, RootEndpoint | None]:
    rebound: list[RootEndpoint | None] = []
    for root in roots:
        if isinstance(root, NativePeriodEndpoint):
            new_patch = None
            if root.patch is not None:
                for old_p, new_p in zip(old_patches, new_patches, strict=True):
                    if root.patch is old_p:
                        new_patch = new_p
                        break
            rebound.append(
                NativePeriodEndpoint(
                    pcurve,
                    new_patch,
                    root.axis,
                    rational=root.rational,
                    turns=root.turns,
                )
            )
        else:
            rebound.append(None)
    return (rebound[0], rebound[1])


def _rebind_edge_roots(
    roots: tuple[RootEndpoint | None, RootEndpoint | None],
    new_curve: AbstractCurve,
    old_patches: tuple[AbstractSurfacePatch, ...],
    new_patches: tuple[AbstractSurfacePatch, ...],
    /,
) -> tuple[RootEndpoint | None, RootEndpoint | None]:
    rebound: list[RootEndpoint | None] = []
    for root in roots:
        if isinstance(root, NativePeriodEndpoint):
            new_patch = None
            if root.patch is not None:
                for old_p, new_p in zip(old_patches, new_patches, strict=True):
                    if root.patch is old_p:
                        new_patch = new_p
                        break
            rebound.append(
                NativePeriodEndpoint(
                    new_curve,
                    new_patch,
                    root.axis,
                    rational=root.rational,
                    turns=root.turns,
                )
            )
        else:
            rebound.append(None)
    return (rebound[0], rebound[1])


def _rebind_coedge_roots(
    roots: tuple[RootEndpoint | None, RootEndpoint | None],
    new_pcurve: AbstractCurve,
    new_patch: AbstractSurfacePatch,
    /,
) -> tuple[RootEndpoint | None, RootEndpoint | None]:
    rebound: list[RootEndpoint | None] = []
    for root in roots:
        if isinstance(root, NativePeriodEndpoint):
            rebound.append(
                NativePeriodEndpoint(
                    new_pcurve,
                    None if root.patch is None else new_patch,
                    root.axis,
                    rational=root.rational,
                    turns=root.turns,
                )
            )
        else:
            rebound.append(None)
    return (rebound[0], rebound[1])


def _move_whole_solid(
    model: BRepModel,
    moved_indices: set[int],
    transform: _RigidTransform,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDirectEditResult:
    geometry = model.geometry
    builder = Builder()
    new_patches = tuple(_transform_patch(patch, transform) for patch in model.patches)
    for vertex in range(geometry.topology.num_vertices):
        old_exact = _exact_vertex(geometry, vertex)
        new_exact = transform.apply_point(old_exact)
        builder.vertex(_to_np3(new_exact), exact_point=new_exact)
    for edge in range(len(geometry.edge_curves)):
        curve_idx = geometry.edge_curves[edge]
        first, last = (float(v) for v in np.asarray(geometry.edge_ranges[edge]))
        start, end = geometry.edge_vertices[edge]
        if curve_idx < 0:
            old_roots = geometry.edge_endpoint_roots[edge]
            owner_coedge = next(
                c for c, e in enumerate(geometry.coedge_edges) if e == edge
            )
            builder.degenerate(
                start,
                first,
                last,
                endpoint_roots=(None, None)
                if all(r is None for r in old_roots)
                else _rebind_period_roots_for_face(
                    old_roots,
                    model.patches,
                    new_patches,
                    geometry.pcurves[owner_coedge],
                ),
            )
            continue
        source_curve = geometry.curves[curve_idx]
        if not isinstance(source_curve, AbstractCurve):
            raise _DirectEditFailure(
                "unsupported", "whole-solid move requires AbstractCurve carriers"
            )
        new_curve = _transform_curve(source_curve, transform)
        new_roots = _rebind_edge_roots(
            geometry.edge_endpoint_roots[edge],
            new_curve,
            model.patches,
            new_patches,
        )
        builder.edge(new_curve, first, last, start, end, endpoint_roots=new_roots)
    coedge_owners = [-1] * len(geometry.coedge_edges)
    for fi, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for coedge in loop:
                coedge_owners[coedge] = fi
    for coedge, edge in enumerate(geometry.coedge_edges):
        owner = coedge_owners[coedge]
        old_pcurve = geometry.pcurves[coedge]
        new_pcurve = _rebind_pcurve_patch(old_pcurve, new_patches[owner])
        new_roots = _rebind_coedge_roots(
            geometry.coedge_endpoint_roots[coedge],
            new_pcurve,
            new_patches[owner],
        )
        builder.coedge(
            edge,
            geometry.coedge_senses[coedge],
            new_pcurve,
            endpoint_roots=new_roots,
        )
    for fi, patch in enumerate(new_patches):
        builder.face(
            patch,
            np.asarray(model.parameter_bounds[fi], dtype=np.float64),
            int(np.asarray(model.orientation)[fi]),
            model.physical_tags[fi],
            [list(loop) for loop in geometry.face_loops[fi]],
        )
    shells: _Shells = (
        geometry.shell_faces,
        geometry.shell_orientations,
        geometry.solid_shells,
    )
    target, max_gap = _stage_and_assemble(
        model, builder, shells, tessellation=tessellation, source_id=source_id
    )
    images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(model.patches))},
        "edge": {i: i for i in range(len(geometry.edge_curves))},
        "vertex": {i: i for i in range(geometry.topology.num_vertices)},
    }
    return _build_direct_result(
        model,
        target,
        moved_indices,
        images,
        operation="brep_move_faces",
        reason="exact rigid solid transform preserving full topology and lineage",
        position_bound=max_gap,
        fixed_topology=True,
    )


# ---------------------------------------------------------------------------
# Engine 2: General planar-solid move, rotate, and partial offset


def _plane_outward_equation(
    patch: PlanePatch, effective_orientation: int, /
) -> tuple[_Vec3F, Fraction]:
    first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
    second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
    origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
    normal = _scale3(Fraction(effective_orientation), _cross3(first, second))
    if normal == (_ZERO_F, _ZERO_F, _ZERO_F):
        raise _DirectEditFailure("unresolved", "degenerate planar face normal")
    return normal, _dot3(normal, origin)


def _offset_plane_patch(
    patch: PlanePatch,
    effective_orientation: int,
    distance: Fraction,
    /,
) -> PlanePatch:
    first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
    second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
    origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
    raw_normal = _scale3(Fraction(effective_orientation), _cross3(first, second))
    length = _exact_sqrt(_dot3(raw_normal, raw_normal))
    if length is not None and length > 0:
        unit_n = _scale3(_ONE_F / length, raw_normal)
        new_origin = _add3(origin, _scale3(distance, unit_n))
        return PlanePatch(_to_np3(new_origin), patch.first_axis, patch.second_axis)
    n_np = _to_np3(raw_normal)
    n_unit = n_np / float(binary64_norm(n_np))
    new_origin_np = np.asarray(patch.origin, dtype=np.float64) + float(distance) * n_unit
    return PlanePatch(new_origin_np, patch.first_axis, patch.second_axis)


def _solve_planar_vertices(
    geometry: BRepGeometry,
    planes: tuple[_PlaneF, ...],
    /,
) -> tuple[_Vec3F, ...]:
    incident: list[set[int]] = [set() for _ in range(geometry.topology.num_vertices)]
    for face, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                for vertex in geometry.edge_vertices[edge]:
                    incident[vertex].add(face)
    solved: list[_Vec3F] = []
    for vertex, faces in enumerate(incident):
        candidate: _Vec3F | None = None
        for triple in combinations(sorted(faces), 3):
            matrix = tuple(planes[f][0] for f in triple)
            if determinant_exact(matrix) != 0:
                rhs = tuple(planes[f][1] for f in triple)
                coords = _solve(matrix, rhs)
                candidate = (coords[0], coords[1], coords[2])
                break
        if candidate is None:
            raise _DirectEditFailure(
                "topology_flip",
                f"moved planes became parallel or singular at vertex {vertex}",
            )
        for face in faces:
            if _dot3(planes[face][0], candidate) != planes[face][1]:
                raise _DirectEditFailure(
                    "unsupported",
                    f"non-simple vertex {vertex} has non-concurrent moved incident planes",
                )
        solved.append(candidate)
    return tuple(solved)


def _signed_polyhedron_volume(
    geometry: BRepGeometry,
    vertices: tuple[_Vec3F, ...],
    orientations: tuple[int, ...],
    /,
) -> Fraction:
    total = _ZERO_F
    for face, loops in enumerate(geometry.face_loops):
        orient = orientations[face]
        for loop in loops:
            pts = [
                vertices[
                    geometry.edge_vertices[geometry.coedge_edges[c]][
                        0 if geometry.coedge_senses[c] == 1 else 1
                    ]
                ]
                for c in loop
            ]
            if len(pts) < 3:
                continue
            p0 = pts[0]
            for idx in range(1, len(pts) - 1):
                det = _dot3(p0, _cross3(pts[idx], pts[idx + 1]))
                total += orient * det
    return total / 6


def _box3_exact(
    points: Sequence[_Vec3F], /
) -> tuple[
    tuple[Fraction, Fraction], tuple[Fraction, Fraction], tuple[Fraction, Fraction]
]:
    return (
        (min(p[0] for p in points), max(p[0] for p in points)),
        (min(p[1] for p in points), max(p[1] for p in points)),
        (min(p[2] for p in points), max(p[2] for p in points)),
    )


def _boxes_overlap3_exact(
    first: tuple[
        tuple[Fraction, Fraction], tuple[Fraction, Fraction], tuple[Fraction, Fraction]
    ],
    second: tuple[
        tuple[Fraction, Fraction], tuple[Fraction, Fraction], tuple[Fraction, Fraction]
    ],
    /,
) -> bool:
    return all(
        first[ax][0] <= second[ax][1] and second[ax][0] <= first[ax][1] for ax in range(3)
    )


def _point_on_segment3_exact(pt: _Vec3F, a: _Vec3F, b: _Vec3F, /) -> bool:
    d = _sub3(b, a)
    off = _sub3(pt, a)
    if _cross3(off, d) != (_ZERO_F, _ZERO_F, _ZERO_F):
        return False
    along = _dot3(off, d)
    return _ZERO_F <= along <= _dot3(d, d)


def _segments_touch3_exact(a: _Vec3F, b: _Vec3F, c: _Vec3F, d: _Vec3F, /) -> bool:
    u = _sub3(b, a)
    v = _sub3(d, c)
    w = _sub3(a, c)
    if _dot3(w, _cross3(u, v)) != _ZERO_F:
        return False
    uu = _dot3(u, u)
    uv = _dot3(u, v)
    vv = _dot3(v, v)
    det = uu * vv - uv * uv
    if det != _ZERO_F:
        uw = _dot3(u, w)
        vw = _dot3(v, w)
        s = uv * vw - vv * uw
        t = uu * vw - uv * uw
        if _ZERO_F <= s <= det and _ZERO_F <= t <= det:
            return True
    return (
        _point_on_segment3_exact(a, c, d)
        or _point_on_segment3_exact(b, c, d)
        or _point_on_segment3_exact(c, a, b)
        or _point_on_segment3_exact(d, a, b)
    )


def _uv_in_face_2d(
    uv: Point2F,
    face_loops_2d: tuple[tuple[Point2F, ...], ...],
    /,
    *,
    strict: bool = False,
) -> bool:
    on_edge = any(
        on_segment(uv, (a, b))
        for loop in face_loops_2d
        for a, b in zip(loop, (*loop[1:], loop[0]), strict=True)
    )
    if on_edge:
        return not strict
    return inside_loop(uv, face_loops_2d[0]) and not any(
        inside_loop(uv, hole) for hole in face_loops_2d[1:]
    )


def _check_planar_topology_validity(
    model: BRepModel,
    old_vertices: tuple[_Vec3F, ...],
    new_vertices: tuple[_Vec3F, ...],
    old_planes: tuple[_PlaneF, ...],
    new_planes: tuple[_PlaneF, ...],
    new_patches: tuple[PlanePatch, ...],
    orientations: tuple[int, ...],
    /,
) -> str | None:
    """Return a refusal reason if topology inverted, collapsed, or self-intersected."""
    geometry = model.geometry
    for edge, (start, end) in enumerate(geometry.edge_vertices):
        old_dir = _sub3(old_vertices[end], old_vertices[start])
        new_dir = _sub3(new_vertices[end], new_vertices[start])
        if new_dir == (_ZERO_F, _ZERO_F, _ZERO_F):
            return f"edge {edge} collapsed to zero length"
        incident_faces = model.topology.edge_faces[edge]
        if len(incident_faces) == 2:
            f0, f1 = incident_faces
            old_cross = _cross3(old_planes[f0][0], old_planes[f1][0])
            new_cross = _cross3(new_planes[f0][0], new_planes[f1][0])
            if old_cross != (_ZERO_F, _ZERO_F, _ZERO_F) and new_cross != (
                _ZERO_F,
                _ZERO_F,
                _ZERO_F,
            ):
                old_align = _dot3(old_cross, old_dir)
                new_align = _dot3(new_cross, new_dir)
                if (old_align > 0) != (new_align > 0):
                    return f"edge {edge} reversed orientation (topology flip)"
            elif _dot3(old_dir, new_dir) <= 0:
                return f"edge {edge} reversed direction (topology flip)"
        elif _dot3(old_dir, new_dir) <= 0:
            return f"edge {edge} reversed direction (topology flip)"

    for face, loops in enumerate(geometry.face_loops):
        patch = new_patches[face]
        origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        old_patch = planar_carrier(model.patches[face])
        if old_patch is None:
            return f"face {face} lost planar carrier"
        old_origin = _vec3_from_f64(np.asarray(old_patch.origin, dtype=np.float64))
        old_first = _vec3_from_f64(np.asarray(old_patch.first_axis, dtype=np.float64))
        old_second = _vec3_from_f64(np.asarray(old_patch.second_axis, dtype=np.float64))
        projected_new: list[tuple[Point2F, ...]] = []
        for loop in loops:
            old_uv: list[Point2F] = []
            new_uv: list[Point2F] = []
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                v_idx = geometry.edge_vertices[edge][
                    0 if geometry.coedge_senses[coedge] == 1 else 1
                ]
                old_uv.append(
                    _plane_uv_exact(
                        old_origin, old_first, old_second, old_vertices[v_idx]
                    )
                )
                new_uv.append(_plane_uv_exact(origin, first, second, new_vertices[v_idx]))
            old_area = polygon_area(tuple(old_uv))
            new_area = polygon_area(tuple(new_uv))
            if new_area == 0 or (old_area > 0) != (new_area > 0):
                return f"face {face} inverted or collapsed to zero area"
            ring = tuple(new_uv)
            segments = tuple(zip(ring, (*ring[1:], ring[0]), strict=True))
            for i, seg_a in enumerate(segments):
                for j in range(i + 1, len(segments)):
                    contacts = intersections(seg_a, segments[j])
                    if not contacts:
                        continue
                    adjacent = j == i + 1 or (i == 0 and j == len(segments) - 1)
                    expected = ring[j] if j == i + 1 else ring[0]
                    if not adjacent or any(pt != expected for pt in contacts):
                        return f"face {face} boundary self-intersects"
            projected_new.append(ring)
        for hole_idx, hole in enumerate(projected_new[1:], start=1):
            if not inside_loop(hole[0], projected_new[0]):
                return f"inner loop {hole_idx} exited outer loop on face {face}"
            for seg_h in zip(hole, (*hole[1:], hole[0]), strict=True):
                for other_idx, other in enumerate(projected_new):
                    if other_idx == hole_idx:
                        continue
                    for seg_o in zip(other, (*other[1:], other[0]), strict=True):
                        if intersections(seg_h, seg_o):
                            return f"loops intersect on face {face}"
        for i_a, hole_a in enumerate(projected_new[1:]):
            for hole_b in projected_new[i_a + 2 :]:
                if inside_loop(hole_a[0], hole_b) or inside_loop(hole_b[0], hole_a):
                    return f"inner loops nested inside each other on face {face}"

    volume = _signed_polyhedron_volume(geometry, new_vertices, orientations)
    if volume <= 0:
        return "edited solid inverted to non-positive volume"

    face_vertex_sets = [
        {
            v
            for loop in loops
            for coedge in loop
            for v in geometry.edge_vertices[geometry.coedge_edges[coedge]]
        }
        for loops in geometry.face_loops
    ]
    face_edge_sets = [set(model.topology.face_edges[f]) for f in range(len(new_planes))]
    face_boxes = [
        _box3_exact([new_vertices[v] for v in sorted(vset)]) for vset in face_vertex_sets
    ]
    edge_boxes = [
        _box3_exact((new_vertices[a], new_vertices[b])) for a, b in geometry.edge_vertices
    ]

    for face, (normal, offset) in enumerate(new_planes):
        patch = new_patches[face]
        origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        first = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        second = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        face_loops_2d = tuple(
            tuple(
                _plane_uv_exact(
                    origin,
                    first,
                    second,
                    new_vertices[
                        geometry.edge_vertices[geometry.coedge_edges[c]][
                            0 if geometry.coedge_senses[c] == 1 else 1
                        ]
                    ],
                )
                for c in loop
            )
            for loop in geometry.face_loops[face]
        )
        for vertex, pt in enumerate(new_vertices):
            if vertex in face_vertex_sets[face]:
                continue
            if not _boxes_overlap3_exact(_box3_exact((pt,)), face_boxes[face]):
                continue
            if _dot3(normal, pt) == offset:
                uv = _plane_uv_exact(origin, first, second, pt)
                if _uv_in_face_2d(uv, face_loops_2d, strict=False):
                    return f"non-incident vertex {vertex} collides with face {face}"
        for edge, (u, v) in enumerate(geometry.edge_vertices):
            if edge in face_edge_sets[face]:
                continue
            if not _boxes_overlap3_exact(edge_boxes[edge], face_boxes[face]):
                continue
            du = _dot3(normal, new_vertices[u]) - offset
            dv = _dot3(normal, new_vertices[v]) - offset
            if (du < 0 and dv > 0) or (du > 0 and dv < 0):
                t = du / (du - dv)
                hit = _add3(
                    new_vertices[u], _scale3(t, _sub3(new_vertices[v], new_vertices[u]))
                )
                uv_hit = _plane_uv_exact(origin, first, second, hit)
                if _uv_in_face_2d(uv_hit, face_loops_2d, strict=False):
                    return f"edge {edge} pierces non-incident face {face}"
            elif du == 0 and dv == 0:
                mid = _scale3(Fraction(1, 2), _add3(new_vertices[u], new_vertices[v]))
                uv_mid = _plane_uv_exact(origin, first, second, mid)
                both_non_inc = (
                    u not in face_vertex_sets[face] and v not in face_vertex_sets[face]
                )
                if _uv_in_face_2d(uv_mid, face_loops_2d, strict=not both_non_inc):
                    return f"coplanar edge {edge} penetrates non-incident face {face}"

    for e0, e1 in combinations(range(len(geometry.edge_vertices)), 2):
        a, b = geometry.edge_vertices[e0]
        c, d = geometry.edge_vertices[e1]
        if a in (c, d) or b in (c, d):
            continue
        if _boxes_overlap3_exact(
            edge_boxes[e0], edge_boxes[e1]
        ) and _segments_touch3_exact(
            new_vertices[a], new_vertices[b], new_vertices[c], new_vertices[d]
        ):
            return f"non-adjacent edges {e0} and {e1} intersect in 3D"
    return None


def _edit_planar_solid(
    model: BRepModel,
    moved_indices: set[int],
    *,
    transform: _RigidTransform | None,
    offset_distance: Fraction | None,
    allow_topology_flip: bool,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
    operation: str,
) -> BRepDirectEditResult:
    geometry = model.geometry
    carriers: list[PlanePatch] = []
    for face, patch in enumerate(model.patches):
        carrier = planar_carrier(patch)
        if carrier is None:
            raise _DirectEditFailure(
                "unsupported", f"planar engine requires planar face {face}"
            )
        carriers.append(carrier)
    orientations = tuple(
        _effective_face_orientation(model, f) for f in range(len(carriers))
    )
    old_planes = tuple(
        _plane_outward_equation(patch, orient)
        for patch, orient in zip(carriers, orientations, strict=True)
    )
    new_patches_list: list[PlanePatch] = []
    for face, (patch, orient) in enumerate(zip(carriers, orientations, strict=True)):
        if face not in moved_indices:
            new_patches_list.append(patch)
            continue
        if transform is not None:
            moved_patch = _transform_patch(patch, transform)
            if not isinstance(moved_patch, PlanePatch):
                raise _DirectEditFailure(
                    "unresolved", "transformed plane lost PlanePatch type"
                )
            new_patches_list.append(moved_patch)
        elif offset_distance is not None:
            new_patches_list.append(_offset_plane_patch(patch, orient, offset_distance))
        else:
            raise _DirectEditFailure("unsupported", "no edit specified")
    new_patches = tuple(new_patches_list)
    new_planes = tuple(
        _plane_outward_equation(patch, orient)
        for patch, orient in zip(new_patches, orientations, strict=True)
    )
    old_vertices = tuple(
        _exact_vertex(geometry, v) for v in range(geometry.topology.num_vertices)
    )
    new_vertices = _solve_planar_vertices(geometry, new_planes)
    flip_reason = _check_planar_topology_validity(
        model,
        old_vertices,
        new_vertices,
        old_planes,
        new_planes,
        new_patches,
        orientations,
    )
    if flip_reason is not None:
        if allow_topology_flip:
            raise _DirectEditFailure(
                "topology_flip",
                f"fixed-topology planar re-intersection cannot certify topological flip "
                f"without self-intersection: {flip_reason}",
            )
        raise _DirectEditFailure("topology_flip", flip_reason)

    builder = Builder()
    for pt in new_vertices:
        builder.vertex(_to_np3(pt), exact_point=pt)
    for start, end in geometry.edge_vertices:
        builder.edge(
            ExactLineCurve(new_vertices[start], new_vertices[end]), 0.0, 1.0, start, end
        )
    pcurves: dict[int, LineCurve] = {}
    face_boxes: list[np.ndarray] = []
    for face, loops in enumerate(geometry.face_loops):
        patch = new_patches[face]
        uvs: list[_Vec2F] = []
        for loop in loops:
            for coedge in loop:
                start, end = geometry.edge_vertices[geometry.coedge_edges[coedge]]
                pcurve, uv0, uv1 = _plane_pcurve_exact(
                    patch, new_vertices[start], new_vertices[end]
                )
                pcurves[coedge] = pcurve
                uvs.append(uv0)
                uvs.append(uv1)
        face_boxes.append(_box_from_uvs(uvs))
    for coedge, edge in enumerate(geometry.coedge_edges):
        builder.coedge(edge, geometry.coedge_senses[coedge], pcurves[coedge])
    for face, patch in enumerate(new_patches):
        builder.face(
            patch,
            face_boxes[face],
            int(np.asarray(model.orientation)[face]),
            model.physical_tags[face],
            [list(loop) for loop in geometry.face_loops[face]],
        )
    shells: _Shells = (
        geometry.shell_faces,
        geometry.shell_orientations,
        geometry.solid_shells,
    )
    target, max_gap = _stage_and_assemble(
        model, builder, shells, tessellation=tessellation, source_id=source_id
    )
    images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(model.patches))},
        "edge": {i: i for i in range(len(geometry.edge_curves))},
        "vertex": {i: i for i in range(geometry.topology.num_vertices)},
    }
    return _build_direct_result(
        model,
        target,
        moved_indices,
        images,
        operation=operation,
        reason="exact planar re-intersection preserving topology and entity lineage",
        position_bound=max_gap,
        fixed_topology=True,
    )


# ---------------------------------------------------------------------------
# Engine 3: Analytic curved-feature move and offset (holes, cylinders, bosses)


def _circle_inside_polygon_strict(
    center: _Vec2F, radius: Fraction, outer: tuple[Point2F, ...], /
) -> bool:
    """Return True iff the closed disk (center, radius) lies strictly inside ``outer``."""
    if not inside_loop(center, outer):
        return False
    r2 = radius * radius
    for a, b in zip(outer, (*outer[1:], outer[0]), strict=True):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        seg_len2 = dx * dx + dy * dy
        if seg_len2 == 0:
            return False
        px = center[0] - a[0]
        py = center[1] - a[1]
        proj = px * dx + py * dy
        if proj <= 0:
            dist2 = px * px + py * py
        elif proj >= seg_len2:
            qx = center[0] - b[0]
            qy = center[1] - b[1]
            dist2 = qx * qx + qy * qy
        else:
            cross = px * dy - py * dx
            dist2 = (cross * cross) / seg_len2
        if dist2 <= r2:
            return False
    return True


def _circles_disjoint_strict(
    c1: _Vec2F, r1: Fraction, c2: _Vec2F, r2: Fraction, /
) -> bool:
    dx = c1[0] - c2[0]
    dy = c1[1] - c2[1]
    return dx * dx + dy * dy > (r1 + r2) * (r1 + r2)


def _circle_inside_circle_strict(
    inner_c: _Vec2F, inner_r: Fraction, outer_c: _Vec2F, outer_r: Fraction, /
) -> bool:
    if inner_r >= outer_r:
        return False
    dx = inner_c[0] - outer_c[0]
    dy = inner_c[1] - outer_c[1]
    margin = outer_r - inner_r
    return dx * dx + dy * dy < margin * margin


def _is_clean_cylinder_hole_or_boss_move(
    model: BRepModel,
    moved_indices: set[int],
    /,
) -> tuple[dict[int, _AxisInfo], set[int]] | None:
    """Check whether moved faces form a cylindrical/revolved hole or boss cluster."""
    cyl_infos: dict[int, _AxisInfo] = {}
    internal_planes: set[int] = set()
    for face in sorted(moved_indices):
        info = _axis_info(model, face)
        if info is not None and info.kind in ("cylinder", "cone"):
            cyl_infos[face] = info
            continue
        if _face_planar_carrier(model, face) is not None:
            internal_planes.add(face)
            continue
        return None
    if not cyl_infos:
        return None
    ref_info = next(iter(cyl_infos.values()))
    if any(not _axes_coaxial(ref_info, other) for other in cyl_infos.values()):
        return None
    # Verify internal planar faces only touch faces in the moved cluster (not side walls).
    for p_face in internal_planes:
        for edge in model.topology.face_edges[p_face]:
            for other in model.topology.edge_faces[edge]:
                if other != p_face and other not in moved_indices:
                    return None
    return cyl_infos, internal_planes


def _circle_plane_pcurve(
    plane: PlanePatch,
    center_3d: _Vec3F,
    first_3d: _Vec3F,
    second_3d: _Vec3F,
    radius: Fraction,
    /,
) -> tuple[CircleCurve, int]:
    """Exact 2D CircleCurve p-curve and its UV orientation sign (+1 CCW, -1 CW)."""
    p_orig = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
    p_u = _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64))
    p_v = _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64))
    uv_c = _plane_uv_exact(p_orig, p_u, p_v, center_3d)
    uv_x_pt = _plane_uv_exact(p_orig, p_u, p_v, _add3(center_3d, first_3d))
    uv_y_pt = _plane_uv_exact(p_orig, p_u, p_v, _add3(center_3d, second_3d))
    uv_x = (uv_x_pt[0] - uv_c[0], uv_x_pt[1] - uv_c[1])
    uv_y = (uv_y_pt[0] - uv_c[0], uv_y_pt[1] - uv_c[1])
    len_x = _exact_sqrt(uv_x[0] * uv_x[0] + uv_x[1] * uv_x[1])
    len_y = _exact_sqrt(uv_y[0] * uv_y[0] + uv_y[1] * uv_y[1])
    if len_x is None or len_y is None or len_x != len_y or len_x == 0:
        raise _DirectEditFailure(
            "unsupported",
            "host plane chart must be isotropic for exact circular p-curve transport",
        )
    unit_x = (uv_x[0] / len_x, uv_x[1] / len_x)
    unit_y = (uv_y[0] / len_y, uv_y[1] / len_y)
    det2 = unit_x[0] * unit_y[1] - unit_x[1] * unit_y[0]
    uv_sign = 1 if det2 > 0 else -1
    uv_radius = radius * len_x
    curve = CircleCurve(
        _to_f2(uv_c),
        _to_f2(unit_x),
        _to_f2(unit_y),
        float(uv_radius),
        center_exact=uv_c,
        first_axis_exact=unit_x,
        second_axis_exact=unit_y,
        radius_exact=uv_radius,
    )
    return curve, uv_sign


def _point_to_segment_dist2_exact(pt: _Vec2F, a: _Vec2F, b: _Vec2F, /) -> Fraction | None:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    seg_len2 = dx * dx + dy * dy
    if seg_len2 == 0:
        return None
    px = pt[0] - a[0]
    py = pt[1] - a[1]
    proj = px * dx + py * dy
    if proj <= 0:
        return px * px + py * py
    if proj >= seg_len2:
        qx = pt[0] - b[0]
        qy = pt[1] - b[1]
        return qx * qx + qy * qy
    cross = px * dy - py * dx
    return (cross * cross) / seg_len2


def _circle_outside_polygon_strict(
    center: _Vec2F, radius: Fraction, poly: tuple[Point2F, ...], /
) -> bool:
    """Return True iff the closed disk (center, radius) is strictly disjoint from ``poly``."""
    if inside_loop(center, poly):
        return False
    r2 = radius * radius
    for vertex in poly:
        dx = vertex[0] - center[0]
        dy = vertex[1] - center[1]
        if dx * dx + dy * dy <= r2:
            return False
    for a, b in zip(poly, (*poly[1:], poly[0]), strict=True):
        dist2 = _point_to_segment_dist2_exact(center, a, b)
        if dist2 is None or dist2 <= r2:
            return False
    return True


def _extract_linear_loop_2d(
    model: BRepModel,
    loop: tuple[int, ...],
    p_orig: _Vec3F,
    p_u: _Vec3F,
    p_v: _Vec3F,
    /,
) -> tuple[Point2F, ...] | None:
    geometry = model.geometry
    if len(loop) < 3:
        return None
    pts: list[Point2F] = []
    for coedge in loop:
        edge = geometry.coedge_edges[coedge]
        c_idx = geometry.edge_curves[edge]
        if c_idx < 0 or not isinstance(
            geometry.curves[c_idx], (LineCurve, ExactLineCurve)
        ):
            return None
        v_idx = geometry.edge_vertices[edge][
            0 if geometry.coedge_senses[coedge] == 1 else 1
        ]
        pts.append(_plane_uv_exact(p_orig, p_u, p_v, _exact_vertex(geometry, v_idx)))
    return tuple(pts)


def _arc_distance_to_point_f64(
    point: tuple[float, float],
    center: tuple[float, float],
    radius: float,
    start: tuple[float, float],
    end: tuple[float, float],
    ccw: bool,
    /,
) -> float:
    px, py = point
    cx, cy = center
    d_start = math.hypot(px - start[0], py - start[1])
    d_end = math.hypot(px - end[0], py - end[1])
    best = min(d_start, d_end)
    vx, vy = px - cx, py - cy
    dist_c = math.hypot(vx, vy)
    if dist_c <= 1.0e-15:
        return min(best, radius)
    a_start = math.atan2(start[1] - cy, start[0] - cx)
    a_end = math.atan2(end[1] - cy, end[0] - cx)
    a_pt = math.atan2(vy, vx)
    if ccw:
        sweep = (a_end - a_start) % _TWO_PI
        rel = (a_pt - a_start) % _TWO_PI
    else:
        sweep = (a_start - a_end) % _TWO_PI
        rel = (a_start - a_pt) % _TWO_PI
    if rel <= sweep + 1.0e-12:
        best = min(best, abs(dist_c - radius))
    return best


def _extract_mixed_line_arc_loop_2d(
    model: BRepModel,
    loop: tuple[int, ...],
    p_orig: _Vec3F,
    p_u: _Vec3F,
    p_v: _Vec3F,
    scale: Fraction,
    /,
) -> (
    tuple[
        list[tuple[_Vec2F, _Vec2F]],
        list[tuple[_Vec2F, Fraction, _Vec2F, _Vec2F, bool]],
        tuple[tuple[float, float], ...],
    ]
    | None
):
    """Parse a planar loop of LineCurve/ExactLineCurve and CircleCurve arcs."""
    geometry = model.geometry
    lines: list[tuple[_Vec2F, _Vec2F]] = []
    arcs: list[tuple[_Vec2F, Fraction, _Vec2F, _Vec2F, bool]] = []
    sampled_poly: list[tuple[float, float]] = []
    plane_n = _cross3(p_u, p_v)
    for coedge in loop:
        edge = geometry.coedge_edges[coedge]
        sense = geometry.coedge_senses[coedge]
        c_idx = geometry.edge_curves[edge]
        if c_idx < 0:
            return None
        curve = geometry.curves[c_idx]
        v0, v1 = geometry.edge_vertices[edge]
        if sense < 0:
            v0, v1 = v1, v0
        p0 = _plane_uv_exact(p_orig, p_u, p_v, _exact_vertex(geometry, v0))
        p1 = _plane_uv_exact(p_orig, p_u, p_v, _exact_vertex(geometry, v1))
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            lines.append((p0, p1))
            sampled_poly.append(_to_f2(p0))
        elif isinstance(curve, CircleCurve):
            c3 = _fraction_vec3(curve.center_exact)
            r = curve.radius_exact
            cx = _fraction_vec3(curve.first_axis_exact)
            cy = _fraction_vec3(curve.second_axis_exact)
            if c3 is None or not isinstance(r, Fraction) or cx is None or cy is None:
                return None
            c2 = _plane_uv_exact(p_orig, p_u, p_v, c3)
            r2 = r * scale
            ccw = (_dot3(_cross3(cx, cy), plane_n) > 0) == (sense > 0)
            arcs.append((c2, r2, p0, p1, ccw))
            # Sample arc finely for point-in-region parity check.
            cf = _to_f2(c2)
            rf = float(r2)
            p0f, p1f = _to_f2(p0), _to_f2(p1)
            a0 = math.atan2(p0f[1] - cf[1], p0f[0] - cf[0])
            a1 = math.atan2(p1f[1] - cf[1], p1f[0] - cf[0])
            sweep = (a1 - a0) % _TWO_PI if ccw else -((a0 - a1) % _TWO_PI)
            if abs(sweep) <= 1.0e-12:
                sweep = _TWO_PI if ccw else -_TWO_PI
            n_arc = 32
            for k in range(n_arc):
                ang = a0 + sweep * (k / n_arc)
                sampled_poly.append(
                    (cf[0] + rf * math.cos(ang), cf[1] + rf * math.sin(ang))
                )
        else:
            return None
    return lines, arcs, tuple(sampled_poly)


def _circle_clear_of_mixed_loop(
    c2: _Vec2F,
    r_uv: Fraction,
    lines: list[tuple[_Vec2F, _Vec2F]],
    arcs: list[tuple[_Vec2F, Fraction, _Vec2F, _Vec2F, bool]],
    sampled_poly: tuple[tuple[float, float], ...],
    *,
    must_be_inside: bool,
) -> bool:
    r2 = r_uv * r_uv
    r_f = float(r_uv)
    c2_f = _to_f2(c2)
    margin = 1.0e-12 * max(1.0, r_f)
    for a, b in lines:
        dist2 = _point_to_segment_dist2_exact(c2, a, b)
        if dist2 is None or dist2 <= r2:
            return False
    for ac, ar, a0, a1, ccw in arcs:
        if (
            _arc_distance_to_point_f64(
                c2_f, _to_f2(ac), float(ar), _to_f2(a0), _to_f2(a1), ccw
            )
            <= r_f + margin
        ):
            return False
    is_in = point_in_polygon_f64(c2_f, np.asarray(sampled_poly, dtype=np.float64))
    if must_be_inside:
        return is_in
    if is_in:
        return False
    # Also ensure the inner loop is not swallowed entirely inside the edited circle.
    for pt_f in sampled_poly:
        if math.hypot(pt_f[0] - c2_f[0], pt_f[1] - c2_f[1]) <= r_f + margin:
            return False
    return True


def _is_full_circle_loop(
    model: BRepModel,
    loop: tuple[int, ...],
    p_orig: _Vec3F,
    p_u: _Vec3F,
    p_v: _Vec3F,
    scale: Fraction,
    /,
) -> tuple[_Vec2F, Fraction] | None:
    if len(loop) != 1:
        return None
    geometry = model.geometry
    edge = geometry.coedge_edges[loop[0]]
    v0, v1 = geometry.edge_vertices[edge]
    if v0 != v1:
        return None
    t0, t1 = (float(v) for v in np.asarray(geometry.edge_ranges[edge], dtype=np.float64))
    if abs(abs(t1 - t0) - _TWO_PI) > 1.0e-7:
        return None
    c_idx = geometry.edge_curves[edge]
    if c_idx < 0 or not isinstance(curve := geometry.curves[c_idx], CircleCurve):
        return None
    c3 = _fraction_vec3(curve.center_exact)
    r = curve.radius_exact
    if c3 is None or not isinstance(r, Fraction):
        return None
    return _plane_uv_exact(p_orig, p_u, p_v, c3), r * scale


def _check_circle_host_clearance(
    model: BRepModel,
    host_face: int,
    host_plane: PlanePatch,
    edited_circles: dict[int, tuple[_Vec3F, Fraction]],
    /,
) -> None:
    """Verify edited circles stay strictly inside host outer boundary and disjoint from all inner loops."""
    geometry = model.geometry
    p_orig = _vec3_from_f64(np.asarray(host_plane.origin, dtype=np.float64))
    p_u = _vec3_from_f64(np.asarray(host_plane.first_axis, dtype=np.float64))
    p_v = _vec3_from_f64(np.asarray(host_plane.second_axis, dtype=np.float64))
    len_u = _exact_sqrt(_dot3(p_u, p_u))
    len_v = _exact_sqrt(_dot3(p_v, p_v))
    if len_u is None or len_v is None or len_u != len_v or len_u == 0:
        raise _DirectEditFailure(
            "unsupported",
            f"host face {host_face} plane chart lacks isotropic rational axes for exact clearance check",
        )
    scale = _ONE_F / len_u
    loops = geometry.face_loops[host_face]
    if not loops:
        raise _DirectEditFailure(
            "unresolved", f"host face {host_face} has no boundary loops"
        )

    loop0 = loops[0]
    # Revolved annular host faces (e.g. stepped cylinder shoulders) pack the outer
    # circle, edited inner circle(s), and opposite-sense radial seam coedges into
    # loop0. Strip self-seam and edited-circle coedges to isolate surviving boundaries.
    loop0_edge_counts: dict[int, int] = {}
    for ce in loop0:
        e_i = geometry.coedge_edges[ce]
        loop0_edge_counts[e_i] = loop0_edge_counts.get(e_i, 0) + 1
    self_seams = {
        e_i
        for e_i, cnt in loop0_edge_counts.items()
        if cnt == 2 and set(model.topology.edge_faces[e_i]) == {host_face}
    }
    other_circles: list[tuple[_Vec2F, Fraction]] = []
    other_polys: list[tuple[Point2F, ...]] = []
    other_mixed: list[
        tuple[
            list[tuple[_Vec2F, _Vec2F]],
            list[tuple[_Vec2F, Fraction, _Vec2F, _Vec2F, bool]],
            tuple[tuple[float, float], ...],
        ]
    ] = []
    outer_poly: tuple[Point2F, ...] | None = None
    outer_circle: tuple[_Vec2F, Fraction] | None = None
    outer_mixed: (
        tuple[
            list[tuple[_Vec2F, _Vec2F]],
            list[tuple[_Vec2F, Fraction, _Vec2F, _Vec2F, bool]],
            tuple[tuple[float, float], ...],
        ]
        | None
    ) = None
    outer_is_edited = False
    if self_seams:
        surviving_ces = tuple(
            ce
            for ce in loop0
            if geometry.coedge_edges[ce] not in self_seams
            and geometry.coedge_edges[ce] not in edited_circles
            and geometry.edge_curves[geometry.coedge_edges[ce]] >= 0
        )
        if not surviving_ces and any(
            geometry.coedge_edges[ce] in edited_circles for ce in loop0
        ):
            outer_is_edited = True
        else:
            circle_candidates: list[tuple[_Vec2F, Fraction]] = []
            all_full_circles = bool(surviving_ces)
            for ce in surviving_ces:
                parsed_c = _is_full_circle_loop(model, (ce,), p_orig, p_u, p_v, scale)
                if parsed_c is None:
                    all_full_circles = False
                    break
                circle_candidates.append(parsed_c)
            if all_full_circles:
                circle_candidates.sort(key=lambda item: item[1], reverse=True)
                outer_circle = circle_candidates[0]
                other_circles.extend(circle_candidates[1:])
            else:
                outer_poly = _extract_linear_loop_2d(
                    model, surviving_ces, p_orig, p_u, p_v
                )
                if outer_poly is None:
                    outer_mixed = _extract_mixed_line_arc_loop_2d(
                        model, surviving_ces, p_orig, p_u, p_v, scale
                    )
    elif loop0 and all(geometry.coedge_edges[ce] in edited_circles for ce in loop0):
        outer_is_edited = True
    else:
        outer_poly = _extract_linear_loop_2d(model, loop0, p_orig, p_u, p_v)
        outer_circle = (
            None
            if outer_poly is not None
            else _is_full_circle_loop(model, loop0, p_orig, p_u, p_v, scale)
        )
        outer_mixed = (
            None
            if (outer_poly is not None or outer_circle is not None)
            else _extract_mixed_line_arc_loop_2d(model, loop0, p_orig, p_u, p_v, scale)
        )
    if (
        not outer_is_edited
        and outer_poly is None
        and outer_circle is None
        and outer_mixed is None
    ):
        raise _DirectEditFailure(
            "unsupported",
            f"host face {host_face} outer boundary curve family cannot be certified for circle clearance",
        )
    if outer_is_edited and len(loops) > 1:
        raise _DirectEditFailure(
            "unsupported",
            f"host face {host_face} outer circular cap with inner loops cannot be shifted independently",
        )
    for loop in loops[1:]:
        loop_edges = {geometry.coedge_edges[c] for c in loop}
        if loop_edges <= set(edited_circles):
            continue
        if loop_edges & set(edited_circles):
            raise _DirectEditFailure(
                "unsupported",
                f"partial inner loop edit on host face {host_face} is unsupported",
            )
        full_c = _is_full_circle_loop(model, loop, p_orig, p_u, p_v, scale)
        if full_c is not None:
            other_circles.append(full_c)
            continue
        lin_p = _extract_linear_loop_2d(model, loop, p_orig, p_u, p_v)
        if lin_p is not None:
            other_polys.append(lin_p)
            continue
        mix_l = _extract_mixed_line_arc_loop_2d(model, loop, p_orig, p_u, p_v, scale)
        if mix_l is not None:
            other_mixed.append(mix_l)
            continue
        raise _DirectEditFailure(
            "unsupported",
            f"host face {host_face} contains an inner loop curve family that cannot be certified for clearance",
        )

    edited_uv: list[tuple[_Vec2F, Fraction]] = []
    for c3, r in edited_circles.values():
        c2 = _plane_uv_exact(p_orig, p_u, p_v, c3)
        r_uv = r * scale
        if outer_poly is not None:
            if not _circle_inside_polygon_strict(c2, r_uv, outer_poly):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature crosses boundary of host face {host_face}",
                )
        elif outer_circle is not None:
            if not _circle_inside_circle_strict(
                c2, r_uv, outer_circle[0], outer_circle[1]
            ):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature crosses outer rim of host face {host_face}",
                )
        elif outer_mixed is not None:
            if not _circle_clear_of_mixed_loop(
                c2,
                r_uv,
                outer_mixed[0],
                outer_mixed[1],
                outer_mixed[2],
                must_be_inside=True,
            ):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature crosses curved outer boundary of host face {host_face}",
                )
        for other_c, other_r in other_circles:
            if not _circles_disjoint_strict(c2, r_uv, other_c, other_r):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature collides with another circular loop on face {host_face}",
                )
        for inner_poly in other_polys:
            if not _circle_outside_polygon_strict(c2, r_uv, inner_poly):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature collides with polygonal inner loop on face {host_face}",
                )
        for lines_m, arcs_m, poly_m in other_mixed:
            if not _circle_clear_of_mixed_loop(
                c2, r_uv, lines_m, arcs_m, poly_m, must_be_inside=False
            ):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular feature collides with mixed inner loop on face {host_face}",
                )
        edited_uv.append((c2, r_uv))
    for i, (c_a, r_a) in enumerate(edited_uv):
        for c_b, r_b in edited_uv[i + 1 :]:
            if not _circles_disjoint_strict(c_a, r_a, c_b, r_b):
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited circular features collide on face {host_face}",
                )


def _emit_cylinder_face(
    builder: Builder,
    model: BRepModel,
    face: int,
    cyl_patch: CylinderPatch,
    orig: _Vec3F,
    u_ax: _Vec3F,
    z_lo: Fraction,
    z_hi: Fraction,
    bot_edge_target: int,
    z_bot: Fraction,
    top_edge_target: int,
    z_top: Fraction,
    seam_edge_target: int,
    z_seam_start: Fraction,
    z_seam_end: Fraction,
    face_ori: int,
    /,
) -> None:
    seam_sense_up = 1 if z_seam_end > z_seam_start else -1
    seam_line = LineCurve(
        (0.0, float(z_seam_start)),
        (0.0, float(z_seam_end - z_seam_start)),
        origin_exact=(_ZERO_F, z_seam_start),
        direction_exact=(_ZERO_F, z_seam_end - z_seam_start),
    )
    bot_pcurve = LineCurve(
        (0.0, float(z_bot)),
        (1.0, 0.0),
        origin_exact=(_ZERO_F, z_bot),
        direction_exact=(_ONE_F, _ZERO_F),
    )
    top_pcurve = LineCurve(
        (0.0, float(z_top)),
        (1.0, 0.0),
        origin_exact=(_ZERO_F, z_top),
        direction_exact=(_ONE_F, _ZERO_F),
    )
    bot_roots: tuple[RootEndpoint | None, RootEndpoint | None] = (
        NativePeriodEndpoint(bot_pcurve, cyl_patch, 0, rational=_ZERO_F, turns=_ZERO_F),
        NativePeriodEndpoint(bot_pcurve, cyl_patch, 0, rational=_ZERO_F, turns=_ONE_F),
    )
    top_roots: tuple[RootEndpoint | None, RootEndpoint | None] = (
        NativePeriodEndpoint(top_pcurve, cyl_patch, 0, rational=_ZERO_F, turns=_ZERO_F),
        NativePeriodEndpoint(top_pcurve, cyl_patch, 0, rational=_ZERO_F, turns=_ONE_F),
    )
    # Canonical CCW chart loop on [0, 2*pi] x [z_bot, z_top]:
    # bottom (+u) -> right seam (+v at u=2*pi) -> top (-u) -> left seam (-v at u=0)
    c_bot = builder.coedge(bot_edge_target, 1, bot_pcurve, endpoint_roots=bot_roots)
    c_right = builder.coedge(
        seam_edge_target,
        seam_sense_up,
        PeriodicPCurve(seam_line, cyl_patch, (1, 0)),
    )
    c_top = builder.coedge(top_edge_target, -1, top_pcurve, endpoint_roots=top_roots)
    c_left = builder.coedge(seam_edge_target, -seam_sense_up, seam_line)
    bounds = np.asarray(
        [[0.0, fraction_down(z_lo)], [_TWO_PI, fraction_up(z_hi)]],
        dtype=np.float64,
    )
    del orig, u_ax
    builder.face(
        cyl_patch,
        bounds,
        face_ori,
        model.physical_tags[face],
        [[c_bot, c_right, c_top, c_left]],
    )


def _is_full_circle_edge(geometry: BRepGeometry, edge: int, /) -> bool:
    v0, v1 = geometry.edge_vertices[edge]
    if v0 != v1:
        return False
    t0, t1 = (float(v) for v in np.asarray(geometry.edge_ranges[edge], dtype=np.float64))
    if abs(abs(t1 - t0) - _TWO_PI) > 1.0e-7:
        return False
    c_idx = geometry.edge_curves[edge]
    return c_idx >= 0 and isinstance(geometry.curves[c_idx], CircleCurve)


def _check_cylinder_axial_clearance(
    model: BRepModel,
    moved_all: set[int],
    cyl_adjacent_hosts: set[int],
    new_cyl_params: dict[
        int, tuple[_Vec3F, _Vec3F, _Vec3F, _Vec3F, Fraction, Fraction, Fraction]
    ],
    /,
) -> None:
    """Verify moved cylinders (including blind holes/bosses) do not pierce unrelated faces."""
    geometry = model.geometry
    pts_f64 = np.asarray(geometry.vertex_points, dtype=np.float64)
    for cyl_face, (orig, _, _, u_ax, radius, z_lo, z_hi) in new_cyl_params.items():
        orig_np = _to_np3(orig)
        u_np = _to_np3(u_ax)
        r_f = float(radius)
        z0_f, z1_f = float(z_lo), float(z_hi)
        # 3D bounding box of the edited cylinder.
        end0 = orig_np + z0_f * u_np
        end1 = orig_np + z1_f * u_np
        rad_ext = r_f * np.sqrt(np.maximum(0.0, 1.0 - u_np * u_np))
        cyl_lo = np.minimum(end0, end1) - rad_ext
        cyl_hi = np.maximum(end0, end1) + rad_ext

        for other in range(len(model.patches)):
            if other in moved_all or other in cyl_adjacent_hosts:
                continue
            other_verts = sorted(
                {
                    v
                    for loop in geometry.face_loops[other]
                    for c in loop
                    for v in geometry.edge_vertices[geometry.coedge_edges[c]]
                }
            )
            if not other_verts:
                continue
            other_pts = pts_f64[other_verts]
            o_lo = np.min(other_pts, axis=0)
            o_hi = np.max(other_pts, axis=0)
            if np.any(cyl_hi < o_lo - 1.0e-12) or np.any(o_hi < cyl_lo - 1.0e-12):
                continue
            other_plane = _face_planar_carrier(model, other)
            if other_plane is None:
                raise _DirectEditFailure(
                    "topology_flip",
                    f"edited cylinder face {cyl_face} collides with non-planar face {other}",
                )
            p_n_ex = _cross3(
                _vec3_from_f64(np.asarray(other_plane.first_axis, dtype=np.float64)),
                _vec3_from_f64(np.asarray(other_plane.second_axis, dtype=np.float64)),
            )
            p_o_ex = _vec3_from_f64(np.asarray(other_plane.origin, dtype=np.float64))
            if not any(_cross3(p_n_ex, u_ax)):
                # Plane perpendicular to cylinder axis (for example, bottom face under a blind hole).
                z_other = _dot3(p_n_ex, _sub3(p_o_ex, orig)) / _dot3(p_n_ex, u_ax)
                if z_lo <= z_other <= z_hi:
                    # Check whether the cylinder disk overlaps other_plane's face region.
                    p_u = _vec3_from_f64(
                        np.asarray(other_plane.first_axis, dtype=np.float64)
                    )
                    p_v = _vec3_from_f64(
                        np.asarray(other_plane.second_axis, dtype=np.float64)
                    )
                    len_u = _exact_sqrt(_dot3(p_u, p_u))
                    len_v = _exact_sqrt(_dot3(p_v, p_v))
                    if len_u is None or len_v is None or len_u != len_v or len_u == 0:
                        raise _DirectEditFailure(
                            "topology_flip",
                            f"edited cylinder face {cyl_face} breaks through face {other}",
                        )
                    scale_o = _ONE_F / len_u
                    c_on_other = _add3(orig, _scale3(z_other, u_ax))
                    c2_o = _plane_uv_exact(p_o_ex, p_u, p_v, c_on_other)
                    r_o = radius * scale_o
                    poly_o = _extract_linear_loop_2d(
                        model, geometry.face_loops[other][0], p_o_ex, p_u, p_v
                    )
                    if poly_o is None or not _circle_outside_polygon_strict(
                        c2_o, r_o, poly_o
                    ):
                        raise _DirectEditFailure(
                            "topology_flip",
                            f"edited cylinder face {cyl_face} breaks through planar face {other}",
                        )
            else:
                # Non-perpendicular plane overlapping the cylinder's 3D bounding box:
                # check exact signed-distance range of cylinder to plane.
                n_np = _to_np3(p_n_ex)
                n_unit = n_np / float(binary64_norm(n_np))
                o_np = _to_np3(p_o_ex)
                d0 = float(np.dot(end0 - o_np, n_unit))
                d1 = float(np.dot(end1 - o_np, n_unit))
                sin_theta = math.sqrt(max(0.0, 1.0 - float(np.dot(n_unit, u_np)) ** 2))
                cyl_d_min = min(d0, d1) - r_f * sin_theta
                cyl_d_max = max(d0, d1) + r_f * sin_theta
                if cyl_d_min <= 1.0e-12 and cyl_d_max >= -1.0e-12:
                    raise _DirectEditFailure(
                        "topology_flip",
                        f"edited cylinder face {cyl_face} collides with planar face {other}",
                    )


type _CylinderParam = tuple[_Vec3F, _Vec3F, _Vec3F, _Vec3F, Fraction, Fraction, Fraction]
type _CircleEdgeSpec = tuple[int, _Vec3F, _Vec3F, _Vec3F, Fraction, Fraction]


def _compute_edited_cylinder_specs(
    model: BRepModel,
    cyl_infos: dict[int, _AxisInfo],
    internal_planes: set[int],
    *,
    shift_vec: _Vec3F | None,
    offset_distance: Fraction | None,
) -> tuple[dict[int, _CylinderParam], set[int]]:
    geometry = model.geometry
    new_cyl_params: dict[int, _CylinderParam] = {}
    cyl_adjacent_hosts: set[int] = set()
    for face, info in cyl_infos.items():
        if info.kind != "cylinder":
            raise _DirectEditFailure(
                "unsupported", "curved cluster edit currently requires cylindrical walls"
            )
        axis_len = _exact_sqrt(_dot3(info.axis, info.axis))
        if axis_len is None or axis_len == 0:
            raise _DirectEditFailure(
                "unsupported", f"cylinder face {face} requires rational axis length"
            )
        unit_axis = _scale3(_ONE_F / axis_len, info.axis)
        if offset_distance is not None:
            new_radius = info.radius + info.radial_sign * offset_distance
            if new_radius <= 0:
                raise _DirectEditFailure(
                    "topology_flip",
                    f"offset distance {float(offset_distance)} collapses cylinder face {face} radius to {float(new_radius)} <= 0",
                )
            new_origin = info.origin
        elif shift_vec is not None:
            new_radius = info.radius
            axial_comp = _dot3(shift_vec, unit_axis)
            lateral = _sub3(shift_vec, _scale3(axial_comp, unit_axis))
            if lateral == (_ZERO_F, _ZERO_F, _ZERO_F) and not internal_planes:
                raise _DirectEditFailure(
                    "unsupported",
                    "purely axial translation of a through-cylinder without movable axial caps has no geometric effect",
                )
            new_origin = _add3(info.origin, lateral)
        else:
            raise _DirectEditFailure("unsupported", "no cylinder edit specified")
        height_pairs: list[tuple[Fraction, Fraction]] = []
        for edge in model.topology.face_edges[face]:
            owners = set(model.topology.edge_faces[edge])
            if owners == {face}:
                continue
            if not _is_full_circle_edge(geometry, edge):
                raise _DirectEditFailure(
                    "unsupported",
                    f"cylinder cluster edit requires full circular cap boundaries; edge {edge} on face {face} is partial or split",
                )
            for other in owners - {face}:
                cyl_adjacent_hosts.add(other)
                plane = _face_planar_carrier(model, other)
                if plane is None:
                    raise _DirectEditFailure(
                        "unsupported",
                        f"cylinder face {face} meets non-planar neighbor face {other}",
                    )
                p_n = _cross3(
                    _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64)),
                    _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64)),
                )
                if any(_cross3(p_n, unit_axis)):
                    raise _DirectEditFailure(
                        "unsupported",
                        f"cylinder face {face} neighbor face {other} is not normal to cylinder axis",
                    )
                p_o = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
                old_h = _dot3(p_n, _sub3(p_o, info.origin)) / _dot3(p_n, unit_axis)
                new_h = _dot3(p_n, _sub3(p_o, new_origin)) / _dot3(p_n, unit_axis)
                if shift_vec is not None and other in internal_planes:
                    new_h = new_h + _dot3(shift_vec, unit_axis)
                height_pairs.append((old_h, new_h))
        if len(height_pairs) != 2:
            raise _DirectEditFailure(
                "unsupported",
                f"cylinder face {face} requires exactly two full circular axial cap planes; found {len(height_pairs)}",
            )
        (old_h0, new_h0), (old_h1, new_h1) = height_pairs[0], height_pairs[1]
        if old_h0 == old_h1:
            raise _DirectEditFailure(
                "unsupported",
                f"cylinder face {face} lacks two distinct source axial cap planes",
            )
        if new_h0 == new_h1 or (old_h0 < old_h1) != (new_h0 < new_h1):
            raise _DirectEditFailure(
                "topology_flip",
                f"axial shift collapses or inverts cylinder face {face}",
            )
        new_cyl_params[face] = (
            new_origin,
            info.first_axis,
            info.second_axis,
            unit_axis,
            new_radius,
            min(new_h0, new_h1),
            max(new_h0, new_h1),
        )
    return new_cyl_params, cyl_adjacent_hosts


def _collect_cylinder_boundary_circles(
    model: BRepModel,
    new_cyl_params: dict[int, _CylinderParam],
    internal_planes: set[int],
    moved_all: set[int],
    shift_vec: _Vec3F | None,
) -> tuple[
    dict[int, _CircleEdgeSpec],
    dict[int, int],
    dict[int, dict[int, tuple[_Vec3F, Fraction]]],
    set[int],
]:
    geometry = model.geometry
    circle_edge_spec: dict[int, _CircleEdgeSpec] = {}
    seam_edges: dict[int, int] = {}
    host_edited_circles: dict[int, dict[int, tuple[_Vec3F, Fraction]]] = {}
    revolved_host_faces: set[int] = set()
    for face, (orig, x_ax, y_ax, u_ax, new_r, _, _) in new_cyl_params.items():
        if len(geometry.face_loops[face]) != 1:
            raise _DirectEditFailure(
                "unsupported", f"cylinder face {face} requires a single boundary loop"
            )
        face_seam_count = 0
        face_circle_count = 0
        for edge in model.topology.face_edges[face]:
            owners = set(model.topology.edge_faces[edge])
            if owners == {face}:
                seam_edges[edge] = face
                face_seam_count += 1
                continue
            if not _is_full_circle_edge(geometry, edge):
                raise _DirectEditFailure(
                    "unsupported",
                    f"cylinder face {face} edge {edge} is not a full closed circular boundary",
                )
            others = owners - {face}
            if len(others) != 1:
                raise _DirectEditFailure(
                    "unsupported", f"non-manifold edge {edge} on cylinder face {face}"
                )
            other = next(iter(others))
            plane = _face_planar_carrier(model, other)
            if plane is None:
                raise _DirectEditFailure(
                    "unsupported", f"cylinder edge {edge} neighbor {other} is non-planar"
                )
            if isinstance(model.patches[other], RevolutionSurface):
                revolved_host_faces.add(other)
            p_n = _cross3(
                _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64)),
                _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64)),
            )
            p_o = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
            z_val = _dot3(p_n, _sub3(p_o, orig)) / _dot3(p_n, u_ax)
            if shift_vec is not None and other in internal_planes:
                z_val = z_val + _dot3(shift_vec, u_ax)
            center = _add3(orig, _scale3(z_val, u_ax))
            circle_edge_spec[edge] = (face, center, x_ax, y_ax, new_r, z_val)
            face_circle_count += 1
            if other not in moved_all:
                host_edited_circles.setdefault(other, {})[edge] = (center, new_r)
        if face_circle_count != 2 or face_seam_count != 1:
            raise _DirectEditFailure(
                "unsupported",
                f"cylinder face {face} requires two full circle caps and one seam edge; "
                f"found {face_circle_count} circles and {face_seam_count} seams",
            )
    return circle_edge_spec, seam_edges, host_edited_circles, revolved_host_faces


def _stage_cylinder_edit_vertices_and_edges(
    model: BRepModel,
    new_cyl_params: dict[int, _CylinderParam],
    circle_edge_spec: dict[int, _CircleEdgeSpec],
    seam_edges: dict[int, int],
    internal_planes: set[int],
    shift_vec: _Vec3F | None,
) -> tuple[
    Builder,
    dict[int, int],
    dict[int, _Vec3F],
    dict[int, AbstractSurfacePatch],
    dict[int, int],
]:
    geometry = model.geometry
    builder = Builder()
    vertex_map: dict[int, int] = {}
    new_vertex_exact: dict[int, _Vec3F] = {}
    for edge, (_, center, x_ax, _, new_r, _) in circle_edge_spec.items():
        v_src = geometry.edge_vertices[edge][0]
        new_vertex_exact[v_src] = _add3(center, _scale3(new_r, x_ax))
    for v_src in range(geometry.topology.num_vertices):
        pt = new_vertex_exact.get(v_src, _exact_vertex(geometry, v_src))
        vertex_map[v_src] = builder.vertex(_to_np3(pt), exact_point=pt)

    new_patches: dict[int, AbstractSurfacePatch] = {}
    for face, (orig, x_ax, y_ax, u_ax, new_r, _, _) in new_cyl_params.items():
        new_patches[face] = CylinderPatch(
            _to_np3(orig),
            _to_np3(x_ax),
            _to_np3(y_ax),
            _to_np3(u_ax),
            float(new_r),
            origin_exact=orig,
            first_axis_exact=x_ax,
            second_axis_exact=y_ax,
            axis_exact=u_ax,
            radius_exact=new_r,
        )
    for face in range(len(model.patches)):
        if face in new_patches:
            continue
        patch = model.patches[face]
        if face in internal_planes and shift_vec is not None:
            carrier = _face_planar_carrier(model, face)
            if carrier is None:
                raise _DirectEditFailure("unsupported", "lost internal cap plane")
            t_shift = _RigidTransform(
                rotation=_identity_mat3(),
                rotation_f64=np.eye(3, dtype=np.float64),
                rotation_origin=(_ZERO_F, _ZERO_F, _ZERO_F),
                translation=shift_vec,
                is_identity_rotation=True,
                is_identity=False,
            )
            new_patches[face] = _transform_patch(carrier, t_shift)
        else:
            new_patches[face] = patch

    edge_map: dict[int, int] = {}
    for edge in range(len(geometry.edge_curves)):
        start, end = geometry.edge_vertices[edge]
        if edge in circle_edge_spec:
            _, center, x_ax, y_ax, new_r, _ = circle_edge_spec[edge]
            circle = CircleCurve(
                _to_np3(center),
                _to_np3(x_ax),
                _to_np3(y_ax),
                float(new_r),
                center_exact=center,
                first_axis_exact=x_ax,
                second_axis_exact=y_ax,
                radius_exact=new_r,
            )
            roots: tuple[RootEndpoint | None, RootEndpoint | None] = (
                NativePeriodEndpoint(circle, rational=_ZERO_F, turns=_ZERO_F),
                NativePeriodEndpoint(circle, rational=_ZERO_F, turns=_ONE_F),
            )
            edge_map[edge] = builder.edge(
                circle,
                0.0,
                _TWO_PI,
                vertex_map[start],
                vertex_map[end],
                endpoint_roots=roots,
            )
            continue
        if edge in seam_edges:
            p0 = new_vertex_exact.get(start, _exact_vertex(geometry, start))
            p1 = new_vertex_exact.get(end, _exact_vertex(geometry, end))
            if p0 == p1:
                raise _DirectEditFailure(
                    "topology_flip", f"seam edge {edge} collapsed to zero length"
                )
            edge_map[edge] = builder.edge(
                ExactLineCurve(p0, p1),
                0.0,
                1.0,
                vertex_map[start],
                vertex_map[end],
            )
            continue
        curve_idx = geometry.edge_curves[edge]
        first, last = (float(v) for v in np.asarray(geometry.edge_ranges[edge]))
        if curve_idx < 0:
            edge_map[edge] = builder.degenerate(
                vertex_map[start],
                first,
                last,
                endpoint_roots=geometry.edge_endpoint_roots[edge],
            )
            continue
        edge_map[edge] = builder.edge(
            geometry.curves[curve_idx],
            first,
            last,
            vertex_map[start],
            vertex_map[end],
            endpoint_roots=geometry.edge_endpoint_roots[edge],
        )
    return builder, vertex_map, new_vertex_exact, new_patches, edge_map


def _emit_cylinder_edit_faces(
    model: BRepModel,
    builder: Builder,
    cyl_infos: dict[int, _AxisInfo],
    new_cyl_params: dict[int, _CylinderParam],
    circle_edge_spec: dict[int, _CircleEdgeSpec],
    seam_edges: dict[int, int],
    new_vertex_exact: dict[int, _Vec3F],
    new_patches: dict[int, AbstractSurfacePatch],
    edge_map: dict[int, int],
) -> None:
    geometry = model.geometry
    for face in range(len(model.patches)):
        patch = new_patches[face]
        if face in new_cyl_params:
            orig, x_ax, y_ax, u_ax, _, z_lo, z_hi = new_cyl_params[face]
            if not isinstance(patch, CylinderPatch):
                raise _DirectEditFailure("unresolved", "expected CylinderPatch")
            src_info = cyl_infos[face]
            new_handed = 1 if _dot3(_cross3(x_ax, y_ax), u_ax) > 0 else -1
            shell_pos = geometry.shell_faces[0].index(face)
            shell_ori = geometry.shell_orientations[0][shell_pos]
            face_ori = src_info.radial_sign * new_handed * shell_ori
            face_circles = [
                (e, circle_edge_spec[e][5])
                for e in model.topology.face_edges[face]
                if e in circle_edge_spec
            ]
            face_circles.sort(key=lambda item: item[1])
            bot_edge, z_bot = face_circles[0]
            top_edge, z_top = face_circles[1]
            seam_edge = next(
                e for e in model.topology.face_edges[face] if e in seam_edges
            )
            s_start, s_end = geometry.edge_vertices[seam_edge]
            z_s0 = _dot3(_sub3(new_vertex_exact[s_start], orig), u_ax)
            z_s1 = _dot3(_sub3(new_vertex_exact[s_end], orig), u_ax)
            _emit_cylinder_face(
                builder,
                model,
                face,
                patch,
                orig,
                u_ax,
                z_lo,
                z_hi,
                edge_map[bot_edge],
                z_bot,
                edge_map[top_edge],
                z_top,
                edge_map[seam_edge],
                z_s0,
                z_s1,
                face_ori,
            )
            continue

        box = np.asarray(model.parameter_bounds[face], dtype=np.float64).copy()
        staged_loops: list[list[int]] = []
        for loop_idx, loop in enumerate(geometry.face_loops[face]):
            staged_loop: list[int] = []
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                sense = geometry.coedge_senses[coedge]
                if edge in circle_edge_spec:
                    if not isinstance(patch, PlanePatch):
                        raise _DirectEditFailure(
                            "unsupported",
                            f"circle host face {face} requires PlanePatch",
                        )
                    _, center, x_ax, y_ax, new_r, _ = circle_edge_spec[edge]
                    pcurve_c, uv_sign = _circle_plane_pcurve(
                        patch, center, x_ax, y_ax, new_r
                    )
                    # Outer loop (loop_idx == 0) must be CCW (+1) in chart UV;
                    # inner hole loop (loop_idx > 0) must be CW (-1) in chart UV.
                    sense = uv_sign if loop_idx == 0 else -uv_sign
                    c_roots = (
                        NativePeriodEndpoint(pcurve_c, rational=_ZERO_F, turns=_ZERO_F),
                        NativePeriodEndpoint(pcurve_c, rational=_ZERO_F, turns=_ONE_F),
                    )
                    c_box = pcurve_c.bounding_box(0.0, _TWO_PI)
                    box[0] = np.minimum(box[0], c_box[0])
                    box[1] = np.maximum(box[1], c_box[1])
                    staged_loop.append(
                        builder.coedge(
                            edge_map[edge], sense, pcurve_c, endpoint_roots=c_roots
                        )
                    )
                else:
                    staged_loop.append(
                        builder.coedge(
                            edge_map[edge],
                            sense,
                            geometry.pcurves[coedge],
                            endpoint_roots=geometry.coedge_endpoint_roots[coedge],
                        )
                    )
            staged_loops.append(staged_loop)
        builder.face(
            patch,
            box,
            int(np.asarray(model.orientation)[face]),
            model.physical_tags[face],
            staged_loops,
        )


def _edit_cylinder_cluster(
    model: BRepModel,
    moved_indices: set[int],
    cyl_infos: dict[int, _AxisInfo],
    internal_planes: set[int],
    *,
    shift_vec: _Vec3F | None,
    offset_distance: Fraction | None,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
    operation: str,
) -> BRepDirectEditResult:
    """Translate laterally or radially offset a cylindrical hole/boss cluster."""
    geometry = model.geometry
    new_cyl_params, cyl_adjacent_hosts = _compute_edited_cylinder_specs(
        model,
        cyl_infos,
        internal_planes,
        shift_vec=shift_vec,
        offset_distance=offset_distance,
    )
    moved_all = set(cyl_infos) | internal_planes
    circle_edge_spec, seam_edges, host_edited_circles, revolved_host_faces = (
        _collect_cylinder_boundary_circles(
            model, new_cyl_params, internal_planes, moved_all, shift_vec
        )
    )
    for host_face, edited_map in host_edited_circles.items():
        host_plane = _face_planar_carrier(model, host_face)
        if host_plane is None:
            raise _DirectEditFailure(
                "unsupported", f"host face {host_face} has no planar carrier"
            )
        _check_circle_host_clearance(model, host_face, host_plane, edited_map)

    if revolved_host_faces:
        return _rebuild_revolved_cylinder_edit(
            model,
            moved_indices,
            new_cyl_params,
            tessellation=tessellation,
            source_id=source_id,
            operation=operation,
        )
    _check_cylinder_axial_clearance(model, moved_all, cyl_adjacent_hosts, new_cyl_params)
    builder, vertex_map, new_vertex_exact, new_patches, edge_map = (
        _stage_cylinder_edit_vertices_and_edges(
            model,
            new_cyl_params,
            circle_edge_spec,
            seam_edges,
            internal_planes,
            shift_vec,
        )
    )
    _emit_cylinder_edit_faces(
        model,
        builder,
        cyl_infos,
        new_cyl_params,
        circle_edge_spec,
        seam_edges,
        new_vertex_exact,
        new_patches,
        edge_map,
    )
    shells: _Shells = (
        geometry.shell_faces,
        geometry.shell_orientations,
        geometry.solid_shells,
    )
    target, max_gap = _stage_and_assemble(
        model, builder, shells, tessellation=tessellation, source_id=source_id
    )
    images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(model.patches))},
        "edge": edge_map,
        "vertex": vertex_map,
    }
    return _build_direct_result(
        model,
        target,
        moved_indices,
        images,
        operation=operation,
        reason="exact analytic cylindrical feature edit preserving lineage",
        position_bound=max_gap,
        fixed_topology=True,
    )


def _collect_revolved_cylinder_specs(
    model: BRepModel, new_cyl_params: dict[int, _CylinderParam], /
) -> tuple[dict[int, _CylinderParam], dict[int, _CircleEdgeSpec], dict[int, int]]:
    cyl_faces_all: dict[int, _CylinderParam] = dict(new_cyl_params)
    for face in range(len(model.patches)):
        if face in cyl_faces_all:
            continue
        info = _axis_info(model, face)
        if info is not None and info.kind == "cylinder":
            axis_len = _exact_sqrt(_dot3(info.axis, info.axis))
            if axis_len is None or axis_len == 0:
                raise _DirectEditFailure("unsupported", "non-rational cylinder axis")
            u_ax = _scale3(_ONE_F / axis_len, info.axis)
            heights: list[Fraction] = []
            for edge in model.topology.face_edges[face]:
                for other in model.topology.edge_faces[edge]:
                    if other == face:
                        continue
                    plane = _face_planar_carrier(model, other)
                    if plane is None:
                        raise _DirectEditFailure("unsupported", "non-planar cap")
                    p_n = _cross3(
                        _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64)),
                        _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64)),
                    )
                    p_o = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
                    heights.append(_dot3(p_n, _sub3(p_o, info.origin)) / _dot3(p_n, u_ax))
            if len(heights) < 2:
                raise _DirectEditFailure("unsupported", "cylinder lacks two caps")
            cyl_faces_all[face] = (
                info.origin,
                info.first_axis,
                info.second_axis,
                u_ax,
                info.radius,
                min(heights),
                max(heights),
            )
            continue
        if _face_planar_carrier(model, face) is None:
            raise _DirectEditFailure(
                "unsupported",
                f"revolved cylinder edit encountered unsupported face {face}",
            )

    all_circle_specs: dict[int, _CircleEdgeSpec] = {}
    all_cyl_seams: dict[int, int] = {}
    for face, (orig, x_ax, y_ax, u_ax, radius, _, _) in cyl_faces_all.items():
        for edge in model.topology.face_edges[face]:
            owners = set(model.topology.edge_faces[edge])
            if owners == {face}:
                all_cyl_seams[edge] = face
                continue
            other = next(iter(owners - {face}))
            plane = _face_planar_carrier(model, other)
            if plane is None:
                raise _DirectEditFailure("unsupported", "expected planar neighbor")
            p_n = _cross3(
                _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64)),
                _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64)),
            )
            p_o = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
            z_val = _dot3(p_n, _sub3(p_o, orig)) / _dot3(p_n, u_ax)
            center = _add3(orig, _scale3(z_val, u_ax))
            all_circle_specs[edge] = (face, center, x_ax, y_ax, radius, z_val)
    return cyl_faces_all, all_circle_specs, all_cyl_seams


def _validate_revolved_annular_caps(
    model: BRepModel,
    cyl_faces_all: dict[int, _CylinderParam],
    all_circle_specs: dict[int, _CircleEdgeSpec],
    /,
) -> None:
    geometry = model.geometry
    for face in range(len(model.patches)):
        if face in cyl_faces_all:
            continue
        cap_circles = [
            (e, all_circle_specs[e])
            for e in model.topology.face_edges[face]
            if e in all_circle_specs
        ]
        if len(cap_circles) != 2:
            continue
        (e0, (_, c0, x0, y0, r0, _)), (e1, (_, c1, _, _, r1, _)) = cap_circles
        curve0 = (
            geometry.curves[geometry.edge_curves[e0]]
            if geometry.edge_curves[e0] >= 0
            else None
        )
        curve1 = (
            geometry.curves[geometry.edge_curves[e1]]
            if geometry.edge_curves[e1] >= 0
            else None
        )
        old_r0 = curve0.radius_exact if isinstance(curve0, CircleCurve) else None
        old_r1 = curve1.radius_exact if isinstance(curve1, CircleCurve) else None
        if (
            isinstance(old_r0, Fraction)
            and isinstance(old_r1, Fraction)
            and old_r0 != old_r1
            and (old_r0 < old_r1) != (r0 < r1)
        ):
            raise _DirectEditFailure(
                "topology_flip",
                f"offset inverts inner and outer radii on annular face {face}",
            )
        outer_c, outer_r, inner_c, inner_r = (
            (c0, r0, c1, r1) if r0 >= r1 else (c1, r1, c0, r0)
        )
        plane = PlanePatch(_to_np3(outer_c), _to_np3(x0), _to_np3(y0))
        p_o = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
        p_u = _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64))
        p_v = _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64))
        if not _circle_inside_circle_strict(
            _plane_uv_exact(p_o, p_u, p_v, inner_c),
            inner_r,
            _plane_uv_exact(p_o, p_u, p_v, outer_c),
            outer_r,
        ):
            raise _DirectEditFailure(
                "topology_flip",
                f"edited cylinders intersect or invert annular cap face {face}",
            )


def _stage_revolved_vertices_and_edges(
    geometry: BRepGeometry,
    all_circle_specs: dict[int, _CircleEdgeSpec],
    all_cyl_seams: dict[int, int],
    /,
) -> tuple[Builder, dict[int, int], dict[int, _Vec3F], dict[int, int]]:
    builder = Builder()
    vertex_map: dict[int, int] = {}
    new_v_exact: dict[int, _Vec3F] = {}
    for edge, (_, center, x_ax, _, radius, _) in sorted(all_circle_specs.items()):
        v_src = geometry.edge_vertices[edge][0]
        pt = _add3(center, _scale3(radius, x_ax))
        if v_src not in vertex_map:
            vertex_map[v_src] = builder.vertex(_to_np3(pt), exact_point=pt)
            new_v_exact[v_src] = pt

    edge_map: dict[int, int] = {}
    for edge, (_, center, x_ax, y_ax, radius, _) in sorted(all_circle_specs.items()):
        v_src = geometry.edge_vertices[edge][0]
        circle = CircleCurve(
            _to_np3(center),
            _to_np3(x_ax),
            _to_np3(y_ax),
            float(radius),
            center_exact=center,
            first_axis_exact=x_ax,
            second_axis_exact=y_ax,
            radius_exact=radius,
        )
        roots: tuple[RootEndpoint | None, RootEndpoint | None] = (
            NativePeriodEndpoint(circle, rational=_ZERO_F, turns=_ZERO_F),
            NativePeriodEndpoint(circle, rational=_ZERO_F, turns=_ONE_F),
        )
        edge_map[edge] = builder.edge(
            circle,
            0.0,
            _TWO_PI,
            vertex_map[v_src],
            vertex_map[v_src],
            endpoint_roots=roots,
        )
    for edge in sorted(all_cyl_seams):
        start, end = geometry.edge_vertices[edge]
        p0 = new_v_exact[start]
        p1 = new_v_exact[end]
        if p0 == p1:
            raise _DirectEditFailure("topology_flip", "cylinder height collapsed")
        edge_map[edge] = builder.edge(
            ExactLineCurve(p0, p1), 0.0, 1.0, vertex_map[start], vertex_map[end]
        )
    return builder, vertex_map, new_v_exact, edge_map


def _emit_revolved_cylinder_and_cap_faces(
    model: BRepModel,
    builder: Builder,
    cyl_faces_all: dict[int, _CylinderParam],
    all_circle_specs: dict[int, _CircleEdgeSpec],
    all_cyl_seams: dict[int, int],
    new_v_exact: dict[int, _Vec3F],
    edge_map: dict[int, int],
) -> None:
    geometry = model.geometry
    for face in range(len(model.patches)):
        if face in cyl_faces_all:
            orig, x_ax, y_ax, u_ax, radius, z_lo, z_hi = cyl_faces_all[face]
            cyl_patch = CylinderPatch(
                _to_np3(orig),
                _to_np3(x_ax),
                _to_np3(y_ax),
                _to_np3(u_ax),
                float(radius),
                origin_exact=orig,
                first_axis_exact=x_ax,
                second_axis_exact=y_ax,
                axis_exact=u_ax,
                radius_exact=radius,
            )
            src_info = _axis_info(model, face)
            if src_info is None:
                raise _DirectEditFailure("unresolved", "lost source cylinder info")
            new_handed = 1 if _dot3(_cross3(x_ax, y_ax), u_ax) > 0 else -1
            shell_pos = geometry.shell_faces[0].index(face)
            shell_ori = geometry.shell_orientations[0][shell_pos]
            face_ori = src_info.radial_sign * new_handed * shell_ori
            face_circles = [
                (e, all_circle_specs[e][5])
                for e in model.topology.face_edges[face]
                if e in all_circle_specs
            ]
            face_seams = [
                e for e in model.topology.face_edges[face] if e in all_cyl_seams
            ]
            if len(face_circles) != 2 or len(face_seams) != 1:
                raise _DirectEditFailure(
                    "unsupported",
                    f"revolved cylinder edit requires full closed cylinders with two caps and one seam; face {face} has {len(face_circles)} caps and {len(face_seams)} seams",
                )
            face_circles.sort(key=lambda item: item[1])
            bot_edge, z_bot = face_circles[0]
            top_edge, z_top = face_circles[1]
            seam_edge = face_seams[0]
            s_start, s_end = geometry.edge_vertices[seam_edge]
            z_s0 = _dot3(_sub3(new_v_exact[s_start], orig), u_ax)
            z_s1 = _dot3(_sub3(new_v_exact[s_end], orig), u_ax)
            _emit_cylinder_face(
                builder,
                model,
                face,
                cyl_patch,
                orig,
                u_ax,
                z_lo,
                z_hi,
                edge_map[bot_edge],
                z_bot,
                edge_map[top_edge],
                z_top,
                edge_map[seam_edge],
                z_s0,
                z_s1,
                face_ori,
            )
            continue

        cap_edges = [
            (e, all_circle_specs[e])
            for e in model.topology.face_edges[face]
            if e in all_circle_specs
        ]
        if not cap_edges:
            raise _DirectEditFailure(
                "unsupported", f"revolved cap face {face} has no full circular boundaries"
            )
        cap_edges.sort(key=lambda item: item[1][4], reverse=True)
        _, (_, c_outer, x_ax, y_ax, _, _) = cap_edges[0]
        plane_patch = PlanePatch(_to_np3(c_outer), _to_np3(x_ax), _to_np3(y_ax))
        outward_z = _revolved_cap_outward_normal_sign(model, face, x_ax, y_ax)
        shell_pos = geometry.shell_faces[0].index(face)
        shell_ori = geometry.shell_orientations[0][shell_pos]
        face_ori = outward_z * shell_ori
        cap_loops: list[list[int]] = []
        box_lo = np.asarray([np.inf, np.inf], dtype=np.float64)
        box_hi = np.asarray([-np.inf, -np.inf], dtype=np.float64)
        for loop_idx, (edge, (_, center, cx, cy, rad, _)) in enumerate(cap_edges):
            pcurve_c, uv_sign = _circle_plane_pcurve(plane_patch, center, cx, cy, rad)
            c_box = pcurve_c.bounding_box(0.0, _TWO_PI)
            box_lo = np.minimum(box_lo, c_box[0])
            box_hi = np.maximum(box_hi, c_box[1])
            c_roots = (
                NativePeriodEndpoint(pcurve_c, rational=_ZERO_F, turns=_ZERO_F),
                NativePeriodEndpoint(pcurve_c, rational=_ZERO_F, turns=_ONE_F),
            )
            sense = uv_sign if loop_idx == 0 else -uv_sign
            cap_loops.append(
                [builder.coedge(edge_map[edge], sense, pcurve_c, endpoint_roots=c_roots)]
            )
        builder.face(
            plane_patch,
            np.stack((box_lo, box_hi)),
            face_ori,
            model.physical_tags[face],
            cap_loops,
        )


def _rebuild_revolved_cylinder_edit(
    model: BRepModel,
    moved_indices: set[int],
    new_cyl_params: dict[int, _CylinderParam],
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
    operation: str,
) -> BRepDirectEditResult:
    """Rebuild a revolved stepped/hollow cylinder after radial offset or lateral move."""
    geometry = model.geometry
    cyl_faces_all, all_circle_specs, all_cyl_seams = _collect_revolved_cylinder_specs(
        model, new_cyl_params
    )
    _validate_revolved_annular_caps(model, cyl_faces_all, all_circle_specs)
    builder, vertex_map, new_v_exact, edge_map = _stage_revolved_vertices_and_edges(
        geometry, all_circle_specs, all_cyl_seams
    )
    _emit_revolved_cylinder_and_cap_faces(
        model,
        builder,
        cyl_faces_all,
        all_circle_specs,
        all_cyl_seams,
        new_v_exact,
        edge_map,
    )
    shells: _Shells = (
        geometry.shell_faces,
        geometry.shell_orientations,
        geometry.solid_shells,
    )
    target, max_gap = _stage_and_assemble(
        model, builder, shells, tessellation=tessellation, source_id=source_id
    )
    images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(model.patches))},
        "edge": edge_map,
        "vertex": vertex_map,
    }
    return _build_direct_result(
        model,
        target,
        moved_indices,
        images,
        operation=operation,
        reason="exact revolved cylindrical feature edit preserving lineage",
        position_bound=max_gap,
        fixed_topology=len(edge_map) == len(geometry.edge_curves),
    )


def _revolved_cap_outward_normal_sign(
    model: BRepModel, face: int, x_ax: _Vec3F, y_ax: _Vec3F, /
) -> int:
    """Return +1 if face outward normal aligns with x_ax x y_ax, else -1."""
    plane_n = _cross3(x_ax, y_ax)
    patch = model.patches[face]
    eff_ori = _effective_face_orientation(model, face)
    if isinstance(patch, PlanePatch):
        p_n = _cross3(
            _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64)),
            _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64)),
        )
        return eff_ori if _dot3(p_n, plane_n) > 0 else -eff_ori
    if isinstance(patch, RevolutionSurface):
        line = _line_vector3(patch.curve)
        if line is not None:
            axis_o = _vec3_from_f64(np.asarray(patch.axis_origin, dtype=np.float64))
            axis_d = _vec3_from_f64(np.asarray(patch.axis_direction, dtype=np.float64))
            bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
            mid_v = (
                Fraction.from_float(float(bounds[0, 1]))
                + Fraction.from_float(float(bounds[1, 1]))
            ) / 2
            pt = _add3(line[0], _scale3(mid_v, line[1]))
            delta = _sub3(pt, axis_o)
            radial = _sub3(delta, _scale3(_dot3(delta, axis_d), axis_d))
            param_n = _cross3(_cross3(axis_d, radial), line[1])
            dot_val = _dot3(param_n, plane_n)
            if dot_val != 0:
                return eff_ori if dot_val > 0 else -eff_ori
    raise _DirectEditFailure(
        "unresolved", f"could not determine outward normal of cap face {face}"
    )


# ---------------------------------------------------------------------------
# Engine 4: Extruded filleted prism direct move (e.g., preserve_tangent)


type _PrismSegmentRecord = tuple[int, int, _Vec2F, _Vec2F, _Vec2F | None, bool]


def _find_extruded_prism_caps(
    model: BRepModel, moved_indices: set[int], shift_vec: _Vec3F, /
) -> tuple[int, int, _Vec3F, PlanePatch, Fraction] | None:
    geometry = model.geometry
    caps: list[tuple[int, PlanePatch, _Vec3F]] = []
    for face, patch in enumerate(model.patches):
        plane = planar_carrier(patch)
        if plane is None:
            continue
        if len(geometry.face_loops[face]) != 1:
            return None
        normal, _ = _plane_outward_equation(
            plane, _effective_face_orientation(model, face)
        )
        caps.append((face, plane, normal))
    cap_pair: tuple[int, int, _Vec3F] | None = None
    for i, (f0, _, n0) in enumerate(caps):
        for f1, _, n1 in caps[i + 1 :]:
            if any(_cross3(n0, n1)) or _dot3(n0, n1) >= 0:
                continue
            ok = True
            for other in range(len(model.patches)):
                if other in (f0, f1):
                    continue
                other_plane = planar_carrier(model.patches[other])
                if other_plane is not None:
                    on, _ = _plane_outward_equation(
                        other_plane, _effective_face_orientation(model, other)
                    )
                    if _dot3(on, n0) != 0:
                        ok = False
                        break
                elif isinstance(cyl := model.patches[other], CylinderPatch):
                    ax = _fraction_vec3(cyl.axis_exact)
                    if ax is None or any(_cross3(ax, n0)):
                        ok = False
                        break
                else:
                    ok = False
                    break
            if ok:
                cap_pair = (f0, f1, n0)
                break
        if cap_pair is not None:
            break
    if cap_pair is None:
        return None
    cap_a, cap_b, axis_raw = cap_pair
    if (
        cap_a in moved_indices
        or cap_b in moved_indices
        or _dot3(shift_vec, axis_raw) != 0
    ):
        return None
    axis_len = _exact_sqrt(_dot3(axis_raw, axis_raw))
    if axis_len is None or axis_len == 0:
        return None
    unit_z = _scale3(_ONE_F / axis_len, axis_raw)
    plane_a = planar_carrier(model.patches[cap_a])
    plane_b = planar_carrier(model.patches[cap_b])
    if plane_a is None or plane_b is None:
        return None
    za = _dot3(_vec3_from_f64(np.asarray(plane_a.origin, dtype=np.float64)), unit_z)
    zb = _dot3(_vec3_from_f64(np.asarray(plane_b.origin, dtype=np.float64)), unit_z)
    if zb < za:
        cap_a, cap_b = cap_b, cap_a
        plane_a, plane_b = plane_b, plane_a
        za, zb = zb, za
    extrude_height = zb - za
    if extrude_height <= 0:
        return None
    return cap_a, cap_b, unit_z, plane_a, extrude_height


def _extract_prism_profile_segments(
    model: BRepModel,
    cap_a: int,
    p_orig: _Vec3F,
    x_ax: _Vec3F,
    y_ax: _Vec3F,
    unit_z: _Vec3F,
    /,
) -> list[_PrismSegmentRecord] | None:
    geometry = model.geometry
    loop_a = geometry.face_loops[cap_a][0]
    seg_records: list[_PrismSegmentRecord] = []
    for coedge in loop_a:
        edge = geometry.coedge_edges[coedge]
        sense = geometry.coedge_senses[coedge]
        owners = [f for f in model.topology.edge_faces[edge] if f != cap_a]
        if len(owners) != 1:
            return None
        lat_face = owners[0]
        v0_idx, v1_idx = geometry.edge_vertices[edge]
        if sense < 0:
            v0_idx, v1_idx = v1_idx, v0_idx
        p0_2 = _plane_uv_exact(p_orig, x_ax, y_ax, _exact_vertex(geometry, v0_idx))
        p1_2 = _plane_uv_exact(p_orig, x_ax, y_ax, _exact_vertex(geometry, v1_idx))
        curve = geometry.curves[geometry.edge_curves[edge]]
        if isinstance(curve, CircleCurve):
            c3 = _fraction_vec3(curve.center_exact)
            cx = _fraction_vec3(curve.first_axis_exact)
            cy = _fraction_vec3(curve.second_axis_exact)
            if c3 is None or cx is None or cy is None:
                return None
            c2 = _plane_uv_exact(p_orig, x_ax, y_ax, c3)
            ccw = (_dot3(_cross3(cx, cy), unit_z) > 0) == (sense > 0)
            seg_records.append((lat_face, edge, p0_2, p1_2, c2, ccw))
        elif isinstance(curve, (LineCurve, ExactLineCurve)):
            seg_records.append((lat_face, edge, p0_2, p1_2, None, True))
        else:
            return None
    if polygon_area(tuple(rec[2] for rec in seg_records)) < 0:
        seg_records = [
            (lf, ed, p1, p0, c2, not ccw)
            for lf, ed, p0, p1, c2, ccw in reversed(seg_records)
        ]
    return seg_records


def _shift_prism_profile_vertices(
    seg_records: list[_PrismSegmentRecord],
    moved_indices: set[int],
    shift_2d: _Vec2F,
    /,
) -> tuple[list[_Vec2F], list[_Vec2F | None]] | None:
    # Compute shifted 2D vertices and arc centers:
    # - A vertex between two moved faces shifts by shift_2d.
    # - A vertex between two unchanged faces stays fixed.
    # - A vertex between a moved line/arc and an unchanged line moves along the
    #   unchanged line to its exact new intersection/tangency point.
    n_seg = len(seg_records)
    new_verts: list[_Vec2F] = []
    new_centers: list[_Vec2F | None] = []
    for idx in range(n_seg):
        prev_rec = seg_records[(idx - 1) % n_seg]
        curr_rec = seg_records[idx]
        prev_moved = prev_rec[0] in moved_indices
        curr_moved = curr_rec[0] in moved_indices
        v_old = curr_rec[2]
        if prev_moved and curr_moved:
            new_verts.append((v_old[0] + shift_2d[0], v_old[1] + shift_2d[1]))
        elif not prev_moved and not curr_moved:
            new_verts.append(v_old)
        else:
            # One side moved, one side fixed: compute exact intersection on the fixed line.
            moved_rec = prev_rec if prev_moved else curr_rec
            fixed_rec = curr_rec if prev_moved else prev_rec
            if fixed_rec[4] is not None:
                return None
            fx0, fy0 = fixed_rec[2]
            fdx = fixed_rec[3][0] - fx0
            fdy = fixed_rec[3][1] - fy0
            if moved_rec[4] is not None:
                # Tangent arc moved by shift_2d: project shifted arc center onto fixed line.
                mcx = moved_rec[4][0] + shift_2d[0]
                mcy = moved_rec[4][1] + shift_2d[1]
                # Require shift_2d parallel to fixed line so tangency radius is preserved.
                if fdx * shift_2d[1] - fdy * shift_2d[0] != 0:
                    raise _DirectEditFailure(
                        "topology_flip",
                        "tangent move direction breaks tangency with adjacent fixed wall",
                    )
                t_proj = ((mcx - fx0) * fdx + (mcy - fy0) * fdy) / (fdx * fdx + fdy * fdy)
                new_verts.append((fx0 + t_proj * fdx, fy0 + t_proj * fdy))
            else:
                mx0 = moved_rec[2][0] + shift_2d[0]
                my0 = moved_rec[2][1] + shift_2d[1]
                mdx = moved_rec[3][0] - moved_rec[2][0]
                mdy = moved_rec[3][1] - moved_rec[2][1]
                det = fdx * mdy - fdy * mdx
                if det == 0:
                    return None
                t_fixed = ((mx0 - fx0) * mdy - (my0 - fy0) * mdx) / det
                new_verts.append((fx0 + t_fixed * fdx, fy0 + t_fixed * fdy))
        if curr_rec[4] is not None:
            new_centers.append(
                (curr_rec[4][0] + shift_2d[0], curr_rec[4][1] + shift_2d[1])
                if curr_moved
                else curr_rec[4]
            )
        else:
            new_centers.append(None)

    # Verify every straight segment keeps strictly positive forward direction.
    for idx, rec in enumerate(seg_records):
        p0 = new_verts[idx]
        p1 = new_verts[(idx + 1) % n_seg]
        if p0 == p1:
            raise _DirectEditFailure(
                "topology_flip", f"prism segment {idx} collapsed to zero length"
            )
        if rec[4] is None:
            old_dx = rec[3][0] - rec[2][0]
            old_dy = rec[3][1] - rec[2][1]
            new_dx = p1[0] - p0[0]
            new_dy = p1[1] - p0[1]
            if old_dx * new_dx + old_dy * new_dy <= 0:
                raise _DirectEditFailure(
                    "topology_flip", f"prism wall face {rec[0]} inverted or collapsed"
                )
    return new_verts, new_centers


def _match_prism_extrusion_lineage(
    model: BRepModel,
    rebuilt: BRepModel,
    cap_a: int,
    cap_b: int,
    seg_records: list[_PrismSegmentRecord],
    /,
) -> dict[str, dict[int, int]]:
    # brep_extrusion creates base cap (0), top cap (1), then lateral faces (2 .. 2+n_seg-1).
    geometry = model.geometry
    face_images: dict[int, int] = {cap_a: 0, cap_b: 1}
    for idx, rec in enumerate(seg_records):
        face_images[rec[0]] = 2 + idx
    tgt_edge_by_faces: dict[frozenset[int], int] = {}
    for t_e, t_owners in enumerate(rebuilt.topology.edge_faces):
        key = frozenset(t_owners)
        if len(key) == 2 and key not in tgt_edge_by_faces:
            tgt_edge_by_faces[key] = t_e
    edge_images: dict[int, int] = {}
    for s_e, s_owners in enumerate(model.topology.edge_faces):
        if len(s_owners) == 2 and all(f in face_images for f in s_owners):
            t_e = tgt_edge_by_faces.get(frozenset(face_images[f] for f in s_owners))
            if t_e is not None:
                edge_images[s_e] = t_e
    tgt_v_faces: list[set[int]] = [set() for _ in range(rebuilt.topology.num_vertices)]
    for t_f, loops in enumerate(rebuilt.geometry.face_loops):
        for loop in loops:
            for c in loop:
                for v in rebuilt.geometry.edge_vertices[rebuilt.geometry.coedge_edges[c]]:
                    tgt_v_faces[v].add(t_f)
    tgt_v_by_faces: dict[frozenset[int], int] = {
        frozenset(fs): v for v, fs in enumerate(tgt_v_faces) if len(fs) >= 3
    }
    src_v_faces: list[set[int]] = [set() for _ in range(geometry.topology.num_vertices)]
    for s_f, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for c in loop:
                for v in geometry.edge_vertices[geometry.coedge_edges[c]]:
                    src_v_faces[v].add(s_f)
    vertex_images: dict[int, int] = {}
    for s_v, s_fs in enumerate(src_v_faces):
        if len(s_fs) >= 3 and all(f in face_images for f in s_fs):
            t_v = tgt_v_by_faces.get(frozenset(face_images[f] for f in s_fs))
            if t_v is not None:
                vertex_images[s_v] = t_v
    return {
        "solid": {0: 0},
        "face": face_images,
        "edge": edge_images,
        "vertex": vertex_images,
    }


def _try_edit_filleted_prism(
    model: BRepModel,
    moved_indices: set[int],
    shift_vec: _Vec3F,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDirectEditResult | None:
    """Translate lateral planar + tangent fillet faces of an extruded prism."""
    cap_data = _find_extruded_prism_caps(model, moved_indices, shift_vec)
    if cap_data is None:
        return None
    cap_a, cap_b, unit_z, plane_a, extrude_height = cap_data

    # Build exact orthonormal 2D profile frame on cap_a.
    p_orig = _vec3_from_f64(np.asarray(plane_a.origin, dtype=np.float64))
    p_u = _vec3_from_f64(np.asarray(plane_a.first_axis, dtype=np.float64))
    u_len = _exact_sqrt(_dot3(p_u, p_u))
    if u_len is None or u_len == 0:
        return None
    x_ax = _scale3(_ONE_F / u_len, p_u)
    y_ax = _cross3(unit_z, x_ax)
    shift_2d = (_dot3(shift_vec, x_ax), _dot3(shift_vec, y_ax))

    seg_records = _extract_prism_profile_segments(
        model, cap_a, p_orig, x_ax, y_ax, unit_z
    )
    if seg_records is None:
        return None
    shifted = _shift_prism_profile_vertices(seg_records, moved_indices, shift_2d)
    if shifted is None:
        return None
    new_verts, new_centers = shifted

    segments: list[ProfileSegment] = [
        ProfileLine()
        if center is None
        else ProfileArc(_to_f2(center), counterclockwise=rec[5])
        for rec, center in zip(seg_records, new_centers, strict=True)
    ]
    try:
        profile = PlanarProfile(
            ProfilePlane(_to_f3(p_orig), _to_f3(x_ax), _to_f3(y_ax)),
            ProfileLoop(tuple(_to_f2(pt) for pt in new_verts), tuple(segments)),
        )
        rebuilt = brep_extrusion(
            profile,
            _to_f3(_scale3(extrude_height, unit_z)),
            coordinate_contract=model.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
    except ValueError as error:
        raise _DirectEditFailure("topology_flip", str(error)) from error

    mass = brep_mass_properties(rebuilt, relative_tolerance=1.0e-6)
    if not mass.status or mass.status[0] != "certified":
        raise _DirectEditFailure(
            "unresolved", "rebuilt filleted prism volume could not be certified"
        )
    images = _match_prism_extrusion_lineage(model, rebuilt, cap_a, cap_b, seg_records)
    return _build_direct_result(
        model,
        rebuilt,
        moved_indices,
        images,
        operation="brep_move_faces",
        reason="exact extruded prism move preserving tangency and face lineage",
        position_bound=0.0,
        fixed_topology=True,
    )


def _offset_single_chart_surface(
    model: BRepModel,
    moved_indices: set[int],
    distance: float,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDirectEditResult | None:
    """Delegate single-chart sphere/torus offset to the exact native offset kernel."""
    if len(model.patches) != 1 or moved_indices != {0}:
        return None
    info = _axis_info(model, 0)
    if info is None or info.kind not in ("sphere", "torus"):
        return None
    dist_exact = Fraction.from_float(distance)
    new_r = info.radius + info.radial_sign * dist_exact
    if new_r <= 0 or (info.major_radius is not None and new_r >= info.major_radius):
        raise _DirectEditFailure(
            "topology_flip",
            f"offset distance {distance} collapses {info.kind} radius to {float(new_r)}",
        )
    from ._constructors import brep_offset

    try:
        offset_res = brep_offset(
            model, distance, tessellation=tessellation, source_id=source_id
        )
    except (NotImplementedError, ValueError) as error:
        raise _DirectEditFailure("unsupported", str(error)) from error
    target = offset_res.model
    images = {
        "solid": {0: 0},
        "face": {0: 0},
        "edge": {i: i for i in range(len(model.geometry.edge_curves))},
        "vertex": {i: i for i in range(model.geometry.topology.num_vertices)},
    }
    return _build_direct_result(
        model,
        target,
        moved_indices,
        images,
        operation="brep_offset_faces",
        reason=f"exact single-chart {info.kind} offset",
        position_bound=0.0,
        fixed_topology=True,
    )


# ---------------------------------------------------------------------------
# Public API


def _validate_face_selection(
    model: BRepModel, faces: Sequence[BRepEntityId], name: str, /
) -> set[int]:
    selected_tuple = tuple(faces)
    if not selected_tuple:
        raise ValueError(f"{name}.faces must be nonempty.")
    if len(set(selected_tuple)) != len(selected_tuple):
        raise ValueError(f"{name}.faces must contain distinct face IDs.")
    source_faces = model.face_ids
    indices: set[int] = set()
    for face_id in selected_tuple:
        if not isinstance(face_id, BRepEntityId) or face_id.kind != "face":
            raise TypeError(f"{name}.faces must contain face BRepEntityId values.")
        if face_id not in source_faces:
            raise ValueError(
                f"{name}.faces must belong to the source revision; got foreign face {face_id!r}."
            )
        indices.add(source_faces.index(face_id))
    return indices


@checked
def brep_move_faces(
    model: BRepModel,
    faces: Sequence[BRepEntityId],
    /,
    *,
    translation: ConvertibleToArray | None = None,
    rotation_axis_origin: ConvertibleToArray | None = None,
    rotation_axis_direction: ConvertibleToArray | None = None,
    rotation_angle: float = 0.0,
    constraint: DirectMoveConstraint = "none",
    allow_topology_flip: bool = False,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-move-faces",
) -> BRepDirectEditResult:
    """Translate or rotate a selected face group with constraint preservation.

    Re-intersects moved planar or analytic curved faces against neighboring
    unchanged support faces, detects topology flips and self-intersections,
    rebuilds a certified watertight ``BRepModel``, and publishes exact lineage.
    """
    constraint_ = parse(constraint, DirectMoveConstraint, "brep_move_faces.constraint")
    if not isinstance(allow_topology_flip, bool):
        raise TypeError("brep_move_faces.allow_topology_flip must be a boolean.")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_move_faces.source_id must be a nonempty string.")
    initial_indices = _validate_face_selection(model, faces, "brep_move_faces")
    transform = _parse_rigid_transform(
        translation,
        rotation_axis_origin,
        rotation_axis_direction,
        rotation_angle,
    )
    if transform.is_identity:
        raise ValueError(
            "brep_move_faces requires a nonzero translation or rotation_angle."
        )
    expanded = initial_indices
    try:
        _require_single_solid(model)
        expanded = _expand_face_selection(
            model, initial_indices, constraint_, include_internal_caps=True
        )
        if len(expanded) == len(model.patches):
            return _move_whole_solid(
                model,
                expanded,
                transform,
                tessellation=tessellation,
                source_id=source_id,
            )
        if all(planar_carrier(patch) is not None for patch in model.patches):
            return _edit_planar_solid(
                model,
                expanded,
                transform=transform,
                offset_distance=None,
                allow_topology_flip=allow_topology_flip,
                tessellation=tessellation,
                source_id=source_id,
                operation="brep_move_faces",
            )
        if transform.is_identity_rotation:
            cyl_cluster = _is_clean_cylinder_hole_or_boss_move(model, expanded)
            if cyl_cluster is not None:
                cyl_infos, internal_planes = cyl_cluster
                return _edit_cylinder_cluster(
                    model,
                    expanded,
                    cyl_infos,
                    internal_planes,
                    shift_vec=transform.translation,
                    offset_distance=None,
                    tessellation=tessellation,
                    source_id=source_id,
                    operation="brep_move_faces",
                )
            prism_result = _try_edit_filleted_prism(
                model,
                expanded,
                transform.translation,
                tessellation=tessellation,
                source_id=source_id,
            )
            if prism_result is not None:
                return prism_result
        raise _DirectEditFailure(
            "unsupported",
            "brep_move_faces does not have an exact re-intersection certificate for this face configuration",
        )
    except _DirectEditFailure as failure:
        return _refusal_result(model, expanded, failure.status, failure.reason)


@checked
def brep_offset_faces(
    model: BRepModel,
    faces: Sequence[BRepEntityId],
    distance: float,
    /,
    *,
    constraint: DirectMoveConstraint = "none",
    allow_topology_flip: bool = False,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-offset-faces",
) -> BRepDirectEditResult:
    """Offset each selected face along its own outward unit normal by signed ``distance``.

    Shifts ``PlanePatch`` faces along their outward unit normals and shifts
    analytic curved faces (``CylinderPatch``, ``SpherePatch``, ``ConePatch``,
    ``TorusPatch``, cylindrical ``RevolutionSurface``) radially while checking
    positive resulting radii and topology preservation.
    """
    constraint_ = parse(constraint, DirectMoveConstraint, "brep_offset_faces.constraint")
    if isinstance(distance, bool) or not isinstance(distance, Real):
        raise TypeError("brep_offset_faces.distance must be a finite real scalar.")
    dist_f = float(distance)
    if not math.isfinite(dist_f) or dist_f == 0.0:
        raise ValueError("brep_offset_faces.distance must be finite and nonzero.")
    if not isinstance(allow_topology_flip, bool):
        raise TypeError("brep_offset_faces.allow_topology_flip must be a boolean.")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_offset_faces.source_id must be a nonempty string.")
    initial_indices = _validate_face_selection(model, faces, "brep_offset_faces")
    dist_exact = Fraction.from_float(dist_f)
    expanded = initial_indices
    try:
        _require_single_solid(model)
        expanded = _expand_face_selection(
            model, initial_indices, constraint_, include_internal_caps=False
        )
        single = _offset_single_chart_surface(
            model,
            expanded,
            dist_f,
            tessellation=tessellation,
            source_id=source_id,
        )
        if single is not None:
            return single
        if all(planar_carrier(patch) is not None for patch in model.patches):
            return _edit_planar_solid(
                model,
                expanded,
                transform=None,
                offset_distance=dist_exact,
                allow_topology_flip=allow_topology_flip,
                tessellation=tessellation,
                source_id=source_id,
                operation="brep_offset_faces",
            )
        cyl_cluster = _is_clean_cylinder_hole_or_boss_move(model, expanded)
        if cyl_cluster is not None:
            cyl_infos, internal_planes = cyl_cluster
            if not internal_planes:
                return _edit_cylinder_cluster(
                    model,
                    expanded,
                    cyl_infos,
                    internal_planes,
                    shift_vec=None,
                    offset_distance=dist_exact,
                    tessellation=tessellation,
                    source_id=source_id,
                    operation="brep_offset_faces",
                )
        raise _DirectEditFailure(
            "unsupported",
            "brep_offset_faces does not have an exact re-intersection certificate for this face configuration",
        )
    except _DirectEditFailure as failure:
        return _refusal_result(model, expanded, failure.status, failure.reason)


__all__ = [
    "BRepDirectEditResult",
    "DirectModelingStatus",
    "DirectMoveConstraint",
    "brep_move_faces",
    "brep_offset_faces",
]
