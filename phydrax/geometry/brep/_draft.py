#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact analytic and certified-bounded B-Rep drafting with independent certification."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from numbers import Integral, Real
from typing import cast, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._jax_config import x64_enabled
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...linalg._exact import determinant_exact, solve_exact
from ...typing import as_array, checked, ConvertibleToArray, Float64, parse
from .._cad_revision import AssociationGraph
from .._interval_enclosure import (
    interval_acos,
    interval_add,
    interval_divide,
    interval_multiply,
    interval_sqrt,
    interval_square,
    interval_subtract,
    IntervalExtensionError,
    prepare_interval_function,
    PreparedIntervalFunction,
)
from .._rational import (
    binary64_dot,
    binary64_norm,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_vector,
)
from ._assembly import BRepAffinePlacement
from ._boolean_core import PeriodicPCurve
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._constructors import (
    _Builder,
    assemble_brep_model,
    brep_cone,
    BRepTessellationPolicy,
)
from ._edge_classification import _material_orientations
from ._measure import brep_mass_properties
from ._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from ._normal_range import brep_normal_ranges, BRepNormalRange
from ._offset_result import _association_graph_for_images
from ._offset_rounding import publish_endpoint_rounding
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
)
from ._planar_arrangement import inside_loop, on_segment
from ._planar_offset import planar_carrier
from ._source_correspondence import _affine_curve_coefficients


DraftStatus: TypeAlias = Literal["certified", "unsupported", "unresolved"]
DraftRefusalStatus: TypeAlias = Literal["unsupported", "unresolved"]
DraftNeutralKind: TypeAlias = Literal["plane", "curve", "stepped_parting"]

type _Vec2 = tuple[Fraction, Fraction]
type _Vec3 = tuple[Fraction, Fraction, Fraction]
type _Plane = tuple[_Vec3, Fraction]
type _Box3 = tuple[
    tuple[Fraction, Fraction], tuple[Fraction, Fraction], tuple[Fraction, Fraction]
]

_HALF_PI = 0.5 * math.pi
_DRAFT_CERTIFICATION_ABS_TOL = 1.0e-12
_DRAFT_CERTIFICATION_REL_TOL = 1.0e-3
_COLLINEAR_TOLERANCE = 1.0e-9
_AXIS_TOLERANCE = 1.0e-9


# ---------------------------------------------------------------------------
# Exact vector & validation helpers


def _validate_finite_vec3(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3D vector.")
    return array


def _validate_exact_vec3(
    exact: tuple[Fraction, Fraction, Fraction] | None,
    shadow: np.ndarray,
    name: str,
    /,
) -> _Vec3:
    if exact is None:
        return (
            Fraction.from_float(float(shadow[0])),
            Fraction.from_float(float(shadow[1])),
            Fraction.from_float(float(shadow[2])),
        )
    if (
        not isinstance(exact, tuple)
        or len(exact) != 3
        or any(not isinstance(item, Fraction) for item in exact)
    ):
        raise TypeError(f"{name} must be a 3-tuple of Fraction values.")
    rounded = np.asarray(tuple(float(item) for item in exact), dtype=np.float64)
    if not np.all(np.isfinite(rounded)) or not np.array_equal(rounded, shadow):
        raise ValueError(
            f"{name} must round bit-identically to its binary64 realization."
        )
    return exact[0], exact[1], exact[2]


def _normalize_unit_vec3(
    value: ConvertibleToArray,
    exact: tuple[Fraction, Fraction, Fraction] | None,
    name: str,
    /,
) -> tuple[np.ndarray, _Vec3]:
    raw = _validate_finite_vec3(value, name)
    length = float(binary64_norm(raw))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError(f"{name} must be a finite nonzero 3D vector.")
    unit = raw.copy() if length == 1.0 else raw / length
    if not np.all(np.isfinite(unit)):
        raise ValueError(f"{name} could not be normalized cleanly.")
    exact_unit = _validate_exact_vec3(exact, unit, f"{name}_exact")
    return unit, exact_unit


def _fraction_payload(values: tuple[Fraction, ...], /) -> tuple[tuple[int, int], ...]:
    return tuple((item.numerator, item.denominator) for item in values)


def _dot3(first: _Vec3, second: _Vec3, /) -> Fraction:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def _sub3(first: _Vec3, second: _Vec3, /) -> _Vec3:
    return first[0] - second[0], first[1] - second[1], first[2] - second[2]


def _add3(first: _Vec3, second: _Vec3, /) -> _Vec3:
    return first[0] + second[0], first[1] + second[1], first[2] + second[2]


def _scale3(scalar: Fraction, vector: _Vec3, /) -> _Vec3:
    return scalar * vector[0], scalar * vector[1], scalar * vector[2]


def _cross3(first: _Vec3, second: _Vec3, /) -> _Vec3:
    result = rational_cross(first, second)
    return result[0], result[1], result[2]


def _vec3_from_f64(values: np.ndarray, /) -> _Vec3:
    exact = rational_vector(np.asarray(values, dtype=np.float64).reshape((3,)))
    return exact[0], exact[1], exact[2]


def _vec3_to_f64(values: _Vec3, /) -> np.ndarray:
    return np.asarray(
        (float(values[0]), float(values[1]), float(values[2])), dtype=np.float64
    )


def _solve3_exact(
    rows: tuple[_Vec3, _Vec3, _Vec3], rhs: tuple[Fraction, Fraction, Fraction], /
) -> _Vec3 | None:
    if determinant_exact(rows) == 0:
        return None
    try:
        solution = solve_exact(rows, ((rhs[0],), (rhs[1],), (rhs[2],)))
    except ValueError:
        return None
    return solution[0][0], solution[1][0], solution[2][0]


def _orthonormal_frame(
    normal_unit: np.ndarray, hint: np.ndarray | None = None, /
) -> tuple[np.ndarray, np.ndarray]:
    """Return right-handed orthonormal (e1, e2) with e1 x e2 == normal_unit."""
    n = np.asarray(normal_unit, dtype=np.float64)
    n = n / float(binary64_norm(n))
    first: np.ndarray | None = None
    if hint is not None:
        candidate = np.asarray(hint, dtype=np.float64)
        projected = candidate - float(binary64_dot(candidate, n)) * n
        norm_p = float(binary64_norm(projected))
        if norm_p > 1.0e-8:
            first = projected / norm_p
    if first is None:
        axis = int(np.argmin(np.abs(n)))
        basis = np.zeros((3,), dtype=np.float64)
        basis[axis] = 1.0
        projected = basis - float(binary64_dot(basis, n)) * n
        first = projected / float(binary64_norm(projected))
    second = np.cross(n, first)
    second = second / float(binary64_norm(second))
    first = np.cross(second, n)
    first = first / float(binary64_norm(first))
    return first, second


def _project_uv_exact(
    origin: _Vec3, first_axis: _Vec3, second_axis: _Vec3, point: _Vec3, /
) -> _Vec2 | None:
    gram = (
        (_dot3(first_axis, first_axis), _dot3(first_axis, second_axis)),
        (_dot3(second_axis, first_axis), _dot3(second_axis, second_axis)),
    )
    if determinant_exact(gram) == 0:
        return None
    delta = _sub3(point, origin)
    try:
        solution = solve_exact(
            gram, ((_dot3(first_axis, delta),), (_dot3(second_axis, delta),))
        )
    except ValueError:
        return None
    return solution[0][0], solution[1][0]


# ---------------------------------------------------------------------------
# Contracts


@final
class DraftNeutralPlane(StrictModule, NonTrainableState):
    """Exact neutral plane defining stationary hinge lines for B-Rep drafting."""

    __strict_contract__ = True

    origin: Float64[Literal[3]]
    normal: Float64[Literal[3]]
    origin_exact: tuple[Fraction, Fraction, Fraction] = eqx.field(static=True)
    normal_exact: tuple[Fraction, Fraction, Fraction] = eqx.field(static=True)

    def __init__(
        self,
        origin: ConvertibleToArray,
        normal: ConvertibleToArray,
        *,
        origin_exact: tuple[Fraction, Fraction, Fraction] | None = None,
        normal_exact: tuple[Fraction, Fraction, Fraction] | None = None,
    ) -> None:
        origin_np = _validate_finite_vec3(origin, "draft.neutral_plane.origin")
        origin_ex = _validate_exact_vec3(
            origin_exact, origin_np, "draft.neutral_plane.origin_exact"
        )
        normal_np, normal_ex = _normalize_unit_vec3(
            normal, normal_exact, "draft.neutral_plane.normal"
        )
        self.origin = as_array(
            origin_np, Float64[Literal[3]], "draft.neutral_plane.origin"
        )
        self.normal = as_array(
            normal_np, Float64[Literal[3]], "draft.neutral_plane.normal"
        )
        self.origin_exact = origin_ex
        self.normal_exact = normal_ex

    def identity_payload(self, /) -> dict[str, object]:
        return {
            "kind": "draft-neutral-plane",
            "origin": _fraction_payload(self.origin_exact),
            "normal": _fraction_payload(self.normal_exact),
        }


@final
class DraftSteppedParting(StrictModule, NonTrainableState):
    """Multi-level parting planes mapping each drafted face to its hinge level."""

    planes: tuple[DraftNeutralPlane, ...]
    face_plane_indices: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        planes: Sequence[DraftNeutralPlane],
        face_plane_indices: Sequence[int],
    ) -> None:
        planes_tuple = tuple(planes)
        if not planes_tuple or any(
            not isinstance(item, DraftNeutralPlane) for item in planes_tuple
        ):
            raise TypeError(
                "draft.stepped_parting.planes must be a nonempty sequence of DraftNeutralPlane."
            )
        raw_indices = tuple(face_plane_indices)
        if not raw_indices:
            raise ValueError("draft.stepped_parting.face_plane_indices must be nonempty.")
        indices: list[int] = []
        for item in raw_indices:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise TypeError(
                    "draft.stepped_parting.face_plane_indices must contain integers."
                )
            idx = int(item)
            if not 0 <= idx < len(planes_tuple):
                raise ValueError(
                    f"draft.stepped_parting plane index {idx} is out of range [0, {len(planes_tuple)})."
                )
            indices.append(idx)
        self.planes = planes_tuple
        self.face_plane_indices = tuple(indices)

    def identity_payload(self, /) -> dict[str, object]:
        return {
            "kind": "draft-stepped-parting",
            "planes": tuple(plane.identity_payload() for plane in self.planes),
            "face_plane_indices": self.face_plane_indices,
        }


@final
class BRepDraftSpec(StrictModule, NonTrainableState):
    """Closed specification for a B-Rep draft operation."""

    __strict_contract__ = True

    pull_direction: Float64[Literal[3]]
    pull_direction_exact: tuple[Fraction, Fraction, Fraction] = eqx.field(static=True)
    draft_angle: float = eqx.field(static=True)
    neutral: DraftNeutralPlane | DraftSteppedParting
    neutral_curve: AbstractCurve | None
    neutral_kind: DraftNeutralKind = eqx.field(static=True)
    angular_tolerance: float = eqx.field(static=True)
    approximation: CertifiedApproximationPolicy | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        pull_direction: ConvertibleToArray,
        draft_angle: float,
        neutral: DraftNeutralPlane | DraftSteppedParting,
        *,
        neutral_curve: AbstractCurve | None = None,
        angular_tolerance: float = 1.0e-4,
        approximation: CertifiedApproximationPolicy | None = None,
    ) -> None:
        pull_np, pull_ex = _normalize_unit_vec3(
            pull_direction, None, "draft.pull_direction"
        )
        if isinstance(draft_angle, bool) or not isinstance(draft_angle, Real):
            raise TypeError("draft.draft_angle must be a real scalar in (0, pi/2).")
        angle = float(draft_angle)
        if not math.isfinite(angle) or not 0.0 < angle < _HALF_PI:
            raise ValueError(
                f"draft.draft_angle must lie strictly in (0, pi/2); got {draft_angle!r}."
            )
        if not isinstance(neutral, (DraftNeutralPlane, DraftSteppedParting)):
            raise TypeError(
                "draft.neutral must be a DraftNeutralPlane or DraftSteppedParting."
            )
        if neutral_curve is not None:
            if not isinstance(neutral_curve, AbstractCurve):
                raise TypeError("draft.neutral_curve must be an AbstractCurve or None.")
            if neutral_curve.ambient_dimension != 3:
                raise ValueError("draft.neutral_curve must be a 3D curve.")
            if isinstance(neutral, DraftSteppedParting):
                raise ValueError(
                    "draft.neutral_curve cannot be combined with DraftSteppedParting."
                )
        ang_tol = positive_finite_float(angular_tolerance, "draft.angular_tolerance")
        if ang_tol >= _HALF_PI:
            raise ValueError("draft.angular_tolerance must be strictly below pi/2.")
        if approximation is not None and not isinstance(
            approximation, CertifiedApproximationPolicy
        ):
            raise TypeError(
                "draft.approximation must be a CertifiedApproximationPolicy or None."
            )
        raw_kind: str = (
            "curve"
            if neutral_curve is not None
            else "stepped_parting"
            if isinstance(neutral, DraftSteppedParting)
            else "plane"
        )
        parsed_kind = parse(raw_kind, DraftNeutralKind, "draft.neutral_kind")
        curve_payload: object = (
            None
            if neutral_curve is None
            else {
                "type": f"{type(neutral_curve).__module__}.{type(neutral_curve).__qualname__}",
                "arrays": array_tree_fingerprint(neutral_curve),
            }
        )
        self.pull_direction = as_array(
            pull_np, Float64[Literal[3]], "draft.pull_direction"
        )
        self.pull_direction_exact = pull_ex
        self.draft_angle = angle
        self.neutral = neutral
        self.neutral_curve = neutral_curve
        self.neutral_kind = parsed_kind
        self.angular_tolerance = ang_tol
        self.approximation = approximation
        self.spec_id = canonical_fingerprint(
            {
                "kind": "brep-draft-spec",
                "pull_direction": _fraction_payload(pull_ex),
                "draft_angle": angle,
                "neutral_kind": parsed_kind,
                "neutral": neutral.identity_payload(),
                "neutral_curve": curve_payload,
                "angular_tolerance": ang_tol,
                "approximation": None
                if approximation is None
                else approximation.policy_id,
            }
        )


@final
class BRepDraftResult(StrictModule):
    """Result, independent normal-range certification, and lineage of a B-Rep draft."""

    status: DraftStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    drafted_faces: tuple[BRepEntityId, ...] = eqx.field(static=True)
    model: BRepModel | None
    normal_ranges: tuple[BRepNormalRange, ...]
    draft_certified: bool = eqx.field(static=True)
    minimum_draft_angle_lower_bound: float = eqx.field(static=True)
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    association_graph: AssociationGraph | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: DraftStatus,
        reason: str,
        source_model_id: str,
        drafted_faces: tuple[BRepEntityId, ...],
        model: BRepModel | None,
        normal_ranges: tuple[BRepNormalRange, ...],
        draft_certified: bool,
        minimum_draft_angle_lower_bound: float,
        evidence: CertifiedApproximationEvidence | None = None,
        association_graph: AssociationGraph | None = None,
    ) -> None:
        parsed_status = parse(status, DraftStatus, "draft_result.status")
        if not isinstance(reason, str):
            raise TypeError("draft_result.reason must be a string.")
        if not isinstance(source_model_id, str) or not source_model_id:
            raise ValueError("draft_result.source_model_id must be nonempty.")
        faces_tuple = tuple(drafted_faces)
        if any(not isinstance(item, BRepEntityId) for item in faces_tuple):
            raise TypeError(
                "draft_result.drafted_faces must contain BRepEntityId values."
            )
        if model is not None and not isinstance(model, BRepModel):
            raise TypeError("draft_result.model must be a BRepModel or None.")
        ranges_tuple = tuple(normal_ranges)
        if any(not isinstance(item, BRepNormalRange) for item in ranges_tuple):
            raise TypeError(
                "draft_result.normal_ranges must contain BRepNormalRange values."
            )
        if not isinstance(draft_certified, bool):
            raise TypeError("draft_result.draft_certified must be a boolean.")
        if isinstance(minimum_draft_angle_lower_bound, bool) or not isinstance(
            minimum_draft_angle_lower_bound, Real
        ):
            raise TypeError(
                "draft_result.minimum_draft_angle_lower_bound must be a finite real scalar."
            )
        min_lb = float(minimum_draft_angle_lower_bound)
        if not math.isfinite(min_lb):
            raise ValueError(
                "draft_result.minimum_draft_angle_lower_bound must be finite."
            )
        if evidence is not None and not isinstance(
            evidence, CertifiedApproximationEvidence
        ):
            raise TypeError(
                "draft_result.evidence must be CertifiedApproximationEvidence or None."
            )
        if association_graph is not None and not isinstance(
            association_graph, AssociationGraph
        ):
            raise TypeError(
                "draft_result.association_graph must be AssociationGraph or None."
            )
        if parsed_status == "certified" and (model is None or not draft_certified):
            raise ValueError(
                "A certified BRepDraftResult requires a non-None model and draft_certified=True."
            )
        if parsed_status != "certified" and (model is not None or draft_certified):
            raise ValueError(
                "A non-certified BRepDraftResult requires model=None and draft_certified=False."
            )
        self.status = parsed_status
        self.reason = reason
        self.source_model_id = source_model_id
        self.drafted_faces = faces_tuple
        self.model = model
        self.normal_ranges = ranges_tuple
        self.draft_certified = draft_certified
        self.minimum_draft_angle_lower_bound = min_lb
        self.evidence = evidence
        self.association_graph = association_graph
        self.result_id = canonical_fingerprint(
            {
                "kind": "brep-draft-result",
                "status": parsed_status,
                "reason": reason,
                "source_model_id": source_model_id,
                "target_model_id": None if model is None else model.model_id,
                "drafted_faces": tuple(
                    (f.source_id, f.source_revision, f.kind, f.index, f.occurrence_path)
                    for f in faces_tuple
                ),
                "draft_certified": draft_certified,
                "minimum_draft_angle_lower_bound": min_lb,
                "normal_statuses": tuple(item.status for item in ranges_tuple),
                "evidence_id": None if evidence is None else evidence.evidence_id,
                "graph_id": None
                if association_graph is None
                else association_graph.graph_id,
            }
        )


def _refusal(
    status: DraftRefusalStatus,
    reason: str,
    model: BRepModel,
    faces: tuple[BRepEntityId, ...],
    /,
    *,
    normal_ranges: tuple[BRepNormalRange, ...] = (),
    minimum_draft_angle_lower_bound: float = 0.0,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepDraftResult:
    return BRepDraftResult(
        status=status,
        reason=reason,
        source_model_id=model.model_id,
        drafted_faces=faces,
        model=None,
        normal_ranges=normal_ranges,
        draft_certified=False,
        minimum_draft_angle_lower_bound=minimum_draft_angle_lower_bound,
        evidence=evidence,
        association_graph=None,
    )


# ---------------------------------------------------------------------------
# Independent certification & AssociationGraph construction


def _certify_draft_model(
    source_model: BRepModel,
    target_model: BRepModel,
    source_faces: tuple[BRepEntityId, ...],
    target_drafted_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    images: dict[str, dict[int, int]],
    /,
    *,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepDraftResult:
    """Certify draft angle via brep_normal_ranges and watertight volume via brep_mass_properties."""
    cert_tol = min(
        _DRAFT_CERTIFICATION_ABS_TOL,
        _DRAFT_CERTIFICATION_REL_TOL * spec.draft_angle,
    )
    check_draft = spec.draft_angle - cert_tol
    ranges = brep_normal_ranges(
        target_model,
        spec.pull_direction,
        draft_angle=check_draft,
        angular_tolerance=spec.angular_tolerance,
    )
    lower_bounds: list[float] = []
    failing: list[str] = []
    for face_idx in target_drafted_indices:
        face_range = ranges[face_idx]
        enclosure = np.asarray(face_range.angle_enclosure, dtype=np.float64)
        upper_angle = float(enclosure[1])
        draft_lb = fraction_down(
            Fraction.from_float(_HALF_PI) - Fraction.from_float(upper_angle)
        )
        lower_bounds.append(draft_lb)
        unresolved_count = np.asarray(face_range.unresolved_cells).shape[0]
        if (
            face_range.status != "positive"
            or unresolved_count != 0
            or not (draft_lb > 0.0 and draft_lb >= check_draft)
        ):
            failing.append(
                f"face {face_idx} status={face_range.status!r} "
                f"draft_lb={draft_lb:.6g} required>={check_draft:.6g} "
                f"enclosure=[{float(enclosure[0]):.6g}, {upper_angle:.6g}]"
            )
    min_lb = min(lower_bounds) if lower_bounds else 0.0
    if not lower_bounds or not (min_lb > 0.0 and min_lb >= check_draft):
        if not failing:
            failing.append(
                f"minimum draft angle lower bound {min_lb:.6g} fell below required {check_draft:.6g}"
            )
    if failing:
        return _refusal(
            "unresolved",
            "independent brep_normal_ranges certification failed: " + "; ".join(failing),
            source_model,
            source_faces,
            normal_ranges=ranges,
            minimum_draft_angle_lower_bound=min_lb,
            evidence=evidence,
        )
    mass = brep_mass_properties(target_model, relative_tolerance=1.0e-3)
    if (
        mass.status != ("certified",)
        or float(np.asarray(mass.volume_enclosures, dtype=np.float64)[0, 0]) <= 0.0
    ):
        return _refusal(
            "unresolved",
            "independent brep_mass_properties watertight volume check failed: "
            + "; ".join(mass.reasons),
            source_model,
            source_faces,
            normal_ranges=ranges,
            minimum_draft_angle_lower_bound=min_lb,
            evidence=evidence,
        )
    graph = _association_graph_for_images(source_model, target_model, images, "draft")
    target_face_ids = tuple(target_model.face_ids[idx] for idx in target_drafted_indices)
    return BRepDraftResult(
        status="certified",
        reason="",
        source_model_id=source_model.model_id,
        drafted_faces=target_face_ids,
        model=target_model,
        normal_ranges=ranges,
        draft_certified=True,
        minimum_draft_angle_lower_bound=min_lb,
        evidence=evidence,
        association_graph=graph,
    )


# ---------------------------------------------------------------------------
# Exact 2D loop simplicity and 3D clearance predicates


def _signed_area2(loop: tuple[_Vec2, ...], /) -> Fraction:
    count = len(loop)
    total = Fraction(0)
    for idx in range(count):
        a = loop[idx]
        b = loop[(idx + 1) % count]
        total += a[0] * b[1] - b[0] * a[1]
    return total


def _orient2(a: _Vec2, b: _Vec2, c: _Vec2, /) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment2(a: _Vec2, b: _Vec2, p: _Vec2, /) -> bool:
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
        and _orient2(a, b, p) == 0
    )


def _segments_intersect2(a: _Vec2, b: _Vec2, c: _Vec2, d: _Vec2, /) -> bool:
    o1 = _orient2(a, b, c)
    o2 = _orient2(a, b, d)
    o3 = _orient2(c, d, a)
    o4 = _orient2(c, d, b)
    if (o1 > 0 > o2 or o2 > 0 > o1) and (o3 > 0 > o4 or o4 > 0 > o3):
        return True
    return (
        (o1 == 0 and _on_segment2(a, b, c))
        or (o2 == 0 and _on_segment2(a, b, d))
        or (o3 == 0 and _on_segment2(c, d, a))
        or (o4 == 0 and _on_segment2(c, d, b))
    )


def _loop_is_simple2(loop: tuple[_Vec2, ...], /) -> bool:
    count = len(loop)
    if count < 3 or len(set(loop)) != count:
        return False
    for idx in range(count):
        if loop[idx] == loop[(idx + 1) % count]:
            return False
    for i in range(count):
        a, b = loop[i], loop[(i + 1) % count]
        for j in range(i + 1, count):
            c, d = loop[j], loop[(j + 1) % count]
            if j == i + 1 or (i == 0 and j == count - 1):
                shared = b if j == i + 1 else a
                other_i = a if shared == b else b
                other_j = d if shared == c else c
                u = (other_i[0] - shared[0], other_i[1] - shared[1])
                v = (other_j[0] - shared[0], other_j[1] - shared[1])
                if u[0] * v[1] - u[1] * v[0] == 0 and u[0] * v[0] + u[1] * v[1] > 0:
                    return False
                continue
            if _segments_intersect2(a, b, c, d):
                return False
    return True


def _loops_valid2(
    loops: tuple[tuple[_Vec2, ...], ...], expected_signs: tuple[int, ...], /
) -> bool:
    if not loops or len(loops) != len(expected_signs):
        return False
    for loop, expected in zip(loops, expected_signs, strict=True):
        if not _loop_is_simple2(loop):
            return False
        area = _signed_area2(loop)
        if area == 0 or (area > 0) != (expected > 0):
            return False
    if len(loops) == 1:
        return True
    outer = loops[0]
    for first_idx, first_loop in enumerate(loops):
        for second_loop in loops[first_idx + 1 :]:
            for i in range(len(first_loop)):
                a, b = first_loop[i], first_loop[(i + 1) % len(first_loop)]
                for j in range(len(second_loop)):
                    c, d = second_loop[j], second_loop[(j + 1) % len(second_loop)]
                    if _segments_intersect2(a, b, c, d):
                        return False
    for hole in loops[1:]:
        if not inside_loop(hole[0], outer):
            return False
    for first_idx, hole_a in enumerate(loops[1:]):
        for hole_b in loops[first_idx + 2 :]:
            if inside_loop(hole_a[0], hole_b) or inside_loop(hole_b[0], hole_a):
                return False
    return True


def _box3(points: Sequence[_Vec3], /) -> _Box3:
    return (
        (min(p[0] for p in points), max(p[0] for p in points)),
        (min(p[1] for p in points), max(p[1] for p in points)),
        (min(p[2] for p in points), max(p[2] for p in points)),
    )


def _boxes_overlap3(first: _Box3, second: _Box3, /) -> bool:
    return all(
        first[axis][0] <= second[axis][1] and second[axis][0] <= first[axis][1]
        for axis in range(3)
    )


def _closed_face_contains3(
    normal: _Vec3, loops: tuple[tuple[_Vec3, ...], ...], point: _Vec3, /
) -> bool:
    magnitudes = (abs(normal[0]), abs(normal[1]), abs(normal[2]))
    dropped = magnitudes.index(max(magnitudes))
    kept = tuple(axis for axis in range(3) if axis != dropped)
    target = (point[kept[0]], point[kept[1]])
    projected = tuple(
        tuple((corner[kept[0]], corner[kept[1]]) for corner in loop) for loop in loops
    )
    for loop in projected:
        for idx in range(len(loop)):
            if on_segment(target, (loop[idx], loop[(idx + 1) % len(loop)])):
                return True
    return sum(inside_loop(target, loop) for loop in projected) % 2 == 1


def _strict_face_contains3(
    normal: _Vec3, loops: tuple[tuple[_Vec3, ...], ...], point: _Vec3, /
) -> bool:
    magnitudes = (abs(normal[0]), abs(normal[1]), abs(normal[2]))
    dropped = magnitudes.index(max(magnitudes))
    kept = tuple(axis for axis in range(3) if axis != dropped)
    target = (point[kept[0]], point[kept[1]])
    projected = tuple(
        tuple((corner[kept[0]], corner[kept[1]]) for corner in loop) for loop in loops
    )
    for loop in projected:
        for idx in range(len(loop)):
            if on_segment(target, (loop[idx], loop[(idx + 1) % len(loop)])):
                return False
    return sum(inside_loop(target, loop) for loop in projected) % 2 == 1


def _point_on_segment3(point: _Vec3, first: _Vec3, last: _Vec3, /) -> bool:
    direction = _sub3(last, first)
    offset = _sub3(point, first)
    if _cross3(offset, direction) != (Fraction(0), Fraction(0), Fraction(0)):
        return False
    along = _dot3(offset, direction)
    return Fraction(0) <= along <= _dot3(direction, direction)


def _segments_touch3(a: _Vec3, b: _Vec3, c: _Vec3, d: _Vec3, /) -> bool:
    along = _sub3(b, a)
    across = _sub3(d, c)
    offset = _sub3(a, c)
    cross = _cross3(along, across)
    if _dot3(offset, cross) != 0:
        return False
    aa = _dot3(along, along)
    ab = _dot3(along, across)
    bb = _dot3(across, across)
    det = aa * bb - ab * ab
    if det != 0:
        ao = _dot3(along, offset)
        bo = _dot3(across, offset)
        s = ab * bo - bb * ao
        t = aa * bo - ab * ao
        if 0 <= s <= det and 0 <= t <= det:
            return True
    return (
        _point_on_segment3(a, c, d)
        or _point_on_segment3(b, c, d)
        or _point_on_segment3(c, a, b)
        or _point_on_segment3(d, a, b)
    )


def _check_global_clearance(
    vertices: tuple[_Vec3, ...],
    edges: tuple[tuple[int, int], ...],
    face_vertex_loops: tuple[tuple[tuple[int, ...], ...], ...],
    planes: tuple[_Plane, ...],
    /,
) -> str | None:
    """Return refusal detail if any non-incident vertices, edges, or faces touch or pierce."""
    face_vertex_sets = tuple(
        frozenset(vertex for loop in loops for vertex in loop)
        for loops in face_vertex_loops
    )
    face_edge_keys = tuple(
        frozenset(
            (
                min(loop[i], loop[(i + 1) % len(loop)]),
                max(loop[i], loop[(i + 1) % len(loop)]),
            )
            for loop in loops
            for i in range(len(loop))
        )
        for loops in face_vertex_loops
    )
    face_boxes = tuple(
        _box3(tuple(vertices[v] for v in sorted(vset))) for vset in face_vertex_sets
    )
    edge_boxes = tuple(_box3((vertices[a], vertices[b])) for a, b in edges)
    face_loops3 = tuple(
        tuple(tuple(vertices[v] for v in loop) for loop in loops)
        for loops in face_vertex_loops
    )
    for face_idx, (normal, height) in enumerate(planes):
        loops3 = face_loops3[face_idx]
        for v_idx, point in enumerate(vertices):
            if v_idx in face_vertex_sets[face_idx]:
                continue
            if not _boxes_overlap3(_box3((point,)), face_boxes[face_idx]):
                continue
            if _dot3(normal, point) == height and _closed_face_contains3(
                normal, loops3, point
            ):
                return f"over-draft collapse: vertex {v_idx} contacts non-incident face {face_idx}"
        for edge_idx, (u, v) in enumerate(edges):
            key = (u, v) if u < v else (v, u)
            if key in face_edge_keys[face_idx]:
                continue
            if not _boxes_overlap3(edge_boxes[edge_idx], face_boxes[face_idx]):
                continue
            du = _dot3(normal, vertices[u]) - height
            dv = _dot3(normal, vertices[v]) - height
            if (du < 0 and dv > 0) or (du > 0 and dv < 0):
                t = du / (du - dv)
                hit = _add3(vertices[u], _scale3(t, _sub3(vertices[v], vertices[u])))
                if _closed_face_contains3(normal, loops3, hit):
                    return (
                        f"over-draft collapse: edge {edge_idx} pierces non-incident "
                        f"face {face_idx}"
                    )
            elif du == 0 and dv == 0:
                mid = _scale3(Fraction(1, 2), _add3(vertices[u], vertices[v]))
                if _strict_face_contains3(normal, loops3, mid) or (
                    u not in face_vertex_sets[face_idx]
                    and v not in face_vertex_sets[face_idx]
                    and _closed_face_contains3(normal, loops3, mid)
                ):
                    return (
                        f"over-draft collapse: coplanar edge {edge_idx} penetrates "
                        f"non-incident face {face_idx}"
                    )
    for first_e, second_e in combinations(range(len(edges)), 2):
        a, b = edges[first_e]
        c, d = edges[second_e]
        if a in (c, d) or b in (c, d):
            continue
        if _boxes_overlap3(
            edge_boxes[first_e], edge_boxes[second_e]
        ) and _segments_touch3(vertices[a], vertices[b], vertices[c], vertices[d]):
            return f"over-draft collapse: edges {first_e} and {second_e} intersect"
    return None


# ---------------------------------------------------------------------------
# Planar side-wall drafting (uniform neutral plane, stepped parting, linear curve)


def _is_single_unplaced_solid(model: BRepModel, /) -> bool:
    geometry = model.geometry
    assembly = geometry.assembly_graph
    return (
        geometry.topology.num_solids == 1
        and geometry.solid_shells == ((0,),)
        and len(geometry.shell_faces) == 1
        and assembly.solid_count == 1
        and not assembly.definitions
        and len(assembly.roots) == 1
        and assembly.roots[0].solid_index == 0
        and assembly.roots[0].placement == BRepAffinePlacement.identity()
    )


def _is_affine_edge_curve(curve: AbstractCurve, /) -> bool:
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        return True
    if isinstance(curve, BSplineCurve) and curve.degree == 1:
        weights = np.asarray(curve.weights, dtype=np.float64)
        return np.asarray(curve.control_points).shape == (2, 3) and float(
            weights[0]
        ) == float(weights[1])
    return False


def _tilt_plane_about_hinge(
    source_normal_unit: np.ndarray,
    pull_unit: np.ndarray,
    hinge_point: _Vec3,
    hinge_dir_unit: np.ndarray,
    draft_angle: float,
    face_index: int,
    /,
) -> tuple[_Vec3, Fraction, np.ndarray] | str:
    """Compute tilted outward plane containing hinge line with exact draft_angle to pull."""
    d_perp = pull_unit - float(binary64_dot(pull_unit, hinge_dir_unit)) * hinge_dir_unit
    s = float(binary64_norm(d_perp))
    sin_alpha = math.sin(draft_angle)
    if s <= 1.0e-12 or sin_alpha >= s - 1.0e-12:
        return (
            f"draft angle {draft_angle:.6g} rad exceeds maximum achievable angle along "
            f"hinge line of face {face_index}"
        )
    e1 = d_perp / s
    e2 = np.cross(hinge_dir_unit, e1)
    e2_norm = float(binary64_norm(e2))
    if e2_norm <= 1.0e-12:
        return f"degenerate hinge frame on face {face_index}"
    e2 = e2 / e2_norm
    if float(binary64_dot(e2, source_normal_unit)) < 0.0:
        e2 = -e2
    sin_ratio = sin_alpha / s
    cos_ratio = math.sqrt(max(0.0, 1.0 - sin_ratio * sin_ratio))
    n_new = sin_ratio * e1 + cos_ratio * e2
    n_new = n_new / float(binary64_norm(n_new))
    n_exact = _vec3_from_f64(n_new)
    h_exact = _dot3(n_exact, hinge_point)
    return n_exact, h_exact, n_new


def _extract_linear_neutral_curve(
    curve: AbstractCurve, /
) -> tuple[_Vec3, np.ndarray] | None:
    affine = _affine_curve_coefficients(curve, (Fraction(0), Fraction(0), Fraction(0)))
    if affine is None:
        return None
    origin, direction = affine
    if any(not isinstance(value, Fraction) for value in (*origin, *direction)):
        return None
    origin_f = (
        cast(Fraction, origin[0]),
        cast(Fraction, origin[1]),
        cast(Fraction, origin[2]),
    )
    dir_f = (
        cast(Fraction, direction[0]),
        cast(Fraction, direction[1]),
        cast(Fraction, direction[2]),
    )
    dir_np = _vec3_to_f64(dir_f)
    norm_d = float(binary64_norm(dir_np))
    if norm_d <= 0.0:
        return None
    return origin_f, dir_np / norm_d


def _source_planar_data(
    model: BRepModel, /
) -> (
    tuple[
        tuple[PlanePatch, ...],
        tuple[_Vec3, ...],
        tuple[_Plane, ...],
        tuple[np.ndarray, ...],
        np.ndarray,
    ]
    | None
):
    geometry = model.geometry
    carriers: list[PlanePatch] = []
    for patch in model.patches:
        plane = planar_carrier(patch)
        if plane is None:
            return None
        carriers.append(plane)
    for edge_idx, curve_index in enumerate(geometry.edge_curves):
        if curve_index < 0 or not _is_affine_edge_curve(geometry.curves[curve_index]):
            return None
    vertices = tuple(
        exact
        if exact is not None
        else _vec3_from_f64(np.asarray(point, dtype=np.float64))
        for exact, point in zip(
            geometry.vertex_exact_points,
            np.asarray(geometry.vertex_points, dtype=np.float64),
            strict=True,
        )
    )
    mat_orient = _material_orientations(model)
    planes: list[_Plane] = []
    unit_normals: list[np.ndarray] = []
    for face_idx, patch in enumerate(carriers):
        sign = int(mat_orient[face_idx])
        first_ax = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        second_ax = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        origin = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        raw_n = _scale3(Fraction(sign), _cross3(first_ax, second_ax))
        n_np = _vec3_to_f64(raw_n)
        n_len = float(binary64_norm(n_np))
        if n_len <= 0.0:
            return None
        planes.append((raw_n, _dot3(raw_n, origin)))
        unit_normals.append(n_np / n_len)
    return tuple(carriers), vertices, tuple(planes), tuple(unit_normals), mat_orient


@dataclass(frozen=True, slots=True)
class _PlanarTopologyState:
    num_vertices: int
    edges: tuple[tuple[int, int], ...]
    face_coedges: tuple[tuple[tuple[tuple[int, int], ...], ...], ...]
    planes: tuple[_Plane, ...]
    unit_normals: tuple[np.ndarray, ...]
    is_drafted: tuple[bool, ...]
    source_face_for_target: tuple[int | None, ...]
    source_edge_for_target: tuple[int | None, ...]
    source_vertex_for_target: tuple[int | None, ...]
    face_tags: tuple[str, ...]


def _plane_signed_offset(plane: _Plane, /) -> float:
    normal_np = _vec3_to_f64(plane[0])
    return float(plane[1]) / float(binary64_norm(normal_np))


def _find_step_edges(
    model: BRepModel,
    draft_set: frozenset[int],
    new_planes: Sequence[_Plane],
    new_unit_normals: Sequence[np.ndarray],
    /,
) -> list[tuple[int, int, int]]:
    step_edges: list[tuple[int, int, int]] = []
    for edge_idx, incident_faces in enumerate(model.geometry.topology.edge_faces):
        if len(incident_faces) != 2:
            continue
        f_a, f_b = incident_faces[0], incident_faces[1]
        if f_a not in draft_set or f_b not in draft_set:
            continue
        cross_n = np.cross(new_unit_normals[f_a], new_unit_normals[f_b])
        if float(binary64_norm(cross_n)) > _COLLINEAR_TOLERANCE:
            continue
        if (
            abs(
                _plane_signed_offset(new_planes[f_a])
                - _plane_signed_offset(new_planes[f_b])
            )
            > 1.0e-12
        ):
            step_edges.append((edge_idx, f_a, f_b))
    return step_edges


def _insert_cap_step_edge(
    cap_loops: list[list[tuple[int, int]]],
    edge_list: list[tuple[int, int]],
    cap_e: int,
    v_out: int,
    v_in: int,
    /,
) -> bool:
    for loop in cap_loops:
        for pos in range(len(loop)):
            e_cur, s_cur = loop[pos]
            e_nxt, s_nxt = loop[(pos + 1) % len(loop)]
            cur_end = edge_list[e_cur][1 if s_cur == 1 else 0]
            nxt_start = edge_list[e_nxt][0 if s_nxt == 1 else 1]
            if cur_end == v_out and nxt_start == v_in:
                loop.insert(pos + 1, (cap_e, 1))
                return True
            if cur_end == v_in and nxt_start == v_out:
                loop.insert(pos + 1, (cap_e, -1))
                return True
    return False


def _apply_step_transition(
    edge_idx: int,
    f_a: int,
    f_b: int,
    src_vertices: tuple[_Vec3, ...],
    mat_orient: np.ndarray,
    pull_unit: np.ndarray,
    draft_angle: float,
    face_loops: list[list[list[tuple[int, int]]]],
    edge_list: list[tuple[int, int]],
    new_planes: list[_Plane],
    new_unit_normals: list[np.ndarray],
    is_drafted: list[bool],
    source_face_for_target: list[int | None],
    source_edge_for_target: list[int | None],
    source_vertex_for_target: list[int | None],
    face_tags: list[str],
    num_vertices: int,
    /,
) -> int | str:
    """Split one stepped coplanar seam into an exact drafted step-transition face."""
    v0, v1 = edge_list[edge_idx]
    n_a = new_unit_normals[f_a]
    f_out, f_in = (
        (f_a, f_b)
        if _plane_signed_offset(new_planes[f_a]) > _plane_signed_offset(new_planes[f_b])
        else (f_b, f_a)
    )
    in_verts = {
        v
        for loop in face_loops[f_in]
        for e_i, _ in loop
        for v in edge_list[e_i]
        if v < len(src_vertices) and v not in (v0, v1)
    }
    if not in_verts:
        return f"stepped parting edge {edge_idx} lacks an interior vertex on face {f_in}"
    v_mid = _scale3(Fraction(1, 2), _add3(src_vertices[v0], src_vertices[v1]))
    sample = _vec3_to_f64(_sub3(src_vertices[min(in_verts)], v_mid))
    tangent_raw = np.cross(pull_unit, n_a)
    t_norm = float(binary64_norm(tangent_raw))
    if t_norm <= 1.0e-12:
        return f"degenerate stepped transition tangent on edge {edge_idx}"
    t_step = tangent_raw / t_norm
    if float(binary64_dot(t_step, sample)) < 0.0:
        t_step = -t_step
    n_step_f64 = math.cos(draft_angle) * t_step + math.sin(draft_angle) * pull_unit
    n_step_f64 = n_step_f64 / float(binary64_norm(n_step_f64))
    n_step_exact = _vec3_from_f64(n_step_f64)
    h_step_exact = _dot3(n_step_exact, v_mid)

    caps_by_end: list[int] = []
    for end_v in (v0, v1):
        other_faces = [
            f_i
            for f_i in range(len(face_loops))
            if f_i not in (f_out, f_in)
            and any(
                end_v in edge_list[e_i] for loop in face_loops[f_i] for e_i, _ in loop
            )
        ]
        if len(other_faces) != 1:
            return (
                f"stepped parting vertex {end_v} requires a unique cap face; "
                f"found {len(other_faces)}"
            )
        caps_by_end.append(other_faces[0])
    cap0, cap1 = caps_by_end[0], caps_by_end[1]

    v0_out, v1_out = v0, v1
    v0_in, v1_in = num_vertices, num_vertices + 1
    num_vertices += 2
    source_vertex_for_target.extend((None, None))

    e_out = edge_idx
    e_in, e_cap0, e_cap1 = len(edge_list), len(edge_list) + 1, len(edge_list) + 2
    edge_list.extend(((v0_in, v1_in), (v0_out, v0_in), (v1_out, v1_in)))
    source_edge_for_target.extend((None, None, None))

    in_edges = {e_i for loop in face_loops[f_in] for e_i, _ in loop if e_i != e_out}
    for e_i in in_edges:
        a, b = edge_list[e_i]
        edge_list[e_i] = (
            v0_in if a == v0 else v1_in if a == v1 else a,
            v0_in if b == v0 else v1_in if b == v1 else b,
        )

    sense_on_out = 0
    for loop in face_loops[f_out]:
        for e_i, s_i in loop:
            if e_i == e_out:
                sense_on_out = s_i
    for loop in face_loops[f_in]:
        for pos, (e_i, s_i) in enumerate(loop):
            if e_i == e_out:
                loop[pos] = (e_in, s_i)
    if sense_on_out == 0:
        return f"stepped parting edge {edge_idx} missing from face {f_out}"

    if not _insert_cap_step_edge(face_loops[cap0], edge_list, e_cap0, v0_out, v0_in):
        return f"failed to insert step cap edge on face {cap0}"
    if not _insert_cap_step_edge(face_loops[cap1], edge_list, e_cap1, v1_out, v1_in):
        return f"failed to insert step cap edge on face {cap1}"

    step_e_out_sense = -sense_on_out * int(mat_orient[f_out])
    step_loop = (
        [(e_out, 1), (e_cap1, 1), (e_in, -1), (e_cap0, -1)]
        if step_e_out_sense == 1
        else [(e_out, -1), (e_cap0, 1), (e_in, 1), (e_cap1, -1)]
    )
    face_loops.append([step_loop])
    new_planes.append((n_step_exact, h_step_exact))
    new_unit_normals.append(n_step_f64)
    is_drafted.append(True)
    source_face_for_target.append(None)
    face_tags.append("draft-step")
    return num_vertices


def _insert_step_transition_faces(
    model: BRepModel,
    src_vertices: tuple[_Vec3, ...],
    new_planes: list[_Plane],
    new_unit_normals: list[np.ndarray],
    draft_face_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    /,
) -> _PlanarTopologyState | str:
    """Build planar topology, inserting drafted step-transition faces where coplanar
    adjacent drafted faces have distinct parting levels."""
    geometry = model.geometry
    num_src_faces = len(model.patches)
    draft_set = frozenset(draft_face_indices)
    pull_unit = np.asarray(spec.pull_direction, dtype=np.float64)

    face_loops: list[list[list[tuple[int, int]]]] = [
        [
            [(geometry.coedge_edges[ce], geometry.coedge_senses[ce]) for ce in loop]
            for loop in loops
        ]
        for loops in geometry.face_loops
    ]
    edge_list: list[tuple[int, int]] = list(geometry.edge_vertices)
    source_edge_for_target: list[int | None] = list(range(len(edge_list)))
    source_vertex_for_target: list[int | None] = list(range(len(src_vertices)))
    source_face_for_target: list[int | None] = list(range(num_src_faces))
    is_drafted: list[bool] = [idx in draft_set for idx in range(num_src_faces)]
    face_tags: list[str] = list(model.physical_tags)
    num_vertices = len(src_vertices)

    step_edges = _find_step_edges(model, draft_set, new_planes, new_unit_normals)
    if step_edges:
        mat_orient = _material_orientations(model)
        for edge_idx, f_a, f_b in step_edges:
            updated = _apply_step_transition(
                edge_idx,
                f_a,
                f_b,
                src_vertices,
                mat_orient,
                pull_unit,
                spec.draft_angle,
                face_loops,
                edge_list,
                new_planes,
                new_unit_normals,
                is_drafted,
                source_face_for_target,
                source_edge_for_target,
                source_vertex_for_target,
                face_tags,
                num_vertices,
            )
            if isinstance(updated, str):
                return updated
            num_vertices = updated

    return _PlanarTopologyState(
        num_vertices=num_vertices,
        edges=tuple(edge_list),
        face_coedges=tuple(tuple(tuple(loop) for loop in loops) for loops in face_loops),
        planes=tuple(new_planes),
        unit_normals=tuple(new_unit_normals),
        is_drafted=tuple(is_drafted),
        source_face_for_target=tuple(source_face_for_target),
        source_edge_for_target=tuple(source_edge_for_target),
        source_vertex_for_target=tuple(source_vertex_for_target),
        face_tags=tuple(face_tags),
    )


def _solve_planar_vertices(state: _PlanarTopologyState, /) -> tuple[_Vec3, ...] | str:
    incident: list[set[int]] = [set() for _ in range(state.num_vertices)]
    for face_idx, loops in enumerate(state.face_coedges):
        for loop in loops:
            for edge_idx, _ in loop:
                for v_idx in state.edges[edge_idx]:
                    incident[v_idx].add(face_idx)
    solved: list[_Vec3] = []
    for v_idx, faces in enumerate(incident):
        if len(faces) < 3:
            return f"vertex {v_idx} has fewer than 3 incident planes"
        ordered = sorted(faces)
        point: _Vec3 | None = None
        for f0, f1, f2 in combinations(ordered, 3):
            candidate = _solve3_exact(
                (state.planes[f0][0], state.planes[f1][0], state.planes[f2][0]),
                (state.planes[f0][1], state.planes[f1][1], state.planes[f2][1]),
            )
            if candidate is not None:
                point = candidate
                break
        if point is None:
            return f"over-draft collapse: incident planes at vertex {v_idx} are linearly dependent"
        for face_idx in ordered:
            n_f, h_f = state.planes[face_idx]
            if _dot3(n_f, point) != h_f:
                return f"non-simple vertex {v_idx} splits under draft (plane {face_idx} disagrees)"
        solved.append(point)
    return tuple(solved)


@dataclass(frozen=True, slots=True)
class _RefusalReason:
    status: DraftRefusalStatus
    reason: str


def _compute_drafted_planes(
    src_planes: tuple[_Plane, ...],
    src_unit_normals: tuple[np.ndarray, ...],
    draft_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    /,
) -> tuple[list[_Plane], list[np.ndarray]] | _RefusalReason:
    """Tilt every selected planar face about its exact neutral hinge line."""
    pull_unit = np.asarray(spec.pull_direction, dtype=np.float64)
    new_planes: list[_Plane] = list(src_planes)
    new_unit_normals: list[np.ndarray] = list(src_unit_normals)
    linear_curve = (
        None
        if spec.neutral_curve is None
        else _extract_linear_neutral_curve(spec.neutral_curve)
    )
    for pos, face_idx in enumerate(draft_indices):
        n_unit = src_unit_normals[face_idx]
        if float(binary64_norm(np.cross(n_unit, pull_unit))) <= _COLLINEAR_TOLERANCE:
            return _RefusalReason(
                "unsupported",
                f"requested face {face_idx} is perpendicular to pull_direction "
                "(cap/pull face cannot be drafted)",
            )
        if spec.neutral_curve is not None:
            if linear_curve is None:
                return _RefusalReason(
                    "unsupported",
                    "non-linear neutral_curve must be dispatched to curved draft",
                )
            hinge_pt, hinge_dir = linear_curve
            n_f, h_f = src_planes[face_idx]
            plane_scale = float(binary64_norm(_vec3_to_f64(n_f)))
            dist = abs(float(_dot3(n_f, hinge_pt) - h_f)) / plane_scale
            if abs(float(binary64_dot(n_unit, hinge_dir))) > 1.0e-7 or dist > 1.0e-7:
                return _RefusalReason(
                    "unsupported",
                    f"linear neutral_curve does not lie on drafted face {face_idx}",
                )
        else:
            neutral_plane = (
                spec.neutral
                if isinstance(spec.neutral, DraftNeutralPlane)
                else spec.neutral.planes[spec.neutral.face_plane_indices[pos]]
            )
            u_n, p_n = neutral_plane.normal_exact, neutral_plane.origin_exact
            n_f, h_f = src_planes[face_idx]
            l_exact = _cross3(n_f, u_n)
            l_np = _vec3_to_f64(l_exact)
            l_norm = float(binary64_norm(l_np))
            if l_exact == (Fraction(0), Fraction(0), Fraction(0)) or l_norm <= 1.0e-12:
                return _RefusalReason(
                    "unsupported",
                    f"requested face {face_idx} is parallel to its neutral plane",
                )
            hinge_dir = l_np / l_norm
            solved_hinge = _solve3_exact(
                (n_f, u_n, l_exact),
                (h_f, _dot3(u_n, p_n), _dot3(l_exact, p_n)),
            )
            if solved_hinge is None:
                return _RefusalReason(
                    "unresolved", f"failed to solve exact hinge line on face {face_idx}"
                )
            hinge_pt = solved_hinge
        tilted = _tilt_plane_about_hinge(
            n_unit, pull_unit, hinge_pt, hinge_dir, spec.draft_angle, face_idx
        )
        if isinstance(tilted, str):
            return _RefusalReason("unresolved", tilted)
        new_planes[face_idx] = (tilted[0], tilted[1])
        new_unit_normals[face_idx] = tilted[2]
    return new_planes, new_unit_normals


def _validate_planar_edges(
    model: BRepModel,
    state: _PlanarTopologyState,
    src_vertices: tuple[_Vec3, ...],
    src_unit_normals: tuple[np.ndarray, ...],
    vertices: tuple[_Vec3, ...],
    draft_angle: float,
    /,
) -> str | None:
    geometry = model.geometry
    for edge_idx, (v0, v1) in enumerate(state.edges):
        if vertices[v0] == vertices[v1]:
            return f"over-draft collapse: edge {edge_idx} vanishes at draft_angle={draft_angle:.6g}"
        src_edge = state.source_edge_for_target[edge_idx]
        if src_edge is None:
            continue
        sv0, sv1 = geometry.edge_vertices[src_edge]
        old_dir = _sub3(src_vertices[sv1], src_vertices[sv0])
        new_dir = _sub3(vertices[v1], vertices[v0])
        inc_faces = geometry.topology.edge_faces[src_edge]
        if len(inc_faces) == 2:
            fa, fb = inc_faces[0], inc_faces[1]
            old_cross = np.cross(src_unit_normals[fa], src_unit_normals[fb])
            new_cross = np.cross(state.unit_normals[fa], state.unit_normals[fb])
            if (
                float(binary64_dot(old_cross, new_cross)) > 0.0
                and _dot3(old_dir, new_dir) <= 0
            ):
                return (
                    f"over-draft collapse: edge {edge_idx} reverses direction "
                    "(cap or adjacent wall collapsed)"
                )
    return None


def _stage_planar_faces(
    model: BRepModel,
    carriers: tuple[PlanePatch, ...],
    src_vertices: tuple[_Vec3, ...],
    state: _PlanarTopologyState,
    vertices: tuple[_Vec3, ...],
    /,
) -> (
    tuple[
        list[tuple[tuple[int, ...], ...]],
        list[PlanePatch],
        list[int],
        list[dict[int, _Vec2]],
    ]
    | str
):
    geometry = model.geometry
    face_vertex_loops: list[tuple[tuple[int, ...], ...]] = []
    staged_patches: list[PlanePatch] = []
    staged_orientations: list[int] = []
    staged_uvs: list[dict[int, _Vec2]] = []
    mat_orients = _material_orientations(model)

    for face_idx, loops in enumerate(state.face_coedges):
        src_face = state.source_face_for_target[face_idx]
        v_loops = tuple(
            tuple(state.edges[e_i][0 if s_i == 1 else 1] for e_i, s_i in loop)
            for loop in loops
        )
        face_vertex_loops.append(v_loops)
        anchor_v = v_loops[0][0]
        if src_face is not None and not state.is_drafted[face_idx]:
            src_patch = carriers[src_face]
            patch = PlanePatch(
                src_patch.origin, src_patch.first_axis, src_patch.second_axis
            )
            orient = int(mat_orients[src_face])
            origin_ex = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
            e1_ex = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
            e2_ex = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        else:
            origin_f64 = _vec3_to_f64(vertices[anchor_v])
            orient = int(mat_orients[src_face]) if src_face is not None else 1
            e1_f64, e2_f64 = _orthonormal_frame(orient * state.unit_normals[face_idx])
            patch = PlanePatch(origin_f64, e1_f64, e2_f64)
            origin_ex = _vec3_from_f64(origin_f64)
            e1_ex = _vec3_from_f64(e1_f64)
            e2_ex = _vec3_from_f64(e2_f64)

        uv_map: dict[int, _Vec2] = {}
        for v_loop in v_loops:
            for v_i in v_loop:
                if v_i not in uv_map:
                    uv = _project_uv_exact(origin_ex, e1_ex, e2_ex, vertices[v_i])
                    if uv is None:
                        return f"degenerate plane parameterization on face {face_idx}"
                    uv_map[v_i] = uv

        if src_face is not None and not state.is_drafted[face_idx]:
            expected_signs: list[int] = []
            for loop in geometry.face_loops[src_face]:
                src_uvs: list[_Vec2] = []
                for ce in loop:
                    e_src = geometry.coedge_edges[ce]
                    s_src = geometry.coedge_senses[ce]
                    v_src = geometry.edge_vertices[e_src][0 if s_src == 1 else 1]
                    uv_src = _project_uv_exact(
                        origin_ex, e1_ex, e2_ex, src_vertices[v_src]
                    )
                    if uv_src is None:
                        return f"failed to verify source orientation on face {src_face}"
                    src_uvs.append(uv_src)
                expected_signs.append(1 if _signed_area2(tuple(src_uvs)) > 0 else -1)
        else:
            expected_signs = [1] + [-1] * (len(v_loops) - 1)

        uv_loops = tuple(tuple(uv_map[v_i] for v_i in v_loop) for v_loop in v_loops)
        if not _loops_valid2(uv_loops, tuple(expected_signs)):
            return f"over-draft collapse: face {face_idx} trim loop is self-intersecting or inverted"
        staged_patches.append(patch)
        staged_orientations.append(orient)
        staged_uvs.append(uv_map)
    return face_vertex_loops, staged_patches, staged_orientations, staged_uvs


def _assemble_planar_brep(
    model: BRepModel,
    state: _PlanarTopologyState,
    vertices: tuple[_Vec3, ...],
    staged_patches: list[PlanePatch],
    staged_orientations: list[int],
    staged_uvs: list[dict[int, _Vec2]],
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepModel | str:
    geometry = model.geometry
    builder = _Builder()
    for point in vertices:
        builder.vertex(_vec3_to_f64(point), exact_point=point)
    for v0, v1 in state.edges:
        builder.edge(ExactLineCurve(vertices[v0], vertices[v1]), 0.0, 1.0, v0, v1)

    for face_idx, loops in enumerate(state.face_coedges):
        uv_map = staged_uvs[face_idx]
        coedge_loops: list[list[int]] = []
        uv_ex_samples: list[_Vec2] = []
        for loop in loops:
            ce_loop: list[int] = []
            for e_i, s_i in loop:
                v_start, v_end = state.edges[e_i]
                uv0, uv1 = uv_map[v_start], uv_map[v_end]
                du_ex = (uv1[0] - uv0[0], uv1[1] - uv0[1])
                u0, v0 = float(uv0[0]), float(uv0[1])
                du, dv = float(du_ex[0]), float(du_ex[1])
                pcurve = LineCurve(
                    (u0, v0),
                    (du, dv),
                    origin_exact=uv0,
                    direction_exact=du_ex,
                )
                ce_loop.append(builder.coedge(e_i, s_i, pcurve))
                uv_ex_samples.append(uv0)
                uv_ex_samples.append(uv1)
            coedge_loops.append(ce_loop)
        bounds = np.asarray(
            (
                (
                    min(fraction_down(pt[0]) for pt in uv_ex_samples),
                    min(fraction_down(pt[1]) for pt in uv_ex_samples),
                ),
                (
                    max(fraction_up(pt[0]) for pt in uv_ex_samples),
                    max(fraction_up(pt[1]) for pt in uv_ex_samples),
                ),
            ),
            dtype=np.float64,
        )
        if np.any(bounds[1] <= bounds[0]):
            return f"over-draft collapse: face {face_idx} parameter bounds vanished"
        builder.face(
            staged_patches[face_idx],
            bounds,
            staged_orientations[face_idx],
            state.face_tags[face_idx],
            coedge_loops,
        )

    endpoint_gaps = publish_endpoint_rounding(builder)
    provisional_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True,
        assembly_graph=geometry.assembly_graph,
        edge_vertex_gap_bounds=endpoint_gaps,
    )
    try:
        face_gaps = _certify_edge_face_gap_bounds(
            provisional_geom,
            prov_patches,
            parameter_bounds=prov_bounds,
            exact_unsupported=True,
        )
    except ValueError as error:
        return f"exact source face-gap certification failed: {error}"
    if face_gaps is None:
        return "exact source face-gap certification unavailable"
    published_face_gaps = face_gaps if any(g > 0.0 for g in face_gaps) else None
    result_geom, patches, bounds, orientations, tags, trims = builder.geometry(
        solid=True,
        assembly_graph=geometry.assembly_graph,
        edge_vertex_gap_bounds=endpoint_gaps,
        edge_face_gap_bounds=published_face_gaps,
    )
    return assemble_brep_model(
        result_geom,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )


def _draft_planar_solid(
    model: BRepModel,
    requested_faces: tuple[BRepEntityId, ...],
    draft_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDraftResult:
    """Exact analytic planar side-wall drafting with rational 3-plane vertex solves."""
    data = _source_planar_data(model)
    if data is None:
        return _refusal(
            "unsupported",
            "planar draft requires a closed solid with planar faces and affine edges",
            model,
            requested_faces,
        )
    carriers, src_vertices, src_planes, src_unit_normals, _ = data

    tilted_planes = _compute_drafted_planes(
        src_planes, src_unit_normals, draft_indices, spec
    )
    if isinstance(tilted_planes, _RefusalReason):
        return _refusal(
            tilted_planes.status, tilted_planes.reason, model, requested_faces
        )
    new_planes, new_unit_normals = tilted_planes

    state = _insert_step_transition_faces(
        model, src_vertices, new_planes, new_unit_normals, draft_indices, spec
    )
    if isinstance(state, str):
        return _refusal("unresolved", state, model, requested_faces)

    vertices = _solve_planar_vertices(state)
    if isinstance(vertices, str):
        return _refusal("unresolved", vertices, model, requested_faces)

    edge_error = _validate_planar_edges(
        model, state, src_vertices, src_unit_normals, vertices, spec.draft_angle
    )
    if edge_error is not None:
        return _refusal("unresolved", edge_error, model, requested_faces)

    staged = _stage_planar_faces(model, carriers, src_vertices, state, vertices)
    if isinstance(staged, str):
        return _refusal("unresolved", staged, model, requested_faces)
    face_vertex_loops, staged_patches, staged_orientations, staged_uvs = staged

    clearance_error = _check_global_clearance(
        vertices, state.edges, tuple(face_vertex_loops), state.planes
    )
    if clearance_error is not None:
        return _refusal("unresolved", clearance_error, model, requested_faces)

    drafted_model = _assemble_planar_brep(
        model,
        state,
        vertices,
        staged_patches,
        staged_orientations,
        staged_uvs,
        tessellation=tessellation,
        source_id=source_id,
    )
    if isinstance(drafted_model, str):
        return _refusal("unresolved", drafted_model, model, requested_faces)

    images: dict[str, dict[int, int]] = {
        "solid": {0: 0},
        "face": {
            src_f: tgt_f
            for tgt_f, src_f in enumerate(state.source_face_for_target)
            if src_f is not None
        },
        "edge": {
            src_e: tgt_e
            for tgt_e, src_e in enumerate(state.source_edge_for_target)
            if src_e is not None
        },
        "vertex": {
            src_v: tgt_v
            for tgt_v, src_v in enumerate(state.source_vertex_for_target)
            if src_v is not None
        },
    }
    target_drafted = tuple(idx for idx, flag in enumerate(state.is_drafted) if flag)
    return _certify_draft_model(
        model, drafted_model, requested_faces, target_drafted, spec, images
    )


# ---------------------------------------------------------------------------
# Cylindrical / conical analytic wall drafting


@dataclass(frozen=True, slots=True)
class _CylinderSolidInfo:
    wall_face: int
    bottom_cap_face: int
    top_cap_face: int
    axis_origin: np.ndarray
    axis_unit: np.ndarray
    z_bottom: float
    z_top: float
    r_bottom: float
    r_top: float
    uses_plane_caps: bool
    first_axis_hint: np.ndarray | None


def _exact_scalar_float(value: ExactScalar, /) -> float:
    return float(value)


@dataclass(frozen=True, slots=True)
class _CylinderWallFace:
    face_index: int
    origin: np.ndarray
    axis: np.ndarray
    first_hint: np.ndarray
    r_at_z: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _CylinderCapFace:
    face_index: int
    height: float
    is_plane: bool


def _classify_cylinder_face(
    face_idx: int,
    patch: object,
    bounds: np.ndarray,
    pull_unit: np.ndarray,
    /,
) -> _CylinderWallFace | _CylinderCapFace | None:
    if isinstance(patch, CylinderPatch):
        raw_axis = np.asarray(patch.axis, dtype=np.float64)
        axis_len = float(binary64_norm(raw_axis))
        if axis_len <= 0.0:
            return None
        r = float(np.asarray(patch.radius, dtype=np.float64))
        return _CylinderWallFace(
            face_index=face_idx,
            origin=np.asarray(patch.origin, dtype=np.float64),
            axis=raw_axis / axis_len,
            first_hint=np.asarray(patch.first_axis, dtype=np.float64),
            r_at_z=(float(bounds[0, 1]) * axis_len, r, float(bounds[1, 1]) * axis_len, r),
        )
    if isinstance(patch, ConePatch):
        raw_axis = np.asarray(patch.axis, dtype=np.float64)
        axis_len = float(binary64_norm(raw_axis))
        if axis_len <= 0.0:
            return None
        r_ref = float(np.asarray(patch.reference_radius, dtype=np.float64))
        semi = float(np.asarray(patch.semi_angle, dtype=np.float64))
        v0, v1 = float(bounds[0, 1]), float(bounds[1, 1])
        return _CylinderWallFace(
            face_index=face_idx,
            origin=np.asarray(patch.origin, dtype=np.float64),
            axis=raw_axis / axis_len,
            first_hint=np.asarray(patch.first_axis, dtype=np.float64),
            r_at_z=(
                v0 * axis_len,
                r_ref + v0 * math.tan(semi),
                v1 * axis_len,
                r_ref + v1 * math.tan(semi),
            ),
        )
    if isinstance(patch, PlanePatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        normal = np.cross(
            np.asarray(patch.first_axis, dtype=np.float64),
            np.asarray(patch.second_axis, dtype=np.float64),
        )
        n_len = float(binary64_norm(normal))
        if n_len <= 0.0:
            return None
        if float(binary64_norm(np.cross(normal / n_len, pull_unit))) > _AXIS_TOLERANCE:
            return None
        return _CylinderCapFace(
            face_index=face_idx,
            height=float(binary64_dot(origin, pull_unit)),
            is_plane=True,
        )
    if isinstance(patch, RevolutionSurface):
        witness = patch.exact_quadric_witness((float(bounds[0, 1]), float(bounds[1, 1])))
        if witness is None:
            return None
        axis_w = np.asarray(
            tuple(_exact_scalar_float(v) for v in witness.axis_exact), dtype=np.float64
        )
        origin_w = np.asarray(
            tuple(_exact_scalar_float(v) for v in witness.origin_exact or ()),
            dtype=np.float64,
        )
        if witness.family == "plane":
            if float(binary64_norm(np.cross(axis_w, pull_unit))) > _AXIS_TOLERANCE:
                return None
            axial_off = _exact_scalar_float(witness.axial_origin_exact or Fraction(0))
            cap_pt = origin_w + axial_off * axis_w
            return _CylinderCapFace(
                face_index=face_idx,
                height=float(binary64_dot(cap_pt, pull_unit)),
                is_plane=False,
            )
        if witness.family in ("cylinder", "cone"):
            t0, t1 = float(bounds[0, 1]), float(bounds[1, 1])
            r0_w = _exact_scalar_float(witness.radial_origin_exact or Fraction(0))
            dr_w = _exact_scalar_float(witness.radial_direction_exact or Fraction(0))
            z0_w = _exact_scalar_float(witness.axial_origin_exact or Fraction(0))
            dz_w = _exact_scalar_float(witness.axial_direction_exact or Fraction(0))
            return _CylinderWallFace(
                face_index=face_idx,
                origin=origin_w,
                axis=axis_w,
                first_hint=np.asarray(
                    tuple(_exact_scalar_float(v) for v in witness.radial_axis_exact),
                    dtype=np.float64,
                ),
                r_at_z=(
                    z0_w + t0 * dz_w,
                    r0_w + t0 * dr_w,
                    z0_w + t1 * dz_w,
                    r0_w + t1 * dr_w,
                ),
            )
    return None


def _extract_cylinder_solid_info(
    model: BRepModel, pull_unit: np.ndarray, /
) -> _CylinderSolidInfo | None:
    """Recognize a 3-face closed coaxial cylinder or conical frustum solid."""
    if len(model.patches) != 3:
        return None
    wall: _CylinderWallFace | None = None
    caps: list[_CylinderCapFace] = []

    for face_idx, patch in enumerate(model.patches):
        bounds = np.asarray(model.parameter_bounds[face_idx], dtype=np.float64)
        classified = _classify_cylinder_face(face_idx, patch, bounds, pull_unit)
        if classified is None:
            return None
        if isinstance(classified, _CylinderWallFace):
            if wall is not None:
                return None
            wall = classified
        else:
            caps.append(classified)

    if wall is None or len(caps) != 2:
        return None
    if float(binary64_norm(np.cross(wall.axis, pull_unit))) > _AXIS_TOLERANCE:
        return None

    caps.sort(key=lambda item: item.height)
    bot_cap, top_cap = caps[0], caps[1]
    if not top_cap.height > bot_cap.height:
        return None

    axis_sign = 1.0 if float(binary64_dot(wall.axis, pull_unit)) > 0.0 else -1.0
    base_origin_z = float(binary64_dot(wall.origin, pull_unit))
    za_local, ra, zb_local, rb = wall.r_at_z
    za_abs = base_origin_z + axis_sign * za_local
    zb_abs = base_origin_z + axis_sign * zb_local
    if abs(za_abs - bot_cap.height) <= abs(zb_abs - bot_cap.height):
        r_bottom, r_top = ra, rb
    else:
        r_bottom, r_top = rb, ra
    axis_on_bottom = wall.origin + (bot_cap.height - base_origin_z) * pull_unit
    return _CylinderSolidInfo(
        wall_face=wall.face_index,
        bottom_cap_face=bot_cap.face_index,
        top_cap_face=top_cap.face_index,
        axis_origin=axis_on_bottom,
        axis_unit=pull_unit.copy(),
        z_bottom=bot_cap.height,
        z_top=top_cap.height,
        r_bottom=abs(r_bottom),
        r_top=abs(r_top),
        uses_plane_caps=bot_cap.is_plane and top_cap.is_plane,
        first_axis_hint=wall.first_hint,
    )


def _build_plane_capped_frustum(
    source_model: BRepModel,
    info: _CylinderSolidInfo,
    r_bottom: float,
    r_top: float,
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepModel:
    """Build exact zero-gap PlanePatch caps + RevolutionSurface conical frustum."""
    pull = info.axis_unit
    height = info.z_top - info.z_bottom
    e1, e2 = _orthonormal_frame(pull, info.first_axis_hint)
    c_bot = info.axis_origin
    c_top = c_bot + height * pull
    v_bot_pt = c_bot + r_bottom * e1
    v_top_pt = c_top + r_top * e1
    v_bot_ex = _vec3_from_f64(v_bot_pt)
    v_top_ex = _vec3_from_f64(v_top_pt)

    builder = _Builder()
    v0 = builder.vertex(v_bot_pt, exact_point=v_bot_ex)
    v1 = builder.vertex(v_top_pt, exact_point=v_top_ex)
    c_bot_curve = CircleCurve(c_bot, e1, e2, r_bottom)
    c_top_curve = CircleCurve(c_top, e1, e2, r_top)
    meridian = LineCurve(v_bot_pt, v_top_pt - v_bot_pt)

    two_pi = 2.0 * math.pi
    e_bot = builder.edge(c_bot_curve, 0.0, two_pi, v0, v0)
    e_top = builder.edge(c_top_curve, 0.0, two_pi, v1, v1)
    e_seam = builder.edge(meridian, 0.0, 1.0, v0, v1)

    p_bot = PlanePatch(c_bot, e1, e2)
    p_top = PlanePatch(c_top, e1, e2)
    p_wall = RevolutionSurface(meridian, c_bot, pull)

    pc_bot_cap = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_bottom)
    pc_top_cap = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_top)
    ce_bot_cap = builder.coedge(e_bot, 1, pc_bot_cap)
    builder.native_curve_phase(e_bot, coedge=ce_bot_cap)
    ce_top_cap = builder.coedge(e_top, 1, pc_top_cap)
    builder.native_curve_phase(e_top, coedge=ce_top_cap)

    seam_pc = LineCurve((0.0, 0.0), (0.0, 1.0))
    ce_w0 = builder.coedge(e_bot, 1, LineCurve((0.0, 0.0), (1.0, 0.0)))
    ce_w1 = builder.coedge(e_seam, 1, PeriodicPCurve(seam_pc, p_wall, (1, 0)))
    ce_w2 = builder.coedge(e_top, -1, LineCurve((0.0, 1.0), (1.0, 0.0)))
    ce_w3 = builder.coedge(e_seam, -1, seam_pc)

    # Preserve exact source face index order (bottom, top, wall) by mapping each role.
    face_specs = {
        info.bottom_cap_face: (
            p_bot,
            np.asarray(((-r_bottom, -r_bottom), (r_bottom, r_bottom)), dtype=np.float64),
            -1,
            source_model.physical_tags[info.bottom_cap_face],
            [[ce_bot_cap]],
        ),
        info.top_cap_face: (
            p_top,
            np.asarray(((-r_top, -r_top), (r_top, r_top)), dtype=np.float64),
            1,
            source_model.physical_tags[info.top_cap_face],
            [[ce_top_cap]],
        ),
        info.wall_face: (
            p_wall,
            np.asarray(((0.0, 0.0), (two_pi, 1.0)), dtype=np.float64),
            1,
            source_model.physical_tags[info.wall_face],
            [[ce_w0, ce_w1, ce_w2, ce_w3]],
        ),
    }
    for face_idx in range(3):
        patch, fbounds, orient, tag, loops = face_specs[face_idx]
        builder.face(patch, fbounds, orient, tag, loops)
    builder.native_phase(e_bot, p_wall, 0, coedge=ce_w0)
    builder.native_phase(e_top, p_wall, 0, coedge=ce_w2)

    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(solid=True)
    face_gaps = _certify_edge_face_gap_bounds(
        prov_geom, prov_patches, parameter_bounds=prov_bounds, exact_unsupported=True
    )
    published_gaps = (
        face_gaps if face_gaps is not None and any(g > 0.0 for g in face_gaps) else None
    )
    geom, patches, bounds, orientations, tags, trims = builder.geometry(
        solid=True, edge_face_gap_bounds=published_gaps
    )
    return assemble_brep_model(
        geom,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=source_model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )


def _draft_cylindrical_solid(
    model: BRepModel,
    requested_faces: tuple[BRepEntityId, ...],
    draft_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    info: _CylinderSolidInfo,
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDraftResult:
    """Exact analytic cylindrical/conical wall drafting into a conical frustum."""
    pull_unit = info.axis_unit
    for face_idx in draft_indices:
        if face_idx in (info.bottom_cap_face, info.top_cap_face):
            return _refusal(
                "unsupported",
                f"requested face {face_idx} is perpendicular to pull_direction "
                "(cap/pull face cannot be drafted)",
                model,
                requested_faces,
            )
    if draft_indices != (info.wall_face,):
        return _refusal(
            "unsupported",
            "cylindrical draft supports selecting the coaxial wall face",
            model,
            requested_faces,
        )

    height = info.z_top - info.z_bottom
    slope_src = (info.r_top - info.r_bottom) / height

    # Determine neutral height along pull_direction.
    if spec.neutral_curve is not None:
        if not isinstance(spec.neutral_curve, CircleCurve):
            return _refusal(
                "unsupported",
                "cylindrical neutral_curve draft requires a coaxial CircleCurve",
                model,
                requested_faces,
            )
        c_center = np.asarray(spec.neutral_curve.center, dtype=np.float64)
        c_normal = np.cross(
            np.asarray(spec.neutral_curve.first_axis, dtype=np.float64),
            np.asarray(spec.neutral_curve.second_axis, dtype=np.float64),
        )
        c_normal_len = float(binary64_norm(c_normal))
        if (
            c_normal_len <= 0.0
            or float(binary64_norm(np.cross(c_normal / c_normal_len, pull_unit)))
            > _AXIS_TOLERANCE
        ):
            return _refusal(
                "unsupported",
                "cylindrical neutral_curve circle must be perpendicular to pull_direction",
                model,
                requested_faces,
            )
        delta_center = c_center - info.axis_origin
        perp_center = (
            delta_center - float(binary64_dot(delta_center, pull_unit)) * pull_unit
        )
        radial_scale = max(1.0, info.r_bottom, info.r_top)
        if float(binary64_norm(perp_center)) > 1.0e-6 * radial_scale:
            return _refusal(
                "unsupported",
                "cylindrical neutral_curve circle must be coaxial with the drafted wall",
                model,
                requested_faces,
            )
        z_neutral = float(binary64_dot(c_center, pull_unit))
        if not (
            info.z_bottom - 1.0e-6 * max(1.0, height)
            <= z_neutral
            <= info.z_top + 1.0e-6 * max(1.0, height)
        ):
            return _refusal(
                "unsupported",
                "cylindrical neutral_curve circle must lie within the axial span of the drafted wall",
                model,
                requested_faces,
            )
        r_wall_at_z = info.r_bottom + slope_src * (z_neutral - info.z_bottom)
        c_radius = float(np.asarray(spec.neutral_curve.radius, dtype=np.float64))
        if abs(c_radius - r_wall_at_z) > 1.0e-6 * max(1.0, abs(r_wall_at_z)):
            return _refusal(
                "unsupported",
                f"cylindrical neutral_curve radius ({c_radius:.6g}) must match wall radius "
                f"({r_wall_at_z:.6g}) at neutral height",
                model,
                requested_faces,
            )
    else:
        neutral_plane = (
            spec.neutral
            if isinstance(spec.neutral, DraftNeutralPlane)
            else spec.neutral.planes[spec.neutral.face_plane_indices[0]]
        )
        n_plane = np.asarray(neutral_plane.normal, dtype=np.float64)
        if float(binary64_norm(np.cross(n_plane, pull_unit))) > _AXIS_TOLERANCE:
            return _refusal(
                "unsupported",
                "oblique neutral plane on a cylindrical/conical wall is unsupported",
                model,
                requested_faces,
            )
        z_neutral = float(
            binary64_dot(np.asarray(neutral_plane.origin, dtype=np.float64), pull_unit)
        )

    r_neutral = info.r_bottom + slope_src * (z_neutral - info.z_bottom)
    if r_neutral <= 1.0e-12:
        return _refusal(
            "unresolved",
            f"source wall radius at neutral plane is non-positive ({r_neutral:.6g})",
            model,
            requested_faces,
        )
    tan_alpha = math.tan(spec.draft_angle)
    r_bottom_new = r_neutral + (z_neutral - info.z_bottom) * tan_alpha
    r_top_new = r_neutral - (info.z_top - z_neutral) * tan_alpha
    if r_bottom_new <= 1.0e-12 or r_top_new <= 1.0e-12:
        return _refusal(
            "unresolved",
            f"over-draft collapse: drafted conical frustum radius becomes non-positive "
            f"(bottom={r_bottom_new:.6g}, top={r_top_new:.6g})",
            model,
            requested_faces,
        )

    def _cyl_semantic_edges_vertices(
        target_m: BRepModel,
        bot_f: int,
        top_f: int,
        wall_f: int,
    ) -> tuple[dict[str, int], dict[str, int]]:
        geom = target_m.geometry
        edge_roles: dict[str, int] = {}
        for e_i, owners in enumerate(target_m.topology.edge_faces):
            owner_set = set(owners)
            if owner_set == {bot_f, wall_f}:
                edge_roles["bot"] = e_i
            elif owner_set == {top_f, wall_f}:
                edge_roles["top"] = e_i
            elif owner_set == {wall_f} and geom.edge_curves[e_i] >= 0:
                edge_roles["seam"] = e_i
        vert_roles: dict[str, int] = {}
        if "bot" in edge_roles:
            vert_roles["bot"] = geom.edge_vertices[edge_roles["bot"]][0]
        if "top" in edge_roles:
            vert_roles["top"] = geom.edge_vertices[edge_roles["top"]][0]
        return edge_roles, vert_roles

    src_edge_roles, src_vert_roles = _cyl_semantic_edges_vertices(
        model, info.bottom_cap_face, info.top_cap_face, info.wall_face
    )
    if info.uses_plane_caps:
        drafted_model = _build_plane_capped_frustum(
            model,
            info,
            r_bottom_new,
            r_top_new,
            tessellation=tessellation,
            source_id=source_id,
        )
        tgt_bot_f, tgt_top_f, tgt_wall_f = (
            info.bottom_cap_face,
            info.top_cap_face,
            info.wall_face,
        )
        face_map = {0: 0, 1: 1, 2: 2}
        target_wall = info.wall_face
    else:
        drafted_model = brep_cone(
            r_bottom_new,
            r_top_new,
            height,
            base_center=info.axis_origin,
            axis=pull_unit,
            coordinate_contract=model.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
        # brep_cone faces are ordered (0: bottom cap, 1: conical wall, 2: top cap).
        tgt_bot_f, tgt_wall_f, tgt_top_f = 0, 1, 2
        face_map = {
            info.bottom_cap_face: 0,
            info.wall_face: 1,
            info.top_cap_face: 2,
        }
        target_wall = 1

    tgt_edge_roles, tgt_vert_roles = _cyl_semantic_edges_vertices(
        drafted_model, tgt_bot_f, tgt_top_f, tgt_wall_f
    )
    edge_map = {
        src_edge_roles[role]: tgt_edge_roles[role]
        for role in ("bot", "top", "seam")
        if role in src_edge_roles and role in tgt_edge_roles
    }
    vert_map = {
        src_vert_roles[role]: tgt_vert_roles[role]
        for role in ("bot", "top")
        if role in src_vert_roles and role in tgt_vert_roles
    }
    images = {
        "solid": {0: 0},
        "face": face_map,
        "edge": edge_map,
        "vertex": vert_map,
    }

    return _certify_draft_model(
        model, drafted_model, requested_faces, (target_wall,), spec, images
    )


# ---------------------------------------------------------------------------
# Curved neutral-curve ruled B-spline drafting (Tier-2 certified bounded)


def _clamped_uniform_knots(
    degree: int, num_spans: int, u0: float, u1: float, /
) -> np.ndarray:
    interior = np.linspace(u0, u1, num_spans + 1, dtype=np.float64)[1:-1]
    return np.concatenate(
        (
            np.full((degree + 1,), u0, dtype=np.float64),
            interior,
            np.full((degree + 1,), u1, dtype=np.float64),
        )
    )


def _bspline_basis_row(knots: np.ndarray, degree: int, u: float, /) -> np.ndarray:
    n_ctrl = knots.shape[0] - degree - 1
    u0, u1 = float(knots[degree]), float(knots[n_ctrl])
    if u <= u0:
        row = np.zeros((n_ctrl,), dtype=np.float64)
        row[0] = 1.0
        return row
    if u >= u1:
        row = np.zeros((n_ctrl,), dtype=np.float64)
        row[-1] = 1.0
        return row
    span = int(np.searchsorted(knots, u, side="right")) - 1
    span = max(degree, min(span, n_ctrl - 1))
    basis = np.zeros((degree + 1,), dtype=np.float64)
    left = np.zeros((degree + 1,), dtype=np.float64)
    right = np.zeros((degree + 1,), dtype=np.float64)
    basis[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = basis[r] / denom
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    row = np.zeros((n_ctrl,), dtype=np.float64)
    row[span - degree : span + 1] = basis
    return row


def _fit_bspline_curve(
    samples_u: np.ndarray,
    samples_p: np.ndarray,
    degree: int,
    knots: np.ndarray,
    /,
) -> np.ndarray | None:
    collocation = np.stack(
        [_bspline_basis_row(knots, degree, float(u)) for u in samples_u], axis=0
    )
    try:
        ctrl = np.linalg.solve(collocation, samples_p)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(ctrl)):
        return None
    ctrl[0] = samples_p[0]
    ctrl[-1] = samples_p[-1]
    return ctrl


@dataclass(frozen=True, slots=True)
class _CurvedFaceContext:
    face_idx: int
    cap_bot_f: int
    cap_top_f: int
    edge_bot_src: int
    edge_top_src: int
    edge_start_src: int
    edge_end_src: int
    z_bot: float
    z_top: float
    u0: float
    u1: float
    m_start: np.ndarray
    m_end: np.ndarray


@dataclass(frozen=True, slots=True)
class _RuledDraftFit:
    patch: BSplineSurfacePatch
    c_bot: BSplineCurve
    c_top: BSplineCurve
    patch_orient: int
    position_bound: float
    angular_bound: float
    minimum_jacobian_lower_bound: float


def _side_inward_direction(
    pull_unit: np.ndarray, n_side: np.ndarray, n_face: np.ndarray, /
) -> np.ndarray | None:
    if abs(float(binary64_dot(n_side, pull_unit))) > _AXIS_TOLERANCE:
        return None
    raw = np.cross(pull_unit, n_side)
    length = float(binary64_norm(raw))
    if length <= _COLLINEAR_TOLERANCE:
        return None
    unit = raw / length
    return -unit if float(binary64_dot(unit, n_face)) > 0.0 else unit


def _resolve_curved_face_context(
    model: BRepModel,
    face_idx: int,
    curve: AbstractCurve,
    src_vertices: tuple[_Vec3, ...],
    src_planes: tuple[_Plane, ...],
    src_unit_normals: tuple[np.ndarray, ...],
    pull_unit: np.ndarray,
    /,
) -> _CurvedFaceContext | tuple[DraftRefusalStatus, str]:
    domain = curve.parameter_domain
    if domain is None or not curve.is_c1_on(domain[0], domain[1]):
        return (
            "unsupported",
            "curved neutral_curve must have a finite C1 parameter domain",
        )
    n_face = src_unit_normals[face_idx]
    if float(binary64_norm(np.cross(n_face, pull_unit))) <= _COLLINEAR_TOLERANCE:
        return (
            "unsupported",
            f"requested face {face_idx} is perpendicular to pull_direction "
            "(cap/pull face cannot be drafted)",
        )
    geometry = model.geometry
    if (
        len(geometry.face_loops[face_idx]) != 1
        or len(geometry.face_loops[face_idx][0]) != 4
    ):
        return (
            "unsupported",
            "curved neutral_curve draft requires a 4-sided planar face between two caps",
        )

    adj_cap_bot: tuple[int, int] | None = None
    adj_cap_top: tuple[int, int] | None = None
    adj_sides: list[tuple[int, int]] = []
    for ce in geometry.face_loops[face_idx][0]:
        edge_i = geometry.coedge_edges[ce]
        other_faces = [f for f in geometry.topology.edge_faces[edge_i] if f != face_idx]
        if len(other_faces) != 1:
            return (
                "unsupported",
                "curved neutral_curve draft requires manifold face adjacency",
            )
        nb = other_faces[0]
        dot_pull = float(binary64_dot(src_unit_normals[nb], pull_unit))
        if abs(abs(dot_pull) - 1.0) <= _AXIS_TOLERANCE:
            if dot_pull < 0.0:
                adj_cap_bot = (nb, edge_i)
            else:
                adj_cap_top = (nb, edge_i)
        else:
            adj_sides.append((nb, edge_i))
    if adj_cap_bot is None or adj_cap_top is None or len(adj_sides) != 2:
        return (
            "unsupported",
            "curved neutral_curve face must meet distinct bottom/top caps and two side walls",
        )
    cap_bot_f, edge_bot_src = adj_cap_bot
    cap_top_f, edge_top_src = adj_cap_top
    z_bot = float(
        binary64_dot(
            _vec3_to_f64(src_vertices[geometry.edge_vertices[edge_bot_src][0]]), pull_unit
        )
    )
    z_top = float(
        binary64_dot(
            _vec3_to_f64(src_vertices[geometry.edge_vertices[edge_top_src][0]]), pull_unit
        )
    )
    if not z_top > z_bot:
        return ("unresolved", "top cap must lie above bottom cap along pull_direction")

    u0, u1 = float(domain[0]), float(domain[1])
    c_start = np.asarray(
        curve.evaluate(jnp.asarray(u0, dtype=jnp.float64)), dtype=np.float64
    )
    c_end = np.asarray(
        curve.evaluate(jnp.asarray(u1, dtype=jnp.float64)), dtype=np.float64
    )
    side_planes_f64 = [
        (src_unit_normals[side_f], _plane_signed_offset(src_planes[side_f]))
        for side_f, _ in adj_sides
    ]
    d00 = abs(float(binary64_dot(side_planes_f64[0][0], c_start)) - side_planes_f64[0][1])
    d10 = abs(float(binary64_dot(side_planes_f64[1][0], c_start)) - side_planes_f64[1][1])
    if d10 < d00:
        adj_sides = [adj_sides[1], adj_sides[0]]
        side_planes_f64 = [side_planes_f64[1], side_planes_f64[0]]
    d_start = abs(
        float(binary64_dot(side_planes_f64[0][0], c_start)) - side_planes_f64[0][1]
    )
    d_end = abs(float(binary64_dot(side_planes_f64[1][0], c_end)) - side_planes_f64[1][1])
    if d_start > 1.0e-6 or d_end > 1.0e-6:
        return (
            "unsupported",
            "curved neutral_curve endpoints must lie on the two adjacent side walls",
        )

    # Verify the neutral curve lies on face_idx and inside [z_bot, z_top] and its side span.
    face_plane_offset = _plane_signed_offset(src_planes[face_idx])
    face_verts_f64 = np.asarray(
        [
            _vec3_to_f64(src_vertices[v])
            for ce in geometry.face_loops[face_idx][0]
            for v in geometry.edge_vertices[geometry.coedge_edges[ce]]
        ],
        dtype=np.float64,
    )
    face_scale = max(1.0, float(np.max(np.ptp(face_verts_f64, axis=0))), z_top - z_bot)
    plane_tol = 1.0e-6 * face_scale
    z_tol = 1.0e-6 * max(1.0, z_top - z_bot)

    check_points: list[np.ndarray] = [
        np.asarray(
            curve.evaluate(jnp.asarray(float(u_val), dtype=jnp.float64)), dtype=np.float64
        )
        for u_val in np.linspace(u0, u1, 65, dtype=np.float64)
    ]
    if isinstance(curve, BSplineCurve):
        weights = np.asarray(curve.weights, dtype=np.float64)
        if np.any(weights <= 0.0):
            return (
                "unsupported",
                "curved neutral_curve BSpline must have positive weights",
            )
        for row in np.asarray(curve.control_points, dtype=np.float64):
            check_points.append(row)

    face_centroid = np.mean(face_verts_f64, axis=0)
    side_inward_signs = [
        1.0 if float(binary64_dot(side_n, face_centroid)) - side_d <= 0.0 else -1.0
        for side_n, side_d in side_planes_f64
    ]
    for pt in check_points:
        if not np.all(np.isfinite(pt)):
            return (
                "unsupported",
                "curved neutral_curve evaluated to non-finite coordinates",
            )
        if abs(float(binary64_dot(n_face, pt)) - face_plane_offset) > plane_tol:
            return (
                "unsupported",
                f"curved neutral_curve does not lie on drafted face {face_idx}",
            )
        z_pt = float(binary64_dot(pt, pull_unit))
        if not (z_bot - z_tol <= z_pt <= z_top + z_tol):
            return (
                "unsupported",
                f"curved neutral_curve leaves vertical span [{z_bot:.6g}, {z_top:.6g}] "
                f"of drafted face {face_idx}",
            )
        for (side_n, side_d), sign in zip(
            side_planes_f64, side_inward_signs, strict=True
        ):
            if sign * (float(binary64_dot(side_n, pt)) - side_d) > plane_tol:
                return (
                    "unsupported",
                    f"curved neutral_curve extends outside side boundaries of face {face_idx}",
                )

    m_start = _side_inward_direction(pull_unit, side_planes_f64[0][0], n_face)
    m_end = _side_inward_direction(pull_unit, side_planes_f64[1][0], n_face)
    if m_start is None or m_end is None:
        return (
            "unsupported",
            "adjacent side walls of a curved neutral_curve face must be parallel to pull_direction",
        )
    if (
        float(binary64_dot(m_start, m_end)) <= -1.0 + 1.0e-6
        or float(binary64_norm(m_start + m_end)) <= 1.0e-6
        or float(binary64_dot(m_start + m_end, n_face)) >= -1.0e-9
    ):
        return (
            "unsupported",
            "adjacent side walls of curved neutral_curve face have opposing or degenerate inward directions",
        )
    return _CurvedFaceContext(
        face_idx=face_idx,
        cap_bot_f=cap_bot_f,
        cap_top_f=cap_top_f,
        edge_bot_src=edge_bot_src,
        edge_top_src=edge_top_src,
        edge_start_src=adj_sides[0][1],
        edge_end_src=adj_sides[1][1],
        z_bot=z_bot,
        z_top=z_top,
        u0=u0,
        u1=u1,
        m_start=m_start,
        m_end=m_end,
    )


def _span_jacobian_lower_bound(
    patch: BSplineSurfacePatch, a_u: float, b_u: float, /
) -> float:
    box = np.asarray(((a_u, 0.0), (b_u, 1.0)), dtype=np.float64)
    d_lo, d_hi = patch.derivative_bounds(box)
    sq_sum: tuple[np.ndarray | np.generic, np.ndarray | np.generic] = (
        np.float64(0.0),
        np.float64(0.0),
    )
    for ax in range(3):
        nx, lx = (ax + 1) % 3, (ax + 2) % 3
        term1 = interval_multiply(
            (np.float64(d_lo[nx, 0]), np.float64(d_hi[nx, 0])),
            (np.float64(d_lo[lx, 1]), np.float64(d_hi[lx, 1])),
        )
        term2 = interval_multiply(
            (np.float64(d_lo[lx, 0]), np.float64(d_hi[lx, 0])),
            (np.float64(d_lo[nx, 1]), np.float64(d_hi[nx, 1])),
        )
        comp = interval_subtract(term1, term2)
        sq_sum = interval_add(sq_sum, interval_square(comp))
    norm_iv = interval_sqrt(sq_sum)
    lb = float(norm_iv[0])
    return lb if math.isfinite(lb) and lb > 0.0 else 0.0


def _interval_abs_upper(lo: np.ndarray, hi: np.ndarray, /) -> np.ndarray:
    return np.maximum(np.abs(lo), np.abs(hi))


def _vec3_norm_upper_from_abs(abs_upper: np.ndarray, /) -> np.ndarray:
    """Outward-rounded upper bound on Euclidean norm from nonnegative component upper bounds."""
    zeros = np.zeros(abs_upper.shape[:-1], dtype=np.float64)
    sq_sum: tuple[np.ndarray | np.generic, np.ndarray | np.generic] = (zeros, zeros)
    for ax in range(3):
        comp = np.asarray(abs_upper[..., ax], dtype=np.float64)
        sq_sum = interval_add(sq_sum, interval_square((comp, comp)))
    return np.asarray(interval_sqrt(sq_sum)[1], dtype=np.float64)


def _normal_angle_upper_bound(j_lb: float, nd_ub: float, /) -> float:
    """Rigorous outward-rounded upper bound on angle(N_act, N_ref)."""
    if not math.isfinite(nd_ub) or j_lb <= 0.0:
        return math.pi
    ref_lb = float(
        interval_subtract(
            (np.float64(j_lb), np.float64(j_lb)),
            (np.float64(nd_ub), np.float64(nd_ub)),
        )[0]
    )
    if ref_lb <= 0.0:
        return math.pi
    min_mag = min(j_lb, ref_lb)
    denom_lo = float(
        interval_multiply(
            (np.float64(2.0), np.float64(2.0)),
            (np.float64(min_mag), np.float64(min_mag)),
        )[0]
    )
    ratio_ub = float(
        interval_divide(
            (np.float64(nd_ub), np.float64(nd_ub)),
            (np.float64(denom_lo), np.float64(denom_lo)),
        )[1]
    )
    if not math.isfinite(ratio_ub) or ratio_ub >= 1.0:
        return math.pi
    cos_half_sq = interval_subtract(
        (np.float64(1.0), np.float64(1.0)),
        interval_square((np.float64(ratio_ub), np.float64(ratio_ub))),
    )
    cos_half_lo = max(0.0, float(interval_sqrt(cos_half_sq)[0]))
    half_ang_ub = float(
        interval_acos((np.float64(cos_half_lo), np.float64(cos_half_lo)))[1]
    )
    ang_ub = float(
        interval_multiply(
            (np.float64(2.0), np.float64(2.0)),
            (np.float64(half_ang_ub), np.float64(half_ang_ub)),
        )[1]
    )
    return min(math.pi, ang_ub)


def _taylor2_abs_bound(
    val_m: np.ndarray, d1_m: np.ndarray, d2_iv: np.ndarray, h_col: np.ndarray, /
) -> np.ndarray:
    h2_half = np.asarray(
        interval_multiply(
            (np.float64(0.5), np.float64(0.5)),
            interval_square((h_col, h_col)),
        )[1],
        dtype=np.float64,
    )
    lin = np.asarray(interval_multiply((h_col, h_col), (d1_m, d1_m))[1], dtype=np.float64)
    quad = np.asarray(
        interval_multiply((h2_half, h2_half), (d2_iv, d2_iv))[1], dtype=np.float64
    )
    return np.asarray(
        interval_add(interval_add((val_m, val_m), (lin, lin)), (quad, quad))[1],
        dtype=np.float64,
    )


def _taylor1_abs_bound(
    val_m: np.ndarray, d1_iv: np.ndarray, h_col: np.ndarray, /
) -> np.ndarray:
    lin = np.asarray(
        interval_multiply((h_col, h_col), (d1_iv, d1_iv))[1], dtype=np.float64
    )
    return np.asarray(interval_add((val_m, val_m), (lin, lin))[1], dtype=np.float64)


def _interval_dot3(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.float64, np.float64]:
    acc: tuple[np.ndarray | np.generic, np.ndarray | np.generic] = (
        np.float64(0.0),
        np.float64(0.0),
    )
    for ax in range(3):
        prod = interval_multiply(
            (np.float64(a_lo[ax]), np.float64(a_hi[ax])),
            (np.float64(b_lo[ax]), np.float64(b_hi[ax])),
        )
        acc = interval_add(acc, prod)
    return np.float64(acc[0]), np.float64(acc[1])


def _certify_exact_bspline_ruled_draft(
    curve: BSplineCurve,
    ctx: _CurvedFaceContext,
    pull_unit: np.ndarray,
    gamma: float,
    patch_orient: int,
    /,
) -> _RuledDraftFit | None:
    """Construct exact affine-mapped B-spline rails with rigorous outward-rounded error bounds."""
    ctrl_src = np.asarray(curve.control_points, dtype=np.float64)
    weights_src = np.asarray(curve.weights, dtype=np.float64)
    knots_src = np.asarray(curve.knots, dtype=np.float64)
    degree = curve.degree
    if ctrl_src.ndim != 2 or ctrl_src.shape[1] != 3 or degree < 1:
        return None
    # Exact affine control-point transport with uniform positive weights preserves
    # the B-spline basis identically, reducing error purely to IEEE-754 rounding.
    if not np.all(weights_src == weights_src[0]) or float(weights_src[0]) <= 0.0:
        return None

    r_lo = np.empty((3,), dtype=np.float64)
    r_hi = np.empty((3,), dtype=np.float64)
    for ax in range(3):
        gm = interval_multiply(
            (np.float64(gamma), np.float64(gamma)),
            (np.float64(ctx.m_start[ax]), np.float64(ctx.m_start[ax])),
        )
        rv = interval_add((np.float64(pull_unit[ax]), np.float64(pull_unit[ax])), gm)
        r_lo[ax], r_hi[ax] = float(rv[0]), float(rv[1])

    n_ctrl = ctrl_src.shape[0]
    ctrl_bot = np.empty((n_ctrl, 3), dtype=np.float64)
    ctrl_top = np.empty((n_ctrl, 3), dtype=np.float64)
    err_bot = np.empty((n_ctrl, 3), dtype=np.float64)
    err_top = np.empty((n_ctrl, 3), dtype=np.float64)
    for i in range(n_ctrl):
        p_i = ctrl_src[i]
        z_iv = _interval_dot3(p_i, p_i, pull_unit, pull_unit)
        dz_b = interval_subtract((np.float64(ctx.z_bot), np.float64(ctx.z_bot)), z_iv)
        dz_t = interval_subtract((np.float64(ctx.z_top), np.float64(ctx.z_top)), z_iv)
        b_lo = np.empty((3,), dtype=np.float64)
        b_hi = np.empty((3,), dtype=np.float64)
        t_lo = np.empty((3,), dtype=np.float64)
        t_hi = np.empty((3,), dtype=np.float64)
        for ax in range(3):
            pb_iv = interval_add(
                (np.float64(p_i[ax]), np.float64(p_i[ax])),
                interval_multiply(dz_b, (np.float64(r_lo[ax]), np.float64(r_hi[ax]))),
            )
            pt_iv = interval_add(
                (np.float64(p_i[ax]), np.float64(p_i[ax])),
                interval_multiply(dz_t, (np.float64(r_lo[ax]), np.float64(r_hi[ax]))),
            )
            b_lo[ax], b_hi[ax] = float(pb_iv[0]), float(pb_iv[1])
            t_lo[ax], t_hi[ax] = float(pt_iv[0]), float(pt_iv[1])
        mid_b = 0.5 * (b_lo + b_hi)
        mid_t = 0.5 * (t_lo + t_hi)
        # Snap exact cap-plane coordinate so boundary curves lie strictly on cap planes.
        mid_b = mid_b - (float(binary64_dot(mid_b, pull_unit)) - ctx.z_bot) * pull_unit
        mid_t = mid_t - (float(binary64_dot(mid_t, pull_unit)) - ctx.z_top) * pull_unit
        ctrl_bot[i] = mid_b
        ctrl_top[i] = mid_t
        for ax in range(3):
            eb0 = interval_subtract(
                (np.float64(mid_b[ax]), np.float64(mid_b[ax])),
                (np.float64(b_lo[ax]), np.float64(b_lo[ax])),
            )
            eb1 = interval_subtract(
                (np.float64(b_hi[ax]), np.float64(b_hi[ax])),
                (np.float64(mid_b[ax]), np.float64(mid_b[ax])),
            )
            et0 = interval_subtract(
                (np.float64(mid_t[ax]), np.float64(mid_t[ax])),
                (np.float64(t_lo[ax]), np.float64(t_lo[ax])),
            )
            et1 = interval_subtract(
                (np.float64(t_hi[ax]), np.float64(t_hi[ax])),
                (np.float64(mid_t[ax]), np.float64(mid_t[ax])),
            )
            err_bot[i, ax] = max(
                abs(float(eb0[0])),
                abs(float(eb0[1])),
                abs(float(eb1[0])),
                abs(float(eb1[1])),
            )
            err_top[i, ax] = max(
                abs(float(et0[0])),
                abs(float(et0[1])),
                abs(float(et1[0])),
                abs(float(et1[1])),
            )

    weights_u = np.ones((n_ctrl,), dtype=np.float64)
    c_bot = BSplineCurve(ctrl_bot, weights_u, knots_src, degree)
    c_top = BSplineCurve(ctrl_top, weights_u, knots_src, degree)
    patch = BSplineSurfacePatch(
        np.stack((ctrl_bot, ctrl_top), axis=1),
        np.ones((n_ctrl, 2), dtype=np.float64),
        knots_src,
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        degree,
        1,
    )

    # Rigorous convex-hull position bound via partition of unity (N_i(u) >= 0, sum N_i = 1).
    pos_err_bot = float(np.max(_vec3_norm_upper_from_abs(err_bot)))
    pos_err_top = float(np.max(_vec3_norm_upper_from_abs(err_top)))
    pos_err = max(pos_err_bot, pos_err_top)

    # Rigorous derivative perturbation bound via exact B-spline derivative control points:
    # d/du (c - p) = sum_i N_{i+1, degree-1}(u) * (degree / (t_{i+degree+1} - t_{i+1})) * (err[i+1] - err[i]).
    d_err_bot = np.zeros((3,), dtype=np.float64)
    d_err_top = np.zeros((3,), dtype=np.float64)
    for i in range(n_ctrl - 1):
        dt_iv = interval_subtract(
            (
                np.float64(knots_src[i + degree + 1]),
                np.float64(knots_src[i + degree + 1]),
            ),
            (np.float64(knots_src[i + 1]), np.float64(knots_src[i + 1])),
        )
        if float(dt_iv[0]) <= 0.0:
            continue
        scale_ub = float(
            interval_divide((np.float64(degree), np.float64(degree)), dt_iv)[1]
        )
        for ax in range(3):
            sb = float(
                interval_add(
                    (np.float64(err_bot[i + 1, ax]), np.float64(err_bot[i + 1, ax])),
                    (np.float64(err_bot[i, ax]), np.float64(err_bot[i, ax])),
                )[1]
            )
            st = float(
                interval_add(
                    (np.float64(err_top[i + 1, ax]), np.float64(err_top[i + 1, ax])),
                    (np.float64(err_top[i, ax]), np.float64(err_top[i, ax])),
                )[1]
            )
            d_err_bot[ax] = max(
                d_err_bot[ax],
                float(
                    interval_multiply(
                        (np.float64(scale_ub), np.float64(scale_ub)),
                        (np.float64(sb), np.float64(sb)),
                    )[1]
                ),
            )
            d_err_top[ax] = max(
                d_err_top[ax],
                float(
                    interval_multiply(
                        (np.float64(scale_ub), np.float64(scale_ub)),
                        (np.float64(st), np.float64(st)),
                    )[1]
                ),
            )

    delta_d_ub = max(
        float(_vec3_norm_upper_from_abs(d_err_bot)),
        float(_vec3_norm_upper_from_abs(d_err_top)),
    )
    delta_r_ub = float(
        interval_add(
            (np.float64(pos_err_bot), np.float64(pos_err_bot)),
            (np.float64(pos_err_top), np.float64(pos_err_top)),
        )[1]
    )

    # Subdivide each knot span to compute tight outward-rounded Jacobian lower bound
    # and derivative upper bounds for rigorous angular bound certification.
    unique_knots = np.unique(knots_src)
    jac_lb = math.inf
    ang_err = 0.0
    for span_i in range(unique_knots.shape[0] - 1):
        pts_u = np.linspace(
            float(unique_knots[span_i]),
            float(unique_knots[span_i + 1]),
            9,
            dtype=np.float64,
        )
        for k in range(8):
            a_u, b_u = float(pts_u[k]), float(pts_u[k + 1])
            j_lb_k = _span_jacobian_lower_bound(patch, a_u, b_u)
            jac_lb = min(jac_lb, j_lb_k)
            box_k = np.asarray(((a_u, 0.0), (b_u, 1.0)), dtype=np.float64)
            d_lo, d_hi = patch.derivative_bounds(box_k)
            du_ub = float(
                _vec3_norm_upper_from_abs(_interval_abs_upper(d_lo[:, 0], d_hi[:, 0]))
            )
            dv_ub = float(
                _vec3_norm_upper_from_abs(_interval_abs_upper(d_lo[:, 1], d_hi[:, 1]))
            )
            t1 = interval_multiply(
                (np.float64(delta_d_ub), np.float64(delta_d_ub)),
                (np.float64(dv_ub), np.float64(dv_ub)),
            )
            t2 = interval_multiply(
                (np.float64(du_ub), np.float64(du_ub)),
                (np.float64(delta_r_ub), np.float64(delta_r_ub)),
            )
            t3 = interval_multiply(
                (np.float64(delta_d_ub), np.float64(delta_d_ub)),
                (np.float64(delta_r_ub), np.float64(delta_r_ub)),
            )
            nd_ub = float(interval_add(interval_add(t1, t2), t3)[1])
            ang_err = max(ang_err, _normal_angle_upper_bound(j_lb_k, nd_ub))

    if not (math.isfinite(pos_err) and math.isfinite(ang_err) and math.isfinite(jac_lb)):
        return None
    return _RuledDraftFit(
        patch=patch,
        c_bot=c_bot,
        c_top=c_top,
        patch_orient=patch_orient,
        position_bound=pos_err,
        angular_bound=ang_err,
        minimum_jacobian_lower_bound=jac_lb,
    )


def _bezier_eval_interval_1d(
    spans: list[np.ndarray],
    unique_knots: np.ndarray,
    a_u: float,
    b_u: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rigorous outward-rounded enclosures of B(u), B'(u), B''(u) over [a_u, b_u] inside one span."""
    span_idx = int(np.searchsorted(unique_knots, a_u, side="right")) - 1
    span_idx = max(0, min(span_idx, len(spans) - 1))
    u0 = float(unique_knots[span_idx])
    u1 = float(unique_knots[span_idx + 1])
    du = u1 - u0
    ctrl = spans[span_idx]
    p = ctrl.shape[0] - 1

    # Restrict Bézier span to [t0, t1] via blossom/de Casteljau with outward rounding.
    t0 = max(0.0, min(1.0, (a_u - u0) / du))
    t1 = max(0.0, min(1.0, (b_u - u0) / du))

    def restrict_interval(
        c_lo: np.ndarray, c_hi: np.ndarray, s0: float, s1: float
    ) -> tuple[np.ndarray, np.ndarray]:
        deg = c_lo.shape[0] - 1
        if deg <= 0:
            return c_lo, c_hi
        # Right split at s0, then left split at (s1 - s0)/(1 - s0).
        lo_w, hi_w = c_lo.copy(), c_hi.copy()
        if s0 > 0.0:
            s_iv = (np.float64(s0), np.float64(s0))
            om_iv = interval_subtract((np.float64(1.0), np.float64(1.0)), s_iv)
            right_lo = [lo_w[deg].copy()]
            right_hi = [hi_w[deg].copy()]
            for _ in range(deg):
                t_a = interval_multiply(om_iv, (lo_w[:-1], hi_w[:-1]))
                t_b = interval_multiply(s_iv, (lo_w[1:], hi_w[1:]))
                nxt = interval_add(t_a, t_b)
                lo_w = np.asarray(nxt[0], dtype=np.float64)
                hi_w = np.asarray(nxt[1], dtype=np.float64)
                right_lo.append(lo_w[-1].copy())
                right_hi.append(hi_w[-1].copy())
            right_lo.reverse()
            right_hi.reverse()
            lo_w = np.stack(right_lo, axis=0)
            hi_w = np.stack(right_hi, axis=0)
        rem = 1.0 - s0
        if s1 < 1.0 and rem > 0.0:
            r_iv = interval_divide(
                interval_subtract(
                    (np.float64(s1), np.float64(s1)), (np.float64(s0), np.float64(s0))
                ),
                interval_subtract(
                    (np.float64(1.0), np.float64(1.0)), (np.float64(s0), np.float64(s0))
                ),
            )
            r_iv = (
                np.float64(max(0.0, float(r_iv[0]))),
                np.float64(min(1.0, float(r_iv[1]))),
            )
            om_iv = interval_subtract((np.float64(1.0), np.float64(1.0)), r_iv)
            left_lo = [lo_w[0].copy()]
            left_hi = [hi_w[0].copy()]
            for _ in range(deg):
                t_a = interval_multiply(om_iv, (lo_w[:-1], hi_w[:-1]))
                t_b = interval_multiply(r_iv, (lo_w[1:], hi_w[1:]))
                nxt = interval_add(t_a, t_b)
                lo_w = np.asarray(nxt[0], dtype=np.float64)
                hi_w = np.asarray(nxt[1], dtype=np.float64)
                left_lo.append(lo_w[0].copy())
                left_hi.append(hi_w[0].copy())
            lo_w = np.stack(left_lo, axis=0)
            hi_w = np.stack(left_hi, axis=0)
        return np.min(lo_w, axis=0), np.max(hi_w, axis=0)

    val_lo, val_hi = restrict_interval(ctrl, ctrl, t0, t1)
    du_iv = interval_subtract(
        (np.float64(u1), np.float64(u1)), (np.float64(u0), np.float64(u0))
    )
    if p >= 1:
        scale1 = interval_divide((np.float64(p), np.float64(p)), du_iv)
        diff1 = interval_subtract((ctrl[1:], ctrl[1:]), (ctrl[:-1], ctrl[:-1]))
        d1_ctrl = interval_multiply(scale1, diff1)
        d1_lo_c = np.asarray(d1_ctrl[0], dtype=np.float64)
        d1_hi_c = np.asarray(d1_ctrl[1], dtype=np.float64)
        d1_lo, d1_hi = restrict_interval(d1_lo_c, d1_hi_c, t0, t1)
    else:
        d1_lo = np.zeros((ctrl.shape[1],), dtype=np.float64)
        d1_hi = np.zeros((ctrl.shape[1],), dtype=np.float64)
        d1_lo_c, d1_hi_c = d1_lo[None, :], d1_hi[None, :]
    if p >= 2:
        scale2 = interval_divide((np.float64(p - 1), np.float64(p - 1)), du_iv)
        diff2 = interval_subtract(
            (d1_lo_c[1:], d1_hi_c[1:]), (d1_lo_c[:-1], d1_hi_c[:-1])
        )
        d2_ctrl = interval_multiply(scale2, diff2)
        d2_lo, d2_hi = restrict_interval(
            np.asarray(d2_ctrl[0], dtype=np.float64),
            np.asarray(d2_ctrl[1], dtype=np.float64),
            t0,
            t1,
        )
    else:
        d2_lo = np.zeros((ctrl.shape[1],), dtype=np.float64)
        d2_hi = np.zeros((ctrl.shape[1],), dtype=np.float64)
    return val_lo, val_hi, d1_lo, d1_hi, d2_lo, d2_hi


def _certify_ruled_fit_bounds(
    eval_rails: Callable[[Array], tuple[Array, Array]],
    c_bot: BSplineCurve,
    c_top: BSplineCurve,
    patch: BSplineSurfacePatch,
    unique_knots: np.ndarray,
    policy: CertifiedApproximationPolicy,
    /,
    *,
    ref_programs: tuple[
        PreparedIntervalFunction,
        PreparedIntervalFunction,
        PreparedIntervalFunction | None,
    ]
    | None = None,
) -> tuple[float, float, float] | str:
    """Compute rigorous continuous interval bounds on position, normal angle, and Jacobian."""
    batch_cap = 256
    if ref_programs is not None:
        p_ref0, p_ref1, p_ref2 = ref_programs
    else:

        def eval_ref_stacked(u_arr: Array, /) -> Array:
            pb, pt = eval_rails(u_arr[0])
            return jnp.concatenate((pb, pt), axis=0)

        try:
            p_ref0 = prepare_interval_function(
                eval_ref_stacked, 1, batch_capacity=batch_cap
            )
            p_ref1 = prepare_interval_function(
                jax.jacfwd(eval_ref_stacked), 1, batch_capacity=batch_cap
            )
        except (IntervalExtensionError, NotImplementedError, ValueError) as error:
            return f"certified interval enclosure unavailable for curved neutral_curve: {error}"
        try:
            p_ref2 = prepare_interval_function(
                jax.jacfwd(jax.jacfwd(eval_ref_stacked)), 1, batch_capacity=batch_cap
            )
        except (IntervalExtensionError, NotImplementedError, ValueError):
            p_ref2 = None

    bot_spans = _extract_bezier_spans(c_bot)
    top_spans = _extract_bezier_spans(c_top)
    if len(bot_spans) != unique_knots.shape[0] - 1 or len(top_spans) != len(bot_spans):
        return "curved neutral_curve Bézier span extraction failed"

    intervals: list[tuple[float, float]] = []
    for span_i in range(unique_knots.shape[0] - 1):
        pts_u = np.linspace(
            float(unique_knots[span_i]),
            float(unique_knots[span_i + 1]),
            9,
            dtype=np.float64,
        )
        for k in range(8):
            intervals.append((float(pts_u[k]), float(pts_u[k + 1])))

    def cross_iv(
        u_lo: np.ndarray, u_hi: np.ndarray, v_lo: np.ndarray, v_hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c_lo = np.empty((3,), dtype=np.float64)
        c_hi = np.empty((3,), dtype=np.float64)
        for ax in range(3):
            nx, lx = (ax + 1) % 3, (ax + 2) % 3
            t1 = interval_multiply(
                (np.float64(u_lo[nx]), np.float64(u_hi[nx])),
                (np.float64(v_lo[lx]), np.float64(v_hi[lx])),
            )
            t2 = interval_multiply(
                (np.float64(u_lo[lx]), np.float64(u_hi[lx])),
                (np.float64(v_lo[nx]), np.float64(v_hi[nx])),
            )
            comp = interval_subtract(t1, t2)
            c_lo[ax], c_hi[ax] = float(comp[0]), float(comp[1])
        return c_lo, c_hi

    max_intervals = 512
    pos_err, ang_err, jac_lb = math.inf, math.inf, 0.0
    for _ in range(7):
        n_iv = len(intervals)
        a_arr = np.asarray([[lo] for lo, _ in intervals], dtype=np.float64)
        b_arr = np.asarray([[hi] for _, hi in intervals], dtype=np.float64)
        m_arr = 0.5 * (a_arr + b_arr)
        h_lo = np.asarray(
            interval_subtract((m_arr[:, 0], m_arr[:, 0]), (a_arr[:, 0], a_arr[:, 0]))[1],
            dtype=np.float64,
        )
        h_hi = np.asarray(
            interval_subtract((b_arr[:, 0], b_arr[:, 0]), (m_arr[:, 0], m_arr[:, 0]))[1],
            dtype=np.float64,
        )
        h_rad = np.maximum(h_lo, h_hi)
        jac_b = np.asarray(
            [_span_jacobian_lower_bound(patch, lo, hi) for lo, hi in intervals],
            dtype=np.float64,
        )
        pos_b = np.empty((n_iv,), dtype=np.float64)
        ang_b = np.empty((n_iv,), dtype=np.float64)

        for start in range(0, n_iv, batch_cap):
            end = min(n_iv, start + batch_cap)
            a_c, b_c, m_c = a_arr[start:end], b_arr[start:end], m_arr[start:end]
            r0_m_lo, r0_m_hi = p_ref0.evaluate(m_c, m_c)
            r1_m_lo, r1_m_hi = p_ref1.evaluate(m_c, m_c)
            r0_m_lo = np.asarray(r0_m_lo, dtype=np.float64).reshape((-1, 6))
            r0_m_hi = np.asarray(r0_m_hi, dtype=np.float64).reshape((-1, 6))
            r1_m_lo = np.asarray(r1_m_lo, dtype=np.float64).reshape((-1, 6))
            r1_m_hi = np.asarray(r1_m_hi, dtype=np.float64).reshape((-1, 6))
            if p_ref2 is not None:
                r2_i_lo, r2_i_hi = p_ref2.evaluate(a_c, b_c)
                r2_i_lo = np.asarray(r2_i_lo, dtype=np.float64).reshape((-1, 6))
                r2_i_hi = np.asarray(r2_i_hi, dtype=np.float64).reshape((-1, 6))
                r1_i_lo, r1_i_hi = p_ref1.evaluate(a_c, b_c)
                r1_i_lo = np.asarray(r1_i_lo, dtype=np.float64).reshape((-1, 6))
                r1_i_hi = np.asarray(r1_i_hi, dtype=np.float64).reshape((-1, 6))
                r0_i_lo, r0_i_hi = p_ref0.evaluate(a_c, b_c)
                r0_i_lo = np.asarray(r0_i_lo, dtype=np.float64).reshape((-1, 6))
                r0_i_hi = np.asarray(r0_i_hi, dtype=np.float64).reshape((-1, 6))
            else:
                r1_i_lo, r1_i_hi = p_ref1.evaluate(a_c, b_c)
                r1_i_lo = np.asarray(r1_i_lo, dtype=np.float64).reshape((-1, 6))
                r1_i_hi = np.asarray(r1_i_hi, dtype=np.float64).reshape((-1, 6))
                r0_i_lo, r0_i_hi = p_ref0.evaluate(a_c, b_c)
                r0_i_lo = np.asarray(r0_i_lo, dtype=np.float64).reshape((-1, 6))
                r0_i_hi = np.asarray(r0_i_hi, dtype=np.float64).reshape((-1, 6))
                r2_i_lo = r2_i_hi = None

            for idx_k in range(end - start):
                g_idx = start + idx_k
                lo_k, hi_k = intervals[g_idx]
                mid_k = float(m_arr[g_idx, 0])
                h_k = np.asarray([[float(h_rad[g_idx])]], dtype=np.float64)

                # Exact Bézier enclosures at midpoint and over [lo_k, hi_k].
                cb_m0_l, cb_m0_h, cb_m1_l, cb_m1_h, _, _ = _bezier_eval_interval_1d(
                    bot_spans, unique_knots, mid_k, mid_k
                )
                ct_m0_l, ct_m0_h, ct_m1_l, ct_m1_h, _, _ = _bezier_eval_interval_1d(
                    top_spans, unique_knots, mid_k, mid_k
                )
                cb_i0_l, cb_i0_h, cb_i1_l, cb_i1_h, cb_i2_l, cb_i2_h = (
                    _bezier_eval_interval_1d(bot_spans, unique_knots, lo_k, hi_k)
                )
                ct_i0_l, ct_i0_h, ct_i1_l, ct_i1_h, ct_i2_l, ct_i2_h = (
                    _bezier_eval_interval_1d(top_spans, unique_knots, lo_k, hi_k)
                )

                # Position error via midpoint Taylor theorem.
                db0_iv = interval_subtract(
                    (cb_m0_l, cb_m0_h), (r0_m_lo[idx_k, :3], r0_m_hi[idx_k, :3])
                )
                dt0_iv = interval_subtract(
                    (ct_m0_l, ct_m0_h), (r0_m_lo[idx_k, 3:], r0_m_hi[idx_k, 3:])
                )
                b0_abs = _interval_abs_upper(
                    np.asarray(db0_iv[0], dtype=np.float64),
                    np.asarray(db0_iv[1], dtype=np.float64),
                )[None, :]
                t0_abs = _interval_abs_upper(
                    np.asarray(dt0_iv[0], dtype=np.float64),
                    np.asarray(dt0_iv[1], dtype=np.float64),
                )[None, :]
                if r2_i_lo is not None and r2_i_hi is not None:
                    db1_m = interval_subtract(
                        (cb_m1_l, cb_m1_h), (r1_m_lo[idx_k, :3], r1_m_hi[idx_k, :3])
                    )
                    dt1_m = interval_subtract(
                        (ct_m1_l, ct_m1_h), (r1_m_lo[idx_k, 3:], r1_m_hi[idx_k, 3:])
                    )
                    db2_i = interval_subtract(
                        (cb_i2_l, cb_i2_h), (r2_i_lo[idx_k, :3], r2_i_hi[idx_k, :3])
                    )
                    dt2_i = interval_subtract(
                        (ct_i2_l, ct_i2_h), (r2_i_lo[idx_k, 3:], r2_i_hi[idx_k, 3:])
                    )
                    b_tot = _taylor2_abs_bound(
                        b0_abs,
                        _interval_abs_upper(
                            np.asarray(db1_m[0], dtype=np.float64),
                            np.asarray(db1_m[1], dtype=np.float64),
                        )[None, :],
                        _interval_abs_upper(
                            np.asarray(db2_i[0], dtype=np.float64),
                            np.asarray(db2_i[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                    t_tot = _taylor2_abs_bound(
                        t0_abs,
                        _interval_abs_upper(
                            np.asarray(dt1_m[0], dtype=np.float64),
                            np.asarray(dt1_m[1], dtype=np.float64),
                        )[None, :],
                        _interval_abs_upper(
                            np.asarray(dt2_i[0], dtype=np.float64),
                            np.asarray(dt2_i[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                else:
                    db1_i = interval_subtract(
                        (cb_i1_l, cb_i1_h), (r1_i_lo[idx_k, :3], r1_i_hi[idx_k, :3])
                    )
                    dt1_i = interval_subtract(
                        (ct_i1_l, ct_i1_h), (r1_i_lo[idx_k, 3:], r1_i_hi[idx_k, 3:])
                    )
                    b_tot = _taylor1_abs_bound(
                        b0_abs,
                        _interval_abs_upper(
                            np.asarray(db1_i[0], dtype=np.float64),
                            np.asarray(db1_i[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                    t_tot = _taylor1_abs_bound(
                        t0_abs,
                        _interval_abs_upper(
                            np.asarray(dt1_i[0], dtype=np.float64),
                            np.asarray(dt1_i[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                pos_k = max(
                    float(_vec3_norm_upper_from_abs(b_tot)[0]),
                    float(_vec3_norm_upper_from_abs(t_tot)[0]),
                )
                if not math.isfinite(pos_k):
                    return (
                        "non-finite interval position error bound on curved neutral_curve"
                    )
                pos_b[g_idx] = pos_k

                # Normal error via 1st-order Taylor bound on N_act - N_ref at v=0 and v=1.
                cr_m = interval_subtract((ct_m0_l, ct_m0_h), (cb_m0_l, cb_m0_h))
                rr_m = interval_subtract(
                    (r0_m_lo[idx_k, 3:], r0_m_hi[idx_k, 3:]),
                    (r0_m_lo[idx_k, :3], r0_m_hi[idx_k, :3]),
                )
                n0_act_m = cross_iv(
                    cb_m1_l,
                    cb_m1_h,
                    np.asarray(cr_m[0], dtype=np.float64),
                    np.asarray(cr_m[1], dtype=np.float64),
                )
                n0_ref_m = cross_iv(
                    r1_m_lo[idx_k, :3],
                    r1_m_hi[idx_k, :3],
                    np.asarray(rr_m[0], dtype=np.float64),
                    np.asarray(rr_m[1], dtype=np.float64),
                )
                n1_act_m = cross_iv(
                    ct_m1_l,
                    ct_m1_h,
                    np.asarray(cr_m[0], dtype=np.float64),
                    np.asarray(cr_m[1], dtype=np.float64),
                )
                n1_ref_m = cross_iv(
                    r1_m_lo[idx_k, 3:],
                    r1_m_hi[idx_k, 3:],
                    np.asarray(rr_m[0], dtype=np.float64),
                    np.asarray(rr_m[1], dtype=np.float64),
                )
                dn0_m = interval_subtract(n0_act_m, n0_ref_m)
                dn1_m = interval_subtract(n1_act_m, n1_ref_m)
                dn0_m_abs = _interval_abs_upper(
                    np.asarray(dn0_m[0], dtype=np.float64),
                    np.asarray(dn0_m[1], dtype=np.float64),
                )[None, :]
                dn1_m_abs = _interval_abs_upper(
                    np.asarray(dn1_m[0], dtype=np.float64),
                    np.asarray(dn1_m[1], dtype=np.float64),
                )[None, :]
                if r2_i_lo is not None and r2_i_hi is not None:
                    cr_i = interval_subtract((ct_i0_l, ct_i0_h), (cb_i0_l, cb_i0_h))
                    cr_i1 = interval_subtract((ct_i1_l, ct_i1_h), (cb_i1_l, cb_i1_h))
                    rr_i = interval_subtract(
                        (r0_i_lo[idx_k, 3:], r0_i_hi[idx_k, 3:]),
                        (r0_i_lo[idx_k, :3], r0_i_hi[idx_k, :3]),
                    )
                    rr_i1 = interval_subtract(
                        (r1_i_lo[idx_k, 3:], r1_i_hi[idx_k, 3:]),
                        (r1_i_lo[idx_k, :3], r1_i_hi[idx_k, :3]),
                    )
                    dn0_act_d1 = interval_add(
                        cross_iv(
                            cb_i2_l,
                            cb_i2_h,
                            np.asarray(cr_i[0], dtype=np.float64),
                            np.asarray(cr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            cb_i1_l,
                            cb_i1_h,
                            np.asarray(cr_i1[0], dtype=np.float64),
                            np.asarray(cr_i1[1], dtype=np.float64),
                        ),
                    )
                    dn0_ref_d1 = interval_add(
                        cross_iv(
                            r2_i_lo[idx_k, :3],
                            r2_i_hi[idx_k, :3],
                            np.asarray(rr_i[0], dtype=np.float64),
                            np.asarray(rr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            r1_i_lo[idx_k, :3],
                            r1_i_hi[idx_k, :3],
                            np.asarray(rr_i1[0], dtype=np.float64),
                            np.asarray(rr_i1[1], dtype=np.float64),
                        ),
                    )
                    dn1_act_d1 = interval_add(
                        cross_iv(
                            ct_i2_l,
                            ct_i2_h,
                            np.asarray(cr_i[0], dtype=np.float64),
                            np.asarray(cr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            ct_i1_l,
                            ct_i1_h,
                            np.asarray(cr_i1[0], dtype=np.float64),
                            np.asarray(cr_i1[1], dtype=np.float64),
                        ),
                    )
                    dn1_ref_d1 = interval_add(
                        cross_iv(
                            r2_i_lo[idx_k, 3:],
                            r2_i_hi[idx_k, 3:],
                            np.asarray(rr_i[0], dtype=np.float64),
                            np.asarray(rr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            r1_i_lo[idx_k, 3:],
                            r1_i_hi[idx_k, 3:],
                            np.asarray(rr_i1[0], dtype=np.float64),
                            np.asarray(rr_i1[1], dtype=np.float64),
                        ),
                    )
                    dn0_d1 = interval_subtract(dn0_act_d1, dn0_ref_d1)
                    dn1_d1 = interval_subtract(dn1_act_d1, dn1_ref_d1)
                    n0_tot = _taylor1_abs_bound(
                        dn0_m_abs,
                        _interval_abs_upper(
                            np.asarray(dn0_d1[0], dtype=np.float64),
                            np.asarray(dn0_d1[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                    n1_tot = _taylor1_abs_bound(
                        dn1_m_abs,
                        _interval_abs_upper(
                            np.asarray(dn1_d1[0], dtype=np.float64),
                            np.asarray(dn1_d1[1], dtype=np.float64),
                        )[None, :],
                        h_k,
                    )
                else:
                    cr_i = interval_subtract((ct_i0_l, ct_i0_h), (cb_i0_l, cb_i0_h))
                    rr_i = interval_subtract(
                        (r0_i_lo[idx_k, 3:], r0_i_hi[idx_k, 3:]),
                        (r0_i_lo[idx_k, :3], r0_i_hi[idx_k, :3]),
                    )
                    dn0_i = interval_subtract(
                        cross_iv(
                            cb_i1_l,
                            cb_i1_h,
                            np.asarray(cr_i[0], dtype=np.float64),
                            np.asarray(cr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            r1_i_lo[idx_k, :3],
                            r1_i_hi[idx_k, :3],
                            np.asarray(rr_i[0], dtype=np.float64),
                            np.asarray(rr_i[1], dtype=np.float64),
                        ),
                    )
                    dn1_i = interval_subtract(
                        cross_iv(
                            ct_i1_l,
                            ct_i1_h,
                            np.asarray(cr_i[0], dtype=np.float64),
                            np.asarray(cr_i[1], dtype=np.float64),
                        ),
                        cross_iv(
                            r1_i_lo[idx_k, 3:],
                            r1_i_hi[idx_k, 3:],
                            np.asarray(rr_i[0], dtype=np.float64),
                            np.asarray(rr_i[1], dtype=np.float64),
                        ),
                    )
                    n0_tot = _interval_abs_upper(
                        np.asarray(dn0_i[0], dtype=np.float64),
                        np.asarray(dn0_i[1], dtype=np.float64),
                    )[None, :]
                    n1_tot = _interval_abs_upper(
                        np.asarray(dn1_i[0], dtype=np.float64),
                        np.asarray(dn1_i[1], dtype=np.float64),
                    )[None, :]
                ndiff_k = max(
                    float(_vec3_norm_upper_from_abs(n0_tot)[0]),
                    float(_vec3_norm_upper_from_abs(n1_tot)[0]),
                )
                ang_b[g_idx] = _normal_angle_upper_bound(float(jac_b[g_idx]), ndiff_k)

        pos_err = float(np.max(pos_b))
        ang_err = float(np.max(ang_b))
        jac_lb = float(np.min(jac_b))
        if (
            pos_err <= policy.position_tolerance
            and ang_err <= policy.angular_tolerance
            and (not policy.require_regularity_proof or jac_lb > 0.0)
        ):
            break
        if len(intervals) >= max_intervals:
            break
        next_intervals: list[tuple[float, float]] = []
        for idx, (lo, hi) in enumerate(intervals):
            needs_split = (
                float(pos_b[idx]) > policy.position_tolerance
                or float(ang_b[idx]) > policy.angular_tolerance
                or (policy.require_regularity_proof and float(jac_b[idx]) <= 0.0)
            )
            if (
                needs_split
                and len(next_intervals) + (len(intervals) - idx) < max_intervals
            ):
                mid = 0.5 * (lo + hi)
                if lo < mid < hi:
                    next_intervals.extend(((lo, mid), (mid, hi)))
                    continue
            next_intervals.append((lo, hi))
        if len(next_intervals) == len(intervals):
            break
        intervals = next_intervals
    return pos_err, ang_err, jac_lb


def _fit_ruled_draft_surface(
    curve: AbstractCurve,
    ctx: _CurvedFaceContext,
    n_face: np.ndarray,
    pull_unit: np.ndarray,
    draft_angle: float,
    policy: CertifiedApproximationPolicy,
    /,
) -> _RuledDraftFit | str:
    """Fit and certify ruled draft surface S(u, v) = C(u) + (z_v - z(u)) * (d + gamma * m(u))."""
    curve_jac = jax.jacfwd(curve.evaluate)
    sin_alpha = math.sin(draft_angle)
    sin_alpha_sq = sin_alpha * sin_alpha
    constant_m = float(binary64_norm(ctx.m_start - ctx.m_end)) <= 1.0e-12
    span_u = ctx.u1 - ctx.u0

    def m_unit_host(u_val: float, /) -> np.ndarray | None:
        if constant_m:
            return ctx.m_start
        s = (u_val - ctx.u0) / span_u
        m_blend = (1.0 - s) * ctx.m_start + s * ctx.m_end
        m_len = float(binary64_norm(m_blend))
        if not math.isfinite(m_len) or m_len <= 1.0e-9:
            return None
        return m_blend / m_len

    gamma_req = 0.0
    for u_val in np.linspace(ctx.u0, ctx.u1, 65, dtype=np.float64):
        m_u = m_unit_host(float(u_val))
        if m_u is None:
            return "degenerate inward blend direction along curved neutral_curve"
        tan = np.asarray(
            curve_jac(jnp.asarray(float(u_val), dtype=jnp.float64)), dtype=np.float64
        )
        t_z = float(binary64_dot(tan, pull_unit))
        t_horiz = tan - t_z * pull_unit
        t_h_norm = float(binary64_norm(t_horiz))
        if t_h_norm <= 1.0e-9:
            return "neutral_curve becomes vertical along pull_direction"
        e_t = t_horiz / t_h_norm
        c_m = float(binary64_dot(m_u, e_t))
        s_m_sq = max(0.0, 1.0 - c_m * c_m)
        if s_m_sq <= 1.0e-12:
            return "inward draft ruling becomes tangent to neutral_curve"
        k_pad = (abs(t_z) / t_h_norm) * 1.02 + 1.0e-6
        coeff_a = s_m_sq * (1.0 - sin_alpha_sq) - sin_alpha_sq * k_pad * k_pad
        if coeff_a <= 1.0e-9:
            return "neutral_curve slope is too steep to achieve the requested draft_angle"
        b_abs = sin_alpha_sq * k_pad * abs(c_m)
        gamma_i = (b_abs + math.sqrt(b_abs * b_abs + coeff_a * sin_alpha_sq)) / coeff_a
        gamma_req = max(gamma_req, gamma_i)
    gamma = gamma_req * 1.01 if not constant_m else gamma_req

    pull_jnp = jnp.asarray(pull_unit, dtype=jnp.float64)
    m_start_jnp = jnp.asarray(ctx.m_start, dtype=jnp.float64)
    m_end_jnp = jnp.asarray(ctx.m_end, dtype=jnp.float64)

    def eval_rails(u_arr: Array, /) -> tuple[Array, Array]:
        pt = curve.evaluate(u_arr)
        z_val = jnp.dot(pt, pull_jnp)
        if constant_m:
            ruling = pull_jnp + gamma * m_start_jnp
        else:
            s = (u_arr - ctx.u0) / span_u
            m_blend = (1.0 - s) * m_start_jnp + s * m_end_jnp
            ruling = pull_jnp + gamma * (m_blend / jnp.linalg.norm(m_blend))
        return pt + (ctx.z_bot - z_val) * ruling, pt + (ctx.z_top - z_val) * ruling

    def eval_surface(uv_arr: Array, /) -> Array:
        p_bot, p_top = eval_rails(uv_arr[0])
        return (1.0 - uv_arr[1]) * p_bot + uv_arr[1] * p_top

    surface_jac = jax.jacfwd(eval_surface)
    mid_uv = jnp.asarray((0.5 * (ctx.u0 + ctx.u1), 0.5), dtype=jnp.float64)
    mid_jac = np.asarray(surface_jac(mid_uv), dtype=np.float64)
    mid_normal = np.cross(mid_jac[:, 0], mid_jac[:, 1])
    if float(binary64_norm(mid_normal)) <= 1.0e-12:
        return "analytic ruled draft surface is singular at midpoint"
    patch_orient = 1 if float(binary64_dot(mid_normal, n_face)) > 0.0 else -1

    # Fast exact path: when inward blend direction is constant and neutral_curve is a
    # uniform-weight B-spline within policy degree/span limits, affine control-point
    # transport reproduces the analytic ruled surface up to IEEE-754 rounding.
    if (
        constant_m
        and isinstance(curve, BSplineCurve)
        and curve.degree <= policy.max_degree
        and (np.unique(np.asarray(curve.knots, dtype=np.float64)).shape[0] - 1)
        <= policy.max_spans
    ):
        exact_fit = _certify_exact_bspline_ruled_draft(
            curve, ctx, pull_unit, gamma, patch_orient
        )
        if (
            exact_fit is not None
            and exact_fit.position_bound <= policy.position_tolerance
            and exact_fit.angular_bound <= policy.angular_tolerance
            and (
                not policy.require_regularity_proof
                or exact_fit.minimum_jacobian_lower_bound > 0.0
            )
        ):
            return exact_fit

    # Prepare reference interval evaluators once outside the span-refinement loop.
    def eval_ref_stacked(u_arr: Array, /) -> Array:
        pb, pt = eval_rails(u_arr[0])
        return jnp.concatenate((pb, pt), axis=0)

    try:
        p_ref0 = prepare_interval_function(eval_ref_stacked, 1, batch_capacity=256)
        p_ref1 = prepare_interval_function(
            jax.jacfwd(eval_ref_stacked), 1, batch_capacity=256
        )
    except (IntervalExtensionError, NotImplementedError, ValueError) as error:
        return (
            f"certified interval enclosure unavailable for curved neutral_curve: {error}"
        )
    try:
        p_ref2: PreparedIntervalFunction | None = prepare_interval_function(
            jax.jacfwd(jax.jacfwd(eval_ref_stacked)), 1, batch_capacity=256
        )
    except (IntervalExtensionError, NotImplementedError, ValueError):
        p_ref2 = None
    ref_programs = (p_ref0, p_ref1, p_ref2)

    degree = min(3, policy.max_degree)
    n_spans = 4
    best: _RuledDraftFit | None = None

    while n_spans <= policy.max_spans:
        knots = _clamped_uniform_knots(degree, n_spans, ctx.u0, ctx.u1)
        n_ctrl = knots.shape[0] - degree - 1
        greville = np.asarray(
            [float(np.mean(knots[i + 1 : i + 1 + degree])) for i in range(n_ctrl)],
            dtype=np.float64,
        )
        greville[0], greville[-1] = ctx.u0, ctx.u1
        bot_pts = np.empty((n_ctrl, 3), dtype=np.float64)
        top_pts = np.empty((n_ctrl, 3), dtype=np.float64)
        for idx, u_val in enumerate(greville):
            pb, pt = eval_rails(jnp.asarray(float(u_val), dtype=jnp.float64))
            bot_pts[idx] = np.asarray(pb, dtype=np.float64)
            top_pts[idx] = np.asarray(pt, dtype=np.float64)

        ctrl_bot = _fit_bspline_curve(greville, bot_pts, degree, knots)
        ctrl_top = _fit_bspline_curve(greville, top_pts, degree, knots)
        if ctrl_bot is None or ctrl_top is None:
            return "singular B-spline collocation during curved neutral_curve fit"
        ctrl_bot -= (ctrl_bot @ pull_unit - ctx.z_bot)[:, None] * pull_unit[None, :]
        ctrl_top -= (ctrl_top @ pull_unit - ctx.z_top)[:, None] * pull_unit[None, :]
        weights_u = np.ones((n_ctrl,), dtype=np.float64)
        c_bot = BSplineCurve(ctrl_bot, weights_u, knots, degree)
        c_top = BSplineCurve(ctrl_top, weights_u, knots, degree)
        patch = BSplineSurfacePatch(
            np.stack((ctrl_bot, ctrl_top), axis=1),
            np.ones((n_ctrl, 2), dtype=np.float64),
            knots,
            np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
            degree,
            1,
        )
        unique_knots = np.unique(knots)
        certified = _certify_ruled_fit_bounds(
            eval_rails,
            c_bot,
            c_top,
            patch,
            unique_knots,
            policy,
            ref_programs=ref_programs,
        )
        if isinstance(certified, str):
            return certified
        pos_err, ang_err, jac_lb = certified

        best = _RuledDraftFit(
            patch=patch,
            c_bot=c_bot,
            c_top=c_top,
            patch_orient=patch_orient,
            position_bound=pos_err,
            angular_bound=ang_err,
            minimum_jacobian_lower_bound=jac_lb,
        )
        if (
            pos_err <= policy.position_tolerance
            and ang_err <= policy.angular_tolerance
            and (not policy.require_regularity_proof or jac_lb > 0.0)
        ):
            break
        n_spans *= 2

    return best if best is not None else "curved neutral_curve ruled surface fit failed"


def _project_bspline_to_plane(
    plane: PlanePatch, bspline: BSplineCurve, /
) -> BSplineCurve | None:
    o_ex = _vec3_from_f64(np.asarray(plane.origin, dtype=np.float64))
    e1_ex = _vec3_from_f64(np.asarray(plane.first_axis, dtype=np.float64))
    e2_ex = _vec3_from_f64(np.asarray(plane.second_axis, dtype=np.float64))
    ctrl_2d_exact: list[tuple[Fraction, Fraction]] = []
    ctrl_2d_f64: list[tuple[float, float]] = []
    for row in np.asarray(bspline.control_points, dtype=np.float64):
        uv = _project_uv_exact(o_ex, e1_ex, e2_ex, _vec3_from_f64(row))
        if uv is None:
            return None
        ctrl_2d_exact.append(uv)
        ctrl_2d_f64.append((float(uv[0]), float(uv[1])))
    return BSplineCurve(
        np.asarray(ctrl_2d_f64, dtype=np.float64),
        np.asarray(bspline.weights, dtype=np.float64),
        np.asarray(bspline.knots, dtype=np.float64),
        bspline.degree,
        exact_control_points=tuple(ctrl_2d_exact),
        exact_weights=bspline.exact_weights,
        exact_knots=bspline.exact_knots,
    )


def _orient_bspline_edge(
    curve: BSplineCurve, forward: bool, u0: float, u1: float, /
) -> BSplineCurve:
    if forward:
        return curve
    ctrl_rev = np.asarray(curve.control_points, dtype=np.float64)[::-1]
    knots_rev = u0 + u1 - np.asarray(curve.knots, dtype=np.float64)[::-1]
    return BSplineCurve(
        ctrl_rev, np.asarray(curve.weights, dtype=np.float64), knots_rev, curve.degree
    )


def _extract_bezier_spans(bspline: BSplineCurve, /) -> list[np.ndarray]:
    """Decompose a clamped polynomial B-spline curve into exact Bézier control polygons."""
    p = bspline.degree
    knots = list(float(k) for k in np.asarray(bspline.knots, dtype=np.float64))
    ctrl = [
        np.asarray(row, dtype=np.float64).copy()
        for row in np.asarray(bspline.control_points, dtype=np.float64)
    ]
    u0, u1 = knots[p], knots[len(knots) - p - 1]
    interior: list[float] = []
    for k in knots[p + 1 : len(knots) - p - 1]:
        if k > u0 and k < u1 and (not interior or k > interior[-1] + 1.0e-15):
            interior.append(k)
    for t in interior:
        mult = sum(1 for k in knots if abs(k - t) <= 1.0e-15)
        for _ in range(max(0, p - mult)):
            # Boehm single knot insertion at t.
            span = max(i for i in range(len(knots) - 1) if knots[i] <= t)
            span = min(span, len(ctrl) - 1)
            new_ctrl = list(ctrl[: span - p + 1])
            for i in range(span - p + 1, span + 1):
                denom = knots[i + p] - knots[i]
                alpha = (t - knots[i]) / denom if denom > 0.0 else 0.0
                new_ctrl.append((1.0 - alpha) * ctrl[i - 1] + alpha * ctrl[i])
            new_ctrl.extend(ctrl[span:])
            knots.insert(span + 1, t)
            ctrl = new_ctrl
    spans: list[np.ndarray] = []
    n_spans = (len(ctrl) - 1) // p if p > 0 else 0
    for s in range(n_spans):
        spans.append(np.stack(ctrl[s * p : (s + 1) * p + 1], axis=0))
    return spans


def _de_casteljau_split(ctrl: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Split a Bézier control polygon at midpoint t = 0.5."""
    p = ctrl.shape[0] - 1
    work = ctrl.copy()
    left = [work[0].copy()]
    right = [work[p].copy()]
    for r in range(1, p + 1):
        work = 0.5 * (work[:-1] + work[1:])
        left.append(work[0].copy())
        right.append(work[-1].copy())
    right.reverse()
    return np.stack(left, axis=0), np.stack(right, axis=0)


def _bezier2_is_monotone(ctrl: np.ndarray, direction: np.ndarray, /) -> bool:
    diffs = ctrl[1:] - ctrl[:-1]
    dots = diffs @ direction
    return bool(np.all(dots > 1.0e-12 * float(np.linalg.norm(direction))))


def _bezier2_spans_disjoint(
    a_ctrl: np.ndarray, b_ctrl: np.ndarray, max_depth: int = 8, /
) -> bool:
    stack: list[tuple[np.ndarray, np.ndarray, int]] = [(a_ctrl, b_ctrl, 0)]
    pad = 1.0e-12
    while stack:
        ca, cb, depth = stack.pop()
        a_lo, a_hi = np.min(ca, axis=0), np.max(ca, axis=0)
        b_lo, b_hi = np.min(cb, axis=0), np.max(cb, axis=0)
        if np.any(a_hi + pad < b_lo) or np.any(b_hi + pad < a_lo):
            continue
        if depth >= max_depth:
            return False
        la, ra = _de_casteljau_split(ca)
        lb, rb = _de_casteljau_split(cb)
        stack.extend(
            (
                (la, lb, depth + 1),
                (la, rb, depth + 1),
                (ra, lb, depth + 1),
                (ra, rb, depth + 1),
            )
        )
    return True


def _bezier2_disjoint_from_segment(
    ctrl: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    *,
    shared_start: bool = False,
    shared_end: bool = False,
    max_depth: int = 8,
) -> bool:
    seg_vec = seg_b - seg_a
    seg_len = float(np.linalg.norm(seg_vec))
    if seg_len <= 1.0e-15:
        return False
    seg_dir = seg_vec / seg_len
    seg_n = np.asarray((-seg_dir[1], seg_dir[0]), dtype=np.float64)
    s_lo = np.minimum(seg_a, seg_b)
    s_hi = np.maximum(seg_a, seg_b)
    pad = 1.0e-12 * max(1.0, seg_len)

    def strictly_separated(box_ctrl: np.ndarray) -> bool:
        c_lo, c_hi = np.min(box_ctrl, axis=0), np.max(box_ctrl, axis=0)
        if np.any(c_hi + pad < s_lo) or np.any(s_hi + pad < c_lo):
            return True
        perp = (box_ctrl - seg_a) @ seg_n
        if float(np.min(perp)) > pad or float(np.max(perp)) < -pad:
            return True
        along = (box_ctrl - seg_a) @ seg_dir
        return float(np.max(along)) < -pad or float(np.min(along)) > seg_len + pad

    stack: list[tuple[np.ndarray, bool, bool, int]] = [
        (ctrl, shared_start, shared_end, 0)
    ]
    while stack:
        cur, has_s, has_e, depth = stack.pop()
        if not has_s and not has_e and strictly_separated(cur):
            continue
        if (has_s or has_e) and not (has_s and has_e):
            # If every derivative vector moves strictly away from the segment line
            # (constant sign of perp(diff)), the curve cannot re-hit the segment.
            diffs = cur[1:] - cur[:-1]
            perp_d = diffs @ seg_n
            if float(np.min(perp_d)) > pad or float(np.max(perp_d)) < -pad:
                continue
        if depth >= max_depth:
            return False
        left, right = _de_casteljau_split(cur)
        stack.append((left, has_s, False, depth + 1))
        stack.append((right, False, has_e, depth + 1))
    return True


def _bezier2_green_area_contrib(ctrl: np.ndarray, /) -> float:
    """Exact integral 0.5 * int_0^1 (x(t) y'(t) - y(t) x'(t)) dt for a Bézier span."""
    p = ctrl.shape[0] - 1
    nodes, weights = np.polynomial.legendre.leggauss(p + 1)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    total = 0.0
    for t_val, w_val in zip(ts, ws, strict=True):
        # Evaluate B(t) and B'(t) via de Casteljau.
        work = ctrl.copy()
        for _ in range(p - 1):
            work = (1.0 - t_val) * work[:-1] + t_val * work[1:]
        if p >= 1:
            deriv = p * (work[1] - work[0])
            pt = (1.0 - t_val) * work[0] + t_val * work[1]
            total += float(w_val) * float(pt[0] * deriv[1] - pt[1] * deriv[0])
    return 0.5 * total


def _certify_curved_cap_trim_2d(
    pcurve_2d: BSplineCurve,
    rail_sense: int,
    other_segments: list[tuple[np.ndarray, np.ndarray, bool, bool]],
    expected_sign: int,
    face_idx: int,
    /,
) -> str | None:
    """Certify that a curved cap boundary is simple, disjoint from all other cap edges, and keeps area sign."""
    spans = _extract_bezier_spans(pcurve_2d)
    if not spans:
        return f"curved cap {face_idx} rail has no Bézier spans"
    for s_idx, span in enumerate(spans):
        chord = span[-1] - span[0]
        if float(np.linalg.norm(chord)) <= 1.0e-12:
            return f"curved cap {face_idx} rail span {s_idx} collapsed"
        if not _bezier2_is_monotone(span, chord):
            # Subdivide once to handle gentle inflections; refuse loops/cusps.
            left, right = _de_casteljau_split(span)
            if not (
                _bezier2_is_monotone(left, left[-1] - left[0])
                and _bezier2_is_monotone(right, right[-1] - right[0])
            ):
                return f"curved cap {face_idx} rail span {s_idx} is non-monotone or self-intersecting"
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if j == i + 1:
                comb = (spans[i][-1] - spans[i][0]) + (spans[j][-1] - spans[j][0])
                if float(np.linalg.norm(comb)) <= 1.0e-12 or not (
                    _bezier2_is_monotone(spans[i], comb)
                    and _bezier2_is_monotone(spans[j], comb)
                ):
                    return f"curved cap {face_idx} adjacent rail spans fold back"
            elif not _bezier2_spans_disjoint(spans[i], spans[j]):
                return f"curved cap {face_idx} rail self-intersects"
    for seg_a, seg_b, touches_start, touches_end in other_segments:
        for s_idx, span in enumerate(spans):
            if not _bezier2_disjoint_from_segment(
                span,
                seg_a,
                seg_b,
                shared_start=(touches_start and s_idx == 0),
                shared_end=(touches_end and s_idx == len(spans) - 1),
            ):
                return (
                    f"curved cap {face_idx} rail intersects or fails clearance "
                    "against another cap boundary edge"
                )
    # Green's theorem area sign check for the outer cap loop.
    area = 0.0
    for span in spans:
        area += float(rail_sense) * _bezier2_green_area_contrib(span)
    for seg_a, seg_b, _, _ in other_segments:
        area += 0.5 * float(seg_a[0] * seg_b[1] - seg_b[0] * seg_a[1])
    if (area > 1.0e-12) != (expected_sign > 0):
        return f"curved cap {face_idx} trim inverted or collapsed (area={area:.6g})"
    return None


def _certify_ruled_patch_clearance_3d(
    c_bot: BSplineCurve,
    c_top: BSplineCurve,
    non_adjacent_faces: list[tuple[int, _Vec3, Fraction, tuple[tuple[_Vec3, ...], ...]]],
    /,
) -> str | None:
    """Certify 3D global clearance between ruled B-spline spans and every non-adjacent planar face."""
    bot_spans = _extract_bezier_spans(c_bot)
    top_spans = _extract_bezier_spans(c_top)
    if len(bot_spans) != len(top_spans) or not bot_spans:
        return "ruled draft patch rail spans are mismatched"
    pad = 1.0e-11
    for face_idx, normal_ex, height_ex, loops3 in non_adjacent_faces:
        f_pts = np.asarray(
            [_vec3_to_f64(pt) for loop in loops3 for pt in loop], dtype=np.float64
        )
        f_lo, f_hi = np.min(f_pts, axis=0), np.max(f_pts, axis=0)
        n_f64 = _vec3_to_f64(normal_ex)
        n_len = float(binary64_norm(n_f64))
        n_unit = n_f64 / n_len
        h_unit = float(height_ex) / n_len
        plane_pad = 1.0e-11 * max(1.0, abs(h_unit), float(np.max(f_hi - f_lo)))
        for b_span, t_span in zip(bot_spans, top_spans, strict=True):
            stack: list[tuple[np.ndarray, np.ndarray, int]] = [(b_span, t_span, 0)]
            while stack:
                cb, ct, depth = stack.pop()
                hull = np.concatenate((cb, ct), axis=0)
                h_lo, h_hi = np.min(hull, axis=0), np.max(hull, axis=0)
                if np.any(h_hi + pad < f_lo) or np.any(f_hi + pad < h_lo):
                    continue
                dists = hull @ n_unit - h_unit
                if float(np.min(dists)) > plane_pad or float(np.max(dists)) < -plane_pad:
                    continue
                if depth >= 8:
                    return (
                        f"curved neutral_curve draft surface intersects or fails 3D clearance "
                        f"against non-adjacent face {face_idx}"
                    )
                lb, rb = _de_casteljau_split(cb)
                lt, rt = _de_casteljau_split(ct)
                stack.append((lb, lt, depth + 1))
                stack.append((rb, rt, depth + 1))
    return None


def _assemble_curved_neutral_brep(
    model: BRepModel,
    carriers: tuple[PlanePatch, ...],
    src_vertices: tuple[_Vec3, ...],
    src_planes: tuple[_Plane, ...],
    ctx: _CurvedFaceContext,
    fit: _RuledDraftFit,
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepModel | str:
    geometry = model.geometry
    v_sb = _vec3_from_f64(np.asarray(fit.c_bot.control_points[0], dtype=np.float64))
    v_eb = _vec3_from_f64(np.asarray(fit.c_bot.control_points[-1], dtype=np.float64))
    v_st = _vec3_from_f64(np.asarray(fit.c_top.control_points[0], dtype=np.float64))
    v_et = _vec3_from_f64(np.asarray(fit.c_top.control_points[-1], dtype=np.float64))

    bot_verts = set(geometry.edge_vertices[ctx.edge_bot_src])
    top_verts = set(geometry.edge_vertices[ctx.edge_top_src])
    start_verts = set(geometry.edge_vertices[ctx.edge_start_src])
    end_verts = set(geometry.edge_vertices[ctx.edge_end_src])
    v_sb_idx = next(iter(bot_verts & start_verts))
    v_eb_idx = next(iter(bot_verts & end_verts))
    v_st_idx = next(iter(top_verts & start_verts))
    v_et_idx = next(iter(top_verts & end_verts))

    new_verts = list(src_vertices)
    new_verts[v_sb_idx], new_verts[v_eb_idx] = v_sb, v_eb
    new_verts[v_st_idx], new_verts[v_et_idx] = v_st, v_et
    new_verts_tuple = tuple(new_verts)

    # 1. Verify non-collapse & non-reversal of all linear edges.
    for e_i, (a, b) in enumerate(geometry.edge_vertices):
        if e_i in (ctx.edge_bot_src, ctx.edge_top_src):
            continue
        if new_verts_tuple[a] == new_verts_tuple[b]:
            return f"curved neutral_curve collapse: edge {e_i} vanished"
        if e_i not in (ctx.edge_start_src, ctx.edge_end_src):
            old_d = _sub3(src_vertices[b], src_vertices[a])
            new_d = _sub3(new_verts_tuple[b], new_verts_tuple[a])
            if _dot3(old_d, new_d) <= 0:
                return f"curved neutral_curve collapse: adjacent edge {e_i} reversed direction"

    bot_forward = geometry.edge_vertices[ctx.edge_bot_src] == (v_sb_idx, v_eb_idx)
    top_forward = geometry.edge_vertices[ctx.edge_top_src] == (v_st_idx, v_et_idx)
    c_bot_edge = _orient_bspline_edge(fit.c_bot, bot_forward, ctx.u0, ctx.u1)
    c_top_edge = _orient_bspline_edge(fit.c_top, top_forward, ctx.u0, ctx.u1)

    # 2. Validate 2D trims on all planar faces (both purely-linear and curved-rail caps)
    #    and 3D global clearance of linear faces and the ruled B-spline patch.
    mat_orients = _material_orientations(model)
    adjacent_faces = {
        ctx.face_idx,
        ctx.cap_bot_f,
        ctx.cap_top_f,
        *(
            f
            for f in geometry.topology.edge_faces[ctx.edge_start_src]
            if f != ctx.face_idx
        ),
        *(f for f in geometry.topology.edge_faces[ctx.edge_end_src] if f != ctx.face_idx),
    }
    linear_face_vloops: list[tuple[tuple[int, ...], ...]] = []
    linear_face_planes: list[_Plane] = []
    non_adjacent_faces: list[
        tuple[int, _Vec3, Fraction, tuple[tuple[_Vec3, ...], ...]]
    ] = []

    for f_i, loops in enumerate(geometry.face_loops):
        if f_i == ctx.face_idx:
            continue
        patch = carriers[f_i]
        o_ex = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        e1_ex = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        e2_ex = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        has_curved_rail = f_i in (ctx.cap_bot_f, ctx.cap_top_f)
        if not has_curved_rail:
            v_loops: list[tuple[int, ...]] = []
            uv_loops: list[tuple[_Vec2, ...]] = []
            expected_signs: list[int] = []
            for loop in loops:
                v_ring: list[int] = []
                uv_new_ring: list[_Vec2] = []
                uv_old_ring: list[_Vec2] = []
                for ce in loop:
                    e_i = geometry.coedge_edges[ce]
                    s_i = geometry.coedge_senses[ce]
                    v_i = geometry.edge_vertices[e_i][0 if s_i == 1 else 1]
                    uv_n = _project_uv_exact(o_ex, e1_ex, e2_ex, new_verts_tuple[v_i])
                    uv_o = _project_uv_exact(o_ex, e1_ex, e2_ex, src_vertices[v_i])
                    if uv_n is None or uv_o is None:
                        return f"failed to project face {f_i} during curved draft clearance check"
                    v_ring.append(v_i)
                    uv_new_ring.append(uv_n)
                    uv_old_ring.append(uv_o)
                v_loops.append(tuple(v_ring))
                uv_loops.append(tuple(uv_new_ring))
                expected_signs.append(1 if _signed_area2(tuple(uv_old_ring)) > 0 else -1)
            if not _loops_valid2(tuple(uv_loops), tuple(expected_signs)):
                return f"curved neutral_curve collapse: face {f_i} trim loop inverted or self-intersects"
            v_loops_t = tuple(v_loops)
            linear_face_vloops.append(v_loops_t)
            linear_face_planes.append(src_planes[f_i])
            if f_i not in adjacent_faces:
                loops3 = tuple(
                    tuple(new_verts_tuple[v] for v in v_loop) for v_loop in v_loops_t
                )
                non_adjacent_faces.append(
                    (f_i, src_planes[f_i][0], src_planes[f_i][1], loops3)
                )
        else:
            rail_edge = ctx.edge_bot_src if f_i == ctx.cap_bot_f else ctx.edge_top_src
            rail_3d = c_bot_edge if f_i == ctx.cap_bot_f else c_top_edge
            rail_2d = _project_bspline_to_plane(patch, rail_3d)
            if rail_2d is None:
                return f"failed to project rail edge {rail_edge} to cap face {f_i}"
            rail_v0, rail_v1 = geometry.edge_vertices[rail_edge]
            # Source outer loop sign.
            src_outer_uv: list[_Vec2] = []
            for ce in loops[0]:
                e_i = geometry.coedge_edges[ce]
                s_i = geometry.coedge_senses[ce]
                v_i = geometry.edge_vertices[e_i][0 if s_i == 1 else 1]
                uv_o = _project_uv_exact(o_ex, e1_ex, e2_ex, src_vertices[v_i])
                if uv_o is None:
                    return f"failed to verify source cap orientation on face {f_i}"
                src_outer_uv.append(uv_o)
            expected_cap_sign = 1 if _signed_area2(tuple(src_outer_uv)) > 0 else -1
            rail_sense = 0
            other_segments: list[tuple[np.ndarray, np.ndarray, bool, bool]] = []
            for loop_idx, loop in enumerate(loops):
                for ce in loop:
                    e_i = geometry.coedge_edges[ce]
                    s_i = geometry.coedge_senses[ce]
                    if e_i == rail_edge:
                        rail_sense = s_i
                        continue
                    va, vb = geometry.edge_vertices[e_i]
                    v_s, v_e = (va, vb) if s_i == 1 else (vb, va)
                    uv_a = _project_uv_exact(o_ex, e1_ex, e2_ex, new_verts_tuple[v_s])
                    uv_b = _project_uv_exact(o_ex, e1_ex, e2_ex, new_verts_tuple[v_e])
                    if uv_a is None or uv_b is None:
                        return f"failed to project cap edge {e_i} on face {f_i}"
                    pa = np.asarray((float(uv_a[0]), float(uv_a[1])), dtype=np.float64)
                    pb = np.asarray((float(uv_b[0]), float(uv_b[1])), dtype=np.float64)
                    if loop_idx == 0:
                        touches_s = (v_s == rail_v0) or (v_e == rail_v0)
                        touches_e = (v_s == rail_v1) or (v_e == rail_v1)
                        other_segments.append((pa, pb, touches_s, touches_e))
                    else:
                        # Inner loop edges must be strictly disjoint from the curved rail.
                        for span in _extract_bezier_spans(rail_2d):
                            if not _bezier2_disjoint_from_segment(span, pa, pb):
                                return (
                                    f"curved neutral_curve collapse: rail on cap face {f_i} "
                                    "collides with inner hole loop"
                                )
            if rail_sense == 0:
                return f"rail edge {rail_edge} missing from cap face {f_i}"
            cap_err = _certify_curved_cap_trim_2d(
                rail_2d, rail_sense, other_segments, expected_cap_sign, f_i
            )
            if cap_err is not None:
                return cap_err

    linear_edges = tuple(
        pair
        for e_i, pair in enumerate(geometry.edge_vertices)
        if e_i not in (ctx.edge_bot_src, ctx.edge_top_src)
    )
    linear_clearance = _check_global_clearance(
        new_verts_tuple,
        linear_edges,
        tuple(linear_face_vloops),
        tuple(linear_face_planes),
    )
    if linear_clearance is not None:
        return linear_clearance

    ruled_clearance = _certify_ruled_patch_clearance_3d(
        fit.c_bot, fit.c_top, non_adjacent_faces
    )
    if ruled_clearance is not None:
        return ruled_clearance

    builder = _Builder()
    for pt in new_verts_tuple:
        builder.vertex(_vec3_to_f64(pt), exact_point=pt)
    for e_i, (a, b) in enumerate(geometry.edge_vertices):
        if e_i == ctx.edge_bot_src:
            builder.edge(c_bot_edge, ctx.u0, ctx.u1, a, b)
        elif e_i == ctx.edge_top_src:
            builder.edge(c_top_edge, ctx.u0, ctx.u1, a, b)
        else:
            builder.edge(
                ExactLineCurve(new_verts_tuple[a], new_verts_tuple[b]), 0.0, 1.0, a, b
            )

    for f_i, loops in enumerate(geometry.face_loops):
        if f_i == ctx.face_idx:
            start_v0, start_v1 = geometry.edge_vertices[ctx.edge_start_src]
            end_v0, end_v1 = geometry.edge_vertices[ctx.edge_end_src]
            pc_bot = (
                LineCurve((0.0, 0.0), (1.0, 0.0))
                if bot_forward
                else LineCurve((ctx.u0 + ctx.u1, 0.0), (-1.0, 0.0))
            )
            pc_top = (
                LineCurve((0.0, 1.0), (1.0, 0.0))
                if top_forward
                else LineCurve((ctx.u0 + ctx.u1, 1.0), (-1.0, 0.0))
            )
            end_up = (end_v0, end_v1) == (v_eb_idx, v_et_idx)
            pc_end = (
                LineCurve((ctx.u1, 0.0), (0.0, 1.0))
                if end_up
                else LineCurve((ctx.u1, 1.0), (0.0, -1.0))
            )
            start_down = (start_v0, start_v1) == (v_st_idx, v_sb_idx)
            pc_start = (
                LineCurve((ctx.u0, 1.0), (0.0, -1.0))
                if start_down
                else LineCurve((ctx.u0, 0.0), (0.0, 1.0))
            )
            s_bot = 1 if bot_forward else -1
            s_end = 1 if end_up else -1
            s_top = -1 if top_forward else 1
            s_start = 1 if start_down else -1
            cap_bot_edge_sense = next(
                geometry.coedge_senses[ce]
                for loop in geometry.face_loops[ctx.cap_bot_f]
                for ce in loop
                if geometry.coedge_edges[ce] == ctx.edge_bot_src
            )
            expected_bot_wall_sense = (
                -cap_bot_edge_sense * int(mat_orients[ctx.cap_bot_f]) * fit.patch_orient
            )
            if s_bot == expected_bot_wall_sense:
                wall_loop = [
                    builder.coedge(ctx.edge_bot_src, s_bot, pc_bot),
                    builder.coedge(ctx.edge_end_src, s_end, pc_end),
                    builder.coedge(ctx.edge_top_src, s_top, pc_top),
                    builder.coedge(ctx.edge_start_src, s_start, pc_start),
                ]
            else:
                wall_loop = [
                    builder.coedge(ctx.edge_bot_src, -s_bot, pc_bot),
                    builder.coedge(ctx.edge_start_src, -s_start, pc_start),
                    builder.coedge(ctx.edge_top_src, -s_top, pc_top),
                    builder.coedge(ctx.edge_end_src, -s_end, pc_end),
                ]
            builder.face(
                fit.patch,
                np.asarray(((ctx.u0, 0.0), (ctx.u1, 1.0)), dtype=np.float64),
                fit.patch_orient,
                model.physical_tags[f_i],
                [wall_loop],
            )
            continue

        patch = carriers[f_i]
        o_ex = _vec3_from_f64(np.asarray(patch.origin, dtype=np.float64))
        e1_ex = _vec3_from_f64(np.asarray(patch.first_axis, dtype=np.float64))
        e2_ex = _vec3_from_f64(np.asarray(patch.second_axis, dtype=np.float64))
        uv_lo_u: list[float] = []
        uv_hi_u: list[float] = []
        uv_lo_v: list[float] = []
        uv_hi_v: list[float] = []
        ce_loops: list[list[int]] = []
        for loop in loops:
            ce_loop: list[int] = []
            for ce in loop:
                e_i = geometry.coedge_edges[ce]
                s_i = geometry.coedge_senses[ce]
                if e_i in (ctx.edge_bot_src, ctx.edge_top_src):
                    rail = c_bot_edge if e_i == ctx.edge_bot_src else c_top_edge
                    pcurve_2d = _project_bspline_to_plane(patch, rail)
                    if pcurve_2d is None:
                        return f"failed to project rail edge {e_i} to face {f_i}"
                    ce_loop.append(builder.coedge(e_i, s_i, pcurve_2d))
                    for row in pcurve_2d.exact_control_points:
                        u_ex = (
                            Fraction(float(row[0]))
                            if not isinstance(row[0], Fraction)
                            else row[0]
                        )
                        v_ex = (
                            Fraction(float(row[1]))
                            if not isinstance(row[1], Fraction)
                            else row[1]
                        )
                        uv_lo_u.append(fraction_down(u_ex))
                        uv_hi_u.append(fraction_up(u_ex))
                        uv_lo_v.append(fraction_down(v_ex))
                        uv_hi_v.append(fraction_up(v_ex))
                else:
                    a, b = geometry.edge_vertices[e_i]
                    uv0 = _project_uv_exact(o_ex, e1_ex, e2_ex, new_verts_tuple[a])
                    uv1 = _project_uv_exact(o_ex, e1_ex, e2_ex, new_verts_tuple[b])
                    if uv0 is None or uv1 is None:
                        return f"failed to project edge {e_i} on face {f_i}"
                    du_ex = (uv1[0] - uv0[0], uv1[1] - uv0[1])
                    u0_p, v0_p = float(uv0[0]), float(uv0[1])
                    du_p, dv_p = float(du_ex[0]), float(du_ex[1])
                    ce_loop.append(
                        builder.coedge(
                            e_i,
                            s_i,
                            LineCurve(
                                (u0_p, v0_p),
                                (du_p, dv_p),
                                origin_exact=uv0,
                                direction_exact=du_ex,
                            ),
                        )
                    )
                    for uv_pt in (uv0, uv1):
                        uv_lo_u.append(fraction_down(uv_pt[0]))
                        uv_hi_u.append(fraction_up(uv_pt[0]))
                        uv_lo_v.append(fraction_down(uv_pt[1]))
                        uv_hi_v.append(fraction_up(uv_pt[1]))
            ce_loops.append(ce_loop)
        bounds = np.asarray(
            ((min(uv_lo_u), min(uv_lo_v)), (max(uv_hi_u), max(uv_hi_v))),
            dtype=np.float64,
        )
        builder.face(
            patch, bounds, int(mat_orients[f_i]), model.physical_tags[f_i], ce_loops
        )

    # Compute endpoint-to-vertex gap bounds across both exact line and clamped B-spline edges.
    gap_rows: list[tuple[float, float]] = []
    for e_idx, (va, vb) in enumerate(builder.edge_vertices):
        c_idx = builder.edge_curves[e_idx]
        if c_idx < 0:
            gap_rows.append((0.0, 0.0))
            continue
        curve_e = builder.curves[c_idx]
        p_va = np.asarray(builder.vertices[va], dtype=np.float64)
        p_vb = np.asarray(builder.vertices[vb], dtype=np.float64)
        if isinstance(curve_e, BSplineCurve):
            c_pts = np.asarray(curve_e.control_points, dtype=np.float64)
            g0 = float(np.nextafter(binary64_norm(c_pts[0] - p_va), np.inf))
            g1 = float(np.nextafter(binary64_norm(c_pts[-1] - p_vb), np.inf))
            gap_rows.append((g0, g1))
        else:
            t0_e, t1_e = builder.edge_ranges[e_idx]
            p_e0 = np.asarray(
                curve_e.evaluate(jnp.asarray(t0_e, dtype=jnp.float64)), dtype=np.float64
            )
            p_e1 = np.asarray(
                curve_e.evaluate(jnp.asarray(t1_e, dtype=jnp.float64)), dtype=np.float64
            )
            g0 = float(np.nextafter(binary64_norm(p_e0 - p_va), np.inf))
            g1 = float(np.nextafter(binary64_norm(p_e1 - p_vb), np.inf))
            gap_rows.append((g0, g1))
    endpoint_gaps: tuple[tuple[float, float], ...] | None = (
        tuple(gap_rows) if any(max(pair) > 0.0 for pair in gap_rows) else None
    )
    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True,
        assembly_graph=geometry.assembly_graph,
        edge_vertex_gap_bounds=endpoint_gaps,
    )
    try:
        face_gaps = _certify_edge_face_gap_bounds(
            prov_geom, prov_patches, parameter_bounds=prov_bounds, exact_unsupported=True
        )
    except ValueError as error:
        return f"curved neutral_curve face-gap certification failed: {error}"
    published_gaps = (
        face_gaps if face_gaps is not None and any(g > 0.0 for g in face_gaps) else None
    )
    res_geom, patches, bounds, orientations, tags, trims = builder.geometry(
        solid=True,
        assembly_graph=geometry.assembly_graph,
        edge_vertex_gap_bounds=endpoint_gaps,
        edge_face_gap_bounds=published_gaps,
    )
    return assemble_brep_model(
        res_geom,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )


def _draft_curved_neutral_solid(
    model: BRepModel,
    requested_faces: tuple[BRepEntityId, ...],
    draft_indices: tuple[int, ...],
    spec: BRepDraftSpec,
    /,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> BRepDraftResult:
    """Draft one planar side face along a curved 3D neutral curve via certified-bounded
    ruled B-spline surface S(u, v) = (1 - v) C_bot(u) + v C_top(u)."""
    policy = spec.approximation
    if policy is None or policy.mode != "certified_bounded":
        return _refusal(
            "unsupported",
            "non-linear neutral_curve requires CertifiedApproximationPolicy(mode='certified_bounded')",
            model,
            requested_faces,
        )
    if len(draft_indices) != 1 or spec.neutral_curve is None:
        return _refusal(
            "unsupported",
            "curved neutral_curve draft currently supports drafting one planar side face",
            model,
            requested_faces,
        )
    data = _source_planar_data(model)
    if data is None:
        return _refusal(
            "unsupported",
            "curved neutral_curve draft requires a planar source solid",
            model,
            requested_faces,
        )
    carriers, src_vertices, src_planes, src_unit_normals, _ = data
    pull_unit = np.asarray(spec.pull_direction, dtype=np.float64)
    face_idx = draft_indices[0]

    ctx = _resolve_curved_face_context(
        model,
        face_idx,
        spec.neutral_curve,
        src_vertices,
        src_planes,
        src_unit_normals,
        pull_unit,
    )
    if isinstance(ctx, tuple):
        return _refusal(ctx[0], ctx[1], model, requested_faces)

    fit = _fit_ruled_draft_surface(
        spec.neutral_curve,
        ctx,
        src_unit_normals[face_idx],
        pull_unit,
        spec.draft_angle,
        policy,
    )
    if isinstance(fit, str):
        return _refusal("unresolved", fit, model, requested_faces)

    meets_policy = (
        fit.position_bound <= policy.position_tolerance
        and fit.angular_bound <= policy.angular_tolerance
        and (
            not policy.require_regularity_proof or fit.minimum_jacobian_lower_bound > 0.0
        )
    )
    if not meets_policy:
        failed_evidence = CertifiedApproximationEvidence(
            status="unresolved",
            operation="brep_draft_neutral_curve",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=fit.position_bound
            if math.isfinite(fit.position_bound)
            else 1.0e30,
            angular_bound=fit.angular_bound
            if math.isfinite(fit.angular_bound)
            else math.pi,
            minimum_jacobian_lower_bound=max(0.0, fit.minimum_jacobian_lower_bound),
            regularity_certified=fit.minimum_jacobian_lower_bound > 0.0,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=True,
            reason="ruled draft approximation exceeded policy tolerances within max_spans",
        )
        return _refusal(
            "unresolved",
            "curved neutral_curve approximation exceeded CertifiedApproximationPolicy bounds",
            model,
            requested_faces,
            evidence=failed_evidence,
        )

    drafted_model = _assemble_curved_neutral_brep(
        model,
        carriers,
        src_vertices,
        src_planes,
        ctx,
        fit,
        tessellation=tessellation,
        source_id=source_id,
    )
    if isinstance(drafted_model, str):
        failed_clearance_evidence = CertifiedApproximationEvidence(
            status="unresolved",
            operation="brep_draft_neutral_curve",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=fit.position_bound
            if math.isfinite(fit.position_bound)
            else 1.0e30,
            angular_bound=fit.angular_bound
            if math.isfinite(fit.angular_bound)
            else math.pi,
            minimum_jacobian_lower_bound=max(0.0, fit.minimum_jacobian_lower_bound),
            regularity_certified=fit.minimum_jacobian_lower_bound > 0.0,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=True,
            reason=drafted_model,
        )
        return _refusal(
            "unresolved",
            drafted_model,
            model,
            requested_faces,
            evidence=failed_clearance_evidence,
        )

    regularity_ok = fit.minimum_jacobian_lower_bound > 0.0
    evidence = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_draft_neutral_curve",
        source_revisions=(model.source_revision,),
        target_revision=drafted_model.source_revision,
        policy_id=policy.policy_id,
        position_bound=fit.position_bound,
        angular_bound=fit.angular_bound,
        minimum_jacobian_lower_bound=fit.minimum_jacobian_lower_bound,
        regularity_certified=regularity_ok,
        non_self_intersection_certified=regularity_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    if not evidence.within_policy(policy):
        return _refusal(
            "unresolved",
            "curved neutral_curve approximation evidence failed policy check",
            model,
            requested_faces,
            evidence=evidence,
        )
    images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(model.patches))},
        "edge": {i: i for i in range(model.topology.num_edges)},
        "vertex": {i: i for i in range(model.topology.num_vertices)},
    }
    return _certify_draft_model(
        model,
        drafted_model,
        requested_faces,
        (face_idx,),
        spec,
        images,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Public entrypoint


def _validate_requested_faces(
    model: BRepModel, faces: Sequence[BRepEntityId], spec: BRepDraftSpec, /
) -> tuple[tuple[BRepEntityId, ...], tuple[int, ...]]:
    requested = tuple(faces)
    if not requested:
        raise ValueError("brep_draft.faces must contain at least one face entity ID.")
    indices: list[int] = []
    seen: set[int] = set()
    for entity in requested:
        if not isinstance(entity, BRepEntityId):
            raise TypeError("brep_draft.faces must contain BRepEntityId values.")
        if entity.kind != "face":
            raise ValueError(
                f"brep_draft.faces requires face entities; got {entity.kind!r}."
            )
        if entity not in model.face_ids:
            raise ValueError(
                f"Requested face {entity!r} does not belong to the supplied BRepModel."
            )
        if entity.index in seen:
            raise ValueError(f"Duplicate face index {entity.index} in brep_draft.faces.")
        seen.add(entity.index)
        indices.append(entity.index)
    if isinstance(spec.neutral, DraftSteppedParting) and (
        len(spec.neutral.face_plane_indices) != len(requested)
    ):
        raise ValueError(
            "DraftSteppedParting.face_plane_indices length must match len(faces); "
            f"got {len(spec.neutral.face_plane_indices)} vs {len(requested)}."
        )
    return requested, tuple(indices)


@checked
def brep_draft(
    model: BRepModel,
    faces: Sequence[BRepEntityId],
    spec: BRepDraftSpec,
    /,
    *,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-draft",
) -> BRepDraftResult:
    """Draft selected faces of a closed B-Rep solid and certify positive draft angle.

    Supports exact analytic planar side-wall drafting (uniform neutral plane,
    stepped parting planes with automatic step-transition faces, and linear
    neutral curves), exact analytic cylindrical/conical wall drafting into a
    conical frustum, and Tier-2 certified-bounded curved neutral-curve drafting.
    Every certified output is independently verified by ``brep_normal_ranges``
    and ``brep_mass_properties`` and carries an exact ``AssociationGraph``.
    """
    if not x64_enabled():
        raise ValueError("brep_draft requires JAX binary64 (x64) enabled.")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_draft.source_id must be a non-empty string.")
    if model.topology.num_solids == 0:
        raise ValueError("brep_draft requires a closed B-Rep solid model.")
    requested_faces, draft_indices = _validate_requested_faces(model, faces, spec)
    if not _is_single_unplaced_solid(model):
        return _refusal(
            "unsupported",
            "brep_draft supports single unplaced closed solid shells",
            model,
            requested_faces,
        )

    pull_unit = np.asarray(spec.pull_direction, dtype=np.float64)

    # 1. Coaxial cylindrical / conical solid drafting.
    cyl_info = _extract_cylinder_solid_info(model, pull_unit)
    if cyl_info is not None:
        return _draft_cylindrical_solid(
            model,
            requested_faces,
            draft_indices,
            spec,
            cyl_info,
            tessellation=tessellation,
            source_id=source_id,
        )

    # 2. Planar solid drafting (uniform neutral plane, stepped parting, or neutral curve).
    if model.patches and all(
        planar_carrier(patch) is not None for patch in model.patches
    ):
        if (
            spec.neutral_curve is not None
            and _extract_linear_neutral_curve(spec.neutral_curve) is None
        ):
            return _draft_curved_neutral_solid(
                model,
                requested_faces,
                draft_indices,
                spec,
                tessellation=tessellation,
                source_id=source_id,
            )
        return _draft_planar_solid(
            model,
            requested_faces,
            draft_indices,
            spec,
            tessellation=tessellation,
            source_id=source_id,
        )

    return _refusal(
        "unsupported",
        "brep_draft currently supports planar polyhedral solids and coaxial "
        "cylindrical/conical solids",
        model,
        requested_faces,
    )


__all__ = [
    "BRepDraftResult",
    "BRepDraftSpec",
    "DraftNeutralKind",
    "DraftNeutralPlane",
    "DraftStatus",
    "DraftSteppedParting",
    "brep_draft",
]
