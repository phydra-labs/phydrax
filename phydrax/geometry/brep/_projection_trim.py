#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Trim-domain classification, boundary fallback projection, and ray containment."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, pi, sqrt
from typing import Any, cast

import jax.numpy as jnp
import numpy as np

from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from .._atlas import _CoarseChordPlan, _curve_loops_point_state, TrimEnclosures
from .._interval_enclosure import IntervalExtensionError
from .._planar_embedding import PlanarEmbedding
from .._rational import (
    binary64_dot,
    binary64_matmul,
    binary64_norm,
    fraction_endpoint,
)
from ._model import BRepModel
from ._patches import (
    AbstractSurfacePatch,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    ConicParameterRoot,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    ExtrusionSurface,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._projection_analytic import (
    _AffineProjectionFrame,
    _CarrierCandidate,
    _circle_revolution_frame,
    _distance_bounds,
    _exact_cross,
    _exact_dot,
    _exact_sign,
    _ExactVector,
    _face_normal_and_frame,
    _FAILED,
    _finalize_in_trim_face_hit,
    _Hit,
    _line_curve_hit,
    _NAN2,
    _NAN3,
    _NAN_FRAME3,
    _periodic_parameter,
    _PreparedFace,
    _project_affine_face,
    _project_circle_revolution_face,
    _project_cone_face,
    _project_cylinder_face,
    _project_line_revolution_face,
    _project_sphere_face,
    _project_spline_face_hit,
    _project_torus_face,
    _ProjectionContext,
    _ProjectionPreparation,
    _SEAM,
    _sign_of_root_sum,
    _SINGULAR,
    _UNIQUE,
    _UNRESOLVED,
    _unresolved,
)
from ._projection_contracts import BRepProjectionPolicy
from ._tspline import TSplineSurfacePatch


def _trim_classification(
    model: BRepModel,
    face: int,
    uv: np.ndarray,
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
    coarse_chords: dict[int, _CoarseChordPlan | None] | None = None,
) -> int | None:
    """Classify a chart point only when every authored trim is a line p-curve."""
    from ._boolean_core import line_chart_coefficients

    geometry = model.geometry
    domain = model.trim_domains[face]
    if domain is not None and domain.curve_loops:
        prepared = None
        if enclosures is not None:
            prepared = enclosures.get(face)
            if prepared is None:
                prepared = domain.prepare_enclosures()
                enclosures[face] = prepared
        point = np.asarray(uv, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError(
                "TrimDomain.classify points must be finite with trailing dimension two."
            )
        inside, boundary, resolved = _curve_loops_point_state(
            domain._enclosure_loops(prepared), point, coarse=coarse_chords
        )
        if not resolved:
            return None
        if boundary:
            return -1
        return int(inside)
    loops = geometry.face_loops[face]
    polygons: list[np.ndarray] = []
    for loop in loops:
        points: list[np.ndarray] = []
        first_start: np.ndarray | None = None
        previous_end: np.ndarray | None = None
        for coedge in loop:
            edge = geometry.coedge_edges[coedge]
            curve = geometry.pcurves[coedge]
            if line_chart_coefficients(curve) is None:
                return None
            first, last = np.asarray(geometry.edge_ranges[edge], dtype=np.float64)
            ends = np.asarray(
                curve.evaluate(jnp.asarray((first, last), dtype=jnp.float64)),
                dtype=np.float64,
            )
            start, end = ends[0], ends[1]
            if geometry.coedge_senses[coedge] < 0:
                start, end = end, start
            if first_start is None:
                first_start = start
            if previous_end is not None:
                scale = max(
                    1.0, float(np.max(np.abs(previous_end))), float(np.max(np.abs(start)))
                )
                if (
                    np.linalg.norm(previous_end - start)
                    > 256.0 * np.finfo(np.float64).eps * scale
                ):
                    return None
            points.append(start)
            previous_end = end
        if first_start is None or previous_end is None:
            return None
        scale = max(
            1.0, float(np.max(np.abs(previous_end))), float(np.max(np.abs(first_start)))
        )
        if (
            np.linalg.norm(previous_end - first_start)
            > 256.0 * np.finfo(np.float64).eps * scale
        ):
            return None
        polygon = np.asarray(points, dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            return None
        polygons.append(polygon)

    def loop_state(polygon: np.ndarray, /) -> int:
        inside = False
        scale = max(
            1.0, float(np.max(np.abs(polygon), initial=0.0)), float(np.max(np.abs(uv)))
        )
        tolerance = 128.0 * np.finfo(np.float64).eps * scale
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            direction = end - start
            squared = float(direction @ direction)
            if squared == 0.0:
                continue
            coordinate = float(np.clip((uv - start) @ direction / squared, 0.0, 1.0))
            if np.linalg.norm(uv - (start + coordinate * direction)) <= tolerance:
                return -1
            crosses = (start[1] > uv[1]) != (end[1] > uv[1])
            if crosses:
                x_crossing = start[0] + (uv[1] - start[1]) * direction[0] / direction[1]
                if uv[0] < x_crossing:
                    inside = not inside
        return int(inside)

    states = tuple(loop_state(polygon) for polygon in polygons)
    if any(state < 0 for state in states):
        return -1
    return int(bool(states) and states[0] == 1 and not any(states[1:]))


def _full_chart_rectangle(model: BRepModel, face: int, /) -> bool:
    """Prove a single line-trim loop covers the entire parameter rectangle.

    Trim sides are chart lines: rational lines or exact conic-root angle
    isolines, whose bounds are outward enclosures of the exact root. A seam
    side may carry an integer native-period gauge over its line, and a side
    may be an exact affine chart transport of a line, which is again a line;
    a doubly periodic face (a full torus) is the rectangle of one period in
    each direction traced by such sides.
    """
    from ._boolean_core import AffinePCurve, line_chart_coefficients, PeriodicPCurve

    geometry = model.geometry
    loops = geometry.face_loops[face]
    if len(loops) != 1:
        return False
    bounds = np.asarray(model.parameter_bounds, dtype=np.float64)[face]
    scale = max(1.0, float(np.max(np.abs(bounds))))
    tolerance = 256.0 * np.finfo(np.float64).eps * scale
    vertical: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    horizontal: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    first_start: np.ndarray | None = None
    previous_end: np.ndarray | None = None
    for coedge in loops[0]:
        edge = geometry.coedge_edges[coedge]
        curve = geometry.pcurves[coedge]
        line = curve
        while isinstance(line, (PeriodicPCurve, AffinePCurve)):
            line = line.source_curve if isinstance(line, PeriodicPCurve) else line.curve
        if (
            line_chart_coefficients(curve) is None
            and not isinstance(line, ConicRootLinePCurve)
        ) or curve.ambient_dimension != 2:
            return False
        first, last = np.asarray(geometry.edge_ranges[edge], dtype=np.float64)
        ends = np.asarray(
            curve.evaluate(jnp.asarray((first, last), dtype=jnp.float64)),
            dtype=np.float64,
        )
        start, end = ends[0], ends[1]
        if geometry.coedge_senses[coedge] < 0:
            start, end = end, start
        if np.any(start < bounds[0] - tolerance) or np.any(start > bounds[1] + tolerance):
            return False
        if np.any(end < bounds[0] - tolerance) or np.any(end > bounds[1] + tolerance):
            return False
        if first_start is None:
            first_start = start
        if previous_end is not None and np.linalg.norm(previous_end - start) > tolerance:
            return False
        if abs(start[0] - end[0]) <= tolerance:
            if abs(start[0] - bounds[0, 0]) <= tolerance:
                vertical[0].append((min(start[1], end[1]), max(start[1], end[1])))
            elif abs(start[0] - bounds[1, 0]) <= tolerance:
                vertical[1].append((min(start[1], end[1]), max(start[1], end[1])))
            else:
                return False
        elif abs(start[1] - end[1]) <= tolerance:
            if abs(start[1] - bounds[0, 1]) <= tolerance:
                horizontal[0].append((min(start[0], end[0]), max(start[0], end[0])))
            elif abs(start[1] - bounds[1, 1]) <= tolerance:
                horizontal[1].append((min(start[0], end[0]), max(start[0], end[0])))
            else:
                return False
        else:
            return False
        previous_end = end

    if (
        first_start is None
        or previous_end is None
        or np.linalg.norm(previous_end - first_start) > tolerance
    ):
        return False

    def covers(
        intervals: list[tuple[float, float]], first: float, last: float, /
    ) -> bool:
        ordered = sorted(intervals)
        cursor = first
        for lower, upper in ordered:
            if lower > cursor + tolerance:
                return False
            cursor = max(cursor, upper)
        return cursor >= last - tolerance

    return all(
        (covers(vertical[side], bounds[0, 1], bounds[1, 1]) for side in range(2))
    ) and all((covers(horizontal[side], bounds[0, 0], bounds[1, 0]) for side in range(2)))


def _full_period(model: BRepModel, face: int, axis: int, /) -> bool:
    patch = model.patches[face]
    if patch.native_period_symbols()[axis] != "two_pi":
        return False
    from ._carrier_pieces import carrier_payload
    from ._intersection import NativePeriodEndpoint

    geometry = model.geometry
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            first, last = geometry.coedge_endpoint_roots[coedge]
            if not isinstance(first, NativePeriodEndpoint) or not isinstance(
                last, NativePeriodEndpoint
            ):
                continue
            if (
                first.patch is not None
                and last.patch is not None
                and first.axis == last.axis == axis
                and first.rational == last.rational
                and last.turns - first.turns == 1
                and carrier_payload(first.patch) == carrier_payload(patch)
                and carrier_payload(last.patch) == carrier_payload(patch)
                and carrier_payload(first.curve)
                == carrier_payload(geometry.pcurves[coedge])
                and carrier_payload(last.curve)
                == carrier_payload(geometry.pcurves[coedge])
            ):
                return True
    return False


def _prepare_face(model: BRepModel, face: int, /) -> _PreparedFace:
    patch = model.patches[face]
    bounds = np.asarray(model.parameter_bounds, dtype=np.float64)[face]
    origin = None
    axes: tuple[np.ndarray, ...] = ()
    valid_frame = True
    axis_squared = 0.0
    radii: tuple[float, ...] = ()
    if isinstance(patch, (CylinderPatch, ConePatch, SpherePatch, TorusPatch)):
        origin = np.asarray(
            patch.origin
            if isinstance(patch, (CylinderPatch, ConePatch))
            else patch.center,
            dtype=np.float64,
        )
        axes = tuple(
            np.asarray(axis, dtype=np.float64)
            for axis in (patch.first_axis, patch.second_axis, patch.axis)
        )
        if isinstance(patch, CylinderPatch):
            axis_squared = float(binary64_dot(axes[2], axes[2]))
            if axis_squared > 0.0:
                frame = np.stack((axes[0], axes[1], axes[2] / np.sqrt(axis_squared)))
                valid_frame = bool(
                    np.allclose(
                        binary64_matmul(frame, frame.T),
                        np.eye(3),
                        rtol=0.0,
                        atol=256.0 * np.finfo(np.float64).eps,
                    )
                )
            else:
                valid_frame = False
        else:
            frame = np.column_stack(axes)
            valid_frame = bool(
                np.allclose(
                    binary64_matmul(frame.T, frame),
                    np.eye(3),
                    rtol=0.0,
                    atol=256.0 * np.finfo(np.float64).eps,
                )
                and np.linalg.det(frame) > 0.0
            )
        if isinstance(patch, (CylinderPatch, SpherePatch)):
            radii = (float(patch.radius),)
        elif isinstance(patch, ConePatch):
            radii = (
                float(np.tan(float(patch.semi_angle))),
                float(patch.reference_radius),
            )
        else:
            radii = (float(patch.major_radius), float(patch.minor_radius))
    elif isinstance(patch, RevolutionSurface) and isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        origin = np.asarray(patch.axis_origin, dtype=np.float64)
        axis = np.asarray(patch.axis_direction, dtype=np.float64)
        if isinstance(patch.curve, LineCurve):
            line_origin = np.asarray(patch.curve.origin, dtype=np.float64)
            line_direction = np.asarray(patch.curve.direction, dtype=np.float64)
        else:
            line_origin = np.asarray(patch.curve.first, dtype=np.float64)
            line_direction = np.asarray(
                patch.curve.last - patch.curve.first, dtype=np.float64
            )
        axes = (axis, line_origin, line_direction)
    return _PreparedFace(
        bounds,
        origin,
        axes,
        valid_frame,
        axis_squared,
        radii,
        _full_chart_rectangle(model, face),
        _natural_rectangle_trim(model, face),
        (_full_period(model, face, 0), _full_period(model, face, 1)),
        _circle_revolution_frame(patch)
        if isinstance(patch, RevolutionSurface) and isinstance(patch.curve, CircleCurve)
        else None,
    )


def _natural_rectangle_trim(model: BRepModel, face: int, /) -> bool:
    """Prove that a face's single authored loop traces its parameter rectangle.

    Every coedge must be an exact axis-aligned chart line (possibly on a
    native period sheet) along one rectangle side, joined corner to corner.
    """
    from ._boolean_core import line_chart_coefficients

    geometry = model.geometry
    if geometry is None or len(geometry.face_loops[face]) != 1:
        return False
    bounds = np.asarray(model.parameter_bounds, dtype=np.float64)[face]
    corners = {(float(bounds[i, 0]), float(bounds[j, 1])) for i in (0, 1) for j in (0, 1)}
    loop = geometry.face_loops[face][0]
    path: list[tuple[float, float]] = []
    for coedge in loop:
        pcurve = geometry.pcurves[coedge]
        if line_chart_coefficients(pcurve) is None:
            return False
        edge = geometry.coedge_edges[coedge]
        first, last = np.asarray(geometry.edge_ranges[edge], dtype=np.float64)
        ends = np.asarray(
            geometry.pcurves[coedge].evaluate(jnp.asarray((first, last))),
            dtype=np.float64,
        )
        if geometry.coedge_senses[coedge] < 0:
            ends = ends[::-1]
        start, end = (
            (float(ends[0, 0]), float(ends[0, 1])),
            (
                float(ends[1, 0]),
                float(ends[1, 1]),
            ),
        )
        if start not in corners or end not in corners or start == end:
            return False
        if start[0] != end[0] and start[1] != end[1]:
            return False
        if path and path[-1] != start:
            return False
        path.append(start)
        path.append(end)
    return len(loop) == 4 and path[0] == path[-1] and set(path) == corners


def _plane_boundary_hit(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    patch: AbstractSurfacePatch,
    path: tuple[str, ...],
    orientation: float,
    policy: BRepProjectionPolicy,
    /,
    *,
    embedding: PlanarEmbedding | None,
) -> _Hit | None:
    """Closest boundary point of a planar face bounded by line and circle edges.

    Each edge's closest point comes from its exact carrier; its p-curve must lift
    to that point, so the chart point names the same boundary location.
    """
    geometry = model.geometry
    best: tuple[float, np.ndarray, np.ndarray, float] | None = None
    # The boundary's distance is the least edge distance: at least the least
    # certified edge lower bound, at most the chosen edge's upper bound.
    lower = np.inf
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            edge = geometry.coedge_edges[coedge]
            pcurve = geometry.pcurves[coedge]
            carrier = geometry.edge_curves[edge]
            if pcurve.ambient_dimension != 2 or carrier < 0:
                return None
            curve = geometry.curves[carrier]
            lines = isinstance(pcurve, (LineCurve, ExactLineCurve)) and isinstance(
                curve, (LineCurve, ExactLineCurve)
            )
            circles = isinstance(pcurve, CircleCurve) and isinstance(curve, CircleCurve)
            if not lines and not circles:
                return None
            hit = _line_curve_hit(model, edge, point, path, policy)
            if hit.status not in (_UNIQUE, _SEAM):
                return None
            parameter = float(hit.parameters[0])
            uv = np.asarray(pcurve.evaluate(jnp.asarray(parameter)), dtype=np.float64)
            lifted = np.asarray(patch.evaluate(jnp.asarray(uv)), dtype=np.float64)
            closest = np.asarray(hit.point, dtype=np.float64)
            scale = max(
                1.0,
                float(np.max(np.abs(point))),
                float(np.max(np.abs(closest))),
            )
            tolerance = 256.0 * np.finfo(np.float64).eps * scale
            if np.linalg.norm(closest - lifted) > tolerance:
                return None
            offset = point - closest
            distance = float(binary64_dot(offset, offset))
            lower = min(lower, hit.lower)
            if best is None or distance < best[0]:
                best = distance, closest, uv, hit.upper
    if best is None:
        return None
    _, closest, uv, upper = best
    normal, tangents, regular = _face_normal_and_frame(
        patch, uv, orientation, embedding=embedding
    )
    if embedding is not None:
        closest = embedding.to_planar(closest)
    return _Hit(
        2,
        face,
        closest,
        uv,
        lower,
        upper,
        _SEAM if not regular else _UNIQUE,
        normal,
        tangents,
        path,
    )


type _GraphPiece = tuple[
    tuple[Fraction, Fraction, Fraction, Fraction], tuple[Fraction, ...]
]


def _exact_tspline_graph_controls(
    patch: TSplineSurfacePatch, /
) -> (
    tuple[
        list[_GraphPiece], Fraction | None, Fraction | None, Fraction, Fraction, Fraction
    ]
    | None
):
    """Admit the height graph and bound its Hessian by Bernstein differences."""
    common_weight: Fraction | None = None
    pieces: list[_GraphPiece] = []
    lower_height: Fraction | None = None
    upper_height: Fraction | None = None
    maximum_uu = Fraction(0)
    maximum_vv = Fraction(0)
    maximum_uv = Fraction(0)
    for extraction in patch.realization.extractions:
        u0, u1, v0, v1 = extraction.parameter_bounds
        homogeneous = patch.realization.exact_homogeneous_piece(
            extraction.piece_id, patch.exact_target_homogeneous
        )
        weights = tuple(row[3] for row in homogeneous)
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
            tuple(value / weights[0] for value in row[:3]) for row in homogeneous
        )
        heights = tuple(control[2] for control in controls)
        for index, control in enumerate(controls):
            expected_u = u0 + Fraction(index // 4, 3) * (u1 - u0)
            expected_v = v0 + Fraction(index % 4, 3) * (v1 - v0)
            if control[0] != expected_u or control[1] != expected_v:
                return None
        pieces.append((extraction.parameter_bounds, heights))
        piece_minimum, piece_maximum = min(heights), max(heights)
        lower_height = (
            piece_minimum if lower_height is None else min(lower_height, piece_minimum)
        )
        upper_height = (
            piece_maximum if upper_height is None else max(upper_height, piece_maximum)
        )
        du, dv = u1 - u0, v1 - v0
        uu = tuple(
            abs(
                Fraction(6)
                * (
                    heights[(i + 2) * 4 + j]
                    - 2 * heights[(i + 1) * 4 + j]
                    + heights[i * 4 + j]
                )
                / (du * du)
            )
            for i in range(2)
            for j in range(4)
        )
        vv = tuple(
            abs(
                Fraction(6)
                * (
                    heights[i * 4 + j + 2]
                    - 2 * heights[i * 4 + j + 1]
                    + heights[i * 4 + j]
                )
                / (dv * dv)
            )
            for i in range(4)
            for j in range(2)
        )
        uv = tuple(
            abs(
                Fraction(9)
                * (
                    heights[(i + 1) * 4 + j + 1]
                    - heights[(i + 1) * 4 + j]
                    - heights[i * 4 + j + 1]
                    + heights[i * 4 + j]
                )
                / (du * dv)
            )
            for i in range(3)
            for j in range(3)
        )
        maximum_uu = max(maximum_uu, *uu)
        maximum_vv = max(maximum_vv, *vv)
        maximum_uv = max(maximum_uv, *uv)
    return pieces, lower_height, upper_height, maximum_uu, maximum_vv, maximum_uv


def _tspline_graph_stationary_hit(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    path: tuple[str, ...],
    orientation: float,
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> _Hit | None:
    """Certify the vertical stationary projection of an exact T-spline graph."""
    from .._rational import fraction_down, fraction_up

    patch = model.patches[face]
    if not isinstance(patch, TSplineSurfacePatch):
        return None
    patch.validate_exact_transfer_chain()
    if not patch.is_c1_on(np.asarray(model.parameter_bounds[face], dtype=np.float64)):
        return None
    if not _full_chart_rectangle(model, face):
        return None
    model_box = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    model_bounds = (
        Fraction.from_float(float(model_box[0, 0])),
        Fraction.from_float(float(model_box[1, 0])),
        Fraction.from_float(float(model_box[0, 1])),
        Fraction.from_float(float(model_box[1, 1])),
    )
    domain = patch.mesh.parameter_domain
    if model_bounds != domain:
        return None
    graph = _exact_tspline_graph_controls(patch)
    if graph is None:
        return None
    pieces, lower_height, upper_height, maximum_uu, maximum_vv, maximum_uv = graph
    if lower_height is None or upper_height is None or not pieces:
        return _unresolved(2, face, path)
    parameter_u = Fraction.from_float(float(point[0]))
    parameter_v = Fraction.from_float(float(point[1]))
    if not (domain[0] < parameter_u < domain[1] and domain[2] < parameter_v < domain[3]):
        return _unresolved(2, face, path)
    selected = next(
        (
            (bounds, heights)
            for bounds, heights in pieces
            if bounds[0] <= parameter_u <= bounds[1]
            and bounds[2] <= parameter_v <= bounds[3]
        ),
        None,
    )
    if selected is None:
        return _unresolved(2, face, path)
    (u0, u1, v0, v1), heights = selected
    u_fraction = (parameter_u - u0) / (u1 - u0)
    v_fraction = (parameter_v - v0) / (v1 - v0)

    def basis(degree: int, value: Fraction, /) -> tuple[Fraction, ...]:
        if degree == 2:
            return ((1 - value) ** 2, 2 * value * (1 - value), value**2)
        return (
            (1 - value) ** 3,
            3 * value * (1 - value) ** 2,
            3 * value**2 * (1 - value),
            value**3,
        )

    bu3, bv3 = basis(3, u_fraction), basis(3, v_fraction)
    bu2, bv2 = basis(2, u_fraction), basis(2, v_fraction)
    height = sum(
        (heights[i * 4 + j] * bu3[i] * bv3[j] for i in range(4) for j in range(4)),
        Fraction(0),
    )
    derivative_u = sum(
        (
            3
            * (heights[(i + 1) * 4 + j] - heights[i * 4 + j])
            / (u1 - u0)
            * bu2[i]
            * bv3[j]
            for i in range(3)
            for j in range(4)
        ),
        Fraction(0),
    )
    derivative_v = sum(
        (
            3
            * (heights[i * 4 + j + 1] - heights[i * 4 + j])
            / (v1 - v0)
            * bu3[i]
            * bv2[j]
            for i in range(4)
            for j in range(3)
        ),
        Fraction(0),
    )
    if derivative_u != 0 or derivative_v != 0:
        return _unresolved(2, face, path)
    query_height = Fraction.from_float(float(point[2]))
    vertical_extent = max(
        abs(query_height - lower_height), abs(query_height - upper_height)
    )
    hessian_norm_squared = (
        maximum_uu * maximum_uu + maximum_vv * maximum_vv + 2 * maximum_uv * maximum_uv
    )
    if vertical_extent * vertical_extent * hessian_norm_squared >= 1:
        return None
    chart = np.asarray((float(parameter_u), float(parameter_v)), dtype=np.float64)
    if _trim_classification(model, face, chart, enclosures=enclosures) != 1:
        return _unresolved(2, face, path)
    distance = abs(query_height - height)
    lower = fraction_down(distance)
    upper = fraction_up(distance)
    candidate = np.asarray(
        (float(parameter_u), float(parameter_v), float(height)), dtype=np.float64
    )
    normal = np.asarray((0.0, 0.0, orientation), dtype=np.float64)
    tangents = np.asarray(((1.0, 0.0, 0.0), (0.0, orientation, 0.0)), dtype=np.float64)
    return _Hit(2, face, candidate, chart, lower, upper, _UNIQUE, normal, tangents, path)


def _cylindrical_support_data(
    patch: AbstractSurfacePatch, point: np.ndarray, /
) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction] | None:
    """Recognize an exact straight cylinder and its support projection."""
    from .._rational import rational_cross, rational_vector

    def rational_source(values: Sequence[ExactScalar]) -> tuple[Fraction, ...] | None:
        result: list[Fraction] = []
        for value in values:
            if not isinstance(value, Fraction):
                return None
            result.append(value)
        return tuple(result)

    def dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
        return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))

    query = rational_vector(point)
    if isinstance(patch, CylinderPatch):
        origin = rational_source(patch.origin_exact)
        first = rational_source(patch.first_axis_exact)
        second = rational_source(patch.second_axis_exact)
        axis = rational_source(patch.axis_exact)
        radius = patch.radius_exact
        if origin is None or first is None or second is None or axis is None:
            return None
        if not isinstance(radius, Fraction) or radius <= 0:
            return None
        axis_squared = dot(axis, axis)
        if (
            axis_squared == 0
            or dot(first, first) != 1
            or dot(second, second) != 1
            or dot(first, second) != 0
            or dot(first, axis) != 0
            or dot(second, axis) != 0
        ):
            return None
        relative = tuple(q - o for q, o in zip(query, origin, strict=True))
        x, y = dot(relative, first), dot(relative, second)
        parameter = dot(relative, axis) / axis_squared
        radius_squared = radius * radius
        radial_squared = x * x + y * y
    elif isinstance(patch, RevolutionSurface) and isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        axis = rational_vector(np.asarray(patch.axis_direction))
        origin = rational_vector(np.asarray(patch.axis_origin))
        if dot(axis, axis) != 1:
            return None
        curve = patch.curve
        if isinstance(curve, LineCurve):
            line_origin = rational_source(curve.origin_exact)
            direction = rational_source(curve.direction_exact)
        else:
            line_origin = rational_source(curve.first_exact)
            last = rational_source(curve.last_exact)
            direction = (
                None
                if line_origin is None or last is None
                else tuple(b - a for a, b in zip(line_origin, last, strict=True))
            )
        if line_origin is None or direction is None:
            return None
        rate = dot(direction, axis)
        if rate == 0 or any(d != rate * a for d, a in zip(direction, axis, strict=True)):
            return None
        start = tuple(a - b for a, b in zip(line_origin, origin, strict=True))
        height = dot(start, axis)
        first = tuple(a - height * b for a, b in zip(start, axis, strict=True))
        radius_squared = dot(first, first)
        if radius_squared == 0:
            return None
        second = rational_cross(axis, first)
        relative = tuple(q - o for q, o in zip(query, origin, strict=True))
        x, y = dot(relative, first), dot(relative, second)
        radial_squared = dot(relative, relative) - dot(relative, axis) ** 2
        parameter = (dot(relative, axis) - height) / rate
    else:
        return None
    # A query on the axis keeps ``radial_squared == 0``: its support distance is
    # exactly the radius, attained on a whole circle rather than one angle.
    return x, y, parameter, radial_squared, radius_squared


def _native_chart_bounds(
    model: BRepModel,
    face: int,
    /,
    *,
    cache: dict[int, tuple[float, float] | None] | None = None,
) -> tuple[float, float] | None:
    """Enclose native-period source endpoints without inferring a full turn."""
    from ._boolean_core import chart_add, chart_scale, line_chart_coefficients
    from ._carrier_pieces import carrier_payload
    from ._intersection import NativePeriodEndpoint
    from ._trim_helpers import period_scalar_bounds

    if cache is not None and face in cache:
        return cache[face]
    patch = model.patches[face]
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    lower, upper = float(bounds[0, 0]), float(bounds[1, 0])
    geometry = model.geometry
    patch_payload = carrier_payload(patch)
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            curve = geometry.pcurves[coedge]
            for root in geometry.coedge_endpoint_roots[coedge]:
                if not (
                    isinstance(root, NativePeriodEndpoint)
                    and root.patch is not None
                    and root.axis == 0
                    and carrier_payload(root.patch) == patch_payload
                    and carrier_payload(root.curve) == carrier_payload(curve)
                ):
                    continue
                coefficients = line_chart_coefficients(curve)
                if coefficients is None:
                    if cache is not None:
                        cache[face] = None
                    return None
                origin, direction = coefficients
                angle = chart_add(
                    origin[0], chart_scale(root.exact_parameter, direction[0])
                )
                endpoint_lower, endpoint_upper = period_scalar_bounds(angle)
                lower = min(lower, float(endpoint_lower))
                upper = max(upper, float(endpoint_upper))
    # A periodic p-curve may carry its exact turn in its chart offset rather
    # than in a NativePeriodEndpoint. The authoritative segment boxes include
    # those offsets and rooted endpoints, including their directed enclosures.
    domain = model.trim_domains[face]
    if domain is not None and domain.curve_loops:
        for loop in domain.curve_loops:
            for segment in loop:
                try:
                    box = np.asarray(segment.bounding_box(0.0, 1.0), dtype=np.float64)
                except (NotImplementedError, ValueError, IntervalExtensionError):
                    if cache is not None:
                        cache[face] = None
                    return None
                if (
                    box.shape != (2, 2)
                    or not np.all(np.isfinite(box))
                    or np.any(box[0] > box[1])
                ):
                    if cache is not None:
                        cache[face] = None
                    return None
                lower = min(lower, float(box[0, 0]))
                upper = max(upper, float(box[1, 0]))
    result = lower, upper
    if cache is not None:
        cache[face] = result
    return result


def _cylindrical_support_outside(
    model: BRepModel,
    face: int,
    support: tuple[Fraction, Fraction, Fraction, Fraction, Fraction],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None,
    distance_threshold: float | None = None,
    angle_bounds: dict[int, tuple[float, float] | None] | None = None,
) -> tuple[float, bool]:
    """Bound support distance and prove exclusion of every exact angle lift."""
    from ._intersection_curve import interval_context
    from ._intersection_projection import _bounds, _scalar

    x, y, parameter, radial_squared, radius_squared = support

    chart_bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    # Keep enough significant digits to separate turns even at large offsets.
    magnitude = max(abs(int(chart_bounds[0, 0])), abs(int(chart_bounds[1, 0])))
    context = interval_context(max(80, magnitude.bit_length() // 3 + 40))
    radial_distance = context.sqrt(_scalar(context, radial_squared)) - context.sqrt(
        _scalar(context, radius_squared)
    )
    support_lower = max(0.0, _bounds(context.sqrt(radial_distance**2))[0])
    if distance_threshold is not None and support_lower > distance_threshold:
        return support_lower, False
    if radial_squared == 0:
        # On the axis every angle at ``parameter`` is a support minimum; one
        # angle lift cannot prove the face excludes that whole circle.
        return support_lower, False
    native = _native_chart_bounds(model, face, cache=angle_bounds)
    if native is None:
        return support_lower, False
    boxes = _cylinder_chart_lifts(
        context,
        context.atan2(_scalar(context, y), _scalar(context, x)),
        _scalar(context, parameter),
        chart_bounds,
        native,
    )
    if boxes is None:
        return support_lower, False
    outside = True
    domain = model.trim_domains[face]
    prepared = None
    if domain is not None and enclosures is not None:
        prepared = enclosures.get(face)
        if prepared is None:
            prepared = domain.prepare_enclosures()
            enclosures[face] = prepared
    for box in boxes:
        if domain is None or domain.numeric_only or not domain.curve_loops:
            outside = False
            break
        result = domain.classify_boxes(box[None], enclosures=prepared)
        if (
            not bool(np.asarray(result.resolved[0]))
            or bool(np.asarray(result.inside[0]))
            or bool(np.asarray(result.boundary[0]))
        ):
            outside = False
            break
    return support_lower, outside


def _exact_line_boundary_parameter(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    /,
    *,
    lifts: dict[tuple[int, int], bool] | None,
) -> tuple[int, Fraction] | None:
    """Prove a query is on the interior of an exactly lifted line coedge."""
    from ._correspondence import exact_source_lift
    from ._intersection_curve import SurfaceRegion

    geometry = model.geometry
    query = tuple(Fraction.from_float(float(value)) for value in point)
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            edge = geometry.coedge_edges[coedge]
            carrier = geometry.edge_curves[edge]
            if carrier < 0:
                continue
            curve = geometry.curves[carrier]
            if isinstance(curve, LineCurve):
                origin, direction = curve.origin_exact, curve.direction_exact
            elif isinstance(curve, ExactLineCurve):
                origin = curve.first_exact
                direction = tuple(
                    b - a
                    for a, b in zip(curve.first_exact, curve.last_exact, strict=True)
                )
            else:
                continue
            if not all(isinstance(value, Fraction) for value in (*origin, *direction)):
                continue
            axis = next((i for i, value in enumerate(direction) if value != 0), None)
            if axis is None:
                continue
            parameter = (query[axis] - origin[axis]) / direction[axis]
            if not isinstance(parameter, Fraction) or any(
                origin[i] + parameter * direction[i] != query[i] for i in range(3)
            ):
                continue
            first, last = map(float, geometry.edge_ranges[edge])
            if not Fraction.from_float(first) < parameter < Fraction.from_float(last):
                continue
            endpoints = geometry.coedge_endpoint_roots[coedge]
            if all(root is not None for root in endpoints):
                intervals = sorted(
                    root.parameter_enclosure() for root in endpoints if root is not None
                )
                if not (
                    Fraction.from_float(float(intervals[0][1]))
                    < parameter
                    < Fraction.from_float(float(intervals[1][0]))
                ):
                    continue
            elif any(root is not None for root in endpoints):
                continue
            admitted = None if lifts is None else lifts.get((face, coedge))
            if admitted is None:
                region = SurfaceRegion(
                    model.patches[face], np.asarray(model.parameter_bounds[face])
                )
                admitted = exact_source_lift(
                    curve, geometry.pcurves[coedge], region, first, last
                )
                if lifts is not None:
                    lifts[face, coedge] = admitted
            if admitted:
                return coedge, parameter
    return None


def _source_boundary_bounds(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    path: tuple[str, ...],
    policy: BRepProjectionPolicy,
    /,
    *,
    lifts: dict[tuple[int, int], bool] | None = None,
    boxes: dict[int, np.ndarray] | None = None,
    distance_threshold: float | None = None,
) -> tuple[float, float] | None:
    """Combine native edge distance evidence only for exact coedge lifts."""
    from ._correspondence import exact_source_lift
    from ._intersection_curve import SurfaceRegion

    patch = model.patches[face]
    chart_bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)

    geometry = model.geometry
    lowers: list[float] = []
    uppers: list[float] = []
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            edge = geometry.coedge_edges[coedge]
            carrier = geometry.edge_curves[edge]
            if carrier < 0:
                lowers.append(0.0)
                continue
            first_parameter, last_parameter = map(float, geometry.edge_ranges[edge])
            admitted = None if lifts is None else lifts.get((face, coedge))
            if admitted is None:
                region = SurfaceRegion(patch, chart_bounds)
                admitted = exact_source_lift(
                    geometry.curves[carrier],
                    geometry.pcurves[coedge],
                    region,
                    first_parameter,
                    last_parameter,
                )
                if lifts is not None:
                    lifts[face, coedge] = admitted
            if not admitted:
                lowers.append(0.0)
                continue
            edge_boxes = None if boxes is None else boxes.get(edge)
            box_lower = 0.0
            if edge_boxes is not None:
                box_lower = min(
                    _distance_bounds(point, np.clip(point, box[0], box[1]))[0]
                    for box in edge_boxes
                )
                if distance_threshold is not None and box_lower > distance_threshold:
                    lowers.append(box_lower)
                    continue
            hit = _line_curve_hit(model, edge, point, path, policy, frame=False)
            lowers.append(max(box_lower, hit.lower if hit.status != _FAILED else 0.0))
            uppers.append(hit.upper)
    if not lowers:
        return None
    return min(lowers), min(uppers, default=np.inf)


def _source_boundary_hit_near_minimum(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    path: tuple[str, ...],
    orientation: float,
    policy: BRepProjectionPolicy,
    minimum_lower_bound: float,
    /,
    *,
    embedding: PlanarEmbedding | None,
    lifts: dict[tuple[int, int], bool] | None,
    preparation: _ProjectionPreparation | None = None,
    bounds: np.ndarray | None = None,
    defer_frame: bool = False,
) -> _Hit | None:
    """Prove a boundary candidate lies within the declared minimum tie band."""
    from ._correspondence import exact_source_lift
    from ._intersection_curve import SurfaceRegion

    geometry = model.geometry
    patch = model.patches[face]
    if bounds is None:
        bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    best: tuple[_Hit, np.ndarray] | None = None
    for loop in geometry.face_loops[face]:
        for coedge in loop:
            edge = geometry.coedge_edges[coedge]
            carrier = geometry.edge_curves[edge]
            if carrier < 0:
                continue
            admitted = None if lifts is None else lifts.get((face, coedge))
            if admitted is None:
                region = SurfaceRegion(patch, bounds)
                first, last = map(float, geometry.edge_ranges[edge])
                admitted = exact_source_lift(
                    geometry.curves[carrier],
                    geometry.pcurves[coedge],
                    region,
                    first,
                    last,
                )
                if lifts is not None:
                    lifts[face, coedge] = admitted
            if not admitted:
                continue
            hit = _line_curve_hit(
                model, edge, point, path, policy, frame=False, preparation=preparation
            )
            if (
                hit.status not in (_UNIQUE, _SEAM)
                or hit.upper - minimum_lower_bound > policy.ambiguity_tolerance
                or (best is not None and hit.upper >= best[0].upper)
            ):
                continue
            uv = np.asarray(
                geometry.pcurves[coedge].evaluate(
                    jnp.asarray(hit.parameters[0], dtype=jnp.float64)
                ),
                dtype=np.float64,
            )
            if np.all(np.isfinite(uv)):
                best = hit, uv
    if best is None:
        return None
    hit, uv = best
    if defer_frame:
        normal, tangents, regular = _NAN3.copy(), _NAN_FRAME3.copy(), True
    else:
        normal, tangents, regular = _face_normal_and_frame(
            patch,
            uv,
            orientation,
            embedding=embedding,
            profile_interval=(float(bounds[0, 1]), float(bounds[1, 1])),
        )
    closest = hit.point if embedding is None else embedding.to_planar(hit.point)
    return _Hit(
        2,
        face,
        closest,
        uv,
        minimum_lower_bound,
        hit.upper,
        _SEAM if regular else _SINGULAR,
        normal,
        tangents,
        path,
        pending_frame=defer_frame,
    )


def _cylindrical_trim_distance(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    path: tuple[str, ...],
    policy: BRepProjectionPolicy,
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None,
    lifts: dict[tuple[int, int], bool] | None = None,
    boxes: dict[int, np.ndarray] | None = None,
    distance_threshold: float | None = None,
    angle_bounds: dict[int, tuple[float, float] | None] | None = None,
) -> _Hit | None:
    """Bound trimmed distance without inventing a nearest point or frame."""
    support = _cylindrical_support_data(model.patches[face], point)
    if support is None:
        return None
    support_lower, outside = _cylindrical_support_outside(
        model,
        face,
        support,
        enclosures=enclosures,
        distance_threshold=distance_threshold,
        angle_bounds=angle_bounds,
    )
    if distance_threshold is not None and support_lower > distance_threshold:
        return _Hit(
            2,
            face,
            _NAN3.copy(),
            _NAN2.copy(),
            support_lower,
            np.inf,
            _UNRESOLVED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            path,
        )
    boundary = _source_boundary_bounds(
        model,
        face,
        point,
        path,
        policy,
        lifts=lifts,
        boxes=boxes,
        distance_threshold=distance_threshold if outside else None,
    )
    if boundary is None:
        return None
    # The only interior local minimum for a non-axis query is the support
    # minimum. If all its chart lifts are outside, every minimum is boundary.
    lower = max(support_lower, boundary[0]) if outside else support_lower
    upper = boundary[1]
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
        path,
    )


def _dispatch_face_carrier(ctx: _ProjectionContext, /) -> _CarrierCandidate | _Hit:
    """Evaluate the face's surface carrier to obtain a candidate or terminal hit."""
    patch = ctx.patch
    if isinstance(patch, PlanePatch) or (
        isinstance(patch, TSplineSurfacePatch) and ctx.affine_frame is not None
    ):
        return _project_affine_face(
            ctx, affine_spline=isinstance(patch, TSplineSurfacePatch)
        )
    if (
        graph_hit := _tspline_graph_stationary_hit(
            ctx.model,
            ctx.face,
            ctx.point,
            ctx.path,
            ctx.orientation,
            enclosures=ctx.enclosures,
        )
    ) is not None:
        return graph_hit
    if isinstance(patch, (BSplineSurfacePatch, TSplineSurfacePatch)):
        return _project_spline_face_hit(
            ctx,
            trim_classify=lambda source, index, uv: _trim_classification(
                source, index, uv, enclosures=ctx.enclosures
            ),
            full_rectangle=_full_chart_rectangle,
        )
    if isinstance(patch, CylinderPatch):
        cyl_result = _project_cylinder_face(ctx)
        if cyl_result is None:
            return _cylindrical_trim_distance(
                ctx.model,
                ctx.face,
                ctx.point,
                ctx.path,
                ctx.policy,
                enclosures=ctx.enclosures,
                lifts=ctx.lifts,
                boxes=ctx.boxes,
                distance_threshold=ctx.distance_threshold,
                angle_bounds=ctx.angle_bounds,
            ) or _unresolved(2, ctx.face, ctx.path)
        return cyl_result
    if isinstance(patch, SpherePatch):
        return _project_sphere_face(ctx)
    if isinstance(patch, ConePatch):
        return _project_cone_face(ctx)
    if isinstance(patch, TorusPatch):
        return _project_torus_face(ctx)
    if isinstance(patch, ExtrusionSurface) and isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        return _project_affine_face(ctx)
    if isinstance(patch, RevolutionSurface) and isinstance(
        patch.curve, (LineCurve, ExactLineCurve)
    ):
        return _project_line_revolution_face(ctx)
    if isinstance(patch, RevolutionSurface) and isinstance(patch.curve, CircleCurve):
        return _project_circle_revolution_face(ctx)
    return _unresolved(2, ctx.face, ctx.path)


def _resolve_outside_trim_face_hit(
    ctx: _ProjectionContext, cand: _CarrierCandidate, trim: int | None, /
) -> _Hit:
    """Resolve a face projection whose carrier minimum falls outside or on an undecided trim."""
    bounds = ctx.prepared.bounds
    uv = cand.uv
    periods = ctx.patch.periods
    # A carrier minimum whose periodic representative lies on a chart seam
    # bound (for example, a rounded angle just across the seam) leaves trim
    # membership undecidable there, as does an interval-enclosed torus seam.
    on_periodic_seam = any(
        period is not None
        and (trim is None or uv[axis] in (bounds[0, axis], bounds[1, axis]))
        for axis, period in enumerate(periods)
    )
    if (isinstance(ctx.patch, TorusPatch) or on_periodic_seam) and not cand.nonisolated:
        boundary = _source_boundary_hit_near_minimum(
            ctx.model,
            ctx.face,
            ctx.point,
            ctx.path,
            ctx.orientation,
            ctx.policy,
            cand.carrier_distance[0],
            embedding=ctx.embedding,
            lifts=ctx.lifts,
            preparation=ctx.preparation,
            bounds=bounds,
            defer_frame=ctx.defer_frame,
        )
        if boundary is not None:
            return boundary
    boundary_line = _exact_line_boundary_parameter(
        ctx.model, ctx.face, ctx.point, lifts=ctx.lifts
    )
    if boundary_line is not None:
        coedge, parameter = boundary_line
        boundary_uv = np.asarray(
            ctx.model.geometry.pcurves[coedge].evaluate(jnp.asarray(float(parameter))),
            dtype=np.float64,
        )
        normal, tangents, regular = _face_normal_and_frame(
            ctx.patch,
            boundary_uv,
            ctx.orientation,
            embedding=ctx.embedding,
            profile_interval=(float(bounds[0, 1]), float(bounds[1, 1])),
        )
        lower, upper = _distance_bounds(ctx.point, ctx.point)
        closest = (
            ctx.point if ctx.embedding is None else ctx.embedding.to_planar(ctx.point)
        )
        return _Hit(
            2,
            ctx.face,
            closest,
            boundary_uv,
            lower,
            upper,
            _SEAM if regular else _SINGULAR,
            normal,
            tangents,
            ctx.path,
        )
    if (
        isinstance(ctx.patch, PlanePatch)
        or cand.affine_spline
        or (
            isinstance(ctx.patch, ExtrusionSurface)
            and isinstance(ctx.patch.curve, (LineCurve, ExactLineCurve))
        )
    ):
        boundary_hit = _plane_boundary_hit(
            ctx.model,
            ctx.face,
            ctx.point,
            ctx.patch,
            ctx.path,
            ctx.orientation,
            ctx.policy,
            embedding=ctx.embedding,
        )
        if boundary_hit is not None and trim == 0:
            return boundary_hit
        if boundary_hit is not None:
            plane_lower = cand.carrier_distance[0]
            if boundary_hit.upper - plane_lower <= ctx.policy.ambiguity_tolerance:
                return _Hit(
                    2,
                    ctx.face,
                    boundary_hit.point,
                    boundary_hit.parameters,
                    min(plane_lower, boundary_hit.lower),
                    boundary_hit.upper,
                    _SEAM,
                    boundary_hit.normal,
                    boundary_hit.tangents,
                    ctx.path,
                )
        if isinstance(ctx.patch, PlanePatch) and cand.exact_uv is not None:
            intervals = tuple(coefficient_interval(value) for value in cand.exact_uv)
            uv_box = np.asarray(
                (
                    tuple(
                        fraction_endpoint(pair[0], upper=False, saturate=True)
                        for pair in intervals
                    ),
                    tuple(
                        fraction_endpoint(pair[1], upper=True, saturate=True)
                        for pair in intervals
                    ),
                )
            )
            outside = bool(np.any(uv_box[1] < bounds[0]) or np.any(uv_box[0] > bounds[1]))
            domain = ctx.model.trim_domains[ctx.face]
            if not outside and domain is not None and not domain.numeric_only:
                trim_cache = None
                if ctx.enclosures is not None and domain.curve_loops:
                    trim_cache = ctx.enclosures.get(ctx.face)
                    if trim_cache is None:
                        trim_cache = domain.prepare_enclosures()
                        ctx.enclosures[ctx.face] = trim_cache
                decision = domain.classify_boxes(uv_box[None], enclosures=trim_cache)
                outside = bool(
                    np.asarray(decision.resolved[0])
                    and not np.asarray(decision.inside[0])
                    and not np.asarray(decision.boundary[0])
                )
            if outside:
                boundary_box = _source_boundary_bounds(
                    ctx.model,
                    ctx.face,
                    ctx.point,
                    ctx.path,
                    ctx.policy,
                    lifts=ctx.lifts,
                    boxes=ctx.boxes,
                    distance_threshold=ctx.distance_threshold,
                )
                if boundary_box is not None:
                    return _Hit(
                        2,
                        ctx.face,
                        _NAN3.copy(),
                        _NAN2.copy(),
                        boundary_box[0],
                        boundary_box[1],
                        _UNRESOLVED,
                        _NAN3.copy(),
                        _NAN_FRAME3.copy(),
                        ctx.path,
                    )
    return _cylindrical_trim_distance(
        ctx.model,
        ctx.face,
        ctx.point,
        ctx.path,
        ctx.policy,
        enclosures=ctx.enclosures,
        lifts=ctx.lifts,
        boxes=ctx.boxes,
        distance_threshold=ctx.distance_threshold,
        angle_bounds=ctx.angle_bounds,
    ) or _unresolved(2, ctx.face, ctx.path)


def _project_face(
    model: BRepModel,
    face: int,
    point: np.ndarray,
    path: tuple[str, ...],
    orientation: float,
    policy: BRepProjectionPolicy,
    /,
    *,
    embedding: PlanarEmbedding | None,
    affine_frame: _AffineProjectionFrame | None,
    enclosures: dict[int, TrimEnclosures] | None = None,
    lifts: dict[tuple[int, int], bool] | None = None,
    boxes: dict[int, np.ndarray] | None = None,
    distance_threshold: float | None = None,
    angle_bounds: dict[int, tuple[float, float] | None] | None = None,
    defer_frame: bool = False,
    defer_candidate: bool = False,
    prepared: _PreparedFace | None = None,
    preparation: _ProjectionPreparation | None = None,
) -> _Hit:
    prepared_face = _prepare_face(model, face) if prepared is None else prepared
    ctx = _ProjectionContext(
        model=model,
        face=face,
        patch=model.patches[face],
        point=point,
        path=path,
        orientation=orientation,
        policy=policy,
        embedding=embedding,
        affine_frame=affine_frame,
        enclosures=enclosures,
        lifts=lifts,
        boxes=boxes,
        distance_threshold=distance_threshold,
        angle_bounds=angle_bounds,
        defer_frame=defer_frame,
        defer_candidate=defer_candidate,
        prepared=prepared_face,
        preparation=preparation,
    )
    dispatched = _dispatch_face_carrier(ctx)
    if isinstance(dispatched, _Hit):
        return dispatched
    if (
        ctx.distance_threshold is not None
        and dispatched.carrier_distance[0] > ctx.distance_threshold
    ):
        return _Hit(
            2,
            ctx.face,
            _NAN3.copy(),
            _NAN2.copy(),
            dispatched.carrier_distance[0],
            np.inf,
            _UNRESOLVED,
            _NAN3.copy(),
            _NAN_FRAME3.copy(),
            ctx.path,
        )
    bounds = prepared_face.bounds
    uv = dispatched.uv
    for axis, period in enumerate(ctx.patch.periods):
        if period is not None:
            representative = _periodic_parameter(
                float(uv[axis]), bounds[0, axis], bounds[1, axis], period
            )
            if representative is None:
                return _cylindrical_trim_distance(
                    ctx.model,
                    ctx.face,
                    ctx.point,
                    ctx.path,
                    ctx.policy,
                    enclosures=ctx.enclosures,
                    lifts=ctx.lifts,
                    boxes=ctx.boxes,
                    distance_threshold=ctx.distance_threshold,
                    angle_bounds=ctx.angle_bounds,
                ) or _unresolved(2, ctx.face, ctx.path)
            uv[axis] = representative
    outside_bounds = bool(np.any(uv < bounds[0]) or np.any(uv > bounds[1]))
    if (
        dispatched.rectangle_closest
        and not outside_bounds
        and (prepared_face.natural_rectangle or prepared_face.full_rectangle)
    ):
        trim: int | None = 1
    else:
        trim = (
            0
            if outside_bounds
            else _trim_classification(
                ctx.model,
                ctx.face,
                uv,
                enclosures=ctx.enclosures,
                coarse_chords=(
                    None if ctx.preparation is None else ctx.preparation.coarse_chords
                ),
            )
        )
    if trim is None or trim == 0:
        return _resolve_outside_trim_face_hit(ctx, dispatched, trim)
    return _finalize_in_trim_face_hit(ctx, dispatched, trim)


# Cranley-Patterson shift of the Sobol points: 40-bit dyadic images of
# sqrt(2) - 1, sqrt(3) - 1 and sqrt(5) - 2 keep the early directions off the
# axis-aligned and diagonal directions of typical CAD sources.
_CONTAINMENT_RAY_SHIFT = tuple(
    Fraction(round(value * 2**40), 2**40)
    for value in (sqrt(2.0) - 1.0, sqrt(3.0) - 1.0, sqrt(5.0) - 2.0)
)


def _containment_ray_directions() -> Iterator[tuple[Fraction, Fraction, Fraction]]:
    """Yield an unbounded deterministic sequence of exact dyadic ray directions.

    Direction ``n`` is the shifted three-dimensional Sobol point ``n`` (primitive
    polynomials ``1``, ``x + 1``, ``x^2 + x + 1``) mapped from the unit cube to
    ``[-1, 1)^3``. The Sobol points are dense in the cube, the shift modulo one is
    a homeomorphism of the torus and radial projection maps a dense cube subset
    onto a dense subset of the sphere, so the sequence enters every open set of
    directions. Every coordinate is dyadic with at most ``40 + log2(n + 1)``
    fraction bits.
    """
    numbers: tuple[list[int], list[int], list[int]] = ([], [], [])
    index = 0
    while True:
        length = index.bit_length()
        while len(numbers[0]) < length:
            count = len(numbers[0])
            numbers[0].append(1)
            second, third = numbers[1], numbers[2]
            second.append(1 if count == 0 else (2 * second[-1]) ^ second[-1])
            third.append(
                (1, 3)[count]
                if count < 2
                else (2 * third[-1]) ^ (4 * third[-2]) ^ third[-2]
            )
        components: list[Fraction] = []
        for direction_numbers, shift in zip(numbers, _CONTAINMENT_RAY_SHIFT, strict=True):
            value = 0
            for bit in range(length):
                if index >> bit & 1:
                    value ^= direction_numbers[bit] << (length - bit - 1)
            point = Fraction(value, 1 << length) + shift
            point -= floor(point)
            components.append(2 * point - 1)
        index += 1
        if any(components):
            yield components[0], components[1], components[2]


@dataclass(frozen=True, slots=True)
class _ExactCylinder:
    origin: tuple[Fraction, Fraction, Fraction]
    first: tuple[Fraction, Fraction, Fraction]
    second: tuple[Fraction, Fraction, Fraction]
    axis: tuple[Fraction, Fraction, Fraction]
    axis_squared: Fraction
    radius: Fraction
    native_angle_bounds: tuple[float, float]


@dataclass(frozen=True, slots=True)
class _ExactTorus:
    center: tuple[Fraction, Fraction, Fraction]
    first: tuple[Fraction, Fraction, Fraction]
    second: tuple[Fraction, Fraction, Fraction]
    axis: tuple[Fraction, Fraction, Fraction]
    major: Fraction
    minor: Fraction


# A containment ray carrier: an exact cylinder or ring torus, or a plane frame
# with its normal.
type _RayCarrier = tuple[
    int,
    _ExactCylinder | _ExactTorus | tuple[_AffineProjectionFrame, tuple[ExactScalar, ...]],
]


def _rational_dot(left: Sequence[Fraction], right: Sequence[Fraction], /) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _exact_cylinder(model: BRepModel, face: int, /) -> _ExactCylinder | None:
    """Exact rational frame of a periodic cylinder face, or ``None``."""
    patch = model.patches[face]
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    if isinstance(patch, CylinderPatch):
        cylinder, rate = patch, Fraction(1)
    elif isinstance(patch, RevolutionSurface):
        from ._intersection import _revolution_cylinder_view
        from ._intersection_curve import SurfaceRegion

        view = _revolution_cylinder_view(SurfaceRegion(patch, bounds))
        if view is None or not isinstance(view[0].patch, CylinderPatch):
            return None
        cylinder, rate = view[0].patch, view[1]
    else:
        return None
    vectors = (
        cylinder.origin_exact,
        cylinder.first_axis_exact,
        cylinder.second_axis_exact,
        cylinder.axis_exact,
    )
    if any(
        not all(isinstance(value, Fraction) for value in vector) for vector in vectors
    ) or not isinstance(cylinder.radius_exact, Fraction):
        return None
    origin, first, second, unit_axis = (
        cast(tuple[Fraction, Fraction, Fraction], tuple(vector)) for vector in vectors
    )
    # The canonical proxy uses physical axial distance. Restore the source
    # profile parameter, including a negative or non-unit authored rate.
    axis = cast(
        tuple[Fraction, Fraction, Fraction], tuple(rate * value for value in unit_axis)
    )
    radius = cylinder.radius_exact
    axis_squared = _rational_dot(axis, axis)
    period = patch.periods[0]
    if (
        period is None
        or radius <= 0
        or axis_squared == 0
        or _rational_dot(first, first) != 1
        or _rational_dot(second, second) != 1
        or _rational_dot(first, second) != 0
        or _rational_dot(first, axis) != 0
        or _rational_dot(second, axis) != 0
    ):
        return None
    native = _native_chart_bounds(model, face)
    if native is None:
        return None
    return _ExactCylinder(
        origin,
        first,
        second,
        axis,
        axis_squared,
        radius,
        native,
    )


def _cylinder_chart_lifts(
    context: Any,
    angle: Any,
    height: Any,
    chart: np.ndarray,
    native_bounds: tuple[float, float],
    /,
) -> tuple[np.ndarray, ...] | None:
    """Enclose all possible lifts, refusing source-root endpoint gaps."""
    from mpmath.libmp import to_rational

    from ._intersection_projection import _bounds, _scalar

    angle_bounds = _bounds(angle)
    height_bounds = _bounds(height)
    if not np.all(np.isfinite((*angle_bounds, *height_bounds))):
        return None
    if angle_bounds[1] - angle_bounds[0] >= pi:
        return None
    native_lower, native_upper = native_bounds
    period = 2 * context.pi
    first = (_scalar(context, Fraction.from_float(native_lower)) - angle) / period
    last = (_scalar(context, Fraction.from_float(native_upper)) - angle) / period
    first_turn = ceil(Fraction(*to_rational(first._mpi_[0])))
    last_turn = floor(Fraction(*to_rational(last._mpi_[1])))
    boxes: list[np.ndarray] = []
    for turn in range(first_turn, last_turn + 1):
        angle_lower, angle_upper = _bounds(angle + turn * period)
        if (angle_upper > chart[1, 0] and angle_lower <= native_upper) or (
            angle_lower < chart[0, 0] and angle_upper >= native_lower
        ):
            return None
        box = np.asarray(
            ((angle_lower, height_bounds[0]), (angle_upper, height_bounds[1]))
        )
        if np.any(box[1] < chart[0]) or np.any(box[0] > chart[1]):
            continue
        if np.any(box[0] < chart[0]) or np.any(box[1] > chart[1]):
            return None
        boxes.append(box)
    return tuple(boxes)


def _cylinder_trim_interval(
    model: BRepModel,
    face: int,
    cylinder: _ExactCylinder,
    context: Any,
    x: Any,
    y: Any,
    height: Any,
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> int | None:
    """Classify every possible native chart lift of a certified ray crossing."""
    if model.patches[face].native_period_symbols()[0] != "two_pi":
        return None
    try:
        chart = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        boxes = _cylinder_chart_lifts(
            context, context.atan2(y, x), height, chart, cylinder.native_angle_bounds
        )
        if boxes is None:
            return None
        domain = model.trim_domains[face]
        if domain is None or domain.numeric_only:
            return None
        prepared = None
        if enclosures is not None and domain.curve_loops:
            prepared = enclosures.get(face)
            if prepared is None:
                prepared = domain.prepare_enclosures()
                enclosures[face] = prepared
        inside = False
        for box in boxes:
            decision = domain.classify_boxes(box[None], enclosures=prepared)
            if not bool(np.asarray(decision.resolved[0])) or bool(
                np.asarray(decision.boundary[0])
            ):
                return None
            inside = inside or bool(np.asarray(decision.inside[0]))
        return int(inside)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def _cylinder_frame_point(
    cylinder: _ExactCylinder, point: tuple[Fraction, Fraction, Fraction], /
) -> tuple[tuple[Fraction, Fraction, Fraction], Fraction, Fraction, Fraction]:
    """Relative vector, both radial frame coordinates and the radial excess."""
    relative = (
        point[0] - cylinder.origin[0],
        point[1] - cylinder.origin[1],
        point[2] - cylinder.origin[2],
    )
    x = _rational_dot(relative, cylinder.first)
    y = _rational_dot(relative, cylinder.second)
    return relative, x, y, x * x + y * y - cylinder.radius * cylinder.radius


def _cylinder_contains_origin(
    model: BRepModel,
    face: int,
    cylinder: _ExactCylinder,
    ray_origin: tuple[Fraction, Fraction, Fraction],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> bool:
    """Whether the ray origin lies on (or float-undecidably near) the trimmed face."""
    relative, x, y, constant = _cylinder_frame_point(cylinder, ray_origin)
    if constant != 0:
        return False
    from ._intersection_curve import interval_context
    from ._intersection_projection import _scalar

    context = interval_context(80)
    height = _rational_dot(relative, cylinder.axis) / cylinder.axis_squared
    return (
        _cylinder_trim_interval(
            model,
            face,
            cylinder,
            context,
            _scalar(context, x),
            _scalar(context, y),
            _scalar(context, height),
            enclosures=enclosures,
        )
        != 0
    )


def _ray_cylinder_crossings(
    model: BRepModel,
    face: int,
    cylinder: _ExactCylinder,
    ray_origin: tuple[Fraction, Fraction, Fraction],
    ray_direction: tuple[Fraction, Fraction, Fraction],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> int | None:
    """Count transversal crossings of an exact ray with a trimmed cylinder face.

    The ray meets the infinite cylinder where ``A t^2 + B t + C = 0`` with
    exact rational coefficients; the discriminant and the signs of both roots
    are decided exactly. Each positive root is then classified against the
    face trim. A tangent ray, a ray along the wall or a crossing on (or
    float-undecidably near) a trim boundary is not generic and returns
    ``None``. The origin is off the trimmed face (`_cylinder_contains_origin`),
    so a root ``t = 0`` is not a crossing.
    """
    from ._intersection_curve import interval_context
    from ._intersection_projection import _scalar

    context = interval_context(80)
    relative, x, y, constant = _cylinder_frame_point(cylinder, ray_origin)
    rate = (
        _rational_dot(ray_direction, cylinder.first),
        _rational_dot(ray_direction, cylinder.second),
    )
    quadratic = rate[0] * rate[0] + rate[1] * rate[1]
    linear = 2 * (x * rate[0] + y * rate[1])
    if quadratic == 0:
        # A ray parallel to the axis never crosses unless it runs along the wall.
        return None if constant == 0 else 0
    parameters: list[Any] = []
    if constant == 0:
        # The origin lies on the cylinder outside the face: the only other root
        # is t = -B / A, a tangent ray when B = 0.
        if linear == 0:
            return None
        if linear < 0:
            parameters.append(_scalar(context, -linear / quadratic))
    else:
        discriminant = linear * linear - 4 * quadratic * constant
        if discriminant < 0:
            return 0
        if discriminant == 0:
            return None
        # With A > 0: t+ > 0 iff B < 0 or C < 0, and t- > 0 iff B < 0 and C > 0.
        root_discriminant = context.sqrt(_scalar(context, discriminant))
        for sign, positive in (
            (1, linear < 0 or constant < 0),
            (-1, linear < 0 and constant > 0),
        ):
            if positive:
                parameters.append(
                    (-_scalar(context, linear) + sign * root_discriminant)
                    / _scalar(context, 2 * quadratic)
                )
    axial = (
        _rational_dot(relative, cylinder.axis),
        _rational_dot(ray_direction, cylinder.axis),
    )
    crossings = 0
    for parameter in parameters:
        trim = _cylinder_trim_interval(
            model,
            face,
            cylinder,
            context,
            _scalar(context, x) + parameter * _scalar(context, rate[0]),
            _scalar(context, y) + parameter * _scalar(context, rate[1]),
            (_scalar(context, axial[0]) + parameter * _scalar(context, axial[1]))
            / _scalar(context, cylinder.axis_squared),
            enclosures=enclosures,
        )
        if trim is None or trim < 0:
            return None
        crossings += trim
    return crossings


def _exact_torus(model: BRepModel, face: int, /) -> _ExactTorus | None:
    """Exact rational orthonormal frame of a doubly periodic ring-torus face."""
    patch = model.patches[face]
    if not isinstance(patch, TorusPatch) or patch.native_period_symbols() != (
        "two_pi",
        "two_pi",
    ):
        return None
    vectors = (
        patch.center_exact,
        patch.first_axis_exact,
        patch.second_axis_exact,
        patch.axis_exact,
    )
    major, minor = patch.major_radius_exact, patch.minor_radius_exact
    if (
        any(not all(isinstance(v, Fraction) for v in vector) for vector in vectors)
        or not isinstance(major, Fraction)
        or not isinstance(minor, Fraction)
        or not major > minor > 0
    ):
        return None
    center, first, second, axis = (
        cast(tuple[Fraction, Fraction, Fraction], tuple(vector)) for vector in vectors
    )
    frame = (first, second, axis)
    if any(
        _rational_dot(left, right) != int(i == j)
        for i, left in enumerate(frame)
        for j, right in enumerate(frame)
    ):
        return None
    domain = model.trim_domains[face]
    if domain is None or domain.numeric_only:
        return None
    return _ExactTorus(center, first, second, axis, major, minor)


def _torus_ray_quartic(
    torus: _ExactTorus,
    origin: tuple[Fraction, Fraction, Fraction],
    direction: tuple[Fraction, Fraction, Fraction],
    /,
) -> tuple[Fraction, ...]:
    """Ascending exact coefficients of the torus implicit along ``origin + t direction``.

    ``(|w|^2 + R^2 - r^2)^2 - 4 R^2 (|w|^2 - (w.a)^2)`` with ``w = p(t) - c``.
    """
    offset = tuple(o - c for o, c in zip(origin, torus.center, strict=True))
    norm = (
        _rational_dot(offset, offset),
        2 * _rational_dot(offset, direction),
        _rational_dot(direction, direction),
    )
    height = (_rational_dot(offset, torus.axis), _rational_dot(direction, torus.axis))
    shifted = (norm[0] + torus.major**2 - torus.minor**2, norm[1], norm[2])
    four = 4 * torus.major**2
    radial = (
        norm[0] - height[0] ** 2,
        norm[1] - 2 * height[0] * height[1],
        norm[2] - height[1] ** 2,
    )
    square = [Fraction(0)] * 5
    for i, left in enumerate(shifted):
        for j, right in enumerate(shifted):
            square[i + j] += left * right
    for index, value in enumerate(radial):
        square[index] -= four * value
    return tuple(square)


def _periodic_chart_lifts(
    context: Any, angles: tuple[Any, Any], chart: np.ndarray, /
) -> tuple[np.ndarray, ...] | None:
    """All 2π lifts of a doubly periodic parameter enclosure inside ``chart``.

    A lift straddling the chart boundary is undecidable here and refuses.
    """
    from ._intersection_projection import _bounds

    period = 2 * pi
    per_axis: list[list[tuple[float, float]]] = []
    for axis, angle in enumerate(angles):
        lower, upper = _bounds(angle)
        if not np.isfinite(lower) or not np.isfinite(upper) or upper - lower >= pi:
            return None
        lifts: list[tuple[float, float]] = []
        first_turn = floor((chart[0, axis] - upper) / period) - 1
        last_turn = ceil((chart[1, axis] - lower) / period) + 1
        for turn in range(first_turn, last_turn + 1):
            lo, hi = _bounds(angle + turn * 2 * context.pi)
            if hi < chart[0, axis] or lo > chart[1, axis]:
                continue
            if lo < chart[0, axis] or hi > chart[1, axis]:
                return None
            lifts.append((lo, hi))
        per_axis.append(lifts)
    return tuple(
        np.asarray(((u[0], v[0]), (u[1], v[1])), dtype=np.float64)
        for u in per_axis[0]
        for v in per_axis[1]
    )


def _torus_trim_point(
    model: BRepModel,
    face: int,
    torus: _ExactTorus,
    context: Any,
    point: tuple[Any, Any, Any],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> int | None:
    """Classify a certified point enclosure on the torus against the face trim.

    Returns ``1`` inside, ``0`` outside, ``None`` on or undecidably near the
    trim boundary, a chart seam, or the torus axis.
    """
    from ._intersection_projection import _bounds, _scalar

    try:
        relative = tuple(
            value - _scalar(context, c)
            for value, c in zip(point, torus.center, strict=True)
        )

        def dot(vector: tuple[Fraction, Fraction, Fraction]) -> Any:
            return sum(
                (r * _scalar(context, v) for r, v in zip(relative, vector, strict=True)),
                _scalar(context, Fraction(0)),
            )

        x, y, height = dot(torus.first), dot(torus.second), dot(torus.axis)
        rho = context.sqrt(x * x + y * y)
        if _bounds(rho)[0] <= 0.0:
            return None
        longitude = context.atan2(y, x)
        tube = context.atan2(height, rho - _scalar(context, torus.major))
        chart = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        boxes = _periodic_chart_lifts(context, (longitude, tube), chart)
        if boxes is None:
            return None
        domain = model.trim_domains[face]
        if domain is None or domain.numeric_only:
            return None
        prepared = None
        if enclosures is not None and domain.curve_loops:
            prepared = enclosures.get(face)
            if prepared is None:
                prepared = domain.prepare_enclosures()
                enclosures[face] = prepared
        inside = False
        for box in boxes:
            decision = domain.classify_boxes(box[None], enclosures=prepared)
            if not bool(np.asarray(decision.resolved[0])) or bool(
                np.asarray(decision.boundary[0])
            ):
                return None
            inside = inside or bool(np.asarray(decision.inside[0]))
        return int(inside)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def _torus_contains_origin(
    model: BRepModel,
    face: int,
    torus: _ExactTorus,
    origin: tuple[Fraction, Fraction, Fraction],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> bool:
    """Whether the exact origin lies on (or undecidably near) the trimmed torus face."""
    from ._intersection_curve import interval_context
    from ._intersection_projection import _scalar

    if _torus_ray_quartic(torus, origin, (Fraction(0), Fraction(0), Fraction(1)))[0]:
        return False
    context = interval_context(80)
    point = cast(tuple[Any, Any, Any], tuple(_scalar(context, value) for value in origin))
    return (
        _torus_trim_point(model, face, torus, context, point, enclosures=enclosures) != 0
    )


_TORUS_ROOT_TOLERANCE = Fraction(1, 1 << 80)


def _ray_torus_crossings(
    model: BRepModel,
    face: int,
    torus: _ExactTorus,
    ray_origin: tuple[Fraction, Fraction, Fraction],
    ray_direction: tuple[Fraction, Fraction, Fraction],
    /,
    *,
    enclosures: dict[int, TrimEnclosures] | None = None,
) -> int | None:
    """Count transversal crossings of an exact ray with a trimmed ring-torus face.

    The ray meets the torus at the real roots of an exact rational quartic in
    the ray parameter. Roots are isolated exactly (square-free Sturm isolation
    in ``phydrax.algebraic``); a repeated positive root is a tangency and
    refuses the direction. The origin is off the trimmed face
    (`_torus_contains_origin`), so a root ``t = 0`` is deflated and never
    counted. Each simple positive root's certified point enclosure is
    classified against the face trim on every chart lift.

    Termination of the caller's direction sequence: for an origin off the
    trimmed face, the directions with a repeated root (tangent lines through
    the origin form an algebraic cone of codimension one) or a crossing on a
    trim curve, chart seam or axis form a closed nowhere-dense set, so the
    dense direction sequence reaches a decisive ray after finitely many tries.
    """
    from phydrax.algebraic._exact_univariate import RealRootIsolator

    from ._intersection_curve import interval_context
    from ._intersection_projection import _interval, _scalar

    coefficients = list(_torus_ray_quartic(torus, ray_origin, ray_direction))
    if coefficients[0] == 0:
        coefficients.pop(0)
        if coefficients[0] == 0:
            # A tangent ray from an origin on the untrimmed torus.
            return None
    isolator = RealRootIsolator(tuple(coefficients))
    tolerance = _TORUS_ROOT_TOLERANCE
    while True:
        roots = isolator.isolate(tolerance=tolerance)
        # Zero is not a root after deflation, so refinement separates it.
        if all(upper < 0 or lower > 0 for lower, upper, _ in roots):
            break
        tolerance /= 2
    positive = [(lower, upper, m) for lower, upper, m in roots if lower > 0]
    if any(multiplicity != 1 for _, _, multiplicity in positive):
        return None
    context = interval_context(80)
    crossings = 0
    for lower, upper, _ in positive:
        parameter = _interval(context, lower, upper)
        point = cast(
            tuple[Any, Any, Any],
            tuple(
                _scalar(context, o) + parameter * _scalar(context, d)
                for o, d in zip(ray_origin, ray_direction, strict=True)
            ),
        )
        trim = _torus_trim_point(
            model, face, torus, context, point, enclosures=enclosures
        )
        if trim is None:
            return None
        crossings += trim
    return crossings


@dataclass(frozen=True)
class _ProfileLine:
    """Profile segment in meridian form: exact end heights and radial vectors.

    Heights and radial vectors are affine along the segment; the radial vectors
    are parallel and point to one side of the axis.
    """

    heights: tuple[ExactScalar, ExactScalar]
    radials: tuple[_ExactVector, _ExactVector]


@dataclass(frozen=True)
class _ArcEnd:
    """End of a height-monotone circle piece.

    ``exact`` is the exact height of a turning point (top or bottom of the
    profile circle); a trim end carries only its binary64 ``height``.
    """

    height: float
    exact: ExactScalar | None


@dataclass(frozen=True)
class _ProfileArc:
    """Height-monotone piece of a profile circle in the meridian half-plane.

    At height ``h`` its distance from the axis is
    ``sqrt(center_radial_squared) + side * sqrt(radius_squared - (h - center_height)^2)``.
    """

    center_height: ExactScalar
    center_radial_squared: ExactScalar
    radius_squared: ExactScalar
    side: int
    ends: tuple[_ArcEnd, _ArcEnd]
    tolerance: float


@dataclass(frozen=True)
class _RevolutionProfile:
    """Meridian profile of a solid bounded only by full-turn revolution faces."""

    origin: _ExactVector
    axis: _ExactVector
    lines: tuple[_ProfileLine, ...]
    arcs: tuple[_ProfileArc, ...]


def _profile_line(
    curve: LineCurve | ExactLineCurve,
    bounds: np.ndarray,
    origin: _ExactVector,
    axis: _ExactVector,
    /,
) -> _ProfileLine | None:
    if isinstance(curve, LineCurve):
        start, direction = curve.origin_exact, curve.direction_exact
    else:
        start = curve.first_exact
        direction = tuple(
            last - first
            for first, last in zip(curve.first_exact, curve.last_exact, strict=True)
        )
    ends = tuple(
        tuple(
            start[index] + parameter * direction[index] - origin[index]
            for index in range(3)
        )
        for parameter in (Fraction(float(value)) for value in bounds[:, 1])
    )
    heights = (_exact_dot(ends[0], axis), _exact_dot(ends[1], axis))
    radials = tuple(
        (
            end[0] - height * axis[0],
            end[1] - height * axis[1],
            end[2] - height * axis[2],
        )
        for end, height in zip(ends, heights, strict=True)
    )
    # A profile segment lies in one meridian half-plane.
    if any(value != 0 for value in _exact_cross(radials[0], radials[1])) or (
        _exact_dot(radials[0], radials[1]) < 0
    ):
        return None
    return _ProfileLine(heights, (radials[0], radials[1]))


def _profile_arcs(
    patch: RevolutionSurface,
    curve: CircleCurve,
    bounds: np.ndarray,
    origin: _ExactVector,
    axis: _ExactVector,
    /,
) -> tuple[_ProfileArc, ...] | None:
    """Split a profile circle (arc) into height-monotone meridian pieces.

    The circle plane must contain the axis exactly. In the meridian frame
    ``(m, a)`` a circle point sits at angle ``theta = turn t + phase`` from the
    center; turning points ``theta = pi/2 + k pi`` have exact heights, trim
    ends of a partial arc binary64 ones.
    """
    center = tuple(
        value - base for value, base in zip(curve.center_exact, origin, strict=True)
    )
    normal = _exact_cross(curve.first_axis_exact, curve.second_axis_exact)
    if _exact_dot(normal, axis) != 0 or _exact_dot(normal, center) != 0:
        return None
    center_height = _exact_dot(center, axis)
    center_radial = tuple(
        center[index] - center_height * axis[index] for index in range(3)
    )
    center_radial_squared = _exact_dot(center_radial, center_radial)
    radius = float(curve.radius_exact)
    axis_ = np.asarray([float(value) for value in axis], dtype=np.float64)
    first = np.asarray(
        [float(value) for value in curve.first_axis_exact], dtype=np.float64
    )
    second = np.asarray(
        [float(value) for value in curve.second_axis_exact], dtype=np.float64
    )
    start, stop = (float(value) for value in bounds[:, 1])
    period = patch.periods[1]
    whole = period is not None and Fraction(stop) - Fraction(start) == Fraction(
        float(period)
    )
    if center_radial_squared != 0:
        meridian = np.asarray([float(value) for value in center_radial], dtype=np.float64)
    else:
        middle = 0.5 * (start + stop)
        offset = np.cos(middle) * first + np.sin(middle) * second
        meridian = offset - float(binary64_dot(offset, axis_)) * axis_
    length = float(binary64_norm(meridian))
    if not length > 1.0e-6 * max(1.0, radius):
        return None
    meridian /= length
    orientation = float(
        binary64_dot(first, meridian) * binary64_dot(second, axis_)
        - binary64_dot(second, meridian) * binary64_dot(first, axis_)
    )
    if abs(abs(orientation) - 1.0) > 1.0e-9:
        return None
    turn = 1.0 if orientation > 0.0 else -1.0
    phase = float(np.arctan2(binary64_dot(first, axis_), binary64_dot(first, meridian)))
    if whole:
        low, high = -0.5 * pi, 1.5 * pi
    else:
        low, high = sorted((phase + turn * start, phase + turn * stop))
    snap = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(low), abs(high))
    turns = [
        0.5 * pi + k * pi
        for k in range(
            ceil((low - snap - 0.5 * pi) / pi),
            floor((high + snap - 0.5 * pi) / pi) + 1,
        )
    ]
    angles: list[tuple[float, int | None]] = []
    if not turns or abs(turns[0] - low) > snap:
        angles.append((low, None))
    angles.extend((angle, round((angle - 0.5 * pi) / pi)) for angle in turns)
    if not turns or abs(turns[-1] - high) > snap:
        angles.append((high, None))
    center_height_ = float(center_height)
    center_distance = sqrt(float(center_radial_squared))
    tolerance = (
        64.0
        * np.finfo(np.float64).eps
        * max(1.0, abs(center_height_), center_distance, radius)
    )
    # The arc must stay in the half-plane of its meridian direction.
    lowest = min(float(np.cos(angle)) for angle, _ in angles)
    if any(low < pi + 2.0 * k * pi < high for k in range(-2, 3)):
        lowest = -1.0
    if center_distance + radius * lowest < -tolerance:
        return None
    radius_exact = curve.radius_exact

    def end(angle: float, k: int | None, /) -> _ArcEnd:
        if k is None:
            return _ArcEnd(center_height_ + radius * float(np.sin(angle)), None)
        exact = center_height + (radius_exact if k % 2 == 0 else -radius_exact)
        return _ArcEnd(float(exact), exact)

    pieces: list[_ProfileArc] = []
    for (first_angle, first_k), (last_angle, last_k) in zip(
        angles, angles[1:], strict=False
    ):
        cosine = float(np.cos(0.5 * (first_angle + last_angle)))
        if abs(cosine) < 1.0e-12:
            return None
        pieces.append(
            _ProfileArc(
                center_height,
                center_radial_squared,
                radius_exact * radius_exact,
                1 if cosine > 0.0 else -1,
                (end(first_angle, first_k), end(last_angle, last_k)),
                tolerance,
            )
        )
    return tuple(pieces)


def _upper_half_profile_admitted(
    lower: ConicParameterRoot, upper: ConicParameterRoot, /
) -> bool:
    """Prove the ordered profile stays on one upper semicircle, not a wrapped arc."""
    return (
        lower.turns == upper.turns
        and lower.sine_exact >= 0
        and upper.sine_exact >= 0
        and lower.parameter_upper < upper.parameter_lower
    )


def _analytic_revolution_profile(
    model: BRepModel, solid: int, /
) -> _RevolutionProfile | None:
    """Prove a closed coaxial annulus/strip boundary as a meridian profile."""
    from ._boolean_core import PeriodicPCurve
    from ._constructors import _check_solid_edge_balance
    from ._model import _certify_edge_face_gap_bounds
    from ._patches import TorusRootedCirclePCurve
    from ._source_repair_face_completion import (
        _annulus_face,
        _annulus_rings,
        _strip_face,
        _strip_rings,
    )

    geometry = model.geometry
    faces = model.topology.solid_faces[solid]
    cylinders = [
        model.patches[face]
        for face in faces
        if isinstance(model.patches[face], CylinderPatch)
    ]
    if not cylinders or geometry.edge_vertex_gap_bounds is not None:
        return None
    reference = cylinders[0]
    if not isinstance(reference, CylinderPatch):
        return None
    if any(
        not isinstance(value, Fraction)
        for value in (
            *reference.origin_exact,
            *reference.axis_exact,
            *reference.first_axis_exact,
        )
    ):
        return None
    origin = cast(_ExactVector, reference.origin_exact)
    axis = cast(_ExactVector, reference.axis_exact)
    radial_axis = cast(_ExactVector, reference.first_axis_exact)
    if (
        _exact_dot(axis, axis) != 1
        or _exact_dot(radial_axis, radial_axis) != 1
        or _exact_dot(axis, radial_axis) != 0
    ):
        return None
    try:
        _check_solid_edge_balance(
            geometry, np.asarray(model.orientation, dtype=np.float64)
        )
        gaps = _certify_edge_face_gap_bounds(
            geometry,
            model.patches,
            parameter_bounds=model.parameter_bounds,
            exact_unsupported=True,
            certified_degenerate_coedges=True,
        )
        if gaps is None or any(gap != 0 for gap in gaps):
            return None
        lines: list[_ProfileLine] = []
        arcs: list[_ProfileArc] = []

        def ring_data(ring: tuple[int, ...]) -> tuple[CircleCurve, ExactScalar]:
            edge = geometry.coedge_edges[ring[0]]
            curve = geometry.curves[geometry.edge_curves[edge]]
            if not isinstance(curve, CircleCurve):
                raise ValueError("A revolution profile boundary must be circular.")
            delta = tuple(a - b for a, b in zip(curve.center_exact, origin, strict=True))
            height = _exact_dot(delta, axis)
            if any(a != height * b for a, b in zip(delta, axis, strict=True)):
                raise ValueError("A revolution profile boundary must share the axis.")
            return curve, height

        for face in faces:
            patch = model.patches[face]
            if isinstance(patch, PlanePatch):
                _annulus_face(model, model, face)
                rings = _annulus_rings(geometry, face)
                first, last = (ring_data(ring) for ring in rings)
                if first[1] != last[1]:
                    return None
                lines.append(
                    _ProfileLine(
                        (first[1], last[1]),
                        (
                            cast(
                                _ExactVector,
                                tuple(first[0].radius_exact * x for x in radial_axis),
                            ),
                            cast(
                                _ExactVector,
                                tuple(last[0].radius_exact * x for x in radial_axis),
                            ),
                        ),
                    )
                )
            elif isinstance(patch, (CylinderPatch, TorusPatch)):
                if patch.axis_exact != axis:
                    return None
                support_center = (
                    patch.origin_exact
                    if isinstance(patch, CylinderPatch)
                    else patch.center_exact
                )
                offset = tuple(a - b for a, b in zip(support_center, origin, strict=True))
                if any(_exact_cross(offset, axis)):
                    return None
                _strip_face(model, model, face)
                rings = _strip_rings(geometry, face)[:2]
                data = [ring_data(ring) for ring in rings]
                if isinstance(patch, CylinderPatch):
                    if any(curve.radius_exact != patch.radius_exact for curve, _ in data):
                        return None
                    radial = cast(
                        _ExactVector, tuple(patch.radius_exact * x for x in radial_axis)
                    )
                    lines.append(_ProfileLine((data[0][1], data[1][1]), (radial, radial)))
                    continue
                roots = []
                for ring, (curve, height) in zip(rings, data, strict=True):
                    chart = geometry.pcurves[ring[0]]
                    while isinstance(chart, PeriodicPCurve):
                        chart = chart.source_curve
                    if not isinstance(chart, TorusRootedCirclePCurve):
                        return None
                    root = chart.root_line.root
                    if (
                        root.sine_exact < 0
                        or curve.radius_exact
                        != patch.major_radius_exact
                        + patch.minor_radius_exact * root.cosine_exact
                    ):
                        return None
                    roots.append((root, height))
                roots.sort(key=lambda item: item[0].parameter_lower)
                lower, upper = roots
                if not _upper_half_profile_admitted(lower[0], upper[0]):
                    return None
                center_height = _exact_dot(offset, axis)
                top = center_height + patch.minor_radius_exact
                endpoints = [(lower[1], _exact_sign(lower[0].cosine_exact))]
                if lower[0].cosine_exact > 0 and upper[0].cosine_exact < 0:
                    endpoints.append((top, 0))
                elif lower[0].cosine_exact * upper[0].cosine_exact < 0:
                    return None
                endpoints.append((upper[1], _exact_sign(upper[0].cosine_exact)))
                for first, last in zip(endpoints, endpoints[1:], strict=False):
                    side = first[1] or last[1]
                    if side not in (-1, 1):
                        return None
                    arcs.append(
                        _ProfileArc(
                            center_height,
                            patch.major_radius_exact * patch.major_radius_exact,
                            patch.minor_radius_exact * patch.minor_radius_exact,
                            side,
                            (
                                _ArcEnd(float(first[0]), first[0]),
                                _ArcEnd(float(last[0]), last[0]),
                            ),
                            0.0,
                        )
                    )
            else:
                return None
        return _RevolutionProfile(origin, axis, tuple(lines), tuple(arcs))
    except (ValueError, TypeError, NotImplementedError):
        return None


def _closed_revolution_profile(
    model: BRepModel, solid: int, /
) -> _RevolutionProfile | None:
    """Meridian profile of a solid whose faces all turn a line or circle fully.

    Every face must be a full-turn revolution about one exact unit axis of a
    line or circle profile lying in a plane through the axis.
    """
    analytic = _analytic_revolution_profile(model, solid)
    if analytic is not None:
        return analytic
    from .._rational import rational_vector

    origin: _ExactVector | None = None
    axis: _ExactVector | None = None
    lines: list[_ProfileLine] = []
    arcs: list[_ProfileArc] = []
    for face in model.topology.solid_faces[solid]:
        patch = model.patches[face]
        if (
            not isinstance(patch, RevolutionSurface)
            or patch.native_period_symbols()[0] != "two_pi"
        ):
            return None
        bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        period = patch.periods[0]
        if (
            period is None
            or not np.isfinite(period)
            or Fraction(float(bounds[1, 0])) - Fraction(float(bounds[0, 0]))
            != Fraction(float(period))
        ):
            return None
        face_origin = rational_vector(np.asarray(patch.axis_origin, dtype=np.float64))
        face_axis = rational_vector(np.asarray(patch.axis_direction, dtype=np.float64))
        if len(face_origin) != 3 or len(face_axis) != 3:
            return None
        face_origin_ = (face_origin[0], face_origin[1], face_origin[2])
        face_axis_ = (face_axis[0], face_axis[1], face_axis[2])
        if origin is None or axis is None:
            if _exact_dot(face_axis_, face_axis_) != 1:
                return None
            origin, axis = face_origin_, face_axis_
        elif face_axis_ != axis or any(
            value != 0
            for value in _exact_cross(
                tuple(a - b for a, b in zip(face_origin_, origin, strict=True)), axis
            )
        ):
            return None
        curve = patch.curve
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            line = _profile_line(curve, bounds, origin, axis)
            if line is None:
                return None
            lines.append(line)
        elif isinstance(curve, CircleCurve):
            pieces = _profile_arcs(patch, curve, bounds, origin, axis)
            if pieces is None:
                return None
            arcs.extend(pieces)
        else:
            return None
    if origin is None or axis is None:
        return None
    return _RevolutionProfile(origin, axis, tuple(lines), tuple(arcs))


def _revolution_profile_contains(
    profile: _RevolutionProfile, point: np.ndarray, /
) -> bool | None:
    """Whether ``point`` lies inside a closed revolution solid; ``None`` on its boundary.

    The point is inside iff its meridian image ``(rho, h)`` lies inside the
    profile region: the ray ``{(r, h) : r > rho}`` crosses the profile curves an
    odd number of times (half-open rule at piece ends). Distances compare
    exactly through their squares and square-root sums; a query within the
    binary64 tolerance of a trimmed arc end height is unresolved.
    """
    from .._rational import rational_vector

    values = rational_vector(np.asarray(point, dtype=np.float64))
    relative = tuple(
        value - base for value, base in zip(values, profile.origin, strict=True)
    )
    height = _exact_dot(relative, profile.axis)
    radial_squared = _exact_dot(relative, relative) - height * height
    crossings = 0
    for line in profile.lines:
        (first, last), (start, stop) = line.heights, line.radials
        squared = (_exact_dot(start, start), _exact_dot(stop, stop))
        if (first == height and squared[0] == radial_squared) or (
            last == height and squared[1] == radial_squared
        ):
            return None
        if first == last:
            if first == height and min(squared) <= radial_squared <= max(squared):
                return None
            continue
        if (first > height) == (last > height):
            continue
        fraction = (height - first) / (last - first)
        hit = tuple(
            start[index] + fraction * (stop[index] - start[index]) for index in range(3)
        )
        hit_squared = _exact_dot(hit, hit)
        if hit_squared == radial_squared:
            return None
        crossings += int(hit_squared > radial_squared)
    approximate = float(height)
    for arc in profile.arcs:
        above: list[bool] = []
        for end in arc.ends:
            if end.exact is None:
                if abs(end.height - approximate) <= arc.tolerance:
                    return None
                above.append(end.height > approximate)
                continue
            if end.exact == height and (
                _sign_of_root_sum(
                    (
                        (Fraction(1), arc.center_radial_squared),
                        (Fraction(-1), radial_squared),
                    )
                )
                == 0
            ):
                return None
            above.append(end.exact > height)
        if above[0] == above[1]:
            continue
        offset = height - arc.center_height
        discriminant = arc.radius_squared - offset * offset
        if discriminant < 0:
            return None
        sign = _sign_of_root_sum(
            (
                (Fraction(1), arc.center_radial_squared),
                (Fraction(arc.side), discriminant),
                (Fraction(-1), radial_squared),
            )
        )
        if sign == 0:
            return None
        crossings += int(sign > 0)
    return bool(crossings % 2)
