#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified 3D B-Rep open-sheet thickening for planar, analytic, and B-spline sheets."""

from __future__ import annotations

from fractions import Fraction
from math import cos, isfinite, pi, sin, tan
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...typing import checked, parse
from .._cad_revision import AssociationGraph
from .._rational import binary64_norm
from ._bspline_embedding import certify_bspline_patches_embedding
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._conic_gaps import endpoint_gap_bounds
from ._constructors import (
    _axial_plane,
    brep_extrusion,
    brep_revolution,
    brep_sphere,
    brep_torus,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileArc,
    ProfileCurveUse,
    ProfileLine,
    ProfileLoop,
    ProfilePlane,
    ProfileSegment,
)
from ._model import BRepModel
from ._offset_bspline_certify import (
    _assemble_thickened_bspline_solid,
    _build_certified_bspline_offset,
    _certify_bspline_offset_regularity,
    _exact_scalar_fraction,
    _exact_surface_boundary_hom,
    _hom_boundaries_coincide,
    _ONE,
    _ZERO,
)
from ._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._shell import (
    _build_association_graph,
    _merge_two_shell_solid,
    _quadric_witness_for_face,
    _signed_offset_bounds,
    _TWO_PI,
    _validate_finite_real,
    ShellDirection,
    ShellThickenStatus,
)


_EXACT_THICKEN_POLICY_ID = canonical_fingerprint({"kind": "exact-native-thicken"})


@final
class BRepThickenResult(StrictModule):
    """Result contract for native 3D B-Rep open-sheet thickening."""

    status: ShellThickenStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    thickness: float = eqx.field(static=True)
    direction: ShellDirection = eqx.field(static=True)
    model: BRepModel | None
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    association_graph: AssociationGraph | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: ShellThickenStatus,
        reason: str,
        source_model_id: str,
        thickness: float,
        direction: ShellDirection = "outward",
        model: BRepModel | None = None,
        evidence: CertifiedApproximationEvidence | None = None,
        association_graph: AssociationGraph | None = None,
    ) -> None:
        parsed_status = parse(status, ShellThickenStatus, "thicken.status")
        parsed_direction = parse(direction, ShellDirection, "thicken.direction")
        if not isinstance(reason, str):
            raise TypeError("thicken.reason must be a string.")
        if not isinstance(source_model_id, str) or not source_model_id:
            raise ValueError("thicken.source_model_id must be a non-empty string.")
        thickness_ = _validate_finite_real(thickness, "thicken.thickness")
        if model is not None and not isinstance(model, BRepModel):
            raise TypeError("thicken.model must be a BRepModel or None.")
        if (parsed_status == "certified") != (model is not None):
            raise ValueError(
                "BRepThickenResult.model must be present if and only if status is 'certified'."
            )
        if parsed_status == "certified" and not (thickness_ > 0.0):
            raise ValueError("Certified BRepThickenResult requires positive thickness.")
        if evidence is not None and not isinstance(
            evidence, CertifiedApproximationEvidence
        ):
            raise TypeError(
                "thicken.evidence must be a CertifiedApproximationEvidence or None."
            )
        if association_graph is not None and not isinstance(
            association_graph, AssociationGraph
        ):
            raise TypeError(
                "thicken.association_graph must be an AssociationGraph or None."
            )
        self.status = parsed_status
        self.reason = reason
        self.source_model_id = source_model_id
        self.thickness = thickness_
        self.direction = parsed_direction
        self.model = model
        self.evidence = evidence
        self.association_graph = association_graph
        self.result_id = canonical_fingerprint(
            {
                "kind": "brep-thicken-result",
                "status": parsed_status,
                "reason": reason,
                "source_model_id": source_model_id,
                "thickness": thickness_,
                "direction": parsed_direction,
                "model_id": None if model is None else model.model_id,
                "evidence_id": None if evidence is None else evidence.evidence_id,
                "association_graph_id": (
                    None if association_graph is None else association_graph.graph_id
                ),
            }
        )


def _thicken_refusal(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    status: ShellThickenStatus,
    reason: str,
    /,
    *,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepThickenResult:
    return BRepThickenResult(
        status=status,
        reason=reason,
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=None,
        evidence=evidence,
        association_graph=None,
    )


# ---------------------------------------------------------------------------
# Open-sheet thickening: planar & analytic curved sheets


def _trim_bspline_curve_1d(curve: BSplineCurve, t0: float, t1: float, /) -> BSplineCurve:
    """Trim a 2D BSplineCurve to exact sub-range [t0, t1] via Boehm knot insertion."""
    knots_orig = tuple(_exact_scalar_fraction(k) for k in curve.exact_knots)
    dom_lo, dom_hi = knots_orig[curve.degree], knots_orig[-curve.degree - 1]
    u0 = Fraction.from_float(t0)
    u1 = Fraction.from_float(t1)
    tol_f = Fraction(1, 10**12) * max(_ONE, dom_hi - dom_lo)
    if abs(u0 - dom_lo) <= tol_f and abs(u1 - dom_hi) <= tol_f:
        return curve
    if u0 < dom_lo:
        u0 = dom_lo
    if u1 > dom_hi:
        u1 = dom_hi
    if not (u1 > u0):
        raise ValueError("Trimmed BSplineCurve parameter range must be increasing.")
    p = curve.degree
    dim = curve.ambient_dimension
    hom: list[tuple[Fraction, ...]] = [
        tuple(
            _exact_scalar_fraction(pt[ax]) * _exact_scalar_fraction(w)
            for ax in range(dim)
        )
        + (_exact_scalar_fraction(w),)
        for pt, w in zip(curve.exact_control_points, curve.exact_weights, strict=True)
    ]
    knots = list(knots_orig)

    def insert_knot_once(u_ins: Fraction) -> None:
        nonlocal hom, knots
        n = len(hom)
        span = p
        for idx in range(p, n):
            if knots[idx] <= u_ins < knots[idx + 1]:
                span = idx
                break
        else:
            span = n - 1
        new_hom: list[tuple[Fraction, ...]] = []
        for i in range(n + 1):
            if i <= span - p:
                new_hom.append(hom[i])
            elif i >= span + 1:
                new_hom.append(hom[i - 1])
            else:
                denom = knots[i + p] - knots[i]
                alpha = _ZERO if denom == _ZERO else (u_ins - knots[i]) / denom
                one_m = _ONE - alpha
                new_hom.append(
                    tuple(
                        alpha * hom[i][ax] + one_m * hom[i - 1][ax]
                        for ax in range(dim + 1)
                    )
                )
        knots = knots[: span + 1] + [u_ins] + knots[span + 1 :]
        hom = new_hom

    for target in (u0, u1):
        if target in (dom_lo, dom_hi):
            continue
        mult = sum(1 for k in knots if k == target)
        for _ in range(max(0, p - mult)):
            insert_knot_once(target)

    first_u0 = knots.index(u0) if u0 > dom_lo else 0
    first_u1 = knots.index(u1) if u1 < dom_hi else len(hom)
    ctrl_start = max(0, first_u0 - 1) if u0 > dom_lo else 0
    ctrl_end = first_u1 if u1 < dom_hi else len(hom)
    sub_hom = hom[ctrl_start:ctrl_end]
    interior = [k for k in knots if u0 < k < u1]
    sub_knots = tuple([u0] * (p + 1) + interior + [u1] * (p + 1))
    sub_pts = tuple(tuple(row[ax] / row[-1] for ax in range(dim)) for row in sub_hom)
    sub_wts = tuple(row[-1] for row in sub_hom)
    return BSplineCurve(
        np.asarray([[float(c) for c in pt] for pt in sub_pts], dtype=np.float64),
        np.asarray([float(w) for w in sub_wts], dtype=np.float64),
        np.asarray([float(k) for k in sub_knots], dtype=np.float64),
        p,
        exact_control_points=sub_pts,
        exact_weights=sub_wts,
        exact_knots=sub_knots,
    )


def _is_untrimmed_rectangular_face(
    sheet: BRepModel, face_idx: int, expected_box: np.ndarray, /
) -> bool:
    """Verify face has a single outer loop matching the exact rectangular parameter box (no holes)."""
    loops = sheet.geometry.face_loops[face_idx]
    if len(loops) != 1 or not loops[0]:
        return False
    u0, v0 = float(expected_box[0, 0]), float(expected_box[0, 1])
    u1, v1 = float(expected_box[1, 0]), float(expected_box[1, 1])
    du, dv = u1 - u0, v1 - v0
    if du <= 0.0 or dv <= 0.0:
        return False
    tol_u = 1.0e-7 * max(1.0, du)
    tol_v = 1.0e-7 * max(1.0, dv)
    ranges = np.asarray(sheet.geometry.edge_ranges, dtype=np.float64)
    sampled_ring: list[np.ndarray] = []
    for ce in loops[0]:
        e_idx = sheet.geometry.coedge_edges[ce]
        sense = sheet.geometry.coedge_senses[ce]
        pcurve = sheet.geometry.pcurves[ce]
        t_lo, t_hi = float(ranges[e_idx, 0]), float(ranges[e_idx, 1])
        ts = (
            np.linspace(t_lo, t_hi, 5, dtype=np.float64)
            if sense == 1
            else np.linspace(t_hi, t_lo, 5, dtype=np.float64)
        )
        pts = np.asarray(
            pcurve.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
        )
        on_u0 = bool(np.all(np.abs(pts[:, 0] - u0) <= tol_u))
        on_u1 = bool(np.all(np.abs(pts[:, 0] - u1) <= tol_u))
        on_v0 = bool(np.all(np.abs(pts[:, 1] - v0) <= tol_v))
        on_v1 = bool(np.all(np.abs(pts[:, 1] - v1) <= tol_v))
        if not (on_u0 or on_u1 or on_v0 or on_v1):
            return False
        if bool(
            np.any(pts[:, 0] < u0 - tol_u)
            or np.any(pts[:, 0] > u1 + tol_u)
            or np.any(pts[:, 1] < v0 - tol_v)
            or np.any(pts[:, 1] > v1 + tol_v)
        ):
            return False
        sampled_ring.extend(pts[:-1])
    if len(sampled_ring) < 3:
        return False
    poly = np.asarray(sampled_ring, dtype=np.float64)
    area = 0.5 * abs(
        float(
            np.sum(
                poly[:, 0] * np.roll(poly[:, 1], -1)
                - np.roll(poly[:, 0], -1) * poly[:, 1]
            )
        )
    )
    box_area = du * dv
    return abs(area - box_area) <= 1.0e-5 * max(1.0, box_area)


def _planar_sheet_to_profile(
    sheet: BRepModel, face_index: int, /
) -> tuple[PlanarProfile, np.ndarray] | None:
    """Reconstruct an exact PlanarProfile and oriented unit normal from a PlanePatch face."""
    patch = sheet.patches[face_index]
    if not isinstance(patch, PlanePatch):
        return None
    geometry = sheet.geometry
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[face_index])
    origin = np.asarray(patch.origin, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    normal_raw = np.cross(e1, e2)
    n_len = float(binary64_norm(normal_raw))
    if not n_len > 0.0:
        return None
    unit_normal = (orient / n_len) * normal_raw

    # Build orthonormal ProfilePlane aligned with patch axes.
    e1_len = float(binary64_norm(e1))
    x_axis = e1 / e1_len
    y_axis = np.cross(normal_raw / n_len, x_axis)
    # Linear map from patch (u, v) to orthonormal (x, y).
    e2_x = float(np.dot(e2, x_axis))
    e2_y = float(np.dot(e2, y_axis))
    is_identity_chart = (
        abs(e1_len - 1.0) <= 1.0e-14
        and abs(e2_x) <= 1.0e-14
        and abs(e2_y - 1.0) <= 1.0e-14
    )

    def map_uv(pt2: np.ndarray) -> tuple[float, float]:
        if is_identity_chart:
            return float(pt2[0]), float(pt2[1])
        return float(e1_len * pt2[0] + e2_x * pt2[1]), float(e2_y * pt2[1])

    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    loops_out: list[ProfileLoop] = []
    for loop in geometry.face_loops[face_index]:
        verts: list[tuple[float, float]] = []
        segs: list[ProfileSegment] = []
        for ce in loop:
            edge = geometry.coedge_edges[ce]
            sense = geometry.coedge_senses[ce]
            pcurve = geometry.pcurves[ce]
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            t_start = t0 if sense == 1 else t1
            pt_start = np.asarray(
                pcurve.evaluate(jnp.asarray(t_start, dtype=jnp.float64)),
                dtype=np.float64,
            )
            verts.append(map_uv(pt_start))
            if isinstance(pcurve, (LineCurve, ExactLineCurve)):
                segs.append(ProfileLine())
            elif isinstance(pcurve, (CircleCurve, EllipseCurve)) and is_identity_chart:
                if sense == 1:
                    segs.append(ProfileCurveUse(pcurve, t0, t1))
                else:
                    if isinstance(pcurve, CircleCurve):
                        mirrored = CircleCurve(
                            pcurve.center,
                            pcurve.first_axis,
                            -pcurve.second_axis,
                            pcurve.radius,
                        )
                    else:
                        mirrored = EllipseCurve(
                            pcurve.center,
                            pcurve.first_axis,
                            -pcurve.second_axis,
                            pcurve.first_radius,
                            pcurve.second_radius,
                        )
                    segs.append(ProfileCurveUse(mirrored, -t1, -t0))
            elif isinstance(pcurve, BSplineCurve) and is_identity_chart:
                trimmed = _trim_bspline_curve_1d(pcurve, t0, t1)
                if sense == 1:
                    segs.append(trimmed)
                else:
                    ctrl = np.asarray(trimmed.control_points, dtype=np.float64)[::-1]
                    wts = np.asarray(trimmed.weights, dtype=np.float64)[::-1]
                    ks = np.asarray(trimmed.knots, dtype=np.float64)
                    ks_rev = ks[0] + ks[-1] - ks[::-1]
                    e_pts = tuple(reversed(trimmed.exact_control_points))
                    e_wts = tuple(reversed(trimmed.exact_weights))
                    ek = tuple(_exact_scalar_fraction(k) for k in trimmed.exact_knots)
                    ek_rev = tuple(ek[0] + ek[-1] - k for k in reversed(ek))
                    segs.append(
                        BSplineCurve(
                            ctrl,
                            wts,
                            ks_rev,
                            trimmed.degree,
                            exact_control_points=e_pts,
                            exact_weights=e_wts,
                            exact_knots=ek_rev,
                        )
                    )
            else:
                return None
        loops_out.append(ProfileLoop(tuple(verts), tuple(segs)))

    if not loops_out:
        return None
    plane = ProfilePlane(
        (float(origin[0]), float(origin[1]), float(origin[2])),
        (float(x_axis[0]), float(x_axis[1]), float(x_axis[2])),
        (float(y_axis[0]), float(y_axis[1]), float(y_axis[2])),
    )
    profile = PlanarProfile(plane, loops_out[0], holes=tuple(loops_out[1:]))
    return profile, unit_normal


def _thicken_planar_sheet(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    extracted = _planar_sheet_to_profile(sheet, 0)
    if extracted is None:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Planar sheet loop uses an unsupported non-orthonormal curved p-curve.",
        )
    profile, unit_normal = extracted
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    shifted_origin = (
        np.asarray(profile.plane.origin, dtype=np.float64) + d_lo * unit_normal
    )
    shifted_plane = ProfilePlane(
        (float(shifted_origin[0]), float(shifted_origin[1]), float(shifted_origin[2])),
        profile.plane.x_axis,
        profile.plane.y_axis,
    )
    shifted_profile = PlanarProfile(
        shifted_plane,
        profile.outer,
        holes=profile.holes,
        endpoint_gap_bounds=profile.endpoint_gap_bounds,
    )
    extrude_vec = (d_hi - d_lo) * unit_normal
    solid = brep_extrusion(
        shifted_profile,
        extrude_vec,
        coordinate_contract=sheet.coordinate_contract,
        tessellation=tessellation,
        source_id=source_id,
    )
    # In brep_extrusion, cap faces are parallel to unit_normal (base + top); side walls are created.
    cap_faces: list[int] = []
    wall_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, PlanePatch):
            n_f = np.cross(
                np.asarray(p_f.first_axis, dtype=np.float64),
                np.asarray(p_f.second_axis, dtype=np.float64),
            )
            nl = float(binary64_norm(n_f))
            if (
                nl > 0.0
                and float(binary64_norm(np.cross(n_f / nl, unit_normal))) <= 1.0e-9
            ):
                cap_faces.append(f_idx)
                continue
        wall_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cap_faces if cap_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(wall_faces) if cap_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact planar extrusion thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_cylinder_sheet(
    sheet: BRepModel,
    patch: CylinderPatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    uv_override: tuple[float, float, float, float] | None = None,
    normal_sign_override: int | None = None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn or partial-arc cylindrical open sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Cylindrical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    if uv_override is not None:
        u0, u1, v0, v1 = uv_override
    else:
        u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
        u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_len = float(binary64_norm(axis))
    axis_unit = axis / axis_len
    frame_det = float(np.dot(np.cross(e1, e2), axis_unit))
    normal_sign = (
        normal_sign_override
        if normal_sign_override is not None
        else orient * (1 if frame_det >= 0.0 else -1)
    )

    radius = float(patch.radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a = radius + normal_sign * d_lo
    r_b = radius + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Cylindrical sheet thickening collapses inner radius (R={radius:g}, thickness={thickness:g}).",
        )

    origin = np.asarray(patch.origin, dtype=np.float64)
    base_pt = origin + v0 * axis
    height = (v1 - v0) * axis_len
    if height <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            "Cylindrical sheet has non-positive axial height.",
        )
    span_u = u1 - u0
    if abs(span_u - _TWO_PI) <= 1.0e-12:
        plane = _axial_plane(base_pt, axis_unit)
        prof = PlanarProfile(
            plane,
            ProfileLoop.polygon(
                np.asarray(
                    (
                        (r_inner, 0.0),
                        (r_outer, 0.0),
                        (r_outer, height),
                        (r_inner, height),
                    ),
                    dtype=np.float64,
                )
            ),
        )
        solid = brep_revolution(
            prof,
            (0.0, 0.0),
            (0.0, 1.0),
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
    else:
        if not (0.0 < span_u < _TWO_PI):
            return _thicken_refusal(
                sheet,
                thickness,
                direction,
                "unresolved",
                f"Cylindrical sheet angular span ({span_u:g}) must lie in (0, 2pi].",
            )
        e1_unit = e1 / float(binary64_norm(e1))
        e2_unit = e2 / float(binary64_norm(e2))

        def trig_exact(angle: float) -> tuple[float, float]:
            c_val, s_val = cos(angle), sin(angle)
            if abs(c_val) <= 1.0e-15:
                c_val = 0.0
            elif abs(abs(c_val) - 1.0) <= 1.0e-15:
                c_val = 1.0 if c_val > 0.0 else -1.0
            if abs(s_val) <= 1.0e-15:
                s_val = 0.0
            elif abs(abs(s_val) - 1.0) <= 1.0e-15:
                s_val = 1.0 if s_val > 0.0 else -1.0
            return c_val, s_val

        c0, s0 = trig_exact(u0)
        c1, s1 = trig_exact(u1)
        p_in0 = (r_inner * c0, r_inner * s0)
        p_out0 = (r_outer * c0, r_outer * s0)
        p_out1 = (r_outer * c1, r_outer * s1)
        p_in1 = (r_inner * c1, r_inner * s1)
        cardinal = (
            (c0 in (-1.0, 0.0, 1.0))
            and (c1 in (-1.0, 0.0, 1.0))
            and (s0 in (-1.0, 0.0, 1.0))
            and (s1 in (-1.0, 0.0, 1.0))
        )
        if cardinal:
            loop = ProfileLoop(
                (p_in0, p_out0, p_out1, p_in1),
                (
                    ProfileLine(),
                    ProfileArc((0.0, 0.0), counterclockwise=True),
                    ProfileLine(),
                    ProfileArc((0.0, 0.0), counterclockwise=False),
                ),
            )
            gap_arg = None
        else:
            outer_circle = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_outer)
            inner_circle_cw = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, -1.0), r_inner)
            loop = ProfileLoop(
                (p_in0, p_out0, p_out1, p_in1),
                (
                    ProfileLine(),
                    ProfileCurveUse(outer_circle, u0, u1),
                    ProfileLine(),
                    ProfileCurveUse(inner_circle_cw, -u1, -u0),
                ),
            )
            gap_rows = (
                (0.0, 0.0),
                endpoint_gap_bounds(
                    outer_circle, (u0, u1), np.asarray((p_out0, p_out1), dtype=np.float64)
                ),
                (0.0, 0.0),
                endpoint_gap_bounds(
                    inner_circle_cw,
                    (-u1, -u0),
                    np.asarray((p_in1, p_in0), dtype=np.float64),
                ),
            )
            gap_arg = (
                (gap_rows,) if any(a > 0.0 or b > 0.0 for a, b in gap_rows) else None
            )

        plane_normal = np.cross(e1_unit, e2_unit)
        prof_plane = ProfilePlane(
            (float(base_pt[0]), float(base_pt[1]), float(base_pt[2])),
            (float(e1_unit[0]), float(e1_unit[1]), float(e1_unit[2])),
            (float(e2_unit[0]), float(e2_unit[1]), float(e2_unit[2])),
        )
        prof = PlanarProfile(prof_plane, loop, endpoint_gap_bounds=gap_arg)
        extrude_vec = height * axis_unit
        if float(np.dot(extrude_vec, plane_normal)) == 0.0:
            return _thicken_refusal(
                sheet,
                thickness,
                direction,
                "unresolved",
                "Cylindrical sheet axis is degenerate with its radial plane.",
            )
        solid = brep_extrusion(
            prof,
            extrude_vec,
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )

    cyl_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, CylinderPatch):
            cyl_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "cylinder":
                cyl_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cyl_faces if cyl_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if cyl_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact cylindrical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_cone_sheet(
    sheet: BRepModel,
    patch: ConePatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn conical open sheet via exact meridian revolution."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Conical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial-arc conical sheet thickening is not supported without a full-turn chart.",
        )
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_len = float(binary64_norm(axis))
    axis_unit = axis / axis_len
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )

    alpha = float(patch.semi_angle)
    r_ref = float(patch.reference_radius)
    r0 = r_ref + v0 * tan(alpha)
    r1 = r_ref + v1 * tan(alpha)
    z0 = v0 * axis_len
    z1 = v1 * axis_len
    nr, nz = normal_sign * cos(alpha), -normal_sign * sin(alpha)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    p_a0 = (r0 + d_lo * nr, z0 + d_lo * nz)
    p_a1 = (r1 + d_lo * nr, z1 + d_lo * nz)
    p_b1 = (r1 + d_hi * nr, z1 + d_hi * nz)
    p_b0 = (r0 + d_hi * nr, z0 + d_hi * nz)
    if min(p_a0[0], p_a1[0], p_b0[0], p_b1[0]) <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            "Conical sheet thickening collapses radius across the symmetry axis.",
        )
    quad = (p_a0, p_b0, p_b1, p_a1)
    area2 = sum(
        quad[i][0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * quad[i][1]
        for i in range(4)
    )
    if area2 < 0.0:
        quad = (p_a0, p_a1, p_b1, p_b0)
    plane = _axial_plane(np.asarray(patch.origin, dtype=np.float64), axis_unit)
    prof = PlanarProfile(plane, ProfileLoop.polygon(np.asarray(quad, dtype=np.float64)))
    solid = brep_revolution(
        prof,
        (0.0, 0.0),
        (0.0, 1.0),
        coordinate_contract=sheet.coordinate_contract,
        tessellation=tessellation,
        source_id=source_id,
    )
    cone_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, ConePatch):
            cone_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "cone":
                cone_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cone_faces if cone_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if cone_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact conical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_sphere_sheet(
    sheet: BRepModel,
    patch: SpherePatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn spherical zone or complete spherical sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Spherical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(binary64_norm(axis))
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )
    radius = float(patch.radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a, r_b = radius + normal_sign * d_lo, radius + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Spherical sheet thickening collapses inner radius (R={radius:g}, thickness={thickness:g}).",
        )
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial-longitude spherical sheet thickening requires a full-turn longitude chart.",
        )
    center = np.asarray(patch.center, dtype=np.float64)
    if abs(v0 + 0.5 * pi) <= 1.0e-12 and abs(v1 - 0.5 * pi) <= 1.0e-12:
        outer_s = brep_sphere(
            r_outer,
            center=center,
            axis=axis_unit,
            coordinate_contract=sheet.coordinate_contract,
            source_id=f"{source_id}-outer",
        )
        inner_s = brep_sphere(
            r_inner,
            center=center,
            axis=axis_unit,
            coordinate_contract=sheet.coordinate_contract,
            source_id=f"{source_id}-inner",
        )
        solid = _merge_two_shell_solid(
            outer_s, inner_s, source_id=source_id, tessellation=tessellation
        )
    else:
        p_in0 = (r_inner * cos(v0), r_inner * sin(v0))
        p_out0 = (r_outer * cos(v0), r_outer * sin(v0))
        p_out1 = (r_outer * cos(v1), r_outer * sin(v1))
        p_in1 = (r_inner * cos(v1), r_inner * sin(v1))
        outer_c = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_outer)
        inner_c = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, -1.0), r_inner)
        loop = ProfileLoop(
            (p_in0, p_out0, p_out1, p_in1),
            (
                ProfileLine(),
                ProfileCurveUse(outer_c, v0, v1),
                ProfileLine(),
                ProfileCurveUse(inner_c, -v1, -v0),
            ),
        )
        gap_rows = (
            (0.0, 0.0),
            endpoint_gap_bounds(
                outer_c, (v0, v1), np.asarray((p_out0, p_out1), dtype=np.float64)
            ),
            (0.0, 0.0),
            endpoint_gap_bounds(
                inner_c, (-v1, -v0), np.asarray((p_in1, p_in0), dtype=np.float64)
            ),
        )
        has_gap = any(a > 0.0 or b > 0.0 for a, b in gap_rows)
        plane = _axial_plane(center, axis_unit)
        prof = PlanarProfile(
            plane, loop, endpoint_gap_bounds=(gap_rows,) if has_gap else None
        )
        solid = brep_revolution(
            prof,
            (0.0, 0.0),
            (0.0, 1.0),
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
    sph_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, SpherePatch):
            sph_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "sphere":
                sph_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: sph_faces if sph_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if sph_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact spherical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_torus_sheet(
    sheet: BRepModel,
    patch: TorusPatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn toroidal sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Toroidal sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(binary64_norm(axis))
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )
    major = float(patch.major_radius)
    minor = float(patch.minor_radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a, r_b = minor + normal_sign * d_lo, minor + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0 or r_outer >= major:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Toroidal sheet thickening violates 0 < r < R (r_in={r_inner:g}, r_out={r_outer:g}, R={major:g}).",
        )
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12 or abs((v1 - v0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial toroidal sheet thickening requires a full-turn torus chart.",
        )
    center = np.asarray(patch.center, dtype=np.float64)
    outer_t = brep_torus(
        major,
        r_outer,
        center=center,
        axis=axis_unit,
        coordinate_contract=sheet.coordinate_contract,
        source_id=f"{source_id}-outer",
    )
    inner_t = brep_torus(
        major,
        r_inner,
        center=center,
        axis=axis_unit,
        coordinate_contract=sheet.coordinate_contract,
        source_id=f"{source_id}-inner",
    )
    solid = _merge_two_shell_solid(
        outer_t, inner_t, source_id=source_id, tessellation=tessellation
    )
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: [0, 1]},
        include_solid_pair=False,
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact toroidal sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _bspline_thicken_unresolved(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    policy_id: str,
    pos_bound: float,
    ang_bound: float,
    reason: str,
    /,
) -> BRepThickenResult:
    ev = CertifiedApproximationEvidence(
        status="unresolved",
        operation="brep_thicken",
        source_revisions=(sheet.source_revision,),
        target_revision="",
        policy_id=policy_id,
        position_bound=pos_bound if isfinite(pos_bound) else 0.0,
        angular_bound=ang_bound if isfinite(ang_bound) else 0.0,
        minimum_jacobian_lower_bound=0.0,
        regularity_certified=False,
        non_self_intersection_certified=False,
        reason=reason,
    )
    return _thicken_refusal(
        sheet, thickness, direction, "unresolved", reason, evidence=ev
    )


def _thicken_bspline_sheet(
    sheet: BRepModel,
    patch: BSplineSurfacePatch,
    thickness: float,
    direction: ShellDirection,
    approximation_policy: CertifiedApproximationPolicy | None,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken a BSplineSurfacePatch sheet with certified curvature, embedding & bounds."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    domain = patch.parameter_domain
    if (
        abs(float(bounds[0, 0]) - domain[0][0]) > 1.0e-12
        or abs(float(bounds[0, 1]) - domain[0][1]) > 1.0e-12
        or abs(float(bounds[1, 0]) - domain[1][0]) > 1.0e-12
        or abs(float(bounds[1, 1]) - domain[1][1]) > 1.0e-12
        or not _is_untrimmed_rectangular_face(sheet, 0, bounds)
    ):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "BSplineSurfacePatch thickening requires a full-domain untrimmed B-spline sheet without holes.",
        )

    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    max_abs_d = max(abs(d_lo), abs(d_hi))

    if approximation_policy is None:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Thickening a curved BSplineSurfacePatch requires an explicit CertifiedApproximationPolicy.",
        )
    if approximation_policy.mode == "exact_only":
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_thicken",
            source_revisions=(sheet.source_revision,),
            target_revision="",
            policy_id=approximation_policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses curved B-spline offset approximation.",
        )
        return _thicken_refusal(
            sheet, thickness, direction, "unsupported", ev.reason, evidence=ev
        )

    reg_ok, j_lower, kappa_max, reg_reason = _certify_bspline_offset_regularity(
        patch, orient, max_abs_d
    )
    if not reg_ok:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            0.0,
            0.0,
            reg_reason,
        )

    deg_u = min(max(3, patch.u_degree), approximation_policy.max_degree)
    deg_v = min(max(3, patch.v_degree), approximation_policy.max_degree)
    s_lo, pos_lo, ang_lo, j_lo, err_lo = _build_certified_bspline_offset(
        patch, orient, d_lo, approximation_policy, deg_u, deg_v
    )
    if s_lo is None:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            pos_lo,
            ang_lo,
            err_lo,
        )
    s_hi, pos_hi, ang_hi, j_hi, err_hi = _build_certified_bspline_offset(
        patch, orient, d_hi, approximation_policy, deg_u, deg_v
    )
    if s_hi is None:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            pos_hi,
            ang_hi,
            err_hi,
        )

    base_south, _, _ = _exact_surface_boundary_hom(patch, 1, 0)
    base_north, _, _ = _exact_surface_boundary_hom(patch, 1, 1)
    base_west, _, _ = _exact_surface_boundary_hom(patch, 0, 0)
    base_east, _, _ = _exact_surface_boundary_hom(patch, 0, 1)
    u_closed = _hom_boundaries_coincide(base_west, base_east)
    v_closed = _hom_boundaries_coincide(base_south, base_north)

    # Global non-self-intersection proof across s_lo, s_hi, and (s_lo vs s_hi).
    nsi_lo_ok, nsi_lo_conf, nsi_lo_msg = certify_bspline_patches_embedding(
        (s_lo,), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_lo_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Lower offset surface self-intersects globally: {nsi_lo_msg}",
        )
    nsi_hi_ok, nsi_hi_conf, nsi_hi_msg = certify_bspline_patches_embedding(
        (s_hi,), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_hi_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Upper offset surface self-intersects globally: {nsi_hi_msg}",
        )
    nsi_pair_ok, nsi_pair_conf, nsi_pair_msg = certify_bspline_patches_embedding(
        (s_lo, s_hi), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_pair_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Opposite offset surfaces intersect globally: {nsi_pair_msg}",
        )
    nsi_ok = nsi_lo_ok and nsi_hi_ok and nsi_pair_ok

    solid, created_walls, asm_err = _assemble_thickened_bspline_solid(
        s_lo,
        s_hi,
        orient,
        coordinate_contract=sheet.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        u_closed=u_closed,
        v_closed=v_closed,
    )
    if solid is None:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            asm_err,
        )

    evidence = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_thicken",
        source_revisions=(sheet.source_revision,),
        target_revision=solid.source_revision,
        policy_id=approximation_policy.policy_id,
        position_bound=max(pos_lo, pos_hi),
        angular_bound=max(ang_lo, ang_hi),
        minimum_jacobian_lower_bound=min(j_lower, j_lo, j_hi),
        regularity_certified=True,
        non_self_intersection_certified=nsi_ok,
        differentiable_fixed_topology=True,
        reason=(
            f"certified B-spline sheet thickening (|d|*kappa_max <= {max_abs_d * kappa_max:.4g} < 1)"
        ),
    )
    if not evidence.within_policy(approximation_policy):
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation_policy.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            "Thickened B-spline approximation evidence does not satisfy all policy tolerances or proofs.",
        )
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: [0, 1]},
        include_solid_pair=False,
        created_target_faces=created_walls,
    )
    return BRepThickenResult(
        status="certified",
        reason=evidence.reason,
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=evidence,
        association_graph=graph,
    )


# ---------------------------------------------------------------------------
# Public API 2: brep_thicken


@checked
def brep_thicken(
    sheet: BRepModel,
    thickness: float,
    /,
    *,
    direction: ShellDirection = "outward",
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-thicken",
) -> BRepThickenResult:
    """Thicken an open planar, analytic, or B-spline sheet B-Rep into a closed solid."""
    direction_ = parse(direction, ShellDirection, "thicken.direction")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_thicken.source_id must be a non-empty string.")
    thickness_ = _validate_finite_real(thickness, "brep_thicken.thickness")
    if thickness_ <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unresolved",
            f"brep_thicken requires positive finite thickness; got {thickness_!r}.",
        )
    if sheet.topology.num_solids > 0:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unsupported",
            "brep_thicken requires an open sheet BRepModel; use brep_shell for closed solids.",
        )
    if len(sheet.patches) != 1:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unsupported",
            "brep_thicken currently supports single-face open sheet BRepModels.",
        )

    patch = sheet.patches[0]
    if isinstance(patch, PlanePatch):
        return _thicken_planar_sheet(
            sheet,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, CylinderPatch):
        return _thicken_cylinder_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, ConePatch):
        return _thicken_cone_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, SpherePatch):
        return _thicken_sphere_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, TorusPatch):
        return _thicken_torus_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, RevolutionSurface):
        witness = _quadric_witness_for_face(sheet, 0)
        if (
            witness is not None
            and witness.family == "cylinder"
            and witness.radius_exact is not None
            and witness.origin_exact is not None
            and witness.axial_origin_exact is not None
            and witness.axial_direction_exact is not None
        ):
            origin = np.asarray(
                tuple(float(v) for v in witness.origin_exact), dtype=np.float64
            )
            axis = np.asarray(
                tuple(float(v) for v in witness.axis_exact), dtype=np.float64
            )
            axis = axis / float(binary64_norm(axis))
            e1 = np.asarray(
                tuple(float(v) for v in witness.radial_axis_exact), dtype=np.float64
            )
            e2 = np.asarray(
                tuple(float(v) for v in witness.second_radial_axis_exact),
                dtype=np.float64,
            )
            e1 = e1 / float(binary64_norm(e1))
            e2 = e2 / float(binary64_norm(e2))
            bounds_rev = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
            u0_r, u1_r = float(bounds_rev[0, 0]), float(bounds_rev[1, 0])
            t0_r, t1_r = (float(v) for v in witness.profile_parameter_interval)
            a0_r = float(witness.axial_origin_exact)
            ad_r = float(witness.axial_direction_exact)
            if ad_r != 0.0:
                z_a, z_b = a0_r + t0_r * ad_r, a0_r + t1_r * ad_r
                z_lo_r, z_hi_r = (z_a, z_b) if z_a <= z_b else (z_b, z_a)
                orient_r = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
                frame_det_r = float(np.dot(np.cross(e1, e2), axis))
                gen_sign_r = 1 if ad_r > 0.0 else -1
                norm_sign_r = orient_r * (1 if frame_det_r >= 0.0 else -1) * gen_sign_r
                cyl = CylinderPatch(origin, e1, e2, axis, float(witness.radius_exact))
                return _thicken_cylinder_sheet(
                    sheet,
                    cyl,
                    thickness_,
                    direction_,
                    source_id=source_id,
                    tessellation=tessellation,
                    uv_override=(u0_r, u1_r, z_lo_r, z_hi_r),
                    normal_sign_override=norm_sign_r,
                )
    if isinstance(patch, BSplineSurfacePatch):
        return _thicken_bspline_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            approximation_policy,
            source_id=source_id,
            tessellation=tessellation,
        )

    return _thicken_refusal(
        sheet,
        thickness_,
        direction_,
        "unsupported",
        f"brep_thicken does not support sheet surface family {type(patch).__name__}.",
    )


__all__ = [
    "BRepThickenResult",
    "brep_thicken",
]
