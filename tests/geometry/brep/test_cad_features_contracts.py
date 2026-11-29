#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contract tests for MCAD draft, direct modeling, defeature, and sheet metal features."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep import brep_fillet
from phydrax.geometry.brep._assembly import BRepAffinePlacement
from phydrax.geometry.brep._certified_approximation import CertifiedApproximationPolicy
from phydrax.geometry.brep._constructors import (
    _Builder,
    assemble_brep_model,
    brep_box,
    brep_cylinder,
    brep_extrusion,
    brep_revolution,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._defeature import (
    _clip_polyhedron_by_halfspace,
    _polygons_overlap_interior_2d,
    _volume_margin_from_gap,
    brep_defeature,
    brep_defeature_faces,
)
from phydrax.geometry.brep._direct_modeling import (
    brep_move_faces,
    brep_offset_faces,
)
from phydrax.geometry.brep._draft import (
    _certify_draft_model,
    brep_draft,
    BRepDraftResult,
    BRepDraftSpec,
    DraftNeutralPlane,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import (
    _brep_model_source_revision,
    BRepEntityId,
    BRepGeometry,
    BRepImportReport,
    BRepModel,
    BRepSourceBindingProof,
)
from phydrax.geometry.brep._normal_range import brep_normal_ranges
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    CircleCurve,
    ConePatch,
    ConicParameterRoot,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from phydrax.geometry.brep._sheet_metal import (
    _cones_match_pair,
    _cylinders_match_pair,
    _merge_flat_polygons,
    _rational_cos_sin,
    brep_sheet_flange,
    brep_unfold,
    SheetMetalBendSpec,
)
from phydrax.interchange._cad import certify_brep_coedge_face_gap_bounds


_CONTRACT = SpatialCoordinateContract.si()
_PULL_Z = (0.0, 0.0, 1.0)


def _side_faces_z(model: BRepModel) -> tuple[BRepEntityId, ...]:
    ranges = brep_normal_ranges(model, _PULL_Z, draft_angle=0.0, angular_tolerance=1.0e-3)
    return tuple(
        model.face_ids[idx]
        for idx, rec in enumerate(ranges)
        if abs(float(np.asarray(rec.angle_enclosure)[0]) - 0.5 * math.pi) < 0.05
    )


def _face_by_tag(model: BRepModel, tag: str, /) -> tuple[int, BRepEntityId]:
    matches = [idx for idx, value in enumerate(model.physical_tags) if value == tag]
    assert len(matches) == 1
    return matches[0], model.face_ids[matches[0]]


def _edge_on_face_along_extreme(
    model: BRepModel, face_idx: int, direction: tuple[float, float, float], /
) -> BRepEntityId:
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    axis = np.asarray(direction, dtype=np.float64)
    edges = tuple({geometry.coedge_edges[c] for c in geometry.face_loops[face_idx][0]})

    def score(edge: int) -> float:
        v0, v1 = geometry.edge_vertices[edge]
        return float(np.dot(0.5 * (pts[v0] + pts[v1]), axis))

    return model.edge_ids[max(edges, key=score)]


def _certified_volume(model: BRepModel, /) -> float:
    mass = brep_mass_properties(model, relative_tolerance=1.0e-7)
    assert mass.status == ("certified",)
    return float(mass.volume[0])


def _u_bracket_model() -> BRepModel:
    """Asymmetric planar U-bracket where left arm is tall/narrow and right arm is wider."""
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(
            (
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 3.0),
                (3.0, 3.0),
                (3.0, 1.0),
                (1.0, 1.0),
                (1.0, 2.5),
                (0.0, 2.5),
            )
        ),
    )
    return brep_extrusion(profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)


def _plate_with_two_rect_holes() -> BRepModel:
    outer = ProfileLoop.polygon(((0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)))
    hole_a = ProfileLoop.polygon(((1.0, 2.0), (1.0, 4.0), (3.0, 4.0), (3.0, 2.0)))
    hole_b = ProfileLoop.polygon(((5.0, 1.0), (5.0, 5.0), (9.0, 5.0), (9.0, 1.0)))
    profile = PlanarProfile(ProfilePlane(), outer, holes=(hole_a, hole_b))
    return brep_extrusion(profile, (0.0, 0.0, 1.0), coordinate_contract=_CONTRACT)


def _plate_with_circle_and_square_hole() -> BRepModel:
    from phydrax.geometry.brep._constructors import ProfileCurveUse

    outer = ProfileLoop.polygon(((0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)))
    circle = CircleCurve((2.5, 3.0), (1.0, 0.0), (0.0, -1.0), 0.75)
    hole_circle = ProfileLoop(
        ((3.25, 3.0),), (ProfileCurveUse(circle, 0.0, 2.0 * math.pi),)
    )
    hole_square = ProfileLoop.polygon(((5.5, 2.0), (5.5, 4.0), (7.5, 4.0), (7.5, 2.0)))
    profile = PlanarProfile(ProfilePlane(), outer, holes=(hole_circle, hole_square))
    return brep_extrusion(profile, (0.0, 0.0, 1.0), coordinate_contract=_CONTRACT)


def _stepped_coaxial_cylinder() -> BRepModel:
    profile = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(
            (
                (0.0, 0.0),
                (2.0, 0.0),
                (2.0, 1.0),
                (1.0, 1.0),
                (1.0, 2.0),
                (0.0, 2.0),
            )
        ),
    )
    return brep_revolution(profile, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_CONTRACT)


def _build_planar_capped_conical_bend_solid(
    *,
    r_in_low: float = 0.8,
    z_height: float = 1.0,
    semi_angle: float = math.radians(15.0),
    bend_angle: float = math.radians(60.0),
    thickness: float = 0.1,
    flange_length: float = 0.6,
) -> tuple[BRepModel, BRepEntityId]:
    """Build a watertight planar-capped conical bend with two tangent planar flanges."""
    c_th, s_th = _rational_cos_sin(bend_angle)
    c_a, s_a = _rational_cos_sin(semi_angle)
    t_a = s_a / c_a
    realized_semi = math.atan2(float(s_a), float(c_a))
    t_ex = Fraction.from_float(thickness)
    h_ex = Fraction.from_float(z_height)
    r_in0 = Fraction.from_float(r_in_low)
    r_out0 = r_in0 + t_ex / c_a
    r_in1 = r_in0 + h_ex * t_a
    r_out1 = r_out0 + h_ex * t_a
    fl_ex = Fraction.from_float(flange_length)

    e1_ex = (Fraction(1), Fraction(0), Fraction(0))
    e2_ex = (Fraction(0), Fraction(1), Fraction(0))
    ax_ex = (Fraction(0), Fraction(0), Fraction(1))

    def _add(
        a: tuple[Fraction, Fraction, Fraction], b: tuple[Fraction, Fraction, Fraction]
    ) -> tuple[Fraction, Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def _sub(
        a: tuple[Fraction, Fraction, Fraction], b: tuple[Fraction, Fraction, Fraction]
    ) -> tuple[Fraction, Fraction, Fraction]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _sc(
        s: Fraction, v: tuple[Fraction, Fraction, Fraction]
    ) -> tuple[Fraction, Fraction, Fraction]:
        return (s * v[0], s * v[1], s * v[2])

    def _f3(v: tuple[Fraction, Fraction, Fraction]) -> tuple[float, float, float]:
        return (float(v[0]), float(v[1]), float(v[2]))

    t_in_dir = (Fraction(0), Fraction(-1), Fraction(0))
    t_out_dir = (-s_th, c_th, Fraction(0))

    cone_in = ConePatch(
        (0.0, 0.0, 0.0), _f3(e1_ex), _f3(e2_ex), _f3(ax_ex), float(r_in0), realized_semi
    )
    cone_out = ConePatch(
        (0.0, 0.0, 0.0), _f3(e1_ex), _f3(e2_ex), _f3(ax_ex), float(r_out0), realized_semi
    )

    # All lo vertices lie strictly on z = 0; all hi vertices lie strictly on z = h_ex!
    p_in_00 = (r_in0, Fraction(0), Fraction(0))
    p_in_01 = (r_in1, Fraction(0), h_ex)
    p_in_10 = (r_in0 * c_th, r_in0 * s_th, Fraction(0))
    p_in_11 = (r_in1 * c_th, r_in1 * s_th, h_ex)

    p_out_00 = (r_out0, Fraction(0), Fraction(0))
    p_out_01 = (r_out1, Fraction(0), h_ex)
    p_out_10 = (r_out0 * c_th, r_out0 * s_th, Fraction(0))
    p_out_11 = (r_out1 * c_th, r_out1 * s_th, h_ex)

    p_f0_in0 = _add(p_in_00, _sc(fl_ex, t_in_dir))
    p_f0_in1 = _add(p_in_01, _sc(fl_ex, t_in_dir))
    p_f0_out0 = _add(p_out_00, _sc(fl_ex, t_in_dir))
    p_f0_out1 = _add(p_out_01, _sc(fl_ex, t_in_dir))

    p_f1_in0 = _add(p_in_10, _sc(fl_ex, t_out_dir))
    p_f1_in1 = _add(p_in_11, _sc(fl_ex, t_out_dir))
    p_f1_out0 = _add(p_out_10, _sc(fl_ex, t_out_dir))
    p_f1_out1 = _add(p_out_11, _sc(fl_ex, t_out_dir))

    builder = _Builder()

    def _v(p: tuple[Fraction, Fraction, Fraction]) -> int:
        return builder.vertex(_f3(p), exact_point=p)

    v_in00, v_in01, v_in10, v_in11 = _v(p_in_00), _v(p_in_01), _v(p_in_10), _v(p_in_11)
    v_out00, v_out01, v_out10, v_out11 = (
        _v(p_out_00),
        _v(p_out_01),
        _v(p_out_10),
        _v(p_out_11),
    )
    v_f0i0, v_f0i1, v_f0o0, v_f0o1 = (
        _v(p_f0_in0),
        _v(p_f0_in1),
        _v(p_f0_out0),
        _v(p_f0_out1),
    )
    v_f1i0, v_f1i1, v_f1o0, v_f1o1 = (
        _v(p_f1_in0),
        _v(p_f1_in1),
        _v(p_f1_out0),
        _v(p_f1_out1),
    )

    def _le(
        a: int,
        b: int,
        pa: tuple[Fraction, Fraction, Fraction],
        pb: tuple[Fraction, Fraction, Fraction],
    ) -> int:
        return builder.edge(ExactLineCurve(pa, pb), 0.0, 1.0, a, b)

    c_in_lo = CircleCurve(
        (0.0, 0.0, 0.0),
        _f3(e1_ex),
        _f3(e2_ex),
        float(r_in0),
        center_exact=(Fraction(0), Fraction(0), Fraction(0)),
        first_axis_exact=e1_ex,
        second_axis_exact=e2_ex,
        radius_exact=r_in0,
    )
    c_in_hi = CircleCurve(
        (0.0, 0.0, float(h_ex)),
        _f3(e1_ex),
        _f3(e2_ex),
        float(r_in1),
        center_exact=(Fraction(0), Fraction(0), h_ex),
        first_axis_exact=e1_ex,
        second_axis_exact=e2_ex,
        radius_exact=r_in1,
    )
    c_out_lo = CircleCurve(
        (0.0, 0.0, 0.0),
        _f3(e1_ex),
        _f3(e2_ex),
        float(r_out0),
        center_exact=(Fraction(0), Fraction(0), Fraction(0)),
        first_axis_exact=e1_ex,
        second_axis_exact=e2_ex,
        radius_exact=r_out0,
    )
    c_out_hi = CircleCurve(
        (0.0, 0.0, float(h_ex)),
        _f3(e1_ex),
        _f3(e2_ex),
        float(r_out1),
        center_exact=(Fraction(0), Fraction(0), h_ex),
        first_axis_exact=e1_ex,
        second_axis_exact=e2_ex,
        radius_exact=r_out1,
    )
    r0_in = ConicParameterRoot(c_in_lo, Fraction(1), Fraction(0), turns=0)
    r1_in = ConicParameterRoot(c_in_lo, c_th, s_th, turns=0)
    r0_out = ConicParameterRoot(c_out_lo, Fraction(1), Fraction(0), turns=0)
    r1_out = ConicParameterRoot(c_out_lo, c_th, s_th, turns=0)
    ang_val = r1_in.parameter

    e_arc_in0 = builder.edge(c_in_lo, 0.0, ang_val, v_in00, v_in10)
    e_arc_in1 = builder.edge(c_in_hi, 0.0, ang_val, v_in01, v_in11)
    e_arc_out0 = builder.edge(c_out_lo, 0.0, ang_val, v_out00, v_out10)
    e_arc_out1 = builder.edge(c_out_hi, 0.0, ang_val, v_out01, v_out11)

    e_gen_in0 = _le(v_in00, v_in01, p_in_00, p_in_01)
    e_gen_in1 = _le(v_in10, v_in11, p_in_10, p_in_11)
    e_gen_out0 = _le(v_out00, v_out01, p_out_00, p_out_01)
    e_gen_out1 = _le(v_out10, v_out11, p_out_10, p_out_11)

    e_f0_i0 = _le(v_in00, v_f0i0, p_in_00, p_f0_in0)
    e_f0_i1 = _le(v_in01, v_f0i1, p_in_01, p_f0_in1)
    e_f0_it = _le(v_f0i0, v_f0i1, p_f0_in0, p_f0_in1)
    e_f0_o0 = _le(v_out00, v_f0o0, p_out_00, p_f0_out0)
    e_f0_o1 = _le(v_out01, v_f0o1, p_out_01, p_f0_out1)
    e_f0_ot = _le(v_f0o0, v_f0o1, p_f0_out0, p_f0_out1)
    e_f0_t0 = _le(v_f0i0, v_f0o0, p_f0_in0, p_f0_out0)
    e_f0_t1 = _le(v_f0i1, v_f0o1, p_f0_in1, p_f0_out1)

    e_f1_i0 = _le(v_in10, v_f1i0, p_in_10, p_f1_in0)
    e_f1_i1 = _le(v_in11, v_f1i1, p_in_11, p_f1_in1)
    e_f1_it = _le(v_f1i0, v_f1i1, p_f1_in0, p_f1_in1)
    e_f1_o0 = _le(v_out10, v_f1o0, p_out_10, p_f1_out0)
    e_f1_o1 = _le(v_out11, v_f1o1, p_out_11, p_f1_out1)
    e_f1_ot = _le(v_f1o0, v_f1o1, p_f1_out0, p_f1_out1)
    e_f1_t0 = _le(v_f1i0, v_f1o0, p_f1_in0, p_f1_out0)
    e_f1_t1 = _le(v_f1i1, v_f1o1, p_f1_in1, p_f1_out1)

    unit_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)

    def _add_quad(
        orig: tuple[Fraction, Fraction, Fraction],
        u_v: tuple[Fraction, Fraction, Fraction],
        v_v: tuple[Fraction, Fraction, Fraction],
        orient: int,
        tag: str,
        e_bot: tuple[int, int],
        e_rgt: tuple[int, int],
        e_top: tuple[int, int],
        e_lft: tuple[int, int],
    ) -> int:
        return builder.face(
            PlanePatch(_f3(orig), _f3(u_v), _f3(v_v)),
            unit_box,
            orient,
            tag,
            [
                [
                    builder.coedge(e_bot[0], e_bot[1], LineCurve((0.0, 0.0), (1.0, 0.0))),
                    builder.coedge(e_rgt[0], e_rgt[1], LineCurve((1.0, 0.0), (0.0, 1.0))),
                    builder.coedge(e_top[0], e_top[1], LineCurve((0.0, 1.0), (1.0, 0.0))),
                    builder.coedge(e_lft[0], e_lft[1], LineCurve((0.0, 0.0), (0.0, 1.0))),
                ]
            ],
        )

    builder.face(
        cone_in,
        np.asarray(((0.0, 0.0), (ang_val, float(h_ex))), dtype=np.float64),
        -1,
        "cone:inner",
        [
            [
                builder.coedge(e_arc_in0, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(
                    e_gen_in1,
                    1,
                    ConicRootLinePCurve(
                        r1_in, Fraction(0), h_ex, angle_realization=ang_val
                    ),
                ),
                builder.coedge(e_arc_in1, -1, LineCurve((0.0, float(h_ex)), (1.0, 0.0))),
                builder.coedge(
                    e_gen_in0,
                    -1,
                    ConicRootLinePCurve(r0_in, Fraction(0), h_ex, angle_realization=0.0),
                ),
            ]
        ],
    )
    builder.face(
        cone_out,
        np.asarray(((0.0, 0.0), (ang_val, float(h_ex))), dtype=np.float64),
        1,
        "cone:outer",
        [
            [
                builder.coedge(e_arc_out0, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(
                    e_gen_out1,
                    1,
                    ConicRootLinePCurve(
                        r1_out, Fraction(0), h_ex, angle_realization=ang_val
                    ),
                ),
                builder.coedge(e_arc_out1, -1, LineCurve((0.0, float(h_ex)), (1.0, 0.0))),
                builder.coedge(
                    e_gen_out0,
                    -1,
                    ConicRootLinePCurve(r0_out, Fraction(0), h_ex, angle_realization=0.0),
                ),
            ]
        ],
    )

    entry_inner_idx = _add_quad(
        p_in_00,
        _sub(p_f0_in0, p_in_00),
        _sub(p_in_01, p_in_00),
        1,
        "flange0:inner",
        (e_f0_i0, 1),
        (e_f0_it, 1),
        (e_f0_i1, -1),
        (e_gen_in0, -1),
    )
    _add_quad(
        p_out_00,
        _sub(p_f0_out0, p_out_00),
        _sub(p_out_01, p_out_00),
        -1,
        "flange0:outer",
        (e_f0_o0, 1),
        (e_f0_ot, 1),
        (e_f0_o1, -1),
        (e_gen_out0, -1),
    )
    _add_quad(
        p_f0_in0,
        _sub(p_f0_out0, p_f0_in0),
        _sub(p_f0_in1, p_f0_in0),
        1,
        "flange0:tip",
        (e_f0_t0, 1),
        (e_f0_ot, 1),
        (e_f0_t1, -1),
        (e_f0_it, -1),
    )
    _add_quad(
        p_in_10,
        _sub(p_f1_in0, p_in_10),
        _sub(p_in_11, p_in_10),
        -1,
        "flange1:inner",
        (e_f1_i0, 1),
        (e_f1_it, 1),
        (e_f1_i1, -1),
        (e_gen_in1, -1),
    )
    _add_quad(
        p_out_10,
        _sub(p_f1_out0, p_out_10),
        _sub(p_out_11, p_out_10),
        1,
        "flange1:outer",
        (e_f1_o0, 1),
        (e_f1_ot, 1),
        (e_f1_o1, -1),
        (e_gen_out1, -1),
    )
    _add_quad(
        p_f1_in0,
        _sub(p_f1_out0, p_f1_in0),
        _sub(p_f1_in1, p_f1_in0),
        -1,
        "flange1:tip",
        (e_f1_t0, 1),
        (e_f1_ot, 1),
        (e_f1_t1, -1),
        (e_f1_it, -1),
    )

    # Bottom planar cap (z=0, outward normal -z) and top planar cap (z=h_ex, outward normal +z).
    def _l2(
        pa: tuple[Fraction, Fraction, Fraction], pb: tuple[Fraction, Fraction, Fraction]
    ) -> LineCurve:
        o = (pa[0], pa[1])
        d = (pb[0] - pa[0], pb[1] - pa[1])
        return LineCurve(
            (float(o[0]), float(o[1])),
            (float(d[0]), float(d[1])),
            origin_exact=o,
            direction_exact=d,
        )

    def _c2(rad: Fraction) -> CircleCurve:
        return CircleCurve(
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            float(rad),
            center_exact=(Fraction(0), Fraction(0)),
            first_axis_exact=(Fraction(1), Fraction(0)),
            second_axis_exact=(Fraction(0), Fraction(1)),
            radius_exact=rad,
        )

    cap_lo_box = np.asarray(
        (
            (-float(r_out0 + fl_ex), -float(r_out0 + fl_ex)),
            (float(r_out0 + fl_ex), float(r_out0 + fl_ex)),
        ),
        dtype=np.float64,
    )
    cap_hi_box = np.asarray(
        (
            (-float(r_out1 + fl_ex), -float(r_out1 + fl_ex)),
            (float(r_out1 + fl_ex), float(r_out1 + fl_ex)),
        ),
        dtype=np.float64,
    )
    builder.face(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        cap_lo_box,
        -1,
        "cap:bottom",
        [
            [
                builder.coedge(e_f0_t0, 1, _l2(p_f0_in0, p_f0_out0)),
                builder.coedge(e_f0_o0, -1, _l2(p_out_00, p_f0_out0)),
                builder.coedge(e_arc_out0, 1, _c2(r_out0)),
                builder.coedge(e_f1_o0, 1, _l2(p_out_10, p_f1_out0)),
                builder.coedge(e_f1_t0, -1, _l2(p_f1_in0, p_f1_out0)),
                builder.coedge(e_f1_i0, -1, _l2(p_in_10, p_f1_in0)),
                builder.coedge(e_arc_in0, -1, _c2(r_in0)),
                builder.coedge(e_f0_i0, 1, _l2(p_in_00, p_f0_in0)),
            ]
        ],
    )
    builder.face(
        PlanePatch((0.0, 0.0, float(h_ex)), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        cap_hi_box,
        1,
        "cap:top",
        [
            [
                builder.coedge(e_f0_t1, 1, _l2(p_f0_in1, p_f0_out1)),
                builder.coedge(e_f0_o1, -1, _l2(p_out_01, p_f0_out1)),
                builder.coedge(e_arc_out1, 1, _c2(r_out1)),
                builder.coedge(e_f1_o1, 1, _l2(p_out_11, p_f1_out1)),
                builder.coedge(e_f1_t1, -1, _l2(p_f1_in1, p_f1_out1)),
                builder.coedge(e_f1_i1, -1, _l2(p_in_11, p_f1_in1)),
                builder.coedge(e_arc_in1, -1, _c2(r_in1)),
                builder.coedge(e_f0_i1, 1, _l2(p_in_01, p_f0_in1)),
            ]
        ],
    )
    geom, patches, bounds, orientations, tags, trims = builder.geometry(solid=True)
    verified_gaps = certify_brep_coedge_face_gap_bounds(
        geom,
        patches,
        bounds,
        max_tolerance=1.0e-5,
    )
    geom_cert = BRepGeometry(
        vertex_points=geom.vertex_points,
        vertex_exact_points=geom.vertex_exact_points,
        vertex_roots=geom.vertex_roots,
        edge_endpoint_roots=geom.edge_endpoint_roots,
        coedge_endpoint_roots=geom.coedge_endpoint_roots,
        edge_vertex_gap_bounds=geom.edge_vertex_gap_bounds,
        edge_face_gap_bounds=verified_gaps,
        curves=geom.curves,
        edge_curves=geom.edge_curves,
        edge_ranges=geom.edge_ranges,
        edge_vertices=geom.edge_vertices,
        pcurves=geom.pcurves,
        coedge_edges=geom.coedge_edges,
        coedge_senses=geom.coedge_senses,
        face_loops=geom.face_loops,
        shell_faces=geom.shell_faces,
        shell_orientations=geom.shell_orientations,
        solid_shells=geom.solid_shells,
        assembly_graph=geom.assembly_graph,
    )
    report = BRepImportReport(
        source_id="test-conical-bend",
        source_digest=hashlib.sha256(b"test-conical-bend").hexdigest(),
        source_format="native",
        coordinate_contract=_CONTRACT,
        import_policy_id=hashlib.sha256(b"native-exact").hexdigest(),
        num_solids=geom_cert.topology.num_solids,
        num_faces=geom_cert.topology.num_faces,
        num_edges=geom_cert.topology.num_edges,
        num_vertices=geom_cert.topology.num_vertices,
        converted_surface_count=0,
        curve_surface_tolerance=float(max(verified_gaps, default=0.0)),
        curve_surface_scale=1.0,
    )
    signs = np.asarray(orientations, dtype=np.float64)
    revision = _brep_model_source_revision(
        geom_cert,
        patches,
        bounds,
        signs,
        trims,
        tags,
        _CONTRACT,
        report,
    )
    model = BRepModel(
        geometry=geom_cert,
        patches=patches,
        parameter_bounds=bounds,
        orientation=signs,
        trim_domains=trims,
        physical_tags=tags,
        coordinate_contract=_CONTRACT,
        report=report,
        binding_proof=BRepSourceBindingProof(revision),
    )
    return model, model.face_ids[entry_inner_idx]


# ===========================================================================
# 1. _draft.py Contracts
# ===========================================================================


def test_draft_small_angle_never_clamps_to_zero_and_refuses_underdraft() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    side_faces = _side_faces_z(box)
    neutral = DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)

    # Small draft_angle <= 1e-7 must still certify genuinely drafted solid
    # AND refuse an undrafted / under-drafted solid!
    tiny_alpha = 5.0e-8
    spec_tiny = BRepDraftSpec(_PULL_Z, tiny_alpha, neutral)
    res_tiny = brep_draft(box, side_faces, spec_tiny)
    assert res_tiny.status == "certified", res_tiny.reason
    assert res_tiny.draft_certified is True
    assert res_tiny.minimum_draft_angle_lower_bound > 0.0
    assert res_tiny.minimum_draft_angle_lower_bound >= tiny_alpha * (1.0 - 1.0e-3)

    # Undrafted box (0 rad draft) MUST fail certification against tiny_alpha = 5e-8.
    side_idx = tuple(f.index for f in side_faces)
    id_images = {
        "solid": {0: 0},
        "face": {i: i for i in range(len(box.patches))},
        "edge": {i: i for i in range(len(box.geometry.edge_curves))},
        "vertex": {i: i for i in range(box.geometry.topology.num_vertices)},
    }
    undrafted_cert = _certify_draft_model(
        box, box, side_faces, side_idx, spec_tiny, id_images
    )
    assert undrafted_cert.status == "unresolved"
    assert undrafted_cert.draft_certified is False
    assert undrafted_cert.model is None

    # Under-drafted box (drafted by 2e-8 when 5e-8 is required) MUST fail certification.
    res_half = brep_draft(box, side_faces, BRepDraftSpec(_PULL_Z, 2.0e-8, neutral))
    assert res_half.status == "certified" and res_half.model is not None
    half_cert = _certify_draft_model(
        box, res_half.model, side_faces, side_idx, spec_tiny, id_images
    )
    assert half_cert.status == "unresolved"
    assert half_cert.draft_certified is False
    assert half_cert.model is None

    # Large angle under-drafted by 5e-8 (less than old 1e-7 margin) MUST also fail.
    alpha_large = math.radians(5.0)
    res_short = brep_draft(
        box, side_faces, BRepDraftSpec(_PULL_Z, alpha_large - 5.0e-8, neutral)
    )
    assert res_short.status == "certified" and res_short.model is not None
    short_cert = _certify_draft_model(
        box,
        res_short.model,
        side_faces,
        side_idx,
        BRepDraftSpec(_PULL_Z, alpha_large, neutral),
        id_images,
    )
    assert short_cert.status == "unresolved"
    assert short_cert.draft_certified is False
    assert short_cert.model is None


def test_draft_refuses_3d_edge_piercing_face_interior_on_u_bracket() -> None:
    u_bracket = _u_bracket_model()
    # Select the inner wall of the left arm at x=1 (outward normal +x).
    ranges_x = brep_normal_ranges(
        u_bracket, (1.0, 0.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    pts = np.asarray(u_bracket.geometry.vertex_points, dtype=np.float64)
    inner_left_wall = tuple(
        u_bracket.face_ids[idx]
        for idx, rec in enumerate(ranges_x)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
        and float(
            np.mean(
                [
                    pts[v, 0]
                    for lp in u_bracket.geometry.face_loops[idx]
                    for c in lp
                    for v in u_bracket.geometry.edge_vertices[
                        u_bracket.geometry.coedge_edges[c]
                    ]
                ]
            )
        )
        < 2.0
    )
    assert len(inner_left_wall) == 1
    # Hinge at z=2.0 with large draft leans the bottom of the x=1 arm strictly past
    # x=3.0 (piercing right arm x=3.0 interior) OR hinge at z=0 leans top past x=3.
    # Use a tall narrow U-bracket where top of left arm passes strictly beyond right arm.
    tall_u = brep_extrusion(
        PlanarProfile(
            ProfilePlane(),
            ProfileLoop.polygon(
                (
                    (0.0, 0.0),
                    (3.0, 0.0),
                    (3.0, 4.0),
                    (2.5, 4.0),
                    (2.5, 0.5),
                    (1.0, 0.5),
                    (1.0, 2.0),
                    (0.0, 2.0),
                )
            ),
        ),
        (0.0, 0.0, 4.0),
        coordinate_contract=_CONTRACT,
    )
    pts_t = np.asarray(tall_u.geometry.vertex_points, dtype=np.float64)
    ranges_t = brep_normal_ranges(
        tall_u, (1.0, 0.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    # Pick outer-left wall (x=0, normal -x? No, pick x=1 inner wall with pull=-z so bottom leans +x!)
    # With pull=(0,0,-1) and neutral plane z=4, bottom (z=0) leans in -(-x) = +x across gap x=1->2.5!
    # Wait: outward normal of x=1 wall is +x; drafting with pull=+z tilts top INWARD (-x) and bottom OUTWARD (+x).
    # At neutral z=4.0, z=0 shifts by +4*tan(45 deg) = +4.0 -> x=5.0, piercing right arm at x=2.5 and x=3.0!
    inner_x1 = tuple(
        tall_u.face_ids[idx]
        for idx, rec in enumerate(ranges_t)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
        and abs(
            float(
                np.mean(
                    [
                        pts_t[v, 0]
                        for lp in tall_u.geometry.face_loops[idx]
                        for c in lp
                        for v in tall_u.geometry.edge_vertices[
                            tall_u.geometry.coedge_edges[c]
                        ]
                    ]
                )
            )
            - 1.0
        )
        < 1.0e-3
    )
    assert len(inner_x1) == 1
    spec = BRepDraftSpec(
        _PULL_Z,
        math.radians(40.0),
        DraftNeutralPlane((0.0, 0.0, 4.0), _PULL_Z),
    )
    res = brep_draft(tall_u, inner_x1, spec)
    assert res.status == "unresolved"
    assert res.model is None
    assert res.draft_certified is False


def test_draft_curved_neutral_curve_validation_antiparallel_and_clearance() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    ranges = brep_normal_ranges(
        box, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    front_faces = tuple(
        box.face_ids[idx]
        for idx, rec in enumerate(ranges)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    policy = CertifiedApproximationPolicy(
        mode="certified_bounded",
        position_tolerance=1.0e-4,
        angular_tolerance=1.0e-3,
        max_degree=3,
        max_spans=16,
    )
    knots = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    weights = np.ones((3,), dtype=np.float64)

    # 1. Off-face neutral curve (y = 0.5 instead of y = 0.0) -> refused!
    off_face = BSplineCurve(
        np.asarray(((0.0, 0.5, 0.8), (2.0, 0.5, 1.2), (4.0, 0.5, 0.8)), dtype=np.float64),
        weights,
        knots,
        2,
    )
    res_off = brep_draft(
        box,
        front_faces,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.8), _PULL_Z),
            neutral_curve=off_face,
            approximation_policy=policy,
        ),
    )
    assert res_off.status in ("unsupported", "unresolved")
    assert res_off.model is None

    # 2. Out-of-z-span neutral curve (z peaks above z_top=2.0) -> refused!
    out_z = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.8), (2.0, 0.0, 4.0), (4.0, 0.0, 0.8)), dtype=np.float64),
        weights,
        knots,
        2,
    )
    res_z = brep_draft(
        box,
        front_faces,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.8), _PULL_Z),
            neutral_curve=out_z,
            approximation_policy=policy,
        ),
    )
    assert res_z.status in ("unsupported", "unresolved")
    assert res_z.model is None

    # 3. Over-drafted curved rail crossing the opposite y=0.4 wall -> refused (no false cert!).
    thin_box = brep_box((0.0, 0.0, 0.0), (4.0, 0.4, 2.0), coordinate_contract=_CONTRACT)
    ranges_thin = brep_normal_ranges(
        thin_box, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    thin_front = tuple(
        thin_box.face_ids[idx]
        for idx, rec in enumerate(ranges_thin)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    on_thin = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.2), (2.0, 0.0, 0.6), (4.0, 0.0, 0.2)), dtype=np.float64),
        weights,
        knots,
        2,
    )
    res_cross = brep_draft(
        thin_box,
        thin_front,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(25.0),
            DraftNeutralPlane((0.0, 0.0, 0.2), _PULL_Z),
            neutral_curve=on_thin,
            approximation_policy=policy,
        ),
    )
    assert res_cross.status == "unresolved"
    assert res_cross.model is None
    assert res_cross.draft_certified is False

    # 4. Oppositely leaning trapezoid side walls -> never produces NaN; cleanly resolves or refuses.
    trap_profile = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (3.0, 2.0), (1.0, 2.0))),
    )
    trap = brep_extrusion(trap_profile, (0.0, 3.0, 0.0), coordinate_contract=_CONTRACT)
    ranges_trap = brep_normal_ranges(
        trap, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    trap_front = tuple(
        trap.face_ids[idx]
        for idx, rec in enumerate(ranges_trap)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    trap_curve = BSplineCurve(
        np.asarray(((0.4, 0.0, 0.8), (2.0, 0.0, 1.0), (3.6, 0.0, 0.8)), dtype=np.float64),
        weights,
        knots,
        2,
    )
    res_trap = brep_draft(
        trap,
        trap_front,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.8), _PULL_Z),
            neutral_curve=trap_curve,
            approximation_policy=policy,
        ),
    )
    assert math.isfinite(res_trap.minimum_draft_angle_lower_bound)
    assert res_trap.status in ("certified", "unresolved", "unsupported")


def test_draft_preserves_negative_shell_orientations() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    # Flip orientation[0] and shell_orientations[0][0] simultaneously (same material normal!).
    geom = box.geometry
    flipped_shell_orients = (
        tuple(
            -ori if idx in (0, 2) else ori
            for idx, ori in enumerate(geom.shell_orientations[0])
        ),
    )
    flipped_face_orients = np.asarray(box.orientation, dtype=np.int32).copy()
    for pos in (0, 2):
        f_idx = geom.shell_faces[0][pos]
        flipped_face_orients[f_idx] *= -1
    flipped_geom = type(geom)(
        vertex_points=geom.vertex_points,
        vertex_exact_points=geom.vertex_exact_points,
        vertex_roots=geom.vertex_roots,
        curves=geom.curves,
        edge_curves=geom.edge_curves,
        edge_ranges=geom.edge_ranges,
        edge_vertices=geom.edge_vertices,
        edge_endpoint_roots=geom.edge_endpoint_roots,
        coedge_edges=geom.coedge_edges,
        coedge_senses=geom.coedge_senses,
        pcurves=geom.pcurves,
        coedge_endpoint_roots=geom.coedge_endpoint_roots,
        face_loops=geom.face_loops,
        shell_faces=geom.shell_faces,
        shell_orientations=flipped_shell_orients,
        solid_shells=geom.solid_shells,
        assembly_graph=geom.assembly_graph,
    )
    flipped_box = assemble_brep_model(
        flipped_geom,
        box.patches,
        np.asarray(box.parameter_bounds),
        flipped_face_orients,
        box.physical_tags,
        coordinate_contract=_CONTRACT,
        source_id="flipped-shell-box",
        trim_domains=box.trim_domains,
    )
    side_faces = _side_faces_z(flipped_box)
    spec = BRepDraftSpec(
        _PULL_Z, math.radians(5.0), DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    )
    res = brep_draft(flipped_box, side_faces, spec)
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert _certified_volume(res.model) > 0.0
    # Volume must match the exact normal box draft volume!
    ref = brep_draft(box, _side_faces_z(box), spec)
    assert ref.status == "certified" and ref.model is not None
    assert _certified_volume(res.model) == pytest.approx(
        _certified_volume(ref.model), rel=1.0e-10
    )


def test_cylindrical_draft_validates_circle_coaxiality_and_preserves_lineage() -> None:
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_CONTRACT)
    wall_faces = _side_faces_z(cyl)

    # Off-axis CircleCurve MUST be refused.
    off_axis = CircleCurve((10.0, 20.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    res_off = brep_draft(
        cyl,
        wall_faces,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.5), _PULL_Z),
            neutral_curve=off_axis,
        ),
    )
    assert res_off.status in ("unsupported", "unresolved")
    assert res_off.model is None

    # Wrong-radius coaxial CircleCurve MUST be refused.
    wrong_r = CircleCurve((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 5.0)
    res_r = brep_draft(
        cyl,
        wall_faces,
        BRepDraftSpec(
            _PULL_Z,
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.5), _PULL_Z),
            neutral_curve=wrong_r,
        ),
    )
    assert res_r.status in ("unsupported", "unresolved")
    assert res_r.model is None

    # Pull direction = -z MUST preserve semantic edge & vertex lineage (not swapped, not empty!).
    res_neg = brep_draft(
        cyl,
        wall_faces,
        BRepDraftSpec(
            (0.0, 0.0, -1.0),
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ),
    )
    assert res_neg.status == "certified", res_neg.reason
    assert res_neg.model is not None
    assert res_neg.association_graph is not None
    # Verify non-empty edge & vertex correspondences exist in the AssociationGraph.
    src_occ_by_id = {
        occ.occurrence_id: occ
        for occ in res_neg.association_graph.source_revision.occurrences
    }
    mapped_kinds = {
        src_occ_by_id[c.source_occurrence_id].kind
        for c in res_neg.association_graph.transaction.correspondences
        if c.source_occurrence_id in src_occ_by_id
    }
    assert "edge" in mapped_kinds
    assert "vertex" in mapped_kinds


def test_draft_result_invariants_and_occurrence_path_validation() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    spec = BRepDraftSpec(
        _PULL_Z, math.radians(5.0), DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    )
    with pytest.raises(ValueError, match="non-certified"):
        BRepDraftResult(
            status="unresolved",
            reason="bad",
            source_model_id=box.source_revision,
            drafted_faces=(box.face_ids[0],),
            model=box,
            normal_ranges=(),
            draft_certified=False,
            minimum_draft_angle_lower_bound=0.0,
        )
    with pytest.raises(ValueError, match="non-certified"):
        BRepDraftResult(
            status="unsupported",
            reason="bad",
            source_model_id=box.source_revision,
            drafted_faces=(box.face_ids[0],),
            model=None,
            normal_ranges=(),
            draft_certified=True,
            minimum_draft_angle_lower_bound=0.0,
        )
    # Forged occurrence_path must be refused.
    f0 = box.face_ids[0]
    forged = BRepEntityId(
        f0.source_id,
        f0.source_revision,
        f0.kind,
        f0.index,
        occurrence_path=("wrong-occurrence",),
    )
    with pytest.raises(ValueError, match="does not belong to the supplied BRepModel"):
        brep_draft(box, (forged,), spec)


# ===========================================================================
# 2. _direct_modeling.py Contracts
# ===========================================================================


def test_direct_edit_allow_topology_flip_never_certifies_corrupted_solid() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    # Offset top face z=2 by -3.0 (past bottom z=0) with allow_topology_flip=True.
    top_idx, top_id = _face_by_tag(box, "cap:top")
    assert top_idx >= 0
    res_inv = brep_offset_faces(box, (top_id,), -3.0, allow_topology_flip=True)
    assert res_inv.status == "topology_flip"
    assert res_inv.model is None

    # Move a through-hole past outer boundary with allow_topology_flip=True.
    plate = _plate_with_two_rect_holes()
    pts = np.asarray(plate.geometry.vertex_points, dtype=np.float64)
    hole_a_faces = tuple(
        plate.face_ids[i]
        for i in range(len(plate.patches))
        if i not in (0, 1)
        and 0.9
        < float(
            np.mean(
                [
                    pts[v, 0]
                    for lp in plate.geometry.face_loops[i]
                    for c in lp
                    for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
                ]
            )
        )
        < 3.1
        and 1.9
        < float(
            np.mean(
                [
                    pts[v, 1]
                    for lp in plate.geometry.face_loops[i]
                    for c in lp
                    for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
                ]
            )
        )
        < 4.1
    )
    assert len(hole_a_faces) == 4
    res_exit = brep_move_faces(
        plate, hole_a_faces, translation=(-3.0, 0.0, 0.0), allow_topology_flip=True
    )
    assert res_exit.status == "topology_flip"
    assert res_exit.model is None


def test_direct_edit_catches_3d_passthrough_and_hole_in_hole_nesting() -> None:
    # 1. U-bracket: move inner x=1 wall past right arm x=3..4 (3D pass-through).
    u_bracket = _u_bracket_model()
    pts = np.asarray(u_bracket.geometry.vertex_points, dtype=np.float64)
    ranges_x = brep_normal_ranges(
        u_bracket, (1.0, 0.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    inner_left = tuple(
        u_bracket.face_ids[idx]
        for idx, rec in enumerate(ranges_x)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
        and abs(
            float(
                np.mean(
                    [
                        pts[v, 0]
                        for lp in u_bracket.geometry.face_loops[idx]
                        for c in lp
                        for v in u_bracket.geometry.edge_vertices[
                            u_bracket.geometry.coedge_edges[c]
                        ]
                    ]
                )
            )
            - 1.0
        )
        < 1.0e-3
    )
    assert len(inner_left) == 1
    res_pass = brep_move_faces(u_bracket, inner_left, translation=(4.0, 0.0, 0.0))
    assert res_pass.status == "topology_flip"
    assert res_pass.model is None

    # 2. Hole-in-hole nesting: move small hole_a [1,3]x[2,4] strictly inside hole_b [5,9]x[1,5]!
    plate = _plate_with_two_rect_holes()
    pts_p = np.asarray(plate.geometry.vertex_points, dtype=np.float64)
    hole_a_faces = tuple(
        plate.face_ids[i]
        for i in range(len(plate.patches))
        if i not in (0, 1)
        and 0.9
        < float(
            np.mean(
                [
                    pts_p[v, 0]
                    for lp in plate.geometry.face_loops[i]
                    for c in lp
                    for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
                ]
            )
        )
        < 3.1
        and 1.9
        < float(
            np.mean(
                [
                    pts_p[v, 1]
                    for lp in plate.geometry.face_loops[i]
                    for c in lp
                    for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
                ]
            )
        )
        < 4.1
    )
    assert len(hole_a_faces) == 4
    res_nest = brep_move_faces(plate, hole_a_faces, translation=(5.0, 0.0, 0.0))
    assert res_nest.status == "topology_flip"
    assert res_nest.model is None


def test_move_whole_solid_irrational_rotation_preserves_tight_gaps() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)
    res = brep_move_faces(
        box,
        box.face_ids,
        rotation_axis_origin=(0.5, 0.5, 0.5),
        rotation_axis_direction=(1.0, 1.0, 1.0),
        rotation_angle=0.3,
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert _certified_volume(res.model) == pytest.approx(24.0, rel=1.0e-10)
    # Consistent SO(3, Q) rotation across patches, curves, and vertices keeps all gaps near 0.
    assert max(res.model.geometry.edge_face_gap_bounds or (), default=0.0) <= 1.0e-12


def test_cylinder_edit_square_pocket_collision_axial_noop_and_partial_cylinder() -> None:
    # 1. Moving circular hole into a multi-edge square pocket MUST be refused.
    plate = _plate_with_circle_and_square_hole()
    cyl_faces = tuple(
        plate.face_ids[i]
        for i, p in enumerate(plate.patches)
        if isinstance(p, CylinderPatch)
    )
    assert len(cyl_faces) == 1
    res_sq = brep_move_faces(plate, cyl_faces, translation=(4.0, 0.0, 0.0))
    assert res_sq.status == "topology_flip"
    assert res_sq.model is None

    # 2. Purely axial move on an open through-hole MUST refuse cleanly (not silent no-op).
    res_ax = brep_move_faces(plate, cyl_faces, translation=(0.0, 0.0, 0.5))
    assert res_ax.status != "certified"
    assert res_ax.model is None

    # 3. Partial/split cylindrical face (fillet) MUST refuse cleanly without crashing.
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    pts = np.asarray(box.geometry.vertex_points, dtype=np.float64)
    vert_edge = next(
        e
        for e, (va, vb) in enumerate(box.geometry.edge_vertices)
        if abs(pts[va, 0] - pts[vb, 0]) < 1e-9
        and abs(pts[va, 1] - pts[vb, 1]) < 1e-9
        and abs(pts[va, 2] - pts[vb, 2]) > 1.0
    )
    filleted = brep_fillet(box, (box.edge_ids[vert_edge],), 0.25)
    assert filleted.status == "certified" and filleted.model is not None
    fillet_face = next(
        filleted.model.face_ids[i]
        for i, p in enumerate(filleted.model.patches)
        if isinstance(p, CylinderPatch)
    )
    res_part = brep_move_faces(
        filleted.model, (fillet_face,), translation=(0.1, 0.0, 0.0)
    )
    assert res_part.status == "unsupported"
    assert res_part.model is None


# ===========================================================================
# 3. _defeature.py Contracts
# ===========================================================================


def test_defeature_inner_loop_removal_never_deletes_outer_boundary() -> None:
    plate = _plate_with_two_rect_holes()
    # Select the 4 outer perimeter walls (indices touching outer loop[0] of top/bottom).
    pts = np.asarray(plate.geometry.vertex_points, dtype=np.float64)
    outer_walls = tuple(
        plate.face_ids[i]
        for i in range(len(plate.patches))
        if i not in (0, 1)
        and (
            min(
                pts[v, 0]
                for lp in plate.geometry.face_loops[i]
                for c in lp
                for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
            )
            <= 1.0e-9
            or max(
                pts[v, 0]
                for lp in plate.geometry.face_loops[i]
                for c in lp
                for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
            )
            >= 10.0 - 1.0e-9
            or min(
                pts[v, 1]
                for lp in plate.geometry.face_loops[i]
                for c in lp
                for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
            )
            <= 1.0e-9
            or max(
                pts[v, 1]
                for lp in plate.geometry.face_loops[i]
                for c in lp
                for v in plate.geometry.edge_vertices[plate.geometry.coedge_edges[c]]
            )
            >= 6.0 - 1.0e-9
        )
    )
    assert len(outer_walls) == 4
    res = brep_defeature_faces(plate, outer_walls, operation="feature_faces")
    assert res.status != "certified"
    assert res.model is None


def test_defeature_nonconvex_2d_overlap_and_dimensional_volume_margin() -> None:
    # 1. Non-convex C-shape whose vertex centroid lies OUTSIDE both the C-shape and overlap!
    c_poly = (
        (Fraction(0), Fraction(0)),
        (Fraction(4), Fraction(0)),
        (Fraction(4), Fraction(1)),
        (Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(3)),
        (Fraction(4), Fraction(3)),
        (Fraction(4), Fraction(4)),
        (Fraction(0), Fraction(4)),
    )
    # Strip overlapping ONLY the lower arm of the C-shape (centroid at (2.25, 2.0) is outside!).
    arm_strip = (
        (Fraction(2), Fraction(0)),
        (Fraction(3), Fraction(0)),
        (Fraction(3), Fraction(1)),
        (Fraction(2), Fraction(1)),
    )
    assert _polygons_overlap_interior_2d(c_poly, (arm_strip,)) is True
    assert _polygons_overlap_interior_2d(arm_strip, (c_poly,)) is True

    # Disjoint polygon inside the open bay of the C-shape must return False.
    bay_box = (
        (Fraction(2), Fraction(1)),
        (Fraction(4), Fraction(1)),
        (Fraction(4), Fraction(3)),
        (Fraction(2), Fraction(3)),
    )
    assert _polygons_overlap_interior_2d(c_poly, (bay_box,)) is False

    # 2. Volume margin scales quadratically with characteristic length (L^2 * margin = L^3).
    small_box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    large_box = brep_box(
        (0.0, 0.0, 0.0), (100.0, 100.0, 100.0), coordinate_contract=_CONTRACT
    )
    gap = Fraction(1, 10**6)
    m_small = _volume_margin_from_gap(small_box, {0}, gap)
    m_large = _volume_margin_from_gap(large_box, {0}, gap)
    # Surface area of large_box is 6 * 100^2 = 60,000 -> vol_margin >= 60,000 * 1e-6 = 0.06!
    assert m_small >= 6.0 * float(gap)
    assert m_large >= 60000.0 * float(gap)
    assert m_large / m_small == pytest.approx(10000.0, rel=1.0e-3)


def test_defeature_stepped_boss_clip_coincident_and_operation_separation() -> None:
    # 1. Coaxial stepped cylinder: boss detection must remove ONLY the upper r=1 boss!
    shaft = _stepped_coaxial_cylinder()
    pts = np.asarray(shaft.geometry.vertex_points, dtype=np.float64)
    upper_boss_wall = next(
        i
        for i in range(len(shaft.patches))
        if abs(
            max(
                pts[v, 2]
                for lp in shaft.geometry.face_loops[i]
                for c in lp
                for v in shaft.geometry.edge_vertices[shaft.geometry.coedge_edges[c]]
            )
            - 2.0
        )
        < 1e-6
        and abs(
            min(
                pts[v, 2]
                for lp in shaft.geometry.face_loops[i]
                for c in lp
                for v in shaft.geometry.edge_vertices[shaft.geometry.coedge_edges[c]]
            )
            - 1.0
        )
        < 1e-6
    )
    res_boss = brep_defeature(shaft, shaft.face_ids[upper_boss_wall], operation="boss")
    assert res_boss.status == "certified", res_boss.reason
    assert res_boss.model is not None
    assert _certified_volume(res_boss.model) == pytest.approx(
        math.pi * 2.0**2 * 1.0, rel=1.0e-6
    )

    # 2. _clip_polyhedron_by_halfspace retains cap face when a d<=0 face shares an edge on d==0.
    # Start with a unit cube [0,1]^3 WITHOUT its z=1 face (or with z<=1 half-space meeting z=1 edges).
    # Clip a taller prism [0,1]x[0,1]x[0,2] where one slanted face already has z<=1 with an edge at z=1.
    f0, f1, f2 = Fraction(0), Fraction(1), Fraction(2)
    prism = {
        0: [(f0, f0, f0), (f0, f1, f0), (f1, f1, f0), (f1, f0, f0)],  # z=0
        1: [
            (f0, f0, f0),
            (f1, f0, f0),
            (f1, f0, f1),
            (f0, f0, f1),
        ],  # y=0 (already z<=1, edge on z=1!)
        2: [
            (f1, f0, f0),
            (f1, f1, f0),
            (f1, f1, f2),
            (f1, f0, f1),
        ],  # x=1 (straddles z=1!)
        3: [
            (f1, f1, f0),
            (f0, f1, f0),
            (f0, f1, f2),
            (f1, f1, f2),
        ],  # y=1 (straddles z=1!)
        4: [
            (f0, f1, f0),
            (f0, f0, f0),
            (f0, f0, f1),
            (f0, f1, f2),
        ],  # x=0 (straddles z=1!)
        5: [(f0, f0, f1), (f1, f0, f1), (f1, f1, f2), (f0, f1, f2)],  # slanted top
    }
    clipped = _clip_polyhedron_by_halfspace(prism, 99, (f0, f0, f1), f1)
    assert 99 in clipped
    assert len(clipped[99]) == 4
    assert all(pt[2] == f1 for pt in clipped[99])

    # 3. Operation separation: fillet face must NOT be removed under operation="chamfer" or "boss"!
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    pts_b = np.asarray(box.geometry.vertex_points, dtype=np.float64)
    v_edge = next(
        e
        for e, (va, vb) in enumerate(box.geometry.edge_vertices)
        if abs(pts_b[va, 0] - pts_b[vb, 0]) < 1e-9
        and abs(pts_b[va, 1] - pts_b[vb, 1]) < 1e-9
        and abs(pts_b[va, 2] - pts_b[vb, 2]) > 1.0
    )
    filleted = brep_fillet(box, (box.edge_ids[v_edge],), 0.25)
    assert filleted.status == "certified" and filleted.model is not None
    fillet_fid = next(
        filleted.model.face_ids[i]
        for i, p in enumerate(filleted.model.patches)
        if isinstance(p, CylinderPatch)
    )
    res_wrong_chamfer = brep_defeature_faces(
        filleted.model, (fillet_fid,), operation="chamfer"
    )
    assert res_wrong_chamfer.status == "unsupported"
    assert res_wrong_chamfer.model is None

    res_wrong_boss = brep_defeature_faces(filleted.model, (fillet_fid,), operation="boss")
    assert res_wrong_boss.status == "unsupported"
    assert res_wrong_boss.model is None


# ===========================================================================
# 4. _sheet_metal.py Contracts
# ===========================================================================


def test_sheet_metal_merge_catches_crossing_overlap_tautology_and_scales_snap() -> None:
    # 1. Overlapping cross of two rectangles where NO vertex lands on any edge of the other
    #    (old shoelace area-sum Green's-theorem check returned 0.0 error here!).
    rect_h = [(0.0, 1.0), (3.0, 1.0), (3.0, 2.0), (0.0, 2.0)]
    rect_v = [(1.0, 0.0), (2.0, 0.0), (2.0, 3.0), (1.0, 3.0)]
    with pytest.raises(ValueError, match="self-intersecting"):
        _merge_flat_polygons([rect_h, rect_v])

    # 2. Micro-scale (1e-7) and macro-scale (1e5) non-overlapping adjacent rectangles merge cleanly.
    for scale in (1.0e-7, 1.0e5):
        p1 = [(0.0, 0.0), (scale, 0.0), (scale, scale), (0.0, scale)]
        p2 = [(scale, 0.0), (2.0 * scale, 0.0), (2.0 * scale, scale), (scale, scale)]
        merged = _merge_flat_polygons([p1, p2])
        assert len(merged) == 4


def test_sheet_metal_conical_bend_unfolds_to_exact_annular_sector() -> None:
    r_in_low = 0.8
    z_height = 1.0
    semi_angle = math.radians(15.0)
    bend_angle = math.radians(60.0)
    thickness = 0.1
    flange_length = 0.6
    k_factor = 0.4

    cone_model, stat_id = _build_planar_capped_conical_bend_solid(
        r_in_low=r_in_low,
        z_height=z_height,
        semi_angle=semi_angle,
        bend_angle=bend_angle,
        thickness=thickness,
        flange_length=flange_length,
    )
    unfolded = brep_unfold(cone_model, stat_id, k_factor=k_factor)
    assert unfolded.area_relative_error < 1.0e-12
    assert len(unfolded.bend_lines) == 1

    # Verify exact neutral radius includes 1 / cos(semi_angle)!
    cone_in = next(p for p in cone_model.patches if isinstance(p, ConePatch))
    real_semi = float(np.asarray(cone_in.semi_angle, dtype=np.float64))
    line = unfolded.bend_lines[0]
    expected_r_neu = line.inner_radius + k_factor * thickness / math.cos(real_semi)
    assert math.isclose(line.neutral_radius, expected_r_neu, rel_tol=1.0e-12)

    # Flat pattern MUST contain exact CylinderPatch arc walls (annular sector, NOT trapezoid)!
    arc_walls = [p for p in unfolded.flat_model.patches if isinstance(p, CylinderPatch)]
    assert len(arc_walls) == 2
    r_radii = sorted(float(np.asarray(p.radius, dtype=np.float64)) for p in arc_walls)
    r_n_lo = r_in_low + k_factor * thickness / math.cos(real_semi)
    r_n_hi = (
        r_in_low
        + z_height * math.tan(real_semi)
        + k_factor * thickness / math.cos(real_semi)
    )
    assert math.isclose(r_radii[0], r_n_lo / math.sin(real_semi), rel_tol=1.0e-10)
    assert math.isclose(r_radii[1], r_n_hi / math.sin(real_semi), rel_tol=1.0e-10)

    # Verify certified flat solid volume matches flat_area * thickness.
    flat_vol = _certified_volume(unfolded.flat_model)
    assert math.isclose(flat_vol, unfolded.flat_area * thickness, rel_tol=1.0e-9)


def test_sheet_metal_flange_refuses_3d_collision_and_reports_real_metadata() -> None:
    plate = brep_box((0.0, 0.0, 0.0), (2.0, 1.0, 0.1), coordinate_contract=_CONTRACT)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    e1 = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    # Miter relief with miter_angle=0.0 must raise ValueError.
    with pytest.raises(ValueError, match="miter_angle"):
        SheetMetalBendSpec(
            thickness=0.1,
            inner_radius=0.2,
            flange_length=0.5,
            relief="miter",
            miter_angle=0.0,
        )

    # Build a 2-bend C-channel and try to fold a 3rd long return flange straight through the base plate!
    spec1 = SheetMetalBendSpec(
        thickness=0.1, inner_radius=0.15, bend_angle=0.5 * math.pi, flange_length=0.5
    )
    step1 = brep_sheet_flange(plate, top_id, e1, spec1, bend_direction="up")
    assert step1.bend_line.bend_index == 0
    # Truthful AssociationCoverageEvidence (not hardcoded (True, True)):
    cov = step1.association_graph.transaction.coverage
    assert cov.source_exhaustive is False
    assert cov.target_exhaustive is False

    f1_idx, f1_id = _face_by_tag(step1.model, "sheet:flange:flange:inner")
    e2 = _edge_on_face_along_extreme(step1.model, f1_idx, (0.0, 0.0, 1.0))
    spec2 = SheetMetalBendSpec(
        thickness=0.1, inner_radius=0.15, bend_angle=0.5 * math.pi, flange_length=0.8
    )
    step2 = brep_sheet_flange(step1.model, f1_id, e2, spec2, bend_direction="up")
    # Multi-bend bend_index increments accurately!
    assert step2.bend_line.bend_index == 1

    # Fold a 3rd bend inward with a long flange_length=2.0 that pierces right through the base plate!
    inner_flanges = [
        idx
        for idx, tag in enumerate(step2.model.physical_tags)
        if tag == "sheet:flange:flange:inner"
    ]
    f2_idx = inner_flanges[-1]
    f2_id = step2.model.face_ids[f2_idx]
    e3 = _edge_on_face_along_extreme(step2.model, f2_idx, (-1.0, 0.0, 0.0))
    spec3_collide = SheetMetalBendSpec(
        thickness=0.1, inner_radius=0.1, bend_angle=0.5 * math.pi, flange_length=2.0
    )
    with pytest.raises(ValueError, match="self-intersects"):
        brep_sheet_flange(step2.model, f2_id, e3, spec3_collide, bend_direction="up")


def test_sheet_metal_preserves_assembly_placement_and_refuses_tapered_and_disjoint_bends() -> (
    None
):
    # 1. Assembly placement preservation on brep_sheet_flange and brep_unfold.
    base = brep_box((0.0, 0.0, 0.0), (2.0, 1.0, 0.1), coordinate_contract=_CONTRACT)
    assert base.geometry.assembly_graph is not None
    occ_path = next(iter(base.geometry.iter_occurrences())).path
    placed_graph = base.geometry.assembly_graph.with_occurrence_placement(
        occ_path,
        BRepAffinePlacement.from_matrix(
            ((1, 0, 0, 10), (0, 1, 0, -5), (0, 0, 1, 3), (0, 0, 0, 1))
        ),
    )
    placed_geom = type(base.geometry)(
        vertex_points=base.geometry.vertex_points,
        vertex_exact_points=base.geometry.vertex_exact_points,
        vertex_roots=base.geometry.vertex_roots,
        curves=base.geometry.curves,
        edge_curves=base.geometry.edge_curves,
        edge_ranges=base.geometry.edge_ranges,
        edge_vertices=base.geometry.edge_vertices,
        edge_endpoint_roots=base.geometry.edge_endpoint_roots,
        coedge_edges=base.geometry.coedge_edges,
        coedge_senses=base.geometry.coedge_senses,
        pcurves=base.geometry.pcurves,
        coedge_endpoint_roots=base.geometry.coedge_endpoint_roots,
        face_loops=base.geometry.face_loops,
        shell_faces=base.geometry.shell_faces,
        shell_orientations=base.geometry.shell_orientations,
        solid_shells=base.geometry.solid_shells,
        assembly_graph=placed_graph,
    )
    placed = assemble_brep_model(
        placed_geom,
        base.patches,
        np.asarray(base.parameter_bounds),
        np.asarray(base.orientation),
        base.physical_tags,
        coordinate_contract=_CONTRACT,
        source_id="placed-plate",
        trim_domains=base.trim_domains,
    )
    top_idx, top_id = _face_by_tag(placed, "cap:top")
    e_bend = _edge_on_face_along_extreme(placed, top_idx, (1.0, 0.0, 0.0))
    spec = SheetMetalBendSpec(
        thickness=0.1, inner_radius=0.2, bend_angle=0.5 * math.pi, flange_length=0.6
    )
    flanged = brep_sheet_flange(placed, top_id, e_bend, spec)
    assert flanged.model.geometry.assembly_graph == placed_graph
    _, mapped_top = _face_by_tag(flanged.model, "cap:top")
    unfolded = brep_unfold(flanged.model, mapped_top, k_factor=0.4)
    assert unfolded.flat_model.geometry.assembly_graph == placed_graph

    # 2. Tapered plate (normal differs by 5e-7 < _NORMAL_TOL over length L=10) -> refused!
    tapered_profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(((0.0, 0.0), (10.0, 0.0), (10.0, 0.1 + 5.0e-6), (0.0, 0.1))),
    )
    tapered = brep_extrusion(
        tapered_profile, (0.0, 0.0, 1.0), coordinate_contract=_CONTRACT
    )
    # Pick the y=0 face (outward normal -y).
    r_y = brep_normal_ranges(
        tapered, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    bottom_face = next(
        tapered.face_ids[i]
        for i, rec in enumerate(r_y)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    with pytest.raises(ValueError, match="opposite planar face"):
        brep_unfold(tapered, bottom_face)

    # 3. _cylinders_match_pair refuses disjoint collinear cylinders along the same axis,
    #    and _cones_match_pair refuses opposite semi-angle polarity!
    # Build two separate coaxial bends shifted in y on an L-bracket via relief or check directly:
    c_mod, _ = _build_planar_capped_conical_bend_solid()
    cone_indices = [i for i, p in enumerate(c_mod.patches) if isinstance(p, ConePatch)]
    assert len(cone_indices) == 2
    assert _cones_match_pair(c_mod, cone_indices[0], cone_indices[1], 0.1) is True
    # Flip semi_angle sign on one cone patch (keeping same axis) -> must NOT match!
    p_bad = c_mod.patches[cone_indices[1]]
    assert isinstance(p_bad, ConePatch)
    flipped_cone = ConePatch(
        p_bad.origin,
        p_bad.first_axis,
        p_bad.second_axis,
        p_bad.axis,
        float(np.asarray(p_bad.reference_radius)),
        -float(np.asarray(p_bad.semi_angle)),
    )
    bad_patches = list(c_mod.patches)
    bad_patches[cone_indices[1]] = flipped_cone

    # Replace patch directly in a temporary shallow model wrapper to test _cones_match_pair.
    class _FakeModel:
        def __init__(self, patches: tuple[object, ...]) -> None:
            self.patches = patches
            self.geometry = c_mod.geometry
            self.orientation = c_mod.orientation
            self.parameter_bounds = c_mod.parameter_bounds

    assert (
        _cones_match_pair(
            _FakeModel(tuple(bad_patches)),  # ty: ignore[invalid-argument-type]
            cone_indices[0],
            cone_indices[1],
            0.1,
        )
        is False
    )

    # Disjoint collinear cylinders (same axis & radii, shifted along axis) must NOT match!
    cyl_indices = [
        i for i, p in enumerate(flanged.model.patches) if isinstance(p, CylinderPatch)
    ]
    assert len(cyl_indices) == 2
    assert (
        _cylinders_match_pair(flanged.model, cyl_indices[0], cyl_indices[1], 0.1) is True
    )
    # Shift vertices of the second cylinder along the bend axis (y) by +5.0 -> disjoint!
    shifted_pts = np.asarray(
        flanged.model.geometry.vertex_points, dtype=np.float64
    ).copy()
    cyl1_verts = {
        v
        for lp in flanged.model.geometry.face_loops[cyl_indices[1]]
        for c in lp
        for v in flanged.model.geometry.edge_vertices[
            flanged.model.geometry.coedge_edges[c]
        ]
    }
    cyl0_verts = {
        v
        for lp in flanged.model.geometry.face_loops[cyl_indices[0]]
        for c in lp
        for v in flanged.model.geometry.edge_vertices[
            flanged.model.geometry.coedge_edges[c]
        ]
    }
    for v in cyl1_verts - cyl0_verts:
        shifted_pts[v, 1] += 5.0
    shifted_geom = type(flanged.model.geometry)(
        vertex_points=jnp.asarray(shifted_pts, dtype=jnp.float64),
        vertex_exact_points=None,
        vertex_roots=None,
        curves=flanged.model.geometry.curves,
        edge_curves=flanged.model.geometry.edge_curves,
        edge_ranges=flanged.model.geometry.edge_ranges,
        edge_vertices=flanged.model.geometry.edge_vertices,
        edge_endpoint_roots=flanged.model.geometry.edge_endpoint_roots,
        coedge_edges=flanged.model.geometry.coedge_edges,
        coedge_senses=flanged.model.geometry.coedge_senses,
        pcurves=flanged.model.geometry.pcurves,
        coedge_endpoint_roots=flanged.model.geometry.coedge_endpoint_roots,
        face_loops=flanged.model.geometry.face_loops,
        shell_faces=flanged.model.geometry.shell_faces,
        shell_orientations=flanged.model.geometry.shell_orientations,
        solid_shells=flanged.model.geometry.solid_shells,
        assembly_graph=flanged.model.geometry.assembly_graph,
    )

    class _ShiftedModel:
        def __init__(self) -> None:
            self.patches = flanged.model.patches
            self.geometry = shifted_geom
            self.orientation = flanged.model.orientation
            self.parameter_bounds = flanged.model.parameter_bounds

    assert (
        _cylinders_match_pair(
            _ShiftedModel(),  # ty: ignore[invalid-argument-type]
            cyl_indices[0],
            cyl_indices[1],
            0.1,
        )
        is False
    )

    # L-block concave corner face MUST NOT flood under operation="pocket" (refuses cleanly).
    l_block = brep_extrusion(
        PlanarProfile(
            ProfilePlane(),
            ProfileLoop.polygon(
                ((0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0))
            ),
        ),
        (0.0, 0.0, 2.0),
        coordinate_contract=_CONTRACT,
    )
    l_pts = np.asarray(l_block.geometry.vertex_points, dtype=np.float64)
    concave_wall = next(
        i
        for i in range(len(l_block.patches))
        if abs(
            min(
                l_pts[v, 0]
                for lp in l_block.geometry.face_loops[i]
                for c in lp
                for v in l_block.geometry.edge_vertices[l_block.geometry.coedge_edges[c]]
            )
            - 1.0
        )
        < 1.0e-6
        and abs(
            max(
                l_pts[v, 0]
                for lp in l_block.geometry.face_loops[i]
                for c in lp
                for v in l_block.geometry.edge_vertices[l_block.geometry.coedge_edges[c]]
            )
            - 1.0
        )
        < 1.0e-6
    )
    res_l_pocket = brep_defeature(
        l_block, l_block.face_ids[concave_wall], operation="pocket"
    )
    assert res_l_pocket.status != "certified"
    assert res_l_pocket.model is None
