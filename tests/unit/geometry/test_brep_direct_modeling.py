#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._boolean import boolean_brep
from phydrax.geometry.brep._constructors import (
    _Builder,
    assemble_brep_model,
    brep_box,
    brep_cylinder,
    brep_extrusion,
    brep_revolution,
    PlanarProfile,
    ProfileArc,
    ProfileLine,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._defeature import (
    brep_defeature,
    brep_defeature_faces,
    BRepDefeatureResult,
)
from phydrax.geometry.brep._direct_modeling import (
    brep_move_faces,
    brep_offset_faces,
    BRepDirectEditResult,
)
from phydrax.geometry.brep._fillet import brep_chamfer
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import BRepModel
from phydrax.geometry.brep._patches import (
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from phydrax.geometry.brep._planar_offset import planar_carrier


_CONTRACT = SpatialCoordinateContract.si()


def _snapshot(model: BRepModel) -> tuple[object, ...]:
    geometry = model.geometry
    return (
        model.model_id,
        geometry.geometry_id,
        np.asarray(geometry.vertex_points).copy(),
        geometry.edge_vertices,
        geometry.face_loops,
    )


def _assert_unchanged(model: BRepModel, snapshot: tuple[object, ...]) -> None:
    current = _snapshot(model)
    assert current[:2] == snapshot[:2]
    np.testing.assert_array_equal(current[2], snapshot[2])
    assert current[3:] == snapshot[3:]


def _certified_volume(model: BRepModel) -> float:
    mass = brep_mass_properties(model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",), mass.reasons
    return float(np.asarray(mass.volume)[0])


def _assert_direct_lineage(source: BRepModel, result: BRepDirectEditResult) -> BRepModel:
    assert result.status == "certified", result.reason
    assert result.model is not None
    assert result.association_graph is not None
    assert result.evidence is not None
    assert result.evidence.status == "certified"
    assert result.source_model_id == source.source_revision
    graph = result.association_graph
    assert graph.source_revision.revision_id == source.source_revision
    assert graph.target_revision.revision_id == result.model.source_revision
    assert graph.transaction.coverage.source_exhaustive
    assert graph.transaction.coverage.target_exhaustive
    assert not graph.transaction.unresolved_source_ids
    assert not graph.transaction.unresolved_target_ids
    return result.model


def _assert_defeature_certified(
    source: BRepModel, result: BRepDefeatureResult
) -> BRepModel:
    assert result.status == "certified", result.reason
    assert result.model is not None
    assert result.association_graph is not None
    assert result.source_model_id == source.source_revision
    graph = result.association_graph
    assert graph.source_revision.revision_id == source.source_revision
    assert graph.target_revision.revision_id == result.model.source_revision
    assert graph.transaction.coverage.source_exhaustive
    assert graph.transaction.coverage.target_exhaustive
    assert not graph.transaction.unresolved_source_ids
    assert not graph.transaction.unresolved_target_ids
    return result.model


def _box_face_by_coord(model: BRepModel, axis: int, value: float) -> int:
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points)
    for fi, loops in enumerate(geometry.face_loops):
        vs = {
            v
            for loop in loops
            for c in loop
            for v in geometry.edge_vertices[geometry.coedge_edges[c]]
        }
        coords = pts[sorted(vs), axis]
        if np.allclose(coords, value, atol=1.0e-12):
            return fi
    raise AssertionError(f"No face found with axis {axis} == {value}.")


def _plate_with_extruded_hole(
    center: tuple[float, float] = (2.0, 2.0), radius: float = 0.5
) -> BRepModel:
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0))),
        holes=(ProfileLoop.circle(center, radius),),
    )
    return brep_extrusion(profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)


def _stepped_coaxial_shaft() -> BRepModel:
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


def _box_with_corner_chamfer() -> tuple[BRepModel, int]:
    """Box [0, 4] x [0, 4] x [0, 2] with corner (4, 4, 2) chamfered by x+y+z = 9."""
    # Vertices of the chamfered box: 7 original corners + 3 chamfer corners
    # (3,4,2), (4,3,2), (4,4,1).
    verts_exact: tuple[tuple[Fraction, Fraction, Fraction], ...] = (
        (Fraction(0), Fraction(0), Fraction(0)),  # 0
        (Fraction(4), Fraction(0), Fraction(0)),  # 1
        (Fraction(4), Fraction(4), Fraction(0)),  # 2
        (Fraction(0), Fraction(4), Fraction(0)),  # 3
        (Fraction(0), Fraction(0), Fraction(2)),  # 4
        (Fraction(4), Fraction(0), Fraction(2)),  # 5
        (Fraction(0), Fraction(4), Fraction(2)),  # 6
        (Fraction(3), Fraction(4), Fraction(2)),  # 7 (top/back chamfer)
        (Fraction(4), Fraction(3), Fraction(2)),  # 8 (top/right chamfer)
        (Fraction(4), Fraction(4), Fraction(1)),  # 9 (right/back chamfer)
    )
    # Each face specified by CCW vertices viewed from outside, plus its PlanePatch basis.
    face_specs: tuple[
        tuple[
            tuple[int, ...],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            int,
            str,
        ],
        ...,
    ] = (
        # Bottom z=0 (outward -z, chart normal +z, ori=-1 -> CCW in UV)
        ((0, 1, 2, 3), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1, "bottom"),
        # Top z=2 (outward +z)
        ((4, 5, 8, 7, 6), (0.0, 0.0, 2.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1, "top"),
        # Front y=0 (outward -y)
        ((0, 1, 5, 4), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1, "front"),
        # Right x=4 (outward +x)
        ((1, 2, 9, 8, 5), (4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1, "right"),
        # Back y=4 (outward +y)
        ((2, 3, 6, 7, 9), (4.0, 4.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1, "back"),
        # Left x=0 (outward -x)
        ((3, 0, 4, 6), (0.0, 4.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), 1, "left"),
        # Chamfer triangle x+y+z=9 (outward +(1,1,1))
        (
            (7, 8, 9),
            (3.0, 4.0, 2.0),
            (1.0, -1.0, 0.0),
            (1.0, 0.0, -1.0),
            1,
            "corner-chamfer",
        ),
    )
    builder = _Builder()
    for pt in verts_exact:
        builder.vertex(
            np.asarray(tuple(float(v) for v in pt), dtype=np.float64), exact_point=pt
        )
    edge_map: dict[tuple[int, int], int] = {}
    for ring, _, _, _, _, _ in face_specs:
        for a, b in zip(ring, (*ring[1:], ring[0]), strict=True):
            key = (a, b) if a < b else (b, a)
            if key not in edge_map:
                edge_map[key] = builder.edge(
                    ExactLineCurve(verts_exact[key[0]], verts_exact[key[1]]),
                    0.0,
                    1.0,
                    key[0],
                    key[1],
                )
    for ring, orig, u_ax, v_ax, ori, tag in face_specs:
        patch = PlanePatch(orig, u_ax, v_ax)
        o_f = tuple(Fraction.from_float(v) for v in orig)
        u_f = tuple(Fraction.from_float(v) for v in u_ax)
        v_f = tuple(Fraction.from_float(v) for v in v_ax)
        g00 = sum(a * a for a in u_f)
        g01 = sum(a * b for a, b in zip(u_f, v_f, strict=True))
        g11 = sum(b * b for b in v_f)
        det = g00 * g11 - g01 * g01

        def project(pt: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction]:
            d = (pt[0] - o_f[0], pt[1] - o_f[1], pt[2] - o_f[2])
            r0 = d[0] * u_f[0] + d[1] * u_f[1] + d[2] * u_f[2]
            r1 = d[0] * v_f[0] + d[1] * v_f[1] + d[2] * v_f[2]
            return ((r0 * g11 - r1 * g01) / det, (g00 * r1 - g01 * r0) / det)

        coedges: list[int] = []
        uvs: list[tuple[Fraction, Fraction]] = []
        for a, b in zip(ring, (*ring[1:], ring[0]), strict=True):
            key = (a, b) if a < b else (b, a)
            sense = 1 if a < b else -1
            uv0 = project(verts_exact[key[0]])
            uv1 = project(verts_exact[key[1]])
            duv = (uv1[0] - uv0[0], uv1[1] - uv0[1])
            pcurve = LineCurve(
                (float(uv0[0]), float(uv0[1])),
                (float(duv[0]), float(duv[1])),
                origin_exact=uv0,
                direction_exact=duv,
            )
            coedges.append(builder.coedge(edge_map[key], sense, pcurve))
            uvs.append(uv0)
            uvs.append(uv1)
        box = np.asarray(
            [
                [min(float(p[0]) for p in uvs), min(float(p[1]) for p in uvs)],
                [max(float(p[0]) for p in uvs), max(float(p[1]) for p in uvs)],
            ],
            dtype=np.float64,
        )
        builder.face(patch, box, ori, tag, [coedges])
    geom, patches, bounds, orientations, tags, trims = builder.geometry(solid=True)
    model = assemble_brep_model(
        geom,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=_CONTRACT,
        source_id="corner-chamfer-box",
        trim_domains=trims,
    )
    return model, 6


# ---------------------------------------------------------------------------
# 1. brep_move_faces tests


def test_brep_move_faces_translate_box_face_exact_volume_and_lineage() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)
    before = _snapshot(box)
    top_face = _box_face_by_coord(box, 2, 4.0)

    result = brep_move_faces(box, (box.face_ids[top_face],), translation=(0.0, 0.0, 1.5))

    _assert_unchanged(box, before)
    target = _assert_direct_lineage(box, result)
    assert result.moved_faces == (box.face_ids[top_face],)
    # New dimensions: 2.0 * 3.0 * 5.5 = 33.0
    assert _certified_volume(target) == pytest.approx(33.0, rel=1.0e-12, abs=1.0e-12)
    assert len(target.patches) == len(box.patches)


def test_brep_move_faces_rotate_box_face_tilted_wedge_exact_volume() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)
    before = _snapshot(box)
    top_face = _box_face_by_coord(box, 2, 4.0)
    # Rotate top face (z=4) around edge (x=0, z=4) along +y axis by -atan(0.5)
    # so z(x) = 4 + 0.5 * x -> h(0)=4, h(2)=5, wedge volume = 2 * 3 * 4.5 = 27.0!
    angle = -math.atan(0.5)

    result = brep_move_faces(
        box,
        (box.face_ids[top_face],),
        rotation_axis_origin=(0.0, 0.0, 4.0),
        rotation_axis_direction=(0.0, 1.0, 0.0),
        rotation_angle=angle,
    )

    _assert_unchanged(box, before)
    target = _assert_direct_lineage(box, result)
    assert _certified_volume(target) == pytest.approx(27.0, rel=1.0e-7, abs=1.0e-7)


def test_brep_move_faces_translate_through_hole_cylinder_in_plate() -> None:
    plate = _plate_with_extruded_hole(center=(2.0, 2.0), radius=0.5)
    before = _snapshot(plate)
    hole_face = next(
        i for i, patch in enumerate(plate.patches) if isinstance(patch, CylinderPatch)
    )
    expected_vol = 4.0 * 4.0 * 2.0 - math.pi * 0.5**2 * 2.0

    result = brep_move_faces(
        plate, (plate.face_ids[hole_face],), translation=(0.5, -0.25, 0.0)
    )

    _assert_unchanged(plate, before)
    target = _assert_direct_lineage(plate, result)
    assert _certified_volume(target) == pytest.approx(expected_vol, rel=1.0e-6)
    moved_cyl = target.patches[hole_face]
    assert isinstance(moved_cyl, CylinderPatch)
    np.testing.assert_allclose(
        np.asarray(moved_cyl.origin)[:2], (2.5, 1.75), rtol=0.0, atol=1.0e-12
    )


def test_brep_move_faces_preserve_concentric_on_stepped_coaxial_cylinders() -> None:
    shaft = _stepped_coaxial_shaft()
    before = _snapshot(shaft)
    expected_vol = math.pi * (2.0**2 * 1.0 + 1.0**2 * 1.0)
    # Identify the upper (r=1.0) and lower (r=2.0) cylindrical revolution faces.
    cyl_faces = [
        i
        for i in range(len(shaft.patches))
        if abs(
            float(
                np.max(
                    np.asarray(shaft.geometry.vertex_points)[
                        sorted(
                            {
                                v
                                for lp in shaft.geometry.face_loops[i]
                                for c in lp
                                for v in shaft.geometry.edge_vertices[
                                    shaft.geometry.coedge_edges[c]
                                ]
                            }
                        ),
                        2,
                    ]
                )
            )
            - float(
                np.min(
                    np.asarray(shaft.geometry.vertex_points)[
                        sorted(
                            {
                                v
                                for lp in shaft.geometry.face_loops[i]
                                for c in lp
                                for v in shaft.geometry.edge_vertices[
                                    shaft.geometry.coedge_edges[c]
                                ]
                            }
                        ),
                        2,
                    ]
                )
            )
        )
        > 0.5
    ]
    assert len(cyl_faces) == 2
    upper_cyl = cyl_faces[1]

    # With preserve_concentric, selecting ONLY upper_cyl moves BOTH coaxial cylinders!
    concentric = brep_move_faces(
        shaft,
        (shaft.face_ids[upper_cyl],),
        translation=(0.5, 0.25, 0.0),
        constraint="preserve_concentric",
    )
    _assert_unchanged(shaft, before)
    target_concentric = _assert_direct_lineage(shaft, concentric)
    assert all(shaft.face_ids[c] in concentric.moved_faces for c in cyl_faces)
    assert _certified_volume(target_concentric) == pytest.approx(expected_vol, rel=1.0e-6)

    # Without preserve_concentric, selecting ONLY upper_cyl shifts it eccentrically
    # inside the lower cylinder (0.5 + 1.0 < 2.0), keeping volume unchanged!
    eccentric = brep_move_faces(
        shaft,
        (shaft.face_ids[upper_cyl],),
        translation=(0.5, 0.0, 0.0),
        constraint="none",
    )
    target_eccentric = _assert_direct_lineage(shaft, eccentric)
    assert eccentric.moved_faces == (shaft.face_ids[upper_cyl],)
    assert _certified_volume(target_eccentric) == pytest.approx(expected_vol, rel=1.0e-6)
    moved_upper = target_eccentric.patches[upper_cyl]
    assert isinstance(moved_upper, CylinderPatch)
    np.testing.assert_allclose(
        np.asarray(moved_upper.origin)[:2], (0.5, 0.0), rtol=0.0, atol=1.0e-12
    )


def test_brep_move_faces_preserve_tangent_moves_adjacent_fillet() -> None:
    # Extruded box [0, 4] x [0, 4] x [0, 2] with a tangent R=0.5 fillet at corner (4, 4).
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop(
            ((0.0, 0.0), (4.0, 0.0), (4.0, 3.5), (3.5, 4.0), (0.0, 4.0)),
            (
                ProfileLine(),
                ProfileLine(),
                ProfileArc((3.5, 3.5), counterclockwise=True),
                ProfileLine(),
                ProfileLine(),
            ),
        ),
    )
    filleted = brep_extrusion(profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)
    right_face = _box_face_by_coord(filleted, 0, 4.0)
    fillet_face = next(
        i for i, patch in enumerate(filleted.patches) if isinstance(patch, CylinderPatch)
    )

    result = brep_move_faces(
        filleted,
        (filleted.face_ids[right_face],),
        translation=(1.0, 0.0, 0.0),
        constraint="preserve_tangent",
    )

    target = _assert_direct_lineage(filleted, result)
    assert filleted.face_ids[right_face] in result.moved_faces
    assert filleted.face_ids[fillet_face] in result.moved_faces
    # New width is 5.0 (x in [0, 5]), height 4.0, depth 2.0, minus 1 corner fillet (r=0.5).
    expected_vol = (5.0 * 4.0 - (0.5**2 - 0.25 * math.pi * 0.5**2)) * 2.0
    assert _certified_volume(target) == pytest.approx(expected_vol, rel=1.0e-6)


def test_brep_move_faces_refuses_topology_flip_past_opposite_wall() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)
    before = _snapshot(box)
    top_face = _box_face_by_coord(box, 2, 4.0)

    flipped = brep_move_faces(
        box, (box.face_ids[top_face],), translation=(0.0, 0.0, -5.0)
    )

    _assert_unchanged(box, before)
    assert flipped.status == "topology_flip"
    assert flipped.model is None
    assert flipped.association_graph is None

    # Pushing a through-hole past the plate outer edge also triggers topology_flip.
    plate = _plate_with_extruded_hole(center=(2.0, 2.0), radius=0.5)
    hole_face = next(
        i for i, patch in enumerate(plate.patches) if isinstance(patch, CylinderPatch)
    )
    hole_out = brep_move_faces(
        plate, (plate.face_ids[hole_face],), translation=(2.0, 0.0, 0.0)
    )
    assert hole_out.status == "topology_flip"
    assert hole_out.model is None


# ---------------------------------------------------------------------------
# 2. brep_offset_faces tests


def test_brep_offset_faces_one_and_two_box_faces_outward_and_inward() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)
    before = _snapshot(box)
    right_face = _box_face_by_coord(box, 0, 2.0)
    top_face = _box_face_by_coord(box, 2, 4.0)

    out_one = brep_offset_faces(box, (box.face_ids[right_face],), 0.5)
    _assert_unchanged(box, before)
    m1 = _assert_direct_lineage(box, out_one)
    # 2.5 * 3.0 * 4.0 = 30.0
    assert _certified_volume(m1) == pytest.approx(30.0, rel=1.0e-12)

    out_two = brep_offset_faces(
        box, (box.face_ids[right_face], box.face_ids[top_face]), 0.5
    )
    m2 = _assert_direct_lineage(box, out_two)
    # 2.5 * 3.0 * 4.5 = 33.75
    assert _certified_volume(m2) == pytest.approx(33.75, rel=1.0e-12)

    in_two = brep_offset_faces(
        box, (box.face_ids[right_face], box.face_ids[top_face]), -0.5
    )
    m3 = _assert_direct_lineage(box, in_two)
    # 1.5 * 3.0 * 3.5 = 15.75
    assert _certified_volume(m3) == pytest.approx(15.75, rel=1.0e-12)


def test_brep_offset_faces_shrink_and_enlarge_cylindrical_hole_and_refuse_collapse() -> (
    None
):
    plate = _plate_with_extruded_hole(center=(2.0, 2.0), radius=0.5)
    before = _snapshot(plate)
    hole_face = next(
        i for i, patch in enumerate(plate.patches) if isinstance(patch, CylinderPatch)
    )

    # Positive outward offset moves the hole wall toward the axis: R = 0.5 - 0.125 = 0.375
    shrunk = brep_offset_faces(plate, (plate.face_ids[hole_face],), 0.125)
    _assert_unchanged(plate, before)
    m_shrunk = _assert_direct_lineage(plate, shrunk)
    expected_shrunk = 4.0 * 4.0 * 2.0 - math.pi * 0.375**2 * 2.0
    assert _certified_volume(m_shrunk) == pytest.approx(expected_shrunk, rel=1.0e-6)

    # Negative offset enlarges the hole: R = 0.5 + 0.25 = 0.75
    enlarged = brep_offset_faces(plate, (plate.face_ids[hole_face],), -0.25)
    m_enlarged = _assert_direct_lineage(plate, enlarged)
    expected_enlarged = 4.0 * 4.0 * 2.0 - math.pi * 0.75**2 * 2.0
    assert _certified_volume(m_enlarged) == pytest.approx(expected_enlarged, rel=1.0e-6)

    # Over-offset collapsing hole radius <= 0 (0.5 - 0.5 <= 0 and 0.5 - 0.75 < 0) refuses!
    collapsed_zero = brep_offset_faces(plate, (plate.face_ids[hole_face],), 0.5)
    assert collapsed_zero.status == "topology_flip"
    assert collapsed_zero.model is None

    collapsed_neg = brep_offset_faces(plate, (plate.face_ids[hole_face],), 0.75)
    assert collapsed_neg.status == "topology_flip"
    assert collapsed_neg.model is None
    _assert_unchanged(plate, before)


# ---------------------------------------------------------------------------
# 3. General brep_defeature / brep_defeature_faces tests


def test_defeature_blind_hole_in_box_and_cylinder_restores_exact_volume() -> None:
    # A. Blind hole in a box (boolean difference)
    box = brep_box((0.0, 0.0, 0.0), (4.0, 4.0, 2.0), coordinate_contract=_CONTRACT)
    drill = brep_cylinder(
        0.5, 2.0, base_center=(2.0, 2.0, 1.0), coordinate_contract=_CONTRACT
    )
    box_blind = boolean_brep(box, drill, "difference").model
    assert box_blind is not None
    # Hole faces are the two RevolutionSurface faces (wall + blind floor).
    hole_faces = [
        i
        for i, patch in enumerate(box_blind.patches)
        if not isinstance(patch, PlanePatch)
    ]
    assert len(hole_faces) == 2

    res_box = brep_defeature(
        box_blind, box_blind.face_ids[hole_faces[0]], operation="hole"
    )
    restored_box = _assert_defeature_certified(box_blind, res_box)
    assert _certified_volume(restored_box) == pytest.approx(32.0, rel=1.0e-12)
    assert len(restored_box.patches) == 6

    # B. Blind hole in a cylinder (revolution)
    prof_blind = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(
            ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.5, 2.0), (0.5, 1.0), (0.0, 1.0))
        ),
    )
    rev_blind = brep_revolution(
        prof_blind, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_CONTRACT
    )
    # Identify the inner bore face (r=0.5, z in [1, 2]).
    bore_face = next(
        i
        for i in range(len(rev_blind.patches))
        if np.allclose(
            np.hypot(
                np.asarray(rev_blind.geometry.vertex_points)[
                    sorted(
                        {
                            v
                            for lp in rev_blind.geometry.face_loops[i]
                            for c in lp
                            for v in rev_blind.geometry.edge_vertices[
                                rev_blind.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    0,
                ],
                np.asarray(rev_blind.geometry.vertex_points)[
                    sorted(
                        {
                            v
                            for lp in rev_blind.geometry.face_loops[i]
                            for c in lp
                            for v in rev_blind.geometry.edge_vertices[
                                rev_blind.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    1,
                ],
            ),
            0.5,
            atol=1.0e-12,
        )
    )
    res_rev = brep_defeature(rev_blind, rev_blind.face_ids[bore_face], operation="hole")
    restored_cyl = _assert_defeature_certified(rev_blind, res_rev)
    assert _certified_volume(restored_cyl) == pytest.approx(
        math.pi * 2.0**2 * 2.0, rel=1.0e-6
    )


def test_defeature_stepped_and_counterbored_holes_restore_exact_volume() -> None:
    expected_vol = math.pi * 2.0**2 * 2.0

    # A. Counterbored through-hole (r=1.0 for z in [1.5, 2], r=0.5 for z in [0, 1.5])
    prof_cbore_through = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(
            ((0.5, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.5), (0.5, 1.5))
        ),
    )
    cbore_through = brep_revolution(
        prof_cbore_through, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_CONTRACT
    )
    pts_t = np.asarray(cbore_through.geometry.vertex_points)
    upper_bore_t = next(
        i
        for i in range(len(cbore_through.patches))
        if np.allclose(
            np.hypot(
                pts_t[
                    sorted(
                        {
                            v
                            for lp in cbore_through.geometry.face_loops[i]
                            for c in lp
                            for v in cbore_through.geometry.edge_vertices[
                                cbore_through.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    0,
                ],
                pts_t[
                    sorted(
                        {
                            v
                            for lp in cbore_through.geometry.face_loops[i]
                            for c in lp
                            for v in cbore_through.geometry.edge_vertices[
                                cbore_through.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    1,
                ],
            ),
            1.0,
            atol=1.0e-12,
        )
    )
    res_t = brep_defeature(
        cbore_through, cbore_through.face_ids[upper_bore_t], operation="hole"
    )
    restored_t = _assert_defeature_certified(cbore_through, res_t)
    assert _certified_volume(restored_t) == pytest.approx(expected_vol, rel=1.0e-6)

    # B. Counterbored blind hole
    prof_cbore_blind = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(
            (
                (0.0, 0.0),
                (2.0, 0.0),
                (2.0, 2.0),
                (1.0, 2.0),
                (1.0, 1.5),
                (0.5, 1.5),
                (0.5, 0.5),
                (0.0, 0.5),
            )
        ),
    )
    cbore_blind = brep_revolution(
        prof_cbore_blind, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_CONTRACT
    )
    pts_b = np.asarray(cbore_blind.geometry.vertex_points)
    upper_bore_b = next(
        i
        for i in range(len(cbore_blind.patches))
        if np.allclose(
            np.hypot(
                pts_b[
                    sorted(
                        {
                            v
                            for lp in cbore_blind.geometry.face_loops[i]
                            for c in lp
                            for v in cbore_blind.geometry.edge_vertices[
                                cbore_blind.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    0,
                ],
                pts_b[
                    sorted(
                        {
                            v
                            for lp in cbore_blind.geometry.face_loops[i]
                            for c in lp
                            for v in cbore_blind.geometry.edge_vertices[
                                cbore_blind.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    1,
                ],
            ),
            1.0,
            atol=1.0e-12,
        )
    )
    res_b = brep_defeature(
        cbore_blind, cbore_blind.face_ids[upper_bore_b], operation="hole"
    )
    restored_b = _assert_defeature_certified(cbore_blind, res_b)
    assert _certified_volume(restored_b) == pytest.approx(expected_vol, rel=1.0e-6)


def test_defeature_rectangular_and_cylindrical_boss_on_box() -> None:
    base = brep_box((0.0, 0.0, 0.0), (4.0, 4.0, 2.0), coordinate_contract=_CONTRACT)

    # A. Rectangular protruding boss
    boss = brep_box((1.0, 1.0, 2.0), (3.0, 3.0, 3.0), coordinate_contract=_CONTRACT)
    rect_boss_model = boolean_brep(base, boss, "union").model
    assert rect_boss_model is not None
    pts = np.asarray(rect_boss_model.geometry.vertex_points)
    boss_faces = [
        i
        for i in range(len(rect_boss_model.patches))
        if float(
            np.max(
                pts[
                    sorted(
                        {
                            v
                            for lp in rect_boss_model.geometry.face_loops[i]
                            for c in lp
                            for v in rect_boss_model.geometry.edge_vertices[
                                rect_boss_model.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    2,
                ]
            )
        )
        > 2.0
    ]
    assert len(boss_faces) == 5

    # Explicit multi-face defeaturing
    res_faces = brep_defeature_faces(
        rect_boss_model,
        tuple(rect_boss_model.face_ids[i] for i in boss_faces),
        operation="boss",
    )
    m_faces = _assert_defeature_certified(rect_boss_model, res_faces)
    assert _certified_volume(m_faces) == pytest.approx(32.0, rel=1.0e-12)

    # Single-seed auto-detection via brep_defeature
    res_seed = brep_defeature(
        rect_boss_model, rect_boss_model.face_ids[boss_faces[0]], operation="boss"
    )
    m_seed = _assert_defeature_certified(rect_boss_model, res_seed)
    assert _certified_volume(m_seed) == pytest.approx(32.0, rel=1.0e-12)

    # B. Cylindrical protruding boss on box
    cyl_boss = brep_cylinder(
        0.5, 1.5, base_center=(2.0, 2.0, 1.5), coordinate_contract=_CONTRACT
    )
    cyl_boss_model = boolean_brep(base, cyl_boss, "union").model
    assert cyl_boss_model is not None
    cyl_boss_faces = [
        i
        for i, patch in enumerate(cyl_boss_model.patches)
        if not isinstance(patch, PlanePatch)
    ]
    assert len(cyl_boss_faces) == 2

    res_cyl = brep_defeature_faces(
        cyl_boss_model,
        tuple(cyl_boss_model.face_ids[i] for i in cyl_boss_faces),
        operation="boss",
    )
    m_cyl = _assert_defeature_certified(cyl_boss_model, res_cyl)
    assert _certified_volume(m_cyl) == pytest.approx(32.0, rel=1.0e-12)
    assert len(m_cyl.patches) == 6


def test_defeature_recessed_pocket_and_rib_on_plate() -> None:
    base = brep_box((0.0, 0.0, 0.0), (4.0, 4.0, 2.0), coordinate_contract=_CONTRACT)

    # A. Recessed rectangular pocket
    pocket = brep_box((1.0, 1.0, 1.0), (3.0, 3.0, 3.0), coordinate_contract=_CONTRACT)
    pocket_model = boolean_brep(base, pocket, "difference").model
    assert pocket_model is not None
    pts_p = np.asarray(pocket_model.geometry.vertex_points)
    pocket_faces = [
        i
        for i in range(len(pocket_model.patches))
        if (
            (
                vs := sorted(
                    {
                        v
                        for lp in pocket_model.geometry.face_loops[i]
                        for c in lp
                        for v in pocket_model.geometry.edge_vertices[
                            pocket_model.geometry.coedge_edges[c]
                        ]
                    }
                )
            )
            and float(np.min(pts_p[vs, 0])) >= 1.0
            and float(np.max(pts_p[vs, 0])) <= 3.0
            and float(np.min(pts_p[vs, 1])) >= 1.0
            and float(np.max(pts_p[vs, 1])) <= 3.0
            and float(np.min(pts_p[vs, 2])) >= 1.0
            and float(np.max(pts_p[vs, 2])) <= 2.0
            and float(np.min(pts_p[vs, 2])) < 2.0
        )
    ]
    assert len(pocket_faces) == 5

    res_pocket = brep_defeature_faces(
        pocket_model,
        tuple(pocket_model.face_ids[i] for i in pocket_faces),
        operation="pocket",
    )
    m_pocket = _assert_defeature_certified(pocket_model, res_pocket)
    assert _certified_volume(m_pocket) == pytest.approx(32.0, rel=1.0e-12)

    # Single-seed concave-BFS auto-detection
    res_pocket_seed = brep_defeature(
        pocket_model, pocket_model.face_ids[pocket_faces[0]], operation="pocket"
    )
    m_pocket_seed = _assert_defeature_certified(pocket_model, res_pocket_seed)
    assert _certified_volume(m_pocket_seed) == pytest.approx(32.0, rel=1.0e-12)

    # B. Rib spanning across plate
    rib = brep_box((0.0, 1.75, 2.0), (4.0, 2.25, 3.0), coordinate_contract=_CONTRACT)
    rib_model = boolean_brep(base, rib, "union").model
    assert rib_model is not None
    pts_r = np.asarray(rib_model.geometry.vertex_points)
    rib_faces = [
        i
        for i in range(len(rib_model.patches))
        if float(
            np.max(
                pts_r[
                    sorted(
                        {
                            v
                            for lp in rib_model.geometry.face_loops[i]
                            for c in lp
                            for v in rib_model.geometry.edge_vertices[
                                rib_model.geometry.coedge_edges[c]
                            ]
                        }
                    ),
                    2,
                ]
            )
        )
        > 2.0
    ]
    assert len(rib_faces) == 5

    res_rib = brep_defeature_faces(
        rib_model,
        tuple(rib_model.face_ids[i] for i in rib_faces),
        operation="rib",
    )
    m_rib = _assert_defeature_certified(rib_model, res_rib)
    assert _certified_volume(m_rib) == pytest.approx(32.0, rel=1.0e-12)

    res_rib_seed = brep_defeature(
        rib_model, rib_model.face_ids[rib_faces[0]], operation="rib"
    )
    m_rib_seed = _assert_defeature_certified(rib_model, res_rib_seed)
    assert _certified_volume(m_rib_seed) == pytest.approx(32.0, rel=1.0e-12)


def test_defeature_multi_edge_chamfer_fillet_chains_and_corner_blend() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 4.0, 2.0), coordinate_contract=_CONTRACT)
    pts = np.asarray(box.geometry.vertex_points)
    v_edges = [
        e
        for e, (a, b) in enumerate(box.geometry.edge_vertices)
        if np.array_equal(np.abs(pts[b] - pts[a]), (0.0, 0.0, 2.0))
    ]

    # A. Multi-edge chamfer chain (2 vertical chamfers on box)
    c1 = brep_chamfer(box, (box.edge_ids[v_edges[0]],), (0.25, 0.25))
    assert c1.status == "certified" and c1.model is not None
    pts1 = np.asarray(c1.model.geometry.vertex_points)
    v_edge2 = next(
        e
        for e, (a, b) in enumerate(c1.model.geometry.edge_vertices)
        if np.array_equal(np.abs(pts1[b] - pts1[a]), (0.0, 0.0, 2.0))
        and (pts1[a, 0], pts1[a, 1]) == (4.0, 0.0)
    )
    c2 = brep_chamfer(c1.model, (c1.model.edge_ids[v_edge2],), (0.25, 0.25))
    assert c2.status == "certified" and c2.model is not None
    two_chamfers = c2.model
    chamfer_faces = [
        i
        for i, patch in enumerate(two_chamfers.patches)
        if (plane := planar_carrier(patch)) is not None
        and np.count_nonzero(np.abs(np.cross(plane.first_axis, plane.second_axis))[:2])
        == 2
    ]
    assert len(chamfer_faces) == 2

    res_chamfers = brep_defeature_faces(
        two_chamfers,
        tuple(two_chamfers.face_ids[i] for i in chamfer_faces),
        operation="chamfer",
    )
    m_chamfers = _assert_defeature_certified(two_chamfers, res_chamfers)
    assert _certified_volume(m_chamfers) == pytest.approx(32.0, rel=1.0e-12)
    assert len(m_chamfers.patches) == 6

    # B. Multi-edge fillet chain (2 cylindrical vertical fillets on an extruded box)
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop(
            (
                (0.5, 0.0),
                (3.5, 0.0),
                (4.0, 0.5),
                (4.0, 4.0),
                (0.0, 4.0),
                (0.0, 0.5),
            ),
            (
                ProfileLine(),
                ProfileArc((3.5, 0.5), counterclockwise=True),
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
                ProfileArc((0.5, 0.5), counterclockwise=True),
            ),
        ),
    )
    two_fillets = brep_extrusion(profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)
    fillet_faces = [
        i
        for i, patch in enumerate(two_fillets.patches)
        if isinstance(patch, CylinderPatch)
    ]
    assert len(fillet_faces) == 2

    res_fillets = brep_defeature_faces(
        two_fillets,
        tuple(two_fillets.face_ids[i] for i in fillet_faces),
        operation="fillet",
    )
    m_fillets = _assert_defeature_certified(two_fillets, res_fillets)
    assert _certified_volume(m_fillets) == pytest.approx(32.0, rel=1.0e-12)
    assert len(m_fillets.patches) == 6

    # C. 3-edge corner chamfer (N-edge corner blend)
    corner_box, corner_face = _box_with_corner_chamfer()
    assert _certified_volume(corner_box) == pytest.approx(32.0 - 1.0 / 6.0, rel=1.0e-12)
    for op in ("feature_faces", "chamfer"):
        res_corner = brep_defeature_faces(
            corner_box, (corner_box.face_ids[corner_face],), operation=op
        )
        m_corner = _assert_defeature_certified(corner_box, res_corner)
        assert _certified_volume(m_corner) == pytest.approx(32.0, rel=1.0e-12)
        assert len(m_corner.patches) == 6


def test_direct_modeling_and_defeature_input_validation() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    other = brep_box((0.0, 0.0, 0.0), (3.0, 3.0, 3.0), coordinate_contract=_CONTRACT)

    with pytest.raises(ValueError, match="nonempty"):
        brep_move_faces(box, (), translation=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="foreign"):
        brep_move_faces(box, (other.face_ids[0],), translation=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="nonzero"):
        brep_move_faces(box, (box.face_ids[0],), translation=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="nonzero"):
        brep_offset_faces(box, (box.face_ids[0],), 0.0)
    with pytest.raises(ValueError, match="constraint"):
        brep_move_faces(
            box,
            (box.face_ids[0],),
            translation=(1.0, 0.0, 0.0),
            constraint="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="nonempty"):
        brep_defeature_faces(box, ())
    with pytest.raises(ValueError, match="foreign"):
        brep_defeature_faces(box, (other.face_ids[0],))
