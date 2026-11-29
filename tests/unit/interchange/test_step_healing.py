#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit and integration tests for opt-in audited STEP/IGES B-Rep healing."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._constructors import brep_box
from phydrax.geometry.brep._measure import brep_shell_volume_sign
from phydrax.geometry.brep._model import BRepGeometry, BRepModel
from phydrax.geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    CylinderPatch,
    LineCurve,
    OffsetSurface,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)
from phydrax.geometry.brep._source_repair import (
    BRepHealingPolicy as BRepSourceHealingPolicy,
    heal_brep_model,
)
from phydrax.geometry.surface._repair import repair_surface_mesh
from phydrax.interchange._cad import (
    CadExportPolicy,
    CadImportPolicy,
    CadInterchangeError,
    CadStage,
    StagedCoedge,
)
from phydrax.interchange._iges import decode_iges_bytes, write_iges
from phydrax.interchange._step import decode_step_bytes, read_step
from phydrax.interchange._step_repair import (
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    handoff_unhealed_brep_to_surface_mesh,
    heal_cad_stage,
    recover_certified_pcurve_native,
    UnhealedBRepMeshHandoff,
)


_COORDINATES = SpatialCoordinateContract.si()
_STRICT_POLICY = CadImportPolicy(_COORDINATES)


def _industrial_policy(
    *,
    max_healing_tolerance: float = 1.0e-3,
    min_edge_length: float = 1.0e-4,
) -> CadImportPolicy:
    healing = BRepHealingPolicy.industrial_solid(
        max_healing_tolerance=max_healing_tolerance,
        min_edge_length=min_edge_length,
    )
    return CadImportPolicy(_COORDINATES, healing_policy=healing)


def _box_face_polygons(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    gap: float = 0.0,
) -> list[list[tuple[float, float, float]]]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    faces = [
        [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    if gap == 0.0:
        return faces
    normals = (
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    return [
        [(p[0] + gap * n[0], p[1] + gap * n[1], p[2] + gap * n[2]) for p in face]
        for face, n in zip(faces, normals, strict=True)
    ]


def _snum(value: float) -> str:
    text = f"{float(value):.16g}"
    if "." not in text:
        if "e" in text:
            text = text.replace("e", ".e", 1)
        elif "E" in text:
            text = text.replace("E", ".E", 1)
        else:
            text = f"{text}."
    return text


def _polyhedral_step_bytes(
    faces_pts: Sequence[Sequence[tuple[float, float, float]]],
    *,
    closed_shell: bool = True,
    reverse_outer: bool = False,
    cavity_faces_pts: Sequence[Sequence[tuple[float, float, float]]] | None = None,
) -> bytes:
    lines: list[str] = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('step-healing-fixture'),'2;1');",
        "FILE_NAME('fixture.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));",
        "ENDSEC;",
        "DATA;",
        "#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));",
        "#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');",
        "#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));",
        "#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));",
        "#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());",
    ]
    next_id = 10

    def emit(record: str) -> int:
        nonlocal next_id
        eid = next_id
        next_id += 1
        lines.append(f"#{eid}={record};")
        return eid

    def emit_shell(
        polygons: Sequence[Sequence[tuple[float, float, float]]],
        is_closed: bool,
        flip: bool,
    ) -> int:
        face_ids: list[int] = []
        for raw_pts in polygons:
            pts = [np.asarray(p, dtype=np.float64) for p in raw_pts]
            if flip:
                pts = list(reversed(pts))
            p0 = pts[0]
            e1 = pts[1] - p0
            e1 = e1 / float(np.linalg.norm(e1))
            normal = np.zeros(3, dtype=np.float64)
            for idx in range(2, len(pts)):
                cand = np.cross(e1, pts[idx] - p0)
                norm = float(np.linalg.norm(cand))
                if norm > 1.0e-12:
                    normal = cand / norm
                    break
            cp0 = emit(
                f"CARTESIAN_POINT('',({_snum(p0[0])},{_snum(p0[1])},{_snum(p0[2])}))"
            )
            dn = emit(
                f"DIRECTION('',({_snum(normal[0])},{_snum(normal[1])},{_snum(normal[2])}))"
            )
            d1 = emit(f"DIRECTION('',({_snum(e1[0])},{_snum(e1[1])},{_snum(e1[2])}))")
            ax = emit(f"AXIS2_PLACEMENT_3D('',#{cp0},#{dn},#{d1})")
            plane = emit(f"PLANE('',#{ax})")
            v_ids = [
                emit(
                    f"VERTEX_POINT('',#{emit(f'CARTESIAN_POINT(\x27\x27,({_snum(p[0])},{_snum(p[1])},{_snum(p[2])}))')})"
                )
                for p in pts
            ]
            oe_ids: list[int] = []
            count = len(pts)
            for k in range(count):
                a = pts[k]
                b = pts[(k + 1) % count]
                delta = b - a
                unit = delta / float(np.linalg.norm(delta))
                cpa = emit(
                    f"CARTESIAN_POINT('',({_snum(a[0])},{_snum(a[1])},{_snum(a[2])}))"
                )
                du = emit(
                    f"DIRECTION('',({_snum(unit[0])},{_snum(unit[1])},{_snum(unit[2])}))"
                )
                vec = emit(f"VECTOR('',#{du},1.)")
                ln = emit(f"LINE('',#{cpa},#{vec})")
                ec = emit(
                    f"EDGE_CURVE('',#{v_ids[k]},#{v_ids[(k + 1) % count]},#{ln},.T.)"
                )
                oe_ids.append(emit(f"ORIENTED_EDGE('',*,*,#{ec},.T.)"))
            el = emit(f"EDGE_LOOP('',({','.join(f'#{x}' for x in oe_ids)}))")
            fb = emit(f"FACE_OUTER_BOUND('',#{el},.T.)")
            face_ids.append(emit(f"ADVANCED_FACE('',(#{fb}),#{plane},.T.)"))
        shell_kind = "CLOSED_SHELL" if is_closed else "OPEN_SHELL"
        return emit(f"{shell_kind}('',({','.join(f'#{x}' for x in face_ids)}))")

    outer_sh = emit_shell(faces_pts, closed_shell, reverse_outer)
    if cavity_faces_pts is not None:
        inner_sh = emit_shell(cavity_faces_pts, True, False)
        solid = emit(f"BREP_WITH_VOIDS('',#{outer_sh},(#{inner_sh}))")
        emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{solid}),#1)")
    elif closed_shell:
        solid = emit(f"MANIFOLD_SOLID_BREP('',#{outer_sh})")
        emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{solid}),#1)")
    else:
        surface_model = emit(f"SHELL_BASED_SURFACE_MODEL('',(#{outer_sh}))")
        emit(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{surface_model}),#1)")
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    return "\n".join(lines).encode("ascii")


def _shifted_cylinder_step_bytes(
    *,
    angle_deg: float = 37.0,
    radius: float = 1.0,
    height: float = 2.0,
    inverted: bool = False,
) -> bytes:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    flag = ".F." if inverted else ".T."
    text = f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('shifted-cylinder'),'2;1');
FILE_NAME('shifted_cylinder.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(0.,0.,{height:.16g}));
#12=DIRECTION('',(0.,0.,1.));
#13=DIRECTION('',(1.,0.,0.));
#14=DIRECTION('',({c:.16g},{s:.16g},0.));
#15=AXIS2_PLACEMENT_3D('',#10,#12,#13);
#16=AXIS2_PLACEMENT_3D('',#10,#12,#14);
#17=AXIS2_PLACEMENT_3D('',#11,#12,#14);
#18=CYLINDRICAL_SURFACE('',#15,{radius:.16g});
#19=PLANE('',#15);
#20=PLANE('',#17);
#21=CIRCLE('',#16,{radius:.16g});
#22=CIRCLE('',#17,{radius:.16g});
#23=CARTESIAN_POINT('',({radius * c:.16g},{radius * s:.16g},0.));
#24=CARTESIAN_POINT('',({radius * c:.16g},{radius * s:.16g},{height:.16g}));
#25=VERTEX_POINT('',#23);
#26=VERTEX_POINT('',#24);
#27=EDGE_CURVE('',#25,#25,#21,.T.);
#28=EDGE_CURVE('',#26,#26,#22,.T.);
#29=ORIENTED_EDGE('',*,*,#27,.T.);
#30=ORIENTED_EDGE('',*,*,#28,.F.);
#31=ORIENTED_EDGE('',*,*,#27,.F.);
#32=ORIENTED_EDGE('',*,*,#28,.T.);
#33=EDGE_LOOP('',(#29));
#34=EDGE_LOOP('',(#30));
#35=EDGE_LOOP('',(#31));
#36=EDGE_LOOP('',(#32));
#37=FACE_OUTER_BOUND('',#33,.T.);
#38=FACE_BOUND('',#34,.T.);
#39=FACE_OUTER_BOUND('',#35,.T.);
#40=FACE_OUTER_BOUND('',#36,.T.);
#41=ADVANCED_FACE('',(#37,#38),#18,{flag});
#42=ADVANCED_FACE('',(#39),#19,{flag});
#43=ADVANCED_FACE('',(#40),#20,{flag});
#44=CLOSED_SHELL('',(#41,#42,#43));
#45=MANIFOLD_SOLID_BREP('',#44);
#46=ADVANCED_BREP_SHAPE_REPRESENTATION('',(#45),#1);
ENDSEC;
END-ISO-10303-21;
"""
    return text.encode("ascii")


def test_brep_healing_policy_defaults_and_validation() -> None:
    assert BRepSourceHealingPolicy is BRepHealingPolicy
    default = BRepHealingPolicy()
    assert default.add_missing_seams is False
    assert default.reverse_inverted_shells is False
    assert default.orient_face_senses is False
    assert default.recover_general_pcurves is False
    assert default.stitch_gapped_topology is False
    assert default.collapse_micro_edges is False
    assert default.min_edge_length == 0.0
    assert default.remove_sliver_faces is False
    assert default.normalize_periodic_seams is False
    assert default.orient_general_shells is False
    assert default.cap_missing_faces is False
    assert default.max_healing_tolerance == 0.0
    assert default.exact_only is True
    assert default.changes_geometry is False
    assert default.any_healing_enabled is False
    assert default.policy_id == BRepHealingPolicy().policy_id

    opt_in = BRepHealingPolicy(
        orient_general_shells=True,
        stitch_gapped_topology=True,
        max_healing_tolerance=1.0e-3,
    )
    assert opt_in.orient_general_shells is True
    assert opt_in.stitch_gapped_topology is True
    assert opt_in.max_healing_tolerance == 1.0e-3
    assert opt_in.changes_geometry is True
    assert opt_in.any_healing_enabled is True
    assert opt_in.exact_only is False

    with pytest.raises(TypeError, match="bool"):
        BRepHealingPolicy(stitch_gapped_topology=1)  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="nonnegative"):
        BRepHealingPolicy(max_healing_tolerance=-1.0e-4)

    with pytest.raises(ValueError, match="max_healing_tolerance"):
        BRepHealingPolicy(stitch_gapped_topology=True, max_healing_tolerance=0.0)

    with pytest.raises(ValueError, match="max_healing_tolerance"):
        BRepHealingPolicy(recover_general_pcurves=True, max_healing_tolerance=0.0)

    with pytest.raises(ValueError, match="max_healing_tolerance"):
        BRepHealingPolicy(cap_missing_faces=True, max_healing_tolerance=0.0)

    with pytest.raises(ValueError, match="min_edge_length"):
        BRepHealingPolicy(
            collapse_micro_edges=True,
            min_edge_length=2.0e-3,
            max_healing_tolerance=1.0e-3,
        )


def test_cad_import_policy_and_result_fingerprints_unchanged_without_healing() -> None:
    p_default = CadImportPolicy(_COORDINATES)
    p_none = CadImportPolicy(_COORDINATES, healing_policy=None)
    assert p_default.policy_id == p_none.policy_id

    p_heal = _industrial_policy(max_healing_tolerance=1.0e-3)
    assert p_heal.policy_id != p_default.policy_id

    one_face = _polyhedral_step_bytes(
        [_box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))[0]], closed_shell=False
    )
    res_a = decode_step_bytes(one_face, p_default, source_path="square.step")
    res_b = decode_step_bytes(
        one_face, p_none, source_path="square.step", healing_policy=None
    )
    assert res_a.healing_evidence is None
    assert res_b.healing_evidence is None
    assert res_a.result_id == res_b.result_id


def test_default_strict_step_refuses_dirty_geometries() -> None:
    gapped = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), gap=1.0e-4)
    )
    with pytest.raises(CadInterchangeError):
        decode_step_bytes(gapped, _STRICT_POLICY, source_path="gapped.step")

    shifted_cyl = _shifted_cylinder_step_bytes(angle_deg=37.0)
    with pytest.raises(CadInterchangeError):
        decode_step_bytes(shifted_cyl, _STRICT_POLICY, source_path="shifted_cyl.step")

    inverted = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), reverse_outer=True
    )
    with pytest.raises(CadInterchangeError):
        decode_step_bytes(inverted, _STRICT_POLICY, source_path="inverted.step")


def _bspline_basis(params: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    n_ctrl = int(knots.shape[0]) - degree - 1
    n_eval = int(params.shape[0])
    basis = np.zeros((n_eval, n_ctrl), dtype=np.float64)
    u_max = float(knots[-1])
    for j in range(n_ctrl):
        k0, k1 = float(knots[j]), float(knots[j + 1])
        mask = (params >= k0) & (params < k1)
        if k1 == u_max and j == n_ctrl - 1:
            mask = mask | (params == u_max)
        basis[:, j] = mask.astype(np.float64)
    for d in range(1, degree + 1):
        nxt = np.zeros((n_eval, n_ctrl), dtype=np.float64)
        for j in range(n_ctrl):
            d1 = float(knots[j + d] - knots[j])
            if d1 > 0.0:
                nxt[:, j] += ((params - float(knots[j])) / d1) * basis[:, j]
            if j + 1 < n_ctrl:
                d2 = float(knots[j + d + 1] - knots[j + 1])
                if d2 > 0.0:
                    nxt[:, j] += ((float(knots[j + d + 1]) - params) / d2) * basis[
                        :, j + 1
                    ]
        basis = nxt
    return basis


def _pcurve_surface_cases() -> list[
    tuple[str, AbstractSurfacePatch, AbstractCurve, float, float, bool, bool]
]:
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    # Helix curve on cylinder evaluated as cubic B-spline interpolation.
    t_h = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    ang_h = 0.2 + 1.2 * t_h
    pts_h = np.stack((np.cos(ang_h), np.sin(ang_h), t_h), axis=1)
    knots_5 = np.asarray((0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    ctrl_h = np.linalg.solve(_bspline_basis(t_h, knots_5, 3), pts_h)
    helix = BSplineCurve(ctrl_h, np.ones(5, dtype=np.float64), knots_5, 3)

    sphere = SpherePatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    meridian = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0)

    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    outer_eq = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.5)

    # Bicubic B-spline surface patch (z = 0.2 * u * v) + exact diagonal curve.
    u_lin = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    knots_4 = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, u_lin, indexing="ij")
    ctrl_s = np.stack((uu, vv, 0.2 * uu * vv), axis=-1)
    bspline_surf = BSplineSurfacePatch(
        ctrl_s, np.ones((4, 4), dtype=np.float64), knots_4, knots_4, 3, 3
    )
    t_d = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    pts_d = np.stack((t_d, t_d, 0.2 * t_d * t_d), axis=1)
    diag_curve = BSplineCurve(
        np.linalg.solve(_bspline_basis(t_d, knots_4, 3), pts_d),
        np.ones(4, dtype=np.float64),
        knots_4,
        3,
    )

    offset_cyl = OffsetSurface(cyl, 0.25)
    offset_ring = CircleCurve((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.25)

    return [
        ("cylinder-helix", cyl, helix, 0.0, 1.0, False, False),
        ("sphere-pole-meridian", sphere, meridian, 0.2, 0.5 * math.pi, False, True),
        ("torus-seam-crossing", torus, outer_eq, -0.4, 0.4, True, False),
        ("bspline-surface-diagonal", bspline_surf, diag_curve, 0.0, 1.0, False, False),
        ("offset-cylinder-ring", offset_cyl, offset_ring, 0.1, 1.3, False, False),
    ]


@pytest.mark.parametrize(
    ("name", "surface", "curve", "t0", "t1", "expect_seam", "expect_pole"),
    _pcurve_surface_cases(),
    ids=[case[0] for case in _pcurve_surface_cases()],
)
def test_recover_certified_pcurve_native_across_surface_families(
    name: str,
    surface: AbstractSurfacePatch,
    curve: AbstractCurve,
    t0: float,
    t1: float,
    expect_seam: bool,
    expect_pole: bool,
) -> None:
    del name
    tol = 5.0e-3
    recovered = recover_certified_pcurve_native(
        curve,
        t0,
        t1,
        surface,
        max_healing_tolerance=tol,
    )
    assert isinstance(recovered.pcurve, BSplineCurve)
    assert recovered.pcurve.ambient_dimension == 2
    assert 0.0 <= recovered.certified_max_gap <= tol
    if expect_seam:
        assert recovered.crosses_seam is True
    if expect_pole:
        assert recovered.touches_pole is True

    # Independently sample 33 points and verify lift error <= certified_max_gap + 1e-6.
    ts = np.linspace(t0, t1, 33, dtype=np.float64)
    c_pts = np.asarray(
        curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
    )
    uv_pts = np.asarray(
        recovered.pcurve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
    )
    s_pts = np.asarray(
        surface.evaluate(jnp.asarray(uv_pts, dtype=np.float64)), dtype=np.float64
    )
    sampled_gap = float(np.max(np.linalg.norm(c_pts - s_pts, axis=1)))
    assert sampled_gap <= tol + 1.0e-6


def test_recover_certified_pcurve_native_fails_closed_when_off_surface() -> None:
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    off_surface_line = LineCurve((1.05, 0.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(BRepHealingFailure) as exc_info:
        recover_certified_pcurve_native(
            off_surface_line,
            0.0,
            1.0,
            cyl,
            max_healing_tolerance=1.0e-3,
            source_entity="#99 EDGE_CURVE",
        )
    err = exc_info.value
    assert len(err.defects) == 1
    assert err.defects[0].source_entity == "#99 EDGE_CURVE"
    assert "repair_surface_mesh" in err.mesh_fallback_hint


def test_heal_gapped_vertices_and_t_junction_split_edges() -> None:
    # (a) 1e-4 gapped box heals under 1e-3 and fails closed under 1e-5 with offending #id.
    gapped = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), gap=1.0e-4)
    )
    res = decode_step_bytes(
        gapped,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="gapped.step",
    )
    assert res.report.valid is True
    assert res.model.geometry.topology.num_solids == 1
    assert res.model.geometry.topology.num_faces == 6
    ev = res.healing_evidence
    assert isinstance(ev, BRepHealingEvidence)
    assert ev.source_revision != ev.healed_revision
    assert 0.0 < ev.displacements.maximum <= 1.0e-3
    assert ev.counts.merged_vertices > 0
    assert ev.counts.stitched_edges > 0
    assert ev.counts.total >= ev.counts.merged_vertices + ev.counts.stitched_edges
    assert len(ev.entity_map) > 0
    assert ev.changes_interpretation is True

    with pytest.raises(BRepHealingFailure) as tight_exc:
        decode_step_bytes(
            gapped,
            _industrial_policy(max_healing_tolerance=1.0e-5, min_edge_length=1.0e-6),
            source_path="gapped.step",
        )
    assert len(tight_exc.value.defects) > 0
    assert any("#" in d.source_entity for d in tight_exc.value.defects)

    # (b) T-junction: top face has a midpoint vertex at (0.5, 0.0, 1.0) splitting one edge,
    # while front face has an unsplit edge (0,0,1)->(1,0,1).
    faces = _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    faces[1] = [
        (0.0, 0.0, 1.0),
        (0.5, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    res_tj = decode_step_bytes(
        _polyhedral_step_bytes(faces),
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="tjunction.step",
    )
    assert res_tj.model.geometry.topology.num_solids == 1
    assert res_tj.healing_evidence is not None
    assert res_tj.healing_evidence.displacements.maximum <= 1.0e-3


def test_heal_micro_edges_collapsed_within_tolerance() -> None:
    faces = _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    faces[0] = [
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0 - 5.0e-5, 0.0, 0.0),
    ]
    faces[2] = [
        (0.0, 0.0, 0.0),
        (1.0 - 5.0e-5, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
    ]
    res = decode_step_bytes(
        _polyhedral_step_bytes(faces),
        _industrial_policy(max_healing_tolerance=1.0e-3, min_edge_length=1.0e-4),
        source_path="micro_edge.step",
    )
    assert res.model.geometry.topology.num_solids == 1
    assert res.model.geometry.topology.num_faces == 6
    ev = res.healing_evidence
    assert ev is not None
    assert ev.counts.collapsed_micro_edges >= 1
    assert ev.displacements.maximum <= 1.0e-3


def test_heal_sliver_face_removed_and_restitched() -> None:
    sliver_faces = [
        [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0)],
        [
            (0.0, 0.0, 1.0),
            (1.0 - 5.0e-5, 0.0, 1.0),
            (1.0 - 5.0e-5, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ],
        [
            (1.0 - 5.0e-5, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (1.0 - 5.0e-5, 1.0, 1.0),
        ],
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 1.0),
            (1.0 - 5.0e-5, 0.0, 1.0),
            (0.0, 0.0, 1.0),
        ],
        [
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 1.0),
            (1.0 - 5.0e-5, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 0.0),
        ],
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 1.0, 0.0)],
        [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 1.0)],
    ]
    res = decode_step_bytes(
        _polyhedral_step_bytes(sliver_faces),
        _industrial_policy(max_healing_tolerance=1.0e-3, min_edge_length=1.0e-4),
        source_path="sliver.step",
    )
    assert res.model.geometry.topology.num_solids == 1
    assert res.model.geometry.topology.num_faces == 6
    ev = res.healing_evidence
    assert ev is not None
    assert ev.counts.removed_sliver_faces >= 1
    assert ev.displacements.maximum <= 1.0e-3


def test_heal_shifted_phase_periodic_seam_and_inverted_curved_solid() -> None:
    shifted = _shifted_cylinder_step_bytes(angle_deg=37.0, inverted=False)
    res = decode_step_bytes(
        shifted,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="shifted_cyl.step",
    )
    assert res.model.geometry.topology.num_solids == 1
    ev = res.healing_evidence
    assert ev is not None
    assert ev.counts.normalized_seams >= 1
    assert ev.counts.recovered_pcurves >= 1
    assert ev.displacements.maximum <= 1.0e-3

    inverted = _shifted_cylinder_step_bytes(angle_deg=37.0, inverted=True)
    res_inv = decode_step_bytes(
        inverted,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="inverted_cyl.step",
    )
    assert res_inv.model.geometry.topology.num_solids == 1
    assert res_inv.healing_evidence is not None
    assert res_inv.healing_evidence.counts.flipped_shells >= 1


def test_heal_nested_cavity_shells_with_nesting_parity() -> None:
    cavity_step = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
        reverse_outer=True,
        cavity_faces_pts=_box_face_polygons((0.5, 0.5, 0.5), (1.5, 1.5, 1.5)),
    )
    res = decode_step_bytes(
        cavity_step,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="nested_cavity.step",
    )
    assert res.model.geometry.solid_shells == ((0, 1),)
    assert brep_shell_volume_sign(res.model, 0) == 1
    assert brep_shell_volume_sign(res.model, 1) == -1
    assert res.healing_evidence is not None
    assert res.healing_evidence.counts.flipped_shells == 2


def test_heal_missing_cap_face_planar_and_coons_curved() -> None:
    # (a) Open 5-face box -> synthesized planar top cap.
    open_box = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))[:5],
        closed_shell=False,
    )
    res = decode_step_bytes(
        open_box,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="open_box.step",
    )
    assert res.model.geometry.topology.num_solids == 1
    assert res.model.geometry.topology.num_faces == 6
    assert res.healing_evidence is not None
    assert res.healing_evidence.counts.capped_faces == 1

    # (b) Open 5-face shell with curved B-spline saddle top loop -> Coons B-spline cap.
    stage = CadStage(1.0, None, healing_tolerance=1.0e-3)
    v000 = stage.vertex(np.asarray((0.0, 0.0, 0.0), dtype=np.float64), "v000")
    v100 = stage.vertex(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), "v100")
    v110 = stage.vertex(np.asarray((1.0, 1.0, 0.0), dtype=np.float64), "v110")
    v010 = stage.vertex(np.asarray((0.0, 1.0, 0.0), dtype=np.float64), "v010")
    v001 = stage.vertex(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), "v001")
    v101 = stage.vertex(np.asarray((1.0, 0.0, 1.2), dtype=np.float64), "v101")
    v111 = stage.vertex(np.asarray((1.0, 1.0, 1.0), dtype=np.float64), "v111")
    v011 = stage.vertex(np.asarray((0.0, 1.0, 1.2), dtype=np.float64), "v011")

    def seg(va: int, vb: int, name: str) -> int:
        pa, pb = stage.vertices[va], stage.vertices[vb]
        d = pb - pa
        length = float(np.linalg.norm(d))
        return stage.edge(
            LineCurve(pa, d / length), va, vb, name, parameter_range=(0.0, length)
        )

    eb0 = seg(v000, v100, "eb0")
    eb1 = seg(v100, v110, "eb1")
    eb2 = seg(v110, v010, "eb2")
    eb3 = seg(v010, v000, "eb3")
    ev0 = seg(v000, v001, "ev0")
    ev1 = seg(v100, v101, "ev1")
    ev2 = seg(v110, v111, "ev2")
    ev3 = seg(v010, v011, "ev3")
    et0 = seg(v001, v101, "et0")
    et1 = seg(v101, v111, "et1")
    et2 = seg(v111, v011, "et2")
    et3 = seg(v011, v001, "et3")

    def add_planar_face(
        origin: tuple[float, float, float],
        u_ax: tuple[float, float, float],
        v_ax: tuple[float, float, float],
        loop_edges: Sequence[tuple[int, int]],
        label: str,
    ) -> int:
        patch = PlanePatch(origin, u_ax, v_ax)
        coedges = [
            StagedCoedge(ei, sense, None, f"{label}:{ei}", origin="absent")
            for ei, sense in loop_edges
        ]
        return stage.face(patch, [coedges], 1, label, label, outer_known=True)

    f0 = add_planar_face(
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        ((eb3, -1), (eb2, -1), (eb1, -1), (eb0, -1)),
        "bottom",
    )
    f1 = add_planar_face(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        ((eb0, 1), (ev1, 1), (et0, -1), (ev0, -1)),
        "front",
    )
    f2 = add_planar_face(
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        ((eb1, 1), (ev2, 1), (et1, -1), (ev1, -1)),
        "right",
    )
    f3 = add_planar_face(
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        ((eb2, 1), (ev3, 1), (et2, -1), (ev2, -1)),
        "back",
    )
    f4 = add_planar_face(
        (0.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
        ((eb3, 1), (ev0, 1), (et3, -1), (ev3, -1)),
        "left",
    )
    stage.shells = [([f0, f1, f2, f3, f4], False)]
    stage.shell_orientations = {0: [1, 1, 1, 1, 1]}

    hp = BRepHealingPolicy(
        recover_general_pcurves=True,
        cap_missing_faces=True,
        orient_general_shells=True,
        max_healing_tolerance=1.0e-3,
    )
    coons_model, coons_ev, _ = heal_cad_stage(
        stage,
        hp,
        coordinate_contract=_COORDINATES,
        source_id="coons-test",
        source_format="step",
        source_digest="0" * 64,
        import_policy_id=hp.policy_id,
        tessellation=None,
    )
    assert coons_model.geometry.topology.num_solids == 1
    assert coons_model.geometry.topology.num_faces == 6
    assert coons_ev.counts.capped_faces == 1
    assert coons_ev.displacements.maximum <= 1.0e-3
    assert any(isinstance(p, BSplineSurfacePatch) for p in coons_model.patches)


def test_shattered_step_fails_closed_and_hands_off_to_surface_mesh_repair() -> None:
    shattered = _polyhedral_step_bytes(
        _box_face_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), gap=0.05)
    )
    with pytest.raises(BRepHealingFailure) as exc_info:
        decode_step_bytes(
            shattered,
            _industrial_policy(max_healing_tolerance=1.0e-3),
            source_path="shattered.step",
        )
    err = exc_info.value
    assert len(err.defects) >= 1
    assert any("#" in d.source_entity for d in err.defects)
    assert "repair_surface_mesh" in err.mesh_fallback_hint
    assert "SurfaceEnvelopeSource" in err.mesh_fallback_hint
    assert err.stage is not None

    handoff = handoff_unhealed_brep_to_surface_mesh(err.stage, tolerance=0.15)
    assert isinstance(handoff, UnhealedBRepMeshHandoff)
    assert handoff.vertices.shape[1] == 3
    assert handoff.triangles.shape[0] == 12
    assert (
        handoff.handoff_id
        == handoff_unhealed_brep_to_surface_mesh(err.stage, tolerance=0.15).handoff_id
    )

    repaired = repair_surface_mesh(
        (handoff.vertices, handoff.triangles),
        policy=handoff.recommended_repair_policy,
    )
    assert repaired.evidence.closure.boundary_edges == 0
    assert repaired.evidence.output_triangle_count >= 12


def test_iges_healing_and_strict_default_preservation() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_COORDINATES)
    with tempfile.TemporaryDirectory() as tmpdir:
        igs_path = Path(tmpdir) / "box.igs"
        write_iges(box, igs_path, policy=CadExportPolicy())
        igs_bytes = igs_path.read_bytes()

    strict_res = decode_iges_bytes(igs_bytes, _STRICT_POLICY, source_path="box.igs")
    assert strict_res.healing_evidence is None
    assert strict_res.report.valid is True

    healed_res = decode_iges_bytes(
        igs_bytes,
        _industrial_policy(max_healing_tolerance=1.0e-3),
        source_path="box.igs",
    )
    assert healed_res.report.valid is True
    assert healed_res.healing_evidence is not None
    assert healed_res.healing_evidence.displacements.maximum <= 1.0e-3
    assert healed_res.model.geometry.topology.num_faces == 6


def test_heal_brep_model_with_brep_healing_policy() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_COORDINATES)
    src_geom = box.geometry
    inverted_geom = BRepGeometry(
        vertex_points=src_geom.vertex_points,
        vertex_exact_points=src_geom.vertex_exact_points,
        vertex_roots=src_geom.vertex_roots,
        edge_endpoint_roots=src_geom.edge_endpoint_roots,
        coedge_endpoint_roots=src_geom.coedge_endpoint_roots,
        edge_vertex_gap_bounds=src_geom.edge_vertex_gap_bounds,
        edge_face_gap_bounds=src_geom.edge_face_gap_bounds,
        curves=src_geom.curves,
        edge_curves=src_geom.edge_curves,
        edge_ranges=src_geom.edge_ranges,
        edge_vertices=src_geom.edge_vertices,
        pcurves=src_geom.pcurves,
        coedge_edges=src_geom.coedge_edges,
        coedge_senses=src_geom.coedge_senses,
        face_loops=src_geom.face_loops,
        shell_faces=src_geom.shell_faces,
        shell_orientations=tuple(
            tuple(-sign for sign in row) for row in src_geom.shell_orientations
        ),
        solid_shells=src_geom.solid_shells,
        assembly_graph=src_geom.assembly_graph,
    )
    inverted_model = BRepModel(
        geometry=inverted_geom,
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        trim_domains=box.trim_domains,
    )
    assert brep_shell_volume_sign(inverted_model, 0) == -1

    healed_model, evidence = heal_brep_model(
        inverted_model, BRepHealingPolicy(orient_general_shells=True)
    )
    assert isinstance(evidence, BRepHealingEvidence)
    assert evidence.source_revision == inverted_model.source_revision
    assert evidence.healed_revision == healed_model.source_revision
    assert evidence.source_revision != evidence.healed_revision
    assert evidence.counts.flipped_shells == 1
    assert evidence.displacements.maximum == 0.0
    assert brep_shell_volume_sign(healed_model, 0) == 1


def test_real_industrial_step_files_heal_cleanly() -> None:
    corpus_env = os.environ.get("PHYDRAX_STEP_CORPUS_DIR", "").strip()
    if not corpus_env:
        pytest.skip("PHYDRAX_STEP_CORPUS_DIR is not set.")
    corpus_dir = Path(corpus_env)
    if not corpus_dir.is_dir():
        pytest.skip(f"External industrial STEP corpus directory not found: {corpus_dir}")

    step_files = sorted(
        path
        for path in corpus_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".step", ".stp"}
    )
    if not step_files:
        pytest.skip(f"No .step/.stp corpus files found in {corpus_dir}")

    policy = _industrial_policy(max_healing_tolerance=1.0e-3)
    for step_path in step_files:
        res = read_step(step_path, policy, trusted_root=corpus_dir)
        assert res.report.valid is True
        assert res.model.geometry.topology.num_solids >= 1
        assert res.healing_evidence is not None
        assert res.healing_evidence.displacements.maximum <= 1.0e-3
        if step_path.name == "nist_ftc_11_asme1_rb.stp":
            assert res.model.geometry.topology.num_solids == 1
            assert res.healing_evidence.displacements.maximum == 0.0
        elif step_path.name == "component8.step":
            with pytest.raises(CadInterchangeError):
                read_step(step_path, _STRICT_POLICY, trusted_root=corpus_dir)
            assert res.model.geometry.topology.num_solids == 1
            assert res.model.geometry.topology.num_faces == 21
            assert res.healing_evidence.counts.recovered_pcurves > 0
