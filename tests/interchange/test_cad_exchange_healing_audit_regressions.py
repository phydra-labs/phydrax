#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Regression tests for CAD interchange and B-Rep healing audit findings."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._host_io import resource_components
from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from phydrax.geometry.brep._boolean_core import PeriodicPCurve
from phydrax.geometry.brep._constructors import (
    assemble_brep_model,
    brep_box,
    brep_cylinder,
)
from phydrax.geometry.brep._measure import brep_shell_volume_sign
from phydrax.geometry.brep._model import (
    BRepGeometry,
    BRepImportReport,
    BRepModel,
    BRepSourceBindingProof,
)
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    CylinderPatch,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    TorusPatch,
)
from phydrax.geometry.brep._source_repair import BRepRepairPolicy, heal_brep_model
from phydrax.interchange._cad import (
    _gap_entity_bounds,
    CadExportPolicy,
    CadImportPolicy,
    CadInterchangeError,
    CadStage,
    certified_cad_export_tolerances,
    StagedCoedge,
)
from phydrax.interchange._cad_brep_text import (
    decode_brep_text_bytes,
    write_brep_text,
)
from phydrax.interchange._cad_io import read_cad
from phydrax.interchange._cad_placement_frame import (
    pose_deviation_bounds,
    source_frame,
)
from phydrax.interchange._dxf import decode_dxf_bytes, DxfImportError, DxfImportPolicy
from phydrax.interchange._iges import (
    decode_iges_bytes,
    read_iges,
    write_iges,
)
from phydrax.interchange._step import (
    _decode_string,
    decode_step_bytes,
    write_step,
)
from phydrax.interchange._step_repair import (
    _cap_open_boundary_loops,
    _model_to_cad_stage,
    _refit_edge_curve_to_vertices,
    BRepHealingFailure,
    heal_cad_stage,
    StepHealingPolicy,
)
from phydrax.units import METER, MILLIMETER


_SI = SpatialCoordinateContract.si()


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


def _iges_file(
    global_params: Sequence[str],
    entries: Sequence[tuple[int, int, int, str, Sequence[str]]],
) -> bytes:
    """Assemble a valid fixed-80-column IGES 5.3 file.

    Each entry is ``(entity_type, form, transform_de, label, params)``.
    """

    def fmt_line(content: str, sec: str, seq: int) -> str:
        return f"{content:<72}{sec}{seq:7d}\n"

    def fmt_p_lines(text: str, de_ptr: int, start_seq: int) -> list[str]:
        out: list[str] = []
        seq = start_seq
        pos = 0
        while pos < len(text):
            chunk = text[pos : pos + 64]
            out.append(f"{chunk:<64}{de_ptr:8d}P{seq:7d}\n")
            pos += 64
            seq += 1
        return out

    start_lines = [fmt_line("AUDIT REGRESSION TEST", "S", 1)]
    g_text = ",".join(global_params) + ";"
    global_lines: list[str] = []
    g_seq = 1
    for i in range(0, len(g_text), 72):
        global_lines.append(fmt_line(g_text[i : i + 72], "G", g_seq))
        g_seq += 1

    dir_lines: list[str] = []
    param_lines: list[str] = []
    p_seq = 1
    for idx, (etype, form, xform_de, label, params) in enumerate(entries):
        de_num = 2 * idx + 1
        p_text = ",".join([str(etype), *params]) + ";"
        p_chunk = fmt_p_lines(p_text, de_num, p_seq)
        p_count = len(p_chunk)
        line1 = (
            f"{etype:8d}{p_seq:8d}{0:8d}{0:8d}{0:8d}{0:8d}"
            f"{xform_de:8d}{0:8d}{'00000000':>8}D{de_num:7d}\n"
        )
        line2 = (
            f"{etype:8d}{0:8d}{0:8d}{p_count:8d}{form:8d}"
            f"{'':8}{'':8}{label[:8]:>8}{0:8d}D{de_num + 1:7d}\n"
        )
        dir_lines.extend((line1, line2))
        param_lines.extend(p_chunk)
        p_seq += p_count

    term = (
        f"S{len(start_lines):7d}G{len(global_lines):7d}"
        f"D{len(dir_lines):7d}P{len(param_lines):7d}"
        f"{'':40}T{1:7d}\n"
    )
    return "".join([*start_lines, *global_lines, *dir_lines, *param_lines, term]).encode(
        "ascii"
    )


def _iges_globals(unit_flag: int = 6, unit_name: str = "1HM") -> list[str]:
    return [
        "1H,",
        "1H;",
        "5Haudit",
        "9Haudit.igs",
        "7Hphydrax",
        "3H1.0",
        "32",
        "38",
        "6",
        "308",
        "15",
        "5Haudit",
        "1.0",
        str(unit_flag),
        unit_name,
        "1",
        "0.0",
        "15H20260101.000000",
        "1.0E-7",
        "100.0",
        "5Haudit",
        "6Hphydra",
        "11",
        "0",
        "15H20260101.000000",
    ]


def _shifted_cylinder_step(angle_deg: float = 37.0) -> bytes:
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('shifted-cyl'),'2;1');
FILE_NAME('cyl.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(0.,0.,2.));
#12=DIRECTION('',(0.,0.,1.));
#13=DIRECTION('',(1.,0.,0.));
#14=DIRECTION('',({c:.16g},{s:.16g},0.));
#15=AXIS2_PLACEMENT_3D('',#10,#12,#13);
#16=AXIS2_PLACEMENT_3D('',#10,#12,#14);
#17=AXIS2_PLACEMENT_3D('',#11,#12,#14);
#18=CYLINDRICAL_SURFACE('',#15,1.);
#19=PLANE('',#15);
#20=PLANE('',#17);
#21=CIRCLE('',#16,1.);
#22=CIRCLE('',#17,1.);
#23=CARTESIAN_POINT('',({c:.16g},{s:.16g},0.));
#24=CARTESIAN_POINT('',({c:.16g},{s:.16g},2.));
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
#41=ADVANCED_FACE('',(#37,#38),#18,.T.);
#42=ADVANCED_FACE('',(#39),#19,.T.);
#43=ADVANCED_FACE('',(#40),#20,.T.);
#44=CLOSED_SHELL('',(#41,#42,#43));
#45=MANIFOLD_SOLID_BREP('',#44);
#46=ADVANCED_BREP_SHAPE_REPRESENTATION('',(#45),#1);
ENDSEC;
END-ISO-10303-21;
""".encode("ascii")


def _gapped_box_step(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    gap: float,
) -> bytes:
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
    normals = (
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    shifted = [
        [(p[0] + gap * n[0], p[1] + gap * n[1], p[2] + gap * n[2]) for p in face]
        for face, n in zip(faces, normals, strict=True)
    ]
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('gapped'),'2;1');",
        "FILE_NAME('gapped.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));",
        "ENDSEC;",
        "DATA;",
        "#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));",
        "#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');",
        "#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));",
        "#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));",
        "#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());",
    ]
    nid = 10

    def emit(rec: str) -> int:
        nonlocal nid
        eid = nid
        nid += 1
        lines.append(f"#{eid}={rec};")
        return eid

    face_ids: list[int] = []
    for raw_pts in shifted:
        pts = [np.asarray(p, dtype=np.float64) for p in raw_pts]
        p0 = pts[0]
        e1 = (pts[1] - p0) / float(np.linalg.norm(pts[1] - p0))
        normal = np.cross(e1, pts[2] - p0)
        normal = normal / float(np.linalg.norm(normal))
        cp0 = emit(f"CARTESIAN_POINT('',({_snum(p0[0])},{_snum(p0[1])},{_snum(p0[2])}))")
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
        for k in range(4):
            a, b = pts[k], pts[(k + 1) % 4]
            unit = (b - a) / float(np.linalg.norm(b - a))
            cpa = emit(f"CARTESIAN_POINT('',({_snum(a[0])},{_snum(a[1])},{_snum(a[2])}))")
            du = emit(
                f"DIRECTION('',({_snum(unit[0])},{_snum(unit[1])},{_snum(unit[2])}))"
            )
            ln = emit(f"LINE('',#{cpa},#{emit(f'VECTOR(\x27\x27,#{du},1.)')})")
            ec = emit(f"EDGE_CURVE('',#{v_ids[k]},#{v_ids[(k + 1) % 4]},#{ln},.T.)")
            oe_ids.append(emit(f"ORIENTED_EDGE('',*,*,#{ec},.T.)"))
        el = emit(f"EDGE_LOOP('',({','.join(f'#{x}' for x in oe_ids)}))")
        fb = emit(f"FACE_OUTER_BOUND('',#{el},.T.)")
        face_ids.append(emit(f"ADVANCED_FACE('',(#{fb}),#{plane},.T.)"))
    sh = emit(f"CLOSED_SHELL('',({','.join(f'#{x}' for x in face_ids)}))")
    solid = emit(f"MANIFOLD_SOLID_BREP('',#{sh})")
    emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{solid}),#1)")
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    return "\n".join(lines).encode("ascii")


# ------------------------------------------------------------ Audit A 1.1


def test_audit_a11_gap_entity_bounds_refuses_tampered_bspline_pcurve_and_healed_export_succeeds(
    tmp_path: Path,
) -> None:
    # (a) Tampered BSplineCurve p-curve claiming 0.0 gap MUST be refused by _gap_entity_bounds.
    plane = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    c0 = LineCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    c1 = LineCurve((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    c2 = LineCurve((1.0, 1.0, 0.0), (-1.0, 0.0, 0.0))
    c3 = LineCurve((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
    # Bowed 2D BSpline p-curve matches endpoints (0,0) and (1,0) but bows out by y = -0.2!
    bad_pc0 = BSplineCurve(
        np.asarray(((0.0, 0.0), (0.5, -0.4), (1.0, 0.0)), dtype=np.float64),
        np.ones(3, dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    pc1 = LineCurve((1.0, 0.0), (0.0, 1.0))
    pc2 = LineCurve((1.0, 1.0), (-1.0, 0.0))
    pc3 = LineCurve((0.0, 1.0), (0.0, -1.0))
    geom = BRepGeometry(
        vertex_points=pts,
        curves=(c0, c1, c2, c3),
        edge_curves=(0, 1, 2, 3),
        edge_ranges=np.asarray(((0.0, 1.0),) * 4, dtype=np.float64),
        edge_vertices=((0, 1), (1, 2), (2, 3), (3, 0)),
        pcurves=(bad_pc0, pc1, pc2, pc3),
        coedge_edges=(0, 1, 2, 3),
        coedge_senses=(1, 1, 1, 1),
        face_loops=(((0, 1, 2, 3),),),
        shell_faces=((0,),),
        shell_orientations=((1,),),
        solid_shells=(),
        edge_face_gap_bounds=(0.0, 0.0, 0.0, 0.0),
    )
    bounds = np.asarray((((0.0, -0.5), (1.0, 1.0)),), dtype=np.float64)
    orient = np.asarray((1.0,), dtype=np.float64)
    report = BRepImportReport(
        source_id="tampered",
        source_digest="0" * 64,
        source_format="step",
        coordinate_contract=_SI,
        import_policy_id="0" * 64,
        num_solids=0,
        num_faces=1,
        num_edges=4,
        num_vertices=4,
        converted_surface_count=0,
        curve_surface_tolerance=1.0e-3,
        curve_surface_scale=1.0,
    )
    from phydrax.geometry.brep._model import _brep_model_source_revision

    rev = _brep_model_source_revision(
        geom, (plane,), bounds, orient, (None,), ("face",), _SI, report
    )
    tampered_model = BRepModel(
        geometry=geom,
        patches=(plane,),
        parameter_bounds=bounds,
        orientation=orient,
        trim_domains=(None,),
        physical_tags=("face",),
        coordinate_contract=_SI,
        report=report,
        binding_proof=BRepSourceBindingProof(rev),
    )
    with pytest.raises(ValueError, match="does not cover its recomputed source gap"):
        _gap_entity_bounds(tampered_model)

    # (b) Healed shifted cylinder with native BSpline p-curve verifies cleanly on both
    # import tolerance audit AND STEP export certification!
    heal_policy = CadImportPolicy(
        _SI,
        healing_policy=StepHealingPolicy.industrial_solid(max_healing_tolerance=1.0e-3),
    )
    healed = decode_step_bytes(
        _shifted_cylinder_step(37.0), heal_policy, source_path="shifted.step"
    )
    assert healed.model.geometry.topology.num_solids == 1
    assert any(isinstance(pc, BSplineCurve) for pc in healed.model.geometry.pcurves)
    tols = certified_cad_export_tolerances(healed.model)
    assert tols.uncertainty <= 1.0e-3
    out_step = tmp_path / "healed_cyl.step"
    write_step(healed.model, out_step, policy=CadExportPolicy())
    assert out_step.exists()


# --------------------------------------------------- Audit A 1.2 & B 2.10


def test_audit_a12_b210_opposing_curved_arcs_refused_from_stitching() -> None:
    """Two opposing semicircles sharing endpoints MUST NOT be stitched with 0 gap."""
    stage = CadStage(2.0, None, healing_tolerance=1.0e-3)
    v0 = stage.vertex(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), "#10 VERTEX_POINT")
    v1 = stage.vertex(np.asarray((-1.0, 0.0, 0.0), dtype=np.float64), "#11 VERTEX_POINT")
    v2 = stage.vertex(np.asarray((1.0, 0.0, 1.0), dtype=np.float64), "#12 VERTEX_POINT")
    v3 = stage.vertex(np.asarray((-1.0, 0.0, 1.0), dtype=np.float64), "#13 VERTEX_POINT")
    circ_bot = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    circ_top = CircleCurve((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    # Two opposing bottom semicircles [0, pi] (y>=0) and [pi, 2*pi] (y<=0) sharing v0, v1.
    e_bot_a = stage.edge(
        circ_bot, v0, v1, "#20 EDGE_CURVE", parameter_range=(0.0, math.pi)
    )
    e_bot_b = stage.edge(
        circ_bot, v1, v0, "#21 EDGE_CURVE", parameter_range=(math.pi, 2.0 * math.pi)
    )
    e_top_a = stage.edge(
        circ_top, v2, v3, "#22 EDGE_CURVE", parameter_range=(0.0, math.pi)
    )
    e_top_b = stage.edge(
        circ_top, v3, v2, "#23 EDGE_CURVE", parameter_range=(math.pi, 2.0 * math.pi)
    )
    e_side0 = stage.edge(
        LineCurve((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        v0,
        v2,
        "#24 EDGE_CURVE",
        parameter_range=(0.0, 1.0),
    )
    e_side1 = stage.edge(
        LineCurve((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        v1,
        v3,
        "#25 EDGE_CURVE",
        parameter_range=(0.0, 1.0),
    )
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    # Open half-cylinder lateral face + opposite half-cylinder lateral face (no caps,
    # so e_bot_a and e_bot_b are singly used open arcs with matching endpoints (v0, v1)!).
    f0 = stage.face(
        cyl,
        [
            [
                StagedCoedge(
                    e_bot_a, 1, LineCurve((0.0, 0.0), (1.0, 0.0)), "#30", origin="file"
                ),
                StagedCoedge(
                    e_side1,
                    1,
                    LineCurve((math.pi, 0.0), (0.0, 1.0)),
                    "#31",
                    origin="file",
                ),
                StagedCoedge(
                    e_top_a, -1, LineCurve((0.0, 1.0), (1.0, 0.0)), "#32", origin="file"
                ),
                StagedCoedge(
                    e_side0, -1, LineCurve((0.0, 0.0), (0.0, 1.0)), "#33", origin="file"
                ),
            ]
        ],
        1,
        "lateral_a",
        "#40 ADVANCED_FACE",
        outer_known=True,
    )
    f1 = stage.face(
        cyl,
        [
            [
                StagedCoedge(
                    e_bot_b, 1, LineCurve((0.0, 0.0), (1.0, 0.0)), "#34", origin="file"
                ),
                StagedCoedge(
                    e_side0,
                    1,
                    LineCurve((2.0 * math.pi, 0.0), (0.0, 1.0)),
                    "#35",
                    origin="file",
                ),
                StagedCoedge(
                    e_top_b, -1, LineCurve((0.0, 1.0), (1.0, 0.0)), "#36", origin="file"
                ),
                StagedCoedge(
                    e_side1,
                    -1,
                    LineCurve((math.pi, 0.0), (0.0, 1.0)),
                    "#37",
                    origin="file",
                ),
            ]
        ],
        1,
        "lateral_b",
        "#41 ADVANCED_FACE",
        outer_known=True,
    )
    stage.shells = [([f0, f1], False)]
    stage.shell_orientations = {0: [1, 1]}
    hp = StepHealingPolicy(
        stitch_gapped_topology=True,
        cap_missing_faces=False,
        max_healing_tolerance=1.0e-3,
    )
    with pytest.raises(BRepHealingFailure):
        heal_cad_stage(
            stage,
            hp,
            coordinate_contract=_SI,
            source_id="opposing-arcs",
            source_format="step",
            source_digest="0" * 64,
            import_policy_id=hp.policy_id,
            tessellation=None,
        )


# --------------------------------------------------- Audit A 1.3 & B 2.11


def test_audit_a13_b211_two_edge_planar_curved_lens_not_deleted_as_sliver() -> None:
    """A 2-edge planar circular disk cap (bounded by 2 semicircles) MUST NOT be deleted."""
    stage = CadStage(2.0, None, healing_tolerance=1.0e-3)
    v0 = stage.vertex(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), "#10")
    v1 = stage.vertex(np.asarray((-1.0, 0.0, 0.0), dtype=np.float64), "#11")
    v2 = stage.vertex(np.asarray((1.0, 0.0, 1.0), dtype=np.float64), "#12")
    v3 = stage.vertex(np.asarray((-1.0, 0.0, 1.0), dtype=np.float64), "#13")
    circ_bot = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    circ_top = CircleCurve((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    e_ba = stage.edge(circ_bot, v0, v1, "#20", parameter_range=(0.0, math.pi))
    e_bb = stage.edge(circ_bot, v1, v0, "#21", parameter_range=(math.pi, 2.0 * math.pi))
    e_ta = stage.edge(circ_top, v2, v3, "#22", parameter_range=(0.0, math.pi))
    e_tb = stage.edge(circ_top, v3, v2, "#23", parameter_range=(math.pi, 2.0 * math.pi))
    e_s0 = stage.edge(
        LineCurve((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        v0,
        v2,
        "#24",
        parameter_range=(0.0, 1.0),
    )
    e_s1 = stage.edge(
        LineCurve((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        v1,
        v3,
        "#25",
        parameter_range=(0.0, 1.0),
    )
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    plane_bot = PlanePatch((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    plane_top = PlanePatch((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    pc_circ_top = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), 1.0)
    pc_circ_bot = CircleCurve((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), 1.0)
    f0 = stage.face(
        cyl,
        [
            [
                StagedCoedge(
                    e_ba, 1, LineCurve((0.0, 0.0), (1.0, 0.0)), "#30", origin="file"
                ),
                StagedCoedge(
                    e_s1, 1, LineCurve((math.pi, 0.0), (0.0, 1.0)), "#31", origin="file"
                ),
                StagedCoedge(
                    e_ta, -1, LineCurve((0.0, 1.0), (1.0, 0.0)), "#32", origin="file"
                ),
                StagedCoedge(
                    e_s0, -1, LineCurve((0.0, 0.0), (0.0, 1.0)), "#33", origin="file"
                ),
            ]
        ],
        1,
        "lat_a",
        "#40",
        outer_known=True,
    )
    f1 = stage.face(
        cyl,
        [
            [
                StagedCoedge(
                    e_bb, 1, LineCurve((0.0, 0.0), (1.0, 0.0)), "#34", origin="file"
                ),
                StagedCoedge(
                    e_s0,
                    1,
                    LineCurve((2.0 * math.pi, 0.0), (0.0, 1.0)),
                    "#35",
                    origin="file",
                ),
                StagedCoedge(
                    e_tb, -1, LineCurve((0.0, 1.0), (1.0, 0.0)), "#36", origin="file"
                ),
                StagedCoedge(
                    e_s1, -1, LineCurve((math.pi, 0.0), (0.0, 1.0)), "#37", origin="file"
                ),
            ]
        ],
        1,
        "lat_b",
        "#41",
        outer_known=True,
    )
    f_bot = stage.face(
        plane_bot,
        [
            [
                StagedCoedge(e_bb, -1, pc_circ_bot, "#38", origin="file"),
                StagedCoedge(e_ba, -1, pc_circ_bot, "#39", origin="file"),
            ]
        ],
        1,
        "bot_disk",
        "#42",
        outer_known=True,
    )
    f_top = stage.face(
        plane_top,
        [
            [
                StagedCoedge(e_ta, 1, pc_circ_top, "#3a", origin="file"),
                StagedCoedge(e_tb, 1, pc_circ_top, "#3b", origin="file"),
            ]
        ],
        1,
        "top_disk",
        "#43",
        outer_known=True,
    )
    stage.shells = [([f0, f1, f_bot, f_top], True)]
    stage.shell_orientations = {0: [1, 1, 1, 1]}
    stage.solids = [[0]]

    hp = StepHealingPolicy(
        remove_sliver_faces=True,
        stitch_gapped_topology=True,
        max_healing_tolerance=1.0e-3,
    )
    model, ev, _ = heal_cad_stage(
        stage,
        hp,
        coordinate_contract=_SI,
        source_id="two-edge-disk",
        source_format="step",
        source_digest="0" * 64,
        import_policy_id=hp.policy_id,
        tessellation=None,
    )
    assert model.geometry.topology.num_faces == 4
    assert ev.removed_sliver_faces == 0
    assert model.geometry.topology.num_solids == 1


# ------------------------------------------------------------ Audit A 1.4


def test_audit_a14_refit_arc_no_complementary_flip_and_unshelled_cap_preserves_shells() -> (
    None
):
    circle = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    # Tiny arc [0.1, 0.1004] whose snapped endpoints swap order -> MUST fail closed,
    # NEVER add +2*pi to produce the complementary ~2*pi arc!
    p0_swapped = np.asarray(
        circle.evaluate(jnp.asarray(0.1005, dtype=np.float64)), dtype=np.float64
    )
    p1_swapped = np.asarray(
        circle.evaluate(jnp.asarray(0.0999, dtype=np.float64)), dtype=np.float64
    )
    with pytest.raises(BRepHealingFailure, match="arc flip"):
        _refit_edge_curve_to_vertices(
            circle,
            0.1,
            0.1004,
            p0_swapped,
            p1_swapped,
            max_tolerance=1.0e-2,
            source_entity="#77 EDGE_CURVE",
        )

    # Unshelled open-loop cap MUST NOT wipe pre-existing shells.
    box1 = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    hp = StepHealingPolicy(cap_missing_faces=True, max_healing_tolerance=1.0e-3)
    stage = _model_to_cad_stage(box1, hp)
    assert len(stage.shells) == 1
    # Add a separate 5-face open box at x in [3, 4] as unshelled faces.
    box2 = brep_box((3.0, 0.0, 0.0), (4.0, 1.0, 1.0), coordinate_contract=_SI)
    stage2 = _model_to_cad_stage(box2, hp)
    v_off = len(stage.vertices)
    c_off = len(stage.curves)
    e_off = len(stage.edge_curves)
    for v in stage2.vertices:
        stage.vertex(v, "v2")
    stage.curves.extend(stage2.curves)
    stage.edge_curves.extend(ci + c_off if ci >= 0 else -1 for ci in stage2.edge_curves)
    stage.edge_ranges.extend(stage2.edge_ranges)
    stage.edge_vertices.extend((a + v_off, b + v_off) for a, b in stage2.edge_vertices)
    for face in stage2.faces[:5]:
        loops = [
            [
                StagedCoedge(
                    co.edge + e_off, co.sense, co.pcurve, co.label, origin=co.origin
                )
                for co in lp
            ]
            for lp in face.loops
        ]
        stage.face(
            face.patch, loops, face.orientation, face.tag, face.label, outer_known=True
        )
    capped, _ = _cap_open_boundary_loops(stage, hp, [])
    assert capped == 1
    assert len(stage.shells) == 2
    assert len(stage.shells[0][0]) == 6
    assert len(stage.shells[1][0]) == 6


# ------------------------------------------------------------ Audit A 1.5


def test_audit_a15_no_large_scale_tolerance_escalation_and_small_part_healing() -> None:
    # Large-scale 1e5 m box with 5e-4 m gap MUST fail closed under max_healing_tolerance=1e-4
    # (must NOT escalate to relative_geometric_tolerance * 1e5 = 1e-3).
    huge_gapped = _gapped_box_step((0.0, 0.0, 0.0), (1.0e5, 1.0e5, 1.0e5), gap=5.0e-4)
    tight_policy = CadImportPolicy(
        _SI,
        healing_policy=StepHealingPolicy.industrial_solid(
            max_healing_tolerance=1.0e-4, min_edge_length=1.0e-5
        ),
    )
    with pytest.raises(BRepHealingFailure):
        decode_step_bytes(huge_gapped, tight_policy, source_path="huge.step")

    # Small-scale 0.01 m box with 1e-5 m gap heals cleanly under max_healing_tolerance=5e-4.
    tiny_gapped = _gapped_box_step((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), gap=1.0e-5)
    small_policy = CadImportPolicy(
        _SI,
        healing_policy=StepHealingPolicy.industrial_solid(
            max_healing_tolerance=5.0e-4, min_edge_length=1.0e-5
        ),
    )
    res_tiny = decode_step_bytes(tiny_gapped, small_policy, source_path="tiny.step")
    assert res_tiny.model.geometry.topology.num_solids == 1
    assert res_tiny.healing_evidence is not None
    assert res_tiny.healing_evidence.max_displacement <= 5.0e-4


# ------------------------------------------------------------ Audit A 1.6


def test_audit_a16_refuses_non_manifold_and_self_intersecting_shells() -> None:
    # (a) Non-manifold shell: 3 planar faces sharing one edge (0,0,0)->(1,0,0).
    stage = CadStage(1.0, None, healing_tolerance=1.0e-3)
    v0 = stage.vertex(np.asarray((0.0, 0.0, 0.0), dtype=np.float64), "#10")
    v1 = stage.vertex(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), "#11")
    v2 = stage.vertex(np.asarray((0.0, 1.0, 0.0), dtype=np.float64), "#12")
    v3 = stage.vertex(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), "#13")
    v4 = stage.vertex(np.asarray((0.0, -1.0, 0.0), dtype=np.float64), "#14")

    def seg(va: int, vb: int, name: str) -> int:
        pa, pb = stage.vertices[va], stage.vertices[vb]
        d = pb - pa
        length = float(np.linalg.norm(d))
        return stage.edge(
            LineCurve(pa, d / length), va, vb, name, parameter_range=(0.0, length)
        )

    e01 = seg(v0, v1, "#20")
    e12 = seg(v1, v2, "#21")
    e20 = seg(v2, v0, "#22")
    e13 = seg(v1, v3, "#23")
    e30 = seg(v3, v0, "#24")
    e14 = seg(v1, v4, "#25")
    e40 = seg(v4, v0, "#26")
    f0 = stage.face(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        [
            [
                StagedCoedge(e01, 1, None, "#30", origin="absent"),
                StagedCoedge(e12, 1, None, "#31", origin="absent"),
                StagedCoedge(e20, 1, None, "#32", origin="absent"),
            ]
        ],
        1,
        "f0",
        "#40",
        outer_known=True,
    )
    f1 = stage.face(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        [
            [
                StagedCoedge(e01, 1, None, "#33", origin="absent"),
                StagedCoedge(e13, 1, None, "#34", origin="absent"),
                StagedCoedge(e30, 1, None, "#35", origin="absent"),
            ]
        ],
        1,
        "f1",
        "#41",
        outer_known=True,
    )
    f2 = stage.face(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        [
            [
                StagedCoedge(e01, 1, None, "#36", origin="absent"),
                StagedCoedge(e14, 1, None, "#37", origin="absent"),
                StagedCoedge(e40, 1, None, "#38", origin="absent"),
            ]
        ],
        1,
        "f2",
        "#42",
        outer_known=True,
    )
    stage.shells = [([f0, f1, f2], False)]
    stage.shell_orientations = {0: [1, 1, 1]}
    hp_orient = StepHealingPolicy(orient_general_shells=True)
    with pytest.raises(BRepHealingFailure, match="non-manifold"):
        heal_cad_stage(
            stage,
            hp_orient,
            coordinate_contract=_SI,
            source_id="non-manifold",
            source_format="step",
            source_digest="0" * 64,
            import_policy_id=hp_orient.policy_id,
            tessellation=None,
        )

    # (b) Two strictly crossing planar squares -> refused as self-intersecting.
    stage_x = CadStage(1.0, None, healing_tolerance=1.0e-3)
    p_a = [
        stage_x.vertex(np.asarray(pt, dtype=np.float64), f"#a{i}")
        for i, pt in enumerate(
            ((0.0, 0.0, 0.5), (1.0, 0.0, 0.5), (1.0, 1.0, 0.5), (0.0, 1.0, 0.5))
        )
    ]
    p_b = [
        stage_x.vertex(np.asarray(pt, dtype=np.float64), f"#b{i}")
        for i, pt in enumerate(
            ((0.5, 0.0, 0.0), (0.5, 1.0, 0.0), (0.5, 1.0, 1.0), (0.5, 0.0, 1.0))
        )
    ]

    def add_quad(
        vs: list[int],
        patch: PlanePatch,
        label: str,
    ) -> int:
        coedges: list[StagedCoedge] = []
        for k in range(4):
            va, vb = vs[k], vs[(k + 1) % 4]
            pa, pb = stage_x.vertices[va], stage_x.vertices[vb]
            d = pb - pa
            length = float(np.linalg.norm(d))
            ei = stage_x.edge(
                LineCurve(pa, d / length),
                va,
                vb,
                f"{label}:e{k}",
                parameter_range=(0.0, length),
            )
            coedges.append(StagedCoedge(ei, 1, None, f"{label}:c{k}", origin="absent"))
        return stage_x.face(patch, [coedges], 1, label, label, outer_known=True)

    fa = add_quad(
        p_a, PlanePatch((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), "#50"
    )
    fb = add_quad(
        p_b, PlanePatch((0.5, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), "#51"
    )
    stage_x.shells = [([fa, fb], False)]
    stage_x.shell_orientations = {0: [1, 1]}
    with pytest.raises(BRepHealingFailure, match="Self-intersecting"):
        heal_cad_stage(
            stage_x,
            hp_orient,
            coordinate_contract=_SI,
            source_id="self-intersect",
            source_format="step",
            source_digest="0" * 64,
            import_policy_id=hp_orient.policy_id,
            tessellation=None,
        )


# ------------------------------------------------------------ Audit A 1.7


def test_audit_a17_heal_brep_model_noop_open_shell_and_occurrence_scale() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    # Default policy performs zero modifications and returns exact same model/revision.
    unchanged, ev_noop = heal_brep_model(box, BRepRepairPolicy())
    assert unchanged is box
    assert ev_noop.source_revision == box.source_revision
    assert ev_noop.healed_revision == box.source_revision
    assert ev_noop.max_displacement == 0.0

    # Open shell preserves closed=False in _model_to_cad_stage.
    geom = box.geometry
    open_coedges = [co for fi in range(5) for lp in geom.face_loops[fi] for co in lp]
    used_edges = sorted({geom.coedge_edges[co] for co in open_coedges})
    edge_map = {old: new for new, old in enumerate(used_edges)}
    co_map = {old: new for new, old in enumerate(open_coedges)}
    open_geom = BRepGeometry(
        vertex_points=geom.vertex_points,
        curves=geom.curves,
        edge_curves=tuple(geom.edge_curves[e] for e in used_edges),
        edge_ranges=np.asarray(geom.edge_ranges, dtype=np.float64)[used_edges],
        edge_vertices=tuple(geom.edge_vertices[e] for e in used_edges),
        pcurves=tuple(geom.pcurves[co] for co in open_coedges),
        coedge_edges=tuple(edge_map[geom.coedge_edges[co]] for co in open_coedges),
        coedge_senses=tuple(geom.coedge_senses[co] for co in open_coedges),
        face_loops=tuple(
            tuple(tuple(co_map[co] for co in lp) for lp in geom.face_loops[fi])
            for fi in range(5)
        ),
        shell_faces=((0, 1, 2, 3, 4),),
        shell_orientations=((1, 1, 1, 1, 1),),
        solid_shells=(),
    )
    open_model = assemble_brep_model(
        open_geom,
        box.patches[:5],
        np.asarray(box.parameter_bounds, dtype=np.float64)[:5],
        np.asarray(box.orientation, dtype=np.float64)[:5],
        box.physical_tags[:5],
        coordinate_contract=_SI,
        source_id="open-box",
    )
    stage_open = _model_to_cad_stage(open_model, StepHealingPolicy())
    assert stage_open.shells == [([0, 1, 2, 3, 4], False)]

    # 100x scaled occurrence tightens local tolerance and scales reported displacement.
    scale_100 = BRepAffinePlacement(
        (
            (Fraction(100), Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(100), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(100), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
        )
    )
    scaled_graph = BRepAssemblyGraph(
        solid_count=1,
        definitions=(),
        roots=(BRepAssemblyUse("scaled", scale_100, solid_index=0),),
    )
    scaled_geom = BRepGeometry(
        vertex_points=geom.vertex_points,
        curves=geom.curves,
        edge_curves=geom.edge_curves,
        edge_ranges=geom.edge_ranges,
        edge_vertices=geom.edge_vertices,
        pcurves=geom.pcurves,
        coedge_edges=geom.coedge_edges,
        coedge_senses=geom.coedge_senses,
        face_loops=geom.face_loops,
        shell_faces=geom.shell_faces,
        shell_orientations=tuple(
            tuple(-s for s in row) for row in geom.shell_orientations
        ),
        solid_shells=geom.solid_shells,
        assembly_graph=scaled_graph,
    )
    scaled_model = assemble_brep_model(
        scaled_geom,
        box.patches,
        box.parameter_bounds,
        box.orientation,
        box.physical_tags,
        coordinate_contract=_SI,
        source_id="scaled-box",
    )
    healed_scaled, ev_scaled = heal_brep_model(
        scaled_model, BRepRepairPolicy(orient_general_shells=True)
    )
    assert ev_scaled.flipped_shells == 1
    assert brep_shell_volume_sign(healed_scaled, 0) == 1


# ---------------------------------------------- Audit A 2.1, 2.2 & B 2.14


def test_audit_a21_a22_b214_coverage_compaction_provenance_and_step_graph_refusal() -> (
    None
):
    # (a) Healed gapped box preserves full CadCoverage p-curve origin counts == num_coedges
    # and maps surviving compacted vertex provenance to real STEP #ids.
    gapped = _gapped_box_step((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), gap=1.0e-4)
    heal_policy = CadImportPolicy(
        _SI,
        healing_policy=StepHealingPolicy.industrial_solid(max_healing_tolerance=1.0e-3),
    )
    res = decode_step_bytes(gapped, heal_policy, source_path="gapped.step")
    cov = res.coverage
    assert cov.pcurves_from_file + cov.pcurves_recovered + cov.pcurves_absent == len(
        res.model.geometry.coedge_edges
    )
    assert cov.pcurves_from_file + cov.pcurves_recovered > 0
    assert res.healing_evidence is not None
    v_prov = dict(res.provenance)
    for vi in range(res.model.geometry.topology.num_vertices):
        assert "#" in v_prov[f"vertex:{vi}"]
    # Metadata entity IDs align with surviving healed model entities.
    assert res.entity_metadata is not None
    valid_entities = {
        *res.model.solid_ids,
        *res.model.face_ids,
        *res.model.edge_ids,
        *res.model.vertex_ids,
    }
    assert all(row.entity in valid_entities for row in res.entity_metadata.rows)

    # (b) STEP dangling reference refusal preserves "#N ENTITY_TYPE" and omits dangling target from chain.
    dangling = b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('dangling'),'2;1');
FILE_NAME('d.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#10=VERTEX_POINT('',#999);
ENDSEC;
END-ISO-10303-21;
"""
    with pytest.raises(CadInterchangeError) as exc_info:
        decode_step_bytes(dangling, CadImportPolicy(_SI), source_path="dangling.step")
    ref = exc_info.value.refusal
    assert ref.reason == "dangling-reference"
    assert ref.entity == "#999"
    assert any("VERTEX_POINT" in item for item in ref.chain)
    assert "#999" not in ref.chain


# ------------------------------------------------------------ Audit A 2.3


def test_audit_a23_read_cad_brep_honors_healing_policy(tmp_path: Path) -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    src = box.geometry
    inv_geom = BRepGeometry(
        vertex_points=src.vertex_points,
        curves=src.curves,
        edge_curves=src.edge_curves,
        edge_ranges=src.edge_ranges,
        edge_vertices=src.edge_vertices,
        pcurves=src.pcurves,
        coedge_edges=src.coedge_edges,
        coedge_senses=src.coedge_senses,
        face_loops=src.face_loops,
        shell_faces=src.shell_faces,
        shell_orientations=tuple(
            tuple(-s for s in row) for row in src.shell_orientations
        ),
        solid_shells=src.solid_shells,
    )
    inv_model = assemble_brep_model(
        inv_geom,
        box.patches,
        box.parameter_bounds,
        box.orientation,
        box.physical_tags,
        coordinate_contract=_SI,
        source_id="inv-brep",
    )
    brep_path = tmp_path / "inverted.brep"
    write_brep_text(inv_model, brep_path, policy=CadExportPolicy())

    strict = read_cad(
        brep_path,
        CadImportPolicy(_SI),
        trusted_root=tmp_path,
        source_length_unit=METER,
    )
    assert strict.healing_evidence is None
    assert brep_shell_volume_sign(strict.model, 0) == -1

    heal_pol = CadImportPolicy(
        _SI, healing_policy=StepHealingPolicy(orient_general_shells=True)
    )
    healed = read_cad(
        brep_path,
        heal_pol,
        trusted_root=tmp_path,
        source_length_unit=METER,
    )
    assert healed.healing_evidence is not None
    assert healed.healing_evidence.flipped_shells == 1
    assert brep_shell_volume_sign(healed.model, 0) == 1


# ---------------------------------------------- Audit A 3.1, 4.1, 4.2


def test_audit_a31_a41_a42_iges_dag_bomb_offset_chain_and_hollerith_validation() -> None:
    # (a) 40-level binary DAG of Type 102 composite curves MUST fail closed fast with "limit".
    dag_entries: list[tuple[int, int, int, str, Sequence[str]]] = [
        (110, 0, 0, "LEAF", ("0.", "0.", "0.", "1.", "0.", "0.")),
    ]
    for level in range(1, 41):
        child_de = 2 * (level - 1) + 1
        dag_entries.append((102, 0, 0, f"C{level}", ("2", str(child_de), str(child_de))))
    # Wrap top composite curve in a trimmed planar surface so composite admission runs.
    top_de = 2 * 40 + 1
    dag_entries.append(
        (108, 0, 0, "PL", ("0.", "0.", "1.", "0.", "0", "0.", "0.", "0.", "1."))
    )
    plane_de = 2 * 41 + 1
    dag_entries.append(
        (142, 0, 0, "COB", ("0", str(plane_de), str(top_de), str(top_de), "1"))
    )
    cob_de = 2 * 42 + 1
    dag_entries.append((144, 0, 0, "TRIM", (str(plane_de), "1", "0", str(cob_de))))
    dag_bytes = _iges_file(_iges_globals(), dag_entries)
    t0 = time.perf_counter()
    with pytest.raises(CadInterchangeError) as dag_exc:
        decode_iges_bytes(dag_bytes, CadImportPolicy(_SI), source_path="dag.igs")
    assert (time.perf_counter() - t0) < 5.0
    assert dag_exc.value.refusal.reason == "limit"

    # (b) Deep chain of Type 140 OffsetSurface MUST raise CadInterchangeError (not RecursionError).
    chain_len = 600
    off_entries: list[tuple[int, int, int, str, Sequence[str]]] = [
        (108, 0, 0, "BASE", ("0.", "0.", "1.", "0.", "0", "0.", "0.", "0.", "1.")),
    ]
    for i in range(1, chain_len):
        prev_de = 2 * (i - 1) + 1
        off_entries.append((140, 0, 0, f"O{i}", ("0.", "0.", "1.", "0.01", str(prev_de))))
    top_off = 2 * (chain_len - 1) + 1
    off_entries.append((110, 0, 0, "L1", ("0.", "0.", "0.", "1.", "0.", "0.")))
    l_de = 2 * chain_len + 1
    off_entries.append((142, 0, 0, "COB", ("0", str(top_off), str(l_de), str(l_de), "1")))
    cob2 = 2 * (chain_len + 1) + 1
    off_entries.append((144, 0, 0, "TRIM", (str(top_off), "1", "0", str(cob2))))
    off_bytes = _iges_file(_iges_globals(), off_entries)
    with pytest.raises(CadInterchangeError) as off_exc:
        decode_iges_bytes(off_bytes, CadImportPolicy(_SI), source_path="offset_chain.igs")
    assert off_exc.value.refusal.reason == "limit"

    # (c) Unquoted non-Hollerith unit token in Global section MUST NOT be accepted as Hollerith.
    bad_globals = _iges_globals()
    bad_globals[14] = "METERS"  # Missing nH Hollerith prefix!
    bad_iges = _iges_file(
        bad_globals,
        [(110, 0, 0, "L", ("0.", "0.", "0.", "1.", "0.", "0."))],
    )
    with pytest.raises(CadInterchangeError):
        decode_iges_bytes(bad_iges, CadImportPolicy(_SI), source_path="bad_hollerith.igs")


# ------------------------------------------------------------ Audit A 4.3


def test_audit_a43_host_io_no_tilde_escape_and_cad_io_depth_cap(tmp_path: Path) -> None:
    # Relative path starting with ~ MUST NOT expand to user's home directory.
    _, comps = resource_components("~victim/secret.step", tmp_path, 32)
    assert comps == ("~victim", "secret.step")

    # Deep path exceeding _MAX_CAD_RESOURCE_DEPTH (32) beneath trusted_root MUST be refused.
    deep = tmp_path
    for i in range(35):
        deep = deep / f"d{i}"
    deep.mkdir(parents=True)
    target = deep / "part.brep"
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    write_brep_text(box, target, policy=CadExportPolicy())
    with pytest.raises(OverflowError, match="depth"):
        read_cad(
            target,
            CadImportPolicy(_SI),
            trusted_root=tmp_path,
            source_length_unit=METER,
        )


# ----------------------------------------------------- Audit B 8.1 & 8.2


def test_audit_b81_b82_iges_standalone_solid_and_trimmed_surface_transforms(
    tmp_path: Path,
) -> None:
    # (a) B 8.1: Standalone IGES Type 186 solid with a Type 124 translation (5, 0, 0).
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    box_igs_path = tmp_path / "box.igs"
    write_iges(box, box_igs_path, policy=CadExportPolicy())
    raw_igs = box_igs_path.read_text(encoding="ascii")
    lines = raw_igs.splitlines(keepends=True)
    s_lines = [ln for ln in lines if ln[72] == "S"]
    g_lines = [ln for ln in lines if ln[72] == "G"]
    d_lines = [ln for ln in lines if ln[72] == "D"]
    p_lines = [ln for ln in lines if ln[72] == "P"]

    # Append a Type 124 translation matrix (tx=5, ty=0, tz=0) and attach it to the Type 186 DE.
    xform_de = len(d_lines) + 1
    xform_p_seq = len(p_lines) + 1
    p_text = "124,1.,0.,0.,5.,0.,1.,0.,0.,0.,0.,1.,0.;"
    xform_p = f"{p_text:<64}{xform_de:8d}P{xform_p_seq:7d}\n"
    xform_d1 = (
        f"{124:8d}{xform_p_seq:8d}{0:8d}{0:8d}{0:8d}{0:8d}"
        f"{0:8d}{0:8d}{'00000000':>8}D{xform_de:7d}\n"
    )
    xform_d2 = (
        f"{124:8d}{0:8d}{0:8d}{1:8d}{0:8d}"
        f"{'':8}{'':8}{'XFORM':>8}{0:8d}D{xform_de + 1:7d}\n"
    )
    patched_d: list[str] = []
    for idx in range(0, len(d_lines), 2):
        d1, d2 = d_lines[idx], d_lines[idx + 1]
        if int(d1[0:8]) == 186:
            d1 = d1[:48] + f"{xform_de:8d}" + d1[56:]
        patched_d.extend((d1, d2))
    patched_d.extend((xform_d1, xform_d2))
    p_lines.append(xform_p)
    term = (
        f"S{len(s_lines):7d}G{len(g_lines):7d}"
        f"D{len(patched_d):7d}P{len(p_lines):7d}"
        f"{'':40}T{1:7d}\n"
    )
    shifted_igs = "".join([*s_lines, *g_lines, *patched_d, *p_lines, term]).encode(
        "ascii"
    )
    res_solid = decode_iges_bytes(
        shifted_igs, CadImportPolicy(_SI), source_path="solid_xform.igs"
    )
    occ = next(res_solid.model.geometry.iter_occurrences())
    assert occ.placement.matrix[0][3] == Fraction(5)
    assert occ.placement.matrix[1][3] == Fraction(0)
    assert occ.placement.matrix[2][3] == Fraction(0)

    # (b) B 8.2: Standalone IGES Type 144 trimmed planar surface carrying a Type 124 transform (0, 3, 0).
    entries: list[tuple[int, int, int, str, Sequence[str]]] = [
        # DE 1: Type 124 translation (0, 3, 0)
        (
            124,
            0,
            0,
            "XFORM",
            ("1.", "0.", "0.", "0.", "0.", "1.", "0.", "3.", "0.", "0.", "1.", "0."),
        ),
        # DE 3: Bounded plane on z=0 (Type 128 degree 1x1 square [0,1]x[0,1])
        (
            128,
            0,
            0,
            "SURF",
            (
                "1",
                "1",
                "1",
                "1",
                "0",
                "0",
                "1",
                "0",
                "0",
                "0.",
                "0.",
                "1.",
                "1.",
                "0.",
                "0.",
                "1.",
                "1.",
                "1.",
                "1.",
                "1.",
                "1.",
                "0.",
                "0.",
                "0.",
                "1.",
                "0.",
                "0.",
                "0.",
                "1.",
                "0.",
                "1.",
                "1.",
                "0.",
                "0.",
                "1.",
                "0.",
                "1.",
            ),
        ),
        # DE 5..11: 4 UV boundary lines
        (110, 0, 0, "UV0", ("0.", "0.", "0.", "1.", "0.", "0.")),
        (110, 0, 0, "UV1", ("1.", "0.", "0.", "1.", "1.", "0.")),
        (110, 0, 0, "UV2", ("1.", "1.", "0.", "0.", "1.", "0.")),
        (110, 0, 0, "UV3", ("0.", "1.", "0.", "0.", "0.", "0.")),
        # DE 13: Composite UV loop
        (102, 0, 0, "UVLOOP", ("4", "5", "7", "9", "11")),
        # DE 15: Curve on parametric surface (142)
        (142, 0, 0, "COB", ("0", "3", "13", "13", "2")),
        # DE 17: Trimmed surface (144) WITH transform DE 1 on its own DE!
        (144, 0, 1, "TRIM", ("3", "1", "0", "15")),
    ]
    trim_igs = _iges_file(_iges_globals(), entries)
    trim_path = tmp_path / "trimmed_xform.igs"
    trim_path.write_bytes(trim_igs)
    res_trim = read_iges(trim_path, CadImportPolicy(_SI), trusted_root=tmp_path)
    t_verts = np.asarray(res_trim.model.geometry.vertex_points, dtype=np.float64)
    assert np.allclose(np.min(t_verts, axis=0), (0.0, 3.0, 0.0), atol=1.0e-12)
    assert np.allclose(np.max(t_verts, axis=0), (1.0, 4.0, 0.0), atol=1.0e-12)


# ------------------------------------------------------------ Audit B 8.3


def test_audit_b83_step_millimetre_translation_records_nonzero_deviation() -> None:
    # 1.0 mm -> m is Fraction(1, 1000), which is NOT exact in binary64!
    # source_frame with translation_scale=Fraction(1, 1000) MUST record nonzero translation_deviation.
    matrix, envelope = source_frame(
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
        "test",
        translation_scale=Fraction(1, 1000),
    )
    assert envelope[0, 0, 3] < envelope[1, 0, 3]
    _, trans_dev = pose_deviation_bounds(matrix, envelope)
    assert trans_dev > 0.0
    assert float(matrix[0, 3]) == pytest.approx(1.0e-3)


# ------------------------------------------------------------ Audit B 8.4


def test_audit_b84_step_placed_shell_based_surface_model_refused() -> None:
    # A STEP file that places a SHELL_BASED_SURFACE_MODEL via MAPPED_ITEM / non-identity
    # placement MUST be refused rather than silently dropping the placement.
    placed_sheet = b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('placed-sheet'),'2;1');
FILE_NAME('sheet.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(1.,0.,0.));
#12=CARTESIAN_POINT('',(1.,1.,0.));
#13=CARTESIAN_POINT('',(0.,1.,0.));
#14=DIRECTION('',(0.,0.,1.));
#15=DIRECTION('',(1.,0.,0.));
#16=DIRECTION('',(0.,1.,0.));
#17=DIRECTION('',(-1.,0.,0.));
#18=DIRECTION('',(0.,-1.,0.));
#19=AXIS2_PLACEMENT_3D('',#10,#14,#15);
#20=PLANE('',#19);
#21=VERTEX_POINT('',#10);
#22=VERTEX_POINT('',#11);
#23=VERTEX_POINT('',#12);
#24=VERTEX_POINT('',#13);
#25=LINE('',#10,#29);
#26=LINE('',#11,#30);
#27=LINE('',#12,#31);
#28=LINE('',#13,#32);
#29=VECTOR('',#15,1.);
#30=VECTOR('',#16,1.);
#31=VECTOR('',#17,1.);
#32=VECTOR('',#18,1.);
#33=EDGE_CURVE('',#21,#22,#25,.T.);
#34=EDGE_CURVE('',#22,#23,#26,.T.);
#35=EDGE_CURVE('',#23,#24,#27,.T.);
#36=EDGE_CURVE('',#24,#21,#28,.T.);
#37=ORIENTED_EDGE('',*,*,#33,.T.);
#38=ORIENTED_EDGE('',*,*,#34,.T.);
#39=ORIENTED_EDGE('',*,*,#35,.T.);
#40=ORIENTED_EDGE('',*,*,#36,.T.);
#41=EDGE_LOOP('',(#37,#38,#39,#40));
#42=FACE_OUTER_BOUND('',#41,.T.);
#43=ADVANCED_FACE('',(#42),#20,.T.);
#44=OPEN_SHELL('',(#43));
#45=SHELL_BASED_SURFACE_MODEL('',(#44));
#46=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('sheet',(#45),#1);
#47=CARTESIAN_POINT('',(10.,0.,0.));
#48=AXIS2_PLACEMENT_3D('',#47,#14,#15);
#49=REPRESENTATION_MAP(#19,#46);
#50=MAPPED_ITEM('',#49,#48);
#51=SHAPE_REPRESENTATION('asm',(#50),#1);
ENDSEC;
END-ISO-10303-21;
"""
    with pytest.raises(CadInterchangeError) as exc_info:
        decode_step_bytes(
            placed_sheet, CadImportPolicy(_SI), source_path="placed_sheet.step"
        )
    assert exc_info.value.refusal.reason == "unsupported-entity"


# --------------------------------------------------- Audit B 8.5 & 8.10


def test_audit_b85_b810_writers_refuse_unreachable_defs_and_loose_entities(
    tmp_path: Path,
) -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    src = box.geometry
    # (a) B 8.5: Unreachable assembly definition refused by STEP and IGES writers.
    identity = BRepAffinePlacement.identity()
    graph = BRepAssemblyGraph(
        solid_count=1,
        definitions=(
            BRepAssemblyDefinition(
                "dead_def",
                (BRepAssemblyUse("u_dead", identity, solid_index=0),),
            ),
        ),
        roots=(BRepAssemblyUse("root", identity, solid_index=0),),
    )
    geom_dead = BRepGeometry(
        vertex_points=src.vertex_points,
        curves=src.curves,
        edge_curves=src.edge_curves,
        edge_ranges=src.edge_ranges,
        edge_vertices=src.edge_vertices,
        pcurves=src.pcurves,
        coedge_edges=src.coedge_edges,
        coedge_senses=src.coedge_senses,
        face_loops=src.face_loops,
        shell_faces=src.shell_faces,
        shell_orientations=src.shell_orientations,
        solid_shells=src.solid_shells,
        assembly_graph=graph,
    )
    model_dead = assemble_brep_model(
        geom_dead,
        box.patches,
        box.parameter_bounds,
        box.orientation,
        box.physical_tags,
        coordinate_contract=_SI,
        source_id="dead-def",
    )
    with pytest.raises(CadInterchangeError):
        write_step(model_dead, tmp_path / "dead.step", policy=CadExportPolicy())
    with pytest.raises(CadInterchangeError):
        write_iges(model_dead, tmp_path / "dead.igs", policy=CadExportPolicy())

    # (b) B 8.10: Loose datum vertex outside any face boundary refused by STEP and IGES writers.
    pts_loose = np.vstack(
        (np.asarray(src.vertex_points, dtype=np.float64), np.asarray([[5.0, 5.0, 5.0]]))
    )
    geom_loose = BRepGeometry(
        vertex_points=pts_loose,
        curves=src.curves,
        edge_curves=src.edge_curves,
        edge_ranges=src.edge_ranges,
        edge_vertices=src.edge_vertices,
        pcurves=src.pcurves,
        coedge_edges=src.coedge_edges,
        coedge_senses=src.coedge_senses,
        face_loops=src.face_loops,
        shell_faces=src.shell_faces,
        shell_orientations=src.shell_orientations,
        solid_shells=src.solid_shells,
    )
    model_loose = assemble_brep_model(
        geom_loose,
        box.patches,
        box.parameter_bounds,
        box.orientation,
        box.physical_tags,
        coordinate_contract=_SI,
        source_id="loose-vertex",
    )
    with pytest.raises(CadInterchangeError):
        write_step(model_loose, tmp_path / "loose.step", policy=CadExportPolicy())
    with pytest.raises(CadInterchangeError):
        write_iges(model_loose, tmp_path / "loose.igs", policy=CadExportPolicy())


# -------------------------------------------- Audit B 8.6, 8.18, 8.19


def test_audit_b86_b818_b819_brep_text_torus_exterior_tshapes_and_open_flag(
    tmp_path: Path,
) -> None:
    # (a) B 8.6: 1-vertex torus enclosing a small box cavity ranks the torus FIRST as exterior
    # (even though the torus has 1 vertex -> vertex bbox diagonal 0 < cavity bbox diagonal)!
    two_pi = 2.0 * math.pi
    st_tc = CadStage(12.0, None)
    tv0 = st_tc.vertex(np.asarray((6.0, 0.0, 0.0), dtype=np.float64), "tv0")
    torus_patch = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 4.0, 2.0
    )
    c_maj = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 6.0)
    c_min = CircleCurve((4.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0)
    e_maj = st_tc.edge(c_maj, tv0, tv0, "e_maj", parameter_range=(0.0, two_pi))
    e_min = st_tc.edge(c_min, tv0, tv0, "e_min", parameter_range=(0.0, two_pi))
    st_tc.native_phase(e_maj, torus_patch, 0, rational=Fraction(0))
    st_tc.native_phase(e_min, torus_patch, 1, rational=Fraction(0))
    f_torus = st_tc.face(
        torus_patch,
        [
            [
                StagedCoedge(
                    e_maj, 1, LineCurve((0.0, 0.0), (1.0, 0.0)), "tc0", origin="file"
                ),
                StagedCoedge(
                    e_min,
                    1,
                    PeriodicPCurve(
                        LineCurve((0.0, 0.0), (0.0, 1.0)), torus_patch, (1, 0)
                    ),
                    "tc1",
                    origin="file",
                ),
                StagedCoedge(
                    e_maj,
                    -1,
                    PeriodicPCurve(
                        LineCurve((0.0, 0.0), (1.0, 0.0)), torus_patch, (0, 1)
                    ),
                    "tc2",
                    origin="file",
                ),
                StagedCoedge(
                    e_min, -1, LineCurve((0.0, 0.0), (0.0, 1.0)), "tc3", origin="file"
                ),
            ]
        ],
        1,
        "torus",
        "torus",
        outer_known=True,
    )
    cavity = brep_box((3.8, -0.2, -0.2), (4.2, 0.2, 0.2), coordinate_contract=_SI)
    cg = cavity.geometry
    v_off = len(st_tc.vertices)
    for pt in np.asarray(cg.vertex_points, dtype=np.float64):
        st_tc.vertex(pt, "cv")
    cav_edge_map: dict[int, int] = {}
    for ei, ci in enumerate(cg.edge_curves):
        t0_c, t1_c = float(cg.edge_ranges[ei, 0]), float(cg.edge_ranges[ei, 1])
        va_c, vb_c = cg.edge_vertices[ei]
        cav_edge_map[ei] = st_tc.edge(
            cg.curves[ci],
            va_c + v_off,
            vb_c + v_off,
            f"ce{ei}",
            parameter_range=(t0_c, t1_c),
        )
    cav_faces: list[int] = []
    for fi, loops in enumerate(cg.face_loops):
        st_loops = [
            [
                StagedCoedge(
                    cav_edge_map[cg.coedge_edges[co]],
                    cg.coedge_senses[co],
                    cg.pcurves[co],
                    f"cc{co}",
                    origin="file",
                )
                for co in lp
            ]
            for lp in loops
        ]
        cav_faces.append(
            st_tc.face(
                cavity.patches[fi],
                st_loops,
                int(cavity.orientation[fi]),
                f"cf{fi}",
                f"cf{fi}",
                outer_known=True,
            )
        )
    st_tc.shells = [([f_torus], True), (cav_faces, True)]
    st_tc.shell_orientations = {0: [1], 1: [-1] * len(cav_faces)}
    st_tc.solids = [[0, 1]]
    combined = st_tc.publish(
        coordinate_contract=_SI,
        source_id="torus-with-cavity",
        source_format="brep",
        source_digest="0" * 64,
        import_policy_id="0" * 64,
        tessellation=None,
    )
    combined_brep_path = tmp_path / "torus_cavity.brep"
    write_brep_text(combined, combined_brep_path, policy=CadExportPolicy())
    reimported = decode_brep_text_bytes(
        combined_brep_path.read_bytes(),
        CadImportPolicy(_SI),
        source_length_unit=METER,
        source_path="torus_cavity.brep",
    )
    outer_sh = reimported.model.geometry.solid_shells[0][0]
    assert len(reimported.model.geometry.shell_faces[outer_sh]) == 1

    # (b) B 8.19: Open shell writes closed bit 0 (`0101000`), closed shell writes `0101100`.
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    closed_path = tmp_path / "closed_box.brep"
    write_brep_text(box, closed_path, policy=CadExportPolicy())
    closed_text = closed_path.read_text(encoding="ascii")
    assert "\nSh\n\n\n0101100\n" in closed_text

    # Build a 5-face open shell model and verify closed bit is 0 (`0101000`).
    bg = box.geometry
    open_coedges = [co for fi in range(5) for lp in bg.face_loops[fi] for co in lp]
    used_edges = sorted({bg.coedge_edges[co] for co in open_coedges})
    e_map = {old: new for new, old in enumerate(used_edges)}
    c_map = {old: new for new, old in enumerate(open_coedges)}
    open_geom = BRepGeometry(
        vertex_points=bg.vertex_points,
        curves=bg.curves,
        edge_curves=tuple(bg.edge_curves[e] for e in used_edges),
        edge_ranges=np.asarray(bg.edge_ranges, dtype=np.float64)[used_edges],
        edge_vertices=tuple(bg.edge_vertices[e] for e in used_edges),
        pcurves=tuple(bg.pcurves[co] for co in open_coedges),
        coedge_edges=tuple(e_map[bg.coedge_edges[co]] for co in open_coedges),
        coedge_senses=tuple(bg.coedge_senses[co] for co in open_coedges),
        face_loops=tuple(
            tuple(tuple(c_map[co] for co in lp) for lp in bg.face_loops[fi])
            for fi in range(5)
        ),
        shell_faces=((0, 1, 2, 3, 4),),
        shell_orientations=((1, 1, 1, 1, 1),),
        solid_shells=(),
    )
    open_model = assemble_brep_model(
        open_geom,
        box.patches[:5],
        np.asarray(box.parameter_bounds, dtype=np.float64)[:5],
        np.asarray(box.orientation, dtype=np.float64)[:5],
        box.physical_tags[:5],
        coordinate_contract=_SI,
        source_id="open-shell",
    )
    open_path = tmp_path / "open_box.brep"
    write_brep_text(open_model, open_path, policy=CadExportPolicy())
    open_text = open_path.read_text(encoding="ascii")
    assert "\nSh\n\n\n0101000\n" in open_text

    # (c) B 8.18: TShapes# in export path-normalization loss matches final emitted TShapes count.
    cyl = brep_cylinder(
        1.0,
        1.0,
        base_center=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        coordinate_contract=_SI,
    )
    cyl_path = tmp_path / "cyl.brep"
    export_res = write_brep_text(cyl, cyl_path, policy=CadExportPolicy())
    emitted = cyl_path.read_text(encoding="ascii")
    tshapes_line = next(ln for ln in emitted.splitlines() if ln.startswith("TShapes "))
    total_tshapes = int(tshapes_line.split()[1])
    for loss in export_res.report.losses:
        for idx_str in re.findall(r"TShapes#(\d+)", loss.rationale):
            assert 1 <= int(idx_str) <= total_tshapes


# ------------------------------------------------------------ Audit B 8.7


def test_audit_b87_writers_refuse_inexact_binary64_spline_control_banks(
    tmp_path: Path,
) -> None:
    knots = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    exact_knots = (
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(1),
        Fraction(1),
        Fraction(1),
    )
    ctrl = np.zeros((3, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            ctrl[i, j] = (0.5 * i, 0.5 * j, 0.0)
    ctrl[1, 1, 2] = 1.0
    exact_ctrl_good = tuple(
        tuple(
            (
                Fraction(i, 2),
                Fraction(j, 2),
                Fraction(1) if (i, j) == (1, 1) else Fraction(0),
            )
            for j in range(3)
        )
        for i in range(3)
    )
    exact_ctrl_bad = tuple(
        tuple(
            (
                Fraction(i, 2),
                Fraction(j, 2),
                (Fraction(1) + Fraction(1, 1 << 60)) if (i, j) == (1, 1) else Fraction(0),
            )
            for j in range(3)
        )
        for i in range(3)
    )
    exact_w = tuple(tuple(Fraction(1) for _ in range(3)) for _ in range(3))

    def make_spline_face_model(
        exact_ctrl: tuple[tuple[tuple[Fraction, Fraction, Fraction], ...], ...],
        source_id: str,
    ) -> BRepModel:
        patch = BSplineSurfacePatch(
            ctrl,
            np.ones((3, 3), dtype=np.float64),
            knots,
            knots,
            2,
            2,
            exact_control_points=exact_ctrl,
            exact_weights=exact_w,
            exact_u_knots=exact_knots,
            exact_v_knots=exact_knots,
        )
        pts = np.asarray(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
            dtype=np.float64,
        )
        c0 = LineCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        c1 = LineCurve((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        c2 = LineCurve((1.0, 1.0, 0.0), (-1.0, 0.0, 0.0))
        c3 = LineCurve((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
        pc0 = LineCurve((0.0, 0.0), (1.0, 0.0))
        pc1 = LineCurve((1.0, 0.0), (0.0, 1.0))
        pc2 = LineCurve((1.0, 1.0), (-1.0, 0.0))
        pc3 = LineCurve((0.0, 1.0), (0.0, -1.0))
        geom = BRepGeometry(
            vertex_points=pts,
            curves=(c0, c1, c2, c3),
            edge_curves=(0, 1, 2, 3),
            edge_ranges=np.asarray(((0.0, 1.0),) * 4, dtype=np.float64),
            edge_vertices=((0, 1), (1, 2), (2, 3), (3, 0)),
            pcurves=(pc0, pc1, pc2, pc3),
            coedge_edges=(0, 1, 2, 3),
            coedge_senses=(1, 1, 1, 1),
            face_loops=(((0, 1, 2, 3),),),
            shell_faces=((0,),),
            shell_orientations=((1,),),
            solid_shells=(),
        )
        return assemble_brep_model(
            geom,
            (patch,),
            np.asarray((((0.0, 0.0), (1.0, 1.0)),), dtype=np.float64),
            np.asarray((1.0,), dtype=np.float64),
            ("spline",),
            coordinate_contract=_SI,
            source_id=source_id,
        )

    good_model = make_spline_face_model(exact_ctrl_good, "exact-b64")
    bad_model = make_spline_face_model(exact_ctrl_bad, "non-b64")

    write_step(good_model, tmp_path / "good.step", policy=CadExportPolicy())
    write_iges(good_model, tmp_path / "good.igs", policy=CadExportPolicy())
    write_brep_text(good_model, tmp_path / "good.brep", policy=CadExportPolicy())

    for writer, ext in (
        (write_step, "bad.step"),
        (write_iges, "bad.igs"),
        (write_brep_text, "bad.brep"),
    ):
        with pytest.raises(CadInterchangeError) as exc_info:
            writer(bad_model, tmp_path / ext, policy=CadExportPolicy())
        assert exc_info.value.refusal.reason == "inexact-export"


# ------------------------------------------- Audit B 8.8, 8.9 & 8.14


def test_audit_b88_b89_b814_iges_tabulated_cylinder_and_revolution_spline_knots(
    tmp_path: Path,
) -> None:
    # (a) B 8.8 & B 8.9: IGES Type 122 tabulated cylinder in mm with non-zero-start circular
    # arc directrix starting at (0, 1000, 0) (theta = pi/2) -> lx=0, ly=1000, lz=2000 gives
    # extrusion direction (0, 0, 2) m (NOT (-1, 1, 2) m from evaluating at t=0!), and
    # dimensionless v stays in [0, 1] without mm scaling!
    entries: list[tuple[int, int, int, str, Sequence[str]]] = [
        # DE 1: Type 100 circular arc in z=0, radius 1000 mm, from (0, 1000) to (-1000, 0)
        (100, 0, 0, "ARC", ("0.", "0.", "0.", "0.", "1000.", "-1000.", "0.")),
        # DE 3: Type 122 tabulated cylinder: directrix DE 1, endpoint (0, 1000, 2000) mm
        (122, 0, 0, "TABCYL", ("1", "0.", "1000.", "2000.")),
        # DE 5..11: UV boundary lines on [pi/2, pi] x [0, 1]
        (
            110,
            0,
            0,
            "UV0",
            (f"{0.5 * math.pi:.17g}", "0.", "0.", f"{math.pi:.17g}", "0.", "0."),
        ),
        (
            110,
            0,
            0,
            "UV1",
            (f"{math.pi:.17g}", "0.", "0.", f"{math.pi:.17g}", "1.", "0."),
        ),
        (
            110,
            0,
            0,
            "UV2",
            (f"{math.pi:.17g}", "1.", "0.", f"{0.5 * math.pi:.17g}", "1.", "0."),
        ),
        (
            110,
            0,
            0,
            "UV3",
            (f"{0.5 * math.pi:.17g}", "1.", "0.", f"{0.5 * math.pi:.17g}", "0.", "0."),
        ),
        # DE 13: UV composite loop
        (102, 0, 0, "UVLP", ("4", "5", "7", "9", "11")),
        # DE 15: 3D boundary curves (BOT -> S1 -> TOP -> S0)
        (100, 0, 0, "BOT", ("0.", "0.", "0.", "0.", "1000.", "-1000.", "0.")),
        (110, 0, 0, "S1", ("-1000.", "0.", "0.", "-1000.", "0.", "2000.")),
        # DE 19: 180-deg rotation about X at z=2000 so CCW arc (-1000,0)->(0,-1000) maps
        # to (-1000, 0, 2000) -> (0, 1000, 2000) matching the continuous loop direction!
        (
            124,
            0,
            0,
            "TOPX",
            ("1.", "0.", "0.", "0.", "0.", "-1.", "0.", "0.", "0.", "0.", "-1.", "2000."),
        ),
        # DE 21: TOP arc with transform DE 19
        (100, 0, 19, "TOP", ("0.", "0.", "0.", "-1000.", "0.", "0.", "-1000.")),
        # DE 23: S0 vertical return
        (110, 0, 0, "S0", ("0.", "1000.", "2000.", "0.", "1000.", "0.")),
        # DE 25: 3D composite loop
        (102, 0, 0, "M3DLP", ("4", "15", "17", "21", "23")),
        # DE 27: 142 curve on surface
        (142, 0, 0, "COB", ("0", "3", "13", "25", "1")),
        # DE 29: 144 trimmed surface
        (144, 0, 0, "TRIM", ("3", "1", "0", "27")),
    ]
    # Use mm units (flag=2, 2HMM).
    mm_globals = _iges_globals(unit_flag=2, unit_name="2HMM")
    igs_bytes = _iges_file(mm_globals, entries)
    tabcyl_policy = CadImportPolicy(
        _SI,
        healing_policy=StepHealingPolicy(
            recover_general_pcurves=True, max_healing_tolerance=1.0e-5
        ),
    )
    res = decode_iges_bytes(igs_bytes, tabcyl_policy, source_path="tabcyl_mm.igs")
    verts = np.asarray(res.model.geometry.vertex_points, dtype=np.float64)
    # Must span z in [0, 2] m (NOT [0, 0.002] m) and stay on unit cylinder radius 1 m!
    assert np.min(verts[:, 2]) == pytest.approx(0.0, abs=1.0e-9)
    assert np.max(verts[:, 2]) == pytest.approx(2.0, abs=1.0e-9)
    radii = np.hypot(verts[:, 0], verts[:, 1])
    assert np.allclose(radii, 1.0, atol=1.0e-9)

    # (b) B 8.14: RevolutionSurface with BSplineCurve generatrix on [2.0, 3.0] exports
    # valid IGES without shifting spline p-curves out of the generatrix knot span [2.0, 3.0]!
    two_pi = 2.0 * math.pi
    st_rev = CadStage(2.0, None)
    gen = BSplineCurve(
        np.asarray(((1.0, 0.0, 0.0), (1.2, 0.0, 0.5), (1.0, 0.0, 1.0)), dtype=np.float64),
        np.ones(3, dtype=np.float64),
        np.asarray((2.0, 2.0, 2.0, 3.0, 3.0, 3.0), dtype=np.float64),
        2,
    )
    rev = RevolutionSurface(gen, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    rv0 = st_rev.vertex(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), "rv0")
    rv1 = st_rev.vertex(np.asarray((1.0, 0.0, 1.0), dtype=np.float64), "rv1")
    re0 = st_rev.edge(
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),
        rv0,
        rv0,
        "re0",
        parameter_range=(0.0, two_pi),
    )
    re1 = st_rev.edge(gen, rv0, rv1, "re1", parameter_range=(2.0, 3.0))
    re2 = st_rev.edge(
        CircleCurve((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),
        rv1,
        rv1,
        "re2",
        parameter_range=(0.0, two_pi),
    )
    st_rev.native_phase(re0, rev, 0, rational=Fraction(0))
    st_rev.native_phase(re2, rev, 0, rational=Fraction(0))
    st_rev.face(
        rev,
        [
            [
                StagedCoedge(
                    re0, 1, LineCurve((0.0, 2.0), (1.0, 0.0)), "rc0", origin="file"
                ),
                StagedCoedge(
                    re1,
                    1,
                    PeriodicPCurve(LineCurve((0.0, 0.0), (0.0, 1.0)), rev, (1, 0)),
                    "rc1",
                    origin="file",
                ),
                StagedCoedge(
                    re2, -1, LineCurve((0.0, 3.0), (1.0, 0.0)), "rc2", origin="file"
                ),
                StagedCoedge(
                    re1, -1, LineCurve((0.0, 0.0), (0.0, 1.0)), "rc3", origin="file"
                ),
            ]
        ],
        1,
        "rev_spline",
        "rev_spline",
        outer_known=True,
    )
    st_rev.shells = [([0], False)]
    st_rev.shell_orientations = {0: [1]}
    rev_model = st_rev.publish(
        coordinate_contract=_SI,
        source_id="rev-spline",
        source_format="iges",
        source_digest="0" * 64,
        import_policy_id="0" * 64,
        tessellation=None,
    )
    rev_igs_path = tmp_path / "rev_spline.igs"
    write_iges(rev_model, rev_igs_path, policy=CadExportPolicy())
    re_rev = decode_iges_bytes(
        rev_igs_path.read_bytes(), CadImportPolicy(_SI), source_path="rev_spline.igs"
    )
    re_bounds = np.asarray(re_rev.model.parameter_bounds, dtype=np.float64)[0]
    assert re_bounds[0, 1] == pytest.approx(2.0, abs=1.0e-9)
    assert re_bounds[1, 1] == pytest.approx(3.0, abs=1.0e-9)


# --------------------------------------------------- Audit B 8.11 & 8.12


def test_audit_b811_b812_dxf_general_ellipse_reversal_and_paperspace_separation() -> None:
    # (a) B 8.11: 30-degree rotated ellipse wedge produces identical region independent of order.
    theta = math.radians(30.0)
    mx, my = 2.0 * math.cos(theta), 2.0 * math.sin(theta)
    ratio = 0.5
    p_start = (mx, my)
    p_end = (-ratio * my, ratio * mx)
    ellipse_ent = (
        f"0\nELLIPSE\n10\n0\n20\n0\n11\n{mx:.17g}\n21\n{my:.17g}\n"
        f"40\n{ratio}\n41\n0\n42\n{0.5 * math.pi:.17g}\n"
    )
    line1 = f"0\nLINE\n10\n0\n20\n0\n11\n{p_start[0]:.17g}\n21\n{p_start[1]:.17g}\n"
    line2 = f"0\nLINE\n10\n{p_end[0]:.17g}\n20\n{p_end[1]:.17g}\n11\n0\n21\n0\n"
    line1_rev = f"0\nLINE\n10\n{p_start[0]:.17g}\n20\n{p_start[1]:.17g}\n11\n0\n21\n0\n"
    line2_rev = f"0\nLINE\n10\n0\n20\n0\n11\n{p_end[0]:.17g}\n21\n{p_end[1]:.17g}\n"

    def wrap_dxf(body: str) -> bytes:
        return (
            "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
            "0\nSECTION\n2\nENTITIES\n" + body + "0\nENDSEC\n0\nEOF\n"
        ).encode("ascii")

    pol = DxfImportPolicy(maximum_junction_gap=1.0e-12)
    res_ccw = decode_dxf_bytes(
        wrap_dxf(line1 + ellipse_ent + line2), pol, source_length_unit=MILLIMETER
    )
    res_cw = decode_dxf_bytes(
        wrap_dxf(line2_rev + ellipse_ent + line1_rev), pol, source_length_unit=MILLIMETER
    )
    # Both loops trace the exact same 30-degree rotated ellipse arc (check midpoint on curve).
    from phydrax.geometry.brep._constructors import ProfileCurveUse

    use_ccw = next(
        s for s in res_ccw.profile.outer.segments if isinstance(s, ProfileCurveUse)
    )
    use_cw = next(
        s for s in res_cw.profile.outer.segments if isinstance(s, ProfileCurveUse)
    )
    mid_ccw = np.asarray(
        use_ccw.curve.evaluate(
            jnp.asarray(0.5 * (use_ccw.first + use_ccw.last), dtype=np.float64)
        ),
        dtype=np.float64,
    )
    mid_cw = np.asarray(
        use_cw.curve.evaluate(
            jnp.asarray(0.5 * (use_cw.first + use_cw.last), dtype=np.float64)
        ),
        dtype=np.float64,
    )
    assert np.allclose(mid_ccw, mid_cw, atol=1.0e-12)

    # (b) B 8.12: Mixed model-space (67=0) and paper-space (67=1) entities refused!
    mixed_spaces = (
        "0\nLINE\n67\n0\n410\nModel\n10\n0\n20\n0\n11\n1\n21\n0\n"
        "0\nLINE\n67\n1\n410\nLayout1\n10\n1\n20\n0\n11\n1\n21\n1\n"
        "0\nLINE\n67\n0\n410\nModel\n10\n1\n20\n1\n11\n0\n21\n0\n"
    )
    with pytest.raises(DxfImportError, match="paper-space|space"):
        decode_dxf_bytes(wrap_dxf(mixed_spaces), pol, source_length_unit=MILLIMETER)


# ----------------------------------------- Audit B 8.13, 8.15, 8.16, 8.17


def test_audit_b813_b815_b816_b817_step_mapped_item_units_iso8859_and_style(
    tmp_path: Path,
) -> None:
    # (a) B 8.16: ISO-8859-2 page selector \PB\ + \S\! decodes to U+0104 ('Ą').
    assert _decode_string(r"'\PB\\S\!'", 0) == "\u0104"
    assert _decode_string(r"'\PA\\S\!'", 0) == "\u00a1"

    # (b) B 8.13: CARTESIAN_TRANSFORMATION_OPERATOR_3D with axis1=(0,1,0), axis2=$, axis3=(0,0,1)
    # completes right-handed frame with axis2=(-1,0,0) instead of collapsing onto global +Y.
    box_step_path = tmp_path / "box.step"
    write_step(
        brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI),
        box_step_path,
        policy=CadExportPolicy(),
    )
    box_step = box_step_path.read_text(encoding="ascii")
    # Extract data lines and add a MAPPED_ITEM with omitted axis2, axis1=+Y, axis3=+Z.
    data_part = box_step.split("DATA;\n", 1)[1].split("ENDSEC;", 1)[0]
    rep_id = next(
        ln.split("=", 1)[0]
        for ln in data_part.splitlines()
        if "ADVANCED_BREP_SHAPE_REPRESENTATION(" in ln
    )
    ctx_id = next(
        ln.split("=", 1)[0]
        for ln in data_part.splitlines()
        if "GLOBAL_UNIT_ASSIGNED_CONTEXT" in ln
    )
    extra_omitted = f"""#9001=CARTESIAN_POINT('',(0.,0.,0.));
#9002=DIRECTION('',(0.,0.,1.));
#9003=DIRECTION('',(1.,0.,0.));
#9004=DIRECTION('',(0.,1.,0.));
#9005=AXIS2_PLACEMENT_3D('',#9001,#9002,#9003);
#9006=REPRESENTATION_MAP(#9005,{rep_id});
#9007=CARTESIAN_TRANSFORMATION_OPERATOR_3D('',#9004,$,#9001,$,#9002);
#9008=MAPPED_ITEM('',#9006,#9007);
#9009=SHAPE_REPRESENTATION('asm',(#9008),{ctx_id});
"""
    extra_explicit = extra_omitted.replace(
        "#9007=CARTESIAN_TRANSFORMATION_OPERATOR_3D('',#9004,$,#9001,$,#9002);",
        "#9010=DIRECTION('',(-1.,0.,0.));\n#9007=CARTESIAN_TRANSFORMATION_OPERATOR_3D('',#9004,#9010,#9001,$,#9002);",
    )
    step_omitted = (
        box_step.split("ENDSEC;\nEND-ISO", 1)[0]
        + extra_omitted
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("ascii")
    step_explicit = (
        box_step.split("ENDSEC;\nEND-ISO", 1)[0]
        + extra_explicit
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("ascii")
    r_om = decode_step_bytes(
        step_omitted, CadImportPolicy(_SI), source_path="omitted.step"
    )
    r_ex = decode_step_bytes(
        step_explicit, CadImportPolicy(_SI), source_path="explicit.step"
    )
    occ_om = next(r_om.model.geometry.iter_occurrences())
    occ_ex = next(r_ex.model.geometry.iter_occurrences())
    assert occ_om.placement.matrix == occ_ex.placement.matrix

    # (c) B 8.17: SURFACE_STYLE_USAGE(.POSITIVE., ...) is NOT flattened to .BOTH. and emits loss.
    face_id = next(
        ln.split("=", 1)[0] for ln in data_part.splitlines() if "=ADVANCED_FACE(" in ln
    )
    style_extra = f"""#9100=COLOUR_RGB('red',1.,0.,0.);
#9101=SURFACE_STYLE_FILL_AREA(#9102);
#9102=FILL_AREA_STYLE('',(#9103));
#9103=FILL_AREA_STYLE_COLOUR('',#9100);
#9104=SURFACE_SIDE_STYLE('',(#9101));
#9105=SURFACE_STYLE_USAGE(.POSITIVE.,#9104);
#9106=PRESENTATION_STYLE_ASSIGNMENT((#9105));
#9107=STYLED_ITEM('',(#9106),{face_id});
"""
    step_pos_style = (
        box_step.split("ENDSEC;\nEND-ISO", 1)[0]
        + style_extra
        + "ENDSEC;\nEND-ISO-10303-21;\n"
    ).encode("ascii")
    r_style = decode_step_bytes(
        step_pos_style, CadImportPolicy(_SI), source_path="style.step"
    )
    assert any(
        loss.path == "presentation.surface-style-side" for loss in r_style.report.losses
    )
    assert r_style.entity_metadata is not None
    assert all(not rec.colors for rec in r_style.entity_metadata.rows)

    # (d) B 8.15: Multi-unit STEP representations report mixed unit provenance order-independently.
    mixed_units_step = b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('mixed-units'),'2;1');
FILE_NAME('mixed.step','2026-01-01T00:00:00',(''),(''),'phydrax','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#101=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#102)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#103,#4,#5)) REPRESENTATION_CONTEXT('',''));
#102=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-4),#103,'distance_accuracy_value','accuracy');
#103=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(1.,0.,0.));
#12=CARTESIAN_POINT('',(1.,1.,0.));
#13=CARTESIAN_POINT('',(0.,1.,0.));
#14=DIRECTION('',(0.,0.,1.));
#15=DIRECTION('',(1.,0.,0.));
#16=DIRECTION('',(0.,1.,0.));
#17=DIRECTION('',(-1.,0.,0.));
#18=DIRECTION('',(0.,-1.,0.));
#19=AXIS2_PLACEMENT_3D('',#10,#14,#15);
#20=PLANE('',#19);
#21=VERTEX_POINT('',#10);
#22=VERTEX_POINT('',#11);
#23=VERTEX_POINT('',#12);
#24=VERTEX_POINT('',#13);
#25=LINE('',#10,#29);
#26=LINE('',#11,#30);
#27=LINE('',#12,#31);
#28=LINE('',#13,#32);
#29=VECTOR('',#15,1.);
#30=VECTOR('',#16,1.);
#31=VECTOR('',#17,1.);
#32=VECTOR('',#18,1.);
#33=EDGE_CURVE('',#21,#22,#25,.T.);
#34=EDGE_CURVE('',#22,#23,#26,.T.);
#35=EDGE_CURVE('',#23,#24,#27,.T.);
#36=EDGE_CURVE('',#24,#21,#28,.T.);
#37=ORIENTED_EDGE('',*,*,#33,.T.);
#38=ORIENTED_EDGE('',*,*,#34,.T.);
#39=ORIENTED_EDGE('',*,*,#35,.T.);
#40=ORIENTED_EDGE('',*,*,#36,.T.);
#41=EDGE_LOOP('',(#37,#38,#39,#40));
#42=FACE_OUTER_BOUND('',#41,.T.);
#43=ADVANCED_FACE('',(#42),#20,.T.);
#44=OPEN_SHELL('',(#43));
#45=SHELL_BASED_SURFACE_MODEL('',(#44));
#46=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('m_rep',(#45),#1);
#110=CARTESIAN_POINT('',(0.,0.,1000.));
#111=CARTESIAN_POINT('',(1000.,0.,1000.));
#112=CARTESIAN_POINT('',(1000.,1000.,1000.));
#113=CARTESIAN_POINT('',(0.,1000.,1000.));
#119=AXIS2_PLACEMENT_3D('',#110,#14,#15);
#120=PLANE('',#119);
#121=VERTEX_POINT('',#110);
#122=VERTEX_POINT('',#111);
#123=VERTEX_POINT('',#112);
#124=VERTEX_POINT('',#113);
#125=LINE('',#110,#29);
#126=LINE('',#111,#30);
#127=LINE('',#112,#31);
#128=LINE('',#113,#32);
#133=EDGE_CURVE('',#121,#122,#125,.T.);
#134=EDGE_CURVE('',#122,#123,#126,.T.);
#135=EDGE_CURVE('',#123,#124,#127,.T.);
#136=EDGE_CURVE('',#124,#121,#128,.T.);
#137=ORIENTED_EDGE('',*,*,#133,.T.);
#138=ORIENTED_EDGE('',*,*,#134,.T.);
#139=ORIENTED_EDGE('',*,*,#135,.T.);
#140=ORIENTED_EDGE('',*,*,#136,.T.);
#141=EDGE_LOOP('',(#137,#138,#139,#140));
#142=FACE_OUTER_BOUND('',#141,.T.);
#143=ADVANCED_FACE('',(#142),#120,.T.);
#144=OPEN_SHELL('',(#143));
#145=SHELL_BASED_SURFACE_MODEL('',(#144));
#146=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('mm_rep',(#145),#101);
ENDSEC;
END-ISO-10303-21;
"""
    r_mixed = decode_step_bytes(
        mixed_units_step, CadImportPolicy(_SI), source_path="mixed_units.step"
    )
    assert r_mixed.common_source_length_unit_meters is None
    assert math.isnan(r_mixed.source_length_unit_meters)
    assert len(r_mixed.representation_units) == 2
    assert dict(r_mixed.report.source_profile.qualifiers)["length-unit-m"] == "mixed"


# ----------------------------------------------------- Audit A 5.1 & 5.2


def test_audit_a51_a52_benchmark_corpus_parity_and_deduplication(tmp_path: Path) -> None:
    import benchmarks.step_healing_corpus as bench

    # Duplicate t20_data.step removed.
    names = [name for name, _ in bench._REAL_STEP_FILES]
    assert "real_t20_data" not in names
    assert len(names) == len(set(names))
    # Gmsh subprocess sets Geometry.OCCTargetUnit = "M" for metre tolerance parity.
    assert 'Geometry.OCCTargetUnit", "M"' in bench._GMSH_SUBPROCESS_SCRIPT
    # Operator-parity subset excludes hole-capping.
    assert "missing_cap_faces" not in bench._SEWING_PARITY_CATEGORIES
    assert "gapped_topology" in bench._SEWING_PARITY_CATEGORIES
    # Micro-edge and sliver synthetic cases use shared topology (not unshared polygon soup).
    healable, _ = bench.build_dirty_step_corpus(tmp_path, per_category=1)
    micro_case = next(c for c in healable if c.category == "micro_edges")
    text = micro_case.path.read_text(encoding="ascii")
    # Shared topology box+micro-edge has <= 10 unique VERTEX_POINTs (unshared soup had 26).
    assert text.count("=VERTEX_POINT(") <= 10
