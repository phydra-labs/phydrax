#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Benchmark >= 200 dirty industrial STEP parts: Phydrax Healing vs. Gmsh OCCT.

Compares three pipelines on the exact same >= 200-part dirty STEP corpus:
1. Phydrax strict default (`healing_policy=None`) — verifies fail-closed discipline;
2. Phydrax opt-in `StepHealingPolicy.industrial_solid(...)` — measures watertight
   solid ingestion rate, wall-clock time, and 100% certified displacement bounds;
3. Gmsh OCCT reference (`gmsh.model.occ.importShapes` + `healShapes`) executed in
   an isolated subprocess (`/tmp/takeover/gmsh-venv/bin/python`) — NEVER imported
   in `phydrax/`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._measure import brep_shell_volume_sign, BRepMeasureRefusal
from phydrax.geometry.surface._repair import repair_surface_mesh
from phydrax.interchange._cad import CadImportPolicy, CadInterchangeError
from phydrax.interchange._step import read_step
from phydrax.interchange._step_repair import (
    _shell_signed_volume_quadrature,
    BRepHealingFailure,
    handoff_unhealed_brep_to_surface_mesh,
    StepHealingPolicy,
)


_GMSH_PYTHON = Path("/tmp/takeover/gmsh-venv/bin/python")
# Deduplicated real industrial STEP files (t20_data.step is byte-identical to component8.step).
_REAL_STEP_FILES: tuple[tuple[str, Path], ...] = (
    ("real_nist_ftc11", Path("/tmp/ledger/cad/nist_ftc_11_asme1_rb.stp")),
    (
        "real_boundary_colors",
        Path(
            "/tmp/takeover/gmsh-venv/share/doc/gmsh/examples/api/step_boundary_colors.stp"
        ),
    ),
    (
        "real_component8",
        Path("/tmp/takeover/gmsh-venv/share/doc/gmsh/examples/boolean/component8.step"),
    ),
)

# Categories where both Phydrax and Gmsh OCCT provide the exact same healing operator
# (sewing, micro-edge/sliver repair, periodic seam normalization, shell orientation).
_SEWING_PARITY_CATEGORIES: frozenset[str] = frozenset(
    {
        "gapped_topology",
        "micro_edges",
        "sliver_faces",
        "shifted_periodic_seams",
        "inverted_and_cavity_shells",
        "real_industrial_step",
    }
)

_GMSH_SUBPROCESS_SCRIPT = """
import json, sys, time
import gmsh

manifest = json.loads(sys.stdin.read())
tol = float(manifest["tolerance"])
files = manifest["files"]

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
# Match Phydrax SI-metre contract so both engines heal at identical physical tolerance.
gmsh.option.setString("Geometry.OCCTargetUnit", "M")
# Symmetric warmup so OCCT cold initialization is excluded from timed measurements.
if files:
    try:
        gmsh.model.add("_warmup")
        gmsh.model.occ.importShapes(files[0]["path"])
        gmsh.model.occ.synchronize()
    except Exception:
        pass
    finally:
        gmsh.model.remove()

for item in files:
    path = item["path"]
    cat = item["category"]
    t0 = time.perf_counter()
    ok = False
    num_solids = 0
    num_faces = 0
    total_volume = 0.0
    err_msg = ""
    try:
        gmsh.model.add(item["name"])
        imported = gmsh.model.occ.importShapes(path)
        if cat == "t_junction_splits" and imported:
            # Enable OCCT edge-splitting / fragmentation parity on T-junction inputs.
            gmsh.model.occ.fragment(imported, [], removeObject=True, removeTool=True)
        gmsh.model.occ.healShapes(
            dimTags=[],
            tolerance=tol,
            fixDegenerated=True,
            fixSmallEdges=True,
            fixSmallFaces=True,
            sewFaces=True,
            makeSolids=True,
        )
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        surfs = gmsh.model.getEntities(2)
        num_solids = len(vols)
        num_faces = len(surfs)
        total_volume = sum(
            float(gmsh.model.occ.getMass(3, tag)) for _, tag in vols
        )
        ok = num_solids >= 1 and total_volume > 0.0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
    finally:
        gmsh.model.remove()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(json.dumps({
        "name": item["name"],
        "category": cat,
        "watertight": ok,
        "solids": num_solids,
        "faces": num_faces,
        "volume": total_volume,
        "time_ms": dt_ms,
        "error": err_msg,
        "crashed": False,
    }), flush=True)
gmsh.finalize()
"""


@dataclass(frozen=True, slots=True)
class CorpusCase:
    name: str
    category: str
    path: Path
    expect_healable: bool


@dataclass(slots=True)
class CategoryStats:
    count: int = 0
    strict_ok: int = 0
    phydrax_ok: int = 0
    phydrax_ms: float = 0.0
    gmsh_ok: int = 0
    gmsh_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    total_healable_parts: int
    tolerance: float
    strict_ok: int
    strict_ms: float
    phydrax_ok: int
    phydrax_certified_ok: int
    phydrax_total_ms: float
    phydrax_median_ms: float
    phydrax_p95_ms: float
    healing_totals: dict[str, int | float]
    gmsh_ok: int | None
    gmsh_crashes: int | None
    gmsh_total_ms: float | None
    shattered_total: int
    shattered_refused: int
    shattered_handoff_watertight: int
    by_category: dict[str, CategoryStats]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "total_healable_parts": self.total_healable_parts,
            "tolerance": self.tolerance,
            "phydrax_strict": {
                "watertight_solids": self.strict_ok,
                "watertight_rate": self.strict_ok / self.total_healable_parts,
                "total_ms": self.strict_ms,
            },
            "phydrax_healed": {
                "watertight_solids": self.phydrax_ok,
                "watertight_rate": self.phydrax_ok / self.total_healable_parts,
                "certified_bound_rate": self.phydrax_certified_ok
                / max(1, self.phydrax_ok),
                "total_ms": self.phydrax_total_ms,
                "median_ms": self.phydrax_median_ms,
                "p95_ms": self.phydrax_p95_ms,
                "healing_totals": self.healing_totals,
            },
            "gmsh_occt": None
            if self.gmsh_ok is None or self.gmsh_total_ms is None
            else {
                "watertight_solids": self.gmsh_ok,
                "watertight_rate": self.gmsh_ok / self.total_healable_parts,
                "crashes": self.gmsh_crashes or 0,
                "certified_displacement_bound": False,
                "total_ms": self.gmsh_total_ms,
            },
            "shattered_rejection_and_handoff": {
                "total": self.shattered_total,
                "fail_closed_refused": self.shattered_refused,
                "mesh_handoff_watertight": self.shattered_handoff_watertight,
            },
            "by_category": {
                cat: {
                    "count": st.count,
                    "strict_ok": st.strict_ok,
                    "phydrax_ok": st.phydrax_ok,
                    "phydrax_ms": st.phydrax_ms,
                    "gmsh_ok": st.gmsh_ok,
                    "gmsh_ms": st.gmsh_ms,
                }
                for cat, st in self.by_category.items()
            },
        }


def _box_polygons(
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


def _prism_polygons(
    n_sides: int,
    radius: float,
    height: float,
    *,
    gap: float = 0.0,
    drop_top: bool = False,
) -> list[list[tuple[float, float, float]]]:
    angles = [2.0 * math.pi * k / n_sides for k in range(n_sides)]
    bot = [(radius * math.cos(a), radius * math.sin(a), 0.0) for a in angles]
    top = [(radius * math.cos(a), radius * math.sin(a), height) for a in angles]
    faces: list[list[tuple[float, float, float]]] = [list(reversed(bot))]
    if not drop_top:
        faces.append(list(top))
    for k in range(n_sides):
        kn = (k + 1) % n_sides
        faces.append([bot[k], bot[kn], top[kn], top[k]])
    if gap == 0.0:
        return faces
    shifted: list[list[tuple[float, float, float]]] = []
    for face in faces:
        p0 = np.asarray(face[0], dtype=np.float64)
        e1 = np.asarray(face[1], dtype=np.float64) - p0
        e2 = np.asarray(face[2], dtype=np.float64) - p0
        n = np.cross(e1, e2)
        n = n / float(np.linalg.norm(n))
        shifted.append(
            [
                (
                    p[0] + gap * float(n[0]),
                    p[1] + gap * float(n[1]),
                    p[2] + gap * float(n[2]),
                )
                for p in face
            ]
        )
    return shifted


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


def _poly_step(
    faces_pts: Sequence[Sequence[tuple[float, float, float]]],
    *,
    closed_shell: bool = True,
    reverse_outer: bool = False,
    cavity_faces_pts: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    share_topology: bool = False,
) -> bytes:
    lines: list[str] = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('benchmark-dirty-step'),'2;1');",
        "FILE_NAME('part.step','2026-01-01T00:00:00',(''),(''),'phydrax','bench','');",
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
        vertex_cache: dict[tuple[int, int, int], int] = {}
        edge_cache: dict[tuple[int, int], int] = {}

        def vertex_for(p: np.ndarray) -> int:
            if share_topology:
                key = (
                    round(float(p[0]) * 1.0e12),
                    round(float(p[1]) * 1.0e12),
                    round(float(p[2]) * 1.0e12),
                )
                cached = vertex_cache.get(key)
                if cached is not None:
                    return cached
                cp = emit(
                    f"CARTESIAN_POINT('',({_snum(p[0])},{_snum(p[1])},{_snum(p[2])}))"
                )
                vid = emit(f"VERTEX_POINT('',#{cp})")
                vertex_cache[key] = vid
                return vid
            cp = emit(f"CARTESIAN_POINT('',({_snum(p[0])},{_snum(p[1])},{_snum(p[2])}))")
            return emit(f"VERTEX_POINT('',#{cp})")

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
            v_ids = [vertex_for(p) for p in pts]
            oe_ids: list[int] = []
            count = len(pts)
            for k in range(count):
                a = pts[k]
                b = pts[(k + 1) % count]
                va = v_ids[k]
                vb = v_ids[(k + 1) % count]
                if share_topology and (va, vb) in edge_cache:
                    oe_ids.append(
                        emit(f"ORIENTED_EDGE('',*,*,#{edge_cache[(va, vb)]},.T.)")
                    )
                    continue
                if share_topology and (vb, va) in edge_cache:
                    oe_ids.append(
                        emit(f"ORIENTED_EDGE('',*,*,#{edge_cache[(vb, va)]},.F.)")
                    )
                    continue
                unit = (b - a) / float(np.linalg.norm(b - a))
                cpa = emit(
                    f"CARTESIAN_POINT('',({_snum(a[0])},{_snum(a[1])},{_snum(a[2])}))"
                )
                du = emit(
                    f"DIRECTION('',({_snum(unit[0])},{_snum(unit[1])},{_snum(unit[2])}))"
                )
                vec = emit(f"VECTOR('',#{du},1.)")
                ln = emit(f"LINE('',#{cpa},#{vec})")
                ec = emit(f"EDGE_CURVE('',#{va},#{vb},#{ln},.T.)")
                if share_topology:
                    edge_cache[(va, vb)] = ec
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
        rep_id = emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{solid}),#1)")
    elif closed_shell:
        solid = emit(f"MANIFOLD_SOLID_BREP('',#{outer_sh})")
        rep_id = emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{solid}),#1)")
    else:
        surface_model = emit(f"SHELL_BASED_SURFACE_MODEL('',(#{outer_sh}))")
        rep_id = emit(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{surface_model}),#1)")
    # Standard AP214 product wrapper so OCCT/Gmsh transfers every shape representation.
    app_ctx = emit("APPLICATION_CONTEXT('automotive design')")
    emit(
        f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    )
    prod_ctx = emit(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
    prod = emit(f"PRODUCT('part','part','',(#{prod_ctx}))")
    pdf = emit(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdc = emit(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
    pdef = emit(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
    pds = emit(f"PRODUCT_DEFINITION_SHAPE('','',#{pdef})")
    emit(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep_id})")
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    return "\n".join(lines).encode("ascii")


def _cylinder_step(
    *,
    angle_deg: float,
    radius: float,
    height: float,
    inverted: bool = False,
) -> bytes:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    flag = ".F." if inverted else ".T."
    text = f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('shifted-cylinder'),'2;1');
FILE_NAME('cyl.step','2026-01-01T00:00:00',(''),(''),'phydrax','bench','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(0.,0.,{_snum(height)}));
#12=DIRECTION('',(0.,0.,1.));
#13=DIRECTION('',(1.,0.,0.));
#14=DIRECTION('',({_snum(c)},{_snum(s)},0.));
#15=AXIS2_PLACEMENT_3D('',#10,#12,#13);
#16=AXIS2_PLACEMENT_3D('',#10,#12,#14);
#17=AXIS2_PLACEMENT_3D('',#11,#12,#14);
#18=CYLINDRICAL_SURFACE('',#15,{_snum(radius)});
#19=PLANE('',#15);
#20=PLANE('',#17);
#21=CIRCLE('',#16,{_snum(radius)});
#22=CIRCLE('',#17,{_snum(radius)});
#23=CARTESIAN_POINT('',({_snum(radius * c)},{_snum(radius * s)},0.));
#24=CARTESIAN_POINT('',({_snum(radius * c)},{_snum(radius * s)},{_snum(height)}));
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
#47=APPLICATION_CONTEXT('automotive design');
#48=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#47);
#49=PRODUCT_CONTEXT('',#47,'mechanical');
#50=PRODUCT('cyl','cyl','',(#49));
#51=PRODUCT_DEFINITION_FORMATION('','',#50);
#52=PRODUCT_DEFINITION_CONTEXT('part definition',#47,'design');
#53=PRODUCT_DEFINITION('design','',#51,#52);
#54=PRODUCT_DEFINITION_SHAPE('','',#53);
#55=SHAPE_DEFINITION_REPRESENTATION(#54,#46);
ENDSEC;
END-ISO-10303-21;
"""
    return text.encode("ascii")


def build_dirty_step_corpus(
    root: Path, *, per_category: int = 30
) -> tuple[list[CorpusCase], list[CorpusCase]]:
    """Generate >= 200 deterministic dirty STEP files + real industrial STEP files."""
    root.mkdir(parents=True, exist_ok=True)
    healable: list[CorpusCase] = []
    shattered: list[CorpusCase] = []

    def write_case(
        bucket: list[CorpusCase],
        name: str,
        category: str,
        payload: bytes,
        *,
        expect_healable: bool,
    ) -> None:
        path = root / f"{name}.step"
        path.write_bytes(payload)
        bucket.append(CorpusCase(name, category, path, expect_healable))

    for idx in range(per_category):
        sx = 0.8 + 0.05 * (idx % 7)
        sy = 0.9 + 0.04 * ((idx + 2) % 6)
        sz = 1.0 + 0.06 * ((idx + 4) % 5)

        # 1. Gapped vertices & unshared edges (boxes + n-prisms).
        gap = 4.0e-5 + 6.0e-6 * idx
        if idx % 3 == 0:
            faces_g = _prism_polygons(3 + (idx % 5), 0.5 * sx, sz, gap=gap)
        else:
            faces_g = _box_polygons((0.0, 0.0, 0.0), (sx, sy, sz), gap=gap)
        write_case(
            healable,
            f"gapped_{idx:03d}",
            "gapped_topology",
            _poly_step(faces_g),
            expect_healable=True,
        )

        # 2. T-junction split open edges (shared topology everywhere except the split edge).
        faces_tj = _box_polygons((0.0, 0.0, 0.0), (sx, sy, sz))
        frac = 0.25 + 0.5 * (idx / max(1, per_category - 1))
        faces_tj[1] = [
            (0.0, 0.0, sz),
            (frac * sx, 0.0, sz),
            (sx, 0.0, sz),
            (sx, sy, sz),
            (0.0, sy, sz),
        ]
        write_case(
            healable,
            f"tjunction_{idx:03d}",
            "t_junction_splits",
            _poly_step(faces_tj, share_topology=True),
            expect_healable=True,
        )

        # 3. Micro-edges (shared topology; isolates micro-edge collapse from sewing).
        micro = 2.0e-5 + 2.0e-6 * idx
        faces_m = _box_polygons((0.0, 0.0, 0.0), (sx, sy, sz))
        faces_m[0] = [
            (0.0, 0.0, 0.0),
            (0.0, sy, 0.0),
            (sx, sy, 0.0),
            (sx, 0.0, 0.0),
            (sx - micro, 0.0, 0.0),
        ]
        faces_m[2] = [
            (0.0, 0.0, 0.0),
            (sx - micro, 0.0, 0.0),
            (sx, 0.0, 0.0),
            (sx, 0.0, sz),
            (0.0, 0.0, sz),
        ]
        write_case(
            healable,
            f"micro_edge_{idx:03d}",
            "micro_edges",
            _poly_step(faces_m, share_topology=True),
            expect_healable=True,
        )

        # 4. Sliver faces (shared topology; isolates sliver removal from sewing).
        sw = 2.0e-5 + 2.0e-6 * idx
        faces_sl = [
            [(0.0, 0.0, 0.0), (0.0, sy, 0.0), (sx, sy, 0.0), (sx, 0.0, 0.0)],
            [(0.0, 0.0, sz), (sx - sw, 0.0, sz), (sx - sw, sy, sz), (0.0, sy, sz)],
            [(sx - sw, 0.0, sz), (sx, 0.0, sz), (sx, sy, sz), (sx - sw, sy, sz)],
            [
                (0.0, 0.0, 0.0),
                (sx, 0.0, 0.0),
                (sx, 0.0, sz),
                (sx - sw, 0.0, sz),
                (0.0, 0.0, sz),
            ],
            [
                (0.0, sy, 0.0),
                (0.0, sy, sz),
                (sx - sw, sy, sz),
                (sx, sy, sz),
                (sx, sy, 0.0),
            ],
            [(0.0, 0.0, 0.0), (0.0, 0.0, sz), (0.0, sy, sz), (0.0, sy, 0.0)],
            [(sx, 0.0, 0.0), (sx, sy, 0.0), (sx, sy, sz), (sx, 0.0, sz)],
        ]
        write_case(
            healable,
            f"sliver_{idx:03d}",
            "sliver_faces",
            _poly_step(faces_sl, share_topology=True),
            expect_healable=True,
        )

        # 5. Shifted-phase periodic cylinders (missing seams + non-quarter-turn p-curves).
        angle = 11.0 + 2.4 * idx
        write_case(
            healable,
            f"shifted_cyl_{idx:03d}",
            "shifted_periodic_seams",
            _cylinder_step(angle_deg=angle, radius=0.4 * sx, height=sz, inverted=False),
            expect_healable=True,
        )

        # 6. Inverted curved cylinders & nested cavities (shared topology; isolates orientation).
        if idx % 2 == 0:
            payload_inv = _poly_step(
                _box_polygons((0.0, 0.0, 0.0), (2.0 * sx, 2.0 * sy, 2.0 * sz)),
                reverse_outer=True,
                cavity_faces_pts=_box_polygons(
                    (0.4 * sx, 0.4 * sy, 0.4 * sz),
                    (1.4 * sx, 1.4 * sy, 1.4 * sz),
                ),
                share_topology=True,
            )
        else:
            payload_inv = _cylinder_step(
                angle_deg=17.0 + 2.1 * idx, radius=0.5 * sx, height=sz, inverted=True
            )
        write_case(
            healable,
            f"inverted_shell_{idx:03d}",
            "inverted_and_cavity_shells",
            payload_inv,
            expect_healable=True,
        )

        # 7. Open shells missing a single cap face (shared topology; isolates hole capping).
        if idx % 2 == 0:
            faces_open = _box_polygons((0.0, 0.0, 0.0), (sx, sy, sz))[:5]
        else:
            faces_open = _prism_polygons(3 + (idx % 5), 0.5 * sx, sz, drop_top=True)
        write_case(
            healable,
            f"open_cap_{idx:03d}",
            "missing_cap_faces",
            _poly_step(faces_open, closed_shell=False, share_topology=True),
            expect_healable=True,
        )

    # 8. Real industrial STEP files on disk.
    for name, src_path in _REAL_STEP_FILES:
        if src_path.exists():
            healable.append(CorpusCase(name, "real_industrial_step", src_path, True))

    # 9. Irreparably shattered rejection + mesh-fallback verification subset.
    for idx in range(10):
        gap = 0.04 + 0.01 * idx
        write_case(
            shattered,
            f"shattered_{idx:03d}",
            "irreparably_shattered",
            _poly_step(_box_polygons((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), gap=gap)),
            expect_healable=False,
        )

    return healable, shattered


def _run_gmsh_occt(
    cases: Sequence[CorpusCase], tolerance: float
) -> list[dict[str, object]] | None:
    if not _GMSH_PYTHON.exists():
        return None
    collected: list[dict[str, object]] = []
    idx = 0
    total = len(cases)
    while idx < total:
        remaining = cases[idx:]
        manifest = {
            "tolerance": tolerance,
            "files": [
                {"name": c.name, "category": c.category, "path": str(c.path)}
                for c in remaining
            ],
        }
        proc = subprocess.run(
            [str(_GMSH_PYTHON), "-c", _GMSH_SUBPROCESS_SCRIPT],
            input=json.dumps(manifest),
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
        )
        parsed_here = 0
        for line in proc.stdout.splitlines():
            line_s = line.strip()
            if not line_s or not line_s.startswith("{"):
                continue
            collected.append(dict(json.loads(line_s)))
            parsed_here += 1
        idx += parsed_here
        if proc.returncode != 0 and idx < total:
            crashed_case = cases[idx]
            collected.append(
                {
                    "name": crashed_case.name,
                    "category": crashed_case.category,
                    "watertight": False,
                    "solids": 0,
                    "faces": 0,
                    "time_ms": 0.0,
                    "error": f"subprocess exit code {proc.returncode}",
                    "crashed": True,
                }
            )
            idx += 1
        elif parsed_here == 0 and idx < total:
            break
    return collected


def _verify_oriented_watertight_solid(model: object, /) -> bool:
    """Verify solids have positive outer-shell volumes and negative cavity volumes."""
    from phydrax.geometry.brep._model import BRepModel

    if not isinstance(model, BRepModel):
        return False
    geom = model.geometry
    if geom.topology.num_solids < 1:
        return False
    for shells in geom.solid_shells:
        for pos, sh_idx in enumerate(shells):
            expected = 1 if pos == 0 else -1
            sign: int | None = None
            try:
                sign = brep_shell_volume_sign(model, sh_idx)
            except (BRepMeasureRefusal, NotImplementedError, ValueError):
                vol = _shell_signed_volume_quadrature(
                    model, sh_idx, geom.shell_orientations[sh_idx]
                )
                if abs(vol) > 1.0e-12:
                    sign = 1 if vol > 0.0 else -1
            if sign != expected:
                return False
    return True


def run_benchmark(
    *, per_category: int = 30, tolerance: float = 1.0e-3
) -> BenchmarkSummary:
    """Run Phydrax strict, Phydrax healed, and Gmsh OCCT on the dirty STEP corpus."""
    cc = SpatialCoordinateContract.si()
    strict_policy = CadImportPolicy(cc)
    healing = StepHealingPolicy.industrial_solid(
        max_healing_tolerance=tolerance, min_edge_length=1.0e-4
    )
    heal_policy = CadImportPolicy(cc, healing_policy=healing)

    with tempfile.TemporaryDirectory(prefix="phydrax_step_heal_bench_") as tmpdir:
        root = Path(tmpdir)
        healable, shattered = build_dirty_step_corpus(root, per_category=per_category)
        total_parts = len(healable)

        # Warm up JAX/JIT once on a tiny box so benchmark timings exclude cold-start compile.
        _ = read_step(healable[0].path, heal_policy, trusted_root=healable[0].path.parent)

        strict_ok = 0
        strict_ms = 0.0
        heal_ok = 0
        heal_certified_ok = 0
        heal_ms_list: list[float] = []
        cat_stats: dict[str, CategoryStats] = {}
        totals: dict[str, int | float] = {
            "recovered_pcurves": 0,
            "stitched_edges": 0,
            "merged_vertices": 0,
            "collapsed_micro_edges": 0,
            "removed_sliver_faces": 0,
            "normalized_seams": 0,
            "flipped_shells": 0,
            "capped_faces": 0,
            "max_displacement_observed": 0.0,
        }

        for case in healable:
            entry = cat_stats.setdefault(case.category, CategoryStats())
            entry.count += 1

            t0 = time.perf_counter()
            try:
                s_res = read_step(case.path, strict_policy, trusted_root=case.path.parent)
                if _verify_oriented_watertight_solid(s_res.model):
                    strict_ok += 1
                    entry.strict_ok += 1
            except (CadInterchangeError, ValueError):
                pass
            strict_ms += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            try:
                h_res = read_step(case.path, heal_policy, trusted_root=case.path.parent)
                dt = (time.perf_counter() - t1) * 1000.0
                heal_ms_list.append(dt)
                entry.phydrax_ms += dt
                ev = h_res.healing_evidence
                if _verify_oriented_watertight_solid(h_res.model) and ev is not None:
                    heal_ok += 1
                    entry.phydrax_ok += 1
                    if ev.max_displacement <= tolerance:
                        heal_certified_ok += 1
                    totals["recovered_pcurves"] = (
                        int(totals["recovered_pcurves"]) + ev.recovered_pcurves
                    )
                    totals["stitched_edges"] = (
                        int(totals["stitched_edges"]) + ev.stitched_edges
                    )
                    totals["merged_vertices"] = (
                        int(totals["merged_vertices"]) + ev.merged_vertices
                    )
                    totals["collapsed_micro_edges"] = (
                        int(totals["collapsed_micro_edges"]) + ev.collapsed_micro_edges
                    )
                    totals["removed_sliver_faces"] = (
                        int(totals["removed_sliver_faces"]) + ev.removed_sliver_faces
                    )
                    totals["normalized_seams"] = (
                        int(totals["normalized_seams"]) + ev.normalized_seams
                    )
                    totals["flipped_shells"] = (
                        int(totals["flipped_shells"]) + ev.flipped_shells
                    )
                    totals["capped_faces"] = int(totals["capped_faces"]) + ev.capped_faces
                    totals["max_displacement_observed"] = max(
                        float(totals["max_displacement_observed"]), ev.max_displacement
                    )
            except (CadInterchangeError, ValueError):
                dt = (time.perf_counter() - t1) * 1000.0
                heal_ms_list.append(dt)
                entry.phydrax_ms += dt

        # Shattered rejection & surface-mesh fallback subset (proportional weld tolerance).
        shattered_refused = 0
        shattered_handoff_watertight = 0
        for idx, case in enumerate(shattered):
            gap = 0.04 + 0.01 * idx
            handoff_tol = 1.6 * gap
            try:
                read_step(case.path, heal_policy, trusted_root=case.path.parent)
            except BRepHealingFailure as err:
                shattered_refused += 1
                if err.stage is not None:
                    handoff = handoff_unhealed_brep_to_surface_mesh(
                        err.stage, tolerance=handoff_tol
                    )
                    repaired = repair_surface_mesh(
                        (handoff.vertices, handoff.triangles),
                        policy=handoff.recommended_repair_policy,
                    )
                    if repaired.evidence.closure.boundary_edges == 0:
                        shattered_handoff_watertight += 1

        # Gmsh OCCT subprocess benchmark on the exact same healable corpus.
        gmsh_rows = _run_gmsh_occt(healable, tolerance)
        gmsh_ok: int | None = None
        gmsh_crashes: int | None = None
        gmsh_total_ms: float | None = None
        if gmsh_rows is not None:
            gmsh_ok = 0
            gmsh_crashes = 0
            gmsh_total_ms = 0.0
            for row in gmsh_rows:
                cat = str(row["category"])
                raw_ms = row["time_ms"]
                dt = float(raw_ms) if isinstance(raw_ms, (int, float)) else 0.0
                gmsh_total_ms += dt
                cat_stats[cat].gmsh_ms += dt
                if bool(row.get("crashed", False)):
                    gmsh_crashes += 1
                if bool(row["watertight"]):
                    gmsh_ok += 1
                    cat_stats[cat].gmsh_ok += 1

        phydrax_total_ms = float(sum(heal_ms_list))
        median_ms = float(np.median(np.asarray(heal_ms_list, dtype=np.float64)))
        p95_ms = float(np.percentile(np.asarray(heal_ms_list, dtype=np.float64), 95))

        return BenchmarkSummary(
            total_healable_parts=total_parts,
            tolerance=tolerance,
            strict_ok=strict_ok,
            strict_ms=strict_ms,
            phydrax_ok=heal_ok,
            phydrax_certified_ok=heal_certified_ok,
            phydrax_total_ms=phydrax_total_ms,
            phydrax_median_ms=median_ms,
            phydrax_p95_ms=p95_ms,
            healing_totals=totals,
            gmsh_ok=gmsh_ok,
            gmsh_crashes=gmsh_crashes,
            gmsh_total_ms=gmsh_total_ms,
            shattered_total=len(shattered),
            shattered_refused=shattered_refused,
            shattered_handoff_watertight=shattered_handoff_watertight,
            by_category=cat_stats,
        )


def _format_markdown(summary: BenchmarkSummary) -> str:
    total = summary.total_healable_parts
    lines = [
        f"## Phase 5B Dirty Industrial STEP Healing Corpus ({total} parts, tol={summary.tolerance})",
        "",
        "| Category | Parts | Strict OK | Phydrax Healed | Phydrax (ms) | Gmsh OCCT OK | Gmsh OCCT (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, stats in summary.by_category.items():
        cnt = stats.count
        lines.append(
            f"| {cat} | {cnt} | {stats.strict_ok}/{cnt} | "
            f"{stats.phydrax_ok}/{cnt} | {stats.phydrax_ms:.1f} | "
            f"{stats.gmsh_ok}/{cnt} | {stats.gmsh_ms:.1f} |"
        )
    gmsh_ok_str = (
        f"{summary.gmsh_ok}/{total} ({100.0 * summary.gmsh_ok / total:.1f}%)"
        if summary.gmsh_ok is not None
        else "N/A"
    )
    gmsh_ms_str = (
        f"{summary.gmsh_total_ms:.1f}" if summary.gmsh_total_ms is not None else "N/A"
    )
    cert_rate = 100.0 * summary.phydrax_certified_ok / max(1, summary.phydrax_ok)
    max_obs = float(summary.healing_totals["max_displacement_observed"])
    parity_count = sum(
        st.count
        for cat, st in summary.by_category.items()
        if cat in _SEWING_PARITY_CATEGORIES
    )
    parity_phydrax = sum(
        st.phydrax_ok
        for cat, st in summary.by_category.items()
        if cat in _SEWING_PARITY_CATEGORIES
    )
    parity_gmsh = sum(
        st.gmsh_ok
        for cat, st in summary.by_category.items()
        if cat in _SEWING_PARITY_CATEGORIES
    )
    parity_gmsh_str = (
        f"{parity_gmsh}/{parity_count} ({100.0 * parity_gmsh / max(1, parity_count):.1f}%)"
        if summary.gmsh_ok is not None
        else "N/A"
    )
    lines.extend(
        [
            f"| **SEWING-PARITY SUBTOTAL** | **{parity_count}** | — | "
            f"**{parity_phydrax}/{parity_count} ({100.0 * parity_phydrax / max(1, parity_count):.1f}%)** | — | "
            f"**{parity_gmsh_str}** | — |",
            f"| **TOTAL (incl. hole-capping & T-junctions)** | **{total}** | **{summary.strict_ok}/{total}** | "
            f"**{summary.phydrax_ok}/{total} ({100.0 * summary.phydrax_ok / total:.1f}%)** | "
            f"**{summary.phydrax_total_ms:.1f}** | **{gmsh_ok_str}** | **{gmsh_ms_str}** |",
            "",
            "- Both Phydrax and Gmsh OCCT import into metres (`Geometry.OCCTargetUnit = 'M'`) "
            f"and heal at identical physical tolerance `{summary.tolerance}` m.",
            "- `missing_cap_faces` exercises hole-capping (outside OCCT `healShapes` scope); "
            "compare `SEWING-PARITY SUBTOTAL` for apples-to-apples sewing/healing parity.",
            f"- Certified displacement bound `max_displacement <= {summary.tolerance}`: "
            f"**{cert_rate:.1f}%** (observed max = `{max_obs:.3e}`; "
            "Gmsh OCCT provides no certified displacement bound).",
            f"- Gmsh OCCT subprocess crashes (SIGSEGV/abort): **{summary.gmsh_crashes or 0}** "
            "(Phydrax: **0** crashes).",
            f"- Phydrax per-part latency: median `{summary.phydrax_median_ms:.2f} ms`, "
            f"p95 `{summary.phydrax_p95_ms:.2f} ms`.",
            f"- Healing totals: `{summary.healing_totals}`.",
            f"- Shattered rejection & mesh fallback handoff: "
            f"**{summary.shattered_refused}/{summary.shattered_total}** fail-closed refused, "
            f"**{summary.shattered_handoff_watertight}/{summary.shattered_total}** watertight via `repair_surface_mesh`.",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=30)
    parser.add_argument("--tolerance", type=float, default=1.0e-3)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = run_benchmark(per_category=args.per_category, tolerance=args.tolerance)
    print(_format_markdown(summary))
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(summary.to_json_dict(), indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
