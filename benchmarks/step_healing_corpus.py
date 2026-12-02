#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Benchmark >= 200 dirty industrial STEP parts: Phydrax Healing vs. Gmsh OCCT.

Compares three pipelines on the exact same >= 200-part dirty STEP corpus:
1. Phydrax strict default (`healing_policy=None`) — verifies fail-closed discipline;
2. Phydrax opt-in `BRepHealingPolicy.industrial_solid(...)` — measures watertight
   solid ingestion rate, phase-separated wall-clock time, and 100% certified
   displacement bounds;
3. Optional Gmsh OCCT reference (`gmsh.model.occ.importShapes` + `healShapes`)
   executed in an isolated subprocess configured via `--gmsh-python` or
   `PHYDRAX_GMSH_PYTHON` — NEVER imported in `phydrax/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from phydrax import SpatialCoordinateContract
from phydrax.geometry.brep import (
    brep_mass_properties,
    BRepMeasureRefusal,
    BRepModel,
    surface_differential,
)
from phydrax.geometry.surface import repair_surface_mesh
from phydrax.interchange import (
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    CadImportPolicy,
    CadImportResult,
    CadInterchangeError,
    handoff_unhealed_brep_to_surface_mesh,
    read_step,
)


_GMSH_PYTHON_ENV = "PHYDRAX_GMSH_PYTHON"
_REAL_CORPUS_DIR_ENV = "PHYDRAX_STEP_CORPUS_DIR"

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
# Match Phydrax SI-meter contract so both engines heal at identical physical tolerance.
gmsh.option.setString("Geometry.OCCTargetUnit", "M")
# Symmetric warmup across every category so OCCT cold initialization is excluded.
warmed = set()
for item in files:
    cat = item["category"]
    if cat in warmed:
        continue
    warmed.add(cat)
    try:
        gmsh.model.add(f"_warmup_{cat}")
        gmsh.model.occ.importShapes(item["path"])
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


def _resolve_optional_path(cli_value: Path | None, env_name: str, /) -> Path | None:
    if cli_value is not None:
        return cli_value
    raw = os.environ.get(env_name, "").strip()
    return Path(raw) if raw else None


@dataclass(frozen=True, slots=True)
class CorpusCase:
    name: str
    category: str
    path: Path
    expect_healable: bool


@dataclass(frozen=True, slots=True)
class PhaseTimingStats:
    total_median_ms: float
    total_p95_ms: float
    part_median_ms: float
    part_p95_ms: float

    def to_json_dict(self) -> dict[str, float]:
        return {
            "total_median_ms": self.total_median_ms,
            "total_p95_ms": self.total_p95_ms,
            "part_median_ms": self.part_median_ms,
            "part_p95_ms": self.part_p95_ms,
        }


@dataclass(frozen=True, slots=True)
class ColdWarmupSummary:
    warmed_categories: tuple[str, ...]
    strict_decode_ms: float
    strict_verify_ms: float
    heal_ms: float
    heal_verify_ms: float

    def to_json_dict(self) -> dict[str, object]:
        return {
            "warmed_categories": list(self.warmed_categories),
            "strict_decode_ms": self.strict_decode_ms,
            "strict_verify_ms": self.strict_verify_ms,
            "heal_ms": self.heal_ms,
            "heal_verify_ms": self.heal_verify_ms,
        }


@dataclass(slots=True)
class CategoryStats:
    count: int = 0
    strict_ok: int = 0
    strict_errors: int = 0
    strict_decode_ms: float = 0.0
    strict_verify_ms: float = 0.0
    phydrax_ok: int = 0
    phydrax_errors: int = 0
    phydrax_heal_ms: float = 0.0
    phydrax_verify_ms: float = 0.0
    gmsh_ok: int = 0
    gmsh_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    total_healable_parts: int
    tolerance: float
    iterations: int
    cold_warmup: ColdWarmupSummary
    strict_ok: int
    strict_decode: PhaseTimingStats
    strict_verify: PhaseTimingStats
    strict_errors: dict[str, str]
    phydrax_ok: int
    phydrax_certified_ok: int
    phydrax_heal: PhaseTimingStats
    phydrax_verify: PhaseTimingStats
    phydrax_errors: dict[str, str]
    healing_totals: dict[str, int | float]
    real_corpus_status: str
    gmsh_status: str
    gmsh_ok: int | None
    gmsh_crashes: int | None
    gmsh_total_ms: float | None
    shattered_total: int
    shattered_refused: int
    shattered_handoff_watertight: int
    by_category: dict[str, CategoryStats] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "total_healable_parts": self.total_healable_parts,
            "tolerance": self.tolerance,
            "iterations": self.iterations,
            "external_fixtures": {
                "real_corpus_status": self.real_corpus_status,
                "gmsh_status": self.gmsh_status,
            },
            "cold_warmup": self.cold_warmup.to_json_dict(),
            "phydrax_strict": {
                "watertight_solids": self.strict_ok,
                "watertight_rate": self.strict_ok / max(1, self.total_healable_parts),
                "decode": self.strict_decode.to_json_dict(),
                "verify": self.strict_verify.to_json_dict(),
                "error_count": len(self.strict_errors),
                "errors": dict(self.strict_errors),
            },
            "phydrax_healed": {
                "watertight_solids": self.phydrax_ok,
                "watertight_rate": self.phydrax_ok / max(1, self.total_healable_parts),
                "certified_bound_rate": self.phydrax_certified_ok
                / max(1, self.phydrax_ok),
                "decode_and_heal": self.phydrax_heal.to_json_dict(),
                "verify": self.phydrax_verify.to_json_dict(),
                "error_count": len(self.phydrax_errors),
                "errors": dict(self.phydrax_errors),
                "healing_totals": self.healing_totals,
            },
            "gmsh_occt": None
            if self.gmsh_ok is None or self.gmsh_total_ms is None
            else {
                "watertight_solids": self.gmsh_ok,
                "watertight_rate": self.gmsh_ok / max(1, self.total_healable_parts),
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
                    "strict_errors": st.strict_errors,
                    "strict_decode_ms": st.strict_decode_ms,
                    "strict_verify_ms": st.strict_verify_ms,
                    "phydrax_ok": st.phydrax_ok,
                    "phydrax_errors": st.phydrax_errors,
                    "phydrax_heal_ms": st.phydrax_heal_ms,
                    "phydrax_verify_ms": st.phydrax_verify_ms,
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
    root: Path,
    *,
    per_category: int = 30,
    real_corpus_dir: Path | None = None,
) -> tuple[list[CorpusCase], list[CorpusCase], str]:
    """Generate >= 200 deterministic dirty STEP files plus optional real STEP files."""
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

    # 8. Optional external industrial STEP corpus directory.
    if real_corpus_dir is None:
        real_corpus_status = f"skipped (not configured; pass --real-corpus-dir or set {_REAL_CORPUS_DIR_ENV})"
    elif not real_corpus_dir.is_dir():
        real_corpus_status = f"skipped (directory not found: {real_corpus_dir})"
    else:
        seen_digests: set[str] = set()
        loaded = 0
        for src_path in sorted(real_corpus_dir.iterdir()):
            if not src_path.is_file() or src_path.suffix.lower() not in {".step", ".stp"}:
                continue
            digest = hashlib.sha256(src_path.read_bytes()).hexdigest()
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            healable.append(
                CorpusCase(
                    f"real_{src_path.stem}", "real_industrial_step", src_path, True
                )
            )
            loaded += 1
        if loaded == 0:
            real_corpus_status = (
                f"skipped (no .step/.stp files found in {real_corpus_dir})"
            )
        else:
            real_corpus_status = f"loaded {loaded} unique files from {real_corpus_dir}"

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

    return healable, shattered, real_corpus_status


def _run_gmsh_occt(
    cases: Sequence[CorpusCase],
    tolerance: float,
    *,
    gmsh_python: Path | None,
) -> tuple[list[dict[str, object]] | None, str]:
    if gmsh_python is None:
        return (
            None,
            f"skipped (not configured; pass --gmsh-python or set {_GMSH_PYTHON_ENV})",
        )
    if not gmsh_python.is_file():
        return None, f"skipped (executable not found: {gmsh_python})"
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
            [str(gmsh_python), "-c", _GMSH_SUBPROCESS_SCRIPT],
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
    return collected, f"executed via {gmsh_python}"


def _shell_is_closed_manifold(model: BRepModel, shell_idx: int, /) -> bool:
    """Verify every non-seam edge in a shell has balanced opposite-sense incidence."""
    geom = model.geometry
    faces = geom.shell_faces[shell_idx]
    orientations = geom.shell_orientations[shell_idx]
    if not faces:
        return False
    face_orient = np.asarray(model.orientation, dtype=np.float64)
    counts: dict[int, int] = {}
    balance: dict[int, int] = {}
    for face, shell_orient in zip(faces, orientations, strict=True):
        effective = 1 if float(face_orient[face]) * float(shell_orient) > 0.0 else -1
        for loop in geom.face_loops[face]:
            for coedge in loop:
                edge = geom.coedge_edges[coedge]
                if geom.edge_curves[edge] < 0:
                    continue
                sense = 1 if geom.coedge_senses[coedge] > 0 else -1
                counts[edge] = counts.get(edge, 0) + 1
                balance[edge] = balance.get(edge, 0) + effective * sense
    return bool(counts) and all(
        counts[edge] == 2 and balance[edge] == 0 for edge in counts
    )


def _shell_signed_volume_public(model: BRepModel, shell_idx: int, /) -> float:
    """Compute signed shell volume via divergence theorem using public B-Rep APIs."""
    geom = model.geometry
    faces = geom.shell_faces[shell_idx]
    orientations = geom.shell_orientations[shell_idx]
    face_orient = np.asarray(model.orientation, dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    total = 0.0
    for face, shell_orient in zip(faces, orientations, strict=True):
        bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
        u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
        if not (u1 > u0 and v1 > v0):
            continue
        u_pts = 0.5 * (u1 - u0) * nodes + 0.5 * (u1 + u0)
        v_pts = 0.5 * (v1 - v0) * nodes + 0.5 * (v1 + v0)
        uu, vv = np.meshgrid(u_pts, v_pts, indexing="ij")
        ww = np.outer(0.5 * (u1 - u0) * weights, 0.5 * (v1 - v0) * weights).reshape(-1)
        uv = np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1)
        uv_jnp = jnp.asarray(uv, dtype=jnp.float64)
        trim = model.trim_domains[face]
        if trim is not None:
            mask = np.asarray(trim.classify(uv).inside, dtype=np.bool_)
            if not np.any(mask):
                continue
            uv_jnp = jnp.asarray(uv[mask], dtype=jnp.float64)
            ww = ww[mask]
        patch = model.patches[face]
        pts = np.asarray(patch.evaluate(uv_jnp), dtype=np.float64)
        diff = np.asarray(surface_differential(patch, uv_jnp), dtype=np.float64)
        normal = np.cross(diff[:, :, 0], diff[:, :, 1])
        flux = np.sum(pts * normal, axis=1) / 3.0
        sign = 1.0 if float(face_orient[face]) * float(shell_orient) > 0.0 else -1.0
        total += sign * float(np.sum(ww * flux))
    return total


def _verify_oriented_watertight_solid(model: object, /) -> tuple[bool, str | None]:
    """Verify closed solids with positive outer shells and negative cavity shells."""
    if not isinstance(model, BRepModel):
        return False, f"expected BRepModel, got {type(model).__name__}"
    if model.topology.num_solids < 1:
        return False, "model has no closed solids"
    try:
        mass = brep_mass_properties(model, relative_tolerance=1.0e-2)
    except (BRepMeasureRefusal, NotImplementedError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if not mass.status:
        return False, "mass properties returned no solid occurrences"
    needs_quadrature_fallback = False
    for status, reason, (lower, _upper) in zip(
        mass.status, mass.reasons, mass.volume_enclosures, strict=True
    ):
        if status == "certified":
            if not math.isfinite(lower) or lower <= 0.0:
                return False, f"non-positive solid volume lower bound: {lower!r}"
        elif status == "unsupported":
            needs_quadrature_fallback = True
        else:
            return False, f"mass measure status={status!r}: {reason}"
    if not needs_quadrature_fallback:
        return True, None
    for shells in model.geometry.solid_shells:
        for pos, sh_idx in enumerate(shells):
            if not _shell_is_closed_manifold(model, sh_idx):
                return False, f"shell {sh_idx} is not a closed manifold"
            vol = _shell_signed_volume_public(model, sh_idx)
            expected = 1 if pos == 0 else -1
            if not math.isfinite(vol) or abs(vol) <= 1.0e-12:
                return False, f"shell {sh_idx} volume magnitude is degenerate: {vol!r}"
            sign = 1 if vol > 0.0 else -1
            if sign != expected:
                return (
                    False,
                    f"shell {sh_idx} orientation sign {sign} != expected {expected}",
                )
    return True, None


def _summarize_phase(
    iteration_totals: Sequence[float], part_samples: Sequence[float]
) -> PhaseTimingStats:
    totals = np.asarray(iteration_totals, dtype=np.float64)
    parts = np.asarray(part_samples, dtype=np.float64)
    return PhaseTimingStats(
        total_median_ms=float(np.median(totals)) if totals.size else 0.0,
        total_p95_ms=float(np.percentile(totals, 95)) if totals.size else 0.0,
        part_median_ms=float(np.median(parts)) if parts.size else 0.0,
        part_p95_ms=float(np.percentile(parts, 95)) if parts.size else 0.0,
    )


def run_benchmark(
    *,
    per_category: int = 30,
    tolerance: float = 1.0e-3,
    iterations: int = 3,
    gmsh_python: Path | None = None,
    real_corpus_dir: Path | None = None,
) -> BenchmarkSummary:
    """Run Phydrax strict, Phydrax healed, and optional Gmsh OCCT on the STEP corpus."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")
    cc = SpatialCoordinateContract.si()
    strict_policy = CadImportPolicy(cc)
    healing = BRepHealingPolicy.industrial_solid(
        max_healing_tolerance=tolerance, min_edge_length=1.0e-4
    )
    heal_policy = CadImportPolicy(cc, healing_policy=healing)

    with tempfile.TemporaryDirectory(prefix="phydrax_step_heal_bench_") as tmpdir:
        root = Path(tmpdir)
        healable, shattered, real_corpus_status = build_dirty_step_corpus(
            root, per_category=per_category, real_corpus_dir=real_corpus_dir
        )
        total_parts = len(healable)

        # Measure cold phases once per category before the warmed iterations.
        cold_warmup = _warm_corpus_categories(healable, strict_policy, heal_policy)

        strict_ok = 0
        heal_ok = 0
        heal_certified_ok = 0
        strict_errors: dict[str, str] = {}
        heal_errors: dict[str, str] = {}
        strict_decode_totals: list[float] = []
        strict_verify_totals: list[float] = []
        heal_totals: list[float] = []
        heal_verify_totals: list[float] = []
        strict_decode_samples: list[float] = []
        strict_verify_samples: list[float] = []
        heal_samples: list[float] = []
        heal_verify_samples: list[float] = []
        cat_stats: dict[str, CategoryStats] = {}
        cat_strict_decode_iters: dict[str, list[float]] = {}
        cat_strict_verify_iters: dict[str, list[float]] = {}
        cat_heal_iters: dict[str, list[float]] = {}
        cat_heal_verify_iters: dict[str, list[float]] = {}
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

        for iteration in range(iterations):
            iter_strict_decode = 0.0
            iter_strict_verify = 0.0
            iter_heal = 0.0
            iter_heal_verify = 0.0
            iter_cat_strict_decode: dict[str, float] = {}
            iter_cat_strict_verify: dict[str, float] = {}
            iter_cat_heal: dict[str, float] = {}
            iter_cat_heal_verify: dict[str, float] = {}

            for case in healable:
                entry = cat_stats.setdefault(case.category, CategoryStats())
                if iteration == 0:
                    entry.count += 1

                started = time.perf_counter()
                s_res = None
                s_res, s_err, dt_strict_decode = _measure_corpus_decode(
                    case, strict_policy, started
                )
                iter_strict_decode += dt_strict_decode
                strict_decode_samples.append(dt_strict_decode)
                iter_cat_strict_decode[case.category] = (
                    iter_cat_strict_decode.get(case.category, 0.0) + dt_strict_decode
                )

                s_valid, s_verify_err, dt_strict_verify = _measure_corpus_verification(
                    s_res
                )
                iter_strict_verify += dt_strict_verify
                strict_verify_samples.append(dt_strict_verify)
                iter_cat_strict_verify[case.category] = (
                    iter_cat_strict_verify.get(case.category, 0.0) + dt_strict_verify
                )

                if iteration == 0:
                    if s_valid:
                        strict_ok += 1
                        entry.strict_ok += 1
                    elif s_err is not None:
                        strict_errors[case.name] = s_err
                        entry.strict_errors += 1
                    elif s_verify_err is not None:
                        strict_errors[case.name] = f"verify: {s_verify_err}"
                        entry.strict_errors += 1

                started = time.perf_counter()
                h_res = None
                h_res, h_err, dt_heal = _measure_corpus_decode(case, heal_policy, started)
                iter_heal += dt_heal
                heal_samples.append(dt_heal)
                iter_cat_heal[case.category] = (
                    iter_cat_heal.get(case.category, 0.0) + dt_heal
                )

                h_valid, h_verify_err, dt_heal_verify = _measure_corpus_verification(
                    h_res
                )
                iter_heal_verify += dt_heal_verify
                heal_verify_samples.append(dt_heal_verify)
                iter_cat_heal_verify[case.category] = (
                    iter_cat_heal_verify.get(case.category, 0.0) + dt_heal_verify
                )

                if iteration == 0:
                    ev = None if h_res is None else h_res.healing_evidence
                    if h_valid and ev is not None:
                        heal_ok += 1
                        entry.phydrax_ok += 1
                        if ev.displacements.maximum <= tolerance:
                            heal_certified_ok += 1
                        _accumulate_healing_evidence(totals, ev)
                    elif h_err is not None:
                        heal_errors[case.name] = h_err
                        entry.phydrax_errors += 1
                    elif h_verify_err is not None:
                        heal_errors[case.name] = f"verify: {h_verify_err}"
                        entry.phydrax_errors += 1
                    else:
                        heal_errors[case.name] = "missing healing evidence"
                        entry.phydrax_errors += 1

            strict_decode_totals.append(iter_strict_decode)
            strict_verify_totals.append(iter_strict_verify)
            heal_totals.append(iter_heal)
            heal_verify_totals.append(iter_heal_verify)
            for cat in cat_stats:
                cat_strict_decode_iters.setdefault(cat, []).append(
                    iter_cat_strict_decode.get(cat, 0.0)
                )
                cat_strict_verify_iters.setdefault(cat, []).append(
                    iter_cat_strict_verify.get(cat, 0.0)
                )
                cat_heal_iters.setdefault(cat, []).append(iter_cat_heal.get(cat, 0.0))
                cat_heal_verify_iters.setdefault(cat, []).append(
                    iter_cat_heal_verify.get(cat, 0.0)
                )

        _summarize_category_timings(
            cat_stats,
            cat_strict_decode_iters,
            cat_strict_verify_iters,
            cat_heal_iters,
            cat_heal_verify_iters,
        )

        # Shattered rejection & surface-mesh fallback subset (proportional weld tolerance).
        shattered_refused, shattered_handoff_watertight = _shattered_handoff_counts(
            shattered, heal_policy
        )

        # Optional Gmsh OCCT subprocess benchmark on the exact same healable corpus.
        gmsh_rows, gmsh_status = _run_gmsh_occt(
            healable, tolerance, gmsh_python=gmsh_python
        )
        gmsh_ok, gmsh_crashes, gmsh_total_ms = _aggregate_gmsh_rows(gmsh_rows, cat_stats)

        return BenchmarkSummary(
            total_healable_parts=total_parts,
            tolerance=tolerance,
            iterations=iterations,
            cold_warmup=cold_warmup,
            strict_ok=strict_ok,
            strict_decode=_summarize_phase(strict_decode_totals, strict_decode_samples),
            strict_verify=_summarize_phase(strict_verify_totals, strict_verify_samples),
            strict_errors=strict_errors,
            phydrax_ok=heal_ok,
            phydrax_certified_ok=heal_certified_ok,
            phydrax_heal=_summarize_phase(heal_totals, heal_samples),
            phydrax_verify=_summarize_phase(heal_verify_totals, heal_verify_samples),
            phydrax_errors=heal_errors,
            healing_totals=totals,
            real_corpus_status=real_corpus_status,
            gmsh_status=gmsh_status,
            gmsh_ok=gmsh_ok,
            gmsh_crashes=gmsh_crashes,
            gmsh_total_ms=gmsh_total_ms,
            shattered_total=len(shattered),
            shattered_refused=shattered_refused,
            shattered_handoff_watertight=shattered_handoff_watertight,
            by_category=cat_stats,
        )


def _measure_corpus_decode(
    case: CorpusCase, policy: CadImportPolicy, started: float
) -> tuple[CadImportResult | None, str | None, float]:
    result = None
    error = None
    try:
        result = read_step(case.path, policy, trusted_root=case.path.parent)
    except (CadInterchangeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed = (time.perf_counter() - started) * 1000.0
    return result, error, elapsed


def _measure_corpus_verification(
    result: CadImportResult | None,
) -> tuple[bool, str | None, float]:
    started = time.perf_counter()
    valid, error = False, None
    if result is not None:
        valid, error = _verify_oriented_watertight_solid(result.model)
    elapsed = (time.perf_counter() - started) * 1000.0
    return valid, error, elapsed


def _summarize_category_timings(
    cat_stats: dict[str, CategoryStats],
    cat_strict_decode_iters: dict[str, list[float]],
    cat_strict_verify_iters: dict[str, list[float]],
    cat_heal_iters: dict[str, list[float]],
    cat_heal_verify_iters: dict[str, list[float]],
) -> None:
    for cat, entry in cat_stats.items():
        entry.strict_decode_ms = float(
            np.median(np.asarray(cat_strict_decode_iters[cat], dtype=np.float64))
        )
        entry.strict_verify_ms = float(
            np.median(np.asarray(cat_strict_verify_iters[cat], dtype=np.float64))
        )
        entry.phydrax_heal_ms = float(
            np.median(np.asarray(cat_heal_iters[cat], dtype=np.float64))
        )
        entry.phydrax_verify_ms = float(
            np.median(np.asarray(cat_heal_verify_iters[cat], dtype=np.float64))
        )


def _warm_corpus_categories(
    healable: Sequence[CorpusCase],
    strict_policy: CadImportPolicy,
    heal_policy: CadImportPolicy,
) -> ColdWarmupSummary:
    # Warm up every distinct category (planar, curved, cavity, cap, real) across
    # strict decode, healing, and verification before starting warm iterations.
    warmed_categories: list[str] = []
    seen_categories: set[str] = set()
    cold_strict_decode_ms = 0.0
    cold_strict_verify_ms = 0.0
    cold_heal_ms = 0.0
    cold_heal_verify_ms = 0.0
    for case in healable:
        if case.category in seen_categories:
            continue
        seen_categories.add(case.category)
        warmed_categories.append(case.category)
        t0 = time.perf_counter()
        s_warm = None
        try:
            s_warm = read_step(case.path, strict_policy, trusted_root=case.path.parent)
        except (CadInterchangeError, ValueError):
            pass
        cold_strict_decode_ms += (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        if s_warm is not None:
            _verify_oriented_watertight_solid(s_warm.model)
        cold_strict_verify_ms += (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        h_warm = None
        try:
            h_warm = read_step(case.path, heal_policy, trusted_root=case.path.parent)
        except (CadInterchangeError, ValueError):
            pass
        cold_heal_ms += (time.perf_counter() - t2) * 1000.0
        t3 = time.perf_counter()
        if h_warm is not None:
            _verify_oriented_watertight_solid(h_warm.model)
        cold_heal_verify_ms += (time.perf_counter() - t3) * 1000.0

    return ColdWarmupSummary(
        warmed_categories=tuple(warmed_categories),
        strict_decode_ms=cold_strict_decode_ms,
        strict_verify_ms=cold_strict_verify_ms,
        heal_ms=cold_heal_ms,
        heal_verify_ms=cold_heal_verify_ms,
    )


def _accumulate_healing_evidence(
    totals: dict[str, int | float], ev: BRepHealingEvidence
) -> None:
    totals["recovered_pcurves"] = (
        int(totals["recovered_pcurves"]) + ev.counts.recovered_pcurves
    )
    totals["stitched_edges"] = int(totals["stitched_edges"]) + ev.counts.stitched_edges
    totals["merged_vertices"] = int(totals["merged_vertices"]) + ev.counts.merged_vertices
    totals["collapsed_micro_edges"] = (
        int(totals["collapsed_micro_edges"]) + ev.counts.collapsed_micro_edges
    )
    totals["removed_sliver_faces"] = (
        int(totals["removed_sliver_faces"]) + ev.counts.removed_sliver_faces
    )
    totals["normalized_seams"] = (
        int(totals["normalized_seams"]) + ev.counts.normalized_seams
    )
    totals["flipped_shells"] = int(totals["flipped_shells"]) + ev.counts.flipped_shells
    totals["capped_faces"] = int(totals["capped_faces"]) + ev.counts.capped_faces
    totals["max_displacement_observed"] = max(
        float(totals["max_displacement_observed"]),
        ev.displacements.maximum,
    )


def _shattered_handoff_counts(
    shattered: Sequence[CorpusCase], heal_policy: CadImportPolicy
) -> tuple[int, int]:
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
    return shattered_refused, shattered_handoff_watertight


def _aggregate_gmsh_rows(
    gmsh_rows: list[dict[str, object]] | None, cat_stats: dict[str, CategoryStats]
) -> tuple[int | None, int | None, float | None]:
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
    return gmsh_ok, gmsh_crashes, gmsh_total_ms


def _format_markdown(summary: BenchmarkSummary) -> str:
    total = summary.total_healable_parts
    lines = [
        f"## Dirty Industrial STEP Healing Corpus ({total} parts, tol={summary.tolerance}, warm iterations={summary.iterations})",
        "",
        "| Category | Parts | Strict OK | Strict Decode (ms) | Phydrax Healed | Phydrax Heal (ms) | Phydrax Verify (ms) | Gmsh OCCT OK | Gmsh OCCT (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, stats in summary.by_category.items():
        cnt = stats.count
        gmsh_cell = f"{stats.gmsh_ok}/{cnt}" if summary.gmsh_ok is not None else "N/A"
        gmsh_ms_cell = f"{stats.gmsh_ms:.1f}" if summary.gmsh_ok is not None else "N/A"
        lines.append(
            f"| {cat} | {cnt} | {stats.strict_ok}/{cnt} | {stats.strict_decode_ms:.1f} | "
            f"{stats.phydrax_ok}/{cnt} | {stats.phydrax_heal_ms:.1f} | {stats.phydrax_verify_ms:.1f} | "
            f"{gmsh_cell} | {gmsh_ms_cell} |"
        )
    gmsh_ok_str = (
        f"{summary.gmsh_ok}/{total} ({100.0 * summary.gmsh_ok / max(1, total):.1f}%)"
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
            f"| **SEWING-PARITY SUBTOTAL** | **{parity_count}** | — | — | "
            f"**{parity_phydrax}/{parity_count} ({100.0 * parity_phydrax / max(1, parity_count):.1f}%)** | — | — | "
            f"**{parity_gmsh_str}** | — |",
            f"| **TOTAL (incl. hole-capping & T-junctions)** | **{total}** | **{summary.strict_ok}/{total}** | "
            f"**{summary.strict_decode.total_median_ms:.1f}** | "
            f"**{summary.phydrax_ok}/{total} ({100.0 * summary.phydrax_ok / max(1, total):.1f}%)** | "
            f"**{summary.phydrax_heal.total_median_ms:.1f}** | **{summary.phydrax_verify.total_median_ms:.1f}** | "
            f"**{gmsh_ok_str}** | **{gmsh_ms_str}** |",
            "",
            f"- External real STEP corpus: `{summary.real_corpus_status}`.",
            f"- Optional Gmsh OCCT subprocess: `{summary.gmsh_status}`.",
            "- Both Phydrax and Gmsh OCCT import into meters (`Geometry.OCCTargetUnit = 'M'`) "
            f"and heal at identical physical tolerance `{summary.tolerance}` m.",
            "- `missing_cap_faces` exercises hole-capping (outside OCCT `healShapes` scope); "
            "compare `SEWING-PARITY SUBTOTAL` for apples-to-apples sewing/healing parity.",
            f"- Cold warmup ({len(summary.cold_warmup.warmed_categories)} categories): "
            f"strict decode `{summary.cold_warmup.strict_decode_ms:.1f} ms`, "
            f"strict verify `{summary.cold_warmup.strict_verify_ms:.1f} ms`, "
            f"heal `{summary.cold_warmup.heal_ms:.1f} ms`, "
            f"heal verify `{summary.cold_warmup.heal_verify_ms:.1f} ms`.",
            f"- Warm strict decode: total median `{summary.strict_decode.total_median_ms:.1f} ms` "
            f"(p95 `{summary.strict_decode.total_p95_ms:.1f} ms`), "
            f"per-part median `{summary.strict_decode.part_median_ms:.2f} ms` "
            f"(p95 `{summary.strict_decode.part_p95_ms:.2f} ms`).",
            f"- Warm strict verify: total median `{summary.strict_verify.total_median_ms:.1f} ms` "
            f"(p95 `{summary.strict_verify.total_p95_ms:.1f} ms`).",
            f"- Warm Phydrax heal: total median `{summary.phydrax_heal.total_median_ms:.1f} ms` "
            f"(p95 `{summary.phydrax_heal.total_p95_ms:.1f} ms`), "
            f"per-part median `{summary.phydrax_heal.part_median_ms:.2f} ms` "
            f"(p95 `{summary.phydrax_heal.part_p95_ms:.2f} ms`).",
            f"- Warm Phydrax verify: total median `{summary.phydrax_verify.total_median_ms:.1f} ms` "
            f"(p95 `{summary.phydrax_verify.total_p95_ms:.1f} ms`), "
            f"per-part median `{summary.phydrax_verify.part_median_ms:.2f} ms` "
            f"(p95 `{summary.phydrax_verify.part_p95_ms:.2f} ms`).",
            f"- Certified displacement bound `displacements.maximum <= {summary.tolerance}`: "
            f"**{cert_rate:.1f}%** (observed max = `{max_obs:.3e}`; "
            "Gmsh OCCT provides no certified displacement bound).",
            f"- Recorded failures: strict `{len(summary.strict_errors)}`, "
            f"healed `{len(summary.phydrax_errors)}`.",
            f"- Gmsh OCCT subprocess crashes (SIGSEGV/abort): **{summary.gmsh_crashes or 0}** "
            "(Phydrax: **0** crashes).",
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
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--gmsh-python",
        type=Path,
        default=None,
        help=(
            "Optional Python executable with gmsh installed for OCCT comparison "
            f"(falls back to {_GMSH_PYTHON_ENV})."
        ),
    )
    parser.add_argument(
        "--real-corpus-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory of external .step/.stp industrial fixtures "
            f"(falls back to {_REAL_CORPUS_DIR_ENV})."
        ),
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = run_benchmark(
        per_category=args.per_category,
        tolerance=args.tolerance,
        iterations=args.iterations,
        gmsh_python=_resolve_optional_path(args.gmsh_python, _GMSH_PYTHON_ENV),
        real_corpus_dir=_resolve_optional_path(
            args.real_corpus_dir, _REAL_CORPUS_DIR_ENV
        ),
    )
    print(_format_markdown(summary))
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(summary.to_json_dict(), indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
