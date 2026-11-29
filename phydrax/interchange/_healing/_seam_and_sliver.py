#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Periodic band seam insertion, T-junction edge splitting, and sliver pruning."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import pi

import numpy as np

from ...geometry.brep._boolean_core import PeriodicPCurve
from ...geometry.brep._patches import (
    AbstractSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
    SurfaceIsoparametricCurve,
    TorusPatch,
)
from .._cad_certification import certify_curve_pair_hausdorff_interval
from .._cad_curves import curve_parameter, eval_curve_host, eval_surface_host
from .._cad_policy import _TWO_PI, CadInterchangeError
from .._cad_stage import CadStage, StagedCoedge, StagedFace
from ._pcurve_recovery import (
    _curve_sample_bbox,
    _project_curve_to_plane,
    _unwrap_surface_base,
)
from ._policy import (
    _effective_healing_tol,
    add_cylinder_seam,
    BRepHealingEntityRecord,
    BRepHealingPolicy,
)


def _surface_point_to_uv(
    patch: AbstractSurfacePatch,
    point: np.ndarray,
    /,
) -> tuple[float, float] | None:
    base = _unwrap_surface_base(patch)
    if isinstance(base, (CylinderPatch, ConePatch)):
        rel = point - np.asarray(base.origin, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        u = float(np.arctan2(float(rel @ e2), float(rel @ e1))) % _TWO_PI
        v = float(rel @ axis) / float(axis @ axis)
        return u, v
    if isinstance(base, TorusPatch):
        rel = point - np.asarray(base.center, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        x = float(rel @ e1)
        y = float(rel @ e2)
        z = float(rel @ axis)
        u = float(np.arctan2(y, x)) % _TWO_PI
        rho = float(np.hypot(x, y)) - float(base.major_radius)
        v = float(np.arctan2(z, rho)) % _TWO_PI
        return u, v
    return None


def _split_stage_edge_at_parameters(
    stage: CadStage,
    edge_idx: int,
    split_items: Sequence[tuple[float, int]],
    e_labels: dict[int, str],
    /,
) -> list[int]:
    """Split ``edge_idx`` at ordered interior ``(param, vertex_idx)`` points."""
    curve_idx = stage.edge_curves[edge_idx]
    t0, t1 = stage.edge_ranges[edge_idx]
    v_start, v_end = stage.edge_vertices[edge_idx]
    ordered = sorted(split_items, key=lambda item: item[0])
    chain_params = [t0, *(item[0] for item in ordered), t1]
    chain_verts = [v_start, *(item[1] for item in ordered), v_end]
    label = e_labels.get(edge_idx, f"edge:{edge_idx}")

    stage.native_phases.pop(edge_idx, None)
    new_edges: list[int] = []
    for seg_i in range(len(chain_params) - 1):
        a, b = chain_params[seg_i], chain_params[seg_i + 1]
        va, vb = chain_verts[seg_i], chain_verts[seg_i + 1]
        if seg_i == 0:
            child = edge_idx
            stage.edge_ranges[child] = (a, b)
            stage.edge_vertices[child] = (va, vb)
        else:
            child = len(stage.edge_curves)
            stage.edge_curves.append(curve_idx)
            stage.edge_ranges.append((a, b))
            stage.edge_vertices.append((va, vb))
            sub_label = f"{label}:split:{seg_i}"
            stage.provenance.append((f"edge:{child}", sub_label))
            e_labels[child] = sub_label
        new_edges.append(child)

    for face in stage.faces:
        updated_loops: list[list[StagedCoedge]] = []
        for loop in face.loops:
            new_loop: list[StagedCoedge] = []
            for coedge in loop:
                if coedge.edge != edge_idx:
                    new_loop.append(coedge)
                    continue
                seq = new_edges if coedge.sense > 0 else list(reversed(new_edges))
                for child in seq:
                    new_loop.append(replace(coedge, edge=child))
            updated_loops.append(new_loop)
        face.loops = updated_loops
    return new_edges


def _band_has_exact_periodic_support(stage: CadStage, face: StagedFace, /) -> bool:
    try:
        if stage._periodic_band(face) is not None:
            return True
    except (CadInterchangeError, ValueError):
        pass
    if all(len(loop) == 1 for loop in face.loops):
        rings = [loop[0] for loop in face.loops]
        if all(
            stage.edge_curves[r.edge] >= 0
            and stage.edge_vertices[r.edge][0] == stage.edge_vertices[r.edge][1]
            and stage.edge_ranges[r.edge][1] == stage.edge_ranges[r.edge][0] + _TWO_PI
            and stage._ring_frame_phase(
                face.patch, stage.curves[stage.edge_curves[r.edge]]
            )
            is not None
            for r in rings
        ):
            return True
    return False


def _match_or_split_band_vertex(
    stage: CadStage,
    face: StagedFace,
    u_seam: float,
    tol: float,
    e_labels: dict[int, str],
    /,
) -> tuple[int | None, float | None]:
    patch = face.patch
    loop1 = face.loops[1]
    for c1 in loop1:
        va = stage.edge_vertices[c1.edge][0 if c1.sense > 0 else 1]
        uv_a = _surface_point_to_uv(patch, stage.vertices[va])
        if uv_a is not None:
            du = abs(((uv_a[0] - u_seam + pi) % _TWO_PI) - pi)
            if du <= 1.0e-7:
                return va, uv_a[1]
    for c1 in loop1:
        ei = c1.edge
        ci = stage.edge_curves[ei]
        if ci < 0:
            continue
        curve = stage.curves[ci]
        t0_e, t1_e = stage.edge_ranges[ei]
        mid_pt = eval_curve_host(curve, 0.5 * (t0_e + t1_e))
        uv_mid = _surface_point_to_uv(patch, mid_pt)
        if uv_mid is None:
            continue
        v_cand = uv_mid[1]
        target_pt = eval_surface_host(
            patch, np.asarray(((u_seam, v_cand),), dtype=np.float64)
        )[0]
        t_hit, gap = curve_parameter(curve, target_pt)
        if gap <= max(tol, 1.0e-6):
            period = curve.period
            if period is not None:
                t_hit = t0_e + ((t_hit - t0_e) % period)
            if t0_e + 1.0e-9 < t_hit < t1_e - 1.0e-9:
                v1_match = stage.vertex(target_pt, f"{face.label}:seam-split")
                _split_stage_edge_at_parameters(stage, ei, [(t_hit, v1_match)], e_labels)
                return v1_match, v_cand
    return None, None


def _normalize_band_ring_phases(
    stage: CadStage, rings: tuple[list[StagedCoedge], list[StagedCoedge]], /
) -> None:
    for ring in rings:
        for co in ring:
            e_idx = co.edge
            c_idx = stage.edge_curves[e_idx]
            if (
                c_idx >= 0
                and stage.edge_vertices[e_idx][0] == stage.edge_vertices[e_idx][1]
                and isinstance(stage.curves[c_idx], (CircleCurve, EllipseCurve))
            ):
                r0, r1 = stage.edge_ranges[e_idx]
                if abs((r1 - r0) - _TWO_PI) <= 1.0e-9:
                    if abs(r0) <= 1.0e-12 or abs(r0 - _TWO_PI) <= 1.0e-12:
                        r0 = 0.0
                    elif r0 < 0.0 or r0 >= _TWO_PI:
                        r0 = r0 % _TWO_PI
                    stage.edge_ranges[e_idx] = (r0, r0 + _TWO_PI)
                    stage.native_phase(
                        e_idx, None, None, rational=Fraction.from_float(r0)
                    )


def _insert_periodic_band_seams(
    stage: CadStage,
    policy: BRepHealingPolicy,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> int:
    """Insert missing seams on shifted-phase or split periodic band faces."""
    if not (policy.add_missing_seams or policy.normalize_periodic_seams):
        return 0
    seams_added = 0
    tol = max(stage.tolerance, policy.max_healing_tolerance)

    for face_idx, face in enumerate(stage.faces):
        patch = face.patch
        if patch.periods[0] is None:
            continue
        if len(face.loops) == 0:
            if isinstance(_unwrap_surface_base(patch), (SpherePatch, TorusPatch)):
                face.loops = [stage.natural_loop(patch, face.label)]
                face.outer_known = True
                seams_added += 1
                records.append(
                    BRepHealingEntityRecord(
                        face.label,
                        f"face:{face_idx}",
                        "face",
                        "seam-normalized",
                        0.0,
                        "Added missing natural periodic seam.",
                    )
                )
            continue
        if len(face.loops) != 2 or not isinstance(
            _unwrap_surface_base(patch), (CylinderPatch, ConePatch, TorusPatch)
        ):
            continue
        if _band_has_exact_periodic_support(stage, face):
            continue
        if isinstance(patch, CylinderPatch) and all(
            len(loop) == 1 for loop in face.loops
        ):
            try:
                face.loops = [add_cylinder_seam(stage, patch, face.loops, face.label)]
                face.outer_known = True
                seams_added += 1
                records.append(
                    BRepHealingEntityRecord(
                        face.label,
                        f"face:{face_idx}",
                        "face",
                        "seam-normalized",
                        0.0,
                        "Added exact coaxial cylinder seam.",
                    )
                )
                continue
            except CadInterchangeError:
                pass

        loop0, loop1 = face.loops[0], face.loops[1]
        if not loop0 or not loop1:
            continue
        c0 = loop0[0]
        v0 = stage.edge_vertices[c0.edge][0 if c0.sense > 0 else 1]
        uv0 = _surface_point_to_uv(patch, stage.vertices[v0])
        if uv0 is None:
            continue
        u_seam, v_coord0 = uv0
        v1_match, v_coord1 = _match_or_split_band_vertex(
            stage, face, u_seam, tol, e_labels
        )
        if v1_match is None or v_coord1 is None or abs(v_coord1 - v_coord0) <= 1.0e-12:
            continue

        loop0, loop1 = face.loops[0], face.loops[1]
        pos0 = next(
            (
                i
                for i, c in enumerate(loop0)
                if stage.edge_vertices[c.edge][0 if c.sense > 0 else 1] == v0
            ),
            None,
        )
        pos1 = next(
            (
                i
                for i, c in enumerate(loop1)
                if stage.edge_vertices[c.edge][0 if c.sense > 0 else 1] == v1_match
            ),
            None,
        )
        if pos0 is None or pos1 is None:
            continue
        ring0 = loop0[pos0:] + loop0[:pos0]
        ring1 = loop1[pos1:] + loop1[:pos1]

        lower_v, upper_v = sorted((v_coord0, v_coord1))
        increasing = v_coord0 < v_coord1
        seam_curve = SurfaceIsoparametricCurve(
            patch, 0, u_seam, parameter_range=(lower_v, upper_v)
        )
        seam_label = f"{face.label}:healed-seam"
        seam_edge = stage.edge(
            seam_curve,
            v0 if increasing else v1_match,
            v1_match if increasing else v0,
            seam_label,
            parameter_range=(lower_v, upper_v),
        )
        e_labels[seam_edge] = seam_label
        seam_source = LineCurve((u_seam, 0.0), (0.0, 1.0))

        ring0_u_inc = True
        first_c0 = ring0[0]
        if stage.edge_curves[first_c0.edge] >= 0:
            t_a, t_b = stage.edge_ranges[first_c0.edge]
            t_probe = (
                t_a + 0.1 * (t_b - t_a) if first_c0.sense > 0 else t_b - 0.1 * (t_b - t_a)
            )
            pt_probe = eval_curve_host(
                stage.curves[stage.edge_curves[first_c0.edge]], t_probe
            )
            uv_probe = _surface_point_to_uv(patch, pt_probe)
            if uv_probe is not None:
                ring0_u_inc = ((uv_probe[0] - u_seam) % _TWO_PI) < pi

        seam_sense = 1 if increasing else -1
        sheet_after_r0 = PeriodicPCurve(seam_source, patch, (1 if ring0_u_inc else 0, 0))
        sheet_after_r1 = PeriodicPCurve(seam_source, patch, (0 if ring0_u_inc else 1, 0))
        _normalize_band_ring_phases(stage, (ring0, ring1))
        clean_r0 = [replace(c, pcurve=None) for c in ring0]
        clean_r1 = [replace(c, pcurve=None) for c in ring1]
        face.loops = [
            [
                *clean_r0,
                StagedCoedge(
                    seam_edge, seam_sense, sheet_after_r0, seam_label, origin="absent"
                ),
                *clean_r1,
                StagedCoedge(
                    seam_edge, -seam_sense, sheet_after_r1, seam_label, origin="absent"
                ),
            ]
        ]
        face.outer_known = True
        seams_added += 1
        records.append(
            BRepHealingEntityRecord(
                face.label,
                f"face:{face_idx}",
                "face",
                "seam-normalized",
                0.0,
                f"Inserted shifted-phase periodic seam at u={u_seam:.6g}.",
            )
        )
    return seams_added


def _split_t_junction_open_edges(
    stage: CadStage,
    max_tolerance: float,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[float, dict[int, float]]:
    """Split open edges where another boundary vertex lands strictly inside the edge."""
    if max_tolerance <= 0.0:
        return 0.0, {}
    edge_uses: dict[int, int] = defaultdict(int)
    for face in stage.faces:
        for loop in face.loops:
            for coedge in loop:
                edge_uses[coedge.edge] += 1
    open_edges = [
        e
        for e, count in sorted(edge_uses.items())
        if count == 1
        and stage.edge_curves[e] >= 0
        and stage.edge_vertices[e][0] != stage.edge_vertices[e][1]
    ]
    if len(open_edges) < 2:
        return 0.0, {}
    bverts = sorted({v for e in open_edges for v in stage.edge_vertices[e]})
    bvert_pts = np.asarray([stage.vertices[v] for v in bverts], dtype=np.float64)
    tol_sq = max_tolerance * max_tolerance
    max_disp = 0.0
    split_vertex_disp: dict[int, float] = {}
    splits_by_edge: dict[int, list[tuple[float, int]]] = {}

    for e in open_edges:
        va, vb = stage.edge_vertices[e]
        pa, pb = stage.vertices[va], stage.vertices[vb]
        curve = stage.curves[stage.edge_curves[e]]
        t0, t1 = stage.edge_ranges[e]
        span = t1 - t0
        if span <= 0.0:
            continue
        box = _curve_sample_bbox(curve, t0, t1)
        lo = box[0] - max_tolerance
        hi = box[1] + max_tolerance
        # Vectorized AABB candidate filter instead of scanning all boundary vertices in Python.
        in_box = np.all((bvert_pts >= lo[None, :]) & (bvert_pts <= hi[None, :]), axis=1)
        cand_indices = np.flatnonzero(in_box)
        if cand_indices.size == 0:
            continue
        found: list[tuple[float, int]] = []
        for pos in cand_indices.tolist():
            vc = bverts[pos]
            if vc == va or vc == vb:
                continue
            pc = bvert_pts[pos]
            da = pc - pa
            db = pc - pb
            if float(da @ da) <= tol_sq or float(db @ db) <= tol_sq:
                continue
            try:
                t_hit, gap = curve_parameter(curve, pc)
            except (TypeError, ValueError):
                continue
            if gap > max_tolerance:
                continue
            if curve.period is not None:
                t_hit = t0 + ((t_hit - t0) % curve.period)
            if t0 + 1.0e-9 * span < t_hit < t1 - 1.0e-9 * span:
                found.append((t_hit, vc))
                max_disp = max(max_disp, gap)
                split_vertex_disp[vc] = max(split_vertex_disp.get(vc, 0.0), gap)
        if found:
            splits_by_edge[e] = found

    for e, split_items in sorted(splits_by_edge.items()):
        split_items.sort(key=lambda item: item[0])
        deduped: list[tuple[float, int]] = []
        for t_hit, vc in split_items:
            if not deduped or abs(t_hit - deduped[-1][0]) > 1.0e-9:
                deduped.append((t_hit, vc))
        if deduped:
            _split_stage_edge_at_parameters(stage, e, deduped, e_labels)
            edge_split_disp = max(
                (split_vertex_disp.get(vc, 0.0) for _, vc in deduped), default=0.0
            )
            records.append(
                BRepHealingEntityRecord(
                    e_labels.get(e, f"edge:{e}"),
                    f"edge:{e}",
                    "edge",
                    "edge-stitched",
                    edge_split_disp,
                    f"Split open T-junction edge at {len(deduped)} interior boundary vertices.",
                )
            )
    return max_disp, split_vertex_disp


# ------------------------------------------- Collapsed Edge & Sliver Pruning


def _find_collapsed_edges(stage: CadStage, tol: float, /) -> set[int]:
    collapsed: set[int] = set()
    for ei, cidx in enumerate(stage.edge_curves):
        if cidx < 0:
            continue
        v0, v1 = stage.edge_vertices[ei]
        if v0 != v1:
            continue
        curve = stage.curves[cidx]
        t0, t1 = stage.edge_ranges[ei]
        if abs(t1 - t0) < 1.0e-12:
            collapsed.add(ei)
        elif not isinstance(curve, (CircleCurve, EllipseCurve)):
            const_pt = LineCurve(stage.vertices[v0].copy(), np.zeros(3, dtype=np.float64))
            try:
                disp = certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, const_pt, 0.0, 1.0, target_tolerance=tol
                )
            except ValueError:
                disp = float("inf")
            if disp <= tol:
                collapsed.add(ei)
    return collapsed


def _check_face_sliver(
    stage: CadStage, face: StagedFace, tol: float, /
) -> tuple[bool, float, tuple[int, int, int] | None]:
    if not face.loops:
        return True, 0.0, None
    if len(face.loops) != 1:
        return False, 0.0, None
    loop = face.loops[0]
    if len(loop) == 1:
        e0 = loop[0].edge
        c0 = stage.edge_curves[e0]
        if c0 < 0:
            return True, 0.0, None
        if not isinstance(stage.curves[c0], (CircleCurve, EllipseCurve)):
            t0, t1 = stage.edge_ranges[e0]
            v0 = stage.edge_vertices[e0][0]
            const_pt = LineCurve(stage.vertices[v0].copy(), np.zeros(3, dtype=np.float64))
            try:
                sep = certify_curve_pair_hausdorff_interval(
                    stage.curves[c0], t0, t1, const_pt, 0.0, 1.0, target_tolerance=tol
                )
            except ValueError:
                sep = float("inf")
            if sep <= tol:
                return True, sep, None
        return False, 0.0, None
    if len(loop) == 2:
        e_keep, e_drop = loop[0].edge, loop[1].edge
        ck, cd = stage.edge_curves[e_keep], stage.edge_curves[e_drop]
        vk = stage.edge_vertices[e_keep]
        vd = stage.edge_vertices[e_drop]
        if ck >= 0 and cd >= 0 and set(vk) == set(vd) and e_keep != e_drop:
            rel = 1 if vk == vd else -1
            k0, k1 = stage.edge_ranges[e_keep]
            d0, d1 = stage.edge_ranges[e_drop]
            try:
                sep = certify_curve_pair_hausdorff_interval(
                    stage.curves[ck],
                    k0,
                    k1,
                    stage.curves[cd],
                    d0,
                    d1,
                    reversed_b=(rel < 0),
                    target_tolerance=tol,
                )
            except ValueError:
                sep = float("inf")
            if sep <= tol:
                return True, sep, (e_drop, e_keep, rel)
    return False, 0.0, None


def _compact_stage_faces(stage: CadStage, dropped_faces: set[int], /) -> dict[int, int]:
    if not dropped_faces:
        return {i: i for i in range(len(stage.faces))}
    old_to_new: dict[int, int] = {}
    kept_faces: list[StagedFace] = []
    for fi, face in enumerate(stage.faces):
        if fi not in dropped_faces:
            old_to_new[fi] = len(kept_faces)
            kept_faces.append(face)
    stage.faces = kept_faces

    new_shells: list[tuple[list[int], bool]] = []
    new_sh_orients: dict[int, list[int]] = {}
    old_shell_to_new: dict[int, int] = {}
    for sh_idx, (sfaces, is_closed) in enumerate(stage.shells):
        sorients = stage.shell_orientations.get(sh_idx, [1] * len(sfaces))
        nf_list: list[int] = []
        no_list: list[int] = []
        for fi, so in zip(sfaces, sorients, strict=True):
            if fi in old_to_new:
                nf_list.append(old_to_new[fi])
                no_list.append(so)
        if nf_list:
            new_sh = len(new_shells)
            old_shell_to_new[sh_idx] = new_sh
            new_shells.append((nf_list, is_closed))
            new_sh_orients[new_sh] = no_list
    stage.shells = new_shells
    stage.shell_orientations = new_sh_orients
    stage.solids = [
        [old_shell_to_new[sh] for sh in solid if sh in old_shell_to_new]
        for solid in stage.solids
    ]
    stage.solids = [solid for solid in stage.solids if solid]
    if stage.assembly_graph is not None and stage.assembly_graph.solid_count != len(
        stage.solids
    ):
        stage.assembly_graph = None
    return old_to_new


def _compact_stage_edges(stage: CadStage, /) -> dict[int, int]:
    referenced_edges = {
        co.edge for face in stage.faces for loop in face.loops for co in loop
    }
    if len(referenced_edges) >= len(stage.edge_curves):
        return {i: i for i in range(len(stage.edge_curves))}
    old_edge_to_new: dict[int, int] = {}
    new_edge_curves: list[int] = []
    new_edge_ranges: list[tuple[float, float]] = []
    new_edge_vertices: list[tuple[int, int]] = []
    for old_ei in range(len(stage.edge_curves)):
        if old_ei not in referenced_edges:
            continue
        new_ei = len(new_edge_curves)
        old_edge_to_new[old_ei] = new_ei
        new_edge_curves.append(stage.edge_curves[old_ei])
        new_edge_ranges.append(stage.edge_ranges[old_ei])
        new_edge_vertices.append(stage.edge_vertices[old_ei])
    stage.edge_curves = new_edge_curves
    stage.edge_ranges = new_edge_ranges
    stage.edge_vertices = new_edge_vertices
    for face in stage.faces:
        face.loops = [
            [replace(co, edge=old_edge_to_new[co.edge]) for co in loop]
            for loop in face.loops
        ]
    stage.native_phases = {
        old_edge_to_new[ei]: val
        for ei, val in stage.native_phases.items()
        if ei in old_edge_to_new
    }
    updated_prov: list[tuple[str, str]] = []
    for key, val in stage.provenance:
        if key.startswith("edge:"):
            old_idx = int(key.split(":", 1)[1])
            if old_idx in old_edge_to_new:
                updated_prov.append((f"edge:{old_edge_to_new[old_idx]}", val))
        else:
            updated_prov.append((key, val))
    stage.provenance = updated_prov
    return old_edge_to_new


def _prune_collapsed_edges_and_slivers(
    stage: CadStage,
    policy: BRepHealingPolicy,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, int, float, dict[int, int], dict[int, int]]:
    """Strip zero-length edges from vertex merges and remove certified collapsed sliver faces."""
    if not (
        policy.collapse_micro_edges
        or policy.remove_sliver_faces
        or policy.stitch_gapped_topology
    ):
        return (
            0,
            0,
            0.0,
            {i: i for i in range(len(stage.faces))},
            {i: i for i in range(len(stage.edge_curves))},
        )

    tol = _effective_healing_tol(stage, policy)
    collapsed_edges = _find_collapsed_edges(stage, tol)
    collapsed_count = 0
    if collapsed_edges:
        used_collapsed: set[int] = set()
        for face in stage.faces:
            updated_loops: list[list[StagedCoedge]] = []
            for loop in face.loops:
                kept_loop: list[StagedCoedge] = []
                for co in loop:
                    if co.edge in collapsed_edges:
                        used_collapsed.add(co.edge)
                        continue
                    kept_loop.append(co)
                if kept_loop:
                    updated_loops.append(kept_loop)
            face.loops = updated_loops
        collapsed_count = len(used_collapsed)
        for ei in sorted(used_collapsed):
            records.append(
                BRepHealingEntityRecord(
                    e_labels.get(ei, f"edge:{ei}"),
                    None,
                    "edge",
                    "micro-edge-collapsed",
                    0.0,
                    "Stripped zero-length edge collapsed during topology healing.",
                )
            )

    # Pre-index edge -> incident faces so sliver edge merging touches only adjacent faces.
    edge_to_faces: dict[int, set[int]] = defaultdict(set)
    for fi, face in enumerate(stage.faces):
        for loop in face.loops:
            for co in loop:
                edge_to_faces[co.edge].add(fi)

    dropped_faces: set[int] = set()
    max_refit_gap = 0.0
    changed = True
    while changed:
        changed = False
        for fi, face in enumerate(stage.faces):
            if fi in dropped_faces:
                continue
            is_sliver, sliver_disp, merge_pair = _check_face_sliver(stage, face, tol)
            if not is_sliver:
                continue
            dropped_faces.add(fi)
            changed = True
            max_refit_gap = max(max_refit_gap, sliver_disp)
            if face.loops:
                records.append(
                    BRepHealingEntityRecord(
                        face.label,
                        None,
                        "face",
                        "sliver-face-removed",
                        sliver_disp,
                        "Removed collapsed sliver face and stitched opposing neighbor edges.",
                    )
                )
            if merge_pair is not None:
                e_drop, e_keep, rel = merge_pair
                keep_curve = stage.curves[stage.edge_curves[e_keep]]
                k0, k1 = stage.edge_ranges[e_keep]
                for fj in tuple(edge_to_faces.get(e_drop, ())):
                    if fj in dropped_faces:
                        continue
                    other = stage.faces[fj]
                    for oloop in other.loops:
                        for cj, oco in enumerate(oloop):
                            if oco.edge != e_drop:
                                continue
                            new_sense = oco.sense * rel
                            if isinstance(other.patch, PlanePatch):
                                new_pc, gap = _project_curve_to_plane(
                                    other.patch,
                                    keep_curve,
                                    k0,
                                    k1,
                                    max_tolerance=max(tol, 1.0e-9),
                                    source_entity=oco.label,
                                )
                                max_refit_gap = max(max_refit_gap, gap)
                            else:
                                new_pc = None
                            oloop[cj] = replace(
                                oco,
                                edge=e_keep,
                                sense=new_sense,
                                pcurve=new_pc,
                                origin="recovered",
                            )
                    edge_to_faces[e_keep].add(fj)
                edge_to_faces.pop(e_drop, None)

    old_to_new = _compact_stage_faces(stage, dropped_faces)
    old_edge_to_new = _compact_stage_edges(stage)

    if dropped_faces or collapsed_edges:
        refreshed_shells: list[tuple[list[int], bool]] = []
        for sfaces, was_closed in stage.shells:
            e_inc: dict[int, int] = defaultdict(int)
            for fi in sfaces:
                for loop in stage.faces[fi].loops:
                    for co in loop:
                        if stage.edge_curves[co.edge] >= 0:
                            e_inc[co.edge] += 1
            now_closed = bool(e_inc) and all(cnt == 2 for cnt in e_inc.values())
            refreshed_shells.append((sfaces, now_closed or (was_closed and not e_inc)))
        stage.shells = refreshed_shells
        if (
            not stage.solids
            and stage.shells
            and all(closed for _, closed in stage.shells)
        ):
            stage.solids = [[idx] for idx in range(len(stage.shells))]

    return collapsed_count, len(dropped_faces), max_refit_gap, old_to_new, old_edge_to_new
