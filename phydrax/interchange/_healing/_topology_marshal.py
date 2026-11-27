#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Marshaling and unmarshaling between ``CadStage`` and ``NativeBrepSession``."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from math import floor, isfinite
from typing import Literal, TYPE_CHECKING

import numpy as np

from ...geometry.brep._patches import (
    AbstractCurve,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from .._cad_certification import certify_curve_pair_hausdorff_interval
from .._cad_curves import curve_parameter, eval_curve_host, natural_box, recover_pcurve
from .._cad_policy import _TWO_PI
from .._cad_stage import CadStage, StagedCoedge
from ._pcurve_recovery import (
    _align_loop_periodic_pcurves,
    _build_shared_pcurve_model,
    _eval_curve_np,
    _project_curve_to_plane,
    _recover_certified_pcurve_with_model,
    _refit_edge_curve_to_vertices,
    _reverse_staged_loop,
    _signed_uv_area,
)
from ._policy import (
    _effective_healing_tol,
    BRepHealingDefect,
    BRepHealingEntityRecord,
    BRepHealingFailure,
    BRepHealingPolicy,
)


if TYPE_CHECKING:
    from ..._meshcore import CadModel, NativeBrepSession, NativeBrepTopology


def _build_stage_cad_model_and_maps(
    stage: CadStage, /
) -> tuple[
    CadModel | None,
    list[int],
    list[int],
    dict[int, list[int]],
    dict[int, list[int]],
]:
    """Build native ``CadModel`` + node maps for all stage surfaces and 3D curves."""
    from ...meshing.providers._native_cad_bundle import (
        _issues,
        _NodeBank,
        _Tables,
        CadBundleSupportError,
    )

    ne = len(stage.edge_curves)
    nf = len(stage.faces)
    bank = _NodeBank()
    tables = _Tables(np.zeros((1, 3), dtype=np.float64))
    face_cad_nodes: list[int] = [-1] * nf
    edge_cad_nodes: list[int] = [-1] * ne
    face_node_to_orig: dict[int, list[int]] = defaultdict(list)
    edge_node_to_orig: dict[int, list[int]] = defaultdict(list)
    try:
        for fi, face in enumerate(stage.faces):
            snode = bank.node(face.patch)
            tables.surfaces.append(face.patch)
            tables.surface_nodes.append(snode)
            tables.surface_orientations.append(1)
            face_cad_nodes[fi] = snode
            face_node_to_orig[snode].append(fi)
        for ei, cidx in enumerate(stage.edge_curves):
            if cidx < 0:
                continue
            curve = stage.curves[cidx]
            cnode = bank.node(curve)
            tables.curve_nodes.append(cnode)
            tables.curve_corners.append((0, 0))
            tables.curve_ranges.append(stage.edge_ranges[ei])
            edge_cad_nodes[ei] = cnode
            edge_node_to_orig[cnode].append(ei)
        found = _issues(bank, [*tables.surface_nodes, *tables.curve_nodes], [])
        if found:
            return None, [], [], {}, {}
        return (
            tables.model(bank),
            edge_cad_nodes,
            face_cad_nodes,
            dict(edge_node_to_orig),
            dict(face_node_to_orig),
        )
    except (CadBundleSupportError, TypeError, ValueError):
        return None, [], [], {}, {}


def _marshal_stage_to_native_session(
    stage: CadStage,
    /,
) -> tuple[
    NativeBrepSession,
    list[int],
    dict[int, list[int]] | None,
    dict[int, list[int]] | None,
]:
    """Build a ``NativeBrepSession`` from ``CadStage`` with 3D-aligned loops."""
    from ..._meshcore import NativeBrepSession

    nv = len(stage.vertices)
    ne = len(stage.edge_curves)
    nf = len(stage.faces)

    vp = np.asarray(stage.vertices, dtype=np.float64).reshape((nv, 3))
    ev = np.asarray(stage.edge_vertices, dtype=np.int32).reshape((ne, 2))
    er = np.asarray(stage.edge_ranges, dtype=np.float64).reshape((ne, 2))
    ed = np.asarray(
        [1 if stage.edge_curves[e] < 0 else 0 for e in range(ne)], dtype=np.uint8
    )

    (
        cad_model,
        edge_cad_nodes,
        face_cad_nodes,
        edge_map,
        face_map,
    ) = _build_stage_cad_model_and_maps(stage)
    if cad_model is not None:
        ecn = np.asarray(edge_cad_nodes, dtype=np.int32)
        face_surface_nodes_arr = np.asarray(face_cad_nodes, dtype=np.int32)
        edge_node_to_orig: dict[int, list[int]] | None = edge_map
        face_node_to_orig: dict[int, list[int]] | None = face_map
    else:
        ecn = np.asarray(
            [-1 if stage.edge_curves[e] < 0 else e for e in range(ne)],
            dtype=np.int32,
        )
        face_surface_nodes_arr = np.arange(nf, dtype=np.int32)
        edge_node_to_orig = None
        face_node_to_orig = None

    face_shell_orient = [1] * nf
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        sh_orients = stage.shell_orientations.get(sh_idx, [1] * len(sh_faces))
        for fi, so in zip(sh_faces, sh_orients, strict=True):
            face_shell_orient[fi] = int(so)

    ce_edges: list[int] = []
    ce_senses: list[int] = []
    ce_uv_offsets: list[int] = [0]
    ce_uv_pts: list[np.ndarray] = []
    loop_faces: list[int] = []
    loop_co_offsets: list[int] = [0]
    loop_is_outer: list[int] = []
    face_orients: list[int] = []
    face_loop_offsets: list[int] = [0]
    face_periods = np.zeros((nf, 2), dtype=np.float64)
    face_uv_domains = np.zeros((nf, 4), dtype=np.float64)
    face_is_planar = np.zeros((nf,), dtype=np.uint8)
    face_plane_normals = np.zeros((nf, 3), dtype=np.float64)
    face_plane_offsets = np.zeros((nf,), dtype=np.float64)
    face_bboxes = np.zeros((nf, 6), dtype=np.float64)

    for fi, face in enumerate(stage.faces):
        eff = 1 if (face.orientation * face_shell_orient[fi]) >= 0 else -1
        face_orients.append(1)
        for axis, p in enumerate(face.patch.periods):
            face_periods[fi, axis] = 0.0 if p is None else float(p)

        has_curved_boundary = False
        all_uv: list[np.ndarray] = []
        all_3d: list[np.ndarray] = []
        for li, raw_loop in enumerate(face.loops):
            loop = raw_loop if eff > 0 else _reverse_staged_loop(raw_loop)
            for coedge in loop:
                ce_edges.append(coedge.edge)
                ce_senses.append(1 if coedge.sense > 0 else -1)
                t0, t1 = stage.edge_ranges[coedge.edge]
                ts = np.linspace(t0, t1, 5, dtype=np.float64)
                if coedge.sense < 0:
                    ts = ts[::-1]
                if coedge.pcurve is not None:
                    uvs = _eval_curve_np(coedge.pcurve, ts).reshape((-1, 2))
                    ce_uv_pts.append(uvs)
                    all_uv.append(uvs)
                    ce_uv_offsets.append(ce_uv_offsets[-1] + uvs.shape[0])
                else:
                    ce_uv_offsets.append(ce_uv_offsets[-1])
                cidx = stage.edge_curves[coedge.edge]
                if cidx >= 0:
                    curve = stage.curves[cidx]
                    if not isinstance(curve, (LineCurve, ExactLineCurve)):
                        has_curved_boundary = True
                    pts3 = _eval_curve_np(curve, ts).reshape((-1, 3))
                    all_3d.append(pts3)
                else:
                    v_deg = stage.edge_vertices[coedge.edge][0]
                    all_3d.append(vp[v_deg : v_deg + 1])
            loop_faces.append(fi)
            loop_co_offsets.append(len(ce_edges))
            loop_is_outer.append(1 if li == 0 else 0)
        face_loop_offsets.append(len(loop_faces))

        if all_uv:
            uv_cat = np.concatenate(all_uv, axis=0)
            face_uv_domains[fi] = (
                float(np.min(uv_cat[:, 0])),
                float(np.max(uv_cat[:, 0])),
                float(np.min(uv_cat[:, 1])),
                float(np.max(uv_cat[:, 1])),
            )
        else:
            nat = natural_box(face.patch)
            face_uv_domains[fi] = (
                float(nat[0, 0]) if isfinite(float(nat[0, 0])) else 0.0,
                float(nat[1, 0]) if isfinite(float(nat[1, 0])) else 1.0,
                float(nat[0, 1]) if isfinite(float(nat[0, 1])) else 0.0,
                float(nat[1, 1]) if isfinite(float(nat[1, 1])) else 1.0,
            )

        is_two_edge_curved_lens = (
            len(face.loops) == 1 and len(face.loops[0]) <= 2 and has_curved_boundary
        )
        if isinstance(face.patch, PlanePatch) and not is_two_edge_curved_lens:
            face_is_planar[fi] = 1
            e1 = np.asarray(face.patch.first_axis, dtype=np.float64)
            e2 = np.asarray(face.patch.second_axis, dtype=np.float64)
            n = np.cross(e1, e2)
            n_norm = float(np.linalg.norm(n))
            if n_norm > 0.0:
                n = (eff * n) / n_norm
            face_plane_normals[fi] = n
            face_plane_offsets[fi] = float(
                n @ np.asarray(face.patch.origin, dtype=np.float64)
            )
        if all_3d:
            p_cat = np.concatenate(all_3d, axis=0)
            face_bboxes[fi, :3] = np.min(p_cat, axis=0)
            face_bboxes[fi, 3:] = np.max(p_cat, axis=0)

    uv_flat = (
        np.concatenate(ce_uv_pts, axis=0)
        if ce_uv_pts
        else np.zeros((0, 2), dtype=np.float64)
    )
    session = NativeBrepSession.from_topology(
        vertex_points=vp,
        edge_vertices=ev,
        coedge_edges=np.asarray(ce_edges, dtype=np.int32),
        coedge_senses=np.asarray(ce_senses, dtype=np.int8),
        loop_faces=np.asarray(loop_faces, dtype=np.int32),
        loop_coedge_offsets=np.asarray(loop_co_offsets, dtype=np.int64),
        loop_is_outer=np.asarray(loop_is_outer, dtype=np.uint8),
        face_orientations=np.asarray(face_orients, dtype=np.int8),
        face_loop_offsets=np.asarray(face_loop_offsets, dtype=np.int64),
        edge_curve_nodes=ecn,
        edge_ranges=er,
        edge_degenerate=ed,
        coedge_uv_offsets=np.asarray(ce_uv_offsets, dtype=np.int64),
        coedge_uv_points=uv_flat,
        face_surface_nodes=face_surface_nodes_arr,
        face_periods=face_periods,
        face_uv_domains=face_uv_domains,
        face_is_planar=face_is_planar,
        face_plane_normals=face_plane_normals,
        face_plane_offsets=face_plane_offsets,
        face_bboxes=face_bboxes,
        reconstruct_shells=True,
        cad_model=cad_model,
    )
    return session, face_shell_orient, edge_node_to_orig, face_node_to_orig


def _resolve_orig_edge_index(
    orig_stage: CadStage,
    raw_node: int,
    t0: float,
    t1: float,
    p0: np.ndarray,
    p1: np.ndarray,
    edge_node_to_orig: dict[int, list[int]] | None,
    /,
) -> int:
    """Resolve exported ``edge_curve_nodes[ei]`` back to original stage edge index."""
    if raw_node < 0:
        return -1
    if edge_node_to_orig is None:
        return raw_node
    cands = edge_node_to_orig.get(raw_node)
    if not cands:
        raise ValueError(
            f"Exported edge curve node {raw_node} has no original edge provenance."
        )
    if len(cands) == 1:
        return cands[0]
    best_e = cands[0]
    best_score = float("inf")
    for cand in cands:
        ot0, ot1 = orig_stage.edge_ranges[cand]
        ov0, ov1 = orig_stage.edge_vertices[cand]
        op0, op1 = orig_stage.vertices[ov0], orig_stage.vertices[ov1]
        range_err = abs(ot0 - t0) + abs(ot1 - t1)
        fwd_err = float(np.linalg.norm(op0 - p0) + np.linalg.norm(op1 - p1))
        rev_err = float(np.linalg.norm(op0 - p1) + np.linalg.norm(op1 - p0))
        score = range_err + min(fwd_err, rev_err)
        if score < best_score:
            best_score = score
            best_e = cand
    return best_e


def _resolve_orig_face_index(
    orig_stage: CadStage,
    raw_node: int,
    used_orig_faces: set[int],
    face_orig_edges: set[int],
    face_node_to_orig: dict[int, list[int]] | None,
    /,
) -> int:
    """Resolve exported ``face_surface_nodes[fi]`` back to original stage face index."""
    if face_node_to_orig is None:
        return raw_node
    cands = face_node_to_orig.get(raw_node)
    if not cands:
        raise ValueError(
            f"Exported face surface node {raw_node} has no original face provenance."
        )
    if len(cands) == 1:
        return cands[0]
    best_f = cands[0]
    best_score = (-1, -1)
    for cand in cands:
        orig_edges = {co.edge for loop in orig_stage.faces[cand].loops for co in loop}
        overlap = len(orig_edges & face_orig_edges)
        fresh = 1 if cand not in used_orig_faces else 0
        score = (fresh, overlap)
        if score > best_score:
            best_score = score
            best_f = cand
    return best_f


def _select_matching_pcurve(
    cands: list[tuple[int, AbstractCurve, str]],
    sense: int,
    target_uv_mid: np.ndarray | None,
    edge_range_pair: tuple[float, float],
    /,
) -> AbstractCurve:
    """Pick the matching sheet p-curve for a coedge (distinguishing seam sides)."""
    if len(cands) == 1:
        return cands[0][1]
    if target_uv_mid is not None:
        mid_t = 0.5 * (edge_range_pair[0] + edge_range_pair[1])
        best_pc = cands[0][1]
        best_dist = float("inf")
        ts = np.asarray((mid_t,), dtype=np.float64)
        for _, pc, _ in cands:
            uv = _eval_curve_np(pc, ts).reshape((2,))
            dist = float(np.linalg.norm(uv - target_uv_mid))
            if dist < best_dist:
                best_dist = dist
                best_pc = pc
        return best_pc
    for cand_sense, pc, _ in cands:
        if cand_sense == sense:
            return pc
    return cands[0][1]


def _audit_stitched_curved_edge_deviation(
    orig_curve: AbstractCurve,
    ot0: float,
    ot1: float,
    kept_curve: AbstractCurve,
    kt0: float,
    kt1: float,
    reversed_kept: bool,
    tol: float,
    src_label: str,
    /,
) -> float:
    """Verify a dropped curved edge stitched onto ``kept_curve`` stays within ``tol``."""
    sample_ts = np.linspace(ot0, ot1, 9, dtype=np.float64)[1:-1]
    sample_pts = _eval_curve_np(orig_curve, sample_ts).reshape((-1, 3))
    max_sample_dist = 0.0
    for pt in sample_pts:
        try:
            t_hit, gap = curve_parameter(kept_curve, pt)
            if kept_curve.period is not None:
                t_hit = kt0 + ((t_hit - kt0) % kept_curve.period)
            if not (kt0 - 1.0e-9 <= t_hit <= kt1 + 1.0e-9):
                ends = _eval_curve_np(
                    kept_curve, np.asarray((kt0, kt1), dtype=np.float64)
                )
                gap = min(
                    float(np.linalg.norm(pt - ends[0])),
                    float(np.linalg.norm(pt - ends[1])),
                )
        except (TypeError, ValueError):
            dense = _eval_curve_np(
                kept_curve, np.linspace(kt0, kt1, 65, dtype=np.float64)
            )
            gap = float(np.min(np.linalg.norm(dense - pt[None, :], axis=1)))
        max_sample_dist = max(max_sample_dist, gap)
        if gap > tol:
            defect = BRepHealingDefect(
                src_label,
                "tolerance-exceeded",
                gap,
                tol,
                f"Curved edge {src_label} deviates by {gap:.3e} > {tol:.3e} from stitched target curve.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=src_label)
    try:
        cont_sep = certify_curve_pair_hausdorff_interval(
            orig_curve,
            ot0,
            ot1,
            kept_curve,
            kt0,
            kt1,
            reversed_b=reversed_kept,
            target_tolerance=tol,
        )
    except ValueError:
        cont_sep = float("inf")
    if cont_sep <= tol:
        return max(max_sample_dist, cont_sep)
    if type(orig_curve) is type(kept_curve):
        defect = BRepHealingDefect(
            src_label,
            "tolerance-exceeded",
            cont_sep if isfinite(cont_sep) else max_sample_dist,
            tol,
            f"Continuous separation of stitched curved edge {src_label} ({cont_sep:.3e}) exceeds {tol:.3e}.",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity=src_label)
    return max_sample_dist


def _match_healed_vertices(
    orig_stage: CadStage,
    topo: NativeBrepTopology,
    vp_new: np.ndarray,
    edge_orig_idx: list[int],
    tol: float,
    /,
) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Map original vertices to compacted healed vertices using edge incidence + spatial hash."""
    nv = vp_new.shape[0]
    orig_v_to_healed: dict[int, int] = {}
    healed_v_to_origs: dict[int, list[int]] = defaultdict(list)
    for ei, orig_ei in enumerate(edge_orig_idx):
        if orig_ei < 0:
            continue
        hv0, hv1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        ov0, ov1 = orig_stage.edge_vertices[orig_ei]
        op0, op1 = orig_stage.vertices[ov0], orig_stage.vertices[ov1]
        fwd = float(np.linalg.norm(vp_new[hv0] - op0) + np.linalg.norm(vp_new[hv1] - op1))
        rev = float(np.linalg.norm(vp_new[hv0] - op1) + np.linalg.norm(vp_new[hv1] - op0))
        pairs = ((ov0, hv0), (ov1, hv1)) if fwd <= rev else ((ov0, hv1), (ov1, hv0))
        for ov, hv in pairs:
            if ov not in orig_v_to_healed:
                orig_v_to_healed[ov] = hv
                if ov not in healed_v_to_origs[hv]:
                    healed_v_to_origs[hv].append(ov)

    unmatched = [
        ov for ov in range(len(orig_stage.vertices)) if ov not in orig_v_to_healed
    ]
    if not unmatched or nv == 0:
        return orig_v_to_healed, healed_v_to_origs

    search_rad = max(2.0 * tol, 1.0e-9)
    inv_cell = 1.0 / search_rad
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for hv in range(nv):
        pt = vp_new[hv]
        key = (
            floor(float(pt[0]) * inv_cell),
            floor(float(pt[1]) * inv_cell),
            floor(float(pt[2]) * inv_cell),
        )
        buckets[key].append(hv)

    for ov in unmatched:
        op = orig_stage.vertices[ov]
        cx = floor(float(op[0]) * inv_cell)
        cy = floor(float(op[1]) * inv_cell)
        cz = floor(float(op[2]) * inv_cell)
        best_hv = -1
        best_dist = search_rad
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for hv in buckets.get((cx + dx, cy + dy, cz + dz), ()):
                        dist = float(np.linalg.norm(vp_new[hv] - op))
                        if dist <= best_dist:
                            best_dist = dist
                            best_hv = hv
        if best_hv >= 0:
            orig_v_to_healed[ov] = best_hv
            if ov not in healed_v_to_origs[best_hv]:
                healed_v_to_origs[best_hv].append(ov)
    return orig_v_to_healed, healed_v_to_origs


def _audit_dropped_curved_edges(
    orig_stage: CadStage,
    healed: CadStage,
    orig_v_to_healed: dict[int, int],
    orig_e_to_healed: dict[int, int],
    e_labels: dict[int, str],
    tol: float,
    /,
) -> float:
    """Audit dropped curved edges against their stitched or collapsed healed targets."""
    healed_edges_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ei in range(len(healed.edge_curves)):
        if healed.edge_curves[ei] >= 0:
            hv0, hv1 = healed.edge_vertices[ei]
            healed_edges_by_pair[(min(hv0, hv1), max(hv0, hv1))].append(ei)

    max_disp = 0.0
    for orig_ei, cidx in enumerate(orig_stage.edge_curves):
        if cidx < 0 or orig_ei in orig_e_to_healed:
            continue
        ov0, ov1 = orig_stage.edge_vertices[orig_ei]
        hv0 = orig_v_to_healed.get(ov0)
        hv1 = orig_v_to_healed.get(ov1)
        if hv0 is None or hv1 is None:
            continue
        orig_curve = orig_stage.curves[cidx]
        ot0, ot1 = orig_stage.edge_ranges[orig_ei]
        src_label = e_labels.get(orig_ei, f"edge:{orig_ei}")
        if hv0 == hv1:
            if not isinstance(orig_curve, (LineCurve, ExactLineCurve)):
                const_pt = LineCurve(
                    healed.vertices[hv0].copy(), np.zeros(3, dtype=np.float64)
                )
                c_disp = certify_curve_pair_hausdorff_interval(
                    orig_curve, ot0, ot1, const_pt, 0.0, 1.0, target_tolerance=tol
                )
                if c_disp > tol:
                    defect = BRepHealingDefect(
                        src_label,
                        "tolerance-exceeded",
                        c_disp,
                        tol,
                        f"Collapsed curved edge {src_label} deviates from vertex by {c_disp:.3e} > {tol:.3e}.",
                    )
                    raise BRepHealingFailure(
                        defect.message, defects=(defect,), entity=src_label
                    )
                max_disp = max(max_disp, c_disp)
            continue
        cands = healed_edges_by_pair.get((min(hv0, hv1), max(hv0, hv1)), ())
        if not cands:
            continue
        orig_is_curved = not isinstance(orig_curve, (LineCurve, ExactLineCurve))
        best_disp = float("inf")
        best_target: int | None = None
        last_err: BRepHealingFailure | None = None
        for he in cands:
            kept_curve = healed.curves[healed.edge_curves[he]]
            kt0, kt1 = healed.edge_ranges[he]
            if not orig_is_curved and isinstance(kept_curve, (LineCurve, ExactLineCurve)):
                best_disp = 0.0
                best_target = he
                break
            khv0, khv1 = healed.edge_vertices[he]
            reversed_kept = khv0 == hv1 and khv1 == hv0
            try:
                disp = _audit_stitched_curved_edge_deviation(
                    orig_curve,
                    ot0,
                    ot1,
                    kept_curve,
                    kt0,
                    kt1,
                    reversed_kept,
                    tol,
                    src_label,
                )
                if disp < best_disp:
                    best_disp = disp
                    best_target = he
            except BRepHealingFailure as err:
                last_err = err
        if best_target is None and last_err is not None:
            raise last_err
        if best_target is not None:
            orig_e_to_healed[orig_ei] = best_target
            max_disp = max(max_disp, best_disp)
    return max_disp


def _unmarshal_healed_topology(
    orig_stage: CadStage,
    topo: object,
    policy: BRepHealingPolicy,
    e_labels: dict[int, str],
    v_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    edge_node_to_orig: dict[int, list[int]] | None = None,
    face_node_to_orig: dict[int, list[int]] | None = None,
    /,
) -> tuple[CadStage, float, float, bool, dict[str, dict[int, int]]]:
    """Rebuild a ``CadStage`` from healed ``NativeBrepTopology`` and refit carriers."""
    from ..._meshcore import NativeBrepTopology

    if not isinstance(topo, NativeBrepTopology):
        raise TypeError("Expected NativeBrepTopology from NativeBrepSession.")

    tol = _effective_healing_tol(orig_stage, policy)
    healed = CadStage(
        orig_stage.scale,
        orig_stage.fit_policy,
        relative_geometric_tolerance=orig_stage.relative_geometric_tolerance,
        healing_tolerance=policy.max_healing_tolerance,
    )
    healed.assembly_graph = orig_stage.assembly_graph
    healed.natural_boundaries = orig_stage.natural_boundaries

    nv = topo.vertex_points.shape[0]
    ne = topo.edge_vertices.shape[0]
    vp_new = np.asarray(topo.vertex_points, dtype=np.float64).reshape((nv, 3))

    edge_orig_idx: list[int] = []
    for ei in range(ne):
        v0, v1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        raw_node = int(topo.edge_curve_nodes[ei])
        if bool(topo.edge_degenerate[ei]) or raw_node < 0:
            edge_orig_idx.append(-1)
        else:
            edge_orig_idx.append(
                _resolve_orig_edge_index(
                    orig_stage,
                    raw_node,
                    float(topo.edge_ranges[ei, 0]),
                    float(topo.edge_ranges[ei, 1]),
                    vp_new[v0],
                    vp_new[v1],
                    edge_node_to_orig,
                )
            )

    orig_v_to_healed, healed_v_to_origs = _match_healed_vertices(
        orig_stage, topo, vp_new, edge_orig_idx, tol
    )
    for vi in range(nv):
        orig_vs = sorted(healed_v_to_origs.get(vi, ()))
        label = (
            v_labels.get(orig_vs[0], f"vertex:{orig_vs[0]}")
            if orig_vs
            else f"vertex:{vi}"
        )
        healed.vertex(vp_new[vi], label)

    max_edge_disp = 0.0
    edge_refitted = [False] * ne
    healed_e_labels: dict[int, str] = {}
    orig_e_to_healed: dict[int, int] = {}

    for ei in range(ne):
        v0, v1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        orig_ei = edge_orig_idx[ei]
        if bool(topo.edge_degenerate[ei]) or orig_ei < 0:
            healed.degenerate(
                v0, float(topo.edge_ranges[ei, 0]), float(topo.edge_ranges[ei, 1])
            )
            healed_e_labels[ei] = f"degenerate:{ei}"
            continue
        orig_e_to_healed[orig_ei] = ei
        orig_curve = orig_stage.curves[orig_stage.edge_curves[orig_ei]]
        orig_t0, orig_t1 = orig_stage.edge_ranges[orig_ei]
        label = e_labels.get(orig_ei, f"edge:{orig_ei}")
        new_curve, new_t0, new_t1, e_disp = _refit_edge_curve_to_vertices(
            orig_curve,
            orig_t0,
            orig_t1,
            healed.vertices[v0],
            healed.vertices[v1],
            max_tolerance=tol,
            source_entity=label,
        )
        if e_disp > tol and policy.max_healing_tolerance > 0.0:
            defect = BRepHealingDefect(
                label,
                "tolerance-exceeded",
                e_disp,
                tol,
                f"Healed edge displacement {e_disp:.3e} exceeds tolerance {tol:.3e}.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=label)
        if new_curve is not orig_curve or new_t0 != orig_t0 or new_t1 != orig_t1:
            edge_refitted[ei] = True
        max_edge_disp = max(max_edge_disp, e_disp)
        if (
            v0 == v1
            and isinstance(new_curve, (CircleCurve, EllipseCurve))
            and abs((new_t1 - new_t0) - _TWO_PI) <= 1.0e-9
        ):
            if abs(new_t0) <= 1.0e-12 or abs(new_t0 - _TWO_PI) <= 1.0e-12:
                new_t0 = 0.0
            elif new_t0 < 0.0 or new_t0 >= _TWO_PI:
                new_t0 = new_t0 % _TWO_PI
            new_t1 = new_t0 + _TWO_PI
        healed.curves.append(new_curve)
        healed.edge_curves.append(len(healed.curves) - 1)
        healed.edge_ranges.append((new_t0, new_t1))
        healed.edge_vertices.append((v0, v1))
        healed.provenance.append((f"edge:{ei}", label))
        healed_e_labels[ei] = label
        if (
            v0 == v1
            and isinstance(new_curve, (CircleCurve, EllipseCurve))
            and new_t1 == new_t0 + _TWO_PI
        ):
            if orig_ei in orig_stage.native_phases and not edge_refitted[ei]:
                orig_patch, orig_axis, orig_rat = orig_stage.native_phases[orig_ei]
                if new_t0 == float(orig_rat) and 0.0 <= float(orig_rat) < _TWO_PI:
                    healed.native_phase(ei, orig_patch, orig_axis, rational=orig_rat)
                else:
                    healed.native_phase(
                        ei, None, None, rational=Fraction.from_float(new_t0)
                    )
            else:
                healed.native_phase(ei, None, None, rational=Fraction.from_float(new_t0))

    max_edge_disp = max(
        max_edge_disp,
        _audit_dropped_curved_edges(
            orig_stage, healed, orig_v_to_healed, orig_e_to_healed, e_labels, tol
        ),
    )

    max_face_disp, has_curved_native, orig_f_to_healed = _rebuild_healed_faces(
        orig_stage,
        healed,
        topo,
        policy,
        edge_orig_idx,
        edge_refitted,
        healed_e_labels,
        face_node_to_orig,
        tol,
        records,
    )
    _restore_healed_shells_and_solids(orig_stage, healed, topo)

    entity_maps: dict[str, dict[int, int]] = {
        "vertex": orig_v_to_healed,
        "edge": orig_e_to_healed,
        "face": orig_f_to_healed,
        "solid": (
            {i: i for i in range(len(healed.solids))}
            if len(healed.solids) == len(orig_stage.solids)
            else {}
        ),
    }
    return healed, max_edge_disp, max_face_disp, has_curved_native, entity_maps


def _rebuild_healed_faces(
    orig_stage: CadStage,
    healed: CadStage,
    topo: NativeBrepTopology,
    policy: BRepHealingPolicy,
    edge_orig_idx: list[int],
    edge_refitted: list[bool],
    healed_e_labels: dict[int, str],
    face_node_to_orig: dict[int, list[int]] | None,
    tol: float,
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[float, bool, dict[int, int]]:
    orig_pcurves: dict[tuple[int, int], list[tuple[int, AbstractCurve, str]]] = (
        defaultdict(list)
    )
    for ofi, oface in enumerate(orig_stage.faces):
        for oloop in oface.loops:
            for oco in oloop:
                if oco.pcurve is not None:
                    orig_pcurves[(ofi, oco.edge)].append(
                        (oco.sense, oco.pcurve, oco.label)
                    )

    nf = topo.face_orientations.shape[0]
    used_orig_faces: set[int] = set()
    orig_f_to_healed: dict[int, int] = {}
    max_face_disp = 0.0
    has_curved_native = False
    shared_model = _build_shared_pcurve_model(
        [face.patch for face in orig_stage.faces],
        healed.curves,
    )

    for fi in range(nf):
        l_start = int(topo.face_loop_offsets[fi])
        l_end = int(topo.face_loop_offsets[fi + 1])
        face_orig_edges = {
            edge_orig_idx[int(topo.coedge_edges[ci])]
            for li in range(l_start, l_end)
            for ci in range(
                int(topo.loop_coedge_offsets[li]), int(topo.loop_coedge_offsets[li + 1])
            )
            if edge_orig_idx[int(topo.coedge_edges[ci])] >= 0
        }
        orig_fi = _resolve_orig_face_index(
            orig_stage,
            int(topo.face_surface_nodes[fi]),
            used_orig_faces,
            face_orig_edges,
            face_node_to_orig,
        )
        used_orig_faces.add(orig_fi)
        orig_f_to_healed[orig_fi] = fi
        orig_face = orig_stage.faces[orig_fi]
        patch = orig_face.patch
        staged_loops: list[list[StagedCoedge]] = []
        face_own_disp = 0.0

        for li in range(l_start, l_end):
            c_start = int(topo.loop_coedge_offsets[li])
            c_end = int(topo.loop_coedge_offsets[li + 1])
            staged_loop: list[StagedCoedge] = []
            for ci in range(c_start, c_end):
                ei = int(topo.coedge_edges[ci])
                sense = 1 if int(topo.coedge_senses[ci]) > 0 else -1
                orig_ei = edge_orig_idx[ei]
                label = healed_e_labels.get(ei, f"edge:{ei}")
                uv_s = int(topo.coedge_uv_offsets[ci])
                uv_e = int(topo.coedge_uv_offsets[ci + 1])
                target_uv_mid = (
                    np.mean(topo.coedge_uv_points[uv_s:uv_e], axis=0)
                    if uv_e > uv_s
                    else None
                )
                pcurve: AbstractCurve | None = None
                origin: Literal["file", "recovered", "absent"] = "recovered"

                if healed.edge_curves[ei] < 0:
                    cands = orig_pcurves.get((orig_fi, orig_ei), [])
                    if cands:
                        pcurve = _select_matching_pcurve(
                            cands, sense, target_uv_mid, healed.edge_ranges[ei]
                        )
                        origin = "absent"
                elif isinstance(patch, PlanePatch):
                    curve = healed.curves[healed.edge_curves[ei]]
                    t0, t1 = healed.edge_ranges[ei]
                    pcurve, f_gap = _project_curve_to_plane(
                        patch,
                        curve,
                        t0,
                        t1,
                        max_tolerance=tol,
                        source_entity=label,
                        shared_model=shared_model,
                    )
                    face_own_disp = max(face_own_disp, f_gap)
                    max_face_disp = max(max_face_disp, f_gap)
                    origin = "file" if not edge_refitted[ei] else "recovered"
                else:
                    if not edge_refitted[ei]:
                        cands = orig_pcurves.get((orig_fi, orig_ei), [])
                        if cands:
                            pcurve = _select_matching_pcurve(
                                cands, sense, target_uv_mid, healed.edge_ranges[ei]
                            )
                            origin = "file"
                    if pcurve is None:
                        curve = healed.curves[healed.edge_curves[ei]]
                        t0, t1 = healed.edge_ranges[ei]
                        try:
                            pcurve = recover_pcurve(patch, curve, None)
                            origin = "recovered"
                        except ValueError:
                            rec = _recover_certified_pcurve_with_model(
                                curve,
                                t0,
                                t1,
                                patch,
                                None,
                                max_healing_tolerance=max(tol, 1.0e-9),
                                source_entity=label,
                                shared_model=shared_model,
                            )
                            pcurve = rec.pcurve
                            face_own_disp = max(face_own_disp, rec.certified_max_gap)
                            max_face_disp = max(max_face_disp, rec.certified_max_gap)
                            has_curved_native = True
                            origin = "recovered"
                    if pcurve is not None and target_uv_mid is not None:
                        t0, t1 = healed.edge_ranges[ei]
                        cur_mid = eval_curve_host(pcurve, 0.5 * (t0 + t1)).reshape((2,))
                        shift = np.zeros(2, dtype=np.float64)
                        for axis, period in enumerate(patch.periods):
                            if period is not None:
                                k = round(
                                    (float(target_uv_mid[axis]) - float(cur_mid[axis]))
                                    / period
                                )
                                if k != 0:
                                    shift[axis] = k * period
                        if np.any(shift != 0.0):
                            pcurve = healed._shift_pcurve(pcurve, patch, shift)

                staged_loop.append(StagedCoedge(ei, sense, pcurve, label, origin=origin))
            _align_loop_periodic_pcurves(healed, orig_face, staged_loop)
            staged_loops.append(staged_loop)

        areas = [_signed_uv_area(healed, loop) for loop in staged_loops]
        if len(staged_loops) > 1:
            outer_idx = int(np.argmax([abs(a) for a in areas]))
            if outer_idx != 0:
                staged_loops.insert(0, staged_loops.pop(outer_idx))
                areas.insert(0, areas.pop(outer_idx))

        if areas and abs(areas[0]) <= 1.0e-15:
            if not (policy.remove_sliver_faces or policy.collapse_micro_edges):
                defect = BRepHealingDefect(
                    orig_face.label,
                    "irrecoverable-topology",
                    float("inf"),
                    tol,
                    f"Healed face {orig_face.label} has a degenerate zero-area UV outer loop.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=orig_face.label
                )
        if areas and areas[0] < 0.0:
            staged_loops = [_reverse_staged_loop(loop) for loop in staged_loops]
            new_face_orient = -1
        else:
            new_face_orient = 1

        for li_pos in range(1, len(staged_loops)):
            if _signed_uv_area(healed, staged_loops[li_pos]) > 0.0:
                staged_loops[li_pos] = _reverse_staged_loop(staged_loops[li_pos])

        healed.face(
            patch,
            staged_loops,
            new_face_orient,
            orig_face.tag,
            orig_face.label,
            outer_known=True,
        )
        records.append(
            BRepHealingEntityRecord(
                orig_face.label,
                f"face:{fi}",
                "face",
                "preserved",
                face_own_disp,
                f"Mapped from original face:{orig_fi}.",
            )
        )
    return max_face_disp, has_curved_native, orig_f_to_healed


def _restore_healed_shells_and_solids(
    orig_stage: CadStage,
    healed: CadStage,
    topo: NativeBrepTopology,
    /,
) -> None:
    n_shells = len(topo.shell_face_offsets) - 1
    for sh_idx in range(n_shells):
        sb = int(topo.shell_face_offsets[sh_idx])
        se = int(topo.shell_face_offsets[sh_idx + 1])
        sfaces = [int(topo.shell_faces[pos]) for pos in range(sb, se)]
        sorients = [
            1 if int(topo.shell_face_orientations[pos]) >= 0 else -1
            for pos in range(sb, se)
        ]
        healed.shells.append((sfaces, bool(topo.shell_is_closed[sh_idx])))
        healed.shell_orientations[sh_idx] = sorients

    n_solids = len(topo.solid_shell_offsets) - 1
    for so_idx in range(n_solids):
        sb = int(topo.solid_shell_offsets[so_idx])
        se = int(topo.solid_shell_offsets[so_idx + 1])
        healed.solids.append([int(topo.solid_shells[pos]) for pos in range(sb, se)])

    if not healed.solids and healed.shells and all(closed for _, closed in healed.shells):
        healed.solids = [[idx] for idx in range(len(healed.shells))]
    if healed.assembly_graph is not None and healed.assembly_graph.solid_count != len(
        healed.solids
    ):
        healed.assembly_graph = None
