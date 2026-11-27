#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Audited planar and Coons B-spline missing-face capping."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from ...geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineSurfacePatch,
    CircleCurve,
    EllipseCurve,
    LineCurve,
    PlanePatch,
)
from .._cad_certification import (
    certify_curve_plane_gap_interval,
    certify_curve_surface_gap_interval,
)
from .._cad_curves import eval_curve_host
from .._cad_stage import CadStage, StagedCoedge
from ._pcurve_recovery import (
    _project_curve_to_plane,
    _provenance_maps,
    recover_certified_pcurve_native,
)
from ._policy import (
    _effective_healing_tol,
    BRepHealingDefect,
    BRepHealingEntityRecord,
    BRepHealingFailure,
    BRepHealingPolicy,
)


def _find_open_boundary_cycles(
    stage: CadStage, /
) -> list[tuple[int | None, list[tuple[int, int]], frozenset[int]]]:
    """Trace simple closed oriented cycles of single-use open edges."""
    face_to_shell: dict[int, tuple[int, int]] = {}
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        sh_orients = stage.shell_orientations.get(sh_idx, [1] * len(sh_faces))
        for fi, so in zip(sh_faces, sh_orients, strict=True):
            face_to_shell[fi] = (sh_idx, int(so))

    edge_uses: dict[int, list[tuple[int | None, int, int]]] = defaultdict(list)
    for fi, face in enumerate(stage.faces):
        sh_idx, sh_orient = face_to_shell.get(fi, (None, 1))
        for loop in face.loops:
            for coedge in loop:
                cidx = stage.edge_curves[coedge.edge]
                if cidx < 0:
                    continue
                v0, v1 = stage.edge_vertices[coedge.edge]
                if v0 == v1 and not isinstance(
                    stage.curves[cidx], (CircleCurve, EllipseCurve)
                ):
                    continue
                eff_sense = sh_orient * face.orientation * coedge.sense
                edge_uses[coedge.edge].append((sh_idx, 1 if eff_sense > 0 else -1, fi))

    open_by_shell: dict[int | None, list[tuple[int, int, int]]] = defaultdict(list)
    for edge_idx, uses in sorted(edge_uses.items()):
        if len(uses) == 1:
            sh_idx, existing_sense, fi = uses[0]
            open_by_shell[sh_idx].append((edge_idx, -existing_sense, fi))

    active_v_labels, _, _ = _provenance_maps(stage)
    cycles: list[tuple[int | None, list[tuple[int, int]], frozenset[int]]] = []
    for sh_idx, open_list in open_by_shell.items():
        outgoing: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for edge_idx, cap_sense, fi in open_list:
            v0, v1 = stage.edge_vertices[edge_idx]
            start, end = (v0, v1) if cap_sense > 0 else (v1, v0)
            outgoing[start].append((edge_idx, cap_sense, end, fi))

        visited: set[int] = set()
        for edge_idx, cap_sense, fi in open_list:
            if edge_idx in visited:
                continue
            v0, v1 = stage.edge_vertices[edge_idx]
            start_v, cur_v = (v0, v1) if cap_sense > 0 else (v1, v0)
            cycle: list[tuple[int, int]] = [(edge_idx, cap_sense)]
            touching: set[int] = {fi}
            visited.add(edge_idx)
            while cur_v != start_v:
                nxt = [item for item in outgoing.get(cur_v, ()) if item[0] not in visited]
                if len(nxt) != 1:
                    v_label = active_v_labels.get(cur_v, f"vertex:{cur_v}")
                    raise BRepHealingFailure(
                        f"Open boundary at {v_label} is not a simple closed loop "
                        f"(branch count={len(nxt)}).",
                        defects=(
                            BRepHealingDefect(
                                v_label,
                                "cap-unresolved",
                                float("inf"),
                                0.0,
                                "Cannot synthesize a simple cap face across a non-manifold or incomplete open chain.",
                            ),
                        ),
                        entity=v_label,
                        stage=stage,
                    )
                n_edge, n_sense, n_end, n_fi = nxt[0]
                visited.add(n_edge)
                cycle.append((n_edge, n_sense))
                touching.add(n_fi)
                cur_v = n_end
            cycles.append((sh_idx, cycle, frozenset(touching)))
    return cycles


def _bspline_basis_matrix(
    params: np.ndarray, knots: np.ndarray, degree: int, /
) -> np.ndarray:
    """Evaluate 1D clamped B-spline basis matrix ``N_{j, degree}(params[i])``."""
    n_ctrl = knots.shape[0] - degree - 1
    n_eval = params.shape[0]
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


def _build_coons_bspline_cap(
    stage: CadStage,
    cycle: list[tuple[int, int]],
    *,
    max_tolerance: float,
) -> tuple[BSplineSurfacePatch, list[StagedCoedge], float] | None:
    """Build a bilinearly blended Coons B-spline cap for a 4-edge curved boundary."""
    if len(cycle) != 4:
        return None
    n_pts = 5
    grid_edges: list[np.ndarray] = []
    for edge_idx, cap_sense in cycle:
        curve = stage.curves[stage.edge_curves[edge_idx]]
        t0, t1 = stage.edge_ranges[edge_idx]
        ts = np.linspace(t0, t1, n_pts, dtype=np.float64)
        if cap_sense < 0:
            ts = ts[::-1]
        pts = eval_curve_host(curve, ts).reshape((n_pts, 3))
        grid_edges.append(pts)
    c_bot = grid_edges[0]
    c_right = grid_edges[1]
    c_top = grid_edges[2][::-1]
    c_left = grid_edges[3][::-1]
    p00, p10, p11, p01 = c_bot[0], c_bot[-1], c_top[-1], c_top[0]
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    surface_pts = np.zeros((n_pts, n_pts, 3), dtype=np.float64)
    for i, u in enumerate(s):
        for j, v in enumerate(s):
            ruled_u = (1.0 - v) * c_bot[i] + v * c_top[i]
            ruled_v = (1.0 - u) * c_left[j] + u * c_right[j]
            bilin = (
                (1.0 - u) * (1.0 - v) * p00
                + u * (1.0 - v) * p10
                + u * v * p11
                + (1.0 - u) * v * p01
            )
            surface_pts[i, j] = ruled_u + ruled_v - bilin
    deg = 3
    knots = np.asarray((0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    basis = _bspline_basis_matrix(s, knots, deg)
    ctrl = np.zeros((n_pts, n_pts, 3), dtype=np.float64)
    for axis in range(3):
        temp = np.linalg.solve(basis, surface_pts[:, :, axis])
        ctrl[:, :, axis] = np.linalg.solve(basis, temp.T).T
    patch = BSplineSurfacePatch(
        ctrl,
        np.ones((n_pts, n_pts), dtype=np.float64),
        knots,
        knots,
        deg,
        deg,
    )
    uv_segments = (
        ((0.0, 0.0), (1.0, 0.0)),
        ((1.0, 0.0), (1.0, 1.0)),
        ((1.0, 1.0), (0.0, 1.0)),
        ((0.0, 1.0), (0.0, 0.0)),
    )
    coedges: list[StagedCoedge] = []
    max_gap = 0.0
    _, active_e_labels, _ = _provenance_maps(stage)
    for (edge_idx, cap_sense), (uv_a, uv_b) in zip(cycle, uv_segments, strict=True):
        t0, t1 = stage.edge_ranges[edge_idx]
        curve = stage.curves[stage.edge_curves[edge_idx]]
        src_edge_label = active_e_labels.get(edge_idx, f"cap-edge:{edge_idx}")
        start_uv, end_uv = (uv_a, uv_b) if cap_sense > 0 else (uv_b, uv_a)
        dir_uv = (
            (end_uv[0] - start_uv[0]) / (t1 - t0),
            (end_uv[1] - start_uv[1]) / (t1 - t0),
        )
        orig_uv = (start_uv[0] - t0 * dir_uv[0], start_uv[1] - t0 * dir_uv[1])
        pcurve: AbstractCurve = LineCurve(orig_uv, dir_uv)
        gap = certify_curve_surface_gap_interval(
            curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
        )
        if gap > max_tolerance:
            rec = recover_certified_pcurve_native(
                curve,
                t0,
                t1,
                patch,
                ((0.0, 0.0), (1.0, 1.0)),
                max_healing_tolerance=max_tolerance,
                source_entity=src_edge_label,
            )
            pcurve = rec.pcurve
            gap = certify_curve_surface_gap_interval(
                curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
            )
            if gap > max_tolerance:
                defect = BRepHealingDefect(
                    src_edge_label,
                    "tolerance-exceeded",
                    gap,
                    max_tolerance,
                    f"Coons cap recovered p-curve gap {gap:.3e} exceeds tolerance {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=src_edge_label
                )
        max_gap = max(max_gap, gap)
        coedges.append(
            StagedCoedge(edge_idx, cap_sense, pcurve, src_edge_label, origin="recovered")
        )
    return patch, coedges, max_gap


def _refuse_disconnected_cap_cycles(
    stage: CadStage,
    cycles: list[tuple[int | None, list[tuple[int, int]], frozenset[int]]],
    active_e_labels: dict[int, str],
    policy: BRepHealingPolicy,
    /,
) -> None:
    all_open_edges = [edge_idx for _, cycle, _ in cycles for edge_idx, _ in cycle]
    open_index = {e: pos for pos, e in enumerate(all_open_edges)}
    open_mids = np.asarray(
        [
            0.5
            * (
                stage.vertices[stage.edge_vertices[e][0]]
                + stage.vertices[stage.edge_vertices[e][1]]
            )
            for e in all_open_edges
        ],
        dtype=np.float64,
    )
    invalid_defects: list[BRepHealingDefect] = []
    for _, cycle, touching_faces in cycles:
        is_single_planar = len(touching_faces) == 1 and isinstance(
            stage.faces[next(iter(touching_faces))].patch, PlanePatch
        )
        is_degen_single = len(cycle) == 1 and not isinstance(
            stage.curves[stage.edge_curves[cycle[0][0]]], (CircleCurve, EllipseCurve)
        )
        if not (is_single_planar or is_degen_single):
            continue
        for edge_idx, _ in cycle:
            src_label = active_e_labels.get(edge_idx, f"edge:{edge_idx}")
            pos = open_index[edge_idx]
            if open_mids.shape[0] > 1:
                dists = np.linalg.norm(open_mids - open_mids[pos : pos + 1], axis=1)
                dists[pos] = np.inf
                nearest = float(np.min(dists))
            else:
                nearest = float("inf")
            invalid_defects.append(
                BRepHealingDefect(
                    src_label,
                    "open-edge",
                    nearest,
                    policy.max_healing_tolerance,
                    f"Open edge {src_label} belongs to a disconnected planar face "
                    f"(nearest open-edge gap={nearest:.3e} > max_healing_tolerance="
                    f"{policy.max_healing_tolerance:.3e}); refusing zero-volume pancake cap.",
                )
            )
    if invalid_defects:
        raise BRepHealingFailure(
            f"Refused capping {len(invalid_defects)} disconnected open boundary edge(s) "
            f"exceeding max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
            defects=tuple(invalid_defects),
            entity=invalid_defects[0].source_entity,
            stage=stage,
        )


def _attach_cap_face_to_shell(
    stage: CadStage,
    sh_idx: int | None,
    new_face_idx: int,
    touching_faces: frozenset[int],
    /,
) -> None:
    if sh_idx is not None and 0 <= sh_idx < len(stage.shells):
        faces_list, _ = stage.shells[sh_idx]
        faces_list.append(new_face_idx)
        stage.shell_orientations.setdefault(sh_idx, [1] * (len(faces_list) - 1)).append(1)
        return
    shelled = {f for sfaces, _ in stage.shells for f in sfaces}
    edge_to_unshelled: dict[int, list[int]] = defaultdict(list)
    for fi, f_obj in enumerate(stage.faces):
        if fi in shelled:
            continue
        for lp in f_obj.loops:
            for co in lp:
                edge_to_unshelled[co.edge].append(fi)
    comp: set[int] = {fi for fi in touching_faces if fi not in shelled}
    comp.add(new_face_idx)
    q: deque[int] = deque(comp)
    while q:
        cur_f = q.popleft()
        for lp in stage.faces[cur_f].loops:
            for co in lp:
                for nb in edge_to_unshelled.get(co.edge, ()):
                    if nb not in comp:
                        comp.add(nb)
                        q.append(nb)
    new_sh_faces = sorted(comp)
    new_sh_idx = len(stage.shells)
    stage.shells.append((new_sh_faces, True))
    stage.shell_orientations[new_sh_idx] = [1] * len(new_sh_faces)


def _cap_open_boundary_loops(
    stage: CadStage,
    policy: BRepHealingPolicy,
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, float]:
    """Synthesize certified planar or Coons B-spline caps for open boundary loops."""
    if not policy.cap_missing_faces:
        return 0, 0.0
    cycles = _find_open_boundary_cycles(stage)
    if not cycles:
        return 0, 0.0

    tol = _effective_healing_tol(stage, policy)
    _, active_e_labels, _ = _provenance_maps(stage)
    _refuse_disconnected_cap_cycles(stage, cycles, active_e_labels, policy)

    capped_count = 0
    max_cap_gap = 0.0
    for cyc_idx, (sh_idx, cycle, touching_faces) in enumerate(cycles):
        loop_src_label = active_e_labels.get(cycle[0][0], f"edge:{cycle[0][0]}")
        sample_pts: list[np.ndarray] = []
        for edge_idx, cap_sense in cycle:
            curve = stage.curves[stage.edge_curves[edge_idx]]
            t0, t1 = stage.edge_ranges[edge_idx]
            ts = np.linspace(t0, t1, 9, dtype=np.float64)
            if cap_sense < 0:
                ts = ts[::-1]
            sample_pts.append(eval_curve_host(curve, ts[:-1]))
        cloud = np.concatenate(sample_pts, axis=0)
        centroid = np.mean(cloud, axis=0)
        centered = cloud - centroid[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_axis = vt[0]
        v_axis = vt[1]
        normal = np.cross(u_axis, v_axis)
        n_norm = float(np.linalg.norm(normal))
        if n_norm <= 1.0e-15:
            defect = BRepHealingDefect(
                loop_src_label,
                "cap-unresolved",
                float("inf"),
                tol,
                "Open boundary loop is collinear and has zero area.",
            )
            raise BRepHealingFailure(
                defect.message,
                defects=(defect,),
                entity=defect.source_entity,
                stage=stage,
            )
        normal = normal / n_norm
        v_axis = np.cross(normal, u_axis)
        uv_cloud = np.stack((centered @ u_axis, centered @ v_axis), axis=1)
        area = 0.5 * float(
            np.sum(
                uv_cloud[:, 0] * np.roll(uv_cloud[:, 1], -1)
                - np.roll(uv_cloud[:, 0], -1) * uv_cloud[:, 1]
            )
        )
        if area < 0.0:
            u_axis, v_axis = v_axis, u_axis
        cand_plane = PlanePatch(centroid, u_axis, v_axis)
        max_dev = 0.0
        for edge_idx, _ in cycle:
            curve = stage.curves[stage.edge_curves[edge_idx]]
            t0, t1 = stage.edge_ranges[edge_idx]
            dev = certify_curve_plane_gap_interval(
                curve, cand_plane, t0, t1, target_tolerance=tol
            )
            max_dev = max(max_dev, dev)

        cap_label = f"healed-cap-face:{cyc_idx}"
        if max_dev <= tol:
            patch: AbstractSurfacePatch = cand_plane
            cap_coedges: list[StagedCoedge] = []
            for edge_idx, cap_sense in cycle:
                curve = stage.curves[stage.edge_curves[edge_idx]]
                t0, t1 = stage.edge_ranges[edge_idx]
                src_e_label = active_e_labels.get(edge_idx, cap_label)
                pc, edge_gap = _project_curve_to_plane(
                    patch,
                    curve,
                    t0,
                    t1,
                    max_tolerance=tol,
                    source_entity=src_e_label,
                )
                max_cap_gap = max(max_cap_gap, edge_gap)
                cap_coedges.append(
                    StagedCoedge(edge_idx, cap_sense, pc, src_e_label, origin="recovered")
                )
            cap_gap = max(max_dev, max_cap_gap)
        else:
            coons = _build_coons_bspline_cap(stage, cycle, max_tolerance=tol)
            if coons is None:
                defect = BRepHealingDefect(
                    loop_src_label,
                    "cap-unresolved",
                    max_dev,
                    tol,
                    f"Non-planar {len(cycle)}-edge open loop deviates from best plane by "
                    f"{max_dev:.3e} > {tol:.3e}; cannot synthesize certified cap.",
                )
                raise BRepHealingFailure(
                    defect.message,
                    defects=(defect,),
                    entity=defect.source_entity,
                    stage=stage,
                )
            patch, cap_coedges, cap_gap = coons
            max_cap_gap = max(max_cap_gap, cap_gap)

        new_face_idx = stage.face(
            patch,
            [cap_coedges],
            1,
            "cap_face",
            cap_label,
            outer_known=True,
        )
        _attach_cap_face_to_shell(stage, sh_idx, new_face_idx, touching_faces)
        capped_count += 1
        records.append(
            BRepHealingEntityRecord(
                cap_label,
                f"face:{new_face_idx}",
                "face",
                "face-capped",
                cap_gap,
                f"Synthesized certified {type(patch).__name__} cap over {len(cycle)} open edges.",
            )
        )

    remaining = _find_open_boundary_cycles(stage)
    open_shells = {sh for sh, _, _ in remaining}
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        stage.shells[sh_idx] = (sh_faces, sh_idx not in open_shells)
    if not stage.solids and stage.shells and all(closed for _, closed in stage.shells):
        stage.solids = [[idx] for idx in range(len(stage.shells))]
        stage.assembly_graph = None
    return capped_count, max_cap_gap
