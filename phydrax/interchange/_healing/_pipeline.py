#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end B-Rep healing orchestrator, assembly, and mesh fallback handoff."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import isfinite
from typing import assert_never, Literal

import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ...geometry._atlas import TrimDomain
from ...geometry.brep._constructors import (
    _check_solid_edge_balance,
    _face_trim_domain,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ...geometry.brep._exact import fraction_up, square_root_interval
from ...geometry.brep._model import (
    _brep_model_source_revision,
    _validate_conic_endpoint_lifts,
    _validate_conic_phase_endpoint_lifts,
    _validate_curve_trim_domains,
    _validate_degenerate_coedge_poles,
    _validate_exact_line_face_bindings,
    _validate_native_period_patch_bindings,
    BRepGeometry,
    BRepImportReport,
    BRepModel,
    BRepSourceBindingProof,
)
from ...geometry.brep._patches import (
    _validate_surface_source_shadows,
    AbstractCurve,
    AbstractSurfacePatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from ...geometry.surface._repair import SurfaceRepairPolicy
from ...typing import checked
from .._cad_certification import (
    _bind_stage_face_gap_bounds,
    certify_brep_coedge_face_gap_bounds,
)
from .._cad_curves import eval_curve_host
from .._cad_policy import CadInterchangeError, ExactFaceGapProofUnsupportedError
from .._cad_stage import CadStage, StagedCoedge, StagedFace
from .._report import AdapterLoss
from ._capping import _cap_open_boundary_loops, _find_open_boundary_cycles
from ._pcurve_recovery import (
    _align_loop_periodic_pcurves,
    _build_shared_pcurve_model,
    _eval_curve_np,
    _plane_frame_uv,
    _project_curve_to_plane,
    _provenance_maps,
    _recover_certified_pcurve_with_model,
    _recover_missing_stage_pcurves,
    _SharedPcurveModel,
    _stage_revision_fingerprint,
)
from ._policy import (
    _effective_healing_tol,
    _require_nonnegative_finite,
    BRepHealingCounts,
    BRepHealingDefect,
    BRepHealingDisplacements,
    BRepHealingEntityRecord,
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    UnhealedBRepMeshHandoff,
)
from ._seam_and_sliver import (
    _insert_periodic_band_seams,
    _prune_collapsed_edges_and_slivers,
    _split_t_junction_open_edges,
)
from ._shell_audit import (
    _audit_model_shells_and_self_intersection,
    _ear_clip_polygon_2d,
    _orient_general_shells_on_model,
    _sample_face_triangles,
)
from ._topology_marshal import (
    _marshal_stage_to_native_session,
    _resolve_orig_edge_index,
    _unmarshal_healed_topology,
)


def _assemble_healed_model(
    geometry: BRepGeometry,
    patches: tuple[AbstractSurfacePatch, ...],
    parameter_bounds: np.ndarray,
    orientation: np.ndarray,
    physical_tags: tuple[str, ...],
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    curve_surface_tolerance: float,
    curve_surface_scale: float,
    tessellation: BRepTessellationPolicy | None,
    max_healing_tolerance: float,
    certified_gaps: tuple[float, ...] | None = None,
    exact_certified: bool | None = None,
) -> tuple[BRepModel, float]:
    """Publish a healed B-Rep model, reusing already-certified coedge-face bounds."""
    if exact_certified is not False:
        model = assemble_brep_model(
            geometry,
            patches,
            parameter_bounds,
            orientation,
            physical_tags,
            coordinate_contract=coordinate_contract,
            source_id=source_id,
            source_format=source_format,
            source_digest=source_digest,
            import_policy_id=import_policy_id,
            converted_surface_count=0,
            curve_surface_tolerance=curve_surface_tolerance,
            curve_surface_scale=curve_surface_scale,
            tessellation=tessellation,
        )
        max_gap = (
            max(model.geometry.edge_face_gap_bounds, default=0.0)
            if model.geometry.edge_face_gap_bounds is not None
            else 0.0
        )
        return model, float(max_gap)

    geometry.revalidate()
    for patch in patches:
        _validate_surface_source_shadows(patch)
    bounds = np.asarray(parameter_bounds, dtype=np.float64)
    signs = np.asarray(orientation, dtype=np.float64)
    if geometry.solid_shells:
        _check_solid_edge_balance(geometry, signs)
    for patch, box in zip(patches, bounds, strict=True):
        patch.validate_parameter_box(box)
    _validate_exact_line_face_bindings(geometry, patches)
    _validate_conic_endpoint_lifts(geometry, patches, bounds)
    _validate_conic_phase_endpoint_lifts(geometry, patches, bounds)
    _validate_native_period_patch_bindings(geometry, patches)
    _validate_degenerate_coedge_poles(geometry, patches)

    if certified_gaps is not None and len(certified_gaps) == len(geometry.coedge_edges):
        verified_gaps = certified_gaps
    else:
        verified_gaps = certify_brep_coedge_face_gap_bounds(
            geometry,
            patches,
            bounds,
            declared_bounds=geometry.edge_face_gap_bounds,
            max_tolerance=max_healing_tolerance,
        )
    if geometry.edge_face_gap_bounds == verified_gaps:
        geometry_certified = geometry
    else:
        geometry_certified = BRepGeometry(
            vertex_points=geometry.vertex_points,
            vertex_exact_points=geometry.vertex_exact_points,
            vertex_roots=geometry.vertex_roots,
            edge_endpoint_roots=geometry.edge_endpoint_roots,
            coedge_endpoint_roots=geometry.coedge_endpoint_roots,
            edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
            edge_face_gap_bounds=verified_gaps,
            curves=geometry.curves,
            edge_curves=geometry.edge_curves,
            edge_ranges=geometry.edge_ranges,
            edge_vertices=geometry.edge_vertices,
            pcurves=geometry.pcurves,
            coedge_edges=geometry.coedge_edges,
            coedge_senses=geometry.coedge_senses,
            face_loops=geometry.face_loops,
            shell_faces=geometry.shell_faces,
            shell_orientations=geometry.shell_orientations,
            solid_shells=geometry.solid_shells,
            assembly_graph=geometry.assembly_graph,
        )
    trims: tuple[TrimDomain | None, ...] = tuple(
        _face_trim_domain(geometry_certified, face, bounds[face])
        for face in range(len(patches))
    )
    _validate_curve_trim_domains(geometry_certified, trims)
    report = BRepImportReport(
        source_id=source_id,
        source_digest=source_digest,
        source_format=source_format,
        coordinate_contract=coordinate_contract,
        import_policy_id=import_policy_id,
        num_solids=geometry_certified.topology.num_solids,
        num_faces=geometry_certified.topology.num_faces,
        num_edges=geometry_certified.topology.num_edges,
        num_vertices=geometry_certified.topology.num_vertices,
        converted_surface_count=0,
        curve_surface_tolerance=curve_surface_tolerance,
        curve_surface_scale=curve_surface_scale,
    )
    revision = _brep_model_source_revision(
        geometry_certified,
        patches,
        bounds,
        signs,
        trims,
        physical_tags,
        coordinate_contract,
        report,
    )
    model = BRepModel(
        geometry=geometry_certified,
        patches=patches,
        parameter_bounds=bounds,
        orientation=signs,
        trim_domains=trims,
        physical_tags=physical_tags,
        coordinate_contract=coordinate_contract,
        report=report,
        binding_proof=BRepSourceBindingProof(revision),
    )
    max_gap = float(max(verified_gaps, default=0.0))
    if tessellation is None or not patches:
        return model, max_gap
    from ...geometry.brep._tessellation_bridge import invoke_brep_tessellator

    realization, certificate = invoke_brep_tessellator(model, tessellation)
    return (
        BRepModel(
            geometry=geometry_certified,
            patches=patches,
            parameter_bounds=bounds,
            orientation=signs,
            trim_domains=trims,
            physical_tags=physical_tags,
            coordinate_contract=coordinate_contract,
            report=report,
            tessellation=realization,
            tessellation_certificate=certificate,
            binding_proof=model.binding_proof,
        ),
        max_gap,
    )


def _update_stage_scale(stage: CadStage, /) -> None:
    boxes = [
        stage.curves[index].bounding_box(*stage.edge_ranges[edge])
        for edge, index in enumerate(stage.edge_curves)
        if index >= 0
    ]
    if stage.vertices:
        pts = np.asarray(stage.vertices, dtype=np.float64)
        boxes.append(np.stack((np.min(pts, axis=0), np.max(pts, axis=0))))
    if boxes:
        box_arr = np.asarray(boxes, dtype=np.float64)
        stage.scale = float(
            np.max(np.max(box_arr[:, 1], axis=0) - np.min(box_arr[:, 0], axis=0))
        )
    else:
        stage.scale = 0.0


def _resolve_stage_pcurves_and_boxes(
    stage: CadStage,
    policy: BRepHealingPolicy,
    admitted_tol: float,
    /,
) -> tuple[
    list[AbstractCurve],
    list[int],
    list[int],
    list[tuple[tuple[int, ...], ...]],
    list[Literal["file", "recovered", "absent"]],
    list[np.ndarray],
]:
    pcurves: list[AbstractCurve] = []
    coedge_edges: list[int] = []
    coedge_senses: list[int] = []
    face_loops: list[tuple[tuple[int, ...], ...]] = []
    origins: list[Literal["file", "recovered", "absent"]] = []
    param_boxes: list[np.ndarray] = []
    shared_model: _SharedPcurveModel | None = None
    shared_model_built = False

    for face in stage.faces:
        resolved_loops: list[list[tuple[StagedCoedge, AbstractCurve]]] = []
        for loop in face.loops:
            resolved_loop: list[tuple[StagedCoedge, AbstractCurve]] = []
            for coedge in loop:
                if coedge.pcurve is None:
                    try:
                        resolved_co, pc = stage._coedge_pcurve(face, coedge)
                    except (CadInterchangeError, ValueError):
                        if not policy.recover_general_pcurves:
                            raise
                        edge = coedge.edge
                        t0, t1 = stage.edge_ranges[edge]
                        curve = stage.curves[stage.edge_curves[edge]]
                        if isinstance(face.patch, PlanePatch):
                            pc, _ = _project_curve_to_plane(
                                face.patch,
                                curve,
                                t0,
                                t1,
                                max_tolerance=admitted_tol,
                                source_entity=coedge.label,
                            )
                        else:
                            if not shared_model_built:
                                shared_model = _build_shared_pcurve_model(
                                    tuple(
                                        f.patch
                                        for f in stage.faces
                                        if not isinstance(f.patch, PlanePatch)
                                    ),
                                    stage.curves,
                                )
                                shared_model_built = True
                            rec = _recover_certified_pcurve_with_model(
                                curve,
                                t0,
                                t1,
                                face.patch,
                                None,
                                max_healing_tolerance=admitted_tol,
                                source_entity=coedge.label,
                                shared_model=shared_model,
                            )
                            pc = rec.pcurve
                        resolved_co = replace(coedge, pcurve=pc, origin="recovered")
                else:
                    resolved_co, pc = coedge, coedge.pcurve
                pc = stage._canonical_native_sheet(
                    pc, face.patch, stage.edge_ranges[resolved_co.edge]
                )
                resolved_loop.append((resolved_co, pc))
            if face.patch.periods[0] is not None or face.patch.periods[1] is not None:
                staged_tmp = [replace(co, pcurve=pc) for co, pc in resolved_loop]
                _align_loop_periodic_pcurves(stage, face, staged_tmp)
                resolved_loop = [
                    (co, co.pcurve if co.pcurve is not None else pc)
                    for co, (_, pc) in zip(staged_tmp, resolved_loop, strict=True)
                ]
            resolved_loops.append(resolved_loop)

        param_boxes.append(stage._box(face.patch, resolved_loops))
        indexed_loops: list[tuple[int, ...]] = []
        for rloop in resolved_loops:
            ids: list[int] = []
            for coedge, pc in rloop:
                pcurves.append(pc)
                coedge_edges.append(coedge.edge)
                coedge_senses.append(coedge.sense)
                origins.append(coedge.origin)
                ids.append(len(pcurves) - 1)
            indexed_loops.append(tuple(ids))
        face_loops.append(tuple(indexed_loops))
    return pcurves, coedge_edges, coedge_senses, face_loops, origins, param_boxes


def _publish_healed_stage(
    stage: CadStage,
    policy: BRepHealingPolicy,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    tessellation: BRepTessellationPolicy | None,
    has_curved_native: bool,
) -> tuple[BRepModel, float]:
    """Resolve and publish a healed ``CadStage`` into a verified ``BRepModel``."""
    _update_stage_scale(stage)
    admitted_tol = _effective_healing_tol(stage, policy)

    if not has_curved_native:
        if policy.max_healing_tolerance > 0.0:
            scale_est = stage.scale if stage.scale > 0.0 else 1.0
            stage.relative_geometric_tolerance = admitted_tol / scale_est
        try:
            published = stage.publish(
                coordinate_contract=coordinate_contract,
                source_id=source_id,
                source_format=source_format,
                source_digest=source_digest,
                import_policy_id=import_policy_id,
                tessellation=tessellation,
            )
            pub_gap = (
                float(max(published.geometry.edge_face_gap_bounds, default=0.0))
                if published.geometry.edge_face_gap_bounds is not None
                else 0.0
            )
            return published, pub_gap
        except ExactFaceGapProofUnsupportedError:
            pass
        except CadInterchangeError as error:
            if (
                not isinstance(error.__cause__, ExactFaceGapProofUnsupportedError)
                and not policy.recover_general_pcurves
            ):
                raise

    stage._snap_sphere_meridian_ranges()
    stage._split_periodic_bands()
    pcurves, coedge_edges, coedge_senses, face_loops, origins, param_boxes = (
        _resolve_stage_pcurves_and_boxes(stage, policy, admitted_tol)
    )
    stage.pcurve_origins = tuple(origins)
    resolved_pairs = [
        (
            [
                [
                    (
                        StagedCoedge(
                            coedge_edges[c],
                            coedge_senses[c],
                            pcurves[c],
                            "",
                            origin=origins[c],
                        ),
                        pcurves[c],
                    )
                    for c in lp
                ]
                for lp in loops
            ],
            box,
        )
        for loops, box in zip(face_loops, param_boxes, strict=True)
    ]
    stage._bind_native_phase_surfaces(resolved_pairs)
    edge_roots, coedge_roots = stage._native_phase_roots(
        pcurves, coedge_edges, coedge_senses, face_loops
    )
    vertex_points = np.asarray(stage.vertices, dtype=np.float64).reshape((-1, 3))
    pole_vertices = {
        v
        for e, c in enumerate(stage.edge_curves)
        if c < 0
        for v in stage.edge_vertices[e]
    }
    sphere_poles = stage._sphere_pole_points(pcurves, coedge_edges, face_loops)
    vertex_exact_points: list[tuple[Fraction, Fraction, Fraction] | None] = []
    for vertex, (x, y, z) in enumerate(vertex_points):
        pole = sphere_poles.get(vertex)
        if pole is not None:
            vertex_points[vertex] = tuple(float(value) for value in pole)
            vertex_exact_points.append(pole)
        elif vertex in pole_vertices:
            vertex_exact_points.append(
                (
                    Fraction.from_float(float(x)),
                    Fraction.from_float(float(y)),
                    Fraction.from_float(float(z)),
                )
            )
        else:
            vertex_exact_points.append(None)

    assembly_graph = stage.assembly_graph
    if assembly_graph is not None and assembly_graph.solid_count != len(stage.solids):
        assembly_graph = None

    patches = tuple(face.patch for face in stage.faces)
    bounds_arr = np.asarray(param_boxes, dtype=np.float64).reshape((-1, 2, 2))
    geometry = BRepGeometry(
        vertex_points=vertex_points,
        vertex_exact_points=tuple(vertex_exact_points),
        curves=tuple(stage.curves),
        edge_curves=tuple(stage.edge_curves),
        edge_ranges=np.asarray(stage.edge_ranges, dtype=np.float64).reshape((-1, 2)),
        edge_vertices=tuple(stage.edge_vertices),
        pcurves=tuple(pcurves),
        coedge_edges=tuple(coedge_edges),
        coedge_senses=tuple(coedge_senses),
        face_loops=tuple(face_loops),
        shell_faces=tuple(tuple(faces) for faces, _ in stage.shells),
        shell_orientations=tuple(
            tuple(stage.shell_orientations.get(index, [1] * len(faces)))
            for index, (faces, _) in enumerate(stage.shells)
        ),
        solid_shells=tuple(tuple(shells) for shells in stage.solids),
        assembly_graph=assembly_graph,
        edge_endpoint_roots=edge_roots,
        coedge_endpoint_roots=coedge_roots,
    )

    certified_gaps: tuple[float, ...] | None = None
    exact_certified = not has_curved_native
    if exact_certified:
        try:
            geometry = _bind_stage_face_gap_bounds(
                geometry, patches, bounds_arr, admitted_tol
            )
        except ExactFaceGapProofUnsupportedError:
            exact_certified = False
    if not exact_certified:
        certified_gaps = certify_brep_coedge_face_gap_bounds(
            geometry,
            patches,
            bounds_arr,
            max_tolerance=admitted_tol,
        )
        geometry = BRepGeometry(
            vertex_points=geometry.vertex_points,
            vertex_exact_points=geometry.vertex_exact_points,
            vertex_roots=geometry.vertex_roots,
            edge_endpoint_roots=geometry.edge_endpoint_roots,
            coedge_endpoint_roots=geometry.coedge_endpoint_roots,
            edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
            edge_face_gap_bounds=certified_gaps,
            curves=geometry.curves,
            edge_curves=geometry.edge_curves,
            edge_ranges=geometry.edge_ranges,
            edge_vertices=geometry.edge_vertices,
            pcurves=geometry.pcurves,
            coedge_edges=geometry.coedge_edges,
            coedge_senses=geometry.coedge_senses,
            face_loops=geometry.face_loops,
            shell_faces=geometry.shell_faces,
            shell_orientations=geometry.shell_orientations,
            solid_shells=geometry.solid_shells,
            assembly_graph=geometry.assembly_graph,
        )

    return _assemble_healed_model(
        geometry,
        patches,
        bounds_arr,
        np.asarray([face.orientation for face in stage.faces], dtype=np.float64),
        tuple(face.tag for face in stage.faces),
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        source_format=source_format,
        source_digest=source_digest,
        import_policy_id=import_policy_id,
        curve_surface_tolerance=admitted_tol,
        curve_surface_scale=stage.scale,
        tessellation=tessellation,
        max_healing_tolerance=admitted_tol,
        certified_gaps=certified_gaps,
        exact_certified=exact_certified,
    )


def _sync_stage_state(target: CadStage, source: CadStage, /) -> None:
    """Copy finalized healed stage state back onto caller's ``CadStage``."""
    if target is source:
        return
    target.scale = source.scale
    target.relative_geometric_tolerance = source.relative_geometric_tolerance
    target.vertices = source.vertices
    target.curves = source.curves
    target.edge_curves = source.edge_curves
    target.edge_ranges = source.edge_ranges
    target.edge_vertices = source.edge_vertices
    target.faces = source.faces
    target.shells = source.shells
    target.shell_orientations = source.shell_orientations
    target.solids = source.solids
    target.assembly_graph = source.assembly_graph
    target.provenance = source.provenance
    target.pcurve_origins = source.pcurve_origins
    target.degenerate_edges = source.degenerate_edges
    target.natural_boundaries = source.natural_boundaries
    target.native_phases = source.native_phases
    target.split_endpoint_phases = source.split_endpoint_phases
    target.split_period_surfaces = source.split_period_surfaces
    target.chart_closure_repairs = source.chart_closure_repairs
    target.healed_entity_maps = source.healed_entity_maps


def _default_provenance_entity(
    stage: CadStage,
    e_labels: dict[int, str],
    v_labels: dict[int, str],
    /,
) -> str:
    """Return a surviving STEP/IGES entity provenance label instead of synthetic 'DATA'."""
    if stage.faces:
        return stage.faces[0].label
    if e_labels:
        return e_labels[min(e_labels)]
    if v_labels:
        return v_labels[min(v_labels)]
    return "DATA"


def _baseline_vertex_gaps(
    stage: CadStage, /
) -> tuple[list[np.ndarray], dict[int, float]]:
    initial_vertices = [v.copy() for v in stage.vertices]
    orig_v_baseline: dict[int, float] = {}
    for ei, cidx in enumerate(stage.edge_curves):
        if cidx < 0:
            continue
        t0, t1 = stage.edge_ranges[ei]
        v0, v1 = stage.edge_vertices[ei]
        ends = _eval_curve_np(stage.curves[cidx], np.asarray((t0, t1), dtype=np.float64))
        g0 = float(np.linalg.norm(ends[0] - initial_vertices[v0]))
        g1 = float(np.linalg.norm(ends[1] - initial_vertices[v1]))
        if g0 > orig_v_baseline.get(v0, 0.0):
            orig_v_baseline[v0] = g0
        if g1 > orig_v_baseline.get(v1, 0.0):
            orig_v_baseline[v1] = g1
    return initial_vertices, orig_v_baseline


def _run_native_topology_healing(
    stage: CadStage,
    policy: BRepHealingPolicy,
    initial_vertices: Sequence[np.ndarray],
    orig_v_baseline: dict[int, float],
    v_labels: dict[int, str],
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    has_curved_native: bool,
    /,
) -> tuple[
    CadStage,
    dict[str, dict[int, int]],
    tuple[float, float, float],
    tuple[int, int, int, int, int, int],
    bool,
]:
    split_v_disp: dict[int, float] = {}
    max_v_disp = 0.0
    max_e_disp = 0.0
    max_f_disp = 0.0
    if policy.stitch_gapped_topology:
        tj_disp, split_v_disp = _split_t_junction_open_edges(
            stage, policy.max_healing_tolerance, e_labels, records
        )
        max_e_disp = max(max_e_disp, tj_disp)

    session, _, edge_node_to_orig, face_node_to_orig = _marshal_stage_to_native_session(
        stage
    )
    try:
        heal_res = session.heal(
            max_healing_tolerance=policy.max_healing_tolerance,
            min_edge_length=policy.min_edge_length,
            stitch_gaps=policy.stitch_gapped_topology,
            collapse_micro_edges=policy.collapse_micro_edges,
            remove_sliver_faces=policy.remove_sliver_faces,
            normalize_periodic_seams=policy.normalize_periodic_seams,
            orient_shells=policy.orient_general_shells,
        )
    finally:
        session.close()

    healed_entity_maps: dict[str, dict[int, int]] = {
        "vertex": {i: i for i in range(len(stage.vertices))},
        "edge": {i: i for i in range(len(stage.edge_curves))},
        "face": {i: i for i in range(len(stage.faces))},
        "solid": {i: i for i in range(len(stage.solids))},
    }
    active_stage = stage
    healed_session = heal_res.session
    try:
        merged_vertices = int(heal_res.vertices_merged)
        stitched_edges = int(heal_res.edges_stitched)
        collapsed_micro = int(heal_res.micro_edges_collapsed)
        removed_slivers = int(heal_res.sliver_faces_removed)
        normalized_seams = int(heal_res.seams_normalized)
        flipped_shells = int(heal_res.shells_flipped)

        if healed_session is None:
            src_ent = _default_provenance_entity(stage, e_labels, v_labels)
            defect = BRepHealingDefect(
                src_ent,
                "irrecoverable-topology",
                float("inf"),
                policy.max_healing_tolerance,
                heal_res.reason or "Native B-Rep healing returned no session.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=src_ent, stage=stage
            )

        topo = healed_session.export_topology()
        if not heal_res.succeeded and not (
            policy.cap_missing_faces and len(heal_res.unhealed_open_edges) > 0
        ):
            defects = _open_edge_defects(
                stage,
                topo,
                heal_res.unhealed_open_edges,
                e_labels,
                policy,
                edge_node_to_orig,
            )
            fallback_ent = _default_provenance_entity(stage, e_labels, v_labels)
            raise BRepHealingFailure(
                heal_res.reason or "Unhealed open edges exceed max_healing_tolerance.",
                defects=defects,
                entity=defects[0].source_entity if defects else fallback_ent,
                stage=stage,
            )

        topo_modified = any(
            (
                merged_vertices,
                stitched_edges,
                collapsed_micro,
                removed_slivers,
                flipped_shells,
            )
        )
        only_exact_periodic_rings = (
            not topo_modified
            and heal_res.succeeded
            and normalized_seams > 0
            and bool(stage.native_phases)
            and not has_curved_native
        )
        if only_exact_periodic_rings:
            normalized_seams = 0
        native_modified = topo_modified or (
            normalized_seams > 0 and not only_exact_periodic_rings
        )
        if native_modified or not heal_res.succeeded:
            max_v_disp = max(max_v_disp, float(heal_res.max_vertex_displacement))
            max_e_disp = max(max_e_disp, float(heal_res.max_edge_displacement))
            (
                active_stage,
                refit_e_disp,
                refit_f_disp,
                unmarshal_curved,
                healed_entity_maps,
            ) = _unmarshal_healed_topology(
                stage,
                topo,
                policy,
                e_labels,
                v_labels,
                records,
                edge_node_to_orig,
                face_node_to_orig,
            )
            has_curved_native = has_curved_native or unmarshal_curved
            max_e_disp = max(max_e_disp, refit_e_disp)
            max_f_disp = max(max_f_disp, refit_f_disp)

            v_map = healed_entity_maps["vertex"]
            for ov, hv in v_map.items():
                if ov < len(initial_vertices) and hv < len(active_stage.vertices):
                    cum_v = (
                        float(
                            np.linalg.norm(
                                active_stage.vertices[hv] - initial_vertices[ov]
                            )
                        )
                        + orig_v_baseline.get(ov, 0.0)
                        + split_v_disp.get(ov, 0.0)
                    )
                    max_v_disp = max(max_v_disp, cum_v)

            for vid, disp in zip(
                heal_res.vertex_displacement_ids.tolist(),
                heal_res.vertex_displacement_values.tolist(),
                strict=True,
            ):
                if disp > 0.0:
                    orig_vid = int(vid)
                    target_hv = v_map.get(orig_vid)
                    total_v_disp = (
                        float(disp)
                        + orig_v_baseline.get(orig_vid, 0.0)
                        + split_v_disp.get(orig_vid, 0.0)
                    )
                    records.append(
                        BRepHealingEntityRecord(
                            v_labels.get(orig_vid, f"vertex:{orig_vid}"),
                            f"vertex:{target_hv}" if target_hv is not None else None,
                            "vertex",
                            "vertex-merged",
                            total_v_disp,
                            "Cumulative vertex displacement certified across B-Rep healing.",
                        )
                    )

            _, active_e_labels, _ = _provenance_maps(active_stage)
            extra_mc, extra_sl, prune_gap, prune_face_map, prune_edge_map = (
                _prune_collapsed_edges_and_slivers(
                    active_stage, policy, active_e_labels, records
                )
            )
            collapsed_micro += extra_mc
            removed_slivers += extra_sl
            max_f_disp = max(max_f_disp, prune_gap)
            healed_entity_maps["face"] = {
                orig_fi: prune_face_map[mid_fi]
                for orig_fi, mid_fi in healed_entity_maps["face"].items()
                if mid_fi in prune_face_map
            }
            healed_entity_maps["edge"] = {
                orig_ei: prune_edge_map[mid_ei]
                for orig_ei, mid_ei in healed_entity_maps["edge"].items()
                if mid_ei in prune_edge_map
            }
        else:
            for vid, disp in zip(
                heal_res.vertex_displacement_ids.tolist(),
                heal_res.vertex_displacement_values.tolist(),
                strict=True,
            ):
                if disp > 0.0:
                    orig_vid = int(vid)
                    records.append(
                        BRepHealingEntityRecord(
                            v_labels.get(orig_vid, f"vertex:{orig_vid}"),
                            f"vertex:{orig_vid}",
                            "vertex",
                            "vertex-merged",
                            float(disp),
                            "Displacement certified by native B-Rep healing.",
                        )
                    )
    finally:
        if healed_session is not None:
            healed_session.close()

    return (
        active_stage,
        healed_entity_maps,
        (max_v_disp, max_e_disp, max_f_disp),
        (
            merged_vertices,
            stitched_edges,
            collapsed_micro,
            removed_slivers,
            normalized_seams,
            flipped_shells,
        ),
        has_curved_native,
    )


def _enforce_healing_budget(
    stage: CadStage,
    policy: BRepHealingPolicy,
    measured: float,
    detail: str,
    /,
) -> None:
    if policy.max_healing_tolerance > 0.0 and measured > policy.max_healing_tolerance:
        active_v_labels, active_e_labels, _ = _provenance_maps(stage)
        src_ent = _default_provenance_entity(stage, active_e_labels, active_v_labels)
        defect = BRepHealingDefect(
            src_ent,
            "tolerance-exceeded",
            measured,
            policy.max_healing_tolerance,
            detail,
        )
        raise BRepHealingFailure(
            defect.message, defects=(defect,), entity=src_ent, stage=stage
        )


@checked
def heal_cad_stage(
    stage: CadStage,
    policy: BRepHealingPolicy,
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    tessellation: BRepTessellationPolicy | None,
    shell_labels: Sequence[str] = (),
) -> tuple[BRepModel, BRepHealingEvidence, tuple[AdapterLoss, ...]]:
    """Run all enabled opt-in audited healing stages on a ``CadStage``."""
    source_rev = _stage_revision_fingerprint(stage, source_digest)
    v_labels, e_labels, _ = _provenance_maps(stage)
    records: list[BRepHealingEntityRecord] = []
    originally_closed_shells = bool(stage.shells) and all(
        is_closed for _, is_closed in stage.shells
    )
    initial_vertices, orig_v_baseline = _baseline_vertex_gaps(stage)

    normalized_seams = _insert_periodic_band_seams(stage, policy, e_labels, records)
    recovered_pcurves, max_f_disp, has_curved_native = _recover_missing_stage_pcurves(
        stage, policy, records
    )
    max_v_disp = 0.0
    max_e_disp = 0.0
    stitched_edges = 0
    merged_vertices = 0
    collapsed_micro = 0
    removed_slivers = 0
    flipped_shells = 0

    need_native_heal = any(
        (
            policy.stitch_gapped_topology,
            policy.collapse_micro_edges,
            policy.remove_sliver_faces,
            policy.normalize_periodic_seams,
            policy.orient_general_shells,
        )
    )
    active_stage = stage
    healed_entity_maps: dict[str, dict[int, int]] = {
        "vertex": {i: i for i in range(len(stage.vertices))},
        "edge": {i: i for i in range(len(stage.edge_curves))},
        "face": {i: i for i in range(len(stage.faces))},
        "solid": {i: i for i in range(len(stage.solids))},
    }
    if need_native_heal and stage.faces:
        (
            active_stage,
            healed_entity_maps,
            (nv_disp, ne_disp, nf_disp),
            (n_mv, n_se, n_mc, n_sl, n_ns, n_fs),
            has_curved_native,
        ) = _run_native_topology_healing(
            stage,
            policy,
            initial_vertices,
            orig_v_baseline,
            v_labels,
            e_labels,
            records,
            has_curved_native,
        )
        max_v_disp = max(max_v_disp, nv_disp)
        max_e_disp = max(max_e_disp, ne_disp)
        max_f_disp = max(max_f_disp, nf_disp)
        merged_vertices += n_mv
        stitched_edges += n_se
        collapsed_micro += n_mc
        removed_slivers += n_sl
        normalized_seams += n_ns
        flipped_shells += n_fs

    capped_faces, cap_gap = _cap_open_boundary_loops(active_stage, policy, records)
    max_f_disp = max(max_f_disp, cap_gap)

    if policy.stitch_gapped_topology:
        leftover_cycles = _find_open_boundary_cycles(active_stage)
        if leftover_cycles:
            _, active_e_labels, _ = _provenance_maps(active_stage)
            leftover_defects = tuple(
                BRepHealingDefect(
                    active_e_labels.get(edge_idx, f"edge:{edge_idx}"),
                    "open-edge",
                    float("inf"),
                    policy.max_healing_tolerance,
                    "Open boundary edge remained unclosed after healing and capping.",
                )
                for _, cycle, _ in leftover_cycles
                for edge_idx, _ in cycle
            )
            raise BRepHealingFailure(
                "Unhealed open boundary edges remain after healing.",
                defects=leftover_defects,
                entity=leftover_defects[0].source_entity,
                stage=active_stage,
            )

    overall_disp = max(max_v_disp, max_e_disp, max_f_disp)
    _enforce_healing_budget(
        active_stage,
        policy,
        overall_disp,
        f"Certified healing displacement {overall_disp:.3e} exceeds "
        f"max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
    )

    try:
        model, pub_max_gap = _publish_healed_stage(
            active_stage,
            policy,
            coordinate_contract=coordinate_contract,
            source_id=source_id,
            source_format=source_format,
            source_digest=source_digest,
            import_policy_id=import_policy_id,
            tessellation=tessellation,
            has_curved_native=has_curved_native,
        )
    except CadInterchangeError:
        raise
    except ValueError as err:
        active_v_labels, active_e_labels, _ = _provenance_maps(active_stage)
        src_ent = _default_provenance_entity(
            active_stage, active_e_labels, active_v_labels
        )
        defect = BRepHealingDefect(
            src_ent,
            "irrecoverable-topology",
            overall_disp,
            policy.max_healing_tolerance,
            str(err),
        )
        raise BRepHealingFailure(
            str(err), defects=(defect,), entity=src_ent, stage=active_stage
        ) from err

    had_geometric_edits = any(
        (
            recovered_pcurves,
            stitched_edges,
            merged_vertices,
            collapsed_micro,
            removed_slivers,
            normalized_seams,
            capped_faces,
            max_v_disp > 0.0,
            max_e_disp > 0.0,
            max_f_disp > 0.0,
        )
    )
    if had_geometric_edits:
        max_f_disp = max(max_f_disp, pub_max_gap)
    overall_disp = max(max_v_disp, max_e_disp, max_f_disp)
    effective_pub_check = max(overall_disp, pub_max_gap)
    _enforce_healing_budget(
        active_stage,
        policy,
        effective_pub_check,
        f"Certified post-publication healing gap {effective_pub_check:.3e} exceeds "
        f"max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
    )

    model, extra_flips = _finish_healed_shell_proof(
        model,
        active_stage,
        stage,
        policy,
        shell_labels,
        originally_closed_shells,
        records,
        healed_entity_maps,
    )
    flipped_shells += extra_flips

    displacements = BRepHealingDisplacements(
        vertex=max_v_disp,
        edge=max_e_disp,
        face=max_f_disp,
    )
    counts = BRepHealingCounts(
        recovered_pcurves=recovered_pcurves,
        stitched_edges=stitched_edges,
        merged_vertices=merged_vertices,
        collapsed_micro_edges=collapsed_micro,
        removed_sliver_faces=removed_slivers,
        normalized_seams=normalized_seams,
        flipped_shells=flipped_shells,
        capped_faces=capped_faces,
    )
    evidence, losses = _healing_receipt(
        model, policy, source_rev, records, displacements, counts
    )
    return model, evidence, losses


def _finish_healed_shell_proof(
    model: BRepModel,
    active_stage: CadStage,
    stage: CadStage,
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    originally_closed_shells: bool,
    records: list[BRepHealingEntityRecord],
    healed_entity_maps: dict[str, dict[int, int]],
) -> tuple[BRepModel, int]:
    face_labels_final = tuple(face.label for face in active_stage.faces)
    face_mesh_cache = _audit_model_shells_and_self_intersection(
        model, policy, shell_labels, face_labels_final, originally_closed_shells
    )
    model, extra_flips = _orient_general_shells_on_model(
        model,
        policy,
        shell_labels,
        records,
        face_mesh_cache=face_mesh_cache,
    )
    if len(model.geometry.solid_shells) != len(stage.solids):
        healed_entity_maps["solid"] = {}
    active_stage.healed_entity_maps = healed_entity_maps
    _sync_stage_state(stage, active_stage)
    return model, extra_flips


def _healing_receipt(
    model: BRepModel,
    policy: BRepHealingPolicy,
    source_rev: str,
    records: Sequence[BRepHealingEntityRecord],
    displacements: BRepHealingDisplacements,
    counts: BRepHealingCounts,
) -> tuple[BRepHealingEvidence, tuple[AdapterLoss, ...]]:
    any_modified = counts.total > 0 or displacements.maximum > 0.0
    evidence = BRepHealingEvidence(
        source_revision=source_rev,
        healed_revision=model.source_revision,
        policy_id=policy.policy_id,
        entity_map=records,
        displacements=displacements,
        counts=counts,
        defects=(),
        changes_interpretation=bool(any_modified and policy.changes_geometry),
    )
    losses: tuple[AdapterLoss, ...] = ()
    if any_modified:
        losses = (
            AdapterLoss(
                f"geometry.brep-healing:{evidence.evidence_id[:16]}",
                "import",
                "transformed",
                f"Audited B-Rep healing applied under policy {policy.policy_id[:16]} "
                f"(max_displacement={displacements.maximum:.17g} <= "
                f"max_healing_tolerance={policy.max_healing_tolerance:.17g}, "
                f"recovered_pcurves={counts.recovered_pcurves}, stitched_edges={counts.stitched_edges}, "
                f"merged_vertices={counts.merged_vertices}, collapsed_micro_edges={counts.collapsed_micro_edges}, "
                f"removed_sliver_faces={counts.removed_sliver_faces}, normalized_seams={counts.normalized_seams}, "
                f"flipped_shells={counts.flipped_shells}, capped_faces={counts.capped_faces}).",
                changes_interpretation=evidence.changes_interpretation,
            ),
        )
    return evidence, losses


def _open_edge_defects(
    stage: CadStage,
    topo: object,
    open_edge_ids: np.ndarray,
    e_labels: dict[int, str],
    policy: BRepHealingPolicy,
    edge_node_to_orig: dict[int, list[int]] | None = None,
    /,
) -> tuple[BRepHealingDefect, ...]:
    """Build structured defects naming offending STEP/IGES edge #ids and gaps."""
    from ..._meshcore import NativeBrepTopology

    if not isinstance(topo, NativeBrepTopology):
        return ()
    vp = np.asarray(topo.vertex_points, dtype=np.float64)
    ev = np.asarray(topo.edge_vertices, dtype=np.int32)
    ecn = np.asarray(topo.edge_curve_nodes, dtype=np.int32)
    er = np.asarray(topo.edge_ranges, dtype=np.float64)
    open_list = [int(eid) for eid in open_edge_ids.tolist()]
    if not open_list:
        return ()
    open_arr = np.asarray(open_list, dtype=np.int32)
    mids = 0.5 * (vp[ev[open_arr, 0]] + vp[ev[open_arr, 1]])
    if mids.shape[0] >= 2:
        diffs = mids[:, None, :] - mids[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        np.fill_diagonal(dists, float("inf"))
        nearest_vals = np.min(dists, axis=1)
    else:
        nearest_vals = np.full((mids.shape[0],), float("inf"), dtype=np.float64)

    defects: list[BRepHealingDefect] = []
    for idx, e in enumerate(open_list):
        orig_ei = _resolve_orig_edge_index(
            stage,
            int(ecn[e]),
            float(er[e, 0]),
            float(er[e, 1]),
            vp[ev[e, 0]],
            vp[ev[e, 1]],
            edge_node_to_orig,
        )
        src_label = e_labels.get(orig_ei, f"edge:{orig_ei if orig_ei >= 0 else e}")
        nearest = float(nearest_vals[idx])
        defects.append(
            BRepHealingDefect(
                src_label,
                "open-edge",
                nearest,
                policy.max_healing_tolerance,
                f"Open edge {src_label} could not be stitched within "
                f"max_healing_tolerance={policy.max_healing_tolerance:.3e} "
                f"(nearest_open_edge_distance={nearest:.3e}).",
            )
        )
    return tuple(defects)


def _model_occurrence_scale(model: BRepModel, /) -> float:
    """Upper bound on physical displacement amplification across assembly occurrences."""
    max_scale = 1.0
    for occ in model.geometry.assembly_graph.iter_occurrences():
        matrix = occ.placement.matrix
        cols = [tuple(matrix[row][col] for row in range(3)) for col in range(3)]
        dots = [
            [
                sum((cols[i][k] * cols[j][k] for k in range(3)), Fraction(0))
                for j in range(3)
            ]
            for i in range(3)
        ]
        if all(
            dots[i][j] == (Fraction(1) if i == j else Fraction(0))
            for i in range(3)
            for j in range(3)
        ):
            continue
        frob_sq = sum((dots[i][i] for i in range(3)), Fraction(0))
        occ_bound = float(square_root_interval(frob_sq)[1])
        if occ_bound > max_scale:
            max_scale = occ_bound
    return max_scale


@checked
def _model_to_cad_stage(model: BRepModel, policy: BRepHealingPolicy, /) -> CadStage:
    """Convert an existing ``BRepModel`` into a mutable ``CadStage`` for healing."""
    geometry = model.geometry
    raw_scale = float(model.report.curve_surface_scale)
    stage_scale = raw_scale if isfinite(raw_scale) and raw_scale > 0.0 else 1.0
    stage = CadStage(
        stage_scale,
        None,
        relative_geometric_tolerance=max(
            1.0e-8,
            float(model.report.curve_surface_tolerance) / stage_scale,
        ),
        healing_tolerance=policy.max_healing_tolerance,
    )
    vp = np.asarray(geometry.vertex_points, dtype=np.float64)
    for vi in range(vp.shape[0]):
        stage.vertex(vp[vi], f"vertex:{vi}")

    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    stage.curves = [c for c in geometry.curves if isinstance(c, AbstractCurve)]
    if len(stage.curves) != len(geometry.curves):
        raise ValueError("heal_brep_model requires explicit AbstractCurve carriers.")
    stage.edge_curves = list(geometry.edge_curves)
    stage.edge_ranges = [(float(r[0]), float(r[1])) for r in ranges]
    stage.edge_vertices = list(geometry.edge_vertices)
    for ei in range(len(geometry.edge_curves)):
        stage.provenance.append((f"edge:{ei}", f"edge:{ei}"))

    orientations = np.asarray(model.orientation, dtype=np.float64)
    for fi, loops in enumerate(geometry.face_loops):
        staged_loops: list[list[StagedCoedge]] = []
        for loop in loops:
            staged_loop: list[StagedCoedge] = []
            for coedge in loop:
                pc = geometry.pcurves[coedge]
                if not isinstance(pc, AbstractCurve):
                    raise ValueError(
                        "heal_brep_model requires explicit AbstractCurve p-curves."
                    )
                staged_loop.append(
                    StagedCoedge(
                        geometry.coedge_edges[coedge],
                        geometry.coedge_senses[coedge],
                        pc,
                        f"coedge:{coedge}",
                        origin="file",
                    )
                )
            staged_loops.append(staged_loop)
        stage.face(
            model.patches[fi],
            staged_loops,
            1 if orientations[fi] >= 0.0 else -1,
            model.physical_tags[fi],
            f"face:{fi}",
            outer_known=True,
        )
    shells_out: list[tuple[list[int], bool]] = []
    for faces in geometry.shell_faces:
        edge_counts: dict[int, int] = defaultdict(int)
        for fi in faces:
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] >= 0:
                        edge_counts[edge] += 1
        is_closed = bool(edge_counts) and all(cnt == 2 for cnt in edge_counts.values())
        shells_out.append((list(faces), is_closed))
    stage.shells = shells_out
    stage.shell_orientations = {
        idx: list(orients) for idx, orients in enumerate(geometry.shell_orientations)
    }
    stage.solids = [list(shells) for shells in geometry.solid_shells]
    stage.assembly_graph = geometry.assembly_graph
    return stage


@checked
def heal_brep_model(
    model: BRepModel,
    policy: BRepHealingPolicy | None = None,
) -> tuple[BRepModel, BRepHealingEvidence]:
    """Heal an existing ``BRepModel`` under an explicit ``BRepHealingPolicy``."""
    active_policy = BRepHealingPolicy() if policy is None else policy
    model.require_current()
    source_rev = model.source_revision

    if not active_policy.any_healing_enabled:
        return (
            model,
            BRepHealingEvidence(
                source_revision=source_rev,
                healed_revision=source_rev,
                policy_id=active_policy.policy_id,
                entity_map=(),
                displacements=BRepHealingDisplacements(),
                counts=BRepHealingCounts(),
                defects=(),
                changes_interpretation=False,
            ),
        )

    occ_scale = _model_occurrence_scale(model)
    if occ_scale > 1.0 and active_policy.max_healing_tolerance > 0.0:
        local_tol = active_policy.max_healing_tolerance / occ_scale
        local_min_edge = min(active_policy.min_edge_length / occ_scale, local_tol)
        local_policy = BRepHealingPolicy(
            add_missing_seams=active_policy.add_missing_seams,
            reverse_inverted_shells=active_policy.reverse_inverted_shells,
            orient_face_senses=active_policy.orient_face_senses,
            recover_general_pcurves=active_policy.recover_general_pcurves,
            stitch_gapped_topology=active_policy.stitch_gapped_topology,
            collapse_micro_edges=active_policy.collapse_micro_edges,
            min_edge_length=local_min_edge,
            remove_sliver_faces=active_policy.remove_sliver_faces,
            normalize_periodic_seams=active_policy.normalize_periodic_seams,
            orient_general_shells=active_policy.orient_general_shells,
            cap_missing_faces=active_policy.cap_missing_faces,
            max_healing_tolerance=local_tol,
        )
    else:
        local_policy = active_policy

    stage = _model_to_cad_stage(model, local_policy)
    tessellation = (
        None
        if model.tessellation is None
        else BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    )
    healed_model, evidence, _ = heal_cad_stage(
        stage,
        local_policy,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=canonical_fingerprint(
            {
                "kind": "brep-model-healing",
                "base_policy": model.report.import_policy_id,
                "healing_policy": active_policy.policy_id,
            }
        ),
        tessellation=tessellation,
        shell_labels=tuple(f"shell:{i}" for i in range(len(model.geometry.shell_faces))),
    )
    if occ_scale > 1.0:
        scale_f = Fraction.from_float(occ_scale)
        scaled_records = tuple(
            BRepHealingEntityRecord(
                rec.source_entity,
                rec.target_entity,
                rec.entity_kind,
                rec.action,
                fraction_up(Fraction.from_float(rec.displacement_bound) * scale_f),
                rec.detail,
            )
            for rec in evidence.entity_map
        )
        scaled_disp = BRepHealingDisplacements(
            vertex=fraction_up(
                Fraction.from_float(evidence.displacements.vertex) * scale_f
            ),
            edge=fraction_up(Fraction.from_float(evidence.displacements.edge) * scale_f),
            face=fraction_up(Fraction.from_float(evidence.displacements.face) * scale_f),
        )
    else:
        scaled_records = evidence.entity_map
        scaled_disp = evidence.displacements

    if (
        active_policy.max_healing_tolerance > 0.0
        and scaled_disp.maximum > active_policy.max_healing_tolerance
    ):
        defect = BRepHealingDefect(
            "shell:0",
            "tolerance-exceeded",
            scaled_disp.maximum,
            active_policy.max_healing_tolerance,
            f"Occurrence-scaled healing displacement {scaled_disp.maximum:.3e} "
            f"exceeds max_healing_tolerance={active_policy.max_healing_tolerance:.3e}.",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity="shell:0")

    final_evidence = BRepHealingEvidence(
        source_revision=source_rev,
        healed_revision=healed_model.source_revision,
        policy_id=active_policy.policy_id,
        entity_map=scaled_records,
        displacements=scaled_disp,
        counts=evidence.counts,
        defects=evidence.defects,
        changes_interpretation=evidence.changes_interpretation,
    )
    return healed_model, final_evidence


def _triangulate_stage_face(
    stage: CadStage, face: StagedFace, /
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a clean triangle soup from a possibly gapped ``StagedFace``."""
    patch = face.patch
    if not face.loops:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    outer = face.loops[0]
    ring_pts: list[np.ndarray] = []
    for coedge in outer:
        edge = coedge.edge
        cidx = stage.edge_curves[edge]
        if cidx < 0:
            continue
        curve = stage.curves[cidx]
        t0, t1 = stage.edge_ranges[edge]
        n_seg = 1 if isinstance(curve, (LineCurve, ExactLineCurve)) else 12
        ts = (
            np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
            if coedge.sense > 0
            else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
        )
        ring_pts.append(eval_curve_host(curve, ts).reshape((-1, 3)))
    if not ring_pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    poly3 = np.concatenate(ring_pts, axis=0)
    if poly3.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    if isinstance(patch, PlanePatch):
        uv, _ = _plane_frame_uv(patch, poly3)
        tris = _ear_clip_polygon_2d(uv)
    else:
        centered = poly3 - np.mean(poly3, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        uv = centered @ vt[:2].T
        tris = _ear_clip_polygon_2d(uv)
    if face.orientation < 0 and tris.shape[0] > 0:
        tris = tris[:, ::-1].copy()
    return poly3, tris


@checked
def handoff_unhealed_brep_to_surface_mesh(
    stage_or_model: CadStage | BRepModel,
    *,
    tolerance: float,
) -> UnhealedBRepMeshHandoff:
    """Extract a triangle soup and surface-repair policy from an unhealed B-Rep."""
    tol = _require_nonnegative_finite(
        tolerance, "handoff_unhealed_brep_to_surface_mesh.tolerance"
    )
    if tol <= 0.0:
        raise ValueError(
            "handoff_unhealed_brep_to_surface_mesh.tolerance must be positive."
        )
    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    face_indices: list[np.ndarray] = []
    face_labels: list[str] = []
    offset = 0

    match stage_or_model:
        case CadStage():
            for fi, face in enumerate(stage_or_model.faces):
                face_labels.append(face.label)
                pts, tris = _triangulate_stage_face(stage_or_model, face)
                if pts.shape[0] == 0 or tris.shape[0] == 0:
                    continue
                all_verts.append(pts)
                all_tris.append(tris + offset)
                face_indices.append(np.full((tris.shape[0],), fi, dtype=np.int32))
                offset += pts.shape[0]
        case BRepModel():
            geometry = stage_or_model.geometry
            orients = np.asarray(stage_or_model.orientation, dtype=np.float64)
            for fi, patch in enumerate(stage_or_model.patches):
                face_labels.append(f"face:{fi}:{stage_or_model.physical_tags[fi]}")
                pts, tris = _sample_face_triangles(
                    patch, geometry, fi, 1 if orients[fi] >= 0.0 else -1
                )
                if pts.shape[0] == 0 or tris.shape[0] == 0:
                    continue
                all_verts.append(pts)
                all_tris.append(tris + offset)
                face_indices.append(np.full((tris.shape[0],), fi, dtype=np.int32))
                offset += pts.shape[0]
        case _:
            assert_never(stage_or_model)

    if not all_verts or not all_tris:
        raise ValueError("Cannot extract surface mesh handoff from an empty B-Rep.")
    vertices = np.concatenate(all_verts, axis=0)
    triangles = np.concatenate(all_tris, axis=0)
    tri_faces = np.concatenate(face_indices, axis=0)
    diag = float(np.linalg.norm(np.max(vertices, axis=0) - np.min(vertices, axis=0)))
    hole_diam = max(10.0 * tol, 2.0 * diag)
    rec_policy = SurfaceRepairPolicy(
        weld_tolerance=tol,
        t_junction_tolerance=tol,
        drop_degenerate_triangles=True,
        fill_holes=True,
        max_hole_edges=128,
        max_hole_diameter=hole_diam,
        orient_shells=True,
        extract_solid=True,
        require_watertight=False,
    )
    return UnhealedBRepMeshHandoff(
        vertices=vertices,
        triangles=triangles,
        tolerance=tol,
        source_face_labels=face_labels,
        triangle_face_indices=tri_faces,
        recommended_repair_policy=rec_policy,
    )
