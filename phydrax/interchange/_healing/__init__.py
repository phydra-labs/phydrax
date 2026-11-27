#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical displacement-bounded B-Rep healing package."""

from __future__ import annotations

from ._capping import (
    _cap_open_boundary_loops as _cap_open_boundary_loops,
    _find_open_boundary_cycles as _find_open_boundary_cycles,
)
from ._pcurve_recovery import (
    _align_loop_periodic_pcurves as _align_loop_periodic_pcurves,
    _curve_sample_bbox as _curve_sample_bbox,
    _eval_curve_np as _eval_curve_np,
    _plane_frame_uv as _plane_frame_uv,
    _project_curve_to_plane as _project_curve_to_plane,
    _provenance_maps as _provenance_maps,
    _recover_missing_stage_pcurves as _recover_missing_stage_pcurves,
    _refit_edge_curve_to_vertices as _refit_edge_curve_to_vertices,
    _stage_revision_fingerprint as _stage_revision_fingerprint,
    _unwrap_surface_base as _unwrap_surface_base,
    recover_certified_pcurve_native,
)
from ._pipeline import (
    _assemble_healed_model as _assemble_healed_model,
    _model_occurrence_scale as _model_occurrence_scale,
    _model_to_cad_stage as _model_to_cad_stage,
    _publish_healed_stage as _publish_healed_stage,
    handoff_unhealed_brep_to_surface_mesh,
    heal_brep_model,
    heal_cad_stage,
)
from ._policy import (
    add_cylinder_seam,
    audit_shells,
    BRepHealingAction,
    BRepHealingCounts,
    BRepHealingDefect,
    BRepHealingDefectKind,
    BRepHealingDisplacements,
    BRepHealingEntityKind,
    BRepHealingEntityRecord,
    BRepHealingEvidence,
    BRepHealingFailure,
    BRepHealingPolicy,
    CertifiedPCurveRecovery,
    repair_record,
    repair_shells,
    supporting_plane_sense,
    UnhealedBRepMeshHandoff,
)
from ._seam_and_sliver import (
    _insert_periodic_band_seams as _insert_periodic_band_seams,
    _prune_collapsed_edges_and_slivers as _prune_collapsed_edges_and_slivers,
    _split_t_junction_open_edges as _split_t_junction_open_edges,
)
from ._shell_audit import (
    _audit_model_shells_and_self_intersection as _audit_model_shells_and_self_intersection,
    _ear_clip_polygon_2d as _ear_clip_polygon_2d,
    _orient_general_shells_on_model as _orient_general_shells_on_model,
    _point_in_polygon_2d as _point_in_polygon_2d,
    _points_in_polygon_2d as _points_in_polygon_2d,
    _sample_face_triangles as _sample_face_triangles,
    _shell_signed_volume_quadrature as _shell_signed_volume_quadrature,
    _shell_volume_sign_general as _shell_volume_sign_general,
)
from ._topology_marshal import (
    _marshal_stage_to_native_session as _marshal_stage_to_native_session,
    _unmarshal_healed_topology as _unmarshal_healed_topology,
)


__all__ = [
    "BRepHealingAction",
    "BRepHealingCounts",
    "BRepHealingDefect",
    "BRepHealingDefectKind",
    "BRepHealingDisplacements",
    "BRepHealingEntityKind",
    "BRepHealingEntityRecord",
    "BRepHealingEvidence",
    "BRepHealingFailure",
    "BRepHealingPolicy",
    "CertifiedPCurveRecovery",
    "UnhealedBRepMeshHandoff",
    "add_cylinder_seam",
    "audit_shells",
    "handoff_unhealed_brep_to_surface_mesh",
    "heal_brep_model",
    "heal_cad_stage",
    "recover_certified_pcurve_native",
    "repair_record",
    "repair_shells",
    "supporting_plane_sense",
]
