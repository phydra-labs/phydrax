#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from ..._physical import SpatialCoordinateContract as SpatialCoordinateContract
from ...discretization._cell_mesh import CellMesh as CellMesh
from ...meshing._contracts import (
    SurfaceMeshingSpec as SurfaceMeshingSpec,
    VolumeFillStrategy as VolumeFillStrategy,
    VolumeMeshingSpec as VolumeMeshingSpec,
)
from ...meshing._local_metric import (
    execute_local_metric_adaptation as execute_local_metric_adaptation,
)
from .._periodic import PeriodicPointOrbits as PeriodicPointOrbits
from ._native_options import NativeMeshingOptions as NativeMeshingOptions
from ._periodic._authority import (
    _adapt_owner_local_periodic_assembly as _adapt_owner_local_periodic_assembly,
    _canonical_periodic_face_key as _canonical_periodic_face_key,
    _canonical_periodic_vertex_orbits as _canonical_periodic_vertex_orbits,
    _owner_local_periodic_adaptive_target as _owner_local_periodic_adaptive_target,
    _owner_local_periodic_assembly_from_state as _owner_local_periodic_assembly_from_state,
    _owner_local_periodic_face_graph as _owner_local_periodic_face_graph,
    _owner_local_periodic_mesh_authority as _owner_local_periodic_mesh_authority,
    _owner_local_periodic_source_authority as _owner_local_periodic_source_authority,
    _owner_local_periodic_source_content_identity as _owner_local_periodic_source_content_identity,
    _owner_local_periodic_successor_authority as _owner_local_periodic_successor_authority,
    _owner_local_require_periodic_face_coverage as _owner_local_require_periodic_face_coverage,
    _owner_local_require_periodic_volume as _owner_local_require_periodic_volume,
    _refresh_owner_local_periodic_delaunay_source as _refresh_owner_local_periodic_delaunay_source,
    _repartition_owner_local_periodic_assembly as _repartition_owner_local_periodic_assembly,
    _require_owner_local_periodic_adaptive_target_current as _require_owner_local_periodic_adaptive_target_current,
    _require_owner_local_periodic_view_current as _require_owner_local_periodic_view_current,
    _require_stored_power_face_evidence as _require_stored_power_face_evidence,
)
from ._periodic._controls_adapt import (
    _adapt_periodic_tetrahedra as _adapt_periodic_tetrahedra,
    _adapt_periodic_triangles as _adapt_periodic_triangles,
    _cell_regions_in_entity_order as _cell_regions_in_entity_order,
    _lifted_rows_for_quotient_ids as _lifted_rows_for_quotient_ids,
    _minimum_periodic_triangle_angle as _minimum_periodic_triangle_angle,
    _orbits_have_uniform_values as _orbits_have_uniform_values,
    _periodic_metric_controls as _periodic_metric_controls,
    _periodic_quotient_entity_ids as _periodic_quotient_entity_ids,
    _periodic_quotient_entity_set_id as _periodic_quotient_entity_set_id,
    _periodic_target_size_scopes as _periodic_target_size_scopes,
    _publish_algebraic_periodic_carrier as _publish_algebraic_periodic_carrier,
    _quotient_ids_for_lifted_ids as _quotient_ids_for_lifted_ids,
    _target_cell_regions as _target_cell_regions,
)
from ._periodic._migration import (
    _migrate_owner_local_periodic_delaunay_data as _migrate_owner_local_periodic_delaunay_data,
    _migrate_owner_local_periodic_power_source as _migrate_owner_local_periodic_power_source,
    _owner_local_periodic_exchange_json_messages as _owner_local_periodic_exchange_json_messages,
    _owner_local_periodic_graph_neighbor_owners as _owner_local_periodic_graph_neighbor_owners,
    _owner_local_periodic_graph_vertex_owners as _owner_local_periodic_graph_vertex_owners,
    _owner_local_periodic_vertex_owners_from_cells as _owner_local_periodic_vertex_owners_from_cells,
    _partition_owner_local_periodic_power_cells as _partition_owner_local_periodic_power_cells,
)
from ._periodic._owner_delaunay import (
    _compose_owner_local_periodic_coordinate_ancestry as _compose_owner_local_periodic_coordinate_ancestry,
    _evaluate_owner_local_periodic_coordinate_ancestry as _evaluate_owner_local_periodic_coordinate_ancestry,
    _initial_owner_local_periodic_coordinate_ancestry as _initial_owner_local_periodic_coordinate_ancestry,
    _owner_local_periodic_adaptive_mesh_data as _owner_local_periodic_adaptive_mesh_data,
    _owner_local_periodic_bounds as _owner_local_periodic_bounds,
    _owner_local_periodic_candidate_from_accepted_view as _owner_local_periodic_candidate_from_accepted_view,
    _owner_local_periodic_candidate_from_mesh_data as _owner_local_periodic_candidate_from_mesh_data,
    _owner_local_periodic_delaunay_candidate as _owner_local_periodic_delaunay_candidate,
    _owner_local_periodic_delaunay_mesh_data as _owner_local_periodic_delaunay_mesh_data,
    _owner_local_periodic_delaunay_neighbor_halo as _owner_local_periodic_delaunay_neighbor_halo,
    _owner_local_periodic_delaunay_view_mesh_data as _owner_local_periodic_delaunay_view_mesh_data,
    _owner_local_periodic_source_from_view as _owner_local_periodic_source_from_view,
    _owner_local_periodic_support_exchange as _owner_local_periodic_support_exchange,
    _owner_local_source_bank as _owner_local_source_bank,
    _periodic_ancestry_stencil as _periodic_ancestry_stencil,
    _periodic_vertex_ancestry_payload as _periodic_vertex_ancestry_payload,
    _rational_stencil_row as _rational_stencil_row,
)
from ._periodic._prepared import (
    prepare_native_periodic as prepare_native_periodic,
    PreparedNativePeriodic as PreparedNativePeriodic,
    rebuild_owner_local_periodic_assembly_from_shards as rebuild_owner_local_periodic_assembly_from_shards,
)
from ._periodic._source import (
    _OwnerLocalPeriodicFaceKey as _OwnerLocalPeriodicFaceKey,
    _OwnerLocalPeriodicFaceRow as _OwnerLocalPeriodicFaceRow,
    _OwnerLocalPeriodicFaceRows as _OwnerLocalPeriodicFaceRows,
    _OwnerLocalPeriodicMeshAuthority as _OwnerLocalPeriodicMeshAuthority,
    _OwnerLocalPeriodicSourceRefresh as _OwnerLocalPeriodicSourceRefresh,
    _OwnerLocalPeriodicSuccessorAuthority as _OwnerLocalPeriodicSuccessorAuthority,
    _PeriodicGraphCellPayload as _PeriodicGraphCellPayload,
    _PeriodicGraphMigrationPayload as _PeriodicGraphMigrationPayload,
    _PeriodicGraphSourcePointPayload as _PeriodicGraphSourcePointPayload,
    _PeriodicGraphVertexCoordinateAncestryPayload as _PeriodicGraphVertexCoordinateAncestryPayload,
    _PeriodicGraphVertexPayload as _PeriodicGraphVertexPayload,
    _PeriodicHaloCellPayload as _PeriodicHaloCellPayload,
    NativePeriodicSource as NativePeriodicSource,
    np as np,
)


# Preserve canonical module identity for fingerprinting and persistence.
for _exported_type in (
    _PeriodicGraphVertexCoordinateAncestryPayload,
    _PeriodicGraphVertexPayload,
    _PeriodicGraphCellPayload,
    _PeriodicGraphSourcePointPayload,
    _PeriodicGraphMigrationPayload,
    _PeriodicHaloCellPayload,
    _OwnerLocalPeriodicMeshAuthority,
    _OwnerLocalPeriodicSuccessorAuthority,
    _OwnerLocalPeriodicSourceRefresh,
    NativePeriodicSource,
    PreparedNativePeriodic,
):
    _exported_type.__module__ = __name__
del _exported_type


__all__ = [
    "NativePeriodicSource",
    "PreparedNativePeriodic",
    "prepare_native_periodic",
    "rebuild_owner_local_periodic_assembly_from_shards",
]
