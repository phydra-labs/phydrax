#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Mesh ownership, ghost residency, and ownership migration across revisions.

Ownership comes from weighted contiguous ranges along Morton or Hilbert
space-filling curves, native multilevel graph partitioning, an explicitly
selected METIS comparison, or a provider. Ghost layers are breadth-first
face-adjacency reach. Transitions carry ownership through mesh lineage onto
adapted parts, repartition only when inherited ownership is out of balance,
and migrate cell data through explicit send/receive sparse relations.
"""

from __future__ import annotations

from ._collective_transport import (
    _owner_channel_exchange as _owner_channel_exchange,
    _owner_directory_bucket as _owner_directory_bucket,
    _owner_exchange_message_banks as _owner_exchange_message_banks,
    _owner_group_allgather as _owner_group_allgather,
    _owner_group_differing_declarations as _owner_group_differing_declarations,
    _owner_group_fail_if_any as _owner_group_fail_if_any,
    _owner_group_fail_with_reasons as _owner_group_fail_with_reasons,
    _OWNER_LOCAL_IDENTITY_BUCKET_COUNT as _OWNER_LOCAL_IDENTITY_BUCKET_COUNT,
    _owner_local_multiset_identity as _owner_local_multiset_identity,
    _owner_message_channel as _owner_message_channel,
    _OWNER_METADATA_AXIS as _OWNER_METADATA_AXIS,
    _OWNER_METADATA_HEADER as _OWNER_METADATA_HEADER,
    _OWNER_METADATA_MINIMUM_WIDTH as _OWNER_METADATA_MINIMUM_WIDTH,
    _owner_metadata_rows as _owner_metadata_rows,
    _owner_pair_channel_plan as _owner_pair_channel_plan,
    _OWNER_REASON_BYTES as _OWNER_REASON_BYTES,
    _owner_ring_message_channel as _owner_ring_message_channel,
    _periodic_fractional_bounds_from_cartesian as _periodic_fractional_bounds_from_cartesian,
    _periodic_fractional_point_bounds as _periodic_fractional_point_bounds,
    _periodic_power_support_boxes as _periodic_power_support_boxes,
    _periodic_support_owner_routes as _periodic_support_owner_routes,
    _periodic_support_point_rows as _periodic_support_point_rows,
)
from ._owner_directory import (
    _build_sharded_owner_directory as _build_sharded_owner_directory,
    _owner_directory_lookup as _owner_directory_lookup,
    _owner_group_minimum_owner_ranks as _owner_group_minimum_owner_ranks,
    _sharded_owner_directory_id as _sharded_owner_directory_id,
    _stored_owner_directory_banks as _stored_owner_directory_banks,
    repack_sharded_owner_directory as repack_sharded_owner_directory,
    ShardedOwnerDirectoryData as ShardedOwnerDirectoryData,
    ShardedOwnerDirectoryWitness as ShardedOwnerDirectoryWitness,
)
from ._shard_geometry import (
    _balance_feasible as _balance_feasible,
    _carrier_adjacency as _carrier_adjacency,
    _cell_centroids as _cell_centroids,
    _cell_weights as _cell_weights,
    _contiguous_ranges as _contiguous_ranges,
    _curve_codes as _curve_codes,
    _grow_ownership as _grow_ownership,
    _lineage_routes as _lineage_routes,
    _LocalCellGeometry as _LocalCellGeometry,
    _LocalCellGeometryBlock as _LocalCellGeometryBlock,
    _MAXIMUM_CURVE_DEPTH as _MAXIMUM_CURVE_DEPTH,
    _native_cell_ids as _native_cell_ids,
    _OWNER_LOCAL_SHARD_SIMPLICES as _OWNER_LOCAL_SHARD_SIMPLICES,
    _padded_rows as _padded_rows,
    _partition_owners as _partition_owners,
    _periodic_layout as _periodic_layout,
    _periodic_mesh as _periodic_mesh,
    _relabel_to_inherited as _relabel_to_inherited,
    _require_periodic_mesh as _require_periodic_mesh,
    _rows_of as _rows_of,
    _shard_entity_keys as _shard_entity_keys,
    _shard_simplex_measure as _shard_simplex_measure,
    _split_rows as _split_rows,
    _structured_adjacency as _structured_adjacency,
    _supplied_halos as _supplied_halos,
    _tensor_owners as _tensor_owners,
    _transition_owners as _transition_owners,
    MeshDistribution as MeshDistribution,
    MeshDistributionTransition as MeshDistributionTransition,
    MeshPartitionEvidence as MeshPartitionEvidence,
    MeshPartitionKind as MeshPartitionKind,
    MeshPartitionPolicy as MeshPartitionPolicy,
    OwnerLocalCellShardRows as OwnerLocalCellShardRows,
    OwnerLocalCoordinateMap as OwnerLocalCoordinateMap,
    prepare_distribution_transition as prepare_distribution_transition,
    prepare_mesh_distribution as prepare_mesh_distribution,
)
from ._shard_prepare import (
    _owner_local_keyed_target_owners as _owner_local_keyed_target_owners,
    _owner_local_state_payload as _owner_local_state_payload,
    _owner_local_state_value_identity as _owner_local_state_value_identity,
    _partition_owner_local_periodic_candidate as _partition_owner_local_periodic_candidate,
    _transfer_owner_local_graph_keyed_values as _transfer_owner_local_graph_keyed_values,
    OwnerLocalGraphKeyedStateTransfer as OwnerLocalGraphKeyedStateTransfer,
    OwnerLocalGraphMigrationEvidence as OwnerLocalGraphMigrationEvidence,
    OwnerLocalGraphPartitionEvidence as OwnerLocalGraphPartitionEvidence,
    OwnerLocalTopologyTransferRoute as OwnerLocalTopologyTransferRoute,
    partition_owner_local_graph as partition_owner_local_graph,
    prepare_owner_local_cell_shard as prepare_owner_local_cell_shard,
)


# Preserve canonical module identity for fingerprinting, serialization, and
# PyTree definitions across the internal subpackage decomposition.
for _exported_class in (
    _LocalCellGeometryBlock,
    _LocalCellGeometry,
    MeshPartitionKind,
    MeshPartitionPolicy,
    MeshPartitionEvidence,
    ShardedOwnerDirectoryWitness,
    ShardedOwnerDirectoryData,
    MeshDistribution,
    MeshDistributionTransition,
    OwnerLocalGraphPartitionEvidence,
    OwnerLocalGraphMigrationEvidence,
    OwnerLocalTopologyTransferRoute,
    OwnerLocalGraphKeyedStateTransfer,
    OwnerLocalCoordinateMap,
    OwnerLocalCellShardRows,
):
    _exported_class.__module__ = __name__
del _exported_class


__all__ = [
    "OwnerLocalCellShardRows",
    "OwnerLocalCoordinateMap",
    "OwnerLocalGraphPartitionEvidence",
    "OwnerLocalGraphMigrationEvidence",
    "OwnerLocalGraphKeyedStateTransfer",
    "partition_owner_local_graph",
    "ShardedOwnerDirectoryData",
    "repack_sharded_owner_directory",
    "MeshDistributionTransition",
    "MeshPartitionEvidence",
    "MeshPartitionKind",
    "MeshPartitionPolicy",
    "prepare_owner_local_cell_shard",
    "prepare_distribution_transition",
    "prepare_mesh_distribution",
]
