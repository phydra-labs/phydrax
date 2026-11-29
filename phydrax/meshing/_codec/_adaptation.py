#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Mesh adaptation, mixed-hierarchy, and periodic-quotient archive codec handlers."""

from __future__ import annotations

from typing import Any, NoReturn

from ..._model._archive_io import _same_model_content
from ..._model._archive_registry import (
    _register_artifact_types,
    restore_model_archive_value,
    RestoreContext,
    TypeRegistrar,
)
from ..._model._structure import (
    FiniteElementHPEpochArchiveRecipe,
    MixedAdaptationPolicyArchiveRecipe,
    restore_row_record_recipes,
)


def mixed_adaptation_policy_recipe(policy: Any, /) -> MixedAdaptationPolicyArchiveRecipe:
    """Capture a mixed policy without serializing its live association capability."""
    from .._adaptation import MeshAdaptationPolicy, MeshAdaptationRoute

    if (
        type(policy) is not MeshAdaptationPolicy
        or policy.route is not MeshAdaptationRoute.NATIVE_MIXED
    ):
        raise TypeError("Expected the actual native mixed adaptation policy.")
    if policy.association_transfer is None or any(
        value is not None
        for value in (
            policy.device_policy,
            policy.provider,
            policy.provider_options,
            policy.distribution,
            policy.partition_policy,
        )
    ):
        raise ValueError("Mixed policy requires a source-bound association owner.")
    return MixedAdaptationPolicyArchiveRecipe(
        policy.protected_scopes,
        policy.compatibility.value,
        policy.predicate_mode.value,
        policy.relocation,
        policy.audit_policy,
        policy.association_transfer.transfer_id,
        policy.policy_id,
    )


def restore_mixed_adaptation_policy(
    recipe: MixedAdaptationPolicyArchiveRecipe, association_transfer: Any, /
) -> Any:
    """Rebind stored policy inputs to a freshly reconstructed association owner."""
    from ..._geometry_predicates import PredicateMode
    from ...discretization._cell_geometry_validity import CellValidityPolicy
    from .._adaptation import MeshAdaptationPolicy, MeshAdaptationRoute
    from .._association import BRepAssociationTransfer
    from .._association_composition import ComposedAssociationTransfer
    from .._audit import CellMeshAuditPolicy
    from .._bisection import BisectionCompatibility
    from .._implicit_association_transfer import ImplicitAssociationTransfer
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
    from .._mapped_reference_association import MappedReferenceAssociationTransfer
    from .._plc_association_transfer import PlcAssociationTransfer
    from .._surface_association_transfer import SurfaceAssociationTransfer

    if type(recipe) is not MixedAdaptationPolicyArchiveRecipe:
        raise TypeError("Expected canonical mixed adaptation policy inputs.")
    if not isinstance(
        association_transfer,
        (
            BRepAssociationTransfer,
            ImplicitAssociationTransfer,
            SurfaceAssociationTransfer,
            MappedReferenceAssociationTransfer,
            NativeLayerCoreAssociationTransfer,
            ComposedAssociationTransfer,
            PlcAssociationTransfer,
        ),
    ):
        raise TypeError("Expected a supported AssociationTransfer owner.")
    if association_transfer.transfer_id != recipe.association_transfer_id:
        raise ValueError("Rebuilt association transfer does not match the stored policy.")
    stored = recipe.audit_policy
    if type(stored) is not CellMeshAuditPolicy:
        raise TypeError("Stored adaptation audit policy has the wrong owner.")
    validity = CellValidityPolicy(
        relative_determinant_floor=stored.validity_policy.relative_determinant_floor,
        relative_planarity_tolerance=stored.validity_policy.relative_planarity_tolerance,
    )
    if validity.policy_id != stored.validity_policy.policy_id:
        raise ValueError("Stored audit validity policy changed.")
    audit = CellMeshAuditPolicy(
        unused_entities=stored.unused_entities,
        require_complete_association=stored.require_complete_association,
        minimum_measure=stored.minimum_measure,
        minimum_mean_ratio=stored.minimum_mean_ratio,
        maximum_aspect_ratio=stored.maximum_aspect_ratio,
        coincident_vertices=stored.coincident_vertices,
        coincident_vertex_tolerance=stored.coincident_vertex_tolerance,
        duplicate_cells=stored.duplicate_cells,
        nonmanifold=stored.nonmanifold,
        inconsistent_orientation=stored.inconsistent_orientation,
        watertight_boundary=stored.watertight_boundary,
        self_intersection=stored.self_intersection,
        invalid_geometry=stored.invalid_geometry,
        unresolved=stored.unresolved,
        validity_policy=validity,
    )
    if audit.policy_id != stored.policy_id:
        raise ValueError("Stored adaptation audit policy changed.")
    policy = MeshAdaptationPolicy(
        MeshAdaptationRoute.NATIVE_MIXED,
        protected_scopes=tuple(
            restore_model_archive_value(x) for x in recipe.protected_scopes
        ),
        compatibility=BisectionCompatibility(recipe.compatibility),
        predicate_mode=PredicateMode(recipe.predicate_mode),
        relocation=recipe.relocation,
        audit_policy=audit,
        association_transfer=association_transfer,
    )
    if policy.policy_id != recipe.expected_policy_id:
        raise ValueError("Rebuilt mixed adaptation policy identity changed.")
    return policy


def _restore_mesh_adaptation_result(item: Any, _restore: RestoreContext, /) -> Any:
    from .._adaptation import MeshAdaptationResult

    return MeshAdaptationResult.from_stored_fields(restore_row_record_recipes(item))


def _restore_mixed_layer_columns(item: Any, _restore: RestoreContext, /) -> Any:
    from .._mixed_adaptation import MixedLayerColumns

    columns = MixedLayerColumns(
        item.cell_ids,
        item.column_ids,
        item.interval_indices,
        hard_first_thickness=item.hard_first_thickness,
        axial_refinement=item.axial_refinement,
        allow_schedule_change=item.allow_schedule_change,
    )
    if columns.columns_id != item.columns_id:
        raise ValueError("Stored mixed layer columns identity changed.")
    return columns


def _reject_periodic_refinement_edge_lock(
    _item: Any, _restore: RestoreContext, /
) -> NoReturn:
    raise ValueError("A periodic edge lock requires its source mesh owner.")


def _restore_periodic_quotient_history(item: Any, _restore: RestoreContext, /) -> Any:
    from .._periodic import PeriodicQuotientHistory

    history = PeriodicQuotientHistory(
        item.identification_id,
        item.source_mesh_id,
        item.entity_keys_by_degree,
        item.allocator_next_ids,
        item.occurrences_by_degree,
        item.vertex_actions_by_id,
    )
    if (
        history.history_id != item.history_id
        or history.entity_keys_by_degree != item.entity_keys_by_degree
        or history.occurrences_by_degree != item.occurrences_by_degree
        or history.vertex_actions_by_id != item.vertex_actions_by_id
    ):
        raise ValueError("Stored periodic quotient history changed.")
    return history


def _reject_hp_adaptation_evidence(_item: Any, _restore: RestoreContext, /) -> NoReturn:
    raise ValueError("HP adaptation evidence requires its result endpoints.")


def _restore_mixed_adaptation_hierarchy(item: Any, restore: RestoreContext, /) -> Any:
    from .._mixed_adaptation import MixedAdaptationHierarchy

    hierarchy = MixedAdaptationHierarchy(
        item.siblings,
        item.active_cells,
        item.forest_roots,
        item.vertex_points,
        item.retired_entities,
        item.layer_policy,
        item.next_cell_id,
        item.next_vertex_id,
        restore(item.periodic_quotient_history),
        item.active_lifted_topology_id,
    )
    if hierarchy.hierarchy_id != item.hierarchy_id or not _same_model_content(
        hierarchy, item
    ):
        raise ValueError("Stored mixed adaptation hierarchy identity changed.")
    return hierarchy


def _restore_marked_mesh_adaptation(item: Any, restore: RestoreContext, /) -> Any:
    from .._adaptation import MarkedMeshAdaptation
    from .._mixed_adaptation import MixedAdaptationHierarchy

    if item.periodic_edge_lock is not None:
        raise ValueError("Periodic edge locks require their own archive owner.")
    if item.hierarchy is not None and type(item.hierarchy) not in (
        MixedAdaptationHierarchy,
        FiniteElementHPEpochArchiveRecipe,
    ):
        raise ValueError("Stored marked request has an unsupported hierarchy.")
    request = MarkedMeshAdaptation(
        item.refine_cell_ids,
        item.coarsen_cell_ids,
        hierarchy=restore(item.hierarchy),
        layer_columns=restore(item.layer_columns),
        inherited_cell_markers=item.inherited_cell_markers,
    )
    if request.request_id != item.request_id:
        raise ValueError("Stored marked adaptation request changed.")
    return request


def register_archive_types() -> None:
    """Register adaptation, lineage, metric, periodic, and topology-edit types."""
    from .._adaptation import (
        HPAdaptationEvidence,
        MarkedMeshAdaptation,
        MeshAdaptationResult,
        MeshAdaptationRoute,
        MeshAdaptationStatus,
    )
    from .._bisection import BisectionEvidence, BisectionHierarchy
    from .._device_adaptation import (
        OwnerLocalPeriodicAdaptiveResult,
        OwnerLocalPeriodicCellMetadata,
        OwnerLocalPeriodicSizeEvidence,
        OwnerLocalPeriodicSizeStatistic,
    )
    from .._device_metric import DeviceMetricEvidence
    from .._distribution import MeshDistributionTransition
    from .._lineage import (
        CellMeshTransition,
        EntityLineage,
        EntityLineageKind,
        MeshLineage,
        MeshTransitionKind,
        VertexInterpolationStencil,
    )
    from .._local_metric import LocalMetricEvidence
    from .._mixed_adaptation import (
        _RetainedCoordinateBank,
        MixedActiveCell,
        MixedAdaptationEvidence,
        MixedAdaptationHierarchy,
        MixedCellContentTransfer,
        MixedForestRoot,
        MixedLayerColumns,
        MixedSibling,
    )
    from .._periodic import (
        PeriodicPointOrbits,
        PeriodicQuotientHistory,
        PeriodicRefinementEdgeLock,
    )
    from .._polyhedral_adaptation import (
        _PolyhedralExactCoordinateSource,
        PolyhedralAdaptationEvidence,
        PolyhedralAdaptationHierarchy,
        PolyhedralAdaptationOperation,
    )
    from .._surface_metric import (
        SurfaceMetricGeometryRelation,
        SurfaceMetricGeometryWitness,
        SurfaceMetricOutcome,
        SurfaceMetricStatus,
    )
    from .._tetra_metric import (
        TetraMetricEvidence,
        TetraMetricStatus,
        TetraMetricUnmetEdge,
        TetraMetricUnmetKind,
    )
    from .._topology_edit import (
        CellTopologyEdit,
        EntityRelations,
        PeriodicTopologyEditWitness,
        PolyhedralTopologyEditBlock,
        PrescribedEntityIds,
        SharedFaceWitnesses,
        TopologyEditBlock,
    )
    from ..providers._mmg import (
        MmgAdaptationResult,
        MmgFieldTransfer,
        MmgReference,
        MmgReferenceRetention,
        MmgSessionEvidence,
    )
    from ..providers._omega_h import (
        OmegaHAdaptationEvidence,
        OmegaHAdaptationResult,
        OmegaHClassification,
        OmegaHFieldEvidence,
        OmegaHFieldTransfer,
        OmegaHOptions,
        OmegaHPartition,
        OmegaHTransferredField,
    )

    _register_artifact_types(
        (
            ("phydrax.model.archive", MixedAdaptationPolicyArchiveRecipe),
            ("phydrax.meshing", PeriodicPointOrbits),
            ("phydrax.meshing", PeriodicQuotientHistory),
            ("phydrax.meshing", PeriodicRefinementEdgeLock),
            ("phydrax.meshing", CellMeshTransition),
            ("phydrax.meshing", EntityLineage),
            ("phydrax.meshing", EntityLineageKind),
            ("phydrax.meshing", MeshLineage),
            ("phydrax.meshing", MeshTransitionKind),
            ("phydrax.meshing", VertexInterpolationStencil),
            ("phydrax.meshing.internal", _RetainedCoordinateBank),
            ("phydrax.meshing", MixedActiveCell),
            ("phydrax.meshing", MixedAdaptationHierarchy),
            ("phydrax.meshing", MixedLayerColumns),
            ("phydrax.meshing", MixedAdaptationEvidence),
            ("phydrax.meshing", MixedCellContentTransfer),
            ("phydrax.meshing", MeshAdaptationResult),
            ("phydrax.meshing", HPAdaptationEvidence),
            ("phydrax.meshing", MeshAdaptationRoute),
            ("phydrax.meshing", MixedForestRoot),
            ("phydrax.meshing", MixedSibling),
            ("phydrax.meshing", MarkedMeshAdaptation),
            ("phydrax.meshing", MeshAdaptationStatus),
            ("phydrax.meshing", BisectionEvidence),
            ("phydrax.meshing", BisectionHierarchy),
            ("phydrax.meshing", LocalMetricEvidence),
            ("phydrax.meshing", DeviceMetricEvidence),
            ("phydrax.meshing", TetraMetricEvidence),
            ("phydrax.meshing", TetraMetricStatus),
            ("phydrax.meshing", TetraMetricUnmetEdge),
            ("phydrax.meshing", TetraMetricUnmetKind),
            ("phydrax.meshing", MeshDistributionTransition),
            ("phydrax.meshing", MmgAdaptationResult),
            ("phydrax.meshing", MmgFieldTransfer),
            ("phydrax.meshing", MmgReference),
            ("phydrax.meshing", MmgReferenceRetention),
            ("phydrax.meshing", MmgSessionEvidence),
            ("phydrax.meshing", OmegaHAdaptationResult),
            ("phydrax.meshing", OmegaHAdaptationEvidence),
            ("phydrax.meshing", OmegaHOptions),
            ("phydrax.meshing", OmegaHFieldEvidence),
            ("phydrax.meshing", OmegaHFieldTransfer),
            ("phydrax.meshing", OmegaHClassification),
            ("phydrax.meshing", OmegaHPartition),
            ("phydrax.meshing", OmegaHTransferredField),
            ("phydrax.meshing", SurfaceMetricOutcome),
            ("phydrax.meshing", SurfaceMetricGeometryWitness),
            ("phydrax.meshing", SurfaceMetricStatus),
            ("phydrax.meshing", SurfaceMetricGeometryRelation),
            ("phydrax.meshing", CellTopologyEdit),
            ("phydrax.meshing", TopologyEditBlock),
            ("phydrax.meshing", PolyhedralTopologyEditBlock),
            ("phydrax.meshing", EntityRelations),
            ("phydrax.meshing", PrescribedEntityIds),
            ("phydrax.meshing", SharedFaceWitnesses),
            ("phydrax.meshing", PeriodicTopologyEditWitness),
            ("phydrax.meshing", PolyhedralAdaptationEvidence),
            ("phydrax.meshing", PolyhedralAdaptationHierarchy),
            ("phydrax.meshing", PolyhedralAdaptationOperation),
            ("phydrax.meshing.internal", _PolyhedralExactCoordinateSource),
            ("phydrax.meshing.internal", OwnerLocalPeriodicAdaptiveResult),
            ("phydrax.meshing.internal", OwnerLocalPeriodicCellMetadata),
            ("phydrax.meshing.internal", OwnerLocalPeriodicSizeEvidence),
            ("phydrax.meshing.internal", OwnerLocalPeriodicSizeStatistic),
        )
    )


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register adaptation, mixed-hierarchy, and periodic-quotient handlers."""
    from .._adaptation import (
        HPAdaptationEvidence,
        MarkedMeshAdaptation,
        MeshAdaptationResult,
    )
    from .._mixed_adaptation import MixedAdaptationHierarchy, MixedLayerColumns
    from .._periodic import PeriodicQuotientHistory, PeriodicRefinementEdgeLock

    register(MeshAdaptationResult, _restore_mesh_adaptation_result)
    register(MixedLayerColumns, _restore_mixed_layer_columns)
    register(PeriodicRefinementEdgeLock, _reject_periodic_refinement_edge_lock)
    register(PeriodicQuotientHistory, _restore_periodic_quotient_history)
    register(HPAdaptationEvidence, _reject_hp_adaptation_evidence)
    register(MixedAdaptationHierarchy, _restore_mixed_adaptation_hierarchy)
    register(MarkedMeshAdaptation, _restore_marked_mesh_adaptation)
