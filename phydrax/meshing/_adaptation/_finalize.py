#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Organization/material inheritance, native target finalization, and compliance."""

from __future__ import annotations

import time
from fractions import Fraction
from functools import partial
from typing import (
    Any,
    assert_never,
    TYPE_CHECKING,
)

import numpy as np
from numpy.typing import ArrayLike

from ...discretization import (
    CellGeometrySpec,
    CellMesh,
)
from ...discretization._cell_geometry import ScalarCoordinateElement
from ...discretization._cell_geometry_transition_types import CellGeometryTransition
from ...discretization._cell_geometry_validity import (
    cell_geometry_id,
    ValidatedCellValidityParent,
)
from ...discretization._nested_reference import (
    coarsen_reference_cell_maps,
    compose_reference_cell_maps,
    nested_cell_reference_maps,
)
from ...discretization._nested_reference_types import (
    exact_reference_cell_vertices,
    freeze_reference_chart_arguments,
    NestedReferenceWitnesses,
    ReferenceCellMapWitnesses,
)
from ...discretization._surface_chart_records import SurfaceChartWitness
from ...discretization.fem import FiniteElementTopologyTransfer
from ...geometry._nested_restriction_embedding import NestedRestrictionPremise
from ...geometry._source_boundary_records import (
    SourceBoundaryChartWitness,
    SourceBoundaryFaceImageWitness,
)
from ...geometry._volume_material_deformation import (
    MaterialReferenceDeclaration,
    VolumeMaterialDeformation,
)
from ...geometry._volume_material_map import (
    VolumeMaterialChain,
    VolumeMaterialMap,
)
from ...geometry.implicit._chart_restriction import (
    ImplicitChartPremise,
    ValidatedImplicitChartParent,
)
from ...linalg import (
    determinant_small_linear,
    SmallLinearSolvePlan,
)
from .._assembly import MeshPart
from .._association import BRepAssociationTransfer
from .._association_transfer import propagate_material_association_rows
from .._bisection import BisectionHierarchy
from .._canonical import certify_cell_mesh
from .._distribution import prepare_distribution_transition
from .._implicit_association_transfer import ImplicitAssociationTransfer
from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
from .._layer_core_root_geometry import ComputedLayerCoreRoot
from .._lineage import (
    CellMeshTransition,
    EntityLineage,
    EntityLineageKind,
    MeshLineage,
    MeshTransitionKind,
    VertexInterpolationStencil,
)
from .._marker_transfer import transfer_cell_markers
from .._mixed_adaptation import MixedAdaptationOutcome
from .._organization import (
    MeshLabel,
    MeshPatch,
    MeshZone,
    RegionBoundaryEvidence,
)
from .._periodic import (
    periodic_topology_after_edit,
    PeriodicRefinementEdgeLock,
    require_periodic_geometry_face_maps,
    stage_periodic_refinement_candidate,
    stage_periodic_topology_edit,
)
from .._plc_association_transfer import PlcAssociationTransfer
from .._polyhedral_adaptation import (
    PolyhedralAdaptationOutcome,
    PolyhedralCoverageRenewal,
)
from .._result import (
    CellMeshingResult,
    MeshingComplianceReport,
)
from .._scope import (
    MeshingEntityKind,
    MeshingScope,
)
from .._surface_association_transfer import SurfaceAssociationTransfer
from .._surface_metric import (
    SurfaceMetricGeometryRelation,
    SurfaceMetricOutcome,
    target_surface_source,
)
from .._topology_edit import (
    assemble_topology_edit,
    bind_periodic_topology_edit,
    CellTopologyEdit,
)
from ._contracts import (
    _cell_ids,
    _INHERITING_KINDS,
    _layer_core_transfer_owner,
    _NativeTarget,
    _RouteOutcome,
    _StoredAdaptationBinding,
    MarkedMeshAdaptation,
    MeshAdaptationResult,
    MeshAdaptationRoute,
    PreparedMeshAdaptation,
)
from ._prepare import (
    _acceptance_audit_policy,
    _has_retained_source_claims,
    _material_layer_chart_parent,
)
from ._retarget import (
    _bisection_coarsening_witness,
    _fidelity_premise,
    _quotient_chart_bank,
    _rebind_surface_metric_witness,
    _reference_map_rows,
    _renew_transition_certification_inputs,
    _restricted_target_geometry,
    _retarget_source_boundary_chart_witness,
    _transition_geometry_record,
    _vertex_source_target_geometry,
)


if TYPE_CHECKING:
    from ...geometry._domain_certification import DomainCoverageCertificate
    from ...geometry._source_fidelity import ValidatedSourceFidelityWitness
    from ...geometry._surface_source_support import SurfaceSourceCharts
    from ...geometry.surface import SurfaceModel
    from .._association import GeometryAssociation
    from .._association_transfer import MaterialAssociationRows
    from .._certification_inputs import MeshCertificationInputs
    from .._layer_core_subdivision import RefinedColumnCertification
    from .._layer_curving_records import LayerCurvingSourceEvidence


def _p1_vertex_measures(mesh: CellMesh, /) -> np.ndarray:
    """Integral of every P1 hat function: each simplex measure over its vertices."""

    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    measures = np.zeros((coordinates.shape[0],), dtype=np.float64)
    dimension = mesh.topological_dimension
    plan = SmallLinearSolvePlan(dimension)
    factorial = float(np.prod(np.arange(1, dimension + 1)))
    for block in mesh.blocks:
        cells = np.asarray(block.vertices, dtype=np.int64)
        edges = coordinates[cells[:, 1:]] - coordinates[cells[:, :1]]
        gram = edges @ np.swapaxes(edges, 1, 2)
        volume = (
            np.sqrt(np.maximum(np.asarray(determinant_small_linear(plan, gram)), 0.0))
            / factorial
        )
        np.add.at(
            measures,
            cells.reshape((-1,)),
            np.repeat(volume / cells.shape[1], cells.shape[1]),
        )
    return measures


def _inherited_ids(scope: MeshingScope, record: EntityLineage, /) -> np.ndarray:
    """Target IDs inheriting one organization scope through one lineage record.

    COLLAPSED_INTO sources are non-dominant: a target with any other inheriting
    relation takes its membership from those; otherwise the collapsed sources
    decide. Mixed membership among deciding sources is a route error.
    """

    kinds = np.asarray(record.relation_kinds, dtype=np.int32)
    inheriting = np.isin(kinds, _INHERITING_KINDS)
    targets = np.asarray(record.target_global_ids, dtype=np.int64)[inheriting]
    members = np.isin(
        np.asarray(record.source_global_ids, dtype=np.int64)[inheriting],
        np.asarray(scope.entity_ids, dtype=np.int64),
    )
    collapsed = kinds[inheriting] == EntityLineageKind.COLLAPSED_INTO
    unique, inverse = np.unique(targets, return_inverse=True)
    dominant = np.bincount(inverse, weights=~collapsed, minlength=unique.size) > 0
    deciding = ~collapsed | ~dominant[inverse]
    total = np.bincount(inverse, weights=deciding, minlength=unique.size)
    member = np.bincount(inverse, weights=deciding & members, minlength=unique.size)
    if np.any((member > 0) & (member < total)):
        raise ValueError(
            "Adaptation merged entities of different organization membership."
        )
    return unique[(member > 0) & (member == total)]


def _inherited_scope(
    scope: MeshingScope, lineage: MeshLineage, target: CellMesh, name: str, /
) -> MeshingScope:
    dimension = scope.entity_dimension
    identifiers = _inherited_ids(scope, lineage.entity_lineage(dimension))
    if identifiers.size == 0:
        raise ValueError(f"Adaptation removed every entity of organization {name!r}.")
    return MeshingScope(
        target.mesh_id,
        target.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        target.entity_set(dimension).entity_set_id,
        identifiers,
    )


def _inherited_organization(
    source: CellMeshingResult, target: CellMesh, lineage: MeshLineage, /
) -> tuple[
    tuple[MeshPatch, ...],
    tuple[MeshZone, ...],
    tuple[MeshLabel, ...],
    tuple[RegionBoundaryEvidence, ...],
]:
    zone_ids = {}
    zones = []
    for zone in source.zones:
        inherited = MeshZone(
            zone.name,
            zone.role,
            _inherited_scope(zone.scope, lineage, target, zone.name),
            material_id=zone.material_id,
            region_role=zone.region_role,
        )
        zone_ids[zone.zone_id] = inherited.zone_id
        zones.append(inherited)
    patches = tuple(
        MeshPatch(
            patch.name,
            _inherited_scope(patch.scope, lineage, target, patch.name),
            connected=patch.connected,
            adjacent_zone_ids=tuple(zone_ids[value] for value in patch.adjacent_zone_ids),
            source_adjacent_region_ids=patch.source_adjacent_region_ids,
            source_adjacent_region_occurrence_paths=(
                patch.source_adjacent_region_occurrence_paths
            ),
        )
        for patch in source.patches
    )
    labels = tuple(
        MeshLabel(label.name, _inherited_scope(label.scope, lineage, target, label.name))
        for label in source.labels
    )
    patch_ids = {
        original.patch_id: inherited.patch_id
        for original, inherited in zip(source.patches, patches, strict=True)
    }
    label_by_source = {
        original.label_id: inherited
        for original, inherited in zip(source.labels, labels, strict=True)
    }
    boundaries = tuple(
        RegionBoundaryEvidence(
            target,
            evidence.source_scope,
            evidence.source_region_id,
            evidence.control_id,
            evidence.material_id,
            evidence.role,
            label_by_source[evidence.boundary_label.label_id],
            tuple(
                (patch_ids[identifier], side) for identifier, side in evidence.patch_sides
            ),
            source_occurrence_path=evidence.source_occurrence_path,
        )
        for evidence in source.region_boundary_evidence
    )
    return patches, tuple(zones), labels, boundaries


def _identity_lineage(source: CellMesh, target: CellMesh, /) -> MeshLineage:
    """Bind unchanged entity IDs across one coordinate-only mesh epoch."""
    if source.topology_id != target.topology_id:
        raise ValueError("Identity lineage requires unchanged mesh topology.")
    records = []
    for dimension in range(source.topological_dimension + 1):
        source_set, target_set = (
            source.entity_set(dimension),
            target.entity_set(dimension),
        )
        source_ids = np.asarray(source_set.entity_ids, dtype=np.int64)
        target_ids = np.asarray(target_set.entity_ids, dtype=np.int64)
        if not np.array_equal(source_ids, target_ids):
            raise ValueError("Coordinate-only transitions must preserve every entity ID.")
        records.append(
            EntityLineage(
                dimension,
                source_set.entity_set_id,
                target_set.entity_set_id,
                source_ids,
                target_ids,
                np.full(
                    source_ids.shape, int(EntityLineageKind.PRESERVED), dtype=np.int32
                ),
            )
        )
    return MeshLineage(source.topology_id, target.topology_id, tuple(records))


def _compose_material_reference_maps(
    source: CellMeshingResult,
    target: CellMeshingResult,
    source_reference_maps: dict[str, ReferenceCellMapWitnesses],
    target_to_source_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    coarsening: NestedReferenceWitnesses | None = None,
) -> dict[str, ReferenceCellMapWitnesses]:
    source_blocks = {block.name: block for block in source.mesh.blocks}
    if set(source_reference_maps) != set(source_blocks):
        raise ValueError(
            "Material reference charts do not cover every current source block."
        )
    source_cell_ids: list[int] = []
    reference_cell_ids: list[int] = []
    reference_corners: list[tuple[tuple[Fraction, ...], ...]] = []
    reference_chart_rows: list[tuple[Any, ...]] = []
    source_kind: str | None = None
    reference_kind: str | None = None
    for block in source.mesh.blocks:
        witness = source_reference_maps[block.name]
        if witness.target_cell_kind != block.cell_kind or not np.array_equal(
            np.asarray(witness.target_cell_ids, dtype=np.int64),
            np.arange(block.cell_count),
        ):
            raise ValueError(
                "Material reference charts must use block-local current-source rows."
            )
        if source_kind is None:
            source_kind = witness.target_cell_kind
            reference_kind = witness.source_cell_kind
        if (source_kind, reference_kind) != (
            witness.target_cell_kind,
            witness.source_cell_kind,
        ):
            raise ValueError(
                "Material reference continuation requires one tetrahedral cell family."
            )
        source_cell_ids.extend(
            int(value) for value in np.asarray(block.global_ids, dtype=np.int64)
        )
        reference_cell_ids.extend(
            int(value) for value in np.asarray(witness.source_cell_ids, dtype=np.int64)
        )
        for mapping in nested_cell_reference_maps(witness):
            if mapping.arguments is None:
                raise ValueError(
                    "Material source reference maps lack exact chart expressions."
                )
            reference_chart_rows.append(mapping.arguments)
        reference_corners.extend(exact_reference_cell_vertices(witness))
    if source_kind is None or reference_kind is None:
        raise ValueError("A material transition requires nonempty volume cell endpoints.")
    current_to_reference = ReferenceCellMapWitnesses(
        np.arange(len(source_cell_ids), dtype=np.int64),
        np.asarray(reference_cell_ids, dtype=np.int64),
        source_kind,
        reference_kind,
        np.asarray(
            [
                [[float(value) for value in point] for point in cell]
                for cell in reference_corners
            ],
            dtype=np.float64,
        ),
        tuple(reference_corners),
        freeze_reference_chart_arguments(tuple(reference_chart_rows)),
    )
    target_blocks_by_name = {block.name: block for block in target.mesh.blocks}
    target_cell_rows = {
        int(identifier): (block.name, row)
        for block in target.mesh.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    rows_by_block: dict[
        str,
        dict[
            int,
            tuple[
                int,
                tuple[tuple[Fraction, ...], ...],
                tuple[Any, ...],
            ],
        ],
    ] = {block.name: {} for block in target.mesh.blocks}
    for target_to_source in target_to_source_maps:
        composed = compose_reference_cell_maps(
            target_to_source,
            current_to_reference,
            intermediate_cell_global_ids=source_cell_ids,
        )
        exact = exact_reference_cell_vertices(composed)
        arguments = composed.source_reference_chart_arguments
        if arguments is None:
            raise ValueError(
                "Composed material charts lost their exact chart expressions."
            )
        reference_ids = np.asarray(composed.source_cell_ids, dtype=np.int64)
        for row, target_id in enumerate(
            np.asarray(composed.target_cell_ids, dtype=np.int64)
        ):
            location = target_cell_rows.get(int(target_id))
            if location is None:
                raise ValueError("Material reference chart names an absent target cell.")
            block_name, block_row = location
            if composed.target_cell_kind != target_blocks_by_name[block_name].cell_kind:
                raise ValueError(
                    "Material reference chart names a different target cell family."
                )
            value = (int(reference_ids[row]), exact[row], arguments[row])
            previous = rows_by_block[block_name].get(block_row)
            if previous is not None and previous != value:
                raise ValueError("Target cell has conflicting material-reference charts.")
            rows_by_block[block_name][block_row] = value
    if coarsening is not None:
        # Restored parents have no chart into one source cell; their exact
        # reference chart is rebuilt from the charts of all their children.
        for block_name, witness in coarsen_reference_cell_maps(
            coarsening, source_reference_maps, source.mesh, target.mesh
        ).items():
            arguments = witness.source_reference_chart_arguments
            if arguments is None:
                raise ValueError(
                    "Coarsened material charts lost their exact chart expressions."
                )
            exact = exact_reference_cell_vertices(witness)
            reference_ids = np.asarray(witness.source_cell_ids, dtype=np.int64)
            for row, block_row in enumerate(
                np.asarray(witness.target_cell_ids, dtype=np.int64).tolist()
            ):
                value = (int(reference_ids[row]), exact[row], arguments[row])
                previous = rows_by_block[block_name].get(int(block_row))
                if previous is not None and previous != value:
                    raise ValueError(
                        "Target cell has conflicting material-reference charts."
                    )
                rows_by_block[block_name][int(block_row)] = value
    result: dict[str, ReferenceCellMapWitnesses] = {}
    for block in target.mesh.blocks:
        rows = rows_by_block[block.name]
        if set(rows) != set(range(block.cell_count)):
            raise ValueError(
                "Exact material-reference charts do not cover every target cell."
            )
        exact = tuple(rows[row][1] for row in range(block.cell_count))
        chart_arguments = freeze_reference_chart_arguments(
            tuple(rows[row][2] for row in range(block.cell_count))
        )
        result[block.name] = ReferenceCellMapWitnesses(
            np.arange(block.cell_count, dtype=np.int64),
            np.asarray([rows[row][0] for row in range(block.cell_count)], dtype=np.int64),
            block.cell_kind,
            reference_kind,
            np.asarray(
                [[[float(value) for value in point] for point in cell] for cell in exact],
                dtype=np.float64,
            ),
            exact,
            chart_arguments,
        )
    return result


def _retarget_material_identity_rows(
    source: CellMeshingResult,
    target: CellMeshingResult,
    lineage: MeshLineage,
    reference: MaterialReferenceDeclaration,
    /,
    *,
    source_entities: tuple[str, ...],
    source_regions: tuple[str, ...],
    source_occurrences: tuple[tuple[str, ...], ...],
) -> tuple[MaterialAssociationRows, DomainCoverageCertificate, DomainCoverageCertificate]:
    """Check accepted endpoint assignments before transferring exact material rows."""
    if (
        source.certification is None
        or target.certification is None
        or source.certification.coverage is None
        or target.certification.coverage is None
    ):
        raise ValueError(
            "Material-reference renewal requires certified source and target coverage."
        )
    source.certification.require_passed()
    target.certification.require_passed()
    source_coverage = source.certification.coverage
    target_coverage = target.certification.coverage
    source_inputs = source.certification.inputs
    if (
        reference.source_map.source_id,
        reference.source_map.source_revision,
    ) != (source_inputs.source_id, source_inputs.source_revision):
        raise ValueError(
            "Material reference source revision disagrees with source certification."
        )
    source_cell_ids = np.asarray(source_inputs.cell_global_ids, dtype=np.int64)
    mesh_source_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in source.mesh.blocks
        )
    )
    if not np.array_equal(source_cell_ids, mesh_source_ids):
        raise ValueError("Source material rows do not match canonical source cell order.")
    if not (
        len(source_entities) == source_cell_ids.size
        and len(source_regions) == source_cell_ids.size
        and len(source_occurrences) == source_cell_ids.size
    ):
        raise ValueError(
            "Material-reference identity rows do not cover the source endpoint."
        )
    if tuple(
        source_coverage.region_ids[int(value)]
        for value in np.asarray(source_coverage.cell_regions, dtype=np.int64)
    ) != tuple(source_regions):
        raise ValueError(
            "Material-reference regions differ from certified source assignments."
        )
    target_region_ids = tuple(
        target_coverage.region_ids[int(value)]
        for value in np.asarray(target_coverage.cell_regions, dtype=np.int64)
    )
    if target_region_ids != tuple(
        target_coverage.region_ids[int(value)]
        for value in np.asarray(target.certification.inputs.cell_regions, dtype=np.int64)
    ):
        raise ValueError(
            "Target material regions disagree with certified target assignments."
        )
    material_rows = propagate_material_association_rows(
        source.mesh,
        target.mesh,
        lineage,
        source_entities,
        source_regions,
        source_occurrences,
        target_region_ids,
    )
    target_cell_ids = np.concatenate(
        tuple(
            np.asarray(block.global_ids, dtype=np.int64) for block in target.mesh.blocks
        )
    )
    if material_rows.target_cell_global_ids != tuple(target_cell_ids.tolist()):
        raise ValueError("Target material rows differ from canonical target cell order.")
    return material_rows, source_coverage, target_coverage


def _extend_prior_volume_material_chain(
    prior_transition: CellMeshTransition | None,
    source: CellMeshingResult,
    target: CellMeshingResult,
    lineage: MeshLineage,
    /,
    *,
    material_reference: MaterialReferenceDeclaration | None = None,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    coarsening: NestedReferenceWitnesses | None = None,
    coordinate_transition: CellGeometryTransition | None = None,
) -> VolumeMaterialChain | None:
    if prior_transition is None and material_reference is None:
        return None
    chain = None if prior_transition is None else prior_transition.volume_material_chain
    prior_reference = (
        None if prior_transition is None else prior_transition.material_reference
    )
    if (
        material_reference is not None
        and prior_transition is not None
        and (chain is not None or prior_reference is not None)
    ):
        raise ValueError(
            "An explicit material reference seed is mutually exclusive with a prior material chain."
        )
    reference = material_reference if material_reference is not None else prior_reference
    if chain is None and reference is None:
        return None
    if source.certification is None or source.certification.coverage is None:
        raise ValueError("Material-reference renewal requires certified source coverage.")
    if prior_transition is not None and (
        prior_transition.target.result_id != source.result_id
        or prior_transition.target.mesh.mesh_id != source.mesh.mesh_id
        or cell_geometry_id(prior_transition.target.geometry)
        != cell_geometry_id(source.geometry)
    ):
        raise ValueError(
            "Prior material transition does not bind the current source result."
        )
    if chain is not None:
        if (
            reference is None
            or reference.declaration_id != chain.reference.declaration_id
        ):
            raise ValueError(
                "Prior material chain lacks its explicit material reference declaration."
            )
        previous = chain.maps[-1]
        if (
            previous.target_mesh.mesh_id != source.mesh.mesh_id
            or cell_geometry_id(previous.target_geometry)
            != cell_geometry_id(source.geometry)
            or chain.target_mesh_id != source.mesh.mesh_id
            or chain.target_geometry_id != cell_geometry_id(source.geometry)
        ):
            raise ValueError(
                "Retained material chain does not bind the current source geometry."
            )
        source_reference_maps = dict(previous.deformation.target_reference_maps)
        source_entities = previous.target_cell_entity_ids
        source_regions = previous.target_region_ids
        source_occurrences = previous.target_occurrence_paths
        map_policy = previous.policy
        integration_policy = previous.integration_policy
        if (
            previous.target_coverage.certificate_id
            != source.certification.coverage.certificate_id
        ):
            raise ValueError(
                "Retained material coverage is stale for the current source."
            )
    else:
        if reference is None:
            raise ValueError("Material reference declaration is absent.")
        if reference.root_mesh.mesh_id != source.mesh.mesh_id or cell_geometry_id(
            reference.root_geometry
        ) != cell_geometry_id(source.geometry):
            raise ValueError(
                "A seed material reference must be the exact accepted current source configuration."
            )
        source_reference_maps = dict(reference.identity_reference_maps)
        source_entities = reference.cell_entity_ids
        source_regions = reference.region_ids
        source_occurrences = reference.occurrence_paths
        map_policy = None
        integration_policy = None
        if (
            reference.root_coverage.certificate_id
            != source.certification.coverage.certificate_id
        ):
            raise ValueError(
                "Material reference coverage is stale for the current source."
            )
    reference = MaterialReferenceDeclaration.revalidate(
        reference,
        reference.root_mesh,
        reference.root_geometry,
        reference.source_map,
        reference.root_coverage,
        chart_parent=_material_layer_chart_parent(source, reference.root_geometry),
    )
    material_rows, source_coverage, target_coverage = _retarget_material_identity_rows(
        source,
        target,
        lineage,
        reference,
        source_entities=source_entities,
        source_regions=source_regions,
        source_occurrences=source_occurrences,
    )
    target_reference_maps = _compose_material_reference_maps(
        source, target, source_reference_maps, reference_maps, coarsening=coarsening
    )
    deformation = VolumeMaterialDeformation(
        reference,
        source.mesh,
        source.geometry,
        target.mesh,
        target.geometry,
        source_reference_maps=source_reference_maps,
        target_reference_maps=target_reference_maps,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        source_frame_id=source.coordinate_contract.spatial_id,
        target_frame_id=target.coordinate_contract.spatial_id,
        coordinate_transition=coordinate_transition,
        source_chart_parent=_material_layer_chart_parent(source, source.geometry),
        target_chart_parent=_material_layer_chart_parent(target, target.geometry),
    )
    material_map = VolumeMaterialMap(
        source.mesh,
        source.geometry,
        target.mesh,
        target.geometry,
        deformation,
        source_entities,
        material_rows.cell_entity_ids,
        source_regions,
        material_rows.region_ids,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        policy=map_policy,
        integration_policy=integration_policy,
        source_occurrence_paths=source_occurrences,
        target_occurrence_paths=material_rows.occurrence_paths,
        source_chart_parent=_material_layer_chart_parent(source, source.geometry),
        target_chart_parent=_material_layer_chart_parent(target, target.geometry),
    )
    return VolumeMaterialChain(
        (material_map,) if chain is None else (*chain.maps, material_map)
    )


def _mixed_geometry_for_target(
    source: CellMeshingResult,
    target: CellMesh,
    lineage: MeshLineage,
    outcome: MixedAdaptationOutcome,
    /,
) -> tuple[CellGeometrySpec, tuple[ReferenceCellMapWitnesses, ...]]:
    geometry = outcome.target_geometry
    if geometry is None:
        raise ValueError("Mixed adaptation did not retain target coordinate geometry.")
    direct_maps = _reference_map_rows(outcome.reference_maps)
    source_ids = set(int(value) for value in _cell_ids(source.mesh))
    target_ids = set(int(value) for value in _cell_ids(target))
    mapped_source_ids = {
        int(np.asarray(witness.source_cell_ids, dtype=np.int64)[row])
        for witness, row, _ in direct_maps.values()
    }
    if not mapped_source_ids <= source_ids:
        raise ValueError("Mixed reference maps name absent source cells.")
    coarsened_targets: set[int] = set()
    coarsening_pairs: set[tuple[int, int]] = set()
    for record in outcome.coarsening_maps:
        parent_id = record.parent_cell_id
        child_ids = np.asarray(record.child_cell_ids, dtype=np.int64)
        if (
            parent_id in coarsened_targets
            or parent_id not in target_ids
            or child_ids.size != len(record.child_reference_vertices)
            or not set(int(value) for value in child_ids) <= source_ids
        ):
            raise ValueError("Mixed coarsening maps do not bind source and target cells.")
        coarsened_targets.add(parent_id)
        coarsening_pairs.update((int(value), parent_id) for value in child_ids)
    if (
        direct_maps.keys() & coarsened_targets
        or (set(direct_maps) | coarsened_targets) != target_ids
    ):
        raise ValueError("Mixed reference and coarsening maps do not cover target cells.")
    cell_lineage = lineage.entity_lineage(target.topological_dimension)
    relation_sources = np.asarray(cell_lineage.source_global_ids, dtype=np.int64)
    relation_targets = np.asarray(cell_lineage.target_global_ids, dtype=np.int64)
    relation_kinds = np.asarray(cell_lineage.relation_kinds, dtype=np.int32)
    actual_coarsening_pairs = {
        (int(source_id), int(target_id))
        for source_id, target_id, relation_kind in zip(
            relation_sources, relation_targets, relation_kinds, strict=True
        )
        if int(relation_kind) == int(EntityLineageKind.COARSENED_INTO)
    }
    if actual_coarsening_pairs != coarsening_pairs:
        raise ValueError("Mixed coarsening maps disagree with finalized cell lineage.")
    elements = dict(zip(geometry.block_names, geometry.elements, strict=True))
    routes = dict(zip(geometry.block_names, geometry.geometry_dofs, strict=True))
    if geometry.source_map is None:
        rebound = CellGeometrySpec(
            elements,
            routes,
            geometry.coordinates,
            restriction_source=geometry.restriction_source,
        )
    else:
        rebound = CellGeometrySpec(
            elements,
            routes,
            geometry.coordinates,
            source_map=geometry.source_map,
            source_mesh=target,
            restriction_source=geometry.restriction_source,
        )
    rebound.resolve(target)
    return rebound, outcome.reference_maps


def _surface_metric_geometry_transition(
    source: CellMeshingResult,
    target: CellMesh,
    outcome: SurfaceMetricOutcome,
    /,
) -> CellGeometryTransition:
    reference_maps = outcome.geometry.reference_maps
    if not reference_maps:
        raise ValueError("Surface metric adaptation lacks exact source-reference maps.")
    fidelity_tolerance = (
        None
        if source.certification is None
        else source.certification.inputs.fidelity_tolerance
    )
    reconstruction_bound = 0.0 if fidelity_tolerance is None else fidelity_tolerance
    source_elements, _, _ = source.geometry.resolve(source.mesh)
    coordinate_degree = 1
    for element in source_elements:
        if not isinstance(element, ScalarCoordinateElement):
            raise ValueError("Surface reconstruction requires scalar H1 source maps.")
        coordinate_degree = max(coordinate_degree, element.degree)
    return CellGeometryTransition.reconstruct_surface(
        source.mesh,
        source.geometry,
        target,
        reference_map=reference_maps,
        maximum_displacement=reconstruction_bound,
        maximum_continuity_residual=reconstruction_bound,
        coordinate_degree=coordinate_degree,
    )


def _validated_source_chart_parent(
    source: CellMeshingResult, /
) -> ValidatedImplicitChartParent | None:
    certification = source.certification
    fidelity = None if certification is None else certification.fidelity
    if (
        fidelity is not None
        and isinstance(fidelity.witness, SourceBoundaryChartWitness)
        and (fidelity.chart_rows is not None or fidelity.status == "certified")
    ):
        return ValidatedImplicitChartParent(
            source.mesh, source.geometry, fidelity.source, fidelity
        )
    return None


def _coordinate_maps_for_adapted_route(
    source: CellMeshingResult,
    mesh: CellMesh,
    edit: CellTopologyEdit,
    lineage: MeshLineage,
    coarsening: NestedReferenceWitnesses | None,
    /,
    *,
    periodic_source: bool,
    mixed_outcome: MixedAdaptationOutcome | None,
    polyhedral_outcome: PolyhedralAdaptationOutcome | None,
    surface_metric_outcome: SurfaceMetricOutcome | None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[ReferenceCellMapWitnesses, ...],
    tuple[tuple[Any, ...], ...] | None,
]:
    """Select the route's target geometry, retaining exact periodic vertex rows."""
    quotient_rows = None
    if polyhedral_outcome is not None:
        geometry = polyhedral_outcome.target_geometry
        geometry.resolve(mesh)
        reference_maps = ()
    elif mixed_outcome is not None:
        geometry, reference_maps = _mixed_geometry_for_target(
            source, mesh, lineage, mixed_outcome
        )
        if periodic_source:
            if not np.array_equal(
                np.asarray(mesh.vertex_global_ids, dtype=np.int64),
                np.asarray(edit.vertex_global_ids, dtype=np.int64),
            ):
                raise ValueError("Mixed exact vertex rows do not follow the target mesh.")
            quotient_rows = mixed_outcome.exact_vertex_coordinates
            if quotient_rows is None:
                raise ValueError(
                    "Periodic mixed geometry requires exact target vertices."
                )
    elif surface_metric_outcome is not None:
        geometry = CellGeometrySpec.affine(mesh)
        reference_maps = surface_metric_outcome.geometry.reference_maps
    else:
        mesh, geometry, reference_maps, quotient_rows = _restricted_target_geometry(
            source,
            mesh,
            edit,
            coarsening=coarsening,
            exact_source_vertices=exact_source_vertices,
        )
    return mesh, geometry, reference_maps, quotient_rows


def _stage_adapted_topology_and_maps(
    prepared: PreparedMeshAdaptation,
    edit: CellTopologyEdit,
    /,
    *,
    periodic_edge_lock: PeriodicRefinementEdgeLock | None,
    refinement_parent_cell_ids: ArrayLike | None,
    refinement_source_edge_ids: ArrayLike | None,
    refinement_edge_vertex_ids: ArrayLike | None,
    mixed_outcome: MixedAdaptationOutcome | None,
    polyhedral_outcome: PolyhedralAdaptationOutcome | None,
    surface_metric_outcome: SurfaceMetricOutcome | None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    MeshLineage,
    VertexInterpolationStencil,
    CellTopologyEdit,
    tuple[ReferenceCellMapWitnesses, ...],
    NestedReferenceWitnesses | None,
    bool,
]:
    """Assemble the edit and bind exact maps and the periodic quotient before proof."""
    source = prepared.source
    periodic_source = source.mesh.periodic_topology is not None
    if polyhedral_outcome is None:
        mesh, lineage, stencil = assemble_topology_edit(
            source.mesh,
            edit,
            numeric_version=f"adaptation:{prepared.prepared_id}",
            bind_periodic=not periodic_source,
        )
    else:
        mesh = polyhedral_outcome.target_mesh
        lineage = polyhedral_outcome.lineage
        stencil = polyhedral_outcome.vertex_stencil
        if (
            lineage.source_topology_id != source.mesh.topology_id
            or lineage.target_topology_id != mesh.topology_id
            or stencil.source_entity_set_id != source.mesh.entity_set(0).entity_set_id
            or stencil.target_entity_set_id != mesh.entity_set(0).entity_set_id
        ):
            raise ValueError(
                "Polyhedral adaptation outcome endpoints do not match the source."
            )
    coarsening = edit.coarsening
    exact_bisection_route = prepared.policy.route in (
        MeshAdaptationRoute.NATIVE_BISECTION,
        MeshAdaptationRoute.DEVICE_BISECTION,
    )
    if (
        coarsening is None
        and exact_bisection_route
        and isinstance(prepared.request, MarkedMeshAdaptation)
    ):
        hierarchy = prepared.request.hierarchy
        if hierarchy is not None and not isinstance(hierarchy, BisectionHierarchy):
            raise TypeError(
                "Native bisection hierarchy must be BisectionHierarchy or None."
            )
        if hierarchy is not None:
            coarsening = _bisection_coarsening_witness(source.mesh, mesh, edit, hierarchy)
    mesh, geometry, reference_maps, quotient_rows = _coordinate_maps_for_adapted_route(
        source,
        mesh,
        edit,
        lineage,
        coarsening,
        periodic_source=periodic_source,
        mixed_outcome=mixed_outcome,
        polyhedral_outcome=polyhedral_outcome,
        surface_metric_outcome=surface_metric_outcome,
        exact_source_vertices=exact_source_vertices,
    )
    if periodic_source:
        edit = edit._replace(coordinates=np.asarray(mesh.coordinates, dtype=np.float64))
        quotient_bank = _quotient_chart_bank(source, mesh, quotient_rows)
        if periodic_edge_lock is not None:
            if (
                refinement_parent_cell_ids is None
                or refinement_source_edge_ids is None
                or refinement_edge_vertex_ids is None
            ):
                raise ValueError(
                    "Periodic edge-locked adaptation lacks exact split-operation evidence."
                )
            candidate = stage_periodic_refinement_candidate(
                source.mesh,
                mesh,
                stencil,
                periodic_edge_lock,
                np.asarray(refinement_parent_cell_ids, dtype=np.int64),
                np.asarray(refinement_source_edge_ids, dtype=np.int64),
                np.asarray(refinement_edge_vertex_ids, dtype=np.int64),
                exact_coordinate_source=quotient_bank,
            )
            mesh, lineage, stencil = bind_periodic_topology_edit(
                source.mesh,
                mesh,
                stencil,
                edit,
                candidate.target.periodic_topology,
                exact_coordinate_source=quotient_bank,
            )
            if mesh.mesh_id != candidate.target.mesh_id:
                raise ValueError(
                    "Periodic candidate rebinding changed exact target mesh content."
                )
        else:
            if source.mesh.topological_dimension == 2 and all(
                block.cell_kind == "triangle" for block in mesh.blocks
            ):
                periodic_candidate = stage_periodic_topology_edit(
                    source.mesh, edit, exact_coordinate_source=quotient_bank
                )
                periodic_topology = (
                    None
                    if periodic_candidate is None
                    else periodic_candidate.periodic_topology
                )
            else:
                periodic_topology = periodic_topology_after_edit(
                    source.mesh,
                    mesh,
                    stencil,
                    exact_coordinate_source=quotient_bank,
                    quotient_history=(
                        None
                        if mixed_outcome is None
                        else mixed_outcome.hierarchy.periodic_quotient_history
                    ),
                )
            if periodic_topology is None:
                raise ValueError(
                    "Periodic topology transition did not retain its quotient descriptor."
                )
            mesh, lineage, stencil = bind_periodic_topology_edit(
                source.mesh,
                mesh,
                stencil,
                edit,
                periodic_topology,
                exact_coordinate_source=quotient_bank,
            )
        if mixed_outcome is not None:
            geometry, reference_maps = _mixed_geometry_for_target(
                source, mesh, lineage, mixed_outcome
            )
            require_periodic_geometry_face_maps(mesh, geometry)
        if quotient_rows is not None and mixed_outcome is None:
            geometry = _vertex_source_target_geometry(mesh, quotient_bank)
    return (
        mesh,
        geometry,
        lineage,
        stencil,
        edit,
        reference_maps,
        coarsening,
        exact_bisection_route,
    )


def _bind_adapted_coordinate_transition(
    prepared: PreparedMeshAdaptation,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    edit: CellTopologyEdit,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    coarsening: NestedReferenceWitnesses | None,
    exact_bisection_route: bool,
    mixed_outcome: MixedAdaptationOutcome | None,
    surface_metric_outcome: SurfaceMetricOutcome | None,
    coverage_renewal: PolyhedralCoverageRenewal | None,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[ReferenceCellMapWitnesses, ...],
    CellGeometryTransition | None,
    SurfaceMetricOutcome | None,
    SurfaceChartWitness | SourceBoundaryChartWitness | None,
    bool,
]:
    """Prove the requested coordinate relation or preserve its explicit refusal."""
    source = prepared.source
    transition_geometry = None
    surface_chart_witness = None
    linear_transfer = True
    if surface_metric_outcome is not None:
        relation = surface_metric_outcome.geometry.relation
        match relation:
            case SurfaceMetricGeometryRelation.NESTED_REFERENCE:
                transition_geometry = _surface_metric_geometry_transition(
                    source, mesh, surface_metric_outcome
                )
                mesh = transition_geometry.target_mesh
                geometry = transition_geometry.target_geometry
            case SurfaceMetricGeometryRelation.EXACT_PROJECTION:
                # Target vertices are exact source projections and cells need not nest
                # in source cells: the record binds the changed coordinate map without
                # reference maps, the target chart witness certifies source fidelity,
                # and the vertex stencil transfer preserves constants but not ambient
                # linear functions of the moved vertices.
                transition_geometry = _transition_geometry_record(source, mesh, geometry)
                linear_transfer = False
            case _:
                assert_never(relation)
        reference_maps = surface_metric_outcome.geometry.reference_maps
        edit = edit._replace(coordinates=np.asarray(mesh.coordinates, dtype=np.float64))
        surface_chart_witness = _rebind_surface_metric_witness(
            surface_metric_outcome.geometry.target_chart_witness, mesh, geometry
        )
        surface_metric_outcome = surface_metric_outcome._replace(
            geometry=surface_metric_outcome.geometry._replace(
                target_chart_witness=surface_chart_witness
            )
        )
    retained_inputs = (
        None if source.certification is None else source.certification.inputs
    )
    requires_source_transition = (
        retained_inputs is not None
        and retained_inputs.source_coverage_witness is not None
        and coverage_renewal is None
    )
    has_exact_reference_maps = (
        bool(reference_maps)
        or edit.refinement is not None
        or coarsening is not None
        or (mixed_outcome is not None and mixed_outcome.coarsening_partition is not None)
    )
    preserves_topology = source.mesh.topology_id == mesh.topology_id

    if surface_metric_outcome is None and (
        exact_bisection_route
        or requires_source_transition
        or has_exact_reference_maps
        or preserves_topology
    ):
        try:
            transition_geometry = _transition_geometry_record(
                source,
                mesh,
                geometry,
                reference_maps=reference_maps,
                refinement=edit.refinement,
                coarsening=coarsening,
                coarsening_partition=(
                    None if mixed_outcome is None else mixed_outcome.coarsening_partition
                ),
            )
        except ValueError as error:
            material_state_retained = prepared.prior_transition is not None and (
                prepared.prior_transition.volume_material_chain is not None
                or prepared.prior_transition.material_reference is not None
            )
            if (
                str(error)
                == "Exact reference maps do not prove source/target coordinate-map equality."
                and not exact_bisection_route
                and mixed_outcome is None
                and not _has_retained_source_claims(source)
                and not material_state_retained
            ):
                transition_geometry = None
                reference_maps = ()
            else:
                raise
    return (
        mesh,
        geometry,
        reference_maps,
        transition_geometry,
        surface_metric_outcome,
        surface_chart_witness,
        linear_transfer,
    )


def _renew_adapted_source_claims(
    prepared: PreparedMeshAdaptation,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    transition_geometry: CellGeometryTransition | None,
    coarsening: NestedReferenceWitnesses | None,
    mixed_outcome: MixedAdaptationOutcome | None,
    surface_metric_outcome: SurfaceMetricOutcome | None,
    coverage_renewal: PolyhedralCoverageRenewal | None,
) -> tuple[
    MeshCertificationInputs | None,
    tuple[ValidatedSourceFidelityWitness, ...],
    tuple[GeometryAssociation, ...],
    ComputedLayerCoreRoot | None,
]:
    """Reprove a retained root and renew the exact target-bound source claims."""
    source = prepared.source
    retained_inputs = (
        None if source.certification is None else source.certification.inputs
    )
    association_transfer = prepared.policy.association_transfer
    root = source.layer_core_root_geometry
    computed_root = None
    if (
        type(association_transfer) is NativeLayerCoreAssociationTransfer
        and root is not None
        and source.certification is not None
        and source.certification.inputs.feature_source is association_transfer.source
        and root.specification is association_transfer.specification
    ):
        computed_root = ComputedLayerCoreRoot.reprove(
            association_transfer.source, association_transfer.specification, root
        )
    implicit_fidelity_override = None
    if (
        prepared.policy.route is MeshAdaptationRoute.NATIVE_METRIC_3D
        and retained_inputs is not None
        and isinstance(retained_inputs.fidelity_witness, SourceBoundaryChartWitness)
        and retained_inputs.fidelity_witness.implicit_cell_keys.size
    ):
        from ..providers._native_implicit import _implicit_remeshed_volume_chart_witness
        from ..providers._native_sources import NativeImplicitSource

        implicit_source = retained_inputs.feature_source
        if (
            isinstance(implicit_source, NativeImplicitSource)
            and implicit_source.discovery is not None
        ):
            implicit_fidelity_override = _implicit_remeshed_volume_chart_witness(
                implicit_source, implicit_source.discovery, mesh, geometry
            )
    renewed_inputs = _renew_transition_certification_inputs(
        source,
        mesh,
        geometry,
        lineage,
        vertex_stencil=stencil,
        reference_maps=reference_maps,
        transition=transition_geometry,
        coarsening=coarsening,
        mixed_coarsening_maps=(
            () if mixed_outcome is None else mixed_outcome.coarsening_maps
        ),
        coverage_renewal=coverage_renewal,
        fidelity_witness_override=(
            implicit_fidelity_override
            if implicit_fidelity_override is not None
            else (
                surface_metric_outcome.geometry.target_chart_witness
                if surface_metric_outcome is not None
                and source.certification is not None
                and source.certification.inputs.fidelity_witness is not None
                else None
            )
        ),
        renew_scoped_from_override=implicit_fidelity_override is not None,
        computed_root=computed_root,
    )
    certification_inputs, validated_witnesses, cad_tables = (
        (None, (), ()) if renewed_inputs is None else renewed_inputs
    )
    return certification_inputs, validated_witnesses, cad_tables, computed_root


def _inherit_adapted_geometric_organization(
    prepared: PreparedMeshAdaptation,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    transition_geometry: CellGeometryTransition | None,
    coarsening: NestedReferenceWitnesses | None,
    mixed_outcome: MixedAdaptationOutcome | None,
    surface_metric_outcome: SurfaceMetricOutcome | None,
    certification_inputs: MeshCertificationInputs | None,
    validated_witnesses: tuple[ValidatedSourceFidelityWitness, ...],
    cad_tables: tuple[GeometryAssociation, ...],
    computed_root: ComputedLayerCoreRoot | None,
) -> tuple[
    tuple[GeometryAssociation, ...],
    SurfaceModel | None,
    SurfaceSourceCharts | None,
    LayerCurvingSourceEvidence | None,
    RefinedColumnCertification | None,
]:
    """Carry boundary associations, layer evidence and source organization forward."""
    source = prepared.source
    association_transfer = prepared.policy.association_transfer
    column_certification = source.layer_core_column_certification
    if column_certification is not None:
        owner = _layer_core_transfer_owner(association_transfer)
        if owner is None or mixed_outcome is None or transition_geometry is None:
            raise ValueError(
                "Retained layer columns require exact source-bound mixed ancestry."
            )
        from .._layer_core_subdivision import renew_refined_column_certification

        column_certification = renew_refined_column_certification(
            owner.source,
            owner.specification,
            source,
            mesh,
            geometry,
            stencil,
            transition_geometry,
        )
    if (
        type(association_transfer) is NativeLayerCoreAssociationTransfer
        and computed_root is not None
    ):
        propagate_associations = partial(
            association_transfer._propagate_computed, computed_root=computed_root
        )
    elif association_transfer is not None:
        propagate_associations = association_transfer.propagate
    else:
        propagate_associations = None
    associations = (
        cad_tables
        if cad_tables
        and type(association_transfer) is BRepAssociationTransfer
        and association_transfer.source_namespaces[0]
        == (cad_tables[0].source_id, cad_tables[0].source_revision)
        else propagate_associations(
            source,
            lineage,
            mesh,
            vertex_stencil=stencil,
            geometry_transition=transition_geometry,
            target_fidelity_witness=(
                certification_inputs.fidelity_witness
                if certification_inputs is not None
                and isinstance(
                    certification_inputs.fidelity_witness,
                    (SourceBoundaryChartWitness, SourceBoundaryFaceImageWitness),
                )
                else None
            ),
            target_scoped_fidelity=(
                ()
                if certification_inputs is None
                else certification_inputs.scoped_fidelity
            ),
            validated_fidelity=validated_witnesses,
        )
        if propagate_associations is not None and source.associations
        else ()
    )
    if mixed_outcome is not None:
        source_kinds = {
            (value.source_id, value.source_revision, value.association_kind)
            for value in source.associations
        }
        target_kinds = {
            (value.source_id, value.source_revision, value.association_kind)
            for value in associations
        }
        if not source_kinds.issubset(target_kinds):
            raise ValueError(
                "Mixed adaptation association transfer omitted a source namespace or kind."
            )
    target_boundary = None
    if source.boundary is not None:
        if not isinstance(
            association_transfer,
            (
                ImplicitAssociationTransfer,
                SurfaceAssociationTransfer,
                PlcAssociationTransfer,
            ),
        ):
            raise TypeError(
                "Boundary remapping requires an implicit, surface, or PLC association transfer."
            )
        target_boundary = association_transfer.remap_boundary(source, lineage, mesh)
        if target_boundary is None:
            raise ValueError(
                "Association transfer did not produce a target boundary model."
            )
    surface_source = source.surface_source
    if surface_metric_outcome is not None and surface_source is not None:
        surface_source = target_surface_source(
            surface_source, mesh, geometry, associations, surface_metric_outcome
        )
    layer_curving_evidence = None
    if source.layer_curving_evidence is not None:
        target_chart_witness = _retarget_source_boundary_chart_witness(
            source,
            mesh,
            geometry,
            lineage,
            source.layer_curving_evidence.chart_witness,
            vertex_stencil=stencil,
            reference_maps=reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=(
                () if mixed_outcome is None else mixed_outcome.coarsening_maps
            ),
        )
        from .._layer_curving import renew_layer_curving_source_evidence

        layer_curving_evidence = renew_layer_curving_source_evidence(
            source.layer_curving_evidence,
            source.mesh,
            source.geometry,
            mesh,
            geometry,
            target_chart_witness,
            lineage,
            reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=(
                () if mixed_outcome is None else mixed_outcome.coarsening_maps
            ),
        )
    return (
        associations,
        target_boundary,
        surface_source,
        layer_curving_evidence,
        column_certification,
    )


def _adapted_acceptance_premises(
    source: CellMeshingResult,
    mesh: CellMesh,
    certification_inputs: MeshCertificationInputs | None,
    transition_geometry: CellGeometryTransition | None,
    coarsening: NestedReferenceWitnesses | None,
    validated_chart_parent: ValidatedImplicitChartParent | None,
    /,
) -> tuple[
    NestedRestrictionPremise | None,
    ImplicitChartPremise | None,
    ValidatedImplicitChartParent | None,
]:
    """Offer only the nested and exact implicit premises the transition retained."""
    # The certified source embedding and the exact transition offer the target
    # its nested-restriction embedding theorem; acceptance proves it from
    # scratch when the theorem's premises do not hold.
    embedding_premise = (
        NestedRestrictionPremise(
            source.mesh,
            source.geometry,
            source.certification.embedding,
            transition_geometry,
        )
        if certification_inputs is not None
        and source.certification is not None
        and transition_geometry is not None
        and mesh.periodic_topology is None
        and coarsening is None
        and source.certification.embedding.status == "certified"
        else None
    )
    fidelity_premise = _fidelity_premise(
        source, certification_inputs, transition_geometry
    )
    if (
        coarsening is not None
        and fidelity_premise is not None
        and validated_chart_parent is not None
        and validated_chart_parent.ancestor is not None
        and validated_chart_parent.ancestor.certificate.chart_rows is not None
    ):
        # The retained original proof was mathematically replayed while
        # validating the refined parent. Reuse only exact matching row inputs;
        # changed coarsened rows still take the full proof route.
        validated_chart_parent = validated_chart_parent.ancestor
        fidelity_premise = ImplicitChartPremise(
            validated_chart_parent.mesh,
            validated_chart_parent.geometry,
            validated_chart_parent.certificate,
            None,
        )
    return embedding_premise, fidelity_premise, validated_chart_parent


def _finalize_native(
    prepared: PreparedMeshAdaptation,
    edit: CellTopologyEdit,
    kind: MeshTransitionKind,
    /,
    *,
    conservative: bool,
    periodic_edge_lock: PeriodicRefinementEdgeLock | None = None,
    refinement_parent_cell_ids: ArrayLike | None = None,
    refinement_source_edge_ids: ArrayLike | None = None,
    refinement_edge_vertex_ids: ArrayLike | None = None,
    mixed_outcome: MixedAdaptationOutcome | None = None,
    polyhedral_outcome: PolyhedralAdaptationOutcome | None = None,
    surface_metric_outcome: SurfaceMetricOutcome | None = None,
    coverage_renewal: PolyhedralCoverageRenewal | None = None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None = None,
    validated_chart_parent: ValidatedImplicitChartParent | None = None,
) -> _NativeTarget:
    """Assemble, inherit organization and associations, certify, and bind transfer."""

    from .. import _adaptation as _adaptation_pkg

    source = prepared.source
    source_certification = source.certification
    if validated_chart_parent is None:
        validated_chart_parent = _adaptation_pkg._validated_source_chart_parent(source)
    validated_validity_parent = (
        None
        if source_certification is None
        else ValidatedCellValidityParent(source.audit.validity)
    )
    mesh, geometry, lineage, stencil, edit, reference_maps, coarsening, bisection = (
        _stage_adapted_topology_and_maps(
            prepared,
            edit,
            periodic_edge_lock=periodic_edge_lock,
            refinement_parent_cell_ids=refinement_parent_cell_ids,
            refinement_source_edge_ids=refinement_source_edge_ids,
            refinement_edge_vertex_ids=refinement_edge_vertex_ids,
            mixed_outcome=mixed_outcome,
            polyhedral_outcome=polyhedral_outcome,
            surface_metric_outcome=surface_metric_outcome,
            exact_source_vertices=exact_source_vertices,
        )
    )

    (
        mesh,
        geometry,
        reference_maps,
        transition_geometry,
        surface_metric_outcome,
        surface_chart_witness,
        linear_transfer,
    ) = _bind_adapted_coordinate_transition(
        prepared,
        mesh,
        geometry,
        edit,
        reference_maps,
        coarsening=coarsening,
        exact_bisection_route=bisection,
        mixed_outcome=mixed_outcome,
        surface_metric_outcome=surface_metric_outcome,
        coverage_renewal=coverage_renewal,
    )

    certification_inputs, validated_witnesses, cad_tables, computed_root = (
        _renew_adapted_source_claims(
            prepared,
            mesh,
            geometry,
            lineage,
            stencil,
            reference_maps,
            transition_geometry=transition_geometry,
            coarsening=coarsening,
            mixed_outcome=mixed_outcome,
            surface_metric_outcome=surface_metric_outcome,
            coverage_renewal=coverage_renewal,
        )
    )
    patches, zones, labels, boundaries = _inherited_organization(source, mesh, lineage)
    (
        associations,
        target_boundary,
        surface_source,
        layer_curving_evidence,
        column_certification,
    ) = _inherit_adapted_geometric_organization(
        prepared,
        mesh,
        geometry,
        lineage,
        stencil,
        reference_maps,
        transition_geometry=transition_geometry,
        coarsening=coarsening,
        mixed_outcome=mixed_outcome,
        surface_metric_outcome=surface_metric_outcome,
        certification_inputs=certification_inputs,
        validated_witnesses=validated_witnesses,
        cad_tables=cad_tables,
        computed_root=computed_root,
    )
    embedding_premise, fidelity_premise, validated_chart_parent = (
        _adapted_acceptance_premises(
            source,
            mesh,
            certification_inputs,
            transition_geometry,
            coarsening,
            validated_chart_parent,
        )
    )
    target = certify_cell_mesh(
        mesh,
        source.coordinate_contract,
        geometry=geometry,
        boundary=target_boundary,
        audit_policy=_acceptance_audit_policy(
            prepared.policy.audit_policy, certification_inputs
        ),
        certification_inputs=certification_inputs,
        validated_witnesses=validated_witnesses,
        embedding_premise=embedding_premise,
        fidelity_premise=fidelity_premise,
        validated_chart_parent=validated_chart_parent,
        patches=patches,
        zones=zones,
        labels=labels,
        attributes=(
            transfer_cell_markers(source.mesh, source.attributes, lineage, mesh)
            if mixed_outcome is not None
            or (
                isinstance(prepared.request, MarkedMeshAdaptation)
                and prepared.request.inherited_cell_markers
            )
            else ()
        ),
        associations=associations,
        surface_source=surface_source,
        region_boundary_evidence=boundaries,
        planar_embedding=source.planar_embedding,
        layer_curving_evidence=layer_curving_evidence,
        layer_core_carrier_witness=source.layer_core_carrier_witness,
        layer_core_overlap_stencils=source.layer_core_overlap_stencils,
        layer_core_column_certification=column_certification,
        layer_core_root_geometry=source.layer_core_root_geometry,
        computed_root=computed_root,
        validity_parent=validated_validity_parent,
    )
    return _adaptation_pkg._finish_certified_native_target(
        prepared,
        mesh,
        target,
        kind,
        lineage,
        stencil,
        transition_geometry,
        reference_maps,
        coarsening,
        conservative=conservative,
        linear_transfer=linear_transfer,
        surface_chart_witness=surface_chart_witness,
    )


def _finish_certified_native_target(
    prepared: PreparedMeshAdaptation,
    mesh: CellMesh,
    target: CellMeshingResult,
    kind: MeshTransitionKind,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    transition_geometry: CellGeometryTransition | None,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None,
    /,
    *,
    conservative: bool,
    linear_transfer: bool,
    surface_chart_witness: SurfaceChartWitness | SourceBoundaryChartWitness | None,
) -> _NativeTarget:
    """Finish the original topology/transfer phase after target certification."""
    source = prepared.source
    if target.mesh.topology_id != mesh.topology_id:
        raise ValueError("Certification reordered the adapted topology.")
    material_chain = _extend_prior_volume_material_chain(
        prepared.prior_transition,
        source,
        target,
        lineage,
        material_reference=prepared.material_reference,
        reference_maps=reference_maps,
        coarsening=coarsening,
        coordinate_transition=transition_geometry,
    )
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        kind,
        vertex_stencil=stencil,
        geometry_transition=transition_geometry,
        volume_material_chain=material_chain,
    )
    transfer = _native_vertex_transfer(
        source.mesh,
        target.mesh,
        lineage,
        stencil,
        conservative=conservative,
        linear_transfer=linear_transfer,
    )
    return _NativeTarget(
        target, transition, lineage, stencil, transfer, surface_chart_witness
    )


def _native_vertex_transfer(
    source: CellMesh,
    target: CellMesh,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    /,
    *,
    conservative: bool,
    linear_transfer: bool,
) -> FiniteElementTopologyTransfer | None:
    """P1 vertex transfer of a stencil whose every target cell has source ancestry."""
    stencil_valid = np.asarray(stencil.valid, dtype=np.bool_)
    cell_lineage = lineage.entity_lineage(target.topological_dimension)
    target_cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in target.blocks)
    )
    related_target_cells = np.asarray(cell_lineage.target_global_ids, dtype=np.int64)
    created_target_cells = np.asarray(cell_lineage.created_target_ids, dtype=np.int64)
    has_cell_ancestry = (
        np.all(np.isin(target_cell_ids, related_target_cells))
        and not np.intersect1d(target_cell_ids, created_target_cells).size
    )
    if not (
        has_cell_ancestry
        and stencil.preserves_constants
        and np.all(np.any(stencil_valid, axis=1))
    ):
        return None
    try:
        return stencil.as_transfer(
            source.vertex_global_ids,
            source_topology_id=source.topology_id,
            target_topology_id=target.topology_id,
            preserves_linear=linear_transfer,
            conservative=conservative,
            source_coordinates=source.coordinates,
            target_coordinates=target.coordinates,
            source_measures=_p1_vertex_measures(source) if conservative else None,
            target_measures=_p1_vertex_measures(target) if conservative else None,
        )
    except ValueError as error:
        if str(error) not in (
            "Transfer claims linear preservation but moves coordinates.",
            "Transfer claims conservation but changes DOF measures.",
        ):
            raise
        return None


def _discard_exception_tracebacks(error: BaseException, /) -> None:
    """Release proof frames while retaining the exception and its causal chain."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        current.__traceback__ = None
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def _compliance(
    prepared: PreparedMeshAdaptation | _StoredAdaptationBinding,
    target: CellMeshingResult,
    /,
) -> MeshingComplianceReport:
    """Bind the route's scientific findings to the adaptation request."""
    return MeshingComplianceReport(
        f"mesh-adaptation:{prepared.prepared_id}",
        issues=target.compliance.issues,
        requested=target.compliance.requested,
        achieved=target.compliance.achieved,
    )


def _adaptation_result(
    prepared: PreparedMeshAdaptation, outcome: _RouteOutcome, started: float, /
) -> MeshAdaptationResult:
    """Carry the distribution through the lineage, measure compliance, and bind."""

    policy = prepared.policy
    distribution = None
    if policy.distribution is not None and outcome.transition is not None:
        distribution = prepare_distribution_transition(
            policy.distribution,
            MeshPart(policy.distribution.part.name, outcome.target),
            # ty: ignore[invalid-argument-type]
            outcome.lineage,
            # ty: ignore[invalid-argument-type]
            policy=policy.partition_policy,
        )
    elapsed = time.monotonic() - started
    return MeshAdaptationResult(
        prepared,
        outcome,
        _compliance(prepared, outcome.target),
        distribution,
        elapsed,
    )
