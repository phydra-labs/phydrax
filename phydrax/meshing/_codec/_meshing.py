#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Meshing result, spec, scope, schedule, sweep, structured, and forest handlers."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..._model._archive_io import _same_model_content
from ..._model._archive_registry import (
    _register_artifact_types,
    register_cell_geometry_rebuilder,
    RestoreContext,
    TypeRegistrar,
)
from ..._model._structure import restore_row_record_recipes


if TYPE_CHECKING:
    from ...discretization._cell_mesh import CellMesh
    from .._certification_inputs import CoverageDomain, MeshCertificationInputs
    from .._native_cad_certificate import NativeCadSurfaceWitness
    from .._native_cad_records import NativeCadRecords


def restore_native_cad_association_authority(
    original: MeshCertificationInputs, mesh: CellMesh, domain: CoverageDomain | None, /
) -> tuple[NativeCadSurfaceWitness | None, NativeCadRecords | None]:
    """Restore native association authority only with its actual source and mesh."""
    import numpy as np

    from ...geometry._meshing_domain import MeshingDomain
    from .._native_cad_certificate import NativeCadSurfaceWitness
    from .._native_cad_records import NativeCadRecords

    witness, records = original.native_cad_surface, original.native_cad_records
    if witness is None and records is None:
        return None, None
    if (
        type(witness) is not NativeCadSurfaceWitness
        or type(records) is not NativeCadRecords
        or not isinstance(domain, MeshingDomain)
        or original.cell_regions is None
        or original.fidelity_tolerance is None
    ):
        raise ValueError(
            "Native CAD association archive lacks its domain, chart or material operands."
        )
    rebuilt = NativeCadRecords.from_stored_fields(
        records,
        mesh,
        domain,
        np.asarray(original.cell_regions, dtype=np.int64),
        witness,
        original.fidelity_tolerance,
    )
    return witness, rebuilt


def _restore_surface_quad_field_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ...discretization._cell_mesh import CellMesh
    from .._dual_extraction import restore_surface_quad_field_event
    from .._surface_source_archive import _geometry

    item = restore_row_record_recipes(item)
    source = CellMesh.from_stored_fields(item.source)
    geometry = _geometry(item.source_geometry, source)
    return restore_surface_quad_field_event(item, source, geometry)


def _restore_surface_cross_field(item: Any, _restore: RestoreContext, /) -> Any:
    from .._dual_extraction import SurfaceCrossField

    return SurfaceCrossField.from_stored_fields(item)


def _restore_surface_meshing_spec(item: Any, restore: RestoreContext, /) -> Any:
    from .._contracts import SurfaceMeshingSpec

    return item if restore.in_composition else SurfaceMeshingSpec.from_stored_fields(item)


def _restore_layer_schedule(item: Any, _restore: RestoreContext, /) -> Any:
    from .._controls import LayerSchedule

    return LayerSchedule.from_stored_fields(item)


def _restore_sweep_control(item: Any, _restore: RestoreContext, /) -> Any:
    from .._controls import LayerSchedule
    from .._sweep import SweepControl, SweepMapKind

    schedule = LayerSchedule.from_stored_fields(item.schedule)
    frames = item.frames if item.kind is SweepMapKind.FRAMES else None
    translations = item.translations if item.kind is SweepMapKind.FRAMES else None
    rebuilt = SweepControl(
        item.kind,
        schedule,
        item.map_id,
        origin=item.origin,
        axis=item.axis,
        frames=frames,
        translations=translations,
        closed=item.closed,
        tolerance=item.tolerance,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored sweep control changed.")
    return rebuilt


def _restore_sweep_root_correspondence(restriction: Any, domain: Any, /) -> Any:
    from ...discretization._cell_geometry import CellGeometryRestrictionSource
    from ...discretization._nested_reference_types import (
        ReferenceCellMapWitnesses,
        validate_reference_cell_map_witnesses,
    )
    from ...geometry._mapped_reference_domain import MappedReferenceDomain
    from .._surface_source_archive import _geometry

    if type(domain) is not MappedReferenceDomain:
        raise TypeError("Sweep root correspondence requires its mapped domain.")
    maps: dict[str, ReferenceCellMapWitnesses | None] = {}
    for name, witness in restriction.block_parent_reference_maps.items():
        if witness is None:
            maps[name] = None
            continue
        if type(witness) is not ReferenceCellMapWitnesses:
            raise TypeError("Sweep restriction lost its reference maps.")
        rebuilt_witness = ReferenceCellMapWitnesses(
            witness.target_cell_ids,
            witness.source_cell_ids,
            witness.target_cell_kind,
            witness.source_cell_kind,
            witness.source_reference_vertices,
            witness.source_reference_exact_vertices,
            witness.source_reference_chart_arguments,
        )
        validate_reference_cell_map_witnesses(rebuilt_witness)
        maps[name] = rebuilt_witness
    carrier = (
        None
        if restriction.carrier_geometry is None
        else _geometry(restriction.carrier_geometry, domain.reference_mesh)
    )
    rebuilt_restriction = CellGeometryRestrictionSource(
        restriction.source_geometry_id,
        restriction.source_topology_id,
        restriction.block_parent_cell_ids,
        restriction.block_parent_vertex_ids,
        block_source_blocks=restriction.block_source_blocks,
        carrier_publication=restriction.carrier_publication,
        block_parent_reference_maps=maps,
        carrier_geometry=carrier,
    )
    if not _same_model_content(rebuilt_restriction, restriction):
        raise ValueError("Stored sweep root correspondence changed.")
    return rebuilt_restriction


def _restore_native_sweep_source(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization._cell_mesh import CellMesh
    from ...geometry._mapped_reference_boundary import MappedReferenceBoundarySource
    from ...geometry._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from .._surface_source_archive import _geometry
    from ..providers._native_sources import NativeSweepSource

    profile = CellMesh.from_stored_fields(item.profile)
    geometry = _geometry(item.profile_geometry, profile)
    domain = restore(item.domain)
    query = restore(item.fidelity_source)
    if (
        type(query) in (PiecewiseLinearBoundarySource, MappedReferenceBoundarySource)
        and domain is not None
    ):
        if not _same_model_content(query.domain, domain):
            raise ValueError("Stored sweep query binds a different domain.")
        domain = query.domain
    restriction = item.root_correspondence
    if restriction is not None:
        restriction = _restore_sweep_root_correspondence(restriction, domain)
    rebuilt = NativeSweepSource(
        profile,
        restore(item.control),
        item.source_id,
        item.source_revision,
        fidelity_source=query,
        maximum_deviation=item.maximum_deviation,
        domain=domain,
        block_regions=item.block_regions,
        domain_vertex_map=item.domain_vertex_map,
        profile_geometry=geometry,
        root_correspondence=restriction,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored sweep source changed.")
    return rebuilt


def _restore_transfinite_curve_control(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._curve_boundary import SegmentChartCurve
    from ...interchange._cad_archive import _reconstruct_brep_graph
    from .._controls import TransfiniteCurveControl

    curve = (
        restore(item.curve)
        if type(item.curve) is SegmentChartCurve
        else _reconstruct_brep_graph(item.curve)
    )
    rebuilt = TransfiniteCurveControl(
        curve,
        item.source_id,
        item.parameter_range,
        item.intervals,
        reversed=item.reversed,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored structured source or control changed.")
    return rebuilt


def _restore_transfinite_surface_control(item: Any, _restore: RestoreContext, /) -> Any:
    from ...interchange._cad_archive import _reconstruct_brep_graph
    from .._controls import TransfiniteSurfaceControl

    rebuilt = TransfiniteSurfaceControl(
        _reconstruct_brep_graph(item.surface),
        item.source_id,
        item.parameter_box,
        item.intervals,
        permutation=item.permutation,
        flips=item.flips,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored structured source or control changed.")
    return rebuilt


def _restore_block_interface_control(item: Any, _restore: RestoreContext, /) -> Any:
    from .._controls import BlockInterfaceControl

    rebuilt = BlockInterfaceControl(
        item.first_block,
        item.first_face,
        item.second_block,
        item.second_face,
        item.permutation,
        item.flips,
        conforming=item.conforming,
        tolerance=item.tolerance,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored structured source or control changed.")
    return rebuilt


def _restore_transfinite_block(item: Any, restore: RestoreContext, /) -> Any:
    from .._structured import TransfiniteBlock

    rebuilt = TransfiniteBlock(
        item.name,
        restore(item.boundaries),
        tolerance=item.tolerance,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored structured source or control changed.")
    return rebuilt


def _restore_native_structured_source(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._mapped_reference_boundary import MappedReferenceBoundarySource
    from ...geometry._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from ..providers._native_sources import NativeStructuredSource

    query = restore(item.fidelity_source)
    domain = restore(item.domain)
    if (
        type(query) in (PiecewiseLinearBoundarySource, MappedReferenceBoundarySource)
        and domain is not None
    ):
        if not _same_model_content(query.domain, domain):
            raise ValueError("Stored structured query binds a different domain.")
        domain = query.domain
    rebuilt = NativeStructuredSource(
        restore(item.blocks),
        restore(item.interfaces),
        item.source_id,
        item.source_revision,
        fidelity_source=query,
        maximum_deviation=item.maximum_deviation,
        domain=domain,
        block_regions=item.block_regions,
    )
    if not _same_model_content(rebuilt, item):
        raise ValueError("Stored structured source or control changed.")
    return rebuilt


def _restore_cell_meshing_result(item: Any, _restore: RestoreContext, /) -> Any:
    from .._result import CellMeshingResult

    return CellMeshingResult.from_stored_fields(restore_row_record_recipes(item))


def _restore_meshing_scope(item: Any, restore: RestoreContext, /) -> Any:
    from .._scope import MeshingScope

    if not item.side_records:
        return MeshingScope.from_stored_fields(item)
    if not restore.in_composition:
        raise ValueError("Sided scope requires a replayed source model.")
    restore.pending_sided_scopes.append(item)
    return item


def _restore_simplex_forest_records(item: Any, _restore: RestoreContext, /) -> Any:
    from .._distribution_forest import SimplexForestRecords

    forest = SimplexForestRecords(
        item.cell_ids,
        item.cell_owner_ranks,
        dict(item.cell_fields),
        item.vertex_ids,
        item.vertex_owner_ranks,
        dict(item.vertex_fields),
        item.protected_edge_ids,
        item.dimension,
        item.ambient_dimension,
        item.next_vertex_id,
        item.next_cell_id,
    )
    if forest.forest_id != item.forest_id:
        raise ValueError("Stored simplex forest identity does not reproduce.")
    return forest


def _restore_periodic_simplex_forest(item: Any, restore: RestoreContext, /) -> Any:
    from .._distribution_forest import PeriodicSimplexForest

    forest = PeriodicSimplexForest(
        restore(item.records),
        item.vertex_source_ids,
        item.vertex_absolute_windings,
        item.exact_vertex_coordinates,
        item.block_names,
        item.source_id,
        item.source_revision,
        item.periodic_cell_id,
    )
    if forest.forest_id != item.forest_id:
        raise ValueError("Stored periodic forest identity does not reproduce.")
    return forest


def _restore_owner_local_migration_state(item: Any, restore: RestoreContext, /) -> Any:
    from .._distribution_migration import OwnerLocalMigrationState

    state = OwnerLocalMigrationState(
        restore(item.forest),
        cell_payloads=dict(item.cell_payloads),
        vertex_payloads=dict(item.vertex_payloads),
    )
    if state.state_id != item.state_id:
        raise ValueError("Stored owner-local migration identity does not reproduce.")
    return state


def _restore_native_curve_schedule(item: Any, _restore: RestoreContext, /) -> Any:
    from ..providers._native_schedules import NativeCurveSchedule

    schedule = NativeCurveSchedule(
        quadrature_intervals=item.quadrature_intervals,
        quadrature_order=item.quadrature_order,
        fidelity_samples=item.fidelity_samples,
    )
    if schedule.schedule_id != item.schedule_id:
        raise ValueError("Stored native curve schedule changed.")
    return schedule


def _restore_native_surface_schedule(item: Any, restore: RestoreContext, /) -> Any:
    from ..providers._native_schedules import NativeSurfaceSchedule

    schedule = NativeSurfaceSchedule(
        quality_angle_degrees=item.quality_angle_degrees,
        spacing_fraction=item.spacing_fraction,
        minimum_edge_samples=item.minimum_edge_samples,
        normal_deviation_aim=item.normal_deviation_aim,
        maximum_curve_samples=item.maximum_curve_samples,
        curve_schedule=restore(item.curve_schedule),
    )
    if schedule.schedule_id != item.schedule_id:
        raise ValueError("Stored native surface schedule changed.")
    return schedule


def _restore_native_volume_schedule(item: Any, _restore: RestoreContext, /) -> Any:
    from ..._meshcore import PlcSearchBudget
    from .._volume_generation import NativeVolumeSchedule

    schedule = NativeVolumeSchedule(
        radius_edge_bound=item.radius_edge_bound,
        minimum_dihedral_degrees=item.minimum_dihedral_degrees,
        shape_strength=item.shape_strength,
        plc_search_budget=PlcSearchBudget(*item.plc_search_budget),
    )
    if schedule.schedule_id != item.schedule_id:
        raise ValueError("Stored native volume schedule changed.")
    return schedule


def _restore_native_polyhedral_schedule(item: Any, _restore: RestoreContext, /) -> Any:
    from .._polyhedral_generation import NativePolyhedralSchedule

    schedule = NativePolyhedralSchedule(
        item.maximum_cell_diameter,
        item.target_site_volumes,
        item.relative_volume_tolerance,
        item.feature_tolerance,
        item.protected_site_ids,
        item.require_every_site,
        item.lloyd_steps,
    )
    if schedule.schedule_id != item.schedule_id:
        raise ValueError("Stored native polyhedral schedule changed.")
    return schedule


def _restore_native_meshing_options(item: Any, restore: RestoreContext, /) -> Any:
    from ..providers._native_options import NativeMeshingOptions

    if (
        item.route not in ("layer_core", "image_material_tetrahedral")
        or (
            item.route == "image_material_tetrahedral"
            and item.polyhedral_schedule is not None
        )
        or any(
            value is not None
            for value in (
                item.implicit_policy,
                item.curve_schedule,
                item.surface_schedule,
                item.structured_schedule,
                item.hex_core_fraction,
                item.grid_schedule,
            )
        )
    ):
        raise ValueError("Stored native options need their route-specific owner.")
    options = NativeMeshingOptions(
        item.route,
        volume_schedule=restore(item.volume_schedule),
        polyhedral_schedule=restore(item.polyhedral_schedule),
    )
    if options.options_id != item.options_id:
        raise ValueError("Stored native meshing options changed.")
    return options


def _register_core_meshing_archive_types() -> None:
    from ..._meshcore import PlcSearchBudget
    from ...interchange._report import (
        AdapterCapability,
        AdapterFormatProfile,
        AdapterLoss,
        AdapterNegotiationResult,
        AdapterReport,
        AdapterRequirement,
        AdapterStatus,
        AdapterWaiver,
    )
    from .._assembly import MeshCarrierKind, MeshPart
    from .._association import (
        AssociationPropagationPolicy,
        GeometryAssociation,
        GeometryAssociationArchiveRecipe,
        GeometryAssociationBankArchiveRecipe,
        GeometryAssociationKind,
        GeometryAssociationProvenance,
        GeometrySourceEntityRole,
    )
    from .._audit import (
        CellMeshAuditDisposition,
        CellMeshAuditPolicy,
        CellMeshAuditReport,
    )
    from .._certification import MeshCertificationReport
    from .._certification_inputs import MeshCertificationInputs
    from .._certification_schedule import MeshCertificationSchedule
    from .._contracts import (
        CellFamilyPolicy,
        CellMeshingTarget,
        MeshingCapability,
        MeshingDerivativeMode,
        MeshingExecutionMode,
        MeshingOperation,
        MeshingProviderInfo,
        MeshingSourceKind,
        MeshQualityTarget,
        SurfaceMeshingSpec,
        VolumeFillStrategy,
        VolumeMeshingSpec,
    )
    from .._controls import (
        BackgroundMetricControl,
        BackgroundMetricMode,
        BlockInterfaceControl,
        BoundaryLayerControl,
        BoundaryLayerCornerPolicy,
        BoundaryLayerRoute,
        FeatureKind,
        HoleSeed,
        LayerSchedule,
        PatchControl,
        PeriodicConstraint,
        ProtectedFeature,
        RegionControl,
        RegionSeed,
        TransfiniteCurveControl,
        TransfiniteSurfaceControl,
    )
    from .._metric import MeshMetricField
    from .._native_cad_certificate import NativeCadCertificate, NativeCadSurfaceWitness
    from .._native_cad_records import NativeCadRecords
    from .._optimization import MeshQualityObjective
    from .._organization import (
        MeshAttribute,
        MeshAttributeRole,
        MeshLabel,
        MeshPatch,
        MeshZone,
        MeshZoneRole,
        RegionBoundaryEvidence,
        RegionRole,
    )
    from .._scope import MeshingEntityKind, MeshingScope, MeshingScopeSide
    from .._sizing import (
        CurvatureSizeControl,
        ProximitySizeControl,
        SizeCombinationPolicy,
        SizeCompliancePolicy,
        SizeControlStrength,
        UniformSizeControl,
    )

    _register_artifact_types(
        (
            ("phydrax._meshcore", PlcSearchBudget),
            ("phydrax.interchange", AdapterReport),
            ("phydrax.interchange", AdapterStatus),
            ("phydrax.interchange", AdapterLoss),
            ("phydrax.interchange", AdapterFormatProfile),
            ("phydrax.interchange", AdapterRequirement),
            ("phydrax.interchange", AdapterCapability),
            ("phydrax.interchange", AdapterWaiver),
            ("phydrax.interchange", AdapterNegotiationResult),
            ("phydrax.meshing", CellMeshAuditReport),
            ("phydrax.meshing", CellMeshAuditDisposition),
            ("phydrax.meshing", CellMeshAuditPolicy),
            ("phydrax.meshing", MeshQualityObjective),
            ("phydrax.meshing", MeshCertificationInputs),
            ("phydrax.meshing", MeshCertificationSchedule),
            ("phydrax.meshing", MeshCertificationReport),
            ("phydrax.meshing", NativeCadSurfaceWitness),
            ("phydrax.meshing", NativeCadCertificate),
            ("phydrax.meshing", NativeCadRecords),
            ("phydrax.meshing", BlockInterfaceControl),
            ("phydrax.meshing", TransfiniteCurveControl),
            ("phydrax.meshing", TransfiniteSurfaceControl),
            ("phydrax.meshing", ProtectedFeature),
            ("phydrax.meshing", MeshingEntityKind),
            ("phydrax.meshing", MeshingScope),
            ("phydrax.meshing", MeshingScopeSide),
            ("phydrax.meshing", BackgroundMetricControl),
            ("phydrax.meshing", BackgroundMetricMode),
            ("phydrax.meshing", BoundaryLayerControl),
            ("phydrax.meshing", BoundaryLayerCornerPolicy),
            ("phydrax.meshing", BoundaryLayerRoute),
            ("phydrax.meshing", CellFamilyPolicy),
            ("phydrax.meshing", CellMeshingTarget),
            ("phydrax.meshing", CurvatureSizeControl),
            ("phydrax.meshing", FeatureKind),
            ("phydrax.meshing", HoleSeed),
            ("phydrax.meshing", LayerSchedule),
            ("phydrax.meshing", MeshMetricField),
            ("phydrax.meshing", MeshQualityTarget),
            ("phydrax.meshing", PatchControl),
            ("phydrax.meshing", PeriodicConstraint),
            ("phydrax.meshing", ProximitySizeControl),
            ("phydrax.meshing", RegionControl),
            ("phydrax.meshing", RegionRole),
            ("phydrax.meshing", RegionSeed),
            ("phydrax.meshing", SizeCombinationPolicy),
            ("phydrax.meshing", SizeCompliancePolicy),
            ("phydrax.meshing", SizeControlStrength),
            ("phydrax.meshing", SurfaceMeshingSpec),
            ("phydrax.meshing", UniformSizeControl),
            ("phydrax.meshing", VolumeFillStrategy),
            ("phydrax.meshing", VolumeMeshingSpec),
            ("phydrax.meshing", GeometryAssociation),
            ("phydrax.meshing", GeometryAssociationArchiveRecipe),
            ("phydrax.meshing", GeometryAssociationBankArchiveRecipe),
            ("phydrax.meshing", AssociationPropagationPolicy),
            ("phydrax.meshing", GeometryAssociationKind),
            ("phydrax.meshing", GeometryAssociationProvenance),
            ("phydrax.meshing", GeometrySourceEntityRole),
            ("phydrax.meshing", MeshAttribute),
            ("phydrax.meshing", MeshAttributeRole),
            ("phydrax.meshing", MeshLabel),
            ("phydrax.meshing", MeshPatch),
            ("phydrax.meshing", MeshZone),
            ("phydrax.meshing", MeshZoneRole),
            ("phydrax.meshing", RegionBoundaryEvidence),
            ("phydrax.meshing", MeshCarrierKind),
            ("phydrax.meshing", MeshPart),
            ("phydrax.meshing", MeshingCapability),
            ("phydrax.meshing", MeshingDerivativeMode),
            ("phydrax.meshing", MeshingExecutionMode),
            ("phydrax.meshing", MeshingOperation),
            ("phydrax.meshing", MeshingProviderInfo),
            ("phydrax.meshing", MeshingSourceKind),
        )
    )


def _register_meshing_provider_and_result_archive_types() -> None:
    from .._curving import _ExactCoordinateBankMap
    from .._distribution import (
        MeshDistribution,
        MeshPartitionEvidence,
        MeshPartitionKind,
        MeshPartitionPolicy,
        OwnerLocalGraphMigrationEvidence,
        OwnerLocalGraphPartitionEvidence,
        ShardedOwnerDirectoryData,
        ShardedOwnerDirectoryWitness,
    )
    from .._distribution_forest import PeriodicSimplexForest, SimplexForestRecords
    from .._distribution_migration import OwnerLocalMigrationState
    from .._dual_extraction import (
        _RestrictedCoordinateMap,
        SurfaceCrossField,
        SurfaceQuadFieldArchiveRecipe,
    )
    from .._hex_cut_generation import _CutCoordinateMap
    from .._hex_cut_preparation import BalancedCutGridPlan
    from .._hex_dominant import _HexDominantCoordinateMap
    from .._hex_frame_records import HexFrameIntegerLayout
    from .._hex_schedule import NativeHexGridSchedule
    from .._plc_source import PiecewiseLinearComplex
    from .._polyhedral_generation import NativePolyhedralSchedule
    from .._quality import (
        CellQualityEvaluation,
        CellQualityReport,
        CellQualityReportArchiveRecipe,
    )
    from .._result import (
        CellMeshingResult,
        MeshingComplianceReport,
        MeshingRuntimeInfo,
    )
    from .._structured import TransfiniteBlock
    from .._surface_boundary_sources import (
        SurfaceChartBoundarySource,
        SurfaceSubdivisionBoundarySource,
    )
    from .._sweep import SweepControl, SweepMapKind
    from .._trace import (
        MeshingDiagnostic,
        MeshingDiagnosticSeverity,
        MeshingStageKind,
        MeshingStageReport,
        MeshingStageStatus,
        MeshingTrace,
    )
    from .._volume_generation import NativeVolumeSchedule
    from ..providers._native_options import NativeMeshingOptions
    from ..providers._native_periodic import NativePeriodicSource
    from ..providers._native_schedules import NativeCurveSchedule, NativeSurfaceSchedule
    from ..providers._native_sources import NativeStructuredSource, NativeSweepSource

    _register_artifact_types(
        (
            ("phydrax.meshing", BalancedCutGridPlan),
            ("phydrax.meshing", PiecewiseLinearComplex),
            ("phydrax.meshing.internal", _CutCoordinateMap),
            ("phydrax.meshing.internal", _HexDominantCoordinateMap),
            ("phydrax.meshing", NativeHexGridSchedule),
            ("phydrax.meshing", HexFrameIntegerLayout),
            ("phydrax.meshing.internal", _RestrictedCoordinateMap),
            ("phydrax.meshing.internal", _ExactCoordinateBankMap),
            ("phydrax.meshing", SimplexForestRecords),
            ("phydrax.meshing", PeriodicSimplexForest),
            ("phydrax.meshing", OwnerLocalMigrationState),
            ("phydrax.meshing", SurfaceQuadFieldArchiveRecipe),
            ("phydrax.meshing", SurfaceCrossField),
            ("phydrax.meshing", CellMeshingResult),
            ("phydrax.meshing", TransfiniteBlock),
            ("phydrax.meshing", NativeStructuredSource),
            ("phydrax.meshing", SweepControl),
            ("phydrax.meshing", SweepMapKind),
            ("phydrax.meshing", NativeSweepSource),
            ("phydrax.meshing", SurfaceChartBoundarySource),
            ("phydrax.meshing", SurfaceSubdivisionBoundarySource),
            ("phydrax.meshing", CellQualityEvaluation),
            ("phydrax.meshing", CellQualityReport),
            ("phydrax.meshing", CellQualityReportArchiveRecipe),
            ("phydrax.meshing", MeshDistribution),
            ("phydrax.meshing", ShardedOwnerDirectoryWitness),
            ("phydrax.meshing", ShardedOwnerDirectoryData),
            ("phydrax.meshing", MeshPartitionEvidence),
            ("phydrax.meshing", MeshPartitionKind),
            ("phydrax.meshing", MeshPartitionPolicy),
            ("phydrax.meshing", OwnerLocalGraphMigrationEvidence),
            ("phydrax.meshing", OwnerLocalGraphPartitionEvidence),
            ("phydrax.meshing", MeshingComplianceReport),
            ("phydrax.meshing", MeshingDiagnostic),
            ("phydrax.meshing", MeshingDiagnosticSeverity),
            ("phydrax.meshing", MeshingRuntimeInfo),
            ("phydrax.meshing", MeshingStageKind),
            ("phydrax.meshing", NativeMeshingOptions),
            ("phydrax.meshing", NativePolyhedralSchedule),
            ("phydrax.meshing", NativeVolumeSchedule),
            ("phydrax.meshing", NativeCurveSchedule),
            ("phydrax.meshing", NativeSurfaceSchedule),
            ("phydrax.meshing", NativePeriodicSource),
            ("phydrax.meshing", MeshingStageReport),
            ("phydrax.meshing", MeshingStageStatus),
            ("phydrax.meshing", MeshingTrace),
        )
    )


def register_archive_types() -> None:
    """Register meshing contracts, controls, results, schedules, and provider types."""
    _register_core_meshing_archive_types()
    _register_meshing_provider_and_result_archive_types()


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register meshing restore handlers."""
    from .._contracts import SurfaceMeshingSpec
    from .._controls import (
        BlockInterfaceControl,
        LayerSchedule,
        TransfiniteCurveControl,
        TransfiniteSurfaceControl,
    )
    from .._distribution_forest import PeriodicSimplexForest, SimplexForestRecords
    from .._distribution_migration import OwnerLocalMigrationState
    from .._dual_extraction import SurfaceCrossField, SurfaceQuadFieldArchiveRecipe
    from .._polyhedral_generation import NativePolyhedralSchedule
    from .._result import CellMeshingResult
    from .._scope import MeshingScope
    from .._structured import TransfiniteBlock
    from .._surface_source_archive import _geometry
    from .._sweep import SweepControl
    from .._volume_generation import NativeVolumeSchedule
    from ..providers._native_options import NativeMeshingOptions
    from ..providers._native_schedules import NativeCurveSchedule, NativeSurfaceSchedule
    from ..providers._native_sources import NativeStructuredSource, NativeSweepSource

    register_cell_geometry_rebuilder(_geometry)
    register(SurfaceQuadFieldArchiveRecipe, _restore_surface_quad_field_recipe)
    register(SurfaceCrossField, _restore_surface_cross_field)
    register(SurfaceMeshingSpec, _restore_surface_meshing_spec)
    register(LayerSchedule, _restore_layer_schedule)
    register(SweepControl, _restore_sweep_control)
    register(NativeSweepSource, _restore_native_sweep_source)
    register(TransfiniteCurveControl, _restore_transfinite_curve_control)
    register(TransfiniteSurfaceControl, _restore_transfinite_surface_control)
    register(BlockInterfaceControl, _restore_block_interface_control)
    register(TransfiniteBlock, _restore_transfinite_block)
    register(NativeStructuredSource, _restore_native_structured_source)
    register(CellMeshingResult, _restore_cell_meshing_result)
    register(MeshingScope, _restore_meshing_scope)
    register(SimplexForestRecords, _restore_simplex_forest_records)
    register(PeriodicSimplexForest, _restore_periodic_simplex_forest)
    register(OwnerLocalMigrationState, _restore_owner_local_migration_state)
    register(NativeCurveSchedule, _restore_native_curve_schedule)
    register(NativeSurfaceSchedule, _restore_native_surface_schedule)
    register(NativeVolumeSchedule, _restore_native_volume_schedule)
    register(NativePolyhedralSchedule, _restore_native_polyhedral_schedule)
    register(NativeMeshingOptions, _restore_native_meshing_options)
