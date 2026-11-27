#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Geometry, CAD, implicit, reconstruction, imaging, and PLC codec handlers."""

from __future__ import annotations

import dataclasses
from typing import Any, NoReturn

from ..._model._structure import (
    AdaptiveImplicitBoundarySourceArchiveRecipe,
    AffinePlcBoundarySourceArchiveRecipe,
    AffinePlcDomainArchiveRecipe,
    AffinePlcGeometrySourceArchiveRecipe,
    AnalyticImplicitProfileArchiveRecipe,
    CADGraphArchiveRecipe,
    CADRevisionArchiveRecipe,
    CADTransactionArchiveRecipe,
    CompartmentMeshingSourceArchiveRecipe,
    ImageFieldSpecArchiveRecipe,
    ImageIndexAffineArchiveRecipe,
    ImageQualityFlagArchiveRecipe,
    ImageUncertaintyArchiveRecipe,
    LabelVolumeArchiveRecipe,
    MappedCoreFacetAuthorityArchiveRecipe,
    MappedReferenceBoundarySourceArchiveRecipe,
    MeshingDomainArchiveRecipe,
    MeshingDomainBoundarySourceArchiveRecipe,
    model_archive_projection,
    model_structure_recipe,
    NativeImplicitBoundaryQueryArchiveRecipe,
    NativeImplicitSourceArchiveRecipe,
    NativeMappedHexSourceArchiveRecipe,
    NativePlanarSourceArchiveRecipe,
    NativePlcSourceArchiveRecipe,
    ParametricCurveBoundarySourceArchiveRecipe,
    PartitionOperandArchiveRecipe,
    PartitionPlanArchiveRecipe,
    PiecewiseLinearBoundarySourceArchiveRecipe,
    PiecewiseLinearComplexArchiveRecipe,
    PlcCurveAuthorityArchiveRecipe,
    PreparedSphereChartDeformationArchiveRecipe,
    PreparedSurfaceSourceSupportArchiveRecipe,
    ReconstructedTriangleBoundarySourceArchiveRecipe,
    restore_row_record_recipes,
    SourceBoundaryFaceImageWitnessArchiveRecipe,
    SourceBoundaryImagePullbackArchiveRecipe,
    SphereMaterialCellAtlasArchiveRecipe,
    SurfaceChartBoundarySourceArchiveRecipe,
    SurfaceEnvelopeSourceArchiveRecipe,
    SurfaceNativeRestrictionBoundarySourceArchiveRecipe,
    SurfaceSourceChartsArchiveRecipe,
    SurfaceSubdivisionBoundarySourceArchiveRecipe,
)
from ._io import _same_model_content, _same_restore_content
from ._registry import _register_artifact_types, RestoreContext, TypeRegistrar


def _rebuild_compiled_analytic_geometry(value: object, /) -> Any:
    import numpy as np

    from ..._fingerprint import array_tree_fingerprint
    from ...geometry._contracts import (
        CompiledGeometry,
        GeometryKernel,
        GeometryTolerance,
    )
    from ...geometry.analytic._expressions import _UnionKernel
    from ...geometry.analytic._extended import _TorusKernel
    from ...geometry.analytic._primitives import _BallKernel
    from ...geometry.design._schema import (
        DesignState,
        ParameterBinding,
        ParameterId,
        ParameterSchema,
        ParameterSpec,
    )

    if not isinstance(value, CompiledGeometry):
        raise TypeError("Analytic implicit profile requires a compiled geometry owner.")
    stored_schema = value.state.schema
    if value.schema != stored_schema:
        raise ValueError(
            "Compiled analytic geometry has inconsistent state and schema owners."
        )
    schema = ParameterSchema(
        tuple(
            ParameterSpec(
                ParameterId(spec.parameter_id.feature_id, spec.parameter_id.name),
                spec.shape,
                spec.dtype,
                spec.role,
                spec.physical_scale,
                spec.bounds,
                spec.trainable,
            )
            for spec in stored_schema.specs
        )
    )

    def rebuild_binding(binding: ParameterBinding, /) -> ParameterBinding:
        parameter_id = ParameterId(
            binding.parameter_id.feature_id,
            binding.parameter_id.name,
        )
        if (
            binding.index < 0
            or binding.index >= len(schema.specs)
            or schema.specs[binding.index].parameter_id != parameter_id
        ):
            raise ValueError(
                "Compiled analytic parameter bindings differ from their schema."
            )
        return ParameterBinding(parameter_id, binding.index)

    def rebuild_kernel(kernel_owner: GeometryKernel, /) -> GeometryKernel:
        if type(kernel_owner) is _BallKernel:
            return _BallKernel(
                rebuild_binding(kernel_owner.center),
                rebuild_binding(kernel_owner.radius),
                dimension=kernel_owner.dimension,
                source_id=kernel_owner.source_id,
            )
        if type(kernel_owner) is _TorusKernel:
            return _TorusKernel(
                rebuild_binding(kernel_owner.center),
                rebuild_binding(kernel_owner.major),
                rebuild_binding(kernel_owner.minor),
                rebuild_binding(kernel_owner.angle),
                full=kernel_owner.full,
                source_id=kernel_owner.source_id,
            )
        if type(kernel_owner) is _UnionKernel:
            if type(kernel_owner.children) is not tuple or len(kernel_owner.children) < 2:
                raise ValueError(
                    "Compiled union must retain at least two geometry children."
                )
            children = tuple(rebuild_kernel(child) for child in kernel_owner.children)
            if any(
                child.ambient_dimension != children[0].ambient_dimension
                for child in children
            ):
                raise ValueError(
                    "Compiled union children must share an ambient dimension."
                )
            return _UnionKernel(children)
        raise TypeError("Analytic implicit profile uses an unsupported geometry kernel.")

    kernel = rebuild_kernel(value.kernel)
    state = DesignState(schema, value.state.values)
    tolerance = GeometryTolerance(value.tolerance.absolute, value.tolerance.relative)
    geometry = CompiledGeometry(kernel, state, tolerance=tolerance)
    if array_tree_fingerprint(geometry) != array_tree_fingerprint(value):
        raise ValueError("Compiled analytic source fields differ after reconstruction.")
    if not bool(np.asarray(geometry.validity().accepted)):
        raise ValueError(
            "Reconstructed analytic geometry does not have accepted validity."
        )
    return geometry


def _restore_partition_plan(stored: PartitionPlanArchiveRecipe, /) -> Any:
    import numpy as np

    from ...geometry._cad_revision import _restore_cad_selection, CADSelectionSet
    from ...geometry._planar_embedding import PlanarEmbedding
    from ...geometry.brep._model import BRepModel
    from ...geometry.brep._partition import (
        BRepPartitionOperand,
        BRepPartitionPlan,
        BRepPartitionPolicy,
        BRepPartitionRole,
    )
    from ...geometry.brep._planar import PlanarPartitionOperand, PlanarPartitionPlan
    from ...geometry.simplicial._regions import PlanarMeshRegion
    from ...interchange._cad_archive import _reconstruct_brep_graph

    if type(stored) is not PartitionPlanArchiveRecipe:
        raise TypeError("Partition archive requires its operation plan recipe.")
    contract = _reconstruct_brep_graph(stored.coordinate_contract)
    planar = stored.topological_dimension == 2
    if not planar and stored.topological_dimension != 3:
        raise ValueError("Unsupported partition plan dimension.")
    solid_operands: list[BRepPartitionOperand] = []
    planar_operands: list[PlanarPartitionOperand] = []
    for operand in stored.operands:
        if type(operand) is not PartitionOperandArchiveRecipe:
            raise TypeError("Invalid partition operand recipe.")
        source = operand.source
        if type(source) is BRepModel:
            source = _reconstruct_brep_graph(source)
        elif planar and type(source) is PlanarMeshRegion:
            edges = np.asarray(source.edges)
            offsets = np.asarray(source.loop_offsets)
            if (
                offsets.ndim != 1
                or len(offsets) < 2
                or offsets[0] != 0
                or offsets[-1] != len(edges)
                or np.any(np.diff(offsets) < 3)
                or edges.ndim != 2
                or edges.shape[1] != 2
            ):
                raise ValueError("Invalid stored planar mesh loops.")
            loops = tuple(
                [int(index) for index in edges[int(a) : int(b), 0]]
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            )
            source = PlanarMeshRegion(
                source.vertices, loops, feature_id=source.feature_id
            )
            if not _same_restore_content(source, operand.source):
                raise ValueError("Stored planar mesh differs from its constructor.")
        else:
            raise TypeError("Unsupported partition operand source.")
        if operand.selection is not None and not isinstance(
            operand.selection, CADSelectionSet
        ):
            raise TypeError("Invalid stored partition selection.")
        selection = (
            None
            if operand.selection is None
            else _restore_cad_selection(operand.selection)
        )
        if not isinstance(operand.role, str):
            raise TypeError("Invalid stored partition role.")
        role = BRepPartitionRole(operand.role)
        if planar:
            if not isinstance(source, (BRepModel, PlanarMeshRegion)):
                raise TypeError("Invalid planar partition source.")
            planar_operands.append(
                PlanarPartitionOperand(
                    operand.operand_id,
                    source,
                    role,
                    selection,
                    operand.target_region_ids,
                )
            )
        else:
            if not isinstance(source, BRepModel):
                raise TypeError("Invalid solid partition source.")
            solid_operands.append(
                BRepPartitionOperand(
                    operand.operand_id,
                    source,
                    role,
                    selection,
                    operand.target_region_ids,
                )
            )
    policy = BRepPartitionPolicy(stored.precedence)
    if planar:
        e = stored.embedding
        if type(e) is not PlanarEmbedding:
            raise TypeError("Planar plan requires its embedding.")
        embedding = PlanarEmbedding(e.origin, e.x_axis, e.y_axis, e.normal)
        if embedding != e:
            raise ValueError("Stored planar embedding differs from its constructor.")
        plan: Any = PlanarPartitionPlan(
            contract, embedding, tuple(planar_operands), policy
        )
    else:
        if stored.embedding is not None:
            raise ValueError("Solid partition cannot declare a planar embedding.")
        plan = BRepPartitionPlan(contract, tuple(solid_operands), policy)
    if plan.plan_id != stored.plan_id:
        raise ValueError("Stored partition plan identity does not reproduce.")
    return plan


def _restore_mapped_reference_domain(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._surface_source_archive import _mapped_reference

    return _mapped_reference(item)


def _restore_adaptive_implicit_surface_recipe(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...geometry.implicit._adaptive_discovery import restore_adaptive_implicit_surface
    from ...geometry.implicit._policy import AdaptiveImplicitSurfacePolicy

    geometry = _rebuild_compiled_analytic_geometry(item.geometry)
    stored_policy = item.policy
    if type(stored_policy) is not AdaptiveImplicitSurfacePolicy:
        raise TypeError("Adaptive implicit source lost its discovery policy.")
    policy = AdaptiveImplicitSurfacePolicy(
        enclosure=stored_policy.enclosure,
        relative_cell_diameter=stored_policy.relative_cell_diameter,
        root_tolerance=stored_policy.root_tolerance,
        allow_approximate_zero_set=stored_policy.allow_approximate_zero_set,
        allow_nonsmooth_field=stored_policy.allow_nonsmooth_field,
    )
    if not _same_model_content(policy, stored_policy):
        raise ValueError("Stored adaptive implicit policy changed.")
    return restore_adaptive_implicit_surface(item, geometry, policy)


def _restore_adaptive_implicit_boundary_source_recipe(
    item: AdaptiveImplicitBoundarySourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry.implicit._adaptive_discovery import AdaptiveImplicitBoundarySource

    surface = restore(item.surface)
    query = AdaptiveImplicitBoundarySource(surface, frame_id=item.frame_id or None)
    if (
        query.source_id != item.expected_source_id
        or query.source_revision != item.expected_source_revision
        or query.frame_id != item.frame_id
    ):
        raise ValueError("Stored adaptive implicit query changed.")
    query.require_current()
    return query


def _restore_analytic_implicit_profile_recipe(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ..._physical import SpatialCoordinateContract
    from ...geometry.implicit._analytic_profile import AnalyticImplicitProfile

    geometry = _rebuild_compiled_analytic_geometry(item.geometry)
    contract = SpatialCoordinateContract.from_dict(item.coordinate_contract.to_dict())
    profile = AnalyticImplicitProfile(
        geometry,
        contract,
        tube_radius=item.tube_radius,
        source_id=item.source_id,
        source_revision=item.source_revision,
    )
    if profile.profile_id != item.expected_profile_id:
        raise ValueError("Stored analytic implicit profile changed.")
    return profile


def _restore_native_implicit_boundary_query_recipe(
    item: NativeImplicitBoundaryQueryArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ..providers._native_implicit import _NativeImplicitBoundaryQuery

    query = _NativeImplicitBoundaryQuery(
        restore(item.query),
        item.source_id,
        item.source_revision,
        item.frame_id,
        authoring_profile=restore(item.authoring_profile),
    )
    if query.query_id != item.expected_query_id:
        raise ValueError("Stored native implicit query changed.")
    query.require_current()
    return query


def _restore_native_implicit_source_recipe(
    item: NativeImplicitSourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...discretization._tensor_support import PreparedTensorGrid
    from ...geometry.implicit._adaptive_discovery import (
        AdaptiveImplicitSurfaceArchiveRecipe,
    )
    from ..providers._native_sources import NativeImplicitSource

    grid = item.grid
    if grid is not None:
        if type(grid) is not PreparedTensorGrid:
            raise TypeError("Native implicit source lost its tensor grid owner.")
        grid = PreparedTensorGrid(
            grid.axes,
            axis_names=grid.axis_names,
            plan_id=grid.plan_id,
            prepared_id=grid.prepared_id,
        )
        if not _same_model_content(grid, item.grid):
            raise ValueError("Stored native implicit grid changed.")
    if item.discovery is not None and (
        type(item.discovery) is not AdaptiveImplicitSurfaceArchiveRecipe
    ):
        raise TypeError("Native implicit source lost its discovery recipe.")
    if item.authoring_profile is not None and (
        type(item.authoring_profile) is not AnalyticImplicitProfileArchiveRecipe
    ):
        raise TypeError("Native implicit source lost its authoring profile.")
    discovery = restore(item.discovery)
    source = NativeImplicitSource(
        _rebuild_compiled_analytic_geometry(item.geometry),
        item.source_id,
        item.source_revision,
        grid=grid,
        discovery=discovery,
        authoring_profile=restore(item.authoring_profile),
    )
    if source.binding_id != item.expected_binding_id:
        raise ValueError("Stored native implicit source changed.")
    return source


def _restore_surface_envelope_distance_witness(
    item: Any, restore: RestoreContext, /
) -> Any:
    import numpy as np

    from ...geometry._source_boundary_records import SurfaceEnvelopeDistanceWitness

    # The kernel-run record is evidence of the writer process only; a
    # restored witness reproduces its envelope by rerunning the kernel.
    envelope_witness = SurfaceEnvelopeDistanceWitness(
        mesh_id=item.mesh_id,
        geometry_id=item.geometry_id,
        topology_id=item.topology_id,
        source_id=item.source_id,
        source_revision=item.source_revision,
        source_query_id=item.source_query_id,
        offset=item.offset,
        spacing=item.spacing,
        certificate_spacing=item.certificate_spacing,
        envelope_mode=item.envelope_mode,
        bounds=np.asarray(item.bounds),
        envelope_vertices=np.asarray(item.envelope_vertices),
        envelope_triangles=np.asarray(item.envelope_triangles),
        target_vertex_global_ids=np.asarray(item.target_vertex_global_ids),
        target_facet_global_ids=np.asarray(item.target_facet_global_ids),
        derived_source=None
        if item.derived_source is None
        else restore(item.derived_source),
        derived_witness=None
        if item.derived_witness is None
        else restore(item.derived_witness),
    )
    if envelope_witness.witness_id != item.witness_id:
        raise ValueError("Stored surface-envelope witness changed.")
    return envelope_witness


def _restore_authored_triangle_sheet_recipe(
    item: Any, _restore: RestoreContext, /
) -> Any:
    import numpy as np

    from ...geometry.reconstruction._sheet import AuthoredTriangleSheet

    sheet = AuthoredTriangleSheet(
        np.asarray(item.vertices, dtype=np.float64),
        np.asarray(item.triangles, dtype=np.int64),
        feature_id=item.feature_id,
    )
    if (sheet.source_id, sheet.source_revision) != (
        item.expected_source_id,
        item.expected_source_revision,
    ):
        raise ValueError("Stored authored triangle sheet changed its identity.")
    return sheet


def _restore_reconstructed_geometry_source_recipe(
    item: Any, restore: RestoreContext, /
) -> Any:
    import numpy as np

    from ...geometry.reconstruction._core import ReconstructedGeometrySource

    reconstructed = ReconstructedGeometrySource(
        restore(item.source),
        restore(item.report),
        persistent_vertex_ids=np.asarray(item.persistent_vertex_ids, dtype=np.int64),
        persistent_edge_ids=np.asarray(item.persistent_edge_ids, dtype=np.int64),
        persistent_facet_ids=np.asarray(item.persistent_facet_ids, dtype=np.int64),
        persistent_region_id=item.persistent_region_id,
    )
    if (reconstructed.source_id, reconstructed.source_revision) != (
        item.expected_source_id,
        item.expected_source_revision,
    ):
        raise ValueError("Stored reconstructed geometry source changed.")
    return reconstructed


def _restore_reconstructed_triangle_boundary_source_recipe(
    item: ReconstructedTriangleBoundarySourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry.reconstruction._boundary import ReconstructedTriangleBoundarySource

    triangle_query = ReconstructedTriangleBoundarySource(restore(item.source))
    if (triangle_query.source_id, triangle_query.source_revision) != (
        item.expected_source_id,
        item.expected_source_revision,
    ):
        raise ValueError("Stored reconstructed triangle query changed.")
    return triangle_query


def _restore_surface_envelope_source_recipe(
    item: SurfaceEnvelopeSourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry.reconstruction._envelope import parse_envelope_mode
    from .._surface_envelope import SurfaceEnvelopeSource

    envelope = SurfaceEnvelopeSource(
        restore(item.original),
        source_id=item.source_id,
        coordinate_contract=restore(item.coordinate_contract),
        offset=item.offset,
        spacing=item.spacing,
        certificate_spacing=item.certificate_spacing,
        maximum_deviation=item.maximum_deviation,
        envelope_mode=parse_envelope_mode(item.envelope_mode),
    )
    if (envelope.source_revision, envelope.envelope_id) != (
        item.expected_source_revision,
        item.expected_envelope_id,
    ):
        raise ValueError("Stored surface envelope does not recompute.")
    return envelope


def _restore_pwl_boundary_source_recipe(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._piecewise_linear_boundary import (
        PiecewiseLinearBoundarySource,
        PiecewiseLinearDomainBoundaryOwner,
    )

    if type(item.owner) not in (
        PiecewiseLinearDomainBoundaryOwner,
        PlcCurveAuthorityArchiveRecipe,
        SurfaceEnvelopeSourceArchiveRecipe,
    ):
        return restore.restore_container(item)
    owner = restore(item.owner)
    query = PiecewiseLinearBoundarySource(
        owner,
        item.entity_dimension,
        entity_ids=item.entity_ids,
    )
    if query.source_query_id != item.expected_source_query_id:
        raise ValueError("Stored PWL domain query changed.")
    query.require_current()
    return query


def _restore_plc_curve_authority_recipe(
    item: PlcCurveAuthorityArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ..providers._native_plc_geometry import _PlcCurveAuthority

    owner = _PlcCurveAuthority(restore(item.source), restore(item.reference_domain))
    if owner.domain.domain_id != item.expected_domain_id:
        raise ValueError("Stored PLC curve authority changed its exact domain.")
    return owner


def _restore_pwl_domain_boundary_owner(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._piecewise_linear_boundary import PiecewiseLinearDomainBoundaryOwner

    owner = PiecewiseLinearDomainBoundaryOwner(restore(item.domain))
    if not _same_model_content(owner, item):
        raise ValueError("Stored PWL domain boundary owner changed.")
    return owner


def _restore_image_index_affine_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ..._physical import SpatialCoordinateContract
    from ...imaging._core import ImageIndexAffine

    contract = SpatialCoordinateContract.from_dict(item.coordinate_contract.to_dict())
    affine = ImageIndexAffine(
        item.matrix,
        item.source_frame_id,
        contract,
        item.axis_convention,
        item.voxel_reference,
        item.provenance,
    )
    if affine.affine_id != item.expected_affine_id:
        raise ValueError("Stored image index affine identity changed.")
    return affine


def _restore_image_field_spec_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ...imaging._asset import ImageFieldSpec
    from ...measurement._field import SamplingSemantics
    from ...measurement._quantity import QuantitySpec, ValueLayout
    from ...measurement._time import TemporalSampling
    from ...units._unit import UnitDefinition

    quantity = item.quantity
    unit = UnitDefinition.from_dict(quantity.unit.to_dict())
    renewed_quantity = QuantitySpec(
        quantity.namespace,
        quantity.name,
        quantity.quantity_kind,
        unit,
        quantity.compatibility_key,
        quantity.axes,
        quantity.sign_convention,
        quantity.support_association,
        quantity.reference_configuration,
    )
    layout = item.layout
    renewed_layout = ValueLayout(
        layout.kind,
        layout.component_shape,
        layout.component_labels,
        layout.component_frame_id,
    )
    interval_unit = (
        None
        if item.interval_unit is None
        else UnitDefinition.from_dict(item.interval_unit.to_dict())
    )
    temporal = TemporalSampling(
        item.temporal_kind,
        item.interval_bounds,
        interval_unit,
        item.temporal_origin,
    )
    sampling = SamplingSemantics(
        item.spatial_kind, temporal, item.footprint_id, item.normalization
    )
    spec = ImageFieldSpec(renewed_quantity, renewed_layout, sampling)
    if (
        renewed_quantity.quantity_id != quantity.quantity_id
        or renewed_quantity.compatibility_id != quantity.compatibility_id
        or renewed_layout.layout_id != layout.layout_id
        or temporal.temporal_sampling_id != item.expected_temporal_id
        or sampling.sampling_id != item.expected_sampling_id
        or spec.spec_id != item.expected_spec_id
    ):
        raise ValueError("Stored image field specification changed.")
    return spec


def _restore_image_uncertainty_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ...measurement._field import IndependentStandardUncertainty
    from ...units._unit import UnitDefinition

    value = IndependentStandardUncertainty(
        item.values, UnitDefinition.from_dict(item.unit.to_dict())
    )
    if value.uncertainty_id != item.expected_uncertainty_id:
        raise ValueError("Stored image uncertainty changed.")
    return value


def _restore_image_quality_flag_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ...measurement._field import QualityFlag

    value = QualityFlag(item.name, item.mask, item.meaning)
    if value.flag_id != item.expected_flag_id:
        raise ValueError("Stored image quality flag changed.")
    return value


def _restore_image_index_affine(item: Any, _restore: RestoreContext, /) -> Any:
    from ..._physical import SpatialCoordinateContract
    from ...imaging._core import ImageIndexAffine

    contract = SpatialCoordinateContract.from_dict(item.coordinate_contract.to_dict())
    affine = ImageIndexAffine(
        item.matrix,
        item.source_frame_id,
        contract,
        item.axis_convention,
        item.voxel_reference,
        item.provenance,
    )
    if affine.affine_id != item.affine_id:
        raise ValueError("Stored image index affine identity changed.")
    return affine


def _restore_label_volume_recipe(item: Any, restore: RestoreContext, /) -> Any:
    from ...imaging._core import LabelVolume, MedicalImageAsset

    asset = MedicalImageAsset(**restore(item.asset_fields))
    if asset.content_id != item.expected_asset_id:
        raise ValueError("Stored categorical image asset identity changed.")
    labels = LabelVolume(asset, item.ontology)
    if labels.label_volume_id != item.expected_label_volume_id:
        raise ValueError("Stored categorical label volume identity changed.")
    return LabelVolume.from_stored_fields(labels)


def _restore_compartment_meshing_source_recipe(
    item: Any, restore: RestoreContext, /
) -> Any:
    from ...geometry._compartments import CompartmentMeshingSource
    from ...geometry._surface_source_archive import _geometry
    from ...geometry.surface._model import SurfaceModel

    labels = restore(item.labels)
    surface = restore_row_record_recipes(item.outer_surface)
    if type(surface) is not SurfaceModel:
        raise TypeError("Stored compartment source lost its outer surface owner.")
    stored_geometry = restore_row_record_recipes(item.outer_geometry)
    geometry = (
        None
        if stored_geometry is None
        else _geometry(stored_geometry, restore(surface.mesh))
    )
    return CompartmentMeshingSource.from_archive_inputs(
        labels,
        item.compartments,
        item.interfaces,
        surface,
        item.interpretation,
        geometry,
        expected_source_id=item.expected_source_id,
        expected_source_revision=item.expected_source_revision,
        expected_scope_ids=item.expected_scope_ids,
    )


def _restore_pwl_domain(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._domain_coverage import PiecewiseLinearDomain

    domain = PiecewiseLinearDomain(
        item.vertices,
        item.facets,
        item.facet_regions,
        item.region_ids,
        source_id=item.source_id,
        region_occurrence_paths=item.region_occurrence_paths,
    )
    if (
        domain.domain_id != item.domain_id
        or domain.source_revision != item.source_revision
    ):
        raise ValueError("Stored piecewise-linear domain changed.")
    return domain


def _restore_meshing_domain_recipe(
    item: MeshingDomainArchiveRecipe, _restore: RestoreContext, /
) -> Any:
    from ...geometry._surface_source_archive import _domain

    return _domain(item)


def _restore_meshing_domain_boundary_source_recipe(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...geometry._domain_boundary import MeshingDomainBoundarySource
    from ...geometry._surface_source_archive import _domain

    domain = _domain(item.domain)
    query = MeshingDomainBoundarySource(
        domain,
        item.patches,
        resolution=item.resolution,
        boundary_occurrences=item.boundary_occurrences,
        boundary_cell_ids=item.boundary_cell_ids,
        boundary_patch_ids=item.boundary_patch_ids,
    )
    if query.source_scope_id != item.expected_source_scope_id:
        raise ValueError("Stored meshing-domain boundary scope changed.")
    query.require_current()
    return query


def _restore_surface_source_root_atlas(item: Any, restore: RestoreContext, /) -> Any:
    from ...discretization._cell_mesh import CellMesh
    from ...geometry._surface_source_archive import _geometry
    from ...geometry._surface_source_support import SurfaceSourceRootAtlas

    atlas_domain = restore(item.domain)
    atlas_mesh = CellMesh.from_stored_fields(restore_row_record_recipes(item.mesh))
    atlas_geometry = _geometry(restore_row_record_recipes(item.geometry), atlas_mesh)
    atlas = SurfaceSourceRootAtlas(
        atlas_domain,
        atlas_mesh,
        atlas_geometry,
        item.root_parameters,
        item.root_patches,
        item.coordinate_contract,
        root_source_cell_ids=item.root_source_cell_ids,
        root_parameter_bounds=item.root_parameter_bounds,
    )
    if (
        atlas.atlas_id != item.atlas_id
        or atlas.root_cell_ids != item.root_cell_ids
        or (atlas.source_id, atlas.source_revision)
        != (item.source_id, item.source_revision)
    ):
        raise ValueError("Stored surface root atlas does not reproduce.")
    return atlas


def _restore_prepared_surface_source_support_recipe(
    item: PreparedSurfaceSourceSupportArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry._surface_source_support import PreparedSurfaceSourceSupport

    domain = restore(item.domain)
    root_query = restore(item.root_boundary_source)
    original = restore(item.original)
    support = PreparedSurfaceSourceSupport(
        domain, original, item.root_parameters, root_query
    )
    if support.support_id != item.expected_support_id:
        raise ValueError("Stored surface source support does not reproduce.")
    return support


def _restore_surface_native_restriction_boundary_source_recipe(
    item: SurfaceNativeRestrictionBoundarySourceArchiveRecipe,
    restore: RestoreContext,
    /,
) -> Any:
    from ...discretization._cell_mesh import CellMesh
    from ...geometry._surface_source_archive import _geometry
    from ...geometry._surface_source_support import (
        SurfaceNativeRestrictionBoundarySource,
    )

    root = restore(item.root)
    support = restore(item.support)
    mesh = CellMesh.from_stored_fields(restore_row_record_recipes(item.mesh))
    geometry = _geometry(restore_row_record_recipes(item.geometry), mesh)
    query = SurfaceNativeRestrictionBoundarySource(root, support, mesh, geometry)
    if (query.source_id, query.source_revision, query.source_scope_id) != (
        item.source_id,
        item.source_revision,
        item.source_scope_id,
    ):
        raise ValueError("Stored surface restriction source does not reproduce.")
    return query


def _restore_native_plc_source_recipe(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._surface_source_archive import _mapped_reference
    from ..providers._native_sources import NativePlcSource

    if item.fidelity_source is not None:
        return restore.restore_container(item)
    mapped = None if item.mapped_domain is None else _mapped_reference(item.mapped_domain)
    source = NativePlcSource(
        restore(item.complex),
        item.source_id,
        item.source_revision,
        mapped_domain=mapped,
        maximum_deviation=item.maximum_deviation,
        plc_vertex_root_global_ids=item.plc_vertex_root_global_ids,
    )
    if source.binding_id != item.expected_binding_id:
        raise ValueError("Stored native PLC source identity changed.")
    if mapped is not None:
        source.validate_restored()
    return source


def _restore_native_mapped_hex_source_recipe(
    item: Any, restore: RestoreContext, /
) -> Any:
    from ...geometry._surface_source_archive import _mapped_reference
    from ..providers._native_sources import NativeMappedHexSource, NativePlcSource

    reference = restore(item.reference)
    if type(reference) is not NativePlcSource:
        raise TypeError("Mapped source lost its native PLC reference owner.")
    domain = _mapped_reference(item.domain)
    source = NativeMappedHexSource(
        reference,
        domain,
        plc_vertex_root_global_ids=item.plc_vertex_root_global_ids,
    )
    if (
        source.source_id != item.expected_source_id
        or source.source_revision != item.expected_source_revision
        or source.binding_id != item.expected_binding_id
        or source.root_relation.relation_id != item.expected_relation_id
    ):
        raise ValueError("Mapped source differs from its retained root authority.")
    source.validate_restored()
    return source


def _restore_mapped_reference_boundary_source_recipe(
    item: MappedReferenceBoundarySourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry._mapped_reference_boundary import (
        MappedPlcRootAuthority,
        MappedReferenceBoundarySource,
    )

    authority = restore(item.authority)
    if not isinstance(authority, MappedPlcRootAuthority):
        raise TypeError("Mapped query lost its native root authority.")
    query = MappedReferenceBoundarySource(
        authority,
        face_scope_keys=item.face_scope_keys,
        edge_scope_keys=item.edge_scope_keys,
    )
    if query.source_query_id != item.expected_source_query_id:
        raise ValueError("Mapped query differs from its retained source scope.")
    query.require_current()
    return query


def _restore_affine_plc_boundary_source_recipe(
    item: Any, restore: RestoreContext, /
) -> Any:
    from ...geometry._affine_plc_boundary import AffinePlcBoundarySource

    query = AffinePlcBoundarySource(
        restore(item.owner), restore(item.domain), item.facet_rows
    )
    if query.source_query_id != item.expected_source_query_id:
        raise ValueError("Stored affine PLC boundary query changed.")
    return query


def _restore_plc_source_point_witness(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._planar_coverage import PlcSourcePointWitness

    witness = PlcSourcePointWitness(
        item.vertex_global_ids,
        item.vertex_kinds,
        item.vertex_entities,
        item.vertex_parameters,
        segments=item.segments,
        faces=item.faces,
        face_groups=item.face_groups,
        face_planes=item.face_planes,
        face_plane_tolerances=item.face_plane_tolerances,
        domain_face_rows=item.domain_face_rows,
        domain_id=item.domain_id,
        vertex_deviations=item.vertex_deviations,
    )
    if witness.witness_id != item.witness_id:
        raise ValueError("Stored PLC source-point witness identity changed.")
    return witness


def _restore_affine_plc_domain_recipe(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._affine_plc_domain import AffinePlcDomain
    from ...geometry._compartments import CompartmentMeshingSource
    from ...geometry._domain_coverage import PiecewiseLinearDomain

    reference = item.reference_domain
    if type(reference) is not PiecewiseLinearDomain:
        raise TypeError("Affine PLC source lost its reference domain.")
    domain = PiecewiseLinearDomain(
        reference.vertices,
        reference.facets,
        reference.facet_regions,
        reference.region_ids,
        source_id=reference.source_id,
        region_occurrence_paths=reference.region_occurrence_paths,
    )
    if (
        domain.domain_id != reference.domain_id
        or domain.source_revision != reference.source_revision
    ):
        raise ValueError("Stored affine PLC reference domain changed.")
    authority = None if item.authority is None else restore(item.authority)
    if authority is not None and type(authority) is not CompartmentMeshingSource:
        raise TypeError("Affine PLC authority must be a replayed categorical source.")
    affine = AffinePlcDomain(
        domain,
        item.matrix,
        item.offset,
        source_revision=item.source_revision,
        authority=authority,
    )
    if affine.domain_id != item.expected_domain_id:
        raise ValueError("Stored affine PLC map identity changed.")
    return affine


def _restore_affine_plc_geometry_source_recipe(
    item: AffinePlcGeometrySourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry._affine_plc_geometry import AffinePlcGeometrySource

    geometry_source = AffinePlcGeometrySource(
        restore(item.domain),
        restore(item.reference_mesh),
        witness=restore(item.witness),
    )
    if (
        geometry_source.source_id != item.expected_source_id
        or geometry_source.source_revision != item.expected_source_revision
        or geometry_source.source_map_id != item.expected_source_map_id
    ):
        raise ValueError("Stored affine PLC geometry source changed.")
    geometry_source.source_coordinates()
    return geometry_source


def _restore_segment_chart_curve(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._curve_boundary import SegmentChartCurve

    curve = SegmentChartCurve(item.start, item.end, item.first, item.last)
    if (
        curve.origin_exact != item.origin_exact
        or curve.direction_exact != item.direction_exact
    ):
        raise ValueError("Stored segment chart exact coefficients changed.")
    return curve


def _restore_parametric_curve_boundary_source_recipe(
    item: ParametricCurveBoundarySourceArchiveRecipe, restore: RestoreContext, /
) -> Any:
    from ...geometry._curve_boundary import (
        ParametricCurveBoundarySource,
        SegmentChartCurve,
    )
    from ...interchange._cad_archive import _reconstruct_brep_graph

    curves = tuple(
        restore(curve)
        if type(curve) is SegmentChartCurve
        else _reconstruct_brep_graph(curve)
        for curve in item.curves
    )
    query = ParametricCurveBoundarySource(
        curves,
        item.parameter_ranges,
        source_id=item.source_id,
        source_revision=item.source_revision,
        curve_entity_ids=item.curve_entity_ids,
        occurrence_paths=item.occurrence_paths,
        chart_ids=item.chart_ids,
        endpoint_source_keys=item.endpoint_source_keys,
        endpoint_point_bounds=item.endpoint_point_bounds,
        endpoint_parameter_bounds=item.endpoint_parameter_bounds,
    )
    if query.query_id != item.expected_query_id:
        raise ValueError("Stored source curve query does not reproduce.")
    query.require_current()
    return query


def _restore_native_planar_source_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    import numpy as np

    from ...geometry.simplicial._regions import PlanarMeshRegion, SegmentMesh
    from ..providers._native_sources import NativePlanarSource

    edges = np.asarray(item.edges)
    offsets = np.asarray(item.loop_offsets)
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or offsets.ndim != 1
        or offsets.dtype.kind not in "iu"
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(edges)
        or np.any(np.diff(offsets) < 3)
    ):
        raise ValueError("Stored planar source loops are malformed.")
    loops = tuple(
        tuple(int(index) for index in edges[int(a) : int(b), 0])
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    )
    region = PlanarMeshRegion(item.vertices, loops, feature_id=item.source_id)
    if not np.array_equal(np.asarray(region.edges), edges) or not np.array_equal(
        np.asarray(region.loop_offsets), offsets
    ):
        raise ValueError("Stored planar source edges do not form their declared loops.")
    embedded_inputs = (
        item.embedded_vertices,
        item.embedded_edges,
        item.embedded_source_id,
        item.embedded_vertex_entity_ids,
        item.embedded_edge_entity_ids,
    )
    if all(value is None for value in embedded_inputs):
        embedded = None
    elif any(value is None for value in embedded_inputs):
        raise ValueError("Stored embedded source strata are incomplete.")
    else:
        embedded = SegmentMesh(
            item.embedded_vertices,
            item.embedded_edges,
            source_id=item.embedded_source_id,
        )
    source = NativePlanarSource(
        region,
        item.declared_source_revision,
        embedded=embedded,
        region_scope_entity_ids=item.region_scope_entity_ids,
        vertex_entity_ids=item.vertex_entity_ids,
        edge_entity_ids=item.edge_entity_ids,
        embedded_vertex_entity_ids=item.embedded_vertex_entity_ids,
        embedded_edge_entity_ids=item.embedded_edge_entity_ids,
    )
    if source.binding_id != item.expected_binding_id:
        raise ValueError("Stored planar source binding does not reproduce.")
    return source


def _restore_brep_model(item: Any, _restore: RestoreContext, /) -> Any:
    from ...interchange._cad_archive import _reconstruct_brep_graph

    return _reconstruct_brep_graph(item)


def _restore_surface_source_charts_recipe(
    item: SurfaceSourceChartsArchiveRecipe, _restore: RestoreContext, /
) -> Any:
    from ...geometry._surface_source_archive import restore_surface_source_charts

    return restore_surface_source_charts(item)


def _restore_plc_recipe(
    item: PiecewiseLinearComplexArchiveRecipe, restore: RestoreContext, /
) -> Any:
    return _restore_plc(item.decode(), restore)


def _restore_plc(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._surface_source_archive import restore_surface_source_charts
    from ...geometry._surface_source_support import SurfaceSourceCharts
    from .._plc_source import PiecewiseLinearComplex

    stored_charts = item.cad_source_charts
    if stored_charts is None:
        return PiecewiseLinearComplex.from_stored_fields(item)
    if type(stored_charts) is SurfaceSourceChartsArchiveRecipe:
        charts = restore_surface_source_charts(stored_charts)
    elif type(stored_charts) is SurfaceSourceCharts:
        stored_charts.require_current()
        charts = stored_charts
    else:
        raise TypeError("Stored CAD PLC requires canonical source charts.")
    if (
        item.cad_embedding is None
        or item.cad_fidelity is None
        or item.cad_fidelity_tolerance is None
    ):
        raise ValueError("Stored CAD PLC is missing independent surface proofs.")
    return PiecewiseLinearComplex.from_stored_fields(item, cad_source_charts=charts)


def _reject_cad_partition_component(_item: Any, _restore: RestoreContext, /) -> NoReturn:
    raise ValueError("CAD partition components require an owning partition replay.")


def _restore_association_graph_value(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._cad_revision import _restore_association_graph

    if not restore.in_composition:
        raise ValueError("CAD association graph requires an owning partition replay.")
    graph = _restore_association_graph(item)
    restore.pending_graphs.append(graph)
    return graph


def _restore_cad_selection_set(item: Any, restore: RestoreContext, /) -> Any:
    from ...geometry._cad_revision import _restore_cad_selection

    if not restore.in_composition:
        raise ValueError("CAD selection requires an owning partition replay.")
    selection = _restore_cad_selection(item)
    restore.pending_selections.append(selection)
    return selection


def _restore_brep_partition_result_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    from ...geometry._cad_revision import _restore_association_graph
    from ...geometry.brep._constructors import BRepTessellationPolicy
    from ...geometry.brep._model import BRepEntityId
    from ...geometry.brep._partition import (
        BRepPartitionPatch,
        BRepPartitionRegion,
        BRepPartitionReport,
        BRepPartitionResult,
        cad_revision_from_brep_model,
        partition_brep,
    )
    from ...geometry.brep._planar import partition_planar, PlanarPartitionPlan
    from ...interchange._cad_archive import _reconstruct_brep_graph

    plan = _restore_partition_plan(item.plan)
    if not _same_restore_content(model_archive_projection(plan), item.plan):
        raise ValueError("Stored partition plan differs from its constructors.")
    policy = item.tessellation_policy
    if policy is not None:
        if type(policy) is not BRepTessellationPolicy:
            raise TypeError("Invalid partition tessellation policy.")
        policy = BRepTessellationPolicy(
            linear_deflection=policy.linear_deflection,
            angular_deflection=policy.angular_deflection,
            trim_samples_per_edge=policy.trim_samples_per_edge,
        )
        if not _same_restore_content(policy, item.tessellation_policy):
            raise ValueError("Stored tessellation policy differs from its constructor.")
    replay = (
        partition_planar(plan, tessellation=policy)
        if type(plan) is PlanarPartitionPlan
        else partition_brep(plan, tessellation=policy)
    )
    model = _reconstruct_brep_graph(item.model)
    graph = _restore_association_graph(item.association_graph)
    if (
        cad_revision_from_brep_model(model) != graph.target_revision
        or item.revision != graph.target_revision
    ):
        raise ValueError("Partition history target differs from its restored B-Rep.")

    def entity(value: BRepEntityId) -> BRepEntityId:
        return BRepEntityId(
            value.source_id,
            value.source_revision,
            value.kind,
            value.index,
            value.occurrence_path,
        )

    regions = tuple(
        BRepPartitionRegion(
            value.name,
            tuple(entity(x) for x in value.entity_ids),
            value.topological_dimension,
        )
        for value in item.regions
    )
    patches = tuple(
        BRepPartitionPatch(
            value.name,
            tuple(entity(x) for x in value.entity_ids),
            value.adjacent_region_ids,
            value.topological_dimension,
        )
        for value in item.patches
    )
    report = BRepPartitionReport(
        **{
            field.name: getattr(item.report, field.name)
            for field in dataclasses.fields(BRepPartitionReport)
            if field.init
        }
    )
    operand_graphs = tuple(
        (name, _restore_association_graph(value))
        for name, value in item.operand_association_graphs
    )
    if (
        not _same_restore_content(model, replay.model)
        or not _same_restore_content(graph, replay.association_graph)
        or not _same_restore_content(operand_graphs, replay.operand_association_graphs)
        or not _same_restore_content(regions, replay.regions)
        or not _same_restore_content(patches, replay.patches)
        or not _same_restore_content(report, replay.report)
        or item.revision != replay.revision
    ):
        raise ValueError("Stored partition declarations differ from operation replay.")
    rebuilt = BRepPartitionResult(
        model,
        graph.target_revision,
        graph,
        regions,
        patches,
        report,
        plan,
        item.topological_dimension,
        operand_association_graphs=operand_graphs,
        tessellation_policy=policy,
    )
    if model_structure_recipe(rebuilt) != model_structure_recipe(item):
        raise ValueError("Stored partition result changed during reconstruction.")
    return rebuilt


def _restore_curved_overlap_integration_policy(
    item: Any, _restore: RestoreContext, /
) -> Any:
    from ...geometry._common_root_volume_overlap import CurvedOverlapIntegrationPolicy

    return CurvedOverlapIntegrationPolicy(
        relative_tolerance=item.relative_tolerance,
        absolute_tolerance=item.absolute_tolerance,
    )


def _register_core_geometry_archive_types() -> None:
    from ..._differentiation import (
        DerivativeContract,
        DerivativeRegularity,
        DerivativeRoute,
        DerivativeSurface,
        GradientLevel,
        SurfaceDerivative,
    )
    from ..._geometry_predicates import PredicateMode
    from ..._identity import SemanticProvenance
    from ..._physical import SpatialCoordinateContract
    from ...geometry._atlas import BoundaryAtlas, BoundaryFrame
    from ...geometry._compartments import (
        CompartmentDefinition,
        CompartmentInterfaceDefinition,
    )
    from ...geometry._contracts import CompiledGeometry, GeometryTolerance
    from ...geometry._curve_boundary import (
        ParametricCurveBoundarySource,
        SegmentChartCurve,
    )
    from ...geometry._domain_boundary import MeshingDomainBoundarySource
    from ...geometry._domain_certification import DomainCoverageCertificate
    from ...geometry._domain_coverage import PiecewiseLinearDomain
    from ...geometry._mapped_reference_domain import MappedReferenceDomain
    from ...geometry._meshing_domain import (
        _PlacedSurfacePatch,
        DomainCurveMap,
        MeshingDomain,
        MeshingDomainCurve,
        MeshingDomainRegion,
        MeshingSurfacePatch,
        PatchCurveUse,
        PatchPoleUse,
    )
    from ...geometry._piecewise_linear_boundary import PiecewiseLinearDomainBoundaryOwner
    from ...geometry._planar_coverage import FacetOverlap, PlcSourcePointWitness
    from ...geometry._planar_embedding import PlanarEmbedding
    from ...geometry._source_boundary_records import (
        SourceBoundaryChartCover,
        SourceBoundaryChartWitness,
        SourceBoundaryDistance,
        SourceBoundaryDistanceWitness,
        SourceBoundaryFaceImageWitness,
        SourceBoundaryImagePullback,
        SourceBoundaryPointWitness,
        SourceBoundarySamples,
        SurfaceEnvelopeDistanceWitness,
    )
    from ...geometry._source_fidelity_certificate import SourceFidelityCertificate
    from ...units._dimension import DimensionSignature
    from ...units._unit import UnitDefinition

    _register_artifact_types(
        (
            ("phydrax.geometry", CompartmentDefinition),
            ("phydrax.geometry", CompartmentInterfaceDefinition),
            ("phydrax", DerivativeContract),
            ("phydrax", DerivativeRegularity),
            ("phydrax", DerivativeRoute),
            ("phydrax", DerivativeSurface),
            ("phydrax", GradientLevel),
            ("phydrax", SurfaceDerivative),
            ("phydrax", SemanticProvenance),
            ("phydrax", SpatialCoordinateContract),
            ("phydrax", PredicateMode),
            ("phydrax.units", DimensionSignature),
            ("phydrax.units", UnitDefinition),
            ("phydrax.geometry", CompiledGeometry),
            ("phydrax.geometry", GeometryTolerance),
            ("phydrax.geometry", BoundaryAtlas),
            ("phydrax.geometry", BoundaryFrame),
            ("phydrax.geometry", DomainCurveMap),
            ("phydrax.geometry", MeshingDomain),
            ("phydrax.geometry", MeshingDomainBoundarySource),
            ("phydrax.geometry", MeshingDomainCurve),
            ("phydrax.geometry", MeshingDomainRegion),
            ("phydrax.geometry", MeshingSurfacePatch),
            ("phydrax.geometry.internal", _PlacedSurfacePatch),
            ("phydrax.geometry", MappedReferenceDomain),
            ("phydrax.geometry", ParametricCurveBoundarySource),
            ("phydrax.geometry", SegmentChartCurve),
            ("phydrax.geometry", PatchCurveUse),
            ("phydrax.geometry", PatchPoleUse),
            ("phydrax.geometry", PiecewiseLinearDomain),
            ("phydrax.geometry", PiecewiseLinearDomainBoundaryOwner),
            ("phydrax.geometry", SourceBoundaryChartCover),
            ("phydrax.geometry", SourceBoundaryChartWitness),
            ("phydrax.geometry", SourceBoundaryFaceImageWitness),
            ("phydrax.geometry", SourceBoundaryImagePullback),
            ("phydrax.geometry", SourceBoundaryDistance),
            ("phydrax.geometry", SourceBoundaryPointWitness),
            ("phydrax.geometry", SourceBoundarySamples),
            ("phydrax.geometry", SourceFidelityCertificate),
            ("phydrax.geometry", SourceBoundaryDistanceWitness),
            ("phydrax.geometry", SurfaceEnvelopeDistanceWitness),
            ("phydrax.geometry", DomainCoverageCertificate),
            ("phydrax.geometry", FacetOverlap),
            ("phydrax.geometry", PlcSourcePointWitness),
            ("phydrax.geometry", PlanarEmbedding),
        )
    )


def _register_embedding_and_material_archive_types() -> None:
    from ...geometry._common_root_volume_overlap import (
        CommonRootVolumeWitness,
        CurvedOverlapIntegrationEvidence,
        CurvedOverlapIntegrationPolicy,
        MaterialReferenceVolumeOverlap,
        MaterialReferenceVolumeWitness,
        NestedGeometryOverlapEvidence,
    )
    from ...geometry._embedding_state import (
        EmbeddingCounts,
        MeshCertificateFinding,
        MeshEmbeddingWitness,
        MeshEmbeddingWitnessArchiveRecipe,
        PeriodicAffineTorusDegreeEvidence,
        PeriodicMappedTorusDegreeEvidence,
        PeriodicRestrictionPartitionEvidence,
    )
    from ...geometry._global_embedding import GlobalEmbeddingCertificate
    from ...geometry._mesh_certificates import MeshCertificateBinding
    from ...geometry._nested_restriction_embedding import (
        NestedRestrictionEmbeddingEvidence,
        NestedRestrictionPremise,
    )
    from ...geometry._periodic_mapped_restriction import (
        PeriodicMappedRestrictionEvidence,
    )
    from ...geometry._periodic_restriction import PeriodicRestrictionPremise
    from ...geometry._sphere_material_atlas import (
        _SphereMaterialFidelityBinding,
        SphereMaterialCellAtlas,
        SphereMaterialFidelityCertificate,
    )
    from ...geometry._supermesh import (
        CommonRefinementCoverage,
        CommonRefinementEvidence,
        CommonRefinementPolicy,
        CommonRefinementStatus,
        PreparedCommonRefinement,
    )
    from ...geometry._surface_source_support import (
        _SplineSurfaceCoordinateMap,
        PreparedSurfaceSourceSupport,
        SurfaceNativeRestrictionBoundarySource,
        SurfaceSourceCharts,
        SurfaceSourceRootAtlas,
    )
    from ...geometry._volume_material_deformation import (
        MaterialReferenceDeclaration,
        MaterialReferencePolicy,
        VolumeMaterialDeformation,
    )
    from ...geometry._volume_material_map import (
        EulerianVolumeOverlapChain,
        EulerianVolumeOverlapMap,
        MaterialMapActionEvidence,
        MaterialSourceMapCapability,
        VolumeMaterialChain,
        VolumeMaterialMap,
    )

    _register_artifact_types(
        (
            ("phydrax.geometry", SurfaceSourceCharts),
            ("phydrax.geometry", SphereMaterialCellAtlas),
            ("phydrax.geometry", SphereMaterialFidelityCertificate),
            ("phydrax.geometry.internal", _SphereMaterialFidelityBinding),
            ("phydrax.geometry", PreparedSurfaceSourceSupport),
            ("phydrax.geometry", SurfaceSourceRootAtlas),
            ("phydrax.geometry.internal", SurfaceNativeRestrictionBoundarySource),
            ("phydrax.geometry.internal", _SplineSurfaceCoordinateMap),
            ("phydrax.geometry", CommonRefinementCoverage),
            ("phydrax.geometry", CommonRefinementEvidence),
            ("phydrax.geometry", CommonRefinementPolicy),
            ("phydrax.geometry", CommonRefinementStatus),
            ("phydrax.geometry", CommonRootVolumeWitness),
            ("phydrax.geometry", CurvedOverlapIntegrationEvidence),
            ("phydrax.geometry", CurvedOverlapIntegrationPolicy),
            ("phydrax.geometry", NestedGeometryOverlapEvidence),
            ("phydrax.geometry", EmbeddingCounts),
            ("phydrax.geometry._embedding_state", PeriodicAffineTorusDegreeEvidence),
            ("phydrax.geometry._embedding_state", PeriodicMappedTorusDegreeEvidence),
            ("phydrax.geometry._embedding_state", PeriodicRestrictionPartitionEvidence),
            ("phydrax.geometry._periodic_restriction", PeriodicRestrictionPremise),
            (
                "phydrax.geometry._periodic_mapped_restriction",
                PeriodicMappedRestrictionEvidence,
            ),
            ("phydrax.geometry", GlobalEmbeddingCertificate),
            ("phydrax.geometry", NestedRestrictionEmbeddingEvidence),
            ("phydrax.geometry", NestedRestrictionPremise),
            ("phydrax.geometry", MaterialMapActionEvidence),
            ("phydrax.geometry", MaterialReferenceDeclaration),
            ("phydrax.geometry", MaterialReferencePolicy),
            ("phydrax.geometry", MaterialReferenceVolumeWitness),
            ("phydrax.geometry", MaterialReferenceVolumeOverlap),
            ("phydrax.geometry", MaterialSourceMapCapability),
            ("phydrax.geometry", MeshCertificateBinding),
            ("phydrax.geometry", MeshCertificateFinding),
            ("phydrax.geometry", MeshEmbeddingWitness),
            ("phydrax.geometry", MeshEmbeddingWitnessArchiveRecipe),
            ("phydrax.geometry", PreparedCommonRefinement),
            ("phydrax.geometry", EulerianVolumeOverlapChain),
            ("phydrax.geometry", EulerianVolumeOverlapMap),
            ("phydrax.geometry", VolumeMaterialChain),
            ("phydrax.geometry", VolumeMaterialMap),
            ("phydrax.geometry", VolumeMaterialDeformation),
        )
    )


def _register_cad_implicit_surface_archive_types() -> None:
    from ...geometry._cad_revision import (
        AssociationCoverageEvidence,
        AssociationGraph,
        CADOccurrence,
        CADRevision,
        CADSelectionSet,
        CADSelector,
        OccurrenceCorrespondence,
        OccurrenceCorrespondenceTransaction,
    )
    from ...geometry.analytic._expressions import _UnionKernel
    from ...geometry.analytic._extended import _TorusKernel
    from ...geometry.analytic._primitives import _BallKernel
    from ...geometry.brep._constructors import BRepTessellationPolicy
    from ...geometry.brep._partition import (
        BRepPartitionPatch,
        BRepPartitionRegion,
        BRepPartitionReport,
        BRepPartitionResult,
        BRepPartitionResultArchiveRecipe,
    )
    from ...geometry.brep._projection_contracts import (
        BRepProjectionPolicy,
        BRepProjectionResult,
    )
    from ...geometry.design._continuation import SketchContinuationReferenceArchiveRecipe
    from ...geometry.design._reduced import (
        _SketchDistanceRigidityWitness,
        _SketchDistanceTriangleWitness,
    )
    from ...geometry.design._schema import (
        DesignState,
        ParameterBinding,
        ParameterId,
        ParameterSchema,
        ParameterSpec,
    )
    from ...geometry.design._sketch_certificate import (
        LineCircleConstruction,
        TwoCircleConstruction,
    )
    from ...geometry.implicit._adaptive_discovery import (
        AdaptiveImplicitSurfaceArchiveRecipe,
    )
    from ...geometry.implicit._chart_restriction import (
        ImplicitChartPremise,
        ImplicitChartRestrictionEvidence,
        ImplicitChartRows,
    )
    from ...geometry.implicit._policy import AdaptiveImplicitSurfacePolicy
    from ...geometry.implicit._tubular_projection_coverage import (
        TubularProjectionBoundaryWitness,
        TubularProjectionCoverageTransportWitness,
    )
    from ...geometry.multiregion_surface._contracts import (
        MultiRegionSurfaceCapacityEvidence,
        MultiRegionSurfaceCapacityPlan,
        MultiRegionSurfaceCounts,
        MultiRegionSurfaceEvidence,
        MultiRegionSurfaceStatus,
    )
    from ...geometry.multiregion_surface._topology import MultiRegionSurfaceTopology
    from ...geometry.reconstruction._boundary import (
        _TriangleBVHNode,
        ReconstructedTriangleBoundarySource,
    )
    from ...geometry.reconstruction._core import (
        _ReconstructedTrianglePatch,
        ReconstructedGeometrySourceArchiveRecipe,
        ReconstructionReport,
    )
    from ...geometry.reconstruction._envelope import SurfaceEnvelopeReproduction
    from ...geometry.reconstruction._normals import NormalEstimationEvidence
    from ...geometry.reconstruction._poisson import (
        PoissonSolveEvidence,
        SampledSurfaceDeviation,
    )
    from ...geometry.reconstruction._robustness import (
        ComponentFitEvidence,
        OutlierRemovalEvidence,
        SamplingCoverageEvidence,
        ThinFeatureEvidence,
    )
    from ...geometry.reconstruction._sheet import AuthoredTriangleSheetArchiveRecipe
    from ...geometry.simplicial._regions import MeshRegion, PlanarMeshRegion
    from ...geometry.surface._contracts import (
        SurfaceInterface,
        SurfaceMetadata,
        SurfaceMetadataArchiveRecipe,
        SurfaceOrientationRepair,
        SurfaceSelection,
    )
    from ...geometry.surface._model import SurfaceModel

    _register_artifact_types(
        (
            ("phydrax.geometry.design", DesignState),
            ("phydrax.geometry.design", ParameterBinding),
            ("phydrax.geometry.design", ParameterId),
            ("phydrax.geometry.design", ParameterSchema),
            ("phydrax.geometry.design", ParameterSpec),
            ("phydrax.geometry.design", SketchContinuationReferenceArchiveRecipe),
            ("phydrax.geometry.design", TwoCircleConstruction),
            ("phydrax.geometry.design", LineCircleConstruction),
            ("phydrax.geometry.design", _SketchDistanceRigidityWitness),
            ("phydrax.geometry.design", _SketchDistanceTriangleWitness),
            ("phydrax.geometry.analytic.internal", _BallKernel),
            ("phydrax.geometry.analytic.internal", _TorusKernel),
            ("phydrax.geometry.analytic.internal", _UnionKernel),
            ("phydrax.geometry.implicit", AdaptiveImplicitSurfaceArchiveRecipe),
            ("phydrax.geometry.implicit", AdaptiveImplicitSurfacePolicy),
            ("phydrax.geometry.implicit", ImplicitChartPremise),
            ("phydrax.geometry.implicit", ImplicitChartRestrictionEvidence),
            ("phydrax.geometry.implicit", ImplicitChartRows),
            ("phydrax.geometry.implicit", TubularProjectionBoundaryWitness),
            ("phydrax.geometry.implicit", TubularProjectionCoverageTransportWitness),
            ("phydrax.geometry.reconstruction", ReconstructionReport),
            ("phydrax.geometry.reconstruction", ReconstructedGeometrySourceArchiveRecipe),
            ("phydrax.geometry.reconstruction", AuthoredTriangleSheetArchiveRecipe),
            ("phydrax.geometry.reconstruction.internal", _ReconstructedTrianglePatch),
            ("phydrax.geometry.reconstruction.internal", SurfaceEnvelopeReproduction),
            ("phydrax.geometry.reconstruction.internal", _TriangleBVHNode),
            ("phydrax.geometry.reconstruction", NormalEstimationEvidence),
            ("phydrax.geometry.reconstruction", PoissonSolveEvidence),
            ("phydrax.geometry.reconstruction", SampledSurfaceDeviation),
            ("phydrax.geometry.reconstruction", OutlierRemovalEvidence),
            ("phydrax.geometry.reconstruction", SamplingCoverageEvidence),
            ("phydrax.geometry.reconstruction", ThinFeatureEvidence),
            ("phydrax.geometry.reconstruction", ComponentFitEvidence),
            ("phydrax.geometry.reconstruction", ReconstructedTriangleBoundarySource),
            ("phydrax.geometry", AssociationCoverageEvidence),
            ("phydrax.geometry", AssociationGraph),
            ("phydrax.geometry", CADOccurrence),
            ("phydrax.geometry", CADRevision),
            ("phydrax.geometry", CADSelectionSet),
            ("phydrax.geometry", CADSelector),
            ("phydrax.geometry", OccurrenceCorrespondence),
            ("phydrax.geometry", OccurrenceCorrespondenceTransaction),
            ("phydrax.geometry.brep", BRepTessellationPolicy),
            ("phydrax.geometry.brep", BRepPartitionPatch),
            ("phydrax.geometry.brep", BRepPartitionRegion),
            ("phydrax.geometry.brep", BRepPartitionReport),
            ("phydrax.geometry.brep", BRepPartitionResult),
            ("phydrax.geometry.brep", BRepPartitionResultArchiveRecipe),
            ("phydrax.geometry.brep", BRepProjectionResult),
            ("phydrax.geometry.brep", BRepProjectionPolicy),
            ("phydrax.geometry", MultiRegionSurfaceCapacityEvidence),
            ("phydrax.geometry", MultiRegionSurfaceCapacityPlan),
            ("phydrax.geometry", MultiRegionSurfaceCounts),
            ("phydrax.geometry", MultiRegionSurfaceEvidence),
            ("phydrax.geometry", MultiRegionSurfaceStatus),
            ("phydrax.geometry", MultiRegionSurfaceTopology),
            ("phydrax.geometry.simplicial", PlanarMeshRegion),
            ("phydrax.geometry.simplicial", MeshRegion),
            ("phydrax.geometry.surface", SurfaceInterface),
            ("phydrax.geometry.surface", SurfaceMetadata),
            ("phydrax.geometry.surface", SurfaceMetadataArchiveRecipe),
            ("phydrax.geometry.surface", SurfaceModel),
            ("phydrax.geometry.surface", SurfaceOrientationRepair),
            ("phydrax.geometry.surface", SurfaceSelection),
        )
    )


def _register_imaging_and_recipe_archive_types() -> None:
    from ...imaging._asset import ImageFieldSpec
    from ...imaging._core import (
        DeidentificationEvidence,
        ImageAxisConvention,
        ImageIndexAffine,
        LabelDefinition,
        LabelOntology,
        VoxelReference,
    )
    from ...measurement._asset import (
        AcquisitionIdentity,
        DataOrigin,
        DataStage,
        DerivationRecord,
    )
    from ...measurement._field import (
        IndependentStandardUncertainty,
        QualityFlag,
        SamplingSemantics,
        SpatialSamplingKind,
    )
    from ...measurement._quantity import QuantitySpec, ValueKind, ValueLayout
    from ...measurement._time import TemporalSampling, TemporalSamplingKind
    from ...qualification._reference import ReferenceArtifactManifest

    _register_artifact_types(
        (
            ("phydrax.imaging", ImageFieldSpec),
            ("phydrax.imaging", DeidentificationEvidence),
            ("phydrax.imaging", ImageAxisConvention),
            ("phydrax.imaging", ImageIndexAffine),
            ("phydrax.imaging", LabelDefinition),
            ("phydrax.imaging", LabelOntology),
            ("phydrax.imaging", VoxelReference),
            ("phydrax.measurement", AcquisitionIdentity),
            ("phydrax.measurement", DataOrigin),
            ("phydrax.measurement", DataStage),
            ("phydrax.measurement", DerivationRecord),
            ("phydrax.measurement", IndependentStandardUncertainty),
            ("phydrax.measurement", QualityFlag),
            ("phydrax.measurement", SamplingSemantics),
            ("phydrax.measurement", SpatialSamplingKind),
            ("phydrax.measurement", QuantitySpec),
            ("phydrax.measurement", ValueKind),
            ("phydrax.measurement", ValueLayout),
            ("phydrax.measurement", TemporalSampling),
            ("phydrax.measurement", TemporalSamplingKind),
            ("phydrax.qualification", ReferenceArtifactManifest),
            ("phydrax.model.archive", AdaptiveImplicitBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", AffinePlcBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", AffinePlcDomainArchiveRecipe),
            ("phydrax.model.archive", AffinePlcGeometrySourceArchiveRecipe),
            ("phydrax.model.archive", LabelVolumeArchiveRecipe),
            ("phydrax.model.archive", CompartmentMeshingSourceArchiveRecipe),
            ("phydrax.model.archive", ImageFieldSpecArchiveRecipe),
            ("phydrax.model.archive", ImageIndexAffineArchiveRecipe),
            ("phydrax.model.archive", ImageQualityFlagArchiveRecipe),
            ("phydrax.model.archive", ImageUncertaintyArchiveRecipe),
            ("phydrax.model.archive", MeshingDomainArchiveRecipe),
            ("phydrax.model.archive", MeshingDomainBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", NativeImplicitBoundaryQueryArchiveRecipe),
            ("phydrax.model.archive", NativeImplicitSourceArchiveRecipe),
            ("phydrax.model.archive", AnalyticImplicitProfileArchiveRecipe),
            ("phydrax.model.archive", ParametricCurveBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", ReconstructedTriangleBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", PiecewiseLinearComplexArchiveRecipe),
            ("phydrax.model.archive", SurfaceSourceChartsArchiveRecipe),
            ("phydrax.model.archive", PreparedSurfaceSourceSupportArchiveRecipe),
            (
                "phydrax.model.archive",
                SurfaceNativeRestrictionBoundarySourceArchiveRecipe,
            ),
            ("phydrax.model.archive", SurfaceChartBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", SurfaceSubdivisionBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", SphereMaterialCellAtlasArchiveRecipe),
            ("phydrax.model.archive", PreparedSphereChartDeformationArchiveRecipe),
            ("phydrax.model.archive", SurfaceEnvelopeSourceArchiveRecipe),
            ("phydrax.model.archive", PiecewiseLinearBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", PlcCurveAuthorityArchiveRecipe),
            ("phydrax.model.archive", NativePlcSourceArchiveRecipe),
            ("phydrax.model.archive", NativePlanarSourceArchiveRecipe),
            ("phydrax.model.archive", SourceBoundaryImagePullbackArchiveRecipe),
            ("phydrax.model.archive", SourceBoundaryFaceImageWitnessArchiveRecipe),
            ("phydrax.model.archive", NativeMappedHexSourceArchiveRecipe),
            ("phydrax.model.archive", MappedCoreFacetAuthorityArchiveRecipe),
            ("phydrax.model.archive", MappedReferenceBoundarySourceArchiveRecipe),
            ("phydrax.model.archive", PartitionOperandArchiveRecipe),
            ("phydrax.model.archive", PartitionPlanArchiveRecipe),
            ("phydrax.model.archive", CADGraphArchiveRecipe),
            ("phydrax.model.archive", CADRevisionArchiveRecipe),
            ("phydrax.model.archive", CADTransactionArchiveRecipe),
        )
    )


def register_archive_types() -> None:
    """Register geometry, CAD, implicit, reconstruction, and imaging archive types."""
    _register_core_geometry_archive_types()
    _register_embedding_and_material_archive_types()
    _register_cad_implicit_surface_archive_types()
    _register_imaging_and_recipe_archive_types()


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register geometry, CAD, implicit, reconstruction, and imaging handlers."""
    from ...geometry._cad_revision import (
        AssociationCoverageEvidence,
        AssociationGraph,
        CADOccurrence,
        CADRevision,
        CADSelectionSet,
        CADSelector,
        OccurrenceCorrespondence,
        OccurrenceCorrespondenceTransaction,
    )
    from ...geometry._common_root_volume_overlap import CurvedOverlapIntegrationPolicy
    from ...geometry._curve_boundary import SegmentChartCurve
    from ...geometry._domain_coverage import PiecewiseLinearDomain
    from ...geometry._mapped_reference_domain import MappedReferenceDomain
    from ...geometry._piecewise_linear_boundary import PiecewiseLinearDomainBoundaryOwner
    from ...geometry._planar_coverage import PlcSourcePointWitness
    from ...geometry._source_boundary_records import SurfaceEnvelopeDistanceWitness
    from ...geometry._surface_source_support import SurfaceSourceRootAtlas
    from ...geometry.brep._model import BRepModel
    from ...geometry.brep._partition import (
        BRepPartitionPatch,
        BRepPartitionRegion,
        BRepPartitionReport,
        BRepPartitionResult,
        BRepPartitionResultArchiveRecipe,
    )
    from ...geometry.implicit._adaptive_discovery import (
        AdaptiveImplicitSurfaceArchiveRecipe,
    )
    from ...geometry.reconstruction._core import ReconstructedGeometrySourceArchiveRecipe
    from ...geometry.reconstruction._sheet import AuthoredTriangleSheetArchiveRecipe
    from ...imaging._core import ImageIndexAffine
    from .._plc_source import PiecewiseLinearComplex
    from .._scope import MeshingScopeSide

    register(MappedReferenceDomain, _restore_mapped_reference_domain)
    register(
        AdaptiveImplicitSurfaceArchiveRecipe,
        _restore_adaptive_implicit_surface_recipe,
    )
    register(
        AdaptiveImplicitBoundarySourceArchiveRecipe,
        _restore_adaptive_implicit_boundary_source_recipe,
    )
    register(
        AnalyticImplicitProfileArchiveRecipe,
        _restore_analytic_implicit_profile_recipe,
    )
    register(
        NativeImplicitBoundaryQueryArchiveRecipe,
        _restore_native_implicit_boundary_query_recipe,
    )
    register(NativeImplicitSourceArchiveRecipe, _restore_native_implicit_source_recipe)
    register(SurfaceEnvelopeDistanceWitness, _restore_surface_envelope_distance_witness)
    register(AuthoredTriangleSheetArchiveRecipe, _restore_authored_triangle_sheet_recipe)
    register(
        ReconstructedGeometrySourceArchiveRecipe,
        _restore_reconstructed_geometry_source_recipe,
    )
    register(
        ReconstructedTriangleBoundarySourceArchiveRecipe,
        _restore_reconstructed_triangle_boundary_source_recipe,
    )
    register(SurfaceEnvelopeSourceArchiveRecipe, _restore_surface_envelope_source_recipe)
    register(
        PiecewiseLinearBoundarySourceArchiveRecipe,
        _restore_pwl_boundary_source_recipe,
    )
    register(PlcCurveAuthorityArchiveRecipe, _restore_plc_curve_authority_recipe)
    register(PiecewiseLinearDomainBoundaryOwner, _restore_pwl_domain_boundary_owner)
    register(ImageIndexAffineArchiveRecipe, _restore_image_index_affine_recipe)
    register(ImageFieldSpecArchiveRecipe, _restore_image_field_spec_recipe)
    register(ImageUncertaintyArchiveRecipe, _restore_image_uncertainty_recipe)
    register(ImageQualityFlagArchiveRecipe, _restore_image_quality_flag_recipe)
    register(ImageIndexAffine, _restore_image_index_affine)
    register(LabelVolumeArchiveRecipe, _restore_label_volume_recipe)
    register(
        CompartmentMeshingSourceArchiveRecipe,
        _restore_compartment_meshing_source_recipe,
    )
    register(PiecewiseLinearDomain, _restore_pwl_domain)
    register(MeshingDomainArchiveRecipe, _restore_meshing_domain_recipe)
    register(
        MeshingDomainBoundarySourceArchiveRecipe,
        _restore_meshing_domain_boundary_source_recipe,
    )
    register(SurfaceSourceRootAtlas, _restore_surface_source_root_atlas)
    register(
        PreparedSurfaceSourceSupportArchiveRecipe,
        _restore_prepared_surface_source_support_recipe,
    )
    register(
        SurfaceNativeRestrictionBoundarySourceArchiveRecipe,
        _restore_surface_native_restriction_boundary_source_recipe,
    )
    register(NativePlcSourceArchiveRecipe, _restore_native_plc_source_recipe)
    register(NativeMappedHexSourceArchiveRecipe, _restore_native_mapped_hex_source_recipe)
    register(
        MappedReferenceBoundarySourceArchiveRecipe,
        _restore_mapped_reference_boundary_source_recipe,
    )
    register(
        AffinePlcBoundarySourceArchiveRecipe,
        _restore_affine_plc_boundary_source_recipe,
    )
    register(PlcSourcePointWitness, _restore_plc_source_point_witness)
    register(AffinePlcDomainArchiveRecipe, _restore_affine_plc_domain_recipe)
    register(
        AffinePlcGeometrySourceArchiveRecipe,
        _restore_affine_plc_geometry_source_recipe,
    )
    register(SegmentChartCurve, _restore_segment_chart_curve)
    register(
        ParametricCurveBoundarySourceArchiveRecipe,
        _restore_parametric_curve_boundary_source_recipe,
    )
    register(NativePlanarSourceArchiveRecipe, _restore_native_planar_source_recipe)
    register(BRepModel, _restore_brep_model)
    register(SurfaceSourceChartsArchiveRecipe, _restore_surface_source_charts_recipe)
    register(PiecewiseLinearComplexArchiveRecipe, _restore_plc_recipe)
    register(PiecewiseLinearComplex, _restore_plc)
    for rejected_type in (
        MeshingScopeSide,
        CADOccurrence,
        CADRevision,
        CADSelector,
        OccurrenceCorrespondence,
        OccurrenceCorrespondenceTransaction,
        BRepPartitionPatch,
        BRepPartitionRegion,
        BRepPartitionReport,
        BRepPartitionResult,
        PartitionOperandArchiveRecipe,
        PartitionPlanArchiveRecipe,
        AssociationCoverageEvidence,
    ):
        register(rejected_type, _reject_cad_partition_component)
    register(AssociationGraph, _restore_association_graph_value)
    register(CADSelectionSet, _restore_cad_selection_set)
    register(BRepPartitionResultArchiveRecipe, _restore_brep_partition_result_recipe)
    register(CurvedOverlapIntegrationPolicy, _restore_curved_overlap_integration_policy)
