#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Boundary-layer and layer/core authoring, result, and lifecycle archive codecs."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..._model._structure import (
    LayerCoreAcceptedAdaptationArchiveRecipe,
    LayerCoreAcceptedResultArchiveRecipe,
    LayerCoreFidelitySourceReferenceArchiveRecipe,
    LayerCoreSourceReferenceArchiveRecipe,
    MappedCoreFacetAuthorityArchiveRecipe,
    MappedReferenceBoundarySourceArchiveRecipe,
    MeshingDomainArchiveRecipe,
    MeshingDomainBoundarySourceArchiveRecipe,
    MixedAdaptationPolicyArchiveRecipe,
    model_archive_projection,
    model_archive_root_projection,
    NativeLayerCoreAuthoringArchiveRecipe,
    NativeLayerMappedBoundaryArchiveRecipe,
    NativePlcSourceArchiveRecipe,
    restore_row_record_recipes,
    SurfaceSourceChartsArchiveRecipe,
)
from ._adaptation import mixed_adaptation_policy_recipe, restore_mixed_adaptation_policy
from ._io import _same_model_content
from ._registry import (
    _register_artifact_types,
    _register_model_archive_types,
    restore_model_archive_value,
    RestoreContext,
    TypeRegistrar,
)


def _validate_mapped_layer_authoring_source(
    source: Any, control: Any, policy: Any, /
) -> None:
    from .._layer_core_source_restore import validate_mapped_layer_core_source

    validate_mapped_layer_core_source(source)
    reference = source.reference_source
    if any(
        value is not None
        for value in (
            source.layers.wall_association,
            source.source_boundary_scope,
            source.source_wall_charts,
            source.source_boundary_charts,
            source.source_boundary_schedule,
            source.source_wall_projection,
            source.source_wall_association_policy,
            reference.source_domain,
            reference.source_boundary_scope,
            reference.source_wall_charts,
            reference.source_boundary_charts,
            reference.source_boundary_schedule,
            reference.source_wall_projection,
            reference.source_wall_association_policy,
            reference.fidelity_source,
            reference.maximum_deviation,
            reference.core_power_source,
        )
    ):
        raise ValueError("Mapped layer reference has unsupported source owners.")
    if (
        (reference.layer_control is None) != (source.layer_control is None)
        or (reference.layer_policy is None) != (source.layer_policy is None)
        or (
            reference.layer_control is not None
            and (
                reference.layer_control.control_id != control.control_id
                or reference.layer_policy.policy_id != policy.policy_id
            )
        )
    ):
        raise ValueError("Mapped layer reference has different authoring controls.")


def layer_core_authoring_recipe(
    source: Any, control: Any, policy: Any, /
) -> NativeLayerCoreAuthoringArchiveRecipe:
    """Capture actual advancing-layer state and its independent authoring inputs."""
    from .._boundary_layer import BoundaryLayerPolicy
    from .._controls import BoundaryLayerControl
    from ..providers._native_sources import NativeLayerCoreSource

    if type(source) is not NativeLayerCoreSource:
        raise TypeError("Layer/core archive requires the canonical source owner.")
    if (
        type(control) is not BoundaryLayerControl
        or type(policy) is not BoundaryLayerPolicy
    ):
        raise TypeError("Layer/core archive requires its actual control and policy.")
    if (
        source.layers.control_id != control.control_id
        or source.layers.policy_id != policy.policy_id
    ):
        raise ValueError("Layer source does not bind the supplied authoring inputs.")
    if (source.layer_control is None) != (source.layer_policy is None):
        raise ValueError("Layer source must retain control and policy together.")
    if source.layer_control is not None and (
        source.layer_control.control_id != control.control_id
        or source.layer_policy.policy_id != policy.policy_id
    ):
        raise ValueError("Retained layer controls differ from the authoring inputs.")
    if source.core_power_source is not None:
        raise ValueError("Power-mapped layer sources require their own input recipe.")
    mapped = source.mapped_domain is not None
    if mapped != (source.reference_source is not None):
        raise ValueError("Mapped layer authoring requires both original owners.")
    if mapped:
        _validate_mapped_layer_authoring_source(source, control, policy)
    if (
        source.layers.wall_association is None
        and source.source_boundary_charts is not None
    ):
        from .._layer_core_topology import validate_closed_boundary_source

        validate_closed_boundary_source(source)
    elif any(
        value is not None
        for value in (
            source.layers.wall_association,
            source.source_wall_charts,
            source.source_boundary_charts,
            source.source_wall_projection,
            source.source_wall_association_policy,
        )
    ) and (
        source.layers.wall_association is None
        or source.source_wall_charts is None
        or source.source_boundary_charts is None
    ):
        raise ValueError(
            "Charted layer authoring requires both source atlases and wall association."
        )
    projection = source.source_wall_projection
    domain = model_archive_projection(source.source_domain)
    query = model_archive_projection(source.fidelity_source)
    if mapped:
        if (
            domain is not None
            or type(query) is not MappedReferenceBoundarySourceArchiveRecipe
        ):
            raise TypeError(
                "Mapped layer source requires its full mapped boundary authority."
            )
        authority = query.authority
        if (
            type(authority) is not NativePlcSourceArchiveRecipe
            or authority.mapped_domain is None
            or authority.fidelity_source is not None
        ):
            raise TypeError(
                "Mapped layer query requires its original full PLC authority."
            )
        query = NativeLayerMappedBoundaryArchiveRecipe(
            authority.complex,
            authority.source_id,
            authority.source_revision,
            authority.maximum_deviation,
            authority.plc_vertex_root_global_ids,
            authority.expected_binding_id,
            query.face_scope_keys,
            query.edge_scope_keys,
            query.expected_source_query_id,
        )
    elif (
        type(domain) is not MeshingDomainArchiveRecipe
        or type(query) is not MeshingDomainBoundarySourceArchiveRecipe
    ):
        raise TypeError("Layer/core authoring requires an exact meshing-domain query.")
    return NativeLayerCoreAuthoringArchiveRecipe(
        source.layers.source_wall,
        source.layers,
        control,
        policy,
        source.layer_control is not None,
        source.complex,
        domain,
        query,
        source.mapped_domain,
        None if source.reference_source is None else source.reference_source.binding_id,
        source.layers.wall_association,
        source.source_boundary_scope,
        model_archive_projection(source.source_wall_charts),
        model_archive_projection(source.source_boundary_charts),
        source.source_boundary_schedule,
        None if projection is None else projection.policy,
        None if projection is None else projection.embedding,
        None if projection is None else projection.projection_id,
        source.source_wall_association_policy,
        source.source_id,
        source.source_revision,
        source.cap_refinement,
        source.noncap_refinement,
        source.vertex_layer_ids,
        source.cap_polygon_ids,
        source.layer_regions,
        source.region_ids,
        source.region_entity_ids,
        source.region_occurrence_paths,
        source.core_region_map,
        source.maximum_deviation,
        source.core_facet_source_ids,
        source.core_facet_source_occurrence_paths,
        source.core_vertex_representatives,
        source.core_vertex_shifts,
        source.core_seam_polygon_pairs,
        source.layers.result_id,
        source.binding_id,
    )


def restore_boundary_layer_state(
    stored_layers: Any, stored_control: Any, stored_policy: Any, /
) -> tuple[Any, Any, Any]:
    """Reconstruct and independently reprove an actual retained advancing layer."""
    from ..._strict import reconstruct_strict
    from ...discretization._cell_geometry_validity import (
        CellValidityCertificate,
        CellValidityPolicy,
    )
    from ...discretization._cell_mesh import CellMesh
    from ...geometry._surface_source_archive import _geometry
    from .._association import GeometryAssociation
    from .._boundary_layer import (
        _reprove_retained_boundary_layers,
        BoundaryLayerEvidence,
        BoundaryLayerMesh,
        BoundaryLayerPolicy,
    )
    from .._controls import BoundaryLayerControl

    if type(stored_policy) is not BoundaryLayerPolicy:
        raise TypeError("Stored layer policy has the wrong owner.")
    validity = CellValidityPolicy(
        relative_determinant_floor=stored_policy.validity.relative_determinant_floor,
        relative_planarity_tolerance=stored_policy.validity.relative_planarity_tolerance,
    )
    if validity.policy_id != stored_policy.validity.policy_id:
        raise ValueError("Stored layer validity policy changed.")
    policy = BoundaryLayerPolicy(
        proximity_samples=stored_policy.proximity_samples,
        proximity_fraction=stored_policy.proximity_fraction,
        curvature_fraction=stored_policy.curvature_fraction,
        medial_tolerance=stored_policy.medial_tolerance,
        reduction_factor=stored_policy.reduction_factor,
        simplex_cap=stored_policy.simplex_cap,
        validity=validity,
    )
    if policy.policy_id != stored_policy.policy_id:
        raise ValueError("Stored layer policy changed.")
    if type(stored_control) is not BoundaryLayerControl:
        raise TypeError("Stored layer control has the wrong owner.")
    control = BoundaryLayerControl.from_stored_fields(stored_control)
    stored_layers = restore_row_record_recipes(stored_layers)
    if type(stored_layers) is not BoundaryLayerMesh:
        raise TypeError("Stored layer source lost its actual accepted layer state.")
    wall = restore_model_archive_value(stored_layers.source_wall)
    wall_association = restore_row_record_recipes(
        model_archive_projection(stored_layers.wall_association)
    )
    if wall_association is not None and type(wall_association) is not GeometryAssociation:
        raise TypeError("Stored wall association lost its canonical owner.")
    if not _same_model_content(
        stored_layers.source_wall, wall
    ) or not _same_model_content(stored_layers.wall_association, wall_association):
        raise ValueError(
            "Stored layer source wall or association differs from its authoring."
        )
    layer_mesh = CellMesh.from_stored_fields(stored_layers.mesh)
    cap = (
        None
        if stored_layers.cap is None
        else CellMesh.from_stored_fields(stored_layers.cap)
    )
    obstacles = (
        None
        if stored_layers.obstacles is None
        else CellMesh.from_stored_fields(stored_layers.obstacles)
    )
    geometry = _geometry(stored_layers.validity.geometry, layer_mesh)
    if not _same_model_content(stored_layers.validity.geometry, geometry):
        raise ValueError("Stored layer validity geometry changed.")
    stored_validity = reconstruct_strict(
        CellValidityCertificate,
        {
            **{
                field.name: getattr(stored_layers.validity, field.name)
                for field in dataclasses.fields(CellValidityCertificate)
            },
            "geometry": geometry,
        },
    )
    certificate = CellValidityCertificate.from_stored_fields(
        stored_validity,
        layer_mesh,
        geometry,
        policy=policy.validity,
    )
    evidence = BoundaryLayerEvidence(
        **{
            field.name: getattr(stored_layers.evidence, field.name)
            for field in dataclasses.fields(stored_layers.evidence)
            if field.name != "evidence_id"
        }
    )
    if not _same_model_content(evidence, stored_layers.evidence):
        raise ValueError("Stored layer evidence fields changed.")
    positional = {
        "mesh",
        "cap",
        "wall_vertices",
        "cap_vertices",
        "layer_index",
        "validity",
        "evidence",
        "source_wall",
        "wall_association",
        "obstacles",
        "result_id",
    }
    layer_fields = {
        field.name: getattr(stored_layers, field.name)
        for field in dataclasses.fields(stored_layers)
        if field.name not in positional
    }
    layers = BoundaryLayerMesh(
        layer_mesh,
        cap,
        stored_layers.wall_vertices,
        stored_layers.cap_vertices,
        stored_layers.layer_index,
        certificate,
        evidence,
        source_wall=wall,
        wall_association=wall_association,
        obstacles=obstacles,
        **layer_fields,
    )
    if not _same_model_content(layers, stored_layers):
        raise ValueError(
            "Stored actual layer state differs from its canonical constructors."
        )
    layers = _reprove_retained_boundary_layers(
        layers,
        wall,
        control,
        policy=policy,
        wall_association=wall_association,
        obstacles=obstacles,
    )
    return layers, control, policy


def _restore_layer_core_boundary_authority(
    recipe: NativeLayerCoreAuthoringArchiveRecipe,
    wall_association: Any,
    mapped: bool,
    /,
) -> tuple[Any, Any, Any]:
    import numpy as np

    from ...geometry._domain_boundary import MeshingDomainBoundarySource
    from ...geometry._mapped_reference_boundary import (
        MappedPlcRootAuthority,
        MappedReferenceBoundarySource,
    )
    from ...geometry._surface_source_archive import _domain, _mapped_reference
    from ..providers._native_sources import NativePlcSource

    if mapped:
        if recipe.source_domain is not None or not isinstance(
            recipe.reference_binding_id, str
        ):
            raise ValueError(
                "Mapped layer source lost its original reference declaration."
            )
        if type(recipe.fidelity_source) is not NativeLayerMappedBoundaryArchiveRecipe:
            raise TypeError("Mapped layer source lost its exact full boundary query.")
        if any(
            value is not None
            for value in (
                wall_association,
                recipe.source_boundary_scope,
                recipe.wall_charts,
                recipe.boundary_charts,
                recipe.boundary_schedule,
                recipe.wall_projection_policy,
                recipe.wall_projection_embedding,
                recipe.wall_projection_id,
                recipe.wall_association_policy,
            )
        ):
            raise ValueError("Mapped layer reference has unsupported wall source owners.")
        domain: Any = None
        mapped_domain: Any = _mapped_reference(recipe.mapped_domain)
        stored_query = recipe.fidelity_source
        authority = NativePlcSource(
            restore_model_archive_value(stored_query.complex),
            stored_query.source_id,
            stored_query.source_revision,
            mapped_domain=mapped_domain,
            maximum_deviation=stored_query.maximum_deviation,
            plc_vertex_root_global_ids=np.asarray(
                stored_query.plc_vertex_root_global_ids
            ),
        )
        if authority.binding_id != stored_query.authority_binding_id:
            raise ValueError("Original mapped PLC authority binding changed.")
        authority.validate_restored()
        if not isinstance(authority, MappedPlcRootAuthority):
            raise TypeError("Mapped PLC source lost its root authority.")
        query: Any = MappedReferenceBoundarySource(
            authority,
            face_scope_keys=stored_query.face_scope_keys,
            edge_scope_keys=stored_query.edge_scope_keys,
        )
        if query.source_query_id != stored_query.query_id:
            raise ValueError("Original mapped boundary query scope changed.")
        query.require_current()
        return domain, mapped_domain, query

    if recipe.reference_binding_id is not None:
        raise ValueError("Unmapped layer source cannot name a mapped reference.")
    if (
        type(recipe.source_domain) is not MeshingDomainArchiveRecipe
        or type(recipe.fidelity_source) is not MeshingDomainBoundarySourceArchiveRecipe
    ):
        raise TypeError("Stored source lost its exact domain and query recipes.")
    if not _same_model_content(recipe.source_domain, recipe.fidelity_source.domain):
        raise ValueError("Stored source query names a different domain.")
    domain = _domain(recipe.source_domain)
    mapped_domain = None
    stored_domain_query = recipe.fidelity_source
    query = MeshingDomainBoundarySource(
        domain,
        stored_domain_query.patches,
        resolution=stored_domain_query.resolution,
        boundary_occurrences=None
        if stored_domain_query.boundary_occurrences is None
        else np.asarray(stored_domain_query.boundary_occurrences),
        boundary_cell_ids=None
        if stored_domain_query.boundary_cell_ids is None
        else np.asarray(stored_domain_query.boundary_cell_ids),
        boundary_patch_ids=None
        if stored_domain_query.boundary_patch_ids is None
        else np.asarray(stored_domain_query.boundary_patch_ids),
    )
    if query.source_scope_id != stored_domain_query.expected_source_scope_id:
        raise ValueError("Stored source boundary scope changed.")
    query.require_current()
    return domain, mapped_domain, query


def _restore_layer_core_wall_projection(
    recipe: NativeLayerCoreAuthoringArchiveRecipe, domain: Any, /
) -> Any:
    from ...geometry._planar_embedding import PlanarEmbedding
    from ...geometry.brep._projection import prepare_brep_projection
    from ...geometry.brep._projection_contracts import BRepProjectionPolicy

    projection_inputs = (recipe.wall_projection_policy, recipe.wall_projection_id)
    if any(value is not None for value in projection_inputs):
        if (
            type(recipe.wall_projection_policy) is not BRepProjectionPolicy
            or not isinstance(recipe.wall_projection_id, str)
            or domain is None
            or domain.brep_authority is None
        ):
            raise ValueError("Stored wall projection lost its original model or policy.")
        old = recipe.wall_projection_policy
        projection_policy = BRepProjectionPolicy(
            ambiguity_tolerance=old.ambiguity_tolerance,
            parametric_tolerance=old.parametric_tolerance,
            classifier_tolerance=old.classifier_tolerance,
        )
        if projection_policy.policy_id != old.policy_id:
            raise ValueError("Stored wall projection policy changed.")
        embedding = recipe.wall_projection_embedding
        if embedding is not None:
            if type(embedding) is not PlanarEmbedding:
                raise TypeError("Stored wall projection embedding has the wrong owner.")
            rebuilt_embedding = PlanarEmbedding(
                embedding.origin, embedding.x_axis, embedding.y_axis, embedding.normal
            )
            if rebuilt_embedding.embedding_id != embedding.embedding_id:
                raise ValueError("Stored wall projection embedding changed.")
            embedding = rebuilt_embedding
        wall_projection = prepare_brep_projection(
            domain.brep_authority, policy=projection_policy, embedding=embedding
        )
        if wall_projection.projection_id != recipe.wall_projection_id:
            raise ValueError("Stored original wall projection changed.")
        return wall_projection
    if recipe.wall_projection_embedding is not None:
        raise ValueError("Wall projection embedding has no original projection.")
    return None


def _validate_charted_layer_core_source(
    source: Any,
    wall: Any,
    wall_charts: Any,
    boundary_charts: Any,
    domain: Any,
    specification: Any,
    /,
) -> None:
    from .._contracts import VolumeMeshingSpec
    from .._layer_core_brep import restrict_wall_charts
    from .._layer_wall_source_replay import (
        validate_full_boundary_charts,
        validate_wall_source,
    )

    if wall_charts is None or boundary_charts is None:
        raise ValueError(
            "Charted source requires both original boundary and wall atlases."
        )
    if not _same_model_content(wall_charts, boundary_charts):
        restricted = restrict_wall_charts(boundary_charts, wall)
        # Inward-wall construction and general restriction retain the same
        # source strata in different association tuple orders. Preserve the
        # stored order, but compare every actual owner, not only its ID.
        derived = {item.association_id: item for item in restricted.associations}
        if (
            len(derived) != len(restricted.associations)
            or len(wall_charts.associations) != len(derived)
            or len({item.association_id for item in wall_charts.associations})
            != len(derived)
            or any(
                item.association_id not in derived
                or not _same_model_content(item, derived[item.association_id])
                for item in wall_charts.associations
            )
            or any(
                not _same_model_content(
                    getattr(restricted, field.name), getattr(wall_charts, field.name)
                )
                for field in dataclasses.fields(wall_charts)
                if field.name not in ("associations", "source_chart_id")
            )
        ):
            raise ValueError(
                "Stored wall atlas is not the exact original boundary restriction."
            )

    if type(specification) is not VolumeMeshingSpec:
        raise TypeError("Charted source replay requires its actual volume specification.")
    specification = VolumeMeshingSpec.from_stored_fields(specification)
    tolerances = tuple(
        value
        for value in (source.maximum_deviation, specification.maximum_deviation)
        if value is not None
    )
    if tolerances:
        tolerance = min(tolerances)
    elif domain is None:
        raise ValueError("Charted layer source lost its domain.")
    elif domain.accuracy == "exact_represented":
        # Exact represented source fidelity proves zero; no control is added.
        tolerance = 0.0
    else:
        raise ValueError(
            "Nonexact source fidelity requires an authored deviation tolerance."
        )
    validate_full_boundary_charts(source, tolerance)
    validate_wall_source(source, tolerance)


def restore_layer_core_authoring(
    recipe: NativeLayerCoreAuthoringArchiveRecipe, /, *, specification: Any | None = None
) -> Any:
    """Restore the actual retained layers and their fixed-core source authority."""
    from ...geometry._surface_source_archive import restore_surface_source_charts
    from .._association import AssociationPropagationPolicy
    from .._layer_core_topology import validate_staged_layer_domain
    from .._scope import MeshingScope
    from ..providers._native_sources import NativeLayerCoreSource

    _register_model_archive_types()

    if type(recipe) is not NativeLayerCoreAuthoringArchiveRecipe:
        raise TypeError("Expected exact layer/core authoring inputs.")
    if type(recipe.source_controls_bound) is not bool:
        raise TypeError("Stored source control binding must be boolean.")
    layers, control, policy = restore_boundary_layer_state(
        recipe.layers,
        recipe.control,
        recipe.policy,
    )
    wall = layers.source_wall
    wall_association = layers.wall_association
    if (
        layers.result_id != recipe.expected_layers_id
        or not _same_model_content(recipe.wall, wall)
        or not _same_model_content(recipe.wall_association, wall_association)
    ):
        raise ValueError(
            "Stored layer source wall or association differs from its authoring."
        )
    complex_ = restore_model_archive_value(recipe.complex)
    mapped = recipe.mapped_domain is not None
    domain, mapped_domain, query = _restore_layer_core_boundary_authority(
        recipe, wall_association, mapped
    )

    def restore_charts(value: Any, /) -> Any:
        if value is None:
            return None
        if type(value) is not SurfaceSourceChartsArchiveRecipe:
            raise TypeError("Stored layer charts have the wrong owner.")
        return restore_surface_source_charts(value)

    wall_charts = restore_charts(recipe.wall_charts)
    boundary_charts = restore_charts(recipe.boundary_charts)
    boundary_schedule = restore_model_archive_value(recipe.boundary_schedule)
    wall_projection = _restore_layer_core_wall_projection(recipe, domain)
    association_policy = recipe.wall_association_policy
    if association_policy is not None:
        if type(association_policy) is not AssociationPropagationPolicy:
            raise TypeError("Stored wall association policy has the wrong owner.")
        old = association_policy
        association_policy = AssociationPropagationPolicy(
            classification_tolerance=old.classification_tolerance,
            maximum_residual=old.maximum_residual,
        )
        if association_policy.policy_id != old.policy_id:
            raise ValueError("Stored wall association policy changed.")
    if (
        recipe.source_boundary_scope is not None
        and type(recipe.source_boundary_scope) is not MeshingScope
    ):
        raise TypeError("Stored boundary scope has the wrong owner.")
    boundary_scope = (
        None
        if recipe.source_boundary_scope is None
        else MeshingScope.from_stored_fields(
            recipe.source_boundary_scope,
            source_model=None if domain is None else domain.brep_authority,
        )
    )
    source_inputs: dict[str, Any] = dict(
        vertex_layer_ids=recipe.vertex_layer_ids,
        cap_polygon_ids=recipe.cap_polygon_ids,
        layer_regions=recipe.layer_regions,
        region_ids=recipe.region_ids,
        region_entity_ids=recipe.region_entity_ids,
        region_occurrence_paths=recipe.region_occurrence_paths,
        core_region_map=recipe.core_region_map,
        source_domain=domain,
        source_boundary_scope=boundary_scope,
        source_wall_charts=wall_charts,
        source_boundary_charts=boundary_charts,
        source_boundary_schedule=boundary_schedule,
        source_wall_projection=wall_projection,
        source_wall_association_policy=association_policy,
        maximum_deviation=recipe.maximum_deviation,
        core_facet_source_ids=recipe.core_facet_source_ids,
        core_facet_source_occurrence_paths=recipe.core_facet_source_occurrence_paths,
        core_vertex_representatives=recipe.core_vertex_representatives,
        core_vertex_shifts=recipe.core_vertex_shifts,
        cap_refinement=recipe.cap_refinement,
        noncap_refinement=recipe.noncap_refinement,
        layer_control=control if recipe.source_controls_bound else None,
        layer_policy=policy if recipe.source_controls_bound else None,
        core_seam_polygon_pairs=recipe.core_seam_polygon_pairs,
    )
    reference = None
    if mapped:
        reference_inputs = dict(source_inputs)
        reference_inputs["maximum_deviation"] = None
        reference = NativeLayerCoreSource(
            layers, complex_, recipe.source_id, recipe.source_revision, **reference_inputs
        )
        if reference.binding_id != recipe.reference_binding_id:
            raise ValueError("Rebuilt original layer reference binding changed.")
    source = NativeLayerCoreSource(
        layers,
        complex_,
        recipe.source_id,
        recipe.source_revision,
        **source_inputs,
        fidelity_source=query,
        reference_source=reference,
        mapped_domain=mapped_domain,
    )
    if source.binding_id != recipe.expected_binding_id:
        raise ValueError("Rebuilt layer/core source binding changed.")
    if mapped:
        from .._layer_core_source_restore import validate_mapped_layer_core_source

        validate_mapped_layer_core_source(source)
    elif layers.wall_association is None and boundary_charts is not None:
        from .._layer_core_topology import validate_closed_boundary_source

        validate_closed_boundary_source(source)
    elif wall_charts is None and boundary_charts is None:
        validate_staged_layer_domain(source)
    else:
        _validate_charted_layer_core_source(
            source, wall, wall_charts, boundary_charts, domain, specification
        )
    return source


def restore_mapped_layer_core_boundary_source(recipe: Any, source: Any, /) -> Any:
    """Rebind a scoped internal-facet query to its restored original layer source."""
    from ...geometry._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._layer_core_facet_authority import MappedCoreFacetAuthority
    from .._layer_core_source_restore import validate_mapped_layer_core_source
    from ..providers._native_sources import NativeLayerCoreSource

    if (
        type(recipe) is not MappedReferenceBoundarySourceArchiveRecipe
        or type(recipe.authority) is not MappedCoreFacetAuthorityArchiveRecipe
        or type(source) is not NativeLayerCoreSource
    ):
        raise TypeError("Mapped internal-facet query requires its original layer owner.")
    stored = recipe.authority
    if (
        stored.source_id != source.source_id
        or stored.source_revision != source.source_revision
        or stored.source_binding_id != source.binding_id
    ):
        raise ValueError("Mapped internal-facet query belongs to another layer source.")
    validate_mapped_layer_core_source(source)
    authority = MappedCoreFacetAuthority(source, stored.facet_rows)
    if (
        authority.binding_id != stored.expected_binding_id
        or authority.root_relation.relation_id != stored.expected_relation_id
    ):
        raise ValueError(
            "Mapped internal-facet relation changed from the original source."
        )
    query = MappedReferenceBoundarySource(
        authority,
        face_scope_keys=recipe.face_scope_keys,
        edge_scope_keys=recipe.edge_scope_keys,
    )
    if query.source_query_id != recipe.expected_source_query_id:
        raise ValueError("Mapped internal-facet query scope changed.")
    query.require_current()
    return query


def _require_layer_root_transfer(
    result: Any, transfer: Any, /, *, computed_root: Any | None = None
) -> None:
    root = result.layer_core_root_geometry
    if root is None:
        if computed_root is not None:
            raise ValueError("A computed layer root requires its actual retained root.")
        if (
            result.layer_core_overlap_stencils is not None
            or result.layer_core_column_certification is not None
        ):
            raise ValueError("Layer overlap evidence requires its original root owner.")
        return
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
    from .._layer_core_subdivision import (
        require_descendant_overlap_source_provenance,
        require_refined_column_certification,
    )

    if type(transfer) is not NativeLayerCoreAssociationTransfer:
        raise TypeError(
            "Layer root evidence requires its original source-bound transfer."
        )
    if computed_root is not None:
        from .._layer_core_root_geometry import ComputedLayerCoreRoot

        if type(computed_root) is not ComputedLayerCoreRoot:
            raise TypeError("Layer root replay requires a computed root proof.")
    if transfer.source.mapped_domain is not None:
        if (
            root.reference_mesh is None
            or result.layer_core_overlap_stencils is not None
            or result.layer_core_column_certification is not None
        ):
            raise ValueError(
                "Mapped layer endpoints require their actual reference root."
            )
        # Endpoint replay still checks the complete current mapped geometry and
        # associations; a fresh root proof may be reused only for exact operands.
        if computed_root is None:
            transfer.validate_source(result)
        else:
            transfer._validate_source(result, computed_root=computed_root)
        return
    if computed_root is None:
        root.require_current(transfer.source, transfer.specification)
    else:
        computed_root.require(
            transfer.source, transfer.specification, root.mesh, root.geometry, root
        )
    require_descendant_overlap_source_provenance(transfer.source, result)
    if result.layer_core_column_certification is None:
        raise ValueError("Layer descendant lost its current column certification.")
    require_refined_column_certification(
        transfer.source,
        result.mesh,
        result.geometry,
        transfer.specification,
        result.layer_core_column_certification,
    )


def _require_layer_result_recipe_inputs(
    result: Any, source: Any, specification: Any, /
) -> None:
    """Require the actual accepted endpoint and its typed authoring inputs."""
    from .._contracts import VolumeMeshingSpec
    from .._result import CellMeshingResult
    from ..providers._native_sources import NativeLayerCoreSource

    if (
        type(result) is not CellMeshingResult
        or type(source) is not NativeLayerCoreSource
        or type(specification) is not VolumeMeshingSpec
        or result.certification is None
        or not result.certification.passed
    ):
        raise TypeError(
            "Layer snapshot requires its actual certified result and authoring."
        )


def layer_core_accepted_result_recipe(
    result: Any, source: Any, specification: Any, /
) -> LayerCoreAcceptedResultArchiveRecipe:
    """Retain an actual accepted result with its original source/request binding."""
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer

    _require_layer_result_recipe_inputs(result, source, specification)
    transfer = NativeLayerCoreAssociationTransfer(source, specification)
    if result.layer_core_root_geometry is None or source.mapped_domain is None:
        transfer.validate_source(result)
    _require_layer_root_transfer(result, transfer)
    return LayerCoreAcceptedResultArchiveRecipe(
        result, source.binding_id, specification.specification_id
    )


def _restore_layer_overlap(value: Any, /) -> Any:
    from .._layer_core_subdivision import OverlapSourceStencils

    if value is None:
        return None
    if type(value) is not OverlapSourceStencils:
        raise TypeError("Stored layer overlap evidence has the wrong owner.")
    rebuilt = OverlapSourceStencils(
        value.source_binding_id, value.target_mesh_id, value.rows
    )
    if not _same_model_content(rebuilt, value):
        raise ValueError("Stored layer overlap stencil identity changed.")
    return rebuilt


def _restore_layer_column(value: Any, /) -> Any:
    from .._layer_core_subdivision import (
        NearestWallPointEvidence,
        RefinedColumnCertification,
        RefinedColumnEvidence,
    )

    if value is None:
        return None
    if type(value) is not RefinedColumnCertification:
        raise TypeError("Stored layer column evidence has the wrong owner.")
    columns = tuple(
        RefinedColumnEvidence(
            column.source_columns,
            column.target_vertices,
            tuple(
                NearestWallPointEvidence(row.squared_distance, row.supports)
                for row in column.wall_distances
            ),
            column.maximum_stretch_squared,
        )
        for column in value.columns
    )
    rebuilt = RefinedColumnCertification(
        value.source_binding_id,
        value.specification_id,
        value.control_id,
        value.policy_id,
        columns,
    )
    if not _same_model_content(rebuilt, value):
        raise ValueError("Stored layer column certification changed.")
    return rebuilt


def restore_layer_core_root_geometry(
    root: Any, source: Any, specification: Any, /
) -> Any:
    """Independently reconstruct and reprove an actual retained layer root."""
    return _restore_layer_core_computed_root(root, source, specification).root


def _restore_layer_core_computed_root(
    root: Any, source: Any, specification: Any, /
) -> Any:
    """Reconstruct the root and retain its freshly computed operation-local proof."""
    from ...discretization._cell_mesh import CellMesh
    from ...discretization._exact_plc_geometry import ExactPlcCellGeometrySource
    from ...geometry._surface_source_archive import _geometry
    from .._contracts import VolumeMeshingSpec
    from .._layer_core_root_geometry import ComputedLayerCoreRoot, LayerCoreRootGeometry

    _register_model_archive_types()

    if type(root) is not LayerCoreRootGeometry:
        raise TypeError("Stored layer root has the wrong owner.")
    root_specification = VolumeMeshingSpec.from_stored_fields(root.specification)
    if not _same_model_content(root_specification, specification):
        raise ValueError("Stored layer root binds another volume request.")
    root_mesh = CellMesh.from_stored_fields(root.mesh)
    root_geometry = _geometry(root.geometry, root_mesh)
    reference_mesh = (
        None
        if root.reference_mesh is None
        else CellMesh.from_stored_fields(root.reference_mesh)
    )
    if (reference_mesh is None) != (root.reference_geometry is None):
        raise ValueError("Stored mapped layer root lost its reference geometry owner.")
    reference_geometry = (
        None
        if reference_mesh is None
        else _geometry(root.reference_geometry, reference_mesh)
    )
    computed = ComputedLayerCoreRoot(
        source,
        specification,
        root_mesh,
        root_geometry,
        ExactPlcCellGeometrySource.from_stored_fields(root.overlap_exact_geometry),
        _restore_layer_overlap(root.overlap_stencils),
        _restore_layer_column(root.column_certification),
        restore_model_archive_value(root.layer_root_partition),
        reference_mesh=reference_mesh,
        reference_geometry=reference_geometry,
        reference_cell_regions=root.reference_cell_regions,
    )
    if not _same_model_content(computed.root, root):
        raise ValueError("Stored layer root fields or identity changed.")
    return computed


def restore_layer_core_accepted_result(
    recipe: LayerCoreAcceptedResultArchiveRecipe, source: Any, specification: Any, /
) -> Any:
    """Independently reprove a retained result against its source and request.

    Archive content IDs authenticate bytes, not mathematical provenance. Root,
    carrier support, associations and acceptance are revalidated from the actual
    reconstructed scientific inputs.
    """
    result, _ = _restore_layer_core_accepted_result(recipe, source, specification, None)
    return result


def _require_layer_endpoint_coordinate_origin(
    geometry: Any, root: Any | None, source_geometry: Any | None, /
) -> None:
    """Check a retained bank against an actual root or transition source, if bound."""
    from .._mixed_adaptation import _require_retained_bank_origin, _RetainedCoordinateBank

    if type(geometry.source_map) is not _RetainedCoordinateBank:
        return
    origin = root.geometry if root is not None else source_geometry
    if origin is not None:
        _require_retained_bank_origin(origin, geometry)


def _restore_layer_curving_evidence(stored: Any, source: Any, /) -> Any:
    from ...discretization._cell_mesh import CellMesh
    from ...geometry._source_boundary_records import SourceBoundaryQuery
    from ...geometry._surface_source_archive import (
        _geometry,
        restore_surface_source_charts,
    )
    from .._layer_curving_records import LayerCurvingSourceEvidence

    curving = stored.layer_curving_evidence
    if curving is None:
        return None
    if type(curving) is not LayerCurvingSourceEvidence:
        raise TypeError("Stored layer curving evidence has the wrong owner.")
    query_recipe = curving.source_query
    if (
        type(query_recipe) is MappedReferenceBoundarySourceArchiveRecipe
        and type(query_recipe.authority) is MappedCoreFacetAuthorityArchiveRecipe
    ):
        query = restore_mapped_layer_core_boundary_source(query_recipe, source)
    else:
        query = restore_model_archive_value(query_recipe)
    if not isinstance(query, SourceBoundaryQuery):
        raise TypeError("Stored layer curving evidence lost its source query.")
    charts_recipe = curving.source_surface_charts
    if charts_recipe is None:
        charts = None
    elif type(charts_recipe) is SurfaceSourceChartsArchiveRecipe:
        charts = restore_surface_source_charts(charts_recipe)
        if source.source_wall_charts is None or not _same_model_content(
            charts, source.source_wall_charts
        ):
            raise ValueError(
                "Stored layer curving atlas differs from its source authority."
            )
    else:
        raise TypeError("Stored layer curving evidence lost its source atlas.")
    curving_mesh = CellMesh.from_stored_fields(stored.mesh)
    curving_geometry = _geometry(stored.geometry, curving_mesh)
    return LayerCurvingSourceEvidence.from_stored_fields(
        curving,
        curving_mesh,
        curving_geometry,
        source,
        query,
        charts,
    )


def _restore_layer_core_accepted_result(
    recipe: LayerCoreAcceptedResultArchiveRecipe,
    source: Any,
    specification: Any,
    computed_root: Any | None,
    /,
    *,
    computed_embedding_out: list[Any] | None = None,
    validated_chart_parent_embedding: Any | None = None,
    source_geometry: Any | None = None,
) -> tuple[Any, Any | None]:
    """Restore an endpoint, optionally using this operation's exact root proof."""
    from .._contracts import VolumeMeshingSpec
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
    from .._layer_core_carrier_witness import NativeLayerCoreCarrierWitness
    from .._result import CellMeshingResult
    from ..providers._native_sources import NativeLayerCoreSource

    if type(recipe) is not LayerCoreAcceptedResultArchiveRecipe:
        raise TypeError("Expected a retained layer/core accepted-result recipe.")
    if (
        type(source) is not NativeLayerCoreSource
        or type(specification) is not VolumeMeshingSpec
    ):
        raise TypeError(
            "Layer result replay requires its actual source and request owners."
        )
    if (
        source.binding_id != recipe.source_binding_id
        or specification.specification_id != recipe.specification_id
    ):
        raise ValueError("Stored layer result belongs to another source or request.")
    if computed_root is None:
        specification = VolumeMeshingSpec.from_stored_fields(specification)
    else:
        from .._layer_core_root_geometry import ComputedLayerCoreRoot

        if type(computed_root) is not ComputedLayerCoreRoot:
            raise TypeError("Layer endpoint replay requires a computed root proof.")
        computed_root.require(
            source,
            specification,
            computed_root.mesh,
            computed_root.geometry,
            computed_root.root,
        )
    stored = restore_row_record_recipes(model_archive_projection(recipe.result))
    if type(stored) is not CellMeshingResult:
        raise TypeError("Layer snapshot lost its actual accepted result.")

    carrier = stored.layer_core_carrier_witness
    if carrier is not None:
        if type(carrier) is not NativeLayerCoreCarrierWitness:
            raise TypeError("Stored layer carrier inventory has the wrong owner.")
        rebuilt_carrier = NativeLayerCoreCarrierWitness(source, specification)
        if not _same_model_content(carrier, rebuilt_carrier):
            raise ValueError("Stored native carrier inventory changed.")
        carrier = rebuilt_carrier
    overlap = _restore_layer_overlap(stored.layer_core_overlap_stencils)
    column = _restore_layer_column(stored.layer_core_column_certification)
    stored_root = stored.layer_core_root_geometry
    if stored_root is None:
        if computed_root is not None:
            raise ValueError("Stored layer endpoint lost its proved root.")
        root = None
    elif computed_root is None:
        computed_root = _restore_layer_core_computed_root(
            stored_root, source, specification
        )
        root = computed_root.root
    else:
        from ...geometry._mesh_certificates import _same_tree_content

        root = computed_root.root
        if not _same_tree_content(
            model_archive_root_projection(stored_root),
            model_archive_root_projection(root),
        ) or not _same_model_content(stored_root, root):
            raise ValueError("Stored layer endpoint has a different proved root.")
    curving = _restore_layer_curving_evidence(stored, source)
    result = CellMeshingResult.from_stored_fields(
        stored,
        layer_core_carrier_witness=carrier,
        layer_curving_evidence=curving,
        layer_core_overlap_stencils=overlap,
        layer_core_column_certification=column,
        layer_core_root_geometry=root,
        layer_core_feature_source=source,
        computed_root=computed_root,
        _computed_embedding_out=computed_embedding_out,
        _validated_chart_parent_embedding=validated_chart_parent_embedding,
    )
    _require_layer_endpoint_coordinate_origin(result.geometry, root, source_geometry)
    if root is not None and source.mapped_domain is not None:
        # The final result constructor has already replayed all mapped source
        # associations. Keep the external source/root binding checks here.
        if (
            result.layer_core_root_geometry is not root
            or result.certification is None
            or result.certification.inputs.feature_source is not source
            or root.specification is not specification
            or root.reference_mesh is None
            or result.layer_core_overlap_stencils is not None
            or result.layer_core_column_certification is not None
            or computed_root is None
        ):
            raise ValueError("Restored mapped endpoint lost its actual source or root.")
        computed_root.require(source, specification, root.mesh, root.geometry, root)
    else:
        transfer = NativeLayerCoreAssociationTransfer(source, specification)
        if result.layer_core_root_geometry is None:
            transfer.validate_source(result)
        else:
            transfer._validate_source(result, computed_root=computed_root)
        _require_layer_root_transfer(result, transfer, computed_root=computed_root)
    return result, computed_root


def _restore_layer_geometry_transition(stored: Any, source: Any, target: Any, /) -> Any:
    """Reprove retained exact geometry maps against the actual accepted endpoints."""
    from ...discretization._cell_geometry_transition_types import (
        CellGeometryTransition,
        CellGeometryTransitionEvidence,
    )
    from .._mixed_adaptation import _require_retained_bank_origin

    if type(stored) is not CellGeometryTransition:
        raise TypeError("Layer adaptation lost its exact geometry transition.")
    original = stored.evidence
    evidence = CellGeometryTransitionEvidence(
        original.kind,
        reference_map_count=original.reference_map_count,
        refinement_map_count=original.refinement_map_count,
        coarsening_map_count=original.coarsening_map_count,
        continuity_residual=original.continuity_residual,
        approximation_bound=original.approximation_bound,
    )
    if evidence.evidence_id != original.evidence_id:
        raise ValueError("Stored geometry transition evidence changed.")
    _require_retained_bank_origin(source.geometry, target.geometry)
    rebuilt = CellGeometryTransition(
        source.mesh,
        source.geometry,
        target.mesh,
        target.geometry,
        evidence=evidence,
        reference_map=restore_model_archive_value(stored.reference_map),
        refinement=restore_model_archive_value(stored.refinement),
        coarsening=restore_model_archive_value(stored.coarsening),
        coarsening_partition=restore_model_archive_value(stored.coarsening_partition),
    )
    if rebuilt.transition_id != stored.transition_id or not _same_model_content(
        rebuilt, stored
    ):
        raise ValueError("Stored geometry transition differs from its actual endpoints.")
    return rebuilt


def _require_layer_adaptation_recipe_inputs(prepared: Any, result: Any, /) -> None:
    """Require the real mixed adaptation and its exact declarative request."""
    from .._adaptation import (
        MarkedMeshAdaptation,
        MeshAdaptationResult,
        PreparedMeshAdaptation,
    )
    from .._mixed_adaptation import MixedAdaptationHierarchy

    if (
        type(prepared) is not PreparedMeshAdaptation
        or type(result) is not MeshAdaptationResult
        or type(prepared.request) is not MarkedMeshAdaptation
        or prepared.prior_transition is not None
        or prepared.material_reference is not None
        or result.distribution is not None
        or result.prepared_id != prepared.prepared_id
        or result.source.result_id != prepared.source.result_id
        or type(result.hierarchy) is not MixedAdaptationHierarchy
        or result.transition is None
        or result.transition.geometry_transition is None
    ):
        raise ValueError("Layer snapshot requires its actual bound mixed adaptation.")


def layer_core_accepted_adaptation_recipe(
    prepared: Any, result: Any, /
) -> LayerCoreAcceptedAdaptationArchiveRecipe:
    """Retain the actual mixed result and its original declarative request."""
    _require_layer_adaptation_recipe_inputs(prepared, result)
    _require_layer_root_transfer(result.target, prepared.policy.association_transfer)
    return LayerCoreAcceptedAdaptationArchiveRecipe(
        result,
        prepared.request,
        mixed_adaptation_policy_recipe(prepared.policy),
        result.source.result_id,
        result.target.result_id,
        result.result_id,
    )


def _layer_core_accepted_lifecycle_recipes(
    initial: Any, prepared: Any, result: Any, source: Any, specification: Any, /
) -> tuple[
    LayerCoreAcceptedResultArchiveRecipe,
    LayerCoreAcceptedAdaptationArchiveRecipe,
    LayerCoreAcceptedResultArchiveRecipe,
]:
    """Reprove shared mapped root once and each actual endpoint independently."""
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
    from .._layer_core_root_geometry import ComputedLayerCoreRoot

    _require_layer_result_recipe_inputs(initial, source, specification)
    _require_layer_adaptation_recipe_inputs(prepared, result)
    _require_layer_result_recipe_inputs(result.target, source, specification)
    if (
        initial is not result.source and not _same_model_content(initial, result.source)
    ) or (
        initial is not prepared.source
        and not _same_model_content(initial, prepared.source)
    ):
        raise ValueError(
            "Layer adaptation does not retain its actual accepted source endpoint."
        )
    transfer = prepared.policy.association_transfer
    root = initial.layer_core_root_geometry
    if (
        source.mapped_domain is None
        or root is None
        or result.target.layer_core_root_geometry is not root
        or type(transfer) is not NativeLayerCoreAssociationTransfer
        or transfer.source is not source
        or transfer.specification is not specification
    ):
        return (
            layer_core_accepted_result_recipe(initial, source, specification),
            layer_core_accepted_adaptation_recipe(prepared, result),
            layer_core_accepted_result_recipe(result.target, source, specification),
        )
    canonical_transfer = NativeLayerCoreAssociationTransfer(source, specification)
    if transfer.transfer_id != canonical_transfer.transfer_id:
        raise ValueError(
            "Layer adaptation association transfer changed from its source owner."
        )
    for endpoint in (initial, result.target):
        if (
            root.reference_mesh is None
            or endpoint.layer_core_overlap_stencils is not None
            or endpoint.layer_core_column_certification is not None
        ):
            raise ValueError(
                "Mapped layer endpoints require their actual reference root."
            )
    computed_root = ComputedLayerCoreRoot.reprove(source, specification, root)
    transfer._validate_source(result.target, computed_root=computed_root)
    transfer._validate_source(initial, computed_root=computed_root)
    return (
        LayerCoreAcceptedResultArchiveRecipe(
            initial, source.binding_id, specification.specification_id
        ),
        LayerCoreAcceptedAdaptationArchiveRecipe(
            result,
            prepared.request,
            mixed_adaptation_policy_recipe(prepared.policy),
            result.source.result_id,
            result.target.result_id,
            result.result_id,
        ),
        LayerCoreAcceptedResultArchiveRecipe(
            result.target, source.binding_id, specification.specification_id
        ),
    )


def restore_layer_core_accepted_adaptation(
    recipe: LayerCoreAcceptedAdaptationArchiveRecipe,
    source: Any,
    target: Any,
    association_transfer: Any,
    /,
) -> Any:
    """Reprove the actual retained mixed transition without executing its request."""
    _require_layer_root_transfer(target, association_transfer)
    return _restore_layer_core_accepted_adaptation(
        recipe, source, target, association_transfer, None
    )


def _restore_layer_core_accepted_adaptation(
    recipe: LayerCoreAcceptedAdaptationArchiveRecipe,
    source: Any,
    target: Any,
    association_transfer: Any,
    computed_root: Any | None,
    /,
) -> Any:
    from .._adaptation import MeshAdaptationResult

    if type(recipe) is not LayerCoreAcceptedAdaptationArchiveRecipe:
        raise TypeError("Expected a retained layer/core adaptation recipe.")
    if (
        source.result_id != recipe.source_result_id
        or target.result_id != recipe.target_result_id
    ):
        raise ValueError("Stored mixed adaptation names different accepted endpoints.")
    raw = restore_row_record_recipes(model_archive_projection(recipe.result))
    if type(raw) is not MeshAdaptationResult or raw.transition is None:
        raise TypeError("Stored layer adaptation lost its actual transition owner.")
    if (
        raw.result_id != recipe.expected_result_id
        or not _same_model_content(raw.source, source)
        or not _same_model_content(raw.target, target)
    ):
        raise ValueError(
            "Stored mixed adaptation differs from its authenticated endpoints."
        )
    request = restore_model_archive_value(recipe.request)
    if type(recipe.policy) is not MixedAdaptationPolicyArchiveRecipe:
        raise TypeError("Stored adaptation policy has the wrong owner.")
    policy = restore_mixed_adaptation_policy(recipe.policy, association_transfer)
    hierarchy = restore_model_archive_value(raw.hierarchy)
    geometry = _restore_layer_geometry_transition(
        raw.transition.geometry_transition, source, target
    )
    return MeshAdaptationResult.from_stored_fields(
        raw,
        source=source,
        target=target,
        policy=policy,
        request=request,
        geometry_transition=geometry,
        hierarchy=hierarchy,
        expected_result_id=recipe.expected_result_id,
        _computed_layer_root=computed_root,
    )


def _restore_layer_core_accepted_lifecycle(
    initial_recipe: LayerCoreAcceptedResultArchiveRecipe,
    refined_recipe: LayerCoreAcceptedResultArchiveRecipe,
    adaptation_recipe: LayerCoreAcceptedAdaptationArchiveRecipe,
    source: Any,
    specification: Any,
    /,
) -> tuple[Any, Any, Any, Any]:
    """Restore independently checked endpoints with one operation-local root proof."""
    from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
    from .._result import CellMeshingResult

    parent_embeddings: list[Any] = []
    initial, computed_root = _restore_layer_core_accepted_result(
        initial_recipe,
        source,
        specification,
        None,
        computed_embedding_out=parent_embeddings,
    )
    if initial.result_id != adaptation_recipe.source_result_id:
        raise ValueError("Stored mixed adaptation names a different source endpoint.")
    operation_specification = (
        specification if computed_root is None else computed_root.specification
    )
    domain = source.mapped_domain
    stored_target = refined_recipe.result
    if type(stored_target) is not CellMeshingResult:
        raise TypeError("Layer snapshot lost its actual accepted result.")
    restriction = stored_target.geometry.restriction_source
    parent_embedding = (
        parent_embeddings[0]
        if parent_embeddings
        and domain is not None
        and restriction is not None
        and (
            restriction.source_geometry_id != domain.reference_geometry_id
            or restriction.source_topology_id != domain.reference_mesh.topology_id
        )
        else None
    )
    target, target_root = _restore_layer_core_accepted_result(
        refined_recipe,
        source,
        operation_specification,
        computed_root,
        validated_chart_parent_embedding=parent_embedding,
        source_geometry=initial.geometry,
    )
    if computed_root is not None and target_root is not computed_root:
        raise ValueError("Layer endpoints did not retain the same computed root.")
    transfer = NativeLayerCoreAssociationTransfer(source, operation_specification)
    if computed_root is not None and domain is not None:
        root = target.layer_core_root_geometry
        if (
            root is not computed_root.root
            or transfer.source is not source
            or transfer.specification is not operation_specification
            or target.certification is None
            or target.certification.inputs.feature_source is not source
            or target.certification.inputs.source is not source.fidelity_source
            or target.certification.inputs.fidelity_witness is None
            or target.certification.inputs.layer_core_root_geometry is not root
            or root.specification is not operation_specification
            or root.reference_mesh is None
            or target.layer_core_overlap_stencils is not None
            or target.layer_core_column_certification is not None
        ):
            raise ValueError("Restored mapped transition lost its actual source or root.")
        computed_root.require(
            source, operation_specification, root.mesh, root.geometry, root
        )
    else:
        _require_layer_root_transfer(target, transfer, computed_root=computed_root)
    adaptation = _restore_layer_core_accepted_adaptation(
        adaptation_recipe, initial, target, transfer, computed_root
    )
    return initial, target, adaptation, transfer


def _restore_declarative_layer_recipe(item: Any, _restore: RestoreContext, /) -> Any:
    """Return a declarative layer replay recipe unchanged for its replay API."""
    return item


def register_archive_types() -> None:
    """Register boundary-layer, layer/core, and archive-column types."""
    from ..._archive_columns import (
        ExactTensorArchiveRecipe,
        IntegerRowsArchiveRecipe,
        StaticColumnArchiveRecipe,
        TextColumnArchiveRecipe,
        TextRowsArchiveRecipe,
    )
    from .._archive_layer_columns import (
        ExactExpressionRowsArchiveRecipe,
        ImplicitChartRowsArchiveRecipe,
        LayerRecordArchiveRecipe,
    )
    from .._boundary_layer import (
        BoundaryLayerEvidence,
        BoundaryLayerMesh,
        BoundaryLayerPolicy,
    )
    from .._controls import BoundaryLayerCollisionPolicy
    from .._layer_core_carrier_witness import NativeLayerCoreCarrierWitness
    from .._layer_core_root_geometry import LayerCoreRootGeometry
    from .._layer_core_subdivision import (
        NearestWallPointEvidence,
        OverlapSourceStencils,
        RefinedColumnCertification,
        RefinedColumnEvidence,
    )
    from .._layer_curving_records import (
        LayerColumnProjectionIdentity,
        LayerCurvingImplicitRootTrace,
        LayerCurvingMappedChartTrace,
        LayerCurvingProjectionTrace,
        LayerCurvingSourceEvidence,
    )

    _register_artifact_types(
        (
            ("phydrax.model.archive", NativeLayerCoreAuthoringArchiveRecipe),
            ("phydrax.model.archive", LayerCoreAcceptedResultArchiveRecipe),
            ("phydrax.model.archive", LayerCoreAcceptedAdaptationArchiveRecipe),
            ("phydrax.model.archive", LayerCoreSourceReferenceArchiveRecipe),
            ("phydrax.model.archive", LayerCoreFidelitySourceReferenceArchiveRecipe),
            ("phydrax.model.archive", NativeLayerMappedBoundaryArchiveRecipe),
            ("phydrax.model.archive", StaticColumnArchiveRecipe),
            ("phydrax.model.archive", TextColumnArchiveRecipe),
            ("phydrax.model.archive", TextRowsArchiveRecipe),
            ("phydrax.model.archive", IntegerRowsArchiveRecipe),
            ("phydrax.model.archive", ExactTensorArchiveRecipe),
            ("phydrax.model.archive", ExactExpressionRowsArchiveRecipe),
            ("phydrax.model.archive", ImplicitChartRowsArchiveRecipe),
            ("phydrax.model.archive", LayerRecordArchiveRecipe),
            ("phydrax.meshing", LayerColumnProjectionIdentity),
            ("phydrax.meshing", LayerCurvingProjectionTrace),
            ("phydrax.meshing", LayerCurvingImplicitRootTrace),
            ("phydrax.meshing", LayerCurvingMappedChartTrace),
            ("phydrax.meshing", LayerCurvingSourceEvidence),
            ("phydrax.meshing", NativeLayerCoreCarrierWitness),
            ("phydrax.meshing", LayerCoreRootGeometry),
            ("phydrax.meshing", NearestWallPointEvidence),
            ("phydrax.meshing", OverlapSourceStencils),
            ("phydrax.meshing", RefinedColumnCertification),
            ("phydrax.meshing", RefinedColumnEvidence),
            ("phydrax.meshing", BoundaryLayerCollisionPolicy),
            ("phydrax.meshing", BoundaryLayerEvidence),
            ("phydrax.meshing", BoundaryLayerMesh),
            ("phydrax.meshing", BoundaryLayerPolicy),
        )
    )


def register_restore_handlers(register: TypeRegistrar, /) -> None:
    """Register declarative layer/core replay recipe handlers."""
    for recipe_type in (
        LayerCoreAcceptedResultArchiveRecipe,
        LayerCoreAcceptedAdaptationArchiveRecipe,
        NativeLayerCoreAuthoringArchiveRecipe,
    ):
        register(recipe_type, _restore_declarative_layer_recipe)
