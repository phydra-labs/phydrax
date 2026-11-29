#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Concrete adaptation route executors and top-level execution dispatch."""

from __future__ import annotations

import dataclasses
import time
from fractions import Fraction
from typing import Any

import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._geometry_predicates import resolve_host_predicate_mode
from ...discretization import (
    CellGeometrySpec,
    CellMesh,
)
from ...discretization._cell_geometry_transition_types import CellGeometryTransition
from ...discretization._nested_reference_types import ReferenceCellMapWitnesses
from ...discretization.fem import (
    balanced_hp_refinement_ids,
    coarsen_tensor_hp_cells,
    FiniteElementHPEpoch,
    FiniteElementHPLineage,
    lagrange_element,
    refine_tensor_hp_cells,
)
from ...geometry._source_boundary_records import (
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
)
from ...geometry.implicit._analytic_profile import AnalyticImplicitProfile
from ...geometry.implicit._tubular_projection_coverage import (
    TubularProjectionBoundaryWitness,
    TubularProjectionCoverageTransportWitness,
)
from .._association import (
    AssociationTransfer,
    BRepAssociationTransfer,
)
from .._bisection import BisectionHierarchy
from .._canonical import certify_cell_mesh
from .._device_metric import DeviceMetricEvidence
from .._implicit_association_transfer import ImplicitAssociationTransfer
from .._lineage import (
    CellMeshTransition,
    EntityLineage,
    EntityLineageKind,
    MeshLineage,
    MeshTransitionKind,
    VertexInterpolationStencil,
)
from .._local_metric import (
    execute_local_metric_adaptation,
    LocalMetricEvidence,
    LocalMetricOutcome,
)
from .._metric import MeshMetricField
from .._mixed_adaptation import (
    adapt_mixed_mesh,
    MixedAdaptationHierarchy,
    MixedAdaptationOutcome,
)
from .._organization import MeshLabel
from .._polyhedral_adaptation import (
    adapt_polyhedral_mesh,
    PolyhedralAdaptationOperation,
    PolyhedralAdaptationRequest,
)
from .._result import CellMeshingResult
from .._scope import (
    MeshingEntityKind,
    MeshingScope,
)
from .._surface_metric import SurfaceMetricStatus
from .._surface_metric_controller import SurfaceMetricController
from .._tetra_metric import (
    execute_tetra_metric_adaptation,
    strict_plain_tetra_metric_noop,
    TetraMetricEvidence,
    TetraMetricOutcome,
    TetraMetricStatus,
)
from .._topology_edit import (
    assemble_topology_edit,
    bind_periodic_topology_edit,
    CellTopologyEdit,
    entity_keys,
)
from ..providers._mmg import MmgAdaptationResult
from ..providers._omega_h import OmegaHAdaptationResult
from ._contracts import (
    _AdaptationConstraints,
    _ExactSourceVertices2D,
    _layer_core_transfer_owner,
    _NativeTarget,
    _RouteOutcome,
    _unchanged,
    HPAdaptationEvidence,
    MarkedMeshAdaptation,
    MeshAdaptationResult,
    MeshAdaptationRoute,
    MeshAdaptationStatus,
    MetricMeshAdaptation,
    PreparedMeshAdaptation,
    RelocationMeshAdaptation,
)
from ._finalize import (
    _adaptation_result,
    _discard_exception_tracebacks,
    _extend_prior_volume_material_chain,
    _finalize_native,
    _inherited_organization,
    _inherited_scope,
)
from ._prepare import (
    _acceptance_audit_policy,
    _cell_classes,
    _closure_rows,
    _prepare_hp_adaptation_epoch,
    _protected_scope_rows,
)
from ._retarget import (
    _fidelity_premise,
    _identity_reference_maps_for_transition,
    _metric_exact_source_vertices,
    _renew_transition_certification_inputs,
    _retarget_source_boundary_chart_witness,
    _transition_geometry_record,
)


def _execute_bisection_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation):
        raise TypeError("Native bisection requires MarkedMeshAdaptation.")
    hierarchy = request.hierarchy
    if hierarchy is not None and not isinstance(hierarchy, BisectionHierarchy):
        raise TypeError("Native bisection hierarchy must be BisectionHierarchy or None.")
    policy = prepared.policy
    constraints = prepared.constraints
    from .. import _adaptation as _adaptation_pkg

    # Replay before constructing the coarsening forest and edit. Defer a
    # replay failure until an actual edit is known: an unchanged request
    # does not consume a source proof.
    validated_chart_parent = None
    chart_replay_error = None
    if np.asarray(request.coarsen_cell_ids).size:
        try:
            validated_chart_parent = _adaptation_pkg._validated_source_chart_parent(
                prepared.source
            )
        except (ValueError, TypeError, RuntimeError) as error:
            _discard_exception_tracebacks(error)
            chart_replay_error = error
    outcome = _adaptation_pkg.execute_bisection(
        prepared.source.mesh,
        np.asarray(request.refine_cell_ids, dtype=np.int64),
        np.asarray(request.coarsen_cell_ids, dtype=np.int64),
        hierarchy=hierarchy,
        compatibility=policy.compatibility,
        protected_edges=constraints.protected_edge_keys,
        protected_vertices=constraints.protected_vertex_ids,
        cell_classes=constraints.cell_classes,
        facet_classes=constraints.facet_classes,
        periodic_edge_lock=request.periodic_edge_lock,
    )
    evidence = outcome.evidence
    refined = evidence.bisections > 0 or evidence.uniform_refinement_applied
    coarsened = evidence.coarsened_vertices > 0
    partial = (
        np.asarray(evidence.rejected_refinement_ids).size > 0
        or np.asarray(evidence.rejected_coarsening_ids).size > 0
    )
    if not refined and not coarsened:
        return _unchanged(
            prepared,
            evidence,
            outcome.hierarchy,
            status=MeshAdaptationStatus.PARTIAL
            if partial
            else MeshAdaptationStatus.UNCHANGED,
        )
    if chart_replay_error is not None:
        raise chart_replay_error
    match (refined, coarsened):
        case (True, False):
            kind = MeshTransitionKind.REFINE
        case (False, True):
            kind = MeshTransitionKind.COARSEN
        case _:
            kind = MeshTransitionKind.REMESH
    native = _finalize_native(
        prepared,
        outcome.edit,
        kind,
        conservative=not coarsened,
        validated_chart_parent=validated_chart_parent,
        periodic_edge_lock=request.periodic_edge_lock,
        refinement_parent_cell_ids=outcome.refinement_parent_cell_global_ids,
        refinement_source_edge_ids=outcome.refinement_source_edge_global_ids,
        refinement_edge_vertex_ids=outcome.refinement_edge_vertex_ids,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        evidence,
        outcome.hierarchy,
    )


def _mixed_execution_state(
    outcome: MixedAdaptationOutcome, /
) -> tuple[bool, bool, bool, bool]:
    """Derive the native mixed route's status from its actual outcome evidence."""
    evidence = outcome.evidence
    refinement_rejected = not np.all(
        np.isin(evidence.requested_refine_cell_ids, evidence.refined_cell_ids)
    )
    partial = bool(evidence.rejected_coarsening_ids.size) or refinement_rejected
    refined = bool(evidence.refined_cell_ids.size) or bool(evidence.closure_cell_ids.size)
    coarsened = bool(evidence.coarsened_cell_ids.size)
    schedule_changed = bool(evidence.schedule_changed_cell_ids.size)
    return bool(partial), refined, coarsened, schedule_changed


def _mixed_transition_kind(refined: bool, coarsened: bool, /) -> MeshTransitionKind:
    match (refined, coarsened):
        case (True, False):
            return MeshTransitionKind.REFINE
        case (False, True):
            return MeshTransitionKind.COARSEN
        case _:
            return MeshTransitionKind.REMESH


def _mixed_route_outcome(
    outcome: MixedAdaptationOutcome, native: _NativeTarget, partial: bool, /
) -> _RouteOutcome:
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        outcome.evidence,
        outcome.hierarchy,
        outcome.cell_content_transfer,
    )


def _resume_certified_mixed_outcome(
    prepared: PreparedMeshAdaptation,
    outcome: MixedAdaptationOutcome,
    edit: CellTopologyEdit,
    target: CellMeshingResult,
    lineage: MeshLineage,
    stencil: VertexInterpolationStencil,
    transition_geometry: CellGeometryTransition,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    started: float,
    /,
) -> MeshAdaptationResult:
    """Continue the mixed owner's post-certification phase from actual retained data.

    The saved edit is independently reassembled and rebound; the supplied
    target, exact transition, lineage and stencil must be its actual contents.
    ``started`` is the measured start of this continuation, not a fabricated
    duration for the earlier interrupted operation.
    """
    from ...geometry._mesh_certificates import _same_tree_content

    if (
        type(prepared) is not PreparedMeshAdaptation
        or prepared.policy.route is not MeshAdaptationRoute.NATIVE_MIXED
        or type(outcome) is not MixedAdaptationOutcome
        or type(edit) is not CellTopologyEdit
        or type(target) is not CellMeshingResult
        or type(lineage) is not MeshLineage
        or type(stencil) is not VertexInterpolationStencil
        or type(transition_geometry) is not CellGeometryTransition
    ):
        raise TypeError("Saved mixed continuation requires its exact canonical owners.")
    rebuilt_prepared = PreparedMeshAdaptation(
        prepared.source,
        prepared.request,
        prepared.policy,
        prepared.constraints,
        prepared.prior_transition,
        prepared.material_reference,
    )
    if not _same_tree_content(rebuilt_prepared, prepared):
        raise ValueError(
            "Saved mixed preparation differs from its canonical owner fields."
        )
    if not _same_tree_content(edit, outcome.edit._replace(coordinates=edit.coordinates)):
        raise ValueError("Saved mixed edit differs from its original native outcome.")
    source = prepared.source
    if target.certification is None:
        raise ValueError("Saved mixed continuation requires a certified target.")
    target.certification.require_current(target.mesh, target.geometry)
    transition_geometry.require_bound(
        source.mesh, source.geometry, target.mesh, target.geometry
    )
    if not (
        (not reference_maps and transition_geometry.reference_map is None)
        or _same_tree_content(reference_maps, transition_geometry.reference_map)
    ):
        raise ValueError(
            "Saved mixed reference maps differ from their actual transition."
        )
    rebuilt_mesh, rebuilt_lineage, rebuilt_stencil = assemble_topology_edit(
        source.mesh,
        edit,
        numeric_version=target.mesh.numeric_version,
        bind_periodic=source.mesh.periodic_topology is None,
    )
    if source.mesh.periodic_topology is not None:
        topology = target.mesh.periodic_topology
        if topology is None:
            raise ValueError("Saved mixed target lost its actual periodic quotient.")
        rebuilt_mesh, rebuilt_lineage, rebuilt_stencil = bind_periodic_topology_edit(
            source.mesh,
            rebuilt_mesh,
            rebuilt_stencil,
            edit,
            topology,
            exact_coordinate_source=topology.exact_coordinate_source,
        )
    if (
        not _same_tree_content(rebuilt_mesh, target.mesh)
        or not _same_tree_content(rebuilt_lineage, lineage)
        or not _same_tree_content(rebuilt_stencil, stencil)
    ):
        raise ValueError(
            "Saved mixed target, lineage or stencil differs from its actual edit."
        )
    partial, refined, coarsened, schedule_changed = _mixed_execution_state(outcome)
    if not refined and not coarsened and not schedule_changed:
        raise ValueError(
            "A saved changed target requires an actual changed mixed outcome."
        )
    kind = _mixed_transition_kind(refined, coarsened)
    from .. import _adaptation as _adaptation_pkg

    # These are the native mixed route's fixed arguments in _execute_mixed_route;
    # surface metric relocation is a different route and cannot enter here.
    native = _adaptation_pkg._finish_certified_native_target(
        prepared,
        rebuilt_mesh,
        target,
        kind,
        rebuilt_lineage,
        rebuilt_stencil,
        transition_geometry,
        reference_maps,
        edit.coarsening,
        conservative=False,
        linear_transfer=True,
        surface_chart_witness=None,
    )
    return _adaptation_result(
        prepared, _mixed_route_outcome(outcome, native, partial), started
    )


def _execute_mixed_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation):
        raise TypeError("NATIVE_MIXED requires MarkedMeshAdaptation.")
    hierarchy = request.hierarchy
    if hierarchy is not None and not isinstance(hierarchy, MixedAdaptationHierarchy):
        raise TypeError(
            "NATIVE_MIXED hierarchy must be MixedAdaptationHierarchy or None."
        )
    mesh = prepared.source.mesh
    constraints = prepared.constraints
    protected_cells = _protected_scope_rows(mesh, prepared.policy.protected_scopes, 3)
    protected_faces = _protected_scope_rows(mesh, prepared.policy.protected_scopes, 2)
    root_mesh = (
        None
        if prepared.source.layer_core_root_geometry is None
        else prepared.source.layer_core_root_geometry.mesh
    )
    layer_owner = _layer_core_transfer_owner(prepared.policy.association_transfer)
    if (
        root_mesh is None
        and layer_owner is not None
        and layer_owner.source.mapped_domain is not None
    ):
        root_mesh = layer_owner.source.mapped_domain.reference_mesh
    if root_mesh is None and prepared.material_reference is not None:
        restriction = prepared.source.geometry.restriction_source
        candidate = prepared.material_reference.root_mesh
        if restriction is None or restriction.source_topology_id == candidate.topology_id:
            root_mesh = candidate
    outcome = adapt_mixed_mesh(
        mesh,
        refine_cell_ids=np.asarray(request.refine_cell_ids, dtype=np.int64),
        coarsen_cell_ids=np.asarray(request.coarsen_cell_ids, dtype=np.int64),
        hierarchy=hierarchy,
        cell_classes=constraints.cell_classes,
        protected_vertex_ids=constraints.protected_vertex_ids,
        protected_cell_ids=np.asarray(mesh.entity_set(3).entity_ids)[protected_cells],
        protected_edge_keys=constraints.protected_edge_keys,
        protected_face_keys=entity_keys(mesh, 2)[protected_faces],
        layer_columns=request.layer_columns,
        periodic_edge_lock=request.periodic_edge_lock,
        source_geometry=prepared.source.geometry,
        root_mesh=root_mesh,
    )
    evidence = outcome.evidence
    partial, refined, coarsened, schedule_changed = _mixed_execution_state(outcome)
    if not refined and not coarsened and not schedule_changed:
        return _unchanged(
            prepared,
            evidence,
            outcome.hierarchy,
            status=MeshAdaptationStatus.PARTIAL
            if partial
            else MeshAdaptationStatus.UNCHANGED,
        )
    kind = _mixed_transition_kind(refined, coarsened)
    native = _finalize_native(
        prepared,
        outcome.edit,
        kind,
        conservative=False,
        mixed_outcome=outcome,
    )
    return _mixed_route_outcome(outcome, native, partial)


def _target_metric(
    metric: MeshMetricField, target: CellMesh, values: np.ndarray, /
) -> MeshMetricField:
    vertices = target.entity_set(0)
    identifiers = np.asarray(target.vertex_global_ids, dtype=np.int64)
    order = np.argsort(identifiers, kind="stable")
    return MeshMetricField(
        MeshingScope(
            target.mesh_id,
            target.numeric_version,
            MeshingEntityKind.MESH,
            0,
            vertices.entity_set_id,
            identifiers,
        ),
        np.asarray(values, dtype=np.float64)[order],
        minimum_size=metric.minimum_size,
        maximum_size=metric.maximum_size,
        maximum_anisotropy=metric.maximum_anisotropy,
    )


def _metric_status(
    evidence: LocalMetricEvidence | DeviceMetricEvidence, topology: bool, /
) -> MeshAdaptationStatus:
    if evidence.converged:
        return MeshAdaptationStatus.COMPLETE
    if isinstance(evidence, LocalMetricEvidence) and evidence.rejected_uncertain:
        return MeshAdaptationStatus.NUMERICAL_STOP
    if evidence.stalled:
        return MeshAdaptationStatus.STALLED if topology else MeshAdaptationStatus.COMPLETE
    return MeshAdaptationStatus.NUMERICAL_STOP


def _prepare_exact_source_2d(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[tuple[Fraction, ...], ...] | None, _ExactSourceVertices2D | None]:
    if mesh.periodic_topology is not None:
        return None, None
    points = np.asarray(mesh.coordinates, dtype=np.float64)
    if (
        geometry.source_map is None
        and geometry.exact_coordinate_bank is None
        and geometry.restriction_source is None
        and all(block.cell_kind == "triangle" for block in mesh.blocks)
    ):
        nodal = lagrange_element("triangle", 1)
        elements, routes, coordinates = geometry.resolve(mesh)
        if np.array_equal(np.asarray(coordinates, dtype=np.float64), points) and all(
            element is nodal
            and np.array_equal(np.asarray(route), np.asarray(block.vertices))
            for block, element, route in zip(mesh.blocks, elements, routes, strict=True)
        ):
            covered = np.zeros(points.shape[0], dtype=np.bool_)
            for block in mesh.blocks:
                covered[np.asarray(block.vertices)] = True
            if not np.all(covered):
                raise ValueError(
                    "Exact source geometry does not cover every metric vertex."
                )
            return None, _ExactSourceVertices2D(points, None)
    exact_rows = _metric_exact_source_vertices(mesh, geometry)
    return exact_rows, _ExactSourceVertices2D(points, exact_rows)


def _construct_metric_edit(
    prepared: PreparedMeshAdaptation, /
) -> tuple[LocalMetricOutcome, _ExactSourceVertices2D | None]:
    request = prepared.request
    policy = prepared.policy
    constraints = prepared.constraints
    topology = isinstance(request, MetricMeshAdaptation)
    authored_exact, exact_source = _prepare_exact_source_2d(
        prepared.source.mesh, prepared.source.geometry
    )
    outcome = execute_local_metric_adaptation(
        prepared.source.mesh,
        constraints.metric_values,
        cell_classes=constraints.cell_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        predicate_mode=resolve_host_predicate_mode(policy.predicate_mode),
        topology_operations=topology,
        relocation=policy.relocation,
        exact_source_points=authored_exact,
    )
    return outcome, exact_source


def _finish_metric_route(
    prepared: PreparedMeshAdaptation,
    outcome: LocalMetricOutcome,
    exact_source: _ExactSourceVertices2D | None,
    /,
) -> _RouteOutcome:
    request = prepared.request
    topology = isinstance(request, MetricMeshAdaptation)
    evidence = outcome.evidence
    status = _metric_status(evidence, topology)
    applied = (
        evidence.splits
        + evidence.collapses
        + evidence.flips
        + evidence.relocations
        + evidence.retriangulations
    )
    if applied == 0:
        # Retain whether the unchanged source satisfied the request or a
        # numerical/geometry obstruction prevented progress.
        return _unchanged(prepared, evidence, None, status=status)
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        exact_source_vertices=None if exact_source is None else exact_source.rows,
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        # ty: ignore[unresolved-attribute]
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        evidence,
        None,
    )


def _execute_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    outcome, exact_source = _construct_metric_edit(prepared)
    return _finish_metric_route(prepared, outcome, exact_source)


def _execute_tetra_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MetricMeshAdaptation):
        raise TypeError("The 3D tetra metric route requires MetricMeshAdaptation.")
    outcome = _construct_tetra_metric_edit(prepared, request)
    return _finish_tetra_metric_route(prepared, request, outcome)


def _plain_tetra_metric_controls(
    mesh: CellMesh, constraints: _AdaptationConstraints, /
) -> bool:
    if mesh.topological_dimension != 3:
        return False
    banks = (
        (constraints.cell_classes, mesh.entity_set(3).count, np.int64),
        (constraints.facet_classes, mesh.entity_set(2).count, np.int64),
        (constraints.edge_classes, mesh.entity_set(1).count, np.int64),
        (constraints.protected_edge_mask, mesh.entity_set(1).count, np.bool_),
        (constraints.fixed_vertex_mask, mesh.entity_set(0).count, np.bool_),
    )
    return all(
        bank.shape == (count,) and bank.dtype == dtype and not np.any(bank)
        for bank, count, dtype in banks
    )


def _construct_tetra_metric_edit(
    prepared: PreparedMeshAdaptation, request: MetricMeshAdaptation, /
) -> TetraMetricOutcome | TetraMetricEvidence:
    policy = prepared.policy
    constraints = prepared.constraints
    predicate_mode = resolve_host_predicate_mode(policy.predicate_mode)
    if _plain_tetra_metric_controls(prepared.source.mesh, constraints):
        unchanged = strict_plain_tetra_metric_noop(
            prepared.source, constraints.metric_values
        )
        if unchanged is not None:
            return unchanged
    return execute_tetra_metric_adaptation(
        prepared.source,
        constraints.metric_values,
        cell_classes=constraints.cell_classes,
        facet_classes=constraints.facet_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        predicate_mode=predicate_mode,
        topology_operations=True,
        relocation=policy.relocation,
        accepted_minimum_length=request.accepted_minimum_length,
    )


def _finish_tetra_metric_route(
    prepared: PreparedMeshAdaptation,
    request: MetricMeshAdaptation,
    outcome: TetraMetricOutcome | TetraMetricEvidence,
    /,
) -> _RouteOutcome:
    evidence = outcome if isinstance(outcome, TetraMetricEvidence) else outcome.evidence
    match evidence.status:
        case TetraMetricStatus.COMPLETE:
            status = MeshAdaptationStatus.COMPLETE
        case TetraMetricStatus.STALLED:
            status = MeshAdaptationStatus.STALLED
        case TetraMetricStatus.NUMERICAL_STOP:
            status = MeshAdaptationStatus.NUMERICAL_STOP
    applied = (
        evidence.splits
        + evidence.collapses
        + evidence.flips23
        + evidence.flips32
        + evidence.ring_reconnections
        + evidence.relocations
        + evidence.retriangulations
    )
    if applied == 0:
        return _unchanged(prepared, evidence, None, status=status)
    if isinstance(outcome, TetraMetricEvidence):
        raise RuntimeError("A tetrahedral no-op cannot report applied edits.")
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        exact_source_vertices=outcome.exact_source_vertices,
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        evidence,
        None,
    )


def _execute_surface_metric_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
        raise TypeError("NATIVE_METRIC_SURFACE requires a metric or relocation request.")
    policy = prepared.policy
    constraints = prepared.constraints
    implicit_profile = None
    if prepared.source.surface_source is None:
        transfer = policy.association_transfer
        if not isinstance(transfer, ImplicitAssociationTransfer):
            raise TypeError(
                "Implicit surface metric adaptation requires ImplicitAssociationTransfer."
            )
        implicit_profile = transfer.profile
    controller = SurfaceMetricController(
        prepared.source,
        constraints.metric_values,
        resolve_host_predicate_mode(policy.predicate_mode),
        topology_operations=isinstance(request, MetricMeshAdaptation),
        relocation=policy.relocation,
        cell_classes=constraints.cell_classes,
        edge_classes=constraints.edge_classes,
        protected_edges=constraints.protected_edge_mask,
        fixed_vertices=constraints.fixed_vertex_mask,
        implicit_profile=implicit_profile,
    )
    outcome = controller.stage()
    match outcome.status:
        case SurfaceMetricStatus.COMPLETE:
            status = MeshAdaptationStatus.COMPLETE
        case SurfaceMetricStatus.STALLED:
            status = MeshAdaptationStatus.STALLED
        case SurfaceMetricStatus.NUMERICAL_STOP:
            status = MeshAdaptationStatus.NUMERICAL_STOP
    evidence = outcome
    applied = outcome.splits + outcome.collapses + outcome.flips + outcome.relocations
    if applied == 0:
        return _unchanged(prepared, evidence, None, status=status)
    native = _finalize_native(
        prepared,
        outcome.edit,
        MeshTransitionKind.REMESH,
        conservative=False,
        surface_metric_outcome=outcome,
    )
    surface_chart_witness = native.surface_chart_witness
    if surface_chart_witness is None:
        raise ValueError("Surface metric finalization lost its target chart witness.")
    outcome = outcome._replace(
        geometry=outcome.geometry._replace(target_chart_witness=surface_chart_witness)
    )
    return _RouteOutcome(
        status,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        _target_metric(request.metric, native.target.mesh, outcome.metric),
        outcome,
        None,
        surface_chart_witness=surface_chart_witness,
    )


def _unknown_lineage(source: CellMesh, target: CellMesh, /) -> MeshLineage:
    """Provider remeshing: every target entity created, every source entity deleted."""

    records = []
    for dimension in range(source.topological_dimension + 1):
        source_entities = source.entity_set(dimension)
        target_entities = target.entity_set(dimension)
        empty = np.zeros((0,), dtype=np.int64)
        records.append(
            EntityLineage(
                dimension,
                source_entities.entity_set_id,
                target_entities.entity_set_id,
                empty,
                empty,
                np.zeros((0,), dtype=np.int32),
                created_target_ids=np.sort(np.asarray(target_entities.entity_ids)),
                deleted_source_ids=np.sort(np.asarray(source_entities.entity_ids)),
            )
        )
    return MeshLineage(source.topology_id, target.topology_id, tuple(records))


def _provider_outcome(
    prepared: PreparedMeshAdaptation,
    target: CellMeshingResult,
    metric: MeshMetricField | None,
    evidence: MmgAdaptationResult | OmegaHAdaptationResult,
    /,
) -> _RouteOutcome:
    source = prepared.source
    lineage = _unknown_lineage(source.mesh, target.mesh)
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        MeshTransitionKind.REMESH,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.COMPLETE,
        target,
        transition,
        lineage,
        None,
        None,
        metric,
        evidence,
        None,
    )


def _provider_association_transfer(
    transfer: AssociationTransfer | None, /
) -> BRepAssociationTransfer | None:
    if transfer is None or isinstance(transfer, BRepAssociationTransfer):
        return transfer
    raise TypeError("Provider routes require BRepAssociationTransfer.")


def _is_power_provider_label(name: str, /) -> bool:
    return name in ("interface", "internal_sheet", "internal_curve") or name.startswith(
        ("power-site:", "power-site-parent:", "power-component:")
    )


def _execute_polyhedral_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, PolyhedralAdaptationRequest):
        raise TypeError("NATIVE_POLYHEDRAL requires PolyhedralAdaptationRequest.")
    source = prepared.source
    mesh = source.mesh
    republish_regeneration = (
        request.operation is PolyhedralAdaptationOperation.REGENERATE
        and bool(source.attributes or source.associations)
    )
    protected_scopes = prepared.policy.protected_scopes
    protected_cells = _protected_scope_rows(mesh, protected_scopes, 3)
    protected_faces = _protected_scope_rows(mesh, protected_scopes, 2)
    if protected_cells.size:
        protected_faces = np.unique(
            np.concatenate((protected_faces, _closure_rows(mesh, 3, protected_cells, 2)))
        )
    protected_edges = _protected_scope_rows(mesh, protected_scopes, 1)
    if protected_faces.size:
        protected_edges = np.unique(
            np.concatenate((protected_edges, _closure_rows(mesh, 2, protected_faces, 1)))
        )
    protected_vertices = _protected_scope_rows(mesh, protected_scopes, 0)
    if protected_edges.size:
        protected_vertices = np.unique(
            np.concatenate(
                (protected_vertices, _closure_rows(mesh, 1, protected_edges, 0))
            )
        )
    user_labels = (
        tuple(
            label for label in source.labels if not _is_power_provider_label(label.name)
        )
        if republish_regeneration
        else ()
    )
    certification_inputs = (
        None if source.certification is None else source.certification.inputs
    )
    source_coverage_witness = (
        None
        if certification_inputs is None
        else certification_inputs.source_coverage_witness
    )
    source_distance_witness = None
    source_coverage_profile = None
    if source_coverage_witness is not None:
        if not isinstance(
            source_coverage_witness,
            (
                TubularProjectionBoundaryWitness,
                TubularProjectionCoverageTransportWitness,
            ),
        ):
            raise ValueError(
                "Polyhedral coverage renewal transports only tubular-projection coverage."
            )
        if certification_inputs is None or not isinstance(
            certification_inputs.fidelity_witness, SourceBoundaryDistanceWitness
        ):
            raise ValueError(
                "Polyhedral coverage renewal requires a retained source distance witness."
            )
        if not isinstance(certification_inputs.domain, AnalyticImplicitProfile):
            raise ValueError(
                "Polyhedral coverage renewal requires its retained analytic profile."
            )
        source_distance_witness = certification_inputs.fidelity_witness
        source_coverage_profile = certification_inputs.domain
    outcome = adapt_polyhedral_mesh(
        mesh,
        request,
        source_geometry=source.geometry,
        cell_classes=(
            _cell_classes(
                mesh,
                (
                    *(zone.scope for zone in source.zones),
                    *(
                        label.scope
                        for label in user_labels
                        if label.scope.entity_dimension == 3
                    ),
                ),
            )
            if republish_regeneration
            else prepared.constraints.cell_classes
        ),
        protected_vertex_ids=np.asarray(mesh.entity_set(0).entity_ids)[
            protected_vertices
        ],
        protected_edge_ids=np.asarray(mesh.entity_set(1).entity_ids)[protected_edges],
        protected_face_ids=np.asarray(mesh.entity_set(2).entity_ids)[protected_faces],
        protected_cell_ids=np.asarray(mesh.entity_set(3).entity_ids)[protected_cells],
        source_coverage_witness=source_coverage_witness,
        source_distance_witness=source_distance_witness,
        source_coverage_profile=source_coverage_profile,
    )
    evidence = outcome.evidence
    if not evidence.changed_cell_ids.size:
        return _unchanged(
            prepared, evidence, outcome.hierarchy, status=MeshAdaptationStatus.UNCHANGED
        )
    if republish_regeneration:
        from ..._meshcore import meshcore_identity
        from .._canonical import _accept_native_construction, _NATIVE_PROVIDER
        from ..providers._native import NativeMeshingProvider
        from ..providers._native_options import NativeMeshingOptions
        from ..providers._native_polyhedral import _PreparedNativePolyhedral

        if (
            outcome.construction is None
            or request.regeneration_source is None
            or request.volume_specification is None
        ):
            raise ValueError("Regeneration omitted its authored construction.")
        plan = NativeMeshingProvider(
            NativeMeshingOptions(
                "plc_restricted_power",
                polyhedral_schedule=request.schedule,
            )
        ).plan(
            request.regeneration_source,
            request.volume_specification,
            coordinate_contract=source.coordinate_contract,
        )
        if not isinstance(plan.prepared, _PreparedNativePolyhedral):
            raise TypeError("Regeneration requires the native polyhedral publisher.")
        construction = plan.prepared.publish(outcome.construction)
        if user_labels:
            published_names = {label.name for label in construction.organization.labels}
            inherited_user_labels: list[MeshLabel] = []
            for label in user_labels:
                if label.name in published_names:
                    raise ValueError(
                        f"Regenerated power publication already owns label {label.name!r}."
                    )
                inherited_user_labels.append(
                    MeshLabel(
                        label.name,
                        _inherited_scope(
                            label.scope,
                            outcome.lineage,
                            outcome.target_mesh,
                            label.name,
                        ),
                    )
                )
            construction = dataclasses.replace(
                construction,
                organization=dataclasses.replace(
                    construction.organization,
                    labels=(
                        *construction.organization.labels,
                        *inherited_user_labels,
                    ),
                ),
            )
        target = _accept_native_construction(
            construction,
            request.volume_specification,
            _NATIVE_PROVIDER,
            meshcore_identity(),
            canonical_fingerprint(
                {
                    "kind": "polyhedral-regeneration-publication",
                    "plan": plan.plan_id,
                    "request": request.request_id,
                    "construction": outcome.construction.construction_id,
                    "target_mesh": outcome.target_mesh.mesh_id,
                }
            ),
            plan.route,
        )
        from .. import _adaptation as _adaptation_pkg

        native = _adaptation_pkg._finish_certified_native_target(
            prepared,
            outcome.target_mesh,
            target,
            MeshTransitionKind.REMESH,
            outcome.lineage,
            outcome.vertex_stencil,
            None,
            (),
            None,
            conservative=False,
            linear_transfer=False,
            surface_chart_witness=None,
        )
    else:
        native = _finalize_native(
            prepared,
            outcome.edit,
            MeshTransitionKind.REMESH,
            conservative=False,
            polyhedral_outcome=outcome,
            coverage_renewal=outcome.coverage_renewal,
        )
    return _RouteOutcome(
        MeshAdaptationStatus.COMPLETE,
        native.target,
        native.transition,
        native.lineage,
        native.stencil,
        native.transfer,
        None,
        evidence,
        outcome.hierarchy,
        None,
        outcome.conservative_remap,
    )


def _execute_mmg_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    policy = prepared.policy
    provider = policy.provider
    # ty: ignore[unresolved-attribute]
    plan = provider.plan(
        prepared.source,
        # ty: ignore[unresolved-attribute]
        metric=prepared.request.metric,
        required=policy.protected_scopes,
        # ty: ignore[invalid-argument-type]
        options=policy.provider_options,
        audit_policy=policy.audit_policy,
        association_transfer=_provider_association_transfer(policy.association_transfer),
    )
    # ty: ignore[invalid-argument-type, missing-argument, unresolved-attribute]
    result = provider.execute(plan)
    # ty: ignore[unresolved-attribute]
    return _provider_outcome(prepared, result.mesh, result.metric, result)


def _execute_omega_h_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    policy = prepared.policy
    # ty: ignore[unresolved-attribute]
    result = policy.provider.execute(
        # ty: ignore[invalid-argument-type]
        prepared.source,
        # ty: ignore[too-many-positional-arguments, unresolved-attribute]
        prepared.request.metric,
        # ty: ignore[invalid-argument-type, unknown-argument]
        options=policy.provider_options,
        # ty: ignore[unknown-argument]
        association_transfer=_provider_association_transfer(policy.association_transfer),
    )
    # ty: ignore[unresolved-attribute]
    if result.target is None:
        raise ValueError("A serial Omega_h adaptation must return its target.")
    # ty: ignore[unresolved-attribute]
    return _provider_outcome(prepared, result.target, result.metric, result)


def project_hp_lineage(
    source: FiniteElementHPEpoch,
    target: FiniteElementHPEpoch,
    lineage: FiniteElementHPLineage,
    /,
) -> MeshLineage:
    """Project fixed-capacity hp slot lineage onto the epochs' active cell meshes."""

    if not isinstance(source, FiniteElementHPEpoch) or not isinstance(
        target, FiniteElementHPEpoch
    ):
        raise TypeError("source and target must be FiniteElementHPEpoch.")
    if not isinstance(lineage, FiniteElementHPLineage):
        raise TypeError("lineage must be FiniteElementHPLineage.")
    if (
        lineage.source_topology_id != source.topology.topology_id
        or lineage.target_topology_id != target.topology.topology_id
    ):
        raise ValueError("hp lineage endpoints do not match the supplied epochs.")
    valid = np.asarray(lineage.valid, dtype=np.bool_)
    source_slots = np.asarray(lineage.source_slots, dtype=np.int32)[valid]
    target_slots = np.asarray(lineage.target_slots, dtype=np.int32)[valid]
    source_ids = np.asarray(source.topology.cell_global_ids, dtype=np.int64)[source_slots]
    target_ids = np.asarray(target.topology.cell_global_ids, dtype=np.int64)[target_slots]
    kinds = np.full(source_ids.shape, int(EntityLineageKind.PRESERVED), dtype=np.int32)
    refinement = np.asarray(lineage.relation_mask("refinement"), dtype=np.bool_)[valid]
    coarsening = np.asarray(lineage.relation_mask("coarsening"), dtype=np.bool_)[valid]
    kinds[refinement] = int(EntityLineageKind.REFINED_FROM)
    kinds[coarsening] = int(EntityLineageKind.COARSENED_INTO)
    dimension = source.mesh.topological_dimension
    entities = EntityLineage(
        dimension,
        source.mesh.entity_set(dimension).entity_set_id,
        target.mesh.entity_set(dimension).entity_set_id,
        source_ids,
        target_ids,
        kinds,
    )
    return MeshLineage(source.mesh.topology_id, target.mesh.topology_id, (entities,))


def _complete_hp_parents(epoch: FiniteElementHPEpoch, marked: np.ndarray, /) -> Any:
    """Parents whose complete active leaf family is marked for coarsening."""

    topology = epoch.topology
    identifiers = np.asarray(topology.cell_global_ids, dtype=np.int64)
    active = np.asarray(topology.active, dtype=np.bool_)
    children = np.asarray(topology.child_slots, dtype=np.int64)
    child_valid = np.asarray(topology.child_valid, dtype=np.bool_)
    safe = np.where(child_valid, children, 0)
    leaf = ~np.any(child_valid[safe], axis=2)
    family = (
        np.asarray(topology.allocated, dtype=np.bool_)
        & ~active
        & (np.count_nonzero(child_valid, axis=1) == topology.child_capacity)
        & np.all(~child_valid | (active[safe] & leaf), axis=1)
    )
    chosen = family & np.all(~child_valid | np.isin(identifiers[safe], marked), axis=1)
    return identifiers[chosen]


def _execute_hp_route(prepared: PreparedMeshAdaptation, /) -> _RouteOutcome:
    request = prepared.request
    if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
        request.hierarchy, FiniteElementHPEpoch
    ):
        raise TypeError("HP execution requires its source-bound marked request.")
    epoch = request.hierarchy
    source = prepared.source
    refine = np.asarray(request.refine_cell_ids, dtype=np.int64)
    coarsen = np.asarray(request.coarsen_cell_ids, dtype=np.int64)
    if refine.size:
        closed, _ = balanced_hp_refinement_ids(epoch.topology, epoch.interfaces, refine)
        result = refine_tensor_hp_cells(
            epoch.topology,
            epoch.geometry,
            np.asarray(closed, dtype=np.int64),
        )
        kind = MeshTransitionKind.REFINE
        partial = False
    else:
        parents = _complete_hp_parents(epoch, coarsen)
        if parents.size == 0:
            return _unchanged(
                prepared,
                HPAdaptationEvidence(request, None, prepared.policy.protected_scopes),
                epoch,
                status=(
                    MeshAdaptationStatus.PARTIAL
                    if coarsen.size
                    else MeshAdaptationStatus.UNCHANGED
                ),
            )
        result = coarsen_tensor_hp_cells(epoch.topology, epoch.geometry, parents)
        kind = MeshTransitionKind.COARSEN
        covered = np.asarray(result.lineage.source_slots)[
            np.asarray(result.lineage.relation_mask("coarsening"), dtype=np.bool_)
        ]
        partial = covered.size != coarsen.size
    target_epoch = _prepare_hp_adaptation_epoch(
        epoch, result, prepared.prepared_id, source.mesh, prepared.policy.protected_scopes
    )
    mesh = target_epoch.mesh
    if source.attributes:
        raise ValueError(
            "The hp route has no exact attribute transfer for retained mesh scopes."
        )
    target_geometry = CellGeometrySpec.affine(mesh)
    # The transition epoch carries rebuilt concrete fields and trace constraints.
    lineage = project_hp_lineage(epoch, target_epoch, result.lineage)
    material_requested = prepared.material_reference is not None or (
        prepared.prior_transition is not None
        and (
            prepared.prior_transition.volume_material_chain is not None
            or prepared.prior_transition.material_reference is not None
        )
    )
    hp_reference_maps = (
        _identity_reference_maps_for_transition(source.mesh, mesh)
        if material_requested or source.layer_curving_evidence is not None
        else ()
    )
    hp_geometry_transition = (
        _transition_geometry_record(
            source, mesh, target_geometry, reference_maps=hp_reference_maps
        )
        if hp_reference_maps
        else None
    )
    layer_curving_evidence = None
    if source.layer_curving_evidence is not None:
        target_chart_witness = _retarget_source_boundary_chart_witness(
            source,
            mesh,
            target_geometry,
            lineage,
            source.layer_curving_evidence.chart_witness,
            reference_maps=hp_reference_maps,
        )
        from .._layer_curving import renew_layer_curving_source_evidence

        layer_curving_evidence = renew_layer_curving_source_evidence(
            source.layer_curving_evidence,
            source.mesh,
            source.geometry,
            mesh,
            target_geometry,
            target_chart_witness,
            lineage,
            hp_reference_maps,
        )
    renewed_inputs = _renew_transition_certification_inputs(
        source,
        mesh,
        target_geometry,
        lineage,
        reference_maps=hp_reference_maps,
        transition=hp_geometry_transition,
    )
    certification_inputs, validated_witnesses, cad_tables = (
        (None, (), ()) if renewed_inputs is None else renewed_inputs
    )
    patches, zones, labels, boundaries = _inherited_organization(source, mesh, lineage)
    association_transfer = prepared.policy.association_transfer
    if source.associations and association_transfer is None:
        raise ValueError(
            "The hp route needs an exact transfer for retained source associations."
        )
    associations = (
        cad_tables
        if cad_tables
        and type(association_transfer) is BRepAssociationTransfer
        and association_transfer.source_namespaces[0]
        == (cad_tables[0].source_id, cad_tables[0].source_revision)
        else association_transfer.propagate(
            source,
            lineage,
            mesh,
            vertex_stencil=None,
            geometry_transition=hp_geometry_transition,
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
        if association_transfer is not None and source.associations
        else ()
    )
    target = certify_cell_mesh(
        mesh,
        source.coordinate_contract,
        geometry=target_geometry,
        audit_policy=_acceptance_audit_policy(
            prepared.policy.audit_policy, certification_inputs
        ),
        certification_inputs=certification_inputs,
        validated_witnesses=validated_witnesses,
        fidelity_premise=_fidelity_premise(
            source, certification_inputs, hp_geometry_transition
        ),
        patches=patches,
        zones=zones,
        labels=labels,
        associations=associations,
        surface_source=source.surface_source,
        region_boundary_evidence=boundaries,
        planar_embedding=source.planar_embedding,
        layer_curving_evidence=layer_curving_evidence,
        validity_parent=None if certification_inputs is None else source.audit.validity,
    )
    if target.mesh.topology_id != mesh.topology_id:
        raise ValueError("Certification reordered the hp target topology.")
    material_chain = _extend_prior_volume_material_chain(
        prepared.prior_transition,
        source,
        target,
        lineage,
        material_reference=prepared.material_reference,
        reference_maps=hp_reference_maps,
        coordinate_transition=hp_geometry_transition,
    )
    transition = CellMeshTransition(
        source.mesh.mesh_id,
        source.mesh.topology_id,
        target,
        lineage,
        kind,
        geometry_transition=hp_geometry_transition,
        volume_material_chain=material_chain,
    )
    return _RouteOutcome(
        MeshAdaptationStatus.PARTIAL if partial else MeshAdaptationStatus.COMPLETE,
        target,
        transition,
        lineage,
        None,
        None,
        None,
        HPAdaptationEvidence(request, result, prepared.policy.protected_scopes),
        target_epoch,
    )


def execute_mesh_adaptation(prepared: PreparedMeshAdaptation, /) -> MeshAdaptationResult:
    """Execute exactly the prepared route and certify its target."""

    if not isinstance(prepared, PreparedMeshAdaptation):
        raise TypeError("prepared must be PreparedMeshAdaptation.")
    started = time.monotonic()
    match prepared.policy.route:
        case MeshAdaptationRoute.NATIVE_BISECTION:
            outcome = _execute_bisection_route(prepared)
        case MeshAdaptationRoute.NATIVE_MIXED:
            outcome = _execute_mixed_route(prepared)
        case MeshAdaptationRoute.NATIVE_POLYHEDRAL:
            outcome = _execute_polyhedral_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_2D:
            outcome = _execute_metric_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_SURFACE:
            outcome = _execute_surface_metric_route(prepared)
        case MeshAdaptationRoute.NATIVE_METRIC_3D:
            outcome = _execute_tetra_metric_route(prepared)
        case MeshAdaptationRoute.DEVICE_BISECTION:
            # Lazy: the device epoch module builds on this module's result types.
            from .._device_adaptation import _execute_device_bisection_route

            outcome = _execute_device_bisection_route(prepared)
        case MeshAdaptationRoute.DEVICE_METRIC_2D:
            from .._device_metric import _execute_device_metric_route

            outcome = _execute_device_metric_route(prepared)
        case MeshAdaptationRoute.MMG:
            outcome = _execute_mmg_route(prepared)
        case MeshAdaptationRoute.OMEGA_H:
            outcome = _execute_omega_h_route(prepared)
        case MeshAdaptationRoute.HP:
            outcome = _execute_hp_route(prepared)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")
    return _adaptation_result(prepared, outcome, started)
