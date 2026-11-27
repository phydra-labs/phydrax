#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scope resolution, route validation, material seed validation, and preparation."""

from __future__ import annotations

import dataclasses

import numpy as np

from ...discretization import (
    CellGeometrySpec,
    CellMesh,
    PolyhedralConnectivity,
)
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization.fem import (
    FiniteElementHPEpoch,
    FiniteElementHPRefinementResult,
    hp_active_cell_mesh,
)
from ...geometry._source_boundary_records import SourceBoundaryChartWitness
from ...geometry._volume_material_deformation import MaterialReferenceDeclaration
from ...geometry.implicit._analytic_profile import AnalyticImplicitProfile
from .._assembly import MeshPart
from .._association import (
    AssociationTransfer,
    GeometrySourceEntityRole,
)
from .._audit import (
    CellMeshAuditDisposition,
    CellMeshAuditPolicy,
)
from .._bisection import BisectionHierarchy
from .._canonical import canonicalize_cell_mesh
from .._certification_inputs import MeshCertificationInputs
from .._implicit_association_transfer import ImplicitAssociationTransfer
from .._layer_core_association_transfer import NativeLayerCoreAssociationTransfer
from .._layer_core_root_geometry import ComputedLayerCoreRoot
from .._lineage import CellMeshTransition
from .._marker_transfer import validate_cell_markers
from .._metric import MeshMetricField
from .._mixed_adaptation import MixedAdaptationHierarchy
from .._periodic import periodic_quotient_facet_cell_classes
from .._plc_association_transfer import PlcAssociationTransfer
from .._polyhedral_adaptation import (
    PolyhedralAdaptationOperation,
    PolyhedralAdaptationRequest,
)
from .._result import CellMeshingResult
from .._scope import (
    MeshingEntityKind,
    MeshingScope,
    resolve_mesh_scope,
    resolve_mesh_scope_rows,
)
from .._surface_association_transfer import SurfaceAssociationTransfer
from .._topology_edit import (
    entity_keys,
    key_rows,
)
from ._contracts import (
    _AdaptationConstraints,
    _cell_ids,
    _empty_constraints,
    MarkedMeshAdaptation,
    MeshAdaptationPolicy,
    MeshAdaptationRequest,
    MeshAdaptationRoute,
    MetricMeshAdaptation,
    PreparedMeshAdaptation,
    RelocationMeshAdaptation,
)
from ._retarget import _piecewise_linear_geometry


def _selected_rows(mesh: CellMesh, scope: MeshingScope, /) -> np.ndarray:
    return np.flatnonzero(np.asarray(resolve_mesh_scope(mesh, scope).mask))


def _protected_scope_rows(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], dimension: int, /
) -> np.ndarray:
    selected = tuple(
        _selected_rows(mesh, scope)
        for scope in scopes
        if scope.entity_dimension == dimension
    )
    if not selected:
        return np.zeros((0,), dtype=np.int64)
    return np.unique(np.concatenate(selected))


def _closure_rows(
    mesh: CellMesh, dimension: int, rows: np.ndarray, target: int, /
) -> np.ndarray:
    """Rows of the dimension-``target`` entities in the closure of selected rows."""

    for degree in range(dimension, target, -1):
        relation = mesh.topology.incidences[degree - 1].relation
        valid = np.asarray(relation.valid) & np.isin(
            np.asarray(relation.target_indices), rows
        )
        rows = np.unique(np.asarray(relation.source_indices)[valid])
    return rows


def _organization_scopes(source: CellMeshingResult, /) -> tuple[MeshingScope, ...]:
    return tuple(
        value.scope for value in (*source.patches, *source.zones, *source.labels)
    )


def _membership(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], dimension: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse entity-to-scope membership of one dimension, sorted by (row, column).

    Column ``c`` is the ``c``-th scope of ``dimension`` in ``scopes`` order; the
    pairs are the nonzeros of the entities x scopes membership matrix, which is
    never materialized: a reconstructed PLC carries one patch per source
    triangle, so that matrix grows as facets x triangles.
    """

    resolved = resolve_mesh_scope_rows(
        mesh, tuple(scope for scope in scopes if scope.entity_dimension == dimension)
    )
    if not resolved:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    rows = np.concatenate(resolved)
    columns = np.repeat(
        np.arange(len(resolved), dtype=np.int64), [value.size for value in resolved]
    )
    order = np.lexsort((columns, rows))
    return rows[order], columns[order]


def _row_classes(rows: np.ndarray, /) -> np.ndarray:
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    return inverse.reshape((-1,)).astype(np.int64)


def _membership_classes(
    leading: np.ndarray, membership: tuple[np.ndarray, np.ndarray], /
) -> np.ndarray:
    """``_row_classes`` of ``leading`` beside the 0/1 membership columns, kept sparse.

    ``np.unique`` ranks rows lexicographically. Between two membership rows the
    first differing column decides and its 1 ranks higher, so a row's
    membership orders as its ascending column sequence negated, an equal
    shorter prefix lower. Re-ranking (rank, next negated column) once per
    sequence position reproduces the dense inverse exactly in O(rows) memory.
    """

    classes = _row_classes(leading)
    rows, columns = membership
    if rows.size == 0:
        return classes
    position = np.arange(rows.size, dtype=np.int64) - np.searchsorted(rows, rows)
    absent = -int(np.max(columns)) - 1
    for depth in range(int(np.max(position)) + 1):
        at = position == depth
        step = np.full(classes.shape, absent, dtype=np.int64)
        step[rows[at]] = -columns[at]
        classes = _row_classes(np.column_stack((classes, step)))
    return classes


def _cell_classes(mesh: CellMesh, scopes: tuple[MeshingScope, ...], /) -> np.ndarray:
    """One class per distinct (block, cell-organization membership) combination."""

    dimension = mesh.topological_dimension
    membership = _membership(mesh, scopes, dimension)
    if len(mesh.blocks) == 1:
        leading = np.zeros((mesh.entity_set(dimension).count, 1), dtype=np.int64)
        return (
            leading[:, 0]
            if membership[0].size == 0
            else _membership_classes(leading, membership)
        )
    block_ids = np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks]
    )
    block_rows = np.concatenate(
        [
            np.full((block.cell_count,), index, dtype=np.int64)
            for index, block in enumerate(mesh.blocks)
        ]
    )
    cells = key_rows(block_ids[:, None], entity_keys(mesh, dimension))
    return _membership_classes(block_rows[cells][:, None], membership)


def _edge_classes(
    mesh: CellMesh, scopes: tuple[MeshingScope, ...], cell_classes: np.ndarray, /
) -> np.ndarray:
    """Planar feature classes: 0 for free interior edges, positive otherwise.

    Boundary edges, region interfaces, and edges of any edge organization are
    features; distinct incident region pairs or memberships are distinct classes.
    Periodic meshes decide boundary and interface status on the quotient: the
    outer boundary of a lifted cover is a representation artifact.
    """

    count = mesh.entity_set(1).count
    if mesh.periodic_topology is not None:
        incident, low, high = periodic_quotient_facet_cell_classes(mesh, cell_classes)
    else:
        relation = mesh.topology.incidences[1].relation
        valid = np.asarray(relation.valid, dtype=np.bool_)
        edges = np.asarray(relation.source_indices)[valid]
        cells = cell_classes[np.asarray(relation.target_indices)[valid]]
        incident = np.bincount(edges, minlength=count)
        low = np.full((count,), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full((count,), -1, dtype=np.int64)
        np.minimum.at(low, edges, cells)
        np.maximum.at(high, edges, cells)
    member_rows, member_columns = _membership(mesh, scopes, 1)
    feature = (incident != 2) | (low != high)
    feature[member_rows] = True
    classes = np.zeros((count,), dtype=np.int64)
    if np.any(feature):
        # Every member row is a feature, so the compaction keeps every pair.
        compact = np.cumsum(feature, dtype=np.int64) - 1
        keys = np.column_stack((incident == 1, low, high)).astype(np.int64)
        classes[feature] = 1 + _membership_classes(
            keys[feature], (compact[member_rows], member_columns)
        )
    return classes


def _metric_rows(mesh: CellMesh, metric: MeshMetricField, /) -> np.ndarray:
    scope = metric.scope
    vertices = mesh.entity_set(0)
    if (
        scope.entity_kind is not MeshingEntityKind.MESH
        or scope.entity_dimension != 0
        or scope.source_id != mesh.mesh_id
        or scope.source_revision != mesh.numeric_version
        or scope.entity_set_id != vertices.entity_set_id
    ):
        raise ValueError("The adaptation metric must be bound to the source vertices.")
    identifiers = np.asarray(scope.entity_ids, dtype=np.int64)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    values = np.asarray(metric.values, dtype=np.float64)
    if np.array_equal(identifiers, vertex_ids) and values.shape[0] == vertex_ids.size:
        aligned = values.copy()
    else:
        rows = key_rows(identifiers[:, None], vertex_ids[:, None])
        if identifiers.size != rows.size or np.any(rows < 0):
            raise ValueError("The adaptation metric must cover every source vertex.")
        aligned = values[rows]
    if aligned.shape[1:] != (mesh.ambient_dimension, mesh.ambient_dimension):
        raise ValueError("The adaptation metric must match the ambient dimension.")
    return aligned


def _resolve_constraints(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    policy: MeshAdaptationPolicy,
    /,
    *,
    computed_layer_root: ComputedLayerCoreRoot | None = None,
) -> _AdaptationConstraints:
    mesh = source.mesh
    dimension = mesh.topological_dimension
    edge_count = mesh.entity_set(1).count
    protected_edges = np.zeros((edge_count,), dtype=np.bool_)
    fixed = np.zeros((mesh.coordinates.shape[0],), dtype=np.bool_)
    for scope in policy.protected_scopes:
        rows = _selected_rows(mesh, scope)
        if scope.entity_dimension >= 1:
            protected_edges[_closure_rows(mesh, scope.entity_dimension, rows, 1)] = True
        fixed[_closure_rows(mesh, scope.entity_dimension, rows, 0)] = True
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    organization = _organization_scopes(source)
    cell_classes = _cell_classes(mesh, organization)
    facet_classes = np.zeros((mesh.entity_set(dimension - 1).count,), dtype=np.int64)
    facet_membership = _membership(mesh, organization, dimension - 1)
    if facet_membership[0].size:
        facet_classes = _membership_classes(facet_classes[:, None], facet_membership)
    edge_codes = np.zeros((edge_count,), dtype=np.int64)
    transfer = policy.association_transfer
    if computed_layer_root is not None:
        if (
            type(transfer) is not NativeLayerCoreAssociationTransfer
            or not source.associations
        ):
            raise ValueError(
                "Computed layer root requires its native-layer association route."
            )
        classes = transfer._classes(source, computed_root=computed_layer_root)
    elif transfer is not None and source.associations:
        classes = transfer.classes(source)
    else:
        classes = None
    if classes is not None:
        # Associated strata define source classes for closure and propagation.
        codes = tuple(np.asarray(level.codes, dtype=np.int64) for level in classes)
        fixed |= classes[0].dimensions == 0
        protected_edges |= ~classes[1].resolved
        cell_classes = _row_classes(np.column_stack((cell_classes, codes[dimension])))
        # Region strata classify cells, not artificial interior feature facets.
        facet_classes = _feature_classes(
            facet_classes,
            np.where(
                classes[dimension - 1].dimensions < dimension,
                1 + codes[dimension - 1],
                0,
            ),
        )
        edge_codes = np.where(classes[1].dimensions < dimension, 1 + codes[1], 0)
    protected_vertex_ids = vertex_ids[fixed]
    fixed[_membership(mesh, organization, 0)[0]] = True
    metric_route = policy.route in (
        MeshAdaptationRoute.NATIVE_METRIC_2D,
        MeshAdaptationRoute.DEVICE_METRIC_2D,
        MeshAdaptationRoute.NATIVE_METRIC_3D,
        MeshAdaptationRoute.NATIVE_METRIC_SURFACE,
    )
    edge_feature_route = policy.route in (
        MeshAdaptationRoute.NATIVE_METRIC_2D,
        MeshAdaptationRoute.DEVICE_METRIC_2D,
        MeshAdaptationRoute.NATIVE_METRIC_SURFACE,
    )
    return _AdaptationConstraints(
        protected_edge_keys=entity_keys(mesh, 1)[protected_edges],
        protected_edge_mask=protected_edges,
        protected_vertex_ids=protected_vertex_ids,
        fixed_vertex_mask=fixed,
        cell_classes=cell_classes,
        facet_classes=facet_classes,
        edge_classes=(
            _feature_classes(_edge_classes(mesh, organization, cell_classes), edge_codes)
            if edge_feature_route
            else np.zeros((edge_count,), dtype=np.int64)
        ),
        metric_values=(
            # ty: ignore[unresolved-attribute]
            _metric_rows(mesh, request.metric)
            if metric_route
            else np.zeros((0, mesh.ambient_dimension, mesh.ambient_dimension))
        ),
    )


def _feature_classes(classes: np.ndarray, cad_codes: np.ndarray, /) -> np.ndarray:
    """Split feature classes by source entity, preserving 0 off declared features."""
    feature = (classes > 0) | (cad_codes > 0)
    result = np.zeros(classes.shape, dtype=np.int64)
    if np.any(feature):
        result[feature] = 1 + _row_classes(np.column_stack((classes, cad_codes))[feature])
    return result


def _acceptance_audit_policy(
    policy: CellMeshAuditPolicy, inputs: MeshCertificationInputs | None, /
) -> CellMeshAuditPolicy:
    """Keep schedule-required audit checks evaluated under the route's policy."""
    if (
        inputs is None
        or "open_boundary" not in inputs.schedule.required_audit_checks
        or policy.watertight_boundary is not CellMeshAuditDisposition.SKIP
    ):
        return policy
    settings = {
        field.name: getattr(policy, field.name)
        for field in dataclasses.fields(policy)
        if field.name != "policy_id"
    }
    settings["watertight_boundary"] = CellMeshAuditDisposition.REJECT
    return CellMeshAuditPolicy(**settings)


def _require_native_source(
    source: CellMeshingResult,
    transfer: AssociationTransfer | None,
    /,
    *,
    mixed_markers: bool = False,
    inherited_markers: tuple[str, ...] = (),
) -> None:
    if source.attributes:
        if not mixed_markers and inherited_markers != tuple(
            sorted(attribute.name for attribute in source.attributes)
        ):
            raise ValueError("Native adaptation needs an explicit attribute remap.")
        validate_cell_markers(source.mesh, source.attributes)
    elif inherited_markers:
        raise ValueError("The attribute remap names cell markers absent from the source.")
    if source.boundary is not None and not isinstance(
        transfer,
        (ImplicitAssociationTransfer, SurfaceAssociationTransfer, PlcAssociationTransfer),
    ):
        raise ValueError(
            "Native adaptation of a boundary model requires an implicit, surface, or PLC association transfer."
        )
    if not source.associations and source.certification is not None:
        records = source.certification.inputs.native_cad_records
        if records is not None:
            records.require_associations(source.mesh, source.associations)
    if source.associations or source.boundary is not None:
        if transfer is None:
            raise ValueError(
                "Geometry associations require the policy's association_transfer."
            )
        # The exact layer/core adapter validates as the first step of its
        # mandatory classes() call in _resolve_constraints below. Keep one
        # complete validation in this preparation, not two identical replays.
        deferred_to_classes = False
        if mixed_markers and source.associations:
            deferred_to_classes = type(transfer) is NativeLayerCoreAssociationTransfer
        if not deferred_to_classes:
            transfer.validate_source(source)
    if source.coordinate_contract.coordinate_system != "cartesian":
        raise ValueError("Native adaptation requires Cartesian coordinates.")


def _check_marked_source(
    source: CellMeshingResult, request: MarkedMeshAdaptation, /
) -> None:
    identifiers = _cell_ids(source.mesh)
    marked = np.concatenate(
        (np.asarray(request.refine_cell_ids), np.asarray(request.coarsen_cell_ids))
    )
    if not np.all(np.isin(marked, identifiers)):
        raise ValueError("Marked cell IDs are not cells of the source mesh.")


def _require_implicit_surface_metric_source(
    source: CellMeshingResult,
    transfer: AssociationTransfer | None,
    /,
) -> None:
    certification = source.certification
    if certification is None or not isinstance(transfer, ImplicitAssociationTransfer):
        raise ValueError(
            "NATIVE_METRIC_SURFACE without source charts requires implicit source certification and ImplicitAssociationTransfer."
        )
    inputs = certification.inputs
    witness = inputs.fidelity_witness
    profile = transfer.profile
    source_query = inputs.source
    if (
        not isinstance(witness, SourceBoundaryChartWitness)
        or not isinstance(profile, AnalyticImplicitProfile)
        or source_query is None
        or witness.implicit_cell_keys.ndim != 2
        or witness.implicit_cell_keys.shape[1:] != (4,)
        or witness.implicit_root_edge_keys.ndim != 4
        or witness.implicit_root_edge_keys.shape[1:] != (3, 2, 3)
        or witness.implicit_cell_keys.shape[0] == 0
        or witness.implicit_root_edge_keys.shape[0] != witness.implicit_cell_keys.shape[0]
        or witness.source_id != profile.source_id
        or witness.source_revision != profile.source_revision
    ):
        raise ValueError(
            "NATIVE_METRIC_SURFACE without source charts requires an exact implicit root-chart witness and analytic profile."
        )
    witness.require_current(source.mesh, source.geometry, source_query)
    transfer.validate_source(source)


def _has_retained_source_claims(source: CellMeshingResult, /) -> bool:
    if any(
        (
            source.boundary is not None,
            bool(source.patches),
            bool(source.zones),
            bool(source.labels),
            bool(source.attributes),
            bool(source.associations),
            bool(source.region_boundary_evidence),
            source.surface_source is not None,
            source.planar_embedding is not None,
            source.layer_curving_evidence is not None,
        )
    ):
        return True
    if source.certification is None:
        return False
    inputs = source.certification.inputs
    return any(
        (
            inputs.domain is not None,
            inputs.source is not None,
            inputs.cell_regions is not None,
            inputs.fidelity_witness is not None,
            inputs.source_coverage_witness is not None,
            inputs.junction_vertices is not None,
            bool(inputs.protected_features),
            bool(inputs.scoped_fidelity),
            inputs.feature_source is not None,
        )
    )


def _require_hp_source_binding(
    source: CellMeshingResult, epoch: FiniteElementHPEpoch, /
) -> None:
    """Bind the forest's current physical charts to the actual source geometry."""
    mesh, topology = source.mesh, epoch.topology
    if not np.array_equal(mesh.coordinates, epoch.mesh.coordinates):
        raise ValueError("The hp epoch coordinates differ from the source mesh.")
    if (
        epoch.geometry.topology_id != topology.topology_id
        or epoch.geometry.cell_kind != topology.cell_kind
        or epoch.geometry.capacity != topology.capacity
        or epoch.geometry.dimension != topology.dimension
        or not np.array_equal(epoch.geometry.allocated, topology.allocated)
    ):
        raise ValueError("The hp forest geometry belongs to a different topology.")
    if not _piecewise_linear_geometry(mesh, source.geometry):
        raise ValueError(
            "HP adaptation requires the source's exact multilinear geometry."
        )
    active = np.asarray(topology.active, dtype=np.bool_)
    slots = {
        int(identifier): slot
        for slot, identifier in enumerate(np.asarray(topology.cell_global_ids))
        if active[slot]
    }
    points = np.asarray(mesh.coordinates)
    forest_vertices = np.asarray(epoch.geometry.cell_vertices)
    seen: set[int] = set()
    for block in mesh.blocks:
        if block.cell_kind != topology.cell_kind or not np.all(block.vertex_valid):
            raise ValueError("The hp source has incompatible cell blocks.")
        identifiers = [int(value) for value in np.asarray(block.global_ids)]
        if len(set(identifiers)) != len(identifiers) or any(
            identifier not in slots or identifier in seen for identifier in identifiers
        ):
            raise ValueError("The hp forest and source active cell IDs disagree.")
        seen.update(identifiers)
        block_slots = [slots[identifier] for identifier in identifiers]
        if not np.array_equal(
            points[np.asarray(block.vertices, dtype=np.int64)],
            forest_vertices[block_slots],
        ):
            raise ValueError("The hp forest geometry differs from the source mesh.")
    if seen != set(slots):
        raise ValueError("The hp forest and source active cell IDs disagree.")


def _require_hp_protected_scopes(
    source: CellMesh, target: CellMesh, scopes: tuple[MeshingScope, ...], /
) -> None:
    """Refuse an edit if any protected entity or its exact vertices disappear."""
    for scope in scopes:
        dimension = scope.entity_dimension
        source_rows = _selected_rows(source, scope)
        target_ids = {
            int(identifier): row
            for row, identifier in enumerate(
                np.asarray(target.entity_set(dimension).entity_ids, dtype=np.int64)
            )
        }
        source_ids = np.asarray(source.entity_set(dimension).entity_ids, dtype=np.int64)
        for row in source_rows:
            identifier = int(source_ids[row])
            if identifier not in target_ids:
                raise ValueError("HP adaptation would remove a protected entity.")
            target_row = target_ids[identifier]
            source_vertices = _closure_rows(
                source, dimension, np.asarray([row], dtype=np.int64), 0
            )
            target_vertices = _closure_rows(
                target, dimension, np.asarray([target_row], dtype=np.int64), 0
            )
            source_points = sorted(
                tuple(point) for point in np.asarray(source.coordinates)[source_vertices]
            )
            target_points = sorted(
                tuple(point) for point in np.asarray(target.coordinates)[target_vertices]
            )
            if source_points != target_points:
                raise ValueError("HP adaptation would alter a protected entity.")


def _prepare_hp_adaptation_epoch(
    source_epoch: FiniteElementHPEpoch,
    refinement: FiniteElementHPRefinementResult,
    prepared_id: str,
    source_mesh: CellMesh,
    protected_scopes: tuple[MeshingScope, ...],
    /,
) -> FiniteElementHPEpoch:
    """Derive the canonical target mesh and fields from replayable HP inputs."""
    from ...discretization.fem._hp_runtime import _prepare_hp_transition_epoch

    mesh, _, _ = hp_active_cell_mesh(
        refinement.topology,
        refinement.geometry,
        numeric_version=f"adaptation:{prepared_id}",
    )
    mesh = canonicalize_cell_mesh(mesh)
    _require_hp_protected_scopes(source_mesh, mesh, protected_scopes)
    epoch = _prepare_hp_transition_epoch(
        source_epoch, refinement.topology, refinement.geometry, refinement.lineage, mesh
    )
    canonical = canonicalize_cell_mesh(epoch.mesh)
    if canonical is not epoch.mesh:
        epoch = _prepare_hp_transition_epoch(
            source_epoch,
            refinement.topology,
            refinement.geometry,
            refinement.lineage,
            canonical,
        )
    _require_hp_protected_scopes(source_mesh, epoch.mesh, protected_scopes)
    return epoch


def _check_route_request(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    policy: MeshAdaptationPolicy,
    /,
) -> None:
    mesh = source.mesh
    kinds = {block.cell_kind for block in mesh.blocks}
    # Host routes treat native 3-simplex blocks as T4; device layouts are T4 only.
    tetrahedra = (
        {"tetrahedron"}
        if policy.route is MeshAdaptationRoute.DEVICE_BISECTION
        else {"tetrahedron", "simplex:3"}
    )
    if (
        isinstance(request, MetricMeshAdaptation)
        and request.accepted_minimum_length is not None
        and policy.route is not MeshAdaptationRoute.NATIVE_METRIC_3D
    ):
        raise ValueError("accepted_minimum_length applies only to NATIVE_METRIC_3D.")
    match policy.route:
        case MeshAdaptationRoute.NATIVE_BISECTION | MeshAdaptationRoute.DEVICE_BISECTION:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, (BisectionHierarchy, type(None))
            ):
                raise TypeError(
                    f"{policy.route.name} requires a marked bisection request."
                )
            if request.layer_columns is not None:
                raise ValueError("layer_columns applies only to NATIVE_MIXED.")
            if kinds != {"triangle"} and not kinds <= tetrahedra:
                raise ValueError(
                    f"{policy.route.name} requires triangle or tetrahedron blocks."
                )
            _require_native_source(
                source,
                policy.association_transfer,
                inherited_markers=request.inherited_cell_markers,
            )
            _check_marked_source(source, request)
        case MeshAdaptationRoute.NATIVE_MIXED:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, (MixedAdaptationHierarchy, type(None))
            ):
                raise TypeError(
                    "NATIVE_MIXED requires marked cells and a mixed-family hierarchy."
                )
            if (
                not kinds.issubset(
                    {"tetrahedron", "simplex:3", "prism", "pyramid", "hexahedron"}
                )
                or mesh.topological_dimension != 3
                or mesh.ambient_dimension != 3
            ):
                raise ValueError(
                    "NATIVE_MIXED requires tetrahedron, prism, pyramid, or hexahedron volume cells."
                )
            if request.inherited_cell_markers:
                raise ValueError(
                    "inherited_cell_markers applies only to the bisection routes."
                )
            _require_native_source(
                source, policy.association_transfer, mixed_markers=True
            )
            _check_marked_source(source, request)
        case MeshAdaptationRoute.NATIVE_METRIC_2D | MeshAdaptationRoute.DEVICE_METRIC_2D:
            if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
                raise TypeError(
                    f"{policy.route.name} requires a metric or relocation request."
                )
            if kinds != {"triangle"} or mesh.ambient_dimension != 2:
                raise ValueError(f"{policy.route.name} requires planar triangle blocks.")
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_METRIC_SURFACE:
            if not isinstance(request, (MetricMeshAdaptation, RelocationMeshAdaptation)):
                raise TypeError(
                    "NATIVE_METRIC_SURFACE requires a metric or relocation request."
                )
            if (
                kinds != {"triangle"}
                or mesh.topological_dimension != 2
                or mesh.ambient_dimension != 3
            ):
                raise ValueError(
                    "NATIVE_METRIC_SURFACE requires embedded triangle surface blocks."
                )
            if source.surface_source is None:
                _require_implicit_surface_metric_source(
                    source, policy.association_transfer
                )
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_METRIC_3D:
            if not isinstance(request, MetricMeshAdaptation):
                raise TypeError(f"{policy.route.name} requires a metric request.")
            if (
                not kinds <= tetrahedra
                or mesh.ambient_dimension != 3
                or mesh.topological_dimension != 3
            ):
                raise ValueError(f"{policy.route.name} requires 3D tetrahedron blocks.")
            _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.NATIVE_POLYHEDRAL:
            if not isinstance(request, PolyhedralAdaptationRequest):
                raise TypeError("NATIVE_POLYHEDRAL requires PolyhedralAdaptationRequest.")
            if (
                mesh.topological_dimension != 3
                or mesh.ambient_dimension != 3
                or not isinstance(mesh.connectivity, PolyhedralConnectivity)
            ):
                raise ValueError(
                    "NATIVE_POLYHEDRAL requires a three-dimensional polyhedral mesh."
                )
            if request.operation is PolyhedralAdaptationOperation.REGENERATE and (
                source.attributes or source.associations
            ):
                successor = request.regeneration_source
                certification = source.certification
                expected = {
                    "power_site_index": "marker",
                    "power_component_index": "marker",
                    "power_site_parent_index": "marker",
                    "power_site_weight": "user",
                }
                if (
                    successor is None
                    or certification is None
                    or source.provider.name != "phydrax-native"
                    or certification.inputs.source_id != successor.source_id
                    or source.boundary is not None
                    or policy.association_transfer is not None
                    or source.mesh.periodic_topology is not None
                ):
                    raise ValueError(
                        "Polyhedral regeneration requires an independently certified native "
                        "source in the successor namespace without boundary or periodic transfer."
                    )
                if (
                    len(source.attributes) != len(expected)
                    or {
                        attribute.name: attribute.role.value
                        for attribute in source.attributes
                    }
                    != expected
                ):
                    raise ValueError(
                        "Native adaptation needs an explicit attribute remap."
                    )
                source_cell_ids = np.sort(_cell_ids(mesh))
                for attribute in source.attributes:
                    if (
                        attribute.scope.entity_dimension != 3
                        or attribute.scope.entity_set_id
                        != mesh.entity_set(3).entity_set_id
                        or not np.array_equal(attribute.scope.entity_ids, source_cell_ids)
                        or attribute.component_shape
                        or attribute.unit is not None
                    ):
                        raise ValueError(
                            "Native power attributes must cover the exact source cells."
                        )
                for association in source.associations:
                    if (
                        association.source_id != certification.inputs.source_id
                        or association.source_revision
                        != certification.inputs.source_revision
                    ):
                        raise ValueError(
                            "Polyhedral regeneration cannot discard another source namespace."
                        )
                if source.coordinate_contract.coordinate_system != "cartesian":
                    raise ValueError("Native adaptation requires Cartesian coordinates.")
            else:
                _require_native_source(source, policy.association_transfer)
        case MeshAdaptationRoute.MMG | MeshAdaptationRoute.OMEGA_H:
            if not isinstance(request, MetricMeshAdaptation):
                raise TypeError("Provider routes require a metric request.")
        case MeshAdaptationRoute.HP:
            if not isinstance(request, MarkedMeshAdaptation) or not isinstance(
                request.hierarchy, FiniteElementHPEpoch
            ):
                raise TypeError("HP requires a marked request with its hp epoch.")
            if request.layer_columns is not None:
                raise ValueError("layer_columns applies only to NATIVE_MIXED.")
            if request.inherited_cell_markers:
                raise ValueError(
                    "inherited_cell_markers applies only to the bisection routes."
                )
            if request.hierarchy.mesh.topology_id != mesh.topology_id:
                raise ValueError("The hp epoch does not describe the source mesh.")
            _require_hp_source_binding(source, request.hierarchy)
            if request.refine_cell_ids.size and request.coarsen_cell_ids.size:
                raise ValueError("One HP adaptation either refines or coarsens.")
            if source.patches or source.zones or source.labels:
                raise ValueError("HP adaptation cannot inherit mesh organization.")
            _require_native_source(source, None)
            _check_marked_source(source, request)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")


def _material_layer_chart_parent(
    source: CellMeshingResult, geometry: CellGeometrySpec, /
) -> tuple[CellMesh, CellGeometrySpec] | None:
    """Offer the retained layer root only for an explicitly rooted restriction.

    Matching the declared IDs merely selects the possible owner; the material
    coverage constructor independently re-proves the complete parent maps.
    """
    root = source.layer_core_root_geometry
    restriction = geometry.restriction_source
    if (
        root is None
        or restriction is None
        or restriction.source_topology_id != root.mesh.topology_id
        or restriction.source_geometry_id != cell_geometry_id(root.geometry)
    ):
        return None
    return root.mesh, root.geometry


def _validate_material_reference_seed(
    source: CellMeshingResult,
    reference: MaterialReferenceDeclaration,
    /,
) -> MaterialReferenceDeclaration:
    if not isinstance(reference, MaterialReferenceDeclaration):
        raise TypeError("material_reference must be MaterialReferenceDeclaration.")
    certification = source.certification
    if certification is None or certification.coverage is None:
        raise ValueError("Material reference seeding requires certified source coverage.")
    certification.require_passed()
    coverage = certification.coverage
    rebuilt = MaterialReferenceDeclaration.revalidate(
        reference,
        reference.root_mesh,
        reference.root_geometry,
        reference.source_map,
        reference.root_coverage,
        chart_parent=_material_layer_chart_parent(source, reference.root_geometry),
    )
    if (
        rebuilt.root_mesh.mesh_id != source.mesh.mesh_id
        or rebuilt.root_mesh.topology_id != source.mesh.topology_id
        or cell_geometry_id(rebuilt.root_geometry) != cell_geometry_id(source.geometry)
        or rebuilt.root_coverage.certificate_id != coverage.certificate_id
        or rebuilt.frame_id != source.coordinate_contract.spatial_id
        or rebuilt.source_map.source_id != coverage.source_id
        or rebuilt.source_map.source_revision != coverage.source_revision
        or rebuilt.source_map.domain_id != coverage.domain_id
    ):
        raise ValueError(
            "A material reference seed must bind this exact source, frame and coverage."
        )
    inputs = certification.inputs
    if (inputs.source_id, inputs.source_revision) != (
        rebuilt.source_map.source_id,
        rebuilt.source_map.source_revision,
    ):
        raise ValueError("Material reference source identity differs from certification.")
    if source.geometry.source_map is not None and (
        source.geometry.source_map.source_id != rebuilt.source_map.source_id
        or source.geometry.source_map.source_revision
        != rebuilt.source_map.source_revision
    ):
        raise ValueError(
            "Material reference differs from the represented coordinate source."
        )
    cell_ids = tuple(
        int(identifier)
        for block in source.mesh.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    )
    region_indices = np.asarray(coverage.cell_regions, dtype=np.int64)
    if region_indices.shape != (len(cell_ids),) or np.any(
        (region_indices < 0) | (region_indices >= len(coverage.region_ids))
    ):
        raise ValueError("Certified material region rows do not align with source cells.")
    regions = tuple(coverage.region_ids[int(index)] for index in region_indices)
    if (
        len(rebuilt.cell_entity_ids) != len(cell_ids)
        or len(rebuilt.region_ids) != len(cell_ids)
        or rebuilt.region_ids != regions
    ):
        raise ValueError(
            "Material reference rows do not match certified source cells/regions."
        )
    cell_entity_set_id = source.mesh.entity_set(3).entity_set_id
    candidate_associations = tuple(
        association
        for association in source.associations
        if association.target_entity_set_id == cell_entity_set_id
        and association.source_id == rebuilt.source_map.source_id
        and association.source_revision == rebuilt.source_map.source_revision
    )
    if candidate_associations:
        matched = False
        for association in candidate_associations:
            association_ids = tuple(
                int(value)
                for value in np.asarray(association.target_global_ids, dtype=np.int64)
            )
            if set(association_ids) != set(cell_ids):
                continue
            row_by_id = {
                identifier: row for row, identifier in enumerate(association_ids)
            }
            ordered_rows = tuple(row_by_id[identifier] for identifier in cell_ids)
            if (
                not np.all(
                    np.asarray(association.resolved, dtype=np.bool_)[
                        np.asarray(ordered_rows, dtype=np.int64)
                    ]
                )
                or np.any(
                    np.asarray(association.ambiguous, dtype=np.bool_)[
                        np.asarray(ordered_rows, dtype=np.int64)
                    ]
                )
                or any(
                    association.source_roles[row] is not GeometrySourceEntityRole.REGION
                    for row in ordered_rows
                )
            ):
                continue
            entities = tuple(association.source_entity_ids[row] for row in ordered_rows)
            paths = tuple(
                association.source_occurrence_paths[row] for row in ordered_rows
            )
            if entities == rebuilt.cell_entity_ids and paths == rebuilt.occurrence_paths:
                matched = True
                break
        if not matched:
            raise ValueError(
                "Material reference cells disagree with accepted source-region associations."
            )
    return rebuilt


def prepare_mesh_adaptation(
    source: CellMeshingResult,
    request: MeshAdaptationRequest,
    /,
    *,
    policy: MeshAdaptationPolicy,
    prior_transition: CellMeshTransition | None = None,
    material_reference: MaterialReferenceDeclaration | None = None,
    _computed_layer_root: ComputedLayerCoreRoot | None = None,
) -> PreparedMeshAdaptation:
    """Validate the route/request pairing and resolve protection and organization."""

    if not isinstance(source, CellMeshingResult):
        raise TypeError("source must be CellMeshingResult.")
    if not isinstance(
        request,
        (
            MarkedMeshAdaptation,
            PolyhedralAdaptationRequest,
            MetricMeshAdaptation,
            RelocationMeshAdaptation,
        ),
    ):
        raise TypeError("request must be a typed mesh-adaptation request.")
    if not isinstance(policy, MeshAdaptationPolicy):
        raise TypeError("policy must be MeshAdaptationPolicy.")
    if _computed_layer_root is not None and (
        type(policy.association_transfer) is not NativeLayerCoreAssociationTransfer
        or not source.associations
        or policy.route
        in (MeshAdaptationRoute.MMG, MeshAdaptationRoute.OMEGA_H, MeshAdaptationRoute.HP)
    ):
        raise ValueError(
            "Computed layer root requires its native-layer association route."
        )
    if prior_transition is not None and not isinstance(
        prior_transition, CellMeshTransition
    ):
        raise TypeError("prior_transition must be CellMeshTransition or None.")
    if material_reference is not None and not isinstance(
        material_reference, MaterialReferenceDeclaration
    ):
        raise TypeError(
            "material_reference must be MaterialReferenceDeclaration or None."
        )
    if (
        material_reference is not None
        and prior_transition is not None
        and (
            prior_transition.volume_material_chain is not None
            or prior_transition.material_reference is not None
        )
    ):
        raise ValueError(
            "An explicit material reference seed is mutually exclusive with a prior material chain."
        )
    if prior_transition is not None:
        prior_target = prior_transition.target
        if (
            prior_target.result_id != source.result_id
            or prior_target.mesh.mesh_id != source.mesh.mesh_id
            or prior_target.mesh.topology_id != source.mesh.topology_id
            or cell_geometry_id(prior_target.geometry)
            != cell_geometry_id(source.geometry)
        ):
            raise ValueError(
                "prior_transition target must be the exact accepted mesh/geometry result."
            )
        chain = prior_transition.volume_material_chain
        if chain is not None:
            # A chain carries its reference; the seed check applies only to
            # transitions that retain a reference without a chain.
            if (
                chain.target_mesh_id != source.mesh.mesh_id
                or chain.target_geometry_id != cell_geometry_id(source.geometry)
            ):
                raise ValueError(
                    "prior_transition material chain is stale for the source result."
                )
        elif prior_transition.material_reference is not None:
            reference = MaterialReferenceDeclaration.revalidate(
                prior_transition.material_reference,
                prior_transition.material_reference.root_mesh,
                prior_transition.material_reference.root_geometry,
                prior_transition.material_reference.source_map,
                prior_transition.material_reference.root_coverage,
                chart_parent=_material_layer_chart_parent(
                    source, prior_transition.material_reference.root_geometry
                ),
            )
            if reference.root_mesh.mesh_id != source.mesh.mesh_id or cell_geometry_id(
                reference.root_geometry
            ) != cell_geometry_id(source.geometry):
                raise ValueError(
                    "A prior material-reference seed must bind the exact current source configuration."
                )
    if policy.route in (MeshAdaptationRoute.MMG, MeshAdaptationRoute.OMEGA_H) and (
        _has_retained_source_claims(source)
        or material_reference is not None
        or (
            prior_transition is not None
            and (
                prior_transition.volume_material_chain is not None
                or prior_transition.material_reference is not None
            )
        )
    ):
        raise ValueError(
            "Provider remeshing has unknown lineage and cannot renew retained source claims."
        )
    source.audit.require_passed()
    _check_route_request(source, request, policy)
    if policy.distribution is not None:
        expected_part = MeshPart(policy.distribution.part.name, source)
        if policy.distribution.part.part_id != expected_part.part_id:
            raise ValueError("Mesh distribution is stale for the accepted source result.")
    match policy.route:
        case (
            MeshAdaptationRoute.NATIVE_BISECTION
            | MeshAdaptationRoute.NATIVE_MIXED
            | MeshAdaptationRoute.NATIVE_METRIC_2D
            | MeshAdaptationRoute.NATIVE_METRIC_3D
            | MeshAdaptationRoute.NATIVE_METRIC_SURFACE
            | MeshAdaptationRoute.DEVICE_BISECTION
            | MeshAdaptationRoute.DEVICE_METRIC_2D
            | MeshAdaptationRoute.NATIVE_POLYHEDRAL
        ):
            constraints = _resolve_constraints(
                source, request, policy, computed_layer_root=_computed_layer_root
            )
        case (
            MeshAdaptationRoute.MMG | MeshAdaptationRoute.OMEGA_H | MeshAdaptationRoute.HP
        ):
            for scope in policy.protected_scopes:
                resolve_mesh_scope(source.mesh, scope)
            constraints = _empty_constraints(source.mesh)
        case _:
            raise TypeError("route must be MeshAdaptationRoute.")
    return PreparedMeshAdaptation(
        source, request, policy, constraints, prior_transition, material_reference
    )
