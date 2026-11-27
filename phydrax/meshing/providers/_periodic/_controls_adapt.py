#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from fractions import Fraction
from math import floor
from typing import Any, TYPE_CHECKING

import numpy as np

from ...._geometry_predicates import PredicateMode
from ...._physical import SpatialCoordinateContract
from ....discretization._cell_complex import TetrahedralConnectivity
from ....discretization._cell_geometry import CellGeometrySpec
from ....discretization._cell_mesh import CellMesh, SimplicialConnectivity
from ....discretization._periodic_topology import PeriodicMeshTopology
from ....meshing._contracts import (
    MeshingFailure,
    MeshingFailureCategory,
    MeshingFailureEvidence,
    SurfaceMeshingSpec,
    VolumeMeshingSpec,
)
from ....meshing._controls import FeatureKind, RegionControl
from ....meshing._sizing import UniformSizeControl
from ....meshing._tetra_metric import execute_tetra_metric_adaptation
from ....meshing._topology_edit import CellTopologyEdit
from ..._canonical import certify_cell_mesh
from ..._periodic import (
    periodic_entity_orbit_map,
    periodic_quotient_facet_cell_classes,
    PeriodicPointOrbits,
    stage_periodic_topology_edit,
)
from .._native_periodic_size import periodic_metric_from_uniform_controls
from ._source import NativePeriodicSource


if TYPE_CHECKING:
    pass


def _orbits_have_uniform_values(
    lifted_to_quotient: np.ndarray,
    quotient_count: int,
    values: np.ndarray,
    /,
) -> bool:
    """Return whether every quotient row has at least one lifted member and all agree."""
    if quotient_count == 0:
        return True
    if lifted_to_quotient.size == 0:
        return False
    if np.any((lifted_to_quotient < 0) | (lifted_to_quotient >= quotient_count)):
        valid = (lifted_to_quotient >= 0) & (lifted_to_quotient < quotient_count)
        lifted_to_quotient = lifted_to_quotient[valid]
        values = values[valid]
        if lifted_to_quotient.size == 0:
            return False
    present = np.zeros((quotient_count,), dtype=np.bool_)
    present[lifted_to_quotient] = True
    if not np.all(present):
        return False
    canonical = np.empty((quotient_count,), dtype=values.dtype)
    canonical[lifted_to_quotient] = values
    return bool(np.all(values == canonical[lifted_to_quotient]))


def _cell_regions_in_entity_order(mesh: CellMesh, values: np.ndarray, /) -> np.ndarray:
    entity_ids = np.asarray(
        mesh.entity_set(mesh.topological_dimension).entity_ids, dtype=np.int64
    )
    block_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    regions = np.asarray(values)
    if (
        regions.ndim != 1
        or regions.dtype.kind not in "iu"
        or regions.shape != block_ids.shape
        or block_ids.shape != entity_ids.shape
        or np.unique(block_ids).size != block_ids.size
        or not np.array_equal(np.sort(block_ids), np.sort(entity_ids))
    ):
        raise ValueError(
            "Periodic cell-region values must bind every lifted cell ID exactly once."
        )
    by_id = {
        int(identifier): int(region)
        for identifier, region in zip(block_ids, regions, strict=True)
    }
    return np.asarray(
        [by_id[int(identifier)] for identifier in entity_ids], dtype=np.int64
    )


def _periodic_quotient_entity_set_id(mesh: CellMesh, degree: int, /) -> str:
    if mesh.periodic_topology is None:
        raise ValueError("Periodic quotient scopes require attached periodic topology.")
    return mesh.periodic_topology.quotient.entity_sets[degree].entity_set_id


def _periodic_quotient_entity_ids(mesh: CellMesh, degree: int, /) -> np.ndarray:
    topology = mesh.periodic_topology
    if topology is None:
        raise ValueError("Periodic quotient scopes require attached periodic topology.")
    return np.asarray(topology.quotient.entity_sets[degree].entity_ids, dtype=np.int64)


def _lifted_rows_for_quotient_ids(
    mesh: CellMesh, degree: int, entity_ids: np.ndarray, /
) -> np.ndarray:
    orbit_map = periodic_entity_orbit_map(mesh, degree)
    orbit_map.require_source(mesh)
    quotient_ids = np.asarray(orbit_map.quotient_entity_ids, dtype=np.int64)
    selected_ids = np.asarray(entity_ids, dtype=np.int64)
    if (
        selected_ids.ndim != 1
        or selected_ids.size == 0
        or np.unique(selected_ids).size != selected_ids.size
    ):
        raise ValueError(
            "Periodic quotient controls must select unique quotient entity IDs."
        )
    row_by_id = {int(identifier): row for row, identifier in enumerate(quotient_ids)}
    if any(int(identifier) not in row_by_id for identifier in selected_ids):
        raise ValueError(
            "Periodic quotient control references an absent quotient entity ID."
        )
    selected_rows = np.asarray(
        [row_by_id[int(identifier)] for identifier in selected_ids], dtype=np.int64
    )
    lifted_rows = np.asarray(orbit_map.lifted_to_quotient, dtype=np.int64)
    if lifted_rows.size != mesh.entity_set(degree).entity_ids.size:
        raise ValueError("Periodic quotient map does not span the lifted entity bank.")
    return np.flatnonzero(np.isin(lifted_rows, selected_rows))


def _quotient_ids_for_lifted_ids(
    mesh: CellMesh, degree: int, entity_ids: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    orbit_map = periodic_entity_orbit_map(mesh, degree)
    orbit_map.require_source(mesh)
    lifted_ids = np.asarray(mesh.entity_set(degree).entity_ids, dtype=np.int64)
    requested_ids = np.asarray(entity_ids, dtype=np.int64)
    if (
        requested_ids.ndim != 1
        or requested_ids.size == 0
        or np.unique(requested_ids).size != requested_ids.size
    ):
        raise ValueError("Periodic lifted controls must select unique lifted entity IDs.")
    row_by_id = {int(identifier): row for row, identifier in enumerate(lifted_ids)}
    if any(int(identifier) not in row_by_id for identifier in requested_ids):
        raise ValueError("Periodic lifted control references an absent lifted entity ID.")
    requested_rows = np.asarray(
        [row_by_id[int(identifier)] for identifier in requested_ids], dtype=np.int64
    )
    quotient_ids = np.asarray(orbit_map.quotient_entity_ids, dtype=np.int64)
    lifted_to_quotient = np.asarray(orbit_map.lifted_to_quotient, dtype=np.int64)
    selected_quotient_ids = np.unique(quotient_ids[lifted_to_quotient[requested_rows]])
    complete_rows = _lifted_rows_for_quotient_ids(mesh, degree, selected_quotient_ids)
    return selected_quotient_ids, complete_rows


def _target_cell_regions(
    source: CellMesh, target: CellMesh, edit: Any, source_values: np.ndarray, /
) -> np.ndarray:
    degree = source.topological_dimension
    source_ids = np.asarray(source.entity_set(degree).entity_ids, dtype=np.int64)
    target_ids = np.asarray(target.entity_set(degree).entity_ids, dtype=np.int64)
    source_regions = _cell_regions_in_entity_order(source, source_values)
    by_source_id = {
        int(identifier): int(region)
        for identifier, region in zip(source_ids, source_regions, strict=True)
    }
    inherited: dict[int, set[int]] = {}
    for identifier in target_ids:
        value = by_source_id.get(int(identifier))
        if value is not None:
            inherited.setdefault(int(identifier), set()).add(value)
    relation = edit.relations[degree]
    source_keys = np.asarray(relation.source_keys, dtype=np.int64).reshape(-1)
    target_keys = np.asarray(relation.target_keys, dtype=np.int64).reshape(-1)
    for source_id, target_id in zip(source_keys, target_keys, strict=True):
        if int(source_id) not in by_source_id:
            raise ValueError(
                "Periodic material lineage references an absent source cell."
            )
        inherited.setdefault(int(target_id), set()).add(by_source_id[int(source_id)])
    result = np.empty((target_ids.size,), dtype=np.int64)
    for row, identifier in enumerate(target_ids):
        regions = inherited.get(int(identifier), set())
        if len(regions) != 1:
            raise ValueError(
                "Periodic material lineage must preserve one region per target cell."
            )
        result[row] = next(iter(regions))
    target_map = periodic_entity_orbit_map(target, degree)
    target_map.require_source(target)
    if not _orbits_have_uniform_values(
        np.asarray(target_map.lifted_to_quotient, dtype=np.int64),
        target_map.quotient_entity_ids.size,
        result,
    ):
        raise ValueError(
            "Periodic target cell material labels must agree over every orbit."
        )
    return result


def _periodic_target_size_scopes(
    source: CellMesh,
    target: CellMesh,
    edit: Any,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    /,
) -> tuple[np.ndarray, ...]:
    source_map = periodic_entity_orbit_map(source, 0)
    target_map = periodic_entity_orbit_map(target, 0)
    source_map.require_source(source)
    target_map.require_source(target)
    source_ids = np.asarray(source_map.lifted_entity_ids, dtype=np.int64)
    target_ids = np.asarray(target_map.lifted_entity_ids, dtype=np.int64)
    stencil_ids = np.asarray(edit.vertex_global_ids, dtype=np.int64)
    sources = np.asarray(edit.stencil_sources, dtype=np.int64)
    valid = np.asarray(edit.stencil_valid, dtype=np.bool_)
    if (
        not np.array_equal(stencil_ids, target_ids)
        or sources.shape != valid.shape
        or sources.shape[0] != target_ids.size
    ):
        raise ValueError(
            "Periodic metric edit stencil does not match its target vertex bank."
        )
    source_qids = np.asarray(source_map.quotient_entity_ids, dtype=np.int64)[
        np.asarray(source_map.lifted_to_quotient, dtype=np.int64)
    ]
    source_q_by_id = {
        int(identifier): int(quotient_id)
        for identifier, quotient_id in zip(source_ids, source_qids, strict=True)
    }
    target_qids = np.asarray(target_map.quotient_entity_ids, dtype=np.int64)[
        np.asarray(target_map.lifted_to_quotient, dtype=np.int64)
    ]
    result: list[np.ndarray] = []
    controls = tuple(
        control
        for control in specification.size_controls
        if isinstance(control, UniformSizeControl)
    )
    if len(controls) != len(specification.size_controls):
        raise ValueError(
            "Periodic metric adaptation supports only uniform size controls."
        )
    for control in controls:
        selected = set(map(int, np.asarray(control.scope.entity_ids, dtype=np.int64)))
        membership: dict[int, set[bool]] = {}
        for row, quotient_id in enumerate(target_qids):
            support = sources[row, valid[row]]
            if support.size == 0:
                raise ValueError(
                    "Every periodic target vertex requires source interpolation ancestry."
                )
            try:
                source_orbits = {
                    source_q_by_id[int(identifier)] for identifier in support
                }
            except KeyError as error:
                raise ValueError(
                    "Periodic target stencil references a non-source vertex ID."
                ) from error
            membership.setdefault(int(quotient_id), set()).add(source_orbits <= selected)
        if any(len(values) != 1 for values in membership.values()):
            raise ValueError(
                "Periodic size-control ancestry is not equivariant over target vertex orbits."
            )
        result.append(
            np.asarray(
                sorted(
                    identifier
                    for identifier, values in membership.items()
                    if True in values
                ),
                dtype=np.int64,
            )
        )
    return tuple(result)


def _periodic_metric_controls(
    source: NativePeriodicSource,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    mesh: CellMesh,
    source_regions: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, RegionControl]]:
    dimension = mesh.topological_dimension
    cell_ids = np.asarray(mesh.entity_set(dimension).entity_ids, dtype=np.int64)
    edge_ids = np.asarray(mesh.entity_set(1).entity_ids, dtype=np.int64)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    cell_classes = (
        np.zeros((cell_ids.size,), dtype=np.int64)
        if source_regions is None
        else _cell_regions_in_entity_order(mesh, source_regions)
    )
    edge_classes = np.zeros((edge_ids.size,), dtype=np.int64)
    protected_edges = np.zeros((edge_ids.size,), dtype=np.bool_)
    fixed_vertices = np.full(
        (vertex_ids.size,), isinstance(source.domain, PeriodicPointOrbits), dtype=np.bool_
    )
    region_by_code: dict[int, RegionControl] = {}
    disabled_cells = np.zeros((cell_ids.size,), dtype=np.bool_)
    cell_map = periodic_entity_orbit_map(mesh, dimension)
    cell_lifted_qids = np.asarray(cell_map.quotient_entity_ids, dtype=np.int64)[
        np.asarray(cell_map.lifted_to_quotient, dtype=np.int64)
    ]
    if specification.region_controls:
        if not isinstance(source.domain, CellMesh) or source_regions is None:
            raise ValueError(
                "Periodic material controls require a represented periodic source mesh."
            )
        row_by_id = {int(identifier): row for row, identifier in enumerate(cell_ids)}
        for control in specification.region_controls:
            scope = control.scope
            if (
                scope.source_id != source.source_id
                or scope.source_revision != source.source_revision
                or scope.entity_dimension != dimension
                or scope.entity_set_id != source.scope_entity_set_id(dimension)
            ):
                raise ValueError(
                    "Periodic region controls must bind the represented source-cell entity set."
                )
            selected = np.asarray(scope.entity_ids, dtype=np.int64)
            if selected.size == 0 or any(
                int(identifier) not in row_by_id for identifier in selected
            ):
                raise ValueError(
                    "Periodic region controls must select existing lifted source cells."
                )
            requested_rows = np.asarray(
                [row_by_id[int(identifier)] for identifier in selected], dtype=np.int64
            )
            selected_quotient_ids, rows = _quotient_ids_for_lifted_ids(
                mesh, dimension, selected
            )
            if not np.array_equal(np.sort(requested_rows), rows):
                raise ValueError(
                    "Periodic material region scopes must contain complete cell orbits."
                )
            codes = np.unique(cell_classes[rows])
            if codes.size != 1:
                raise ValueError(
                    "Each periodic region control must agree with its source material IDs."
                )
            code = int(codes[0])
            previous = region_by_code.get(code)
            if previous is not None and (
                previous.region_name,
                previous.material_id,
                previous.role,
            ) != (control.region_name, control.material_id, control.role):
                raise ValueError(
                    "One periodic material ID cannot name multiple physical regions."
                )
            code_rows = np.flatnonzero(cell_classes == code)
            code_quotient_ids = set(map(int, cell_lifted_qids[code_rows]))
            if code_quotient_ids != set(map(int, selected_quotient_ids)):
                raise ValueError(
                    "Region-control scopes must cover all source quotient cells with their material ID."
                )
            region_by_code[code] = control
            if not control.meshing_enabled:
                disabled_cells[rows] = True
    if not _orbits_have_uniform_values(
        np.asarray(cell_map.lifted_to_quotient, dtype=np.int64),
        cell_map.quotient_entity_ids.size,
        cell_classes,
    ):
        raise ValueError("Periodic material IDs must agree over every source cell orbit.")
    if np.any(disabled_cells):
        connectivity = mesh.connectivity
        if isinstance(connectivity, SimplicialConnectivity):
            disabled_edges = np.unique(
                np.asarray(connectivity.cell_entities[1], dtype=np.int64)[disabled_cells]
            )
        elif isinstance(connectivity, TetrahedralConnectivity):
            face_edges = np.asarray(connectivity.face_edges, dtype=np.int64)
            cell_faces = np.asarray(connectivity.cell_faces, dtype=np.int64)
            disabled_edges = np.unique(face_edges[cell_faces[disabled_cells]].reshape(-1))
        else:
            raise ValueError(
                "Periodic material exclusions require simplex edge incidence."
            )
        protected_edges[disabled_edges] = True
        cell_vertices = np.concatenate(
            tuple(np.asarray(block.vertices, dtype=np.int64) for block in mesh.blocks)
        )
        fixed_vertices[np.unique(cell_vertices[disabled_cells])] = True
    if specification.protected_features:
        if not isinstance(source.domain, CellMesh):
            raise ValueError(
                "Periodic protected features require a represented source mesh."
            )
        for class_id, feature in enumerate(specification.protected_features, start=1):
            scope = feature.scope
            if (
                scope.source_id != source.source_id
                or scope.source_revision != source.source_revision
                or not feature.hard
                or feature.maximum_deviation != 0.0
            ):
                raise ValueError(
                    "Periodic metric adaptation requires hard exact feature controls on the represented mesh."
                )
            if (
                feature.feature_kind is FeatureKind.CORNER
                and scope.entity_dimension == 0
                and scope.entity_set_id == mesh.entity_set(0).entity_set_id
            ):
                _, rows = _quotient_ids_for_lifted_ids(
                    mesh, 0, np.asarray(scope.entity_ids, dtype=np.int64)
                )
                fixed_vertices[rows] = True
                continue
            if (
                feature.feature_kind
                not in (FeatureKind.CURVE, FeatureKind.MATERIAL_INTERFACE)
                or scope.entity_dimension != 1
                or scope.entity_set_id != source.scope_entity_set_id(1)
            ):
                raise ValueError(
                    "Periodic triangle features must be exact corners or edge features."
                )
            _, rows = _quotient_ids_for_lifted_ids(
                mesh, 1, np.asarray(scope.entity_ids, dtype=np.int64)
            )
            if np.any((edge_classes[rows] != 0) & (edge_classes[rows] != class_id)):
                raise ValueError("Periodic exact feature classes overlap incompatibly.")
            edge_classes[rows] = class_id
            protected_edges[rows] = True
    edge_map = periodic_entity_orbit_map(mesh, 1)
    edge_lifted_to_quotient = np.asarray(edge_map.lifted_to_quotient, dtype=np.int64)
    edge_quotient_count = edge_map.quotient_entity_ids.size
    if not _orbits_have_uniform_values(
        edge_lifted_to_quotient, edge_quotient_count, edge_classes
    ) or not _orbits_have_uniform_values(
        edge_lifted_to_quotient, edge_quotient_count, protected_edges
    ):
        raise ValueError("Periodic feature controls must agree over every edge orbit.")
    vertex_map = periodic_entity_orbit_map(mesh, 0)
    if not _orbits_have_uniform_values(
        np.asarray(vertex_map.lifted_to_quotient, dtype=np.int64),
        vertex_map.quotient_entity_ids.size,
        fixed_vertices,
    ):
        raise ValueError(
            "Periodic fixed-vertex controls must agree over every vertex orbit."
        )
    if dimension == 2:
        # The lifted mesh cuts the quotient along a fundamental-domain seam (and
        # a multi-period cover along its outer boundary), so such edges have one
        # incident lifted cell per orbit member. Boundary and material-interface
        # edges are decided by the quotient cell incidences of each edge orbit.
        incident, lowest, highest = periodic_quotient_facet_cell_classes(
            mesh, cell_classes
        )
        required_class = (incident != 2) | (lowest != highest)
        reserved_class = len(specification.protected_features) + 1
        edge_classes[required_class & (edge_classes == 0)] = reserved_class
    return cell_classes, edge_classes, protected_edges, fixed_vertices, region_by_code


def _adapt_periodic_triangles(
    source: NativePeriodicSource,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    mesh: CellMesh,
    source_regions: np.ndarray | None,
    metric_controls: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[int, RegionControl],
    ],
    /,
) -> tuple[
    CellMesh,
    tuple[np.ndarray, ...],
    np.ndarray | None,
    Any,
    dict[int, RegionControl],
]:
    if mesh.topological_dimension != 2 or any(
        block.cell_kind != "triangle" for block in mesh.blocks
    ):
        raise ValueError("Periodic local metric transactions require a triangle mesh.")
    cell_classes, edge_classes, protected_edges, fixed_vertices, region_controls = (
        metric_controls
    )
    source_ids = (
        np.asarray(source.scope_entity_ids(0), dtype=np.int64)
        if isinstance(source.domain, PeriodicPointOrbits)
        else _periodic_quotient_entity_ids(mesh, 0)
    )
    source_size_entity_set_id = (
        source.scope_entity_set_id(0)
        if isinstance(source.domain, PeriodicPointOrbits)
        else _periodic_quotient_entity_set_id(mesh, 0)
    )
    metric = periodic_metric_from_uniform_controls(
        mesh,
        specification,
        source.source_id,
        source.source_revision,
        source_ids,
        source_size_entity_set_id,
    )
    from .. import _native_periodic

    outcome = _native_periodic.execute_local_metric_adaptation(
        mesh,
        metric,
        cell_classes=cell_classes,
        edge_classes=edge_classes,
        protected_edges=protected_edges,
        fixed_vertices=fixed_vertices,
        predicate_mode=PredicateMode.EXACT,
        topology_operations=True,
        relocation=True,
    )
    evidence = outcome.evidence
    if not evidence.converged:
        # A valid but unmet candidate is not request success: the stall and the
        # refusal reason of every remaining edge orbit are reported.
        status = "stalled" if evidence.stalled else "incomplete"
        raise MeshingFailure(
            MeshingFailureCategory.COMPLIANCE_FAILED,
            "Periodic metric adaptation did not meet the unit-edge criterion; "
            f"status={status}, {evidence.out_of_range_edges} edges remain outside "
            "the accepted range"
            + "".join(
                f"; metric length {length:.4f}: {reason}"
                for length, reason in evidence.stalled_edges
            )
            + ".",
            stage="periodic-metric-adaptation",
            evidence=MeshingFailureEvidence(
                achieved_quantities=tuple(
                    (f"stalled_edge_{index}_metric_length", length)
                    for index, (length, _) in enumerate(evidence.stalled_edges)
                ),
                checkpoint=f"periodic-metric-adaptation:{status}",
                logical_findings=tuple(
                    f"stalled_edge_{index}: {reason}"
                    for index, (_, reason) in enumerate(evidence.stalled_edges)
                ),
            ),
        )
    target = stage_periodic_topology_edit(mesh, outcome.edit)
    if target is None or target.periodic_topology is None:
        raise ValueError("Periodic metric edit lost its quotient topology owner.")
    target_scopes = _periodic_target_size_scopes(
        mesh, target, outcome.edit, specification
    )
    target_regions = (
        None
        if source_regions is None
        else _target_cell_regions(mesh, target, outcome.edit, source_regions)
    )
    return target, target_scopes, target_regions, outcome.edit, region_controls


def _adapt_periodic_tetrahedra(
    source: NativePeriodicSource,
    specification: SurfaceMeshingSpec | VolumeMeshingSpec,
    mesh: CellMesh,
    source_regions: np.ndarray | None,
    metric_controls: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[int, RegionControl],
    ],
    coordinate_contract: SpatialCoordinateContract,
    /,
) -> tuple[
    CellMesh,
    tuple[np.ndarray, ...],
    np.ndarray | None,
    CellTopologyEdit,
    dict[int, RegionControl],
]:
    """Adapt a certified periodic P1 tetra source with the shared metric kernel.

    Boundary facets and material interfaces come from source incidence and
    region labels; this route has no separate facet-feature controls.
    """
    if (
        not isinstance(specification, VolumeMeshingSpec)
        or mesh.topological_dimension != 3
        or any(block.cell_kind != "tetrahedron" for block in mesh.blocks)
    ):
        raise ValueError(
            "Periodic tetra metric adaptation requires a 3D tetra volume request."
        )
    cell_classes, edge_classes, protected_edges, fixed_vertices, region_controls = (
        metric_controls
    )
    source_ids = (
        np.asarray(source.scope_entity_ids(0), dtype=np.int64)
        if isinstance(source.domain, PeriodicPointOrbits)
        else _periodic_quotient_entity_ids(mesh, 0)
    )
    source_size_entity_set_id = (
        source.scope_entity_set_id(0)
        if isinstance(source.domain, PeriodicPointOrbits)
        else _periodic_quotient_entity_set_id(mesh, 0)
    )
    metric = periodic_metric_from_uniform_controls(
        mesh,
        specification,
        source.source_id,
        source.source_revision,
        source_ids,
        source_size_entity_set_id,
    )
    certified_source = certify_cell_mesh(
        mesh,
        coordinate_contract,
        geometry=CellGeometrySpec.affine(mesh),
    )
    outcome = execute_tetra_metric_adaptation(
        certified_source,
        metric,
        cell_classes=cell_classes,
        facet_classes=np.zeros((mesh.entity_set(2).entity_ids.size,), dtype=np.int64),
        edge_classes=edge_classes,
        protected_edges=protected_edges,
        fixed_vertices=fixed_vertices,
        predicate_mode=PredicateMode.EXACT,
        topology_operations=True,
        relocation=True,
    )
    if not outcome.evidence.converged:
        raise MeshingFailure(
            MeshingFailureCategory.COMPLIANCE_FAILED,
            "Periodic tetra metric adaptation did not meet the unit-edge criterion; "
            f"status={outcome.evidence.status.value}, "
            f"{outcome.evidence.out_of_range_edges} edges remain outside the "
            "accepted range.",
            stage="periodic-tetra-metric-adaptation",
        )
    target = stage_periodic_topology_edit(mesh, outcome.edit)
    if target is None or target.periodic_topology is None:
        raise ValueError("Periodic tetra metric edit lost its quotient topology owner.")
    target_scopes = _periodic_target_size_scopes(
        mesh, target, outcome.edit, specification
    )
    target_regions = (
        None
        if source_regions is None
        else _target_cell_regions(mesh, target, outcome.edit, source_regions)
    )
    return target, target_scopes, target_regions, outcome.edit, region_controls


def _publish_algebraic_periodic_carrier(
    source: NativePeriodicSource, carrier: Any, /
) -> tuple[CellMesh, CellGeometrySpec, np.ndarray]:
    """Publish exact carrier sites and windings without rounding their identity.

    Carrier cells are quotient cells with arbitrary lattice anchors. Each cell is
    translated by the unique lattice vector placing its exact centroid in the
    half-open fundamental parallelogram, so the lifted carrier is one canonical
    fundamental domain independent of the carrier's face traversal start.
    """
    from ....discretization._cell_mesh import CellBlock
    from ....discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource
    from ....discretization._periodic_cell import PeriodicCell

    if isinstance(source.domain, PeriodicPointOrbits):
        cell = source.domain.cell
        reserved = np.asarray(source.domain.point_ids, dtype=np.int64)
        block_name = "periodic"
    else:
        topology = source.domain.periodic_topology
        if topology is None:
            raise ValueError(
                "An algebraic represented source requires periodic topology."
            )
        cell = topology.cell
        reserved = np.asarray(source.domain.vertex_global_ids, dtype=np.int64)
        block_name = source.domain.blocks[0].name
    if not isinstance(cell, PeriodicCell):
        raise ValueError("Algebraic periodic carriers require a translation lattice.")
    identities = tuple(carrier.site_identities)
    if len(identities) != len(carrier.exact_coordinates) or len(set(identities)) != len(
        identities
    ):
        raise ValueError(
            "Algebraic carrier site identities must uniquely cover its coordinates."
        )
    cells = np.asarray(carrier.simplices, dtype=np.int64)
    shifts = np.asarray(carrier.shifts, dtype=np.int64)
    regions = np.asarray(carrier.regions, dtype=np.int64)
    if (
        cells.ndim != 2
        or cells.shape[1] != 3
        or shifts.shape != (*cells.shape, 2)
        or regions.shape != (cells.shape[0],)
        or np.any(cells < 0)
        or np.any(cells >= len(identities))
    ):
        raise ValueError(
            "Algebraic carrier cells, windings, and regions are inconsistent."
        )
    vectors = np.asarray(cell.vectors, dtype=np.float64)
    exact_vectors = tuple(
        tuple(Fraction.from_float(float(value)) for value in row) for row in vectors
    )
    (a0, a1), (b0, b1) = exact_vectors
    determinant = a0 * b1 - a1 * b0
    shifts = shifts.copy()
    for row, (sites, row_shifts) in enumerate(zip(cells, shifts, strict=True)):
        corners = [
            tuple(
                carrier.exact_coordinates[int(site)][axis]
                + sum(
                    (int(shift[k]) * exact_vectors[k][axis] for k in range(2)),
                    Fraction(),
                )
                for axis in range(2)
            )
            for site, shift in zip(sites, row_shifts, strict=True)
        ]
        x = sum((corner[0] for corner in corners), Fraction()) / 3
        y = sum((corner[1] for corner in corners), Fraction()) / 3
        anchor = (
            floor((x * b1 - y * b0) / determinant),
            floor((a0 * y - a1 * x) / determinant),
        )
        shifts[row] -= np.asarray(anchor, dtype=np.int64)
    keys = {
        (int(site), tuple(int(value) for value in shift))
        for site, shift in zip(cells.reshape(-1), shifts.reshape((-1, 2)), strict=True)
    }
    if {site for site, _ in keys} != set(range(len(identities))):
        raise ValueError("Every algebraic carrier site must occur in the quotient cells.")
    root_keys = {}
    for site in range(len(identities)):
        candidates = [key for key in keys if key[0] == site]
        zero = (site, (0, 0))
        root_keys[site] = zero if zero in keys else min(candidates)
    ordered_keys = sorted(keys, key=lambda key: (identities[key[0]], key[1]))
    key_rows = {key: row for row, key in enumerate(ordered_keys)}
    next_id = int(np.max(reserved, initial=-1)) + 1
    root_ids = {}
    for site in sorted(range(len(identities)), key=lambda row: identities[row]):
        kind, arguments = identities[site]
        if kind == "authored_source_root":
            root_ids[site] = int(arguments[0])
        else:
            root_ids[site] = next_id
            next_id += 1
    if len(set(root_ids.values())) != len(root_ids):
        raise ValueError("Algebraic source roots do not have distinct semantic IDs.")
    root_rows = np.empty(len(ordered_keys), dtype=np.int32)
    windings = np.empty((len(ordered_keys), 2), dtype=np.int64)
    vertex_ids = np.empty(len(ordered_keys), dtype=np.int64)
    exact_coordinates = []
    for row, (site, winding) in enumerate(ordered_keys):
        root_key = root_keys[site]
        root_rows[row] = key_rows[root_key]
        windings[row] = np.asarray(winding, dtype=np.int64) - np.asarray(
            root_key[1], dtype=np.int64
        )
        vertex_ids[row] = root_ids[site] if (site, winding) == root_key else next_id
        if (site, winding) != root_key:
            next_id += 1
        point = carrier.exact_coordinates[site]
        exact_coordinates.append(
            tuple(
                point[axis]
                + sum((winding[k] * exact_vectors[k][axis] for k in range(2)), Fraction())
                for axis in range(2)
            )
        )
    lifted_cells = np.asarray(
        [
            [
                key_rows[(int(site), tuple(int(value) for value in shift))]
                for site, shift in zip(sites, row_shifts, strict=True)
            ]
            for sites, row_shifts in zip(cells, shifts, strict=True)
        ],
        dtype=np.int32,
    )
    coordinates = np.asarray(
        [[float(value) for value in row] for row in exact_coordinates], dtype=np.float64
    )
    block = CellBlock(
        block_name,
        "triangle",
        lifted_cells,
        global_ids=np.arange(cells.shape[0], dtype=np.int64),
    )
    lifted = CellMesh(coordinates, (block,), vertex_global_ids=vertex_ids)
    witness = ExactPeriodicAlgebraicSource(
        tuple(exact_coordinates), vertex_ids, source.source_id, source.source_revision
    )
    periodic = PeriodicMeshTopology(
        lifted, cell, root_rows, windings, exact_coordinate_source=witness
    )
    mesh = CellMesh(
        coordinates, (block,), vertex_global_ids=vertex_ids, periodic_topology=periodic
    )
    affine = CellGeometrySpec.affine(mesh)
    geometry = CellGeometrySpec(
        dict(zip(affine.block_names, affine.elements, strict=True)),
        dict(zip(affine.block_names, affine.geometry_dofs, strict=True)),
        coordinates,
        source_map=witness,
        source_mesh=mesh,
    )
    return mesh, geometry, regions


def _minimum_periodic_triangle_angle(mesh: CellMesh, /) -> float:
    """Return the minimum interior angle (radians) over all realized 2D triangles."""
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    minimum = np.inf
    for block in mesh.blocks:
        if block.cell_count == 0:
            continue
        if block.cell_kind != "triangle":
            raise ValueError("Periodic surface angle quality requires triangular cells.")
        corners = coordinates[np.asarray(block.vertices, dtype=np.int64)]
        for corner in range(3):
            first = corners[:, (corner + 1) % 3] - corners[:, corner]
            second = corners[:, (corner + 2) % 3] - corners[:, corner]
            norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
            if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
                raise ValueError(
                    "Periodic surface angle quality requires nondegenerate triangles."
                )
            cosine = np.sum(first * second, axis=1) / norms
            angles = np.arccos(np.clip(cosine, -1.0, 1.0))
            minimum = min(minimum, float(np.min(angles)))
    if not np.isfinite(minimum):
        raise ValueError("Periodic surface angle quality requires at least one triangle.")
    return minimum
