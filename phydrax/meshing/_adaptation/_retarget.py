#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Geometry, reference-map, source-chart, and fidelity/coverage retargeting."""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from math import lcm
from typing import (
    Any,
    final,
    NamedTuple,
)

import numpy as np

from ...discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    PolyhedralBlock,
)
from ...discretization._adaptive_simplex import bisection_label_tables
from ...discretization._cell_geometry import (
    CellGeometryRestrictionSource,
    PerCellRestrictedCellGeometryElement,
    ScalarCoordinateElement,
)
from ...discretization._cell_geometry_transition_types import (
    CellGeometryTransition,
    CellGeometryTransitionEvidence,
    exact_linear_combinations,
)
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._coordinate_enclosure import (
    axes,
    compose_expression,
    coordinate_map_expressions,
    coordinate_reference_chain,
    coordinate_source_basis,
    evaluate_expression,
    expression_equal,
    ExpressionInput,
    linear_combinations,
)
from ...discretization._exact_plc_geometry import ExactPlcCellGeometrySource
from ...discretization._nested_reference import coarsen_reference_cell_maps
from ...discretization._nested_reference_types import (
    evaluate_reference_chart_arguments,
    exact_reference_cell_vertices,
    exact_reference_vertices,
    freeze_reference_chart_arguments,
    NestedReferenceWitnesses,
    reference_chart_arguments_identity,
    ReferenceCellMapWitnesses,
    ReferenceCellPartition,
    validate_nested_reference_witnesses,
)
from ...discretization._reference_cell import reference_cell_topology
from ...discretization._surface_chart_records import (
    _exact_chart_from_tokens,
    rational_chart_tokens as surface_chart_tokens,
    SurfaceChartWitness,
    SurfaceRootMeshCellBinding,
)
from ...discretization.fem import lagrange_element
from ...geometry._affine_plc_domain import AffinePlcDomain
from ...geometry._domain_coverage import PiecewiseLinearDomain
from ...geometry._planar_coverage import PlcSourcePointWitness
from ...geometry._source_boundary_records import (
    rational_chart_tokens,
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from ...geometry._source_fidelity import ValidatedSourceFidelityWitness
from ...geometry._source_fidelity_certificate import SourceFidelityWitness
from ...geometry.implicit._chart_restriction import ImplicitChartPremise
from ...geometry.implicit._tubular_projection_coverage import (
    TubularProjectionBoundaryWitness,
    TubularProjectionCoverageTransportWitness,
)
from .._association import GeometryAssociation
from .._bisection import (
    _SUBDIVISION,
    BisectionHierarchy,
)
from .._certification_inputs import (
    MeshCertificationInputs,
    ScopedFidelityInput,
    validate_fidelity_witnesses,
)
from .._layer_core_root_geometry import ComputedLayerCoreRoot
from .._lineage import (
    EntityLineageKind,
    MeshLineage,
    VertexInterpolationStencil,
)
from .._mixed_adaptation import (
    _mixed_coarsening_reference_transforms,
    MixedCoarseningMap,
)
from .._plc_association_transfer import renew_plc_source_point_witness
from .._polyhedral_adaptation import PolyhedralCoverageRenewal
from .._result import CellMeshingResult
from .._surface_association_transfer import _curve_edges_with_root_ancestry
from .._topology_edit import (
    _exact_stencil_rows,
    CellTopologyEdit,
    entity_keys,
    nested_reference_witnesses_from_edit,
    reference_cell_maps_from_edit,
)
from ._contracts import (
    _cell_ids,
    _INHERITING_KINDS,
)


def _transition_regions(
    source_inputs: MeshCertificationInputs,
    target: CellMesh,
    lineage: MeshLineage,
    /,
) -> np.ndarray | None:
    """Reassign every target cell from complete, same-material source lineage."""
    if source_inputs.domain is None:
        return None
    if source_inputs.cell_regions is None:
        raise ValueError("A retained source domain has no material assignments.")
    source_regions = dict(
        zip(
            np.asarray(source_inputs.cell_global_ids, dtype=np.int64).tolist(),
            np.asarray(source_inputs.cell_regions, dtype=np.int64).tolist(),
            strict=True,
        )
    )
    target_ids = np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in target.blocks]
    )
    contributions: dict[int, list[int]] = {}
    relation = lineage.entity_lineage(target.topological_dimension)
    for source_id, target_id, kind in zip(
        np.asarray(relation.source_global_ids, dtype=np.int64),
        np.asarray(relation.target_global_ids, dtype=np.int64),
        np.asarray(relation.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        if int(kind) not in _INHERITING_KINDS:
            continue
        try:
            region = source_regions[int(source_id)]
        except KeyError as error:
            raise ValueError(
                "Cell lineage names a cell outside retained source regions."
            ) from error
        contributions.setdefault(int(target_id), []).append(region)
    assignments = np.empty(target_ids.shape, dtype=np.int64)
    for row, identifier in enumerate(target_ids.tolist()):
        values = contributions.get(int(identifier), ())
        if not values:
            raise ValueError(
                f"Target cell {identifier} has no source region ancestry; source coverage cannot be retained."
            )
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Target cell {identifier} merges different source regions.")
        assignments[row] = values[0]
    return assignments


def _transition_junctions(
    source_inputs: MeshCertificationInputs,
    target: CellMesh,
    lineage: MeshLineage,
    /,
) -> np.ndarray | None:
    if source_inputs.junction_vertices is None:
        return None
    wanted = set(int(value) for value in np.asarray(source_inputs.junction_vertices))
    relation = lineage.entity_lineage(0)
    targets = {
        int(target_id)
        for source_id, target_id, kind in zip(
            np.asarray(relation.source_global_ids, dtype=np.int64),
            np.asarray(relation.target_global_ids, dtype=np.int64),
            np.asarray(relation.relation_kinds, dtype=np.int32),
            strict=True,
        )
        if int(source_id) in wanted and int(kind) in _INHERITING_KINDS
    }
    if len(targets) != len(wanted):
        raise ValueError("A declared source junction lost its target vertex ancestry.")
    target_ids = set(int(value) for value in np.asarray(target.vertex_global_ids))
    if not targets <= target_ids:
        raise ValueError("A declared source junction maps outside the target mesh.")
    return np.asarray(sorted(targets), dtype=np.int64)


def _piecewise_linear_geometry(mesh: CellMesh, geometry: CellGeometrySpec, /) -> bool:
    """Recognize an actual P1 map by exact represented coordinate expressions."""
    try:
        elements, routes, coefficients = geometry.resolve(mesh)
        points = np.asarray(coefficients, dtype=np.float64)
        mesh_points = np.asarray(mesh.coordinates, dtype=np.float64)
        shared_bank = np.array_equal(points, mesh_points)
        for block, element, route in zip(mesh.blocks, elements, routes, strict=True):
            if not isinstance(element, ScalarCoordinateElement):
                return False
            nodal = lagrange_element(block.cell_kind, 1)
            vertices = np.asarray(block.vertices)
            rows = np.asarray(route)
            if element is nodal:
                # The nodal coefficients uniquely determine this P1 map.
                if not (shared_bank and np.array_equal(rows, vertices)) and (
                    not np.array_equal(points[rows], mesh_points[vertices])
                ):
                    return False
                continue
            linear = coordinate_source_basis(nodal)
            for row, route_row in enumerate(rows):
                actual = coordinate_map_expressions(
                    element, points[route_row], cell_row=row
                )
                corner_points = mesh_points[vertices[row]]
                expected = linear_combinations(
                    linear,
                    tuple(
                        tuple(Fraction(float(value)) for value in corner_points[:, axis])
                        for axis in range(mesh.ambient_dimension)
                    ),
                )
                if any(
                    not expression_equal(left, right)
                    for left, right in zip(actual, expected, strict=True)
                ):
                    return False
    except (TypeError, ValueError, NotImplementedError):
        return False
    return True


def _same_volume_boundary_geometry(source: CellMesh, target: CellMesh, /) -> bool:
    if (
        source.topological_dimension != 3
        or target.topological_dimension != 3
        or source.topology_id != target.topology_id
    ):
        return False
    source_mask = np.asarray(
        source.topology.entities(0).subset("boundary").mask, dtype=np.bool_
    )
    target_mask = np.asarray(
        target.topology.entities(0).subset("boundary").mask, dtype=np.bool_
    )
    source_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    source_boundary = source_ids[source_mask]
    target_boundary = target_ids[target_mask]
    if not np.array_equal(np.sort(source_boundary), np.sort(target_boundary)):
        return False
    source_rows = {int(identifier): row for row, identifier in enumerate(source_ids)}
    target_rows = {int(identifier): row for row, identifier in enumerate(target_ids)}
    source_coordinates = np.asarray(source.coordinates, dtype=np.float64)
    target_coordinates = np.asarray(target.coordinates, dtype=np.float64)
    return all(
        np.array_equal(
            source_coordinates[source_rows[int(identifier)]],
            target_coordinates[target_rows[int(identifier)]],
        )
        for identifier in source_boundary
    )


def _reference_map_rows(
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    /,
    *,
    validated: bool = False,
) -> dict[int, tuple[ReferenceCellMapWitnesses, int, tuple[tuple[Fraction, ...], ...]]]:
    """Exact corner rows by target cell ID.

    ``validated`` states that the caller has just validated these witnesses and
    each carries its exact bank, which is then read instead of re-validated.
    """
    result = {}
    for witness in reference_maps:
        exact = (
            witness.source_reference_exact_vertices
            if validated and witness.source_reference_exact_vertices is not None
            else exact_reference_cell_vertices(witness)
        )
        for row, identifier in enumerate(
            np.asarray(witness.target_cell_ids, dtype=np.int64).tolist()
        ):
            if identifier in result:
                raise ValueError("Reference maps assign one target cell more than once.")
            result[identifier] = (witness, row, exact[row])
    return result


def _reference_chart_basis(cell_kind: str, /) -> tuple[Any, ...]:
    return coordinate_source_basis(lagrange_element(cell_kind, 1))


def _reference_chart_from_basis(
    basis: tuple[Any, ...],
    points: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[Any, ...]:
    if len(basis) != len(points):
        raise ValueError(
            "Exact reference map corners do not match the target cell basis."
        )
    dimension = len(points[0])
    return exact_linear_combinations(
        basis,
        tuple(tuple(point[axis] for point in points) for axis in range(dimension)),
    )


def _reference_chart_expressions(
    cell_kind: str,
    points: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[Any, ...]:
    return _reference_chart_from_basis(_reference_chart_basis(cell_kind), points)


def _available_reference_maps(
    source: CellMesh,
    target: CellMesh,
    edit: CellTopologyEdit,
    /,
) -> tuple[ReferenceCellMapWitnesses, ...]:
    dimension = source.topological_dimension
    relation = next(
        (value for value in edit.relations if value.dimension == dimension), None
    )
    if relation is None:
        raise ValueError(
            "Topology edit has no top-cell lineage for exact reference maps."
        )
    source_rows = {
        int(identifier): (block, row)
        for block in source.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    target_kinds = {
        int(identifier): block.cell_kind
        for block in target.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    source_kinds = {
        int(identifier): block.cell_kind
        for block in source.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    refinement = nested_reference_witnesses_from_edit(source, target, edit)
    refined = {}
    if refinement is not None:
        exact_rows = exact_reference_vertices(refinement)
        refined = {
            int(target_id): (int(source_id), exact)
            for target_id, source_id, exact in zip(
                np.asarray(refinement.fine_cell_ids, dtype=np.int64),
                np.asarray(refinement.coarse_cell_ids, dtype=np.int64),
                exact_rows,
                strict=True,
            )
        }
    target_vertex_ids = np.asarray(edit.vertex_global_ids, dtype=np.int64)
    stencil_sources = np.asarray(edit.stencil_sources, dtype=np.int64)
    stencil_weights = np.asarray(edit.stencil_weights, dtype=np.float64)
    stencil_valid = np.asarray(edit.stencil_valid, dtype=np.bool_)
    vertex_rows = {
        int(identifier): row for row, identifier in enumerate(target_vertex_ids)
    }
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    grouped: dict[
        tuple[str, str], list[tuple[int, int, tuple[tuple[Fraction, ...], ...]]]
    ] = {}
    source_keys = np.asarray(relation.source_keys, dtype=np.int64)
    target_keys = np.asarray(relation.target_keys, dtype=np.int64)
    kinds = np.asarray(relation.kinds, dtype=np.int32)
    target_rows = {
        int(identifier): (block, row)
        for block in target.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    for source_id_raw, target_id_raw, kind in zip(
        source_keys[:, 0], target_keys[:, 0], kinds, strict=True
    ):
        source_id, target_id = int(source_id_raw), int(target_id_raw)
        if int(kind) == int(EntityLineageKind.REFINED_FROM):
            mapped = refined.get(target_id)
            if mapped is None or mapped[0] != source_id:
                raise ValueError(
                    "Refined cell lineage has no exact nested reference map."
                )
            exact = mapped[1]
        elif int(kind) in (
            int(EntityLineageKind.PRESERVED),
            int(EntityLineageKind.RELOCATED),
        ):
            source_owner = source_rows.get(source_id)
            target_owner = target_rows.get(target_id)
            if source_owner is None or target_owner is None:
                raise ValueError("Preserved cell lineage names an absent endpoint cell.")
            source_block, source_row = source_owner
            target_block, target_row = target_owner
            if target_block.cell_kind != source_block.cell_kind:
                raise ValueError(
                    "Preserved cell lineage changes its reference-cell family."
                )
            source_topology = reference_cell_topology(source_block.cell_kind)
            source_global_vertices = source_vertex_ids[
                np.asarray(source_block.vertices[source_row], dtype=np.int64)
            ]
            source_slots = {
                int(identifier): row
                for row, identifier in enumerate(source_global_vertices)
            }
            target_global_vertices = np.asarray(target.vertex_global_ids, dtype=np.int64)[
                np.asarray(target_block.vertices[target_row], dtype=np.int64)
            ]
            exact_points = []
            for vertex_id in target_global_vertices.tolist():
                stencil_row = vertex_rows.get(int(vertex_id))
                if stencil_row is None:
                    raise ValueError(
                        "Preserved cell corner lacks its exact vertex stencil."
                    )
                active = stencil_valid[stencil_row]
                active_ids = stencil_sources[stencil_row, active]
                active_weights = stencil_weights[stencil_row, active]
                accumulated = [Fraction(0) for _ in source_global_vertices]
                for active_id, weight in zip(active_ids, active_weights, strict=True):
                    slot = source_slots.get(int(active_id))
                    if slot is None:
                        raise ValueError(
                            "Preserved vertex ancestry escapes its source cell."
                        )
                    accumulated[slot] += Fraction(float(weight))
                if sum(accumulated, Fraction(0)) != 1:
                    raise ValueError("Preserved vertex stencils must sum exactly to one.")
                exact_points.append(
                    tuple(
                        sum(
                            (
                                accumulated[corner]
                                * Fraction(float(source_topology.vertices[corner][axis]))
                                for corner in range(len(source_global_vertices))
                            ),
                            Fraction(0),
                        )
                        for axis in range(dimension)
                    )
                )
            exact = tuple(exact_points)
        else:
            continue
        target_kind = target_kinds.get(target_id)
        source_kind = source_kinds.get(source_id)
        if target_kind is None or source_kind is None:
            raise ValueError("Exact reference maps name cells outside an endpoint mesh.")
        grouped.setdefault((target_kind, source_kind), []).append(
            (target_id, source_id, exact)
        )
    # Cells outside the edit keep their stable ID and corners: identity charts.
    related = {int(value) for value in target_keys[:, 0]}
    target_vertex_table = np.asarray(target.vertex_global_ids, dtype=np.int64)
    for target_block in target.blocks:
        target_cells = np.asarray(target_block.vertices, dtype=np.int64)
        for row, identifier in enumerate(
            np.asarray(target_block.global_ids, dtype=np.int64).tolist()
        ):
            source_owner = source_rows.get(int(identifier))
            if int(identifier) in related or source_owner is None:
                continue
            source_block, source_row = source_owner
            if source_block.cell_kind != target_block.cell_kind or not np.array_equal(
                source_vertex_ids[np.asarray(source_block.vertices[source_row])],
                target_vertex_table[target_cells[row]],
            ):
                continue
            grouped.setdefault(
                (target_block.cell_kind, source_block.cell_kind), []
            ).append(
                (
                    int(identifier),
                    int(identifier),
                    _fraction_reference_corners(target_block.cell_kind),
                )
            )
    result = []
    for (target_kind, source_kind), rows in sorted(grouped.items()):
        rows.sort(key=lambda value: value[0])
        exact = tuple(value[2] for value in rows)
        execution = np.asarray(
            [[[float(value) for value in point] for point in cell] for cell in exact],
            dtype=np.float64,
        )
        witness = ReferenceCellMapWitnesses(
            np.asarray([value[0] for value in rows], dtype=np.int64),
            np.asarray([value[1] for value in rows], dtype=np.int64),
            target_kind,
            source_kind,
            execution,
            exact,
        )
        exact_reference_cell_vertices(witness)
        result.append(witness)
    return tuple(result)


def _propagate_bisection_reference_vertices(
    coarse_id: int,
    reference_by_vertex: dict[int, tuple[Fraction, ...]],
    dimension: int,
    subsets: tuple[tuple[int, ...], ...],
    records: dict[int, int],
    record_parent_tags: np.ndarray,
    record_parent_vertices: np.ndarray,
    record_midpoints: np.ndarray,
    record_children: np.ndarray,
    subdivisions: dict[int, int],
    subdivision_rows: np.ndarray,
    subdivision_vertices: np.ndarray,
    subdivision_children: np.ndarray,
    /,
) -> None:
    """Traverse retained parents and compose exact subdivision/bisection locations."""
    parent_queue = [coarse_id]
    visited: set[int] = set()
    while parent_queue:
        parent_id = parent_queue.pop()
        if parent_id in visited:
            continue
        visited.add(parent_id)
        row = records.get(parent_id)
        if row is None:
            row = subdivisions.get(parent_id)
            if row is None:
                continue
            parent_corners: list[tuple[Fraction, ...]] = []
            for vertex in subdivision_rows[row]:
                corner = reference_by_vertex.get(int(vertex))
                if corner is None:
                    raise ValueError("Subdivision corner lacks exact parent coordinates.")
                parent_corners.append(corner)
            for subset, created in zip(subsets, subdivision_vertices[row], strict=True):
                share = Fraction(1, len(subset))
                created_reference = tuple(
                    share * sum(values, Fraction(0))
                    for values in zip(
                        *(parent_corners[position] for position in subset),
                        strict=True,
                    )
                )
                previous = reference_by_vertex.get(int(created))
                if previous is not None and previous != created_reference:
                    raise ValueError(
                        "Bisection hierarchy assigns one vertex two exact parent "
                        "locations."
                    )
                reference_by_vertex[int(created)] = created_reference
            parent_queue.extend(int(value) for value in subdivision_children[row])
            continue
        tag = int(record_parent_tags[row])
        vertices = record_parent_vertices[row]
        positions = bisection_label_tables(dimension).position
        if not 1 <= tag < positions.size:
            raise ValueError("Bisection parent tag is outside the label tables.")
        first = int(vertices[0])
        second = int(vertices[positions[tag]])
        first_reference = reference_by_vertex.get(first)
        second_reference = reference_by_vertex.get(second)
        if first_reference is None or second_reference is None:
            raise ValueError(
                "Bisection midpoint endpoint lacks exact parent coordinates."
            )
        midpoint = int(record_midpoints[row])
        midpoint_reference = tuple(
            (left + right) / 2
            for left, right in zip(first_reference, second_reference, strict=True)
        )
        previous = reference_by_vertex.get(midpoint)
        if previous is not None and previous != midpoint_reference:
            raise ValueError(
                "Bisection hierarchy assigns one vertex two exact parent locations."
            )
        reference_by_vertex[midpoint] = midpoint_reference
        parent_queue.extend(int(value) for value in record_children[row])


def _bisection_coarsening_witness(
    source: CellMesh,
    target: CellMesh,
    edit: CellTopologyEdit,
    hierarchy: BisectionHierarchy | None,
    /,
) -> NestedReferenceWitnesses | None:
    """Compose exact bisection midpoint ancestry from active leaves to restored parents."""
    if hierarchy is None:
        return None
    if (
        hierarchy.dimension != source.topological_dimension
        or source.topological_dimension not in (2, 3)
    ):
        raise ValueError(
            "Bisection hierarchy dimension differs from its coarsening mesh."
        )
    relation = next(
        (
            value
            for value in edit.relations
            if value.dimension == source.topological_dimension
        ),
        None,
    )
    if relation is None:
        raise ValueError("Coarsening topology edit lacks top-cell lineage.")
    source_ids = np.asarray(relation.source_keys, dtype=np.int64)[:, 0]
    target_ids = np.asarray(relation.target_keys, dtype=np.int64)[:, 0]
    kinds = np.asarray(relation.kinds, dtype=np.int32)
    selected = kinds == int(EntityLineageKind.COARSENED_INTO)
    if not np.any(selected):
        return None
    fine_to_coarse = {
        int(fine): int(coarse)
        for fine, coarse in zip(source_ids[selected], target_ids[selected], strict=True)
    }
    if len(fine_to_coarse) != int(np.count_nonzero(selected)):
        raise ValueError("A coarsened source cell maps to more than one target parent.")
    records = {
        int(parent): row
        for row, parent in enumerate(
            np.asarray(hierarchy.record_parent_ids, dtype=np.int64)
        )
    }
    if len(records) != np.asarray(hierarchy.record_parent_ids).size:
        raise ValueError("Bisection hierarchy repeats an exact parent record.")
    record_parent_vertices = np.asarray(hierarchy.record_parent_vertices, dtype=np.int64)
    record_parent_tags = np.asarray(hierarchy.record_parent_tags, dtype=np.int64)
    record_children = np.asarray(hierarchy.record_child_ids, dtype=np.int64)
    record_midpoints = np.asarray(hierarchy.record_vertex_ids, dtype=np.int64)
    if (
        record_parent_vertices.shape != (len(records), source.topological_dimension + 1)
        or record_parent_tags.shape != (len(records),)
        or record_children.shape != (len(records), 2)
        or record_midpoints.shape != (len(records),)
    ):
        raise ValueError("Bisection hierarchy exact parent/child banks are misaligned.")
    subdivisions = {
        int(parent): row
        for row, parent in enumerate(
            np.asarray(hierarchy.subdivision_parent_ids, dtype=np.int64)
        )
    }
    subdivision_rows = np.sort(
        np.asarray(hierarchy.subdivision_parent_rows, dtype=np.int64), axis=1
    )
    subdivision_children = np.asarray(hierarchy.subdivision_child_ids, dtype=np.int64)
    subdivision_vertices = np.asarray(hierarchy.subdivision_vertex_ids, dtype=np.int64)
    subsets = _SUBDIVISION[source.topological_dimension][0]
    target_cells = {
        int(identifier): (block, row)
        for block in target.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_cells = {
        int(identifier): (block, row)
        for block in source.blocks
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    fine_reference: dict[int, tuple[tuple[Fraction, ...], ...]] = {}
    for coarse_id in sorted(set(fine_to_coarse.values())):
        root = target_cells.get(coarse_id)
        record_row = records.get(coarse_id, subdivisions.get(coarse_id))
        if root is None or record_row is None:
            raise ValueError("Coarsening target is not a retained refinement parent.")
        root_block, root_row = root
        if root_block.cell_kind not in ("triangle", "tetrahedron", "simplex:3"):
            raise ValueError("Exact bisection coarsening maps require simplex parents.")
        root_vertices = target_vertex_ids[
            np.asarray(root_block.vertices[root_row], dtype=np.int64)
        ]
        topology = reference_cell_topology(root_block.cell_kind)
        reference_by_vertex = {
            int(vertex): tuple(Fraction(float(value)) for value in reference)
            for vertex, reference in zip(root_vertices, topology.vertices, strict=True)
        }
        _propagate_bisection_reference_vertices(
            coarse_id,
            reference_by_vertex,
            source.topological_dimension,
            subsets,
            records,
            record_parent_tags,
            record_parent_vertices,
            record_midpoints,
            record_children,
            subdivisions,
            subdivision_rows,
            subdivision_vertices,
            subdivision_children,
        )
        for fine_id, parent_id in fine_to_coarse.items():
            if parent_id != coarse_id:
                continue
            fine = source_cells.get(fine_id)
            if fine is None:
                raise ValueError("Coarsening lineage names an absent active source cell.")
            fine_block, fine_row = fine
            if fine_block.cell_kind != root_block.cell_kind:
                raise ValueError("Bisection coarsening changed its simplex family.")
            corners = source_vertex_ids[
                np.asarray(fine_block.vertices[fine_row], dtype=np.int64)
            ]
            try:
                fine_reference[fine_id] = tuple(
                    reference_by_vertex[int(vertex)] for vertex in corners
                )
            except KeyError as error:
                raise ValueError(
                    "A coarsened fine corner lacks exact hierarchy ancestry."
                ) from error
    fine_ids = np.asarray(sorted(fine_reference), dtype=np.int64)
    coarse_ids = np.asarray(
        [fine_to_coarse[int(value)] for value in fine_ids], dtype=np.int64
    )
    exact = tuple(fine_reference[int(value)] for value in fine_ids)
    execution = np.asarray(
        [[[float(value) for value in point] for point in cell] for cell in exact],
        dtype=np.float64,
    )
    witness = NestedReferenceWitnesses(
        fine_ids,
        coarse_ids,
        execution,
        fine_reference_exact_vertices=exact,
    )
    validate_nested_reference_witnesses(witness, dimension=source.topological_dimension)
    return witness


def _identity_reference_maps_for_transition(
    source: CellMesh, target: CellMesh, /
) -> tuple[ReferenceCellMapWitnesses, ...]:
    """Bind exact same-cell local reference charts across a fixed topology."""
    if source.topology_id != target.topology_id:
        raise ValueError("Identity reference maps require identical cell topology.")
    source_blocks = {block.name: block for block in source.blocks}
    source_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    result = []
    for target_block in target.blocks:
        source_block = source_blocks.get(target_block.name)
        if source_block is None or source_block.cell_kind != target_block.cell_kind:
            raise ValueError(
                "Identity reference maps require matching endpoint cell blocks."
            )
        source_ids = np.asarray(source_block.global_ids, dtype=np.int64)
        target_ids = np.asarray(target_block.global_ids, dtype=np.int64)
        source_corners = source_vertex_ids[
            np.asarray(source_block.vertices, dtype=np.int64)
        ]
        target_corners = target_vertex_ids[
            np.asarray(target_block.vertices, dtype=np.int64)
        ]
        if not np.array_equal(source_ids, target_ids) or not np.array_equal(
            source_corners, target_corners
        ):
            raise ValueError(
                "Identity reference maps require unchanged stable cell-corner identity."
            )
        topology = reference_cell_topology(target_block.cell_kind)
        exact = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in topology.vertices
        )
        exact_bank = tuple(exact for _ in range(target_block.cell_count))
        result.append(
            ReferenceCellMapWitnesses(
                target_ids,
                source_ids,
                target_block.cell_kind,
                source_block.cell_kind,
                np.asarray(
                    [
                        [[float(value) for value in point] for point in cell]
                        for cell in exact_bank
                    ],
                    dtype=np.float64,
                ),
                exact_bank,
            )
        )
    return tuple(result)


class _RootParent(NamedTuple):
    """Root cell of one source cell under a retained root restriction."""

    cell_id: int
    block_name: str | None
    vertex_ids: np.ndarray


class _CoarsenedChart(NamedTuple):
    """Exact restored-parent→root chart of one coarsened target cell."""

    root: ScalarCoordinateElement
    route: np.ndarray
    parent: _RootParent
    root_kind: str
    arguments: tuple[Any, ...]
    exact_points: tuple[tuple[Fraction, ...], ...]


def _fraction_reference_corners(cell_kind: str, /) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(Fraction(float(value)) for value in point)
        for point in reference_cell_topology(cell_kind).vertices
    )


def _source_root_parents(source: CellMeshingResult, /) -> dict[int, _RootParent] | None:
    """Root parent of every source cell when the source map is itself a restriction."""
    restriction = source.geometry.restriction_source
    if restriction is None:
        return None
    parent_ids = restriction.block_parent_cell_ids
    parent_vertices = restriction.block_parent_vertex_ids
    root_blocks = restriction.block_source_blocks
    result: dict[int, _RootParent] = {}
    for block in source.mesh.blocks:
        if block.name not in parent_ids:
            raise ValueError("Source restriction ancestry must name every source block.")
        root_block = None if root_blocks is None else root_blocks[block.name]
        vertices = np.asarray(parent_vertices[block.name], dtype=np.int64)
        for row, (global_id, parent_id) in enumerate(
            zip(
                np.asarray(block.global_ids, dtype=np.int64).tolist(),
                np.asarray(parent_ids[block.name], dtype=np.int64).tolist(),
                strict=True,
            )
        ):
            result[int(global_id)] = _RootParent(
                int(parent_id), root_block, vertices[row][vertices[row] >= 0]
            )
    return result


def _coarsened_root_charts(
    source: CellMeshingResult,
    target: CellMesh,
    coarsening: NestedReferenceWitnesses,
    roots: dict[int, _RootParent] | None,
    /,
) -> dict[int, _CoarsenedChart]:
    """Restore each coarsened parent's exact root chart from its children's charts.

    Every child carries one exact chart into its root cell. Composing it with the
    inverse child→parent bisection map must give one and the same parent chart and
    root cell for all children of a family; otherwise no exact parent map exists.
    """
    if roots is None:
        raise ValueError(
            "Coarsening a non-P1 map needs the retained root restriction of its children."
        )
    elements, routes, _ = source.geometry.resolve(source.mesh)
    fine_to_root: dict[str, ReferenceCellMapWitnesses] = {}
    child_roots: dict[int, tuple[ScalarCoordinateElement, np.ndarray]] = {}
    for block, element, route in zip(source.mesh.blocks, elements, routes, strict=True):
        if not isinstance(element, ScalarCoordinateElement):
            raise ValueError("Source coordinate map has no exact scalar ancestry.")
        corners = _fraction_reference_corners(block.cell_kind)
        route_rows = np.asarray(route, dtype=np.int64)
        charts = []
        exact = []
        root_ids = []
        root_kinds = set()
        interned_charts = {}
        for row, identifier in enumerate(
            np.asarray(block.global_ids, dtype=np.int64).tolist()
        ):
            root, chart = coordinate_reference_chain(element, cell_row=row)
            key = reference_chart_arguments_identity((chart,))
            retained = interned_charts.get(key)
            if retained is None:
                frozen = freeze_reference_chart_arguments((chart,))[0]
                raw_points = tuple(
                    evaluate_reference_chart_arguments(block.cell_kind, frozen, point)
                    for point in corners
                )
                if any(
                    not isinstance(value, Fraction)
                    for point in raw_points
                    for value in point
                ):
                    raise ValueError("Source root-chart corners must be exact rationals.")
                points = tuple(
                    tuple(value for value in point if isinstance(value, Fraction))
                    for point in raw_points
                )
                retained = (frozen, points)
                interned_charts[key] = retained
            charts.append(retained[0])
            exact.append(retained[1])
            root_ids.append(roots[int(identifier)].cell_id)
            root_kinds.add(root.cell_kind)
            child_roots[int(identifier)] = (root, route_rows[row])
        if len(root_kinds) != 1:
            raise ValueError("One source block cannot mix root reference-cell kinds.")
        exact_bank = tuple(exact)
        fine_to_root[block.name] = ReferenceCellMapWitnesses(
            np.arange(block.cell_count, dtype=np.int64),
            np.asarray(root_ids, dtype=np.int64),
            block.cell_kind,
            next(iter(root_kinds)),
            np.asarray(
                [
                    [[float(value) for value in point] for point in cell]
                    for cell in exact_bank
                ],
                dtype=np.float64,
            ),
            exact_bank,
            tuple(charts),
        )
    coarsened = coarsen_reference_cell_maps(coarsening, fine_to_root, source.mesh, target)
    children: dict[int, list[int]] = {}
    for fine_id, coarse_id in zip(
        np.asarray(coarsening.fine_cell_ids, dtype=np.int64).tolist(),
        np.asarray(coarsening.coarse_cell_ids, dtype=np.int64).tolist(),
        strict=True,
    ):
        children.setdefault(int(coarse_id), []).append(int(fine_id))
    result: dict[int, _CoarsenedChart] = {}
    for block in target.blocks:
        witness = coarsened.get(block.name)
        if witness is None:
            continue
        arguments = witness.source_reference_chart_arguments
        if arguments is None:
            raise ValueError("Coarsened root charts must retain exact chart arguments.")
        exact_bank = exact_reference_cell_vertices(witness)
        identifiers = np.asarray(block.global_ids, dtype=np.int64)
        for row, (local, root_id) in enumerate(
            zip(
                np.asarray(witness.target_cell_ids, dtype=np.int64).tolist(),
                np.asarray(witness.source_cell_ids, dtype=np.int64).tolist(),
                strict=True,
            )
        ):
            parent_id = int(identifiers[int(local)])
            family = children[parent_id]
            root, route = child_roots[family[0]]
            if any(
                child_roots[child][0].element_id != root.element_id
                or not np.array_equal(child_roots[child][1], route)
                for child in family[1:]
            ):
                raise ValueError(
                    f"Coarsened cell {parent_id} children bind different root coordinate dofs."
                )
            parent = roots[family[0]]
            if parent.cell_id != int(root_id):
                raise ValueError(
                    "Coarsened root chart disagrees with child root ancestry."
                )
            result[parent_id] = _CoarsenedChart(
                root,
                route,
                parent,
                witness.source_cell_kind,
                tuple(arguments[row]),
                exact_bank[row],
            )
    return result


def _coarsened_corner_coordinates(
    source: CellMeshingResult,
    target: CellMesh,
    coarse: dict[int, _CoarsenedChart],
    coarsening: NestedReferenceWitnesses,
    /,
) -> dict[int, tuple[tuple[Any, ...], ...]]:
    """Exact physical corners of restored parents, read at their children's corners."""
    parents = set(coarse)
    child_ids = [
        int(fine_id)
        for fine_id, coarse_id in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64).tolist(),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64).tolist(),
            strict=True,
        )
        if int(coarse_id) in parents
    ]
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    needed: set[int] = set()
    for block in target.blocks:
        for identifier, vertices in zip(
            np.asarray(block.global_ids, dtype=np.int64),
            np.asarray(block.vertices, dtype=np.int64),
            strict=True,
        ):
            if int(identifier) in parents:
                needed.update(int(value) for value in target_vertex_ids[vertices])
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    selected = set(child_ids)
    requests: list[int] = []
    request_points = []
    request_vertices = []
    for block in source.mesh.blocks:
        corners = _fraction_reference_corners(block.cell_kind)
        for identifier, vertices in zip(
            np.asarray(block.global_ids, dtype=np.int64),
            np.asarray(block.vertices, dtype=np.int64),
            strict=True,
        ):
            if int(identifier) not in selected:
                continue
            points = []
            vertex_ids = []
            for vertex, point in zip(source_vertex_ids[vertices], corners, strict=True):
                vertex_id = int(vertex)
                if vertex_id in needed:
                    needed.remove(vertex_id)
                    points.append(point)
                    vertex_ids.append(vertex_id)
            if points:
                requests.append(int(identifier))
                request_points.append(tuple(points))
                request_vertices.append(vertex_ids)
    if needed:
        raise ValueError("A restored parent corner is not a corner of its children.")
    images = source.geometry.evaluate_exact(
        source.mesh, np.asarray(requests, dtype=np.int64), tuple(request_points)
    )
    vertex_coordinates: dict[int, tuple[Any, ...]] = {}
    for vertices, corners in zip(request_vertices, images, strict=True):
        for vertex_id, coordinate in zip(vertices, corners, strict=True):
            vertex_coordinates[vertex_id] = tuple(coordinate)
    result: dict[int, tuple[tuple[Any, ...], ...]] = {}
    for block in target.blocks:
        vertices = np.asarray(block.vertices, dtype=np.int64)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64)):
            if int(identifier) not in parents:
                continue
            corner_ids = target_vertex_ids[vertices[row]].tolist()
            if any(int(vertex_id) not in vertex_coordinates for vertex_id in corner_ids):
                raise ValueError(
                    "A restored parent corner is not a corner of its children."
                )
            result[int(identifier)] = tuple(
                vertex_coordinates[int(vertex_id)] for vertex_id in corner_ids
            )
    return result


def _quotient_chart_bank(
    source: CellMeshingResult,
    target: CellMesh,
    exact_rows: tuple[tuple[Any, ...], ...] | None,
    /,
) -> ExactPlcCellGeometrySource | None:
    """Exact vertex bank of a periodic P1 target whose vertices are not binary64.

    Every exact row is a quotient-chart point (exact root position translated
    exactly by its winding); the target carries the canonical roundings. Without
    such a row the binary64 carrier is itself exact and needs no bank.
    """
    if exact_rows is None or all(
        Fraction(float(value)) == value for row in exact_rows for value in row
    ):
        return None
    vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    return ExactPlcCellGeometrySource(
        "periodic-quotient-chart",
        source.mesh.mesh_id,
        vertex_ids,
        exact_rows,
        vertex_source_entity_ids=(None,) * vertex_ids.size,
        vertex_occurrence_paths=((),) * vertex_ids.size,
    )


def _vertex_source_target_geometry(
    target: CellMesh, bank: ExactPlcCellGeometrySource | None, /
) -> CellGeometrySpec:
    """Publish a P1 target with its exact vertex bank and rounded carrier."""
    affine = CellGeometrySpec.affine(target)
    if bank is None:
        return affine
    return CellGeometrySpec(
        dict(zip(affine.block_names, affine.elements, strict=True)),
        {
            name: np.asarray(route)
            for name, route in zip(affine.block_names, affine.geometry_dofs, strict=True)
        },
        target.coordinates,
        source_map=bank,
        source_mesh=target,
    )


def _metric_exact_source_vertices(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[Fraction, ...], ...]:
    """Read the rational physical vertex bank from the accepted coordinate map."""
    if (
        geometry.exact_coordinate_bank is not None
        and geometry.coordinates.shape[0] == mesh.vertex_global_ids.size
        and mesh.blocks
        and all(block.cell_kind == mesh.blocks[0].cell_kind for block in mesh.blocks)
        and mesh.blocks[0].cell_kind in ("tetrahedron", "triangle")
    ):
        # A vertex-indexed nodal map reads its exact coefficient at each
        # reference corner. An authored bank also rules out chart lifting.
        elements, routes, _ = geometry.resolve(mesh)
        nodal = lagrange_element(mesh.blocks[0].cell_kind, 1)
        if all(
            element is nodal
            and np.array_equal(np.asarray(route), np.asarray(block.vertices))
            for block, element, route in zip(mesh.blocks, elements, routes, strict=True)
        ):
            covered = np.zeros(mesh.vertex_global_ids.size, dtype=np.bool_)
            for block in mesh.blocks:
                covered[np.asarray(block.vertices)] = True
            if not np.all(covered):
                raise ValueError(
                    "Exact source geometry does not cover every metric vertex."
                )
            rows = tuple(geometry.source_coordinates())
            if all(isinstance(value, Fraction) for point in rows for value in point):
                return tuple(
                    tuple(value for value in point if isinstance(value, Fraction))
                    for point in rows
                )
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    bank: dict[int, tuple[Fraction, ...]] = {}
    for block in mesh.blocks:
        identifiers = np.asarray(block.global_ids, dtype=np.int64)
        corners = _fraction_reference_corners(block.cell_kind)
        values = geometry.evaluate_exact(
            mesh, identifiers, tuple(corners for _ in identifiers)
        )
        for cell, points in zip(np.asarray(block.vertices), values, strict=True):
            for row, point in zip(cell, points, strict=True):
                if any(not isinstance(value, Fraction) for value in point):
                    raise ValueError(
                        "Local metric ancestry requires rational source vertices."
                    )
                exact = tuple(value for value in point if isinstance(value, Fraction))
                identifier = int(vertex_ids[int(row)])
                previous = bank.setdefault(identifier, exact)
                if previous != exact:
                    raise ValueError(
                        "Exact source maps disagree at a shared metric vertex."
                    )
    if len(bank) != vertex_ids.size:
        raise ValueError("Exact source geometry does not cover every metric vertex.")
    return tuple(bank[int(identifier)] for identifier in vertex_ids)


def _affine_edit_geometry(
    source: CellMeshingResult,
    target: CellMesh,
    edit: CellTopologyEdit,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None,
    /,
) -> CellGeometrySpec:
    """Preserve authored exact stencil images when the carrier must round them."""
    if exact_source_vertices is None:
        return CellGeometrySpec.affine(target)
    source_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    source_points = dict(zip(source_ids.tolist(), exact_source_vertices, strict=True))
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    exact_targets: dict[int, tuple[Fraction, ...]] = {}
    for identifier, terms in zip(
        np.asarray(edit.vertex_global_ids, dtype=np.int64).tolist(),
        _exact_stencil_rows(edit),
        strict=True,
    ):
        if len(terms) == 1:
            vertex, weight = terms[0]
            if weight != 1:
                raise ValueError("Exact metric source stencils must preserve constants.")
            if vertex not in source_points:
                raise ValueError(
                    "Exact metric source stencils must lie in their source cells."
                )
            exact_targets[identifier] = source_points[vertex]
            continue
        if not terms or sum((weight for _, weight in terms), Fraction(0)) != 1:
            raise ValueError("Exact metric source stencils must preserve constants.")
        if any(weight < 0 or vertex not in source_points for vertex, weight in terms):
            raise ValueError(
                "Exact metric source stencils must lie in their source cells."
            )
        exact_targets[identifier] = tuple(
            sum(
                (weight * source_points[vertex][axis] for vertex, weight in terms),
                Fraction(0),
            )
            for axis in range(target.ambient_dimension)
        )
    exact = tuple(exact_targets[int(identifier)] for identifier in target_ids)
    rounded = np.asarray([[float(value) for value in point] for point in exact])
    if not np.array_equal(rounded, np.asarray(target.coordinates)):
        raise ValueError(
            "Metric target coordinates are not canonical exact-stencil roundings."
        )
    if all(Fraction(float(value)) == value for point in exact for value in point):
        return CellGeometrySpec.affine(target)
    bank = ExactPlcCellGeometrySource(
        source.mesh.mesh_id,
        cell_geometry_id(source.geometry),
        target_ids,
        exact,
        vertex_source_entity_ids=(None,) * len(exact),
        vertex_occurrence_paths=((),) * len(exact),
    )
    return _vertex_source_target_geometry(target, bank)


def _retained_periodic_exact_rows(
    source: CellMeshingResult, target: CellMesh, /
) -> tuple[tuple[Any, ...], ...] | None:
    """Exact target rows of a periodic coarsening whose vertices are all retained."""
    from ...discretization._exact_algebraic_geometry import ExactPeriodicAlgebraicSource

    topology = source.mesh.periodic_topology
    witness = None if topology is None else topology.exact_coordinate_source
    # Power witnesses address exact rows by source sites, not retained vertex IDs.
    if not isinstance(
        witness, (ExactPlcCellGeometrySource, ExactPeriodicAlgebraicSource)
    ):
        return None
    exact_by_id = dict(
        zip(
            np.asarray(witness.vertex_global_ids, dtype=np.int64).tolist(),
            witness.source_coordinates(),
            strict=True,
        )
    )
    target_ids = np.asarray(target.vertex_global_ids, dtype=np.int64).tolist()
    if any(identifier not in exact_by_id for identifier in target_ids):
        raise ValueError("Periodic coarsening must retain exact source vertices only.")
    rows = tuple(tuple(exact_by_id[identifier]) for identifier in target_ids)
    if not np.array_equal(
        np.asarray([[float(value) for value in row] for row in rows], dtype=np.float64),
        np.asarray(target.coordinates, dtype=np.float64),
    ):
        raise ValueError("Periodic coarsening target differs from its exact source rows.")
    return rows


def _only_nonnested_replacements(
    source: CellMesh, target: CellMesh, edit: CellTopologyEdit, /
) -> bool:
    """Neither a recorded parent chart nor an implicit identity chart can exist."""
    if edit.refinement is not None or edit.coarsening is not None:
        return False
    cells = edit.relations[-1]
    if cells.dimension != source.topological_dimension or not cells.kinds.size:
        return False
    if not np.all(cells.kinds == int(EntityLineageKind.SWAPPED_FROM)):
        return False
    # Only use the cheap disjoint-range proof. Overlapping ID ranges keep
    # the normal exact identity-key check, not a guessed family association.
    last_source = max(
        np.max(np.asarray(block.global_ids), initial=-1) for block in source.blocks
    )
    return all(
        np.all(np.asarray(block.global_ids) > last_source) for block in target.blocks
    )


class _RestrictedBlockGeometry(NamedTuple):
    element: PerCellRestrictedCellGeometryElement
    route: np.ndarray
    parents: np.ndarray
    parent_vertices: np.ndarray
    parent_map: ReferenceCellMapWitnesses
    source_block: str | None


def _seal_exact_restricted_block(
    target_block: CellBlock | PolyhedralBlock,
    identifiers: np.ndarray,
    block_roots: list[ScalarCoordinateElement],
    charts: list[tuple[ExpressionInput, ...]],
    routes: list[np.ndarray],
    parent_ids: list[int],
    parent_vertices: list[np.ndarray],
    parent_blocks: list[str | None],
    parent_kinds: set[str],
    exact_cells: list[tuple[tuple[Fraction, ...], ...]],
    restricted_source: bool,
    /,
) -> _RestrictedBlockGeometry:
    """Bind one matching scalar root and the exact parent chart bank for its block."""
    if len({root.element_id for root in block_roots}) != 1:
        raise ValueError("One target block cannot mix unrelated source coordinate roots.")
    if len(parent_kinds) != 1:
        raise ValueError("One target block cannot mix source reference-cell kinds.")
    root = block_roots[0]
    route_array = np.asarray(routes, dtype=np.int32)
    if route_array.shape[1] != root.local_dof_count:
        raise ValueError("Exact source restriction changed the coordinate basis width.")
    element = PerCellRestrictedCellGeometryElement(
        root,
        target_block.cell_kind,
        identifiers,
        parent_ids,
        tuple(charts),
    )
    parents = np.asarray(parent_ids, dtype=np.int64)
    parent_width = max(len(value) for value in parent_vertices)
    padded = np.full((len(parent_vertices), parent_width), -1, dtype=np.int64)
    for row, values in enumerate(parent_vertices):
        padded[row, : len(values)] = values
    exact_values = tuple(exact_cells)
    parent_map = ReferenceCellMapWitnesses(
        np.arange(identifiers.size, dtype=np.int64),
        np.asarray(parent_ids, dtype=np.int64),
        target_block.cell_kind,
        next(iter(parent_kinds)),
        np.fromiter(
            (float(value) for cell in exact_values for point in cell for value in point),
            dtype=np.float64,
            count=len(exact_values) * len(exact_values[0]) * len(exact_values[0][0]),
        ).reshape(len(exact_values), len(exact_values[0]), len(exact_values[0][0])),
        exact_values,
        freeze_reference_chart_arguments(charts) if restricted_source else None,
    )
    return _RestrictedBlockGeometry(
        element, route_array, parents, padded, parent_map, parent_blocks[0]
    )


def _restrict_target_block_geometry(
    source: CellMeshingResult,
    target_block: CellBlock | PolyhedralBlock,
    target_vertex_ids: np.ndarray,
    roots: dict[int, _RootParent] | None,
    coarse: dict[int, _CoarsenedChart],
    coarse_corners: dict[int, tuple[tuple[Any, ...], ...]],
    records: dict[
        int, tuple[ReferenceCellMapWitnesses, int, tuple[tuple[Fraction, ...], ...]]
    ],
    source_cell_rows: dict[int, tuple[int, int]],
    source_elements: tuple[Any, ...],
    source_vertex_ids: np.ndarray,
    source_cells: tuple[np.ndarray, ...],
    source_route_tables: tuple[np.ndarray, ...],
    witness_source_ids: dict[int, list[int]],
    source_chains: dict[int, tuple[ScalarCoordinateElement, tuple[Any, ...], bool]],
    exact_vertex_coordinates: dict[int, tuple[Any, ...]],
    /,
) -> _RestrictedBlockGeometry:
    """Compose retained root charts and reconcile exact images at shared corners."""
    identifiers = np.asarray(target_block.global_ids, dtype=np.int64)
    target_cells = np.asarray(target_block.vertices, dtype=np.int64)
    target_cell_vertices = target_vertex_ids[target_cells].tolist()
    target_corners = _fraction_reference_corners(target_block.cell_kind)
    chart_basis = _reference_chart_basis(target_block.cell_kind)
    block_roots: list[ScalarCoordinateElement] = []
    charts: list[tuple[ExpressionInput, ...]] = []
    parent_ids: list[int] = []
    parent_vertices: list[np.ndarray] = []
    parent_blocks: list[str | None] = []
    routes = []
    exact_cells = []
    parent_kinds = set()
    reference_charts: dict[
        tuple[tuple[Fraction, ...], ...], tuple[ExpressionInput, ...]
    ] = {}
    # Exact source images of target corners, evaluated for the whole block
    # at once: each evaluation resolves the source map over every cell. A
    # corner shared by children of one parent at one exact point is
    # evaluated once.
    corner_images: dict[int, tuple[tuple[Any, ...], ...]] = {}
    pending_rows: list[tuple[int, list[int]]] = []
    pending_sources: list[int] = []
    pending_points: list[tuple[tuple[Fraction, ...], ...]] = []
    pending_keys: dict[tuple[int, int], tuple[int, tuple[Fraction, ...]]] = {}
    for row, target_id in enumerate(identifiers.tolist()):
        restored = coarse.get(int(target_id))
        if restored is not None:
            block_roots.append(restored.root)
            charts.append(restored.arguments)
            routes.append(restored.route)
            parent_ids.append(restored.parent.cell_id)
            parent_vertices.append(restored.parent.vertex_ids)
            parent_blocks.append(restored.parent.block_name)
            parent_kinds.add(restored.root_kind)
            exact_cells.append(restored.exact_points)
            corner_images[row] = coarse_corners[int(target_id)]
        else:
            witness, map_row, exact_points = records[int(target_id)]
            source_id = witness_source_ids[id(witness)][map_row]
            owner = source_cell_rows.get(source_id)
            if owner is None:
                raise ValueError("A reference map names an absent source cell.")
            source_block_index, source_row = owner
            source_block = source.mesh.blocks[source_block_index]
            chain = source_chains.get(source_id)
            if chain is None:
                source_element = source_elements[source_block_index]
                if not isinstance(source_element, ScalarCoordinateElement):
                    raise ValueError(
                        "Source coordinate map has no exact scalar ancestry."
                    )
                chain_root, chain_arguments = coordinate_reference_chain(
                    source_element, cell_row=source_row
                )
                chain = (
                    chain_root,
                    chain_arguments,
                    chain_arguments == axes(len(chain_arguments)),
                )
                source_chains[source_id] = chain
            root, source_chart, identity_chart = chain
            chart = reference_charts.get(exact_points)
            if chart is None:
                chart = _reference_chart_from_basis(chart_basis, exact_points)
                reference_charts[exact_points] = chart
            composed = (
                chart
                if identity_chart and all(type(value) is dict for value in chart)
                else tuple(compose_expression(value, chart) for value in source_chart)
            )
            block_roots.append(root)
            charts.append(composed)
            routes.append(source_route_tables[source_block_index][source_row])
            if roots is None:
                # The source is the root: ancestry is the target→source map itself.
                parent_ids.append(source_id)
                parent_vertices.append(
                    source_vertex_ids[source_cells[source_block_index][source_row]]
                )
                parent_blocks.append(source_block.name)
                parent_kinds.add(witness.source_cell_kind)
                exact_cells.append(exact_points)
            else:
                # A restricted source composes its root chart, so ancestry stays
                # bound to the retained root instead of the intermediate mesh.
                parent = roots[source_id]
                parent_ids.append(parent.cell_id)
                parent_vertices.append(parent.vertex_ids)
                parent_blocks.append(parent.block_name)
                parent_kinds.add(root.cell_kind)
                root_points = tuple(
                    evaluate_reference_chart_arguments(
                        target_block.cell_kind, composed, point
                    )
                    for point in target_corners
                )
                if any(
                    not isinstance(value, Fraction)
                    for point in root_points
                    for value in point
                ):
                    raise ValueError(
                        "Composed root-chart corners must be exact rationals."
                    )
                exact_cells.append(
                    tuple(
                        tuple(value for value in point if isinstance(value, Fraction))
                        for point in root_points
                    )
                )
            slots = []
            for vertex_id, point in zip(
                target_cell_vertices[row], exact_points, strict=True
            ):
                known = pending_keys.get((source_id, vertex_id))
                if known is not None and known[1] == point:
                    slots.append(known[0])
                    continue
                slots.append(len(pending_points))
                pending_keys[source_id, vertex_id] = (len(pending_points), point)
                pending_sources.append(source_id)
                pending_points.append((point,))
            pending_rows.append((row, slots))
    if pending_rows:
        images = source.geometry.evaluate_exact(
            source.mesh,
            np.asarray(pending_sources, dtype=np.int64),
            tuple(pending_points),
        )
        corner_images.update(
            (row, tuple(images[slot][0] for slot in slots)) for row, slots in pending_rows
        )
        del images
    del pending_rows, pending_sources, pending_points, pending_keys
    for row in range(identifiers.size):
        for vertex_id, coordinate in zip(
            target_cell_vertices[row],
            corner_images[row],
            strict=True,
        ):
            previous = exact_vertex_coordinates.get(int(vertex_id))
            if previous is not None and previous != tuple(coordinate):
                raise ValueError(
                    "Adjacent exact source restrictions disagree at a shared target vertex."
                )
            exact_vertex_coordinates[int(vertex_id)] = tuple(coordinate)
    del corner_images, target_cell_vertices
    return _seal_exact_restricted_block(
        target_block,
        identifiers,
        block_roots,
        charts,
        routes,
        parent_ids,
        parent_vertices,
        parent_blocks,
        parent_kinds,
        exact_cells,
        roots is not None,
    )


def _publish_exact_restricted_target_geometry(
    source: CellMeshingResult,
    target: CellMesh,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    target_vertex_ids: np.ndarray,
    exact_vertex_coordinates: dict[int, tuple[Any, ...]],
    target_elements: dict[str, Any],
    target_routes: dict[str, np.ndarray],
    target_parents: dict[str, np.ndarray],
    target_parent_vertices: dict[str, np.ndarray],
    target_parent_maps: dict[str, ReferenceCellMapWitnesses],
    target_source_blocks: dict[str, str | None],
    /,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[ReferenceCellMapWitnesses, ...],
    tuple[tuple[Any, ...], ...] | None,
]:
    """Publish exact target vertices and retain the original carrier or quotient chart."""
    if set(exact_vertex_coordinates) != set(int(value) for value in target_vertex_ids):
        raise ValueError("Exact target maps do not cover every target coordinate vertex.")
    target_coordinates = np.asarray(
        [
            [float(value) for value in exact_vertex_coordinates[int(identifier)]]
            for identifier in target_vertex_ids
        ],
        dtype=np.float64,
    )
    if not np.array_equal(target_coordinates, np.asarray(target.coordinates)):
        target = CellMesh(
            target_coordinates,
            target.blocks,
            vertex_global_ids=target.vertex_global_ids,
            entity_global_ids={
                dimension: np.asarray(
                    target.entity_set(dimension).entity_ids, dtype=np.int64
                )
                for dimension in range(target.topological_dimension + 1)
            },
            numeric_version=target.numeric_version,
            periodic_topology=target.periodic_topology,
        )
    if source.mesh.periodic_topology is not None and _piecewise_linear_geometry(
        source.mesh, source.geometry
    ):
        exact_rows = tuple(
            exact_vertex_coordinates[int(identifier)] for identifier in target_vertex_ids
        )
        return target, CellGeometrySpec.affine(target), reference_maps, exact_rows
    named_source_blocks = (
        None
        if any(name is None for name in target_source_blocks.values())
        else {name: str(value) for name, value in target_source_blocks.items()}
    )
    ancestry = source.geometry.restriction_source
    if ancestry is None:
        restriction = CellGeometryRestrictionSource(
            cell_geometry_id(source.geometry),
            source.mesh.topology_id,
            target_parents,
            target_parent_vertices,
            block_source_blocks=named_source_blocks,
            block_parent_reference_maps=target_parent_maps,
        )
    else:
        restriction = CellGeometryRestrictionSource(
            ancestry.source_geometry_id,
            ancestry.source_topology_id,
            target_parents,
            target_parent_vertices,
            block_source_blocks=named_source_blocks,
            carrier_publication=ancestry.carrier_publication,
            block_parent_reference_maps=target_parent_maps,
            carrier_geometry=ancestry.carrier_geometry,
        )
    # The target routes index the source coordinate rows, so an exact source bank
    # (e.g. a curved map's exact edge midpoints) restricts row for row.
    bank = source.geometry.exact_coordinate_bank
    source_map = None
    if bank is not None:
        from .._curving import _exact_coordinate_bank_source_map

        source_map = _exact_coordinate_bank_source_map(
            target,
            target.mesh_id,
            target.numeric_version,
            ("adaptation-restriction", str(source.geometry.source_map_id)),
            bank,
            np.asarray(source.geometry.coordinates, dtype=np.float64),
        )
    geometry = CellGeometrySpec(
        target_elements,
        target_routes,
        source.geometry.coordinates,
        source_map=source_map,
        source_mesh=None if source_map is None else target,
        restriction_source=restriction,
    )
    return target, geometry, reference_maps, None


def _restricted_target_geometry(
    source: CellMeshingResult,
    target: CellMesh,
    edit: CellTopologyEdit,
    /,
    *,
    coarsening: NestedReferenceWitnesses | None = None,
    exact_source_vertices: tuple[tuple[Fraction, ...], ...] | None = None,
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[ReferenceCellMapWitnesses, ...],
    tuple[tuple[Any, ...], ...] | None,
]:
    """Restrict an exact source coordinate map through target→source cell maps.

    The last item is the exact target vertex bank (target vertex order) of a
    periodic P1 source, whose target is published on its lifted vertex-indexed
    carrier once the caller binds the quotient; it is ``None`` otherwise.
    """
    if (
        coarsening is None
        and source.mesh.topology_id == target.topology_id
        and _piecewise_linear_geometry(source.mesh, source.geometry)
    ):
        target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
        edit_vertex_ids = np.asarray(edit.vertex_global_ids, dtype=np.int64)
        stencil_valid = np.asarray(edit.stencil_valid, dtype=np.bool_)
        if (
            edit_vertex_ids.shape != target_vertex_ids.shape
            or not np.array_equal(np.sort(edit_vertex_ids), np.sort(target_vertex_ids))
            or stencil_valid.ndim != 2
            or stencil_valid.shape[0] != edit_vertex_ids.size
        ):
            raise ValueError(
                "Fixed-topology vertex ancestry does not cover the target vertices."
            )
        stencil_rows = {
            int(identifier): row for row, identifier in enumerate(edit_vertex_ids)
        }
        if any(
            not np.any(stencil_valid[stencil_rows[int(identifier)]])
            for identifier in target_vertex_ids
        ):
            return (
                target,
                _affine_edit_geometry(source, target, edit, exact_source_vertices),
                (),
                None,
            )
        reference_maps = _identity_reference_maps_for_transition(source.mesh, target)
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            reference_maps,
            None,
        )
    if (
        coarsening is None
        and source.mesh.periodic_topology is None
        and _only_nonnested_replacements(source.mesh, target, edit)
        and _piecewise_linear_geometry(source.mesh, source.geometry)
    ):
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            (),
            None,
        )
    try:
        reference_maps = reference_cell_maps_from_edit(source.mesh, target, edit)
    except ValueError:
        try:
            reference_maps = _available_reference_maps(source.mesh, target, edit)
        except ValueError:
            if _piecewise_linear_geometry(source.mesh, source.geometry):
                return (
                    target,
                    _affine_edit_geometry(source, target, edit, exact_source_vertices),
                    (),
                    None,
                )
            raise ValueError(
                "A non-P1 source map needs exact reference ancestry for every target cell."
            ) from None
        if (
            not _piecewise_linear_geometry(source.mesh, source.geometry)
            and coarsening is None
        ):
            raise ValueError(
                "A non-P1 source map needs exact reference ancestry for every target cell."
            ) from None
    if coarsening is not None and _piecewise_linear_geometry(
        source.mesh, source.geometry
    ):
        # A restored P1 parent is affine on its own exact corners; its children are
        # distinct roots, so no single root chart exists or is needed. A periodic
        # target retains source vertices only, so its exact rows are the source
        # witness rows that the periodic quotient bank must carry forward.
        return (
            target,
            _affine_edit_geometry(source, target, edit, exact_source_vertices),
            reference_maps,
            _retained_periodic_exact_rows(source, target),
        )
    roots = _source_root_parents(source)
    coarse = (
        {}
        if coarsening is None
        else _coarsened_root_charts(source, target, coarsening, roots)
    )
    coarse_corners = (
        {}
        if coarsening is None or not coarse
        else _coarsened_corner_coordinates(source, target, coarse, coarsening)
    )
    # Both map producers above validate every witness against its exact bank.
    records = _reference_map_rows(reference_maps, validated=True)
    if set(records) & set(coarse):
        raise ValueError("Reference maps assign one target cell more than once.")
    target_ids = {
        int(identifier)
        for block in target.blocks
        for identifier in np.asarray(block.global_ids, dtype=np.int64)
    }
    if set(records) | set(coarse) != target_ids:
        if _piecewise_linear_geometry(source.mesh, source.geometry):
            return (
                target,
                _affine_edit_geometry(source, target, edit, exact_source_vertices),
                reference_maps,
                None,
            )
        raise ValueError("A non-P1 source map needs an exact map for every target cell.")
    source_cell_rows = {
        int(identifier): (block_index, row)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    source_elements, source_routes, _ = source.geometry.resolve(source.mesh)
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    # Host vertex and route tables per source block, read per target row below.
    source_cells = tuple(
        np.asarray(block.vertices, dtype=np.int64) for block in source.mesh.blocks
    )
    source_route_tables = tuple(np.asarray(route) for route in source_routes)
    witness_source_ids = {
        id(witness): np.asarray(witness.source_cell_ids, dtype=np.int64).tolist()
        for witness in reference_maps
    }
    # Root element and local-to-root chart of each source cell, formed once per
    # source cell; ``True`` marks an identity chart, whose composition with a
    # polynomial target chart is that chart itself.
    source_chains: dict[int, tuple[ScalarCoordinateElement, tuple[Any, ...], bool]] = {}
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    target_elements: dict[str, Any] = {}
    target_routes: dict[str, np.ndarray] = {}
    target_parents: dict[str, np.ndarray] = {}
    target_parent_vertices: dict[str, np.ndarray] = {}
    target_parent_maps: dict[str, ReferenceCellMapWitnesses] = {}
    target_source_blocks: dict[str, str | None] = {}
    exact_vertex_coordinates: dict[int, tuple[Any, ...]] = {}
    for target_block in target.blocks:
        block_geometry = _restrict_target_block_geometry(
            source,
            target_block,
            target_vertex_ids,
            roots,
            coarse,
            coarse_corners,
            records,
            source_cell_rows,
            source_elements,
            source_vertex_ids,
            source_cells,
            source_route_tables,
            witness_source_ids,
            source_chains,
            exact_vertex_coordinates,
        )
        target_elements[target_block.name] = block_geometry.element
        target_routes[target_block.name] = block_geometry.route
        target_parents[target_block.name] = block_geometry.parents
        target_parent_vertices[target_block.name] = block_geometry.parent_vertices
        target_parent_maps[target_block.name] = block_geometry.parent_map
        target_source_blocks[target_block.name] = block_geometry.source_block
    return _publish_exact_restricted_target_geometry(
        source,
        target,
        reference_maps,
        target_vertex_ids,
        exact_vertex_coordinates,
        target_elements,
        target_routes,
        target_parents,
        target_parent_vertices,
        target_parent_maps,
        target_source_blocks,
    )


def _transition_geometry_record(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    refinement: Any = None,
    coarsening: Any = None,
    coarsening_partition: ReferenceCellPartition | None = None,
) -> CellGeometryTransition:
    """Bind only coordinate-map equality witnesses, not relocation charts."""
    retained_maps = reference_maps
    if (
        retained_maps
        and refinement is None
        and coarsening is None
        and coarsening_partition is None
        and source.mesh.topology_id == target.topology_id
        and _piecewise_linear_geometry(source.mesh, source.geometry)
        and _piecewise_linear_geometry(target, geometry)
        and not np.array_equal(
            np.asarray(source.mesh.coordinates, dtype=np.float64),
            np.asarray(target.coordinates, dtype=np.float64),
        )
    ):
        retained_maps = ()
    return CellGeometryTransition(
        source.mesh,
        source.geometry,
        target,
        geometry,
        evidence=CellGeometryTransitionEvidence(
            "nested_restriction"
            if retained_maps or refinement or coarsening or coarsening_partition
            else "vertex_displacement",
            reference_map_count=sum(
                np.asarray(value.target_cell_ids).size for value in retained_maps
            ),
            refinement_map_count=0
            if refinement is None
            else len(refinement.fine_cell_ids),
            coarsening_map_count=(
                (0 if coarsening is None else len(coarsening.fine_cell_ids))
                + (
                    0
                    if coarsening_partition is None
                    else sum(
                        len(group.target_cell_ids) for group in coarsening_partition.maps
                    )
                )
            ),
        ),
        reference_map=retained_maps or None,
        refinement=refinement,
        coarsening=coarsening,
        coarsening_partition=coarsening_partition,
    )


def _refined_surface_chart_corners(
    source_kind: str,
    witness: SurfaceChartWitness,
    parent: int,
    exact_points: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[tuple[Fraction, ...], ...]:
    """Compose one rational source chart through the admitted child reference map."""
    basis = coordinate_source_basis(lagrange_element(source_kind, 1))
    source_chart = _exact_chart_from_tokens(witness.chart_rational_tokens, parent)
    chart_expressions = linear_combinations(
        basis,
        tuple(tuple(point[axis] for point in source_chart) for axis in range(2)),
    )
    corner_values = tuple(
        tuple(evaluate_expression(value, point) for value in chart_expressions)
        for point in exact_points
    )
    chart = tuple(
        tuple(value for value in point if isinstance(value, Fraction))
        for point in corner_values
    )
    if chart != corner_values:
        raise ValueError("A refined surface chart left the rational source chart.")
    return chart


def _coarsened_surface_chart_row(
    source: CellMeshingResult,
    witness: SurfaceChartWitness,
    cell_id: int,
    cell_kind: str,
    target_vertex_ids: np.ndarray,
    target_cell_vertices: np.ndarray,
    parents: list[int] | tuple[()],
    exact_coarsening: dict[int, tuple[int, tuple[tuple[Fraction, ...], ...]]],
    source_rows: dict[int, tuple[int, int]],
    witness_rows: dict[int, int],
    source_patches: np.ndarray,
    source_roots: np.ndarray,
    source_vertex_ids: np.ndarray,
    /,
) -> tuple[
    tuple[tuple[Fraction, ...], ...],
    int,
    int,
    SurfaceRootMeshCellBinding | None,
    tuple[int, ...],
    str,
    tuple[str, ...],
]:
    """Require one source chart occurrence and exact child restrictions of its parent."""
    if not parents:
        raise ValueError(f"Target surface cell {cell_id} has unknown chart lineage.")
    nested_parents = {
        fine for fine, (coarse, _) in exact_coarsening.items() if coarse == cell_id
    }
    if len(set(parents)) != len(parents) or set(parents) != nested_parents:
        raise ValueError(
            "Coarsened surface chart lacks complete exact reference ancestry."
        )
    rows = [witness_rows.get(parent) for parent in parents]
    if any(value is None for value in rows):
        raise ValueError("A coarsened surface cell lost source chart ancestry.")
    parent_rows = [value for value in rows if value is not None]
    # Root-mesh bindings name each child cell itself; only their
    # presence is family identity, and the parent rebinds below.
    identities = {
        (
            int(source_patches[parent]),
            int(source_roots[parent]),
            witness.source_piece_ids[parent],
            witness.geometry_entity_ids[parent],
            witness.occurrence_paths[parent],
            witness.root_mesh_cell_bindings[parent] is None,
        )
        for parent in parent_rows
    }
    if len(identities) != 1:
        raise ValueError(
            "Coarsening crosses distinct source chart pieces or occurrences."
        )
    patch, root, piece, entity, occurrence, unbound = next(iter(identities))
    root_mesh_binding = (
        None if unbound else witness.root_mesh_cell_bindings[parent_rows[0]]
    )
    vertex_chart: dict[int, tuple[Fraction, ...]] = {}
    for parent, parent_row in zip(parents, parent_rows, strict=True):
        source_block_index, source_row = source_rows[parent]
        source_block = source.mesh.blocks[source_block_index]
        source_vertices = source_vertex_ids[
            np.asarray(source_block.vertices[source_row], dtype=np.int64)
        ]
        for vertex_id, value in zip(
            source_vertices.tolist(),
            _exact_chart_from_tokens(witness.chart_rational_tokens, parent_row),
            strict=True,
        ):
            previous = vertex_chart.get(int(vertex_id))
            if previous is not None and previous != value:
                raise ValueError(
                    "Neighboring source chart cells disagree at a shared vertex."
                )
            vertex_chart[int(vertex_id)] = value
    target_vertices = target_vertex_ids[target_cell_vertices]
    try:
        chart = tuple(vertex_chart[int(value)] for value in target_vertices)
    except KeyError as error:
        raise ValueError(
            "A coarsened chart corner has no exact source vertex ancestry."
        ) from error
    parent_chart = _reference_chart_expressions(cell_kind, chart)
    for parent in parents:
        _, child_to_parent = exact_coarsening[parent]
        child_map = _reference_chart_expressions(cell_kind, child_to_parent)
        child_chart = tuple(
            compose_expression(value, child_map) for value in parent_chart
        )
        parent_row = witness_rows[parent]
        for local_point, observed in zip(
            reference_cell_topology(cell_kind).vertices,
            _exact_chart_from_tokens(witness.chart_rational_tokens, parent_row),
            strict=True,
        ):
            exact_local_point = tuple(Fraction(float(value)) for value in local_point)
            predicted = tuple(
                evaluate_expression(value, exact_local_point) for value in child_chart
            )
            if predicted != observed:
                raise ValueError(
                    "Coarsened surface chart is not an exact restriction "
                    "of its source children."
                )
    return chart, patch, root, root_mesh_binding, piece, entity, occurrence


def _retarget_surface_chart_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SurfaceChartWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None = None,
) -> SurfaceChartWitness:
    """Compose exact source material charts through cell lineage/reference maps."""
    if any(
        block.cell_kind != "triangle" for block in (*source.mesh.blocks, *target.blocks)
    ):
        raise ValueError(
            "Surface chart transitions require triangular source and target cells."
        )
    source_rows = {
        int(identifier): (block_index, row)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    witness_rows = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(witness.cell_global_ids, dtype=np.int64)
        )
    }
    maps = _reference_map_rows(reference_maps)
    source_patches = np.asarray(witness.patches, dtype=np.int64)
    source_roots = np.asarray(witness.source_root_cell_ids, dtype=np.int64)
    relation = lineage.entity_lineage(target.topological_dimension)
    coarsened: dict[int, list[int]] = {}
    for source_id, target_id, kind in zip(
        np.asarray(relation.source_global_ids, dtype=np.int64),
        np.asarray(relation.target_global_ids, dtype=np.int64),
        np.asarray(relation.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        if int(kind) == int(EntityLineageKind.COARSENED_INTO):
            coarsened.setdefault(int(target_id), []).append(int(source_id))
    exact_coarsening: dict[int, tuple[int, tuple[tuple[Fraction, ...], ...]]] = {}
    if coarsening is not None:
        validate_nested_reference_witnesses(
            coarsening, dimension=target.topological_dimension
        )
        for fine_id, coarse_id, exact_points in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64),
            exact_reference_vertices(coarsening),
            strict=True,
        ):
            fine, coarse = int(fine_id), int(coarse_id)
            if fine in exact_coarsening:
                raise ValueError("Exact chart coarsening repeats a source cell.")
            exact_coarsening[fine] = (coarse, exact_points)
    preserved_cells = {
        int(target_id)
        for source_id, target_id, kind in zip(
            np.asarray(relation.source_global_ids, dtype=np.int64),
            np.asarray(relation.target_global_ids, dtype=np.int64),
            np.asarray(relation.relation_kinds, dtype=np.int32),
            strict=True,
        )
        if int(kind)
        in (int(EntityLineageKind.PRESERVED), int(EntityLineageKind.RELOCATED))
    }

    target_ids: list[int] = []
    patches: list[int] = []
    charts: list[tuple[tuple[Fraction, ...], ...]] = []
    roots: list[int] = []
    root_mesh_bindings: list[SurfaceRootMeshCellBinding | None] = []
    pieces: list[tuple[int, ...]] = []
    entities: list[str] = []
    occurrences: list[tuple[str, ...]] = []
    source_vertex_ids = np.asarray(source.mesh.vertex_global_ids, dtype=np.int64)
    target_vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)
    # One fingerprint of the whole target geometry binds every cell.
    geometry_id = cell_geometry_id(geometry)
    for block in target.blocks:
        cell_vertices = np.asarray(block.vertices, dtype=np.int64)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64)):
            cell_id = int(identifier)
            map_record = maps.get(cell_id)
            if map_record is not None:
                map_witness, map_row, exact_points = map_record
                source_id = int(
                    np.asarray(map_witness.source_cell_ids, dtype=np.int64)[map_row]
                )
                parent = witness_rows.get(source_id)
                if parent is None or source_id not in source_rows:
                    raise ValueError(
                        "A target surface cell lacks witnessed source chart ancestry."
                    )
                source_block_index, _ = source_rows[source_id]
                source_kind = source.mesh.blocks[source_block_index].cell_kind
                chart = _refined_surface_chart_corners(
                    source_kind, witness, parent, exact_points
                )
                patch = int(source_patches[parent])
                root = int(source_roots[parent])
                root_mesh_binding = witness.root_mesh_cell_bindings[parent]
                piece = witness.source_piece_ids[parent]
                entity = witness.geometry_entity_ids[parent]
                occurrence = witness.occurrence_paths[parent]
            elif cell_id in witness_rows and cell_id in preserved_cells:
                parent = witness_rows[cell_id]
                if cell_id not in source_rows:
                    raise ValueError(
                        "Preserved chart cell ID is absent from its source mesh."
                    )
                chart = _exact_chart_from_tokens(witness.chart_rational_tokens, parent)
                patch = int(source_patches[parent])
                root = int(source_roots[parent])
                root_mesh_binding = witness.root_mesh_cell_bindings[parent]
                piece = witness.source_piece_ids[parent]
                entity = witness.geometry_entity_ids[parent]
                occurrence = witness.occurrence_paths[parent]
            else:
                chart, patch, root, root_mesh_binding, piece, entity, occurrence = (
                    _coarsened_surface_chart_row(
                        source,
                        witness,
                        cell_id,
                        block.cell_kind,
                        target_vertex_ids,
                        cell_vertices[row],
                        coarsened.get(cell_id, ()),
                        exact_coarsening,
                        source_rows,
                        witness_rows,
                        source_patches,
                        source_roots,
                        source_vertex_ids,
                    )
                )
            target_ids.append(cell_id)
            patches.append(patch)
            charts.append(chart)
            roots.append(root)
            # Root-mesh ancestry rebinds to the actual target cell, as for the root.
            root_mesh_bindings.append(
                None
                if root_mesh_binding is None
                else SurfaceRootMeshCellBinding(geometry_id, target.topology_id, cell_id)
            )
            pieces.append(tuple(piece))
            entities.append(entity)
            occurrences.append(tuple(occurrence))
    return SurfaceChartWitness(
        geometry_id=geometry_id,
        topology_id=target.topology_id,
        domain_id=witness.domain_id,
        cell_global_ids=np.asarray(target_ids, dtype=np.int64),
        patches=np.asarray(patches, dtype=np.int32),
        charts=np.asarray(
            [[[float(value) for value in point] for point in chart] for chart in charts],
            dtype=np.float64,
        ),
        chart_rational_tokens=surface_chart_tokens(tuple(charts)),
        source_root_cell_ids=np.asarray(roots, dtype=np.int64),
        source_piece_ids=tuple(pieces),
        geometry_entity_ids=tuple(entities),
        occurrence_paths=tuple(occurrences),
        root_mesh_cell_bindings=tuple(root_mesh_bindings),
    )


def _simplex_chart_weights(
    point: tuple[Fraction, ...],
    vertices: tuple[tuple[Fraction, ...], ...],
    dimension: int,
    /,
) -> tuple[Fraction, ...] | None:
    if len(vertices) != dimension + 1 or any(
        len(value) != len(point) for value in vertices
    ):
        return None
    if dimension not in (1, 2, 3) or (dimension == 3 and len(point) != 3):
        return None
    scale = lcm(*(value.denominator for vertex in (point, *vertices) for value in vertex))
    integer_points = tuple(
        tuple(value.numerator * (scale // value.denominator) for value in vertex)
        for vertex in (point, *vertices)
    )
    target, origin, *rest = integer_points
    directions = tuple(
        tuple(vertex[axis] - origin[axis] for axis in range(len(point)))
        for vertex in rest
    )
    delta = tuple(target[axis] - origin[axis] for axis in range(len(point)))
    if dimension == 1:
        first = directions[0]
        axis = next((index for index, value in enumerate(first) if value), None)
        if axis is None:
            return None
        denominator = first[axis]
        numerators = (delta[axis],)
    elif dimension == 2:
        first, second = directions
        pair = next(
            (
                (left, right)
                for left in range(len(point))
                for right in range(left + 1, len(point))
                if first[left] * second[right] != first[right] * second[left]
            ),
            None,
        )
        if pair is None:
            return None
        left, right = pair
        denominator = first[left] * second[right] - first[right] * second[left]
        numerators = (
            delta[left] * second[right] - delta[right] * second[left],
            first[left] * delta[right] - first[right] * delta[left],
        )
    else:
        first, second, third = directions

        def determinant(
            a: tuple[int, ...], b: tuple[int, ...], c: tuple[int, ...]
        ) -> int:
            return (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                - b[0] * (a[1] * c[2] - a[2] * c[1])
                + c[0] * (a[1] * b[2] - a[2] * b[1])
            )

        denominator = determinant(first, second, third)
        if not denominator:
            return None
        numerators = (
            determinant(delta, second, third),
            determinant(first, delta, third),
            determinant(first, second, delta),
        )
    if any(
        sum(
            numerator * direction[axis]
            for numerator, direction in zip(numerators, directions, strict=True)
        )
        != delta[axis] * denominator
        for axis in range(len(point))
    ):
        return None
    all_numerators = (denominator - sum(numerators), *numerators)
    if any(numerator * denominator < 0 for numerator in all_numerators):
        return None
    return tuple(Fraction(numerator, denominator) for numerator in all_numerators)


def _chart_orientation(parameters: Any, dimension: int, /) -> int:
    values = tuple(
        tuple(
            value if isinstance(value, Fraction) else Fraction(float(value))
            for value in row
        )
        for row in parameters
    )
    scale = lcm(*(value.denominator for row in values for value in row))
    integer_values = tuple(
        tuple(value.numerator * (scale // value.denominator) for value in row)
        for row in values
    )
    if dimension == 1:
        delta = integer_values[1][0] - integer_values[0][0]
    else:
        delta = (integer_values[1][0] - integer_values[0][0]) * (
            integer_values[2][1] - integer_values[0][1]
        ) - (integer_values[1][1] - integer_values[0][1]) * (
            integer_values[2][0] - integer_values[0][0]
        )
    return 1 if delta > 0 else -1 if delta < 0 else 0


def _retarget_polyhedral_chart_by_identity(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    /,
) -> SourceBoundaryChartWitness:
    if (
        source.mesh.topology_id != lineage.source_topology_id
        or target.topology_id != lineage.target_topology_id
    ):
        raise ValueError("Boundary chart transition lineage endpoints are stale.")
    if (
        source.mesh.topological_dimension != 3
        or target.topological_dimension != 3
        or any(block.cell_kind != "polyhedron" for block in source.mesh.blocks)
        or any(block.cell_kind != "polyhedron" for block in target.blocks)
        or witness.chart_dimension != 2
        or witness.reference_dimension != 2
    ):
        raise ValueError(
            "Polyhedral chart identity transfer requires 3D polyhedral endpoints."
        )
    face_vertices = np.asarray(witness.target_face_vertex_global_ids, dtype=np.int64)
    if face_vertices.shape != (len(witness.source_chart_ids), 3):
        raise ValueError(
            "Polyhedral chart transfer requires actual source face-triangle IDs."
        )
    if source.mesh.topology_id != target.topology_id or not np.array_equal(
        np.asarray(source.mesh.vertex_global_ids, dtype=np.int64),
        np.asarray(target.vertex_global_ids, dtype=np.int64),
    ):
        raise ValueError(
            "Polyhedral chart transition lacks exact changed-vertex ancestry."
        )

    def retained_ids(dimension: int) -> set[int]:
        relation = lineage.entity_lineage(dimension)
        return {
            int(target_id)
            for source_id, target_id, kind in zip(
                np.asarray(relation.source_global_ids, dtype=np.int64),
                np.asarray(relation.target_global_ids, dtype=np.int64),
                np.asarray(relation.relation_kinds, dtype=np.int32),
                strict=True,
            )
            if int(source_id) == int(target_id)
            and int(kind)
            in (int(EntityLineageKind.PRESERVED), int(EntityLineageKind.RELOCATED))
        }

    witnessed_cells = set(np.asarray(witness.cell_global_ids, dtype=np.int64).tolist())
    witnessed_faces = set(np.asarray(witness.entity_global_ids, dtype=np.int64).tolist())
    witnessed_vertices = set(face_vertices.reshape((-1,)).tolist())
    if not witnessed_cells <= retained_ids(3):
        raise ValueError("Polyhedral chart owner cells lack exact identity lineage.")
    if not witnessed_faces <= retained_ids(2):
        raise ValueError("Polyhedral chart faces lack exact identity lineage.")
    if not witnessed_vertices <= retained_ids(0):
        raise ValueError("Polyhedral chart vertices lack exact identity lineage.")
    if witness.cad_curve_association is not None:
        witness.cad_curve_association.validate_target(target.entity_set(1))
    return SourceBoundaryChartWitness(
        mesh_id=target.mesh_id,
        geometry_id=cell_geometry_id(geometry),
        topology_id=target.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        chart_dimension=witness.chart_dimension,
        reference_dimension=witness.reference_dimension,
        cell_global_ids=np.asarray(witness.cell_global_ids),
        entity_global_ids=np.asarray(witness.entity_global_ids),
        local_entity_indices=np.asarray(witness.local_entity_indices),
        target_reference_vertices=np.asarray(witness.target_reference_vertices),
        target_reference_rational_tokens=witness.target_reference_rational_tokens,
        target_face_vertex_global_ids=face_vertices,
        source_chart_ids=witness.source_chart_ids,
        source_entity_ids=witness.source_entity_ids,
        occurrence_paths=witness.occurrence_paths,
        source_parameters=np.asarray(witness.source_parameters),
        source_parameter_rational_tokens=witness.source_parameter_rational_tokens,
        orientations=np.asarray(witness.orientations),
        implicit_cell_keys=np.asarray(witness.implicit_cell_keys),
        implicit_root_edge_keys=np.asarray(witness.implicit_root_edge_keys),
        cad_plc=witness.cad_plc,
        cad_curve_association=witness.cad_curve_association,
        cad_root_cell_ids=witness.cad_root_cell_ids,
    )


def _split_refined_chart_triangle(
    source_triangle: tuple[tuple[Fraction, ...], ...],
    target_triangle: tuple[tuple[Fraction, ...], ...],
    old_rows: tuple[int, ...],
    old_reference: tuple[tuple[tuple[Fraction, ...], ...], ...],
    old_parameters: tuple[tuple[tuple[Fraction, ...], ...], ...],
    /,
) -> tuple[
    tuple[int, tuple[tuple[Fraction, ...], ...], tuple[tuple[Fraction, ...], ...]], ...
]:
    """Partition a refined face against its actual exact source-chart pieces."""
    from ...geometry._source_fidelity import _area2, _screened_intersection_areas
    from ..providers._native_layer import _clip_exact_triangle, _triangle_chart_map

    dimension = len(source_triangle[0])
    axes = next(
        (
            (first, second)
            for first in range(dimension)
            for second in range(first + 1, dimension)
            if (
                (source_triangle[1][first] - source_triangle[0][first])
                * (source_triangle[2][second] - source_triangle[0][second])
                - (source_triangle[1][second] - source_triangle[0][second])
                * (source_triangle[2][first] - source_triangle[0][first])
            )
        ),
        None,
    )
    if axes is None:
        raise ValueError("A target chart subface has a degenerate exact reference map.")
    first_axis, second_axis = axes

    def project(
        points: tuple[tuple[Fraction, ...], ...], /
    ) -> tuple[tuple[Fraction, Fraction], ...]:
        return tuple((point[first_axis], point[second_axis]) for point in points)

    source_uv = project(source_triangle)
    pieces = []
    triangles = []
    for old_row in old_rows:
        old_points = old_reference[old_row]
        old_uv = project(old_points)
        if not _area2(old_uv):
            continue
        # Projection alone is not a coplanarity proof in a volume cell.
        if _triangle_chart_map(old_uv, source_uv, source_triangle) != old_points:
            continue
        polygon = _clip_exact_triangle(source_uv, old_uv)
        for index in range(1, len(polygon) - 1):
            triangle = (polygon[0], polygon[index], polygon[index + 1])
            if not _area2(triangle):
                continue
            triangles.append(triangle)
            pieces.append(
                (
                    old_row,
                    _triangle_chart_map(triangle, source_uv, target_triangle),
                    _triangle_chart_map(triangle, old_uv, old_parameters[old_row]),
                )
            )
    triangle_bank = tuple(triangles)
    if sum((abs(_area2(triangle)) for triangle in triangle_bank), Fraction(0)) != abs(
        _area2(source_uv)
    ) or any(
        area
        for _, _, area in _screened_intersection_areas(
            triangle_bank, triangle_bank, self_pairs=True
        )
    ):
        raise ValueError(
            "A target chart subface lacks a disjoint exact source-piece cover."
        )
    return tuple(pieces)


def _require_disjoint_chart_occurrences(
    rows: list[tuple[tuple[str, str, tuple[str, ...]], dict[str, Any]]], /
) -> None:
    """Admit distinct source occurrences only on disjoint exact target pieces."""
    from ...geometry._source_fidelity import _area2, _screened_intersection_areas
    from ..providers._native_layer import _triangle_chart_map

    first = rows[0][1]
    if any(
        (value["cell_id"], value["local_entity"])
        != (first["cell_id"], first["local_entity"])
        for _, value in rows
    ):
        raise ValueError("Distinct chart occurrences do not share one target cell chart.")
    reference = first["reference"]
    if any(len(value["reference"]) != 3 for _, value in rows):
        raise ValueError("Target source chart pieces must be exact triangles.")
    dimension = len(reference[0])
    axes = next(
        (
            (a, b)
            for a in range(dimension)
            for b in range(a + 1, dimension)
            if (
                (reference[1][a] - reference[0][a]) * (reference[2][b] - reference[0][b])
                - (reference[1][b] - reference[0][b])
                * (reference[2][a] - reference[0][a])
            )
        ),
        None,
    )
    if axes is None:
        raise ValueError("A target source chart piece is exactly degenerate.")
    first_axis, second_axis = axes
    triangles = tuple(
        (
            (value["reference"][0][first_axis], value["reference"][0][second_axis]),
            (value["reference"][1][first_axis], value["reference"][1][second_axis]),
            (value["reference"][2][first_axis], value["reference"][2][second_axis]),
        )
        for _, value in rows
    )
    domain = triangles[0]
    for triangle, (_, value) in zip(triangles, rows, strict=True):
        if (
            not _area2(triangle)
            or _triangle_chart_map(triangle, domain, reference) != value["reference"]
        ):
            raise ValueError("Target source chart pieces do not share one exact plane.")
    if any(
        area and rows[left][0] != rows[right][0]
        for left, right, area in _screened_intersection_areas(
            triangles, triangles, self_pairs=True
        )
    ):
        raise ValueError(
            "Distinct source chart occurrences overlap on the target entity."
        )


type _ExactPoint = tuple[Fraction, ...]
type _ExactSimplex = tuple[_ExactPoint, ...]
type _RationalTokens = tuple[tuple[tuple[int, int], ...], ...]
type _MixedAffineTransform = tuple[tuple[_ExactPoint, ...], _ExactPoint]
type _ChartCandidateKey = tuple[int, str, str, tuple[str, ...]]
type _ChartSideKey = tuple[int, int]


def _intern_reference_tokens(
    points: _ExactSimplex,
    templates: dict[_RationalTokens, _RationalTokens],
    /,
) -> _RationalTokens:
    tokens = tuple(
        tuple((value.numerator, value.denominator) for value in point) for point in points
    )
    return templates.setdefault(tokens, tokens)


def _boundary_chart_target_orientation(
    chart_dimension: int,
    top_dimension: int,
    cell_kind: str,
    local_entity: int,
    reference: _ExactSimplex,
    /,
) -> int:
    if chart_dimension == 1:
        return 1
    if top_dimension == 2:
        return _chart_orientation(reference, 2)
    from ...geometry._source_fidelity import _face_reference_chart

    target_chart, _ = _face_reference_chart(cell_kind, local_entity, reference)
    return _chart_orientation(np.asarray(target_chart[0], dtype=np.float64), 2)


def _retarget_cad_curve_association(
    source: CellMeshingResult,
    target: CellMesh,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    vertex_stencil: VertexInterpolationStencil | None,
    /,
) -> GeometryAssociation | None:
    """Validate and transfer CAD curve-edge ancestry for CAD PLC chart carriers."""
    cad_curve_association = witness.cad_curve_association
    if cad_curve_association is not None and not isinstance(
        cad_curve_association, GeometryAssociation
    ):
        raise TypeError("CAD curve association must be GeometryAssociation.")
    if witness.cad_plc is None or cad_curve_association is None:
        return cad_curve_association
    cad_curve_association.validate_target(source.mesh.entity_set(1))
    if target.topology_id != witness.topology_id:
        if vertex_stencil is None:
            raise ValueError(
                "CAD chart transfer requires exact target edge ancestry replay."
            )
        cad_curve_association = _curve_edges_with_root_ancestry(
            source, lineage, target, vertex_stencil, cad_curve_association
        )
    cad_curve_association.validate_target(target.entity_set(1))
    return cad_curve_association


class _BoundaryChartCoarseningIndex(NamedTuple):
    coarsened_by_target: dict[int, list[int]]
    coarsening_reference: dict[int, tuple[int, _ExactSimplex]]
    coarsening_tokens: dict[int, _RationalTokens]
    mixed_reference_transforms: dict[int, _MixedAffineTransform]
    mixed_transform_tokens: dict[int, _RationalTokens]
    token_templates: dict[_RationalTokens, _RationalTokens]


def _index_boundary_chart_coarsening(
    top_dimension: int,
    coarsening: NestedReferenceWitnesses | None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...],
    /,
) -> _BoundaryChartCoarseningIndex:
    """Index nested simplex and mixed-family coarsening ancestry for chart retargeting."""
    coarsened_by_target: dict[int, list[int]] = {}
    coarsening_reference: dict[int, tuple[int, _ExactSimplex]] = {}
    coarsening_tokens: dict[int, _RationalTokens] = {}
    token_templates: dict[_RationalTokens, _RationalTokens] = {}
    mixed_reference_transforms: dict[int, _MixedAffineTransform] = {}
    mixed_affine_maps = _mixed_coarsening_reference_transforms(mixed_coarsening_maps)

    if coarsening is not None:
        validate_nested_reference_witnesses(coarsening, dimension=top_dimension)
        for fine_id, coarse_id, exact_vertices in zip(
            np.asarray(coarsening.fine_cell_ids, dtype=np.int64),
            np.asarray(coarsening.coarse_cell_ids, dtype=np.int64),
            exact_reference_vertices(coarsening),
            strict=True,
        ):
            fine, coarse = int(fine_id), int(coarse_id)
            if fine in coarsening_reference:
                raise ValueError("Coarsening ancestry repeats a fine source cell.")
            coarsening_reference[fine] = (coarse, exact_vertices)
            coarsening_tokens[fine] = _intern_reference_tokens(
                exact_vertices, token_templates
            )
            coarsened_by_target.setdefault(coarse, []).append(fine)

    for mixed_map in mixed_coarsening_maps:
        child_ids = np.asarray(mixed_map.child_cell_ids, dtype=np.int64)
        if child_ids.size != len(mixed_map.child_reference_vertices):
            raise ValueError("Mixed coarsening charts do not align with child IDs.")
        for child_id_raw, exact_vertices in zip(
            child_ids, mixed_map.child_reference_vertices, strict=True
        ):
            child_id = int(child_id_raw)
            if child_id in coarsening_reference:
                raise ValueError("Coarsening ancestry repeats a fine source cell.")
            coarsening_reference[child_id] = (mixed_map.parent_cell_id, exact_vertices)
            coarsening_tokens[child_id] = _intern_reference_tokens(
                exact_vertices, token_templates
            )
            coarsened_by_target.setdefault(mixed_map.parent_cell_id, []).append(child_id)
            mixed_reference_transforms[child_id] = mixed_affine_maps[
                (mixed_map.parent_cell_id, child_id)
            ]

    mixed_transform_tokens = {
        child: _intern_reference_tokens((*matrix, offset), token_templates)
        for child, (matrix, offset) in mixed_reference_transforms.items()
    }
    return _BoundaryChartCoarseningIndex(
        coarsened_by_target=coarsened_by_target,
        coarsening_reference=coarsening_reference,
        coarsening_tokens=coarsening_tokens,
        mixed_reference_transforms=mixed_reference_transforms,
        mixed_transform_tokens=mixed_transform_tokens,
        token_templates=token_templates,
    )


class _BoundaryChartLineageIndex(NamedTuple):
    source_cells: dict[int, tuple[int, int, Any]]
    parent_by_target: dict[int, int]
    source_entity_ids: np.ndarray
    witnessed_source_entities: set[int]
    witnessed_source_cells: set[int]
    source_cells_by_entity: dict[tuple[int, int], list[int]]
    source_rows_by_cell: dict[int, list[int]]
    target_to_source_entity: dict[int, int]
    coarsened_source_to_target_entity: dict[int, int]
    target_vertex_ids: np.ndarray
    entity_lookup: dict[tuple[int, ...], int]
    entity_key_width: int


def _index_boundary_chart_facet_lineage(
    target: CellMesh,
    lineage: MeshLineage,
    chart_dimension: int,
    witnessed_source_entities: set[int],
    inheriting_parent_kinds: tuple[int, ...],
    /,
) -> tuple[dict[int, int], dict[int, int], dict[tuple[int, ...], int], int]:
    """Index boundary-facet lineage and target entity lookup for sub-top-dim charts."""
    target_to_source_entity: dict[int, int] = {}
    coarsened_source_to_target_entity: dict[int, int] = {}
    facet_lineage = lineage.entity_lineage(chart_dimension)
    for source_id, target_id, kind in zip(
        np.asarray(facet_lineage.source_global_ids, dtype=np.int64),
        np.asarray(facet_lineage.target_global_ids, dtype=np.int64),
        np.asarray(facet_lineage.relation_kinds, dtype=np.int32),
        strict=True,
    ):
        source_entity, target_entity, relation_kind = (
            int(source_id),
            int(target_id),
            int(kind),
        )
        if relation_kind in inheriting_parent_kinds:
            target_to_source_entity[target_entity] = source_entity
        if relation_kind in (
            int(EntityLineageKind.PRESERVED),
            int(EntityLineageKind.COARSENED_INTO),
            int(EntityLineageKind.RELOCATED),
        ):
            previous = coarsened_source_to_target_entity.get(source_entity)
            if previous is not None and previous != target_entity:
                raise ValueError(
                    "One coarsened chart entity has multiple target ancestors."
                )
            coarsened_source_to_target_entity[source_entity] = target_entity
    missing = witnessed_source_entities - (
        set(target_to_source_entity.values()) | set(coarsened_source_to_target_entity)
    )
    if missing:
        raise ValueError("A source chart entity has no exact target lineage.")
    keys = entity_keys(target, chart_dimension)
    identifiers = np.asarray(
        target.entity_set(chart_dimension).entity_ids, dtype=np.int64
    )
    entity_lookup = {
        tuple(int(value) for value in key): int(identifier)
        for key, identifier in zip(keys, identifiers, strict=True)
    }
    return (
        target_to_source_entity,
        coarsened_source_to_target_entity,
        entity_lookup,
        keys.shape[1],
    )


def _index_boundary_chart_lineage(
    source: CellMeshingResult,
    target: CellMesh,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    coarsening_reference: dict[int, tuple[int, _ExactSimplex]],
    /,
) -> _BoundaryChartLineageIndex:
    """Validate lineage endpoints and index witnessed cell and entity ancestry."""
    chart_dimension = witness.chart_dimension
    top_dimension = target.topological_dimension
    if (
        source.mesh.topology_id != lineage.source_topology_id
        or target.topology_id != lineage.target_topology_id
    ):
        raise ValueError("Boundary chart transition lineage endpoints are stale.")

    source_cells = {
        int(identifier): (block_index, row, block)
        for block_index, block in enumerate(source.mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }
    parent_by_target: dict[int, int] = {}
    relation = lineage.entity_lineage(top_dimension)
    relation_sources = np.asarray(relation.source_global_ids, dtype=np.int64)
    relation_targets = np.asarray(relation.target_global_ids, dtype=np.int64)
    relation_kinds = np.asarray(relation.relation_kinds, dtype=np.int32)
    inheriting_parent_kinds = (
        int(EntityLineageKind.PRESERVED),
        int(EntityLineageKind.REFINED_FROM),
        int(EntityLineageKind.RELOCATED),
    )
    for source_id, target_id, kind in zip(
        relation_sources, relation_targets, relation_kinds, strict=True
    ):
        if int(kind) in inheriting_parent_kinds:
            parent_by_target[int(target_id)] = int(source_id)

    if coarsening_reference:
        lineage_coarsening_pairs = {
            (int(source_id), int(target_id))
            for source_id, target_id, kind in zip(
                relation_sources, relation_targets, relation_kinds, strict=True
            )
            if int(kind) == int(EntityLineageKind.COARSENED_INTO)
        }
        nested_coarsening_pairs = {
            (fine_id, coarse_id)
            for fine_id, (coarse_id, _) in coarsening_reference.items()
        }
        if not nested_coarsening_pairs <= lineage_coarsening_pairs:
            raise ValueError("Nested chart coarsening maps disagree with cell lineage.")

    source_cell_ids = np.asarray(witness.cell_global_ids, dtype=np.int64)
    source_entity_ids = np.asarray(witness.entity_global_ids, dtype=np.int64)
    witnessed_source_entities = {int(value) for value in source_entity_ids}
    witnessed_source_cells = {int(value) for value in source_cell_ids}

    source_cells_by_entity: dict[tuple[int, int], list[int]] = {}
    source_rows_by_cell: dict[int, list[int]] = {}
    for row, (cell_id, entity_id) in enumerate(
        zip(source_cell_ids, source_entity_ids, strict=True)
    ):
        source_cells_by_entity.setdefault((int(cell_id), int(entity_id)), []).append(row)
        source_rows_by_cell.setdefault(int(cell_id), []).append(row)

    nested_coarsened_cells = {
        int(value)
        for value in relation_sources[
            relation_kinds == int(EntityLineageKind.COARSENED_INTO)
        ]
    }
    missing_nested_cells = (witnessed_source_cells & nested_coarsened_cells) - set(
        coarsening_reference
    )
    if missing_nested_cells:
        raise ValueError(
            "Source-boundary chart coarsening lacks an exact nested child-to-parent map."
        )

    target_to_source_entity: dict[int, int] = {}
    coarsened_source_to_target_entity: dict[int, int] = {}
    entity_lookup: dict[tuple[int, ...], int] = {}
    entity_key_width = 0
    if chart_dimension < top_dimension:
        (
            target_to_source_entity,
            coarsened_source_to_target_entity,
            entity_lookup,
            entity_key_width,
        ) = _index_boundary_chart_facet_lineage(
            target,
            lineage,
            chart_dimension,
            witnessed_source_entities,
            inheriting_parent_kinds,
        )
    elif not witnessed_source_cells <= (
        set(parent_by_target.values()) | set(coarsening_reference)
    ):
        raise ValueError("A source chart cell has no exact target lineage.")

    return _BoundaryChartLineageIndex(
        source_cells=source_cells,
        parent_by_target=parent_by_target,
        source_entity_ids=source_entity_ids,
        witnessed_source_entities=witnessed_source_entities,
        witnessed_source_cells=witnessed_source_cells,
        source_cells_by_entity=source_cells_by_entity,
        source_rows_by_cell=source_rows_by_cell,
        target_to_source_entity=target_to_source_entity,
        coarsened_source_to_target_entity=coarsened_source_to_target_entity,
        target_vertex_ids=np.asarray(target.vertex_global_ids, dtype=np.int64),
        entity_lookup=entity_lookup,
        entity_key_width=entity_key_width,
    )


@final
@dataclasses.dataclass
class _BoundaryChartRetargetState:
    witness: SourceBoundaryChartWitness
    chart_dimension: int
    top_dimension: int
    old_reference_exact: tuple[_ExactSimplex, ...]
    old_parameters_exact: tuple[_ExactSimplex, ...]
    parameter_vertex_ids: dict[_ExactPoint, int]
    token_templates: dict[_RationalTokens, _RationalTokens]
    candidates: dict[_ChartCandidateKey, dict[_ChartSideKey, list[dict[str, Any]]]] = (
        dataclasses.field(default_factory=dict)
    )
    parameter_charts: dict[tuple[object, ...], _ExactSimplex | None] = dataclasses.field(
        default_factory=dict
    )
    source_reference_by_kind: dict[str, _ExactSimplex] = dataclasses.field(
        default_factory=dict
    )
    source_orientations: dict[tuple[object, ...], int] = dataclasses.field(
        default_factory=dict
    )
    target_orientations: dict[tuple[object, ...], int] = dataclasses.field(
        default_factory=dict
    )
    refined_target_orientations: dict[tuple[object, ...], int] = dataclasses.field(
        default_factory=dict
    )
    chart_weight_cache: dict[tuple[object, ...], tuple[Fraction, ...] | None] = (
        dataclasses.field(default_factory=dict)
    )
    mapped_charts: dict[tuple[object, ...], _ExactSimplex] = dataclasses.field(
        default_factory=dict
    )
    merged_weight_cache: dict[tuple[object, ...], tuple[Fraction, ...] | None] = (
        dataclasses.field(default_factory=dict)
    )

    def parameter_vertices(self, parameters: _ExactSimplex, /) -> tuple[int, ...]:
        result = []
        for exact_parameter in parameters:
            identifier = self.parameter_vertex_ids.get(exact_parameter)
            if identifier is None:
                identifier = len(self.parameter_vertex_ids)
                self.parameter_vertex_ids[exact_parameter] = identifier
            result.append(identifier)
        return tuple(result)

    def source_reference_vertices(self, cell_kind: str, /) -> _ExactSimplex:
        vertices = self.source_reference_by_kind.get(cell_kind)
        if vertices is None:
            source_topology = reference_cell_topology(cell_kind)
            vertices = tuple(
                tuple(Fraction(float(value)) for value in point)
                for point in np.asarray(source_topology.vertices, dtype=np.float64)
            )
            self.source_reference_by_kind[cell_kind] = vertices
        return vertices

    def source_orientation(self, old_row: int, parameters: _ExactSimplex, /) -> int:
        parameter_key = self.witness.source_parameter_rational_tokens[old_row]
        orientation = self.source_orientations.get(parameter_key)
        if orientation is None:
            orientation = _chart_orientation(parameters, self.chart_dimension)
            self.source_orientations[parameter_key] = orientation
        return orientation

    def cached_target_orientation(
        self,
        cache: dict[tuple[object, ...], int],
        cache_key: tuple[object, ...],
        cell_kind: str,
        local_entity: int,
        reference: _ExactSimplex,
        /,
    ) -> int:
        orientation = cache.get(cache_key)
        if orientation is None:
            orientation = _boundary_chart_target_orientation(
                self.chart_dimension,
                self.top_dimension,
                cell_kind,
                local_entity,
                reference,
            )
            cache[cache_key] = orientation
        return orientation

    def record_candidate(
        self,
        target_entity_id: int,
        old_row: int,
        side: _ChartSideKey,
        entry: dict[str, Any],
        /,
    ) -> None:
        candidate_key = (
            target_entity_id,
            self.witness.source_chart_ids[old_row],
            self.witness.source_entity_ids[old_row],
            self.witness.occurrence_paths[old_row],
        )
        self.candidates.setdefault(candidate_key, {}).setdefault(side, []).append(entry)


def _map_coarsened_chart_reference(
    state: _BoundaryChartRetargetState,
    coarsening_index: _BoundaryChartCoarseningIndex,
    source_cell_id: int,
    source_cell_kind: str,
    exact_cell: _ExactSimplex,
    old_row: int,
    /,
) -> tuple[tuple[object, ...], _ExactSimplex]:
    """Map one coarsened source chart piece into its parent cell reference frame."""
    mixed_transform = coarsening_index.mixed_reference_transforms.get(source_cell_id)
    mapped_chart_key: tuple[object, ...] = (
        state.witness.target_reference_rational_tokens[old_row],
        source_cell_kind,
        coarsening_index.coarsening_tokens[source_cell_id],
        coarsening_index.mixed_transform_tokens.get(source_cell_id),
        state.top_dimension,
    )
    target_reference = state.mapped_charts.get(mapped_chart_key)
    if target_reference is not None:
        return mapped_chart_key, target_reference

    source_reference_vertices = state.source_reference_vertices(source_cell_kind)
    reference_points = []
    for exact_point, exact_tokens in zip(
        state.old_reference_exact[old_row],
        state.witness.target_reference_rational_tokens[old_row],
        strict=True,
    ):
        if mixed_transform is not None:
            matrix, offset = mixed_transform
            reference_points.append(
                tuple(
                    offset[axis]
                    + sum(
                        (
                            matrix[axis][dimension] * exact_point[dimension]
                            for dimension in range(state.top_dimension)
                        ),
                        Fraction(0),
                    )
                    for axis in range(state.top_dimension)
                )
            )
            continue
        weight_key = (exact_tokens, source_cell_kind, state.top_dimension)
        if weight_key not in state.chart_weight_cache:
            state.chart_weight_cache[weight_key] = _simplex_chart_weights(
                exact_point, source_reference_vertices, state.top_dimension
            )
        weights = state.chart_weight_cache[weight_key]
        if weights is None:
            raise ValueError(
                "A source chart piece lies outside its exact coarsening cell map."
            )
        reference_points.append(
            tuple(
                sum(
                    (
                        weights[corner] * exact_cell[corner][axis]
                        for corner in range(len(weights))
                    ),
                    Fraction(0),
                )
                for axis in range(state.top_dimension)
            )
        )
    target_reference = tuple(reference_points)
    state.mapped_charts[mapped_chart_key] = target_reference
    return mapped_chart_key, target_reference


def _resolve_coarsened_local_entity(
    lineage_index: _BoundaryChartLineageIndex,
    topology: Any,
    cell_vertices: np.ndarray,
    cell_row: int,
    target_cell_id: int,
    source_entity_id: int,
    chart_dimension: int,
    top_dimension: int,
    /,
) -> tuple[int, int]:
    """Resolve the target entity ID and local facet index for a coarsened chart row."""
    if chart_dimension == top_dimension:
        return target_cell_id, -1
    target_entity_id = lineage_index.coarsened_source_to_target_entity.get(
        source_entity_id, -1
    )
    if target_entity_id < 0:
        raise ValueError("A coarsened source chart facet has no exact target entity.")
    matching_local_entities = []
    for local, local_vertices in enumerate(topology.entities[chart_dimension]):
        global_vertices = sorted(
            int(lineage_index.target_vertex_ids[int(cell_vertices[cell_row, index])])
            for index in local_vertices
        )
        key = tuple(
            (
                *global_vertices,
                *([-1] * (lineage_index.entity_key_width - len(global_vertices))),
            )
        )
        if lineage_index.entity_lookup.get(key) == target_entity_id:
            matching_local_entities.append(local)
    if len(matching_local_entities) != 1:
        raise ValueError(
            "A coarsened source chart facet has no unique parent local entity."
        )
    return target_entity_id, matching_local_entities[0]


def _collect_coarsened_cell_chart_candidates(
    state: _BoundaryChartRetargetState,
    coarsening_index: _BoundaryChartCoarseningIndex,
    lineage_index: _BoundaryChartLineageIndex,
    block_cell_kind: str,
    topology: Any,
    exact_topology_vertices: _ExactSimplex,
    parent_corners_by_local: dict[int, _ExactSimplex],
    cell_vertices: np.ndarray,
    cell_row: int,
    target_cell_id: int,
    coarsened_sources: list[int],
    /,
) -> None:
    """Retarget chart pieces carried by one coarsened (simplex or mixed) target cell."""
    for source_cell_id in coarsened_sources:
        coarse_id, exact_cell = coarsening_index.coarsening_reference[source_cell_id]
        if coarse_id != target_cell_id:
            raise ValueError("Coarsening chart map targets a different parent cell.")
        source_owner = lineage_index.source_cells.get(source_cell_id)
        if source_owner is None:
            raise ValueError("Coarsening chart map names an absent source cell.")
        source_block = source_owner[2]
        if source_block.cell_kind != block_cell_kind:
            raise ValueError("Coarsening chart ancestry changes its simplex family.")
        for old_row in lineage_index.source_rows_by_cell.get(source_cell_id, ()):
            source_entity_id = int(lineage_index.source_entity_ids[old_row])
            target_entity_id, local_entity = _resolve_coarsened_local_entity(
                lineage_index,
                topology,
                cell_vertices,
                cell_row,
                target_cell_id,
                source_entity_id,
                state.chart_dimension,
                state.top_dimension,
            )
            mapped_chart_key, target_reference = _map_coarsened_chart_reference(
                state,
                coarsening_index,
                source_cell_id,
                source_block.cell_kind,
                exact_cell,
                old_row,
            )
            parameters_exact = state.old_parameters_exact[old_row]
            source_orientation = state.source_orientation(old_row, parameters_exact)
            if source_orientation == 0:
                raise ValueError("A coarsened source chart piece is degenerate.")
            target_orientation = state.cached_target_orientation(
                state.target_orientations,
                (mapped_chart_key, local_entity, block_cell_kind),
                block_cell_kind,
                local_entity,
                target_reference,
            )
            if target_orientation == 0:
                raise ValueError(
                    "A coarsened source chart piece has degenerate target orientation."
                )
            parent_corners = parent_corners_by_local.get(local_entity)
            if parent_corners is None:
                parent_corners = tuple(
                    exact_topology_vertices[int(local)]
                    for local in topology.entities[state.chart_dimension][local_entity]
                )
                parent_corners_by_local[local_entity] = parent_corners
            state.record_candidate(
                target_entity_id,
                old_row,
                (target_cell_id, local_entity),
                {
                    "cell_id": target_cell_id,
                    "entity_id": target_entity_id,
                    "local_entity": local_entity,
                    "reference": target_reference,
                    "parameters_exact": parameters_exact,
                    "orientation": source_orientation * target_orientation,
                    "vertices": state.parameter_vertices(parameters_exact),
                    "source_row": old_row,
                    "parent_corners": parent_corners,
                    "cell_kind": block_cell_kind,
                },
            )


def _resolve_refined_cell_ancestry(
    maps: dict[int, tuple[ReferenceCellMapWitnesses, int, _ExactSimplex]],
    lineage_index: _BoundaryChartLineageIndex,
    topology: Any,
    target_cell_id: int,
    /,
) -> tuple[int, _ExactSimplex] | None:
    """Resolve the source cell ID and exact reference map for one non-coarsened cell."""
    map_record = maps.get(target_cell_id)
    if map_record is not None:
        map_witness, map_row, exact_cell = map_record
        source_cell_id = int(
            np.asarray(map_witness.source_cell_ids, dtype=np.int64)[map_row]
        )
    else:
        parent_id = lineage_index.parent_by_target.get(target_cell_id)
        if parent_id is None:
            if target_cell_id in lineage_index.source_cells:
                raise ValueError(
                    "A changed source chart cell lacks exact reference ancestry."
                )
            return None
        if parent_id != target_cell_id:
            raise ValueError("A boundary chart child has no exact cell reference map.")
        source_cell_id = parent_id
        exact_cell = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in np.asarray(topology.vertices, dtype=np.float64)
        )
    if source_cell_id not in lineage_index.source_cells:
        raise ValueError("A boundary chart map names an absent source cell.")
    return source_cell_id, exact_cell


def _chart_subfaces(
    chart_dimension: int, local_vertices: tuple[int, ...], /
) -> tuple[tuple[int, ...], ...]:
    """Decompose one local entity into 1D edge or 2D triangular chart subfaces."""
    if chart_dimension == 1:
        return (local_vertices,)
    if chart_dimension == 2:
        if len(local_vertices) == 3:
            return (local_vertices,)
        if len(local_vertices) == 4:
            return (
                (local_vertices[0], local_vertices[1], local_vertices[2]),
                (local_vertices[0], local_vertices[2], local_vertices[3]),
            )
        raise ValueError("Source chart faces require triangular or quadrilateral cells.")
    raise ValueError("Only curve and surface source charts are supported.")


def _collect_split_triangle_chart_candidates(
    state: _BoundaryChartRetargetState,
    block_cell_kind: str,
    target_cell_id: int,
    target_entity_id: int,
    local_entity: int,
    source_reference: _ExactSimplex,
    target_reference: _ExactSimplex,
    old_rows: tuple[int, ...],
    /,
) -> None:
    """Clip a 2D target subface across multiple source chart pieces."""
    pieces = _split_refined_chart_triangle(
        source_reference,
        target_reference,
        old_rows,
        state.old_reference_exact,
        state.old_parameters_exact,
    )
    for old_row, piece_reference, parameters_exact in pieces:
        piece_orientation = _boundary_chart_target_orientation(
            2, state.top_dimension, block_cell_kind, local_entity, piece_reference
        )
        parameter_orientation = _chart_orientation(parameters_exact, 2)
        if piece_orientation == 0 or parameter_orientation == 0:
            raise ValueError("A clipped source chart piece is degenerate.")
        state.record_candidate(
            target_entity_id,
            old_row,
            (target_cell_id, local_entity),
            {
                "cell_id": target_cell_id,
                "entity_id": target_entity_id,
                "local_entity": local_entity,
                "reference": piece_reference,
                "parameters_exact": parameters_exact,
                "orientation": parameter_orientation * piece_orientation,
                "vertices": state.parameter_vertices(parameters_exact),
                "source_row": old_row,
            },
        )


def _subface_parameter_chart(
    state: _BoundaryChartRetargetState,
    source_reference: _ExactSimplex,
    old_row: int,
    /,
) -> _ExactSimplex | None:
    """Interpolate exact source-chart parameters for one subface from one source row."""
    chart_dimension = state.chart_dimension
    old_points = state.old_reference_exact[old_row]
    old_parameters = state.old_parameters_exact[old_row]
    parameter_key = (source_reference, old_points, old_parameters)
    if parameter_key in state.parameter_charts:
        return state.parameter_charts[parameter_key]
    weights = tuple(
        _simplex_chart_weights(point, old_points, chart_dimension)
        for point in source_reference
    )
    valid_weights = tuple(value for value in weights if value is not None)
    if len(valid_weights) != len(weights):
        state.parameter_charts[parameter_key] = None
        return None
    parameters_exact = tuple(
        tuple(
            sum(
                (
                    valid_weights[vertex][corner] * old_parameters[corner][axis]
                    for corner in range(chart_dimension + 1)
                ),
                Fraction(0),
            )
            for axis in range(chart_dimension)
        )
        for vertex in range(chart_dimension + 1)
    )
    state.parameter_charts[parameter_key] = parameters_exact
    return parameters_exact


def _collect_subface_chart_candidates(
    state: _BoundaryChartRetargetState,
    block_cell_kind: str,
    target_cell_id: int,
    target_entity_id: int,
    local_entity: int,
    source_reference: _ExactSimplex,
    target_reference: _ExactSimplex,
    old_rows: list[int],
    /,
) -> None:
    """Retarget one curve or triangle subface from its covering source chart piece(s)."""
    chart_dimension = state.chart_dimension
    witness = state.witness
    found_rows: list[tuple[int, _ExactSimplex, int]] = []
    for old_row in old_rows:
        parameters_exact = _subface_parameter_chart(state, source_reference, old_row)
        if (
            parameters_exact is None
            or _chart_orientation(parameters_exact, chart_dimension) == 0
        ):
            continue
        target_orientation = state.cached_target_orientation(
            state.refined_target_orientations,
            (block_cell_kind, local_entity, target_reference),
            block_cell_kind,
            local_entity,
            target_reference,
        )
        if target_orientation == 0:
            continue
        found_rows.append((old_row, parameters_exact, target_orientation))

    if not found_rows:
        if chart_dimension == 2:
            _collect_split_triangle_chart_candidates(
                state,
                block_cell_kind,
                target_cell_id,
                target_entity_id,
                local_entity,
                source_reference,
                target_reference,
                tuple(old_rows),
            )
            return
        raise ValueError("A target chart subface has no exact source-piece ancestor.")

    if len(found_rows) > 1:
        first = found_rows[0]
        if any(
            witness.source_chart_ids[value[0]] != witness.source_chart_ids[first[0]]
            or witness.source_entity_ids[value[0]] != witness.source_entity_ids[first[0]]
            or witness.occurrence_paths[value[0]] != witness.occurrence_paths[first[0]]
            or (
                witness.cad_plc is not None
                and witness.cad_root_cell_ids[value[0]]
                != witness.cad_root_cell_ids[first[0]]
            )
            or value[1] != first[1]
            for value in found_rows[1:]
        ):
            raise ValueError("A target chart subface crosses source chart ancestry.")
        found_rows = [first]

    old_row, parameters_exact, target_orientation = found_rows[0]
    state.record_candidate(
        target_entity_id,
        old_row,
        (target_cell_id, local_entity),
        {
            "cell_id": target_cell_id,
            "entity_id": target_entity_id,
            "local_entity": local_entity,
            "reference": target_reference,
            "parameters_exact": parameters_exact,
            "orientation": _chart_orientation(parameters_exact, chart_dimension)
            * target_orientation,
            "vertices": state.parameter_vertices(parameters_exact),
            "source_row": old_row,
        },
    )


def _collect_refined_cell_chart_candidates(
    state: _BoundaryChartRetargetState,
    maps: dict[int, tuple[ReferenceCellMapWitnesses, int, _ExactSimplex]],
    lineage_index: _BoundaryChartLineageIndex,
    block_cell_kind: str,
    topology: Any,
    exact_topology_vertices: _ExactSimplex,
    cell_vertices: np.ndarray,
    cell_row: int,
    target_cell_id: int,
    /,
) -> None:
    """Retarget chart pieces carried by one preserved, refined, or relocated cell."""
    ancestry = _resolve_refined_cell_ancestry(
        maps, lineage_index, topology, target_cell_id
    )
    if ancestry is None:
        return
    source_cell_id, exact_cell = ancestry
    chart_dimension = state.chart_dimension
    top_dimension = state.top_dimension
    if (
        chart_dimension == top_dimension
        and source_cell_id not in lineage_index.witnessed_source_cells
    ):
        return
    if chart_dimension == top_dimension:
        local_entities: tuple[tuple[int, tuple[int, ...]], ...] = (
            (-1, tuple(range(len(topology.vertices)))),
        )
    else:
        local_entities = tuple(
            (local, tuple(int(value) for value in vertices))
            for local, vertices in enumerate(topology.entities[chart_dimension])
        )
    for local_entity, local_vertices in local_entities:
        target_entity_id = target_cell_id
        source_entity_id = source_cell_id
        if chart_dimension < top_dimension:
            global_vertices = sorted(
                int(lineage_index.target_vertex_ids[int(cell_vertices[cell_row, local])])
                for local in local_vertices
            )
            key = tuple(
                (
                    *global_vertices,
                    *([-1] * (lineage_index.entity_key_width - len(global_vertices))),
                )
            )
            target_entity_id = lineage_index.entity_lookup.get(key, -1)
            source_entity_id = lineage_index.target_to_source_entity.get(
                target_entity_id, -1
            )
        if (
            target_entity_id < 0
            or source_entity_id < 0
            or source_entity_id not in lineage_index.witnessed_source_entities
        ):
            continue
        old_rows = lineage_index.source_cells_by_entity.get(
            (source_cell_id, source_entity_id)
        )
        if not old_rows:
            continue
        for subface in _chart_subfaces(chart_dimension, local_vertices):
            target_reference = tuple(exact_topology_vertices[local] for local in subface)
            source_reference = tuple(exact_cell[local] for local in subface)
            _collect_subface_chart_candidates(
                state,
                block_cell_kind,
                target_cell_id,
                target_entity_id,
                local_entity,
                source_reference,
                target_reference,
                old_rows,
            )


def _merge_coarsened_chart_pieces(
    state: _BoundaryChartRetargetState,
    rows: list[dict[str, Any]],
    /,
) -> list[dict[str, Any]]:
    """Merge the child pieces of one restored parent entity into its chart."""
    if len(rows) < 2 or any("parent_corners" not in value for value in rows):
        return rows
    chart_dimension = state.chart_dimension
    corners = rows[0]["parent_corners"]
    target_orientation = _boundary_chart_target_orientation(
        chart_dimension,
        state.top_dimension,
        rows[0]["cell_kind"],
        rows[0]["local_entity"],
        corners,
    )
    point_parameters: dict[_ExactPoint, _ExactPoint] = {}
    for value in rows:
        for point, parameter in zip(
            value["reference"], value["parameters_exact"], strict=True
        ):
            previous = point_parameters.setdefault(tuple(point), tuple(parameter))
            if previous != tuple(parameter):
                raise ValueError(
                    "Coarsened source chart pieces disagree at a shared point."
                )
    if any(corner not in point_parameters for corner in corners):
        raise ValueError("A restored chart entity corner has no source chart piece.")
    corner_parameters = tuple(point_parameters[corner] for corner in corners)
    corner_tokens = _intern_reference_tokens(corners, state.token_templates)
    for point, parameter in point_parameters.items():
        point_tokens = tuple((value.numerator, value.denominator) for value in point)
        weight_key = (point_tokens, corner_tokens, chart_dimension)
        if weight_key not in state.merged_weight_cache:
            state.merged_weight_cache[weight_key] = _simplex_chart_weights(
                point, corners, chart_dimension
            )
        weights = state.merged_weight_cache[weight_key]
        if weights is None or parameter != tuple(
            sum(
                (
                    weights[corner] * corner_parameters[corner][axis]
                    for corner in range(chart_dimension + 1)
                ),
                Fraction(0),
            )
            for axis in range(chart_dimension)
        ):
            raise ValueError(
                "Coarsened source chart pieces are not one exact affine parent chart."
            )
    orientation = (
        _chart_orientation(corner_parameters, chart_dimension) * target_orientation
    )
    if orientation == 0 or any(value["orientation"] != orientation for value in rows):
        raise ValueError("Coarsened source chart pieces disagree on orientation.")
    merged = dict(rows[0])
    merged.update(
        reference=corners,
        parameters_exact=corner_parameters,
        orientation=orientation,
        vertices=state.parameter_vertices(corner_parameters),
    )
    return [merged]


def _reconcile_chart_candidates(
    state: _BoundaryChartRetargetState, /
) -> list[dict[str, Any]]:
    """Merge coarsened sides, verify cross-side agreement, and check disjointness."""
    chart_dimension = state.chart_dimension
    rows_to_publish: list[dict[str, Any]] = []
    occurrence_rows: dict[
        int, list[tuple[tuple[str, str, tuple[str, ...]], dict[str, Any]]]
    ] = {}
    occurrences_per_entity = Counter(key[0] for key in state.candidates)
    for chart_key, sides in state.candidates.items():
        side_values = []
        for side, side_rows in sides.items():
            # A parent entity may cross distinct source charts. Their exact
            # child pieces cannot each be merged into the whole parent chart;
            # retain them for the disjoint-occurrence and fidelity proofs below.
            rows = (
                side_rows
                if chart_dimension == 2 and occurrences_per_entity[chart_key[0]] > 1
                else _merge_coarsened_chart_pieces(state, side_rows)
            )
            vertex_parameters: dict[int, _ExactPoint] = {}
            for value in rows:
                for vertex_id, parameter in zip(
                    value["vertices"], value["parameters_exact"], strict=True
                ):
                    previous = vertex_parameters.get(int(vertex_id))
                    if previous is not None and previous != parameter:
                        raise ValueError(
                            "One target source edge has inconsistent chart values at a shared vertex."
                        )
                    vertex_parameters[int(vertex_id)] = parameter
            side_values.append((side, rows, vertex_parameters))
        if len(side_values) > 1:
            reference_values = side_values[0][2]
            if any(
                set(values) != set(reference_values)
                or any(values[key] != reference_values[key] for key in values)
                for _, _, values in side_values[1:]
            ):
                raise ValueError(
                    "Incident target cells disagree on source chart ancestry."
                )
        selected = min(side_values, key=lambda value: value[0])
        rows_to_publish.extend(selected[1])
        occurrence = (chart_key[1], chart_key[2], chart_key[3])
        occurrence_rows.setdefault(chart_key[0], []).extend(
            (occurrence, value) for value in selected[1]
        )
    for values in occurrence_rows.values():
        if len({key for key, _ in values}) > 1:
            if chart_dimension != 2:
                raise ValueError(
                    "One target chart entity has ambiguous source-chart occurrence ancestry."
                )
            _require_disjoint_chart_occurrences(values)
    state.candidates.clear()
    return rows_to_publish


def _build_retargeted_boundary_chart_witness(
    target: CellMesh,
    geometry: CellGeometrySpec,
    witness: SourceBoundaryChartWitness,
    cad_curve_association: GeometryAssociation | None,
    rows_to_publish: list[dict[str, Any]],
    /,
) -> SourceBoundaryChartWitness:
    """Sort published chart rows deterministically and assemble the target witness."""
    if not rows_to_publish:
        raise ValueError("Transition removed every witnessed source chart stratum.")
    chart_dimension = witness.chart_dimension
    top_dimension = target.topological_dimension
    rows_to_publish.sort(
        key=lambda value: (
            value["entity_id"],
            value["cell_id"],
            value["local_entity"],
            value["vertices"],
        )
    )
    source_rows = [int(value["source_row"]) for value in rows_to_publish]
    implicit_cells = np.asarray(witness.implicit_cell_keys, dtype=np.int64)
    implicit_edges = np.asarray(witness.implicit_root_edge_keys, dtype=np.int64)
    implicit_cells_out = None if implicit_cells.size == 0 else implicit_cells[source_rows]
    implicit_edges_out = None if implicit_edges.size == 0 else implicit_edges[source_rows]
    return SourceBoundaryChartWitness(
        mesh_id=target.mesh_id,
        geometry_id=cell_geometry_id(geometry),
        topology_id=target.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        chart_dimension=chart_dimension,
        reference_dimension=top_dimension,
        cell_global_ids=np.asarray(
            [value["cell_id"] for value in rows_to_publish], dtype=np.int64
        ),
        entity_global_ids=np.asarray(
            [value["entity_id"] for value in rows_to_publish], dtype=np.int64
        ),
        local_entity_indices=np.asarray(
            [value["local_entity"] for value in rows_to_publish], dtype=np.int32
        ),
        target_reference_vertices=np.fromiter(
            (
                float(value)
                for row in rows_to_publish
                for point in row["reference"]
                for value in point
            ),
            dtype=np.float64,
            count=len(rows_to_publish) * (chart_dimension + 1) * top_dimension,
        ).reshape(len(rows_to_publish), chart_dimension + 1, top_dimension),
        target_reference_rational_tokens=rational_chart_tokens(
            value["reference"] for value in rows_to_publish
        ),
        source_chart_ids=tuple(witness.source_chart_ids[row] for row in source_rows),
        source_entity_ids=tuple(witness.source_entity_ids[row] for row in source_rows),
        occurrence_paths=tuple(witness.occurrence_paths[row] for row in source_rows),
        source_parameters=np.fromiter(
            (
                float(value)
                for row in rows_to_publish
                for point in row["parameters_exact"]
                for value in point
            ),
            dtype=np.float64,
            count=len(rows_to_publish) * (chart_dimension + 1) * chart_dimension,
        ).reshape(len(rows_to_publish), chart_dimension + 1, chart_dimension),
        source_parameter_rational_tokens=rational_chart_tokens(
            value["parameters_exact"] for value in rows_to_publish
        ),
        orientations=np.asarray(
            [value["orientation"] for value in rows_to_publish], dtype=np.int8
        ),
        implicit_cell_keys=implicit_cells_out,
        implicit_root_edge_keys=implicit_edges_out,
        cad_plc=witness.cad_plc,
        cad_curve_association=cad_curve_association,
        cad_root_cell_ids=(
            witness.cad_root_cell_ids[source_rows]
            if witness.cad_plc is not None
            else None
        ),
    )


def _retarget_source_boundary_chart_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    vertex_stencil: VertexInterpolationStencil | None = None,
) -> SourceBoundaryChartWitness:
    if any(
        block.cell_kind == "polyhedron" for block in (*source.mesh.blocks, *target.blocks)
    ):
        return _retarget_polyhedral_chart_by_identity(
            source, target, geometry, lineage, witness
        )
    cad_curve_association = _retarget_cad_curve_association(
        source, target, lineage, witness, vertex_stencil
    )
    chart_dimension = witness.chart_dimension
    top_dimension = target.topological_dimension
    maps = _reference_map_rows(reference_maps)
    coarsening_index = _index_boundary_chart_coarsening(
        top_dimension, coarsening, mixed_coarsening_maps
    )
    lineage_index = _index_boundary_chart_lineage(
        source, target, lineage, witness, coarsening_index.coarsening_reference
    )
    old_reference_exact = witness.target_reference_charts()
    old_parameters_exact = witness.source_parameter_charts()
    parameter_points = {point for row in old_parameters_exact for point in row}
    parameter_vertex_ids = {
        point: row for row, point in enumerate(sorted(parameter_points))
    }
    state = _BoundaryChartRetargetState(
        witness=witness,
        chart_dimension=chart_dimension,
        top_dimension=top_dimension,
        old_reference_exact=old_reference_exact,
        old_parameters_exact=old_parameters_exact,
        parameter_vertex_ids=parameter_vertex_ids,
        token_templates=coarsening_index.token_templates,
    )

    for block in target.blocks:
        topology = reference_cell_topology(block.cell_kind)
        exact_topology_vertices = tuple(
            tuple(Fraction(float(value)) for value in point)
            for point in topology.vertices
        )
        parent_corners_by_local: dict[int, _ExactSimplex] = {-1: exact_topology_vertices}
        cell_vertices = np.asarray(block.vertices, dtype=np.int64)
        target_cell_ids = np.asarray(block.global_ids, dtype=np.int64)
        for cell_row, target_cell_id_raw in enumerate(target_cell_ids):
            target_cell_id = int(target_cell_id_raw)
            coarsened_sources = coarsening_index.coarsened_by_target.get(target_cell_id)
            if coarsened_sources is not None:
                _collect_coarsened_cell_chart_candidates(
                    state,
                    coarsening_index,
                    lineage_index,
                    block.cell_kind,
                    topology,
                    exact_topology_vertices,
                    parent_corners_by_local,
                    cell_vertices,
                    cell_row,
                    target_cell_id,
                    coarsened_sources,
                )
            else:
                _collect_refined_cell_chart_candidates(
                    state,
                    maps,
                    lineage_index,
                    block.cell_kind,
                    topology,
                    exact_topology_vertices,
                    cell_vertices,
                    cell_row,
                    target_cell_id,
                )

    rows_to_publish = _reconcile_chart_candidates(state)
    return _build_retargeted_boundary_chart_witness(
        target, geometry, witness, cad_curve_association, rows_to_publish
    )


def _rebind_surface_metric_witness(
    witness: SurfaceChartWitness | SourceBoundaryChartWitness,
    target: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> SurfaceChartWitness | SourceBoundaryChartWitness:
    geometry_id = cell_geometry_id(geometry)
    target_ids = set(int(value) for value in _cell_ids(target))
    witness_ids = set(
        int(value) for value in np.asarray(witness.cell_global_ids, dtype=np.int64)
    )
    if witness.topology_id != target.topology_id or not witness_ids <= target_ids:
        raise ValueError(
            "Surface metric chart witness does not bind its reconstructed topology."
        )
    if isinstance(witness, SurfaceChartWitness):
        if witness_ids != target_ids:
            raise ValueError(
                "Surface chart witness must cover every reconstructed target cell."
            )
        return SurfaceChartWitness(
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            domain_id=witness.domain_id,
            cell_global_ids=witness.cell_global_ids,
            patches=witness.patches,
            charts=witness.charts,
            source_root_cell_ids=witness.source_root_cell_ids,
            source_piece_ids=witness.source_piece_ids,
            geometry_entity_ids=witness.geometry_entity_ids,
            occurrence_paths=witness.occurrence_paths,
            chart_rational_tokens=witness.chart_rational_tokens,
            root_mesh_cell_bindings=tuple(
                None
                if binding is None
                else SurfaceRootMeshCellBinding(
                    geometry_id, target.topology_id, binding.root_cell_global_id
                )
                for binding in witness.root_mesh_cell_bindings
            ),
        )
    if isinstance(witness, SourceBoundaryChartWitness):
        if witness.cad_curve_association is not None:
            witness.cad_curve_association.validate_target(target.entity_set(1))
        return SourceBoundaryChartWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            chart_dimension=witness.chart_dimension,
            reference_dimension=witness.reference_dimension,
            cell_global_ids=witness.cell_global_ids,
            entity_global_ids=witness.entity_global_ids,
            local_entity_indices=witness.local_entity_indices,
            target_reference_vertices=witness.target_reference_vertices,
            target_reference_rational_tokens=(witness.target_reference_rational_tokens),
            target_face_vertex_global_ids=witness.target_face_vertex_global_ids,
            source_chart_ids=witness.source_chart_ids,
            source_entity_ids=witness.source_entity_ids,
            occurrence_paths=witness.occurrence_paths,
            source_parameters=witness.source_parameters,
            source_parameter_rational_tokens=witness.source_parameter_rational_tokens,
            orientations=witness.orientations,
            implicit_cell_keys=(
                witness.implicit_cell_keys
                if witness.implicit_cell_keys.shape[0]
                else None
            ),
            implicit_root_edge_keys=(
                witness.implicit_root_edge_keys
                if witness.implicit_root_edge_keys.shape[0]
                else None
            ),
            cad_plc=witness.cad_plc,
            cad_curve_association=witness.cad_curve_association,
            cad_root_cell_ids=witness.cad_root_cell_ids,
        )
    raise TypeError("Unsupported surface metric chart witness.")


def _fidelity_premise(
    source: CellMeshingResult,
    inputs: MeshCertificationInputs | None,
    transition: CellGeometryTransition | None,
    /,
) -> ImplicitChartPremise | None:
    """Offer target acceptance the source's implicit-chart fidelity certificate.

    Rows equal to source rows are reused by identity; with the exact transition
    a nested restriction inherits the source bounds. Acceptance proves
    whatever the premise does not cover.
    """
    certification = source.certification
    if (
        inputs is None
        or certification is None
        or certification.fidelity is None
        or not isinstance(certification.fidelity.witness, SourceBoundaryChartWitness)
        or (
            certification.fidelity.chart_rows is None
            and (transition is None or certification.fidelity.status != "certified")
        )
    ):
        return None
    return ImplicitChartPremise(
        source.mesh, source.geometry, certification.fidelity, transition
    )


def _retarget_fidelity_witness(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    witness: SourceFidelityWitness,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    vertex_stencil: VertexInterpolationStencil | None = None,
) -> SourceFidelityWitness:
    if isinstance(witness, SurfaceChartWitness):
        if mixed_coarsening_maps:
            raise ValueError(
                "Triangle surface charts have no mixed volume coarsening maps."
            )
        return _retarget_surface_chart_witness(
            source,
            target,
            geometry,
            lineage,
            witness,
            reference_maps=reference_maps,
            coarsening=coarsening,
        )
    geometry_id = cell_geometry_id(geometry)
    if isinstance(witness, SourceBoundaryPointWitness):
        target_ids = set(int(value) for value in np.asarray(target.vertex_global_ids))
        if (
            not set(int(value) for value in np.asarray(witness.vertex_global_ids))
            <= target_ids
        ):
            raise ValueError(
                "A source-bound point correspondence lost its target vertex."
            )
        return SourceBoundaryPointWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            vertex_global_ids=np.asarray(witness.vertex_global_ids),
            source_entity_ids=witness.source_entity_ids,
            occurrence_paths=witness.occurrence_paths,
        )
    if isinstance(witness, SourceBoundaryChartWitness):
        return _retarget_source_boundary_chart_witness(
            source,
            target,
            geometry,
            lineage,
            witness,
            reference_maps=reference_maps,
            coarsening=coarsening,
            mixed_coarsening_maps=mixed_coarsening_maps,
            vertex_stencil=vertex_stencil,
        )
    if isinstance(witness, SourceBoundaryDistanceWitness):
        same_coordinates = (
            np.array_equal(
                np.asarray(source.mesh.coordinates), np.asarray(target.coordinates)
            )
            and cell_geometry_id(source.geometry) == geometry_id
        )
        if source.mesh.topology_id != target.topology_id or not (
            same_coordinates or _same_volume_boundary_geometry(source.mesh, target)
        ):
            raise ValueError(
                "Distance-only source evidence requires unchanged target boundary geometry."
            )
        return SourceBoundaryDistanceWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            reverse_tolerance=witness.reverse_tolerance,
            target_facet_global_ids=np.asarray(witness.target_facet_global_ids),
        )
    if isinstance(witness, SurfaceEnvelopeDistanceWitness):
        unchanged = (
            source.mesh.topology_id == target.topology_id
            and cell_geometry_id(source.geometry) == geometry_id
            and np.array_equal(
                np.asarray(source.mesh.coordinates), np.asarray(target.coordinates)
            )
        )
        if unchanged:
            derived_witness = (
                None
                if witness.derived_witness is None
                else _rebind_surface_metric_witness(
                    witness.derived_witness, target, geometry
                )
            )
            vertex_ids = np.asarray(witness.target_vertex_global_ids)
            facet_ids = np.asarray(witness.target_facet_global_ids)
        else:
            # An edited target keeps the kernel bounds only through its chart
            # correspondence to the reproduced envelope. That chart follows the
            # exact lineage rule of every source-bound chart, and the complete
            # target exterior is rebound; validation recomposes the bounds.
            if witness.derived_witness is None:
                raise ValueError(
                    "Surface-envelope distance evidence without an envelope chart requires unchanged target coordinates."
                )
            derived_witness = _retarget_source_boundary_chart_witness(
                source,
                target,
                geometry,
                lineage,
                witness.derived_witness,
                reference_maps=reference_maps,
                coarsening=coarsening,
                mixed_coarsening_maps=mixed_coarsening_maps,
                vertex_stencil=vertex_stencil,
            )
            vertex_ids = np.asarray(target.vertex_global_ids, dtype=np.int64)[
                np.asarray(target.boundary_masks[0], dtype=np.bool_)
            ]
            facet_ids = np.asarray(target.entity_set(2).entity_ids, dtype=np.int64)[
                np.asarray(target.boundary_masks[2], dtype=np.bool_)
            ]
        if derived_witness is not None and not isinstance(
            derived_witness, SourceBoundaryChartWitness
        ):
            raise TypeError(
                "Surface-envelope derived witness must remain a source-bound chart."
            )
        return SurfaceEnvelopeDistanceWitness(
            mesh_id=target.mesh_id,
            geometry_id=geometry_id,
            topology_id=target.topology_id,
            source_id=witness.source_id,
            source_revision=witness.source_revision,
            source_query_id=witness.source_query_id,
            offset=witness.offset,
            spacing=witness.spacing,
            certificate_spacing=witness.certificate_spacing,
            envelope_mode=witness.envelope_mode,
            bounds=np.asarray(witness.bounds),
            envelope_vertices=np.asarray(witness.envelope_vertices),
            envelope_triangles=np.asarray(witness.envelope_triangles),
            target_vertex_global_ids=vertex_ids,
            target_facet_global_ids=facet_ids,
            reproduction=witness.reproduction,
            derived_source=witness.derived_source,
            derived_witness=derived_witness,
        )
    raise TypeError("No transition ancestry rule accepts this source fidelity witness.")


def _retarget_coverage_witness(
    original: MeshCertificationInputs,
    target_regions: np.ndarray | None,
    target_distance_witness: SourceFidelityWitness | None,
    transition: CellGeometryTransition,
    /,
) -> TubularProjectionCoverageTransportWitness:
    if original.cell_regions is None or target_regions is None:
        raise ValueError(
            "Projection coverage transport requires source and target region rows."
        )
    if not isinstance(target_distance_witness, SourceBoundaryDistanceWitness):
        raise ValueError(
            "Projection coverage transport requires a renewed source-distance witness."
        )
    source_witness = original.source_coverage_witness
    if isinstance(source_witness, TubularProjectionBoundaryWitness):
        if not isinstance(original.fidelity_witness, SourceBoundaryDistanceWitness):
            raise ValueError(
                "Direct projection coverage lacks its source-distance witness."
            )
        root_witness = source_witness
        root_distance = original.fidelity_witness
        transitions = (transition,)
        stages = (np.asarray(original.cell_regions), np.asarray(target_regions))
    elif isinstance(source_witness, TubularProjectionCoverageTransportWitness):
        if source_witness.target_distance_witness_id != getattr(
            original.fidelity_witness, "witness_id", None
        ):
            raise ValueError(
                "Prior projection coverage and current fidelity witness disagree."
            )
        if not np.array_equal(
            source_witness.stage_cell_regions[-1], np.asarray(original.cell_regions)
        ):
            raise ValueError("Prior projection coverage region endpoint is stale.")
        root_witness = source_witness.root_witness
        root_distance = source_witness.root_distance_witness
        transitions = (*source_witness.transitions, transition)
        stages = (*source_witness.stage_cell_regions, np.asarray(target_regions))
    else:
        raise TypeError(
            "No source coverage transport accepts this retained witness type."
        )
    return TubularProjectionCoverageTransportWitness(
        root_witness=root_witness,
        root_distance_witness=root_distance,
        transitions=transitions,
        stage_cell_regions=stages,
        target_distance_witness_id=target_distance_witness.witness_id,
    )


def _renew_scoped_transition_fidelity(
    original: MeshCertificationInputs,
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    renew_image: Callable[[SourceBoundaryQuery], SourceBoundaryFaceImageWitness],
    renewed_tokens: list[ValidatedSourceFidelityWitness],
    /,
    *,
    fidelity: SourceFidelityWitness | None,
    reuse_primary_witness: bool,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...],
    coarsening: NestedReferenceWitnesses | None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...],
    vertex_stencil: VertexInterpolationStencil | None,
    computed_root: ComputedLayerCoreRoot | None,
) -> tuple[ScopedFidelityInput, ...]:
    """Renew retained scoped claims without changing the source query or token order."""
    from ...geometry._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._layer_core_facet_authority import (
        issue_mapped_core_facet_witness,
        MappedCoreFacetAuthority,
    )
    from ..providers._native_sources import NativeLayerCoreSource

    scoped_rows: list[ScopedFidelityInput] = []
    for query, witness, tolerance in original.scoped_fidelity:
        if (
            witness is original.fidelity_witness
            and query is original.source
            and fidelity is not None
            and reuse_primary_witness
        ):
            scoped_rows.append((query, fidelity, tolerance))
        elif isinstance(witness, SourceBoundaryFaceImageWitness):
            scoped_rows.append((query, renew_image(query), tolerance))
        elif isinstance(query, MappedReferenceBoundarySource) and isinstance(
            query.authority, MappedCoreFacetAuthority
        ):
            feature_source = original.feature_source
            if type(feature_source) is not NativeLayerCoreSource:
                raise ValueError(
                    "Internal core chart renewal requires its actual source owner."
                )
            renewed = issue_mapped_core_facet_witness(
                feature_source,
                target,
                geometry,
                original.layer_core_root_geometry,
                query=query,
                computed_root=computed_root,
            )
            if renewed is None:
                raise ValueError(
                    "Internal core chart renewal lost its authored facet scope."
                )
            renewed_query, renewed_witness, token = renewed
            if renewed_query is not query:
                raise ValueError("Internal core chart renewal changed its source query.")
            scoped_rows.append((query, renewed_witness, tolerance))
            renewed_tokens.append(token)
        else:
            scoped_rows.append(
                (
                    query,
                    _retarget_fidelity_witness(
                        source,
                        target,
                        geometry,
                        lineage,
                        witness,
                        reference_maps=reference_maps,
                        coarsening=coarsening,
                        mixed_coarsening_maps=mixed_coarsening_maps,
                        vertex_stencil=vertex_stencil,
                    ),
                    tolerance,
                )
            )
    return tuple(scoped_rows)


def _renew_transition_certification_inputs(
    source: CellMeshingResult,
    target: CellMesh,
    geometry: CellGeometrySpec,
    lineage: MeshLineage,
    /,
    *,
    reference_maps: tuple[ReferenceCellMapWitnesses, ...] = (),
    transition: CellGeometryTransition | None = None,
    coarsening: NestedReferenceWitnesses | None = None,
    mixed_coarsening_maps: tuple[MixedCoarseningMap, ...] = (),
    coverage_renewal: PolyhedralCoverageRenewal | None = None,
    vertex_stencil: VertexInterpolationStencil | None = None,
    fidelity_witness_override: SourceFidelityWitness | None = None,
    renew_scoped_from_override: bool = False,
    computed_root: ComputedLayerCoreRoot | None = None,
) -> (
    tuple[
        MeshCertificationInputs,
        tuple[ValidatedSourceFidelityWitness, ...],
        tuple[GeometryAssociation, ...],
    ]
    | None
):
    """Rebuild target-bound acceptance inputs without reducing retained claims.

    Returns the inputs and the validations of their fidelity witnesses on
    ``target``; each witness is validated once here and the validations are
    handed on to target acceptance, which does not repeat them.
    """
    report = source.certification
    if report is None:
        if coverage_renewal is not None:
            raise ValueError("Coverage renewal requires retained source certification.")
        return None
    # The source acceptance is checked against its retained premises, not
    # recomputed: only the target's claims are proved anew below.
    report.require_current(source.mesh, source.geometry)
    original = report.inputs
    regions = _transition_regions(original, target, lineage)
    cad_records = original.native_cad_records
    cad_surface = None
    cad_tables: tuple[GeometryAssociation, ...] = ()
    if cad_records is not None:
        if regions is None:
            raise ValueError(
                "Native CAD association transfer requires material assignments."
            )
        cad_records, cad_surface, cad_tables = cad_records.retarget(
            source, lineage, target, regions, vertex_stencil
        )
    renewed_tokens: list[ValidatedSourceFidelityWitness] = []

    def renew_image(query: SourceBoundaryQuery, /) -> SourceBoundaryFaceImageWitness:
        from ...geometry._domain_boundary import MeshingDomainBoundarySource
        from ..providers._native_layer_overlap import issue_layer_boundary_image_witness
        from ..providers._native_sources import NativeLayerCoreSource

        feature_source = original.feature_source
        if type(feature_source) is not NativeLayerCoreSource:
            raise ValueError(
                "Image fidelity renewal requires its actual layer/core source."
            )
        if not isinstance(query, MeshingDomainBoundarySource):
            raise TypeError("Image fidelity renewal requires its domain boundary query.")
        renewed_query, renewed_witness, token = issue_layer_boundary_image_witness(
            feature_source,
            target,
            geometry,
            query,
            original.layer_core_root_geometry,
            source,
            lineage,
            computed_root=computed_root,
        )
        if renewed_query is not query:
            raise ValueError("Image fidelity renewal changed its retained source query.")
        renewed_tokens.append(token)
        return renewed_witness

    if coverage_renewal is not None and fidelity_witness_override is not None:
        raise ValueError(
            "Polyhedral coverage and surface fidelity renewals are mutually exclusive."
        )
    if coverage_renewal is not None:
        if not isinstance(coverage_renewal, PolyhedralCoverageRenewal):
            raise TypeError("coverage_renewal must be PolyhedralCoverageRenewal or None.")
        if (
            original.source_coverage_witness is None
            or not isinstance(original.fidelity_witness, SourceBoundaryDistanceWitness)
            or coverage_renewal.source_witness_id
            != original.source_coverage_witness.witness_id
            or coverage_renewal.source_distance_witness_id
            != original.fidelity_witness.witness_id
        ):
            raise ValueError(
                "Polyhedral coverage renewal does not bind the retained source witnesses."
            )
        fidelity: SourceFidelityWitness | None = coverage_renewal.target_distance_witness
    elif fidelity_witness_override is not None:
        if original.fidelity_witness is None:
            raise ValueError("A route cannot add an undeclared source-fidelity claim.")
        fidelity = fidelity_witness_override
    elif isinstance(original.fidelity_witness, SourceBoundaryFaceImageWitness):
        if original.source is None:
            raise ValueError("Image fidelity renewal lacks its original source query.")
        fidelity = renew_image(original.source)
    else:
        fidelity = (
            None
            if original.fidelity_witness is None
            else _retarget_fidelity_witness(
                source,
                target,
                geometry,
                lineage,
                original.fidelity_witness,
                reference_maps=reference_maps,
                coarsening=coarsening,
                mixed_coarsening_maps=mixed_coarsening_maps,
                vertex_stencil=vertex_stencil,
            )
        )
    coverage = None
    if original.source_coverage_witness is not None:
        if coverage_renewal is not None:
            coverage = coverage_renewal.target_witness
        elif isinstance(original.source_coverage_witness, PlcSourcePointWitness):
            if not isinstance(original.domain, (PiecewiseLinearDomain, AffinePlcDomain)):
                raise ValueError("PLC source points require their declared PLC domain.")
            coverage = renew_plc_source_point_witness(
                original.source_coverage_witness, original.domain, target, vertex_stencil
            )
        else:
            if transition is None:
                raise ValueError(
                    "Source coverage renewal requires a retained exact transition record."
                )
            coverage = _retarget_coverage_witness(original, regions, fidelity, transition)
    elif coverage_renewal is not None:
        raise ValueError(
            "Polyhedral coverage renewal cannot add an undeclared source claim."
        )
    scoped = _renew_scoped_transition_fidelity(
        original,
        source,
        target,
        geometry,
        lineage,
        renew_image,
        renewed_tokens,
        fidelity=fidelity,
        reuse_primary_witness=(
            coverage_renewal is None
            and (fidelity_witness_override is None or renew_scoped_from_override)
        ),
        reference_maps=reference_maps,
        coarsening=coarsening,
        mixed_coarsening_maps=mixed_coarsening_maps,
        vertex_stencil=vertex_stencil,
        computed_root=computed_root,
    )
    validated = validate_fidelity_witnesses(
        target,
        geometry,
        original.source,
        fidelity,
        scoped,
        validated=tuple(renewed_tokens),
    )
    inputs = MeshCertificationInputs(
        target,
        geometry,
        original.schedule,
        source_id=original.source_id,
        source_revision=original.source_revision,
        domain=original.domain,
        cell_regions=regions,
        source=original.source,
        fidelity_tolerance=original.fidelity_tolerance,
        maximum_normal_deviation=original.maximum_normal_deviation,
        junction_vertices=_transition_junctions(original, target, lineage),
        protected_features=original.protected_features,
        scoped_fidelity=scoped,
        fidelity_witness=fidelity,
        feature_source=original.feature_source,
        layer_core_root_geometry=original.layer_core_root_geometry,
        source_coverage_witness=coverage,
        validated=validated,
        computed_root=computed_root,
        native_cad_surface=cad_surface,
        native_cad_records=cad_records,
    )
    return inputs, validated, cad_tables


for _exported_type in (
    _RootParent,
    _CoarsenedChart,
    _BoundaryChartCoarseningIndex,
    _BoundaryChartLineageIndex,
    _BoundaryChartRetargetState,
):
    _exported_type.__module__ = "phydrax.meshing._adaptation"
del _exported_type
