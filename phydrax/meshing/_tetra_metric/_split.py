#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Edge-split proposal, dyadic parameterization, and batch execution for tetra metric adaptation."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np

from ..._geometry_predicates import PredicateMode
from ..._meshcore import (
    metric_lengths,
    metric_midpoints,
    TetMeshArrays,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
)
from .._lineage import EntityLineageKind
from ._periodic_edit import (
    _commit_periodic_target,
    _count_rejection,
    _current_edge_controls,
    _metric_edge_table,
    _periodic_edge_orbit_groups,
    _PeriodicCandidateRejected,
    _prepare_periodic_native_edit,
    _raise_fatal_edit_status,
)
from ._state import (
    _ancestry_csr,
    _binary64_ancestry,
    _boundary_records,
    _clears_determinant_floor,
    _current_edge_stencil,
    _disjoint_candidates,
    _edge_key,
    _face_key,
    _fresh_ids,
    _native_ancestor_windings,
    _NativeState,
    _objective_decreases,
    _oriented_tetrahedra,
    _refresh_native_periodic_windings,
    _source_metric_from_stencil,
    _SPLIT_PARAMETER_BITS,
    _SplitProposal,
    _state_topology,
    _stencil_image,
    _TETRA_FACES,
    _tetra_key,
    _TetTopology,
    _UPPER,
)


def _split_stencil(
    first_stencil: dict[int, Fraction],
    second_stencil: dict[int, Fraction],
    parameter: Fraction,
    /,
) -> dict[int, Fraction]:
    combined: dict[int, Fraction] = defaultdict(Fraction)
    for identifier, weight in first_stencil.items():
        combined[identifier] += (1 - parameter) * weight
    for identifier, weight in second_stencil.items():
        combined[identifier] += parameter * weight
    return {identifier: value for identifier, value in sorted(combined.items()) if value}


def _split_member_admissible(
    state: _NativeState,
    first: np.ndarray,
    second: np.ndarray,
    first_stencil: dict[int, Fraction],
    second_stencil: dict[int, Fraction],
    parameter: Fraction,
    boundary: bool,
    /,
) -> bool:
    """Whether ``parameter`` realizes one split point consistently in binary64.

    The carrier is the rounded exact source image ``I`` of the split stencil;
    the native edge witness rounds the current-edge point
    ``E = a + t (b - a)``, so both roundings must agree, and the stencil
    weights must be binary64. PWL facets and protected segments use exact
    carrier predicates, so there ``E`` must be representable and equal to
    ``I``. An implicit-only face is independently admitted in the source band.
    """
    stencil = _split_stencil(first_stencil, second_stencil, parameter)
    if any(Fraction(float(weight)) != weight for weight in stencil.values()):
        return False
    image = _stencil_image(state, stencil)
    for axis, (a, b) in enumerate(zip(first.tolist(), second.tolist(), strict=True)):
        start = Fraction(float(a))
        edge_point = start + parameter * (Fraction(float(b)) - start)
        if boundary:
            if edge_point != image[axis] or Fraction(float(edge_point)) != edge_point:
                return False
        elif float(edge_point) != float(image[axis]):
            return False
    return True


def _constrained_edges(
    state: _NativeState, topology: _TetTopology, /
) -> set[tuple[int, int]]:
    """Edges whose incident PWL support requires an exactly representable split."""
    edges = set(topology.segment_row)
    records = _boundary_records(state) if state.implicit_groups else None
    for face in topology.facet_row:
        if records is not None and records.facets[face][1] in state.implicit_groups:
            continue
        edges.update(((face[0], face[1]), (face[0], face[2]), (face[1], face[2])))
    return edges


def _exact_split_parameters(
    state: _NativeState,
    topology: _TetTopology,
    points: np.ndarray,
    metrics: np.ndarray,
    edges: tuple[tuple[int, int], ...],
    constrained: set[tuple[int, int]],
    /,
) -> tuple[Fraction, ...] | None:
    """Short dyadic split parameters of current edges (``_dyadic_split_parameters``)."""
    members = []
    for edge in edges:
        first_row, second_row = topology.vertex_row[edge[0]], topology.vertex_row[edge[1]]
        members.append(
            (
                points[first_row],
                points[second_row],
                metrics[first_row],
                metrics[second_row],
                state.vertex_stencils[edge[0]],
                state.vertex_stencils[edge[1]],
                edge in constrained,
            )
        )
    return _dyadic_split_parameters(state, members)


def _dyadic_split_parameters(
    state: _NativeState,
    members: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            dict[int, Fraction],
            dict[int, Fraction],
            bool,
        ]
    ],
    /,
) -> tuple[Fraction, ...] | None:
    """Short dyadic split parameters with a consistent binary64 realization.

    ``members`` hold each orbit edge's oriented endpoint points, metrics and
    stencils and whether its PWL support requires a representable split. Each
    metric midpoint is rounded to the dyadic grid ``2**-bits`` for
    ``bits = _SPLIT_PARAMETER_BITS, ..., 1``; the finest level at which every
    orbit member is admissible (``_split_member_admissible``) wins. Short
    parameters keep nested ancestry weights binary64. ``None`` means no dyadic
    point of the edge has a consistent realization.
    """
    parameters = metric_midpoints(
        np.asarray([member[0] for member in members], dtype=np.float64).reshape((-1, 3)),
        np.asarray([member[1] for member in members], dtype=np.float64).reshape((-1, 3)),
        np.asarray([member[2] for member in members], dtype=np.float64).reshape(
            (-1, 3, 3)
        ),
        np.asarray([member[3] for member in members], dtype=np.float64).reshape(
            (-1, 3, 3)
        ),
    )[0].tolist()
    tried: set[tuple[Fraction, ...]] = set()
    for bits in range(_SPLIT_PARAMETER_BITS, 0, -1):
        scale = 1 << bits
        candidate = tuple(
            Fraction(min(max(round(parameter * scale), 1), scale - 1), scale)
            for parameter in parameters
        )
        if candidate in tried:
            continue
        tried.add(candidate)
        if all(
            _split_member_admissible(
                state, first, second, first_stencil, second_stencil, value, boundary
            )
            for (
                first,
                second,
                _,
                _,
                first_stencil,
                second_stencil,
                boundary,
            ), value in zip(members, candidate, strict=True)
        ):
            return candidate
    return None


class _SplitBoundaryRows(NamedTuple):
    facet_group_by_key: dict[tuple[int, int, int], int]
    removed_facet_ids: list[int]
    replacement_facet_ids: list[int]
    replacement_facet_vertices: list[tuple[int, int, int]]
    replacement_facet_sources: list[int]
    replacement_facet_orientations: list[int]
    replacement_protected_facets: list[int]
    next_facet: int
    removed_segment_ids: list[int]
    replacement_segment_ids: list[int]
    replacement_segment_vertices: list[tuple[int, int]]
    replacement_segment_sources: list[int]
    replacement_protected_segments: list[int]
    next_segment: int


class _SplitVolumeRows(NamedTuple):
    removed_cells: list[int]
    replacement_records: list[
        tuple[int, int, tuple[int, int], tuple[int, int, int, int], int, int]
    ]
    replacement_ids: list[int]
    replacement_regions: list[int]
    replacement_targets: list[int]
    replacement_blocks: list[int]
    replacement_ancestry: list[tuple[int, ...]]
    next_cell: int
    next_target_cell: int
    cell_facet_sources: np.ndarray


def _admit_split_vertex_proposals(
    state: _NativeState,
    topology: _TetTopology,
    split_parameters: dict[tuple[int, int], Fraction],
    /,
) -> tuple[list[tuple[int, int]], np.ndarray, list[_SplitProposal]]:
    """Bind exact edge parameters, source stencils and new native/target vertex IDs."""
    source_vertex_rows = {
        int(identifier): row
        for row, identifier in enumerate(state.source_vertex_ids.tolist())
    }
    canonical_edges: list[tuple[int, int]] = list(split_parameters)
    if any(edge != _edge_key(edge) for edge in canonical_edges):
        raise ValueError("A split transaction names canonical edge keys.")

    new_native_vertex_ids = _fresh_ids(
        state.next_native_vertex, len(canonical_edges), "native vertex IDs"
    )
    new_target_vertex_ids = _fresh_ids(
        state.next_target_vertex, len(canonical_edges), "target vertex IDs"
    )
    proposals: list[_SplitProposal] = []
    for row, edge in enumerate(canonical_edges):
        if edge not in topology.edge_cells:
            raise ValueError(
                "A split candidate is not an edge of the current native mesh."
            )
        first, second = edge
        fraction = split_parameters[edge]
        if not 0 < fraction < 1:
            raise ValueError("A tetra split parameter must lie strictly inside its edge.")
        stencil = _split_stencil(
            state.vertex_stencils[first], state.vertex_stencils[second], fraction
        )
        point = np.asarray(
            [float(value) for value in _stencil_image(state, stencil)], dtype=np.float64
        )
        if not np.all(np.isfinite(point)):
            raise FloatingPointError("The metric split point is not finite.")
        _binary64_ancestry(stencil)
        tensor = _source_metric_from_stencil(
            state.source_metric,
            source_vertex_rows,
            stencil,
            source_metric_log=state.source_metric_log,
        )
        proposals.append(
            _SplitProposal(
                edge,
                float(fraction),
                point,
                tensor,
                stencil,
                int(new_native_vertex_ids[row]),
                int(new_target_vertex_ids[row]),
            )
        )
    return canonical_edges, new_native_vertex_ids, proposals


def _stage_split_boundary_rows(
    state: _NativeState,
    snapshot: TetMeshArrays,
    native_vertex_ids: np.ndarray,
    canonical_edges: list[tuple[int, int]],
    proposal_by_edge: dict[tuple[int, int], _SplitProposal],
    /,
) -> _SplitBoundaryRows:
    """Preserve directed source facets and segments while assigning replacement IDs."""
    facet_vertices = np.asarray(
        native_vertex_ids[np.asarray(snapshot.faces, dtype=np.int64)],
        dtype=np.int64,
    ).reshape((-1, 3))
    facet_ids = np.asarray(snapshot.facet_ids, dtype=np.int64)
    facet_sources = np.asarray(snapshot.face_sources, dtype=np.int64)
    facet_orientations = np.asarray(snapshot.facet_orientations, dtype=np.int8)
    protected_facets = np.asarray(snapshot.protected_facets, dtype=np.bool_)
    facet_group_by_key: dict[tuple[int, int, int], int] = {}
    facet_rows_by_key: dict[
        tuple[int, int, int], tuple[int, int, tuple[int, int, int], int, bool]
    ] = {}
    for row in range(facet_vertices.shape[0]):
        vertices = (
            int(facet_vertices[row, 0]),
            int(facet_vertices[row, 1]),
            int(facet_vertices[row, 2]),
        )
        key = _face_key(vertices)
        source_id = int(facet_sources[row])
        group = state.source_face_group_rows.get(source_id)
        if group is None:
            raise ValueError("A constrained native facet lost its source group.")
        facet_group_by_key[key] = group
        facet_rows_by_key[key] = (
            int(facet_ids[row]),
            source_id,
            vertices,
            int(facet_orientations[row]),
            bool(protected_facets[row]),
        )

    segment_vertices = np.asarray(
        native_vertex_ids[np.asarray(snapshot.segments, dtype=np.int64)],
        dtype=np.int64,
    ).reshape((-1, 2))
    segment_ids = np.asarray(snapshot.segment_ids, dtype=np.int64)
    segment_sources = np.asarray(snapshot.segment_sources, dtype=np.int64)
    protected_segments = np.asarray(snapshot.protected_segments, dtype=np.bool_)
    segment_rows_by_key: dict[
        tuple[int, int], tuple[int, int, tuple[int, int], bool]
    ] = {}
    for row in range(segment_vertices.shape[0]):
        vertices = (
            int(segment_vertices[row, 0]),
            int(segment_vertices[row, 1]),
        )
        key = _edge_key(vertices)
        source_id = int(segment_sources[row])
        group = state.source_segment_group_rows.get(source_id)
        if group is None:
            raise ValueError("A constrained native segment lost its source group.")
        segment_rows_by_key[key] = (
            int(segment_ids[row]),
            source_id,
            vertices,
            bool(protected_segments[row]),
        )

    removed_facet_ids: list[int] = []
    replacement_facet_ids: list[int] = []
    replacement_facet_vertices: list[tuple[int, int, int]] = []
    replacement_facet_sources: list[int] = []
    replacement_facet_orientations: list[int] = []
    replacement_protected_facets: list[int] = []
    next_facet = state.next_native_facet
    for edge in canonical_edges:
        first, second = edge
        proposal = proposal_by_edge[edge]
        for key, (facet_id, source_id, ordered, orientation, protected) in sorted(
            facet_rows_by_key.items()
        ):
            if first not in key or second not in key:
                continue
            directed = None
            for local in range(3):
                a = int(ordered[local])
                b = int(ordered[(local + 1) % 3])
                if {a, b} == {first, second}:
                    directed = (a, b, int(ordered[(local + 2) % 3]))
                    break
            if directed is None:
                raise ValueError("A constrained source facet has malformed edge order.")
            a, b, c = directed
            middle = proposal.native_vertex_id
            group = state.source_face_group_rows[source_id]
            removed_facet_ids.append(facet_id)
            for face in ((a, middle, c), (middle, b, c)):
                replacement_facet_ids.append(next_facet)
                replacement_facet_vertices.append(face)
                replacement_facet_sources.append(group)
                replacement_facet_orientations.append(orientation)
                replacement_protected_facets.append(int(protected))
                facet_group_by_key[_face_key(face)] = group
                next_facet += 1

    removed_segment_ids: list[int] = []
    replacement_segment_ids: list[int] = []
    replacement_segment_vertices: list[tuple[int, int]] = []
    replacement_segment_sources: list[int] = []
    replacement_protected_segments: list[int] = []
    next_segment = state.next_native_segment
    for edge in canonical_edges:
        record = segment_rows_by_key.get(edge)
        if record is None:
            continue
        segment_id, source_id, ordered, protected = record
        first, second = (int(value) for value in ordered)
        middle = proposal_by_edge[edge].native_vertex_id
        group = state.source_segment_group_rows[source_id]
        removed_segment_ids.append(segment_id)
        for segment in ((first, middle), (middle, second)):
            replacement_segment_ids.append(next_segment)
            replacement_segment_vertices.append(segment)
            replacement_segment_sources.append(group)
            replacement_protected_segments.append(int(protected))
            next_segment += 1
    return _SplitBoundaryRows(
        facet_group_by_key,
        removed_facet_ids,
        replacement_facet_ids,
        replacement_facet_vertices,
        replacement_facet_sources,
        replacement_facet_orientations,
        replacement_protected_facets,
        next_facet,
        removed_segment_ids,
        replacement_segment_ids,
        replacement_segment_vertices,
        replacement_segment_sources,
        replacement_protected_segments,
        next_segment,
    )


def _stage_positive_split_cell_rows(
    state: _NativeState,
    snapshot: TetMeshArrays,
    topology: _TetTopology,
    points: np.ndarray,
    native_vertex_ids: np.ndarray,
    canonical_edges: list[tuple[int, int]],
    proposals: list[_SplitProposal],
    proposal_by_edge: dict[tuple[int, int], _SplitProposal],
    new_native_vertex_ids: np.ndarray,
    facet_group_by_key: dict[tuple[int, int, int], int],
    /,
) -> _SplitVolumeRows:
    """Stage exact positively oriented children, bind source parents and keep native/target ID order."""
    removed_cells = sorted(
        {
            int(np.asarray(snapshot.cell_ids, dtype=np.int64)[row])
            for edge in canonical_edges
            for row in topology.edge_cells[edge]
        }
    )
    replacement_records: list[
        tuple[int, int, tuple[int, int], tuple[int, int, int, int], int, int]
    ] = []
    new_points = np.asarray([proposal.point for proposal in proposals], dtype=np.float64)
    extended_points = np.concatenate((points, new_points), axis=0)
    extended_vertex_ids = np.concatenate(
        (native_vertex_ids, new_native_vertex_ids), axis=0
    )
    extended_vertex_rows = dict(topology.vertex_row)
    extended_vertex_rows.update(
        {
            int(identifier): points.shape[0] + row
            for row, identifier in enumerate(new_native_vertex_ids.tolist())
        }
    )
    extended_topology = topology._replace(vertex_row=extended_vertex_rows)
    replacement_ids: list[int] = []
    replacement_regions: list[int] = []
    replacement_targets: list[int] = []
    replacement_blocks: list[int] = []
    replacement_ancestry: list[tuple[int, ...]] = []
    next_cell = state.next_native_cell
    next_target_cell = state.next_target_cell
    cell_regions = np.asarray(snapshot.tetrahedron_regions, dtype=np.int32)
    cell_row_by_id = topology.cell_row
    for parent_id in removed_cells:
        parent_row = cell_row_by_id[parent_id]
        vertices = topology.cell_vertex_ids[parent_row]
        matching = [
            edge for edge in canonical_edges if set(edge).issubset(set(vertices.tolist()))
        ]
        if len(matching) != 1:
            raise ValueError(
                "A disjoint split batch must touch one selected edge per cell."
            )
        first, second = matching[0]
        other = [
            int(value) for value in vertices.tolist() if int(value) not in matching[0]
        ]
        if len(other) != 2:
            raise ValueError("A tetra split cavity cell has invalid edge incidence.")
        middle = proposal_by_edge[matching[0]].native_vertex_id
        children = (
            (first, middle, other[0], other[1]),
            (middle, second, other[0], other[1]),
        )
        # Both children share the sign of (first, second, other...): reverse together.
        child_ids = _oriented_tetrahedra(
            extended_points,
            extended_topology,
            np.asarray(children, dtype=np.int64),
            PredicateMode.EXACT,
            reversible=True,
        )
        if child_ids is None:
            raise FloatingPointError(
                "A tetra split child has unresolved exact orientation."
            )
        child_vertices = extended_vertex_ids[child_ids]
        for side, row in enumerate(child_vertices.tolist()):
            replacement_records.append(
                (
                    parent_id,
                    side,
                    matching[0],
                    _tetra_key(row),
                    int(cell_regions[parent_row]),
                    int(state.cell_blocks[parent_id]),
                )
            )
    replacement_records.sort(key=lambda record: (record[0], record[1], record[2]))
    for row, (parent_id, _, _, vertices, region, block) in enumerate(replacement_records):
        replacement_ids.append(next_cell + row)
        replacement_targets.append(next_target_cell + row)
        replacement_regions.append(region)
        replacement_blocks.append(block)
        replacement_ancestry.append(tuple(sorted(state.cell_ancestry[parent_id])))

    cell_facet_sources = np.full((len(replacement_records), 4), -1, dtype=np.int32)
    for row, record in enumerate(replacement_records):
        vertices = record[3]
        for local_face, face in enumerate(_TETRA_FACES):
            key = _face_key(vertices[index] for index in face)
            cell_facet_sources[row, local_face] = facet_group_by_key.get(key, -1)
    return _SplitVolumeRows(
        removed_cells,
        replacement_records,
        replacement_ids,
        replacement_regions,
        replacement_targets,
        replacement_blocks,
        replacement_ancestry,
        next_cell,
        next_target_cell,
        cell_facet_sources,
    )


def _split_edit(
    state: _NativeState, split_parameters: dict[tuple[int, int], Fraction], /
) -> tuple[TetMeshEdit, dict[str, Any]]:
    """Build one complete disjoint metric edge-split transaction."""
    if not split_parameters:
        raise ValueError("A split edit requires at least one finite candidate.")
    snapshot = state.snapshot
    topology = _state_topology(state)
    points = np.asarray(snapshot.points, dtype=np.float64)
    native_vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)

    canonical_edges, new_native_vertex_ids, proposals = _admit_split_vertex_proposals(
        state, topology, split_parameters
    )
    proposal_by_edge = {proposal.edge: proposal for proposal in proposals}
    boundary = _stage_split_boundary_rows(
        state, snapshot, native_vertex_ids, canonical_edges, proposal_by_edge
    )
    volume = _stage_positive_split_cell_rows(
        state,
        snapshot,
        topology,
        points,
        native_vertex_ids,
        canonical_edges,
        proposals,
        proposal_by_edge,
        new_native_vertex_ids,
        boundary.facet_group_by_key,
    )

    changed_ids = np.asarray(new_native_vertex_ids, dtype=np.uint64)
    changed_points = np.asarray(
        [proposal.point for proposal in proposals], dtype=np.float64
    )
    changed_tensors = [proposal.metric for proposal in proposals]
    changed_stencils = [proposal.stencil for proposal in proposals]
    native_changed_stencils = [
        _current_edge_stencil(state, proposal) for proposal in proposals
    ]
    changed_ancestry = _ancestry_csr(native_changed_stencils)
    cell_offsets = np.arange(len(volume.replacement_records) + 1, dtype=np.int64)
    cell_ancestor_ids = np.asarray(
        [record[0] for record in volume.replacement_records], dtype=np.uint64
    )
    changed_ancestor_winding = _native_ancestor_windings(state, changed_ancestry[1])
    edit = TetMeshEdit(
        kind=TetMeshEditKind.SPLIT,
        expected_generation=int(snapshot.generation),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
        split_edges=np.asarray(canonical_edges, dtype=np.uint64),
        removed_cell_ids=np.asarray(volume.removed_cells, dtype=np.uint64),
        changed_vertex_ids=changed_ids,
        changed_vertex_points=changed_points,
        changed_witness_strata=np.zeros((len(proposals),), dtype=np.int8),
        changed_witness_entities=np.full((len(proposals),), -1, dtype=np.int32),
        changed_witness_parameters=np.zeros((len(proposals), 2), dtype=np.float64),
        changed_witness_deviations=np.zeros((len(proposals),), dtype=np.float64),
        changed_protection_radii=np.zeros((len(proposals),), dtype=np.float64),
        changed_protected_vertices=np.zeros((len(proposals),), dtype=np.int8),
        changed_edge_witness_present=np.ones((len(proposals),), dtype=np.int8),
        changed_edge_witness_endpoints=np.asarray(canonical_edges, dtype=np.uint64),
        changed_edge_parameters=np.asarray(
            [proposal.parameter for proposal in proposals], dtype=np.float64
        ),
        changed_vertex_ancestry_offsets=changed_ancestry[0],
        changed_vertex_ancestor_ids=changed_ancestry[1],
        changed_vertex_ancestor_winding=changed_ancestor_winding,
        changed_vertex_ancestry_weights=changed_ancestry[2],
        replacement_cell_ancestry_offsets=cell_offsets,
        replacement_cell_ancestor_ids=cell_ancestor_ids,
        replacement_cell_ids=np.asarray(volume.replacement_ids, dtype=np.uint64),
        replacement_cell_vertices=np.asarray(
            [record[3] for record in volume.replacement_records], dtype=np.uint64
        ),
        replacement_cell_facet_sources=volume.cell_facet_sources,
        replacement_regions=np.asarray(volume.replacement_regions, dtype=np.int32),
        removed_facet_ids=(
            np.asarray(sorted(boundary.removed_facet_ids), dtype=np.uint64)
            if boundary.removed_facet_ids
            else None
        ),
        replacement_facet_ids=(
            np.asarray(boundary.replacement_facet_ids, dtype=np.uint64)
            if boundary.replacement_facet_ids
            else None
        ),
        replacement_facet_vertices=(
            np.asarray(boundary.replacement_facet_vertices, dtype=np.uint64).reshape(
                (-1, 3)
            )
            if boundary.replacement_facet_vertices
            else None
        ),
        replacement_facet_sources=(
            np.asarray(boundary.replacement_facet_sources, dtype=np.int32)
            if boundary.replacement_facet_sources
            else None
        ),
        replacement_facet_orientations=(
            np.asarray(boundary.replacement_facet_orientations, dtype=np.int8)
            if boundary.replacement_facet_orientations
            else None
        ),
        replacement_protected_facets=(
            np.asarray(boundary.replacement_protected_facets, dtype=np.int8)
            if boundary.replacement_protected_facets
            else None
        ),
        removed_segment_ids=(
            np.asarray(sorted(boundary.removed_segment_ids), dtype=np.uint64)
            if boundary.removed_segment_ids
            else None
        ),
        replacement_segment_ids=(
            np.asarray(boundary.replacement_segment_ids, dtype=np.uint64)
            if boundary.replacement_segment_ids
            else None
        ),
        replacement_segment_vertices=(
            np.asarray(boundary.replacement_segment_vertices, dtype=np.uint64).reshape(
                (-1, 2)
            )
            if boundary.replacement_segment_vertices
            else None
        ),
        replacement_segment_sources=(
            np.asarray(boundary.replacement_segment_sources, dtype=np.int32)
            if boundary.replacement_segment_sources
            else None
        ),
        replacement_protected_segments=(
            np.asarray(boundary.replacement_protected_segments, dtype=np.int8)
            if boundary.replacement_protected_segments
            else None
        ),
    )
    metadata = {
        "proposals": proposals,
        "removed_cells": volume.removed_cells,
        "replacement_native_cell_ids": np.asarray(volume.replacement_ids, dtype=np.int64),
        "replacement_target_cell_ids": np.asarray(
            volume.replacement_targets, dtype=np.int64
        ),
        "replacement_parent_ids": np.asarray(
            [record[0] for record in volume.replacement_records], dtype=np.int64
        ),
        "replacement_blocks": np.asarray(volume.replacement_blocks, dtype=np.int32),
        "replacement_ancestry": volume.replacement_ancestry,
        "next_native_cell": volume.next_cell + len(volume.replacement_ids),
        "next_target_cell": volume.next_target_cell + len(volume.replacement_targets),
        "next_native_facet": boundary.next_facet + len(boundary.replacement_facet_ids),
        "next_native_segment": boundary.next_segment
        + len(boundary.replacement_segment_ids),
        "next_native_vertex": state.next_native_vertex + len(proposals),
        "next_target_vertex": state.next_target_vertex + len(proposals),
        "changed_metrics": changed_tensors,
        "changed_stencils": changed_stencils,
        "replacement_facet_groups": tuple(boundary.replacement_facet_sources),
        "replacement_segment_groups": tuple(boundary.replacement_segment_sources),
    }
    return edit, metadata


def _apply_split_batch(
    state: _NativeState, split_parameters: dict[tuple[int, int], Fraction], /
) -> TetMeshEditStatus:
    edit, metadata = _split_edit(state, split_parameters)
    try:
        edit, staged = _prepare_periodic_native_edit(state, edit, metadata)
    except _PeriodicCandidateRejected:
        return TetMeshEditStatus.REJECTED_TOPOLOGY
    status = state.native.apply_edit(edit)
    if status is not TetMeshEditStatus.APPLIED:
        return status
    _commit_periodic_target(state, staged)
    state.snapshot = state.native.arrays()
    proposals: list[_SplitProposal] = metadata["proposals"]
    for proposal in proposals:
        native_id = proposal.native_vertex_id
        target_id = proposal.target_vertex_id
        state.vertex_target_ids[native_id] = target_id
        state.vertex_stencils[native_id] = proposal.stencil
        state.metric_by_vertex[native_id] = proposal.metric
    removed = set(metadata["removed_cells"])
    for native_cell_id in removed:
        state.cell_target_ids.pop(native_cell_id)
        state.cell_blocks.pop(native_cell_id)
        ancestry = state.cell_ancestry.pop(native_cell_id)
        state.changed_source_cell_ids.update(ancestry)
    replacement_ids = metadata["replacement_native_cell_ids"]
    target_ids = metadata["replacement_target_cell_ids"]
    parent_ids = metadata["replacement_parent_ids"]
    blocks = metadata["replacement_blocks"]
    ancestries = metadata["replacement_ancestry"]
    for native_id, target_id, parent_id, block, ancestry in zip(
        replacement_ids.tolist(),
        target_ids.tolist(),
        parent_ids.tolist(),
        blocks.tolist(),
        ancestries,
        strict=True,
    ):
        relation = {
            int(source_id): EntityLineageKind.REFINED_FROM for source_id in ancestry
        }
        state.cell_target_ids[int(native_id)] = int(target_id)
        state.cell_blocks[int(native_id)] = int(block)
        state.cell_ancestry[int(native_id)] = relation
        state.history_cells.extend(
            (source_id, int(target_id), EntityLineageKind.REFINED_FROM)
            for source_id in relation
        )
        state.changed_source_cell_ids.update(relation)
    state.next_native_vertex = int(metadata["next_native_vertex"])
    state.next_native_cell = int(metadata["next_native_cell"])
    state.next_native_facet = int(metadata["next_native_facet"])
    state.next_native_segment = int(metadata["next_native_segment"])
    state.next_target_vertex = int(metadata["next_target_vertex"])
    state.next_target_cell = int(metadata["next_target_cell"])
    _refresh_native_periodic_windings(state)
    return status


def _split_metric_candidates(
    state: _NativeState, blocked: set[tuple[int, int]], /
) -> list[tuple[tuple[int, int], ...]]:
    topology = _state_topology(state)
    _, _, lengths = _metric_edge_table(state, topology)
    _, protected = _current_edge_controls(state, topology)
    cell_ids = np.asarray(state.snapshot.cell_ids, dtype=np.int64)
    eligible: dict[tuple[int, int], tuple[float, frozenset[int]]] = {}
    for edge, length in zip(topology.edge_cells, lengths.tolist(), strict=True):
        if edge in blocked or protected[edge] or length <= _UPPER:
            continue
        eligible[edge] = (
            float(length),
            frozenset(int(cell_ids[row]) for row in topology.edge_cells[edge]),
        )
    candidates = []
    for orbit in _periodic_edge_orbit_groups(state):
        if not orbit or any(edge not in eligible for edge in orbit):
            continue
        cavities = [eligible[edge][1] for edge in orbit]
        cavity = frozenset().union(*cavities)
        if sum(map(len, cavities)) != len(cavity):
            continue
        representative_edge = min(
            tuple(sorted(state.vertex_target_ids[int(vertex)] for vertex in edge))
            for edge in orbit
        )
        priority = (-min(eligible[edge][0] for edge in orbit), representative_edge)
        candidates.append((priority, orbit, cavity))
    return _disjoint_candidates(candidates)


def _try_split_batch(
    state: _NativeState,
    edge_groups: list[tuple[tuple[int, int], ...]],
    counters: dict[str, int],
    blocked: set[tuple[int, int]],
    /,
) -> int:
    """Apply disjoint split orbits; refused orbits are blocked and counted.

    A split replaces its long edge by halves and medians to the edge ring; it
    is proposed only when that strictly decreases the violation multiset
    (``_objective_decreases``) and its cells clear the determinant floor.
    """
    topology = _state_topology(state)
    points, metrics, lengths = _metric_edge_table(state, topology)
    length_by_edge = dict(zip(topology.edge_cells, lengths.tolist(), strict=True))
    constrained = _constrained_edges(state, topology)
    parameters: dict[tuple[int, int], Fraction] = {}
    representable: list[tuple[tuple[int, int], ...]] = []
    for group in edge_groups:
        values = _exact_split_parameters(
            state, topology, points, metrics, group, constrained
        )
        if values is None:
            blocked.update(group)
            state.unrepresentable_edges.update(group)
            _count_rejection(None, counters, 1)
            continue
        removed = np.asarray([length_by_edge[edge] for edge in group])
        effects = [
            _split_effects(state, topology, points, metrics, edge, value)
            for edge, value in zip(group, values, strict=True)
        ]
        added = np.concatenate([lengths for lengths, _ in effects])
        if not all(clears for _, clears in effects) or not _objective_decreases(
            removed, added, False
        ):
            blocked.update(group)
            continue
        parameters.update(zip(group, values, strict=True))
        representable.append(group)
    return _apply_split_groups(state, representable, parameters, counters, blocked)


def _split_effects(
    state: _NativeState,
    topology: _TetTopology,
    points: np.ndarray,
    metrics: np.ndarray,
    edge: tuple[int, int],
    parameter: Fraction,
    /,
) -> tuple[np.ndarray, bool]:
    """Metric lengths of the halves and ring medians a split would create, and
    whether its cells clear the determinant floor."""
    stencil = _split_stencil(
        state.vertex_stencils[edge[0]], state.vertex_stencils[edge[1]], parameter
    )
    point = np.asarray([float(value) for value in _stencil_image(state, stencil)])
    metric = _source_metric_from_stencil(
        state.source_metric,
        state.source_vertex_rows,
        stencil,
        source_metric_log=state.source_metric_log,
    )
    others = sorted(
        {
            int(vertex)
            for row in topology.edge_cells[edge]
            for vertex in topology.cell_vertex_ids[row]
        }
    )
    rows = np.asarray([topology.vertex_row[vertex] for vertex in others], dtype=np.int64)
    extended_points = np.concatenate((points[rows], point[None]), axis=0)
    extended_metrics = np.concatenate((metrics[rows], metric[None]), axis=0)
    middle = len(others)
    pairs = np.asarray([[index, middle] for index in range(middle)], dtype=np.int64)
    local = {vertex: index for index, vertex in enumerate(others)}
    created = np.asarray(
        [
            [
                middle if int(vertex) == endpoint else local[int(vertex)]
                for vertex in topology.cell_vertex_ids[row]
            ]
            for row in topology.edge_cells[edge]
            for endpoint in edge
        ],
        dtype=np.int64,
    ).reshape((-1, 4))
    return (
        metric_lengths(extended_points, extended_metrics, pairs),
        _clears_determinant_floor(extended_points[created]),
    )


def _apply_split_groups(
    state: _NativeState,
    edge_groups: list[tuple[tuple[int, int], ...]],
    parameters: dict[tuple[int, int], Fraction],
    counters: dict[str, int],
    blocked: set[tuple[int, int]],
    /,
) -> int:
    if not edge_groups:
        return 0
    try:
        status: TetMeshEditStatus | None = _apply_split_batch(
            state,
            {edge: parameters[edge] for group in edge_groups for edge in group},
        )
    except FloatingPointError:
        status = None
    if status is TetMeshEditStatus.APPLIED:
        count = sum(len(group) for group in edge_groups)
        counters["splits"] += count
        return count
    if status is not None:
        _raise_fatal_edit_status(status, "split")
    if len(edge_groups) > 1:
        middle = len(edge_groups) // 2
        return _apply_split_groups(
            state, edge_groups[:middle], parameters, counters, blocked
        ) + _apply_split_groups(
            state, edge_groups[middle:], parameters, counters, blocked
        )
    blocked.update(edge_groups[0])
    _count_rejection(status, counters, 1)
    return 0


def _split_phase(
    state: _NativeState, counters: dict[str, int], /, *, one_batch: bool = False
) -> int:
    applied = 0
    blocked: set[tuple[int, int]] = set()
    while True:
        candidates = _split_metric_candidates(state, blocked)
        if not candidates:
            return applied
        changed = _try_split_batch(state, candidates, counters, blocked)
        applied += changed
        if changed:
            if one_batch:
                return applied
            blocked.clear()
