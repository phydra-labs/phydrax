#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Edge-collapse admission, survivor positioning, and batch execution for tetra metric adaptation."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from typing import Any, assert_never, NoReturn

import numpy as np

from ..._geometry_predicates import PredicateMode
from ..._meshcore import (
    metric_collapse_positions,
    metric_lengths,
    metric_tetra_quality,
    MetricCollapseStar,
    MetricPositionVerdict,
    MetricSearchEnd,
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
    _periodic_vertex_orbit_members,
    _periodic_vertex_quotient_ids,
    _PeriodicCandidateRejected,
    _prepare_periodic_native_edit,
    _raise_fatal_edit_status,
)
from ._split import _dyadic_split_parameters
from ._state import (
    _band_violations,
    _bank_simplices,
    _boundary_edit_fields,
    _boundary_records,
    _BoundaryRecords,
    _carrier_entity,
    _carrier_simplices,
    _DETERMINANT_FLOOR,
    _disjoint_candidates,
    _edge_key,
    _face_key,
    _facet_group_map,
    _fresh_ids,
    _implicit_only_vertex,
    _LOWER,
    _NativeState,
    _refresh_native_periodic_windings,
    _source_bank,
    _state_topology,
    _TETRA_FACES,
    _tetra_key,
    _tetra_orientation,
    _TetTopology,
    _UPPER,
)


def _collapse_proposal(
    state: _NativeState,
    topology: _TetTopology,
    records: _BoundaryRecords,
    protected: dict[tuple[int, int], bool],
    edge: tuple[int, int],
    /,
) -> dict[str, Any] | None:
    """Best admissible direction to collapse one unclassified short edge.

    Interior and boundary vertices collapse alike: a boundary vertex collapses
    only into a vertex on the source facet or edge carrying it (its stencil
    support lies in that entity), retiring its constrained facets and segments
    for their images under the collapse. When collapsing in place would create
    a long edge, the survivor may also move toward the edge's metric midpoint
    (``_survivor_moves``), replacing both stars. The collapse must strictly
    decrease the termination objective (``_objective_decreases``) over the
    spokes of both endpoints.
    """
    proposals = [
        proposal
        for removed, kept in (edge, edge[::-1])
        if (
            proposal := _directed_collapse(
                state, topology, records, protected, removed, kept
            )
        )
        is not None
    ]
    if not proposals:
        return None
    return min(
        proposals,
        key=lambda row: (
            row["added_violations"],
            -int(state.vertex_target_ids[int(row["removed"])]),
        ),
    )


def _source_permits_collapse(
    state: _NativeState,
    topology: _TetTopology,
    records: _BoundaryRecords,
    removed: int,
    kept: int,
    /,
) -> bool:
    """Whether the source boundary lets ``removed`` collapse into ``kept``.

    The removed vertex is neither fixed nor protected and carries no protected
    facet or segment. A PWL boundary vertex must collapse into a vertex on its
    source facet or edge (and a constrained segment only along itself). Two
    implicit-only endpoints both belong solely to unprotected facets of the
    same bound implicit source, with no source segment: the source stratum is
    the zero set, not the old PWL facet's interpolation support. The native
    owner still certifies every replacement facet against that source's tube
    and embedding before committing.
    On a periodic lift a seam vertex is carried by its planar cell-face cap,
    so it collapses only within the cap (or along the edge two caps share);
    the orbit-locked candidate applies the same collapse to every
    lifted copy (``_collapse_metric_candidates``). The native mesh refuses a
    protected survivor; a periodic lift, whose fixed lattice contour borders
    many short interior edges, rules that out here rather than paying for a
    refused staged quotient edit (off the lift the proposal set is unchanged).
    """
    protected_vertices = np.asarray(state.snapshot.protected_vertices)
    return _collapse_admitted(
        state,
        records,
        removed,
        kept,
        removed_protected=bool(protected_vertices[topology.vertex_row[removed]]),
        kept_protected=bool(protected_vertices[topology.vertex_row[kept]]),
        kept_support=frozenset(state.vertex_stencils[kept]),
    )


def _collapse_admitted(
    state: _NativeState,
    records: _BoundaryRecords,
    removed: int,
    kept: int,
    /,
    *,
    removed_protected: bool,
    kept_protected: bool,
    kept_support: frozenset[int],
) -> bool:
    """``_source_permits_collapse`` given the endpoints' protection flags and
    the source vertex IDs of the survivor's stencil."""
    if removed in state.fixed_vertices or removed_protected:
        return False
    if state.target_mesh.periodic_topology is not None and kept_protected:
        return False
    implicit_edge = (
        bool(state.implicit_groups)
        and _implicit_only_vertex(state, records, removed)
        and _implicit_only_vertex(state, records, kept)
    )
    entity = None if implicit_edge else _carrier_entity(state, records, removed)
    if entity is not None and (len(entity) < 2 or not kept_support <= entity):
        return False
    if records.vertex_segments.get(removed) and (
        _edge_key((removed, kept)) not in records.segments
    ):
        return False
    return not any(
        records.facets[key][4] for key in records.vertex_facets.get(removed, ())
    ) and not any(
        records.segments[key][3] for key in records.vertex_segments.get(removed, ())
    )


def _moved_spokes_splittable(
    state: _NativeState,
    records: _BoundaryRecords,
    removed: int,
    kept: int,
    local_vertices: tuple[int, ...],
    move: dict[str, Any],
    local_points: np.ndarray,
    local_metrics: np.ndarray,
    spokes: np.ndarray,
    lengths: np.ndarray,
    new_facets: list[tuple[tuple[int, int, int], int, int]],
    new_segments: list[tuple[tuple[int, int], int]],
    /,
) -> bool:
    """Whether every long spoke of a moved collapse survivor keeps an exact split.

    Moving the survivor changes its point and source stencil, and with them the
    binary64 realization of every dyadic point on its spokes. A move that
    leaves a long spoke without a representable split
    (``_dyadic_split_parameters``) trades a long edge the next split batch can
    remove for one no split reaches, so the collapse must stay in place.
    ``local_points``/``local_metrics`` are the star-local arrays (row 0 the
    survivor before the move); ``spokes`` and ``lengths`` are the measured
    survivor spokes and their lengths after the moved collapse. The constrained
    support is the survivor's after the collapse: its surviving segments and
    non-implicit facets plus the images of the removed vertex's.
    """
    long_rows = np.flatnonzero(lengths > _UPPER)
    if long_rows.size == 0:
        return True
    points = local_points.copy()
    points[0] = move["point"]
    metrics = local_metrics.copy()
    metrics[0] = move["metric"]
    implicit = state.implicit_groups
    constrained = {
        key for key in records.vertex_segments.get(kept, ()) if removed not in key
    }
    constrained.update(_edge_key(segment) for segment, _ in new_segments)
    faces = [
        key
        for key in records.vertex_facets.get(kept, ())
        if removed not in key and records.facets[key][1] not in implicit
    ]
    faces.extend(
        _face_key(face) for face, group, _ in new_facets if group not in implicit
    )
    for first, second, third in faces:
        constrained.update(((first, second), (first, third), (second, third)))
    for row in long_rows.tolist():
        other_index = int(spokes[row, 1])
        other = local_vertices[other_index]
        ends = (0, other_index) if kept < other else (other_index, 0)
        stencils = [
            move["stencil"] if index == 0 else state.vertex_stencils[other]
            for index in ends
        ]
        member = (
            points[ends[0]],
            points[ends[1]],
            metrics[ends[0]],
            metrics[ends[1]],
            stencils[0],
            stencils[1],
            _edge_key((kept, other)) in constrained,
        )
        if _dyadic_split_parameters(state, [member]) is None:
            return False
    return True


def _collapse_constraint_images(
    records: _BoundaryRecords,
    removed: int,
    kept: int,
    /,
) -> (
    tuple[
        list[int],
        list[tuple[tuple[int, int, int], int, int]],
        list[int],
        list[tuple[tuple[int, int], int]],
    ]
    | None
):
    """Authorize oriented facet/segment images and refuse protected or duplicate constraints."""

    def image(vertex: int) -> int:
        return kept if vertex == removed else vertex

    # Constrained facets and segments of the removed vertex map to their images.
    removed_facets: list[int] = []
    new_facets: list[tuple[tuple[int, int, int], int, int]] = []
    for key in records.vertex_facets.get(removed, ()):
        facet_id, group, ordered, orientation, is_protected = records.facets[key]
        if is_protected:
            return None
        removed_facets.append(facet_id)
        if kept in key:
            continue
        mapped = (image(ordered[0]), image(ordered[1]), image(ordered[2]))
        if _face_key(mapped) in records.facets:
            return None
        new_facets.append((mapped, group, orientation))
    removed_segments: list[int] = []
    new_segments: list[tuple[tuple[int, int], int]] = []
    for key in records.vertex_segments.get(removed, ()):
        segment_id, group, ordered_segment, is_protected = records.segments[key]
        if is_protected:
            return None
        removed_segments.append(segment_id)
        if kept in key:
            continue
        mapped_segment = (image(ordered_segment[0]), image(ordered_segment[1]))
        if _edge_key(mapped_segment) in records.segments:
            return None
        new_segments.append((mapped_segment, group))
    return removed_facets, new_facets, removed_segments, new_segments


def _directed_collapse(
    state: _NativeState,
    topology: _TetTopology,
    records: _BoundaryRecords,
    protected: dict[tuple[int, int], bool],
    removed: int,
    kept: int,
    /,
) -> dict[str, Any] | None:
    snapshot = state.snapshot
    if not _source_permits_collapse(state, topology, records, removed, kept):
        return None
    edge = _edge_key((removed, kept))
    removed_rows = topology.vertex_cells[removed]
    kept_rows = topology.vertex_cells[kept]
    cavity_rows = tuple(sorted(set(removed_rows) | set(kept_rows)))
    cell_ids = np.asarray(snapshot.cell_ids, dtype=np.int64)
    regions = np.asarray(snapshot.tetrahedron_regions, dtype=np.int64)
    cavity_regions = {int(regions[row]) for row in cavity_rows}
    cavity_blocks = {state.cell_blocks[int(cell_ids[row])] for row in cavity_rows}
    if len(cavity_regions) != 1 or len(cavity_blocks) != 1:
        return None
    edge_link = {
        int(vertex)
        for row in topology.edge_cells[edge]
        for vertex in topology.cell_vertex_ids[row]
        if int(vertex) not in edge
    }
    removed_link = {
        int(vertex)
        for row in removed_rows
        for vertex in topology.cell_vertex_ids[row]
        if int(vertex) != removed
    }
    kept_link = {
        int(vertex)
        for row in kept_rows
        for vertex in topology.cell_vertex_ids[row]
        if int(vertex) != kept
    }
    if removed_link & kept_link != edge_link:
        return None

    def image(vertex: int) -> int:
        return kept if vertex == removed else vertex

    boundary = _collapse_constraint_images(records, removed, kept)
    if boundary is None:
        return None
    removed_facets, new_facets, removed_segments, new_segments = boundary

    vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    # Star-local arrays over both stars: row 0 is the survivor, row 1 the
    # removed vertex.
    local_vertices = (kept, removed, *sorted((removed_link | kept_link) - set(edge)))
    local_index = {vertex: index for index, vertex in enumerate(local_vertices)}
    global_rows = np.asarray(
        [topology.vertex_row[vertex] for vertex in local_vertices], dtype=np.int64
    )
    local_points = np.asarray(snapshot.points, dtype=np.float64)[global_rows]
    local_metrics = np.asarray(
        [state.metric_by_vertex[int(vertex_ids[row])] for row in global_rows.tolist()],
        dtype=np.float64,
    )
    removed_cells: list[tuple[int, int, int, int]] = []
    removed_parents: list[int] = []
    for row in removed_rows:
        old = topology.cell_vertex_ids[row]
        if kept in old:
            continue
        removed_cells.append(_tetra_key(local_index[image(int(value))] for value in old))
        removed_parents.append(int(cell_ids[row]))
    if not removed_cells:
        return None
    kept_only_rows = [
        row for row in kept_rows if removed not in topology.cell_vertex_ids[row]
    ]
    kept_cells = [
        _tetra_key(local_index[int(value)] for value in topology.cell_vertex_ids[row])
        for row in kept_only_rows
    ]
    # Termination objective over every measured edge of both stars: before,
    # the spokes of the two endpoints; after, the survivor's spokes. The set is
    # the same for both directions and every survivor position, so proposals
    # compare by their after-violations.
    before_edges = sorted(
        {
            _edge_key((center, other))
            for center, link in ((removed, removed_link), (kept, kept_link))
            for other in link
            if not protected[_edge_key((center, other))]
        }
    )
    before_lengths = metric_lengths(
        local_points,
        local_metrics,
        np.asarray(
            [[local_index[a], local_index[b]] for a, b in before_edges], dtype=np.int64
        ).reshape((-1, 2)),
    )
    after_spokes = np.asarray(
        [
            [0, local_index[other]]
            for other in local_vertices[2:]
            if not protected.get(_edge_key((kept, other)), False)
        ],
        dtype=np.int64,
    ).reshape((-1, 2))
    cavity_cells = np.asarray(
        [
            [local_index[int(value)] for value in topology.cell_vertex_ids[row]]
            for row in cavity_rows
        ],
        dtype=np.int64,
    ).reshape((-1, 4))
    star = MetricCollapseStar(
        local_points,
        local_metrics,
        after_spokes[:, 1],
        before_lengths,
        np.asarray(removed_cells, dtype=np.int64).reshape((-1, 4)),
        _DETERMINANT_FLOOR,
    )
    best = _collapse_position(star, local_points[0], local_metrics[0])
    survivor: dict[str, Any] | None = None
    if best is None or best["violations"][0]:
        # Collapsing in place creates a long edge (or is refused): move the
        # survivor to a quantized source point on its carrier that shortens
        # its longest spoke, replacing both stars. A move must keep every long
        # spoke of the moved survivor exactly splittable; otherwise the
        # collapse stays in place.
        moved_star = star._replace(
            cells=np.asarray(removed_cells + kept_cells, dtype=np.int64).reshape((-1, 4))
        )
        for move, moved in _survivor_moves(state, records, topology, kept, moved_star):
            if (
                best is None
                or (moved["violations"], -moved["quality"])
                < (best["violations"], -best["quality"])
            ) and _moved_spokes_splittable(
                state,
                records,
                removed,
                kept,
                local_vertices,
                move,
                local_points,
                local_metrics,
                after_spokes,
                moved["lengths"],
                new_facets,
                new_segments,
            ):
                best, survivor = moved, move
                if not best["violations"][0]:
                    break
    if best is None:
        return None
    before_quality = metric_tetra_quality(local_points, local_metrics, cavity_cells)
    parents = removed_parents + (
        [int(cell_ids[row]) for row in kept_only_rows] if survivor is not None else []
    )
    replaced_rows = cavity_rows if survivor is not None else tuple(removed_rows)
    oriented_native = np.asarray(local_vertices, dtype=np.int64)[best["rows"]]
    return {
        "edge": edge,
        "removed": removed,
        "kept": kept,
        "survivor": survivor,
        "removed_cell_ids": tuple(sorted(int(cell_ids[row]) for row in replaced_rows)),
        "replacement_cell_vertices": oriented_native,
        "replacement_parent_cell_ids": tuple(parents),
        "replacement_regions": np.full(
            (oriented_native.shape[0],), next(iter(cavity_regions)), dtype=np.int32
        ),
        "block": next(iter(cavity_blocks)),
        "cavity": frozenset(int(cell_ids[row]) for row in cavity_rows),
        "quality_gain": best["quality"] - float(np.min(before_quality)),
        "added_violations": best["violations"],
        "removed_facet_ids": tuple(removed_facets),
        "replacement_facets": tuple(new_facets),
        "removed_segment_ids": tuple(removed_segments),
        "replacement_segments": tuple(new_segments),
    }


def _position_evidence(
    star: MetricCollapseStar, quality: float, lengths: np.ndarray, /
) -> dict[str, Any]:
    return {
        "rows": star.cells,
        "quality": quality,
        "violations": _band_violations(lengths),
        "lengths": lengths,
    }


def _report_position(
    star: MetricCollapseStar, point: np.ndarray, lengths: np.ndarray, /
) -> NoReturn:
    """Raise the error of a survivor position the kernels give no verdict for.

    A length before the collapse or a spoke at the position was not measured,
    or a cell coordinate lies outside the exact predicate domain: the owners
    of those contracts report them, in the order the position is evaluated.
    """
    _band_violations(star.before_lengths)
    _band_violations(lengths)
    moved = np.array(star.points, dtype=np.float64)
    moved[0] = point
    _tetra_orientation(moved, star.cells, PredicateMode.EXACT)
    raise RuntimeError("A survivor position without a verdict raised no error.")


def _collapse_position(
    star: MetricCollapseStar, point: np.ndarray, metric: np.ndarray, /
) -> dict[str, Any] | None:
    """Evidence of the survivor of ``star`` at ``point``; ``None`` if not admitted.

    A position is admitted when it has no neighbor at it, strictly decreases
    the band violations of the measured edges, keeps every cell exactly
    positive above the determinant floor and gives every cell a positive
    quality (``metric_collapse_positions``).
    """
    verdicts, qualities, lengths = metric_collapse_positions(
        star, point[None, :], metric[None, :, :]
    )
    match MetricPositionVerdict(int(verdicts[0])):
        case MetricPositionVerdict.ADMITTED:
            return _position_evidence(star, float(qualities[0]), lengths[0])
        case (
            MetricPositionVerdict.COINCIDENT
            | MetricPositionVerdict.NOT_DECREASING
            | MetricPositionVerdict.NOT_ORIENTED
            | MetricPositionVerdict.NO_QUALITY
        ):
            return None
        case MetricPositionVerdict.UNMEASURED | MetricPositionVerdict.OUTSIDE_DOMAIN:
            _report_position(star, point, lengths[0])
        case _ as unreachable:
            assert_never(unreachable)


def _survivor_moves(
    state: _NativeState,
    records: _BoundaryRecords,
    topology: _TetTopology,
    kept: int,
    star: MetricCollapseStar,
    /,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Quantized source points a collapse survivor may move to, with their evidence.

    ``star`` holds the survivor, the removed vertex, then the merged link, and
    the cells of both stars after the collapse. Goals are the center of the
    smallest ball (in the endpoints' mean metric) holding the merged link,
    which minimizes the longest survivor spoke, the metric midpoint of the
    collapsed edge and the point halfway to it; each is projected onto the
    survivor's carrier and quantized to exact source carriers: an interior
    survivor moves in its source cell, a boundary survivor within its source
    facet or curve (on a declared plane when its carrier rounds). Each move
    is admitted as a position of the star (``_collapse_position``) by one
    native search, which ends at the first move that leaves no long spoke.
    Survivors that are fixed, protected or pinned at a source corner do not
    move. On a periodic lift only a survivor whose vertex orbit has a single
    lifted member moves: its star is the whole quotient star, so no deck
    partner has to follow it; a seam survivor stays in place.
    """
    row = topology.vertex_row[kept]
    snapshot = state.snapshot
    if (
        kept in state.fixed_vertices
        or bool(np.asarray(snapshot.protected_vertices)[row])
        or (
            state.target_mesh.periodic_topology is not None
            and len(_periodic_vertex_orbit_members(state)[kept]) != 1
        )
    ):
        return
    implicit_only = _implicit_only_vertex(state, records, kept)
    simplices = None if implicit_only else _carrier_simplices(state, records, kept)
    if (
        simplices is None
        and not implicit_only
        and int(np.asarray(snapshot.vertex_dimensions)[row]) != 3
    ):
        return
    if simplices is not None and not simplices:
        return
    bank = _source_bank(state)
    # The carrier simplices are coplanar (one facet) or collinear (one curve
    # or segment): the first spans their affine hull.
    entries, end = bank.source.survivor_moves(
        star, _bank_simplices(state, bank, simplices), implicit_only
    )
    referred = end in (MetricSearchEnd.UNMEASURED, MetricSearchEnd.OUTSIDE_DOMAIN)
    for index, entry in enumerate(entries):
        if referred and index == len(entries) - 1:
            _report_position(star, entry.point, entry.lengths)
        yield (
            {
                "point": entry.point,
                "metric": entry.metric,
                "stencil": {
                    bank.identifiers[source_row]: Fraction(weight, 1 << entry.bits)
                    for source_row, weight in zip(entry.rows, entry.weights, strict=True)
                },
            },
            _position_evidence(star, entry.quality, entry.lengths),
        )
    if end is MetricSearchEnd.GOAL_NOT_FINITE:
        raise FloatingPointError("A collapse survivor goal is not a finite point.")


def _cell_ancestry_banks(
    parent_native_ids: list[int], /
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(len(parent_native_ids) + 1, dtype=np.int64)
    return offsets, np.asarray(parent_native_ids, dtype=np.uint64)


def _collapse_edit(
    state: _NativeState, proposals: list[dict[str, Any]], /
) -> tuple[TetMeshEdit, dict[str, Any]]:
    if not proposals:
        raise ValueError("A collapse edit requires at least one complete cavity.")
    removed_vertices = sorted(int(row["removed"]) for row in proposals)
    removed_cells = sorted(
        {int(identifier) for row in proposals for identifier in row["removed_cell_ids"]}
    )
    replacement_records: list[tuple[int, tuple[int, int, int, int], int, int]] = []
    for proposal in proposals:
        for parent, vertices, region in zip(
            proposal["replacement_parent_cell_ids"],
            proposal["replacement_cell_vertices"],
            proposal["replacement_regions"],
            strict=True,
        ):
            replacement_records.append(
                (
                    int(parent),
                    _tetra_key(vertices),
                    int(region),
                    int(proposal["block"]),
                )
            )
    replacement_records.sort(key=lambda row: (row[0], row[1]))
    replacement_count = len(replacement_records)
    replacement_native_ids = _fresh_ids(
        state.next_native_cell, replacement_count, "native cell IDs"
    )
    replacement_target_ids = _fresh_ids(
        state.next_target_cell, replacement_count, "target cell IDs"
    )
    parent_native_ids = [row[0] for row in replacement_records]
    ancestry_offsets, ancestry_ids = _cell_ancestry_banks(parent_native_ids)
    boundary, new_facet_groups, next_facet, next_segment = _boundary_edit_fields(
        state,
        [facet for row in proposals for facet in row["removed_facet_ids"]],
        [facet for row in proposals for facet in row["replacement_facets"]],
        [segment for row in proposals for segment in row["removed_segment_ids"]],
        [segment for row in proposals for segment in row["replacement_segments"]],
    )
    facet_group_by_key = _facet_group_map(state, state.snapshot) | new_facet_groups
    replacement_facet_sources = np.full((replacement_count, 4), -1, dtype=np.int32)
    for row, record in enumerate(replacement_records):
        vertices = record[1]
        for local_face, face in enumerate(_TETRA_FACES):
            replacement_facet_sources[row, local_face] = facet_group_by_key.get(
                _face_key(vertices[index] for index in face), -1
            )
    regions = np.asarray([row[2] for row in replacement_records], dtype=np.int32)
    blocks = np.asarray([row[3] for row in replacement_records], dtype=np.int32)
    vertices = np.asarray(
        [row[1] for row in replacement_records], dtype=np.uint64
    ).reshape((-1, 4))
    # Rows sorted by removed vertex: the native request requires the pair
    # rows aligned with ``removed_vertex_ids``.
    collapse_pairs = np.asarray(
        sorted((int(row["removed"]), int(row["kept"])) for row in proposals),
        dtype=np.uint64,
    ).reshape((-1, 2))
    moved = sorted(
        (row for row in proposals if row["survivor"] is not None),
        key=lambda row: int(row["kept"]),
    )
    survivors: dict[str, Any] = {}
    if moved:
        # Moved survivors carry no source witness or ancestry (the stencil is
        # kept host-side, as for relocations) and clear any split-edge witness.
        count = len(moved)
        survivors = {
            "changed_vertex_ids": np.asarray(
                [row["kept"] for row in moved], dtype=np.uint64
            ),
            "changed_vertex_points": np.asarray(
                [row["survivor"]["point"] for row in moved], dtype=np.float64
            ).reshape((-1, 3)),
            "changed_witness_strata": np.zeros((count,), dtype=np.int8),
            "changed_witness_entities": np.full((count,), -1, dtype=np.int32),
            "changed_witness_parameters": np.zeros((count, 2), dtype=np.float64),
            "changed_witness_deviations": np.zeros((count,), dtype=np.float64),
            "changed_protection_radii": np.zeros((count,), dtype=np.float64),
            "changed_protected_vertices": np.zeros((count,), dtype=np.int8),
            "changed_edge_witness_present": np.zeros((count,), dtype=np.int8),
            "changed_edge_witness_endpoints": np.zeros((count, 2), dtype=np.uint64),
            "changed_edge_parameters": np.zeros((count,), dtype=np.float64),
        }
    edit = TetMeshEdit(
        kind=TetMeshEditKind.COLLAPSE,
        expected_generation=int(state.snapshot.generation),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
        collapse_pairs=collapse_pairs,
        removed_vertex_ids=np.asarray(removed_vertices, dtype=np.uint64),
        removed_cell_ids=np.asarray(removed_cells, dtype=np.uint64),
        replacement_cell_ancestry_offsets=ancestry_offsets,
        replacement_cell_ancestor_ids=ancestry_ids,
        replacement_cell_ids=replacement_native_ids,
        replacement_cell_vertices=vertices,
        replacement_cell_facet_sources=replacement_facet_sources,
        replacement_regions=regions,
        **boundary,
        **survivors,
    )
    return edit, {
        "proposals": proposals,
        "removed_vertices": removed_vertices,
        "removed_cells": removed_cells,
        "replacement_native_ids": replacement_native_ids,
        "replacement_target_ids": replacement_target_ids,
        "replacement_parent_ids": np.asarray(parent_native_ids, dtype=np.int64),
        "replacement_blocks": blocks,
        "replacement_regions": regions,
        "replacement_parent_ancestry": [
            dict(state.cell_ancestry[parent]) for parent in parent_native_ids
        ],
        "next_native_cell": state.next_native_cell + replacement_count,
        "next_target_cell": state.next_target_cell + replacement_count,
        "next_native_facet": next_facet,
        "next_native_segment": next_segment,
    }


def _apply_collapse_batch(
    state: _NativeState, proposals: list[dict[str, Any]], /
) -> TetMeshEditStatus:
    edit, metadata = _collapse_edit(state, proposals)
    try:
        edit, staged = _prepare_periodic_native_edit(state, edit, metadata)
    except _PeriodicCandidateRejected:
        return TetMeshEditStatus.REJECTED_TOPOLOGY
    status = state.native.apply_edit(edit)
    if status is not TetMeshEditStatus.APPLIED:
        return status
    _commit_periodic_target(state, staged)
    state.snapshot = state.native.arrays()
    source_vertex_ids = {
        int(identifier) for identifier in state.source_vertex_ids.tolist()
    }
    for proposal in metadata["proposals"]:
        removed = int(proposal["removed"])
        kept = int(proposal["kept"])
        removed_target = state.vertex_target_ids[removed]
        kept_target = state.vertex_target_ids[kept]
        # Only a removed source vertex collapses; the stencil sources of a
        # generated vertex survive it. Earlier collapses into the removed vertex
        # now continue into the survivor.
        state.history_vertex[:] = [
            (source_id, kept_target if target_id == removed_target else target_id, kind)
            for source_id, target_id, kind in state.history_vertex
        ]
        if removed_target in source_vertex_ids:
            state.history_vertex.append(
                (removed_target, kept_target, EntityLineageKind.COLLAPSED_INTO)
            )
        state.vertex_target_ids.pop(removed)
        state.vertex_stencils.pop(removed)
        state.metric_by_vertex.pop(removed)
        state.fixed_vertices.discard(removed)
        survivor = proposal["survivor"]
        if survivor is not None:
            # A moved survivor is recorded as a relocation after the collapse.
            state.vertex_stencils[kept] = survivor["stencil"]
            state.metric_by_vertex[kept] = survivor["metric"]
            state.history_vertex[:] = [
                relation
                for relation in state.history_vertex
                if relation[1] != kept_target
                or relation[2] is EntityLineageKind.COLLAPSED_INTO
            ]
            if kept_target in source_vertex_ids:
                state.history_vertex.append(
                    (kept_target, kept_target, EntityLineageKind.RELOCATED)
                )
    for native_cell_id in metadata["removed_cells"]:
        state.cell_target_ids.pop(native_cell_id)
        state.cell_blocks.pop(native_cell_id)
        state.cell_ancestry.pop(native_cell_id)
    for native_id, target_id, block, parent_ancestry in zip(
        metadata["replacement_native_ids"].tolist(),
        metadata["replacement_target_ids"].tolist(),
        metadata["replacement_blocks"].tolist(),
        metadata["replacement_parent_ancestry"],
        strict=True,
    ):
        relation = {
            int(source_id): EntityLineageKind.COARSENED_INTO
            for source_id in parent_ancestry
        }
        state.cell_target_ids[int(native_id)] = int(target_id)
        state.cell_blocks[int(native_id)] = int(block)
        state.cell_ancestry[int(native_id)] = relation
        state.history_cells.extend(
            (source_id, int(target_id), EntityLineageKind.COARSENED_INTO)
            for source_id in relation
        )
        state.changed_source_cell_ids.update(relation)
    state.next_native_cell = int(metadata["next_native_cell"])
    state.next_target_cell = int(metadata["next_target_cell"])
    state.next_native_facet = int(metadata["next_native_facet"])
    state.next_native_segment = int(metadata["next_native_segment"])
    _refresh_native_periodic_windings(state)
    return status


def _orbit_directed_collapses(
    state: _NativeState,
    topology: _TetTopology,
    records: _BoundaryRecords,
    protected: dict[tuple[int, int], bool],
    orbit: tuple[tuple[int, int], ...],
    vertex_quotient: dict[int, int],
    /,
) -> tuple[dict[str, Any], ...] | None:
    """Members of one periodic edge orbit collapsing toward one quotient vertex.

    Each member ranks its own direction over its partial star, so lifted copies
    of one seam edge may disagree. Each quotient direction is then evaluated on
    every member; among the directions every member admits, the one with the
    least worst member violation wins (ties: the larger least removed target
    ID, as ``_collapse_proposal`` breaks ties). ``None``: no common direction.
    """

    def quotient(vertex: int, /) -> int:
        return vertex_quotient[int(state.vertex_target_ids[int(vertex)])]

    best: tuple[dict[str, Any], ...] | None = None
    best_key: tuple[Any, ...] | None = None
    for removed_orbit in sorted({quotient(vertex) for vertex in orbit[0]}):
        members: list[dict[str, Any]] = []
        for edge in orbit:
            removed, kept = (
                (edge[0], edge[1])
                if quotient(edge[0]) == removed_orbit
                else (edge[1], edge[0])
            )
            proposal = _directed_collapse(
                state, topology, records, protected, removed, kept
            )
            if proposal is None:
                break
            members.append(proposal)
        else:
            key = (
                max(member["added_violations"] for member in members),
                -min(
                    int(state.vertex_target_ids[int(member["removed"])])
                    for member in members
                ),
            )
            if best_key is None or key < best_key:
                best, best_key = tuple(members), key
    return best


def _complete_collapse_orbit(
    state: _NativeState, proposals: tuple[dict[str, Any], ...], /
) -> bool:
    """Whether one orbit's collapses remove a whole quotient vertex.

    Every lifted member of the removed vertex orbit is removed (no copy of a
    removed quotient vertex survives) and every member keeps a distinct lifted
    survivor.
    """
    removed = {int(proposal["removed"]) for proposal in proposals}
    kept = {int(proposal["kept"]) for proposal in proposals}
    members = _periodic_vertex_orbit_members(state)
    return (
        len(removed) == len(kept) == len(proposals)
        and set(members[next(iter(removed))]) == removed
    )


def _collapse_metric_candidates(
    state: _NativeState,
    cache: dict[tuple[int, int], tuple[dict[str, Any] | None, frozenset[int]]],
    /,
) -> list[tuple[dict[str, Any], ...]]:
    """Disjoint collapse orbits of the current short edges.

    ``cache`` maps an edge to its proposal (``None``: none, or refused by the
    native mesh) and the cell IDs of its endpoints' stars. A proposal depends
    only on those stars (their vertices, metrics and constrained facets).
    Topology edits retire changed cells; relocation explicitly evicts entries
    intersecting a moved star even when the cell IDs themselves survive.

    On a periodic lift one candidate is one quotient edge orbit: every lifted
    member collapses toward the same quotient vertex
    (``_orbit_directed_collapses``), the removed members are the whole removed
    vertex orbit and the survivors are distinct (``_complete_collapse_orbit``),
    and member cavities are disjoint.
    """
    topology = _state_topology(state)
    for old_edge in cache.keys() - topology.edge_cells.keys():
        del cache[old_edge]
    _, _, lengths = _metric_edge_table(state, topology)
    classes, protected = _current_edge_controls(state, topology)
    records: _BoundaryRecords | None = None
    cell_ids = np.asarray(state.snapshot.cell_ids, dtype=np.int64)
    live = set(cell_ids.tolist())
    eligible: dict[tuple[int, int], tuple[dict[str, Any], float]] = {}
    # Evaluate only one overlapping cavity per batch on a nonperiodic mesh.
    # Skipped edges remain eligible on the next pass, rather than paying for
    # exact proposals that cannot be applied together with an earlier one.
    occupied: set[int] = set()
    nonperiodic = state.target_mesh.periodic_topology is None
    edge_lengths = sorted(
        zip(topology.edge_cells, lengths.tolist(), strict=True),
        key=lambda item: (item[1], item[0]),
    )
    for edge, length in edge_lengths:
        if protected[edge] or classes[edge] != 0 or length >= _LOWER:
            continue
        stars = set(topology.vertex_cells[edge[0]]) | set(topology.vertex_cells[edge[1]])
        star_ids = frozenset(int(cell_ids[row]) for row in stars)
        if nonperiodic and not occupied.isdisjoint(star_ids):
            continue
        cached = cache.get(edge)
        if cached is None or not cached[1] <= live:
            if records is None:
                records = _boundary_records(state)
            cached = (
                _collapse_proposal(state, topology, records, protected, edge),
                star_ids,
            )
            cache[edge] = cached
        if cached[0] is not None:
            eligible[edge] = (cached[0], float(length))
            if nonperiodic:
                occupied.update(star_ids)
    vertex_quotient = _periodic_vertex_quotient_ids(state)
    candidates = []
    for orbit in _periodic_edge_orbit_groups(state):
        if not orbit or any(edge not in eligible for edge in orbit):
            continue
        proposals = tuple(eligible[edge][0] for edge in orbit)
        quotient_edges = {
            frozenset(
                vertex_quotient[int(state.vertex_target_ids[int(vertex)])]
                for vertex in proposal["edge"]
            )
            for proposal in proposals
        }
        kept_orbits = {
            vertex_quotient[int(state.vertex_target_ids[int(proposal["kept"])])]
            for proposal in proposals
        }
        if len(quotient_edges) != 1:
            continue
        if nonperiodic:
            if len(kept_orbits) != 1:
                continue
        else:
            if len(next(iter(quotient_edges))) != 2:
                # Both endpoints are lifted copies of one quotient vertex.
                continue
            if len(kept_orbits) != 1:
                if records is None:
                    records = _boundary_records(state)
                directed = _orbit_directed_collapses(
                    state, topology, records, protected, orbit, vertex_quotient
                )
                if directed is None:
                    continue
                proposals = directed
            if not _complete_collapse_orbit(state, proposals):
                continue
        cavities = [proposal["cavity"] for proposal in proposals]
        cavity = frozenset().union(*cavities)
        if sum(map(len, cavities)) != len(cavity):
            continue
        representative_edge = min(
            tuple(sorted(state.vertex_target_ids[int(vertex)] for vertex in edge))
            for edge in orbit
        )
        priority = (
            min(eligible[edge][1] for edge in orbit),
            -min(proposal["quality_gain"] for proposal in proposals),
            representative_edge,
        )
        candidates.append((priority, proposals, cavity))
    return _disjoint_candidates(candidates)


def _try_collapse_batch(
    state: _NativeState,
    proposal_groups: list[tuple[dict[str, Any], ...]],
    counters: dict[str, int],
    cache: dict[tuple[int, int], tuple[dict[str, Any] | None, frozenset[int]]],
    /,
) -> int:
    proposals = [proposal for group in proposal_groups for proposal in group]
    count = len(proposals)
    status = _apply_collapse_batch(state, proposals)
    if status is TetMeshEditStatus.APPLIED:
        counters["collapses"] += count
        return count
    _raise_fatal_edit_status(status, "collapse")
    if len(proposal_groups) > 1:
        middle = len(proposal_groups) // 2
        return _try_collapse_batch(
            state, proposal_groups[:middle], counters, cache
        ) + _try_collapse_batch(state, proposal_groups[middle:], counters, cache)
    for proposal in proposal_groups[0]:
        # Refused until a star of the edge changes.
        cache[proposal["edge"]] = (None, cache[proposal["edge"]][1])
    _count_rejection(status, counters, 1)
    return 0


def _collapse_phase(
    state: _NativeState,
    counters: dict[str, int],
    /,
    *,
    cache: dict[tuple[int, int], tuple[dict[str, Any] | None, frozenset[int]]]
    | None = None,
) -> int:
    """Collapse until no short edge has an applicable objective-decreasing
    collapse; each pass applies at least one collapse (a strict objective
    decrease) or caches a refusal, so the phase terminates."""
    applied = 0
    if cache is None:
        cache = {}
    while True:
        proposals = _collapse_metric_candidates(state, cache)
        if not proposals:
            return applied
        applied += _try_collapse_batch(state, proposals, counters, cache)
