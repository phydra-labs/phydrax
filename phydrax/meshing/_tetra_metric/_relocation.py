#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Vertex-relocation geometry, candidate generation, and batch execution for tetra metric adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from math import sqrt
from typing import Any, NamedTuple, NoReturn

import numpy as np

from ..._meshcore import (
    interval_program_execute,
    metric_band_quanta,
    metric_hull_frame,
    metric_lengths,
    metric_relocation_pulls,
    metric_tetra_quality,
    MetricCarrierOrder,
    MetricRelocationCandidate,
    MetricRelocationEnd,
    MetricRelocationSearch,
    MetricRelocationStar,
    relocated_tet_mesh_arrays,
    TetMeshArrays,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
)
from .._lineage import EntityLineageKind
from ._collapse import _collapse_phase
from ._periodic_edit import (
    _commit_periodic_target,
    _count_rejection,
    _current_edge_controls,
    _metric_edge_table,
    _PeriodicCandidateRejected,
    _prepare_periodic_native_edit,
    _raise_fatal_edit_status,
)
from ._state import (
    _ALL_CARRIERS,
    _AXES,
    _band_violations,
    _bank_simplices,
    _binary64_ancestry,
    _boundary_records,
    _BoundaryRecords,
    _carrier_simplices,
    _DETERMINANT_FLOOR,
    _disjoint_candidates,
    _edge_key,
    _entity_frame,
    _EntityFrame,
    _implicit_only_vertex,
    _IMPROVEMENT,
    _locate_source_stencil,
    _LOWER,
    _NativeState,
    _refresh_native_periodic_windings,
    _RelocationCaches,
    _RelocationSearch,
    _snapshot_tables,
    _source_bank,
    _source_metric_from_stencil,
    _source_stencil_point,
    _source_tetra_inverse,
    _SourceBank,
    _SourceRecords,
    _SourceTetRecord,
    _state_edge_rows,
    _state_topology,
    _TetTopology,
    _UPPER,
)


def _source_carrier_frame(
    state: _NativeState, vertices: tuple[int, ...], /
) -> _EntityFrame:
    """Exact affine frame of an edge or face in the immutable source."""
    frame = state.source_frames.get(vertices)
    if frame is None:
        corners = tuple(
            state.source_exact_points[state.source_vertex_rows[vertex]]
            for vertex in vertices
        )
        # Only an edge or a triangle spans a frame.
        frame = _entity_frame(corners) if len(corners) in (2, 3) else (corners[0], None)
        state.source_frames[vertices] = frame
    return frame


def _source_cell_carrier(
    state: _NativeState,
    record: _SourceTetRecord,
    simplices: tuple[tuple[int, ...], ...] | None,
    /,
) -> tuple[int, ...] | None:
    """Find the selected source tetrahedron's full-dimensional carrier face."""
    if simplices is None:
        return record[1]
    if not simplices:
        return None
    simplex = simplices[0]
    origin, gradients = _source_carrier_frame(state, simplex)
    if gradients is None:
        return None
    axes = tuple(
        tuple(
            state.source_exact_points[state.source_vertex_rows[v]][k] - origin[k]
            for k in range(3)
        )
        for v in simplex[1:]
    )
    members = []
    for vertex in record[1]:
        point = state.source_exact_points[state.source_vertex_rows[vertex]]
        offset = tuple(point[k] - origin[k] for k in range(3))
        weights = tuple(
            sum((g[k] * offset[k] for k in range(3)), Fraction(0)) for g in gradients
        )
        if all(
            offset[k]
            == sum((weights[j] * axes[j][k] for j in range(len(axes))), Fraction(0))
            for k in range(3)
        ):
            members.append(vertex)
    return tuple(sorted(members)) if len(members) == len(simplex) else None


def _source_carriers(
    state: _NativeState,
    simplices: tuple[tuple[int, ...], ...] | None,
    target: np.ndarray,
    current: np.ndarray,
    order: MetricCarrierOrder,
    limit: int,
    cell: int | None,
    /,
) -> tuple[tuple[dict[int, Fraction], np.ndarray], ...]:
    bank = _source_bank(state)
    return tuple(
        (
            {
                bank.identifiers[row]: Fraction(weight, 1 << carrier.bits)
                for row, weight in zip(carrier.rows, carrier.weights, strict=True)
            },
            carrier.point,
        )
        for carrier in bank.source.carriers(
            target,
            current,
            _bank_simplices(state, bank, simplices),
            order,
            limit,
            cell=None if cell is None else bank.cells[cell],
        )
    )


def _quantized_relocation_candidates(
    state: _NativeState,
    simplices: tuple[tuple[int, ...], ...] | None,
    target: np.ndarray,
    current: np.ndarray,
    /,
    *,
    fine_first: bool = False,
    coarse_and_fine: bool = False,
    limit: int = _ALL_CARRIERS,
    cell: int | None = None,
) -> tuple[tuple[dict[int, Fraction], np.ndarray], ...]:
    """Exact dyadic source carriers for one relocation target, at most ``limit``.

    Each carrier is closer to the target than the current point. Boundary
    images retain the exact or declared-plane admission required by the
    native source complex. The target is rounded at each dyadic resolution
    through 53 bits, in fine-to-coarse or coarse-to-fine order.
    With ``coarse_and_fine``, the first two results are the coarsest and
    finest admissible carriers, sharing the same exact source location.
    An interior target is located in the first source cell that holds it, or
    in source cell ``cell`` alone.

    Each support weight is rounded to the grid ``2**-bits`` through its
    partial sums (half to even, monotone, the last exactly one), so the
    quantized weights are nonnegative, sum to one and are binary64 values;
    the point stays in the entity spanned by the support. The rounding and
    the image ``sum_i w_i X_i`` are evaluated in integers over the exact
    source points by the native source (``MetricSource.carriers``), so
    stencils, carriers and admissions are exact.
    """
    if coarse_and_fine:
        order = MetricCarrierOrder.COARSE_THEN_FINE
    elif fine_first:
        order = MetricCarrierOrder.FINE_FIRST
    else:
        order = MetricCarrierOrder.COARSE_FIRST
    return _source_carriers(state, simplices, target, current, order, limit, cell)


def _quantized_relocation(
    state: _NativeState,
    simplices: tuple[tuple[int, ...], ...] | None,
    target: np.ndarray,
    current: np.ndarray,
    /,
) -> tuple[dict[int, Fraction], np.ndarray] | None:
    """Return the coarsest admissible exact source carrier, if one exists."""
    found = _source_carriers(
        state, simplices, target, current, MetricCarrierOrder.COARSE_FIRST, 1, None
    )
    return found[0] if found else None


def _implicit_tangent_pulls(
    state: _NativeState, point: np.ndarray, pulls: np.ndarray, /
) -> np.ndarray:
    """Propose current-level tangents; native admission still owns fidelity."""
    implicit = state.snapshot.implicit_source
    if implicit is None:
        raise RuntimeError("Implicit relocation requires its bound source program.")
    program = implicit.source.gradient
    lower = program.workspace_lower.copy()
    upper = program.workspace_upper.copy()
    lower[:3] = point
    upper[:3] = point
    interval_program_execute(
        program.instructions, program.indices, program.parameters, lower, upper
    )
    if not np.all(lower[program.guards] >= 0.0):
        return pulls[:0]
    gradient_lower = lower[program.outputs]
    gradient_upper = upper[program.outputs]
    if not (
        np.all(np.isfinite(gradient_lower))
        and np.all(np.isfinite(gradient_upper))
        and np.all(gradient_lower <= gradient_upper)
    ):
        return pulls[:0]
    scale = max(
        float(np.max(np.abs(gradient_lower))),
        float(np.max(np.abs(gradient_upper))),
    )
    if scale == 0.0:
        return pulls[:0]
    # Scaling before the midpoint avoids overflow and preserves tiny gradients.
    normal = 0.5 * (gradient_lower / scale) + 0.5 * (gradient_upper / scale)
    # Three-term sums in coordinate order: each a binary64 value of its own.
    norm_squared = float(
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
    )
    if norm_squared == 0.0:
        return pulls[:0]
    along = pulls[:, 0] * normal[0] + pulls[:, 1] * normal[1] + pulls[:, 2] * normal[2]
    return pulls - (along / norm_squared)[:, None] * normal


class _RelocationStar(NamedTuple):
    rows: np.ndarray
    cell_ids: tuple[int, ...]
    neighbors: tuple[int, ...]
    local_rows: np.ndarray
    local_cells: np.ndarray
    spokes: np.ndarray


class _RelocationPreparation(NamedTuple):
    topology: _TetTopology
    points: np.ndarray
    metrics: np.ndarray
    lengths: np.ndarray
    qualities: np.ndarray
    classes: dict[tuple[int, int], int]
    protected: dict[tuple[int, int], bool]
    records: _BoundaryRecords
    edge_rows: np.ndarray
    incident_edges: dict[int, tuple[int, ...]]
    stars: dict[int, _RelocationStar]
    # Filled by ``_relocation_proposals`` and kept while this geometry stands:
    # a round whose candidates are all refused changes neither. ``orders``
    # holds the searched vertices by target ID for ``active_only`` false and
    # true; ``star_cells`` the star cell IDs of a vertex (incidence only).
    orders: dict[bool, tuple[int, ...]]
    star_cells: dict[int, frozenset[int]]


def _prepare_relocation_geometry(
    state: _NativeState,
    /,
    *,
    previous: tuple[TetMeshArrays, _RelocationPreparation] | None = None,
    moved_vertices: frozenset[int] | None = None,
) -> _RelocationPreparation:
    snapshot = state.snapshot
    # Pure relocation normally preserves all incidence rows. Check the actual
    # snapshot banks before reusing them; a changed native representation takes
    # the ordinary complete rebuild, including for periodic edits.
    same_incidence = previous is not None and all(
        np.array_equal(getattr(snapshot, name), getattr(previous[0], name))
        for name in ("vertex_ids", "cell_ids", "tetrahedra", "faces", "segments")
    )
    stars: dict[int, _RelocationStar]
    star_cells: dict[int, frozenset[int]]
    if same_incidence and previous is not None:
        topology = previous[1].topology
        edge_rows = previous[1].edge_rows
        incident_edges = previous[1].incident_edges
        stars = previous[1].stars
        star_cells = previous[1].star_cells
        # Equal incidence banks give an equal topology: share it with every
        # phase that reads this snapshot.
        tables = _snapshot_tables(state)
        if tables.topology is None:
            tables.topology = topology
            tables.edge_rows = edge_rows
    else:
        topology = _state_topology(state)
        edge_rows = _state_edge_rows(state)
        stars = {}
        star_cells = {}
        incident_lists: dict[int, list[int]] = defaultdict(list)
        for index, (first, second) in enumerate(topology.edge_cells):
            incident_lists[first].append(index)
            incident_lists[second].append(index)
        incident_edges = {
            vertex: tuple(indices) for vertex, indices in incident_lists.items()
        }
    points = np.asarray(snapshot.points, dtype=np.float64)
    can_update = (
        same_incidence
        and previous is not None
        and moved_vertices is not None
        and state.target_mesh.periodic_topology is None
    )
    if can_update and previous is not None and moved_vertices is not None:
        moved_rows = np.asarray(
            [topology.vertex_row[vertex] for vertex in moved_vertices], dtype=np.int64
        )
        unchanged_rows = np.ones(len(points), dtype=np.bool_)
        unchanged_rows[moved_rows] = False
        can_update = np.array_equal(
            points[unchanged_rows], previous[1].points[unchanged_rows]
        )
    if can_update and previous is not None and moved_vertices is not None:
        metrics = previous[1].metrics.copy()
        for vertex in moved_vertices:
            metrics[topology.vertex_row[vertex]] = state.metric_by_vertex[vertex]
        changed_edges = np.asarray(
            sorted(
                {index for vertex in moved_vertices for index in incident_edges[vertex]}
            ),
            dtype=np.int64,
        )
        lengths = previous[1].lengths.copy()
        lengths[changed_edges] = metric_lengths(points, metrics, edge_rows[changed_edges])
        metrics.setflags(write=False)
        lengths.setflags(write=False)
        tables = _snapshot_tables(state)
        if topology is tables.topology and tables.metric_table is None:
            # Row-independent lengths: the updated table equals a rebuild.
            tables.metric_table = (points, metrics, lengths)
    else:
        points, metrics, lengths = _metric_edge_table(state, topology)
    cells = np.asarray(snapshot.tetrahedra, dtype=np.int64)
    if can_update and previous is not None and moved_vertices is not None:
        changed_cells = np.asarray(
            sorted(
                {
                    cell
                    for vertex in moved_vertices
                    for cell in topology.vertex_cells[vertex]
                }
            ),
            dtype=np.int64,
        )
        qualities = previous[1].qualities.copy()
        qualities[changed_cells] = metric_tetra_quality(
            points, metrics, cells[changed_cells]
        )
    else:
        qualities = metric_tetra_quality(points, metrics, cells)
    qualities.setflags(write=False)
    if (
        same_incidence
        and previous is not None
        and all(
            np.array_equal(getattr(snapshot, name), getattr(previous[0], name))
            for name in ("segment_sources", "protected_segments")
        )
    ):
        classes, protected = previous[1].classes, previous[1].protected
    else:
        classes, protected = _current_edge_controls(state, topology)
    if (
        same_incidence
        and previous is not None
        and all(
            np.array_equal(getattr(snapshot, name), getattr(previous[0], name))
            for name in (
                "facet_ids",
                "face_sources",
                "facet_orientations",
                "protected_facets",
                "segment_ids",
                "segment_sources",
                "protected_segments",
            )
        )
    ):
        records = previous[1].records
    else:
        records = _boundary_records(state)
    return _RelocationPreparation(
        topology,
        points,
        metrics,
        lengths,
        qualities,
        classes,
        protected,
        records,
        edge_rows,
        incident_edges,
        stars,
        {},
        star_cells,
    )


def _band_violation_rows(lengths: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """``_band_violations`` of each row of ``(g, m)`` lengths.

    Each row's long (short) quanta are the same elementwise values, sorted
    descending and padded with zeros to ``m``. Violations are at least one
    quantum, so the lexicographic order of padded rows is the max-first tuple
    order (a proper prefix is smaller). A zero or infinite length has an
    infinite count.
    """
    above, below = metric_band_quanta(lengths)
    return -np.sort(-above, axis=1), -np.sort(-below, axis=1)


def _report_relocation_candidate(
    state: _NativeState,
    bank: _SourceBank,
    candidate: MetricRelocationCandidate,
    measured: np.ndarray,
    end: MetricRelocationEnd,
    /,
) -> NoReturn:
    """Raise the error of a goal or carrier the native search could not decide.

    The owners of the two conditions raise: the band violations for a spoke
    without a finite length, the source tensor for a stencil without one.
    """
    if end is MetricRelocationEnd.NO_TENSOR:
        _source_metric_from_stencil(
            state.source_metric,
            state.source_vertex_rows,
            {
                bank.identifiers[row]: Fraction(weight, 1 << candidate.bits)
                for row, weight in zip(candidate.rows, candidate.weights, strict=True)
            },
            source_metric_log=state.source_metric_log,
        )
    else:
        _band_violations(candidate.lengths[measured])
    raise RuntimeError("A relocation candidate without a verdict raised no error.")


def _admit_relocation_star_shape(
    state: _NativeState,
    prepared: _RelocationPreparation,
    snapshot: TetMeshArrays,
    vertex: int,
    periodic: bool,
    current_cell_ids: np.ndarray,
    /,
) -> (
    tuple[
        int,
        bool,
        tuple[tuple[int, ...], ...] | None,
        np.ndarray,
        tuple[int, ...],
        set[int],
        set[int],
        tuple[int, ...],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Admit one source carrier and one homogeneous target star before rebuilding cached incidence."""
    topology, records = prepared.topology, prepared.records
    dimensions = snapshot.vertex_dimensions
    protected_vertices = snapshot.protected_vertices
    cells = snapshot.tetrahedra
    regions = snapshot.tetrahedron_regions
    row = topology.vertex_row[vertex]
    if vertex in state.fixed_vertices or protected_vertices[row]:
        return None
    implicit_only = _implicit_only_vertex(state, records, vertex)
    simplices = None if implicit_only else _carrier_simplices(state, records, vertex)
    if (periodic or (simplices is None and not implicit_only)) and dimensions[row] != 3:
        return None
    if simplices is not None and (periodic or not simplices):
        return None
    star = topology.vertex_cells[vertex]
    if not star:
        return None
    star_shape = prepared.stars.get(vertex)
    if star_shape is None:
        star_rows = np.asarray(star, dtype=np.int64)
        star_ids = tuple(int(current_cell_ids[cell]) for cell in star)
    else:
        star_rows, star_ids = star_shape.rows, star_shape.cell_ids
    star_blocks = {state.cell_blocks[cell_id] for cell_id in star_ids}
    star_regions = {int(regions[cell]) for cell in star}
    if len(star_blocks) != 1 or len(star_regions) != 1:
        return None
    if star_shape is None:
        neighbors = tuple(
            sorted(
                {
                    int(other)
                    for cell in star
                    for other in topology.cell_vertex_ids[cell]
                    if int(other) != vertex
                }
            )
        )
        # Star-local arrays: row 0 is the moving vertex.
        local_rows = np.asarray(
            [row, *(topology.vertex_row[neighbor] for neighbor in neighbors)],
            dtype=np.int64,
        )
        local_index = {
            int(global_row): index for index, global_row in enumerate(local_rows)
        }
        local_cells = np.asarray(
            [[local_index[int(value)] for value in cell] for cell in cells[star_rows]],
            dtype=np.int64,
        ).reshape((-1, 4))
        spokes = np.column_stack(
            (
                np.zeros((len(neighbors),), dtype=np.int64),
                np.arange(1, len(neighbors) + 1, dtype=np.int64),
            )
        )
        star_shape = _RelocationStar(
            star_rows, star_ids, neighbors, local_rows, local_cells, spokes
        )
        prepared.stars[vertex] = star_shape
    else:
        neighbors = star_shape.neighbors
        local_rows, local_cells, spokes = (
            star_shape.local_rows,
            star_shape.local_cells,
            star_shape.spokes,
        )
    return (
        row,
        implicit_only,
        simplices,
        star_rows,
        star_ids,
        star_blocks,
        star_regions,
        neighbors,
        local_rows,
        local_cells,
        spokes,
    )


def _varying_relocation_metric_jacobian(
    state: _NativeState,
    deep: bool,
    outside: np.ndarray,
    constant_metric: bool,
    local_points: np.ndarray,
    local_metrics: np.ndarray,
    spokes: np.ndarray,
    lengths: np.ndarray,
    basis: np.ndarray,
    points: np.ndarray,
    row: int,
    simplices: tuple[tuple[int, ...], ...] | None,
    /,
) -> np.ndarray | None:
    """Estimate varying-metric pull directions from quantized carriers without claiming acceptance."""
    jacobian = None
    if deep and np.any(outside) and not constant_metric:
        # A varying tensor changes with the vertex. Finite differences
        # along the carrier's basis propose directions only; exact ancestry
        # and the full objective below still decide whether a move is
        # admissible.
        scale = max(float(np.max(np.abs(local_points))), 1.0)
        step = sqrt(np.finfo(np.float64).eps) * scale
        carriers: list[np.ndarray] = []
        trial_metrics: list[np.ndarray] = []
        displacements: list[float] = []
        for direction in basis:
            found = False
            for sign in (1.0, -1.0):
                trial = points[row] + sign * step * direction
                located = _quantized_relocation(state, simplices, trial, points[row])
                if located is None:
                    continue
                trial_stencil, carrier = located
                moved = carrier - points[row]
                displacement = float(
                    moved[0] * direction[0]
                    + moved[1] * direction[1]
                    + moved[2] * direction[2]
                )
                if displacement == 0.0:
                    continue
                trial_metric = _source_metric_from_stencil(
                    state.source_metric,
                    state.source_vertex_rows,
                    trial_stencil,
                    source_metric_log=state.source_metric_log,
                )
                carriers.append(carrier)
                trial_metrics.append(trial_metric)
                displacements.append(displacement)
                found = True
                break
            if not found:
                return None
        if carriers:
            direction_count = len(carriers)
            spoke_count = spokes.shape[0]
            base_count = local_points.shape[0]
            batched_points = np.concatenate(
                (local_points, np.stack(carriers, axis=0)), axis=0
            )
            batched_metrics = np.concatenate(
                (local_metrics, np.stack(trial_metrics, axis=0)), axis=0
            )
            trial_rows = np.repeat(
                base_count + np.arange(direction_count, dtype=np.int64), spoke_count
            )
            batched_edges = np.tile(spokes, (direction_count, 1))
            batched_edges[:, 0] = np.where(
                batched_edges[:, 0] == 0, trial_rows, batched_edges[:, 0]
            )
            batched_edges[:, 1] = np.where(
                batched_edges[:, 1] == 0, trial_rows, batched_edges[:, 1]
            )
            trial_lengths = metric_lengths(
                batched_points, batched_metrics, batched_edges
            ).reshape((direction_count, spoke_count))
            jacobian = (trial_lengths - lengths[None, :]) / np.asarray(
                displacements, dtype=np.float64
            )[:, None]
    return jacobian


def _iter_verified_relocation_candidates(
    state: _NativeState,
    search: MetricRelocationSearch,
    bank: _SourceBank,
    measured: np.ndarray,
    periodic_star: tuple[np.ndarray, np.ndarray, dict[int, int]] | None,
    local_points: np.ndarray,
    local_cells: np.ndarray,
    vertex: int,
    star_ids: tuple[int, ...],
    neighbors: tuple[int, ...],
    before_quality: float,
    lengths: np.ndarray,
    star_blocks: set[int],
    star_regions: set[int],
    /,
) -> Iterator[dict[str, Any]]:
    """Resume the native candidate groups and bind the exact periodic current-carrier stencil."""
    # The current periodic star is fixed for this search. Build its
    # exact locator only if a carrier reaches this admission, then
    # retain it across subsequent carriers and generator resumptions.
    star_records: _SourceRecords | None = None
    while True:
        group, end = search.next()
        if end is MetricRelocationEnd.EXHAUSTED:
            return
        if end is not MetricRelocationEnd.GROUP:
            _report_relocation_candidate(state, bank, group[0], measured, end)
        admitted: list[tuple[Any, dict[str, Any]]] = []
        for candidate in group:
            carrier = candidate.point
            stencil = {
                bank.identifiers[row]: Fraction(weight, 1 << candidate.bits)
                for row, weight in zip(candidate.rows, candidate.weights, strict=True)
            }
            after_band = _band_violations(candidate.lengths[measured])
            after_quality = candidate.quality
            current_stencil = None
            if periodic_star is not None:
                # A host step of the sequence: the native candidates
                # of a periodic star are filtered here.
                if star_records is None:
                    star_records = _source_tetra_inverse(
                        local_points,
                        local_cells,
                        periodic_star[0],
                        periodic_star[1],
                    )
                current_stencil = _current_star_stencil(
                    local_points,
                    local_cells,
                    *periodic_star,
                    carrier,
                    star_records=star_records,
                )
                if current_stencil is None:
                    continue
            proposal = {
                "vertex": int(vertex),
                "point": carrier,
                "metric": candidate.metric,
                "stencil": stencil,
                "current_stencil": current_stencil,
                "star_cell_ids": star_ids,
                "star_vertices": frozenset((vertex, *neighbors)),
                "cavity": frozenset(star_ids),
                "gain": after_quality - before_quality,
                "badness": float(np.max(np.maximum(lengths, 1.0 / lengths))),
                "block": next(iter(star_blocks)),
                "region": next(iter(star_regions)),
            }
            admitted.append(((after_band, -after_quality), proposal))
        # At most the finite binary64 dyadic resolutions for one goal.
        # Stable sorting preserves the previous first-best proposal.
        for _, proposal in sorted(admitted, key=lambda item: item[0]):
            yield proposal


def _search_single_relocation_star(
    state: _NativeState,
    snapshot: TetMeshArrays,
    prepared: _RelocationPreparation,
    vertex: int,
    periodic: bool,
    current_cell_ids: np.ndarray,
    constant_metric: bool,
    /,
    *,
    deep: bool,
    refine: bool,
    band_only: bool,
) -> _RelocationSearch | None:
    """Bind one admitted and unchanged star to its resumable native search lease."""
    shape = _admit_relocation_star_shape(
        state, prepared, snapshot, vertex, periodic, current_cell_ids
    )
    if shape is None:
        return None
    (
        row,
        implicit_only,
        simplices,
        star_rows,
        star_ids,
        star_blocks,
        star_regions,
        neighbors,
        local_rows,
        local_cells,
        spokes,
    ) = shape
    points, metrics, edge_lengths = prepared.points, prepared.metrics, prepared.lengths
    protected_edges = prepared.protected
    source_coordinates = state.source_points
    local_points = points[local_rows]
    local_metrics = metrics[local_rows]
    local_constant = constant_metric and bool(np.all(local_metrics == local_metrics[0]))
    periodic_star = (
        (
            np.asarray((vertex, *neighbors), dtype=np.int64),
            np.asarray(star_ids, dtype=np.int64),
            {identifier: index for index, identifier in enumerate((vertex, *neighbors))},
        )
        if periodic
        else None
    )
    measured = np.asarray(
        [not protected_edges[_edge_key((vertex, other))] for other in neighbors],
        dtype=np.bool_,
    )
    # Incidence follows lexicographic edge order, so its opposite endpoints
    # have the same order as ``neighbors``. Equal endpoint tensors make
    # the metric length independent of the edge's orientation.
    lengths = (
        np.take(edge_lengths, prepared.incident_edges[vertex])
        if local_constant
        else metric_lengths(local_points, local_metrics, spokes)
    )
    # Raises for a measured spoke without a finite length, before a search
    # is made of the star.
    _band_violations(lengths[measured])
    outside = measured & ((lengths < _LOWER) | (lengths > _UPPER))
    before = prepared.qualities[star_rows]
    # The carrier simplices are coplanar (one facet) or collinear (one
    # curve or segment): the first spans their affine hull.
    corners = projection = None
    basis = _AXES
    if simplices is not None:
        simplex = simplices[0]
        frame = state.source_projections.get(simplex)
        if frame is None:
            corners = source_coordinates[[state.source_vertex_rows[v] for v in simplex]]
            basis, projection = metric_hull_frame(corners)
            for array in (corners, projection, basis):
                array.setflags(write=False)
            frame = corners, projection, basis
            state.source_projections[simplex] = frame
        corners, projection, basis = frame
    jacobian = _varying_relocation_metric_jacobian(
        state,
        deep,
        outside,
        constant_metric,
        local_points,
        local_metrics,
        spokes,
        lengths,
        basis,
        points,
        row,
        simplices,
    )
    # Spring forces of the offending spokes and their mean (a mean spring
    # can cancel at a non-unit equilibrium; the individual spokes still
    # give descent directions), the coherent step and gradients of the
    # measured lengths when the tensor varies, and for a deep search the
    # tangents along the band constraints in the carrier's hull. They
    # propose only: acceptance checks the entire star.
    pulls = metric_relocation_pulls(
        local_points,
        local_metrics[0],
        lengths,
        measured,
        deep=deep,
        interior=corners is None,
        basis=basis,
        projector=projection,
        jacobian=jacobian,
    )
    if implicit_only and not periodic:
        tangent_pulls = _implicit_tangent_pulls(state, local_points[0], pulls)
        if tangent_pulls.shape[0]:
            # Retain every existing direction before this additional family.
            # Quantization may leave the tangent plane; source-hull and
            # native zero-set checks remain unchanged.
            pulls = np.concatenate((pulls, tangent_pulls), axis=0)

    # The candidate chain (goals, their screen, exact carriers, tensors
    # and evaluation) is one native sequence on the star-local arrays
    # above; the star, source carrier and metric field are fixed until
    # the caller evicts this search.
    before_quality = float(np.min(before))
    bank = _source_bank(state)
    search = bank.source.relocation_search(
        MetricRelocationStar(
            local_points,
            local_metrics,
            measured,
            lengths,
            before_quality,
            local_cells,
            _DETERMINANT_FLOOR,
            _IMPROVEMENT,
        ),
        pulls,
        None if corners is None or projection is None else (corners[0], projection),
        _bank_simplices(state, bank, simplices),
        deep=deep,
        refine=refine,
        band_only=band_only,
        constant_field=constant_metric,
    )
    return _RelocationSearch(
        _iter_verified_relocation_candidates(
            state,
            search,
            bank,
            measured,
            periodic_star,
            local_points,
            local_cells,
            vertex,
            star_ids,
            neighbors,
            before_quality,
            lengths,
            star_blocks,
            star_regions,
        )
    )


def _relocation_proposals(
    state: _NativeState,
    cache: dict[int, _RelocationSearch | None],
    /,
    *,
    deep: bool = False,
    refine: bool = False,
    active_only: bool = False,
    band_only: bool = False,
    prepared: _RelocationPreparation | None = None,
) -> list[tuple[dict[str, Any], ...]]:
    """Objective-decreasing vertex moves to quantized source points.

    A vertex is pulled toward unit metric length along its edges, both by the
    mean spring force and by each out-of-band spoke. Dyadic backtracking
    continues until the binary64 goal no longer differs from the current
    carrier; each goal is quantized by ``_quantized_relocation``. Interior
    vertices move in their source cell,
    boundary vertices within the source triangle or edge carrying them (pinned
    at source corners); a periodic lift moves interior vertices only. A move is
    proposed when its star stays positively oriented above the determinant
    floor (``_floor_oriented``) and strictly decreases the termination
    objective. ``cache`` retains the finite search on each unchanged star:
    native refusal consumes a proposal, not all remaining source candidates.
    The caller evicts searches on the closed stars of moved vertices.
    Preparation remains grouped to preserve its floating-point operation and
    goal order; resumable quantization is isolated in a star-local continuation.
    """
    snapshot = state.snapshot
    if prepared is None:
        prepared = _prepare_relocation_geometry(state)
    topology = prepared.topology
    edge_lengths, protected_edges = prepared.lengths, prepared.protected
    order = prepared.orders.get(active_only)
    if order is None:
        violating_vertices = (
            {
                vertex
                for edge, length in zip(topology.edge_cells, edge_lengths, strict=True)
                if not protected_edges[edge] and (length < _LOWER or length > _UPPER)
                for vertex in edge
            }
            if active_only
            else None
        )
        order = tuple(
            sorted(
                topology.vertex_cells
                if violating_vertices is None
                else violating_vertices,
                key=lambda value: state.vertex_target_ids[value],
            )
        )
        prepared.orders[active_only] = order
    periodic = state.target_mesh.periodic_topology is not None
    current_cell_ids = np.asarray(snapshot.cell_ids, dtype=np.int64)
    constant_metric = bool(np.all(state.source_metric == state.source_metric[0]))

    candidates: list[dict[str, Any]] = []
    occupied_cells: set[int] = set()
    for vertex in order:
        # A deep search can be costly; don't construct another proposal whose
        # star cannot be batched with one already found. Deferred stars are
        # searched again after the accepted batch, not treated as refusals.
        if deep and not periodic:
            star_ids = prepared.star_cells.get(vertex)
            if star_ids is None:
                star_ids = frozenset(
                    int(current_cell_ids[row]) for row in topology.vertex_cells[vertex]
                )
                prepared.star_cells[vertex] = star_ids
            if not occupied_cells.isdisjoint(star_ids):
                continue
        if vertex not in cache:
            cache[vertex] = _search_single_relocation_star(
                state,
                snapshot,
                prepared,
                vertex,
                periodic,
                current_cell_ids,
                constant_metric,
                deep=deep,
                refine=refine,
                band_only=band_only,
            )
        search = cache[vertex]
        if search is None:
            continue
        if search.proposal is None:
            search.proposal = next(search.candidates, None)
            if search.proposal is None:
                cache[vertex] = None
                continue
        proposal = search.proposal
        if proposal is not None:
            candidates.append(proposal)
            if deep and not periodic:
                occupied_cells.update(star_ids)
    if not periodic:
        grouped = [(candidate,) for candidate in candidates]
    else:
        by_vertex = {int(candidate["vertex"]): candidate for candidate in candidates}
        grouped = []
        from . import (
            _periodic_vertex_orbit_groups as periodic_vertex_orbit_groups,
        )

        for vertices in periodic_vertex_orbit_groups(state):
            if not vertices or any(vertex not in by_vertex for vertex in vertices):
                continue
            members = tuple(by_vertex[vertex] for vertex in vertices)
            cavities = [proposal["cavity"] for proposal in members]
            cavity = frozenset().union(*cavities)
            if sum(map(len, cavities)) != len(cavity):
                continue
            grouped.append(members)
    return sorted(
        grouped,
        key=lambda members: (
            -min(float(proposal["badness"]) for proposal in members),
            -min(float(proposal["gain"]) for proposal in members),
            tuple(
                int(state.vertex_target_ids[proposal["vertex"]]) for proposal in members
            ),
        ),
    )


def _current_star_stencil(
    points: np.ndarray,
    star_cells: np.ndarray,
    vertex_ids: np.ndarray,
    star_cell_ids: np.ndarray,
    vertex_rows: dict[int, int],
    carrier: np.ndarray,
    /,
    *,
    star_records: _SourceRecords | None = None,
) -> dict[int, Fraction] | None:
    """Binary64 barycentric stencil of a carrier in the current star that
    reproduces it exactly, else ``None``.

    Precomputed records must describe these same points, cells, and identities.
    """
    if star_records is None:
        star_records = _source_tetra_inverse(
            points, star_cells, vertex_ids, star_cell_ids
        )
    located = _locate_source_stencil(carrier, star_records)
    if located is None:
        return None
    _, stencil = located
    try:
        _binary64_ancestry(stencil)
        realized = _source_stencil_point(points, vertex_rows, stencil)
    except FloatingPointError:
        return None
    return stencil if np.array_equal(realized, carrier) else None


def _relocation_edit(
    state: _NativeState, proposals: Sequence[Mapping[str, Any]], /
) -> TetMeshEdit:
    ordered = sorted(proposals, key=lambda row: state.vertex_target_ids[row["vertex"]])
    star_ids = sorted(
        {int(cell_id) for proposal in ordered for cell_id in proposal["star_cell_ids"]}
    )
    return TetMeshEdit(
        kind=TetMeshEditKind.RELOCATE,
        expected_generation=int(state.snapshot.generation),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
        removed_cell_ids=np.asarray(star_ids, dtype=np.uint64),
        changed_vertex_ids=np.asarray(
            [proposal["vertex"] for proposal in ordered], dtype=np.uint64
        ),
        changed_vertex_points=np.asarray(
            [proposal["point"] for proposal in ordered], dtype=np.float64
        ),
        changed_witness_strata=np.zeros((len(ordered),), dtype=np.int8),
        changed_witness_entities=np.full((len(ordered),), -1, dtype=np.int32),
        changed_witness_parameters=np.zeros((len(ordered), 2), dtype=np.float64),
        changed_witness_deviations=np.zeros((len(ordered),), dtype=np.float64),
        changed_protection_radii=np.zeros((len(ordered),), dtype=np.float64),
        changed_protected_vertices=np.zeros((len(ordered),), dtype=np.int8),
        # A moved vertex no longer lies at its split-edge parameter: clear it
        # explicitly (the omitted witness would be inherited and refused).
        changed_edge_witness_present=np.zeros((len(ordered),), dtype=np.int8),
        changed_edge_witness_endpoints=np.zeros((len(ordered), 2), dtype=np.uint64),
        changed_edge_parameters=np.zeros((len(ordered),), dtype=np.float64),
    )


def _apply_relocation_in_place(
    state: _NativeState, proposals: Sequence[Mapping[str, Any]], /
) -> TetMeshEditStatus | None:
    """Apply the edit of ``_relocation_edit`` in place and update the snapshot.

    ``None`` means the native mesh does not decide the relocation in place;
    nothing changed and the staged edit decides it.
    """
    ordered = sorted(proposals, key=lambda row: state.vertex_target_ids[row["vertex"]])
    vertex_ids = np.asarray([proposal["vertex"] for proposal in ordered], dtype=np.uint64)
    points = np.asarray([proposal["point"] for proposal in ordered], dtype=np.float64)
    star_ids = sorted(
        {int(cell_id) for proposal in ordered for cell_id in proposal["star_cell_ids"]}
    )
    status = state.native.apply_relocation(
        int(state.snapshot.generation),
        vertex_ids,
        points,
        np.asarray(star_ids, dtype=np.uint64),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
    )
    if status is TetMeshEditStatus.APPLIED:
        vertex_row = _state_topology(state).vertex_row
        state.snapshot = relocated_tet_mesh_arrays(
            state.snapshot,
            vertex_ids,
            np.asarray(
                [vertex_row[int(proposal["vertex"])] for proposal in ordered],
                dtype=np.int64,
            ),
            points,
            state.native.implicit_refusals,
        )
    return status


def _apply_relocation_batch(
    state: _NativeState, proposals: Sequence[Mapping[str, Any]], /
) -> TetMeshEditStatus:
    status = (
        _apply_relocation_in_place(state, proposals)
        if state.target_mesh.periodic_topology is None
        else None
    )
    if status is None:
        edit = _relocation_edit(state, proposals)
        try:
            edit, staged = _prepare_periodic_native_edit(
                state, edit, {"proposals": proposals}
            )
        except _PeriodicCandidateRejected:
            return TetMeshEditStatus.REJECTED_TOPOLOGY
        status = state.native.apply_edit(edit)
        if status is not TetMeshEditStatus.APPLIED:
            return status
        _commit_periodic_target(state, staged)
        state.snapshot = state.native.arrays()
    elif status is not TetMeshEditStatus.APPLIED:
        return status
    source_vertex_ids = {
        int(identifier) for identifier in state.source_vertex_ids.tolist()
    }
    for proposal in proposals:
        vertex = int(proposal["vertex"])
        target_id = state.vertex_target_ids[vertex]
        state.vertex_stencils[vertex] = proposal["stencil"]
        state.metric_by_vertex[vertex] = proposal["metric"]
        state.history_vertex[:] = [
            relation
            for relation in state.history_vertex
            if relation[1] != target_id or relation[2] is EntityLineageKind.COLLAPSED_INTO
        ]
        if target_id in source_vertex_ids:
            state.history_vertex.append(
                (target_id, target_id, EntityLineageKind.RELOCATED)
            )
    # A coupled native transaction can move several vertices of the same cell.
    # Its ancestry is recorded once, after every vertex state has been updated.
    affected_cells = {
        int(cell_id) for proposal in proposals for cell_id in proposal["star_cell_ids"]
    }
    for cell_id in sorted(affected_cells, key=state.cell_target_ids.__getitem__):
        ancestry = state.cell_ancestry[cell_id]
        state.history_cells.extend(
            (source_id, state.cell_target_ids[cell_id], EntityLineageKind.RELOCATED)
            for source_id in sorted(ancestry)
        )
        state.changed_source_cell_ids.update(ancestry)
    _refresh_native_periodic_windings(state)
    return status


def _probe_relocation_groups(
    state: _NativeState,
    candidate_groups: list[tuple[dict[str, Any], ...]],
    /,
) -> tuple[TetMeshEditStatus | None, ...]:
    """Native refusal of each orbit alone, or ``None`` where it is not refused.

    Every orbit is probed against the unchanged mesh as the relocation edit
    ``_relocation_edit`` would build for it alone.
    """
    vertex_offsets = [0]
    cell_offsets = [0]
    vertex_ids: list[int] = []
    points: list[Any] = []
    cell_ids: list[int] = []
    for group in candidate_groups:
        ordered = sorted(group, key=lambda row: state.vertex_target_ids[row["vertex"]])
        vertex_ids.extend(int(proposal["vertex"]) for proposal in ordered)
        points.extend(proposal["point"] for proposal in ordered)
        cell_ids.extend(
            sorted(
                {
                    int(cell_id)
                    for proposal in ordered
                    for cell_id in proposal["star_cell_ids"]
                }
            )
        )
        vertex_offsets.append(len(vertex_ids))
        cell_offsets.append(len(cell_ids))
    return state.native.probe_relocations(
        int(state.snapshot.generation),
        np.asarray(vertex_offsets, dtype=np.int64),
        np.asarray(vertex_ids, dtype=np.uint64),
        np.asarray(points, dtype=np.float64).reshape((-1, 3)),
        np.asarray(cell_offsets, dtype=np.int64),
        np.asarray(cell_ids, dtype=np.uint64),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
    )


def _refuse_relocation_group(
    state: _NativeState,
    group: tuple[dict[str, Any], ...],
    status: TetMeshEditStatus | None,
    counters: dict[str, int],
    cache: dict[int, _RelocationSearch | None],
    /,
) -> None:
    """Consume a refused orbit's proposals and count the refusal."""
    for proposal in group:
        vertex = int(proposal["vertex"])
        search = cache[vertex]
        if search is None:
            raise RuntimeError("A refused relocation has no retained candidate search.")
        if state.target_mesh.periodic_topology is not None:
            # Periodic members are an indivisible orbit, not independent searches.
            cache[vertex] = None
        else:
            search.proposal = None
    _count_rejection(status, counters, len(group))


def _apply_relocation_groups(
    state: _NativeState,
    candidate_groups: list[tuple[dict[str, Any], ...]],
    counters: dict[str, int],
    /,
) -> tuple[list[dict[str, Any]], TetMeshEditStatus | None]:
    """One native relocation edit of the given orbits: the moves, or its refusal."""
    proposals = [proposal for group in candidate_groups for proposal in group]
    try:
        status: TetMeshEditStatus | None = _apply_relocation_batch(state, proposals)
    except FloatingPointError:
        status = None
    if status is TetMeshEditStatus.APPLIED:
        counters["relocations"] += len(proposals)
        return proposals, status
    if status is not None:
        _raise_fatal_edit_status(status, "relocation")
    return [], status


def _apply_relocation_partition(
    state: _NativeState,
    candidate_groups: list[tuple[dict[str, Any], ...]],
    counters: dict[str, int],
    cache: dict[int, _RelocationSearch | None],
    /,
) -> list[dict[str, Any]]:
    """Apply disjoint orbits, retaining nonperiodic searches after refusal.

    Off the periodic lift one native call first probes every orbit alone
    against the unchanged mesh; an orbit it refuses is consumed without an
    edit. The remaining orbits are applied in one edit. If that edit is
    refused, they are retried one orbit at a time in the given order: their
    cavities are disjoint, so halving the batch would only spend more native
    attempts to isolate the same orbits.
    """
    if state.target_mesh.periodic_topology is None:
        remaining = []
        for group, refusal in zip(
            candidate_groups,
            _probe_relocation_groups(state, candidate_groups),
            strict=True,
        ):
            if refusal is None:
                remaining.append(group)
            else:
                _raise_fatal_edit_status(refusal, "relocation")
                _refuse_relocation_group(state, group, refusal, counters, cache)
        candidate_groups = remaining
        if not candidate_groups:
            return []
    moved, status = _apply_relocation_groups(state, candidate_groups, counters)
    if status is TetMeshEditStatus.APPLIED:
        return moved
    if len(candidate_groups) == 1:
        _refuse_relocation_group(state, candidate_groups[0], status, counters, cache)
        return []
    for group in candidate_groups:
        applied, status = _apply_relocation_groups(state, [group], counters)
        if status is TetMeshEditStatus.APPLIED:
            moved.extend(applied)
        else:
            _refuse_relocation_group(state, group, status, counters, cache)
    return moved


def _invalidate_relocation_searches(
    caches: _RelocationCaches,
    moved: list[dict[str, Any]] | None = None,
    /,
) -> None:
    """Evict moved closed stars, or every search after topology/periodic edits."""
    if moved is None:
        for cached in caches:
            cached.clear()
    else:
        for proposal in moved:
            for vertex in proposal["star_vertices"]:
                for cached in caches:
                    cached.pop(int(vertex), None)


def _relocation_phase(
    state: _NativeState,
    counters: dict[str, int],
    /,
    *,
    topology_operations: bool = True,
    collapse_cache: dict[tuple[int, int], tuple[dict[str, Any] | None, frozenset[int]]]
    | None = None,
    caches: _RelocationCaches | None = None,
) -> int:
    """Relocate until exhausted or an admitted collapse requires fresh topology.

    Every pass applies a strictly improving move or consumes a distinct member
    of a finite candidate search. A native refusal does not prove exhaustion.
    A moved vertex evicts the searches of its closed star.
    When topology is enabled, the existing collapse phase owns admission;
    a host proposal or a native refusal alone never preempts this workset.
    """
    applied = 0
    # Only actual geometry/topology changes invalidate these worksets. A host
    # collapse proposal is not native admission and must not preempt a search.
    periodic = state.target_mesh.periodic_topology is not None
    if topology_operations and collapse_cache is None:
        collapse_cache = {}
    if caches is None:
        caches = ({}, {}, {}, {})
    elif periodic:
        _invalidate_relocation_searches(caches)
    stage = 0
    prepared: _RelocationPreparation | None = None
    while True:
        cache = caches[stage]
        if prepared is None:
            prepared = _prepare_relocation_geometry(state)
        candidates = _relocation_proposals(
            state,
            cache,
            deep=stage in (1, 2),
            refine=stage == 2,
            active_only=stage < 3,
            band_only=stage < 3,
            prepared=prepared,
        )
        if not candidates:
            if stage == 3:
                return applied
            stage += 1
            if periodic:
                caches[stage].clear()
            continue
        selected = _disjoint_candidates(
            [
                (
                    (
                        -min(float(proposal["badness"]) for proposal in orbit),
                        -min(float(proposal["gain"]) for proposal in orbit),
                        tuple(
                            int(state.vertex_target_ids[proposal["vertex"]])
                            for proposal in orbit
                        ),
                    ),
                    orbit,
                    frozenset().union(*(proposal["cavity"] for proposal in orbit)),
                )
                for orbit in candidates
            ]
        )
        previous_snapshot = state.snapshot
        moved = _apply_relocation_partition(state, selected, counters, cache)
        applied += len(moved)
        if moved and collapse_cache is not None:
            changed_cells = set().union(
                *(proposal["star_cell_ids"] for proposal in moved)
            )
            for edge in tuple(collapse_cache):
                if not collapse_cache[edge][1].isdisjoint(changed_cells):
                    del collapse_cache[edge]
        if moved:
            prepared = _prepare_relocation_geometry(
                state,
                previous=(previous_snapshot, prepared),
                moved_vertices=frozenset(int(proposal["vertex"]) for proposal in moved),
            )
            _invalidate_relocation_searches(caches, None if periodic else moved)
            if topology_operations and not periodic:
                if _collapse_phase(state, counters, cache=collapse_cache):
                    _invalidate_relocation_searches(caches)
                    return applied
        if moved and stage:
            stage = 0
