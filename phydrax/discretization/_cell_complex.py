#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._meshcore import (
    incidence_order,
    meshcore_available,
    packed_polyhedral_mesh_entities,
    polyhedral_mesh_entities,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..sparse import EdgeRelation
from ..typing import ConvertibleToArray
from ._topology import (
    _has_duplicate_rows,
    _row_order,
    _row_run_starts,
    CellComplexTopology,
    EntitySet,
    EntitySubset,
    OrientedIncidence,
    row_positions,
    rows_increase,
    sorted_unique_rows,
)


if TYPE_CHECKING:
    from ..geometry.multiregion_surface import MultiRegionSurfaceTopology


def _first_appearance_groups(rows: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Group equal integer rows and number the groups by first appearance.

    Returns the group of every row and, per group, the increasing index of the
    row where it first appears. The stable sort makes this numbering identical
    to a sequential dictionary scan over the rows.
    """

    order = _row_order(rows)
    starts = _row_run_starts(rows[order])
    first = order[starts]
    # Group numbers are the ranks of the distinct first rows, by counting.
    marked = np.zeros((rows.shape[0],), dtype=np.int64)
    marked[first] = 1
    rank = np.cumsum(marked) - 1
    run_groups = rank[first]
    groups = np.empty((rows.shape[0],), dtype=np.int64)
    groups[order] = run_groups[np.cumsum(starts) - 1]
    ordered_first = np.empty_like(first)
    ordered_first[run_groups] = first
    return groups, ordered_first


def _variable_row_ranks(offsets: np.ndarray, values: np.ndarray, /) -> np.ndarray:
    """Rank CSR integer rows in lexicographic tuple order.

    Equal rows share one rank and a row precedes every longer row it prefixes,
    exactly as Python tuples compare. A rank is the first sorted position of its
    row group. Each refinement pass sorts only rows still tied with another row
    on the columns seen so far, so the passes are bounded by the longest tied
    prefix and the total work by the entry count.
    """

    lengths = np.diff(offsets)
    ranks = np.zeros((lengths.size,), dtype=np.int64)
    active = np.arange(lengths.size, dtype=np.int64)
    # One below the smallest value marks an exhausted row, which sorts first.
    exhausted = int(np.min(values, initial=0)) - 1
    depth = 0
    while active.size > 1:
        present = lengths[active] > depth
        column = np.full((active.size,), exhausted, dtype=np.int64)
        column[present] = values[offsets[active[present]] + depth]
        order = _row_order(np.stack((ranks[active], column), axis=1))
        active = active[order]
        column = column[order]
        tied = ranks[active]
        position = np.arange(active.size, dtype=np.int64)
        group = np.ones((active.size,), dtype=np.bool_)
        group[1:] = tied[1:] != tied[:-1]
        split = group.copy()
        split[1:] |= column[1:] != column[:-1]
        ranks[active] = tied + (
            np.maximum.accumulate(np.where(split, position, 0))
            - np.maximum.accumulate(np.where(group, position, 0))
        )
        split_ids = np.cumsum(split) - 1
        still_tied = np.bincount(split_ids)[split_ids] > 1
        active = active[still_tied & (column != exhausted)]
        depth += 1
    return ranks


def _validated_cells(
    name: str,
    value: ConvertibleToArray | None,
    arity: int,
    vertex_count: int,
    /,
) -> np.ndarray:
    if value is None:
        return np.empty((0, arity), dtype=np.int32)
    cells = np.asarray(value, dtype=np.int32)
    if cells.ndim != 2 or cells.shape[1] != arity:
        raise ValueError(f"{name} must have shape (n, {arity}).")
    if np.any(cells < 0) or np.any(cells >= vertex_count):
        raise ValueError(f"{name} index vertices outside the declared vertex set.")
    ordered = np.sort(cells, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError(f"{name} must contain distinct vertices per cell.")
    if _has_duplicate_rows(ordered):
        raise ValueError(f"{name} contains duplicate cells.")
    return cells


def _resolved_entity_ids(
    name: str,
    value: ArrayLike | None,
    count: int,
    /,
) -> np.ndarray:
    identifiers = (
        np.arange(count, dtype=np.int64)
        if value is None
        else np.asarray(value, dtype=np.int64)
    )
    if identifiers.shape != (count,):
        raise ValueError(f"{name} must have shape {(count,)}.")
    if np.any(identifiers < 0) or np.unique(identifiers).size != count:
        raise ValueError(f"{name} must contain unique non-negative IDs.")
    return identifiers


def _canonical_entity_ids(keys: np.ndarray, /) -> np.ndarray:
    if keys.ndim != 2:
        raise ValueError("Canonical entity keys must be rank-2.")
    if rows_increase(keys, strict=True):
        # Strictly increasing keys are their own lexicographic order.
        return np.arange(keys.shape[0], dtype=np.int64)
    order = _row_order(keys)
    identifiers = np.empty((keys.shape[0],), dtype=np.int64)
    identifiers[order] = np.arange(keys.shape[0], dtype=np.int64)
    return identifiers


class IntervalConnectivity(StrictModule, NonTrainableState):
    """Canonical interval incidence, including authored network junctions."""

    cell_vertices: Array
    vertex_cell_counts: Array
    boundary_vertices: Array
    vertex_count: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)


def interval_connectivity(
    intervals: ArrayLike,
    vertex_count: int,
    /,
) -> IntervalConnectivity:
    cells = _validated_cells("intervals", intervals, 2, int(vertex_count))
    counts = np.bincount(cells.reshape((-1,)), minlength=int(vertex_count))
    return IntervalConnectivity(
        jnp.asarray(cells),
        jnp.asarray(counts, dtype=jnp.int32),
        jnp.asarray(counts == 1),
        int(vertex_count),
        cells.shape[0],
    )


def interval_cell_complex(
    intervals: ArrayLike,
    vertex_count: int,
    /,
    *,
    vertex_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> CellComplexTopology:
    return _interval_complex(
        interval_connectivity(intervals, vertex_count),
        vertex_global_ids=vertex_global_ids,
        cell_global_ids=cell_global_ids,
    )


def _interval_complex(
    connectivity: IntervalConnectivity,
    /,
    *,
    vertex_global_ids: ArrayLike | None,
    cell_global_ids: ArrayLike | None,
) -> CellComplexTopology:
    cells = np.asarray(connectivity.cell_vertices, dtype=np.int32)
    vertex_ids = _resolved_entity_ids(
        "vertex_global_ids", vertex_global_ids, connectivity.vertex_count
    )
    cell_ids = _resolved_entity_ids("cell_global_ids", cell_global_ids, cells.shape[0])
    vertex_entities = EntitySet(
        "vertices",
        0,
        vertex_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_vertices),),
    )
    cell_entities = EntitySet(
        "cells",
        1,
        cell_ids,
        subsets=(EntitySubset("boundary", np.zeros((cells.shape[0],), dtype=np.bool_)),),
    )
    relation = EdgeRelation(
        cells.reshape((-1,)),
        np.repeat(np.arange(cells.shape[0], dtype=np.int32), 2),
        source_size=connectivity.vertex_count,
        target_size=cells.shape[0],
    )
    incidence = OrientedIncidence(
        1,
        vertex_entities,
        cell_entities,
        relation,
        np.tile(np.asarray((-1.0, 1.0)), cells.shape[0]),
    )
    return CellComplexTopology((vertex_entities, cell_entities), (incidence,))


class PolygonalConnectivity(StrictModule, NonTrainableState):
    """Canonical edge incidence for mixed two-dimensional polygonal cells."""

    edges: Array
    cell_vertices: Array
    cell_vertex_valid: Array
    cell_kinds: Array
    cell_edges: Array
    cell_edge_signs: Array
    cell_edge_valid: Array
    edge_cell_counts: Array
    boundary_edges: Array
    boundary_vertices: Array
    vertex_count: int = eqx.field(static=True)
    triangle_count: int = eqx.field(static=True)
    quadrilateral_count: int = eqx.field(static=True)
    polygon_count: int = eqx.field(static=True)

    @property
    def cell_count(self) -> int:
        return self.triangle_count + self.quadrilateral_count + self.polygon_count


class TetrahedralConnectivity(StrictModule, NonTrainableState):
    """Canonical vertex/edge/face incidence for tetrahedral cells."""

    edges: Array
    faces: Array
    face_edges: Array
    face_edge_signs: Array
    cell_faces: Array
    cell_face_signs: Array
    face_cell_counts: Array
    boundary_vertices: Array
    boundary_edges: Array
    boundary_faces: Array
    vertex_count: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)


class PolyhedralConnectivity(StrictModule, NonTrainableState):
    """Canonical packed oriented incidence for mixed or face-defined polyhedra."""

    edges: Array
    face_vertex_offsets: Array
    face_vertex_values: Array
    face_edge_offsets: Array
    face_edge_values: Array
    face_edge_sign_values: Array
    cell_face_offsets: Array
    cell_face_values: Array
    cell_face_sign_values: Array
    cell_vertex_offsets: Array
    cell_vertex_values: Array
    face_owner: Array
    face_neighbor: Array
    face_owner_local: Array
    face_neighbor_local: Array
    face_cell_counts: Array
    boundary_vertices: Array
    boundary_edges: Array
    boundary_faces: Array
    vertex_global_ids: Array
    edge_global_ids: Array
    face_global_ids: Array
    cell_global_ids: Array
    vertex_count: int = eqx.field(static=True)
    edge_count: int = eqx.field(static=True)
    face_count: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    maximum_face_arity: int = eqx.field(static=True)
    maximum_cell_faces: int = eqx.field(static=True)
    maximum_cell_vertices: int = eqx.field(static=True)


class PolyhedralWorksets(StrictModule, NonTrainableState):
    """Dense cell-local incidence views materialized from packed connectivity."""

    face_vertices: Array
    face_vertex_valid: Array
    face_edges: Array
    face_edge_signs: Array
    face_edge_valid: Array
    cell_faces: Array
    cell_face_signs: Array
    cell_face_valid: Array
    cell_vertices: Array
    cell_vertex_valid: Array


def _dense_rows(
    offsets: np.ndarray,
    values: np.ndarray,
    width: int,
    /,
) -> np.ndarray:
    widths = np.diff(offsets)
    dense = np.zeros((widths.size, width), dtype=values.dtype)
    dense[np.arange(width)[None, :] < widths[:, None]] = values[offsets[0] : offsets[-1]]
    return dense


def prepare_polyhedral_worksets(
    connectivity: PolyhedralConnectivity,
    /,
) -> PolyhedralWorksets:
    """Materialize dense cell-local views of packed polyhedral incidence."""
    if not isinstance(connectivity, PolyhedralConnectivity):
        raise TypeError("connectivity must be PolyhedralConnectivity.")
    face_offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    face_edge_offsets = np.asarray(connectivity.face_edge_offsets, dtype=np.int64)
    cell_offsets = np.asarray(connectivity.cell_face_offsets, dtype=np.int64)
    vertex_offsets = np.asarray(connectivity.cell_vertex_offsets, dtype=np.int64)
    face_widths = np.diff(face_offsets)
    edge_widths = np.diff(face_edge_offsets)
    cell_widths = np.diff(cell_offsets)
    vertex_widths = np.diff(vertex_offsets)
    face_width = int(np.max(face_widths, initial=0))
    edge_width = int(np.max(edge_widths, initial=0))
    cell_width = int(np.max(cell_widths, initial=0))
    vertex_width = int(np.max(vertex_widths, initial=0))
    return PolyhedralWorksets(
        face_vertices=jnp.asarray(
            _dense_rows(
                face_offsets,
                np.asarray(connectivity.face_vertex_values, dtype=np.int32),
                face_width,
            )
        ),
        face_vertex_valid=jnp.asarray(
            np.arange(face_width)[None, :] < face_widths[:, None]
        ),
        face_edges=jnp.asarray(
            _dense_rows(
                face_edge_offsets,
                np.asarray(connectivity.face_edge_values, dtype=np.int32),
                edge_width,
            )
        ),
        face_edge_signs=jnp.asarray(
            _dense_rows(
                face_edge_offsets,
                np.asarray(connectivity.face_edge_sign_values),
                edge_width,
            )
        ),
        face_edge_valid=jnp.asarray(
            np.arange(edge_width)[None, :] < edge_widths[:, None]
        ),
        cell_faces=jnp.asarray(
            _dense_rows(
                cell_offsets,
                np.asarray(connectivity.cell_face_values, dtype=np.int32),
                cell_width,
            )
        ),
        cell_face_signs=jnp.asarray(
            _dense_rows(
                cell_offsets,
                np.asarray(connectivity.cell_face_sign_values),
                cell_width,
            )
        ),
        cell_face_valid=jnp.asarray(
            np.arange(cell_width)[None, :] < cell_widths[:, None]
        ),
        cell_vertices=jnp.asarray(
            _dense_rows(
                vertex_offsets,
                np.asarray(connectivity.cell_vertex_values, dtype=np.int32),
                vertex_width,
            )
        ),
        cell_vertex_valid=jnp.asarray(
            np.arange(vertex_width)[None, :] < vertex_widths[:, None]
        ),
    )


def _require_multiregion_cells(
    surface: MultiRegionSurfaceTopology,
    blocks: tuple[np.ndarray, ...],
    vertex_count: int,
    /,
) -> None:
    from ..geometry.multiregion_surface import (
        multiregion_cell_complex,
        MultiRegionSurfaceTopology,
    )

    if not isinstance(surface, MultiRegionSurfaceTopology):
        raise TypeError("multiregion_surface must be a MultiRegionSurfaceTopology.")
    triangles, *others = blocks
    if any(block.shape[0] for block in others):
        raise ValueError("A multiregion surface admits triangle cells only.")
    if surface.vertex_count != vertex_count or not np.array_equal(
        np.asarray(surface.faces[: surface.face_count], dtype=np.int64),
        triangles.astype(np.int64),
    ):
        raise ValueError(
            "The multiregion surface topology must describe exactly these triangles."
        )
    # The signed region complex checks boundary-of-boundary: each finite
    # region's side-selected faces form a closed, consistently oriented cycle.
    multiregion_cell_complex(surface)


def polygonal_connectivity(
    triangles: ArrayLike | None,
    quadrilaterals: ArrayLike | None,
    vertex_count: int,
    /,
    *,
    polygons: Sequence[ArrayLike] = (),
    multiregion_surface: MultiRegionSurfaceTopology | None = None,
) -> PolygonalConnectivity:
    """Build one edge-manifold record for mixed 2-D polygonal cells.

    A labeled multiregion surface of exactly these triangles admits edges shared
    by more than two cells: its topology owns the non-manifold incidence, and its
    signed region complex certifies every finite region's boundary as a closed
    oriented cycle, which replaces the pairwise edge-orientation check.
    """

    vertices = int(vertex_count)
    if vertices < 0:
        raise ValueError("vertex_count must be nonnegative.")
    triangle_cells = _validated_cells("triangles", triangles, 3, vertices)
    quadrilateral_cells = _validated_cells("quadrilaterals", quadrilaterals, 4, vertices)
    polygon_cells = []
    for index, values in enumerate(polygons):
        array = np.asarray(values, dtype=np.int32)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"polygon block {index} must have shape (n, arity >= 3).")
        polygon_cells.append(
            _validated_cells(
                f"polygon block {index}",
                array,
                array.shape[1],
                vertices,
            )
        )
    blocks = (triangle_cells, quadrilateral_cells, *polygon_cells)
    if sum(block.shape[0] for block in blocks) == 0 and vertices != 0:
        raise ValueError("At least one polygonal cell is required.")
    for arity in sorted({block.shape[1] for block in blocks}):
        same_arity = tuple(block for block in blocks if block.shape[1] == arity)
        # `_validated_cells` already rejects duplicates inside one block.
        if len(same_arity) > 1 and _has_duplicate_rows(
            np.sort(np.concatenate(same_arity, axis=0), axis=1)
        ):
            raise ValueError("Polygonal connectivity contains duplicate cells.")

    capacity = max(4, *(block.shape[1] for block in blocks))
    cell_count = sum(block.shape[0] for block in blocks)
    cell_vertices = np.zeros((cell_count, capacity), dtype=np.int32)
    cell_valid = np.zeros((cell_count, capacity), dtype=np.bool_)
    cell_kinds = np.empty((cell_count,), dtype=np.int32)
    offset = 0
    for block in blocks:
        count, arity = block.shape
        cell_vertices[offset : offset + count, :arity] = block
        cell_valid[offset : offset + count, :arity] = True
        cell_kinds[offset : offset + count] = arity
        offset += count

    # Row-major valid sides enumerate (cell, local side) in scan order, so the
    # first-appearance edge numbering matches a sequential cell traversal.
    following = np.arange(1, capacity + 1, dtype=np.int32)[None, :]
    following = np.where(following < cell_kinds[:, None], following, 0)
    starts = cell_vertices[cell_valid]
    stops = np.take_along_axis(cell_vertices, following, axis=1)[cell_valid]
    side_keys = np.stack((np.minimum(starts, stops), np.maximum(starts, stops)), axis=1)
    side_edges, first_sides = _first_appearance_groups(side_keys)
    side_signs = np.where(starts < stops, 1.0, -1.0)
    counts = np.bincount(side_edges, minlength=first_sides.size).astype(np.int32)
    if multiregion_surface is None:
        if np.any(counts > 2):
            raise ValueError("Polygonal cells must be edge-manifold.")
        orientation = np.bincount(
            side_edges, weights=side_signs, minlength=first_sides.size
        )
        if np.any((counts == 2) & (np.abs(orientation) == 2.0)):
            raise ValueError("Shared polygon edges must have opposite orientation.")
    else:
        _require_multiregion_cells(multiregion_surface, blocks, vertices)

    edges = side_keys[first_sides]
    cell_edges = np.zeros((cell_count, capacity), dtype=np.int32)
    cell_edges[cell_valid] = side_edges
    cell_signs = np.zeros((cell_count, capacity), dtype=np.float64)
    cell_signs[cell_valid] = side_signs
    boundary_edges = counts == 1
    boundary_vertices = np.zeros((vertices,), dtype=np.bool_)
    boundary_vertices[edges[boundary_edges].reshape((-1,))] = True
    return PolygonalConnectivity(
        edges=jax.device_put(edges),
        cell_vertices=jax.device_put(cell_vertices),
        cell_vertex_valid=jax.device_put(cell_valid),
        cell_kinds=jax.device_put(cell_kinds),
        cell_edges=jax.device_put(cell_edges),
        cell_edge_signs=jax.device_put(cell_signs),
        cell_edge_valid=jax.device_put(cell_valid),
        edge_cell_counts=jax.device_put(counts),
        boundary_edges=jax.device_put(boundary_edges),
        boundary_vertices=jax.device_put(boundary_vertices),
        vertex_count=vertices,
        triangle_count=triangle_cells.shape[0],
        quadrilateral_count=quadrilateral_cells.shape[0],
        polygon_count=sum(block.shape[0] for block in polygon_cells),
    )


def polygonal_cell_complex(
    triangles: ArrayLike | None,
    quadrilaterals: ArrayLike | None,
    vertex_count: int,
    /,
    *,
    polygons: Sequence[ArrayLike] = (),
    vertex_global_ids: ArrayLike | None = None,
    edge_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> CellComplexTopology:
    return _polygonal_complex(
        polygonal_connectivity(
            triangles,
            quadrilaterals,
            vertex_count,
            polygons=polygons,
        ),
        vertex_global_ids=vertex_global_ids,
        edge_global_ids=edge_global_ids,
        cell_global_ids=cell_global_ids,
    )


def _polygonal_complex(
    connectivity: PolygonalConnectivity,
    /,
    *,
    vertex_global_ids: ArrayLike | None,
    edge_global_ids: ArrayLike | None,
    cell_global_ids: ArrayLike | None,
) -> CellComplexTopology:
    edges = np.asarray(connectivity.edges, dtype=np.int32)
    cell_edges = np.asarray(connectivity.cell_edges, dtype=np.int32)
    cell_valid = np.asarray(connectivity.cell_edge_valid, dtype=np.bool_)
    cell_signs = np.asarray(connectivity.cell_edge_signs)
    vertex_ids = _resolved_entity_ids(
        "vertex_global_ids", vertex_global_ids, connectivity.vertex_count
    )
    cell_ids_global = _resolved_entity_ids(
        "cell_global_ids", cell_global_ids, connectivity.cell_count
    )
    edge_keys = np.sort(vertex_ids[edges], axis=1)
    edge_ids_global = (
        _canonical_entity_ids(edge_keys)
        if edge_global_ids is None
        else _resolved_entity_ids("edge_global_ids", edge_global_ids, edges.shape[0])
    )
    vertices = EntitySet(
        "vertices",
        0,
        vertex_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_vertices),),
    )
    edge_entities = EntitySet(
        "edges",
        1,
        edge_ids_global,
        subsets=(EntitySubset("boundary", connectivity.boundary_edges),),
    )
    cell_entities = EntitySet(
        "cells",
        2,
        cell_ids_global,
        subsets=(
            EntitySubset(
                "boundary", np.zeros((connectivity.cell_count,), dtype=np.bool_)
            ),
        ),
    )
    vertex_edge_relation = EdgeRelation(
        edges.reshape((-1,)),
        np.repeat(np.arange(edges.shape[0], dtype=np.int32), 2),
        source_size=connectivity.vertex_count,
        target_size=edges.shape[0],
    )
    cell_ids = np.broadcast_to(
        np.arange(connectivity.cell_count, dtype=np.int32)[:, None], cell_edges.shape
    )
    edge_cell_relation = EdgeRelation(
        cell_edges[cell_valid],
        cell_ids[cell_valid],
        source_size=edges.shape[0],
        target_size=connectivity.cell_count,
    )
    return CellComplexTopology(
        (vertices, edge_entities, cell_entities),
        (
            OrientedIncidence(
                1,
                vertices,
                edge_entities,
                vertex_edge_relation,
                np.tile(np.asarray([-1.0, 1.0]), edges.shape[0]),
            ),
            OrientedIncidence(
                2,
                edge_entities,
                cell_entities,
                edge_cell_relation,
                cell_signs[cell_valid],
            ),
        ),
    )


def _csr_offsets(counts: np.ndarray, /) -> np.ndarray:
    offsets = np.zeros((counts.size + 1,), dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    return offsets


_POLYHEDRAL_FACE_ROUTES = {
    "tetrahedron": ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)),
    "hexahedron": (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
    "prism": (
        (0, 2, 1),
        (3, 4, 5),
        (0, 1, 4, 3),
        (1, 2, 5, 4),
        (2, 0, 3, 5),
    ),
    "pyramid": (
        (0, 3, 2, 1),
        (0, 1, 4),
        (1, 2, 4),
        (2, 3, 4),
        (3, 0, 4),
    ),
}

_POLYHEDRAL_CELL_ARITIES = {
    "tetrahedron": 4,
    "hexahedron": 8,
    "prism": 6,
    "pyramid": 5,
}

# Face-loop defects in the order one sequential scan checks a loop.
_POLYHEDRAL_LOOP_DEFECTS = (
    "Polyhedral faces must be one-dimensional loops.",
    "Polyhedral faces index undeclared vertices.",
    "Each polyhedral face loop must be simple.",
    "A polyhedral cell cannot repeat a face.",
)


def _polyhedral_face_loops(
    cells: Sequence[Sequence[ConvertibleToArray] | tuple[str, ConvertibleToArray]],
    vertex_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten standard cells and explicit face loops into ordered loop occurrences.

    Returns per-cell face counts, per-loop lengths, the explicit-loop mask, and
    the concatenated loop vertices. Length ``-1`` marks an explicit loop that is
    not a rank-1 array of at least three vertices; it contributes no vertices.
    Every standard block is validated before any explicit loop is converted.
    """

    entries = tuple(cells)
    standard: dict[int, tuple[str, np.ndarray]] = {}
    explicit: dict[int, tuple[ConvertibleToArray, ...]] = {}
    for index, entry in enumerate(entries):
        descriptor = (
            isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str)
        )
        if not descriptor:
            # ty: ignore[invalid-assignment]
            explicit[index] = tuple(entry)
            continue
        kind_value, values = entry
        kind = str(kind_value)
        if kind not in _POLYHEDRAL_FACE_ROUTES:
            raise ValueError(f"Unsupported polyhedral cell kind {kind!r}.")
        standard[index] = (
            kind,
            _validated_cells(kind, values, _POLYHEDRAL_CELL_ARITIES[kind], vertex_count),
        )
    face_counts: list[np.ndarray] = []
    loop_lengths: list[np.ndarray] = []
    explicit_loops: list[np.ndarray] = []
    loop_values: list[np.ndarray] = []
    for index in range(len(entries)):
        if index in standard:
            kind, block = standard[index]
            routes = _POLYHEDRAL_FACE_ROUTES[kind]
            face_counts.append(np.full((block.shape[0],), len(routes), dtype=np.int64))
            loop_lengths.append(
                np.tile(
                    np.asarray([len(route) for route in routes], dtype=np.int64),
                    block.shape[0],
                )
            )
            explicit_loops.append(
                np.zeros((block.shape[0] * len(routes),), dtype=np.bool_)
            )
            loop_values.append(block[:, np.concatenate(routes)].reshape((-1,)))
            continue
        # Explicit loops are host input adaptation: one conversion per loop.
        loops = tuple(np.asarray(face, dtype=np.int32) for face in explicit[index])
        lengths = np.asarray(
            [loop.size if loop.ndim == 1 and loop.size >= 3 else -1 for loop in loops],
            dtype=np.int64,
        )
        face_counts.append(np.asarray((len(loops),), dtype=np.int64))
        loop_lengths.append(lengths)
        explicit_loops.append(np.ones((len(loops),), dtype=np.bool_))
        loop_values.extend(
            loop for loop, length in zip(loops, lengths, strict=True) if length > 0
        )
    return (
        np.concatenate(face_counts) if face_counts else np.empty((0,), np.int64),
        np.concatenate(loop_lengths) if loop_lengths else np.empty((0,), np.int64),
        np.concatenate(explicit_loops) if explicit_loops else np.empty((0,), np.bool_),
        np.concatenate(loop_values) if loop_values else np.empty((0,), np.int32),
    )


def _canonical_face_loops(
    offsets: np.ndarray,
    values: np.ndarray,
    entry_loops: np.ndarray,
    positions: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical loop vertices and loop orientation signs.

    Each loop starts at its first smallest vertex and runs toward the smaller of
    that vertex's two neighbors, which is the lexicographically smaller of its
    two traversals from there. A loop and its reverse share one canonical loop
    with opposite signs.
    """

    lengths = np.diff(offsets)
    formed = np.flatnonzero(lengths > 0)
    starts = offsets[formed]
    first = np.zeros((lengths.size,), dtype=np.int64)
    signs = np.ones((lengths.size,), dtype=np.int64)
    if formed.size:
        minimum = np.repeat(np.minimum.reduceat(values, starts), lengths[formed])
        candidates = np.where(values == minimum, positions, np.iinfo(np.int64).max)
        first[formed] = np.minimum.reduceat(candidates, starts)
        sizes = lengths[formed]
        successor = values[starts + (first[formed] + 1) % sizes]
        predecessor = values[starts + (first[formed] - 1) % sizes]
        signs[formed] = np.where(successor < predecessor, 1, -1)
    canonical = values[
        offsets[entry_loops]
        + (first[entry_loops] + signs[entry_loops] * positions) % lengths[entry_loops]
    ]
    return canonical, signs


def _canonical_loop_faces(
    offsets: np.ndarray, canonical: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Group equal canonical loops into faces numbered by first appearance.

    Loops of different lengths never coincide, so every distinct length groups
    as one dense block; returns each loop's face and each face's first loop.
    """

    lengths = np.diff(offsets)
    representatives = np.empty((lengths.size,), dtype=np.int64)
    for length in np.unique(lengths):
        loops = np.flatnonzero(lengths == length)
        rows = canonical[offsets[loops][:, None] + np.arange(length)]
        groups, first = _first_appearance_groups(rows)
        representatives[loops] = loops[first][groups]
    return _first_appearance_groups(representatives[:, None])


def _cell_vertex_rows(
    entry_cells: np.ndarray, values: np.ndarray, cell_count: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-cell distinct vertex counts and their sorted packed values."""

    pairs = np.stack((entry_cells, values), axis=1)
    distinct = sorted_unique_rows(pairs)
    return (
        np.bincount(distinct[:, 0], minlength=cell_count),
        distinct[:, 1].astype(np.int32),
    )


def _loops_repeating_vertices(
    lengths: np.ndarray,
    explicit: np.ndarray,
    offsets: np.ndarray,
    values: np.ndarray,
    /,
) -> np.ndarray:
    """Check each authored loop without sorting across unrelated faces."""
    repeated = np.zeros(lengths.shape, dtype=np.bool_)
    for length in np.unique(lengths[explicit]):
        if length < 2:
            continue
        rows = np.flatnonzero(explicit & (lengths == length))
        positions = np.arange(length, dtype=np.int64)
        # Keep coordinate gathers bounded except for one intrinsically long loop.
        batch = max(1, 262_144 // positions.size)
        for begin in range(0, rows.size, batch):
            block = rows[begin : begin + batch]
            bank = values[offsets[block, None] + positions]
            bank.sort(axis=1)
            repeated[block] = np.any(bank[:, 1:] == bank[:, :-1], axis=1)
    return repeated


def _polyhedral_loop_defects(
    lengths: np.ndarray,
    explicit: np.ndarray,
    offsets: np.ndarray,
    loop_cells: np.ndarray,
    loop_faces: np.ndarray,
    values: np.ndarray,
    entry_loops: np.ndarray,
    vertex_count: int,
    /,
) -> np.ndarray:
    """Return per-loop defect codes: zero or one plus the defect's scan index."""

    count = lengths.size
    outside = (values < 0) | (values >= vertex_count)
    outside_loops = np.bincount(entry_loops[outside], minlength=count) > 0
    # Validated standard blocks already reference distinct vertices.
    non_simple = _loops_repeating_vertices(lengths, explicit, offsets, values)
    faces = np.stack((loop_cells, loop_faces), axis=1)
    order = _row_order(faces)
    ordered_faces = faces[order]
    repeated_faces = np.zeros((count,), dtype=np.bool_)
    repeated_faces[order[1:][np.all(ordered_faces[1:] == ordered_faces[:-1], axis=1)]] = (
        True
    )
    return np.select(
        (lengths < 0, outside_loops, non_simple, repeated_faces),
        (1, 2, 3, 4),
        default=0,
    )


def _open_shell_cells(
    loop_cells: np.ndarray,
    offsets: np.ndarray,
    values: np.ndarray,
    entry_loops: np.ndarray,
    positions: np.ndarray,
    cell_count: int,
    /,
) -> np.ndarray:
    """Mark cells whose loops do not traverse each edge once in each direction."""

    sizes = np.diff(offsets)
    stops = values[offsets[entry_loops] + (positions + 1) % sizes[entry_loops]]
    sides = np.stack(
        (loop_cells[entry_loops], np.minimum(values, stops), np.maximum(values, stops)),
        axis=1,
    )
    order = _row_order(sides)
    first = np.flatnonzero(_row_run_starts(sides[order]))
    run_lengths = np.diff(np.append(first, order.size))
    second = np.minimum(first + 1, order.size - 1)
    opposed = (run_lengths == 2) & (values[order[first]] != values[order[second]])
    return np.bincount(sides[order[first[~opposed]], 0], minlength=cell_count) > 0


def _first_polyhedral_cell_defect(
    cell_face_counts: np.ndarray,
    cell_vertex_counts: np.ndarray,
    loop_cells: np.ndarray,
    loop_codes: np.ndarray,
    open_shells: np.ndarray,
    /,
) -> str | None:
    """Return the defect a sequential scan over the cells reports first.

    The scan checks each cell in order: its face count, every face loop in local
    order, its distinct vertex count, and finally its closed oriented shell.
    """

    defective_loops = loop_codes > 0
    face_defects = (
        np.bincount(loop_cells[defective_loops], minlength=cell_face_counts.size) > 0
    )
    defective = (
        (cell_face_counts < 4) | face_defects | (cell_vertex_counts < 4) | open_shells
    )
    if not np.any(defective):
        return None
    cell = np.argmax(defective)
    if cell_face_counts[cell] < 4:
        return "A polyhedral cell requires at least four faces."
    if face_defects[cell]:
        loop = np.argmax(defective_loops & (loop_cells == cell))
        return _POLYHEDRAL_LOOP_DEFECTS[loop_codes[loop] - 1]
    if cell_vertex_counts[cell] < 4:
        return "A polyhedral cell requires at least four vertices."
    return "Polyhedral face loops must form one closed oriented two-manifold."


_NATIVE_POLYHEDRAL_KINDS = {"tetrahedron": 0, "pyramid": 1, "prism": 2, "hexahedron": 3}


def _is_permutation(order: np.ndarray, count: int, /) -> bool:
    return order.shape == (count,) and (
        count == 0
        or (
            int(order.min()) >= 0
            and int(order.max()) < count
            and bool(np.all(np.bincount(order, minlength=count) == 1))
        )
    )


def _dense_ranks(ids: np.ndarray, /) -> np.ndarray | None:
    """Ranks of unique IDs when found in linear time: increasing IDs, or a
    permutation of their positions (its own ranks); else ``None``."""
    count = ids.size
    if count < 2 or np.all(ids[1:] > ids[:-1]):
        return np.arange(count, dtype=np.int32)
    return ids.astype(np.int32) if _is_permutation(ids, count) else None


def _first_appearance_routes(routes: np.ndarray, firsts: np.ndarray, /) -> bool:
    """Whether ``routes`` number their targets by first appearance.

    ``firsts`` must strictly increase, each route its own target's first, and
    no route precede its target's first.
    """
    count = firsts.size
    return bool(
        count > 0
        and int(routes.min()) >= 0
        and int(routes.max()) < count
        and int(firsts[0]) >= 0
        and int(firsts[-1]) < routes.size
        and np.all(firsts[1:] > firsts[:-1])
        and np.array_equal(routes[firsts], np.arange(count))
        and np.all(firsts[routes] <= np.arange(routes.size))
    )


def _native_face_loops_match_cells(
    blocks: tuple[tuple[str, np.ndarray], ...],
    routes: tuple[tuple[tuple[int, ...], ...], ...],
    cell_face_offsets: np.ndarray,
    loop_faces: np.ndarray,
    loop_signs: np.ndarray,
    face_sizes: np.ndarray,
    face_rows: np.ndarray,
    /,
) -> bool:
    """Check every loop uses the least vertex and the canonical direction."""
    cell_start = 0
    for route, (_, cells) in zip(routes, blocks, strict=True):
        count = cells.shape[0]
        for size in (3, 4):
            local = [index for index, face in enumerate(route) if len(face) == size]
            if not local:
                continue
            values = cells[:, np.asarray([route[index] for index in local])].reshape(
                (-1, size)
            )
            loops = (
                cell_face_offsets[cell_start : cell_start + count, None]
                + np.asarray(local, dtype=np.int64)
            ).reshape((-1,))
            items = np.arange(values.shape[0])
            first = np.argmin(values, axis=1)
            signs = np.where(
                values[items, (first + 1) % size] < values[items, (first - 1) % size],
                1,
                -1,
            )
            faces = loop_faces[loops]
            if (
                not np.array_equal(loop_signs[loops], signs)
                or np.any(face_sizes[faces] != size)
                or not np.array_equal(
                    face_rows[faces, :size],
                    np.take_along_axis(
                        values,
                        (first[:, None] + signs[:, None] * np.arange(size)) % size,
                        1,
                    ),
                )
            ):
                return False
        cell_start += count
    return True


def _native_cells_share_all_faces(
    loop_cells: np.ndarray,
    owners: np.ndarray,
    loop_faces: np.ndarray,
    neighbor_cells: np.ndarray,
    cell_face_offsets: np.ndarray,
    /,
) -> bool:
    """Two standard cells sharing every face are one vertex set twice."""
    others = np.where(
        owners[loop_faces] == np.arange(loop_faces.size),
        neighbor_cells[loop_faces],
        loop_cells[owners][loop_faces],
    )
    lowest = np.minimum.reduceat(others, cell_face_offsets[:-1])
    return bool(
        np.any(
            (lowest >= 0)
            & (lowest == np.maximum.reduceat(others, cell_face_offsets[:-1]))
        )
    )


def _native_standard_connectivity(
    blocks: tuple[tuple[str, np.ndarray], ...],
    vertex_count: int,
    vertex_global_ids: ArrayLike | None,
    edge_global_ids: ArrayLike | None,
    face_global_ids: ArrayLike | None,
    cell_global_ids: ArrayLike | None,
    /,
) -> PolyhedralConnectivity | None:
    """Native connectivity of standard cells, checked equal to the generic one.

    The native tables are checked against the cells in linear time: every
    face loop routes to a face whose row is its canonical loop with its sign,
    faces and edges are numbered by first appearance, shared faces have two
    opposite loops, and the faces' and edges' increasing vertex rows strictly
    increase in the native orders. So the grouping is exact, and with
    increasing vertex IDs the canonical face and edge IDs are those orders'
    ranks. ``None`` defers to the generic construction: cells it rejects
    (repeated vertices, duplicate cells, non-manifold or misoriented faces)
    or vertex IDs that do not increase.
    """
    if vertex_global_ids is None:
        vertex_ids = np.arange(vertex_count, dtype=np.int64)
    else:
        vertex_ids = np.asarray(vertex_global_ids, dtype=np.int64)
        if (
            vertex_ids.shape != (vertex_count,)
            or int(vertex_ids[0]) < 0
            or np.any(vertex_ids[1:] <= vertex_ids[:-1])
        ):
            return None
    kinds = np.concatenate(
        tuple(
            np.full((cells.shape[0],), _NATIVE_POLYHEDRAL_KINDS[kind], dtype=np.int32)
            for kind, cells in blocks
        )
    )
    tables = polyhedral_mesh_entities(
        kinds,
        np.concatenate(tuple(cells.reshape((-1,)) for _, cells in blocks)),
        vertex_count,
    )
    if tables is None:
        return None
    cell_count = kinds.size
    sorted_cells = tuple(np.sort(cells, axis=1) for _, cells in blocks)
    if any(np.any(rows[:, 1:] <= rows[:, :-1]) for rows in sorted_cells):
        return None
    routes = tuple(_POLYHEDRAL_FACE_ROUTES[kind] for kind, _ in blocks)
    cell_face_counts = np.concatenate(
        tuple(
            np.full((cells.shape[0],), len(route), dtype=np.int64)
            for route, (_, cells) in zip(routes, blocks, strict=True)
        )
    )
    cell_face_offsets = _csr_offsets(cell_face_counts)
    loop_count = int(cell_face_offsets[-1])
    loop_faces = tables.loop_faces.astype(np.int64)
    loop_signs = tables.loop_signs
    owners = tables.face_owner_loops.astype(np.int64)
    neighbors = tables.face_neighbor_loops.astype(np.int64)
    face_offsets = tables.face_vertex_offsets.astype(np.int64)
    face_values = tables.face_vertex_values
    face_count = owners.size
    face_sizes = np.diff(face_offsets)
    shared = neighbors >= 0
    shared_neighbors = neighbors[shared]
    if (
        loop_faces.size != loop_count
        or face_offsets[0] != 0
        or face_offsets[-1] != face_values.size
        or np.any((face_sizes < 3) | (face_sizes > 4))
        or not _first_appearance_routes(loop_faces, owners)
        or np.any(shared_neighbors <= owners[shared])
        or np.any(shared_neighbors >= loop_count)
        or not np.array_equal(loop_faces[shared_neighbors], np.flatnonzero(shared))
        or not np.array_equal(
            np.bincount(loop_faces, minlength=face_count), 1 + shared.astype(np.int64)
        )
        or np.any(loop_signs[owners[shared]] == loop_signs[shared_neighbors])
    ):
        return None
    present = np.arange(4) < face_sizes[:, None]
    face_rows = np.full((face_count, 4), -1, dtype=np.int32)
    face_rows[present] = face_values
    if not _native_face_loops_match_cells(
        blocks, routes, cell_face_offsets, loop_faces, loop_signs, face_sizes, face_rows
    ):
        return None
    padded = np.where(present, face_rows, np.iinfo(np.int32).max)
    padded.sort(axis=1)
    padded[face_sizes == 3, 3] = -1
    face_order = tables.face_order.astype(np.int64)
    if not _is_permutation(face_order, face_count) or not rows_increase(
        padded[face_order], strict=True
    ):
        return None

    face_entries = np.repeat(np.arange(face_count, dtype=np.int64), face_sizes)
    face_positions = (
        np.arange(face_values.size, dtype=np.int64) - face_offsets[face_entries]
    )
    following = face_values[
        face_offsets[face_entries] + (face_positions + 1) % face_sizes[face_entries]
    ]
    edges = tables.edges
    edge_count = edges.shape[0]
    face_edges = tables.face_edge_values.astype(np.int64)
    edge_order = tables.edge_order.astype(np.int64)
    if (
        not _first_appearance_routes(face_edges, tables.edge_first_sides.astype(np.int64))
        or not np.array_equal(edges[face_edges, 0], np.minimum(face_values, following))
        or not np.array_equal(edges[face_edges, 1], np.maximum(face_values, following))
        or not _is_permutation(edge_order, edge_count)
        or not rows_increase(edges[edge_order], strict=True)
    ):
        return None

    loop_cells = np.repeat(np.arange(cell_count, dtype=np.int64), cell_face_counts)
    neighbor_cells = np.full((face_count,), -1, dtype=np.int64)
    neighbor_cells[shared] = loop_cells[shared_neighbors]
    if _native_cells_share_all_faces(
        loop_cells, owners, loop_faces, neighbor_cells, cell_face_offsets
    ):
        return None

    cell_ids = _resolved_entity_ids("cell_global_ids", cell_global_ids, cell_count)
    if edge_global_ids is None:
        edge_ids = np.empty((edge_count,), dtype=np.int64)
        edge_ids[edge_order] = np.arange(edge_count, dtype=np.int64)
    else:
        edge_ids = _resolved_entity_ids("edge_global_ids", edge_global_ids, edge_count)
    if face_global_ids is None:
        face_ids = np.empty((face_count,), dtype=np.int64)
        face_ids[face_order] = np.arange(face_count, dtype=np.int64)
    else:
        face_ids = _resolved_entity_ids("face_global_ids", face_global_ids, face_count)
    loop_locals = np.arange(loop_count, dtype=np.int64) - cell_face_offsets[loop_cells]
    owner = loop_cells[owners].astype(np.int32)
    owner_local = loop_locals[owners].astype(np.int32)
    neighbor = neighbor_cells.astype(np.int32)
    neighbor_local = np.full((face_count,), -1, dtype=np.int32)
    neighbor_local[shared] = loop_locals[shared_neighbors]
    counts = (1 + shared).astype(np.int32)
    boundary_faces = ~shared
    boundary_sides = np.repeat(boundary_faces, face_sizes)
    boundary_edges = np.zeros((edge_count,), dtype=np.bool_)
    boundary_edges[face_edges[boundary_sides]] = True
    boundary_vertices = np.zeros((vertex_count,), dtype=np.bool_)
    boundary_vertices[face_values[boundary_sides]] = True
    cell_vertex_counts = np.concatenate(
        tuple(
            np.full((rows.shape[0],), rows.shape[1], dtype=np.int64)
            for rows in sorted_cells
        )
    )
    return PolyhedralConnectivity(
        edges=jax.device_put(tables.edges),
        face_vertex_offsets=jax.device_put(tables.face_vertex_offsets),
        face_vertex_values=jax.device_put(face_values),
        face_edge_offsets=jax.device_put(tables.face_vertex_offsets),
        face_edge_values=jax.device_put(tables.face_edge_values),
        face_edge_sign_values=jax.device_put(
            np.where(face_values < following, 1.0, -1.0)
        ),
        cell_face_offsets=jax.device_put(cell_face_offsets),
        cell_face_values=jax.device_put(tables.loop_faces),
        cell_face_sign_values=jax.device_put(loop_signs.astype(np.float64)),
        cell_vertex_offsets=jax.device_put(_csr_offsets(cell_vertex_counts)),
        cell_vertex_values=jax.device_put(
            np.concatenate(tuple(rows.reshape((-1,)) for rows in sorted_cells))
        ),
        face_owner=jax.device_put(owner),
        face_neighbor=jax.device_put(neighbor),
        face_owner_local=jax.device_put(owner_local),
        face_neighbor_local=jax.device_put(neighbor_local),
        face_cell_counts=jax.device_put(counts),
        boundary_vertices=jax.device_put(boundary_vertices),
        boundary_edges=jax.device_put(boundary_edges),
        boundary_faces=jax.device_put(boundary_faces),
        vertex_global_ids=jax.device_put(vertex_ids),
        edge_global_ids=jax.device_put(edge_ids),
        face_global_ids=jax.device_put(face_ids),
        cell_global_ids=jax.device_put(cell_ids),
        vertex_count=vertex_count,
        edge_count=edge_count,
        face_count=face_count,
        cell_count=cell_count,
        maximum_face_arity=int(np.max(face_sizes)),
        maximum_cell_faces=int(np.max(cell_face_counts)),
        maximum_cell_vertices=int(np.max(cell_vertex_counts)),
    )


def polyhedral_connectivity(
    cells: Sequence[Sequence[ConvertibleToArray] | tuple[str, ConvertibleToArray]],
    vertex_count: int,
    /,
    *,
    vertex_global_ids: ArrayLike | None = None,
    edge_global_ids: ArrayLike | None = None,
    face_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> PolyhedralConnectivity:
    """Build exact oriented incidence from standard cells or explicit face loops."""

    vertices = int(vertex_count)
    if vertices <= 0:
        raise ValueError("vertex_count must be positive.")
    entries = tuple(cells)
    native_entries = all(
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], str)
        and entry[0] in _NATIVE_POLYHEDRAL_KINDS
        and entry[1] is not None
        for entry in entries
    )
    # ``native_entries`` already proved every kind a string; the filter narrows.
    standard: tuple[tuple[str, np.ndarray], ...] = (
        tuple(
            (kind, np.asarray(entry[1], dtype=np.int32))
            for entry in entries
            if isinstance(kind := entry[0], str)
        )
        if native_entries
        else ()
    )
    if (
        all(
            values.ndim == 2 and values.shape[1] == _POLYHEDRAL_CELL_ARITIES[kind]
            for kind, values in standard
        )
        and any(values.shape[0] for _, values in standard)
        and meshcore_available()
    ):
        native = _native_standard_connectivity(
            tuple((kind, values) for kind, values in standard if values.shape[0]),
            vertices,
            vertex_global_ids,
            edge_global_ids,
            face_global_ids,
            cell_global_ids,
        )
        if native is not None:
            return native
    cell_face_counts, loop_lengths, explicit_loops, loop_values = _polyhedral_face_loops(
        entries, vertices
    )
    return _polyhedral_loop_connectivity(
        cell_face_counts,
        loop_lengths,
        explicit_loops,
        loop_values,
        vertices,
        vertex_global_ids=vertex_global_ids,
        edge_global_ids=edge_global_ids,
        face_global_ids=face_global_ids,
        cell_global_ids=cell_global_ids,
    )


def _native_packed_connectivity(
    cell_face_counts: np.ndarray,
    loop_lengths: np.ndarray,
    loop_values: np.ndarray,
    vertex_count: int,
    vertex_global_ids: ArrayLike | None,
    edge_global_ids: ArrayLike | None,
    face_global_ids: ArrayLike | None,
    cell_global_ids: ArrayLike | None,
    /,
) -> PolyhedralConnectivity | None:
    """Native connectivity of arbitrary packed face loops when valid and monotonic."""
    if vertex_global_ids is None:
        vertex_ids = np.arange(vertex_count, dtype=np.int64)
    else:
        vertex_ids = np.asarray(vertex_global_ids, dtype=np.int64)
        if (
            vertex_ids.shape != (vertex_count,)
            or (vertex_count > 0 and int(vertex_ids[0]) < 0)
            or np.any(vertex_ids[1:] <= vertex_ids[:-1])
        ):
            return None
    tables = packed_polyhedral_mesh_entities(
        cell_face_counts, loop_lengths, loop_values, vertex_count
    )
    if tables is None:
        return None
    cell_count = cell_face_counts.size
    cell_ids = _resolved_entity_ids("cell_global_ids", cell_global_ids, cell_count)
    owners = tables.face_owner_loops.astype(np.int64)
    neighbors = tables.face_neighbor_loops.astype(np.int64)
    face_count = owners.size
    edge_count = tables.edges.shape[0]
    shared = neighbors >= 0
    cell_face_offsets = _csr_offsets(cell_face_counts)
    loop_cells = np.repeat(np.arange(cell_count, dtype=np.int64), cell_face_counts)
    loop_locals = (
        np.arange(tables.loop_faces.size, dtype=np.int64) - cell_face_offsets[loop_cells]
    )
    owner = loop_cells[owners].astype(np.int32)
    owner_local = loop_locals[owners].astype(np.int32)
    neighbor = np.full((face_count,), -1, dtype=np.int32)
    neighbor[shared] = loop_cells[neighbors[shared]]
    neighbor_local = np.full((face_count,), -1, dtype=np.int32)
    neighbor_local[shared] = loop_locals[neighbors[shared]]
    counts = (1 + shared).astype(np.int32)
    boundary_faces = ~shared
    face_offsets = tables.face_vertex_offsets.astype(np.int64)
    face_sizes = np.diff(face_offsets)
    face_values = tables.face_vertex_values
    face_edges = tables.face_edge_values
    boundary_sides = np.repeat(boundary_faces, face_sizes)
    boundary_edges = np.zeros((edge_count,), dtype=np.bool_)
    boundary_edges[face_edges[boundary_sides]] = True
    boundary_vertices = np.zeros((vertex_count,), dtype=np.bool_)
    boundary_vertices[face_values[boundary_sides]] = True
    face_entries = np.repeat(np.arange(face_count, dtype=np.int64), face_sizes)
    face_positions = (
        np.arange(face_values.size, dtype=np.int64) - face_offsets[face_entries]
    )
    following = face_values[
        face_offsets[face_entries] + (face_positions + 1) % face_sizes[face_entries]
    ]
    face_edge_sign_values = np.where(face_values < following, 1.0, -1.0)
    if edge_global_ids is None:
        edge_ids = np.empty((edge_count,), dtype=np.int64)
        edge_ids[tables.edge_order] = np.arange(edge_count, dtype=np.int64)
    else:
        edge_ids = _resolved_entity_ids("edge_global_ids", edge_global_ids, edge_count)
    if face_global_ids is None:
        face_ids = np.empty((face_count,), dtype=np.int64)
        face_ids[tables.face_order] = np.arange(face_count, dtype=np.int64)
    else:
        face_ids = _resolved_entity_ids("face_global_ids", face_global_ids, face_count)
    cell_vertex_counts = np.diff(tables.cell_vertex_offsets)
    return PolyhedralConnectivity(
        edges=jax.device_put(tables.edges),
        face_vertex_offsets=jax.device_put(tables.face_vertex_offsets),
        face_vertex_values=jax.device_put(face_values),
        face_edge_offsets=jax.device_put(tables.face_vertex_offsets),
        face_edge_values=jax.device_put(face_edges),
        face_edge_sign_values=jax.device_put(face_edge_sign_values),
        cell_face_offsets=jax.device_put(cell_face_offsets),
        cell_face_values=jax.device_put(tables.loop_faces),
        cell_face_sign_values=jax.device_put(tables.loop_signs.astype(np.float64)),
        cell_vertex_offsets=jax.device_put(tables.cell_vertex_offsets),
        cell_vertex_values=jax.device_put(tables.cell_vertex_values),
        face_owner=jax.device_put(owner),
        face_neighbor=jax.device_put(neighbor),
        face_owner_local=jax.device_put(owner_local),
        face_neighbor_local=jax.device_put(neighbor_local),
        face_cell_counts=jax.device_put(counts),
        boundary_vertices=jax.device_put(boundary_vertices),
        boundary_edges=jax.device_put(boundary_edges),
        boundary_faces=jax.device_put(boundary_faces),
        vertex_global_ids=jax.device_put(vertex_ids),
        edge_global_ids=jax.device_put(edge_ids),
        face_global_ids=jax.device_put(face_ids),
        cell_global_ids=jax.device_put(cell_ids),
        vertex_count=vertex_count,
        edge_count=edge_count,
        face_count=face_count,
        cell_count=cell_count,
        maximum_face_arity=int(np.max(face_sizes)),
        maximum_cell_faces=int(np.max(cell_face_counts)),
        maximum_cell_vertices=int(np.max(cell_vertex_counts)),
    )


def _polyhedral_loop_connectivity(
    cell_face_counts: np.ndarray,
    loop_lengths: np.ndarray,
    explicit_loops: np.ndarray,
    loop_values: np.ndarray,
    vertex_count: int,
    /,
    *,
    vertex_global_ids: ArrayLike | None = None,
    edge_global_ids: ArrayLike | None = None,
    face_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> PolyhedralConnectivity:
    """Build exact oriented incidence from packed face-loop occurrences.

    Cell ``c`` owns the next ``cell_face_counts[c]`` loops in order; loop ``i``
    holds the next ``loop_lengths[i]`` entries of ``loop_values`` (length ``-1``
    marks a malformed explicit loop with no entries); ``explicit_loops`` marks
    the loops given explicitly rather than by a standard cell kind.
    """

    vertices = int(vertex_count)
    cell_count = cell_face_counts.size
    if cell_count == 0:
        raise ValueError("At least one polyhedral cell is required.")
    if meshcore_available():
        native = _native_packed_connectivity(
            cell_face_counts,
            loop_lengths,
            loop_values,
            vertices,
            vertex_global_ids,
            edge_global_ids,
            face_global_ids,
            cell_global_ids,
        )
        if native is not None:
            return native
    vertex_ids = _resolved_entity_ids("vertex_global_ids", vertex_global_ids, vertices)
    cell_ids = _resolved_entity_ids("cell_global_ids", cell_global_ids, cell_count)

    loop_sizes = np.maximum(loop_lengths, 0)
    loop_offsets = np.zeros((loop_sizes.size + 1,), dtype=np.int64)
    np.cumsum(loop_sizes, out=loop_offsets[1:])
    loop_cells = np.repeat(np.arange(cell_count, dtype=np.int64), cell_face_counts)
    entry_loops = np.repeat(np.arange(loop_sizes.size, dtype=np.int64), loop_sizes)
    entry_positions = (
        np.arange(loop_values.size, dtype=np.int64) - loop_offsets[entry_loops]
    )
    canonical, loop_signs = _canonical_face_loops(
        loop_offsets, loop_values, entry_loops, entry_positions
    )
    loop_faces, face_loops = _canonical_loop_faces(loop_offsets, canonical)
    cell_vertex_counts, cell_vertex_values = _cell_vertex_rows(
        loop_cells[entry_loops], loop_values, cell_count
    )
    defect = _first_polyhedral_cell_defect(
        cell_face_counts,
        cell_vertex_counts,
        loop_cells,
        _polyhedral_loop_defects(
            loop_lengths,
            explicit_loops,
            loop_offsets,
            loop_cells,
            loop_faces,
            loop_values,
            entry_loops,
            vertices,
        ),
        _open_shell_cells(
            loop_cells,
            loop_offsets,
            loop_values,
            entry_loops,
            entry_positions,
            cell_count,
        ),
    )
    if defect is not None:
        raise ValueError(defect)

    face_count = face_loops.size
    counts = np.bincount(loop_faces, minlength=face_count).astype(np.int32)
    if np.any(counts > 2):
        raise ValueError("Polyhedral cells must be face-manifold.")
    cell_face_sign_values = loop_signs.astype(np.float64)
    orientation = np.bincount(
        loop_faces, weights=cell_face_sign_values, minlength=face_count
    )
    if np.any((counts == 2) & (np.abs(orientation) == 2.0)):
        raise ValueError("Shared polyhedral faces must have opposite orientation.")

    face_sizes = loop_sizes[face_loops]
    face_vertex_offsets = _csr_offsets(face_sizes)
    face_entries = np.repeat(np.arange(face_count, dtype=np.int64), face_sizes)
    face_positions = (
        np.arange(face_entries.size, dtype=np.int64) - face_vertex_offsets[face_entries]
    )
    face_vertex_values = canonical[
        loop_offsets[face_loops][face_entries] + face_positions
    ]
    following = face_vertex_values[
        face_vertex_offsets[face_entries]
        + (face_positions + 1) % face_sizes[face_entries]
    ]
    side_keys = np.stack(
        (
            np.minimum(face_vertex_values, following),
            np.maximum(face_vertex_values, following),
        ),
        axis=1,
    )
    face_edge_groups, edge_sides = _first_appearance_groups(side_keys)
    edges = side_keys[edge_sides]
    face_edge_values = face_edge_groups.astype(np.int32)
    face_edge_sign_values = np.where(face_vertex_values < following, 1.0, -1.0)

    cell_face_offsets = _csr_offsets(cell_face_counts)
    loop_locals = (
        np.arange(loop_faces.size, dtype=np.int64) - cell_face_offsets[loop_cells]
    )
    face_occurrence_starts = _csr_offsets(counts)[:-1]
    face_occurrences = np.argsort(loop_faces, kind="stable")
    owner_loops = face_occurrences[face_occurrence_starts]
    shared = counts == 2
    neighbor_loops = face_occurrences[face_occurrence_starts[shared] + 1]
    owner = loop_cells[owner_loops].astype(np.int32)
    owner_local = loop_locals[owner_loops].astype(np.int32)
    neighbor = np.full((face_count,), -1, dtype=np.int32)
    neighbor[shared] = loop_cells[neighbor_loops]
    neighbor_local = np.full((face_count,), -1, dtype=np.int32)
    neighbor_local[shared] = loop_locals[neighbor_loops]
    boundary_faces = counts == 1
    boundary_sides = np.repeat(boundary_faces, face_sizes)
    boundary_edges = np.zeros((edges.shape[0],), dtype=np.bool_)
    boundary_edges[face_edge_values[boundary_sides]] = True
    boundary_vertices = np.zeros((vertices,), dtype=np.bool_)
    boundary_vertices[face_vertex_values[boundary_sides]] = True

    edge_ids = (
        _canonical_entity_ids(np.sort(vertex_ids[edges], axis=1))
        if edge_global_ids is None
        else _resolved_entity_ids("edge_global_ids", edge_global_ids, edges.shape[0])
    )
    global_vertices = vertex_ids[face_vertex_values]
    face_keys = global_vertices[
        _row_order(np.stack((face_entries, global_vertices), axis=1))
    ]
    face_ids = (
        _canonical_entity_ids(
            _variable_row_ranks(face_vertex_offsets, face_keys)[:, None]
        )
        if face_global_ids is None
        else _resolved_entity_ids("face_global_ids", face_global_ids, face_count)
    )
    return PolyhedralConnectivity(
        edges=jnp.asarray(edges),
        face_vertex_offsets=jnp.asarray(face_vertex_offsets),
        face_vertex_values=jnp.asarray(face_vertex_values),
        face_edge_offsets=jnp.asarray(face_vertex_offsets),
        face_edge_values=jnp.asarray(face_edge_values),
        face_edge_sign_values=jnp.asarray(face_edge_sign_values),
        cell_face_offsets=jnp.asarray(cell_face_offsets),
        cell_face_values=jnp.asarray(loop_faces.astype(np.int32)),
        cell_face_sign_values=jnp.asarray(cell_face_sign_values),
        cell_vertex_offsets=jnp.asarray(_csr_offsets(cell_vertex_counts)),
        cell_vertex_values=jnp.asarray(cell_vertex_values),
        face_owner=jnp.asarray(owner),
        face_neighbor=jnp.asarray(neighbor),
        face_owner_local=jnp.asarray(owner_local),
        face_neighbor_local=jnp.asarray(neighbor_local),
        face_cell_counts=jnp.asarray(counts),
        boundary_vertices=jnp.asarray(boundary_vertices),
        boundary_edges=jnp.asarray(boundary_edges),
        boundary_faces=jnp.asarray(boundary_faces),
        vertex_global_ids=jnp.asarray(vertex_ids),
        edge_global_ids=jnp.asarray(edge_ids),
        face_global_ids=jnp.asarray(face_ids),
        cell_global_ids=jnp.asarray(cell_ids),
        vertex_count=vertices,
        edge_count=edges.shape[0],
        face_count=face_count,
        cell_count=cell_count,
        maximum_face_arity=int(np.max(face_sizes)),
        maximum_cell_faces=int(np.max(cell_face_counts)),
        maximum_cell_vertices=int(np.max(cell_vertex_counts)),
    )


def polyhedral_cell_complex(
    value: (
        PolyhedralConnectivity
        | Sequence[Sequence[ConvertibleToArray]]
        | Sequence[tuple[str, ConvertibleToArray]]
    ),
    vertex_count: int | None = None,
    /,
    *,
    vertex_global_ids: ArrayLike | None = None,
    edge_global_ids: ArrayLike | None = None,
    face_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> CellComplexTopology:
    """Build the validated 0→1→2→3 complex for polyhedral cells."""

    if isinstance(value, PolyhedralConnectivity):
        if (
            vertex_count is not None
            or vertex_global_ids is not None
            or edge_global_ids is not None
            or face_global_ids is not None
            or cell_global_ids is not None
        ):
            raise ValueError(
                "Connectivity-backed polyhedral topology already owns its entity IDs."
            )
        connectivity = value
    else:
        if vertex_count is None:
            raise TypeError("vertex_count is required for polyhedral cell definitions.")
        connectivity = polyhedral_connectivity(
            value,
            vertex_count,
            vertex_global_ids=vertex_global_ids,
            edge_global_ids=edge_global_ids,
            face_global_ids=face_global_ids,
            cell_global_ids=cell_global_ids,
        )
    edges = np.asarray(connectivity.edges, dtype=np.int32)
    face_edges = np.asarray(connectivity.face_edge_values, dtype=np.int32)
    face_edge_counts = np.diff(np.asarray(connectivity.face_edge_offsets, dtype=np.int32))
    cell_faces = np.asarray(connectivity.cell_face_values, dtype=np.int32)
    cell_face_counts = np.diff(np.asarray(connectivity.cell_face_offsets, dtype=np.int32))
    vertex_entities = EntitySet(
        "vertices",
        0,
        connectivity.vertex_global_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_vertices),),
    )
    edge_entities = EntitySet(
        "edges",
        1,
        connectivity.edge_global_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_edges),),
    )
    face_entities = EntitySet(
        "faces",
        2,
        connectivity.face_global_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_faces),),
    )
    cell_entities = EntitySet(
        "cells",
        3,
        connectivity.cell_global_ids,
        subsets=(
            EntitySubset(
                "boundary", np.zeros((connectivity.cell_count,), dtype=np.bool_)
            ),
        ),
    )
    entity_sets = (vertex_entities, edge_entities, face_entities, cell_entities)
    routes = (
        (
            edges.reshape((-1,)),
            np.repeat(np.arange(connectivity.edge_count, dtype=np.int32), 2),
            np.tile(np.asarray([-1.0, 1.0]), connectivity.edge_count),
        ),
        (
            face_edges,
            np.repeat(
                np.arange(connectivity.face_count, dtype=np.int32), face_edge_counts
            ),
            np.asarray(connectivity.face_edge_sign_values),
        ),
        (
            cell_faces,
            np.repeat(
                np.arange(connectivity.cell_count, dtype=np.int32), cell_face_counts
            ),
            np.asarray(connectivity.cell_face_sign_values),
        ),
    )
    ranks = (
        tuple(
            _dense_ranks(np.asarray(entity_set.entity_ids)) for entity_set in entity_sets
        )
        if meshcore_available()
        else (None,) * 4
    )
    incidences = []
    for degree, (source, target, signs) in enumerate(routes, start=1):
        lower, upper = ranks[degree - 1], ranks[degree]
        incidences.append(
            OrientedIncidence(
                degree,
                entity_sets[degree - 1],
                entity_sets[degree],
                EdgeRelation(
                    source,
                    target,
                    source_size=entity_sets[degree - 1].count,
                    target_size=entity_sets[degree].count,
                ),
                signs,
                canonical_order=(
                    None
                    if lower is None or upper is None
                    else incidence_order(
                        lower[source],
                        upper[target],
                        signs.astype(np.int8),
                        lower.size,
                        upper.size,
                    )
                ),
            )
        )
    return CellComplexTopology(entity_sets, tuple(incidences))


def tetrahedral_connectivity(
    tetrahedra: ArrayLike,
    vertex_count: int,
    /,
) -> TetrahedralConnectivity:
    """Build canonical oriented connectivity for an affine tetrahedral mesh."""

    vertices = int(vertex_count)
    if vertices < 0:
        raise ValueError("vertex_count must be nonnegative.")
    cells = _validated_cells("tetrahedra", tetrahedra, 4, vertices)
    if cells.shape[0] == 0 and vertices != 0:
        raise ValueError("At least one tetrahedral cell is required.")

    # Local faces enumerate (cell, local face) in scan order, so first-appearance
    # numbering matches a sequential traversal of the cells.
    oriented = cells[:, np.asarray(_POLYHEDRAL_FACE_ROUTES["tetrahedron"])].reshape(
        (-1, 3)
    )
    first, second, third = oriented.T
    inversions = (first > second).astype(np.int8) + (first > third) + (second > third)
    side_signs = np.where(inversions % 2 == 1, -1.0, 1.0)
    side_keys = np.sort(oriented, axis=1)
    side_faces, face_sides = _first_appearance_groups(side_keys)
    counts = np.bincount(side_faces, minlength=face_sides.size).astype(np.int32)
    if np.any(counts > 2):
        raise ValueError("Tetrahedral cells must be face-manifold.")
    orientation = np.bincount(side_faces, weights=side_signs, minlength=counts.size)
    if np.any((counts == 2) & (np.abs(orientation) == 2.0)):
        raise ValueError("Shared tetrahedral faces must have opposite orientation.")

    faces = side_keys[face_sides]
    # A face contributes its edges (0, 1), (0, 2), (1, 2) when first seen.
    face_edge_keys = faces[:, np.asarray(((0, 1), (0, 2), (1, 2)))].reshape((-1, 2))
    edge_groups, edge_keys = _first_appearance_groups(face_edge_keys)
    edges = face_edge_keys[edge_keys]
    # The boundary (1, 2), (2, 0), (0, 1) of a sorted face has signs (+, -, +).
    face_edges = edge_groups.reshape((-1, 3))[:, ::-1].astype(np.int32)
    face_edge_signs = np.tile(np.asarray((1.0, -1.0, 1.0)), (faces.shape[0], 1))
    cell_faces = side_faces.reshape((-1, 4)).astype(np.int32)
    cell_face_signs = side_signs.reshape((-1, 4))
    boundary_faces = counts == 1
    boundary_edges = np.zeros((edges.shape[0],), dtype=np.bool_)
    boundary_edges[face_edges[boundary_faces].reshape((-1,))] = True
    boundary_vertices = np.zeros((vertices,), dtype=np.bool_)
    boundary_vertices[faces[boundary_faces].reshape((-1,))] = True
    return TetrahedralConnectivity(
        edges=jax.device_put(edges),
        faces=jax.device_put(faces),
        face_edges=jax.device_put(face_edges),
        face_edge_signs=jax.device_put(face_edge_signs),
        cell_faces=jax.device_put(cell_faces),
        cell_face_signs=jax.device_put(cell_face_signs),
        face_cell_counts=jax.device_put(counts),
        boundary_vertices=jax.device_put(boundary_vertices),
        boundary_edges=jax.device_put(boundary_edges),
        boundary_faces=jax.device_put(boundary_faces),
        vertex_count=vertices,
        cell_count=cells.shape[0],
    )


def tetrahedral_cell_complex(
    tetrahedra: ArrayLike,
    vertex_count: int,
    /,
    *,
    vertex_global_ids: ArrayLike | None = None,
    edge_global_ids: ArrayLike | None = None,
    face_global_ids: ArrayLike | None = None,
    cell_global_ids: ArrayLike | None = None,
) -> CellComplexTopology:
    """Build the validated 0→1→2→3 complex for tetrahedral cells."""

    return _tetrahedral_complex(
        tetrahedral_connectivity(tetrahedra, vertex_count),
        vertex_global_ids=vertex_global_ids,
        edge_global_ids=edge_global_ids,
        face_global_ids=face_global_ids,
        cell_global_ids=cell_global_ids,
    )


def _tetrahedral_complex(
    connectivity: TetrahedralConnectivity,
    /,
    *,
    vertex_global_ids: ArrayLike | None,
    edge_global_ids: ArrayLike | None,
    face_global_ids: ArrayLike | None,
    cell_global_ids: ArrayLike | None,
) -> CellComplexTopology:
    edges = np.asarray(connectivity.edges, dtype=np.int32)
    faces = np.asarray(connectivity.faces, dtype=np.int32)
    face_edges = np.asarray(connectivity.face_edges, dtype=np.int32)
    cell_faces = np.asarray(connectivity.cell_faces, dtype=np.int32)
    cell_count = connectivity.cell_count
    vertex_ids = _resolved_entity_ids(
        "vertex_global_ids", vertex_global_ids, connectivity.vertex_count
    )
    cell_ids_global = _resolved_entity_ids("cell_global_ids", cell_global_ids, cell_count)
    edge_ids_global = (
        _canonical_entity_ids(np.sort(vertex_ids[edges], axis=1))
        if edge_global_ids is None
        else _resolved_entity_ids("edge_global_ids", edge_global_ids, edges.shape[0])
    )
    face_ids_global = (
        _canonical_entity_ids(np.sort(vertex_ids[faces], axis=1))
        if face_global_ids is None
        else _resolved_entity_ids("face_global_ids", face_global_ids, faces.shape[0])
    )
    vertex_entities = EntitySet(
        "vertices",
        0,
        vertex_ids,
        subsets=(EntitySubset("boundary", connectivity.boundary_vertices),),
    )
    edge_entities = EntitySet(
        "edges",
        1,
        edge_ids_global,
        subsets=(EntitySubset("boundary", connectivity.boundary_edges),),
    )
    face_entities = EntitySet(
        "faces",
        2,
        face_ids_global,
        subsets=(EntitySubset("boundary", connectivity.boundary_faces),),
    )
    cell_entities = EntitySet(
        "cells",
        3,
        cell_ids_global,
        subsets=(EntitySubset("boundary", np.zeros((cell_count,), dtype=np.bool_)),),
    )
    vertex_edge_relation = EdgeRelation(
        edges.reshape((-1,)),
        np.repeat(np.arange(edges.shape[0], dtype=np.int32), 2),
        source_size=connectivity.vertex_count,
        target_size=edges.shape[0],
    )
    edge_face_relation = EdgeRelation(
        face_edges.reshape((-1,)),
        np.repeat(np.arange(faces.shape[0], dtype=np.int32), 3),
        source_size=edges.shape[0],
        target_size=faces.shape[0],
    )
    face_cell_relation = EdgeRelation(
        cell_faces.reshape((-1,)),
        np.repeat(np.arange(cell_count, dtype=np.int32), 4),
        source_size=faces.shape[0],
        target_size=cell_count,
    )
    return CellComplexTopology(
        (vertex_entities, edge_entities, face_entities, cell_entities),
        (
            OrientedIncidence(
                1,
                vertex_entities,
                edge_entities,
                vertex_edge_relation,
                np.tile(np.asarray([-1.0, 1.0]), edges.shape[0]),
            ),
            OrientedIncidence(
                2,
                edge_entities,
                face_entities,
                edge_face_relation,
                np.asarray(connectivity.face_edge_signs).reshape((-1,)),
            ),
            OrientedIncidence(
                3,
                face_entities,
                cell_entities,
                face_cell_relation,
                np.asarray(connectivity.cell_face_signs).reshape((-1,)),
            ),
        ),
    )


def _simplicial_incidence_routes(
    levels: tuple[np.ndarray, ...],
    /,
    *,
    face_routes: Mapping[int, np.ndarray] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Face-to-simplex ``(face row, simplex row, sign)`` routes of each degree.

    ``levels`` are the increasing vertex rows of every degree; simplex row ``r``
    of degree ``k`` routes its faces opposite each vertex in turn, with sign
    ``(-1)^i`` for the face opposite local vertex ``i``. A face absent from the
    level below is refused. ``face_routes`` may supply a degree's face rows
    (one row per simplex of that degree, opposite each local vertex) when the
    caller already located them.
    """
    routes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for degree, upper in enumerate(levels[1:], start=1):
        lower = levels[degree - 1]
        positions = np.arange(degree + 1, dtype=np.int32)
        if face_routes is not None and degree in face_routes:
            source = np.asarray(face_routes[degree], dtype=np.int32).reshape((-1,))
        else:
            face_columns = np.stack(
                [positions[positions != removed] for removed in range(degree + 1)]
            )
            faces = upper[:, face_columns].reshape((-1, degree))
            source = row_positions(lower, faces).astype(np.int32)
        if np.any(source < 0):
            raise ValueError("Simplex family must be face closed.")
        target = np.repeat(np.arange(upper.shape[0], dtype=np.int32), degree + 1)
        signs = np.tile(np.where(positions % 2, -1.0, 1.0), upper.shape[0])
        routes.append((source, target, signs))
    return tuple(routes)


def simplicial_cell_complex(
    simplices: Sequence[ArrayLike],
    /,
    *,
    topology_id: str | None = None,
) -> CellComplexTopology:
    """Build a face-closed simplicial complex in arbitrary dimension.

    Each degree supplies its increasing vertex rows, in the desired cell order.
    Vertex labels are nonnegative integers; they need not be contiguous.
    """
    levels = tuple(np.asarray(level) for level in simplices)
    if not levels:
        raise ValueError("simplices must supply at least the vertex degree.")
    for degree, level in enumerate(levels):
        if level.ndim != 2 or level.shape[1] != degree + 1:
            raise ValueError(f"simplices[{degree}] must have {degree + 1} columns.")
        if not np.issubdtype(level.dtype, np.integer):
            raise TypeError("Simplex vertices must be integers.")
        if np.any(level < 0) or np.any(level[:, 1:] <= level[:, :-1]):
            raise ValueError("Simplex vertices must be nonnegative and increasing.")
        if _has_duplicate_rows(level):
            raise ValueError("Each simplex must appear exactly once per degree.")
    entities = tuple(
        EntitySet(
            f"simplicial_{degree}_cells",
            degree,
            level[:, 0] if degree == 0 else _canonical_entity_ids(level),
        )
        for degree, level in enumerate(levels)
    )
    incidences = tuple(
        OrientedIncidence(
            degree,
            entities[degree - 1],
            entities[degree],
            EdgeRelation(
                source,
                target,
                source_size=levels[degree - 1].shape[0],
                target_size=levels[degree].shape[0],
            ),
            signs,
        )
        for degree, (source, target, signs) in enumerate(
            _simplicial_incidence_routes(levels), start=1
        )
    )
    return CellComplexTopology(entities, incidences, topology_id=topology_id)


def simplicial_cell_geometry(
    topology: CellComplexTopology, /
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Recover ascending vertex-index rows and cell orientation coefficients.

    Vertex indices index the degree-zero coordinate array, not entity IDs.
    Nonsimplicial cells and inconsistent incidence are refused explicitly.
    """
    if not isinstance(topology, CellComplexTopology):
        raise TypeError("Simplex geometry requires CellComplexTopology.")
    rows: list[np.ndarray] = [
        np.arange(topology.entity_sets[0].count, dtype=np.int32)[:, None]
    ]
    orientations: list[np.ndarray] = [
        np.ones(topology.entity_sets[0].count, dtype=np.float64)
    ]
    for degree, incidence in enumerate(topology.incidences, start=1):
        count = topology.entity_sets[degree].count
        valid = np.asarray(incidence.relation.valid, dtype=np.bool_)
        sources = np.asarray(incidence.relation.source_indices)[valid]
        targets = np.asarray(incidence.relation.target_indices)[valid]
        coefficients = np.asarray(incidence.signs)[valid]
        order = np.argsort(targets, kind="stable")
        sources, targets, coefficients = (
            sources[order],
            targets[order],
            coefficients[order],
        )
        if np.any(np.bincount(targets, minlength=count) != degree + 1):
            raise ValueError("Every degree-k simplex must have k+1 distinct faces.")
        faces = sources.reshape((count, degree + 1))
        boundary = coefficients.reshape((count, degree + 1))
        cell_rows = np.empty((count, degree + 1), dtype=np.int32)
        cell_signs = np.empty(count, dtype=np.float64)
        for cell in range(count):
            vertices = np.unique(rows[degree - 1][faces[cell]])
            if vertices.shape != (degree + 1,):
                raise ValueError("Simplex incidence must span k+1 distinct vertices.")
            cell_rows[cell] = vertices
            induced: list[float] = []
            removed_vertices: list[int] = []
            for face, coefficient in zip(faces[cell], boundary[cell], strict=True):
                removed = np.flatnonzero(~np.isin(vertices, rows[degree - 1][face]))
                if removed.size != 1:
                    raise ValueError("Simplex faces must omit exactly one vertex.")
                position = int(removed[0])
                removed_vertices.append(position)
                induced.append(
                    float(coefficient * orientations[degree - 1][face])
                    * (-1.0 if position % 2 else 1.0)
                )
            if len(set(removed_vertices)) != degree + 1 or len(set(induced)) != 1:
                raise ValueError("Simplex boundary orientations are inconsistent.")
            cell_signs[cell] = induced[0]
        rows.append(cell_rows)
        orientations.append(cell_signs)
    return tuple(rows), tuple(orientations)


@final
class CubicalCellComplex(StrictModule, NonTrainableState):
    """Tensor-product cells with explicit orientation-block indexing."""

    topology: CellComplexTopology
    shape: tuple[int, ...] = eqx.field(static=True)
    periodic: tuple[bool, ...] = eqx.field(static=True)
    orientations: tuple[tuple[tuple[int, ...], ...], ...] = eqx.field(static=True)
    orientation_shapes: tuple[tuple[tuple[int, ...], ...], ...] = eqx.field(static=True)
    orientation_offsets: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    cell_multi_indices: tuple[Array, ...]
    route_axes: tuple[Array, ...]


def _cubical_incidence(
    degree: int,
    entities: tuple[EntitySet, ...],
    orientations: tuple[tuple[tuple[int, ...], ...], ...],
    shapes: tuple[tuple[tuple[int, ...], ...], ...],
    offsets: tuple[tuple[int, ...], ...],
    indices: tuple[Array, ...],
    point_counts: tuple[int, ...],
    /,
) -> tuple[OrientedIncidence, Array]:
    source_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    sign_blocks: list[np.ndarray] = []
    axis_blocks: list[np.ndarray] = []
    for block, axes in enumerate(orientations[degree]):
        count = int(np.prod(shapes[degree][block]))
        start = offsets[degree][block]
        coordinates = np.asarray(indices[degree])[start : start + count]
        targets = np.arange(start, start + count, dtype=np.int32)
        sources = np.empty((count, 2 * degree), dtype=np.int32)
        signs = np.empty((count, 2 * degree), dtype=np.float64)
        route_axes = np.empty((count, 2 * degree), dtype=np.int32)
        for position, axis in enumerate(axes):
            lower_axes = axes[:position] + axes[position + 1 :]
            lower_block = orientations[degree - 1].index(lower_axes)
            lower_shape = shapes[degree - 1][lower_block]
            lower_start = offsets[degree - 1][lower_block]
            high = coordinates.copy()
            high[:, axis] = (high[:, axis] + 1) % point_counts[axis]
            sources[:, 2 * position] = lower_start + np.ravel_multi_index(
                coordinates.T, lower_shape
            )
            sources[:, 2 * position + 1] = lower_start + np.ravel_multi_index(
                high.T, lower_shape
            )
            signs[:, 2 * position] = -1.0 if position % 2 == 0 else 1.0
            signs[:, 2 * position + 1] = -signs[:, 2 * position]
            route_axes[:, 2 * position : 2 * position + 2] = axis
        source_blocks.append(sources.reshape(-1))
        target_blocks.append(np.repeat(targets, 2 * degree))
        sign_blocks.append(signs.reshape(-1))
        axis_blocks.append(route_axes.reshape(-1))
    relation = EdgeRelation(
        np.concatenate(source_blocks),
        np.concatenate(target_blocks),
        source_size=entities[degree - 1].count,
        target_size=entities[degree].count,
    )
    return (
        OrientedIncidence(
            degree,
            entities[degree - 1],
            entities[degree],
            relation,
            np.concatenate(sign_blocks),
        ),
        jnp.asarray(np.concatenate(axis_blocks)),
    )


def cubical_cell_complex(
    shape: Sequence[int],
    /,
    *,
    periodic: bool | Sequence[bool] = False,
) -> CubicalCellComplex:
    """Build an n-D cubical complex from point counts, not interval counts.

    Cells are orientation-major, then C-order within each orientation block.
    Periodic axes have as many intervals as points; others have one fewer.
    """
    point_counts = tuple(shape)
    periodic_axes = (
        (periodic,) * len(point_counts) if isinstance(periodic, bool) else tuple(periodic)
    )
    if len(periodic_axes) != len(point_counts) or any(
        not isinstance(value, bool) for value in periodic_axes
    ):
        raise ValueError("periodic must contain one Boolean per axis.")
    if not point_counts or any(
        not isinstance(count, int)
        or isinstance(count, bool)
        or count < (1 if wraps else 2)
        for count, wraps in zip(point_counts, periodic_axes, strict=True)
    ):
        raise ValueError(
            "Point counts must be positive, and nonperiodic counts at least two."
        )
    dimension = len(point_counts)
    orientations = tuple(
        tuple(combinations(range(dimension), degree)) for degree in range(dimension + 1)
    )
    shapes = tuple(
        tuple(
            tuple(
                count if periodic_axes[axis] or axis not in axes else count - 1
                for axis, count in enumerate(point_counts)
            )
            for axes in degree_axes
        )
        for degree_axes in orientations
    )
    offsets = tuple(
        tuple(
            int(value)
            for value in np.concatenate(
                (
                    np.zeros(1, dtype=np.int64),
                    np.cumsum([np.prod(s) for s in degree_shapes])[:-1],
                )
            )
        )
        for degree_shapes in shapes
    )
    indices = tuple(
        jnp.asarray(
            np.concatenate(
                [
                    np.indices(block_shape, dtype=np.int32).reshape((dimension, -1)).T
                    for block_shape in degree_shapes
                ]
            )
        )
        for degree_shapes in shapes
    )
    entities = tuple(
        EntitySet(
            f"structured_{degree}_cells",
            degree,
            np.arange(index.shape[0], dtype=np.int64),
        )
        for degree, index in enumerate(indices)
    )
    routes = tuple(
        _cubical_incidence(
            degree, entities, orientations, shapes, offsets, indices, point_counts
        )
        for degree in range(1, dimension + 1)
    )
    return CubicalCellComplex(
        topology=CellComplexTopology(entities, tuple(route[0] for route in routes)),
        shape=point_counts,
        periodic=periodic_axes,
        orientations=orientations,
        orientation_shapes=shapes,
        orientation_offsets=offsets,
        cell_multi_indices=indices,
        route_axes=tuple(route[1] for route in routes),
    )


__all__ = [
    "CubicalCellComplex",
    "cubical_cell_complex",
    "simplicial_cell_complex",
    "simplicial_cell_geometry",
    "PolygonalConnectivity",
    "IntervalConnectivity",
    "interval_cell_complex",
    "interval_connectivity",
    "PolyhedralConnectivity",
    "PolyhedralWorksets",
    "prepare_polyhedral_worksets",
    "TetrahedralConnectivity",
    "polygonal_cell_complex",
    "polygonal_connectivity",
    "polyhedral_cell_complex",
    "polyhedral_connectivity",
    "tetrahedral_cell_complex",
    "tetrahedral_connectivity",
]
