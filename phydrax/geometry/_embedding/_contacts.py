#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Nonperiodic and periodic contact orchestration for global cell embeddings."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..._bvh import bvh_overlap_pair_blocks, prepare_bvh
from ...discretization._cell_geometry import (
    _coordinate_coefficient_identity,
    CellGeometrySpec,
)
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import Expression
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...discretization._periodic_topology import PeriodicMeshTopology
from .._embedding_cells import EmbeddingCell, UnsupportedEmbeddingMap
from .._embedding_state import MeshCertificateFinding
from .._restricted_embedding import restriction_trace_equal, TracePointValues
from .._separating_normals import CellShadow
from .._stratum_subdivision import (
    glued_face_monotone,
    glued_facet_monotone,
    StratumSubdivisionCache,
    subdivided_stratum_separation,
    subdivided_stratum_separations,
)
from ._filters import (
    _PlanarTriangleFilter,
    _SpatialTriangleFilter,
    _VertexConeFilter,
    _VolumePieceFilter,
)
from ._separation import (
    _adjacent_root_contact,
    _exact_image_box_separation,
    _prism_shared_facet_boundary_separation,
    _root_chart_contact,
    _shared_curved_facet_separation,
    _shared_edge_cone_separation,
    _shared_edge_separation,
    _shared_facet_separation,
    _shared_vertex_separation,
    _straight_planar_polygon,
    _stratum_residuals,
    _strict_image_separation,
    _VertexResidualFrame,
)
from ._strata import (
    _cell_simplices,
    _common_corner_keys,
    _native_volume_tetrahedra,
    _PairStratum,
    _piece_contacts,
    _planar_faced_chart_cell,
    _plane_side_shared_contacts,
    _point3,
    _retained_root_charts,
    _RootChart,
)


type _PieceList = list[tuple[tuple[tuple[ExactScalar, ...], ...], ...] | None]


@dataclass(slots=True)
class _NonperiodicContactContext:
    """Proof-local state retained across BVH blocks of one contact proof."""

    mesh: CellMesh
    original_cells: tuple[EmbeddingCell, ...]
    cells: tuple[EmbeddingCell, ...]
    simplices: _PieceList
    root_charts: tuple[_RootChart | None, ...]
    injective_cells: set[int] | None
    proof_values: list[str] | None
    findings: list[MeshCertificateFinding]
    vertex_sets: dict[int, frozenset[int]]
    separated_roots: dict[tuple[int, int], bool] = field(default_factory=dict)
    stratum_sources: dict[tuple[int, ...], int] = field(default_factory=dict)
    vertex_frames: dict[tuple[int, int], _VertexResidualFrame | None] = field(
        default_factory=dict
    )
    straight_polygons: dict[
        int,
        tuple[EmbeddingCell, tuple[tuple[tuple[ExactScalar, ...], ...], ...]] | None,
    ] = field(default_factory=dict)
    point_ids: dict[tuple[ExactScalar, ...], int] = field(default_factory=dict)
    piece_point_ids: dict[int, tuple[tuple[int, ...], ...]] = field(default_factory=dict)

    def corner_ids(
        self, pieces: tuple[tuple[tuple[ExactScalar, ...], ...], ...], /
    ) -> tuple[tuple[int, ...], ...]:
        found = self.piece_point_ids.get(id(pieces))
        if found is None:
            found = tuple(
                tuple(
                    self.point_ids.setdefault(point, len(self.point_ids))
                    for point in piece
                )
                for piece in pieces
            )
            self.piece_point_ids[id(pieces)] = found
        return found

    def straight_polygon(
        self, index: int, /
    ) -> tuple[EmbeddingCell, tuple[tuple[tuple[ExactScalar, ...], ...], ...]] | None:
        if index not in self.straight_polygons:
            self.straight_polygons[index] = _straight_planar_polygon(
                self.cells[index], self.simplices[index]
            )
        return self.straight_polygons[index]


@dataclass(slots=True)
class _BlockContactCaches:
    """Bounded per-block and per-64-pair caches for exact narrow-phase proofs."""

    subdivision_cache: StratumSubdivisionCache
    shadows: dict[int, CellShadow | None] = field(default_factory=dict)
    stratum_residuals: dict[tuple[int, ...], tuple[Expression, ...] | None] = field(
        default_factory=dict
    )
    trace_cache: dict[tuple[int, tuple[int, ...]], tuple[Expression, ...] | None] = field(
        default_factory=dict
    )
    trace_values: TracePointValues = field(default_factory=dict)

    def reset_pair_caches(self) -> None:
        self.shadows.clear()
        self.stratum_residuals.clear()
        self.trace_cache.clear()
        self.trace_values.clear()
        self.subdivision_cache = self.subdivision_cache.renewed()


@dataclass(frozen=True, slots=True)
class _BlockScreenResult:
    """Block-level broad-phase filter verdicts and residual candidate pairs."""

    first_block: NDArray[np.intp]
    second_block: NDArray[np.intp]
    piece_certificates: dict[tuple[int, int], NDArray[np.bool_]]
    declared_pairs: set[tuple[int, int]]
    vertex_cones: NDArray[np.bool_]
    fast_vertices: NDArray[np.bool_]
    fast_disjoint: NDArray[np.bool_]
    fast_edges: NDArray[np.bool_]
    fast_curved_edges: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _BatchStratumPrep:
    """Block-level shared-stratum keys and batched subdivision proofs."""

    shared_keys: tuple[tuple[int, ...], ...]
    prepared_pairs: set[int]
    prepared_residuals: dict[int, tuple[Expression, ...] | None]
    batched: dict[int, tuple[int, int] | None]


def _prepare_nonperiodic_contact_cells(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    original_cells: tuple[EmbeddingCell, ...],
    proof_values: list[str] | None,
    injective_cells: set[int] | None,
    participants: NDArray[np.bool_] | None,
    /,
) -> tuple[
    tuple[EmbeddingCell, ...],
    _PieceList,
    list[MeshCertificateFinding],
    tuple[_RootChart | None, ...],
]:
    """Planarize eligible straight-faced cells, decompose simplices, and load root charts."""
    contact_cells: list[EmbeddingCell] = []
    simplices: _PieceList = []
    findings: list[MeshCertificateFinding] = []
    # Straight non-simplex solids decomposed below share one native exact pass.
    native_rows = tuple(
        index
        for index, cell in enumerate(original_cells)
        if cell.dimension == 3
        and cell.kind not in ("tetrahedron", "simplex:3")
        and (cell.affine or not cell.coordinates)
        and (participants is None or participants[index] or cell.kind == "polyhedron")
    )
    native_tetrahedra = dict(
        zip(
            native_rows,
            _native_volume_tetrahedra(
                tuple(original_cells[index] for index in native_rows)
            ),
            strict=True,
        )
    )
    for index, cell in enumerate(original_cells):
        if (
            participants is not None
            and not participants[index]
            and cell.kind != "polyhedron"
        ):
            # No pair of this cell is stated and it owes no decomposition.
            contact_cells.append(cell)
            simplices.append(None)
            continue
        if not cell.affine and cell.coordinates and cell.dimension == 3:
            # Whole-map injectivity and exact face images justify replacing
            # the physical image by its planar-faced solid for contacts only.
            straight = _planar_faced_chart_cell(
                cell,
                cell.coordinates,
                physical_map_injective=(
                    injective_cells is not None and index in injective_cells
                ),
            )
            if straight is not None:
                try:
                    pieces = _cell_simplices(straight)
                except (ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
                    pass
                else:
                    contact_cells.append(straight)
                    simplices.append(pieces)
                    if proof_values is not None:
                        proof_values.append(
                            f"cell:{cell.global_id}:injective-map-exact-planar-face-image"
                        )
                    continue
        contact_cells.append(cell)
        if not cell.affine and cell.coordinates:
            simplices.append(None)
            continue
        native = native_tetrahedra.get(index)
        try:
            if isinstance(native, str):
                raise UnsupportedEmbeddingMap(native)
            simplices.append(native if native is not None else _cell_simplices(cell))
        except (ValueError, ZeroDivisionError) as error:
            simplices.append(None)
            # A vertex-defined polyhedron has no Jacobian; its exact star
            # decomposition is its local degree-one premise, which the global
            # degree route may not discharge.
            findings.append(
                MeshCertificateFinding(
                    "polyhedral_cell_decomposition"
                    if cell.kind == "polyhedron"
                    else "exact_cell_contact_preparation",
                    "unresolved",
                    "cell",
                    (cell.global_id,),
                    detail=str(error),
                )
            )
    cells = tuple(contact_cells)
    # Exact root preparation is unnecessary when all mapped images were
    # independently reduced to planar-faced solids.
    root_charts = (
        _retained_root_charts(mesh, geometry, original_cells)
        if any(not cell.affine and cell.coordinates for cell in cells)
        else tuple(None for _ in cells)
    )
    return cells, simplices, findings, root_charts


def _iter_contact_blocks(
    cells: tuple[EmbeddingCell, ...],
    participants: NDArray[np.bool_] | None,
    /,
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield bounded 1024-pair chunks from BVH broad-phase overlap blocks."""
    stated = (
        np.arange(len(cells), dtype=np.intp)
        if participants is None
        else np.flatnonzero(participants)
    )
    if not stated.size:
        return
    lower = np.asarray([cells[index].image_lower for index in stated], dtype=np.float64)
    upper = np.asarray([cells[index].image_upper for index in stated], dtype=np.float64)
    tree = prepare_bvh(lower, upper)
    # A BVH block may contain a million candidate cell pairs. Piece filtering
    # expands each pair into up to the product of its tetrahedra; bound
    # temporary storage without omitting or repricing any pair.
    for left, right in bvh_overlap_pair_blocks(tree, tree, include_touching=True):
        left, right = stated[left], stated[right]
        for start in range(0, left.size, 1024):
            yield left[start : start + 1024], right[start : start + 1024]


def _screen_contact_block(
    first_block: NDArray[np.intp],
    second_block: NDArray[np.intp],
    topological_dimension: int,
    curved_cells: NDArray[np.bool_],
    no_root: NDArray[np.bool_],
    piece_filter: _VolumePieceFilter | None,
    planar_filter: _PlanarTriangleFilter | None,
    spatial_filter: _SpatialTriangleFilter | None,
    vertex_cone_filter: _VertexConeFilter | None,
    /,
) -> _BlockScreenResult:
    """Filter one candidate block through vectorized straight and cone screens."""
    ordered = first_block < second_block
    first_block, second_block = first_block[ordered], second_block[ordered]
    piece_certificates: dict[tuple[int, int], NDArray[np.bool_]] = {}
    declared_pairs: set[tuple[int, int]] = set()
    if piece_filter is not None:
        cleared, piece_certificates, declared_pairs = piece_filter.certify(
            first_block, second_block
        )
        first_block, second_block = first_block[~cleared], second_block[~cleared]
    if planar_filter is not None:
        cleared = planar_filter.certify(first_block, second_block)
        first_block, second_block = first_block[~cleared], second_block[~cleared]
    if spatial_filter is not None:
        cleared = spatial_filter.certify(first_block, second_block)
        first_block, second_block = first_block[~cleared], second_block[~cleared]
    vertex_cones = (
        vertex_cone_filter.certify(first_block, second_block)
        if vertex_cone_filter is not None
        else np.zeros(first_block.shape, dtype=np.bool_)
    )
    if vertex_cone_filter is not None and topological_dimension == 3:
        eligible = (
            vertex_cone_filter.matching_corners(first_block, second_block)
            & (curved_cells[first_block] | curved_cells[second_block])
            & no_root[first_block]
            & no_root[second_block]
        )
        fast_vertices = vertex_cones & eligible
        fast_disjoint = (
            vertex_cone_filter.certify_disjoint(first_block, second_block) & eligible
        )
        fast_edges = (
            vertex_cone_filter.certify_straight_edges(first_block, second_block)
            & eligible
        )
        fast_curved_edges = (
            vertex_cone_filter.certify_curved_edges(first_block, second_block) & eligible
        )
    else:
        fast_vertices = np.zeros(first_block.shape, dtype=np.bool_)
        fast_disjoint = np.zeros(first_block.shape, dtype=np.bool_)
        fast_edges = np.zeros(first_block.shape, dtype=np.bool_)
        fast_curved_edges = np.zeros(first_block.shape, dtype=np.bool_)
    return _BlockScreenResult(
        first_block,
        second_block,
        piece_certificates,
        declared_pairs,
        vertex_cones,
        fast_vertices,
        fast_disjoint,
        fast_edges,
        fast_curved_edges,
    )


def _prepare_batched_stratum_separations(
    ctx: _NonperiodicContactContext,
    screen: _BlockScreenResult,
    curved_cells: NDArray[np.bool_],
    no_root: NDArray[np.bool_],
    subdivision_cache: StratumSubdivisionCache,
    /,
) -> _BatchStratumPrep:
    """Pre-batch 3D curved pairs that share at most an edge with unique block key."""
    # Batch only pairs whose earlier proof stages are known to fall through.
    # A unique key within this block also preserves the first-source rule:
    # no earlier pair in this block can establish that stratum's source.
    shared_keys = tuple(
        tuple(
            sorted(
                ctx.vertex_sets[id(ctx.original_cells[int(left)])]
                & ctx.vertex_sets[id(ctx.original_cells[int(right)])]
            )
        )
        for left, right in zip(screen.first_block, screen.second_block, strict=True)
    )
    key_counts: dict[tuple[int, ...], int] = {}
    for key in shared_keys:
        key_counts[key] = key_counts.get(key, 0) + 1
    batch_requests: list[
        tuple[EmbeddingCell, EmbeddingCell, tuple[int, ...], tuple[Expression, ...]]
    ] = []
    batch_offsets: list[int] = []
    prepared_pairs: set[int] = set()
    prepared_residuals: dict[int, tuple[Expression, ...] | None] = {}
    batch_trace_cache: dict[
        tuple[int, tuple[int, ...]], tuple[Expression, ...] | None
    ] = {}
    batch_trace_values: TracePointValues = {}
    if ctx.mesh.topological_dimension == 3:
        for offset, (left, right) in enumerate(
            zip(screen.first_block, screen.second_block, strict=True)
        ):
            first_index, second_index = int(left), int(right)
            shared_key = shared_keys[offset]
            if (
                key_counts[shared_key] != 1
                or len(shared_key) > 2
                or screen.fast_vertices[offset]
                or screen.fast_disjoint[offset]
                or screen.fast_edges[offset]
                or screen.fast_curved_edges[offset]
                or not (curved_cells[first_index] or curved_cells[second_index])
                or not no_root[first_index]
                or not no_root[second_index]
            ):
                continue
            first_cell, second_cell = (
                ctx.original_cells[first_index],
                ctx.original_cells[second_index],
            )
            try:
                if (
                    first_cell.dimension != 3
                    or second_cell.dimension != 3
                    or _exact_image_box_separation(first_cell, second_cell)
                    or restriction_trace_equal(
                        first_cell,
                        second_cell,
                        shared_key,
                        cache=batch_trace_cache,
                        point_values=batch_trace_values,
                    )
                    is not True
                    or any(
                        left_point == right_point and left_id != right_id
                        for left_id, left_point in zip(
                            first_cell.vertex_ids,
                            first_cell.corner_images,
                            strict=True,
                        )
                        for right_id, right_point in zip(
                            second_cell.vertex_ids,
                            second_cell.corner_images,
                            strict=True,
                        )
                    )
                    or (len(shared_key) == 1 and screen.vertex_cones[offset])
                ):
                    continue
                source_index = ctx.stratum_sources.get(shared_key, first_index)
                residuals = _stratum_residuals(
                    ctx.original_cells[source_index], shared_key
                )
            except (ValueError, ZeroDivisionError, OverflowError):
                # Retry at the original pair's place in the proof ladder.
                continue
            prepared_pairs.add(offset)
            prepared_residuals[offset] = residuals
            if residuals is not None:
                batch_offsets.append(offset)
                batch_requests.append((first_cell, second_cell, shared_key, residuals))
    batched: dict[int, tuple[int, int] | None] = {}
    if len(batch_requests) > 1:
        try:
            batched = dict(
                zip(
                    batch_offsets,
                    subdivided_stratum_separations(
                        tuple(batch_requests), subdivision_cache
                    ),
                    strict=True,
                )
            )
        except (ValueError, ZeroDivisionError, OverflowError):
            # An exceptional batch must not move a pair's error ahead of
            # earlier findings or prevent its ordinary standalone proof.
            pass
    return _BatchStratumPrep(shared_keys, prepared_pairs, prepared_residuals, batched)


def _record_fast_screen_proof(
    ctx: _NonperiodicContactContext,
    screen: _BlockScreenResult,
    pair_offset: int,
    first_index: int,
    second_index: int,
    /,
) -> bool:
    """Emit proof values for pairs discharged by vectorized cone/edge screens."""
    if screen.fast_vertices[pair_offset]:
        label = "bernstein-subdivided-shared-stratum:1:cone-pieces:1:hull-pieces:0"
    elif screen.fast_disjoint[pair_offset]:
        label = "bernstein-subdivided-shared-stratum:0:cone-pieces:0:hull-pieces:1"
    elif screen.fast_edges[pair_offset]:
        label = "bernstein-straight-edge-cross-residual-cone"
    elif screen.fast_curved_edges[pair_offset]:
        label = "bernstein-quadratic-edge-plane-opposite-sides"
    else:
        return False
    if ctx.proof_values is not None:
        ctx.proof_values.append(
            f"cell-pair:{ctx.cells[first_index].global_id}:"
            f"{ctx.cells[second_index].global_id}:{label}"
        )
    return True


def _prove_root_chart_pair(
    ctx: _NonperiodicContactContext,
    first_index: int,
    second_index: int,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    /,
) -> bool:
    """Discharge same-root and adjacent-root curved cell contacts when available."""
    first_root = ctx.root_charts[first_index]
    second_root = ctx.root_charts[second_index]
    if first_root is None or second_root is None:
        return False
    root_contact = _root_chart_contact(first_root, second_root)
    if root_contact == "declared":
        if ctx.proof_values is not None:
            ctx.proof_values.append(
                f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:same-root:"
                f"{first_root.source_geometry_id}:{first_root.source_cell_id}:"
                "injective-chart-contact"
            )
        return True
    if root_contact == "outside":
        ctx.findings.append(
            MeshCertificateFinding(
                "mapped_cell_contact",
                "violated",
                "cell",
                (first_cell.global_id, second_cell.global_id),
                detail="An exact same-root injective-map contact lies outside the declared reference stratum.",
            )
        )
        return True
    if root_contact is None:
        adjacent_contact = _adjacent_root_contact(
            first_root, second_root, ctx.separated_roots
        )
        if adjacent_contact == "declared":
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    f"adjacent-roots:{first_root.source_geometry_id}:"
                    f"{first_root.source_cell_id}:{second_root.source_cell_id}:"
                    "separated-facet-trace-contact"
                )
            return True
        if adjacent_contact == "outside":
            ctx.findings.append(
                MeshCertificateFinding(
                    "mapped_cell_contact",
                    "violated",
                    "cell",
                    (first_cell.global_id, second_cell.global_id),
                    detail="An exact adjacent-root restriction contact lies outside the declared shared facet stratum.",
                )
            )
            return True
    return False


def _prove_curved_edge_and_vertex_witnesses(
    ctx: _NonperiodicContactContext,
    caches: _BlockContactCaches,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    shared: tuple[int, ...],
    trace: bool | None,
    /,
) -> bool:
    """Attempt shared-edge, edge-cone, shared-vertex, projection, and line proofs."""
    if trace is True:
        edge_witness = _shared_edge_separation(
            first_cell, second_cell, shared, caches.shadows
        )
        if edge_witness is not None:
            normal, first_side, second_side, first_strict, second_strict = edge_witness
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-opposite-side-shared-edge:normal:"
                    f"{tuple(_coordinate_coefficient_identity(value) for value in normal)}:"
                    f"sides:{first_side},{second_side}:"
                    f"strict:{first_strict},{second_strict}"
                )
            return True
        edge_cone_witness = _shared_edge_cone_separation(first_cell, second_cell, shared)
        if edge_cone_witness is not None:
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-opposite-side-two-residual-edge-cone:"
                    f"{edge_cone_witness}"
                )
            return True
    if trace is True and len(shared) == 1:
        vertex_witness = _shared_vertex_separation(
            first_cell, second_cell, shared, ctx.vertex_frames, caches.shadows
        )
        if vertex_witness is not None:
            normal, first_side, second_side, first_strict, second_strict = vertex_witness
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-opposite-side-shared-vertex:normal:"
                    f"{tuple(_coordinate_coefficient_identity(value) for value in normal)}:"
                    f"sides:{first_side},{second_side}:"
                    f"strict:{first_strict},{second_strict}"
                )
            return True
    # Images meeting at a shared exact corner cannot have disjoint projection
    # enclosures: both contain that corner's projection.
    touching = any(
        first_cell.corner_images[first_cell.vertex_ids.index(identifier)]
        == second_cell.corner_images[second_cell.vertex_ids.index(identifier)]
        for identifier in shared
    )
    if not touching and _strict_image_separation(first_cell, second_cell, caches.shadows):
        if ctx.proof_values is not None:
            ctx.proof_values.append(
                f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:outward-bernstein-projection-separation"
            )
        return True
    if trace is True and len(shared) == 2:
        stratum_key = tuple(sorted(shared))
        if caches.stratum_residuals[stratum_key] is None:
            line_residuals = _stratum_residuals(
                ctx.original_cells[ctx.stratum_sources[stratum_key]],
                stratum_key,
                allow_line_image=True,
            )
            line_proof = (
                None
                if line_residuals is None
                else subdivided_stratum_separation(
                    first_cell,
                    second_cell,
                    stratum_key,
                    line_residuals,
                    caches.subdivision_cache,
                )
            )
            if line_proof is not None:
                if ctx.proof_values is not None:
                    ctx.proof_values.append(
                        f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                        "bernstein-subdivided-shared-stratum:2:"
                        f"cone-pieces:{line_proof[0]}:hull-pieces:{line_proof[1]}"
                    )
                return True
    return False


def _prove_curved_shared_stratum_witnesses(
    ctx: _NonperiodicContactContext,
    caches: _BlockContactCaches,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    shared: tuple[int, ...],
    trace: bool | None,
    /,
) -> bool:
    """Attempt opposite-side facet, curved-facet, edge, vertex, and projection proofs."""
    if trace is True and _shared_facet_separation(
        first_cell, second_cell, shared, caches.shadows
    ):
        if ctx.proof_values is not None:
            ctx.proof_values.append(
                f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:exact-opposite-side-shared-facet"
            )
        return True
    if trace is True and len(shared) in (3, 4):
        facet_witness = _shared_curved_facet_separation(first_cell, second_cell, shared)
        if facet_witness is not None:
            relation, first_side, second_side = facet_witness
            if ctx.proof_values is not None:
                relation_values = tuple(
                    (exponent, _coordinate_coefficient_identity(value))
                    for exponent, value in sorted(relation.items())
                )
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-opposite-side-curved-shared-facet:"
                    f"relation:{relation_values}:sides:{first_side},{second_side}"
                )
            return True
    return _prove_curved_edge_and_vertex_witnesses(
        ctx, caches, first_cell, second_cell, shared, trace
    )


def _prove_curved_subdivided_stratum(
    ctx: _NonperiodicContactContext,
    caches: _BlockContactCaches,
    batch: _BatchStratumPrep,
    pair_offset: int,
    first_index: int,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    shared: tuple[int, ...],
    /,
) -> bool:
    """Prove separation across a shared stratum of at most two vertices via subdivision."""
    stratum_key = tuple(sorted(shared))
    if stratum_key not in caches.stratum_residuals:
        source_index = ctx.stratum_sources.setdefault(stratum_key, first_index)
        caches.stratum_residuals[stratum_key] = (
            batch.prepared_residuals[pair_offset]
            if pair_offset in batch.prepared_residuals
            else _stratum_residuals(ctx.original_cells[source_index], stratum_key)
        )
    residuals = caches.stratum_residuals[stratum_key]
    subdivided = (
        None
        if residuals is None
        else batch.batched[pair_offset]
        if pair_offset in batch.batched
        else subdivided_stratum_separation(
            first_cell,
            second_cell,
            stratum_key,
            residuals,
            caches.subdivision_cache,
        )
    )
    if subdivided is None:
        return False
    if ctx.proof_values is not None:
        ctx.proof_values.append(
            f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
            f"bernstein-subdivided-shared-stratum:{len(stratum_key)}:"
            f"cone-pieces:{subdivided[0]}:hull-pieces:{subdivided[1]}"
        )
    return True


def _prove_curved_cell_pair(
    ctx: _NonperiodicContactContext,
    caches: _BlockContactCaches,
    batch: _BatchStratumPrep,
    pair_offset: int,
    first_index: int,
    second_index: int,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    shared: tuple[int, ...],
    trace: bool | None,
    vertex_cone: bool,
    /,
) -> None:
    """Run the narrow-phase curved separation ladder for one candidate pair."""
    if _prove_root_chart_pair(ctx, first_index, second_index, first_cell, second_cell):
        return
    shared_corner_contact = any(
        left_point == right_point and left_id != right_id
        for left_id, left_point in zip(
            first_cell.vertex_ids, first_cell.corner_images, strict=True
        )
        for right_id, right_point in zip(
            second_cell.vertex_ids, second_cell.corner_images, strict=True
        )
    )
    if shared_corner_contact:
        ctx.findings.append(
            MeshCertificateFinding(
                "mapped_cell_contact",
                "violated",
                "cell",
                (first_cell.global_id, second_cell.global_id),
                detail="Distinct mapped corner identities have the same exact physical image.",
            )
        )
        return
    if trace is True and len(shared) == 1 and vertex_cone:
        if ctx.proof_values is not None:
            ctx.proof_values.append(
                f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                "bernstein-subdivided-shared-stratum:1:cone-pieces:1:hull-pieces:0"
            )
        return
    if trace is True and len(shared) >= first_cell.dimension:
        glued = (
            "glued-face-monotone-map"
            if glued_face_monotone(
                first_cell, second_cell, shared, caches.subdivision_cache
            )
            else "glued-facet-monotone-map"
            if glued_facet_monotone(
                first_cell, second_cell, shared, caches.subdivision_cache
            )
            else None
        )
        if glued is not None:
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:{glued}"
                )
            return
    if (
        trace is True
        and first_cell.kind == second_cell.kind == "prism"
        and len(shared) == 4
        and ctx.injective_cells is not None
        and first_index in ctx.injective_cells
        and second_index in ctx.injective_cells
    ):
        boundary_separation = _prism_shared_facet_boundary_separation(
            first_cell,
            second_cell,
            shared,
            first_injective=True,
            second_injective=True,
        )
        if boundary_separation is not None:
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-prism-facet-boundary-separation:"
                    f"cone-pieces:{boundary_separation[0]}:"
                    f"hull-pieces:{boundary_separation[1]}"
                )
            return
    if (
        trace is True
        and len(shared) <= 2
        and _prove_curved_subdivided_stratum(
            ctx, caches, batch, pair_offset, first_index, first_cell, second_cell, shared
        )
    ):
        return
    if _prove_curved_shared_stratum_witnesses(
        ctx, caches, first_cell, second_cell, shared, trace
    ):
        return
    if trace is None and shared:
        ctx.findings.append(
            MeshCertificateFinding(
                "mapped_shared_trace",
                "unresolved",
                "cell",
                (first_cell.global_id, second_cell.global_id),
                detail="The shared mapped stratum has no completed exact restriction proof.",
            )
        )
    ctx.findings.append(
        MeshCertificateFinding(
            "mapped_cell_contact",
            "unresolved",
            "cell",
            (first_cell.global_id, second_cell.global_id),
            detail="Exact bounded image projections do not exclude contact, and no authoritative common-root restriction theorem applies.",
        )
    )


def _prove_piece_cell_pair(
    ctx: _NonperiodicContactContext,
    first_index: int,
    second_index: int,
    first_cell: EmbeddingCell,
    second_cell: EmbeddingCell,
    first_pieces: tuple[tuple[tuple[ExactScalar, ...], ...], ...],
    second_pieces: tuple[tuple[tuple[ExactScalar, ...], ...], ...],
    piece_certificates: dict[tuple[int, int], NDArray[np.bool_]],
    /,
) -> None:
    """Prove exact straight-simplex or polyhedral piece contacts for one pair."""
    certified_pieces = piece_certificates.get((first_index, second_index))
    declared_common: dict[tuple[int, ...], bool] = {}
    first_ids = ctx.corner_ids(first_pieces) if certified_pieces is not None else ()
    second_ids = ctx.corner_ids(second_pieces) if certified_pieces is not None else ()
    certified_flags, common_keys = (
        (
            certified_pieces.reshape(-1).tolist(),
            _common_corner_keys(first_ids, second_ids),
        )
        if certified_pieces is not None
        else ([], [])
    )
    right_count = len(second_pieces)
    pair_stratum = _PairStratum(first_cell, second_cell)
    offending: tuple[tuple[ExactScalar, ...], ...] = ()
    contact_error: Exception | None = None
    for left_index, left in enumerate(first_pieces):
        for right_index, right in enumerate(second_pieces):
            flat = left_index * right_count + right_index
            if certified_flags and certified_flags[flat]:
                # The certified intersection lies in the hull of the common
                # corners; shared-stratum membership is convex.
                key = common_keys[flat]
                if key not in declared_common:
                    right_ids = frozenset(second_ids[right_index])
                    common = tuple(
                        _point3(point)
                        for point, point_id in zip(
                            left, first_ids[left_index], strict=True
                        )
                        if point_id in right_ids
                    )
                    declared_common[key] = pair_stratum.declared(common) is True
                if declared_common[key]:
                    continue
            shared_contacts = _plane_side_shared_contacts(
                left, right, first_cell.dimension, ctx.mesh.ambient_dimension
            )
            if (
                shared_contacts is not None
                and pair_stratum.declared(shared_contacts) is True
            ):
                continue
            try:
                contacts = _piece_contacts(
                    left,
                    right,
                    first_cell.dimension,
                    ctx.mesh.ambient_dimension,
                )
            except (ValueError, ZeroDivisionError) as error:
                contact_error = error
                break
            declared = pair_stratum.declared(contacts)
            if declared is None:
                contact_error = UnsupportedEmbeddingMap(
                    "Exact intersection membership in the shared stratum was not decided."
                )
                break
            if not declared:
                offending = contacts
                break
        if offending or contact_error is not None:
            break
    if contact_error is not None:
        ctx.findings.append(
            MeshCertificateFinding(
                "exact_cell_contact",
                "unresolved",
                "cell",
                (first_cell.global_id, second_cell.global_id),
                detail=str(contact_error),
            )
        )
    elif offending:
        ctx.findings.append(
            MeshCertificateFinding(
                "cell_contact",
                "violated",
                "cell",
                (first_cell.global_id, second_cell.global_id),
                detail=(
                    "Exact intersection vertices outside the declared shared stratum: "
                    f"{tuple(tuple(_coordinate_coefficient_identity(value) for value in point) for point in offending)}."
                ),
            )
        )


def _process_contact_block_pairs(
    ctx: _NonperiodicContactContext,
    caches: _BlockContactCaches,
    screen: _BlockScreenResult,
    batch: _BatchStratumPrep,
    /,
) -> None:
    """Resolve all residual candidate pairs in one screened broad-phase block."""
    proof_pair_count = 0
    for pair_offset, (first_item, second_item) in enumerate(
        zip(screen.first_block, screen.second_block, strict=True)
    ):
        first_index, second_index = int(first_item), int(second_item)
        if _record_fast_screen_proof(ctx, screen, pair_offset, first_index, second_index):
            continue
        if proof_pair_count and proof_pair_count % 64 == 0:
            # Pair-derived caches are bounded; cell frames remain proof-local.
            caches.reset_pair_caches()
        proof_pair_count += 1
        first_cell = ctx.cells[first_index]
        second_cell = ctx.cells[second_index]
        first_pieces = ctx.simplices[first_index]
        second_pieces = ctx.simplices[second_index]
        if (not first_cell.affine and first_cell.coordinates) or (
            not second_cell.affine and second_cell.coordinates
        ):
            # Mixed mapped/planarized pairs still need the actual maps for
            # residual and glued-map proofs.
            first_cell = ctx.original_cells[first_index]
            second_cell = ctx.original_cells[second_index]
        if pair_offset not in batch.prepared_pairs and _exact_image_box_separation(
            ctx.original_cells[first_index], ctx.original_cells[second_index]
        ):
            if ctx.proof_values is not None:
                ctx.proof_values.append(
                    f"cell-pair:{first_cell.global_id}:{second_cell.global_id}:"
                    "exact-bernstein-image-separation"
                )
            continue
        if (
            first_cell.dimension != second_cell.dimension
            or first_cell.dimension != ctx.mesh.topological_dimension
        ):
            ctx.findings.append(
                MeshCertificateFinding(
                    "mixed_cell_contact_dimension",
                    "unresolved",
                    "cell",
                    (first_cell.global_id, second_cell.global_id),
                    detail="Exact contact comparison requires a common topological cell dimension.",
                )
            )
            continue
        shared = batch.shared_keys[pair_offset]
        trace = (
            True
            if pair_offset in batch.prepared_pairs
            else restriction_trace_equal(
                ctx.original_cells[first_index],
                ctx.original_cells[second_index],
                shared,
                cache=caches.trace_cache,
                point_values=caches.trace_values,
            )
        )
        if trace is False:
            ctx.findings.append(
                MeshCertificateFinding(
                    "mapped_shared_trace",
                    "violated",
                    "cell",
                    (first_cell.global_id, second_cell.global_id),
                    detail="Exact coordinate-map restrictions disagree on a declared shared stratum.",
                )
            )
            continue
        curved = not (
            (first_cell.affine or not first_cell.coordinates)
            and (second_cell.affine or not second_cell.coordinates)
        )
        if curved and ctx.mesh.ambient_dimension == 2:
            first_polygon = ctx.straight_polygon(first_index)
            second_polygon = (
                None if first_polygon is None else ctx.straight_polygon(second_index)
            )
            if first_polygon is not None and second_polygon is not None:
                first_cell, first_pieces = first_polygon
                second_cell, second_pieces = second_polygon
                curved = False
        if curved:
            _prove_curved_cell_pair(
                ctx,
                caches,
                batch,
                pair_offset,
                first_index,
                second_index,
                first_cell,
                second_cell,
                shared,
                trace,
                bool(screen.vertex_cones[pair_offset]),
            )
            continue
        if trace is None and shared:
            ctx.findings.append(
                MeshCertificateFinding(
                    "mapped_shared_trace",
                    "unresolved",
                    "cell",
                    (first_cell.global_id, second_cell.global_id),
                    detail="The shared mapped stratum has no completed exact restriction proof.",
                )
            )
        if (
            first_pieces is None
            or second_pieces is None
            or (first_index, second_index) in screen.declared_pairs
        ):
            continue
        _prove_piece_cell_pair(
            ctx,
            first_index,
            second_index,
            first_cell,
            second_cell,
            first_pieces,
            second_pieces,
            screen.piece_certificates,
        )


def _nonperiodic_contacts(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    cells: tuple[EmbeddingCell, ...],
    proof_values: list[str] | None = None,
    /,
    *,
    injective_cells: set[int] | None = None,
    participants: NDArray[np.bool_] | None = None,
) -> list[MeshCertificateFinding]:
    """Exact contact findings of every candidate cell pair.

    With ``participants``, only pairs of two participating cells are proved;
    the caller owns the theorem that makes every other pair unnecessary. Cell
    preparation findings are reported for all cells either way.
    """
    if not cells:
        return [
            MeshCertificateFinding(
                "empty_embedding", "unresolved", "mesh", detail="No cells were supplied."
            )
        ]
    original_cells = cells
    prepared_cells, simplices, findings, root_charts = _prepare_nonperiodic_contact_cells(
        mesh, geometry, original_cells, proof_values, injective_cells, participants
    )
    piece_filter = _VolumePieceFilter.prepare(mesh, prepared_cells, simplices)
    planar_filter = _PlanarTriangleFilter.prepare(mesh, prepared_cells)
    spatial_filter = _SpatialTriangleFilter.prepare(mesh, prepared_cells)
    vertex_cone_filter = (
        _VertexConeFilter.prepare(original_cells, stated=participants)
        if any(not cell.affine and cell.coordinates for cell in prepared_cells)
        else None
    )
    curved_cells = np.asarray(
        [bool(not cell.affine and cell.coordinates) for cell in prepared_cells],
        dtype=np.bool_,
    )
    no_root = np.asarray([root is None for root in root_charts], dtype=np.bool_)
    # The operands stay alive for this proof, so identity keys cannot be reused.
    vertex_sets = {id(cell): frozenset(cell.vertex_ids) for cell in original_cells}
    ctx = _NonperiodicContactContext(
        mesh=mesh,
        original_cells=original_cells,
        cells=prepared_cells,
        simplices=simplices,
        root_charts=root_charts,
        injective_cells=injective_cells,
        proof_values=proof_values,
        findings=findings,
        vertex_sets=vertex_sets,
    )
    subdivision_cache = StratumSubdivisionCache(proof_roots={})
    for first_block, second_block in _iter_contact_blocks(original_cells, participants):
        # Retain pair-derived material for at most 64 pairs that need exact
        # work; a renewed subdivision workset keeps only per-cell controls.
        # Screened pairs allocate none of these caches and must not evict them.
        # stratum_sources preserves the original first-source authority.
        caches = _BlockContactCaches(subdivision_cache=subdivision_cache.renewed())
        screen = _screen_contact_block(
            first_block,
            second_block,
            mesh.topological_dimension,
            curved_cells,
            no_root,
            piece_filter,
            planar_filter,
            spatial_filter,
            vertex_cone_filter,
        )
        batch = _prepare_batched_stratum_separations(
            ctx, screen, curved_cells, no_root, caches.subdivision_cache
        )
        _process_contact_block_pairs(ctx, caches, screen, batch)
        subdivision_cache = caches.subdivision_cache
    return findings


def _periodic_contacts(
    mesh: CellMesh,
    cells: tuple[EmbeddingCell, ...],
    topology: PeriodicMeshTopology,
    facet_trace_id: Callable[[], str | None],
    local_premises: bool,
    /,
) -> tuple[list[MeshCertificateFinding], Literal["closed", "with_boundary"] | None, bool]:
    """Exact periodic cell contacts; ``facet_trace_id`` is the proof's trace certificate.

    The last value states that only the cells owning a quotient boundary facet
    were paired. That is the complete obligation when ``local_premises`` (no
    validity, cell-map or vertex-trace finding) holds on a single-shell partial
    quotient: positive cell maps with exactly canceling quotient facet traces
    cover each side of the embedded connected shell a constant number of
    times, differing by one across it and zero off the compact image in the
    noncompact covering space, so no point is covered twice.
    """
    from .._periodic_embedding import (
        _contact_disposition,
        certify_periodic_affine_embedding,
        periodic_single_shell_exterior_cells,
    )

    result = certify_periodic_affine_embedding(mesh, cells, topology)
    exterior_only = False
    if result.status == "unresolved" and facet_trace_id() is not None:
        from .._periodic_mapped_contacts import certify_periodic_mapped_contacts

        participants: NDArray[np.bool_] | None = None
        exterior_rows = (
            periodic_single_shell_exterior_cells(mesh, topology)
            if local_premises
            else None
        )
        if exterior_rows is not None:
            exterior_ids = set(
                np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)[
                    exterior_rows
                ].tolist()
            )
            participants = np.fromiter(
                (cell.global_id in exterior_ids for cell in cells),
                dtype=np.bool_,
                count=len(cells),
            )
            if np.count_nonzero(participants) != len(exterior_ids):
                participants = None
        result = certify_periodic_mapped_contacts(
            mesh, cells, topology, participants=participants
        )
        exterior_only = participants is not None
    findings = [
        MeshCertificateFinding(
            check,
            "violated" if _contact_disposition(check) == "violated" else "unresolved",
            "cell" if ids else "mesh",
            ids,
            detail=detail,
        )
        for check, ids, detail in result.findings
    ]
    return findings, result.quotient_boundary, exterior_only
