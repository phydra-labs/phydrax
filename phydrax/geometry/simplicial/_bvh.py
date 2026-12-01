#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from enum import StrEnum
from typing import Any, assert_never, final, Literal, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._bvh import (
    bvh_hierarchical_sum,
    bvh_nearest_items,
    BVHBuildPolicy,
    BVHNearestResult,
    host_tree_arrays,
    PackedBVH,
    prepare_bvh,
    reduce_packed_bvh_nodes,
    refit_packed_bvh_bounds,
)
from ..._bvh_native import (
    native_point_queries,
    triangle_nearest,
    triangle_signed_distance,
    triangle_winding_dipole,
    triangle_winding_exact,
)
from ..._fixed_order import (
    cross3,
    dot3,
    norm3,
    ordered_sum,
    product,
    quotient,
    root,
)
from ..._strict import StrictModule
from ...typing import checked, Dim, Float64, Int32, parse
from ._mesh import (
    _closest_points_on_triangles,
    _closest_triangle_features,
    MeshQueryResult,
    TriangleMesh,
)


if TYPE_CHECKING:
    from ._regions import SegmentQueryResult


type SegmentQueryExecution = Literal["auto", "bvh", "dense"]
type SignedDistanceSign = Literal["pseudonormal", "winding_number"]


class _SegmentVertexDim(Dim):
    pass


class _SegmentDim(Dim):
    pass


def _closest_points_on_segments(points: Array, segments: Array) -> Array:
    direction = segments[..., 1, :] - segments[..., 0, :]
    zero = jnp.asarray(0.0, dtype=direction.dtype)
    one = jnp.asarray(1.0, dtype=direction.dtype)
    coordinate = jnp.clip(
        jnp.sum((points - segments[..., 0, :]) * direction, axis=-1)
        / jnp.sum(direction * direction, axis=-1),
        zero,
        one,
    )
    return segments[..., 0, :] + coordinate[..., None] * direction


def _segment_ray_parity(points: Array, vertices: Array, edges: Array) -> Array:
    """Horizontal-ray parity in fixed-width point and edge tiles."""
    leading = points.shape[:-1]
    flat = points.reshape((-1, 2))
    count = edges.shape[0]
    width = 64
    lanes = jnp.arange(width, dtype=jnp.int32)

    def query(point: Array) -> Array:
        def tile(block: Array, parity: Array) -> Array:
            index = block * width + lanes
            selected = vertices[edges[jnp.minimum(index, count - 1)]]
            start, end = selected[:, 0], selected[:, 1]
            crossing = (start[:, 1] > point[1]) != (end[:, 1] > point[1])
            intersection = (end[:, 0] - start[:, 0]) * (
                point[1] - start[:, 1]
            ) / jnp.where(end[:, 1] != start[:, 1], end[:, 1] - start[:, 1], 1.0) + start[
                :, 0
            ]
            hits = (index < count) & crossing & (point[0] < intersection)
            return parity ^ (jnp.sum(hits) % 2 == 1)

        return jax.lax.fori_loop(
            0, (count + width - 1) // width, tile, jnp.asarray(False, dtype=jnp.bool_)
        )

    return jax.lax.map(query, flat, batch_size=64).reshape(leading)


@final
class SegmentBVH(StrictModule):
    """Exact planar segment hierarchy with fixed topology and refittable vertices.

    Host preparation canonicalizes finite ``(V, 2)`` vertices to float64 and
    nonempty ``(E, 2)`` topology to int32, rejecting zero-length segments.
    ``policy`` defaults to ``BVHBuildPolicy(leaf_size=8)``. ``execution="auto"``
    selects dense queries only when ``64 * query_count * E`` logical bytes fit
    ``dense_workspace_bytes`` (default 512 KiB); ``"bvh"`` always traverses the
    hierarchy, and ``"dense"`` raises ``ValueError`` above that admission budget.
    The budget excludes prepared arrays and required outputs and is not a
    process-RSS limit. Equal distances are ordered by original segment index.
    Selected distances and projections remain locally differentiable away from
    branch changes.
    """

    __strict_contract__ = True

    vertices: Float64[_SegmentVertexDim, Literal[2]]
    edges: Int32[_SegmentDim, Literal[2]]
    bvh: PackedBVH
    execution: SegmentQueryExecution = eqx.field(static=True)
    dense_workspace_bytes: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        vertices: ArrayLike,
        edges: ArrayLike,
        *,
        policy: BVHBuildPolicy = BVHBuildPolicy(leaf_size=8),
        execution: SegmentQueryExecution = "auto",
        dense_workspace_bytes: int = 512 * 1024,
    ) -> None:
        from ._topology import SegmentTopology

        execution_ = parse(execution, SegmentQueryExecution, "execution")
        if isinstance(dense_workspace_bytes, bool) or not isinstance(
            dense_workspace_bytes, int
        ):
            raise TypeError("dense_workspace_bytes must be an integer.")
        if dense_workspace_bytes < 1:
            raise ValueError("dense_workspace_bytes must be positive.")

        values = np.asarray(vertices, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] == 0:
            raise ValueError("vertices must have shape (num_vertices > 0, 2).")
        if not np.all(np.isfinite(values)):
            raise ValueError("vertices must contain only finite values.")
        topology = SegmentTopology(
            jnp.asarray(edges, dtype=jnp.int32), num_vertices=values.shape[0]
        )
        segments = values[np.asarray(topology.edges)]
        if np.any(np.sum((segments[:, 1] - segments[:, 0]) ** 2, axis=-1) == 0.0):
            raise ValueError("SegmentBVH contains a zero-length edge.")
        packed = prepare_bvh(
            np.min(segments, axis=1),
            np.max(segments, axis=1),
            policy=policy,
            dtype=jnp.float64,
        )
        self.vertices = jnp.asarray(values, dtype=jnp.float64)
        self.edges = topology.edges
        self.bvh = packed
        self.execution = execution_
        self.dense_workspace_bytes = dense_workspace_bytes

    @property
    def segments(self) -> Array:
        return self.vertices[self.edges]

    def refit(self, vertices: ArrayLike, /) -> SegmentBVH:
        """Refit same-shaped vertices without changing topology, order, or policy.

        This JAX-safe update validates shape only. Callers own finiteness and
        nonzero segment lengths of the new embedding.
        """
        values = jnp.asarray(vertices, dtype=self.vertices.dtype)
        if values.shape != self.vertices.shape:
            raise ValueError(f"vertices must have shape {self.vertices.shape}.")
        segments = values[self.edges]
        packed = refit_packed_bvh_bounds(
            self.bvh, jnp.min(segments, axis=1), jnp.max(segments, axis=1)
        )
        return eqx.tree_at(lambda tree: (tree.vertices, tree.bvh), self, (values, packed))

    def _points(self, points: ArrayLike, /) -> tuple[Array, tuple[int, ...]]:
        values = jnp.asarray(points, dtype=self.vertices.dtype)
        if values.ndim == 0 or values.shape[-1] != 2:
            raise ValueError("points must have trailing dimension 2.")
        return values.reshape((-1, 2)), values.shape[:-1]

    def _dense_items(self, points: Array, k: int) -> Array:
        closest = _closest_points_on_segments(
            points[:, None, :], self.segments[None, :, :, :]
        )
        squared = jnp.sum((closest - points[:, None, :]) ** 2, axis=-1)
        first = jnp.argmin(squared, axis=-1).astype(jnp.int32)
        if k == 1:
            return first[:, None]
        if self.edges.shape[0] == 1:
            return jnp.stack((first, jnp.full_like(first, -1)), axis=-1)
        other = jnp.where(
            jnp.arange(self.edges.shape[0], dtype=jnp.int32)[None, :] == first[:, None],
            jnp.asarray(jnp.inf, dtype=squared.dtype),
            squared,
        )
        second = jnp.argmin(other, axis=-1).astype(jnp.int32)
        return jnp.stack((first, second), axis=-1)

    def _dense_admitted(self, query_count: int) -> bool:
        # Conservative logical admission covers coordinates, projections,
        # distances, and candidate buffers, not just the distance table.
        required = 64 * query_count * self.edges.shape[0]
        match self.execution:
            case "auto":
                return required <= self.dense_workspace_bytes
            case "bvh":
                return False
            case "dense":
                if required > self.dense_workspace_bytes:
                    raise ValueError(
                        f"Dense segment query needs {required} workspace bytes, "
                        f"exceeding dense_workspace_bytes={self.dense_workspace_bytes}; "
                        "select execution='bvh'."
                    )
                return True
            case _:
                assert_never(self.execution)

    def nearest_segments(self, points: ArrayLike, /, *, k: int = 1) -> BVHNearestResult:
        """Return exact nearest segment indices and squared distances.

        ``points`` has shape ``(..., 2)``; ``k`` is 1 or 2 and fixes the trailing
        result axis. ``BVHNearestResult.items`` and ``distance_squared`` have
        shape ``(..., k)``, with missing ranks padded by ``-1`` and ``inf``.
        Ties are ordered by original segment index.
        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer.")
        if k not in (1, 2):
            raise ValueError("k must be 1 or 2.")
        flat, leading = self._points(points)

        def distance(point: Array, items: Array) -> Array:
            selected = self.vertices[self.edges[items]]
            point_row = point[None, :]
            closest = _closest_points_on_segments(point_row, selected)
            return jnp.sum((closest - point_row) ** 2, axis=-1)

        if self._dense_admitted(flat.shape[0]):
            items = self._dense_items(flat, k)
        else:
            items = bvh_nearest_items(
                self.bvh, flat, k=k, item_distance_squared=distance
            ).items
        # Search chooses a discrete branch. Recompute only its selected distances
        # outside the while-loop so reverse mode follows the same local projection.
        items = jax.lax.stop_gradient(items)
        selected = self.vertices[self.edges[jnp.maximum(items, 0)]]
        closest = _closest_points_on_segments(flat[:, None, :], selected)
        squared = jnp.where(
            items >= 0,
            jnp.sum((closest - flat[:, None, :]) ** 2, axis=-1),
            jnp.asarray(jnp.inf, dtype=closest.dtype),
        )
        return BVHNearestResult(
            items=items.reshape((*leading, k)),
            distance_squared=squared.reshape((*leading, k)),
        )

    def query(self, points: ArrayLike, /) -> SegmentQueryResult:
        """Project ``(..., 2)`` points onto their nearest segments.

        The result preserves leading point axes and reports ``closest_point``,
        Euclidean ``distance``, original ``segment_index``, and unit ``normal``.
        The right-hand normal of direction ``(dx, dy)`` is ``(dy, -dx)``; no
        enclosing-region orientation is inferred.
        """
        from ._regions import SegmentQueryResult

        flat, leading = self._points(points)
        segment = self.nearest_segments(flat).items[:, 0]
        selected = self.vertices[self.edges[segment]]
        closest = _closest_points_on_segments(flat, selected)
        direction = selected[:, 1] - selected[:, 0]
        normal = jnp.stack((direction[:, 1], -direction[:, 0]), axis=-1)
        normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
        return SegmentQueryResult(
            closest_point=closest.reshape((*leading, 2)),
            distance=jnp.linalg.norm(closest - flat, axis=-1).reshape(leading),
            segment_index=segment.reshape(leading),
            normal=normal.reshape((*leading, 2)),
        )


# Closing-fan edges are evaluated in fixed-width chunks inside the traversal;
# equal to the native PHX_MC_WINDING_FAN_CHUNK, whose sums round alike.
_FAN_CHUNK = 8


class WindingNumberRoute(StrEnum):
    """Evaluation route of generalized winding numbers."""

    EXACT = "exact"
    FAST_DIPOLE = "fast_dipole"


@final
class WindingNumberResult(StrictModule):
    """Generalized winding numbers together with their evaluation route.

    `EXACT` is exact up to floating-point roundoff: it sums the solid angles of
    every triangle in leaves whose box contains the query and replaces every
    other subtree by the closing fan of its boundary (Jacobson et al. 2013).
    `FAST_DIPOLE` is the approximate first-order dipole expansion of Barill et al.
    (2018) with opening parameter `opening_angle` (beta).
    """

    values: Array
    route: WindingNumberRoute = eqx.field(static=True)
    opening_angle: float | None = eqx.field(static=True)

    @property
    def approximate(self) -> bool:
        return self.route is WindingNumberRoute.FAST_DIPOLE


def _sum3(terms: Array, /) -> Array:
    return (terms[..., 0] + terms[..., 1]) + terms[..., 2]


def _solid_angles(point: Array, first: Array, second: Array, third: Array) -> Array:
    """Signed solid angles of triangles seen from `point` (Van Oosterom-Strackee).

    Fixed schedule of `phydrax._fixed_order`, shared with the native kernels:
    each stage's products cross one barrier together.
    """
    barrier = jax.lax.optimization_barrier
    point_ = jnp.reshape(point, (1,) * (first.ndim - point.ndim) + point.shape)
    a = first - point_
    b = second - point_
    c = third - point_
    normal = cross3(b, c)
    aa, bb, cc, ab, bc, ca, triple = barrier(
        (a * a, b * b, c * c, a * b, b * c, c * a, a * normal)
    )
    length_a, length_b, length_c = barrier(
        (jnp.sqrt(_sum3(aa)), jnp.sqrt(_sum3(bb)), jnp.sqrt(_sum3(cc)))
    )
    terms = barrier(
        (
            (length_a * length_b) * length_c,
            _sum3(ab) * length_c,
            _sum3(bc) * length_a,
            _sum3(ca) * length_b,
        )
    )
    denominator = ((terms[0] + terms[1]) + terms[2]) + terms[3]
    return product(2.0, jnp.arctan2(_sum3(triple), denominator))


def _reduce_chains(
    node: np.ndarray, low: np.ndarray, high: np.ndarray, net: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cancel oppositely oriented copies of each edge within each node chain."""
    order = np.lexsort((high, low, node))
    node, low, high, net = node[order], low[order], high[order], net[order]
    first = np.ones(node.shape, dtype=np.bool_)
    first[1:] = (node[1:] != node[:-1]) | (low[1:] != low[:-1]) | (high[1:] != high[:-1])
    starts = np.flatnonzero(first)
    if starts.shape[0] == 0:
        return node, low, high, net
    total = np.add.reduceat(net, starts)
    keep = total != 0
    return node[starts][keep], low[starts][keep], high[starts][keep], total[keep]


def _closing_boundaries(
    faces: np.ndarray, bvh: PackedBVH, /
) -> tuple[np.ndarray, np.ndarray]:
    """Oriented boundary 1-chain of every node patch as CSR `(offsets, edges)`.

    A node's triangles minus the fan joining its boundary to any point of its box
    form a closed chain inside the box, so outside the box the fan reproduces the
    patch's winding number exactly.  Chains are merged bottom-up level by level.
    """
    left = np.asarray(bvh.left, dtype=np.int64)
    right = np.asarray(bvh.right, dtype=np.int64)
    leaf_items = np.asarray(bvh.leaf_items, dtype=np.int64)
    leaf_node = np.asarray(bvh.leaf_node, dtype=np.int64)
    node_count = left.shape[0]
    parent = np.full((node_count,), -1, dtype=np.int64)
    internal = np.flatnonzero(left >= 0)
    parent[left[internal]] = internal
    parent[right[internal]] = internal
    face_node = np.empty((faces.shape[0],), dtype=np.int64)
    valid = leaf_items >= 0
    face_node[leaf_items[valid]] = np.broadcast_to(leaf_node[:, None], leaf_items.shape)[
        valid
    ]
    origin = faces.reshape((-1,)).astype(np.int64)
    destination = faces[:, [1, 2, 0]].reshape((-1,)).astype(np.int64)
    leaf_chain = _reduce_chains(
        np.repeat(face_node, 3),
        np.minimum(origin, destination),
        np.maximum(origin, destination),
        np.where(origin < destination, 1, -1).astype(np.int64),
    )
    offsets = np.asarray(bvh.level_offsets, dtype=np.int64)
    leaf_level = np.searchsorted(offsets, leaf_chain[0], side="right") - 1
    collected = [leaf_chain]
    current = tuple(part[leaf_level == bvh.max_depth] for part in leaf_chain)
    for level in range(bvh.max_depth - 1, -1, -1):
        merged = _reduce_chains(parent[current[0]], *current[1:])
        collected.append(merged)
        current = tuple(
            np.concatenate((merged_part, leaf_part[leaf_level == level]))
            for merged_part, leaf_part in zip(merged, leaf_chain, strict=True)
        )
    node, low, high, net = (
        np.concatenate([chain[index] for chain in collected]) for index in range(4)
    )
    by_node = np.argsort(node, kind="stable")
    order = np.repeat(by_node, np.abs(net[by_node]))
    edges = np.stack(
        (
            np.where(net[order] > 0, low[order], high[order]),
            np.where(net[order] > 0, high[order], low[order]),
        ),
        axis=1,
    )
    counts = np.bincount(node[order], minlength=node_count)
    boundary_offsets = np.concatenate((np.zeros((1,), dtype=np.int64), np.cumsum(counts)))
    return boundary_offsets, edges


def _face_edges(faces: np.ndarray, /) -> np.ndarray:
    """Undirected edge index of every face side (a,b), (b,c), (c,a)."""
    origin = faces.astype(np.int64)
    destination = faces[:, [1, 2, 0]].astype(np.int64)
    keys = np.stack(
        (np.minimum(origin, destination), np.maximum(origin, destination)), axis=-1
    ).reshape((-1, 2))
    _, edge = np.unique(keys, axis=0, return_inverse=True)
    return edge.reshape(faces.shape).astype(np.int32)


def _incidence_rows(owners: np.ndarray, members: np.ndarray, count: int, /) -> np.ndarray:
    """Members of each owner ascending, padded with -1, as one (count, width) table."""
    order = np.lexsort((members, owners))
    owners, members = owners[order], members[order]
    sizes = np.bincount(owners, minlength=count)
    rows = np.full((count, max(1, int(np.max(sizes, initial=0)))), -1, dtype=np.int32)
    starts = np.concatenate((np.zeros((1,), dtype=np.int64), np.cumsum(sizes)[:-1]))
    rows[owners, np.arange(owners.shape[0]) - np.repeat(starts, sizes)] = members
    return rows


def _feature_incidence(
    faces: np.ndarray, vertex_count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(face_edges, edge_faces, vertex_corners)` of the pseudonormal sums.

    `face_edges` (faces, 3) indexes the undirected sides (a,b), (b,c), (c,a);
    `edge_faces` lists each side's faces and `vertex_corners` each vertex's
    corners `3 * face + corner`, ascending, so the sums run in one fixed order.
    """
    face_edges = _face_edges(faces)
    face_ids = np.arange(faces.shape[0], dtype=np.int64)
    edge_faces = _incidence_rows(
        face_edges.reshape((-1,)).astype(np.int64),
        np.repeat(face_ids, 3),
        int(np.max(face_edges, initial=-1)) + 1,
    )
    vertex_corners = _incidence_rows(
        faces.reshape((-1,)).astype(np.int64),
        np.arange(faces.size, dtype=np.int64),
        vertex_count,
    )
    return face_edges, edge_faces, vertex_corners


def _incident_sum(rows: Array, values: Array, /) -> Array:
    """Left-to-right sums of `values` over each row's valid entries."""
    gathered = jnp.where((rows >= 0)[..., None], values[jnp.maximum(rows, 0)], 0.0)
    total = gathered[:, 0]
    for slot in range(1, rows.shape[1]):
        total = total + gathered[:, slot]
    return total


def _feature_normals(
    vertices: Array,
    faces: Array,
    face_edges: Array,
    edge_faces: Array,
    vertex_corners: Array,
    /,
) -> Array:
    """Angle-weighted pseudonormals (Baerentzen-Aanaes) per face and closest feature.

    Row `(face, feature)`: the unit face normal, the sums of the unit normals of
    the faces sharing each side (a,b) (b,c) (c,a), and the corner-angle-weighted
    sums at the corners a, b, c. For a closed oriented surface the sign of
    `dot(point - closest, row)` at the closest feature is the inside/outside sign.
    Sums run in the fixed incidence order, so every execution mode rounds alike.
    """
    triangles = vertices[faces]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normal = cross3(b - a, c - a)
    length = norm3(normal)[:, None]
    unit = jnp.where(
        length > 0.0, quotient(normal, jnp.where(length > 0.0, length, 1.0)), 0.0
    )

    def angle(first: Array, second: Array) -> Array:
        return jnp.arctan2(norm3(cross3(first, second)), dot3(first, second))

    corner_angles = jnp.stack(
        (angle(b - a, c - a), angle(c - b, a - b), angle(a - c, b - c)), axis=1
    )
    weighted = product(corner_angles[:, :, None], unit[:, None, :]).reshape((-1, 3))
    vertex_normals = _incident_sum(vertex_corners, weighted)
    edge_normals = _incident_sum(edge_faces, unit)
    return jnp.concatenate(
        (unit[:, None, :], edge_normals[face_edges], vertex_normals[faces]), axis=1
    )


def _dipoles(vertices: Array, faces: Array, bvh: PackedBVH, /) -> Array:
    """Per-node dipoles `(area normal, area-weighted center, radius)` (Barill et al. 2018)."""
    triangles = vertices[faces]
    area_vectors = product(
        0.5, cross3(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    )
    areas = norm3(area_vectors)
    centroids = quotient((triangles[:, 0] + triangles[:, 1]) + triangles[:, 2], 3.0)
    moments = reduce_packed_bvh_nodes(
        bvh,
        jnp.concatenate(
            (area_vectors, areas[:, None], product(areas[:, None], centroids)), axis=1
        ),
        reduction="sum",
    )
    node_center = quotient(moments[:, 4:], moments[:, 3:4])
    reach = jnp.maximum(
        jnp.abs(bvh.bbox_max - node_center),
        jnp.abs(node_center - bvh.bbox_min),
    )
    return jnp.concatenate((moments[:, :3], node_center, norm3(reach)[:, None]), axis=1)


@final
class TriangleBVH(StrictModule):
    """Exact stack-traversed AABB hierarchy over one fixed triangle topology.

    `refit` moves the hierarchy to new differentiable vertex positions while
    keeping its topology; every query remains exact after refitting. Closing
    fans, dipoles, and feature pseudonormals are prepared once per embedding.
    Concrete float64 queries run natively when the meshcore library is present;
    traced queries and a missing library take the JAX route. Both evaluate one
    fixed operation schedule (`phydrax._fixed_order`), so every route returns
    the same bits, ties included.
    """

    vertices: Array
    faces: Array
    bvh: PackedBVH
    boundary_offsets: Array
    boundary_edges: Array
    face_edges: Array
    edge_faces: Array
    vertex_corners: Array
    dipoles: Array
    feature_normals: Array

    @checked
    def __init__(
        self,
        mesh: TriangleMesh,
        *,
        policy: BVHBuildPolicy = BVHBuildPolicy(leaf_size=8),
    ) -> None:
        faces = np.asarray(mesh.faces)
        triangles = np.asarray(mesh.vertices)[faces]
        packed = prepare_bvh(
            np.min(triangles, axis=1),
            np.max(triangles, axis=1),
            policy=policy,
            dtype=mesh.vertices.dtype,
        )
        boundary_offsets, boundary_edges = _closing_boundaries(faces, packed)
        face_edges, edge_faces, vertex_corners = (
            jnp.asarray(table, dtype=jnp.int32)
            for table in _feature_incidence(faces, mesh.vertices.shape[0])
        )
        self.vertices = mesh.vertices
        self.faces = mesh.faces
        self.bvh = packed
        self.boundary_offsets = jnp.asarray(boundary_offsets, dtype=jnp.int32)
        self.boundary_edges = jnp.asarray(boundary_edges, dtype=jnp.int32)
        self.face_edges = face_edges
        self.edge_faces = edge_faces
        self.vertex_corners = vertex_corners
        self.dipoles = _dipoles(mesh.vertices, mesh.faces, packed)
        self.feature_normals = _feature_normals(
            mesh.vertices, mesh.faces, face_edges, edge_faces, vertex_corners
        )

    @property
    def triangles(self) -> Array:
        return self.vertices[self.faces]

    def refit(self, vertices: ArrayLike, /) -> TriangleBVH:
        """Return this topology refitted to differentiable current vertices."""
        values = jnp.asarray(vertices, dtype=self.vertices.dtype)
        if values.shape != self.vertices.shape:
            raise ValueError(f"vertices must have shape {self.vertices.shape}.")
        triangles = values[self.faces]
        packed = refit_packed_bvh_bounds(
            self.bvh, jnp.min(triangles, axis=1), jnp.max(triangles, axis=1)
        )
        return eqx.tree_at(
            lambda tree: (tree.vertices, tree.bvh, tree.dipoles, tree.feature_normals),
            self,
            (
                values,
                packed,
                _dipoles(values, self.faces, packed),
                _feature_normals(
                    values,
                    self.faces,
                    self.face_edges,
                    self.edge_faces,
                    self.vertex_corners,
                ),
            ),
        )

    def _points(self, points: ArrayLike, /) -> tuple[Array, tuple[int, ...]]:
        values = jnp.asarray(points, dtype=self.vertices.dtype)
        if values.ndim == 0 or values.shape[-1] != 3:
            raise ValueError("points must have trailing dimension 3.")
        return values.reshape((-1, 3)), values.shape[:-1]

    def _native(self, flat: Array, /) -> bool:
        return flat.dtype == jnp.float64 and native_point_queries(self, flat)

    def nearest_faces(self, points: ArrayLike, /, *, k: int = 1) -> BVHNearestResult:
        """Exact `k` nearest faces per point, ties ordered by face index."""
        flat, leading = self._points(points)
        if self._native(flat):
            nearest = triangle_nearest(
                host_tree_arrays(self.bvh),
                np.asarray(self.vertices),
                np.asarray(self.faces),
                np.asarray(flat),
                k=k,
            )
            return BVHNearestResult(
                items=jnp.asarray(nearest.faces.reshape((*leading, k)), dtype=jnp.int32),
                distance_squared=jnp.asarray(
                    nearest.distance_squared.reshape((*leading, k)), dtype=jnp.float64
                ),
            )

        def distance(point: Array, items: Array) -> Array:
            selected = self.vertices[self.faces[items]]
            offset = _closest_points_on_triangles(point, selected) - point[None, :]
            return dot3(offset, offset)

        result = bvh_nearest_items(self.bvh, flat, k=k, item_distance_squared=distance)
        return BVHNearestResult(
            items=result.items.reshape((*leading, k)),
            distance_squared=result.distance_squared.reshape((*leading, k)),
        )

    def query(self, points: ArrayLike, /) -> MeshQueryResult:
        flat, leading = self._points(points)
        if self._native(flat):
            nearest = triangle_nearest(
                host_tree_arrays(self.bvh),
                np.asarray(self.vertices),
                np.asarray(self.faces),
                np.asarray(flat),
                k=1,
            )
            face = jnp.asarray(nearest.faces[:, 0], dtype=jnp.int32)
            closest = jnp.asarray(nearest.closest[:, 0], dtype=jnp.float64)
        else:
            face = self.nearest_faces(flat).items[:, 0]
            closest = jax.vmap(
                lambda point, vertices: _closest_points_on_triangles(
                    point, vertices[None]
                )[0]
            )(flat, self.vertices[self.faces[face]])
        triangle = self.vertices[self.faces[face]]
        normal = cross3(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        normal = quotient(normal, norm3(normal)[:, None])
        return MeshQueryResult(
            closest_point=closest.reshape((*leading, 3)),
            distance=norm3(closest - flat).reshape(leading),
            face_index=face.reshape(leading),
            normal=normal.reshape((*leading, 3)),
        )

    def signed_distance(
        self, points: ArrayLike, /, *, sign: SignedDistanceSign = "pseudonormal"
    ) -> Array:
        """Signed distances to the surface, negative inside.

        `"pseudonormal"` signs by the angle-weighted pseudonormal of the closest
        feature (exact inside/outside for closed, consistently oriented,
        non-self-intersecting surfaces); `"winding_number"` signs by the exact
        generalized winding number (`|w| > 0.5` is inside, as `MeshRegion`),
        which also holds for open or imperfect surfaces.
        """
        sign_ = parse(sign, SignedDistanceSign, "sign")
        flat, leading = self._points(points)
        match sign_:
            case "pseudonormal":
                distance = self._pseudonormal_distance(flat)
            case "winding_number":
                magnitude = self.query(flat).distance
                inside = jnp.abs(self.winding_number(flat).values) > 0.5
                distance = jnp.where(inside, -magnitude, magnitude)
            case _:
                assert_never(sign_)
        return distance.reshape(leading)

    def _pseudonormal_distance(self, flat: Array, /) -> Array:
        if self._native(flat):
            distance, _, _ = triangle_signed_distance(
                host_tree_arrays(self.bvh),
                np.asarray(self.vertices),
                np.asarray(self.faces),
                np.asarray(self.feature_normals),
                np.asarray(flat),
            )
            return jnp.asarray(distance, dtype=jnp.float64)
        face = self.nearest_faces(flat).items[:, 0]
        closest, feature = jax.vmap(
            lambda point, vertices: _closest_triangle_features(point, vertices[None])
        )(flat, self.vertices[self.faces[face]])
        away = flat - closest[:, 0]
        normal = self.feature_normals[face, feature[:, 0]]
        magnitude = norm3(away)
        return jnp.where(dot3(away, normal) < 0.0, -magnitude, magnitude)

    def _leaf_solid_angle(self, point: Array, leaf: Array) -> Array:
        items = self.bvh.leaf_items[leaf]
        triangles = self.triangles[jnp.maximum(items, 0)]
        angles = _solid_angles(point, triangles[:, 0], triangles[:, 1], triangles[:, 2])
        return ordered_sum(jnp.where(items >= 0, angles, 0.0))

    def winding_number(self, points: ArrayLike, /) -> WindingNumberResult:
        """Exact generalized winding numbers by hierarchical closing fans."""
        flat, leading = self._points(points)
        if self._native(flat):
            native = triangle_winding_exact(
                host_tree_arrays(self.bvh),
                np.asarray(self.vertices),
                np.asarray(self.faces),
                np.asarray(self.boundary_offsets),
                np.asarray(self.boundary_edges),
                np.asarray(flat),
            )
            return WindingNumberResult(
                values=jnp.asarray(native.reshape(leading), dtype=jnp.float64),
                route=WindingNumberRoute.EXACT,
                opening_angle=None,
            )
        lanes = jnp.arange(_FAN_CHUNK, dtype=jnp.int32)
        edge_count = self.boundary_edges.shape[0]

        def inside(point: Any, node: Any) -> Any:
            return jnp.all(
                (point >= self.bvh.bbox_min[node]) & (point <= self.bvh.bbox_max[node])
            )

        def closing_fan(point: Any, node: Any) -> Any:
            if edge_count == 0:
                return jnp.zeros((), dtype=point.dtype)
            apex = product(0.5, self.bvh.bbox_min[node] + self.bvh.bbox_max[node])
            start = self.boundary_offsets[node]
            stop = self.boundary_offsets[node + 1]

            def chunk(state: Any) -> Any:
                offset, total = state
                index = offset + lanes
                edges = self.boundary_edges[jnp.clip(index, 0, edge_count - 1)]
                angles = _solid_angles(
                    point,
                    apex,
                    self.vertices[edges[:, 0]],
                    self.vertices[edges[:, 1]],
                )
                return offset + _FAN_CHUNK, total + ordered_sum(
                    jnp.where(index < stop, angles, 0.0)
                )

            _, total = jax.lax.while_loop(
                lambda state: state[0] < stop,
                chunk,
                (start, jnp.zeros((), dtype=point.dtype)),
            )
            return total

        values = bvh_hierarchical_sum(
            self.bvh,
            flat,
            open_node=inside,
            far_value=closing_fan,
            leaf_value=self._leaf_solid_angle,
        )
        return WindingNumberResult(
            values=quotient(values, 4.0 * jnp.pi).reshape(leading),
            route=WindingNumberRoute.EXACT,
            opening_angle=None,
        )

    def fast_winding_number(
        self, points: ArrayLike, /, *, opening_angle: float = 2.0
    ) -> WindingNumberResult:
        """Approximate winding numbers by per-node dipoles (Barill et al. 2018).

        A node whose area-weighted center lies farther than `opening_angle`
        times its radius from the query contributes its dipole term; closer
        nodes are opened and leaves are summed exactly.
        """
        if isinstance(opening_angle, bool) or not isinstance(opening_angle, (int, float)):
            raise TypeError("opening_angle must be a real number.")
        if not np.isfinite(opening_angle) or opening_angle <= 0.0:
            raise ValueError("opening_angle must be finite and positive.")
        flat, leading = self._points(points)
        if self._native(flat):
            native = triangle_winding_dipole(
                host_tree_arrays(self.bvh),
                np.asarray(self.vertices),
                np.asarray(self.faces),
                np.asarray(self.dipoles),
                float(opening_angle),
                np.asarray(flat),
            )
            return WindingNumberResult(
                values=jnp.asarray(native.reshape(leading), dtype=jnp.float64),
                route=WindingNumberRoute.FAST_DIPOLE,
                opening_angle=float(opening_angle),
            )
        node_normal = self.dipoles[:, :3]
        node_center = self.dipoles[:, 3:6]
        node_radius = self.dipoles[:, 6]
        beta = jnp.asarray(opening_angle, dtype=flat.dtype)

        def near(point: Any, node: Any) -> Any:
            return norm3(node_center[node] - point) <= beta * node_radius[node]

        def dipole(point: Any, node: Any) -> Any:
            offset = node_center[node] - point
            squares, moments = jax.lax.optimization_barrier(
                (offset * offset, node_normal[node] * offset)
            )
            distance = root(_sum3(squares))
            # A product feeding only a division cannot fuse: no barrier needed.
            return _sum3(moments) / ((distance * distance) * distance)

        values = bvh_hierarchical_sum(
            self.bvh,
            flat,
            open_node=near,
            far_value=dipole,
            leaf_value=self._leaf_solid_angle,
        )
        return WindingNumberResult(
            values=quotient(values, 4.0 * jnp.pi).reshape(leading),
            route=WindingNumberRoute.FAST_DIPOLE,
            opening_angle=float(opening_angle),
        )


__all__ = [
    "SegmentBVH",
    "SegmentQueryExecution",
    "SignedDistanceSign",
    "TriangleBVH",
    "WindingNumberResult",
    "WindingNumberRoute",
]
