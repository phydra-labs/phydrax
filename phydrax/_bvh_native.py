#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native traversals of one host ``PackedBVH``: the meshcore ``BVH`` C ABI.

``prepare_bvh`` owns the tree. Native queries validate and traverse its packed
arrays (``phx_mc_bvh_tree_view``), use the native worker policy for query
batches, and write caller-owned outputs.
Generic owners dispatch to them only for concrete float64 inputs while the
library is present (``native_point_queries``); traced inputs and a missing
library keep their JAX routes.
"""

from __future__ import annotations

import ctypes
import threading
from typing import final, NamedTuple

import jax
import numpy as np
from jax.core import Tracer

from ._meshcore import (
    _raise_for_call,
    load_meshcore,
    meshcore_available,
    MeshcoreLibrary,
    MeshcoreStatus,
)


# (node_min, node_max, left, right, leaf, leaf_items, item_min, item_max):
# float64 bounds and int64 indices on the host.
type HostTree = tuple[np.ndarray, ...]

# Native PHX_MC_WINDING_* routes.
_WINDING_EXACT = 0
_WINDING_FAST_DIPOLE = 1


class _TreeView(ctypes.Structure):
    _fields_ = (
        ("node_count", ctypes.c_int64),
        ("leaf_count", ctypes.c_int64),
        ("leaf_width", ctypes.c_int64),
        ("item_count", ctypes.c_int64),
        ("node_min", ctypes.c_void_p),
        ("node_max", ctypes.c_void_p),
        ("node_size", ctypes.c_void_p),
        ("left", ctypes.c_void_p),
        ("right", ctypes.c_void_p),
        ("leaf", ctypes.c_void_p),
        ("leaf_items", ctypes.c_void_p),
        ("item_min", ctypes.c_void_p),
        ("item_max", ctypes.c_void_p),
    )


def _pointer(array: np.ndarray, /) -> int:
    return array.ctypes.data


def _opt_pointer(array: np.ndarray | None, /) -> int | None:
    if array is None or array.size == 0:
        return None
    return array.ctypes.data


def _resolve_parallelism(parallelism: int | None, /) -> int:
    from ._exact_kernels import exact_kernel_parallelism

    if parallelism is None:
        return exact_kernel_parallelism()
    if isinstance(parallelism, bool) or not isinstance(parallelism, (int, np.integer)):
        raise TypeError("parallelism must be an integer.")
    workers = int(parallelism)
    if workers < 1 or workers > np.iinfo(np.int32).max:
        raise ValueError("parallelism must be positive and fit in int32.")
    return workers


def tree_view(
    tree: HostTree, /, *, point_query: bool = False, snapshot: bool = False
) -> tuple[_TreeView, tuple[np.ndarray, ...]]:
    """The native view of a host tree and the contiguous arrays it points into.

    The caller keeps the returned arrays alive while the view is in use.
    Point queries validate index values in their C entry points and do not
    use the extent sum that orders pair-stream descent.
    Snapshots isolate multi-pass native validation from caller mutation.
    """
    if len(tree) != 8:
        raise ValueError("host trees require eight arrays.")
    for index, value in enumerate(tree):
        dtype = np.float64 if index in (0, 1, 6, 7) else np.int64
        if not isinstance(value, np.ndarray) or value.dtype != dtype:
            raise ValueError("host tree bounds must be float64 and indices int64.")
    if snapshot:
        tree = tuple(_snapshot_bank(value) for value in tree)
    node_min, node_max, left, right, leaf, leaf_items, item_min, item_max = tree
    if (
        node_min.ndim != 2
        or node_min.shape[0] < 1
        or node_min.shape[1] < 1
        or node_max.shape != node_min.shape
    ):
        raise ValueError("node bounds must share one nonempty (nodes, dimension) shape.")
    node_count, dimension = node_min.shape
    if point_query and dimension != 3:
        raise ValueError("Native point queries require three-dimensional tree bounds.")
    if any(value.shape != (node_count,) for value in (left, right, leaf)):
        raise ValueError("node metadata must have one entry per node.")
    if leaf_items.ndim != 2 or leaf_items.shape[1] < 1:
        raise ValueError("leaf items must have shape (leaves, positive leaf width).")
    if (
        item_min.ndim != 2
        or item_min.shape[1] != dimension
        or item_max.shape != item_min.shape
    ):
        raise ValueError("item bounds must share the node dimension and one shape.")
    if not point_query:
        if np.any(leaf >= leaf_items.shape[0]):
            raise ValueError("node leaf indices exceed the leaf array.")
        internal = leaf < 0
        if any(
            np.any((value[internal] < 0) | (value[internal] >= node_count))
            for value in (left, right)
        ):
            raise ValueError("child indices exceed the node arrays.")
        if np.any(leaf_items >= item_min.shape[0]):
            raise ValueError("leaf item indices exceed the item bounds.")
    arrays = tree if snapshot else tuple(np.ascontiguousarray(value) for value in tree)
    node_min, node_max, left, right, leaf, leaf_items, item_min, item_max = arrays
    node_size = (
        None
        if point_query
        else np.ascontiguousarray(np.sum(node_max - node_min, axis=-1))
    )
    view = _TreeView(
        int(node_min.shape[0]),
        int(leaf_items.shape[0]),
        int(leaf_items.shape[1]),
        int(item_min.shape[0]),
        _pointer(node_min),
        _pointer(node_max),
        None if node_size is None else _pointer(node_size),
        *(_pointer(array) for array in arrays[2:]),
    )
    return view, arrays if node_size is None else (*arrays, node_size)


def native_point_queries(*values: object) -> bool:
    """Whether native point queries apply: the library is present and no leaf is traced."""
    if not meshcore_available():
        return False
    return not any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(values))


def _points(points: np.ndarray, /) -> np.ndarray:
    values = np.ascontiguousarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("points must have shape (queries, 3).")
    return values


def _simplices(
    vertices: np.ndarray, simplices: np.ndarray, corners: int, item_count: int, /
) -> tuple[np.ndarray, np.ndarray]:
    vertex_values = np.ascontiguousarray(vertices, dtype=np.float64)
    raw_simplices = np.asarray(simplices)
    if vertex_values.ndim != 2 or vertex_values.shape[1] != 3:
        raise ValueError("vertices must have shape (vertices, 3).")
    if np.issubdtype(raw_simplices.dtype, np.bool_) or not np.issubdtype(
        raw_simplices.dtype, np.integer
    ):
        raise TypeError("simplices must be an integer array.")
    if raw_simplices.ndim != 2 or raw_simplices.shape[1] != corners:
        raise ValueError(f"simplices must have shape (items, {corners}).")
    if raw_simplices.shape[0] != item_count:
        raise ValueError("Native point queries require one simplex per tree item.")
    vertex_count = vertex_values.shape[0]
    if raw_simplices.size:
        if raw_simplices.dtype.kind == "i" and np.any(raw_simplices < 0):
            raise ValueError("simplex vertex indices must be non-negative.")
        if np.any(raw_simplices >= vertex_count):
            raise ValueError("simplex vertex indices exceed the vertex array.")
        if np.any(raw_simplices > int(np.iinfo(np.int32).max)):
            raise OverflowError("simplex vertex indices exceed the native int32 range.")
    simplex_values = np.ascontiguousarray(raw_simplices, dtype=np.int32)
    return vertex_values, simplex_values


class TriangleNearest(NamedTuple):
    """The k nearest faces per point ordered by (squared distance, face index).

    ``faces`` is ``-1``, ``distance_squared`` infinite, ``closest`` NaN and
    ``features`` ``-1`` where fewer than ``k`` faces have finite distances.
    Features: 0 face, 1/2/3 edges (a,b) (b,c) (c,a), 4/5/6 corners a/b/c.
    """

    faces: np.ndarray
    distance_squared: np.ndarray
    closest: np.ndarray
    features: np.ndarray


def triangle_nearest(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    /,
    *,
    k: int,
) -> TriangleNearest:
    """The ``k`` nearest triangles of every point, ties to the lower face index."""
    from ._exact_kernels import exact_kernel_parallelism

    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, faces, 3, tree[6].shape[0])
    queries = _points(points)
    count = queries.shape[0]
    found = np.empty((count, k), dtype=np.int32)
    squared = np.empty((count, k), dtype=np.float64)
    closest = np.empty((count, k, 3), dtype=np.float64)
    features = np.empty((count, k), dtype=np.int8)
    status = load_meshcore()["phx_mc_bvh_query_nearest_triangles"](
        ctypes.addressof(view),
        vertex_values.shape[0],
        _pointer(vertex_values),
        _pointer(face_values),
        count,
        _pointer(queries),
        k,
        _pointer(found),
        _pointer(squared),
        _pointer(closest),
        _pointer(features),
        exact_kernel_parallelism(),
    )
    del arrays
    _raise_for_call(status, "bvh_query_nearest_triangles")
    return TriangleNearest(found, squared, closest, features)


def triangle_signed_distance(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    feature_normals: np.ndarray,
    points: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(signed distance, nearest face, closest point)`` by feature pseudonormals."""
    from ._exact_kernels import exact_kernel_parallelism

    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, faces, 3, tree[6].shape[0])
    normals = np.ascontiguousarray(feature_normals, dtype=np.float64)
    if normals.shape != (face_values.shape[0], 7, 3):
        raise ValueError("feature normals must have shape (faces, 7, 3).")
    queries = _points(points)
    count = queries.shape[0]
    distance = np.empty((count,), dtype=np.float64)
    found = np.empty((count,), dtype=np.int32)
    closest = np.empty((count, 3), dtype=np.float64)
    status = load_meshcore()["phx_mc_bvh_query_signed_distance"](
        ctypes.addressof(view),
        vertex_values.shape[0],
        _pointer(vertex_values),
        _pointer(face_values),
        _pointer(normals),
        count,
        _pointer(queries),
        _pointer(distance),
        _pointer(found),
        _pointer(closest),
        exact_kernel_parallelism(),
    )
    del arrays
    _raise_for_call(status, "bvh_query_signed_distance")
    return distance, found, closest


def _winding(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    route: int,
    offsets: np.ndarray | None,
    edges: np.ndarray | None,
    dipoles: np.ndarray | None,
    opening_angle: float,
    /,
) -> np.ndarray:
    from ._exact_kernels import exact_kernel_parallelism

    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, faces, 3, tree[6].shape[0])
    queries = _points(points)
    values = np.empty((queries.shape[0],), dtype=np.float64)
    status = load_meshcore()["phx_mc_bvh_query_winding"](
        ctypes.addressof(view),
        vertex_values.shape[0],
        _pointer(vertex_values),
        _pointer(face_values),
        route,
        None if offsets is None else _pointer(offsets),
        0 if edges is None else edges.shape[0],
        None if edges is None or edges.shape[0] == 0 else _pointer(edges),
        None if dipoles is None else _pointer(dipoles),
        opening_angle,
        queries.shape[0],
        _pointer(queries),
        _pointer(values),
        exact_kernel_parallelism(),
    )
    del arrays
    _raise_for_call(status, "bvh_query_winding")
    return values


def triangle_winding_exact(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    boundary_offsets: np.ndarray,
    boundary_edges: np.ndarray,
    points: np.ndarray,
    /,
) -> np.ndarray:
    """Exact generalized winding numbers by hierarchical closing fans."""
    raw_offsets = np.asarray(boundary_offsets)
    if np.issubdtype(raw_offsets.dtype, np.bool_) or not np.issubdtype(
        raw_offsets.dtype, np.integer
    ):
        raise TypeError("boundary_offsets must be an integer array.")
    if raw_offsets.shape != (tree[0].shape[0] + 1,):
        raise ValueError("boundary offsets must have one entry per node plus one.")
    if raw_offsets.dtype.kind == "u" and np.any(
        raw_offsets > int(np.iinfo(np.int64).max)
    ):
        raise OverflowError("boundary_offsets exceed the native int64 range.")
    offsets = np.ascontiguousarray(raw_offsets, dtype=np.int64)

    raw_edges = np.asarray(boundary_edges)
    if np.issubdtype(raw_edges.dtype, np.bool_) or not np.issubdtype(
        raw_edges.dtype, np.integer
    ):
        raise TypeError("boundary_edges must be an integer array.")
    if raw_edges.ndim != 2 or raw_edges.shape[1] != 2:
        raise ValueError("boundary edges must have shape (edges, 2).")
    vertex_count = np.asarray(vertices).shape[0] if np.asarray(vertices).ndim >= 1 else 0
    if raw_edges.size:
        if raw_edges.dtype.kind == "i" and np.any(raw_edges < 0):
            raise ValueError("boundary edge vertex indices must be non-negative.")
        if np.any(raw_edges >= vertex_count):
            raise ValueError("boundary edge vertex indices exceed the vertex array.")
        if np.any(raw_edges > int(np.iinfo(np.int32).max)):
            raise OverflowError("boundary edge indices exceed the native int32 range.")
    edges = np.ascontiguousarray(raw_edges, dtype=np.int32)
    return _winding(
        tree, vertices, faces, points, _WINDING_EXACT, offsets, edges, None, 0.0
    )


def triangle_winding_dipole(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    dipoles: np.ndarray,
    opening_angle: float,
    points: np.ndarray,
    /,
) -> np.ndarray:
    """Approximate winding numbers by per-node dipoles (Barill et al. 2018)."""
    table = np.ascontiguousarray(dipoles, dtype=np.float64)
    if table.shape != (tree[0].shape[0], 7):
        raise ValueError("dipoles must have shape (nodes, 7).")
    return _winding(
        tree,
        vertices,
        faces,
        points,
        _WINDING_FAST_DIPOLE,
        None,
        None,
        table,
        opening_angle,
    )


class TetrahedronLocation(NamedTuple):
    """Lowest accepting affine tetrahedron per point and every accepting cell.

    ``status`` holds ``CellLocationStatus`` codes (located, outside,
    degenerate cell, nonfinite); ``candidates`` lists the accepting cells
    ascending, ``-1`` padded, with their reference coordinates.
    """

    cells: np.ndarray
    reference: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    status: np.ndarray
    containing: np.ndarray
    candidates: np.ndarray
    candidate_reference: np.ndarray


def _locate_call(
    library: MeshcoreLibrary,
    handle: ctypes.c_void_p,
    mask: np.ndarray | None,
    queries: np.ndarray,
    capacity: int,
    /,
) -> TetrahedronLocation:
    from ._exact_kernels import exact_kernel_parallelism

    count = queries.shape[0]
    result = TetrahedronLocation(
        np.empty((count,), dtype=np.int32),
        np.empty((count, 3), dtype=np.float64),
        np.empty((count,), dtype=np.float64),
        np.empty((count,), dtype=np.float64),
        np.empty((count,), dtype=np.int32),
        np.empty((count,), dtype=np.int32),
        np.empty((count, capacity), dtype=np.int32),
        np.empty((count, capacity, 3), dtype=np.float64),
    )
    status = library["phx_mc_affine_tet_locator_query"](
        handle,
        None if mask is None else _pointer(mask),
        count,
        _pointer(queries),
        capacity,
        *(_pointer(array) for array in result),
        exact_kernel_parallelism(),
    )
    _raise_for_call(status, "affine_tet_locator_query")
    return result


def _snapshot_bank(values: np.ndarray, /) -> np.ndarray:
    """Borrow only contiguous, aligned storage with an immutable base."""
    if type(values) is np.ndarray and values.flags.aligned and values.flags.c_contiguous:
        base: object = values
        while type(base) is np.ndarray and not base.flags.writeable:
            base = base.base
        # A read-only JAX export can still alias writable NumPy storage
        # through device_put(may_alias=True), so it is not a sealed bank.
        if isinstance(base, bytes):
            return values
    snapshot = np.array(values, copy=True, order="C")
    snapshot.setflags(write=False)
    return snapshot


@final
class AffineTetrahedronLocator:
    """Checked native preorder and the immutable banks it borrows."""

    __slots__ = ("_banks", "_cell_count", "_handle", "_library")

    def __init__(
        self,
        library: MeshcoreLibrary,
        tree: HostTree,
        vertices: np.ndarray,
        cells: np.ndarray,
        tolerance: float,
        /,
    ) -> None:
        self._library = library
        self._handle = ctypes.c_void_p()
        view, arrays = tree_view(tree, point_query=True, snapshot=True)
        vertex_values, cell_values = _simplices(vertices, cells, 4, view.item_count)
        self._cell_count = cell_values.shape[0]
        # Packed nodes own their bounds and links. Only leaf items, item
        # bounds and the tetrahedral banks must outlive preparation.
        vertex_values = _snapshot_bank(vertex_values)
        cell_values = _snapshot_bank(cell_values)
        self._banks = (*arrays[5:], vertex_values, cell_values)
        status = library["phx_mc_affine_tet_locator_prepare"](
            ctypes.addressof(view),
            vertex_values.shape[0],
            _pointer(vertex_values),
            _pointer(cell_values),
            tolerance,
            ctypes.byref(self._handle),
        )
        _raise_for_call(status, "affine_tet_locator_prepare")

    def __copy__(self) -> AffineTetrahedronLocator:
        return self

    def __deepcopy__(self, memo: dict[int, object], /) -> AffineTetrahedronLocator:
        return self

    def __del__(self) -> None:
        self._library["phx_mc_affine_tet_locator_free"](self._handle)

    def locate(
        self, points: np.ndarray, /, *, cell_mask: np.ndarray | None
    ) -> TetrahedronLocation:
        """Return every accepting cell in ascending order, with native evidence."""
        mask = None
        if cell_mask is not None:
            mask = np.ascontiguousarray(cell_mask, dtype=np.uint8)
            if mask.shape != (self._cell_count,):
                raise ValueError("cell_mask must have one entry per cell.")
        queries = _points(points)
        capacity = 4
        library, handle = self._library, self._handle
        result = _locate_call(library, handle, mask, queries, capacity)
        width = max(1, int(np.max(result.containing, initial=0)))
        if width > capacity:
            wide = np.flatnonzero(result.containing > capacity)
            again = _locate_call(library, handle, mask, queries[wide], width)
            candidates = np.full((queries.shape[0], width), -1, dtype=np.int32)
            candidate_reference = np.zeros((queries.shape[0], width, 3), dtype=np.float64)
            candidates[:, :capacity] = result.candidates
            candidate_reference[:, :capacity] = result.candidate_reference
            candidates[wide] = again.candidates
            candidate_reference[wide] = again.candidate_reference
            return result._replace(
                candidates=candidates, candidate_reference=candidate_reference
            )
        return result._replace(
            candidates=result.candidates[:, :width],
            candidate_reference=result.candidate_reference[:, :width],
        )


class TriangleRayHits(NamedTuple):
    """Native oriented-triangle ray intersection results and traversal evidence."""

    triangles: np.ndarray
    entity_ids: np.ndarray
    distances: np.ndarray
    points: np.ndarray
    barycentric: np.ndarray
    normals: np.ndarray
    front_facing: np.ndarray
    tie_count: np.ndarray
    uniqueness_margin: np.ndarray
    traversal_steps: np.ndarray
    triangle_tests: np.ndarray
    status: np.ndarray


def _validate_ray_entity_ids(
    entity_ids: np.ndarray | None, face_count: int, /
) -> np.ndarray | None:
    if entity_ids is None:
        return None
    raw = np.asarray(entity_ids)
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("entity_ids must be an integer array.")
    if raw.shape != (face_count,):
        raise ValueError("entity_ids must have shape (faces,).")
    if raw.size:
        if raw.dtype.kind == "i" and np.any(raw < 0):
            raise ValueError("entity_ids must be non-negative.")
        if np.any(raw > int(np.iinfo(np.int32).max)):
            raise OverflowError("entity_ids exceed the native int32 range.")
    return np.ascontiguousarray(raw, dtype=np.int32)


def _validate_ray_parameters(
    any_hit: bool,
    stack_capacity: int,
    max_traversal_steps: int,
    determinant_tolerance: float,
    barycentric_tolerance: float,
    forward_tolerance: float,
    tie_tolerance: float,
    parallelism: int | None,
    /,
) -> tuple[int, int, int, float, float, float, float, int]:
    from ._exact_kernels import exact_kernel_parallelism

    if not isinstance(any_hit, bool):
        raise TypeError("any_hit must be a bool.")
    for name, value in (
        ("stack_capacity", stack_capacity),
        ("max_traversal_steps", max_traversal_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
    stack_cap = int(stack_capacity)
    max_steps = int(max_traversal_steps)
    if stack_cap < 1 or stack_cap > int(np.iinfo(np.int32).max):
        raise ValueError("stack_capacity must lie in [1, int32.max].")
    if max_steps < 0 or max_steps > int(np.iinfo(np.int32).max):
        raise ValueError("max_traversal_steps must lie in [0, int32.max].")
    det_tol = float(determinant_tolerance)
    bary_tol = float(barycentric_tolerance)
    fwd_tol = float(forward_tolerance)
    tie_tol = float(tie_tolerance)
    if not np.isfinite(det_tol) or det_tol <= 0.0:
        raise ValueError("determinant_tolerance must be finite and positive.")
    if any(not np.isfinite(v) or v < 0.0 for v in (bary_tol, fwd_tol, tie_tol)):
        raise ValueError("Ray tolerances must be finite and non-negative.")
    if parallelism is None:
        workers = exact_kernel_parallelism()
    else:
        if isinstance(parallelism, bool) or not isinstance(
            parallelism, (int, np.integer)
        ):
            raise TypeError("parallelism must be an integer.")
        workers = int(parallelism)
        if workers < 1 or workers > int(np.iinfo(np.int32).max):
            raise ValueError("parallelism must be positive and fit in int32.")
    return (
        1 if any_hit else 0,
        stack_cap,
        max_steps,
        det_tol,
        bary_tol,
        fwd_tol,
        tie_tol,
        workers,
    )


def triangle_ray_intersect(
    tree: HostTree,
    vertices: np.ndarray,
    triangles: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    max_distances: np.ndarray | None = None,
    /,
    *,
    entity_ids: np.ndarray | None = None,
    any_hit: bool = False,
    stack_capacity: int = 64,
    max_traversal_steps: int = 0,
    determinant_tolerance: float = 1e-12,
    barycentric_tolerance: float = 1e-10,
    forward_tolerance: float = 1e-9,
    tie_tolerance: float = 1e-9,
    parallelism: int | None = None,
) -> TriangleRayHits:
    """Native BVH ray intersection over oriented triangles in binary64."""
    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, triangles, 3, tree[6].shape[0])
    entity_values = _validate_ray_entity_ids(entity_ids, face_values.shape[0])
    origin_values = _points(origins)
    direction_values = _points(directions)
    if direction_values.shape != origin_values.shape:
        raise ValueError("origins and directions must share shape (queries, 3).")
    count = origin_values.shape[0]
    max_dist_values: np.ndarray | None = None
    if max_distances is not None:
        max_dist_values = np.ascontiguousarray(max_distances, dtype=np.float64)
        if max_dist_values.shape != (count,):
            raise ValueError("max_distances must have shape (queries,).")
    (
        any_flag,
        stack_cap,
        max_steps,
        det_tol,
        bary_tol,
        fwd_tol,
        tie_tol,
        workers,
    ) = _validate_ray_parameters(
        any_hit,
        stack_capacity,
        max_traversal_steps,
        determinant_tolerance,
        barycentric_tolerance,
        forward_tolerance,
        tie_tolerance,
        parallelism,
    )

    triangles_out = np.empty((count,), dtype=np.int32)
    entity_ids_out = np.empty((count,), dtype=np.int32)
    distances_out = np.empty((count,), dtype=np.float64)
    points_out = np.empty((count, 3), dtype=np.float64)
    barycentric_out = np.empty((count, 3), dtype=np.float64)
    normals_out = np.empty((count, 3), dtype=np.float64)
    front_facing_raw = np.empty((count,), dtype=np.uint8)
    tie_count_out = np.empty((count,), dtype=np.int32)
    uniqueness_margin_out = np.empty((count,), dtype=np.float64)
    traversal_steps_out = np.empty((count,), dtype=np.int32)
    triangle_tests_out = np.empty((count,), dtype=np.int32)
    status_out = np.empty((count,), dtype=np.int32)

    status = load_meshcore()["phx_mc_bvh_query_rays"](
        ctypes.addressof(view),
        vertex_values.shape[0],
        _pointer(vertex_values),
        _pointer(face_values),
        None if entity_values is None else _pointer(entity_values),
        count,
        _pointer(origin_values),
        _pointer(direction_values),
        None if max_dist_values is None else _pointer(max_dist_values),
        any_flag,
        stack_cap,
        max_steps,
        det_tol,
        bary_tol,
        fwd_tol,
        tie_tol,
        _pointer(triangles_out),
        _pointer(entity_ids_out),
        _pointer(distances_out),
        _pointer(points_out),
        _pointer(barycentric_out),
        _pointer(normals_out),
        _pointer(front_facing_raw),
        _pointer(tie_count_out),
        _pointer(uniqueness_margin_out),
        _pointer(traversal_steps_out),
        _pointer(triangle_tests_out),
        _pointer(status_out),
        workers,
    )
    del arrays
    _raise_for_call(status, "bvh_query_rays")
    return TriangleRayHits(
        triangles_out,
        entity_ids_out,
        distances_out,
        points_out,
        barycentric_out,
        normals_out,
        front_facing_raw.view(np.bool_),
        tie_count_out,
        uniqueness_margin_out,
        traversal_steps_out,
        triangle_tests_out,
        status_out,
    )


class PointNearest(NamedTuple):
    """The k nearest 3D points per query ordered by (distance_squared, index)."""

    indices: np.ndarray
    distance_squared: np.ndarray


def bvh_query_nearest_points(
    tree: HostTree,
    points: np.ndarray,
    queries: np.ndarray,
    /,
    *,
    k: int,
    exclude_self_index: bool = False,
    parallelism: int | None = None,
) -> PointNearest:
    """Exact k nearest 3D points over a caller-built host ``PackedBVH``."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    k_val = int(k)
    if k_val < 1 or k_val > np.iinfo(np.int32).max:
        raise ValueError("k must lie in [1, int32.max].")
    if not isinstance(exclude_self_index, bool):
        raise TypeError("exclude_self_index must be a bool.")
    workers = _resolve_parallelism(parallelism)
    view, arrays = tree_view(tree, point_query=True)
    point_values = _points(points)
    if point_values.shape[0] < tree[6].shape[0]:
        raise ValueError("points must contain at least as many rows as tree items.")
    query_values = _points(queries)
    query_count = query_values.shape[0]
    out_indices = np.empty((query_count, k_val), dtype=np.int64)
    out_dist_sq = np.empty((query_count, k_val), dtype=np.float64)
    status = load_meshcore()["phx_mc_bvh_query_nearest_points"](
        ctypes.addressof(view),
        point_values.shape[0],
        _opt_pointer(point_values),
        query_count,
        _opt_pointer(query_values),
        k_val,
        1 if exclude_self_index else 0,
        workers,
        _opt_pointer(out_indices),
        _opt_pointer(out_dist_sq),
    )
    del arrays
    _raise_for_call(status, "bvh_query_nearest_points")
    return PointNearest(out_indices, out_dist_sq)


POLY_LOCATE_OUTSIDE = 0
POLY_LOCATE_INTERIOR = 1
POLY_LOCATE_BOUNDARY = 2
POLY_LOCATE_NONFINITE = 3


class PolyhedralLocation(NamedTuple):
    """Exact planar-face polyhedral cell containment results per query point."""

    counts: np.ndarray
    cells: np.ndarray
    statuses: np.ndarray


def _polyhedral_query_call(
    library: MeshcoreLibrary,
    handle: ctypes.c_void_p,
    mask: np.ndarray | None,
    queries: np.ndarray,
    max_cells_per_query: int,
    workers: int,
    /,
) -> PolyhedralLocation:
    count = queries.shape[0]
    out_counts = np.empty((count,), dtype=np.int32)
    out_cells = np.empty((count, max_cells_per_query), dtype=np.int32)
    out_statuses = np.empty((count,), dtype=np.int32)
    status = library["phx_mc_polyhedral_locator_query"](
        handle,
        None if mask is None else _opt_pointer(mask),
        count,
        _opt_pointer(queries),
        max_cells_per_query,
        workers,
        _opt_pointer(out_counts),
        _opt_pointer(out_cells),
        _opt_pointer(out_statuses),
    )
    _raise_for_call(status, "polyhedral_locator_query")
    return PolyhedralLocation(out_counts, out_cells, out_statuses)


@final
class PolyhedralCellLocator:
    """Owned native SAH-BVH exact polyhedral cell locator."""

    __slots__ = ("_cell_count", "_handle", "_library", "_lock")

    def __init__(
        self,
        vertices: np.ndarray,
        cell_tri_offsets: np.ndarray,
        tri_vertices: np.ndarray,
        /,
        *,
        cell_lower: np.ndarray | None = None,
        cell_upper: np.ndarray | None = None,
        leaf_size: int = 0,
        library: MeshcoreLibrary | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._handle = ctypes.c_void_p()
        self._library = load_meshcore() if library is None else library
        self._cell_count = 0

        vertex_values = _points(vertices)
        raw_offsets = np.asarray(cell_tri_offsets)
        if np.issubdtype(raw_offsets.dtype, np.bool_) or not np.issubdtype(
            raw_offsets.dtype, np.integer
        ):
            raise TypeError("cell_tri_offsets must be an integer array.")
        if raw_offsets.ndim != 1 or raw_offsets.shape[0] < 1:
            raise ValueError("cell_tri_offsets must have shape (cell_count + 1,).")
        if raw_offsets.dtype.kind == "u" and np.any(raw_offsets > np.iinfo(np.int64).max):
            raise OverflowError("cell_tri_offsets exceed the native int64 range.")
        offsets = np.ascontiguousarray(raw_offsets, dtype=np.int64)
        cell_count = offsets.shape[0] - 1

        raw_tris = np.asarray(tri_vertices)
        if np.issubdtype(raw_tris.dtype, np.bool_) or not np.issubdtype(
            raw_tris.dtype, np.integer
        ):
            raise TypeError("tri_vertices must be an integer array.")
        if raw_tris.ndim != 2 or raw_tris.shape[1] != 3:
            raise ValueError("tri_vertices must have shape (tri_count, 3).")
        if raw_tris.size:
            if raw_tris.dtype.kind == "i" and np.any(raw_tris < 0):
                raise ValueError("tri_vertices indices must be non-negative.")
            if np.any(raw_tris >= vertex_values.shape[0]):
                raise ValueError("tri_vertices indices exceed the vertex array.")
            if np.any(raw_tris > np.iinfo(np.int32).max):
                raise OverflowError("tri_vertices indices exceed the native int32 range.")
        tris = np.ascontiguousarray(raw_tris, dtype=np.int32)

        if (cell_lower is None) != (cell_upper is None):
            raise ValueError(
                "cell_lower and cell_upper must both be provided or omitted."
            )
        lower_arr: np.ndarray | None = None
        upper_arr: np.ndarray | None = None
        if cell_lower is not None and cell_upper is not None:
            lower_arr = np.ascontiguousarray(cell_lower, dtype=np.float64)
            upper_arr = np.ascontiguousarray(cell_upper, dtype=np.float64)
            if lower_arr.shape != (cell_count, 3) or upper_arr.shape != (cell_count, 3):
                raise ValueError(
                    f"cell_lower and cell_upper must have shape ({cell_count}, 3)."
                )

        if isinstance(leaf_size, bool) or not isinstance(leaf_size, (int, np.integer)):
            raise TypeError("leaf_size must be an integer.")
        leaf = int(leaf_size)
        if leaf < 0 or leaf > np.iinfo(np.int64).max:
            raise ValueError("leaf_size must be a non-negative int64.")

        handle = ctypes.c_void_p()
        status = self._library["phx_mc_polyhedral_locator_prepare"](
            vertex_values.shape[0],
            _opt_pointer(vertex_values),
            cell_count,
            _pointer(offsets),
            tris.shape[0],
            _opt_pointer(tris),
            None if lower_arr is None else _opt_pointer(lower_arr),
            None if upper_arr is None else _opt_pointer(upper_arr),
            leaf,
            ctypes.byref(handle),
        )
        _raise_for_call(status, "polyhedral_locator_prepare")
        self._handle = handle
        self._cell_count = cell_count

    @property
    def cell_count(self) -> int:
        return self._cell_count

    @property
    def closed(self) -> bool:
        return not bool(self._handle.value)

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            if not handle.value:
                return
            self._handle = ctypes.c_void_p()
        self._library["phx_mc_polyhedral_locator_free"](handle)

    def __enter__(self) -> PolyhedralCellLocator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def locate(
        self,
        points: np.ndarray,
        /,
        *,
        cell_mask: np.ndarray | None = None,
        max_cells_per_query: int | None = None,
        parallelism: int | None = None,
    ) -> PolyhedralLocation:
        """Locate query points across planar-face polyhedral cells."""
        mask: np.ndarray | None = None
        if cell_mask is not None:
            mask = np.ascontiguousarray(cell_mask, dtype=np.uint8)
            if mask.shape != (self._cell_count,):
                raise ValueError("cell_mask must have one entry per cell.")
        queries = _points(points)
        workers = _resolve_parallelism(parallelism)
        explicit_cap: int | None = None
        if max_cells_per_query is not None:
            if isinstance(max_cells_per_query, bool) or not isinstance(
                max_cells_per_query, (int, np.integer)
            ):
                raise TypeError("max_cells_per_query must be an integer.")
            explicit_cap = int(max_cells_per_query)
            if explicit_cap < 0 or explicit_cap > np.iinfo(np.int32).max:
                raise ValueError("max_cells_per_query must lie in [0, int32.max].")

        with self._lock:
            handle = self._handle
            if not handle.value:
                raise ValueError("PolyhedralCellLocator has been closed.")
            if explicit_cap is not None:
                return _polyhedral_query_call(
                    self._library, handle, mask, queries, explicit_cap, workers
                )
            initial_cap = 8 if self._cell_count == 0 else min(8, self._cell_count)
            result = _polyhedral_query_call(
                self._library, handle, mask, queries, initial_cap, workers
            )
            width = int(np.max(result.counts, initial=0))
            if width > initial_cap:
                wide = np.flatnonzero(result.counts > initial_cap)
                again = _polyhedral_query_call(
                    self._library, handle, mask, queries[wide], width, workers
                )
                cells = np.full((queries.shape[0], width), -1, dtype=np.int32)
                cells[:, :initial_cap] = result.cells
                cells[wide] = again.cells
                return PolyhedralLocation(result.counts, cells, result.statuses)
            return PolyhedralLocation(
                result.counts, result.cells[:, :width], result.statuses
            )


EXACT_DIST_POINTS = 0
EXACT_DIST_TRIANGLE_CENTROIDS = 1


class ExactTriangleDistanceBounds(NamedTuple):
    """Certified outward-rounded binary64 distance bounds to a triangle surface."""

    lower: np.ndarray
    upper: np.ndarray
    nearest_faces: np.ndarray
    item_status: np.ndarray


def bvh_exact_triangle_distance_bounds(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    /,
    *,
    query_mode: int = EXACT_DIST_POINTS,
    hint_faces: np.ndarray | None = None,
    cutoff_lower: np.ndarray | None = None,
    parallelism: int | None = None,
) -> ExactTriangleDistanceBounds:
    """Certified outward-rounded binary64 distance bounds over a host ``PackedBVH``."""
    if isinstance(query_mode, bool) or not isinstance(query_mode, (int, np.integer)):
        raise TypeError("query_mode must be an integer.")
    mode = int(query_mode)
    if mode not in (EXACT_DIST_POINTS, EXACT_DIST_TRIANGLE_CENTROIDS):
        raise ValueError(
            "query_mode must be EXACT_DIST_POINTS or EXACT_DIST_TRIANGLE_CENTROIDS."
        )
    workers = _resolve_parallelism(parallelism)
    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, faces, 3, tree[6].shape[0])

    raw_queries = np.ascontiguousarray(queries, dtype=np.float64)
    if mode == EXACT_DIST_POINTS:
        if raw_queries.ndim != 2 or raw_queries.shape[1] != 3:
            raise ValueError("Point queries must have shape (queries, 3).")
        query_values = raw_queries
    else:
        if raw_queries.ndim == 3 and raw_queries.shape[1:] == (3, 3):
            query_values = np.ascontiguousarray(
                raw_queries.reshape((raw_queries.shape[0], 9)), dtype=np.float64
            )
        elif raw_queries.ndim == 2 and raw_queries.shape[1] == 9:
            query_values = raw_queries
        else:
            raise ValueError(
                "Triangle centroid queries must have shape (queries, 9) or (queries, 3, 3)."
            )
    count = query_values.shape[0]

    hint_arr: np.ndarray | None = None
    if hint_faces is not None:
        raw_hint = np.asarray(hint_faces)
        if np.issubdtype(raw_hint.dtype, np.bool_) or not np.issubdtype(
            raw_hint.dtype, np.integer
        ):
            raise TypeError("hint_faces must be an integer array.")
        if raw_hint.shape != (count,):
            raise ValueError("hint_faces must have shape (queries,).")
        if raw_hint.size:
            if np.any(raw_hint < -1) or np.any(raw_hint >= face_values.shape[0]):
                raise ValueError("hint_faces values must lie in [-1, face_count - 1].")
        hint_arr = np.ascontiguousarray(raw_hint, dtype=np.int32)

    cutoff_arr: np.ndarray | None = None
    if cutoff_lower is not None:
        cutoff_arr = np.ascontiguousarray(cutoff_lower, dtype=np.float64)
        if cutoff_arr.shape != (count,):
            raise ValueError("cutoff_lower must have shape (queries,).")

    out_lower = np.empty((count,), dtype=np.float64)
    out_upper = np.empty((count,), dtype=np.float64)
    out_nearest = np.empty((count,), dtype=np.int32)
    out_status = np.empty((count,), dtype=np.int32)

    status = load_meshcore()["phx_mc_bvh_exact_triangle_distance_bounds"](
        ctypes.addressof(view),
        vertex_values.shape[0],
        _opt_pointer(vertex_values),
        _opt_pointer(face_values),
        mode,
        count,
        _opt_pointer(query_values),
        None if hint_arr is None else _opt_pointer(hint_arr),
        None if cutoff_arr is None else _opt_pointer(cutoff_arr),
        workers,
        _opt_pointer(out_lower),
        _opt_pointer(out_upper),
        _opt_pointer(out_nearest),
        _opt_pointer(out_status),
    )
    del arrays
    _raise_for_call(status, "bvh_exact_triangle_distance_bounds")
    return ExactTriangleDistanceBounds(out_lower, out_upper, out_nearest, out_status)


class _SbrKellerRequest(ctypes.Structure):
    _fields_ = (
        ("tree", ctypes.c_void_p),
        ("vertex_count", ctypes.c_int64),
        ("vertices", ctypes.c_void_p),
        ("faces", ctypes.c_void_p),
        ("entity_ids", ctypes.c_void_p),
        ("face_object_ids", ctypes.c_void_p),
        ("face_normals", ctypes.c_void_p),
        ("tx", ctypes.c_double * 3),
        ("rx", ctypes.c_double * 3),
        ("max_bounces", ctypes.c_int32),
        ("max_paths", ctypes.c_int32),
        ("num_rays", ctypes.c_int32),
        ("ray_directions", ctypes.c_void_p),
        ("include_los", ctypes.c_int32),
        ("include_specular", ctypes.c_int32),
        ("include_diffraction", ctypes.c_int32),
        ("visibility_tolerance", ctypes.c_double),
        ("stack_capacity", ctypes.c_int32),
        ("max_traversal_steps", ctypes.c_int32),
        ("determinant_tolerance", ctypes.c_double),
        ("barycentric_tolerance", ctypes.c_double),
        ("forward_tolerance", ctypes.c_double),
        ("tie_tolerance", ctypes.c_double),
        ("edge_count", ctypes.c_int64),
        ("edge_starts", ctypes.c_void_p),
        ("edge_axes", ctypes.c_void_p),
        ("edge_lengths", ctypes.c_void_p),
        ("edge_normal_zero", ctypes.c_void_p),
        ("edge_normal_n", ctypes.c_void_p),
        ("edge_is_free", ctypes.c_void_p),
        ("edge_face_zero", ctypes.c_void_p),
        ("parallelism", ctypes.c_int32),
    )


class _SbrKellerOutput(ctypes.Structure):
    _fields_ = (
        ("vertices", ctypes.c_void_p),
        ("normals", ctypes.c_void_p),
        ("face_indices", ctypes.c_void_p),
        ("edge_indices", ctypes.c_void_p),
        ("interaction_kinds", ctypes.c_void_p),
        ("object_indices", ctypes.c_void_p),
        ("valid_mask", ctypes.c_void_p),
        ("bounce_counts", ctypes.c_void_p),
        ("path_hashes", ctypes.c_void_p),
        ("valid_path_count", ctypes.c_int32),
        ("total_discovered_count", ctypes.c_int32),
        ("discovery_overflow", ctypes.c_int32),
        ("unresolved_ray_status", ctypes.c_int32),
    )


class SbrKellerDiscovery(NamedTuple):
    """Native LoS + SBR specular + Keller diffraction path discovery results."""

    vertices: np.ndarray
    normals: np.ndarray
    face_indices: np.ndarray
    edge_indices: np.ndarray
    interaction_kinds: np.ndarray
    object_indices: np.ndarray
    valid_mask: np.ndarray
    bounce_counts: np.ndarray
    path_hashes: np.ndarray
    valid_path_count: int
    total_discovered_count: int
    discovery_overflow: bool
    unresolved_ray_status: int


def _validate_sbr_edges(
    edge_starts: np.ndarray | None,
    edge_axes: np.ndarray | None,
    edge_lengths: np.ndarray | None,
    edge_normal_zero: np.ndarray | None,
    edge_normal_n: np.ndarray | None,
    edge_is_free: np.ndarray | None,
    edge_face_zero: np.ndarray | None,
    /,
) -> tuple[
    int,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    provided = (
        edge_starts,
        edge_axes,
        edge_lengths,
        edge_normal_zero,
        edge_normal_n,
        edge_is_free,
        edge_face_zero,
    )
    if all(item is None for item in provided):
        return (0, None, None, None, None, None, None, None)
    if any(item is None for item in provided):
        raise ValueError(
            "Either all diffraction edge arrays must be provided or all omitted."
        )
    starts = _points(np.asarray(edge_starts, dtype=np.float64))
    edge_count = starts.shape[0]
    axes = np.ascontiguousarray(edge_axes, dtype=np.float64)
    lengths = np.ascontiguousarray(edge_lengths, dtype=np.float64)
    n_zero = np.ascontiguousarray(edge_normal_zero, dtype=np.float64)
    n_n = np.ascontiguousarray(edge_normal_n, dtype=np.float64)
    is_free = np.ascontiguousarray(edge_is_free, dtype=np.uint8)
    face_zero = np.ascontiguousarray(edge_face_zero, dtype=np.int32)
    if (
        axes.shape != (edge_count, 3)
        or lengths.shape != (edge_count,)
        or n_zero.shape != (edge_count, 3)
        or n_n.shape != (edge_count, 3)
        or is_free.shape != (edge_count,)
        or face_zero.shape != (edge_count,)
    ):
        raise ValueError("Diffraction edge arrays have mismatched shapes.")
    return (edge_count, starts, axes, lengths, n_zero, n_n, is_free, face_zero)


def bvh_sbr_keller_discover(
    tree: HostTree,
    vertices: np.ndarray,
    faces: np.ndarray,
    tx: np.ndarray,
    rx: np.ndarray,
    /,
    *,
    max_bounces: int,
    max_paths: int,
    num_rays: int = 0,
    ray_directions: np.ndarray | None = None,
    include_los: bool = True,
    include_specular: bool = True,
    include_diffraction: bool = False,
    visibility_tolerance: float = 1e-6,
    entity_ids: np.ndarray | None = None,
    face_object_ids: np.ndarray | None = None,
    face_normals: np.ndarray | None = None,
    stack_capacity: int = 64,
    max_traversal_steps: int = 0,
    determinant_tolerance: float = 1e-12,
    barycentric_tolerance: float = 1e-10,
    forward_tolerance: float = 1e-9,
    tie_tolerance: float = 1e-9,
    edge_starts: np.ndarray | None = None,
    edge_axes: np.ndarray | None = None,
    edge_lengths: np.ndarray | None = None,
    edge_normal_zero: np.ndarray | None = None,
    edge_normal_n: np.ndarray | None = None,
    edge_is_free: np.ndarray | None = None,
    edge_face_zero: np.ndarray | None = None,
    parallelism: int | None = None,
) -> SbrKellerDiscovery:
    """Native batched LoS, SBR specular, and Keller wedge-edge path discovery."""
    view, arrays = tree_view(tree, point_query=True)
    vertex_values, face_values = _simplices(vertices, faces, 3, tree[6].shape[0])
    face_count = face_values.shape[0]
    entity_values = _validate_ray_entity_ids(entity_ids, face_count)

    obj_values: np.ndarray | None = None
    if face_object_ids is not None:
        raw_obj = np.asarray(face_object_ids)
        if np.issubdtype(raw_obj.dtype, np.bool_) or not np.issubdtype(
            raw_obj.dtype, np.integer
        ):
            raise TypeError("face_object_ids must be an integer array.")
        if raw_obj.shape != (face_count,):
            raise ValueError("face_object_ids must have shape (faces,).")
        obj_values = np.ascontiguousarray(raw_obj, dtype=np.int32)

    normal_values: np.ndarray | None = None
    if face_normals is not None:
        normal_values = np.ascontiguousarray(face_normals, dtype=np.float64)
        if normal_values.shape != (face_count, 3):
            raise ValueError("face_normals must have shape (faces, 3).")

    tx_arr = np.ascontiguousarray(tx, dtype=np.float64)
    rx_arr = np.ascontiguousarray(rx, dtype=np.float64)
    if tx_arr.shape != (3,) or rx_arr.shape != (3,):
        raise ValueError("tx and rx must each have shape (3,).")

    for name, value in (
        ("max_bounces", max_bounces),
        ("max_paths", max_paths),
        ("num_rays", num_rays),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
    bounces = int(max_bounces)
    paths_cap = int(max_paths)
    rays_count = int(num_rays)
    if bounces < 0 or bounces > np.iinfo(np.int32).max:
        raise ValueError("max_bounces must lie in [0, int32.max].")
    if paths_cap < 1 or paths_cap > np.iinfo(np.int32).max:
        raise ValueError("max_paths must lie in [1, int32.max].")
    if rays_count < 0 or rays_count > np.iinfo(np.int32).max:
        raise ValueError("num_rays must lie in [0, int32.max].")

    dir_values: np.ndarray | None = None
    if ray_directions is not None:
        dir_values = _points(ray_directions)
        if rays_count == 0:
            rays_count = dir_values.shape[0]
        elif dir_values.shape[0] != rays_count:
            raise ValueError("ray_directions row count must match num_rays.")

    for name, flag in (
        ("include_los", include_los),
        ("include_specular", include_specular),
        ("include_diffraction", include_diffraction),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool.")
    vis_tol = float(visibility_tolerance)
    if not np.isfinite(vis_tol) or vis_tol <= 0.0:
        raise ValueError("visibility_tolerance must be finite and positive.")

    (
        _,
        stack_cap,
        max_steps,
        det_tol,
        bary_tol,
        fwd_tol,
        tie_tol,
        workers,
    ) = _validate_ray_parameters(
        False,
        stack_capacity,
        max_traversal_steps,
        determinant_tolerance,
        barycentric_tolerance,
        forward_tolerance,
        tie_tolerance,
        parallelism,
    )

    (
        edge_count,
        starts,
        axes,
        lengths,
        n_zero,
        n_n,
        is_free,
        face_zero,
    ) = _validate_sbr_edges(
        edge_starts,
        edge_axes,
        edge_lengths,
        edge_normal_zero,
        edge_normal_n,
        edge_is_free,
        edge_face_zero,
    )

    out_vertices = np.zeros((paths_cap, bounces + 2, 3), dtype=np.float64)
    out_normals = np.zeros((paths_cap, bounces, 3), dtype=np.float64)
    out_face_indices = np.full((paths_cap, bounces), -1, dtype=np.int32)
    out_edge_indices = np.full((paths_cap, bounces), -1, dtype=np.int32)
    out_interaction_kinds = np.full((paths_cap, bounces), -1, dtype=np.int32)
    out_object_indices = np.full((paths_cap, bounces), -1, dtype=np.int32)
    out_valid_mask = np.zeros((paths_cap,), dtype=np.uint8)
    out_bounce_counts = np.zeros((paths_cap,), dtype=np.int32)
    out_path_hashes = np.zeros((paths_cap,), dtype=np.uint64)

    req = _SbrKellerRequest(
        tree=ctypes.addressof(view),
        vertex_count=vertex_values.shape[0],
        vertices=_opt_pointer(vertex_values),
        faces=_opt_pointer(face_values),
        entity_ids=None if entity_values is None else _opt_pointer(entity_values),
        face_object_ids=None if obj_values is None else _opt_pointer(obj_values),
        face_normals=None if normal_values is None else _opt_pointer(normal_values),
        tx=(ctypes.c_double * 3)(float(tx_arr[0]), float(tx_arr[1]), float(tx_arr[2])),
        rx=(ctypes.c_double * 3)(float(rx_arr[0]), float(rx_arr[1]), float(rx_arr[2])),
        max_bounces=bounces,
        max_paths=paths_cap,
        num_rays=rays_count,
        ray_directions=None if dir_values is None else _opt_pointer(dir_values),
        include_los=1 if include_los else 0,
        include_specular=1 if include_specular else 0,
        include_diffraction=1 if include_diffraction else 0,
        visibility_tolerance=vis_tol,
        stack_capacity=stack_cap,
        max_traversal_steps=max_steps,
        determinant_tolerance=det_tol,
        barycentric_tolerance=bary_tol,
        forward_tolerance=fwd_tol,
        tie_tolerance=tie_tol,
        edge_count=edge_count,
        edge_starts=_opt_pointer(starts),
        edge_axes=_opt_pointer(axes),
        edge_lengths=_opt_pointer(lengths),
        edge_normal_zero=_opt_pointer(n_zero),
        edge_normal_n=_opt_pointer(n_n),
        edge_is_free=_opt_pointer(is_free),
        edge_face_zero=_opt_pointer(face_zero),
        parallelism=workers,
    )
    out = _SbrKellerOutput(
        vertices=_pointer(out_vertices),
        normals=None if bounces == 0 else _pointer(out_normals),
        face_indices=None if bounces == 0 else _pointer(out_face_indices),
        edge_indices=None if bounces == 0 else _pointer(out_edge_indices),
        interaction_kinds=None if bounces == 0 else _pointer(out_interaction_kinds),
        object_indices=None if bounces == 0 else _pointer(out_object_indices),
        valid_mask=_pointer(out_valid_mask),
        bounce_counts=_pointer(out_bounce_counts),
        path_hashes=_pointer(out_path_hashes),
        valid_path_count=0,
        total_discovered_count=0,
        discovery_overflow=0,
        unresolved_ray_status=0,
    )
    status = load_meshcore()["phx_mc_bvh_sbr_keller_discover"](
        ctypes.byref(req), ctypes.byref(out)
    )
    del arrays
    if status != MeshcoreStatus.OK and status != MeshcoreStatus.UNRESOLVED:
        _raise_for_call(status, "bvh_sbr_keller_discover")
    return SbrKellerDiscovery(
        out_vertices,
        out_normals,
        out_face_indices,
        out_edge_indices,
        out_interaction_kinds,
        out_object_indices,
        out_valid_mask.view(np.bool_),
        out_bounce_counts,
        out_path_hashes,
        out.valid_path_count,
        out.total_discovered_count,
        bool(out.discovery_overflow),
        out.unresolved_ray_status,
    )


__all__ = [
    "AffineTetrahedronLocator",
    "EXACT_DIST_POINTS",
    "EXACT_DIST_TRIANGLE_CENTROIDS",
    "ExactTriangleDistanceBounds",
    "HostTree",
    "POLY_LOCATE_BOUNDARY",
    "POLY_LOCATE_INTERIOR",
    "POLY_LOCATE_NONFINITE",
    "POLY_LOCATE_OUTSIDE",
    "PointNearest",
    "PolyhedralCellLocator",
    "PolyhedralLocation",
    "SbrKellerDiscovery",
    "TetrahedronLocation",
    "TriangleNearest",
    "TriangleRayHits",
    "bvh_exact_triangle_distance_bounds",
    "bvh_query_nearest_points",
    "bvh_sbr_keller_discover",
    "native_point_queries",
    "tree_view",
    "triangle_nearest",
    "triangle_ray_intersect",
    "triangle_signed_distance",
    "triangle_winding_dipole",
    "triangle_winding_exact",
]
