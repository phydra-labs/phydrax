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
from typing import final, NamedTuple

import jax
import numpy as np
from jax.core import Tracer

from ._meshcore import _raise_for_call, load_meshcore, meshcore_available, MeshcoreLibrary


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
        front_facing_raw.astype(np.bool_),
        tie_count_out,
        uniqueness_margin_out,
        traversal_steps_out,
        triangle_tests_out,
        status_out,
    )


__all__ = [
    "AffineTetrahedronLocator",
    "HostTree",
    "TetrahedronLocation",
    "TriangleNearest",
    "TriangleRayHits",
    "native_point_queries",
    "tree_view",
    "triangle_nearest",
    "triangle_ray_intersect",
    "triangle_signed_distance",
    "triangle_winding_dipole",
    "triangle_winding_exact",
]
