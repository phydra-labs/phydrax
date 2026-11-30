#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host-side surface facet selectors and BVH-to-quadrature mappings."""

from __future__ import annotations

from collections.abc import Callable
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier, finite_real_scalar
from ...typing import checked, ConvertibleToArray
from ..simplicial._bvh import TriangleBVH
from ..simplicial._mesh import TriangleMesh
from ._contracts import SurfaceSelection


def _vector3(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = np.asarray(value)
    if np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a real-valued 3-vector.")
    vec = np.asarray(arr, dtype=np.float64)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be a finite 3-vector of shape (3,).")
    return vec


def _unit_vector3(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    vec = _vector3(value, name)
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError(f"{name} must have nonzero norm.")
    return vec / norm


def _face_centroids_and_normals(mesh: TriangleMesh, /) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    triangles = vertices[faces]
    centroids = np.mean(triangles, axis=1)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = cross / np.linalg.norm(cross, axis=-1, keepdims=True)
    return centroids, normals


def _real_float64_array(value: ArrayLike, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise TypeError(f"{name} must be a real-valued array.")
    return np.asarray(raw, dtype=np.float64)


@final
class SurfaceQuadratureMapping(StrictModule, NonTrainableState):
    """Mapping from quadrature points to nearest surface faces and a selection mask."""

    selection_id: str = eqx.field(static=True)
    nearest_face_indices: Array
    distances: Array
    normals: Array
    in_selection_mask: Array
    mapping_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        selection_id: str,
        nearest_face_indices: ArrayLike,
        distances: ArrayLike,
        normals: ArrayLike,
        in_selection_mask: ArrayLike,
    ) -> None:
        selection = canonical_identifier(selection_id, "selection_id")
        raw_faces = np.asarray(nearest_face_indices)
        raw_dist = _real_float64_array(distances, "distances")
        raw_normals = _real_float64_array(normals, "normals")
        raw_mask = np.asarray(in_selection_mask)
        if raw_faces.ndim != 1:
            raise ValueError("nearest_face_indices must be one-dimensional.")
        count = raw_faces.shape[0]
        if count > 0 and not np.issubdtype(raw_faces.dtype, np.integer):
            raise TypeError("nearest_face_indices must contain integer indices.")
        face_ids = raw_faces.astype(np.int32, copy=False)
        if raw_dist.shape != (count,) or raw_normals.shape != (count, 3):
            raise ValueError("distances must have shape (Q,) and normals shape (Q, 3).")
        if raw_mask.dtype != np.bool_:
            raise TypeError("in_selection_mask must be a boolean array.")
        if raw_mask.shape != (count,):
            raise ValueError("in_selection_mask must have shape (Q,).")
        if count > 0 and np.any(face_ids < 0):
            raise ValueError("nearest_face_indices must be non-negative.")
        if not (
            np.all(np.isfinite(raw_dist))
            and np.all(raw_dist >= 0.0)
            and np.all(np.isfinite(raw_normals))
        ):
            raise ValueError("distances must be finite non-negative and normals finite.")
        self.selection_id = selection
        self.nearest_face_indices = jnp.asarray(face_ids, dtype=jnp.int32)
        self.distances = jnp.asarray(raw_dist, dtype=jnp.float64)
        self.normals = jnp.asarray(raw_normals, dtype=jnp.float64)
        self.in_selection_mask = jnp.asarray(raw_mask, dtype=jnp.bool_)
        self.mapping_id = canonical_fingerprint(
            {
                "kind": "surface-quadrature-mapping",
                "selection_id": selection,
                "nearest_face_indices": array_tree_fingerprint(face_ids),
                "distances": array_tree_fingerprint(raw_dist),
                "normals": array_tree_fingerprint(raw_normals),
                "in_selection_mask": array_tree_fingerprint(raw_mask),
            }
        )


@checked
def select_surface_facets_by_predicate(
    mesh: TriangleMesh,
    predicate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    /,
    *,
    name: str,
    cell_entity_set_id: str,
    role: str = "boundary",
) -> SurfaceSelection:
    """Select triangle faces matching ``predicate(face_centroids, face_normals)``."""
    centroids, normals = _face_centroids_and_normals(mesh)
    mask = np.asarray(predicate(centroids, normals))
    if mask.dtype != np.bool_:
        raise TypeError("Surface facet predicate must return a boolean array.")
    if mask.shape != (centroids.shape[0],):
        raise ValueError(
            f"Surface facet predicate must return shape ({centroids.shape[0]},), "
            f"got {mask.shape}."
        )
    indices = np.flatnonzero(mask).astype(np.int64)
    if indices.size == 0:
        raise ValueError(f"Surface facet selection {name!r} matched zero faces.")
    return SurfaceSelection(
        name,
        indices,
        cell_entity_set_id=cell_entity_set_id,
        role=role,
    )


@checked
def select_surface_facets_by_plane(
    mesh: TriangleMesh,
    origin: ConvertibleToArray,
    normal: ConvertibleToArray,
    /,
    *,
    distance_tolerance: float,
    normal_alignment: float = 0.9,
    name: str,
    cell_entity_set_id: str,
    role: str = "boundary",
) -> SurfaceSelection:
    """Select faces within ``distance_tolerance`` of a plane and aligned with ``normal``."""
    point = _vector3(origin, "origin")
    unit_normal = _unit_vector3(normal, "normal")
    tol = finite_real_scalar(distance_tolerance, "distance_tolerance")
    if tol < 0.0:
        raise ValueError("distance_tolerance must be non-negative.")
    alignment = finite_real_scalar(normal_alignment, "normal_alignment")
    if alignment < -1.0 or alignment > 1.0:
        raise ValueError("normal_alignment must lie in [-1.0, 1.0].")

    def predicate(centroids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        signed_dist = (centroids - point[None, :]) @ unit_normal
        cos_angle = normals @ unit_normal
        return (np.abs(signed_dist) <= tol) & (cos_angle >= alignment)

    return select_surface_facets_by_predicate(
        mesh,
        predicate,
        name=name,
        cell_entity_set_id=cell_entity_set_id,
        role=role,
    )


@checked
def select_surface_facets_by_box(
    mesh: TriangleMesh,
    lower: ConvertibleToArray,
    upper: ConvertibleToArray,
    /,
    *,
    name: str,
    cell_entity_set_id: str,
    role: str = "boundary",
) -> SurfaceSelection:
    """Select faces whose centroids lie inside the closed axis-aligned box ``[lower, upper]``."""
    lo = _vector3(lower, "lower")
    hi = _vector3(upper, "upper")
    if np.any(lo > hi):
        raise ValueError("lower bounds must not exceed upper bounds.")

    def predicate(centroids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        del normals
        return np.all((centroids >= lo[None, :]) & (centroids <= hi[None, :]), axis=-1)

    return select_surface_facets_by_predicate(
        mesh,
        predicate,
        name=name,
        cell_entity_set_id=cell_entity_set_id,
        role=role,
    )


@checked
def select_surface_facets_by_normal_cone(
    mesh: TriangleMesh,
    direction: ConvertibleToArray,
    minimum_cosine: float,
    /,
    *,
    name: str,
    cell_entity_set_id: str,
    role: str = "boundary",
) -> SurfaceSelection:
    """Select faces whose unit outward normals satisfy ``dot(n, direction) >= minimum_cosine``."""
    unit_dir = _unit_vector3(direction, "direction")
    min_cos = finite_real_scalar(minimum_cosine, "minimum_cosine")
    if min_cos < -1.0 or min_cos > 1.0:
        raise ValueError("minimum_cosine must lie in [-1.0, 1.0].")

    def predicate(centroids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        del centroids
        return (normals @ unit_dir) >= min_cos

    return select_surface_facets_by_predicate(
        mesh,
        predicate,
        name=name,
        cell_entity_set_id=cell_entity_set_id,
        role=role,
    )


@checked
def map_quadrature_to_surface_selection(
    bvh: TriangleBVH,
    selection: SurfaceSelection,
    points: ConvertibleToArray,
    /,
    *,
    maximum_distance: float,
) -> SurfaceQuadratureMapping:
    """Project quadrature points onto ``bvh`` and mask points belonging to ``selection``."""
    max_dist = finite_real_scalar(maximum_distance, "maximum_distance")
    if max_dist < 0.0:
        raise ValueError("maximum_distance must be non-negative.")
    raw_pts = np.asarray(points)
    if np.iscomplexobj(raw_pts) or not np.issubdtype(raw_pts.dtype, np.number):
        raise TypeError("points must be a real-valued array of shape (Q, 3).")
    pts = np.asarray(raw_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (Q, 3).")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite.")
    face_count = bvh.faces.shape[0]
    selected_ids = np.asarray(selection.cell_global_ids, dtype=np.int64)
    if np.any(selected_ids < 0) or np.any(selected_ids >= face_count):
        raise ValueError(f"selection contains face indices outside [0, {face_count}).")
    if pts.shape[0] == 0:
        return SurfaceQuadratureMapping(
            selection_id=selection.selection_id,
            nearest_face_indices=np.empty((0,), dtype=np.int32),
            distances=np.empty((0,), dtype=np.float64),
            normals=np.empty((0, 3), dtype=np.float64),
            in_selection_mask=np.empty((0,), dtype=np.bool_),
        )
    result = bvh.query(pts)
    nearest = np.asarray(result.face_index, dtype=np.int32)
    distances = np.asarray(result.distance, dtype=np.float64)
    normals = np.asarray(result.normal, dtype=np.float64)
    in_selection = np.isin(nearest.astype(np.int64), selected_ids) & (
        distances <= max_dist
    )
    return SurfaceQuadratureMapping(
        selection_id=selection.selection_id,
        nearest_face_indices=nearest,
        distances=distances,
        normals=normals,
        in_selection_mask=in_selection,
    )


__all__ = [
    "SurfaceQuadratureMapping",
    "map_quadrature_to_surface_selection",
    "select_surface_facets_by_box",
    "select_surface_facets_by_normal_cone",
    "select_surface_facets_by_plane",
    "select_surface_facets_by_predicate",
]
