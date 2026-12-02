#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, assert_never, cast, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import _cuda_native
from .._bvh import BVHBuildPolicy, PackedBVH, prepare_bvh, refit_packed_bvh_bounds
from .._bvh_native import native_point_queries, triangle_ray_intersect
from .._execution_plan import ExecutionAdmissionError
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._geometry_predicates import (
    orient2d,
    PredicateMode,
    PredicateResult,
    resolve_host_predicate_mode,
)
from .._jax_config import x64_enabled
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_integer
from ..typing import checked, parse
from ._ray_intersection import RayIntersectionResult, RayIntersectionStatus


type TriangleRayAcceleration = Literal["bvh", "exhaustive", "native-cuda"]
type TriangleRayPrecisionMode = Literal["native", "fp64-refined"]
type TriangleRayHitMode = Literal["closest", "any"]

# A triangle is degenerate exactly when its three coordinate-plane projections
# (the cross-product components) all have zero orientation.
_PROJECTION_AXES = ((1, 2), (2, 0), (0, 1))


def _projected_areas(
    triangle_vertices: Any, mode: PredicateMode, /
) -> tuple[PredicateResult, ...]:
    return tuple(
        orient2d(
            triangle_vertices[:, 0][:, list(axes)],
            triangle_vertices[:, 1][:, list(axes)],
            triangle_vertices[:, 2][:, list(axes)],
            mode=mode,
        )
        for axes in _PROJECTION_AXES
    )


class TriangleRayIntersectionStatus(IntEnum):
    """Status of a conservative nearest oriented-triangle query."""

    SUCCESS = 0
    MISS = 1
    NONFINITE_INPUT = 2
    DEGENERATE_DIRECTION = 3
    AMBIGUOUS_HIT = 4
    TRAVERSAL_CAPACITY_EXHAUSTED = 5
    INVALID_GEOMETRY = 6


def _validate_plan_mesh(
    vertices: ArrayLike,
    triangles: ArrayLike,
    entity_ids: ArrayLike | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices_host = np.asarray(vertices)
    triangles_host = np.asarray(triangles)
    if vertices_host.ndim != 2 or vertices_host.shape[1:] != (3,):
        raise ValueError("vertices must have shape (n_vertices, 3).")
    if triangles_host.ndim != 2 or triangles_host.shape[1:] != (3,):
        raise ValueError("triangles must have shape (n_triangles, 3).")
    if vertices_host.shape[0] < 3 or triangles_host.shape[0] < 1:
        raise ValueError("An oriented triangle query requires at least one triangle.")
    if not np.issubdtype(vertices_host.dtype, np.number) or np.iscomplexobj(
        vertices_host
    ):
        raise TypeError("vertices must be real-valued.")
    if not np.all(np.isfinite(vertices_host)):
        raise ValueError("vertices must be finite.")
    if np.issubdtype(triangles_host.dtype, np.bool_) or not np.issubdtype(
        triangles_host.dtype, np.integer
    ):
        raise TypeError("triangles must contain integer vertex indices.")
    if np.any(triangles_host < 0) or np.any(triangles_host >= vertices_host.shape[0]):
        raise ValueError("triangles contains an out-of-range vertex index.")
    areas = _projected_areas(
        vertices_host[triangles_host],
        resolve_host_predicate_mode(PredicateMode.EXACT),
    )
    nonzero = np.any([area.certain & (area.signs != 0) for area in areas], axis=0)
    zero = np.all([area.certain & (area.signs == 0) for area in areas], axis=0)
    if np.any(zero):
        raise ValueError("triangles must be nondegenerate and oriented.")
    if not np.all(nonzero):
        raise ValueError(
            "Triangle nondegeneracy is unresolved by the filtered predicate; "
            "exact predicates require the optional phydrax-meshcore library."
        )
    count = triangles_host.shape[0]
    if entity_ids is None:
        entity_host = np.arange(count, dtype=np.int32)
    else:
        entity_host = np.asarray(entity_ids)
        if (
            entity_host.shape != (count,)
            or np.issubdtype(entity_host.dtype, np.bool_)
            or not np.issubdtype(entity_host.dtype, np.integer)
        ):
            raise ValueError("entity_ids must be an integer (n_triangles,) array.")
        if np.any(entity_host < 0):
            raise ValueError("entity_ids must be non-negative.")
        entity_host = entity_host.astype(np.int32, copy=False)
    return vertices_host, triangles_host, entity_host


def _validate_tolerances(
    determinant_tolerance: float,
    barycentric_tolerance: float,
    forward_tolerance: float,
    tie_tolerance: float,
    /,
) -> tuple[float, float, float, float]:
    values = (
        float(determinant_tolerance),
        float(barycentric_tolerance),
        float(forward_tolerance),
        float(tie_tolerance),
    )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("Triangle query tolerances must be finite and non-negative.")
    if values[0] == 0.0:
        raise ValueError("determinant_tolerance must be positive.")
    return values


def _require_x64_for_precision(precision_mode: TriangleRayPrecisionMode, /) -> None:
    match precision_mode:
        case "native":
            return
        case "fp64-refined":
            if not x64_enabled():
                raise ValueError(
                    "precision_mode='fp64-refined' requires JAX x64 (float64) to be enabled."
                )
        case _ as unreachable:
            assert_never(unreachable)


@final
class TriangleRayQueryPlan(StrictModule, NonTrainableState):
    """Immutable oriented triangle query definition.

    ``entity_ids`` identify triangles belonging to the same physical interface.
    A nearest-distance tie is valid only when every tied triangle has the same
    entity ID. This permits a consistently labeled triangulated face to share
    edges without hiding coincident interfaces.
    """

    vertices: Array
    triangles: Array
    entity_ids: Array
    leaf_size: int = eqx.field(static=True)
    traversal_stack_capacity: int = eqx.field(static=True)
    acceleration: TriangleRayAcceleration = eqx.field(static=True)
    determinant_tolerance: float = eqx.field(static=True)
    barycentric_tolerance: float = eqx.field(static=True)
    forward_tolerance: float = eqx.field(static=True)
    tie_tolerance: float = eqx.field(static=True)
    precision_mode: TriangleRayPrecisionMode = eqx.field(static=True)
    hit_mode: TriangleRayHitMode = eqx.field(static=True)
    max_traversal_steps: int | None = eqx.field(static=True)

    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        vertices: ArrayLike,
        triangles: ArrayLike,
        /,
        *,
        entity_ids: ArrayLike | None = None,
        leaf_size: int = 8,
        traversal_stack_capacity: int = 64,
        acceleration: TriangleRayAcceleration = "bvh",
        determinant_tolerance: float = 1e-12,
        barycentric_tolerance: float = 1e-10,
        forward_tolerance: float = 1e-9,
        tie_tolerance: float = 1e-9,
        precision_mode: TriangleRayPrecisionMode = "native",
        hit_mode: TriangleRayHitMode = "closest",
        max_traversal_steps: int | None = None,
    ) -> None:
        vertices_host, triangles_host, entity_host = _validate_plan_mesh(
            vertices, triangles, entity_ids
        )
        leaf_size_ = positive_integer(leaf_size, "leaf_size")
        stack_capacity_ = positive_integer(
            traversal_stack_capacity, "traversal_stack_capacity"
        )
        acceleration_ = parse(acceleration, TriangleRayAcceleration, "acceleration")
        precision_mode_ = parse(
            precision_mode, TriangleRayPrecisionMode, "precision_mode"
        )
        hit_mode_ = parse(hit_mode, TriangleRayHitMode, "hit_mode")
        _require_x64_for_precision(precision_mode_)
        max_steps_ = (
            None
            if max_traversal_steps is None
            else positive_integer(max_traversal_steps, "max_traversal_steps")
        )
        det_tol, bary_tol, fwd_tol, tie_tol = _validate_tolerances(
            determinant_tolerance,
            barycentric_tolerance,
            forward_tolerance,
            tie_tolerance,
        )

        if np.issubdtype(vertices_host.dtype, np.floating):
            dtype = jnp.dtype(vertices_host.dtype)
        else:
            dtype = jnp.dtype(jnp.float64 if x64_enabled() else jnp.float32)
        self.vertices = jnp.asarray(vertices_host, dtype=dtype)
        self.triangles = jnp.asarray(triangles_host, dtype=jnp.int32)
        self.entity_ids = jnp.asarray(entity_host, dtype=jnp.int32)
        self.leaf_size = leaf_size_
        self.traversal_stack_capacity = stack_capacity_
        self.acceleration = acceleration_
        self.determinant_tolerance = det_tol
        self.barycentric_tolerance = bary_tol
        self.forward_tolerance = fwd_tol
        self.tie_tolerance = tie_tol
        self.precision_mode = precision_mode_
        self.hit_mode = hit_mode_
        self.max_traversal_steps = max_steps_

        payload: dict[str, object] = {
            "kind": "triangle-ray-query-plan",
            "vertices": array_tree_fingerprint(vertices_host),
            "triangles": array_tree_fingerprint(triangles_host),
            "entities": array_tree_fingerprint(entity_host),
            "leaf_size": leaf_size_,
            "stack_capacity": stack_capacity_,
            "acceleration": acceleration_,
            "tolerances": [det_tol, bary_tol, fwd_tol, tie_tol],
        }
        if precision_mode_ != "native":
            payload["precision_mode"] = precision_mode_
        if hit_mode_ != "closest":
            payload["hit_mode"] = hit_mode_
        if max_steps_ is not None:
            payload["max_traversal_steps"] = max_steps_
        self.plan_id = canonical_fingerprint(payload)


@final
class TriangleRayGeometryState(StrictModule):
    """Differentiable triangle geometry and conservatively refitted bounds."""

    triangle_vertices: Array
    edge_one: Array
    edge_two: Array
    normals: Array
    bbox_min: Array
    bbox_max: Array
    finite: Array
    nondegenerate: Array
    geometry_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.finite & self.nondegenerate


@final
class PreparedTriangleRayQuery(StrictModule, NonTrainableState):
    """Fixed triangle topology, entity labels, and conservative BVH routes."""

    triangles: Array
    entity_ids: Array
    bvh: PackedBVH
    reference_geometry: TriangleRayGeometryState
    leaf_size: int = eqx.field(static=True)
    traversal_stack_capacity: int = eqx.field(static=True)
    acceleration: TriangleRayAcceleration = eqx.field(static=True)
    determinant_tolerance: float = eqx.field(static=True)
    barycentric_tolerance: float = eqx.field(static=True)
    forward_tolerance: float = eqx.field(static=True)
    tie_tolerance: float = eqx.field(static=True)
    precision_mode: TriangleRayPrecisionMode = eqx.field(static=True)
    hit_mode: TriangleRayHitMode = eqx.field(static=True)
    max_traversal_steps: int = eqx.field(static=True)
    triangle_count: int = eqx.field(static=True)
    vertex_count: int = eqx.field(static=True)
    node_count: int = eqx.field(static=True)
    required_stack_capacity: int = eqx.field(static=True)
    exact_when_successful: bool = eqx.field(static=True)
    exhaustive_reference: bool = eqx.field(static=True)
    storage_bytes: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)


@final
class TriangleRayIntersectionResult(StrictModule, NonTrainableState):
    """Nearest triangle hit plus exactness, tie, and traversal evidence."""

    intersection: RayIntersectionResult
    triangle_indices: Array
    entity_ids: Array
    barycentric_coordinates: Array
    oriented_normals: Array
    front_facing: Array
    tie_count: Array
    uniqueness_margin: Array
    traversal_steps: Array
    triangle_tests: Array
    status: Array
    successful: Array


@checked
def prepare_triangle_ray_query(
    plan: TriangleRayQueryPlan,
    /,
) -> PreparedTriangleRayQuery:
    """Prepare fixed topology and its initial exact geometry state."""
    vertices_host = np.asarray(plan.vertices)
    triangles_host = np.asarray(plan.triangles)
    triangle_vertices = vertices_host[triangles_host]
    edge_one = triangle_vertices[:, 1] - triangle_vertices[:, 0]
    edge_two = triangle_vertices[:, 2] - triangle_vertices[:, 0]
    area_vectors = np.cross(edge_one, edge_two)
    normals = area_vectors / np.linalg.norm(area_vectors, axis=-1, keepdims=True)
    bbox_min = np.minimum.reduce(triangle_vertices, axis=1)
    bbox_max = np.maximum.reduce(triangle_vertices, axis=1)
    scale = np.maximum(1.0, np.max(np.abs(triangle_vertices), axis=(1, 2)))
    padding = np.finfo(vertices_host.dtype).eps * 16.0 * scale
    bbox_min = bbox_min - padding[:, None]
    bbox_max = bbox_max + padding[:, None]
    bvh = prepare_bvh(
        bbox_min,
        bbox_max,
        policy=BVHBuildPolicy(leaf_size=plan.leaf_size),
        dtype=plan.vertices.dtype,
    )
    geometry = TriangleRayGeometryState(
        jnp.asarray(triangle_vertices, dtype=plan.vertices.dtype),
        jnp.asarray(edge_one, dtype=plan.vertices.dtype),
        jnp.asarray(edge_two, dtype=plan.vertices.dtype),
        jnp.asarray(normals, dtype=plan.vertices.dtype),
        bvh.bbox_min,
        bvh.bbox_max,
        jnp.asarray(True),
        jnp.asarray(True),
        f"{plan.plan_id}:reference",
    )
    arrays = (
        np.asarray(plan.triangles),
        np.asarray(plan.entity_ids),
        np.asarray(bvh.left),
        np.asarray(bvh.right),
        np.asarray(bvh.leaf_id),
        np.asarray(bvh.leaf_items),
        np.asarray(bvh.leaf_node),
        np.asarray(bvh.item_bbox_min),
        np.asarray(bvh.item_bbox_max),
        triangle_vertices,
        edge_one,
        edge_two,
        normals,
        np.asarray(bvh.bbox_min),
        np.asarray(bvh.bbox_max),
    )
    storage_bytes = sum(value.nbytes for value in arrays)
    node_count = bvh.left.shape[0]
    required_stack_capacity = bvh.max_depth + 1
    max_steps = (
        node_count if plan.max_traversal_steps is None else plan.max_traversal_steps
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-triangle-ray-query",
            "plan": plan.plan_id,
            "node_count": node_count,
            "required_stack_capacity": required_stack_capacity,
        }
    )
    return PreparedTriangleRayQuery(
        plan.triangles,
        plan.entity_ids,
        bvh,
        geometry,
        plan.leaf_size,
        plan.traversal_stack_capacity,
        plan.acceleration,
        plan.determinant_tolerance,
        plan.barycentric_tolerance,
        plan.forward_tolerance,
        plan.tie_tolerance,
        plan.precision_mode,
        plan.hit_mode,
        max_steps,
        triangle_vertices.shape[0],
        vertices_host.shape[0],
        node_count,
        required_stack_capacity,
        True,
        plan.acceleration == "exhaustive",
        storage_bytes,
        prepared_id,
    )


@checked
def refit_triangle_ray_geometry(
    prepared: PreparedTriangleRayQuery,
    vertices: ArrayLike,
    /,
    *,
    geometry_id: str,
) -> TriangleRayGeometryState:
    """Refit one fixed triangle topology to differentiable current vertices."""
    dtype = prepared.reference_geometry.triangle_vertices.dtype
    vertices_ = jnp.asarray(vertices, dtype=dtype)
    if vertices_.shape != (prepared.vertex_count, 3):
        raise ValueError(f"vertices must have shape ({prepared.vertex_count}, 3).")
    if (
        not isinstance(geometry_id, str)
        or not geometry_id
        or geometry_id.strip() != geometry_id
    ):
        raise ValueError("geometry_id must be non-empty canonical text.")
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    finite = jnp.all(jnp.isfinite(vertices_))
    safe_vertices = jnp.where(jnp.isfinite(vertices_), vertices_, zero)
    triangle_vertices = safe_vertices[prepared.triangles]
    edge_one = triangle_vertices[:, 1] - triangle_vertices[:, 0]
    edge_two = triangle_vertices[:, 2] - triangle_vertices[:, 0]
    area_vectors = jnp.cross(edge_one, edge_two)
    area_norms = jnp.sqrt(jnp.sum(area_vectors * area_vectors, axis=-1))
    certified_area = jnp.zeros(area_norms.shape, dtype=jnp.bool_)
    for area in _projected_areas(triangle_vertices, PredicateMode.FILTERED_DEVICE):
        certified_area = certified_area | (area.certain & (area.signs != 0))
    # A certified nonzero area can still underflow its Euclidean norm.
    nondegenerate_triangles = certified_area & (area_norms > zero)
    normals = area_vectors / jnp.where(
        nondegenerate_triangles[:, None], area_norms[:, None], one
    )
    item_min = jnp.min(triangle_vertices, axis=1)
    item_max = jnp.max(triangle_vertices, axis=1)
    scale = jnp.maximum(one, jnp.max(jnp.abs(triangle_vertices), axis=(1, 2)))
    padding = jnp.asarray(jnp.finfo(dtype).eps * 16.0, dtype=dtype) * scale
    item_min = item_min - padding[:, None]
    item_max = item_max + padding[:, None]
    refitted = refit_packed_bvh_bounds(prepared.bvh, item_min, item_max)
    return TriangleRayGeometryState(
        triangle_vertices,
        edge_one,
        edge_two,
        normals,
        refitted.bbox_min,
        refitted.bbox_max,
        finite,
        jnp.all(nondegenerate_triangles),
        geometry_id,
    )


def _intersect_triangles(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    triangle_indices: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    dtype = origin.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    det_tol = jnp.asarray(prepared.determinant_tolerance, dtype=dtype)
    bary_tol = jnp.asarray(prepared.barycentric_tolerance, dtype=dtype)
    fwd_tol = jnp.asarray(prepared.forward_tolerance, dtype=dtype)

    valid_index = triangle_indices >= 0
    safe_indices = jnp.where(valid_index, triangle_indices, jnp.int32(0))
    vertices = geometry.triangle_vertices[safe_indices]
    edge_one = geometry.edge_one[safe_indices]
    edge_two = geometry.edge_two[safe_indices]
    relative = origin[None, :] - vertices[:, 0]
    p = jnp.cross(direction[None, :], edge_two)
    determinant = jnp.sum(edge_one * p, axis=-1)
    determinant_scale = jnp.sqrt(
        jnp.sum(edge_one * edge_one, axis=-1) * jnp.sum(edge_two * edge_two, axis=-1)
    )
    determinant_ok = jnp.abs(determinant) > det_tol * determinant_scale
    safe_determinant = jnp.where(determinant_ok, determinant, one)
    u = jnp.sum(relative * p, axis=-1) / safe_determinant
    q = jnp.cross(relative, edge_one)
    v = jnp.sum(direction[None, :] * q, axis=-1) / safe_determinant
    distance = jnp.sum(edge_two * q, axis=-1) / safe_determinant
    hit = (
        valid_index
        & determinant_ok
        & (u >= -bary_tol)
        & (v >= -bary_tol)
        & (u + v <= one + bary_tol)
        & (distance > fwd_tol)
        & (distance <= max_distance)
        & jnp.isfinite(distance)
    )
    barycentric = jnp.stack((one - u - v, u, v), axis=-1)
    entities = prepared.entity_ids[safe_indices]
    return hit, distance, barycentric, safe_indices, entities


def _ray_box_hit(
    origin: Array,
    direction: Array,
    bbox_min: Array,
    bbox_max: Array,
    maximum_distance: Array,
    tolerance: float,
) -> tuple[Array, Array]:
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tol = jnp.asarray(tolerance, dtype=dtype)

    nonzero = direction != zero
    safe_dir = jnp.where(nonzero, direction, one)
    inverse = jnp.where(nonzero, one / safe_dir, zero)
    lower = (bbox_min - origin) * inverse
    upper = (bbox_max - origin) * inverse
    slab_near = jnp.minimum(lower, upper)
    slab_far = jnp.maximum(lower, upper)
    inside_parallel = (origin >= bbox_min) & (origin <= bbox_max)
    slab_near = jnp.where(nonzero, slab_near, -inf)
    slab_far = jnp.where(nonzero, slab_far, inf)
    parallel_ok = jnp.all(nonzero | inside_parallel)
    near = jnp.maximum(jnp.max(slab_near), zero)
    far = jnp.min(slab_far)
    finite_max = jnp.isfinite(maximum_distance)
    safe_max = jnp.where(finite_max, maximum_distance, zero)
    distance_tolerance = tol * jnp.maximum(one, jnp.abs(safe_max))
    upper_bound = jnp.where(finite_max, safe_max + distance_tolerance, inf)
    hit = parallel_ok & (far >= near) & (near <= upper_bound)
    return hit, near


def _empty_candidate(dtype: jnp.dtype) -> tuple[Array, ...]:
    return (
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.zeros((3,), dtype=dtype),
        jnp.zeros((3,), dtype=dtype),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False),
        jnp.asarray(jnp.inf, dtype=dtype),
    )


def _merge_for_ray(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    candidate: tuple[Array, ...],
    indices: Array,
) -> tuple[tuple[Array, ...], Array]:
    hit, distances, barycentric, triangle_indices, entities = _intersect_triangles(
        prepared, geometry, origin, direction, max_distance, indices
    )
    (
        best_distance,
        best_triangle,
        best_entity,
        best_barycentric,
        best_normal,
        tie_count,
        ambiguous,
        second_distance,
    ) = candidate
    dtype = distances.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tie_tol = jnp.asarray(prepared.tie_tolerance, dtype=dtype)

    nearest = jnp.min(jnp.where(hit, distances, inf))
    has_hit = jnp.isfinite(nearest)
    local_scale = jnp.maximum(one, jnp.abs(nearest))
    local_tied = hit & (jnp.abs(distances - nearest) <= tie_tol * local_scale)
    local_second = jnp.min(jnp.where(hit & ~local_tied, distances, inf))
    sentinel = jnp.asarray(prepared.triangle_count, dtype=jnp.int32)
    winner_triangle = jnp.min(jnp.where(local_tied, triangle_indices, sentinel))
    winner_triangle = jnp.where(has_hit, winner_triangle, jnp.int32(-1))
    winner_position = jnp.argmin(
        jnp.where(
            local_tied & (triangle_indices == winner_triangle), triangle_indices, sentinel
        )
    )
    winner_entity = jnp.where(has_hit, entities[winner_position], jnp.int32(-1))
    winner_barycentric = barycentric[winner_position]
    winner_normal = geometry.normals[jnp.maximum(winner_triangle, jnp.int32(0))]
    if prepared.hit_mode == "any":
        use_local = has_hit & (~jnp.isfinite(best_distance))
        merged = (
            jnp.where(use_local, nearest, best_distance),
            jnp.where(use_local, winner_triangle, best_triangle),
            jnp.where(use_local, winner_entity, best_entity),
            jnp.where(use_local, winner_barycentric, best_barycentric),
            jnp.where(use_local, winner_normal, best_normal),
            jnp.where(use_local, jnp.int32(1), tie_count),
            jnp.asarray(False),
            inf,
        )
        return merged, jnp.sum(indices >= 0, dtype=jnp.int32)

    local_count = jnp.sum(local_tied, dtype=jnp.int32)
    local_ambiguous = has_hit & jnp.any(local_tied & (entities != winner_entity))
    finite_best = jnp.isfinite(best_distance)
    safe_best = jnp.where(finite_best, best_distance, jnp.asarray(0.0, dtype=dtype))
    safe_nearest = jnp.where(has_hit, nearest, jnp.asarray(0.0, dtype=dtype))
    comparison_scale = jnp.maximum(
        one, jnp.maximum(jnp.abs(safe_best), jnp.abs(safe_nearest))
    )
    close = (
        has_hit
        & finite_best
        & (jnp.abs(safe_nearest - safe_best) <= tie_tol * comparison_scale)
    )
    better = has_hit & ~close & (nearest < best_distance)
    use_local = better | (close & (winner_triangle < best_triangle))
    merged = (
        jnp.where(use_local, nearest, best_distance),
        jnp.where(use_local, winner_triangle, best_triangle),
        jnp.where(use_local, winner_entity, best_entity),
        jnp.where(use_local, winner_barycentric, best_barycentric),
        jnp.where(use_local, winner_normal, best_normal),
        jnp.where(
            better, local_count, jnp.where(close, tie_count + local_count, tie_count)
        ),
        jnp.where(
            better,
            local_ambiguous,
            jnp.where(
                close,
                ambiguous | local_ambiguous | (winner_entity != best_entity),
                ambiguous,
            ),
        ),
        jnp.where(
            better,
            jnp.minimum(jnp.minimum(best_distance, second_distance), local_second),
            jnp.where(
                close,
                jnp.minimum(second_distance, local_second),
                jnp.where(
                    has_hit,
                    jnp.minimum(jnp.minimum(second_distance, nearest), local_second),
                    second_distance,
                ),
            ),
        ),
    )
    return merged, jnp.sum(indices >= 0, dtype=jnp.int32)


def _query_exhaustive_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
) -> tuple[tuple[Array, ...], Array, Array, Array]:
    candidate, tests = _merge_for_ray(
        prepared,
        geometry,
        origin,
        direction,
        max_distance,
        _empty_candidate(origin.dtype),
        jnp.arange(prepared.triangle_count, dtype=jnp.int32),
    )
    return (
        candidate,
        jnp.asarray(1, dtype=jnp.int32),
        tests,
        jnp.asarray(False),
    )


# (stack, stack size, candidate, steps, tests, exhausted)
type _RayTraversalState = tuple[Array, Array, tuple[Array, ...], Array, Array, Array]
# (stack, stack size, candidate, tests, exhausted)
type _RayNodeState = tuple[Array, Array, tuple[Array, ...], Array, Array]


def _push_bvh_children(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    search_limit: Array,
    node: Array,
    branch_state: _RayNodeState,
) -> _RayNodeState:
    stack_, size_, candidate_, tests_, exhausted_ = branch_state
    left = prepared.bvh.left[node]
    right = prepared.bvh.right[node]
    left_hit, left_near = _ray_box_hit(
        origin,
        direction,
        geometry.bbox_min[left],
        geometry.bbox_max[left],
        search_limit,
        prepared.tie_tolerance,
    )
    right_hit, right_near = _ray_box_hit(
        origin,
        direction,
        geometry.bbox_min[right],
        geometry.bbox_max[right],
        search_limit,
        prepared.tie_tolerance,
    )
    count = left_hit.astype(jnp.int32) + right_hit.astype(jnp.int32)
    cap = jnp.int32(prepared.traversal_stack_capacity)
    last_slot = jnp.int32(prepared.traversal_stack_capacity - 1)
    room = size_ + count <= cap
    exhausted_ = exhausted_ | (~room & (count > jnp.int32(0)))
    near_node = jnp.where(left_near <= right_near, left, right)
    far_node = jnp.where(left_near <= right_near, right, left)
    near_hit = jnp.where(left_near <= right_near, left_hit, right_hit)
    far_hit = jnp.where(left_near <= right_near, right_hit, left_hit)

    write_far = room & far_hit
    far_pos = jnp.minimum(size_, last_slot)
    stack_ = stack_.at[far_pos].set(jnp.where(write_far, far_node, stack_[far_pos]))
    size_after_far = size_ + write_far.astype(jnp.int32)

    write_near = room & near_hit
    near_pos = jnp.minimum(size_after_far, last_slot)
    stack_ = stack_.at[near_pos].set(jnp.where(write_near, near_node, stack_[near_pos]))
    return (
        stack_,
        size_after_far + write_near.astype(jnp.int32),
        candidate_,
        tests_,
        exhausted_,
    )


def _query_bvh_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    active_ray: Array,
) -> tuple[tuple[Array, ...], Array, Array, Array]:
    stack = jnp.full((prepared.traversal_stack_capacity,), -1, dtype=jnp.int32)
    stack = stack.at[0].set(jnp.int32(0))
    initial_size = jnp.where(active_ray, jnp.int32(1), jnp.int32(0))
    initial: _RayTraversalState = (
        stack,
        initial_size,
        _empty_candidate(origin.dtype),
        jnp.int32(0),
        jnp.int32(0),
        jnp.asarray(False),
    )
    step_limit = jnp.int32(prepared.max_traversal_steps)
    any_hit = prepared.hit_mode == "any"

    def cond(state: _RayTraversalState) -> Array:
        _stack, size, candidate, steps, _tests, exhausted = state
        keep = (~exhausted) & (size > jnp.int32(0)) & (steps < step_limit)
        if any_hit:
            keep = keep & (~jnp.isfinite(candidate[0]))
        return keep

    def body(state: _RayTraversalState) -> _RayTraversalState:
        stack_, size_, candidate_, steps_, tests_, exhausted_ = state
        next_size = size_ - jnp.int32(1)
        node = stack_[next_size]
        stack_ = stack_.at[next_size].set(jnp.int32(-1))
        search_limit = jnp.minimum(max_distance, candidate_[0])
        node_hit, _ = _ray_box_hit(
            origin,
            direction,
            geometry.bbox_min[node],
            geometry.bbox_max[node],
            search_limit,
            prepared.tie_tolerance,
        )

        def inspect_node(node_state: _RayNodeState) -> _RayNodeState:
            leaf = prepared.bvh.leaf_id[node]

            def inspect_leaf(leaf_state: _RayNodeState) -> _RayNodeState:
                st, sz, cand, ts, ex = leaf_state
                merged, tested = _merge_for_ray(
                    prepared,
                    geometry,
                    origin,
                    direction,
                    max_distance,
                    cand,
                    prepared.bvh.leaf_items[leaf],
                )
                return st, sz, merged, ts + tested, ex

            return jax.lax.cond(
                leaf >= jnp.int32(0),
                inspect_leaf,
                lambda branch_state: _push_bvh_children(
                    prepared,
                    geometry,
                    origin,
                    direction,
                    search_limit,
                    node,
                    branch_state,
                ),
                node_state,
            )

        stack_, next_size, candidate_, tests_, exhausted_ = jax.lax.cond(
            node_hit,
            inspect_node,
            lambda value: value,
            (stack_, next_size, candidate_, tests_, exhausted_),
        )
        return stack_, next_size, candidate_, steps_ + jnp.int32(1), tests_, exhausted_

    _stack, size, candidate, steps, tests, exhausted = jax.lax.while_loop(
        cond, body, initial
    )
    early_found = jnp.isfinite(candidate[0]) if any_hit else jnp.asarray(False)
    exhausted = exhausted | ((~early_found) & (size > jnp.int32(0)))
    return candidate, steps, tests, exhausted


def _stop_geometry_gradients(
    geometry: TriangleRayGeometryState, /
) -> TriangleRayGeometryState:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        geometry,
    )


def _refine_winning_hit(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    unit_direction: Array,
    safe_triangle: Array,
    successful: Array,
) -> tuple[Array, Array, Array, Array]:
    """Differentiable single-triangle Möller–Trumbore evaluation on winning index."""
    eval_dtype = (
        jnp.float64 if prepared.precision_mode == "fp64-refined" else origin.dtype
    )
    zero = jnp.asarray(0.0, dtype=eval_dtype)
    one = jnp.asarray(1.0, dtype=eval_dtype)
    det_tol = jnp.asarray(prepared.determinant_tolerance, dtype=eval_dtype)

    safe_idx = jnp.maximum(safe_triangle, jnp.int32(0))
    v0 = geometry.triangle_vertices[safe_idx, 0].astype(eval_dtype)
    e1 = geometry.edge_one[safe_idx].astype(eval_dtype)
    e2 = geometry.edge_two[safe_idx].astype(eval_dtype)
    orig_e = origin.astype(eval_dtype)
    dir_e = unit_direction.astype(eval_dtype)

    rel = orig_e - v0
    p_vec = jnp.cross(dir_e, e2)
    det = jnp.sum(e1 * p_vec)
    det_scale = jnp.sqrt(jnp.sum(e1 * e1) * jnp.sum(e2 * e2))
    det_ok = jnp.abs(det) > det_tol * det_scale
    safe_det = jnp.where(det_ok & successful, det, one)
    u = jnp.sum(rel * p_vec) / safe_det
    q_vec = jnp.cross(rel, e1)
    v = jnp.sum(dir_e * q_vec) / safe_det
    distance = jnp.sum(e2 * q_vec) / safe_det
    barycentric = jnp.stack((one - u - v, u, v))

    area_vec = jnp.cross(e1, e2)
    area_norm = jnp.sqrt(jnp.sum(area_vec * area_vec))
    normal = area_vec / jnp.where(area_norm > zero, area_norm, one)

    safe_distance = jnp.where(successful, distance, zero)
    point = jnp.where(successful, orig_e + safe_distance * dir_e, orig_e)
    safe_barycentric = jnp.where(successful, barycentric, zero)
    safe_normal = jnp.where(successful, normal, zero)
    return point, safe_distance, safe_barycentric, safe_normal


def _query_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
) -> tuple[Array, ...]:
    geom_dtype = geometry.triangle_vertices.dtype
    eval_dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=eval_dtype)
    one = jnp.asarray(1.0, dtype=eval_dtype)
    fwd_tol = jnp.asarray(prepared.forward_tolerance, dtype=eval_dtype)

    max_d_valid = jnp.isfinite(max_distance) | (
        jnp.isinf(max_distance) & (max_distance > zero)
    )
    finite = (
        jnp.all(jnp.isfinite(origin)) & jnp.all(jnp.isfinite(direction)) & max_d_valid
    )
    safe_origin = jnp.where(finite, origin, zero)
    safe_direction = jnp.where(finite, direction, zero)
    norm_sq = jnp.sum(safe_direction * safe_direction)
    direction_ok = norm_sq > zero
    norm = jnp.sqrt(jnp.where(direction_ok, norm_sq, one))
    unit_direction = safe_direction / norm
    active_ray = geometry.successful & finite & direction_ok & (max_distance > fwd_tol)

    # Stage 1: nondifferentiable O(log N) BVH traversal (or exhaustive search).
    sg_geom = _stop_geometry_gradients(geometry)
    sg_orig = jax.lax.stop_gradient(safe_origin.astype(geom_dtype))
    sg_dir = jax.lax.stop_gradient(unit_direction.astype(geom_dtype))
    sg_max_d = jax.lax.stop_gradient(max_distance.astype(geom_dtype))
    sg_active = jax.lax.stop_gradient(active_ray)

    match prepared.acceleration:
        case "exhaustive":
            candidate, steps, tests, exhausted = _query_exhaustive_one(
                prepared, sg_geom, sg_orig, sg_dir, sg_max_d
            )
        case "bvh":
            candidate, steps, tests, exhausted = _query_bvh_one(
                prepared, sg_geom, sg_orig, sg_dir, sg_max_d, sg_active
            )
        case "native-cuda":
            raise ExecutionAdmissionError(
                "native-cuda ray queries cannot execute on the pure-JAX traversal route."
            )
        case _ as unreachable:
            assert_never(unreachable)

    (
        distance,
        triangle,
        entity,
        _barycentric,
        _normal,
        tie_count,
        ambiguous,
        second_distance,
    ) = candidate
    hit = jnp.isfinite(distance)
    status = jnp.where(
        ~geometry.successful,
        jnp.int32(int(TriangleRayIntersectionStatus.INVALID_GEOMETRY)),
        jnp.where(
            ~finite,
            jnp.int32(int(TriangleRayIntersectionStatus.NONFINITE_INPUT)),
            jnp.where(
                ~direction_ok,
                jnp.int32(int(TriangleRayIntersectionStatus.DEGENERATE_DIRECTION)),
                jnp.where(
                    exhausted,
                    jnp.int32(
                        int(TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED)
                    ),
                    jnp.where(
                        ambiguous,
                        jnp.int32(int(TriangleRayIntersectionStatus.AMBIGUOUS_HIT)),
                        jnp.where(
                            hit,
                            jnp.int32(int(TriangleRayIntersectionStatus.SUCCESS)),
                            jnp.int32(int(TriangleRayIntersectionStatus.MISS)),
                        ),
                    ),
                ),
            ),
        ),
    )
    successful = status == jnp.int32(int(TriangleRayIntersectionStatus.SUCCESS))
    safe_triangle = jnp.where(successful, triangle, jnp.int32(-1))
    safe_entity = jnp.where(successful, entity, jnp.int32(-1))

    # Stage 2: single-triangle differentiable Möller–Trumbore evaluation.
    point, safe_distance, safe_barycentric, safe_normal = _refine_winning_hit(
        prepared, geometry, origin, unit_direction, safe_triangle, successful
    )

    eval_dtype = safe_distance.dtype
    zero_e = jnp.asarray(0.0, dtype=eval_dtype)
    inf_e = jnp.asarray(jnp.inf, dtype=eval_dtype)
    det_tol_e = jnp.asarray(prepared.determinant_tolerance, dtype=eval_dtype)
    dir_e = unit_direction.astype(eval_dtype)
    front_facing = successful & (jnp.sum(dir_e * safe_normal) < zero_e)
    denominator_margin = jnp.where(
        successful,
        jnp.abs(jnp.sum(dir_e * safe_normal)) - det_tol_e,
        zero_e,
    )
    second_e = second_distance.astype(eval_dtype)
    uniqueness_margin = jnp.where(
        successful & jnp.isfinite(second_e),
        second_e - safe_distance,
        jnp.where(successful, inf_e, zero_e),
    )
    base_status = jnp.where(
        ~finite,
        jnp.int32(int(RayIntersectionStatus.NONFINITE_INPUT)),
        jnp.where(
            ~direction_ok,
            jnp.int32(int(RayIntersectionStatus.DEGENERATE_DIRECTION)),
            jnp.where(
                successful,
                jnp.int32(int(RayIntersectionStatus.SUCCESS)),
                jnp.int32(int(RayIntersectionStatus.PARALLEL)),
            ),
        ),
    )
    return (
        point,
        safe_distance,
        denominator_margin,
        successful,
        base_status,
        safe_triangle,
        safe_entity,
        safe_barycentric,
        safe_normal,
        front_facing,
        tie_count,
        uniqueness_margin,
        steps,
        tests,
        status,
        successful,
    )


def _intersect_native_bvh(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    flat_origins: Array,
    flat_directions: Array,
    flat_max_distances: Array | None,
    batch_shape: tuple[int, ...],
) -> TriangleRayIntersectionResult:
    host_tree = (
        np.asarray(geometry.bbox_min, dtype=np.float64),
        np.asarray(geometry.bbox_max, dtype=np.float64),
        np.asarray(prepared.bvh.left, dtype=np.int64),
        np.asarray(prepared.bvh.right, dtype=np.int64),
        np.asarray(prepared.bvh.leaf_id, dtype=np.int64),
        np.asarray(prepared.bvh.leaf_items, dtype=np.int64),
        np.asarray(prepared.bvh.item_bbox_min, dtype=np.float64),
        np.asarray(prepared.bvh.item_bbox_max, dtype=np.float64),
    )
    tri_vertices = np.ascontiguousarray(geometry.triangle_vertices, dtype=np.float64)
    flat_vertices = tri_vertices.reshape((-1, 3))
    flat_faces = np.arange(3 * prepared.triangle_count, dtype=np.int32).reshape(
        (prepared.triangle_count, 3)
    )
    origins_host = np.asarray(flat_origins, dtype=np.float64)
    directions_host = np.asarray(flat_directions, dtype=np.float64)
    max_d_host = (
        None
        if flat_max_distances is None
        else np.asarray(flat_max_distances, dtype=np.float64)
    )
    hits = triangle_ray_intersect(
        host_tree,
        flat_vertices,
        flat_faces,
        origins_host,
        directions_host,
        max_d_host,
        entity_ids=np.asarray(prepared.entity_ids, dtype=np.int32),
        any_hit=(prepared.hit_mode == "any"),
        stack_capacity=prepared.traversal_stack_capacity,
        max_traversal_steps=prepared.max_traversal_steps,
        determinant_tolerance=prepared.determinant_tolerance,
        barycentric_tolerance=prepared.barycentric_tolerance,
        forward_tolerance=prepared.forward_tolerance,
        tie_tolerance=prepared.tie_tolerance,
    )
    successful_host = hits.status == int(TriangleRayIntersectionStatus.SUCCESS)
    dir_norms = np.linalg.norm(directions_host, axis=-1, keepdims=True)
    safe_norms = np.where(dir_norms > 0.0, dir_norms, 1.0)
    unit_dirs = np.where(np.isfinite(directions_host), directions_host, 0.0) / safe_norms
    denom_margin = np.where(
        successful_host,
        np.abs(np.sum(unit_dirs * hits.normals, axis=-1))
        - prepared.determinant_tolerance,
        0.0,
    )
    base_status = np.where(
        hits.status == int(TriangleRayIntersectionStatus.NONFINITE_INPUT),
        int(RayIntersectionStatus.NONFINITE_INPUT),
        np.where(
            hits.status == int(TriangleRayIntersectionStatus.DEGENERATE_DIRECTION),
            int(RayIntersectionStatus.DEGENERATE_DIRECTION),
            np.where(
                successful_host,
                int(RayIntersectionStatus.SUCCESS),
                int(RayIntersectionStatus.PARALLEL),
            ),
        ),
    ).astype(np.int32)

    base = RayIntersectionResult(
        jnp.asarray(hits.points, dtype=jnp.float64).reshape((*batch_shape, 3)),
        jnp.asarray(hits.distances, dtype=jnp.float64).reshape(batch_shape),
        jnp.asarray(denom_margin, dtype=jnp.float64).reshape(batch_shape),
        jnp.asarray(successful_host, dtype=jnp.bool_).reshape(batch_shape),
        jnp.asarray(base_status, dtype=jnp.int32).reshape(batch_shape),
    )
    return TriangleRayIntersectionResult(
        base,
        jnp.asarray(hits.triangles, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(hits.entity_ids, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(hits.barycentric, dtype=jnp.float64).reshape((*batch_shape, 3)),
        jnp.asarray(hits.normals, dtype=jnp.float64).reshape((*batch_shape, 3)),
        jnp.asarray(hits.front_facing, dtype=jnp.bool_).reshape(batch_shape),
        jnp.asarray(hits.tie_count, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(hits.uniqueness_margin, dtype=jnp.float64).reshape(batch_shape),
        jnp.asarray(hits.traversal_steps, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(hits.triangle_tests, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(hits.status, dtype=jnp.int32).reshape(batch_shape),
        jnp.asarray(successful_host, dtype=jnp.bool_).reshape(batch_shape),
    )


def _intersect_native_cuda(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    flat_origins: Array,
    flat_directions: Array,
    flat_max_distances: Array,
    batch_shape: tuple[int, ...],
) -> TriangleRayIntersectionResult:
    if "ray_trace" not in _cuda_native.CUDA_NATIVE_HANDLERS:
        raise ExecutionAdmissionError(
            "acceleration='native-cuda' requires the optional CUDA 'ray_trace' "
            "companion component, which is not registered in this build."
        )
    available, reason, _issues, _versions = _cuda_native.cuda_component_status(
        cast(Any, "ray_trace")
    )
    if not available:
        raise ExecutionAdmissionError(
            f"acceleration='native-cuda' is unavailable: {reason}"
        )
    count = flat_origins.shape[0]
    dtype = flat_origins.dtype
    out_specs = (
        jax.ShapeDtypeStruct((count, 3), dtype),
        jax.ShapeDtypeStruct((count,), dtype),
        jax.ShapeDtypeStruct((count,), jnp.int32),
        jax.ShapeDtypeStruct((count,), jnp.int32),
        jax.ShapeDtypeStruct((count, 3), dtype),
        jax.ShapeDtypeStruct((count, 3), dtype),
        jax.ShapeDtypeStruct((count,), jnp.bool_),
        jax.ShapeDtypeStruct((count,), jnp.int32),
        jax.ShapeDtypeStruct((count,), dtype),
        jax.ShapeDtypeStruct((count,), jnp.int32),
        jax.ShapeDtypeStruct((count,), jnp.int32),
        jax.ShapeDtypeStruct((count,), jnp.int32),
    )
    call = jax.ffi.ffi_call("phydrax_ray_trace_triangles", out_specs)
    (
        points,
        distances,
        triangles,
        entities,
        barycentric,
        normals,
        front_facing,
        tie_count,
        uniqueness_margin,
        steps,
        tests,
        status,
    ) = call(
        geometry.triangle_vertices,
        geometry.bbox_min,
        geometry.bbox_max,
        prepared.bvh.left,
        prepared.bvh.right,
        prepared.bvh.leaf_id,
        prepared.bvh.leaf_items,
        prepared.entity_ids,
        flat_origins,
        flat_directions,
        flat_max_distances,
        any_hit=int(prepared.hit_mode == "any"),
        stack_capacity=prepared.traversal_stack_capacity,
        max_traversal_steps=prepared.max_traversal_steps,
        determinant_tolerance=prepared.determinant_tolerance,
        barycentric_tolerance=prepared.barycentric_tolerance,
        forward_tolerance=prepared.forward_tolerance,
        tie_tolerance=prepared.tie_tolerance,
    )
    successful = status == jnp.int32(int(TriangleRayIntersectionStatus.SUCCESS))
    norm = jnp.sqrt(jnp.sum(flat_directions * flat_directions, axis=-1, keepdims=True))
    unit_dir = flat_directions / jnp.where(
        norm > jnp.asarray(0.0, dtype=dtype), norm, jnp.asarray(1.0, dtype=dtype)
    )
    denom_margin = jnp.where(
        successful,
        jnp.abs(jnp.sum(unit_dir * normals, axis=-1))
        - jnp.asarray(prepared.determinant_tolerance, dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    base_status = jnp.where(
        status == jnp.int32(int(TriangleRayIntersectionStatus.NONFINITE_INPUT)),
        jnp.int32(int(RayIntersectionStatus.NONFINITE_INPUT)),
        jnp.where(
            status == jnp.int32(int(TriangleRayIntersectionStatus.DEGENERATE_DIRECTION)),
            jnp.int32(int(RayIntersectionStatus.DEGENERATE_DIRECTION)),
            jnp.where(
                successful,
                jnp.int32(int(RayIntersectionStatus.SUCCESS)),
                jnp.int32(int(RayIntersectionStatus.PARALLEL)),
            ),
        ),
    )
    base = RayIntersectionResult(
        points.reshape((*batch_shape, 3)),
        distances.reshape(batch_shape),
        denom_margin.reshape(batch_shape),
        successful.reshape(batch_shape),
        base_status.reshape(batch_shape),
    )
    return TriangleRayIntersectionResult(
        base,
        triangles.reshape(batch_shape),
        entities.reshape(batch_shape),
        barycentric.reshape((*batch_shape, 3)),
        normals.reshape((*batch_shape, 3)),
        front_facing.reshape(batch_shape),
        tie_count.reshape(batch_shape),
        uniqueness_margin.reshape(batch_shape),
        steps.reshape(batch_shape),
        tests.reshape(batch_shape),
        status.reshape(batch_shape),
        successful.reshape(batch_shape),
    )


@checked
def intersect_triangle_rays(
    prepared: PreparedTriangleRayQuery,
    origins: ArrayLike,
    directions: ArrayLike,
    /,
    *,
    geometry: TriangleRayGeometryState | None = None,
    max_distances: ArrayLike | None = None,
) -> TriangleRayIntersectionResult:
    """Return exact nearest oriented-triangle hits for a fixed ray batch.

    A successful BVH result has exhaustive semantics: every node that can
    contain an equal or nearer hit has been visited. Insufficient stack or step
    capacity never falls back or returns a possibly incomplete hit; it reports
    ``TRAVERSAL_CAPACITY_EXHAUSTED``. No positional ray-origin nudge is used.
    """
    _require_x64_for_precision(prepared.precision_mode)
    geometry_ = prepared.reference_geometry if geometry is None else geometry
    geom_dtype = geometry_.triangle_vertices.dtype
    eval_dtype = (
        jnp.dtype(jnp.float64)
        if prepared.precision_mode == "fp64-refined"
        else geom_dtype
    )
    origins_ = jnp.asarray(origins, dtype=eval_dtype)
    directions_ = jnp.asarray(directions, dtype=eval_dtype)
    if origins_.shape != directions_.shape or origins_.shape[-1:] != (3,):
        raise ValueError("origins and directions must have matching shape B + (3,).")
    batch_shape = origins_.shape[:-1]
    flat_origins = origins_.reshape((-1, 3))
    flat_directions = directions_.reshape((-1, 3))
    if max_distances is None:
        flat_max_distances_opt: Array | None = None
        flat_max_distances = jnp.full((flat_origins.shape[0],), jnp.inf, dtype=eval_dtype)
    else:
        max_d_arr = jnp.asarray(max_distances, dtype=eval_dtype)
        if max_d_arr.shape != batch_shape:
            raise ValueError(
                f"max_distances must have shape {batch_shape}; got {max_d_arr.shape}."
            )
        flat_max_distances = max_d_arr.reshape((-1,))
        flat_max_distances_opt = flat_max_distances

    if prepared.acceleration == "native-cuda":
        return _intersect_native_cuda(
            prepared,
            geometry_,
            flat_origins,
            flat_directions,
            flat_max_distances,
            batch_shape,
        )

    if (
        prepared.acceleration == "bvh"
        and eval_dtype == jnp.float64
        and native_point_queries(
            prepared, geometry_, flat_origins, flat_directions, flat_max_distances_opt
        )
        and bool(np.asarray(geometry_.successful))
    ):
        return _intersect_native_bvh(
            prepared,
            geometry_,
            flat_origins,
            flat_directions,
            flat_max_distances_opt,
            batch_shape,
        )

    values = jax.vmap(
        lambda origin, direction, max_d: _query_one(
            prepared, geometry_, origin, direction, max_d
        )
    )(flat_origins, flat_directions, flat_max_distances)
    (
        points,
        distances,
        margins,
        valid,
        base_status,
        triangles,
        entities,
        barycentric,
        normals,
        front_facing,
        tie_count,
        uniqueness_margin,
        steps,
        tests,
        status,
        successful,
    ) = values
    base = RayIntersectionResult(
        points.reshape((*batch_shape, 3)),
        distances.reshape(batch_shape),
        margins.reshape(batch_shape),
        valid.reshape(batch_shape),
        base_status.reshape(batch_shape),
    )
    return TriangleRayIntersectionResult(
        base,
        triangles.reshape(batch_shape),
        entities.reshape(batch_shape),
        barycentric.reshape((*batch_shape, 3)),
        normals.reshape((*batch_shape, 3)),
        front_facing.reshape(batch_shape),
        tie_count.reshape(batch_shape),
        uniqueness_margin.reshape(batch_shape),
        steps.reshape(batch_shape),
        tests.reshape(batch_shape),
        status.reshape(batch_shape),
        successful.reshape(batch_shape),
    )


__all__ = [
    "PreparedTriangleRayQuery",
    "TriangleRayAcceleration",
    "TriangleRayGeometryState",
    "TriangleRayHitMode",
    "TriangleRayIntersectionResult",
    "TriangleRayIntersectionStatus",
    "TriangleRayPrecisionMode",
    "TriangleRayQueryPlan",
    "intersect_triangle_rays",
    "prepare_triangle_ray_query",
    "refit_triangle_ray_geometry",
]
