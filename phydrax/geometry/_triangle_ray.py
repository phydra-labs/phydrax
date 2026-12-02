#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final, Literal, NamedTuple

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
    triangle_vertices: np.ndarray | Array, mode: PredicateMode, /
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
    if np.any(triangles_host > np.iinfo(np.int32).max):
        raise ValueError("triangles contains a vertex index outside the int32 range.")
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
    if count > np.iinfo(np.int32).max:
        raise ValueError("The triangle count must fit in int32.")
    if entity_ids is None:
        entity_host = np.arange(count, dtype=np.int32)
    else:
        entity_host = np.asarray(entity_ids)
        if not np.issubdtype(entity_host.dtype, np.integer):
            raise TypeError("entity_ids must contain integer labels.")
        if entity_host.shape != (count,):
            raise ValueError("entity_ids must have shape (n_triangles,).")
        if np.any(entity_host < 0) or np.any(entity_host > np.iinfo(np.int32).max):
            raise ValueError("entity_ids must lie in [0, int32.max].")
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
        if acceleration_ == "native-cuda" and stack_capacity_ > 128:
            raise ValueError("native-cuda traversal_stack_capacity must not exceed 128.")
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
        if stack_capacity_ > np.iinfo(np.int32).max or (
            max_steps_ is not None and max_steps_ > np.iinfo(np.int32).max
        ):
            raise ValueError("Triangle ray traversal capacities must fit in int32.")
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
        vertices_ = jnp.asarray(vertices_host, dtype=dtype)
        if acceleration_ == "native-cuda" and vertices_.dtype not in (
            jnp.float32,
            jnp.float64,
        ):
            raise ValueError(
                "native-cuda triangle rays require float32 or float64 geometry."
            )
        self.vertices = vertices_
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
    # Each barycentric weight may be negative by at most the stated tolerance.
    padding = np.finfo(vertices_host.dtype).eps * 16.0 * scale[:, None] + (
        2.0 * plan.barycentric_tolerance
    ) * (bbox_max - bbox_min)
    bbox_min = bbox_min - padding
    bbox_max = bbox_max + padding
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
    passes = (
        2
        if plan.acceleration != "exhaustive"
        and plan.hit_mode == "closest"
        and plan.tie_tolerance > 0.0
        else 1
    )
    max_steps = plan.max_traversal_steps
    if max_steps is None:
        max_steps = min(passes * node_count, np.iinfo(np.int32).max)
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-triangle-ray-query",
            "plan": plan.plan_id,
            "node_count": node_count,
            "max_traversal_steps": max_steps,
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
    padding = jnp.asarray(jnp.finfo(dtype).eps * 16.0, dtype=dtype) * scale[
        :, None
    ] + jnp.asarray(2.0 * prepared.barycentric_tolerance, dtype=dtype) * (
        item_max - item_min
    )
    item_min = item_min - padding
    item_max = item_max + padding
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
) -> tuple[Array, Array]:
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
    return hit, distance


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


class _RayCandidate(NamedTuple):
    distance: Array
    triangle: Array
    tie_count: Array
    ambiguous: Array
    second_distance: Array


def _empty_candidate(dtype: jnp.dtype) -> _RayCandidate:
    return _RayCandidate(
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.int32(-1),
        jnp.int32(0),
        jnp.asarray(False),
        jnp.asarray(jnp.inf, dtype=dtype),
    )


def _in_tie_band(distance: Array, nearest: Array, tolerance: float) -> Array:
    return jnp.isfinite(distance) & (
        distance - nearest <= tolerance * jnp.maximum(1.0, nearest)
    )


def _merge_for_ray(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    candidate: _RayCandidate,
    indices: Array,
    *,
    tie_anchor: Array | None = None,
    exhaustive: bool = False,
) -> tuple[_RayCandidate, Array]:
    hit, distances = _intersect_triangles(
        prepared, geometry, origin, direction, max_distance, indices
    )
    inf = jnp.asarray(jnp.inf, dtype=distances.dtype)
    tests = jnp.sum(indices >= 0, dtype=jnp.int32)
    if prepared.hit_mode == "any":
        position = jnp.argmax(hit)
        found = hit[position]
        return (
            _RayCandidate(
                jnp.where(found, distances[position], inf),
                jnp.where(found, indices[position], jnp.int32(-1)),
                found.astype(jnp.int32),
                jnp.asarray(False),
                inf,
            ),
            tests,
        )

    nearest = jnp.minimum(candidate.distance, jnp.min(jnp.where(hit, distances, inf)))
    if tie_anchor is None:
        reset = nearest < candidate.distance
        within_band = (
            _in_tie_band(distances, nearest, prepared.tie_tolerance)
            if exhaustive
            else distances == nearest
        )
    else:
        reset = jnp.asarray(False)
        within_band = _in_tie_band(distances, tie_anchor, prepared.tie_tolerance)
    tied = hit & within_band
    second_local = jnp.min(jnp.where(hit & ~within_band, distances, inf))
    second_previous = jnp.where(
        reset,
        jnp.minimum(candidate.distance, candidate.second_distance),
        candidate.second_distance,
    )

    sentinel = jnp.int32(prepared.triangle_count)
    local_triangle = jnp.min(jnp.where(tied, indices, sentinel))
    previous_triangle = jnp.where(
        reset | (candidate.triangle < 0), sentinel, candidate.triangle
    )
    winner = jnp.minimum(local_triangle, previous_triangle)
    winner_entity = prepared.entity_ids[jnp.where(winner < sentinel, winner, 0)]
    local_entities = prepared.entity_ids[jnp.maximum(indices, 0)]
    previous_entity = prepared.entity_ids[jnp.maximum(candidate.triangle, 0)]
    ambiguous = jnp.any(tied & (local_entities != winner_entity)) | (
        (previous_triangle < sentinel)
        & (candidate.ambiguous | (previous_entity != winner_entity))
    )
    return (
        _RayCandidate(
            nearest,
            jnp.where(winner < sentinel, winner, jnp.int32(-1)),
            jnp.where(reset, jnp.int32(0), candidate.tie_count)
            + jnp.sum(tied, dtype=jnp.int32),
            ambiguous,
            jnp.minimum(second_previous, second_local),
        ),
        tests,
    )


def _query_exhaustive_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
) -> tuple[_RayCandidate, Array, Array, Array]:
    candidate, tests = _merge_for_ray(
        prepared,
        geometry,
        origin,
        direction,
        max_distance,
        _empty_candidate(origin.dtype),
        jnp.arange(prepared.triangle_count, dtype=jnp.int32),
        exhaustive=True,
    )
    return (
        candidate,
        jnp.asarray(1, dtype=jnp.int32),
        tests,
        jnp.asarray(False),
    )


# (stack, stack size, candidate, steps, tests, exhausted)
type _RayTraversalState = tuple[Array, Array, _RayCandidate, Array, Array, Array]
# (stack, stack size, candidate, tests, exhausted)
type _RayNodeState = tuple[Array, Array, _RayCandidate, Array, Array]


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


def _traverse_bvh_pass(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    active_ray: Array,
    steps: Array,
    tests: Array,
    *,
    tie_anchor: Array | None = None,
) -> tuple[_RayCandidate, Array, Array, Array]:
    stack = jnp.full((prepared.traversal_stack_capacity,), -1, dtype=jnp.int32)
    stack = stack.at[0].set(jnp.int32(0))
    initial_size = jnp.where(active_ray, jnp.int32(1), jnp.int32(0))
    initial: _RayTraversalState = (
        stack,
        initial_size,
        _empty_candidate(origin.dtype),
        steps,
        tests,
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
        search_limit = jnp.minimum(max_distance, candidate_.second_distance)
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
                    tie_anchor=tie_anchor,
                )
                remaining = jnp.int32(np.iinfo(np.int32).max) - ts
                return (
                    st,
                    sz,
                    merged,
                    ts + jnp.minimum(tested, remaining),
                    ex | (tested > remaining),
                )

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


def _query_bvh_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
    active_ray: Array,
) -> tuple[_RayCandidate, Array, Array, Array]:
    candidate, steps, tests, exhausted = _traverse_bvh_pass(
        prepared,
        geometry,
        origin,
        direction,
        max_distance,
        active_ray,
        jnp.int32(0),
        jnp.int32(0),
    )
    if prepared.hit_mode == "any" or prepared.tie_tolerance == 0.0:
        return candidate, steps, tests, exhausted

    # Exact-depth ties are already resolved. Distinct near depths require a
    # fixed global anchor; relative tie groups cannot be merged independently.
    replay = ~exhausted & _in_tie_band(
        candidate.second_distance, candidate.distance, prepared.tie_tolerance
    )
    tied, steps, tests, replay_exhausted = _traverse_bvh_pass(
        prepared,
        geometry,
        origin,
        direction,
        max_distance,
        replay,
        steps,
        tests,
        tie_anchor=candidate.distance,
    )
    return (
        jax.tree.map(lambda new, old: jnp.where(replay, new, old), tied, candidate),
        steps,
        tests,
        exhausted | replay_exhausted,
    )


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
    orig_e = jnp.where(successful, origin.astype(eval_dtype), zero)
    dir_e = jnp.where(successful, unit_direction.astype(eval_dtype), zero)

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
    area_norm_sq = jnp.sum(area_vec * area_vec)
    area_norm = jnp.sqrt(jnp.where(successful & (area_norm_sq > zero), area_norm_sq, one))
    normal = area_vec / area_norm

    safe_distance = jnp.where(successful, distance, zero)
    point = jnp.where(
        successful, orig_e + safe_distance * dir_e, origin.astype(eval_dtype)
    )
    safe_barycentric = jnp.where(successful, barycentric, zero)
    safe_normal = jnp.where(successful, normal, zero)
    return point, safe_distance, safe_barycentric, safe_normal


def _normalize_ray(
    origin: Array,
    direction: Array,
    max_distance: Array,
) -> tuple[Array, Array, Array, Array]:
    zero = jnp.asarray(0.0, dtype=origin.dtype)
    one = jnp.asarray(1.0, dtype=origin.dtype)
    max_d_valid = jnp.isfinite(max_distance) | (
        jnp.isinf(max_distance) & (max_distance > zero)
    )
    finite = (
        jnp.all(jnp.isfinite(origin)) & jnp.all(jnp.isfinite(direction)) & max_d_valid
    )
    safe_origin = jnp.where(finite, origin, zero)
    safe_direction = jnp.where(finite, direction, zero)
    scale = jnp.max(jnp.abs(safe_direction))
    direction_ok = scale > zero
    scaled_direction = safe_direction / jnp.where(direction_ok, scale, one)
    norm_sq = jnp.sum(scaled_direction * scaled_direction)
    norm = jnp.sqrt(jnp.where(direction_ok, norm_sq, one))
    return safe_origin, scaled_direction / norm, finite, direction_ok


def _query_one(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    direction: Array,
    max_distance: Array,
) -> tuple[Array, ...]:
    geom_dtype = geometry.triangle_vertices.dtype
    safe_origin, unit_direction, finite, direction_ok = _normalize_ray(
        origin, direction, max_distance
    )
    active_ray = (
        geometry.successful
        & finite
        & direction_ok
        & (max_distance > jnp.asarray(prepared.forward_tolerance, dtype=origin.dtype))
    )

    # Hit selection is discrete; differentiation starts at the winning face.
    sg_geom = _stop_geometry_gradients(geometry)
    sg_orig = jax.lax.stop_gradient(safe_origin.astype(geom_dtype))
    sg_dir = jax.lax.stop_gradient(unit_direction.astype(geom_dtype))
    sg_max_d = jax.lax.stop_gradient(max_distance.astype(geom_dtype))
    sg_active = jax.lax.stop_gradient(active_ray)

    match prepared.acceleration:
        case "exhaustive":
            candidate, steps, tests, exhausted = jax.lax.cond(
                sg_active,
                lambda: _query_exhaustive_one(
                    prepared, sg_geom, sg_orig, sg_dir, sg_max_d
                ),
                lambda: (
                    _empty_candidate(geom_dtype),
                    jnp.int32(0),
                    jnp.int32(0),
                    jnp.asarray(False),
                ),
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

    distance, triangle, tie_count, ambiguous, second_distance = candidate
    return _refine_ray_result(
        prepared,
        geometry,
        origin,
        unit_direction,
        finite,
        direction_ok,
        triangle,
        tie_count,
        second_distance,
        steps,
        tests,
        jnp.isfinite(distance),
        ambiguous,
        exhausted,
    )


def _refine_ray_result(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    origin: Array,
    unit_direction: Array,
    finite: Array,
    direction_ok: Array,
    triangle: Array,
    tie_count: Array,
    second_distance: Array,
    steps: Array,
    tests: Array,
    hit: Array,
    ambiguous: Array,
    exhausted: Array,
) -> tuple[Array, ...]:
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
    safe_entity = jnp.where(
        successful,
        prepared.entity_ids[jnp.maximum(triangle, jnp.int32(0))],
        jnp.int32(-1),
    )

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
        base_status,
        safe_triangle,
        safe_entity,
        safe_barycentric,
        safe_normal,
        front_facing,
        jnp.where(exhausted, jnp.int32(0), tie_count),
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
    valid_directions = np.where(successful_host[:, None], directions_host, 0.0)
    scales = np.max(np.abs(valid_directions), axis=-1, keepdims=True)
    scaled = valid_directions / np.where(scales > 0.0, scales, 1.0)
    norms = np.linalg.norm(scaled, axis=-1, keepdims=True)
    unit_dirs = scaled / np.where(norms > 0.0, norms, 1.0)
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
) -> tuple[Array, ...]:
    available, reason, _issues, _versions = _cuda_native.cuda_component_status(
        "ray_trace"
    )
    if not available:
        raise ExecutionAdmissionError(
            f"acceleration='native-cuda' is unavailable: {reason}"
        )
    count = flat_origins.shape[0]
    dtype = geometry.triangle_vertices.dtype
    origins, directions, finite, direction_ok = jax.vmap(_normalize_ray)(
        flat_origins, flat_directions, flat_max_distances
    )
    active = (
        geometry.successful
        & finite
        & direction_ok
        & (flat_max_distances > prepared.forward_tolerance)
    )
    int_result = jax.ShapeDtypeStruct((count,), jnp.int32)
    real_result = jax.ShapeDtypeStruct((count,), dtype)
    call = jax.ffi.ffi_call(
        "phydrax_ray_trace_triangles",
        (int_result, int_result, real_result, int_result, int_result, int_result),
        vmap_method="sequential",
    )
    triangles, tie_count, second_distance, steps, tests, status = call(
        jax.lax.stop_gradient(geometry.triangle_vertices.reshape((-1, 3))),
        jax.lax.stop_gradient(geometry.bbox_min),
        jax.lax.stop_gradient(geometry.bbox_max),
        prepared.bvh.left,
        prepared.bvh.right,
        prepared.bvh.leaf_id,
        prepared.bvh.leaf_items,
        prepared.entity_ids,
        jax.lax.stop_gradient(origins.astype(dtype)),
        jax.lax.stop_gradient(directions.astype(dtype)),
        jax.lax.stop_gradient(flat_max_distances.astype(dtype)),
        active,
        any_hit=np.int64(prepared.hit_mode == "any"),
        stack_capacity=np.int64(prepared.traversal_stack_capacity),
        max_traversal_steps=np.int64(prepared.max_traversal_steps),
        determinant_tolerance=np.float64(prepared.determinant_tolerance),
        barycentric_tolerance=np.float64(prepared.barycentric_tolerance),
        forward_tolerance=np.float64(prepared.forward_tolerance),
        tie_tolerance=np.float64(prepared.tie_tolerance),
    )
    return jax.vmap(_refine_ray_result, in_axes=(None, None) + (0,) * 12)(
        prepared,
        geometry,
        flat_origins,
        directions,
        finite,
        direction_ok,
        triangles,
        tie_count,
        second_distance,
        steps,
        tests,
        status == int(TriangleRayIntersectionStatus.SUCCESS),
        status == int(TriangleRayIntersectionStatus.AMBIGUOUS_HIT),
        status == int(TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED),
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
    """Return oriented-triangle hits and traversal evidence for a fixed ray batch.

    In closest mode, depths within ``tie_tolerance * max(1, nearest)`` of the
    global nearest depth form a tie band. The lowest triangle index wins
    unless the band spans different entities. The uniqueness margin measures
    the gap from the selected hit to the nearest hit outside that band, or
    infinity if there is none within ``max_distances``.

    Distinct depths inside the tie band require a second BVH pass. Both passes
    count against the same ``max_traversal_steps`` and record their work. The
    automatic step budget is twice the node count for BVH closest mode with
    nonzero tie tolerance, otherwise the node count, capped at ``int32.max``.
    Any-hit can exit after its first valid hit. An incomplete traversal reports
    ``TRAVERSAL_CAPACITY_EXHAUSTED``, not a hit or a miss.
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

    if (
        prepared.acceleration == "bvh"
        and geom_dtype == jnp.float64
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

    if prepared.acceleration == "native-cuda":
        values = _intersect_native_cuda(
            prepared, geometry_, flat_origins, flat_directions, flat_max_distances
        )
    else:
        values = jax.vmap(
            lambda origin, direction, max_d: _query_one(
                prepared, geometry_, origin, direction, max_d
            )
        )(flat_origins, flat_directions, flat_max_distances)
    (
        points,
        distances,
        margins,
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
