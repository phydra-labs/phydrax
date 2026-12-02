#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Navmesh-free GPU BVH multi-agent mobility planning in pure JAX.

Plans collision-free trajectories for batched agents over ``PreparedSceneQuery``
obstacles without constructing navigation meshes:

- ``"outdoor-2d"``: horizontal RRT with optional terrain height projection onto
  a separate ``terrain_query`` (supporting heightfields, meshes, and holes);
- ``"indoor-2d"``: floor-band constrained planar RRT with watertight enclosure
  containment via generalized winding numbers (using
  ``phydrax._bvh_native.triangle_winding_exact`` on concrete host points and
  exact pure-JAX Van Oosterom-Strackee solid-angle winding numbers when traced);
- ``"outdoor-3d"``: full 3D volumetric UAV obstacle-avoidance RRT with optional
  altitude band and terrain-clearance constraints.

Valid agent paths convert directly into tangent-aligned ``FrameTransformTimeline``
instances ready for ``PreparedSceneQuery.refit(scene_poses)`` and
``PreparedFrameTransformTimeline.evaluate_kinematics``.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._bvh import host_tree_arrays
from .._bvh_native import native_point_queries, triangle_winding_exact
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    positive_finite_float,
    positive_integer,
)
from ..measurement._time import SampleTimeAxis
from ..typing import (
    as_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    Int32,
    parse,
    PRNGKey,
    Scope,
)
from ..units import SECOND
from ._frame_timeline import FrameTransformTimeline
from ._scene_query import PreparedSceneQuery, SceneQueryFilter, SceneQueryStatus
from .analytic import RigidFrame
from .simplicial._bvh import TriangleBVH
from .simplicial._mesh import TriangleMesh


type MobilityDomainMode = Literal["outdoor-2d", "indoor-2d", "outdoor-3d"]


class MobilityAgentDim(Dim, minimum=1):
    """Number of agents planned concurrently in a BVH mobility batch."""


class MobilityWaypointDim(Dim, minimum=2):
    """Fixed padded waypoint capacity per agent trajectory."""


_ZERO_STEP_TOL = 1.0e-9
_BOUNDS_MIN_SPAN = 1.0
_WINDING_TILE_SIZE = 64


def _validate_floor_z_bounds(
    bounds: tuple[float, float] | None, /
) -> tuple[float, float] | None:
    if bounds is None:
        return None
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise TypeError("floor_z_bounds must be a (z_min, z_max) tuple or None.")
    z_min = finite_real_scalar(bounds[0], "floor_z_bounds[0]")
    z_max = finite_real_scalar(bounds[1], "floor_z_bounds[1]")
    if z_min > z_max:
        raise ValueError("floor_z_bounds requires z_min <= z_max.")
    return (z_min, z_max)


def _scene_query_aabb_host(query: PreparedSceneQuery, /) -> tuple[np.ndarray, np.ndarray]:
    lows: list[np.ndarray] = []
    highs: list[np.ndarray] = []
    if query.static_bvh is not None:
        lows.append(
            np.asarray(jax.device_get(query.static_bvh.bbox_min[0]), dtype=np.float64)
        )
        highs.append(
            np.asarray(jax.device_get(query.static_bvh.bbox_max[0]), dtype=np.float64)
        )
    if query.dynamic_bvh is not None:
        lows.append(
            np.asarray(jax.device_get(query.dynamic_bvh.bbox_min[0]), dtype=np.float64)
        )
        highs.append(
            np.asarray(jax.device_get(query.dynamic_bvh.bbox_max[0]), dtype=np.float64)
        )
    if not lows:
        return np.zeros((3,), dtype=np.float64), np.zeros((3,), dtype=np.float64)
    return np.min(np.stack(lows, axis=0), axis=0), np.max(np.stack(highs, axis=0), axis=0)


def _scene_query_aabb_device(query: PreparedSceneQuery, /) -> tuple[Array, Array]:
    dtype = jnp.float64
    if query.static_bvh is not None and query.dynamic_bvh is not None:
        lo = jnp.minimum(
            query.static_bvh.bbox_min[0].astype(dtype),
            query.dynamic_bvh.bbox_min[0].astype(dtype),
        )
        hi = jnp.maximum(
            query.static_bvh.bbox_max[0].astype(dtype),
            query.dynamic_bvh.bbox_max[0].astype(dtype),
        )
        return lo, hi
    if query.static_bvh is not None:
        return (
            query.static_bvh.bbox_min[0].astype(dtype),
            query.static_bvh.bbox_max[0].astype(dtype),
        )
    if query.dynamic_bvh is not None:
        return (
            query.dynamic_bvh.bbox_min[0].astype(dtype),
            query.dynamic_bvh.bbox_max[0].astype(dtype),
        )
    zeros = jnp.zeros((3,), dtype=dtype)
    return zeros, zeros


def _prepare_enclosure_bvh(
    enclosure_mesh: (
        tuple[ConvertibleToArray, ConvertibleToArray] | TriangleMesh | TriangleBVH | None
    ),
    /,
) -> tuple[TriangleBVH | None, str | None]:
    if enclosure_mesh is None:
        return None, None
    if isinstance(enclosure_mesh, TriangleBVH):
        bvh = enclosure_mesh
    elif isinstance(enclosure_mesh, TriangleMesh):
        bvh = TriangleBVH(enclosure_mesh)
    elif isinstance(enclosure_mesh, tuple) and len(enclosure_mesh) == 2:
        verts, tris = enclosure_mesh
        bvh = TriangleBVH(
            TriangleMesh(np.asarray(verts, dtype=np.float64), np.asarray(tris))
        )
    else:
        raise TypeError(
            "enclosure_mesh must be a (vertices, triangles) pair, TriangleMesh, "
            "TriangleBVH, or None."
        )
    mesh_id = canonical_fingerprint(
        {
            "kind": "bvh-mobility-enclosure",
            "arrays": array_tree_fingerprint(
                {
                    "vertices": np.asarray(
                        jax.device_get(bvh.vertices), dtype=np.float64
                    ),
                    "faces": np.asarray(jax.device_get(bvh.faces), dtype=np.int32),
                }
            ),
        }
    )
    return bvh, mesh_id


def _resolve_plan_bounds(
    obstacle_query: PreparedSceneQuery,
    terrain_query: PreparedSceneQuery | None,
    enclosure_bvh: TriangleBVH | None,
    search_bounds: tuple[ConvertibleToArray, ConvertibleToArray] | None,
    /,
) -> tuple[np.ndarray, np.ndarray, bool, float, float]:
    terrain_z_top = 0.0
    terrain_ray_span = 0.0
    terrain_lo: np.ndarray | None = None
    terrain_hi: np.ndarray | None = None
    if terrain_query is not None:
        terrain_lo, terrain_hi = _scene_query_aabb_host(terrain_query)
        z_span = max(float(terrain_hi[2] - terrain_lo[2]), 1.0)
        z_pad = max(10.0, 2.0 * z_span)
        terrain_z_top = float(terrain_hi[2]) + z_pad
        terrain_ray_span = (terrain_z_top - float(terrain_lo[2])) + z_pad

    if search_bounds is not None:
        if not isinstance(search_bounds, tuple) or len(search_bounds) != 2:
            raise TypeError(
                "search_bounds must be a (lower, upper) 3D bound pair or None."
            )
        lo = np.asarray(search_bounds[0], dtype=np.float64)
        hi = np.asarray(search_bounds[1], dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,):
            raise ValueError("search_bounds lower and upper must each have shape (3,).")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("search_bounds must contain only finite values.")
        if np.any(lo > hi):
            raise ValueError("search_bounds requires lower <= upper along every axis.")
        return lo, hi, True, terrain_z_top, terrain_ray_span

    if enclosure_bvh is not None:
        lo = np.asarray(jax.device_get(enclosure_bvh.bvh.bbox_min[0]), dtype=np.float64)
        hi = np.asarray(jax.device_get(enclosure_bvh.bvh.bbox_max[0]), dtype=np.float64)
        return lo, hi, False, terrain_z_top, terrain_ray_span

    if terrain_lo is not None and terrain_hi is not None:
        obs_lo, obs_hi = _scene_query_aabb_host(obstacle_query)
        lo = np.asarray(
            (terrain_lo[0], terrain_lo[1], min(terrain_lo[2], obs_lo[2])),
            dtype=np.float64,
        )
        hi = np.asarray(
            (terrain_hi[0], terrain_hi[1], max(terrain_hi[2], obs_hi[2])),
            dtype=np.float64,
        )
        return lo, hi, False, terrain_z_top, terrain_ray_span

    obs_lo, obs_hi = _scene_query_aabb_host(obstacle_query)
    return obs_lo, obs_hi, False, terrain_z_top, terrain_ray_span


def _solid_angles_strict(points: Array, v0: Array, v1: Array, v2: Array, /) -> Array:
    """Rank-strict Van Oosterom-Strackee signed solid angles for ``(Q, 1, 3)`` vs ``(1, T, 3)``."""
    dtype = points.dtype
    a = v0 - points
    b = v1 - points
    c = v2 - points
    la = jnp.sqrt(jnp.sum(a * a, axis=-1))
    lb = jnp.sqrt(jnp.sum(b * b, axis=-1))
    lc = jnp.sqrt(jnp.sum(c * c, axis=-1))
    num = jnp.sum(a * jnp.cross(b, c), axis=-1)
    den = (
        (la * lb) * lc
        + jnp.sum(a * b, axis=-1) * lc
        + jnp.sum(b * c, axis=-1) * la
        + jnp.sum(c * a, axis=-1) * lb
    )
    return jnp.asarray(2.0, dtype=dtype) * jnp.arctan2(num, den)


def _evaluate_winding_numbers(bvh: TriangleBVH, points: Array, /) -> Array:
    """Exact generalized winding number: native meshcore when concrete, pure JAX when traced."""
    pts = points.astype(jnp.float64)
    leading = pts.shape[:-1]
    flat = pts.reshape((-1, 3))
    if native_point_queries(bvh, flat):
        native = triangle_winding_exact(
            host_tree_arrays(bvh.bvh),
            np.asarray(bvh.vertices, dtype=np.float64),
            np.asarray(bvh.faces, dtype=np.int32),
            np.asarray(bvh.boundary_offsets, dtype=np.int64),
            np.asarray(bvh.boundary_edges, dtype=np.int32),
            np.asarray(flat, dtype=np.float64),
        )
        return jnp.asarray(native.reshape(leading), dtype=jnp.float64)

    n_faces = bvh.faces.shape[0]
    inv_4pi = jnp.asarray(1.0 / (4.0 * math.pi), dtype=jnp.float64)
    if n_faces <= _WINDING_TILE_SIZE:
        tris = bvh.vertices[bvh.faces]
        angles = _solid_angles_strict(
            flat[:, None, :],
            tris[None, :, 0, :],
            tris[None, :, 1, :],
            tris[None, :, 2, :],
        )
        return (jnp.sum(angles, axis=-1) * inv_4pi).reshape(leading)

    n_tiles = (n_faces + _WINDING_TILE_SIZE - 1) // _WINDING_TILE_SIZE
    lanes = jnp.arange(_WINDING_TILE_SIZE, dtype=jnp.int32)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    n_faces_i32 = jnp.int32(n_faces)
    last_i32 = jnp.int32(n_faces - 1)

    def tile_step(tile_idx: Array, total: Array) -> Array:
        face_idx = tile_idx * jnp.int32(_WINDING_TILE_SIZE) + lanes
        valid = face_idx < n_faces_i32
        tris = bvh.vertices[bvh.faces[jnp.minimum(face_idx, last_i32)]]
        angles = _solid_angles_strict(
            flat[:, None, :],
            tris[None, :, 0, :],
            tris[None, :, 1, :],
            tris[None, :, 2, :],
        )
        return total + jnp.sum(jnp.where(valid[None, :], angles, zero), axis=-1)

    total = jax.lax.fori_loop(
        0, n_tiles, tile_step, jnp.zeros((flat.shape[0],), dtype=jnp.float64)
    )
    return (total * inv_4pi).reshape(leading)


@final
class BVHMobilityPolicy(StrictModule, NonTrainableState):
    """Policy governing navmesh-free BVH RRT trajectory planning."""

    mode: MobilityDomainMode = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    step_size_m: float = eqx.field(static=True)
    goal_sample_bias: float = eqx.field(static=True)
    goal_tolerance_m: float = eqx.field(static=True)
    clearance_radius_m: float = eqx.field(static=True)
    agent_height_m: float = eqx.field(static=True)
    speed_mps: float = eqx.field(static=True)
    floor_z_bounds: tuple[float, float] | None = eqx.field(static=True)
    winding_threshold: float = eqx.field(static=True)
    max_waypoints: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        mode: MobilityDomainMode = "outdoor-2d",
        *,
        max_iterations: int = 256,
        step_size_m: float = 1.5,
        goal_sample_bias: float = 0.2,
        goal_tolerance_m: float = 0.75,
        clearance_radius_m: float = 0.35,
        agent_height_m: float = 1.5,
        speed_mps: float = 1.4,
        floor_z_bounds: tuple[float, float] | None = None,
        winding_threshold: float = 0.5,
        max_waypoints: int | None = None,
    ) -> None:
        mode_ = parse(mode, MobilityDomainMode, "mode")
        iters = positive_integer(max_iterations, "max_iterations")
        step = positive_finite_float(step_size_m, "step_size_m")
        bias = finite_real_scalar(goal_sample_bias, "goal_sample_bias")
        if bias < 0.0 or bias > 1.0:
            raise ValueError("goal_sample_bias must lie in [0.0, 1.0].")
        goal_tol = positive_finite_float(goal_tolerance_m, "goal_tolerance_m")
        clearance = finite_real_scalar(clearance_radius_m, "clearance_radius_m")
        if clearance < 0.0:
            raise ValueError("clearance_radius_m must be nonnegative.")
        height = finite_real_scalar(agent_height_m, "agent_height_m")
        if height < 0.0:
            raise ValueError("agent_height_m must be nonnegative.")
        speed = positive_finite_float(speed_mps, "speed_mps")
        z_bounds = _validate_floor_z_bounds(floor_z_bounds)
        winding = finite_real_scalar(winding_threshold, "winding_threshold")
        if winding <= 0.0 or winding >= 1.0:
            raise ValueError("winding_threshold must lie in (0.0, 1.0).")
        if max_waypoints is None:
            wp_cap = iters + 2
        else:
            wp_cap = positive_integer(max_waypoints, "max_waypoints")
            if wp_cap < 2:
                raise ValueError("max_waypoints must be at least 2.")

        self.mode = mode_
        self.max_iterations = iters
        self.step_size_m = step
        self.goal_sample_bias = bias
        self.goal_tolerance_m = goal_tol
        self.clearance_radius_m = clearance
        self.agent_height_m = height
        self.speed_mps = speed
        self.floor_z_bounds = z_bounds
        self.winding_threshold = winding
        self.max_waypoints = wp_cap
        self.policy_id = canonical_fingerprint(
            {
                "kind": "bvh-mobility-policy",
                "mode": mode_,
                "max_iterations": iters,
                "step_size_m": step,
                "goal_sample_bias": bias,
                "goal_tolerance_m": goal_tol,
                "clearance_radius_m": clearance,
                "agent_height_m": height,
                "speed_mps": speed,
                "floor_z_bounds": None if z_bounds is None else list(z_bounds),
                "winding_threshold": winding,
                "max_waypoints": wp_cap,
            }
        )


@final
class BVHMobilityPlan(StrictModule, NonTrainableState):
    """Bound obstacle BVH, optional terrain/enclosure queries, and mobility policy."""

    __strict_contract__ = True

    obstacle_query: PreparedSceneQuery
    policy: BVHMobilityPolicy
    terrain_query: PreparedSceneQuery | None
    enclosure_bvh: TriangleBVH | None
    obstacle_filter: SceneQueryFilter
    terrain_filter: SceneQueryFilter
    default_bounds_min: Float64[Literal[3]]
    default_bounds_max: Float64[Literal[3]]
    has_explicit_search_bounds: bool = eqx.field(static=True)
    terrain_z_top: float = eqx.field(static=True)
    terrain_ray_span: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        obstacle_query: PreparedSceneQuery,
        policy: BVHMobilityPolicy = BVHMobilityPolicy(),
        /,
        *,
        terrain_query: PreparedSceneQuery | None = None,
        enclosure_mesh: (
            tuple[ConvertibleToArray, ConvertibleToArray]
            | TriangleMesh
            | TriangleBVH
            | None
        ) = None,
        search_bounds: tuple[ConvertibleToArray, ConvertibleToArray] | None = None,
        obstacle_filter: SceneQueryFilter = SceneQueryFilter(),
        terrain_filter: SceneQueryFilter = SceneQueryFilter(),
    ) -> None:
        enclosure_bvh, enclosure_id = _prepare_enclosure_bvh(enclosure_mesh)
        lo_host, hi_host, explicit_bounds, terrain_z_top, terrain_ray_span = (
            _resolve_plan_bounds(
                obstacle_query, terrain_query, enclosure_bvh, search_bounds
            )
        )
        self.obstacle_query = obstacle_query
        self.policy = policy
        self.terrain_query = terrain_query
        self.enclosure_bvh = enclosure_bvh
        self.obstacle_filter = obstacle_filter
        self.terrain_filter = terrain_filter
        self.default_bounds_min = jnp.asarray(lo_host, dtype=jnp.float64)
        self.default_bounds_max = jnp.asarray(hi_host, dtype=jnp.float64)
        self.has_explicit_search_bounds = explicit_bounds
        self.terrain_z_top = terrain_z_top
        self.terrain_ray_span = terrain_ray_span
        self.plan_id = canonical_fingerprint(
            {
                "kind": "bvh-mobility-plan",
                "obstacle_query": obstacle_query.prepared_id,
                "policy": policy.policy_id,
                "terrain_query": None
                if terrain_query is None
                else terrain_query.prepared_id,
                "enclosure_mesh": enclosure_id,
                "obstacle_filter": obstacle_filter.filter_id,
                "terrain_filter": terrain_filter.filter_id,
                "explicit_bounds": explicit_bounds,
                "bounds_min": lo_host.tolist(),
                "bounds_max": hi_host.tolist(),
            }
        )

    def enclosure_winding(self, points: ConvertibleToArray, /) -> Array:
        """Evaluate exact generalized winding numbers against the bound enclosure mesh.

        Uses ``phydrax._bvh_native.triangle_winding_exact`` when concrete and
        the exact pure-JAX Van Oosterom-Strackee solid-angle kernel when traced.
        """
        if self.enclosure_bvh is None:
            raise ValueError("BVHMobilityPlan has no bound enclosure_mesh.")
        pts = jnp.asarray(points, dtype=jnp.float64)
        if pts.ndim < 1 or pts.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3).")
        return _evaluate_winding_numbers(self.enclosure_bvh, pts)


@final
class BVHMobilityResult(StrictModule, NonTrainableState):
    """Fixed-capacity padded multi-agent BVH trajectories and collision audit evidence."""

    __strict_contract__ = True

    waypoints: Float64[MobilityAgentDim, MobilityWaypointDim, Literal[3]]
    waypoint_times: Float64[MobilityAgentDim, MobilityWaypointDim]
    waypoint_valid: Bool[MobilityAgentDim, MobilityWaypointDim]
    waypoint_counts: Int32[MobilityAgentDim]
    path_found: Bool[MobilityAgentDim]
    min_clearance_m: Float64[MobilityAgentDim]
    iterations_used: Int32[MobilityAgentDim]
    collision_free: Bool[MobilityAgentDim]
    plan_id: Identifier = eqx.field(static=True)


# ---------------------------------------------------------------------------
# Pure-JAX geometric predicates (terrain projection, winding, clearance rays)
# ---------------------------------------------------------------------------


def _horizontal_basis(direction: Array, /) -> tuple[Array, Array]:
    dtype = direction.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    xy_sq = direction[..., 0] * direction[..., 0] + direction[..., 1] * direction[..., 1]
    has_xy = xy_sq > eps * eps
    xy_norm = jnp.sqrt(jnp.where(has_xy, xy_sq, one))
    ux = jnp.where(has_xy, direction[..., 0] / xy_norm, one)
    uy = jnp.where(has_xy, direction[..., 1] / xy_norm, zero)
    u_xy = jnp.stack((ux, uy, jnp.zeros_like(ux)), axis=-1)
    n_lat = jnp.stack((-uy, ux, jnp.zeros_like(ux)), axis=-1)
    return u_xy, n_lat


def _orthonormal_triad(unit_dir: Array, /) -> tuple[Array, Array]:
    dtype = unit_dir.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    use_x = jnp.abs(unit_dir[..., 2]) > jnp.asarray(0.9, dtype=dtype)
    ref_x = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=dtype), unit_dir.shape)
    ref_z = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=dtype), unit_dir.shape)
    ref = jnp.where(use_x[..., None], ref_x, ref_z)
    raw_t1 = jnp.cross(unit_dir, ref)
    t1_sq = jnp.sum(raw_t1 * raw_t1, axis=-1, keepdims=True)
    t1 = raw_t1 / jnp.sqrt(jnp.where(t1_sq > zero, t1_sq, one))
    t2 = jnp.cross(unit_dir, t1)
    return t1, t2


def _project_points_terrain(
    plan: BVHMobilityPlan, points: Array, /
) -> tuple[Array, Array]:
    terrain = plan.terrain_query
    if terrain is None:
        return points[..., 2], jnp.ones(points.shape[:-1], dtype=jnp.bool_)
    dtype = points.dtype
    z_top = jnp.asarray(plan.terrain_z_top, dtype=dtype)
    ray_span = jnp.asarray(plan.terrain_ray_span, dtype=dtype)
    origins = jnp.stack(
        (points[..., 0], points[..., 1], jnp.full(points.shape[:-1], z_top, dtype=dtype)),
        axis=-1,
    )
    dirs = jnp.broadcast_to(jnp.asarray((0.0, 0.0, -1.0), dtype=dtype), points.shape)
    max_dists = jnp.full(points.shape[:-1], ray_span, dtype=dtype)
    res = terrain.raycast(
        origins,
        dirs,
        max_dists,
        query_filter=plan.terrain_filter,
        mode="closest-block",
    )
    hit_ok = res.hit & (
        res.status == jnp.asarray(SceneQueryStatus.HIT.value, dtype=jnp.int32)
    )
    z_ground = jnp.where(hit_ok, res.position[..., 2], points[..., 2])
    return z_ground, hit_ok


def _floor_band_valid(policy: BVHMobilityPolicy, points: Array, /) -> Array:
    if policy.floor_z_bounds is None:
        return jnp.ones(points.shape[:-1], dtype=jnp.bool_)
    dtype = points.dtype
    z_min = jnp.asarray(policy.floor_z_bounds[0], dtype=dtype)
    z_max = jnp.asarray(policy.floor_z_bounds[1], dtype=dtype)
    return (points[..., 2] >= z_min) & (points[..., 2] <= z_max)


def _enclosure_points_valid(
    plan: BVHMobilityPlan, points: Array, active: Array | None = None, /
) -> Array:
    bvh = plan.enclosure_bvh
    if bvh is None:
        return jnp.ones(points.shape[:-1], dtype=jnp.bool_)
    if active is not None:
        far_pt = jnp.broadcast_to(
            plan.default_bounds_max.astype(points.dtype)
            + jnp.asarray(1.0e4, dtype=points.dtype),
            points.shape,
        )
        query_pts = jnp.where(active[..., None], points, far_pt)
    else:
        query_pts = points
    winding = _evaluate_winding_numbers(bvh, query_pts)
    thresh = jnp.asarray(plan.policy.winding_threshold, dtype=winding.dtype)
    valid = jnp.isfinite(winding) & (jnp.abs(winding) >= thresh)
    return valid if active is None else (active & valid)


def _project_domain_points(
    plan: BVHMobilityPlan, points: Array, /
) -> tuple[Array, Array]:
    finite = jnp.all(jnp.isfinite(points), axis=-1)
    safe_pts = jnp.where(finite[..., None], points, jnp.zeros_like(points))
    policy = plan.policy
    match policy.mode:
        case "outdoor-2d":
            if plan.terrain_query is not None:
                z_ground, terrain_ok = _project_points_terrain(plan, safe_pts)
                z_agent = z_ground + jnp.asarray(
                    policy.agent_height_m, dtype=points.dtype
                )
                proj = jnp.stack((safe_pts[..., 0], safe_pts[..., 1], z_agent), axis=-1)
            else:
                proj = safe_pts
                terrain_ok = jnp.ones(points.shape[:-1], dtype=jnp.bool_)
            valid = (
                finite
                & terrain_ok
                & _floor_band_valid(policy, proj)
                & _enclosure_points_valid(plan, proj, finite & terrain_ok)
            )
            return proj, valid
        case "indoor-2d":
            floor_ok = finite & _floor_band_valid(policy, safe_pts)
            valid = floor_ok & _enclosure_points_valid(plan, safe_pts, floor_ok)
            return safe_pts, valid
        case "outdoor-3d":
            if plan.terrain_query is not None:
                z_ground, hit_ground = _project_points_terrain(plan, safe_pts)
                min_z = z_ground + jnp.asarray(
                    policy.clearance_radius_m, dtype=points.dtype
                )
                terrain_ok = (~hit_ground) | (safe_pts[..., 2] >= min_z)
            else:
                terrain_ok = jnp.ones(points.shape[:-1], dtype=jnp.bool_)
            base_ok = finite & terrain_ok & _floor_band_valid(policy, safe_pts)
            valid = base_ok & _enclosure_points_valid(plan, safe_pts, base_ok)
            return safe_pts, valid
        case _ as unreachable:
            assert_never(unreachable)


def _build_point_probe_rays(
    points: Array, radius: float, mode: MobilityDomainMode, /
) -> tuple[Array, Array, Array]:
    dtype = points.dtype
    batch = points.shape[:-1]
    if radius <= 0.0:
        dirs = jnp.broadcast_to(
            jnp.asarray(((1.0, 0.0, 0.0),), dtype=dtype), (*batch, 1, 3)
        )
        origins = points[..., None, :]
        dists = jnp.full((*batch, 1), jnp.asarray(1.0e-6, dtype=dtype), dtype=dtype)
        return origins, dirs, dists

    r = jnp.asarray(radius, dtype=dtype)
    match mode:
        case "outdoor-2d" | "indoor-2d":
            inv_s2 = 1.0 / math.sqrt(2.0)
            ring = jnp.asarray(
                (
                    (1.0, 0.0, 0.0),
                    (-1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, -1.0, 0.0),
                    (inv_s2, inv_s2, 0.0),
                    (-inv_s2, inv_s2, 0.0),
                    (inv_s2, -inv_s2, 0.0),
                    (-inv_s2, -inv_s2, 0.0),
                ),
                dtype=dtype,
            )
        case "outdoor-3d":
            ring = jnp.asarray(
                (
                    (1.0, 0.0, 0.0),
                    (-1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, -1.0, 0.0),
                    (0.0, 0.0, 1.0),
                    (0.0, 0.0, -1.0),
                ),
                dtype=dtype,
            )
        case _ as unreachable:
            assert_never(unreachable)

    n_rays = ring.shape[0]
    origins = jnp.broadcast_to(points[..., None, :], (*batch, n_rays, 3))
    dirs = jnp.broadcast_to(ring, (*batch, n_rays, 3))
    dists = jnp.full((*batch, n_rays), r, dtype=dtype)
    return origins, dirs, dists


def _build_segment_ray_bundle(
    a: Array,
    b: Array,
    radius: float,
    mode: MobilityDomainMode,
    include_mid_height: bool,
    agent_height_m: float,
    /,
) -> tuple[Array, Array, Array]:
    dtype = a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    delta = b - a
    seg_sq = jnp.sum(delta * delta, axis=-1)
    has_len = seg_sq > jnp.asarray(_ZERO_STEP_TOL * _ZERO_STEP_TOL, dtype=dtype)
    seg_len = jnp.sqrt(jnp.where(has_len, seg_sq, one))
    unit_dir = jnp.where(
        has_len[..., None],
        delta / seg_len[..., None],
        jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=dtype), a.shape),
    )
    eff_len = jnp.where(has_len, seg_len, zero)

    origins_list: list[Array] = [a]
    dirs_list: list[Array] = [unit_dir]
    dists_list: list[Array] = [eff_len]

    if include_mid_height and agent_height_m > 0.0:
        z_shift = jnp.broadcast_to(
            jnp.asarray((0.0, 0.0, -0.5 * agent_height_m), dtype=dtype), a.shape
        )
        origins_list.append(a + z_shift)
        dirs_list.append(unit_dir)
        dists_list.append(eff_len)

    if radius > 0.0:
        r = jnp.asarray(radius, dtype=dtype)
        match mode:
            case "outdoor-2d" | "indoor-2d":
                u_xy, n_lat = _horizontal_basis(unit_dir)
                for scale in (1.0, -1.0):
                    offset = jnp.asarray(scale * radius, dtype=dtype) * n_lat
                    origins_list.append(a + offset)
                    dirs_list.append(unit_dir)
                    dists_list.append(eff_len)
                for d_vec in (u_xy, n_lat, -n_lat):
                    origins_list.append(b)
                    dirs_list.append(d_vec)
                    dists_list.append(jnp.full(a.shape[:-1], r, dtype=dtype))
            case "outdoor-3d":
                t1, t2 = _orthonormal_triad(unit_dir)
                for offset_dir in (t1, -t1, t2, -t2):
                    origins_list.append(a + r * offset_dir)
                    dirs_list.append(unit_dir)
                    dists_list.append(eff_len)
                for end_dir in (unit_dir, t1, -t1, t2, -t2):
                    origins_list.append(b)
                    dirs_list.append(end_dir)
                    dists_list.append(jnp.full(a.shape[:-1], r, dtype=dtype))
            case _ as unreachable:
                assert_never(unreachable)

    return (
        jnp.stack(origins_list, axis=-2),
        jnp.stack(dirs_list, axis=-2),
        jnp.stack(dists_list, axis=-1),
    )


def _check_points_obstacle_free(
    plan: BVHMobilityPlan,
    active_obstacles: PreparedSceneQuery,
    points: Array,
    active: Array,
    /,
) -> Array:
    dtype = points.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_pts = jnp.where(active[..., None], points, jnp.zeros_like(points))
    origins, dirs, dists = _build_point_probe_rays(
        safe_pts, plan.policy.clearance_radius_m, plan.policy.mode
    )
    masked_dists = jnp.where(active[..., None], dists, zero)
    res = active_obstacles.raycast(
        origins,
        dirs,
        masked_dists,
        query_filter=plan.obstacle_filter,
        mode="any-hit",
    )
    miss_code = jnp.asarray(SceneQueryStatus.MISS.value, dtype=jnp.int32)
    ray_clear = jnp.all(
        (~res.hit) & (~res.initial_overlap) & (res.status == miss_code), axis=-1
    )

    if plan.policy.mode == "outdoor-3d" and plan.policy.clearance_radius_m > 0.0:
        pd = active_obstacles.point_distance(safe_pts, query_filter=plan.obstacle_filter)
        r = jnp.asarray(plan.policy.clearance_radius_m, dtype=dtype)
        dist_clear = (~pd.valid) | ((~pd.inside) & (pd.signed_distance >= r))
        ray_clear = ray_clear & dist_clear

    if plan.enclosure_bvh is not None and plan.policy.clearance_radius_m > 0.0:
        probe_pts = origins + dists[..., None] * dirs
        probe_active = jnp.broadcast_to(active[..., None], probe_pts.shape[:-1])
        enclosure_clear = jnp.all(
            _enclosure_points_valid(plan, probe_pts, probe_active), axis=-1
        )
        ray_clear = ray_clear & enclosure_clear

    return active & ray_clear


def _check_segments_enclosure(
    plan: BVHMobilityPlan, a: Array, b: Array, active: Array, /
) -> Array:
    if plan.enclosure_bvh is None:
        return active
    dtype = a.dtype
    safe_a = jnp.where(active[..., None], a, jnp.zeros_like(a))
    safe_b = jnp.where(active[..., None], b, jnp.zeros_like(b))
    fracs = jnp.asarray((0.33, 0.67, 1.0), dtype=dtype)
    interp = (
        safe_a[..., None, :]
        + fracs[(None,) * (safe_a.ndim - 1) + (slice(None), None)]
        * (safe_b - safe_a)[..., None, :]
    )
    samples = [interp]
    if plan.policy.clearance_radius_m > 0.0:
        r = jnp.asarray(plan.policy.clearance_radius_m, dtype=dtype)
        u_xy, n_lat = _horizontal_basis(safe_b - safe_a)
        mid = jnp.asarray(0.5, dtype=dtype) * (safe_a + safe_b)
        offsets = jnp.stack(
            (
                mid + r * n_lat,
                mid - r * n_lat,
                safe_b + r * n_lat,
                safe_b - r * n_lat,
                safe_b + r * u_xy,
            ),
            axis=-2,
        )
        samples.append(offsets)
    all_pts = jnp.concatenate(samples, axis=-2)
    pts_active = jnp.broadcast_to(active[..., None], all_pts.shape[:-1])
    inside_all = jnp.all(_enclosure_points_valid(plan, all_pts, pts_active), axis=-1)
    return active & inside_all


def _check_segments_terrain(
    plan: BVHMobilityPlan, a: Array, b: Array, active: Array, /
) -> Array:
    if plan.terrain_query is None:
        return active
    dtype = a.dtype
    mid = jnp.asarray(0.5, dtype=dtype) * (a + b)
    safe_mid = jnp.where(active[..., None], mid, jnp.zeros_like(mid))
    z_ground, hit_ground = _project_points_terrain(plan, safe_mid)
    match plan.policy.mode:
        case "outdoor-2d":
            return active & hit_ground & (safe_mid[..., 2] >= z_ground)
        case "outdoor-3d":
            r = jnp.asarray(plan.policy.clearance_radius_m, dtype=dtype)
            return active & ((~hit_ground) | (safe_mid[..., 2] >= z_ground + r))
        case "indoor-2d":
            return active
        case _ as unreachable:
            assert_never(unreachable)


def _validate_segments(
    plan: BVHMobilityPlan,
    active_obstacles: PreparedSceneQuery,
    a: Array,
    b: Array,
    active: Array,
    /,
) -> Array:
    dtype = a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_a = jnp.where(active[..., None], a, jnp.zeros_like(a))
    safe_b = jnp.where(active[..., None], b, jnp.zeros_like(b))
    include_mid_h = (plan.policy.mode == "outdoor-2d") and (
        plan.terrain_query is not None
    )
    origins, dirs, dists = _build_segment_ray_bundle(
        safe_a,
        safe_b,
        plan.policy.clearance_radius_m,
        plan.policy.mode,
        include_mid_h,
        plan.policy.agent_height_m,
    )
    masked_dists = jnp.where(active[..., None], dists, zero)
    res = active_obstacles.raycast(
        origins,
        dirs,
        masked_dists,
        query_filter=plan.obstacle_filter,
        mode="any-hit",
    )
    miss_code = jnp.asarray(SceneQueryStatus.MISS.value, dtype=jnp.int32)
    ray_clear = jnp.all(
        (~res.hit) & (~res.initial_overlap) & (res.status == miss_code), axis=-1
    )

    if plan.policy.mode == "outdoor-3d" and plan.policy.clearance_radius_m > 0.0:
        mid = jnp.asarray(0.5, dtype=dtype) * (safe_a + safe_b)
        check_pts = jnp.stack((mid, safe_b), axis=-2)
        pd = active_obstacles.point_distance(check_pts, query_filter=plan.obstacle_filter)
        r = jnp.asarray(plan.policy.clearance_radius_m, dtype=dtype)
        dist_clear = jnp.all(
            (~pd.valid) | ((~pd.inside) & (pd.signed_distance >= r)), axis=-1
        )
        ray_clear = ray_clear & dist_clear

    terrain_ok = _check_segments_terrain(plan, safe_a, safe_b, active & ray_clear)
    return _check_segments_enclosure(plan, safe_a, safe_b, terrain_ok)


# ---------------------------------------------------------------------------
# Batched pure-JAX RRT search, path extraction, and post-audit
# ---------------------------------------------------------------------------


class _RRTState(NamedTuple):
    step: Array
    nodes: Array
    parents: Array
    node_counts: Array
    connect_from: Array
    found: Array
    goal_parents: Array
    iters_used: Array
    key: Array


def _resolve_batch_search_bounds(
    plan: BVHMobilityPlan,
    active_obstacles: PreparedSceneQuery,
    starts: Array,
    goals: Array,
    /,
) -> tuple[Array, Array]:
    dtype = starts.dtype
    if plan.has_explicit_search_bounds or plan.enclosure_bvh is not None:
        lo = plan.default_bounds_min.astype(dtype)
        hi = plan.default_bounds_max.astype(dtype)
    else:
        obs_lo, obs_hi = _scene_query_aabb_device(active_obstacles)
        sg_lo = jnp.minimum(jnp.min(starts, axis=0), jnp.min(goals, axis=0))
        sg_hi = jnp.maximum(jnp.max(starts, axis=0), jnp.max(goals, axis=0))
        margin = jnp.asarray(
            max(
                2.0 * plan.policy.step_size_m + 2.0 * plan.policy.clearance_radius_m,
                1.0,
            ),
            dtype=dtype,
        )
        span = jnp.maximum(sg_hi - sg_lo, jnp.asarray(_BOUNDS_MIN_SPAN, dtype=dtype))
        pad = jnp.maximum(margin, jnp.asarray(0.35, dtype=dtype) * span)
        lo = jnp.minimum(sg_lo - pad, obs_lo - margin)
        hi = jnp.maximum(sg_hi + pad, obs_hi + margin)
        if plan.terrain_query is not None and plan.policy.mode == "outdoor-2d":
            t_lo = plan.default_bounds_min.astype(dtype)
            t_hi = plan.default_bounds_max.astype(dtype)
            lo = jnp.stack(
                (jnp.maximum(lo[0], t_lo[0]), jnp.maximum(lo[1], t_lo[1]), lo[2])
            )
            hi = jnp.stack(
                (jnp.minimum(hi[0], t_hi[0]), jnp.minimum(hi[1], t_hi[1]), hi[2])
            )

    if plan.policy.floor_z_bounds is not None:
        z_lo = jnp.asarray(plan.policy.floor_z_bounds[0], dtype=dtype)
        z_hi = jnp.asarray(plan.policy.floor_z_bounds[1], dtype=dtype)
        lo = lo.at[2].set(jnp.maximum(lo[2], z_lo))
        hi = hi.at[2].set(jnp.minimum(hi[2], z_hi))
    hi = jnp.maximum(hi, lo)
    return lo, hi


def _sample_rrt_targets(
    plan: BVHMobilityPlan,
    bounds_min: Array,
    bounds_max: Array,
    starts: Array,
    goals: Array,
    step: Array,
    key: Array,
    /,
) -> tuple[Array, Array]:
    dtype = starts.dtype
    agent_count = starts.shape[0]
    next_key, k_bias, k_pos = jax.random.split(key, 3)
    u_bias = jax.random.uniform(k_bias, shape=(agent_count,), dtype=dtype)
    u_pos = jax.random.uniform(k_pos, shape=(agent_count, 3), dtype=dtype)
    q_rand = bounds_min[None, :] + u_pos * (bounds_max - bounds_min)[None, :]

    match plan.policy.mode:
        case "outdoor-2d" | "indoor-2d":
            z_lo = jnp.minimum(starts[:, 2], goals[:, 2])
            z_hi = jnp.maximum(starts[:, 2], goals[:, 2])
            q_rand = q_rand.at[:, 2].set(z_lo + u_pos[:, 2] * (z_hi - z_lo))
        case "outdoor-3d":
            pass
        case _ as unreachable:
            assert_never(unreachable)

    use_goal = (step == jnp.int32(0)) | (
        u_bias < jnp.asarray(plan.policy.goal_sample_bias, dtype=dtype)
    )
    q_target = jnp.where(use_goal[:, None], goals, q_rand)
    return q_target, next_key


def _steer_candidates(
    plan: BVHMobilityPlan,
    nodes: Array,
    node_counts: Array,
    q_target: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = nodes.dtype
    n_max = nodes.shape[1]
    idx_grid = jnp.arange(n_max, dtype=jnp.int32)[None, :]
    valid_nodes = idx_grid < node_counts[:, None]
    diff = nodes - q_target[:, None, :]
    match plan.policy.mode:
        case "outdoor-2d" | "indoor-2d":
            dist_sq = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]
        case "outdoor-3d":
            dist_sq = jnp.sum(diff * diff, axis=-1)
        case _ as unreachable:
            assert_never(unreachable)

    masked_sq = jnp.where(valid_nodes, dist_sq, jnp.asarray(jnp.inf, dtype=dtype))
    near_idx = jnp.argmin(masked_sq, axis=-1).astype(jnp.int32)
    agent_ids = jnp.arange(nodes.shape[0], dtype=jnp.int32)
    q_near = nodes[agent_ids, near_idx]

    delta = q_target - q_near
    match plan.policy.mode:
        case "outdoor-2d" | "indoor-2d":
            d_sq = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
        case "outdoor-3d":
            d_sq = jnp.sum(delta * delta, axis=-1)
        case _ as unreachable:
            assert_never(unreachable)

    tol_sq = jnp.asarray(_ZERO_STEP_TOL * _ZERO_STEP_TOL, dtype=dtype)
    has_step = d_sq > tol_sq
    d_norm = jnp.sqrt(jnp.where(has_step, d_sq, jnp.asarray(1.0, dtype=dtype)))
    step_cap = jnp.asarray(plan.policy.step_size_m, dtype=dtype)
    scale = jnp.minimum(jnp.asarray(1.0, dtype=dtype), step_cap / d_norm)
    q_steered = q_near + scale[:, None] * delta
    q_new, domain_ok = _project_domain_points(plan, q_steered)

    edge_delta = q_new - q_near
    edge_sq = jnp.sum(edge_delta * edge_delta, axis=-1)
    step_ok = has_step & domain_ok & (edge_sq > tol_sq)
    return near_idx, q_new, step_ok


def _run_batched_rrt(
    plan: BVHMobilityPlan,
    active_obstacles: PreparedSceneQuery,
    starts_proj: Array,
    goals_proj: Array,
    endpoints_ok: Array,
    key: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    dtype = starts_proj.dtype
    agent_count = starts_proj.shape[0]
    max_iters = plan.policy.max_iterations
    n_max = max_iters + 1
    bounds_min, bounds_max = _resolve_batch_search_bounds(
        plan, active_obstacles, starts_proj, goals_proj
    )

    nodes_init = jnp.zeros((agent_count, n_max, 3), dtype=dtype)
    nodes_init = nodes_init.at[:, 0, :].set(starts_proj)
    parents_init = jnp.full((agent_count, n_max), jnp.int32(-1), dtype=jnp.int32)
    counts_init = jnp.ones((agent_count,), dtype=jnp.int32)

    sg_delta = goals_proj - starts_proj
    sg_sq = jnp.sum(sg_delta * sg_delta, axis=-1)
    zero_sq = jnp.asarray(_ZERO_STEP_TOL * _ZERO_STEP_TOL, dtype=dtype)
    tol_sq = jnp.asarray(
        plan.policy.goal_tolerance_m * plan.policy.goal_tolerance_m, dtype=dtype
    )
    direct_zero = endpoints_ok & (sg_sq <= zero_sq)
    # If start is already within goal_tolerance_m (but distinct), attempt goal connect on step 0.
    connect_init = jnp.where(
        endpoints_ok & (~direct_zero) & (sg_sq <= tol_sq),
        jnp.int32(0),
        jnp.int32(-1),
    )
    found_init = direct_zero
    goal_parents_init = jnp.where(found_init, jnp.int32(0), jnp.int32(-1))
    iters_init = jnp.zeros((agent_count,), dtype=jnp.int32)

    agent_ids = jnp.arange(agent_count, dtype=jnp.int32)
    max_iters_i32 = jnp.int32(max_iters)
    n_max_i32 = jnp.int32(n_max)
    neg_one_i32 = jnp.int32(-1)
    zero_i32 = jnp.int32(0)

    def cond_fn(state: _RRTState) -> Array:
        searching = endpoints_ok & (~state.found) & (state.node_counts < n_max_i32)
        return (state.step < max_iters_i32) & jnp.any(searching)

    def body_fn(state: _RRTState) -> _RRTState:
        searching = endpoints_ok & (~state.found) & (state.node_counts < n_max_i32)
        trying_connect = searching & (state.connect_from >= zero_i32)

        q_target, next_key = _sample_rrt_targets(
            plan, bounds_min, bounds_max, starts_proj, goals_proj, state.step, state.key
        )
        rand_near_idx, rand_q_new, rand_step_ok = _steer_candidates(
            plan, state.nodes, state.node_counts, q_target
        )

        # Reuse the single _validate_segments site for both normal RRT edges and goal connections.
        cand_parent = jnp.where(trying_connect, state.connect_from, rand_near_idx)
        cand_q_new = jnp.where(trying_connect[:, None], goals_proj, rand_q_new)
        cand_ok = jnp.where(trying_connect, trying_connect, searching & rand_step_ok)
        q_near = state.nodes[agent_ids, jnp.maximum(cand_parent, zero_i32)]
        edge_ok = _validate_segments(plan, active_obstacles, q_near, cand_q_new, cand_ok)

        connect_succeeded = trying_connect & edge_ok
        insert_tree = (~trying_connect) & edge_ok
        insert_slot = jnp.minimum(state.node_counts, n_max_i32 - jnp.int32(1))
        prev_node = state.nodes[agent_ids, insert_slot]
        prev_parent = state.parents[agent_ids, insert_slot]
        new_nodes = state.nodes.at[agent_ids, insert_slot].set(
            jnp.where(insert_tree[:, None], cand_q_new, prev_node)
        )
        new_parents = state.parents.at[agent_ids, insert_slot].set(
            jnp.where(insert_tree, cand_parent, prev_parent)
        )
        new_counts = state.node_counts + insert_tree.astype(jnp.int32)

        g_delta = goals_proj - cand_q_new
        g_sq = jnp.sum(g_delta * g_delta, axis=-1)
        exact_goal_hit = insert_tree & (g_sq <= zero_sq)
        near_goal_hit = insert_tree & (~exact_goal_hit) & (g_sq <= tol_sq)

        reached = connect_succeeded | exact_goal_hit
        goal_parent_hit = jnp.where(connect_succeeded, cand_parent, insert_slot)
        new_found = state.found | reached
        new_goal_parents = jnp.where(reached, goal_parent_hit, state.goal_parents)
        new_connect_from = jnp.where(near_goal_hit, insert_slot, neg_one_i32)
        new_iters = state.iters_used + searching.astype(jnp.int32)

        return _RRTState(
            step=state.step + jnp.int32(1),
            nodes=new_nodes,
            parents=new_parents,
            node_counts=new_counts,
            connect_from=new_connect_from,
            found=new_found,
            goal_parents=new_goal_parents,
            iters_used=new_iters,
            key=next_key,
        )

    final_state = jax.lax.while_loop(
        cond_fn,
        body_fn,
        _RRTState(
            step=zero_i32,
            nodes=nodes_init,
            parents=parents_init,
            node_counts=counts_init,
            connect_from=connect_init,
            found=found_init,
            goal_parents=goal_parents_init,
            iters_used=iters_init,
            key=key,
        ),
    )
    return (
        final_state.nodes,
        final_state.parents,
        final_state.goal_parents,
        final_state.found,
        final_state.iters_used,
    )


def _extract_single_path(
    nodes: Array,
    parents: Array,
    goal_parent: Array,
    goal_proj: Array,
    found: Array,
    max_waypoints: int,
    speed_mps: float,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    dtype = nodes.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    neg_one_i = jnp.int32(-1)
    max_chain = max_waypoints - 1

    safe_gp = jnp.maximum(goal_parent, zero_i)
    last_node = nodes[safe_gp]
    tail_diff = goal_proj - last_node
    tail_sq = jnp.sum(tail_diff * tail_diff)
    need_append = found & (
        tail_sq > jnp.asarray(_ZERO_STEP_TOL * _ZERO_STEP_TOL, dtype=dtype)
    )
    walk_cap = jnp.where(need_append, jnp.int32(max_chain), jnp.int32(max_waypoints))

    def backtrack_step(
        k: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        curr, rev_idx, rev_len = carry
        take = (curr >= zero_i) & (k < walk_cap)
        rev_idx = rev_idx.at[k].set(jnp.where(take, curr, neg_one_i))
        next_curr = jnp.where(take, parents[jnp.maximum(curr, zero_i)], curr)
        return next_curr, rev_idx, rev_len + take.astype(jnp.int32)

    init_curr = jnp.where(found, goal_parent, neg_one_i)
    rem_curr, rev_idx, chain_len = jax.lax.fori_loop(
        0,
        max_waypoints,
        backtrack_step,
        (
            init_curr,
            jnp.full((max_waypoints,), neg_one_i, dtype=jnp.int32),
            zero_i,
        ),
    )
    within_cap = found & (rem_curr < zero_i) & (chain_len >= one_i)
    total_count = jnp.where(within_cap, chain_len + need_append.astype(jnp.int32), zero_i)

    slots = jnp.arange(max_waypoints, dtype=jnp.int32)
    rev_pos = jnp.clip(chain_len - one_i - slots, zero_i, jnp.int32(max_waypoints - 1))
    fwd_node_idx = jnp.maximum(rev_idx[rev_pos], zero_i)
    in_chain = within_cap & (slots < chain_len)
    is_appended = within_cap & need_append & (slots == chain_len)
    wp_valid = in_chain | is_appended

    waypoints = jnp.where(
        in_chain[:, None],
        nodes[fwd_node_idx],
        jnp.where(
            is_appended[:, None],
            goal_proj[None, :],
            jnp.zeros((max_waypoints, 3), dtype=dtype),
        ),
    )

    seg_deltas = waypoints[1:] - waypoints[:-1]
    seg_valid = wp_valid[:-1] & wp_valid[1:]
    seg_sq = jnp.sum(seg_deltas * seg_deltas, axis=-1)
    seg_lens = jnp.where(seg_valid, jnp.sqrt(jnp.maximum(seg_sq, zero)), zero)
    dt = seg_lens / jnp.asarray(speed_mps, dtype=dtype)
    cum_t = jnp.concatenate((jnp.zeros((1,), dtype=dtype), jnp.cumsum(dt)), axis=0)
    wp_times = jnp.where(wp_valid, cum_t, zero)
    return waypoints, wp_times, wp_valid, total_count, within_cap


def _audit_extracted_paths(
    plan: BVHMobilityPlan,
    active_obstacles: PreparedSceneQuery,
    waypoints: Array,
    waypoint_valid: Array,
    waypoint_counts: Array,
    found: Array,
    /,
) -> tuple[Array, Array]:
    dtype = waypoints.dtype
    agent_count = waypoints.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    one_i = jnp.int32(1)
    max_wp = jnp.max(jnp.where(found, waypoint_counts, jnp.int32(0)))

    init_ok = found
    init_min = jnp.full((agent_count,), inf, dtype=dtype)

    def cond_fn(carry: tuple[Array, Array, Array]) -> Array:
        k, _, _ = carry
        return k < max_wp

    def body_fn(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        k, ok_acc, min_acc = carry
        wp_k = waypoints[:, k, :]
        pt_active = found & waypoint_valid[:, k]
        pt_dom = _floor_band_valid(plan.policy, wp_k) & _enclosure_points_valid(
            plan, wp_k, pt_active
        )
        ok_acc = ok_acc & ((~pt_active) | pt_dom)

        k_next = jnp.minimum(k + one_i, jnp.int32(waypoints.shape[1] - 1))
        wp_next = waypoints[:, k_next, :]
        seg_active = found & (k + one_i < waypoint_counts) & waypoint_valid[:, k_next]
        seg_ok = _validate_segments(plan, active_obstacles, wp_k, wp_next, seg_active)
        ok_acc = ok_acc & ((~seg_active) | seg_ok)

        # Single batched point_distance query for waypoint k and segment midpoint.
        mid = jnp.asarray(0.5, dtype=dtype) * (wp_k + wp_next)
        pair_pts = jnp.stack((wp_k, mid), axis=1)
        pair_mask = jnp.stack((pt_active, seg_active), axis=1)
        safe_pair = jnp.where(pair_mask[..., None], pair_pts, jnp.zeros_like(pair_pts))
        pd = active_obstacles.point_distance(safe_pair, query_filter=plan.obstacle_filter)
        pair_clr = jnp.where(pair_mask & pd.valid, pd.signed_distance, inf)
        min_acc = jnp.minimum(min_acc, jnp.min(pair_clr, axis=-1))
        return k + one_i, ok_acc, min_acc

    _, collision_free, min_clr = jax.lax.while_loop(
        cond_fn, body_fn, (jnp.int32(0), init_ok, init_min)
    )
    min_clearance_m = jnp.where(found & jnp.isfinite(min_clr), min_clr, zero)
    return collision_free, min_clearance_m


@checked
def plan_bvh_rrt_trajectories(
    plan: BVHMobilityPlan,
    starts: ConvertibleToArray,
    goals: ConvertibleToArray,
    key: PRNGKey,
    /,
    *,
    scene_poses: ConvertibleToArray | None = None,
) -> BVHMobilityResult:
    """Plan batched collision-free trajectories using pure-JAX BVH RRT.

    Parameters
    ----------
    plan:
        Bound ``BVHMobilityPlan`` owning the obstacle BVH, optional terrain
        query, optional watertight indoor enclosure mesh, and mobility policy.
    starts:
        Start positions of shape ``(num_agents, 3)``.
    goals:
        Goal positions of shape ``(num_agents, 3)``.
    key:
        Typed JAX PRNG key created with ``jax.random.key``.
    scene_poses:
        Optional dynamic actor poses ``(actor_count, 7)`` used to refit the
        obstacle BVH before planning.
    """
    scope = Scope()
    starts_arr = as_array(
        starts, Float64[MobilityAgentDim, Literal[3]], "starts", scope=scope
    )
    goals_arr = as_array(
        goals, Float64[MobilityAgentDim, Literal[3]], "goals", scope=scope
    )

    if scene_poses is not None:
        raw_poses = jnp.asarray(scene_poses, dtype=jnp.float64)
        poses_finite = jnp.all(jnp.isfinite(raw_poses))
        active_obstacles = plan.obstacle_query.refit(raw_poses)
    else:
        poses_finite = jnp.asarray(True, dtype=jnp.bool_)
        active_obstacles = plan.obstacle_query

    # Validate starts and goals in one batched call (native winding when concrete).
    agent_count = starts_arr.shape[0]
    endpoints = jnp.concatenate((starts_arr, goals_arr), axis=0)
    endpoints_proj, endpoints_dom_ok = _project_domain_points(plan, endpoints)
    endpoints_obs_ok = _check_points_obstacle_free(
        plan, active_obstacles, endpoints_proj, endpoints_dom_ok & poses_finite
    )
    starts_proj = endpoints_proj[:agent_count]
    goals_proj = endpoints_proj[agent_count:]
    endpoints_ok = endpoints_obs_ok[:agent_count] & endpoints_obs_ok[agent_count:]

    nodes, parents, goal_parents, found_raw, iters_used = _run_batched_rrt(
        plan, active_obstacles, starts_proj, goals_proj, endpoints_ok, key
    )

    waypoints, wp_times, wp_valid, wp_counts, path_found = jax.vmap(
        lambda nd, pr, gp, gl, fd: _extract_single_path(
            nd,
            pr,
            gp,
            gl,
            fd,
            plan.policy.max_waypoints,
            plan.policy.speed_mps,
        )
    )(nodes, parents, goal_parents, goals_proj, found_raw)

    collision_free, min_clearance_m = _audit_extracted_paths(
        plan, active_obstacles, waypoints, wp_valid, wp_counts, path_found
    )

    return BVHMobilityResult(
        waypoints=waypoints,
        waypoint_times=wp_times,
        waypoint_valid=wp_valid,
        waypoint_counts=wp_counts,
        path_found=path_found,
        min_clearance_m=min_clearance_m,
        iterations_used=iters_used,
        collision_free=collision_free,
        plan_id=plan.plan_id,
    )


# ---------------------------------------------------------------------------
# Tangent-aligned FrameTransformTimeline conversion
# ---------------------------------------------------------------------------


def _tangent_rotation_matrix(tangent: np.ndarray, /) -> np.ndarray:
    """Right-handed zero-roll SO(3) rotation aligning local +x to ``tangent``."""
    norm = float(np.linalg.norm(tangent))
    if norm <= _ZERO_STEP_TOL:
        return np.eye(3, dtype=np.float64)
    x_axis = tangent / norm
    horiz = float(math.hypot(float(x_axis[0]), float(x_axis[1])))
    if horiz > 1.0e-12:
        y_axis = np.asarray(
            (-float(x_axis[1]) / horiz, float(x_axis[0]) / horiz, 0.0),
            dtype=np.float64,
        )
    else:
        y_axis = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / float(np.linalg.norm(z_axis))
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / float(np.linalg.norm(y_axis))
    return np.column_stack((x_axis, y_axis, z_axis))


def _resample_agent_trajectory(
    waypoints: np.ndarray, times: np.ndarray, count: int, sample_count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = waypoints[:count]
    ts = times[:count]
    if count == 1 or float(ts[-1] - ts[0]) <= _ZERO_STEP_TOL:
        sample_times = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
        positions = np.broadcast_to(pts[0], (sample_count, 3)).copy()
        rotations = np.broadcast_to(
            np.eye(3, dtype=np.float64), (sample_count, 3, 3)
        ).copy()
        return sample_times, positions, rotations

    sample_times = np.linspace(
        float(ts[0]), float(ts[-1]), sample_count, dtype=np.float64
    )
    positions = np.empty((sample_count, 3), dtype=np.float64)
    rotations = np.empty((sample_count, 3, 3), dtype=np.float64)
    for i, tau in enumerate(sample_times):
        seg = int(np.clip(np.searchsorted(ts, tau, side="right") - 1, 0, count - 2))
        dt = float(ts[seg + 1] - ts[seg])
        alpha = (
            float(np.clip((float(tau) - float(ts[seg])) / dt, 0.0, 1.0))
            if dt > 0.0
            else 0.0
        )
        positions[i] = (1.0 - alpha) * pts[seg] + alpha * pts[seg + 1]
        rotations[i] = _tangent_rotation_matrix(pts[seg + 1] - pts[seg])
    return sample_times, positions, rotations


@checked
def trajectories_to_frame_timelines(
    result: BVHMobilityResult,
    /,
    *,
    source_frame: str = "agent",
    target_frame: str = "world",
    sample_count: int = 32,
    calibration_id: str = "bvh-mobility",
) -> tuple[FrameTransformTimeline, ...]:
    """Convert valid planned agent paths into tangent-aligned ``FrameTransformTimeline``s."""
    src = canonical_identifier(source_frame, "source_frame")
    tgt = canonical_identifier(target_frame, "target_frame")
    if src == tgt:
        raise ValueError("source_frame and target_frame must be distinct.")
    cal = canonical_identifier(calibration_id, "calibration_id")
    samples = positive_integer(sample_count, "sample_count")
    if samples < 2:
        raise ValueError("sample_count must be at least 2.")

    waypoints_h = np.asarray(jax.device_get(result.waypoints), dtype=np.float64)
    times_h = np.asarray(jax.device_get(result.waypoint_times), dtype=np.float64)
    counts_h = np.asarray(jax.device_get(result.waypoint_counts), dtype=np.int32)
    found_h = np.asarray(jax.device_get(result.path_found), dtype=np.bool_)
    free_h = np.asarray(jax.device_get(result.collision_free), dtype=np.bool_)

    timelines: list[FrameTransformTimeline] = []
    for agent_idx in range(waypoints_h.shape[0]):
        count = int(counts_h[agent_idx])
        if not (bool(found_h[agent_idx]) and bool(free_h[agent_idx]) and count >= 1):
            continue
        sample_times, positions, rotations = _resample_agent_trajectory(
            waypoints_h[agent_idx], times_h[agent_idx], count, samples
        )
        time_axis = SampleTimeAxis("mobility_time", sample_times, SECOND)
        frames = tuple(RigidFrame(rotations[i], positions[i]) for i in range(samples))
        timelines.append(FrameTransformTimeline(src, tgt, time_axis, frames, cal))
    return tuple(timelines)


__all__ = [
    "BVHMobilityPlan",
    "BVHMobilityPolicy",
    "BVHMobilityResult",
    "MobilityAgentDim",
    "MobilityDomainMode",
    "MobilityWaypointDim",
    "plan_bvh_rrt_trajectories",
    "trajectories_to_frame_timelines",
]
