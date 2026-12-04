#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Wave-agnostic high-frequency ray-path discovery and Fermat refinement core.

Shared by electromagnetic and acoustic propagation solvers:
- Deterministic Fibonacci-sphere direction lattices;
- Shooting-and-Bouncing Rays (SBR) + aimed LoS + wedge-capsule diffraction
  seeding + FNV-1a 64-bit deduplication + farthest-point look-anchor face-sequence
  caching;
- Exact N-bounce specular image-method refinement + exact 1st-order Keller-cone
  diffraction point + visibility verification;
- Exact analytical implicit differentiation of Fermat's stationary-action
  equation ``grad_u L(u; theta) = 0`` via ``phydrax._custom_root.custom_root``
  and ``phydrax.linalg`` (zero unrolled solver loops, zero explicit inverses).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._bvh_native import (
    bvh_sbr_keller_discover,
    native_point_queries,
    SbrKellerDiscovery,
)
from .._custom_root import custom_root
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._jax_config import x64_enabled
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSystem,
    solve as linalg_solve,
)
from ..typing import (
    Bool,
    checked,
    Dim,
    Float64,
    Int32,
    parse,
    Scalar,
    Size,
    UInt64,
)
from ._triangle_ray import (
    intersect_triangle_rays,
    prepare_triangle_ray_query,
    PreparedTriangleRayQuery,
    TriangleRayGeometryState,
    TriangleRayIntersectionStatus,
    TriangleRayQueryPlan,
)
from ._wedges import WedgeTopology


type FermatDerivativeMode = Literal[
    "detached",
    "implicit-fermat",
    "smooth-visibility",
]


class PathInteractionKind(IntEnum):
    """Canonical physical interaction type along a high-frequency wave path."""

    EMISSION = 0
    SPECULAR = 1
    DIFFRACTION = 2
    DIFFUSE = 3
    TRANSMISSION = 4
    VOLUMETRIC_ENTRY = 5
    VOLUMETRIC_EXIT = 6
    METASURFACE = 7
    RECEPTION = 8


class PathRejectionReason(IntEnum):
    """Explicit reason a candidate path was rejected during Fermat refinement."""

    VALID = 0
    INVALID_CANDIDATE = 1
    DEGENERATE_GEOMETRY = 2
    OUTSIDE_SUPPORT = 3
    OCCLUDED = 4
    NONCONVERGED = 5
    VISIBILITY_UNRESOLVED = 6


class PathDim(Dim, minimum=1):
    """Fixed candidate path capacity (``max_paths``)."""


class PathInteractionDim(Dim, minimum=0):
    """Fixed intermediate interaction capacity (``max_bounces``)."""


class PathVertexDim(Dim, minimum=2):
    """Fixed vertex chain capacity (``max_bounces + 2``)."""


class PathSegmentDim(Dim, minimum=1):
    """Fixed segment chain capacity (``max_bounces + 1``)."""


_FNV1A_OFFSET_BASIS = 14695981039346656037
_FNV1A_PRIME = 1099511628211
_UINT64_MASK = (1 << 64) - 1


def _strict_bool(value: bool, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


def fibonacci_sphere_directions(
    count: int, /, *, dtype: DTypeLike = jnp.float64
) -> Array:
    """Return ``count`` deterministic unit directions on ``S^2`` via a Fibonacci lattice."""
    n = positive_integer(count, "count")
    dt = jnp.dtype(dtype)
    if not jnp.issubdtype(dt, jnp.floating):
        raise TypeError("dtype must be a floating dtype.")
    indices = np.arange(n, dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - (2.0 * indices + 1.0) / float(n)
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden_angle * indices
    dirs = np.stack((np.cos(theta) * radius, np.sin(theta) * radius, z), axis=-1)
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs = dirs / np.where(norms > 0.0, norms, 1.0)
    return jnp.asarray(dirs, dtype=dt)


def _fnv1a_path_hash(
    bounce_count: int,
    kinds: tuple[int, ...],
    faces: tuple[int, ...],
    edges: tuple[int, ...],
) -> int:
    h = _FNV1A_OFFSET_BASIS
    tokens = (bounce_count, *kinds, *faces, *edges)
    for token in tokens:
        val = int(token) & _UINT64_MASK
        for shift in range(0, 64, 8):
            h ^= (val >> shift) & 0xFF
            h = (h * _FNV1A_PRIME) & _UINT64_MASK
    return h


@final
class PathDiscoveryPolicy(StrictModule, NonTrainableState):
    """Policy governing deterministic SBR, LoS, diffraction seeding, and caching."""

    max_bounces: int = eqx.field(static=True)
    max_paths: int = eqx.field(static=True)
    num_rays: int = eqx.field(static=True)
    include_los: bool = eqx.field(static=True)
    include_specular: bool = eqx.field(static=True)
    include_diffraction: bool = eqx.field(static=True)
    rx_capture_radius: float = eqx.field(static=True)
    edge_capsule_radius: float = eqx.field(static=True)
    anchor_radius: float = eqx.field(static=True)
    visibility_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_bounces: int = 3,
        max_paths: int = 64,
        num_rays: int = 256,
        include_los: bool = True,
        include_specular: bool = True,
        include_diffraction: bool = True,
        rx_capture_radius: float = 0.25,
        edge_capsule_radius: float = 0.25,
        anchor_radius: float = 0.0,
        visibility_tolerance: float = 1.0e-6,
    ) -> None:
        if isinstance(max_bounces, bool) or not isinstance(
            max_bounces, (int, np.integer)
        ):
            raise TypeError("max_bounces must be an integer.")
        mb = int(max_bounces)
        if mb < 0:
            raise ValueError("max_bounces must be non-negative.")
        mp = positive_integer(max_paths, "max_paths")
        nr = positive_integer(num_rays, "num_rays")
        los = _strict_bool(include_los, "include_los")
        spec = _strict_bool(include_specular, "include_specular")
        diff = _strict_bool(include_diffraction, "include_diffraction")
        rx_r = positive_finite_float(rx_capture_radius, "rx_capture_radius")
        edge_r = positive_finite_float(edge_capsule_radius, "edge_capsule_radius")
        anc_r = finite_real_scalar(anchor_radius, "anchor_radius")
        if anc_r < 0.0:
            raise ValueError("anchor_radius must be non-negative.")
        vis_tol = positive_finite_float(visibility_tolerance, "visibility_tolerance")
        self.max_bounces = mb
        self.max_paths = mp
        self.num_rays = nr
        self.include_los = los
        self.include_specular = spec
        self.include_diffraction = diff
        self.rx_capture_radius = rx_r
        self.edge_capsule_radius = edge_r
        self.anchor_radius = anc_r
        self.visibility_tolerance = vis_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "path-discovery-policy",
                "max_bounces": mb,
                "max_paths": mp,
                "num_rays": nr,
                "include_los": los,
                "include_specular": spec,
                "include_diffraction": diff,
                "rx_capture_radius": rx_r,
                "edge_capsule_radius": edge_r,
                "anchor_radius": anc_r,
                "visibility_tolerance": vis_tol,
            }
        )


@final
class PathDiscoveryPlan(StrictModule, NonTrainableState):
    """Discovery plan with optional farthest-point look-anchor face-sequence cache."""

    policy: PathDiscoveryPolicy
    anchor_tx_positions: Array | None
    anchor_rx_positions: Array | None
    anchor_bounce_counts: Array | None
    anchor_interaction_kinds: Array | None
    anchor_face_indices: Array | None
    anchor_edge_indices: Array | None
    anchor_valid_mask: Array | None
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        policy: PathDiscoveryPolicy = PathDiscoveryPolicy(),
        /,
        *,
        anchor_tx_positions: ArrayLike | None = None,
        anchor_rx_positions: ArrayLike | None = None,
        anchor_bounce_counts: ArrayLike | None = None,
        anchor_interaction_kinds: ArrayLike | None = None,
        anchor_face_indices: ArrayLike | None = None,
        anchor_edge_indices: ArrayLike | None = None,
        anchor_valid_mask: ArrayLike | None = None,
    ) -> None:
        anchor_fields = (
            anchor_tx_positions,
            anchor_rx_positions,
            anchor_bounce_counts,
            anchor_interaction_kinds,
            anchor_face_indices,
            anchor_edge_indices,
            anchor_valid_mask,
        )
        present = [item is not None for item in anchor_fields]
        if any(present) and not all(present):
            raise ValueError(
                "Look-anchor cache fields must either all be provided or all be None."
            )
        self.policy = policy
        if all(present):
            tx_a = jnp.asarray(anchor_tx_positions, dtype=jnp.float64)
            rx_a = jnp.asarray(anchor_rx_positions, dtype=jnp.float64)
            bc_a = jnp.asarray(anchor_bounce_counts, dtype=jnp.int32)
            ik_a = jnp.asarray(anchor_interaction_kinds, dtype=jnp.int32)
            fi_a = jnp.asarray(anchor_face_indices, dtype=jnp.int32)
            ei_a = jnp.asarray(anchor_edge_indices, dtype=jnp.int32)
            vm_a = jnp.asarray(anchor_valid_mask, dtype=jnp.bool_)
            n_anc = tx_a.shape[0]
            if (
                tx_a.ndim != 2
                or tx_a.shape != (n_anc, 3)
                or rx_a.shape != (n_anc, 3)
                or bc_a.ndim != 2
                or bc_a.shape[0] != n_anc
                or vm_a.shape != bc_a.shape
                or ik_a.shape != (*bc_a.shape, policy.max_bounces)
                or fi_a.shape != (*bc_a.shape, policy.max_bounces)
                or ei_a.shape != (*bc_a.shape, policy.max_bounces)
            ):
                raise ValueError("Look-anchor cache arrays have incompatible shapes.")
            self.anchor_tx_positions = tx_a
            self.anchor_rx_positions = rx_a
            self.anchor_bounce_counts = bc_a
            self.anchor_interaction_kinds = ik_a
            self.anchor_face_indices = fi_a
            self.anchor_edge_indices = ei_a
            self.anchor_valid_mask = vm_a
            anchor_fp: object = array_tree_fingerprint(
                {
                    "tx": np.asarray(tx_a),
                    "rx": np.asarray(rx_a),
                    "faces": np.asarray(fi_a),
                    "edges": np.asarray(ei_a),
                }
            )
        else:
            self.anchor_tx_positions = None
            self.anchor_rx_positions = None
            self.anchor_bounce_counts = None
            self.anchor_interaction_kinds = None
            self.anchor_face_indices = None
            self.anchor_edge_indices = None
            self.anchor_valid_mask = None
            anchor_fp = None
        self.plan_id = canonical_fingerprint(
            {
                "kind": "path-discovery-plan",
                "policy_id": policy.policy_id,
                "anchors": anchor_fp,
            }
        )


@final
class PathCandidateTopology(StrictModule, NonTrainableState):
    """Fixed-capacity padded interaction chains produced by wave path discovery."""

    __strict_contract__ = True

    vertices: Float64[PathDim, PathVertexDim, Literal[3]]
    normals: Float64[PathDim, PathInteractionDim, Literal[3]]
    face_indices: Int32[PathDim, PathInteractionDim]
    edge_indices: Int32[PathDim, PathInteractionDim]
    interaction_kinds: Int32[PathDim, PathInteractionDim]
    object_indices: Int32[PathDim, PathInteractionDim]
    valid_mask: Bool[PathDim]
    bounce_counts: Int32[PathDim]
    path_hashes: UInt64[PathDim]
    valid_path_count: Int32[Scalar]
    total_discovered_count: Int32[Scalar]
    discovery_overflow: Bool[Scalar]
    truncation_status: Int32[Scalar]
    max_paths: Size[PathDim] = eqx.field(static=True)
    max_bounces: Size[PathInteractionDim] = eqx.field(static=True)


@final
class FermatStationPlan(StrictModule, NonTrainableState):
    """Configuration for exact Fermat stationary-path refinement and AD."""

    derivative_mode: FermatDerivativeMode = eqx.field(static=True)
    barycentric_tolerance: float = eqx.field(static=True)
    visibility_tolerance: float = eqx.field(static=True)
    smooth_visibility_temperature: float = eqx.field(static=True)
    max_newton_iterations: int = eqx.field(static=True)
    stationarity_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        derivative_mode: FermatDerivativeMode = "implicit-fermat",
        barycentric_tolerance: float = 1.0e-7,
        visibility_tolerance: float = 1.0e-6,
        smooth_visibility_temperature: float = 1.0e-2,
        max_newton_iterations: int = 8,
        stationarity_tolerance: float = 1.0e-10,
    ) -> None:
        mode_ = parse(derivative_mode, FermatDerivativeMode, "derivative_mode")
        b_tol = finite_real_scalar(barycentric_tolerance, "barycentric_tolerance")
        if b_tol < 0.0:
            raise ValueError("barycentric_tolerance must be non-negative.")
        v_tol = positive_finite_float(visibility_tolerance, "visibility_tolerance")
        temp = positive_finite_float(
            smooth_visibility_temperature, "smooth_visibility_temperature"
        )
        max_it = positive_integer(max_newton_iterations, "max_newton_iterations")
        stat_tol = positive_finite_float(stationarity_tolerance, "stationarity_tolerance")
        self.derivative_mode = mode_
        self.barycentric_tolerance = b_tol
        self.visibility_tolerance = v_tol
        self.smooth_visibility_temperature = temp
        self.max_newton_iterations = max_it
        self.stationarity_tolerance = stat_tol
        self.plan_id = canonical_fingerprint(
            {
                "kind": "fermat-station-plan",
                "derivative_mode": mode_,
                "barycentric_tolerance": b_tol,
                "visibility_tolerance": v_tol,
                "smooth_visibility_temperature": temp,
                "max_newton_iterations": max_it,
                "stationarity_tolerance": stat_tol,
            }
        )


@final
class RefinedWavePaths(StrictModule, NonTrainableState):
    """Exact Fermat-refined wave paths with visibility, residual, and AD support."""

    __strict_contract__ = True

    vertices: Float64[PathDim, PathVertexDim, Literal[3]]
    normals: Float64[PathDim, PathInteractionDim, Literal[3]]
    path_lengths: Float64[PathDim]
    segment_lengths: Float64[PathDim, PathSegmentDim]
    segment_directions: Float64[PathDim, PathSegmentDim, Literal[3]]
    face_indices: Int32[PathDim, PathInteractionDim]
    edge_indices: Int32[PathDim, PathInteractionDim]
    interaction_kinds: Int32[PathDim, PathInteractionDim]
    object_indices: Int32[PathDim, PathInteractionDim]
    bounce_counts: Int32[PathDim]
    valid_mask: Bool[PathDim]
    visibility_weights: Float64[PathDim]
    fermat_residual_norms: Float64[PathDim]
    rejection_reasons: Int32[PathDim]
    valid_path_count: Int32[Scalar]
    max_paths: Size[PathDim] = eqx.field(static=True)
    max_bounces: Size[PathInteractionDim] = eqx.field(static=True)


def _as_any_hit_query(prepared: PreparedTriangleRayQuery, /) -> PreparedTriangleRayQuery:
    if prepared.hit_mode == "any":
        return prepared
    return PreparedTriangleRayQuery(
        prepared.triangles,
        prepared.entity_ids,
        prepared.bvh,
        prepared.reference_geometry,
        prepared.leaf_size,
        prepared.traversal_stack_capacity,
        prepared.acceleration,
        prepared.determinant_tolerance,
        prepared.barycentric_tolerance,
        prepared.forward_tolerance,
        prepared.tie_tolerance,
        prepared.precision_mode,
        "any",
        prepared.max_traversal_steps,
        prepared.triangle_count,
        prepared.vertex_count,
        prepared.node_count,
        prepared.required_stack_capacity,
        prepared.exact_when_successful,
        prepared.exhaustive_reference,
        prepared.storage_bytes,
        f"{prepared.prepared_id}:any",
    )


def _keller_diffraction_parameter_host(
    tx: np.ndarray,
    rx: np.ndarray,
    edge_start: np.ndarray,
    edge_axis: np.ndarray,
    edge_length: float,
) -> float:
    rel_tx = tx - edge_start
    rel_rx = rx - edge_start
    z_tx = float(np.dot(rel_tx, edge_axis))
    z_rx = float(np.dot(rel_rx, edge_axis))
    r_tx = float(np.linalg.norm(rel_tx - z_tx * edge_axis))
    r_rx = float(np.linalg.norm(rel_rx - z_rx * edge_axis))
    denom = r_tx + r_rx
    z_star = (
        0.5 * (z_tx + z_rx) if denom <= 1.0e-15 else (r_rx * z_tx + r_tx * z_rx) / denom
    )
    return z_star / edge_length


def _specular_image_chain_host(
    tx: np.ndarray,
    rx: np.ndarray,
    tri_verts: np.ndarray,
    tri_normals: np.ndarray,
    face_seq: tuple[int, ...],
    bary_tol: float,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Exact N-bounce specular mirror-image refinement on host arrays."""
    k = len(face_seq)
    images = np.empty((k + 1, 3), dtype=np.float64)
    images[0] = tx
    for idx, f_idx in enumerate(face_seq):
        a = tri_verts[f_idx, 0]
        n = tri_normals[f_idx]
        images[idx + 1] = images[idx] - 2.0 * float(np.dot(images[idx] - a, n)) * n

    pts = np.empty((k, 3), dtype=np.float64)
    norms = np.empty((k, 3), dtype=np.float64)
    q = rx
    for idx in range(k - 1, -1, -1):
        f_idx = face_seq[idx]
        v0, v1, v2 = tri_verts[f_idx]
        n = tri_normals[f_idx]
        seg = images[idx + 1] - q
        denom = float(np.dot(seg, n))
        if abs(denom) <= 1.0e-14:
            return False, pts, norms
        t = float(np.dot(v0 - q, n)) / denom
        if t <= 1.0e-9 or t >= 1.0 - 1.0e-9:
            return False, pts, norms
        p = q + t * seg
        e1 = v1 - v0
        e2 = v2 - v0
        rel = p - v0
        d00 = float(np.dot(e1, e1))
        d01 = float(np.dot(e1, e2))
        d11 = float(np.dot(e2, e2))
        d20 = float(np.dot(rel, e1))
        d21 = float(np.dot(rel, e2))
        gram = d00 * d11 - d01 * d01
        if abs(gram) <= 1.0e-24:
            return False, pts, norms
        u = (d11 * d20 - d01 * d21) / gram
        v = (d00 * d21 - d01 * d20) / gram
        if u < -bary_tol or v < -bary_tol or u + v > 1.0 + bary_tol:
            return False, pts, norms
        pts[idx] = p
        norms[idx] = n
        q = p
    return True, pts, norms


def _segments_clear_host(
    any_query: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    chain: np.ndarray,
    vis_tol: float,
) -> bool:
    starts = chain[:-1]
    ends = chain[1:]
    deltas = ends - starts
    lengths = np.linalg.norm(deltas, axis=-1)
    if np.any(lengths <= 2.0 * vis_tol):
        return False
    unit = deltas / lengths[:, None]
    origins = starts + vis_tol * unit
    max_d = lengths - 2.0 * vis_tol
    res = intersect_triangle_rays(
        any_query, origins, unit, geometry=geometry, max_distances=max_d
    )
    status = np.asarray(res.status)
    if np.any(status == TriangleRayIntersectionStatus.SUCCESS):
        return False
    incomplete = status[status != TriangleRayIntersectionStatus.MISS]
    if incomplete.size:
        reason = TriangleRayIntersectionStatus(int(incomplete[0])).name
        raise RuntimeError(f"Path visibility could not be established: {reason}.")
    return True


def _seed_anchor_candidates(
    plan: PathDiscoveryPlan,
    tx: np.ndarray,
    rx: np.ndarray,
    tri_verts: np.ndarray,
    tri_normals: np.ndarray,
    wedges: WedgeTopology | None,
    obj_ids: np.ndarray,
    candidates: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        tuple[np.ndarray, np.ndarray, tuple[int, ...]],
    ],
) -> None:
    if (
        plan.anchor_tx_positions is None
        or plan.anchor_rx_positions is None
        or plan.anchor_bounce_counts is None
        or plan.anchor_interaction_kinds is None
        or plan.anchor_face_indices is None
        or plan.anchor_edge_indices is None
        or plan.anchor_valid_mask is None
    ):
        return
    a_tx = np.asarray(plan.anchor_tx_positions, dtype=np.float64)
    a_rx = np.asarray(plan.anchor_rx_positions, dtype=np.float64)
    dists = np.linalg.norm(a_tx - tx[None, :], axis=-1) + np.linalg.norm(
        a_rx - rx[None, :], axis=-1
    )
    if plan.policy.anchor_radius > 0.0:
        selected = np.flatnonzero(dists <= plan.policy.anchor_radius)
        if selected.size == 0:
            selected = np.asarray([int(np.argmin(dists))], dtype=np.int32)
    else:
        selected = np.asarray([int(np.argmin(dists))], dtype=np.int32)

    bc_all = np.asarray(plan.anchor_bounce_counts, dtype=np.int32)
    ik_all = np.asarray(plan.anchor_interaction_kinds, dtype=np.int32)
    fi_all = np.asarray(plan.anchor_face_indices, dtype=np.int32)
    ei_all = np.asarray(plan.anchor_edge_indices, dtype=np.int32)
    vm_all = np.asarray(plan.anchor_valid_mask, dtype=np.bool_)

    edge_start = (
        np.asarray(wedges.edge_start, dtype=np.float64)
        if wedges is not None and wedges.edge_count > 0
        else None
    )
    edge_axis = (
        np.asarray(wedges.edge_axis, dtype=np.float64)
        if wedges is not None and wedges.edge_count > 0
        else None
    )
    edge_len = (
        np.asarray(wedges.edge_length, dtype=np.float64)
        if wedges is not None and wedges.edge_count > 0
        else None
    )
    edge_n0 = (
        np.asarray(wedges.normal_zero, dtype=np.float64)
        if wedges is not None and wedges.edge_count > 0
        else None
    )
    edge_nn = (
        np.asarray(wedges.normal_n, dtype=np.float64)
        if wedges is not None and wedges.edge_count > 0
        else None
    )
    edge_free = (
        np.asarray(wedges.is_free_edge, dtype=np.bool_)
        if wedges is not None and wedges.edge_count > 0
        else None
    )

    for a_idx in selected.tolist():
        for slot in range(bc_all.shape[1]):
            if not bool(vm_all[a_idx, slot]):
                continue
            b = int(bc_all[a_idx, slot])
            # Direct visibility must be established at the current endpoints.
            if b == 0:
                continue
            kinds = tuple(int(v) for v in ik_all[a_idx, slot, :b])
            faces = tuple(int(v) for v in fi_all[a_idx, slot, :b])
            edges = tuple(int(v) for v in ei_all[a_idx, slot, :b])
            key = (b, kinds, faces, edges)
            if key in candidates:
                continue
            if all(k == int(PathInteractionKind.SPECULAR) for k in kinds):
                ok, pts, norms = _specular_image_chain_host(
                    tx, rx, tri_verts, tri_normals, faces, 1.0e-5
                )
                if ok:
                    objs = tuple(int(obj_ids[f]) for f in faces)
                    candidates[key] = (pts, norms, objs)
            elif (
                b == 1
                and kinds[0] == int(PathInteractionKind.DIFFRACTION)
                and edge_start is not None
                and edge_axis is not None
                and edge_len is not None
                and edge_n0 is not None
                and edge_nn is not None
                and edge_free is not None
                and 0 <= edges[0] < edge_start.shape[0]
            ):
                e = edges[0]
                s = _keller_diffraction_parameter_host(
                    tx, rx, edge_start[e], edge_axis[e], float(edge_len[e])
                )
                if -1.0e-5 <= s <= 1.0 + 1.0e-5:
                    s_c = min(max(s, 0.0), 1.0)
                    p_d = edge_start[e] + (s_c * float(edge_len[e])) * edge_axis[e]
                    n_ext = _wedge_exterior_direction_host(
                        edge_axis[e], edge_n0[e], edge_nn[e], bool(edge_free[e])
                    )
                    f0 = faces[0]
                    obj_val = int(obj_ids[f0]) if 0 <= f0 < obj_ids.shape[0] else -1
                    candidates[key] = (p_d[None, :], n_ext[None, :], (obj_val,))


def _discover_sbr_specular_sequences(
    prepared: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    tx: np.ndarray,
    rx: np.ndarray,
    policy: PathDiscoveryPolicy,
    tri_verts: np.ndarray,
    tri_normals: np.ndarray,
    obj_ids: np.ndarray,
    any_query: PreparedTriangleRayQuery,
    candidates: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        tuple[np.ndarray, np.ndarray, tuple[int, ...]],
    ],
) -> None:
    if not policy.include_specular or policy.max_bounces < 1:
        return
    dirs = np.array(
        fibonacci_sphere_directions(policy.num_rays, dtype=jnp.float64),
        dtype=np.float64,
        copy=True,
    )
    origins = np.broadcast_to(tx[None, :], dirs.shape).copy()
    active = np.ones((policy.num_rays,), dtype=np.bool_)
    visited_faces = np.full((policy.num_rays, policy.max_bounces), -1, dtype=np.int32)
    seen_sequences: set[tuple[int, ...]] = set()
    eps_nudge = policy.visibility_tolerance

    for bounce in range(policy.max_bounces):
        if not np.any(active):
            break
        active_idx = np.flatnonzero(active)
        res = intersect_triangle_rays(
            prepared, origins[active_idx], dirs[active_idx], geometry=geometry
        )
        ok = np.asarray(res.successful, dtype=np.bool_)
        hit_tri = np.asarray(res.triangle_indices, dtype=np.int32)
        hit_pts = np.asarray(res.intersection.points, dtype=np.float64)
        hit_n = np.asarray(res.oriented_normals, dtype=np.float64)

        next_active = np.zeros_like(active)
        for local_i, ray_i in enumerate(active_idx.tolist()):
            if not bool(ok[local_i]):
                continue
            f_idx = int(hit_tri[local_i])
            visited_faces[ray_i, bounce] = f_idx
            seq = tuple(int(v) for v in visited_faces[ray_i, : bounce + 1])
            seen_sequences.add(seq)
            n = hit_n[local_i]
            d_in = dirs[ray_i]
            if float(np.dot(d_in, n)) > 0.0:
                n = -n
            d_out = d_in - 2.0 * float(np.dot(d_in, n)) * n
            d_out_norm = float(np.linalg.norm(d_out))
            if d_out_norm <= 0.0:
                continue
            d_out = d_out / d_out_norm
            origins[ray_i] = hit_pts[local_i] + eps_nudge * n
            dirs[ray_i] = d_out
            next_active[ray_i] = True
        active = next_active

    for seq in sorted(seen_sequences):
        b = len(seq)
        ok_img, pts, norms = _specular_image_chain_host(
            tx, rx, tri_verts, tri_normals, seq, 1.0e-6
        )
        if not ok_img:
            continue
        chain = np.vstack((tx[None, :], pts, rx[None, :]))
        if not _segments_clear_host(
            any_query, geometry, chain, policy.visibility_tolerance
        ):
            continue
        kinds = (int(PathInteractionKind.SPECULAR),) * b
        edges = (-1,) * b
        objs = tuple(int(obj_ids[f]) for f in seq)
        candidates[(b, kinds, seq, edges)] = (pts, norms, objs)


def _wedge_exterior_direction_host(
    edge_axis: np.ndarray,
    n0: np.ndarray,
    nn: np.ndarray,
    is_free_edge: bool,
) -> np.ndarray:
    """Exterior bisector pointing into free space away from a wedge or free edge."""
    if is_free_edge:
        # Outward co-normal in face_zero's plane: opposite inward tangent (n0 x axis).
        co_normal = np.cross(edge_axis, n0)
        c_norm = float(np.linalg.norm(co_normal))
        return co_normal / c_norm if c_norm > 1.0e-9 else n0
    bisector = n0 + nn
    b_norm = float(np.linalg.norm(bisector))
    if b_norm > 1.0e-9:
        return bisector / b_norm
    co_normal = np.cross(edge_axis, n0)
    c_norm = float(np.linalg.norm(co_normal))
    return co_normal / c_norm if c_norm > 1.0e-9 else n0


def _discover_diffraction_candidates(
    any_query: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    tx: np.ndarray,
    rx: np.ndarray,
    policy: PathDiscoveryPolicy,
    wedges: WedgeTopology | None,
    obj_ids: np.ndarray,
    candidates: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        tuple[np.ndarray, np.ndarray, tuple[int, ...]],
    ],
) -> None:
    if (
        not policy.include_diffraction
        or policy.max_bounces < 1
        or wedges is None
        or wedges.edge_count == 0
    ):
        return
    e_starts = np.asarray(wedges.edge_start, dtype=np.float64)
    e_axes = np.asarray(wedges.edge_axis, dtype=np.float64)
    e_lens = np.asarray(wedges.edge_length, dtype=np.float64)
    e_n0 = np.asarray(wedges.normal_zero, dtype=np.float64)
    e_nn = np.asarray(wedges.normal_n, dtype=np.float64)
    e_free = np.asarray(wedges.is_free_edge, dtype=np.bool_)
    e_f0 = np.asarray(wedges.face_zero_indices, dtype=np.int32)
    tol = policy.visibility_tolerance

    for e_idx in range(wedges.edge_count):
        s_star = _keller_diffraction_parameter_host(
            tx, rx, e_starts[e_idx], e_axes[e_idx], float(e_lens[e_idx])
        )
        if s_star < -1.0e-6 or s_star > 1.0 + 1.0e-6:
            continue
        s_clamped = min(max(s_star, 0.0), 1.0)
        p_d = e_starts[e_idx] + (s_clamped * float(e_lens[e_idx])) * e_axes[e_idx]
        n_ext = _wedge_exterior_direction_host(
            e_axes[e_idx], e_n0[e_idx], e_nn[e_idx], bool(e_free[e_idx])
        )
        p_probe = p_d + (2.0 * tol) * n_ext
        chain = np.vstack((tx[None, :], p_probe[None, :], rx[None, :]))
        if not _segments_clear_host(any_query, geometry, chain, tol):
            continue
        f0 = int(e_f0[e_idx])
        obj_val = int(obj_ids[f0]) if 0 <= f0 < obj_ids.shape[0] else -1
        key = (1, (int(PathInteractionKind.DIFFRACTION),), (f0,), (e_idx,))
        candidates[key] = (p_d[None, :], n_ext[None, :], (obj_val,))


def _pack_candidates(
    tx: np.ndarray,
    rx: np.ndarray,
    policy: PathDiscoveryPolicy,
    candidates: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        tuple[np.ndarray, np.ndarray, tuple[int, ...]],
    ],
) -> PathCandidateTopology:
    mp = policy.max_paths
    mb = policy.max_bounces
    ordered = sorted(
        (
            (_fnv1a_path_hash(b, kinds, faces, edges), b, kinds, faces, edges, payload)
            for (b, kinds, faces, edges), payload in candidates.items()
        ),
        key=lambda item: (item[1], item[0], item[3], item[4]),
    )
    total = len(ordered)
    kept = min(total, mp)
    overflow = total > mp

    verts = np.zeros((mp, mb + 2, 3), dtype=np.float64)
    norms = np.zeros((mp, mb, 3), dtype=np.float64)
    faces_arr = np.full((mp, mb), -1, dtype=np.int32)
    edges_arr = np.full((mp, mb), -1, dtype=np.int32)
    kinds_arr = np.full((mp, mb), -1, dtype=np.int32)
    objs_arr = np.full((mp, mb), -1, dtype=np.int32)
    valid = np.zeros((mp,), dtype=np.bool_)
    bounces = np.zeros((mp,), dtype=np.int32)
    hashes = np.zeros((mp,), dtype=np.uint64)

    for slot in range(kept):
        h_val, b, kinds, faces, edges, (pts, n_arr, objs) = ordered[slot]
        valid[slot] = True
        bounces[slot] = b
        hashes[slot] = np.uint64(h_val)
        verts[slot, 0] = tx
        if b > 0:
            verts[slot, 1 : b + 1] = pts
            norms[slot, :b] = n_arr
            faces_arr[slot, :b] = faces
            edges_arr[slot, :b] = edges
            kinds_arr[slot, :b] = kinds
            objs_arr[slot, :b] = objs
        verts[slot, b + 1] = rx

    return PathCandidateTopology(
        vertices=jnp.asarray(verts, dtype=jnp.float64),
        normals=jnp.asarray(norms, dtype=jnp.float64),
        face_indices=jnp.asarray(faces_arr, dtype=jnp.int32),
        edge_indices=jnp.asarray(edges_arr, dtype=jnp.int32),
        interaction_kinds=jnp.asarray(kinds_arr, dtype=jnp.int32),
        object_indices=jnp.asarray(objs_arr, dtype=jnp.int32),
        valid_mask=jnp.asarray(valid, dtype=jnp.bool_),
        bounce_counts=jnp.asarray(bounces, dtype=jnp.int32),
        path_hashes=jnp.asarray(hashes, dtype=jnp.uint64),
        valid_path_count=jnp.asarray(kept, dtype=jnp.int32),
        total_discovered_count=jnp.asarray(total, dtype=jnp.int32),
        discovery_overflow=jnp.asarray(overflow, dtype=jnp.bool_),
        truncation_status=jnp.asarray(1 if overflow else 0, dtype=jnp.int32),
        max_paths=mp,
        max_bounces=mb,
    )


def _try_native_sbr_keller(
    prepared: PreparedTriangleRayQuery,
    geom: TriangleRayGeometryState,
    tx: np.ndarray,
    rx: np.ndarray,
    policy: PathDiscoveryPolicy,
    tri_verts: np.ndarray,
    tri_normals: np.ndarray,
    obj_ids: np.ndarray,
    wedges: WedgeTopology | None,
    *,
    max_paths: int,
) -> SbrKellerDiscovery | None:
    if (
        prepared.acceleration != "bvh"
        or prepared.hit_mode != "closest"
        or prepared.triangle_count < 1
        or prepared.triangle_count > np.iinfo(np.int32).max // 3
        or geom.triangle_vertices.dtype != jnp.float64
        or not native_point_queries(prepared, geom)
        or not bool(np.asarray(geom.successful))
    ):
        return None
    if geom is prepared.reference_geometry:
        item_min = np.asarray(prepared.bvh.item_bbox_min, dtype=np.float64)
        item_max = np.asarray(prepared.bvh.item_bbox_max, dtype=np.float64)
    else:
        item_min = np.min(tri_verts, axis=1)
        item_max = np.max(tri_verts, axis=1)
    host_tree = (
        np.asarray(geom.bbox_min, dtype=np.float64),
        np.asarray(geom.bbox_max, dtype=np.float64),
        np.asarray(prepared.bvh.left, dtype=np.int64),
        np.asarray(prepared.bvh.right, dtype=np.int64),
        np.asarray(prepared.bvh.leaf_id, dtype=np.int64),
        np.asarray(prepared.bvh.leaf_items, dtype=np.int64),
        item_min,
        item_max,
    )
    flat_vertices = np.ascontiguousarray(tri_verts, dtype=np.float64).reshape((-1, 3))
    flat_faces = np.arange(3 * prepared.triangle_count, dtype=np.int32).reshape(
        (prepared.triangle_count, 3)
    )
    has_edges = (
        policy.include_diffraction
        and policy.max_bounces >= 1
        and wedges is not None
        and wedges.edge_count > 0
    )
    result = bvh_sbr_keller_discover(
        host_tree,
        flat_vertices,
        flat_faces,
        tx,
        rx,
        max_bounces=policy.max_bounces,
        max_paths=max_paths,
        num_rays=policy.num_rays,
        include_los=policy.include_los,
        include_specular=policy.include_specular,
        include_diffraction=policy.include_diffraction,
        visibility_tolerance=policy.visibility_tolerance,
        entity_ids=np.asarray(prepared.entity_ids, dtype=np.int32),
        face_object_ids=obj_ids,
        face_normals=tri_normals,
        stack_capacity=prepared.traversal_stack_capacity,
        max_traversal_steps=prepared.max_traversal_steps,
        determinant_tolerance=prepared.determinant_tolerance,
        barycentric_tolerance=prepared.barycentric_tolerance,
        forward_tolerance=prepared.forward_tolerance,
        tie_tolerance=prepared.tie_tolerance,
        edge_starts=(
            np.asarray(wedges.edge_start, dtype=np.float64)
            if has_edges and wedges is not None
            else None
        ),
        edge_axes=(
            np.asarray(wedges.edge_axis, dtype=np.float64)
            if has_edges and wedges is not None
            else None
        ),
        edge_lengths=(
            np.asarray(wedges.edge_length, dtype=np.float64)
            if has_edges and wedges is not None
            else None
        ),
        edge_normal_zero=(
            np.asarray(wedges.normal_zero, dtype=np.float64)
            if has_edges and wedges is not None
            else None
        ),
        edge_normal_n=(
            np.asarray(wedges.normal_n, dtype=np.float64)
            if has_edges and wedges is not None
            else None
        ),
        edge_is_free=(
            np.asarray(wedges.is_free_edge, dtype=np.uint8)
            if has_edges and wedges is not None
            else None
        ),
        edge_face_zero=(
            np.asarray(wedges.face_zero_indices, dtype=np.int32)
            if has_edges and wedges is not None
            else None
        ),
    )
    if result.unresolved_ray_status != 0:
        reason = TriangleRayIntersectionStatus(result.unresolved_ray_status).name
        raise RuntimeError(f"Path visibility could not be established: {reason}.")
    return result


@checked
def discover_wave_paths(
    mesh: PreparedTriangleRayQuery | TriangleRayQueryPlan,
    tx_position: ArrayLike,
    rx_position: ArrayLike,
    plan: PathDiscoveryPlan,
    /,
    *,
    wedges: WedgeTopology | None = None,
    face_object_ids: ArrayLike | None = None,
    geometry: TriangleRayGeometryState | None = None,
) -> PathCandidateTopology:
    """Discover deterministic LoS, SBR specular, and diffraction candidate paths."""
    if not x64_enabled():
        raise ValueError("Wave path discovery requires JAX x64 (float64/uint64).")
    prepared = (
        prepare_triangle_ray_query(mesh)
        if isinstance(mesh, TriangleRayQueryPlan)
        else mesh
    )
    geom = prepared.reference_geometry if geometry is None else geometry
    tx = np.asarray(tx_position, dtype=np.float64)
    rx = np.asarray(rx_position, dtype=np.float64)
    if tx.shape != (3,) or rx.shape != (3,):
        raise ValueError("tx_position and rx_position must have shape (3,).")
    if not (np.all(np.isfinite(tx)) and np.all(np.isfinite(rx))):
        raise ValueError("tx_position and rx_position must be finite.")
    if face_object_ids is None:
        obj_ids = np.asarray(prepared.entity_ids, dtype=np.int32)
    else:
        obj_ids = np.asarray(face_object_ids, dtype=np.int32)
        if obj_ids.shape != (prepared.triangle_count,):
            raise ValueError(
                f"face_object_ids must have shape ({prepared.triangle_count},)."
            )

    policy = plan.policy
    tri_verts = np.asarray(geom.triangle_vertices, dtype=np.float64)
    tri_normals = np.asarray(geom.normals, dtype=np.float64)

    native = _try_native_sbr_keller(
        prepared,
        geom,
        tx,
        rx,
        policy,
        tri_verts,
        tri_normals,
        obj_ids,
        wedges,
        max_paths=policy.max_paths,
    )
    if native is not None:
        if plan.anchor_tx_positions is None:
            return PathCandidateTopology(
                vertices=jnp.asarray(native.vertices, dtype=jnp.float64),
                normals=jnp.asarray(native.normals, dtype=jnp.float64),
                face_indices=jnp.asarray(native.face_indices, dtype=jnp.int32),
                edge_indices=jnp.asarray(native.edge_indices, dtype=jnp.int32),
                interaction_kinds=jnp.asarray(native.interaction_kinds, dtype=jnp.int32),
                object_indices=jnp.asarray(native.object_indices, dtype=jnp.int32),
                valid_mask=jnp.asarray(native.valid_mask, dtype=jnp.bool_),
                bounce_counts=jnp.asarray(native.bounce_counts, dtype=jnp.int32),
                path_hashes=jnp.asarray(native.path_hashes, dtype=jnp.uint64),
                valid_path_count=jnp.asarray(native.valid_path_count, dtype=jnp.int32),
                total_discovered_count=jnp.asarray(
                    native.total_discovered_count, dtype=jnp.int32
                ),
                discovery_overflow=jnp.asarray(
                    native.discovery_overflow, dtype=jnp.bool_
                ),
                truncation_status=jnp.asarray(
                    1 if native.discovery_overflow else 0, dtype=jnp.int32
                ),
                max_paths=policy.max_paths,
                max_bounces=policy.max_bounces,
            )
        if native.discovery_overflow and native.total_discovered_count > policy.max_paths:
            expanded = _try_native_sbr_keller(
                prepared,
                geom,
                tx,
                rx,
                policy,
                tri_verts,
                tri_normals,
                obj_ids,
                wedges,
                max_paths=native.total_discovered_count,
            )
            if expanded is not None:
                native = expanded
        candidates: dict[
            tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
            tuple[np.ndarray, np.ndarray, tuple[int, ...]],
        ] = {}
        _seed_anchor_candidates(
            plan, tx, rx, tri_verts, tri_normals, wedges, obj_ids, candidates
        )
        for slot in range(native.valid_path_count):
            b = int(native.bounce_counts[slot])
            kinds = tuple(int(v) for v in native.interaction_kinds[slot, :b])
            faces = tuple(int(v) for v in native.face_indices[slot, :b])
            edges = tuple(int(v) for v in native.edge_indices[slot, :b])
            objs = tuple(int(v) for v in native.object_indices[slot, :b])
            pts = (
                native.vertices[slot, 1 : b + 1].copy()
                if b > 0
                else np.zeros((0, 3), dtype=np.float64)
            )
            norms = (
                native.normals[slot, :b].copy()
                if b > 0
                else np.zeros((0, 3), dtype=np.float64)
            )
            candidates[(b, kinds, faces, edges)] = (pts, norms, objs)
        return _pack_candidates(tx, rx, policy, candidates)

    any_query = _as_any_hit_query(prepared)
    candidates = {}

    if policy.include_los:
        chain = np.vstack((tx[None, :], rx[None, :]))
        if _segments_clear_host(any_query, geom, chain, policy.visibility_tolerance):
            candidates[(0, (), (), ())] = (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                (),
            )

    _seed_anchor_candidates(
        plan, tx, rx, tri_verts, tri_normals, wedges, obj_ids, candidates
    )
    _discover_sbr_specular_sequences(
        prepared,
        geom,
        tx,
        rx,
        policy,
        tri_verts,
        tri_normals,
        obj_ids,
        any_query,
        candidates,
    )
    _discover_diffraction_candidates(
        any_query, geom, tx, rx, policy, wedges, obj_ids, candidates
    )
    return _pack_candidates(tx, rx, policy, candidates)


@checked
def build_look_anchor_plan(
    mesh: PreparedTriangleRayQuery | TriangleRayQueryPlan,
    anchor_tx_positions: ArrayLike,
    anchor_rx_positions: ArrayLike,
    policy: PathDiscoveryPolicy,
    /,
    *,
    wedges: WedgeTopology | None = None,
    face_object_ids: ArrayLike | None = None,
    geometry: TriangleRayGeometryState | None = None,
) -> PathDiscoveryPlan:
    """Precompute a look-anchor face-sequence cache for dynamic sweep stability."""
    prepared = (
        prepare_triangle_ray_query(mesh)
        if isinstance(mesh, TriangleRayQueryPlan)
        else mesh
    )
    tx_arr = np.asarray(anchor_tx_positions, dtype=np.float64)
    rx_arr = np.asarray(anchor_rx_positions, dtype=np.float64)
    if tx_arr.ndim != 2 or tx_arr.shape[1] != 3 or rx_arr.shape != tx_arr.shape:
        raise ValueError(
            "anchor_tx_positions and anchor_rx_positions must share shape (n_anchors, 3)."
        )
    if tx_arr.shape[0] < 1:
        raise ValueError("At least one look-anchor pair is required.")
    base_plan = PathDiscoveryPlan(policy)
    bounces_list: list[np.ndarray] = []
    kinds_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    edges_list: list[np.ndarray] = []
    valid_list: list[np.ndarray] = []
    for idx in range(tx_arr.shape[0]):
        topo = discover_wave_paths(
            prepared,
            tx_arr[idx],
            rx_arr[idx],
            base_plan,
            wedges=wedges,
            face_object_ids=face_object_ids,
            geometry=geometry,
        )
        bounces_list.append(np.asarray(topo.bounce_counts, dtype=np.int32))
        kinds_list.append(np.asarray(topo.interaction_kinds, dtype=np.int32))
        faces_list.append(np.asarray(topo.face_indices, dtype=np.int32))
        edges_list.append(np.asarray(topo.edge_indices, dtype=np.int32))
        valid_list.append(np.asarray(topo.valid_mask, dtype=np.bool_))
    return PathDiscoveryPlan(
        policy,
        anchor_tx_positions=tx_arr,
        anchor_rx_positions=rx_arr,
        anchor_bounce_counts=np.stack(bounces_list, axis=0),
        anchor_interaction_kinds=np.stack(kinds_list, axis=0),
        anchor_face_indices=np.stack(faces_list, axis=0),
        anchor_edge_indices=np.stack(edges_list, axis=0),
        anchor_valid_mask=np.stack(valid_list, axis=0),
    )


# ---------------------------------------------------------------------------
# Fermat Stationary-Action Refinement & Exact Implicit Differentiation
# ---------------------------------------------------------------------------


def _eval_chain_points(
    u: Array,
    tx: Array,
    rx: Array,
    face_v0: Array,
    face_e1: Array,
    face_e2: Array,
    edge_a: Array,
    edge_d: Array,
    kinds: Array,
    bounce_count: Array,
) -> Array:
    """Evaluate chain vertices ``(max_bounces + 2, 3)`` from local coordinates ``u``."""
    mb = kinds.shape[0]
    u_pairs = u.reshape((mb, 2))
    is_spec = kinds == jnp.int32(int(PathInteractionKind.SPECULAR))
    is_diff = kinds == jnp.int32(int(PathInteractionKind.DIFFRACTION))
    spec_pts = face_v0 + u_pairs[:, 0:1] * face_e1 + u_pairs[:, 1:2] * face_e2
    diff_pts = edge_a + u_pairs[:, 0:1] * edge_d
    bounce_pts = jnp.where(
        is_spec[:, None],
        spec_pts,
        jnp.where(is_diff[:, None], diff_pts, tx[None, :]),
    )
    slots = jnp.arange(mb + 2, dtype=jnp.int32)
    # Chain: slot 0 = tx, slots 1..b = bounce_pts[0..b-1], slot b+1 = rx, rest = rx.
    shifted_bounces = jnp.concatenate((tx[None, :], bounce_pts, rx[None, :]), axis=0)
    is_tx = slots == jnp.int32(0)
    is_active_bounce = (slots >= jnp.int32(1)) & (slots <= bounce_count)
    return jnp.where(
        is_tx[:, None],
        tx[None, :],
        jnp.where(is_active_bounce[:, None], shifted_bounces, rx[None, :]),
    )


def _fermat_optical_length(
    u: Array,
    tx: Array,
    rx: Array,
    face_v0: Array,
    face_e1: Array,
    face_e2: Array,
    edge_a: Array,
    edge_d: Array,
    kinds: Array,
    bounce_count: Array,
) -> Array:
    """Total optical path length L(u; theta) over active segments 0..bounce_count."""
    chain = _eval_chain_points(
        u, tx, rx, face_v0, face_e1, face_e2, edge_a, edge_d, kinds, bounce_count
    )
    mb = kinds.shape[0]
    seg_idx = jnp.arange(mb + 1, dtype=jnp.int32)
    active_seg = seg_idx <= bounce_count
    diff = chain[1:] - chain[:-1]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    safe_sq = jnp.where(
        active_seg & (dist_sq > jnp.asarray(1.0e-30, dtype=u.dtype)),
        dist_sq,
        jnp.asarray(1.0, dtype=u.dtype),
    )
    seg_len = jnp.where(active_seg, jnp.sqrt(safe_sq), jnp.asarray(0.0, dtype=u.dtype))
    return jnp.sum(seg_len)


def _fermat_residual(
    u: Array,
    tx: Array,
    rx: Array,
    face_v0: Array,
    face_e1: Array,
    face_e2: Array,
    edge_a: Array,
    edge_d: Array,
    kinds: Array,
    bounce_count: Array,
    path_active: Array,
) -> Array:
    """Fermat stationarity residual ``F(u; theta) = grad_u L(u; theta)`` with identity padding."""
    mb = kinds.shape[0]
    raw_grad = jax.grad(
        lambda u_in: _fermat_optical_length(
            u_in, tx, rx, face_v0, face_e1, face_e2, edge_a, edge_d, kinds, bounce_count
        )
    )(u)
    slots = jnp.arange(mb, dtype=jnp.int32)
    active_slot = path_active & (slots < bounce_count)
    is_spec = active_slot & (kinds == jnp.int32(int(PathInteractionKind.SPECULAR)))
    is_diff = active_slot & (kinds == jnp.int32(int(PathInteractionKind.DIFFRACTION)))
    u_pairs = u.reshape((mb, 2))
    g_pairs = raw_grad.reshape((mb, 2))
    res0 = jnp.where(is_spec | is_diff, g_pairs[:, 0], u_pairs[:, 0])
    res1 = jnp.where(is_spec, g_pairs[:, 1], u_pairs[:, 1])
    return jnp.stack((res0, res1), axis=-1).reshape((2 * mb,))


def _solve_primal_coordinates_one(
    tx: Array,
    rx: Array,
    face_v0: Array,
    face_e1: Array,
    face_e2: Array,
    face_n: Array,
    edge_a: Array,
    edge_d: Array,
    kinds: Array,
    bounce_count: Array,
    path_active: Array,
    max_newton_iterations: int,
) -> tuple[Array, Array]:
    """Exact closed-form image-method / Keller-cone primal solve (+ Newton polish)."""
    dtype = tx.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    eps = jnp.asarray(1.0e-14, dtype=dtype)
    mb = kinds.shape[0]
    if mb == 0:
        return jnp.zeros((0,), dtype=dtype), jnp.asarray(True)
    slots = jnp.arange(mb, dtype=jnp.int32)
    active_slot = path_active & (slots < bounce_count)
    is_all_spec = (
        path_active
        & (bounce_count > jnp.int32(0))
        & jnp.all(
            (~active_slot) | (kinds == jnp.int32(int(PathInteractionKind.SPECULAR)))
        )
    )
    is_single_diff = (
        path_active
        & (bounce_count == jnp.int32(1))
        & (kinds[0] == jnp.int32(int(PathInteractionKind.DIFFRACTION)))
        if mb > 0
        else jnp.asarray(False)
    )

    # 1. Exact N-bounce image method for pure specular chains.
    def mirror_step(i: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        img, imgs = carry
        a = face_v0[i]
        n = face_n[i]
        reflected = img - two * jnp.dot(img - a, n) * n
        use = i < bounce_count
        next_img = jnp.where(use, reflected, img)
        return next_img, imgs.at[i + jnp.int32(1)].set(next_img)

    init_imgs = jnp.broadcast_to(tx[None, :], (mb + 1, 3))
    _, images = jax.lax.fori_loop(0, mb, mirror_step, (tx, init_imgs))

    def backtrace_step(
        step: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        q, u_acc, ok_acc = carry
        i = jnp.int32(mb - 1) - step
        use = is_all_spec & (i < bounce_count)
        v0 = face_v0[i]
        e1 = face_e1[i]
        e2 = face_e2[i]
        n = face_n[i]
        seg = images[i + jnp.int32(1)] - q
        denom = jnp.dot(seg, n)
        denom_ok = jnp.abs(denom) > eps
        safe_denom = jnp.where(denom_ok, denom, one)
        t = jnp.dot(v0 - q, n) / safe_denom
        p = q + t * seg
        rel = p - v0
        d00 = jnp.dot(e1, e1)
        d01 = jnp.dot(e1, e2)
        d11 = jnp.dot(e2, e2)
        d20 = jnp.dot(rel, e1)
        d21 = jnp.dot(rel, e2)
        gram = d00 * d11 - d01 * d01
        gram_ok = jnp.abs(gram) > jnp.asarray(1.0e-24, dtype=dtype)
        safe_gram = jnp.where(gram_ok, gram, one)
        u1 = (d11 * d20 - d01 * d21) / safe_gram
        u2 = (d00 * d21 - d01 * d20) / safe_gram
        pair = jnp.stack((u1, u2))
        next_q = jnp.where(use, p, q)
        next_u = u_acc.at[i].set(jnp.where(use, pair, u_acc[i]))
        next_ok = ok_acc & ((~use) | (denom_ok & gram_ok & (t > zero) & (t < one)))
        return next_q, next_u, next_ok

    _, spec_u_pairs, spec_ok = jax.lax.fori_loop(
        0, mb, backtrace_step, (rx, jnp.zeros((mb, 2), dtype=dtype), jnp.asarray(True))
    )

    # 2. Exact 1st-order Keller-cone diffraction point.
    if mb > 0:
        d0 = edge_d[0]
        a0 = edge_a[0]
        d0_norm = jnp.sqrt(
            jnp.maximum(jnp.dot(d0, d0), jnp.asarray(1.0e-30, dtype=dtype))
        )
        e_hat = d0 / d0_norm
        z_tx = jnp.dot(tx - a0, e_hat)
        z_rx = jnp.dot(rx - a0, e_hat)
        r_tx_vec = (tx - a0) - z_tx * e_hat
        r_rx_vec = (rx - a0) - z_rx * e_hat
        r_tx = jnp.sqrt(jnp.maximum(jnp.dot(r_tx_vec, r_tx_vec), zero))
        r_rx = jnp.sqrt(jnp.maximum(jnp.dot(r_rx_vec, r_rx_vec), zero))
        r_sum = r_tx + r_rx
        z_star = jnp.where(
            r_sum > eps,
            (r_rx * z_tx + r_tx * z_rx) / jnp.where(r_sum > eps, r_sum, one),
            jnp.asarray(0.5, dtype=dtype) * (z_tx + z_rx),
        )
        s_star = z_star / d0_norm
        diff_u_pairs = jnp.zeros((mb, 2), dtype=dtype).at[0, 0].set(s_star)
        diff_ok = d0_norm > eps
    else:
        diff_u_pairs = jnp.zeros((0, 2), dtype=dtype)
        diff_ok = jnp.asarray(True)

    u_init = jnp.where(
        is_all_spec,
        spec_u_pairs.reshape((2 * mb,)),
        jnp.where(
            is_single_diff,
            diff_u_pairs.reshape((2 * mb,)),
            jnp.zeros((2 * mb,), dtype=dtype),
        ),
    )
    need_newton = (
        path_active & (bounce_count > jnp.int32(0)) & (~is_all_spec) & (~is_single_diff)
    )

    def newton_polish(u0: Array) -> Array:
        eye = jnp.eye(2 * mb, dtype=dtype)
        policy = LinearSolvePolicy(DenseLU())

        def step(_: Array, u_cur: Array) -> Array:
            res = _fermat_residual(
                u_cur,
                tx,
                rx,
                face_v0,
                face_e1,
                face_e2,
                edge_a,
                edge_d,
                kinds,
                bounce_count,
                path_active,
            )
            jac = jax.jacfwd(
                lambda z: _fermat_residual(
                    z,
                    tx,
                    rx,
                    face_v0,
                    face_e1,
                    face_e2,
                    edge_a,
                    edge_d,
                    kinds,
                    bounce_count,
                    path_active,
                )
            )(u_cur)
            reg_jac = jac + jnp.asarray(1.0e-12, dtype=dtype) * eye
            delta = linalg_solve(
                LinearSystem(DenseLinearOperator(reg_jac)), res, policy=policy
            ).value
            return u_cur - delta

        return jax.lax.fori_loop(0, max_newton_iterations, step, u0)

    if mb > 0:
        u_final = jax.lax.cond(need_newton, newton_polish, lambda x: x, u_init)
    else:
        u_final = u_init
    primal_ok = jnp.where(
        is_all_spec, spec_ok, jnp.where(is_single_diff, diff_ok, jnp.asarray(True))
    )
    return u_final, primal_ok


def _solve_fermat_one_implicit(
    tx: Array,
    rx: Array,
    face_v0: Array,
    face_e1: Array,
    face_e2: Array,
    face_n: Array,
    edge_a: Array,
    edge_d: Array,
    kinds: Array,
    bounce_count: Array,
    path_active: Array,
    max_newton_iterations: int,
) -> tuple[Array, Array]:
    """Differentiable Fermat stationary coordinates via ``custom_root`` + ``DenseLU``."""
    mb = kinds.shape[0]
    if mb == 0:
        return jnp.zeros((0,), dtype=tx.dtype), jnp.asarray(True)
    lu_policy = LinearSolvePolicy(DenseLU())

    def residual(u: Array) -> Array:
        return _fermat_residual(
            u,
            tx,
            rx,
            face_v0,
            face_e1,
            face_e2,
            edge_a,
            edge_d,
            kinds,
            bounce_count,
            path_active,
        )

    def primal_solve(_f: Callable[[Array], Array], _guess: Array) -> tuple[Array, Array]:
        return _solve_primal_coordinates_one(
            jax.lax.stop_gradient(tx),
            jax.lax.stop_gradient(rx),
            jax.lax.stop_gradient(face_v0),
            jax.lax.stop_gradient(face_e1),
            jax.lax.stop_gradient(face_e2),
            jax.lax.stop_gradient(face_n),
            jax.lax.stop_gradient(edge_a),
            jax.lax.stop_gradient(edge_d),
            kinds,
            bounce_count,
            path_active,
            max_newton_iterations,
        )

    def dense_solve(action: Callable[[Array], Array], rhs: Array) -> Array:
        jac = jax.jacfwd(action)(jnp.zeros_like(rhs))
        reg = jnp.asarray(1.0e-12, dtype=rhs.dtype) * jnp.eye(
            rhs.shape[0], dtype=rhs.dtype
        )
        return linalg_solve(
            LinearSystem(DenseLinearOperator(jac + reg)), rhs, policy=lu_policy
        ).value

    def tangent_solve(action: Callable[[Array], Array], rhs: Array) -> Array:
        return jax.lax.custom_linear_solve(
            action,
            rhs,
            solve=dense_solve,
            transpose_solve=dense_solve,
            symmetric=True,
        )

    guess = jnp.zeros((2 * mb,), dtype=tx.dtype)
    u_star, primal_ok = custom_root(
        residual, guess, primal_solve, tangent_solve, has_aux=True
    )
    return u_star, primal_ok


def _smooth_support_weight(
    u: Array,
    kinds: Array,
    bounce_count: Array,
    path_active: Array,
    temperature: float,
) -> Array:
    """Differentiable sigmoid visibility/support weight in ``(0, 1]``."""
    dtype = u.dtype
    mb = kinds.shape[0]
    one = jnp.asarray(1.0, dtype=dtype)
    if mb == 0:
        return jnp.where(path_active, one, jnp.asarray(0.0, dtype=dtype))
    inv_t = jnp.asarray(1.0 / temperature, dtype=dtype)
    u_pairs = u.reshape((mb, 2))
    slots = jnp.arange(mb, dtype=jnp.int32)
    active = path_active & (slots < bounce_count)
    is_spec = active & (kinds == jnp.int32(int(PathInteractionKind.SPECULAR)))
    is_diff = active & (kinds == jnp.int32(int(PathInteractionKind.DIFFRACTION)))

    u1 = u_pairs[:, 0]
    u2 = u_pairs[:, 1]
    spec_margin = jnp.minimum(jnp.minimum(u1, u2), one - u1 - u2)
    diff_margin = jnp.minimum(u1, one - u1)
    margin = jnp.where(is_spec, spec_margin, jnp.where(is_diff, diff_margin, one))
    w_slot = jnp.where(active, jax.nn.sigmoid(margin * inv_t), one)
    return jnp.where(path_active, jnp.prod(w_slot), jnp.asarray(0.0, dtype=dtype))


def _check_path_support_one(
    u: Array,
    kinds: Array,
    bounce_count: Array,
    path_active: Array,
    bary_tol: float,
) -> Array:
    mb = kinds.shape[0]
    if mb == 0:
        return path_active
    dtype = u.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(bary_tol, dtype=dtype)
    u_pairs = u.reshape((mb, 2))
    slots = jnp.arange(mb, dtype=jnp.int32)
    active = path_active & (slots < bounce_count)
    is_spec = active & (kinds == jnp.int32(int(PathInteractionKind.SPECULAR)))
    is_diff = active & (kinds == jnp.int32(int(PathInteractionKind.DIFFRACTION)))
    u1 = u_pairs[:, 0]
    u2 = u_pairs[:, 1]
    spec_ok = (u1 >= -tol) & (u2 >= -tol) & (u1 + u2 <= one + tol)
    diff_ok = (u1 >= -tol) & (u1 <= one + tol)
    slot_ok = (~active) | (is_spec & spec_ok) | (is_diff & diff_ok)
    return path_active & jnp.all(slot_ok)


def _check_chain_visibility_batch(
    any_query: PreparedTriangleRayQuery,
    geometry: TriangleRayGeometryState,
    chains: Array,
    bounce_counts: Array,
    valid_in: Array,
    vis_tol: float,
) -> tuple[Array, Array]:
    """Verify that all active segments miss or record why visibility is unknown."""
    ms = chains.shape[1] - 1
    dtype = chains.dtype
    tol = jnp.asarray(vis_tol, dtype=dtype)
    two_tol = jnp.asarray(2.0 * vis_tol, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    sg_chains = jax.lax.stop_gradient(chains)
    sg_geom = jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        geometry,
    )
    seg_idx = jnp.arange(ms, dtype=jnp.int32)[None, :]
    seg_active = valid_in[:, None] & (seg_idx <= bounce_counts[:, None])
    starts = sg_chains[:, :-1, :]
    ends = sg_chains[:, 1:, :]
    deltas = ends - starts
    lengths = jnp.sqrt(jnp.maximum(jnp.sum(deltas * deltas, axis=-1), zero))
    len_ok = lengths > two_tol
    safe_len = jnp.where(len_ok, lengths, one)
    fallback_dir = jnp.asarray([[[1.0, 0.0, 0.0]]], dtype=dtype)
    unit = jnp.where(len_ok[:, :, None], deltas / safe_len[:, :, None], fallback_dir)
    origins = starts + tol * unit
    max_d = jnp.where(seg_active & len_ok, lengths - two_tol, zero)
    res = intersect_triangle_rays(
        any_query, origins, unit, geometry=sg_geom, max_distances=max_d
    )
    missed = res.status == int(TriangleRayIntersectionStatus.MISS)
    blocked = res.status == int(TriangleRayIntersectionStatus.SUCCESS)
    clear = valid_in & jnp.all(~seg_active | (len_ok & missed), axis=-1)
    unresolved = jnp.any(seg_active & (~len_ok | (~missed & ~blocked)), axis=-1)
    occluded = jnp.any(seg_active & len_ok & blocked, axis=-1)
    return clear, unresolved & ~occluded


@checked
def refine_fermat_paths(
    candidates: PathCandidateTopology,
    mesh: PreparedTriangleRayQuery,
    tx_position: ArrayLike,
    rx_position: ArrayLike,
    plan: FermatStationPlan,
    /,
    *,
    geometry: TriangleRayGeometryState | None = None,
    wedges: WedgeTopology | None = None,
    edge_start: ArrayLike | None = None,
    edge_end: ArrayLike | None = None,
) -> RefinedWavePaths:
    """Refine candidate paths to exact Fermat stationary points with visibility and AD."""
    # Support and convergence gate visibility on the same padded path slots
    # used by the stationarity solve. Keep one owner for those masks so path
    # lengths and visibility weights cannot accept a slot rejected by evidence.
    if not x64_enabled():
        raise ValueError("Fermat path refinement requires JAX x64 (float64).")
    geom = mesh.reference_geometry if geometry is None else geometry
    tx = jnp.asarray(tx_position, dtype=jnp.float64)
    rx = jnp.asarray(rx_position, dtype=jnp.float64)
    if tx.shape != (3,) or rx.shape != (3,):
        raise ValueError("tx_position and rx_position must have shape (3,).")

    # Resolve differentiable diffraction edge banks (fallback 1-row dummy if no wedges).
    if edge_start is not None or edge_end is not None:
        if edge_start is None or edge_end is None:
            raise ValueError("edge_start and edge_end must both be provided.")
        e_start_bank = jnp.asarray(edge_start, dtype=jnp.float64)
        e_end_bank = jnp.asarray(edge_end, dtype=jnp.float64)
        if (
            e_start_bank.ndim != 2
            or e_start_bank.shape[1] != 3
            or e_end_bank.shape != e_start_bank.shape
        ):
            raise ValueError("edge_start and edge_end must share shape (n_edges, 3).")
    elif wedges is not None and wedges.edge_count > 0:
        e_start_bank = wedges.edge_start.astype(jnp.float64)
        e_end_bank = wedges.edge_end.astype(jnp.float64)
    else:
        e_start_bank = jnp.zeros((1, 3), dtype=jnp.float64)
        e_end_bank = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)
    if e_start_bank.shape[0] == 0:
        e_start_bank = jnp.zeros((1, 3), dtype=jnp.float64)
        e_end_bank = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)
    e_diff_bank = e_end_bank - e_start_bank

    tri_v0 = geom.triangle_vertices[:, 0, :].astype(jnp.float64)
    tri_e1 = geom.edge_one.astype(jnp.float64)
    tri_e2 = geom.edge_two.astype(jnp.float64)
    tri_n = geom.normals.astype(jnp.float64)

    safe_faces = jnp.maximum(candidates.face_indices, jnp.int32(0))
    safe_edges = jnp.clip(
        jnp.maximum(candidates.edge_indices, jnp.int32(0)),
        jnp.int32(0),
        jnp.int32(e_start_bank.shape[0] - 1),
    )
    f_v0 = tri_v0[safe_faces]
    f_e1 = tri_e1[safe_faces]
    f_e2 = tri_e2[safe_faces]
    f_n = tri_n[safe_faces]
    e_a = e_start_bank[safe_edges]
    e_d = e_diff_bank[safe_edges]

    def refine_one(
        fv0: Array,
        fe1: Array,
        fe2: Array,
        fn: Array,
        ea: Array,
        ed: Array,
        kinds: Array,
        bcount: Array,
        active: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        match plan.derivative_mode:
            case "detached":
                u_raw, primal_ok = _solve_primal_coordinates_one(
                    jax.lax.stop_gradient(tx),
                    jax.lax.stop_gradient(rx),
                    jax.lax.stop_gradient(fv0),
                    jax.lax.stop_gradient(fe1),
                    jax.lax.stop_gradient(fe2),
                    jax.lax.stop_gradient(fn),
                    jax.lax.stop_gradient(ea),
                    jax.lax.stop_gradient(ed),
                    kinds,
                    bcount,
                    active,
                    plan.max_newton_iterations,
                )
                u_star = jax.lax.stop_gradient(u_raw)
                chain = jax.lax.stop_gradient(
                    _eval_chain_points(
                        u_star,
                        jax.lax.stop_gradient(tx),
                        jax.lax.stop_gradient(rx),
                        jax.lax.stop_gradient(fv0),
                        jax.lax.stop_gradient(fe1),
                        jax.lax.stop_gradient(fe2),
                        jax.lax.stop_gradient(ea),
                        jax.lax.stop_gradient(ed),
                        kinds,
                        bcount,
                    )
                )
            case "implicit-fermat" | "smooth-visibility":
                u_star, primal_ok = _solve_fermat_one_implicit(
                    tx,
                    rx,
                    fv0,
                    fe1,
                    fe2,
                    fn,
                    ea,
                    ed,
                    kinds,
                    bcount,
                    active,
                    plan.max_newton_iterations,
                )
                chain = _eval_chain_points(
                    u_star, tx, rx, fv0, fe1, fe2, ea, ed, kinds, bcount
                )
            case _ as unreachable:
                assert_never(unreachable)

        res_vec = _fermat_residual(
            u_star, tx, rx, fv0, fe1, fe2, ea, ed, kinds, bcount, active
        )
        res_norm = jnp.sqrt(jnp.sum(res_vec * res_vec))
        support_ok = _check_path_support_one(
            u_star, kinds, bcount, active, plan.barycentric_tolerance
        )
        smooth_w = _smooth_support_weight(
            u_star, kinds, bcount, active, plan.smooth_visibility_temperature
        )
        # Segment lengths and unit directions.
        ms = chain.shape[0] - 1
        seg_idx = jnp.arange(ms, dtype=jnp.int32)
        seg_active = active & (seg_idx <= bcount)
        deltas = chain[1:] - chain[:-1]
        dist_sq = jnp.sum(deltas * deltas, axis=-1)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        safe_sq = jnp.where(
            seg_active & (dist_sq > jnp.asarray(1.0e-30, dtype=jnp.float64)), dist_sq, one
        )
        seg_len = jnp.where(seg_active, jnp.sqrt(safe_sq), zero)
        seg_dir = jnp.where(
            seg_active[:, None], deltas / jnp.sqrt(safe_sq)[:, None], zero
        )
        total_len = jnp.sum(seg_len)
        return (
            chain,
            total_len,
            seg_len,
            seg_dir,
            res_norm,
            primal_ok & support_ok,
            smooth_w,
        )

    chains, path_lens, seg_lens, seg_dirs, res_norms, geom_ok, smooth_w = jax.vmap(
        refine_one
    )(
        f_v0,
        f_e1,
        f_e2,
        f_n,
        e_a,
        e_d,
        candidates.interaction_kinds,
        candidates.bounce_counts,
        candidates.valid_mask,
    )

    conv_ok = res_norms <= jnp.asarray(plan.stationarity_tolerance, dtype=jnp.float64)
    # Build probe chains nudged along exterior normal at diffraction vertices to avoid self-hit.
    mb = candidates.max_bounces
    probe_chains = chains
    if mb > 0:
        is_diff_slot = candidates.interaction_kinds == jnp.int32(
            int(PathInteractionKind.DIFFRACTION)
        )
        nudge = jnp.asarray(2.0 * plan.visibility_tolerance, dtype=jnp.float64)
        diff_shift = jnp.where(
            is_diff_slot[:, :, None],
            nudge * candidates.normals,
            jnp.asarray(0.0, dtype=jnp.float64),
        )
        probe_chains = probe_chains.at[:, 1 : mb + 1, :].add(diff_shift)

    any_query = _as_any_hit_query(mesh)
    visible, visibility_unresolved = _check_chain_visibility_batch(
        any_query,
        geom,
        probe_chains,
        candidates.bounce_counts,
        candidates.valid_mask & geom_ok & conv_ok,
        plan.visibility_tolerance,
    )
    final_valid = candidates.valid_mask & geom_ok & conv_ok & visible

    reasons = jnp.where(
        ~candidates.valid_mask,
        jnp.int32(int(PathRejectionReason.INVALID_CANDIDATE)),
        jnp.where(
            ~geom_ok,
            jnp.int32(int(PathRejectionReason.OUTSIDE_SUPPORT)),
            jnp.where(
                ~conv_ok,
                jnp.int32(int(PathRejectionReason.NONCONVERGED)),
                jnp.where(
                    ~visible,
                    jnp.where(
                        visibility_unresolved,
                        jnp.int32(int(PathRejectionReason.VISIBILITY_UNRESOLVED)),
                        jnp.int32(int(PathRejectionReason.OCCLUDED)),
                    ),
                    jnp.int32(int(PathRejectionReason.VALID)),
                ),
            ),
        ),
    )

    match plan.derivative_mode:
        case "detached" | "implicit-fermat":
            vis_weights = final_valid.astype(jnp.float64)
        case "smooth-visibility":
            vis_weights = jnp.where(
                visible & conv_ok, smooth_w, jnp.asarray(0.0, dtype=jnp.float64)
            )
        case _ as unreachable:
            assert_never(unreachable)

    zero = jnp.asarray(0.0, dtype=jnp.float64)
    out_lengths = jnp.where(final_valid, path_lens, zero)
    out_seg_lens = jnp.where(final_valid[:, None], seg_lens, zero)
    out_seg_dirs = jnp.where(final_valid[:, None, None], seg_dirs, zero)
    out_normals = jnp.where(
        (candidates.face_indices >= jnp.int32(0))[:, :, None]
        & (candidates.interaction_kinds == jnp.int32(int(PathInteractionKind.SPECULAR)))[
            :, :, None
        ],
        f_n,
        candidates.normals,
    )

    return RefinedWavePaths(
        vertices=chains,
        normals=out_normals,
        path_lengths=out_lengths,
        segment_lengths=out_seg_lens,
        segment_directions=out_seg_dirs,
        face_indices=candidates.face_indices,
        edge_indices=candidates.edge_indices,
        interaction_kinds=candidates.interaction_kinds,
        object_indices=candidates.object_indices,
        bounce_counts=candidates.bounce_counts,
        valid_mask=final_valid,
        visibility_weights=vis_weights,
        fermat_residual_norms=res_norms,
        rejection_reasons=reasons,
        valid_path_count=jnp.sum(final_valid, dtype=jnp.int32),
        max_paths=candidates.max_paths,
        max_bounces=candidates.max_bounces,
    )


__all__ = [
    "FermatDerivativeMode",
    "FermatStationPlan",
    "PathCandidateTopology",
    "PathDim",
    "PathDiscoveryPlan",
    "PathDiscoveryPolicy",
    "PathInteractionDim",
    "PathInteractionKind",
    "PathRejectionReason",
    "PathSegmentDim",
    "PathVertexDim",
    "RefinedWavePaths",
    "build_look_anchor_plan",
    "discover_wave_paths",
    "fibonacci_sphere_directions",
    "refine_fermat_paths",
]
