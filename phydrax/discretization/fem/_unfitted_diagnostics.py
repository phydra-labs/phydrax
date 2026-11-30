#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pre-solve rigid-body support certification and unfitted geometric resolution audits."""

from __future__ import annotations

import heapq
import math
from enum import IntFlag
from numbers import Integral
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._bvh import host_tree_arrays
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ...geometry.simplicial._bvh import TriangleBVH
from ...geometry.simplicial._mesh import TriangleMesh
from ...geometry.surface._contracts import SurfaceSelection
from ...linalg import DenseLinearOperator, OperatorProperties
from ...linalg.eigen import (
    DenseEigh,
    Eigenproblem,
    eigensolve,
    EigenSolvePolicy,
    EigenTolerancePolicy,
)
from ...typing import checked


def _validate_dimension(dimension: int, /) -> tuple[int, int]:
    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be an integer (2 or 3).")
    dim = int(dimension)
    if dim == 2:
        return 2, 3
    if dim == 3:
        return 3, 6
    raise ValueError("dimension must be 2 or 3.")


def _validate_nonnegative_factor(value: float, name: str, /) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return scalar


def _fingerprint_distance(value: float, /) -> float | str:
    return value if math.isfinite(value) else "inf"


@final
class SupportRigidModeEvidence(StrictModule, NonTrainableState):
    """Certified rigid-body mode constraint status on a Dirichlet support."""

    dimension: int = eqx.field(static=True)
    mode_count: int = eqx.field(static=True)
    gram_matrix: Array
    eigenvalues: Array
    condition_ratio: Array
    minimum_ratio_threshold: float = eqx.field(static=True)
    constrained: Array
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        dimension: int,
        mode_count: int,
        gram_matrix: ArrayLike,
        eigenvalues: ArrayLike,
        condition_ratio: ArrayLike,
        minimum_ratio_threshold: float,
        constrained: ArrayLike,
        evidence_id: str | None = None,
    ) -> None:
        dim, expected_modes = _validate_dimension(dimension)
        if isinstance(mode_count, bool) or not isinstance(mode_count, Integral):
            raise TypeError("mode_count must be an integer.")
        modes = int(mode_count)
        if modes != expected_modes:
            raise ValueError(
                f"dimension {dim} requires mode_count == {expected_modes}, got {modes}."
            )
        threshold = positive_finite_float(
            minimum_ratio_threshold, "minimum_ratio_threshold"
        )
        gram = jnp.asarray(gram_matrix)
        evals = jnp.asarray(eigenvalues)
        ratio = jnp.asarray(condition_ratio)
        ok = jnp.asarray(constrained, dtype=jnp.bool_)
        if gram.shape != (modes, modes):
            raise ValueError(f"gram_matrix must have shape ({modes}, {modes}).")
        if evals.shape != (modes,):
            raise ValueError(f"eigenvalues must have shape ({modes},).")
        if ratio.shape != () or ok.shape != ():
            raise ValueError("condition_ratio and constrained must be scalar arrays.")
        self.dimension = dim
        self.mode_count = modes
        self.gram_matrix = gram
        self.eigenvalues = evals
        self.condition_ratio = ratio
        self.minimum_ratio_threshold = threshold
        self.constrained = ok
        if evidence_id is not None:
            if not isinstance(evidence_id, str) or not evidence_id:
                raise ValueError("evidence_id must be a non-empty string.")
            self.evidence_id = evidence_id
        else:
            self.evidence_id = canonical_fingerprint(
                {
                    "kind": "support-rigid-mode-evidence",
                    "dimension": dim,
                    "mode_count": modes,
                    "minimum_ratio_threshold": threshold,
                    "dtype": str(gram.dtype),
                }
            )


def _rigid_body_basis(scaled: Array, dimension: int, /) -> Array:
    """Build centered, length-normalized rigid-body basis ``R(x_q)`` of shape ``(Q, d, K)``."""
    count = scaled.shape[0]
    dtype = scaled.dtype
    ones = jnp.ones((count,), dtype=dtype)
    zeros = jnp.zeros((count,), dtype=dtype)
    if dimension == 2:
        tx = jnp.stack((ones, zeros), axis=-1)
        ty = jnp.stack((zeros, ones), axis=-1)
        rz = jnp.stack((-scaled[:, 1], scaled[:, 0]), axis=-1)
        return jnp.stack((tx, ty, rz), axis=-1)
    tx = jnp.stack((ones, zeros, zeros), axis=-1)
    ty = jnp.stack((zeros, ones, zeros), axis=-1)
    tz = jnp.stack((zeros, zeros, ones), axis=-1)
    rx = jnp.stack((zeros, -scaled[:, 2], scaled[:, 1]), axis=-1)
    ry = jnp.stack((scaled[:, 2], zeros, -scaled[:, 0]), axis=-1)
    rz = jnp.stack((-scaled[:, 1], scaled[:, 0], zeros), axis=-1)
    return jnp.stack((tx, ty, tz, rx, ry, rz), axis=-1)


def _require_real_numeric_jax(array: Array, name: str, /) -> None:
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or not jnp.issubdtype(
        array.dtype, jnp.number
    ):
        raise TypeError(f"{name} must be real-valued.")


def _prepare_rigid_mode_inputs(
    points: ArrayLike,
    weights: ArrayLike,
    projectors: ArrayLike | None,
    dim: int,
    /,
) -> tuple[Array, Array, Array | None, Array, int]:
    """Validate shapes, coerce to one floating dtype, and symmetrize projectors."""
    pts_raw = jnp.asarray(points)
    wts_raw = jnp.asarray(weights)
    _require_real_numeric_jax(pts_raw, "points")
    _require_real_numeric_jax(wts_raw, "weights")
    if pts_raw.ndim != 2 or pts_raw.shape[1] != dim or pts_raw.shape[0] < 1:
        raise ValueError(f"points must have shape (Q >= 1, {dim}).")
    count = pts_raw.shape[0]
    if wts_raw.shape != (count,):
        raise ValueError(f"weights must have shape ({count},).")
    proj_raw: Array | None = None
    if projectors is not None:
        proj_raw = jnp.asarray(projectors)
        _require_real_numeric_jax(proj_raw, "projectors")
        if proj_raw.shape not in ((dim, dim), (count, dim, dim)):
            raise ValueError(
                f"projectors must have shape ({dim}, {dim}) or ({count}, {dim}, {dim})."
            )
    dtypes = (
        (pts_raw.dtype, wts_raw.dtype)
        if proj_raw is None
        else (pts_raw.dtype, wts_raw.dtype, proj_raw.dtype)
    )
    base_dtype = jnp.dtype(np.result_type(*dtypes))
    dtype = base_dtype if jnp.issubdtype(base_dtype, jnp.floating) else jnp.float64
    pts = pts_raw.astype(dtype)
    wts = wts_raw.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inputs_valid = (
        jnp.all(jnp.isfinite(pts)) & jnp.all(jnp.isfinite(wts)) & jnp.all(wts >= zero)
    )
    proj: Array | None = None
    if proj_raw is not None:
        proj_cast = proj_raw.astype(dtype)
        inputs_valid = inputs_valid & jnp.all(jnp.isfinite(proj_cast))
        safe_proj = jnp.where(jnp.isfinite(proj_cast), proj_cast, zero)
        proj = half * (safe_proj + jnp.swapaxes(safe_proj, -2, -1))
    return pts, wts, proj, inputs_valid, count


def certify_support_rigid_modes(
    points: ArrayLike,
    weights: ArrayLike,
    /,
    *,
    projectors: ArrayLike | None = None,
    dimension: int,
    minimum_ratio: float = 1e-6,
) -> SupportRigidModeEvidence:
    """Certify that a weighted Dirichlet support constrains all rigid-body modes.

    Pure-JAX (zero host synchronization): forms the centered, length-normalized
    rigid-body Gram matrix ``G = sum_q w_q R(x_q)^T P_D(x_q) R(x_q)`` where
    ``P_D`` is the identity (``projectors=None``), a constant ``(d, d)``
    symmetric projector, or a pointwise ``(Q, d, d)`` symmetric projector, and
    solves its spectrum via ``DenseEigh``.
    """
    dim, mode_count = _validate_dimension(dimension)
    threshold = positive_finite_float(minimum_ratio, "minimum_ratio")
    pts, wts, proj, inputs_valid, count = _prepare_rigid_mode_inputs(
        points, weights, projectors, dim
    )
    dtype = pts.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    safe_pts = jnp.where(jnp.isfinite(pts), pts, zero)
    safe_wts = jnp.where(jnp.isfinite(wts) & (wts >= zero), wts, zero)
    total_weight = jnp.sum(safe_wts)
    has_weight = total_weight > zero
    safe_total = jnp.where(has_weight, total_weight, one)
    centroid = ein.contract("q,qd->d", safe_wts, safe_pts) / safe_total
    rel = safe_pts - centroid[None, :]
    mean_sq = ein.contract("q,qd->d", safe_wts, rel * rel) / safe_total
    length_scale = jnp.sqrt(jnp.sum(mean_sq))
    safe_scale = jnp.where(length_scale > zero, length_scale, one)
    scaled = rel / safe_scale

    basis = _rigid_body_basis(scaled, dim)
    if proj is None:
        gram_raw = ein.contract("q,qdk,qdm->km", safe_wts, basis, basis)
    elif proj.ndim == 2:
        gram_raw = ein.contract("q,qdk,de,qem->km", safe_wts, basis, proj, basis)
    else:
        gram_raw = ein.contract("q,qdk,qde,qem->km", safe_wts, basis, proj, basis)
    gram = half * (gram_raw + gram_raw.T)

    self_adjoint = OperatorProperties(
        self_adjoint=True, evidence={"self_adjoint": "construction"}
    )
    eps = float(np.finfo(dtype).eps)
    eig_tol = (
        EigenTolerancePolicy()
        if eps <= 1e-12
        else EigenTolerancePolicy(
            relative=max(1e-6, 1024.0 * eps),
            absolute=max(1e-6, 1024.0 * eps),
            orthogonality=max(1e-6, 1024.0 * eps),
        )
    )
    solved = eigensolve(
        Eigenproblem(
            DenseLinearOperator(gram, properties=self_adjoint),
            problem_id=canonical_fingerprint(
                {
                    "kind": "support-rigid-mode-gram",
                    "dimension": dim,
                    "mode_count": mode_count,
                }
            ),
        ),
        policy=EigenSolvePolicy(
            DenseEigh(),
            count=mode_count,
            which="smallest-algebraic",
            tolerance=eig_tol,
        ),
    )
    eigenvalues = solved.eigenvalues
    lambda_min = eigenvalues[0]
    lambda_max = eigenvalues[-1]
    positive_max = lambda_max > zero
    safe_max = jnp.where(positive_max, lambda_max, one)
    condition_ratio = jnp.where(positive_max, lambda_min / safe_max, zero)
    constrained = (
        inputs_valid
        & has_weight
        & solved.successful
        & positive_max
        & (condition_ratio > zero)
        & (condition_ratio >= jnp.asarray(threshold, dtype=dtype))
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "support-rigid-mode-evidence",
            "dimension": dim,
            "mode_count": mode_count,
            "point_count": count,
            "projector_rank": 0 if proj is None else proj.ndim,
            "minimum_ratio_threshold": threshold,
            "dtype": str(dtype),
        }
    )
    return SupportRigidModeEvidence(
        dimension=dim,
        mode_count=mode_count,
        gram_matrix=gram,
        eigenvalues=eigenvalues,
        condition_ratio=condition_ratio,
        minimum_ratio_threshold=threshold,
        constrained=constrained,
        evidence_id=evidence_id,
    )


class UnfittedResolutionStatus(IntFlag):
    """Bitmask of pre-solve unfitted geometric and support resolution flags."""

    RESOLVED = 0
    THIN_WALL = 1
    NARROW_CREVICE = 2
    LOAD_SUPPORT_CLOSE = 4
    UNDERRESOLVED_SUPPORT = 8
    UNCONSTRAINED_RIGID_MODES = 16


@final
class UnfittedResolutionEvidence(StrictModule, NonTrainableState):
    """Pre-solve unfitted geometric resolution and support constraint audit."""

    mesh_spacing: float = eqx.field(static=True)
    minimum_wall_thickness: float = eqx.field(static=True)
    minimum_crevice_gap: float = eqx.field(static=True)
    load_support_gap: float = eqx.field(static=True)
    support_area: float = eqx.field(static=True)
    status: UnfittedResolutionStatus = eqx.field(static=True)
    accepted: bool = eqx.field(static=True)
    rigid_mode_evidence: SupportRigidModeEvidence | None
    evidence_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        mesh_spacing: float,
        minimum_wall_thickness: float,
        minimum_crevice_gap: float,
        load_support_gap: float,
        support_area: float,
        status: UnfittedResolutionStatus,
        accepted: bool,
        rigid_mode_evidence: SupportRigidModeEvidence | None = None,
    ) -> None:
        spacing = positive_finite_float(mesh_spacing, "mesh_spacing")
        wall = _validate_nonnegative_maybe_inf(
            minimum_wall_thickness, "minimum_wall_thickness"
        )
        crevice = _validate_nonnegative_maybe_inf(
            minimum_crevice_gap, "minimum_crevice_gap"
        )
        gap = _validate_nonnegative_maybe_inf(load_support_gap, "load_support_gap")
        area = _validate_nonnegative_factor(support_area, "support_area")
        if not isinstance(status, UnfittedResolutionStatus):
            raise TypeError("status must be an UnfittedResolutionStatus.")
        accepted_ = bool(accepted)
        self.mesh_spacing = spacing
        self.minimum_wall_thickness = wall
        self.minimum_crevice_gap = crevice
        self.load_support_gap = gap
        self.support_area = area
        self.status = status
        self.accepted = accepted_
        self.rigid_mode_evidence = rigid_mode_evidence
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "unfitted-resolution-evidence",
                "mesh_spacing": spacing,
                "minimum_wall_thickness": _fingerprint_distance(wall),
                "minimum_crevice_gap": _fingerprint_distance(crevice),
                "load_support_gap": _fingerprint_distance(gap),
                "support_area": area,
                "status": int(status),
                "accepted": accepted_,
                "rigid_mode_evidence": (
                    None
                    if rigid_mode_evidence is None
                    else rigid_mode_evidence.evidence_id
                ),
            }
        )


def _validate_nonnegative_maybe_inf(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    scalar = float(value)
    if math.isnan(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be non-negative and non-NaN.")
    return scalar


def _ray_aabb_enter(
    origin: np.ndarray,
    direction: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    limit: float,
    /,
) -> float:
    """Return ray entry distance ``>= 0`` into AABB if ``< limit``, else ``inf``."""
    t_enter = 0.0
    t_exit = limit
    pad = 1e-12
    for axis in range(3):
        o = float(origin[axis])
        d = float(direction[axis])
        lo = float(box_min[axis]) - pad
        hi = float(box_max[axis]) + pad
        if d == 0.0:
            if o < lo or o > hi:
                return math.inf
            continue
        inv_d = 1.0 / d
        t0 = (lo - o) * inv_d
        t1 = (hi - o) * inv_d
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return math.inf
    return t_enter


def _moller_trumbore_leaf(
    origin: np.ndarray,
    direction: np.ndarray,
    source_face: int,
    faces: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_min: float,
    best_t: float,
    /,
) -> float:
    """Vectorized Möller–Trumbore ray-triangle hit test over one BVH leaf."""
    candidates = faces[(faces >= 0) & (faces != source_face)]
    if candidates.size == 0:
        return best_t
    tri_v0 = v0[candidates]
    tri_e1 = e1[candidates]
    tri_e2 = e2[candidates]
    h_vec = np.cross(direction[None, :], tri_e2)
    det = np.sum(tri_e1 * h_vec, axis=-1)
    scale = np.linalg.norm(tri_e1, axis=-1) * np.linalg.norm(tri_e2, axis=-1)
    valid = np.abs(det) > 1e-12 * np.maximum(scale, 1e-30)
    if not np.any(valid):
        return best_t
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    s_vec = origin[None, :] - tri_v0
    u = inv_det * np.sum(s_vec * h_vec, axis=-1)
    q_vec = np.cross(s_vec, tri_e1)
    v = inv_det * (q_vec @ direction)
    t = inv_det * np.sum(tri_e2 * q_vec, axis=-1)
    bary_tol = 1e-9
    hit = (
        valid
        & (u >= -bary_tol)
        & (v >= -bary_tol)
        & (u + v <= 1.0 + bary_tol)
        & (t > t_min)
        & (t < best_t)
    )
    if not np.any(hit):
        return best_t
    return float(np.min(t[hit]))


def _trace_bvh_ray(
    origin: np.ndarray,
    direction: np.ndarray,
    source_face: int,
    tree: tuple[np.ndarray, ...],
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_min: float,
    /,
) -> float:
    """Trace nearest forward ray hit ``t > t_min`` through host BVH arrays."""
    bbox_min, bbox_max, left, right, leaf_id, leaf_items = tree[:6]
    best_t = math.inf
    root_t = _ray_aabb_enter(origin, direction, bbox_min[0], bbox_max[0], best_t)
    if not math.isfinite(root_t):
        return math.inf
    heap: list[tuple[float, int]] = [(root_t, 0)]
    while heap:
        node_t, node = heapq.heappop(heap)
        if node_t >= best_t:
            break
        leaf = int(leaf_id[node])
        if leaf >= 0:
            best_t = _moller_trumbore_leaf(
                origin,
                direction,
                source_face,
                leaf_items[leaf],
                v0,
                e1,
                e2,
                t_min,
                best_t,
            )
            continue
        for child in (int(left[node]), int(right[node])):
            if child < 0:
                continue
            child_t = _ray_aabb_enter(
                origin, direction, bbox_min[child], bbox_max[child], best_t
            )
            if child_t < best_t:
                heapq.heappush(heap, (child_t, child))
    return best_t


def _sample_surface_rays(
    triangles: np.ndarray,
    face_areas: np.ndarray,
    face_normals: np.ndarray,
    ray_samples: int,
    seed: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample surface ray origins, normals, and source face IDs."""
    face_count = triangles.shape[0]
    centroids = np.mean(triangles, axis=1)
    rng = np.random.default_rng(seed)
    probs = face_areas / float(np.sum(face_areas))
    if face_count <= ray_samples:
        extra = ray_samples - face_count
        if extra == 0:
            return (
                centroids,
                face_normals,
                np.arange(face_count, dtype=np.int64),
            )
        extra_faces = rng.choice(face_count, size=extra, p=probs).astype(np.int64)
        extra_origins = _sample_interior_barycentric(triangles[extra_faces], rng)
        return (
            np.concatenate((centroids, extra_origins), axis=0),
            np.concatenate((face_normals, face_normals[extra_faces]), axis=0),
            np.concatenate((np.arange(face_count, dtype=np.int64), extra_faces), axis=0),
        )
    chosen = rng.choice(face_count, size=ray_samples, p=probs).astype(np.int64)
    origins = _sample_interior_barycentric(triangles[chosen], rng)
    return origins, face_normals[chosen], chosen


def _sample_interior_barycentric(
    triangles: np.ndarray, rng: np.random.Generator, /
) -> np.ndarray:
    count = triangles.shape[0]
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    # Pull points slightly inward from triangle edges to prevent edge-grazing self-hits.
    shrink = 0.9
    offset = (1.0 - shrink) / 3.0
    w0 = offset + shrink * b0
    w1 = offset + shrink * b1
    w2 = offset + shrink * b2
    return (
        w0[:, None] * triangles[:, 0]
        + w1[:, None] * triangles[:, 1]
        + w2[:, None] * triangles[:, 2]
    )


def _segment_segment_distance_sq(
    p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray, /
) -> float:
    """Exact squared Euclidean distance between 3D closed segments ``[p0, p1]`` and ``[q0, q1]``."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-30
    if a <= eps and e <= eps:
        return float(np.dot(r, r))
    if a <= eps:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    diff = r + s * d1 - t * d2
    return float(np.dot(diff, diff))


def _aabb_aabb_distance_sq(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray, /
) -> float:
    delta = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.dot(delta, delta))


def _submesh_bvh(
    vertices: np.ndarray, faces: np.ndarray, selected_ids: np.ndarray, /
) -> tuple[TriangleMesh, TriangleBVH]:
    sub_faces = faces[selected_ids]
    unique_verts, inverse = np.unique(sub_faces, return_inverse=True)
    compact_vertices = vertices[unique_verts]
    compact_faces = inverse.reshape((-1, 3)).astype(np.int32)
    mesh = TriangleMesh(compact_vertices, compact_faces)
    return mesh, TriangleBVH(mesh)


_TRI_EDGES = ((0, 1), (1, 2), (2, 0))


def _leaf_edge_pair_distance_sq(
    support_tris: np.ndarray,
    load_tris: np.ndarray,
    s_items_row: np.ndarray,
    l_items_row: np.ndarray,
    best_sq: float,
    /,
) -> float:
    """Evaluate all 3x3 edge pairs between two BVH leaf triangle buckets."""
    s_idx = s_items_row[s_items_row >= 0]
    l_idx = l_items_row[l_items_row >= 0]
    for si in s_idx.tolist():
        tri_s = support_tris[si]
        for li in l_idx.tolist():
            tri_l = load_tris[li]
            for ea, eb in _TRI_EDGES:
                for fa, fb in _TRI_EDGES:
                    d2 = _segment_segment_distance_sq(
                        tri_s[ea], tri_s[eb], tri_l[fa], tri_l[fb]
                    )
                    if d2 < best_sq:
                        best_sq = d2
    return best_sq


def _edge_pair_refinement(
    support_tris: np.ndarray,
    load_tris: np.ndarray,
    support_tree: tuple[np.ndarray, ...],
    load_tree: tuple[np.ndarray, ...],
    upper_sq: float,
    /,
) -> float:
    """Refine patch-to-patch squared distance over BVH leaf edge pairs below ``upper_sq``."""
    s_min, s_max, s_left, s_right, s_leaf, s_items = support_tree[:6]
    l_min, l_max, l_left, l_right, l_leaf, l_items = load_tree[:6]
    best_sq = upper_sq
    root_d2 = _aabb_aabb_distance_sq(s_min[0], s_max[0], l_min[0], l_max[0])
    if root_d2 >= best_sq:
        return best_sq
    heap: list[tuple[float, int, int]] = [(root_d2, 0, 0)]
    while heap:
        pair_d2, s_node, l_node = heapq.heappop(heap)
        if pair_d2 >= best_sq:
            break
        s_lid = int(s_leaf[s_node])
        l_lid = int(l_leaf[l_node])
        if s_lid >= 0 and l_lid >= 0:
            best_sq = _leaf_edge_pair_distance_sq(
                support_tris, load_tris, s_items[s_lid], l_items[l_lid], best_sq
            )
            continue
        split_support = s_lid < 0 and (
            l_lid >= 0
            or float(np.sum(s_max[s_node] - s_min[s_node]))
            >= float(np.sum(l_max[l_node] - l_min[l_node]))
        )
        if split_support:
            for child in (int(s_left[s_node]), int(s_right[s_node])):
                if child >= 0:
                    d2 = _aabb_aabb_distance_sq(
                        s_min[child], s_max[child], l_min[l_node], l_max[l_node]
                    )
                    if d2 < best_sq:
                        heapq.heappush(heap, (d2, child, l_node))
        else:
            for child in (int(l_left[l_node]), int(l_right[l_node])):
                if child >= 0:
                    d2 = _aabb_aabb_distance_sq(
                        s_min[s_node], s_max[s_node], l_min[child], l_max[child]
                    )
                    if d2 < best_sq:
                        heapq.heappush(heap, (d2, s_node, child))
    return best_sq


def _patch_to_patch_distance(
    vertices: np.ndarray,
    faces: np.ndarray,
    support_ids: np.ndarray,
    load_ids: np.ndarray,
    /,
) -> float:
    """Compute exact minimum Euclidean distance between two surface patch selections."""
    if np.intersect1d(support_ids, load_ids).size > 0:
        return 0.0
    support_mesh, support_bvh = _submesh_bvh(vertices, faces, support_ids)
    load_mesh, load_bvh = _submesh_bvh(vertices, faces, load_ids)
    d_load_to_support = float(
        np.min(
            np.asarray(support_bvh.query(load_mesh.vertices).distance, dtype=np.float64)
        )
    )
    d_support_to_load = float(
        np.min(
            np.asarray(load_bvh.query(support_mesh.vertices).distance, dtype=np.float64)
        )
    )
    upper = min(d_load_to_support, d_support_to_load)
    if upper <= 0.0:
        return 0.0
    best_sq = _edge_pair_refinement(
        np.asarray(support_mesh.triangles, dtype=np.float64),
        np.asarray(load_mesh.triangles, dtype=np.float64),
        host_tree_arrays(support_bvh.bvh),
        host_tree_arrays(load_bvh.bvh),
        upper * upper,
    )
    return math.sqrt(max(best_sq, 0.0))


def _validated_selection_ids(
    selection: SurfaceSelection, face_count: int, label: str, /
) -> np.ndarray:
    ids = np.asarray(selection.cell_global_ids, dtype=np.int64)
    if ids.size == 0 or np.any(ids < 0) or np.any(ids >= face_count):
        raise ValueError(
            f"{label} contains face indices outside the surface mesh [0, {face_count})."
        )
    return ids


def _support_degree2_quadrature(
    triangles: np.ndarray,
    face_areas: np.ndarray,
    support_ids: np.ndarray,
    support_projectors: ArrayLike | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact 3-point degree-2 triangle quadrature integrating ``R(x)^T P_D R(x)``."""
    sub_tris = triangles[support_ids]
    m0 = 0.5 * (sub_tris[:, 1] + sub_tris[:, 2])
    m1 = 0.5 * (sub_tris[:, 2] + sub_tris[:, 0])
    m2 = 0.5 * (sub_tris[:, 0] + sub_tris[:, 1])
    points = np.stack((m0, m1, m2), axis=1).reshape((-1, 3))
    weights = np.repeat(face_areas[support_ids] / 3.0, 3)
    if support_projectors is None:
        return points, weights, None
    raw_proj = np.asarray(support_projectors)
    if np.iscomplexobj(raw_proj) or not np.issubdtype(raw_proj.dtype, np.number):
        raise TypeError("support_projectors must be real-valued.")
    proj = np.asarray(raw_proj, dtype=np.float64)
    if proj.shape == (3, 3):
        return points, weights, proj
    if proj.shape == (support_ids.size, 3, 3):
        return points, weights, np.repeat(proj, 3, axis=0)
    raise ValueError(
        "support_projectors must have shape (3, 3) or (num_support_faces, 3, 3)."
    )


def _measure_surface_ray_gaps(
    vertices: np.ndarray,
    triangles: np.ndarray,
    face_areas: np.ndarray,
    face_normals: np.ndarray,
    tree: tuple[np.ndarray, ...],
    samples: int,
    seed: int,
    /,
) -> tuple[float, float]:
    """Trace inward and outward surface rays to estimate minimum wall thickness and crevice gap."""
    v0 = triangles[:, 0]
    e1 = triangles[:, 1] - v0
    e2 = triangles[:, 2] - v0
    bbox_diag = float(np.linalg.norm(np.max(vertices, axis=0) - np.min(vertices, axis=0)))
    t_min = 1e-9 * max(bbox_diag, 1e-12)
    origins, normals, source_faces = _sample_surface_rays(
        triangles, face_areas, face_normals, samples, seed
    )
    min_wall = math.inf
    min_crevice = math.inf
    for idx in range(origins.shape[0]):
        origin = origins[idx]
        normal = normals[idx]
        src = int(source_faces[idx])
        inward_hit = _trace_bvh_ray(origin, -normal, src, tree, v0, e1, e2, t_min)
        if inward_hit < min_wall:
            min_wall = inward_hit
        outward_hit = _trace_bvh_ray(origin, normal, src, tree, v0, e1, e2, t_min)
        if outward_hit < min_crevice:
            min_crevice = outward_hit
    return min_wall, min_crevice


@checked
def audit_unfitted_resolution(
    surface_bvh: TriangleBVH,
    /,
    *,
    mesh_spacing: float,
    support_selection: SurfaceSelection | None = None,
    load_selection: SurfaceSelection | None = None,
    wall_thickness_factor: float = 4.0,
    crevice_gap_factor: float = 1.0,
    load_support_gap_factor: float = 3.0,
    support_area_factor: float = 50.0,
    ray_samples: int = 256,
    seed: int = 0,
    support_projectors: ArrayLike | None = None,
) -> UnfittedResolutionEvidence:
    """Audit unfitted background-mesh geometric resolution and Dirichlet support well-posedness.

    Uses deterministic host-side BVH-accelerated Möller–Trumbore ray casting to
    measure Shape Diameter wall thickness (inward ``-n`` rays) and crevice gap
    (outward ``+n`` rays), exact BVH inter-patch distance between load and
    support selections, support patch area, and rigid-body mode certification.
    """
    spacing = positive_finite_float(mesh_spacing, "mesh_spacing")
    wall_factor = _validate_nonnegative_factor(
        wall_thickness_factor, "wall_thickness_factor"
    )
    crevice_factor = _validate_nonnegative_factor(
        crevice_gap_factor, "crevice_gap_factor"
    )
    gap_factor = _validate_nonnegative_factor(
        load_support_gap_factor, "load_support_gap_factor"
    )
    area_factor = _validate_nonnegative_factor(support_area_factor, "support_area_factor")
    samples = positive_integer(ray_samples, "ray_samples")
    seed_ = nonnegative_integer(seed, "seed")

    vertices = np.asarray(surface_bvh.vertices, dtype=np.float64)
    faces = np.asarray(surface_bvh.faces, dtype=np.int32)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=-1)
    face_areas = 0.5 * double_area
    face_normals = cross / double_area[:, None]
    min_wall, min_crevice = _measure_surface_ray_gaps(
        vertices,
        triangles,
        face_areas,
        face_normals,
        host_tree_arrays(surface_bvh.bvh),
        samples,
        seed_,
    )

    status = UnfittedResolutionStatus.RESOLVED
    if min_wall < wall_factor * spacing:
        status |= UnfittedResolutionStatus.THIN_WALL
    if min_crevice < crevice_factor * spacing:
        status |= UnfittedResolutionStatus.NARROW_CREVICE

    face_count = faces.shape[0]
    support_ids: np.ndarray | None = None
    load_ids: np.ndarray | None = None
    support_area = 0.0
    rigid_evidence: SupportRigidModeEvidence | None = None
    if support_selection is not None:
        support_ids = _validated_selection_ids(
            support_selection, face_count, "support_selection"
        )
        support_area = float(np.sum(face_areas[support_ids]))
        if support_area < area_factor * (spacing * spacing):
            status |= UnfittedResolutionStatus.UNDERRESOLVED_SUPPORT
        quad_pts, quad_wts, quad_proj = _support_degree2_quadrature(
            triangles, face_areas, support_ids, support_projectors
        )
        rigid_evidence = certify_support_rigid_modes(
            quad_pts, quad_wts, projectors=quad_proj, dimension=3
        )
        if not bool(rigid_evidence.constrained):
            status |= UnfittedResolutionStatus.UNCONSTRAINED_RIGID_MODES
    if load_selection is not None:
        load_ids = _validated_selection_ids(load_selection, face_count, "load_selection")

    load_support_gap = math.inf
    if support_ids is not None and load_ids is not None:
        load_support_gap = _patch_to_patch_distance(
            vertices, faces, support_ids, load_ids
        )
        if load_support_gap < gap_factor * spacing:
            status |= UnfittedResolutionStatus.LOAD_SUPPORT_CLOSE

    return UnfittedResolutionEvidence(
        mesh_spacing=spacing,
        minimum_wall_thickness=min_wall,
        minimum_crevice_gap=min_crevice,
        load_support_gap=load_support_gap,
        support_area=support_area,
        status=status,
        accepted=status == UnfittedResolutionStatus.RESOLVED,
        rigid_mode_evidence=rigid_evidence,
    )


__all__ = [
    "SupportRigidModeEvidence",
    "UnfittedResolutionEvidence",
    "UnfittedResolutionStatus",
    "audit_unfitted_resolution",
    "certify_support_rigid_modes",
]
