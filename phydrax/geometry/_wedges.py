#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Diffraction wedge topology extraction and edge BVH construction.

Extracts convex diffracting wedges and optional thin-screen free edges from an
oriented triangle mesh with exact exterior wedge factors ``n = (2*pi - alpha)/pi``,
abutting-edge suppression under ``contact_tolerance_m``, and a packed edge BVH
for deterministic diffraction seeding in wave propagation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final, Literal, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from .._bvh import BVHBuildKind, BVHBuildPolicy, PackedBVH, prepare_bvh
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar
from ..typing import Bool, checked, Dim, Float64, Int32, Size


class WedgeEdgeDim(Dim, minimum=0):
    """Number of extracted diffraction wedge edges."""


@final
class WedgeExtractionPolicy(StrictModule, NonTrainableState):
    """Policy governing diffraction edge extraction from triangle meshes.

    ``min_dihedral_rad`` and ``max_dihedral_rad`` bound the exterior normal
    bend angle ``beta = pi - alpha = (n - 1) * pi`` of convex wedges (where
    ``alpha`` is the interior solid angle and ``n = (2 * pi - alpha) / pi``).
    Coplanar edges have ``beta = 0`` and concave edges have ``beta < 0``.
    """

    min_dihedral_rad: float = eqx.field(static=True)
    max_dihedral_rad: float = eqx.field(static=True)
    contact_tolerance_m: float = eqx.field(static=True)
    include_free_edges: bool = eqx.field(static=True)
    object_diffraction_mask: tuple[bool, ...] | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        min_dihedral_rad: float = 0.05,
        max_dihedral_rad: float = math.pi,
        contact_tolerance_m: float = 1.0e-3,
        include_free_edges: bool = True,
        object_diffraction_mask: Sequence[bool] | None = None,
    ) -> None:
        min_d = finite_real_scalar(min_dihedral_rad, "min_dihedral_rad")
        max_d = finite_real_scalar(max_dihedral_rad, "max_dihedral_rad")
        if min_d <= 0.0 or min_d > math.pi:
            raise ValueError("min_dihedral_rad must lie in (0, pi].")
        if max_d < min_d or max_d > math.pi + 1.0e-9:
            raise ValueError("max_dihedral_rad must lie in [min_dihedral_rad, pi].")
        tol = finite_real_scalar(contact_tolerance_m, "contact_tolerance_m")
        if tol < 0.0:
            raise ValueError("contact_tolerance_m must be non-negative.")
        if not isinstance(include_free_edges, bool):
            raise TypeError("include_free_edges must be a bool.")
        mask_tuple: tuple[bool, ...] | None = None
        if object_diffraction_mask is not None:
            raw_mask = tuple(object_diffraction_mask)
            if any(not isinstance(item, bool) for item in raw_mask):
                raise TypeError("object_diffraction_mask must contain bool entries.")
            mask_tuple = raw_mask
        self.min_dihedral_rad = min_d
        self.max_dihedral_rad = max_d
        self.contact_tolerance_m = tol
        self.include_free_edges = include_free_edges
        self.object_diffraction_mask = mask_tuple
        self.policy_id = canonical_fingerprint(
            {
                "kind": "wedge-extraction-policy",
                "min_dihedral_rad": min_d,
                "max_dihedral_rad": max_d,
                "contact_tolerance_m": tol,
                "include_free_edges": include_free_edges,
                "object_diffraction_mask": (
                    None if mask_tuple is None else list(mask_tuple)
                ),
            }
        )


@final
class WedgeExtractionEvidence(StrictModule, NonTrainableState):
    """Exact counts of candidate, filtered, suppressed, and extracted edges."""

    total_unique_edges: int = eqx.field(static=True)
    extracted_edge_count: int = eqx.field(static=True)
    free_edge_count: int = eqx.field(static=True)
    coplanar_filtered_count: int = eqx.field(static=True)
    concave_filtered_count: int = eqx.field(static=True)
    nonmanifold_skipped_count: int = eqx.field(static=True)
    contact_suppressed_count: int = eqx.field(static=True)
    masked_object_skipped_count: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)


@final
class WedgeTopology(StrictModule, NonTrainableState):
    """Canonical fixed-shape diffraction wedge edge topology and edge BVH."""

    __strict_contract__ = True

    edge_start: Float64[WedgeEdgeDim, Literal[3]]
    edge_end: Float64[WedgeEdgeDim, Literal[3]]
    edge_axis: Float64[WedgeEdgeDim, Literal[3]]
    edge_length: Float64[WedgeEdgeDim]
    normal_zero: Float64[WedgeEdgeDim, Literal[3]]
    normal_n: Float64[WedgeEdgeDim, Literal[3]]
    exterior_wedge_factor: Float64[WedgeEdgeDim]
    face_zero_indices: Int32[WedgeEdgeDim]
    face_n_indices: Int32[WedgeEdgeDim]
    is_free_edge: Bool[WedgeEdgeDim]
    face_material_zero: Int32[WedgeEdgeDim]
    face_material_n: Int32[WedgeEdgeDim]
    edge_object_ids: Int32[WedgeEdgeDim]
    edge_bvh: PackedBVH | None
    edge_count: Size[WedgeEdgeDim] = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)


def _validate_mesh_inputs(
    vertices: ArrayLike,
    triangles: ArrayLike,
    face_material_ids: ArrayLike | None,
    face_object_ids: ArrayLike | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError("vertices must have shape (n_vertices >= 3, 3).")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices must be finite.")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError("triangles must have shape (n_triangles >= 1, 3).")
    if np.issubdtype(tris.dtype, np.bool_) or not np.issubdtype(tris.dtype, np.integer):
        raise TypeError("triangles must be an integer array.")
    if np.any(tris < 0) or np.any(tris >= verts.shape[0]):
        raise ValueError("triangles contains out-of-range vertex indices.")
    tris_i32 = tris.astype(np.int32, copy=False)
    n_tris = tris_i32.shape[0]

    if face_material_ids is None:
        mat_ids = np.full((n_tris,), -1, dtype=np.int32)
    else:
        raw_mat = np.asarray(face_material_ids)
        if (
            raw_mat.shape != (n_tris,)
            or np.issubdtype(raw_mat.dtype, np.bool_)
            or not np.issubdtype(raw_mat.dtype, np.integer)
        ):
            raise ValueError("face_material_ids must be an integer (n_triangles,) array.")
        mat_ids = raw_mat.astype(np.int32, copy=False)

    if face_object_ids is None:
        obj_ids = np.zeros((n_tris,), dtype=np.int32)
    else:
        raw_obj = np.asarray(face_object_ids)
        if (
            raw_obj.shape != (n_tris,)
            or np.issubdtype(raw_obj.dtype, np.bool_)
            or not np.issubdtype(raw_obj.dtype, np.integer)
        ):
            raise ValueError("face_object_ids must be an integer (n_triangles,) array.")
        if np.any(raw_obj < 0):
            raise ValueError("face_object_ids must be non-negative.")
        obj_ids = raw_obj.astype(np.int32, copy=False)
    return verts, tris_i32, mat_ids, obj_ids


def _point_triangle_distance_sq(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, /
) -> float:
    """Exact squared distance from point ``p`` to triangle ``(a, b, c)``."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.dot(ap, ap))
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.dot(bp, bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        diff = p - (a + v * ab)
        return float(np.dot(diff, diff))
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.dot(cp, cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        diff = p - (a + w * ac)
        return float(np.dot(diff, diff))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        diff = p - (b + w * (c - b))
        return float(np.dot(diff, diff))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    diff = p - (a + v * ab + w * ac)
    return float(np.dot(diff, diff))


def _edge_occluded_by_contact(
    midpoint: np.ndarray,
    edge_length: float,
    f0: int,
    f1: int,
    verts: np.ndarray,
    tris: np.ndarray,
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    tolerance: float,
    /,
) -> bool:
    if tolerance <= 0.0:
        return False
    eff_tol = min(tolerance, 0.25 * edge_length)
    tol_sq = eff_tol * eff_tol
    candidates = np.flatnonzero(
        np.all((midpoint >= tri_min - eff_tol) & (midpoint <= tri_max + eff_tol), axis=1)
    )
    for tri_idx in candidates:
        f_idx = int(tri_idx)
        if f_idx == f0 or f_idx == f1:
            continue
        tri = tris[f_idx]
        dist_sq = _point_triangle_distance_sq(
            midpoint, verts[tri[0]], verts[tri[1]], verts[tri[2]]
        )
        if dist_sq <= tol_sq:
            return True
    return False


def _exterior_wedge_factor(
    edge_axis: np.ndarray,
    n0: np.ndarray,
    n1: np.ndarray,
    /,
) -> float:
    """Return exterior wedge factor ``n = (2*pi - alpha)/pi`` in ``(0, 2]``."""
    t0 = np.cross(n0, edge_axis)
    t1 = np.cross(edge_axis, n1)
    t0_norm = float(np.linalg.norm(t0))
    t1_norm = float(np.linalg.norm(t1))
    if t0_norm <= 0.0 or t1_norm <= 0.0:
        return 1.0
    t0 = t0 / t0_norm
    t1 = t1 / t1_norm
    c = float(np.dot(t1, t0))
    s = float(np.dot(t1, n0))
    phi_ext = math.atan2(s, c) % (2.0 * math.pi)
    return phi_ext / math.pi


def _object_enabled(obj_id: int, mask: tuple[bool, ...] | None, /) -> bool:
    if mask is None:
        return True
    if obj_id < 0 or obj_id >= len(mask):
        return True
    return mask[obj_id]


def _build_edge_map(
    tris: np.ndarray, /
) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for f_idx in range(tris.shape[0]):
        tri = tris[f_idx]
        for k in range(3):
            u = int(tri[k])
            v = int(tri[(k + 1) % 3])
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((f_idx, u, v))
    return edge_map


class _WedgeEdgeRecord(NamedTuple):
    start: np.ndarray
    end: np.ndarray
    axis: np.ndarray
    length: float
    normal_zero: np.ndarray
    normal_n: np.ndarray
    exterior_factor: float
    face_zero: int
    face_n: int
    is_free: bool
    material_zero: int
    material_n: int
    object_id: int


def _classify_edge(
    incidents: list[tuple[int, int, int]],
    verts: np.ndarray,
    tris: np.ndarray,
    face_normals: np.ndarray,
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    mat_ids: np.ndarray,
    obj_ids: np.ndarray,
    policy: WedgeExtractionPolicy,
) -> tuple[str, _WedgeEdgeRecord | None]:
    if len(incidents) > 2:
        return "nonmanifold", None
    f0, u0, v0 = incidents[0]
    p_start, p_end = verts[u0], verts[v0]
    vec = p_end - p_start
    length = float(np.linalg.norm(vec))
    if length <= 0.0:
        return "skip", None
    axis = vec / length
    n0 = face_normals[f0]
    obj0 = int(obj_ids[f0])
    midpoint = 0.5 * (p_start + p_end)

    if len(incidents) == 1:
        if not policy.include_free_edges:
            return "skip", None
        if not _object_enabled(obj0, policy.object_diffraction_mask):
            return "masked", None
        if _edge_occluded_by_contact(
            midpoint,
            length,
            f0,
            -1,
            verts,
            tris,
            tri_min,
            tri_max,
            policy.contact_tolerance_m,
        ):
            return "contact", None
        return "free", _WedgeEdgeRecord(
            p_start,
            p_end,
            axis,
            length,
            n0,
            -n0,
            2.0,
            f0,
            -1,
            True,
            int(mat_ids[f0]),
            -1,
            obj0,
        )

    f1 = incidents[1][0]
    obj1 = int(obj_ids[f1])
    if not (
        _object_enabled(obj0, policy.object_diffraction_mask)
        or _object_enabled(obj1, policy.object_diffraction_mask)
    ):
        return "masked", None
    n1 = face_normals[f1]
    n_factor = _exterior_wedge_factor(axis, n0, n1)
    bend = (n_factor - 1.0) * math.pi
    if bend < -1.0e-9:
        return "concave", None
    if bend < policy.min_dihedral_rad or bend > policy.max_dihedral_rad:
        return "coplanar", None
    if _edge_occluded_by_contact(
        midpoint,
        length,
        f0,
        f1,
        verts,
        tris,
        tri_min,
        tri_max,
        policy.contact_tolerance_m,
    ):
        return "contact", None
    return "wedge", _WedgeEdgeRecord(
        p_start,
        p_end,
        axis,
        length,
        n0,
        n1,
        n_factor,
        f0,
        f1,
        False,
        int(mat_ids[f0]),
        int(mat_ids[f1]),
        obj0,
    )


def _pack_wedge_topology(
    records: list[_WedgeEdgeRecord], policy_id: str
) -> WedgeTopology:
    count = len(records)
    if count > 0:
        arr_start = np.stack([r.start for r in records], axis=0).astype(np.float64)
        arr_end = np.stack([r.end for r in records], axis=0).astype(np.float64)
        arr_axis = np.stack([r.axis for r in records], axis=0).astype(np.float64)
        arr_len = np.asarray([r.length for r in records], dtype=np.float64)
        arr_n0 = np.stack([r.normal_zero for r in records], axis=0).astype(np.float64)
        arr_nn = np.stack([r.normal_n for r in records], axis=0).astype(np.float64)
        arr_fac = np.asarray([r.exterior_factor for r in records], dtype=np.float64)
        arr_f0 = np.asarray([r.face_zero for r in records], dtype=np.int32)
        arr_fn = np.asarray([r.face_n for r in records], dtype=np.int32)
        arr_free = np.asarray([r.is_free for r in records], dtype=np.bool_)
        arr_m0 = np.asarray([r.material_zero for r in records], dtype=np.int32)
        arr_mn = np.asarray([r.material_n for r in records], dtype=np.int32)
        arr_obj = np.asarray([r.object_id for r in records], dtype=np.int32)
        edge_bvh: PackedBVH | None = prepare_bvh(
            np.minimum(arr_start, arr_end),
            np.maximum(arr_start, arr_end),
            policy=BVHBuildPolicy(kind=BVHBuildKind.SAH, leaf_size=4),
            dtype=jnp.float64,
        )
    else:
        arr_start = np.zeros((0, 3), dtype=np.float64)
        arr_end = np.zeros((0, 3), dtype=np.float64)
        arr_axis = np.zeros((0, 3), dtype=np.float64)
        arr_len = np.zeros((0,), dtype=np.float64)
        arr_n0 = np.zeros((0, 3), dtype=np.float64)
        arr_nn = np.zeros((0, 3), dtype=np.float64)
        arr_fac = np.zeros((0,), dtype=np.float64)
        arr_f0 = np.zeros((0,), dtype=np.int32)
        arr_fn = np.zeros((0,), dtype=np.int32)
        arr_free = np.zeros((0,), dtype=np.bool_)
        arr_m0 = np.zeros((0,), dtype=np.int32)
        arr_mn = np.zeros((0,), dtype=np.int32)
        arr_obj = np.zeros((0,), dtype=np.int32)
        edge_bvh = None

    topology_id = canonical_fingerprint(
        {
            "kind": "wedge-topology",
            "policy_id": policy_id,
            "edge_count": count,
            "arrays": array_tree_fingerprint(
                {
                    "start": arr_start,
                    "end": arr_end,
                    "factor": arr_fac,
                    "f0": arr_f0,
                    "fn": arr_fn,
                    "free": arr_free,
                }
            ),
        }
    )
    return WedgeTopology(
        edge_start=jnp.asarray(arr_start, dtype=jnp.float64),
        edge_end=jnp.asarray(arr_end, dtype=jnp.float64),
        edge_axis=jnp.asarray(arr_axis, dtype=jnp.float64),
        edge_length=jnp.asarray(arr_len, dtype=jnp.float64),
        normal_zero=jnp.asarray(arr_n0, dtype=jnp.float64),
        normal_n=jnp.asarray(arr_nn, dtype=jnp.float64),
        exterior_wedge_factor=jnp.asarray(arr_fac, dtype=jnp.float64),
        face_zero_indices=jnp.asarray(arr_f0, dtype=jnp.int32),
        face_n_indices=jnp.asarray(arr_fn, dtype=jnp.int32),
        is_free_edge=jnp.asarray(arr_free, dtype=jnp.bool_),
        face_material_zero=jnp.asarray(arr_m0, dtype=jnp.int32),
        face_material_n=jnp.asarray(arr_mn, dtype=jnp.int32),
        edge_object_ids=jnp.asarray(arr_obj, dtype=jnp.int32),
        edge_bvh=edge_bvh,
        edge_count=count,
        topology_id=topology_id,
    )


@checked
def extract_wedge_topology(
    vertices: ArrayLike,
    triangles: ArrayLike,
    /,
    *,
    policy: WedgeExtractionPolicy | None = None,
    face_material_ids: ArrayLike | None = None,
    face_object_ids: ArrayLike | None = None,
) -> tuple[WedgeTopology, WedgeExtractionEvidence]:
    """Extract canonical diffraction wedges and edge BVH from an oriented mesh."""
    policy_ = WedgeExtractionPolicy() if policy is None else policy
    verts, tris, mat_ids, obj_ids = _validate_mesh_inputs(
        vertices, triangles, face_material_ids, face_object_ids
    )
    tri_verts = verts[tris]
    cross = np.cross(tri_verts[:, 1] - tri_verts[:, 0], tri_verts[:, 2] - tri_verts[:, 0])
    norms = np.linalg.norm(cross, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("triangles must be nondegenerate with positive area.")
    face_normals = cross / norms[:, None]
    tri_min = np.min(tri_verts, axis=1)
    tri_max = np.max(tri_verts, axis=1)
    edge_map = _build_edge_map(tris)

    kept: list[_WedgeEdgeRecord] = []
    counts = {
        "free": 0,
        "coplanar": 0,
        "concave": 0,
        "nonmanifold": 0,
        "contact": 0,
        "masked": 0,
    }
    for key in sorted(edge_map):
        disposition, record = _classify_edge(
            edge_map[key],
            verts,
            tris,
            face_normals,
            tri_min,
            tri_max,
            mat_ids,
            obj_ids,
            policy_,
        )
        if disposition in counts:
            counts[disposition] += 1
        if record is not None:
            kept.append(record)

    topology = _pack_wedge_topology(kept, policy_.policy_id)
    evidence_id = canonical_fingerprint(
        {
            "kind": "wedge-extraction-evidence",
            "topology_id": topology.topology_id,
            "total_unique_edges": len(edge_map),
            "free_edge_count": counts["free"],
            "coplanar_filtered_count": counts["coplanar"],
            "concave_filtered_count": counts["concave"],
            "nonmanifold_skipped_count": counts["nonmanifold"],
            "contact_suppressed_count": counts["contact"],
            "masked_object_skipped_count": counts["masked"],
        }
    )
    evidence = WedgeExtractionEvidence(
        total_unique_edges=len(edge_map),
        extracted_edge_count=topology.edge_count,
        free_edge_count=counts["free"],
        coplanar_filtered_count=counts["coplanar"],
        concave_filtered_count=counts["concave"],
        nonmanifold_skipped_count=counts["nonmanifold"],
        contact_suppressed_count=counts["contact"],
        masked_object_skipped_count=counts["masked"],
        evidence_id=evidence_id,
    )
    return topology, evidence


__all__ = [
    "WedgeEdgeDim",
    "WedgeExtractionEvidence",
    "WedgeExtractionPolicy",
    "WedgeTopology",
    "extract_wedge_topology",
]
