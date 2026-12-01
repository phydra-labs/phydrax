#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tetrahedral volume and triangle surface deformable skinning with exact duality.

Host preparation binds arbitrary render or collision mesh vertices into a rest-pose
simulation tetrahedral mesh (using ``PreparedSimplicialCellLocator`` with exact
closest-boundary-face fallback) or a rest-pose simulation triangle mesh (using
barycentric ``(u, v)`` coordinates plus an offset along area-weighted interpolated
vertex normals).

Runtime evaluation and virtual-work force pullback are pure JAX, differentiable,
and certified by ``SkinningDualityEvidence``.
"""

from __future__ import annotations

from math import isfinite
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import domain_guard, safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import Bool, checked, Dim, Float, Int32, Scalar
from .._cell_mesh import CellMesh
from .._simplicial_locator import (
    PreparedSimplicialCellLocator,
    SimplicialLocationPolicy,
)
from ._cell_map import prepare_finite_element_cell_map
from ._generic import FiniteElementFieldSpec, FiniteElementPlan
from ._reference import lagrange_element


class SimVertexDim(Dim, minimum=1):
    """Vertices of the driving simulation mesh."""


class SimTetDim(Dim, minimum=1):
    """Tetrahedra of the driving volumetric simulation mesh."""


class SimTriDim(Dim, minimum=1):
    """Triangles of the driving surface simulation mesh."""


class SkinnedVertexDim(Dim, minimum=1):
    """Embedded render or collision vertices driven by the simulation mesh."""


def _validate_positions_3d(value: ArrayLike, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1:] != (3,) or raw.shape[0] < 1:
        raise ValueError(
            f"{name} must have shape (vertex_count, 3) with at least one vertex."
        )
    if not np.issubdtype(raw.dtype, np.floating):
        raise TypeError(f"{name} must contain real floating-point coordinates.")
    coords = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"{name} must contain finite coordinates.")
    return coords


def _validate_simplex_topology(
    value: ArrayLike,
    vertex_count: int,
    arity: int,
    name: str,
    /,
) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1:] != (arity,) or raw.shape[0] < 1:
        raise ValueError(
            f"{name} must have shape (element_count, {arity}) with at least one cell."
        )
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{name} must contain integer vertex indices.")
    cells = np.asarray(raw, dtype=np.int32)
    if np.any(cells < 0) or np.any(cells >= vertex_count):
        raise ValueError(f"{name} contains out-of-range vertex indices.")
    sorted_cells = np.sort(cells, axis=1)
    if np.any(np.diff(sorted_cells, axis=1) == 0):
        raise ValueError(f"{name} cannot repeat vertices inside one simplex.")
    return cells


def _validate_positive_tetrahedra_host(
    positions: np.ndarray,
    tetrahedra: np.ndarray,
    volume_tolerance: float,
    /,
) -> None:
    corners = positions[tetrahedra]
    e1 = corners[:, 1] - corners[:, 0]
    e2 = corners[:, 2] - corners[:, 0]
    e3 = corners[:, 3] - corners[:, 0]
    volumes = np.sum(e1 * np.cross(e2, e3), axis=-1) / 6.0
    if np.any(~np.isfinite(volumes)) or np.any(volumes <= volume_tolerance):
        raise ValueError(
            "Rest-pose simulation tetrahedra must have strictly positive finite volume."
        )


def _validate_nondegenerate_triangles_host(
    positions: np.ndarray,
    triangles: np.ndarray,
    area_tolerance: float,
    /,
) -> None:
    corners = positions[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    if np.any(~np.isfinite(areas)) or np.any(areas <= area_tolerance):
        raise ValueError(
            "Rest-pose simulation triangles must have strictly positive finite area."
        )


def _closest_point_on_triangle_host(
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Voronoi-region closest point on triangle (a, b, c) with barycentrics."""
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        bary = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return a, bary, float(np.dot(ap, ap))

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        bary = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return b, bary, float(np.dot(bp, bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 0.0 else 0.0
        closest = a + v * ab
        diff = point - closest
        bary = np.array([1.0 - v, v, 0.0], dtype=np.float64)
        return closest, bary, float(np.dot(diff, diff))

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        bary = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return c, bary, float(np.dot(cp, cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 0.0 else 0.0
        closest = a + w * ac
        diff = point - closest
        bary = np.array([1.0 - w, 0.0, w], dtype=np.float64)
        return closest, bary, float(np.dot(diff, diff))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 0.0 else 0.0
        closest = b + w * (c - b)
        diff = point - closest
        bary = np.array([0.0, 1.0 - w, w], dtype=np.float64)
        return closest, bary, float(np.dot(diff, diff))

    denom = va + vb + vc
    inv_denom = 1.0 / denom if denom > 0.0 else 0.0
    v = vb * inv_denom
    w = vc * inv_denom
    u = 1.0 - v - w
    closest = u * a + v * b + w * c
    diff = point - closest
    bary = np.array([u, v, w], dtype=np.float64)
    return closest, bary, float(np.dot(diff, diff))


def _tet_boundary_faces_host(tetrahedra: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Extract exterior boundary faces and their owning tetrahedron indices."""
    local_faces = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
    counts: dict[tuple[int, int, int], list[tuple[int, tuple[int, int, int]]]] = {}
    for tet_idx, tet in enumerate(tetrahedra.tolist()):
        for f0, f1, f2 in local_faces:
            verts = (int(tet[f0]), int(tet[f1]), int(tet[f2]))
            key = tuple(sorted(verts))
            counts.setdefault((key[0], key[1], key[2]), []).append((tet_idx, verts))
    faces: list[tuple[int, int, int]] = []
    owners: list[int] = []
    for key in sorted(counts):
        entries = counts[key]
        if len(entries) == 1:
            owner, verts = entries[0]
            faces.append(verts)
            owners.append(owner)
    if not faces:
        for tet_idx, tet in enumerate(tetrahedra.tolist()):
            for f0, f1, f2 in local_faces:
                faces.append((int(tet[f0]), int(tet[f1]), int(tet[f2])))
                owners.append(tet_idx)
    return np.asarray(faces, dtype=np.int32), np.asarray(owners, dtype=np.int32)


def _tet_affine_barycentric_host(
    point: np.ndarray,
    tet_corners: np.ndarray,
    /,
) -> np.ndarray:
    """Compute exact affine barycentric coordinates ``(u, v, w, t)`` in one tet."""
    dm = np.stack(
        (
            tet_corners[1] - tet_corners[0],
            tet_corners[2] - tet_corners[0],
            tet_corners[3] - tet_corners[0],
        ),
        axis=1,
    )
    rhs = point - tet_corners[0]
    vwt = np.linalg.solve(dm, rhs)
    u = 1.0 - float(vwt[0] + vwt[1] + vwt[2])
    return np.array([u, float(vwt[0]), float(vwt[1]), float(vwt[2])], dtype=np.float64)


def _host_area_weighted_vertex_normals(
    positions: np.ndarray,
    triangles: np.ndarray,
    tolerance: float,
    /,
) -> np.ndarray:
    corners = positions[triangles]
    area_vectors = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    accum = np.zeros_like(positions, dtype=np.float64)
    for local_idx in range(3):
        np.add.at(accum, triangles[:, local_idx], area_vectors)
    norms = np.linalg.norm(accum, axis=-1)
    valid = norms > tolerance
    safe_norms = np.where(valid, norms, 1.0)
    normals = np.where(valid[:, None], accum / safe_norms[:, None], 0.0)
    fallback = np.zeros_like(normals)
    fallback[:, 2] = 1.0
    return np.where(valid[:, None], normals, fallback)


def _eval_surface_point_host(
    tri_pos: np.ndarray,
    tri_normals: np.ndarray,
    face_normal: np.ndarray,
    u: float,
    v: float,
    offset: float,
    tolerance: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    w = 1.0 - u - v
    base = u * tri_pos[0] + v * tri_pos[1] + w * tri_pos[2]
    interp_n = u * tri_normals[0] + v * tri_normals[1] + w * tri_normals[2]
    n_norm = float(np.linalg.norm(interp_n))
    unit_n = interp_n / n_norm if n_norm > tolerance else face_normal
    return base + offset * unit_n, unit_n


def _refine_surface_binding_host(
    point: np.ndarray,
    tri_pos: np.ndarray,
    tri_normals: np.ndarray,
    face_normal: np.ndarray,
    u_init: float,
    v_init: float,
    offset_init: float,
    tolerance: float,
    /,
) -> tuple[float, float, float, float]:
    """Refine ``(u, v, normal_offset)`` via damped Gauss-Newton on smooth vertex normals."""
    u = u_init
    v = v_init
    offset = offset_init
    current, _ = _eval_surface_point_host(
        tri_pos, tri_normals, face_normal, u, v, offset, tolerance
    )
    best_u, best_v, best_offset = u, v, offset
    best_err = float(np.linalg.norm(current - point))
    if best_err <= tolerance:
        return best_u, best_v, best_offset, best_err

    eps = 1.0e-7
    for _ in range(6):
        pred, unit_n = _eval_surface_point_host(
            tri_pos, tri_normals, face_normal, u, v, offset, tolerance
        )
        residual = pred - point
        err = float(np.linalg.norm(residual))
        if err < best_err:
            best_u, best_v, best_offset, best_err = u, v, offset, err
        if err <= tolerance:
            break
        pred_du, _ = _eval_surface_point_host(
            tri_pos, tri_normals, face_normal, u + eps, v, offset, tolerance
        )
        pred_dv, _ = _eval_surface_point_host(
            tri_pos, tri_normals, face_normal, u, v + eps, offset, tolerance
        )
        jac = np.stack(((pred_du - pred) / eps, (pred_dv - pred) / eps, unit_n), axis=1)
        det = float(np.linalg.det(jac))
        if abs(det) <= 1.0e-14:
            break
        step = np.linalg.solve(jac, -residual)
        cand_u = u + float(step[0])
        cand_v = v + float(step[1])
        cand_off = offset + float(step[2])
        if (
            cand_u < -0.5
            or cand_v < -0.5
            or (1.0 - cand_u - cand_v) < -0.5
            or not isfinite(cand_off)
        ):
            break
        cand_pred, _ = _eval_surface_point_host(
            tri_pos, tri_normals, face_normal, cand_u, cand_v, cand_off, tolerance
        )
        cand_err = float(np.linalg.norm(cand_pred - point))
        if cand_err < err:
            u, v, offset = cand_u, cand_v, cand_off
            if cand_err < best_err:
                best_u, best_v, best_offset, best_err = u, v, offset, cand_err
        else:
            break
    return best_u, best_v, best_offset, best_err


@final
class SkinningDualityEvidence(StrictModule):
    """Virtual-work duality and rigid-equilibrium evidence for deformable skinning."""

    __strict_contract__ = True

    skinned_work: Float[Scalar]
    sim_work: Float[Scalar]
    residual: Float[Scalar]
    relative_residual: Float[Scalar]
    force_balance_defect: Float[Scalar]
    moment_balance_defect: Float[Scalar]
    finite: Bool[Scalar]
    valid: Bool[Scalar]
    prepared_id: str = eqx.field(static=True)


@final
class TetrahedralSkinningPlan(StrictModule, NonTrainableState):
    """Immutable host specification binding render/collision vertices into a tet mesh."""

    __strict_contract__ = True

    sim_rest_positions: Float[SimVertexDim, Literal[3]]
    sim_tetrahedra: Int32[SimTetDim, Literal[4]]
    skinned_rest_positions: Float[SkinnedVertexDim, Literal[3]]
    barycentric_tolerance: float = eqx.field(static=True)
    volume_tolerance: float = eqx.field(static=True)
    allow_extrapolation: bool = eqx.field(static=True)
    clamp_outside_to_surface: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        sim_rest_positions: ArrayLike,
        sim_tetrahedra: ArrayLike,
        skinned_rest_positions: ArrayLike,
        /,
        *,
        barycentric_tolerance: float = 1.0e-7,
        volume_tolerance: float = 1.0e-12,
        allow_extrapolation: bool = True,
        clamp_outside_to_surface: bool = False,
        plan_id: str | None = None,
    ) -> None:
        sim_pos = _validate_positions_3d(sim_rest_positions, "sim_rest_positions")
        tets = _validate_simplex_topology(
            sim_tetrahedra, sim_pos.shape[0], 4, "sim_tetrahedra"
        )
        skin_pos = _validate_positions_3d(
            skinned_rest_positions, "skinned_rest_positions"
        )
        bary_tol = float(barycentric_tolerance)
        vol_tol = float(volume_tolerance)
        if not isfinite(bary_tol) or bary_tol < 0.0:
            raise ValueError("barycentric_tolerance must be finite and nonnegative.")
        if not isfinite(vol_tol) or vol_tol <= 0.0:
            raise ValueError("volume_tolerance must be finite and strictly positive.")
        if not isinstance(allow_extrapolation, bool):
            raise TypeError("allow_extrapolation must be a bool.")
        if not isinstance(clamp_outside_to_surface, bool):
            raise TypeError("clamp_outside_to_surface must be a bool.")
        _validate_positive_tetrahedra_host(sim_pos, tets, vol_tol)

        dtype = np.asarray(sim_rest_positions).dtype
        jax_dtype = jnp.float64 if dtype == np.float64 else jnp.float32
        sim_pos_jnp = jnp.asarray(sim_pos, dtype=jax_dtype)
        tets_jnp = jnp.asarray(tets, dtype=jnp.int32)
        skin_pos_jnp = jnp.asarray(skin_pos, dtype=jax_dtype)
        generated = canonical_fingerprint(
            {
                "kind": "tetrahedral-skinning-plan",
                "dtype": jnp.dtype(jax_dtype).name,
                "sim_rest_positions": array_tree_fingerprint(sim_pos),
                "sim_tetrahedra": array_tree_fingerprint(tets),
                "skinned_rest_positions": array_tree_fingerprint(skin_pos),
                "barycentric_tolerance": bary_tol.hex(),
                "volume_tolerance": vol_tol.hex(),
                "allow_extrapolation": allow_extrapolation,
                "clamp_outside_to_surface": clamp_outside_to_surface,
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.sim_rest_positions = sim_pos_jnp
        self.sim_tetrahedra = tets_jnp
        self.skinned_rest_positions = skin_pos_jnp
        self.barycentric_tolerance = bary_tol
        self.volume_tolerance = vol_tol
        self.allow_extrapolation = allow_extrapolation
        self.clamp_outside_to_surface = clamp_outside_to_surface
        self.plan_id = resolved

    def prepare(self) -> PreparedTetrahedralSkinning:
        """Bind every skinned vertex into the rest-pose tetrahedral mesh."""
        return PreparedTetrahedralSkinning(self)


def _bind_tetrahedral_skinning_host(
    plan: TetrahedralSkinningPlan,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
    sim_pos = np.asarray(plan.sim_rest_positions, dtype=np.float64)
    tets = np.asarray(plan.sim_tetrahedra, dtype=np.int32)
    skin_pos = np.asarray(plan.skinned_rest_positions, dtype=np.float64)
    tet_count = tets.shape[0]
    skin_count = skin_pos.shape[0]

    mesh = CellMesh.from_tetrahedra(
        jnp.asarray(sim_pos, dtype=jnp.float64),
        jnp.asarray(tets, dtype=jnp.int32),
    )
    discretization = FiniteElementPlan(
        mesh,
        FiniteElementFieldSpec("u", lagrange_element("tetrahedron", 1)),
    ).prepare()
    cell_map = prepare_finite_element_cell_map(discretization, 0)
    policy = SimplicialLocationPolicy(
        min(64, tet_count),
        8,
        4,
        reference_tolerance=plan.barycentric_tolerance,
    )
    locator = PreparedSimplicialCellLocator(
        cell_map,
        discretization.default_runtime.coordinates,
        policy,
    )
    located = locator.locate(skin_pos)

    inside = np.asarray(located.inside, dtype=np.bool_)
    tet_indices = np.asarray(located.cell_ids, dtype=np.int32).copy()
    barycentric = np.asarray(located.barycentric, dtype=np.float64).copy()
    outside_mask = ~inside
    extrapolation_distances = np.zeros((skin_count,), dtype=np.float64)

    outside_indices = np.flatnonzero(outside_mask)
    if outside_indices.size > 0:
        if not plan.allow_extrapolation:
            raise ValueError(
                f"{outside_indices.size} skinned vertices lie outside the rest-pose "
                "tetrahedral mesh and allow_extrapolation is False."
            )
        boundary_faces, face_owners = _tet_boundary_faces_host(tets)
        face_corners = sim_pos[boundary_faces]
        for idx in outside_indices.tolist():
            point = skin_pos[idx]
            best_dist_sq = float("inf")
            best_tet = 0
            best_closest = point
            for f_idx in range(boundary_faces.shape[0]):
                corners = face_corners[f_idx]
                closest, _, dist_sq = _closest_point_on_triangle_host(
                    point, corners[0], corners[1], corners[2]
                )
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_tet = int(face_owners[f_idx])
                    best_closest = closest
            tet_indices[idx] = best_tet
            extrapolation_distances[idx] = float(np.sqrt(max(best_dist_sq, 0.0)))
            target = best_closest if plan.clamp_outside_to_surface else point
            barycentric[idx] = _tet_affine_barycentric_host(
                target, sim_pos[tets[best_tet]]
            )

    reconstructed = np.sum(barycentric[:, :, None] * sim_pos[tets[tet_indices]], axis=1)
    max_residual = float(
        np.max(np.linalg.norm(reconstructed - skin_pos, axis=-1), initial=0.0)
    )
    return (
        tet_indices,
        barycentric,
        outside_mask,
        extrapolation_distances,
        max_residual,
        locator.locator_id,
    )


@final
class PreparedTetrahedralSkinning(StrictModule, NonTrainableState):
    """Prepared tetrahedral barycentric skinning operator with extrapolation evidence."""

    __strict_contract__ = True

    plan: TetrahedralSkinningPlan
    sim_tetrahedra: Int32[SimTetDim, Literal[4]]
    tet_indices: Int32[SkinnedVertexDim]
    tet_vertex_indices: Int32[SkinnedVertexDim, Literal[4]]
    barycentric: Float[SkinnedVertexDim, Literal[4]]
    outside_mask: Bool[SkinnedVertexDim]
    extrapolation_distances: Float[SkinnedVertexDim]
    outside_count: int = eqx.field(static=True)
    max_extrapolation_distance: float = eqx.field(static=True)
    max_binding_residual: float = eqx.field(static=True)
    sim_vertex_count: int = eqx.field(static=True)
    skinned_vertex_count: int = eqx.field(static=True)
    locator_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: TetrahedralSkinningPlan, /) -> None:
        (
            tet_indices,
            barycentric,
            outside_mask,
            extrapolation_distances,
            max_residual,
            locator_id,
        ) = _bind_tetrahedral_skinning_host(plan)
        tets = np.asarray(plan.sim_tetrahedra, dtype=np.int32)
        tet_vertex_indices = tets[tet_indices]
        dtype = plan.sim_rest_positions.dtype
        outside_count = int(np.count_nonzero(outside_mask))
        max_extrap = float(np.max(extrapolation_distances, initial=0.0))

        self.plan = plan
        self.sim_tetrahedra = plan.sim_tetrahedra
        self.tet_indices = jnp.asarray(tet_indices, dtype=jnp.int32)
        self.tet_vertex_indices = jnp.asarray(tet_vertex_indices, dtype=jnp.int32)
        self.barycentric = jnp.asarray(barycentric, dtype=dtype)
        self.outside_mask = jnp.asarray(outside_mask, dtype=jnp.bool_)
        self.extrapolation_distances = jnp.asarray(extrapolation_distances, dtype=dtype)
        self.outside_count = outside_count
        self.max_extrapolation_distance = max_extrap
        self.max_binding_residual = max_residual
        self.sim_vertex_count = plan.sim_rest_positions.shape[0]
        self.skinned_vertex_count = plan.skinned_rest_positions.shape[0]
        self.locator_id = locator_id
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-tetrahedral-skinning",
                "plan": plan.plan_id,
                "locator": locator_id,
                "tet_indices": array_tree_fingerprint(tet_indices),
                "barycentric": array_tree_fingerprint(barycentric),
                "outside_mask": array_tree_fingerprint(outside_mask),
            }
        )

    def evaluate(self, sim_positions: ArrayLike, /) -> Array:
        """Evaluate skinned vertex positions from deformed simulation vertices."""
        return evaluate_skinned_positions(self, sim_positions)

    def pullback(self, skinned_forces: ArrayLike, /) -> Array:
        """Exact virtual-work transpose pullback of skinned nodal forces."""
        return pullback_skinned_forces(self, skinned_forces)


@final
class SurfaceSkinningPlan(StrictModule, NonTrainableState):
    """Immutable host specification binding vertices into a triangulated surface."""

    __strict_contract__ = True

    sim_rest_positions: Float[SimVertexDim, Literal[3]]
    sim_triangles: Int32[SimTriDim, Literal[3]]
    skinned_rest_positions: Float[SkinnedVertexDim, Literal[3]]
    normal_tolerance: float = eqx.field(static=True)
    refine_normal_projection: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        sim_rest_positions: ArrayLike,
        sim_triangles: ArrayLike,
        skinned_rest_positions: ArrayLike,
        /,
        *,
        normal_tolerance: float = 1.0e-12,
        refine_normal_projection: bool = True,
        plan_id: str | None = None,
    ) -> None:
        sim_pos = _validate_positions_3d(sim_rest_positions, "sim_rest_positions")
        tris = _validate_simplex_topology(
            sim_triangles, sim_pos.shape[0], 3, "sim_triangles"
        )
        skin_pos = _validate_positions_3d(
            skinned_rest_positions, "skinned_rest_positions"
        )
        tol = float(normal_tolerance)
        if not isfinite(tol) or tol <= 0.0:
            raise ValueError("normal_tolerance must be finite and strictly positive.")
        if not isinstance(refine_normal_projection, bool):
            raise TypeError("refine_normal_projection must be a bool.")
        _validate_nondegenerate_triangles_host(sim_pos, tris, tol)

        dtype = np.asarray(sim_rest_positions).dtype
        jax_dtype = jnp.float64 if dtype == np.float64 else jnp.float32
        generated = canonical_fingerprint(
            {
                "kind": "surface-skinning-plan",
                "dtype": jnp.dtype(jax_dtype).name,
                "sim_rest_positions": array_tree_fingerprint(sim_pos),
                "sim_triangles": array_tree_fingerprint(tris),
                "skinned_rest_positions": array_tree_fingerprint(skin_pos),
                "normal_tolerance": tol.hex(),
                "refine_normal_projection": refine_normal_projection,
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.sim_rest_positions = jnp.asarray(sim_pos, dtype=jax_dtype)
        self.sim_triangles = jnp.asarray(tris, dtype=jnp.int32)
        self.skinned_rest_positions = jnp.asarray(skin_pos, dtype=jax_dtype)
        self.normal_tolerance = tol
        self.refine_normal_projection = refine_normal_projection
        self.plan_id = resolved

    def prepare(self) -> PreparedSurfaceSkinning:
        """Bind every skinned vertex into ``(triangle, u, v, normal_offset)``."""
        return PreparedSurfaceSkinning(self)


def _bind_surface_skinning_host(
    plan: SurfaceSkinningPlan,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sim_pos = np.asarray(plan.sim_rest_positions, dtype=np.float64)
    tris = np.asarray(plan.sim_triangles, dtype=np.int32)
    skin_pos = np.asarray(plan.skinned_rest_positions, dtype=np.float64)
    tol = plan.normal_tolerance
    vertex_normals = _host_area_weighted_vertex_normals(sim_pos, tris, tol)

    tri_corners = sim_pos[tris]
    tri_vertex_normals = vertex_normals[tris]
    raw_face_normals = np.cross(
        tri_corners[:, 1] - tri_corners[:, 0], tri_corners[:, 2] - tri_corners[:, 0]
    )
    face_norms = np.linalg.norm(raw_face_normals, axis=-1)
    face_normals = raw_face_normals / np.where(face_norms > tol, face_norms, 1.0)[:, None]

    skin_count = skin_pos.shape[0]
    tri_indices = np.zeros((skin_count,), dtype=np.int32)
    bary_uv = np.zeros((skin_count, 2), dtype=np.float64)
    normal_offsets = np.zeros((skin_count,), dtype=np.float64)
    residuals = np.zeros((skin_count,), dtype=np.float64)

    for idx in range(skin_count):
        point = skin_pos[idx]
        best_dist_sq = float("inf")
        best_tri = 0
        best_bary = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        best_closest = tri_corners[0, 0]
        for tri_idx in range(tris.shape[0]):
            corners = tri_corners[tri_idx]
            closest, bary, dist_sq = _closest_point_on_triangle_host(
                point, corners[0], corners[1], corners[2]
            )
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_tri = tri_idx
                best_bary = bary
                best_closest = closest

        u0 = float(best_bary[0])
        v0 = float(best_bary[1])
        w0 = float(best_bary[2])
        tri_n = tri_vertex_normals[best_tri]
        interp_n = u0 * tri_n[0] + v0 * tri_n[1] + w0 * tri_n[2]
        n_norm = float(np.linalg.norm(interp_n))
        unit_n = interp_n / n_norm if n_norm > tol else face_normals[best_tri]
        offset0 = float(np.dot(point - best_closest, unit_n))
        if plan.refine_normal_projection:
            u_val, v_val, off_val, err = _refine_surface_binding_host(
                point,
                tri_corners[best_tri],
                tri_n,
                face_normals[best_tri],
                u0,
                v0,
                offset0,
                tol,
            )
        else:
            pred, _ = _eval_surface_point_host(
                tri_corners[best_tri],
                tri_n,
                face_normals[best_tri],
                u0,
                v0,
                offset0,
                tol,
            )
            u_val, v_val, off_val = u0, v0, offset0
            err = float(np.linalg.norm(pred - point))
        tri_indices[idx] = best_tri
        bary_uv[idx, 0] = u_val
        bary_uv[idx, 1] = v_val
        normal_offsets[idx] = off_val
        residuals[idx] = err
    return tri_indices, bary_uv, normal_offsets, residuals


@final
class PreparedSurfaceSkinning(StrictModule, NonTrainableState):
    """Prepared triangle-surface barycentric ``(u, v, normal_offset)`` skinning."""

    __strict_contract__ = True

    plan: SurfaceSkinningPlan
    sim_triangles: Int32[SimTriDim, Literal[3]]
    triangle_indices: Int32[SkinnedVertexDim]
    triangle_vertex_indices: Int32[SkinnedVertexDim, Literal[3]]
    barycentric_uv: Float[SkinnedVertexDim, Literal[2]]
    normal_offsets: Float[SkinnedVertexDim]
    binding_residuals: Float[SkinnedVertexDim]
    max_binding_residual: float = eqx.field(static=True)
    has_nonzero_normal_offset: bool = eqx.field(static=True)
    sim_vertex_count: int = eqx.field(static=True)
    skinned_vertex_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: SurfaceSkinningPlan, /) -> None:
        tri_indices, bary_uv, normal_offsets, residuals = _bind_surface_skinning_host(
            plan
        )
        tris = np.asarray(plan.sim_triangles, dtype=np.int32)
        tri_vertex_indices = tris[tri_indices]
        dtype = plan.sim_rest_positions.dtype
        max_residual = float(np.max(residuals, initial=0.0))
        has_nonzero_offset = bool(np.any(np.abs(normal_offsets) > 0.0))

        self.plan = plan
        self.sim_triangles = plan.sim_triangles
        self.triangle_indices = jnp.asarray(tri_indices, dtype=jnp.int32)
        self.triangle_vertex_indices = jnp.asarray(tri_vertex_indices, dtype=jnp.int32)
        self.barycentric_uv = jnp.asarray(bary_uv, dtype=dtype)
        self.normal_offsets = jnp.asarray(normal_offsets, dtype=dtype)
        self.binding_residuals = jnp.asarray(residuals, dtype=dtype)
        self.max_binding_residual = max_residual
        self.has_nonzero_normal_offset = has_nonzero_offset
        self.sim_vertex_count = plan.sim_rest_positions.shape[0]
        self.skinned_vertex_count = plan.skinned_rest_positions.shape[0]
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-surface-skinning",
                "plan": plan.plan_id,
                "triangle_indices": array_tree_fingerprint(tri_indices),
                "barycentric_uv": array_tree_fingerprint(bary_uv),
                "normal_offsets": array_tree_fingerprint(normal_offsets),
            }
        )

    def evaluate(self, sim_positions: ArrayLike, /) -> Array:
        """Evaluate skinned vertex positions from deformed simulation vertices."""
        return evaluate_skinned_positions(self, sim_positions)

    def pullback(
        self,
        skinned_forces: ArrayLike,
        /,
        *,
        sim_positions: ArrayLike | None = None,
    ) -> Array:
        """Exact virtual-work transpose pullback of skinned nodal forces."""
        return pullback_skinned_forces(self, skinned_forces, sim_positions=sim_positions)


def compute_area_weighted_vertex_normals(
    sim_positions: ArrayLike,
    sim_triangles: ArrayLike,
    /,
    *,
    tolerance: float = 1.0e-12,
) -> Array:
    """Compute unit area-weighted vertex normals in pure JAX."""
    positions = jnp.asarray(sim_positions)
    triangles = jnp.asarray(sim_triangles, dtype=jnp.int32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("sim_positions must have shape (vertex_count, 3).")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("sim_triangles must have shape (triangle_count, 3).")
    dtype = positions.dtype
    corners = positions[triangles]
    area_vectors = jnp.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    accum = jnp.zeros_like(positions)
    accum = accum.at[triangles[:, 0]].add(area_vectors)
    accum = accum.at[triangles[:, 1]].add(area_vectors)
    accum = accum.at[triangles[:, 2]].add(area_vectors)
    norms = safe_norm(accum, axis=-1)
    tol = jnp.asarray(tolerance, dtype=dtype)
    valid = norms > tol
    safe_norms = domain_guard(valid, norms, jnp.ones_like(norms))
    fallback = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, 1.0), dtype=dtype), positions.shape
    )
    return domain_guard(valid[:, None], accum / safe_norms[:, None], fallback)


def _evaluate_tet_positions(
    prepared: PreparedTetrahedralSkinning,
    positions: Array,
    /,
) -> Array:
    bary = prepared.barycentric.astype(positions.dtype)
    corners = positions[prepared.tet_vertex_indices]
    return jnp.sum(bary[:, :, None] * corners, axis=1)


def _evaluate_surface_positions(
    prepared: PreparedSurfaceSkinning,
    positions: Array,
    /,
) -> Array:
    dtype = positions.dtype
    uv = prepared.barycentric_uv.astype(dtype)
    u = uv[:, 0]
    v = uv[:, 1]
    w = jnp.asarray(1.0, dtype=dtype) - u - v
    bary = jnp.stack((u, v, w), axis=1)
    corners = positions[prepared.triangle_vertex_indices]
    base = jnp.sum(bary[:, :, None] * corners, axis=1)
    if not prepared.has_nonzero_normal_offset:
        return base
    vertex_normals = compute_area_weighted_vertex_normals(
        positions,
        prepared.sim_triangles,
        tolerance=prepared.plan.normal_tolerance,
    )
    tri_normals = vertex_normals[prepared.triangle_vertex_indices]
    interp_n = jnp.sum(bary[:, :, None] * tri_normals, axis=1)
    interp_norm = safe_norm(interp_n, axis=-1)
    face_raw = jnp.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    face_norm = safe_norm(face_raw, axis=-1)
    tol = jnp.asarray(prepared.plan.normal_tolerance, dtype=dtype)
    face_valid = face_norm > tol
    face_unit = domain_guard(
        face_valid[:, None],
        face_raw / domain_guard(face_valid, face_norm, jnp.ones_like(face_norm))[:, None],
        jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=dtype), base.shape),
    )
    interp_valid = interp_norm > tol
    unit_n = domain_guard(
        interp_valid[:, None],
        interp_n
        / domain_guard(interp_valid, interp_norm, jnp.ones_like(interp_norm))[:, None],
        face_unit,
    )
    offsets = prepared.normal_offsets.astype(dtype)
    return base + offsets[:, None] * unit_n


@checked
def evaluate_skinned_positions(
    prepared: PreparedTetrahedralSkinning | PreparedSurfaceSkinning,
    sim_positions: ArrayLike,
    /,
) -> Array:
    """Evaluate skinned vertex positions in pure JAX."""
    positions = jnp.asarray(sim_positions)
    if not jnp.issubdtype(positions.dtype, jnp.floating):
        raise TypeError("sim_positions must be a real floating-point array.")
    if positions.shape != (prepared.sim_vertex_count, 3):
        raise ValueError(
            f"sim_positions must have shape {(prepared.sim_vertex_count, 3)}; "
            f"got {positions.shape}."
        )
    if isinstance(prepared, PreparedTetrahedralSkinning):
        return _evaluate_tet_positions(prepared, positions)
    return _evaluate_surface_positions(prepared, positions)


@checked
def pullback_skinned_forces(
    prepared: PreparedTetrahedralSkinning | PreparedSurfaceSkinning,
    skinned_forces: ArrayLike,
    /,
    *,
    sim_positions: ArrayLike | None = None,
) -> Array:
    """Pull skinned nodal forces back to simulation vertices via the exact transpose.

    For tetrahedral skinning (and zero-offset surface skinning) the map is linear
    so the pullback is exact barycentric transpose scatter independent of
    ``sim_positions``. For surface skinning with nonzero ``normal_offsets`` the
    pullback applies the exact Jacobian transpose at ``sim_positions`` so virtual
    work and rigid-body moment equilibrium hold identically.
    """
    forces = jnp.asarray(skinned_forces)
    if not jnp.issubdtype(forces.dtype, jnp.floating):
        raise TypeError("skinned_forces must be a real floating-point array.")
    if forces.shape != (prepared.skinned_vertex_count, 3):
        raise ValueError(
            f"skinned_forces must have shape {(prepared.skinned_vertex_count, 3)}; "
            f"got {forces.shape}."
        )
    dtype = forces.dtype
    if isinstance(prepared, PreparedTetrahedralSkinning):
        bary = prepared.barycentric.astype(dtype)
        contrib = bary[:, :, None] * forces[:, None, :]
        sim_forces = jnp.zeros((prepared.sim_vertex_count, 3), dtype=dtype)
        for corner in range(4):
            sim_forces = sim_forces.at[prepared.tet_vertex_indices[:, corner]].add(
                contrib[:, corner, :]
            )
        return sim_forces

    if not prepared.has_nonzero_normal_offset:
        uv = prepared.barycentric_uv.astype(dtype)
        u = uv[:, 0]
        v = uv[:, 1]
        w = jnp.asarray(1.0, dtype=dtype) - u - v
        bary = jnp.stack((u, v, w), axis=1)
        contrib = bary[:, :, None] * forces[:, None, :]
        sim_forces = jnp.zeros((prepared.sim_vertex_count, 3), dtype=dtype)
        for corner in range(3):
            sim_forces = sim_forces.at[prepared.triangle_vertex_indices[:, corner]].add(
                contrib[:, corner, :]
            )
        return sim_forces

    if sim_positions is None:
        raise ValueError(
            "Surface skinning pullback with nonzero normal_offsets requires sim_positions."
        )
    positions = jnp.asarray(sim_positions, dtype=dtype)
    if positions.shape != (prepared.sim_vertex_count, 3):
        raise ValueError(
            f"sim_positions must have shape {(prepared.sim_vertex_count, 3)}; "
            f"got {positions.shape}."
        )
    _, pullback_fn = jax.vjp(
        lambda x: _evaluate_surface_positions(prepared, x), positions
    )
    (sim_forces,) = pullback_fn(forces)
    return sim_forces


@checked
def skinning_duality_evidence(
    prepared: PreparedTetrahedralSkinning | PreparedSurfaceSkinning,
    sim_positions: ArrayLike,
    sim_variation: ArrayLike,
    skinned_forces: ArrayLike,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> SkinningDualityEvidence:
    """Certify virtual-work duality ``<f_skin, J_S dx> == <J_S^T f_skin, dx>``."""
    tol = float(tolerance)
    if not isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive.")
    positions = jnp.asarray(sim_positions)
    variation = jnp.asarray(sim_variation, dtype=positions.dtype)
    forces = jnp.asarray(skinned_forces, dtype=positions.dtype)
    if positions.shape != (prepared.sim_vertex_count, 3):
        raise ValueError("sim_positions does not match prepared sim_vertex_count.")
    if variation.shape != positions.shape:
        raise ValueError("sim_variation must match sim_positions shape.")
    if forces.shape != (prepared.skinned_vertex_count, 3):
        raise ValueError("skinned_forces does not match prepared skinned_vertex_count.")

    skinned_pos, skinned_variation = jax.jvp(
        lambda x: evaluate_skinned_positions(prepared, x), (positions,), (variation,)
    )
    sim_forces = pullback_skinned_forces(prepared, forces, sim_positions=positions)
    skinned_work = jnp.sum(skinned_variation * forces)
    sim_work = jnp.sum(variation * sim_forces)
    residual = skinned_work - sim_work
    one = jnp.asarray(1.0, dtype=positions.dtype)
    scale = jnp.maximum(jnp.maximum(jnp.abs(skinned_work), jnp.abs(sim_work)), one)
    relative = jnp.abs(residual) / scale

    force_balance = jnp.sum(sim_forces, axis=0) - jnp.sum(forces, axis=0)
    moment_balance = jnp.sum(jnp.cross(positions, sim_forces), axis=0) - jnp.sum(
        jnp.cross(skinned_pos, forces), axis=0
    )
    force_scale = jnp.maximum(jnp.sum(jnp.abs(forces)), one)
    moment_scale = jnp.maximum(jnp.sum(jnp.abs(jnp.cross(skinned_pos, forces))), one)
    force_defect = jnp.max(jnp.abs(force_balance)) / force_scale
    moment_defect = jnp.max(jnp.abs(moment_balance)) / moment_scale
    finite = (
        jnp.isfinite(skinned_work)
        & jnp.isfinite(sim_work)
        & jnp.isfinite(residual)
        & jnp.isfinite(force_defect)
        & jnp.isfinite(moment_defect)
    )
    tol_arr = jnp.asarray(tol, dtype=positions.dtype)
    valid = (
        finite
        & (relative <= tol_arr)
        & (force_defect <= tol_arr)
        & (moment_defect <= tol_arr)
    )
    return SkinningDualityEvidence(
        skinned_work=skinned_work,
        sim_work=sim_work,
        residual=residual,
        relative_residual=relative,
        force_balance_defect=force_defect,
        moment_balance_defect=moment_defect,
        finite=finite,
        valid=valid,
        prepared_id=prepared.prepared_id,
    )


__all__ = [
    "PreparedSurfaceSkinning",
    "PreparedTetrahedralSkinning",
    "SimTetDim",
    "SimTriDim",
    "SimVertexDim",
    "SkinnedVertexDim",
    "SkinningDualityEvidence",
    "SurfaceSkinningPlan",
    "TetrahedralSkinningPlan",
    "compute_area_weighted_vertex_normals",
    "evaluate_skinned_positions",
    "pullback_skinned_forces",
    "skinning_duality_evidence",
]
