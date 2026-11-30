#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Completed Double-Layer BEM (Power-Miranda / Kim-Karrila) for 3D Stokes flow."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ...._validation import integer
from ....geometry import MeshRegion
from ....linalg import (
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    solve,
)
from ....typing import checked
from ._galerkin_quadrature3d import (
    _duffy_rule,
    _regular_rule,
    _remap_edge,
    _remap_vertex,
)
from ._stokes3d import (
    _STOKES_NON_GOALS,
    StokesBoundaryContract3D,
    StokesLayerKernel3D,
    StokesNullspaceMetadata3D,
)


_DEFAULT_MAX_MATRIX_BYTES = 64 * 1024 * 1024


@final
class StokesCDLPolicy3D(StrictModule, NonTrainableState):
    """Resource and quadrature policy for 3D Completed Double-Layer DP0 BEM."""

    regular_order: int = eqx.field(static=True)
    singular_order: int = eqx.field(static=True)
    max_total_faces: int = eqx.field(static=True)
    max_matrix_bytes: int = eqx.field(static=True)
    epsilon: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        regular_order: int = 4,
        singular_order: int = 4,
        max_total_faces: int = 512,
        max_matrix_bytes: int = _DEFAULT_MAX_MATRIX_BYTES,
        epsilon: float = 0.0,
    ) -> None:
        reg = integer(regular_order, "regular_order")
        sing = integer(singular_order, "singular_order")
        if reg < 2 or sing < 2:
            raise ValueError("Stokes CDL quadrature orders must be at least 2.")
        max_faces = integer(max_total_faces, "max_total_faces")
        max_bytes = integer(max_matrix_bytes, "max_matrix_bytes")
        if max_faces < 1 or max_bytes < 1:
            raise ValueError("Stokes CDL resource limits must be positive.")
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("Stokes CDL epsilon must be finite and nonnegative.")

        self.regular_order = reg
        self.singular_order = sing
        self.max_total_faces = max_faces
        self.max_matrix_bytes = max_bytes
        self.epsilon = eps
        self.policy_id = canonical_fingerprint(
            {
                "kind": "stokes-cdl-policy-3d",
                "regular_order": reg,
                "singular_order": sing,
                "max_total_faces": max_faces,
                "max_matrix_bytes": max_bytes,
                "epsilon": eps,
            }
        )


def _validate_mesh_arrays(
    region: MeshRegion, label: str, /
) -> tuple[np.ndarray, np.ndarray]:
    """Validate closed single-component topology and finite vertex/face arrays."""
    triangle_mesh = region.triangle_mesh
    topology = triangle_mesh.topology
    if not topology.watertight:
        raise ValueError(f"{label} must be a watertight triangular MeshRegion.")
    if topology.num_face_components != 1:
        raise ValueError(f"{label} must consist of exactly one connected surface.")
    vertices = np.asarray(triangle_mesh.vertices, dtype=np.float64)
    faces = np.asarray(triangle_mesh.faces, dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
        raise ValueError(f"{label} has invalid vertex array shape {vertices.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 4:
        raise ValueError(f"{label} has invalid face array shape {faces.shape}.")
    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"{label} vertices must be finite.")
    return vertices, faces


def _extract_validated_region_geometry(
    region: MeshRegion,
    label: str,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Validate one closed single-component MeshRegion and return host geometry."""
    vertices, faces = _validate_mesh_arrays(region, label)
    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    doubled_area = np.linalg.norm(cross, axis=1)
    scale = float(np.max(np.ptp(vertices, axis=0)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{label} vertices must span a positive bounding extent.")
    area_tol = 64.0 * float(np.finfo(np.float64).eps) * scale * scale
    if not np.all(np.isfinite(doubled_area)) or np.any(doubled_area <= area_tol):
        raise ValueError(f"{label} contains degenerate or nonfinite triangle faces.")

    signed_volume = float(
        np.sum(
            np.sum(
                triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2]),
                axis=1,
            )
        )
        / 6.0
    )
    vol_tol = 64.0 * float(np.finfo(np.float64).eps) * scale**3
    if not math.isfinite(signed_volume) or signed_volume <= vol_tol:
        raise ValueError(f"{label} must have strictly positive outward signed volume.")

    areas = 0.5 * doubled_area
    normals = cross / doubled_area[:, None]
    centroids = np.mean(triangles, axis=1)
    return vertices, faces, centroids, normals, areas, scale


def _point_to_triangles_min_distance(
    points: np.ndarray, triangles: np.ndarray, /
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each point to a triangle soup."""
    num_pts = points.shape[0]
    min_d2 = np.full((num_pts,), np.inf, dtype=np.float64)
    v0 = triangles[:, 0, :]
    ab = triangles[:, 1, :] - v0
    ac = triangles[:, 2, :] - v0

    chunk = 64
    for start in range(0, num_pts, chunk):
        stop = min(start + chunk, num_pts)
        p = points[start:stop]  # (B, 3)
        ap = p[:, None, :] - v0[None, :, :]  # (B, F, 3)
        bp = p[:, None, :] - triangles[None, :, 1, :]
        cp = p[:, None, :] - triangles[None, :, 2, :]

        d1 = np.sum(ab[None, :, :] * ap, axis=-1)
        d2 = np.sum(ac[None, :, :] * ap, axis=-1)
        d3 = np.sum(ab[None, :, :] * bp, axis=-1)
        d4 = np.sum(ac[None, :, :] * bp, axis=-1)
        d5 = np.sum(ab[None, :, :] * cp, axis=-1)
        d6 = np.sum(ac[None, :, :] * cp, axis=-1)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Interior barycentric projection
        denom_int = va + vb + vc
        safe_int = np.where(denom_int > 0.0, denom_int, 1.0)
        v_int = vb / safe_int
        w_int = vc / safe_int

        # Clamp to exact Voronoi feature regions
        r_a = (d1 <= 0.0) & (d2 <= 0.0)
        r_b = (d3 >= 0.0) & (d4 <= d3)
        r_c = (d6 >= 0.0) & (d5 <= d6)
        r_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        r_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        r_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

        t_ab = d1 / np.where(d1 - d3 != 0.0, d1 - d3, 1.0)
        t_ac = d2 / np.where(d2 - d6 != 0.0, d2 - d6, 1.0)
        bc_den = (d4 - d3) + (d5 - d6)
        t_bc = (d4 - d3) / np.where(bc_den != 0.0, bc_den, 1.0)

        u = np.where(
            r_a,
            0.0,
            np.where(
                r_b,
                1.0,
                np.where(
                    r_c,
                    0.0,
                    np.where(
                        r_ab,
                        np.clip(t_ab, 0.0, 1.0),
                        np.where(
                            r_ac,
                            0.0,
                            np.where(r_bc, 1.0 - np.clip(t_bc, 0.0, 1.0), v_int),
                        ),
                    ),
                ),
            ),
        )
        w = np.where(
            r_a,
            0.0,
            np.where(
                r_b,
                0.0,
                np.where(
                    r_c,
                    1.0,
                    np.where(
                        r_ab,
                        0.0,
                        np.where(
                            r_ac,
                            np.clip(t_ac, 0.0, 1.0),
                            np.where(r_bc, np.clip(t_bc, 0.0, 1.0), w_int),
                        ),
                    ),
                ),
            ),
        )
        closest = (
            v0[None, :, :] + u[..., None] * ab[None, :, :] + w[..., None] * ac[None, :, :]
        )
        diff = p[:, None, :] - closest
        d2_batch = np.sum(diff * diff, axis=-1)
        min_d2[start:stop] = np.min(d2_batch, axis=-1)
    return np.sqrt(np.maximum(min_d2, 0.0))


def _mesh_winding_numbers(points: np.ndarray, triangles: np.ndarray, /) -> np.ndarray:
    """Exact van Oosterom-Strackee solid-angle winding number for outward closed mesh."""
    num_pts = points.shape[0]
    winding = np.zeros((num_pts,), dtype=np.float64)
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]

    chunk = 64
    for start in range(0, num_pts, chunk):
        stop = min(start + chunk, num_pts)
        p = points[start:stop]
        a = v0[None, :, :] - p[:, None, :]
        b = v1[None, :, :] - p[:, None, :]
        c = v2[None, :, :] - p[:, None, :]
        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)
        num = np.sum(a * np.cross(b, c), axis=-1)
        den = (
            la * lb * lc
            + np.sum(a * b, axis=-1) * lc
            + np.sum(b * c, axis=-1) * la
            + np.sum(c * a, axis=-1) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        winding[start:stop] = np.sum(omega, axis=-1) / (4.0 * math.pi)
    return winding


def _mesh_signed_distance_host(
    points: np.ndarray, triangles: np.ndarray, /
) -> np.ndarray:
    """Exact host signed distance (negative strictly inside outward closed mesh)."""
    dist = _point_to_triangles_min_distance(points, triangles)
    winding = _mesh_winding_numbers(points, triangles)
    return np.where(winding > 0.5, -dist, dist)


def _select_interior_reference_center(
    vertices: np.ndarray,
    faces: np.ndarray,
    centroids: np.ndarray,
    areas: np.ndarray,
    scale: float,
    body_index: int,
    /,
) -> np.ndarray:
    """Pick a verified strictly interior reference center ``x_star_b`` for body ``b``."""
    triangles = vertices[faces]
    tol = 1.0e-10 * scale
    area_center = np.sum(areas[:, None] * centroids, axis=0) / float(np.sum(areas))
    sdf_area = float(_mesh_signed_distance_host(area_center[None, :], triangles)[0])
    if math.isfinite(sdf_area) and sdf_area < -tol:
        return area_center

    tet_vol = (
        np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2]), axis=1) / 6.0
    )
    total_vol = float(np.sum(tet_vol))
    tet_centers = 0.25 * (triangles[:, 0] + triangles[:, 1] + triangles[:, 2])
    vol_center = np.sum(tet_vol[:, None] * tet_centers, axis=0) / total_vol
    sdf_vol = float(_mesh_signed_distance_host(vol_center[None, :], triangles)[0])
    if math.isfinite(sdf_vol) and sdf_vol < -tol:
        return vol_center

    raise ValueError(
        f"Body {body_index} area and volume centroids do not lie strictly inside the body; "
        "unable to place interior Stokeslet/rotlet completion center."
    )


def _body_nullspace_metadata(
    centroids: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    reference_origin: np.ndarray,
    contract: StokesBoundaryContract3D,
    /,
) -> StokesNullspaceMetadata3D:
    """Build per-body rigid velocity modes and force/torque functionals at ``x_star``."""
    relative = centroids - reference_origin[None, :]
    face_count = centroids.shape[0]
    rigid = np.zeros((3 * face_count, 6), dtype=np.float64)
    functionals = np.zeros((6, 3 * face_count), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for face in range(face_count):
        block = slice(3 * face, 3 * face + 3)
        rx, ry, rz = (
            float(relative[face, 0]),
            float(relative[face, 1]),
            float(relative[face, 2]),
        )
        # omega x r = (-r x omega): columns are e_a x r
        rigid[block, :3] = eye3
        rigid[block, 3:] = np.asarray(
            ((0.0, rz, -ry), (-rz, 0.0, rx), (ry, -rx, 0.0)),
            dtype=np.float64,
        )
        # r x f
        cross_mat = np.asarray(
            ((0.0, -rz, ry), (rz, 0.0, -rx), (-ry, rx, 0.0)),
            dtype=np.float64,
        )
        area_f = float(areas[face])
        functionals[:3, block] = area_f * eye3
        functionals[3:, block] = area_f * cross_mat

    density_null = normals.reshape(-1)
    flux = (areas[:, None] * normals).reshape(-1)
    return StokesNullspaceMetadata3D(
        contract=contract,
        rigid_velocity_modes=jnp.asarray(rigid, dtype=jnp.float64),
        force_torque_functionals=jnp.asarray(functionals, dtype=jnp.float64),
        single_layer_density_null_vector=jnp.asarray(density_null, dtype=jnp.float64),
        boundary_flux_functional=jnp.asarray(flux, dtype=jnp.float64),
        reference_origin=jnp.asarray(reference_origin, dtype=jnp.float64),
        rigid_mode_dimension=6,
        pressure_nullspace_dimension=1,
        convention=(
            "translations followed by omega cross (x-origin); compatibility moments "
            "integrate q and (x-origin) cross q over each closed body surface"
        ),
    )


def _verify_bodies_disjoint_and_enclosed(
    body_vertices: list[np.ndarray],
    body_triangles: list[np.ndarray],
    body_centers: list[np.ndarray],
    body_scales: list[float],
    cavity_triangles: np.ndarray | None,
    cavity_scale: float | None,
    /,
) -> None:
    """Verify distinct bodies are disjoint and all bodies lie strictly inside cavity."""
    num_bodies = len(body_vertices)
    for i in range(num_bodies):
        for j in range(i + 1, num_bodies):
            tol = 1.0e-10 * max(body_scales[i], body_scales[j])
            sdf_j_in_i = _mesh_signed_distance_host(body_vertices[j], body_triangles[i])
            sdf_i_in_j = _mesh_signed_distance_host(body_vertices[i], body_triangles[j])
            if np.any(~np.isfinite(sdf_j_in_i)) or np.any(sdf_j_in_i <= tol):
                raise ValueError(
                    f"Mobile body {j} intersects or touches mobile body {i}."
                )
            if np.any(~np.isfinite(sdf_i_in_j)) or np.any(sdf_i_in_j <= tol):
                raise ValueError(
                    f"Mobile body {i} intersects or touches mobile body {j}."
                )

    if cavity_triangles is not None:
        scale_val = 1.0 if cavity_scale is None else cavity_scale
        tol_cav = 1.0e-10 * scale_val
        for idx, (verts, center) in enumerate(
            zip(body_vertices, body_centers, strict=True)
        ):
            probe = np.concatenate((verts, center[None, :]), axis=0)
            sdf = _mesh_signed_distance_host(probe, cavity_triangles)
            if np.any(~np.isfinite(sdf)) or np.any(sdf >= -tol_cav):
                max_sdf = float(np.max(sdf))
                raise ValueError(
                    f"Mobile body {idx} is not strictly enclosed inside cavity_region "
                    f"(max signed distance = {max_sdf:.3e}; must be strictly negative)."
                )


def _cdl_binding_contract() -> StokesBoundaryContract3D:
    return StokesBoundaryContract3D(
        ambient_dimension=3,
        pde="steady incompressible constant-viscosity Stokes equations without body force",
        geometry=(
            "disjoint positively oriented watertight triangle body MeshRegions "
            "optionally strictly enclosed inside an inward-normal cavity MeshRegion"
        ),
        formulation="Completed Double-Layer BEM (Power-Miranda / Kim-Karrila) DP0",
        provider="PHYDRAX multi-body StokesCDLGeometryBinding3D",
        precision="float64",
        velocity_convention="Cartesian velocity u_i from double-layer density and wrenches",
        traction_pressure_convention=(
            "fluid-inward unit normals (outward on bodies, inward on cavity); r=target-source"
        ),
        resource_evidence="concatenated multi-body surface faces with per-body offsets",
        error_evidence="geometry containment and watertightness verified on host",
        non_goals=_STOKES_NON_GOALS,
    )


@final
class StokesCDLGeometryBinding3D(StrictModule, NonTrainableState):
    """Validated multi-body + optional enclosing cavity geometry for CDL-BEM."""

    body_regions: tuple[MeshRegion, ...]
    cavity_region: MeshRegion | None
    body_count: int = eqx.field(static=True)
    has_cavity: bool = eqx.field(static=True)
    body_face_offsets: tuple[int, ...] = eqx.field(static=True)
    body_scales: tuple[float, ...] = eqx.field(static=True)
    cavity_face_offset: int = eqx.field(static=True)
    cavity_face_count: int = eqx.field(static=True)
    total_face_count: int = eqx.field(static=True)
    vertices: Array
    faces: Array
    face_centroids: Array
    face_normals: Array
    face_areas: Array
    body_reference_centers: Array
    body_nullspaces: tuple[StokesNullspaceMetadata3D, ...]
    contract: StokesBoundaryContract3D = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        body_regions: Sequence[MeshRegion],
        /,
        *,
        cavity_region: MeshRegion | None = None,
    ) -> None:
        if isinstance(body_regions, (str, bytes)):
            raise TypeError("body_regions must be a sequence of MeshRegion instances.")
        bodies = tuple(body_regions)
        if not bodies:
            raise ValueError(
                "StokesCDLGeometryBinding3D requires at least one body region."
            )
        if any(not isinstance(region, MeshRegion) for region in bodies):
            raise TypeError("Every entry in body_regions must be a MeshRegion.")

        contract = _cdl_binding_contract()
        vert_blocks: list[np.ndarray] = []
        face_blocks: list[np.ndarray] = []
        centroid_blocks: list[np.ndarray] = []
        normal_blocks: list[np.ndarray] = []
        area_blocks: list[np.ndarray] = []
        body_triangles: list[np.ndarray] = []
        body_centers: list[np.ndarray] = []
        body_scales: list[float] = []
        nullspaces: list[StokesNullspaceMetadata3D] = []
        offsets: list[int] = [0]

        vert_offset = 0
        for idx, region in enumerate(bodies):
            verts, faces, cents, norms, areas, scale = _extract_validated_region_geometry(
                region, f"body_regions[{idx}]"
            )
            center = _select_interior_reference_center(
                verts, faces, cents, areas, scale, idx
            )
            vert_blocks.append(verts)
            body_triangles.append(verts[faces])
            face_blocks.append(faces + vert_offset)
            centroid_blocks.append(cents)
            normal_blocks.append(norms)
            area_blocks.append(areas)
            body_centers.append(center)
            body_scales.append(scale)
            nullspaces.append(
                _body_nullspace_metadata(cents, norms, areas, center, contract)
            )
            vert_offset += verts.shape[0]
            offsets.append(offsets[-1] + faces.shape[0])

        cavity_face_offset = offsets[-1]
        cavity_face_count = 0
        cavity_scale: float | None = None
        cavity_triangles: np.ndarray | None = None
        if cavity_region is not None:
            c_verts, c_faces, c_cents, c_out_norms, c_areas, cavity_scale = (
                _extract_validated_region_geometry(cavity_region, "cavity_region")
            )
            cavity_triangles = c_verts[c_faces]
            vert_blocks.append(c_verts)
            face_blocks.append(c_faces + vert_offset)
            centroid_blocks.append(c_cents)
            normal_blocks.append(-c_out_norms)
            area_blocks.append(c_areas)
            cavity_face_count = c_faces.shape[0]

        _verify_bodies_disjoint_and_enclosed(
            vert_blocks[: len(bodies)],
            body_triangles,
            body_centers,
            body_scales,
            cavity_triangles,
            cavity_scale,
        )

        self.body_regions = bodies
        self.cavity_region = cavity_region
        self.body_count = len(bodies)
        self.has_cavity = cavity_region is not None
        self.body_face_offsets = tuple(offsets)
        self.body_scales = tuple(body_scales)
        self.cavity_face_offset = cavity_face_offset
        self.cavity_face_count = cavity_face_count
        self.total_face_count = cavity_face_offset + cavity_face_count
        self.vertices = jnp.asarray(
            np.concatenate(vert_blocks, axis=0), dtype=jnp.float64
        )
        self.faces = jnp.asarray(np.concatenate(face_blocks, axis=0), dtype=jnp.int32)
        self.face_centroids = jnp.asarray(
            np.concatenate(centroid_blocks, axis=0), dtype=jnp.float64
        )
        self.face_normals = jnp.asarray(
            np.concatenate(normal_blocks, axis=0), dtype=jnp.float64
        )
        self.face_areas = jnp.asarray(
            np.concatenate(area_blocks, axis=0), dtype=jnp.float64
        )
        self.body_reference_centers = jnp.asarray(
            np.stack(body_centers, axis=0), dtype=jnp.float64
        )
        self.body_nullspaces = tuple(nullspaces)
        self.contract = contract
        self.binding_id = canonical_fingerprint(
            {
                "kind": "stokes-cdl-geometry-binding-3d",
                "bodies": tuple(region.feature_id for region in bodies),
                "cavity": None if cavity_region is None else cavity_region.feature_id,
                "offsets": tuple(offsets),
                "cavity_faces": cavity_face_count,
                "vertices": array_tree_fingerprint(self.vertices),
                "faces": array_tree_fingerprint(self.faces),
            }
        )


# ---------------------------------------------------------------------------
# Fast vectorized DP0 double-layer and completion assembly
# ---------------------------------------------------------------------------


def _map_triangles_batch(triangles: np.ndarray, ref_points: np.ndarray, /) -> np.ndarray:
    """Map reference triangle points ``(Q, 2)`` onto ``(N, 3, 3)`` triangles."""
    v0 = triangles[:, 0:1, :]
    e1 = triangles[:, 1:2, :] - v0
    e2 = triangles[:, 2:3, :] - v0
    return v0 + ref_points[None, :, 0:1] * e1 + ref_points[None, :, 1:2] * e2


def _collect_adjacent_face_groups(
    faces: np.ndarray, /
) -> tuple[
    dict[tuple[int, int, int, int], list[tuple[int, int]]],
    dict[tuple[int, int], list[tuple[int, int]]],
]:
    """Group shared-edge and shared-vertex face pairs by local reference orientation."""
    vert_to_faces: dict[int, list[int]] = {}
    for face_idx in range(faces.shape[0]):
        for vert in faces[face_idx]:
            vert_to_faces.setdefault(int(vert), []).append(face_idx)

    adj_pairs: set[tuple[int, int]] = set()
    for face_list in vert_to_faces.values():
        for left in face_list:
            for right in face_list:
                if left != right:
                    adj_pairs.add((left, right))

    edge_groups: dict[tuple[int, int, int, int], list[tuple[int, int]]] = {}
    vert_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for target, source in sorted(adj_pairs):
        f_t = faces[target]
        f_s = faces[source]
        shared = sorted(
            {int(f_t[0]), int(f_t[1]), int(f_t[2])}
            & {int(f_s[0]), int(f_s[1]), int(f_s[2])}
        )
        if len(shared) == 2:
            tl0 = int(np.flatnonzero(f_t == shared[0])[0])
            tl1 = int(np.flatnonzero(f_t == shared[1])[0])
            sl0 = int(np.flatnonzero(f_s == shared[0])[0])
            sl1 = int(np.flatnonzero(f_s == shared[1])[0])
            edge_groups.setdefault((tl0, tl1, sl0, sl1), []).append((target, source))
        elif len(shared) == 1:
            tl = int(np.flatnonzero(f_t == shared[0])[0])
            sl = int(np.flatnonzero(f_s == shared[0])[0])
            vert_groups.setdefault((tl, sl), []).append((target, source))
    return edge_groups, vert_groups


def _evaluate_duffy_group(
    triangles: np.ndarray,
    normals_fluid: np.ndarray,
    jacobians: np.ndarray,
    pairs: list[tuple[int, int]],
    test_ref: np.ndarray,
    source_ref: np.ndarray,
    weights: np.ndarray,
    epsilon_sq: float,
    /,
) -> np.ndarray:
    """Evaluate strong DP0 double-layer blocks ``(P, 3, 3)`` for one Duffy group."""
    pair_arr = np.asarray(pairs, dtype=np.int32)
    t_idx = pair_arr[:, 0]
    s_idx = pair_arr[:, 1]
    xp = _map_triangles_batch(triangles[t_idx], test_ref)
    yp = _map_triangles_batch(triangles[s_idx], source_ref)
    diff = xp - yp
    r2 = np.sum(diff * diff, axis=-1) + epsilon_sq
    if np.any(~np.isfinite(r2)) or np.any(r2 <= 0.0):
        raise ValueError("Stokes CDL Duffy quadrature encountered a singular point.")
    r = np.sqrt(r2)
    rn = np.sum(diff * normals_fluid[s_idx, None, :], axis=-1)
    # T_DL(x, y; n) = -StokesLayerKernel3D.source_traction(x, y, n) = +3/(4*pi) r_i r_j (r.n)/r^5
    # Strong factor: jac_target / area_target == 2.0 identically!
    pref = (
        (3.0 / (4.0 * math.pi))
        * rn
        / (r2 * r2 * r)
        * (2.0 * jacobians[s_idx, None] * weights[None, :])
    )
    weighted_diff = pref[..., None] * diff
    return np.matmul(np.swapaxes(weighted_diff, -1, -2), diff)


def _assemble_double_layer_matrix(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals_fluid: np.ndarray,
    areas: np.ndarray,
    policy: StokesCDLPolicy3D,
    /,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Assemble strong DP0 double-layer matrix ``K`` using regular + Duffy rules."""
    nf = faces.shape[0]
    triangles = vertices[faces]
    jacobians = 2.0 * areas
    eps_sq = policy.epsilon * policy.epsilon

    reg_pts, reg_wts = _regular_rule(policy.regular_order)
    q_count = reg_pts.shape[0]
    mapped_pts = _map_triangles_batch(triangles, reg_pts)

    k_blocks = np.zeros((nf, nf, 3, 3), dtype=np.float64)
    w_t = 2.0 * reg_wts
    w_s = jacobians[:, None] * reg_wts[None, :]
    chunk_size = 32
    for start in range(0, nf, chunk_size):
        stop = min(start + chunk_size, nf)
        batch = stop - start
        xi = mapped_pts[start:stop]
        diff = xi[:, None, :, None, :] - mapped_pts[None, :, None, :, :]
        r2 = np.sum(diff * diff, axis=-1) + eps_sq
        for bi in range(batch):
            r2[bi, start + bi] = 1.0
        if np.any(~np.isfinite(r2)) or np.any(r2 <= 0.0):
            raise ValueError(
                "Stokes CDL regular quadrature encountered a singular point."
            )
        r = np.sqrt(r2)
        rn = np.sum(diff * normals_fluid[None, :, None, None, :], axis=-1)
        pref = (3.0 / (4.0 * math.pi)) * rn / (r2 * r2 * r)
        for bi in range(batch):
            pref[bi, start + bi] = 0.0
        pw = (pref * w_t[None, None, :, None] * w_s[None, :, None, :]).reshape(
            (batch, nf, q_count * q_count)
        )
        d_flat = diff.reshape((batch, nf, q_count * q_count, 3))
        wd = pw[..., None] * d_flat
        k_blocks[start:stop] = np.matmul(np.swapaxes(wd, -1, -2), d_flat)

    edge_groups, vert_groups = _collect_adjacent_face_groups(faces)
    edge_test_base, edge_src_base, edge_w = _duffy_rule(
        policy.singular_order, "shared-edge"
    )
    vert_test_base, vert_src_base, vert_w = _duffy_rule(
        policy.singular_order, "shared-vertex"
    )

    shared_edge_count = 0
    for (tl0, tl1, sl0, sl1), pairs in edge_groups.items():
        tr = _remap_edge(edge_test_base, tl0, tl1)
        sr = _remap_edge(edge_src_base, sl0, sl1)
        blocks = _evaluate_duffy_group(
            triangles, normals_fluid, jacobians, pairs, tr, sr, edge_w, eps_sq
        )
        pair_arr = np.asarray(pairs, dtype=np.int32)
        k_blocks[pair_arr[:, 0], pair_arr[:, 1]] = blocks
        shared_edge_count += len(pairs)

    shared_vert_count = 0
    for (tl, sl), pairs in vert_groups.items():
        tr = _remap_vertex(vert_test_base, tl)
        sr = _remap_vertex(vert_src_base, sl)
        blocks = _evaluate_duffy_group(
            triangles, normals_fluid, jacobians, pairs, tr, sr, vert_w, eps_sq
        )
        pair_arr = np.asarray(pairs, dtype=np.int32)
        k_blocks[pair_arr[:, 0], pair_arr[:, 1]] = blocks
        shared_vert_count += len(pairs)

    coincident_count = nf
    disjoint_count = nf * nf - coincident_count - shared_edge_count - shared_vert_count
    k_matrix = np.transpose(k_blocks, (0, 2, 1, 3)).reshape((3 * nf, 3 * nf))
    return k_matrix, (
        coincident_count,
        shared_edge_count,
        shared_vert_count,
        disjoint_count,
    )


def _assemble_completion_columns(
    vertices: np.ndarray,
    faces: np.ndarray,
    body_centers: np.ndarray,
    regular_order: int,
    viscosity: float,
    /,
) -> np.ndarray:
    """Assemble DP0 triangle-averaged Stokeslet + rotlet completion columns ``(3N, 6M)``."""
    nf = faces.shape[0]
    num_bodies = body_centers.shape[0]
    triangles = vertices[faces]
    reg_pts, reg_wts = _regular_rule(regular_order)
    # Reference triangle area is 0.5, so cell-average weights are 2 * reg_wts
    w_avg = 2.0 * reg_wts
    mapped_pts = _map_triangles_batch(triangles, reg_pts)
    inv_8pi_mu = 1.0 / (8.0 * math.pi * viscosity)
    eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

    columns = np.zeros((3 * nf, 6 * num_bodies), dtype=np.float64)
    for b in range(num_bodies):
        diff = mapped_pts - body_centers[b][None, None, :]
        r2 = np.sum(diff * diff, axis=-1)
        if np.any(~np.isfinite(r2)) or np.any(r2 <= 0.0):
            raise ValueError(
                f"Body {b} completion center intersects a surface quadrature point."
            )
        r = np.sqrt(r2)
        r3 = r2 * r

        g_quad = (
            eye3 / r[..., None, None]
            + diff[..., :, None] * diff[..., None, :] / r3[..., None, None]
        ) * inv_8pi_mu
        g_avg = np.sum(w_avg[None, :, None, None] * g_quad, axis=1)

        # Rotlet: u(x) = (T x d) / (8 pi mu |d|^3)
        rot_quad = np.zeros((nf, reg_pts.shape[0], 3, 3), dtype=np.float64)
        rot_quad[:, :, 0, 1] = diff[:, :, 2]
        rot_quad[:, :, 0, 2] = -diff[:, :, 1]
        rot_quad[:, :, 1, 0] = -diff[:, :, 2]
        rot_quad[:, :, 1, 2] = diff[:, :, 0]
        rot_quad[:, :, 2, 0] = diff[:, :, 1]
        rot_quad[:, :, 2, 1] = -diff[:, :, 0]
        rot_quad *= inv_8pi_mu / r3[..., None, None]
        r_avg = np.sum(w_avg[None, :, None, None] * rot_quad, axis=1)

        block_b = np.concatenate((g_avg, r_avg), axis=-1).reshape((3 * nf, 6))
        columns[:, 6 * b : 6 * b + 6] = block_b
    return columns


def _assemble_compatibility_rows(binding: StokesCDLGeometryBinding3D, /) -> np.ndarray:
    """Assemble ``(6M, 3N)`` force/torque gauge rows from per-body nullspace metadata."""
    num_bodies = binding.body_count
    total_dofs = 3 * binding.total_face_count
    rows = np.zeros((6 * num_bodies, total_dofs), dtype=np.float64)
    for b in range(num_bodies):
        f_start = binding.body_face_offsets[b]
        f_stop = binding.body_face_offsets[b + 1]
        func_b = np.asarray(
            binding.body_nullspaces[b].force_torque_functionals,
            dtype=np.float64,
        )
        rows[6 * b : 6 * b + 6, 3 * f_start : 3 * f_stop] = func_b
    return rows


def _default_cdl_linear_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )


def _cdl_equilibration_scales(
    body_scales: tuple[float, ...],
    viscosity: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column wrench scales and gauge row scales making the CDL system O(1)."""
    num_bodies = len(body_scales)
    wrench_scales = np.empty((6 * num_bodies,), dtype=np.float64)
    gauge_row_scales = np.empty((6 * num_bodies,), dtype=np.float64)
    eight_pi_mu = 8.0 * math.pi * viscosity
    for b, span in enumerate(body_scales):
        char_len = 0.5 * span
        wrench_scales[6 * b : 6 * b + 3] = eight_pi_mu * char_len
        wrench_scales[6 * b + 3 : 6 * b + 6] = eight_pi_mu * char_len * char_len
        gauge_row_scales[6 * b : 6 * b + 3] = 1.0 / (char_len * char_len)
        gauge_row_scales[6 * b + 3 : 6 * b + 6] = 1.0 / (char_len**3)
    return wrench_scales, gauge_row_scales


@final
class StokesCDLOperator3D(StrictModule, NonTrainableState):
    """Prepared 3D Completed Double-Layer DP0 BEM operator and completion blocks."""

    binding: StokesCDLGeometryBinding3D
    kernel: StokesLayerKernel3D
    policy: StokesCDLPolicy3D
    double_layer_matrix: Array
    deflated_double_layer_matrix: Array
    completion_columns: Array
    compatibility_rows: Array
    system_matrix: Array
    wrench_scales: Array
    operator: DenseLinearOperator
    double_layer_operator: DenseLinearOperator
    pair_counts: tuple[int, int, int, int] = eqx.field(static=True)
    resident_bytes: int = eqx.field(static=True)
    contract: StokesBoundaryContract3D = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)

    def body_rigid_velocity_rhs(self, body_velocities: ArrayLike, /) -> Array:
        """Build the ``(3 N_tot + 6 M,)`` right-hand side for body twists ``(M, 6)``."""
        vel = jnp.asarray(body_velocities, dtype=self.system_matrix.dtype)
        expected = (self.binding.body_count, 6)
        if vel.shape == (6,) and self.binding.body_count == 1:
            vel = vel[None, :]
        if vel.shape != expected:
            raise ValueError(
                f"body_velocities must have shape {expected}; got {vel.shape}."
            )
        if not isinstance(vel, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(vel))):
            raise ValueError("body_velocities must be finite.")

        total_vel_dofs = 3 * self.binding.total_face_count
        rhs_u = jnp.zeros((total_vel_dofs,), dtype=self.system_matrix.dtype)
        for b in range(self.binding.body_count):
            start = 3 * self.binding.body_face_offsets[b]
            stop = 3 * self.binding.body_face_offsets[b + 1]
            modes = self.binding.body_nullspaces[b].rigid_velocity_modes.astype(
                self.system_matrix.dtype
            )
            rhs_u = rhs_u.at[start:stop].set(modes @ vel[b])
        rhs_gauge = jnp.zeros(
            (6 * self.binding.body_count,), dtype=self.system_matrix.dtype
        )
        return jnp.concatenate((rhs_u, rhs_gauge))

    def solve_resistance(
        self,
        body_velocities: ArrayLike,
        /,
        *,
        linear: LinearSolvePolicy | None = None,
    ) -> tuple[Array, Array, LinearSolveResult]:
        """Solve the CDL resistance problem for ``(density, wrenches, linear_result)``."""
        selected = _default_cdl_linear_policy() if linear is None else linear
        if not isinstance(selected, LinearSolvePolicy):
            raise TypeError("linear must be LinearSolvePolicy or None.")
        rhs = self.body_rigid_velocity_rhs(body_velocities)
        result = solve(
            LinearSystem(
                self.operator,
                problem_id=f"stokes-cdl-resistance-{self.operator_id[:16]}",
            ),
            rhs,
            policy=selected,
        )
        sol = jnp.asarray(result.value, dtype=self.system_matrix.dtype)
        vel_dofs = 3 * self.binding.total_face_count
        density = sol[:vel_dofs].reshape((self.binding.total_face_count, 3))
        wrenches = (sol[vel_dofs:] * self.wrench_scales.astype(sol.dtype)).reshape(
            (self.binding.body_count, 6)
        )
        return density, wrenches, result


def _build_deflated_and_bordered_system(
    k_host: np.ndarray,
    binding: StokesCDLGeometryBinding3D,
    normals_host: np.ndarray,
    areas_host: np.ndarray,
    comp_cols_host: np.ndarray,
    comp_rows_host: np.ndarray,
    wrench_scales_host: np.ndarray,
    gauge_row_scales_host: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Form ``A_DL = 1/2 I + K + N_cav`` and the equilibrated bordered CDL matrix."""
    vel_dim = 3 * binding.total_face_count
    system_dim = vel_dim + 6 * binding.body_count
    a_dl_host = 0.5 * np.eye(vel_dim, dtype=np.float64) + k_host
    if binding.has_cavity:
        c_start = binding.cavity_face_offset
        c_dof_start = 3 * c_start
        c_areas = areas_host[c_start:]
        c_normals = normals_host[c_start:]
        total_cav_area = float(np.sum(c_areas))
        n_c = c_normals.reshape(-1)
        n_c_weighted = (c_areas[:, None] * c_normals).reshape(-1)
        a_dl_host[c_dof_start:, c_dof_start:] += (
            np.outer(n_c, n_c_weighted) / total_cav_area
        )
    sys_host = np.zeros((system_dim, system_dim), dtype=np.float64)
    sys_host[:vel_dim, :vel_dim] = a_dl_host
    sys_host[:vel_dim, vel_dim:] = comp_cols_host * wrench_scales_host[None, :]
    sys_host[vel_dim:, :vel_dim] = gauge_row_scales_host[:, None] * comp_rows_host
    return a_dl_host, sys_host


def _cdl_operator_contract(
    kernel: StokesLayerKernel3D,
    binding: StokesCDLGeometryBinding3D,
    total_faces: int,
    system_dim: int,
    resident_bytes: int,
    /,
) -> StokesBoundaryContract3D:
    return StokesBoundaryContract3D(
        ambient_dimension=3,
        pde=kernel.contract.pde,
        geometry=binding.contract.geometry,
        formulation=(
            "Completed Double-Layer DP0 BEM: (1/2 I + K + N_cav) q + S_b F_b + R_b T_b = u "
            "with W_Fb q = 0, W_Tb q = 0"
        ),
        provider="PHYDRAX StokesCDLOperator3D regular/Duffy DP0 assembler",
        precision="float64",
        velocity_convention=kernel.contract.velocity_convention,
        traction_pressure_convention=binding.contract.traction_pressure_convention,
        resource_evidence=(
            f"bodies={binding.body_count}; total_faces={total_faces}; "
            f"system_dim={system_dim}; resident_bytes={resident_bytes}"
        ),
        error_evidence=(
            "second-kind Fredholm DP0 assembly with Duffy adjacent quadrature; "
            "continuum discretization error is not certified"
        ),
        non_goals=_STOKES_NON_GOALS,
    )


@checked
def prepare_stokes_cdl_dp0_3d(
    body_regions: Sequence[MeshRegion],
    /,
    *,
    viscosity: ArrayLike,
    cavity_region: MeshRegion | None = None,
    policy: StokesCDLPolicy3D | None = None,
) -> StokesCDLOperator3D:
    """Prepare a bounded dense 3D Completed Double-Layer DP0 BEM operator."""
    selected = StokesCDLPolicy3D() if policy is None else policy
    kernel = StokesLayerKernel3D(viscosity)
    binding = StokesCDLGeometryBinding3D(body_regions, cavity_region=cavity_region)

    total_faces = binding.total_face_count
    if total_faces > selected.max_total_faces:
        raise ValueError(
            f"Stokes CDL total face count {total_faces} exceeds policy "
            f"max_total_faces={selected.max_total_faces}."
        )
    system_dim = 3 * total_faces + 6 * binding.body_count
    matrix_bytes = system_dim * system_dim * np.dtype(np.float64).itemsize
    if matrix_bytes > selected.max_matrix_bytes:
        raise ValueError(
            f"Stokes CDL system matrix ({matrix_bytes} bytes) exceeds policy "
            f"max_matrix_bytes={selected.max_matrix_bytes}."
        )

    vertices_host = np.asarray(binding.vertices, dtype=np.float64)
    faces_host = np.asarray(binding.faces, dtype=np.int32)
    normals_host = np.asarray(binding.face_normals, dtype=np.float64)
    areas_host = np.asarray(binding.face_areas, dtype=np.float64)
    centers_host = np.asarray(binding.body_reference_centers, dtype=np.float64)

    k_host, pair_counts = _assemble_double_layer_matrix(
        vertices_host, faces_host, normals_host, areas_host, selected
    )
    comp_cols_host = _assemble_completion_columns(
        vertices_host,
        faces_host,
        centers_host,
        selected.regular_order,
        float(kernel.viscosity),
    )
    comp_rows_host = _assemble_compatibility_rows(binding)
    wrench_scales_host, gauge_row_scales_host = _cdl_equilibration_scales(
        binding.body_scales, float(kernel.viscosity)
    )
    a_dl_host, sys_host = _build_deflated_and_bordered_system(
        k_host,
        binding,
        normals_host,
        areas_host,
        comp_cols_host,
        comp_rows_host,
        wrench_scales_host,
        gauge_row_scales_host,
    )

    k_arr = jnp.asarray(k_host, dtype=jnp.float64)
    a_dl_arr = jnp.asarray(a_dl_host, dtype=jnp.float64)
    comp_cols_arr = jnp.asarray(comp_cols_host, dtype=jnp.float64)
    comp_rows_arr = jnp.asarray(comp_rows_host, dtype=jnp.float64)
    sys_arr = jnp.asarray(sys_host, dtype=jnp.float64)
    wrench_scales_arr = jnp.asarray(wrench_scales_host, dtype=jnp.float64)

    operator_id = canonical_fingerprint(
        {
            "kind": "stokes-cdl-dp0-operator-3d",
            "binding": binding.binding_id,
            "policy": selected.policy_id,
            "kernel": kernel.kernel_id,
            "system_matrix": array_tree_fingerprint(sys_arr),
            "wrench_scales": array_tree_fingerprint(wrench_scales_arr),
        }
    )
    dl_op_id = canonical_fingerprint(
        {"kind": "stokes-cdl-dp0-double-layer-3d", "operator": operator_id}
    )
    operator = DenseLinearOperator(sys_arr, operator_id=operator_id)
    dl_operator = DenseLinearOperator(a_dl_arr, operator_id=dl_op_id)
    resident_bytes = (
        k_arr.nbytes
        + a_dl_arr.nbytes
        + comp_cols_arr.nbytes
        + comp_rows_arr.nbytes
        + sys_arr.nbytes
        + wrench_scales_arr.nbytes
    )
    contract = _cdl_operator_contract(
        kernel, binding, total_faces, system_dim, resident_bytes
    )
    return StokesCDLOperator3D(
        binding=binding,
        kernel=kernel,
        policy=selected,
        double_layer_matrix=k_arr,
        deflated_double_layer_matrix=a_dl_arr,
        completion_columns=comp_cols_arr,
        compatibility_rows=comp_rows_arr,
        system_matrix=sys_arr,
        wrench_scales=wrench_scales_arr,
        operator=operator,
        double_layer_operator=dl_operator,
        pair_counts=pair_counts,
        resident_bytes=resident_bytes,
        contract=contract,
        operator_id=operator_id,
    )


__all__ = [
    "StokesCDLGeometryBinding3D",
    "StokesCDLOperator3D",
    "StokesCDLPolicy3D",
    "prepare_stokes_cdl_dp0_3d",
]
