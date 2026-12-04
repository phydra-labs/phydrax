#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host-side pure-NumPy 2D and 3D simplex clipping primitives.

Provides Freudenthal/Kuhn reference decompositions and exact piecewise-linear
clipping of 2D triangles and 3D tetrahedra (as well as subdivided triangles,
quadrilaterals, tetrahedra, and hexahedra) onto the active half-space
``phi > 0``, returning positively oriented volume sub-simplices and outward-
oriented zero-level-set surface cap simplices.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import permutations
from numbers import Integral
from typing import assert_never, final, Literal

import numpy as np
from numpy.typing import ArrayLike

from .._validation import finite_real_scalar, positive_integer
from ..typing import parse


type ClipCellKind = Literal["triangle", "quadrilateral", "tetrahedron", "hexahedron"]


@final
@dataclass(frozen=True, slots=True)
class SimplexClipFragment:
    """Clipped active volume sub-simplices and oriented zero-level-set cap."""

    volume_simplices: np.ndarray
    surface_simplices: np.ndarray
    surface_normals: np.ndarray
    volume: float
    surface_area: float
    fully_inside: bool = False


def _build_freudenthal_table(dimension: int, /) -> np.ndarray:
    """Construct positively oriented Kuhn/Freudenthal simplices of ``[0, 1]^d``."""
    simplices: list[np.ndarray] = []
    for perm in permutations(range(dimension)):
        coords = np.zeros((dimension + 1, dimension), dtype=np.float64)
        for step, axis in enumerate(perm, start=1):
            coords[step] = coords[step - 1]
            coords[step, axis] = 1.0
        edges = coords[1:] - coords[0]
        if float(np.linalg.det(edges)) < 0.0:
            coords[[dimension - 1, dimension]] = coords[[dimension, dimension - 1]]
        simplices.append(coords)
    return np.stack(simplices, axis=0)


_FREUDENTHAL_2D = _build_freudenthal_table(2)
_FREUDENTHAL_3D = _build_freudenthal_table(3)


def freudenthal_subsimplices(dimension: int, /) -> np.ndarray:
    """Return positively oriented Kuhn/Freudenthal sub-simplices of ``[0, 1]^d``.

    Returns shape ``(2, 3, 2)`` for ``dimension == 2`` and ``(6, 4, 3)`` for
    ``dimension == 3`` in reference coordinates.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be an integer (2 or 3).")
    dim = int(dimension)
    if dim == 2:
        return _FREUDENTHAL_2D.copy()
    if dim == 3:
        return _FREUDENTHAL_3D.copy()
    raise ValueError("dimension must be 2 or 3.")


def _validate_tolerance(predicate_tolerance: float, /) -> float:
    tol = finite_real_scalar(predicate_tolerance, "predicate_tolerance")
    if tol < 0.0:
        raise ValueError("predicate_tolerance must be non-negative.")
    return tol


def _validate_simplex_inputs(
    ref_verts: ArrayLike,
    phys_verts: ArrayLike,
    phi: ArrayLike,
    dimension: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = np.asarray(ref_verts, dtype=np.float64)
    phys = np.asarray(phys_verts, dtype=np.float64)
    values = np.asarray(phi, dtype=np.float64)
    expected = (dimension + 1, dimension)
    if (
        ref.shape != expected
        or phys.shape != expected
        or values.shape != (dimension + 1,)
    ):
        raise ValueError(
            f"A {dimension}D simplex requires ref_verts and phys_verts of shape "
            f"{expected} and phi of shape ({dimension + 1},)."
        )
    if not (
        np.all(np.isfinite(ref))
        and np.all(np.isfinite(phys))
        and np.all(np.isfinite(values))
    ):
        raise ValueError("Simplex clipping inputs must be finite.")
    edges = phys[1:] - phys[0]
    scale = float(np.max(np.linalg.norm(phys[:, None, :] - phys[None, :, :], axis=-1)))
    det_tol = 64.0 * float(np.finfo(np.float64).eps) * (scale**dimension)
    if abs(float(np.linalg.det(edges))) <= det_tol:
        raise ValueError(f"Input {dimension}D physical simplex is degenerate.")
    return ref, phys, values


def _outward_unit_normal(phys: np.ndarray, phi_eff: np.ndarray, /) -> np.ndarray:
    edges = phys[1:] - phys[0]
    delta = phi_eff[1:] - phi_eff[0]
    grad = np.linalg.solve(edges, delta)
    norm = float(np.linalg.norm(grad))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(
            "Level-set gradient vanishes on cut simplex; orientation is ambiguous."
        )
    return (-grad / norm).astype(np.float64)


def _interp_edge(
    ref: np.ndarray,
    phys: np.ndarray,
    phi_eff: np.ndarray,
    positive_idx: int,
    negative_idx: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    phi_p = float(phi_eff[positive_idx])
    phi_n = float(phi_eff[negative_idx])
    weight = phi_p / (phi_p - phi_n)
    ref_pt = (1.0 - weight) * ref[positive_idx] + weight * ref[negative_idx]
    phys_pt = (1.0 - weight) * phys[positive_idx] + weight * phys[negative_idx]
    return ref_pt, phys_pt


def _orient_volume_2d(
    triangles_ref: list[np.ndarray], triangles_phys: list[np.ndarray], /
) -> tuple[np.ndarray, float]:
    oriented: list[np.ndarray] = []
    total_area = 0.0
    for tri_ref, tri_phys in zip(triangles_ref, triangles_phys, strict=True):
        edges = tri_phys[1:] - tri_phys[0]
        signed_twice = float(edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0])
        if signed_twice < 0.0:
            tri_ref = tri_ref[[0, 2, 1]]
            signed_twice = -signed_twice
        area = 0.5 * signed_twice
        if area <= 0.0:
            raise ValueError("Clipped 2D sub-triangle has non-positive area.")
        oriented.append(tri_ref)
        total_area += area
    return np.stack(oriented, axis=0), total_area


def _orient_surface_2d(
    segments_ref: list[np.ndarray],
    segments_phys: list[np.ndarray],
    outward_normal: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not segments_ref or outward_normal is None:
        return (
            np.empty((0, 2, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            0.0,
        )
    oriented: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    total_length = 0.0
    for seg_ref, seg_phys in zip(segments_ref, segments_phys, strict=True):
        tangent = seg_phys[1] - seg_phys[0]
        length = float(np.linalg.norm(tangent))
        if length <= 0.0:
            raise ValueError("Clipped 2D surface segment has non-positive length.")
        # CCW orientation puts the active interior to the left and outward_normal
        # to the right: (tangent_y, -tangent_x) . outward_normal > 0.
        if float(tangent[1] * outward_normal[0] - tangent[0] * outward_normal[1]) < 0.0:
            seg_ref = seg_ref[[1, 0]]
        oriented.append(seg_ref)
        normals.append(outward_normal.copy())
        total_length += length
    return np.stack(oriented, axis=0), np.stack(normals, axis=0), total_length


def _clip_2d_cut_cases(
    ref: np.ndarray,
    phys: np.ndarray,
    phi_eff: np.ndarray,
    pos: list[int],
    zero: list[int],
    neg: list[int],
    /,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Handle exact 2D triangle cuts when at least one vertex has negative ``phi``."""
    if len(pos) == 1 and len(zero) == 1 and len(neg) == 1:
        p0, z0, n0 = pos[0], zero[0], neg[0]
        c_ref, c_phys = _interp_edge(ref, phys, phi_eff, p0, n0)
        return (
            [np.stack((ref[p0], ref[z0], c_ref), axis=0)],
            [np.stack((phys[p0], phys[z0], c_phys), axis=0)],
            [np.stack((ref[z0], c_ref), axis=0)],
            [np.stack((phys[z0], c_phys), axis=0)],
        )
    if len(pos) == 1 and len(neg) == 2:
        p0, n0, n1 = pos[0], neg[0], neg[1]
        c0_ref, c0_phys = _interp_edge(ref, phys, phi_eff, p0, n0)
        c1_ref, c1_phys = _interp_edge(ref, phys, phi_eff, p0, n1)
        return (
            [np.stack((ref[p0], c0_ref, c1_ref), axis=0)],
            [np.stack((phys[p0], c0_phys, c1_phys), axis=0)],
            [np.stack((c0_ref, c1_ref), axis=0)],
            [np.stack((c0_phys, c1_phys), axis=0)],
        )
    p0, p1, n0 = pos[0], pos[1], neg[0]
    c0_ref, c0_phys = _interp_edge(ref, phys, phi_eff, p0, n0)
    c1_ref, c1_phys = _interp_edge(ref, phys, phi_eff, p1, n0)
    return (
        [
            np.stack((ref[p0], ref[p1], c1_ref), axis=0),
            np.stack((ref[p0], c1_ref, c0_ref), axis=0),
        ],
        [
            np.stack((phys[p0], phys[p1], c1_phys), axis=0),
            np.stack((phys[p0], c1_phys, c0_phys), axis=0),
        ],
        [np.stack((c0_ref, c1_ref), axis=0)],
        [np.stack((c0_phys, c1_phys), axis=0)],
    )


def clip_simplex_2d(
    ref_verts: ArrayLike,
    phys_verts: ArrayLike,
    phi: ArrayLike,
    /,
    *,
    predicate_tolerance: float = 1e-12,
) -> SimplexClipFragment | None:
    """Clip a 2D triangle onto ``phi > 0`` using exact piecewise-linear cuts."""
    tol = _validate_tolerance(predicate_tolerance)
    ref, phys, values = _validate_simplex_inputs(ref_verts, phys_verts, phi, 2)
    pos = [i for i in range(3) if float(values[i]) > tol]
    neg = [i for i in range(3) if float(values[i]) < -tol]
    zero = [i for i in range(3) if abs(float(values[i])) <= tol]
    if len(zero) == 3:
        raise ValueError(
            "Ambiguous 2D simplex level-set classification: all vertices lie "
            "within predicate_tolerance of zero."
        )
    if not pos:
        return None
    phi_eff = np.where(np.abs(values) <= tol, 0.0, values)
    normal = _outward_unit_normal(phys, phi_eff) if (neg or len(zero) == 2) else None

    if not neg:
        vol_ref = [ref.copy()]
        vol_phys = [phys.copy()]
        if len(zero) == 2:
            z0, z1 = zero
            surf_ref = [np.stack((ref[z0], ref[z1]), axis=0)]
            surf_phys = [np.stack((phys[z0], phys[z1]), axis=0)]
        else:
            surf_ref, surf_phys = [], []
    else:
        vol_ref, vol_phys, surf_ref, surf_phys = _clip_2d_cut_cases(
            ref, phys, phi_eff, pos, zero, neg
        )

    volume_simplices, volume = _orient_volume_2d(vol_ref, vol_phys)
    surface_simplices, surface_normals, surface_area = _orient_surface_2d(
        surf_ref, surf_phys, normal
    )
    return SimplexClipFragment(
        volume_simplices=volume_simplices,
        surface_simplices=surface_simplices,
        surface_normals=surface_normals,
        volume=volume,
        surface_area=surface_area,
        fully_inside=(not neg and len(zero) < 2),
    )


def _orient_volume_3d(
    tets_ref: list[np.ndarray], tets_phys: list[np.ndarray], /
) -> tuple[np.ndarray, float]:
    oriented: list[np.ndarray] = []
    total_volume = 0.0
    for tet_ref, tet_phys in zip(tets_ref, tets_phys, strict=True):
        signed_six = float(np.linalg.det(tet_phys[1:] - tet_phys[0]))
        if signed_six < 0.0:
            tet_ref = tet_ref[[0, 1, 3, 2]]
            signed_six = -signed_six
        vol = signed_six / 6.0
        if vol <= 0.0:
            raise ValueError("Clipped 3D sub-tetrahedron has non-positive volume.")
        oriented.append(tet_ref)
        total_volume += vol
    return np.stack(oriented, axis=0), total_volume


def _orient_surface_3d(
    tris_ref: list[np.ndarray],
    tris_phys: list[np.ndarray],
    outward_normal: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not tris_ref or outward_normal is None:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            0.0,
        )
    oriented: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    total_area = 0.0
    for tri_ref, tri_phys in zip(tris_ref, tris_phys, strict=True):
        cross = np.cross(tri_phys[1] - tri_phys[0], tri_phys[2] - tri_phys[0])
        area = 0.5 * float(np.linalg.norm(cross))
        if area <= 0.0:
            raise ValueError("Clipped 3D surface triangle has non-positive area.")
        if float(np.dot(cross, outward_normal)) < 0.0:
            tri_ref = tri_ref[[0, 2, 1]]
        oriented.append(tri_ref)
        normals.append(outward_normal.copy())
        total_area += area
    return np.stack(oriented, axis=0), np.stack(normals, axis=0), total_area


def _clip_3d_strict_cases(
    ref: np.ndarray,
    phys: np.ndarray,
    phi_eff: np.ndarray,
    pos: list[int],
    neg: list[int],
    /,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Handle strict 3D tetrahedron cuts with zero vertices on the interface."""
    if len(pos) == 1:
        p0 = pos[0]
        c0_r, c0_p = _interp_edge(ref, phys, phi_eff, p0, neg[0])
        c1_r, c1_p = _interp_edge(ref, phys, phi_eff, p0, neg[1])
        c2_r, c2_p = _interp_edge(ref, phys, phi_eff, p0, neg[2])
        return (
            [np.stack((ref[p0], c0_r, c1_r, c2_r), axis=0)],
            [np.stack((phys[p0], c0_p, c1_p, c2_p), axis=0)],
            [np.stack((c0_r, c1_r, c2_r), axis=0)],
            [np.stack((c0_p, c1_p, c2_p), axis=0)],
        )
    if len(pos) == 2:
        p0, p1 = pos
        n0, n1 = neg
        c00_r, c00_p = _interp_edge(ref, phys, phi_eff, p0, n0)
        c01_r, c01_p = _interp_edge(ref, phys, phi_eff, p0, n1)
        c10_r, c10_p = _interp_edge(ref, phys, phi_eff, p1, n0)
        c11_r, c11_p = _interp_edge(ref, phys, phi_eff, p1, n1)
        # Consistent 3-tetrahedron prism decomposition sharing diagonal (c00, c11)
        # on the zero-level-set quad (c00, c10, c11, c01).
        vol_r = [
            np.stack((ref[p0], c00_r, c01_r, ref[p1]), axis=0),
            np.stack((ref[p1], c00_r, c01_r, c11_r), axis=0),
            np.stack((ref[p1], c00_r, c10_r, c11_r), axis=0),
        ]
        vol_p = [
            np.stack((phys[p0], c00_p, c01_p, phys[p1]), axis=0),
            np.stack((phys[p1], c00_p, c01_p, c11_p), axis=0),
            np.stack((phys[p1], c00_p, c10_p, c11_p), axis=0),
        ]
        surf_r = [
            np.stack((c00_r, c10_r, c11_r), axis=0),
            np.stack((c00_r, c11_r, c01_r), axis=0),
        ]
        surf_p = [
            np.stack((c00_p, c10_p, c11_p), axis=0),
            np.stack((c00_p, c11_p, c01_p), axis=0),
        ]
        return vol_r, vol_p, surf_r, surf_p
    p0, p1, p2 = pos
    n0 = neg[0]
    c0_r, c0_p = _interp_edge(ref, phys, phi_eff, p0, n0)
    c1_r, c1_p = _interp_edge(ref, phys, phi_eff, p1, n0)
    c2_r, c2_p = _interp_edge(ref, phys, phi_eff, p2, n0)
    vol_r = [
        np.stack((ref[p0], ref[p1], ref[p2], c0_r), axis=0),
        np.stack((ref[p1], ref[p2], c0_r, c1_r), axis=0),
        np.stack((ref[p2], c0_r, c1_r, c2_r), axis=0),
    ]
    vol_p = [
        np.stack((phys[p0], phys[p1], phys[p2], c0_p), axis=0),
        np.stack((phys[p1], phys[p2], c0_p, c1_p), axis=0),
        np.stack((phys[p2], c0_p, c1_p, c2_p), axis=0),
    ]
    return (
        vol_r,
        vol_p,
        [np.stack((c0_r, c1_r, c2_r), axis=0)],
        [np.stack((c0_p, c1_p, c2_p), axis=0)],
    )


def _clip_3d_vertex_zero_cases(
    ref: np.ndarray,
    phys: np.ndarray,
    phi_eff: np.ndarray,
    pos: list[int],
    zero: list[int],
    neg: list[int],
    /,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Handle exact 3D cuts passing through one or two tetrahedron vertices."""
    if len(pos) == 1 and len(zero) == 2 and len(neg) == 1:
        p0, z0, z1, n0 = pos[0], zero[0], zero[1], neg[0]
        c_r, c_p = _interp_edge(ref, phys, phi_eff, p0, n0)
        return (
            [np.stack((ref[p0], ref[z0], ref[z1], c_r), axis=0)],
            [np.stack((phys[p0], phys[z0], phys[z1], c_p), axis=0)],
            [np.stack((ref[z0], ref[z1], c_r), axis=0)],
            [np.stack((phys[z0], phys[z1], c_p), axis=0)],
        )
    if len(pos) == 1 and len(zero) == 1 and len(neg) == 2:
        p0, z0, n0, n1 = pos[0], zero[0], neg[0], neg[1]
        c0_r, c0_p = _interp_edge(ref, phys, phi_eff, p0, n0)
        c1_r, c1_p = _interp_edge(ref, phys, phi_eff, p0, n1)
        return (
            [np.stack((ref[p0], ref[z0], c0_r, c1_r), axis=0)],
            [np.stack((phys[p0], phys[z0], c0_p, c1_p), axis=0)],
            [np.stack((ref[z0], c0_r, c1_r), axis=0)],
            [np.stack((phys[z0], c0_p, c1_p), axis=0)],
        )
    p0, p1, z0, n0 = pos[0], pos[1], zero[0], neg[0]
    c0_r, c0_p = _interp_edge(ref, phys, phi_eff, p0, n0)
    c1_r, c1_p = _interp_edge(ref, phys, phi_eff, p1, n0)
    return (
        [
            np.stack((ref[z0], ref[p0], ref[p1], c1_r), axis=0),
            np.stack((ref[z0], ref[p0], c1_r, c0_r), axis=0),
        ],
        [
            np.stack((phys[z0], phys[p0], phys[p1], c1_p), axis=0),
            np.stack((phys[z0], phys[p0], c1_p, c0_p), axis=0),
        ],
        [np.stack((ref[z0], c0_r, c1_r), axis=0)],
        [np.stack((phys[z0], c0_p, c1_p), axis=0)],
    )


def clip_simplex_3d(
    ref_verts: ArrayLike,
    phys_verts: ArrayLike,
    phi: ArrayLike,
    /,
    *,
    predicate_tolerance: float = 1e-12,
) -> SimplexClipFragment | None:
    """Clip a 3D tetrahedron onto ``phi > 0`` using exact piecewise-linear cuts."""
    tol = _validate_tolerance(predicate_tolerance)
    ref, phys, values = _validate_simplex_inputs(ref_verts, phys_verts, phi, 3)
    pos = [i for i in range(4) if float(values[i]) > tol]
    neg = [i for i in range(4) if float(values[i]) < -tol]
    zero = [i for i in range(4) if abs(float(values[i])) <= tol]
    if len(zero) == 4:
        raise ValueError(
            "Ambiguous 3D simplex level-set classification: all vertices lie "
            "within predicate_tolerance of zero."
        )
    if not pos:
        return None
    phi_eff = np.where(np.abs(values) <= tol, 0.0, values)
    normal = _outward_unit_normal(phys, phi_eff) if (neg or len(zero) == 3) else None

    if not neg:
        vol_r = [ref.copy()]
        vol_p = [phys.copy()]
        if len(zero) == 3:
            z0, z1, z2 = zero
            surf_r = [np.stack((ref[z0], ref[z1], ref[z2]), axis=0)]
            surf_p = [np.stack((phys[z0], phys[z1], phys[z2]), axis=0)]
        else:
            surf_r, surf_p = [], []
    elif not zero:
        vol_r, vol_p, surf_r, surf_p = _clip_3d_strict_cases(ref, phys, phi_eff, pos, neg)
    else:
        vol_r, vol_p, surf_r, surf_p = _clip_3d_vertex_zero_cases(
            ref, phys, phi_eff, pos, zero, neg
        )

    volume_simplices, volume = _orient_volume_3d(vol_r, vol_p)
    surface_simplices, surface_normals, surface_area = _orient_surface_3d(
        surf_r, surf_p, normal
    )
    return SimplexClipFragment(
        volume_simplices=volume_simplices,
        surface_simplices=surface_simplices,
        surface_normals=surface_normals,
        volume=volume,
        surface_area=surface_area,
        fully_inside=(not neg and len(zero) < 3),
    )


def _subdivide_triangle(subdivision: int, /) -> np.ndarray:
    step = 1.0 / float(subdivision)
    tris: list[np.ndarray] = []
    for i in range(subdivision):
        for j in range(subdivision - i):
            u0, v0 = i * step, j * step
            u1, v1 = (i + 1) * step, (j + 1) * step
            tris.append(np.asarray(((u0, v0), (u1, v0), (u0, v1)), dtype=np.float64))
            if i + j + 2 <= subdivision:
                tris.append(np.asarray(((u1, v0), (u1, v1), (u0, v1)), dtype=np.float64))
    return np.stack(tris, axis=0)


def _subdivide_quadrilateral(subdivision: int, /) -> np.ndarray:
    step = 1.0 / float(subdivision)
    base = _FREUDENTHAL_2D * step
    blocks = [
        base + np.asarray((i * step, j * step), dtype=np.float64)
        for i in range(subdivision)
        for j in range(subdivision)
    ]
    return np.concatenate(blocks, axis=0)


def _subdivide_tetrahedron(subdivision: int, /) -> np.ndarray:
    """Conforming Bey/Freudenthal red refinement of unit tetrahedron into ``s^3`` tets."""
    step = 1.0 / float(subdivision)
    tets: list[np.ndarray] = []

    def pt(a: int, b: int, c: int) -> tuple[float, float, float]:
        return (a * step, b * step, c * step)

    for i in range(subdivision):
        for j in range(subdivision - i):
            for k in range(subdivision - i - j):
                tets.append(
                    np.asarray(
                        (pt(i, j, k), pt(i + 1, j, k), pt(i, j + 1, k), pt(i, j, k + 1)),
                        dtype=np.float64,
                    )
                )
                if i + j + k <= subdivision - 2:
                    a = pt(i + 1, j, k)
                    b = pt(i, j + 1, k)
                    c = pt(i, j, k + 1)
                    d = pt(i + 1, j + 1, k)
                    e = pt(i + 1, j, k + 1)
                    f = pt(i, j + 1, k + 1)
                    # Four positively oriented tetrahedra sharing diagonal (c, d).
                    tets.append(np.asarray((c, d, e, a), dtype=np.float64))
                    tets.append(np.asarray((c, d, f, e), dtype=np.float64))
                    tets.append(np.asarray((c, d, b, f), dtype=np.float64))
                    tets.append(np.asarray((c, d, a, b), dtype=np.float64))
                if i + j + k <= subdivision - 3:
                    tets.append(
                        np.asarray(
                            (
                                pt(i + 1, j + 1, k),
                                pt(i, j + 1, k + 1),
                                pt(i + 1, j, k + 1),
                                pt(i + 1, j + 1, k + 1),
                            ),
                            dtype=np.float64,
                        )
                    )
    return np.stack(tets, axis=0)


def _subdivide_hexahedron(subdivision: int, /) -> np.ndarray:
    step = 1.0 / float(subdivision)
    base = _FREUDENTHAL_3D * step
    blocks = [
        base + np.asarray((i * step, j * step, k * step), dtype=np.float64)
        for i in range(subdivision)
        for j in range(subdivision)
        for k in range(subdivision)
    ]
    return np.concatenate(blocks, axis=0)


def _shape_weights(cell_kind: ClipCellKind, coords: np.ndarray, /) -> np.ndarray:
    """Evaluate canonical P1/Q1 cell shape functions at canonical coords ``(..., d)``."""
    match cell_kind:
        case "triangle":
            u, v = coords[..., 0], coords[..., 1]
            return np.stack((1.0 - u - v, u, v), axis=-1)
        case "quadrilateral":
            u, v = coords[..., 0], coords[..., 1]
            return np.stack(
                ((1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v), axis=-1
            )
        case "tetrahedron":
            u, v, w = coords[..., 0], coords[..., 1], coords[..., 2]
            return np.stack((1.0 - u - v - w, u, v, w), axis=-1)
        case "hexahedron":
            u, v, w = coords[..., 0], coords[..., 1], coords[..., 2]
            return np.stack(
                (
                    (1.0 - u) * (1.0 - v) * (1.0 - w),
                    u * (1.0 - v) * (1.0 - w),
                    u * v * (1.0 - w),
                    (1.0 - u) * v * (1.0 - w),
                    (1.0 - u) * (1.0 - v) * w,
                    u * (1.0 - v) * w,
                    u * v * w,
                    (1.0 - u) * v * w,
                ),
                axis=-1,
            )
        case _:
            assert_never(cell_kind)


def _canonical_cell_subdivision(
    kind: ClipCellKind, sub: int, /
) -> tuple[int, int, np.ndarray]:
    match kind:
        case "triangle":
            return 2, 3, _subdivide_triangle(sub)
        case "quadrilateral":
            return 2, 4, _subdivide_quadrilateral(sub)
        case "tetrahedron":
            return 3, 4, _subdivide_tetrahedron(sub)
        case "hexahedron":
            return 3, 8, _subdivide_hexahedron(sub)
        case _:
            assert_never(kind)


def _evaluate_cell_sub_phi(
    kind: ClipCellKind,
    weights: np.ndarray,
    sub_phys: np.ndarray,
    phi: ArrayLike | Callable[[np.ndarray], np.ndarray],
    dim: int,
    n_verts: int,
    /,
) -> np.ndarray:
    if callable(phi):
        flat_phi = np.asarray(phi(sub_phys.reshape((-1, dim))), dtype=np.float64)
        expected_count = sub_phys.shape[0] * (dim + 1)
        if flat_phi.shape != (expected_count,):
            raise ValueError(
                f"Callable level-set phi must return shape ({expected_count},), "
                f"got {flat_phi.shape}."
            )
        return flat_phi.reshape((sub_phys.shape[0], dim + 1))
    phi_arr = np.asarray(phi, dtype=np.float64)
    if phi_arr.shape != (n_verts,) or not np.all(np.isfinite(phi_arr)):
        raise ValueError(
            f"Cell kind {kind!r} requires finite vertex phi of shape ({n_verts},)."
        )
    return weights @ phi_arr


def _aggregate_clip_fragments(
    sub_ref: np.ndarray,
    sub_phys: np.ndarray,
    sub_phi: np.ndarray,
    dim: int,
    tol: float,
    /,
) -> SimplexClipFragment | None:
    if sub_ref.shape[0] > 0:
        from .._meshcore._wave2_meshing import clip_simplices_batch

        native = clip_simplices_batch(dim, sub_ref, sub_phys, sub_phi, tol)
        if native is not None and np.all(native.item_status == 0):
            vol_parts_n: list[np.ndarray] = []
            surf_parts_n: list[np.ndarray] = []
            normal_parts_n: list[np.ndarray] = []
            total_volume_n = 0.0
            total_area_n = 0.0
            all_inside_n = True
            for idx in range(sub_ref.shape[0]):
                vc = int(native.vol_counts[idx])
                if vc == 0:
                    all_inside_n = False
                    continue
                all_inside_n = all_inside_n and bool(native.fully_inside[idx])
                vol_parts_n.append(native.vol_simplices[idx, :vc])
                total_volume_n += float(native.volumes[idx])
                sc = int(native.surf_counts[idx])
                if sc > 0:
                    surf_parts_n.append(native.surf_simplices[idx, :sc])
                    normal_parts_n.append(native.surf_normals[idx, :sc])
                    total_area_n += float(native.surface_areas[idx])
            if not vol_parts_n:
                return None
            volume_simplices_n = np.concatenate(vol_parts_n, axis=0)
            if surf_parts_n:
                surface_simplices_n = np.concatenate(surf_parts_n, axis=0)
                surface_normals_n = np.concatenate(normal_parts_n, axis=0)
            else:
                surface_simplices_n = np.empty((0, dim, dim), dtype=np.float64)
                surface_normals_n = np.empty((0, dim), dtype=np.float64)
            return SimplexClipFragment(
                volume_simplices=volume_simplices_n,
                surface_simplices=surface_simplices_n,
                surface_normals=surface_normals_n,
                volume=total_volume_n,
                surface_area=total_area_n,
                fully_inside=all_inside_n,
            )

    clip_fn = clip_simplex_2d if dim == 2 else clip_simplex_3d
    vol_parts: list[np.ndarray] = []
    surf_parts: list[np.ndarray] = []
    normal_parts: list[np.ndarray] = []
    total_volume = 0.0
    total_area = 0.0
    all_fully_inside = True
    for idx in range(sub_ref.shape[0]):
        frag = clip_fn(sub_ref[idx], sub_phys[idx], sub_phi[idx], predicate_tolerance=tol)
        if frag is None:
            all_fully_inside = False
            continue
        all_fully_inside = all_fully_inside and frag.fully_inside
        vol_parts.append(frag.volume_simplices)
        total_volume += frag.volume
        if frag.surface_simplices.shape[0] > 0:
            surf_parts.append(frag.surface_simplices)
            normal_parts.append(frag.surface_normals)
            total_area += frag.surface_area

    if not vol_parts:
        return None
    volume_simplices = np.concatenate(vol_parts, axis=0)
    if surf_parts:
        surface_simplices = np.concatenate(surf_parts, axis=0)
        surface_normals = np.concatenate(normal_parts, axis=0)
    else:
        surface_simplices = np.empty((0, dim, dim), dtype=np.float64)
        surface_normals = np.empty((0, dim), dtype=np.float64)
    return SimplexClipFragment(
        volume_simplices=volume_simplices,
        surface_simplices=surface_simplices,
        surface_normals=surface_normals,
        volume=total_volume,
        surface_area=total_area,
        fully_inside=all_fully_inside,
    )


def clip_cell_simplices(
    cell_kind: ClipCellKind,
    ref_verts: ArrayLike,
    phys_verts: ArrayLike,
    phi: ArrayLike | Callable[[np.ndarray], np.ndarray],
    /,
    *,
    subdivision: int = 1,
    predicate_tolerance: float = 1e-12,
) -> SimplexClipFragment | None:
    """Subdivide a P1/Q1 2D or 3D cell into simplices, clip onto ``phi > 0``, and aggregate."""
    kind = parse(cell_kind, ClipCellKind, "cell_kind")
    sub = positive_integer(subdivision, "subdivision")
    tol = _validate_tolerance(predicate_tolerance)
    dim, n_verts, canonical = _canonical_cell_subdivision(kind, sub)

    ref = np.asarray(ref_verts, dtype=np.float64)
    phys = np.asarray(phys_verts, dtype=np.float64)
    if ref.shape != (n_verts, dim) or phys.shape != (n_verts, dim):
        raise ValueError(
            f"Cell kind {kind!r} requires ref_verts and phys_verts of shape "
            f"({n_verts}, {dim})."
        )
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(phys))):
        raise ValueError("Cell vertices must be finite.")

    weights = _shape_weights(kind, canonical)
    sub_ref = weights @ ref
    sub_phys = weights @ phys
    sub_phi = _evaluate_cell_sub_phi(kind, weights, sub_phys, phi, dim, n_verts)
    return _aggregate_clip_fragments(sub_ref, sub_phys, sub_phi, dim, tol)


__all__ = [
    "ClipCellKind",
    "SimplexClipFragment",
    "clip_cell_simplices",
    "clip_simplex_2d",
    "clip_simplex_3d",
    "freudenthal_subsimplices",
]
