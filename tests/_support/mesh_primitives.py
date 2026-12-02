#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


_BOX_UNIT_VERTICES = np.array(
    [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)

_BOX_FACES = np.array(
    [
        [0, 3, 2],
        [0, 2, 1],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int64,
)

_PHI = (1.0 + math.sqrt(5.0)) / 2.0

_ICOSAHEDRON_VERTICES = np.array(
    [
        [-1.0, _PHI, 0.0],
        [1.0, _PHI, 0.0],
        [-1.0, -_PHI, 0.0],
        [1.0, -_PHI, 0.0],
        [0.0, -1.0, _PHI],
        [0.0, 1.0, _PHI],
        [0.0, -1.0, -_PHI],
        [0.0, 1.0, -_PHI],
        [_PHI, 0.0, -1.0],
        [_PHI, 0.0, 1.0],
        [-_PHI, 0.0, -1.0],
        [-_PHI, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_ICOSAHEDRON_FACES = np.array(
    [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ],
    dtype=np.int64,
)


def _apply_translation(
    vertices: np.ndarray,
    translation: tuple[float, float, float] | None,
) -> np.ndarray:
    if translation is None:
        return vertices
    shift = np.asarray(translation, dtype=np.float64)
    if shift.shape != (3,) or not bool(np.all(np.isfinite(shift))):
        raise ValueError("translation must be a finite 3-tuple.")
    return vertices + shift


def box_mesh(
    extents: tuple[float, float, float] = (1.0, 1.0, 1.0),
    /,
    *,
    translation: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an outward-oriented closed box triangle mesh centered at the origin."""
    scale = np.asarray(extents, dtype=np.float64)
    if (
        scale.shape != (3,)
        or not bool(np.all(np.isfinite(scale)))
        or bool(np.any(scale <= 0.0))
    ):
        raise ValueError("extents must be a finite strictly positive 3-tuple.")
    vertices = _apply_translation(_BOX_UNIT_VERTICES * scale, translation)
    return vertices, _BOX_FACES.copy()


def icosphere_mesh(
    subdivisions: int = 3,
    /,
    *,
    radius: float = 1.0,
    translation: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an outward-oriented geodesic sphere mesh via midpoint subdivision."""
    if subdivisions < 0:
        raise ValueError("subdivisions must be nonnegative.")
    radius_value = float(radius)
    if not math.isfinite(radius_value) or radius_value <= 0.0:
        raise ValueError("radius must be finite and strictly positive.")

    unit = _ICOSAHEDRON_VERTICES / np.linalg.norm(
        _ICOSAHEDRON_VERTICES, axis=-1, keepdims=True
    )
    vertices_list: list[np.ndarray] = [row.copy() for row in unit]
    faces_list: list[tuple[int, int, int]] = [
        (int(face[0]), int(face[1]), int(face[2])) for face in _ICOSAHEDRON_FACES
    ]

    for _ in range(subdivisions):
        midpoint_cache: dict[tuple[int, int], int] = {}
        next_faces: list[tuple[int, int, int]] = []

        def midpoint_index(first: int, second: int) -> int:
            edge = (first, second) if first < second else (second, first)
            cached = midpoint_cache.get(edge)
            if cached is not None:
                return cached
            mid = 0.5 * (vertices_list[first] + vertices_list[second])
            mid = mid / float(np.linalg.norm(mid))
            index = len(vertices_list)
            vertices_list.append(mid)
            midpoint_cache[edge] = index
            return index

        for a, b, c in faces_list:
            ab = midpoint_index(a, b)
            bc = midpoint_index(b, c)
            ca = midpoint_index(c, a)
            next_faces.append((a, ab, ca))
            next_faces.append((b, bc, ab))
            next_faces.append((c, ca, bc))
            next_faces.append((ab, bc, ca))
        faces_list = next_faces

    vertices = np.asarray(vertices_list, dtype=np.float64) * radius_value
    vertices = _apply_translation(vertices, translation)
    faces = np.asarray(faces_list, dtype=np.int64)
    return vertices, faces


def surface_area(vertices: np.ndarray, faces: np.ndarray, /) -> float:
    """Compute total triangle surface area."""
    coords = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    v0 = coords[triangles[:, 0]]
    v1 = coords[triangles[:, 1]]
    v2 = coords[triangles[:, 2]]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)))


def signed_volume(vertices: np.ndarray, faces: np.ndarray, /) -> float:
    """Compute signed enclosed volume of a closed oriented triangle surface."""
    coords = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    v0 = coords[triangles[:, 0]]
    v1 = coords[triangles[:, 1]]
    v2 = coords[triangles[:, 2]]
    return float(np.sum(v0 * np.cross(v1, v2)) / 6.0)


def write_ascii_stl(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    /,
    *,
    name: str = "mesh",
) -> Path:
    """Write a triangle mesh to an ASCII STL file without package interchange helpers."""
    coords = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3).")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3).")
    v0 = coords[triangles[:, 0]]
    v1 = coords[triangles[:, 1]]
    v2 = coords[triangles[:, 2]]
    raw_normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(raw_normals, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normals = np.where(norms > 0.0, raw_normals / safe_norms, 0.0)
    lines = [f"solid {name}"]
    for index in range(triangles.shape[0]):
        nx = float(normals[index, 0])
        ny = float(normals[index, 1])
        nz = float(normals[index, 2])
        lines.append(f"  facet normal {nx:.17g} {ny:.17g} {nz:.17g}")
        lines.append("    outer loop")
        for corner in (v0, v1, v2):
            cx = float(corner[index, 0])
            cy = float(corner[index, 1])
            cz = float(corner[index, 2])
            lines.append(f"      vertex {cx:.17g} {cy:.17g} {cz:.17g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    destination = Path(path)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


__all__ = [
    "box_mesh",
    "icosphere_mesh",
    "signed_volume",
    "surface_area",
    "write_ascii_stl",
]
