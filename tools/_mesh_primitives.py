#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Pure-NumPy icosphere mesh generator for benchmark scripts."""

from __future__ import annotations

import math

import numpy as np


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
    if translation is not None:
        shift = np.asarray(translation, dtype=np.float64)
        if shift.shape != (3,) or not bool(np.all(np.isfinite(shift))):
            raise ValueError("translation must be a finite 3-tuple.")
        vertices = vertices + shift
    faces = np.asarray(faces_list, dtype=np.int64)
    return vertices, faces


__all__ = ["icosphere_mesh"]
