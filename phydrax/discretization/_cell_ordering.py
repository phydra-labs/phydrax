#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from ..typing import parse


CellOrderingKind: TypeAlias = Literal[
    "interval",
    "triangle",
    "quadrilateral",
    "tetrahedron",
    "hexahedron",
    "prism",
    "pyramid",
]

_QUALIFIED_ORDERING_KINDS: dict[str, CellOrderingKind] = {
    "simplex:1": "interval",
    "simplex:2": "triangle",
    "simplex:3": "tetrahedron",
    "tensor:1": "interval",
    "tensor:2": "quadrilateral",
    "tensor:3": "hexahedron",
}

SERENDIPITY_CELL_TYPES: frozenset[str] = frozenset(
    {
        "quad8",
        "hexahedron20",
        "wedge15",
        "pyramid13",
    }
)


def is_serendipity_cell_type(cell_type: str, /) -> bool:
    """Return True iff ``cell_type`` names a serendipity reference cell."""
    return str(cell_type) in SERENDIPITY_CELL_TYPES


def _normalize_cell_kind(cell_kind: str, /) -> CellOrderingKind:
    if not isinstance(cell_kind, str):
        raise TypeError("cell_kind must be a string.")
    resolved = _QUALIFIED_ORDERING_KINDS.get(cell_kind, cell_kind)
    return parse(resolved, CellOrderingKind, "cell_kind")


def _validate_order(order: int, /) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise TypeError("Polynomial order must be an integer.")
    value = int(order)
    if value < 1:
        raise ValueError("Polynomial order must be at least 1.")
    return value


def _simplex_triangle_barycentric(order: int, /) -> list[tuple[int, int, int]]:
    """Recursive VTK/Gmsh barycentric lattice ordering for a triangle of degree ``order``."""
    if order == 0:
        return [(0, 0, 0)]
    nodes: list[tuple[int, int, int]] = [(order, 0, 0), (0, order, 0), (0, 0, order)]
    for i in range(1, order):
        nodes.append((order - i, i, 0))
    for i in range(1, order):
        nodes.append((0, order - i, i))
    for i in range(1, order):
        nodes.append((i, 0, order - i))
    if order >= 3:
        for b0, b1, b2 in _simplex_triangle_barycentric(order - 3):
            nodes.append((b0 + 1, b1 + 1, b2 + 1))
    return nodes


def _triangle_face_interior(
    order: int,
    corners: tuple[int, int, int],
    arity: int,
    /,
) -> list[tuple[int, ...]]:
    if order < 3:
        return []
    a, b, c = corners
    result: list[tuple[int, ...]] = []
    for t0, t1, t2 in _simplex_triangle_barycentric(order - 3):
        entry = [0] * arity
        entry[a] = t0 + 1
        entry[b] = t1 + 1
        entry[c] = t2 + 1
        result.append(tuple(entry))
    return result


def _vtk_tetra_barycentric(order: int, /) -> list[tuple[int, int, int, int]]:
    """Recursive VTK ``vtkLagrangeTetra`` barycentric lattice ordering."""
    if order == 0:
        return [(0, 0, 0, 0)]
    nodes: list[tuple[int, int, int, int]] = [
        (order, 0, 0, 0),
        (0, order, 0, 0),
        (0, 0, order, 0),
        (0, 0, 0, order),
    ]
    vtk_edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    for first, second in vtk_edges:
        for i in range(1, order):
            entry = [0, 0, 0, 0]
            entry[first] = order - i
            entry[second] = i
            nodes.append((entry[0], entry[1], entry[2], entry[3]))
    if order >= 3:
        vtk_faces = ((0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1))
        for face in vtk_faces:
            for item in _triangle_face_interior(order, face, 4):
                nodes.append((item[0], item[1], item[2], item[3]))
    if order >= 4:
        for b0, b1, b2, b3 in _vtk_tetra_barycentric(order - 4):
            nodes.append((b0 + 1, b1 + 1, b2 + 1, b3 + 1))
    return nodes


def _gmsh_tetra_barycentric(order: int, /) -> list[tuple[int, int, int, int]]:
    """Recursive Gmsh MSH 4.1 tetrahedral barycentric lattice ordering."""
    if order == 0:
        return [(0, 0, 0, 0)]
    nodes: list[tuple[int, int, int, int]] = [
        (order, 0, 0, 0),
        (0, order, 0, 0),
        (0, 0, order, 0),
        (0, 0, 0, order),
    ]
    gmsh_edges = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
    for first, second in gmsh_edges:
        for i in range(1, order):
            entry = [0, 0, 0, 0]
            entry[first] = order - i
            entry[second] = i
            nodes.append((entry[0], entry[1], entry[2], entry[3]))
    if order >= 3:
        gmsh_faces = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
        for face in gmsh_faces:
            for item in _triangle_face_interior(order, face, 4):
                nodes.append((item[0], item[1], item[2], item[3]))
    if order >= 4:
        for b0, b1, b2, b3 in _gmsh_tetra_barycentric(order - 4):
            nodes.append((b0 + 1, b1 + 1, b2 + 1, b3 + 1))
    return nodes


def _vtk_interval_nodes(order: int, /) -> np.ndarray:
    coords: list[tuple[float]] = [(0.0,), (1.0,)]
    for i in range(1, order):
        coords.append((i / order,))
    return np.asarray(coords, dtype=np.float64)


def _vtk_triangle_nodes(order: int, /) -> np.ndarray:
    lattice = _simplex_triangle_barycentric(order)
    return np.asarray(
        [(b1 / order, b2 / order) for _, b1, b2 in lattice], dtype=np.float64
    )


def _vtk_quad_nodes(order: int, /) -> np.ndarray:
    nodes: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for i in range(1, order):
        nodes.append((i / order, 0.0))
    for j in range(1, order):
        nodes.append((1.0, j / order))
    for i in range(1, order):
        nodes.append((i / order, 1.0))
    for j in range(1, order):
        nodes.append((0.0, j / order))
    for j in range(1, order):
        for i in range(1, order):
            nodes.append((i / order, j / order))
    return np.asarray(nodes, dtype=np.float64)


def _vtk_tetra_nodes(order: int, /) -> np.ndarray:
    lattice = _vtk_tetra_barycentric(order)
    return np.asarray(
        [(b1 / order, b2 / order, b3 / order) for _, b1, b2, b3 in lattice],
        dtype=np.float64,
    )


def _vtk_hex_nodes(order: int, /) -> np.ndarray:
    corners: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    )
    nodes: list[tuple[float, float, float]] = list(corners)
    vtk_edges = (
        (0, 1),
        (1, 2),
        (3, 2),
        (0, 3),
        (4, 5),
        (5, 6),
        (7, 6),
        (4, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    for first, second in vtk_edges:
        for step in range(1, order):
            nodes.append(_lerp3(corners[first], corners[second], step / order))
    # VTK Lagrange hex faces: x=0, x=1, y=0, y=1, z=0, z=1 (inner axis fastest).
    face_frames = (
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    )
    for origin, du, dv in face_frames:
        for b in range(1, order):
            fb = b / order
            for a in range(1, order):
                fa = a / order
                nodes.append(
                    (
                        origin[0] + fa * du[0] + fb * dv[0],
                        origin[1] + fa * du[1] + fb * dv[1],
                        origin[2] + fa * du[2] + fb * dv[2],
                    )
                )
    for k in range(1, order):
        for j in range(1, order):
            for i in range(1, order):
                nodes.append((i / order, j / order, k / order))
    return np.asarray(nodes, dtype=np.float64)


def _vtk_prism_nodes(order: int, /) -> np.ndarray:
    corners: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
    )
    nodes: list[tuple[float, float, float]] = list(corners)
    vtk_edges = (
        (0, 1),
        (1, 2),
        (2, 0),
        (3, 4),
        (4, 5),
        (5, 3),
        (0, 3),
        (1, 4),
        (2, 5),
    )
    for first, second in vtk_edges:
        for step in range(1, order):
            nodes.append(_lerp3(corners[first], corners[second], step / order))
    tri_interior = _simplex_triangle_barycentric(order - 3) if order >= 3 else []
    for z in (0.0, 1.0):
        for _, t1, t2 in tri_interior:
            nodes.append(((t1 + 1) / order, (t2 + 1) / order, z))
    for first, second in ((0, 1), (1, 2), (2, 0)):
        c0, c1 = corners[first], corners[second]
        for k in range(1, order):
            fz = k / order
            for i in range(1, order):
                base = _lerp3(c0, c1, i / order)
                nodes.append((base[0], base[1], fz))
    for k in range(1, order):
        for _, t1, t2 in tri_interior:
            nodes.append(((t1 + 1) / order, (t2 + 1) / order, k / order))
    return np.asarray(nodes, dtype=np.float64)


def _pyramid_vertex_coords() -> tuple[tuple[float, float, float], ...]:
    return (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
    )


def _lerp3(
    start: tuple[float, float, float],
    stop: tuple[float, float, float],
    fraction: float,
    /,
) -> tuple[float, float, float]:
    one_minus = 1.0 - fraction
    return (
        one_minus * start[0] + fraction * stop[0],
        one_minus * start[1] + fraction * stop[1],
        one_minus * start[2] + fraction * stop[2],
    )


def _vtk_pyramid_nodes(order: int, /) -> np.ndarray:
    vertices = _pyramid_vertex_coords()
    nodes: list[tuple[float, float, float]] = list(vertices)
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4))
    for first, second in edges:
        for i in range(1, order):
            nodes.append(_lerp3(vertices[first], vertices[second], i / order))
    for j in range(1, order):
        for i in range(1, order):
            nodes.append((i / order, j / order, 0.0))
    if order >= 3:
        tri_interior = _simplex_triangle_barycentric(order - 3)
        side_faces = ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
        for a, b, c in side_faces:
            va, vb, vc = vertices[a], vertices[b], vertices[c]
            for t0, t1, t2 in tri_interior:
                w0, w1, w2 = (t0 + 1) / order, (t1 + 1) / order, (t2 + 1) / order
                nodes.append(
                    (
                        w0 * va[0] + w1 * vb[0] + w2 * vc[0],
                        w0 * va[1] + w1 * vb[1] + w2 * vc[1],
                        w0 * va[2] + w1 * vb[2] + w2 * vc[2],
                    )
                )
        for layer in range(1, order - 1):
            z = layer / order
            cross_degree = order - layer
            scale = 1.0 - z
            for j in range(1, cross_degree):
                for i in range(1, cross_degree):
                    nodes.append(
                        (
                            scale * (i / cross_degree) + 0.5 * z,
                            scale * (j / cross_degree) + 0.5 * z,
                            z,
                        )
                    )
    return np.asarray(nodes, dtype=np.float64)


def vtk_lagrange_reference_nodes(cell_kind: str, order: int, /) -> np.ndarray:
    """Return exact equispaced VTK ``VTK_LAGRANGE_*`` reference nodes for any order >= 1."""
    kind = _normalize_cell_kind(cell_kind)
    degree = _validate_order(order)
    match kind:
        case "interval":
            return _vtk_interval_nodes(degree)
        case "triangle":
            return _vtk_triangle_nodes(degree)
        case "quadrilateral":
            return _vtk_quad_nodes(degree)
        case "tetrahedron":
            return _vtk_tetra_nodes(degree)
        case "hexahedron":
            return _vtk_hex_nodes(degree)
        case "prism":
            return _vtk_prism_nodes(degree)
        case "pyramid":
            return _vtk_pyramid_nodes(degree)
        case _:
            assert_never(kind)


def _gmsh_quad_lattice(
    order: int, /, *, serendipity: bool = False
) -> list[tuple[int, int]]:
    if order == 0:
        return [(0, 0)]
    nodes: list[tuple[int, int]] = [(0, 0), (order, 0), (order, order), (0, order)]
    for i in range(1, order):
        nodes.append((i, 0))
    for j in range(1, order):
        nodes.append((order, j))
    for i in range(1, order):
        nodes.append((order - i, order))
    for j in range(1, order):
        nodes.append((0, order - j))
    if not serendipity and order >= 2:
        for i, j in _gmsh_quad_lattice(order - 2, serendipity=False):
            nodes.append((i + 1, j + 1))
    return nodes


def _gmsh_hex_lattice(
    order: int, /, *, serendipity: bool = False
) -> list[tuple[int, int, int]]:
    if order == 0:
        return [(0, 0, 0)]
    corners = (
        (0, 0, 0),
        (order, 0, 0),
        (order, order, 0),
        (0, order, 0),
        (0, 0, order),
        (order, 0, order),
        (order, order, order),
        (0, order, order),
    )
    nodes: list[tuple[int, int, int]] = list(corners)
    gmsh_edges = (
        (0, 1),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 7),
        (5, 6),
        (6, 7),
    )
    for first, second in gmsh_edges:
        a, b = corners[first], corners[second]
        for step in range(1, order):
            nodes.append(
                (
                    (a[0] * (order - step) + b[0] * step) // order,
                    (a[1] * (order - step) + b[1] * step) // order,
                    (a[2] * (order - step) + b[2] * step) // order,
                )
            )
    if not serendipity and order >= 2:
        quad_inner = _gmsh_quad_lattice(order - 2, serendipity=False)
        gmsh_faces = (
            (0, 3, 2, 1),
            (0, 1, 5, 4),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (4, 5, 6, 7),
        )
        for v0, v1, _v2, v3 in gmsh_faces:
            c0, c1, c3 = corners[v0], corners[v1], corners[v3]
            du = (
                (c1[0] - c0[0]) // order,
                (c1[1] - c0[1]) // order,
                (c1[2] - c0[2]) // order,
            )
            dv = (
                (c3[0] - c0[0]) // order,
                (c3[1] - c0[1]) // order,
                (c3[2] - c0[2]) // order,
            )
            for u, v in quad_inner:
                su, sv = u + 1, v + 1
                nodes.append(
                    (
                        c0[0] + su * du[0] + sv * dv[0],
                        c0[1] + su * du[1] + sv * dv[1],
                        c0[2] + su * du[2] + sv * dv[2],
                    )
                )
        for i, j, k in _gmsh_hex_lattice(order - 2, serendipity=False):
            nodes.append((i + 1, j + 1, k + 1))
    return nodes


def _gmsh_prism_nodes(order: int, /, *, serendipity: bool = False) -> np.ndarray:
    vertices = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
    )
    nodes: list[tuple[float, float, float]] = list(vertices)
    gmsh_edges = (
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 4),
        (2, 5),
        (3, 4),
        (3, 5),
        (4, 5),
    )
    for first, second in gmsh_edges:
        for i in range(1, order):
            nodes.append(_lerp3(vertices[first], vertices[second], i / order))
    if not serendipity and order >= 2:
        if order >= 3:
            tri_inner = _simplex_triangle_barycentric(order - 3)
            for a, b, c in ((0, 2, 1), (3, 4, 5)):
                va, vb, vc = vertices[a], vertices[b], vertices[c]
                for t0, t1, t2 in tri_inner:
                    w0, w1, w2 = (t0 + 1) / order, (t1 + 1) / order, (t2 + 1) / order
                    nodes.append(
                        (
                            w0 * va[0] + w1 * vb[0] + w2 * vc[0],
                            w0 * va[1] + w1 * vb[1] + w2 * vc[1],
                            w0 * va[2] + w1 * vb[2] + w2 * vc[2],
                        )
                    )
        quad_inner = _gmsh_quad_lattice(order - 2, serendipity=False)
        for v0, v1, _v2, v3 in ((0, 1, 4, 3), (0, 3, 5, 2), (1, 2, 5, 4)):
            c0, c1, c3 = vertices[v0], vertices[v1], vertices[v3]
            du = (c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2])
            dv = (c3[0] - c0[0], c3[1] - c0[1], c3[2] - c0[2])
            for u, v in quad_inner:
                fu, fv = (u + 1) / order, (v + 1) / order
                nodes.append(
                    (
                        c0[0] + fu * du[0] + fv * dv[0],
                        c0[1] + fu * du[1] + fv * dv[1],
                        c0[2] + fu * du[2] + fv * dv[2],
                    )
                )
        if order >= 3:
            tri_inner = _simplex_triangle_barycentric(order - 3)
            for k in range(1, order):
                for _, t1, t2 in tri_inner:
                    nodes.append(((t1 + 1) / order, (t2 + 1) / order, k / order))
    return np.asarray(nodes, dtype=np.float64)


def _gmsh_pyramid_nodes(order: int, /, *, serendipity: bool = False) -> np.ndarray:
    vertices = _pyramid_vertex_coords()
    nodes: list[tuple[float, float, float]] = list(vertices)
    gmsh_edges = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3), (2, 4), (3, 4))
    for first, second in gmsh_edges:
        for i in range(1, order):
            nodes.append(_lerp3(vertices[first], vertices[second], i / order))
    if not serendipity and order >= 2:
        quad_inner = _gmsh_quad_lattice(order - 2, serendipity=False)
        c0, c1, c3 = vertices[0], vertices[3], vertices[1]
        du = (c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2])
        dv = (c3[0] - c0[0], c3[1] - c0[1], c3[2] - c0[2])
        for u, v in quad_inner:
            fu, fv = (u + 1) / order, (v + 1) / order
            nodes.append(
                (
                    c0[0] + fu * du[0] + fv * dv[0],
                    c0[1] + fu * du[1] + fv * dv[1],
                    c0[2] + fu * du[2] + fv * dv[2],
                )
            )
        if order >= 3:
            tri_inner = _simplex_triangle_barycentric(order - 3)
            for a, b, c in ((0, 1, 4), (0, 4, 3), (1, 2, 4), (2, 3, 4)):
                va, vb, vc = vertices[a], vertices[b], vertices[c]
                for t0, t1, t2 in tri_inner:
                    w0, w1, w2 = (t0 + 1) / order, (t1 + 1) / order, (t2 + 1) / order
                    nodes.append(
                        (
                            w0 * va[0] + w1 * vb[0] + w2 * vc[0],
                            w0 * va[1] + w1 * vb[1] + w2 * vc[1],
                            w0 * va[2] + w1 * vb[2] + w2 * vc[2],
                        )
                    )
            for layer in range(1, order - 1):
                z = layer / order
                cross_degree = order - layer
                scale = 1.0 - z
                for j in range(1, cross_degree):
                    for i in range(1, cross_degree):
                        nodes.append(
                            (
                                scale * (i / cross_degree) + 0.5 * z,
                                scale * (j / cross_degree) + 0.5 * z,
                                z,
                            )
                        )
    return np.asarray(nodes, dtype=np.float64)


def gmsh_reference_nodes(
    cell_kind: str, order: int, /, *, serendipity: bool = False
) -> np.ndarray:
    """Return exact equispaced Gmsh MSH 4.1 reference nodes for any order >= 1."""
    if not isinstance(serendipity, bool):
        raise TypeError("serendipity must be a boolean.")
    kind = _normalize_cell_kind(cell_kind)
    degree = _validate_order(order)
    if serendipity and kind in ("interval", "triangle", "tetrahedron"):
        raise ValueError(
            f"Serendipity node ordering is not defined for cell kind {kind!r}."
        )
    match kind:
        case "interval":
            return _vtk_interval_nodes(degree)
        case "triangle":
            return _vtk_triangle_nodes(degree)
        case "quadrilateral":
            lattice = _gmsh_quad_lattice(degree, serendipity=serendipity)
            return np.asarray(
                [(i / degree, j / degree) for i, j in lattice], dtype=np.float64
            )
        case "tetrahedron":
            lattice_tet = _gmsh_tetra_barycentric(degree)
            return np.asarray(
                [
                    (b1 / degree, b2 / degree, b3 / degree)
                    for _, b1, b2, b3 in lattice_tet
                ],
                dtype=np.float64,
            )
        case "hexahedron":
            lattice_hex = _gmsh_hex_lattice(degree, serendipity=serendipity)
            return np.asarray(
                [(i / degree, j / degree, k / degree) for i, j, k in lattice_hex],
                dtype=np.float64,
            )
        case "prism":
            return _gmsh_prism_nodes(degree, serendipity=serendipity)
        case "pyramid":
            return _gmsh_pyramid_nodes(degree, serendipity=serendipity)
        case _:
            assert_never(kind)


def _as_coord_tuple(array: np.ndarray, /) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in array)


MESHIO_CELL_TYPES: dict[str, tuple[str, int, int]] = {
    "line": ("interval", 1, 2),
    "line3": ("interval", 2, 2),
    "line4": ("interval", 3, 2),
    "line5": ("interval", 4, 2),
    "triangle": ("triangle", 1, 3),
    "triangle6": ("triangle", 2, 3),
    "triangle10": ("triangle", 3, 3),
    "triangle15": ("triangle", 4, 3),
    "quad": ("quadrilateral", 1, 4),
    "quad8": ("quadrilateral", 2, 4),
    "quad9": ("quadrilateral", 2, 4),
    "quad16": ("quadrilateral", 3, 4),
    "quad25": ("quadrilateral", 4, 4),
    "tetra": ("tetrahedron", 1, 4),
    "tetra10": ("tetrahedron", 2, 4),
    "tetra20": ("tetrahedron", 3, 4),
    "tetra35": ("tetrahedron", 4, 4),
    "hexahedron": ("hexahedron", 1, 8),
    "hexahedron20": ("hexahedron", 2, 8),
    "hexahedron27": ("hexahedron", 2, 8),
    "hexahedron64": ("hexahedron", 3, 8),
    "hexahedron125": ("hexahedron", 4, 8),
    "wedge": ("prism", 1, 6),
    "wedge15": ("prism", 2, 6),
    "wedge18": ("prism", 2, 6),
    "wedge40": ("prism", 3, 6),
    "pyramid": ("pyramid", 1, 5),
    "pyramid13": ("pyramid", 2, 5),
    "pyramid14": ("pyramid", 2, 5),
    "pyramid30": ("pyramid", 3, 5),
}


_MESHIO_REFERENCE_NODES: dict[str, tuple[tuple[float, ...], ...]] = {
    "line": ((0.0,), (1.0,)),
    "line3": ((0.0,), (1.0,), (0.5,)),
    "line4": _as_coord_tuple(_vtk_interval_nodes(3)),
    "line5": _as_coord_tuple(_vtk_interval_nodes(4)),
    "triangle": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    "triangle6": (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (0.5, 0.5),
        (0.0, 0.5),
    ),
    "triangle10": _as_coord_tuple(_vtk_triangle_nodes(3)),
    "triangle15": _as_coord_tuple(_vtk_triangle_nodes(4)),
    "quad": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    "quad8": (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
    ),
    "quad9": (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
        (0.5, 0.5),
    ),
    "quad16": _as_coord_tuple(_vtk_quad_nodes(3)),
    "quad25": _as_coord_tuple(_vtk_quad_nodes(4)),
    "tetra": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    "tetra10": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ),
    "tetra20": _as_coord_tuple(_vtk_tetra_nodes(3)),
    "tetra35": _as_coord_tuple(_vtk_tetra_nodes(4)),
    "hexahedron": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ),
    "hexahedron20": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
    ),
    "hexahedron27": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 0.5),
        (1.0, 0.5, 0.5),
        (0.5, 1.0, 0.5),
        (0.0, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    ),
    "hexahedron64": _as_coord_tuple(_vtk_hex_nodes(3)),
    "hexahedron125": _as_coord_tuple(_vtk_hex_nodes(4)),
    "wedge": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
    ),
    "wedge15": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 1.0),
        (0.5, 0.5, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
    ),
    "wedge18": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 1.0),
        (0.5, 0.5, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.5),
        (0.0, 0.5, 0.5),
    ),
    "wedge40": _as_coord_tuple(_vtk_prism_nodes(3)),
    "pyramid": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
    ),
    "pyramid13": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.25, 0.25, 0.5),
        (0.75, 0.25, 0.5),
        (0.75, 0.75, 0.5),
        (0.25, 0.75, 0.5),
    ),
    "pyramid14": (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.25, 0.25, 0.5),
        (0.75, 0.25, 0.5),
        (0.75, 0.75, 0.5),
        (0.25, 0.75, 0.5),
        (0.5, 0.5, 0.0),
    ),
    "pyramid30": _as_coord_tuple(_vtk_pyramid_nodes(3)),
}


def meshio_reference_nodes(cell_type: str, /) -> np.ndarray:
    value = str(cell_type)
    if value not in _MESHIO_REFERENCE_NODES:
        raise ValueError(f"Unsupported high-order mesh cell type {value!r}.")
    return np.asarray(_MESHIO_REFERENCE_NODES[value], dtype=np.float64)


def lagrange_node_permutation(
    source_nodes: ArrayLike, target_nodes: ArrayLike, /
) -> np.ndarray:
    """Match ``target_nodes`` to ``source_nodes`` within 2e-12 L-infinity tolerance."""
    source = np.asarray(source_nodes, dtype=np.float64)
    target = np.asarray(target_nodes, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape:
        raise ValueError("Imported and target geometry node counts differ.")
    permutation: list[int] = []
    used: set[int] = set()
    for point in target:
        matches = np.flatnonzero(np.max(np.abs(source - point), axis=1) <= 2.0e-12)
        if matches.size != 1:
            raise ValueError("High-order geometry node ordering is ambiguous.")
        index = int(matches[0])
        if index in used:
            raise ValueError("High-order geometry node ordering is ambiguous.")
        used.add(index)
        permutation.append(index)
    return np.asarray(permutation, dtype=np.int32)


def reference_node_permutation(cell_type: str, target_nodes: ArrayLike, /) -> np.ndarray:
    source = meshio_reference_nodes(cell_type)
    return lagrange_node_permutation(source, target_nodes)


__all__ = [
    "CellOrderingKind",
    "MESHIO_CELL_TYPES",
    "SERENDIPITY_CELL_TYPES",
    "gmsh_reference_nodes",
    "is_serendipity_cell_type",
    "lagrange_node_permutation",
    "meshio_reference_nodes",
    "reference_node_permutation",
    "vtk_lagrange_reference_nodes",
]
