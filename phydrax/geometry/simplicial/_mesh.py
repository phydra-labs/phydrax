#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final, TYPE_CHECKING
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array

from ..._fixed_order import cross3
from ..._polynomial._cubature import CubatureReference
from ..._strict import StrictModule
from ...discretization._cell_mesh import CellMesh
from ...discretization._support import DiscreteSupport
from ...typing import checked
from .._atlas import BoundaryAtlas, BoundaryMap
from .._cubature import AbstractCubatureMap, CubatureAtlas, CubatureMapEvaluation
from ._topology import TriangleTopology


_VALIDATION_BATCH_SIZE = 16384


if TYPE_CHECKING:
    from ._bvh import TriangleBVH


@final
class MeshQueryResult(StrictModule):
    """Closest-feature result preserving every leading point dimension."""

    closest_point: Array
    distance: Array
    face_index: Array
    normal: Array

    def __init__(
        self,
        *,
        closest_point: Array,
        distance: Array,
        face_index: Array,
        normal: Array,
    ) -> None:
        self.closest_point = jnp.asarray(closest_point, dtype=jnp.float64)
        self.distance = jnp.asarray(distance, dtype=jnp.float64)
        self.face_index = jnp.asarray(face_index, dtype=jnp.int32)
        self.normal = jnp.asarray(normal, dtype=jnp.float64)


@final
class TriangleMesh(StrictModule):
    """Immutable triangular surface embedding with validated connectivity."""

    vertices: Array
    faces: Array
    topology: TriangleTopology
    source_id: str = eqx.field(static=True)

    def __init__(
        self,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        source_id: str | None = None,
    ) -> None:
        vertices_host = np.asarray(vertices, dtype=np.float64)
        raw_faces = np.asarray(faces)
        if vertices_host.ndim != 2 or vertices_host.shape[1] != 3:
            raise ValueError("vertices must have shape (num_vertices, 3).")
        if raw_faces.ndim != 2 or raw_faces.shape[1] != 3:
            raise ValueError("faces must have shape (num_faces, 3).")
        if raw_faces.dtype.kind not in "iu":
            raise TypeError("faces must contain integer vertex indices.")
        if vertices_host.shape[0] == 0:
            raise ValueError("TriangleMesh requires at least one vertex.")
        if raw_faces.shape[0] == 0:
            raise ValueError("TriangleMesh requires at least one face.")
        # Keep validation temporary storage bounded without changing the
        # precedence of the original whole-mesh checks.
        for start in range(0, len(vertices_host), _VALIDATION_BATCH_SIZE):
            if not np.all(
                np.isfinite(vertices_host[start : start + _VALIDATION_BATCH_SIZE])
            ):
                raise ValueError("vertices must contain only finite values.")
        max_vertex = min(vertices_host.shape[0] - 1, int(np.iinfo(np.int32).max))
        for start in range(0, len(raw_faces), _VALIDATION_BATCH_SIZE):
            batch = raw_faces[start : start + _VALIDATION_BATCH_SIZE]
            if (batch.dtype.kind == "i" and np.any(batch < 0)) or np.any(
                batch > max_vertex
            ):
                raise ValueError("faces contain out-of-range vertex indices.")
        faces_host = raw_faces.astype(np.int32, copy=False)
        for start in range(0, len(faces_host), _VALIDATION_BATCH_SIZE):
            batch = faces_host[start : start + _VALIDATION_BATCH_SIZE]
            if np.any(
                (batch[:, 0] == batch[:, 1])
                | (batch[:, 1] == batch[:, 2])
                | (batch[:, 2] == batch[:, 0])
            ):
                raise ValueError("Every triangle must reference three distinct vertices.")
        for start in range(0, len(faces_host), _VALIDATION_BATCH_SIZE):
            triangles = vertices_host[faces_host[start : start + _VALIDATION_BATCH_SIZE]]
            doubled_area = np.linalg.norm(
                np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                ),
                axis=-1,
            )
            edge_scale_squared = np.max(
                np.sum(
                    np.stack(
                        (
                            triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 1],
                            triangles[:, 0] - triangles[:, 2],
                        ),
                        axis=1,
                    )
                    ** 2,
                    axis=-1,
                ),
                axis=1,
            )
            tolerance = np.finfo(np.float64).eps * edge_scale_squared * 64.0
            if np.any(doubled_area <= tolerance):
                raise ValueError("TriangleMesh contains a degenerate face.")
        if source_id is not None and not source_id:
            raise ValueError("source_id must be non-empty.")
        self.vertices = jnp.asarray(vertices_host, dtype=jnp.float64)
        self.faces = jnp.asarray(faces_host, dtype=jnp.int32)
        self.topology = TriangleTopology(self.faces, num_vertices=vertices_host.shape[0])
        self.source_id = source_id or f"triangle-mesh-{uuid4().hex}"

    @property
    def triangles(self) -> Array:
        return self.vertices[self.faces]

    def discrete_support(self, /) -> DiscreteSupport:
        """Return canonical topology bound to this immutable embedding."""
        return DiscreteSupport(
            self.topology.cell_complex_topology(),
            3,
            self.source_id,
        )

    def as_cell_mesh(self, /) -> CellMesh:
        """Return the shared computational realization of this surface mesh."""
        return CellMesh.from_triangles(
            self.vertices,
            self.faces,
            vertex_global_ids=jnp.arange(self.vertices.shape[0], dtype=jnp.int64),
            cell_global_ids=jnp.arange(self.faces.shape[0], dtype=jnp.int64),
        )

    @property
    def face_normals(self) -> Array:
        triangles = self.triangles
        normal = jnp.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        return normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)

    @property
    def face_areas(self) -> Array:
        triangles = self.triangles
        return 0.5 * jnp.linalg.norm(
            jnp.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            ),
            axis=-1,
        )

    @property
    def measure(self) -> Array:
        return jnp.sum(self.face_areas)

    @property
    def boundary_atlas(self) -> BoundaryAtlas:
        return BoundaryAtlas(
            _TriangleSurfaceMap(self.vertices, self.faces),
            source_entity_ids=jnp.arange(self.faces.shape[0], dtype=jnp.int32),
            source_id=self.source_id,
        )

    @property
    def cubature_atlas(self) -> CubatureAtlas:
        return CubatureAtlas(
            _TriangleCubatureMap(self.vertices, self.faces),
            source_entity_ids=jnp.arange(self.faces.shape[0], dtype=jnp.int32),
            source_id=self.source_id,
            physical_tags=tuple("face" for _ in range(self.faces.shape[0])),
        )

    def query_index(self) -> TriangleMeshQueryIndex:
        return TriangleMeshQueryIndex(self)


class _TriangleSurfaceMap(BoundaryMap):
    vertices: Array
    faces: Array

    def __init__(self, vertices: Array, faces: Array) -> None:
        self.vertices = vertices
        self.faces = faces

    @property
    def num_charts(self) -> int:
        return self.faces.shape[0]

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        triangles = self.vertices[self.faces[chart_indices]]
        first = reference[..., :1]
        second = reference[..., 1:2]
        return (
            triangles[..., 0, :]
            + first * (triangles[..., 1, :] - triangles[..., 0, :])
            + (1.0 - first) * second * (triangles[..., 2, :] - triangles[..., 0, :])
        )

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        triangles = self.vertices[self.faces[chart_indices]]
        doubled_area = jnp.linalg.norm(
            jnp.cross(
                triangles[..., 1, :] - triangles[..., 0, :],
                triangles[..., 2, :] - triangles[..., 0, :],
            ),
            axis=-1,
        )
        return doubled_area * (1.0 - reference[..., 0])


@final
class _TriangleCubatureMap(AbstractCubatureMap):
    vertices: Array
    faces: Array

    def __init__(self, vertices: Array, faces: Array) -> None:
        self.vertices = jnp.asarray(vertices, dtype=jnp.float64)
        self.faces = jnp.asarray(faces, dtype=jnp.int32)

    @property
    def num_charts(self) -> int:
        return self.faces.shape[0]

    @property
    def reference_domain(self) -> CubatureReference:
        return "triangle"

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        triangles = self.vertices[self.faces[chart_indices]]
        return (
            triangles[..., 0, :]
            + reference[..., :1] * (triangles[..., 1, :] - triangles[..., 0, :])
            + reference[..., 1:2] * (triangles[..., 2, :] - triangles[..., 0, :])
        )

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        triangles = self.vertices[self.faces[chart_indices]]
        doubled_area = jnp.linalg.norm(
            jnp.cross(
                triangles[..., 1, :] - triangles[..., 0, :],
                triangles[..., 2, :] - triangles[..., 0, :],
            ),
            axis=-1,
        )
        return jnp.broadcast_to(doubled_area, reference.shape[:-1])

    def reference_mask(self, chart_indices: Array, reference: Array, /) -> Array:
        del reference
        return jnp.ones(jnp.asarray(chart_indices).shape, dtype=jnp.bool_)

    def evaluate(
        self,
        chart_indices: Array,
        reference: Array,
        /,
    ) -> CubatureMapEvaluation:
        return super().evaluate(chart_indices, reference)


def _sum3(terms: Array, /) -> Array:
    return (terms[..., 0] + terms[..., 1]) + terms[..., 2]


def _closest_triangle_features(point: Array, triangles: Array) -> tuple[Array, Array]:
    """Closest points of `triangles` to `point` and their closest features.

    Features: 0 the face interior, 1/2/3 the edges (a,b) (b,c) (c,a), 4/5/6 the
    corners a/b/c; the first minimum in face/(a,b)/(b,c)/(c,a) order wins. The
    arithmetic follows the fixed schedule of `phydrax._fixed_order` (each
    stage's independent products cross one barrier together), so every
    execution mode and the native kernels round alike.
    """
    barrier = jax.lax.optimization_barrier
    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]
    ab = b - a
    ac = c - a
    bc = c - b
    ca = a - c
    normal = cross3(ab, ac)
    nn, aa, ax, xx, bb, cc = barrier(
        (normal * normal, ab * ab, ab * ac, ac * ac, bc * bc, ca * ca)
    )
    normal_norm_sq, d00, d01, d11 = _sum3(nn), _sum3(aa), _sum3(ax), _sum3(xx)
    point_row = point[None, :]
    point_cand = point[None, None, :]
    zero = jnp.asarray(0.0, dtype=triangles.dtype)
    one = jnp.asarray(1.0, dtype=triangles.dtype)
    inf_val = jnp.asarray(jnp.inf, dtype=triangles.dtype)
    offset_a = point_row - a
    on_normal, on_ab, on_bc, on_ca = barrier(
        (offset_a * normal, offset_a * ab, (point_row - b) * bc, (point_row - c) * ca)
    )
    height = _sum3(on_normal) / normal_norm_sq
    parameters = jnp.clip(
        jnp.stack(
            (
                _sum3(on_ab) / d00,
                _sum3(on_bc) / _sum3(bb),
                _sum3(on_ca) / _sum3(cc),
            ),
            axis=1,
        ),
        zero,
        one,
    )
    lifted, along_ab, along_bc, along_ca, d00d11, d01d01 = barrier(
        (
            height[:, None] * normal,
            parameters[:, 0, None] * ab,
            parameters[:, 1, None] * bc,
            parameters[:, 2, None] * ca,
            d00 * d11,
            d01 * d01,
        )
    )
    projection = point_row - lifted
    candidates = jnp.stack((projection, a + along_ab, b + along_bc, c + along_ca), axis=1)
    v2 = projection - a
    offsets = candidates - point_cand
    v2ab, v2ac, squares = barrier((v2 * ab, v2 * ac, offsets * offsets))
    d20, d21 = _sum3(v2ab), _sum3(v2ac)
    p1, p2, p3, p4 = barrier((d11 * d20, d01 * d21, d00 * d21, d01 * d20))
    denominator = d00d11 - d01d01
    second = (p1 - p2) / denominator
    third = (p3 - p4) / denominator
    first = one - second - third
    inside = (first >= zero) & (second >= zero) & (third >= zero)
    distance_sq = _sum3(squares)
    distance_sq = distance_sq.at[:, 0].set(jnp.where(inside, distance_sq[:, 0], inf_val))
    selected = jnp.argmin(distance_sq, axis=1)
    closest = jnp.take_along_axis(candidates, selected[:, None, None], axis=1)[:, 0]
    # A clamped edge parameter lands on the edge's start or end corner.
    edge_parameter = jnp.take_along_axis(
        parameters, jnp.maximum(selected - 1, 0)[:, None], axis=1
    )[:, 0]
    feature = jnp.where(
        selected == 0,
        jnp.asarray(0, dtype=selected.dtype),
        jnp.where(
            edge_parameter == zero,
            jnp.asarray(3, dtype=selected.dtype) + selected,
            jnp.where(
                edge_parameter == one,
                jnp.asarray(4, dtype=selected.dtype) + selected % 3,
                selected,
            ),
        ),
    ).astype(jnp.int32)
    return closest, feature


def _closest_points_on_triangles(point: Array, triangles: Array) -> Array:
    return _closest_triangle_features(point, triangles)[0]


@final
class TriangleMeshQueryIndex(StrictModule):
    """Canonical exact BVH query preparation for one immutable triangle mesh."""

    mesh: TriangleMesh
    bvh: TriangleBVH

    @checked
    def __init__(self, mesh: TriangleMesh) -> None:
        from ._bvh import TriangleBVH

        self.mesh = mesh
        self.bvh = TriangleBVH(mesh)

    def query(self, points: Array, /) -> MeshQueryResult:
        return self.bvh.query(points)


__all__ = [
    "MeshQueryResult",
    "TriangleMesh",
    "TriangleMeshQueryIndex",
]
