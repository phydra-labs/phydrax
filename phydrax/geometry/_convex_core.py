#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified Minkowski-rounded convex core geometry primitives and pure-JAX kernels.

Every convex core represents the Minkowski sum ``K ⊕ B(0, margin)`` of a core
primitive ``K`` in local coordinates and a closed ball of nonnegative radius
``margin``.  The seven primitive kinds cover spheres (``point`` with positive
margin), capsules (``segment`` with positive margin), boxes, ellipsoids,
cylinders, cones, and general closed convex polytopes with optional host-cooked
cubemap Gauss maps for constant-time hill-climbing support queries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from .._admissibility import safe_norm
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, positive_integer
from ..typing import (
    AnyDim,
    as_array,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Int32,
    parse,
    PRNGKey,
    Scalar,
    Scope,
    Size,
)
from ._atlas import BoundaryAtlas
from ._capabilities import GeometryCapability
from ._certificate import exact_signed_distance_certificate, FieldCertificate
from ._contracts import (
    AbstractGeometryKernel,
    ClosestPointResult,
    GeometryKind,
    GeometryMassProperties,
)
from ._sampling import RejectionSamplingPlan, SamplingResult
from .design._schema import DesignState


type ConvexCoreKind = Literal[
    "point",
    "segment",
    "box",
    "ellipsoid",
    "cylinder",
    "cone",
    "polytope",
]


class ConvexCoreKindCode(IntEnum):
    """Integer device encoding of ``ConvexCoreKind`` for packed heterogeneous batches."""

    POINT = 0
    SEGMENT = 1
    BOX = 2
    ELLIPSOID = 3
    CYLINDER = 4
    CONE = 5
    POLYTOPE = 6


class ConvexCoreDim(Dim, minimum=1):
    """Number of convex cores in a fixed-capacity packed batch."""


class ConvexVertexDim(Dim, minimum=0):
    """Number of vertices in a convex polytope or padded polytope vertex pool."""


class ConvexFaceDim(Dim, minimum=0):
    """Number of triangulated faces in a convex polytope or padded face pool."""


class ConvexEdgeDim(Dim, minimum=0):
    """Number of directed adjacency edges in a polytope CSR graph."""


class CubemapSampleDim(Dim, minimum=1):
    """Per-face grid subdivision of a cubemap Gauss map."""


class ContactFaceVertexDim(Dim, minimum=1):
    """Fixed vertex capacity of a contact face representation."""


_CONVEX_CORE_CAPABILITIES = frozenset(
    {
        GeometryCapability.REGION_QUERY,
        GeometryCapability.SIGNED_DISTANCE,
        GeometryCapability.BOUNDARY_NORMAL,
        GeometryCapability.CLOSEST_POINT,
        GeometryCapability.SUPPORT_MAP,
        GeometryCapability.MASS_PROPERTIES,
        GeometryCapability.INTERIOR_MEASURE,
    }
)


def convex_core_kind_code(kind: ConvexCoreKind, /) -> ConvexCoreKindCode:
    """Map a parsed ``ConvexCoreKind`` to its canonical device integer code."""
    match kind:
        case "point":
            return ConvexCoreKindCode.POINT
        case "segment":
            return ConvexCoreKindCode.SEGMENT
        case "box":
            return ConvexCoreKindCode.BOX
        case "ellipsoid":
            return ConvexCoreKindCode.ELLIPSOID
        case "cylinder":
            return ConvexCoreKindCode.CYLINDER
        case "cone":
            return ConvexCoreKindCode.CONE
        case "polytope":
            return ConvexCoreKindCode.POLYTOPE
        case _ as unreachable:
            assert_never(unreachable)


def convex_core_kind_from_code(code: ConvexCoreKindCode, /) -> ConvexCoreKind:
    """Map a ``ConvexCoreKindCode`` back to its canonical ``ConvexCoreKind``."""
    match code:
        case ConvexCoreKindCode.POINT:
            return "point"
        case ConvexCoreKindCode.SEGMENT:
            return "segment"
        case ConvexCoreKindCode.BOX:
            return "box"
        case ConvexCoreKindCode.ELLIPSOID:
            return "ellipsoid"
        case ConvexCoreKindCode.CYLINDER:
            return "cylinder"
        case ConvexCoreKindCode.CONE:
            return "cone"
        case ConvexCoreKindCode.POLYTOPE:
            return "polytope"
        case _ as unreachable:
            assert_never(unreachable)


def _is_traced(value: object, /) -> bool:
    return isinstance(value, jax.core.Tracer)


def _signed_unit(value: Array, /) -> Array:
    one = jnp.asarray(1.0, dtype=value.dtype)
    zero = jnp.asarray(0.0, dtype=value.dtype)
    return jnp.where(value >= zero, one, -one)


def _safe_unit_direction(direction: Array, /) -> tuple[Array, Array]:
    """Normalize a direction with ``safe_norm`` and zero-safe fallback."""
    dtype = direction.dtype
    norm = safe_norm(direction, axis=-1)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nonzero = norm > zero
    safe_denom = jnp.where(nonzero, norm, one)
    fallback = jnp.zeros_like(direction).at[..., 0].set(one)
    unit = jnp.where(nonzero[..., None], direction / safe_denom[..., None], fallback)
    return unit, nonzero


def _cubemap_face_directions_host(subdivision: int, /) -> np.ndarray:
    """Return ``(6, S, S, 3)`` cell-center unit directions for a cubemap."""
    coords = (2.0 * (np.arange(subdivision, dtype=np.float64) + 0.5) / subdivision) - 1.0
    uu, vv = np.meshgrid(coords, coords, indexing="ij")
    ones = np.ones_like(uu)
    raw = np.stack(
        (
            np.stack((ones, uu, vv), axis=-1),
            np.stack((-ones, uu, vv), axis=-1),
            np.stack((uu, ones, vv), axis=-1),
            np.stack((uu, -ones, vv), axis=-1),
            np.stack((uu, vv, ones), axis=-1),
            np.stack((uu, vv, -ones), axis=-1),
        ),
        axis=0,
    )
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    return raw / norms


def _cubemap_lookup_index(
    direction: Array, subdivision: int, /
) -> tuple[Array, Array, Array]:
    """Map a 3D direction to ``(face, i, j)`` indices in a cubemap of size ``S``."""
    abs_d = jnp.abs(direction)
    ax = abs_d[0]
    ay = abs_d[1]
    az = abs_d[2]
    dtype = direction.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    x_dom = (ax >= ay) & (ax >= az)
    y_dom = (~x_dom) & (ay >= az)
    dominant = jnp.where(x_dom, ax, jnp.where(y_dom, ay, az))
    safe_dom = jnp.where(dominant > zero, dominant, one)

    face = jnp.where(
        x_dom,
        jnp.where(
            direction[0] >= zero,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        ),
        jnp.where(
            y_dom,
            jnp.where(
                direction[1] >= zero,
                jnp.asarray(2, dtype=jnp.int32),
                jnp.asarray(3, dtype=jnp.int32),
            ),
            jnp.where(
                direction[2] >= zero,
                jnp.asarray(4, dtype=jnp.int32),
                jnp.asarray(5, dtype=jnp.int32),
            ),
        ),
    )
    u = jnp.where(x_dom, direction[1], direction[0]) / safe_dom
    v = jnp.where(x_dom | y_dom, direction[2], direction[1]) / safe_dom
    scale = jnp.asarray(0.5 * subdivision, dtype=dtype)
    last = jnp.asarray(subdivision - 1, dtype=jnp.int32)
    i_idx = jnp.clip(
        jnp.floor((u + one) * scale).astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        last,
    )
    j_idx = jnp.clip(
        jnp.floor((v + one) * scale).astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        last,
    )
    return face, i_idx, j_idx


@final
class CubemapGaussMap(StrictModule, NonTrainableState):
    """Host-cooked cubemap seed table and CSR vertex adjacency for polytope support."""

    __strict_contract__ = True

    subdivision: Size[CubemapSampleDim] = eqx.field(static=True)
    face_vertex_indices: Int32[Literal[6], CubemapSampleDim, CubemapSampleDim]
    adjacency_offsets: Int32[AnyDim]
    adjacency_neighbors: Int32[ConvexEdgeDim]
    vertex_count: Size[ConvexVertexDim] = eqx.field(static=True)
    max_degree: int = eqx.field(static=True)
    max_hill_climb_steps: int = eqx.field(static=True)
    map_id: str = eqx.field(static=True)

    def __init__(
        self,
        face_vertex_indices: ConvertibleToArray,
        adjacency_offsets: ConvertibleToArray,
        adjacency_neighbors: ConvertibleToArray,
        /,
        *,
        max_hill_climb_steps: int = 16,
    ) -> None:
        scope = Scope()
        indices = as_array(
            face_vertex_indices,
            Int32[Literal[6], CubemapSampleDim, CubemapSampleDim],
            "face_vertex_indices",
            scope=scope,
        )
        offsets = as_array(
            adjacency_offsets,
            Int32[AnyDim],
            "adjacency_offsets",
            scope=scope,
        )
        neighbors = as_array(
            adjacency_neighbors,
            Int32[ConvexEdgeDim],
            "adjacency_neighbors",
            scope=scope,
        )
        if offsets.shape[0] < 2:
            raise ValueError("adjacency_offsets must have length vertex_count + 1 >= 2.")
        vertex_count = offsets.shape[0] - 1
        subdivision = indices.shape[1]
        steps = positive_integer(max_hill_climb_steps, "max_hill_climb_steps")

        offsets_host = np.asarray(jax.device_get(offsets), dtype=np.int32)
        neighbors_host = np.asarray(jax.device_get(neighbors), dtype=np.int32)
        indices_host = np.asarray(jax.device_get(indices), dtype=np.int32)
        if offsets_host[0] != 0 or offsets_host[-1] != neighbors_host.shape[0]:
            raise ValueError(
                "CSR adjacency_offsets endpoints do not match adjacency_neighbors."
            )
        degrees = np.diff(offsets_host)
        if np.any(degrees < 0):
            raise ValueError("CSR adjacency_offsets must be nondecreasing.")
        if neighbors_host.size > 0 and (
            np.any(neighbors_host < 0) or np.any(neighbors_host >= vertex_count)
        ):
            raise ValueError(
                "CSR adjacency_neighbors contain out-of-range vertex indices."
            )
        if np.any(indices_host < 0) or np.any(indices_host >= vertex_count):
            raise ValueError("face_vertex_indices contain out-of-range vertex indices.")
        max_degree = int(np.max(degrees)) if degrees.size > 0 else 0

        self.subdivision = subdivision
        self.face_vertex_indices = indices
        self.adjacency_offsets = offsets
        self.adjacency_neighbors = neighbors
        self.vertex_count = vertex_count
        self.max_degree = max_degree
        self.max_hill_climb_steps = steps
        self.map_id = canonical_fingerprint(
            {
                "kind": "cubemap-gauss-map",
                "subdivision": subdivision,
                "vertex_count": vertex_count,
                "max_degree": max_degree,
                "max_hill_climb_steps": steps,
                "arrays": array_tree_fingerprint(
                    {
                        "face_vertex_indices": indices_host,
                        "adjacency_offsets": offsets_host,
                        "adjacency_neighbors": neighbors_host,
                    }
                ),
            }
        )


def cook_cubemap_gauss_map(
    vertices: ConvertibleToArray,
    faces: ConvertibleToArray,
    /,
    *,
    subdivision: int = 8,
    max_hill_climb_steps: int = 16,
) -> CubemapGaussMap:
    """Cook a 6-face cubemap Gauss map and CSR 1-skeleton adjacency on host."""
    subdiv = positive_integer(subdivision, "subdivision")
    steps = positive_integer(max_hill_climb_steps, "max_hill_climb_steps")
    verts_host = np.asarray(vertices, dtype=np.float64)
    faces_host = np.asarray(faces)
    if verts_host.ndim != 2 or verts_host.shape[1] != 3 or verts_host.shape[0] < 4:
        raise ValueError("Polytope vertices must have shape (V, 3) with V >= 4.")
    if not np.all(np.isfinite(verts_host)):
        raise ValueError("Polytope vertices must be finite.")
    if (
        faces_host.ndim != 2
        or faces_host.shape[1] != 3
        or faces_host.shape[0] < 4
        or not np.issubdtype(faces_host.dtype, np.integer)
    ):
        raise ValueError(
            "Polytope faces must be an integer array of shape (F, 3) with F >= 4."
        )
    faces_int = faces_host.astype(np.int32, copy=False)
    num_verts = verts_host.shape[0]
    if np.any(faces_int < 0) or np.any(faces_int >= num_verts):
        raise ValueError("Polytope face indices must lie in [0, num_vertices).")

    adjacency: list[set[int]] = [set() for _ in range(num_verts)]
    for tri in faces_int:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if i0 == i1 or i1 == i2 or i2 == i0:
            raise ValueError("Polytope faces must have three distinct vertex indices.")
        adjacency[i0].update((i1, i2))
        adjacency[i1].update((i0, i2))
        adjacency[i2].update((i0, i1))

    offsets = np.zeros((num_verts + 1,), dtype=np.int32)
    neighbor_list: list[int] = []
    for vertex_index, nbrs in enumerate(adjacency):
        ordered = sorted(nbrs)
        neighbor_list.extend(ordered)
        offsets[vertex_index + 1] = len(neighbor_list)
    neighbors = np.asarray(neighbor_list, dtype=np.int32)

    directions = _cubemap_face_directions_host(subdiv)
    flat_dirs = directions.reshape((-1, 3))
    projections = flat_dirs @ verts_host.T
    best_vertices = (
        np.argmax(projections, axis=1).astype(np.int32).reshape((6, subdiv, subdiv))
    )
    return CubemapGaussMap(
        jnp.asarray(best_vertices, dtype=jnp.int32),
        jnp.asarray(offsets, dtype=jnp.int32),
        jnp.asarray(neighbors, dtype=jnp.int32),
        max_hill_climb_steps=steps,
    )


def _validate_concrete_nonnegative(array: Array, name: str, /) -> None:
    if _is_traced(array):
        return
    host = np.asarray(jax.device_get(array), dtype=np.float64)
    if not np.all(np.isfinite(host)) or np.any(host < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _validate_concrete_positive(array: Array, name: str, /) -> None:
    if _is_traced(array):
        return
    host = np.asarray(jax.device_get(array), dtype=np.float64)
    if not np.all(np.isfinite(host)) or np.any(host <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive.")


@final
class ConvexCoreParameters(StrictModule):
    """Canonical dynamic parameters for one Minkowski-rounded convex core."""

    __strict_contract__ = True

    kind: ConvexCoreKind = eqx.field(static=True)
    half_extents: Float[Literal[3]]
    margin: Float[Scalar]
    vertices: Float[ConvexVertexDim, Literal[3]] | None
    faces: Int32[ConvexFaceDim, Literal[3]] | None
    gauss_map: CubemapGaussMap | None

    @checked
    def __init__(
        self,
        kind: ConvexCoreKind,
        half_extents: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        vertices: ConvertibleToArray | None = None,
        faces: ConvertibleToArray | None = None,
        gauss_map: CubemapGaussMap | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        kind_ = parse(kind, ConvexCoreKind, "kind")
        he_raw = as_array(half_extents, Float[Literal[3]], "half_extents")
        target_dtype = he_raw.dtype if dtype is None else jnp.dtype(dtype)
        he = he_raw.astype(target_dtype)
        margin_arr = as_array(margin, Float[Scalar], "margin").astype(target_dtype)
        _validate_concrete_nonnegative(he, "half_extents")
        _validate_concrete_nonnegative(margin_arr, "margin")

        verts_arr: Array | None = None
        faces_arr: Array | None = None
        if kind_ == "polytope":
            if vertices is None or faces is None:
                raise ValueError("Polytope convex cores require both vertices and faces.")
            scope = Scope()
            verts_arr = as_array(
                vertices,
                Float[ConvexVertexDim, Literal[3]],
                "vertices",
                scope=scope,
            ).astype(target_dtype)
            faces_arr = as_array(
                faces,
                Int32[ConvexFaceDim, Literal[3]],
                "faces",
                scope=scope,
            )
            if verts_arr.shape[0] < 4 or faces_arr.shape[0] < 4:
                raise ValueError(
                    "Polytope convex cores require at least 4 vertices and 4 faces."
                )
            if gauss_map is not None and gauss_map.vertex_count != verts_arr.shape[0]:
                raise ValueError(
                    "CubemapGaussMap vertex_count must match polytope vertices."
                )
            if not _is_traced(faces_arr):
                faces_host = np.asarray(jax.device_get(faces_arr), dtype=np.int32)
                if np.any(faces_host < 0) or np.any(faces_host >= verts_arr.shape[0]):
                    raise ValueError(
                        "Polytope face indices must lie in [0, num_vertices)."
                    )
        else:
            if vertices is not None or faces is not None or gauss_map is not None:
                raise ValueError(
                    f"ConvexCoreParameters kind {kind_!r} does not accept polytope mesh fields."
                )
            if kind_ == "ellipsoid":
                _validate_concrete_positive(he, "ellipsoid radii")

        self.kind = kind_
        self.half_extents = he
        self.margin = margin_arr
        self.vertices = verts_arr
        self.faces = faces_arr
        self.gauss_map = gauss_map

    @classmethod
    def point(
        cls,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create a point core (sphere of radius ``margin``)."""
        dt = jnp.dtype(dtype)
        return cls(
            "point",
            jnp.zeros((3,), dtype=dt),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def segment(
        cls,
        half_length: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create a z-aligned segment core (capsule of radius ``margin``)."""
        dt = jnp.dtype(dtype)
        hl = jnp.asarray(half_length, dtype=dt).reshape(())
        zero = jnp.asarray(0.0, dtype=dt)
        return cls(
            "segment",
            jnp.stack((zero, zero, hl)),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def box(
        cls,
        half_extents: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create an axis-aligned box core with optional rounding ``margin``."""
        dt = jnp.dtype(dtype)
        return cls(
            "box",
            jnp.asarray(half_extents, dtype=dt),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def ellipsoid(
        cls,
        radii: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create an axis-aligned ellipsoid core with semi-axes ``radii``."""
        dt = jnp.dtype(dtype)
        return cls(
            "ellipsoid",
            jnp.asarray(radii, dtype=dt),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def cylinder(
        cls,
        radius: ConvertibleToArray,
        half_height: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create a z-aligned cylinder core with base ``radius`` and ``half_height``."""
        dt = jnp.dtype(dtype)
        r = jnp.asarray(radius, dtype=dt).reshape(())
        hh = jnp.asarray(half_height, dtype=dt).reshape(())
        return cls(
            "cylinder",
            jnp.stack((r, r, hh)),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def cone(
        cls,
        radius: ConvertibleToArray,
        half_height: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create a z-aligned cone core (base at ``-half_height``, apex at ``+half_height``)."""
        dt = jnp.dtype(dtype)
        r = jnp.asarray(radius, dtype=dt).reshape(())
        hh = jnp.asarray(half_height, dtype=dt).reshape(())
        return cls(
            "cone",
            jnp.stack((r, r, hh)),
            jnp.asarray(margin, dtype=dt),
            dtype=dt,
        )

    @classmethod
    def polytope(
        cls,
        vertices: ConvertibleToArray,
        faces: ConvertibleToArray,
        margin: ConvertibleToArray = 0.0,
        *,
        gauss_map: CubemapGaussMap | None = None,
        cook_gauss_map: bool = False,
        cubemap_subdivision: int = 8,
        max_hill_climb_steps: int = 16,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCoreParameters:
        """Create a triangulated convex polytope core with optional cubemap Gauss map."""
        dt = jnp.dtype(dtype)
        verts = jnp.asarray(vertices, dtype=dt)
        faces_arr = jnp.asarray(faces, dtype=jnp.int32)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("Polytope vertices must have shape (V, 3).")
        he = 0.5 * (jnp.max(verts, axis=0) - jnp.min(verts, axis=0))
        cooked = (
            cook_cubemap_gauss_map(
                verts,
                faces_arr,
                subdivision=cubemap_subdivision,
                max_hill_climb_steps=max_hill_climb_steps,
            )
            if cook_gauss_map and gauss_map is None
            else gauss_map
        )
        return cls(
            "polytope",
            he,
            jnp.asarray(margin, dtype=dt),
            vertices=verts,
            faces=faces_arr,
            gauss_map=cooked,
            dtype=dt,
        )


def _hill_climb_polytope_support(
    vertices: Array,
    gauss_map: CubemapGaussMap,
    direction: Array,
    /,
) -> tuple[Array, Array]:
    """O(1) cubemap-seeded CSR adjacency hill-climb for a single 3D direction."""
    face, i_idx, j_idx = _cubemap_lookup_index(direction, gauss_map.subdivision)
    seed_idx = gauss_map.face_vertex_indices[face, i_idx, j_idx]
    seed_val = jnp.dot(vertices[seed_idx], direction)
    offsets = gauss_map.adjacency_offsets
    neighbors = gauss_map.adjacency_neighbors
    max_degree = gauss_map.max_degree
    max_neighbors = neighbors.shape[0]

    def step_body(
        _: int,
        carry: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        cur_idx, cur_val, done = carry
        start = offsets[cur_idx]
        end = offsets[cur_idx + 1]

        def scan_neighbor(
            k: int,
            inner: tuple[Array, Array],
        ) -> tuple[Array, Array]:
            best_i, best_v = inner
            pos = start + jnp.asarray(k, dtype=jnp.int32)
            valid = (~done) & (pos < end)
            safe_pos = jnp.minimum(
                pos, jnp.asarray(max(max_neighbors - 1, 0), dtype=jnp.int32)
            )
            nbr = neighbors[safe_pos]
            val = jnp.dot(vertices[nbr], direction)
            better = valid & (val > best_v)
            return jnp.where(better, nbr, best_i), jnp.where(better, val, best_v)

        next_idx, next_val = jax.lax.fori_loop(
            0, max_degree, scan_neighbor, (cur_idx, cur_val)
        )
        improved = next_idx != cur_idx
        return next_idx, next_val, done | (~improved)

    if max_degree == 0 or max_neighbors == 0:
        return vertices[seed_idx], seed_idx

    best_idx, _, _ = jax.lax.fori_loop(
        0,
        gauss_map.max_hill_climb_steps,
        step_body,
        (seed_idx, seed_val, jnp.asarray(False, dtype=jnp.bool_)),
    )
    return vertices[best_idx], best_idx


def _core_support_single(
    kind: ConvexCoreKind,
    half_extents: Array,
    direction: Array,
    vertices: Array | None,
    gauss_map: CubemapGaussMap | None,
    /,
) -> tuple[Array, Array]:
    """Evaluate local core support ``s_K(d)`` and polytope vertex index for one 3D direction."""
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    no_index = jnp.asarray(-1, dtype=jnp.int32)

    match kind:
        case "point":
            return jnp.zeros((3,), dtype=dtype), no_index
        case "segment":
            return jnp.stack(
                (zero, zero, half_extents[2] * _signed_unit(direction[2]))
            ), no_index
        case "box":
            return half_extents * _signed_unit(direction), no_index
        case "ellipsoid":
            scaled = half_extents * direction
            scaled_norm = safe_norm(scaled, axis=-1)
            nonzero = scaled_norm > zero
            safe_denom = jnp.where(nonzero, scaled_norm, one)
            point = (half_extents * scaled) / safe_denom
            fallback = jnp.stack((half_extents[0], zero, zero))
            return jnp.where(nonzero, point, fallback), no_index
        case "cylinder":
            d_xy = direction[:2]
            rho = safe_norm(d_xy, axis=-1)
            nonzero = rho > zero
            safe_rho = jnp.where(nonzero, rho, one)
            xy = jnp.where(nonzero, half_extents[0] * d_xy / safe_rho, zero)
            z_coord = half_extents[2] * _signed_unit(direction[2])
            return jnp.stack((xy[0], xy[1], z_coord)), no_index
        case "cone":
            radius = half_extents[0]
            half_height = half_extents[2]
            d_xy = direction[:2]
            rho = safe_norm(d_xy, axis=-1)
            nonzero = rho > zero
            safe_rho = jnp.where(nonzero, rho, one)
            base_xy = jnp.where(nonzero, radius * d_xy / safe_rho, zero)
            base_pt = jnp.stack((base_xy[0], base_xy[1], -half_height))
            apex_pt = jnp.stack((zero, zero, half_height))
            use_apex = (jnp.asarray(2.0, dtype=dtype) * half_height * direction[2]) >= (
                radius * rho
            )
            return jnp.where(use_apex, apex_pt, base_pt), no_index
        case "polytope":
            if vertices is None:
                raise ValueError("Polytope support requires non-None vertices.")
            if gauss_map is not None:
                return _hill_climb_polytope_support(vertices, gauss_map, direction)
            dots = vertices @ direction
            idx = jnp.argmax(dots).astype(jnp.int32)
            return vertices[idx], idx
        case _ as unreachable:
            assert_never(unreachable)


@checked
def convex_core_support_with_index(
    parameters: ConvexCoreParameters,
    direction: ConvertibleToArray,
    /,
    *,
    include_margin: bool = True,
) -> tuple[Array, Array]:
    """Return local support point(s) and polytope vertex index (``-1`` for analytic)."""
    d = jnp.asarray(direction, dtype=parameters.half_extents.dtype)
    if d.ndim == 0 or d.shape[-1] != 3:
        raise ValueError(
            f"direction must have trailing dimension 3, got shape {d.shape}."
        )
    leading = d.shape[:-1]
    flat = d.reshape((-1, 3))

    def single(vec: Array, /) -> tuple[Array, Array]:
        core_pt, v_idx = _core_support_single(
            parameters.kind,
            parameters.half_extents,
            vec,
            parameters.vertices,
            parameters.gauss_map,
        )
        if not include_margin:
            return core_pt, v_idx
        unit, nonzero = _safe_unit_direction(vec)
        offset = jnp.where(nonzero, parameters.margin * unit, jnp.zeros_like(unit))
        return core_pt + offset, v_idx

    if flat.shape[0] == 1 and leading == ():
        return single(flat[0])
    pts, idxs = jax.vmap(single)(flat)
    return pts.reshape(leading + (3,)), idxs.reshape(leading)


@checked
def convex_core_support(
    parameters: ConvexCoreParameters,
    direction: ConvertibleToArray,
    /,
    *,
    include_margin: bool = True,
) -> Array:
    """Evaluate local support map ``s(d)`` for a convex core using ``safe_norm``."""
    points, _ = convex_core_support_with_index(
        parameters, direction, include_margin=include_margin
    )
    return points


def _box_contact_face(
    half_extents: Array, direction: Array, /
) -> tuple[Array, Array, Array]:
    """Return CCW 4-vertex local box face most aligned with ``direction``."""
    dtype = half_extents.dtype
    hx, hy, hz = half_extents[0], half_extents[1], half_extents[2]
    abs_d = jnp.abs(direction)
    x_dom = (abs_d[0] >= abs_d[1]) & (abs_d[0] >= abs_d[2])
    y_dom = (~x_dom) & (abs_d[1] >= abs_d[2])
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    sx = _signed_unit(direction[0])
    sy = _signed_unit(direction[1])
    sz = _signed_unit(direction[2])

    # +X CCW: (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)
    # -X CCW: (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)
    verts_x = jnp.where(
        sx >= zero,
        jnp.stack(
            (
                jnp.stack((hx, -hy, -hz)),
                jnp.stack((hx, hy, -hz)),
                jnp.stack((hx, hy, hz)),
                jnp.stack((hx, -hy, hz)),
            )
        ),
        jnp.stack(
            (
                jnp.stack((-hx, -hy, -hz)),
                jnp.stack((-hx, -hy, hz)),
                jnp.stack((-hx, hy, hz)),
                jnp.stack((-hx, hy, -hz)),
            )
        ),
    )
    normal_x = jnp.stack((sx, zero, zero))

    # +Y CCW: (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz)
    # -Y CCW: (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)
    verts_y = jnp.where(
        sy >= zero,
        jnp.stack(
            (
                jnp.stack((-hx, hy, -hz)),
                jnp.stack((-hx, hy, hz)),
                jnp.stack((hx, hy, hz)),
                jnp.stack((hx, hy, -hz)),
            )
        ),
        jnp.stack(
            (
                jnp.stack((-hx, -hy, -hz)),
                jnp.stack((hx, -hy, -hz)),
                jnp.stack((hx, -hy, hz)),
                jnp.stack((-hx, -hy, hz)),
            )
        ),
    )
    normal_y = jnp.stack((zero, sy, zero))

    # +Z CCW: (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)
    # -Z CCW: (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)
    verts_z = jnp.where(
        sz >= zero,
        jnp.stack(
            (
                jnp.stack((-hx, -hy, hz)),
                jnp.stack((hx, -hy, hz)),
                jnp.stack((hx, hy, hz)),
                jnp.stack((-hx, hy, hz)),
            )
        ),
        jnp.stack(
            (
                jnp.stack((-hx, -hy, -hz)),
                jnp.stack((-hx, hy, -hz)),
                jnp.stack((hx, hy, -hz)),
                jnp.stack((hx, -hy, -hz)),
            )
        ),
    )
    normal_z = jnp.stack((zero, zero, sz))

    verts = jnp.where(x_dom, verts_x, jnp.where(y_dom, verts_y, verts_z))
    normal = jnp.where(x_dom, normal_x, jnp.where(y_dom, normal_y, normal_z))
    del one
    return verts, jnp.asarray(4, dtype=jnp.int32), normal


def _disk_cap_quad(
    radius: Array,
    z_level: Array,
    cap_normal: Array,
    radial_hint: Array,
    /,
) -> Array:
    """Construct a 4-vertex CCW inscribed square on a horizontal disk of ``radius``."""
    dtype = radius.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    rho = safe_norm(radial_hint, axis=-1)
    nonzero = rho > jnp.asarray(1.0e-12, dtype=dtype)
    safe_rho = jnp.where(nonzero, rho, one)
    u_xy = jnp.where(
        nonzero,
        radial_hint / safe_rho,
        jnp.stack((one, zero)),
    )
    u = jnp.stack((u_xy[0], u_xy[1], zero))
    v = jnp.cross(cap_normal, u)
    center = jnp.stack((zero, zero, z_level))
    return jnp.stack(
        (
            center + radius * u,
            center + radius * v,
            center - radius * u,
            center - radius * v,
        )
    )


def _cylinder_contact_face(
    half_extents: Array, direction: Array, /
) -> tuple[Array, Array, Array]:
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    radius = half_extents[0]
    half_height = half_extents[2]
    d_xy = direction[:2]
    rho = safe_norm(d_xy, axis=-1)
    cap_wins = jnp.abs(direction[2]) > rho

    sz = _signed_unit(direction[2])
    cap_normal = jnp.stack((zero, zero, sz))
    cap_verts = _disk_cap_quad(radius, sz * half_height, cap_normal, d_xy)

    nonzero = rho > zero
    safe_rho = jnp.where(nonzero, rho, one)
    r_xy = jnp.where(nonzero, d_xy / safe_rho, jnp.stack((one, zero)))
    side_normal = jnp.stack((r_xy[0], r_xy[1], zero))
    p0 = jnp.stack((radius * r_xy[0], radius * r_xy[1], -half_height))
    p1 = jnp.stack((radius * r_xy[0], radius * r_xy[1], half_height))
    side_verts = jnp.stack((p0, p1, p1, p1))

    verts = jnp.where(cap_wins, cap_verts, side_verts)
    count = jnp.where(
        cap_wins, jnp.asarray(4, dtype=jnp.int32), jnp.asarray(2, dtype=jnp.int32)
    )
    normal = jnp.where(cap_wins, cap_normal, side_normal)
    return verts, count, normal


def _cone_contact_face(
    half_extents: Array, direction: Array, /
) -> tuple[Array, Array, Array]:
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    tol = jnp.asarray(1.0e-3, dtype=dtype)
    radius = half_extents[0]
    half_height = half_extents[2]
    height = two * half_height
    slant_len = safe_norm(jnp.stack((radius, height)), axis=-1)
    valid_slant = slant_len > zero
    safe_slant = jnp.where(valid_slant, slant_len, one)
    sin_alpha = jnp.where(valid_slant, radius / safe_slant, zero)
    cos_alpha = jnp.where(valid_slant, height / safe_slant, one)

    d_xy = direction[:2]
    rho = safe_norm(d_xy, axis=-1)
    nonzero_xy = rho > zero
    safe_rho = jnp.where(nonzero_xy, rho, one)
    r_xy = jnp.where(nonzero_xy, d_xy / safe_rho, jnp.stack((one, zero)))

    # Exact normal-cone partition for unit direction d = (rho * r_xy, d_z):
    # - apex normal cone: d_z > sin(alpha) + tol -> apex point (count=1, normal=d)
    # - base normal cone: d_z < -1 + tol -> base disk quad (count=4, normal=-e_z)
    # - slant generator:  |d_z - sin(alpha)| <= tol -> slant segment (count=2)
    # - circular base rim: -1 + tol <= d_z < sin(alpha) - tol -> rim point (count=1, normal=d)
    dz = direction[2]
    apex_wins = dz > sin_alpha + tol
    base_wins = (~apex_wins) & (dz < -one + tol)
    slant_wins = (~apex_wins) & (~base_wins) & (jnp.abs(dz - sin_alpha) <= tol)

    base_normal = jnp.stack((zero, zero, -one))
    base_verts = _disk_cap_quad(radius, -half_height, base_normal, d_xy)

    slant_normal = jnp.stack((cos_alpha * r_xy[0], cos_alpha * r_xy[1], sin_alpha))
    base_rim = jnp.stack((radius * r_xy[0], radius * r_xy[1], -half_height))
    apex_pt = jnp.stack((zero, zero, half_height))
    slant_verts = jnp.stack((base_rim, apex_pt, apex_pt, apex_pt))
    apex_verts = jnp.stack((apex_pt, apex_pt, apex_pt, apex_pt))
    rim_verts = jnp.stack((base_rim, base_rim, base_rim, base_rim))

    verts = jnp.where(
        apex_wins,
        apex_verts,
        jnp.where(base_wins, base_verts, jnp.where(slant_wins, slant_verts, rim_verts)),
    )
    count = jnp.where(
        base_wins,
        jnp.asarray(4, dtype=jnp.int32),
        jnp.where(
            slant_wins,
            jnp.asarray(2, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        ),
    )
    normal = jnp.where(
        base_wins,
        base_normal,
        jnp.where(slant_wins, slant_normal, direction),
    )
    return verts, count, normal


def _polytope_contact_face(
    vertices: Array,
    faces: Array,
    direction: Array,
    *,
    face_mask: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Select the most aligned polytope face, merging a coplanar adjacent triangle into a quad."""
    dtype = vertices.dtype
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    raw_normals = jnp.cross(v1 - v0, v2 - v0)
    norms = safe_norm(raw_normals, axis=-1)
    valid = norms > jnp.asarray(1.0e-12, dtype=dtype)
    if face_mask is not None:
        valid = valid & face_mask
    safe_norms = jnp.where(valid, norms, jnp.asarray(1.0, dtype=dtype))
    unit_normals = raw_normals / safe_norms[:, None]

    dots = unit_normals @ direction
    masked_dots = jnp.where(valid, dots, jnp.asarray(-jnp.inf, dtype=dtype))
    best_f = jnp.argmax(masked_dots).astype(jnp.int32)
    best_tri = faces[best_f]
    best_normal = unit_normals[best_f]
    i0, i1, i2 = best_tri[0], best_tri[1], best_tri[2]

    # Check if any coplanar triangle shares a reversed edge with best_tri -> merge into 4-gon.
    coplanar = valid & (
        (unit_normals @ best_normal) > jnp.asarray(1.0 - 1.0e-5, dtype=dtype)
    )
    coplanar = coplanar & (jnp.arange(faces.shape[0], dtype=jnp.int32) != best_f)

    def shares_reversed_edge(a: Array, b: Array) -> tuple[Array, Array]:
        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        m0 = (f0 == b) & (f1 == a)
        m1 = (f1 == b) & (f2 == a)
        m2 = (f2 == b) & (f0 == a)
        hit = coplanar & (m0 | m1 | m2)
        opp_vertex = jnp.where(m0, f2, jnp.where(m1, f0, f1))
        has_hit = jnp.any(hit)
        hit_idx = jnp.argmax(hit.astype(jnp.int32))
        return has_hit, opp_vertex[hit_idx]

    hit01, k01 = shares_reversed_edge(i0, i1)
    hit12, k12 = shares_reversed_edge(i1, i2)
    hit20, k20 = shares_reversed_edge(i2, i0)

    quad01 = jnp.stack((vertices[i0], vertices[k01], vertices[i1], vertices[i2]))
    quad12 = jnp.stack((vertices[i0], vertices[i1], vertices[k12], vertices[i2]))
    quad20 = jnp.stack((vertices[i0], vertices[i1], vertices[i2], vertices[k20]))
    tri_pad = jnp.stack((vertices[i0], vertices[i1], vertices[i2], vertices[i2]))

    merged = hit01 | hit12 | hit20
    verts = jnp.where(
        hit01, quad01, jnp.where(hit12, quad12, jnp.where(hit20, quad20, tri_pad))
    )
    count = jnp.where(
        merged, jnp.asarray(4, dtype=jnp.int32), jnp.asarray(3, dtype=jnp.int32)
    )
    return verts, count, best_normal


@checked
def convex_core_contact_face(
    parameters: ConvexCoreParameters,
    direction: ConvertibleToArray,
    /,
    *,
    include_margin: bool = True,
) -> tuple[Array, Array, Array]:
    """Return ``(vertices, count, outward_normal)`` of the supporting contact face.

    ``vertices`` has fixed shape ``(4, 3)`` in local coordinates, ``count`` is a
    scalar ``int32`` in ``{1, 2, 3, 4}`` (always ``{1, 2, 4}`` for analytic
    kinds and quad-faced polytopes; ``3`` for unmerged triangular polytope
    faces), and ``outward_normal`` is the unit outward normal of the feature.
    """
    dtype = parameters.half_extents.dtype
    d_raw = jnp.asarray(direction, dtype=dtype)
    if d_raw.shape != (3,):
        raise ValueError(f"direction must have shape (3,), got {d_raw.shape}.")
    d, _ = _safe_unit_direction(d_raw)
    he = parameters.half_extents
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    match parameters.kind:
        case "point":
            pt = jnp.zeros((3,), dtype=dtype)
            verts = jnp.stack((pt, pt, pt, pt))
            count = jnp.asarray(1, dtype=jnp.int32)
            normal = d
        case "segment":
            d_xy = d[:2]
            rho = safe_norm(d_xy, axis=-1)
            side_wins = jnp.abs(d[2]) <= jnp.asarray(1.0e-3, dtype=dtype)
            nonzero = rho > zero
            safe_rho = jnp.where(nonzero, rho, one)
            r_xy = jnp.where(nonzero, d_xy / safe_rho, jnp.stack((one, zero)))
            side_normal = jnp.stack((r_xy[0], r_xy[1], zero))
            p0 = jnp.stack((zero, zero, -he[2]))
            p1 = jnp.stack((zero, zero, he[2]))
            end_pt = jnp.stack((zero, zero, he[2] * _signed_unit(d[2])))
            verts = jnp.where(
                side_wins,
                jnp.stack((p0, p1, p1, p1)),
                jnp.stack((end_pt, end_pt, end_pt, end_pt)),
            )
            count = jnp.where(
                side_wins,
                jnp.asarray(2, dtype=jnp.int32),
                jnp.asarray(1, dtype=jnp.int32),
            )
            normal = jnp.where(side_wins, side_normal, d)
        case "box":
            verts, count, normal = _box_contact_face(he, d)
        case "ellipsoid":
            pt, _ = _core_support_single("ellipsoid", he, d, None, None)
            verts = jnp.stack((pt, pt, pt, pt))
            count = jnp.asarray(1, dtype=jnp.int32)
            normal = d
        case "cylinder":
            verts, count, normal = _cylinder_contact_face(he, d)
        case "cone":
            verts, count, normal = _cone_contact_face(he, d)
        case "polytope":
            if parameters.vertices is None or parameters.faces is None:
                raise ValueError("Polytope contact face requires vertices and faces.")
            verts, count, normal = _polytope_contact_face(
                parameters.vertices, parameters.faces, d
            )
        case _ as unreachable:
            assert_never(unreachable)

    if include_margin:
        verts = verts + parameters.margin * normal[None, :]
    return verts, count, normal


@checked
def convex_core_aabb(
    parameters: ConvexCoreParameters,
    position: ConvertibleToArray = (0.0, 0.0, 0.0),
    rotation: ConvertibleToArray | None = None,
    /,
) -> Array:
    """Compute the exact tight world-space AABB ``(2, 3)`` ``[lower, upper]``."""
    dtype = parameters.half_extents.dtype
    pos = jnp.asarray(position, dtype=dtype)
    if pos.shape != (3,):
        raise ValueError(f"position must have shape (3,), got {pos.shape}.")
    rot = (
        jnp.eye(3, dtype=dtype)
        if rotation is None
        else jnp.asarray(rotation, dtype=dtype)
    )
    if rot.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {rot.shape}.")

    # World axis e_i in local frame is row i of rotation: R^T e_i = rot[i, :].
    pos_dirs = rot
    neg_dirs = -rot
    sup_pos = convex_core_support(parameters, pos_dirs, include_margin=False)
    sup_neg = convex_core_support(parameters, neg_dirs, include_margin=False)
    max_ext = jnp.sum(sup_pos * pos_dirs, axis=-1) + parameters.margin
    min_ext = jnp.sum(sup_neg * pos_dirs, axis=-1) - parameters.margin
    return jnp.stack((pos + min_ext, pos + max_ext), axis=0)


# ---------------------------------------------------------------------------
# Exact closed-form mass properties for all 7 convex core kinds
# ---------------------------------------------------------------------------


def _revolved_arc_moments(
    r_offset: Array,
    margin: Array,
    theta0: Array,
    theta1: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Exact moments (V, M1, M2, Izz) of ``rho(theta) = r + m cos(theta)`` about z0."""
    dtype = margin.dtype
    pi = jnp.asarray(math.pi, dtype=dtype)

    def eval_antideriv(theta: Array) -> tuple[Array, Array, Array, Array]:
        s = jnp.sin(theta)
        c = jnp.cos(theta)
        s3 = s * s * s
        s5 = s3 * s * s
        c2 = c * c
        c3 = c2 * c
        c4 = c2 * c2
        f1 = s
        f2 = jnp.asarray(0.5, dtype=dtype) * (theta + s * c)
        f3 = s - (s3 / jnp.asarray(3.0, dtype=dtype))
        f4 = jnp.asarray(0.375, dtype=dtype) * theta + jnp.asarray(
            0.25, dtype=dtype
        ) * s * c * (jnp.asarray(1.5, dtype=dtype) + c2)
        f5 = (
            s
            - jnp.asarray(2.0 / 3.0, dtype=dtype) * s3
            + jnp.asarray(0.2, dtype=dtype) * s5
        )
        g1 = jnp.asarray(-0.5, dtype=dtype) * c2
        g2 = jnp.asarray(-1.0 / 3.0, dtype=dtype) * c3
        g3 = jnp.asarray(-0.25, dtype=dtype) * c4
        h1 = s3 / jnp.asarray(3.0, dtype=dtype)
        h2 = f2 - f4
        h3 = f3 - f5

        r = r_offset
        r2 = r * r
        r3 = r2 * r
        r4 = r2 * r2
        m = margin
        m2 = m * m
        m3 = m2 * m
        m4 = m2 * m2

        vol = pi * m * (r2 * f1 + jnp.asarray(2.0, dtype=dtype) * r * m * f2 + m2 * f3)
        m1 = pi * m2 * (r2 * g1 + jnp.asarray(2.0, dtype=dtype) * r * m * g2 + m2 * g3)
        m2_val = (
            pi * m3 * (r2 * h1 + jnp.asarray(2.0, dtype=dtype) * r * m * h2 + m2 * h3)
        )
        izz = (
            jnp.asarray(0.5, dtype=dtype)
            * pi
            * m
            * (
                r4 * f1
                + jnp.asarray(4.0, dtype=dtype) * r3 * m * f2
                + jnp.asarray(6.0, dtype=dtype) * r2 * m2 * f3
                + jnp.asarray(4.0, dtype=dtype) * r * m3 * f4
                + m4 * f5
            )
        )
        return vol, m1, m2_val, izz

    a0 = eval_antideriv(theta0)
    a1 = eval_antideriv(theta1)
    return a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2], a1[3] - a0[3]


def _shift_axial_moments(
    vol: Array,
    m1_local: Array,
    m2_local: Array,
    z0: Array,
    /,
) -> tuple[Array, Array]:
    m1 = m1_local + z0 * vol
    m2 = m2_local + jnp.asarray(2.0, dtype=vol.dtype) * z0 * m1_local + z0 * z0 * vol
    return m1, m2


def _frustum_moments(
    r1: Array,
    r2: Array,
    height: Array,
    z1: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Exact (V, M1_global, M2_global, Izz) of a frustum from ``z1`` to ``z1 + height``."""
    dtype = height.dtype
    pi = jnp.asarray(math.pi, dtype=dtype)
    r1_2 = r1 * r1
    r2_2 = r2 * r2
    vol = (pi * height / jnp.asarray(3.0, dtype=dtype)) * (r1_2 + r1 * r2 + r2_2)
    m1_loc = (pi * height * height / jnp.asarray(12.0, dtype=dtype)) * (
        r1_2
        + jnp.asarray(2.0, dtype=dtype) * r1 * r2
        + jnp.asarray(3.0, dtype=dtype) * r2_2
    )
    m2_loc = (pi * height * height * height / jnp.asarray(30.0, dtype=dtype)) * (
        r1_2
        + jnp.asarray(3.0, dtype=dtype) * r1 * r2
        + jnp.asarray(6.0, dtype=dtype) * r2_2
    )
    izz = (pi * height / jnp.asarray(10.0, dtype=dtype)) * (
        r1_2 * r1_2 + r1_2 * r1 * r2 + r1_2 * r2_2 + r1 * r2_2 * r2 + r2_2 * r2_2
    )
    m1, m2 = _shift_axial_moments(vol, m1_loc, m2_loc, z1)
    return vol, m1, m2, izz


def _rounded_box_mass_properties(
    half_extents: Array, margin: Array, /
) -> GeometryMassProperties:
    dtype = half_extents.dtype
    pi = jnp.asarray(math.pi, dtype=dtype)
    hx, hy, hz = half_extents[0], half_extents[1], half_extents[2]
    m = margin
    m2 = m * m
    m3 = m2 * m
    c8 = jnp.asarray(8.0, dtype=dtype)
    c2pi = jnp.asarray(2.0, dtype=dtype) * pi
    third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    quarter = jnp.asarray(0.25, dtype=dtype)
    fifth = jnp.asarray(0.2, dtype=dtype)
    three_quarter = jnp.asarray(0.75, dtype=dtype)
    edge_cross = jnp.asarray(8.0, dtype=dtype) / (jnp.asarray(3.0, dtype=dtype) * pi)

    v0 = c8 * hx * hy * hz
    v1x = c8 * m * hy * hz
    v1y = c8 * m * hx * hz
    v1z = c8 * m * hx * hy
    v2x = c2pi * m2 * hx
    v2y = c2pi * m2 * hy
    v2z = c2pi * m2 * hz
    v3 = jnp.asarray(4.0 / 3.0, dtype=dtype) * pi * m3
    volume = v0 + v1x + v1y + v1z + v2x + v2y + v2z + v3

    def axis_second_moment(
        h_a: Array,
        v_slab_a: Array,
        v_slab_other: Array,
        v_edge_a: Array,
        v_edge_other: Array,
    ) -> Array:
        ha2 = h_a * h_a
        return (
            (v0 + v_slab_other + v_edge_a) * (ha2 * third)
            + v_slab_a * (ha2 + h_a * m + m2 * third)
            + v_edge_other * (ha2 + edge_cross * m * h_a + quarter * m2)
            + v3 * (ha2 + three_quarter * m * h_a + fifth * m2)
        )

    jx = axis_second_moment(hx, v1x, v1y + v1z, v2x, v2y + v2z)
    jy = axis_second_moment(hy, v1y, v1x + v1z, v2y, v2x + v2z)
    jz = axis_second_moment(hz, v1z, v1x + v1y, v2z, v2x + v2y)
    inertia = jnp.diag(jnp.stack((jy + jz, jx + jz, jx + jy)))
    centroid = jnp.zeros((3,), dtype=dtype)
    return GeometryMassProperties(volume, centroid, inertia)


def _rounded_cylinder_mass_properties(
    radius: Array, half_height: Array, margin: Array, /
) -> GeometryMassProperties:
    dtype = radius.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half_pi = jnp.asarray(0.5 * math.pi, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)

    v_mid, m1_mid, m2_mid, izz_mid = _frustum_moments(
        radius + margin, radius + margin, two * half_height, -half_height
    )
    v_bot_l, m1_bot_l, m2_bot_l, izz_bot = _revolved_arc_moments(
        radius, margin, -half_pi, zero
    )
    m1_bot, m2_bot = _shift_axial_moments(v_bot_l, m1_bot_l, m2_bot_l, -half_height)

    v_top_l, m1_top_l, m2_top_l, izz_top = _revolved_arc_moments(
        radius, margin, zero, half_pi
    )
    m1_top, m2_top = _shift_axial_moments(v_top_l, m1_top_l, m2_top_l, half_height)

    volume = v_mid + v_bot_l + v_top_l
    izz = izz_mid + izz_bot + izz_top
    m2_tot = m2_mid + m2_bot + m2_top
    del m1_mid, m1_bot, m1_top
    ixx = jnp.asarray(0.5, dtype=dtype) * izz + m2_tot
    inertia = jnp.diag(jnp.stack((ixx, ixx, izz)))
    centroid = jnp.zeros((3,), dtype=dtype)
    return GeometryMassProperties(volume, centroid, inertia)


def _rounded_cone_mass_properties(
    radius: Array, half_height: Array, margin: Array, /
) -> GeometryMassProperties:
    dtype = radius.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    half_pi = jnp.asarray(0.5 * math.pi, dtype=dtype)
    height = two * half_height
    slant = safe_norm(jnp.stack((radius, height)), axis=-1)
    valid_slant = slant > zero
    safe_slant = jnp.where(valid_slant, slant, one)
    sin_alpha = jnp.where(valid_slant, radius / safe_slant, zero)
    cos_alpha = jnp.where(valid_slant, height / safe_slant, one)
    alpha = jnp.arctan2(sin_alpha, cos_alpha)

    v_a, m1_a_l, m2_a_l, izz_a = _revolved_arc_moments(radius, margin, -half_pi, alpha)
    m1_a, m2_a = _shift_axial_moments(v_a, m1_a_l, m2_a_l, -half_height)

    r_bot = radius + margin * cos_alpha
    r_top = margin * cos_alpha
    z_bot = -half_height + margin * sin_alpha
    v_b, m1_b, m2_b, izz_b = _frustum_moments(r_bot, r_top, height, z_bot)

    v_c, m1_c_l, m2_c_l, izz_c = _revolved_arc_moments(zero, margin, alpha, half_pi)
    m1_c, m2_c = _shift_axial_moments(v_c, m1_c_l, m2_c_l, half_height)

    volume = v_a + v_b + v_c
    m1_tot = m1_a + m1_b + m1_c
    m2_tot = m2_a + m2_b + m2_c
    izz = izz_a + izz_b + izz_c

    pos_vol = volume > zero
    safe_vol = jnp.where(pos_vol, volume, one)
    zc = jnp.where(pos_vol, m1_tot / safe_vol, zero)
    jz_com = jnp.maximum(m2_tot - volume * zc * zc, zero)
    ixx = jnp.asarray(0.5, dtype=dtype) * izz + jz_com
    centroid = jnp.stack((zero, zero, zc))
    inertia = jnp.diag(jnp.stack((ixx, ixx, izz)))
    return GeometryMassProperties(volume, centroid, inertia)


_ELLIPSOID_GL_X, _ELLIPSOID_GL_W = np.polynomial.legendre.leggauss(32)
_ELLIPSOID_T_UNIT: tuple[float, ...] = tuple(
    float(0.5 * (x + 1.0)) for x in _ELLIPSOID_GL_X
)
_ELLIPSOID_W_UNIT: tuple[float, ...] = tuple(float(0.5 * w) for w in _ELLIPSOID_GL_W)


def _spherical_triangle_moments(
    a: Array, b: Array, c: Array, /
) -> tuple[Array, Array, Array]:
    """Exact closed-form (I0=Omega, I1=int w dOmega, I2=int w w^T dOmega) on S^2."""
    dtype = a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    det_abc = jnp.dot(a, jnp.cross(b, c))
    det_pos = jnp.maximum(det_abc, zero)
    ab = jnp.dot(a, b)
    bc = jnp.dot(b, c)
    ca = jnp.dot(c, a)
    omega = jnp.asarray(2.0, dtype=dtype) * jnp.arctan2(det_pos, one + ab + bc + ca)

    def edge_contrib(u: Array, v: Array) -> tuple[Array, Array]:
        cross_uv = jnp.cross(u, v)
        sin_uv = safe_norm(cross_uv, axis=-1)
        cos_uv = jnp.dot(u, v)
        arc_uv = jnp.arctan2(sin_uv, cos_uv)
        pos_sin = sin_uv > jnp.sqrt(tiny)
        sinc_inv = jnp.where(pos_sin, arc_uv / jnp.where(pos_sin, sin_uv, one), one)
        vec_term = sinc_inv * cross_uv
        denom = jnp.maximum(one + cos_uv, eps)
        mat_term = (cross_uv[:, None] * (u + v)[None, :]) / denom
        return vec_term, mat_term

    v_ab, m_ab = edge_contrib(a, b)
    v_bc, m_bc = edge_contrib(b, c)
    v_ca, m_ca = edge_contrib(c, a)
    valid = det_abc > zero
    i0 = jnp.where(valid, omega, zero)
    i1 = jnp.where(valid, jnp.asarray(0.5, dtype=dtype) * (v_ab + v_bc + v_ca), zero)
    i2_raw = (omega / jnp.asarray(3.0, dtype=dtype)) * jnp.eye(3, dtype=dtype) + (
        (m_ab + m_bc + m_ca) / jnp.asarray(3.0, dtype=dtype)
    )
    i2 = jnp.where(
        valid,
        jnp.asarray(0.5, dtype=dtype) * (i2_raw + i2_raw.T),
        jnp.zeros((3, 3), dtype=dtype),
    )
    return i0, i1, i2


def _polytope_steiner_shell_moments(
    rel_verts: Array,
    faces: Array,
    unit_n: Array,
    face_areas: Array,
    face_valid: Array,
    margin: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Exact Steiner/Weyl tube (V, M1, C) of face prisms, edge wedges, and vertex cones."""
    dtype = rel_verts.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    m = margin
    m2 = m * m
    m3 = m2 * m
    m4 = m3 * m
    m5 = m4 * m
    num_verts = rel_verts.shape[0]
    num_faces = faces.shape[0]

    a = rel_verts[faces[:, 0]]
    b = rel_verts[faces[:, 1]]
    c = rel_verts[faces[:, 2]]

    # 1. Triangular face prisms along outward face normals.
    c_f = (a + b + c) / jnp.asarray(3.0, dtype=dtype)
    s_f = a + b + c
    tri_cov = (
        a[:, :, None] * a[:, None, :]
        + b[:, :, None] * b[:, None, :]
        + c[:, :, None] * c[:, None, :]
        + s_f[:, :, None] * s_f[:, None, :]
    ) * (face_areas / jnp.asarray(12.0, dtype=dtype))[:, None, None]
    v_faces = m * jnp.sum(face_areas)
    m1_faces = jnp.sum(
        (m * face_areas)[:, None] * c_f
        + (jnp.asarray(0.5, dtype=dtype) * m2 * face_areas)[:, None] * unit_n,
        axis=0,
    )
    c_faces = jnp.sum(
        m * tri_cov
        + (jnp.asarray(0.5, dtype=dtype) * m2 * face_areas)[:, None, None]
        * (c_f[:, :, None] * unit_n[:, None, :] + unit_n[:, :, None] * c_f[:, None, :])
        + (m3 / jnp.asarray(3.0, dtype=dtype) * face_areas)[:, None, None]
        * (unit_n[:, :, None] * unit_n[:, None, :]),
        axis=0,
    )

    # Directed half-edges (u -> v) and twin-face matching.
    e_u = faces.reshape((-1,))
    e_v = jnp.roll(faces, -1, axis=1).reshape((-1,))
    e_face = jnp.repeat(jnp.arange(num_faces, dtype=jnp.int32), 3)
    is_twin = (e_u[None, :] == e_v[:, None]) & (e_v[None, :] == e_u[:, None])
    has_twin = jnp.any(is_twin, axis=1)
    twin_k = jnp.argmax(is_twin, axis=1)
    f1 = e_face
    f2 = e_face[twin_k]
    edge_valid = has_twin & face_valid[f1] & face_valid[f2]

    # 2. Dihedral cylindrical wedges (counted once per undirected edge via f1 < f2).
    keep_edge = edge_valid & (f1 < f2)
    p0 = rel_verts[e_u]
    p1 = rel_verts[e_v]
    edge_vec = p1 - p0
    edge_len = safe_norm(edge_vec, axis=-1)
    pos_len = edge_len > zero
    t_hat = edge_vec / jnp.where(pos_len, edge_len, one)[:, None]
    n1 = unit_n[f1]
    n2 = unit_n[f2]
    out_dir = jnp.cross(t_hat, n1)
    sin_th = jnp.maximum(jnp.sum(n2 * out_dir, axis=-1), zero)
    cos_th = jnp.sum(n1 * n2, axis=-1)
    theta = jnp.where(keep_edge & pos_len, jnp.arctan2(sin_th, cos_th), zero)
    half_th = jnp.asarray(0.5, dtype=dtype) * theta
    u_hat = jnp.cos(half_th)[:, None] * n1 + jnp.sin(half_th)[:, None] * out_dir
    v_hat = -jnp.sin(half_th)[:, None] * n1 + jnp.cos(half_th)[:, None] * out_dir

    a_sec = jnp.asarray(0.5, dtype=dtype) * theta * m2
    s_first = (jnp.asarray(2.0 / 3.0, dtype=dtype) * m3) * jnp.sin(half_th)
    sin_full = jnp.sin(theta)
    s_uu = (m4 / jnp.asarray(8.0, dtype=dtype)) * (theta + sin_full)
    s_vv = (m4 / jnp.asarray(8.0, dtype=dtype)) * (theta - sin_full)

    q_m = jnp.asarray(0.5, dtype=dtype) * (p0 + p1)
    q_cov = (
        p0[:, :, None] * p0[:, None, :] + p1[:, :, None] * p1[:, None, :]
    ) / jnp.asarray(3.0, dtype=dtype) + (
        p0[:, :, None] * p1[:, None, :] + p1[:, :, None] * p0[:, None, :]
    ) / jnp.asarray(6.0, dtype=dtype)

    eff_len = jnp.where(keep_edge & pos_len, edge_len, zero)
    v_edges = jnp.sum(eff_len * a_sec)
    m1_edges = jnp.sum(
        eff_len[:, None] * (a_sec[:, None] * q_m + s_first[:, None] * u_hat),
        axis=0,
    )
    c_edges = jnp.sum(
        eff_len[:, None, None]
        * (
            a_sec[:, None, None] * q_cov
            + s_first[:, None, None]
            * (q_m[:, :, None] * u_hat[:, None, :] + u_hat[:, :, None] * q_m[:, None, :])
            + s_uu[:, None, None] * (u_hat[:, :, None] * u_hat[:, None, :])
            + s_vv[:, None, None] * (v_hat[:, :, None] * v_hat[:, None, :])
        ),
        axis=0,
    )

    # 3. Vertex spherical cones via exact half-edge normal-cone triangulation.
    v_n_sum = jnp.zeros((num_verts, 3), dtype=dtype)
    weighted_n = jnp.where(face_valid[:, None], unit_n, zero)
    v_n_sum = v_n_sum.at[faces[:, 0]].add(weighted_n)
    v_n_sum = v_n_sum.at[faces[:, 1]].add(weighted_n)
    v_n_sum = v_n_sum.at[faces[:, 2]].add(weighted_n)
    v_n_ref, _ = _safe_unit_direction(v_n_sum)

    i0_k, i1_k, i2_k = jax.vmap(_spherical_triangle_moments)(v_n_ref[e_u], n2, n1)
    ev_f = edge_valid.astype(dtype)
    i0_k = i0_k * ev_f
    i1_k = i1_k * ev_f[:, None]
    i2_k = i2_k * ev_f[:, None, None]
    pv = rel_verts[e_u]
    c3 = m3 / jnp.asarray(3.0, dtype=dtype)
    c4 = jnp.asarray(0.25, dtype=dtype) * m4
    c5 = jnp.asarray(0.2, dtype=dtype) * m5
    v_verts = c3 * jnp.sum(i0_k)
    m1_verts = jnp.sum(
        (c3 * i0_k)[:, None] * pv + c4 * i1_k,
        axis=0,
    )
    c_verts = jnp.sum(
        (c3 * i0_k)[:, None, None] * (pv[:, :, None] * pv[:, None, :])
        + c4 * (pv[:, :, None] * i1_k[:, None, :] + i1_k[:, :, None] * pv[:, None, :])
        + c5 * i2_k,
        axis=0,
    )

    return (
        v_faces + v_edges + v_verts,
        m1_faces + m1_edges + m1_verts,
        c_faces + c_edges + c_verts,
    )


def _polytope_mass_properties(
    vertices: Array, faces: Array, margin: Array, /
) -> GeometryMassProperties:
    """Exact Steiner/Weyl tube mass properties for a Minkowski-rounded convex polytope."""
    dtype = vertices.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    origin = jnp.mean(vertices, axis=0)
    rel_verts = vertices - origin[None, :]
    a0 = rel_verts[faces[:, 0]]
    b0 = rel_verts[faces[:, 1]]
    c0 = rel_verts[faces[:, 2]]
    dv_raw = jnp.sum(a0 * jnp.cross(b0, c0), axis=-1) / jnp.asarray(6.0, dtype=dtype)
    vol_raw = jnp.sum(dv_raw)
    flip_winding = vol_raw < zero
    oriented_faces = jnp.where(
        flip_winding,
        jnp.stack((faces[:, 0], faces[:, 2], faces[:, 1]), axis=-1),
        faces,
    )

    a = rel_verts[oriented_faces[:, 0]]
    b = rel_verts[oriented_faces[:, 1]]
    c = rel_verts[oriented_faces[:, 2]]
    cross_f = jnp.cross(b - a, c - a)
    cross_norm = safe_norm(cross_f, axis=-1)
    face_valid = cross_norm > jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    face_areas = jnp.where(face_valid, jnp.asarray(0.5, dtype=dtype) * cross_norm, zero)
    unit_n = jnp.where(
        face_valid[:, None],
        cross_f / jnp.where(face_valid, cross_norm, one)[:, None],
        zero,
    )

    dv = jnp.sum(a * jnp.cross(b, c), axis=-1) / jnp.asarray(6.0, dtype=dtype)
    vol_core = jnp.maximum(jnp.sum(dv), zero)
    m1_core = jnp.sum(dv[:, None] * (a + b + c), axis=0) / jnp.asarray(4.0, dtype=dtype)
    s_tet = a + b + c
    cov_per_tet = (
        a[:, :, None] * a[:, None, :]
        + b[:, :, None] * b[:, None, :]
        + c[:, :, None] * c[:, None, :]
        + s_tet[:, :, None] * s_tet[:, None, :]
    )
    cov_core = jnp.sum(
        (dv / jnp.asarray(20.0, dtype=dtype))[:, None, None] * cov_per_tet,
        axis=0,
    )

    v_shell, m1_shell, cov_shell = _polytope_steiner_shell_moments(
        rel_verts, oriented_faces, unit_n, face_areas, face_valid, margin
    )

    total_vol = vol_core + v_shell
    total_m1 = m1_core + m1_shell
    total_cov = cov_core + cov_shell
    pos_vol = total_vol > zero
    safe_vol = jnp.where(pos_vol, total_vol, one)
    centroid_rel = jnp.where(pos_vol, total_m1 / safe_vol, zero)
    centroid = origin + centroid_rel
    cov_com = total_cov - total_vol * (centroid_rel[:, None] * centroid_rel[None, :])
    cov_com = jnp.asarray(0.5, dtype=dtype) * (cov_com + cov_com.T)
    inertia_total = jnp.trace(cov_com) * jnp.eye(3, dtype=dtype) - cov_com

    pi = jnp.asarray(math.pi, dtype=dtype)
    sphere_vol = jnp.asarray(4.0 / 3.0, dtype=dtype) * pi * margin * margin * margin
    sphere_inertia = (
        jnp.asarray(0.4, dtype=dtype)
        * sphere_vol
        * margin
        * margin
        * jnp.eye(3, dtype=dtype)
    )
    volume = jnp.where(pos_vol, total_vol, sphere_vol)
    inertia = jnp.where(pos_vol, inertia_total, sphere_inertia)
    return GeometryMassProperties(volume, centroid, inertia)


def _ellipsoid_1d_quadrature_bundle(
    weights_a: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Build 4-segment piecewise Gauss-Legendre 1D quadrature for ellipsoid moments."""
    dtype = weights_a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    t_unit = jnp.asarray(_ELLIPSOID_T_UNIT, dtype=dtype)
    w_unit = jnp.asarray(_ELLIPSOID_W_UNIT, dtype=dtype)
    log_t = jnp.log(t_unit)
    log_w = jnp.log(w_unit)
    log_2 = jnp.asarray(math.log(2.0), dtype=dtype)

    # Integral is invariant to breakpoints b = sort(1 / A); stop_gradient avoids sort kinks.
    b = jax.lax.stop_gradient(jnp.sort(jnp.asarray(1.0, dtype=dtype) / weights_a))
    log_b0, log_b1, log_b2 = jnp.log(b[0]), jnp.log(b[1]), jnp.log(b[2])
    lr1 = jnp.maximum(log_b1 - log_b0, zero)
    lr2 = jnp.maximum(log_b2 - log_b1, zero)

    log_lam1 = log_b0 + jnp.asarray(2.0, dtype=dtype) * log_t
    log_dlam1 = log_2 + log_b0 + log_t + log_w
    scale1 = jnp.ones_like(t_unit)

    log_lam2 = log_b0 + lr1 * t_unit
    log_dlam2 = log_lam2 + log_w
    scale2 = jnp.broadcast_to(lr1, t_unit.shape)

    log_lam3 = log_b1 + lr2 * t_unit
    log_dlam3 = log_lam3 + log_w
    scale3 = jnp.broadcast_to(lr2, t_unit.shape)

    log_lam4 = log_b2 - jnp.asarray(2.0, dtype=dtype) * log_t
    log_dlam4 = log_2 + log_b2 - jnp.asarray(3.0, dtype=dtype) * log_t + log_w
    scale4 = jnp.ones_like(t_unit)

    log_lam = jnp.concatenate((log_lam1, log_lam2, log_lam3, log_lam4))
    log_dlam = jnp.concatenate((log_dlam1, log_dlam2, log_dlam3, log_dlam4))
    seg_scale = jnp.concatenate((scale1, scale2, scale3, scale4))

    log_a = jnp.log(weights_a)
    log_one_plus = jnp.logaddexp(zero, log_lam[:, None] + log_a[None, :])
    log_base = jnp.asarray(-0.5, dtype=dtype) * jnp.sum(log_one_plus, axis=-1)
    inv_factor = jnp.exp(-log_one_plus)
    return log_lam, log_dlam + log_base, seg_scale, inv_factor


def _rounded_ellipsoid_mass_properties(
    radii: Array, margin: Array, /
) -> GeometryMassProperties:
    """Exact Steiner/Weyl tube mass properties for ``E(a, b, c) ⊕ B(0, margin)``."""
    dtype = radii.dtype
    pi = jnp.asarray(math.pi, dtype=dtype)
    r2 = radii * radii
    r_inv2 = jnp.asarray(1.0, dtype=dtype) / r2
    vol_abc = radii[0] * radii[1] * radii[2]
    v0 = jnp.asarray(4.0 / 3.0, dtype=dtype) * pi * vol_abc
    w_curv = r2 * (jnp.sum(r2) - r2)
    diag_mult = jnp.ones((3, 3), dtype=dtype) + jnp.asarray(2.0, dtype=dtype) * jnp.eye(
        3, dtype=dtype
    )

    def vec1_for_s(
        log_lam: Array,
        log_wt_base: Array,
        seg_scale: Array,
        inv_factor: Array,
        s_val: float,
    ) -> Array:
        wt = seg_scale * jnp.exp(
            jnp.asarray(s_val - 1.0, dtype=dtype) * log_lam + log_wt_base
        )
        c1 = jnp.asarray(
            2.0
            * math.gamma(1.5)
            * math.gamma(0.5)
            * math.gamma(0.5)
            / (math.gamma(s_val) * math.gamma(2.5 - s_val)),
            dtype=dtype,
        )
        return c1 * (wt @ inv_factor)

    def mat2_for_s(
        log_lam: Array,
        log_wt_base: Array,
        seg_scale: Array,
        inv_factor: Array,
        s_val: float,
    ) -> Array:
        wt = seg_scale * jnp.exp(
            jnp.asarray(s_val - 1.0, dtype=dtype) * log_lam + log_wt_base
        )
        c2 = jnp.asarray(
            2.0
            * math.gamma(1.5)
            * math.gamma(1.5)
            * math.gamma(0.5)
            / (math.gamma(s_val) * math.gamma(3.5 - s_val)),
            dtype=dtype,
        )
        return c2 * diag_mult * (inv_factor.T @ (wt[:, None] * inv_factor))

    ll_inv, lwb_inv, sc_inv, inv_f_inv = _ellipsoid_1d_quadrature_bundle(r_inv2)
    v_inv_05 = vec1_for_s(ll_inv, lwb_inv, sc_inv, inv_f_inv, 0.5)
    m_inv_05 = mat2_for_s(ll_inv, lwb_inv, sc_inv, inv_f_inv, 0.5)

    ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd = _ellipsoid_1d_quadrature_bundle(r2)
    v_fwd_05 = vec1_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 0.5)
    v_fwd_10 = vec1_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 1.0)
    v_fwd_15 = vec1_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 1.5)
    m_fwd_15 = mat2_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 1.5)
    m_fwd_20 = mat2_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 2.0)
    m_fwd_25 = mat2_for_s(ll_fwd, lwb_fwd, sc_fwd, inv_f_fwd, 2.5)

    m = margin
    m2 = m * m
    m3 = m2 * m
    m4 = m3 * m
    m5 = m4 * m
    surf_area = vol_abc * jnp.dot(r_inv2, v_inv_05)
    mean_curv_int = jnp.asarray(0.5, dtype=dtype) * jnp.dot(w_curv, v_fwd_15)
    volume = (
        v0
        + surf_area * m
        + mean_curv_int * m2
        + jnp.asarray(4.0 / 3.0, dtype=dtype) * pi * m3
    )

    int_p2_da = vol_abc * r2 * (m_inv_05 @ r_inv2)
    int_pn_da = jnp.broadcast_to(v0, (3,))
    int_n2_da = vol_abc * r_inv2 * v_inv_05
    int_p2_h = jnp.asarray(0.5, dtype=dtype) * (r2 * r2) * (m_fwd_25 @ w_curv)
    int_pn_h = jnp.asarray(0.5, dtype=dtype) * r2 * (m_fwd_20 @ w_curv)
    int_n2_h = jnp.asarray(0.5, dtype=dtype) * (m_fwd_15 @ w_curv)
    int_p2_k = (r2 * r2) * v_fwd_10
    int_pn_k = r2 * v_fwd_05
    int_n2_k = jnp.asarray(4.0 / 3.0, dtype=dtype) * pi

    third = jnp.asarray(1.0 / 3.0, dtype=dtype)
    j_vec = (
        jnp.asarray(0.2, dtype=dtype) * v0 * r2
        + int_p2_da * m
        + (int_p2_h + int_pn_da) * m2
        + (
            int_p2_k * third
            + jnp.asarray(4.0 / 3.0, dtype=dtype) * int_pn_h
            + int_n2_da * third
        )
        * m3
        + jnp.asarray(0.5, dtype=dtype) * (int_pn_k + int_n2_h) * m4
        + jnp.asarray(0.2, dtype=dtype) * int_n2_k * m5
    )
    inertia = jnp.diag(
        jnp.stack((j_vec[1] + j_vec[2], j_vec[0] + j_vec[2], j_vec[0] + j_vec[1]))
    )
    return GeometryMassProperties(volume, jnp.zeros((3,), dtype=dtype), inertia)


@checked
def convex_core_mass_properties(
    parameters: ConvexCoreParameters, /
) -> GeometryMassProperties:
    """Compute exact closed-form unit-density volume, centroid, and COM inertia."""
    dtype = parameters.half_extents.dtype
    he = parameters.half_extents
    m = parameters.margin
    zero = jnp.asarray(0.0, dtype=dtype)
    pi = jnp.asarray(math.pi, dtype=dtype)

    match parameters.kind:
        case "point":
            volume = jnp.asarray(4.0 / 3.0, dtype=dtype) * pi * m * m * m
            inertia = (
                jnp.asarray(0.4, dtype=dtype) * volume * m * m * jnp.eye(3, dtype=dtype)
            )
            return GeometryMassProperties(volume, jnp.zeros((3,), dtype=dtype), inertia)
        case "segment":
            return _rounded_cylinder_mass_properties(zero, he[2], m)
        case "box":
            return _rounded_box_mass_properties(he, m)
        case "ellipsoid":
            return _rounded_ellipsoid_mass_properties(he, m)
        case "cylinder":
            return _rounded_cylinder_mass_properties(he[0], he[2], m)
        case "cone":
            return _rounded_cone_mass_properties(he[0], he[2], m)
        case "polytope":
            if parameters.vertices is None or parameters.faces is None:
                raise ValueError("Polytope mass properties require vertices and faces.")
            return _polytope_mass_properties(parameters.vertices, parameters.faces, m)
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# Exact core closest-point & signed-distance evaluation for ConvexCoreGeometry
# ---------------------------------------------------------------------------


def _solve_ellipsoid_shifted_root(rz: Array, delta: Array, z_min: Array, /) -> Array:
    """Solve ``sum((rz_i / (u + delta_i))^2) = 1`` for ``u > 0`` via safeguarded Newton."""
    dtype = rz.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    u_lo = jnp.maximum(z_min, tiny)
    u_hi = jnp.maximum(safe_norm(rz, axis=-1), u_lo)

    def root_step(
        _: int, state: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        lo, hi, u = state
        denom = u + delta
        safe_d = jnp.where(denom > tiny, denom, one)
        ratio = rz / safe_d
        ratio2 = ratio * ratio
        g = jnp.sum(ratio2) - one
        gp = -two * jnp.sum(ratio2 / safe_d)
        lo_next = jnp.where(g > zero, u, lo)
        hi_next = jnp.where(g <= zero, u, hi)
        gp_ok = jnp.isfinite(gp) & (jnp.abs(gp) > eps * eps)
        newton_u = u - g / jnp.where(gp_ok, gp, -one)
        inside = jnp.isfinite(newton_u) & (newton_u > lo_next) & (newton_u < hi_next)
        wide = hi_next > jnp.asarray(16.0, dtype=dtype) * jnp.maximum(lo_next, tiny)
        fallback = jnp.where(
            wide,
            jnp.sqrt(lo_next * hi_next),
            jnp.asarray(0.5, dtype=dtype) * (lo_next + hi_next),
        )
        return lo_next, hi_next, jnp.where(inside, newton_u, fallback)

    u_init = jnp.where(
        u_hi > jnp.asarray(16.0, dtype=dtype) * u_lo,
        jnp.sqrt(u_lo * u_hi),
        jnp.asarray(0.5, dtype=dtype) * (u_lo + u_hi),
    )
    _, _, u_star = jax.lax.fori_loop(0, 64, root_step, (u_lo, u_hi, u_init))
    return u_star


def _closest_point_ellipsoid_single(
    point: Array, radii: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Exact closest point on an ellipsoid via Eberly's reduced-plane + shifted-root method."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    signs = _signed_unit(point)
    y = jnp.abs(point)
    r2 = radii * radii

    # Sort axes so rs[0] >= rs[1] >= rs[2] > 0.
    order = jnp.argsort(-radii)
    inv_order = jnp.argsort(order)
    rs = radii[order]
    ys = y[order]
    zs = ys / rs

    # Dimensionless ratios relative to smallest semi-axis rs[2].
    ratio_3d = (rs / rs[2]) ** 2
    delta_3d = jnp.maximum(ratio_3d - one, zero)
    rz_3d = ratio_3d * zs

    # Case A: y_2 > 0 (off symmetry plane z_2 == 0).
    z2_pos = zs[2] > tiny
    u3 = _solve_ellipsoid_shifted_root(rz_3d, delta_3d, jnp.where(z2_pos, zs[2], one))
    x_case_a = (ratio_3d * ys) / jnp.maximum(u3 + delta_3d, tiny)

    # Case B1: y_2 == 0 and point lies strictly inside the 2D evolute disk on plane y_2 == 0.
    delta_tol = jnp.asarray(64.0, dtype=dtype) * eps
    d0_pos = delta_3d[0] > delta_tol
    d1_pos = delta_3d[1] > delta_tol
    equal_axis_clear = (d0_pos | (zs[0] <= tiny)) & (d1_pos | (zs[1] <= tiny))
    x0_b1 = jnp.where(
        d0_pos, ratio_3d[0] * ys[0] / jnp.where(d0_pos, delta_3d[0], one), zero
    )
    x1_b1 = jnp.where(
        d1_pos, ratio_3d[1] * ys[1] / jnp.where(d1_pos, delta_3d[1], one), zero
    )
    disc_b1 = (x0_b1 / rs[0]) ** 2 + (x1_b1 / rs[1]) ** 2
    use_b1 = (~z2_pos) & equal_axis_clear & (disc_b1 < one)
    x2_b1 = rs[2] * jnp.sqrt(jnp.maximum(one - disc_b1, zero))
    x_case_b1 = jnp.stack((x0_b1, x1_b1, x2_b1))

    # Case B2: y_2 == 0 and x_2 == 0 -> exact reduced 2D ellipse (rs[0], rs[1]).
    z1_pos = zs[1] > tiny
    r01 = (rs[0] / rs[1]) ** 2
    d01 = jnp.maximum(r01 - one, zero)
    rz_2d = jnp.stack((r01 * zs[0], zs[1], zero))
    delta_2d = jnp.stack((d01, zero, one))
    u2 = _solve_ellipsoid_shifted_root(rz_2d, delta_2d, jnp.where(z1_pos, zs[1], one))
    x_case_b2a = jnp.stack(
        (
            (r01 * ys[0]) / jnp.maximum(u2 + d01, tiny),
            ys[1] / jnp.maximum(u2, tiny),
            zero,
        )
    )
    # Case B2b: y_1 == 0, y_2 == 0, not in evolute disk -> vertex (rs[0], 0, 0).
    x_case_b2b = jnp.stack((rs[0], zero, zero))
    x_case_b2 = jnp.where(z1_pos, x_case_b2a, x_case_b2b)

    xs = jnp.where(z2_pos, x_case_a, jnp.where(use_b1, x_case_b1, x_case_b2))
    xs_unsorted = xs[inv_order]
    closest_core = signs * xs_unsorted
    grad_surface = closest_core / r2
    normal, _ = _safe_unit_direction(grad_surface)
    inside = jnp.sum((point / radii) ** 2) < one
    dist = safe_norm(point - closest_core, axis=-1)
    signed = jnp.where(inside, -dist, dist)
    coord_tol = jnp.asarray(64.0, dtype=dtype) * eps * jnp.maximum(rs[0], one)
    in_cut_locus = (
        inside & (ys[2] <= coord_tol) & equal_axis_clear & (disc_b1 < one - delta_tol)
    )
    unique = (~in_cut_locus) & (safe_norm(point, axis=-1) > coord_tol)
    return closest_core, signed, normal, unique


def _closest_point_cone_single(
    point: Array, radius: Array, half_height: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Exact closest point on a z-aligned core cone."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    height = two * half_height
    rho = safe_norm(point[:2], axis=-1)
    nonzero_xy = rho > zero
    safe_rho = jnp.where(nonzero_xy, rho, one)
    r_xy = jnp.where(nonzero_xy, point[:2] / safe_rho, jnp.stack((one, zero)))

    # Project (rho, z) onto slant segment (0, h) -> (r, -h).
    q = jnp.stack((rho, point[2]))
    a = jnp.stack((zero, half_height))
    b = jnp.stack((radius, -half_height))
    ab = b - a
    ab2 = jnp.dot(ab, ab)
    t_slant = jnp.clip(jnp.dot(q - a, ab) / jnp.where(ab2 > zero, ab2, one), zero, one)
    p_slant = a + t_slant * ab
    d_slant = safe_norm(q - p_slant, axis=-1)

    # Project (rho, z) onto base segment (0, -h) -> (r, -h).
    p_base = jnp.stack((jnp.clip(rho, zero, radius), -half_height))
    d_base = safe_norm(q - p_base, axis=-1)

    slant_wins = d_slant <= d_base
    p2d = jnp.where(slant_wins, p_slant, p_base)
    dist = jnp.where(slant_wins, d_slant, d_base)
    inside = (point[2] >= -half_height) & (
        height * rho + radius * (point[2] - half_height) <= zero
    )
    signed = jnp.where(inside, -dist, dist)
    closest = jnp.stack((p2d[0] * r_xy[0], p2d[0] * r_xy[1], p2d[1]))

    slant_len = safe_norm(jnp.stack((radius, height)), axis=-1)
    safe_slant = jnp.where(slant_len > zero, slant_len, one)
    slant_n = jnp.stack(
        (
            height / safe_slant * r_xy[0],
            height / safe_slant * r_xy[1],
            radius / safe_slant,
        )
    )
    base_n = jnp.stack((zero, zero, -one))
    fallback_n = jnp.where(slant_wins, slant_n, base_n)
    diff = jnp.where(inside, closest - point, point - closest)
    diff_norm = safe_norm(diff, axis=-1)
    normal = jnp.where(
        diff_norm > jnp.asarray(1.0e-12, dtype=dtype),
        diff / jnp.where(diff_norm > zero, diff_norm, one),
        fallback_n,
    )
    unique = (~inside) | (jnp.abs(d_slant - d_base) > jnp.asarray(1.0e-10, dtype=dtype))
    return closest, signed, normal, unique


def _closest_point_triangle_single(
    point: Array, v0: Array, v1: Array, v2: Array, /
) -> tuple[Array, Array]:
    """Exact closest point on one 3D triangle and squared distance."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    e0 = v1 - v0
    e1 = v2 - v0
    v = point - v0
    d00 = jnp.dot(e0, e0)
    d01 = jnp.dot(e0, e1)
    d11 = jnp.dot(e1, e1)
    d20 = jnp.dot(v, e0)
    d21 = jnp.dot(v, e1)
    det = d00 * d11 - d01 * d01
    nondeg = det > jnp.asarray(1.0e-24, dtype=dtype)
    safe_det = jnp.where(nondeg, det, one)
    b1 = (d11 * d20 - d01 * d21) / safe_det
    b2 = (d00 * d21 - d01 * d20) / safe_det
    b0 = one - b1 - b2
    face_ok = nondeg & (b0 >= zero) & (b1 >= zero) & (b2 >= zero)
    p_face = b0 * v0 + b1 * v1 + b2 * v2

    def seg(pa: Array, pb: Array) -> Array:
        ab = pb - pa
        ab2 = jnp.dot(ab, ab)
        t = jnp.clip(jnp.dot(point - pa, ab) / jnp.where(ab2 > zero, ab2, one), zero, one)
        return pa + t * ab

    p_e0 = seg(v0, v1)
    p_e1 = seg(v1, v2)
    p_e2 = seg(v2, v0)
    cands = jnp.stack((p_face, p_e0, p_e1, p_e2), axis=0)
    dists2 = jnp.sum((cands - point[None, :]) ** 2, axis=-1)
    big = jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    dists2 = dists2.at[0].set(jnp.where(face_ok, dists2[0], big))
    idx = jnp.argmin(dists2)
    return cands[idx], dists2[idx]


def _closest_point_polytope_single(
    point: Array, vertices: Array, faces: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Exact closest point on a closed convex polytope."""
    dtype = point.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    raw_n = jnp.cross(v1 - v0, v2 - v0)
    n_norm = safe_norm(raw_n, axis=-1)
    valid = n_norm > jnp.asarray(1.0e-12, dtype=dtype)
    unit_n = raw_n / jnp.where(valid, n_norm, one)[:, None]
    plane_signed = jnp.sum((point[None, :] - v0) * unit_n, axis=-1)
    plane_signed_masked = jnp.where(
        valid, plane_signed, jnp.asarray(-jnp.inf, dtype=dtype)
    )
    max_plane = jnp.max(plane_signed_masked)
    inside = max_plane <= zero

    # Inside: nearest supporting hyperplane gives exact SDF and closest point.
    best_in_f = jnp.argmax(plane_signed_masked)
    in_normal = unit_n[best_in_f]
    in_closest = point - max_plane * in_normal

    # Outside: minimum over triangulated faces.
    tri_pts, tri_d2 = jax.vmap(
        lambda a, b, c: _closest_point_triangle_single(point, a, b, c)
    )(v0, v1, v2)
    big = jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    tri_d2 = jnp.where(valid, tri_d2, big)
    best_out_f = jnp.argmin(tri_d2)
    out_closest = tri_pts[best_out_f]
    out_dist = jnp.sqrt(jnp.maximum(tri_d2[best_out_f], zero))
    out_diff = point - out_closest
    out_norm = safe_norm(out_diff, axis=-1)
    out_normal = jnp.where(
        out_norm > jnp.asarray(1.0e-12, dtype=dtype),
        out_diff / jnp.where(out_norm > zero, out_norm, one),
        unit_n[best_out_f],
    )

    closest = jnp.where(inside, in_closest, out_closest)
    signed = jnp.where(inside, max_plane, out_dist)
    normal = jnp.where(inside, in_normal, out_normal)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    dist_tol = jnp.maximum(
        jnp.asarray(1.0e-10, dtype=dtype), jnp.asarray(64.0, dtype=dtype) * eps
    )
    normal_tol = jnp.maximum(
        jnp.asarray(1.0e-8, dtype=dtype), jnp.asarray(64.0, dtype=dtype) * eps
    )
    near_best = valid & (plane_signed_masked >= max_plane - dist_tol)
    same_plane = (unit_n @ in_normal) >= (one - normal_tol)
    unique = (~inside) | jnp.all((~near_best) | same_plane)
    return closest, signed, normal, unique


def _closest_point_core_batch(
    parameters: ConvexCoreParameters, points: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Compute core ``(closest_core, signed_core, normal, unique)`` for ``(..., 3)`` points."""
    dtype = parameters.half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    he = parameters.half_extents
    leading = points.shape[:-1]
    flat = points.reshape((-1, 3))

    match parameters.kind:
        case "point":
            dist = safe_norm(flat, axis=-1)
            normal, nonzero = _safe_unit_direction(flat)
            closest = jnp.zeros_like(flat)
            return (
                closest.reshape(leading + (3,)),
                dist.reshape(leading),
                normal.reshape(leading + (3,)),
                nonzero.reshape(leading),
            )
        case "segment":
            zc = jnp.clip(flat[:, 2], -he[2], he[2])
            closest = jnp.stack((jnp.zeros_like(zc), jnp.zeros_like(zc), zc), axis=-1)
            diff = flat - closest
            dist = safe_norm(diff, axis=-1)
            normal, nonzero = _safe_unit_direction(diff)
            return (
                closest.reshape(leading + (3,)),
                dist.reshape(leading),
                normal.reshape(leading + (3,)),
                nonzero.reshape(leading),
            )
        case "box":

            def box_single(p: Array) -> tuple[Array, Array, Array, Array]:
                q = jnp.abs(p) - he
                out_mask = q > zero
                outside = jnp.any(out_mask)
                clipped = jnp.clip(p, -he, he)
                out_dist = safe_norm(jnp.maximum(q, zero), axis=-1)
                gaps = he - jnp.abs(p)
                in_axis = jnp.argmin(gaps).astype(jnp.int32)
                in_gap = gaps[in_axis]
                axis_mask = jnp.arange(3, dtype=jnp.int32) == in_axis
                in_face = _signed_unit(p) * he
                in_closest = jnp.where(axis_mask, in_face, p)
                closest = jnp.where(outside, clipped, in_closest)
                signed = jnp.where(outside, out_dist, -in_gap)
                diff = jnp.where(outside, p - closest, closest - p)
                diff_n = safe_norm(diff, axis=-1)
                fallback_n = jnp.where(axis_mask, _signed_unit(p), zero)
                normal = jnp.where(
                    diff_n > jnp.asarray(1.0e-12, dtype=dtype),
                    diff / jnp.where(diff_n > zero, diff_n, one),
                    fallback_n,
                )
                sorted_g = jnp.sort(gaps)
                tie_margin = sorted_g[1] - sorted_g[0]
                unique = outside | (tie_margin > jnp.asarray(1.0e-10, dtype=dtype))
                return closest, signed, normal, unique

            c, s, n, u = jax.vmap(box_single)(flat)
            return (
                c.reshape(leading + (3,)),
                s.reshape(leading),
                n.reshape(leading + (3,)),
                u.reshape(leading),
            )
        case "ellipsoid":
            c, s, n, u = jax.vmap(lambda p: _closest_point_ellipsoid_single(p, he))(flat)
            return (
                c.reshape(leading + (3,)),
                s.reshape(leading),
                n.reshape(leading + (3,)),
                u.reshape(leading),
            )
        case "cylinder":
            r = he[0]
            hh = he[2]
            rho = safe_norm(flat[:, :2], axis=-1)
            nonzero_xy = rho > zero
            safe_rho = jnp.where(nonzero_xy, rho, one)
            r_xy = jnp.where(
                nonzero_xy[:, None],
                flat[:, :2] / safe_rho[:, None],
                jnp.broadcast_to(jnp.stack((one, zero)), (flat.shape[0], 2)),
            )
            dr = rho - r
            dz = jnp.abs(flat[:, 2]) - hh
            outside = (dr > zero) | (dz > zero)
            out_rho = jnp.minimum(rho, r)
            out_z = jnp.clip(flat[:, 2], -hh, hh)
            out_closest = jnp.stack(
                (out_rho * r_xy[:, 0], out_rho * r_xy[:, 1], out_z), axis=-1
            )
            out_dist = safe_norm(
                jnp.stack((jnp.maximum(dr, zero), jnp.maximum(dz, zero)), axis=-1),
                axis=-1,
            )
            side_closer = dr >= dz
            in_closest = jnp.where(
                side_closer[:, None],
                jnp.stack((r * r_xy[:, 0], r * r_xy[:, 1], flat[:, 2]), axis=-1),
                jnp.stack(
                    (flat[:, 0], flat[:, 1], hh * _signed_unit(flat[:, 2])), axis=-1
                ),
            )
            in_signed = jnp.maximum(dr, dz)
            closest = jnp.where(outside[:, None], out_closest, in_closest)
            signed = jnp.where(outside, out_dist, in_signed)
            diff = jnp.where(outside[:, None], flat - closest, closest - flat)
            diff_n = safe_norm(diff, axis=-1)
            fallback_n = jnp.where(
                side_closer[:, None],
                jnp.stack((r_xy[:, 0], r_xy[:, 1], jnp.zeros_like(rho)), axis=-1),
                jnp.stack(
                    (jnp.zeros_like(rho), jnp.zeros_like(rho), _signed_unit(flat[:, 2])),
                    axis=-1,
                ),
            )
            normal = jnp.where(
                (diff_n > jnp.asarray(1.0e-12, dtype=dtype))[:, None],
                diff / jnp.where(diff_n > zero, diff_n, one)[:, None],
                fallback_n,
            )
            unique = outside | (jnp.abs(dr - dz) > jnp.asarray(1.0e-10, dtype=dtype))
            return (
                closest.reshape(leading + (3,)),
                signed.reshape(leading),
                normal.reshape(leading + (3,)),
                unique.reshape(leading),
            )
        case "cone":
            c, s, n, u = jax.vmap(lambda p: _closest_point_cone_single(p, he[0], he[2]))(
                flat
            )
            return (
                c.reshape(leading + (3,)),
                s.reshape(leading),
                n.reshape(leading + (3,)),
                u.reshape(leading),
            )
        case "polytope":
            if parameters.vertices is None or parameters.faces is None:
                raise ValueError("Polytope closest point requires vertices and faces.")
            verts_p = parameters.vertices
            faces_p = parameters.faces
            c, s, n, u = jax.vmap(
                lambda p: _closest_point_polytope_single(p, verts_p, faces_p)
            )(flat)
            return (
                c.reshape(leading + (3,)),
                s.reshape(leading),
                n.reshape(leading + (3,)),
                u.reshape(leading),
            )
        case _ as unreachable:
            assert_never(unreachable)


@final
class ConvexCoreGeometry(AbstractGeometryKernel):
    """Phydrax ``AbstractGeometryKernel`` for one Minkowski-rounded convex core.

    Satisfies ``SupportMapProvider``, ``MassPropertiesProvider``, and
    ``ClosestPointProvider`` with exact closed-form mass properties and exact
    Minkowski-offset signed distances across all seven primitive kinds.
    """

    parameters: ConvexCoreParameters
    source_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: ConvexCoreParameters,
        *,
        source_id: str | None = None,
    ) -> None:
        resolved_id = (
            canonical_identifier(source_id, "source_id")
            if source_id is not None
            else canonical_fingerprint(
                {
                    "kind": "convex-core-geometry",
                    "core_kind": parameters.kind,
                    "gauss_map": (
                        None
                        if parameters.gauss_map is None
                        else parameters.gauss_map.map_id
                    ),
                }
            )
        )
        self.parameters = parameters
        self.source_id = resolved_id

    @property
    def ambient_dimension(self) -> int:
        return 3

    @property
    def intrinsic_dimension(self) -> int:
        return 3

    @property
    def kind(self) -> GeometryKind:
        return GeometryKind.REGION

    @property
    def capabilities(self) -> frozenset[GeometryCapability]:
        return _CONVEX_CORE_CAPABILITIES

    @property
    def field_certificate(self) -> FieldCertificate:
        smooth = self.parameters.kind in ("point", "ellipsoid")
        return exact_signed_distance_certificate(smooth=smooth)

    def _check_points(self, points: Array, /) -> Array:
        pts = jnp.asarray(points, dtype=self.parameters.half_extents.dtype)
        if pts.ndim == 0 or pts.shape[-1] != 3:
            raise ValueError(
                f"points must have trailing dimension 3, got shape {pts.shape}."
            )
        return pts

    def closest_point(self, state: DesignState, points: Array, /) -> ClosestPointResult:
        del state
        pts = self._check_points(points)
        core_pt, core_signed, normal, unique = _closest_point_core_batch(
            self.parameters, pts
        )
        margin = self.parameters.margin
        closest = core_pt + margin * normal
        signed = core_signed - margin
        leading = pts.shape[:-1]
        regular = unique & jnp.all(jnp.isfinite(normal), axis=-1)
        reach_margin = jnp.where(
            regular,
            jnp.maximum(
                margin + jnp.minimum(core_signed, jnp.asarray(0.0, dtype=pts.dtype)),
                jnp.asarray(0.0, dtype=pts.dtype),
            ),
            jnp.asarray(0.0, dtype=pts.dtype),
        )
        return ClosestPointResult(
            closest_point=closest,
            normal_coordinate=signed,
            oriented_normal=normal,
            source_entity_id=jnp.zeros(leading, dtype=jnp.int32),
            unique=unique,
            regular=regular,
            margin=reach_margin,
            normal_coordinate_valid=regular,
            represented_geometry_id=self.source_id,
            physical_geometry_id=self.source_id,
            exact_to_physical=True,
        )

    def boundary_field(self, state: DesignState, points: Array, /) -> Array:
        del state
        pts = self._check_points(points)
        _, core_signed, _, _ = _closest_point_core_batch(self.parameters, pts)
        return core_signed - self.parameters.margin

    def contains(self, state: DesignState, points: Array, /) -> Array:
        return self.boundary_field(state, points) <= jnp.asarray(
            0.0, dtype=self.parameters.half_extents.dtype
        )

    def boundary_normal(self, state: DesignState, points: Array, /) -> Array:
        del state
        pts = self._check_points(points)
        _, _, normal, _ = _closest_point_core_batch(self.parameters, pts)
        return normal

    def support_map(self, state: DesignState, directions: Array, /) -> Array:
        del state
        return convex_core_support(self.parameters, directions, include_margin=True)

    def mass_properties(self, state: DesignState, /) -> GeometryMassProperties:
        del state
        return convex_core_mass_properties(self.parameters)

    def bounds(self, state: DesignState, /) -> Array:
        del state
        return convex_core_aabb(self.parameters)

    def measure(self, state: DesignState, /) -> Array:
        return self.mass_properties(state).volume

    def boundary_measure(self, state: DesignState, /) -> Array:
        del state
        raise NotImplementedError(
            "ConvexCoreGeometry does not advertise boundary_measure."
        )

    def sample_interior(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        plan: RejectionSamplingPlan | None = None,
    ) -> SamplingResult:
        del state, num_points, key, plan
        raise NotImplementedError(
            "ConvexCoreGeometry does not advertise interior sampling."
        )

    def sample_boundary(
        self,
        state: DesignState,
        num_points: int,
        /,
        *,
        key: PRNGKey,
    ) -> SamplingResult:
        del state, num_points, key
        raise NotImplementedError(
            "ConvexCoreGeometry does not advertise boundary sampling."
        )

    def boundary_atlas(self, state: DesignState, /) -> BoundaryAtlas:
        del state
        raise NotImplementedError(
            "ConvexCoreGeometry does not advertise a boundary atlas."
        )


# ---------------------------------------------------------------------------
# Fixed-capacity device pack for heterogeneous batches
# ---------------------------------------------------------------------------


@final
class ConvexCorePack(StrictModule, NonTrainableState):
    """Fixed-capacity device array payload for ``N`` heterogeneous convex cores."""

    __strict_contract__ = True

    count: Size[ConvexCoreDim] = eqx.field(static=True)
    kind_codes: Int32[ConvexCoreDim]
    half_extents: Float[ConvexCoreDim, Literal[3]]
    margins: Float[ConvexCoreDim]
    vertex_offsets: Int32[ConvexCoreDim]
    vertex_counts: Int32[ConvexCoreDim]
    face_offsets: Int32[ConvexCoreDim]
    face_counts: Int32[ConvexCoreDim]
    vertex_pool: Float[ConvexVertexDim, Literal[3]]
    face_pool: Int32[ConvexFaceDim, Literal[3]]
    max_vertices_per_polytope: int = eqx.field(static=True)
    max_faces_per_polytope: int = eqx.field(static=True)
    pack_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind_codes: ConvertibleToArray,
        half_extents: ConvertibleToArray,
        margins: ConvertibleToArray,
        vertex_offsets: ConvertibleToArray,
        vertex_counts: ConvertibleToArray,
        face_offsets: ConvertibleToArray,
        face_counts: ConvertibleToArray,
        vertex_pool: ConvertibleToArray,
        face_pool: ConvertibleToArray,
        *,
        max_vertices_per_polytope: int | None = None,
        max_faces_per_polytope: int | None = None,
    ) -> None:
        scope = Scope()
        codes = as_array(kind_codes, Int32[ConvexCoreDim], "kind_codes", scope=scope)
        he = as_array(
            half_extents, Float[ConvexCoreDim, Literal[3]], "half_extents", scope=scope
        )
        m = as_array(margins, Float[ConvexCoreDim], "margins", scope=scope).astype(
            he.dtype
        )
        v_off = as_array(
            vertex_offsets, Int32[ConvexCoreDim], "vertex_offsets", scope=scope
        )
        v_cnt = as_array(
            vertex_counts, Int32[ConvexCoreDim], "vertex_counts", scope=scope
        )
        f_off = as_array(face_offsets, Int32[ConvexCoreDim], "face_offsets", scope=scope)
        f_cnt = as_array(face_counts, Int32[ConvexCoreDim], "face_counts", scope=scope)
        v_pool = as_array(
            vertex_pool, Float[ConvexVertexDim, Literal[3]], "vertex_pool", scope=scope
        ).astype(he.dtype)
        f_pool = as_array(
            face_pool, Int32[ConvexFaceDim, Literal[3]], "face_pool", scope=scope
        )

        codes_host = np.asarray(jax.device_get(codes), dtype=np.int32)
        valid_codes = {int(c) for c in ConvexCoreKindCode}
        if any(int(c) not in valid_codes for c in codes_host):
            raise ValueError("kind_codes contain invalid ConvexCoreKindCode values.")
        v_off_h = np.asarray(jax.device_get(v_off), dtype=np.int32)
        v_cnt_h = np.asarray(jax.device_get(v_cnt), dtype=np.int32)
        f_off_h = np.asarray(jax.device_get(f_off), dtype=np.int32)
        f_cnt_h = np.asarray(jax.device_get(f_cnt), dtype=np.int32)
        if (
            np.any(v_off_h < 0)
            or np.any(v_cnt_h < 0)
            or np.any(v_off_h + v_cnt_h > v_pool.shape[0])
        ):
            raise ValueError("Polytope vertex slices exceed vertex_pool capacity.")
        if (
            np.any(f_off_h < 0)
            or np.any(f_cnt_h < 0)
            or np.any(f_off_h + f_cnt_h > f_pool.shape[0])
        ):
            raise ValueError("Polytope face slices exceed face_pool capacity.")

        inferred_max_v = int(np.max(v_cnt_h)) if v_cnt_h.size > 0 else 0
        inferred_max_f = int(np.max(f_cnt_h)) if f_cnt_h.size > 0 else 0
        if max_vertices_per_polytope is None:
            max_v = inferred_max_v
        else:
            if type(max_vertices_per_polytope) is bool or not isinstance(
                max_vertices_per_polytope, (int, np.integer)
            ):
                raise TypeError("max_vertices_per_polytope must be an integer or None.")
            req_v = int(max_vertices_per_polytope)
            if req_v < 0 or req_v < inferred_max_v:
                raise ValueError(
                    "max_vertices_per_polytope must be nonnegative and at least the "
                    f"largest packed vertex count ({inferred_max_v}), got {req_v}."
                )
            max_v = req_v
        if max_faces_per_polytope is None:
            max_f = inferred_max_f
        else:
            if type(max_faces_per_polytope) is bool or not isinstance(
                max_faces_per_polytope, (int, np.integer)
            ):
                raise TypeError("max_faces_per_polytope must be an integer or None.")
            req_f = int(max_faces_per_polytope)
            if req_f < 0 or req_f < inferred_max_f:
                raise ValueError(
                    "max_faces_per_polytope must be nonnegative and at least the "
                    f"largest packed face count ({inferred_max_f}), got {req_f}."
                )
            max_f = req_f

        self.count = codes.shape[0]
        self.kind_codes = codes
        self.half_extents = he
        self.margins = m
        self.vertex_offsets = v_off
        self.vertex_counts = v_cnt
        self.face_offsets = f_off
        self.face_counts = f_cnt
        self.vertex_pool = v_pool
        self.face_pool = f_pool
        self.max_vertices_per_polytope = max_v
        self.max_faces_per_polytope = max_f
        self.pack_id = canonical_fingerprint(
            {
                "kind": "convex-core-pack",
                "count": codes.shape[0],
                "max_vertices_per_polytope": max_v,
                "max_faces_per_polytope": max_f,
                "arrays": array_tree_fingerprint(
                    {
                        "kind_codes": codes_host,
                        "half_extents": np.asarray(jax.device_get(he)),
                        "margins": np.asarray(jax.device_get(m)),
                        "vertex_offsets": v_off_h,
                        "vertex_counts": v_cnt_h,
                        "face_offsets": f_off_h,
                        "face_counts": f_cnt_h,
                        "vertex_pool": np.asarray(jax.device_get(v_pool)),
                        "face_pool": np.asarray(jax.device_get(f_pool)),
                    }
                ),
            }
        )

    @classmethod
    def from_cores(
        cls,
        cores: Sequence[ConvexCoreParameters],
        /,
        *,
        max_vertices_per_polytope: int | None = None,
        max_faces_per_polytope: int | None = None,
        dtype: DTypeLike = jnp.float64,
    ) -> ConvexCorePack:
        """Pack a sequence of heterogeneous ``ConvexCoreParameters`` into one device pack."""
        items = tuple(cores)
        if not items:
            raise ValueError("ConvexCorePack requires at least one ConvexCoreParameters.")
        if any(not isinstance(item, ConvexCoreParameters) for item in items):
            raise TypeError("Every element of cores must be a ConvexCoreParameters.")
        dt = jnp.dtype(dtype)
        np_dt = np.dtype(dt)
        n = len(items)
        kind_codes = np.empty((n,), dtype=np.int32)
        half_extents = np.empty((n, 3), dtype=np_dt)
        margins = np.empty((n,), dtype=np_dt)
        v_offsets = np.zeros((n,), dtype=np.int32)
        v_counts = np.zeros((n,), dtype=np.int32)
        f_offsets = np.zeros((n,), dtype=np.int32)
        f_counts = np.zeros((n,), dtype=np.int32)

        v_chunks: list[np.ndarray] = []
        f_chunks: list[np.ndarray] = []
        v_cursor = 0
        f_cursor = 0
        for i, core in enumerate(items):
            kind_codes[i] = int(convex_core_kind_code(core.kind))
            half_extents[i] = np.asarray(jax.device_get(core.half_extents), dtype=np_dt)
            margins[i] = np.asarray(jax.device_get(core.margin), dtype=np_dt)
            if core.kind == "polytope":
                if core.vertices is None or core.faces is None:
                    raise ValueError("Polytope core requires vertices and faces.")
                v_arr = np.asarray(jax.device_get(core.vertices), dtype=np_dt)
                f_arr = np.asarray(jax.device_get(core.faces), dtype=np.int32)
                v_offsets[i] = v_cursor
                v_counts[i] = v_arr.shape[0]
                f_offsets[i] = f_cursor
                f_counts[i] = f_arr.shape[0]
                v_chunks.append(v_arr)
                f_chunks.append(f_arr)
                v_cursor += v_arr.shape[0]
                f_cursor += f_arr.shape[0]

        v_pool = (
            np.concatenate(v_chunks, axis=0)
            if v_chunks
            else np.zeros((1, 3), dtype=np_dt)
        )
        f_pool = (
            np.concatenate(f_chunks, axis=0)
            if f_chunks
            else np.zeros((1, 3), dtype=np.int32)
        )
        max_v = (
            None
            if max_vertices_per_polytope is None
            else positive_integer(max_vertices_per_polytope, "max_vertices_per_polytope")
        )
        max_f = (
            None
            if max_faces_per_polytope is None
            else positive_integer(max_faces_per_polytope, "max_faces_per_polytope")
        )
        return cls(
            jnp.asarray(kind_codes, dtype=jnp.int32),
            jnp.asarray(half_extents, dtype=dt),
            jnp.asarray(margins, dtype=dt),
            jnp.asarray(v_offsets, dtype=jnp.int32),
            jnp.asarray(v_counts, dtype=jnp.int32),
            jnp.asarray(f_offsets, dtype=jnp.int32),
            jnp.asarray(f_counts, dtype=jnp.int32),
            jnp.asarray(v_pool, dtype=dt),
            jnp.asarray(f_pool, dtype=jnp.int32),
            max_vertices_per_polytope=max_v,
            max_faces_per_polytope=max_f,
        )


def _pack_polytope_support(
    pack: ConvexCorePack, index: Array, direction: Array, /
) -> Array:
    dtype = pack.half_extents.dtype
    max_v = pack.max_vertices_per_polytope
    if max_v == 0 or pack.vertex_pool.shape[0] == 0:
        return jnp.zeros((3,), dtype=dtype)
    offset = pack.vertex_offsets[index]
    count = pack.vertex_counts[index]
    pool_last = jnp.asarray(pack.vertex_pool.shape[0] - 1, dtype=jnp.int32)
    rel = jnp.arange(max_v, dtype=jnp.int32)
    valid = rel < count
    gather_idx = jnp.minimum(offset + rel, pool_last)
    verts = pack.vertex_pool[gather_idx]
    dots = verts @ direction
    masked = jnp.where(valid, dots, jnp.asarray(-jnp.inf, dtype=dtype))
    best = jnp.argmax(masked)
    return jnp.where(
        count > jnp.asarray(0, dtype=jnp.int32), verts[best], jnp.zeros((3,), dtype=dtype)
    )


@checked
def convex_core_pack_support(
    pack: ConvexCorePack,
    index: ConvertibleToArray,
    direction: ConvertibleToArray,
    /,
    *,
    include_margin: bool = True,
) -> Array:
    """Pure-JAX heterogeneous support evaluation for entry ``index`` of ``pack``."""
    idx = jnp.asarray(index, dtype=jnp.int32).reshape(())
    dtype = pack.half_extents.dtype
    d = jnp.asarray(direction, dtype=dtype)
    if d.shape != (3,):
        raise ValueError(f"direction must have shape (3,), got {d.shape}.")
    code = pack.kind_codes[idx]
    he = pack.half_extents[idx]
    margin = pack.margins[idx]

    pt_point, _ = _core_support_single("point", he, d, None, None)
    pt_seg, _ = _core_support_single("segment", he, d, None, None)
    pt_box, _ = _core_support_single("box", he, d, None, None)
    pt_ell, _ = _core_support_single("ellipsoid", he, d, None, None)
    pt_cyl, _ = _core_support_single("cylinder", he, d, None, None)
    pt_cone, _ = _core_support_single("cone", he, d, None, None)
    pt_poly = _pack_polytope_support(pack, idx, d)

    candidates = jnp.stack(
        (pt_point, pt_seg, pt_box, pt_ell, pt_cyl, pt_cone, pt_poly), axis=0
    )
    core_pt = candidates[code]
    if not include_margin:
        return core_pt
    unit, nonzero = _safe_unit_direction(d)
    return core_pt + jnp.where(nonzero, margin * unit, jnp.zeros_like(unit))


@checked
def convex_core_pack_aabb(
    pack: ConvexCorePack,
    index: ConvertibleToArray,
    position: ConvertibleToArray = (0.0, 0.0, 0.0),
    rotation: ConvertibleToArray | None = None,
    /,
) -> Array:
    """Compute exact tight world-space AABB ``(2, 3)`` for entry ``index`` of ``pack``."""
    idx = jnp.asarray(index, dtype=jnp.int32).reshape(())
    dtype = pack.half_extents.dtype
    pos = jnp.asarray(position, dtype=dtype)
    rot = (
        jnp.eye(3, dtype=dtype)
        if rotation is None
        else jnp.asarray(rotation, dtype=dtype)
    )
    if pos.shape != (3,) or rot.shape != (3, 3):
        raise ValueError(
            "position must have shape (3,) and rotation must have shape (3, 3)."
        )
    margin = pack.margins[idx]
    sup_pos = jax.vmap(
        lambda d: convex_core_pack_support(pack, idx, d, include_margin=False)
    )(rot)
    sup_neg = jax.vmap(
        lambda d: convex_core_pack_support(pack, idx, d, include_margin=False)
    )(-rot)
    max_ext = jnp.sum(sup_pos * rot, axis=-1) + margin
    min_ext = jnp.sum(sup_neg * rot, axis=-1) - margin
    return jnp.stack((pos + min_ext, pos + max_ext), axis=0)


@checked
def convex_core_pack_contact_face(
    pack: ConvexCorePack,
    index: ConvertibleToArray,
    direction: ConvertibleToArray,
    /,
    *,
    include_margin: bool = True,
) -> tuple[Array, Array, Array]:
    """Pure-JAX heterogeneous contact face extraction for entry ``index`` of ``pack``."""
    idx = jnp.asarray(index, dtype=jnp.int32).reshape(())
    dtype = pack.half_extents.dtype
    d_raw = jnp.asarray(direction, dtype=dtype)
    if d_raw.shape != (3,):
        raise ValueError(f"direction must have shape (3,), got {d_raw.shape}.")
    d, _ = _safe_unit_direction(d_raw)
    code = pack.kind_codes[idx]
    he = pack.half_extents[idx]
    margin = pack.margins[idx]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    # Analytic faces
    pt0 = jnp.zeros((3,), dtype=dtype)
    v_point = jnp.stack((pt0, pt0, pt0, pt0))
    c_point = jnp.asarray(1, dtype=jnp.int32)
    n_point = d

    d_xy = d[:2]
    rho = safe_norm(d_xy, axis=-1)
    side_wins = jnp.abs(d[2]) <= jnp.asarray(1.0e-3, dtype=dtype)
    safe_rho = jnp.where(rho > zero, rho, one)
    r_xy = jnp.where(rho > zero, d_xy / safe_rho, jnp.stack((one, zero)))
    s_norm = jnp.stack((r_xy[0], r_xy[1], zero))
    sp0 = jnp.stack((zero, zero, -he[2]))
    sp1 = jnp.stack((zero, zero, he[2]))
    se_pt = jnp.stack((zero, zero, he[2] * _signed_unit(d[2])))
    v_seg = jnp.where(
        side_wins,
        jnp.stack((sp0, sp1, sp1, sp1)),
        jnp.stack((se_pt, se_pt, se_pt, se_pt)),
    )
    c_seg = jnp.where(
        side_wins, jnp.asarray(2, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
    )
    n_seg = jnp.where(side_wins, s_norm, d)

    v_box, c_box, n_box = _box_contact_face(he, d)
    e_pt, _ = _core_support_single("ellipsoid", he, d, None, None)
    v_ell = jnp.stack((e_pt, e_pt, e_pt, e_pt))
    c_ell = jnp.asarray(1, dtype=jnp.int32)
    n_ell = d
    v_cyl, c_cyl, n_cyl = _cylinder_contact_face(he, d)
    v_cone, c_cone, n_cone = _cone_contact_face(he, d)

    # Polytope face from padded pools
    if pack.max_vertices_per_polytope > 0 and pack.max_faces_per_polytope > 0:
        v_off = pack.vertex_offsets[idx]
        v_cnt = pack.vertex_counts[idx]
        f_off = pack.face_offsets[idx]
        f_cnt = pack.face_counts[idx]
        v_rel = jnp.arange(pack.max_vertices_per_polytope, dtype=jnp.int32)
        f_rel = jnp.arange(pack.max_faces_per_polytope, dtype=jnp.int32)
        v_last = jnp.asarray(pack.vertex_pool.shape[0] - 1, dtype=jnp.int32)
        f_last = jnp.asarray(pack.face_pool.shape[0] - 1, dtype=jnp.int32)
        local_verts = pack.vertex_pool[jnp.minimum(v_off + v_rel, v_last)]
        local_faces = jnp.clip(
            pack.face_pool[jnp.minimum(f_off + f_rel, f_last)],
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(pack.max_vertices_per_polytope - 1, dtype=jnp.int32),
        )
        face_mask = (f_rel < f_cnt) & (v_cnt > jnp.asarray(0, dtype=jnp.int32))
        v_poly, c_poly, n_poly = _polytope_contact_face(
            local_verts, local_faces, d, face_mask=face_mask
        )
    else:
        v_poly, c_poly, n_poly = v_point, c_point, n_point

    verts = jnp.stack((v_point, v_seg, v_box, v_ell, v_cyl, v_cone, v_poly), axis=0)[code]
    count = jnp.stack((c_point, c_seg, c_box, c_ell, c_cyl, c_cone, c_poly), axis=0)[code]
    normal = jnp.stack((n_point, n_seg, n_box, n_ell, n_cyl, n_cone, n_poly), axis=0)[
        code
    ]
    if include_margin:
        verts = verts + margin * normal[None, :]
    return verts, count, normal


__all__ = [
    "ContactFaceVertexDim",
    "ConvexCoreDim",
    "ConvexCoreGeometry",
    "ConvexCoreKind",
    "ConvexCoreKindCode",
    "ConvexCorePack",
    "ConvexCoreParameters",
    "ConvexEdgeDim",
    "ConvexFaceDim",
    "ConvexVertexDim",
    "CubemapGaussMap",
    "CubemapSampleDim",
    "convex_core_aabb",
    "convex_core_contact_face",
    "convex_core_kind_code",
    "convex_core_kind_from_code",
    "convex_core_mass_properties",
    "convex_core_pack_aabb",
    "convex_core_pack_contact_face",
    "convex_core_pack_support",
    "convex_core_support",
    "convex_core_support_with_index",
    "cook_cubemap_gauss_map",
]
