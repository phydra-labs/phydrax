#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from numbers import Integral
from typing import Any, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike, DTypeLike

from .._doc import DOC_KEY0
from .._dtype_names import real_precision_dtype_name
from .._mass import require_exact_mass
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_integer
from ..ein import contract
from ..graph._operator_topology import OperatorTopology
from ..nn.operator.data import FunctionSamples, NURBSPatchSamples, OperatorAxis
from ..typing import parse, PRNGKey


if TYPE_CHECKING:
    from ..discretization.iga._volume import BlockComplex, TensorNURBSVolume
    from .brep._differentiable import (
        _RealizedBSplineCurve,
        _RealizedBSplineSurfacePatch,
        FixedTopologyBRepRealization,
    )
    from .brep._model import BRepModel
    from .brep._nurbs_quadrature import NURBSQuadraturePlan, PreparedNURBSPatchSplit
    from .brep._patches import BSplineCurve, BSplineSurfacePatch
    from .brep._untrim import UntrimmedBRepAtlas, UntrimPolicy

type _NURBSPatchItem = (
    BSplineCurve
    | _RealizedBSplineCurve
    | BSplineSurfacePatch
    | _RealizedBSplineSurfacePatch
    | TensorNURBSVolume
)


BoundsPolicy: TypeAlias = Literal["global", "case_bbox"]
GeometryComponent = Literal["interior", "boundary"]
MeshTopologyKind = Literal["graph", "simplicial"]
RegionalGeometryMode: TypeAlias = Literal["fixed", "farthest_point"]


def _shape_tuple(shape: Sequence[int], /) -> tuple[int, ...]:
    result = tuple(shape)
    if not result or any(size <= 1 for size in result):
        raise ValueError("Latent tensor dimensions must each be greater than one.")
    return result


def _bounds_array(bounds: Any, coord_dim: int, dtype: DTypeLike, /) -> Array:
    result = jnp.asarray(bounds, dtype=dtype)
    if result.shape != (int(coord_dim), 2):
        raise ValueError(
            f"Latent bounds must have shape {(coord_dim, 2)}; got {result.shape}."
        )
    if not bool(jnp.all(jnp.isfinite(result))):
        raise ValueError("Latent bounds must be finite.")
    if not bool(jnp.all(result[:, 1] > result[:, 0])):
        raise ValueError("Every latent upper bound must exceed its lower bound.")
    return result


def _canonical_nodes(size: int, dtype: DTypeLike, /) -> Array:
    return (jnp.arange(int(size), dtype=dtype) + 0.5) / float(size)


@final
class TensorGridLatentGeometry(StrictModule, NonTrainableState):
    """Persisted structured latent geometry for grid-based processors.

    `dtype` selects the real floating dtype of the bounds, latent coordinates,
    quadrature and axes; `None` keeps canonical float64. Case bounding boxes
    promote with the source coordinates rather than downcasting them.
    """

    global_bounds: Array
    shape: tuple[int, ...] = eqx.field(static=True)
    axis_names: tuple[str, ...] = eqx.field(static=True)
    periodic: tuple[bool, ...] = eqx.field(static=True)
    bounds_policy: BoundsPolicy = eqx.field(static=True)
    margin: float = eqx.field(static=True)

    def __init__(
        self,
        shape: Sequence[int],
        /,
        *,
        bounds: Any | None = None,
        bounds_policy: BoundsPolicy = "global",
        axis_names: Sequence[str] | None = None,
        periodic: bool | Sequence[bool] = False,
        margin: float = 0.0,
        dtype: DTypeLike | None = None,
    ) -> None:
        geometry_dtype = None if dtype is None else real_precision_dtype_name(dtype)
        shape_ = _shape_tuple(shape)
        coord_dim = len(shape_)
        bounds_policy = parse(bounds_policy, BoundsPolicy, "bounds_policy")
        if float(margin) < 0.0:
            raise ValueError("margin must be non-negative.")
        names = (
            tuple(f"latent_{index}" for index in range(coord_dim))
            if axis_names is None
            else tuple(str(name) for name in axis_names)
        )
        if len(names) != coord_dim or len(set(names)) != coord_dim:
            raise ValueError("axis_names must uniquely name every latent dimension.")
        if isinstance(periodic, bool):
            periodic_ = (bool(periodic),) * coord_dim
        else:
            periodic_ = tuple(bool(value) for value in periodic)
        if len(periodic_) != coord_dim:
            raise ValueError("periodic must give one value per latent dimension.")
        bounds_ = (
            jnp.stack(
                (
                    jnp.zeros((coord_dim,), dtype=geometry_dtype),
                    jnp.ones((coord_dim,), dtype=geometry_dtype),
                ),
                axis=-1,
            )
            if bounds is None
            else _bounds_array(
                bounds,
                coord_dim,
                jnp.float64 if geometry_dtype is None else geometry_dtype,
            )
        )
        self.global_bounds = bounds_
        self.shape = shape_
        self.axis_names = names
        self.periodic = periodic_
        self.bounds_policy = bounds_policy
        self.margin = float(margin)

    @property
    def coord_dim(self) -> int:
        return len(self.shape)

    @property
    def point_count(self) -> int:
        return prod(self.shape)

    def axes(self) -> tuple[OperatorAxis, ...]:
        """Return canonical uniformly spaced axes used by latent processors."""
        dtype = self.global_bounds.dtype
        return tuple(
            OperatorAxis(
                name,
                _canonical_nodes(size, dtype),
                quadrature_weights=jnp.full((size,), 1.0 / float(size), dtype=dtype),
                periodic=periodic,
                basis="fourier" if periodic else "uniform",
                dtype=dtype,
            )
            for name, size, periodic in zip(
                self.axis_names, self.shape, self.periodic, strict=True
            )
        )

    def _case_bounds(
        self,
        case_shape: tuple[int, ...],
        /,
        *,
        source_coordinates: Array | None,
        source_mask: Array | None,
    ) -> Array:
        if self.bounds_policy == "global":
            return jnp.broadcast_to(
                self.global_bounds,
                case_shape + self.global_bounds.shape,
            )
        if source_coordinates is None:
            raise ValueError("case_bbox latent geometry requires source_coordinates.")
        coordinates = jnp.asarray(source_coordinates)
        # Wider floating sources promote the grid; others take its dtype.
        bounds_dtype = self.global_bounds.dtype
        wider_source = (
            jnp.issubdtype(coordinates.dtype, jnp.floating)
            and coordinates.dtype.itemsize > bounds_dtype.itemsize
        )
        coordinates = coordinates.astype(
            coordinates.dtype if wider_source else bounds_dtype
        )
        expected_prefix = case_shape
        if tuple(coordinates.shape[:-2]) != expected_prefix:
            raise ValueError(
                "source_coordinates case shape does not match the operator batch."
            )
        if coordinates.shape[-1] != self.coord_dim:
            raise ValueError(
                f"Expected source coordinate dimension {self.coord_dim}; got {coordinates.shape[-1]}."
            )
        mask = (
            jnp.ones(coordinates.shape[:-1], dtype=jnp.bool_)
            if source_mask is None
            else jnp.asarray(source_mask, dtype=jnp.bool_)
        )
        if mask.shape != coordinates.shape[:-1]:
            raise ValueError("source_mask must match the source point shape.")
        coordinates = eqx.error_if(
            coordinates,
            jnp.any(jnp.sum(mask, axis=-1) == 0),
            "case_bbox latent geometry requires one valid source point per case.",
        )
        lower = jnp.min(
            jnp.where(
                mask[..., None], coordinates, jnp.asarray(jnp.inf, coordinates.dtype)
            ),
            axis=-2,
        )
        upper = jnp.max(
            jnp.where(
                mask[..., None], coordinates, jnp.asarray(-jnp.inf, coordinates.dtype)
            ),
            axis=-2,
        )
        span = upper - lower
        span = eqx.error_if(
            span,
            jnp.any(span <= 0.0),
            "case_bbox latent geometry requires positive extent in every dimension.",
        )
        lower = lower - self.margin * span
        upper = upper + self.margin * span
        return jnp.stack((lower, upper), axis=-1)

    def coordinates(
        self,
        case_shape: Sequence[int] = (),
        /,
        *,
        source_coordinates: Array | None = None,
        source_mask: Array | None = None,
        flatten: bool = True,
    ) -> Array:
        """Materialize physical latent coordinates for every case."""
        cases = tuple(case_shape)
        bounds = self._case_bounds(
            cases,
            source_coordinates=source_coordinates,
            source_mask=source_mask,
        )
        canonical_grids = jnp.meshgrid(
            *(_canonical_nodes(size, bounds.dtype) for size in self.shape),
            indexing="ij",
        )
        canonical = jnp.stack(canonical_grids, axis=-1)
        canonical = jnp.broadcast_to(canonical, cases + canonical.shape)
        lower = bounds[..., :, 0]
        upper = bounds[..., :, 1]
        for _ in self.shape:
            lower = jnp.expand_dims(lower, axis=-2)
            upper = jnp.expand_dims(upper, axis=-2)
        coordinates = lower + canonical * (upper - lower)
        if flatten:
            return coordinates.reshape(cases + (self.point_count, self.coord_dim))
        return coordinates

    def quadrature(
        self,
        case_shape: Sequence[int] = (),
        /,
        *,
        source_coordinates: Array | None = None,
        source_mask: Array | None = None,
        flatten: bool = True,
    ) -> Array:
        """Return uniform cell measures summing to each latent box volume."""
        cases = tuple(case_shape)
        bounds = self._case_bounds(
            cases,
            source_coordinates=source_coordinates,
            source_mask=source_mask,
        )
        volume = jnp.prod(bounds[..., :, 1] - bounds[..., :, 0], axis=-1)
        weights = jnp.broadcast_to(
            volume[..., None] / float(self.point_count),
            cases + (self.point_count,),
        )
        if flatten:
            return weights
        return weights.reshape(cases + self.shape)


@final
class RegionalPointLatentGeometry(StrictModule, NonTrainableState):
    """Fixed-size regional point geometry for graph latent processors."""

    fixed_points: Array
    point_count: int = eqx.field(static=True)
    coord_dim: int = eqx.field(static=True)
    mode: RegionalGeometryMode = eqx.field(static=True)

    def __init__(
        self,
        point_count: int,
        coord_dim: int,
        /,
        *,
        mode: RegionalGeometryMode = "farthest_point",
        fixed_points: Any | None = None,
    ) -> None:
        count = int(point_count)
        dimension = int(coord_dim)
        if count <= 0 or dimension <= 0:
            raise ValueError("point_count and coord_dim must be positive.")
        mode = parse(mode, RegionalGeometryMode, "mode")
        if mode == "fixed":
            if fixed_points is None:
                raise ValueError("fixed regional geometry requires fixed_points.")
            points = jnp.asarray(fixed_points, dtype=jnp.float64)
            if points.shape != (count, dimension):
                raise ValueError(
                    f"fixed_points must have shape {(count, dimension)}; got {points.shape}."
                )
            if not bool(jnp.all(jnp.isfinite(points))):
                raise ValueError("fixed_points must be finite.")
        elif fixed_points is not None:
            raise ValueError("fixed_points are only used with mode='fixed'.")
        else:
            points = jnp.zeros((count, dimension), dtype=jnp.float64)
        self.fixed_points = points
        self.point_count = count
        self.coord_dim = dimension
        self.mode = mode

    def coordinates(
        self,
        source_coordinates: Array,
        source_mask: Array | None = None,
        /,
    ) -> Array:
        """Return fixed points or deterministic farthest-point samples per case."""
        source = jnp.asarray(source_coordinates, dtype=jnp.float64)
        if source.ndim < 2 or source.shape[-1] != self.coord_dim:
            raise ValueError("source_coordinates must end in (num_points, coord_dim).")
        case_shape = tuple(source.shape[:-2])
        if self.mode == "fixed":
            return jnp.broadcast_to(
                self.fixed_points,
                case_shape + self.fixed_points.shape,
            )
        mask = (
            jnp.ones(source.shape[:-1], dtype=jnp.bool_)
            if source_mask is None
            else jnp.asarray(source_mask, dtype=jnp.bool_)
        )
        if mask.shape != source.shape[:-1]:
            raise ValueError("source_mask must match the source point shape.")
        source = eqx.error_if(
            source,
            jnp.any(jnp.sum(mask, axis=-1) < self.point_count),
            "Farthest-point regional geometry has fewer valid sources than latent points.",
        )
        cases = prod(case_shape) if case_shape else 1
        point_count = source.shape[-2]
        flattened = source.reshape((cases, point_count, self.coord_dim))
        valid = mask.reshape((cases, point_count))
        mass = jnp.sum(valid, axis=-1, keepdims=True)
        centroid = (
            jnp.sum(flattened * valid[..., None].astype(flattened.dtype), axis=1) / mass
        )
        centroid_distance = jnp.sum((flattened - centroid[:, None, :]) ** 2, axis=-1)
        first = jnp.argmax(jnp.where(valid, centroid_distance, -jnp.inf), axis=-1)
        first_points = flattened[jnp.arange(cases), first]
        minimum_distance = jnp.sum((flattened - first_points[:, None, :]) ** 2, axis=-1)
        minimum_distance = jnp.where(valid, minimum_distance, -jnp.inf)

        def select_next(
            carry: tuple[Array, Array], _: None
        ) -> tuple[tuple[Array, Array], Array]:
            distances, selected = carry
            index = jnp.argmax(distances, axis=-1)
            point = flattened[jnp.arange(cases), index]
            candidate_distance = jnp.sum(
                (flattened - point[:, None, :]) ** 2,
                axis=-1,
            )
            distances = jnp.minimum(distances, candidate_distance)
            distances = jnp.where(valid, distances, -jnp.inf)
            distances = distances.at[jnp.arange(cases), index].set(-jnp.inf)
            return (distances, index), index

        minimum_distance = minimum_distance.at[jnp.arange(cases), first].set(-jnp.inf)
        if self.point_count == 1:
            indices = first[:, None]
        else:
            (_, _), remaining = jax.lax.scan(
                select_next,
                (minimum_distance, first),
                xs=None,
                length=self.point_count - 1,
            )
            indices = jnp.concatenate(
                (first[:, None], jnp.swapaxes(remaining, 0, 1)), axis=1
            )
        selected = flattened[jnp.arange(cases)[:, None], indices]
        return selected.reshape(case_shape + (self.point_count, self.coord_dim))

    def quadrature(self, source_weights: Array, /) -> Array:
        """Distribute each case's source measure uniformly over regional nodes."""
        weights = jnp.asarray(source_weights, dtype=jnp.float64)
        if weights.ndim < 1:
            raise ValueError("source_weights must have a source point axis.")
        total = jnp.sum(weights, axis=-1, keepdims=True)
        return jnp.broadcast_to(
            total / float(self.point_count),
            weights.shape[:-1] + (self.point_count,),
        )


def function_samples_from_geometry(
    geometry: Any,
    num_points: int,
    /,
    *,
    values: Any | None = None,
    component: GeometryComponent = "interior",
    sampler: str = "latin_hypercube",
    key: PRNGKey = DOC_KEY0,
) -> FunctionSamples:
    """Sample a PhydraX geometry into measure-aware operator points."""
    from phydrax.domain import AbstractGeometry

    if not isinstance(geometry, AbstractGeometry):
        raise TypeError(
            "function_samples_from_geometry requires a PhydraX spatial geometry."
        )
    count = int(num_points)
    if count <= 0:
        raise ValueError("num_points must be positive.")
    if component == "interior":
        coordinates = geometry.sample_interior(count, sampler=sampler, key=key)
        measure = require_exact_mass(
            geometry.interior_mass,
            operation="Uniform interior geometry sampling",
        )
    elif component == "boundary":
        coordinates = geometry.sample_boundary(count, sampler=sampler, key=key)
        measure = require_exact_mass(
            geometry.boundary_mass,
            operation="Uniform boundary geometry sampling",
        )
    else:
        raise ValueError("component must be 'interior' or 'boundary'.")
    coordinates = jnp.asarray(coordinates, dtype=jnp.float64)
    if coordinates.shape != (count, int(geometry.spatial_dim)):
        raise ValueError(
            "Geometry sampler returned an unexpected coordinate shape: "
            f"expected {(count, int(geometry.spatial_dim))}, got {coordinates.shape}."
        )
    weights = jnp.full((count,), jnp.asarray(measure, dtype=jnp.float64) / float(count))
    return FunctionSamples(
        values=values,
        coordinates=coordinates,
        quadrature_weights=weights,
    )


def _point_cloud_topology(
    coordinates: Array,
    mask: Array | None,
    /,
    *,
    k: int | None,
    radius: float | None,
) -> OperatorTopology | None:
    if k is None and radius is None:
        return None
    from ..graph._geometry import point_cloud_to_graph
    from ..graph._ir import batch_graphs

    points = np.asarray(coordinates, dtype=np.float64)
    case_shape = tuple(points.shape[:-2])
    width = points.shape[-2]
    flattened = points.reshape((-1, width, points.shape[-1]))
    valid = (
        np.ones(flattened.shape[:-1], dtype=np.bool_)
        if mask is None
        else np.broadcast_to(
            np.asarray(mask, dtype=np.bool_),
            case_shape + (width,),
        ).reshape(flattened.shape[:-1])
    )
    graphs = []
    mappings = []
    for case_index in range(flattened.shape[0]):
        case_points = flattened[case_index, :, :]
        case_valid = valid[case_index, :]
        selected = case_points[case_valid]
        if selected.shape[0] == 0:
            raise ValueError("Every point-cloud geometry case requires one valid point.")
        graphs.append(
            point_cloud_to_graph(
                selected,
                k=k,
                radius=radius,
                node_features="geometry",
                edge_features="geometry",
            )
        )
        mapping = np.full((width,), -1, dtype=np.int32)
        mapping[case_valid] = np.arange(selected.shape[0], dtype=np.int32)
        mappings.append(mapping)
    sample_nodes = np.stack(mappings, axis=0)
    if not case_shape:
        return OperatorTopology.from_graph(graphs[0], sample_nodes[0], site="point")
    return OperatorTopology(
        batch_graphs(tuple(graphs)),
        sample_nodes.reshape(case_shape + (width,)),
        case_shape=case_shape,
        site="point",
    )


def function_samples_from_point_cloud(
    coordinates: Any,
    /,
    *,
    values: Any | None = None,
    quadrature_weights: Any | None = None,
    mask: Any | None = None,
    k: int | None = 8,
    radius: float | None = None,
) -> FunctionSamples:
    """Build operator samples and native topology from point-cloud data."""
    points = jnp.asarray(coordinates, dtype=jnp.float64)
    if points.ndim < 2 or points.shape[-2] <= 0 or points.shape[-1] <= 0:
        raise ValueError(
            "coordinates must have shape case_shape + (num_points, coord_dim)."
        )
    mask_array = None if mask is None else jnp.asarray(mask, dtype=jnp.bool_)
    topology = _point_cloud_topology(
        points,
        mask_array,
        k=k,
        radius=radius,
    )
    return FunctionSamples(
        values=values,
        coordinates=points,
        quadrature_weights=quadrature_weights,
        mask=mask_array,
        topology=topology,
    )


def _mesh_vertex_weights(vertices: Array, faces: Array, coord_dim: int, /) -> Array:
    coordinates = jnp.asarray(vertices, dtype=jnp.float64)[:, :coord_dim]
    triangles = coordinates[jnp.asarray(faces, dtype=jnp.int32)]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    if coord_dim == 2:
        measures = 0.5 * jnp.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    else:
        measures = 0.5 * jnp.linalg.norm(jnp.cross(first, second), axis=-1)
    weights = jnp.zeros((coordinates.shape[0],), dtype=coordinates.dtype)
    return weights.at[jnp.asarray(faces, dtype=jnp.int32).reshape((-1,))].add(
        jnp.repeat(measures / 3.0, 3)
    )


def function_samples_from_mesh(
    mesh: Any,
    /,
    *,
    values: Any | None = None,
    topology_kind: MeshTopologyKind = "graph",
) -> FunctionSamples:
    """Use an explicit canonical simplicial mesh as operator sample sites."""

    from .brep import BRepModel
    from .simplicial import MeshRegion, TriangleMesh

    if isinstance(mesh, TriangleMesh):
        vertices, faces = mesh.vertices, mesh.faces
    elif isinstance(mesh, MeshRegion):
        vertices, faces = mesh.vertices, mesh.faces
    elif isinstance(mesh, BRepModel):
        vertices, faces = mesh.mesh_vertices, mesh.mesh_faces
    else:
        raise TypeError(
            "function_samples_from_mesh requires TriangleMesh, MeshRegion, or BRepModel."
        )
    vertices = jnp.asarray(vertices, dtype=jnp.float64)
    faces = jnp.asarray(faces, dtype=jnp.int32)
    coord_dim = vertices.shape[1]
    coordinates = vertices
    weights = _mesh_vertex_weights(vertices, faces, coord_dim)
    if topology_kind == "graph":
        from ..graph._geometry import mesh_to_graph

        graph = mesh_to_graph(
            vertices,
            faces,
            node_features="geometry",
            edge_features="geometry",
        )
        topology = OperatorTopology.from_graph(
            graph,
            jnp.arange(vertices.shape[0], dtype=jnp.int32),
            site="vertex",
        )
    elif topology_kind == "simplicial":
        from ..graph._simplicial import triangle_mesh_to_simplicial_graph

        complex_graph = triangle_mesh_to_simplicial_graph(
            faces,
            num_vertices=vertices.shape[0],
            vertex_features=coordinates,
        )
        topology = OperatorTopology.from_simplicial(complex_graph, site="vertex")
    else:
        raise ValueError("topology_kind must be 'graph' or 'simplicial'.")
    return FunctionSamples(
        values=values,
        coordinates=coordinates,
        quadrature_weights=weights,
        topology=topology,
    )


def _resolve_max_knots(
    max_knots: int | Sequence[int] | None,
    required: tuple[int, ...],
    param_dim: int,
    /,
) -> tuple[int, ...]:
    if max_knots is None:
        return required
    if isinstance(max_knots, bool):
        raise TypeError("max_knots must be an integer or sequence of integers.")
    if isinstance(max_knots, Integral):
        resolved = (positive_integer(max_knots, "max_knots"),) * param_dim
    elif isinstance(max_knots, Sequence) and not isinstance(max_knots, (str, bytes)):
        resolved = tuple(
            positive_integer(size, f"max_knots[{idx}]")
            for idx, size in enumerate(max_knots)
        )
        if len(resolved) != param_dim:
            raise ValueError(
                f"max_knots must have length param_dim={param_dim}; got {len(resolved)}."
            )
    else:
        raise TypeError("max_knots must be an integer or sequence of integers.")
    for axis_idx, (req, tgt) in enumerate(zip(required, resolved, strict=True)):
        if tgt < req:
            raise ValueError(
                f"max_knots[{axis_idx}]={tgt} is smaller than required length {req}."
            )
    return resolved


def _safe_norm(vectors: Array, /) -> Array:
    sq = jnp.sum(vectors * vectors, axis=-1)
    pos = sq > 0.0
    one = jnp.asarray(1.0, dtype=vectors.dtype)
    zero = jnp.asarray(0.0, dtype=vectors.dtype)
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, one)), zero)


def _normalize_knots_and_greville_1d(
    knots: Array, degree: int, dtype: jnp.dtype, /
) -> tuple[Array, Array]:
    """Normalize a 1D knot vector to ``[0, 1]`` and compute clamped Greville abscissae."""
    kv = jnp.asarray(knots, dtype=dtype).reshape((-1,))
    n_ctrl = kv.shape[0] - degree - 1
    u_lo = kv[degree]
    u_hi = kv[n_ctrl]
    span = u_hi - u_lo
    safe_span = jnp.where(span > 0.0, span, jnp.asarray(1.0, dtype=dtype))
    kv_norm = (kv - u_lo) / safe_span
    idx = (
        jnp.arange(n_ctrl, dtype=jnp.int32)[:, None]
        + jnp.arange(1, degree + 1, dtype=jnp.int32)[None, :]
    )
    grev = jnp.mean(kv_norm[idx], axis=-1)
    grev = grev.at[0].set(kv_norm[degree]).at[-1].set(kv_norm[n_ctrl])
    return kv_norm, grev


def _quadrature_1d_basis(
    knots: Array,
    degree: int,
    n_ctrl: int,
    order: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    """Return 1D quadrature ``(B0, B1, weights)`` over active knot spans."""
    if not isinstance(knots, jax_core.Tracer):
        from .brep._bspline_ops import bspline_basis_deriv1_matrices

        kv_host = np.asarray(knots, dtype=np.float64).reshape((-1,))
        active = kv_host[degree : n_ctrl + 1]
        bps: list[float] = [float(active[0])]
        for val in active[1:]:
            fval = float(val)
            if fval - bps[-1] > 1.0e-13:
                bps.append(fval)
        ref_x, ref_w = np.polynomial.legendre.leggauss(order)
        nodes_parts: list[np.ndarray] = []
        weights_parts: list[np.ndarray] = []
        for lo, hi in zip(bps[:-1], bps[1:], strict=True):
            half = 0.5 * (hi - lo)
            mid = 0.5 * (lo + hi)
            nodes_parts.append(mid + half * ref_x)
            weights_parts.append(half * ref_w)
        nodes = np.concatenate(nodes_parts, axis=0)
        weights = np.concatenate(weights_parts, axis=0)
        b0, b1 = bspline_basis_deriv1_matrices(kv_host, degree, n_ctrl, nodes)
        return (
            jnp.asarray(b0, dtype=dtype),
            jnp.asarray(b1, dtype=dtype),
            jnp.asarray(weights, dtype=dtype),
        )

    from .brep._differentiable import _realized_bspline_basis

    kv = jnp.asarray(knots, dtype=dtype).reshape((-1,))
    lo = kv[degree:n_ctrl]
    hi = kv[degree + 1 : n_ctrl + 1]
    ref_x_j, ref_w_j = np.polynomial.legendre.leggauss(order)
    half_scalar = jnp.asarray(0.5, dtype=dtype)
    half = half_scalar * (hi - lo)
    mid = half_scalar * (lo + hi)
    ref_x_arr = jnp.asarray(ref_x_j, dtype=dtype)
    ref_w_arr = jnp.asarray(ref_w_j, dtype=dtype)
    nodes_j = (mid[:, None] + half[:, None] * ref_x_arr[None, :]).reshape((-1,))
    weights_j = (half[:, None] * ref_w_arr[None, :]).reshape((-1,))

    def basis_at(param: Array) -> Array:
        return _realized_bspline_basis(kv, degree, n_ctrl, param)

    b0_j = jax.vmap(basis_at)(nodes_j)
    b1_j = jax.vmap(jax.jacfwd(basis_at))(nodes_j)
    return b0_j, b1_j, weights_j


def _weighted_control_centroid(cp: Array, w: Array, /) -> Array:
    cp_flat = cp.reshape((-1, cp.shape[-1]))
    w_flat = w.reshape((-1,))
    total_w = jnp.sum(w_flat)
    tiny = jnp.asarray(jnp.finfo(cp.dtype).tiny, dtype=cp.dtype)
    return jnp.sum(cp_flat * w_flat[:, None], axis=0) / jnp.maximum(total_w, tiny)


def _patch_measure_and_centroid(
    cp: Array,
    w: Array,
    knots: tuple[Array, ...],
    degrees: tuple[int, ...],
    order_override: int | None,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    """Differentiable physical measure (length/area/volume) and centroid of one patch."""
    param_dim = len(degrees)
    coord_dim = cp.shape[-1]
    cp_d = jnp.asarray(cp, dtype=dtype)
    w_d = jnp.asarray(w, dtype=dtype)
    hom = jnp.concatenate((cp_d * w_d[..., None], w_d[..., None]), axis=-1)
    orders = tuple(
        max(2, min(deg + 2, 5)) if order_override is None else order_override
        for deg in degrees
    )
    basis_1d = tuple(
        _quadrature_1d_basis(kv, deg, cp_d.shape[axis_idx], order, dtype)
        for axis_idx, (kv, deg, order) in enumerate(
            zip(knots, degrees, orders, strict=True)
        )
    )
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    fallback_centroid = _weighted_control_centroid(cp_d, w_d)

    if param_dim == 1:
        b0, b1, qw = basis_1d[0]
        a = b0 @ hom
        au = b1 @ hom
        ww = a[:, -1:]
        x = a[:, :-1] / ww
        dx = (au[:, :-1] - au[:, -1:] * x) / ww
        dm = qw * _safe_norm(dx)
        measure = jnp.sum(dm)
        centroid = jnp.where(
            measure > tiny,
            jnp.sum(dm[:, None] * x, axis=0) / jnp.maximum(measure, tiny),
            fallback_centroid,
        )
        return measure, centroid

    if param_dim == 2:
        (b0_u, b1_u, qw_u), (b0_v, b1_v, qw_v) = basis_1d
        a = contract("au,bv,uvk->abk", b0_u, b0_v, hom)
        au = contract("au,bv,uvk->abk", b1_u, b0_v, hom)
        av = contract("au,bv,uvk->abk", b0_u, b1_v, hom)
        ww = a[..., -1:]
        x = a[..., :-1] / ww
        su = (au[..., :-1] - au[..., -1:] * x) / ww
        sv = (av[..., :-1] - av[..., -1:] * x) / ww
        if coord_dim == 3:
            jac = _safe_norm(jnp.cross(su, sv))
        elif coord_dim == 2:
            jac = jnp.abs(su[..., 0] * sv[..., 1] - su[..., 1] * sv[..., 0])
        else:
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            e_val = jnp.sum(su * su, axis=-1)
            f_val = jnp.sum(su * sv, axis=-1)
            g_val = jnp.sum(sv * sv, axis=-1)
            det_g = jnp.maximum(e_val * g_val - f_val * f_val, zero)
            pos = det_g > zero
            jac = jnp.where(pos, jnp.sqrt(jnp.where(pos, det_g, one)), zero)
        dm = (qw_u[:, None] * qw_v[None, :]) * jac
        measure = jnp.sum(dm)
        centroid = jnp.where(
            measure > tiny,
            jnp.sum(dm[..., None] * x, axis=(0, 1)) / jnp.maximum(measure, tiny),
            fallback_centroid,
        )
        return measure, centroid

    if param_dim == 3:
        (b0_u, b1_u, qw_u), (b0_v, b1_v, qw_v), (b0_w, b1_w, qw_w) = basis_1d
        a = contract("au,bv,cw,uvwk->abck", b0_u, b0_v, b0_w, hom)
        au = contract("au,bv,cw,uvwk->abck", b1_u, b0_v, b0_w, hom)
        av = contract("au,bv,cw,uvwk->abck", b0_u, b1_v, b0_w, hom)
        aw = contract("au,bv,cw,uvwk->abck", b0_u, b0_v, b1_w, hom)
        ww = a[..., -1:]
        x = a[..., :-1] / ww
        su = (au[..., :-1] - au[..., -1:] * x) / ww
        sv = (av[..., :-1] - av[..., -1:] * x) / ww
        sw = (aw[..., :-1] - aw[..., -1:] * x) / ww
        if coord_dim == 3:
            jac = jnp.abs(jnp.sum(su * jnp.cross(sv, sw), axis=-1))
        else:
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            tangents = jnp.stack((su, sv, sw), axis=-2)
            gram = contract("...id,...jd->...ij", tangents, tangents)
            g00, g01, g02 = gram[..., 0, 0], gram[..., 0, 1], gram[..., 0, 2]
            g10, g11, g12 = gram[..., 1, 0], gram[..., 1, 1], gram[..., 1, 2]
            g20, g21, g22 = gram[..., 2, 0], gram[..., 2, 1], gram[..., 2, 2]
            det_raw = (
                g00 * (g11 * g22 - g12 * g21)
                - g01 * (g10 * g22 - g12 * g20)
                + g02 * (g10 * g21 - g11 * g20)
            )
            det_g = jnp.maximum(det_raw, zero)
            pos = det_g > zero
            jac = jnp.where(pos, jnp.sqrt(jnp.where(pos, det_g, one)), zero)
        dm = (qw_u[:, None, None] * qw_v[None, :, None] * qw_w[None, None, :]) * jac
        measure = jnp.sum(dm)
        centroid = jnp.where(
            measure > tiny,
            jnp.sum(dm[..., None] * x, axis=(0, 1, 2)) / jnp.maximum(measure, tiny),
            fallback_centroid,
        )
        return measure, centroid

    raise ValueError(
        f"Unsupported NURBS parametric dimension {param_dim}; expected 1, 2, or 3."
    )


def _unpack_nurbs_patch(
    item: object, /
) -> tuple[Array, Array, tuple[Array, ...], tuple[int, ...]]:
    from ..discretization.iga._volume import TensorNURBSVolume
    from .brep._differentiable import (
        _RealizedBSplineCurve,
        _RealizedBSplineSurfacePatch,
    )
    from .brep._patches import BSplineCurve, BSplineSurfacePatch

    if isinstance(item, (BSplineCurve, _RealizedBSplineCurve)):
        return (
            jnp.asarray(item.control_points),
            jnp.asarray(item.weights),
            (jnp.asarray(item.knots),),
            (item.degree,),
        )
    if isinstance(item, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
        return (
            jnp.asarray(item.control_points),
            jnp.asarray(item.weights),
            (jnp.asarray(item.u_knots), jnp.asarray(item.v_knots)),
            (item.u_degree, item.v_degree),
        )
    if isinstance(item, TensorNURBSVolume):
        return (
            jnp.asarray(item.geometry.control_points),
            jnp.asarray(item.geometry.weights),
            tuple(jnp.asarray(axis.knots) for axis in item.basis.axes),
            item.basis.degrees,
        )
    raise TypeError(
        "Expected BSplineCurve, BSplineSurfacePatch, realized NURBS patch, "
        f"or TensorNURBSVolume; got {type(item).__name__}."
    )


def _pad_axis_0(array: Array, target: int, value: object, /) -> Array:
    width = target - array.shape[0]
    if width == 0:
        return array
    padding = [(0, width)] + [(0, 0)] * (array.ndim - 1)
    return jnp.pad(array, padding, constant_values=value)


def _resolve_pack_targets(
    unpacked: Sequence[tuple[Array, Array, tuple[Array, ...], tuple[int, ...]]],
    /,
    *,
    max_patches: int | None,
    max_ctrl: int | None,
    max_knots: int | Sequence[int] | None,
) -> tuple[int, int, int, int, tuple[int, ...]]:
    param_dim = len(unpacked[0][3])
    coord_dim = unpacked[0][0].shape[-1]
    if param_dim not in (1, 2, 3):
        raise ValueError(f"NURBS param_dim must be 1, 2, or 3; got {param_dim}.")

    ctrl_counts: list[int] = []
    knot_lengths_by_axis: list[list[int]] = [[] for _ in range(param_dim)]
    for cp, _, knots_t, degs in unpacked:
        if len(degs) != param_dim:
            raise ValueError(
                "All NURBS patches must share the same parametric dimension."
            )
        if cp.shape[-1] != coord_dim:
            raise ValueError(
                "All NURBS patches must share the same coordinate dimension."
            )
        ctrl_counts.append(prod(cp.shape[:-1]))
        for axis_idx, kv in enumerate(knots_t):
            knot_lengths_by_axis[axis_idx].append(kv.reshape((-1,)).shape[0])

    num_active = len(unpacked)
    target_patches = (
        num_active
        if max_patches is None
        else positive_integer(max_patches, "max_patches")
    )
    if target_patches < num_active:
        raise ValueError(
            f"max_patches={target_patches} is smaller than patch count {num_active}."
        )
    req_ctrl = max(ctrl_counts)
    target_ctrl = req_ctrl if max_ctrl is None else positive_integer(max_ctrl, "max_ctrl")
    if target_ctrl < req_ctrl:
        raise ValueError(
            f"max_ctrl={target_ctrl} is smaller than maximum patch control count {req_ctrl}."
        )
    req_knots = tuple(max(lengths) for lengths in knot_lengths_by_axis)
    target_knots = _resolve_max_knots(max_knots, req_knots, param_dim)
    return param_dim, coord_dim, target_patches, target_ctrl, target_knots


def _pack_one_nurbs_patch(
    cp: Array,
    w: Array,
    knots_t: tuple[Array, ...],
    degs: tuple[int, ...],
    /,
    *,
    param_dim: int,
    coord_dim: int,
    target_ctrl: int,
    target_knots: tuple[int, ...],
    q_order: int | None,
    geometry_dtype: jnp.dtype,
    compute_measure: bool,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    tuple[Array, ...],
    tuple[Array, ...],
    Array,
    Array | None,
    Array | None,
]:
    zero = jnp.asarray(0.0, dtype=geometry_dtype)
    one = jnp.asarray(1.0, dtype=geometry_dtype)
    cp_d = jnp.asarray(cp, dtype=geometry_dtype)
    w_d = jnp.asarray(w, dtype=geometry_dtype)
    n_c = prod(cp_d.shape[:-1])

    norm_knots_list: list[Array] = []
    grev_list: list[Array] = []
    padded_kv: list[Array] = []
    padded_km: list[Array] = []
    for axis_idx, (kv, deg) in enumerate(zip(knots_t, degs, strict=True)):
        kv_norm, grev = _normalize_knots_and_greville_1d(kv, deg, geometry_dtype)
        norm_knots_list.append(kv_norm)
        grev_list.append(grev)
        padded_kv.append(_pad_axis_0(kv_norm, target_knots[axis_idx], zero))
        padded_km.append(
            _pad_axis_0(
                jnp.ones((kv_norm.shape[0],), dtype=jnp.bool_),
                target_knots[axis_idx],
                False,
            )
        )

    if param_dim == 1:
        param_coords = grev_list[0][:, None]
    else:
        mesh = jnp.meshgrid(*grev_list, indexing="ij")
        param_coords = jnp.stack(mesh, axis=-1).reshape((n_c, param_dim))

    cp_row = _pad_axis_0(cp_d.reshape((n_c, coord_dim)), target_ctrl, zero)
    cw_row = _pad_axis_0(w_d.reshape((n_c,)), target_ctrl, one)
    cpc_row = _pad_axis_0(param_coords, target_ctrl, zero)
    cmask_row = _pad_axis_0(jnp.ones((n_c,), dtype=jnp.bool_), target_ctrl, False)
    deg_row = jnp.asarray(degs, dtype=jnp.int32)
    p_measure: Array | None = None
    p_centroid: Array | None = None
    if compute_measure:
        p_measure, p_centroid = _patch_measure_and_centroid(
            cp_d, w_d, tuple(norm_knots_list), degs, q_order, geometry_dtype
        )
    return (
        cp_row,
        cw_row,
        cpc_row,
        cmask_row,
        tuple(padded_kv),
        tuple(padded_km),
        deg_row,
        p_measure,
        p_centroid,
    )


def _pad_patch_features(
    patch_features: ArrayLike | None,
    num_active: int,
    target_patches: int,
    /,
) -> Array | None:
    if patch_features is None:
        return None
    feat = jnp.asarray(patch_features)
    if feat.ndim != 2 or feat.shape[0] not in (num_active, target_patches):
        raise ValueError(
            f"patch_features must have shape ({num_active}, F) or "
            f"({target_patches}, F); got {feat.shape}."
        )
    if feat.shape[0] == num_active:
        return _pad_axis_0(feat, target_patches, jnp.asarray(0.0, dtype=feat.dtype))
    return feat


def _pack_nurbs_patches(
    unpacked: Sequence[tuple[Array, Array, tuple[Array, ...], tuple[int, ...]]],
    /,
    *,
    precomputed_measure: Array | None = None,
    precomputed_centroids: Array | None = None,
    patch_features: ArrayLike | None = None,
    quadrature_points_per_span: int | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    if not unpacked:
        raise ValueError("At least one NURBS patch is required.")
    q_order = (
        None
        if quadrature_points_per_span is None
        else positive_integer(quadrature_points_per_span, "quadrature_points_per_span")
    )
    geometry_dtype = jnp.dtype(
        jnp.float64 if dtype is None else real_precision_dtype_name(dtype)
    )
    param_dim, coord_dim, target_patches, target_ctrl, target_knots = (
        _resolve_pack_targets(
            unpacked,
            max_patches=max_patches,
            max_ctrl=max_ctrl,
            max_knots=max_knots,
        )
    )
    num_active = len(unpacked)
    compute_measure = precomputed_measure is None or precomputed_centroids is None
    zero = jnp.asarray(0.0, dtype=geometry_dtype)
    one = jnp.asarray(1.0, dtype=geometry_dtype)

    cp_rows: list[Array] = []
    cw_rows: list[Array] = []
    cpc_rows: list[Array] = []
    cmask_rows: list[Array] = []
    kv_rows: list[list[Array]] = [[] for _ in range(param_dim)]
    km_rows: list[list[Array]] = [[] for _ in range(param_dim)]
    deg_rows: list[Array] = []
    measure_rows: list[Array] = []
    centroid_rows: list[Array] = []

    for cp, w, knots_t, degs in unpacked:
        packed = _pack_one_nurbs_patch(
            cp,
            w,
            knots_t,
            degs,
            param_dim=param_dim,
            coord_dim=coord_dim,
            target_ctrl=target_ctrl,
            target_knots=target_knots,
            q_order=q_order,
            geometry_dtype=geometry_dtype,
            compute_measure=compute_measure,
        )
        cp_rows.append(packed[0])
        cw_rows.append(packed[1])
        cpc_rows.append(packed[2])
        cmask_rows.append(packed[3])
        for axis_idx in range(param_dim):
            kv_rows[axis_idx].append(packed[4][axis_idx])
            km_rows[axis_idx].append(packed[5][axis_idx])
        deg_rows.append(packed[6])
        if packed[7] is not None and packed[8] is not None:
            measure_rows.append(packed[7])
            centroid_rows.append(packed[8])

    measure_base = (
        jnp.stack(measure_rows, axis=0)
        if precomputed_measure is None
        else jnp.asarray(precomputed_measure, dtype=geometry_dtype)
    )
    centroid_base = (
        jnp.stack(centroid_rows, axis=0)
        if precomputed_centroids is None
        else jnp.asarray(precomputed_centroids, dtype=geometry_dtype)
    )
    return NURBSPatchSamples(
        control_points=_pad_axis_0(jnp.stack(cp_rows, axis=0), target_patches, zero),
        control_weights=_pad_axis_0(jnp.stack(cw_rows, axis=0), target_patches, one),
        control_param_coords=_pad_axis_0(
            jnp.stack(cpc_rows, axis=0), target_patches, zero
        ),
        control_mask=_pad_axis_0(jnp.stack(cmask_rows, axis=0), target_patches, False),
        knot_vectors=tuple(
            _pad_axis_0(jnp.stack(rows, axis=0), target_patches, zero) for rows in kv_rows
        ),
        knot_masks=tuple(
            _pad_axis_0(jnp.stack(rows, axis=0), target_patches, False)
            for rows in km_rows
        ),
        degrees=_pad_axis_0(
            jnp.stack(deg_rows, axis=0), target_patches, jnp.asarray(0, dtype=jnp.int32)
        ),
        patch_mask=_pad_axis_0(
            jnp.ones((num_active,), dtype=jnp.bool_), target_patches, False
        ),
        patch_measure=_pad_axis_0(measure_base, target_patches, zero),
        patch_centroids=_pad_axis_0(centroid_base, target_patches, zero),
        patch_features=_pad_patch_features(patch_features, num_active, target_patches),
        dtype=dtype,
    )


def nurbs_patch_samples_from_patches(
    patches: BlockComplex | Sequence[_NURBSPatchItem],
    /,
    *,
    patch_features: ArrayLike | None = None,
    quadrature_points_per_span: int | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    """Pack 1D curves, 2D surfaces, or 3D NURBS volumes into ``NURBSPatchSamples``."""
    from ..discretization.iga._volume import BlockComplex

    items: Sequence[object] = (
        patches.volumes if isinstance(patches, BlockComplex) else patches
    )
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError(
            "nurbs_patch_samples_from_patches requires a BlockComplex or sequence of NURBS patches."
        )
    unpacked = tuple(_unpack_nurbs_patch(item) for item in items)
    return _pack_nurbs_patches(
        unpacked,
        patch_features=patch_features,
        quadrature_points_per_span=quadrature_points_per_span,
        max_patches=max_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
        dtype=dtype,
    )


def nurbs_patch_samples_from_untrimmed_atlas(
    atlas: UntrimmedBRepAtlas,
    /,
    *,
    homogeneous_pool: ArrayLike | None = None,
    patch_features: ArrayLike | None = None,
    quadrature_plan: NURBSQuadraturePlan | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    """Build differentiable ``NURBSPatchSamples`` from an ``UntrimmedBRepAtlas``."""
    from .brep._nurbs_quadrature import NURBSQuadraturePlan
    from .brep._untrim import UntrimmedBRepAtlas

    if not isinstance(atlas, UntrimmedBRepAtlas):
        raise TypeError(
            "nurbs_patch_samples_from_untrimmed_atlas requires an UntrimmedBRepAtlas."
        )
    realized = atlas.realize_patches(homogeneous_pool)
    unpacked = tuple(_unpack_nurbs_patch(patch) for patch in realized)
    pre_measure: Array | None = None
    pre_centroids: Array | None = None
    if quadrature_plan is not None:
        if not isinstance(quadrature_plan, NURBSQuadraturePlan):
            raise TypeError("quadrature_plan must be a NURBSQuadraturePlan or None.")
        q_state = quadrature_plan.evaluate(atlas, homogeneous_pool=homogeneous_pool)
        pre_measure = q_state.patch_areas
        pre_centroids = q_state.patch_centroids
    return _pack_nurbs_patches(
        unpacked,
        precomputed_measure=pre_measure,
        precomputed_centroids=pre_centroids,
        patch_features=patch_features,
        max_patches=max_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
        dtype=dtype,
    )


def nurbs_patch_samples_from_brep(
    model: BRepModel,
    /,
    *,
    untrim_policy: UntrimPolicy | None = None,
    patch_features: ArrayLike | None = None,
    quadrature_points_per_span: int | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    """Untrim a ``BRepModel`` and pack its certified patches into ``NURBSPatchSamples``."""
    from .brep._model import BRepModel
    from .brep._untrim import untrim_brep_model, UntrimPolicy

    if not isinstance(model, BRepModel):
        raise TypeError("nurbs_patch_samples_from_brep requires a BRepModel.")
    if untrim_policy is not None and not isinstance(untrim_policy, UntrimPolicy):
        raise TypeError("untrim_policy must be an UntrimPolicy or None.")
    atlas = untrim_brep_model(model, policy=untrim_policy)
    if not atlas.evidence.accepted:
        reasons = "; ".join(reason for reason in atlas.evidence.reasons if reason)
        raise ValueError(
            f"BRepModel untrimming was refused before NURBS packing: {reasons}"
        )
    return nurbs_patch_samples_from_patches(
        atlas.patches,
        patch_features=patch_features,
        quadrature_points_per_span=quadrature_points_per_span,
        max_patches=max_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
        dtype=dtype,
    )


def nurbs_patch_samples_from_realization(
    realization: FixedTopologyBRepRealization,
    /,
    *,
    patch_features: ArrayLike | None = None,
    quadrature_plan: NURBSQuadraturePlan | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    """Pack a differentiable ``FixedTopologyBRepRealization`` into ``NURBSPatchSamples``."""
    from .brep._differentiable import (
        _RealizedBSplineSurfacePatch,
        FixedTopologyBRepRealization,
    )
    from .brep._nurbs_quadrature import NURBSQuadraturePlan
    from .brep._patches import BSplineSurfacePatch

    if not isinstance(realization, FixedTopologyBRepRealization):
        raise TypeError(
            "nurbs_patch_samples_from_realization requires a FixedTopologyBRepRealization."
        )
    nurbs_patches: list[BSplineSurfacePatch | _RealizedBSplineSurfacePatch] = []
    for patch in realization.patches:
        if not isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
            raise TypeError(
                "nurbs_patch_samples_from_realization requires all realized patches to be "
                f"BSplineSurfacePatch or realized NURBS surfaces; got {type(patch).__name__}."
            )
        nurbs_patches.append(patch)
    unpacked = tuple(_unpack_nurbs_patch(patch) for patch in nurbs_patches)
    pre_measure: Array | None = None
    pre_centroids: Array | None = None
    if quadrature_plan is not None:
        if not isinstance(quadrature_plan, NURBSQuadraturePlan):
            raise TypeError("quadrature_plan must be a NURBSQuadraturePlan or None.")
        q_state = quadrature_plan.evaluate(nurbs_patches)
        pre_measure = q_state.patch_areas
        pre_centroids = q_state.patch_centroids
    return _pack_nurbs_patches(
        unpacked,
        precomputed_measure=pre_measure,
        precomputed_centroids=pre_centroids,
        patch_features=patch_features,
        max_patches=max_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
        dtype=dtype,
    )


def nurbs_patch_samples_from_split(
    split_plan: PreparedNURBSPatchSplit,
    source: UntrimmedBRepAtlas
    | FixedTopologyBRepRealization
    | Sequence[BSplineSurfacePatch | _RealizedBSplineSurfacePatch],
    /,
    *,
    homogeneous_pool: ArrayLike | None = None,
    patch_features: ArrayLike | None = None,
    quadrature_plan: NURBSQuadraturePlan | None = None,
    max_patches: int | None = None,
    max_ctrl: int | None = None,
    max_knots: int | Sequence[int] | None = None,
    dtype: DTypeLike | None = None,
) -> NURBSPatchSamples:
    """Subdivide patches differentiably via ``split_plan`` and pack into ``NURBSPatchSamples``."""
    from .brep._differentiable import (
        _RealizedBSplineSurfacePatch,
        FixedTopologyBRepRealization,
    )
    from .brep._nurbs_quadrature import NURBSQuadraturePlan, PreparedNURBSPatchSplit
    from .brep._patches import BSplineSurfacePatch
    from .brep._untrim import UntrimmedBRepAtlas

    if not isinstance(split_plan, PreparedNURBSPatchSplit):
        raise TypeError(
            "nurbs_patch_samples_from_split requires a PreparedNURBSPatchSplit."
        )
    if isinstance(source, UntrimmedBRepAtlas):
        if split_plan.parent_pool_indices is not None:
            pool = (
                source.homogeneous_pool if homogeneous_pool is None else homogeneous_pool
            )
            child_homs = split_plan.apply_homogeneous(pool)
            child_patches = tuple(
                _RealizedBSplineSurfacePatch(
                    hom[..., :3] / hom[..., 3:4],
                    hom[..., 3],
                    uk,
                    vk,
                    ud,
                    vd,
                    parameter_domain=((0.0, 0.0), (1.0, 1.0)),
                )
                for hom, uk, vk, ud, vd in zip(
                    child_homs,
                    split_plan.child_u_knots,
                    split_plan.child_v_knots,
                    split_plan.child_u_degrees,
                    split_plan.child_v_degrees,
                    strict=True,
                )
            )
        else:
            child_patches = split_plan.apply_patches(
                source.realize_patches(homogeneous_pool)
            )
    else:
        if homogeneous_pool is not None:
            raise ValueError(
                "homogeneous_pool may only be provided when source is an UntrimmedBRepAtlas."
            )
        if isinstance(source, FixedTopologyBRepRealization):
            parent_patches: list[BSplineSurfacePatch | _RealizedBSplineSurfacePatch] = []
            for patch in source.patches:
                if not isinstance(
                    patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)
                ):
                    raise TypeError(
                        "nurbs_patch_samples_from_split requires NURBS patches in realization."
                    )
                parent_patches.append(patch)
            child_patches = split_plan.apply_patches(parent_patches)
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            child_patches = split_plan.apply_patches(source)
        else:
            raise TypeError(
                "nurbs_patch_samples_from_split source must be an UntrimmedBRepAtlas, "
                "FixedTopologyBRepRealization, or sequence of NURBS surface patches."
            )

    unpacked = tuple(_unpack_nurbs_patch(patch) for patch in child_patches)
    pre_measure: Array | None = None
    pre_centroids: Array | None = None
    if quadrature_plan is not None:
        if not isinstance(quadrature_plan, NURBSQuadraturePlan):
            raise TypeError("quadrature_plan must be a NURBSQuadraturePlan or None.")
        q_state = quadrature_plan.evaluate(child_patches)
        pre_measure = q_state.patch_areas
        pre_centroids = q_state.patch_centroids
    return _pack_nurbs_patches(
        unpacked,
        precomputed_measure=pre_measure,
        precomputed_centroids=pre_centroids,
        patch_features=patch_features,
        max_patches=max_patches,
        max_ctrl=max_ctrl,
        max_knots=max_knots,
        dtype=dtype,
    )


__all__ = [
    "BoundsPolicy",
    "GeometryComponent",
    "MeshTopologyKind",
    "RegionalGeometryMode",
    "RegionalPointLatentGeometry",
    "TensorGridLatentGeometry",
    "function_samples_from_geometry",
    "function_samples_from_mesh",
    "function_samples_from_point_cloud",
    "nurbs_patch_samples_from_brep",
    "nurbs_patch_samples_from_patches",
    "nurbs_patch_samples_from_realization",
    "nurbs_patch_samples_from_split",
    "nurbs_patch_samples_from_untrimmed_atlas",
]
