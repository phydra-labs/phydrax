#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, assert_never, final, Literal, overload, TypeAlias, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization._axis import (
    NonuniformCellAxisSpec,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from ...discretization.finite_volume._mapped import (
    MappedFiniteVolumeDiscretization,
    MappedFiniteVolumePlan,
    MappedPeriodicSeamPlan,
)
from ...discretization.finite_volume._structured import FiniteVolumePlan
from ...meshing._stretching import AbstractStretchingPlan
from ...nonlinear import Bisection, NonlinearTermination, scalar_root, ScalarRootProblem
from ...qualification._reference import ReferenceArtifactManifest
from ...typing import parse


AirfoilOGridBlending: TypeAlias = Literal["linear", "orthogonal-blend"]

_ArgsT = TypeVar("_ArgsT")
_DISTANCE_CHUNK_SIZE = 256


def _require_even_count(count: int, /) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer.")
    if count < 8 or count % 2:
        raise ValueError("count must be an even integer >= 8.")
    return count


def _require_positive_int(value: int, name: str, minimum: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _require_real_float(value: float, name: str, /) -> float:
    if (
        isinstance(value, bool)
        or isinstance(value, (complex, np.complexfloating))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _safe_sqrt(value: Array, /) -> Array:
    positive = value > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)


def _surface_from_loop(coordinates: Array, parameter: Array, /) -> Array:
    value = jnp.mod(parameter, 1.0)
    count = coordinates.shape[0]
    scaled = value * count
    index = jnp.floor(scaled).astype(jnp.int32) % count
    fraction = scaled - jnp.floor(scaled)
    start = coordinates[index]
    end = coordinates[(index + 1) % count]
    return start + fraction[..., None] * (end - start)


def _outward_loop_normals(coordinates: Array, /) -> Array:
    """Outward unit normals at each vertex of a clockwise planar loop."""
    previous = jnp.roll(coordinates, 1, axis=0)
    following = jnp.roll(coordinates, -1, axis=0)
    tangent_prev = coordinates - previous
    tangent_next = following - coordinates
    len_prev = _safe_sqrt(jnp.sum(tangent_prev * tangent_prev, axis=-1))
    len_next = _safe_sqrt(jnp.sum(tangent_next * tangent_next, axis=-1))
    unit_prev = tangent_prev / jnp.where(len_prev > 0.0, len_prev, 1.0)[..., None]
    unit_next = tangent_next / jnp.where(len_next > 0.0, len_next, 1.0)[..., None]
    # For a clockwise loop, the outward normal is (-dy, +dx).
    normal_prev = jnp.stack((-unit_prev[..., 1], unit_prev[..., 0]), axis=-1)
    normal_next = jnp.stack((-unit_next[..., 1], unit_next[..., 0]), axis=-1)
    averaged = normal_prev + normal_next
    norm = _safe_sqrt(jnp.sum(averaged * averaged, axis=-1))
    # At an exact 180-degree clockwise cusp, normal_prev + normal_next == 0 and
    # unit_prev - unit_next points outward along the symmetric cusp bisector.
    cusp = unit_prev - unit_next
    cusp_norm = _safe_sqrt(jnp.sum(cusp * cusp, axis=-1))
    fallback = jnp.where(
        (cusp_norm > 1.0e-12)[..., None],
        cusp / jnp.where(cusp_norm > 1.0e-12, cusp_norm, 1.0)[..., None],
        normal_next,
    )
    return jnp.where(
        (norm > 1.0e-12)[..., None],
        averaged / jnp.where(norm > 1.0e-12, norm, 1.0)[..., None],
        fallback,
    )


def _blend_o_grid_point(
    coordinates: Array,
    center: Array,
    radius: float,
    parameter: Array,
    radial: Array,
    blending: AirfoilOGridBlending,
    /,
) -> Array:
    inner = _surface_from_loop(coordinates, parameter)
    angle = -2.0 * jnp.pi * jnp.mod(parameter, 1.0)
    center_b = center.reshape((1,) * angle.ndim + (2,))
    outer = center_b + radius * jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
    linear = (1.0 - radial[..., None]) * inner + radial[..., None] * outer
    match blending:
        case "linear":
            return linear
        case "orthogonal-blend":
            vertex_normals = _outward_loop_normals(coordinates)
            count = coordinates.shape[0]
            scaled = jnp.mod(parameter, 1.0) * count
            index = jnp.floor(scaled).astype(jnp.int32) % count
            fraction = scaled - jnp.floor(scaled)
            raw_normal = vertex_normals[index] + fraction[..., None] * (
                vertex_normals[(index + 1) % count] - vertex_normals[index]
            )
            normal_length = _safe_sqrt(jnp.sum(raw_normal * raw_normal, axis=-1))
            unit_normal = (
                raw_normal
                / jnp.where(normal_length > 1.0e-12, normal_length, 1.0)[..., None]
            )
            ray = outer - inner
            ray_length = _safe_sqrt(jnp.sum(ray * ray, axis=-1))
            alignment = jnp.clip(
                jnp.sum(unit_normal * ray, axis=-1)
                / jnp.where(ray_length > 1.0e-12, ray_length, 1.0),
                0.0,
                1.0,
            )
            # Cubic Hermite tangent blending near r=0 decays smoothly as r*(1-r)^2
            # while keeping rays strictly outward-pointing even near sharp trailing edges.
            orthogonal_tangent = ray_length[..., None] * unit_normal
            weight = (radial * (1.0 - radial) ** 2 * alignment)[..., None]
            return linear + 0.5 * weight * (orthogonal_tangent - ray)
        case _:
            assert_never(blending)


def _point_to_loop_distance(loop: Array, point: Array, /) -> Array:
    lead = (1,) * (point.ndim - 1)
    loop_b = loop.reshape(lead + loop.shape)
    segment = (jnp.roll(loop, -1, axis=0) - loop).reshape(lead + loop.shape)
    displacement = point[..., None, :] - loop_b
    seg_sq = jnp.sum(segment * segment, axis=-1)
    safe_seg_sq = jnp.where(seg_sq > 0.0, seg_sq, 1.0)
    parameter = jnp.sum(displacement * segment, axis=-1) / safe_seg_sq
    projection = loop_b + jnp.clip(parameter, 0.0, 1.0)[..., None] * segment
    difference = point[..., None, :] - projection
    squared_distance = jnp.sum(difference * difference, axis=-1)
    return jnp.min(_safe_sqrt(squared_distance), axis=-1)


def closest_distance_to_loop(coordinates: ArrayLike, points: ArrayLike, /) -> Array:
    """Pure-JAX AD-safe Euclidean distance from planar points to a closed loop."""
    loop = jnp.asarray(coordinates)
    value = jnp.asarray(points, dtype=loop.dtype)
    if loop.ndim != 2 or loop.shape[1] != 2 or loop.shape[0] < 3:
        raise ValueError("Closed loop requires at least three planar vertices.")
    if value.ndim < 1 or value.shape[-1] != 2:
        raise ValueError("Airfoil closest points must be planar.")
    batch_shape = value.shape[:-1]
    flat_points = value.reshape((-1, 2))
    point_count = flat_points.shape[0]
    if point_count <= _DISTANCE_CHUNK_SIZE:
        distances = _point_to_loop_distance(loop, flat_points)
    else:
        distances = jax.lax.map(
            lambda pt: _point_to_loop_distance(loop, pt),
            flat_points,
            batch_size=_DISTANCE_CHUNK_SIZE,
        )
    return distances.reshape(batch_shape)


def _cosine_surface_abscissas(
    count: int, open_trailing_edge: bool, /
) -> tuple[Array, Array]:
    """Return lower (TE -> LE) and upper (LE -> TE) cosine-clustered abscissas."""
    half = count // 2
    if open_trailing_edge:
        # Uniform angular spacing 2*pi/(count - 1) around the leading edge preserves
        # exact TE vertices on both surfaces and exact vertical symmetry.
        beta_end = math.pi * float(half - 1) / (float(half) - 0.5)
        beta = jnp.linspace(0.0, beta_end, half, dtype=jnp.float64)
    else:
        beta = jnp.linspace(0.0, math.pi, half + 1, dtype=jnp.float64)
    x_lower = 0.5 * (1.0 + jnp.cos(beta))
    x_upper = x_lower[::-1]
    return x_lower, x_upper


def _assemble_surface_loop(
    x_lower: Array,
    y_lower: Array,
    x_upper: Array,
    y_upper: Array,
    open_trailing_edge: bool,
    /,
) -> Array:
    if open_trailing_edge:
        x_loop = jnp.concatenate((x_lower, x_upper), axis=0)
        y_loop = jnp.concatenate((y_lower, y_upper), axis=0)
    else:
        x_loop = jnp.concatenate((x_lower[:-1], x_upper[:-1]), axis=0)
        y_loop = jnp.concatenate((y_lower[:-1], y_upper[:-1]), axis=0)
    return jnp.stack((x_loop, y_loop), axis=-1)


def _naca4_camber_and_slope(
    x: Array, max_camber: float, camber_position: float, /
) -> tuple[Array, Array]:
    if max_camber == 0.0:
        zeros = jnp.zeros_like(x)
        return zeros, zeros
    p = camber_position
    front = x < p
    yc = jnp.where(
        front,
        max_camber / (p**2) * (2.0 * p * x - x**2),
        max_camber / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
    )
    dyc = jnp.where(
        front,
        2.0 * max_camber / (p**2) * (p - x),
        2.0 * max_camber / ((1.0 - p) ** 2) * (p - x),
    )
    return yc, dyc


def naca4_coordinates(
    digits: str,
    count: int = 64,
    /,
    *,
    closed_trailing_edge: bool = True,
) -> Array:
    """Clockwise closed NACA 4-digit airfoil loop starting at trailing edge."""
    if not isinstance(digits, str):
        raise TypeError("NACA 4-digit code must be a string.")
    if len(digits) != 4 or not digits.isascii() or not digits.isdigit():
        raise ValueError(f"NACA 4-digit code must be four ASCII digits; got {digits!r}.")
    if not isinstance(closed_trailing_edge, bool):
        raise TypeError("closed_trailing_edge must be a bool.")
    count_ = _require_even_count(count)
    max_camber = int(digits[0]) / 100.0
    camber_position = int(digits[1]) / 10.0
    thickness = int(digits[2:]) / 100.0
    if thickness <= 0.0:
        raise ValueError("NACA 4-digit thickness must be positive.")
    if max_camber > 0.0 and not (0.0 < camber_position < 1.0):
        raise ValueError("Cambered NACA 4-digit section requires 0 < p < 1.")
    open_te = not closed_trailing_edge
    x_lower, x_upper = _cosine_surface_abscissas(count_, open_te)
    a4 = -0.1036 if closed_trailing_edge else -0.1015

    def half_thickness(x: Array) -> Array:
        return (
            5.0
            * thickness
            * (
                0.2969 * _safe_sqrt(x)
                - 0.1260 * x
                - 0.3516 * x**2
                + 0.2843 * x**3
                + a4 * x**4
            )
        )

    yt_l = half_thickness(x_lower)
    yc_l, dyc_l = _naca4_camber_and_slope(x_lower, max_camber, camber_position)
    theta_l = jnp.arctan(dyc_l)
    xl = x_lower + yt_l * jnp.sin(theta_l)
    yl = yc_l - yt_l * jnp.cos(theta_l)

    yt_u = half_thickness(x_upper)
    yc_u, dyc_u = _naca4_camber_and_slope(x_upper, max_camber, camber_position)
    theta_u = jnp.arctan(dyc_u)
    xu = x_upper - yt_u * jnp.sin(theta_u)
    yu = yc_u + yt_u * jnp.cos(theta_u)
    return _assemble_surface_loop(xl, yl, xu, yu, open_te)


def _cst_class_function(x: Array, n1: float, n2: float, /) -> Array:
    pos_x = x > 0.0
    pos_1mx = (1.0 - x) > 0.0
    t1 = jnp.where(pos_x, jnp.where(pos_x, x, 1.0) ** n1, 0.0)
    t2 = jnp.where(pos_1mx, jnp.where(pos_1mx, 1.0 - x, 1.0) ** n2, 0.0)
    return t1 * t2


def _cst_shape_function(x: Array, weights: Array, /) -> Array:
    degree = weights.shape[0] - 1
    terms = tuple(
        weights[idx]
        * float(math.comb(degree, idx))
        * (x**idx)
        * ((1.0 - x) ** (degree - idx))
        for idx in range(degree + 1)
    )
    return jnp.sum(jnp.stack(terms, axis=0), axis=0)


def kulfan_cst_coordinates(
    upper_weights: ArrayLike,
    lower_weights: ArrayLike,
    /,
    *,
    count: int = 64,
    trailing_edge_thickness: float = 0.0,
    n1: float = 0.5,
    n2: float = 1.0,
) -> Array:
    """Differentiable clockwise Kulfan CST airfoil loop starting at trailing edge.

    Positive ``upper_weights`` build the upper surface (``y > 0``) and negative
    ``lower_weights`` build the lower surface (``y < 0``).
    """
    upper = jnp.asarray(upper_weights, dtype=jnp.float64)
    lower = jnp.asarray(lower_weights, dtype=jnp.float64)
    if upper.ndim != 1 or lower.ndim != 1 or upper.size == 0 or lower.size == 0:
        raise ValueError("CST weight vectors must be non-empty 1D arrays.")
    count_ = _require_even_count(count)
    dz_te = _require_real_float(trailing_edge_thickness, "trailing_edge_thickness")
    n1_ = _require_real_float(n1, "n1")
    n2_ = _require_real_float(n2, "n2")
    if dz_te < 0.0 or n1_ <= 0.0 or n2_ <= 0.0:
        raise ValueError("CST class exponents must be positive and TE thickness >= 0.")
    open_te = dz_te > 0.0
    x_lower, x_upper = _cosine_surface_abscissas(count_, open_te)
    y_lower = (
        _cst_class_function(x_lower, n1_, n2_) * _cst_shape_function(x_lower, lower)
        - 0.5 * dz_te * x_lower
    )
    y_upper = (
        _cst_class_function(x_upper, n1_, n2_) * _cst_shape_function(x_upper, upper)
        + 0.5 * dz_te * x_upper
    )
    return _assemble_surface_loop(x_lower, y_lower, x_upper, y_upper, open_te)


def _static_airfoil_o_grid_map(
    point: Array,
    /,
    *,
    coordinates: tuple[tuple[float, float], ...],
    center: tuple[float, float],
    radius: float,
    blending: AirfoilOGridBlending,
) -> Array:
    reference = jnp.asarray(point)
    points = jnp.asarray(coordinates, dtype=reference.dtype)
    center_array = jnp.asarray(center, dtype=reference.dtype)
    return _blend_o_grid_point(
        points,
        center_array,
        radius,
        reference[0],
        reference[1],
        blending,
    )


def _loop_has_self_intersection(points: np.ndarray, /) -> bool:
    """Return True if any non-adjacent edges of a closed planar loop intersect."""
    count = points.shape[0]
    starts = points
    ends = np.roll(points, -1, axis=0)
    seg = ends - starts
    min_x = np.minimum(starts[:, 0], ends[:, 0])
    max_x = np.maximum(starts[:, 0], ends[:, 0])
    min_y = np.minimum(starts[:, 1], ends[:, 1])
    max_y = np.maximum(starts[:, 1], ends[:, 1])
    for idx in range(count - 2):
        stop = count - 1 if idx == 0 else count
        if idx + 2 >= stop:
            continue
        other = slice(idx + 2, stop)
        bbox = (
            (max_x[idx] >= min_x[other])
            & (max_x[other] >= min_x[idx])
            & (max_y[idx] >= min_y[other])
            & (max_y[other] >= min_y[idx])
        )
        if not bool(np.any(bbox)):
            continue
        c_pts = starts[other][bbox]
        d_pts = ends[other][bbox]
        cd = seg[other][bbox]
        ab = seg[idx]
        a_pt = starts[idx]
        b_pt = ends[idx]
        o1 = ab[0] * (c_pts[:, 1] - a_pt[1]) - ab[1] * (c_pts[:, 0] - a_pt[0])
        o2 = ab[0] * (d_pts[:, 1] - a_pt[1]) - ab[1] * (d_pts[:, 0] - a_pt[0])
        o3 = cd[:, 0] * (a_pt[1] - c_pts[:, 1]) - cd[:, 1] * (a_pt[0] - c_pts[:, 0])
        o4 = cd[:, 0] * (b_pt[1] - c_pts[:, 1]) - cd[:, 1] * (b_pt[0] - c_pts[:, 0])
        if bool(np.any((o1 * o2 <= 0.0) & (o3 * o4 <= 0.0))):
            return True
    return False


@final
class AirfoilSectionPlan(StrictModule, NonTrainableState):
    """Closed, clockwise piecewise-linear airfoil section."""

    coordinates: Array
    source_manifest: ReferenceArtifactManifest | None
    chord: float = eqx.field(static=True)
    section_id: str = eqx.field(static=True)

    def __init__(
        self,
        coordinates: ArrayLike,
        /,
        *,
        source_manifest: ReferenceArtifactManifest | None = None,
    ) -> None:
        if source_manifest is not None and not isinstance(
            source_manifest, ReferenceArtifactManifest
        ):
            raise TypeError(
                "source_manifest must be a ReferenceArtifactManifest or None."
            )
        points = np.asarray(coordinates, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Airfoil section requires planar (N, 2) coordinates.")
        if points.shape[0] >= 2 and np.allclose(
            points[0], points[-1], rtol=0.0, atol=1.0e-14
        ):
            points = points[:-1]
        if points.shape[0] < 8:
            raise ValueError(
                "Airfoil section requires at least eight distinct planar points."
            )
        if np.any(~np.isfinite(points)):
            raise ValueError("Airfoil coordinates must be finite.")
        segments = np.roll(points, -1, axis=0) - points
        signed_area = 0.5 * np.sum(
            points[:, 0] * np.roll(points[:, 1], -1)
            - points[:, 1] * np.roll(points[:, 0], -1)
        )
        chord = float(np.max(points[:, 0]) - np.min(points[:, 0]))
        if (
            np.any(np.linalg.norm(segments, axis=-1) <= 1.0e-14)
            or not np.isfinite(signed_area)
            or abs(signed_area) <= 1.0e-14
            or not np.isfinite(chord)
            or chord <= 0.0
        ):
            raise ValueError("Airfoil coordinates are degenerate.")
        if _loop_has_self_intersection(points):
            raise ValueError("Airfoil loop must not self-intersect.")
        if signed_area > 0.0:
            points = np.concatenate((points[:1], points[:0:-1]), axis=0)
        value = jnp.asarray(points, dtype=jnp.float64)
        self.coordinates = value
        self.source_manifest = source_manifest
        self.chord = chord
        self.section_id = canonical_fingerprint(
            {
                "kind": "airfoil-section",
                "coordinates": array_tree_fingerprint(value),
                "source_manifest": None
                if source_manifest is None
                else source_manifest.manifest_id,
            }
        )

    def surface(self, parameter: ArrayLike, /) -> Array:
        return _surface_from_loop(self.coordinates, jnp.asarray(parameter))

    def closest_distance(self, points: ArrayLike, /) -> Array:
        return closest_distance_to_loop(self.coordinates, points)


@final
class PreparedAirfoilOGrid(StrictModule, NonTrainableState):
    discretization: MappedFiniteVolumeDiscretization
    wall_distance: Array
    minimum_cell_volume: Array
    finite: Array
    successful: Array
    grid_id: str = eqx.field(static=True)
    plan: AirfoilOGridPlan | None = None

    def with_coordinates(
        self, coordinates: ArrayLike, /
    ) -> tuple[MappedFiniteVolumeDiscretization, Array]:
        """Recompute traced mapped geometry and wall distance for shape AD."""
        if self.plan is None:
            raise ValueError("PreparedAirfoilOGrid has no bound AirfoilOGridPlan.")
        coords = jnp.asarray(coordinates, dtype=self.discretization.mapped_vertices.dtype)
        vertices = self.plan.vertices_for_coordinates(coords)
        discretization = self.discretization.with_vertices(vertices)
        wall_distance = self.plan.wall_distance_for_coordinates(
            coords, discretization.cell_centers
        )
        return discretization, wall_distance


def _prepare_radial_edges(
    radial_distribution: AbstractStretchingPlan | ArrayLike | None,
    radial: int,
    /,
) -> tuple[Array | None, object]:
    if radial_distribution is None:
        return None, None
    radial_fingerprint: object
    if isinstance(radial_distribution, AbstractStretchingPlan):
        if radial_distribution.count != radial:
            raise ValueError("radial_distribution.count must match radial_cells.")
        edges_host = np.asarray(radial_distribution.unit_nodes(), dtype=np.float64)
        radial_fingerprint = radial_distribution.plan_id
    else:
        edges_host = np.asarray(radial_distribution, dtype=np.float64)
        radial_fingerprint = array_tree_fingerprint(
            jnp.asarray(edges_host, dtype=jnp.float64)
        )
    if (
        edges_host.ndim != 1
        or edges_host.size != radial + 1
        or radial < 4
        or np.any(~np.isfinite(edges_host))
        or np.any(np.diff(edges_host) <= 0.0)
        or not np.isclose(edges_host[0], 0.0, rtol=0.0, atol=1.0e-12)
        or not np.isclose(edges_host[-1], 1.0, rtol=0.0, atol=1.0e-12)
    ):
        raise ValueError(
            "radial_distribution must define radial_cells >= 4 strictly increasing nodes on [0, 1]."
        )
    return jnp.asarray(edges_host, dtype=jnp.float64), radial_fingerprint


@final
class AirfoilOGridPlan(StrictModule, NonTrainableState):
    """O-grid map from one airfoil loop to a circular farfield with optional stretching."""

    section: AirfoilSectionPlan
    center: Array
    radial_edges: Array | None
    circumferential_cells: int = eqx.field(static=True)
    radial_cells: int = eqx.field(static=True)
    farfield_radius: float = eqx.field(static=True)
    blending: AirfoilOGridBlending = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        section: AirfoilSectionPlan,
        circumferential_cells: int,
        radial_cells: int,
        farfield_radius: float,
        /,
        *,
        center: ArrayLike | None = None,
        radial_distribution: AbstractStretchingPlan | ArrayLike | None = None,
        blending: AirfoilOGridBlending = "linear",
    ) -> None:
        if not isinstance(section, AirfoilSectionPlan):
            raise TypeError("section must be an AirfoilSectionPlan.")
        circumferential = _require_positive_int(
            circumferential_cells, "circumferential_cells", section.coordinates.shape[0]
        )
        radial = _require_positive_int(radial_cells, "radial_cells", 2)
        radius = _require_real_float(farfield_radius, "farfield_radius")
        blending_ = parse(blending, AirfoilOGridBlending, "blending")
        coords_host = np.asarray(section.coordinates, dtype=np.float64)
        center_host = (
            np.mean(coords_host, axis=0)
            if center is None
            else np.asarray(center, dtype=np.float64)
        )
        if center_host.shape != (2,) or np.any(~np.isfinite(center_host)):
            raise ValueError("center must be a finite planar (2,) coordinate.")
        maximum_radius = float(np.max(np.linalg.norm(coords_host - center_host, axis=-1)))
        if radius <= 1.5 * maximum_radius:
            raise ValueError(
                "Airfoil O-grid farfield_radius must exceed 1.5 * max radius."
            )
        radial_edges, radial_fingerprint = _prepare_radial_edges(
            radial_distribution, radial
        )
        center_ = jnp.asarray(center_host, dtype=jnp.float64)
        self.section = section
        self.circumferential_cells = circumferential
        self.radial_cells = radial
        self.farfield_radius = radius
        self.center = center_
        self.radial_edges = radial_edges
        self.blending = blending_
        payload: dict[str, object] = {
            "kind": "airfoil-o-grid",
            "section": section.section_id,
            "circumferential_cells": circumferential,
            "radial_cells": radial,
            "farfield_radius": radius,
            "center": array_tree_fingerprint(center_),
        }
        if radial_fingerprint is not None:
            payload["radial_distribution"] = radial_fingerprint
        if blending_ != "linear":
            payload["blending"] = blending_
        self.plan_id = canonical_fingerprint(payload)

    def coordinate_map(self, point: Array, /) -> Array:
        reference = jnp.asarray(point)
        return _blend_o_grid_point(
            self.section.coordinates,
            self.center,
            self.farfield_radius,
            reference[0],
            reference[1],
            self.blending,
        )

    def vertices_for_coordinates(self, coordinates: ArrayLike, /) -> Array:
        """Pure-JAX vertex array of shape ``(circumferential_cells+1, radial_cells+1, 2)``."""
        coords = jnp.asarray(coordinates)
        if coords.shape != self.section.coordinates.shape:
            raise ValueError(
                "Replacement airfoil coordinates must preserve vertex count."
            )
        dtype = coords.dtype
        surface_nodes = jnp.linspace(
            0.0, 1.0, self.circumferential_cells + 1, dtype=dtype
        )
        radial_nodes = (
            jnp.linspace(0.0, 1.0, self.radial_cells + 1, dtype=dtype)
            if self.radial_edges is None
            else self.radial_edges.astype(dtype)
        )
        s_grid = jnp.broadcast_to(
            surface_nodes[:, None],
            (self.circumferential_cells + 1, self.radial_cells + 1),
        )
        r_grid = jnp.broadcast_to(
            radial_nodes[None, :],
            (self.circumferential_cells + 1, self.radial_cells + 1),
        )
        return _blend_o_grid_point(
            coords,
            self.center.astype(dtype),
            self.farfield_radius,
            s_grid,
            r_grid,
            self.blending,
        )

    def wall_distance_for_coordinates(
        self, coordinates: ArrayLike, cell_centers: ArrayLike, /
    ) -> Array:
        """Pure-JAX wall distance from arbitrary cell centers to traced airfoil loop."""
        return closest_distance_to_loop(coordinates, cell_centers)

    def prepare(self, component_names: Sequence[str], /) -> PreparedAirfoilOGrid:
        names = tuple(str(name) for name in component_names)
        if not names or any(not name for name in names):
            raise ValueError("Airfoil O-grid component names are required.")
        normal_axis: UniformCellAxisSpec | NonuniformCellAxisSpec = (
            UniformCellAxisSpec(self.radial_cells)
            if self.radial_edges is None
            else NonuniformCellAxisSpec(self.radial_edges)
        )
        grid = TensorGridPlan(
            (
                UniformCellAxisSpec(self.circumferential_cells, periodic=True),
                normal_axis,
            ),
            axis_names=("surface", "normal"),
        ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
        reference = FiniteVolumePlan(grid, component_names=names).prepare()
        seam = MappedPeriodicSeamPlan(
            0, jnp.eye(2, dtype=jnp.float64), jnp.zeros((2,), dtype=jnp.float64)
        )
        center_host = np.asarray(self.center, dtype=np.float64)
        coordinate_map = partial(
            _static_airfoil_o_grid_map,
            coordinates=tuple(
                (float(point[0]), float(point[1]))
                for point in np.asarray(self.section.coordinates, dtype=np.float64)
            ),
            center=(float(center_host[0]), float(center_host[1])),
            radius=self.farfield_radius,
            blending=self.blending,
        )
        discretization = MappedFiniteVolumePlan(
            reference,
            coordinate_map,
            mapping_id=self.plan_id,
            periodic_seams=(seam,),
        ).prepare()
        wall_distance = self.section.closest_distance(discretization.cell_centers)
        minimum_volume = jnp.min(discretization.cell_volumes)
        finite = (
            jnp.all(jnp.isfinite(discretization.cell_centers))
            & jnp.all(jnp.isfinite(discretization.cell_volumes))
            & jnp.all(jnp.isfinite(wall_distance))
        )
        successful = finite & (minimum_volume > 0.0) & jnp.all(wall_distance > 0.0)
        return PreparedAirfoilOGrid(
            discretization,
            wall_distance,
            minimum_volume,
            finite,
            successful,
            canonical_fingerprint(
                {
                    "kind": "prepared-airfoil-o-grid",
                    "plan": self.plan_id,
                    "geometry": discretization.prepared_id,
                }
            ),
            self,
        )


@final
class RAE2822QualificationEvidence(StrictModule):
    lift_coefficient: Array
    target_lift_coefficient: Array
    lift_residual: Array
    tolerance: Array
    finite: Array
    successful: Array
    case_id: str = eqx.field(static=True)


@final
class RAE2822CasePlan(StrictModule, NonTrainableState):
    """Exact-artifact transonic RAE2822 fixed-lift case contract."""

    reference_manifest: ReferenceArtifactManifest
    mach: float = eqx.field(static=True)
    reynolds_number: float = eqx.field(static=True)
    target_lift_coefficient: float = eqx.field(static=True)
    reference_temperature: float = eqx.field(static=True)
    case_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_manifest: ReferenceArtifactManifest,
        /,
        *,
        mach: float,
        reynolds_number: float,
        target_lift_coefficient: float,
        reference_temperature: float,
    ) -> None:
        if not isinstance(reference_manifest, ReferenceArtifactManifest):
            raise TypeError("reference_manifest must be a ReferenceArtifactManifest.")
        mach_ = _require_real_float(mach, "mach")
        reynolds_ = _require_real_float(reynolds_number, "reynolds_number")
        target_ = _require_real_float(target_lift_coefficient, "target_lift_coefficient")
        temperature_ = _require_real_float(reference_temperature, "reference_temperature")
        if (
            not reference_manifest.commercial_use_permitted
            or not 0.6 < mach_ < 1.0
            or reynolds_ <= 0.0
            or temperature_ <= 0.0
        ):
            raise ValueError("RAE2822 case conditions or reference rights are invalid.")
        self.reference_manifest = reference_manifest
        self.mach = mach_
        self.reynolds_number = reynolds_
        self.target_lift_coefficient = target_
        self.reference_temperature = temperature_
        self.case_id = canonical_fingerprint(
            {
                "kind": "rae2822-fixed-lift-case",
                "reference": reference_manifest.manifest_id,
                "mach": mach_,
                "reynolds_number": reynolds_,
                "target_lift_coefficient": target_,
                "reference_temperature": temperature_,
            }
        )

    def qualify_lift(
        self, lift_coefficient: ArrayLike, /, *, tolerance: float
    ) -> RAE2822QualificationEvidence:
        lift = jnp.asarray(lift_coefficient)
        tolerance_ = jnp.asarray(tolerance, dtype=lift.dtype)
        residual = lift - self.target_lift_coefficient
        finite = jnp.isfinite(lift) & jnp.isfinite(tolerance_) & (tolerance_ > 0.0)
        return RAE2822QualificationEvidence(
            lift,
            jnp.asarray(self.target_lift_coefficient, dtype=lift.dtype),
            residual,
            tolerance_,
            finite,
            finite & (jnp.abs(residual) <= tolerance_),
            self.case_id,
        )


@final
class TransonicFixedLiftResult(StrictModule):
    angle_of_attack: Array
    lift_coefficient: Array
    residual: Array
    lower_angle: Array
    upper_angle: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


@final
class TransonicFixedLiftPlan(StrictModule, NonTrainableState):
    """Bracketed fixed-lift solve around one deterministic flow evaluator."""

    target_lift_coefficient: float = eqx.field(static=True)
    lower_angle: float = eqx.field(static=True)
    upper_angle: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        target_lift_coefficient: float,
        angle_bracket: tuple[float, float],
        /,
        *,
        tolerance: float = 1.0e-8,
        maximum_steps: int = 64,
    ) -> None:
        target = _require_real_float(target_lift_coefficient, "target_lift_coefficient")
        if not isinstance(angle_bracket, tuple) or len(angle_bracket) != 2:
            raise ValueError("angle_bracket must be a (lower, upper) pair.")
        lower = _require_real_float(angle_bracket[0], "lower_angle")
        upper = _require_real_float(angle_bracket[1], "upper_angle")
        tolerance_ = _require_real_float(tolerance, "tolerance")
        steps = _require_positive_int(maximum_steps, "maximum_steps", 1)
        if lower >= upper or tolerance_ <= 0.0:
            raise ValueError(
                "Fixed-lift target, bracket, or solver controls are invalid."
            )
        self.target_lift_coefficient = target
        self.lower_angle = lower
        self.upper_angle = upper
        self.tolerance = tolerance_
        self.maximum_steps = steps
        self.plan_id = canonical_fingerprint(
            {
                "kind": "transonic-fixed-lift",
                "target": target,
                "bracket": (lower, upper),
                "tolerance": tolerance_,
                "maximum_steps": steps,
            }
        )

    @overload
    def solve(
        self,
        lift_evaluator: Callable[[Array, None], ArrayLike],
        args: None = None,
        /,
    ) -> TransonicFixedLiftResult: ...

    @overload
    def solve(
        self,
        lift_evaluator: Callable[[Array, _ArgsT], ArrayLike],
        args: _ArgsT,
        /,
    ) -> TransonicFixedLiftResult: ...

    def solve(
        self,
        lift_evaluator: Callable[[Array, Any], ArrayLike],
        args: Any = None,
        /,
    ) -> TransonicFixedLiftResult:
        if not callable(lift_evaluator):
            raise TypeError("lift_evaluator must be callable.")
        problem = ScalarRootProblem(
            lambda angle, runtime_args: (
                jnp.asarray(lift_evaluator(angle, runtime_args))
                - self.target_lift_coefficient
            ),
            bracket=(self.lower_angle, self.upper_angle),
            problem_id=f"fixed-lift:{self.plan_id}",
        )
        result = scalar_root(
            problem,
            method=Bisection(),
            termination=NonlinearTermination(
                absolute_residual=self.tolerance,
                relative_residual=0.0,
                maximum_steps=self.maximum_steps,
                maximum_evaluations=2 * self.maximum_steps + 4,
                maximum_linear_iterations=1,
            ),
            args=args,
        )
        lift = jnp.asarray(lift_evaluator(result.root, args))
        return TransonicFixedLiftResult(
            result.root,
            lift,
            result.value,
            result.lower,
            result.upper,
            result.successful,
            self.plan_id,
        )


__all__ = [
    "AirfoilOGridBlending",
    "AirfoilOGridPlan",
    "AirfoilSectionPlan",
    "PreparedAirfoilOGrid",
    "RAE2822CasePlan",
    "RAE2822QualificationEvidence",
    "TransonicFixedLiftPlan",
    "TransonicFixedLiftResult",
    "closest_distance_to_loop",
    "kulfan_cst_coordinates",
    "naca4_coordinates",
]
