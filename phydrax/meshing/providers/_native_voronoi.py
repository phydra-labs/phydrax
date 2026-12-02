#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Conforming Voronoi polyhedra of a PLC solid through one native call.

The route places conforming seeds for the requested cell size
(``phydrax._meshcore.conforming_voronoi``): interior seeds mirrored across
the surface by exterior ghosts, sector seeds about sharp edges, corner seeds
and a body-centered cubic lattice. Every cell is the exact Voronoi cell of its
seed in the diagram of all seeds, hence closed and convex; the boundary is
formed by the bisector faces towards the ghosts. The published geometry is
the binary64 rounding of exact circumcenters; the combinatorics are decided
by exact predicates.

Certification contract. When every boundary vertex lies exactly on its
facet's plane (axis-aligned facets), the cells cover the PLC exactly and the
route requests ``volume_plc`` coverage. Otherwise the bisector boundary only
approximates the PLC, and the route requests ``volume_plc_fidelity``: a
certified two-sided distance bound between the cell union's exterior surface
and the PLC's exterior facets (a ``SourceBoundaryDistanceWitness``), accepted
against the request's ``maximum_deviation``, or the cell size h when none is
given. The volume error and its bound are reported in either case.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import final

import equinox as eqx
import numpy as np

import phydrax._meshcore as meshcore
from phydrax._bvh import bvh_nearest_items, bvh_overlap_pair_blocks, prepare_bvh
from phydrax._physical import SpatialCoordinateContract
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.discretization import CellMesh, PolyhedralConnectivity
from phydrax.discretization._cell_geometry import CellGeometrySpec
from phydrax.discretization._cell_geometry_validity import cell_geometry_id
from phydrax.discretization._exact_voronoi_geometry import (
    ExactVoronoiCellGeometrySource,
)
from phydrax.geometry._domain_coverage import PiecewiseLinearDomain
from phydrax.geometry._exact_polyhedral_geometry import (
    point_in_triangle3,
    point_on_segment3,
)
from phydrax.geometry._interval_enclosure import (
    Interval,
    interval_add,
    interval_multiply,
    interval_subtract,
)
from phydrax.geometry._piecewise_linear_boundary import (
    PiecewiseLinearBoundarySource,
    PiecewiseLinearDomainBoundaryOwner,
)
from phydrax.geometry._planar_chain_embedding import triangulate_planar_polygon
from phydrax.geometry._rational import fraction_down, fraction_up
from phydrax.geometry._source_boundary_records import SourceBoundaryDistanceWitness
from phydrax.meshing._association import GeometryAssociation, GeometrySourceEntityRole
from phydrax.meshing._certification_schedule import MeshCertificationSchedule
from phydrax.meshing._contracts import (
    MeshingFailure,
    MeshingFailureCategory,
    VolumeMeshingSpec,
)
from phydrax.meshing._controls import RegionControl
from phydrax.meshing._native_construction import (
    mesh_scope as _mesh_scope,
    NativeCertificationRequest,
    NativeMeshConstruction,
    NativeMeshOrganization,
)
from phydrax.meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
)
from phydrax.meshing._result import MeshingComplianceReport
from phydrax.meshing._sizing import (
    size_statistic,
    SizeCompliancePolicy,
    SizeControlStrength,
    UniformSizeControl,
)
from phydrax.meshing._trace import (
    MeshingStageKind,
    MeshingStageReport,
    MeshingStageStatus,
)
from phydrax.meshing._volume_generation import declared_plc_domain
from phydrax.meshing.providers._native_options import NativeMeshingOptions
from phydrax.meshing.providers._native_polyhedral import (
    _association,
    _face_group_connected,
    _source_scope_rows,
    polyhedral_support_issues,
)
from phydrax.meshing.providers._native_sources import NativePlcSource
from phydrax.typing import checked


# Dihedral angle above which a surface edge is a sharp feature: sector seeds
# and per-feature mirrors keep the bisector faces on both sides of the edge.
_SEED_FEATURE_ANGLE_DEGREES = 20.0

# Vertex and edge ancestry codes, indexing _ROLES.
_REGION, _VERTEX, _EDGE, _FACET = 0, 1, 2, 3
_ROLES = (
    GeometrySourceEntityRole.REGION,
    GeometrySourceEntityRole.VERTEX,
    GeometrySourceEntityRole.EDGE,
    GeometrySourceEntityRole.FACET,
)


def _sub3(
    first: tuple[Fraction, Fraction, Fraction],
    second: tuple[Fraction, Fraction, Fraction],
    /,
) -> tuple[Fraction, Fraction, Fraction]:
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def _cross3(
    first: tuple[Fraction, Fraction, Fraction],
    second: tuple[Fraction, Fraction, Fraction],
    /,
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _dot3(
    first: tuple[Fraction, Fraction, Fraction],
    second: tuple[Fraction, Fraction, Fraction],
    /,
) -> Fraction:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


type _ExactPoint3 = tuple[Fraction, Fraction, Fraction]
type _ExactTriangle3 = tuple[_ExactPoint3, _ExactPoint3, _ExactPoint3]
type _IntervalPair = tuple[np.ndarray, np.ndarray]


def _interval_pair(value: Interval, /) -> _IntervalPair:
    return (
        np.asarray(value[0], dtype=np.float64),
        np.asarray(value[1], dtype=np.float64),
    )


def _interval_cross3(first: _IntervalPair, second: _IntervalPair, /) -> _IntervalPair:
    left = _interval_pair(
        interval_multiply(
            (first[0][..., (1, 2, 0)], first[1][..., (1, 2, 0)]),
            (second[0][..., (2, 0, 1)], second[1][..., (2, 0, 1)]),
        )
    )
    right = _interval_pair(
        interval_multiply(
            (first[0][..., (2, 0, 1)], first[1][..., (2, 0, 1)]),
            (second[0][..., (1, 2, 0)], second[1][..., (1, 2, 0)]),
        )
    )
    return _interval_pair(interval_subtract(left, right))


def _interval_dot3(first: _IntervalPair, second: _IntervalPair, /) -> _IntervalPair:
    prod = _interval_pair(interval_multiply(first, second))
    xy = _interval_pair(
        interval_add(
            (prod[0][..., 0], prod[1][..., 0]),
            (prod[0][..., 1], prod[1][..., 1]),
        )
    )
    return _interval_pair(interval_add(xy, (prod[0][..., 2], prod[1][..., 2])))


def _bvh_all_pairs(
    first_min: np.ndarray,
    first_max: np.ndarray,
    second_min: np.ndarray,
    second_max: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    first_bvh = prepare_bvh(first_min, first_max, dtype=np.float64)
    second_bvh = prepare_bvh(second_min, second_max, dtype=np.float64)
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for left, right in bvh_overlap_pair_blocks(
        first_bvh, second_bvh, include_touching=True
    ):
        first_parts.append(left)
        second_parts.append(right)
    if not first_parts:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    return np.concatenate(first_parts), np.concatenate(second_parts)


def _ray_direction_signs(
    exponent: int,
    tri_normals_i: _IntervalPair,
    exact_normal: dict[int, _ExactPoint3],
    compute_exact_normal: Callable[[int], _ExactPoint3],
    tri_count: int,
    /,
) -> tuple[_ExactPoint3, _IntervalPair, np.ndarray] | None:
    direction: _ExactPoint3 = (
        Fraction(1),
        Fraction(exponent),
        Fraction(exponent * exponent + 1),
    )
    d_lo = np.asarray(
        (1.0, fraction_down(direction[1]), fraction_down(direction[2])),
        dtype=np.float64,
    )
    d_hi = np.asarray(
        (1.0, fraction_up(direction[1]), fraction_up(direction[2])),
        dtype=np.float64,
    )
    signs = np.zeros((tri_count,), dtype=np.int8)
    if np.all(np.isfinite(d_lo)) and np.all(np.isfinite(d_hi)):
        denom_lo, denom_hi = _interval_dot3(tri_normals_i, (d_lo[None, :], d_hi[None, :]))
        signs[denom_lo > 0.0] = 1
        signs[denom_hi < 0.0] = -1
        undecided = np.flatnonzero(signs == 0)
    else:
        undecided = np.arange(tri_count, dtype=np.int64)
    for tri_idx in undecided.tolist():
        normal = exact_normal.get(tri_idx)
        if normal is None:
            normal = compute_exact_normal(tri_idx)
            exact_normal[tri_idx] = normal
        exact_denom = _dot3(normal, direction)
        if exact_denom == 0:
            return None
        signs[tri_idx] = 1 if exact_denom > 0 else -1
    return direction, (d_lo, d_hi), signs


def _projected_ray_candidates(
    vertices_f64: np.ndarray,
    tri_rows: np.ndarray,
    tri_max_x: np.ndarray,
    act_seeds: np.ndarray,
    d_interval: _IntervalPair,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    dy_i = (d_interval[0][1], d_interval[1][1])
    dz_i = (d_interval[0][2], d_interval[1][2])
    vx, vy, vz = vertices_f64[:, 0], vertices_f64[:, 1], vertices_f64[:, 2]
    u_lo, u_hi = _interval_pair(
        interval_subtract((vy, vy), interval_multiply(dy_i, (vx, vx)))
    )
    v_lo, v_hi = _interval_pair(
        interval_subtract((vz, vz), interval_multiply(dz_i, (vx, vx)))
    )
    sx, sy, sz = act_seeds[:, 0], act_seeds[:, 1], act_seeds[:, 2]
    su_lo, su_hi = _interval_pair(
        interval_subtract((sy, sy), interval_multiply(dy_i, (sx, sx)))
    )
    sv_lo, sv_hi = _interval_pair(
        interval_subtract((sz, sz), interval_multiply(dz_i, (sx, sx)))
    )
    tri_uv_min = np.stack(
        (np.min(u_lo[tri_rows], axis=1), np.min(v_lo[tri_rows], axis=1)), axis=1
    )
    tri_uv_max = np.stack(
        (np.max(u_hi[tri_rows], axis=1), np.max(v_hi[tri_rows], axis=1)), axis=1
    )
    seed_uv_min = np.stack((su_lo, sv_lo), axis=1)
    seed_uv_max = np.stack((su_hi, sv_hi), axis=1)
    if (
        np.all(np.isfinite(tri_uv_min))
        and np.all(np.isfinite(tri_uv_max))
        and np.all(np.isfinite(seed_uv_min))
        and np.all(np.isfinite(seed_uv_max))
    ):
        local_seeds, tri_ids = _bvh_all_pairs(
            seed_uv_min, seed_uv_max, tri_uv_min, tri_uv_max
        )
        if not local_seeds.size:
            return local_seeds, tri_ids
        keep = tri_max_x[tri_ids] > sx[local_seeds]
        return local_seeds[keep], tri_ids[keep]
    # Extreme overflow fallback: test every triangle with max_x > seed_x.
    seed_parts: list[np.ndarray] = []
    tri_parts: list[np.ndarray] = []
    for local_idx in range(act_seeds.shape[0]):
        hits = np.flatnonzero(tri_max_x > sx[local_idx])
        if hits.size:
            seed_parts.append(np.full((hits.size,), local_idx, dtype=np.int64))
            tri_parts.append(hits)
    if not seed_parts:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    return np.concatenate(seed_parts), np.concatenate(tri_parts)


def _refuse_plc_boundary_seeds(
    seeds_f64: np.ndarray,
    tri_pts: np.ndarray,
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    get_exact_seed: Callable[[int], _ExactPoint3],
    get_exact_tri: Callable[[int], _ExactTriangle3],
    /,
) -> None:
    # 1. Point-on-triangle boundary rejection via 3D AABB BVH + exact orient3d filter.
    box_seeds, box_tris = _bvh_all_pairs(seeds_f64, seeds_f64, tri_min, tri_max)
    if box_seeds.size:
        orient = meshcore.exact_orient3d(
            tri_pts[box_tris, 0],
            tri_pts[box_tris, 1],
            tri_pts[box_tris, 2],
            seeds_f64[box_seeds],
        )
        coplanar = np.flatnonzero(orient == 0)
        if coplanar.size:
            cand_seeds = box_seeds[coplanar]
            cand_tris = box_tris[coplanar]
            order = np.argsort(cand_seeds, kind="stable")
            for seed_row, tri_idx in zip(
                cand_seeds[order].tolist(), cand_tris[order].tolist(), strict=True
            ):
                if point_in_triangle3(get_exact_seed(seed_row), get_exact_tri(tri_idx)):
                    raise MeshingFailure(
                        MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                        f"PLC seed {seeds_f64[seed_row].tolist()!r} lies on a source boundary facet.",
                        provider_code="plc_source_invalid_seed",
                        stage="volume_meshing",
                    )


def _plc_seed_shell_windings(
    vertices_f64: np.ndarray,
    tri_rows: np.ndarray,
    tri_pts: np.ndarray,
    tri_max: np.ndarray,
    seeds_f64: np.ndarray,
    regions: np.ndarray,
    region_count: int,
    exact_normals: dict[int, _ExactPoint3],
    get_exact_normal: Callable[[int], _ExactPoint3],
    get_exact_seed: Callable[[int], _ExactPoint3],
    get_exact_tri: Callable[[int], _ExactTriangle3],
    /,
) -> list[list[int] | None]:
    seed_count = seeds_f64.shape[0]
    tri_count = tri_rows.shape[0]
    # 2. Precompute directed-interval triangle edge vectors and normals once.
    tri_e1 = _interval_pair(
        interval_subtract((tri_pts[:, 1], tri_pts[:, 1]), (tri_pts[:, 0], tri_pts[:, 0]))
    )
    tri_e2 = _interval_pair(
        interval_subtract((tri_pts[:, 2], tri_pts[:, 2]), (tri_pts[:, 0], tri_pts[:, 0]))
    )
    tri_normals_i = _interval_cross3(tri_e1, tri_e2)
    tri_max_x = tri_max[:, 0]

    # Detect degenerate zero-normal triangles once: no ray direction can be generic.
    maybe_zero_normal = np.all(
        (tri_normals_i[0] <= 0.0) & (tri_normals_i[1] >= 0.0), axis=1
    )
    has_zero_normal = any(
        get_exact_normal(tri_idx) == (Fraction(0), Fraction(0), Fraction(0))
        for tri_idx in np.flatnonzero(maybe_zero_normal).tolist()
    )

    windings_by_seed: list[list[int] | None] = [None] * seed_count
    pending_seeds = list(range(seed_count))
    max_attempts = 0 if has_zero_normal else 8 * tri_count + 1
    for exponent in range(max_attempts):
        if not pending_seeds:
            break
        direction_data = _ray_direction_signs(
            exponent, tri_normals_i, exact_normals, get_exact_normal, tri_count
        )
        if direction_data is None:
            continue
        direction, d_interval, denom_signs = direction_data
        d_lo, d_hi = d_interval
        act_indices = np.asarray(pending_seeds, dtype=np.int64)
        act_seeds = seeds_f64[act_indices]
        local_seeds, tri_ids = _projected_ray_candidates(
            vertices_f64, tri_rows, tri_max_x, act_seeds, d_interval
        )
        counts = [[0] * region_count for _ in pending_seeds]
        seed_generic = [True] * len(pending_seeds)
        if local_seeds.size:
            a = tri_pts[tri_ids, 0]
            q = act_seeds[local_seeds]
            r0 = _interval_pair(interval_subtract((q, q), (a, a)))
            a_minus_q = (-r0[1], -r0[0])
            e1_c = (tri_e1[0][tri_ids], tri_e1[1][tri_ids])
            e2_c = (tri_e2[0][tri_ids], tri_e2[1][tri_ids])
            n_c = (tri_normals_i[0][tri_ids], tri_normals_i[1][tri_ids])
            d_b = (d_lo[None, :], d_hi[None, :])
            denom_c = _interval_dot3(n_c, d_b)
            t_num_c = _interval_dot3(n_c, a_minus_q)
            u_num_c = _interval_dot3(r0, _interval_cross3(d_b, e2_c))
            v_num_c = _interval_dot3(d_b, _interval_cross3(r0, e1_c))
            det_c = (-denom_c[1], -denom_c[0])
            w_num_c = _interval_pair(
                interval_subtract(
                    _interval_pair(interval_subtract(det_c, u_num_c)), v_num_c
                )
            )
            s_pos = denom_signs[tri_ids] > 0
            t_pos = np.where(s_pos, t_num_c[0] > 0.0, t_num_c[1] < 0.0)
            t_nonpos = np.where(s_pos, t_num_c[1] <= 0.0, t_num_c[0] >= 0.0)
            u_pos = np.where(s_pos, u_num_c[1] < 0.0, u_num_c[0] > 0.0)
            u_neg = np.where(s_pos, u_num_c[0] > 0.0, u_num_c[1] < 0.0)
            v_pos = np.where(s_pos, v_num_c[1] < 0.0, v_num_c[0] > 0.0)
            v_neg = np.where(s_pos, v_num_c[0] > 0.0, v_num_c[1] < 0.0)
            w_pos = np.where(s_pos, w_num_c[1] < 0.0, w_num_c[0] > 0.0)
            w_neg = np.where(s_pos, w_num_c[0] > 0.0, w_num_c[1] < 0.0)
            definite_miss = t_nonpos | u_neg | v_neg | w_neg
            definite_hit = t_pos & u_pos & v_pos & w_pos
            undecided = ~(definite_miss | definite_hit)
            for pair_idx in np.flatnonzero(definite_hit).tolist():
                local_seed = int(local_seeds[pair_idx])
                tri_idx = int(tri_ids[pair_idx])
                step = int(denom_signs[tri_idx])
                front, back = int(regions[tri_idx, 0]), int(regions[tri_idx, 1])
                if back >= 0:
                    counts[local_seed][back] += step
                if front >= 0:
                    counts[local_seed][front] -= step
            for pair_idx in np.flatnonzero(undecided).tolist():
                local_seed = int(local_seeds[pair_idx])
                if not seed_generic[local_seed]:
                    continue
                seed_row = pending_seeds[local_seed]
                tri_idx = int(tri_ids[pair_idx])
                tri = get_exact_tri(tri_idx)
                normal = get_exact_normal(tri_idx)
                query = get_exact_seed(seed_row)
                denom = _dot3(normal, direction)
                parameter = _dot3(normal, _sub3(tri[0], query)) / denom
                if parameter <= 0:
                    continue
                hit = (
                    query[0] + parameter * direction[0],
                    query[1] + parameter * direction[1],
                    query[2] + parameter * direction[2],
                )
                if not point_in_triangle3(hit, tri):
                    continue
                if any(
                    point_on_segment3(hit, tri[left], tri[right])
                    for left, right in ((0, 1), (1, 2), (2, 0))
                ):
                    seed_generic[local_seed] = False
                    continue
                step = 1 if denom > 0 else -1
                front, back = int(regions[tri_idx, 0]), int(regions[tri_idx, 1])
                if back >= 0:
                    counts[local_seed][back] += step
                if front >= 0:
                    counts[local_seed][front] -= step
        next_pending: list[int] = []
        for local_seed, seed_row in enumerate(pending_seeds):
            if seed_generic[local_seed]:
                windings_by_seed[seed_row] = counts[local_seed]
            else:
                next_pending.append(seed_row)
        pending_seeds = next_pending
    return windings_by_seed


def _classify_plc_seed_regions(
    source: NativePlcSource,
    triangles: np.ndarray,
    triangle_facets: np.ndarray,
    seeds: np.ndarray,
    /,
) -> np.ndarray:
    """Classify 3D seed points against exact PLC source regions (-1 outside).

    Uses a triangle BVH and interval-certified float64 filters before exact
    rational point-in-triangle and generic-direction ray winding checks against
    every declared PLC region shell. Seeds lying on any PLC boundary or
    interface triangle are refused.
    """
    complex_ = source.complex
    vertices_f64 = np.asarray(complex_.vertices, dtype=np.float64)
    tri_rows = np.asarray(triangles, dtype=np.int64)
    seeds_f64 = np.asarray(seeds, dtype=np.float64)
    region_count = len(complex_.region_ids)
    seed_count = seeds_f64.shape[0]
    tri_count = tri_rows.shape[0]
    result = np.full((seed_count,), -1, dtype=np.int64)
    if seed_count == 0 or tri_count == 0:
        return result

    regions = np.asarray(complex_.facet_regions, dtype=np.int64)[
        np.asarray(triangle_facets, dtype=np.int64)
    ]
    exact_vertices: dict[int, _ExactPoint3] = {}
    exact_tris: dict[int, _ExactTriangle3] = {}
    exact_normals: dict[int, _ExactPoint3] = {}
    exact_seeds: dict[int, _ExactPoint3] = {}

    def get_exact_vertex(vertex_idx: int, /) -> _ExactPoint3:
        point = exact_vertices.get(vertex_idx)
        if point is None:
            row = vertices_f64[vertex_idx]
            point = (
                Fraction.from_float(float(row[0])),
                Fraction.from_float(float(row[1])),
                Fraction.from_float(float(row[2])),
            )
            exact_vertices[vertex_idx] = point
        return point

    def get_exact_tri(tri_idx: int, /) -> _ExactTriangle3:
        tri = exact_tris.get(tri_idx)
        if tri is None:
            a, b, c = tri_rows[tri_idx].tolist()
            tri = (get_exact_vertex(a), get_exact_vertex(b), get_exact_vertex(c))
            exact_tris[tri_idx] = tri
        return tri

    def get_exact_normal(tri_idx: int, /) -> _ExactPoint3:
        normal = exact_normals.get(tri_idx)
        if normal is None:
            tri = get_exact_tri(tri_idx)
            normal = _cross3(_sub3(tri[1], tri[0]), _sub3(tri[2], tri[0]))
            exact_normals[tri_idx] = normal
        return normal

    def get_exact_seed(seed_row: int, /) -> _ExactPoint3:
        query = exact_seeds.get(seed_row)
        if query is None:
            row = seeds_f64[seed_row]
            query = (
                Fraction.from_float(float(row[0])),
                Fraction.from_float(float(row[1])),
                Fraction.from_float(float(row[2])),
            )
            exact_seeds[seed_row] = query
        return query

    tri_pts = vertices_f64[tri_rows]
    tri_min = np.min(tri_pts, axis=1)
    tri_max = np.max(tri_pts, axis=1)
    _refuse_plc_boundary_seeds(
        seeds_f64, tri_pts, tri_min, tri_max, get_exact_seed, get_exact_tri
    )

    windings_by_seed = _plc_seed_shell_windings(
        vertices_f64,
        tri_rows,
        tri_pts,
        tri_max,
        seeds_f64,
        regions,
        region_count,
        exact_normals,
        get_exact_normal,
        get_exact_seed,
        get_exact_tri,
    )

    for seed_row, windings in enumerate(windings_by_seed):
        if windings is None:
            raise MeshingFailure(
                MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                f"Unable to classify PLC seed {seeds_f64[seed_row].tolist()!r} unambiguously.",
                provider_code="plc_source_invalid_seed",
                stage="volume_meshing",
            )
        holders = [region for region, count in enumerate(windings) if count != 0]
        if len(holders) > 1:
            raise MeshingFailure(
                MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                f"PLC seed {seeds_f64[seed_row].tolist()!r} lies in overlapping source regions.",
                provider_code="plc_source_inconsistent_regions",
                stage="volume_meshing",
            )
        if len(holders) == 1:
            result[seed_row] = holders[0]
    return result


def _validate_plc_seeds(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    triangles: np.ndarray,
    triangle_facets: np.ndarray,
    /,
) -> None:
    """Verify every region seed lies in its declared region and every hole seed in void."""
    complex_ = source.complex
    for hole in specification.hole_seeds:
        _source_scope_rows(source, hole.scope, 3)
    points = [
        np.asarray(seed.point, dtype=np.float64)
        for seed in (*specification.region_seeds, *specification.hole_seeds)
    ]
    if not points:
        return
    if any(point.shape != (3,) or not np.all(np.isfinite(point)) for point in points):
        raise ValueError("PLC volume seeds must be finite three-dimensional points.")
    expected: list[int] = []
    for seed in specification.region_seeds:
        matches = [
            row
            for row, name in enumerate(complex_.region_ids)
            if name == seed.region_name
        ]
        if len(matches) != 1:
            raise MeshingFailure(
                MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                f"Region seed {seed.region_name!r} does not match one declared PLC region.",
                provider_code="plc_source_inconsistent_regions",
                stage="volume_meshing",
            )
        expected.append(matches[0])
    expected.extend([-1] * len(specification.hole_seeds))
    found = _classify_plc_seed_regions(
        source, triangles, triangle_facets, np.stack(points)
    )
    for point, region, wanted in zip(points, found.tolist(), expected, strict=True):
        if region == wanted:
            continue
        located = (
            "outside the solid"
            if region < 0
            else f"in region {complex_.region_ids[region]!r}"
        )
        raise MeshingFailure(
            MeshingFailureCategory.REGION_RESOLUTION_FAILED,
            f"PLC {'hole' if wanted < 0 else 'region'} seed {point.tolist()!r} "
            f"lies {located}"
            + (
                ""
                if wanted < 0
                else f", not in its source region {complex_.region_ids[wanted]!r}"
            )
            + ".",
            provider_code=(
                "plc_source_region_leak"
                if region < 0 or wanted < 0
                else "plc_source_inconsistent_regions"
            ),
            stage="volume_meshing",
        )


def _point_segment_distance(
    points: np.ndarray, first: np.ndarray, second: np.ndarray, /
) -> np.ndarray:
    """Euclidean distance from each point in ``points`` (N, 3) to segment (first, second)."""
    edge = second - first
    length_sq = float(np.dot(edge, edge))
    if length_sq <= 0.0:
        return np.linalg.norm(points - first, axis=1)
    t = np.clip(((points - first) @ edge) / length_sq, 0.0, 1.0)
    projection = first + t[:, None] * edge[None, :]
    return np.linalg.norm(points - projection, axis=1)


def voronoi_support_issues(
    source: NativePlcSource, specification: VolumeMeshingSpec, /
) -> tuple[str, ...]:
    """Admit an affine, sheet-free PLC and a uniform cell-size request."""
    issues = list(polyhedral_support_issues(source, specification))
    complex_ = source.complex
    if source.mapped_domain is not None or complex_.geometry is not None:
        issues.append("an affine PLC without a coordinate map")
    regions = np.asarray(complex_.facet_regions, dtype=np.int64)
    if np.any(regions[:, 0] == regions[:, 1]):
        issues.append("PLC facets between two regions or a region and the exterior")
    loop_edges = _polygon_edge_keys(source)
    if any(
        (min(a, b), max(a, b)) not in loop_edges
        for a, b in np.asarray(complex_.segments, dtype=np.int64).tolist()
    ):
        issues.append("PLC segments on facet polygon edges")
    polygon_vertices = set(np.asarray(complex_.polygon_vertices, dtype=np.int64).tolist())
    vertex_bank = np.asarray(source.scope_entity_ids(0), dtype=np.int64)
    for feature in specification.protected_features:
        if feature.scope.entity_dimension != 0:
            continue
        rows = np.flatnonzero(
            np.isin(vertex_bank, np.asarray(feature.scope.entity_ids, dtype=np.int64))
        )
        if not set(rows.tolist()) <= polygon_vertices:
            issues.append("protected PLC vertices on facet polygons")
    if not specification.size_controls:
        issues.append("a uniform size control giving the Voronoi cell size")
    for control in specification.region_controls:
        if not control.meshing_enabled:
            issues.append(
                "enabled region controls for every occupied conforming Voronoi region"
            )
        try:
            rows = _source_scope_rows(source, control.scope, 3)
        except MeshingFailure:
            issues.append("region controls scoped to one declared PLC region")
            continue
        if len(rows) != 1:
            issues.append("region controls scoped to one declared PLC region")
    return tuple(dict.fromkeys(issues))


def _polygon_edge_keys(source: NativePlcSource, /) -> set[tuple[int, int]]:
    offsets = np.asarray(source.complex.polygon_offsets, dtype=np.int64)
    loops = np.asarray(source.complex.polygon_vertices, dtype=np.int64)
    following = np.arange(1, loops.size + 1, dtype=np.int64)
    following[offsets[1:] - 1] = offsets[:-1]
    pairs = np.sort(np.stack((loops, loops[following]), axis=1), axis=1)
    return {(int(pair[0]), int(pair[1])) for pair in np.unique(pairs, axis=0).tolist()}


def _plc_triangles(source: NativePlcSource, /) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of the PLC polygons (exact ear clipping) and their polygons."""
    complex_ = source.complex
    offsets = np.asarray(complex_.polygon_offsets, dtype=np.int64)
    loops = np.asarray(complex_.polygon_vertices, dtype=np.int64)
    sizes = np.diff(offsets)
    if np.all(sizes == 3):
        return loops.reshape((-1, 3)), np.arange(sizes.size, dtype=np.int64)
    points = np.asarray(complex_.vertices, dtype=np.float64)
    triangles: list[tuple[int, int, int]] = []
    owners: list[int] = []
    for polygon in range(sizes.size):
        loop = loops[offsets[polygon] : offsets[polygon + 1]]
        if loop.size == 3:
            triangles.append((int(loop[0]), int(loop[1]), int(loop[2])))
            owners.append(polygon)
            continue
        exact = tuple(
            (Fraction(float(x)), Fraction(float(y)), Fraction(float(z)))
            for x, y, z in points[loop]
        )
        for a, b, c in triangulate_planar_polygon(exact):
            triangles.append((int(loop[a]), int(loop[b]), int(loop[c])))
            owners.append(polygon)
    return (
        np.asarray(triangles, dtype=np.int64).reshape((-1, 3)),
        np.asarray(owners, dtype=np.int64),
    )


@dataclass(frozen=True, slots=True)
class _Published:
    """Native cells, their canonical mesh and the canonical-to-native rows."""

    cells: meshcore.ConformingVoronoi
    mesh: CellMesh
    connectivity: PolyhedralConnectivity
    # Native cell and face of every canonical cell and face.
    cell_order: np.ndarray
    face_order: np.ndarray
    cell_regions: np.ndarray
    face_facets: np.ndarray


def _native_face_mesh(
    points: np.ndarray,
    offsets: np.ndarray,
    vertices: np.ndarray,
    owner: np.ndarray,
    neighbor: np.ndarray,
    cell_count: int,
    block_name: str,
    /,
) -> tuple[CellMesh, np.ndarray]:
    """``CellMesh.from_polyhedra`` over native faces with their two cells:
    every cell's loops in face order, the owner's as stored and the
    neighbor's reversed (packed, without per-loop arrays). Returns the mesh
    and the native face of every canonical face, read off the canonical
    cells' face lists (each a source cell's loops in their packed order)."""
    inner = np.flatnonzero(neighbor >= 0)
    cells = np.concatenate((owner, neighbor[inner]))
    faces = np.concatenate((np.arange(owner.size, dtype=np.int64), inner))
    reversed_ = np.concatenate(
        (np.zeros((owner.size,), dtype=np.bool_), np.ones((inner.size,), dtype=np.bool_))
    )
    order = np.lexsort((faces, cells))
    faces, reversed_ = faces[order], reversed_[order]
    sizes = np.diff(offsets)[faces]
    loops = np.repeat(np.arange(faces.size, dtype=np.int64), sizes)
    position = np.arange(loops.size, dtype=np.int64) - np.repeat(
        np.cumsum(sizes) - sizes, sizes
    )
    position = np.where(reversed_[loops], sizes[loops] - 1 - position, position)
    counts = np.bincount(cells, minlength=cell_count)
    mesh = CellMesh._from_packed_polyhedra(
        np.asarray(points, dtype=np.float64),
        counts,
        sizes,
        np.ones((faces.size,), dtype=np.bool_),
        vertices[offsets[faces][loops] + position],
        block_name=block_name,
        vertex_global_ids=None,
        cell_global_ids=None,
        numeric_version="0",
    )
    connectivity = mesh.connectivity
    if not isinstance(connectivity, PolyhedralConnectivity):
        raise TypeError("Native face publication must carry polyhedral connectivity.")
    sources = np.asarray(connectivity.cell_global_ids, dtype=np.int64)
    starts = (np.cumsum(counts) - counts)[sources]
    ends = np.cumsum(counts[sources])
    slots = np.arange(faces.size, dtype=np.int64) + np.repeat(
        starts - (ends - counts[sources]), counts[sources]
    )
    face_order = np.full(
        (np.asarray(connectivity.face_vertex_offsets).size - 1,), -1, dtype=np.int64
    )
    face_order[np.asarray(connectivity.cell_face_values, dtype=np.int64)] = faces[slots]
    return mesh, face_order


def _publish(cells: meshcore.ConformingVoronoi, /) -> _Published:
    offsets = np.asarray(cells.face_offsets, dtype=np.int64)
    vertices = np.asarray(cells.face_vertices, dtype=np.int32)
    sides = np.asarray(cells.face_cells, dtype=np.int64)
    cell_count = cells.cell_seeds.shape[0]
    mesh, face_order = _native_face_mesh(
        cells.vertices,
        offsets,
        vertices,
        sides[:, 0],
        sides[:, 1],
        cell_count,
        "conforming-voronoi",
    )
    connectivity = mesh.connectivity
    if not isinstance(connectivity, PolyhedralConnectivity):
        raise TypeError("Conforming Voronoi publication must stay polyhedral.")
    cell_order = np.asarray(connectivity.cell_global_ids, dtype=np.int64)
    if np.unique(cell_order).size != cell_count or face_order.size != offsets.size - 1:
        raise RuntimeError(
            "Canonical polyhedra must retain their native cells and faces."
        )
    return _Published(
        cells,
        mesh,
        connectivity,
        cell_order,
        face_order,
        np.asarray(cells.cell_regions, dtype=np.int32)[cell_order],
        np.asarray(cells.face_facets, dtype=np.int64)[face_order],
    )


def _names(
    names: tuple[str, ...], paths: tuple[tuple[str, ...], ...], rows: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    bank = np.empty((len(names),), dtype=object)
    bank[:] = names
    path_bank = np.empty((len(paths),), dtype=object)
    path_bank[:] = [tuple(path) for path in paths]
    return bank[rows], path_bank[rows]


@dataclass(frozen=True, slots=True)
class _Ancestry:
    """Per-entity PLC role code, source row and region-side rows."""

    codes: np.ndarray
    rows: np.ndarray
    sides: np.ndarray  # region rows (front, back) or -2 for no side
    residuals: np.ndarray


def _association_from(
    source: NativePlcSource,
    mesh: CellMesh,
    dimension: int,
    target_ids: np.ndarray,
    ancestry: _Ancestry,
    /,
) -> GeometryAssociation:
    complex_ = source.complex
    banks = (
        (complex_.region_ids, complex_.region_occurrence_paths),
        (complex_.vertex_ids, complex_.vertex_occurrence_paths),
        (complex_.plc_edge_ids, complex_.plc_edge_occurrence_paths),
        (complex_.facet_ids, complex_.facet_occurrence_paths),
    )
    count = ancestry.codes.size
    region_count = len(complex_.region_ids)
    region_slots = (*complex_.region_ids, None, None)
    stride = region_count + 2
    # Fast uniform path (e.g., all cells belong to one region).
    if (
        count > 0
        and bool(np.all(ancestry.codes == ancestry.codes[0]))
        and bool(np.all(ancestry.rows == ancestry.rows[0]))
        and bool(np.all(ancestry.sides == ancestry.sides[0]))
    ):
        code = int(ancestry.codes[0])
        row = int(ancestry.rows[0])
        names, occurrences = banks[code]
        s0, s1 = int(ancestry.sides[0, 0]), int(ancestry.sides[0, 1])
        return _association(
            source,
            mesh,
            dimension,
            target_ids,
            (names[row],) * count,
            (_ROLES[code],) * count,
            ancestry.residuals,
            ((region_slots[s0], region_slots[s1]),) * count,
            (tuple(occurrences[row]),) * count,
        )
    identifiers = np.empty((count,), dtype=object)
    paths = np.empty((count,), dtype=object)
    for code, (names, occurrences) in enumerate(banks):
        selected = ancestry.codes == code
        if np.any(selected):
            identifiers[selected], paths[selected] = _names(
                names, occurrences, ancestry.rows[selected]
            )
    # Pre-intern the (region, region) pair tuples so every row shares the same
    # pair objects rather than allocating one fresh 2-tuple per entity.
    pair_bank = np.empty((stride * stride,), dtype=object)
    for i, left in enumerate(region_slots):
        for j, right in enumerate(region_slots):
            pair_bank[i * stride + j] = (left, right)
    side_left = np.where(ancestry.sides[:, 0] < 0, region_count, ancestry.sides[:, 0])
    side_right = np.where(ancestry.sides[:, 1] < 0, region_count, ancestry.sides[:, 1])
    side_pairs = pair_bank[side_left * stride + side_right]
    roles = np.empty((len(_ROLES),), dtype=object)
    roles[:] = _ROLES
    return _association(
        source,
        mesh,
        dimension,
        target_ids,
        tuple(identifiers.tolist()),
        tuple(roles[ancestry.codes].tolist()),
        ancestry.residuals,
        tuple(side_pairs.tolist()),
        tuple(paths.tolist()),
    )


def _vertex_ancestry(
    source: NativePlcSource,
    published: _Published,
    triangles: np.ndarray,
    triangle_facets: np.ndarray,
    /,
    *,
    protected_corners: dict[int, float] | None = None,
) -> _Ancestry:
    """PLC corner, or facet of the nearest PLC triangle for boundary vertices, else region."""
    complex_ = source.complex
    cells = published.cells
    nearest = np.asarray(cells.vertex_triangles, dtype=np.int64)
    points = np.asarray(cells.vertices, dtype=np.float64)
    plc_points = np.asarray(complex_.vertices, dtype=np.float64)
    facet_regions = np.asarray(complex_.facet_regions, dtype=np.int64)
    count = nearest.size
    codes = np.full((count,), _REGION, dtype=np.int64)
    rows = np.zeros((count,), dtype=np.int64)
    sides = np.full((count, 2), -2, dtype=np.int64)
    residuals = np.zeros((count,), dtype=np.float64)
    # Vertices off the boundary lie in the region of any cell around them.
    offsets = np.asarray(cells.face_offsets, dtype=np.int64)
    owners = np.asarray(cells.face_cells, dtype=np.int64)[:, 0]
    rows[np.asarray(cells.face_vertices, dtype=np.int64)] = np.repeat(
        np.asarray(cells.cell_regions, dtype=np.int64)[owners], np.diff(offsets)
    )
    on_face = np.flatnonzero(nearest >= 0)
    if on_face.size:
        codes[on_face] = _FACET
        rows[on_face] = triangle_facets[nearest[on_face]]
        corners = plc_points[triangles[nearest[on_face]]]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        residuals[on_face] = np.abs(
            np.sum((points[on_face] - corners[:, 0]) * normal, axis=1)
        ) / np.linalg.norm(normal, axis=1)
        sides[on_face] = np.where(
            facet_regions[rows[on_face]] < 0, -2, facet_regions[rows[on_face]]
        )
        # Classify exact PLC corner images and requested protected corner witnesses.
        boundary_points = points[on_face]
        boundary_by_point: dict[tuple[float, float, float], list[int]] = {}
        for local_idx, point in enumerate(boundary_points.tolist()):
            boundary_by_point.setdefault((point[0], point[1], point[2]), []).append(
                local_idx
            )
        unmatched_protected: list[int] = []
        for plc_vertex, plc_point in enumerate(plc_points.tolist()):
            exact_hits = boundary_by_point.get((plc_point[0], plc_point[1], plc_point[2]))
            if exact_hits:
                for hit in exact_hits:
                    vertex_idx = int(on_face[hit])
                    codes[vertex_idx] = _VERTEX
                    rows[vertex_idx] = plc_vertex
                    residuals[vertex_idx] = 0.0
                    sides[vertex_idx] = (-2, -2)
            elif protected_corners is not None and plc_vertex in protected_corners:
                unmatched_protected.append(plc_vertex)
        if unmatched_protected:
            boundary_bvh = prepare_bvh(boundary_points, boundary_points, dtype=np.float64)
            query_points = plc_points[np.asarray(unmatched_protected, dtype=np.int64)]
            nearest_rows = np.asarray(
                bvh_nearest_items(boundary_bvh, query_points, k=1).items[:, 0],
                dtype=np.int64,
            )
            for plc_vertex, best in zip(
                unmatched_protected, nearest_rows.tolist(), strict=True
            ):
                if best < 0:
                    distances = np.linalg.norm(
                        boundary_points - plc_points[plc_vertex], axis=1
                    )
                    best = int(np.argmin(distances))
                    best_distance = float(distances[best])
                else:
                    best_distance = float(
                        np.linalg.norm(boundary_points[best] - plc_points[plc_vertex])
                    )
                vertex_idx = int(on_face[best])
                if codes[vertex_idx] != _VERTEX:
                    codes[vertex_idx] = _VERTEX
                    rows[vertex_idx] = plc_vertex
                    residuals[vertex_idx] = best_distance
                    sides[vertex_idx] = (-2, -2)
    return _Ancestry(codes, rows, sides, residuals)


def _plc_edge_facet_pairs(
    source: NativePlcSource, /
) -> dict[tuple[int, int], tuple[int, ...]]:
    """Map sorted incident PLC facet pairs to the PLC edge rows separating them."""
    complex_ = source.complex
    edge_by_pair: dict[tuple[int, int], int] = {
        (min(int(a), int(b)), max(int(a), int(b))): row
        for row, (a, b) in enumerate(complex_.plc_edge_vertices)
    }
    offsets = np.asarray(complex_.polygon_offsets, dtype=np.int64)
    loops = np.asarray(complex_.polygon_vertices, dtype=np.int64)
    poly_facets = np.asarray(complex_.polygon_facets, dtype=np.int64)
    edge_facets: dict[int, set[int]] = {}
    for polygon in range(poly_facets.size):
        facet = int(poly_facets[polygon])
        loop = loops[offsets[polygon] : offsets[polygon + 1]].tolist()
        n = len(loop)
        for index in range(n):
            a, b = int(loop[index]), int(loop[(index + 1) % n])
            edge_row = edge_by_pair.get((min(a, b), max(a, b)))
            if edge_row is not None:
                edge_facets.setdefault(edge_row, set()).add(facet)
    by_pair: dict[tuple[int, int], list[int]] = {}
    for edge_row, facets in edge_facets.items():
        if len(facets) == 2:
            f0, f1 = sorted(facets)
            by_pair.setdefault((f0, f1), []).append(edge_row)
    return {pair: tuple(rows) for pair, rows in by_pair.items()}


def _edge_ancestry(
    connectivity: PolyhedralConnectivity,
    face_facets: np.ndarray,
    cell_regions: np.ndarray,
    vertices: _Ancestry,
    /,
    *,
    source: NativePlcSource | None = None,
    points: np.ndarray | None = None,
) -> _Ancestry:
    """PLC edge, or facet of faces around each edge, else region of its cells."""
    edges = np.asarray(connectivity.edges, dtype=np.int64)
    count = edges.shape[0]
    # Facets and regions of the faces around each edge.
    face_offsets = np.asarray(connectivity.face_edge_offsets, dtype=np.int64)
    face_edges = np.asarray(connectivity.face_edge_values, dtype=np.int64)
    edge_faces = np.repeat(
        np.arange(face_offsets.size - 1, dtype=np.int64), np.diff(face_offsets)
    )
    edge_facet = np.full((count,), -1, dtype=np.int64)
    np.maximum.at(edge_facet, face_edges, face_facets[edge_faces])
    if cell_regions.size > 0 and bool(np.all(cell_regions == cell_regions[0])):
        sides = np.full((count, 2), -2, dtype=np.int64)
        sides[:, 0] = int(cell_regions[0])
        counts = np.ones((count,), dtype=np.int64)
    else:
        owner = np.asarray(connectivity.face_owner, dtype=np.int64)[edge_faces]
        neighbor = np.asarray(connectivity.face_neighbor, dtype=np.int64)[edge_faces]
        # Distinct (edge, region) pairs as one sortable key each.
        span = int(np.max(cell_regions, initial=0)) + 1
        keys = np.unique(
            np.concatenate(
                (
                    face_edges * span + cell_regions[owner],
                    (face_edges * span + cell_regions[np.maximum(neighbor, 0)])[
                        neighbor >= 0
                    ],
                )
            )
        )
        region_rows = np.stack((keys // span, keys % span), axis=1)
        starts = np.searchsorted(region_rows[:, 0], np.arange(count, dtype=np.int64))
        counts = np.bincount(region_rows[:, 0], minlength=count)
        sides = np.full((count, 2), -2, dtype=np.int64)
        sides[:, 0] = region_rows[starts, 1]
        second_side = counts > 1
        sides[second_side, 1] = region_rows[starts[second_side] + 1, 1]
    codes = np.where(edge_facet >= 0, _FACET, _REGION)
    rows = np.where(edge_facet >= 0, edge_facet, sides[:, 0])
    if np.any((codes == _REGION) & (counts != 1)):
        raise MeshingFailure(
            MeshingFailureCategory.ASSOCIATION_FAILED,
            "A cell edge off the PLC lies on a region interface.",
            provider_code="native_voronoi_association",
            stage="geometry_association",
        )
    first, second = edges[:, 0], edges[:, 1]
    residuals = np.maximum(vertices.residuals[first], vertices.residuals[second])
    if (
        source is not None
        and points is not None
        and len(source.complex.plc_edge_vertices)
    ):
        plc_points = np.asarray(source.complex.vertices, dtype=np.float64)
        by_pair = _plc_edge_facet_pairs(source)
        if by_pair:
            incident_facets: dict[int, set[int]] = {}
            for edge_row_idx, face_row_idx in zip(
                face_edges.tolist(), edge_faces.tolist(), strict=True
            ):
                facet_val = int(face_facets[face_row_idx])
                if facet_val >= 0:
                    incident_facets.setdefault(edge_row_idx, set()).add(facet_val)
            for edge_row_idx, facets_set in incident_facets.items():
                if len(facets_set) != 2:
                    continue
                f0, f1 = sorted(facets_set)
                candidates = by_pair.get((f0, f1))
                if not candidates:
                    continue
                ep = points[edges[edge_row_idx]]
                best_edge = -1
                best_residual = np.inf
                for candidate in candidates:
                    u, w = source.complex.plc_edge_vertices[candidate]
                    dist = float(
                        np.max(
                            _point_segment_distance(
                                ep, plc_points[int(u)], plc_points[int(w)]
                            )
                        )
                    )
                    if dist < best_residual:
                        best_residual = dist
                        best_edge = candidate
                if best_edge >= 0:
                    codes[edge_row_idx] = _EDGE
                    rows[edge_row_idx] = best_edge
                    residuals[edge_row_idx] = best_residual
                    sides[edge_row_idx] = (-2, -2)
    return _Ancestry(codes, rows, sides, residuals)


def _face_ancestry(
    source: NativePlcSource,
    connectivity: PolyhedralConnectivity,
    face_facets: np.ndarray,
    cell_regions: np.ndarray,
    vertices: _Ancestry,
    /,
) -> _Ancestry:
    facets = face_facets
    owner = np.asarray(connectivity.face_owner, dtype=np.int64)
    neighbor = np.asarray(connectivity.face_neighbor, dtype=np.int64)
    regions = cell_regions.astype(np.int64)
    bisector = facets < 0
    if np.any(
        bisector & (neighbor >= 0) & (regions[owner] != regions[np.maximum(neighbor, 0)])
    ):
        raise MeshingFailure(
            MeshingFailureCategory.ASSOCIATION_FAILED,
            "A material interface must retain its PLC facet witness.",
            provider_code="native_voronoi_association",
            stage="geometry_association",
        )
    facet_regions = np.asarray(source.complex.facet_regions, dtype=np.int64)
    codes = np.where(bisector, _REGION, _FACET)
    rows = np.where(bisector, regions[owner], facets)
    sides = np.where(
        bisector[:, None],
        regions[owner][:, None],
        facet_regions[np.maximum(facets, 0)],
    )
    sides = np.where(sides < 0, -2, sides)
    offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    residuals = np.maximum.reduceat(
        vertices.residuals[np.asarray(connectivity.face_vertex_values, dtype=np.int64)],
        offsets[:-1],
    )
    return _Ancestry(codes, rows, sides, residuals)


def _protected_corner_tolerances(
    source: NativePlcSource, specification: VolumeMeshingSpec, /
) -> dict[int, float]:
    """Map protected PLC vertex row indices to their tightest declared deviation."""
    if not specification.protected_features:
        return {}
    vertex_rows_by_key = {
        (identifier, tuple(path)): row
        for row, (identifier, path) in enumerate(
            zip(
                source.complex.vertex_ids,
                source.complex.vertex_occurrence_paths,
                strict=True,
            )
        )
    }
    tolerances: dict[int, float] = {}
    for feature in specification.protected_features:
        if feature.scope.entity_dimension != 0:
            continue
        for entity_id in np.asarray(feature.scope.entity_ids, dtype=np.int64).tolist():
            key = source.source_entity_key_for_scope(0, int(entity_id))
            row = vertex_rows_by_key.get((key[0], tuple(key[1])))
            if row is not None:
                previous = tolerances.get(row)
                tolerances[row] = (
                    feature.maximum_deviation
                    if previous is None
                    else min(previous, feature.maximum_deviation)
                )
    return tolerances


def _associations(
    source: NativePlcSource,
    published: _Published,
    triangles: np.ndarray,
    triangle_facets: np.ndarray,
    /,
    *,
    specification: VolumeMeshingSpec | None = None,
) -> tuple[GeometryAssociation, ...]:
    mesh, connectivity = published.mesh, published.connectivity
    protected_corners = (
        _protected_corner_tolerances(source, specification)
        if specification is not None
        else None
    )
    vertices = _vertex_ancestry(
        source,
        published,
        triangles,
        triangle_facets,
        protected_corners=protected_corners,
    )
    edges = _edge_ancestry(
        connectivity,
        published.face_facets,
        published.cell_regions,
        vertices,
        source=source,
        points=np.asarray(published.cells.vertices, dtype=np.float64),
    )
    faces = _face_ancestry(
        source, connectivity, published.face_facets, published.cell_regions, vertices
    )
    regions = published.cell_regions.astype(np.int64)
    cells = _Ancestry(
        np.full(regions.shape, _REGION, dtype=np.int64),
        regions,
        np.stack((regions, regions), axis=1),
        np.zeros(regions.shape, dtype=np.float64),
    )
    return (
        _association_from(
            source,
            mesh,
            0,
            np.asarray(mesh.entity_set(0).entity_ids, dtype=np.int64),
            vertices,
        ),
        _association_from(
            source,
            mesh,
            1,
            np.asarray(connectivity.edge_global_ids, dtype=np.int64),
            edges,
        ),
        _association_from(
            source,
            mesh,
            2,
            np.asarray(connectivity.face_global_ids, dtype=np.int64),
            faces,
        ),
        _association_from(
            source,
            mesh,
            3,
            np.asarray(connectivity.cell_global_ids, dtype=np.int64),
            cells,
        ),
    )


def _require_protected_voronoi_witnesses(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    published: _Published,
    associations: tuple[GeometryAssociation, ...],
    /,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    """Verify every protected PLC corner, curve, and facet witness and return compliance rows."""
    if not specification.protected_features:
        return (), ()
    complex_ = source.complex
    points = np.asarray(published.cells.vertices, dtype=np.float64)
    plc_points = np.asarray(complex_.vertices, dtype=np.float64)
    connectivity = published.connectivity
    edge_vertices = np.asarray(connectivity.edges, dtype=np.int64)
    plc_edge_by_key = {
        (identifier, tuple(path)): row
        for row, (identifier, path) in enumerate(
            zip(
                complex_.plc_edge_ids,
                complex_.plc_edge_occurrence_paths,
                strict=True,
            )
        )
    }
    requested: list[tuple[str, float]] = []
    achieved: list[tuple[str, float]] = []
    for feature in specification.protected_features:
        dimension = feature.scope.entity_dimension
        entity_ids = np.asarray(feature.scope.entity_ids, dtype=np.int64)
        expected_list = [
            source.source_entity_key_for_scope(dimension, int(identifier))
            for identifier in entity_ids.tolist()
        ]
        expected = {(key[0], tuple(key[1])) for key in expected_list}
        association = associations[dimension]
        expected_role = _ROLES[dimension + 1]
        matched_rows: dict[tuple[str, tuple[str, ...]], list[int]] = {
            key: [] for key in expected
        }
        for row_idx, (identifier, role, path) in enumerate(
            zip(
                association.source_entity_ids,
                association.source_roles,
                association.source_occurrence_paths,
                strict=True,
            )
        ):
            key = (identifier, tuple(path))
            if role is expected_role and key in matched_rows:
                matched_rows[key].append(row_idx)
        missing = [key for key, rows in matched_rows.items() if not rows]
        if missing:
            raise MeshingFailure(
                MeshingFailureCategory.ASSOCIATION_FAILED,
                f"Protected feature {feature.feature_id!r} has no conforming Voronoi descendants.",
                provider_code="native_voronoi_protected_feature",
                stage="geometry_association",
                entity_ids=tuple(int(value) for value in entity_ids.tolist()),
            )
        residuals = np.asarray(association.residuals, dtype=np.float64)
        target_ids = np.asarray(association.target_global_ids, dtype=np.int64)
        max_observed = 0.0
        failed_targets: list[int] = []
        for key, rows in matched_rows.items():
            row_array = np.asarray(rows, dtype=np.int64)
            key_residuals = residuals[row_array]
            max_observed = max(max_observed, float(np.max(key_residuals)))
            bad = row_array[key_residuals > feature.maximum_deviation]
            failed_targets.extend(int(value) for value in target_ids[bad].tolist())
            if dimension == 1:
                plc_edge_row = plc_edge_by_key.get(key)
                if plc_edge_row is not None:
                    u, w = complex_.plc_edge_vertices[plc_edge_row]
                    mesh_v = np.unique(edge_vertices[row_array].reshape(-1))
                    mesh_pts = points[mesh_v]
                    for endpoint in (plc_points[int(u)], plc_points[int(w)]):
                        end_dist = float(
                            np.min(np.linalg.norm(mesh_pts - endpoint, axis=1))
                        )
                        max_observed = max(max_observed, end_dist)
                        if end_dist > feature.maximum_deviation:
                            failed_targets.extend(
                                int(value) for value in target_ids[row_array].tolist()
                            )
        requested.append(
            (
                f"protected:{feature.feature_id}:maximum_deviation",
                feature.maximum_deviation,
            )
        )
        achieved.append(
            (f"protected:{feature.feature_id}:maximum_deviation", max_observed)
        )
        if feature.hard and (failed_targets or max_observed > feature.maximum_deviation):
            raise MeshingFailure(
                MeshingFailureCategory.COMPLIANCE_FAILED,
                f"Protected feature {feature.feature_id!r} exceeds its source deviation "
                f"({max_observed:g} > {feature.maximum_deviation:g}).",
                provider_code="native_voronoi_protected_feature",
                stage="geometry_association",
                entity_ids=tuple(sorted(set(failed_targets))),
            )
    return tuple(requested), tuple(achieved)


def _plc_patches(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    mesh: CellMesh,
    connectivity: PolyhedralConnectivity,
    face_ids: np.ndarray,
    facets: np.ndarray,
    zone_ids: dict[str, str],
    /,
    *,
    provider_code: str,
    empty_patch_faces: str,
    control_adjacent_zone_ids: tuple[str, ...] | None = None,
) -> list[MeshPatch]:
    """Build PLC facet patches and requested patch-control groups in O(N log N)."""
    complex_ = source.complex
    facet_regions = np.asarray(complex_.facet_regions, dtype=np.int64)
    patches: list[MeshPatch] = []
    valid_rows = np.flatnonzero(facets >= 0)
    if valid_rows.size:
        valid_facets = facets[valid_rows]
        order = np.argsort(valid_facets, kind="stable")
        sorted_rows = valid_rows[order]
        sorted_facets = valid_facets[order]
        unique_facets, split_starts = np.unique(sorted_facets, return_index=True)
        for facet, rows in zip(
            unique_facets.tolist(), np.split(sorted_rows, split_starts[1:]), strict=True
        ):
            patches.append(
                MeshPatch(
                    f"facet:{complex_.facet_ids[facet]}",
                    _mesh_scope(mesh, 2, face_ids[rows]),
                    connected=_face_group_connected(connectivity, rows),
                    adjacent_zone_ids=tuple(
                        zone_ids[complex_.region_ids[region]]
                        for region in facet_regions[facet].tolist()
                        if region >= 0
                    ),
                )
            )
    for control in specification.patch_controls:
        requested = np.asarray(control.scope.entity_ids, dtype=np.int64)
        rows = face_ids[np.isin(facets, _source_scope_rows(source, control.scope, 2))]
        if control.required and not rows.size:
            raise MeshingFailure(
                MeshingFailureCategory.COMPLIANCE_FAILED,
                f"Required patch {control.name!r} has no {empty_patch_faces}.",
                provider_code=provider_code,
                stage="organization",
                entity_ids=tuple(map(int, requested)),
            )
        if rows.size:
            adjacent = (
                tuple(zone_ids[name] for name in control.adjacent_region_names)
                if control_adjacent_zone_ids is None
                else control_adjacent_zone_ids
            )
            patches.append(
                MeshPatch(
                    control.name,
                    _mesh_scope(mesh, 2, rows),
                    adjacent_zone_ids=adjacent,
                )
            )
    return patches


def _append_uniform_size_compliance(
    control: UniformSizeControl,
    values: np.ndarray,
    policy: SizeCompliancePolicy,
    requested: list[tuple[str, float]],
    achieved: list[tuple[str, float]],
    issues: list[str],
    /,
) -> None:
    """Append uniform size-control target statistics and min/max compliance rows."""
    hard = control.strength is SizeControlStrength.HARD
    requested.append((f"size:{control.control_id}:target", control.target_size))
    target_tolerance = policy.absolute_tolerance + policy.relative_tolerance * abs(
        control.target_size
    )
    for statistic in policy.target_statistics:
        value = size_statistic(values, statistic)
        achieved.append((f"size:{control.control_id}:{statistic}_cell_size", value))
        if hard and abs(value - control.target_size) > target_tolerance:
            issues.append(f"size:{control.control_id}:{statistic}")
    for name, bound, value, below in (
        ("minimum", control.minimum_size, float(np.min(values)), True),
        ("maximum", control.maximum_size, float(np.max(values)), False),
    ):
        if bound is None:
            continue
        requested.append((f"size:{control.control_id}:{name}", bound))
        achieved.append((f"size:{control.control_id}:{name}_cell_size", value))
        bound_tolerance = policy.absolute_tolerance + policy.relative_tolerance * abs(
            bound
        )
        if hard and (
            value < bound - bound_tolerance if below else value > bound + bound_tolerance
        ):
            issues.append(f"{name}_size:{control.control_id}")


def _organization(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    published: _Published,
    associations: tuple[GeometryAssociation, ...],
    /,
) -> NativeMeshOrganization:
    mesh, connectivity = published.mesh, published.connectivity
    complex_ = source.complex
    cell_ids = np.asarray(connectivity.cell_global_ids, dtype=np.int64)
    face_ids = np.asarray(connectivity.face_global_ids, dtype=np.int64)
    controls_by_row: dict[int, RegionControl] = {}
    for control in specification.region_controls:
        if not control.meshing_enabled:
            raise MeshingFailure(
                MeshingFailureCategory.UNSUPPORTED_COMBINATION,
                "Conforming Voronoi meshing requires every region control to keep meshing enabled.",
                provider_code="native_voronoi_organization",
                stage="organization",
            )
        scoped_rows = _source_scope_rows(source, control.scope, 3)
        if len(scoped_rows) != 1:
            raise MeshingFailure(
                MeshingFailureCategory.UNSUPPORTED_COMBINATION,
                "Conforming Voronoi region controls must select one declared PLC region.",
                provider_code="native_voronoi_organization",
                stage="organization",
            )
        controls_by_row[scoped_rows[0]] = control
    seeds = {seed.region_name: seed for seed in specification.region_seeds}
    zones: list[MeshZone] = []
    for region, name in enumerate(complex_.region_ids):
        members = cell_ids[published.cell_regions == region]
        if not members.size:
            raise MeshingFailure(
                MeshingFailureCategory.ASSOCIATION_FAILED,
                f"PLC region {name!r} has no conforming Voronoi cells.",
                provider_code="native_voronoi_organization",
                stage="organization",
            )
        region_control = controls_by_row.get(region)
        seed = seeds.get(name)
        material_id = (
            region_control.material_id
            if region_control is not None
            else seed.material_id
            if seed is not None
            else None
        )
        region_role = (
            region_control.role
            if region_control is not None
            else seed.role
            if seed is not None
            else None
        )
        zones.append(
            MeshZone(
                name,
                MeshZoneRole.REGION,
                _mesh_scope(mesh, 3, members),
                material_id=material_id,
                region_role=region_role,
            )
        )
    zone_ids = {zone.name: zone.zone_id for zone in zones}
    facets = published.face_facets
    patches = _plc_patches(
        source,
        specification,
        mesh,
        connectivity,
        face_ids,
        facets,
        zone_ids,
        provider_code="native_voronoi_organization",
        empty_patch_faces="conforming Voronoi faces",
    )
    labels: list[MeshLabel] = []
    neighbor = np.asarray(connectivity.face_neighbor, dtype=np.int64)
    interface = np.flatnonzero((facets >= 0) & (neighbor >= 0))
    if interface.size:
        labels.append(MeshLabel("interface", _mesh_scope(mesh, 2, face_ids[interface])))
    # Meshing scopes store sorted entity IDs; attribute values follow that order.
    sorted_rows = np.argsort(cell_ids, kind="stable")
    all_cells = _mesh_scope(mesh, 3, cell_ids)
    seed_rows = np.asarray(published.cells.cell_seeds, dtype=np.int64)[
        published.cell_order
    ]
    attributes = (
        MeshAttribute(
            "voronoi_seed_index",
            MeshAttributeRole.MARKER,
            all_cells,
            seed_rows[sorted_rows],
        ),
        MeshAttribute(
            "voronoi_seed",
            MeshAttributeRole.USER,
            all_cells,
            np.asarray(published.cells.seeds, dtype=np.float64)[seed_rows[sorted_rows]],
        ),
    )
    return NativeMeshOrganization(
        patches=tuple(patches),
        zones=tuple(zones),
        labels=tuple(labels),
        attributes=attributes,
        associations=associations,
    )


def _scope_cells(
    source: NativePlcSource, published: _Published, control: UniformSizeControl, /
) -> np.ndarray:
    rows = _source_scope_rows(source, control.scope, control.scope.entity_dimension)
    if control.scope.entity_dimension == 3:
        return np.flatnonzero(np.isin(published.cell_regions, rows))
    faces = np.flatnonzero(np.isin(published.face_facets, rows))
    return np.unique(np.asarray(published.connectivity.face_owner, dtype=np.int64)[faces])


def _compliance(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    published: _Published,
    /,
    *,
    protected_requested: tuple[tuple[str, float], ...] = (),
    protected_achieved: tuple[tuple[str, float], ...] = (),
) -> MeshingComplianceReport:
    """Judge cell size: the edge of the cube of each cell's volume."""
    volumes = np.asarray(published.cells.cell_volumes, dtype=np.float64)
    sizes = np.cbrt(volumes[published.cell_order])
    policy = specification.size_compliance
    requested: list[tuple[str, float]] = []
    achieved: list[tuple[str, float]] = []
    issues: list[str] = []
    for control in specification.size_controls:
        if not isinstance(control, UniformSizeControl):
            issues.append(f"unsupported_size_control:{control.control_id}")
            continue
        rows = _scope_cells(source, published, control)
        if not rows.size:
            issues.append(f"empty_size_scope:{control.control_id}")
            continue
        _append_uniform_size_compliance(
            control, sizes[rows], policy, requested, achieved, issues
        )
    stats = np.asarray(published.cells.stats, dtype=np.float64)
    achieved.append(("voronoi:volume_error", float(stats[18])))
    achieved.append(("voronoi:volume_error_bound", float(stats[25])))
    achieved.append(("voronoi:exact_boundary", float(stats[24])))
    achieved.append(("voronoi:boundary_vertex_distance_over_size", float(stats[19])))
    achieved.append(("voronoi:repair_rounds", float(stats[14])))
    if stats[15] >= 0.0:
        achieved.extend(
            (
                ("voronoi:certified", float(stats[15])),
                ("voronoi:open_cell_edges", float(stats[16])),
                ("voronoi:delaunay_violations", float(stats[17])),
                ("voronoi:boundary_distance_bound_over_size", float(stats[20])),
            )
        )
    requested.extend(protected_requested)
    achieved.extend(protected_achieved)
    return MeshingComplianceReport(
        specification.specification_id,
        issues=tuple(issues),
        requested=tuple(requested),
        achieved=tuple(achieved),
    )


@dataclass(frozen=True, slots=True)
class _DeferredVoronoiProof:
    """Deferred kernel certification hook matching eager ``prove=True``."""

    vertices: np.ndarray
    triangles: np.ndarray
    regions: np.ndarray
    triangle_facets: np.ndarray
    cell_size: float
    mesh: CellMesh
    geometry: CellGeometrySpec
    candidate_cells: meshcore.ConformingVoronoi

    def prepare(self, construction: NativeMeshConstruction, /) -> NativeMeshConstruction:
        if (
            construction.mesh is not self.mesh
            or construction.geometry is not self.geometry
        ):
            raise ValueError(
                "The deferred Voronoi proof does not bind this mesh and geometry."
            )
        certified = meshcore.conforming_voronoi(
            self.vertices,
            self.triangles,
            self.regions,
            self.triangle_facets,
            size=self.cell_size,
            feature_angle_degrees=_SEED_FEATURE_ANGLE_DEGREES,
            prove=True,
        )
        if certified.status is not meshcore.MeshcoreStatus.OK:
            stats = np.asarray(certified.stats, dtype=np.float64)
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                "Conforming Voronoi cells failed after their repairs: "
                f"{int(stats[16])} open cell edges, {int(stats[17])} local Delaunay "
                f"violations, {int(stats[14])} repair rounds.",
                provider_code="native_voronoi_certification",
                stage="volume_fill",
            )
        for field_name in (
            "vertices",
            "face_offsets",
            "face_vertices",
            "face_cells",
            "cell_regions",
            "face_facets",
            "exact_offsets",
            "exact_values",
        ):
            if not np.array_equal(
                getattr(certified, field_name),
                getattr(self.candidate_cells, field_name),
            ):
                raise RuntimeError(
                    "Deferred conforming Voronoi certification did not match the candidate mesh."
                )
        stats = np.asarray(certified.stats, dtype=np.float64)
        if stats[15] < 0.0:
            raise RuntimeError(
                "Conforming Voronoi certification did not emit proof diagnostics."
            )
        proof_rows = (
            ("voronoi:certified", float(stats[15])),
            ("voronoi:open_cell_edges", float(stats[16])),
            ("voronoi:delaunay_violations", float(stats[17])),
            ("voronoi:boundary_distance_bound_over_size", float(stats[20])),
        )
        base = construction.compliance
        achieved_rows = list(base.achieved)
        existing_keys = {name for name, _ in achieved_rows}
        if "voronoi:certified" not in existing_keys:
            # Insert right after voronoi:repair_rounds so ordering matches eager prove=True.
            insert_at = next(
                (
                    index + 1
                    for index, (name, _) in enumerate(achieved_rows)
                    if name == "voronoi:repair_rounds"
                ),
                len(achieved_rows),
            )
            achieved_rows[insert_at:insert_at] = proof_rows
        return replace(
            construction,
            compliance=MeshingComplianceReport(
                base.specification_id,
                issues=base.issues,
                requested=base.requested,
                achieved=tuple(achieved_rows),
            ),
        )


@final
class _PreparedNativeVoronoi(StrictModule, NonTrainableState):
    source: NativePlcSource
    specification: VolumeMeshingSpec
    coordinate_contract: SpatialCoordinateContract
    cell_size: float = eqx.field(static=True)

    def __init__(
        self,
        source: NativePlcSource,
        specification: VolumeMeshingSpec,
        coordinate_contract: SpatialCoordinateContract,
        cell_size: float,
        /,
    ) -> None:
        self.source = source
        self.specification = specification
        self.coordinate_contract = coordinate_contract
        self.cell_size = cell_size

    def execute_with_proof(
        self, /, *, prove: bool = True
    ) -> tuple[NativeMeshConstruction, _DeferredVoronoiProof | None]:
        """Construct the cells and, when ``prove=False``, return the deferred proof hook."""
        complex_ = self.source.complex
        vertices = np.asarray(complex_.vertices, dtype=np.float64)
        triangles, polygons = _plc_triangles(self.source)
        triangle_facets = np.asarray(complex_.polygon_facets, dtype=np.int64)[polygons]
        _validate_plc_seeds(self.source, self.specification, triangles, triangle_facets)
        regions = np.asarray(complex_.facet_regions, dtype=np.int64)[triangle_facets]
        cells = meshcore.conforming_voronoi(
            vertices,
            triangles,
            regions,
            triangle_facets,
            size=self.cell_size,
            feature_angle_degrees=_SEED_FEATURE_ANGLE_DEGREES,
            prove=prove,
        )
        if cells.status is not meshcore.MeshcoreStatus.OK:
            stats = np.asarray(cells.stats, dtype=np.float64)
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                "Conforming Voronoi cells failed after their repairs: "
                f"{int(stats[16])} open cell edges, {int(stats[17])} local Delaunay "
                f"violations, {int(stats[14])} repair rounds.",
                provider_code="native_voronoi_certification",
                stage="volume_fill",
            )
        published = _publish(cells)
        associations = _associations(
            self.source,
            published,
            triangles,
            triangle_facets,
            specification=self.specification,
        )
        protected_requested, protected_achieved = _require_protected_voronoi_witnesses(
            self.source, self.specification, published, associations
        )
        organization = _organization(
            self.source, self.specification, published, associations
        )
        geometry = CellGeometrySpec.power(
            published.mesh,
            ExactVoronoiCellGeometrySource(
                cells.vertices,
                cells.exact_offsets,
                cells.exact_values,
                source_id=self.source.source_id,
                source_revision=self.source.source_revision,
            ),
        )
        domain = declared_plc_domain(complex_, triangles, polygons, self.source.source_id)
        if cells.stats[24] == 1.0:
            certification = NativeCertificationRequest(
                MeshCertificationSchedule("volume_plc"),
                self.source.source_id,
                self.source.source_revision,
                domain=domain,
                cell_regions=published.cell_regions,
            )
        else:
            certification = self._fidelity_request(published.mesh, geometry, domain)
        stages = (
            MeshingStageReport(
                MeshingStageKind.VOLUME_FILL,
                MeshingStageStatus.PASSED,
                input_ids=(complex_.complex_id,),
                output_ids=(published.mesh.mesh_id,),
                created_count=published.cell_order.size,
            ),
        )
        construction = NativeMeshConstruction(
            published.mesh,
            self.coordinate_contract,
            _compliance(
                self.source,
                self.specification,
                published,
                protected_requested=protected_requested,
                protected_achieved=protected_achieved,
            ),
            certification,
            geometry=geometry,
            organization=organization,
            stages=stages,
        )
        deferred = (
            None
            if prove
            else _DeferredVoronoiProof(
                vertices,
                triangles,
                regions,
                triangle_facets,
                self.cell_size,
                published.mesh,
                geometry,
                cells,
            )
        )
        return construction, deferred

    def execute(self, /, *, prove: bool = True) -> NativeMeshConstruction:
        """Construct the cells; ``prove`` runs the kernel's certification."""
        construction, _ = self.execute_with_proof(prove=prove)
        return construction

    def _fidelity_request(
        self, mesh: CellMesh, geometry: CellGeometrySpec, domain: PiecewiseLinearDomain, /
    ) -> NativeCertificationRequest:
        """The declared fidelity contract of a boundary that approximates the PLC."""
        tolerance = self.specification.maximum_deviation
        if tolerance is None:
            tolerance = self.cell_size
        if tolerance <= 0.0:
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                "The conforming Voronoi boundary approximates facets that are not "
                "axis-aligned and cannot meet a zero maximum_deviation.",
                provider_code="native_voronoi_certification",
                stage="source_witness",
            )
        return plc_fidelity_request(mesh, geometry, plc_fidelity_query(domain), tolerance)


def plc_fidelity_query(domain: PiecewiseLinearDomain, /) -> PiecewiseLinearBoundarySource:
    """The PLC's exterior facets as the source of a fidelity request."""
    return PiecewiseLinearBoundarySource(PiecewiseLinearDomainBoundaryOwner(domain), 2)


def plc_fidelity_request(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    query: PiecewiseLinearBoundarySource,
    tolerance: float,
    /,
) -> NativeCertificationRequest:
    """``volume_plc_fidelity``: a two-sided distance bound between the mesh's
    exterior surface and the PLC's exterior facets within ``tolerance``."""
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    witness = SourceBoundaryDistanceWitness(
        mesh_id=mesh.mesh_id,
        geometry_id=cell_geometry_id(geometry),
        topology_id=mesh.topology_id,
        source_id=query.source_id,
        source_revision=query.source_revision,
        source_query_id=query.source_query_id,
        reverse_tolerance=tolerance,
        target_facet_global_ids=face_ids[
            np.asarray(mesh.boundary_masks[2], dtype=np.bool_)
        ],
    )
    return NativeCertificationRequest(
        MeshCertificationSchedule("volume_plc_fidelity"),
        query.source_id,
        query.source_revision,
        fidelity_source=query,
        fidelity_tolerance=tolerance,
        fidelity_witness=witness,
    )


@checked
def prepare_native_voronoi(
    source: NativePlcSource,
    specification: VolumeMeshingSpec,
    options: NativeMeshingOptions,
    coordinate_contract: SpatialCoordinateContract,
    /,
) -> _PreparedNativeVoronoi:
    issues = voronoi_support_issues(source, specification)
    if options.route != "plc_conforming_voronoi":
        issues = (*issues, "the plc_conforming_voronoi route")
    if issues:
        raise MeshingFailure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "; ".join(issues),
            provider_code="native_voronoi_preflight",
            stage="source_inspection",
        )
    # The finest uniform control sets the seed spacing; compliance judges each.
    cell_size = min(
        control.target_size
        for control in specification.size_controls
        if isinstance(control, UniformSizeControl)
    )
    return _PreparedNativeVoronoi(source, specification, coordinate_contract, cell_size)


__all__ = ["prepare_native_voronoi", "voronoi_support_issues"]
