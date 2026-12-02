#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import importlib.metadata
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from scipy.spatial import ConvexHull

from benchmarks._meshing_surfaces import icosphere
from benchmarks.native_meshing import (
    _facets,
    _point_triangle_distances,
    _recover,
    _restricted_torus_surface,
    _sphere_distance,
    _sphere_samples,
    _surface_quality,
    _uv_torus,
    _zero_set_quality,
)
from phydrax._meshcore import (
    arrange_tetrahedra_exact,
    clip_reference_tetrahedron_exact,
    implicit_face_proposals,
    IntervalBoxProgram,
    IntervalBranchProgram,
    mesh_certify,
    mesh_remesh,
    meshcore_available,
    meshcore_identity,
    MeshcoreError,
    MeshcoreStatus,
    mixed_template,
    mixed_template_counts,
    MixedElementKind,
    parallel_for,
    PLC_SEARCH_BUDGET,
    PlcBoundaryPolicy,
    PlcEntityKind,
    PlcFailureReason,
    PlcRecovery3D,
    PlcSearchBudget,
    PlcSourceFailure,
    polygon_intersection_moments,
    polygon_intersection_simplices,
    polyhedron_clip_moments,
    prepare_plc_source,
    recover_plc,
    recover_plc_3d,
    relocated_tet_mesh_arrays,
    surface_envelope,
    TetMesh3D,
    TetMeshArrays,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
    TetMeshImplicitSource,
    TetMeshPlaneRefusal,
    TetMeshSourceComplex,
    TetMeshSourceEvidence,
    TetMeshUnmetReason,
    tetrahedron_dual_hexes,
    tetrahedron_intersection_moments,
    tetrahedron_intersection_simplices,
    triangle_dual_quads,
    zero_set_certify,
    zero_set_remesh,
)
from phydrax.geometry import (
    ConstrainedDelaunayTriangulation,
    DelaunayTriangulation,
    incircle,
    insphere,
    orient2d,
    orient3d,
    PowerDiagram,
    PredicateMode,
    VoronoiDiagram,
)
from phydrax.geometry._interval_enclosure import prepare_interval_function


pytestmark = [
    pytest.mark.meshcore,
    pytest.mark.skipif(
        not meshcore_available(),
        reason="native phydrax-meshcore library is not available",
    ),
]

EXACT = PredicateMode.EXACT
UNIT_TET = np.asarray(
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
)


def _signed_areas(corners: Any) -> Any:
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    return 0.5 * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])


def _tet_moments(vertices: Any) -> Any:
    volume = abs(np.linalg.det(vertices[1:] - vertices[0])) / 6.0
    return volume, volume * np.mean(vertices, axis=0)


def test_implicit_face_proposals_returns_aligned_writable_arrays() -> None:
    coefficients = np.zeros((2, 3, 10), dtype=np.float64)
    coefficients[:, 0, 1] = (1.0, 2.0)
    coefficients[:, 1, 2] = 1.0
    rows = np.asarray((1, 0), dtype=np.int64)
    points = np.asarray(((0.5, 0.5, 0.0), (0.125, 0.25, 0.0)), dtype=np.float64)
    proposals = implicit_face_proposals(coefficients, rows, points)
    if proposals is None:
        pytest.skip("optional implicit-face proposal entry is unavailable")
    first, second = proposals
    np.testing.assert_array_equal(first, np.asarray((0.25, 0.125), dtype=np.float64))
    np.testing.assert_array_equal(second, np.asarray((0.5, 0.25), dtype=np.float64))
    for result in proposals:
        assert result.dtype == np.dtype(np.float64)
        assert result.shape == (2,)
        assert result.flags.aligned and result.flags.writeable

    tiny = np.zeros((1, 3, 10), dtype=np.float64)
    tiny[0, 0, 1] = 2.0**-400
    tiny[0, 1, 2] = 2.0**-400
    assert (
        implicit_face_proposals(
            tiny,
            np.asarray((0,), dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
        )
        is None
    )


def test_implicit_face_proposals_declines_noncanonical_inputs() -> None:
    coefficients = np.zeros((1, 3, 10), dtype=np.float64)
    rows = np.zeros((2,), dtype=np.int64)
    points = np.zeros((2, 3), dtype=np.float64)
    assert implicit_face_proposals(coefficients[:, :, :9], rows, points) is None
    assert implicit_face_proposals(coefficients, rows.astype(np.int32), points) is None
    assert implicit_face_proposals(coefficients, rows[:1], points) is None
    assert implicit_face_proposals(coefficients, rows, points[:, :2]) is None
    assert implicit_face_proposals(coefficients, rows, points.astype(np.float32)) is None
    assert implicit_face_proposals(coefficients, rows, points[::-1]) is None
    assert (
        implicit_face_proposals(coefficients, np.asarray((-1, 0), dtype=np.int64), points)
        is None
    )
    assert (
        implicit_face_proposals(coefficients, np.asarray((0, 1), dtype=np.int64), points)
        is None
    )


def test_identity_reports_the_phydrax_release_and_source_hash() -> None:
    name, version, digest = meshcore_identity().split(" ")
    assert name == "phydrax-meshcore"
    assert version == importlib.metadata.version("phydrax")
    assert len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def test_tetrahedron_intersection_moments_match_analytic_cases() -> None:
    shifted_overlap = np.asarray(
        ((0.25, 0.25, 0.25), (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5))
    )
    shared_face = np.asarray(
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    )
    first = np.stack([UNIT_TET, UNIT_TET, UNIT_TET, UNIT_TET, UNIT_TET[[0, 2, 1, 3]]])
    second = np.stack(
        [UNIT_TET, 0.5 * UNIT_TET, UNIT_TET + 0.25, shared_face, UNIT_TET + 2.0]
    )
    volume, moment, status = tetrahedron_intersection_moments(first, second)

    np.testing.assert_array_equal(status, MeshcoreStatus.OK)
    expected = [
        _tet_moments(UNIT_TET),
        _tet_moments(0.5 * UNIT_TET),
        _tet_moments(shifted_overlap),
    ]
    for index, (expected_volume, expected_moment) in enumerate(expected):
        assert volume[index] == pytest.approx(expected_volume, rel=1e-14, abs=1e-16)
        np.testing.assert_allclose(moment[index], expected_moment, rtol=1e-13, atol=1e-16)
    # Coincident face contact and disjoint cells have exactly zero measure.
    assert volume[3] == 0.0 and volume[4] == 0.0
    np.testing.assert_array_equal(moment[3:], 0.0)


def test_tetrahedron_intersection_rejects_degenerate_cells() -> None:
    flat = UNIT_TET.copy()
    flat[3] = (0.25, 0.25, 0.0)
    volume, _, status = tetrahedron_intersection_moments(flat[None], UNIT_TET[None])
    assert status[0] == MeshcoreStatus.DEGENERATE_INPUT
    assert volume[0] == 0.0


def test_polygon_intersection_moments_handle_orientation_and_contact() -> None:
    square = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    shifted = square + 0.5
    collinear = np.asarray(((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    nonconvex = np.asarray(((0.0, 0.0), (2.0, 0.0), (1.0, 0.5), (2.0, 2.0), (0.0, 2.0)))
    first = np.zeros((4, 5, 2))
    second = np.zeros((4, 5, 2))
    first[0, :4], second[0, :4] = square, shifted
    first[1, :4], second[1, :4] = square[::-1], shifted
    first[2, :5], second[2, :4] = collinear, square + np.asarray((1.0, 0.0))
    first[3, :5], second[3, :4] = nonconvex, square
    area, moment, status = polygon_intersection_moments(
        first, np.asarray((4, 4, 5, 5)), second, np.asarray((4, 4, 4, 4))
    )

    np.testing.assert_array_equal(
        status,
        (
            MeshcoreStatus.OK,
            MeshcoreStatus.OK,
            MeshcoreStatus.OK,
            MeshcoreStatus.INVALID_INPUT,
        ),
    )
    np.testing.assert_allclose(area[:2], 0.25, rtol=1e-15)
    np.testing.assert_allclose(moment[:2], 0.25 * 0.75, rtol=1e-15)
    assert area[2] == 0.0


def test_polyhedron_clip_moments_match_analytic_halves() -> None:
    corner = np.asarray(
        ((0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5))
    )
    full_volume, full_moment = _tet_moments(UNIT_TET)
    corner_volume, corner_moment = _tet_moments(corner)
    normals = np.asarray(((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)))[:, None, :]
    offsets = np.asarray((0.5, 0.0, -1.0))[:, None]
    volume, moment, status = polyhedron_clip_moments(
        normals, offsets, np.ones(3, dtype=np.int32), np.stack([UNIT_TET] * 3)
    )

    np.testing.assert_array_equal(status, MeshcoreStatus.OK)
    assert volume[0] == pytest.approx(full_volume - corner_volume, rel=1e-14)
    np.testing.assert_allclose(moment[0], full_moment - corner_moment, rtol=1e-13)
    # A halfspace through a face keeps the whole cell; a separating one keeps nothing.
    assert volume[1] == pytest.approx(full_volume, rel=1e-15)
    assert volume[2] == 0.0


def test_intersection_simplices_partition_the_clipped_moments() -> None:
    rng = np.random.default_rng(4)
    first = rng.random((40, 4, 3))
    second = 0.3 + rng.random((40, 4, 3))
    simplices, counts, volume, moment, status = tetrahedron_intersection_simplices(
        first, second
    )
    np.testing.assert_array_equal(status, MeshcoreStatus.OK)
    # This route measures its emitted carriers; symbolic moments integrate the
    # exact intersection instead. Verify the represented partition independently.
    present = np.arange(simplices.shape[1])[None, :] < counts[:, None]
    edges = simplices[..., 1:, :] - simplices[..., :1, :]
    signed = np.sum(edges[..., 0, :] * np.cross(edges[..., 1, :], edges[..., 2, :]), -1)
    measures = np.where(present, signed / 6.0, 0.0)
    np.testing.assert_allclose(np.sum(measures, axis=1), volume, atol=1e-15)
    np.testing.assert_allclose(
        np.sum(measures[..., None] * np.mean(simplices, axis=2), axis=1),
        moment,
        atol=1e-15,
    )
    assert np.all(counts[volume == 0.0] == 0)

    square = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    triangles, triangle_counts, area, _, polygon_status = polygon_intersection_simplices(
        square[None], (4,), (square + 0.5)[None], (4,)
    )
    assert polygon_status[0] == MeshcoreStatus.OK and triangle_counts[0] == 4
    corner_edges = triangles[0, :4, 1:] - triangles[0, :4, :1]
    corner_areas = 0.5 * (
        corner_edges[:, 0, 0] * corner_edges[:, 1, 1]
        - corner_edges[:, 0, 1] * corner_edges[:, 1, 0]
    )
    assert np.all(corner_areas > 0.0)
    assert np.sum(corner_areas) == pytest.approx(area[0], rel=1e-15)


def test_delaunay_2d_is_exactly_empty_circle_on_random_and_lattice_points() -> None:
    rng = np.random.default_rng(0)
    random_points = rng.random((200, 2))
    lattice = np.asarray(
        np.stack(np.meshgrid(np.arange(6.0), np.arange(6.0)), axis=-1),
        dtype=np.float64,
    ).reshape((-1, 2))
    for points in (random_points, lattice):
        triangulation = DelaunayTriangulation(points)
        _assert_empty_circles(points, triangulation.simplices)
        corners = points[triangulation.simplices]
        area = np.sum(_signed_areas(corners))
        assert area == pytest.approx(ConvexHull(points).volume, rel=1e-12)
        assert triangulation.evidence.predicate_mode is PredicateMode.EXACT
    repeated = DelaunayTriangulation(lattice)
    np.testing.assert_array_equal(
        repeated.simplices, DelaunayTriangulation(lattice).simplices
    )


def test_delaunay_2d_reports_duplicates_and_rejects_collinear_points() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)))
    triangulation = DelaunayTriangulation(points)
    np.testing.assert_array_equal(triangulation.vertex_map, (0, 1, 2, 1, 4))
    assert triangulation.evidence.duplicate_count == 1
    assert 3 not in triangulation.simplices
    with pytest.raises(ValueError, match="span"):
        DelaunayTriangulation(np.asarray(((0.0, 0.0), (1.0, 1.0), (2.0, 2.0))))


def test_delaunay_3d_is_exactly_empty_sphere_and_fills_the_hull() -> None:
    rng = np.random.default_rng(1)
    random_points = rng.random((60, 3))
    lattice = np.asarray(
        np.stack(np.meshgrid(*(np.arange(4.0),) * 3), axis=-1),
        dtype=np.float64,
    ).reshape((-1, 3))
    for points in (random_points, lattice):
        tetrahedra = DelaunayTriangulation(points).simplices
        a, b, c, d = (points[tetrahedra[:, index]] for index in range(4))
        assert np.all(orient3d(a, b, c, d, mode=EXACT).signs == 1)
        for query in points:
            signs = insphere(
                a, b, c, d, np.broadcast_to(query, a.shape), mode=EXACT
            ).signs
            assert np.all(signs <= 0)
        volume = np.sum(np.linalg.det(np.stack((b - a, c - a, d - a), axis=1))) / 6.0
        assert volume == pytest.approx(ConvexHull(points).volume, rel=1e-12)


def _assert_empty_circles(points: Any, triangles: Any) -> None:
    a, b, c = (points[triangles[:, index]] for index in range(3))
    assert np.all(orient2d(a, b, c, mode=EXACT).signs == 1)
    for query in points:
        signs = incircle(a, b, c, np.broadcast_to(query, a.shape), mode=EXACT).signs
        assert np.all(signs <= 0)


def _segment_coverage(triangulation: Any, segments: Any) -> None:
    points = triangulation.points
    triangles = triangulation.triangles
    for segment_id, (start, stop) in enumerate(segments):
        cells, corners = np.nonzero(triangulation.segment_ids == segment_id)
        edges = np.stack(
            (triangles[cells, (corners + 1) % 3], triangles[cells, (corners + 2) % 3]),
            axis=1,
        )
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        a, b = points[start], points[stop]
        ends = points[edges.reshape((-1,))]
        on_line = orient2d(a, b, ends, mode=EXACT).signs
        assert np.all(on_line == 0)
        length = np.sum(np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1))
        assert length == pytest.approx(np.linalg.norm(b - a), rel=1e-12)


def test_constrained_delaunay_keeps_segments_and_reaches_the_angle_bound() -> None:
    l_shape = np.asarray(
        ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0))
    )
    boundary = np.asarray([(index, (index + 1) % 6) for index in range(6)])
    segments = np.concatenate((boundary, np.asarray(((0, 3),))))
    triangulation = ConstrainedDelaunayTriangulation(
        l_shape, segments, min_angle=25.0, max_area=0.05
    )

    assert triangulation.evidence.status == "ok"
    assert triangulation.evidence.minimum_angle_degrees >= 25.0
    corners = triangulation.points[triangulation.triangles]
    areas = _signed_areas(corners)
    assert np.all(areas > 0.0)
    assert np.max(areas) <= 0.05
    assert np.sum(areas) == pytest.approx(3.0, rel=1e-12)
    np.testing.assert_array_equal(triangulation.points[:6], l_shape)
    _segment_coverage(triangulation, segments)


def test_constrained_delaunay_carves_holes_and_reports_refinement_limit() -> None:
    outer = np.asarray(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    inner = np.asarray(((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)))
    points = np.concatenate((outer, inner))
    segments = np.asarray(
        [(index, (index + 1) % 4) for index in range(4)]
        + [(4 + index, 4 + (index + 1) % 4) for index in range(4)]
    )
    carved = ConstrainedDelaunayTriangulation(
        points, segments, holes=np.asarray(((2.0, 2.0),))
    )
    corners = carved.points[carved.triangles]
    area = np.sum(_signed_areas(corners))
    assert area == pytest.approx(12.0, rel=1e-14)
    _segment_coverage(carved, segments)

    with pytest.raises(ValueError, match="cross"):
        ConstrainedDelaunayTriangulation(outer, np.asarray(((0, 2), (1, 3))))


def test_voronoi_cells_partition_the_box_and_convex_domain() -> None:
    rng = np.random.default_rng(2)
    planar = VoronoiDiagram(
        rng.random((80, 2)), box_lower=(0.0, 0.0), box_upper=(1.0, 1.0)
    )
    assert np.sum(planar.cells.measures) == pytest.approx(1.0, rel=1e-12)
    assert np.all(planar.cells.measures > 0.0)
    assert _reciprocal_faces(planar.cells)

    spatial = VoronoiDiagram(
        rng.random((60, 3)), box_lower=(0.0, 0.0, 0.0), box_upper=(1.0, 2.0, 1.0)
    )
    assert np.sum(spatial.cells.measures) == pytest.approx(2.0, rel=1e-12)
    assert _reciprocal_faces(spatial.cells)
    centroids = spatial.cells.centroids
    assert np.all((centroids >= 0.0) & (centroids <= (1.0, 2.0, 1.0)))

    # Right triangle x >= 0, y >= 0, x + y <= 1 as a convex domain in the unit box.
    triangle = VoronoiDiagram(
        rng.random((40, 2)) * 0.5,
        box_lower=(0.0, 0.0),
        box_upper=(1.0, 1.0),
        domain_normals=np.asarray(((1.0, 1.0),)),
        domain_offsets=np.asarray((1.0,)),
    )
    assert np.sum(triangle.cells.measures) == pytest.approx(0.5, rel=1e-12)
    assert np.any(triangle.cells.face_labels == -(1 + 2 * 2))

    collinear = VoronoiDiagram(
        np.stack((np.linspace(0.1, 0.9, 5), np.full(5, 0.5)), axis=1),
        box_lower=(0.0, 0.0),
        box_upper=(1.0, 1.0),
    )
    assert collinear.dual is None
    assert np.sum(collinear.cells.measures) == pytest.approx(1.0, rel=1e-14)


def test_power_cells_partition_the_box_and_hide_redundant_generators() -> None:
    rng = np.random.default_rng(4)
    points = rng.random((50, 3))
    unweighted = PowerDiagram(
        points, np.zeros(50), box_lower=(0.0, 0.0, 0.0), box_upper=(1.0, 1.0, 1.0)
    )
    voronoi = VoronoiDiagram(points, box_lower=(0.0, 0.0, 0.0), box_upper=(1.0, 1.0, 1.0))
    np.testing.assert_allclose(
        unweighted.cells.measures, voronoi.cells.measures, rtol=1e-10
    )

    weights = rng.random(50) * 0.02
    weighted = PowerDiagram(
        points, weights, box_lower=(0.0, 0.0, 0.0), box_upper=(1.0, 1.0, 1.0)
    )
    assert np.sum(weighted.cells.measures) == pytest.approx(1.0, rel=1e-12)
    assert _reciprocal_faces(weighted.cells)

    planar = np.asarray(((0.2, 0.2), (0.8, 0.2), (0.5, 0.8), (0.5, 0.4)))
    hidden = PowerDiagram(
        planar,
        np.asarray((1.0, 1.0, 1.0, 0.0)),
        box_lower=(0.0, 0.0),
        box_upper=(1.0, 1.0),
    )
    # ty: ignore[not-subscriptable]
    assert hidden.dual_vertex_map[3] == -1
    assert hidden.cells.measures[3] == 0.0
    assert hidden.evidence.redundant_count == 1
    assert np.sum(hidden.cells.measures) == pytest.approx(1.0, rel=1e-12)


def _pack_integer_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(rows, dtype=np.int64)
    words: list[int] = []
    offsets = [0]
    signs = []
    for value in values.flat:
        scalar = int(value)
        signs.append((scalar > 0) - (scalar < 0))
        magnitude = abs(scalar)
        while magnitude:
            words.append(magnitude & 0xFFFFFFFF)
            magnitude >>= 32
        offsets.append(len(words))
    return (
        np.asarray(words, dtype=np.uint32),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(signs, dtype=np.int8).reshape(values.shape),
    )


def test_exact_reference_clips_export_source_witnesses() -> None:
    planes = np.asarray(
        (
            (-1, 0, 0, 0),
            (0, -1, 0, 0),
            (0, 0, -1, 0),
            (1, 1, 1, -1),
            (2, 0, 0, -1),
        ),
        dtype=np.int64,
    )
    plane_words, plane_offsets, plane_signs = _pack_integer_rows(planes)
    clipped = clip_reference_tetrahedron_exact(plane_words, plane_offsets, plane_signs)
    assert clipped.supporting_planes.shape[1] == 3
    assert clipped.vertex_incident_offsets.shape == (
        clipped.supporting_planes.shape[0] + 1,
    )
    assert clipped.face_offsets.shape == (clipped.face_planes.size + 1,)
    assert clipped.face_offsets[-1] == clipped.face_vertices.size
    assert np.all((clipped.face_planes >= 0) & (clipped.face_planes < planes.shape[0]))

    points = np.asarray(
        ((0, 0, 0, 1), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)),
        dtype=np.int64,
    )
    point_words, point_offsets, point_signs = _pack_integer_rows(points)
    arrangement_planes = np.asarray(
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 1, 1, -1), (2, 0, 0, -1)),
        dtype=np.int64,
    )
    arrangement_plane_words, arrangement_plane_offsets, arrangement_plane_signs = (
        _pack_integer_rows(arrangement_planes)
    )
    arrangement = arrange_tetrahedra_exact(
        point_words,
        point_offsets,
        point_signs,
        arrangement_plane_words,
        arrangement_plane_offsets,
        arrangement_plane_signs,
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        np.asarray(((4, -1, -2, -3),), dtype=np.int32),
        np.asarray((-1,), dtype=np.int32),
        np.asarray((0, 0), dtype=np.int64),
        np.empty((0,), dtype=np.int32),
    )
    assert arrangement.vertex_signs.shape == (4, 4)
    assert arrangement.vertex_word_offsets.shape == (17,)
    assert arrangement.job_face_offsets.shape == (2,)
    assert arrangement.job_face_offsets[-1] == arrangement.face_planes.size
    assert arrangement.face_offsets[-1] == arrangement.face_vertices.size


def test_plc_source_python_wrapper_preserves_topology_and_witnesses() -> None:
    points = np.asarray(
        (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ),
        dtype=np.float64,
    )
    result = prepare_plc_source(
        points,
        np.asarray((0, 4, 8, 12, 16, 20, 24), dtype=np.int64),
        np.asarray(
            (0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5),
            dtype=np.int32,
        ),
        np.arange(6, dtype=np.int32),
        np.tile(np.asarray((-1, 0), dtype=np.int32), (6, 1)),
        np.empty((0, 2), dtype=np.int32),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
    )
    assert result.status is MeshcoreStatus.OK
    assert result.points.shape == (8, 3)
    assert result.tetrahedra.shape == (0, 4)
    assert result.plc_edges.shape == (12, 2)
    assert result.input_triangles.shape == (12, 3)
    assert result.input_polygons.shape == (12,)
    assert result.source_strata.shape == (8,)
    assert np.all(result.source_strata == 0)
    assert np.all(result.source_entities == -1)
    recovered = recover_plc(
        points,
        np.asarray((0, 4, 8, 12, 16, 20, 24), dtype=np.int64),
        np.asarray(
            (0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5),
            dtype=np.int32,
        ),
        np.arange(6, dtype=np.int32),
        np.tile(np.asarray((-1, 0), dtype=np.int32), (6, 1)),
        np.empty((0, 2), dtype=np.int32),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
    )
    assert recovered.status is MeshcoreStatus.OK
    assert recovered.tetrahedra.size > 0
    assert recovered.tetrahedron_regions.shape == (recovered.tetrahedra.shape[0],)
    assert recovered.face_orientations.shape == (recovered.faces.shape[0],)
    recovered_3d = recover_plc_3d(
        points,
        np.asarray((0, 4, 8, 12, 16, 20, 24), dtype=np.int64),
        np.asarray(
            (0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5),
            dtype=np.int32,
        ),
        np.arange(6, dtype=np.int32),
        np.tile(np.asarray((-1, 0), dtype=np.int32), (6, 1)),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
    )
    assert recovered_3d.status is MeshcoreStatus.OK
    assert isinstance(recovered_3d, PlcRecovery3D)
    assert recovered_3d.tetrahedra.shape[1] == 4
    assert recovered_3d.witness_parameters.shape == (recovered_3d.points.shape[0], 2)


def test_mixed_template_python_wrappers() -> None:
    counts = mixed_template_counts(MixedElementKind.TETRAHEDRON, False, 0)
    assert counts.template_count == 11
    assert counts.child_count == 1
    assert counts.corner_count == 4
    parent = mixed_template(MixedElementKind.TETRAHEDRON, False, 0)
    assert parent.shape == (1, 4, 3)
    np.testing.assert_array_equal(
        parent[0],
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    )


def test_parallel_for_wrapper_preserves_status_and_exception() -> None:
    calls = np.zeros((7,), dtype=np.int32)

    def fill(begin: int, end: int, _chunk_index: int) -> MeshcoreStatus:
        calls[begin:end] += 1
        return MeshcoreStatus.OK

    assert parallel_for(7, fill, chunk_size=2, parallelism=3) is MeshcoreStatus.OK
    np.testing.assert_array_equal(calls, 1)
    invoked: list[int] = []
    assert (
        parallel_for(
            4,
            lambda begin, end, chunk: invoked.append(chunk) or MeshcoreStatus.UNRESOLVED,
            chunk_size=1,
            parallelism=2,
        )
        is MeshcoreStatus.UNRESOLVED
    )
    assert sorted(invoked) == [0, 1, 2, 3]

    def fail(_begin: int, _end: int, _chunk: int) -> None:
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        parallel_for(2, fail, chunk_size=1, parallelism=2)


def _reciprocal_faces(cells: Any) -> Any:
    offsets = cells.cell_face_offsets
    owners = np.repeat(np.arange(cells.cell_count), np.diff(offsets))
    labels = cells.face_labels
    interior = labels >= 0
    forward = set(zip(owners[interior].tolist(), labels[interior].tolist(), strict=True))
    return all((other, owner) in forward for owner, other in forward)


def test_tetrahedron_dual_hexes_validates_and_preserves_shared_node_ids() -> None:
    nodes = np.arange(15, dtype=np.int64).reshape((1, 15))
    hexes = tetrahedron_dual_hexes(nodes, 15)
    np.testing.assert_array_equal(
        hexes,
        np.asarray(
            (
                (0, 4, 10, 5, 6, 11, 14, 12),
                (1, 4, 11, 8, 7, 10, 14, 13),
                (2, 5, 10, 7, 9, 12, 14, 13),
                (3, 6, 12, 9, 8, 11, 14, 13),
            ),
            dtype=np.int64,
        ),
    )
    with pytest.raises(ValueError, match="outside vertex_count"):
        tetrahedron_dual_hexes(nodes, 14)
    duplicate = nodes.copy()
    duplicate[0, 14] = duplicate[0, 13]
    with pytest.raises(ValueError, match="invalid input"):
        tetrahedron_dual_hexes(duplicate, 15)


def test_triangle_dual_quads_validates_and_preserves_shared_node_ids() -> None:
    nodes = np.arange(7, dtype=np.int64).reshape((1, 7))
    quads = triangle_dual_quads(nodes, 7)
    np.testing.assert_array_equal(
        quads,
        np.asarray(((0, 3, 6, 5), (1, 4, 6, 3), (2, 5, 6, 4)), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="outside vertex_count"):
        triangle_dual_quads(nodes, 6)
    duplicate = nodes.copy()
    duplicate[0, 6] = duplicate[0, 5]
    with pytest.raises(ValueError, match="invalid input"):
        triangle_dual_quads(duplicate, 7)


@pytest.mark.parametrize(
    "dtype",
    [np.int64, np.int32, np.uint8, np.uint64],
    ids=["native", "narrower-signed", "narrower-unsigned", "wider-unsigned"],
)
def test_native_index_arrays_convert_every_integer_dtype_in_range(
    dtype: type[np.integer],
) -> None:
    nodes = np.arange(7, dtype=dtype).reshape((1, 7))
    np.testing.assert_array_equal(
        triangle_dual_quads(nodes, 7),
        np.asarray(((0, 3, 6, 5), (1, 4, 6, 3), (2, 5, 6, 4)), dtype=np.int64),
    )


def test_native_index_arrays_refuse_values_outside_the_native_range() -> None:
    nodes = np.arange(7, dtype=np.uint64).reshape((1, 7))
    nodes[0, 6] = np.uint64(np.iinfo(np.int64).max) + np.uint64(1)
    with pytest.raises(OverflowError, match="exceeds the native integer range"):
        triangle_dual_quads(nodes, 7)
    with pytest.raises(TypeError, match="must be an integer array"):
        triangle_dual_quads(np.arange(7, dtype=np.float64).reshape((1, 7)), 7)


def _declared_unit_tet(
    plane: np.ndarray,
    tolerance: float,
    initial_vertex_sizes: object | None = None,
    *,
    affine_metric: np.ndarray | None = None,
) -> TetMesh3D:
    # Face row 3 (z = 0) declares `plane`; the other rows declare none.
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    face_ids = np.asarray((101, 102, 103, 104), dtype=np.int64)
    planes = np.full((4, 3, 3), np.nan, dtype=np.float64)
    planes[3] = plane
    source = TetMeshSourceComplex(
        UNIT_TET.copy(),
        faces.copy(),
        np.arange(4, dtype=np.int32),
        np.zeros((4,), dtype=np.float64),
        np.empty((0, 2), dtype=np.int32),
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        face_ids,
        np.empty((0,), dtype=np.int64),
        planes,
        np.asarray((0.0, 0.0, 0.0, tolerance), dtype=np.float64),
    )
    return TetMesh3D(
        UNIT_TET.copy(),
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        None,
        faces,
        face_ids,
        np.empty((0, 2), dtype=np.int32),
        np.empty((0,), dtype=np.int64),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        initial_vertex_sizes=initial_vertex_sizes,
        affine_metric=affine_metric,
        source=source,
    )


@pytest.mark.parametrize(
    "metric",
    (
        None,
        np.asarray(((1.0, 0.3, 0.2), (0.0, 1.0, 0.4), (0.0, 0.0, 1.0)), dtype=np.float64),
        np.asarray(
            ((-1.0, 0.25, 0.0), (0.0, 2.0, 0.1), (0.0, 0.0, 1.0)), dtype=np.float64
        ),
    ),
)
def test_declared_facet_coverage_retains_plane_records_with_affine_metrics(
    metric: np.ndarray | None,
) -> None:
    plane = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    with _declared_unit_tet(plane, 0.0, affine_metric=metric) as state:
        np.testing.assert_array_equal(state.arrays().points, UNIT_TET)
        records = state.plane_records()
        np.testing.assert_array_equal(
            np.sort(records.vertex_ids), np.asarray((0, 1, 2), dtype=np.uint64)
        )
        np.testing.assert_array_equal(records.face_rows, np.full((3,), 3, dtype=np.int32))
        np.testing.assert_array_equal(
            records.deviations, np.zeros((3,), dtype=np.float64)
        )


@pytest.mark.parametrize("location", ("shared_edge", "shared_vertex", "outside"))
@pytest.mark.parametrize(
    "metric",
    (
        None,
        np.asarray(((1.0, 0.3, 0.2), (0.0, 1.0, 0.4), (0.0, 0.0, 1.0)), dtype=np.float64),
    ),
    ids=("euclidean", "affine"),
)
def test_declared_facet_centroid_on_source_strata(
    location: str, metric: np.ndarray | None
) -> None:
    _assert_declared_centroid_case(location, metric, nonrepresentable=False)


def test_declared_facet_centroid_with_nonrepresentable_projection() -> None:
    _assert_declared_centroid_case("shared_vertex", None, nonrepresentable=True)


def _assert_declared_centroid_case(
    location: str, metric: np.ndarray | None, *, nonrepresentable: bool
) -> None:
    origin = float(2**40) if nonrepresentable else 0.0
    slope_x, slope_y = (0.1, 0.3) if nonrepresentable else (0.0, 0.0)
    xy = ((0.375, 0.375), (0.625, 0.375), (0.5, 0.75))
    base = np.asarray(
        [(origin + x, y, 0.2 if nonrepresentable else 0.0) for x, y in xy],
        dtype=np.float64,
    )
    points = np.concatenate(
        (base, np.asarray(((origin + 0.5, 0.5, 1.2),), dtype=np.float64))
    )
    centroid = tuple(
        sum(Fraction.from_float(float(point[axis])) for point in base) / 3
        for axis in range(3)
    )
    assert centroid[0] == Fraction.from_float(origin) + Fraction(1, 2)
    assert centroid[1] == Fraction(1, 2)

    if location == "outside":
        source_xy = (
            (-3.0, -3.0),
            (-2.0, -3.0),
            (-3.0, -2.0),
            (3.0, 3.0),
            (4.0, 3.0),
            (3.0, 4.0),
        )
        source_triangles = ((0, 1, 2), (3, 4, 5))
    else:
        source_xy = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5))
        source_triangles = (
            ((0, 1, 2), (0, 2, 3))
            if location == "shared_edge"
            else ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
        )
        if location == "shared_vertex":
            assert centroid[0] == Fraction.from_float(origin + source_xy[4][0])
            assert centroid[1] == Fraction.from_float(source_xy[4][1])
        else:
            assert centroid[0] - Fraction.from_float(origin) == centroid[1]

    def contains_centroid(triangle: tuple[int, int, int]) -> bool:
        cx = centroid[0] - Fraction.from_float(origin)
        cy = centroid[1]
        for corner in range(3):
            a = source_xy[triangle[corner]]
            b = source_xy[triangle[(corner + 1) % 3]]
            ax, ay = (Fraction.from_float(value) for value in a)
            bx, by = (Fraction.from_float(value) for value in b)
            if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
                return False
        return True

    containing_rows = tuple(
        3 + row
        for row, triangle in enumerate(source_triangles)
        if contains_centroid(triangle)
    )
    expected_rows = {
        "shared_edge": (3, 4),
        "shared_vertex": (3, 4, 5, 6),
        "outside": (),
    }
    assert containing_rows == expected_rows[location]

    source_plane_points = np.asarray(
        [(origin + x, y, slope_x * x + slope_y * y) for x, y in source_xy],
        dtype=np.float64,
    )
    if nonrepresentable:
        normal_x = -Fraction.from_float(slope_x)
        normal_y = -Fraction.from_float(slope_y)
        projected = normal_x * centroid[1] - normal_y * centroid[0]
        assert Fraction.from_float(float(projected)) != projected
        assert centroid[2] == Fraction.from_float(float(source_plane_points[4, 2]))

    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    source_faces = np.concatenate(
        (faces[:3], np.asarray(source_triangles, dtype=np.int32) + np.int32(4))
    )
    groups = np.asarray((0, 1, 2, *([3] * len(source_triangles))), dtype=np.int32)
    planes = np.full((len(source_faces), 3, 3), np.nan, dtype=np.float64)
    planes[3:] = np.asarray(
        ((origin, 0.0, 0.0), (1.0, 0.0, slope_x), (0.0, 1.0, slope_y)),
        dtype=np.float64,
    )
    face_ids = np.asarray((101, 102, 103, 104), dtype=np.int64)
    segments = np.empty((0, 2), dtype=np.int32)
    empty = np.empty((0,), dtype=np.int32)
    source = TetMeshSourceComplex(
        np.concatenate((points, source_plane_points)),
        source_faces,
        groups,
        np.zeros(len(groups), dtype=np.float64),
        segments,
        empty,
        np.empty((0,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        face_ids,
        np.empty((0,), dtype=np.int64),
        planes,
        np.full(len(groups), 0.2 if nonrepresentable else 0.0, dtype=np.float64),
    )

    def construct() -> TetMesh3D:
        return TetMesh3D(
            points,
            np.asarray(((0, 1, 2, 3),), dtype=np.int32),
            None,
            faces,
            face_ids,
            segments,
            empty,
            source=source,
            affine_metric=metric,
        )

    if location == "outside":
        with pytest.raises(ValueError, match="invalid input"):
            construct()
    else:
        with construct() as state:
            np.testing.assert_array_equal(state.arrays().faces, faces)
            records = state.plane_records()
            np.testing.assert_array_equal(
                np.sort(records.vertex_ids), np.asarray((0, 1, 2), dtype=np.uint64)
            )
            np.testing.assert_array_equal(
                records.face_rows, np.full((3,), 3, dtype=np.int32)
            )


@pytest.mark.parametrize("crosses_boundary", (False, True))
@pytest.mark.parametrize(
    "metric",
    (
        None,
        np.asarray(((1.0, 0.3, 0.2), (0.0, 1.0, 0.4), (0.0, 0.0, 1.0)), dtype=np.float64),
    ),
)
def test_declared_facet_boundary_coverage_accepts_separation_and_refuses_crossing(
    crosses_boundary: bool, metric: np.ndarray | None
) -> None:
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    extra = (
        ((0.25, 0.25, 0.0), (0.75, 0.25, 0.0), (0.25, 0.75, 0.0))
        if crosses_boundary
        else ((2.0, 2.0, 0.0), (3.0, 2.0, 0.0), (2.0, 3.0, 0.0))
    )
    source_points = np.concatenate((UNIT_TET, np.asarray(extra, dtype=np.float64)))
    source_faces = faces.copy()
    groups = np.arange(4, dtype=np.int32)
    if crosses_boundary:
        source_faces[3] = (4, 5, 6)
    else:
        source_faces = np.concatenate(
            (source_faces, np.asarray(((4, 5, 6),), dtype=np.int32))
        )
        groups = np.append(groups, np.int32(3))
    labels = np.asarray((101, 102, 103, 104), dtype=np.int64)
    planes = np.full((len(source_faces), 3, 3), np.nan, dtype=np.float64)
    planes[3:] = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    segments = np.empty((0, 2), dtype=np.int32)
    empty = np.empty((0,), dtype=np.int32)
    source = TetMeshSourceComplex(
        source_points,
        source_faces,
        groups,
        np.zeros(len(groups), dtype=np.float64),
        segments,
        empty,
        np.empty((0,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        labels,
        np.empty((0,), dtype=np.int64),
        planes,
        np.zeros(len(groups), dtype=np.float64),
    )

    def construct() -> TetMesh3D:
        return TetMesh3D(
            UNIT_TET,
            np.asarray(((0, 1, 2, 3),), dtype=np.int32),
            None,
            faces,
            labels,
            segments,
            empty,
            source=source,
            affine_metric=metric,
        )

    if crosses_boundary:
        with pytest.raises(ValueError, match="invalid input"):
            construct()
    else:
        with construct() as state:
            np.testing.assert_array_equal(state.arrays().faces, faces)
            np.testing.assert_array_equal(state.arrays().source_faces, source_faces)


def test_tet_mesh_preserves_interleaved_source_facet_groups() -> None:
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    order = np.asarray((2, 1, 0, 3), dtype=np.int32)
    groups = np.asarray((0, 1, 0, 1), dtype=np.int32)
    labels = np.asarray((101, 202), dtype=np.int64)
    segments = np.empty((0, 2), dtype=np.int32)
    empty_rows = np.empty((0,), dtype=np.int32)
    source = TetMeshSourceComplex(
        UNIT_TET.copy(),
        faces[order],
        groups[order],
        np.zeros((4,), dtype=np.float64),
        segments,
        empty_rows,
        np.empty((0,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        labels,
        np.empty((0,), dtype=np.int64),
        np.full((4, 3, 3), np.nan, dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
    )
    with TetMesh3D(
        UNIT_TET,
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        None,
        faces,
        labels[groups],
        segments,
        empty_rows,
        source=source,
    ) as state:
        arrays = state.arrays()
        np.testing.assert_array_equal(arrays.faces, faces)
        np.testing.assert_array_equal(arrays.face_sources, labels[groups])
        np.testing.assert_array_equal(arrays.source_faces, faces[order])
        np.testing.assert_array_equal(arrays.source_face_group_rows, groups[order])


def test_tet_mesh_preserves_interleaved_source_segment_groups() -> None:
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    face_labels = np.asarray((101, 102, 103, 104), dtype=np.int64)
    segments = np.asarray(((0, 1), (0, 2), (3, 0)), dtype=np.int32)
    order = np.asarray((2, 1, 0), dtype=np.int32)
    groups = np.asarray((0, 1, 0), dtype=np.int32)
    labels = np.asarray((201, 202), dtype=np.int64)
    source = TetMeshSourceComplex(
        UNIT_TET.copy(),
        faces.copy(),
        np.arange(4, dtype=np.int32),
        np.zeros((4,), dtype=np.float64),
        segments[order],
        groups[order],
        np.zeros((3,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        face_labels,
        labels,
        np.full((4, 3, 3), np.nan, dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
    )
    with TetMesh3D(
        UNIT_TET,
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        None,
        faces,
        face_labels,
        segments,
        labels[groups],
        source=source,
    ) as state:
        arrays = state.arrays()
        np.testing.assert_array_equal(arrays.segments, segments)
        np.testing.assert_array_equal(arrays.segment_sources, labels[groups])
        np.testing.assert_array_equal(arrays.source_segments, segments[order])
        np.testing.assert_array_equal(arrays.source_segment_group_rows, groups[order])


@pytest.mark.parametrize(
    ("segments", "groups", "first_duplicate"),
    (
        (((0, 1), (1, 0)), (0, 0), 1),
        (((0, 1), (0, 1), (0, 1)), (0, 0, 0), 1),
        (((0, 1), (1, 0)), (0, 1), 1),
        (((0, 1), (0, 2), (0, 1)), (0, 0, 0), 2),
    ),
    ids=("reversed", "three_copies", "different_group", "later_copy"),
)
def test_tet_mesh_refuses_repeated_constrained_edges(
    segments: tuple[tuple[int, int], ...],
    groups: tuple[int, ...],
    first_duplicate: int,
) -> None:
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)

    def construct(count: int) -> TetMesh3D:
        return TetMesh3D(
            UNIT_TET,
            np.asarray(((0, 1, 2, 3),), dtype=np.int32),
            None,
            faces,
            np.arange(4, dtype=np.int32),
            np.asarray(segments[:count], dtype=np.int32),
            np.asarray(groups[:count], dtype=np.int32),
        )

    # Every prefix before the second occurrence is accepted in input order;
    # the first prefix containing that occurrence is INVALID_INPUT.
    for count in range(1, first_duplicate + 1):
        with construct(count) as state:
            np.testing.assert_array_equal(
                state.arrays().segments, np.asarray(segments[:count], dtype=np.int32)
            )
    for count in range(first_duplicate + 1, len(segments) + 1):
        with pytest.raises(ValueError, match=r"invalid input \(INVALID_INPUT\)"):
            construct(count)


def test_tet_candidate_quality_rechecks_geometry_and_retained_sizes() -> None:
    plane = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    with _declared_unit_tet(plane, 0.0) as state:
        state.refine(radius_edge_bound=10.0, sizes=np.full((4,), 2.0))
        snapshot = state.arrays()
        points, vertex_ids = snapshot.points, snapshot.vertex_ids
        current = state.evaluate_quality(radius_edge_bound=10.0, min_dihedral_degrees=0.0)
        candidate = state.evaluate_candidate_quality(
            points,
            vertex_ids=vertex_ids,
            radius_edge_bound=10.0,
            min_dihedral_degrees=0.0,
        )
        np.testing.assert_array_equal(candidate.criteria, current.criteria)
        np.testing.assert_array_equal(candidate.reasons, current.reasons)
        np.testing.assert_array_equal(candidate.values, current.values)
        stretched = points.copy()
        stretched[3, 2] = 10.0
        larger = state.evaluate_candidate_quality(
            stretched,
            vertex_ids=vertex_ids,
            radius_edge_bound=10.0,
            min_dihedral_degrees=0.0,
        )
        assert 1 in larger.criteria  # Retained SIZE target.
        inverted = points.copy()
        inverted[3, 2] = -1.0
        invalid = state.evaluate_candidate_quality(
            inverted,
            vertex_ids=vertex_ids,
            radius_edge_bound=10.0,
            min_dihedral_degrees=0.0,
        )
        assert np.any((invalid.criteria == 4) & (invalid.reasons == 2))
        assert (
            len({candidate.candidate_id, larger.candidate_id, invalid.candidate_id}) == 3
        )
        assert candidate.historical_identity == state.identity
        np.testing.assert_array_equal(state.arrays().points, points)
        with pytest.raises(ValueError, match="vertex IDs"):
            state.evaluate_candidate_quality(
                points,
                vertex_ids=vertex_ids[::-1],
                radius_edge_bound=10.0,
                min_dihedral_degrees=0.0,
            )
        with pytest.raises(ValueError, match="align"):
            state.evaluate_candidate_quality(
                points[:-1],
                vertex_ids=vertex_ids,
                radius_edge_bound=10.0,
                min_dihedral_degrees=0.0,
            )
        nonfinite = points.copy()
        nonfinite[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            state.evaluate_candidate_quality(
                nonfinite,
                vertex_ids=vertex_ids,
                radius_edge_bound=10.0,
                min_dihedral_degrees=0.0,
            )


def test_tet_quality_can_omit_radius_without_omitting_validity() -> None:
    plane = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    with _declared_unit_tet(plane, 0.0) as state:
        points = state.arrays().points
        identifiers = state.arrays().vertex_ids
        quality = state.evaluate_quality(radius_edge_bound=None, min_dihedral_degrees=0.0)
        assert not np.any(quality.criteria == 0)
        candidate = state.evaluate_candidate_quality(
            points,
            vertex_ids=identifiers,
            radius_edge_bound=None,
            min_dihedral_degrees=0.0,
        )
        np.testing.assert_array_equal(candidate.criteria, quality.criteria)
        bounded = state.evaluate_candidate_quality(
            points,
            vertex_ids=identifiers,
            radius_edge_bound=2.0,
            min_dihedral_degrees=0.0,
        )
        assert bounded.candidate_id != candidate.candidate_id
        sliver = points.copy()
        sliver[3, 2] = 0.01
        angle_quality = state.evaluate_candidate_quality(
            sliver,
            vertex_ids=identifiers,
            radius_edge_bound=None,
            min_dihedral_degrees=10.0,
        )
        assert 2 in angle_quality.criteria
        assert not np.any(angle_quality.criteria == 0)
        inverted = points.copy()
        inverted[3, 2] = -1.0
        invalid = state.evaluate_candidate_quality(
            inverted,
            vertex_ids=identifiers,
            radius_edge_bound=None,
            min_dihedral_degrees=0.0,
        )
        assert np.any((invalid.criteria == 4) & (invalid.reasons == 2))
        assert candidate.candidate_id != invalid.candidate_id
        with pytest.raises(ValueError, match="radius_edge_bound"):
            state.evaluate_quality(radius_edge_bound=0.0, min_dihedral_degrees=0.0)
        with pytest.raises(ValueError, match="radius_edge_bound"):
            state.evaluate_candidate_quality(
                points,
                vertex_ids=identifiers,
                radius_edge_bound=0.0,
                min_dihedral_degrees=0.0,
            )
        with pytest.raises(ValueError, match="radius_edge_bound"):
            state.refine(radius_edge_bound=0.0)
        with pytest.raises(ValueError, match="radius_edge_bound"):
            state.improve(radius_edge_bound=0.0, min_dihedral_degrees=0.0)
        run = state.refine(radius_edge_bound=None, sizes=np.full((4,), 2.0))
        assert run.edit_status is TetMeshEditStatus.APPLIED
        updated = state.arrays()
        stretched = updated.points.copy()
        stretched[3, 2] = 10.0
        sized = state.evaluate_candidate_quality(
            stretched,
            vertex_ids=updated.vertex_ids,
            radius_edge_bound=None,
            min_dihedral_degrees=0.0,
        )
        assert 1 in sized.criteria
        improvement = state.improve(radius_edge_bound=None, min_dihedral_degrees=0.0)
        assert improvement.edit_status is TetMeshEditStatus.APPLIED


def test_tet_mesh_retains_and_restores_initial_vertex_sizes() -> None:
    plane = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    sizes = np.asarray((0.0, 0.25, 0.5, 1.0))
    with _declared_unit_tet(plane, 0.0, sizes) as state:
        arrays = state.arrays()
        np.testing.assert_array_equal(arrays.vertex_size_targets, sizes)
        with _restored_tet_mesh(arrays, arrays.witness_parameters) as restored:
            np.testing.assert_array_equal(restored.arrays().vertex_size_targets, sizes)
        with pytest.raises(ValueError, match="original vertex"):
            state.improve(
                radius_edge_bound=2.0,
                min_dihedral_degrees=10.0,
                boundary_collapse_quality=True,
            )
    for bad in ([-1.0, 0.0, 0.0, 0.0], [float("nan")] * 4, [1.0]):
        with pytest.raises(ValueError, match="initial_vertex_sizes"):
            _declared_unit_tet(plane, 0.0, bad)


def test_plc_selective_facet_recovery_validates_and_preserves_protected_face() -> None:
    offsets = np.arange(0, 13, 3, dtype=np.int64)
    polygons = np.asarray(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))
    facets = np.arange(4, dtype=np.int64)
    regions = np.tile(np.asarray((-1, 1)), (4, 1))
    with pytest.raises(ValueError, match="one boolean flag per facet"):
        recover_plc_3d(
            UNIT_TET,
            offsets,
            polygons.reshape(-1),
            facets,
            regions,
            protected_facets=np.asarray((True, False)),
        )
    result = recover_plc_3d(
        UNIT_TET,
        offsets,
        polygons.reshape(-1),
        facets,
        regions,
        protected_facets=np.asarray((False, False, False, True)),
        affine_metric=np.eye(3),
    )
    assert result.status is MeshcoreStatus.OK
    source_rows = result.input_polygons[result.face_sources]
    selected = result.faces[source_rows == 3]
    assert selected.shape == (1, 3)
    np.testing.assert_array_equal(np.sort(selected[0]), np.sort(polygons[3]))


def test_tet_mesh_selectively_protects_source_facet_groups() -> None:
    plane = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    with _declared_unit_tet(plane, 0.0) as state:
        before = state.arrays()
        with pytest.raises(ValueError):
            state.protect_facet_group_rows(np.asarray((99,), dtype=np.int32))
        assert state.arrays().generation == before.generation
        state.protect_facet_group_rows(np.asarray((3,), dtype=np.int32))
        protected = state.arrays()
        np.testing.assert_array_equal(
            protected.protected_facets, protected.face_sources == 104
        )
        assert np.count_nonzero(protected.protected_vertices) == 3
        state.refine(radius_edge_bound=2.0, sizes=np.full((4,), 0.2))
        refined = state.arrays()
        selected = refined.face_sources == 104
        assert np.count_nonzero(selected) == 1
        assert refined.protected_facets[selected].all()
        np.testing.assert_array_equal(
            np.sort(refined.vertex_ids[refined.faces[selected][0]]),
            np.sort(before.vertex_ids[before.faces[before.face_sources == 104][0]]),
        )


def test_declared_facet_plane_admits_records_and_refuses_boundary_vertices() -> None:
    lifted = np.asarray(((0.0, 0.0, 1e-3), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    # A plane 1e-3 above the face misses every corner's rounding box: the
    # first corner of the face refuses it with its record as evidence.
    with pytest.raises(TetMeshPlaneRefusal) as refusal:
        _declared_unit_tet(lifted, 0.0)
    assert (refusal.value.vertex, refusal.value.face_row) == (0, 3)
    assert refusal.value.parameters == (0.0, 0.0)
    assert 1e-3 <= refusal.value.deviation <= 1e-3 * (1.0 + 1e-12)
    assert refusal.value.tolerance == 0.0
    # The declared tolerance admits the corners instead.
    state = _declared_unit_tet(lifted, 2e-3)
    try:
        records = state.plane_records()
        np.testing.assert_array_equal(records.vertex_ids, (0, 1, 2))
        np.testing.assert_array_equal(records.face_rows, (3, 3, 3))
        np.testing.assert_array_equal(
            records.parameters, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        )
        assert np.all(records.deviations >= 1e-3)
        arrays = state.arrays()
        np.testing.assert_array_equal(arrays.source_face_planes[3], lifted)
        assert np.all(np.isnan(arrays.source_face_planes[:3]))
        np.testing.assert_array_equal(
            arrays.source_face_plane_tolerances, (0, 0, 0, 2e-3)
        )
    finally:
        state.close()
    # Refinement splits the declared face on its exact plane (stratum 3).
    exact = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    state = _declared_unit_tet(exact, 0.0)
    try:
        run = state.refine(radius_edge_bound=2.0, sizes=np.full((4,), 0.2))
        assert run.status is MeshcoreStatus.OK
        arrays = state.arrays()
        on_plane = arrays.witness_strata == 3
        assert np.count_nonzero(on_plane) > 0
        np.testing.assert_array_equal(arrays.witness_entities[on_plane], 3)
        np.testing.assert_array_equal(arrays.points[on_plane, 2], 0.0)
        np.testing.assert_array_equal(
            arrays.points[on_plane, :2], arrays.witness_parameters[on_plane]
        )
        # Undeclared faces keep facet witnesses on their source rows.
        facet_points = arrays.witness_strata == 2
        assert np.count_nonzero(facet_points) > 0
        assert not np.any(arrays.witness_entities[facet_points] == 3)
        records = state.plane_records()
        assert np.all(records.deviations == 0.0)
    finally:
        state.close()


def _restored_tet_mesh(
    arrays: TetMeshArrays, witness_parameters: np.ndarray
) -> TetMesh3D:
    return TetMesh3D(
        arrays.points,
        arrays.tetrahedra,
        arrays.tetrahedron_regions,
        arrays.faces,
        arrays.face_sources,
        arrays.segments,
        arrays.segment_sources,
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        protection_radii=arrays.protection_radii,
        protected_vertices=arrays.protected_vertices,
        initial_vertex_sizes=arrays.vertex_size_targets,
        vertex_ids=arrays.vertex_ids,
        cell_ids=arrays.cell_ids,
        facet_ids=arrays.facet_ids,
        face_orientations=arrays.facet_orientations,
        segment_ids=arrays.segment_ids,
        source=TetMeshSourceComplex(
            arrays.source_points,
            arrays.source_faces,
            arrays.source_face_group_rows,
            arrays.source_face_tolerances,
            arrays.source_segments,
            arrays.source_segment_group_rows,
            arrays.source_segment_tolerances,
            arrays.witness_strata,
            arrays.witness_entities,
            witness_parameters,
            arrays.source_face_ids,
            arrays.source_segment_ids,
            arrays.source_face_planes,
            arrays.source_face_plane_tolerances,
        ),
        implicit_source=None
        if arrays.implicit_source is None
        else arrays.implicit_source.source,
        source_id=arrays.source_id,
        source_revision=arrays.source_revision,
        source_map_id=arrays.source_map_id,
        frame_id=arrays.frame_id,
    )


def test_split_segment_halves_restore_in_order_and_duplicate_half_is_refused() -> None:
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    face_ids = np.asarray((101, 102, 103, 104), dtype=np.int64)
    segments = np.asarray(((0, 1),), dtype=np.int32)
    segment_ids = np.asarray((201,), dtype=np.int64)
    source = TetMeshSourceComplex(
        UNIT_TET.copy(),
        faces.copy(),
        np.arange(4, dtype=np.int32),
        np.zeros((4,), dtype=np.float64),
        segments.copy(),
        np.zeros((1,), dtype=np.int32),
        np.zeros((1,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        face_ids,
        segment_ids,
        np.full((4, 3, 3), np.nan, dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
    )
    with TetMesh3D(
        UNIT_TET,
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        None,
        faces,
        face_ids,
        segments,
        segment_ids,
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        source=source,
    ) as state:
        result = state.refine(
            radius_edge_bound=10.0, sizes=np.full((4,), 0.5, dtype=np.float64)
        )
        assert result.edit_status is TetMeshEditStatus.APPLIED
        arrays = state.arrays()

    assert arrays.segments.shape == (2, 2)
    np.testing.assert_array_equal(
        arrays.points[arrays.segments],
        np.asarray(
            (
                ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)),
                ((0.5, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ),
            dtype=np.float64,
        ),
    )
    with _restored_tet_mesh(arrays, arrays.witness_parameters) as restored:
        np.testing.assert_array_equal(restored.arrays().segments, arrays.segments)

    # The third row repeats the first half in reverse. Both legitimate halves
    # have already been accepted, so that third row is the first duplicate.
    repeated = arrays._replace(
        segments=np.concatenate((arrays.segments, arrays.segments[:1, ::-1])),
        segment_sources=np.concatenate(
            (arrays.segment_sources, arrays.segment_sources[:1])
        ),
        segment_ids=np.concatenate(
            (
                arrays.segment_ids,
                np.asarray((np.max(arrays.segment_ids) + np.uint64(1),), dtype=np.uint64),
            )
        ),
    )
    with pytest.raises(ValueError, match=r"invalid input \(INVALID_INPUT\)"):
        _restored_tet_mesh(repeated, repeated.witness_parameters)


def test_implicit_tet_source_round_trips_owned_program_and_refuses_tamper() -> None:
    value = IntervalBoxProgram(
        np.asarray([[2, 4, 1, 2, -1, 3, -1, 0]], dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.zeros(5),
        np.zeros(5),
        np.asarray([4]),
        np.empty(0, dtype=np.int64),
    )
    gradient = IntervalBoxProgram(
        np.empty((0, 8), dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        np.asarray([3, 4, 5]),
        np.empty(0, dtype=np.int64),
    )
    source = TetMeshImplicitSource(
        IntervalBranchProgram(value, np.empty((0, 6), dtype=np.int64)),
        gradient,
        np.asarray([3], dtype=np.int32),
        0.01,
        0,
        "implicit",
        "revision",
        "binding",
        "world",
    )
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    with TetMesh3D(
        UNIT_TET,
        np.asarray([[0, 1, 2, 3]]),
        None,
        faces,
        np.arange(4),
        np.empty((0, 2), dtype=np.int32),
        np.empty(0, dtype=np.int32),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        source_id="implicit",
        source_revision="revision",
        source_map_id="binding",
        frame_id="world",
        implicit_source=source,
    ) as state:
        value.instructions[0, 0] = 99
        arrays = state.arrays()
        assert arrays.implicit_source is not None
        assert arrays.implicit_source.source.value.program.instructions[0, 0] == 2
        assert arrays.implicit_source.source.value.events.shape == (0, 6)
        assert arrays.implicit_source.source.orientation == 1
    with _restored_tet_mesh(arrays, arrays.witness_parameters) as restored:
        restored_source = restored.arrays().implicit_source
        assert restored_source is not None
        assert restored_source.source.binding_id == "binding"
        np.testing.assert_array_equal(restored_source.source.group_rows, [3])
    bad = arrays.implicit_source.source._replace(orientation=-1)
    tampered = arrays._replace(
        implicit_source=arrays.implicit_source._replace(source=bad)
    )
    with pytest.raises(ValueError, match="INVALID_INPUT"):
        _restored_tet_mesh(tampered, tampered.witness_parameters)
    bad_frame = arrays.implicit_source.source._replace(frame_id="wrong")
    tampered = arrays._replace(
        implicit_source=arrays.implicit_source._replace(source=bad_frame)
    )
    with pytest.raises(ValueError, match="identity and frame"):
        _restored_tet_mesh(tampered, tampered.witness_parameters)
    branches = arrays.implicit_source.source.value
    program = branches.program
    low, high = program.workspace_lower.copy(), program.workspace_upper.copy()
    low[3] = high[3] = 1.0
    off_band = arrays.implicit_source.source._replace(
        value=branches._replace(
            program=program._replace(workspace_lower=low, workspace_upper=high)
        )
    )
    tampered = arrays._replace(
        implicit_source=arrays.implicit_source._replace(source=off_band)
    )
    with pytest.raises(MeshcoreError, match="UNRESOLVED"):
        _restored_tet_mesh(tampered, tampered.witness_parameters)
    # A jump field on the implicit facet: f = z + select(z > 0, c, -c) has no
    # zero, yet over the facet z = 0 its enclosure is [-c, c] with grad f =
    # (0, 0, 1). Without branch evidence the facet is admitted; with f's jump
    # event (the comparison undecided on the facet) the source refuses.
    c = 0.004
    jump_workspace = np.asarray([0.0, 0.0, 0.0, 0.0, -c, c, 0.0, 0.0, 0.0])
    jump = IntervalBoxProgram(
        np.asarray(
            [
                [13, 6, 1, 2, -1, 3, -1, 0],
                [14, 7, 1, 6, -1, 4, -1, 1],
                [2, 8, 1, 2, -1, 7, -1, 0],
            ],
            dtype=np.int64,
        ),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        jump_workspace,
        jump_workspace.copy(),
        np.asarray([8]),
        np.empty(0, dtype=np.int64),
    )
    for events, refused in (
        (np.empty((0, 6), dtype=np.int64), False),
        (np.asarray([[1, 3, 1, 6, -1, -1]], dtype=np.int64), True),
    ):
        jumped = arrays.implicit_source.source._replace(
            value=IntervalBranchProgram(jump, events)
        )
        tampered = arrays._replace(
            implicit_source=arrays.implicit_source._replace(source=jumped)
        )
        if refused:
            with pytest.raises(MeshcoreError, match="UNRESOLVED"):
                _restored_tet_mesh(tampered, tampered.witness_parameters)
        else:
            with _restored_tet_mesh(tampered, tampered.witness_parameters):
                pass


def test_plane_witnesses_and_records_round_trip_through_tet_mesh_arrays() -> None:
    exact = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    state = _declared_unit_tet(exact, 0.0)
    try:
        state.refine(radius_edge_bound=2.0, sizes=np.full((4,), 0.2))
        arrays = state.arrays()
        records = state.plane_records()
    finally:
        state.close()
    on_plane = arrays.witness_strata == 3
    assert np.count_nonzero(on_plane) > 0
    # A new mesh from the copied banks re-derives every plane witness
    # deviation and the plane records from the declared plane alone.
    restored = _restored_tet_mesh(arrays, arrays.witness_parameters)
    try:
        again = restored.arrays()
        for name in (
            "points",
            "witness_strata",
            "witness_entities",
            "witness_parameters",
            "witness_deviations",
        ):
            np.testing.assert_array_equal(getattr(again, name), getattr(arrays, name))
        np.testing.assert_array_equal(again.source_face_planes, arrays.source_face_planes)
        restored_records = restored.plane_records()
        for name in records._fields:
            np.testing.assert_array_equal(
                getattr(restored_records, name), getattr(records, name)
            )
    finally:
        restored.close()
    # A plane witness moved off its carrier's plane point is refused.
    tampered = arrays.witness_parameters.copy()
    tampered[np.flatnonzero(on_plane)[0], 0] += 1e-3
    with pytest.raises(ValueError, match="tet_mesh_create: invalid input"):
        _restored_tet_mesh(arrays, tampered)


def test_persistent_tet_mesh_owns_source_and_exposes_runs() -> None:
    mesh_points = UNIT_TET.copy()
    source_points = UNIT_TET.copy()
    faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
    source_faces = faces.copy()
    segments = np.asarray(((0, 1),), dtype=np.int32)
    source_segments = segments.copy()
    face_ids = np.asarray((101, 102, 103, 104), dtype=np.int64)
    segment_ids = np.asarray((201,), dtype=np.int64)
    source = TetMeshSourceComplex(
        source_points,
        source_faces,
        np.arange(4, dtype=np.int32),
        np.asarray((0.1, 0.2, 0.3, 0.4), dtype=np.float64),
        source_segments,
        np.asarray((0,), dtype=np.int32),
        np.asarray((0.125,), dtype=np.float64),
        np.zeros((4,), dtype=np.int8),
        np.full((4,), -1, dtype=np.int32),
        np.zeros((4, 2), dtype=np.float64),
        face_ids,
        segment_ids,
        np.full((4, 3, 3), np.nan, dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
    )
    state = TetMesh3D(
        mesh_points,
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        None,
        faces,
        face_ids,
        segments,
        segment_ids,
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        source=source,
        source_id="persistent-test-source",
        source_revision="revision-7",
        source_map_id="persistent-test-source-map",
        frame_id="frame-11",
    )
    try:
        mesh_points[1, 0] = 8.0
        source_points[1, 0] = 9.0
        source_faces[0, 0] = 0
        source_segments[0, 1] = 2

        arrays = state.arrays()
        np.testing.assert_array_equal(arrays.points, UNIT_TET)
        assert isinstance(arrays, TetMeshArrays)
        np.testing.assert_array_equal(arrays.source_points, UNIT_TET)
        np.testing.assert_array_equal(
            arrays.source_faces,
            np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32),
        )
        np.testing.assert_array_equal(arrays.source_segment_ids, segment_ids)
        np.testing.assert_array_equal(arrays.source_segment_tolerances, (0.125,))

        assert arrays.vertex_dimensions.shape == arrays.protection_radii.shape == (4,)
        assert arrays.protected_vertices.shape == (4,)
        assert arrays.facet_orientations.shape == arrays.protected_facets.shape == (4,)
        assert arrays.protected_segments.shape == (1,)
        assert (
            arrays.source_id,
            arrays.source_revision,
            arrays.source_map_id,
            arrays.frame_id,
            arrays.generation,
        ) == (
            "persistent-test-source",
            "revision-7",
            "persistent-test-source-map",
            "frame-11",
            0,
        )

        evidence = state.source_evidence()
        assert evidence.requested_bound == 0.4
        assert evidence.achieved_bound == 0.0
        assert isinstance(evidence, TetMeshSourceEvidence)

        identity = state.identity
        before_unmet = state.unmet()
        quality = state.evaluate_quality(
            radius_edge_bound=0.5,
            min_dihedral_degrees=0.0,
            minimum_relative_determinant=0.0,
        )
        assert quality.identity == identity
        assert quality.cell_ids.size > 0
        assert state.identity == identity
        np.testing.assert_array_equal(state.unmet().cell_ids, before_unmet.cell_ids)
        np.testing.assert_array_equal(state.arrays().tetrahedra, arrays.tetrahedra)

        stale = state.apply_edit(
            TetMeshEdit(
                TetMeshEditKind.RECONNECT, expected_generation=arrays.generation + 1
            )
        )
        assert stale is TetMeshEditStatus.STALE_GENERATION
        assert state.generation == arrays.generation

        rejected = state.apply_edit(
            TetMeshEdit(
                TetMeshEditKind.RECONNECT,
                expected_generation=arrays.generation,
                removed_cell_ids=arrays.cell_ids[:1],
                replacement_cell_ids=np.asarray((1,), dtype=np.uint64),
                replacement_cell_vertices=np.asarray(((0, 0, 1, 2),), dtype=np.uint64),
                replacement_facet_ids=np.asarray((4,), dtype=np.uint64),
                replacement_facet_vertices=np.asarray(((0, 1, 2),), dtype=np.uint64),
                replacement_facet_sources=np.asarray((0,), dtype=np.int32),
            )
        )
        assert rejected is not TetMeshEditStatus.APPLIED
        assert state.generation == arrays.generation

        refinement = state.refine(radius_edge_bound=10.0, sizes=np.full((4,), 0.1))
        assert refinement.edit_status is TetMeshEditStatus.APPLIED
        # The size field is met with every cell within bound: facet and segment
        # splits refine the conforming boundary despite the acute input angles.
        assert refinement.status is MeshcoreStatus.OK
        assert refinement.inserted_vertices > 0
        assert refinement.unmet_cells == 0
        assert refinement.score_quantum is None
        assert state.unmet().cell_ids.size == 0
        with pytest.raises(ValueError, match="one value per current mesh vertex"):
            state.improve(
                radius_edge_bound=10.0,
                min_dihedral_degrees=0.0,
                sizes=np.full((state.arrays().points.shape[0] + 1,), 0.1),
            )
        # No `sizes`: refinement's retained size field constrains every edit.
        improvement = state.improve(radius_edge_bound=10.0, min_dihedral_degrees=0.0)
        assert improvement.edit_status is TetMeshEditStatus.APPLIED
        # The acceptance grid of the improvement scores is reported as evidence.
        assert improvement.score_quantum == 2.0**-20
        # Success exactly when no cell remains unmet; records describe each residual.
        assert (improvement.status is MeshcoreStatus.OK) == (improvement.unmet_cells == 0)
        if improvement.status is not MeshcoreStatus.OK:
            assert improvement.status is MeshcoreStatus.UNRESOLVED

        unmet = state.unmet()
        assert (
            unmet.cell_ids.shape
            == unmet.criteria.shape
            == unmet.reasons.shape
            == unmet.values.shape
        )
        assert (unmet.cell_ids.size == 0) == (improvement.unmet_cells == 0)
        # Improvement records its own targets only; the size field constrains its
        # edits and its residuals are refinement's records.
        assert np.all(unmet.criteria == 0)  # PHX_MC_TET_UNMET_RADIUS_EDGE
        assert np.all(unmet.values > 10.0)
        assert np.all(np.isfinite(unmet.values))

    finally:
        state.close()
    with pytest.raises(RuntimeError, match="closed"):
        state.arrays()


def test_tet_mesh_relocation_distinguishes_omitted_and_cleared_edge_witness() -> None:
    root = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()

    script = """\
import numpy as np
from phydrax._meshcore import (
    PlcBoundaryPolicy,
    TetMesh3D,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
    TetMeshSourceComplex,
)

SOURCE_POINTS = np.asarray(
    (
        (0., 0., 0.),
        (0., 0., 1.),
        (1., 0., 0.5),
        (-0.5, np.sqrt(3.) / 2., 0.5),
        (-0.5, -np.sqrt(3.) / 2., 0.5),
    )
)
SOURCE_TETRAHEDRA = np.asarray(
    ((0, 1, 2, 3), (0, 1, 3, 4), (0, 1, 4, 2)), dtype=np.int32
)
LOCAL_FACE_CORNERS = ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2))
SOURCE_VERTEX_IDS = np.asarray((10, 20, 30, 40, 50), dtype=np.uint64)


def source_boundary_faces():
    face_uses = {}
    for tetrahedron in SOURCE_TETRAHEDRA.tolist():
        for local_face in LOCAL_FACE_CORNERS:
            face = tuple(int(tetrahedron[index]) for index in local_face)
            face_uses.setdefault(tuple(sorted(face)), []).append(face)
    return np.asarray(
        [uses[0] for uses in face_uses.values() if len(uses) == 1], dtype=np.int32
    )


SOURCE_FACES = source_boundary_faces()
SOURCE_FACE_IDS = np.arange(101, 101 + SOURCE_FACES.shape[0], dtype=np.int64)


def make_state():
    source = TetMeshSourceComplex(
        SOURCE_POINTS.copy(),
        SOURCE_FACES.copy(),
        np.arange(SOURCE_FACES.shape[0], dtype=np.int32),
        np.zeros((SOURCE_FACES.shape[0],), dtype=np.float64),
        np.asarray(((0, 1),), dtype=np.int32),
        np.asarray((0,), dtype=np.int32),
        np.asarray((0.,), dtype=np.float64),
        np.zeros((SOURCE_POINTS.shape[0],), dtype=np.int8),
        np.full((SOURCE_POINTS.shape[0],), -1, dtype=np.int32),
        np.zeros((SOURCE_POINTS.shape[0], 2), dtype=np.float64),
        SOURCE_FACE_IDS,
        np.asarray((201,), dtype=np.int64),
        np.full((SOURCE_FACES.shape[0], 3, 3), np.nan, dtype=np.float64),
        np.zeros((SOURCE_FACES.shape[0],), dtype=np.float64),
    )
    return TetMesh3D(
        SOURCE_POINTS,
        SOURCE_TETRAHEDRA,
        None,
        SOURCE_FACES,
        SOURCE_FACE_IDS,
        np.asarray(((0, 1),), dtype=np.int32),
        np.asarray((201,), dtype=np.int64),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        vertex_ids=SOURCE_VERTEX_IDS,
        cell_ids=np.asarray((100, 101, 102), dtype=np.uint64),
        facet_ids=np.arange(400, 400 + SOURCE_FACES.shape[0], dtype=np.uint64),
        segment_ids=np.asarray((300,), dtype=np.uint64),
        source=source,
        source_id="edge-witness-source",
        source_revision="revision-1",
        source_map_id="edge-witness-map",
        frame_id="edge-witness-frame",
    )


def split_source_edge(state):
    source_vertex_ids = np.asarray((10, 20, 30, 40, 50, 60), dtype=np.uint64)
    replacement_cells = np.asarray(
        (
            (0, 5, 2, 3),
            (5, 1, 2, 3),
            (0, 5, 3, 4),
            (5, 1, 3, 4),
            (0, 5, 4, 2),
            (5, 1, 4, 2),
        ),
        dtype=np.int32,
    )
    local_faces = LOCAL_FACE_CORNERS
    boundary_sources = {
        tuple(sorted(int(vertex) for vertex in face)): row
        for row, face in enumerate(SOURCE_FACES.tolist())
    }
    replacement_cell_facet_sources = np.asarray(
        [
            [
                boundary_sources.get(
                    tuple(sorted(int(tetrahedron[index]) for index in face)), -1
                )
                for face in local_faces
            ]
            for tetrahedron in replacement_cells.tolist()
        ],
        dtype=np.int32,
    )
    replacement_cell_vertices = source_vertex_ids[replacement_cells]
    status = state.apply_edit(
        TetMeshEdit(
            TetMeshEditKind.SPLIT,
            expected_generation=0,
            split_edges=np.asarray(((10, 20),), dtype=np.uint64),
            removed_cell_ids=np.asarray((100, 101, 102), dtype=np.uint64),
            changed_vertex_ids=np.asarray((60,), dtype=np.uint64),
            changed_vertex_points=np.asarray(((0., 0., 0.5),)),
            changed_witness_strata=np.asarray((1,), dtype=np.int8),
            changed_witness_entities=np.asarray((0,), dtype=np.int32),
            changed_witness_parameters=np.asarray(((0.5, 0.),)),
            changed_witness_deviations=np.asarray((0.,)),
            changed_protection_radii=np.asarray((0.,)),
            changed_protected_vertices=np.asarray((0,), dtype=np.int8),
            changed_edge_witness_present=np.asarray((1,), dtype=np.int8),
            changed_edge_witness_endpoints=np.asarray(((10, 20),), dtype=np.uint64),
            changed_edge_parameters=np.asarray((0.5,)),
            replacement_cell_ids=np.arange(200, 206, dtype=np.uint64),
            replacement_cell_vertices=replacement_cell_vertices,
            replacement_cell_facet_sources=replacement_cell_facet_sources,
            replacement_cell_ancestry_offsets=np.arange(7, dtype=np.int64),
            replacement_cell_ancestor_ids=np.repeat(
                np.asarray((100, 101, 102), dtype=np.uint64), 2
            ),
            removed_segment_ids=np.asarray((300,), dtype=np.uint64),
            replacement_segment_ids=np.asarray((301, 302), dtype=np.uint64),
            replacement_segment_vertices=np.asarray(
                ((10, 60), (60, 20)), dtype=np.uint64
            ),
            replacement_segment_sources=np.asarray((0, 0), dtype=np.int32),
        )
    )
    assert status is TetMeshEditStatus.APPLIED, status
    arrays = state.arrays()
    row = int(np.flatnonzero(arrays.vertex_ids == 60)[0])
    assert arrays.vertex_edge_witness_present[row] == 1
    np.testing.assert_array_equal(arrays.vertex_edge_witness_endpoints[row], (10, 20))
    assert arrays.vertex_edge_parameters[row] == 0.5

def relocate(state, /, *, clear_edge_witness):
    before = state.arrays()
    edge_witness = {}
    if clear_edge_witness:
        edge_witness = {
            "changed_edge_witness_present": np.asarray((0,), dtype=np.int8),
            "changed_edge_witness_endpoints": np.zeros((1, 2), dtype=np.uint64),
            "changed_edge_parameters": np.zeros((1,), dtype=np.float64),
        }
    status = state.apply_edit(
        TetMeshEdit(
            TetMeshEditKind.RELOCATE,
            expected_generation=before.generation,
            removed_cell_ids=np.arange(200, 206, dtype=np.uint64),
            changed_vertex_ids=np.asarray((60,), dtype=np.uint64),
            changed_vertex_points=np.asarray(((0., 0., 0.25),)),
            changed_witness_strata=np.asarray((1,), dtype=np.int8),
            changed_witness_entities=np.asarray((0,), dtype=np.int32),
            changed_witness_parameters=np.asarray(((0.25, 0.),)),
            changed_witness_deviations=np.asarray((0.,)),
            changed_protection_radii=np.asarray((0.,)),
            changed_protected_vertices=np.asarray((0,), dtype=np.int8),
            **edge_witness,
        )
    )
    after = state.arrays()
    row = int(np.flatnonzero(after.vertex_ids == 60)[0])
    if clear_edge_witness:
        assert status is TetMeshEditStatus.APPLIED
        assert after.vertex_edge_witness_present[row] == 0
        np.testing.assert_array_equal(after.vertex_edge_witness_endpoints[row], (0, 0))
        assert after.vertex_edge_parameters[row] == 0.0
        np.testing.assert_allclose(after.points[row], (0., 0., 0.25))
        assert after.witness_strata[row] == 1
        assert after.witness_entities[row] == 0
        assert after.witness_parameters[row, 0] == 0.25
    else:
        assert after.vertex_edge_witness_present[row] == 1
        np.testing.assert_array_equal(after.vertex_edge_witness_endpoints[row], (10, 20))
        assert after.vertex_edge_parameters[row] == 0.5
        if status is not TetMeshEditStatus.APPLIED:
            assert after.generation == before.generation
            np.testing.assert_allclose(after.points[row], before.points[row])

for clear_edge_witness in (False, True):
    state = make_state()
    try:
        split_source_edge(state)
        relocate(state, clear_edge_witness=clear_edge_witness)
    finally:
        state.close()
print("edge-witness-relocation:ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "edge-witness-relocation:ok" in completed.stdout


def test_tet_mesh_refine_binding_runs_in_isolated_process() -> None:
    root = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()

    script = """\
import numpy as np
from phydrax._meshcore import (
    MeshcoreStatus,
    PlcBoundaryPolicy,
    TetMesh3D,
    TetMeshEditStatus,
    TetMeshSourceComplex,
)

points = np.asarray(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
faces = np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32)
segments = np.asarray(((0, 1),), dtype=np.int32)
face_ids = np.asarray((101, 102, 103, 104), dtype=np.int64)
segment_ids = np.asarray((201,), dtype=np.int64)
source = TetMeshSourceComplex(
    points.copy(),
    faces.copy(),
    np.arange(4, dtype=np.int32),
    np.asarray((0.1, 0.2, 0.3, 0.4), dtype=np.float64),
    segments.copy(),
    np.asarray((0,), dtype=np.int32),
    np.asarray((0.125,), dtype=np.float64),
    np.zeros((4,), dtype=np.int8),
    np.full((4,), -1, dtype=np.int32),
    np.zeros((4, 2), dtype=np.float64),
    face_ids,
    segment_ids,
    np.full((4, 3, 3), np.nan, dtype=np.float64),
    np.zeros((4,), dtype=np.float64),
)
state = TetMesh3D(
    points,
    np.asarray(((0, 1, 2, 3),), dtype=np.int32),
    None,
    faces,
    face_ids,
    segments,
    segment_ids,
    boundary_policy=PlcBoundaryPolicy.CONFORMING,
    source=source,
    source_id="isolated-refinement-source",
    source_revision="revision-7",
    source_map_id="isolated-refinement-source-map",
    frame_id="frame-11",
)
try:
    run = state.refine(radius_edge_bound=10.0, sizes=np.full((4,), 0.1))
    assert run.edit_status is TetMeshEditStatus.APPLIED
    assert run.status is MeshcoreStatus.OK
    assert run.inserted_vertices > 0
    assert run.unmet_cells == 0
    print(f"refine-result:{run.status.name}:{run.inserted_vertices}:{run.unmet_cells}")
finally:
    state.close()
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "refine-result:OK:" in completed.stdout


def test_fixed_refinement_next_to_thin_pole_fans_is_bounded() -> None:
    # A recovered FIXED unit-sphere PLC whose poles are fans of thin
    # triangles (ring edges ~2.6e-3 fanned to vertices 0.1-0.3 away) and whose
    # recovery left vertices 1.5e-4 apart. A spacing guard of the shortest
    # initial edge let refinement insert past 240k vertices (>3 GB); the local
    # feature-size guard bounds the insertions and records what stays unmet.
    data = np.load(
        Path(__file__).resolve().parents[2]
        / "data"
        / "meshing"
        / "thin_pole_fan_sphere.npz"
    )
    points = data["points"]
    tetrahedra = data["tetrahedra"]
    faces = data["faces"]
    segments = data["segments"]
    with TetMesh3D(
        points,
        tetrahedra,
        np.zeros((tetrahedra.shape[0],), dtype=np.int32),
        faces,
        np.zeros((faces.shape[0],), dtype=np.int32),
        segments,
        np.arange(segments.shape[0], dtype=np.int32),
        boundary_policy=PlcBoundaryPolicy.FIXED,
        face_orientations=data["face_orientations"],
    ) as state:
        run = state.refine(radius_edge_bound=2.0)
        assert run.edit_status is TetMeshEditStatus.APPLIED
        assert run.status is MeshcoreStatus.UNRESOLVED
        assert 0 < run.inserted_vertices <= 4 * points.shape[0]
        assert state.arrays().points.shape[0] == points.shape[0] + run.inserted_vertices
        assert run.unmet_cells == np.unique(np.asarray(state.unmet().cell_ids)).size


def test_fixed_cad_sphere_recovery_suppresses_its_splits_with_bounded_wraps() -> None:
    # A FIXED CAD unit-sphere PLC (640 points, 1276 triangles). Recovery used
    # to leave three split points to suppress through the volume, each with a
    # star spanning much of the ball (476 to 718 link walls) and no
    # constrained Delaunay fill; a wrap that went on past its stuck sides laid
    # 17,405 overlapping cells in the first star alone and did not finish in
    # 20 minutes. Edge recovery now replaces one of those splits by an edge
    # removal with one volume Steiner point, so the input points come first
    # and unmoved, every published face uses input vertices only, and the
    # two splits left are suppressed by wraps that stop at their first stuck
    # side.
    data = np.load(
        Path(__file__).resolve().parents[2] / "data" / "meshing" / "cad_sphere_plc.npz"
    )
    recovered = recover_plc_3d(
        data["points"],
        data["polygon_offsets"],
        data["polygon_vertices"],
        data["polygon_facets"],
        data["facet_regions"],
        segments=data["segments"],
        facet_tolerances=data["facet_tolerances"],
        segment_tolerances=data["segment_tolerances"],
        boundary_policy=PlcBoundaryPolicy.FIXED,
    )
    np.testing.assert_array_equal(
        recovered.points[: data["points"].shape[0]], data["points"]
    )
    assert recovered.points.shape[0] == data["points"].shape[0] + 1
    assert int(recovered.faces.max()) < data["points"].shape[0]
    assert recovered.faces.shape[0] == data["polygon_facets"].shape[0]
    assert recovered.tetrahedra.shape[0] == 1347
    evidence = recovered.suppression_search
    assert (evidence.wraps, evidence.wrap_cells, evidence.max_wrap_cells) == (2, 140, 76)
    assert evidence.searches == 0
    assert evidence.max_wrap_cells < recovered.tetrahedra.shape[0]


def test_plc_recovery_declares_its_suppression_search_budget() -> None:
    # The exhaustive suppression search budget is part of the recovery
    # request: the documented default unless declared, echoed in the
    # evidence, positive int64 only, and refused for source preparation.
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    banks = (
        points,
        np.arange(0, 13, 3, dtype=np.int64),
        np.asarray((1, 2, 3, 0, 3, 2, 0, 1, 3, 0, 2, 1), dtype=np.int32),
        np.arange(4, dtype=np.int32),
        np.tile(np.asarray((-1, 1), dtype=np.int32), (4, 1)),
    )
    default = recover_plc_3d(*banks).suppression_search
    assert (default.node_budget, default.byte_budget) == PLC_SEARCH_BUDGET
    assert (default.searches, default.exceeded) == (0, 0)
    declared = recover_plc_3d(*banks, search_budget=PlcSearchBudget(5, 1 << 20))
    assert (
        declared.suppression_search.node_budget,
        declared.suppression_search.byte_budget,
    ) == (
        5,
        1 << 20,
    )
    for invalid in (
        PlcSearchBudget(0, 1),
        PlcSearchBudget(1, -1),
        PlcSearchBudget(True, 1),
    ):
        with pytest.raises(ValueError, match="search_budget"):
            recover_plc_3d(*banks, search_budget=invalid)
    with pytest.raises(ValueError, match="search_budget"):
        recover_plc_3d(*banks, search_budget=(1, 1))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "policy", [PlcBoundaryPolicy.FIXED, PlcBoundaryPolicy.CONFORMING]
)
def test_cylinder_crease_split_cavity_around_a_recovered_subface_recovers(
    policy: PlcBoundaryPolicy,
) -> None:
    # A CAD cylinder PLC (745 points, caps declared on their exact planes).
    # The split point of a lateral crease edge has a conflict cavity that
    # reaches both sides of a recovered subface on that edge; inserting its
    # cone erased the subface and failed after the topology write
    # (NONREPRESENTABLE POINT:764, INTERNAL_ERROR). The insertion is now
    # refused unchanged and the point goes into a star-shaped cavity.
    data = np.load(
        Path(__file__).resolve().parents[2]
        / "data"
        / "meshing"
        / "cylinder_declared_caps_plc.npz"
    )
    source_count = data["points"].shape[0]
    recovered = recover_plc_3d(
        data["points"],
        data["polygon_offsets"],
        data["polygon_vertices"],
        data["polygon_facets"],
        data["facet_regions"],
        segments=data["segments"],
        facet_tolerances=data["facet_tolerances"],
        segment_tolerances=data["segment_tolerances"],
        boundary_policy=policy,
        facet_planes=data["facet_planes"],
        facet_plane_tolerances=data["facet_plane_tolerances"],
    )
    assert recovered.status is MeshcoreStatus.OK
    np.testing.assert_array_equal(recovered.points[:source_count], data["points"])
    assert recovered.tetrahedra.shape[0] > 0
    if policy is PlcBoundaryPolicy.FIXED:
        assert recovered.faces.shape[0] == data["polygon_facets"].shape[0]
        assert not np.any(recovered.witness_strata[source_count:])


def _tilted_prism() -> tuple[np.ndarray, ...]:
    # A unit-square prism whose top facet lies on z = 1 + 0.1 x + 0.3 y, with
    # six correctly rounded top vertices fanned into six triangles that are
    # not exactly coplanar.
    def top(x: float, y: float) -> float:
        return float(1 + Fraction(0.1) * Fraction(x) + Fraction(0.3) * Fraction(y))

    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    tops = (*corners, (0.5, 0.5), (0.3, 0.7))
    points = np.asarray(
        [(x, y, 0.0) for x, y in corners] + [(x, y, top(x, y)) for x, y in tops],
        dtype=np.float64,
    )
    polygons = (
        (0, 3, 2, 1),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
        (4, 5, 8),
        (5, 6, 8),
        (6, 7, 9),
        (7, 4, 9),
        (6, 9, 8),
        (4, 8, 9),
    )
    offsets = np.cumsum([0, *(len(polygon) for polygon in polygons)])
    vertices = np.concatenate([np.asarray(polygon) for polygon in polygons])
    facets = np.asarray((0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5))
    regions = np.tile(np.asarray((-1, 0)), (6, 1))
    planes = np.full((6, 3, 3), np.nan)
    planes[5] = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.3))
    return points, offsets, vertices, facets, regions, planes


def test_declared_facet_plane_groups_rounded_triangles_and_refuses_off_plane_vertices() -> (
    None
):
    points, offsets, vertices, facets, regions, planes = _tilted_prism()
    no_segments = np.empty((0, 2), dtype=np.int64)
    undeclared = prepare_plc_source(
        points, offsets, vertices, facets, regions, no_segments
    )
    declared = prepare_plc_source(
        points, offsets, vertices, facets, regions, no_segments, facet_planes=planes
    )
    # Rounding bends the top triangles, so only the declaration groups them:
    # its five internal diagonals stop being PLC edges.
    assert undeclared.plc_edges.shape[0] == 17
    assert declared.plc_edges.shape[0] == 12
    for policy in (PlcBoundaryPolicy.FIXED, PlcBoundaryPolicy.CONFORMING):
        recovered = recover_plc_3d(
            points,
            offsets,
            vertices,
            facets,
            regions,
            facet_planes=planes,
            boundary_policy=policy,
        )
        np.testing.assert_array_equal(recovered.points, points)
        assert recovered.faces.shape[0] == 16
        assert recovered.segments.shape[0] == 12

    lifted = points.copy()
    lifted[9, 2] += 1e-6
    with pytest.raises(PlcSourceFailure) as refusal:
        recover_plc_3d(lifted, offsets, vertices, facets, regions, facet_planes=planes)
    failure = refusal.value
    assert failure.reason is PlcFailureReason.SOURCE_DEVIATION
    assert (failure.first_kind, failure.first) == (PlcEntityKind.FACET, 5)
    assert (failure.second_kind, failure.second) == (PlcEntityKind.POINT, 9)
    normal = np.cross(planes[5, 1], planes[5, 2])
    distance = abs(np.dot(normal, lifted[9] - planes[5, 0])) / np.linalg.norm(normal)
    assert distance <= failure.certified_deviation <= distance * (1 + 1e-9)
    assert failure.declared_bound == 0.0
    tolerances = np.zeros((6,))
    tolerances[5] = 1e-5
    tolerated = recover_plc_3d(
        lifted,
        offsets,
        vertices,
        facets,
        regions,
        facet_planes=planes,
        facet_plane_tolerances=tolerances,
    )
    assert tolerated.segments.shape[0] == 12

    for row in (
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.1), (0.0, np.nan, 0.3)),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.1), (2.0, 0.0, 0.2)),
    ):
        invalid = planes.copy()
        invalid[5] = row
        with pytest.raises(PlcSourceFailure) as refusal:
            prepare_plc_source(
                points,
                offsets,
                vertices,
                facets,
                regions,
                no_segments,
                facet_planes=invalid,
            )
        assert refusal.value.reason is PlcFailureReason.SOURCE_DEVIATION
        assert (refusal.value.first_kind, refusal.value.first) == (PlcEntityKind.FACET, 5)


def _seamed_tetrahedron(
    lift: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # The unit corner tetrahedron with edge AB doubled on its bottom and
    # front faces by a point M near AB's midpoint, lifted `lift` outward off
    # both; the seam triangle (A, M, B), last, closes the gap between the two
    # paths. Each triangle is its own facet bounding region 0.
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, -lift, -lift],
        ]
    )
    triangles = np.asarray(
        [[0, 2, 4], [2, 1, 4], [0, 1, 3], [0, 3, 2], [1, 2, 3], [0, 4, 1]], dtype=np.int32
    )
    count = triangles.shape[0]
    return (
        points,
        np.arange(0, 3 * count + 1, 3, dtype=np.int64),
        triangles.reshape((-1,)),
        np.arange(count, dtype=np.int32),
        np.tile(np.asarray([[-1, 0]], dtype=np.int32), (count, 1)),
    )


def test_fixed_boundary_refuses_a_triangle_flat_to_rounding() -> None:
    # A fixed boundary keeps every source triangle, and a cell on a triangle
    # has relative determinant at most the sine of the triangle's smallest
    # angle: a seam triangle whose sine is below the kernels' determinant
    # floor 2^-22 can carry no admissible cell, so recovery refuses it before
    # meshing, naming the triangle with its sine and the floor.
    seam = _seamed_tetrahedron(1e-12)
    with pytest.raises(PlcSourceFailure) as refusal:
        recover_plc_3d(*seam, boundary_policy=PlcBoundaryPolicy.FIXED)
    failure = refusal.value
    assert failure.status is MeshcoreStatus.UNRESOLVED
    assert failure.reason is PlcFailureReason.INVALID_FACET
    assert (failure.first_kind, failure.first) == (PlcEntityKind.FACET, 5)
    assert (failure.second_kind, failure.second) == (PlcEntityKind.POLYGON, 5)
    a, m, b = seam[0][[0, 4, 1]]
    lengths = np.sort(
        [np.linalg.norm(m - a), np.linalg.norm(b - m), np.linalg.norm(a - b)]
    )
    sine = np.linalg.norm(np.cross(m - a, b - a)) / (lengths[2] * lengths[1])
    assert failure.certified_deviation == pytest.approx(sine, rel=1e-6)
    assert failure.declared_bound == 2.0**-22
    # A conforming boundary may split the seam, and a seam lifted to a sine
    # above the floor is a valid fixed boundary.
    recover_plc_3d(*seam, boundary_policy=PlcBoundaryPolicy.CONFORMING)
    lifted = _seamed_tetrahedron(1e-6)
    recovered = recover_plc_3d(*lifted, boundary_policy=PlcBoundaryPolicy.FIXED)
    assert recovered.faces.shape[0] == 6


def test_declared_planes_recover_a_rotated_cube_missing_its_face_diagonals() -> None:
    # Corners are the correct roundings of the exact corners of a rotated
    # cube of half side 1/8, and each face declares its exact plane (origin
    # +-h c_k, axes c_{k+1}, c_{k+2}; tolerance 0). The two triangles of a
    # face are not exactly coplanar and the Delaunay complex lacks some face
    # diagonals. Recovery used to split faces endlessly around such a
    # diagonal; it now recovers the diagonals as hidden edges, suppresses
    # every split point on them, and publishes neither them nor any point.
    c, s = np.cos(0.3), np.sin(0.3)
    columns = np.asarray(((c, -s, 0.0), (s * c, c * c, -s), (s * s, s * c, c))).T
    signs = np.asarray(
        [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=np.float64
    )
    points = np.asarray(
        [
            [
                float(
                    sum(Fraction(sign[k] / 8) * Fraction(columns[k][a]) for k in range(3))
                )
                for a in range(3)
            ]
            for sign in signs
        ]
    )
    sides = ((2, -1), (2, 1), (1, -1), (1, 1), (0, -1), (0, 1))
    planes = np.asarray(
        [
            (side / 8 * columns[k], columns[(k + 1) % 3], columns[(k + 2) % 3])
            for k, side in sides
        ]
    )
    triangles = np.asarray(
        (
            (0, 2, 3),
            (0, 3, 1),
            (4, 5, 7),
            (4, 7, 6),
            (0, 1, 5),
            (0, 5, 4),
            (2, 6, 7),
            (2, 7, 3),
            (0, 4, 6),
            (0, 6, 2),
            (1, 3, 7),
            (1, 7, 5),
        )
    )
    arguments = (
        points,
        np.arange(0, 37, 3),
        triangles.reshape(-1),
        np.repeat(np.arange(6), 2),
        np.tile(np.asarray((-1, 0)), (6, 1)),
    )
    for policy in (PlcBoundaryPolicy.FIXED, PlcBoundaryPolicy.CONFORMING):
        loose = recover_plc_3d(*arguments, boundary_policy=policy)
        declared = recover_plc_3d(*arguments, facet_planes=planes, boundary_policy=policy)
        assert loose.plc_edges.shape[0] == 18
        assert declared.plc_edges.shape[0] == 12
        assert declared.segments.shape[0] == 12
        np.testing.assert_array_equal(declared.points, points)
        assert declared.faces.shape[0] == 12


def test_surface_envelope_exposes_unsigned_distance_error_evidence() -> None:
    triangles = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        dtype=np.int64,
    )
    result = surface_envelope(
        UNIT_TET,
        triangles,
        0.8,
        0.1,
        0.1,
    )

    assert result.surface_vertices.ndim == 2
    assert result.surface_vertices.shape[1] == 3
    assert result.surface_triangles.ndim == 2
    assert result.surface_triangles.shape[1] == 3
    assert result.volume_vertices.ndim == 2
    assert result.volume_vertices.shape[1] == 3
    assert result.tetrahedra.ndim == 2
    assert result.tetrahedra.shape[1] == 4
    assert result.bounds.shape == (4,)
    assert result.bounds[2] > 0.0
    assert result.bounds[3] < 0.8
    assert np.all(result.surface_triangles < result.surface_vertices.shape[0])
    assert np.all(result.tetrahedra < result.volume_vertices.shape[0])
    assert not result.bounds.flags.writeable


def _minimum_triangle_angles(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    corners = [vertices[triangles[:, k]] for k in range(3)]
    angles = []
    for k in range(3):
        first = corners[(k + 1) % 3] - corners[k]
        second = corners[(k + 2) % 3] - corners[k]
        cosine = np.sum(first * second, axis=1) / (
            np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
        )
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return np.min(np.stack(angles), axis=0)


def test_surface_envelope_remesh_keeps_the_band_and_raises_angles() -> None:
    triangles = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        dtype=np.int64,
    )
    extracted = surface_envelope(UNIT_TET, triangles, 0.8, 0.1, 0.1)
    remeshed = surface_envelope(UNIT_TET, triangles, 0.8, 0.1, 0.1, remesh=True)

    assert extracted.remesh_counters is None
    assert remeshed.remesh_counters is not None
    assert remeshed.remesh_counters.shape == (5,)
    assert int(np.sum(remeshed.remesh_counters[:4])) > 0
    # The band and interpolation error are unchanged; only the source-to-surface
    # bound is recomputed on the remeshed vertices.
    np.testing.assert_array_equal(remeshed.bounds[1:], extracted.bounds[1:])
    assert 0.0 < remeshed.bounds[0] < remeshed.bounds[1]
    assert remeshed.tetrahedra.shape == (0, 4)
    np.testing.assert_array_equal(remeshed.volume_vertices, remeshed.surface_vertices)
    assert np.min(
        _minimum_triangle_angles(remeshed.surface_vertices, remeshed.surface_triangles)
    ) > np.min(
        _minimum_triangle_angles(extracted.surface_vertices, extracted.surface_triangles)
    )
    directed = {
        (int(face[k]), int(face[(k + 1) % 3]))
        for face in remeshed.surface_triangles
        for k in range(3)
    }
    assert len(directed) == 3 * remeshed.surface_triangles.shape[0]
    assert all((second, first) in directed for first, second in directed)
    again = surface_envelope(UNIT_TET, triangles, 0.8, 0.1, 0.1, remesh=True)
    np.testing.assert_array_equal(again.surface_vertices, remeshed.surface_vertices)
    np.testing.assert_array_equal(again.surface_triangles, remeshed.surface_triangles)


def _unit_sphere_box_programs() -> tuple[
    IntervalBoxProgram, IntervalBoxProgram, IntervalBranchProgram
]:
    def sphere(x: Array) -> Array:
        return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 1.0

    prepared = prepare_interval_function(sphere, 3, batch_capacity=1, execution="native")
    value = prepared.native_program
    gradient = prepare_interval_function(
        jax.grad(sphere), 3, batch_capacity=1, execution="native"
    ).native_program
    if value is None or gradient is None:
        raise RuntimeError(
            "The unit sphere field must lower to native interval programs."
        )
    return (
        value.box_program(),
        gradient.box_program(),
        prepared.native_branches().branch_box_program(),
    )


# A box holding the unit sphere and the lenses below, for the two-way
# certificates.
_CERTIFIED_DOMAIN = np.array([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]], dtype=np.float64)


def test_zero_set_remesh_certifies_and_names_triangles_kept_from_the_carrier() -> None:
    value, gradient, branches = _unit_sphere_box_programs()
    vertices, faces = icosphere(3)
    remeshed = zero_set_remesh(vertices, faces, value, 0.01, 0.01, 0.15, 30.0)
    assert remeshed.orientation == 1
    assert remeshed.counters[4] == 0 and remeshed.counters[6] == 0
    assert np.min(_minimum_triangle_angles(remeshed.vertices, remeshed.triangles)) >= 30.0
    no_carrier = (
        np.empty((0, 3), dtype=np.float64),
        np.empty((0, 3), dtype=np.int64),
        np.empty((0, 2, 3), dtype=np.float64),
    )
    certificate = zero_set_certify(
        remeshed.vertices,
        remeshed.triangles,
        branches,
        gradient,
        0.01,
        1,
        vertices,
        faces,
        _widened_boxes(vertices, faces, 0.005),
        _CERTIFIED_DOMAIN,
        0.15,
        30.0,
    )
    assert 0.0 <= certificate.distance <= 0.01
    # Both ways: every point of the unit sphere (sampled) lies within the
    # certified reverse distance of the surface, which the tube refines toward
    # the tolerance.
    sphere_points = _sphere_samples(2000)
    nearest = np.min(
        np.stack(
            [
                _point_triangle_distances(
                    point, certificate.vertices[certificate.triangles]
                )
                for point in sphere_points
            ]
        ),
        axis=1,
    )
    assert np.max(nearest) <= certificate.reverse_distance <= 0.01
    # Input triangles the remesh left untouched are proved, not carried.
    assert certificate.counters[3] == 0 and not np.any(certificate.carried)
    # Nothing needed repair: the certified surface is the constructed one.
    assert certificate.counters[4] == 0
    np.testing.assert_array_equal(certificate.vertices, remeshed.vertices)
    np.testing.assert_array_equal(certificate.triangles, remeshed.triangles)
    # A vertex lifted off the sphere: its star fails the proof and splitting
    # cannot repair it, unless the carrier holds those very triangles with
    # witness boxes that straddle the sphere; they are then accepted from the
    # carrier. The sphere under the lifted star lies farther than the
    # tolerance from the surface, so the two-way certificate (both directions
    # within the tolerance) still refuses, naming the carried triangles.
    lifted = np.array(remeshed.vertices)
    lifted[0] *= 1.02
    with pytest.raises(MeshcoreError, match="UNRESOLVED"):
        zero_set_certify(
            lifted,
            remeshed.triangles,
            branches,
            gradient,
            0.01,
            1,
            *no_carrier,
            _CERTIFIED_DOMAIN,
            0.15,
            30.0,
        )
    carrier_faces = remeshed.triangles[:, (1, 2, 0)]
    boxes = _widened_boxes(lifted, carrier_faces, 0.02)
    with pytest.raises(
        MeshcoreError, match=r"; [1-9][0-9]* triangles accepted from the carrier"
    ):
        zero_set_certify(
            lifted,
            remeshed.triangles,
            branches,
            gradient,
            0.01,
            1,
            lifted,
            carrier_faces,
            boxes,
            _CERTIFIED_DOMAIN,
            0.15,
            30.0,
        )
    # Boxes entirely outside the sphere prove no zero: nothing is carried.
    with pytest.raises(MeshcoreError, match="; 0 triangles accepted from the carrier"):
        zero_set_certify(
            lifted,
            remeshed.triangles,
            branches,
            gradient,
            0.01,
            1,
            lifted,
            carrier_faces,
            boxes + 10.0,
            _CERTIFIED_DOMAIN,
            0.15,
            30.0,
        )


def test_zero_set_certify_makes_room_when_only_the_reverse_bound_exceeds() -> None:
    # A fixed surface (an icosphere scaled by 0.996, no construction): at
    # this tolerance every triangle is proved forward without a refusal, but
    # the tube bounds the zero set beyond the tolerance. One repair into 0.8
    # of the tolerance gives the reverse proof room, so both directions
    # certify. Measured window (steps of 5e-5): 0.00855 to 0.00930; below it
    # the forward proof refuses, above it no repair is needed.
    value, gradient, branches = _unit_sphere_box_programs()
    vertices, faces = icosphere(3)
    vertices = vertices * 0.996
    edge = float(
        np.mean(np.linalg.norm(vertices[faces[:, 1]] - vertices[faces[:, 0]], axis=1))
    )
    tolerance = 0.0089
    certificate = zero_set_certify(
        vertices,
        faces,
        branches,
        gradient,
        tolerance,
        1,
        np.empty((0, 3), dtype=np.float64),
        np.empty((0, 3), dtype=np.int64),
        np.empty((0, 2, 3), dtype=np.float64),
        _CERTIFIED_DOMAIN,
        edge,
        30.0,
    )
    assert certificate.counters[1] == 0 and certificate.counters[2] == 0
    assert certificate.counters[4] > 0 and certificate.counters[5] > 1
    assert certificate.counters[8] == 1
    assert certificate.distance <= tolerance
    assert certificate.reverse_distance <= tolerance
    assert certificate.triangles.shape[0] > faces.shape[0]


def _widened_boxes(
    vertices: np.ndarray, faces: np.ndarray, widen: float, /
) -> np.ndarray:
    corners = np.asarray(vertices, dtype=np.float64)[np.asarray(faces)]
    return np.stack((corners.min(axis=1) - widen, corners.max(axis=1) + widen), axis=1)


def test_mesh_remesh_certifies_both_ways_against_its_source() -> None:
    vertices, faces = icosphere(4)
    remeshed = mesh_remesh(vertices, faces, 0.01, 0.2, 30.0)
    assert remeshed.triangles.shape[0] < faces.shape[0]
    certificate = mesh_certify(
        vertices, faces, remeshed.vertices, remeshed.triangles, 0.01, 0.2, 30.0
    )
    assert np.all(certificate.distances >= 0.0)
    assert np.all(certificate.distances <= 0.01)
    assert certificate.counters[4] == 0
    # Corners go to their nearest source points: on the inscribed polyhedron,
    # inside the unit sphere and within the tolerance of it.
    radii = np.linalg.norm(certificate.vertices, axis=1)
    assert np.all(radii <= 1.0 + 1e-12) and np.all(radii >= 1.0 - 0.01)
    # Against a source 2% larger the surface is 0.02 away: refused.
    with pytest.raises(MeshcoreError, match="UNRESOLVED"):
        mesh_certify(
            1.02 * vertices, faces, remeshed.vertices, remeshed.triangles, 0.01, 0.2, 30.0
        )
    with pytest.raises(ValueError, match="closed oriented 2-manifold"):
        mesh_remesh(vertices, faces[:-1], 0.01, 0.2, 30.0)


def test_remesh_row_quality_counts_a_refused_certificate_as_a_miss() -> None:
    value, gradient, branches = _unit_sphere_box_programs()
    vertices, faces = icosphere(3)
    remeshed = zero_set_remesh(vertices, faces, value, 0.01, 0.01, 0.15, 30.0)
    controls = (
        branches,
        gradient,
        _CERTIFIED_DOMAIN,
        0.01,
        0.15,
        _sphere_distance,
        _sphere_samples,
    )
    missed, measured = _zero_set_quality(remeshed, *controls)
    assert missed == 0 and measured["certified"] == 1.0
    # A vertex lifted off the sphere: the certificate refuses it, which counts
    # one miss beyond those of the sampled quality.
    lifted = np.array(remeshed.vertices)
    lifted[0] *= 1.05
    missed, measured = _zero_set_quality(remeshed._replace(vertices=lifted), *controls)
    sampled, _ = _surface_quality(
        lifted, remeshed.triangles, _sphere_distance, _sphere_samples, 0.01
    )
    assert measured["certified"] == 0.0 and missed == sampled + 1


_LENS_SHIFT = 0.8


def _oblique_lens_carrier() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lens of two unit balls 1.6 apart, its axis turned to (0, 1, 1)/sqrt(2).

    Rings of the two caps meet on the crease circle (a 106 degree turn); the
    rotation about x makes the crease plane oblique to every coordinate axis.
    Returns the carrier vertices, triangles and the unit axis.
    """
    crease = np.arccos(_LENS_SHIFT)
    rings, segments = 4, 24
    points = [[0.0, 0.0, 1.0 - _LENS_SHIFT]]
    ring_ids = []
    for k in range(1, 2 * rings):
        upper = k <= rings
        theta = crease * (k if upper else 2 * rings - k) / rings
        height = np.cos(theta) - _LENS_SHIFT
        row = []
        for j in range(segments):
            phi = 2.0 * np.pi * j / segments
            row.append(len(points))
            points.append(
                [
                    np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                    height if upper else -height,
                ]
            )
        ring_ids.append(row)
    south = len(points)
    points.append([0.0, 0.0, _LENS_SHIFT - 1.0])
    triangles = []
    for j in range(segments):
        n, m = (j + 1) % segments, j
        triangles.append([0, ring_ids[0][m], ring_ids[0][n]])
        for k in range(len(ring_ids) - 1):
            triangles.append([ring_ids[k][m], ring_ids[k + 1][m], ring_ids[k + 1][n]])
            triangles.append([ring_ids[k][m], ring_ids[k + 1][n], ring_ids[k][n]])
        triangles.append([south, ring_ids[-1][n], ring_ids[-1][m]])
    angle = -np.pi / 4.0
    rotation = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle), -np.sin(angle)],
            [0.0, np.sin(angle), np.cos(angle)],
        ],
        dtype=np.float64,
    )
    vertices = np.asarray(points, dtype=np.float64) @ rotation.T
    return vertices, np.asarray(triangles, dtype=np.int64), rotation[:, 2]


def test_zero_set_certify_proves_a_csg_lens_crease_by_the_cover() -> None:
    vertices, faces, axis = _oblique_lens_carrier()
    first, second = -_LENS_SHIFT * axis, _LENS_SHIFT * axis

    def lens(x: Array) -> Array:
        to_first = (
            (x[0] - first[0]) ** 2 + (x[1] - first[1]) ** 2 + (x[2] - first[2]) ** 2
        )
        to_second = (
            (x[0] - second[0]) ** 2 + (x[1] - second[1]) ** 2 + (x[2] - second[2]) ** 2
        )
        return jnp.maximum(to_first - 1.0, to_second - 1.0)

    prepared = prepare_interval_function(lens, 3, batch_capacity=1, execution="native")
    value = prepared.native_program
    branches = prepared.native_branches().branch_box_program()
    gradient = prepare_interval_function(
        jax.grad(lens), 3, batch_capacity=1, execution="native"
    ).native_program
    if value is None or gradient is None:
        raise RuntimeError("The lens field must lower to native interval programs.")
    remeshed = zero_set_remesh(
        vertices, faces, value.box_program(), 0.02, 0.02, 0.2, 30.0
    )
    # Triangles next to the crease rest on the carrier (witness boxes) and the
    # tube cannot cross the crease; the possible-zero cover alone, within the
    # tolerance, proves the zero set -> surface direction (proof 2).
    certified = zero_set_certify(
        remeshed.vertices,
        remeshed.triangles,
        branches,
        gradient.box_program(),
        0.02,
        remeshed.orientation,
        vertices,
        faces,
        _widened_boxes(vertices, faces, 0.02),
        _CERTIFIED_DOMAIN,
        0.2,
        30.0,
    )
    assert certified.counters[3] > 0
    assert np.count_nonzero(certified.carried) == certified.counters[3]
    # Carried triangles are accepted at their witness boxes' diagonals (above
    # the tolerance), at most the widest carrier box.
    diagonals = np.linalg.norm(
        np.diff(_widened_boxes(vertices, faces, 0.02), axis=1)[:, 0], axis=1
    )
    assert 0.02 < certified.distance <= np.max(diagonals) * (1 + 1e-12)
    assert certified.counters[6] > 0 and certified.counters[8] == 2
    assert 0.0 <= certified.reverse_distance < 0.02
    # The same cover under half the boxes it evaluated: refused, naming the
    # budget, rather than run unbounded.
    with pytest.raises(MeshcoreError, match="exceeded its budget"):
        zero_set_certify(
            remeshed.vertices,
            remeshed.triangles,
            branches,
            gradient.box_program(),
            0.02,
            remeshed.orientation,
            vertices,
            faces,
            _widened_boxes(vertices, faces, 0.02),
            _CERTIFIED_DOMAIN,
            0.2,
            30.0,
            cover_budget=int(certified.counters[9]) // 2,
        )


def test_zero_set_certify_carries_nothing_across_a_jump() -> None:
    # where(x > 0, 1, -1) has corner values -1 and +1 on every witness box
    # around the plane x = 0 and a finite (zero) gradient program, but no zero:
    # its branch evidence reports those boxes discontinuous, so a tetrahedron
    # around the origin as its own carrier has no triangle accepted from it.
    def step(x: Array) -> Array:
        return jnp.where(x[0] > 0.0, 1.0, -1.0)

    prepared = prepare_interval_function(step, 3, batch_capacity=1, execution="native")
    if prepared.native_program is None:
        raise RuntimeError("The step field must lower to a native interval program.")
    gradient = prepare_interval_function(
        jax.grad(step), 3, batch_capacity=1, execution="native"
    ).native_program
    if gradient is None:
        raise RuntimeError("The step gradient must lower to a native interval program.")
    vertices = np.array(
        ((0.5, 0.5, 0.5), (0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5)),
        dtype=np.float64,
    )
    faces = np.array(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int64)
    with pytest.raises(MeshcoreError, match=r"; 0 triangles accepted from the carrier"):
        zero_set_certify(
            vertices,
            faces,
            prepared.native_branches().branch_box_program(),
            gradient.box_program(),
            0.05,
            1,
            vertices,
            faces,
            _widened_boxes(vertices, faces, 0.5),
            _CERTIFIED_DOMAIN,
            0.3,
            30.0,
        )


def test_surface_envelope_names_the_offset_domination_contract() -> None:
    triangles = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        dtype=np.int64,
    )
    # sqrt(3) * 0.1 + 0.1 exceeds the offset 0.2: the kernel refuses with
    # RANGE_ERROR, and the message names the certified-error contract rather
    # than the coordinate domain.
    with pytest.raises(
        ValueError, match="does not dominate the certified envelope"
    ) as error:
        surface_envelope(UNIT_TET, triangles, 0.2, 0.1, 0.1)
    assert "2**-120" not in str(error.value)


def _interior_vertex_tet_mesh() -> TetMesh3D:
    """A tetrahedron split at one interior vertex (ID 14): four cells."""
    return TetMesh3D(
        np.asarray(
            ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.25, 0.25, 0.25)),
            dtype=np.float64,
        ),
        np.asarray(
            ((4, 1, 2, 3), (0, 4, 2, 3), (0, 1, 4, 3), (0, 1, 2, 4)), dtype=np.int32
        ),
        None,
        np.asarray(((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2)), dtype=np.int32),
        np.arange(4, dtype=np.int64),
        np.zeros((0, 2), dtype=np.int32),
        np.zeros((0,), dtype=np.int64),
        boundary_policy=PlcBoundaryPolicy.CONFORMING,
        vertex_ids=np.asarray((10, 11, 12, 13, 14), dtype=np.uint64),
        cell_ids=np.asarray((100, 101, 102, 103), dtype=np.uint64),
        facet_ids=np.asarray((200, 201, 202, 203), dtype=np.uint64),
    )


def _interior_relocation(
    generation: int, point: Any, cells: Any, vertex: int = 14
) -> TetMeshEdit:
    return TetMeshEdit(
        kind=TetMeshEditKind.RELOCATE,
        expected_generation=generation,
        removed_cell_ids=np.asarray(cells, dtype=np.uint64),
        changed_vertex_ids=np.asarray((vertex,), dtype=np.uint64),
        changed_vertex_points=np.asarray((point,), dtype=np.float64),
        changed_witness_strata=np.zeros((1,), dtype=np.int8),
        changed_witness_entities=np.full((1,), -1, dtype=np.int32),
        changed_witness_parameters=np.zeros((1, 2), dtype=np.float64),
        changed_witness_deviations=np.zeros((1,), dtype=np.float64),
        changed_protection_radii=np.zeros((1,), dtype=np.float64),
        changed_protected_vertices=np.zeros((1,), dtype=np.int8),
        changed_edge_witness_present=np.zeros((1,), dtype=np.int8),
        changed_edge_witness_endpoints=np.zeros((1, 2), dtype=np.uint64),
        changed_edge_parameters=np.zeros((1,), dtype=np.float64),
    )


def test_tet_mesh_probe_relocations_reports_each_refusal_of_the_single_edit() -> None:
    star = (100, 101, 102, 103)
    # Admissible, inverted, incomplete star, coincident with vertex 10.
    cases = (
        ((0.3, 0.25, 0.25), star),
        ((2.0, 2.0, 2.0), star),
        ((0.3, 0.25, 0.25), star[:3]),
        ((0.0, 0.0, 0.0), star),
    )
    cell_offsets = np.cumsum([0, *(len(cells) for _, cells in cases)])
    with _interior_vertex_tet_mesh() as mesh:
        generation = mesh.arrays().generation
        probed = mesh.probe_relocations(
            generation,
            np.arange(len(cases) + 1),
            np.full((len(cases),), 14, dtype=np.uint64),
            np.asarray([point for point, _ in cases], dtype=np.float64),
            cell_offsets,
            np.asarray([cell for _, cells in cases for cell in cells], dtype=np.uint64),
        )
        assert probed == (
            None,
            TetMeshEditStatus.INVALID_GEOMETRY,
            TetMeshEditStatus.REJECTED_TOPOLOGY,
            TetMeshEditStatus.INVALID_GEOMETRY,
        )
        # The probe edits nothing, and each refusal is the edit's own refusal.
        assert mesh.arrays().generation == generation
        for (point, cells), refusal in zip(cases[1:], probed[1:], strict=True):
            assert (
                mesh.apply_edit(_interior_relocation(generation, point, cells)) is refusal
            )
        assert (
            mesh.apply_edit(_interior_relocation(generation, *cases[0]))
            is TetMeshEditStatus.APPLIED
        )
        with pytest.raises(MeshcoreError, match="STALE_GENERATION"):
            mesh.probe_relocations(
                generation, [0, 1], [14], [cases[0][0]], [0, 4], list(star)
            )
        with pytest.raises(MeshcoreError, match="STALE_GENERATION"):
            mesh.probe_relocations(
                generation + 1,
                [0, 1],
                [14],
                [cases[0][0]],
                [0, 4],
                list(star),
                source_id="other",
                source_revision="other",
                source_map_id="other",
                frame_id="other",
            )


@pytest.mark.parametrize(
    ("vertex_offsets", "cell_offsets", "points"),
    [
        ([1, 1], [0, 4], [(0.3, 0.25, 0.25)]),
        ([0, 1], [0, 3], [(0.3, 0.25, 0.25)]),
        ([0, 1], [4, 0], [(0.3, 0.25, 0.25)]),
        ([0, 1], [0, 4], [(0.3, 0.25, np.inf)]),
        ([0, 1], [0, 2, 4], [(0.3, 0.25, 0.25)]),
    ],
    ids=["vertex-start", "cell-end", "cell-order", "nonfinite-point", "group-count"],
)
def test_tet_mesh_probe_relocations_refuses_malformed_groups(
    vertex_offsets: list[int], cell_offsets: list[int], points: list[tuple[float, ...]]
) -> None:
    with _interior_vertex_tet_mesh() as mesh:
        with pytest.raises(ValueError):
            mesh.probe_relocations(
                0, vertex_offsets, [14], points, cell_offsets, [100, 101, 102, 103]
            )


_SPLIT_STAR = (300, 301, 302, 303, 304, 305)


def _split_interior_edge(mesh: TetMesh3D) -> None:
    """Split edge (10, 14) at vertex 15, which keeps its stencil and edge parameter."""
    vertex_ids = np.asarray((10, 11, 12, 13, 14, 15), dtype=np.uint64)
    boundary = {(1, 2, 3): 0, (0, 2, 3): 1, (0, 1, 3): 2, (0, 1, 2): 3}
    local_faces = ((1, 3, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2))
    cells = [
        [5 if vertex == replaced else vertex for vertex in cell]
        for cell in ((0, 4, 2, 3), (0, 1, 4, 3), (0, 1, 2, 4))
        for replaced in (4, 0)
    ]
    status = mesh.apply_edit(
        TetMeshEdit(
            TetMeshEditKind.SPLIT,
            expected_generation=0,
            split_edges=np.asarray(((10, 14),), dtype=np.uint64),
            removed_cell_ids=np.asarray((101, 102, 103), dtype=np.uint64),
            changed_vertex_ids=np.asarray((15,), dtype=np.uint64),
            changed_vertex_points=np.asarray(((0.125, 0.125, 0.125),), dtype=np.float64),
            changed_witness_strata=np.zeros((1,), dtype=np.int8),
            changed_witness_entities=np.full((1,), -1, dtype=np.int32),
            changed_witness_parameters=np.zeros((1, 2), dtype=np.float64),
            changed_witness_deviations=np.zeros((1,), dtype=np.float64),
            changed_protection_radii=np.zeros((1,), dtype=np.float64),
            changed_protected_vertices=np.zeros((1,), dtype=np.int8),
            changed_edge_witness_present=np.ones((1,), dtype=np.int8),
            changed_edge_witness_endpoints=np.asarray(((10, 14),), dtype=np.uint64),
            changed_edge_parameters=np.asarray((0.5,), dtype=np.float64),
            changed_vertex_ancestry_offsets=np.asarray((0, 2), dtype=np.int64),
            changed_vertex_ancestor_ids=np.asarray((10, 14), dtype=np.uint64),
            changed_vertex_ancestor_winding=np.zeros((2, 3), dtype=np.int64),
            changed_vertex_ancestry_weights=np.asarray((0.5, 0.5), dtype=np.float64),
            replacement_cell_ids=np.asarray(_SPLIT_STAR, dtype=np.uint64),
            replacement_cell_vertices=vertex_ids[np.asarray(cells, dtype=np.int64)],
            replacement_cell_facet_sources=np.asarray(
                [
                    [
                        boundary.get(tuple(sorted(cell[corner] for corner in face)), -1)
                        for face in local_faces
                    ]
                    for cell in cells
                ],
                dtype=np.int32,
            ),
            replacement_cell_ancestry_offsets=np.arange(7, dtype=np.int64),
            replacement_cell_ancestor_ids=np.repeat(
                np.asarray((101, 102, 103), dtype=np.uint64), 2
            ),
        )
    )
    assert status is TetMeshEditStatus.APPLIED


def _differing_fields(first: TetMeshArrays, second: TetMeshArrays) -> list[str]:
    """Snapshot fields that are not bit-identical."""
    differing = []
    for name in TetMeshArrays._fields:
        left, right = getattr(first, name), getattr(second, name)
        if isinstance(left, np.ndarray):
            equal = (
                left.dtype == right.dtype
                and left.shape == right.shape
                and left.tobytes() == right.tobytes()
            )
        else:
            equal = left == right
        if not equal:
            differing.append(name)
    return differing


def test_tet_mesh_in_place_relocation_equals_the_staged_relocation_edit() -> None:
    point = (0.13, 0.12, 0.125)
    with _interior_vertex_tet_mesh() as staged, _interior_vertex_tet_mesh() as direct:
        _split_interior_edge(staged)
        _split_interior_edge(direct)
        before = direct.arrays()
        row = int(np.flatnonzero(before.vertex_ids == 15)[0])
        # The moved vertex carries the records a relocation must clear.
        assert before.vertex_edge_witness_present[row] == 1
        assert np.diff(before.vertex_ancestry_offsets)[row] == 2

        assert (
            staged.apply_edit(
                _interior_relocation(before.generation, point, _SPLIT_STAR, vertex=15)
            )
            is TetMeshEditStatus.APPLIED
        )
        assert (
            direct.apply_relocation(before.generation, [15], [point], _SPLIT_STAR)
            is TetMeshEditStatus.APPLIED
        )
        after = direct.arrays()
        assert _differing_fields(staged.arrays(), after) == []
        derived = relocated_tet_mesh_arrays(before, [15], [row], [point], None)
        assert _differing_fields(derived, after) == []
        assert derived.tetrahedra is before.tetrahedra
        np.testing.assert_array_equal(after.points[row], point)
        assert after.vertex_edge_witness_present[row] == 0
        assert after.vertex_ancestor_ids.size == 0
        assert after.generation == before.generation + 1


@pytest.mark.parametrize(
    ("point", "cells"),
    [
        ((2.0, 2.0, 2.0), _SPLIT_STAR),
        ((0.13, 0.12, 0.125), _SPLIT_STAR[:5]),
        ((0.0, 0.0, 0.0), _SPLIT_STAR),
    ],
    ids=["inverted", "incomplete-star", "coincident"],
)
def test_tet_mesh_in_place_relocation_refuses_like_the_staged_edit(
    point: tuple[float, float, float], cells: tuple[int, ...]
) -> None:
    with _interior_vertex_tet_mesh() as staged, _interior_vertex_tet_mesh() as direct:
        _split_interior_edge(staged)
        _split_interior_edge(direct)
        before = direct.arrays()
        refusal = staged.apply_edit(
            _interior_relocation(before.generation, point, cells, vertex=15)
        )
        assert refusal is not TetMeshEditStatus.APPLIED
        assert direct.apply_relocation(before.generation, [15], [point], cells) is refusal
        assert _differing_fields(direct.arrays(), before) == []
        with pytest.raises(MeshcoreError, match="STALE_GENERATION"):
            direct.apply_relocation(before.generation + 1, [15], [point], cells)


def test_relocated_tet_mesh_arrays_erases_only_the_moved_ancestry_rows() -> None:
    with _interior_vertex_tet_mesh() as mesh:
        arrays = mesh.arrays()._replace(
            vertex_ancestry_offsets=np.asarray((0, 0, 2, 2, 3, 5), dtype=np.int64),
            vertex_ancestor_ids=np.asarray((10, 12, 11, 10, 13), dtype=np.uint64),
            vertex_ancestor_winding=np.arange(15, dtype=np.int64).reshape((5, 3)),
            vertex_ancestry_weights=np.asarray((0.5, 0.5, 1.0, 0.25, 0.75)),
        )
    point = (0.5, 0.125, 0.125)
    derived = relocated_tet_mesh_arrays(arrays, [11], [1], [point], None)
    np.testing.assert_array_equal(derived.vertex_ancestry_offsets, (0, 0, 0, 0, 1, 3))
    np.testing.assert_array_equal(derived.vertex_ancestor_ids, (11, 10, 13))
    np.testing.assert_array_equal(
        derived.vertex_ancestor_winding, ((6, 7, 8), (9, 10, 11), (12, 13, 14))
    )
    np.testing.assert_array_equal(derived.vertex_ancestry_weights, (1.0, 0.25, 0.75))
    np.testing.assert_array_equal(derived.points[1], point)
    np.testing.assert_array_equal(
        derived.points[[0, 2, 3, 4]], arrays.points[[0, 2, 3, 4]]
    )
    assert derived.generation == arrays.generation + 1
    with pytest.raises(ValueError, match="snapshot rows"):
        relocated_tet_mesh_arrays(arrays, [11], [2], [point], None)


# The native meshing benchmark's surfaces (benchmarks/native_meshing.py).
_BENCHMARK_SURFACES = {
    "sphere-5": lambda: icosphere(5),
    "sphere-6": lambda: icosphere(6),
    # The restricted Delaunay torus surfaces of facet edge 0.072 and 0.025
    # (14,010 and 123,098 triangles).
    "restricted-torus-72": lambda: _restricted_torus_surface(0.072),
    "restricted-torus-25": lambda: _restricted_torus_surface(0.025),
    "grid-torus-100": lambda: _uv_torus(100),
    "grid-torus-300": lambda: _uv_torus(300),
}


def _benchmark_recovery(name: str) -> PlcRecovery3D:
    vertices, faces = _BENCHMARK_SURFACES[name]()
    return _recover(vertices, faces, _facets(vertices, faces))


def _array_built_mesh(recovery: PlcRecovery3D) -> TetMesh3D:
    return TetMesh3D(
        recovery.points,
        recovery.tetrahedra,
        recovery.tetrahedron_regions,
        recovery.faces,
        recovery.face_sources,
        recovery.segments,
        recovery.segment_sources,
        boundary_policy=PlcBoundaryPolicy.FIXED,
        protection_radii=recovery.protection_radii,
        face_orientations=recovery.face_orientations,
    )


def _assert_same_arrays(first: TetMesh3D, second: TetMesh3D) -> None:
    for name, left, right in zip(
        first.arrays()._fields, first.arrays(), second.arrays(), strict=True
    ):
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        assert left_array.dtype == right_array.dtype, name
        np.testing.assert_array_equal(left_array, right_array, err_msg=name)


@pytest.mark.parametrize("surface", tuple(_BENCHMARK_SURFACES))
def test_mesh_adopted_from_recovery_is_the_array_built_mesh(surface: str) -> None:
    # Adopting the recovery's native banks and adjacency (and, with
    # `validate`, proving everything again) builds the state the exported
    # arrays build.
    recovery = _benchmark_recovery(surface)
    built = _array_built_mesh(recovery)
    for validate in (False, True):
        adopted = TetMesh3D.from_recovery(
            recovery, boundary_policy=PlcBoundaryPolicy.FIXED, validate=validate
        )
        _assert_same_arrays(adopted, built)


def test_mesh_adopted_from_recovery_refines_as_the_array_built_mesh() -> None:
    # Ghost order and adjacency are not in the snapshot: refinement and
    # improvement, which walk them, end in the same mesh.
    vertices, faces = _BENCHMARK_SURFACES["restricted-torus-72"]()
    recovery = _recover(vertices, faces, _facets(vertices, faces))
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    spacing = np.mean(
        np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    )
    sizes = np.full((recovery.points.shape[0],), 1.75 * np.sqrt(3.0 / 8.0) * spacing)
    meshes = (
        _array_built_mesh(recovery),
        TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED),
    )
    for mesh in meshes:
        mesh.refine(radius_edge_bound=2.0, sizes=sizes)
        mesh.improve(radius_edge_bound=2.0, min_dihedral_degrees=15.0)
    _assert_same_arrays(*meshes)


def _improvement_residual(
    mesh: TetMesh3D, radius_edge_bound: float, dihedral_degrees: float
) -> tuple[int, float]:
    # Independent measure of improvement's residual: cells whose relative
    # determinant (|det| over the largest edge product at a corner) is at
    # most 2^-22, and the summed score deficit 1 - min(1, dihedral / target,
    # bound / radius-edge) of the others.
    arrays = mesh.arrays()
    corners = np.asarray(arrays.points)[np.asarray(arrays.tetrahedra)]
    edges = corners[:, 1:] - corners[:, :1]
    determinant = np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    length = {
        (i, j): np.linalg.norm(corners[:, i] - corners[:, j], axis=1) for i, j in pairs
    }
    length.update({(j, i): value for (i, j), value in tuple(length.items())})
    products = np.max(
        [
            np.prod([length[(k, other)] for other in range(4) if other != k], axis=0)
            for k in range(4)
        ],
        axis=0,
    )
    below = np.abs(determinant) / products <= 2.0**-22
    normals = [
        np.cross(corners[:, b] - corners[:, a], corners[:, c] - corners[:, a])
        for a, b, c in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    ]
    normals = [normal / np.linalg.norm(normal, axis=1)[:, None] for normal in normals]
    cosines = [
        -np.einsum("ij,ij->i", normals[i], normals[j])
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    dihedral = np.degrees(np.arccos(np.clip(np.max(cosines, axis=0), -1.0, 1.0)))
    squared = [np.einsum("ij,ij->i", edge, edge) for edge in edges.transpose(1, 0, 2)]
    numerator = (
        squared[0][:, None] * np.cross(edges[:, 1], edges[:, 2])
        + squared[1][:, None] * np.cross(edges[:, 2], edges[:, 0])
        + squared[2][:, None] * np.cross(edges[:, 0], edges[:, 1])
    )
    circumradius = np.linalg.norm(numerator, axis=1) / (2.0 * np.abs(determinant))
    shortest = np.min([length[pair] for pair in pairs], axis=0)
    radius_edge = circumradius / shortest
    score = np.minimum(
        np.minimum(dihedral / dihedral_degrees, radius_edge_bound / radius_edge), 1.0
    )
    return int(below.sum()), float(np.sum(1.0 - score[~below]))


def test_improvement_ends_on_a_fixed_boundary_flat_to_rounding() -> None:
    # The recovered sphere surface of a solid whose equator ring is doubled 2
    # ulps apart (22 seam triangles flat to rounding; recovery now refuses
    # it, so the fixture holds the mesh recovered before that check). Cells on
    # the seam stay below the determinant floor whatever improvement does.
    # Accepting every edit that improved its cells' worst-first scores let
    # insertions trade one poor cell for many slightly better ones and
    # collapses trade them back (tens of thousands of edits, minutes);
    # every accepted edit now lowers the residual (below-floor cells, then the
    # mesh's worst score and its multiplicity, then total score deficit, then
    # cell count), and the run ends UNRESOLVED with the seam's cells reported
    # below the floor.
    with np.load(Path(__file__).with_name("flat_seam_sphere_recovery.npz")) as fixture:
        mesh = TetMesh3D(
            fixture["points"],
            fixture["tetrahedra"],
            fixture["tetrahedron_regions"],
            fixture["faces"],
            fixture["face_sources"],
            fixture["segments"],
            fixture["segment_sources"],
            boundary_policy=PlcBoundaryPolicy.FIXED,
            protection_radii=fixture["protection_radii"],
        )
    points = mesh.arrays().points.shape[0]
    mesh.refine(radius_edge_bound=2.0, sizes=np.full((points,), 0.3))
    below, deficit = _improvement_residual(mesh, 2.0, 15.5)
    run = mesh.improve(radius_edge_bound=2.0, min_dihedral_degrees=15.5)
    assert run.status is MeshcoreStatus.UNRESOLVED
    assert np.any(mesh.unmet().criteria == 4)  # PHX_MC_TET_UNMET_VALIDITY
    after_below, after_deficit = _improvement_residual(mesh, 2.0, 15.5)
    assert after_below < below or (after_below == below and after_deficit < deficit)


def test_fixed_boundary_refinement_packs_the_interior_as_the_bounding_lattice() -> None:
    # A uniform circumradius bound h on a fixed boundary: every cell meets it,
    # and refinement inserts about as many vertices as the body-centered cubic
    # lattice whose cells meet h (cube edge 4 * 0.98 h / sqrt(5), two vertices
    # per cube) holds in the volume: the lattice plus the boundary layer, within
    # a quarter of it (circumcenter refinement alone inserts 1.8 times as many).
    vertices, faces = icosphere(4)
    recovery = _recover(vertices, faces, _facets(vertices, faces))
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    size = float(
        np.mean(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1))
    )
    mesh = TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED)
    run = mesh.refine(
        radius_edge_bound=2.0, sizes=np.full((recovery.points.shape[0],), size)
    )
    assert run.status is MeshcoreStatus.OK and run.unmet_cells == 0
    arrays = mesh.arrays()
    corners = np.asarray(arrays.points)[np.asarray(arrays.tetrahedra)]
    spans = corners[:, 1:] - corners[:, :1]
    centers = np.linalg.solve(spans, 0.5 * np.sum(spans * spans, axis=2)[..., None])
    assert np.max(np.linalg.norm(centers[..., 0], axis=1)) <= size * (1.0 + 1e-9)
    volume = float(np.sum(np.abs(np.linalg.det(spans)))) / 6.0
    lattice = 4.0 * 0.98 * size / np.sqrt(5.0)
    assert run.inserted_vertices <= 1.25 * 2.0 * volume / lattice**3


def test_fixed_boundary_lattice_reaches_a_non_convex_interior() -> None:
    # The torus tube curves out of line of sight of any one interior point:
    # lattice seeds are located throughout it, so the vertices deeper than
    # half a lattice spacing are spread evenly around the ring (a seed lost
    # to a blocked walk leaves its stretch to circumcenter refinement, which
    # packs it about 1.6 times as densely), and refinement inserts about the
    # lattice count (1.43 times it with stretches lost).
    vertices, faces = _BENCHMARK_SURFACES["restricted-torus-72"]()
    recovery = _recover(vertices, faces, _facets(vertices, faces))
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    size = float(
        np.mean(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1))
    )
    mesh = TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED)
    run = mesh.refine(
        radius_edge_bound=2.0, sizes=np.full((recovery.points.shape[0],), size)
    )
    assert run.status is MeshcoreStatus.OK and run.unmet_cells == 0
    arrays = mesh.arrays()
    points = np.asarray(arrays.points)
    corners = points[np.asarray(arrays.tetrahedra)]
    volume = float(np.sum(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])))) / 6.0
    lattice = 4.0 * 0.98 * size / np.sqrt(5.0)
    assert run.inserted_vertices <= 1.25 * 2.0 * volume / lattice**3
    inserted = points[recovery.points.shape[0] :]
    depth = 0.4 - np.hypot(np.hypot(inserted[:, 0], inserted[:, 1]) - 1.0, inserted[:, 2])
    deep = inserted[depth > 0.5 * lattice]
    angle = np.arctan2(deep[:, 1], deep[:, 0]) + np.pi
    sectors = np.bincount(
        np.floor(angle / (np.pi / 4.0)).astype(np.int64) % 8, minlength=8
    )
    assert sectors.max() <= 1.1 * sectors.min()


def _box_surface(
    nodes: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The box spanned by the per-axis node rows, each side a grid of
    # outward-oriented triangle pairs and one facet. Nodes inside a side or
    # an edge are moved within it (by up to a fifth of their spacing,
    # seeded), so the sides stay planar but no four grid nodes are
    # cocircular (a degenerate boundary skips lattice seeding).
    counts = [len(row) - 1 for row in nodes]
    rng = np.random.default_rng(7)
    index: dict[tuple[int, int, int], int] = {}
    points: list[list[float]] = []

    def node(at: tuple[int, int, int]) -> int:
        if at not in index:
            point = []
            for axis, row in enumerate(nodes):
                step = at[axis]
                value = float(row[step])
                if 0 < step < counts[axis]:
                    spacing = min(row[step] - row[step - 1], row[step + 1] - row[step])
                    value += 0.2 * float(spacing) * (2.0 * rng.random() - 1.0)
                point.append(value)
            index[at] = len(points)
            points.append(point)
        return index[at]

    faces: list[list[int]] = []
    facets: list[int] = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, 1):
            for a in range(counts[u]):
                for b in range(counts[v]):
                    quad = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        at = [0, 0, 0]
                        at[axis] = side * counts[axis]
                        at[u], at[v] = a + da, b + db
                        quad.append(node((at[0], at[1], at[2])))
                    if side == 0:
                        quad.reverse()
                    faces += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
                    facets += [2 * axis + side] * 2
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
        np.asarray(facets, dtype=np.int32),
    )


def _refine_peak_growth(
    path: Path, surface: tuple[np.ndarray, np.ndarray, np.ndarray], sizes: str
) -> int:
    # Peak resident growth of a fixed-boundary refine of `surface` (sizes
    # given as an expression of the recovery's `points`), measured in a fresh
    # process: ru_maxrss is a process-lifetime high-water mark, so in a test
    # worker an earlier, larger peak would hide the refine's own.
    np.savez(path / "surface.npz", *surface)
    script = f"""\
import resource, sys
import numpy as np
from benchmarks.native_meshing import _recover
from phydrax._meshcore import PlcBoundaryPolicy, TetMesh3D
surface = np.load(sys.argv[1])
recovery = _recover(*(surface[f"arr_{{index}}"] for index in range(3)))
points = np.asarray(recovery.points)
mesh = TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
mesh.refine(radius_edge_bound=2.0, sizes={sizes})
growth = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - peak
print(growth if sys.platform == "darwin" else 1024 * growth)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path / "surface.npz")],
        cwd=Path(__file__).resolve().parents[3],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return int(completed.stdout.split()[-1])


def test_fixed_boundary_lattice_seeds_an_elongated_bar_at_its_volume(
    tmp_path: Path,
) -> None:
    # A 100:1:1 bar at h = 0.2: the lattice sites are listed sparsely (the
    # box's rows, or per recovered cell), so seeding costs the bar's box or
    # volume, not its bounding box's diagonal cubed (a dense site table over
    # that cube held 4.7e7 entries, 190 MB, for
    # 1,951 seeds). Every lattice site at least half a spacing inside is
    # seeded (the lattice count in the volume), evenly along the bar.
    size = 0.2
    surface = _box_surface(
        (np.linspace(0.0, 100.0, 501), np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 6))
    )
    growth = _refine_peak_growth(
        tmp_path, surface, f"np.full((points.shape[0],), {size})"
    )
    assert growth < 64 * 2**20
    recovery = _recover(*surface)
    mesh = TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED)
    run = mesh.refine(
        radius_edge_bound=2.0, sizes=np.full((recovery.points.shape[0],), size)
    )
    # Refinement leaves a few slivers on the bar's fixed sides unmet (their
    # circumcenters lie beyond a fixed face), as it did with the dense site
    # table: the same seeds, in the same order.
    assert run.edit_status is TetMeshEditStatus.APPLIED
    assert np.all(mesh.unmet().reasons == TetMeshUnmetReason.FIXED_BOUNDARY)
    lattice = 4.0 * 0.98 * size / np.sqrt(5.0)
    assert run.inserted_vertices <= 1.25 * 2.0 * 100.0 / lattice**3
    inserted = np.asarray(mesh.arrays().points)[recovery.points.shape[0] :]
    depth = np.min(np.minimum(inserted, [100.0, 1.0, 1.0] - inserted), axis=1)
    deep = inserted[depth > lattice]
    stretches = np.bincount(
        np.minimum(deep[:, 0] // 10.0, 9).astype(np.int64), minlength=10
    )
    assert stretches.max() <= 1.15 * stretches.min()


def test_fixed_boundary_lattice_seeds_only_where_a_graded_target_qualifies() -> None:
    # A unit cube whose target grows tenfold from the face x = 0 to x = 1: no
    # recovered cell has a target within the margin of the smallest, so no
    # lattice site is generated (seeding the box at the smallest target
    # walked 4.6e4 seeds to refuse them all, 2.7 times the rest of the
    # refinement), and refinement meets the graded bound but at slivers on
    # the fixed sides whose circumcenters lie beyond them.
    nodes = np.linspace(0.0, 1.0, 51)
    recovery = _recover(*_box_surface((nodes, nodes, nodes)))
    sizes = 0.02 * (1.0 + 9.0 * np.asarray(recovery.points)[:, 0])
    mesh = TetMesh3D.from_recovery(recovery, boundary_policy=PlcBoundaryPolicy.FIXED)
    run = mesh.refine(radius_edge_bound=2.0, sizes=sizes)
    assert run.edit_status is TetMeshEditStatus.APPLIED
    assert np.all(mesh.unmet().reasons == TetMeshUnmetReason.FIXED_BOUNDARY)
    arrays = mesh.arrays()
    corners = np.asarray(arrays.points)[np.asarray(arrays.tetrahedra)]
    spans = corners[:, 1:] - corners[:, :1]
    centers = np.linalg.solve(spans, 0.5 * np.sum(spans * spans, axis=2)[..., None])
    radii = np.linalg.norm(centers[..., 0], axis=1)
    assert np.count_nonzero(radii > 0.2 * (1.0 + 1e-9)) <= run.unmet_cells


def test_mesh_adoption_refuses_a_recovery_without_its_native_result() -> None:
    recovery = _benchmark_recovery("grid-torus-100")
    with pytest.raises(ValueError, match="no native result"):
        TetMesh3D.from_recovery(recovery._replace(native=None))
    with pytest.raises(TypeError, match="PlcRecovery3D"):
        TetMesh3D.from_recovery(tuple(recovery))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="face_sources"):
        TetMesh3D.from_recovery(recovery, face_sources=recovery.face_sources[1:])
