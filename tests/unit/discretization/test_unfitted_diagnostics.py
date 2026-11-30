#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for simplex clipping, support rigid-mode certification, and unfitted resolution audits."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization._simplex_clipping import (
    _subdivide_tetrahedron,
    clip_cell_simplices,
    clip_simplex_2d,
    clip_simplex_3d,
    freudenthal_subsimplices,
)
from phydrax.discretization.fem._unfitted_diagnostics import (
    audit_unfitted_resolution,
    certify_support_rigid_modes,
    SupportRigidModeEvidence,
    UnfittedResolutionStatus,
)
from phydrax.geometry.simplicial._bvh import TriangleBVH
from phydrax.geometry.simplicial._mesh import TriangleMesh
from phydrax.geometry.surface import (
    select_surface_facets_by_box,
    select_surface_facets_by_plane,
    SurfaceSelection,
)


def _outward_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> TriangleMesh:
    """Construct a closed 12-triangle axis-aligned box with outward unit normals."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    vertices = np.asarray(
        (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (1, 2, 6),
            (1, 6, 5),
            (3, 0, 4),
            (3, 4, 7),
        ),
        dtype=np.int32,
    )
    return TriangleMesh(vertices, faces)


def _merge_boxes(
    boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...],
) -> TriangleMesh:
    """Combine disjoint outward-oriented boxes into one TriangleMesh."""
    vert_list: list[np.ndarray] = []
    face_list: list[np.ndarray] = []
    offset = 0
    for lo, hi in boxes:
        box = _outward_box_mesh(lo, hi)
        v = np.asarray(box.vertices, dtype=np.float64)
        f = np.asarray(box.faces, dtype=np.int32) + offset
        vert_list.append(v)
        face_list.append(f)
        offset += v.shape[0]
    return TriangleMesh(
        np.concatenate(vert_list, axis=0), np.concatenate(face_list, axis=0)
    )


def _quad_corners(lo: tuple[float, float], hi: tuple[float, float]) -> np.ndarray:
    x0, y0 = lo
    x1, y1 = hi
    return np.asarray(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.float64)


def _hex_corners(
    lo: tuple[float, float, float], hi: tuple[float, float, float]
) -> np.ndarray:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.asarray(
        (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ),
        dtype=np.float64,
    )


def test_freudenthal_subsimplices_orientation_and_partition() -> None:
    tris = freudenthal_subsimplices(2)
    assert tris.shape == (2, 3, 2)
    dets_2d = np.linalg.det(tris[:, 1:] - tris[:, :1])
    np.testing.assert_allclose(dets_2d, 1.0, rtol=1e-14)
    assert math.isclose(float(np.sum(dets_2d) / 2.0), 1.0, rel_tol=1e-14)

    tets = freudenthal_subsimplices(3)
    assert tets.shape == (6, 4, 3)
    dets_3d = np.linalg.det(tets[:, 1:] - tets[:, :1])
    np.testing.assert_allclose(dets_3d, 1.0, rtol=1e-14)
    assert math.isclose(float(np.sum(dets_3d) / 6.0), 1.0, rel_tol=1e-14)

    with pytest.raises(ValueError, match="2 or 3"):
        freudenthal_subsimplices(4)
    with pytest.raises(TypeError, match="integer"):
        freudenthal_subsimplices(True)


def test_clip_simplex_2d_exact_tilted_line_cases_and_orientation() -> None:
    """Verify 1-vs-2, 2-vs-1, vertex-zero, edge-zero, full, empty, and ambiguous 2D cuts."""
    ref = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    phys = ref.copy()

    # Tilted line x + 2y = 0.5 -> phi = 0.5 - (x + 2y), outward normal = (1, 2)/sqrt(5).
    normal_expected = np.asarray((1.0, 2.0), dtype=np.float64) / math.sqrt(5.0)
    phi = 0.5 - (phys[:, 0] + 2.0 * phys[:, 1])  # [0.5, -0.5, -1.5] -> 1-vs-2
    pos_frag = clip_simplex_2d(ref, phys, phi)
    neg_frag = clip_simplex_2d(ref, phys, -phi)  # 2-vs-1 complement
    assert pos_frag is not None and neg_frag is not None

    # Intersection points: (0.5, 0) and (0, 0.25) -> area = 0.5 * 0.5 * 0.25 = 1/16.
    expected_pos_area = 0.5 * 0.5 * 0.25
    expected_seg_len = math.hypot(0.5, 0.25)
    assert math.isclose(pos_frag.volume, expected_pos_area, rel_tol=1e-13)
    assert math.isclose(neg_frag.volume, 0.5 - expected_pos_area, rel_tol=1e-13)
    assert math.isclose(pos_frag.surface_area, expected_seg_len, rel_tol=1e-13)
    assert math.isclose(neg_frag.surface_area, expected_seg_len, rel_tol=1e-13)
    np.testing.assert_allclose(pos_frag.surface_normals[0], normal_expected, atol=1e-13)
    np.testing.assert_allclose(neg_frag.surface_normals[0], -normal_expected, atol=1e-13)
    # Check CCW orientation: (t_y, -t_x) . n > 0.
    seg = pos_frag.surface_simplices[0]
    tangent = seg[1] - seg[0]
    assert float(tangent[1] * normal_expected[0] - tangent[0] * normal_expected[1]) > 0.0

    # Vertex-zero case: line y = x passes through (0, 0) and midpoint (0.5, 0.5).
    phi_vz = phys[:, 0] - phys[:, 1]  # [0, 1, -1]
    vz_frag = clip_simplex_2d(ref, phys, phi_vz)
    assert vz_frag is not None
    assert math.isclose(vz_frag.volume, 0.25, rel_tol=1e-13)
    assert math.isclose(vz_frag.surface_area, math.hypot(0.5, 0.5), rel_tol=1e-13)

    # Edge-zero case: phi = y >= 0 -> full triangle with surface cap on bottom edge y = 0.
    ez_frag = clip_simplex_2d(ref, phys, phys[:, 1])
    assert ez_frag is not None
    assert math.isclose(ez_frag.volume, 0.5, rel_tol=1e-13)
    assert math.isclose(ez_frag.surface_area, 1.0, rel_tol=1e-13)
    np.testing.assert_allclose(ez_frag.surface_normals[0], (0.0, -1.0), atol=1e-13)

    assert clip_simplex_2d(ref, phys, np.asarray((-1.0, -2.0, -3.0))) is None
    with pytest.raises(ValueError, match="Ambiguous"):
        clip_simplex_2d(ref, phys, np.asarray((0.0, 1e-14, -1e-14)))


def test_clip_simplex_3d_all_topologies_conserve_volume_and_orientation() -> None:
    """Verify 1-vs-3, 2-vs-2 prism, 3-vs-1, vertex-zero, and tilted plane cuts in 3D."""
    ref = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    phys = ref.copy()

    # Case 1: 1-vs-3 vs 3-vs-1 on tilted plane 2x + 3y + 4z = 1.
    phi_13 = 1.0 - (2.0 * phys[:, 0] + 3.0 * phys[:, 1] + 4.0 * phys[:, 2])
    frag_13 = clip_simplex_3d(ref, phys, phi_13)
    frag_31 = clip_simplex_3d(ref, phys, -phi_13)
    assert frag_13 is not None and frag_31 is not None
    assert frag_13.volume_simplices.shape == (1, 4, 3)
    assert frag_31.volume_simplices.shape == (3, 4, 3)
    expected_v13 = (0.5 * (1.0 / 3.0) * 0.25) / 6.0
    assert math.isclose(frag_13.volume, expected_v13, rel_tol=1e-13)
    assert math.isclose(frag_13.volume + frag_31.volume, 1.0 / 6.0, rel_tol=1e-13)
    assert math.isclose(frag_13.surface_area, frag_31.surface_area, rel_tol=1e-13)

    # Case 2: 2-vs-2 prism cut splitting tet along x + 0.3y - 0.8z - 0.2 = 0.
    phi_22 = np.asarray((0.3, 0.7, -0.4, -0.6), dtype=np.float64)
    frag_22_pos = clip_simplex_3d(ref, phys, phi_22)
    frag_22_neg = clip_simplex_3d(ref, phys, -phi_22)
    assert frag_22_pos is not None and frag_22_neg is not None
    assert frag_22_pos.volume_simplices.shape == (3, 4, 3)
    assert frag_22_pos.surface_simplices.shape == (2, 3, 3)
    assert math.isclose(frag_22_pos.volume + frag_22_neg.volume, 1.0 / 6.0, rel_tol=1e-13)
    assert math.isclose(frag_22_pos.surface_area, frag_22_neg.surface_area, rel_tol=1e-13)
    # Verify right-hand rule normal orientation on every surface cap triangle.
    for tri_idx in range(frag_22_pos.surface_simplices.shape[0]):
        tri = frag_22_pos.surface_simplices[tri_idx]
        normal = frag_22_pos.surface_normals[tri_idx]
        rh = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        assert float(np.dot(rh, normal)) > 0.0

    # Case 3: Vertex-zero cuts (1-2-1, 1-1-2, 2-1-1) all conserve exact volume 1/6.
    for phi_vz in (
        np.asarray((0.0, 0.0, 1.0, -1.0), dtype=np.float64),
        np.asarray((0.0, 1.0, -0.5, -1.5), dtype=np.float64),
        np.asarray((0.0, 0.6, 1.2, -0.8), dtype=np.float64),
    ):
        pos_f = clip_simplex_3d(ref, phys, phi_vz)
        neg_f = clip_simplex_3d(ref, phys, -phi_vz)
        assert pos_f is not None and neg_f is not None
        assert math.isclose(pos_f.volume + neg_f.volume, 1.0 / 6.0, rel_tol=1e-13)
        assert math.isclose(pos_f.surface_area, neg_f.surface_area, rel_tol=1e-13)


def test_clip_cell_simplices_tilted_plane_and_curved_disk_sphere_convergence() -> None:
    """Verify exact tilted-plane clipping on quads/hexes and O(h^2) convergence on disk/sphere."""
    # Tilted plane x + y + z = 1.5 passes through cube [0, 1]^3 center -> exact half volume 0.5
    # and regular hexagon cross section of side sqrt(2)/2 -> area = 3*sqrt(3)/4.
    hex_ref = _hex_corners((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    phi_plane = 1.5 - np.sum(hex_ref, axis=-1)
    frag_hex = clip_cell_simplices("hexahedron", hex_ref, hex_ref, phi_plane)
    assert frag_hex is not None
    assert math.isclose(frag_hex.volume, 0.5, rel_tol=1e-13)
    assert math.isclose(frag_hex.surface_area, 0.75 * math.sqrt(3.0), rel_tol=1e-13)

    # 2D disk of radius R = 0.7 inside [-1, 1]^2 converges as subdivision increases.
    radius = 0.7
    quad_ref = _quad_corners((0.0, 0.0), (1.0, 1.0))
    quad_phys = _quad_corners((-1.0, -1.0), (1.0, 1.0))

    def disk_phi(pts: np.ndarray) -> np.ndarray:
        return radius - np.linalg.norm(pts, axis=-1)

    f_coarse = clip_cell_simplices(
        "quadrilateral", quad_ref, quad_phys, disk_phi, subdivision=8
    )
    f_fine = clip_cell_simplices(
        "quadrilateral", quad_ref, quad_phys, disk_phi, subdivision=16
    )
    assert f_coarse is not None and f_fine is not None
    exact_disk_area = math.pi * radius**2
    exact_disk_perim = 2.0 * math.pi * radius
    err_v_coarse = abs(f_coarse.volume - exact_disk_area)
    err_v_fine = abs(f_fine.volume - exact_disk_area)
    assert err_v_fine < 0.35 * err_v_coarse
    assert abs(f_fine.volume - exact_disk_area) / exact_disk_area < 1e-2
    assert abs(f_fine.surface_area - exact_disk_perim) / exact_disk_perim < 1e-2

    # 3D sphere of radius R = 0.7 inside [-1, 1]^3 converges as subdivision increases.
    hex_phys = _hex_corners((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    def sphere_phi(pts: np.ndarray) -> np.ndarray:
        return radius - np.linalg.norm(pts, axis=-1)

    s_coarse = clip_cell_simplices(
        "hexahedron", hex_ref, hex_phys, sphere_phi, subdivision=6
    )
    s_fine = clip_cell_simplices(
        "hexahedron", hex_ref, hex_phys, sphere_phi, subdivision=12
    )
    assert s_coarse is not None and s_fine is not None
    exact_sphere_vol = (4.0 / 3.0) * math.pi * radius**3
    exact_sphere_area = 4.0 * math.pi * radius**2
    assert abs(s_fine.volume - exact_sphere_vol) < 0.35 * abs(
        s_coarse.volume - exact_sphere_vol
    )
    assert abs(s_fine.volume - exact_sphere_vol) / exact_sphere_vol < 3e-2
    assert abs(s_fine.surface_area - exact_sphere_area) / exact_sphere_area < 2e-2

    # Subdivided triangle and tetrahedron cells preserve exact linear half-space cuts.
    tri_ref = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    tri_frag = clip_cell_simplices(
        "triangle", tri_ref, tri_ref, 0.5 - tri_ref[:, 0], subdivision=3
    )
    assert tri_frag is not None
    assert math.isclose(tri_frag.volume, 0.375, rel_tol=1e-13)
    assert math.isclose(tri_frag.surface_area, 0.5, rel_tol=1e-13)

    tet_ref = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    tet_frag = clip_cell_simplices(
        "tetrahedron", tet_ref, tet_ref, 0.5 - tet_ref[:, 0], subdivision=3
    )
    assert tet_frag is not None
    # Cut off corner x > 0.5 is a similar tet of side 0.5 -> volume (1 - 1/8)/6 = 7/48.
    assert math.isclose(tet_frag.volume, 7.0 / 48.0, rel_tol=1e-13)
    # Cross-section at x = 0.5 is a right triangle of legs 0.5 -> area = 1/8.
    assert math.isclose(tet_frag.surface_area, 0.125, rel_tol=1e-13)

    # Subdivided reference tetrahedra (including Type-3 cells for s >= 3) must all have positive orientation.
    for sub in (1, 2, 3, 4):
        sub_tets = _subdivide_tetrahedron(sub)
        assert sub_tets.shape == (sub**3, 4, 3)
        dets = np.linalg.det(sub_tets[:, 1:] - sub_tets[:, :1])
        expected_det = (1.0 / float(sub)) ** 3
        np.testing.assert_allclose(dets, expected_det, rtol=1e-13)
        assert math.isclose(float(np.sum(dets) / 6.0), 1.0 / 6.0, rel_tol=1e-13)


@pytest.mark.strict_jax
def test_certify_support_rigid_modes_clamped_hinge_and_oblique_rollers() -> None:
    """Verify 2D/3D clamped, collinear hinge, planar roller, oblique roller, and JIT execution."""
    # 3D clamped square patch: all 6 rigid modes constrained.
    grid = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    weights = np.full((4,), 0.25, dtype=np.float64)
    clamped = certify_support_rigid_modes(grid, weights, dimension=3)
    assert bool(clamped.constrained) is True
    assert clamped.mode_count == 6
    assert float(clamped.condition_ratio) > 0.1

    # Translation and uniform scale invariance.
    shifted_scaled = grid * 50.0 + np.asarray((100.0, -200.0, 300.0), dtype=np.float64)
    clamped_scaled = certify_support_rigid_modes(
        shifted_scaled, weights * 2500.0, dimension=3
    )
    np.testing.assert_allclose(
        np.asarray(clamped_scaled.condition_ratio),
        np.asarray(clamped.condition_ratio),
        rtol=1e-12,
    )

    # 3D collinear hinge (points on x-axis): rotation about x is unconstrained.
    hinge_pts = np.asarray(
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
        dtype=np.float64,
    )
    hinge = certify_support_rigid_modes(hinge_pts, weights, dimension=3)
    assert bool(hinge.constrained) is False
    assert float(hinge.eigenvalues[0]) < 1e-12

    # 3D planar roller on z = 0 with P_D = e_z e_z^T: sliding in x,y and rotation about z free.
    ez_proj = np.diag(np.asarray((0.0, 0.0, 1.0), dtype=np.float64))
    planar_roller = certify_support_rigid_modes(
        grid, weights, projectors=ez_proj, dimension=3
    )
    assert bool(planar_roller.constrained) is False
    assert float(planar_roller.eigenvalues[2]) < 1e-12

    # 3D oblique non-concurrent normal-only rollers constrain all 6 rigid-body modes.
    roller_pts = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    raw_normals = np.asarray(
        (
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.2),
            (1.0, 0.0, 0.1),
            (0.2, 0.0, 1.0),
            (1.0, 0.3, 0.0),
            (0.0, 1.0, -0.3),
            (0.4, 0.7, 0.6),
        ),
        dtype=np.float64,
    )
    unit_normals = raw_normals / np.linalg.norm(raw_normals, axis=-1, keepdims=True)
    roller_projs = unit_normals[:, :, None] * unit_normals[:, None, :]
    oblique = certify_support_rigid_modes(
        roller_pts,
        np.ones((8,), dtype=np.float64),
        projectors=roller_projs,
        dimension=3,
    )
    assert bool(oblique.constrained) is True
    assert float(oblique.condition_ratio) > 1e-3

    # Pure-JAX JIT execution (zero host synchronization).
    jitted = jax.jit(
        lambda p, w, pr: certify_support_rigid_modes(
            p, w, projectors=pr, dimension=3, minimum_ratio=1e-6
        )
    )
    oblique_jit = jitted(
        jnp.asarray(roller_pts),
        jnp.ones((8,), dtype=jnp.float64),
        jnp.asarray(roller_projs),
    )
    assert bool(oblique_jit.constrained) is True
    np.testing.assert_allclose(
        np.asarray(oblique_jit.eigenvalues), np.asarray(oblique.eigenvalues), rtol=1e-13
    )

    # 2D clamped vs parallel roller.
    pts_2d = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    w_2d = np.ones((3,), dtype=np.float64)
    assert (
        bool(certify_support_rigid_modes(pts_2d, w_2d, dimension=2).constrained) is True
    )
    proj_y = np.diag(np.asarray((0.0, 1.0), dtype=np.float64))
    assert (
        bool(
            certify_support_rigid_modes(
                pts_2d, w_2d, projectors=proj_y, dimension=2
            ).constrained
        )
        is False
    )


@pytest.mark.strict_jax
def test_audit_unfitted_resolution_accepts_resolved_solid_and_is_deterministic() -> None:
    """Thick block with well-separated, adequately sized clamped support passes audit."""
    mesh = _outward_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    bvh = TriangleBVH(mesh)
    support = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        distance_tolerance=1e-6,
        name="bottom",
        cell_entity_set_id="faces",
    )
    load = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 2.0),
        (0.0, 0.0, 1.0),
        distance_tolerance=1e-6,
        name="top",
        cell_entity_set_id="faces",
    )
    ev1 = audit_unfitted_resolution(
        bvh, mesh_spacing=0.2, support_selection=support, load_selection=load, seed=7
    )
    ev2 = audit_unfitted_resolution(
        bvh, mesh_spacing=0.2, support_selection=support, load_selection=load, seed=7
    )
    assert ev1.status == UnfittedResolutionStatus.RESOLVED
    assert ev1.accepted is True
    assert math.isclose(ev1.minimum_wall_thickness, 2.0, rel_tol=1e-9)
    assert math.isinf(ev1.minimum_crevice_gap)
    assert math.isclose(ev1.load_support_gap, 2.0, rel_tol=1e-9)
    assert math.isclose(ev1.support_area, 4.0, rel_tol=1e-12)
    assert ev1.rigid_mode_evidence is not None
    assert bool(ev1.rigid_mode_evidence.constrained) is True
    assert ev1.evidence_id == ev2.evidence_id


def test_audit_unfitted_resolution_catches_thin_wall() -> None:
    """Plate thickness 0.3 < 4 * 0.2 = 0.8 triggers THIN_WALL."""
    mesh = _outward_box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 0.3))
    evidence = audit_unfitted_resolution(TriangleBVH(mesh), mesh_spacing=0.2)
    assert UnfittedResolutionStatus.THIN_WALL in evidence.status
    assert evidence.accepted is False
    assert math.isclose(evidence.minimum_wall_thickness, 0.3, rel_tol=1e-9)


def test_audit_unfitted_resolution_catches_narrow_crevice() -> None:
    """Two thick walls separated by a 0.12 gap < h = 0.2 triggers NARROW_CREVICE."""
    mesh = _merge_boxes(
        (
            ((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
            ((2.12, 0.0, 0.0), (4.12, 2.0, 2.0)),
        )
    )
    evidence = audit_unfitted_resolution(TriangleBVH(mesh), mesh_spacing=0.2)
    assert UnfittedResolutionStatus.NARROW_CREVICE in evidence.status
    assert UnfittedResolutionStatus.THIN_WALL not in evidence.status
    assert evidence.accepted is False
    assert math.isclose(evidence.minimum_crevice_gap, 0.12, rel_tol=1e-9)


def test_audit_unfitted_resolution_catches_close_load_support_and_tiny_support() -> None:
    """Adjacent patches trigger LOAD_SUPPORT_CLOSE; tiny patch triggers UNDERRESOLVED_SUPPORT."""
    mesh = _outward_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    bvh = TriangleBVH(mesh)
    support = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        distance_tolerance=1e-6,
        name="bottom",
        cell_entity_set_id="faces",
    )
    side_load = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        distance_tolerance=1e-6,
        name="left",
        cell_entity_set_id="faces",
    )
    # Bottom and left faces share an edge -> gap == 0.0 < 3h.
    ev_close = audit_unfitted_resolution(
        bvh, mesh_spacing=0.2, support_selection=support, load_selection=side_load
    )
    assert UnfittedResolutionStatus.LOAD_SUPPORT_CLOSE in ev_close.status
    assert ev_close.accepted is False
    assert math.isclose(ev_close.load_support_gap, 0.0, abs_tol=1e-12)

    # Small cube [0, 1]^3 with h = 0.25 -> support area 1.0 < 50 * 0.25^2 = 3.125.
    small_mesh = _outward_box_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    small_support = select_surface_facets_by_box(
        small_mesh,
        (-0.1, -0.1, -0.1),
        (1.1, 1.1, 0.01),
        name="small-bottom",
        cell_entity_set_id="faces",
    )
    ev_small = audit_unfitted_resolution(
        TriangleBVH(small_mesh),
        mesh_spacing=0.25,
        support_selection=small_support,
        wall_thickness_factor=1.0,
    )
    assert UnfittedResolutionStatus.UNDERRESOLVED_SUPPORT in ev_small.status
    assert ev_small.accepted is False
    assert math.isclose(ev_small.support_area, 1.0, rel_tol=1e-12)


@pytest.mark.strict_jax
def test_audit_unfitted_resolution_catches_unconstrained_rigid_modes() -> None:
    """Both a planar roller support and a needle-thin hinge trigger UNCONSTRAINED_RIGID_MODES."""
    mesh = _outward_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    bvh = TriangleBVH(mesh)
    support = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        distance_tolerance=1e-6,
        name="bottom",
        cell_entity_set_id="faces",
    )
    ev_roller = audit_unfitted_resolution(
        bvh,
        mesh_spacing=0.2,
        support_selection=support,
        support_projectors=np.diag(np.asarray((0.0, 0.0, 1.0), dtype=np.float64)),
    )
    assert UnfittedResolutionStatus.UNCONSTRAINED_RIGID_MODES in ev_roller.status
    assert ev_roller.accepted is False
    assert ev_roller.rigid_mode_evidence is not None
    assert bool(ev_roller.rigid_mode_evidence.constrained) is False

    # Purely geometric needle-thin hinge support (width 1e-4, length 10.0) with no projectors.
    hinge_mesh = _outward_box_mesh((0.0, 0.0, 0.0), (10.0, 1e-4, 2.0))
    hinge_support = SurfaceSelection(
        "hinge-bottom", np.asarray((0, 1), dtype=np.int64), cell_entity_set_id="faces"
    )
    ev_hinge = audit_unfitted_resolution(
        TriangleBVH(hinge_mesh),
        mesh_spacing=0.01,
        support_selection=hinge_support,
        wall_thickness_factor=0.0,
        support_area_factor=0.0,
    )
    assert UnfittedResolutionStatus.UNCONSTRAINED_RIGID_MODES in ev_hinge.status
    assert ev_hinge.accepted is False


@pytest.mark.strict_jax
def test_support_rigid_modes_refuses_zero_threshold_singular_supports_and_bad_projectors() -> (
    None
):
    """minimum_ratio=0.0 is refused; singular supports stay False; complex/bool projectors fail."""
    pts_3d = np.asarray(((0.0, 0.0, 0.0),), dtype=np.float64)
    wts_1 = np.asarray((1.0,), dtype=np.float64)

    with pytest.raises(ValueError, match="minimum_ratio"):
        certify_support_rigid_modes(pts_3d, wts_1, dimension=3, minimum_ratio=0.0)
    with pytest.raises(ValueError, match="minimum_ratio_threshold"):
        SupportRigidModeEvidence(
            dimension=3,
            mode_count=6,
            gram_matrix=np.eye(6, dtype=np.float64),
            eigenvalues=np.ones((6,), dtype=np.float64),
            condition_ratio=1.0,
            minimum_ratio_threshold=0.0,
            constrained=True,
        )

    # Single-point and collinear supports are singular (constrained=False), even in float32
    # with an ultra-small threshold that underflows to 0.0 in float32.
    single_pt = certify_support_rigid_modes(
        pts_3d.astype(np.float32),
        wts_1.astype(np.float32),
        dimension=3,
        minimum_ratio=1e-45,
    )
    assert bool(single_pt.constrained) is False

    collinear_2d = np.asarray(((0.0, 0.0), (1.0, 0.0)), dtype=np.float64)
    col_ev = certify_support_rigid_modes(
        collinear_2d,
        np.ones((2,), dtype=np.float64),
        projectors=np.diag(np.asarray((1.0, 0.0), dtype=np.float64)),
        dimension=2,
        minimum_ratio=1e-12,
    )
    assert bool(col_ev.constrained) is False

    # Mixed float32/float64 inputs unify cleanly under strict_jax.
    tri_2d = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float32)
    mixed_ev = certify_support_rigid_modes(
        tri_2d, np.ones((3,), dtype=np.float64), dimension=2
    )
    assert bool(mixed_ev.constrained) is True

    # Complex and bool support_projectors fail closed with TypeError in both entrypoints.
    mesh = _outward_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    bvh = TriangleBVH(mesh)
    support = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        distance_tolerance=1e-6,
        name="bottom",
        cell_entity_set_id="faces",
    )
    for bad_proj in (
        np.eye(3, dtype=np.complex128),
        np.eye(3, dtype=np.bool_),
    ):
        with pytest.raises(TypeError, match="real-valued"):
            audit_unfitted_resolution(
                bvh,
                mesh_spacing=0.2,
                support_selection=support,
                support_projectors=bad_proj,
            )
        with pytest.raises(TypeError, match="real-valued"):
            certify_support_rigid_modes(
                np.asarray(
                    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
                ),
                np.ones((3,), dtype=np.float64),
                projectors=bad_proj,
                dimension=3,
            )
