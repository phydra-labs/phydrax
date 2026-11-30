#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for host-side surface facet selectors and BVH quadrature mappings."""

from __future__ import annotations

import numpy as np
import pytest

from phydrax.geometry.simplicial._bvh import TriangleBVH
from phydrax.geometry.simplicial._mesh import TriangleMesh
from phydrax.geometry.surface import (
    map_quadrature_to_surface_selection,
    select_surface_facets_by_box,
    select_surface_facets_by_normal_cone,
    select_surface_facets_by_plane,
    select_surface_facets_by_predicate,
    SurfaceQuadratureMapping,
    SurfaceSelection,
)


def _outward_box(
    lo: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hi: tuple[float, float, float] = (2.0, 1.0, 3.0),
) -> TriangleMesh:
    """Build a 12-triangle box with canonical outward face normals.

    Face pairs by index:
      0, 1: z = z0, normal (0, 0, -1)
      2, 3: z = z1, normal (0, 0, +1)
      4, 5: y = y0, normal (0, -1, 0)
      6, 7: y = y1, normal (0, +1, 0)
      8, 9: x = x1, normal (+1, 0, 0)
      10, 11: x = x0, normal (-1, 0, 0)
    """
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


def _octahedron() -> TriangleMesh:
    vertices = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    return TriangleMesh(vertices, faces)


def test_select_surface_facets_by_predicate_contract() -> None:
    mesh = _outward_box()
    sel = select_surface_facets_by_predicate(
        mesh,
        lambda centroids, normals: (centroids[:, 0] > 1.5) & (normals[:, 0] > 0.5),
        name="right-wall",
        cell_entity_set_id="box-faces",
        role="traction",
    )
    assert isinstance(sel, SurfaceSelection)
    assert sel.name == "right-wall"
    assert sel.role == "traction"
    assert sel.cell_entity_set_id == "box-faces"
    np.testing.assert_array_equal(np.asarray(sel.cell_global_ids), (8, 9))

    with pytest.raises(ValueError, match="matched zero faces"):
        select_surface_facets_by_predicate(
            mesh,
            lambda centroids, _normals: np.zeros((centroids.shape[0],), dtype=np.bool_),
            name="empty",
            cell_entity_set_id="box-faces",
        )
    with pytest.raises(TypeError, match="boolean"):
        select_surface_facets_by_predicate(
            mesh,
            lambda centroids, _normals: np.ones((centroids.shape[0],), dtype=np.int32),
            name="non-bool",
            cell_entity_set_id="box-faces",
        )
    with pytest.raises(ValueError, match="shape"):
        select_surface_facets_by_predicate(
            mesh,
            lambda _centroids, _normals: np.ones((2,), dtype=np.bool_),
            name="wrong-shape",
            cell_entity_set_id="box-faces",
        )
    with pytest.raises(TypeError):
        select_surface_facets_by_predicate(
            "not-a-mesh",  # ty: ignore[invalid-argument-type]
            lambda c, _n: np.ones((c.shape[0],), dtype=np.bool_),
            name="bad-mesh",
            cell_entity_set_id="box-faces",
        )


def test_select_surface_facets_by_plane_distinguishes_orientation_and_offset() -> None:
    mesh = _outward_box()
    bottom = select_surface_facets_by_plane(
        mesh,
        (0.5, 0.5, 0.0),
        (0.0, 0.0, -2.0),
        distance_tolerance=1e-6,
        normal_alignment=0.95,
        name="bottom",
        cell_entity_set_id="box-faces",
    )
    np.testing.assert_array_equal(np.asarray(bottom.cell_global_ids), (0, 1))

    # Same plane z=0 with opposite normal must not match bottom faces.
    with pytest.raises(ValueError, match="matched zero faces"):
        select_surface_facets_by_plane(
            mesh,
            (0.5, 0.5, 0.0),
            (0.0, 0.0, 1.0),
            distance_tolerance=1e-6,
            normal_alignment=0.9,
            name="flipped",
            cell_entity_set_id="box-faces",
        )

    with pytest.raises(ValueError, match="nonzero norm"):
        select_surface_facets_by_plane(
            mesh,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            distance_tolerance=1e-3,
            name="zero-normal",
            cell_entity_set_id="box-faces",
        )
    with pytest.raises(ValueError, match="normal_alignment"):
        select_surface_facets_by_plane(
            mesh,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            distance_tolerance=1e-3,
            normal_alignment=1.5,
            name="bad-align",
            cell_entity_set_id="box-faces",
        )


def test_select_surface_facets_by_box_and_normal_cone() -> None:
    mesh = _outward_box()
    top = select_surface_facets_by_box(
        mesh,
        (-0.1, -0.1, 2.9),
        (2.1, 1.1, 3.1),
        name="top-box",
        cell_entity_set_id="box-faces",
    )
    np.testing.assert_array_equal(np.asarray(top.cell_global_ids), (2, 3))

    with pytest.raises(ValueError, match="lower bounds"):
        select_surface_facets_by_box(
            mesh,
            (2.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            name="inverted-box",
            cell_entity_set_id="box-faces",
        )

    octa = _octahedron()
    # Upper 4 faces of octahedron have unit normals (+-1, +-1, +1)/sqrt(3), cos_z = +1/sqrt(3) ~ 0.577.
    upper_cone = select_surface_facets_by_normal_cone(
        octa,
        (0.0, 0.0, 5.0),
        0.5,
        name="upper-cone",
        cell_entity_set_id="octa-faces",
    )
    np.testing.assert_array_equal(np.asarray(upper_cone.cell_global_ids), (0, 1, 2, 3))

    with pytest.raises(ValueError, match="minimum_cosine"):
        select_surface_facets_by_normal_cone(
            octa,
            (0.0, 0.0, 1.0),
            -1.2,
            name="bad-cos",
            cell_entity_set_id="octa-faces",
        )


@pytest.mark.strict_jax
def test_map_quadrature_to_surface_selection_projects_and_masks_accurately() -> None:
    mesh = _outward_box()
    bvh = TriangleBVH(mesh)
    bottom = select_surface_facets_by_plane(
        mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        distance_tolerance=1e-6,
        name="bottom",
        cell_entity_set_id="box-faces",
    )
    points = np.asarray(
        (
            (0.5, 0.25, 0.0),  # directly on bottom face -> inside selection
            (1.2, 0.6, -0.04),  # 0.04 away from bottom face -> within 0.05 tolerance
            (1.2, 0.6, -0.2),  # 0.2 away from bottom face -> exceeds 0.05 tolerance
            (1.0, 0.5, 3.0),  # directly on top face (unselected) -> masked False
        ),
        dtype=np.float64,
    )
    mapping = map_quadrature_to_surface_selection(
        bvh, bottom, points, maximum_distance=0.05
    )
    mapping_repeat = map_quadrature_to_surface_selection(
        bvh, bottom, points, maximum_distance=0.05
    )
    assert isinstance(mapping, SurfaceQuadratureMapping)
    assert mapping.selection_id == bottom.selection_id
    assert mapping.mapping_id == mapping_repeat.mapping_id
    np.testing.assert_array_equal(
        np.asarray(mapping.in_selection_mask), (True, True, False, False)
    )
    np.testing.assert_allclose(
        np.asarray(mapping.distances), (0.0, 0.04, 0.2, 0.0), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(mapping.normals[:3]),
        np.tile(np.asarray((0.0, 0.0, -1.0), dtype=np.float64), (3, 1)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(mapping.normals[3]), (0.0, 0.0, 1.0), atol=1e-12
    )
    assert int(mapping.nearest_face_indices[0]) in (0, 1)
    assert int(mapping.nearest_face_indices[3]) in (2, 3)

    # Empty point batch succeeds cleanly.
    empty_map = map_quadrature_to_surface_selection(
        bvh, bottom, np.empty((0, 3), dtype=np.float64), maximum_distance=0.05
    )
    assert empty_map.nearest_face_indices.shape == (0,)
    assert empty_map.normals.shape == (0, 3)

    # Invalid arguments fail closed.
    with pytest.raises(ValueError, match="non-negative"):
        map_quadrature_to_surface_selection(bvh, bottom, points, maximum_distance=-1.0)
    bad_sel = SurfaceSelection(
        "oob", np.asarray((99,), dtype=np.int64), cell_entity_set_id="box-faces"
    )
    with pytest.raises(ValueError, match="outside"):
        map_quadrature_to_surface_selection(bvh, bad_sel, points, maximum_distance=0.1)
    with pytest.raises(TypeError):
        map_quadrature_to_surface_selection(
            "not-a-bvh",  # ty: ignore[invalid-argument-type]
            bottom,
            points,
            maximum_distance=0.1,
        )


@pytest.mark.strict_jax
def test_surface_quadrature_mapping_rejects_complex_bool_and_non_bool_mask() -> None:
    """SurfaceQuadratureMapping refuses complex/bool numerics and non-bool masks with TypeError."""
    faces = np.asarray((0, 1), dtype=np.int32)
    dists = np.asarray((0.0, 0.1), dtype=np.float64)
    normals = np.asarray(((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)), dtype=np.float64)
    mask = np.asarray((True, False), dtype=np.bool_)

    with pytest.raises(TypeError, match="distances"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=np.asarray((0.0 + 1.0j, 0.1 + 0.0j), dtype=np.complex128),
            normals=normals,
            in_selection_mask=mask,
        )
    with pytest.raises(TypeError, match="distances"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=np.asarray((True, False), dtype=np.bool_),
            normals=normals,
            in_selection_mask=mask,
        )
    with pytest.raises(TypeError, match="normals"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=dists,
            normals=normals.astype(np.complex128),
            in_selection_mask=mask,
        )
    with pytest.raises(TypeError, match="normals"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=dists,
            normals=np.ones((2, 3), dtype=np.bool_),
            in_selection_mask=mask,
        )
    with pytest.raises(TypeError, match="boolean"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=dists,
            normals=normals,
            in_selection_mask=np.asarray((1, 0), dtype=np.int32),
        )
    with pytest.raises(ValueError, match="shape"):
        SurfaceQuadratureMapping(
            selection_id="sel",
            nearest_face_indices=faces,
            distances=dists,
            normals=normals,
            in_selection_mask=np.asarray((True,), dtype=np.bool_),
        )
