#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Tests for the multi-patch IGA complex bridge from UntrimmedBRepAtlas."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization.iga import (
    iga_complex_from_untrimmed_atlas,
    UntrimmedIGAComplex,
)
from phydrax.geometry.brep import (
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    brep_sphere,
    brep_torus,
    BRepEntityId,
    BSplineSurfacePatch,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
    untrim_brep_model,
    UntrimmedBRepAtlas,
    UntrimmedBRepEvidence,
    UntrimmedPatchAdjacency,
    UntrimPolicy,
)


_SI = SpatialCoordinateContract.si()


def _side_values(grid: np.ndarray, side: int, /) -> np.ndarray:
    if side == 0:
        return grid[:, 0]
    if side == 1:
        return grid[-1, :]
    if side == 2:
        return grid[:, -1]
    if side == 3:
        return grid[0, :]
    raise ValueError("Invalid side index.")


@pytest.mark.parametrize(
    "shape",
    ["box", "cylinder", "cone_pointed", "sphere", "torus", "plate_with_hole"],
)
def test_iga_complex_from_untrimmed_atlas_structure_manifold_and_c0(shape: str) -> None:
    if shape == "box":
        model = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    elif shape == "cylinder":
        model = brep_cylinder(1.0, 2.0, coordinate_contract=_SI)
    elif shape == "cone_pointed":
        model = brep_cone(1.0, 0.0, 2.0, coordinate_contract=_SI)
    elif shape == "sphere":
        model = brep_sphere(1.5, coordinate_contract=_SI)
    elif shape == "torus":
        model = brep_torus(2.0, 0.5, coordinate_contract=_SI)
    else:
        xy = ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        outer = ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
        hole = ProfileLoop.polygon(((1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)))
        model = brep_extrusion(
            PlanarProfile(xy, outer, (hole,)), (0.0, 0.0, 1.0), coordinate_contract=_SI
        )

    atlas = untrim_brep_model(model)
    complex_obj = iga_complex_from_untrimmed_atlas(atlas)
    assert isinstance(complex_obj, UntrimmedIGAComplex)
    assert complex_obj.num_patches == atlas.num_patches
    assert len(complex_obj.bases) == atlas.num_patches
    assert len(complex_obj.geometries) == atlas.num_patches
    assert len(complex_obj.patch_atlas.patch_ids) == atlas.num_patches
    assert len(complex_obj.cell_complex.interfaces) == len(atlas.adjacencies)
    assert complex_obj.boundary_atlas.num_charts == atlas.num_patches
    collapsed_pole_dofs = sum(len(group) - 1 for group in atlas.pole_vertex_groups)
    assert complex_obj.num_reduced_dofs == atlas.num_pool_points - collapsed_pole_dofs

    if shape in ("cylinder", "cone_pointed", "sphere"):
        assert len(atlas.pole_vertex_groups) > 0
    if shape in ("sphere", "torus"):
        # Periodic seams connect distinct patches along every seam edge
        assert len(complex_obj.cell_complex.interfaces) > 0

    # Manifold differential geometry evaluation across all charts at an interior point
    charts = jnp.arange(complex_obj.num_patches, dtype=jnp.int32)
    refs = jnp.full((complex_obj.num_patches, 2), 0.5, dtype=jnp.float64)
    geom = complex_obj.manifold.evaluate(charts, refs)
    assert bool(jnp.all(jnp.isfinite(geom.frame.origin)))
    assert bool(jnp.all(geom.frame.rank == 2))

    # Strong C0 ConstraintMap guarantees shared boundary DOFs and poles are single-valued
    rng = np.random.default_rng(42)
    z_reduced = jnp.asarray(
        rng.normal(size=(complex_obj.num_reduced_dofs,)), dtype=jnp.float64
    )
    u_full = np.asarray(
        complex_obj.c0_constraint.homogeneous_correction(z_reduced), dtype=np.float64
    )
    assert u_full.shape == (complex_obj.num_full_dofs,)

    patch_grids: list[np.ndarray] = []
    for p_idx, offset in enumerate(complex_obj.patch_dof_offsets):
        shape_p = complex_obj.bases[p_idx].control_shape
        size_p = shape_p[0] * shape_p[1]
        patch_grids.append(u_full[offset : offset + size_p].reshape(shape_p))

    for adj in atlas.adjacencies:
        left_trace = _side_values(patch_grids[adj.left_patch], adj.left_side)
        right_trace = _side_values(patch_grids[adj.right_patch], adj.right_side)
        if adj.orientation_sign < 0:
            right_trace = right_trace[::-1]
        assert np.array_equal(left_trace, right_trace)

    # Every pole vertex group MUST collapse to a single scalar DOF value across all patches
    for group in atlas.pole_vertex_groups:
        group_set = frozenset(group)
        pole_values: list[float] = []
        for p_idx, pool_grid in enumerate(atlas.patch_pool_indices):
            host_idx = np.asarray(pool_grid, dtype=np.int32)
            for i in range(host_idx.shape[0]):
                for j in range(host_idx.shape[1]):
                    if int(host_idx[i, j]) in group_set:
                        pole_values.append(float(patch_grids[p_idx][i, j]))
        assert len(pole_values) >= len(group)
        assert all(val == pole_values[0] for val in pole_values)

    # Adjoint consistency <P z, r> == <z, P^T r>
    r_full = jnp.asarray(rng.normal(size=(complex_obj.num_full_dofs,)), dtype=jnp.float64)
    r_reduced = complex_obj.c0_constraint.reduce_vector(r_full)
    lhs = float(jnp.dot(jnp.asarray(u_full, dtype=jnp.float64), r_full))
    rhs = float(jnp.dot(z_reduced, r_reduced))
    assert abs(lhs - rhs) <= 1.0e-12 * max(1.0, abs(lhs))


def test_iga_complex_rejects_invalid_rank_tolerance_and_refused_atlas() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    with pytest.raises(ValueError):
        iga_complex_from_untrimmed_atlas(atlas, rank_tolerance=0.0)
    with pytest.raises(ValueError):
        iga_complex_from_untrimmed_atlas(atlas, rank_tolerance=-1.0e-6)

    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_SI)
    refused = untrim_brep_model(cyl, policy=UntrimPolicy(max_patches_per_face=1))
    assert not refused.evidence.accepted
    with pytest.raises(ValueError, match="accepted"):
        iga_complex_from_untrimmed_atlas(refused)


@pytest.mark.strict_jax
def test_iga_complex_c0_constraint_strict_jax_on_two_patch_atlas() -> None:
    kn = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    w = np.ones((2, 2), dtype=np.float64)
    p0 = BSplineSurfacePatch(
        np.asarray(
            (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
            dtype=np.float64,
        ),
        w,
        kn,
        kn,
        1,
        1,
    )
    p1 = BSplineSurfacePatch(
        np.asarray(
            (((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)), ((2.0, 0.0, 0.0), (2.0, 1.0, 0.0))),
            dtype=np.float64,
        ),
        w,
        kn,
        kn,
        1,
        1,
    )
    pool = jnp.asarray(
        (
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 1.0),
            (1.0, 0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0, 1.0),
            (2.0, 0.0, 0.0, 1.0),
            (2.0, 1.0, 0.0, 1.0),
        ),
        dtype=jnp.float64,
    )
    atlas = UntrimmedBRepAtlas(
        patches=(p0, p1),
        homogeneous_pool=pool,
        patch_pool_indices=(
            jnp.asarray(((0, 1), (2, 3)), dtype=jnp.int32),
            jnp.asarray(((2, 3), (4, 5)), dtype=jnp.int32),
        ),
        parent_face_indices=(0, 1),
        parent_entity_ids=(
            BRepEntityId("strict-jax", "rev0", "face", 0),
            BRepEntityId("strict-jax", "rev0", "face", 1),
        ),
        physical_tags=("left", "right"),
        adjacencies=(
            UntrimmedPatchAdjacency(
                left_patch=0,
                left_side=1,
                right_patch=1,
                right_side=3,
                orientation_sign=1,
                shared_edge_index=0,
                dihedral_angle_rad=0.0,
            ),
        ),
        evidence=UntrimmedBRepEvidence(
            statuses=("exact", "exact"),
            position_error_bounds=np.zeros((2,), dtype=np.float64),
            normal_angle_bounds=np.zeros((2,), dtype=np.float64),
            jacobian_lower_bounds=np.ones((2,), dtype=np.float64),
            collocation_condition_numbers=np.ones((2,), dtype=np.float64),
            reasons=("", ""),
            watertight=True,
            max_position_error=0.0,
            max_normal_angle_error=0.0,
            model_id="strict-jax",
            atlas_id="strict-jax-atlas",
        ),
        coordinate_contract=_SI,
        source_model_id="strict-jax",
        atlas_id="strict-jax-atlas",
        is_solid=False,
    )
    ic = iga_complex_from_untrimmed_atlas(atlas)
    assert ic.num_reduced_dofs == 6
    z = jnp.arange(6, dtype=jnp.float64)
    u = ic.c0_constraint.homogeneous_correction(z)
    r = ic.c0_constraint.reduce_vector(u)
    assert u.shape == (8,)
    assert r.shape == (6,)
    assert bool(jnp.all(jnp.isfinite(u))) and bool(jnp.all(jnp.isfinite(r)))
