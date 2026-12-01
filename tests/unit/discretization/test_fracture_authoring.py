#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for deterministic Voronoi and noisy-plane convex fracture authoring."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.particle._bond import evaluate_bonds
from phydrax.discretization.particle._bond_stress import (
    BondStressGraphPlan,
    BondStressMaterialPlan,
    BondStressSolverPolicy,
)
from phydrax.discretization.particle._convex_contact import ConvexShapePlan
from phydrax.discretization.particle._fracture_authoring import (
    box_convex_shape,
    NoisyPlaneSliceAuthoringPlan,
    value_noise_3d_with_gradient,
    VoronoiFractureAuthoringPlan,
    VoronoiSitePattern,
)
from phydrax.discretization.particle._island_splitter import split_support_graph_islands


def _assert_watertight_outward_convex(shape: ConvexShapePlan) -> None:
    """Independent host verification of closed manifold outward convexity."""
    verts = np.asarray(shape.vertices, dtype=np.float64)
    tris = np.asarray(shape.triangles, dtype=np.int32)
    directed: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for tri in tris:
        for u, v in (
            (int(tri[0]), int(tri[1])),
            (int(tri[1]), int(tri[2])),
            (int(tri[2]), int(tri[0])),
        ):
            key = (u, v) if u < v else (v, u)
            directed.setdefault(key, []).append((u, v))
    assert len(directed) >= 6
    for uses in directed.values():
        assert len(uses) == 2
        assert uses[0] == uses[1][::-1]
    assert float(shape.volume) > 0.0
    # Verify outward normals satisfy n . (v - v0) <= tol for every vertex.
    faces = verts[tris]
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals = cross / np.linalg.norm(cross, axis=-1, keepdims=True)
    signed = np.sum(normals[:, None, :] * (verts[None, :, :] - faces[:, :1, :]), axis=-1)
    assert float(np.max(signed)) <= 1.0e-10


@pytest.mark.parametrize(
    "pattern",
    ["uniform", "clustered", "radial", "sphere"],
    ids=["uniform", "clustered", "radial", "sphere"],
)
def test_cube_voronoi_patterns_conserve_volume_and_watertightness(
    pattern: VoronoiSitePattern,
) -> None:
    """All four Voronoi site patterns partition a cube into watertight volume-conserving chunks."""
    cube = box_convex_shape([0.0, 0.0, 0.0], [2.0, 1.5, 1.0])
    plan = VoronoiFractureAuthoringPlan(
        cube,
        10,
        pattern=pattern,
        seed=42,
        density=2.5,
        ground_plane_z=0.0,
    )
    res1 = plan.build()
    res2 = plan.build()
    assert res1.result_id == res2.result_id
    assert res1.chunk_count >= 2
    assert res1.bond_count >= res1.chunk_count - 1

    # Exact volume conservation: sum(V_chunk) == V_cube.
    assert float(res1.shell_volume) == pytest.approx(3.0, rel=1.0e-12)
    assert float(jnp.sum(res1.chunk_volumes)) == pytest.approx(3.0, rel=1.0e-11)
    assert float(res1.volume_residual) < 1.0e-11

    for chunk in res1.chunks:
        _assert_watertight_outward_convex(chunk)

    assert np.all(np.asarray(res1.bond_areas) > 0.0)
    norms = np.linalg.norm(np.asarray(res1.bond_normals), axis=-1)
    assert np.allclose(norms, 1.0, atol=1.0e-12)


def test_anisotropic_rotated_voronoi_conserves_volume() -> None:
    """Anisotropic scaled and rotated Voronoi cells still partition a cube exactly."""
    cube = box_convex_shape([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    theta = math.pi / 5.0
    rot_z = np.asarray(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    plan = VoronoiFractureAuthoringPlan(
        cube,
        8,
        pattern="uniform",
        seed=7,
        cell_scale=(2.0, 0.75, 1.25),
        cell_rotation=rot_z,
    )
    res = plan.build()
    assert res.chunk_count >= 2
    assert float(jnp.sum(res.chunk_volumes)) == pytest.approx(8.0, rel=1.0e-11)
    for chunk in res.chunks:
        _assert_watertight_outward_convex(chunk)


def test_plane_slicing_exact_volume_and_coplanar_bond_area_sums() -> None:
    """Axis-aligned slicing of a unit cube yields exact chunk volumes and interface area sums."""
    unit_cube = box_convex_shape([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    # (2, 2, 1) cuts -> 3 * 3 * 2 = 18 sub-boxes; 5 internal slice planes of area 1.0 each!
    plan = NoisyPlaneSliceAuthoringPlan(
        unit_cube,
        (2, 2, 1),
        noise_amplitude=0.0,
        noise_normal_tilt=0.0,
        ground_plane_z=0.0,
    )
    res = plan.build()
    assert res.chunk_count == 18
    assert float(jnp.sum(res.chunk_volumes)) == pytest.approx(1.0, rel=1.0e-13)
    assert float(res.volume_residual) < 1.0e-13
    # Internal face count on 3x3x2 grid: 2*(3*2) + 2*(3*2) + 1*(3*3) = 12 + 12 + 9 = 33 bonds.
    assert res.bond_count == 33
    # Sum of all coplanar bond areas must equal total internal cut area = 2 + 2 + 1 = 5.0!
    assert float(jnp.sum(res.bond_areas)) == pytest.approx(5.0, rel=1.0e-12)
    for chunk in res.chunks:
        _assert_watertight_outward_convex(chunk)


@pytest.mark.parametrize("per_chunk_noise", [False, True], ids=["global", "per-chunk"])
def test_noisy_plane_slicing_conserves_volume_and_matches_noise_gradient(
    per_chunk_noise: bool,
) -> None:
    """Noisy multi-octave slicing preserves exact volume sum and watertight convexity."""
    # Check analytical gradient of deterministic 3-D multi-octave value noise via finite differences.
    probe = np.asarray([0.37, -0.82, 1.19], dtype=np.float64)
    _, grad = value_noise_3d_with_gradient(probe, seed=13, octaves=3, frequency=1.7)
    eps = 1.0e-6
    fd = np.zeros((3,), dtype=np.float64)
    for axis in range(3):
        step = np.zeros((3,), dtype=np.float64)
        step[axis] = eps
        vp, _ = value_noise_3d_with_gradient(
            probe + step, seed=13, octaves=3, frequency=1.7
        )
        vm, _ = value_noise_3d_with_gradient(
            probe - step, seed=13, octaves=3, frequency=1.7
        )
        fd[axis] = (vp - vm) / (2.0 * eps)
    assert np.allclose(grad, fd, rtol=1.0e-6, atol=1.0e-7)

    cube = box_convex_shape([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    plan = NoisyPlaneSliceAuthoringPlan(
        cube,
        (2, 1, 1),
        seed=19,
        noise_amplitude=0.06,
        noise_normal_tilt=0.12,
        noise_frequency=2.5,
        noise_octaves=3,
        per_chunk_noise=per_chunk_noise,
        ground_plane_z=0.0,
    )
    res = plan.build()
    assert res.chunk_count >= 6
    assert float(jnp.sum(res.chunk_volumes)) == pytest.approx(1.0, rel=1.0e-11)
    assert float(res.volume_residual) < 1.0e-11
    assert res.bond_count >= res.chunk_count - 1
    for chunk in res.chunks:
        _assert_watertight_outward_convex(chunk)


@pytest.mark.strict_jax
def test_end_to_end_lowering_to_bond_graph_stress_solver_and_support_graph() -> None:
    """Authored cube lowers seamlessly into DEM bonds, stress solver, and island splitter."""
    cube = box_convex_shape([0.0, 0.0, 0.0], [1.0, 1.0, 2.0])
    # Slice horizontally once at z = 1.0 (bottom chunk grounded, top chunk supported by bottom).
    authored = NoisyPlaneSliceAuthoringPlan(
        cube,
        (0, 0, 1),
        density=1000.0,
        ground_plane_z=0.0,
    ).build()
    assert authored.chunk_count == 2
    assert authored.bond_count == 1
    assert float(authored.bond_areas[0]) == pytest.approx(1.0, rel=1.0e-12)

    fixed_mask = authored.support_hierarchy_plan.world_bonded_mask
    assert fixed_mask.tolist() == [True, False]

    _, bodies, kinematics, prepared_bonds, prepared_support = (
        authored.prepare_rigid_body_system(fixed_mask=fixed_mask)
    )

    # 1. Dynamic DEM bond evaluation has exact zero resting energy!
    dem_state = prepared_bonds.initialize_state()
    dem_eval = evaluate_bonds(prepared_bonds, kinematics, dem_state)
    assert bool(dem_eval.successful)
    assert jnp.allclose(dem_eval.stored_energy, 0.0, atol=1.0e-12)
    assert jnp.allclose(dem_eval.bond_force, 0.0, atol=1.0e-12)

    # 2. Quasi-static 6-DOF stress solve under gravity recovers exact weight compression!
    material = BondStressMaterialPlan(1.0e5, 2.0e5)
    stress_graph = BondStressGraphPlan(
        authored.bond_graph_plan,
        material,
        policy=BondStressSolverPolicy(tolerance=1.0e-10, max_iterations=128),
        node_volumes=authored.chunk_volumes,
    ).prepare(prepared_bonds)
    g = 9.81
    stress = stress_graph.solve(
        kinematics, gravity=jnp.asarray([0.0, 0.0, -g], dtype=jnp.float64)
    )
    assert bool(stress.successful)
    # Top chunk mass = 1000 kg on area 1.0 m^2 -> compression stress = 9810 Pa.
    assert float(stress.compression_stress[0]) == pytest.approx(1000.0 * g, rel=1.0e-7)
    assert float(stress.tension_stress[0]) == pytest.approx(0.0, abs=1.0e-7)

    # 3. Support-graph hierarchy starts collapsed at root, then detaches top chunk on bond break.
    sup_state = prepared_support.initialize_state()
    assert int(sup_state.island_count) == 1
    assert sup_state.world_supported_mask.tolist() == [True, True]
    assert sup_state.visible_chunk_mask.tolist() == [True, False, False]

    split = split_support_graph_islands(
        prepared_support,
        sup_state,
        jnp.asarray([False], dtype=jnp.bool_),
    )
    assert bool(split.successful)
    assert bool(split.did_split)
    assert int(split.island_count) == 2
    assert split.world_supported_mask.tolist() == [True, False]
    assert split.visible_chunk_mask.tolist() == [False, True, True]


def test_authoring_plans_reject_bool_and_non_int_site_count_and_material_id() -> None:
    """Voronoi and noisy-plane authoring plans raise TypeError on bool/float integer args."""
    cube = box_convex_shape([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

    with pytest.raises(TypeError, match="site_count"):
        VoronoiFractureAuthoringPlan(cube, True)
    with pytest.raises(TypeError, match="site_count"):
        VoronoiFractureAuthoringPlan(cube, 4.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="site_count"):
        VoronoiFractureAuthoringPlan(cube, 1)

    with pytest.raises(TypeError, match="material_id"):
        VoronoiFractureAuthoringPlan(cube, 4, material_id=True)
    with pytest.raises(TypeError, match="material_id"):
        VoronoiFractureAuthoringPlan(cube, 4, material_id=1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="material_id"):
        VoronoiFractureAuthoringPlan(cube, 4, material_id=-1)

    with pytest.raises(TypeError, match="material_id"):
        NoisyPlaneSliceAuthoringPlan(cube, (1, 0, 0), material_id=False)
    with pytest.raises(TypeError, match="material_id"):
        NoisyPlaneSliceAuthoringPlan(
            cube,
            (1, 0, 0),
            material_id=2.5,  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="material_id"):
        NoisyPlaneSliceAuthoringPlan(cube, (1, 0, 0), material_id=-2)
