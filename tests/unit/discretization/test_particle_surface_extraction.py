#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.particle._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairRelation,
)
from phydrax.discretization.particle._surface_extraction import (
    DiffuseFluidParticlePlan,
    DiffuseParticleRegime,
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
)
from phydrax.discretization.spatial._halo_sparse_blocks import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
)
from phydrax.geometry import (
    intersect_triangle_rays,
    prepare_triangle_ray_query,
    TriangleRayQueryPlan,
)
from phydrax.geometry.simplicial import TriangleMesh
from phydrax.sparse import EdgeRelation


def _make_surface_grid(
    *,
    grid_n: int = 16,
    block_n: int = 4,
) -> tuple[HaloSparseBlockTopologyPlan, HaloSparseBlockTopologyState]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    g = grid_n // block_n
    coords = jnp.asarray(
        [[x, y, z] for x in range(g) for y in range(g) for z in range(g)],
        dtype=jnp.int32,
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        coords.shape[0],
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan, halo_width=1, default_boundary_mode="ambient"
    )
    state = halo_plan.build_from_block_coordinates(coords)
    return halo_plan, state


@pytest.mark.strict_jax
def test_yu_turk_anisotropy_bulk_planar_sheet_and_isolated_fallback() -> None:
    plan = YuTurkAnisotropyPlan(
        0.1,
        position_smoothing_lambda=0.8,
        minimum_neighbors=6,
        k_min=0.25,
        k_max=2.0,
        maximum_anisotropy=4.0,
    )
    # 1) Planar 2D sheet in XY (z = 0) + 1 isolated outlier far away at (5, 5, 5)
    xs, ys = np.meshgrid(
        np.linspace(-0.12, 0.12, 5, dtype=np.float64),
        np.linspace(-0.12, 0.12, 5, dtype=np.float64),
        indexing="ij",
    )
    sheet = np.stack(
        (xs.ravel(), ys.ravel(), np.zeros(xs.size, dtype=np.float64)), axis=-1
    )
    # Add small out-of-plane offset to center particle (index 12) so Laplacian smoothing pulls it back
    sheet[12, 2] += 0.02
    positions = jnp.asarray(
        np.vstack((sheet, np.array([[5.0, 5.0, 5.0]], dtype=np.float64))),
        dtype=jnp.float64,
    )
    aniso = jax.jit(lambda p: plan.evaluate(p))(positions)
    assert bool(aniso.successful)
    # Center sheet particle (idx 12) has >= 6 neighbors, thin Z axis, wide X/Y axes
    assert int(aniso.neighbor_count[12]) >= 6
    assert not bool(aniso.isotropic_fallback[12])
    semi_center = np.asarray(aniso.semi_axes[12])
    assert semi_center[0] == pytest.approx(0.025, rel=1.0e-3)  # k_min * h = 0.25 * 0.1
    assert semi_center[2] == pytest.approx(0.1, rel=1.0e-3)
    # Smallest principal eigenvector aligns with Z axis
    z_vec = np.abs(np.asarray(aniso.principal_axes[12, :, 0]))
    assert z_vec[2] > 0.99
    # Laplacian position smoothing reduced out-of-plane perturbation on particle 12
    assert abs(float(aniso.smoothed_positions[12, 2])) < 0.01

    # Isolated particle (last index) gets clean isotropic fallback with ZERO NaNs
    iso_idx = positions.shape[0] - 1
    assert bool(aniso.isotropic_fallback[iso_idx])
    np.testing.assert_allclose(aniso.semi_axes[iso_idx], [0.1, 0.1, 0.1])
    np.testing.assert_allclose(aniso.anisotropy_matrix[iso_idx], np.eye(3) * 10.0)
    np.testing.assert_allclose(aniso.smoothed_positions[iso_idx], [5.0, 5.0, 5.0])


@pytest.mark.strict_jax
def test_sparse_marching_cubes_sphere_watertight_and_mesh_contract() -> None:
    halo_plan, state = _make_surface_grid(grid_n=16, block_n=4)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    center = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)[None, None, None, None, :]
    radius = 0.28
    sphere_sdf = jnp.linalg.norm(xyz - center, axis=-1) - jnp.asarray(
        radius, dtype=jnp.float64
    )

    extractor = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="marching-cubes",
        vertex_capacity=2048,
        triangle_capacity=4096,
        smoothing_iterations=0,
    ).prepare()
    extracted = jax.jit(lambda s, f: extractor.extract_from_sdf(s, f))(state, sphere_sdf)
    assert bool(extracted.successful)
    assert bool(extracted.capacity_sufficient)
    assert int(extracted.vertex_count) > 100
    assert int(extracted.triangle_count) > 200

    # Check vertices sit on sphere surface and area-weighted normals point outward
    v_valid = np.asarray(extracted.vertex_valid)
    verts = np.asarray(extracted.vertices)[v_valid]
    norms = np.asarray(extracted.vertex_normals)[v_valid]
    radii = np.linalg.norm(verts - np.array([0.5, 0.5, 0.5]), axis=-1)
    assert np.max(np.abs(radii - radius)) < 0.03
    radial_unit = (verts - np.array([0.5, 0.5, 0.5])) / radii[:, None]
    assert np.min(np.sum(norms * radial_unit, axis=-1)) > 0.90

    # Convert to TriangleMesh -> watertight genus-0 sphere ready for phydrax.rendering
    mesh = extracted.to_triangle_mesh(source_id="mc-sphere")
    assert isinstance(mesh, TriangleMesh)
    assert mesh.topology.watertight
    assert mesh.topology.euler_characteristic == 2


def test_extracted_triangle_mesh_rendering_ray_query_interop() -> None:
    halo_plan, state = _make_surface_grid(grid_n=16, block_n=4)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    center = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)[None, None, None, None, :]
    radius = 0.28
    sphere_sdf = jnp.linalg.norm(xyz - center, axis=-1) - jnp.asarray(
        radius, dtype=jnp.float64
    )
    extractor = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="marching-cubes",
        vertex_capacity=2048,
        triangle_capacity=4096,
    ).prepare()
    mesh = extractor.extract_from_sdf(state, sphere_sdf).to_triangle_mesh(
        source_id="mc-sphere-ray"
    )
    # All triangles belong to one physical surface (entity_id = 0), matching phydrax.rendering
    ray_query = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            mesh.vertices,
            mesh.faces,
            entity_ids=np.zeros((mesh.faces.shape[0],), dtype=np.int32),
        )
    )
    hits = intersect_triangle_rays(
        ray_query,
        jnp.asarray([[0.0, 0.5, 0.5], [0.0, 0.53, 0.47]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
    )
    assert bool(jnp.all(hits.successful))
    assert bool(jnp.all(hits.front_facing))
    assert float(hits.intersection.distances[0]) == pytest.approx(0.5 - radius, abs=0.02)
    expected_off = 0.5 - np.sqrt(radius**2 - 0.03**2 - 0.03**2)
    assert float(hits.intersection.distances[1]) == pytest.approx(expected_off, abs=0.02)


@pytest.mark.strict_jax
def test_sparse_dual_contouring_sphere_and_box_qef() -> None:
    halo_plan, state = _make_surface_grid(grid_n=16, block_n=4)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    center = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)[None, None, None, None, :]
    # Exact signed distance of a sphere
    sphere_sdf = jnp.linalg.norm(xyz - center, axis=-1) - jnp.asarray(
        0.28, dtype=jnp.float64
    )

    dc_extractor = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="dual-contouring",
        vertex_capacity=2048,
        triangle_capacity=4096,
        qef_regularization=1.0e-3,
    ).prepare()
    dc_extract = jax.jit(lambda s, f: dc_extractor.extract_from_sdf(s, f))
    extracted = dc_extract(state, sphere_sdf)
    assert bool(extracted.successful)
    mesh = extracted.to_triangle_mesh(source_id="dc-sphere")
    assert isinstance(mesh, TriangleMesh)
    assert mesh.topology.watertight
    assert mesh.topology.euler_characteristic == 2
    # Outward normals on sphere
    v_valid = np.asarray(extracted.vertex_valid)
    verts = np.asarray(extracted.vertices)[v_valid]
    norms = np.asarray(extracted.vertex_normals)[v_valid]
    radial = verts - np.array([0.5, 0.5, 0.5])
    radial = radial / np.linalg.norm(radial, axis=-1, keepdims=True)
    assert np.min(np.sum(norms * radial, axis=-1)) > 0.85

    # Axis-aligned box SDF (sharp edges/corners reconstructed by QEF)
    half = jnp.asarray([0.22, 0.22, 0.22], dtype=jnp.float64)[None, None, None, None, :]
    q = jnp.abs(xyz - center) - half
    box_sdf = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(
        jnp.max(q, axis=-1), 0.0
    )
    box_extracted = dc_extract(state, box_sdf)
    assert bool(box_extracted.successful)
    box_mesh = box_extracted.to_triangle_mesh(source_id="dc-box")
    assert box_mesh.topology.watertight
    assert box_mesh.topology.euler_characteristic == 2


@pytest.mark.strict_jax
def test_particle_splat_sdf_filters_and_taubin_non_shrinking_smoothing() -> None:
    halo_plan, state = _make_surface_grid(grid_n=16, block_n=4)
    # Cluster of particles inside sphere of radius ~0.2
    rng = np.random.default_rng(123)
    raw = rng.uniform(-0.14, 0.14, size=(24, 3))
    positions = jnp.asarray(0.5 + raw, dtype=jnp.float64)
    aniso = YuTurkAnisotropyPlan(0.11, minimum_neighbors=4).evaluate(positions)

    base_ext = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="marching-cubes",
        particle_radius=0.11,
        blend_smoothness=0.02,
        vertex_capacity=2048,
        triangle_capacity=4096,
    ).prepare()
    sdf_raw = base_ext.splat_particles(state, positions, anisotropy=aniso)
    sdf_grow = base_ext.filter_sdf(state, sdf_raw, filter_ops=("morph-grow",))
    sdf_shrink = base_ext.filter_sdf(state, sdf_raw, filter_ops=("morph-shrink",))
    sdf_smooth = base_ext.filter_sdf(state, sdf_raw, filter_ops=("gaussian-smooth",))

    count_raw = int(jnp.sum(sdf_raw < 0.0))
    count_grow = int(jnp.sum(sdf_grow < 0.0))
    count_shrink = int(jnp.sum(sdf_shrink < 0.0))
    assert count_grow > count_raw > count_shrink
    assert bool(jnp.all(jnp.isfinite(sdf_smooth)))

    # Taubin smoothing preserves mean sphere radius (non-shrinking)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    center = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)[None, None, None, None, :]
    sphere_sdf = jnp.linalg.norm(xyz - center, axis=-1) - jnp.asarray(
        0.28, dtype=jnp.float64
    )
    unsmoothed = (
        SparseIsosurfaceExtractionPlan(
            halo_plan,
            algorithm="marching-cubes",
            vertex_capacity=2048,
            triangle_capacity=4096,
            smoothing_iterations=0,
        )
        .prepare()
        .extract_from_sdf(state, sphere_sdf)
    )
    taubin_mesh = (
        SparseIsosurfaceExtractionPlan(
            halo_plan,
            algorithm="marching-cubes",
            vertex_capacity=2048,
            triangle_capacity=4096,
            smoothing_iterations=10,
            taubin_lambda=0.5,
            taubin_mu=-0.53,
        )
        .prepare()
        .extract_from_sdf(state, sphere_sdf)
    )
    assert bool(taubin_mesh.successful)
    r_before = float(
        np.mean(
            np.linalg.norm(
                np.asarray(unsmoothed.vertices)[np.asarray(unsmoothed.vertex_valid)]
                - np.array([0.5, 0.5, 0.5]),
                axis=-1,
            )
        )
    )
    r_after = float(
        np.mean(
            np.linalg.norm(
                np.asarray(taubin_mesh.vertices)[np.asarray(taubin_mesh.vertex_valid)]
                - np.array([0.5, 0.5, 0.5]),
                axis=-1,
            )
        )
    )
    assert abs(r_after - r_before) / r_before < 0.03


@pytest.mark.strict_jax
def test_capacity_overflow_is_fail_closed() -> None:
    halo_plan, state = _make_surface_grid(grid_n=16, block_n=4)
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    center = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)[None, None, None, None, :]
    sphere_sdf = jnp.linalg.norm(xyz - center, axis=-1) - jnp.asarray(
        0.28, dtype=jnp.float64
    )

    for algo in ("marching-cubes", "dual-contouring"):
        tiny_ext = SparseIsosurfaceExtractionPlan(
            halo_plan,
            algorithm=algo,
            vertex_capacity=8,
            triangle_capacity=8,
        ).prepare()
        res = tiny_ext.extract_from_sdf(state, sphere_sdf)
        assert bool(res.vertex_overflow)
        assert bool(res.triangle_overflow)
        assert not bool(res.capacity_sufficient)
        assert not bool(res.successful)
        with pytest.raises(ValueError, match="overflowed"):
            res.to_triangle_mesh()


@pytest.mark.strict_jax
def test_diffuse_fluid_particles_spawn_three_regimes_and_overflow() -> None:
    plan = DiffuseFluidParticlePlan(
        8,
        foam_half_band=0.05,
        base_lifetime=1.0,
        buoyancy_factor=2.0,
        drag_factor=4.0,
        bubble_lifetime_decay=0.1,
        gravity=(0.0, -10.0, 0.0),
    )
    state0 = plan.initial_state(dtype=jnp.float64)
    # Compute Ihmsen potentials: first 3 particles energetic/turbulent, 4th quiescent
    f_pos = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    f_vel = jnp.asarray(
        [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    v_diff = jnp.asarray([15.0, 15.0, 15.0, 0.0], dtype=jnp.float64)
    curv = jnp.asarray([6.0, 6.0, 6.0, 0.0], dtype=jnp.float64)
    i_ta, i_wc, i_k, rates = plan.compute_spawn_potentials(f_vel, v_diff, curv)
    assert float(rates[0]) > 0.0 and float(rates[3]) == 0.0
    assert float(i_ta[0]) > 0.0 and float(i_wc[0]) > 0.0 and float(i_k[0]) > 0.0

    key = jax.random.key(42)
    state1 = jax.jit(
        lambda st, pos, vel, r, dt, k: plan.spawn(
            st, pos, vel, r, dt, k, fluid_radius=0.0
        )
    )(state0, f_pos, f_vel, rates, 0.1, key)
    assert int(jnp.sum(state1.active)) == 3
    assert not bool(state1.overflow)

    # Assign 3 active particles to distinct SDF regimes: [spray (+0.2), foam (0.0), bubble (-0.2)]
    u_fluid = jnp.zeros((8, 3), dtype=jnp.float64).at[1].set(jnp.asarray([3.0, 0.0, 0.0]))
    sdf = jnp.asarray([0.2, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    state2 = jax.jit(lambda st, uf, phi, dt: plan.step(st, uf, phi, dt))(
        state1, u_fluid, sdf, 0.1
    )

    assert int(state2.regimes[0]) == int(DiffuseParticleRegime.SPRAY)
    assert int(state2.regimes[1]) == int(DiffuseParticleRegime.FOAM)
    assert int(state2.regimes[2]) == int(DiffuseParticleRegime.BUBBLE)
    # Spray accelerated downward by gravity: v_y = -1.0
    assert float(state2.velocities[0, 1]) == pytest.approx(-1.0)
    # Foam tracks local fluid velocity: v_x = 3.0
    assert float(state2.velocities[1, 0]) == pytest.approx(3.0)
    # Bubble rises buoyantly opposite gravity (+2 * 10 * 0.1 = +2.0) and decays lifetime slower
    assert float(state2.velocities[2, 1]) == pytest.approx(2.0)
    assert float(state2.lifetimes[2]) > float(state2.lifetimes[0])

    # Trigger overflow when spawning more than remaining free slots
    many_pos = jnp.zeros((12, 3), dtype=jnp.float64)
    many_vel = jnp.ones((12, 3), dtype=jnp.float64)
    many_rates = jnp.full((12,), 100.0, dtype=jnp.float64)
    state_ov = plan.spawn(state2, many_pos, many_vel, many_rates, 0.1, jax.random.key(7))
    assert bool(state_ov.overflow)
    assert int(jnp.sum(state_ov.active)) == 8


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "algorithm",
    [
        pytest.param("marching-cubes", id="mc"),
        pytest.param("dual-contouring", id="dc"),
    ],
)
def test_zero_gradient_planar_crossing_single_block_drops_zero_triangles(
    algorithm: str,
) -> None:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(16, periodic=False),
            UniformCellAxisSpec(16, periodic=False),
            UniformCellAxisSpec(16, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (4, 4, 4),
        1,
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan, halo_width=1, default_boundary_mode="zero-gradient"
    )
    state = halo_plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0]], dtype=jnp.int32),
        boundary_mode="zero-gradient",
    )
    xyz = state.voxel_coordinates(dtype=jnp.float64)
    extractor = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm=algorithm,  # ty: ignore[invalid-argument-type]
        vertex_capacity=256,
        triangle_capacity=512,
        boundary_mode="zero-gradient",
    ).prepare()

    # Axis-aligned and diagonal planar zero-levels crossing the single active block
    planar_sdfs = (
        xyz[..., 0] - jnp.asarray(0.125, dtype=jnp.float64),
        xyz[..., 1] - jnp.asarray(0.125, dtype=jnp.float64),
        (xyz[..., 0] + xyz[..., 1] + xyz[..., 2]) - jnp.asarray(0.375, dtype=jnp.float64),
    )
    for sdf in planar_sdfs:
        extracted = extractor.extract_from_sdf(state, sdf)
        assert bool(extracted.successful)
        assert bool(extracted.capacity_sufficient)
        assert int(extracted.required_triangles) > 0
        assert int(extracted.triangle_count) == int(extracted.required_triangles)


@pytest.mark.strict_jax
def test_yu_turk_anisotropy_pairs_directed_unordered_same_set_and_periodic() -> None:
    rng = np.random.default_rng(99)
    raw = rng.uniform(-0.12, 0.12, size=(18, 3))
    # Flatten along Z so the cluster has clear anisotropy
    raw[:, 2] *= 0.25
    positions = jnp.asarray(0.5 + raw, dtype=jnp.float64)
    count = positions.shape[0]
    ids = jnp.arange(count, dtype=jnp.int64)

    plan = YuTurkAnisotropyPlan(
        0.12,
        support_factor=2.0,
        position_smoothing_lambda=0.75,
        minimum_neighbors=4,
    )
    dense_res = plan.evaluate(positions)

    # Unordered pairs: i < j
    u_left, u_right = np.triu_indices(count, k=1)
    u_rel = EdgeRelation(
        jnp.asarray(u_left, dtype=jnp.int32),
        jnp.asarray(u_right, dtype=jnp.int32),
        source_size=count,
        target_size=count,
    )
    u_pairs = ParticlePairRelation(
        u_rel,
        ids[u_left],
        ids[u_right],
        source_support_id="p",
        target_support_id="p",
        same_set=True,
        unordered=True,
    )
    u_geom = particle_pair_geometry(positions, u_pairs)
    u_res = plan.evaluate(positions, pairs=u_pairs, geometry=u_geom)

    # Directed pairs: all (i, j) including self pairs (i, i) to verify no double-counting
    d_left = np.repeat(np.arange(count, dtype=np.int32), count)
    d_right = np.tile(np.arange(count, dtype=np.int32), count)
    d_rel = EdgeRelation(
        jnp.asarray(d_left, dtype=jnp.int32),
        jnp.asarray(d_right, dtype=jnp.int32),
        source_size=count,
        target_size=count,
    )
    d_pairs = ParticlePairRelation(
        d_rel,
        ids[d_left],
        ids[d_right],
        source_support_id="p",
        target_support_id="p",
        same_set=True,
        unordered=False,
    )
    d_geom = particle_pair_geometry(positions, d_pairs)
    d_res = plan.evaluate(positions, pairs=d_pairs, geometry=d_geom)

    for res in (u_res, d_res):
        np.testing.assert_array_equal(
            np.asarray(res.neighbor_count), np.asarray(dense_res.neighbor_count)
        )
        np.testing.assert_allclose(
            res.smoothed_positions,
            dense_res.smoothed_positions,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            res.semi_axes, dense_res.semi_axes, rtol=1.0e-12, atol=1.0e-12
        )
        np.testing.assert_allclose(
            res.anisotropy_matrix, dense_res.anisotropy_matrix, rtol=1.0e-11, atol=1.0e-11
        )

    # Cross-set pairs (same_set=False) must be refused
    cross_pairs = ParticlePairRelation(
        d_rel,
        ids[d_left],
        ids[d_right],
        source_support_id="src",
        target_support_id="dst",
        same_set=False,
        unordered=False,
    )
    cross_geom = particle_pair_geometry(positions, cross_pairs)
    with pytest.raises(ValueError, match="same_set"):
        plan.evaluate(positions, pairs=cross_pairs, geometry=cross_geom)

    # Periodic minimum-image consistency: shifting cluster across x=0/1 seam must preserve
    # neighbor counts, semi-axes, and anisotropy tensors identically!
    box = ParticleBox(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True, True),
    )
    wrapped_positions = jnp.mod(
        positions + jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    for pairs_obj in (u_pairs, d_pairs):
        per_geom = particle_pair_geometry(wrapped_positions, pairs_obj, box=box)
        per_res = plan.evaluate(wrapped_positions, pairs=pairs_obj, geometry=per_geom)
        np.testing.assert_array_equal(
            np.asarray(per_res.neighbor_count), np.asarray(dense_res.neighbor_count)
        )
        np.testing.assert_allclose(
            per_res.semi_axes, dense_res.semi_axes, rtol=1.0e-12, atol=1.0e-12
        )
        np.testing.assert_allclose(
            per_res.anisotropy_matrix,
            dense_res.anisotropy_matrix,
            rtol=1.0e-11,
            atol=1.0e-11,
        )


@pytest.mark.strict_jax
def test_taubin_stability_condition_refuses_shrinking_parameters() -> None:
    halo_plan, _ = _make_surface_grid(grid_n=8, block_n=4)
    for bad_mu in (-0.5, -0.4):
        with pytest.raises(ValueError, match="taubin_mu"):
            SparseIsosurfaceExtractionPlan(
                halo_plan,
                smoothing_iterations=2,
                taubin_lambda=0.5,
                taubin_mu=bad_mu,
            )
    valid_plan = SparseIsosurfaceExtractionPlan(
        halo_plan,
        smoothing_iterations=2,
        taubin_lambda=0.5,
        taubin_mu=-0.53,
    )
    assert valid_plan.taubin_mu < -valid_plan.taubin_lambda
