#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX integration tests for sparse FLIP halo-multigrid flow and isosurface meshing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization import (
    ParticleSetPlan,
    PreparedTensorIndexSpace,
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.finite_volume._sparse_mac_flow import (
    SparseMultigridPoissonPlan,
)
from phydrax.discretization.flip._interface_geometry import extract_flip_isosurface
from phydrax.discretization.flip._sparse_transfer import (
    build_halo_sparse_topology,
    pack_flip_face_velocity_to_halo_blocks,
    project_sparse_flip_velocity,
    SparseFLIPParticleTransferPlan,
    unpack_halo_blocks_to_flip_face_velocity,
)
from phydrax.discretization.particle._surface_extraction import (
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
)
from phydrax.discretization.spatial._halo_sparse_blocks import (
    HaloSparseBlockTopologyPlan,
)
from phydrax.geometry.simplicial import TriangleMesh


pytestmark = pytest.mark.strict_jax


def _make_3d_index_space(
    grid_n: int, *, periodic: bool
) -> tuple[TensorGridPlan, PreparedTensorIndexSpace]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
        ),
        axis_names=("x", "y", "z"),
    )
    bounds = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    return grid_plan, grid_plan.prepare_index_space(bounds)


def _sphere_drop_particles(
    center: tuple[float, float, float],
    radius: float,
    spacing: float,
) -> np.ndarray:
    coords = np.arange(0.1, 0.9 + 1.0e-9, spacing, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)
    ctr = np.asarray(center, dtype=np.float64)
    dist = np.linalg.norm(pts - ctr[None, :], axis=-1)
    return pts[dist <= radius]


def test_sparse_flip_transfer_to_halo_multigrid_poisson_reduces_divergence() -> None:
    grid_n = 16
    block_n = 4
    _, index_space = _make_3d_index_space(grid_n, periodic=True)
    block_grid_n = grid_n // block_n
    total_blocks = block_grid_n**3

    # Seed particles across the full 3D periodic domain with a clearly divergent velocity field.
    coords_1d = np.linspace(0.06, 0.94, 8, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    positions = jnp.asarray(
        np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1),
        dtype=jnp.float64,
    )
    count = positions.shape[0]
    two_pi = jnp.asarray(2.0 * np.pi, dtype=jnp.float64)
    # Divergent velocity: div(u) = 2*pi*(cos(2*pi*x) + cos(2*pi*y) - 0.5*sin(2*pi*z)) != 0
    velocities = jnp.stack(
        (
            jnp.sin(two_pi * positions[:, 0]),
            jnp.sin(two_pi * positions[:, 1]),
            jnp.asarray(0.5, dtype=jnp.float64) * jnp.cos(two_pi * positions[:, 2]),
        ),
        axis=-1,
    )
    masses = jnp.full((count,), 1.0 / count, dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        masses,
        ambient_dimension=3,
    ).prepare()

    cell_topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        total_blocks,
        layout=index_space.cells(),
    )
    face_topo_plans = tuple(
        SparseBlockTopologyPlan(
            index_space,
            (block_n, block_n, block_n),
            total_blocks,
            layout=index_space.faces(axis),
        )
        for axis in index_space.axis_names
    )
    transfer = SparseFLIPParticleTransferPlan(
        index_space, cell_topo_plan, face_topo_plans
    ).prepare(particles)

    transfer_state = transfer.build(positions)
    assert bool(transfer_state.successful)
    p2g = transfer.particle_to_grid(
        transfer_state, velocities, jnp.asarray(1.0, dtype=jnp.float64)
    )
    assert bool(p2g.successful)

    # Promote sparse FLIP cell topology -> 27-neighbor halo topology (direct slot reuse path).
    halo_plan = HaloSparseBlockTopologyPlan(
        cell_topo_plan,
        halo_width=1,
        default_boundary_mode="periodic",
    )
    halo_state = build_halo_sparse_topology(transfer_state, halo_plan)
    assert bool(halo_state.successful)
    assert halo_state.neighbor_slots.shape == (total_blocks, 27)

    vel_blocks = pack_flip_face_velocity_to_halo_blocks(
        p2g.velocity, transfer_state, halo_state
    )
    assert vel_blocks.shape == (total_blocks, block_n, block_n, block_n, 3)

    poisson_plan = SparseMultigridPoissonPlan(
        halo_plan,
        boundary_mode="periodic",
        velocity_layout="mac-staggered",
        smoother="red-black-gauss-seidel",
        outer_solver="stationary-cycle",
        cycles=14,
        relative_tolerance=1.0e-7,
    )
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    density = jnp.asarray(1000.0, dtype=jnp.float64)
    proj = project_sparse_flip_velocity(vel_blocks, halo_state, poisson_plan, dt, density)

    assert bool(proj.successful)
    assert bool(proj.finite)
    assert proj.level_count >= 2
    assert float(proj.divergence_before_l2) > 1.0
    # Multigrid projection must drastically reduce physical MAC divergence (> 5 orders of magnitude).
    assert float(proj.divergence_after_l2) < 1.0e-5 * float(proj.divergence_before_l2)
    assert float(proj.divergence_after_linf) < 1.0e-4 * float(proj.divergence_before_linf)

    # Round-trip projected MAC velocities back to compact FLIP faces and G2P transfer.
    projected_faces = unpack_halo_blocks_to_flip_face_velocity(
        proj.projected_velocity,
        transfer_state,
        halo_state,
        fallback_face_velocity=p2g.velocity,
    )
    g2p = transfer.grid_to_particle(transfer_state, p2g.velocity, projected_faces)
    assert bool(g2p.successful)
    assert bool(jnp.all(jnp.isfinite(g2p.pic_velocity)))
    assert bool(jnp.all(jnp.isfinite(g2p.flip_increment)))
    assert float(jnp.max(jnp.abs(g2p.flip_increment))) > 1.0e-3

    # Also verify JIT execution with BOTH an unprepared SparseMultigridPoissonPlan
    # (executing prepare inside jax.jit with zero host sync) AND a pre-prepared solver.
    proj_jit_unprepared = jax.jit(
        lambda v, s: project_sparse_flip_velocity(v, s, poisson_plan, dt, density)
    )(vel_blocks, halo_state)
    assert bool(proj_jit_unprepared.successful)
    np.testing.assert_allclose(
        np.asarray(proj_jit_unprepared.projected_velocity),
        np.asarray(proj.projected_velocity),
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    prepared_poisson = poisson_plan.prepare(halo_state, dtype=jnp.float64)
    proj_jit = jax.jit(
        lambda v: project_sparse_flip_velocity(
            v, halo_state, prepared_poisson, dt, density
        )
    )(vel_blocks)
    np.testing.assert_allclose(
        np.asarray(proj_jit.projected_velocity),
        np.asarray(proj.projected_velocity),
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    alt_topo_plan = SparseBlockTopologyPlan(
        index_space,
        (2, 2, 2),
        (grid_n // 2) ** 3,
        layout=index_space.cells(),
    )
    alt_halo_plan = HaloSparseBlockTopologyPlan(
        alt_topo_plan, halo_width=1, default_boundary_mode="periodic"
    )
    alt_halo_state = build_halo_sparse_topology(transfer_state, alt_halo_plan)
    assert bool(alt_halo_state.successful)
    assert int(alt_halo_state.active_block_count) == (grid_n // 2) ** 3

    with pytest.raises(ValueError, match="strictly positive"):
        project_sparse_flip_velocity(
            vel_blocks,
            halo_state,
            poisson_plan,
            jnp.asarray(0.0, dtype=jnp.float64),
            density,
        )


def test_extract_flip_isosurface_sphere_drop_watertight_and_yu_turk() -> None:
    grid_n = 16
    block_n = 4
    _, index_space = _make_3d_index_space(grid_n, periodic=False)
    block_grid_n = grid_n // block_n
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        block_grid_n**3,
        layout=index_space.cells(),
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=1,
        default_boundary_mode="ambient",
    )

    center = (0.5, 0.5, 0.5)
    drop_radius = 0.20
    drop_pts = _sphere_drop_particles(center, drop_radius, spacing=0.055)
    assert drop_pts.shape[0] > 40
    # Append inactive outlier particles to verify active_mask gating excludes them completely.
    outliers = np.array([[0.05, 0.05, 0.05], [0.95, 0.95, 0.95]], dtype=np.float64)
    all_positions = jnp.asarray(np.vstack((drop_pts, outliers)), dtype=jnp.float64)
    active_mask = jnp.asarray(
        np.concatenate(
            (
                np.ones((drop_pts.shape[0],), dtype=np.bool_),
                np.zeros((outliers.shape[0],), dtype=np.bool_),
            )
        ),
        dtype=jnp.bool_,
    )

    extraction_plan = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="marching-cubes",
        filter_ops=("gaussian-smooth",),
        vertex_capacity=4096,
        triangle_capacity=8192,
        particle_radius=0.065,
        blend_smoothness=0.015,
        smoothing_iterations=2,
        boundary_mode="ambient",
    )

    # 1) Isotropic sphere-drop extraction via Marching Cubes -> watertight genus-0 TriangleMesh.
    iso_mesh = jax.jit(lambda p, m: extract_flip_isosurface(p, m, extraction_plan))(
        all_positions, active_mask
    )
    assert bool(iso_mesh.successful)
    assert bool(iso_mesh.finite)
    assert bool(iso_mesh.capacity_sufficient)
    assert int(iso_mesh.vertex_count) > 60
    assert int(iso_mesh.triangle_count) > 100

    tri_mesh = iso_mesh.to_triangle_mesh(source_id="flip-sphere-drop-isotropic")
    assert isinstance(tri_mesh, TriangleMesh)
    assert tri_mesh.topology.watertight
    assert tri_mesh.topology.euler_characteristic == 2

    verts = np.asarray(tri_mesh.vertices, dtype=np.float64)
    ctr = np.asarray(center, dtype=np.float64)
    radii = np.linalg.norm(verts - ctr[None, :], axis=-1)
    # Inactive outliers near (0.05, 0.05, 0.05) and (0.95, 0.95, 0.95) must produce zero geometry.
    assert float(np.max(radii)) < 0.36
    assert float(np.min(radii)) > 0.14
    np.testing.assert_allclose(np.mean(verts, axis=0), ctr, atol=0.03)

    # 2) Anisotropic Yu-Turk extraction under JIT.
    aniso_plan = YuTurkAnisotropyPlan(
        0.075,
        support_factor=2.0,
        position_smoothing_lambda=0.6,
        minimum_neighbors=6,
        k_min=0.35,
        k_max=1.6,
        maximum_anisotropy=3.0,
    )
    aniso_mesh = jax.jit(
        lambda p, m: extract_flip_isosurface(
            p, m, extraction_plan, anisotropy_plan=aniso_plan
        )
    )(all_positions, active_mask)
    assert bool(aniso_mesh.successful)
    assert bool(aniso_mesh.finite)
    assert bool(aniso_mesh.capacity_sufficient)
    assert int(aniso_mesh.vertex_count) > 40
    assert int(aniso_mesh.triangle_count) > 80
    aniso_tri = aniso_mesh.to_triangle_mesh(source_id="flip-sphere-drop-yu-turk")
    assert isinstance(aniso_tri, TriangleMesh)
    assert aniso_tri.topology.watertight

    # 3) Dual Contouring algorithm mode + empty active_mask edge case.
    dc_plan = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="dual-contouring",
        vertex_capacity=2048,
        triangle_capacity=4096,
        particle_radius=0.065,
        blend_smoothness=0.015,
        boundary_mode="ambient",
    )
    dc_mesh = extract_flip_isosurface(all_positions, active_mask, dc_plan)
    assert bool(dc_mesh.successful)
    assert int(dc_mesh.triangle_count) > 60

    empty_mesh = extract_flip_isosurface(
        all_positions,
        jnp.zeros_like(active_mask),
        extraction_plan,
    )
    assert bool(empty_mesh.successful)
    assert int(empty_mesh.vertex_count) == 0
    assert int(empty_mesh.triangle_count) == 0
