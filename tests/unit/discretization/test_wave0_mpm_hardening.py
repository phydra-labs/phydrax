#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.solid_mechanics import MuIMPMConstitutivePlan
from phydrax.discretization.mpm import (
    BlockSparseMPMNodalStoragePlan,
    BlockSparseMPMStorageState,
    SparseBoxBoundaryPlan,
)
from phydrax.discretization.splatting import (
    cpdi2_cell_geometry,
    CPDI2AssignmentInput,
    CPDI2SplatAssignment,
)
from phydrax.rheology import MuILaw, MuIParameters


pytestmark = pytest.mark.strict_jax


# ---------------------------------------------------------------------------
# 1. Non-parallelogram CPDI2 (2D Q4 & 3D H8), corner advection, and inversion
# ---------------------------------------------------------------------------


def _periodic_grid_and_splat(
    dimension: int,
    cells_per_axis: int,
    reference_corners: Array,
    *,
    maximum_extent_cells: float = 2.0,
) -> tuple[
    phx.discretization.PreparedTensorGrid,
    phx.discretization.PreparedParticleGridSplat,
    CPDI2SplatAssignment,
]:
    grid = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(
                cells_per_axis, periodic=True, endpoint=False
            )
            for _ in range(dimension)
        ),
        axis_names=tuple("xyz"[:dimension]),
    ).prepare(
        jnp.stack(
            (
                jnp.zeros((dimension,), dtype=jnp.float64),
                jnp.ones((dimension,), dtype=jnp.float64),
            )
        )
    )
    particle_count = reference_corners.shape[0]
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(particle_count, dtype=jnp.int32),
        jnp.full((particle_count,), 0.01, dtype=jnp.float64),
        ambient_dimension=dimension,
    ).prepare()
    assignment = CPDI2SplatAssignment(
        reference_corners, maximum_extent_cells=maximum_extent_cells
    )
    splat = phx.discretization.ParticleGridSplatPlan(grid, assignment=assignment).prepare(
        particles
    )
    return grid, splat, assignment


def test_cpdi2_2d_distorted_trapezoid_exact_moments_and_linear_reproduction() -> None:
    # Trapezoid with vertices (0, 0), (2, 0), (1, 1), (0, 1) scaled by 0.05 and shifted.
    # Lexicographic sign order: (-1,-1), (-1,+1), (+1,-1), (+1,+1).
    origin = jnp.asarray([0.31, 0.37], dtype=jnp.float64)
    scale = 0.05
    unit_trapezoid = jnp.asarray(
        [[0.0, 0.0], [0.0, 1.0], [2.0, 0.0], [1.0, 1.0]], dtype=jnp.float64
    )
    # Also include a general asymmetric non-parallelogram convex quadrilateral.
    general_quad = jnp.asarray(
        [[-0.9, -0.7], [-0.5, 1.2], [1.3, -0.4], [0.6, 0.9]], dtype=jnp.float64
    )
    corners = jnp.stack(
        (
            origin[None, :] + scale * unit_trapezoid,
            (origin + jnp.asarray([0.25, 0.18], dtype=jnp.float64))[None, :]
            + 0.03 * general_quad,
        )
    )

    geometry = cpdi2_cell_geometry(corners)
    assert bool(jnp.all(geometry.admissible))
    assert bool(jnp.all(geometry.positive_volume))
    assert bool(jnp.all(geometry.positive_jacobian))

    # Exact analytical values for the trapezoid: area = 1.5 * s^2, weights = (5/18, 2/9, 5/18, 2/9),
    # centroid = origin + s * (7/9, 4/9).
    np.testing.assert_allclose(geometry.volume[0], 1.5 * scale**2, rtol=1e-13)
    np.testing.assert_allclose(
        geometry.corner_weights[0],
        np.asarray([5.0 / 18.0, 2.0 / 9.0, 5.0 / 18.0, 2.0 / 9.0]),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        geometry.centroid[0],
        np.asarray(origin) + scale * np.asarray([7.0 / 9.0, 4.0 / 9.0]),
        rtol=1e-13,
    )
    # Corner weights differ materially from parallelogram 1/4 weights.
    assert float(jnp.max(jnp.abs(geometry.corner_weights - 0.25))) > 0.02

    # Build full splat state at the exact domain centroids.
    ref_signs = jnp.asarray(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=jnp.float64
    )
    reference = jnp.broadcast_to(0.025 * ref_signs, (2, 4, 2))
    grid, splat, _ = _periodic_grid_and_splat(2, 16, reference, maximum_extent_cells=2.5)
    position = geometry.centroid
    deformation = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2))
    assignment_input = CPDI2AssignmentInput(corners, position, deformation)
    state = splat.build(position, assignment_input=assignment_input)

    assert bool(state.successful)
    np.testing.assert_allclose(state.partition_sums, 1.0, atol=1e-13)
    np.testing.assert_allclose(state.gradient_sums, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.first_moments, 0.0, atol=1e-13)
    assert bool(jnp.all(jnp.linalg.det(state.second_moments) > 0.0))

    # Linear field reproduction: f(x) = a + A x.
    coords_x, coords_y = grid.layout_at(grid.location((0, 0))).coordinates_by_axis
    mesh_x, mesh_y = jnp.meshgrid(coords_x, coords_y, indexing="ij")
    grid_coords = jnp.stack((mesh_x, mesh_y), axis=-1).reshape((-1, 2))
    a_vec = jnp.asarray([1.25, -0.75], dtype=jnp.float64)
    a_mat = jnp.asarray([[2.3, -1.1], [0.7, 3.4]], dtype=jnp.float64)
    nodal_field = a_vec[None, :] + grid_coords @ a_mat.T

    gathered_nodes = nodal_field[state.stencil.indices]
    weights = jnp.where(state.stencil.valid, state.stencil.weights, 0.0)
    gradients = jnp.where(state.stencil.valid[..., None], state.weight_gradients, 0.0)
    reproduced_value = jnp.sum(weights[..., None] * gathered_nodes, axis=1)
    reproduced_grad = jnp.einsum("pri,prj->pij", gathered_nodes, gradients)

    expected_value = a_vec[None, :] + position @ a_mat.T
    expected_grad = jnp.broadcast_to(a_mat, (2, 2, 2))
    np.testing.assert_allclose(reproduced_value, expected_value, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reproduced_grad, expected_grad, rtol=1e-12, atol=1e-12)


def test_cpdi2_3d_distorted_twisted_hexahedron_exact_reproduction() -> None:
    # Build a genuinely non-parallelepiped 3D frustum with twisted non-planar faces.
    signs = jnp.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    center0 = jnp.asarray([0.42, 0.48, 0.51], dtype=jnp.float64)
    half = 0.04
    # Taper top (z=+1) and twist top face slightly so faces are warped (non-planar).
    taper = jnp.where(signs[:, 2:3] > 0.0, 0.65, 1.15)
    base_offsets = (
        half * signs * jnp.concatenate((taper, taper, jnp.ones((8, 1))), axis=-1)
    )
    twist = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.004, -0.003, 0.002],
            [0.0, 0.0, 0.003],
            [-0.005, 0.002, -0.001],
            [0.002, 0.001, 0.0],
            [0.003, 0.004, 0.002],
            [-0.002, -0.001, -0.002],
            [-0.004, -0.002, 0.004],
        ],
        dtype=jnp.float64,
    )
    distorted_hex = (center0[None, :] + base_offsets + twist)[None, :, :]
    geometry = cpdi2_cell_geometry(distorted_hex)
    assert bool(geometry.admissible[0])
    assert bool(geometry.positive_volume[0])
    assert bool(geometry.positive_jacobian[0])
    # Non-parallelepiped corner weights must differ from 1/8 = 0.125.
    assert float(jnp.max(jnp.abs(geometry.corner_weights - 0.125))) > 0.01

    reference = (half * signs)[None, :, :]
    grid, splat, _ = _periodic_grid_and_splat(3, 10, reference, maximum_extent_cells=2.5)
    position = geometry.centroid
    assignment_input = CPDI2AssignmentInput(
        distorted_hex, position, jnp.eye(3, dtype=jnp.float64)[None, :, :]
    )
    state = splat.build(position, assignment_input=assignment_input)
    assert bool(state.successful)
    np.testing.assert_allclose(state.partition_sums, 1.0, atol=1e-13)
    np.testing.assert_allclose(state.gradient_sums, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.first_moments, 0.0, atol=1e-13)
    assert bool(jnp.all(jnp.linalg.det(state.second_moments) > 0.0))

    # Linear field reproduction in 3D.
    axes = grid.layout_at(grid.location((0, 0, 0))).coordinates_by_axis
    mesh = jnp.meshgrid(*axes, indexing="ij")
    grid_coords = jnp.stack(mesh, axis=-1).reshape((-1, 3))
    a_vec = jnp.asarray([0.5, -1.2, 0.9], dtype=jnp.float64)
    a_mat = jnp.asarray(
        [[1.4, -0.5, 0.3], [0.2, 2.1, -0.8], [-0.6, 0.4, 1.7]], dtype=jnp.float64
    )
    nodal_field = a_vec[None, :] + grid_coords @ a_mat.T
    gathered = nodal_field[state.stencil.indices]
    weights = jnp.where(state.stencil.valid, state.stencil.weights, 0.0)
    gradients = jnp.where(state.stencil.valid[..., None], state.weight_gradients, 0.0)
    reproduced_value = jnp.sum(weights[..., None] * gathered, axis=1)
    reproduced_grad = jnp.einsum("pri,prj->pij", gathered, gradients)

    np.testing.assert_allclose(
        reproduced_value, a_vec[None, :] + position @ a_mat.T, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(reproduced_grad, a_mat[None, :, :], rtol=1e-12, atol=1e-12)


def test_cpdi2_corner_advection_nonaffine_and_affine_fields() -> None:
    signs = jnp.asarray(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=jnp.float64
    )
    reference = jnp.broadcast_to(0.03 * signs, (2, 4, 2))
    grid, splat, assignment = _periodic_grid_and_splat(2, 16, reference)
    position = jnp.asarray([[0.35, 0.35], [0.55, 0.45]], dtype=jnp.float64)
    initial_f = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2))
    initial_input = assignment.update_input(position, initial_f, None)

    coords_x, coords_y = grid.layout_at(grid.location((0, 0))).coordinates_by_axis
    mesh_x, mesh_y = jnp.meshgrid(coords_x, coords_y, indexing="ij")
    grid_coords = jnp.stack((mesh_x, mesh_y), axis=-1)

    # 1. Affine velocity v(x) = v0 + L x -> corners and F track exact affine motion.
    v0 = jnp.asarray([0.2, -0.15], dtype=jnp.float64)
    grad_v = jnp.asarray([[0.4, 0.3], [-0.2, 0.5]], dtype=jnp.float64)
    affine_grid_vel = v0[None, None, :] + jnp.einsum("ij,xyj->xyi", grad_v, grid_coords)
    dt = 0.05
    advected_affine = eqx.filter_jit(assignment.advect_corners)(
        initial_input, affine_grid_vel, dt, splat
    )
    expected_corners = initial_input.corners + dt * (
        v0[None, None, :] + jnp.einsum("ij,pcj->pci", grad_v, initial_input.corners)
    )
    np.testing.assert_allclose(
        advected_affine.corners, expected_corners, rtol=1e-12, atol=1e-12
    )
    expected_f = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64) + dt * grad_v, (2, 2, 2))
    np.testing.assert_allclose(
        advected_affine.deformation_gradient, expected_f, rtol=1e-12, atol=1e-12
    )

    # 2. Non-affine quadratic velocity v(x, y) = (0.8 * x * y, 0.4 * x^2) distorts square into
    # a genuine non-parallelogram quad whose center equals the exact volume-weighted centroid.
    nonaffine_grid_vel = jnp.stack(
        (0.8 * mesh_x * mesh_y, 0.4 * mesh_x * mesh_x), axis=-1
    )
    advected_nonaffine = assignment.advect_corners(
        initial_input, nonaffine_grid_vel, 0.25, splat
    )
    # Check non-parallelogram distortion: opposite edges are no longer equal.
    edge_bottom = (
        advected_nonaffine.corners[:, 2, :] - advected_nonaffine.corners[:, 0, :]
    )
    edge_top = advected_nonaffine.corners[:, 3, :] - advected_nonaffine.corners[:, 1, :]
    assert float(jnp.max(jnp.abs(edge_bottom - edge_top))) > 1e-4

    geom = assignment.cell_geometry(advected_nonaffine.corners)
    assert bool(jnp.all(geom.admissible))
    np.testing.assert_allclose(advected_nonaffine.center, geom.centroid, rtol=1e-13)
    state = splat.build(advected_nonaffine.center, assignment_input=advected_nonaffine)
    assert bool(state.successful)
    np.testing.assert_allclose(state.partition_sums, 1.0, atol=1e-13)
    np.testing.assert_allclose(state.first_moments, 0.0, atol=1e-12)


def test_cpdi2_inverted_cell_admissibility_refusal() -> None:
    signs = jnp.asarray(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=jnp.float64
    )
    reference = (0.03 * signs)[None, :, :]
    _, splat, assignment = _periodic_grid_and_splat(2, 16, reference)
    center = jnp.asarray([[0.4, 0.4]], dtype=jnp.float64)
    identity = jnp.eye(2, dtype=jnp.float64)[None, :, :]

    # Case 1: Reflected / negative-volume quad.
    flipped = center[:, None, :] + 0.03 * jnp.asarray(
        [[[1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, 1.0]]], dtype=jnp.float64
    )
    geom_flipped = assignment.cell_geometry(flipped)
    assert not bool(geom_flipped.positive_volume[0])
    assert not bool(geom_flipped.admissible[0])
    assert not bool(assignment.admissible_cells(flipped)[0])
    assert not bool(
        splat.build(
            center, assignment_input=CPDI2AssignmentInput(flipped, center, identity)
        ).successful
    )

    # Case 2: Non-convex dart/arrowhead quad (positive total area AND positive center det(J),
    # but reflex corner has det(J) < 0 so the bilinear map folds over itself!).
    dart = center[:, None, :] + 0.04 * jnp.asarray(
        [[[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [-0.4, -0.4]]], dtype=jnp.float64
    )
    geom_dart = assignment.cell_geometry(dart)
    assert bool(geom_dart.positive_volume[0])
    assert not bool(geom_dart.positive_jacobian[0])
    assert not bool(geom_dart.admissible[0])
    assert not bool(
        splat.build(
            center, assignment_input=CPDI2AssignmentInput(dart, center, identity)
        ).successful
    )

    # Case 3: Bowtie (crossed-edge) quad.
    bowtie = center[:, None, :] + 0.03 * jnp.asarray(
        [[[-1.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]]], dtype=jnp.float64
    )
    assert not bool(assignment.admissible_cells(bowtie)[0])
    assert not bool(
        splat.build(
            center, assignment_input=CPDI2AssignmentInput(bowtie, center, identity)
        ).successful
    )

    # Case 4: Inverted 3D hexahedron (swapped z planes -> negative volume & Jacobian).
    signs3 = jnp.asarray(
        [
            [-1.0, -1.0, 1.0],
            [-1.0, -1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
        ],
        dtype=jnp.float64,
    )
    geom3 = cpdi2_cell_geometry((0.5 + 0.03 * signs3)[None, :, :])
    assert not bool(geom3.positive_volume[0])
    assert not bool(geom3.positive_jacobian[0])
    assert not bool(geom3.admissible[0])


# ---------------------------------------------------------------------------
# 2. Base-block {0,1}^d sparse storage, cached mapped_stencil, page table, box BC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [2, 3])
def test_base_block_sparse_storage_exact_parity_against_dense_mpm(
    dimension: int,
) -> None:
    cells = 12 if dimension == 2 else 8
    block_shape = (4,) * dimension
    bounds = jnp.stack(
        (
            jnp.zeros((dimension,), dtype=jnp.float64),
            jnp.ones((dimension,), dtype=jnp.float64),
        )
    )
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(cells, periodic=True, endpoint=False)
            for _ in range(dimension)
        ),
        axis_names=tuple("xyz"[:dimension]),
    )
    grid = grid_plan.prepare(bounds)
    index_space = grid_plan.prepare_index_space(bounds)

    # Include particles straddling periodic seam (near 0.99 / 0.01) AND block boundaries.
    if dimension == 2:
        position = jnp.asarray(
            [[0.02, 0.98], [0.24, 0.26], [0.51, 0.49], [0.97, 0.03]],
            dtype=jnp.float64,
        )
        velocity = jnp.asarray(
            [[0.08, -0.05], [-0.04, 0.07], [0.03, 0.06], [-0.07, -0.04]],
            dtype=jnp.float64,
        )
    else:
        position = jnp.asarray(
            [
                [0.02, 0.98, 0.48],
                [0.49, 0.51, 0.50],
                [0.97, 0.03, 0.96],
            ],
            dtype=jnp.float64,
        )
        velocity = jnp.asarray(
            [[0.05, -0.03, 0.02], [-0.02, 0.04, -0.01], [0.03, 0.02, -0.04]],
            dtype=jnp.float64,
        )
    count = position.shape[0]
    volume = jnp.full((count,), 0.005, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32), volume, ambient_dimension=dimension
    ).prepare()
    splat_dense = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    splat_sparse = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    total_blocks = int(np.prod([cells // 4] * dimension))
    storage = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space,
            block_shape,
            total_blocks,
            layout=index_space.vertices(),
        )
    )
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(dimension)
    domain = phx.discretization.MPMParticleDomainPlan(
        bounds, periodic=(True,) * dimension, support_margin=0.0
    )
    arguments = phx.equations.MaterialPointArguments(
        phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(2.0, 8.0)
    )
    dense_dyn = phx.discretization.PreparedMPMDynamics(
        particles,
        splat_dense,
        phx.discretization.ExplicitMPMMethodPlan(),
        material,
        domain,
    )
    sparse_dyn = phx.discretization.PreparedMPMDynamics(
        particles,
        splat_sparse,
        phx.discretization.ExplicitMPMMethodPlan(),
        material,
        domain,
        nodal_storage=storage,
    )
    dense_state = dense_dyn.initialize_state(position, velocity, volume, arguments)
    sparse_state = sparse_dyn.initialize_state(position, velocity, volume, arguments)

    for _ in range(3):
        dense_step = dense_dyn.step_detailed(dense_state, 0.002, arguments)
        sparse_step = sparse_dyn.step_detailed(sparse_state, 0.002, arguments)
        assert bool(dense_step.successful)
        assert bool(sparse_step.successful)
        dense_state = dense_step.accepted_state
        sparse_state = sparse_step.accepted_state

    np.testing.assert_allclose(
        sparse_state.particles.position,
        dense_state.particles.position,
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        sparse_state.particles.velocity,
        dense_state.particles.velocity,
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        sparse_state.particles.deformation_gradient,
        dense_state.particles.deformation_gradient,
        rtol=1e-13,
        atol=1e-14,
    )
    # Canonical sorted order of active block keys.
    assert sparse_state.storage_state is not None
    active_keys = np.asarray(
        sparse_state.storage_state.groups.group_keys[
            sparse_state.storage_state.groups.group_active
        ]
    )
    assert np.all(np.diff(active_keys) > 0)


def test_cached_mapped_stencil_parity_and_reuse() -> None:
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(16, periodic=True, endpoint=False)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    index_space = grid_plan.prepare_index_space(bounds)
    position = jnp.asarray(
        [[0.02, 0.98], [0.21, 0.24], [0.52, 0.49], [0.77, 0.76]], dtype=jnp.float64
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32),
        jnp.ones((4,), dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    routes = splat.build(position)
    storage = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4), 16, layout=index_space.vertices()
        )
    )
    built = storage.build_state(routes)
    assert isinstance(built, BlockSparseMPMStorageState)
    assert bool(built.topology.evidence.successful)

    # Bound-method eqx.filter_jit(storage.build_state) must trace without host sync.
    built_jit = eqx.filter_jit(storage.build_state)(routes)
    assert bool(built_jit.topology.evidence.successful)
    np.testing.assert_array_equal(
        built_jit.mapped_stencil.indices, built.mapped_stencil.indices
    )

    # Cached mapped_stencil must match direct topology lookup bit-for-bit.
    direct = storage.mapped_stencil(routes, built.topology)
    np.testing.assert_array_equal(built.mapped_stencil.indices, direct.indices)
    np.testing.assert_array_equal(built.mapped_stencil.valid, direct.valid)
    np.testing.assert_array_equal(built.mapped_stencil.support, direct.support)

    # Reuse cached mapped_stencil in deposit_content, scatter_route_payload, and mapped_routes.
    mass = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    payload = jnp.ones(routes.stencil.indices.shape + (2,), dtype=jnp.float64)
    dep_cached = storage.deposit_content(splat, routes, built, mass)
    dep_direct = storage.deposit_content(splat, routes, built.topology, mass)
    np.testing.assert_array_equal(dep_cached.content, dep_direct.content)

    scat_cached = storage.scatter_route_payload(splat, routes, built, payload)
    scat_direct = storage.scatter_route_payload(splat, routes, built.topology, payload)
    np.testing.assert_array_equal(scat_cached.values, scat_direct.values)

    mapped_cached = storage.mapped_routes(routes, built)
    mapped_direct = storage.mapped_routes(routes, built.topology)
    np.testing.assert_array_equal(
        mapped_cached.stencil.indices, mapped_direct.stencil.indices
    )


def test_vectorized_page_table_insert_lookup_duplicates_and_overflow() -> None:
    plan = phx.discretization.MPMPageTablePlan(16, maximum_probes=8)

    # 1. Colliding keys + duplicate keys (last-write-wins) + negative key under jit.
    keys = jnp.asarray([5, 21, 37, 5, 7, -11, 21], dtype=jnp.int64)
    values = jnp.asarray([50, 210, 370, 55, 70, 111, 212], dtype=jnp.int32)
    jit_insert = eqx.filter_jit(plan.insert)
    jit_lookup = eqx.filter_jit(plan.lookup)

    table, inserted = jit_insert(plan.empty(), keys, values)
    assert bool(jnp.all(inserted))
    assert not bool(table.overflow)
    # Unique keys: {5, 21, 37, 7, -11} -> 5 occupied slots.
    assert int(table.count) == 5

    query_keys = jnp.asarray([5, 21, 37, 7, -11, 999], dtype=jnp.int64)
    found_vals, found_mask = jit_lookup(table, query_keys)
    np.testing.assert_array_equal(found_mask, [True, True, True, True, True, False])
    np.testing.assert_array_equal(found_vals, [55, 212, 370, 70, 111, -1])

    # 2. Incremental insertion updating an existing key + adding new keys.
    table2, inserted2 = jit_insert(
        table,
        jnp.asarray([37, 100, 116], dtype=jnp.int64),
        jnp.asarray([379, 1000, 1160], dtype=jnp.int32),
    )
    assert bool(jnp.all(inserted2))
    assert not bool(table2.overflow)
    assert int(table2.count) == 7
    vals2, mask2 = jit_lookup(table2, jnp.asarray([37, 100, 116, 5], dtype=jnp.int64))
    np.testing.assert_array_equal(mask2, [True, True, True, True])
    np.testing.assert_array_equal(vals2, [379, 1000, 1160, 55])

    # 3. Deterministic results across repeated runs.
    table_repeat, inserted_repeat = plan.insert(plan.empty(), keys, values)
    np.testing.assert_array_equal(table_repeat.keys, table.keys)
    np.testing.assert_array_equal(table_repeat.values, table.values)
    np.testing.assert_array_equal(inserted_repeat, inserted)

    # 4. Capacity & probe-limit overflow detection.
    small = phx.discretization.MPMPageTablePlan(4, maximum_probes=4)
    full_table, ins_full = small.insert(
        small.empty(),
        jnp.asarray([0, 4, 8, 12, 16], dtype=jnp.int64),
        jnp.asarray([10, 20, 30, 40, 50], dtype=jnp.int32),
    )
    assert bool(full_table.overflow)
    assert int(full_table.count) == 4
    np.testing.assert_array_equal(ins_full, [True, True, True, True, False])
    # Updating an existing key on a full table succeeds while preserving sticky overflow.
    updated_full, ins_existing = small.insert(
        full_table, jnp.asarray([8], dtype=jnp.int64), jnp.asarray([88], dtype=jnp.int32)
    )
    assert bool(ins_existing[0])
    assert bool(updated_full.overflow)
    looked_val, looked_found = small.lookup(
        updated_full, jnp.asarray([8], dtype=jnp.int64)
    )
    assert bool(looked_found[0])
    assert int(looked_val[0]) == 88

    # 5. Empty batch preserves state.
    same_table, empty_ins = plan.insert(
        table, jnp.zeros((0,), dtype=jnp.int64), jnp.zeros((0,), dtype=jnp.int32)
    )
    assert empty_ins.shape == (0,)
    np.testing.assert_array_equal(same_table.keys, table.keys)


@pytest.mark.parametrize("multifield", [False, True])
def test_sparse_box_boundary_plan_parity_single_and_multifield(
    multifield: bool,
) -> None:
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(12, periodic=False, endpoint=True)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    grid = grid_plan.prepare(bounds)
    index_space = grid_plan.prepare_index_space(bounds)
    dx = 1.0 / 11.0
    margin = 1.5 * dx
    domain_bounds = jnp.asarray(
        [[margin, margin], [1.0 - margin, 1.0 - margin]], dtype=jnp.float64
    )
    # Place particles near lower-y floor and right-x wall so box BCs actively constrain nodes.
    position = jnp.asarray(
        [
            [0.25, margin + 0.01],
            [0.35, margin + 0.02],
            [1.0 - margin - 0.01, 0.45],
            [1.0 - margin - 0.02, 0.55],
        ],
        dtype=jnp.float64,
    )
    velocity = jnp.asarray(
        [[0.15, -0.35], [0.10, -0.25], [0.30, 0.12], [0.25, -0.08]],
        dtype=jnp.float64,
    )
    volume = jnp.full((4,), 0.01, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32), volume, ambient_dimension=2
    ).prepare()
    splat_dense = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    splat_sparse = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    storage = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4), 9, layout=index_space.vertices()
        )
    )
    # Enforce stick on lower-y (floor), slip on lower-x and upper-x, free on upper-y,
    # with cushion tolerance = 2 * dx so boundary nodes carry real mass.
    sparse_box = SparseBoxBoundaryPlan(
        [0.0, 0.0],
        [1.0, 1.0],
        lower_faces=("slip", "stick"),
        upper_faces=("slip", "free"),
        lower_values=[[0.0, 0.0], [0.02, 0.0]],
        upper_values=0.0,
        tolerance=2.0 * dx + 1.0e-12,
    )
    axes = grid.layout_at(grid.location((0, 0))).coordinates_by_axis
    mesh_x, mesh_y = jnp.meshgrid(*axes, indexing="ij")
    dense_coords = jnp.stack((mesh_x, mesh_y), axis=-1)
    dense_box = sparse_box.to_dense_plan(dense_coords)

    slots = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    fields = (
        phx.discretization.MPMNodalFieldPlan(
            ("bottom", "right"),
            slots,
            contact_plan=phx.discretization.KWayMPMContactPlan(
                2,
                friction=phx.discretization.SharpCoulombMPMFrictionPlan(0.2),
                maximum_steps=40,
                tolerance=1.0e-8,
            ),
        )
        if multifield
        else None
    )
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)
    domain = phx.discretization.MPMParticleDomainPlan(
        domain_bounds, periodic=(False, False), support_margin=margin
    )
    arguments = phx.equations.MaterialPointArguments(
        phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(2.0, 8.0)
    )

    dense_dyn = phx.discretization.PreparedMPMDynamics(
        particles,
        splat_dense,
        phx.discretization.ExplicitMPMMethodPlan(),
        material,
        domain,
        boundary=dense_box,
        nodal_fields=fields,
    )
    sparse_dyn = phx.discretization.PreparedMPMDynamics(
        particles,
        splat_sparse,
        phx.discretization.ExplicitMPMMethodPlan(),
        material,
        domain,
        sparse_boundary=sparse_box,
        nodal_fields=fields,
        nodal_storage=storage,
    )
    with pytest.raises(ValueError, match="either boundary or sparse_boundary"):
        phx.discretization.PreparedMPMDynamics(
            particles,
            splat_dense,
            phx.discretization.ExplicitMPMMethodPlan(),
            material,
            domain,
            boundary=dense_box,
            sparse_boundary=sparse_box,
        )
    field_slots = slots if multifield else None
    s_dense = dense_dyn.initialize_state(
        position,
        velocity,
        volume,
        arguments,
        velocity_field_slots=field_slots,
        body_ids=field_slots,
    )
    s_sparse = sparse_dyn.initialize_state(
        position,
        velocity,
        volume,
        arguments,
        velocity_field_slots=field_slots,
        body_ids=field_slots,
    )

    # Confirm virtual target allocates zero dense grid workspace!
    assert dict(splat_sparse.preparation.resource_counts)["scalar_workspace_bytes"] == 0

    for _ in range(2):
        r_dense = dense_dyn.step_detailed(s_dense, 0.002, arguments)
        r_sparse = sparse_dyn.step_detailed(s_sparse, 0.002, arguments)
        assert bool(r_dense.successful)
        assert bool(r_sparse.successful)
        # Boundary work must be nonzero (boundary constraints actively modified velocities).
        assert abs(float(r_sparse.diagnostics.energy.boundary_work)) > 1e-6
        np.testing.assert_allclose(
            r_sparse.diagnostics.energy.boundary_work,
            r_dense.diagnostics.energy.boundary_work,
            rtol=1e-12,
            atol=1e-13,
        )
        s_dense = r_dense.accepted_state
        s_sparse = r_sparse.accepted_state

    np.testing.assert_allclose(
        s_sparse.particles.position, s_dense.particles.position, rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(
        s_sparse.particles.velocity, s_dense.particles.velocity, rtol=1e-12, atol=1e-13
    )


# ---------------------------------------------------------------------------
# 3. Citardauq MuIMPMConstitutivePlan & Barker-Gray (2017) regularized branch
# ---------------------------------------------------------------------------


def _mui_deformation(shear: float, volume: float = -0.03) -> Array:
    return jnp.diag(
        jnp.exp(
            jnp.asarray(
                [volume / 3.0 + shear, volume / 3.0 - shear, volume / 3.0],
                dtype=jnp.float64,
            )
        )
    )


@pytest.mark.parametrize(
    "shear,step",
    [
        (0.08, 0.01),  # standard flow
        (
            0.0171000001,
            0.01,
        ),  # tiny excess just above static cone (p=90, p*mu_s=34.2, 2G*shear=34.2000002)
        (
            0.0288,
            1.0e-7,
        ),  # t_tr == p * mu_2 and tiny alpha (tests cancellation-free discriminant!)
        (2.5, 0.01),  # huge shear rate (I >> I_0, t -> p * mu_2)
        (0.08, 1.0e-9),  # tiny time step (huge shear rate)
        (0.08, 1.0e4),  # huge time step (tiny shear rate, t -> p * mu_s)
    ],
)
def test_citardauq_mu_i_exact_eq_3_15_and_edge_regimes(shear: float, step: float) -> None:
    material = MuIMPMConstitutivePlan(1000.0, 3000.0, regularization="jop")
    params = MuIParameters(0.38, 0.64, 0.28, 0.001, 2500.0)
    f = _mui_deformation(shear, -0.03)
    state = material.initialize_state((), jnp.float64)
    res = material.evaluate(f, state, 1500.0, params, 0.0, step)

    assert bool(res.successful)
    assert int(res.branch_code) == 1
    tau = np.asarray(res.first_piola @ f.T)
    pressure = 90.0
    trial_t = 2000.0 * shear
    alpha = (
        0.28
        / (0.001 * np.sqrt(2500.0))
        * 1000.0
        * step
        * np.sqrt(pressure / np.linalg.det(np.asarray(f)))
    )
    b = 0.64 * pressure + trial_t + alpha
    h = 0.64 * pressure * trial_t + 0.38 * pressure * alpha
    disc = (
        (trial_t - 0.64 * pressure) ** 2
        + alpha**2
        + 2.0 * alpha * ((trial_t - 0.38 * pressure) + pressure * (0.64 - 0.38))
    )
    expected_t = 2.0 * h / (b + np.sqrt(disc))
    expected_tau = np.diag([expected_t - pressure, -expected_t - pressure, -pressure])
    np.testing.assert_allclose(tau, expected_tau, rtol=1e-13, atol=1e-13)

    # Exact consistency: t_tr - G * dt * r == t == p * mu(I).
    rate = float(res.diagnostics["plastic_shear_rate"])
    assert rate > 0.0
    inertial = float(res.diagnostics["inertial_number"])
    mu_val = 0.38 + (0.64 - 0.38) * inertial / (0.28 + inertial)
    np.testing.assert_allclose(expected_t, pressure * mu_val, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        trial_t - 1000.0 * step * rate, expected_t, rtol=1e-12, atol=1e-12
    )
    assert abs(float(res.diagnostics["yield_residual"])) < 1e-12


def test_citardauq_mu_i_ad_parity_and_disconnection() -> None:
    params = MuIParameters(0.38, 0.64, 0.28, 0.001, 2500.0)
    f = _mui_deformation(0.08, -0.03)

    # Gradient wrt dynamic elastic moduli (shear_modulus, bulk_modulus).
    def loss_moduli(g_val: Array, k_val: Array) -> Array:
        mat = MuIMPMConstitutivePlan(g_val, k_val)
        return mat.evaluate(
            f, mat.initialize_state((), jnp.float64), 1500.0, params, 0.0, 0.01
        ).first_piola[0, 0]

    g0, k0 = (
        jnp.asarray(1000.0, dtype=jnp.float64),
        jnp.asarray(3000.0, dtype=jnp.float64),
    )
    dg, dk = jax.grad(loss_moduli, argnums=(0, 1))(g0, k0)
    eps = 1e-4
    fd_g = (loss_moduli(g0 + eps, k0) - loss_moduli(g0 - eps, k0)) / (2.0 * eps)
    fd_k = (loss_moduli(g0, k0 + eps) - loss_moduli(g0, k0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(dg, fd_g, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(dk, fd_k, rtol=1e-7, atol=1e-9)

    # Zero-pressure disconnection (branch 2) for both jop and barker-gray-2017.
    params_bg = MuIParameters(
        0.383, 0.643, 0.279, 0.001, 2500.0, barker_alpha=1.9, barker_mu_infinity=0.05
    )
    for reg in ("jop", "barker-gray-2017"):
        mat = MuIMPMConstitutivePlan(1000.0, 3000.0, regularization=reg)
        res = mat.evaluate(
            _mui_deformation(0.05, 0.0),
            mat.initialize_state((), jnp.float64),
            1500.0,
            params_bg,
            0.0,
            0.01,
        )
        assert bool(res.successful)
        assert int(res.branch_code) == 2
        np.testing.assert_allclose(res.first_piola, 0.0, atol=1e-13)


def test_barker_gray_2017_return_low_and_upper_branches_wellposedness_and_ad() -> None:
    # Missing Barker-Gray coefficients must fail closed.
    mat_bg = MuIMPMConstitutivePlan(1000.0, 3000.0, regularization="barker-gray-2017")
    mat_jop = MuIMPMConstitutivePlan(1000.0, 3000.0, regularization="jop")
    assert mat_bg.plan_id != mat_jop.plan_id

    with pytest.raises(ValueError, match="regularization"):
        MuIMPMConstitutivePlan(1000.0, 3000.0, regularization="invalid")  # ty: ignore[invalid-argument-type]

    jop_only_params = MuIParameters(0.383, 0.643, 0.279, 0.001, 2500.0)
    with pytest.raises(ValueError, match="barker_alpha"):
        mat_bg.evaluate(
            _mui_deformation(0.08, -0.03),
            mat_bg.initialize_state((), jnp.float64),
            1500.0,
            jop_only_params,
            0.0,
            0.01,
        )

    params = MuIParameters(
        0.383, 0.643, 0.279, 0.001, 2500.0, barker_alpha=1.9, barker_mu_infinity=0.05
    )
    law_bg = MuILaw(regularization="barker-gray-2017")
    law_jop = MuILaw(regularization="none")
    state = mat_bg.initialize_state((), jnp.float64)

    # Low-I branch (below static friction, smooth Barker-Gray creep: trial_t = 34 < p * mu_match ~ 34.7)
    # and upper branch (large shear: trial_t = 160 >> p * mu_match).
    for shear, expect_below_neutral in [(0.016, True), (0.08, False)]:
        f = _mui_deformation(shear, -0.03)
        res = mat_bg.evaluate(f, state, 1500.0, params, 0.0, 0.01)
        assert bool(res.successful)
        assert int(res.branch_code) == 1
        rate = float(res.diagnostics["plastic_shear_rate"])
        p_phys = float(res.diagnostics["physical_pressure"])
        pressure = 90.0
        trial_t = 2000.0 * shear
        law_eval = law_bg.evaluate(rate, p_phys, params)
        assert bool(law_eval.successful)
        if expect_below_neutral:
            assert float(res.diagnostics["inertial_number"]) < float(
                law_eval.lower_neutral_inertial_number
            )
            # On the low-I regularized branch, Barker-Gray restores Hadamard well-posedness (> 0)
            # where unregularized Jop is Hadamard ill-posed (< 0)!
            assert float(res.diagnostics["hadamard_margin"]) > 0.0
            jop_eval_at_same_rate = law_jop.evaluate(rate, p_phys, params)
            assert float(jop_eval_at_same_rate.hadamard_margin) < 0.0
        else:
            assert float(res.diagnostics["inertial_number"]) > float(
                law_eval.lower_neutral_inertial_number
            )

        # Verify exact return consistency t_tr - G * dt * r == p * mu_BG(I(r)).
        tau = np.asarray(res.first_piola @ f.T)
        expected_t = pressure * float(law_eval.friction_coefficient)
        np.testing.assert_allclose(
            trial_t - 1000.0 * 0.01 * rate, expected_t, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            tau,
            np.diag([expected_t - pressure, -expected_t - pressure, -pressure]),
            rtol=1e-11,
            atol=1e-11,
        )

        # Algorithmic tangent vs central finite difference on both branches.
        linearized = mat_bg.evaluate_linearized(f, state, 1500.0, params, 0.0, 0.01)
        assert bool(linearized.tangent_successful)
        direction = jnp.asarray(
            [[0.2, 0.3, -0.2], [0.3, -0.1, 0.4], [0.1, -0.2, 0.15]], dtype=jnp.float64
        )
        eps = 1e-6
        fd = (
            mat_bg.evaluate(
                f + eps * direction, state, 1500.0, params, 0.0, 0.01
            ).first_piola
            - mat_bg.evaluate(
                f - eps * direction, state, 1500.0, params, 0.0, 0.01
            ).first_piola
        ) / (2.0 * eps)
        action = jnp.einsum("ijkl,kl->ij", linearized.algorithmic_tangent, direction)
        np.testing.assert_allclose(action, fd, rtol=5e-6, atol=5e-6)

    # Parameter AD (jax.grad) wrt barker_alpha and barker_mu_infinity.
    f_low = _mui_deformation(0.016, -0.03)
    f_high = _mui_deformation(0.08, -0.03)

    def loss_alpha(alpha_val: Array) -> Array:
        updated = eqx.tree_at(lambda p: p.barker_alpha, params, alpha_val)
        return mat_bg.evaluate(f_low, state, 1500.0, updated, 0.0, 0.01).first_piola[0, 0]

    def loss_mu_inf(mu_inf_val: Array) -> Array:
        updated = eqx.tree_at(lambda p: p.barker_mu_infinity, params, mu_inf_val)
        return mat_bg.evaluate(f_high, state, 1500.0, updated, 0.0, 0.01).first_piola[
            0, 0
        ]

    assert params.barker_alpha is not None
    assert params.barker_mu_infinity is not None
    grad_alpha = jax.grad(loss_alpha)(params.barker_alpha)
    grad_mu_inf = jax.grad(loss_mu_inf)(params.barker_mu_infinity)
    eps = 1e-5
    fd_alpha = (
        loss_alpha(params.barker_alpha + eps) - loss_alpha(params.barker_alpha - eps)
    ) / (2.0 * eps)
    fd_mu_inf = (
        loss_mu_inf(params.barker_mu_infinity + eps)
        - loss_mu_inf(params.barker_mu_infinity - eps)
    ) / (2.0 * eps)
    np.testing.assert_allclose(grad_alpha, fd_alpha, rtol=5e-6, atol=1e-7)
    np.testing.assert_allclose(grad_mu_inf, fd_mu_inf, rtol=5e-6, atol=1e-7)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("regularization", ["jop", "barker-gray-2017"])
def test_mu_i_strict_jax_both_regularizations(
    precision: str, regularization: str
) -> None:
    dtype = jnp.float32 if precision == "float32" else jnp.float64
    reg_literal = "jop" if regularization == "jop" else "barker-gray-2017"
    mat = MuIMPMConstitutivePlan(
        jnp.asarray(1000.0, dtype=dtype),
        jnp.asarray(3000.0, dtype=dtype),
        regularization=reg_literal,
    )
    params = MuIParameters(
        *(jnp.asarray(v, dtype=dtype) for v in (0.383, 0.643, 0.279, 0.001, 2500.0)),
        barker_alpha=jnp.asarray(1.9, dtype=dtype),
        barker_mu_infinity=jnp.asarray(0.05, dtype=dtype),
    )
    f = jnp.diag(jnp.exp(jnp.asarray([0.07, -0.09, -0.01], dtype=dtype)))
    res = mat.evaluate(
        f,
        mat.initialize_state((), dtype),
        jnp.asarray(1500.0, dtype=dtype),
        params,
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(0.01, dtype=dtype),
    )
    assert bool(res.successful)
    assert int(res.branch_code) == 1
    assert bool(jnp.all(jnp.isfinite(res.first_piola)))


# ---------------------------------------------------------------------------
# 4. Regression tests for H2 & H3 (sparse storage closure, block count, wiring)
# ---------------------------------------------------------------------------


def test_base_block_sparse_storage_single_particle_3d_exact_block_count() -> None:
    bounds = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(16, periodic=True, endpoint=False)
            for _ in range(3)
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(bounds)
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)

    # Particle centered strictly inside block (1, 1, 1) -> nodes {5, 6, 7} per axis,
    # touching ONLY 1 block. Tight block_capacity=1 must succeed with 0 overflow!
    interior_pos = jnp.asarray([[6.0 / 16.0, 6.0 / 16.0, 6.0 / 16.0]], dtype=jnp.float64)
    routes_interior = splat.build(interior_pos)
    storage_cap1 = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4, 4), 1, layout=index_space.vertices()
        )
    )
    built_eager = storage_cap1.build_state(routes_interior)
    built_jit = eqx.filter_jit(storage_cap1.build_state)(routes_interior)
    for built in (built_eager, built_jit):
        assert bool(built.topology.evidence.successful)
        assert not bool(built.topology.evidence.overflow)
        assert int(built.topology.evidence.required_blocks) == 1
        assert int(built.topology.evidence.raw_required_blocks) == 1

    # Particle straddling one x-face between blocks (0, 1, 1) and (1, 1, 1) -> 2 blocks.
    face_pos = jnp.asarray([[3.9 / 16.0, 6.0 / 16.0, 6.0 / 16.0]], dtype=jnp.float64)
    routes_face = splat.build(face_pos)
    storage_cap2 = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4, 4), 2, layout=index_space.vertices()
        )
    )
    built_face = eqx.filter_jit(storage_cap2.build_state)(routes_face)
    assert bool(built_face.topology.evidence.successful)
    assert not bool(built_face.topology.evidence.overflow)
    assert int(built_face.topology.evidence.required_blocks) == 2


def test_base_block_sparse_storage_anisotropic_nondivisible_periodic_and_cpdi2() -> None:
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    mass = jnp.asarray([1.5, 2.25], dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(2, dtype=jnp.int32), mass, ambient_dimension=2
    ).prepare()

    # 1. Anisotropic block (2, 8) with cubic B-spline (axis width 4 > block_x + 1 = 3).
    plan_aniso = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformAxisSpec(12, periodic=False, endpoint=True),
            phx.discretization.UniformAxisSpec(16, periodic=False, endpoint=True),
        ),
        axis_names=("x", "y"),
    )
    grid_aniso = plan_aniso.prepare(bounds)
    idx_aniso = plan_aniso.prepare_index_space(bounds)
    pos_aniso = jnp.asarray([[0.22, 0.45], [0.51, 0.62]], dtype=jnp.float64)
    splat_aniso_dense = phx.discretization.ParticleGridSplatPlan(
        grid_aniso, assignment=phx.discretization.TensorBSplineSplatAssignment(3)
    ).prepare(particles)
    splat_aniso_sparse = phx.discretization.ParticleGridSplatPlan(
        idx_aniso, assignment=phx.discretization.TensorBSplineSplatAssignment(3)
    ).prepare(particles)
    storage_aniso = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            idx_aniso, (2, 8), 12, layout=idx_aniso.vertices()
        )
    )
    routes_aniso_s = splat_aniso_sparse.build(pos_aniso)
    built_aniso = storage_aniso.build_state(routes_aniso_s)
    assert bool(built_aniso.topology.evidence.successful)
    dep_aniso_s = storage_aniso.unpack(
        storage_aniso.deposit_content(
            splat_aniso_sparse, routes_aniso_s, built_aniso, mass
        ).content,
        built_aniso,
    )
    dep_aniso_d = splat_aniso_dense.deposit_content(
        splat_aniso_dense.build(pos_aniso), mass
    ).content
    np.testing.assert_allclose(dep_aniso_s, dep_aniso_d, rtol=1e-13, atol=1e-14)

    # 2. Periodic seam with narrow blocks (6x6 periodic grid, block_shape=(2, 2), cubic B-spline)
    # where particles near the periodic seam touch nodes {5, 0, 1, 2} -> all 3 blocks (span 2!).
    plan_rem = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(6, periodic=True, endpoint=False)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    grid_rem = plan_rem.prepare(bounds)
    idx_rem = plan_rem.prepare_index_space(bounds)
    pos_rem = jnp.asarray([[0.92, 0.92], [0.08, 0.91]], dtype=jnp.float64)
    splat_rem_dense = phx.discretization.ParticleGridSplatPlan(
        grid_rem, assignment=phx.discretization.TensorBSplineSplatAssignment(3)
    ).prepare(particles)
    splat_rem_sparse = phx.discretization.ParticleGridSplatPlan(
        idx_rem, assignment=phx.discretization.TensorBSplineSplatAssignment(3)
    ).prepare(particles)
    storage_rem = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            idx_rem, (2, 2), 9, layout=idx_rem.vertices()
        )
    )
    routes_rem_s = splat_rem_sparse.build(pos_rem)
    built_rem = storage_rem.build_state(routes_rem_s)
    assert bool(built_rem.topology.evidence.successful)
    dep_rem_s = storage_rem.unpack(
        storage_rem.deposit_content(
            splat_rem_sparse, routes_rem_s, built_rem, mass
        ).content,
        built_rem,
    )
    dep_rem_d = splat_rem_dense.deposit_content(
        splat_rem_dense.build(pos_rem), mass
    ).content
    np.testing.assert_allclose(dep_rem_s, dep_rem_d, rtol=1e-13, atol=1e-14)

    # 3. Stretched CPDI2 particle spanning 3 blocks (x in [0.15, 0.65] on 16x16 with (4,4) blocks).
    signs = jnp.asarray(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=jnp.float64
    )
    ref_corners = jnp.broadcast_to(0.03 * signs, (2, 4, 2))
    cpdi_assign = CPDI2SplatAssignment(ref_corners, maximum_extent_cells=10.0)
    plan_cpdi = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(16, periodic=True, endpoint=False)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    grid_cpdi = plan_cpdi.prepare(bounds)
    idx_cpdi = plan_cpdi.prepare_index_space(bounds)
    splat_cpdi_d = phx.discretization.ParticleGridSplatPlan(
        grid_cpdi, assignment=cpdi_assign
    ).prepare(particles)
    splat_cpdi_s = phx.discretization.ParticleGridSplatPlan(
        idx_cpdi, assignment=cpdi_assign
    ).prepare(particles)
    # Stretch particle 0 horizontally across blocks 0, 1, 2 (x from 0.18 to 0.56).
    stretched_corners = jnp.stack(
        (
            jnp.asarray(
                [[0.18, 0.35], [0.18, 0.45], [0.56, 0.35], [0.56, 0.45]],
                dtype=jnp.float64,
            ),
            jnp.asarray(
                [[0.65, 0.65], [0.65, 0.72], [0.72, 0.65], [0.72, 0.72]],
                dtype=jnp.float64,
            ),
        )
    )
    geom_cpdi = cpdi2_cell_geometry(stretched_corners)
    cpdi_input = CPDI2AssignmentInput(
        stretched_corners,
        geom_cpdi.centroid,
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2)),
    )
    routes_cpdi_s = splat_cpdi_s.build(geom_cpdi.centroid, assignment_input=cpdi_input)
    storage_cpdi = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            idx_cpdi, (4, 4), 16, layout=idx_cpdi.vertices()
        )
    )
    # Direct call (without assignment kwarg) exercises dynamic fits_unit_closure fallback under JIT!
    built_cpdi_direct = eqx.filter_jit(storage_cpdi.build_state)(routes_cpdi_s)
    built_cpdi_explicit = storage_cpdi.build_state(routes_cpdi_s, assignment=cpdi_assign)
    assert bool(built_cpdi_direct.topology.evidence.successful)
    assert bool(built_cpdi_explicit.topology.evidence.successful)
    dep_cpdi_s = storage_cpdi.unpack(
        storage_cpdi.deposit_content(
            splat_cpdi_s, routes_cpdi_s, built_cpdi_direct, mass
        ).content,
        built_cpdi_direct,
    )
    dep_cpdi_d = splat_cpdi_d.deposit_content(
        splat_cpdi_d.build(geom_cpdi.centroid, assignment_input=cpdi_input), mass
    ).content
    np.testing.assert_allclose(dep_cpdi_s, dep_cpdi_d, rtol=1e-13, atol=1e-14)


def test_sparse_box_boundary_rejects_nonscalar_step_size_and_compiler_forwards_it() -> (
    None
):
    sparse_box = SparseBoxBoundaryPlan(
        [0.0, 0.0],
        [1.0, 1.0],
        lower_faces=("slip", "stick"),
        upper_faces=("slip", "free"),
        tolerance=0.2,
    )
    coords = jnp.asarray([[0.0, 0.0], [0.5, 0.5]], dtype=jnp.float64)
    vel = jnp.asarray([[1.0, -1.0], [0.2, 0.3]], dtype=jnp.float64)
    mass = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    with pytest.raises(ValueError, match="scalar"):
        sparse_box.apply_coordinates(coords, vel, mass, jnp.asarray([0.01, 0.02]))

    # H2: compile_material_point_problem accepts and forwards sparse_boundary.
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(12, periodic=False, endpoint=True)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    index_space = grid_plan.prepare_index_space(bounds)
    dx = 1.0 / 11.0
    margin = 1.5 * dx
    domain_bounds = jnp.asarray(
        [[margin, margin], [1.0 - margin, 1.0 - margin]], dtype=jnp.float64
    )
    position = jnp.asarray(
        [[0.25, margin + 0.01], [0.45, margin + 0.02]], dtype=jnp.float64
    )
    velocity = jnp.asarray([[0.15, -0.35], [0.10, -0.25]], dtype=jnp.float64)
    volume = jnp.full((2,), 0.01, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(2, dtype=jnp.int32), volume, ambient_dimension=2
    ).prepare()
    splat_sparse = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    storage = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4), 9, layout=index_space.vertices()
        )
    )
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)
    problem = phx.equations.MaterialPointProblemIR("sparse-box-mpm", material)
    domain = phx.discretization.MPMParticleDomainPlan(
        domain_bounds, periodic=(False, False), support_margin=margin
    )
    compiled = phx.equations.compile_material_point_problem(
        problem,
        particles,
        splat_sparse,
        phx.discretization.ExplicitMPMMethodPlan(),
        domain,
        sparse_boundary=sparse_box,
        nodal_storage=storage,
    )
    assert compiled.dynamics.sparse_boundary is sparse_box
    arguments = phx.equations.MaterialPointArguments(
        phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(2.0, 8.0)
    )
    state = compiled.initialize_state(position, velocity, volume, arguments)
    step = compiled.dynamics.step_detailed(state, 0.002, arguments)
    assert bool(step.successful)
    assert abs(float(step.diagnostics.energy.boundary_work)) > 1e-6
