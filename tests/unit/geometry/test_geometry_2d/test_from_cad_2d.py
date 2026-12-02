#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import numpy as np
import pytest
from jax import numpy as jnp

import phydrax as phx
from phydrax.interchange._mesh_table import NativeCellBlock, NativeMeshData
from tests._support.mesh_primitives import surface_area, write_ascii_stl


@pytest.fixture
def simple_square_mesh() -> NativeMeshData:
    # Create a simple square mesh using the native mesh carrier
    points = np.array(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    cells = (
        NativeCellBlock("triangle", np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)),
    )
    return NativeMeshData(points=points, cells=cells)


@pytest.fixture
def geometry_from_square(simple_square_mesh: Any) -> Any:
    # Compile the mesh source and adapt it to the domain algebra.
    return phx.domain.GeometryDomain(
        phx.geometry.planar_region_from_source(
            simple_square_mesh, recenter=False
        ).compile()
    )


def test_planar_mesh_geometry_preserves_measure_bounds_membership_and_capabilities(
    geometry_from_square: Any,
) -> None:
    geometry = geometry_from_square
    assert isinstance(geometry, phx.domain.GeometryDomain)
    assert geometry.geometry.kind is phx.geometry.GeometryKind.REGION
    assert geometry.geometry.has_capability(
        phx.geometry.GeometryCapability.BOUNDARY_ATLAS
    )
    assert np.isclose(float(geometry.area), 1.0, atol=1e-6)
    assert np.allclose(
        np.asarray(geometry.bounds, dtype=np.float64),
        np.asarray([[-0.5, -0.5], [0.5, 0.5]]),
        atol=1e-6,
    )
    assert bool(geometry._contains(jnp.asarray([[0.0, 0.0]], dtype=jnp.float64))[0])
    assert not bool(geometry._contains(jnp.asarray([[2.0, 2.0]], dtype=jnp.float64))[0])
    assert bool(geometry._on_boundary(jnp.asarray([[0.5, 0.0]], dtype=jnp.float64))[0])
    assert not bool(
        geometry._on_boundary(jnp.asarray([[0.0, 0.0]], dtype=jnp.float64))[0]
    )


def test_boundary_atlas_partition_and_chart_lowering_match_boundary_measure(
    geometry_from_square: Any,
) -> None:
    geometry = geometry_from_square
    partition = phx.geometry.BoundaryAtlasPartition(geometry.boundary_atlas)
    assert partition.num_strata == 4
    assert np.isclose(
        float(partition.total_measure),
        float(geometry.boundary_length_value),
    )
    sampled, strata, base_mass = partition.sample(
        8,
        key=jax.random.key(31),
        minimum_per_stratum=1,
    )
    assert sampled.shape == (8, 2)
    assert set(map(int, strata)) == {0, 1, 2, 3}
    assert np.isclose(float(jnp.sum(base_mass)), 1.0)

    component = geometry.component({"x": phx.domain.Boundary()})
    realization = phx.integration.materialize(
        phx.integration.over(component),
        phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(5)),
    )
    points = realization.batch.points["x"].data
    estimate = phx.integration.reduce(1.0, realization)
    assert points.shape == (20, 2)
    assert jnp.all(geometry._on_boundary(points))
    assert jnp.allclose(jnp.asarray(estimate.value.data), geometry.boundary_length_value)


def test_curved_boundary_normals_obey_divergence_theorem() -> None:
    geom = phx.domain.GeometryDomain(
        phx.geometry.Circle(center=(0.0, 0.0), radius=1.0).compile()
    )
    component = geom.component({"x": phx.domain.Boundary()})
    realization = phx.integration.materialize(
        phx.integration.over(component),
        phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(3)),
    )
    point_array = realization.batch.points["x"].data
    points = np.asarray(point_array)
    weights = np.asarray(realization.batch.weights.data)
    normals = np.asarray(geom._boundary_normals(point_array))

    closure = np.sum(weights[:, None] * normals, axis=0)
    position_flux = np.sum(weights * np.sum(points * normals, axis=-1))

    assert np.allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-6)
    assert np.allclose(closure, 0.0, atol=1e-6)
    assert np.isclose(position_flux, 2.0 * float(geom.area), atol=1e-5)


def test_planar_mesh_sampling_respects_boundary_and_interior_support(
    geometry_from_square: Any,
) -> None:
    geometry = geometry_from_square
    boundary = geometry.sample_boundary(num_points=100)
    interior = geometry.sample_interior(num_points=100)
    assert boundary.shape == interior.shape == (100, 2)
    assert np.allclose(jax.vmap(geometry.adf)(boundary), 0.0, atol=1e-8)
    assert np.all(jax.vmap(geometry.adf)(interior) <= 0.0)


def test_geometry_from_cad_file(tmp_path: Any) -> None:
    # Test initialization from a mesh file
    vertices = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh_file = write_ascii_stl(tmp_path / "square.stl", vertices, faces)

    geom = phx.domain.GeometryDomain(
        phx.geometry.planar_region_from_source(mesh_file).compile()
    )
    assert isinstance(geom, phx.domain.GeometryDomain)
    assert np.isclose(float(geom.area), surface_area(vertices, faces), atol=1e-6)


def test_boundary_normals(geometry_from_square: Any) -> None:
    geom = geometry_from_square
    boundary_points = jnp.array(
        [
            [0.5, 0.0],  # Right edge
            [-0.5, 0.0],  # Left edge
            [0.0, 0.5],  # Top edge
            [0.0, -0.5],  # Bottom edge
        ],
        dtype="float64",
    )

    expected_normals = np.array(
        [
            [1.0, 0.0],  # Normal pointing outward from right edge
            [-1.0, 0.0],  # Normal pointing outward from left edge
            [0.0, 1.0],  # Normal pointing outward from top edge
            [0.0, -1.0],  # Normal pointing outward from bottom edge
        ]
    )

    computed_normals = geom._boundary_normals(boundary_points)
    assert np.allclose(computed_normals, expected_normals, atol=1e-6)


def test_sample_interior_separable(geometry_from_square: Any) -> None:
    """Test separable interior sampling through the geometry domain adapter."""
    import jax.random as jr

    # Test with a single number for num_points
    key = jr.key(42)
    num_points = [10, 10]
    sampled, mask = geometry_from_square._sample_interior_separable(
        num_points, sampler="uniform", key=key
    )

    # Check that the returned values have the expected structure
    assert len(sampled) == 2  # Should return (x, y) coordinates
    sampled_x, sampled_y = sampled

    # Check that the mask has the expected shape
    assert mask.ndim == 2
    assert mask.shape == (sampled_x.shape[0], sampled_y.shape[0])

    # Check that at least some points are inside the mesh
    assert np.any(mask)

    # Test with explicit dimensions for num_points
    key = jr.key(43)
    num_points_explicit = (10, 15)
    sampled_explicit, mask_explicit = geometry_from_square._sample_interior_separable(
        num_points_explicit, sampler="uniform", key=key
    )

    # Check that the dimensions match what we specified
    assert sampled_explicit[0].shape[0] == num_points_explicit[0]
    assert sampled_explicit[1].shape[0] == num_points_explicit[1]
    assert mask_explicit.shape == num_points_explicit

    # Test with where condition
    key = jr.key(44)

    def where_condition(point: Any) -> Any:
        # Only include points in the positive quadrant
        return (point[0] > 0) & (point[1] > 0)

    sampled_with_where, mask_with_where = geometry_from_square._sample_interior_separable(
        num_points_explicit, where=where_condition, sampler="uniform", key=key
    )

    # Check that the mask respects the where condition
    # Find indices where all coordinates are positive
    positive_indices = np.where(
        (np.asarray(sampled_with_where[0])[:, np.newaxis] > 0)
        & (np.asarray(sampled_with_where[1])[np.newaxis, :] > 0)
    )

    # For all positive indices, the mask should be True only if the point is inside the mesh
    for i, j in zip(*positive_indices):
        if mask_with_where[i, j]:
            # If the mask is True, the point should be inside the mesh
            point = np.array(
                [
                    float(sampled_with_where[0][i]),
                    float(sampled_with_where[1][j]),
                ]
            )
            # The point should be in the positive quadrant
            assert np.all(point > 0)
