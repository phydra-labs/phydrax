#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax._mass import EstimatedMass, ExactMass


class _HyperplaneMap(phx.geometry.BoundaryMap):
    @property
    def num_charts(self) -> int:
        return 1

    @property
    def reference_dimension(self) -> int:
        return 3

    @property
    def ambient_dimension(self) -> int:
        return 4

    def map(self, chart_indices: Any, reference: Any, /) -> Any:
        del chart_indices
        return jnp.concatenate(
            (reference, jnp.zeros((*reference.shape[:-1], 1), dtype=reference.dtype)),
            axis=-1,
        )

    def jacobian(self, chart_indices: Any, reference: Any, /) -> Any:
        del reference
        return jnp.ones(jnp.asarray(chart_indices).shape, dtype=jnp.float64)


def test_ball_and_orthotope_are_dimension_generic_with_exact_mass() -> None:
    ball = phx.geometry.Ball(jnp.zeros((4,)), 2.0, feature_id="ball4").compile()
    box = phx.geometry.Orthotope(
        jnp.zeros((5,)), jnp.asarray((1.0, 2.0, 3.0, 4.0, 5.0)), feature_id="box5"
    ).compile()

    assert jnp.allclose(ball.measure, 8.0 * jnp.pi**2)
    assert jnp.allclose(ball.boundary_measure, 16.0 * jnp.pi**2)
    assert isinstance(ball.interior_mass, ExactMass)
    assert jnp.allclose(box.measure, 120.0)
    assert jnp.allclose(
        box.boundary_measure,
        2.0 * 120.0 * jnp.sum(1.0 / jnp.asarray((1, 2, 3, 4, 5))),
    )
    samples = box.sample_boundary(128, key=jr.key(3)).points
    half_size = 0.5 * jnp.asarray((1.0, 2.0, 3.0, 4.0, 5.0))
    assert jnp.all(jnp.isclose(jnp.max(jnp.abs(samples / half_size), axis=-1), 1.0))


def test_axis_aligned_ellipsoid_has_truthful_nd_capabilities() -> None:
    geometry = phx.geometry.AxisAlignedEllipsoid(
        jnp.zeros((4,)),
        jnp.asarray((1.0, 2.0, 3.0, 4.0)),
    ).compile()

    assert jnp.allclose(geometry.measure, 12.0 * jnp.pi**2)
    assert geometry.has_capability(phx.geometry.GeometryCapability.INTERIOR_MEASURE)
    assert not geometry.has_capability(phx.geometry.GeometryCapability.BOUNDARY_MEASURE)
    samples = geometry.sample_interior(64, key=jr.key(4)).points
    assert jnp.all(
        jnp.sum((samples / jnp.asarray((1.0, 2.0, 3.0, 4.0))) ** 2, axis=-1) <= 1.0
    )


def test_estimated_boundary_mass_and_scalar_point_contract_are_explicit() -> None:
    ellipse = phx.geometry.Ellipse((0.0, 0.0), (2.0, 1.0)).compile()
    domain = phx.domain.GeometryDomain(ellipse)

    assert isinstance(ellipse.boundary_mass, EstimatedMass)
    assert ellipse.boundary_mass.evaluations == 72
    with pytest.raises(ValueError, match="Scalar geometry points"):
        domain.adf(jnp.asarray(0.5))


def test_extrusion_and_embedded_simplex_support_arbitrary_ambient_dimension() -> None:
    extrusion = phx.geometry.Extrusion(
        phx.geometry.Ball(jnp.zeros((4,)), 1.0),
        2.0,
    ).compile()
    triangle = phx.geometry.simplicial.AffineSimplexMap(
        jnp.asarray(
            (
                (0.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0, 0.0),
            )
        )
    )

    assert extrusion.ambient_dimension == 5
    assert jnp.allclose(extrusion.measure, jnp.pi**2)
    assert triangle.ambient_dimension == 5
    assert jnp.allclose(triangle.evidence.measure, 0.5)
    assert jnp.allclose(triangle.evidence.jacobian_measure, 1.0)


def test_codimension_one_atlas_frame_and_partition_work_in_four_dimensions() -> None:
    atlas = phx.geometry.BoundaryAtlas(
        _HyperplaneMap(),
        source_entity_ids=jnp.asarray((0,), dtype=jnp.int32),
        source_id="hyperplane4",
    )
    reference = jnp.asarray(((0.2, 0.3, 0.4),))
    frame = atlas.frame(jnp.asarray((0,), dtype=jnp.int32), reference)
    partition = phx.geometry.BoundaryAtlasPartition(
        atlas,
        quadrature_order=26,
    )

    assert bool(frame.regular[0])
    assert frame.tangents.shape == (1, 3, 4)
    assert jnp.allclose(frame.normal, jnp.asarray(((0.0, 0.0, 0.0, 1.0),)))
    assert jnp.allclose(partition.total_measure, 1.0)
    first_node = 0.5 * (phx.integration.GaussLegendreRule(26).data().nodes[0] + 1.0)
    assert jnp.allclose(partition.seed_reference, jnp.full((3,), first_node))
    sampled_points, sampled_strata, represented = partition.sample(
        16,
        key=jr.key(91),
        minimum_per_stratum=2,
    )
    assert sampled_points.shape == (16, 4)
    assert jnp.all((sampled_points >= 0.0) & (sampled_points <= 1.0))
    assert jnp.all(sampled_strata == 0)
    assert jnp.allclose(jnp.sum(represented), 1.0)


def test_planar_wall_exposes_three_tangential_coordinates_in_four_dimensions() -> None:
    wall = phx.geometry.PlanarWallFramePlan(
        jnp.zeros((4,)),
        jnp.asarray((1.0, 0.0, 0.0, 0.0)),
        jnp.asarray(
            (
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        ),
        gap=1.0,
        cross_section_area=1.0,
        length_unit_id="m",
        lower_wall_id="lower",
        upper_wall_id="upper",
    )
    coordinates = wall.coordinates(jnp.asarray(((0.5, 1.0, 2.0, 3.0),)))
    assert coordinates.tangential_coordinates.shape == (1, 3)


def test_implicit_curve_realization_is_differentiable_in_radius() -> None:
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformAxisSpec(19) for _ in range(2)),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((-1.2, -1.2), (1.2, 1.2))))
    geometry = phx.geometry.Circle(
        (0.0, 0.0),
        0.73,
        feature_id="curve-source",
    ).compile()
    plan = phx.geometry.discover_implicit_curve(
        geometry,
        grid,
        source_id="circle-curve",
    )
    realization = plan.realize(geometry.state)
    curve = realization.to_segment_mesh()
    radius_index = geometry.schema.index(
        phx.geometry.ParameterId("curve-source", "radius")
    )
    derivative = jax.grad(
        lambda radius: jnp.sum(
            plan.realize(
                geometry.state.replace_at(radius_index, radius)
            ).proposed_vertices
        )
    )(jnp.asarray(0.73))

    assert bool(realization.accepted)
    assert curve.vertices.shape[1] == 2
    assert curve.topology.edges.shape[1] == 2
    assert jnp.isfinite(derivative)


def test_implicit_curve_evidence_reports_projection_diagnostics() -> None:
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformAxisSpec(19) for _ in range(2)),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((-1.2, -1.2), (1.2, 1.2))))
    geometry = phx.geometry.Circle(
        (0.0, 0.0),
        0.73,
        feature_id="curve-evidence",
    ).compile()
    plan = phx.geometry.discover_implicit_curve(
        geometry,
        grid,
        source_id="circle-curve-evidence",
    )

    projection = plan.realize(geometry.state).evidence.projection

    assert isinstance(projection, phx.geometry.ImplicitPointProjectionEvidence)
    assert projection.plan_id == plan.projection.plan_id
    assert bool(jnp.all(jnp.isfinite(projection.root_residual)))
    assert bool(jnp.all(projection.minimum_gradient_norm > 0.0))


@pytest.mark.parametrize(
    "weight", [float("nan"), float("inf"), -1.0], ids=["nan", "infinite", "negative"]
)
def test_partition_refuses_invalid_allocation_weights(weight: float) -> None:
    partition = phx.geometry.GeometryMeasurePartition(
        jnp.asarray([[[0.0], [1.0]], [[1.0], [2.0]]]), jnp.ones(2), kind="segment"
    )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        partition.sample(8, key=jr.key(7), stratum_weights=jnp.asarray([1.0, weight]))


def test_traced_largest_remainder_retains_finite_physical_mass() -> None:
    maximum = jnp.finfo(jnp.float64).max
    partition = phx.geometry.GeometryMeasurePartition(
        jnp.asarray([[[0.0], [1.0]], [[1.0], [2.0]]]),
        jnp.asarray([maximum, maximum]),
        kind="segment",
    )

    @jax.jit
    def draw(weights: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return partition.sample(
            7, key=jr.key(8), minimum_per_stratum=1, stratum_weights=weights
        )

    _, indices, masses = draw(jnp.asarray([maximum, maximum / 2.0]))
    assert sorted(jnp.bincount(indices, length=2).tolist()) == [3, 4]
    assert jnp.allclose(
        jnp.bincount(indices, weights=masses, length=2), jnp.asarray([0.5, 0.5])
    )
