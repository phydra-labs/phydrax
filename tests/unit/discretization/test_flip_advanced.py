#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import numpy as np

import phydrax as phx
from phydrax._fingerprint import canonical_fingerprint
from phydrax._sharp_measures import exact_sharp_geometry


def _mac(count: Any = 8) -> Any:
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformCellAxisSpec(count) for _ in range(2)),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    finite_volume = phx.discretization.FiniteVolumePlan(grid).prepare()
    mac = phx.discretization.MACOperatorPlan(finite_volume).prepare()
    return grid, finite_volume, mac


def test_particle_level_set_capillarity_and_ghost_projection() -> None:
    grid, finite_volume, mac = _mac()
    position = jnp.asarray([[0.4, 0.4], [0.5, 0.4], [0.4, 0.5], [0.5, 0.5]])
    geometry = phx.discretization.flip.ParticleLevelSetPlan(grid, 0.15).evaluate(
        position, jnp.ones((4,), dtype="bool")
    )
    assert geometry.successful
    capillary = phx.discretization.finite_volume.MACGhostFluidCapillaryPlan(
        0.1, interface_width=0.2
    ).evaluate(geometry)
    assert capillary.successful
    projection = phx.solver.MACFreeSurfaceProjectionPlan(
        mac,
        boundaries=phx.discretization.MACBoundaryPlan(mac).prepare(),
        tolerance=1e-7,
    )
    ghost = phx.solver.MACGhostFluidProjectionPlan(projection)
    velocity = tuple(jnp.zeros(layout.shape) for layout in finite_volume.face_layouts)
    result = ghost.project(
        velocity, geometry, 1e-3, pressure_jump=capillary.pressure_jump
    )
    assert result.successful
    assert result.projection.air_pressure_defect == 0.0


def test_nonperiodic_level_set_faces_do_not_compare_opposite_boundaries() -> None:
    grid, _, _ = _mac(count=4)
    geometry = phx.discretization.flip.ParticleLevelSetPlan(grid, 0.1).evaluate(
        jnp.asarray(((0.05, 0.5),)),
        jnp.asarray((True,)),
    )
    assert not bool(jnp.any(geometry.interface_faces[0][-1, :]))
    np.testing.assert_allclose(
        geometry.face_fraction[0][-1, :],
        geometry.cell_fraction[-1, :],
    )


def test_cut_cell_and_variational_viscosity_are_finite_and_dissipative() -> None:
    grid, finite_volume, mac = _mac()
    position = jnp.asarray([[0.35, 0.35], [0.55, 0.35], [0.35, 0.55], [0.55, 0.55]])
    interface = phx.discretization.flip.ParticleLevelSetPlan(grid, 0.2).evaluate(
        position, jnp.ones((4,), dtype="bool")
    )

    cell_fraction = jnp.ones(finite_volume.cell_shape).at[0, 0].set(0.5)
    pairing_id = canonical_fingerprint(
        {
            "pressure": mac.pressure_space.space_id,
            "velocity": mac.velocity_space.space_id,
        }
    )
    solid = exact_sharp_geometry(
        finite_volume.cell_volumes * cell_fraction,
        finite_volume.cell_volumes,
        finite_volume.face_measures,
        finite_volume.face_measures,
        measure_evidence_id="exact-cut-cell-fixture",
        source_id="qualified-solid",
        source_fidelity="exact-polytope",
        support_id=finite_volume.support.support_id,
        cell_field_id=finite_volume.cell_space.field_space_id,
        face_field_ids=tuple(space.field_space_id for space in finite_volume.face_spaces),
        operator_id=mac.prepared_id,
        pairing_id=pairing_id,
    )
    assert solid.accepted
    measures = phx.discretization.finite_volume.MACFreeSurfaceViscousMeasurePlan(
        mac, 1.0
    ).evaluate(interface, 0.2, solid=solid)
    velocity = (
        1e-3 * finite_volume.face_centers[0][..., 1],
        jnp.full(finite_volume.face_layouts[1].shape, 2e-3),
    )
    momentum = phx.discretization.MACMomentumPlan(mac).prepare()
    result = phx.solver.MACVariationalViscosityPlan(momentum, tolerance=1e-7).solve(
        velocity,
        measures.face_density,
        measures.cell_viscosity,
        1e-3,
        momentum.boundaries.homogeneous_stage(),
    )
    coupled = phx.discretization.PreparedMACVariationalViscosityAction(
        momentum
    ).coupled_faces(measures.cell_viscosity)
    free = momentum.boundaries.homogeneous_rate(
        tuple(jnp.ones_like(value) for value in velocity)
    )
    decoupled = tuple(
        (open_face != 0.0) & ~linked & (density == 0.0)
        for open_face, linked, density in zip(
            free, coupled, measures.face_density, strict=True
        )
    )
    assert result.successful
    assert result.dissipation > 0.0
    assert result.energy_after < result.energy_before
    assert result.decoupled_face_count > 0
    assert result.decoupled_face_count == sum(int(jnp.sum(mask)) for mask in decoupled)
    # Air faces beyond the viscous stencil carry no momentum equation.
    for solved, original, mask in zip(result.velocity, velocity, decoupled, strict=True):
        np.testing.assert_array_equal(solved[mask], original[mask])


def test_flip_reseeding_contracts() -> None:
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(6), jnp.ones((6,)), ambient_dimension=2
    ).prepare()
    population = phx.discretization.ParticlePopulationPlan(particles).initialize(
        active_mask=jnp.asarray([True, True, False, False, False, False]),
        masses=jnp.asarray([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    )
    state = phx.discretization.flip.FLIPParticleState(
        jnp.asarray(
            [[0.2, 0.2], [0.25, 0.2], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        ),
        jnp.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        ),
    )
    result = phx.discretization.flip.FLIPReseedingPlan(
        2,
        target_per_cell=3,
        minimum_per_cell=2,
        maximum_per_cell=4,
        maximum_events=4,
    ).apply(
        population,
        state,
        jnp.asarray([0, 0, -1, -1, -1, -1]),
        jnp.asarray([[0.2, 0.2], [0.8, 0.8]]),
    )
    assert result.successful
    np.testing.assert_allclose(result.mass_defect, 0.0, atol=1e-12)
    np.testing.assert_allclose(result.momentum_defect, 0.0, atol=1e-12)
    count = 10
    support = phx.discretization.ParticleSetPlan(
        jnp.arange(count),
        jnp.ones((count,)),
        ambient_dimension=2,
    ).prepare()
    population = phx.discretization.ParticlePopulationPlan(support).initialize()
    particles = phx.discretization.flip.FLIPParticleState(
        jnp.zeros((count, 2)),
        jnp.ones((count, 2)),
    )
    result = phx.discretization.flip.FLIPReseedingPlan(
        1,
        target_per_cell=2,
        minimum_per_cell=2,
        maximum_per_cell=4,
        maximum_events=8,
    ).apply(
        population,
        particles,
        jnp.zeros((count,), dtype=jnp.int32),
        jnp.zeros((1, 2)),
    )
    assert bool(result.successful)
    assert int(jnp.sum(result.accepted_population.active)) == 2
    assert int(jnp.sum(result.accepted_population.active)) <= 4


def test_flip_solid_collision_reports_wall_work_without_penetration() -> None:
    particles = phx.discretization.flip.FLIPParticleState(
        jnp.asarray([[0.2, 0.5]]),
        jnp.asarray([[-1.0, 0.0]]),
    )

    def plane(points: Any, time: Any, args: Any) -> Any:
        del time, args
        return points[..., 0] - 0.1

    def moving_wall(points: Any, time: Any, args: Any) -> Any:
        del time, args
        return jnp.broadcast_to(jnp.asarray([0.2, 0.0]), points.shape)

    collision = phx.discretization.flip.FLIPSolidBoundaryPlan(
        plane,
        moving_wall,
        no_slip=False,
        field_id="moving-plane",
    ).apply(
        particles,
        jnp.asarray([[0.05, 0.5]]),
        jnp.asarray([1.0]),
        jnp.asarray([True]),
        0.0,
    )

    assert collision.successful
    assert collision.collided[0]
    assert collision.wall_work > 0.0
    assert collision.penetration[0] <= 1.0e-6
