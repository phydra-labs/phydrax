#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _grid(count: Any = 12, *, periodic: Any = False) -> Any:
    return phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(count, periodic=periodic),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))


def _system() -> Any:
    return phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.1, 0.2)
    )


def _wall_velocity_provider(time: Any, point: Any, normal: Any, args: Any) -> Any:
    del time, point, normal
    return args


def _heat_flux_provider(
    time: Any, interior: Any, point: Any, normal: Any, args: Any
) -> float:
    del time, interior, point, normal, args
    return 0.0


def _ale_identity_kwargs(
    *,
    topology_epoch_id: Any = "topology-epoch:7",
    geometry_layout_id: Any = "geometry-layout:moving",
    geometry_version: Any = 11,
    face_block_id: Any = "face-block:wall",
    motion_plan_id: Any = "motion-plan:translation",
) -> Any:
    return {
        "topology_epoch_id": topology_epoch_id,
        "geometry_layout_id": geometry_layout_id,
        "geometry_version": jnp.asarray(geometry_version, dtype=jnp.int32),
        "face_block_id": face_block_id,
        "motion_plan_id": motion_plan_id,
    }


def _primitive_target(
    time: Any, primitive: Any, point: Any, normal: Any, args: Any
) -> Any:
    del time, primitive, point, normal, args
    return jnp.asarray([1.1, 0.1, -0.05, 1.05])


def _pressure_target(
    time: Any, primitive: Any, point: Any, normal: Any, args: Any
) -> float:
    del time, primitive, point, normal, args
    return 0.95


def _axis_based_ale_boundary(kind: Any) -> Any:
    if kind == "reflective":
        return phx.discretization.ReflectiveBoundary()
    if kind == "characteristic-inflow":
        return phx.discretization.CharacteristicInflowBoundary(
            _primitive_target,
            boundary_id="ale-characteristic-inflow",
        )
    if kind == "characteristic-outflow":
        return phx.discretization.CharacteristicOutflowBoundary(
            _pressure_target,
            boundary_id="ale-characteristic-outflow",
        )
    if kind == "far-field":
        return phx.discretization.FarFieldBoundary(
            _primitive_target,
            boundary_id="ale-far-field",
        )
    raise AssertionError(f"Unknown boundary kind {kind}.")


def _moving_wall(
    *,
    provider_id: Any = "constant-moving-wall",
    absolute_tolerance: Any = 1.0e-12,
    relative_tolerance: Any = 1.0e-10,
) -> Any:
    return phx.discretization.MovingSlipWallBoundary(
        _wall_velocity_provider,
        wall_velocity_provider_id=provider_id,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )


def _ale_context(
    boundary: Any,
    wall_velocity: Any,
    normal: Any,
    *,
    grid_velocity: Any = None,
    identity: Any = None,
) -> Any:
    wall = jnp.asarray(wall_velocity)
    normal_ = jnp.asarray(normal)
    grid = wall if grid_velocity is None else jnp.asarray(grid_velocity)
    identity_kwargs = _ale_identity_kwargs() if identity is None else dict(identity)
    return boundary.make_context(
        jnp.asarray(0.25),
        jnp.zeros((1, wall.size)),
        normal_[None, :],
        grid[None, :],
        wall,
        **identity_kwargs,
    )


def test_slip_and_no_slip_walls_apply_distinct_velocity_parity() -> None:
    system = _system()
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.3, 1.0]]))
    coordinates = jnp.asarray([[0.0]])
    normal = jnp.asarray([-1.0])
    slip = phx.discretization.SlipWallBoundary().exterior_state(
        system,
        # ty: ignore[invalid-argument-type]
        0.0,
        interior,
        coordinates,
        normal,
        0,
        None,
    )
    no_slip = phx.discretization.NoSlipAdiabaticWallBoundary(
        jnp.asarray([0.1])
        # ty: ignore[invalid-argument-type]
    ).exterior_state(system, 0.0, interior, coordinates, normal, 0, None)

    np.testing.assert_allclose(system.conserved_to_primitive(slip)[..., 1], -0.3)
    np.testing.assert_allclose(system.conserved_to_primitive(no_slip)[..., 1], -0.1)


def test_isothermal_wall_places_target_temperature_at_face_average() -> None:
    system = _system()
    primitive = jnp.asarray([[1.0, 0.2, 2.0]])
    interior = system.primitive_to_conserved(primitive)
    boundary = phx.discretization.NoSlipIsothermalWallBoundary(jnp.asarray([0.0]), 1.5)
    exterior = boundary.exterior_state(
        system,
        # ty: ignore[invalid-argument-type]
        0.0,
        interior,
        jnp.asarray([[0.0]]),
        jnp.asarray([-1.0]),
        0,
        None,
    )

    face_temperature = 0.5 * (system.temperature(interior) + system.temperature(exterior))
    np.testing.assert_allclose(face_temperature, 1.5, rtol=1e-12)
    np.testing.assert_allclose(system.conserved_to_primitive(exterior)[..., 1], -0.2)


def test_prepared_periodic_halo_wraps_declared_reconstruction_depth() -> None:
    grid = _grid(12, periodic=True)
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    reconstruction = phx.discretization.HighResolutionReconstructionPlan("weno_z")
    boundaries = phx.discretization.FiniteVolumeBoundarySet.periodic(("x",))
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization, reconstruction, boundaries
    ).prepare()
    state = jnp.arange(12.0)[:, None]
    ghosted = halo.ghosted_axis(
        phx.equations.ScalarConservationSystem(
            1,
            lambda value, axis, args: value,
            lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
            system_id="halo-scalar",
        ),
        # ty: ignore[invalid-argument-type]
        0.0,
        state,
        0,
    )

    assert halo.depth_by_axis == (3,)
    np.testing.assert_allclose(ghosted[:3, 0], [9.0, 10.0, 11.0])
    np.testing.assert_allclose(ghosted[-3:, 0], [0.0, 1.0, 2.0])


def test_characteristic_boundaries_return_finite_admissible_states() -> None:
    system = phx.equations.EulerSystem()
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, 1.0]]))

    def target(
        time: Any, primitive: Any, coordinates: Any, normal: Any, args: Any
    ) -> Any:
        del time, primitive, coordinates, normal, args
        return jnp.asarray([1.1, 0.1, 1.05])

    def pressure_target(
        time: Any, primitive: Any, coordinates: Any, normal: Any, args: Any
    ) -> float:
        del time, primitive, coordinates, normal, args
        return 0.95

    inflow = phx.discretization.CharacteristicInflowBoundary(
        target, boundary_id="subsonic-inflow"
    )
    outflow = phx.discretization.CharacteristicOutflowBoundary(
        pressure_target,
        boundary_id="subsonic-outflow",
    )
    arguments = (
        system,
        jnp.asarray(0.0),
        interior,
        jnp.asarray([[0.0]]),
        jnp.asarray([-1.0]),
        0,
        None,
    )
    inflow_state = inflow.exterior_state(*arguments)
    outflow_state = outflow.exterior_state(*arguments)

    assert jnp.all(jnp.isfinite(inflow_state))
    assert jnp.all(jnp.isfinite(outflow_state))
    assert jnp.all(system.admissible(inflow_state))
    assert jnp.all(system.admissible(outflow_state))


def test_characteristic_boundaries_are_axis_independent_for_oblique_normals() -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, -0.1, 1.0]]))
    normal = jnp.asarray([[0.6, 0.8]])

    def target(
        time: Any, primitive: Any, coordinates: Any, outward_normal: Any, args: Any
    ) -> Any:
        del time, primitive, coordinates, outward_normal, args
        return jnp.asarray([1.05, 0.1, 0.05, 0.95])

    boundary = phx.discretization.CharacteristicInflowBoundary(
        target, boundary_id="oblique-inflow"
    )
    first = boundary.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.zeros((1, 2)),
        normal,
        0,
        None,
    )
    second = boundary.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.zeros((1, 2)),
        normal,
        1,
        None,
    )
    np.testing.assert_allclose(first, second, rtol=2.0e-12, atol=2.0e-12)
    assert jnp.all(jnp.isfinite(first))
    assert jnp.all(system.admissible(first))


def test_halo_plan_rejects_insufficient_local_extent() -> None:
    grid = _grid(4, periodic=True)
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    with pytest.raises(ValueError, match="halo depth"):
        phx.discretization.FiniteVolumeHaloPlan(
            discretization,
            phx.discretization.HighResolutionReconstructionPlan("weno_z"),
            phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
        )


def test_viscous_flux_consumes_isothermal_wall_ghost_temperature() -> None:
    grid = _grid(12)
    system = _system()
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    wall = phx.discretization.NoSlipIsothermalWallBoundary(jnp.asarray([0.0]), 2.0)
    boundaries = phx.discretization.FiniteVolumeBoundarySet(
        ("x",),
        (phx.discretization.FiniteVolumeBoundaryPair(wall, wall),),
    )
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization,
        phx.discretization.PiecewiseConstantReconstruction(),
        boundaries,
    ).prepare()
    primitive = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 1.0]), (12, 3))
    state = system.primitive_to_conserved(primitive)
    flux = phx.discretization.ViscousFluxPlan().face_fluxes(
        system,
        # ty: ignore[invalid-argument-type]
        0.0,
        state,
        discretization,
        halo,
    )[0]

    assert flux[0, -1] < 0.0
    assert flux[-1, -1] > 0.0


def test_materialized_halo_contains_mirrored_coordinates_and_layer_states() -> None:
    grid = _grid(8)
    system = _system()
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    wall = phx.discretization.NoSlipAdiabaticWallBoundary(jnp.asarray([0.0]))
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization,
        phx.discretization.HighResolutionReconstructionPlan("weno_z"),
        phx.discretization.FiniteVolumeBoundarySet(
            ("x",),
            (phx.discretization.FiniteVolumeBoundaryPair(wall, wall),),
        ),
    ).prepare()
    velocity = jnp.linspace(0.1, 0.8, 8)
    primitive = jnp.stack((jnp.ones(8), velocity, jnp.ones(8)), axis=-1)
    state = system.primitive_to_conserved(primitive)
    # ty: ignore[invalid-argument-type]
    ghosted = halo.materialize_axis(system, 0.0, state, 0)
    ghost_primitive = system.conserved_to_primitive(ghosted.values)

    assert ghosted.depth == 3
    assert ghosted.values.shape[0] == 14
    assert jnp.all(jnp.diff(ghosted.axis_coordinates) > 0.0)
    np.testing.assert_allclose(ghost_primitive[:3, 1], [-0.3, -0.2, -0.1], atol=1e-12)


def test_prescribed_heat_flux_wall_sets_oriented_energy_flux() -> None:
    grid = _grid(10)
    system = _system()
    discretization = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()

    def heat_target(
        time: Any, interior: Any, coordinates: Any, normal: Any, args: Any
    ) -> float:
        del time, interior, coordinates, normal, args
        return 3.0

    wall = phx.discretization.PrescribedHeatFluxWallBoundary(
        jnp.asarray([0.0]),
        heat_target,
        boundary_id="heat-flux-wall",
    )
    boundaries = phx.discretization.FiniteVolumeBoundarySet(
        ("x",),
        (phx.discretization.FiniteVolumeBoundaryPair(wall, wall),),
    )
    halo = phx.discretization.FiniteVolumeHaloPlan(
        discretization,
        phx.discretization.PiecewiseConstantReconstruction(),
        boundaries,
    ).prepare()
    primitive = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 1.0]), (10, 3))
    state = system.primitive_to_conserved(primitive)
    flux = phx.discretization.ViscousFluxPlan().face_fluxes(
        system,
        # ty: ignore[invalid-argument-type]
        0.0,
        state,
        discretization,
        halo,
    )[0]

    np.testing.assert_allclose(flux[0, -1], -3.0)
    np.testing.assert_allclose(flux[-1, -1], 3.0)


def test_moving_contracts() -> None:
    system = phx.equations.EulerSystem(2)
    interior_primitive = jnp.asarray([[1.3, 0.7, -0.2, 1.1]])
    interior = system.primitive_to_conserved(interior_primitive)
    normal = jnp.asarray([[1.0, 0.0]])
    static_exterior = phx.discretization.SlipWallBoundary().exterior_state(
        system,
        jnp.asarray(0.25),
        interior,
        jnp.zeros((1, 2)),
        normal,
        0,
        None,
    )
    moving = _moving_wall()
    context = _ale_context(moving, [0.0, 0.0], [1.0, 0.0])
    moving_exterior = moving.ale_exterior_state(system, interior, context, 0)

    np.testing.assert_allclose(moving_exterior, static_exterior, rtol=1e-12)
    np.testing.assert_allclose(context.kinematic_defect, 0.0)
    assert jnp.all(context.kinematics_consistent)
    system = phx.equations.EulerSystem(2)
    normal = jnp.asarray([0.6, 0.8])
    tangent = jnp.asarray([-normal[1], normal[0]])
    wall_velocity = jnp.asarray([0.2, -0.1])
    interior_velocity = jnp.asarray([1.1, 0.35])
    interior = system.primitive_to_conserved(
        jnp.asarray([[1.0, interior_velocity[0], interior_velocity[1], 0.9]])
    )
    boundary = _moving_wall()
    context = _ale_context(boundary, wall_velocity, normal)
    exterior = boundary.ale_exterior_state(system, interior, context, 0)
    exterior_velocity = system.conserved_to_primitive(exterior)[0, 1:-1]
    interior_relative = interior_velocity - wall_velocity
    exterior_relative = exterior_velocity - wall_velocity

    np.testing.assert_allclose(
        jnp.dot(exterior_relative, normal),
        -jnp.dot(interior_relative, normal),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        jnp.dot(exterior_relative, tangent),
        jnp.dot(interior_relative, tangent),
        rtol=1e-12,
        atol=1e-12,
    )
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.0, 0.0, 1.0]]))
    boundary = _moving_wall(absolute_tolerance=1.0e-13, relative_tolerance=0.0)
    context = _ale_context(
        boundary,
        [0.3, 0.0],
        [1.0, 0.0],
        grid_velocity=[0.31, 4.0],
    )
    assert not jnp.any(context.kinematics_consistent)
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="normal velocity does not match",
    ):
        exterior = boundary.ale_exterior_state(system, interior, context, 0)
        jax.block_until_ready(exterior)
    euler = phx.equations.EulerSystem(2)
    moving = _moving_wall()
    context = _ale_context(moving, [0.0, 0.0], [1.0, 0.0])
    scalar = phx.equations.ScalarConservationSystem(
        2,
        lambda value, axis, args: value,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="moving-wall-scalar",
    )
    with pytest.raises(TypeError, match="Euler-compatible"):
        moving.ale_exterior_state(scalar, jnp.ones((1, 1)), context, 0)

    interior = euler.primitive_to_conserved(jnp.asarray([[1.0, 0.0, 0.0, 1.0]]))
    unsupported = (
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.zeros(2)),
        phx.discretization.NoSlipIsothermalWallBoundary(jnp.zeros(2), 1.0),
        phx.discretization.PrescribedHeatFluxWallBoundary(
            jnp.zeros(2),
            _heat_flux_provider,
            boundary_id="unsupported-ale-heat",
        ),
    )
    for boundary in unsupported:
        with pytest.raises(ValueError, match="no-slip and thermal"):
            boundary.ale_exterior_state(euler, interior, context, 0)
    system = phx.equations.EulerSystem(2)
    interior_primitive = jnp.asarray([[1.4, 1.1, -0.3, 1.7]])
    interior = system.primitive_to_conserved(interior_primitive)
    boundary = _moving_wall()
    context = _ale_context(boundary, [0.4, 0.2], [1.0, 0.0])
    exterior = boundary.ale_exterior_state(system, interior, context, 0)
    exterior_primitive = system.conserved_to_primitive(exterior)

    np.testing.assert_allclose(exterior_primitive[..., 0], 1.4, rtol=1e-12)
    np.testing.assert_allclose(exterior_primitive[..., 1], -0.3, rtol=1e-12)
    np.testing.assert_allclose(exterior_primitive[..., 2], -0.3, rtol=1e-12)
    np.testing.assert_allclose(exterior_primitive[..., -1], 1.7, rtol=1e-12)
    baseline = _moving_wall()
    changed_provider = _moving_wall(provider_id="different-provider")
    changed_tolerance = _moving_wall(relative_tolerance=2.0e-10)

    assert baseline.boundary_id != changed_provider.boundary_id
    assert baseline.boundary_id != changed_tolerance.boundary_id
    identity = _ale_identity_kwargs(
        topology_epoch_id="topology-epoch:accepted-3",
        geometry_layout_id="geometry-layout:stage",
        geometry_version=19,
        face_block_id="face-block:physical-2",
        motion_plan_id="motion-plan:deforming",
    )
    context = _ale_context(
        _moving_wall(),
        [0.0, 0.0],
        [1.0, 0.0],
        identity=identity,
    )

    assert context.topology_epoch_id == identity["topology_epoch_id"]
    assert context.geometry_layout_id == identity["geometry_layout_id"]
    assert int(context.geometry_version) == int(identity["geometry_version"])
    assert context.face_block_id == identity["face_block_id"]
    assert context.motion_plan_id == identity["motion_plan_id"]


def test_static_slip_wall_rejects_nonzero_conforming_grid_motion() -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, 0.0, 1.0]]))
    context = _ale_context(_moving_wall(), [0.2, 0.0], [1.0, 0.0])

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="Static ALE boundaries require zero",
    ):
        exterior = phx.discretization.SlipWallBoundary().ale_exterior_state(
            system,
            interior,
            context,
            0,
        )
        jax.block_until_ready(exterior)


def test_static_slip_wall_accepts_oblique_ale_normal() -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.7, -0.2, 1.1]]))
    normal = jnp.asarray([0.6, 0.8])
    context = _ale_context(_moving_wall(), [0.0, 0.0], normal)
    boundary = phx.discretization.SlipWallBoundary()

    exterior = boundary.ale_exterior_state(system, interior, context, 0)
    expected = boundary.exterior_state(
        system,
        context.time,
        interior,
        context.face_point,
        context.outward_normal,
        0,
        context.args,
    )

    np.testing.assert_allclose(exterior, expected, rtol=1e-12, atol=1e-12)


def test_conforming_translating_wall_has_zero_relative_mass_flux_and_wall_work() -> None:
    system = phx.equations.EulerSystem(2)
    pressure = 1.6
    wall_velocity = jnp.asarray([-0.4, 0.25])
    normal = jnp.asarray([-1.0, 0.0])
    interior = system.primitive_to_conserved(
        jnp.asarray([[1.2, wall_velocity[0], wall_velocity[1], pressure]])
    )
    boundary = _moving_wall()
    context = _ale_context(boundary, wall_velocity, normal)
    exterior = boundary.ale_exterior_state(system, interior, context, 0)
    physical_flux = system.physical_normal_flux(
        0.5 * (interior + exterior),
        normal[None, :],
    )
    ale_flux = physical_flux - context.grid_normal_velocity[..., None] * 0.5 * (
        interior + exterior
    )

    np.testing.assert_allclose(ale_flux[..., 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        ale_flux[..., 1:3],
        pressure * normal[None, :],
        rtol=1e-12,
        atol=1e-12,
    )
    assert context.wall_normal_velocity.item() > 0.0
    np.testing.assert_allclose(
        ale_flux[..., -1],
        pressure * context.wall_normal_velocity,
        rtol=1e-12,
    )
    assert ale_flux[..., -1].item() > 0.0


def test_ale_boundary_context_rejects_nonfinite_and_mismatched_geometry() -> None:
    boundary = _moving_wall()
    with pytest.raises(ValueError, match="same non-scalar shape"):
        phx.discretization.ALEBoundaryContext(
            face_point=jnp.zeros((1, 2)),
            outward_normal=jnp.asarray([1.0, 0.0]),
            quadrature_grid_velocity=jnp.zeros((1, 2)),
            wall_velocity=jnp.zeros((1, 2)),
            time=0.0,
            args=None,
            **_ale_identity_kwargs(),
            absolute_tolerance=boundary.absolute_tolerance,
            relative_tolerance=boundary.relative_tolerance,
        )
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="must be finite",
    ):
        context = phx.discretization.ALEBoundaryContext(
            face_point=jnp.asarray([[jnp.nan, 0.0]]),
            outward_normal=jnp.asarray([[1.0, 0.0]]),
            quadrature_grid_velocity=jnp.zeros((1, 2)),
            wall_velocity=jnp.zeros((1, 2)),
            time=0.0,
            args=None,
            **_ale_identity_kwargs(),
            absolute_tolerance=boundary.absolute_tolerance,
            relative_tolerance=boundary.relative_tolerance,
        )
        jax.block_until_ready(context.face_point)


@pytest.mark.parametrize(
    ("field", "stale_value"),
    (
        ("topology_epoch_id", "topology-epoch:stale"),
        ("geometry_layout_id", "geometry-layout:stale"),
        ("geometry_version", jnp.asarray(12, dtype=jnp.int32)),
        ("face_block_id", "face-block:stale"),
        ("motion_plan_id", "motion-plan:stale"),
    ),
)
def test_ale_context_rejects_stale_consumer_stage_identity(
    field: Any, stale_value: Any
) -> None:
    identity = _ale_identity_kwargs()
    context = _ale_context(
        _moving_wall(),
        [0.0, 0.0],
        [1.0, 0.0],
        identity=identity,
    )
    consumer_identity = dict(identity)
    consumer_identity[field] = stale_value

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match=field,
    ):
        consumed = context.validate_consumer_identity(
            jnp.ones((1, 4)),
            **consumer_identity,
        )
        jax.block_until_ready(consumed)


def test_ale_context_consumer_version_check_is_jittable() -> None:
    identity = _ale_identity_kwargs(geometry_version=23)
    context = _ale_context(
        _moving_wall(),
        [0.0, 0.0],
        [1.0, 0.0],
        identity=identity,
    )

    @jax.jit
    def consume(geometry_version: Any) -> Any:
        return context.validate_consumer_identity(
            jnp.asarray([[2.0, 3.0]]),
            topology_epoch_id=identity["topology_epoch_id"],
            geometry_layout_id=identity["geometry_layout_id"],
            geometry_version=geometry_version,
            face_block_id=identity["face_block_id"],
            motion_plan_id=identity["motion_plan_id"],
        )

    np.testing.assert_allclose(
        consume(jnp.asarray(23, dtype=jnp.int32)),
        [[2.0, 3.0]],
    )
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="geometry_version",
    ):
        jax.block_until_ready(consume(jnp.asarray(24, dtype=jnp.int32)))


def test_axis_based_reflective_ale_boundary_rejects_oblique_normal() -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, -0.1, 1.0]]))
    context = _ale_context(_moving_wall(), [0.0, 0.0], [0.6, 0.8])
    boundary = _axis_based_ale_boundary("reflective")
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="oblique",
    ):
        exterior = boundary.ale_exterior_state(system, interior, context, 0)
        jax.block_until_ready(exterior)


@pytest.mark.parametrize(
    "kind",
    (
        "reflective",
        "characteristic-inflow",
        "characteristic-outflow",
        "far-field",
    ),
)
def test_axis_aligned_ale_boundary_dispatch_matches_static_parity(kind: Any) -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, -0.1, 1.0]]))
    normal = jnp.asarray([0.0, -1.0])
    context = _ale_context(_moving_wall(), [0.0, 0.0], normal)
    boundary = _axis_based_ale_boundary(kind)

    exterior = boundary.ale_exterior_state(system, interior, context, 1)
    expected = boundary.exterior_state(
        system,
        context.time,
        interior,
        context.face_point,
        context.outward_normal,
        1,
        context.args,
    )

    np.testing.assert_allclose(exterior, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "kind", ("characteristic-inflow", "characteristic-outflow", "far-field")
)
def test_characteristic_ale_boundaries_accept_oblique_normals(kind: Any) -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.2, -0.1, 1.0]]))
    context = _ale_context(_moving_wall(), [0.0, 0.0], [0.6, 0.8])
    boundary = _axis_based_ale_boundary(kind)
    exterior = boundary.ale_exterior_state(system, interior, context, 0)
    assert jnp.all(jnp.isfinite(exterior))
    assert jnp.all(system.admissible(exterior))


def test_moving_slip_wall_is_jittable_and_differentiable_in_wall_speed() -> None:
    system = phx.equations.EulerSystem(2)
    interior = system.primitive_to_conserved(jnp.asarray([[1.0, 0.9, 0.2, 1.0]]))
    normal = jnp.asarray([1.0, 0.0])
    boundary = _moving_wall()

    def reflected_normal_velocity(wall_speed: Any) -> Any:
        wall_velocity = jnp.asarray([wall_speed, 0.0])
        context = _ale_context(boundary, wall_velocity, normal)
        exterior = boundary.ale_exterior_state(system, interior, context, 0)
        return system.conserved_to_primitive(exterior)[0, 1]

    reflected = jax.jit(reflected_normal_velocity)(jnp.asarray(0.3))
    derivative = jax.grad(reflected_normal_velocity)(jnp.asarray(0.3))

    np.testing.assert_allclose(reflected, -0.3, rtol=1e-12)
    np.testing.assert_allclose(derivative, 2.0, rtol=1e-12)


def _two_species_mixture_system() -> phx.equations.HomogeneousMixtureEulerSystem:
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2", "O2"),
        (
            phx.equations.ChemicalPhaseKind.GAS,
            phx.equations.ChemicalPhaseKind.GAS,
        ),
        jnp.asarray((0.0280134, 0.0319988)),
        ("N", "O"),
        jnp.asarray(((2, 0), (0, 2)), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * r_gas,), (2.5 * r_gas,))),
        jnp.asarray((0.0, 0.0)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=3000.0,
    )
    model = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.ZeroResidualHelmholtzTerm(schema),
    )
    return phx.equations.HomogeneousMixtureEulerSystem(model, 2)


def test_characteristic_outflow_preserves_composition_and_hits_pressure_on_mixture() -> (
    None
):
    system = _two_species_mixture_system()
    # Subsonic interior flow with two species.
    interior_prim = jnp.asarray(((0.9, 0.25, 45.0, -10.0, 320.0),))
    interior = system.primitive_to_conserved(interior_prim)
    p_int = float(system.pressure(interior)[0])
    p_out = 0.92 * p_int

    def target_pressure(
        time: Any, primitive: Any, coordinates: Any, normal: Any, args: Any
    ) -> float:
        del time, primitive, coordinates, normal, args
        return p_out

    outflow = phx.discretization.CharacteristicOutflowBoundary(
        target_pressure, boundary_id="mixture-subsonic-outflow"
    )
    exterior = outflow.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.asarray(((1.0, 0.5),)),
        jnp.asarray(((1.0, 0.0),)),
        0,
        None,
    )
    assert jnp.all(jnp.isfinite(exterior))
    assert jnp.all(system.admissible(exterior))
    # Mass fractions are preserved along outgoing contact/entropy waves.
    y_int = interior[..., :2] / system.density(interior)[..., None]
    y_ext = exterior[..., :2] / system.density(exterior)[..., None]
    np.testing.assert_allclose(y_ext, y_int, rtol=1e-10)
    # Linearized subsonic characteristic projection replaces only the incoming (u - c)
    # acoustic wave, shifting pressure halfway toward p_out: p_ext ≈ 0.5 * (p_int + p_out).
    p_ext = float(system.pressure(exterior)[0])
    expected_midpoint = 0.5 * (p_int + p_out)
    assert abs(p_ext - expected_midpoint) < 0.01 * abs(p_int - p_out)

    # Supersonic outflow has no incoming waves, so exterior equals interior exactly.
    super_prim = jnp.asarray(((0.9, 0.25, 600.0, -10.0, 320.0),))
    super_interior = system.primitive_to_conserved(super_prim)
    super_ext = outflow.exterior_state(
        system,
        jnp.asarray(0.0),
        super_interior,
        jnp.asarray(((1.0, 0.5),)),
        jnp.asarray(((1.0, 0.0),)),
        0,
        None,
    )
    np.testing.assert_allclose(super_ext, super_interior, rtol=1e-12, atol=1e-12)

    # When target pressure equals interior pressure, exterior state is exactly interior.
    same_outflow = phx.discretization.CharacteristicOutflowBoundary(
        lambda t, prim, x, n, a: p_int, boundary_id="mixture-matched-outflow"
    )
    matched = same_outflow.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.asarray(((1.0, 0.5),)),
        jnp.asarray(((1.0, 0.0),)),
        0,
        None,
    )
    np.testing.assert_allclose(matched, interior, rtol=1e-12, atol=1e-12)


def test_materialize_full_halo_orders_walls_first_and_wraps_periodic_ogrid_corners() -> (
    None
):
    system = phx.equations.EulerSystem(2)
    # 1. Bounded box: wall on axis 1, extrapolation on axis 0.
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    base = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    mapped = phx.discretization.MappedFiniteVolumePlan(
        base,
        lambda point: jnp.stack((point[0] + 0.25 * point[1], point[1])),
        mapping_id="skewed-box-full-halo",
    ).prepare()
    extrap = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    wall = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.asarray((0.0, 0.0))),
        phx.discretization.ExtrapolationBoundary(),
    )
    halo = phx.discretization.FiniteVolumeHaloPlan(
        mapped,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet(("x", "y"), (extrap, wall)),
    ).prepare()
    prim = jnp.broadcast_to(jnp.asarray((1.0, 0.4, 0.2, 1.0)), mapped.state_shape)
    state = system.primitive_to_conserved(prim)
    full = halo.materialize_full(system, jnp.asarray(0.0), state, depth=1)

    assert isinstance(full, phx.discretization.FiniteVolumeFullHalo)
    assert full.values.shape == (6, 6, 4)
    assert full.physical_centers.shape == (6, 6, 2)
    np.testing.assert_allclose(full.values[full.interior_slices], state, rtol=1e-14)
    # Wall on y=0 was applied FIRST, so corner ghost (0, 0) inherits negated velocity!
    corner_prim = system.conserved_to_primitive(full.values[0, 0])
    np.testing.assert_allclose(corner_prim[1:3], (-0.4, -0.2), atol=1e-12)
    # Corner 4-cell average recovers exact vertex (0.0, 0.0) on skewed box!
    corner_vertex = 0.25 * (
        full.physical_centers[0, 0]
        + full.physical_centers[1, 0]
        + full.physical_centers[0, 1]
        + full.physical_centers[1, 1]
    )
    np.testing.assert_allclose(corner_vertex, (0.0, 0.0), atol=1e-12)

    # 2. O-grid (periodic theta axis 0, no-slip wall on radial inner boundary axis 1).
    ogrid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(8, periodic=True),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("theta", "r"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    obase = phx.discretization.FiniteVolumePlan(
        ogrid, component_names=system.component_names
    ).prepare()
    omapped = phx.discretization.MappedFiniteVolumePlan(
        obase,
        lambda point: jnp.stack(
            (
                (1.0 + point[1]) * jnp.cos(2.0 * jnp.pi * point[0]),
                -(1.0 + point[1]) * jnp.sin(2.0 * jnp.pi * point[0]),
            )
        ),
        mapping_id="ogrid-full-halo",
    ).prepare()
    ohalo = phx.discretization.FiniteVolumeHaloPlan(
        omapped,
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.FiniteVolumeBoundarySet(("theta", "r"), (None, wall)),
    ).prepare()
    theta_idx = jnp.arange(8, dtype=jnp.float64)[:, None]
    o_prim = jnp.stack(
        (
            jnp.ones((8, 4)),
            0.2 + 0.05 * jnp.broadcast_to(theta_idx, (8, 4)),
            jnp.full((8, 4), -0.1),
            jnp.ones((8, 4)),
        ),
        axis=-1,
    )
    o_state = system.primitive_to_conserved(o_prim)
    ofull = ohalo.materialize_full(system, jnp.asarray(0.0), o_state, depth=1)
    # Periodic corner (0, 0) must wrap exactly from upper theta wall-ghost (8, 0)!
    np.testing.assert_allclose(ofull.values[0, 0], ofull.values[8, 0], rtol=1e-13)
    np.testing.assert_allclose(ofull.values[9, 0], ofull.values[1, 0], rtol=1e-13)
    np.testing.assert_allclose(
        ofull.physical_centers[0, 0], ofull.physical_centers[8, 0], rtol=1e-13
    )


def test_characteristic_outflow_peng_robinson_real_gas_hits_target_pressure_and_is_ad_safe() -> (
    None
):
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2",),
        (phx.equations.ChemicalPhaseKind.GAS,),
        jnp.asarray((0.0280134,)),
        ("N",),
        jnp.asarray(((2,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
        provenance="NIST N2 critical constants",
    )
    calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * r_gas,),)),
        jnp.asarray((0.0,)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=2000.0,
    )
    pr_params = phx.equations.PengRobinsonParameters(
        schema.catalog,
        jnp.asarray((126.192,)),
        jnp.asarray((3.3958e6,)),
        jnp.asarray((0.0372,)),
        jnp.zeros((1, 1)),
        provenance="NIST N2 critical constants",
    )
    model = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.PengRobinsonResidualHelmholtzTerm(schema, pr_params),
        maximum_molar_density=5.0e4,
    )
    system = phx.equations.HomogeneousMixtureEulerSystem(model, 1)
    # Supercritical N2: rho = 200 kg/m^3, T = 200 K, subsonic u = 40 m/s.
    interior_prim = jnp.asarray(((200.0, 40.0, 200.0),))
    interior = system.primitive_to_conserved(interior_prim)
    thermo_int = system.recover_thermodynamics(interior).state
    p_int = float(thermo_int.pressure[0])
    s_int = float(thermo_int.molar_entropy[0])
    p_target = 8.325e6

    from phydrax.discretization.finite_volume._physical_boundaries import (
        _outflow_pressure_target_state,
    )

    target_state = _outflow_pressure_target_state(
        system, interior, interior_prim, jnp.asarray(p_target)
    )
    thermo_target = system.recover_thermodynamics(target_state).state
    np.testing.assert_allclose(float(thermo_target.pressure[0]), p_target, rtol=1e-6)
    np.testing.assert_allclose(float(thermo_target.molar_entropy[0]), s_int, rtol=1e-6)

    outflow = phx.discretization.CharacteristicOutflowBoundary(
        lambda t, prim, x, n, a: a["p_out"], boundary_id="pr-n2-outflow"
    )
    ext = outflow.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.asarray(((1.0,),)),
        jnp.asarray(((1.0,),)),
        0,
        {"p_out": jnp.asarray(p_target)},
    )
    assert jnp.all(jnp.isfinite(ext))
    assert jnp.all(system.admissible(ext))
    p_ext = float(system.pressure(ext)[0])
    expected_mid = 0.5 * (p_int + p_target)
    assert abs(p_ext - expected_mid) < 0.02 * abs(p_int - p_target)

    grad_p = jax.grad(
        lambda p_val: jnp.sum(
            outflow.exterior_state(
                system,
                jnp.asarray(0.0),
                interior,
                jnp.asarray(((1.0,),)),
                jnp.asarray(((1.0,),)),
                0,
                {"p_out": p_val},
            )
            ** 2
        )
    )(jnp.asarray(p_target))
    assert jnp.isfinite(grad_p)


def test_degenerate_pole_outward_normal_works_with_characteristic_boundaries() -> None:
    system = phx.equations.EulerSystem(2)
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("r", "theta"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 0.5 * jnp.pi]]))
    ref = phx.discretization.FiniteVolumePlan(
        grid, component_names=system.component_names
    ).prepare()
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref,
        lambda point: jnp.stack(
            (point[0] * jnp.cos(point[1]), point[0] * jnp.sin(point[1]))
        ),
        mapping_id="degenerate-pole-characteristic",
        allow_degenerate_faces=True,
    ).prepare()

    pole_normals = mapped.outward_normal(0, "lower")
    np.testing.assert_allclose(
        jnp.sqrt(jnp.sum(pole_normals * pole_normals, axis=-1)), 1.0, rtol=1e-12
    )

    outflow = phx.discretization.CharacteristicOutflowBoundary(
        lambda t, prim, x, n, a: 1.0, boundary_id="pole-outflow"
    )
    extrap = phx.discretization.ExtrapolationBoundary()
    boundaries = phx.discretization.FiniteVolumeBoundarySet(
        ("r", "theta"),
        (
            phx.discretization.FiniteVolumeBoundaryPair(outflow, extrap),
            phx.discretization.FiniteVolumeBoundaryPair(extrap, extrap),
        ),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.HLLCFluxPlan(),
    )
    compiled = phx.equations.compile_conservation_problem(
        phx.equations.ConservationProblemIR("pole-char", "state", system, boundaries),
        mapped,
        method,
    )
    uniform = system.primitive_to_conserved(
        jnp.broadcast_to(jnp.asarray((1.0, 0.2, 0.1, 1.0)), mapped.state_shape)
    )
    residual = compiled(jnp.asarray(0.0), uniform)
    assert jnp.all(jnp.isfinite(residual))
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
