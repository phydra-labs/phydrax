from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _context(origin: Any = "earth", orientation: Any = "icrf") -> Any:
    astro = phx.applications.astrodynamics
    return astro.AstrodynamicsContext(
        astro.AstrodynamicsScaleContract.si(),
        astro.ReferenceEpoch(astro.TimeInstant(astro.JulianDate(2451545.0, 0.0), "TT")),
        astro.FrameDefinition(origin, orientation, pseudo_inertial=True),
    )


def _provenance(context: Any) -> Any:
    astro = phx.applications.astrodynamics
    return astro.AstrodynamicsDataProvenance(
        producer="test",
        producer_version="1",
        source_id="synthetic",
        checksum="sha256:test",
        license_id="test-data",
        frame_id=context.frame.frame_id,
        epoch_id=context.epoch.epoch_id,
        scale_id=context.scale.scale_id,
        differentiability="constant",
    )


def test_lambert_quarter_circle_and_multirevolution_capacity() -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    result = astro.solve_lambert(
        jnp.asarray([1.0, 0.0, 0.0]),
        jnp.asarray([0.0, 1.0, 0.0]),
        0.5 * jnp.pi,
        1.0,
        context,
        astro.LambertPlan(max_revolutions=1),
    )
    assert result.departure_velocity.shape == (3, 3)
    assert bool(result.valid[0])
    np.testing.assert_allclose(
        result.departure_velocity[0], jnp.asarray([0.0, 1.0, 0.0]), atol=2.0e-9
    )
    np.testing.assert_allclose(
        result.arrival_velocity[0], jnp.asarray([-1.0, 0.0, 0.0]), atol=2.0e-9
    )


def test_typed_array_adapter_converts_values_without_changing_context_semantics() -> None:
    astro = phx.applications.astrodynamics
    assert astro.AstrodynamicsScaleContract is phx.DimensionalScaleContract
    context = _context("earth", "icrf")
    centimeters_per_second = phx.units.derived_unit(
        "cm/s",
        ((phx.units.CENTIMETER, 1), (phx.units.SECOND, -1)),
    )
    state = astro.cartesian_state_from_scaled_arrays(
        jnp.asarray([100.0, 200.0, 300.0]),
        jnp.asarray([200.0, 0.0, -100.0]),
        context,
        position_unit=phx.units.CENTIMETER,
        velocity_unit=centimeters_per_second,
    )
    np.testing.assert_allclose(state.position, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(state.velocity, [2.0, 0.0, -1.0])
    assert state.context.context_id == context.context_id
    assert state.context.frame.frame_id == context.frame.frame_id
    assert state.context.epoch.epoch_id == context.epoch.epoch_id
    assert state.context.epoch.time_scale == "TT"


def test_time_frame_ephemeris_and_third_body_contracts() -> None:
    astro = phx.applications.astrodynamics
    source_context = _context("earth", "icrf")
    target_context = astro.AstrodynamicsContext(
        source_context.scale,
        source_context.epoch,
        astro.FrameDefinition("earth", "rotated", pseudo_inertial=True),
    )
    provenance = _provenance(source_context)
    offset = astro.TimeScaleTransform.tai_to_tt(provenance).apply(jnp.asarray(1.0))
    assert bool(offset.valid)
    np.testing.assert_allclose(offset.relative_seconds, 33.184, atol=1.0e-12)
    bounded = astro.TimeScaleTransform(
        "UTC",
        "TAI",
        jnp.asarray([0.0, 1.0]),
        jnp.asarray([0.0, 0.0]),
        provenance,
        interpolation="linear",
    )
    route = astro.PreparedTimeRoute(
        (bounded, astro.TimeScaleTransform.tai_to_tt(provenance))
    ).apply(jnp.asarray(2.0))
    assert not bool(route.valid)
    assert int(route.status) == int(astro.AstrodynamicsStatus.INVALID_DOMAIN)

    evaluator = astro.ConstantKinematicEvaluator(
        jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    transform = astro.KinematicFrameTransform(
        evaluator,
        source_context.frame,
        target_context.frame,
        transform_id="quarter-turn",
    )
    state = astro.CartesianOrbitState(
        jnp.asarray([1.0, 0.0, 0.0]), jnp.zeros(3), source_context
    )
    rotated, evidence = transform.apply(state, 0.0, target_context)
    restored, _ = transform.apply_inverse(rotated, 0.0, source_context)
    assert bool(evidence.valid)
    np.testing.assert_allclose(restored.position, state.position, atol=1.0e-12)

    kilometer_scale = astro.AstrodynamicsScaleContract(
        phx.units.KILOMETER,
        phx.units.KILOGRAM,
        phx.units.SECOND,
    )
    mismatched_target = astro.AstrodynamicsContext(
        kilometer_scale,
        source_context.epoch,
        target_context.frame,
    )
    with pytest.raises(ValueError, match="matching scale contracts"):
        transform.apply(state, 0.0, mismatched_target)
    mismatched_source = astro.AstrodynamicsContext(
        kilometer_scale,
        source_context.epoch,
        source_context.frame,
    )
    with pytest.raises(ValueError, match="matching scale contracts"):
        transform.apply_inverse(rotated, 0.0, mismatched_source)

    catalog = astro.CelestialBodyCatalog(
        ("sun",), jnp.asarray([1.0]), jnp.asarray([1.0]), source_context
    )
    ephemeris = astro.TabulatedEphemeris(
        jnp.asarray([0.0, 1.0]),
        jnp.asarray([[[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]], [[2.0, 1.0, 0.0, 0.0, 1.0, 0.0]]]),
        catalog,
        provenance,
    )
    sample = ephemeris.evaluate(0.5, 0)
    third_body = astro.ThirdBodyGravity(ephemeris, 0).evaluate(
        0.5, jnp.asarray([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert bool(sample.valid)
    assert bool(third_body.valid)


def test_sgp4_adapter_preserves_teme_utc_context_while_converting_units() -> None:
    astro = phx.applications.astrodynamics

    class Satrec:
        @staticmethod
        def sgp4(day: Any, fraction: Any) -> Any:
            del day, fraction
            return 0, (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)

    context = astro.AstrodynamicsContext(
        astro.AstrodynamicsScaleContract.si(),
        astro.ReferenceEpoch(
            astro.TimeInstant(astro.JulianDate(2451545.0), "UTC"),
            continuous=False,
        ),
        astro.FrameDefinition("earth", "TEME", pseudo_inertial=True),
    )
    trajectory = astro.trajectory_from_sgp4(
        Satrec(),
        jnp.asarray([2451545.0, 2451545.0]),
        jnp.asarray([0.0, 1.0 / 86400.0]),
        context,
    )
    np.testing.assert_allclose(trajectory.times, [0.0, 1.0])
    np.testing.assert_allclose(trajectory.states[0, :3], [1000.0, 2000.0, 3000.0])
    np.testing.assert_allclose(trajectory.states[0, 3:], [4000.0, 5000.0, 6000.0])
    assert trajectory.context.context_id == context.context_id
    assert trajectory.context.epoch.time_scale == "UTC"
    np.testing.assert_array_equal(trajectory.provider_status, [0, 0])

    class ErrorSatrec:
        @staticmethod
        def sgp4(day: Any, fraction: Any) -> Any:
            del day
            error = 1 if fraction == 0.0 else 6
            return error, (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)

    provider_failures = astro.trajectory_from_sgp4(
        ErrorSatrec(),
        jnp.asarray([2451545.0, 2451545.0]),
        jnp.asarray([0.0, 1.0 / 86400.0]),
        context,
    )
    np.testing.assert_array_equal(provider_failures.provider_status, [1, 6])
    np.testing.assert_array_equal(
        provider_failures.status,
        [
            int(astro.AstrodynamicsStatus.NO_SOLUTION),
            int(astro.AstrodynamicsStatus.NO_SOLUTION),
        ],
    )
    with pytest.raises(ValueError, match="finite"):
        astro.trajectory_from_sgp4(
            Satrec(),
            jnp.asarray([jnp.nan]),
            jnp.asarray([0.0]),
            context,
        )

    class NonfiniteSatrec:
        @staticmethod
        def sgp4(day: Any, fraction: Any) -> Any:
            del day, fraction
            return 0, (jnp.nan, 2.0, 3.0), (4.0, 5.0, 6.0)

    invalid = astro.trajectory_from_sgp4(
        NonfiniteSatrec(),
        jnp.asarray([2451545.0]),
        jnp.asarray([0.0]),
        context,
    )
    assert not bool(invalid.valid[0])
    assert int(invalid.status[0]) == int(astro.AstrodynamicsStatus.NONFINITE_INPUT)
    noninertial = astro.AstrodynamicsContext(
        context.scale,
        context.epoch,
        astro.FrameDefinition("earth", "TEME", pseudo_inertial=False),
    )
    with pytest.raises(ValueError, match="Earth-TEME UTC"):
        astro.trajectory_from_sgp4(
            Satrec(),
            jnp.asarray([2451545.0]),
            jnp.asarray([0.0]),
            noninertial,
        )


def test_direct_nbody_and_cr3bp_invariants() -> None:
    astro = phx.applications.astrodynamics
    context = _context("barycenter")
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0, 1]), jnp.asarray([1.0, 1.0]), ambient_dimension=3
    ).prepare()
    gravity = astro.DirectNBodyGravityPlan(particles, context)
    state = astro.NBodyState(
        jnp.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        jnp.asarray([[0.0, -0.7, 0.0], [0.0, 0.7, 0.0]]),
        particles,
        context,
    )
    evaluation = gravity.evaluate(state.position)
    assert bool(evaluation.valid)
    np.testing.assert_allclose(evaluation.net_internal_force, 0.0, atol=1.0e-14)
    rollout = astro.NBodyPropagationPlan(gravity, jnp.linspace(0.0, 0.1, 5)).rollout(
        state
    )
    assert bool(rollout.successful)
    assert float(jnp.max(jnp.abs(rollout.energy - rollout.energy[0]))) < 1.0e-5
    near_plan = astro.NearlyKeplerianPlan(
        1.0,
        jnp.asarray([1.0e-3]),
        jnp.linspace(0.0, 0.2, 5),
        context,
    )
    near_result = near_plan.rollout(
        astro.NearlyKeplerianState(
            jnp.asarray([[1.0, 0.0, 0.0]]),
            jnp.asarray([[0.0, 1.0, 0.0]]),
            context,
        )
    )
    assert bool(near_result.successful)
    assert bool(jnp.all(near_result.valid))

    cr3bp = astro.CR3BPSystem(0.01)
    points = cr3bp.lagrange_points()
    assert bool(jnp.all(points.valid))
    for point in points.points:
        # ty: ignore[invalid-argument-type]
        derivative = cr3bp.vector_field(0.0, jnp.concatenate((point, jnp.zeros(3))))
        np.testing.assert_allclose(derivative, 0.0, atol=2.0e-10)


def test_spacecraft_burn_and_measurement_adapters() -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0]), jnp.asarray([2.0]), ambient_dimension=3
    ).prepare()
    bodies = phx.discretization.particle.RigidBodySetPlan(
        jnp.asarray([0]), jnp.eye(3)[None]
    ).prepare(particles)
    kinematics = bodies.kinematics(
        jnp.zeros((1, 3)),
        jnp.zeros((1, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]]),
        jnp.zeros((1, 3)),
    )
    burn = astro.FiniteBurnPlan(
        jnp.asarray([1.0, 0.0, 0.0]),
        maximum_thrust=2.0,
        specific_impulse=300.0,
        burn_id="main",
    ).evaluate(kinematics, 0.5)
    assert bool(burn.valid)
    np.testing.assert_allclose(burn.thrust, 1.0)
    mass_state, mass_valid = astro.deplete_propellant(
        astro.VariableMassSpacecraftState(kinematics, jnp.asarray([1.0])),
        burn,
        1.0,
    )
    assert bool(mass_valid)
    np.testing.assert_allclose(
        mass_state.propellant_mass,
        jnp.asarray([1.0]) - burn.mass_flow_rate,
    )

    measurements = astro.OrbitMeasurementPlan(
        "range_rate",
        jnp.asarray([0.0]),
        jnp.zeros((1, 3)),
        jnp.zeros((1, 3)),
        jnp.eye(1),
        context,
        measurement_id="range-rate",
    ).evaluate(jnp.asarray([[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]]))
    assert bool(measurements.valid[0])
    np.testing.assert_allclose(measurements.predicted[0, 0], 2.0)
    np.testing.assert_allclose(measurements.jacobian[0, 0, 3], 1.0)


def test_environment_force_parameters_are_finite_physical_and_identity_defining() -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    atmosphere = astro.ExponentialAtmosphere(1.0, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        astro.AtmosphericDrag(
            atmosphere,
            context,
            drag_coefficient=2.0,
            area_to_mass=1.0,
            angular_velocity=(jnp.nan, 0.0, 0.0),
        )
    first = astro.AtmosphericDrag(
        atmosphere,
        context,
        drag_coefficient=1.0,
        area_to_mass=1.0,
    )
    second = astro.AtmosphericDrag(
        atmosphere,
        context,
        drag_coefficient=2.0,
        area_to_mass=1.0,
    )
    assert first.force_id != second.force_id

    eclipse = astro.EclipseGeometry(jnp.asarray(1.0), jnp.asarray(1.0))
    with pytest.raises(ValueError, match="finite and physical"):
        astro.SolarRadiationPressure(
            lambda time, args: jnp.asarray([10.0, 0.0, 0.0]),
            lambda time, args: jnp.zeros(3),
            eclipse,
            context,
            reference_pressure=-1.0,
            source_provider_id="source",
            occulting_provider_id="occulter",
        )


def _gravity_reference(
    position: np.ndarray, masses: np.ndarray, active: np.ndarray, softening: float
) -> tuple[np.ndarray, float, float]:
    acceleration = np.zeros_like(position)
    potential = 0.0
    minimum = np.inf
    for i in range(masses.size):
        for j in range(masses.size):
            if i == j or not (active[i] and active[j]):
                continue
            displacement = position[j] - position[i]
            squared = np.dot(displacement, displacement)
            minimum = min(minimum, np.sqrt(squared))
            acceleration[i] += masses[j] * displacement / (squared + softening**2) ** 1.5
            if i < j:
                potential -= masses[i] * masses[j] / np.sqrt(squared + softening**2)
    return acceleration, potential, minimum


@pytest.mark.parametrize("count", [3, 8, 16])
@pytest.mark.parametrize("softening", [0.0, 0.07])
@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_direct_gravity_matches_independent_pairs(
    count: int, softening: float, chunk: int
) -> None:
    astro = phx.applications.astrodynamics
    position = np.random.default_rng(count).normal(size=(count, 3))
    masses = np.linspace(0.5, 1.5, count)
    active = np.arange(count) < count - 1
    particles = phx.discretization.particle.ParticleSetPlan(
        np.arange(count), masses, ambient_dimension=3, active_mask=active
    ).prepare()
    expected, potential, minimum = _gravity_reference(position, masses, active, softening)
    plan = astro.DirectNBodyGravityPlan(
        particles, _context(), softening=softening, target_chunk_size=chunk
    )
    result = plan.evaluate(position)
    assert bool(result.valid)
    assert int(result.status) == int(astro.AstrodynamicsStatus.SUCCESS)
    np.testing.assert_allclose(result.acceleration, expected, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(result.potential_energy, potential, rtol=2e-12)
    np.testing.assert_allclose(result.minimum_pair_distance, minimum, rtol=2e-12)
    np.testing.assert_allclose(
        result.net_internal_force, np.sum(masses[:, None] * expected, axis=0), atol=2e-13
    )
    assert result.plan_id == plan.plan_id


@pytest.mark.parametrize("count", [3, 8, 16])
@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_near_kepler_gravity_matches_independent_pairs(count: int, chunk: int) -> None:
    astro = phx.applications.astrodynamics
    position = np.random.default_rng(count).normal(size=(count, 3))
    masses = np.linspace(1e-4, 2e-4, count)
    expected, _, minimum = _gravity_reference(
        position, masses, np.ones(count, dtype=np.bool_), 0.0
    )
    expected -= np.sum(
        masses[:, None] * position / np.linalg.norm(position, axis=1)[:, None] ** 3,
        axis=0,
    )
    plan = astro.NearlyKeplerianPlan(
        1.0, masses, jnp.asarray([0.0, 0.01]), _context(), target_chunk_size=chunk
    )
    acceleration, actual_minimum, valid = plan._perturbation(jnp.asarray(position))
    assert bool(valid)
    np.testing.assert_allclose(acceleration, expected, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(actual_minimum, minimum, rtol=2e-12)


@pytest.mark.parametrize("softening,threshold", [(0.0, 0.0), (0.1, 0.01)])
def test_direct_gravity_collision_rolls_back(softening: float, threshold: float) -> None:
    astro = phx.applications.astrodynamics
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0, 1]), jnp.asarray([1.0, 1.0]), ambient_dimension=3
    ).prepare()
    context = _context()
    plan = astro.DirectNBodyGravityPlan(
        particles, context, softening=softening, collision_distance=threshold
    )
    position = jnp.zeros((2, 3))
    evaluation = plan.evaluate(position)
    assert not bool(evaluation.valid)
    assert bool(evaluation.collision)
    assert int(evaluation.status) == int(astro.AstrodynamicsStatus.COLLISION)
    assert bool(jnp.isnan(evaluation.potential_energy))
    np.testing.assert_array_equal(evaluation.acceleration, 0.0)
    rollout = astro.NBodyPropagationPlan(plan, jnp.asarray([0.0, 0.01, 0.02])).rollout(
        astro.NBodyState(position, position, particles, context)
    )
    assert not bool(rollout.successful)
    np.testing.assert_array_equal(rollout.positions, 0.0)


def test_gravity_chunk_policy_records_execution_identity() -> None:
    astro = phx.applications.astrodynamics
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0, 1]), jnp.asarray([1.0, 1.0]), ambient_dimension=3
    ).prepare()
    context = _context()
    assert (
        astro.DirectNBodyGravityPlan(particles, context, target_chunk_size=1).plan_id
        != astro.DirectNBodyGravityPlan(particles, context, target_chunk_size=7).plan_id
    )
    assert (
        astro.NearlyKeplerianPlan(
            1.0,
            jnp.asarray([0.001]),
            jnp.asarray([0.0, 0.01]),
            context,
            target_chunk_size=1,
        ).plan_id
        != astro.NearlyKeplerianPlan(
            1.0,
            jnp.asarray([0.001]),
            jnp.asarray([0.0, 0.01]),
            context,
            target_chunk_size=7,
        ).plan_id
    )


@pytest.mark.parametrize("chunk", [0, -1])
def test_gravity_refuses_nonpositive_chunks(chunk: int) -> None:
    astro = phx.applications.astrodynamics
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0]), jnp.asarray([1.0]), ambient_dimension=3
    ).prepare()
    with pytest.raises(ValueError, match="positive"):
        astro.DirectNBodyGravityPlan(particles, _context(), target_chunk_size=chunk)
    with pytest.raises(ValueError, match="positive"):
        astro.NearlyKeplerianPlan(
            1.0,
            jnp.asarray([0.001]),
            jnp.asarray([0.0, 0.01]),
            _context(),
            target_chunk_size=chunk,
        )


def test_near_kepler_collision_reports_failed_rollout() -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    position = jnp.asarray([[1.0, 0.0, 0.0], [1.01, 0.0, 0.0]])
    plan = astro.NearlyKeplerianPlan(
        1.0,
        jnp.asarray([1e-8, 1e-8]),
        jnp.asarray([0.0, 0.01]),
        context,
        close_approach_distance=0.1,
    )
    _, minimum, valid = plan._perturbation(position)
    assert not bool(valid)
    np.testing.assert_allclose(minimum, 0.01, atol=1e-15)
    result = plan.rollout(
        astro.NearlyKeplerianState(position, jnp.zeros_like(position), context)
    )
    assert not bool(result.successful)
    assert not bool(jnp.any(result.valid))


@pytest.mark.parametrize("budget", [1, 6 * 5 * 8 * 4, 6 * 5 * 8 * 5])
def test_gravity_workspace_boundary_matches_full_tile(budget: int) -> None:
    astro = phx.applications.astrodynamics
    positions = jnp.asarray(np.random.default_rng(7).normal(size=(5, 3)))
    masses = jnp.linspace(0.001, 0.005, 5)
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.arange(5), masses, ambient_dimension=3
    ).prepare()
    bounded = astro.DirectNBodyGravityPlan(
        particles, _context(), softening=0.1, pair_workspace_bytes=budget
    ).evaluate(positions)
    full = astro.DirectNBodyGravityPlan(
        particles,
        _context(),
        softening=0.1,
        target_chunk_size=5,
        pair_workspace_bytes=1,
    ).evaluate(positions)
    np.testing.assert_allclose(bounded.acceleration, full.acceleration, rtol=1e-13)
    np.testing.assert_allclose(
        bounded.potential_energy, full.potential_energy, rtol=1e-13
    )
    np.testing.assert_array_equal(
        bounded.minimum_pair_distance, full.minimum_pair_distance
    )
    bounded_near = astro.NearlyKeplerianPlan(
        1.0,
        masses,
        jnp.asarray([0.0, 0.01]),
        _context(),
        pair_workspace_bytes=budget,
    )._perturbation(positions)
    full_near = astro.NearlyKeplerianPlan(
        1.0,
        masses,
        jnp.asarray([0.0, 0.01]),
        _context(),
        target_chunk_size=5,
        pair_workspace_bytes=1,
    )._perturbation(positions)
    for actual, expected in zip(bounded_near, full_near, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_gravity_refuses_invalid_workspace_budget(budget: int) -> None:
    astro = phx.applications.astrodynamics
    particles = phx.discretization.particle.ParticleSetPlan(
        jnp.asarray([0]), jnp.asarray([1.0]), ambient_dimension=3
    ).prepare()
    error = (
        TypeError
        if isinstance(budget, bool) or not isinstance(budget, int)
        else ValueError
    )
    with pytest.raises(error, match="pair_workspace_bytes"):
        astro.DirectNBodyGravityPlan(particles, _context(), pair_workspace_bytes=budget)
    with pytest.raises(error, match="pair_workspace_bytes"):
        astro.NearlyKeplerianPlan(
            1.0,
            jnp.asarray([0.001]),
            jnp.asarray([0.0, 0.01]),
            _context(),
            pair_workspace_bytes=budget,
        )
