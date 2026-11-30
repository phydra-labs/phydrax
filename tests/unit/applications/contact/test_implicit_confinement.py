#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for continuous-support vessel confinement geometry and implicit contact."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.applications.contact import (
    ImplicitConfinementContactPlan,
    ImplicitConfinementReason,
    ImplicitConfinementStepResult,
)
from phydrax.discretization.contact import (
    CollisionFeatureKind,
    CollisionFeaturePolicy,
    ConfinementWitnessEvaluation,
    ConfinementWitnessReason,
    ContactGuaranteeLevel,
    ContinuousSupportConfinementWitnessPlan,
    VesselConfinementGeometry,
)
from phydrax.discretization.particle import (
    ParticleSetPlan,
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
    RigidImplicitResistanceStepPlan,
)
from phydrax.geometry import (
    Capsule,
    CompiledGeometry,
    HelicalFilament,
    HelicalScrew,
    PreparedSurfaceDiscretization,
    Sphere,
    SurfaceQuadraturePlan,
    VesselLumen,
)


def _quat_from_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> Array:
    axis_arr = np.asarray(axis, dtype=np.float64)
    axis_arr = axis_arr / float(np.linalg.norm(axis_arr))
    half = 0.5 * angle_rad
    w = math.cos(half)
    xyz = math.sin(half) * axis_arr
    q = np.asarray((w, xyz[0], xyz[1], xyz[2]), dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return jnp.asarray(q, dtype=jnp.float64)


def _make_single_body_set(
    mass: float, inertia_diag: tuple[float, float, float]
) -> PreparedRigidBodySet:
    particles = ParticleSetPlan(
        np.asarray([0], dtype=np.int64),
        np.asarray([mass], dtype=np.float64),
        ambient_dimension=3,
    ).prepare()
    inertia = np.diag(np.asarray(inertia_diag, dtype=np.float64))[None, :, :]
    plan = RigidBodySetPlan(np.asarray([0], dtype=np.int32), inertia)
    return plan.prepare(particles)


def _make_straight_vessel(
    radius_m: float = 1.0e-3,
    *,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    length_m: float = 2.0e-2,
) -> VesselConfinementGeometry:
    lumen = VesselLumen(
        "straight-cylinder",
        radius=radius_m,
        length=length_m,
        axis=axis,
        center=(0.0, 0.0, 0.0),
    ).compile()
    return VesselConfinementGeometry(lumen)


def _make_helical_screw(
    *,
    radius_m: float = 3.0e-4,
    length_m: float = 1.6e-3,
    modulation: float = 0.25,
    wavenumber: float = 0.45,
    spacing_m: float = 2.2e-4,
    contact_group_count: int = 12,
) -> tuple[CompiledGeometry, PreparedSurfaceDiscretization]:
    screw = HelicalScrew(
        radius=radius_m,
        length=length_m,
        normalized_wavenumber=wavenumber,
        modulation=modulation,
        starts=3,
        center=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0, 0.0),
    ).compile()
    disc = SurfaceQuadraturePlan(
        spacing_m,
        mode="parametric-rings",
        contact_group_count=contact_group_count,
    ).prepare(screw)
    return screw, disc


def _make_sphere(
    radius_m: float = 2.5e-4,
    *,
    spacing_m: float = 1.5e-4,
    contact_group_count: int = 8,
) -> tuple[CompiledGeometry, PreparedSurfaceDiscretization]:
    """Zero-length Capsule is an exact sphere with strict_jax-clean BoundaryAtlas."""
    sphere = Capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, radius_m).compile()
    disc = SurfaceQuadraturePlan(
        spacing_m,
        mode="parametric-rings",
        contact_group_count=contact_group_count,
    ).prepare(sphere)
    return sphere, disc


def _make_capsule(
    *,
    radius_m: float = 2.0e-4,
    length_m: float = 1.0e-3,
    spacing_m: float = 1.8e-4,
    contact_group_count: int = 10,
) -> tuple[CompiledGeometry, PreparedSurfaceDiscretization]:
    capsule = Capsule(
        (0.0, 0.0, -0.5 * length_m),
        (0.0, 0.0, 1.0),
        length_m,
        radius_m,
    ).compile()
    disc = SurfaceQuadraturePlan(
        spacing_m,
        mode="parametric-rings",
        contact_group_count=contact_group_count,
    ).prepare(capsule)
    return capsule, disc


def _iso_compliance(trans_c: float, rot_c: float) -> Array:
    return jnp.diag(
        jnp.asarray([trans_c, trans_c, trans_c, rot_c, rot_c, rot_c], dtype=jnp.float64)
    )


@pytest.mark.strict_jax
def test_vessel_confinement_geometry_signs_curvatures_and_curved_lumen() -> None:
    radius = 1.0e-3
    vessel = _make_straight_vessel(radius)
    assert vessel.ambient_dimension == 3
    assert vessel.guarantee_level == ContactGuaranteeLevel.ANALYTIC_CONSERVATIVE

    pts = jnp.asarray(
        [
            [0.4e-3, 0.0, 0.0],
            [1.0e-3, 0.0, 0.0],
            [1.2e-3, 0.0, 0.0],
            [0.0, -0.5e-3, 0.2e-3],
        ],
        dtype=jnp.float64,
    )
    cl = vessel.clearance(pts)
    sd = vessel.signed_distance(pts)
    np.testing.assert_allclose(cl, sd, atol=1.0e-15)
    np.testing.assert_allclose(cl, [0.6e-3, 0.0, -0.2e-3, 0.5e-3], atol=1.0e-14)

    n_out = vessel.wall_outward_normal(pts)
    n_in = vessel.wall_inward_normal(pts)
    np.testing.assert_allclose(n_in, -n_out, atol=1.0e-15)
    np.testing.assert_allclose(vessel.normal(pts), n_in, atol=1.0e-15)
    np.testing.assert_allclose(
        n_in,
        [[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        atol=1.0e-14,
    )

    ev = vessel.evaluate(pts)
    assert bool(ev.successful)
    np.testing.assert_allclose(
        ev.closest_point,
        [
            [1.0e-3, 0.0, 0.0],
            [1.0e-3, 0.0, 0.0],
            [1.0e-3, 0.0, 0.0],
            [0.0, -1.0e-3, 0.2e-3],
        ],
        atol=1.0e-14,
    )

    curv = vessel.principal_curvatures(pts)
    assert curv.shape == (4, 2)
    np.testing.assert_allclose(curv[:, 0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(curv[:, 1], 1.0 / radius, rtol=1.0e-12)

    lower, upper = vessel.bounds()
    np.testing.assert_allclose(lower[:2], [-radius, -radius], atol=1.0e-15)
    np.testing.assert_allclose(upper[:2], [radius, radius], atol=1.0e-15)

    # Curved spline lumen
    ctrl = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0e-3],
            [0.8e-3, 0.0, 4.0e-3],
            [1.6e-3, 0.0, 6.0e-3],
        ],
        dtype=np.float64,
    )
    curved = VesselConfinementGeometry(
        VesselLumen("curved-spline", radius=0.8e-3, centerline_points=ctrl).compile()
    )
    q_pts = jnp.asarray(
        [[0.2e-3, 0.1e-3, 1.5e-3], [2.5e-3, 0.0, 1.5e-3]], dtype=jnp.float64
    )
    c_cl = curved.clearance(q_pts)
    assert float(c_cl[0]) > 0.0
    assert float(c_cl[1]) < 0.0
    c_curv = curved.principal_curvatures(q_pts)
    assert c_curv.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(c_curv)))

    # Validation refusals
    sphere_geom = Sphere((0.0, 0.0, 0.0), 1.0e-3).compile()
    with pytest.raises(TypeError, match="VesselLumen"):
        VesselConfinementGeometry(sphere_geom)

    bad_policy = CollisionFeaturePolicy(
        np.asarray([0], dtype=np.int64),
        np.asarray([int(CollisionFeatureKind.VERTEX)], dtype=np.int32),
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        patch_ids=0,
        provenance_id="bad-vertex-policy",
    )
    with pytest.raises(ValueError, match="one analytic feature"):
        VesselConfinementGeometry(vessel.vessel, feature_policy=bad_policy)


@pytest.mark.strict_jax
def test_sample_fallback_for_geometry_without_support_map() -> None:
    vessel = _make_straight_vessel(radius_m=1.0e-3)
    filament = HelicalFilament(
        helix_radius=2.5e-4,
        pitch=6.0e-4,
        turns=1.5,
        wire_radius=6.0e-5,
    ).compile()
    disc = SurfaceQuadraturePlan(
        1.2e-4, mode="parametric-rings", contact_group_count=8
    ).prepare(filament)
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        filament, disc, vessel, margin_m=0.0, activation_distance_m=1.0e-5
    )

    ev = witness_plan.evaluate(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
    )
    assert isinstance(ev, ConfinementWitnessEvaluation)
    assert bool(ev.held_by_samples)
    assert not bool(ev.support_short)
    assert not bool(ev.touching)
    assert bool(ev.admissibility.globally_eligible)
    # Outer radial reach is helix_radius + wire_radius = 0.31 mm inside 1.0 mm vessel.
    assert float(ev.min_gap_m) > 0.65e-3

    # Verify kinematics bridge preserves rotational point velocity
    batch = witness_plan.to_contact_kinematics_batch(
        ev,
        jnp.asarray([1.0e-2, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 5.0], dtype=jnp.float64),
        jnp.asarray(1.0e-3, dtype=jnp.float64),
    )
    assert bool(batch.finite)
    assert bool(jnp.all(batch.valid))
    np.testing.assert_allclose(batch.gap, ev.gaps, atol=1.0e-15)


@pytest.mark.strict_jax
@pytest.mark.parametrize("law", ["inelastic-cone", "coulomb-cone", "smooth-barrier"])
def test_free_body_far_from_wall_steps_identically_to_unconstrained(law: str) -> None:
    vessel = _make_straight_vessel(radius_m=2.0e-3)
    sphere, disc = _make_sphere(radius_m=2.5e-4)
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        sphere, disc, vessel, margin_m=1.0e-5, activation_distance_m=1.0e-5
    )
    friction = 0.0 if law == "inelastic-cone" else 0.3
    contact_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law=law,  # ty: ignore[invalid-argument-type]
        friction_coefficient=friction,
        barrier_stiffness=1.0e-2,
        barrier_activation_m=1.0e-4,
    )

    x0 = jnp.asarray([1.0e-4, -1.5e-4, 0.0], dtype=jnp.float64)
    q0 = _quat_from_axis_angle((0.0, 1.0, 0.0), 0.35)
    v_free = jnp.asarray([2.0e-2, -1.5e-2, 3.0e-2, 1.5, -2.0, 3.5], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    start_kin = RigidBodyKinematics(x0, v_free[:3], q0, v_free[3:])
    compliance = _iso_compliance(1.0e5, 1.0e12)

    result = contact_plan.resolve_step(start_kin, v_free, compliance, dt)
    assert isinstance(result, ImplicitConfinementStepResult)
    np.testing.assert_array_equal(result.contact_impulse_6, np.zeros(6, dtype=np.float64))
    assert not bool(result.touching)
    assert not bool(result.unconverged)
    assert not bool(result.held_by_samples)
    assert not bool(result.support_short)
    assert bool(result.admissibility.globally_eligible)
    np.testing.assert_array_equal(result.kinematics.velocity, v_free[:3])
    np.testing.assert_array_equal(result.kinematics.angular_velocity, v_free[3:])
    np.testing.assert_array_equal(result.kinematics.position, x0 + dt * v_free[:3])


@pytest.mark.strict_jax
def test_tilted_helical_screw_in_narrow_lumen_couples_rotation_via_implicit_compliance() -> (
    None
):
    """MIME-ANO-131: tilted HelicalScrew couples wall impulse into rotation via (M/dt + R)^-1."""
    vessel = _make_straight_vessel(radius_m=6.8e-4)
    screw, disc = _make_helical_screw(
        radius_m=2.6e-4,
        length_m=1.6e-3,
        modulation=0.25,
        wavenumber=0.45,
        spacing_m=2.2e-4,
        contact_group_count=12,
    )
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        screw, disc, vessel, margin_m=1.0e-5, activation_distance_m=1.0e-5
    )
    contact_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="inelastic-cone",
        friction_coefficient=0.0,
        position_projection_passes=2,
        velocity_tolerance=1.0e-8,
        pgs_iterations=40,
    )

    # Tilt screw axis (body x) 68 deg from +x toward +z so top tip sits close to +x wall.
    q0 = _quat_from_axis_angle((0.0, -1.0, 0.0), math.radians(68.0))
    # Place center so the tilted top crest is right near the +x wall (gap ~ 5 um).
    ev_origin = witness_plan.evaluate(jnp.zeros((3,), dtype=jnp.float64), q0)
    assert not bool(ev_origin.held_by_samples)
    assert float(ev_origin.min_gap_m) > 0.0
    shift_x = float(ev_origin.min_gap_m) - 5.0e-6
    x0 = jnp.asarray([shift_x, 0.0, 0.0], dtype=jnp.float64)

    mass = 5.0e-10
    inertia_diag = (2.0e-17, 1.2e-16, 1.2e-16)
    bodies = _make_single_body_set(mass, inertia_diag)
    r_mat = jnp.diag(
        jnp.asarray(
            [1.2e-5, 1.2e-5, 1.0e-5, 4.0e-12, 8.0e-12, 8.0e-12], dtype=jnp.float64
        )
    )
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)
    start_kin = bodies.kinematics(
        x0[None, :],
        jnp.asarray([[0.05, 0.0, 0.0]], dtype=jnp.float64),
        q0[None, :],
        jnp.zeros((1, 3), dtype=jnp.float64),
    )

    implicit_plan = RigidImplicitResistanceStepPlan(
        bodies, regime="inertial-implicit", use_midpoint_gyroscopic=False
    )
    compliance_op = implicit_plan.effective_compliance_operator(start_kin, r_mat, dt)
    compliance_dense = jax.vmap(compliance_op.mv)(jnp.eye(6, dtype=jnp.float64)).T

    # Drive tilted screw strongly into the +x wall.
    v_free = jnp.asarray([0.08, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    res_op = jax.jit(lambda k, v: contact_plan.resolve_step(k, v, compliance_op, dt))(
        start_kin, v_free
    )
    res_dense = jax.jit(
        lambda k, v: contact_plan.resolve_step(k, v, compliance_dense, dt)
    )(start_kin, v_free)

    assert bool(res_op.touching)
    assert not bool(res_op.unconverged)
    assert not bool(res_op.held_by_samples)
    assert bool(res_op.admissibility.globally_eligible)
    assert float(res_op.min_gap_m) >= -1.0e-9
    assert float(res_op.complementarity_residual) <= 1.0e-8

    # Contact impulse must push in -x and induce rotational torque around y!
    assert float(res_op.contact_impulse_6[0]) < 0.0
    assert abs(float(res_op.contact_impulse_6[4])) > 0.0
    assert abs(float(res_op.kinematics.angular_velocity[0, 1])) > 1.0e-2
    # Operator and dense compliance routes must match to high precision.
    np.testing.assert_allclose(
        res_op.contact_impulse_6, res_dense.contact_impulse_6, rtol=1.0e-10, atol=1.0e-18
    )
    np.testing.assert_allclose(
        res_op.kinematics.position, res_dense.kinematics.position, atol=1.0e-14
    )
    np.testing.assert_allclose(
        res_op.kinematics.orientation, res_dense.kinematics.orientation, atol=1.0e-13
    )


@pytest.mark.strict_jax
def test_helical_crest_smooth_sliding_without_polygonal_ratcheting() -> None:
    """Rotating a HelicalScrew along a tube wall glides smoothly on continuous support."""
    vessel_radius = 1.0e-3
    screw_radius = 3.0e-4
    modulation = 0.25
    r_crest = screw_radius * (1.0 + modulation)
    vessel = _make_straight_vessel(radius_m=vessel_radius, axis=(1.0, 0.0, 0.0))
    screw, disc = _make_helical_screw(
        radius_m=screw_radius,
        length_m=1.6e-3,
        modulation=modulation,
        wavenumber=0.45,
        spacing_m=2.6e-4,
        contact_group_count=12,
    )
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        screw, disc, vessel, margin_m=0.0, activation_distance_m=1.0e-5
    )

    # Offset screw radially along +y so outermost helical crest is 15 um from wall.
    target_gap = 1.5e-5
    offset_y = vessel_radius - r_crest - target_gap
    pos = jnp.asarray([0.0, offset_y, 0.0], dtype=jnp.float64)

    eval_jit = jax.jit(lambda p, q: witness_plan.evaluate(p, q))
    angles = np.linspace(0.0, 2.0 * math.pi / 3.0, 19)
    support_gaps: list[float] = []
    sample_gaps: list[float] = []

    surface = disc.evaluate(screw)
    cand_body = surface.force_points[disc.convex_hull_candidates]
    for theta in angles:
        q = _quat_from_axis_angle((1.0, 0.0, 0.0), float(theta))
        ev = eval_jit(pos, q)
        assert not bool(ev.held_by_samples)
        assert not bool(ev.support_short)
        support_gaps.append(float(ev.min_gap_m))

        rot = quaternion_rotation_matrix(q)
        pts_w = pos[None, :] + cand_body @ rot.T
        sample_gaps.append(float(jnp.min(vessel.clearance(pts_w))))

    support_arr = np.asarray(support_gaps, dtype=np.float64)
    sample_arr = np.asarray(sample_gaps, dtype=np.float64)
    # Continuous support tracks the true radial crest within sub-nanometer flatness;
    # coarse discrete hull samples exhibit micron-scale polygonal ratcheting.
    support_jitter = float(np.max(support_arr) - np.min(support_arr))
    sample_jitter = float(np.max(sample_arr) - np.min(sample_arr))
    np.testing.assert_allclose(support_arr, target_gap, atol=1.0e-7)
    assert support_jitter < 1.0e-8
    assert sample_jitter > 50.0 * support_jitter


@pytest.mark.strict_jax
def test_two_pass_catches_newly_exposed_helical_crest_on_rotation() -> None:
    """MIME-ANO-136: Pass 2 catches a second helical crest rotated past the margin."""
    vessel = _make_straight_vessel(radius_m=7.5e-4, axis=(0.0, 0.0, 1.0))
    screw, disc = _make_helical_screw(
        radius_m=2.5e-4,
        length_m=1.8e-3,
        modulation=0.25,
        wavenumber=0.45,
        spacing_m=2.4e-4,
        contact_group_count=12,
    )
    margin = 2.0e-5
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        screw, disc, vessel, margin_m=margin, activation_distance_m=1.0e-5
    )

    # Align screw axis nearly along vessel +z (small tilt), offset toward +x so
    # top crest is close to +x wall, while large pitch rate omega_y swings the
    # opposite crest rapidly toward the -x/+x wall past margin during the step.
    q0 = _quat_from_axis_angle((0.0, -1.0, 0.0), math.radians(82.0))
    ev0 = witness_plan.evaluate(jnp.zeros((3,), dtype=jnp.float64), q0)
    assert float(ev0.min_gap_m) > 2.0e-5
    x0 = jnp.asarray([float(ev0.min_gap_m) - 2.0e-5, 0.0, 0.0], dtype=jnp.float64)

    # Strong angular rotation around y brings an adjacent helical crest past the
    # margin after Pass 1 pose retraction!
    v_free = jnp.asarray([0.02, 0.0, 0.0, 0.0, -6.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-2, dtype=jnp.float64)
    start_kin = RigidBodyKinematics(x0, v_free[:3], q0, v_free[3:])
    compliance = _iso_compliance(1.0e5, 2.0e11)

    no_pass2_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="inelastic-cone",
        position_projection_passes=0,
        velocity_tolerance=1.0e-8,
        pgs_iterations=40,
    )
    two_pass_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="inelastic-cone",
        position_projection_passes=2,
        velocity_tolerance=1.0e-8,
        pgs_iterations=40,
    )

    res_single = jax.jit(lambda k: no_pass2_plan.resolve_step(k, v_free, compliance, dt))(
        start_kin
    )
    res_two_pass = jax.jit(
        lambda k: two_pass_plan.resolve_step(k, v_free, compliance, dt)
    )(start_kin)

    # Confirm the scenario genuinely exposes a newly penetrating crest after Pass 1:
    assert float(res_single.min_gap_m) < -1.0e-5
    assert not bool(res_single.admissibility.globally_eligible)

    # Confirm Pass 2 catches the newly exposed crest and holds it cleanly inside margin:
    assert float(res_two_pass.min_gap_m) >= -1.0e-8
    assert not bool(res_two_pass.unconverged)
    assert bool(res_two_pass.admissibility.globally_eligible)
    assert bool(res_two_pass.touching)


@pytest.mark.strict_jax
def test_coulomb_cone_tangential_slip_and_rolling_spinning_resistance() -> None:
    vessel = _make_straight_vessel(radius_m=1.0e-3)
    sphere, disc = _make_sphere(radius_m=2.5e-4)
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        sphere, disc, vessel, margin_m=0.0, activation_distance_m=1.0e-5
    )

    # Place sphere touching the +x wall (gap = 0), driving into +x with axial +z slip
    # and spinning/rolling angular velocity.
    x0 = jnp.asarray([7.5e-4, 0.0, 0.0], dtype=jnp.float64)
    q0 = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    v_free = jnp.asarray([0.05, 0.0, 0.12, 8.0, 6.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    start_kin = RigidBodyKinematics(x0, v_free[:3], q0, v_free[3:])
    compliance = _iso_compliance(1.0e5, 4.0e11)

    inelastic_plan = ImplicitConfinementContactPlan(
        witness_plan, law="inelastic-cone", friction_coefficient=0.0
    )
    coulomb_plan = ImplicitConfinementContactPlan(
        witness_plan, law="coulomb-cone", friction_coefficient=0.4
    )
    rolling_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="coulomb-cone",
        friction_coefficient=0.4,
        rolling_coefficient=0.2,
        spinning_coefficient=0.2,
    )

    res_inelastic = jax.jit(
        lambda k: inelastic_plan.resolve_step(k, v_free, compliance, dt)
    )(start_kin)
    res_coulomb = jax.jit(lambda k: coulomb_plan.resolve_step(k, v_free, compliance, dt))(
        start_kin
    )
    res_rolling = jax.jit(lambda k: rolling_plan.resolve_step(k, v_free, compliance, dt))(
        start_kin
    )

    for res in (res_inelastic, res_coulomb, res_rolling):
        assert bool(res.touching)
        assert not bool(res.unconverged)
        assert bool(res.admissibility.globally_eligible)
        assert res.cone_result is not None
        assert bool(res.cone_result.successful)
        assert float(res.min_gap_m) >= -1.0e-9
        assert float(res.complementarity_residual) <= 1.0e-8

    # Inelastic frictionless preserves axial velocity v_z and exerts zero tangential force.
    np.testing.assert_allclose(res_inelastic.contact_impulse_6[2], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(res_inelastic.kinematics.velocity[2], 0.12, atol=1.0e-10)

    # Coulomb friction opposes +z slip and obeys ||J_t|| <= mu * |J_n|.
    j_n = -float(res_coulomb.contact_impulse_6[0])
    j_t = float(jnp.linalg.norm(res_coulomb.contact_impulse_6[1:3]))
    assert j_n > 0.0
    assert float(res_coulomb.contact_impulse_6[2]) < 0.0
    assert j_t <= 0.4 * j_n + 1.0e-12
    assert float(res_coulomb.kinematics.velocity[2]) < float(v_free[2])

    # Rolling/spinning resistance dissipates angular velocity strictly more than pure Coulomb.
    spin_coulomb = float(jnp.linalg.norm(res_coulomb.kinematics.angular_velocity))
    spin_rolling = float(jnp.linalg.norm(res_rolling.kinematics.angular_velocity))
    assert spin_rolling < spin_coulomb


@pytest.mark.strict_jax
def test_smooth_barrier_law_admissibility_jit_and_grad() -> None:
    vessel = _make_straight_vessel(radius_m=1.0e-3)
    sphere, disc = _make_sphere(radius_m=2.5e-4)
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        sphere, disc, vessel, margin_m=0.0, activation_distance_m=5.0e-5
    )
    barrier_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="smooth-barrier",
        friction_coefficient=0.25,
        barrier_stiffness=1.0e-5,
        barrier_activation_m=1.0e-4,
        position_projection_passes=2,
        velocity_tolerance=1.0e-7,
    )

    # Place sphere inside barrier activation band (gap = 40 um < 100 um).
    x0 = jnp.asarray([7.1e-4, 0.0, 0.0], dtype=jnp.float64)
    q0 = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    v_free = jnp.asarray([1.0e-2, 0.0, 3.0e-2, 0.0, 0.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(5.0e-4, dtype=jnp.float64)
    compliance = _iso_compliance(1.0e5, 4.0e11)

    resolve_jit = jax.jit(
        lambda pos, vel: barrier_plan.resolve_step(
            RigidBodyKinematics(pos, vel[:3], q0, vel[3:]),
            vel,
            compliance,
            dt,
        )
    )
    res = resolve_jit(x0, v_free)
    assert res.cone_result is None
    assert bool(res.touching)
    assert not bool(res.unconverged)
    assert bool(res.admissibility.globally_eligible)
    assert float(res.min_gap_m) > 0.0
    # Repulsive barrier force pushes in -x, Coulomb friction opposes +z slip.
    assert float(res.contact_impulse_6[0]) < 0.0
    assert float(res.contact_impulse_6[2]) < 0.0

    # Verify jax.grad w.r.t. initial position matches central finite differences.
    def objective(pos_x: Array) -> Array:
        pos = jnp.stack((pos_x, jnp.asarray(0.0), jnp.asarray(0.0)))
        out = barrier_plan.resolve_step(
            RigidBodyKinematics(pos, v_free[:3], q0, v_free[3:]),
            v_free,
            compliance,
            dt,
        )
        return out.kinematics.position[0]

    x_val = jnp.asarray(7.1e-4, dtype=jnp.float64)
    grad_ad = float(jax.grad(objective)(x_val))
    eps = 1.0e-8
    grad_fd = (float(objective(x_val + eps)) - float(objective(x_val - eps))) / (
        2.0 * eps
    )
    assert math.isfinite(grad_ad)
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1.0e-4, atol=1.0e-6)


@pytest.mark.strict_jax
def test_curved_spline_vessel_confinement_stops_capsule_penetration() -> None:
    ctrl = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0e-3],
            [0.8e-3, 0.0, 4.0e-3],
            [1.6e-3, 0.0, 6.0e-3],
        ],
        dtype=np.float64,
    )
    curved = VesselConfinementGeometry(
        VesselLumen("curved-spline", radius=9.0e-4, centerline_points=ctrl).compile()
    )
    capsule, disc = _make_capsule(radius_m=1.8e-4, length_m=8.0e-4)
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        capsule, disc, curved, margin_m=1.0e-5, activation_distance_m=1.0e-5
    )
    contact_plan = ImplicitConfinementContactPlan(
        witness_plan, law="coulomb-cone", friction_coefficient=0.2
    )

    x0 = jnp.asarray([0.35e-3, 0.0, 2.5e-3], dtype=jnp.float64)
    q0 = _quat_from_axis_angle((0.0, 1.0, 0.0), 0.25)
    v_free = jnp.asarray([0.5, 0.0, 0.1, 0.0, 2.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)
    start_kin = RigidBodyKinematics(x0, v_free[:3], q0, v_free[3:])
    compliance = _iso_compliance(1.0e5, 4.0e11)

    res = jax.jit(lambda k: contact_plan.resolve_step(k, v_free, compliance, dt))(
        start_kin
    )
    assert bool(res.touching)
    assert not bool(res.unconverged)
    assert bool(res.admissibility.globally_eligible)
    assert float(res.min_gap_m) >= -1.0e-8


@pytest.mark.strict_jax
def test_planted_10um_penetration_fault_is_caught_every_run() -> None:
    """Fault-adequacy control: a planted 10 um penetration is caught 100% of runs."""
    vessel = _make_straight_vessel(radius_m=1.0e-3)
    screw, disc = _make_helical_screw(
        radius_m=3.0e-4,
        length_m=1.4e-3,
        modulation=0.2,
        wavenumber=0.45,
        spacing_m=2.2e-4,
        contact_group_count=12,
    )
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        screw, disc, vessel, margin_m=0.0, activation_distance_m=1.0e-5
    )

    fault_depth_m = 10.0e-6  # 10 um planted penetration
    caught_witness = 0
    caught_step = 0
    num_trials = 10

    no_proj_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="inelastic-cone",
        position_projection_passes=0,
    )
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    eval_jit = jax.jit(lambda p, q: witness_plan.evaluate(p, q))
    step_jit = jax.jit(
        lambda x_p, q_p: no_proj_plan.resolve_step(
            RigidBodyKinematics(
                x_p,
                jnp.zeros((3,), dtype=jnp.float64),
                q_p,
                jnp.zeros((3,), dtype=jnp.float64),
            ),
            jnp.zeros((6,), dtype=jnp.float64),
            jnp.zeros((6, 6), dtype=jnp.float64),
            dt,
        )
    )

    for trial in range(num_trials):
        angle = 2.0 * math.pi * trial / num_trials
        q = _quat_from_axis_angle((0.0, 0.0, 1.0), angle)
        ev_center = eval_jit(jnp.zeros((3,), dtype=jnp.float64), q)
        # Plant a 10 um penetration past the wall along the deepest witness direction.
        deep_idx = int(jnp.argmin(ev_center.gaps))
        outward = -np.asarray(ev_center.inward_normals[deep_idx], dtype=np.float64)
        shift = float(ev_center.min_gap_m) + fault_depth_m
        x_fault = jnp.asarray(shift * outward, dtype=jnp.float64)

        ev_fault = eval_jit(x_fault, q)
        is_pen = (
            float(ev_fault.min_gap_m) <= -0.5 * fault_depth_m
            and not bool(ev_fault.admissibility.globally_eligible)
            and bool(
                int(ev_fault.admissibility.reason_bits)
                & int(ConfinementWitnessReason.PENETRATION)
            )
        )
        if is_pen:
            caught_witness += 1

        # Also plant a 10 um penetration directly into a step result via zero-motion +
        # disabled projection with zero compliance so the fault remains unprojected.
        res_fault = step_jit(x_fault, q)
        step_pen = (
            float(res_fault.min_gap_m) <= -0.5 * fault_depth_m
            and not bool(res_fault.admissibility.globally_eligible)
            and bool(
                int(res_fault.admissibility.reason_bits)
                & int(ImplicitConfinementReason.PENETRATION)
            )
        )
        if step_pen:
            caught_step += 1

        # And confirm that injecting -10 um directly into a nominal evaluation's gaps
        # fails the oracle threshold.
        corrupted = eqx.tree_at(
            lambda e: e.min_gap_m, ev_center, jnp.asarray(-fault_depth_m)
        )
        assert float(corrupted.min_gap_m) < 0.0

    assert caught_witness == num_trials
    assert caught_step == num_trials


@pytest.mark.strict_jax
def test_plan_validation_and_selector_refusals() -> None:
    vessel = _make_straight_vessel(radius_m=1.0e-3)
    sphere, disc = _make_sphere(radius_m=2.5e-4)
    witness_plan = ContinuousSupportConfinementWitnessPlan(sphere, disc, vessel)

    with pytest.raises(ValueError, match="friction_coefficient == 0.0"):
        ImplicitConfinementContactPlan(
            witness_plan, law="inelastic-cone", friction_coefficient=0.2
        )

    with pytest.raises(ValueError, match="barrier_stiffness > 0"):
        ImplicitConfinementContactPlan(
            witness_plan, law="smooth-barrier", barrier_stiffness=0.0
        )

    with pytest.raises(ValueError, match="barrier_activation_m > 0"):
        ImplicitConfinementContactPlan(
            witness_plan, law="smooth-barrier", barrier_activation_m=0.0
        )

    with pytest.raises(ValueError, match="law"):
        ImplicitConfinementContactPlan(
            witness_plan,
            law="unknown-law",  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="margin_m"):
        ContinuousSupportConfinementWitnessPlan(sphere, disc, vessel, margin_m=-1.0e-6)

    plan = ImplicitConfinementContactPlan(witness_plan, law="inelastic-cone")
    kin = RigidBodyKinematics(
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="step_size"):
        plan.resolve_step(
            kin,
            jnp.zeros((6,), dtype=jnp.float64),
            _iso_compliance(1.0, 1.0),
            0.0,
        )


@pytest.mark.strict_jax
def test_tilted_30um_capsule_preserves_distinct_opposite_end_witnesses() -> None:
    """C8: Partition-preserving continuous support never collapses both capsule ends."""
    # 30 um total length capsule (cylindrical length 20 um + 2 * 5 um radius caps)
    radius_m = 5.0e-6
    cyl_len_m = 20.0e-6
    vessel = _make_straight_vessel(radius_m=22.0e-6, length_m=2.0e-4)
    capsule, disc = _make_capsule(
        radius_m=radius_m,
        length_m=cyl_len_m,
        spacing_m=5.0e-6,
        contact_group_count=8,
    )
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        capsule, disc, vessel, margin_m=0.0, activation_distance_m=2.0e-6
    )

    # Tilt 30 deg around y and shift slightly off-center toward +x so naive global
    # support_map(+e_x) would collapse every group onto the single +z tip.
    tilt = math.radians(30.0)
    q_tilt = _quat_from_axis_angle((0.0, 1.0, 0.0), tilt)
    pos = jnp.asarray([3.0e-6, 0.0, 0.0], dtype=jnp.float64)
    ev = jax.jit(lambda p, q: witness_plan.evaluate(p, q))(pos, q_tilt)

    assert not bool(ev.held_by_samples)
    assert bool(ev.admissibility.globally_eligible)
    pts = np.asarray(ev.witness_points_world)
    # Witnesses must span BOTH ends of the tilted 30 um capsule (20 um * cos(30 deg) = 17.32 um)
    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    assert z_span > 16.0e-6
    assert float(np.max(pts[:, 2])) > 7.5e-6
    assert float(np.min(pts[:, 2])) < -7.5e-6

    # Globally deepest witness still achieves exact analytic continuous support gap:
    # +z tip center is at x = 3 um + 10 um * sin(30 deg) = 8 um; outer reach = 8 + 5 = 13 um
    expected_min_gap = 22.0e-6 - (3.0e-6 + 0.5 * cyl_len_m * math.sin(tilt) + radius_m)
    np.testing.assert_allclose(float(ev.min_gap_m), expected_min_gap, atol=1.0e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("radius_m", [10.0e-6, 1.0e-6], ids=["10um", "1um"])
def test_smooth_barrier_microscale_sticking_no_reversal_consistency_and_ad(
    radius_m: float,
) -> None:
    """C5: Microscale sticking friction never reverses slip, stays consistent, and has finite AD."""
    mu_fluid = 1.0e-3
    c_trans = 1.0 / (6.0 * math.pi * mu_fluid * radius_m)
    c_rot = 1.0 / (8.0 * math.pi * mu_fluid * (radius_m**3))
    compliance = _iso_compliance(c_trans, c_rot)

    vessel_r = 3.0 * radius_m
    vessel = _make_straight_vessel(radius_m=vessel_r, length_m=20.0 * radius_m)
    sphere, disc = _make_sphere(
        radius_m=radius_m,
        spacing_m=0.6 * radius_m,
        contact_group_count=8,
    )
    act_m = 0.22 * radius_m
    witness_plan = ContinuousSupportConfinementWitnessPlan(
        sphere, disc, vessel, margin_m=0.0, activation_distance_m=0.2 * radius_m
    )
    barrier_plan = ImplicitConfinementContactPlan(
        witness_plan,
        law="smooth-barrier",
        friction_coefficient=0.35,
        barrier_stiffness=1.0e-7,
        barrier_activation_m=act_m,
        position_projection_passes=0,
        velocity_tolerance=1.0e-8,
    )

    gap0 = 0.15 * radius_m
    x0 = jnp.asarray([vessel_r - radius_m - gap0, 0.0, 0.0], dtype=jnp.float64)
    q0 = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    # Small tangential slip v_z = 2e-5 m/s in strong sticking friction regime
    v_free = jnp.asarray([1.0e-4, 0.0, 2.0e-5, 0.0, 0.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-4, dtype=jnp.float64)
    start_kin = RigidBodyKinematics(x0, v_free[:3], q0, v_free[3:])

    res = jax.jit(lambda k: barrier_plan.resolve_step(k, v_free, compliance, dt))(
        start_kin
    )
    assert bool(res.touching)
    assert not bool(res.unconverged)
    assert bool(res.admissibility.globally_eligible)

    # 1. Zero tangential velocity reversal: v_t_free . v_t_post >= 0 and slowed by friction
    v_z_post = float(res.kinematics.velocity[2])
    assert 0.0 <= v_z_post <= float(v_free[2])

    # 2. Exact velocity / impulse consistency: v_post - v_free == C @ (impulse / dt)
    v_post_6 = jnp.concatenate((res.kinematics.velocity, res.kinematics.angular_velocity))
    expected_v_post = v_free + compliance @ (res.contact_impulse_6 / dt)
    np.testing.assert_allclose(
        np.asarray(v_post_6), np.asarray(expected_v_post), rtol=1.0e-12, atol=1.0e-14
    )

    # 3. Finite jax.grad w.r.t. initial position x and tangential slip velocity
    def _loss(pos_x: Array, vz: Array) -> Array:
        pos = jnp.stack((pos_x, jnp.asarray(0.0), jnp.asarray(0.0)))
        vf = v_free.at[2].set(vz)
        out = barrier_plan.resolve_step(
            RigidBodyKinematics(pos, vf[:3], q0, vf[3:]), vf, compliance, dt
        )
        return out.kinematics.position[0] + out.kinematics.position[2]

    g_x, g_vz = jax.jit(jax.grad(_loss, argnums=(0, 1)))(x0[0], v_free[2])
    assert bool(jnp.isfinite(g_x))
    assert bool(jnp.isfinite(g_vz))
