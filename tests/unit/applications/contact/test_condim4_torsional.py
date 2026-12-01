#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for CONDIM4 Hertzian torsional friction and generalized whitened PGS."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.contact._articulated_step import ArticulatedActuationMode
from phydrax.applications.contact._cone import (
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
)
from phydrax.applications.contact._cone_pgs import (
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    PGSStageSchedule,
    solve_contact_pgs,
    TongeActiveSlabPolicy,
)
from phydrax.applications.contact._materials import ContactMaterialPairTable
from phydrax.applications.contact._pgs_mosaic import pgs_whitened_sweep
from phydrax.applications.contact._tgs_step import (
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
)
from phydrax.applications.contact._velocity_step import (
    PreparedVelocityArticulatedStep,
    VelocityLevelArticulatedStepPolicy,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle._articulated_sparse_mass import (
    ConstrainedMassWhitenedRows,
    MassWhitenedRows,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._rigid_body import (
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joint_coordinates import (
    PreparedLiftedJointCoordinates,
)
from phydrax.discretization.particle._rigid_joints import RigidJointGraphPlan
from phydrax.ein import contract
from tests._support.native_articulated import standard_gravity


def _spinning_body_setup(
    *, mass: float = 2.0, izz: float = 0.02, radius: float = 0.1
) -> tuple[
    PreparedReducedArticulation,
    PreparedLiftedJointCoordinates,
    ArticulatedCollisionGeometry,
]:
    particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([mass], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray([np.diag([0.04, 0.04, izz])], dtype=jnp.float64),
        fixed_mask=jnp.asarray([False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.zeros((1, 3), dtype=jnp.float64),
        orientation=jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        angular_velocity=jnp.zeros((1, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan().prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)
    coords = PreparedLiftedJointCoordinates(art)
    geom = ArticulatedCollisionGeometry(
        art,
        primitive_ids=np.asarray([0], dtype=np.int64),
        primitive_body_ids=np.asarray([0], dtype=np.int64),
        primitive_kinds=(ArticulatedPrimitiveKind.SPHERE,),
        local_first=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        local_second=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        radii=np.asarray([radius], dtype=np.float64),
        plane_ids=np.asarray([10], dtype=np.int64),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        primitive_material_ids=np.asarray([1], dtype=np.int64),
        plane_material_ids=np.asarray([2], dtype=np.int64),
    )
    return art, coords, geom


@pytest.mark.strict_jax
def test_material_pair_table_torsional_and_rolling_friction() -> None:
    table = ContactMaterialPairTable.uniform(
        normal_stiffness=1.0e5,
        static_friction=0.6,
        dynamic_friction=0.5,
        torsional_friction=0.15,
        rolling_friction=0.02,
    )
    params = table.lookup(
        jnp.asarray([0, 0], dtype=jnp.int32), jnp.asarray([0, 0], dtype=jnp.int32)
    )
    np.testing.assert_allclose(np.asarray(params.torsional_friction), [0.15, 0.15])
    np.testing.assert_allclose(np.asarray(params.rolling_friction), [0.02, 0.02])


@pytest.mark.strict_jax
def test_spinning_cylinder_decays_via_hertzian_torsional_friction_analytical() -> None:
    mass = 2.0
    izz = 0.02
    radius = 0.1
    penetration = 0.01
    r_patch = 0.25
    mu = 0.5
    dt = 0.01
    omega0 = 20.0
    grav = standard_gravity()

    art, coords, geom = _spinning_body_setup(mass=mass, izz=izz, radius=radius)
    # Use position_iterations=8 so normal velocity impulse equals exact gravity impulse m*g*dt
    # while penetration = 0.01 sets Hertzian r_tors = sqrt(0.01 * 0.25) = 0.05 m!
    vel_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=8,
        velocity_iterations=16,
        enable_torsional_friction=True,
        min_torsional_patch_radius=0.0,
        torsional_patch_radius=r_patch,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    vel_step = PreparedVelocityArticulatedStep(
        art,
        coords,
        vel_policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    q0 = jnp.asarray(
        [0.0, 0.0, radius - penetration, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64
    )
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, omega0], dtype=jnp.float64)
    src = vel_step.initial_source(q0, w0, v0)
    res = vel_step.step(src, jnp.zeros((0,), dtype=jnp.float64), grav, dt)

    assert bool(res.successful)
    assert res.contact_impulses.shape == (2, 4)
    p_n = float(jnp.sum(res.contact_impulses[:, 0]))
    p_spin = float(jnp.sum(res.contact_impulses[:, 3]))
    r_tors = float(np.sqrt(penetration * r_patch))
    expected_p_n = mass * abs(float(grav[2])) * dt
    expected_p_spin = -mu * r_tors * expected_p_n
    expected_omega1 = omega0 + expected_p_spin / izz

    assert p_n == pytest.approx(expected_p_n, rel=1.0e-9)
    assert p_spin == pytest.approx(expected_p_spin, rel=1.0e-9)
    assert float(res.accepted.velocity[5]) == pytest.approx(expected_omega1, rel=1.0e-9)

    # Also verify CONDIM4 spinning decay on PreparedTGSArticulatedStep!
    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=4,
        velocity_iterations=2,
        enable_torsional_friction=True,
        min_torsional_patch_radius=0.0,
        torsional_patch_radius=r_patch,
    )
    tgs_step = PreparedTGSArticulatedStep(
        art,
        coords,
        tgs_policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    tgs_src = tgs_step.initial_source(q0, w0, v0)
    tgs_res = tgs_step.step(tgs_src, jnp.zeros((0,), dtype=jnp.float64), grav, dt)
    assert bool(tgs_res.successful)
    assert float(tgs_res.accepted.velocity[5]) < omega0


@pytest.mark.strict_jax
def test_min_torsional_patch_radius_floor_at_zero_penetration() -> None:
    mass = 2.0
    izz = 0.02
    radius = 0.1
    mu = 0.5
    r_min = 0.03
    dt = 0.01
    omega0 = 15.0
    grav = standard_gravity()

    art, coords, geom = _spinning_body_setup(mass=mass, izz=izz, radius=radius)
    policy_floor = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=16,
        enable_torsional_friction=True,
        min_torsional_patch_radius=r_min,
        torsional_patch_radius=0.25,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    policy_zero = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=16,
        enable_torsional_friction=True,
        min_torsional_patch_radius=0.0,
        torsional_patch_radius=0.25,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    step_floor = PreparedVelocityArticulatedStep(
        art,
        coords,
        policy_floor,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    step_zero = PreparedVelocityArticulatedStep(
        art,
        coords,
        policy_zero,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    # Exactly touching at gap = 0.0 -> Hertzian term sqrt(0 * r_patch) == 0.
    q0 = jnp.asarray([0.0, 0.0, radius, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, omega0], dtype=jnp.float64)
    src = step_floor.initial_source(q0, w0, v0)
    r_floor = step_floor.step(src, jnp.zeros((0,), dtype=jnp.float64), grav, dt)
    r_zero = step_zero.step(src, jnp.zeros((0,), dtype=jnp.float64), grav, dt)

    expected_p_n = mass * abs(float(grav[2])) * dt
    assert bool(r_floor.successful) and bool(r_zero.successful)
    assert float(jnp.sum(r_floor.contact_impulses[:, 3])) == pytest.approx(
        -mu * r_min * expected_p_n, rel=1.0e-9
    )
    assert abs(float(jnp.sum(r_zero.contact_impulses[:, 3]))) <= 1.0e-12
    assert float(r_zero.accepted.velocity[5]) == pytest.approx(omega0, rel=1.0e-12)


@pytest.mark.strict_jax
def test_explicit_torsional_friction_table_units_and_hertzian_fallback() -> None:
    mass = 2.0
    izz = 0.02
    radius = 0.1
    mu = 0.5
    mu_spin_m = 0.04  # Explicit torsional friction in [m]: |tau_n| <= mu_spin_m * p_n.
    dt = 0.01
    omega0 = 20.0
    grav = standard_gravity()

    art, coords, geom = _spinning_body_setup(mass=mass, izz=izz, radius=radius)
    expected_p_n = mass * abs(float(grav[2])) * dt
    expected_p_spin = -mu_spin_m * expected_p_n
    expected_omega1 = omega0 + expected_p_spin / izz
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, omega0], dtype=jnp.float64)

    # 1. Explicit torsional_friction > 0 works under default min_patch_radius=0, patch_radius=0
    #    at zero penetration (gap == 0), AND is NOT multiplied by r_tors when penetrating!
    tors_table = np.full((2, 2), mu_spin_m, dtype=np.float64)
    for r_patch, pen, tors_spec in (
        (0.0, 0.0, mu_spin_m),
        (0.25, 0.01, tors_table),
    ):
        vel_pol = VelocityLevelArticulatedStepPolicy(
            position_iterations=8,
            velocity_iterations=16,
            enable_torsional_friction=True,
            min_torsional_patch_radius=0.0,
            torsional_patch_radius=r_patch,
            use_sparse_mass=True,
            use_mosaic_pgs=True,
        )
        vel_step = PreparedVelocityArticulatedStep(
            art,
            coords,
            vel_pol,
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            geometry=geom,
            material_pairs=np.asarray([[1, 2]], dtype=np.int32),
            static_friction=np.asarray([mu], dtype=np.float64),
            dynamic_friction=np.asarray([mu], dtype=np.float64),
            torsional_friction=tors_spec,
            route_capacities=(0, 0, 0, 0, 2, 0),
            activation_distance=0.05,
        )
        q0 = jnp.asarray([0.0, 0.0, radius - pen, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        res = vel_step.step(
            vel_step.initial_source(q0, w0, v0), jnp.zeros((0,)), grav, dt
        )
        assert bool(res.successful)
        assert float(jnp.sum(res.contact_impulses[:, 3])) == pytest.approx(
            expected_p_spin, rel=1.0e-9
        )
        assert float(res.accepted.velocity[5]) == pytest.approx(
            expected_omega1, rel=1.0e-9
        )

    # 2. When torsional_friction table entry == 0 and r_tors > 0, Hertzian mu_d * r_tors applies.
    r_hertz = 0.25
    hertz_pol = VelocityLevelArticulatedStepPolicy(
        position_iterations=8,
        velocity_iterations=16,
        enable_torsional_friction=True,
        min_torsional_patch_radius=0.0,
        torsional_patch_radius=r_hertz,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    hertz_step = PreparedVelocityArticulatedStep(
        art,
        coords,
        hertz_pol,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        torsional_friction=0.0,
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    q_pen = jnp.asarray([0.0, 0.0, radius - 0.01, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    hertz_res = hertz_step.step(
        hertz_step.initial_source(q_pen, w0, v0), jnp.zeros((0,)), grav, dt
    )
    assert bool(hertz_res.successful)
    r_tors = float(np.sqrt(0.01 * r_hertz))
    assert float(jnp.sum(hertz_res.contact_impulses[:, 3])) == pytest.approx(
        -(mu * r_tors) * expected_p_n, rel=1.0e-9
    )

    # 3. Same explicit [m] torsional_friction contract on PreparedTGSArticulatedStep with default radii=0.
    tgs_pol = TemporalGaussSeidelPolicy(
        substeps=4,
        velocity_iterations=4,
        enable_torsional_friction=True,
        min_torsional_patch_radius=0.0,
        torsional_patch_radius=0.0,
    )
    tgs_step = PreparedTGSArticulatedStep(
        art,
        coords,
        tgs_pol,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([mu], dtype=np.float64),
        dynamic_friction=np.asarray([mu], dtype=np.float64),
        torsional_friction=mu_spin_m,
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    q_touch = jnp.asarray([0.0, 0.0, radius, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    tgs_res = tgs_step.step(
        tgs_step.initial_source(q_touch, w0, v0), jnp.zeros((0,)), grav, dt
    )
    assert bool(tgs_res.successful)
    assert float(jnp.sum(tgs_res.contact_impulses[:, 3])) == pytest.approx(
        expected_p_spin, rel=1.0e-6
    )
    assert float(tgs_res.accepted.velocity[5]) == pytest.approx(
        expected_omega1, rel=1.0e-6
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("width", "laws", "use_bilateral", "use_slabs", "use_order"),
    [
        (
            3,
            (
                ContactBlockLaw.COULOMB,
                ContactBlockLaw.NORMAL_ONLY,
                ContactBlockLaw.BOX,
                ContactBlockLaw.BILATERAL,
            ),
            False,
            False,
            False,
        ),
        (
            4,
            (
                ContactBlockLaw.COULOMB_TORSIONAL,
                ContactBlockLaw.COULOMB_TORSIONAL,
                ContactBlockLaw.BOX,
                ContactBlockLaw.NORMAL_ONLY,
            ),
            True,
            True,
            True,
        ),
        (
            6,
            (
                ContactBlockLaw.COULOMB_SPATIAL,
                ContactBlockLaw.BOX,
                ContactBlockLaw.BILATERAL,
            ),
            True,
            False,
            True,
        ),
    ],
    ids=["w3-mixed", "w4-torsional-schur-slabs-order", "w6-spatial-schur-order"],
)
def test_generalized_pgs_whitened_sweep_matches_solve_contact_pgs(
    width: int,
    laws: tuple[ContactBlockLaw, ...],
    use_bilateral: bool,
    use_slabs: bool,
    use_order: bool,
) -> None:
    rng = np.random.default_rng(100 + width + int(use_bilateral))
    m = len(laws)
    nv = 6
    z_raw = rng.normal(scale=0.35, size=(m, width, nv))
    # Guarantee SPD local diagonals by adding a modest diagonal boost on distinct DOFs.
    for i in range(m):
        for w in range(width):
            z_raw[i, w, (i + w) % nv] += 1.2
    z_values = jnp.asarray(z_raw, dtype=jnp.float64)
    z_dofs = jnp.broadcast_to(jnp.arange(nv, dtype=jnp.int32)[None, :], (m, nv))
    z_mask = jnp.ones((m, nv), dtype=jnp.bool_)
    valid = jnp.ones((m,), dtype=jnp.bool_)

    masks: list[tuple[bool, ...]] = []
    for law in laws:
        if law == ContactBlockLaw.COULOMB:
            masks.append((True, True, True) + (False,) * (width - 3))
        elif law == ContactBlockLaw.COULOMB_TORSIONAL:
            masks.append((True, True, True, True) + (False,) * (width - 4))
        elif law == ContactBlockLaw.COULOMB_SPATIAL:
            masks.append((True,) * 6)
        else:
            masks.append((True,) + (False,) * (width - 1))
    comp_mask = jnp.asarray(masks, dtype=jnp.bool_)
    z_masked = jnp.where(comp_mask[:, :, None], z_values, 0.0)
    diag = contract("mwk,mjk->mwj", z_masked, z_masked)
    whitened = MassWhitenedRows(
        z_masked, z_dofs, z_mask, diag, valid, nv, jnp.asarray(True)
    )

    schur_c: jnp.ndarray | None = None
    schur_s: jnp.ndarray | None = None
    if use_bilateral:
        r_b = 2
        j_b_np = rng.normal(scale=0.15, size=(r_b, nv))
        s_mat_np = j_b_np @ j_b_np.T + 2.5 * np.eye(r_b, dtype=np.float64)
        s_inv = jnp.asarray(
            np.linalg.solve(s_mat_np, np.eye(r_b, dtype=np.float64)), dtype=jnp.float64
        )
        j_b = jnp.asarray(j_b_np, dtype=jnp.float64)
        schur_c = contract("mwk,rk->mwr", z_masked, j_b)
        schur_s = contract("rs,mws->mwr", s_inv, schur_c)
        diag_eff = diag - contract("mwr,mjr->mwj", schur_c, schur_s)
        c_rows = ConstrainedMassWhitenedRows(
            whitened,
            schur_c,
            schur_s,
            diag_eff,
            jnp.asarray(True),
            jnp.asarray(True),
        )
        response: MassWhitenedContactResponse | ConstrainedMassWhitenedContactResponse = (
            ConstrainedMassWhitenedContactResponse(c_rows)
        )
    else:
        diag_eff = diag
        response = MassWhitenedContactResponse(whitened)

    layout = ContactBlockLayout(
        np.asarray([int(x) for x in laws], dtype=np.int32),
        np.asarray([int(ContactBlockIdentity.CONTACT_ROUTE)] * m, dtype=np.int32),
        np.asarray(masks, dtype=np.bool_),
        np.zeros((m,), dtype=np.int32),
        family_count=1,
    )
    free_vel = jnp.asarray(rng.normal(scale=1.0, size=(m, width)), dtype=jnp.float64)
    free_vel = free_vel.at[:, 0].set(-jnp.abs(free_vel[:, 0]) - 0.5)
    comp_1d = jnp.full((m,), 1.0e-3, dtype=jnp.float64)
    comp_mat = jnp.zeros((m, width), dtype=jnp.float64).at[:, 0].set(comp_1d)
    mu_d = jnp.full((m,), 0.45, dtype=jnp.float64)
    mu_tors = jnp.full((m,), 0.08, dtype=jnp.float64)
    mu_roll = jnp.full((m,), 0.04, dtype=jnp.float64)
    adhesion = jnp.zeros((m,), dtype=jnp.float64)
    lo = jnp.full((m, width), -0.6, dtype=jnp.float64)
    hi = jnp.full((m, width), 0.7, dtype=jnp.float64)
    warm = jnp.zeros((m, width), dtype=jnp.float64)

    slab_policy = (
        TongeActiveSlabPolicy(enable_dynamic_mass_splitting=True, max_slabs=8)
        if use_slabs
        else None
    )
    left_b = jnp.zeros((m,), dtype=jnp.int32)
    right_b = jnp.full((m,), -1, dtype=jnp.int32)
    slab_scale = (
        compute_active_slab_scales(
            left_b, right_b, valid, max_slabs=8, body_count=2, dtype=jnp.float64
        )
        if use_slabs
        else None
    )
    schedule = PGSStageSchedule.articulation_contact_last(1, m) if use_order else None

    cert = ContactCertificatePolicy(
        ("parity",),
        reference_velocity=jnp.asarray([1.0], dtype=jnp.float64),
        impulse_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        law_velocity_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        slip_speed_tolerance=jnp.asarray([1.0e-12], dtype=jnp.float64),
        complementarity_work_tolerance=jnp.asarray(1.0e-12, dtype=jnp.float64),
        friction_work_tolerance=jnp.asarray(1.0e-12, dtype=jnp.float64),
    )
    program = ContactConeProgram(
        response,
        free_vel,
        comp_mat,
        mu_d,
        jnp.arange(m, dtype=jnp.int64),
        valid,
        layout,
        cert,
        "parity-prog",
        static_friction=mu_d,
        torsional_friction=mu_tors,
        rolling_friction=mu_roll,
        box_lower=lo,
        box_upper=hi,
    )
    iters = 10
    plan = MatrixFreePGSContactSolverPlan(
        maximum_iterations=iters,
        tolerance=1.0e-15,
        relaxation=0.85,
        local_solver="split-2d-disk",
        sweep_order="gauss-seidel",
        regularization=1.0e-10,
        active_slab_policy=slab_policy,
    )
    res_pgs = solve_contact_pgs(
        program,
        solver=plan,
        initial_impulse=warm,
        stage_schedule=schedule,
        block_body_pairs=(left_b, right_b) if use_slabs else None,
        body_count=2 if use_slabs else None,
    )
    imp_mosaic, _ = pgs_whitened_sweep(
        z_masked,
        z_dofs,
        z_mask,
        diag_eff,
        free_vel,
        comp_mat,
        mu_d,
        adhesion,
        valid,
        warm,
        dof_count=nv,
        iterations=iters,
        relaxation=0.85,
        regularization=1.0e-10,
        symmetric=False,
        law_kinds=layout.law,
        component_mask=layout.component_mask,
        box_lower=lo,
        box_upper=hi,
        torsional_friction=mu_tors if width >= 4 else None,
        rolling_friction=mu_roll if width == 6 else None,
        block_order=None if schedule is None else schedule.block_order,
        slab_scale=slab_scale,
        schur_coupling=schur_c,
        schur_solved=schur_s,
        local_solver="split-2d-disk",
    )
    np.testing.assert_allclose(
        np.asarray(imp_mosaic),
        np.asarray(res_pgs.candidate_impulse),
        rtol=1.0e-9,
        atol=1.0e-9,
    )
