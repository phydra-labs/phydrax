#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the quasi-static 6-DOF rigid bond stress-graph solver."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.particle._bond import FixedBondGraphPlan
from phydrax.discretization.particle._bond_stress import (
    _aggregate_coarse_supernodes,
    _BondNormalEquationOperator,
    BondStressGraphPlan,
    BondStressLinearSolver,
    BondStressMaterialPlan,
    BondStressSolverPolicy,
    equivalent_sphere_diameter,
    solve_bond_stress,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.linalg import dual_transpose


def _make_bodies(
    positions: list[list[float]],
    masses: list[float],
    fixed_mask: list[bool],
    /,
    *,
    inertia_scale: float = 0.4,
) -> tuple[PreparedRigidBodySet, RigidBodyKinematics]:
    count = len(masses)
    ids = jnp.arange(1, count + 1, dtype=jnp.int64)
    masses_arr = jnp.asarray(masses, dtype=jnp.float64)
    particles = ParticleSetPlan(ids, masses_arr, ambient_dimension=3).prepare()
    eye3 = jnp.eye(3, dtype=jnp.float64)[None, :, :]
    inertias = (inertia_scale * masses_arr)[:, None, None] * eye3
    bodies = RigidBodySetPlan(
        jnp.zeros((count,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray(fixed_mask, dtype=jnp.bool_),
    ).prepare(particles)
    orientations = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)[None, :], (count, 4)
    )
    kinematics = bodies.kinematics(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.zeros((count, 3), dtype=jnp.float64),
        orientations,
        jnp.zeros((count, 3), dtype=jnp.float64),
    )
    return bodies, kinematics


def _make_chain_bonds(
    positions: list[list[float]],
    centroids: list[list[float]],
    areas: list[float],
    /,
) -> FixedBondGraphPlan:
    bond_count = len(centroids)
    left_ids = np.arange(1, bond_count + 1, dtype=np.int64)
    right_ids = np.arange(2, bond_count + 2, dtype=np.int64)
    bond_ids = np.arange(100, 100 + bond_count, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)
    cen = np.asarray(centroids, dtype=np.float64)
    rest = pos[1:] - pos[:-1]
    # Place anchors symmetrically around the interface centroid so midpoint == centroid.
    anchor_left = (cen - 0.5 * rest) - pos[:-1]
    anchor_right = (cen + 0.5 * rest) - pos[1:]
    return FixedBondGraphPlan(
        left_ids,
        right_ids,
        bond_ids,
        anchor_left,
        anchor_right,
        rest,
        cross_section=np.asarray(areas, dtype=np.float64),
        normal_stiffness=1.0e6,
        shear_stiffness=5.0e5,
        bending_stiffness=1.0e5,
        twisting_stiffness=1.0e5,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("solver", ["lsmr", "cg"], ids=["lsmr", "cg"])
def test_cantilever_beam_analytical_moment_and_shear(
    solver: BondStressLinearSolver,
) -> None:
    """Two-node and three-node cantilever beams recover exact M = F*L and shear F."""
    length = 2.0
    area = 0.25
    tip_load = 120.0
    lever_diameter = 0.5
    # Root body 0 is grounded at x=0; tip body 1 sits at x=L; bond interface at wall x=0.
    positions = [[0.0, 0.0, 0.0], [length, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [5.0, 3.0], [True, False])
    bond_plan = _make_chain_bonds(positions, [[0.0, 0.0, 0.0]], [area])
    material = BondStressMaterialPlan(1.0e8, 2.0e8, lever_arm_diameter=lever_diameter)
    policy = BondStressSolverPolicy(
        tolerance=1.0e-10,
        max_iterations=128,
        linear_solver=solver,
    )
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    # Verify exact dual_transpose adjoint identity <y, B x> == <B^T y, x>.
    op = prepared.build_operator(kinematics)
    op_t = op.dual_transpose()
    assert op_t.operator_id == dual_transpose(op).operator_id
    x_probe = jnp.asarray([[1.2, -0.7, 0.4, 0.3, -0.9, 1.5]], dtype=jnp.float64)
    y_probe = jnp.asarray(
        [[0.5, -0.2, 0.8, -0.1, 0.6, -0.4], [-0.3, 1.1, 0.2, 0.9, -0.5, 0.7]],
        dtype=jnp.float64,
    )
    lhs = jnp.sum(y_probe * op.mv(x_probe))
    rhs = jnp.sum(op_t.mv(y_probe) * x_probe)
    assert jnp.allclose(lhs, rhs, rtol=1.0e-13, atol=1.0e-13)

    ext_force = jnp.asarray([[0.0, 0.0, 0.0], [0.0, -tip_load, 0.0]], dtype=jnp.float64)
    result = solve_bond_stress(prepared, kinematics, external_force=ext_force)
    assert bool(result.successful)
    assert bool(result.converged)

    # Analytical cantilever root reactions: shear F_y = -F, bending moment M_z = -F * L.
    assert jnp.allclose(
        result.bond_force[0],
        jnp.asarray([0.0, -tip_load, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    assert jnp.allclose(
        result.bond_torque[0],
        jnp.asarray([0.0, 0.0, -tip_load * length], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    expected_shear = tip_load / area
    expected_bending = 2.0 * (tip_load * length) / (area * lever_diameter)
    assert jnp.isclose(result.shear_stress[0], expected_shear, rtol=1.0e-8)
    assert jnp.isclose(result.bending_stress[0], expected_bending, rtol=1.0e-8)
    assert jnp.isclose(result.axial_stress[0], 0.0, atol=1.0e-8)
    assert jnp.isclose(result.tension_stress[0], expected_bending, rtol=1.0e-8)
    assert jnp.isclose(result.compression_stress[0], expected_bending, rtol=1.0e-8)


@pytest.mark.strict_jax
def test_multi_segment_cantilever_gravity_moment_profile() -> None:
    """Three-node cantilever under gravity reproduces cumulative shear and bending moments."""
    # Node 0 grounded at x=0; node 1 at x=1 (m=2); node 2 at x=2 (m=2).
    # Bond 0 at x=0.5 carries weights of nodes 1 and 2; bond 1 at x=1.5 carries node 2.
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    centroids = [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [True, False, False])
    bond_plan = _make_chain_bonds(positions, centroids, [0.5, 0.5])
    volumes = jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float64)
    material = BondStressMaterialPlan(1.0e8, 2.0e8)
    policy = BondStressSolverPolicy(tolerance=1.0e-10, max_iterations=256)
    prepared = BondStressGraphPlan(
        bond_plan, material, policy=policy, node_volumes=volumes
    ).prepare(bodies)

    expected_d = 2.0 * (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
    assert jnp.allclose(equivalent_sphere_diameter(volumes), expected_d, rtol=1.0e-12)
    assert jnp.allclose(prepared.bond_lever_diameters, expected_d, rtol=1.0e-12)

    g = 10.0
    result = prepared.solve(
        kinematics, gravity=jnp.asarray([0.0, -g, 0.0], dtype=jnp.float64)
    )
    assert bool(result.successful)
    # Bond 1 (x=1.5) supports node 2 (m=2 at x=2.0 -> lever 0.5): F_y = -20, M_z = -10.
    # Bond 0 (x=0.5) supports node 1 (m=2 at x=1.0, lever 0.5) + node 2 (m=2 at x=2.0, lever 1.5):
    # F_y = -40, M_z = -(20*0.5 + 20*1.5) = -40.
    assert jnp.allclose(
        result.bond_force[:, 1],
        jnp.asarray([-40.0, -20.0], dtype=jnp.float64),
        rtol=1.0e-7,
        atol=1.0e-7,
    )
    assert jnp.allclose(
        result.bond_torque[:, 2],
        jnp.asarray([-40.0, -10.0], dtype=jnp.float64),
        rtol=1.0e-7,
        atol=1.0e-7,
    )


@pytest.mark.strict_jax
def test_spinning_dumbbell_centrifugal_tension() -> None:
    """Spinning free dumbbell develops exact outward centrifugal tension m * omega^2 * r."""
    mass = 4.0
    radius = 1.5
    omega_z = 3.0
    area = 0.2
    positions = [[-radius, 0.0, 0.0], [radius, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [mass, mass], [False, False])
    bond_plan = _make_chain_bonds(positions, [[0.0, 0.0, 0.0]], [area])
    material = BondStressMaterialPlan(1.0e8, 2.0e8, lever_arm_diameter=0.4)
    policy = BondStressSolverPolicy(tolerance=1.0e-10, max_iterations=128)
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    result = solve_bond_stress(
        prepared,
        kinematics,
        centrifugal_angular_velocity=jnp.asarray([0.0, 0.0, omega_z], dtype=jnp.float64),
    )
    assert bool(result.successful)
    expected_tension_force = mass * omega_z * omega_z * radius
    assert jnp.allclose(
        result.bond_force[0],
        jnp.asarray([expected_tension_force, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    assert jnp.allclose(result.bond_torque[0], 0.0, atol=1.0e-8)
    assert jnp.isclose(
        result.tension_stress[0], expected_tension_force / area, rtol=1.0e-8
    )
    assert jnp.isclose(result.compression_stress[0], 0.0, atol=1.0e-8)
    assert jnp.isclose(result.shear_stress[0], 0.0, atol=1.0e-8)


@pytest.mark.strict_jax
def test_all_static_structure_produces_zero_stress() -> None:
    """An all-static bonded assembly carries zero bond impulses and zero stress."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    centroids = [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [True, True, True])
    bond_plan = _make_chain_bonds(positions, centroids, [1.0, 1.0])
    material = BondStressMaterialPlan(1.0e3, 2.0e3)
    prepared = BondStressGraphPlan(bond_plan, material).prepare(bodies)

    result = solve_bond_stress(
        prepared,
        kinematics,
        gravity=jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64),
        external_force=jnp.ones((3, 3), dtype=jnp.float64) * 500.0,
    )
    assert bool(result.successful)
    assert int(result.iterations) == 0
    assert jnp.all(result.bond_force == 0.0)
    assert jnp.all(result.bond_torque == 0.0)
    assert jnp.all(result.normal_stress == 0.0)
    assert jnp.all(result.shear_stress == 0.0)
    assert not bool(jnp.any(result.overstressed_mask))


@pytest.mark.strict_jax
def test_disconnected_free_island_lsmr_nullspace_handling() -> None:
    """Free-falling closed-loop island and pushed free dumbbell resolve nullspaces cleanly."""
    # Closed triangle of 3 mobile bodies: 3 bonds (18 bond DOFs) on 3 nodes (18 node DOFs),
    # 6 rigid-body modes -> 6-D left nullspace AND 6-D right nullspace (self-stress loop).
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [False, False, False])
    pos = np.asarray(positions, dtype=np.float64)
    pairs = [(0, 1), (1, 2), (2, 0)]
    left_ids = np.asarray([p[0] + 1 for p in pairs], dtype=np.int64)
    right_ids = np.asarray([p[1] + 1 for p in pairs], dtype=np.int64)
    centroids = np.asarray([0.5 * (pos[a] + pos[b]) for a, b in pairs], dtype=np.float64)
    rest = np.asarray([pos[b] - pos[a] for a, b in pairs], dtype=np.float64)
    anchor_left = (centroids - 0.5 * rest) - pos[[p[0] for p in pairs]]
    anchor_right = (centroids + 0.5 * rest) - pos[[p[1] for p in pairs]]
    bond_plan = FixedBondGraphPlan(
        left_ids,
        right_ids,
        np.asarray([10, 11, 12], dtype=np.int64),
        anchor_left,
        anchor_right,
        rest,
        cross_section=1.0,
        normal_stiffness=1.0e5,
        shear_stiffness=1.0e5,
        bending_stiffness=1.0e4,
        twisting_stiffness=1.0e4,
    )
    material = BondStressMaterialPlan(1.0e5, 2.0e5)
    policy = BondStressSolverPolicy(
        tolerance=1.0e-10, max_iterations=128, linear_solver="lsmr"
    )
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    # Free fall under uniform gravity lies purely in null(B^T) -> zero internal stress!
    free_fall = solve_bond_stress(
        prepared,
        kinematics,
        gravity=jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64),
    )
    assert bool(free_fall.successful)
    assert jnp.allclose(free_fall.bond_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(free_fall.bond_torque, 0.0, atol=1.0e-11)

    # Asymmetric push on one body of a free 2-body dumbbell -> exact internal tension F/2.
    db_pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    db_bodies, db_kin = _make_bodies(db_pos, [3.0, 3.0], [False, False])
    db_bonds = _make_chain_bonds(db_pos, [[0.5, 0.0, 0.0]], [0.5])
    db_prep = BondStressGraphPlan(db_bonds, material, policy=policy).prepare(db_bodies)
    push = jnp.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=jnp.float64)
    pushed = solve_bond_stress(db_prep, db_kin, external_force=push)
    assert bool(pushed.successful)
    assert jnp.allclose(
        pushed.bond_force[0],
        jnp.asarray([10.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_damage_update_and_post_break_excess_force_balance() -> None:
    """Overstressed bonds update DEMBondState and emit exact balanced excess wrenches."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    centroids = [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [True, False, False])
    bond_plan = _make_chain_bonds(positions, centroids, [1.0, 1.0])
    material = BondStressMaterialPlan(
        compression_elastic_limit=50.0,
        compression_fatal_limit=100.0,
        tension_elastic_limit=50.0,
        tension_fatal_limit=100.0,
        shear_elastic_limit=40.0,
        shear_fatal_limit=80.0,
        lever_arm_diameter=1.0,
    )
    policy = BondStressSolverPolicy(tolerance=1.0e-10, max_iterations=128)
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    # Step 1: Pure axial tension 75 N on node 2 (halfway between elastic 50 and fatal 100).
    # Both bonds carry 75 Pa -> damage_increment = 0.5, still intact.
    partial_force = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [75.0, 0.0, 0.0]], dtype=jnp.float64
    )
    step1 = solve_bond_stress(
        prepared, kinematics, external_force=partial_force, step_index=1
    )
    assert bool(step1.successful)
    assert jnp.allclose(step1.damage_increment, 0.5, rtol=1.0e-6)
    assert jnp.all(step1.bond_state.intact)
    assert not bool(jnp.any(step1.newly_broken_mask))
    assert jnp.allclose(step1.excess_body_force, 0.0, atol=1.0e-12)

    # Step 2: Large oblique load breaks bonds immediately; verify sum F_excess = 0 and sum M_excess = 0.
    fatal_force = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [260.0, -140.0, 0.0]], dtype=jnp.float64
    )
    warm_guess = jnp.concatenate((step1.bond_force, step1.bond_torque), axis=-1)
    step2 = solve_bond_stress(
        prepared,
        kinematics,
        bond_state=step1.bond_state,
        external_force=fatal_force,
        warm_start_impulses=warm_guess,
        step_index=2,
    )
    assert bool(step2.successful)
    assert bool(jnp.all(step2.newly_broken_mask))
    assert not bool(jnp.any(step2.bond_state.intact))
    assert jnp.all(step2.bond_state.break_step == 2)
    assert float(jnp.max(jnp.abs(step2.excess_body_force))) > 1.0

    # Exact Newton third-law linear & world-angular balance of released excess wrenches.
    net_excess_force = jnp.sum(step2.excess_body_force, axis=0)
    net_excess_torque = jnp.sum(
        jnp.cross(kinematics.position, step2.excess_body_force)
        + step2.excess_body_torque,
        axis=0,
    )
    assert jnp.allclose(net_excess_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(net_excess_torque, 0.0, atol=1.0e-11)

    # Verify JIT execution and graph coarsening run cleanly without host sync.
    coarse_policy = BondStressSolverPolicy(
        tolerance=1.0e-6, max_iterations=128, graph_coarsening_levels=1
    )
    coarse_prepared = BondStressGraphPlan(
        bond_plan, material, policy=coarse_policy
    ).prepare(bodies)
    jit_solve = jax.jit(
        lambda ext_f: solve_bond_stress(coarse_prepared, kinematics, external_force=ext_f)
    )
    coarse_res = jit_solve(partial_force)
    assert bool(coarse_res.successful)
    assert jnp.all(jnp.isfinite(coarse_res.normal_stress))


@pytest.mark.strict_jax
def test_pure_bending_and_twisting_emit_zero_spurious_linear_excess_force() -> None:
    """Pure bending or pure twisting overload releases excess couple with zero linear force."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0], [True, False])
    bond_plan = _make_chain_bonds(positions, [[0.5, 0.0, 0.0]], [1.0])
    material = BondStressMaterialPlan(
        compression_elastic_limit=50.0,
        compression_fatal_limit=100.0,
        tension_elastic_limit=50.0,
        tension_fatal_limit=100.0,
        shear_elastic_limit=40.0,
        shear_fatal_limit=80.0,
        lever_arm_diameter=1.0,
    )
    policy = BondStressSolverPolicy(tolerance=1.0e-12, max_iterations=128)
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    # Pure bending couple M_z = 100 N*m -> bending_stress = 2*100/(1*1) = 200 Pa = 2x fatal!
    pure_bend = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], dtype=jnp.float64)
    bend_res = solve_bond_stress(prepared, kinematics, external_torque=pure_bend)
    assert bool(bend_res.successful)
    assert bool(bend_res.newly_broken_mask[0])
    assert jnp.allclose(bend_res.bond_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(bend_res.excess_body_force, 0.0, atol=1.0e-11)
    # Excess couple = (1 - 100/200) * 100 = 50 N*m balanced between body 0 and body 1.
    assert jnp.allclose(
        bend_res.excess_body_torque[0],
        jnp.asarray([0.0, 0.0, 50.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    assert jnp.allclose(
        bend_res.excess_body_torque[1],
        jnp.asarray([0.0, 0.0, -50.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )

    # Pure twisting torque T_x = 80 N*m -> twisting_stress = 2*80/(1*1) = 160 Pa = 2x shear_fat!
    pure_twist = jnp.asarray([[0.0, 0.0, 0.0], [80.0, 0.0, 0.0]], dtype=jnp.float64)
    twist_res = solve_bond_stress(prepared, kinematics, external_torque=pure_twist)
    assert bool(twist_res.successful)
    assert bool(twist_res.newly_broken_mask[0])
    assert jnp.allclose(twist_res.bond_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(twist_res.excess_body_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(
        twist_res.excess_body_torque[0],
        jnp.asarray([40.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    assert jnp.allclose(
        twist_res.excess_body_torque[1],
        jnp.asarray([-40.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_combined_mild_tension_and_bending_triggers_compression_fiber_failure() -> None:
    """Mild tension plus large bending detects compression-fiber failure and releases excess wrench."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0], [True, False])
    bond_plan = _make_chain_bonds(positions, [[0.5, 0.0, 0.0]], [1.0])
    # Weak in compression (fatal 100 Pa), strong in tension (fatal 500 Pa).
    material = BondStressMaterialPlan(
        compression_elastic_limit=50.0,
        compression_fatal_limit=100.0,
        tension_elastic_limit=400.0,
        tension_fatal_limit=500.0,
        shear_elastic_limit=400.0,
        shear_fatal_limit=500.0,
        lever_arm_diameter=1.0,
    )
    policy = BondStressSolverPolicy(tolerance=1.0e-12, max_iterations=128)
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    # Mild axial tension (+20 Pa) + large bending (180 Pa):
    # tensile fiber = 200 Pa < 500 Pa (safe); compressive fiber = 180 - 20 = 160 Pa > 100 Pa (fails!).
    ext_force = jnp.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=jnp.float64)
    ext_torque = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 90.0]], dtype=jnp.float64)
    result = solve_bond_stress(
        prepared, kinematics, external_force=ext_force, external_torque=ext_torque
    )
    assert bool(result.successful)
    assert jnp.isclose(result.axial_stress[0], 20.0, rtol=1.0e-8)
    assert jnp.isclose(result.bending_stress[0], 180.0, rtol=1.0e-8)
    assert jnp.isclose(result.tension_stress[0], 200.0, rtol=1.0e-8)
    assert jnp.isclose(result.compression_stress[0], 160.0, rtol=1.0e-8)
    assert bool(result.newly_broken_mask[0])
    # Overload fraction alpha = 1 - 100/160 = 0.375 -> nonzero excess force & torque!
    expected_alpha = 1.0 - 100.0 / 160.0
    assert jnp.allclose(
        result.excess_body_force[0],
        jnp.asarray([expected_alpha * 20.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    assert jnp.allclose(
        result.excess_body_torque[0],
        jnp.asarray([0.0, 0.0, expected_alpha * 90.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_graph_coarsening_recovers_intra_cluster_stresses_and_full_collapse_fallback() -> (
    None
):
    """Coarsening computes exact intra-cluster fine stresses and safely falls back when coarse_bonds == 0."""
    # Case 1: Grounded 3-node cantilever where coarsening level 1 merges mobile nodes {1, 2}.
    # Bond 0 is inter-cluster (0-1); bond 1 is INTRA-cluster (1-2) and MUST carry exact load!
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    centroids = [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [True, False, False])
    bond_plan = _make_chain_bonds(positions, centroids, [0.5, 0.5])
    material = BondStressMaterialPlan(1.0e8, 2.0e8, lever_arm_diameter=0.5)

    fine_policy = BondStressSolverPolicy(tolerance=1.0e-10, max_iterations=256)
    coarse_policy = BondStressSolverPolicy(
        tolerance=1.0e-10, max_iterations=256, graph_coarsening_levels=1
    )
    fine_prep = BondStressGraphPlan(bond_plan, material, policy=fine_policy).prepare(
        bodies
    )
    coarse_prep = BondStressGraphPlan(bond_plan, material, policy=coarse_policy).prepare(
        bodies
    )
    assert coarse_prep.coarse_bond_count == 1
    assert int(coarse_prep.fine_to_coarse_bond[1]) == -1

    tip_load = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [30.0, -40.0, 0.0]], dtype=jnp.float64
    )
    # Verify exact Steiner parallel-axis super-node inertia & external torque on merged cluster {1, 2}.
    zero_torque = jnp.zeros((3, 3), dtype=jnp.float64)
    _, _, c_pos, c_inertia, c_force, c_torque = _aggregate_coarse_supernodes(
        coarse_prep, kinematics, tip_load, zero_torque
    )
    assert jnp.allclose(
        c_pos[1], jnp.asarray([1.5, 0.0, 0.0], dtype=jnp.float64), atol=1.0e-12
    )
    # Each mobile body has m=2, I_com=0.8*I_3 at r = +/- 0.5 along x -> Steiner adds 2*2*0.25=1.0 to I_yy, I_zz.
    assert jnp.allclose(
        c_inertia[1],
        jnp.diag(jnp.asarray([1.6, 2.6, 2.6], dtype=jnp.float64)),
        atol=1.0e-12,
    )
    assert jnp.allclose(
        c_force[1], jnp.asarray([30.0, -40.0, 0.0], dtype=jnp.float64), atol=1.0e-12
    )
    # Parallel-axis torque (x_2 - x_c) x F_2 = [0.5, 0, 0] x [30, -40, 0] = [0, 0, -20].
    assert jnp.allclose(
        c_torque[1], jnp.asarray([0.0, 0.0, -20.0], dtype=jnp.float64), atol=1.0e-12
    )

    fine_res = solve_bond_stress(fine_prep, kinematics, external_force=tip_load)
    coarse_res = solve_bond_stress(coarse_prep, kinematics, external_force=tip_load)
    assert bool(coarse_res.successful)
    assert jnp.allclose(
        coarse_res.bond_force, fine_res.bond_force, rtol=1.0e-7, atol=1.0e-7
    )
    assert jnp.allclose(
        coarse_res.bond_torque, fine_res.bond_torque, rtol=1.0e-7, atol=1.0e-7
    )
    # Intra-cluster bond 1 must carry full tip shear -40 N and axial +30 N.
    assert jnp.allclose(
        coarse_res.bond_force[1],
        jnp.asarray([30.0, -40.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-7,
        atol=1.0e-7,
    )

    # Validate warm_start_impulses shape even when graph_coarsening_levels > 0.
    with pytest.raises(ValueError, match="warm_start_impulses"):
        solve_bond_stress(
            coarse_prep,
            kinematics,
            external_force=tip_load,
            warm_start_impulses=jnp.zeros((1, 6), dtype=jnp.float64),
        )

    # Case 2: Full collapse (free 2-node mobile dumbbell with level=1 -> coarse_bond_count == 0).
    db_pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    db_bodies, db_kin = _make_bodies(db_pos, [3.0, 3.0], [False, False])
    db_bonds = _make_chain_bonds(db_pos, [[0.5, 0.0, 0.0]], [0.5])
    db_coarse = BondStressGraphPlan(db_bonds, material, policy=coarse_policy).prepare(
        db_bodies
    )
    assert db_coarse.coarse_bond_count == 0
    push = jnp.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=jnp.float64)
    db_res = solve_bond_stress(db_coarse, db_kin, external_force=push)
    assert bool(db_res.successful)
    assert jnp.allclose(
        db_res.bond_force[0],
        jnp.asarray([10.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_equalize_masses_preserves_exact_static_equilibrium_on_heterogeneous_bodies() -> (
    None
):
    """equalize_masses=True satisfies exact static equilibrium on heterogeneous masses & inertias."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
    centroids = [[0.4, 0.0, 0.0], [1.6, 0.0, 0.0]]
    # Extreme 1000:1 mass ratio and distinct anisotropic inertias.
    ids = jnp.asarray([1, 2, 3], dtype=jnp.int64)
    masses = jnp.asarray([5.0, 0.05, 50.0], dtype=jnp.float64)
    particles = ParticleSetPlan(ids, masses, ambient_dimension=3).prepare()
    inertias = jnp.stack(
        (
            jnp.diag(jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.01, 0.03, 0.05], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([12.0, 25.0, 40.0], dtype=jnp.float64)),
        ),
        axis=0,
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    orient = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)[None, :], (3, 4)
    )
    kinematics = bodies.kinematics(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.zeros((3, 3), dtype=jnp.float64),
        orient,
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    bond_plan = _make_chain_bonds(positions, centroids, [1.0, 1.0])
    material = BondStressMaterialPlan(1.0e8, 2.0e8, lever_arm_diameter=0.5)
    policy = BondStressSolverPolicy(
        tolerance=1.0e-11, max_iterations=256, equalize_masses=True
    )
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    ext_force = jnp.asarray(
        [[0.0, 0.0, 0.0], [15.0, -30.0, 5.0], [-45.0, -120.0, 20.0]],
        dtype=jnp.float64,
    )
    ext_torque = jnp.asarray(
        [[0.0, 0.0, 0.0], [4.0, -7.0, 11.0], [-18.0, 9.0, -25.0]],
        dtype=jnp.float64,
    )
    gravity = jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64)
    result = solve_bond_stress(
        prepared,
        kinematics,
        external_force=ext_force,
        external_torque=ext_torque,
        gravity=gravity,
    )
    assert bool(result.successful)

    # Verify exact static force and moment equilibrium on every mobile node (nodes 1 and 2).
    total_ext_force = ext_force + masses[:, None] * gravity[None, :]
    cen = jnp.asarray(centroids, dtype=jnp.float64)
    pos = jnp.asarray(positions, dtype=jnp.float64)
    # Node 2 has bond 1 on its right side (-F_1, -tau_1 - (c_1 - x_2) x F_1).
    node2_force_bal = -result.bond_force[1] + total_ext_force[2]
    node2_torque_bal = (
        -result.bond_torque[1]
        - jnp.cross(cen[1] - pos[2], result.bond_force[1])
        + ext_torque[2]
    )
    # Node 1 has bond 0 on its right side and bond 1 on its left side.
    node1_force_bal = -result.bond_force[0] + result.bond_force[1] + total_ext_force[1]
    node1_torque_bal = (
        -result.bond_torque[0]
        - jnp.cross(cen[0] - pos[1], result.bond_force[0])
        + result.bond_torque[1]
        + jnp.cross(cen[1] - pos[1], result.bond_force[1])
        + ext_torque[1]
    )
    assert jnp.allclose(node1_force_bal, 0.0, atol=1.0e-8)
    assert jnp.allclose(node1_torque_bal, 0.0, atol=1.0e-8)
    assert jnp.allclose(node2_force_bal, 0.0, atol=1.0e-8)
    assert jnp.allclose(node2_torque_bal, 0.0, atol=1.0e-8)


@pytest.mark.strict_jax
def test_asymmetric_centroid_with_static_node_conserves_excess_angular_momentum() -> None:
    """Excess wrenches with static endpoint and asymmetric centroid conserve world angular momentum."""
    # Wall node 0 at x=0 (static), tip node 1 at x=2 (mobile), bond interface AT the wall x=0
    # so centroid (0,0,0) != 0.5*(pos_left + pos_right) = (1,0,0)!
    positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [5.0, 3.0], [True, False])
    bond_plan = _make_chain_bonds(positions, [[0.0, 0.0, 0.0]], [0.5])
    material = BondStressMaterialPlan(
        compression_elastic_limit=20.0,
        compression_fatal_limit=40.0,
        tension_elastic_limit=20.0,
        tension_fatal_limit=40.0,
        shear_elastic_limit=20.0,
        shear_fatal_limit=40.0,
        lever_arm_diameter=0.5,
    )
    policy = BondStressSolverPolicy(tolerance=1.0e-11, max_iterations=128)
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)

    load = jnp.asarray([[0.0, 0.0, 0.0], [50.0, -150.0, 40.0]], dtype=jnp.float64)
    result = solve_bond_stress(prepared, kinematics, external_force=load)
    assert bool(result.successful)
    assert bool(result.newly_broken_mask[0])
    assert float(jnp.max(jnp.abs(result.excess_body_force))) > 1.0

    net_force = jnp.sum(result.excess_body_force, axis=0)
    net_torque = jnp.sum(
        jnp.cross(kinematics.position, result.excess_body_force)
        + result.excess_body_torque,
        axis=0,
    )
    assert jnp.allclose(net_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(net_torque, 0.0, atol=1.0e-11)


@pytest.mark.strict_jax
def test_normal_equation_operator_psd_vs_spd_properties_and_cg_solver() -> None:
    """_BondNormalEquationOperator declares PSD when damping=0 and SPD only when damping>0."""
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]]
    bodies, kinematics = _make_bodies(positions, [2.0, 2.0, 2.0], [False, False, False])
    pos = np.asarray(positions, dtype=np.float64)
    pairs = [(0, 1), (1, 2), (2, 0)]
    left_ids = np.asarray([p[0] + 1 for p in pairs], dtype=np.int64)
    right_ids = np.asarray([p[1] + 1 for p in pairs], dtype=np.int64)
    centroids = np.asarray([0.5 * (pos[a] + pos[b]) for a, b in pairs], dtype=np.float64)
    rest = np.asarray([pos[b] - pos[a] for a, b in pairs], dtype=np.float64)
    bond_plan = FixedBondGraphPlan(
        left_ids,
        right_ids,
        np.asarray([10, 11, 12], dtype=np.int64),
        (centroids - 0.5 * rest) - pos[[p[0] for p in pairs]],
        (centroids + 0.5 * rest) - pos[[p[1] for p in pairs]],
        rest,
        cross_section=1.0,
        normal_stiffness=1.0e5,
        shear_stiffness=1.0e5,
        bending_stiffness=1.0e4,
        twisting_stiffness=1.0e4,
    )
    material = BondStressMaterialPlan(1.0e5, 2.0e5)
    psd_policy = BondStressSolverPolicy(
        tolerance=1.0e-10, max_iterations=256, linear_solver="cg", cg_damping=0.0
    )
    spd_policy = BondStressSolverPolicy(
        tolerance=1.0e-10, max_iterations=256, linear_solver="cg", cg_damping=1.0e-6
    )
    prepared_psd = BondStressGraphPlan(bond_plan, material, policy=psd_policy).prepare(
        bodies
    )
    prepared_spd = BondStressGraphPlan(bond_plan, material, policy=spd_policy).prepare(
        bodies
    )

    eq_op = prepared_psd.build_operator(kinematics)
    op_psd = _BondNormalEquationOperator(eq_op, 0.0)
    op_spd = _BondNormalEquationOperator(eq_op, 1.0e-6)
    assert op_psd.properties.self_adjoint is True
    assert op_psd.properties.positive_semidefinite is True
    assert op_psd.properties.positive_definite is False
    assert op_spd.properties.self_adjoint is True
    assert op_spd.properties.positive_semidefinite is True
    assert op_spd.properties.positive_definite is True

    # Both cg_damping=0 (MINRES on PSD) and cg_damping>0 (PCG on SPD) solve cleanly on singular loop!
    res_psd = solve_bond_stress(
        prepared_psd,
        kinematics,
        gravity=jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64),
    )
    res_spd = solve_bond_stress(
        prepared_spd,
        kinematics,
        gravity=jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64),
    )
    assert bool(res_psd.successful)
    assert bool(res_spd.successful)
    assert jnp.allclose(res_psd.bond_force, 0.0, atol=1.0e-11)
    assert jnp.allclose(res_spd.bond_force, 0.0, atol=1.0e-11)
