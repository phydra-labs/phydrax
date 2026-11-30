#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Iterator

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax import config as pxconfig
from phydrax.discretization._lagrangian_marker import LagrangianMarkerSetPlan
from phydrax.discretization.lattice_boltzmann import (
    BGKCollisionPlan,
    compile_staged_lattice_boltzmann_boundary,
    D2Q9,
    D3Q19,
    GuoForcingPlan,
    ImmersedBoundaryForcingPlan,
    LatticeBoltzmannBoundaryPlan,
    LatticeBoltzmannCornerRule,
    LatticeBoltzmannFaceBoundary,
    LatticeBoltzmannLinkOwner,
    LatticeBoltzmannMethodPlan,
    LatticeBoltzmannPlan,
    LatticeBoltzmannRuntimeParameters,
    LatticeBoltzmannScaling,
    LatticeBoltzmannStepResult,
    LatticeBoltzmannWallLedger,
    PreparedLatticeBoltzmannDynamics,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    RigidBodyLoad,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_marker import (
    PreparedRigidMarkerMap,
    RigidMarkerMapPlan,
)
from phydrax.solver._ib_lbm_rigid import (
    ib_lbm_acceleration,
    IBLatticeBoltzmannRigidState,
    IBLatticeBoltzmannRigidStepPlan,
    PreparedIBLatticeBoltzmannRigidStepper,
)


@pytest.fixture(autouse=True)
def _strict_dtype_promotion(request: pytest.FixtureRequest) -> Iterator[None]:
    """Enforce strict dtype promotion where pre-existing LBM kernels allow it.

    Pre-existing LBM collision kernels broadcast ``(Q,)`` weights against
    ``(*grid_shape, 1)`` (requiring ``rank_promotion="allow"``), and
    ``_boundary_wall._ledger`` compares ``int32`` body indices against default
    ``int64`` ``jnp.arange`` (requiring standard dtype promotion on staged-wall
    tests).
    """
    if request.node.get_closest_marker("strict_jax") is not None:
        yield
        return
    if "staged_wall_ledger" in request.node.name:
        yield
        return
    with pxconfig.context(
        pxconfig.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        yield


def _channel_corner_rules() -> tuple[LatticeBoltzmannCornerRule, ...]:
    return (
        LatticeBoltzmannCornerRule((("x", "lower"), ("y", "lower")), ("y", "lower")),
        LatticeBoltzmannCornerRule((("x", "upper"), ("y", "lower")), ("y", "lower")),
        LatticeBoltzmannCornerRule((("x", "lower"), ("y", "upper")), ("y", "upper")),
        LatticeBoltzmannCornerRule((("x", "upper"), ("y", "upper")), ("y", "upper")),
    )


def _make_2d_setup(
    *,
    grid_count: int = 16,
    periodic: tuple[bool, bool] = (True, True),
    staged_walls: bool = False,
    dt: float = 0.02,
    fluid_density: float = 1.0,
    cylinder_radius: float = 0.125,
    marker_count: int = 12,
    body_mass: float = 0.25,
    substep_count: int = 1,
) -> tuple[
    PreparedIBLatticeBoltzmannRigidStepper,
    PreparedLatticeBoltzmannDynamics,
    PreparedRigidBodySet,
    PreparedRigidMarkerMap,
    ImmersedBoundaryForcingPlan,
]:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(grid_count, periodic=periodic[0]),
            phx.discretization.UniformCellAxisSpec(grid_count, periodic=periodic[1]),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    discretization = LatticeBoltzmannPlan(grid, D2Q9()).prepare()
    dx = float(np.asarray(discretization.cell_size))
    scaling = LatticeBoltzmannScaling(dx, dt, fluid_density)
    method = LatticeBoltzmannMethodPlan(BGKCollisionPlan(), forcing=GuoForcingPlan())
    if staged_walls:
        boundary_plan = compile_staged_lattice_boltzmann_boundary(
            discretization,
            faces=(
                LatticeBoltzmannFaceBoundary(
                    "y", "lower", LatticeBoltzmannLinkOwner.HALFWAY, body_id="bottom"
                ),
                LatticeBoltzmannFaceBoundary(
                    "y", "upper", LatticeBoltzmannLinkOwner.HALFWAY, body_id="top"
                ),
            ),
            corner_rules=_channel_corner_rules(),
        )
        boundary = boundary_plan.prepare(discretization)
    else:
        boundary = LatticeBoltzmannBoundaryPlan().prepare(discretization)
    dynamics = PreparedLatticeBoltzmannDynamics(
        discretization,
        scaling,
        method,
        boundary,
        acceleration=ib_lbm_acceleration,
        acceleration_id="ib-lbm-eulerian-acceleration",
    )
    ib_forcing = ImmersedBoundaryForcingPlan(discretization, iteration_count=6)

    particles = ParticleSetPlan(
        np.asarray((0,), dtype=np.int64),
        np.asarray((body_mass,), dtype=np.float64),
        ambient_dimension=2,
    ).prepare()
    inertia = np.asarray((0.5 * body_mass * cylinder_radius**2,), dtype=np.float64)
    bodies = RigidBodySetPlan(
        np.asarray((0,), dtype=np.int32),
        inertia,
    ).prepare(particles)

    angles = np.linspace(0.0, 2.0 * np.pi, marker_count, endpoint=False)
    ref_pos = np.stack(
        (cylinder_radius * np.cos(angles), cylinder_radius * np.sin(angles)),
        axis=-1,
    )
    arc_length = 2.0 * np.pi * cylinder_radius / marker_count
    marker_weights = np.full((marker_count,), arc_length * dx, dtype=np.float64)
    markers = LagrangianMarkerSetPlan(
        np.arange(marker_count, dtype=np.int64),
        ref_pos,
        marker_weights,
    ).prepare()
    rigid_markers = RigidMarkerMapPlan(
        markers, bodies, np.zeros((marker_count,), dtype=np.int32)
    ).prepare()
    plan = IBLatticeBoltzmannRigidStepPlan(
        dynamics,
        ib_forcing,
        rigid_markers,
        bodies,
        fluid_density=fluid_density,
        substep_count=substep_count,
    )
    return plan.prepare(), dynamics, bodies, rigid_markers, ib_forcing


def _fibonacci_sphere_offsets(radius: float, count: int) -> np.ndarray:
    indices = np.arange(count, dtype=np.float64) + 0.5
    golden = np.pi * (1.0 + np.sqrt(5.0))
    z = 1.0 - 2.0 * indices / count
    radial = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = golden * indices
    return radius * np.stack((radial * np.cos(phi), radial * np.sin(phi), z), axis=-1)


def _make_3d_setup(
    *,
    grid_count: int = 12,
    dt: float = 0.02,
    fluid_density: float = 1.0,
    sphere_radius: float = 0.16,
    marker_count: int = 24,
    body_mass: float = 0.10,
) -> tuple[
    PreparedIBLatticeBoltzmannRigidStepper,
    PreparedLatticeBoltzmannDynamics,
    PreparedRigidBodySet,
]:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(grid_count, periodic=True),
            phx.discretization.UniformCellAxisSpec(grid_count, periodic=True),
            phx.discretization.UniformCellAxisSpec(grid_count, periodic=True),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), dtype=jnp.float64))
    discretization = LatticeBoltzmannPlan(grid, D3Q19()).prepare()
    dx = float(np.asarray(discretization.cell_size))
    scaling = LatticeBoltzmannScaling(dx, dt, fluid_density)
    method = LatticeBoltzmannMethodPlan(BGKCollisionPlan(), forcing=GuoForcingPlan())
    boundary = LatticeBoltzmannBoundaryPlan().prepare(discretization)
    dynamics = PreparedLatticeBoltzmannDynamics(
        discretization,
        scaling,
        method,
        boundary,
        acceleration=ib_lbm_acceleration,
        acceleration_id="ib-lbm-3d-acceleration",
    )
    ib_forcing = ImmersedBoundaryForcingPlan(discretization, iteration_count=5)

    particles = ParticleSetPlan(
        np.asarray((0,), dtype=np.int64),
        np.asarray((body_mass,), dtype=np.float64),
        ambient_dimension=3,
    ).prepare()
    inertia_scalar = 0.4 * body_mass * sphere_radius**2
    inertia = (inertia_scalar * np.eye(3, dtype=np.float64))[None, :, :]
    bodies = RigidBodySetPlan(
        np.asarray((0,), dtype=np.int32),
        inertia,
    ).prepare(particles)

    ref_pos = _fibonacci_sphere_offsets(sphere_radius, marker_count)
    area_per_marker = 4.0 * np.pi * sphere_radius**2 / marker_count
    marker_weights = np.full((marker_count,), area_per_marker * dx, dtype=np.float64)
    markers = LagrangianMarkerSetPlan(
        np.arange(marker_count, dtype=np.int64),
        ref_pos,
        marker_weights,
    ).prepare()
    rigid_markers = RigidMarkerMapPlan(
        markers, bodies, np.zeros((marker_count,), dtype=np.int32)
    ).prepare()
    plan = IBLatticeBoltzmannRigidStepPlan(
        dynamics,
        ib_forcing,
        rigid_markers,
        bodies,
        fluid_density=fluid_density,
    )
    return plan.prepare(), dynamics, bodies


def _fluid_momentum(
    dynamics: PreparedLatticeBoltzmannDynamics,
    populations: Array,
    viscosity: float,
) -> Array:
    grid_shape = dynamics.discretization.grid.shape
    dim = dynamics.discretization.velocity_set.dimension
    zero_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((*grid_shape, dim), dtype=jnp.float64),
    )
    macro = dynamics.macroscopic_state(
        jnp.asarray(0.0, dtype=jnp.float64), populations, zero_params
    )
    cell_measure = dynamics.discretization.cell_size**dim
    return (
        jnp.sum(
            macro.density[..., None] * macro.velocity,
            axis=tuple(range(dim)),
        )
        * cell_measure
    )


def test_prepared_lbm_step_detailed_exposes_staged_wall_ledger() -> None:
    dt = 0.02
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(8, periodic=True),
            phx.discretization.UniformCellAxisSpec(8, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    discretization = LatticeBoltzmannPlan(grid, D2Q9()).prepare()
    dx = float(np.asarray(discretization.cell_size))
    scaling = LatticeBoltzmannScaling(dx, dt, 1.0)
    method = LatticeBoltzmannMethodPlan(BGKCollisionPlan(), forcing=GuoForcingPlan())
    staged_plan = compile_staged_lattice_boltzmann_boundary(
        discretization,
        faces=(
            LatticeBoltzmannFaceBoundary(
                "y", "lower", LatticeBoltzmannLinkOwner.HALFWAY, body_id="lower_wall"
            ),
            LatticeBoltzmannFaceBoundary(
                "y", "upper", LatticeBoltzmannLinkOwner.HALFWAY, body_id="upper_wall"
            ),
        ),
        corner_rules=_channel_corner_rules(),
    )
    staged_dynamics = PreparedLatticeBoltzmannDynamics(
        discretization,
        scaling,
        method,
        staged_plan.prepare(discretization),
        acceleration=ib_lbm_acceleration,
        acceleration_id="channel-drive",
    )
    params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(0.05, dtype=jnp.float64),
        force_parameters=jnp.asarray((0.1, 0.0), dtype=jnp.float64),
    )
    populations = staged_dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray((0.05, 0.0), dtype=jnp.float64),
        params,
    )

    step_jit = eqx.filter_jit(staged_dynamics.step_detailed)
    staged_result = step_jit(
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float64),
        populations,
        jnp.asarray(dt, dtype=jnp.float64),
        params,
    )

    assert bool(staged_result.successful)
    assert isinstance(staged_result.wall_ledger, LatticeBoltzmannWallLedger)
    assert staged_result.wall_ledger.force.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(staged_result.wall_ledger.force)))
    np.testing.assert_allclose(
        staged_result.wall_ledger.fluid_impulse,
        -staged_result.wall_ledger.body_impulse,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        staged_result.wall_ledger.force,
        staged_result.wall_ledger.body_impulse / dt,
        rtol=1.0e-13,
    )
    # Fluid moving in +x exerts positive x-force on both stationary channel walls
    assert float(staged_result.wall_ledger.force[0, 0]) > 0.0
    assert float(staged_result.wall_ledger.force[1, 0]) > 0.0

    # Basic boundary keeps wall_ledger=None and preserves 7-arg backward compatibility
    basic_dynamics = PreparedLatticeBoltzmannDynamics(
        discretization,
        scaling,
        method,
        LatticeBoltzmannBoundaryPlan().prepare(discretization),
        acceleration=ib_lbm_acceleration,
        acceleration_id="channel-drive",
    )
    basic_result = basic_dynamics.step_detailed(
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float64),
        populations,
        jnp.asarray(dt, dtype=jnp.float64),
        params,
    )
    assert bool(basic_result.successful)
    assert basic_result.wall_ledger is None

    legacy_constructed = LatticeBoltzmannStepResult(
        basic_result.candidate_state,
        basic_result.accepted_state,
        basic_result.successful,
        basic_result.residual,
        basic_result.work,
        basic_result.diagnostics,
        basic_result.collision_diagnostics,
    )
    assert legacy_constructed.wall_ledger is None


def test_ib_lbm_rigid_pure_jax_jit_rollout_conserves_momentum_and_newton_third_law() -> (
    None
):
    dt = 0.02
    viscosity = 0.02
    body_mass = 0.25
    stepper, dynamics, bodies, _, _ = _make_2d_setup(
        dt=dt, body_mass=body_mass, grid_count=16
    )
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((16, 16, 2), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        init_params,
    )
    initial_velocity = jnp.asarray(((0.04, 0.0),), dtype=jnp.float64)
    kinematics = bodies.kinematics(
        jnp.asarray(((0.5, 0.5),), dtype=jnp.float64),
        initial_velocity,
        jnp.zeros((1, 1), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    initial_state = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )

    step_jit = jax.jit(lambda s, p, d: stepper.step(s, p, d))
    first = step_jit(initial_state, params, jnp.asarray(dt, dtype=jnp.float64))
    assert bool(first.successful)
    assert bool(first.lbm_successful)
    assert bool(first.body_successful)
    np.testing.assert_allclose(
        first.ib_result.ledger.force_balance_residual, 0.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        first.ib_result.ledger.fluid_force
        + jnp.sum(first.ib_result.ledger.body_force, axis=0),
        jnp.zeros((2,)),
        atol=1.0e-13,
    )

    initial_total_momentum = (
        _fluid_momentum(dynamics, populations, viscosity)
        + body_mass * initial_velocity[0]
    )

    rollout_jit = jax.jit(
        lambda state: stepper.rollout(
            state, params, jnp.asarray(dt, dtype=jnp.float64), 10
        )
    )
    rollout = rollout_jit(initial_state)

    assert bool(rollout.successful)
    assert bool(jnp.all(rollout.step_successful))
    assert rollout.body_positions.shape == (10, 1, 2)
    assert rollout.body_velocities.shape == (10, 1, 2)
    assert rollout.hydrodynamic_forces.shape == (10, 1, 2)
    assert int(rollout.final_state.step_index) == 10
    np.testing.assert_allclose(rollout.final_state.time, 10.0 * dt, rtol=1.0e-12)

    final_fluid_momentum = _fluid_momentum(
        dynamics, rollout.final_state.populations, viscosity
    )
    final_body_momentum = body_mass * rollout.final_state.body_kinematics.velocity[0]
    np.testing.assert_allclose(
        final_fluid_momentum + final_body_momentum,
        initial_total_momentum,
        rtol=1.0e-11,
        atol=1.0e-13,
    )
    # Moving cylinder slows down under drag while imparting +x momentum to fluid
    assert 0.0 < float(rollout.final_state.body_kinematics.velocity[0, 0]) < 0.04
    assert float(final_fluid_momentum[0]) > 0.0
    assert float(jnp.sum(rollout.hydrodynamic_forces[:, 0, 0])) < 0.0
    # After the initial impulsive-start boundary-layer adjustment, drag stays strictly resistive
    assert bool(jnp.all(rollout.hydrodynamic_forces[2:, 0, 0] < 0.0))

    # Reverse-mode differentiability through one pure-JAX step
    def next_vx(force_x: Array) -> Array:
        ext = RigidBodyLoad(
            jnp.stack((force_x, jnp.asarray(0.0, dtype=jnp.float64)))[None, :],
            jnp.zeros((1, 1), dtype=jnp.float64),
        )
        return stepper.step(
            initial_state,
            params,
            jnp.asarray(dt, dtype=jnp.float64),
            external_body_load=ext,
        ).state.body_kinematics.velocity[0, 0]

    dv_df = jax.grad(next_vx)(jnp.asarray(0.01, dtype=jnp.float64))
    np.testing.assert_allclose(dv_df, dt / body_mass, rtol=1.0e-12)


def test_ib_lbm_rigid_2d_gravity_acceleration_then_hydrodynamic_drag_deceleration() -> (
    None
):
    dt = 0.02
    viscosity = 0.02
    body_mass = 0.25
    stepper, dynamics, bodies, _, _ = _make_2d_setup(
        dt=dt, body_mass=body_mass, grid_count=16
    )
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((16, 16, 2), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        init_params,
    )
    kinematics = bodies.kinematics(
        jnp.asarray(((0.4, 0.5),), dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    initial_state = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )

    # Phase 1: accelerate cylinder from rest under constant gravity-like force in +x
    gravity_force = 0.05
    gravity_load = RigidBodyLoad(
        jnp.asarray(((gravity_force, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    n_accel = 12
    accel_rollout = jax.jit(
        lambda s: stepper.rollout(
            s,
            params,
            jnp.asarray(dt, dtype=jnp.float64),
            n_accel,
            external_body_load=gravity_load,
        )
    )(initial_state)

    assert bool(accel_rollout.successful)
    peak_vx = float(accel_rollout.final_state.body_kinematics.velocity[0, 0])
    vacuum_vx = (gravity_force / body_mass) * (n_accel * dt)
    assert peak_vx > 0.0
    assert peak_vx < vacuum_vx
    assert float(accel_rollout.final_state.body_kinematics.position[0, 0]) > 0.4
    # Hydrodynamic drag opposes the gravity-driven motion on every step after rest
    assert bool(jnp.all(accel_rollout.hydrodynamic_forces[1:, 0, 0] < 0.0))

    # Phase 2: release external force -> smooth hydrodynamic drag deceleration
    n_coast = 12
    coast_rollout = jax.jit(
        lambda s: stepper.rollout(
            s,
            params,
            jnp.asarray(dt, dtype=jnp.float64),
            n_coast,
        )
    )(accel_rollout.final_state)

    assert bool(coast_rollout.successful)
    coast_vx = coast_rollout.body_velocities[:, 0, 0]
    assert float(coast_vx[-1]) < peak_vx
    assert float(coast_vx[-1]) > 0.0
    # Monotonic deceleration during coasting phase
    assert bool(jnp.all(jnp.diff(coast_vx) < 0.0))


def test_ib_lbm_rigid_3d_sphere_gravity_acceleration_and_drag_deceleration() -> None:
    dt = 0.02
    viscosity = 0.04
    body_mass = 0.10
    stepper, dynamics, bodies = _make_3d_setup(grid_count=12, dt=dt, body_mass=body_mass)
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((12, 12, 12, 3), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        init_params,
    )
    kinematics = bodies.kinematics(
        jnp.asarray(((0.45, 0.5, 0.5),), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray(((1.0, 0.0, 0.0, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    initial_state = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )

    gravity_load = RigidBodyLoad(
        jnp.asarray(((0.03, 0.0, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    accel = jax.jit(
        lambda s: stepper.rollout(
            s,
            params,
            jnp.asarray(dt, dtype=jnp.float64),
            6,
            external_body_load=gravity_load,
        )
    )(initial_state)

    assert bool(accel.successful)
    peak_vx = float(accel.final_state.body_kinematics.velocity[0, 0])
    vacuum_vx = (0.03 / body_mass) * (6 * dt)
    assert 0.0 < peak_vx < vacuum_vx
    assert bool(jnp.all(accel.hydrodynamic_forces[1:, 0, 0] < 0.0))
    quat_norm = jnp.linalg.norm(accel.final_state.body_kinematics.orientation, axis=-1)
    np.testing.assert_allclose(quat_norm, jnp.ones((1,)), atol=1.0e-13)

    coast_momentum_before = (
        _fluid_momentum(dynamics, accel.final_state.populations, viscosity)
        + body_mass * accel.final_state.body_kinematics.velocity[0]
    )
    coast = jax.jit(
        lambda s: stepper.rollout(s, params, jnp.asarray(dt, dtype=jnp.float64), 6)
    )(accel.final_state)

    assert bool(coast.successful)
    assert 0.0 < float(coast.final_state.body_kinematics.velocity[0, 0]) < peak_vx
    coast_momentum_after = (
        _fluid_momentum(dynamics, coast.final_state.populations, viscosity)
        + body_mass * coast.final_state.body_kinematics.velocity[0]
    )
    np.testing.assert_allclose(
        coast_momentum_after, coast_momentum_before, rtol=1.0e-11, atol=1.0e-13
    )


def test_ib_lbm_rigid_substeps_and_staged_wall_ledger() -> None:
    dt = 0.02
    viscosity = 0.02
    stepper_1, dynamics, bodies, _, _ = _make_2d_setup(
        dt=dt, substep_count=1, periodic=(True, False), staged_walls=True
    )
    stepper_2, _, _, _, _ = _make_2d_setup(
        dt=dt, substep_count=2, periodic=(True, False), staged_walls=True
    )
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((16, 16, 2), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        init_params,
    )
    kinematics = bodies.kinematics(
        jnp.asarray(((0.5, 0.5),), dtype=jnp.float64),
        jnp.asarray(((0.03, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    state = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )

    step_a = stepper_1.step(state, params, jnp.asarray(dt, dtype=jnp.float64))
    step_b = stepper_1.step(step_a.state, params, jnp.asarray(dt, dtype=jnp.float64))
    macro_step = jax.jit(lambda s, p, d: stepper_2.step(s, p, d))(
        state, params, jnp.asarray(2.0 * dt, dtype=jnp.float64)
    )

    assert bool(step_b.successful)
    assert bool(macro_step.successful)
    assert isinstance(macro_step.wall_ledger, LatticeBoltzmannWallLedger)
    np.testing.assert_allclose(
        macro_step.state.populations, step_b.state.populations, rtol=1.0e-13, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_step.state.body_kinematics.position,
        step_b.state.body_kinematics.position,
        rtol=1.0e-13,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        macro_step.state.body_kinematics.velocity,
        step_b.state.body_kinematics.velocity,
        rtol=1.0e-13,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        macro_step.body_load.force,
        0.5 * (step_a.body_load.force + step_b.body_load.force),
        rtol=1.0e-13,
        atol=1.0e-14,
    )


def test_ib_lbm_rigid_atomic_rollback() -> None:
    dt = 0.02
    viscosity = 0.02
    stepper, dynamics, bodies, _, _ = _make_2d_setup(dt=dt)
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((16, 16, 2), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        init_params,
    )
    kinematics = bodies.kinematics(
        jnp.asarray(((0.5, 0.5),), dtype=jnp.float64),
        jnp.asarray(((0.02, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    state = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )

    # 1. Wrong step_size rolls back fluid AND rigid body atomically
    wrong_dt = stepper.step(state, params, jnp.asarray(0.5 * dt, dtype=jnp.float64))
    assert not bool(wrong_dt.successful)
    assert not bool(wrong_dt.lbm_successful)
    np.testing.assert_array_equal(wrong_dt.state.populations, state.populations)
    np.testing.assert_array_equal(
        wrong_dt.state.body_kinematics.position, state.body_kinematics.position
    )
    np.testing.assert_array_equal(
        wrong_dt.state.body_kinematics.velocity, state.body_kinematics.velocity
    )
    np.testing.assert_array_equal(wrong_dt.state.time, state.time)
    np.testing.assert_array_equal(wrong_dt.state.step_index, state.step_index)

    # 2. Non-positive step_size rolls back cleanly inside jit
    non_pos = jax.jit(lambda s, p, d: stepper.step(s, p, d))(
        state, params, jnp.asarray(-dt, dtype=jnp.float64)
    )
    assert not bool(non_pos.successful)
    np.testing.assert_array_equal(non_pos.state.populations, state.populations)

    # 3. Non-finite external_body_load rolls back fluid AND rigid body atomically
    nan_load = RigidBodyLoad(
        jnp.asarray(((jnp.nan, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    nan_step = jax.jit(
        lambda s, p, d, ext: stepper.step(s, p, d, external_body_load=ext)
    )(state, params, jnp.asarray(dt, dtype=jnp.float64), nan_load)
    assert not bool(nan_step.successful)
    assert not bool(nan_step.body_successful)
    np.testing.assert_array_equal(nan_step.state.populations, state.populations)
    np.testing.assert_array_equal(
        nan_step.state.body_kinematics.velocity, state.body_kinematics.velocity
    )

    # 4. Rollout halts cleanly on failing step
    failed_rollout = stepper.rollout(
        state, params, jnp.asarray(0.5 * dt, dtype=jnp.float64), 4
    )
    assert not bool(failed_rollout.successful)
    assert not bool(jnp.any(failed_rollout.step_successful))
    np.testing.assert_array_equal(
        failed_rollout.final_state.populations, state.populations
    )


@pytest.mark.strict_jax
def test_ib_lbm_rigid_plan_validation_and_acceleration_callback_strict_jax() -> None:
    dt = 0.02
    _, dynamics, bodies, rigid_markers, ib_forcing = _make_2d_setup(dt=dt)

    coords = jnp.zeros((4, 4, 2), dtype=jnp.float64)
    accel_zeros = ib_lbm_acceleration(jnp.asarray(0.0, dtype=jnp.float64), coords, None)
    np.testing.assert_array_equal(accel_zeros, coords)
    accel_field = jnp.ones((4, 4, 2), dtype=jnp.float64)
    accel_out = ib_lbm_acceleration(
        jnp.asarray(0.0, dtype=jnp.float64), coords, accel_field
    )
    np.testing.assert_array_equal(accel_out, accel_field)

    with pytest.raises(ValueError, match="fluid_density"):
        IBLatticeBoltzmannRigidStepPlan(
            dynamics, ib_forcing, rigid_markers, bodies, fluid_density=2.0
        )
    with pytest.raises(ValueError, match="substep_count"):
        IBLatticeBoltzmannRigidStepPlan(
            dynamics, ib_forcing, rigid_markers, bodies, substep_count=0
        )
    unforced_dynamics = PreparedLatticeBoltzmannDynamics(
        dynamics.discretization,
        dynamics.scaling,
        LatticeBoltzmannMethodPlan(BGKCollisionPlan()),
        dynamics.boundary,
    )
    with pytest.raises(ValueError, match="GuoForcingPlan"):
        IBLatticeBoltzmannRigidStepPlan(
            unforced_dynamics, ib_forcing, rigid_markers, bodies
        )
    with pytest.raises(TypeError):
        IBLatticeBoltzmannRigidStepPlan(
            # ty: ignore[invalid-argument-type]
            "not-dynamics",
            ib_forcing,
            rigid_markers,
            bodies,
        )


def test_ib_lbm_substep4_matches_4x_substep1_ledgers_hydro_forces_and_step_index() -> (
    None
):
    """C7: substep_count=4 matches 4x substep_count=1 for wall ledger, hydro loads, and step_index."""
    dt = 0.02
    viscosity = 0.02
    stepper_1, dynamics, bodies, _, _ = _make_2d_setup(
        dt=dt, substep_count=1, periodic=(True, False), staged_walls=True
    )
    stepper_4, _, _, _, _ = _make_2d_setup(
        dt=dt, substep_count=4, periodic=(True, False), staged_walls=True
    )
    params = LatticeBoltzmannRuntimeParameters(jnp.asarray(viscosity, dtype=jnp.float64))
    init_params = LatticeBoltzmannRuntimeParameters(
        jnp.asarray(viscosity, dtype=jnp.float64),
        force_parameters=jnp.zeros((16, 16, 2), dtype=jnp.float64),
    )
    populations = dynamics.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray((0.02, 0.0), dtype=jnp.float64),
        init_params,
    )
    kinematics = bodies.kinematics(
        jnp.asarray(((0.5, 0.5),), dtype=jnp.float64),
        jnp.asarray(((0.03, 0.0),), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
        jnp.zeros((1, 1), dtype=jnp.float64),
    )
    state0 = IBLatticeBoltzmannRigidState(
        populations=populations,
        body_kinematics=kinematics,
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )
    ext_load = bodies.load(
        jnp.asarray(((1.5e-3, 0.0),), dtype=jnp.float64),
        jnp.asarray(((0.0,),), dtype=jnp.float64),
    )

    # Run 4 sequential substep_count=1 steps
    cur = state0
    steps_1 = []
    for _ in range(4):
        res = stepper_1.step(
            cur, params, jnp.asarray(dt, dtype=jnp.float64), external_body_load=ext_load
        )
        assert bool(res.successful)
        steps_1.append(res)
        cur = res.state

    # Run 1 macro step with substep_count=4
    macro_res = jax.jit(
        lambda s: stepper_4.step(
            s,
            params,
            jnp.asarray(4.0 * dt, dtype=jnp.float64),
            external_body_load=ext_load,
        )
    )(state0)
    assert bool(macro_res.successful)
    assert int(macro_res.state.step_index) == 4
    assert int(cur.step_index) == 4

    # Wall ledger impulses, work, and macro-averaged forces/torques match sum over all 4 substeps
    assert isinstance(macro_res.wall_ledger, LatticeBoltzmannWallLedger)
    ledgers_1 = [s.wall_ledger for s in steps_1]
    assert all(isinstance(led, LatticeBoltzmannWallLedger) for led in ledgers_1)
    sum_body_imp = sum(led.body_impulse for led in ledgers_1 if led is not None)
    sum_fluid_imp = sum(led.fluid_impulse for led in ledgers_1 if led is not None)
    sum_ang_imp = sum(led.angular_impulse for led in ledgers_1 if led is not None)
    sum_work = sum(led.work for led in ledgers_1 if led is not None)
    np.testing.assert_allclose(
        macro_res.wall_ledger.body_impulse, sum_body_imp, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_res.wall_ledger.fluid_impulse, sum_fluid_imp, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_res.wall_ledger.angular_impulse, sum_ang_imp, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_res.wall_ledger.work, sum_work, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_res.wall_ledger.force,
        sum_body_imp / (4.0 * dt),
        rtol=1.0e-12,
        atol=1.0e-14,
    )

    # Hydrodynamic load averaged across all 4 substeps (separate from external_load)
    avg_hydro_f = 0.25 * sum(s.hydrodynamic_load.force for s in steps_1)
    avg_hydro_t = 0.25 * sum(s.hydrodynamic_load.torque for s in steps_1)
    np.testing.assert_allclose(
        macro_res.hydrodynamic_load.force, avg_hydro_f, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        macro_res.hydrodynamic_load.torque, avg_hydro_t, rtol=1.0e-12, atol=1.0e-14
    )

    # Rollout with substep_count=4 records macro-averaged hydrodynamic forces and non-overlapping step_index
    rollout_4 = stepper_4.rollout(
        state0,
        params,
        jnp.asarray(4.0 * dt, dtype=jnp.float64),
        2,
        external_body_load=ext_load,
    )
    assert bool(rollout_4.successful)
    assert int(rollout_4.final_state.step_index) == 8
    np.testing.assert_allclose(
        rollout_4.hydrodynamic_forces[0], avg_hydro_f, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        rollout_4.hydrodynamic_torques[0], avg_hydro_t, rtol=1.0e-12, atol=1.0e-14
    )
