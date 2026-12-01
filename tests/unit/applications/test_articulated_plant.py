#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Complete-state native articulated plant lifecycle, history and replay."""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import DimensionalScaleContract
from phydrax.applications.contact._articulated_step import (
    ArticulatedActuationMode,
    ArticulatedContactStepStatus,
)
from phydrax.applications.contact._tgs_step import (
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
)
from phydrax.applications.contact._velocity_step import (
    VelocityArticulatedStepResult,
    VelocityLevelArticulatedStepPolicy,
)
from phydrax.applications.robotics._articulated_plant import (
    _tgs_admissibility,
    ArticulatedPlantCommand,
    ArticulatedPlantParameters,
    ArticulatedPlantStepEvidence,
    NativeArticulatedPlantPlan,
    pool_execution_signature,
    prepare_articulated_plant,
    PreparedArticulatedPlant,
    REVISION_MISMATCH_STATUS,
)
from phydrax.applications.robotics._fixed_body_route import FixedBodyRoutePlan
from phydrax.applications.robotics._native_model import (
    lower_native_robot_tree,
    NativeTreeJoint,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.contact._search import ContactCapacityWatermarks
from phydrax.discretization.particle._articulated_bilateral import BilateralSchurPolicy
from phydrax.discretization.particle._articulated_multidof_laws import (
    MultiDOFJointDampingPlan,
    SwingConeLimitPlan,
)
from phydrax.discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
)
from phydrax.discretization.particle._rigid_joint_laws import ImplicitJointDrivePlan
from phydrax.dynamics import PlantRuntimeState, PlantStepContext
from phydrax.geometry._scene_query import HeightFieldGeometrySpec
from tests._support.native_articulated import (
    GAP_TOLERANCE,
    LBVH_TRAVERSAL_VISITS,
    pendulum_model,
    route_budget,
    slider_model,
    standard_gravity,
    step_policy,
    zero_gravity,
)


def _plant(
    model: Any,
    /,
    *,
    case_ndim: int = 0,
    gravity: Any = None,
    mode: ArticulatedActuationMode = ArticulatedActuationMode.GENERALIZED_EFFORT,
    **keywords: Any,
) -> PreparedArticulatedPlant:
    # The plant lifecycle runs on the device LBVH route with explicit budgets.
    plan = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity() if gravity is None else gravity,
        actuation_mode=mode,
        case_ndim=case_ndim,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
        **keywords,
    )
    return prepare_articulated_plant(model, plan)


def _keys(case_shape: tuple[int, ...]) -> jax.Array:
    if case_shape == ():
        return jax.random.key(0)
    return jax.random.split(jax.random.key(0), case_shape[0])


def _context(state: PlantRuntimeState, duration: float) -> PlantStepContext:
    return PlantStepContext(state.time, state.time + duration, state.step_index)


def _step(
    plant: PreparedArticulatedPlant,
    state: PlantRuntimeState,
    values: Any,
    duration: float = 0.01,
) -> Any:
    command = ArticulatedPlantCommand(jnp.asarray(values))
    return plant.step(_context(state, duration), state, command, plant.bind_parameters())


def _equal(left: Any, right: Any) -> bool:
    return all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
    )


def test_batched_reset_accepts_admissible_cases_with_fresh_sensors() -> None:
    plant = _plant(slider_model(), case_ndim=1)
    reset = plant.reset(_keys((3,)), plant.bind_parameters(), case_shape=(3,))
    observation = plant.observe(reset.accepted_state)

    assert np.asarray(reset.successful).tolist() == [True, True, True]
    assert np.asarray(observation.fresh).tolist() == [True, True, True]
    assert observation.frame_transforms.shape == (3, 1, 4, 4)
    assert np.allclose(np.asarray(observation.frame_transforms)[:, 0, 2, 3], 0.1)


def test_invalid_commands_never_enter_mechanics_and_fail_casewise() -> None:
    plant = _plant(slider_model(), case_ndim=1)
    state = plant.reset(
        _keys((3,)), plant.bind_parameters(), case_shape=(3,)
    ).accepted_state
    commands = jnp.asarray([[30.0], [jnp.nan], [0.0]])
    result = _step(plant, state, commands)
    accepted = result.accepted_state

    assert np.asarray(result.successful).tolist() == [True, False, True]
    assert int(result.status[1]) != 0
    assert float(accepted.time[1]) == float(state.time[1])
    assert int(accepted.step_index[1]) == int(state.step_index[1])
    assert _equal(
        jax.tree.map(lambda leaf: leaf[1], accepted.payload),
        jax.tree.map(lambda leaf: leaf[1], state.payload),
    )
    # Thirty newtons upward exceed the slider weight; zero effort keeps it resting.
    assert float(accepted.payload.velocity[0, 0]) > 0.0
    assert abs(float(accepted.payload.velocity[2, 0])) <= 1.0e-9
    assert np.asarray(accepted.payload.command)[0].tolist() == [30.0]


def test_contact_birth_is_recorded_in_complete_history() -> None:
    plant = _plant(
        slider_model(), initial_lifted_configuration=[0.002], initial_velocity=[0.0]
    )
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    impulses: list[float] = []
    for _ in range(4):
        result = _step(plant, state, [0.0])
        assert bool(result.successful)
        state = result.accepted_state
        impulses.append(float(jnp.sum(state.payload.sensors.contact_normal_impulse)))

    assert impulses[0] == 0.0
    assert impulses[-1] > 0.0
    assert float(state.payload.configuration[0]) >= -1.0e-9
    assert int(state.payload.epoch) == 4
    assert state.payload.contact_history is not None
    assert bool(jnp.any(state.payload.contact_history.active))


def test_checkpoint_replay_reproduces_manual_stepping_exactly() -> None:
    plant = _plant(
        slider_model(), initial_lifted_configuration=[0.001], initial_velocity=[0.0]
    )
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    checkpoint = plant.checkpoint(state)
    contexts: list[PlantStepContext] = []
    commands: list[ArticulatedPlantCommand] = []
    digests: list[str] = []
    for value in (0.0, 5.0, 0.0):
        command = ArticulatedPlantCommand(jnp.asarray([value]))
        context = _context(state, 0.01)
        state = plant.step(
            context, state, command, plant.bind_parameters()
        ).accepted_state
        contexts.append(context)
        commands.append(command)
        digests.append(plant.state_digest(state))

    replay = plant.replay(
        checkpoint, contexts, commands, plant.bind_parameters(), expected_digests=digests
    )

    assert replay.matched
    assert bool(jnp.all(replay.successful))
    assert plant.verify_checkpoint(checkpoint)
    restored = plant.restore(plant.checkpoint(state))
    assert plant.state_digest(restored) == digests[-1]


def test_same_principal_state_with_different_winding_steps_differently() -> None:
    upper = 2.0 * math.pi + 0.05
    plant = _plant(
        pendulum_model(obstacle_angle=None, stop_bounds=(-10.0, upper)),
        gravity=zero_gravity(),
        initial_lifted_configuration=[2.0 * math.pi],
        initial_velocity=[1.0],
    )
    wound = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    assert int(wound.payload.winding[0]) == 1
    assert abs(float(wound.payload.configuration[0])) <= 1.0e-12
    unwound = eqx.tree_at(
        lambda state: state.payload.winding, wound, jnp.zeros_like(wound.payload.winding)
    )

    near_stop = _step(plant, wound, [0.0], duration=0.1)
    free = _step(plant, unwound, [0.0], duration=0.1)

    assert bool(near_stop.successful) and bool(free.successful)
    # Position-level law: the stop is reached at the endpoint, q1 = upper, so
    # the arrival velocity is the remaining gap over h (0.05 rad / 0.1 s),
    # within the certified gap floor over h; it is not a zero normal speed.
    gap_rate_tolerance = GAP_TOLERANCE / 0.1
    arrived = near_stop.accepted_state
    assert float(arrived.payload.velocity[0]) == pytest.approx(
        0.05 / 0.1, abs=gap_rate_tolerance
    )
    assert float(arrived.payload.stop_impulse[1]) > 0.0
    lifted = plant.observe(arrived).lifted_configuration
    assert float(lifted[0]) == pytest.approx(upper, abs=GAP_TOLERANCE)
    # The next request starts on the stop and the reaction stops the motion.
    resting = _step(plant, arrived, [0.0], duration=0.1)
    assert bool(resting.successful)
    assert abs(float(resting.accepted_state.payload.velocity[0])) <= gap_rate_tolerance
    assert float(resting.accepted_state.payload.stop_impulse[1]) > 0.0
    assert float(free.accepted_state.payload.velocity[0]) == pytest.approx(1.0)
    assert abs(float(free.accepted_state.payload.stop_impulse[1])) <= 1.0e-12


def test_observation_is_pure_and_refresh_restores_freshness() -> None:
    plant = _plant(slider_model())
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    first = plant.observe(state)
    second = plant.observe(state)
    assert _equal(first, second)

    stale = eqx.tree_at(
        lambda value: value.payload.sensor_epoch,
        state,
        state.payload.sensor_epoch - 1,
    )
    assert not bool(plant.observe(stale).fresh)
    refreshed = plant.refresh(stale)

    assert bool(refreshed.successful)
    assert bool(refreshed.observation.fresh)
    assert _equal(refreshed.accepted_state.payload.sensors, state.payload.sensors)
    assert plant.state_digest(refreshed.accepted_state) == plant.state_digest(state)


def test_mismatched_history_revision_is_refused_without_mutation() -> None:
    plant = _plant(slider_model())
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    stale = eqx.tree_at(
        lambda value: value.payload.geometry_revision,
        state,
        state.payload.geometry_revision + 1,
    )
    result = _step(plant, stale, [0.0])

    assert not bool(result.successful)
    assert int(result.status) == REVISION_MISMATCH_STATUS
    assert plant.state_digest(result.accepted_state) == plant.state_digest(stale)
    assert isinstance(result.evidence, ArticulatedPlantStepEvidence)
    assert not bool(result.evidence.revision_valid)


def test_inelastic_impact_through_plant_keeps_momentum_and_loss_ledger() -> None:
    mass, speed = 2.0, 1.0
    plant = _plant(
        slider_model(mass=mass),
        gravity=zero_gravity(),
        initial_lifted_configuration=[0.0],
        initial_velocity=[-speed],
    )
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    result = _step(plant, state, [0.0])
    ledger = result.evidence.step.ledger

    assert bool(result.successful)
    assert abs(float(result.accepted_state.payload.velocity[0])) <= 1.0e-9
    assert float(ledger.correction_loss) == pytest.approx(
        0.5 * mass * speed**2, rel=1.0e-9
    )
    assert float(
        jnp.sum(result.accepted_state.payload.sensors.contact_normal_impulse)
    ) == (pytest.approx(mass * speed, rel=1.0e-9))


def test_reset_refuses_raw_uint32_keys_and_accepts_varying_float_times() -> None:
    plant = _plant(slider_model())
    with pytest.raises(TypeError, match="typed PRNG key"):
        plant.reset(jax.random.PRNGKey(0), plant.bind_parameters())
    for time in (0.0, 0.25):
        reset = plant.reset(_keys(()), plant.bind_parameters(), initial_time=time)
        assert bool(reset.successful)
        assert float(reset.accepted_state.time) == pytest.approx(time)
    with pytest.raises(ValueError):
        plant.reset(_keys(()), plant.bind_parameters(), case_shape=(2,))


def test_actuation_mode_must_match_declared_model_actuators() -> None:
    with pytest.raises(ValueError, match="MAPPED_MOTORS"):
        _plant(slider_model(), mode=ArticulatedActuationMode.MAPPED_MOTORS)
    autonomous = _plant(slider_model(), mode=ArticulatedActuationMode.AUTONOMOUS)
    assert autonomous.control_schema is None
    state = autonomous.reset(_keys(()), autonomous.bind_parameters()).accepted_state
    result = autonomous.step(
        _context(state, 0.01), state, None, autonomous.bind_parameters()
    )
    assert bool(result.successful)


def test_gravity_parameter_is_bound_to_plant_revision() -> None:
    plant = _plant(slider_model(), initial_lifted_configuration=[0.5])
    state = plant.reset(_keys(()), plant.bind_parameters()).accepted_state
    lunar = plant.bind_parameters(
        ArticulatedPlantParameters(jnp.asarray([0.0, 0.0, -1.62]))
    )
    result = plant.step(
        _context(state, 0.01), state, ArticulatedPlantCommand(jnp.asarray([0.0])), lunar
    )

    assert bool(result.successful)
    assert float(result.accepted_state.payload.velocity[0]) == pytest.approx(-0.0162)


def test_per_case_parameter_overrides_scale_dynamics_differentiate_and_isolate_faults() -> (
    None
):
    plant = _plant(
        slider_model(mass=2.0),
        case_ndim=1,
        gravity=zero_gravity(),
        initial_lifted_configuration=[0.5],
        parameter_case_ndim=1,
        enable_parameter_overrides=True,
    )
    body_count = plant.model.articulation.graph.bodies.capacity
    mass_scales = jnp.asarray(
        [
            [1.0] * body_count,
            [2.0] * body_count,
            [-1.0] * body_count,
        ],
        dtype=jnp.float64,
    )
    ones_body = jnp.ones((3, body_count), dtype=jnp.float64)
    ones_case = jnp.ones((3,), dtype=jnp.float64)
    params = plant.bind_parameters(
        ArticulatedPlantParameters(
            jnp.zeros((3, 3), dtype=jnp.float64),
            body_mass_scale=mass_scales,
            body_inertia_scale=ones_body,
            static_friction_scale=ones_case,
            dynamic_friction_scale=ones_case,
            joint_damping_scale=ones_case,
            motor_gear_scale=ones_case,
        )
    )
    state = plant.reset(_keys((3,)), params, case_shape=(3,)).accepted_state
    cmd = ArticulatedPlantCommand(jnp.full((3, 1), 10.0, dtype=jnp.float64))
    res = plant.step(_context(state, 0.01), state, cmd, params)

    assert np.asarray(res.successful).tolist() == [True, True, False]
    # Case 0: m=2kg, F=10N -> v = 10/2 * 0.01 = 0.05; Case 1: m=4kg -> v = 0.025.
    assert float(res.accepted_state.payload.velocity[0, 0]) == pytest.approx(
        0.05, rel=1.0e-7
    )
    assert float(res.accepted_state.payload.velocity[1, 0]) == pytest.approx(
        0.025, rel=1.0e-7
    )
    # Case 2 (negative mass scale) rolls back cleanly.
    assert float(res.accepted_state.payload.velocity[2, 0]) == 0.0

    # End-to-end gradient through body_mass_scale on a smooth flight step.
    scalar_plant = _plant(
        slider_model(mass=2.0),
        case_ndim=0,
        gravity=zero_gravity(),
        initial_lifted_configuration=[0.5],
        parameter_case_ndim=0,
        enable_parameter_overrides=True,
    )
    base_params = scalar_plant.bind_parameters()
    s0 = scalar_plant.reset(_keys(()), base_params).accepted_state

    def final_velocity(scale: jax.Array) -> jax.Array:
        p = eqx.tree_at(
            lambda bp: bp.values.body_mass_scale,
            base_params,
            jnp.full((body_count,), scale, dtype=jnp.float64),
        )
        out = scalar_plant.step(
            _context(s0, 0.01),
            s0,
            ArticulatedPlantCommand(jnp.asarray([10.0], dtype=jnp.float64)),
            p,
        )
        return out.accepted_state.payload.velocity[0]

    grad_val = float(
        eqx.filter_jit(jax.jacfwd(final_velocity))(jnp.asarray(1.0, dtype=jnp.float64))
    )
    # v(s) = 0.05 / s -> dv/ds|_{s=1} = -0.05
    assert grad_val == pytest.approx(-0.05, rel=1.0e-6)


def test_velocity_policy_plant_lifecycle_overrides_and_pool_signature() -> None:
    model = slider_model(mass=2.0)
    vel_policy = VelocityLevelArticulatedStepPolicy(
        velocity_iterations=16,
        position_iterations=6,
        speculative_margin=0.01,
    )
    plan = NativeArticulatedPlantPlan(
        vel_policy,
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        initial_lifted_configuration=jnp.asarray([0.0]),
        initial_velocity=jnp.asarray([-0.5]),
        case_ndim=1,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plant = prepare_articulated_plant(model, plan)
    sig_vel = pool_execution_signature(plant)
    sig_cert = pool_execution_signature(_plant(model, case_ndim=1))
    assert sig_vel.method_id != sig_cert.method_id

    params = plant.bind_parameters()
    reset = plant.reset(_keys((2,)), params, case_shape=(2,))
    assert bool(jnp.all(reset.successful))
    cmd = ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64))
    step_res = plant.step(
        _context(reset.accepted_state, 0.01), reset.accepted_state, cmd, params
    )
    assert bool(jnp.all(step_res.successful))
    assert isinstance(step_res.evidence, ArticulatedPlantStepEvidence)
    assert isinstance(step_res.evidence.step, VelocityArticulatedStepResult)
    # Slider rests on floor without tunneling or bounce.
    assert np.all(np.asarray(step_res.accepted_state.payload.velocity)[:, 0] >= -1.0e-5)
    refreshed = plant.refresh(step_res.accepted_state)
    assert bool(jnp.all(refreshed.successful))


def test_plant_audit_guards_overrides_reset_velocity_conflicts_and_identity() -> None:
    # [H5] VelocityLevelArticulatedStepPolicy owns use_sparse_mass and bilateral_policy.
    vel_policy = VelocityLevelArticulatedStepPolicy(
        velocity_iterations=8, position_iterations=4
    )
    with pytest.raises(ValueError, match="use_sparse_mass"):
        NativeArticulatedPlantPlan(
            vel_policy,
            gravity=standard_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            use_sparse_mass=False,
        )
    with pytest.raises(ValueError, match="bilateral_policy"):
        NativeArticulatedPlantPlan(
            vel_policy,
            gravity=standard_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            bilateral_policy=BilateralSchurPolicy(),
        )

    # [C1] Certified plant fails closed when model declares drives.
    base_model = slider_model(mass=2.0)
    j_ids = np.asarray(base_model.joint_names.ids, dtype=np.int64)
    driven_model = eqx.tree_at(
        lambda m: m.drives,
        base_model,
        ImplicitJointDrivePlan(
            j_ids,
            np.asarray([10.0], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        ),
        is_leaf=lambda x: x is None,
    )
    with pytest.raises(ValueError, match="VelocityLevelArticulatedStepPolicy"):
        _plant(driven_model, mode=ArticulatedActuationMode.AUTONOMOUS)

    # [C9] Invalid joint_damping_scale fails closed even when model has damping=None,
    # and invalid scales fail reset atomically with INVALID_INPUT.
    plant = _plant(
        base_model,
        case_ndim=0,
        gravity=zero_gravity(),
        initial_lifted_configuration=[0.5],
        enable_parameter_overrides=True,
    )
    assert plant.contact_step.damping is None
    assert plant.contact_step.motors is None
    default_params = plant.bind_parameters()
    bad_damp_params = plant.bind_parameters(
        eqx.tree_at(
            lambda p: p.joint_damping_scale,
            default_params.values,
            jnp.asarray(-1.0, dtype=jnp.float64),
        )
    )
    bad_reset = plant.reset(_keys(()), bad_damp_params)
    assert not bool(bad_reset.successful)
    assert int(bad_reset.status) == int(ArticulatedContactStepStatus.INVALID_INPUT)

    good_state = plant.reset(_keys(()), default_params).accepted_state
    bad_step = plant.step(
        _context(good_state, 0.01),
        good_state,
        ArticulatedPlantCommand(jnp.asarray([10.0], dtype=jnp.float64)),
        bad_damp_params,
    )
    assert not bool(bad_step.successful)
    assert int(bad_step.status) == int(ArticulatedContactStepStatus.INVALID_INPUT)

    # [C4] Velocity-policy plant propagates geometry_revision and material_revision.
    vel_plan = NativeArticulatedPlantPlan(
        vel_policy,
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        initial_lifted_configuration=jnp.asarray([0.0]),
        geometry_revision=4,
        material_revision=9,
        activation_distance=0.05,
        route_capacities=route_budget(base_model),
    )
    vel_plant = prepare_articulated_plant(base_model, vel_plan)
    vel_state = vel_plant.reset(_keys(()), vel_plant.bind_parameters()).accepted_state
    vel_res = vel_plant.step(
        _context(vel_state, 0.01), vel_state, None, vel_plant.bind_parameters()
    )
    assert bool(vel_res.successful)
    hist = vel_res.accepted_state.payload.contact_history
    assert hist is not None
    assert int(hist.geometry_revision) == 4
    active_slots = np.flatnonzero(np.asarray(hist.active))
    assert active_slots.size >= 1
    assert int(hist.material_revision[int(active_slots[0])]) == 9

    # [M1] ExecutableSignature distinguishes enable_parameter_overrides / parameter_case_ndim.
    plain_plant = _plant(base_model, case_ndim=1, enable_parameter_overrides=False)
    override_plant = _plant(
        base_model,
        case_ndim=1,
        parameter_case_ndim=1,
        enable_parameter_overrides=True,
    )
    assert (
        plain_plant.execution_signature.signature_id
        != override_plant.execution_signature.signature_id
    )


def test_tgs_policy_plant_lifecycle_rollback_and_policy_guards() -> None:
    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=4,
        velocity_iterations=2,
        substep_pgs_iterations=2,
    )
    with pytest.raises(ValueError, match="use_sparse_mass"):
        NativeArticulatedPlantPlan(
            tgs_policy,
            gravity=standard_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            use_sparse_mass=False,
        )
    with pytest.raises(ValueError, match="bilateral_policy"):
        NativeArticulatedPlantPlan(
            tgs_policy,
            gravity=standard_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            bilateral_policy=BilateralSchurPolicy(),
        )

    model = slider_model(mass=2.0)
    tgs_plan = NativeArticulatedPlantPlan(
        tgs_policy,
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        initial_lifted_configuration=jnp.asarray([0.0]),
        initial_velocity=jnp.asarray([-0.5]),
        case_ndim=1,
        activation_distance=0.05,
        search_backend="exhaustive",
        route_capacities=route_budget(model),
    )
    plant = prepare_articulated_plant(model, tgs_plan)

    vel_plan = NativeArticulatedPlantPlan(
        VelocityLevelArticulatedStepPolicy(velocity_iterations=8, position_iterations=4),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=1,
        activation_distance=0.05,
        search_backend="exhaustive",
        route_capacities=route_budget(model),
    )
    vel_plant = prepare_articulated_plant(model, vel_plan)
    assert (
        pool_execution_signature(plant).method_id
        != pool_execution_signature(vel_plant).method_id
    )

    params = plant.bind_parameters()
    reset = plant.reset(_keys((2,)), params, case_shape=(2,))
    assert bool(jnp.all(reset.successful))
    state = reset.accepted_state
    assert bool(jnp.all(plant.observe(state).fresh))

    # Multi-step TGS rollout: slider impacts floor and rests without tunneling.
    cmd = ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64))
    for _ in range(3):
        step_res = plant.step(_context(state, 0.01), state, cmd, params)
        assert bool(jnp.all(step_res.successful))
        assert isinstance(step_res.evidence, ArticulatedPlantStepEvidence)
        assert isinstance(step_res.evidence.step, TGSArticulatedStepResult)
        state = step_res.accepted_state
    assert np.all(np.asarray(state.payload.velocity)[:, 0] >= -1.0e-3)
    assert np.all(np.asarray(state.payload.configuration)[:, 0] >= -1.0e-3)

    # Refresh succeeds cleanly on TGS plant.
    refreshed = plant.refresh(state)
    assert bool(jnp.all(refreshed.successful))
    assert bool(jnp.all(refreshed.observation.fresh))

    # Atomic casewise rollback on NaN command: case 0 advances, case 1 stays untouched.
    mixed_cmd = ArticulatedPlantCommand(
        jnp.asarray([[30.0], [jnp.nan]], dtype=jnp.float64)
    )
    mixed_res = plant.step(_context(state, 0.01), state, mixed_cmd, params)
    assert np.asarray(mixed_res.successful).tolist() == [True, False]
    assert float(mixed_res.accepted_state.payload.velocity[0, 0]) > float(
        state.payload.velocity[0, 0]
    )
    assert _equal(
        jax.tree.map(lambda leaf: leaf[1], mixed_res.accepted_state.payload),
        jax.tree.map(lambda leaf: leaf[1], state.payload),
    )

    # Revision mismatch rolls back atomically with REVISION_MISMATCH_STATUS.
    stale = eqx.tree_at(
        lambda s: s.payload.geometry_revision,
        state,
        state.payload.geometry_revision + 1,
    )
    mismatch_res = plant.step(_context(stale, 0.01), stale, cmd, params)
    assert not bool(jnp.any(mismatch_res.successful))
    assert np.asarray(mismatch_res.status).tolist() == [
        REVISION_MISMATCH_STATUS,
        REVISION_MISMATCH_STATUS,
    ]
    assert _equal(mismatch_res.accepted_state.payload, stale.payload)


def test_multidof_and_tendon_laws_execute_in_velocity_and_tgs_plants() -> None:
    bodies = RobotNameIDMap(("arm", "base", "finger"))
    base_id = int(bodies.id_for_name("base"))
    arm_id = int(bodies.id_for_name("arm"))
    finger_id = int(bodies.id_for_name("finger"))
    joints = RobotNameIDMap(("ball_j", "hinge_j"))
    ball_id = int(joints.id_for_name("ball_j"))
    hinge_id = int(joints.id_for_name("hinge_j"))

    frames = RobotFramePlan(
        RobotNameIDMap(("arm_tip",)),
        np.asarray([arm_id], dtype=np.int64),
        np.asarray([[0.2, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    route = FixedBodyRoutePlan(("arm_cable",), (0, 2), (base_id, arm_id))
    spatial = SpatialTendonPlan(route, rest_length=0.25, stiffness=25.0, damping=1.0)
    spatial_locals = np.asarray([[0.0, 0.1, 0.0], [0.1, 0.1, 0.0]], dtype=np.float64)
    fixed_t = FixedTendonPlan(
        (0, 1),
        np.asarray([hinge_id], dtype=np.int64),
        np.asarray([1.0], dtype=np.float64),
        tendon_names=("finger_tendon",),
        rest_length=0.0,
        stiffness=20.0,
        damping=0.5,
    )
    model = lower_native_robot_tree(
        "multidof-tendon-plant",
        bodies,
        np.asarray([1.0, 10.0, 0.5], dtype=np.float64),
        np.broadcast_to(0.05 * np.eye(3, dtype=np.float64), (3, 3, 3)),
        np.asarray(
            [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.2, 0.0, 0.0]], dtype=np.float64
        ),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (3, 1)),
        "base",
        (
            NativeTreeJoint("ball_j", "ball", "base", "arm", anchor=(0.1, 0.0, 0.0)),
            NativeTreeJoint(
                "hinge_j",
                "hinge",
                "base",
                "finger",
                anchor=(-0.1, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        multidof_limits=SwingConeLimitPlan(
            np.asarray([ball_id], dtype=np.int64), 0.4, 0.4
        ),
        multidof_damping=MultiDOFJointDampingPlan(
            np.asarray([ball_id], dtype=np.int64), 0.2
        ),
        fixed_tendons=fixed_t,
        spatial_tendons=spatial,
        spatial_tendon_local_positions=spatial_locals,
    )
    assert finger_id >= 0

    # Certified plant fails closed on multidof_damping.
    with pytest.raises(ValueError, match="multidof_damping"):
        prepare_articulated_plant(
            model,
            NativeArticulatedPlantPlan(
                step_policy(),
                gravity=zero_gravity(),
                actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            ),
        )

    prepared_model = model.prepare()
    art = prepared_model.articulation
    hinge_q = art.joint_configuration_slices[
        [int(j) for j in np.asarray(art.joint_ids)].index(hinge_id)
    ].start
    hinge_v = art.joint_velocity_slices[
        [int(j) for j in np.asarray(art.joint_ids)].index(hinge_id)
    ].start
    ball_v = art.joint_velocity_slices[
        [int(j) for j in np.asarray(art.joint_ids)].index(ball_id)
    ]

    q0 = np.asarray(art.reference_configuration(), dtype=np.float64).copy()
    q0[hinge_q] = 0.5  # Stretches fixed tendon (rest_length=0) -> restores toward 0.
    v0 = np.zeros((art.nv,), dtype=np.float64)
    v0[ball_v] = np.asarray([0.0, 3.0, 0.0], dtype=np.float64)

    for policy in (
        VelocityLevelArticulatedStepPolicy(velocity_iterations=12, position_iterations=4),
        TemporalGaussSeidelPolicy(
            substeps=4, velocity_iterations=2, substep_pgs_iterations=2
        ),
    ):
        plan = NativeArticulatedPlantPlan(
            policy,
            gravity=zero_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            initial_lifted_configuration=q0,
            initial_velocity=v0,
        )
        plant = prepare_articulated_plant(model, plan)
        params = plant.bind_parameters()
        state = plant.reset(_keys(()), params).accepted_state
        for _ in range(4):
            res = plant.step(_context(state, 0.01), state, None, params)
            assert bool(res.successful)
            state = res.accepted_state
        obs = plant.observe(state)
        assert bool(obs.finite) and bool(obs.fresh)
        # Fixed tendon pulls the stretched hinge back toward rest length 0 (negative velocity).
        assert float(obs.velocity[hinge_v]) < 0.0
        assert float(obs.lifted_configuration[hinge_q]) < 0.5
        # Multi-DOF damping + spatial tendon slows the ball angular speed below initial 3 rad/s.
        assert float(jnp.linalg.norm(obs.velocity[ball_v])) < 3.0


def test_articulated_plant_refuses_static_height_fields_fail_closed() -> None:
    """C5: plant refuses static heightfields across all policies (no silent fall-through)."""
    body_names = RobotNameIDMap(("base", "drop"))
    base_id = int(body_names.id_for_name("base"))
    drop_id = int(body_names.id_for_name("drop"))
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8], dtype=np.float64),
        np.asarray([0.6], dtype=np.float64),
    )
    hfield = HeightFieldGeometrySpec(
        np.asarray([[0.0, 0.2], [0.1, 0.3]], dtype=np.float64),
        row_scale=1.0,
        column_scale=1.0,
        height_scale=0.5,
    )
    collision = RobotCollisionGeometryPlan(
        RobotNameIDMap(("ball",)),
        (ArticulatedPrimitiveKind.SPHERE,),
        np.asarray([drop_id], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray([0.1], dtype=np.float64),
        np.asarray([0], dtype=np.int64),
        materials=materials,
        height_fields=(hfield,),
        height_field_positions=np.asarray([[-0.5, -0.5, 0.0]], dtype=np.float64),
        height_field_orientations=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        height_field_material_ids=np.asarray([0], dtype=np.int64),
    )
    model = lower_native_robot_tree(
        "hf_bot",
        body_names,
        np.asarray([10.0, 1.0], dtype=np.float64),
        np.stack((np.eye(3), 0.02 * np.eye(3))),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        "base",
        (NativeTreeJoint("drop_z", "prismatic", "base", "drop", axis=(0.0, 0.0, 1.0)),),
        DimensionalScaleContract.si(),
        RobotFramePlan(
            RobotNameIDMap(("root_frame",)),
            np.asarray([base_id], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        ),
        collision=collision,
    )
    assert model.prepare().collision is not None
    for policy in (
        step_policy(),
        VelocityLevelArticulatedStepPolicy(velocity_iterations=8, position_iterations=2),
        TemporalGaussSeidelPolicy(
            substeps=4, velocity_iterations=2, substep_pgs_iterations=2
        ),
    ):
        plan = NativeArticulatedPlantPlan(
            policy,
            gravity=standard_gravity(),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            activation_distance=0.05,
            route_capacities=(0, 0, 0, 0, 0, 0),
        )
        with pytest.raises(ValueError, match="height_fields"):
            prepare_articulated_plant(model, plan)


def test_tgs_admissibility_fails_closed_on_broadphase_overflow_and_traversal_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5: _tgs_admissibility fails closed on watermarks.any_overflow | traversal_exhausted."""
    model = slider_model()
    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=2, velocity_iterations=1, substep_pgs_iterations=1
    )
    plan = NativeArticulatedPlantPlan(
        tgs_policy,
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        activation_distance=2.0,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plant = prepare_articulated_plant(model, plan)
    tgs_step = plant.contact_step
    assert isinstance(tgs_step, PreparedTGSArticulatedStep)
    source = plant.initial_state.mechanics

    baseline = _tgs_admissibility(tgs_step, source)
    assert bool(baseline.successful)
    assert int(baseline.status) == int(ArticulatedContactStepStatus.SUCCESS)

    orig_search = type(tgs_step)._search
    for flag_name in ("any_overflow", "traversal_exhausted"):

        def _failing_search(
            self_step: Any,
            trajectory: Any,
            inflation: Any,
            /,
            *,
            _flag: str = flag_name,
        ) -> tuple[Any, ContactCapacityWatermarks]:
            epoch, wm = orig_search(self_step, trajectory, inflation)
            assert bool(epoch.successful)
            forced_wm = eqx.tree_at(
                lambda w: getattr(w, _flag), wm, jnp.asarray(True, dtype=jnp.bool_)
            )
            return epoch, forced_wm

        monkeypatch.setattr(type(tgs_step), "_search", _failing_search)
        admiss = _tgs_admissibility(tgs_step, source)
        assert not bool(admiss.successful)
        assert int(admiss.status) == int(ArticulatedContactStepStatus.SEARCH_INCOMPLETE)
    monkeypatch.setattr(type(tgs_step), "_search", orig_search)

    # Real broadphase overflow: two spheres contacting a plane with vertex_plane capacity=1!
    body_names = RobotNameIDMap(("base", "drop"))
    base_id = int(body_names.id_for_name("base"))
    drop_id = int(body_names.id_for_name("drop"))
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8], dtype=np.float64),
        np.asarray([0.6], dtype=np.float64),
    )
    two_sphere_coll = RobotCollisionGeometryPlan(
        RobotNameIDMap(("left_ball", "right_ball")),
        (ArticulatedPrimitiveKind.SPHERE, ArticulatedPrimitiveKind.SPHERE),
        np.asarray([drop_id, drop_id], dtype=np.int64),
        np.asarray([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float64),
        np.asarray([0.1, 0.1], dtype=np.float64),
        np.asarray([0, 0], dtype=np.int64),
        materials=materials,
        plane_names=RobotNameIDMap(("floor",)),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        plane_material_ids=np.asarray([0], dtype=np.int64),
    )
    two_sphere_model = lower_native_robot_tree(
        "two_sphere",
        body_names,
        np.asarray([10.0, 1.0], dtype=np.float64),
        np.stack((np.eye(3), 0.05 * np.eye(3))),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]], dtype=np.float64),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        "base",
        (NativeTreeJoint("slide_z", "prismatic", "base", "drop", axis=(0.0, 0.0, 1.0)),),
        DimensionalScaleContract.si(),
        RobotFramePlan(
            RobotNameIDMap(("root_frame",)),
            np.asarray([base_id], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        ),
        collision=two_sphere_coll,
    )
    tight_plan = NativeArticulatedPlantPlan(
        tgs_policy,
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        activation_distance=0.5,
        search_backend="exhaustive",
        route_capacities=(0, 0, 0, 0, 1, 0),
    )
    tight_plant = prepare_articulated_plant(two_sphere_model, tight_plan)
    tight_reset = tight_plant.reset(_keys(()), tight_plant.bind_parameters())
    assert not bool(tight_reset.successful)
    assert int(tight_reset.status) == int(ArticulatedContactStepStatus.SEARCH_INCOMPLETE)
