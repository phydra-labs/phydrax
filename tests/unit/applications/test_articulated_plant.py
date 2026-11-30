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

from phydrax.applications.contact._articulated_step import (
    ArticulatedActuationMode,
    ArticulatedContactStepStatus,
)
from phydrax.applications.contact._velocity_step import (
    VelocityArticulatedStepResult,
    VelocityLevelArticulatedStepPolicy,
)
from phydrax.applications.robotics._articulated_plant import (
    ArticulatedPlantCommand,
    ArticulatedPlantParameters,
    ArticulatedPlantStepEvidence,
    NativeArticulatedPlantPlan,
    pool_execution_signature,
    prepare_articulated_plant,
    PreparedArticulatedPlant,
    REVISION_MISMATCH_STATUS,
)
from phydrax.discretization.particle._articulated_bilateral import BilateralSchurPolicy
from phydrax.discretization.particle._rigid_joint_laws import ImplicitJointDrivePlan
from phydrax.dynamics import PlantRuntimeState, PlantStepContext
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
