#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Offline and diagnostic rollout health probes for articulated robotics."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.contact._articulated_step import ArticulatedActuationMode
from phydrax.applications.contact._velocity_step import (
    VelocityLevelArticulatedStepPolicy,
)
from phydrax.applications.robotics._articulated_plant import (
    ArticulatedPlantCommand,
    NativeArticulatedPlantPlan,
    prepare_articulated_plant,
    PreparedArticulatedPlant,
)
from phydrax.applications.robotics._rollout_diagnostics import (
    _grasp_slip_metrics,
    analyze_rollout_health,
    diagnose_initial_model_health,
    diagnose_timestep_scaling,
    RolloutHealthPolicy,
)
from phydrax.dynamics import PlantStepContext
from tests._support.native_articulated import (
    LBVH_TRAVERSAL_VISITS,
    pendulum_model,
    route_budget,
    slider_model,
    standard_gravity,
    step_policy,
)


def _plant(
    model: Any,
    /,
    *,
    case_ndim: int = 0,
    initial_lifted_configuration: Any = None,
    route_capacities: tuple[int, int, int, int, int, int] | None = None,
) -> PreparedArticulatedPlant:
    plan = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        initial_lifted_configuration=initial_lifted_configuration,
        case_ndim=case_ndim,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model)
        if route_capacities is None
        else route_capacities,
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    return prepare_articulated_plant(model, plan)


def test_initial_model_health_detects_healthy_and_faulty_rest_poses() -> None:
    healthy_plant = _plant(
        slider_model(), case_ndim=0, route_capacities=(0, 0, 0, 0, 4, 0)
    )
    report = diagnose_initial_model_health(healthy_plant)
    assert bool(report.initial_admissible)
    assert bool(report.healthy)
    assert report.warnings == ()

    # Deliberate fault: tight capacity headroom triggers high-utilization warning.
    tight_plant = _plant(slider_model(), case_ndim=0)
    tight_report = diagnose_initial_model_health(tight_plant)
    assert not bool(tight_report.healthy)
    assert "high-initial-capacity-utilization" in tight_report.warnings

    # Deliberate fault: initial rest-pose self-overlap into ground plane.
    overlapping = _plant(
        slider_model(),
        case_ndim=0,
        initial_lifted_configuration=jnp.asarray([-0.05]),
    )
    overlap_report = diagnose_initial_model_health(overlapping)
    assert not bool(overlap_report.healthy)
    assert "initial-rest-pose-self-overlap" in overlap_report.warnings

    # Deliberate fault: tight mass/inertia conditioning warning threshold.
    strict_policy = RolloutHealthPolicy(max_inertia_aspect_warning=0.5)
    strict_report = diagnose_initial_model_health(healthy_plant, policy=strict_policy)
    assert not bool(strict_report.healthy)
    assert "extreme-inertia-aspect-ratio" in strict_report.warnings


def test_rollout_health_detects_healthy_rollout_rollbacks_and_frozen_frames() -> None:
    plant = _plant(pendulum_model(), case_ndim=0)
    params = plant.bind_parameters()
    state = plant.reset(jax.random.key(0), params).accepted_state
    dt = 0.005
    results = []
    for _ in range(4):
        ctx = PlantStepContext(state.time, state.time + dt, state.step_index)
        res = plant.step(ctx, state, ArticulatedPlantCommand(jnp.asarray([0.5])), params)
        results.append(res)
        state = res.accepted_state

    healthy = analyze_rollout_health(
        results,
        step_size=dt,
        activation_distance=0.05,
        characteristic_half_extent=0.1,
    )
    assert healthy.step_count == 4
    assert float(healthy.accepted_rate) == 1.0
    assert float(healthy.rollback_rate) == 0.0
    assert not bool(healthy.frozen_frame_detected)
    assert bool(healthy.healthy)
    assert healthy.warnings == ()

    # Deliberate fault: NaN command triggers rollback & frozen-frame warning.
    ctx = PlantStepContext(state.time, state.time + dt, state.step_index)
    bad_a = plant.step(
        ctx, state, ArticulatedPlantCommand(jnp.asarray([jnp.nan])), params
    )
    bad_b = plant.step(
        ctx, bad_a.accepted_state, ArticulatedPlantCommand(jnp.asarray([jnp.nan])), params
    )
    faulty = analyze_rollout_health([bad_a, bad_b], step_size=dt)
    assert float(faulty.rollback_rate) == 1.0
    assert not bool(faulty.healthy)
    assert "step-rollbacks-detected" in faulty.warnings

    # Deliberate fault: velocity burst under tight burst threshold.
    burst_report = analyze_rollout_health(
        results,
        step_size=dt,
        policy=RolloutHealthPolicy(max_velocity_burst_ratio=1.0e-6),
    )
    assert "velocity-burst-detected" in burst_report.warnings

    # Deliberate fault: frozen frames with repeated identical actuated step.
    frozen_entry = eqx.tree_at(
        lambda r: r.accepted_state.payload.configuration,
        results[1],
        results[0].accepted_state.payload.configuration,
    )
    frozen_report = analyze_rollout_health([results[0], frozen_entry], step_size=dt)
    assert bool(frozen_report.frozen_frame_detected)
    assert "frozen-frames-detected" in frozen_report.warnings


def test_timestep_scaling_probe_reports_refinement_convergence() -> None:
    plant = _plant(pendulum_model(), case_ndim=0)
    params = plant.bind_parameters()
    state = plant.reset(jax.random.key(0), params).accepted_state

    def command_fn(time_val: jax.Array, idx: int) -> ArticulatedPlantCommand:
        del time_val, idx
        return ArticulatedPlantCommand(jnp.asarray([0.25]))

    scaling = diagnose_timestep_scaling(
        plant,
        state,
        command_fn,
        params,
        duration=0.02,
        step_sizes=(0.01, 0.005, 0.0025),
    )
    assert scaling.step_sizes == (0.01, 0.005, 0.0025)
    assert bool(scaling.all_successful)
    errors = np.asarray(scaling.endpoint_configuration_errors)
    assert errors.shape == (2,)
    assert errors[1] < errors[0]
    assert float(scaling.estimated_order) > 0.5

    with pytest.raises(ValueError, match="at least two distinct"):
        diagnose_timestep_scaling(
            plant, state, command_fn, params, duration=0.02, step_sizes=(0.01,)
        )


def test_rollout_diagnostics_support_velocity_level_plant() -> None:
    model = slider_model()
    plan = NativeArticulatedPlantPlan(
        VelocityLevelArticulatedStepPolicy(
            velocity_iterations=16,
            position_iterations=6,
            speculative_margin=0.01,
        ),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=0,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=(0, 0, 0, 0, 4, 0),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plant = prepare_articulated_plant(model, plan)
    init_report = diagnose_initial_model_health(plant)
    assert bool(init_report.initial_admissible)
    assert bool(init_report.healthy)

    params = plant.bind_parameters()
    state = plant.reset(jax.random.key(0), params).accepted_state
    dt = 0.005
    entries = []
    for _ in range(3):
        ctx = PlantStepContext(state.time, state.time + dt, state.step_index)
        res = plant.step(ctx, state, ArticulatedPlantCommand(jnp.asarray([0.0])), params)
        entries.append(res)
        state = res.accepted_state
    rollout = analyze_rollout_health(
        entries,
        step_size=dt,
        activation_distance=0.05,
        characteristic_half_extent=0.1,
    )
    assert rollout.step_count == 3
    assert float(rollout.accepted_rate) == 1.0
    assert bool(rollout.healthy)


def test_batched_initial_health_velocity_burst_grasp_slip_and_floating_scaling() -> None:
    # [H1] diagnose_initial_model_health inspects ALL worlds in a batch (catches world-1 fault)
    # and rejects 0-case batches.
    batched_plant = _plant(
        slider_model(), case_ndim=1, route_capacities=(0, 0, 0, 0, 4, 0)
    )
    params = batched_plant.bind_parameters()
    state = batched_plant.reset(
        jax.random.split(jax.random.key(0), 2), params, case_shape=(2,)
    ).accepted_state
    faulty_world1 = eqx.tree_at(
        lambda s: s.payload.configuration,
        state,
        jnp.asarray([[0.05], [-0.05]], dtype=jnp.float64),
    )
    rep = diagnose_initial_model_health(batched_plant, faulty_world1)
    assert not bool(rep.healthy)
    assert "initial-rest-pose-self-overlap" in rep.warnings
    assert float(rep.minimum_contact_gap) < -0.01

    empty_batch = jax.tree.map(lambda leaf: leaf[:0], state.payload)
    with pytest.raises(ValueError, match="at least one case"):
        diagnose_initial_model_health(batched_plant, empty_batch)

    # [H3] Per-world velocity burst detection on batched rollout (world 0 steady, world 1 spikes).
    pend_plant = _plant(pendulum_model(obstacle_angle=None), case_ndim=1)
    p_params = pend_plant.bind_parameters()
    p_state = pend_plant.reset(
        jax.random.split(jax.random.key(1), 2), p_params, case_shape=(2,)
    ).accepted_state
    dt = 0.005
    p_entries = []
    for step_idx in range(4):
        cmd_vals = jnp.asarray(
            [[0.5], [0.0 if step_idx < 3 else 50.0]], dtype=jnp.float64
        )
        ctx = PlantStepContext(p_state.time, p_state.time + dt, p_state.step_index)
        res = pend_plant.step(ctx, p_state, ArticulatedPlantCommand(cmd_vals), p_params)
        p_entries.append(res)
        p_state = res.accepted_state
    burst_rep = analyze_rollout_health(
        p_entries,
        step_size=dt,
        policy=RolloutHealthPolicy(max_velocity_burst_ratio=5.0),
    )
    assert "velocity-burst-detected" in burst_rep.warnings

    # [H3] case_ndim=2 grasp slip detects slip in batch index (1, 1).
    eye = np.eye(4, dtype=np.float64)
    init_frames = np.broadcast_to(eye, (2, 2, 2, 4, 4)).copy()
    curr_frames = init_frames.copy()
    curr_frames[1, 1, 1, 0, 3] = 0.02
    pos_slip, rot_slip = _grasp_slip_metrics([init_frames, curr_frames], [(0, 1)])
    assert pos_slip == pytest.approx(0.02, abs=1.0e-12)
    assert rot_slip == pytest.approx(0.0, abs=1.0e-12)

    # [H2] Floating-base quaternion timestep scaling uses manifold geodesic error.
    from phydrax import DimensionalScaleContract
    from phydrax.applications.robotics._native_model import (
        lower_native_robot_tree,
        RobotFramePlan,
        RobotNameIDMap,
    )

    bodies = RobotNameIDMap(("body",))
    free_model = lower_native_robot_tree(
        "free-body",
        bodies,
        np.asarray([2.0], dtype=np.float64),
        np.asarray([np.diag([0.05, 0.08, 0.1])], dtype=np.float64),
        np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        "body",
        (),
        DimensionalScaleContract.si(),
        RobotFramePlan(
            RobotNameIDMap(("com",)),
            np.asarray([bodies.ids[0]], dtype=np.int64),
            np.asarray([[0.0, 0.0, 0.0]]),
            np.asarray([[1.0, 0.0, 0.0, 0.0]]),
        ),
        root_motion="free",
    )
    free_plan = NativeArticulatedPlantPlan(
        VelocityLevelArticulatedStepPolicy(
            velocity_iterations=8,
            position_iterations=0,
            gyroscopic_mode="cayley",
        ),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        initial_lifted_configuration=jnp.asarray(
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64
        ),
        initial_velocity=jnp.asarray([0.2, 0.0, 0.0, 0.5, 0.8, 0.3], dtype=jnp.float64),
        case_ndim=1,
    )
    free_plant = prepare_articulated_plant(free_model, free_plan)
    f_params = free_plant.bind_parameters()
    f_state = free_plant.reset(
        jax.random.split(jax.random.key(2), 2), f_params, case_shape=(2,)
    ).accepted_state
    scaling = diagnose_timestep_scaling(
        free_plant,
        f_state,
        lambda t, idx: None,
        f_params,
        duration=0.02,
        step_sizes=(0.01, 0.005, 0.0025),
    )
    assert bool(scaling.all_successful)
    errs = np.asarray(scaling.endpoint_configuration_errors)
    assert errs.shape == (2,)
    assert np.all(np.isfinite(errs))
    assert errs[1] < errs[0]
