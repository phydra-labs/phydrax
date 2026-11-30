#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Heterogeneous multi-embodiment articulated workset contracts."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.contact._articulated_step import ArticulatedActuationMode
from phydrax.applications.robotics._articulated_plant import (
    ArticulatedPlantCommand,
    NativeArticulatedPlantPlan,
    prepare_articulated_plant,
    PreparedArticulatedPlant,
)
from phydrax.applications.robotics._heterogeneous_workset import (
    articulated_workset_signature,
    HeterogeneousArticulatedWorksetPlan,
    HeterogeneousWorksetMember,
)
from phydrax.dynamics import PlantRuntimeState, PlantStepResult
from tests._support.native_articulated import (
    LBVH_TRAVERSAL_VISITS,
    pendulum_model,
    route_budget,
    slider_model,
    standard_gravity,
    step_policy,
)


def _build_plant(model: Any, /, *, case_ndim: int = 1) -> PreparedArticulatedPlant:
    plan = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=case_ndim,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    return prepare_articulated_plant(model, plan)


def _trees_equal(left: Any, right: Any) -> bool:
    return all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
    )


def test_heterogeneous_workset_groups_signatures_and_is_permutation_invariant() -> None:
    slider = _build_plant(slider_model(), case_ndim=1)
    pendulum = _build_plant(pendulum_model(), case_ndim=0)

    m_slider_a = HeterogeneousWorksetMember("slider-a", slider, world_count=2)
    m_slider_b = HeterogeneousWorksetMember("slider-b", slider, world_count=3)
    m_pendulum = HeterogeneousWorksetMember("pendulum-0", pendulum, world_count=1)

    assert (
        articulated_workset_signature(slider).signature_id
        != articulated_workset_signature(pendulum).signature_id
    )

    plan_abc = HeterogeneousArticulatedWorksetPlan((m_slider_a, m_pendulum, m_slider_b))
    plan_cba = HeterogeneousArticulatedWorksetPlan((m_slider_b, m_slider_a, m_pendulum))
    assert plan_abc.semantic_ids == ("pendulum-0", "slider-a", "slider-b")
    assert plan_abc.plan_id == plan_cba.plan_id
    assert plan_abc.signature_group_count == 2
    assert plan_abc.total_world_count == 6

    ws_a = plan_abc.prepare()
    ws_b = plan_cba.prepare()
    assert ws_a.workset_id == ws_b.workset_id

    root_key = jax.random.key(42)
    reset_a = ws_a.reset(root_key)
    reset_b = ws_b.reset(root_key)
    assert bool(reset_a.all_successful)
    assert _trees_equal(reset_a.states, reset_b.states)

    commands = {
        "pendulum-0": ArticulatedPlantCommand(jnp.asarray([0.2])),
        "slider-a": ArticulatedPlantCommand(jnp.asarray([[30.0], [0.0]])),
        "slider-b": ArticulatedPlantCommand(jnp.asarray([[0.0], [25.0], [0.0]])),
    }
    step_a = ws_a.step(reset_a.states, commands, step_size=0.01)
    step_b = ws_b.step(reset_b.states, commands, step_size=0.01)
    assert bool(step_a.all_successful)
    assert _trees_equal(step_a.states, step_b.states)


def test_heterogeneous_workset_semantic_rng_invariance_and_casewise_isolation() -> None:
    slider = _build_plant(slider_model(), case_ndim=1)
    pendulum = _build_plant(pendulum_model(), case_ndim=0)

    ws_single = HeterogeneousArticulatedWorksetPlan(
        (HeterogeneousWorksetMember("slider-main", slider, world_count=2),)
    ).prepare()
    ws_mixed = HeterogeneousArticulatedWorksetPlan(
        (
            HeterogeneousWorksetMember("slider-main", slider, world_count=2),
            HeterogeneousWorksetMember("pendulum-extra", pendulum, world_count=1),
        )
    ).prepare()

    root_key = jax.random.key(7)
    key_single = ws_single.semantic_keys(root_key)[0]
    key_mixed = ws_mixed.semantic_keys(root_key)[
        ws_mixed.semantic_ids.index("slider-main")
    ]
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(key_single)),
        np.asarray(jax.random.key_data(key_mixed)),
    )

    reset = ws_mixed.reset(root_key)
    bad_commands = {
        "slider-main": ArticulatedPlantCommand(jnp.asarray([[30.0], [jnp.nan]])),
        "pendulum-extra": ArticulatedPlantCommand(jnp.asarray([0.1])),
    }
    stepped = ws_mixed.step(reset.states, bad_commands, step_size=0.01)
    assert not bool(stepped.all_successful)
    slider_res = stepped.result_for("slider-main")
    pendulum_res = stepped.result_for("pendulum-extra")
    assert isinstance(slider_res, PlantStepResult)
    assert isinstance(pendulum_res, PlantStepResult)
    assert np.asarray(slider_res.successful).tolist() == [True, False]
    assert bool(pendulum_res.successful)


def test_heterogeneous_workset_validation_rejects_invalid_inputs() -> None:
    pendulum = _build_plant(pendulum_model(), case_ndim=0)
    with pytest.raises(ValueError, match="world_count == 1"):
        HeterogeneousWorksetMember("p0", pendulum, world_count=2)
    with pytest.raises(ValueError, match="non-empty"):
        HeterogeneousWorksetMember("   ", pendulum, world_count=1)
    with pytest.raises(ValueError, match="positive integer"):
        HeterogeneousWorksetMember("p0", pendulum, world_count=0)

    ws = HeterogeneousArticulatedWorksetPlan(
        (HeterogeneousWorksetMember("p0", pendulum, world_count=1),)
    ).prepare()
    reset = ws.reset(jax.random.key(0))
    with pytest.raises(KeyError, match="Unknown semantic_ids"):
        ws.step(reset.states, {"missing": None}, step_size=0.01)
    with pytest.raises(ValueError, match="step_size"):
        ws.step(
            reset.states,
            {"p0": ArticulatedPlantCommand(jnp.asarray([0.0]))},
        )


def test_heterogeneous_workset_batch_guards_default_params_and_initial_time_dtype() -> (
    None
):
    model = slider_model()
    # [C8] Two plants with identical PoolExecutionSignature but differing geometry_revision
    # MUST NOT crash by batching into member 0's plant!
    plan_rev0 = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=1,
        geometry_revision=0,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plan_rev1 = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=1,
        geometry_revision=1,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plant_rev0 = prepare_articulated_plant(model, plan_rev0)
    plant_rev1 = prepare_articulated_plant(model, plan_rev1)
    assert (
        articulated_workset_signature(plant_rev0).signature_id
        == articulated_workset_signature(plant_rev1).signature_id
    )
    assert plant_rev0.plant_id != plant_rev1.plant_id

    ws_revs = HeterogeneousArticulatedWorksetPlan(
        (
            HeterogeneousWorksetMember("rev-0", plant_rev0, world_count=2),
            HeterogeneousWorksetMember("rev-1", plant_rev1, world_count=2),
        )
    ).prepare()
    reset_revs = ws_revs.reset(jax.random.key(1), initial_time=0)
    assert bool(reset_revs.all_successful)
    # [L1] Integer initial_time matches PreparedArticulatedPlant.reset float32 contract.
    state_rev0 = reset_revs.state_for("rev-0")
    assert isinstance(state_rev0, PlantRuntimeState)
    assert state_rev0.time.dtype == jnp.float32
    step_revs = ws_revs.step(
        reset_revs.states,
        {
            "rev-0": ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64)),
            "rev-1": ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64)),
        },
        step_size=0.01,
    )
    assert bool(step_revs.all_successful)

    # [C8] parameter_case_ndim=1 with world_count > 1 and default parameters (None) succeeds
    # on reset and batched step, while foreign PlantParameters are refused!
    plan_pc = NativeArticulatedPlantPlan(
        step_policy(),
        gravity=standard_gravity(),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        case_ndim=1,
        parameter_case_ndim=1,
        enable_parameter_overrides=True,
        activation_distance=0.05,
        search_backend="lbvh",
        route_capacities=route_budget(model),
        maximum_traversal_visits=LBVH_TRAVERSAL_VISITS,
    )
    plant_pc = prepare_articulated_plant(model, plan_pc)
    ws_pc = HeterogeneousArticulatedWorksetPlan(
        (
            HeterogeneousWorksetMember("pc-a", plant_pc, world_count=2),
            HeterogeneousWorksetMember("pc-b", plant_pc, world_count=3),
        )
    ).prepare()
    reset_pc = ws_pc.reset(jax.random.key(2))
    assert bool(reset_pc.all_successful)
    step_pc = ws_pc.step(
        reset_pc.states,
        {
            "pc-a": ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64)),
            "pc-b": ArticulatedPlantCommand(jnp.zeros((3, 1), dtype=jnp.float64)),
        },
        step_size=0.01,
    )
    assert bool(step_pc.all_successful)

    # Foreign PlantParameters (from plant_rev0) MUST be refused in batched group!
    foreign_params = plant_rev0.bind_parameters()
    with pytest.raises(ValueError, match="schema_id|numeric_revision"):
        ws_pc.step(
            reset_pc.states,
            {
                "pc-a": ArticulatedPlantCommand(jnp.zeros((2, 1), dtype=jnp.float64)),
                "pc-b": ArticulatedPlantCommand(jnp.zeros((3, 1), dtype=jnp.float64)),
            },
            step_size=0.01,
            parameters_by_id={"pc-a": foreign_params},
        )
