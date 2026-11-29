#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from contextlib import closing
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import phydrax as phx


def test_production_plateau_publishes_once_across_resume(tmp_path: Path) -> None:
    solver = phx.solver
    method = solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.zeros_like(state)
    )
    manifest = solver.ProductionCaseManifest(
        problem_id="stationary-zero-state",
        method_id=method.method_id,
        precision_id="float64",
        topology_id="one-state",
        geometry_layout_id="static",
        dtype="float64",
    )
    moment = solver.StreamingMomentPlan(
        lambda time, state, args: jnp.mean(state),
        value_shape=(),
        plan_id="state-mean",
    )
    graph = solver.AcceptedStepTriggerGraph(
        (solver.AcceptedStepTrigger(0.0),), debounce_steps=1
    )
    plan = solver.ProductionRunPlan(
        method,
        solver.RobustRetryPolicy(),
        step_size=0.125,
        end_time=0.5,
        maximum_steps=4,
        checkpoint_interval=2,
        moments=(moment,),
        trigger_bindings=(
            solver.ProductionTriggerBinding(
                "zero-plateau", graph, (0,), "publish", "publish-zero-plateau"
            ),
        ),
    )
    published: list[tuple[str, np.ndarray]] = []

    def writer(event_id: str, snapshot: np.ndarray) -> None:
        published.append((event_id, snapshot))

    initial_value = jnp.zeros((1,), dtype=jnp.float64)
    with closing(
        solver.DurableCheckpointStore(
            tmp_path / "checkpoints", manifest, solver.CheckpointGenerationPolicy(2)
        )
    ) as store:
        with solver.ByteBoundedAsyncPublisher(writer, maximum_pending_bytes=8) as first:
            prepared = solver.PreparedProductionRun(
                manifest, plan, store, publisher=first
            )
            step_one, transition = prepared.step(prepared.initial_state(initial_value))
            assert transition.successful
            assert step_one.trigger_states[0].debounce_counter == 1
            assert step_one.output_cursor == 0

            step_two, transition = prepared.step(step_one)
            assert transition.successful
            assert step_two.output_cursor == 1
            assert step_two.trigger_states[0].fire_count == 1
            [(event_id, snapshot)] = published
            np.testing.assert_array_equal(snapshot, (0.0,))
            assert first.acknowledged_event_ids == {event_id}

        with solver.ByteBoundedAsyncPublisher(writer, maximum_pending_bytes=8) as second:
            prepared = solver.PreparedProductionRun(
                manifest, plan, store, publisher=second
            )
            resumed = prepared.resume(prepared.initial_state(initial_value))
            assert resumed.step_index == 2
            assert resumed.output_cursor == 1
            assert resumed.trigger_states[0].trigger_states[0].latched
            assert resumed.trigger_states[0].debounce_counter == 2

            result = prepared.run(resumed)
            assert result.successful
            assert result.state.step_index == 4
            assert result.state.output_cursor == 1
            assert result.state.trigger_states[0].fire_count == 1
            assert not second.acknowledged_event_ids
    assert len(published) == 1
