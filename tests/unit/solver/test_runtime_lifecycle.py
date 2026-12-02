#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from threading import current_thread, Thread
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.solver._runtime_lifecycle as lifecycle_module
from phydrax.solver._runtime_lifecycle import (
    AcceptedStepTrigger,
    AcceptedStepTriggerGraph,
    BoundedAsyncPublisher,
    ByteBoundedAsyncPublisher,
    ExactTimeSchedule,
    read_runtime_checkpoint,
    RuntimeCheckpointEncodingPlan,
    RuntimeCheckpointEnvelope,
    RuntimeCheckpointLeafBinding,
    StreamingMomentPlan,
    StreamingObservablePlan,
    write_runtime_checkpoint,
)


def test_trigger_graph_debounces_persistent_conditions_and_staggered_crossings() -> None:
    graph = AcceptedStepTriggerGraph(
        (
            AcceptedStepTrigger(1.0),
            AcceptedStepTrigger(2.0),
        ),
        operation="all",
        debounce_steps=1,
    )
    state = graph.initial_state()
    fires = []
    for values in ((1.1, 0.0), (1.1, 2.1), (1.1, 2.1)):
        fire, state = graph.evaluate(
            tuple(jnp.asarray(value) for value in values),
            state,
            accepted=True,
        )
        fires.append(bool(fire))
    assert fires == [False, False, True]
    assert state.fire_count == 1


def test_exact_schedule_observable_and_trigger_are_restartable() -> None:
    schedule = ExactTimeSchedule(jnp.asarray((0.25, 0.5, 1.0)))
    np.testing.assert_allclose(schedule.clamp_step(0.2, 0.2, 0), 0.05)
    assert schedule.advance_cursor(0.5, 0) == 2

    observable = StreamingObservablePlan(
        "mass",
        lambda time, state, args: jnp.sum(state),
        "mean",
    )
    state = observable.initial_state(())
    state = observable.update(0.1, state, jnp.asarray((1.0, 2.0)))
    state = observable.update(0.2, state, jnp.asarray((3.0, 4.0)))
    np.testing.assert_allclose(observable.value(state), 5.0)
    merged = observable.merge(state, observable.initial_state(()))
    np.testing.assert_allclose(observable.value(merged), 5.0)

    trigger = AcceptedStepTrigger(4.0, hysteresis=0.5)
    trigger_state = trigger.initial_state()
    fire, trigger_state = trigger.evaluate(4.2, trigger_state, accepted=True)
    assert fire
    fire, trigger_state = trigger.evaluate(4.3, trigger_state, accepted=True)
    assert not fire
    _fire, trigger_state = trigger.evaluate(3.4, trigger_state, accepted=True)
    fire, trigger_state = trigger.evaluate(4.1, trigger_state, accepted=True)
    assert fire
    assert trigger_state.fire_count == 2


def test_runtime_checkpoint_identity_is_content_derived() -> None:
    first = RuntimeCheckpointEnvelope(
        {"state": jnp.asarray((1.0, 2.0))},
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
    )
    repeated = RuntimeCheckpointEnvelope(
        {"state": jnp.asarray((1.0, 2.0))},
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
    )
    changed = RuntimeCheckpointEnvelope(
        {"state": jnp.asarray((1.0, 3.0))},
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
    )
    assert first.checkpoint_id == repeated.checkpoint_id
    assert first.checkpoint_id != changed.checkpoint_id


@pytest.mark.parametrize(
    ("direction", "hysteresis", "retained_value", "release_value"),
    (
        pytest.param("above", 0.0, 1.0, 0.75, id="above-plateau"),
        pytest.param("below", 0.0, 1.0, 1.25, id="below-plateau"),
        pytest.param("above", 0.5, 0.75, 0.5, id="above-hysteresis"),
        pytest.param("below", 0.5, 1.25, 1.5, id="below-hysteresis"),
    ),
)
def test_threshold_activation_stays_latched_until_release(
    direction: Literal["above", "below"],
    hysteresis: float,
    retained_value: float,
    release_value: float,
) -> None:
    trigger = AcceptedStepTrigger(1.0, direction=direction, hysteresis=hysteresis)
    fire, state = trigger.evaluate(1.0, trigger.initial_state(), accepted=True)
    assert fire
    assert state.latched

    fire, state = trigger.evaluate(retained_value, state, accepted=True)
    assert not fire
    assert state.latched
    assert state.fire_count == 1

    fire, state = trigger.evaluate(release_value, state, accepted=False)
    assert not fire
    assert state.latched
    assert state.last_value == retained_value

    fire, state = trigger.evaluate(release_value, state, accepted=True)
    assert not fire
    assert not state.latched

    fire, state = trigger.evaluate(1.0, state, accepted=True)
    assert fire
    assert state.latched
    assert state.fire_count == 2


def test_trigger_graph_debounces_accepted_plateau_steps_only() -> None:
    graph = AcceptedStepTriggerGraph((AcceptedStepTrigger(1.0),), debounce_steps=1)
    fire, state = graph.evaluate((1.0,), graph.initial_state(), accepted=True)
    assert not fire
    assert state.debounce_counter == 1

    fire, state = graph.evaluate((0.0,), state, accepted=False)
    assert not fire
    assert state.trigger_states[0].latched
    assert state.trigger_states[0].last_value == 1.0
    assert state.debounce_counter == 1
    assert state.fire_count == 0

    fire, state = graph.evaluate((1.0,), state, accepted=False)
    assert not fire
    assert state.debounce_counter == 1
    assert state.fire_count == 0

    fire, state = graph.evaluate((1.0,), state, accepted=True)
    assert fire
    assert state.debounce_counter == 2
    assert state.fire_count == 1

    fire, state = graph.evaluate((1.0,), state, accepted=True)
    assert not fire
    assert state.fire_count == 1


def test_runtime_checkpoint_roundtrip_binds_all_compatibility_ids(tmp_path: Any) -> None:
    state = {"solution": jnp.arange(6.0).reshape((3, 2))}
    controller = {"previous_error": jnp.asarray(0.25)}
    observer = ({"sum": jnp.asarray((1.0, 2.0))},)
    rng = {"key": jnp.asarray((3, 7), dtype=jnp.uint32)}
    envelope = RuntimeCheckpointEnvelope(
        state,
        time=1.25,
        step_index=12,
        schedule_cursor=3,
        mesh_id="mesh-a",
        method_id="method-a",
        precision_id="float64",
        topology_epoch_id="epoch-a",
        controller_state=controller,
        observer_states=observer,
        rng_state=rng,
        partition_id="partition-a",
    )
    path = write_runtime_checkpoint(tmp_path / "runtime.phx", envelope)
    restored = read_runtime_checkpoint(
        path,
        state_template=state,
        mesh_id="mesh-a",
        method_id="method-a",
        precision_id="float64",
        topology_epoch_id="epoch-a",
        controller_template=controller,
        observer_templates=observer,
        rng_template=rng,
        partition_id="partition-a",
    )
    np.testing.assert_array_equal(restored.state["solution"], state["solution"])
    assert restored.step_index == 12
    assert restored.schedule_cursor == 3
    assert restored.checkpoint_id == envelope.checkpoint_id


def test_bounded_async_publisher_snapshots_drains_and_propagates_context(
    phydrax_events: Any,
) -> None:
    published = []

    def writer(value: Any) -> None:
        published.append(value)
        phx.logging.emit(
            "INFO",
            "output.writer.completed",
            "Writer completed",
        )

    source = np.asarray((1.0, 2.0))
    with phx.logging.context(run_id="publisher-run"):
        with BoundedAsyncPublisher(writer, maximum_pending=1) as publisher:
            publisher.publish({"value": source})
            source[:] = -1.0
            publisher.drain()
            assert publisher.pending_count == 0
    np.testing.assert_array_equal(published[0]["value"], (1.0, 2.0))
    writer_event = phydrax_events.records("output.writer.completed")[-1]
    assert writer_event["context"]["run_id"] == "publisher-run"
    assert phydrax_events.records("output.publication.completed")


def test_windowed_time_moments_and_batch_means_restart_exactly(tmp_path: Any) -> None:
    plan = StreamingMomentPlan(
        lambda time, state, args: state,
        weighting="time",
        window_start=0.2,
        window_end=0.6,
        batch_duration=0.2,
        maximum_batches=2,
        plan_id="windowed-batches",
    )
    state = plan.initial_state()
    state = plan.update(0.1, jnp.asarray(1.0), state, previous_time=0.0)
    assert state.weight == 0.0
    state = plan.update(0.3, jnp.asarray(2.0), state, previous_time=0.1)
    envelope = RuntimeCheckpointEnvelope(
        jnp.asarray(0.0),
        time=0.3,
        step_index=2,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
        observer_states=(state,),
    )
    path = write_runtime_checkpoint(tmp_path / "batch.phx", envelope)
    restored = read_runtime_checkpoint(
        path,
        state_template=jnp.asarray(0.0),
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
        observer_templates=(plan.initial_state(),),
    ).observer_states[0]
    restored = plan.update(0.5, jnp.asarray(4.0), restored, previous_time=0.3)
    restored = plan.update(0.7, jnp.asarray(6.0), restored, previous_time=0.5)
    np.testing.assert_allclose(restored.weight, 0.4)
    np.testing.assert_allclose(restored.mean, 4.0)
    np.testing.assert_allclose(plan.batch_mean_standard_error(restored), 1.0)


def test_runtime_checkpoint_leafwise_hermitian_encoding_roundtrip(tmp_path: Any) -> None:
    space = phx.discretization.TensorSpectralPlan(
        (phx.discretization.FourierBasisPlan(8),),
        axis_names=("x",),
    ).prepare((phx.discretization.AxisDomain.periodic(0.0, 1.0),))
    coordinates = phx.discretization.HermitianSpectralCoordinates(space)
    spectral = space.project(jnp.sin(2.0 * jnp.pi * space.axes[0].nodes))
    state = {"native": jnp.asarray((3.0,)), "spectral": spectral}
    encoding = RuntimeCheckpointEncodingPlan(
        (RuntimeCheckpointLeafBinding(1, coordinates, coordinates.evidence),)
    )
    envelope = RuntimeCheckpointEnvelope(
        state,
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
        encoding_plan=encoding,
    )
    path = write_runtime_checkpoint(tmp_path / "coordinates.phx", envelope)
    restored = read_runtime_checkpoint(
        path,
        state_template=state,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
        encoding_plan=encoding,
    )
    np.testing.assert_array_equal(restored.state["native"], state["native"])
    np.testing.assert_allclose(restored.state["spectral"], spectral, atol=1e-12)
    assert restored.encoding_plan.encoding_id == encoding.encoding_id


def test_runtime_envelope_owns_immutable_arrays_and_rechecks_digest(
    tmp_path: Any,
) -> None:
    source = np.asarray((1.0, 2.0))
    envelope = RuntimeCheckpointEnvelope(
        {"value": source},
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id="mesh",
        method_id="method",
        precision_id="precision",
        topology_epoch_id="epoch",
    )
    source[:] = -1.0
    np.testing.assert_array_equal(envelope.state["value"], (1.0, 2.0))
    with pytest.raises(TypeError):
        # ty: ignore[invalid-assignment]
        envelope.archive_arrays["forged"] = np.asarray(0.0)
    stored = envelope.archive_arrays["state/000000"]
    assert stored.flags.c_contiguous
    assert not stored.flags.writeable
    stored.setflags(write=True)
    stored[0] = 99.0
    with pytest.raises(ValueError, match="changed after construction"):
        write_runtime_checkpoint(tmp_path / "mutated.phx", envelope)


def test_byte_publisher_rejects_oversize_before_host_copy(monkeypatch: Any) -> None:
    publisher = ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: None,
        maximum_pending=1,
        maximum_pending_bytes=8,
    )

    def fail_copy(leaf: Any) -> None:
        raise AssertionError("host copy occurred before byte admission")

    monkeypatch.setattr(lifecycle_module, "_immutable_host_snapshot_leaf", fail_copy)
    with pytest.raises(ValueError, match="pending-byte budget"):
        publisher.publish("oversize", jnp.ones((3,), dtype=jnp.float32))
    publisher.close()


@pytest.mark.parametrize("finish", ("drain", "close"))
def test_byte_publisher_settles_every_job_and_preserves_first_writer_failure(
    finish: Literal["drain", "close"], phydrax_events: Any
) -> None:
    first_error = OSError("first writer failed")
    last_error = RuntimeError("last writer failed")

    def writer(event_id: str, snapshot: np.ndarray) -> Thread:
        if event_id == "first":
            raise first_error
        if event_id == "last":
            raise last_error
        np.testing.assert_array_equal(snapshot, (1.0,))
        return current_thread()

    snapshot = np.asarray((1.0,), dtype=np.float32)
    publisher = ByteBoundedAsyncPublisher(
        writer, maximum_pending=3, maximum_pending_bytes=3 * snapshot.nbytes
    )
    publisher.publish("first", snapshot)
    completed = publisher.publish("success", snapshot)
    failed_last = publisher.publish("last", snapshot)
    assert publisher.pending_bytes == 3 * snapshot.nbytes

    with pytest.raises(OSError) as failed:
        if finish == "drain":
            publisher.drain()
        else:
            publisher.close()
    assert failed.value is first_error
    assert failed_last.exception(timeout=1) is last_error
    assert not completed.result(timeout=1).is_alive()
    assert publisher.pending_bytes == 0
    assert publisher.acknowledged_event_ids == {"success"}

    with pytest.raises(OSError) as publish_failed:
        publisher.publish("unsubmitted", snapshot)
    with pytest.raises(OSError) as drain_failed:
        publisher.drain()
    assert publish_failed.value is drain_failed.value is first_error
    publisher.close()
    assert publisher.pending_bytes == 0
    failures = phydrax_events.records("output.publication.failed")
    assert [record["fields"]["event_id"] for record in failures] == ["first", "last"]


def test_byte_publisher_backpressure_failure_preserves_context_body_error() -> None:
    writer_error = OSError("writer failed")
    body_error = LookupError("context body failed")

    def writer(event_id: str, snapshot: np.ndarray) -> None:
        if event_id == "failed":
            raise writer_error
        np.testing.assert_array_equal(snapshot, (1.0,))

    snapshot = np.asarray((1.0,), dtype=np.float32)
    publisher = ByteBoundedAsyncPublisher(
        writer, maximum_pending=3, maximum_pending_bytes=2 * snapshot.nbytes
    )
    with pytest.raises(LookupError) as failed, publisher:
        publisher.publish("failed", snapshot)
        publisher.publish("success", snapshot)
        with pytest.raises(OSError) as publish_failed:
            publisher.publish("over-budget", snapshot)
        assert publish_failed.value is writer_error
        assert publisher.pending_bytes == snapshot.nbytes
        with pytest.raises(OSError) as poisoned:
            publisher.publish("fits-now", snapshot)
        assert poisoned.value is writer_error
        raise body_error

    assert failed.value is body_error
    assert failed.value.__notes__ == [
        "Async publication cleanup also failed: OSError('writer failed')"
    ]
    assert publisher.pending_bytes == 0
    assert publisher.acknowledged_event_ids == {"success"}
