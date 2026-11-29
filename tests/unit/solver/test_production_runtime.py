#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import errno
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import phydrax as phx
import phydrax._host_io as host_io
import phydrax.solver._production_runtime as production_runtime
from phydrax._array_archive import ArrayArchiveCorruptionError
from phydrax.lifecycle._archive import migrate_configuration, rollback_configuration
from phydrax.lifecycle._chunk_repository import (
    CheckpointResourcePolicy,
    RepositoryConflictError,
)
from phydrax.lifecycle._migration import CompatibilityRegistry, MigrationEdge
from phydrax.lifecycle._repository import (
    HPCFilesystemProfile,
    POSIXArtifactRepository,
    POSIXRepositoryPolicy,
)
from phydrax.lifecycle._resolved_run import ResolvedRunSpec
from phydrax.qualification._evidence import SupportDependency
from phydrax.solver._production_runtime import (
    ArtifactCheckpointStore,
    CheckpointCommitReceipt,
    CheckpointMigrationRecord,
)
from phydrax.solver._runtime_lifecycle import (
    RuntimeCheckpointEnvelope,
    RuntimeIdentityInventory,
    RuntimeMigrationReceipt,
    RuntimeRestartRelation,
    UnsupportedReplayError,
)


def _manifest(method: Any) -> Any:
    return phx.solver.ProductionCaseManifest(
        problem_id="constant-growth",
        method_id=method.method_id,
        precision_id="float64",
        topology_id="one-state",
        geometry_layout_id="static",
        dtype="float64",
    )


def test_production_resource_forecast_rejects_invalid_multipliers() -> None:
    mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))),
        jnp.asarray(((0, 1, 2),), dtype=jnp.int32),
    )
    field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("triangle", 1)
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    form = phx.equations.FiniteElementForm(
        "resource-forecast",
        "u",
        (phx.equations.DiffusionAction("u"),),
    )
    action_ir = phx.equations.fem.lower_finite_element_form(form, discretization)
    worksets = phx.equations.fem.compile_workset_program(action_ir, form, discretization)
    budget = phx.solver.ProductionResourceBudget(
        maximum_compile_units=100,
        maximum_host_bytes=1_000_000,
        maximum_device_bytes=1_000_000,
        maximum_output_queue_bytes=1_000_000,
    )
    with pytest.raises(ValueError, match="ad_multiplier"):
        phx.solver.prepare_production_resource_forecast(
            worksets,
            jnp.zeros((3,)),
            budget,
            ad_multiplier=-1.0,
        )
    with pytest.raises(ValueError, match="output_snapshots"):
        phx.solver.prepare_production_resource_forecast(
            worksets,
            jnp.zeros((3,)),
            budget,
            output_snapshots=-1,
        )


def test_production_run_checkpoints_observes_triggers_and_resumes(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "checkpoints",
        manifest,
        phx.solver.CheckpointGenerationPolicy(2),
    )
    moment = phx.solver.StreamingMomentPlan(
        lambda time, state, args: jnp.mean(state),
        value_shape=(),
        histogram_edges=jnp.asarray((0.0, 0.15, 0.3, 1.0)),
        plan_id="state-mean",
    )
    trigger = phx.solver.AcceptedStepTriggerGraph(
        (phx.solver.AcceptedStepTrigger(0.12),), debounce_steps=0
    )
    published = []
    publisher = phx.solver.ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: published.append((event_id, snapshot)),
        maximum_pending=2,
        maximum_pending_bytes=1024,
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=2),
        step_size=0.1,
        end_time=0.25,
        maximum_steps=3,
        checkpoint_interval=2,
        output_schedule=phx.solver.ExactTimeSchedule(jnp.asarray((0.1, 0.2, 0.25))),
        moments=(moment,),
        trigger_bindings=(
            phx.solver.ProductionTriggerBinding(
                "state-threshold-checkpoint",
                trigger,
                (0,),
                "checkpoint",
                "checkpoint-on-state-threshold",
            ),
        ),
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest, plan, store, publisher=publisher
    )
    initial = prepared.initial_state(jnp.asarray((0.0,)))
    result = prepared.run(initial)
    assert result.successful
    assert result.state.status == "completed"
    np.testing.assert_allclose(result.state.time, 0.25, atol=2.0e-12)
    np.testing.assert_allclose(result.state.accepted_state, (0.25,), atol=2.0e-12)
    assert result.state.moment_states[0].weight > 0.0
    assert result.state.trigger_states[0].fire_count == 1
    assert len(published) == 3
    assert len(publisher.acknowledged_event_ids) == 3
    assert json.loads((store.root / "terminal.json").read_text())["status"] == "completed"

    resumed = prepared.resume(initial)
    np.testing.assert_allclose(resumed.accepted_state, result.state.accepted_state)
    np.testing.assert_allclose(resumed.time, result.state.time)
    assert resumed.output_cursor == result.state.output_cursor
    assert (
        resumed.trigger_states[0].fire_count == result.state.trigger_states[0].fire_count
    )


def test_production_iteration_session_stops_and_restores_exact_cursor(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "observed-checkpoints",
        manifest,
        phx.solver.CheckpointGenerationPolicy(2),
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=1),
        step_size=0.1,
        end_time=0.3,
        maximum_steps=3,
        checkpoint_interval=1,
        segment_steps=3,
    )
    events = []

    def phase(event: Any) -> Any:
        return int(event.record.coordinates.phase)

    session = phx.execution.IterationSession(
        "production-observation-test",
        sinks=(
            phx.execution.CallableIterationSink(
                lambda event: events.append(event), "collector"
            ),
        ),
        control=phx.execution.CallableIterationHostControl(
            lambda event: phase(event) == int(phx.execution.IterationPhase.COMMIT),
            "stop-after-first-step",
        ),
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest,
        plan,
        store,
        session=session,
    )
    initial = prepared.initial_state(jnp.asarray((0.0,)))
    result = prepared.run(initial)

    assert result.state.status == "canceled"
    assert not result.successful
    assert int(result.state.step_index) == 1
    assert [phase(event) for event in events] == [
        int(phx.execution.IterationPhase.START),
        int(phx.execution.IterationPhase.COMMIT),
        int(phx.execution.IterationPhase.TERMINAL),
    ]
    assert result.iteration_session_state is not None
    assert result.iteration_session_state.cursor == 3

    resumed_session = phx.execution.IterationSession(
        "production-observation-test",
        control=phx.execution.CallableIterationHostControl(
            lambda event: phase(event) == int(phx.execution.IterationPhase.COMMIT),
            "stop-after-first-step",
        ),
    )
    resumed_runtime = phx.solver.PreparedProductionRun(
        manifest,
        plan,
        store,
        session=resumed_session,
    )
    template = resumed_runtime.initial_state(jnp.asarray((0.0,)))
    resumed = resumed_runtime.resume(template)
    assert int(resumed.step_index) == 1
    assert resumed_session.cursor == 3
    assert resumed_session.stop_requested


def test_production_device_resident_execution_preserves_state_and_default(
    tmp_path: Any, monkeypatch: Any
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    policy = phx.solver.CheckpointGenerationPolicy(1)
    common = {
        "step_size": 0.1,
        "end_time": 0.2,
        "maximum_steps": 2,
        "checkpoint_interval": 10,
        "segment_steps": 1,
    }
    resident_plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=0),
        device_resident=True,
        # ty: ignore[invalid-argument-type]
        **common,
    )
    default_plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=0),
        # ty: ignore[invalid-argument-type]
        **common,
    )
    explicit_default_plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=0),
        device_resident=False,
        # ty: ignore[invalid-argument-type]
        **common,
    )
    assert explicit_default_plan.plan_id == default_plan.plan_id
    assert resident_plan.plan_id != default_plan.plan_id
    device = jax.devices("cpu")[0]
    mesh = Mesh(np.asarray((device,), dtype=object), ("state",))
    sharding = NamedSharding(mesh, PartitionSpec("state"))
    initial_array = jax.device_put(jnp.zeros((4,)), sharding)
    resident = phx.solver.PreparedProductionRun(
        manifest,
        resident_plan,
        phx.solver.DurableCheckpointStore(tmp_path / "resident", manifest, policy),
    )
    resident_state = resident.initial_state(initial_array)
    with monkeypatch.context() as guard:
        guard.setattr(
            jax,
            "device_get",
            lambda *_args, **_kwargs: pytest.fail(
                "device-resident execution gathered its state"
            ),
        )
        following, transition = resident.step(resident_state)
    assert following.accepted_state.sharding == sharding
    assert transition.accepted_state.sharding == sharding

    default = phx.solver.PreparedProductionRun(
        manifest,
        default_plan,
        phx.solver.DurableCheckpointStore(tmp_path / "default", manifest, policy),
    )
    default_following, _ = default.step(default.initial_state(initial_array))
    assert isinstance(default_following.accepted_state, np.ndarray)


class _AlwaysReject(phx.solver.AbstractAcceptedStepTransform):
    transform_id: str = "always-reject"

    def apply(
        self,
        step_index: Any,
        time: Any,
        previous_state: Any,
        candidate_state: Any,
        args: Any,
        /,
    ) -> Any:
        del step_index, time, previous_state, args
        return phx.solver.AcceptedStepTransformResult(
            candidate_state,
            jnp.asarray(False),
            jnp.asarray(False),
            jnp.asarray(0.0),
        )


def test_production_run_writes_terminal_failure_manifest(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state),
        transform=_AlwaysReject(),
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "failed",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=1),
        step_size=0.1,
        end_time=0.2,
        maximum_steps=2,
        checkpoint_interval=1,
    )
    result = phx.solver.PreparedProductionRun(manifest, plan, store).run(
        phx.solver.PreparedProductionRun(manifest, plan, store).initial_state(
            jnp.asarray((0.0,))
        )
    )
    assert not result.successful
    assert result.failure is not None
    terminal = json.loads((store.root / "terminal.json").read_text())
    assert terminal["status"] == "failed"
    assert terminal["failure_id"] == result.failure.failure_id


def test_vector_moment_triggers_require_explicit_components(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "vector-trigger",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    moment = phx.solver.StreamingMomentPlan(
        lambda time, state, args: state,
        value_shape=(2,),
        plan_id="vector-state",
    )
    graph = phx.solver.AcceptedStepTriggerGraph(
        (phx.solver.AcceptedStepTrigger(0.05),),
        debounce_steps=0,
    )
    missing_component = phx.solver.ProductionTriggerBinding(
        "vector-trigger",
        graph,
        (0,),
        "checkpoint",
        "vector-trigger-checkpoint",
    )
    with pytest.raises(ValueError, match="explicit trigger components"):
        phx.solver.ProductionRunPlan(
            method,
            phx.solver.RobustRetryPolicy(),
            step_size=0.1,
            end_time=0.1,
            maximum_steps=1,
            checkpoint_interval=1,
            moments=(moment,),
            trigger_bindings=(missing_component,),
        )

    binding = phx.solver.ProductionTriggerBinding(
        "vector-trigger",
        graph,
        (0,),
        "checkpoint",
        "vector-trigger-checkpoint",
        moment_components=(1,),
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(),
        step_size=0.1,
        end_time=0.1,
        maximum_steps=1,
        checkpoint_interval=1,
        moments=(moment,),
        trigger_bindings=(binding,),
    )
    prepared = phx.solver.PreparedProductionRun(manifest, plan, store)
    result = prepared.run(prepared.initial_state(jnp.zeros((2,))))
    assert result.successful
    assert result.state.trigger_states[0].fire_count == 1


def test_output_failure_never_checkpoints_advanced_cursor(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "output-failure",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )

    def fail_writer(event_id: Any, snapshot: Any) -> None:
        del event_id, snapshot
        raise RuntimeError("writer failed")

    publisher = phx.solver.ByteBoundedAsyncPublisher(
        fail_writer,
        maximum_pending=1,
        maximum_pending_bytes=1024,
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(),
        step_size=0.1,
        end_time=0.1,
        maximum_steps=1,
        checkpoint_interval=2,
        output_schedule=phx.solver.ExactTimeSchedule(jnp.asarray((0.1,))),
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest,
        plan,
        store,
        publisher=publisher,
    )
    result = prepared.run(prepared.initial_state(jnp.zeros((1,))))

    assert not result.successful
    assert result.failure is not None
    assert result.failure.category == "output-failed"
    assert result.failure.error_code == "PRODUCTION_OUTPUT_DRAIN_FAILED"
    assert (store.root / "committed.json").is_file()
    resumed = prepared.resume(prepared.initial_state(jnp.zeros((1,))))
    assert int(resumed.output_cursor) == 0
    terminal = json.loads((store.root / "terminal.json").read_text())
    assert terminal["status"] == "failed"
    assert terminal["failure_error_code"] == "PRODUCTION_OUTPUT_DRAIN_FAILED"
    assert terminal["failure_id"] == result.failure.failure_id
    assert terminal["last_checkpoint_id"] == result.state.last_checkpoint_id
    assert result.failure.last_checkpoint_id == result.state.last_checkpoint_id


def _repository_policy(provider_id: Any = "production-posix") -> Any:
    profile = HPCFilesystemProfile(
        provider_id,
        "test-filesystem",
        atomic_rename_same_filesystem=True,
        file_fsync=True,
        directory_fsync=True,
        advisory_locking=True,
        attempt_private_staging=True,
    )
    return POSIXRepositoryPolicy(
        profile,
        maximum_chunk_bytes=128,
        maximum_metadata_bytes=1024 * 1024,
    )


def _artifact_bindings(
    root: Any,
    method: Any,
    /,
    *,
    topology_id: Any = "repository-topology",
    geometry_layout_id: Any = "repository-layout",
    artifact_id: Any = "production-checkpoint",
    repository_policy: Any = None,
    prepared_configuration_id: Any = "prepared-configuration",
    failure_injector: Any = None,
    inventory: RuntimeIdentityInventory | None = None,
    maximum_output_backlog_bytes: Any = 8 * 1024 * 1024,
) -> Any:
    if os.name != "posix":
        pytest.skip("These bindings require the explicit POSIX artifact provider.")
    repository_policy = (
        _repository_policy() if repository_policy is None else repository_policy
    )
    repository = POSIXArtifactRepository(
        root,
        repository_policy,
        failure_injector=failure_injector,
    )
    resource_request = phx.execution.ResourceRequest(
        cpu_cores=1,
        memory_bytes=32 * 1024 * 1024,
        maximum_checkpoint_staging_bytes=16 * 1024 * 1024,
        maximum_output_backlog_bytes=maximum_output_backlog_bytes,
    )
    checkpoint_policy = phx.solver.CheckpointGenerationPolicy(3)
    dependency = SupportDependency(
        "repository-profile", repository.support_tuple.support_tuple_id
    )
    resolved = ResolvedRunSpec(
        (),
        (dependency,),
        release_index_id="release-index",
        profile_ids=(dependency.profile_id,),
        trust_policy_id="trust-policy",
        valid_at=10,
        valid_from=0,
        valid_until=20,
        prepared_configuration_id=prepared_configuration_id,
        precision_policy_id="precision-policy",
        resource_policy_id=resource_request.resource_id,
        checkpoint_policy_id=checkpoint_policy.policy_id,
        output_policy_id="output-policy",
        repository_id=repository.provider_id,
        scheduler_id="scheduler",
        auth_policy_id="auth-policy",
    )
    manifest = (
        phx.solver.ProductionCaseManifest(
            problem_id="repository-growth",
            method_id=method.method_id,
            precision_id="native-precision",
            topology_id=topology_id,
            geometry_layout_id=geometry_layout_id,
            dtype=str(jnp.asarray(0.0).dtype),
        )
        if inventory is None
        else phx.solver.ProductionCaseManifest.from_inventory(
            inventory,
            problem_id="repository-growth",
            dtype=str(jnp.asarray(0.0).dtype),
        )
    )
    store = ArtifactCheckpointStore(
        repository,
        manifest,
        checkpoint_policy,
        resolved,
        writer_id="production-worker",
        resource_request=resource_request,
        artifact_id=artifact_id,
    )
    return repository, manifest, store, resolved, checkpoint_policy, repository_policy


def _repository_plan(
    method: Any, *, end_time: Any = 0.2, output_schedule: Any = None
) -> Any:
    return phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(maximum_retries=0),
        step_size=0.1,
        end_time=end_time,
        maximum_steps=max(1, int(round(end_time / 0.1))),
        checkpoint_interval=1,
        segment_steps=1,
        output_schedule=output_schedule,
    )


def _outbox_runtime(
    root: Path,
    method: phx.solver.SSPRK33FixedStepMethod,
    publisher: phx.solver.ByteBoundedAsyncPublisher | None = None,
) -> tuple[
    POSIXArtifactRepository, ArtifactCheckpointStore, phx.solver.PreparedProductionRun
]:
    repository, manifest, store, resolved, _, _ = _artifact_bindings(root, method)
    runtime = phx.solver.PreparedProductionRun(
        manifest,
        _repository_plan(method),
        store,
        resolved_run_spec=resolved,
        publisher=publisher,
    )
    return repository, store, runtime


@pytest.mark.parametrize(
    ("point", "reopen", "writes"),
    (
        pytest.param("before_pointer", False, 1, id="retry-ack-live-writer"),
        pytest.param("before_pointer", True, 2, id="redeliver-after-restart"),
        pytest.param("after_pointer", True, 1, id="resolve-published-ack"),
    ),
)
def test_outbox_acknowledgment_follows_the_repository_pointer(
    tmp_path: Path,
    point: str,
    reopen: bool,
    writes: int,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(lambda t, y, args: jnp.ones_like(y))
    calls: list[str] = []

    def write(event_id: str, snapshot: Any) -> None:
        calls.append(event_id)
        np.testing.assert_array_equal(snapshot, [1.0])

    def interrupt(boundary: str) -> None:
        if boundary == point:
            raise OSError("ack interrupted")

    with phx.solver.ByteBoundedAsyncPublisher(
        write, maximum_pending_bytes=64
    ) as publisher:
        repository, store, runtime = _outbox_runtime(tmp_path, method, publisher)
        initial = runtime.initial_state(jnp.ones((1,)))
        store.stage_output("durable", 0, initial.accepted_state)
        state = eqx.tree_at(
            lambda value: value.output_cursor,
            initial,
            jnp.ones_like(initial.output_cursor),
        )
        _, base = runtime.commit_checkpoint(state)
        store.stage_output("only-staged", 1, initial.accepted_state)
        repository.failure_injector = interrupt
        if point == "before_pointer":
            with pytest.raises(OSError, match="ack interrupted"):
                store.dispatch_outbox(publisher)
            assert store.verify_commit(base) == base
        else:
            receipt = store.dispatch_outbox(publisher)
            assert receipt is not None and store.verify_commit(receipt) == receipt
        repository.failure_injector = None
        if not reopen:
            retry = store.dispatch_outbox(publisher)
            assert retry is not None and store.verify_commit(retry) == retry
            assert store.outbox_cursor == 2
            assert store.dispatch_outbox(publisher) is None

    with phx.solver.ByteBoundedAsyncPublisher(write, maximum_pending_bytes=64) as fresh:
        _, recovered_store, recovered_runtime = _outbox_runtime(tmp_path, method, fresh)
        restored = recovered_runtime.resume(initial)
        assert int(restored.output_cursor) == recovered_store.outbox_cursor == 1
        assert recovered_store.dispatch_outbox(fresh) is None
    assert calls == ["durable"] * writes


def test_unrelated_writer_ack_cannot_mark_an_outbox_event_delivered(
    tmp_path: Path,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(lambda t, y, args: jnp.ones_like(y))
    written: list[float] = []

    def write(event_id: str, snapshot: Any) -> None:
        written.append(float(snapshot[0]))

    with phx.solver.ByteBoundedAsyncPublisher(
        write, maximum_pending_bytes=64
    ) as publisher:
        _, store, runtime = _outbox_runtime(tmp_path, method, publisher)
        initial = runtime.initial_state(jnp.ones((1,)))
        store.stage_output("event", 0, initial.accepted_state)
        state = eqx.tree_at(
            lambda value: value.output_cursor,
            initial,
            jnp.ones_like(initial.output_cursor),
        )
        _, base = runtime.commit_checkpoint(state)
        publisher.publish("event", jnp.zeros_like(initial.accepted_state))
        publisher.drain()
        with pytest.raises(ValueError, match="unique"):
            store.dispatch_outbox(publisher)
        assert store.verify_commit(base) == base
    with phx.solver.ByteBoundedAsyncPublisher(write, maximum_pending_bytes=64) as fresh:
        assert store.dispatch_outbox(fresh) is not None
    assert written == [0.0, 1.0]


def test_terminal_record_is_not_visible_before_pointer_commit(tmp_path: Path) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(lambda t, y, args: jnp.ones_like(y))
    repository, store, runtime = _outbox_runtime(tmp_path, method)
    initial = runtime.initial_state(jnp.ones((1,)))
    _, base = runtime.commit_checkpoint(initial)
    payload = {"terminal_id": "one", "detail": {"reason": "stopped"}}

    def interrupt(boundary: str) -> None:
        if boundary == "before_pointer":
            raise OSError("terminal interrupted")

    repository.failure_injector = interrupt
    with pytest.raises(OSError, match="terminal interrupted"):
        store.commit_terminal(payload)
    assert store.terminal_record is None
    assert store.verify_commit(base) == base
    _, fresh_store, fresh_runtime = _outbox_runtime(tmp_path, method)
    fresh_runtime.resume(initial)
    assert fresh_store.terminal_record is None

    repository.failure_injector = None
    published = store.commit_terminal(payload)
    fresh_runtime.resume(initial)
    assert published.manifest_id == repository.get_manifest(store.artifact_id).manifest_id
    assert fresh_store.terminal_record == store.terminal_record == payload


@pytest.mark.parametrize(
    "exact", (False, True), ids=("different-content", "same-content")
)
def test_competing_terminal_attempt_requires_exact_visible_content(
    tmp_path: Path,
    exact: bool,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(lambda t, y, args: jnp.ones_like(y))
    repository, primary, runtime = _outbox_runtime(tmp_path, method)
    initial = runtime.initial_state(jnp.ones((1,)))
    runtime.commit_checkpoint(initial)
    _, other, other_runtime = _outbox_runtime(tmp_path, method)
    other_runtime.resume(initial)
    winning = {"terminal_id": "shared", "diagnostic": "winner"}
    manifest = primary.commit_terminal(winning)
    if exact:
        assert other.commit_terminal(winning).manifest_id == manifest.manifest_id
        assert other.terminal_record == winning
    else:
        with pytest.raises(RepositoryConflictError):
            other.commit_terminal({**winning, "diagnostic": "different"})
        assert other.terminal_record is None
    assert (
        repository.get_manifest(primary.artifact_id).manifest_id == manifest.manifest_id
    )


def test_artifact_repository_checkpoint_outbox_resume_and_cache_rebuild(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, manifest, store, resolved, _, repository_policy = _artifact_bindings(
        tmp_path / "repository", method
    )
    plan = _repository_plan(
        method,
        output_schedule=phx.solver.ExactTimeSchedule(jnp.asarray((0.1, 0.2))),
    )
    published = []
    publisher = phx.solver.ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: published.append(
            (event_id, np.asarray(snapshot).copy())
        ),
        maximum_pending=2,
        maximum_pending_bytes=1024,
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest,
        plan,
        store,
        publisher=publisher,
        resolved_run_spec=resolved,
    )
    initial = prepared.initial_state(jnp.asarray((0.0,)))
    result = prepared.run(initial)
    assert result.successful
    assert result.state.output_cursor == 2
    assert tuple(event.cursor for event in store._events) == (0, 1)
    assert all(event.delivered for event in store._events)
    assert len({event.event_id for event in store._events}) == 2
    assert len(published) == 2

    committed = repository.get_manifest(store.artifact_id)
    logical_names = {chunk.logical_name for chunk in committed.chunks}
    assert "runtime" in logical_names
    assert "state-manifest" in logical_names
    assert "outbox-manifest" in logical_names
    assert any(name.startswith("state-") for name in logical_names)
    assert any(name.startswith("outbox-") for name in logical_names)
    assert all("cache" not in name for name in logical_names)

    duplicate = store._events[0]
    store.stage_output(duplicate.event_id, duplicate.cursor, jnp.asarray((99.0,)))
    assert len(store._events) == 2

    reopened, _, resumed_store, reopened_spec, _, _ = _artifact_bindings(
        tmp_path / "repository",
        method,
        repository_policy=repository_policy,
    )
    replayed = []
    resumed_publisher = phx.solver.ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: replayed.append(event_id),
        maximum_pending=2,
        maximum_pending_bytes=1024,
    )
    resumed_runtime = phx.solver.PreparedProductionRun(
        resumed_store.manifest,
        plan,
        resumed_store,
        publisher=resumed_publisher,
        resolved_run_spec=reopened_spec,
    )
    resumed = resumed_runtime.resume(resumed_runtime.initial_state(jnp.asarray((0.0,))))
    np.testing.assert_allclose(resumed.accepted_state, result.state.accepted_state)
    assert resumed.output_cursor == 2
    assert resumed_runtime.last_replay_classification == "bitwise"
    assert replayed == []
    assert reopened.get_manifest(resumed_store.artifact_id).complete
    assert (
        reopened.get_manifest(resumed_store.artifact_id).manifest_id
        == committed.manifest_id
    )
    assert tuple(event.event_id for event in resumed_store._events) == tuple(
        event_id for event_id, _ in published
    )
    assert tuple(event.cursor for event in resumed_store._events) == (0, 1)
    assert all(event.delivered for event in resumed_store._events)
    for event, (_, snapshot) in zip(resumed_store._events, published, strict=True):
        np.testing.assert_array_equal(event.state, snapshot)


@pytest.mark.parametrize(
    "failure_point", ("before_manifest", "after_manifest", "before_pointer")
)
def test_artifact_repository_crash_never_exposes_partial_checkpoint(
    tmp_path: Any, failure_point: Any
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, manifest, store, resolved, _, repository_policy = _artifact_bindings(
        tmp_path / failure_point, method
    )
    plan = _repository_plan(method, end_time=0.3)
    prepared = phx.solver.PreparedProductionRun(
        manifest, plan, store, resolved_run_spec=resolved
    )
    initial = prepared.initial_state(jnp.asarray((0.0,)))
    committed_state, _ = prepared.step(initial)
    stable_manifest_id = repository.get_manifest(store.artifact_id).manifest_id

    def fail(point: Any) -> None:
        if point == failure_point:
            raise RuntimeError(f"crash at {point}")

    repository.failure_injector = fail
    with pytest.raises(RuntimeError, match="crash at"):
        prepared.step(committed_state)

    _, _, reopened_store, reopened_spec, _, _ = _artifact_bindings(
        tmp_path / failure_point,
        method,
        repository_policy=repository_policy,
    )
    reopened_runtime = phx.solver.PreparedProductionRun(
        reopened_store.manifest,
        plan,
        reopened_store,
        resolved_run_spec=reopened_spec,
    )
    restored = reopened_runtime.resume(initial)
    assert int(restored.step_index) == 1
    assert (
        reopened_store.repository.get_manifest(reopened_store.artifact_id).manifest_id
        == stable_manifest_id
    )


def test_artifact_repository_admitted_topology_restart_and_rejections(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, source_manifest, source_store, resolved, _, repository_policy = (
        _artifact_bindings(
            tmp_path / "topology",
            method,
            topology_id="topology-a",
            geometry_layout_id="layout-a",
            artifact_id="topology-restart",
        )
    )
    plan = _repository_plan(method, end_time=0.1)
    source_runtime = phx.solver.PreparedProductionRun(
        source_manifest, plan, source_store, resolved_run_spec=resolved
    )
    source = source_runtime.initial_state(jnp.asarray((1.0, 2.0)))
    source_runtime.checkpoint(source)
    parent_manifest_id = repository.get_manifest(source_store.artifact_id).manifest_id

    _, target_manifest, target_store, target_spec, _, _ = _artifact_bindings(
        tmp_path / "topology",
        method,
        topology_id="topology-b",
        geometry_layout_id="layout-b",
        artifact_id="topology-restart",
        repository_policy=repository_policy,
    )
    unsupported_relation = RuntimeRestartRelation(
        "topology-a",
        "topology-b",
        classification="unsupported",
        relation_id="unsupported-topology-replay",
    )
    unsupported_runtime = phx.solver.PreparedProductionRun(
        target_manifest,
        plan,
        target_store,
        resolved_run_spec=target_spec,
        restart_relation=unsupported_relation,
    )
    with pytest.raises(UnsupportedReplayError):
        unsupported_runtime.resume(unsupported_runtime.initial_state(jnp.asarray((0.0,))))
    _, target_manifest, target_store, target_spec, _, _ = _artifact_bindings(
        tmp_path / "topology",
        method,
        topology_id="topology-b",
        geometry_layout_id="layout-b",
        artifact_id="topology-restart",
        repository_policy=repository_policy,
    )

    def aggregate(
        source_arrays: Any, source_specification: Any, template: Any, encoding: Any
    ) -> Any:
        del encoding
        source_leaf = np.asarray(source_arrays[source_specification["arrays"][0]])
        return jnp.asarray((source_leaf.sum(),), dtype=jnp.asarray(template).dtype)

    relation = RuntimeRestartRelation(
        "topology-a",
        "topology-b",
        classification="tolerance",
        tolerance=1.0e-12,
        relation_id="admitted-topology-aggregation",
        restorer=aggregate,
    )
    target_runtime = phx.solver.PreparedProductionRun(
        target_manifest,
        plan,
        target_store,
        resolved_run_spec=target_spec,
        restart_relation=relation,
    )
    resumed = target_runtime.resume(target_runtime.initial_state(jnp.asarray((0.0,))))
    np.testing.assert_allclose(resumed.accepted_state, (3.0,))
    assert target_runtime.last_replay_classification == "tolerance"
    lineage_manifest = repository.get_manifest(target_store.artifact_id)
    assert lineage_manifest.base_manifest_id == parent_manifest_id

    _, rejected_manifest, rejected_store, rejected_spec, _, _ = _artifact_bindings(
        tmp_path / "topology",
        method,
        topology_id="topology-c",
        geometry_layout_id="layout-c",
        artifact_id="topology-restart",
        repository_policy=repository_policy,
    )
    rejected_relation = RuntimeRestartRelation(
        "wrong-source",
        "topology-c",
        classification="unsupported",
        relation_id="rejected-topology-relation",
    )
    rejected_runtime = phx.solver.PreparedProductionRun(
        rejected_manifest,
        plan,
        rejected_store,
        resolved_run_spec=rejected_spec,
        restart_relation=rejected_relation,
    )
    with pytest.raises((ValueError, UnsupportedReplayError)):
        rejected_runtime.resume(rejected_runtime.initial_state(jnp.asarray((0.0,))))


def test_configuration_migration_commits_lineage_and_rollback_selects_parent(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, _, _, _, _, _ = _artifact_bindings(tmp_path / "configuration", method)
    edge = MigrationEdge(
        "source-configuration",
        "current-configuration",
        lambda record: {"coefficient": record["coefficient"], "scheme": "current"},
        migration_id="configuration-upgrade",
    )
    registry = CompatibilityRegistry("current-configuration", (edge,))
    artifact = migrate_configuration(
        repository,
        registry,
        {"coefficient": 2},
        source_format_id="source-configuration",
        writer_id="configuration-writer",
    )
    assert artifact.manifest.artifact_id == artifact.report.output_digest
    assert artifact.manifest.base_manifest_id is None
    parent = rollback_configuration(registry, artifact)
    assert parent["artifact_id"] == artifact.report.input_digest
    assert parent["record"] == {"coefficient": 2}
    assert parent["lineage"] == [artifact.report.input_digest]


def test_runtime_configuration_migration_requires_lineage_and_commits_child(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    edge = MigrationEdge(
        "source-runtime-configuration",
        "current-runtime-configuration",
        lambda record: {"coefficient": record["coefficient"], "current": True},
        migration_id="runtime-configuration-upgrade",
    )
    registry = CompatibilityRegistry("current-runtime-configuration", (edge,))
    report = registry.resolve(
        {"coefficient": 3},
        source_format_id="source-runtime-configuration",
    )
    repository, source_manifest, source_store, source_spec, _, repository_policy = (
        _artifact_bindings(
            tmp_path / "runtime-configuration",
            method,
            artifact_id="runtime-configuration-checkpoint",
            prepared_configuration_id=report.input_digest,
        )
    )
    plan = _repository_plan(method, end_time=0.1)
    source_runtime = phx.solver.PreparedProductionRun(
        source_manifest,
        plan,
        source_store,
        resolved_run_spec=source_spec,
    )
    source_runtime.checkpoint(source_runtime.initial_state(jnp.asarray((4.0,))))
    parent_manifest_id = repository.get_manifest(source_store.artifact_id).manifest_id

    _, target_manifest, target_store, target_spec, _, _ = _artifact_bindings(
        tmp_path / "runtime-configuration",
        method,
        artifact_id="runtime-configuration-checkpoint",
        repository_policy=repository_policy,
        prepared_configuration_id=report.output_digest,
    )
    rejected_runtime = phx.solver.PreparedProductionRun(
        target_manifest,
        plan,
        target_store,
        resolved_run_spec=target_spec,
    )
    with pytest.raises(ValueError, match="without an explicit migration"):
        rejected_runtime.resume(rejected_runtime.initial_state(jnp.asarray((0.0,))))
    _, target_manifest, target_store, target_spec, _, _ = _artifact_bindings(
        tmp_path / "runtime-configuration",
        method,
        artifact_id="runtime-configuration-checkpoint",
        repository_policy=repository_policy,
        prepared_configuration_id=report.output_digest,
    )
    target_runtime = phx.solver.PreparedProductionRun(
        target_manifest,
        plan,
        target_store,
        resolved_run_spec=target_spec,
        migration_report=report,
    )
    resumed = target_runtime.resume(target_runtime.initial_state(jnp.asarray((0.0,))))
    np.testing.assert_allclose(resumed.accepted_state, (4.0,))
    child = repository.get_manifest(target_store.artifact_id)
    assert child.base_manifest_id == parent_manifest_id
    assert dict(child.metadata)["phase"] == "restart-lineage"


def test_checkpoint_commit_receipt_defeats_forged_last_checkpoint_id(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "receipt-store",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(),
        step_size=0.1,
        end_time=0.1,
        maximum_steps=1,
        checkpoint_interval=1,
    )
    prepared = phx.solver.PreparedProductionRun(manifest, plan, store)
    state = prepared.initial_state(jnp.asarray((0.0,)))
    envelope = prepared._envelope(state)
    forged = phx.solver.ProductionRunState(
        state.step_index,
        state.time,
        state.accepted_state,
        state.controller_state,
        state.rng_state,
        state.schedule_cursor,
        state.moment_states,
        state.trigger_states,
        state.output_cursor,
        state.evidence,
        "canceled",
        envelope.checkpoint_id,
    )
    fake_receipt = CheckpointCommitReceipt(
        store.store_id,
        envelope.checkpoint_id,
        envelope.content_digest,
        envelope.runtime_id,
        0,
        0,
        "0" * 64,
        "generation-00000000.phx",
        1,
        "0" * 64,
    )

    with pytest.raises(FileNotFoundError):
        store.verify_commit(fake_receipt)
    preserved, receipt = prepared.commit_checkpoint(forged)

    assert preserved.last_checkpoint_id == envelope.checkpoint_id
    assert store.verify_commit(receipt) == receipt
    assert (store.root / receipt.commit_locator).is_file()
    sequenced_store = phx.solver.DurableCheckpointStore(
        tmp_path / "sequenced-receipt-store",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    sequenced_receipt = sequenced_store.commit(7, envelope)
    assert sequenced_receipt.generation == 7
    assert sequenced_receipt.accepted_step == 0
    assert sequenced_store.receipt_for(envelope) == sequenced_receipt
    archive_path = store.root / receipt.commit_locator
    corrupted = bytearray(archive_path.read_bytes())
    corrupted[len(corrupted) // 2] ^= 0x01
    archive_path.write_bytes(corrupted)
    with pytest.raises(ValueError, match="integrity"):
        store.verify_commit(receipt)


def test_repository_generation_is_independent_of_accepted_step(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, manifest, store, resolved, _, _ = _artifact_bindings(
        tmp_path / "repository-generation", method
    )
    plan = _repository_plan(method, end_time=0.1)
    prepared = phx.solver.PreparedProductionRun(
        manifest, plan, store, resolved_run_spec=resolved
    )
    state = prepared.initial_state(jnp.asarray((0.0,)))
    receipt = store.commit(9, prepared._envelope(state))
    metadata = dict(repository.get_manifest(store.artifact_id).metadata)

    assert receipt.generation == 9
    assert receipt.accepted_step == 0
    assert metadata["generation"] == "9"
    assert metadata["accepted_step"] == "0"
    resumed = prepared.resume(state)
    assert int(resumed.step_index) == 0
    _, repeated = prepared.commit_checkpoint(resumed)
    assert repeated.generation == 9
    assert repeated.accepted_step == 0


@pytest.fixture
def durable_checkpoint(
    tmp_path: Path,
) -> Iterator[tuple[phx.solver.DurableCheckpointStore, RuntimeCheckpointEnvelope]]:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "checkpoint-publication",
        manifest,
        phx.solver.CheckpointGenerationPolicy(2),
    )
    try:
        plan = phx.solver.ProductionRunPlan(
            method,
            phx.solver.RobustRetryPolicy(),
            step_size=0.1,
            end_time=0.1,
            maximum_steps=1,
            checkpoint_interval=1,
        )
        prepared = phx.solver.PreparedProductionRun(manifest, plan, store)
        state = prepared.initial_state(jnp.asarray((3.0,), dtype=jnp.float64))
        yield store, prepared._envelope(state)
    finally:
        store.close()


def test_durable_checkpoint_commit_without_exclusive_rename_support(
    durable_checkpoint: tuple[
        phx.solver.DurableCheckpointStore, RuntimeCheckpointEnvelope
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, envelope = durable_checkpoint
    unsupported = OSError(errno.EINVAL, "Filesystem rejects exclusive rename flags")
    if os.name == "nt":
        import phydrax._windows_host_io as native

        rename = native.rename_at

        def reject_exclusive_rename(
            parent: int, source: str, destination: str, *, replace: bool
        ) -> None:
            if not replace:
                raise unsupported
            rename(parent, source, destination, replace=replace)

        monkeypatch.setattr(native, "rename_at", reject_exclusive_rename)
    else:

        def reject_rename_library(*args: Any, **kwargs: Any) -> None:
            raise unsupported

        monkeypatch.setattr(host_io.ctypes, "CDLL", reject_rename_library)

    receipt = store.commit(0, envelope)
    archive = store.root / receipt.commit_locator
    assert receipt.durable_size_bytes == archive.stat().st_size
    assert receipt.durable_sha256 == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert store.verify_commit(receipt) == receipt
    assert store.commit(0, envelope) == receipt
    restored = store.latest(
        jnp.asarray((0.0,), dtype=jnp.float64),
        controller_template=envelope.controller_state,
        observer_templates=envelope.observer_states,
        rng_template=envelope.rng_state,
        runtime_id=envelope.runtime_id,
    )
    np.testing.assert_array_equal(restored.state, envelope.state)
    assert {path.name for path in store.root.iterdir()} == {
        receipt.commit_locator,
        "committed.json",
    }


@pytest.mark.parametrize("collision", ["existing", "during-staging"])
def test_durable_checkpoint_collision_preserves_generation_and_pointer(
    durable_checkpoint: tuple[
        phx.solver.DurableCheckpointStore, RuntimeCheckpointEnvelope
    ],
    monkeypatch: pytest.MonkeyPatch,
    collision: str,
) -> None:
    store, envelope = durable_checkpoint
    previous = store.commit(0, envelope)
    pointer = (store.root / "committed.json").read_bytes()
    target = store.root / "generation-00000001.phx"
    sentinel = b"another immutable generation"
    if collision == "existing":
        target.write_bytes(sentinel)
    else:
        identity = production_runtime._regular_file_identity_at

        def collide_after_staging(
            directory: int, name: str, maximum_bytes: int, /
        ) -> tuple[int, str]:
            result = identity(directory, name, maximum_bytes)
            if name.endswith(".archive"):
                target.write_bytes(sentinel)
            return result

        monkeypatch.setattr(
            production_runtime, "_regular_file_identity_at", collide_after_staging
        )

    with pytest.raises(FileExistsError) as raised:
        store.commit(1, envelope)

    if collision == "existing":
        assert str(raised.value) == (
            "Checkpoint generation already exists and is immutable."
        )
    else:
        assert raised.value.errno == errno.EEXIST
    assert target.read_bytes() == sentinel
    assert (store.root / "committed.json").read_bytes() == pointer
    assert store.verify_commit(previous) == previous
    assert {path.name for path in store.root.iterdir()} == {
        previous.commit_locator,
        target.name,
        "committed.json",
    }


def test_durable_checkpoint_flush_failure_preserves_previous_pointer(
    durable_checkpoint: tuple[
        phx.solver.DurableCheckpointStore, RuntimeCheckpointEnvelope
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, envelope = durable_checkpoint
    previous = store.commit(0, envelope)
    pointer = (store.root / "committed.json").read_bytes()
    target = store.root / "generation-00000001.phx"
    failure = OSError(errno.EIO, "Checkpoint directory synchronization failed")

    def fail_directory_sync(descriptor: int) -> None:
        assert descriptor == store._root_descriptor
        assert target.is_file()
        assert not any(path.name.endswith(".archive") for path in store.root.iterdir())
        assert (store.root / "committed.json").read_bytes() == pointer
        raise failure

    monkeypatch.setattr(production_runtime, "sync_directory", fail_directory_sync)
    with pytest.raises(OSError) as raised:
        store.commit(1, envelope)

    assert raised.value is failure
    assert (store.root / "committed.json").read_bytes() == pointer
    assert target.is_file()
    assert store.verify_commit(previous) == previous
    assert {path.name for path in store.root.iterdir()} == {
        previous.commit_locator,
        target.name,
        "committed.json",
    }


def test_durable_checkpoint_store_rejects_symlink_root_and_fifo_pointer(
    tmp_path: Any,
) -> None:
    if os.name != "posix":
        pytest.skip("FIFO checkpoint rejection requires POSIX named pipes.")
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    real_root = tmp_path / "real-root"
    real_root.mkdir()
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(OSError):
        phx.solver.DurableCheckpointStore(
            linked_root,
            manifest,
            phx.solver.CheckpointGenerationPolicy(1),
        )

    store = phx.solver.DurableCheckpointStore(
        tmp_path / "fifo-store",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    os.mkfifo(store.root / "committed.json")
    with pytest.raises(ValueError, match="regular file"):
        store.latest(jnp.asarray((0.0,)))


def test_durable_checkpoint_generation_read_never_follows_symlink(tmp_path: Any) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "generation-store",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(),
        step_size=0.1,
        end_time=0.1,
        maximum_steps=1,
        checkpoint_interval=1,
    )
    prepared = phx.solver.PreparedProductionRun(manifest, plan, store)
    state, receipt = prepared.commit_checkpoint(
        prepared.initial_state(jnp.asarray((0.0,)))
    )
    generation = store.root / receipt.commit_locator
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"not a checkpoint")
    generation.unlink()
    try:
        generation.symlink_to(unrelated)
    except OSError as error:
        if os.name == "nt" and error.winerror == 1314:
            pytest.skip("File symlinks require Windows developer mode or privilege.")
        raise

    with pytest.raises(ArrayArchiveCorruptionError):
        prepared.resume(state)


@pytest.mark.parametrize("limit_stage", ("arrays", "encoded"))
def test_lineage_is_admitted_before_checkpoint_encoding(
    tmp_path: Any, monkeypatch: Any, limit_stage: str
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    plan = _repository_plan(method)
    source_inventory = RuntimeIdentityInventory(
        {
            "source": "staging-admission",
            "program": plan.plan_id,
            "method": method.method_id,
            "precision": "native-precision",
            "capacity": "source-capacity-16",
        }
    )
    target_inventory = RuntimeIdentityInventory(
        {**source_inventory.record(), "capacity": "target-capacity-1"}
    )
    source = RuntimeCheckpointEnvelope(
        jnp.zeros(16, dtype=jnp.float64),
        time=0.0,
        step_index=0,
        schedule_cursor=0,
        mesh_id=source_inventory.topology_id,
        method_id=method.method_id,
        precision_id="native-precision",
        topology_epoch_id=source_inventory.geometry_layout_id,
        inventory=source_inventory,
    )
    migration = RuntimeMigrationReceipt(
        "epoch",
        source_inventory,
        target_inventory,
        transport_id="bounded-epoch-repack",
    )
    repository, manifest, store, resolved, _, _ = _artifact_bindings(
        tmp_path / "lineage-admission",
        method,
        inventory=target_inventory,
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest, plan, store, resolved_run_spec=resolved
    )
    state, receipt = prepared.commit_checkpoint(
        prepared.initial_state(jnp.zeros(1, dtype=jnp.float64))
    )
    envelope = prepared._envelope(state)
    lineage_record = store._lineage_record(
        migration,
        source.checkpoint_id,
        0,
        source.tree_specs_record()["state"],
        source.archive_arrays,
        0,
    )
    view = production_runtime._CheckpointSidecars(lineage=(lineage_record,))
    restored_record = CheckpointMigrationRecord.from_record(
        lineage_record.to_record(),
        lineage_record.state_arrays,
        store.encoding_plan,
    )
    assert restored_record.receipt.receipt_id == migration.receipt_id
    np.testing.assert_array_equal(
        restored_record.source_state(source.state), source.state
    )
    payloads, snapshot = store._snapshot_payloads(envelope, receipt.generation + 1, view)
    assert snapshot["lineage"][0]["receipt_id"] == migration.receipt_id
    assert snapshot["lineage_collection_id"] is not None
    assert "lineage-manifest" in payloads
    assert store.verify_commit(receipt) == receipt
    state_bytes = sum(
        value.size * np.dtype(value.dtype).itemsize
        for value in envelope.archive_arrays.values()
    )
    lineage_bytes = sum(
        value.size * np.dtype(value.dtype).itemsize
        for value in lineage_record.state_arrays.values()
    )
    ceiling = (
        state_bytes + lineage_bytes // 2
        if limit_stage == "arrays"
        else sum(len(payload) for payload in payloads.values()) - 1
    )
    store.checkpoint_resources = CheckpointResourcePolicy(
        store.resource_request.resource_id,
        maximum_manifest_bytes=store._maximum_manifest_bytes,
        maximum_chunks=1024,
        maximum_logical_payloads=1024,
        maximum_logical_payload_bytes=ceiling,
        maximum_total_plaintext_bytes=ceiling,
        maximum_total_encoded_bytes=ceiling,
        maximum_outbox_records=1,
        maximum_outbox_bytes=64,
    )

    def refuse_encoding(arrays: Any, *, logical_prefix: str) -> Any:
        pytest.fail(f"{logical_prefix} encoding occurred before staging admission")

    if limit_stage == "arrays":
        monkeypatch.setattr(
            "phydrax.solver._production_runtime.encode_logical_arrays",
            refuse_encoding,
        )
    refusal = (
        "array payloads exceed staging resources"
        if limit_stage == "arrays"
        else "aggregate plaintext resource limit"
    )
    with pytest.raises(ValueError, match=refusal):
        store._snapshot_payloads(envelope, receipt.generation + 1, view)
    assert repository.get_manifest(store.artifact_id).manifest_id == receipt.commit_id


def test_repository_aggregate_limits_precede_chunk_reads(
    tmp_path: Any, monkeypatch: Any
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, _, store, _, _, _ = _artifact_bindings(
        tmp_path / "bounded-repository", method
    )
    resources = CheckpointResourcePolicy(
        store.resource_request.resource_id,
        maximum_manifest_bytes=1024 * 1024,
        maximum_chunks=2,
        maximum_logical_payloads=2,
        maximum_logical_payload_bytes=1024,
        maximum_total_plaintext_bytes=1024,
        maximum_total_encoded_bytes=1024,
        maximum_outbox_records=1,
        maximum_outbox_bytes=1024,
    )
    store.checkpoint_resources = resources
    transaction_id = hashlib.sha256(b"malicious-transaction").hexdigest()
    chunks = tuple(
        phx.lifecycle.ChunkRecord(
            transaction_id,
            "runtime",
            index,
            0,
            0,
            0,
            hashlib.sha256(b"").hexdigest(),
            hashlib.sha256(b"").hexdigest(),
            "identity",
            f"roots/malicious/chunks/runtime/{index}",
        )
        for index in range(resources.maximum_chunks + 1)
    )
    malicious = phx.lifecycle.ArtifactManifest(
        repository.provider_id,
        store.artifact_id,
        transaction_id,
        None,
        chunks,
        committed_at=1,
    )
    monkeypatch.setattr(
        repository,
        "read_chunk",
        lambda *_args, **_kwargs: pytest.fail(
            "chunk read occurred before aggregate preflight"
        ),
    )

    with pytest.raises(phx.lifecycle.RepositoryCorruptionError, match="chunk-count"):
        store._read_payloads(malicious)

    payload_digest = hashlib.sha256(b"x" * 600).hexdigest()
    aggregate_chunks = tuple(
        phx.lifecycle.ChunkRecord(
            transaction_id,
            "runtime",
            index,
            index * 600,
            600,
            600,
            payload_digest,
            payload_digest,
            "identity",
            f"roots/malicious/chunks/aggregate/{index}",
        )
        for index in range(2)
    )
    aggregate = phx.lifecycle.ArtifactManifest(
        repository.provider_id,
        store.artifact_id,
        transaction_id,
        None,
        aggregate_chunks,
        committed_at=1,
    )
    with pytest.raises(phx.lifecycle.RepositoryCorruptionError, match="plaintext-byte"):
        store._read_payloads(aggregate)


def test_publisher_exception_detail_is_not_durable_or_public(tmp_path: Any) -> None:
    secret = "https://user:credential@example.invalid/private/checkpoint"
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    manifest = _manifest(method)
    store = phx.solver.DurableCheckpointStore(
        tmp_path / "redacted-output-failure",
        manifest,
        phx.solver.CheckpointGenerationPolicy(1),
    )
    publisher = phx.solver.ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: (_ for _ in ()).throw(RuntimeError(secret)),
        maximum_pending=1,
        maximum_pending_bytes=1024,
    )
    plan = phx.solver.ProductionRunPlan(
        method,
        phx.solver.RobustRetryPolicy(),
        step_size=0.1,
        end_time=0.1,
        maximum_steps=1,
        checkpoint_interval=2,
        output_schedule=phx.solver.ExactTimeSchedule(jnp.asarray((0.1,))),
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest, plan, store, publisher=publisher
    )
    result = prepared.run(prepared.initial_state(jnp.zeros((1,))))
    terminal_text = (store.root / "terminal.json").read_text()

    assert result.failure is not None
    assert result.failure.error_code == "PRODUCTION_OUTPUT_DRAIN_FAILED"
    assert secret not in repr(result.failure)
    assert secret not in terminal_text
    assert (
        json.loads(terminal_text)["failure_error_code"]
        == "PRODUCTION_OUTPUT_DRAIN_FAILED"
    )


def test_first_repository_output_failure_commits_bounded_terminal_transaction(
    tmp_path: Any,
) -> None:
    method = phx.solver.SSPRK33FixedStepMethod(
        lambda time, state, args: jnp.ones_like(state)
    )
    repository, manifest, store, resolved, _, _ = _artifact_bindings(
        tmp_path / "first-output-failure",
        method,
        maximum_output_backlog_bytes=1,
    )
    plan = _repository_plan(
        method,
        end_time=0.1,
        output_schedule=phx.solver.ExactTimeSchedule(jnp.asarray((0.1,))),
    )
    publisher = phx.solver.ByteBoundedAsyncPublisher(
        lambda event_id, snapshot: None,
        maximum_pending=1,
        maximum_pending_bytes=1024,
    )
    prepared = phx.solver.PreparedProductionRun(
        manifest,
        plan,
        store,
        publisher=publisher,
        resolved_run_spec=resolved,
    )

    result = prepared.run(prepared.initial_state(jnp.zeros((1,))))
    committed = repository.get_manifest(store.artifact_id)

    assert result.failure is not None
    assert result.failure.error_code == "PRODUCTION_OUTPUT_PUBLISH_FAILED"
    assert result.state.last_checkpoint_id
    assert result.failure.last_checkpoint_id == result.state.last_checkpoint_id
    assert dict(committed.metadata)["phase"] == "terminal"
