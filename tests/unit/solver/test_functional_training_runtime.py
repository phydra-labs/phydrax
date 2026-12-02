import json
import sys
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
import phydrax._training_checkpoint as training_checkpoint
from phydrax._trainable import partition_parameters
from phydrax._training import DelayedTargetPolicy, TargetParameterState
from phydrax.solver._functional_residual import prepare_functional_residual
from phydrax.solver._functional_run import partition_functional_parameters
from phydrax.solver._functional_surrogate import (
    prepare_functional_update,
    PreparedFunctionalUpdate,
)


def _fixed_interval_solver(*, blocks: Any = None, evaluation: Any = False) -> Any:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray([1.0, -2.0]))
    component = domain.component()
    condition = phx.conditions.Residual("u", component, lambda value: value)
    batch = component.sample(
        phx.domain.PointSampling(
            4,
            layout=phx.domain.SampleLayout((("x",),)),
        ),
        key=jr.key(0),
    )
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component), batch
    )
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(realization),
        blocks=blocks,
        label="state",
    )
    return phx.solver.FunctionalSolver(
        functions={"u": field},
        terms=(term,),
        evaluation_terms=(term,) if evaluation else (),
    )


def _rejected_update_solver() -> Any:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray([0.0]))
    component = domain.component()
    condition = phx.conditions.Residual(
        "u",
        component,
        lambda value: domain.Parameter(
            jnp.where(value.func() <= 0.0, value.func() - 1.0, jnp.nan)
        ),
    )
    batch = component.points({"x": jnp.asarray([[0.25], [0.75]])})
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component),
        batch,
    )
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(realization),
    )
    return phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))


def _nonfinite_gradient_solver() -> Any:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray([0.0]))
    component = domain.component()
    condition = phx.conditions.Residual(
        "u",
        component,
        lambda value: domain.Parameter(jnp.sqrt(value.func())),
    )
    batch = component.points({"x": jnp.asarray([[0.25], [0.75]])})
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(
            phx.integration.from_samples(
                phx.integration.mean_over(component),
                batch,
            )
        ),
    )
    return phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))


def test_optax_line_search_rejects_nonfinite_gradient_without_committing() -> None:
    optax = pytest.importorskip("optax")
    solver = _nonfinite_gradient_solver()
    accepted_steps = []

    trained = solver.solve(
        num_iter=1,
        optim=optax.chain(
            optax.sgd(1.0),
            optax.scale_by_backtracking_linesearch(max_backtracking_steps=1),
        ),
        keep_best=False,
        log_every=0,
        jit=False,
        training=phx.solver.FunctionalTrainingPlan(),
        _accepted_update_hook=lambda step, _parameters: accepted_steps.append(step),
    )

    assert trained.training_state is not None
    kernel_state = trained.training_state.kernel_state
    assert trained.training_state.progress.update_step == 0
    assert int(kernel_state.nonfinite_rejections) == 1
    assert int(kernel_state.accepted_cursor) == 0
    assert accepted_steps == []
    assert jnp.array_equal(
        trained.training_state.current_functions["u"].func(),
        jnp.asarray([0.0]),
    )


def test_residual_block_layout_preserves_authored_loss_and_root_partition() -> None:
    layout = phx.terms.ResidualBlockLayout(("first", "second"))
    solver = _fixed_interval_solver(blocks=layout)
    params, fixed = partition_functional_parameters(solver.functions)
    prepared = solver.objective.prepare_training(
        (0,),
        scale=1.0,
        evaluation_key=jr.key(1),
        sampling_key=jr.key(2),
        iteration=1,
    )
    residual = prepare_functional_residual(prepared, params, fixed, solver.enforcement)

    assert residual.layout.logical_blocks == ((0, "first"), (0, "second"))
    assert jnp.allclose(residual.loss(params), solver.loss(key=jr.key(3)))
    first = residual.layout.logical_indices(0, "first")
    second = residual.layout.logical_indices(0, "second")
    assert first.size == second.size == 4


def test_prepared_update_separates_equal_physical_and_untransformed_surrogate() -> None:
    solver = _fixed_interval_solver()
    params, fixed = partition_functional_parameters(solver.functions)
    prepared = solver.objective.prepare_training(
        (0,),
        scale=1.0,
        evaluation_key=jr.key(4),
        sampling_key=jr.key(5),
        iteration=1,
    )
    update = prepare_functional_update(prepared, params, fixed, solver.enforcement)

    assert isinstance(update, PreparedFunctionalUpdate)
    physical = update.physical_values(solver.functions).total
    assert jnp.allclose(update.surrogate_loss(params, fixed), physical)


def _optax_backtracking_linesearch(learning_rate: float) -> Any:
    optax = pytest.importorskip("optax")
    return optax.chain(
        optax.sgd(learning_rate),
        optax.scale_by_backtracking_linesearch(max_backtracking_steps=1),
    )


@pytest.mark.parametrize(
    "optimizer_factory",
    (
        lambda: phx.optim.GaussNewton(
            line_search=phx.optim.ArmijoLineSearch(maximum_steps=2)
        ),
        lambda: phx.optim.NewtonKrylov(
            line_search=phx.optim.ArmijoLineSearch(maximum_steps=2)
        ),
        lambda: _optax_backtracking_linesearch(1.0),
    ),
    ids=("least-squares", "iterative", "optax-linesearch"),
)
def test_rejected_optimizer_step_preserves_target_and_accepted_progress(
    optimizer_factory: Any,
    tmp_path: Any,
) -> None:
    optimizer = optimizer_factory()
    solver = _rejected_update_solver()
    policy = DelayedTargetPolicy(2)
    initial_target = TargetParameterState.initialize(
        partition_parameters(solver.functions)[0],
        policy,
    )
    plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "rejected",
            every=1,
        )
    )
    accepted_steps = []

    trained = solver.solve(
        num_iter=1,
        optim=optimizer,
        keep_best=False,
        log_every=0,
        jit=False,
        training=plan,
        target_policy=policy,
        _accepted_update_hook=lambda step, _parameters: accepted_steps.append(step),
    )

    assert trained.training_state is not None
    state = trained.training_state
    assert state.progress.epoch == 1
    assert state.progress.update_step == 0
    assert int(state.kernel_state.accepted_cursor) == 0
    assert int(state.kernel_state.attempt_cursor) == 1
    assert state.kernel_state.targets is not None
    assert int(state.kernel_state.targets.update_count) == 0
    assert eqx.tree_equal(state.kernel_state.targets, initial_target)
    assert accepted_steps == []
    assert jnp.array_equal(
        state.current_functions["u"].func(),
        jnp.asarray([0.0]),
    )
    restored = solver.solve(
        num_iter=1,
        optim=optimizer,
        keep_best=False,
        log_every=0,
        jit=False,
        training=plan,
        target_policy=policy,
        resume=True,
    )
    assert restored.training_state.progress.epoch == 1
    assert restored.training_state.progress.update_step == 0
    # Native method states carry not-a-number sentinel metrics.
    assert jax.tree.all(
        jax.tree.map(
            lambda left, right: bool(jnp.array_equal(left, right, equal_nan=True)),
            eqx.filter(restored.training_state.kernel_state, eqx.is_array),
            eqx.filter(state.kernel_state, eqx.is_array),
        )
    )


def test_functional_checkpoint_resume_matches_uninterrupted_steps(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "functional",
            every=1,
        ),
        update_alignment=phx.optim.ConflictFreeUpdatePolicy(),
    )
    target_policy = DelayedTargetPolicy(1)
    solver = _fixed_interval_solver()
    interrupted = solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        target_policy=target_policy,
    )
    assert interrupted.training_state is not None
    assert interrupted.training_state.progress.update_step == 1
    targets = interrupted.training_state.kernel_state.targets
    assert targets is not None
    assert int(targets.update_count) == 1

    checkpoint_directory = tmp_path / "functional"
    state_path = next(checkpoint_directory.glob("state-*.eqx"))
    deserialize = training_checkpoint.eqx.tree_deserialise_leaves

    def replace_path_after_open(state_stream: Any, *args: Any, **kwargs: Any) -> Any:
        replacement = checkpoint_directory / "replacement.eqx"
        replacement.write_bytes(b"replacement")
        replacement.replace(state_path)
        return deserialize(state_stream, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            training_checkpoint.eqx,
            "tree_deserialise_leaves",
            replace_path_after_open,
        )
        with pytest.raises(ValueError, match="changed during reading"):
            solver.solve(
                num_iter=1,
                optim=phx.optim.sgd(0.05),
                keep_best=False,
                log_every=0,
                training=plan,
                target_policy=target_policy,
                resume=True,
            )
    # Republish the checkpoint whose file the replacement overwrote.
    solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        target_policy=target_policy,
    )
    restored = solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        target_policy=target_policy,
        resume=True,
    )
    assert restored.training_state.progress.update_step == 1
    assert eqx.tree_equal(
        restored.training_state.kernel_state,
        interrupted.training_state.kernel_state,
    )
    incompatible_plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "functional",
            every=2,
        )
    )
    with pytest.raises(ValueError, match="training-plan identity"):
        solver.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=incompatible_plan,
            target_policy=target_policy,
            resume=True,
        )
    with pytest.raises(ValueError, match="target-policy identity"):
        solver.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=plan,
            target_policy=DelayedTargetPolicy(2),
            resume=True,
        )
    with pytest.raises(ValueError, match="In-memory functional training-plan"):
        interrupted.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=incompatible_plan,
            target_policy=target_policy,
            resume=True,
        )
    with pytest.raises(ValueError, match="target-policy identity"):
        interrupted.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=plan,
            target_policy=DelayedTargetPolicy(2),
            resume=True,
        )

    disk_resumed = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        target_policy=target_policy,
        resume=True,
    )

    resumed = interrupted.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        target_policy=target_policy,
        resume=True,
    )
    uninterrupted = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=phx.solver.FunctionalTrainingPlan(
            update_alignment=phx.optim.ConflictFreeUpdatePolicy()
        ),
        target_policy=target_policy,
    )
    assert resumed.training_state.progress.update_step == 2
    assert int(resumed.training_state.kernel_state.targets.update_count) == 2
    assert eqx.tree_equal(
        resumed.training_state.kernel_state.targets,
        uninterrupted.training_state.kernel_state.targets,
    )
    assert eqx.tree_equal(
        disk_resumed.training_state.kernel_state.targets,
        uninterrupted.training_state.kernel_state.targets,
    )
    assert jnp.allclose(
        resumed.training_state.current_functions["u"].func(),
        uninterrupted.training_state.current_functions["u"].func(),
    )
    assert jnp.allclose(
        disk_resumed.training_state.current_functions["u"].func(),
        uninterrupted.training_state.current_functions["u"].func(),
    )
    assert eqx.tree_equal(
        resumed.training_state.kernel_state.rule_state.statistics,
        uninterrupted.training_state.kernel_state.rule_state.statistics,
    )
    assert eqx.tree_equal(
        disk_resumed.training_state.kernel_state.rule_state.statistics,
        uninterrupted.training_state.kernel_state.rule_state.statistics,
    )


def test_functional_checkpoint_binding_tracks_parameters_and_fails_closed(
    tmp_path: Any,
) -> None:
    solver = _fixed_interval_solver()

    def solve(name: Any, num_iter: Any, *, resume: Any = False) -> Any:
        return solver.solve(
            num_iter=num_iter,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=phx.solver.FunctionalTrainingPlan(
                checkpoint=phx.solver.FunctionalCheckpointPolicy(tmp_path / name, every=1)
            ),
            resume=resume,
        )

    def manifest(name: Any) -> Any:
        path = tmp_path / name / "manifest.json"
        return path, json.loads(path.read_text(encoding="utf-8"))

    solve("first", 1)
    solve("second", 2)
    first_path, first = manifest("first")
    _, second = manifest("second")
    first_binding = first["metadata"]["binding"]
    second_binding = second["metadata"]["binding"]
    assert first_binding["numeric_revision_id"] == first["kernel"]["parameter_revision"]
    assert first_binding["semantic_id"] == second_binding["semantic_id"]
    assert first_binding["numeric_revision_id"] != second_binding["numeric_revision_id"]
    assert (
        first_binding["executable_signature_id"]
        == second_binding["executable_signature_id"]
    )
    assert solve("first", 1, resume=True).training_state.progress.update_step == 1

    swapped = phx.ArtifactBindingIdentity(
        first_binding["semantic_id"],
        second_binding["numeric_revision_id"],
        first_binding["executable_signature_id"],
    ).to_record()
    first["metadata"]["binding"] = swapped
    first_path.write_text(json.dumps(first), encoding="utf-8")
    with pytest.raises(ValueError, match="binding numeric_revision_id"):
        solve("first", 1, resume=True)

    first["metadata"]["binding"] = dict(swapped, binding_id="0" * 64)
    first_path.write_text(json.dumps(first), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        solve("first", 1, resume=True)

    del first["metadata"]["binding"]
    first_path.write_text(json.dumps(first), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata fields are not canonical"):
        solve("first", 1, resume=True)


_RELAXATION_GAIN = 1.0


def _gained_relaxation(value: Any) -> Any:
    return _RELAXATION_GAIN * value


def test_functional_checkpoint_binds_code_derived_relaxation_map(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = _fixed_interval_solver()
    directory = tmp_path / "relaxed"

    def plan(checkpoint: Any) -> Any:
        return phx.solver.FunctionalTrainingPlan(
            checkpoint=checkpoint,
            pseudo_transient=(
                phx.solver.PseudoTransientPolicy(
                    0,
                    phx.solver.ResidualRelaxationMap("u", _gained_relaxation),
                    freshness="experimental_fixed",
                ),
            ),
        )

    def solve(training: Any, num_iter: int, *, resume: bool = False) -> Any:
        return solver.solve(
            num_iter=num_iter,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=training,
            resume=resume,
        )

    checkpointed = plan(phx.solver.FunctionalCheckpointPolicy(directory, every=1))
    solve(checkpointed, 1)
    resumed = solve(checkpointed, 2, resume=True)
    uninterrupted = solve(plan(None), 2)
    assert resumed.training_state.progress.update_step == 2
    assert jnp.allclose(
        resumed.training_state.current_functions["u"].func(),
        uninterrupted.training_state.current_functions["u"].func(),
    )

    monkeypatch.setattr(sys.modules[__name__], "_RELAXATION_GAIN", 2.0)
    changed = plan(phx.solver.FunctionalCheckpointPolicy(directory, every=1))
    assert changed.plan_id != checkpointed.plan_id
    with pytest.raises(ValueError, match="training-plan identity"):
        solve(changed, 3, resume=True)


def test_functional_session_cursor_resumes_in_memory(tmp_path: Any) -> None:
    events = []
    session = phx.execution.IterationSession(
        "functional-resume-session",
        sinks=(
            phx.execution.CallableIterationSink(
                events.append,
                "capture-functional-resume",
            ),
        ),
    )
    plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "session-resume",
            every=1,
        )
    )
    solver = _fixed_interval_solver()
    interrupted = solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        session=session,
        session_every=1,
    )

    assert interrupted.training_state is not None
    assert interrupted.training_state.progress.iteration_session_cursor == session.cursor
    assert [event.sequence for event in events] == list(range(session.cursor))
    with pytest.raises(ValueError, match="persisted iteration session"):
        interrupted.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=plan,
            resume=True,
        )
    with pytest.raises(ValueError, match="identity changed"):
        interrupted.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            keep_best=False,
            log_every=0,
            training=plan,
            session=phx.execution.IterationSession("another-session"),
            resume=True,
        )

    resumed = interrupted.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        keep_best=False,
        log_every=0,
        training=plan,
        session=session,
        session_every=1,
        resume=True,
    )

    assert resumed.training_state is not None
    assert resumed.training_state.progress.update_step == 2
    assert resumed.training_state.progress.iteration_session_cursor == session.cursor
    assert [event.sequence for event in events] == list(range(session.cursor))


def test_standard_optax_gradient_accumulation_preserves_update_semantics() -> None:
    solver = _fixed_interval_solver()
    standard = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=1,
        keep_best=False,
        log_every=0,
        training=phx.solver.FunctionalTrainingPlan(),
    )
    accumulated = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=3,
        keep_best=False,
        log_every=0,
        training=phx.solver.FunctionalTrainingPlan(),
        target_policy=DelayedTargetPolicy(1),
    )

    assert accumulated.training_state is not None
    assert accumulated.training_state.progress.update_step == 2
    assert accumulated.training_state.progress.microstep == 6
    assert accumulated.training_state.gradient_accumulation == 3
    targets = accumulated.training_state.kernel_state.targets
    assert targets is not None
    assert int(targets.update_count) == 2
    assert jnp.allclose(
        standard["u"].func(),
        accumulated["u"].func(),
    )


@pytest.mark.parametrize(
    "optimizer_factory",
    (
        lambda: phx.optim.GaussNewton(),
        lambda: phx.optim.NewtonKrylov(),
        lambda: phx.optim.lbfgs(),
        lambda: _optax_backtracking_linesearch(0.1),
    ),
    ids=("gauss-newton", "newton-krylov", "native-lbfgs", "optax-linesearch"),
)
def test_gradient_accumulation_rejects_nonstandard_functional_backends(
    optimizer_factory: Any,
) -> None:
    optimizer = optimizer_factory()
    with pytest.raises(ValueError, match="only by standard Optax"):
        _fixed_interval_solver().solve(
            num_iter=1,
            optim=optimizer,
            gradient_accumulation=2,
            keep_best=False,
            log_every=0,
        )


def test_gradient_accumulation_rejects_stateful_functional_preparation() -> None:
    plan = phx.solver.FunctionalTrainingPlan(
        diagnostics=phx.solver.FunctionalDiagnosticsPolicy(every=1),
    )
    with pytest.raises(ValueError, match="does not support stateful"):
        _fixed_interval_solver().solve(
            num_iter=1,
            optim=phx.optim.sgd(0.05),
            gradient_accumulation=2,
            keep_best=False,
            log_every=0,
            training=plan,
        )


def test_fixed_evaluation_selection_is_recorded() -> None:
    solver = _fixed_interval_solver(evaluation=True)
    plan = phx.solver.FunctionalTrainingPlan(
        selection=phx.solver.FunctionalSelectionPolicy(every=1)
    )
    trained = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        log_every=0,
        training=plan,
    )
    assert trained.training_state is not None
    assert trained.training_state.progress.best_value is not None
    assert trained.training_state.progress.best_step in (1, 2)


def test_accumulated_functional_checkpoint_resume_is_exact(tmp_path: Any) -> None:
    solver = _fixed_interval_solver()
    target_policy = DelayedTargetPolicy(1)
    checkpoint_plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "accumulated-functional",
            every=1,
        )
    )
    uninterrupted = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=2,
        keep_best=False,
        log_every=0,
        training=phx.solver.FunctionalTrainingPlan(),
        target_policy=target_policy,
    )
    interrupted = solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=2,
        keep_best=False,
        log_every=0,
        training=checkpoint_plan,
        target_policy=target_policy,
    )
    disk_resumed = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=2,
        keep_best=False,
        log_every=0,
        training=checkpoint_plan,
        target_policy=target_policy,
        resume=True,
    )
    memory_resumed = interrupted.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        gradient_accumulation=2,
        keep_best=False,
        log_every=0,
        training=checkpoint_plan,
        target_policy=target_policy,
        resume=True,
    )

    assert uninterrupted.training_state is not None
    assert disk_resumed.training_state is not None
    assert memory_resumed.training_state is not None
    assert disk_resumed.training_state.progress.microstep == 4
    assert memory_resumed.training_state.progress.microstep == 4
    assert eqx.tree_equal(
        disk_resumed.training_state.current_functions,
        uninterrupted.training_state.current_functions,
    )
    assert eqx.tree_equal(
        memory_resumed.training_state.current_functions,
        uninterrupted.training_state.current_functions,
    )
    with pytest.raises(ValueError, match="gradient-accumulation identity"):
        interrupted.solve(
            num_iter=2,
            optim=phx.optim.sgd(0.05),
            gradient_accumulation=1,
            keep_best=False,
            log_every=0,
            training=checkpoint_plan,
            target_policy=target_policy,
            resume=True,
        )


def test_checkpoint_resume_replays_resampled_collocation(tmp_path: Any) -> None:
    domain = phx.domain.Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(),
        rwf=False,
        key=jr.key(20),
    )
    field = domain.Model("x")(model)
    component = domain.component()
    condition = phx.conditions.Residual("u", component, lambda value: value)
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.per_step(
            phx.integration.mean_over(component),
            phx.integration.MonteCarloPlan(4),
        ),
    )
    solver = phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))
    plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "resampled",
            every=1,
        )
    )
    solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.01),
        keep_best=False,
        log_every=0,
        seed=21,
        training=plan,
    )
    resumed = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.01),
        keep_best=False,
        log_every=0,
        seed=21,
        training=plan,
        resume=True,
    )
    uninterrupted = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.01),
        keep_best=False,
        log_every=0,
        seed=21,
        training=phx.solver.FunctionalTrainingPlan(),
    )

    resumed_leaves = jax.tree.leaves(resumed.trainable_functions())
    uninterrupted_leaves = jax.tree.leaves(uninterrupted.trainable_functions())
    assert all(
        jnp.allclose(left, right)
        for left, right in zip(
            resumed_leaves,
            uninterrupted_leaves,
            strict=True,
        )
    )


def test_kfac_checkpoint_resume_matches_uninterrupted_steps(tmp_path: Any) -> None:
    domain = phx.domain.Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(),
        rwf=False,
        key=jr.key(29),
    )
    field = domain.Model("x")(model)
    component = domain.component()
    condition = phx.conditions.Residual("u", component, lambda value: value)
    batch = component.points({"x": jnp.asarray([[0.1], [0.4], [0.7], [0.9]])})
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(
            phx.integration.from_samples(
                phx.integration.mean_over(component),
                batch,
            )
        ),
    )
    solver = phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))
    plan = phx.solver.FunctionalTrainingPlan(
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "kfac",
            every=1,
        )
    )
    first_events = []
    first_session = phx.execution.IterationSession(
        "kfac-resume-session",
        sinks=(
            phx.execution.CallableIterationSink(
                first_events.append,
                "capture-kfac-checkpoint",
            ),
        ),
    )
    interrupted = solver.solve(
        num_iter=1,
        optim=phx.optim.kfac(damping=1e-2),
        keep_best=False,
        log_every=0,
        jit=False,
        seed=30,
        training=plan,
        session=first_session,
        session_every=1,
    )
    resumed_events = []
    resumed_session = phx.execution.IterationSession(
        "kfac-resume-session",
        sinks=(
            phx.execution.CallableIterationSink(
                resumed_events.append,
                "capture-kfac-resume",
            ),
        ),
    )
    resumed = solver.solve(
        num_iter=2,
        optim=phx.optim.kfac(damping=1e-2),
        keep_best=False,
        log_every=0,
        jit=False,
        seed=30,
        training=plan,
        session=resumed_session,
        session_every=1,
        resume=True,
    )
    uninterrupted = solver.solve(
        num_iter=2,
        optim=phx.optim.kfac(damping=1e-2),
        keep_best=False,
        log_every=0,
        jit=False,
        seed=30,
        training=phx.solver.FunctionalTrainingPlan(),
    )

    resumed_leaves = jax.tree.leaves(resumed.trainable_functions())
    uninterrupted_leaves = jax.tree.leaves(uninterrupted.trainable_functions())
    assert all(
        jnp.allclose(left, right)
        for left, right in zip(
            resumed_leaves,
            uninterrupted_leaves,
            strict=True,
        )
    )
    assert interrupted.training_state is not None
    assert (
        interrupted.training_state.progress.iteration_session_cursor
        == first_session.cursor
    )
    assert resumed.training_state is not None
    assert (
        resumed.training_state.progress.iteration_session_cursor == resumed_session.cursor
    )


def test_target_policy_keep_best_requires_fixed_selection_and_resumes_exactly(
    tmp_path: Any,
) -> None:
    solver = _fixed_interval_solver(evaluation=True)
    target_policy = DelayedTargetPolicy(1)
    with pytest.raises(ValueError, match="fixed FunctionalSelectionPolicy"):
        solver.solve(
            num_iter=1,
            optim=phx.optim.sgd(0.05),
            log_every=0,
            target_policy=target_policy,
        )

    plan = phx.solver.FunctionalTrainingPlan(
        selection=phx.solver.FunctionalSelectionPolicy(every=1),
        checkpoint=phx.solver.FunctionalCheckpointPolicy(
            tmp_path / "target-selection",
            every=1,
        ),
    )
    interrupted = solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(0.05),
        log_every=0,
        training=plan,
        target_policy=target_policy,
    )
    disk_resumed = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        log_every=0,
        training=plan,
        target_policy=target_policy,
        resume=True,
    )
    resumed = interrupted.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        log_every=0,
        training=plan,
        target_policy=target_policy,
        resume=True,
    )
    uninterrupted = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(0.05),
        log_every=0,
        training=plan,
        target_policy=target_policy,
    )

    assert uninterrupted.training_state is not None
    reference = uninterrupted.training_state
    assert reference.progress.best_value is not None
    for candidate_solver in (resumed, disk_resumed):
        assert candidate_solver.training_state is not None
        candidate = candidate_solver.training_state
        assert candidate.progress == reference.progress
        assert eqx.tree_equal(
            candidate.current_functions,
            reference.current_functions,
        )
        assert eqx.tree_equal(candidate.best_functions, reference.best_functions)
        candidate_kernel = candidate.kernel_state
        reference_kernel = reference.kernel_state
        assert eqx.tree_equal(candidate_kernel.rule_state, reference_kernel.rule_state)
        assert eqx.tree_equal(candidate_kernel.targets, reference_kernel.targets)
        assert int(candidate_kernel.attempt_cursor) == int(
            reference_kernel.attempt_cursor
        )
        assert int(candidate_kernel.accepted_cursor) == int(
            reference_kernel.accepted_cursor
        )
        assert jnp.array_equal(
            jr.key_data(candidate_kernel.root_key),
            jr.key_data(reference_kernel.root_key),
        )


def test_exact_nonlinear_correction_freezes_base_and_restores_physical_scale() -> None:
    solver = _fixed_interval_solver()
    correction = solver.functions["u"].domain.Parameter(jnp.asarray([0.5, 1.0]))
    problem = phx.solver.prepare_functional_correction(
        solver,
        {"u": correction},
        epsilon=0.1,
    )

    correction_params, _, _ = partition_parameters(problem.training_solver.functions)
    expected = solver.functions["u"].func() + 0.1 * correction.func()
    scaled_loss = problem.training_solver.loss(key=jr.key(9))
    finalized = problem.finalize(problem.training_solver)

    assert len(jax.tree.leaves(correction_params)) == 1
    assert jnp.allclose(problem.training_solver.functions["u"].func(), expected)
    assert jnp.allclose(
        scaled_loss,
        finalized.loss(key=jr.key(9)) / 0.1**2,
    )


def test_training_policy_publishes_finite_ntk_diagnostics() -> None:
    trained = _fixed_interval_solver().solve(
        num_iter=1,
        optim=phx.optim.sgd(0.01),
        keep_best=False,
        log_every=0,
        training=phx.solver.FunctionalTrainingPlan(
            diagnostics=phx.solver.FunctionalDiagnosticsPolicy(
                every=1,
                gradient_alignment=False,
                ntk=True,
                ntk_probes=2,
                ntk_eigenvalues=1,
            )
        ),
    )

    assert "ntk/trace" in trained.training_diagnostics
    assert bool(trained.training_diagnostics["ntk/finite"])
    assert trained.training_diagnostics["ntk/trace"] > 0.0


def test_frozen_correction_field_preserves_explicit_derivative_rules() -> None:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(2.0).with_derivative_rule(
        phx.domain.CallbackDerivativeRule(lambda **kwargs: domain.Parameter(7.0))
    )
    frozen = phx.solver.freeze_domain_function(field)
    derivative = phx.operators.partial_n(frozen, var="x", order=1)

    assert jnp.allclose(derivative.func(), 7.0)
