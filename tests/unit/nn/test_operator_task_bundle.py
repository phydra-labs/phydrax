#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax._trainable import combine_parameters, partition_parameters
from phydrax.exterior import FormType, FormValueSpec


def _batch(*, cases: Any = 2, size: Any = 8) -> Any:
    axis = phx.nn.operator.OperatorAxis(
        "x", jnp.arange(size, dtype="float64") / size, periodic=True
    )
    return phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.arange(cases * size, dtype="float64").reshape(cases, size),
                axes=(axis,),
            )
        },
        queries={
            "solution-query": phx.nn.operator.FunctionSamples(values=None, axes=(axis,))
        },
        case_axes=("case",),
        case_shape=(cases,),
    )


def _periodic_fourier_batch(*, cases: Any = 2, size: Any = 8) -> Any:
    axis = phx.nn.operator.OperatorAxis(
        "x",
        jnp.arange(size, dtype="float64") / size,
        quadrature_weights=jnp.full(size, 1.0 / size),
        basis="fourier",
        periodic=True,
    )
    return phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.arange(cases * size, dtype="float64").reshape(cases, size),
                axes=(axis,),
            )
        },
        queries={
            "solution-query": phx.nn.operator.FunctionSamples(
                values=None,
                axes=(axis,),
            )
        },
        case_axes=("case",),
        case_shape=(cases,),
    )


def _task(*, revision: Any = "1") -> Any:
    return phx.nn.operator.OperatorTask(
        "periodic-map",
        revision=revision,
        dimension_basis=("length",),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "input",
                role="source",
                source_name="u",
                dimension=phx.units.DIMENSIONLESS,
                scale=2.0,
                offset=1.0,
            ),
            phx.nn.operator.OperatorFieldSpec(
                "solution",
                role="target",
                query_name="solution-query",
                dimension=phx.units.DIMENSIONLESS,
                scale=3.0,
                offset=4.0,
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "solution-query",
                geometry_kind="tensor_grid",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
            ),
        ),
        metadata={"source": {"family": "synthetic"}, "tags": ["periodic"]},
    )


def _fixed_task() -> Any:
    base = _task()
    return phx.nn.operator.OperatorTask(
        base.task_id,
        revision=base.revision,
        dimension_basis=base.dimension_basis,
        fields=base.fields,
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "solution-query",
                geometry_kind="tensor_grid",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
                fixed_geometry=True,
            ),
        ),
        problem=phx.nn.operator.OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=True,
        ),
        metadata=base.metadata,
    )


def _solution_binding(task: Any) -> Any:
    port = task.field_by_name["solution"].value_port()
    return {
        "output_ports": {"output": port},
        "port_mapping": phx.PortMapping(outputs=((port.port_id, port.port_id),)),
    }


def _trained(
    *,
    model: Any = None,
    revision: Any = "1",
    output_pipeline: Any = None,
    compilation_strategy: Any = "eager",
    dtype_policy: Any = None,
) -> Any:
    if model is None:
        model = phx.nn.operator.architectures.FNO(
            n_modes=(3,),
            width=4,
            depth=1,
            coordinate_embedding=False,
            source_key="u",
            key=jr.key(12),
        )
    return phx.nn.operator.training.TrainedOperator(
        model,
        _task(revision=revision),
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        **_solution_binding(_task(revision=revision)),
        output_pipeline=output_pipeline,
        dtype_policy=dtype_policy,
        compilation_strategy=compilation_strategy,
        provenance={"dataset": "immutable-dataset"},
    )


def test_operator_task_contracts() -> None:
    task = _task()
    restored = phx.nn.operator.OperatorTask.from_dict(task.to_dict())

    assert restored.fingerprint == task.fingerprint
    assert restored.fields[0].dimension == phx.units.DIMENSIONLESS
    assert restored.queries[0].coordinate_dimensions == (phx.units.LENGTH,)
    assert len(task.fingerprint) == 64
    task.validate_batch(_batch())
    with pytest.raises(ValueError, match="axes absent from dimension_basis"):
        phx.nn.operator.OperatorTask(
            task.task_id,
            revision=task.revision,
            dimension_basis=(),
            fields=task.fields,
            queries=task.queries,
            problem=task.problem,
            metadata=task.metadata,
        )

    pde = phx.equations.PDEProblemIR(
        coordinates=(
            phx.equations.PDECoordinate("x", "space", dimension=phx.units.LENGTH),
        ),
        fields=(phx.equations.PDEField("u", coordinates=("x",)),),
    )
    dimensionless_query = phx.nn.operator.OperatorQuerySpec(
        "pde-query",
        geometry_kind="tensor_grid",
        coordinate_components=("x",),
        coordinate_dimensions=(phx.units.DIMENSIONLESS,),
    )
    with pytest.raises(ValueError, match="Embedded PDE dimensions"):
        phx.nn.operator.OperatorTask(
            "pde-basis-mismatch",
            fields=(
                phx.nn.operator.OperatorFieldSpec(
                    "u",
                    role="target",
                    query_name="pde-query",
                ),
            ),
            queries=(dimensionless_query,),
            pde=pde,
            dimension_basis=(),
        )

    batch = _batch()
    with pytest.raises(ValueError, match="absent from the task"):
        task.validate_batch(
            phx.nn.operator.OperatorBatch(
                inputs={**batch.inputs, "undeclared": batch.input("u")},
                queries=batch.queries,
                case_axes=batch.case_axes,
                case_shape=batch.case_shape,
            )
        )
    payload = _task().to_dict()
    payload["schema_version"] = 1

    with pytest.raises(ValueError, match="current canonical fields"):
        phx.nn.operator.OperatorTask.from_dict(payload)
    legacy_field = _task().to_dict()
    legacy_field["fields"][0]["dimension"] = [0.0]
    with pytest.raises(TypeError, match="canonical mapping"):
        phx.nn.operator.OperatorTask.from_dict(legacy_field)

    legacy_query = _task().to_dict()
    legacy_query["queries"][0]["coordinate_dimensions"] = [[1.0]]
    with pytest.raises(TypeError, match="canonical mappings"):
        phx.nn.operator.OperatorTask.from_dict(legacy_query)


def test_operator_task_refuses_saved_field_without_form_type() -> None:
    payload = _task().to_dict()
    del payload["fields"][0]["form_type"]
    with pytest.raises(ValueError, match="form_type"):
        phx.nn.operator.OperatorTask.from_dict(payload)


def test_operator_task_form_round_trip_binds_embedded_pde_identity() -> None:
    form_type = FormType(1, 0)
    pde = phx.equations.PDEProblemIR(
        coordinates=(phx.equations.PDECoordinate("x", "space"),),
        fields=(
            phx.equations.PDEField(
                "u",
                coordinates=("x",),
                form=FormValueSpec(form_type, proxy="scalar"),
            ),
        ),
    )
    task = phx.nn.operator.OperatorTask(
        "form-map",
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "u",
                role="target",
                query_name="query",
                representation="scalar",
                form_type=form_type,
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "query", geometry_kind="point_cloud", coordinate_components=("x",)
            ),
        ),
        pde=pde,
    )
    restored = phx.nn.operator.OperatorTask.from_dict(task.to_dict())
    assert restored.fingerprint == task.fingerprint
    assert restored.to_dict() == task.to_dict()
    missing_form = task.to_dict()
    missing_form["pde"]["fields"][0]["form"] = None
    with pytest.raises(ValueError, match="form identity"):
        phx.nn.operator.OperatorTask.from_dict(missing_form)


@pytest.mark.parametrize(
    "form_type",
    [
        None,
        FormType(2, 0),
        FormType(1, 1, twist="twisted"),
        FormType(1, 0, fiber_shape=(1,)),
        FormType(1, 0, ambient_dimension=2),
    ],
    ids=["absent", "dimension", "degree-twist", "fiber", "ambient"],
)
def test_operator_task_rejects_equal_channel_count_with_wrong_form_identity(
    form_type: FormType | None,
) -> None:
    pde = phx.equations.PDEProblemIR(
        coordinates=(phx.equations.PDECoordinate("x", "space"),),
        fields=(
            phx.equations.PDEField(
                "u",
                coordinates=("x",),
                form=FormValueSpec(FormType(1, 0), proxy="scalar"),
            ),
        ),
    )
    with pytest.raises(ValueError, match="form identity"):
        phx.nn.operator.OperatorTask(
            "wrong-form-map",
            fields=(
                phx.nn.operator.OperatorFieldSpec(
                    "u",
                    role="target",
                    query_name="query",
                    representation="scalar",
                    form_type=form_type,
                ),
            ),
            queries=(
                phx.nn.operator.OperatorQuerySpec(
                    "query", geometry_kind="point_cloud", coordinate_components=("x",)
                ),
            ),
            pde=pde,
        )


def test_operator_artifact_round_trip_preserves_form_binding(tmp_path: Path) -> None:
    base = _task()
    task_payload = base.to_dict()
    task_payload["fields"][1]["form_type"] = FormType(1, 0).to_dict()
    task = phx.nn.operator.OperatorTask.from_dict(task_payload)
    trained = phx.nn.operator.training.TrainedOperator(
        _trained().execution_model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        **_solution_binding(task),
    )
    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    restored = phx.nn.operator.training.load_trained_operator(destination)
    assert restored.task.to_dict() == task.to_dict()
    assert restored.task_fingerprint == trained.task_fingerprint
    assert jnp.allclose(
        restored.predict(_batch()).field("solution").values,
        trained.predict(_batch()).field("solution").values,
    )


def test_operator_artifact_refuses_missing_saved_form_identity(tmp_path: Path) -> None:
    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, _trained())
    manifest_path = destination / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    del payload["task"]["fields"][0]["form_type"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="form_type"):
        phx.nn.operator.training.load_trained_operator(destination)


def test_trained_operator_contracts() -> None:
    trained = _trained()
    batch = _batch()
    prepared = trained.prepare(batch)
    assert trained.execution_plan.execution_model is trained.execution_model
    assert trained.execution_plan.compilation_strategy == "eager"
    assert trained.execution_plan.padding_policy == "explicit_mask"
    assert prepared.plan_fingerprint == trained.execution_plan.fingerprint
    nondimensional = (batch.input("u").values - 1.0) / 2.0

    assert jnp.allclose(prepared.execution_batch.input("u").values, nondimensional)
    raw = (
        trained.execution_model.predict_prevalidated(prepared.execution_batch)
        .field("output")
        .values
    )
    prediction = trained.predict_prepared(prepared).field("solution").values
    assert jnp.allclose(prediction, raw * 3.0 + 4.0)

    compiled = _trained(compilation_strategy="compiled")
    compiled_prediction = compiled.predict(batch).field("solution").values
    assert jnp.allclose(compiled_prediction, prediction)

    other = _trained(revision="2")
    with pytest.raises(ValueError, match="different runtime contract"):
        other.predict_prepared(prepared)

    other_dtype = _trained(
        dtype_policy=phx.nn.operator.training.OperatorDTypePolicy(compute_dtype="float64")
    )
    with pytest.raises(ValueError, match="different runtime contract"):
        other_dtype.predict_prepared(prepared)
    source_coordinates = jnp.linspace(0.0, 1.0, 4)[:, None]
    batch = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.linspace(-1.0, 1.0, 4),
                coordinates=source_coordinates,
            )
        },
        queries={
            "spatial": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=jnp.linspace(0.0, 1.0, 3)[:, None],
            ),
            "sensors": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=jnp.asarray([[0.25], [0.75]]),
            ),
        },
    )
    targets = (
        ("state", "spatial", phx.nn.operator.OperatorOutputSpec("scalar")),
        (
            "flux",
            "sensors",
            phx.nn.operator.OperatorOutputSpec(2, component_names=("x", "y")),
        ),
    )
    graph = phx.nn.operator.OperatorBranchGraph(
        tuple(
            phx.nn.operator.OperatorBranchSpec(
                name,
                role="both",
                geometry_kind="point_cloud",
                source_name="u",
                query_name=query_name,
                output_spec=spec,
            )
            for name, query_name, spec in targets
        )
    )
    model = phx.nn.operator.architectures.ABUPT(
        graph,
        input_channels={"state": "scalar", "flux": "scalar"},
        coord_dims={"state": 1, "flux": 1},
        anchor_counts={"state": 2, "flux": 2},
        width=4,
        depth=1,
        num_heads=1,
        key=jr.key(41),
    )
    task = phx.nn.operator.OperatorTask(
        "coupled-map",
        revision="1",
        dimension_basis=("length",),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "input",
                role="source",
                source_name="u",
                dimension=phx.units.DIMENSIONLESS,
            ),
            *tuple(
                phx.nn.operator.OperatorFieldSpec(
                    name,
                    role="target",
                    query_name=query_name,
                    channels=spec.channels,
                    component_names=spec.component_names,
                    dimension=phx.units.DIMENSIONLESS,
                )
                for name, query_name, spec in targets
            ),
        ),
        queries=tuple(
            phx.nn.operator.OperatorQuerySpec(
                name,
                geometry_kind="point_cloud",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
            )
            for name in ("spatial", "sensors")
        ),
    )
    ports = {name: task.field_by_name[name].value_port() for name in ("state", "flux")}
    trained = phx.nn.operator.training.TrainedOperator(
        model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        output_ports=ports,
        port_mapping=phx.PortMapping(
            outputs=tuple((port.port_id, port.port_id) for port in ports.values())
        ),
    )

    prediction = trained.predict(batch)

    assert tuple(prediction.fields) == ("flux", "state")
    assert tuple(prediction.queries) == ("sensors", "spatial")
    assert prediction.field("state").values.shape == (3,)
    assert prediction.field("flux").values.shape == (2, 2)


def test_normalized_output_pipeline_enforces_physical_conservation(tmp_path: Any) -> None:
    pipeline = phx.nn.operator.training.OperatorOutputPipeline(
        phx.nn.operator.training.ConservationProjection("solution", source_name="u")
    )
    trained = _trained(output_pipeline=pipeline)
    batch = _batch()
    prediction = trained.predict(batch)
    source_total = phx.nn.operator.training.operator_integral(
        batch.input("u").values,
        batch.input("u"),
        case_shape=batch.case_shape,
    )
    predicted_total = phx.nn.operator.training.operator_integral(
        prediction.field("solution").values,
        batch.query("solution-query"),
        case_shape=batch.case_shape,
    )

    assert jnp.allclose(predicted_total, source_total)
    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    restored = phx.nn.operator.training.load_trained_operator(destination)
    restored_total = phx.nn.operator.training.operator_integral(
        restored.predict(batch).field("solution").values,
        batch.query("solution-query"),
        case_shape=batch.case_shape,
    )
    manifest = phx.nn.operator.training.load_operator_artifact_manifest(destination)
    assert jnp.allclose(restored_total, source_total)
    assert "format_version" not in manifest.to_dict()
    assert manifest.precision_evidence == trained.precision_evidence.to_dict()
    assert restored.precision_evidence == trained.precision_evidence
    assert manifest.output_pipeline_fingerprint == pipeline.fingerprint
    assert restored.output_pipeline is not None
    assert restored.output_pipeline.fingerprint == pipeline.fingerprint


def test_fixed_query_geometry_is_shared_and_persistently_bound(tmp_path: Any) -> None:
    batch = _batch()
    task = _fixed_task()
    fingerprint = batch.query("solution-query").geometry_fingerprint()
    trained = phx.nn.operator.training.TrainedOperator(
        _trained().execution_model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        **_solution_binding(task),
        fixed_query_fingerprints={"solution-query": fingerprint},
    )

    coordinates = jnp.broadcast_to(
        batch.query("solution-query").coordinates_array(
            case_shape=batch.case_shape,
        ),
        batch.case_shape + batch.query("solution-query").sample_shape + (1,),
    )
    case_dependent = phx.nn.operator.OperatorBatch(
        inputs=batch.inputs,
        queries={
            "solution-query": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=coordinates.at[1].add(0.125),
            )
        },
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )
    case_task = phx.nn.operator.OperatorTask(
        "case-dependent-fixed-query",
        dimension_basis=("length",),
        fields=task.fields,
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "solution-query",
                geometry_kind="point_cloud",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
                fixed_geometry=True,
            ),
        ),
        problem=task.problem,
    )
    with pytest.raises(ValueError, match="shared by every case"):
        case_task.validate_batch(case_dependent)

    altered_axis = phx.nn.operator.OperatorAxis(
        "x",
        batch.query("solution-query").axes[0].nodes + 0.01,
        periodic=True,
    )
    altered = phx.nn.operator.OperatorBatch(
        inputs=batch.inputs,
        queries={
            "solution-query": phx.nn.operator.FunctionSamples(
                values=None,
                axes=(altered_axis,),
            )
        },
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )
    with pytest.raises(ValueError, match="different physical geometry"):
        trained.predict(altered)

    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    restored = phx.nn.operator.training.load_trained_operator(destination)
    assert dict(restored.fixed_query_fingerprints) == {"solution-query": fingerprint}
    with pytest.raises(ValueError, match="different physical geometry"):
        restored.predict(altered)


def test_operator_artifact_manifest_rejects_noncanonical_fields(tmp_path: Any) -> None:
    phx.nn.operator.training.save_operator_artifact(tmp_path, _trained())
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 3
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="current canonical fields"):
        phx.nn.operator.training.load_trained_operator(tmp_path)


def test_operator_artifact_binding_tracks_parameters_and_fails_closed(
    tmp_path: Any,
) -> None:
    base = _trained()
    parameters, model_state, fixed = partition_parameters(base.execution_model)
    updated = _trained(
        model=combine_parameters(
            jax.tree.map(lambda leaf: leaf + 1.0, parameters), model_state, fixed
        )
    )
    base_path = phx.nn.operator.training.save_operator_artifact(tmp_path / "base", base)
    updated_path = phx.nn.operator.training.save_operator_artifact(
        tmp_path / "updated", updated
    )
    base_binding = phx.nn.operator.training.load_operator_artifact_manifest(
        base_path
    ).binding
    updated_binding = phx.nn.operator.training.load_operator_artifact_manifest(
        updated_path
    ).binding
    assert base_binding["semantic_id"] == updated_binding["semantic_id"]
    assert base_binding["numeric_revision_id"] != updated_binding["numeric_revision_id"]
    assert (
        base_binding["executable_signature_id"]
        == updated_binding["executable_signature_id"]
    )
    phx.nn.operator.training.load_trained_operator(base_path)

    manifest_path = updated_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["binding"] = dict(base_binding)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="binding numeric_revision_id"):
        phx.nn.operator.training.load_trained_operator(updated_path)

    manifest["binding"] = dict(base_binding, binding_id="0" * 64)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        phx.nn.operator.training.load_trained_operator(updated_path)

    del manifest["binding"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="current canonical fields"):
        phx.nn.operator.training.load_trained_operator(updated_path)


def test_operator_artifact_round_trips_the_port_binding_and_fails_closed(
    tmp_path: Any,
) -> None:
    task = _task()
    target = task.field_by_name["solution"].value_port()
    # A dimensionless-by-omission declaration leaves aspects unverified.
    declared = phx.ValuePort(
        "solution", event_shape=(), component_ids=("solution",), representation="scalar"
    )
    trained = phx.nn.operator.training.TrainedOperator(
        _trained().execution_model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        output_ports={"output": declared},
        port_mapping=phx.PortMapping(outputs=((declared.port_id, target.port_id),)),
    )
    destination = phx.nn.operator.training.save_operator_artifact(
        tmp_path / "artifact", trained
    )
    restored = phx.nn.operator.training.load_trained_operator(destination)

    assert restored.port_binding.outputs == ((declared.port_id, target.port_id),)
    assert restored.port_binding.unverified == trained.port_binding.unverified
    assert ("output", declared.port_id, "dimensions") in restored.port_binding.unverified
    assert restored.output_ports["output"].port_id == declared.port_id
    assert restored.contract_fingerprint == trained.contract_fingerprint

    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["port_binding"]["output_ports"]["output"]["frame_id"] = "rotated"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="output ports are invalid"):
        phx.nn.operator.training.load_trained_operator(destination)


def test_operator_artifact_rejects_inconsistent_precision_evidence(tmp_path: Any) -> None:
    trained = _trained(
        dtype_policy=phx.nn.operator.training.OperatorDTypePolicy(
            compute_dtype="bfloat16"
        )
    )
    phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["precision_evidence"]["compute_dtype"] = "float32"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="precision evidence disagrees"):
        phx.nn.operator.training.load_trained_operator(tmp_path)


def test_operator_artifact_rejects_unknown_architecture_codec(tmp_path: Any) -> None:
    phx.nn.operator.training.save_operator_artifact(tmp_path, _trained())
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["execution_model_architecture_id"] = "unknown.operator:FNO"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown operator architecture ID"):
        phx.nn.operator.training.load_trained_operator(tmp_path)


def test_portable_operator_artifact_round_trips_inference_and_training_state(
    tmp_path: Any,
) -> None:
    trained = _trained()
    batch = _batch()
    destination = phx.nn.operator.training.save_operator_artifact(
        tmp_path,
        trained,
        training_state={"step": jnp.asarray(7), "loss": jnp.asarray(0.25)},
        training_metadata={"epoch": 2},
    )
    manifest = phx.nn.operator.training.load_operator_artifact_manifest(destination)
    assert manifest.format == "phydrax-operator-artifact"
    assert manifest.execution_model_architecture_id == "phydrax.operator.architecture:FNO"
    recipe = json.dumps(manifest.execution_model_recipe, sort_keys=True)
    assert "phydrax.operator.architecture:FNO" in recipe
    assert "phydrax.nn.layer:Linear" in recipe

    restored = phx.nn.operator.training.load_trained_operator(destination)
    resume = phx.nn.operator.training.load_operator_training_state(destination)

    assert restored.task.fingerprint == trained.task.fingerprint
    assert restored.contract_fingerprint == trained.contract_fingerprint
    assert jnp.allclose(
        restored.predict(batch).field("solution").values,
        trained.predict(batch).field("solution").values,
    )
    assert int(resume.state["step"]) == 7
    assert resume.metadata == {"epoch": 2}


@pytest.mark.parametrize(
    ("model", "architecture_id"),
    (
        (
            phx.nn.operator.architectures.CNO(
                spatial_ndim=1,
                width=4,
                depth=1,
                oversample_factor=1,
                source_key="u",
                key=jr.key(41),
            ),
            "phydrax.operator.architecture:periodic-fourier-cno",
        ),
        (
            phx.nn.operator.architectures.UNO(
                spatial_ndim=1,
                widths=(4, 6),
                oversample_factor=1,
                source_key="u",
                key=jr.key(42),
            ),
            "phydrax.operator.architecture:periodic-fourier-uno",
        ),
    ),
)
def test_periodic_fourier_cno_artifacts_round_trip_with_semantic_ids(
    tmp_path: Any,
    model: Any,
    architecture_id: Any,
) -> None:
    trained = phx.nn.operator.training.TrainedOperator(
        model,
        _task(),
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        **_solution_binding(_task()),
    )
    batch = _periodic_fourier_batch()
    expected = trained.predict(batch).field("solution").values
    destination = phx.nn.operator.training.save_operator_artifact(
        tmp_path / type(model).__name__,
        trained,
    )
    manifest = phx.nn.operator.training.load_operator_artifact_manifest(destination)
    restored = phx.nn.operator.training.load_trained_operator(destination)

    assert manifest.execution_model_architecture_id == architecture_id
    assert architecture_id in json.dumps(
        manifest.execution_model_recipe,
        sort_keys=True,
    )
    assert jnp.allclose(
        restored.predict(batch).field("solution").values,
        expected,
    )


@pytest.mark.parametrize(
    ("model", "legacy_id"),
    (
        (
            phx.nn.operator.architectures.CNO(
                spatial_ndim=1,
                width=3,
                depth=1,
                oversample_factor=1,
                source_key="u",
                key=jr.key(43),
            ),
            "phydrax.operator.architecture:CNO",
        ),
        (
            phx.nn.operator.architectures.UNO(
                spatial_ndim=1,
                widths=(3, 4),
                oversample_factor=1,
                source_key="u",
                key=jr.key(44),
            ),
            "phydrax.operator.architecture:UNO",
        ),
    ),
)
def test_periodic_fourier_cno_artifacts_reject_legacy_ids(
    tmp_path: Any,
    model: Any,
    legacy_id: Any,
) -> None:
    trained = phx.nn.operator.training.TrainedOperator(
        model,
        _task(),
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        **_solution_binding(_task()),
    )
    destination = phx.nn.operator.training.save_operator_artifact(
        tmp_path / type(model).__name__,
        trained,
    )
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["execution_model_architecture_id"] = legacy_id
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown operator architecture ID"):
        phx.nn.operator.training.load_trained_operator(destination)


def test_wavelet_operator_artifacts_round_trip_without_model_templates(
    tmp_path: Any,
) -> None:
    models = (
        phx.nn.operator.architectures.WaveletNeuralOperator(
            1,
            in_channels="scalar",
            out_channels="scalar",
            levels=2,
            wavelet="db2",
            width=4,
            depth=1,
            source_key="u",
            key=jr.key(31),
        ),
        phx.nn.operator.architectures.MultiwaveletOperator(
            in_channels="scalar",
            out_channels="scalar",
            order=2,
            levels=2,
            width=4,
            depth=1,
            source_key="u",
            key=jr.key(32),
        ),
    )
    batch = _batch()

    for model in models:
        trained = phx.nn.operator.training.TrainedOperator(
            model,
            _task(),
            training_evidence=phx.nn.operator.OperatorTrainingEvidence(
                regime="task_specific"
            ),
            **_solution_binding(_task()),
        )
        expected = trained.predict(batch).field("solution").values
        destination = phx.nn.operator.training.save_operator_artifact(
            tmp_path / type(model).__name__,
            trained,
        )

        restored = phx.nn.operator.training.load_trained_operator(destination)
        actual = restored.predict(batch).field("solution").values
        manifest = phx.nn.operator.training.load_operator_artifact_manifest(destination)

        assert manifest.execution_model_architecture_id == (
            f"phydrax.operator.architecture:{type(model).__name__}"
        )
        assert jnp.allclose(actual, expected)


def test_sfno_artifact_round_trips_s2fft_plan_without_model_template(
    tmp_path: Any,
) -> None:
    space = phx.discretization.SphericalSpectralPlan(3).prepare()
    plan = space.transform
    axes = (
        phx.nn.operator.OperatorAxis(
            "theta",
            plan.theta,
            quadrature_weights=plan.theta_quadrature_weights,
            basis="sphere",
        ),
        phx.nn.operator.OperatorAxis(
            "phi",
            plan.phi,
            quadrature_weights=plan.phi_quadrature_weights,
            basis="fourier",
            periodic=True,
        ),
    )
    batch = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.cos(plan.theta)[:, None] * jnp.ones((1, plan.phi.size)),
                axes=axes,
            )
        },
        queries={
            "solution-query": phx.nn.operator.FunctionSamples(values=None, axes=axes)
        },
    )
    task = phx.nn.operator.OperatorTask(
        "spherical-map",
        dimension_basis=(),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "input",
                role="source",
                source_name="u",
                dimension=phx.units.DIMENSIONLESS,
            ),
            phx.nn.operator.OperatorFieldSpec(
                "solution",
                role="target",
                query_name="solution-query",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "solution-query",
                geometry_kind="sphere",
                coordinate_components=("theta", "phi"),
                quadrature="physical_required",
                fixed_geometry=True,
            ),
        ),
        problem=phx.nn.operator.OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=True,
        ),
    )
    model = phx.nn.operator.architectures.SFNO(
        space,
        width=4,
        depth=1,
        source_key="u",
        key=jr.key(33),
    )
    trained = phx.nn.operator.training.TrainedOperator(
        model,
        task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence(
            regime="task_specific"
        ),
        **_solution_binding(task),
        fixed_query_fingerprints={
            "solution-query": batch.query("solution-query").geometry_fingerprint()
        },
    )
    expected = trained.predict(batch).field("solution").values

    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    restored = phx.nn.operator.training.load_trained_operator(destination)
    assert isinstance(restored.execution_model, phx.nn.operator.architectures.SFNO)
    actual = restored.predict(batch).field("solution").values

    assert restored.execution_model.plan.fingerprint == plan.fingerprint
    assert restored.execution_model.plan.layout_id == space.layout.layout_id
    assert jnp.allclose(actual, expected)


def test_portable_operator_artifact_loads_in_fresh_process(tmp_path: Any) -> None:
    trained = _trained()
    expected = trained.predict(_batch()).field("solution").values
    destination = phx.nn.operator.training.save_operator_artifact(tmp_path, trained)
    script = """
import json
import sys

import jax.numpy as jnp
import numpy as np

import phydrax as phx

size = 8
axis = phx.nn.operator.OperatorAxis(
    "x", jnp.arange(size, dtype="float64") / size, periodic=True
)
batch = phx.nn.operator.OperatorBatch(
    inputs={
        "u": phx.nn.operator.FunctionSamples(
            values=jnp.arange(2 * size, dtype="float64").reshape(2, size),
            axes=(axis,),
        )
    },
    queries={
        "solution-query": phx.nn.operator.FunctionSamples(values=None, axes=(axis,))
    },
    case_axes=("case",),
    case_shape=(2,),
)
manifest = phx.nn.operator.training.load_operator_artifact_manifest(sys.argv[1])
restored = phx.nn.operator.training.load_trained_operator(sys.argv[1])
values = restored.predict(batch).field("solution").values
print(
    json.dumps(
        {
            "architecture_id": manifest.execution_model_architecture_id,
            "values": np.asarray(values).tolist(),
        }
    )
)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(destination)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])

    assert payload["architecture_id"] == "phydrax.operator.architecture:FNO"
    assert jnp.allclose(jnp.asarray(payload["values"]), expected)


def test_operator_artifact_checksum_and_task_fingerprint_fail_closed(
    tmp_path: Any,
) -> None:
    phx.nn.operator.training.save_operator_artifact(tmp_path, _trained())
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = tmp_path / manifest["execution_model_file"]
    model_path.write_bytes(model_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="model checksum"):
        phx.nn.operator.training.load_trained_operator(tmp_path)

    phx.nn.operator.training.save_operator_artifact(tmp_path, _trained())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task_fingerprint"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="task fingerprint"):
        phx.nn.operator.training.load_trained_operator(tmp_path)


def test_operator_artifact_rejects_manifest_member_path_escape(tmp_path: Any) -> None:
    phx.nn.operator.training.save_operator_artifact(tmp_path / "artifact", _trained())
    manifest_path = tmp_path / "artifact" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["execution_model_file"] = str(
        (tmp_path / "artifact" / manifest["execution_model_file"]).resolve()
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical basename"):
        phx.nn.operator.training.load_trained_operator(tmp_path / "artifact")


def _external_manifest(tmp_path: Any) -> Any:
    checkpoint = tmp_path / "external.bin"
    checkpoint.write_bytes(b"verified-external-state")
    manifest = phx.nn.operator.adapters.OperatorCheckpointManifest(
        architecture="FNO",
        model_version="1.0.0",
        source_uri="https://example.test/source",
        checkpoint_uri="https://example.test/checkpoint",
        revision="immutable-revision",
        input_schema={"u": "case_x"},
        output_schema={"solution": "case_x"},
        preprocessing={"layout": "native"},
        normalization={"kind": "task-owned"},
        dataset_provenance=("immutable-dataset",),
        code_license="Apache-2.0",
        weights_license="CC-BY-4.0",
        checkpoint_sha256=phx.nn.operator.adapters.checkpoint_sha256(checkpoint),
    )
    manifest_path = tmp_path / "external.json"
    phx.nn.operator.adapters.save_operator_manifest(manifest_path, manifest)
    return manifest_path, checkpoint


def _external_trained(
    manifest_path: Any, checkpoint: Any, runner: Any, capabilities: Any, **options: Any
) -> Any:
    return phx.nn.operator.training.load_external_trained_operator(
        manifest_path,
        checkpoint,
        lambda external_manifest, checkpoint_path: runner,
        _task(),
        phx.nn.operator.OperatorTrainingEvidence(regime="task_specific"),
        input_adapter=lambda batch, external_manifest: batch.input("u").values,
        output_adapter=lambda output, batch, external_manifest: output,
        capabilities=capabilities,
        in_size="scalar",
        out_size="scalar",
        **_solution_binding(_task()),
        **options,
    )


def test_external_checkpoint_enters_the_same_task_bound_runtime(tmp_path: Any) -> None:
    manifest_path, checkpoint = _external_manifest(tmp_path)
    trained = _external_trained(
        manifest_path,
        checkpoint,
        lambda payload, key: 2.0 * payload,
        phx.ExecutionCapabilities("functional-jax"),
    )
    values = _batch().input("u").values
    assert jnp.allclose(
        trained.predict(_batch()).field("solution").values,
        3.0 * values + 1.0,
    )


def test_host_only_external_checkpoint_runs_eagerly_and_refuses_compilation(
    tmp_path: Any,
) -> None:
    manifest_path, checkpoint = _external_manifest(tmp_path)
    calls = []

    def runner(payload: Any, key: Any) -> Any:
        calls.append(key)
        return 2.0 * payload

    host_only = phx.ExecutionCapabilities("host-inference", host_only=True)
    with pytest.raises(ValueError, match="compiled strategy requires jit"):
        phx.nn.operator.training.TrainedOperator(
            _external_trained(
                manifest_path, checkpoint, runner, host_only
            ).execution_model,
            _task(),
            training_evidence=phx.nn.operator.OperatorTrainingEvidence(
                regime="task_specific"
            ),
            compilation_strategy="compiled",
            **_solution_binding(_task()),
        )
    trained = _external_trained(manifest_path, checkpoint, runner, host_only)
    values = _batch().input("u").values
    assert jnp.allclose(
        trained.predict(_batch()).field("solution").values, 3.0 * values + 1.0
    )
    assert len(calls) == 1
    prepared = trained.prepare(_batch())
    with pytest.raises(TypeError, match="JAX transformations"):
        jax.jit(lambda: trained.predict_prepared(prepared).field("solution").values)()
    assert len(calls) == 1


def test_training_checkpoint_uses_only_current_manifest(tmp_path: Any) -> None:
    batch = _batch()
    target = jnp.zeros_like(batch.input("u").values)
    model = _trained().execution_model
    optimizer_state = {"momentum": jnp.ones((2,), dtype="float64")}
    schema = phx.nn.operator.training.operator_batch_schema(
        batch,
        target=phx.nn.operator.OperatorTargetBatch.from_arrays(
            {"solution": target},
            batch,
        ),
    )
    checkpoint = phx.nn.operator.training.save_operator_training_checkpoint(
        tmp_path / "checkpoint",
        model,
        optimizer_state,
        step=7,
        key=jr.key(9),
        schema=schema,
    )

    restored = phx.nn.operator.training.load_operator_training_checkpoint(
        checkpoint,
        model,
        optimizer_state,
        expected_schema=schema,
    )
    assert restored.step == 7
    assert jnp.array_equal(restored.key, jr.key(9))
    assert jnp.array_equal(
        restored.optimizer_state["momentum"], optimizer_state["momentum"]
    )

    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "format_version" not in manifest
    manifest["format_version"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="current canonical fields"):
        phx.nn.operator.training.load_operator_training_checkpoint(
            checkpoint,
            model,
            optimizer_state,
            expected_schema=schema,
        )


def test_training_checkpoint_rejects_manifest_path_escape(tmp_path: Any) -> None:
    model = _trained().execution_model
    optimizer_state = {"momentum": jnp.ones((2,), dtype="float64")}
    checkpoint = phx.nn.operator.training.save_operator_training_checkpoint(
        tmp_path / "checkpoint-path",
        model,
        optimizer_state,
        step=1,
        key=jr.key(3),
    )
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_state = checkpoint / manifest["state_file"]
    outside = tmp_path / "outside.eqx"
    outside.write_bytes(source_state.read_bytes())
    manifest["state_file"] = str(outside)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="state identity"):
        phx.nn.operator.training.load_operator_training_checkpoint(
            checkpoint,
            model,
            optimizer_state,
        )


def test_training_checkpoint_rejects_deep_manifest_before_state_read(
    tmp_path: Any,
) -> None:
    model = _trained().execution_model
    optimizer_state = {"momentum": jnp.ones((2,), dtype="float64")}
    checkpoint = phx.nn.operator.training.save_operator_training_checkpoint(
        tmp_path / "checkpoint-depth",
        model,
        optimizer_state,
        step=1,
        key=jr.key(4),
    )
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    nested = "leaf"
    for _ in range(70):
        nested = [nested]
    manifest["metadata"] = {"nested": nested}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        phx.nn.operator.training.load_operator_training_checkpoint(
            checkpoint,
            model,
            optimizer_state,
        )


def test_operator_task_supports_geometry_only_nurbs_source_round_trip() -> None:
    task = phx.nn.operator.OperatorTask(
        "cad-geometry-only-map",
        revision="1",
        dimension_basis=("length",),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "geometry",
                channels=0,
                role="source",
                source_name="geometry",
                representation="geometry",
            ),
            phx.nn.operator.OperatorFieldSpec(
                "pressure",
                channels="scalar",
                role="target",
                query_name="surface",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "surface",
                geometry_kind="point_cloud",
                coordinate_components=("x", "y", "z"),
                coordinate_dimensions=(
                    phx.units.LENGTH,
                    phx.units.LENGTH,
                    phx.units.LENGTH,
                ),
            ),
        ),
    )
    restored = phx.nn.operator.OperatorTask.from_dict(task.to_dict())
    assert restored.fingerprint == task.fingerprint
    assert restored.field_by_name["geometry"].channels == 0
    assert restored.field_by_name["geometry"].representation == "geometry"

    nurbs = phx.nn.operator.NURBSPatchSamples(
        control_points=jnp.zeros((2, 3, 4, 3)),
        control_weights=jnp.ones((2, 3, 4)),
        control_param_coords=jnp.zeros((2, 3, 4, 2)),
        control_mask=jnp.ones((2, 3, 4), dtype=jnp.bool_),
        knot_vectors=(
            jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0, 1.0]), (2, 3, 4)),
            jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0, 1.0]), (2, 3, 4)),
        ),
        knot_masks=(
            jnp.ones((2, 3, 4), dtype=jnp.bool_),
            jnp.ones((2, 3, 4), dtype=jnp.bool_),
        ),
        degrees=jnp.ones((2, 3, 2), dtype=jnp.int32),
        patch_mask=jnp.ones((2, 3), dtype=jnp.bool_),
    )
    query = phx.nn.operator.FunctionSamples(values=None, coordinates=jnp.zeros((2, 5, 3)))
    batch = phx.nn.operator.OperatorBatch(
        inputs={"geometry": nurbs}, queries={"surface": query}, case_axes=("case",)
    )
    task.validate_batch(batch)

    # A geometry-only source refuses non-None FunctionSamples values.
    bad_batch = phx.nn.operator.OperatorBatch(
        inputs={
            "geometry": phx.nn.operator.FunctionSamples(
                values=jnp.ones((2, 5)), coordinates=jnp.zeros((2, 5, 3))
            )
        },
        queries={"surface": query},
        case_axes=("case",),
    )
    with pytest.raises(ValueError, match="cannot carry sampled values"):
        task.validate_batch(bad_batch)
