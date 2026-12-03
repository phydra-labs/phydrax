#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import inspect
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, is_dataclass
from typing import Any, assert_never, ClassVar, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax.ein as ein

from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._frozendict import frozendict
from ...._numerics import log_normalize
from ...._strict import StrictModule
from ...._training_objective import _ObjectiveContribution
from ...._validation import finite_real_scalar, nonnegative_integer
from ....graph import (
    broadcast_operator_topology,
    cochain_metric_reduce,
    CochainMetricReduction,
    CochainResidualProgram,
)
from ....graph._cochain_ops import _cochain_riesz
from ....graph._sheaf import _apply_active_mask, SheafLaplacianOperator
from ....kernels import AbstractPositiveDefiniteKernel
from ....sparse import EdgeRelation, gather_routes
from ....typing import parse, PRNGKey
from ..data import (
    FunctionSamples,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorPrediction,
    OperatorTargetBatch,
)
from ..metrics import operator_l2_loss
from ..task import OperatorTask
from ..topology import scatter_operator_graph_entities


@dataclass(frozen=True)
class OperatorLossContext:
    """Paired execution-space and physical-space views for one loss evaluation."""

    execution_prediction: OperatorPrediction
    execution_batch: OperatorBatch
    execution_targets: OperatorTargetBatch
    physical_prediction: OperatorPrediction
    physical_batch: OperatorBatch
    physical_targets: OperatorTargetBatch
    normalization: Any = None
    case_log_weights: Array | None = None
    case_mask: Array | None = None
    sampling_probabilities: Array | None = None
    task: Any = None
    target_execution_prediction: OperatorPrediction | None = None
    target_physical_prediction: OperatorPrediction | None = None

    def view(
        self,
        space: Literal["execution", "physical"],
        /,
    ) -> tuple[OperatorPrediction, OperatorBatch, OperatorTargetBatch]:
        if space == "execution":
            return (
                self.execution_prediction,
                self.execution_batch,
                self.execution_targets,
            )
        if space == "physical":
            return (
                self.physical_prediction,
                self.physical_batch,
                self.physical_targets,
            )
        raise ValueError("Loss space must be 'execution' or 'physical'.")


OperatorAccumulationKind = Literal["case_mean", "single_batch"]
SheafAlignmentMode: TypeAlias = Literal["dirichlet", "kernel"]
SheafAlignmentSpace: TypeAlias = Literal["execution", "physical"]


@dataclass(frozen=True)
class _OperatorCaseMeasure:
    normalized_weights: Array
    log_support: Array
    valid: Array


def _operator_case_measure(
    context: OperatorLossContext,
    /,
    *,
    dtype: Any,
) -> _OperatorCaseMeasure:
    case_count = math.prod(context.execution_batch.case_shape)
    log_weights = (
        jnp.zeros((case_count,), dtype=dtype)
        if context.case_log_weights is None
        else jnp.asarray(context.case_log_weights, dtype=dtype).reshape((-1,))
    )
    mask = (
        jnp.ones((case_count,), dtype=jnp.bool_)
        if context.case_mask is None
        else jnp.asarray(context.case_mask, dtype=jnp.bool_).reshape((-1,))
    )
    probabilities = (
        jnp.ones((case_count,), dtype=dtype)
        if context.sampling_probabilities is None
        else jnp.asarray(context.sampling_probabilities, dtype=dtype).reshape((-1,))
    )
    expected = (case_count,)
    if (
        log_weights.shape != expected
        or mask.shape != expected
        or probabilities.shape != expected
    ):
        raise ValueError("Operator case measure arrays must align with case shape.")
    probabilities = eqx.error_if(
        probabilities,
        jnp.any(mask & (~jnp.isfinite(probabilities) | (probabilities <= 0.0))),
        "Active operator case sampling probabilities must be finite and positive.",
    )
    adjusted = log_weights - jnp.log(probabilities)
    normalized, log_support, valid = log_normalize(
        adjusted,
        axes=0,
        mask=mask,
        accumulation_dtype=dtype,
    )
    return _OperatorCaseMeasure(
        normalized,
        jnp.where(valid, log_support, jnp.zeros_like(log_support)),
        valid,
    )


def _nonuniform_case_measure(
    context: OperatorLossContext,
    /,
    *,
    dtype: Any,
) -> Array:
    case_count = math.prod(context.execution_batch.case_shape)
    log_weights = (
        jnp.zeros((case_count,), dtype=dtype)
        if context.case_log_weights is None
        else jnp.asarray(context.case_log_weights, dtype=dtype).reshape((-1,))
    )
    mask = (
        jnp.ones((case_count,), dtype=jnp.bool_)
        if context.case_mask is None
        else jnp.asarray(context.case_mask, dtype=jnp.bool_).reshape((-1,))
    )
    probabilities = (
        jnp.ones((case_count,), dtype=dtype)
        if context.sampling_probabilities is None
        else jnp.asarray(context.sampling_probabilities, dtype=dtype).reshape((-1,))
    )
    return (
        jnp.any(~mask)
        | jnp.any(~jnp.isfinite(log_weights))
        | jnp.any(log_weights != log_weights[0])
        | jnp.any(~jnp.isfinite(probabilities) | (probabilities <= 0.0))
        | jnp.any(probabilities != probabilities[0])
    )


def _case_mean_contribution(
    value: Array,
    context: OperatorLossContext,
    /,
) -> _ObjectiveContribution:
    array = jnp.asarray(value)
    measure = _operator_case_measure(context, dtype=array.real.dtype)
    support = measure.valid.astype(array.real.dtype)
    numerator = jnp.where(measure.valid, array, jnp.zeros_like(array))
    return _ObjectiveContribution(numerator, support, measure.log_support)


@dataclass(frozen=True)
class CochainResidualInput:
    """Bind one residual-program input to a prediction or source field."""

    kind: Literal["prediction", "source"]
    field: str

    def __post_init__(self) -> None:
        if self.kind not in ("prediction", "source"):
            raise ValueError(
                "Cochain residual input kind must be 'prediction' or 'source'."
            )
        if not self.field:
            raise ValueError("Cochain residual input field must be non-empty.")


class AbstractOperatorLossTerm(ABC):
    """One named scalar objective evaluated against a rich operator batch."""

    if TYPE_CHECKING:

        @property
        def name(self) -> str: ...

        @property
        def weight(self) -> float: ...

    @property
    def accumulation_kind(self) -> OperatorAccumulationKind:
        return "single_batch"

    @abstractmethod
    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        raise NotImplementedError

    def contribution(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> _ObjectiveContribution:
        """Return the additive form used by objective and gradient aggregation."""
        value = self(
            model,
            prediction,
            batch,
            targets,
            key=key,
            step=step,
            training=training,
            context=context,
        )
        if self.accumulation_kind == "case_mean":
            return _case_mean_contribution(value, context)
        array = jnp.asarray(value)
        return _ObjectiveContribution(
            array,
            jnp.ones((), dtype=array.real.dtype),
        )

    @property
    @abstractmethod
    def fingerprint(self) -> str:
        """Stable identity included in exact-resume compatibility checks."""
        raise NotImplementedError


@dataclass(frozen=True)
class CochainResidualLoss(AbstractOperatorLossTerm):
    """Topology-aware physics loss evaluated by a shared cochain residual program."""

    name: str
    program: CochainResidualProgram
    inputs: Mapping[str, CochainResidualInput]
    output: str
    weight: float = 1.0
    accumulation_kind: ClassVar[OperatorAccumulationKind] = "case_mean"
    reduction: CochainMetricReduction = "graph_mean"
    topology_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Cochain residual loss names must be non-empty.")
        if not isinstance(self.program, CochainResidualProgram):
            raise TypeError("program must be a CochainResidualProgram.")
        normalized: dict[str, CochainResidualInput] = {}
        for name, binding in self.inputs.items():
            if not isinstance(binding, CochainResidualInput):
                raise TypeError(
                    f"Cochain residual input {name!r} must be a CochainResidualInput."
                )
            normalized[str(name)] = binding
        if frozenset(normalized) != frozenset(self.program.input_specs):
            raise ValueError(
                "CochainResidualLoss inputs must exactly match the program input schema."
            )
        object.__setattr__(self, "inputs", frozendict(normalized))
        if self.output not in self.program.output_specs:
            raise KeyError(f"Unknown cochain residual output {self.output!r}.")
        if self.reduction not in ("graph_mean", "metric_mean", "metric_sum"):
            raise ValueError(
                "reduction must be 'graph_mean', 'metric_mean', or 'metric_sum'."
            )
        if not jnp.isfinite(self.weight):
            raise ValueError("Cochain residual loss weight must be finite.")
        if self.topology_fingerprint is not None and not self.topology_fingerprint:
            raise ValueError("topology_fingerprint must be non-empty when provided.")

    def _samples_and_values(
        self,
        binding: CochainResidualInput,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        task: OperatorTask | None,
        expected: Any,
        /,
    ) -> tuple[Any, Array]:
        actual_name = binding.field
        task_field = None
        if task is not None:
            if binding.field not in task.field_by_name:
                raise KeyError(f"Unknown task field {binding.field!r}.")
            task_field = task.field_by_name[binding.field]
            if (
                task_field.form_type is None
                or task_field.representation != "cochain"
                or task_field.form_type.form_type_id != expected.form_type_id
            ):
                raise ValueError(
                    f"Task field {binding.field!r} cochain semantics do not match the residual program."
                )

        if binding.kind == "prediction":
            if task_field is not None and not task_field.is_target:
                raise ValueError(
                    f"Task field {binding.field!r} is not a predicted target field."
                )
            predicted = prediction.field(actual_name)
            return batch.query(predicted.query_name), predicted.values

        if task_field is not None:
            if not task_field.is_source:
                raise ValueError(f"Task field {binding.field!r} is not a source field.")
            actual_name = task_field._source_binding()
        samples = batch.function_input(actual_name)
        if samples.values is None:
            raise ValueError(f"Source field {actual_name!r} has no sampled values.")
        return samples, jnp.asarray(samples.values)

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del model, prediction, batch, targets, step, training
        physical_prediction, physical_batch, _ = context.view("physical")
        task = context.task
        if task is not None and not isinstance(task, OperatorTask):
            raise TypeError("Operator loss context task must be an OperatorTask.")

        reference_topology = None
        reference_fingerprint = None
        full_fields: dict[str, Array] = {}
        coverage_by_input: dict[str, Array] = {}
        for name, expected in self.program.input_specs.items():
            samples, values = self._samples_and_values(
                self.inputs[name],
                physical_prediction,
                physical_batch,
                task,
                expected,
            )
            topology = samples.topology
            if (
                topology is None
                or topology.kind != "cell_complex"
                or topology.entity != "node"
            ):
                raise ValueError(
                    f"Cochain residual input {name!r} requires node-based cell-complex topology."
                )
            fingerprint = topology.graph_fingerprint
            if reference_fingerprint is None:
                reference_fingerprint = fingerprint
                reference_topology = topology
            elif fingerprint != reference_fingerprint:
                raise ValueError(
                    "Cochain residual inputs do not share one canonical topology."
                )
            if (
                self.topology_fingerprint is not None
                and fingerprint != self.topology_fingerprint
            ):
                raise ValueError(
                    "Cochain residual topology does not match its declared fingerprint."
                )
            full_fields[name] = scatter_operator_graph_entities(
                samples,
                values,
                case_shape=physical_batch.case_shape,
            )
            coverage_by_input[name] = scatter_operator_graph_entities(
                samples,
                jnp.ones(
                    physical_batch.case_shape + samples.sample_shape,
                    dtype=jnp.bool_,
                ),
                case_shape=physical_batch.case_shape,
            )

        if reference_topology is None:
            raise ValueError("Cochain residual loss has no bound input samples.")
        topology = broadcast_operator_topology(
            reference_topology,
            physical_batch.case_shape,
        )
        graph = topology.graph
        if not isinstance(graph.nodes, Mapping):
            raise ValueError("Cochain residual topology requires named node metadata.")
        cell_degree = jnp.asarray(graph.nodes["cell_dim"], dtype=jnp.int32)
        valid_nodes = (
            jnp.ones(cell_degree.shape, dtype=jnp.bool_)
            if graph.node_mask is None
            else jnp.asarray(graph.node_mask, dtype=jnp.bool_)
        )
        for name, expected in self.program.input_specs.items():
            required = valid_nodes & (cell_degree == expected.degree)
            full_fields[name] = eqx.error_if(
                full_fields[name],
                jnp.any(
                    required & ~jnp.asarray(coverage_by_input[name], dtype=jnp.bool_)
                ),
                f"Cochain residual input {name!r} does not cover every degree-{expected.degree} cell.",
            )

        residual = self.program(graph, full_fields, key=key)[self.output]
        squared = jnp.real(jnp.conj(residual) * residual)
        if squared.ndim > 1:
            squared = jnp.sum(squared, axis=tuple(range(1, squared.ndim)))
        output_spec = self.program.output_specs[self.output]
        active = valid_nodes & (cell_degree == output_spec.degree)
        if "hodge_star" not in graph.nodes:
            raise ValueError("Cochain residual topology requires Hodge-star metadata.")
        metric = jnp.asarray(graph.nodes["hodge_star"], dtype=squared.dtype)
        metric_energy = None
        if self.reduction != "graph_mean":
            weighted = _cochain_riesz(graph, residual, output_spec.degree)
            metric_energy = jnp.real(jnp.conj(residual) * weighted)
            if metric_energy.ndim > 1:
                metric_energy = jnp.sum(
                    metric_energy, axis=tuple(range(1, metric_energy.ndim))
                )
        positions = jnp.arange(cell_degree.shape[0], dtype=jnp.int32)
        ends = jnp.cumsum(jnp.asarray(graph.n_node, dtype=jnp.int32))
        graph_index = jnp.searchsorted(ends, positions, side="right").astype(jnp.int32)
        graph_index = jnp.where(positions < jnp.sum(graph.n_node), graph_index, -1)
        case_measure = _operator_case_measure(context, dtype=squared.real.dtype)
        graph_count = graph.n_node.shape[0]
        if graph_count != case_measure.normalized_weights.shape[0]:
            raise ValueError(
                "Cochain residual accumulation requires one graph per operator case."
            )
        safe_case_index = jnp.where(graph_index >= 0, graph_index, 0)
        segment_weight = jnp.where(
            graph_index >= 0,
            graph_count * case_measure.normalized_weights[safe_case_index],
            0.0,
        )
        value = cochain_metric_reduce(
            squared,
            metric,
            graph_index,
            n_graph=graph_count,
            reduction=self.reduction,
            entity_mask=active,
            segment_weight=segment_weight,
            metric_energy=metric_energy,
        )
        return jnp.asarray(self.weight, dtype=value.dtype) * value

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "kind": "cochain_residual",
                "name": self.name,
                "weight": self.weight,
                "program": self.program.fingerprint,
                "inputs": {
                    name: {
                        "kind": binding.kind,
                        "field": binding.field,
                    }
                    for name, binding in sorted(self.inputs.items())
                },
                "output": self.output,
                "reduction": self.reduction,
                "topology_fingerprint": self.topology_fingerprint,
                "space": "physical",
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OperatorLossTerm(AbstractOperatorLossTerm):
    """Adapt a custom scalar or explicit per-case callable.

    Canonical dataset case weights make scalar callbacks ambiguous. Weighted
    training therefore requires ``case_reduction="per_case"`` and a ``(case,)``
    result; scalar callbacks fail closed rather than silently dropping weights.
    """

    name: str
    fn: Callable[..., Array]
    weight: float = 1.0
    identity: str | None = None
    space: Literal["execution", "physical"] = "physical"
    case_reduction: Literal["scalar", "per_case"] = "scalar"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Operator loss term names must be non-empty.")
        if not callable(self.fn):
            raise TypeError("Operator loss term fn must be callable.")
        if not jnp.isfinite(self.weight):
            raise ValueError("Operator loss term weight must be finite.")
        parsed_space = parse(self.space, SheafAlignmentSpace, "space")
        if self.case_reduction not in ("scalar", "per_case"):
            raise ValueError("case_reduction must be 'scalar' or 'per_case'.")
        object.__setattr__(self, "space", parsed_space)

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del prediction, batch, targets
        selected_prediction, selected_batch, selected_targets = context.view(self.space)
        value = self.fn(
            selected_prediction,
            selected_batch,
            selected_targets,
            model=model,
            key=key,
            step=step,
            training=training,
            context=context,
        )
        array = jnp.asarray(value)
        if self.case_reduction == "per_case":
            expected = (selected_batch.case_shape[0],)
            if array.shape != expected:
                raise ValueError(
                    f"Custom per-case operator losses must return shape {expected}; got {array.shape}."
                )
            array = _weighted_case_reduction(array, context, "mean")
        else:
            if array.ndim != 0:
                raise ValueError(
                    "Custom scalar operator losses must return a scalar unless case_reduction='per_case'."
                )
            array = eqx.error_if(
                array,
                _nonuniform_case_measure(context, dtype=array.real.dtype),
                "A scalar custom OperatorLossTerm cannot consume nonuniform/masked "
                "case weights. Declare case_reduction='per_case' and return one "
                "value per case.",
            )
        return jnp.asarray(self.weight, dtype=array.dtype) * array

    @property
    def accumulation_kind(self) -> OperatorAccumulationKind:
        return "case_mean" if self.case_reduction == "per_case" else "single_batch"

    @property
    def fingerprint(self) -> str:
        identity = self.identity
        if identity is None:
            if inspect.isfunction(self.fn) or inspect.ismethod(self.fn):
                identity = f"{self.fn.__module__}.{self.fn.__qualname__}"
            else:
                function_type = type(self.fn)
                identity = f"{function_type.__module__}.{function_type.__qualname__}"
        payload = json.dumps(
            {
                "kind": "custom",
                "name": self.name,
                "weight": self.weight,
                "identity": identity,
                "space": self.space,
                "case_reduction": self.case_reduction,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SupervisedOperatorLoss(AbstractOperatorLossTerm):
    """Named supervised L² objective in physical or execution space."""

    name: str = "supervised_l2"
    weight: float = 1.0
    prediction_field: str | None = None
    target_field: str | None = None
    relative: bool = False
    squared: bool = True
    reduction: Literal["mean", "sum"] = "mean"
    epsilon: float = 1e-12
    space: Literal["execution", "physical"] = "physical"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Operator loss term names must be non-empty.")
        if not jnp.isfinite(self.weight):
            raise ValueError("Operator loss term weight must be finite.")
        if self.reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'.")
        if self.reduction == "none":
            raise ValueError("Training loss terms must reduce to a scalar.")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive.")
        parsed_space = parse(self.space, SheafAlignmentSpace, "space")
        object.__setattr__(self, "space", parsed_space)

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del model, prediction, batch, targets, key, step, training
        selected_prediction, selected_batch, selected_targets = context.view(self.space)
        prediction_name = self.prediction_field
        if prediction_name is None:
            if len(selected_prediction.fields) != 1:
                raise ValueError(
                    "prediction_field is required for multi-output predictions."
                )
            prediction_name = next(iter(selected_prediction.fields))
        target_name = self.target_field
        if target_name is None:
            if prediction_name in selected_targets.fields:
                target_name = prediction_name
            elif len(selected_targets.fields) == 1:
                target_name = next(iter(selected_targets.fields))
            else:
                raise ValueError("target_field is required for multi-target batches.")
        predicted = selected_prediction.field(prediction_name)
        truth = selected_targets.field(target_name)
        if predicted.query_name != truth.query_name:
            raise ValueError(
                f"Prediction {prediction_name!r} and target {target_name!r} must use the same query."
            )
        query = selected_batch.query(predicted.query_name)
        mask = query.mask_array(case_shape=selected_batch.case_shape)
        trailing = (1,) * (predicted.values.ndim - mask.ndim)
        expanded_mask = mask.reshape(mask.shape + trailing)
        predicted_values = jnp.where(expanded_mask, predicted.values, 0.0)
        target_values = jnp.where(expanded_mask, truth.values, 0.0)
        case_values = operator_l2_loss(
            predicted_values,
            target_values,
            query,
            relative=self.relative,
            squared=self.squared,
            reduction="none",
            eps=self.epsilon,
        )
        value = _weighted_case_reduction(case_values, context, self.reduction)
        return jnp.asarray(self.weight, dtype=jnp.asarray(value).dtype) * value

    @property
    def accumulation_kind(self) -> OperatorAccumulationKind:
        return "case_mean" if self.reduction == "mean" else "single_batch"

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "kind": "supervised_l2",
                "name": self.name,
                "weight": self.weight,
                "prediction_field": self.prediction_field,
                "target_field": self.target_field,
                "relative": self.relative,
                "squared": self.squared,
                "reduction": self.reduction,
                "epsilon": self.epsilon,
                "space": self.space,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SupervisedOperatorRolloutLoss(AbstractOperatorLossTerm):
    """Ordered future-state aliases for one supervised recurrent objective."""

    target_fields: tuple[str, ...]
    time_weights: tuple[float, ...]
    name: str = "supervised_rollout_l2"
    weight: float = 1.0
    reduction: Literal["mean"] = "mean"
    accumulation_kind: ClassVar[OperatorAccumulationKind] = "case_mean"

    def __post_init__(self) -> None:
        fields = tuple(str(field) for field in self.target_fields)
        weights = tuple(float(value) for value in self.time_weights)
        if not self.name:
            raise ValueError("Operator rollout loss names must be non-empty.")
        if not fields or any(not field for field in fields):
            raise ValueError("Supervised rollout target aliases must be non-empty.")
        if len(set(fields)) != len(fields):
            raise ValueError("Supervised rollout target aliases must be unique.")
        if len(weights) != len(fields):
            raise ValueError("time_weights must provide one value per target alias.")
        if any(not math.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("Rollout time weights must be finite and nonnegative.")
        if not math.isfinite(float(self.weight)) or float(self.weight) < 0.0:
            raise ValueError(
                "Operator rollout loss weight must be finite and nonnegative."
            )
        if self.reduction != "mean":
            raise ValueError("Rollout reduction must be 'mean'.")
        object.__setattr__(self, "target_fields", fields)
        object.__setattr__(self, "time_weights", weights)
        object.__setattr__(self, "weight", float(self.weight))

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del model, prediction, batch, targets, key, step, training, context
        raise ValueError(
            "SupervisedOperatorRolloutLoss must be evaluated by task-bound "
            "fit_operator with a rollout route and policy."
        )

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "kind": "supervised_operator_rollout",
                "name": self.name,
                "target_fields": self.target_fields,
                "time_weights": self.time_weights,
                "weight": self.weight,
                "reduction": self.reduction,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ResidualOperatorRolloutLoss(AbstractOperatorLossTerm):
    """Recurrently evaluate one existing target-independent operator residual."""

    residual_term: AbstractOperatorLossTerm
    time_weights: tuple[float, ...]
    name: str = "residual_rollout"
    weight: float = 1.0
    reduction: Literal["mean"] = "mean"

    @property
    def accumulation_kind(self) -> OperatorAccumulationKind:
        return self.residual_term.accumulation_kind

    def __post_init__(self) -> None:
        weights = tuple(float(value) for value in self.time_weights)
        if not self.name:
            raise ValueError("Operator rollout loss names must be non-empty.")
        if not isinstance(self.residual_term, AbstractOperatorLossTerm):
            raise TypeError("residual_term must be an AbstractOperatorLossTerm.")
        if isinstance(
            self.residual_term,
            (
                SupervisedOperatorLoss,
                SupervisedOperatorRolloutLoss,
                ResidualOperatorRolloutLoss,
            ),
        ):
            raise TypeError("residual_term must be target-independent and non-recurrent.")
        if not weights:
            raise ValueError("Residual rollout time_weights must be non-empty.")
        if any(not math.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("Rollout time weights must be finite and nonnegative.")
        if not math.isfinite(float(self.weight)) or float(self.weight) < 0.0:
            raise ValueError(
                "Operator rollout loss weight must be finite and nonnegative."
            )
        if self.reduction != "mean":
            raise ValueError("Rollout reduction must be 'mean'.")
        object.__setattr__(self, "time_weights", weights)
        object.__setattr__(self, "weight", float(self.weight))

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del model, prediction, batch, targets, key, step, training, context
        raise ValueError(
            "ResidualOperatorRolloutLoss must be evaluated by task-bound fit_operator with a rollout route and policy."
        )

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "kind": "residual_operator_rollout",
                "name": self.name,
                "residual_term": self.residual_term.fingerprint,
                "time_weights": self.time_weights,
                "weight": self.weight,
                "reduction": self.reduction,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _kernel_alignment_single_case(
    case_section: Array,
    sheaf_op: SheafLaplacianOperator,
    kernel: AbstractPositiveDefiniteKernel,
    epsilon: float,
    /,
) -> Array:
    senders = sheaf_op.senders
    receivers = sheaf_op.receivers
    edge_valid = sheaf_op.edge_valid
    real_dt = case_section.real.dtype
    if senders.shape[0] == 0:
        return jnp.asarray(0.0, dtype=real_dt)
    masked_section = _apply_active_mask(case_section, sheaf_op._active_mask())
    rel_uv = EdgeRelation(
        senders,
        receivers,
        source_size=sheaf_op.num_nodes,
        target_size=sheaf_op.num_nodes,
        valid=edge_valid,
    )
    rel_vu = EdgeRelation(
        receivers,
        senders,
        source_size=sheaf_op.num_nodes,
        target_size=sheaf_op.num_nodes,
        valid=edge_valid,
    )
    x_u = gather_routes(rel_uv, masked_section)
    x_v = gather_routes(rel_vu, masked_section)
    left = sheaf_op.transport.apply_source_restriction(
        x_u, context=sheaf_op.transport_context
    )
    right = sheaf_op.transport.apply_target_restriction(
        x_v, context=sheaf_op.transport_context
    )
    if jnp.issubdtype(left.dtype, jnp.complexfloating) or jnp.issubdtype(
        right.dtype, jnp.complexfloating
    ):
        raise TypeError(
            "SheafAlignmentLoss(mode='kernel') requires real-valued sections and transports."
        )

    def pair_discrepancy(u_vec: Array, v_vec: Array) -> Array:
        k_uv = kernel.pairwise(u_vec, v_vec)
        k_uu = kernel.pairwise(u_vec, u_vec)
        k_vv = kernel.pairwise(v_vec, v_vec)
        eps_arr = jnp.asarray(epsilon, dtype=k_uv.dtype)
        eps_sq = eps_arr * eps_arr
        prod = k_uu * k_vv
        safe_prod = jnp.where(prod > eps_sq, prod, eps_sq)
        denom = jnp.where(prod > eps_sq, jnp.sqrt(safe_prod), eps_arr)
        one = jnp.asarray(1.0, dtype=k_uv.dtype)
        return one - k_uv / denom

    if left.ndim == 2:
        per_edge = jax.vmap(pair_discrepancy)(left, right)
    else:
        left_ec = jnp.swapaxes(left, -2, -1)
        right_ec = jnp.swapaxes(right, -2, -1)
        per_edge = jnp.mean(
            jax.vmap(jax.vmap(pair_discrepancy))(left_ec, right_ec), axis=-1
        )
    zero_w = jnp.asarray(0.0, dtype=per_edge.dtype)
    weights = sheaf_op.edge_weights.astype(per_edge.dtype)
    active_weights = (
        weights if edge_valid is None else jnp.where(edge_valid, weights, zero_w)
    )
    total_weight = jnp.sum(active_weights)
    eps_w = jnp.asarray(epsilon, dtype=per_edge.dtype)
    return jnp.where(
        total_weight > zero_w,
        jnp.sum(active_weights * per_edge) / jnp.maximum(total_weight, eps_w),
        zero_w,
    )


def _mask_sheaf_operator_for_coverage(
    sheaf_op: SheafLaplacianOperator,
    covered: Array | None,
    /,
) -> SheafLaplacianOperator:
    if covered is None:
        return sheaf_op
    endpoints_covered = covered[sheaf_op.senders] & covered[sheaf_op.receivers]
    new_edge_valid = (
        endpoints_covered
        if sheaf_op.edge_valid is None
        else (sheaf_op.edge_valid & endpoints_covered)
    )
    new_node_mask = (
        covered
        if sheaf_op.graph.node_mask is None
        else (sheaf_op.graph.node_mask.astype(jnp.bool_) & covered)
    )
    new_graph = sheaf_op.graph.replace(node_mask=new_node_mask, validate=False)
    return eqx.tree_at(
        lambda op: (op.edge_valid, op.graph),
        sheaf_op,
        (new_edge_valid, new_graph),
        is_leaf=lambda leaf: leaf is None,
    )


def _slice_single_prediction(
    prediction: OperatorPrediction,
    sliced_batch: OperatorBatch,
    index: tuple[int, ...],
    /,
) -> OperatorPrediction:
    fields: dict[str, OperatorFieldBatch] = {}
    queries: dict[str, FunctionSamples] = {}
    for name, field in prediction.fields.items():
        fields[name] = OperatorFieldBatch(
            field.values[index],
            query_name=field.query_name,
            spec=field.spec,
        )
        queries[field.query_name] = sliced_batch.query(field.query_name)
    for query_name in prediction.queries:
        if query_name not in queries:
            queries[query_name] = sliced_batch.query(query_name)
    return OperatorPrediction(
        fields,
        queries,
        case_axes=sliced_batch.case_axes,
        case_shape=sliced_batch.case_shape,
    )


def _extract_prediction_sheaf_section(
    model: Any,
    prediction: OperatorPrediction,
    batch: OperatorBatch,
    /,
) -> tuple[Array, Array | None]:
    if model.flatten_fiber_readout:
        raise ValueError(
            "SheafAlignmentLoss(on_prediction=True) requires non-flattened fiber outputs."
        )
    if model.out_raw_fiber_dim != model.raw_fiber_dim:
        raise ValueError(
            "SheafAlignmentLoss(on_prediction=True) requires matching input and "
            "output raw fiber dimensions unless fiber_codec decodes into the "
            "input fiber space."
        )
    if len(prediction.fields) != 1:
        raise ValueError(
            "SheafAlignmentLoss(on_prediction=True) requires a single prediction field."
        )
    pred_field = prediction.field(next(iter(prediction.fields)))
    query = batch.query(pred_field.query_name)
    unpacked, raw_d, _ = model._unpack_section_values(
        jnp.asarray(pred_field.values),
        batch.case_shape,
        query.sample_shape,
        model.out_channels,
        model.out_raw_fiber_dim,
    )
    query_mask = query.mask_array(case_shape=batch.case_shape)
    masked = jnp.where(
        query_mask[..., None, None], unpacked, jnp.zeros((), dtype=unpacked.dtype)
    )
    case_count = math.prod(batch.case_shape) if batch.case_shape else 1
    if query.topology is not None:
        scattered = jnp.asarray(
            scatter_operator_graph_entities(query, masked, case_shape=batch.case_shape)
        )
        num_nodes = scattered.shape[0] // case_count
        node_pred = scattered.reshape(
            (*batch.case_shape, num_nodes, raw_d, model.out_channels)
        )
        covered_flat = jnp.asarray(
            scatter_operator_graph_entities(
                query,
                query_mask,
                case_shape=batch.case_shape,
            ),
            dtype=jnp.bool_,
        )
        covered: Array | None = covered_flat.reshape((case_count, num_nodes))
    else:
        node_pred = masked
        covered = (
            query_mask.reshape((case_count, node_pred.shape[-3]))
            if query.mask is not None
            else None
        )
    encoded, _ = model.fiber_codec.encode(node_pred)
    return encoded, covered


def _extract_sheaf_alignment_section(
    model: Any,
    prediction: OperatorPrediction,
    batch: OperatorBatch,
    *,
    on_prediction: bool,
    channel_index: int | None,
) -> tuple[Array, Array | None]:
    if not on_prediction:
        raw_section, _ = model._source_node_sections(batch)
        encoded, _ = model.fiber_codec.encode(raw_section)
        covered: Array | None = None
    else:
        encoded, covered = _extract_prediction_sheaf_section(model, prediction, batch)

    case_count = math.prod(batch.case_shape) if batch.case_shape else 1
    section = encoded.reshape((case_count, *encoded.shape[-3:]))
    if channel_index is not None:
        if channel_index >= section.shape[-1]:
            raise ValueError(
                f"channel_index ({channel_index}) out of bounds for "
                f"{section.shape[-1]} channels."
            )
        return section[..., channel_index], covered
    return section, covered


def _evaluate_sheaf_alignment_group(
    model: Any,
    prediction: OperatorPrediction,
    batch: OperatorBatch,
    *,
    mode: SheafAlignmentMode,
    kernel: AbstractPositiveDefiniteKernel | None,
    channel_index: int | None,
    on_prediction: bool,
    layer_index: int,
    epsilon: float,
) -> Array:
    sheaf_op = model.transport_operator(batch, layer_index=layer_index)
    section, covered = _extract_sheaf_alignment_section(
        model,
        prediction,
        batch,
        on_prediction=on_prediction,
        channel_index=channel_index,
    )

    def eval_case(case_sec: Array, case_cov: Array | None) -> Array:
        op = _mask_sheaf_operator_for_coverage(sheaf_op, case_cov)
        match mode:
            case "dirichlet":
                return op.energy(case_sec)
            case "kernel":
                if not isinstance(kernel, AbstractPositiveDefiniteKernel):
                    raise TypeError(
                        "SheafAlignmentLoss(mode='kernel') requires an AbstractPositiveDefiniteKernel."
                    )
                return _kernel_alignment_single_case(case_sec, op, kernel, epsilon)
            case _:
                assert_never(mode)

    if covered is None:
        return jax.vmap(lambda sec: eval_case(sec, None))(section)
    return jax.vmap(eval_case)(section, covered)


def _validate_sheaf_alignment_kernel(
    mode: SheafAlignmentMode,
    kernel: AbstractPositiveDefiniteKernel | None,
    /,
) -> None:
    if mode == "kernel":
        if not isinstance(kernel, AbstractPositiveDefiniteKernel):
            raise TypeError(
                "SheafAlignmentLoss(mode='kernel') requires an AbstractPositiveDefiniteKernel."
            )
    elif kernel is not None:
        raise ValueError(
            "kernel may only be specified when SheafAlignmentLoss mode='kernel'."
        )


def _kernel_static_metadata(value: Any, /) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_kernel_static_metadata(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(k): _kernel_static_metadata(v)
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, StrictModule) or (
        is_dataclass(value) and not isinstance(value, type)
    ):
        cls = type(value)
        return {
            "__type__": f"{cls.__module__}.{cls.__qualname__}",
            "fields": {
                name: _kernel_static_metadata(field_value)
                for name, field_value in sorted(value.__dict__.items())
            },
        }
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return repr(value)


def _kernel_fingerprint_payload(
    kernel: AbstractPositiveDefiniteKernel | None,
    /,
) -> dict[str, Any] | None:
    if kernel is None:
        return None
    _, static_tree = eqx.partition(kernel, eqx.is_array)
    return {
        "kernel_id": kernel.kernel_id,
        "arrays": array_tree_fingerprint(kernel),
        "static": _kernel_static_metadata(static_tree),
    }


@dataclass(frozen=True)
class SheafAlignmentLoss(AbstractOperatorLossTerm):
    """Sheaf Dirichlet or kernel transport-alignment objective for Hilbert bundles."""

    name: str = "sheaf_alignment"
    weight: float = 1.0
    mode: SheafAlignmentMode = "dirichlet"
    kernel: AbstractPositiveDefiniteKernel | None = None
    channel_index: int | None = None
    space: SheafAlignmentSpace = "execution"
    on_prediction: bool = False
    layer_index: int = 0
    epsilon: float = 1e-12
    accumulation_kind: ClassVar[OperatorAccumulationKind] = "case_mean"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Sheaf alignment loss name must be non-empty.")
        parsed_weight = finite_real_scalar(self.weight, "weight")
        if parsed_weight < 0.0:
            raise ValueError("Sheaf alignment loss weight must be nonnegative.")
        parsed_mode = parse(self.mode, SheafAlignmentMode, "mode")
        _validate_sheaf_alignment_kernel(parsed_mode, self.kernel)
        if self.channel_index is not None:
            nonnegative_integer(self.channel_index, "channel_index")
        parsed_space = parse(self.space, SheafAlignmentSpace, "space")
        if not isinstance(self.on_prediction, bool):
            raise TypeError("on_prediction must be a bool.")
        parsed_layer = nonnegative_integer(self.layer_index, "layer_index")
        parsed_epsilon = finite_real_scalar(self.epsilon, "epsilon")
        if parsed_epsilon <= 0.0:
            raise ValueError("epsilon must be finite and strictly positive.")
        object.__setattr__(self, "mode", parsed_mode)
        object.__setattr__(self, "space", parsed_space)
        object.__setattr__(self, "weight", parsed_weight)
        object.__setattr__(self, "layer_index", parsed_layer)
        object.__setattr__(self, "epsilon", parsed_epsilon)

    def __call__(
        self,
        model: Any,
        prediction: OperatorPrediction,
        batch: OperatorBatch,
        targets: OperatorTargetBatch,
        /,
        *,
        key: PRNGKey,
        step: Array,
        training: bool,
        context: OperatorLossContext,
    ) -> Array:
        del prediction, batch, targets, key, step, training
        from ..architectures.geometric._hilbert_bundle import (
            _slice_single_case,
            HilbertBundleOperator,
        )

        if not isinstance(model, HilbertBundleOperator):
            raise TypeError("SheafAlignmentLoss requires a HilbertBundleOperator model.")
        selected_prediction, selected_batch, _ = context.view(self.space)
        source = model._source(selected_batch)
        if model._has_per_case_geometry(source, selected_batch.case_shape):
            per_case: list[Array] = []
            for index in np.ndindex(selected_batch.case_shape):
                sliced_batch = _slice_single_case(selected_batch, index)
                sliced_pred = _slice_single_prediction(
                    selected_prediction, sliced_batch, index
                )
                case_val = _evaluate_sheaf_alignment_group(
                    model,
                    sliced_pred,
                    sliced_batch,
                    mode=self.mode,
                    kernel=self.kernel,
                    channel_index=self.channel_index,
                    on_prediction=self.on_prediction,
                    layer_index=self.layer_index,
                    epsilon=self.epsilon,
                )
                per_case.append(case_val[0])
            case_values = jnp.stack(per_case, axis=0)
        else:
            case_values = _evaluate_sheaf_alignment_group(
                model,
                selected_prediction,
                selected_batch,
                mode=self.mode,
                kernel=self.kernel,
                channel_index=self.channel_index,
                on_prediction=self.on_prediction,
                layer_index=self.layer_index,
                epsilon=self.epsilon,
            )
        value = _weighted_case_reduction(case_values, context, "mean")
        return jnp.asarray(self.weight, dtype=value.dtype) * value

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(
            {
                "kind": "sheaf_alignment",
                "name": self.name,
                "weight": self.weight,
                "mode": self.mode,
                "kernel": _kernel_fingerprint_payload(self.kernel),
                "channel_index": self.channel_index,
                "space": self.space,
                "on_prediction": self.on_prediction,
                "layer_index": self.layer_index,
                "epsilon": self.epsilon,
            }
        )


def _weighted_case_reduction(
    values: Array,
    context: OperatorLossContext,
    reduction: Literal["mean", "sum"],
    /,
) -> Array:
    array = jnp.asarray(values)
    measure = _operator_case_measure(context, dtype=array.real.dtype)
    flat_values = array.reshape((-1,))
    if flat_values.shape != measure.normalized_weights.shape:
        raise ValueError(
            "Per-case loss values must align with the operator case measure."
        )
    normalized_value = ein.contract(
        "i,i->",
        measure.normalized_weights,
        flat_values,
    )
    normalized_value = jnp.where(
        measure.valid,
        normalized_value,
        jnp.zeros_like(normalized_value),
    )
    if reduction == "mean":
        return normalized_value
    if reduction != "sum":
        raise ValueError("Case reduction must be 'mean' or 'sum'.")
    return jnp.where(
        measure.valid,
        jnp.exp(measure.log_support) * normalized_value,
        jnp.zeros_like(normalized_value),
    )


__all__ = [
    "AbstractOperatorLossTerm",
    "CochainResidualInput",
    "CochainResidualLoss",
    "OperatorLossContext",
    "OperatorAccumulationKind",
    "OperatorLossTerm",
    "ResidualOperatorRolloutLoss",
    "SheafAlignmentLoss",
    "SheafAlignmentMode",
    "SheafAlignmentSpace",
    "SupervisedOperatorLoss",
    "SupervisedOperatorRolloutLoss",
]
