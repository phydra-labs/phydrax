#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import Any, assert_never, Literal, TypeAlias

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

import phydrax.axes as cx
from phydrax.domain import ConcatenatedModelEvaluator, Domain, DomainFunction

from .._doc import DOC_KEY0
from .._term import AbstractScalarTerm
from ..nn._loss import ModelWithLoss
from ..nn.operator.adapters import prepare_operator_context
from ..nn.operator.data import FunctionSamples, OperatorBatch
from ..nn.operator.metrics import (
    operator_h1_loss,
    operator_l2_loss,
    operator_spectral_loss,
)
from ..nn.operator.protocols import OperatorModel
from ..typing import parse, PRNGKey
from ._residual import (
    _checked_quadratic_coefficient,
    _QuadraticResidualData,
    _squared_frobenius_field,
)


OperatorLoss: TypeAlias = Literal["l2", "h1", "spectral"]


def _operator_callable(function: DomainFunction, /) -> Callable[..., Any]:
    if not isinstance(function.func, ConcatenatedModelEvaluator):
        raise TypeError(
            "Operator constraints require a DomainFunction created with Domain.Model(...)."
        )
    model = function.func.raw_model
    if isinstance(model, ModelWithLoss):
        if not isinstance(model.model, OperatorModel):
            raise TypeError("Wrapped model is not a PhydraX neural operator.")
        return model
    if not isinstance(model, OperatorModel):
        raise TypeError("DomainFunction model is not a PhydraX neural operator.")
    return model


def _metric(
    kind: OperatorLoss,
    prediction: Array,
    target: Array,
    batch: OperatorBatch,
    /,
    *,
    relative: bool,
    squared: bool,
) -> Array:
    match kind:
        case "l2":
            return operator_l2_loss(
                prediction,
                target,
                batch.require_single_query(),
                relative=relative,
                squared=squared,
            )
        case "h1":
            return operator_h1_loss(
                prediction,
                target,
                batch.require_single_query(),
                relative=relative,
                squared=squared,
            )
        case "spectral":
            return operator_spectral_loss(
                prediction,
                target,
                batch.require_single_query(),
                relative=relative,
                squared=squared,
            )
        case _:
            assert_never(kind)


def _residual_sample_layout(
    values: Array,
    query: FunctionSamples,
    /,
) -> tuple[int, bool]:
    shape = tuple(query.sample_shape)
    if not shape:
        raise ValueError("Operator metrics require a non-empty query sample shape.")
    values_shape = tuple(values.shape)
    rank = len(shape)
    if values.ndim >= rank and values_shape[-rank:] == shape:
        return values.ndim - rank, False
    if values.ndim > rank and values_shape[-rank - 1 : -1] == shape:
        return values.ndim - rank - 1, True
    raise ValueError(
        "Operator values must contain the query sample shape at the trailing axes, "
        "optionally followed by one channel axis; "
        f"got values shape {values.shape} and query shape {shape}."
    )


def _named_batch_dims(
    batch: OperatorBatch,
    case_ndim: int,
    /,
) -> tuple[str, ...]:
    query = batch.require_single_query()
    if len(batch.case_axes) == case_ndim:
        case_dims = list(batch.case_axes)
    else:
        case_dims = [f"case_{index}" for index in range(case_ndim)]
    used = set(case_dims)
    sample_dims: list[str] = []
    if query.axes:
        raw_sample_dims = tuple(axis.name for axis in query.axes)
    else:
        raw_sample_dims = tuple(
            "point" if index == 0 else f"point_{index}"
            for index in range(len(query.sample_shape))
        )
    for index, name in enumerate(raw_sample_dims):
        candidate = name
        if candidate in used:
            candidate = f"sample_{index}_{name}"
            while candidate in used:
                candidate = f"_{candidate}"
        used.add(candidate)
        sample_dims.append(candidate)
    return tuple(case_dims + sample_dims)


def _batch_quadratic_residual_entry(
    residual: Array,
    batch: OperatorBatch,
    weight: Array,
    batch_count: int,
    /,
) -> tuple[cx.AxisArray, cx.AxisArray, Array]:
    query = batch.require_single_query()
    residual_array = jnp.asarray(residual)
    sample_start, has_channels = _residual_sample_layout(residual_array, query)
    case_shape = tuple(residual_array.shape[:sample_start])
    case_count = prod(case_shape) if case_shape else 1
    named_dims = _named_batch_dims(batch, sample_start)
    residual_dims: tuple[str | None, ...] = (
        named_dims + (None,) if has_channels else named_dims
    )
    weights = jnp.asarray(query.weights(case_shape=case_shape), dtype=jnp.float64)
    scale = jnp.asarray(weight, dtype=jnp.float64) / float(batch_count * case_count)
    residual_field = cx.AxisArray(residual_array, dims=residual_dims)
    coefficient = _checked_quadratic_coefficient(
        cx.AxisArray(scale * weights, dims=named_dims)
    )
    weighted = coefficient * _squared_frobenius_field(residual_field)
    contribution = jnp.sum(jnp.asarray(weighted.data, dtype=jnp.float64))
    return residual_field, coefficient, contribution


def _require_quadratic_l2(
    term_name: str,
    loss_kind: OperatorLoss,
    squared: bool,
    relative: bool,
    /,
) -> None:
    if loss_kind != "l2":
        raise ValueError(
            f"{term_name} quadratic residual extraction requires loss='l2'; got {loss_kind!r}."
        )
    if not squared:
        raise ValueError(
            f"{term_name} quadratic residual extraction requires squared=True."
        )
    if relative:
        raise ValueError(
            f"{term_name} quadratic residual extraction is unsupported when relative=True."
        )


def _batches_tuple(
    batches: OperatorBatch | Sequence[OperatorBatch],
    /,
) -> tuple[OperatorBatch, ...]:
    if isinstance(batches, OperatorBatch):
        return (batches,)
    result = tuple(batches)
    if not result or any(not isinstance(batch, OperatorBatch) for batch in result):
        raise TypeError("batches must contain at least one OperatorBatch.")
    return result


class OperatorDatasetTerm(AbstractScalarTerm):
    """Supervised neural-operator data loss over one or more discretizations.

    By default (``loss="l2"``, ``relative=True``, ``squared=True``), ``loss()``
    computes the squared relative L2 objective for smooth optimization (and
    similarly supports ``squared=True/False`` for ``"h1"`` and ``"spectral"``
    losses), whereas ``data_metrics()`` reports unsquared absolute and relative
    L2 norms.
    """

    batches: tuple[OperatorBatch, ...]
    targets: tuple[Array, ...]
    fields: tuple[str, ...]
    loss_kind: OperatorLoss
    relative: bool
    squared: bool
    weight: Array
    label: str | None

    def __init__(
        self,
        function: str,
        batches: OperatorBatch | Sequence[OperatorBatch],
        targets: Any,
        /,
        *,
        loss: OperatorLoss = "l2",
        relative: bool = True,
        squared: bool = True,
        weight: Any = 1.0,
        label: str | None = None,
    ) -> None:
        self.batches = _batches_tuple(batches)
        if len(self.batches) == 1:
            target_values = (jnp.asarray(targets),)
        else:
            if not isinstance(targets, Sequence):
                raise TypeError("Multiple operator batches require a target sequence.")
            target_values = tuple(jnp.asarray(target) for target in targets)
        if len(target_values) != len(self.batches):
            raise ValueError("targets and batches must have the same length.")
        self.targets = target_values
        self.fields = (str(function),)
        self.relative = bool(relative)
        self.squared = bool(squared)
        self.weight = jnp.asarray(weight, dtype=jnp.float64)
        self.label = None if label is None else str(label)
        self.loss_kind = parse(loss, OperatorLoss, "loss")

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> Array:
        del iter_, kwargs
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for batch, target, batch_key in zip(
            self.batches, self.targets, keys, strict=True
        ):
            prediction = model(batch, key=batch_key)
            total = total + _metric(
                self.loss_kind,
                prediction,
                target,
                batch,
                relative=self.relative,
                squared=self.squared,
            )
        return self.weight * total / float(len(self.batches))

    def _quadratic_residual_data(
        self,
        functions: Mapping[str, DomainFunction],
        residual_override: Any = None,
        *,
        key: PRNGKey = DOC_KEY0,
        realization: Any = None,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> _QuadraticResidualData:
        del realization, iter_, kwargs
        _require_quadratic_l2(
            "OperatorDatasetTerm",
            self.loss_kind,
            self.squared,
            self.relative,
        )
        if residual_override is not None:
            raise ValueError("residual_override is not supported on OperatorDatasetTerm.")
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        residuals: list[cx.AxisArray] = []
        coefficients: list[cx.AxisArray] = []
        total = jnp.asarray(0.0, dtype=jnp.float64)
        batch_count = len(self.batches)
        for batch, target, batch_key in zip(
            self.batches, self.targets, keys, strict=True
        ):
            prediction = jnp.asarray(model(batch, key=batch_key))
            if prediction.shape != target.shape:
                raise ValueError(
                    "Prediction and target shapes must match; "
                    f"got {prediction.shape} and {target.shape}."
                )
            residual_field, coefficient, contribution = _batch_quadratic_residual_entry(
                prediction - target,
                batch,
                self.weight,
                batch_count,
            )
            residuals.append(residual_field)
            coefficients.append(coefficient)
            total = total + contribution
        return _QuadraticResidualData(
            tuple(residuals),
            tuple(coefficients),
            total,
        )

    def data_metrics(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Array]:
        del iter_, kwargs
        model = _operator_callable(functions[self.fields[0]])
        keys = jr.split(key, len(self.batches))
        absolute = jnp.asarray(0.0, dtype=jnp.float64)
        relative = jnp.asarray(0.0, dtype=jnp.float64)
        for batch, target, batch_key in zip(
            self.batches, self.targets, keys, strict=True
        ):
            prediction = model(batch, key=batch_key)
            absolute = absolute + operator_l2_loss(
                prediction, target, batch.require_single_query(), relative=False
            )
            relative = relative + operator_l2_loss(
                prediction, target, batch.require_single_query(), relative=True
            )
        count = float(len(self.batches))
        return {
            "operator_l2": absolute / count,
            "operator_relative_l2": relative / count,
        }


class PhysicsInformedOperatorTerm(AbstractScalarTerm):
    """PINO-style residual loss, optionally evaluated on different resolutions."""

    batches: tuple[OperatorBatch, ...]
    residual_fn: Callable[[Array, OperatorBatch], Array]
    fields: tuple[str, ...]
    loss_kind: OperatorLoss
    squared: bool
    weight: Array
    label: str | None

    def __init__(
        self,
        function: str,
        batches: OperatorBatch | Sequence[OperatorBatch],
        residual_fn: Callable[[Array, OperatorBatch], Array],
        /,
        *,
        loss: OperatorLoss = "l2",
        squared: bool = True,
        weight: Any = 1.0,
        label: str | None = None,
    ) -> None:
        self.batches = _batches_tuple(batches)
        if not callable(residual_fn):
            raise TypeError("residual_fn must be callable.")
        self.residual_fn = residual_fn
        self.fields = (str(function),)
        self.squared = bool(squared)
        self.weight = jnp.asarray(weight, dtype=jnp.float64)
        self.label = None if label is None else str(label)
        self.loss_kind = parse(loss, OperatorLoss, "loss")

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> Array:
        del iter_, kwargs
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for batch, batch_key in zip(self.batches, keys, strict=True):
            prediction = jnp.asarray(model(batch, key=batch_key))
            residual = jnp.asarray(self.residual_fn(prediction, batch))
            total = total + _metric(
                self.loss_kind,
                residual,
                jnp.zeros_like(residual),
                batch,
                relative=False,
                squared=self.squared,
            )
        return self.weight * total / float(len(self.batches))

    def _quadratic_residual_data(
        self,
        functions: Mapping[str, DomainFunction],
        residual_override: Any = None,
        *,
        key: PRNGKey = DOC_KEY0,
        realization: Any = None,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> _QuadraticResidualData:
        del realization, iter_, kwargs
        _require_quadratic_l2(
            "PhysicsInformedOperatorTerm",
            self.loss_kind,
            self.squared,
            False,
        )
        if residual_override is not None:
            raise ValueError(
                "residual_override is not supported on PhysicsInformedOperatorTerm."
            )
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        residuals: list[cx.AxisArray] = []
        coefficients: list[cx.AxisArray] = []
        total = jnp.asarray(0.0, dtype=jnp.float64)
        batch_count = len(self.batches)
        for batch, batch_key in zip(self.batches, keys, strict=True):
            prediction = jnp.asarray(model(batch, key=batch_key))
            residual = jnp.asarray(self.residual_fn(prediction, batch))
            residual_field, coefficient, contribution = _batch_quadratic_residual_entry(
                residual,
                batch,
                self.weight,
                batch_count,
            )
            residuals.append(residual_field)
            coefficients.append(coefficient)
            total = total + contribution
        return _QuadraticResidualData(
            tuple(residuals),
            tuple(coefficients),
            total,
        )


class DifferentialPhysicsInformedOperatorTerm(AbstractScalarTerm):
    """PINO residual loss composed from native PhydraX function operators."""

    batches: tuple[OperatorBatch, ...]
    domain: Domain
    coordinate_label: str
    residual_operator: Callable[[DomainFunction], DomainFunction]
    fields: tuple[str, ...]
    loss_kind: OperatorLoss
    squared: bool
    weight: Array
    label: str | None

    def __init__(
        self,
        function: str,
        batches: OperatorBatch | Sequence[OperatorBatch],
        domain: Domain,
        coordinate_label: str,
        residual_operator: Callable[[DomainFunction], DomainFunction],
        /,
        *,
        loss: OperatorLoss = "l2",
        squared: bool = True,
        weight: Any = 1.0,
        label: str | None = None,
    ) -> None:
        self.batches = _batches_tuple(batches)
        self.domain = domain
        self.coordinate_label = str(coordinate_label)
        if self.coordinate_label not in domain.labels:
            raise KeyError(f"Domain has no coordinate label {self.coordinate_label!r}.")
        if not callable(residual_operator):
            raise TypeError("residual_operator must be callable.")
        self.residual_operator = residual_operator
        self.fields = (str(function),)
        self.squared = bool(squared)
        self.weight = jnp.asarray(weight, dtype=jnp.float64)
        self.label = None if label is None else str(label)
        self.loss_kind = parse(loss, OperatorLoss, "loss")
        for batch in self.batches:
            if batch.require_single_query().geometry_case_shape:
                raise ValueError(
                    "Native differential PINO currently requires shared query geometry."
                )

    def _evaluate_batch_residual(
        self,
        model: Callable[..., Any],
        batch: OperatorBatch,
        batch_key: PRNGKey,
        residual_override: DomainFunction | None = None,
        /,
    ) -> Array:
        if residual_override is None:
            context = prepare_operator_context(model, batch, key=batch_key)
            prediction = context.domain_function(
                self.domain,
                self.coordinate_label,
            )
            residual = self.residual_operator(prediction)
            if not isinstance(residual, DomainFunction):
                raise TypeError("residual_operator must return a DomainFunction.")
        else:
            if not isinstance(residual_override, DomainFunction):
                raise TypeError("residual_override must be a DomainFunction or None.")
            residual = residual_override
        query = batch.require_single_query()
        coordinates = query.coordinates_array(flatten=True)
        flat_residual = jax.vmap(lambda point: residual.func(point, key=batch_key))(
            coordinates
        )
        values = jnp.moveaxis(flat_residual, 0, len(batch.case_shape))
        trailing_shape = tuple(values.shape[len(batch.case_shape) + 1 :])
        return values.reshape(batch.case_shape + query.sample_shape + trailing_shape)

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: PRNGKey = DOC_KEY0,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> Array:
        del iter_, kwargs
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for batch, batch_key in zip(self.batches, keys, strict=True):
            values = self._evaluate_batch_residual(model, batch, batch_key)
            total = total + _metric(
                self.loss_kind,
                values,
                jnp.zeros_like(values),
                batch,
                relative=False,
                squared=self.squared,
            )
        return self.weight * total / float(len(self.batches))

    def _quadratic_residual_data(
        self,
        functions: Mapping[str, DomainFunction],
        residual_override: DomainFunction | None = None,
        *,
        key: PRNGKey = DOC_KEY0,
        realization: Any = None,
        iter_: int | Array | None = None,
        **kwargs: Any,
    ) -> _QuadraticResidualData:
        del realization, iter_, kwargs
        _require_quadratic_l2(
            "DifferentialPhysicsInformedOperatorTerm",
            self.loss_kind,
            self.squared,
            False,
        )
        if residual_override is not None and len(self.batches) != 1:
            raise ValueError(
                "residual_override on DifferentialPhysicsInformedOperatorTerm "
                f"requires a single batch; got {len(self.batches)} batches."
            )
        function_name = self.fields[0]
        if function_name not in functions:
            raise KeyError(f"Missing operator function {function_name!r}.")
        model = _operator_callable(functions[function_name])
        keys = jr.split(key, len(self.batches))
        residuals: list[cx.AxisArray] = []
        coefficients: list[cx.AxisArray] = []
        total = jnp.asarray(0.0, dtype=jnp.float64)
        batch_count = len(self.batches)
        for batch, batch_key in zip(self.batches, keys, strict=True):
            values = self._evaluate_batch_residual(
                model,
                batch,
                batch_key,
                residual_override,
            )
            residual_field, coefficient, contribution = _batch_quadratic_residual_entry(
                values,
                batch,
                self.weight,
                batch_count,
            )
            residuals.append(residual_field)
            coefficients.append(coefficient)
            total = total + contribution
        return _QuadraticResidualData(
            tuple(residuals),
            tuple(coefficients),
            total,
        )


def operator_term_suite(
    *terms: (
        OperatorDatasetTerm
        | PhysicsInformedOperatorTerm
        | DifferentialPhysicsInformedOperatorTerm
    ),
) -> tuple[
    OperatorDatasetTerm
    | PhysicsInformedOperatorTerm
    | DifferentialPhysicsInformedOperatorTerm,
    ...,
]:
    """Validate and group data and physics terms for one operator function."""
    if not terms:
        raise ValueError("operator_term_suite requires at least one term.")
    function_name = terms[0].fields
    if any(term.fields != function_name for term in terms):
        raise ValueError("All operator terms in a suite must target one function.")
    return tuple(terms)


__all__ = [
    "DifferentialPhysicsInformedOperatorTerm",
    "OperatorDatasetTerm",
    "PhysicsInformedOperatorTerm",
    "operator_term_suite",
]
