#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import Array

import phydrax.axes as cx
from phydrax.typing import PyTree

from .._doc import DOC_KEY0
from .._model import ModelBinding
from .._strict import StrictModule
from ..typing import PRNGKey
from ._derivative import (
    DerivativeBackend,
    DerivativeBasis,
    DerivativeMode,
    DerivativeRule,
    DerivativeRuleProvider,
)
from ._structure import GridBatch, PointBatch


if TYPE_CHECKING:
    from ..operators.differential._requests import DerivativeStep
    from ._function import DomainFunction


@dataclass(frozen=True, slots=True)
class FunctionBinding:
    """Explicit runtime-context contract for a pointwise domain function."""

    pass_key: bool = False
    pass_iter: bool = False

    def call(
        self,
        function: Callable[..., Any],
        args: tuple[Any, ...],
        /,
        *,
        key: PRNGKey | None,
        iter_: Any,
        kwargs: Mapping[str, Any],
    ) -> Any:
        call_kwargs = kwargs
        if (self.pass_key and key is not None) or (self.pass_iter and iter_ is not None):
            call_kwargs = dict(kwargs)
            if self.pass_key and key is not None:
                call_kwargs["key"] = key
            if self.pass_iter and iter_ is not None:
                call_kwargs["iter_"] = iter_
        return function(*args, **call_kwargs)


class PointwiseEvaluator(StrictModule):
    """Typed adapter for a callable evaluated over domain coordinate points."""

    function: Callable[..., Any]
    binding: FunctionBinding

    def __init__(
        self,
        function: Callable[..., Any],
        /,
        *,
        binding: FunctionBinding | None = None,
    ) -> None:
        if not callable(function):
            raise TypeError("PointwiseEvaluator.function must be callable.")
        if binding is not None and not isinstance(binding, FunctionBinding):
            raise TypeError("PointwiseEvaluator.binding must be a FunctionBinding.")
        self.function = function
        self.binding = FunctionBinding() if binding is None else binding

    def __call__(
        self,
        *args: Any,
        key: PRNGKey | None = None,
        iter_: Any = None,
        **kwargs: Any,
    ) -> Any:
        coordinate_positions = tuple(
            index for index, arg in enumerate(args) if isinstance(arg, tuple)
        )
        if not coordinate_positions:
            return self.binding.call(
                self.function,
                args,
                key=key,
                iter_=iter_,
                kwargs=kwargs,
            )

        coordinate_values = tuple(
            jnp.asarray(coordinate).reshape((-1,))
            for index in coordinate_positions
            for coordinate in args[index]
        )
        if not coordinate_values:
            return self.binding.call(
                self.function,
                args,
                key=key,
                iter_=iter_,
                kwargs=kwargs,
            )

        def call_point(*values: Any) -> Any:
            point_args = list(args)
            offset = 0
            for index in coordinate_positions:
                count = len(args[index])
                point_args[index] = jnp.stack(values[offset : offset + count])
                offset += count
            return self.binding.call(
                self.function,
                tuple(point_args),
                key=key,
                iter_=iter_,
                kwargs=kwargs,
            )

        mapped = call_point
        for position in reversed(range(len(coordinate_values))):
            in_axes = tuple(
                0 if index == position else None
                for index in range(len(coordinate_values))
            )
            mapped = jax.vmap(mapped, in_axes=in_axes, out_axes=0)
        return mapped(*coordinate_values)

    def derivative_rule_for(self, function: DomainFunction, /) -> DerivativeRule | None:
        """Derive from the current wrapped callable, without storing its rule."""
        from ._function import DomainFunction

        provider = self.function
        if isinstance(provider, DerivativeRuleProvider):
            source = DomainFunction(
                domain=function.domain,
                deps=function.deps,
                func=provider,
                metadata=function.metadata,
            )
            rule = provider.derivative_rule_for(source)
            return None if rule is None else _PointwiseDerivativeRule(rule)
        return None


def _pointwise_derivative(function: DomainFunction | None, /) -> DomainFunction | None:
    if function is None:
        return None
    if isinstance(function.func, (PointwiseEvaluator, BatchEvaluator)):
        return function
    from ._function import DomainFunction

    return DomainFunction(
        domain=function.domain,
        deps=function.deps,
        func=PointwiseEvaluator(function.func, binding=FunctionBinding(pass_key=True)),
        metadata=function.metadata,
        derivative_rule=function.explicit_derivative_rule,
    )


@dataclass(frozen=True, slots=True)
class _PointwiseDerivativeRule(DerivativeRule):
    """Adapt owned point derivatives back to the bound coordinate call contract."""

    rule: DerivativeRule

    def derive(
        self,
        *,
        var: str,
        axis: int | None,
        order: int,
        mode: DerivativeMode,
        backend: DerivativeBackend,
        basis: DerivativeBasis,
        periodic: bool,
    ) -> DomainFunction | None:
        return _pointwise_derivative(
            self.rule.derive(
                var=var,
                axis=axis,
                order=order,
                mode=mode,
                backend=backend,
                basis=basis,
                periodic=periodic,
            )
        )

    def derive_laplacian(
        self,
        *,
        var: str,
        mode: DerivativeMode,
        backend: DerivativeBackend,
        basis: DerivativeBasis,
        periodic: bool,
    ) -> DomainFunction | None:
        return _pointwise_derivative(
            self.rule.derive_laplacian(
                var=var,
                mode=mode,
                backend=backend,
                basis=basis,
                periodic=periodic,
            )
        )

    def derive_path(
        self,
        steps: tuple[DerivativeStep, ...],
        /,
        *,
        mode: DerivativeMode,
        basis: DerivativeBasis,
        periodic: bool,
    ) -> DomainFunction | None:
        return _pointwise_derivative(
            self.rule.derive_path(steps, mode=mode, basis=basis, periodic=periodic)
        )


class BatchEvaluator(abc.ABC):
    """Callable protocol for evaluators that consume a structured domain batch."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise TypeError(
            "This evaluator requires structured batch evaluation via __call_batch__."
        )

    @abc.abstractmethod
    def __call_batch__(
        self,
        batch: Any,
        /,
        *,
        key: PRNGKey | None = DOC_KEY0,
        **kwargs: Any,
    ) -> cx.AxisArray:
        raise NotImplementedError


class AxisBatchEvaluator(abc.ABC):
    """Protocol for models that evaluate a complete named-axis batch directly."""

    @abc.abstractmethod
    def __call_axis_batch__(
        self,
        batch: Any,
        deps: tuple[str, ...],
        /,
        *,
        key: PRNGKey | None = DOC_KEY0,
        **kwargs: Any,
    ) -> cx.AxisArray:
        raise NotImplementedError


def resolve_batch_evaluator(evaluator: Callable[..., Any], /) -> BatchEvaluator | None:
    """Return an evaluator that explicitly implements the batch protocol."""
    return evaluator if isinstance(evaluator, BatchEvaluator) else None


def _first_field_leaf(tree: PyTree[Any]) -> cx.AxisArray:
    leaves = jax.tree_util.tree_leaves(
        tree, is_leaf=lambda x: isinstance(x, cx.AxisArray)
    )
    for leaf in leaves:
        if isinstance(leaf, cx.AxisArray):
            return leaf
    raise ValueError("Expected at least one phydrax.axes.AxisArray leaf.")


def _unwrap_fields_to_data(tree: PyTree[Any]) -> PyTree[Any]:
    return jax.tree_util.tree_map(
        lambda x: x.data if isinstance(x, cx.AxisArray) else x,
        tree,
        is_leaf=lambda x: isinstance(x, cx.AxisArray),
    )


def _axis_size(points: Mapping[str, PyTree[Any]], axis: str, /) -> int:
    leaves = jax.tree_util.tree_leaves(
        points, is_leaf=lambda x: isinstance(x, cx.AxisArray)
    )
    for leaf in leaves:
        if isinstance(leaf, cx.AxisArray) and axis in leaf.named_shape:
            return int(leaf.named_shape[axis])
    raise ValueError(f"Cannot infer size for axis {axis!r} from points.")


def _reorder_named_axes(field: cx.AxisArray, axis_order: tuple[str, ...]) -> cx.AxisArray:
    dims = field.dims
    if not dims:
        return field
    named_dims = [dim for dim in dims if dim is not None]
    if not named_dims:
        return field
    target_named = [dim for dim in axis_order if dim in named_dims]
    target_named.extend(dim for dim in named_dims if dim not in axis_order)
    index_by_dim = {dim: i for i, dim in enumerate(dims) if dim is not None}
    permutation = [index_by_dim[dim] for dim in target_named]
    permutation.extend(i for i, dim in enumerate(dims) if dim is None)
    if permutation == list(range(len(dims))):
        return field
    return cx.AxisArray(
        jnp.transpose(jnp.asarray(field.data), permutation),
        dims=tuple(dims[i] for i in permutation),
    )


def _singleton_axis_for_label(structure: Any, label: str, /) -> str | None:
    axis_names = structure.axis_names
    if axis_names is None:
        return None
    for block, axis in zip(structure.blocks, axis_names, strict=True):
        if label in block:
            return axis if len(block) == 1 else None
    return None


def _dedupe_axes(axis_names: Sequence[str], /) -> tuple[str, ...]:
    return tuple(dict.fromkeys(axis_names))


def _as_blockwise_arg(value: Any, /) -> Array | tuple[Array, ...] | None:
    if isinstance(value, cx.AxisArray):
        return jnp.asarray(value.data)
    if isinstance(value, tuple) and all(isinstance(item, cx.AxisArray) for item in value):
        return tuple(jnp.asarray(item.data) for item in value)
    return None


def _batch_parts(
    batch: Any,
    /,
) -> tuple[
    Mapping[str, PyTree[Any]],
    Any | None,
    Any | None,
    Mapping[str, tuple[str, ...]] | None,
]:
    from .graph._batch import GraphBatch

    if isinstance(batch, (PointBatch, GraphBatch)):
        return batch.points, batch.structure, None, None
    if isinstance(batch, GridBatch):
        return (
            batch.points,
            None,
            batch.dense_structure,
            batch.coord_axes_by_label,
        )
    return batch, None, None, None


def _validate_domain_points(
    points: Mapping[str, PyTree[Any]],
    domain_labels: tuple[str, ...],
    /,
) -> None:
    missing = tuple(label for label in domain_labels if label not in points)
    if missing:
        raise KeyError(
            f"Missing labels {missing!r} in points; expected at least {domain_labels!r}."
        )


def _declared_leading_axes(
    values: Array,
    axes: tuple[str, ...],
    points: Mapping[str, PyTree[Any]],
    /,
    *,
    source: str,
) -> cx.AxisArray:
    expected = tuple(_axis_size(points, axis) for axis in axes)
    if tuple(values.shape[: len(axes)]) != expected:
        raise ValueError(
            f"{source} returned shape {tuple(values.shape)}, but its declared "
            f"leading axes {axes!r} require leading shape {expected}."
        )
    return cx.AxisArray(values, dims=axes + (None,) * (values.ndim - len(axes)))


def _declared_axis_array(
    field: Any,
    axes: tuple[str, ...],
    points: Mapping[str, PyTree[Any]],
    /,
) -> cx.AxisArray:
    if not isinstance(field, cx.AxisArray):
        raise TypeError(
            "ModelBinding output_layout='axis_array' requires the model to return "
            "a phydrax.axes.AxisArray."
        )
    for name, size in field.named_shape.items():
        if name not in axes:
            raise ValueError(
                f"Blockwise AxisArray output names axis {name!r}; named dims must be "
                f"dependency batch axes {axes!r}, and model channels must be None."
            )
        expected = _axis_size(points, name)
        if size != expected:
            raise ValueError(
                f"Blockwise AxisArray output axis {name!r} has size {size}; the "
                f"batch axis has size {expected}."
            )
    return field


def complete_batch_axes(
    field: cx.AxisArray,
    batch: Any,
    domain_labels: tuple[str, ...],
    /,
) -> cx.AxisArray:
    """Broadcast a field over every sampled domain axis and restore canonical order."""
    points, structure, dense_structure, coord_axes_by_label = _batch_parts(batch)
    if dense_structure is not None:
        if dense_structure.axis_names is None:
            raise ValueError("GridBatch.dense_structure must be canonicalized.")
        out = field
        for label in domain_labels:
            coord_axes = (
                None if coord_axes_by_label is None else coord_axes_by_label.get(label)
            )
            if coord_axes is not None:
                for axis in coord_axes:
                    if axis not in out.named_dims:
                        out = out * cx.AxisArray(
                            jnp.ones((_axis_size(points, axis),), dtype=jnp.float64),
                            dims=(axis,),
                        )
                continue
            axis = dense_structure.axis_for(label)
            if axis is not None and axis not in out.named_dims:
                out = out * cx.AxisArray(
                    jnp.ones((_axis_size(points, axis),), dtype=jnp.float64),
                    dims=(axis,),
                )
        return _reorder_named_axes(out, dense_structure.axis_names)

    if structure is None:
        return field
    if structure.axis_names is None:
        raise ValueError("PointBatch.structure must be canonicalized.")
    out = field
    for label in domain_labels:
        axis = structure.axis_for(label)
        if axis is None or axis in out.named_dims:
            continue
        source = _first_field_leaf(points[label])
        if axis not in source.named_shape:
            raise ValueError(
                f"Cannot infer size for sampling axis {axis!r} from points[{label!r}]."
            )
        out = out * cx.AxisArray(
            jnp.ones((int(source.named_shape[axis]),), dtype=jnp.float64),
            dims=(axis,),
        )
    return _reorder_named_axes(out, structure.axis_names)


def try_blockwise_evaluation(
    evaluator: Callable[..., Any],
    deps: tuple[str, ...],
    batch: Any,
    binding: ModelBinding,
    /,
    *,
    key: PRNGKey | None = DOC_KEY0,
    **kwargs: Any,
) -> tuple[cx.AxisArray | None, str | None]:
    """Try one model call over independent batch axes without point materialization.

    Output axes come only from `binding.output_layout`; raw arrays must carry the
    declared leading batch axes exactly. `binding.output_labels` must name
    dependencies in `deps`; unknown labels raise `ValueError` before the model runs.
    """
    binding.require_dependencies(deps)
    if not deps:
        return None, "blockwise model execution requires non-empty dependencies."

    points, structure, dense_structure, coord_axes_by_label = _batch_parts(batch)
    args: list[Any] = []
    axes_by_dep: dict[str, tuple[str, ...]] = {}

    if dense_structure is None:
        if structure is None:
            return None, "blockwise model execution requires a structured batch."
        if structure.axis_names is None:
            return None, "SampleLayout must be canonicalized for blockwise execution."
        for dep in deps:
            axis = _singleton_axis_for_label(structure, dep)
            if axis is None:
                return None, f"dependency {dep!r} is not sampled in a singleton block."
            arg = _as_blockwise_arg(points[dep])
            if arg is None:
                return None, f"dependency {dep!r} has an unsupported blockwise value."
            if isinstance(arg, tuple):
                return None, f"dependency {dep!r} unexpectedly has grid-axis values."
            args.append(arg)
            axes_by_dep[dep] = (axis,)
    else:
        if dense_structure.axis_names is None:
            return None, "GridBatch.dense_structure must be canonicalized."
        for dep in deps:
            dep_axes = (
                None if coord_axes_by_label is None else coord_axes_by_label.get(dep)
            )
            arg = _as_blockwise_arg(points[dep])
            if arg is None:
                return None, f"dependency {dep!r} has an unsupported blockwise value."
            if dep_axes is not None:
                if not isinstance(arg, tuple):
                    return None, f"dependency {dep!r} requires grid-axis tuple values."
                args.append(arg)
                axes_by_dep[dep] = tuple(dep_axes)
                continue
            axis = _singleton_axis_for_label(dense_structure, dep)
            if axis is None:
                return None, f"dependency {dep!r} is not in a singleton dense block."
            if isinstance(arg, tuple):
                return None, f"dependency {dep!r} unexpectedly has grid-axis values."
            args.append(arg)
            axes_by_dep[dep] = (axis,)

    dependency_axes = _dedupe_axes(
        tuple(axis for dep in deps for axis in axes_by_dep[dep])
    )
    result = evaluator(*args, key=key, **kwargs)
    match binding.output_layout:
        case "dependency_axes":
            declared_axes = dependency_axes
        case "dependency_subset":
            declared_axes = _dedupe_axes(
                tuple(
                    axis for label in binding.output_labels for axis in axes_by_dep[label]
                )
            )
        case "axis_array":
            return _declared_axis_array(result, dependency_axes, points), None
    if isinstance(result, cx.AxisArray):
        raise TypeError(
            "A blockwise model returned a phydrax.axes.AxisArray; declare "
            "ModelBinding output_layout='axis_array' to supply explicit dims."
        )
    return (
        _declared_leading_axes(
            jnp.asarray(result),
            declared_axes,
            points,
            source=f"Blockwise model with output_layout={binding.output_layout!r}",
        ),
        None,
    )


def evaluate_pointwise_callable(
    evaluator: Callable[..., Any],
    *,
    deps: tuple[str, ...],
    domain_labels: tuple[str, ...],
    points: Any,
    key: PRNGKey | None = DOC_KEY0,
    kwargs: Mapping[str, Any] | None = None,
) -> cx.AxisArray:
    """Evaluate a coordinate callable on a mapping, point batch, or grid batch."""
    call_kwargs = {} if kwargs is None else kwargs
    points_map, structure, dense_structure, coord_axes_by_label = _batch_parts(points)
    _validate_domain_points(points_map, domain_labels)

    if dense_structure is not None:
        if dense_structure.axis_names is None:
            raise ValueError("GridBatch.dense_structure must be canonicalized.")
        mapped_blocks = tuple(
            block
            for block in dense_structure.blocks
            if any(label in deps for label in block)
        )
        mapped_axes = tuple(dense_structure.axis_for(block[0]) for block in mapped_blocks)
        if any(axis is None for axis in mapped_axes):
            raise ValueError("GridBatch dense axes must be canonicalized.")

        if not deps:
            values = jnp.asarray(evaluator(key=key, **call_kwargs))
        else:
            dep_values = tuple(_unwrap_fields_to_data(points_map[dep]) for dep in deps)

            def _call(*args: Any) -> Any:
                return evaluator(*args, key=key, **call_kwargs)

            mapped = _call
            for block in reversed(mapped_blocks):
                mapped = jax.vmap(
                    mapped,
                    in_axes=tuple(0 if dep in block else None for dep in deps),
                    out_axes=0,
                )
            values = jnp.asarray(mapped(*dep_values))

        declared_axes = tuple(axis for axis in mapped_axes if axis is not None)
        if coord_axes_by_label is not None:
            declared_axes += tuple(
                axis for dep in deps for axis in coord_axes_by_label.get(dep, ())
            )
        out = _declared_leading_axes(
            values,
            declared_axes,
            points_map,
            source="Pointwise evaluation on a GridBatch",
        )
        return complete_batch_axes(out, points, domain_labels)

    if not deps:
        values = jnp.asarray(evaluator(key=key, **call_kwargs))
        out = cx.AxisArray(values, dims=(None,) * values.ndim)
    else:

        def _call(*args: Any, **kwargs: Any) -> Any:
            return evaluator(*args, **kwargs)

        out = cx.cmap(_call, out_axes="leading")(
            *(points_map[dep] for dep in deps),
            key=key,
            **call_kwargs,
        )
    if not isinstance(out, cx.AxisArray):
        raise TypeError("DomainFunction evaluators must return a phydrax.axes.AxisArray.")
    return complete_batch_axes(out, points, domain_labels)


def evaluate_domain_function(
    evaluator: Callable[..., Any],
    *,
    deps: tuple[str, ...],
    domain_labels: tuple[str, ...],
    points: Any,
    key: PRNGKey | None = DOC_KEY0,
    kwargs: Mapping[str, Any] | None = None,
) -> cx.AxisArray:
    """Evaluate one bound domain field through its declared evaluator protocol."""
    call_kwargs = {} if kwargs is None else kwargs
    batch_evaluator = resolve_batch_evaluator(evaluator)
    if batch_evaluator is not None:
        from .graph._batch import GraphBatch

        if isinstance(points, (PointBatch, GridBatch, GraphBatch)):
            out = batch_evaluator.__call_batch__(points, key=key, **call_kwargs)
            if not isinstance(out, cx.AxisArray):
                raise TypeError("Batch evaluators must return a phydrax.axes.AxisArray.")
            return complete_batch_axes(out, points, domain_labels)
    return evaluate_pointwise_callable(
        evaluator,
        deps=deps,
        domain_labels=domain_labels,
        points=points,
        key=key,
        kwargs=call_kwargs,
    )


__all__ = [
    "AxisBatchEvaluator",
    "BatchEvaluator",
    "FunctionBinding",
    "PointwiseEvaluator",
    "complete_batch_axes",
    "evaluate_domain_function",
    "evaluate_pointwise_callable",
    "resolve_batch_evaluator",
    "try_blockwise_evaluation",
]
