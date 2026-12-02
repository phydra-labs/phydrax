#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import prod
from typing import Literal, TypeAlias

import jax
import jax.numpy as jnp
from jax import Array

import phydrax.ein as ein
from phydrax._model._array import ModelInputSize
from phydrax.graph._query_batch import query_neighbors, QueryNeighborhood
from phydrax.nn._base import _AbstractBaseModel
from phydrax.nn._keys import EvalKey, split_eval_key
from phydrax.nn._utils import _get_size
from phydrax.nn.layers._linear import Linear
from phydrax.nn.operator.data import FunctionSamples, OperatorBatch
from phydrax.nn.operator.engine import AbstractOperatorModel

from .....typing import parse


LocalGlobalFusion: TypeAlias = Literal["sum", "concat"]


def _coordinates(
    samples: FunctionSamples,
    case_shape: tuple[int, ...],
    /,
) -> Array:
    if not samples.axes and samples.coordinates is None:
        raise ValueError("Local operators require source and query coordinates.")
    coordinates = samples.coordinates_array(case_shape=case_shape, flatten=True)
    return coordinates.reshape(
        (prod(case_shape), prod(samples.sample_shape), coordinates.shape[-1])
    )


def _source_values(
    samples: FunctionSamples,
    /,
    *,
    case_shape: tuple[int, ...],
    channels: int,
) -> Array:
    if samples.values is None:
        raise ValueError("Local operator source values cannot be None.")
    values = jnp.asarray(samples.values)
    sample_shape = samples.sample_shape
    if not sample_shape:
        raise ValueError("Local operator source samples must define a sample geometry.")
    prefix = case_shape + sample_shape
    if values.shape[: len(prefix)] != prefix:
        raise ValueError(
            "Source values do not contain the source sample shape after case axes."
        )
    trailing = values.shape[len(prefix) :]
    if trailing != (channels,) and (trailing or channels != 1):
        raise ValueError(f"Expected {channels} source channels, got {trailing}.")
    return values.reshape((prod(case_shape), prod(sample_shape), channels))


def _apply_rows(
    model: _AbstractBaseModel, values: Array, active: Array, key: EvalKey, /
) -> Array:
    shape = values.shape[:-1]
    flattened = values.reshape((-1, values.shape[-1]))
    active = active.reshape((-1,))
    channels = _get_size(model.out_size)

    def evaluate(row: Array) -> Array:
        return jnp.asarray(model(row, key=key)).reshape((channels,))

    row_spec = jax.ShapeDtypeStruct((values.shape[-1],), values.dtype)
    output_dtype = jax.eval_shape(evaluate, row_spec).dtype

    def evaluate_supported(rows: Array) -> Array:
        # An unoccupied route need not be in the kernel's scientific domain.
        # Reuse an occupied input for those lanes, then discard their outputs.
        safe_rows = jnp.where(active[:, None], rows, rows[jnp.argmax(active)])
        result = jax.vmap(evaluate)(safe_rows)
        return jnp.where(active[:, None], result, jnp.zeros((), dtype=result.dtype))

    output = jax.lax.cond(
        jnp.any(active),
        evaluate_supported,
        lambda rows: jnp.zeros((rows.shape[0], channels), dtype=output_dtype),
        flattened,
    )
    return output.reshape(shape + (channels,))


def _map_query_worksets(
    coordinates: Array,
    mask: Array,
    chunk_size: int,
    evaluate: Callable[[tuple[Array, Array]], Array],
    /,
) -> Array:
    cases, count, dimension = coordinates.shape
    if count <= chunk_size:
        return evaluate((coordinates, mask))
    chunks, remainder = divmod(count, chunk_size)
    stop = chunks * chunk_size
    if chunks == 1:
        output = evaluate((coordinates[:, :stop], mask[:, :stop]))
    else:
        packed = coordinates[:, :stop].reshape(cases, chunks, chunk_size, dimension)
        active = mask[:, :stop].reshape(cases, chunks, chunk_size)
        # Map—not vmap—keeps the pair workset bounded. Rematerialize it
        # for the transpose instead of retaining every chunk's neighbors.
        result = jax.lax.map(
            jax.checkpoint(evaluate, prevent_cse=False),
            (packed.swapaxes(0, 1), active.swapaxes(0, 1)),
        )
        output = result.swapaxes(0, 1).reshape(cases, stop, result.shape[-1])
    if remainder:
        tail = evaluate((coordinates[:, stop:], mask[:, stop:]))
        return jnp.concatenate((output, tail), axis=1)
    return output


def _restore_query(
    output: Array,
    case_shape: tuple[int, ...],
    query: FunctionSamples,
    out_size: int | Literal["scalar"],
    /,
) -> Array:
    values = output.reshape(case_shape + query.sample_shape + (_get_size(out_size),))
    return values[..., 0] if out_size == "scalar" else values


def _neighbor_data(
    source_active: Array,
    source_coordinates: Array,
    source_weights: Array,
    query_workset: tuple[Array, Array],
    /,
    *,
    radius: float | None,
    max_neighbors: int | None,
) -> tuple[QueryNeighborhood, Array]:
    coordinates, active = query_workset
    query = jnp.where(active[..., None], coordinates, 0)
    source_count = source_coordinates.shape[1]
    neighbor_count = (
        source_count if max_neighbors is None else min(max_neighbors, source_count)
    )
    neighborhood = query_neighbors(
        source_coordinates,
        query,
        source_mask=source_active,
        target_mask=active,
        max_neighbors=neighbor_count,
        radius=radius,
    )
    return neighborhood, neighborhood.gather(source_weights)


def _normalize_pair_weights(weights: Array, /) -> Array:
    total = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.where(total > 0.0, total, 1.0)


def _local_samples(
    batch: OperatorBatch,
    source: FunctionSamples,
    coord_dim: int,
    channels: int,
    /,
) -> tuple[FunctionSamples, Array, Array, Array, Array, Array, Array]:
    query = batch.require_single_query()
    cases = batch.case_shape
    source_points = _coordinates(source, cases)
    query_points = _coordinates(query, cases)
    if source_points.shape[-1] != coord_dim or query_points.shape[-1] != coord_dim:
        raise ValueError("Source/query coordinate dimension does not match coord_dim.")
    values = _source_values(source, case_shape=cases, channels=channels)
    weights = source.weights(case_shape=cases).reshape(values.shape[:2])
    source_active = weights > 0.0
    source_points = jnp.where(source_active[..., None], source_points, 0)
    query_active = query.mask_array(case_shape=cases).reshape(query_points.shape[:2])
    return (
        query,
        source_points,
        source_active,
        values,
        weights,
        query_points,
        query_active,
    )


class LocalIntegralOperator(AbstractOperatorModel):
    """Coordinate-kernel integral operator with physical-radius neighborhoods."""

    operator_architecture = "LocalIntegralOperator"

    kernel_model: _AbstractBaseModel
    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    coord_dim: int
    radius: float | None
    normalize: bool
    source_key: str | None
    query_chunk_size: int
    max_neighbors: int | None

    def __init__(
        self,
        *,
        kernel_model: _AbstractBaseModel,
        coord_dim: int,
        in_channels: int | Literal["scalar"] = "scalar",
        out_channels: int | Literal["scalar"] = "scalar",
        radius: float | None = None,
        normalize: bool = False,
        source_key: str | None = None,
        query_chunk_size: int = 256,
        max_neighbors: int | None = None,
    ) -> None:
        self.kernel_model = kernel_model
        self.coord_dim = int(coord_dim)
        self.in_size = in_channels
        self.out_size = out_channels
        self.radius = None if radius is None else float(radius)
        self.normalize = bool(normalize)
        self.source_key = source_key
        self.query_chunk_size = int(query_chunk_size)
        self.max_neighbors = None if max_neighbors is None else int(max_neighbors)
        expected_input = _get_size(in_channels) + 3 * self.coord_dim
        if _get_size(kernel_model.in_size) != expected_input:
            raise ValueError(
                f"Integral kernel model input size must be {expected_input}: source "
                "values, source coordinates, query coordinates, and displacement."
            )
        if _get_size(kernel_model.out_size) != _get_size(out_channels):
            raise ValueError("Integral kernel model output size must match out_channels.")
        if self.coord_dim <= 0 or self.query_chunk_size <= 0:
            raise ValueError("coord_dim and query_chunk_size must be positive.")
        if self.radius is not None and self.radius <= 0.0:
            raise ValueError("radius must be positive when supplied.")
        if self.max_neighbors is not None and self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive when supplied.")

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_key is not None:
            return batch.function_input(self.source_key)
        if len(batch.inputs) != 1:
            raise ValueError("source_key is required for multiple operator inputs.")
        return batch.function_input(next(iter(batch.inputs)))

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        (
            query,
            source_points,
            source_active,
            values,
            weights,
            query_points,
            query_active,
        ) = _local_samples(
            batch, self._source(batch), self.coord_dim, _get_size(self.in_size)
        )

        def evaluate(workset: tuple[Array, Array]) -> Array:
            neighborhood, pair_weights = _neighbor_data(
                source_active,
                source_points,
                weights,
                workset,
                radius=self.radius,
                max_neighbors=self.max_neighbors,
            )
            source_position = neighborhood.gather(source_points)
            query_position = jnp.where(
                neighborhood.mask[..., None], workset[0][:, :, None, :], 0
            )
            if self.normalize:
                pair_weights = _normalize_pair_weights(pair_weights)
            features = jnp.concatenate(
                (
                    neighborhood.gather(values),
                    source_position,
                    query_position,
                    -neighborhood.relative,
                ),
                axis=-1,
            )
            messages = _apply_rows(self.kernel_model, features, neighborhood.mask, key)
            return jnp.sum(messages * pair_weights[..., None], axis=2)

        output = _map_query_worksets(
            query_points, query_active, self.query_chunk_size, evaluate
        )
        return _restore_query(output, batch.case_shape, query, self.out_size)

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("LocalIntegralOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)


class LocalDifferentialOperator(AbstractOperatorModel):
    """Constant-preserving localized nonlocal differential kernel."""

    operator_architecture = "LocalDifferentialOperator"

    kernel_model: _AbstractBaseModel
    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    coord_dim: int
    radius: float
    differential_order: float
    source_key: str | None
    query_chunk_size: int
    max_neighbors: int | None

    def __init__(
        self,
        *,
        kernel_model: _AbstractBaseModel,
        coord_dim: int,
        radius: float,
        in_channels: int | Literal["scalar"] = "scalar",
        out_channels: int | Literal["scalar"] = "scalar",
        differential_order: float = 1.0,
        source_key: str | None = None,
        query_chunk_size: int = 256,
        max_neighbors: int | None = None,
    ) -> None:
        self.kernel_model = kernel_model
        self.coord_dim = int(coord_dim)
        self.radius = float(radius)
        self.in_size = in_channels
        self.out_size = out_channels
        self.differential_order = float(differential_order)
        self.source_key = source_key
        self.query_chunk_size = int(query_chunk_size)
        self.max_neighbors = None if max_neighbors is None else int(max_neighbors)
        if self.coord_dim <= 0 or self.radius <= 0.0 or self.query_chunk_size <= 0:
            raise ValueError("coord_dim, radius, and query_chunk_size must be positive.")
        if self.max_neighbors is not None and self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive when supplied.")
        if self.differential_order < 0.0:
            raise ValueError("differential_order must be non-negative.")
        if _get_size(kernel_model.in_size) != self.coord_dim + 1:
            raise ValueError(
                "Differential kernel input must contain normalized displacement and distance."
            )
        expected_output = _get_size(in_channels) * _get_size(out_channels)
        if _get_size(kernel_model.out_size) != expected_output:
            raise ValueError(
                f"Differential kernel output size must be {expected_output}."
            )

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_key is not None:
            return batch.function_input(self.source_key)
        if len(batch.inputs) != 1:
            raise ValueError("source_key is required for multiple operator inputs.")
        return batch.function_input(next(iter(batch.inputs)))

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        (
            query,
            source_points,
            source_active,
            values,
            weights,
            query_points,
            query_active,
        ) = _local_samples(
            batch, self._source(batch), self.coord_dim, _get_size(self.in_size)
        )

        def evaluate(workset: tuple[Array, Array]) -> Array:
            neighborhood, pair_weights = _neighbor_data(
                source_active,
                source_points,
                weights,
                workset,
                radius=self.radius,
                max_neighbors=self.max_neighbors,
            )
            source_data = neighborhood.gather(values)
            normalized_weights = _normalize_pair_weights(pair_weights)
            center = ein.contract("cqs,cqsi->cqi", normalized_weights, source_data)
            differences = source_data - center[:, :, None, :]
            # Use a zero subgradient of the Euclidean norm at coincident sites.
            squared = neighborhood.distance_squared
            positive = squared > 0.0
            safe_squared = jnp.where(positive, squared, 1.0)
            distance = jnp.where(positive, jnp.sqrt(safe_squared), 0.0)
            kernel_inputs = jnp.concatenate(
                (
                    -neighborhood.relative / self.radius,
                    (distance / self.radius)[..., None],
                ),
                axis=-1,
            )
            kernels = _apply_rows(
                self.kernel_model, kernel_inputs, neighborhood.mask, key
            )
            kernels = kernels.reshape(
                (
                    *source_data.shape[:3],
                    _get_size(self.out_size),
                    _get_size(self.in_size),
                )
            )
            chunk = ein.contract(
                "cqsoi,cqsi,cqs->cqo",
                kernels,
                differences,
                normalized_weights,
            )
            return chunk / self.radius**self.differential_order

        output = _map_query_worksets(
            query_points, query_active, self.query_chunk_size, evaluate
        )
        return _restore_query(output, batch.case_shape, query, self.out_size)

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("LocalDifferentialOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)


class LocalGlobalOperator(AbstractOperatorModel):
    """Compose global and localized operator paths over one OperatorBatch."""

    operator_architecture = "LocalGlobalOperator"

    global_operator: AbstractOperatorModel
    local_operator: AbstractOperatorModel
    mixer: Linear | None
    fusion: LocalGlobalFusion
    in_size: ModelInputSize
    out_size: int | tuple[int, ...] | Literal["scalar"]

    def __init__(
        self,
        *,
        global_operator: AbstractOperatorModel,
        local_operator: AbstractOperatorModel,
        fusion: LocalGlobalFusion = "sum",
        mixer: Linear | None = None,
    ) -> None:
        self.global_operator = global_operator
        self.local_operator = local_operator
        self.fusion = fusion
        self.mixer = mixer
        self.in_size = global_operator.in_size
        self.out_size = global_operator.out_size
        if global_operator.out_size != local_operator.out_size:
            raise ValueError("Local and global operator output sizes must match.")
        fusion = parse(fusion, LocalGlobalFusion, "fusion")
        channels = _get_size(self.out_size)
        if fusion == "concat":
            if mixer is None:
                raise ValueError("concat fusion requires a mixer Linear layer.")
            if (
                _get_size(mixer.in_size) != 2 * channels
                or _get_size(mixer.out_size) != channels
            ):
                raise ValueError("concat mixer must map 2*out_size to out_size.")
        elif mixer is not None:
            raise ValueError("mixer is only used by concat fusion.")

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        global_key, local_key = split_eval_key(key, 2)
        global_output = jnp.asarray(
            self.global_operator.__call_operator_batch__(batch, key=global_key)
        )
        local_output = jnp.asarray(
            self.local_operator.__call_operator_batch__(batch, key=local_key)
        )
        if self.fusion == "sum":
            return (global_output + local_output) / jnp.sqrt(2.0)
        if self.mixer is None:
            raise RuntimeError("Concatenated local/global fusion requires the mixer.")
        if self.out_size == "scalar":
            global_output = global_output[..., None]
            local_output = local_output[..., None]
        output = self.mixer(jnp.concatenate((global_output, local_output), axis=-1))
        if self.out_size == "scalar":
            return output[..., 0]
        return output

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("LocalGlobalOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)


__all__ = [
    "LocalDifferentialOperator",
    "LocalGlobalOperator",
    "LocalIntegralOperator",
]
