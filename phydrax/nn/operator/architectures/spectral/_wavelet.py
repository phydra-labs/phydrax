#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import sqrt
from typing import Literal

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array, core as jax_core

import phydrax.ein as ein
from phydrax._differentiation import DerivativeRegularity
from phydrax._doc import DOC_KEY0
from phydrax._model import register_artifact_value
from phydrax._spectral._multiwavelet import AlpertMultiwaveletTransform
from phydrax._strict import StrictModule
from phydrax.nn._contracts import (
    AFFINE,
    compose_regularity,
    product_regularity,
    sum_regularity,
)
from phydrax.nn._keys import EvalKey, fold_in_eval_key
from phydrax.nn._utils import _get_size
from phydrax.nn.activations import activation_regularity
from phydrax.nn.layers import sample_rectilinear_grid
from phydrax.nn.layers._linear import Linear
from phydrax.nn.operator.data import FunctionSamples, OperatorBatch
from phydrax.nn.operator.engine import AbstractOperatorModel
from phydrax.signal import (
    DiscreteWaveletTransform,
    MultiresolutionCoefficients,
    WaveletBoundary,
)

from .....typing import PRNGKey


class WaveletResourcePolicy(StrictModule):
    """Static bounds for wavelet subbands and trainable storage."""

    maximum_detail_bands: int = eqx.field(static=True)
    maximum_parameter_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_detail_bands: int = 4096,
        maximum_parameter_bytes: int = 1 << 30,
    ) -> None:
        if maximum_detail_bands <= 0 or maximum_parameter_bytes <= 0:
            raise ValueError("Wavelet resource limits must be positive.")
        self.maximum_detail_bands = maximum_detail_bands
        self.maximum_parameter_bytes = maximum_parameter_bytes


class _WaveletSubbandMixerND(StrictModule):
    """Learned channel maps over one fixed tensor-wavelet coefficient topology."""

    scaling_weight: Array
    detail_weights: tuple[tuple[Array, ...], ...]
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    transform_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        transform: DiscreteWaveletTransform,
        /,
        *,
        in_channels: int,
        out_channels: int,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        in_size = int(in_channels)
        out_size = int(out_channels)
        if min(in_size, out_size) <= 0:
            raise ValueError("Wavelet mixer channels must be positive.")
        keys = iter(jr.split(key, 1 + transform.levels * transform.detail_count))
        scale = 1.0 / sqrt(float(in_size))
        self.scaling_weight = scale * jr.normal(next(keys), (out_size, in_size))
        self.detail_weights = tuple(
            tuple(
                scale * jr.normal(next(keys), (out_size, in_size))
                for _ in range(transform.detail_count)
            )
            for _ in range(transform.levels)
        )
        self.in_channels = in_size
        self.out_channels = out_size
        self.transform_fingerprint = transform.fingerprint

    @staticmethod
    def _mix(weight: Array, values: Array, /) -> Array:
        return ein.contract("oi,...i->...o", weight, values)

    def __call__(
        self, coefficients: MultiresolutionCoefficients, /
    ) -> MultiresolutionCoefficients:
        if coefficients.transform_fingerprint != self.transform_fingerprint:
            raise ValueError("Wavelet mixer and coefficient transforms do not match.")
        if coefficients.scaling.shape[-1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} coefficient channels; got {coefficients.scaling.shape[-1]}."
            )
        scaling = self._mix(self.scaling_weight, coefficients.scaling)
        details = tuple(
            tuple(
                self._mix(weight, band)
                for weight, band in zip(weights, bands, strict=True)
            )
            for weights, bands in zip(
                self.detail_weights, coefficients.details, strict=True
            )
        )
        return coefficients.with_bands(scaling, details)


class _MultiwaveletSubbandMixer1D(StrictModule):
    """Learned polynomial/channel maps over one Alpert coefficient topology."""

    scaling_weight: Array
    detail_weights: tuple[Array, ...]
    order: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    transform_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        transform: AlpertMultiwaveletTransform,
        /,
        *,
        in_channels: int,
        out_channels: int,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        in_size = int(in_channels)
        out_size = int(out_channels)
        if min(in_size, out_size) <= 0:
            raise ValueError("Multiwavelet mixer channels must be positive.")
        keys = jr.split(key, transform.levels + 1)
        input_width = transform.order * in_size
        output_width = transform.order * out_size
        scale = 1.0 / sqrt(float(input_width))
        self.scaling_weight = scale * jr.normal(keys[0], (output_width, input_width))
        self.detail_weights = tuple(
            scale * jr.normal(keys[index + 1], (output_width, input_width))
            for index in range(transform.levels)
        )
        self.order = transform.order
        self.in_channels = in_size
        self.out_channels = out_size
        self.transform_fingerprint = transform.fingerprint

    def _mix(self, weight: Array, values: Array, /) -> Array:
        flattened = values.reshape(values.shape[:-2] + (self.order * self.in_channels,))
        mixed = ein.contract("oi,...i->...o", weight, flattened)
        return mixed.reshape(mixed.shape[:-1] + (self.order, self.out_channels))

    def __call__(
        self, coefficients: MultiresolutionCoefficients, /
    ) -> MultiresolutionCoefficients:
        if coefficients.transform_fingerprint != self.transform_fingerprint:
            raise ValueError(
                "Multiwavelet mixer and coefficient transforms do not match."
            )
        scaling = self._mix(self.scaling_weight, coefficients.scaling)
        details = tuple(
            (self._mix(weight, bands[0]),)
            for weight, bands in zip(
                self.detail_weights, coefficients.details, strict=True
            )
        )
        return coefficients.with_bands(scaling, details)


class WaveletDecodePolicy(StrictModule):
    """Auditable continuation policy for a finite wavelet reconstruction."""

    interpolation: Literal["linear"] = eqx.field(static=True)
    interpolation_order: int = eqx.field(static=True)
    out_of_support: Literal["error"] = eqx.field(static=True)
    multiwavelet_evaluation: Literal["cell_polynomial"] = eqx.field(static=True)

    def __init__(
        self,
        *,
        interpolation: Literal["linear"] = "linear",
        interpolation_order: int = 1,
        out_of_support: Literal["error"] = "error",
        multiwavelet_evaluation: Literal["cell_polynomial"] = "cell_polynomial",
    ) -> None:
        if interpolation != "linear" or int(interpolation_order) != 1:
            raise ValueError(
                "The finite WNO decoder currently supports linear order one."
            )
        if out_of_support != "error":
            raise ValueError("Wavelet decoding currently rejects out-of-support queries.")
        if multiwavelet_evaluation != "cell_polynomial":
            raise ValueError("MWT decoding requires finite cell-polynomial semantics.")
        self.interpolation = interpolation
        self.interpolation_order = 1
        self.out_of_support = out_of_support
        self.multiwavelet_evaluation = multiwavelet_evaluation


def _decode_wavelet_queries(
    values: Array,
    source: FunctionSamples,
    query: FunctionSamples,
    case_shape: tuple[int, ...],
    boundaries: Sequence[WaveletBoundary],
    /,
) -> Array:
    coordinates = query.coordinates_array(case_shape=case_shape)
    axis_nodes = tuple(axis.nodes for axis in source.axes)
    usable = query.mask_array(case_shape=case_shape)
    inside = jnp.ones(usable.shape, dtype=jnp.bool_)
    for dimension, nodes in enumerate(axis_nodes):
        inside = inside & (coordinates[..., dimension] >= nodes[0])
        inside = inside & (coordinates[..., dimension] <= nodes[-1])
    coordinates = eqx.error_if(
        coordinates,
        jnp.any(usable & ~inside),
        "Wavelet query lies outside the represented source support.",
    )
    boundary = tuple(
        "periodic"
        if value == "periodization"
        else "reflect"
        if value == "symmetric"
        else "constant"
        for value in boundaries
    )
    decoded = sample_rectilinear_grid(
        values,
        coordinates,
        spatial_ndim=len(axis_nodes),
        boundary=boundary,
        axis_nodes=axis_nodes,
        source_mask=source.mask_array(case_shape=case_shape),
        mask_mode="renormalize",
    )
    return jnp.where(usable[..., None], decoded, jnp.zeros_like(decoded))


def _decode_multiwavelet_queries(
    values: Array,
    source: FunctionSamples,
    query: FunctionSamples,
    case_shape: tuple[int, ...],
    order: int,
    /,
) -> Array:
    coordinates = query.coordinates_array(case_shape=case_shape)[..., 0]
    nodes = source.axes[0].nodes
    usable = query.mask_array(case_shape=case_shape)
    inside = (coordinates >= nodes[0]) & (coordinates <= nodes[-1])
    coordinates = eqx.error_if(
        coordinates,
        jnp.any(usable & ~inside),
        "Multiwavelet query lies outside the represented source support.",
    )
    point_count = values.shape[-2]
    query_shape = query.sample_shape
    cases = int(np.prod(case_shape)) if case_shape else 1
    flat_values = values.reshape((cases, point_count, values.shape[-1]))
    flat_coordinates = coordinates.reshape((cases, -1))
    reference_nodes = (jnp.arange(order, dtype=coordinates.dtype) + 0.5) / float(order)

    def one(case_values: Array, case_coordinates: Array) -> Array:
        continuous_index = (
            (case_coordinates - nodes[0])
            / (nodes[-1] - nodes[0])
            * float(point_count - 1)
        )
        cell = jnp.floor(continuous_index / float(order)).astype(jnp.int32)
        maximum_cell = max((point_count - 1) // order, 0)
        cell = jnp.clip(cell, 0, maximum_cell)
        local = (
            continuous_index - cell.astype(continuous_index.dtype) * order + 0.5
        ) / float(order)
        indices = cell[:, None] * order + jnp.arange(order)[None, :]
        indices = jnp.clip(indices, 0, point_count - 1)
        samples = case_values[indices]
        basis = []
        for basis_index in range(order):
            weight = jnp.ones_like(local)
            for node_index in range(order):
                if node_index != basis_index:
                    weight = weight * (
                        (local - reference_nodes[node_index])
                        / (reference_nodes[basis_index] - reference_nodes[node_index])
                    )
            basis.append(weight)
        return ein.contract(
            "qp,qpc->qc",
            jnp.stack(tuple(basis), axis=-1),
            samples,
        )

    decoded = jax.vmap(one)(flat_values, flat_coordinates)
    decoded = decoded.reshape(case_shape + query_shape + (values.shape[-1],))
    return jnp.where(usable[..., None], decoded, jnp.zeros_like(decoded))


def _grid_values(
    samples: FunctionSamples,
    case_shape: tuple[int, ...],
    channels: int,
    spatial_shape: tuple[int, ...],
    /,
) -> Array:
    if samples.values is None:
        raise ValueError("Grid operators require one array-valued source field.")
    values = samples.values
    scalar_shape = case_shape + spatial_shape
    if tuple(values.shape) == scalar_shape and channels == 1:
        return values[..., None]
    expected = scalar_shape + (channels,)
    if tuple(values.shape) != expected:
        raise ValueError(
            f"Grid source values must have shape {expected}; got {values.shape}."
        )
    return values


def _validate_uniform_axis(nodes: Array, /) -> None:
    if nodes.shape[0] < 2:
        raise ValueError("Wavelet axes require at least two nodes.")
    if isinstance(nodes, jax_core.Tracer):
        return
    spacing = np.diff(np.asarray(nodes))
    if not np.allclose(spacing, spacing[0], rtol=1e-5, atol=1e-8):
        raise ValueError("Wavelet operators require uniformly spaced axes.")


def _validate_tensor_grid(
    source: FunctionSamples,
    query: FunctionSamples,
    spatial_ndim: int,
    boundaries: Sequence[WaveletBoundary],
    /,
) -> tuple[int, ...]:
    if not source.axes:
        raise ValueError("Wavelet operators require a tensor-product source grid.")
    if len(source.axes) != spatial_ndim:
        raise ValueError(f"Wavelet operators require {spatial_ndim} source axes.")
    if query.coordinates is None and not query.axes:
        raise ValueError("Wavelet queries require tensor axes or point coordinates.")
    if source.axis_names and query.axis_names and source.axis_names != query.axis_names:
        raise ValueError("Wavelet source and tensor-query axis names must match.")
    spatial_shape = tuple(source.sample_shape)
    for source_axis, boundary in zip(source.axes, boundaries, strict=True):
        _validate_uniform_axis(source_axis.nodes)
        if boundary == "periodization" and not source_axis.periodic:
            raise ValueError("Periodization requires periodic source axes.")
    if query.axes:
        if len(query.axes) != spatial_ndim:
            raise ValueError(f"Wavelet tensor queries require {spatial_ndim} axes.")
        for query_axis in query.axes:
            _validate_uniform_axis(query_axis.nodes)
    elif query.coordinates is not None and query.coordinates.shape[-1] != spatial_ndim:
        raise ValueError("Wavelet point-query coordinate dimension is incompatible.")
    return spatial_shape


def _grid_regularity(
    model: WaveletNeuralOperator | MultiwaveletOperator,
    decoder: DerivativeRegularity,
    /,
) -> DerivativeRegularity | None:
    # Wavelet analysis, subband mixing, and synthesis are linear. The decoder weights
    # the source-grid output by coordinate-dependent interpolation weights.
    activation = activation_regularity(model.activation)
    grid = compose_regularity(
        model.lift._value_regularity(),
        *(
            compose_regularity(
                sum_regularity((AFFINE, pointwise._value_regularity())), activation
            )
            for pointwise in model.pointwise_layers
        ),
        model.projection._value_regularity(),
    )
    return product_regularity((grid, decoder))


class WaveletNeuralOperator(AbstractOperatorModel):
    """Resolution-variable WNO with exact separable wavelet reconstruction."""

    operator_architecture = "WaveletNeuralOperator"

    transform: DiscreteWaveletTransform
    lift: Linear
    wavelet_mixers: tuple[_WaveletSubbandMixerND, ...]
    pointwise_layers: tuple[Linear, ...]
    projection: Linear
    activation: Callable[[Array], Array]
    source_key: str | None
    spatial_ndim: int
    in_channels: int
    out_channels: int
    width: int
    depth: int
    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    decode_policy: WaveletDecodePolicy
    resources: WaveletResourcePolicy = eqx.field(static=True)

    def __init__(
        self,
        spatial_ndim: int,
        /,
        *,
        in_channels: int | Literal["scalar"],
        out_channels: int | Literal["scalar"],
        levels: int,
        wavelet: str | Sequence[str] = "haar",
        boundary: WaveletBoundary | Sequence[WaveletBoundary] = "periodization",
        width: int = 64,
        depth: int = 4,
        source_key: str | None = None,
        activation: Callable[[Array], Array] = jnn.gelu,
        key: PRNGKey = DOC_KEY0,
        decode_policy: WaveletDecodePolicy | None = None,
        resources: WaveletResourcePolicy | None = None,
    ) -> None:
        dimension = int(spatial_ndim)
        if dimension <= 0:
            raise ValueError("WaveletNeuralOperator spatial_ndim must be positive.")
        resource_policy = WaveletResourcePolicy() if resources is None else resources
        if not isinstance(resource_policy, WaveletResourcePolicy):
            raise TypeError("resources must be a WaveletResourcePolicy.")
        self.transform = DiscreteWaveletTransform(
            tuple(range(-dimension - 1, -1)),
            levels=levels,
            wavelet=wavelet,
            boundary=boundary,
        )
        self.spatial_ndim = dimension
        self.in_channels = _get_size(in_channels)
        self.out_channels = _get_size(out_channels)
        self.width = int(width)
        self.depth = int(depth)
        self.source_key = source_key
        self.activation = activation
        self.in_size = in_channels
        self.out_size = out_channels
        self.decode_policy = (
            WaveletDecodePolicy() if decode_policy is None else decode_policy
        )
        self.resources = resource_policy
        if not isinstance(self.decode_policy, WaveletDecodePolicy):
            raise TypeError("decode_policy must be WaveletDecodePolicy.")
        if min(self.in_channels, self.out_channels, self.width, self.depth) <= 0:
            raise ValueError("Wavelet operator dimensions must be positive.")
        detail_bands = self.depth * self.transform.levels * self.transform.detail_count
        if detail_bands > resource_policy.maximum_detail_bands:
            raise ValueError(
                "Wavelet operator exceeds maximum_detail_bands: "
                f"required {detail_bands}, allowed {resource_policy.maximum_detail_bands}."
            )
        parameter_elements = (
            self.in_channels * self.width
            + self.depth
            * (1 + self.transform.levels * self.transform.detail_count)
            * self.width
            * self.width
            + self.depth * self.width * self.width
            + self.width * self.out_channels
        )
        parameter_bytes = parameter_elements * np.dtype(np.float64).itemsize
        if parameter_bytes > resource_policy.maximum_parameter_bytes:
            raise ValueError(
                "Wavelet operator exceeds maximum_parameter_bytes: "
                f"required {parameter_bytes}, "
                f"allowed {resource_policy.maximum_parameter_bytes}."
            )
        keys = jr.split(key, 2 * self.depth + 2)
        self.lift = Linear(
            in_size=self.in_channels,
            out_size=self.width,
            activation=None,
            key=keys[0],
        )
        self.wavelet_mixers = tuple(
            _WaveletSubbandMixerND(
                self.transform,
                in_channels=self.width,
                out_channels=self.width,
                key=keys[1 + index],
            )
            for index in range(self.depth)
        )
        self.pointwise_layers = tuple(
            Linear(
                in_size=self.width,
                out_size=self.width,
                activation=None,
                key=keys[1 + self.depth + index],
            )
            for index in range(self.depth)
        )
        self.projection = Linear(
            in_size=self.width,
            out_size=self.out_channels,
            activation=None,
            key=keys[-1],
        )

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_key is not None:
            return batch.function_input(self.source_key)
        if len(batch.inputs) != 1:
            raise ValueError(
                "WaveletNeuralOperator requires source_key for multiple inputs."
            )
        return batch.function_input(next(iter(batch.inputs)))

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        source = self._source(batch)
        query = batch.require_single_query()
        spatial_shape = _validate_tensor_grid(
            source,
            query,
            self.spatial_ndim,
            self.transform.boundaries,
        )
        values = _grid_values(source, batch.case_shape, self.in_channels, spatial_shape)
        source_mask = source.mask_array(case_shape=batch.case_shape)
        hidden = self.lift(values * source_mask[..., None], key=fold_in_eval_key(key, 0))
        for index, (mixer, pointwise) in enumerate(
            zip(self.wavelet_mixers, self.pointwise_layers, strict=True)
        ):
            coefficients = self.transform.analysis(hidden)
            wavelet_update = self.transform.synthesis(mixer(coefficients))
            update = wavelet_update + pointwise(
                hidden, key=fold_in_eval_key(key, 2 * index + 1)
            )
            hidden = self.activation(hidden + update)
        source_output = self.projection(
            hidden,
            key=fold_in_eval_key(key, 2 * self.depth + 1),
        )
        output = _decode_wavelet_queries(
            source_output,
            source,
            query,
            batch.case_shape,
            self.transform.boundaries,
        )
        return output[..., 0] if self.out_size == "scalar" else output

    def __call__(
        self,
        x: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("WaveletNeuralOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Mask-renormalized multilinear interpolation jumps where a query stencil
        # loses its observed support.
        return _grid_regularity(
            self, DerivativeRegularity.piecewise_smooth(continuity=-1)
        )


class MultiwaveletOperator(AbstractOperatorModel):
    """Resolution-variable one-dimensional polynomial multiwavelet operator."""

    operator_architecture = "MultiwaveletOperator"

    transform: AlpertMultiwaveletTransform
    lift: Linear
    multiwavelet_mixers: tuple[_MultiwaveletSubbandMixer1D, ...]
    pointwise_layers: tuple[Linear, ...]
    projection: Linear
    activation: Callable[[Array], Array]
    source_key: str | None
    in_channels: int
    out_channels: int
    width: int
    depth: int
    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    decode_policy: WaveletDecodePolicy

    def __init__(
        self,
        *,
        in_channels: int | Literal["scalar"],
        out_channels: int | Literal["scalar"],
        order: int = 3,
        levels: int = 3,
        boundary: WaveletBoundary = "periodization",
        width: int = 64,
        depth: int = 4,
        source_key: str | None = None,
        activation: Callable[[Array], Array] = jnn.gelu,
        key: PRNGKey = DOC_KEY0,
        decode_policy: WaveletDecodePolicy | None = None,
    ) -> None:
        self.transform = AlpertMultiwaveletTransform(
            order=order, levels=levels, boundary=boundary
        )
        self.in_channels = _get_size(in_channels)
        self.out_channels = _get_size(out_channels)
        self.width = int(width)
        self.depth = int(depth)
        self.source_key = source_key
        self.activation = activation
        self.in_size = in_channels
        self.out_size = out_channels
        self.decode_policy = (
            WaveletDecodePolicy() if decode_policy is None else decode_policy
        )
        if not isinstance(self.decode_policy, WaveletDecodePolicy):
            raise TypeError("decode_policy must be WaveletDecodePolicy.")
        if min(self.in_channels, self.out_channels, self.width, self.depth) <= 0:
            raise ValueError("Multiwavelet operator dimensions must be positive.")
        keys = jr.split(key, 2 * self.depth + 2)
        self.lift = Linear(
            in_size=self.in_channels,
            out_size=self.width,
            activation=None,
            key=keys[0],
        )
        self.multiwavelet_mixers = tuple(
            _MultiwaveletSubbandMixer1D(
                self.transform,
                in_channels=self.width,
                out_channels=self.width,
                key=keys[1 + index],
            )
            for index in range(self.depth)
        )
        self.pointwise_layers = tuple(
            Linear(
                in_size=self.width,
                out_size=self.width,
                activation=None,
                key=keys[1 + self.depth + index],
            )
            for index in range(self.depth)
        )
        self.projection = Linear(
            in_size=self.width,
            out_size=self.out_channels,
            activation=None,
            key=keys[-1],
        )

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_key is not None:
            return batch.function_input(self.source_key)
        if len(batch.inputs) != 1:
            raise ValueError(
                "MultiwaveletOperator requires source_key for multiple inputs."
            )
        return batch.function_input(next(iter(batch.inputs)))

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        source = self._source(batch)
        query = batch.require_single_query()
        spatial_shape = _validate_tensor_grid(
            source,
            query,
            1,
            (self.transform.boundary,),
        )
        values = _grid_values(source, batch.case_shape, self.in_channels, spatial_shape)
        source_mask = source.mask_array(case_shape=batch.case_shape)
        hidden = self.lift(values * source_mask[..., None], key=fold_in_eval_key(key, 0))
        for index, (mixer, pointwise) in enumerate(
            zip(self.multiwavelet_mixers, self.pointwise_layers, strict=True)
        ):
            coefficients = self.transform.analysis(hidden)
            wavelet_update = self.transform.synthesis(mixer(coefficients))
            update = wavelet_update + pointwise(
                hidden, key=fold_in_eval_key(key, 2 * index + 1)
            )
            hidden = self.activation(hidden + update)
        source_output = self.projection(
            hidden,
            key=fold_in_eval_key(key, 2 * self.depth + 1),
        )
        output = _decode_multiwavelet_queries(
            source_output,
            source,
            query,
            batch.case_shape,
            self.transform.order,
        )
        return output[..., 0] if self.out_size == "scalar" else output

    def __call__(
        self,
        x: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if not isinstance(x, OperatorBatch):
            raise TypeError("MultiwaveletOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(x, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Cell-local Lagrange polynomials jump across multiwavelet cells.
        decoder = DerivativeRegularity.piecewise_polynomial(
            continuity=-1, degree_bound=self.transform.order - 1
        )
        return _grid_regularity(self, decoder)


register_artifact_value(
    "phydrax.operator.internal:WaveletResourcePolicy",
    WaveletResourcePolicy,
)
register_artifact_value(
    "phydrax.operator.internal:WaveletSubbandMixerND",
    _WaveletSubbandMixerND,
)
register_artifact_value(
    "phydrax.operator.internal:MultiwaveletSubbandMixer1D",
    _MultiwaveletSubbandMixer1D,
)
register_artifact_value(
    "phydrax.operator.internal:WaveletDecodePolicy",
    WaveletDecodePolicy,
)


__all__ = [
    "MultiwaveletOperator",
    "WaveletDecodePolicy",
    "WaveletResourcePolicy",
    "WaveletNeuralOperator",
]
