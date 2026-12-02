#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from math import prod
from typing import ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

import phydrax.ein as ein
from phydrax._differentiation import DerivativeRegularity
from phydrax._frozendict import frozendict
from phydrax._model import AbstractArrayModel, register_artifact_value
from phydrax._strict import StrictModule
from phydrax._trainable import fixed_field, NonTrainableState
from phydrax.nn._contracts import (
    AFFINE,
    compose_regularity,
    model_regularity,
    product_regularity,
    sum_regularity,
)
from phydrax.nn._keys import EvalKey, split_eval_key
from phydrax.nn._utils import _get_size
from phydrax.nn.operator.capabilities import ConfiguredOperatorContract
from phydrax.nn.operator.data import FunctionSamples, OperatorAxis, OperatorBatch
from phydrax.nn.operator.engine import AbstractOperatorModel

from .....typing import parse


BranchFusion: TypeAlias = Literal["sum", "product", "concat"]


def _query_coordinates(
    query: FunctionSamples,
    coord_dim: int,
    case_shape: tuple[int, ...],
    /,
) -> Array:
    coordinates = query.coordinates_array(case_shape=case_shape)
    if coordinates.shape[-1] != int(coord_dim):
        raise ValueError(
            f"Expected query coordinate dimension {coord_dim}, got {coordinates.shape[-1]}."
        )
    return coordinates


def _sample_coordinates(
    samples: FunctionSamples,
    case_shape: tuple[int, ...],
    /,
) -> Array:
    if not samples.axes and samples.coordinates is None:
        raise ValueError(
            "Variable-sensor branch encoding requires source coordinates or axes."
        )
    return samples.coordinates_array(case_shape=case_shape)


class AbstractBranchEncoder(StrictModule):
    latent_size: eqx.AbstractVar[int]

    @abstractmethod
    def __call__(
        self,
        samples: FunctionSamples,
        /,
        *,
        case_ndim: int,
        key: EvalKey = None,
    ) -> Array:
        raise NotImplementedError

    def _value_regularity(self) -> DerivativeRegularity | None:
        """Declared regularity of the latent coefficients (`None`: undeclared)."""
        return None


class FixedBranchEncoder(AbstractBranchEncoder):
    """Compatibility encoder that flattens a fixed source discretization."""

    model: AbstractArrayModel
    latent_size: int

    def __init__(self, model: AbstractArrayModel, latent_size: int, /) -> None:
        self.model = model
        self.latent_size = int(latent_size)
        if _get_size(model.out_size) != self.latent_size:
            raise ValueError(
                f"Fixed branch model output size must match latent_size; got {model.out_size!r} and {self.latent_size}."
            )

    def __call__(
        self,
        samples: FunctionSamples,
        /,
        *,
        case_ndim: int,
        key: EvalKey = None,
    ) -> Array:
        if samples.values is None:
            raise ValueError("Branch source values cannot be None.")
        values = jnp.asarray(samples.values)
        if int(case_ndim) < 0 or int(case_ndim) > values.ndim:
            raise ValueError("Invalid case_ndim for fixed branch values.")
        case_shape = tuple(values.shape[: int(case_ndim)])
        flat = values.reshape((-1, prod(values.shape[case_ndim:])))
        encoded = jax.vmap(lambda value: self.model(value, key=key))(flat)
        return jnp.asarray(encoded).reshape(case_shape + (self.latent_size,))

    def _value_regularity(self) -> DerivativeRegularity | None:
        return model_regularity(self.model)


class IntegralBranchEncoder(AbstractBranchEncoder):
    """Permutation-invariant, quadrature-aware variable-sensor branch encoder."""

    feature_model: AbstractArrayModel
    mixer: AbstractArrayModel | None
    latent_size: int
    value_channels: int
    coord_dim: int
    normalize: bool

    def __init__(
        self,
        *,
        feature_model: AbstractArrayModel,
        latent_size: int,
        value_channels: int | Literal["scalar"] = "scalar",
        coord_dim: int,
        mixer: AbstractArrayModel | None = None,
        normalize: bool = False,
    ) -> None:
        self.feature_model = feature_model
        self.mixer = mixer
        self.latent_size = int(latent_size)
        self.value_channels = _get_size(value_channels)
        self.coord_dim = int(coord_dim)
        self.normalize = bool(normalize)
        if self.latent_size <= 0 or self.coord_dim <= 0:
            raise ValueError("latent_size and coord_dim must be positive.")
        expected_input = self.value_channels + self.coord_dim
        if _get_size(feature_model.in_size) != expected_input:
            raise ValueError(
                f"feature_model.in_size must be {expected_input}; got {feature_model.in_size!r}."
            )
        if _get_size(feature_model.out_size) != self.latent_size:
            raise ValueError("feature_model.out_size must match latent_size.")
        if mixer is not None and (
            _get_size(mixer.in_size) != self.latent_size
            or _get_size(mixer.out_size) != self.latent_size
        ):
            raise ValueError("Integral branch mixer must map latent_size to latent_size.")

    def __call__(
        self,
        samples: FunctionSamples,
        /,
        *,
        case_ndim: int,
        key: EvalKey = None,
    ) -> Array:
        if samples.values is None:
            raise ValueError("Branch source values cannot be None.")
        values = jnp.asarray(samples.values)
        sample_shape = samples.sample_shape
        if not sample_shape:
            raise ValueError("IntegralBranchEncoder requires a sampled source geometry.")
        sample_ndim = len(sample_shape)
        if tuple(values.shape[case_ndim : case_ndim + sample_ndim]) != sample_shape:
            raise ValueError(
                "Branch values do not contain the source sample shape after case axes."
            )
        case_shape = tuple(values.shape[:case_ndim])
        trailing = values.shape[case_ndim + sample_ndim :]
        if not trailing:
            values = values[..., None]
        elif tuple(trailing) != (self.value_channels,):
            raise ValueError(
                f"Expected {self.value_channels} value channels, got trailing shape {trailing}."
            )

        coordinates = _sample_coordinates(samples, case_shape)
        features = jnp.concatenate((values, coordinates), axis=-1)
        flattened = features.reshape((-1, self.value_channels + self.coord_dim))
        point_features = jax.vmap(lambda feature: self.feature_model(feature, key=key))(
            flattened
        )
        point_features = jnp.asarray(point_features).reshape(
            case_shape + sample_shape + (self.latent_size,)
        )

        weights = samples.weights(
            normalized=self.normalize,
            case_shape=case_shape,
        )
        weighted = point_features * weights[..., None]
        sample_axes = tuple(range(len(case_shape), len(case_shape) + len(sample_shape)))
        encoded = jnp.sum(weighted, axis=sample_axes)
        mixer = self.mixer
        if mixer is None:
            return encoded
        flat_cases = encoded.reshape((-1, self.latent_size))
        mixed = jax.vmap(lambda value: mixer(value, key=key))(flat_cases)
        return jnp.asarray(mixed).reshape(case_shape + (self.latent_size,))

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Quadrature weights are fixed source geometry, so the reduction is linear.
        return compose_regularity(
            model_regularity(self.feature_model),
            AFFINE,
            AFFINE if self.mixer is None else model_regularity(self.mixer),
        )


class AbstractBasisTrunk(StrictModule):
    """Coordinate basis evaluator consumed by the shared DeepONet decoder."""

    latent_size: eqx.AbstractVar[int]
    out_size: eqx.AbstractVar[int | Literal["scalar"]]

    @property
    @abstractmethod
    def requires_fixed_query(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        query: FunctionSamples,
        /,
        *,
        case_shape: tuple[int, ...] = (),
        key: EvalKey = None,
    ) -> Array:
        raise NotImplementedError

    @abstractmethod
    def evaluate_offset(
        self,
        query: FunctionSamples,
        /,
        *,
        case_shape: tuple[int, ...] = (),
        key: EvalKey = None,
    ) -> Array:
        raise NotImplementedError

    def _value_regularity(self) -> DerivativeRegularity | None:
        """Declared regularity of the basis in the query (`None`: undeclared)."""
        return None


def _prepare_pod_output_layout(
    basis: Array,
    latent_size: int,
    out_size: int | Literal["scalar"],
    offset: Array | None,
    /,
) -> tuple[Array, Array, bool]:
    out_count = _get_size(out_size)
    if (
        out_size == "scalar"
        and basis.shape[-2:] != (1, latent_size)
        and basis.shape[-1:] == (latent_size,)
    ):
        basis = basis[..., None, :]
    if basis.shape[-2:] != (out_count, latent_size):
        raise ValueError(
            f"POD basis must end in (out_size, latent_size); got {basis.shape}."
        )
    if offset is None:
        return basis, jnp.zeros(basis.shape[:-1], dtype=basis.dtype), False
    offset_ = jnp.asarray(offset, dtype=basis.dtype)
    if out_size == "scalar" and offset_.shape == basis.shape[:-2]:
        offset_ = offset_[..., None]
    if offset_.shape != basis.shape[:-1]:
        raise ValueError(
            "POD spatial mean must have sample_shape + (out_size,); got "
            f"{offset_.shape} for basis {basis.shape}."
        )
    return basis, offset_, True


def _validate_pod_fit_layout(
    query_layout: FunctionSamples | None,
    sample_shape: tuple[int, ...],
    /,
) -> None:
    if query_layout is not None and query_layout.sample_shape != sample_shape:
        raise ValueError(
            "POD query layout sample shape must match the basis; got "
            f"{query_layout.sample_shape} and {sample_shape}."
        )
    if query_layout is not None and query_layout.geometry_case_shape:
        raise ValueError("POD query layouts must be shared rather than case-dependent.")


def _prepare_pod_feature_geometry(
    basis: Array,
    feature_scale: Array | None,
    feature_support: Array | None,
    /,
) -> tuple[Array, Array]:
    scale = (
        jnp.ones(basis.shape[:-1], dtype=basis.real.dtype)
        if feature_scale is None
        else jnp.asarray(feature_scale, dtype=basis.real.dtype)
    )
    support = (
        jnp.ones(basis.shape[:-1], dtype=jnp.bool_)
        if feature_support is None
        else jnp.asarray(feature_support, dtype=jnp.bool_)
    )
    if scale.shape != basis.shape[:-1] or support.shape != basis.shape[:-1]:
        raise ValueError("POD feature scale and support must match the output layout.")
    scale = eqx.error_if(
        scale,
        jnp.any(~jnp.isfinite(scale) | (scale <= 0.0)),
        "POD feature scales must be finite and strictly positive.",
    )
    return scale, support


def _prepare_pod_query_geometry(
    query_layout: FunctionSamples | None,
    geometry_fingerprint: str | None,
    /,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[bool, ...],
    int | None,
    tuple[Array, ...],
    Array | None,
    Array | None,
    str | None,
]:
    if query_layout is None:
        return (), (), (), None, (), None, None, geometry_fingerprint
    axis_names = tuple(axis.name for axis in query_layout.axes)
    axis_bases = tuple(axis.basis for axis in query_layout.axes)
    axis_periodic = tuple(axis.periodic for axis in query_layout.axes)
    coordinate_dimension = (
        None if query_layout.coordinates is None else query_layout.coordinates.shape[-1]
    )
    axis_nodes = tuple(axis.nodes for axis in query_layout.axes)
    coordinates = query_layout.coordinates
    weights = query_layout.weights(case_shape=())
    fingerprint = (
        query_layout.geometry_fingerprint()
        if geometry_fingerprint is None
        else geometry_fingerprint
    )
    return (
        axis_names,
        axis_bases,
        axis_periodic,
        coordinate_dimension,
        axis_nodes,
        coordinates,
        weights,
        fingerprint,
    )


class PODBasis(AbstractBasisTrunk, NonTrainableState):
    """Fixed affine reduced output decoder for POD-DeepONet.

    ``offset`` is the fitted spatial mean, not the output-channel bias. The
    ordinary constructor accepts physical values; an explicit feature scale
    identifies already-weighted values from native POD fitting. Physical values
    are derived from one weighted basis, never retained as a second mutable copy.
    Query metadata prevents silently changing the scientific output geometry.
    """

    weighted_values: Array
    feature_scale: Array
    feature_support: Array
    offset: Array
    latent_size: int
    out_size: int | Literal["scalar"]
    has_offset: bool
    query_axis_names: tuple[str, ...]
    query_axis_bases: tuple[str, ...]
    query_axis_periodic: tuple[bool, ...]
    query_coordinate_dimension: int | None
    query_axis_nodes: tuple[Array, ...]
    query_coordinates: Array | None
    query_weights: Array | None
    geometry_fingerprint: str | None

    def __init__(
        self,
        values: Array,
        /,
        *,
        latent_size: int,
        out_size: int | Literal["scalar"] = "scalar",
        offset: Array | None = None,
        query_layout: FunctionSamples | None = None,
        geometry_fingerprint: str | None = None,
        feature_scale: Array | None = None,
        feature_support: Array | None = None,
    ) -> None:
        basis = jnp.asarray(values)
        latent_size_ = int(latent_size)
        basis, offset_, has_offset = _prepare_pod_output_layout(
            basis, latent_size_, out_size, offset
        )
        _validate_pod_fit_layout(query_layout, basis.shape[:-2])
        scale, support = _prepare_pod_feature_geometry(
            basis, feature_scale, feature_support
        )
        (
            axis_names,
            axis_bases,
            axis_periodic,
            coordinate_dimension,
            axis_nodes,
            coordinates,
            weights,
            fingerprint,
        ) = _prepare_pod_query_geometry(query_layout, geometry_fingerprint)
        self.latent_size = latent_size_
        self.out_size = out_size
        self.weighted_values = basis
        self.feature_scale = scale
        self.feature_support = support
        self.offset = offset_
        self.has_offset = has_offset
        self.query_axis_names = axis_names
        self.query_axis_bases = axis_bases
        self.query_axis_periodic = axis_periodic
        self.query_coordinate_dimension = coordinate_dimension
        self.query_axis_nodes = axis_nodes
        self.query_coordinates = coordinates
        self.query_weights = weights
        self.geometry_fingerprint = fingerprint

    @property
    def values(self) -> Array:
        """Physical decoder derived from the current authoritative weighted basis."""
        return jnp.where(
            self.feature_support[..., None],
            self.weighted_values / self.feature_scale[..., None],
            0,
        )

    @property
    def requires_fixed_query(self) -> bool:
        return True

    def validate_query_layout(self, query: FunctionSamples, /) -> None:
        if self.weighted_values.shape[:-2] != query.sample_shape:
            raise ValueError(
                "POD basis sample shape must match the query sample shape; got "
                f"{self.weighted_values.shape[:-2]} and {query.sample_shape}."
            )
        self._validate_query_axes(query)
        self._validate_query_geometry(query)

    def _validate_query_axes(self, query: FunctionSamples, /) -> None:
        if self.query_axis_names and (
            tuple(axis.name for axis in query.axes) != self.query_axis_names
            or tuple(axis.basis for axis in query.axes) != self.query_axis_bases
            or tuple(axis.periodic for axis in query.axes) != self.query_axis_periodic
        ):
            raise ValueError("POD basis query axis layout does not match its fit layout.")

    def _validate_query_geometry(self, query: FunctionSamples, /) -> None:
        if self.query_coordinate_dimension is not None and (
            query.coordinates is None
            or query.coordinates.shape[-1] != self.query_coordinate_dimension
        ):
            raise ValueError(
                "POD basis point-cloud coordinate dimension does not match its fit layout."
            )
        if (
            self.query_axis_nodes
            or self.query_coordinates is not None
            or self.query_weights is not None
        ) and query.geometry_case_shape:
            raise ValueError(
                "POD basis evaluation requires one shared fixed query layout."
            )

    def _validated_query_value(
        self,
        value: Array,
        query: FunctionSamples,
        /,
    ) -> Array:
        validated = value
        if self.query_axis_nodes:
            for fitted, current in zip(
                self.query_axis_nodes, (axis.nodes for axis in query.axes), strict=True
            ):
                if fitted.shape != current.shape:
                    raise ValueError(
                        "POD query axis node shapes do not match the fit layout."
                    )
                validated = eqx.error_if(
                    validated,
                    jnp.any(fitted != current),
                    "POD query axis nodes do not match the fit layout.",
                )
        if self.query_coordinates is not None:
            if query.coordinates is None:
                raise ValueError(
                    "POD basis point-cloud coordinate dimension does not match its fit layout."
                )
            if self.query_coordinates.shape != query.coordinates.shape:
                raise ValueError(
                    "POD point coordinates do not have the fitted query shape."
                )
            validated = eqx.error_if(
                validated,
                jnp.any(self.query_coordinates != query.coordinates),
                "POD point coordinates do not match the fit layout.",
            )
        if self.query_weights is not None:
            current_weights = query.weights(case_shape=())
            if self.query_weights.shape != current_weights.shape:
                raise ValueError("POD query weights do not have the fitted layout shape.")
            validated = eqx.error_if(
                validated,
                jnp.any(self.query_weights != current_weights),
                "POD query quadrature or mask does not match the fit layout.",
            )
        return validated

    def evaluate(
        self,
        query: FunctionSamples,
        /,
        *,
        case_shape: tuple[int, ...] = (),
        key: EvalKey = None,
    ) -> Array:
        del key
        self.validate_query_layout(query)
        values = self._validated_query_value(self.values, query)
        return jnp.broadcast_to(
            values,
            case_shape + values.shape,
        )

    def evaluate_offset(
        self,
        query: FunctionSamples,
        /,
        *,
        case_shape: tuple[int, ...] = (),
        key: EvalKey = None,
    ) -> Array:
        del key
        self.validate_query_layout(query)
        offset = self._validated_query_value(self.offset, query)
        return jnp.broadcast_to(offset, case_shape + offset.shape)

    def decode(
        self,
        coefficients: Array,
        query: FunctionSamples,
        /,
        *,
        case_shape: tuple[int, ...] = (),
    ) -> Array:
        """Contract before physical scaling, without materializing a physical basis."""
        self.validate_query_layout(query)
        weighted = self._validated_query_value(self.weighted_values, query)
        shape = case_shape + (1,) * len(query.sample_shape) + (1, self.latent_size)
        output = jnp.sum(weighted * coefficients.reshape(shape), axis=-1)
        return jnp.where(self.feature_support, output / self.feature_scale, 0)

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Basis and offset are fixed values on the validated fit layout.
        return DerivativeRegularity.smooth(degree_bound=0)


def _fused_branch_regularity(
    branches: Mapping[str, AbstractBranchEncoder],
    fusion: BranchFusion,
    branch_mixer: object | None,
    /,
) -> DerivativeRegularity | None:
    encoded = tuple(encoder._value_regularity() for encoder in branches.values())
    if fusion == "sum":
        return sum_regularity(encoded)
    if fusion == "product":
        return product_regularity(encoded)
    return compose_regularity(sum_regularity(encoded), model_regularity(branch_mixer))


def _normalize_context_coordinates(coordinates: Array, /) -> Array:
    coords = jnp.asarray(coordinates)
    if jnp.issubdtype(coords.dtype, jnp.floating):
        return coords
    return coords.astype(jnp.float64)


def _contract_shared_basis(
    coefficients: Array,
    shared_basis: Array,
    case_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    out_count: int,
    latent_size: int,
    /,
) -> Array:
    dtype = jnp.result_type(coefficients.dtype, shared_basis.dtype)
    flat_coefficients = coefficients.astype(dtype).reshape((-1, latent_size))
    flat_basis = shared_basis.astype(dtype).reshape((-1, out_count, latent_size))
    contracted = ein.contract("cl,qol->cqo", flat_coefficients, flat_basis)
    return contracted.reshape(case_shape + sample_shape + (out_count,))


def _evaluate_array_trunk_points(
    trunk: AbstractArrayModel,
    coordinates: Array,
    *,
    coord_dim: int,
    out_size: int | Literal["scalar"],
    latent_size: int,
    query_chunk_size: int | None,
    key: EvalKey,
) -> Array:
    flat = coordinates.reshape((-1, coord_dim))
    if query_chunk_size is None:
        evaluated = jax.vmap(lambda point: trunk(point, key=key))(flat)
    else:
        chunks = []
        for start in range(0, flat.shape[0], query_chunk_size):
            chunk = flat[start : start + query_chunk_size]
            chunks.append(jax.vmap(lambda point: trunk(point, key=key))(chunk))
        evaluated = jnp.concatenate(chunks, axis=0)
    return jnp.asarray(evaluated).reshape(
        coordinates.shape[:-1] + (_get_size(out_size), latent_size)
    )


def _add_broadcast_bias(output: Array, bias: Array | None, /) -> Array:
    if bias is None:
        return output
    target_dtype = jnp.result_type(output.dtype, bias.dtype)
    return output.astype(target_dtype) + jnp.broadcast_to(
        bias.astype(target_dtype),
        output.shape,
    )


def _decode_shared_array_trunk(
    trunk: AbstractArrayModel,
    bias: Array | None,
    coefficients: Array,
    coordinates: Array,
    case_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    *,
    coord_dim: int,
    latent_size: int,
    out_size: int | Literal["scalar"],
    query_chunk_size: int | None,
    key: EvalKey,
) -> Array:
    out_count = _get_size(out_size)
    shared_basis = _evaluate_array_trunk_points(
        trunk,
        coordinates,
        coord_dim=coord_dim,
        out_size=out_size,
        latent_size=latent_size,
        query_chunk_size=query_chunk_size,
        key=key,
    )
    output = _contract_shared_basis(
        coefficients,
        shared_basis,
        case_shape,
        sample_shape,
        out_count,
        latent_size,
    )
    output = _add_broadcast_bias(output, bias)
    if out_size == "scalar":
        return output[..., 0]
    return output


def _decode_with_trunk(
    trunk: AbstractArrayModel | AbstractBasisTrunk,
    bias: Array | None,
    coefficients: Array,
    query: FunctionSamples,
    case_shape: tuple[int, ...],
    *,
    coord_dim: int,
    latent_size: int,
    out_size: int | Literal["scalar"],
    query_chunk_size: int | None,
    key: EvalKey,
) -> Array:
    cases = tuple(case_shape)
    coeff = jnp.asarray(coefficients)
    expected = cases + (latent_size,)
    if tuple(coeff.shape) != expected:
        raise ValueError(
            f"Encoded branch coefficients must have shape {expected}; got {coeff.shape}."
        )
    out_count = _get_size(out_size)
    if isinstance(trunk, PODBasis):
        output = trunk.decode(coeff, query, case_shape=cases)
    elif not query.geometry_case_shape:
        if isinstance(trunk, AbstractBasisTrunk):
            shared_basis = trunk.evaluate(query, case_shape=(), key=key)
        else:
            shared_basis = _evaluate_array_trunk_points(
                trunk,
                _query_coordinates(query, coord_dim, ()),
                coord_dim=coord_dim,
                out_size=out_size,
                latent_size=latent_size,
                query_chunk_size=query_chunk_size,
                key=key,
            )
        output = _contract_shared_basis(
            coeff,
            shared_basis,
            cases,
            query.sample_shape,
            out_count,
            latent_size,
        )
    else:
        if isinstance(trunk, AbstractBasisTrunk):
            basis = trunk.evaluate(query, case_shape=cases, key=key)
        else:
            basis = _evaluate_array_trunk_points(
                trunk,
                _query_coordinates(query, coord_dim, cases),
                coord_dim=coord_dim,
                out_size=out_size,
                latent_size=latent_size,
                query_chunk_size=query_chunk_size,
                key=key,
            )
        coefficient_shape = cases + (1,) * len(query.sample_shape) + (1, latent_size)
        dtype = jnp.result_type(basis.dtype, coeff.dtype)
        output = jnp.sum(
            basis.astype(dtype)
            * jnp.broadcast_to(
                coeff.astype(dtype).reshape(coefficient_shape), basis.shape
            ),
            axis=-1,
        )
    if isinstance(trunk, AbstractBasisTrunk):
        offset = trunk.evaluate_offset(
            query,
            case_shape=cases,
            key=key,
        )
        target_dtype = jnp.result_type(output.dtype, offset.dtype)
        output = output.astype(target_dtype) + jnp.broadcast_to(
            offset.astype(target_dtype),
            output.shape,
        )
    output = _add_broadcast_bias(output, bias)
    mask = jnp.broadcast_to(
        query.mask_array(case_shape=cases)[..., None],
        output.shape,
    )
    output = jnp.where(mask, output, jnp.zeros_like(output))
    if out_size == "scalar":
        return output[..., 0]
    return output


@final
class _PreparedDeepONetPointContext(StrictModule):
    """Differentiable point evaluator bound to precomputed DeepONet encodings."""

    trunk: AbstractArrayModel | AbstractBasisTrunk
    bias: Array | None
    coefficients: Array
    coord_dim: int = eqx.field(static=True)
    latent_size: int = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)
    query_chunk_size: int | None = eqx.field(static=True)
    case_shape: tuple[int, ...] = eqx.field(static=True)
    trunk_key: EvalKey = fixed_field()

    def __init__(
        self,
        *,
        trunk: AbstractArrayModel | AbstractBasisTrunk,
        bias: Array | None,
        coefficients: Array,
        coord_dim: int,
        latent_size: int,
        out_size: int | Literal["scalar"],
        query_chunk_size: int | None,
        case_shape: tuple[int, ...],
        trunk_key: EvalKey,
    ) -> None:
        self.trunk = trunk
        self.bias = bias
        self.coefficients = coefficients
        self.coord_dim = coord_dim
        self.latent_size = latent_size
        self.out_size = out_size
        self.query_chunk_size = query_chunk_size
        self.case_shape = tuple(case_shape)
        self.trunk_key = trunk_key

    def __call__(self, coordinates: Array, /) -> Array:
        coords = _normalize_context_coordinates(coordinates)
        if coords.ndim < 1 or coords.shape[-1] != self.coord_dim:
            raise ValueError(
                f"Expected coordinates with trailing size {self.coord_dim}; "
                f"got shape {coords.shape}."
            )
        point_shape = tuple(coords.shape[:-1])
        flat_coords = coords.reshape((-1, self.coord_dim))
        if not isinstance(self.trunk, AbstractBasisTrunk):
            output = _decode_shared_array_trunk(
                self.trunk,
                self.bias,
                self.coefficients,
                flat_coords,
                self.case_shape,
                (flat_coords.shape[0],),
                coord_dim=self.coord_dim,
                latent_size=self.latent_size,
                out_size=self.out_size,
                query_chunk_size=self.query_chunk_size,
                key=self.trunk_key,
            )
        else:
            query = FunctionSamples(
                values=None,
                coordinates=flat_coords,
                dtype=flat_coords.dtype,
            )
            output = _decode_with_trunk(
                self.trunk,
                self.bias,
                self.coefficients,
                query,
                self.case_shape,
                coord_dim=self.coord_dim,
                latent_size=self.latent_size,
                out_size=self.out_size,
                query_chunk_size=self.query_chunk_size,
                key=self.trunk_key,
            )
        channel_shape = () if self.out_size == "scalar" else (_get_size(self.out_size),)
        return output.reshape(self.case_shape + point_shape + channel_shape)


def _deeponet_contract(model: DeepONet) -> ConfiguredOperatorContract:
    from phydrax.nn.operator.catalog import operator_architecture_contract

    contract = operator_architecture_contract(model._declared_architecture())
    return replace(
        contract,
        capabilities=replace(
            contract.capabilities,
            requires_fixed_query=(
                model.trunk.requires_fixed_query
                if isinstance(model.trunk, AbstractBasisTrunk)
                else False
            ),
        ),
    )


class DeepONet(AbstractOperatorModel):
    """General branch-trunk neural operator with variable sensors and POD decoding.

    A mapping of branch encoders enables MIONet-style multiple functional inputs.
    ``product`` is the canonical MIONet fusion; ``sum`` and learned ``concat`` are
    available without creating separate paper-specific model stacks.
    """

    operator_architecture: ClassVar[str | None] = "DeepONet"
    _operator_contract_builder = staticmethod(_deeponet_contract)

    branch: AbstractArrayModel | None
    branches: frozendict[str, AbstractBranchEncoder]
    branch_mixer: AbstractArrayModel | None
    fusion: BranchFusion
    trunk: AbstractArrayModel | AbstractBasisTrunk
    latent_size: int
    coord_dim: int
    out_size: int | Literal["scalar"]
    in_size: int | Literal["scalar"]
    source_key: str | None
    query_chunk_size: int | None
    use_bias: bool
    bias: Array | None

    def __init__(
        self,
        *,
        branch: AbstractArrayModel
        | AbstractBranchEncoder
        | Mapping[str, AbstractArrayModel | AbstractBranchEncoder],
        trunk: AbstractArrayModel | AbstractBasisTrunk,
        coord_dim: int,
        latent_size: int,
        out_size: int | Literal["scalar"] = "scalar",
        in_size: int | Literal["scalar"] = "scalar",
        fusion: BranchFusion = "sum",
        branch_mixer: AbstractArrayModel | None = None,
        source_key: str | None = None,
        query_chunk_size: int | None = None,
        use_bias: bool = True,
    ) -> None:
        self.coord_dim = int(coord_dim)
        self.latent_size = int(latent_size)
        self.out_size = out_size
        self.in_size = in_size
        self.branch_mixer = branch_mixer
        self.source_key = source_key
        self.query_chunk_size = (
            None if query_chunk_size is None else int(query_chunk_size)
        )
        self.trunk = trunk
        self.use_bias = bool(use_bias)
        self.bias = (
            jnp.zeros((_get_size(out_size),), dtype=jnp.float64)
            if self.use_bias
            else None
        )
        if self.coord_dim <= 0 or self.latent_size <= 0:
            raise ValueError("coord_dim and latent_size must be positive.")
        if self.query_chunk_size is not None and self.query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive.")
        fusion = parse(fusion, BranchFusion, "fusion")
        self.fusion = fusion

        if isinstance(branch, Mapping):
            branch_items = tuple((str(name), encoder) for name, encoder in branch.items())
            self.branch = None
        else:
            branch_items = ((source_key or "input", branch),)
            self.branch = branch if isinstance(branch, AbstractArrayModel) else None
        if not branch_items:
            raise ValueError("DeepONet requires at least one branch encoder.")
        encoders: dict[str, AbstractBranchEncoder] = {}
        for name, encoder in branch_items:
            if isinstance(encoder, AbstractBranchEncoder):
                if encoder.latent_size != self.latent_size:
                    raise ValueError(
                        f"Branch {name!r} latent size does not match DeepONet."
                    )
                encoders[name] = encoder
            elif isinstance(encoder, AbstractArrayModel):
                encoders[name] = FixedBranchEncoder(encoder, self.latent_size)
            else:
                raise TypeError(f"Unsupported branch encoder for {name!r}.")
        self.branches = frozendict(encoders)

        if fusion == "concat":
            if branch_mixer is None:
                raise ValueError("concat fusion requires branch_mixer.")
            expected = len(self.branches) * self.latent_size
            if _get_size(branch_mixer.in_size) != expected:
                raise ValueError(f"concat branch_mixer.in_size must be {expected}.")
            if _get_size(branch_mixer.out_size) != self.latent_size:
                raise ValueError("branch_mixer.out_size must match latent_size.")
        elif branch_mixer is not None:
            raise ValueError("branch_mixer is only used by concat fusion.")

        if isinstance(trunk, AbstractBasisTrunk):
            if trunk.latent_size != self.latent_size or trunk.out_size != self.out_size:
                raise ValueError("Basis trunk sizes must match the DeepONet sizes.")
        else:
            expected_trunk_out = self.latent_size * _get_size(self.out_size)
            if _get_size(trunk.out_size) != expected_trunk_out:
                raise ValueError(
                    "trunk.out_size must be latent_size*out_size; got "
                    f"{trunk.out_size!r} but expected {expected_trunk_out}."
                )
            if _get_size(trunk.in_size) != self.coord_dim:
                raise ValueError(
                    f"trunk.in_size must match coord_dim; got {trunk.in_size!r} and {self.coord_dim}."
                )

    def _source_for_branch(
        self,
        batch: OperatorBatch,
        name: str,
        /,
    ) -> FunctionSamples:
        if name in batch.inputs:
            return batch.function_input(name)
        if len(self.branches) == 1 and len(batch.inputs) == 1:
            return batch.function_input(next(iter(batch.inputs)))
        raise KeyError(f"DeepONet branch {name!r} has no matching OperatorBatch input.")

    def encode_sources(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey,
    ) -> Array:
        keys = split_eval_key(key, len(self.branches) + 1)
        encoded = []
        for index, (name, encoder) in enumerate(self.branches.items()):
            source = self._source_for_branch(batch, name)
            encoded.append(
                encoder(
                    source,
                    case_ndim=len(batch.case_axes),
                    key=keys[index],
                )
            )
        if self.fusion == "sum":
            result = encoded[0]
            for value in encoded[1:]:
                result = result + value
            return result / jnp.sqrt(jnp.asarray(len(encoded), dtype=result.dtype))
        if self.fusion == "product":
            result = encoded[0]
            for value in encoded[1:]:
                result = result * value
            return result

        branch_mixer = self.branch_mixer
        if branch_mixer is None:
            raise ValueError("concat fusion requires branch_mixer.")
        concatenated = jnp.concatenate(encoded, axis=-1)
        shape = concatenated.shape[:-1]
        flat = concatenated.reshape((-1, concatenated.shape[-1]))
        mixed = jax.vmap(lambda value: branch_mixer(value, key=keys[-1]))(flat)
        return jnp.asarray(mixed).reshape(shape + (self.latent_size,))

    def _evaluate_trunk_points(
        self,
        coordinates: Array,
        *,
        key: EvalKey,
    ) -> Array:
        trunk = self.trunk
        if isinstance(trunk, AbstractBasisTrunk):
            raise TypeError("_evaluate_trunk_points requires an array trunk model.")
        return _evaluate_array_trunk_points(
            trunk,
            coordinates,
            coord_dim=self.coord_dim,
            out_size=self.out_size,
            latent_size=self.latent_size,
            query_chunk_size=self.query_chunk_size,
            key=key,
        )

    def _shared_trunk_basis(
        self,
        query: FunctionSamples,
        *,
        key: EvalKey,
    ) -> Array:
        coordinates = _query_coordinates(query, self.coord_dim, ())
        return self._evaluate_trunk_points(coordinates, key=key)

    def _trunk_basis(
        self,
        query: FunctionSamples,
        case_shape: tuple[int, ...],
        *,
        key: EvalKey,
    ) -> Array:
        trunk = self.trunk
        if isinstance(trunk, AbstractBasisTrunk):
            return trunk.evaluate(query, case_shape=case_shape, key=key)
        if not query.geometry_case_shape:
            shared = self._shared_trunk_basis(query, key=key)
            return jnp.broadcast_to(shared, case_shape + shared.shape)
        coordinates = _query_coordinates(query, self.coord_dim, case_shape)
        return self._evaluate_trunk_points(coordinates, key=key)

    def _decode_shared_coordinates(
        self,
        coefficients: Array,
        coordinates: Array,
        case_shape: tuple[int, ...],
        sample_shape: tuple[int, ...],
        *,
        key: EvalKey,
    ) -> Array:
        trunk = self.trunk
        if isinstance(trunk, AbstractBasisTrunk):
            raise TypeError("_decode_shared_coordinates requires an array trunk model.")
        return _decode_shared_array_trunk(
            trunk,
            self.bias,
            coefficients,
            coordinates,
            case_shape,
            sample_shape,
            coord_dim=self.coord_dim,
            latent_size=self.latent_size,
            out_size=self.out_size,
            query_chunk_size=self.query_chunk_size,
            key=key,
        )

    def decode_encoded(
        self,
        coefficients: Array,
        query: FunctionSamples,
        case_shape: tuple[int, ...],
        *,
        key: EvalKey = None,
    ) -> Array:
        return _decode_with_trunk(
            self.trunk,
            self.bias,
            coefficients,
            query,
            case_shape,
            coord_dim=self.coord_dim,
            latent_size=self.latent_size,
            out_size=self.out_size,
            query_chunk_size=self.query_chunk_size,
            key=key,
        )

    def prepare_point_context(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        field_name: str | None,
        key: EvalKey,
    ) -> _PreparedDeepONetPointContext:
        if query_name not in batch.queries:
            raise KeyError(
                f"Unknown context query {query_name!r}; expected one of {tuple(batch.queries)!r}."
            )
        if len(batch.queries) != 1:
            raise ValueError(
                f"This operator requires exactly one query branch; got {tuple(batch.queries)}."
            )
        if field_name is not None and field_name not in self.operator_output_specs:
            raise KeyError(
                f"Unknown output field {field_name!r}; expected one of {tuple(self.operator_output_specs)!r}."
            )
        branch_key, trunk_key = split_eval_key(key, 2)
        coefficients = self.encode_sources(batch, key=branch_key)
        return _PreparedDeepONetPointContext(
            trunk=self.trunk,
            bias=self.bias,
            coefficients=coefficients,
            coord_dim=self.coord_dim,
            latent_size=self.latent_size,
            out_size=self.out_size,
            query_chunk_size=self.query_chunk_size,
            case_shape=batch.case_shape,
            trunk_key=trunk_key,
        )

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        branch_key, trunk_key = split_eval_key(key, 2)
        coefficients = self.encode_sources(batch, key=branch_key)
        query = batch.require_single_query()
        return self.decode_encoded(
            coefficients,
            query,
            batch.case_shape,
            key=trunk_key,
        )

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        if isinstance(x, OperatorBatch):
            return self.__call_operator_batch__(x, key=key)
        if not isinstance(x, tuple) or len(x) < 2:
            raise ValueError("DeepONet requires a tuple input (branch_input, coords...).")
        if len(self.branches) != 1:
            raise ValueError(
                "Multi-input DeepONet evaluation requires an OperatorBatch keyed by branch."
            )

        coordinates = tuple(jnp.asarray(value) for value in x[1:])
        point_shape: tuple[int, ...] | None = None
        if (
            len(coordinates) == 1
            and coordinates[0].ndim >= 2
            and coordinates[0].shape[-1] == self.coord_dim
        ):
            points = coordinates[0]
            point_shape = tuple(points.shape[:-1])
            query = FunctionSamples(
                values=None,
                coordinates=points.reshape((-1, self.coord_dim)),
            )
        elif len(coordinates) == self.coord_dim:
            axes = tuple(
                OperatorAxis(f"axis_{index}", nodes)
                for index, nodes in enumerate(coordinates)
            )
            query = FunctionSamples(values=None, axes=axes)
        else:
            raise ValueError(
                "DeepONet coordinates must be coord_dim separate 1D axes or one "
                "point array with trailing coordinate dimension."
            )
        name = next(iter(self.branches))
        batch = OperatorBatch(
            inputs={name: FunctionSamples(values=jnp.asarray(x[0]))},
            queries={"query": query},
        )
        output = self.__call_operator_batch__(batch, key=key)
        if point_shape is not None:
            if self.out_size == "scalar":
                return output.reshape(point_shape)
            return output.reshape(point_shape + (_get_size(self.out_size),))
        return output

    def _value_regularity(self) -> DerivativeRegularity | None:
        coefficients = _fused_branch_regularity(
            self.branches, self.fusion, self.branch_mixer
        )
        trunk = (
            self.trunk._value_regularity()
            if isinstance(self.trunk, AbstractBasisTrunk)
            else model_regularity(self.trunk)
        )
        # Coefficients contract against the trunk basis; offset and bias add.
        return sum_regularity((product_regularity((coefficients, trunk)), AFFINE))


register_artifact_value(
    "phydrax.operator.internal:FixedBranchEncoder",
    FixedBranchEncoder,
)
register_artifact_value(
    "phydrax.operator.internal:IntegralBranchEncoder",
    IntegralBranchEncoder,
)
register_artifact_value(
    "phydrax.operator.internal:PODBasis",
    PODBasis,
)


__all__ = [
    "AbstractBasisTrunk",
    "AbstractBranchEncoder",
    "BranchFusion",
    "DeepONet",
    "FixedBranchEncoder",
    "IntegralBranchEncoder",
    "PODBasis",
]
