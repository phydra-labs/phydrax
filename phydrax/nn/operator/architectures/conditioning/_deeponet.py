#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from math import prod
from typing import Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from phydrax._differentiation import DerivativeRegularity
from phydrax._frozendict import frozendict
from phydrax._model import AbstractArrayModel, register_artifact_value
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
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
            assert query.coordinates is not None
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


def _deeponet_contract(model: DeepONet) -> ConfiguredOperatorContract:
    from phydrax.nn.operator.catalog import operator_architecture_contract

    contract = operator_architecture_contract(model.operator_architecture)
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

    operator_architecture = "DeepONet"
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
            return result / jnp.sqrt(float(len(encoded)))
        if self.fusion == "product":
            result = encoded[0]
            for value in encoded[1:]:
                result = result * value
            return result

        branch_mixer = self.branch_mixer
        assert branch_mixer is not None
        concatenated = jnp.concatenate(encoded, axis=-1)
        shape = concatenated.shape[:-1]
        flat = concatenated.reshape((-1, concatenated.shape[-1]))
        mixed = jax.vmap(lambda value: branch_mixer(value, key=keys[-1]))(flat)
        return jnp.asarray(mixed).reshape(shape + (self.latent_size,))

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
        coordinates = _query_coordinates(query, self.coord_dim, case_shape)
        flat = coordinates.reshape((-1, self.coord_dim))
        if self.query_chunk_size is None:
            evaluated = jax.vmap(lambda point: trunk(point, key=key))(flat)
        else:
            chunks = []
            for start in range(0, flat.shape[0], self.query_chunk_size):
                chunk = flat[start : start + self.query_chunk_size]
                chunks.append(jax.vmap(lambda point: trunk(point, key=key))(chunk))
            evaluated = jnp.concatenate(chunks, axis=0)
        return jnp.asarray(evaluated).reshape(
            case_shape + query.sample_shape + (_get_size(self.out_size), self.latent_size)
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
        trunk = self.trunk
        if isinstance(trunk, PODBasis):
            output = trunk.decode(coefficients, query, case_shape=batch.case_shape)
        else:
            basis = self._trunk_basis(query, batch.case_shape, key=trunk_key)
            coefficient_shape = (
                batch.case_shape + (1,) * len(query.sample_shape) + (1, self.latent_size)
            )
            output = jnp.sum(basis * coefficients.reshape(coefficient_shape), axis=-1)
        if isinstance(trunk, AbstractBasisTrunk):
            output = output + trunk.evaluate_offset(
                batch.require_single_query(),
                case_shape=batch.case_shape,
                key=trunk_key,
            )
        if self.bias is not None:
            output = output + self.bias
        output = (
            output
            * batch.require_single_query().mask_array(case_shape=batch.case_shape)[
                ..., None
            ]
        )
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
