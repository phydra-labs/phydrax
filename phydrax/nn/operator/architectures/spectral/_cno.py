#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import prod
from typing import ClassVar, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax._differentiation import DerivativeRegularity
from phydrax._doc import DOC_KEY0
from phydrax._model import register_artifact_value
from phydrax._strict import StrictModule
from phydrax.nn._contracts import AFFINE, compose_regularity, sum_regularity
from phydrax.nn._dependency import OperatorDependencySupport
from phydrax.nn._keys import EvalKey
from phydrax.nn._utils import _get_size
from phydrax.nn.layers._linear import Linear
from phydrax.nn.layers._measure_convolution import (
    _AbstractMeasureNormalizedConvND,
    _measure_dependency_support,
)
from phydrax.nn.operator.capabilities import ConfiguredOperatorContract
from phydrax.nn.operator.data import (
    FunctionSamples,
    OperatorAxis,
    OperatorBasis,
    OperatorBatch,
)
from phydrax.nn.operator.engine import AbstractOperatorModel
from phydrax.signal import fourier_resample as _fourier_resample

from .....typing import parse, PRNGKey
from ._fno import _activation_regularity


CNOActivation = Literal["gelu", "silu", "tanh"]
ConvolutionAxisPolicy: TypeAlias = Literal[
    "periodic_fourier",
    "dirichlet_sine",
    "neumann_cosine",
    "polynomial",
]
_POLICY_BASIS: dict[ConvolutionAxisPolicy, OperatorBasis] = {
    "periodic_fourier": "fourier",
    "dirichlet_sine": "sine",
    "neumann_cosine": "cosine",
    "polynomial": "legendre",
}


class ConvolutionSupportPlan(StrictModule):
    """Explicit per-axis boundary/basis contract for CNO and UNO."""

    axis_policies: tuple[ConvolutionAxisPolicy, ...] = eqx.field(static=True)
    basis_identities: tuple[str, ...] = eqx.field(static=True)
    minimum_observed_mass: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        axis_policies: Sequence[ConvolutionAxisPolicy],
        /,
        *,
        basis_identities: Sequence[str] = (),
        minimum_observed_mass: float = 1.0e-8,
    ) -> None:
        policies = tuple(
            parse(policy, ConvolutionAxisPolicy, "axis_policies")
            for policy in axis_policies
        )
        if not policies:
            raise ValueError("Convolution support plan has an invalid axis policy.")
        identities = tuple(str(value) for value in basis_identities)
        if identities and len(identities) != len(policies):
            raise ValueError("basis_identities must align with axis policies.")
        threshold = float(minimum_observed_mass)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("minimum_observed_mass must be finite and positive.")
        self.axis_policies = policies
        self.basis_identities = identities
        self.minimum_observed_mass = threshold
        self.plan_id = f"convolution-support:{policies}:{identities}:{threshold}"

    @property
    def periodic(self) -> bool:
        return all(policy == "periodic_fourier" for policy in self.axis_policies)

    def validate_axes(self, axes: Sequence[OperatorAxis], /) -> None:
        if len(axes) != len(self.axis_policies):
            raise ValueError("Convolution support plan dimension does not match axes.")
        for axis, policy in zip(axes, self.axis_policies, strict=True):
            if policy == "periodic_fourier" and not axis.periodic:
                raise ValueError("Periodic Fourier convolution requires periodic axes.")
            if policy != "periodic_fourier" and axis.periodic:
                raise ValueError("Bounded convolution policies require nonperiodic axes.")


def _convolution_contract(model: CNO | UNO) -> ConfiguredOperatorContract:
    """Admit the axes declared by the model's own support plan.

    The registered capability describes the periodic Fourier configuration. A
    bounded plan keeps the uniform-spacing requirement while its own
    ``validate_axes`` owns the per-axis boundary semantics.
    """
    from phydrax.nn.operator.catalog import operator_architecture_contract

    contract = operator_architecture_contract(model._declared_architecture())
    if model.support_plan.periodic:
        return contract
    return replace(
        contract,
        capabilities=replace(contract.capabilities, axis_requirement="positive_uniform"),
    )


def _activate(name: CNOActivation, values: Array, /) -> Array:
    if name == "gelu":
        return jax.nn.gelu(values)
    if name == "silu":
        return jax.nn.silu(values)
    if name == "tanh":
        return jnp.tanh(values)
    raise ValueError("activation must be 'gelu', 'silu', or 'tanh'.")


def _prepare_grid_values(
    values: Array,
    axes: tuple[OperatorAxis, ...],
    channels: int,
    /,
) -> tuple[Array, tuple[int, ...]]:
    array = jnp.asarray(values)
    shape = tuple(axis.size for axis in axes)
    ndim = len(shape)
    if array.ndim >= ndim and tuple(array.shape[-ndim:]) == shape:
        if channels != 1:
            raise ValueError(f"Expected {channels} input channels, got scalar values.")
        array = array[..., None]
    elif array.ndim <= ndim or tuple(array.shape[-ndim - 1 : -1]) != shape:
        raise ValueError(
            f"Grid values must contain spatial shape {shape}; got {array.shape}."
        )
    if array.shape[-1] != channels:
        raise ValueError(f"Expected {channels} input channels, got {array.shape[-1]}.")
    case_shape = tuple(array.shape[: -ndim - 1])
    return array, case_shape


def _error_if_invalid(token: Array, predicate: Array, message: str, /) -> Array:
    if isinstance(predicate, jax_core.Tracer):
        return eqx.error_if(token, predicate, message)
    if bool(predicate):
        raise ValueError(message)
    return token


def _validate_periodic_fourier_axes(
    token: Array,
    axes: tuple[OperatorAxis, ...],
    dimension: int,
    /,
    *,
    owner: str,
) -> Array:
    if len(axes) != dimension:
        raise ValueError(f"{owner} expects {dimension} spatial axes.")
    checked = token
    for axis in axes:
        if axis.size < 2:
            raise ValueError(f"{owner} axes require at least two nodes.")
        if not axis.periodic:
            raise ValueError(f"{owner} requires periodic axes.")
        if axis.basis not in ("uniform", "fourier"):
            raise ValueError(f"{owner} axes require uniform or Fourier basis metadata.")
        nodes = jnp.asarray(axis.nodes)
        spacing = jnp.diff(nodes)
        checked = _error_if_invalid(
            checked,
            jnp.any(~jnp.isfinite(nodes)) | jnp.any(spacing <= 0.0),
            f"{owner} axis {axis.name!r} must contain finite, distinct, strictly ordered nodes.",
        )
        checked = _error_if_invalid(
            checked,
            jnp.logical_not(
                jnp.allclose(
                    spacing,
                    jnp.mean(spacing),
                    rtol=1e-5,
                    atol=1e-8,
                )
            ),
            f"{owner} axis {axis.name!r} must be uniformly spaced.",
        )
    return checked


def _validate_coincident_axes(
    token: Array,
    source_axes: tuple[OperatorAxis, ...],
    query_axes: tuple[OperatorAxis, ...],
    dimension: int,
    /,
    *,
    owner: str,
) -> Array:
    checked = _validate_periodic_fourier_axes(
        token,
        source_axes,
        dimension,
        owner=owner,
    )
    checked = _validate_periodic_fourier_axes(
        checked,
        query_axes,
        dimension,
        owner=owner,
    )
    for source, query in zip(source_axes, query_axes, strict=True):
        if (
            source.name != query.name
            or source.basis != query.basis
            or source.periodic != query.periodic
            or source.nodes.shape != query.nodes.shape
        ):
            raise ValueError(f"{owner} requires exactly coincident source/query axes.")
        checked = _error_if_invalid(
            checked,
            jnp.logical_not(jnp.array_equal(source.nodes, query.nodes)),
            f"{owner} requires exactly coincident source/query axis nodes.",
        )
    return checked


def _validate_support_coincident_axes(
    token: Array,
    source_axes: tuple[OperatorAxis, ...],
    query_axes: tuple[OperatorAxis, ...],
    plan: ConvolutionSupportPlan,
    /,
    *,
    owner: str,
) -> Array:
    if plan.periodic:
        return _validate_coincident_axes(
            token,
            source_axes,
            query_axes,
            len(plan.axis_policies),
            owner=owner,
        )
    plan.validate_axes(source_axes)
    plan.validate_axes(query_axes)
    checked = token
    for source, query in zip(source_axes, query_axes, strict=True):
        if (
            source.name != query.name
            or source.periodic != query.periodic
            or source.nodes.shape != query.nodes.shape
        ):
            raise ValueError(f"{owner} requires coincident prepared support axes.")
        checked = _error_if_invalid(
            checked,
            jnp.logical_not(jnp.array_equal(source.nodes, query.nodes)),
            f"{owner} requires coincident source/query nodes.",
        )
    return checked


def _coordinate_features(
    axes: tuple[OperatorAxis, ...],
    case_shape: tuple[int, ...],
    /,
) -> Array:
    sample_shape = tuple(axis.size for axis in axes)
    features = []
    for index, axis in enumerate(axes):
        phase = 2.0 * jnp.pi * jnp.arange(axis.size) / axis.size
        reshape = [1] * len(axes)
        reshape[index] = axis.size
        phase_grid = jnp.broadcast_to(jnp.reshape(phase, reshape), sample_shape)
        features.extend((jnp.sin(phase_grid), jnp.cos(phase_grid)))
    coordinates = jnp.stack(features, axis=-1)
    return jnp.broadcast_to(coordinates, case_shape + coordinates.shape)


def _dependency_on_periodic_fourier_axes(
    support: OperatorDependencySupport,
    axes: Sequence[OperatorAxis] | None,
    /,
    *,
    owner: str,
) -> OperatorDependencySupport:
    if axes is None:
        return support
    axes_value = tuple(axes)
    if support.dimension != len(axes_value):
        raise ValueError(f"{owner} dependency axes have the wrong dimension.")
    if any(not axis.periodic for axis in axes_value):
        raise ValueError(f"{owner} dependency support requires periodic axes.")
    if any(axis.basis not in ("uniform", "fourier") for axis in axes_value):
        raise ValueError(f"{owner} dependency axes require uniform or Fourier basis.")
    return support.on_axes(axes_value)


def _operator_source(batch: OperatorBatch, source_key: str | None, /) -> FunctionSamples:
    if source_key is not None:
        return batch.function_input(source_key)
    if len(batch.inputs) != 1:
        raise ValueError("source_key is required for multiple operator inputs.")
    return batch.function_input(next(iter(batch.inputs)))


class AntiAliasedConvND(_AbstractMeasureNormalizedConvND):
    """Measure-aware channels-last convolution with oversampled activation."""

    activation: CNOActivation | None
    oversample_factor: int
    extension_modes: tuple[ConvolutionAxisPolicy, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        spatial_ndim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int] = 3,
        activation: CNOActivation | None = "gelu",
        oversample_factor: int = 2,
        circular: bool = True,
        extension_modes: Sequence[ConvolutionAxisPolicy] | None = None,
        use_bias: bool = True,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        super().__init__(
            spatial_ndim=spatial_ndim,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding="SAME",
            circular=bool(circular),
            use_bias=use_bias,
            key=key,
        )
        self.activation = activation
        self.oversample_factor = int(oversample_factor)
        self.extension_modes = (
            ("periodic_fourier",) * int(spatial_ndim)
            if extension_modes is None
            else tuple(extension_modes)
        )
        if len(self.extension_modes) != int(spatial_ndim):
            raise ValueError("extension_modes must match spatial_ndim.")
        if self.oversample_factor < 1:
            raise ValueError("oversample_factor must be at least one.")

        # Preserve CNO's existing initialization while changing only its measure
        # semantics.
        weight_key, _ = jr.split(key)
        scale = 1.0 / jnp.sqrt(float(prod(self.kernel_size) * self.in_channels))
        self.weight = scale * jr.normal(
            weight_key,
            shape=self.kernel_size + (self.in_channels, self.out_channels),
        )
        if use_bias:
            self.bias = jnp.zeros((self.out_channels,), dtype=jnp.float64)

    def dependency_support(
        self,
        axes: Sequence[OperatorAxis] | None = None,
        /,
    ) -> OperatorDependencySupport:
        support = _measure_dependency_support(self)
        if self.activation is not None and self.oversample_factor > 1:
            support = OperatorDependencySupport.global_(
                self.spatial_ndim,
                evidence="exact",
            )
        if not self.circular:
            return support
        return _dependency_on_periodic_fourier_axes(
            support,
            axes,
            owner="AntiAliasedConvND",
        )

    def __call__(
        self,
        values: Array,
        /,
        *,
        source_mask: ArrayLike | None = None,
        target_mask: ArrayLike | None = None,
        quadrature: ArrayLike | None = None,
    ) -> Array:
        original_shape = tuple(jnp.asarray(values).shape[-self.spatial_ndim - 1 : -1])
        halos = tuple(size // 2 for size in self.kernel_size)

        def extend(array: ArrayLike, *, channels: bool, signed: bool) -> Array:
            result = jnp.asarray(array)
            start = result.ndim - self.spatial_ndim - (1 if channels else 0)
            for local_axis, (width, mode) in enumerate(
                zip(halos, self.extension_modes, strict=True)
            ):
                if self.circular or width == 0:
                    continue
                pads = [(0, 0)] * result.ndim
                pads[start + local_axis] = (width, width)
                if mode in ("neumann_cosine", "dirichlet_sine"):
                    result = jnp.pad(result, pads, mode="reflect")
                    # Only field values carry the odd Dirichlet extension; the
                    # physical measure and support mask reflect evenly.
                    if mode == "dirichlet_sine" and signed:
                        sign = jnp.ones(
                            (result.shape[start + local_axis],),
                            dtype=result.dtype,
                        )
                        sign = sign.at[:width].set(-1)
                        sign = sign.at[-width:].set(-1)
                        shape = [1] * result.ndim
                        shape[start + local_axis] = sign.size
                        result = result * sign.reshape(tuple(shape))
                else:
                    result = jnp.pad(result, pads, mode="constant")
            return result

        extended_values = extend(values, channels=True, signed=True)
        extended_mask = (
            None
            if source_mask is None
            else extend(
                jnp.asarray(source_mask, dtype=jnp.bool_), channels=False, signed=False
            )
        )
        extended_quadrature = (
            None
            if quadrature is None
            else extend(quadrature, channels=False, signed=False)
        )
        output = super().__call__(
            extended_values,
            source_mask=extended_mask,
            target_mask=None,
            quadrature=extended_quadrature,
        )
        if not self.circular:
            start = output.ndim - self.spatial_ndim - 1
            slices = [slice(None)] * output.ndim
            for local_axis, (width, size) in enumerate(
                zip(halos, original_shape, strict=True)
            ):
                slices[start + local_axis] = slice(width, width + size)
            output = output[tuple(slices)]
        if self.activation is not None:
            shape = tuple(output.shape[-self.spatial_ndim - 1 : -1])
            spatial_axes = tuple(
                range(output.ndim - self.spatial_ndim - 1, output.ndim - 1)
            )
            if self.oversample_factor == 1:
                output = _activate(self.activation, output)
            else:
                fine_shape = tuple(self.oversample_factor * size for size in shape)
                if self.circular:
                    fine = _fourier_resample(
                        output,
                        fine_shape,
                        axes=spatial_axes,
                    )
                    output = _fourier_resample(
                        _activate(self.activation, fine),
                        shape,
                        axes=spatial_axes,
                    )
                else:
                    fine_full = (
                        output.shape[: -self.spatial_ndim - 1]
                        + fine_shape
                        + (output.shape[-1],)
                    )
                    fine = jax.image.resize(output, fine_full, method="linear")
                    coarse_full = (
                        fine.shape[: -self.spatial_ndim - 1] + shape + (fine.shape[-1],)
                    )
                    output = jax.image.resize(
                        _activate(self.activation, fine),
                        coarse_full,
                        method="linear",
                    )
        if target_mask is not None:
            output = jnp.where(
                jnp.asarray(target_mask, dtype=jnp.bool_)[..., None],
                output,
                jnp.zeros_like(output),
            )
        return output

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Measure-normalized convolution and band-limited or linear resampling are
        # linear in the values; masks and quadrature are fixed geometry.
        if self.activation is None:
            return AFFINE
        return compose_regularity(AFFINE, _activation_regularity(self.activation))


class _CNOBlock(StrictModule):
    first: AntiAliasedConvND
    second: AntiAliasedConvND
    skip: Linear | None

    def __init__(
        self,
        *,
        spatial_ndim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        activation: CNOActivation | None,
        oversample_factor: int,
        circular: bool,
        extension_modes: Sequence[ConvolutionAxisPolicy],
        use_bias: bool,
        key: PRNGKey,
    ) -> None:
        first_key, second_key, skip_key = jr.split(key, 3)
        self.first = AntiAliasedConvND(
            spatial_ndim=spatial_ndim,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            activation=activation,
            use_bias=use_bias,
            oversample_factor=oversample_factor,
            circular=circular,
            key=first_key,
            extension_modes=extension_modes,
        )
        self.second = AntiAliasedConvND(
            spatial_ndim=spatial_ndim,
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            activation=None,
            use_bias=use_bias,
            oversample_factor=oversample_factor,
            circular=circular,
            key=second_key,
            extension_modes=extension_modes,
        )
        self.skip = (
            None
            if in_channels == out_channels
            else Linear(
                in_size=in_channels,
                out_size=out_channels,
                activation=None,
                use_bias=use_bias,
                key=skip_key,
            )
        )

    def __call__(
        self,
        values: Array,
        /,
        *,
        source_mask: Array | None = None,
        target_mask: Array | None = None,
        source_quadrature: Array | None = None,
        target_quadrature: Array | None = None,
    ) -> Array:
        residual = values if self.skip is None else self.skip(values)
        first = self.first(
            values,
            source_mask=source_mask,
            target_mask=target_mask,
            quadrature=source_quadrature,
        )
        branch = self.second(
            first,
            source_mask=target_mask,
            target_mask=target_mask,
            quadrature=target_quadrature,
        )
        output = (residual + branch) / jnp.sqrt(2.0)
        if target_mask is not None:
            output = jnp.where(
                jnp.asarray(target_mask, dtype=jnp.bool_)[..., None],
                output,
                jnp.zeros_like(output),
            )
        return output

    def _value_regularity(self) -> DerivativeRegularity | None:
        residual = AFFINE if self.skip is None else self.skip._value_regularity()
        branch = compose_regularity(
            self.first._value_regularity(), self.second._value_regularity()
        )
        return sum_regularity((residual, branch))

    def dependency_support(self) -> OperatorDependencySupport:
        branch = self.first.dependency_support().sequential(
            self.second.dependency_support()
        )
        if branch.dimension is None:
            raise RuntimeError(
                "An anti-aliased CNO branch must have a dependency dimension."
            )
        return branch.parallel(OperatorDependencySupport.pointwise(branch.dimension))


class CNO(AbstractOperatorModel):
    """Boundary-declared anti-aliased Convolutional Neural Operator."""

    operator_architecture: ClassVar[str | None] = "CNO"
    _operator_contract_builder = staticmethod(_convolution_contract)

    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    spatial_ndim: int
    width: int
    coordinate_embedding: bool
    source_key: str | None
    lift: Linear
    blocks: tuple[_CNOBlock, ...]
    projection: Linear
    support_plan: ConvolutionSupportPlan

    def __init__(
        self,
        *,
        spatial_ndim: int,
        in_channels: int | Literal["scalar"] = "scalar",
        out_channels: int | Literal["scalar"] = "scalar",
        width: int = 32,
        depth: int = 4,
        kernel_size: int | Sequence[int] = 3,
        activation: CNOActivation | None = "gelu",
        oversample_factor: int = 2,
        coordinate_embedding: bool = True,
        use_bias: bool = True,
        source_key: str | None = None,
        support_plan: ConvolutionSupportPlan | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        self.in_size = in_channels
        self.out_size = out_channels
        self.spatial_ndim = int(spatial_ndim)
        self.width = int(width)
        self.coordinate_embedding = bool(coordinate_embedding)
        self.source_key = source_key
        self.support_plan = (
            ConvolutionSupportPlan(("periodic_fourier",) * self.spatial_ndim)
            if support_plan is None
            else support_plan
        )
        if (
            not isinstance(self.support_plan, ConvolutionSupportPlan)
            or len(self.support_plan.axis_policies) != self.spatial_ndim
        ):
            raise ValueError("support_plan must match CNO spatial_ndim.")
        if self.spatial_ndim not in (1, 2, 3) or self.width <= 0 or int(depth) <= 0:
            raise ValueError("spatial_ndim must be 1-3 and width/depth must be positive.")
        keys = jr.split(key, int(depth) + 2)
        lifted = _get_size(in_channels) + (
            2 * self.spatial_ndim if coordinate_embedding else 0
        )
        self.lift = Linear(
            in_size=lifted,
            out_size=self.width,
            activation=None,
            use_bias=use_bias,
            key=keys[0],
        )
        self.blocks = tuple(
            _CNOBlock(
                spatial_ndim=self.spatial_ndim,
                in_channels=self.width,
                out_channels=self.width,
                kernel_size=kernel_size,
                activation=activation,
                use_bias=use_bias,
                oversample_factor=oversample_factor,
                circular=self.support_plan.periodic,
                extension_modes=self.support_plan.axis_policies,
                key=block_key,
            )
            for block_key in keys[1:-1]
        )
        self.projection = Linear(
            in_size=self.width,
            out_size=_get_size(out_channels),
            activation=None,
            use_bias=use_bias,
            key=keys[-1],
        )

    def dependency_support(
        self,
        axes: Sequence[OperatorAxis] | None = None,
        /,
    ) -> OperatorDependencySupport:
        support = OperatorDependencySupport.pointwise(self.spatial_ndim)
        for block in self.blocks:
            support = support.sequential(block.dependency_support())
        if not self.support_plan.periodic:
            if axes is not None:
                self.support_plan.validate_axes(axes)
            return support
        return _dependency_on_periodic_fourier_axes(
            support,
            axes,
            owner="CNO",
        )

    def _evaluate(
        self,
        values: Array,
        axes: tuple[OperatorAxis, ...],
        /,
        *,
        source_mask: Array | None = None,
        target_mask: Array | None = None,
        source_quadrature: Array | None = None,
        target_quadrature: Array | None = None,
    ) -> Array:
        if len(axes) != self.spatial_ndim:
            raise ValueError(f"CNO expects {self.spatial_ndim} spatial axes.")
        array, case_shape = _prepare_grid_values(values, axes, _get_size(self.in_size))
        self.support_plan.validate_axes(axes)
        if source_mask is not None:
            array = jnp.where(
                jnp.asarray(source_mask, dtype=jnp.bool_)[..., None],
                array,
                jnp.zeros_like(array),
            )
        if self.coordinate_embedding:
            array = jnp.concatenate(
                (array, _coordinate_features(axes, case_shape)), axis=-1
            )
        hidden = self.lift(array)
        if source_mask is not None:
            hidden = jnp.where(
                jnp.asarray(source_mask, dtype=jnp.bool_)[..., None],
                hidden,
                jnp.zeros_like(hidden),
            )
        current_mask = source_mask
        current_quadrature = source_quadrature
        for block in self.blocks:
            hidden = block(
                hidden,
                source_mask=current_mask,
                target_mask=target_mask,
                source_quadrature=current_quadrature,
                target_quadrature=target_quadrature,
            )
            current_mask = target_mask
            current_quadrature = target_quadrature
        output = self.projection(hidden)
        if target_mask is not None:
            output = jnp.where(
                jnp.asarray(target_mask, dtype=jnp.bool_)[..., None],
                output,
                jnp.zeros_like(output),
            )
        if self.out_size == "scalar":
            return output[..., 0]
        return output

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        source = _operator_source(batch, self.source_key)
        query = batch.require_single_query()
        if not source.axes or not query.axes or source.values is None:
            raise ValueError(
                "CNO requires tensor-grid source values and explicit source/query axes."
            )
        if not source.has_physical_quadrature:
            raise ValueError("CNO requires physical source quadrature weights.")
        values = _validate_support_coincident_axes(
            jnp.asarray(source.values),
            source.axes,
            query.axes,
            self.support_plan,
            owner="CNO",
        )
        return self._evaluate(
            values,
            source.axes,
            source_mask=source.mask_array(case_shape=batch.case_shape),
            target_mask=query.mask_array(case_shape=batch.case_shape),
            source_quadrature=source.quadrature(case_shape=batch.case_shape),
            target_quadrature=query.quadrature(case_shape=batch.case_shape),
        )

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        if isinstance(x, OperatorBatch):
            return self.__call_operator_batch__(x)
        if not isinstance(x, tuple) or len(x) != self.spatial_ndim + 1:
            raise ValueError("CNO requires (values, axis_0, ..., axis_d).")
        axes = tuple(
            OperatorAxis(
                f"axis_{index}",
                nodes,
                basis=_POLICY_BASIS[policy],
                periodic=policy == "periodic_fourier",
            )
            for index, (nodes, policy) in enumerate(
                zip(x[1:], self.support_plan.axis_policies, strict=True)
            )
        )
        return self._evaluate(jnp.asarray(x[0]), axes)

    def _value_regularity(self) -> DerivativeRegularity | None:
        return compose_regularity(
            self.lift._value_regularity(),
            *(block._value_regularity() for block in self.blocks),
            self.projection._value_regularity(),
        )


class UNO(AbstractOperatorModel):
    """Boundary-declared U-shaped operator with measure-aware resampling."""

    operator_architecture: ClassVar[str | None] = "UNO"
    _operator_contract_builder = staticmethod(_convolution_contract)

    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    spatial_ndim: int
    widths: tuple[int, ...]
    source_key: str | None
    coordinate_embedding: bool
    lift: Linear
    encoders: tuple[_CNOBlock, ...]
    mergers: tuple[Linear, ...]
    decoders: tuple[_CNOBlock, ...]
    projection: Linear
    support_plan: ConvolutionSupportPlan

    def __init__(
        self,
        *,
        spatial_ndim: int,
        widths: Sequence[int] = (16, 32, 64),
        in_channels: int | Literal["scalar"] = "scalar",
        out_channels: int | Literal["scalar"] = "scalar",
        kernel_size: int | Sequence[int] = 3,
        activation: CNOActivation | None = "gelu",
        oversample_factor: int = 2,
        coordinate_embedding: bool = True,
        use_bias: bool = True,
        source_key: str | None = None,
        support_plan: ConvolutionSupportPlan | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        self.in_size = in_channels
        self.out_size = out_channels
        self.spatial_ndim = int(spatial_ndim)
        self.widths = tuple(widths)
        self.source_key = source_key
        self.coordinate_embedding = bool(coordinate_embedding)
        self.support_plan = (
            ConvolutionSupportPlan(("periodic_fourier",) * self.spatial_ndim)
            if support_plan is None
            else support_plan
        )
        if (
            not isinstance(self.support_plan, ConvolutionSupportPlan)
            or len(self.support_plan.axis_policies) != self.spatial_ndim
        ):
            raise ValueError("support_plan must match UNO spatial_ndim.")
        if self.spatial_ndim not in (1, 2, 3):
            raise ValueError("UNO supports one, two, or three spatial dimensions.")
        if len(self.widths) < 2 or any(width <= 0 for width in self.widths):
            raise ValueError("UNO widths must contain at least two positive levels.")
        keys = jr.split(key, 3 * len(self.widths))
        lifted = _get_size(in_channels) + (
            2 * self.spatial_ndim if coordinate_embedding else 0
        )
        self.lift = Linear(
            in_size=lifted,
            out_size=self.widths[0],
            activation=None,
            use_bias=use_bias,
            key=keys[0],
        )
        encoders = []
        current = self.widths[0]
        for index, width in enumerate(self.widths):
            encoders.append(
                _CNOBlock(
                    spatial_ndim=self.spatial_ndim,
                    in_channels=current,
                    out_channels=width,
                    kernel_size=kernel_size,
                    activation=activation,
                    use_bias=use_bias,
                    oversample_factor=oversample_factor,
                    circular=self.support_plan.periodic,
                    extension_modes=self.support_plan.axis_policies,
                    key=keys[1 + index],
                )
            )
            current = width
        self.encoders = tuple(encoders)

        mergers = []
        decoders = []
        key_offset = 1 + len(self.widths)
        current = self.widths[-1]
        for index, width in enumerate(reversed(self.widths[:-1])):
            mergers.append(
                Linear(
                    in_size=current + width,
                    out_size=width,
                    activation=None,
                    use_bias=use_bias,
                    key=keys[key_offset + 2 * index],
                )
            )
            decoders.append(
                _CNOBlock(
                    spatial_ndim=self.spatial_ndim,
                    in_channels=width,
                    out_channels=width,
                    kernel_size=kernel_size,
                    activation=activation,
                    use_bias=use_bias,
                    oversample_factor=oversample_factor,
                    circular=self.support_plan.periodic,
                    extension_modes=self.support_plan.axis_policies,
                    key=keys[key_offset + 2 * index + 1],
                )
            )
            current = width
        self.mergers = tuple(mergers)
        self.decoders = tuple(decoders)
        self.projection = Linear(
            in_size=self.widths[0],
            out_size=_get_size(out_channels),
            activation=None,
            use_bias=use_bias,
            key=keys[-1],
        )

    def dependency_support(
        self,
        axes: Sequence[OperatorAxis] | None = None,
        /,
    ) -> OperatorDependencySupport:
        support = OperatorDependencySupport.global_(
            self.spatial_ndim,
            evidence="conservative",
        )
        if not self.support_plan.periodic:
            if axes is not None:
                self.support_plan.validate_axes(axes)
            return support
        return _dependency_on_periodic_fourier_axes(
            support,
            axes,
            owner="UNO",
        )

    def _evaluate(
        self,
        values: Array,
        axes: tuple[OperatorAxis, ...],
        /,
        *,
        source_mask: Array | None = None,
        target_mask: Array | None = None,
        source_quadrature: Array | None = None,
    ) -> Array:
        if len(axes) != self.spatial_ndim:
            raise ValueError(f"UNO expects {self.spatial_ndim} spatial axes.")
        array, case_shape = _prepare_grid_values(values, axes, _get_size(self.in_size))
        self.support_plan.validate_axes(axes)
        mask = (
            jnp.ones(array.shape[:-1], dtype=jnp.bool_)
            if source_mask is None
            else jnp.asarray(source_mask, dtype=jnp.bool_)
        )
        quadrature = (
            jnp.ones(array.shape[:-1], dtype=array.real.dtype)
            if source_quadrature is None
            else jnp.asarray(source_quadrature, dtype=array.real.dtype)
        )
        if quadrature.shape != mask.shape:
            raise ValueError("UNO quadrature must match the source spatial shape.")
        mass = jnp.where(mask, quadrature, 0.0)
        array = jnp.where(mask[..., None], array, jnp.zeros_like(array))
        if self.coordinate_embedding:
            array = jnp.concatenate(
                (array, _coordinate_features(axes, case_shape)), axis=-1
            )
        hidden = self.lift(array)
        hidden = jnp.where(mask[..., None], hidden, jnp.zeros_like(hidden))

        def resize_masked(
            payload: Array, observed_mass: Array, shape: tuple[int, ...]
        ) -> tuple[Array, Array, Array]:
            target = payload.shape[: -self.spatial_ndim - 1] + shape
            resized_mass = jax.image.resize(
                observed_mass.astype(payload.real.dtype),
                target,
                method="linear",
            )
            numerator = jax.image.resize(
                payload * observed_mass[..., None],
                target + (payload.shape[-1],),
                method="linear",
            )
            valid = resized_mass > self.support_plan.minimum_observed_mass
            result = numerator / jnp.where(valid, resized_mass, 1.0)[..., None]
            return (
                jnp.where(valid[..., None], result, 0.0),
                resized_mass,
                valid,
            )

        skips = []
        masks = []
        masses = []
        shapes = []
        for index, encoder in enumerate(self.encoders):
            hidden = encoder(
                hidden,
                source_mask=mask,
                target_mask=mask,
                source_quadrature=mass,
                target_quadrature=mass,
            )
            skips.append(hidden)
            masks.append(mask)
            masses.append(mass)
            shape = tuple(hidden.shape[-self.spatial_ndim - 1 : -1])
            shapes.append(shape)
            if index < len(self.encoders) - 1:
                hidden, mass, mask = resize_masked(
                    hidden,
                    mass,
                    tuple(max(2, (size + 1) // 2) for size in shape),
                )

        for decoder, merger, skip, skip_mask, skip_mass, shape in zip(
            self.decoders,
            self.mergers,
            reversed(skips[:-1]),
            reversed(masks[:-1]),
            reversed(masses[:-1]),
            reversed(shapes[:-1]),
            strict=True,
        ):
            hidden, mass, mask = resize_masked(hidden, mass, shape)
            combined_mask = mask & skip_mask
            mass = jnp.where(combined_mask, jnp.minimum(mass, skip_mass), 0.0)
            hidden = merger(jnp.concatenate((hidden, skip), axis=-1))
            hidden = decoder(
                hidden,
                source_mask=combined_mask,
                target_mask=combined_mask,
                source_quadrature=mass,
                target_quadrature=mass,
            )
            mask = combined_mask
        output = self.projection(hidden)
        if target_mask is not None:
            mask = mask & jnp.asarray(target_mask, dtype=jnp.bool_)
        output = jnp.where(mask[..., None], output, jnp.zeros_like(output))
        if self.out_size == "scalar":
            return output[..., 0]
        return output

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        source = _operator_source(batch, self.source_key)
        query = batch.require_single_query()
        if not source.axes or not query.axes or source.values is None:
            raise ValueError(
                "UNO requires tensor-grid source values and explicit source/query axes."
            )
        if not source.has_physical_quadrature:
            raise ValueError("Masked UNO requires physical source quadrature weights.")
        values = _validate_support_coincident_axes(
            jnp.asarray(source.values),
            source.axes,
            query.axes,
            self.support_plan,
            owner="UNO",
        )
        return self._evaluate(
            values,
            source.axes,
            source_mask=source.mask_array(case_shape=batch.case_shape),
            target_mask=query.mask_array(case_shape=batch.case_shape),
            source_quadrature=source.quadrature(case_shape=batch.case_shape),
        )

    def __call__(
        self,
        x: Array | tuple[Array, ...] | OperatorBatch,
        /,
        *,
        key: EvalKey = None,
    ) -> Array:
        del key
        if isinstance(x, OperatorBatch):
            return self.__call_operator_batch__(x)
        if not isinstance(x, tuple) or len(x) != self.spatial_ndim + 1:
            raise ValueError("UNO requires (values, axis_0, ..., axis_d).")
        axes = tuple(
            OperatorAxis(
                f"axis_{index}",
                nodes,
                basis=_POLICY_BASIS[policy],
                periodic=policy == "periodic_fourier",
            )
            for index, (nodes, policy) in enumerate(
                zip(x[1:], self.support_plan.axis_policies, strict=True)
            )
        )
        return self._evaluate(jnp.asarray(x[0]), axes)

    def _value_regularity(self) -> DerivativeRegularity | None:
        # Masked resampling divides only by observed mass, so it is linear.
        hidden = self.lift._value_regularity()
        skips = []
        for encoder in self.encoders:
            hidden = compose_regularity(hidden, encoder._value_regularity())
            skips.append(hidden)
        for decoder, merger, skip in zip(
            self.decoders, self.mergers, reversed(skips[:-1]), strict=True
        ):
            hidden = compose_regularity(
                sum_regularity((hidden, skip)),
                merger._value_regularity(),
                decoder._value_regularity(),
            )
        return compose_regularity(hidden, self.projection._value_regularity())


__all__ = [
    "AntiAliasedConvND",
    "CNO",
    "ConvolutionAxisPolicy",
    "ConvolutionSupportPlan",
    "UNO",
]

register_artifact_value("phydrax.operator.internal:CNOBlock", _CNOBlock)
register_artifact_value(
    "phydrax.operator.internal:ConvolutionSupportPlan",
    ConvolutionSupportPlan,
)
register_artifact_value(
    "phydrax.operator.internal:AntiAliasedConvND",
    AntiAliasedConvND,
)
