#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import functools as ft
import string
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from jax import Array

import phydrax.axes as cx
from phydrax.domain import GridBatch, PointBatch
from phydrax.ein import contract

from ...._axis_factorization import (
    AxisContractionPlan,
    AxisFactor,
    AxisFactorizedField,
    AxisProductTerm,
)
from ...._differentiation import DerivativeRegularity
from ...._doc import DOC_KEY0
from ...._frozendict import frozendict
from ...._model import AxisModelEvaluator, ModelBinding, StructuredDerivativeProvider
from ...._strict import StrictModule
from ....logging import emit
from ....typing import PRNGKey
from ..._base import _AbstractBaseModel, _AbstractStructuredInputModel
from ..._contracts import compose_regularity, model_regularity, product_regularity
from ..._keys import EvalKey, split_eval_key
from ..._scan import (
    pack_scan_modules,
    scan_apply_with_data,
    stack_scan_dynamics,
)
from ..._utils import _get_size, _identity
from ...activations import activation_regularity
from .._utils import _contract_str, _stack_separable
from ._latent_derivative import (
    evaluate_latent_partial,
    factor_nth_latents,
    jet_nth,
)


class LatentExecutionPolicy(StrictModule):
    r"""Execution policy for latent contraction product models.

    This controls high-level planning preferences and fallback behavior.
    """

    topology: Literal["grouped", "flat", "best_effort_flat", "strict_flat"]
    layout: Literal["auto", "dense_points", "coord_separable", "hybrid", "full_tensor"]
    fallback: Literal["warn", "error", "silent"]

    def __init__(
        self,
        *,
        topology: Literal[
            "grouped", "flat", "best_effort_flat", "strict_flat"
        ] = "grouped",
        layout: Literal[
            "auto", "dense_points", "coord_separable", "hybrid", "full_tensor"
        ] = "auto",
        fallback: Literal["warn", "error", "silent"] = "warn",
    ) -> None:
        self.topology = topology
        self.layout = layout
        self.fallback = fallback


class _LatentTopologyPlan(StrictModule):
    requested: Literal["grouped", "flat", "best_effort_flat", "strict_flat"]
    effective: Literal["grouped", "flat"]
    fallback_message: str | None

    def __init__(
        self,
        *,
        requested: Literal["grouped", "flat", "best_effort_flat", "strict_flat"],
        effective: Literal["grouped", "flat"],
        fallback_message: str | None = None,
    ) -> None:
        self.requested = requested
        self.effective = effective
        self.fallback_message = fallback_message


class LatentContractionModel(
    _AbstractStructuredInputModel,
    AxisModelEvaluator,
    StructuredDerivativeProvider,
):
    r"""Latent contraction wrapper for product-domain factor models.

    This implements a low-rank (CP-style) factorization over a product input
    space. For factors $x=(x^{(1)},\dots,x^{(d)})$ and latent size $L$, each
    factor model returns features that can be reshaped to
    $g_i(x^{(i)})\in\mathbb{R}^{L\times m}$ (with $m=\texttt{out\_size}$). The
    contraction returns

    $$
    u_o(x)=\sum_{\ell=1}^{L}\prod_{i=1}^{d} g_{i,\ell,o}(x^{(i)}).
    $$

    Each factor model may return either:
    - $L\cdot m$ features (interpreted as $(L,m)$), or
    - $L$ features (broadcast across the $m$ outputs).

    When this model is wrapped with `domain.Model(...)`, differential operators
    (`partial_n`, `dt_n`, `laplacian`) can use an exact latent-factor derivative
    contraction path. This preserves derivative semantics while avoiding
    differentiation through the full contracted output graph when possible.
    """

    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]

    latent_size: int
    factor_names: tuple[str, ...]
    factor_models: tuple[_AbstractBaseModel, ...]
    factor_inputs: frozendict[str, tuple[str, ...]] | None
    output_activation: Callable
    keep_outputs_complex: bool
    execution_policy: LatentExecutionPolicy
    scan: bool

    _factor_sizes: tuple[int, ...]
    _total_in_size: int
    _input_binding: ModelBinding  # ty: ignore[incompatible-attribute-override]
    _scan_enabled_aligned: bool
    _scan_static_aligned: object | None
    _scan_factor_size_uniform: bool
    _supported_layouts: tuple[
        Literal["auto", "dense_points", "coord_separable", "hybrid", "full_tensor"], ...
    ] = (
        "auto",
        "dense_points",
        "coord_separable",
        "hybrid",
        "full_tensor",
    )

    def __init__(
        self,
        *,
        latent_size: int,
        out_size: int | Literal["scalar"],
        factors: Mapping[str, _AbstractBaseModel] | None = None,
        factor_inputs: Mapping[str, Sequence[str] | str] | None = None,
        output_activation: Callable | None = None,
        keep_outputs_complex: bool = False,
        execution_policy: LatentExecutionPolicy | None = None,
        scan: bool = False,
        key: PRNGKey = DOC_KEY0,
        **factor_models: _AbstractBaseModel,
    ) -> None:
        r"""Create a latent contraction model.

        **Keyword arguments:**

        - `latent_size`: Rank $L$ of the factorization.
        - `out_size`: Output size $m$ (or `"scalar"`).
        - `factors` / `**factor_models`: Factor models $g_i$ mapping factor inputs
          to latent features.
        - `factor_inputs`: Optional mapping from factor name to the domain label(s)
          consumed by that factor during axis-aware structured-batch execution.
        - `output_activation`: Optional activation applied after contraction (wrap it
          yourself if you want adaptive behavior).
        - `keep_outputs_complex`: If `True`, keeps complex outputs when the
          factors are complex-valued; otherwise returns the real part.
        - `scan`: If `True`, uses `jax.lax.scan` for aligned factor execution
          when factor model structure is compatible; otherwise falls back to the
          loop path.

        Each factor model should return either $L$ features or $L\cdot m$ features
        so the wrapper can reshape to $(L,m)$.
        """
        del key
        if factors is None:
            factors = factor_models
        elif factor_models:
            raise ValueError("Provide either factors=... or **factor_models, not both.")
        if not factors:
            raise ValueError("LatentContractionModel requires at least one factor model.")

        self.factor_names = tuple(factors.keys())
        self.factor_models = tuple(factors.values())
        self.factor_inputs = self._canonical_factor_inputs(factor_inputs)
        self.latent_size = int(latent_size)
        self.out_size = out_size
        self._factor_sizes = tuple(_get_size(m.in_size) for m in self.factor_models)
        self._total_in_size = int(sum(self._factor_sizes))
        self.in_size = self._total_in_size

        self.output_activation = (
            _identity if output_activation is None else output_activation
        )
        self.keep_outputs_complex = bool(keep_outputs_complex)
        self.execution_policy = (
            LatentExecutionPolicy() if execution_policy is None else execution_policy
        )
        if self.factor_inputs is not None:
            self._input_binding = ModelBinding.axis("structured")
        else:
            self._input_binding = ModelBinding.blockwise(
                "structured",
                warn_on_fallback=self.execution_policy.fallback == "warn",
            )
        self.scan = bool(scan)
        self._scan_enabled_aligned = False
        self._scan_static_aligned = None
        self._scan_factor_size_uniform = len(set(self._factor_sizes)) == 1

        if self.scan and self._scan_factor_size_uniform:
            _, static, enabled = pack_scan_modules(self.factor_models)
            self._scan_enabled_aligned = enabled
            if enabled:
                self._scan_static_aligned = static

    def _auto_fallback(self, message: str, /) -> None:
        if self.execution_policy.fallback == "error":
            raise ValueError(message)
        if self.execution_policy.fallback == "warn":
            emit(
                "DEBUG",
                "execution.fallback.selected",
                "Structured derivative fallback selected",
                component=type(self).__name__,
                fallback="generic_derivative_evaluation",
            )
            warnings.warn(message, UserWarning, stacklevel=3)

    def handle_structured_derivative_fallback(self, reason: str, /) -> None:
        self._auto_fallback(
            f"Falling back to generic derivative evaluation for LatentContractionModel: {reason}"
        )

    def try_structured_partial(
        self,
        *,
        deps: tuple[str, ...],
        var: str,
        axis: int,
        order: int,
        args: tuple[Any, ...],
        key: Any,
        kwargs: dict[str, Any],
    ) -> tuple[Any | None, str | None]:
        return evaluate_latent_partial(
            self,
            deps=deps,
            var=var,
            axis=axis,
            order=order,
            args=args,
            key=key,
            kwargs=kwargs,
        )

    def _canonical_factor_inputs(
        self,
        factor_inputs: Mapping[str, Sequence[str] | str] | None,
        /,
    ) -> frozendict[str, tuple[str, ...]] | None:
        if factor_inputs is None:
            return None
        expected = set(self.factor_names)
        provided = set(factor_inputs.keys())
        if provided != expected:
            missing = tuple(sorted(expected - provided))
            extra = tuple(sorted(provided - expected))
            raise ValueError(
                f"factor_inputs must provide exactly one entry for each factor; missing={missing!r}, extra={extra!r}."
            )
        out: dict[str, tuple[str, ...]] = {}
        for name in self.factor_names:
            raw = factor_inputs[name]
            if isinstance(raw, str):
                labels = (raw,)
            else:
                labels = tuple(str(label) for label in raw)
            if not labels:
                raise ValueError(f"factor_inputs[{name!r}] must be non-empty.")
            out[name] = labels
        return frozendict(out)

    def __call__(
        self,
        x: Array | tuple[Array, ...] | Mapping[str, Any],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        **kwargs: Any,
    ) -> Array:
        del kwargs
        if self.execution_policy.layout not in self._supported_layouts:
            self._auto_fallback(
                "LatentContractionModel currently supports "
                "auto/dense_points/coord_separable/hybrid/full_tensor layouts; "
                f"requested layout={self.execution_policy.layout!r}. Falling back to auto."
            )
        if isinstance(x, Mapping):
            factor_inputs = [x[name] for name in self.factor_names]
            return self._call_factorwise(factor_inputs, key=key)
        if isinstance(x, tuple):
            if len(self.factor_models) == 1:
                factor_inputs = [x]
            else:
                if len(x) != len(self.factor_models):
                    raise ValueError(
                        "Tuple input must match the number of factor models."
                    )
                factor_inputs = list(x)
            return self._call_factorwise(factor_inputs, key=key)
        return self._call_aligned(jnp.asarray(x), key=key)

    def _call_factorwise(
        self, factor_inputs: Sequence[Any], /, *, key: EvalKey = DOC_KEY0
    ) -> Array:
        if len(factor_inputs) != len(self.factor_models):
            raise ValueError("Factor input count does not match the model factors.")
        keys = self._split_key(key)
        latents = []
        batch_shapes: list[tuple[int, ...]] = []
        for name, model, pts, k in zip(
            self.factor_names, self.factor_models, factor_inputs, keys, strict=True
        ):
            lats, shape = self._eval_factor(model, pts, name=name, key=k)
            latents.append(lats)
            batch_shapes.append(shape)
        plan = self._plan_topology(supports_flat=True)
        if plan.fallback_message is not None:
            self._auto_fallback(plan.fallback_message)
        out = self._contract_latents(latents, batch_shapes, topology=plan.effective)
        return self._finalize(out)

    def factorize_axis_batch(
        self,
        batch: PointBatch | GridBatch,
        deps: tuple[str, ...],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        partial: tuple[str, int, int] | None = None,
    ) -> AxisFactorizedField:
        """Expose latent factors without materializing their Cartesian product."""
        if self.factor_inputs is None:
            raise ValueError(
                "LatentContractionModel factorization requires factor_inputs."
            )
        if not isinstance(batch, (PointBatch, GridBatch)):
            raise TypeError(
                "LatentContractionModel factorization requires a PointBatch or GridBatch."
            )
        if self.output_activation is not _identity:
            raise ValueError(
                "Factor-preserving execution requires identity output_activation."
            )
        covered: set[str] = set()
        for labels in self.factor_inputs.values():
            covered.update(labels)
        if covered != set(deps):
            missing = tuple(sorted(set(deps) - covered))
            extra = tuple(sorted(covered - set(deps)))
            raise ValueError(
                "LatentContractionModel factor_inputs must cover exactly the "
                f"DomainFunction dependencies; missing={missing!r}, extra={extra!r}."
            )
        derivative_name: str | None = None
        derivative_axis = 0
        derivative_order = 0
        if partial is not None:
            variable, derivative_axis, derivative_order = partial
            variable = str(variable)
            derivative_axis = int(derivative_axis)
            derivative_order = int(derivative_order)
            if derivative_axis < 0 or derivative_order < 1:
                raise ValueError(
                    "Factorized partial axis must be non-negative and order positive."
                )
            matching = tuple(
                name for name, labels in self.factor_inputs.items() if variable in labels
            )
            if len(matching) != 1:
                raise ValueError(
                    "A factorized partial variable must belong to exactly one factor."
                )
            derivative_name = matching[0]
            if len(self.factor_inputs[derivative_name]) != 1:
                raise ValueError(
                    "Factorized partials currently require one dependency per factor."
                )

        keys = self._split_key(key)
        factors: list[AxisFactor] = []
        for name, model, k in zip(
            self.factor_names, self.factor_models, keys, strict=True
        ):
            labels = self.factor_inputs[name]
            values, axes = self._axis_factor_values(batch, labels)
            if name == derivative_name:
                latents, batch_shape, reason = factor_nth_latents(
                    self,
                    model,
                    values,
                    name=name,
                    key=k,
                    axis=derivative_axis,
                    order=derivative_order,
                )
                if reason is not None or latents is None or batch_shape is None:
                    raise ValueError(
                        "Latent factor partial could not be preserved: "
                        + (reason or "unknown factor derivative failure.")
                    )
                if len(batch_shape) != len(axes):
                    raise ValueError(
                        "Latent factor partial batch rank does not match named axes."
                    )
            else:
                latents = self._eval_axis_factor(
                    model,
                    values,
                    axes,
                    name=name,
                    key=k,
                )
            factors.append(AxisFactor(name, latents, axes))
        if not self.keep_outputs_complex and any(
            jnp.iscomplexobj(factor.tensor) for factor in factors
        ):
            raise ValueError(
                "Complex factorization requires keep_outputs_complex=True; taking "
                "a real part after contraction is not factor preserving."
            )
        return AxisFactorizedField(
            tuple(factors),
            AxisContractionPlan((AxisProductTerm(self.factor_names),)),
        )

    def __call_axis_batch__(
        self,
        batch: PointBatch | GridBatch,
        deps: tuple[str, ...],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        iter_: Any | None = None,
        **kwargs: Any,
    ) -> cx.AxisArray:
        del iter_, kwargs
        factorized = self.factorize_axis_batch(batch, deps, key=key)
        result = factorized.contract()
        out = jnp.asarray(self._finalize(result.data))
        if out.ndim < len(result.axes):
            raise ValueError(
                "LatentContractionModel axis-batch output rank is smaller than the named-axis rank."
            )
        dims = result.axes + (None,) * (out.ndim - len(result.axes))
        return cx.AxisArray(out, dims=dims)

    def _axis_factor_values(
        self,
        batch: PointBatch | GridBatch,
        labels: tuple[str, ...],
        /,
    ) -> tuple[Array | tuple[Array, ...], tuple[str, ...]]:
        points = batch.points
        if len(labels) == 1:
            return self._axis_value_and_axes(points[labels[0]], label=labels[0])

        arrays: list[Array] = []
        axes_ref: tuple[str, ...] | None = None
        for label in labels:
            value, axes = self._axis_value_and_axes(points[label], label=label)
            if isinstance(value, tuple):
                raise ValueError(
                    "Multi-label LatentContractionModel factors do not support "
                    f"coord-separable tuple inputs for label {label!r}."
                )
            if axes_ref is None:
                axes_ref = axes
            elif axes_ref != axes:
                raise ValueError(
                    "Multi-label LatentContractionModel factors require all labels "
                    f"to share axes; got {axes_ref!r} and {axes!r}."
                )
            arrays.append(value)

        if axes_ref is None:
            raise ValueError("LatentContractionModel factor labels must be non-empty.")
        return self._pack_axis_arrays(arrays, axes_ref), axes_ref

    def _axis_value_and_axes(
        self,
        value: Any,
        /,
        *,
        label: str,
    ) -> tuple[Array | tuple[Array, ...], tuple[str, ...]]:
        if isinstance(value, cx.AxisArray):
            axes = tuple(dim for dim in value.dims if dim is not None)
            return jnp.asarray(value.data), axes
        if isinstance(value, tuple):
            arrays: list[Array] = []
            axes: list[str] = []
            for item in value:
                if not isinstance(item, cx.AxisArray):
                    raise TypeError(
                        "LatentContractionModel coord-separable factor input "
                        f"{label!r} must contain phydrax.axes.AxisArray entries."
                    )
                named_dims = tuple(dim for dim in item.dims if dim is not None)
                axes.extend(named_dims)
                arrays.append(jnp.asarray(item.data))
            return tuple(arrays), tuple(axes)
        raise TypeError(
            "LatentContractionModel axis-batch inputs must be phydrax.axes.AxisArray leaves "
            f"or coord-separable tuples; got {type(value).__name__} for label {label!r}."
        )

    def _pack_axis_arrays(
        self,
        arrays: Sequence[Array],
        axes: tuple[str, ...],
        /,
    ) -> Array:
        if not arrays:
            raise ValueError("Cannot pack an empty factor input.")
        axis_rank = len(axes)
        axis_shape = tuple(arrays[0].shape[:axis_rank])
        parts: list[Array] = []
        for arr_in in arrays:
            arr = jnp.asarray(arr_in)
            if arr.ndim < axis_rank:
                raise ValueError(
                    f"Factor input rank {arr.ndim} is smaller than axis rank {axis_rank}."
                )
            if tuple(arr.shape[:axis_rank]) != axis_shape:
                raise ValueError(
                    "Factor inputs with shared axes must have matching leading shapes."
                )
            feature_size = 1
            for dim in arr.shape[axis_rank:]:
                feature_size *= int(dim)
            if arr.ndim == axis_rank:
                feature_size = 1
            parts.append(arr.reshape(axis_shape + (feature_size,)))
        return jnp.concatenate(parts, axis=-1)

    def _eval_axis_factor(
        self,
        model: _AbstractBaseModel,
        values: Array | tuple[Array, ...],
        axes: tuple[str, ...],
        /,
        *,
        name: str,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if isinstance(values, tuple):
            latents, batch_shape = self._eval_factor(model, values, name=name, key=key)
            expected = tuple(jnp.asarray(v).shape[0] for v in values)
            if tuple(batch_shape) != expected or len(batch_shape) != len(axes):
                raise ValueError(
                    f"Factor {name!r} coord-separable batch shape {batch_shape!r} does not match axes {axes!r}."
                )
            return latents
        return self._eval_axis_factor_array(model, values, axes, name=name, key=key)

    def _eval_axis_factor_array(
        self,
        model: _AbstractBaseModel,
        values: Array,
        axes: tuple[str, ...],
        /,
        *,
        name: str,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        arr = jnp.asarray(values)
        axis_rank = len(axes)
        if axis_rank == 0:
            latents, _ = self._eval_factor_array(model, arr, name=name, key=key)
            return latents

        if arr.ndim < axis_rank:
            raise ValueError(
                f"Factor {name!r} input rank {arr.ndim} is smaller than axis rank {axis_rank}."
            )
        leading_shape = tuple(arr.shape[:axis_rank])
        in_dim = _get_size(model.in_size)
        if in_dim == 1:
            if arr.ndim == axis_rank:
                flat = arr.reshape((-1,))
            elif arr.ndim == axis_rank + 1 and arr.shape[-1] == 1:
                flat = arr.reshape((-1,))
            else:
                raise ValueError(
                    f"Factor {name!r} expected scalar axis-batch input with shape "
                    f"{leading_shape} or {leading_shape + (1,)}, got {arr.shape}."
                )
        else:
            if arr.ndim != axis_rank + 1 or arr.shape[-1] != in_dim:
                raise ValueError(
                    f"Factor {name!r} expected axis-batch input with trailing size {in_dim}, got {arr.shape}."
                )
            flat = arr.reshape((-1, in_dim))

        out = jax.vmap(ft.partial(model, key=key))(flat)
        out = jnp.asarray(out)
        if out.ndim == 1:
            out = out[:, None]
        out = out.reshape(leading_shape + (out.shape[-1],))
        return self._reshape_latents(out, name=name)

    def _call_aligned(self, x: Array, /, *, key: EvalKey = DOC_KEY0) -> Array:
        factor_inputs = self._split_aligned_input(x)
        keys = self._split_key(key)
        if (
            self.scan
            and key is not None
            and self._scan_enabled_aligned
            and self._scan_static_aligned is not None
            and len(self.factor_models) > 1
        ):
            first_lat, _ = self._eval_factor_array(
                self.factor_models[0],
                factor_inputs[0],
                name=self.factor_names[0],
                key=keys[0],
            )
            dynamic = stack_scan_dynamics(
                self.factor_models[1:],
                self._scan_static_aligned,
            )
            if dynamic is not None:
                scan_inputs = jnp.stack(
                    tuple(jnp.asarray(pts) for pts in factor_inputs[1:]), axis=0
                )

                def _step(carry: Array, layer: Any, data_i: tuple[Array, Array]) -> Array:
                    pts_i, key_i = data_i
                    lats_i, _ = self._eval_factor_array(
                        layer,
                        pts_i,
                        name="scan_factor",
                        key=key_i,
                    )
                    return carry * lats_i

                prod = scan_apply_with_data(
                    dynamic,
                    self._scan_static_aligned,
                    first_lat,
                    (scan_inputs, keys[1:]),
                    _step,
                )
                out = jnp.sum(prod, axis=-2)
                return self._finalize(out)

        latents = []
        batch_size = None
        for name, model, pts, k in zip(
            self.factor_names, self.factor_models, factor_inputs, keys, strict=True
        ):
            lats, shape = self._eval_factor_array(model, pts, name=name, key=k)
            latents.append(lats)
            if shape:
                if len(shape) != 1:
                    raise ValueError(
                        "Aligned inputs must have a single batch axis per factor."
                    )
                if batch_size is None:
                    batch_size = shape[0]
                elif batch_size != shape[0]:
                    raise ValueError(
                        "Aligned inputs require matching batch sizes across factors."
                    )
        prod = ft.reduce(jnp.multiply, latents, jnp.array(1.0))
        out = jnp.sum(prod, axis=-2)
        return self._finalize(out)

    def _eval_factor(
        self,
        model: _AbstractBaseModel,
        pts: Any,
        /,
        *,
        name: str,
        key: EvalKey = DOC_KEY0,
    ) -> tuple[Array, tuple[int, ...]]:
        if isinstance(pts, tuple):
            coords = tuple(jnp.asarray(c) for c in pts)
            if not coords:
                raise ValueError(f"Factor {name!r} received an empty coord tuple.")
            if not all(c.ndim == 1 for c in coords):
                raise ValueError(
                    f"Factor {name!r} coord-separable input must be 1D arrays."
                )
            in_dim = _get_size(model.in_size)
            if len(coords) != in_dim:
                raise ValueError(
                    f"Factor {name!r} expected {in_dim} coord axes, got {len(coords)}."
                )
            points = _stack_separable(coords)
            out = jax.vmap(ft.partial(model, key=key))(points)
            batch_shape = tuple(c.shape[0] for c in coords)
            out = jnp.asarray(out)
            if out.ndim == 1:
                out = out[:, None]
            out = out.reshape(*batch_shape, *out.shape[1:])
            return self._reshape_latents(out, name=name), batch_shape
        return self._eval_factor_array(model, jnp.asarray(pts), name=name, key=key)

    def _eval_factor_array(
        self,
        model: _AbstractBaseModel,
        pts: Array,
        /,
        *,
        name: str,
        key: EvalKey = DOC_KEY0,
    ) -> tuple[Array, tuple[int, ...]]:
        arr = jnp.asarray(pts)
        in_dim = _get_size(model.in_size)
        batch_shape: tuple[int, ...]
        if in_dim == 1:
            if arr.ndim == 0:
                out = model(arr, key=key)
                batch_shape = ()
            elif arr.ndim == 1 and arr.shape[0] == 1:
                out = model(arr.reshape(()), key=key)
                batch_shape = ()
            elif arr.ndim == 2 and arr.shape == (1, 1):
                out = model(arr.reshape(()), key=key)
                batch_shape = ()
            elif arr.ndim == 1:
                out = jax.vmap(ft.partial(model, key=key))(arr)
                batch_shape = (arr.shape[0],)
            elif arr.ndim == 2 and arr.shape[1] == 1:
                out = jax.vmap(ft.partial(model, key=key))(arr[:, 0])
                batch_shape = (arr.shape[0],)
            else:
                raise ValueError(
                    f"Factor {name!r} expected scalar input with shape (), (1,), (N,), or (N,1), got {arr.shape}."
                )
        else:
            if arr.ndim == 1:
                if arr.shape[0] != in_dim:
                    raise ValueError(
                        f"Factor {name!r} expected shape ({in_dim},), got {arr.shape}."
                    )
                out = model(arr, key=key)
                batch_shape = ()
            elif arr.ndim == 2:
                if arr.shape[1] != in_dim:
                    raise ValueError(
                        f"Factor {name!r} expected shape (N,{in_dim}), got {arr.shape}."
                    )
                out = jax.vmap(ft.partial(model, key=key))(arr)
                batch_shape = (arr.shape[0],)
            else:
                raise ValueError(
                    f"Factor {name!r} expected shape ({in_dim},) or (N,{in_dim}), got {arr.shape}."
                )
        out = jnp.asarray(out)
        if out.ndim == len(batch_shape):
            out = out[..., None]
        if batch_shape:
            out = out.reshape(*batch_shape, out.shape[-1])
        return self._reshape_latents(out, name=name), batch_shape

    def _reshape_latents(self, out: Array, /, *, name: str) -> Array:
        out_dim = out.shape[-1]
        out_size = _get_size(self.out_size)
        latent_size = int(self.latent_size)
        if out_dim == latent_size * out_size:
            return out.reshape(*out.shape[:-1], latent_size, out_size)
        if out_dim == latent_size:
            latents = out.reshape(*out.shape[:-1], latent_size, 1)
            if out_size != 1:
                latents = jnp.broadcast_to(latents, latents.shape[:-1] + (out_size,))
            return latents
        if latent_size == 1 and out_dim == out_size:
            return out.reshape(*out.shape[:-1], 1, out_size)
        raise ValueError(
            f"Factor {name!r} returned {out_dim} features; expected {latent_size} or {latent_size * out_size}."
        )

    def _split_aligned_input(self, x: Array, /) -> list[Array]:
        x_arr = jnp.asarray(x)
        if x_arr.ndim == 0:
            if self._total_in_size != 1:
                raise ValueError(
                    f"Aligned input has size 1 but model expects {self._total_in_size}."
                )
            return [x_arr]
        if x_arr.ndim == 1:
            if x_arr.shape[0] != self._total_in_size:
                raise ValueError(
                    f"Aligned input expected shape ({self._total_in_size},), got {x_arr.shape}."
                )
            splits = []
            start = 0
            for size in self._factor_sizes:
                seg = x_arr[start : start + size]
                if size == 1:
                    seg = seg.reshape(())
                splits.append(seg)
                start += size
            return splits
        raise ValueError(
            f"Aligned input expected shape ({self._total_in_size},), got {x_arr.shape}. Use vmap for batched inputs."
        )

    def _contraction_equation(self, batch_shapes: Sequence[tuple[int, ...]]) -> str:
        letters = string.ascii_lowercase.replace("l", "").replace("o", "")
        needed = sum(len(shape) for shape in batch_shapes)
        if needed > len(letters):
            raise ValueError("Too many batch axes to build contraction equation.")
        idx = 0
        terms = []
        out_terms = []
        for shape in batch_shapes:
            idxs = "".join(letters[idx : idx + len(shape)])
            idx += len(shape)
            terms.append(f"{idxs}lo")
            out_terms.append(idxs)
        return ",".join(terms) + "->" + "".join(out_terms) + "o"

    def _plan_topology(self, /, *, supports_flat: bool) -> _LatentTopologyPlan:
        requested = self.execution_policy.topology
        if requested == "grouped":
            return _LatentTopologyPlan(requested=requested, effective="grouped")
        if supports_flat:
            return _LatentTopologyPlan(requested=requested, effective="flat")
        if requested == "best_effort_flat":
            return _LatentTopologyPlan(
                requested=requested,
                effective="grouped",
                fallback_message=(
                    "LatentContractionModel requested best_effort_flat but the "
                    "current execution path only supports grouped; falling back to grouped."
                ),
            )
        msg = "LatentContractionModel requested flat topology but the current execution path only supports grouped."
        self._auto_fallback(msg)
        return _LatentTopologyPlan(requested=requested, effective="grouped")

    def _contract_latents(
        self,
        latents: Sequence[Array],
        batch_shapes: Sequence[tuple[int, ...]],
        /,
        *,
        topology: Literal["grouped", "flat"],
    ) -> Array:
        if topology == "grouped":
            equation = self._contraction_equation(batch_shapes)
            return contract(equation, *latents)
        return self._contract_latents_flat(latents, batch_shapes)

    def _contract_latents_flat(
        self,
        latents: Sequence[Array],
        batch_shapes: Sequence[tuple[int, ...]],
        /,
    ) -> Array:
        if not latents:
            raise ValueError("Latent contraction requires at least one factor latent.")
        total_axes = sum(len(shape) for shape in batch_shapes)
        leading_shape = tuple(dim for shape in batch_shapes for dim in shape)

        acc = None
        axis_offset = 0
        for latent, shape in zip(latents, batch_shapes, strict=True):
            latent_arr = jnp.asarray(latent)
            latent_shape = [1] * total_axes + [
                latent_arr.shape[-2],
                latent_arr.shape[-1],
            ]
            for i, dim in enumerate(shape):
                latent_shape[axis_offset + i] = int(dim)
            axis_offset += len(shape)
            latent_b = latent_arr.reshape(tuple(latent_shape))
            acc = latent_b if acc is None else (acc * latent_b)

        if acc is None:
            raise RuntimeError("Nonempty latents did not produce a contraction operand.")
        if total_axes == 0:
            return jnp.sum(acc, axis=-2)
        flat = acc.reshape((-1, acc.shape[-2], acc.shape[-1]))
        out = jnp.sum(flat, axis=-2)
        return out.reshape(leading_shape + (acc.shape[-1],))

    def _finalize(self, out: Array) -> Array:
        if jnp.iscomplexobj(out) and not self.keep_outputs_complex:
            out = jnp.real(out)
        out = self.output_activation(out)
        if self.out_size == "scalar":
            out = jnp.squeeze(out, axis=-1)
        return out

    def _split_key(self, key: EvalKey, /) -> tuple[None, ...] | Array:
        return split_eval_key(key, len(self.factor_models))


class Separable(_AbstractStructuredInputModel):
    r"""Separable wrapper using pre-initialized scalar models per coordinate.

    Each coordinate model maps a scalar $x_i$ to `latent_size * out_size` features
    (reshaped to $(L,m)$). The wrapper multiplies per-coordinate features
    elementwise and sums over the latent axis:

    $$
    u_o(x)=\sum_{\ell=1}^{L}\prod_{i=1}^{d} g_{i,\ell,o}(x_i).
    $$

    Supports regular array inputs and separable tuple inputs (a tuple of 1D coordinate
    arrays). Under `Domain.Model(...)`, regular pointwise calls default to flat
    vector packing so this wrapper can replace dense vector models.
    """

    in_size: int | Literal["scalar"]
    out_size: int | Literal["scalar"]
    _input_binding: ClassVar[ModelBinding] = ModelBinding.blockwise("flat")

    latent_size: int
    models: tuple[_AbstractBaseModel, ...]
    output_activation: Callable
    keep_outputs_complex: bool
    scan: bool
    _replicated_scalar_input: bool
    _clones: int
    _base_in_dim: int
    _scan_enabled_regular: bool
    _scan_static_regular: object | None
    _scan_enabled_clone_groups: tuple[bool, ...]
    _scan_static_clone_groups: tuple[object | None, ...]

    def __init__(
        self,
        *,
        in_size: int | Literal["scalar"],
        out_size: int | Literal["scalar"],
        latent_size: int,
        models: Sequence[_AbstractBaseModel],
        output_activation: Callable | None = None,
        keep_outputs_complex: bool = False,
        split_input: int | None = None,
        scan: bool = False,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        r"""Create a separable wrapper.

        **Keyword arguments:**

        - `in_size`: Input dimension $d$ (or `"scalar"`).
        - `out_size`: Output size $m$ (or `"scalar"`).
        - `latent_size`: Rank $L$ in the separable expansion.
        - `models`: Sequence of scalar-input models, one per coordinate (and per
          `split_input` clone), each returning `latent_size * out_size` features.
        - `output_activation`: Optional activation applied after the contraction (wrap
          it yourself if you want adaptive behavior).
        - `split_input`: If provided and `in_size="scalar"`, replicates the scalar
          input across `split_input` coordinate models.
        - `scan`: If `True`, uses `jax.lax.scan` for compatible regular and
          clone-group execution paths; otherwise falls back to loops.
        """
        del key
        in_dim = _get_size(in_size)
        clones = (
            int(split_input) if (split_input is not None and int(split_input) > 1) else 1
        )
        expected_models = in_dim * clones
        if len(models) != expected_models:
            raise ValueError(
                "Number of coordinate models must equal in_size * split_input. "
                f"Got {len(models)} models but expected {expected_models}."
            )
        self.in_size = in_size
        self.out_size = out_size
        self.latent_size = latent_size
        self.models = tuple(models)
        self._replicated_scalar_input = in_dim == 1 and clones > 1
        self._clones = clones
        self._base_in_dim = in_dim
        self.output_activation = (
            _identity if output_activation is None else output_activation
        )
        self.keep_outputs_complex = bool(keep_outputs_complex)
        self.scan = bool(scan)
        self._scan_enabled_regular = False
        self._scan_static_regular = None
        self._scan_enabled_clone_groups = tuple(False for _ in range(in_dim))
        self._scan_static_clone_groups = tuple(None for _ in range(in_dim))

        if self.scan:
            _, static_regular, enabled_regular = pack_scan_modules(self.models)
            self._scan_enabled_regular = enabled_regular
            if enabled_regular:
                self._scan_static_regular = static_regular

            if clones > 1:
                enabled_groups: list[bool] = []
                static_groups: list[object | None] = []
                for i in range(in_dim):
                    group = self.models[i * clones : (i + 1) * clones]
                    _, static_group, enabled_group = pack_scan_modules(group)
                    enabled_groups.append(enabled_group)
                    static_groups.append(static_group if enabled_group else None)
                self._scan_enabled_clone_groups = tuple(enabled_groups)
                self._scan_static_clone_groups = tuple(static_groups)

    def __call__(
        self,
        x: Array | tuple[Array, ...],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        **kwargs: Any,
    ) -> Array:
        r"""Evaluate the separable model.

        For vector inputs $x=(x_1,\dots,x_d)$ this computes

        $$
        u_o(x)=\sum_{\ell=1}^{L}\prod_{i=1}^{d} g_{i,\ell,o}(x_i),
        $$

        where $g_i$ are the per-coordinate scalar models (including any
        `split_input` replication).

        **Inputs:**

        - `x`: either a single point of shape `(d,)` (or scalar `()` in the
          replicated scalar-input case), a batch of points with shape `(..., d)`,
          or a separable tuple `(x_1,...,x_d)` of 1D coordinate arrays.
        """
        # If the input is a tuple of arrays, dispatch to the dedicated paths.
        # - separable: a tuple of 1D coordinate arrays
        if isinstance(x, tuple):
            x_tuple: tuple[Array, ...] = tuple(jnp.asarray(xi) for xi in x)
            if x_tuple[0].ndim == 1:  # Separable
                if not all(xi.ndim == 1 for xi in x_tuple):
                    raise ValueError("Separable tuple input must contain only 1D arrays.")
                return self._call_separable(x_tuple, key=key, **kwargs)
            raise ValueError(
                f"Invalid input ndim for the first array: {x_tuple[0].ndim}. Expected 1."
            )

        keys = self._split_key(key)
        x_arr = jnp.asarray(x)
        clones = self._clones
        in_dim = self._base_in_dim

        def _scan_regular(model_inputs: Array, /) -> Array | None:
            if (
                not self.scan
                or key is None
                or not self._scan_enabled_regular
                or self._scan_static_regular is None
                or len(self.models) <= 1
            ):
                return None
            dynamic = stack_scan_dynamics(
                self.models[1:],
                self._scan_static_regular,
            )
            if dynamic is None:
                return None

            def _step(carry: Array, layer: Any, data_i: tuple[Array, Array]) -> Array:
                xi_i, key_i = data_i
                return carry * jnp.asarray(layer(xi_i, key=key_i))

            first = jnp.asarray(self.models[0](model_inputs[0], key=keys[0]))
            return scan_apply_with_data(
                dynamic,
                self._scan_static_regular,
                first,
                (model_inputs[1:], keys[1:]),
                _step,
            )

        # Scalar-input case: treat (N,) and (N,1) as a batch of scalars.
        if in_dim == 1:
            if x_arr.ndim == 0:
                scan_inputs = jnp.repeat(x_arr, len(self.models))
                scan_out = _scan_regular(scan_inputs)
                if scan_out is not None:
                    out = contract("lo->o", self._reshape_latents(scan_out))
                else:
                    out_list = []
                    for idx in range(clones):
                        out_list.append(self.models[idx](x_arr, key=keys[idx]))
                    outputs = ft.reduce(jnp.multiply, out_list, jnp.array(1.0))
                    out = contract("lo->o", self._reshape_latents(outputs))
            else:
                if x_arr.ndim == 2 and x_arr.shape == (1, 1):
                    x_arr = jnp.squeeze(x_arr, axis=(0, 1))
                if x_arr.ndim == 1 and x_arr.shape[0] == 1:
                    x_arr = jnp.squeeze(x_arr, axis=0)
                if x_arr.ndim != 0:
                    raise ValueError(
                        f"Invalid input shape {x_arr.shape}. Expected scalar input. Use vmap for batched inputs."
                    )
                scan_inputs = jnp.repeat(x_arr, len(self.models))
                scan_out = _scan_regular(scan_inputs)
                if scan_out is not None:
                    out = contract("lo->o", self._reshape_latents(scan_out))
                else:
                    out_list = []
                    for idx in range(clones):
                        out_list.append(self.models[idx](x_arr, key=keys[idx]))
                    outputs = ft.reduce(jnp.multiply, out_list, jnp.array(1.0))
                    out = contract("lo->o", self._reshape_latents(outputs))

        # Standard (vector) input case: x is a single point (d,) or a batch (N,d).
        elif x_arr.ndim == 1:
            if x_arr.shape[0] != in_dim:
                raise ValueError(f"Expected shape ({in_dim},) got {x_arr.shape}.")
            scan_inputs = jnp.repeat(x_arr, clones)
            scan_out = _scan_regular(scan_inputs)
            if scan_out is not None:
                out = contract("lo->o", self._reshape_latents(scan_out))
            else:
                out_list = []
                idx = 0
                for i in range(in_dim):
                    xi = x_arr[i]
                    for _ in range(clones):
                        out_list.append(self.models[idx](xi, key=keys[idx]))
                        idx += 1
                outputs = ft.reduce(jnp.multiply, out_list, jnp.array(1.0))
                out = contract("lo->o", self._reshape_latents(outputs))
        elif x_arr.ndim >= 2:
            if x_arr.shape[-1] != in_dim:
                raise ValueError(
                    f"Expected trailing shape ({in_dim},) got {x_arr.shape}."
                )
            coord_inputs = jnp.moveaxis(x_arr, -1, 0)
            scan_inputs = jnp.repeat(coord_inputs, clones, axis=0)
            scan_out = _scan_regular(scan_inputs)
            if scan_out is not None:
                leading_shape = tuple(scan_out.shape[:-1])
                latent_shape = leading_shape + (
                    self.latent_size,
                    _get_size(self.out_size),
                )
                out = contract("...lo->...o", scan_out.reshape(latent_shape))
            else:
                out_list = []
                idx = 0
                for i in range(in_dim):
                    xi = x_arr[..., i]
                    for _ in range(clones):
                        out_list.append(self.models[idx](xi, key=keys[idx]))
                        idx += 1
                outputs = ft.reduce(jnp.multiply, out_list, jnp.array(1.0))
                leading_shape = tuple(outputs.shape[:-1])
                latent_shape = leading_shape + (
                    self.latent_size,
                    _get_size(self.out_size),
                )
                out = contract("...lo->...o", outputs.reshape(latent_shape))
        else:
            raise ValueError(
                f"Invalid input shape {x_arr.shape}. Expected ({in_dim},). Use vmap for batched inputs."
            )

        if jnp.iscomplexobj(out) and not self.keep_outputs_complex:
            out = jnp.real(out)
        out = self.output_activation(out)
        if self.out_size == "scalar":
            out = jnp.squeeze(out, axis=-1)
        return out

    def _reshape_latents(self, latents: Array, /) -> Array:
        if latents.ndim == 1:
            return latents.reshape(self.latent_size, _get_size(self.out_size))
        return latents.reshape(-1, self.latent_size, _get_size(self.out_size))

    def _value_regularity(self) -> DerivativeRegularity | None:
        # The latent sum and the real part are linear, so only the product of the
        # coordinate models and the output activation shape the regularity.
        return compose_regularity(
            product_regularity(model_regularity(model) for model in self.models),
            activation_regularity(self.output_activation),
        )

    def factorize_axes(
        self,
        x: tuple[Array, ...],
        axes: Sequence[str],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        partial: tuple[int, int] | None = None,
    ) -> AxisFactorizedField:
        """Evaluate coordinate factors while preserving their product structure."""
        coordinates = tuple(jnp.asarray(value) for value in x)
        axes_ = tuple(str(axis) for axis in axes)
        if len(coordinates) != self._base_in_dim or len(axes_) != len(coordinates):
            raise ValueError(
                "factorize_axes requires one coordinate array and axis per base input."
            )
        if len(set(axes_)) != len(axes_):
            raise ValueError("factorize_axes axis names must be unique.")
        if any(value.ndim != 1 for value in coordinates):
            raise ValueError("factorize_axes coordinate arrays must be one-dimensional.")
        if self.output_activation is not _identity:
            raise ValueError(
                "Factor-preserving execution requires identity output_activation."
            )
        derivative_coordinate = -1
        derivative_order = 0
        if partial is not None:
            derivative_coordinate, derivative_order = (int(value) for value in partial)
            if (
                derivative_coordinate < 0
                or derivative_coordinate >= len(coordinates)
                or derivative_order < 1
            ):
                raise ValueError(
                    "factorize_axes partial requires a valid coordinate and positive order."
                )

        keys = self._split_key(key)
        factors: list[AxisFactor] = []
        clones = self._clones
        model_index = 0
        for coordinate_index, (coordinate, axis) in enumerate(
            zip(coordinates, axes_, strict=True)
        ):
            group_models = self.models[model_index : model_index + clones]
            group_keys = keys[model_index : model_index + clones]

            def group_latents(value: Array) -> Array:
                product = jnp.ones(
                    (self.latent_size, _get_size(self.out_size)),
                    dtype=jnp.result_type(value),
                )
                for model, model_key in zip(group_models, group_keys, strict=True):
                    product = product * self._reshape_latents(model(value, key=model_key))
                return product

            if coordinate_index == derivative_coordinate:
                latents = jax.vmap(
                    lambda value: jet_nth(
                        group_latents,
                        value,
                        jnp.ones_like(value),
                        order=derivative_order,
                    )
                )(coordinate)
            else:
                latents = jax.vmap(group_latents)(coordinate)
            factors.append(AxisFactor(f"coordinate_{coordinate_index}", latents, (axis,)))
            model_index += clones
        if not self.keep_outputs_complex and any(
            jnp.iscomplexobj(factor.tensor) for factor in factors
        ):
            raise ValueError(
                "Complex factorization requires keep_outputs_complex=True; taking "
                "a real part after contraction is not factor preserving."
            )
        names = tuple(factor.name for factor in factors)
        return AxisFactorizedField(
            tuple(factors),
            AxisContractionPlan((AxisProductTerm(names),)),
        )

    def _call_separable(
        self,
        x: tuple[Array, ...],
        /,
        *,
        key: EvalKey = DOC_KEY0,
        **kwargs: Any,
    ) -> Array:
        del kwargs
        if len(x) != self._base_in_dim:
            raise ValueError(
                "If passing a tuple of arrays to `Separable`, its length must equal "
                f"the base input dimension. Got {len(x)} and base in_size {self._base_in_dim}."
            )

        keys = self._split_key(key)
        clones = self._clones
        outputs_dim = []
        idx = 0
        for i, xi in enumerate(x):
            group_models = self.models[idx : idx + clones]
            group_keys = keys[idx : idx + clones]

            if (
                self.scan
                and key is not None
                and clones > 1
                and self._scan_enabled_clone_groups[i]
                and (self._scan_static_clone_groups[i] is not None)
            ):
                static_group = self._scan_static_clone_groups[i]
                first = jax.vmap(ft.partial(group_models[0], key=group_keys[0]))(xi)
                group_lat = self._reshape_latents(first)
                dynamic = stack_scan_dynamics(group_models[1:], static_group)
                if dynamic is not None and static_group is not None:
                    scan_x = jnp.broadcast_to(xi, (clones - 1, xi.shape[0]))

                    def _step(
                        carry: Array, layer: Any, data_i: tuple[Array, Array]
                    ) -> Array:
                        xi_i, key_i = data_i
                        out_i = jax.vmap(ft.partial(layer, key=key_i))(xi_i)
                        return carry * self._reshape_latents(out_i)

                    group_lat = scan_apply_with_data(
                        dynamic,
                        static_group,
                        group_lat,
                        (scan_x, group_keys[1:]),
                        _step,
                    )
                else:
                    for model_i, key_i in zip(
                        group_models[1:], group_keys[1:], strict=True
                    ):
                        out_i = jax.vmap(ft.partial(model_i, key=key_i))(xi)
                        group_lat = group_lat * self._reshape_latents(out_i)
                outputs_dim.append(group_lat)
            else:
                clones_lat = []
                for model_i, key_i in zip(group_models, group_keys, strict=True):
                    out_i = jax.vmap(ft.partial(model_i, key=key_i))(xi)
                    clones_lat.append(self._reshape_latents(out_i))
                outputs_dim.append(ft.reduce(jnp.multiply, clones_lat))
            idx += clones

        if len(outputs_dim) == 1:
            out = contract("nlo->no", outputs_dim[0])
        else:
            out = contract(_contract_str(len(outputs_dim)), *outputs_dim)

        if jnp.iscomplexobj(out) and not self.keep_outputs_complex:
            out = jnp.real(out)
        out = self.output_activation(out)
        if self.out_size == "scalar":
            out = jnp.squeeze(out, axis=-1)
        return out

    def _split_key(self, key: EvalKey, /) -> tuple[None, ...] | Array:
        return split_eval_key(key, len(self.models))
