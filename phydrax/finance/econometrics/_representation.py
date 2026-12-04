#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable financial representation adapters over native Phydrax substrates.

This module exposes strictly general-purpose, market-agnostic representation
building blocks for end-to-end differentiable quantitative modeling:

- :class:`StreamingSignatureEncoder`: online causal path-signature features via
  :class:`phydrax.stochastic.SignatureRecurrentCell` and
  :func:`phydrax.nn.layers.run_recurrent`.
- :class:`CrossSectionalRankTransform`: differentiable cross-sectional rank and
  top-k transforms via :mod:`phydrax.transport` ordering primitives.
- :class:`DifferentiableTreeAdapter`: end-to-end differentiable soft gradient-
  boosted trees via :mod:`phydrax.ml.tree`.
- :class:`IrregularSSMForecastAdapter`: continuous-time irregular-schedule
  selective state-space forecasting via :class:`SelectiveStateSpaceMixer`.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._dtype_names import join_precision_dtype
from ..._model._frozen import FrozenModel
from ..._strict import StrictModule
from ..._validation import positive_integer
from ...ml import fit as ml_fit
from ...ml._contracts import FitResult
from ...ml.tree import (
    SoftGradientBoostedTrees,
    SoftGradientBoostedTreesRecipe,
    SoftObjective,
    TemperatureSchedule,
    TreeEnsemble,
)
from ...nn.layers._recurrent import RecurrentBatch, RecurrentResult, run_recurrent
from ...nn.operator.architectures.dynamics._selective_state_space_mixer import (
    SelectiveExecution,
    SelectiveInputIntegration,
    SelectiveStateSpaceDiagnostics,
    SelectiveStateSpaceMixer,
)
from ...stochastic._signature_recurrent import (
    SignatureRecurrentCell,
    SignatureRecurrentState,
)
from ...transport._fast_order import fast_soft_rank
from ...transport._ordering import (
    ordered_ranks,
    PAVOrdering,
    SinkhornOrdering,
    StraightThroughOrdering,
    WeightedPAVOrdering,
)
from ...transport._soft import soft_topk_values
from ...typing import checked, parse, PRNGKey


type CrossSectionalRankMode = Literal[
    "pav",
    "weighted_pav",
    "sinkhorn",
    "straight_through_pav",
]


def _as_real_floating(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    return array


@final
class StreamingSignatureEncoder(StrictModule):
    """Causal streaming path-signature encoder backed by :class:`SignatureRecurrentCell`.

    Transforms sequential state streams ``(..., time, input_dimension)`` into
    exact online Chen-updated truncated signature vectors. When ``include_time``
    is ``True``, a monotonic coordinate channel is prepended to each observation
    before signature accumulation.
    """

    cell: SignatureRecurrentCell
    input_dimension: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    include_time: bool = eqx.field(static=True)
    include_scalar: bool = eqx.field(static=True)

    def __init__(
        self,
        input_dimension: int,
        depth: int = 2,
        *,
        include_time: bool = True,
        include_scalar: bool = False,
    ) -> None:
        resolved_dim = positive_integer(input_dimension, "input_dimension")
        resolved_depth = positive_integer(depth, "depth")
        if not isinstance(include_time, bool):
            raise TypeError("include_time must be a bool.")
        if not isinstance(include_scalar, bool):
            raise TypeError("include_scalar must be a bool.")
        augmented_dim = resolved_dim + (1 if include_time else 0)
        self.cell = SignatureRecurrentCell(
            augmented_dim,
            resolved_depth,
            include_scalar=include_scalar,
        )
        self.input_dimension = resolved_dim
        self.depth = resolved_depth
        self.include_time = include_time
        self.include_scalar = include_scalar

    @property
    def output_size(self) -> int:
        return self.cell.output_size

    def initial_state(
        self,
        case_shape: tuple[int, ...] = (),
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> SignatureRecurrentState:
        return self.cell.initial_state(case_shape, dtype=jnp.dtype(dtype))

    def _augment_step(
        self,
        observation: Array,
        time: ArrayLike | None,
        /,
    ) -> Array:
        if not self.include_time:
            if time is not None:
                raise ValueError("time cannot be passed when include_time is False.")
            return observation
        if time is None:
            raise ValueError("time must be provided for step when include_time is True.")
        time_array = _as_real_floating(time, "time").astype(observation.dtype)
        expected_prefix = observation.shape[:-1]
        if time_array.shape != expected_prefix:
            raise ValueError(
                f"time must have shape {expected_prefix}; got {time_array.shape}."
            )
        return jnp.concatenate((time_array[..., None], observation), axis=-1)

    @checked
    def step(
        self,
        state: SignatureRecurrentState,
        observation: ArrayLike,
        /,
        *,
        time: ArrayLike | None = None,
    ) -> tuple[SignatureRecurrentState, Array]:
        obs = _as_real_floating(observation, "observation")
        if obs.ndim < 1 or obs.shape[-1] != self.input_dimension:
            raise ValueError(
                "observation must have trailing dimension "
                f"{self.input_dimension}; got shape {obs.shape}."
            )
        point = self._augment_step(obs, time)
        return self.cell.step(state, point)

    def encode_stream(
        self,
        observations: ArrayLike,
        /,
        *,
        times: ArrayLike | None = None,
        valid: ArrayLike | None = None,
        reset: ArrayLike | None = None,
        initial_state: SignatureRecurrentState | None = None,
    ) -> RecurrentResult:
        """Encode a packed observation sequence causally with streaming carry."""
        obs = _as_real_floating(observations, "observations")
        if obs.ndim < 2 or obs.shape[-1] != self.input_dimension:
            raise ValueError(
                "observations must have shape (..., time, input_dimension) with "
                f"input_dimension={self.input_dimension}; got {obs.shape}."
            )
        prefix = obs.shape[:-1]
        length = obs.shape[-2]
        if length <= 0:
            raise ValueError("observations sequence length must be positive.")

        if self.include_time:
            if times is None:
                base_times = jnp.arange(length, dtype=obs.dtype)
                time_array = jnp.broadcast_to(base_times, prefix)
            else:
                time_array = _as_real_floating(times, "times").astype(obs.dtype)
                if time_array.shape == (length,):
                    time_array = jnp.broadcast_to(time_array, prefix)
                elif time_array.shape != prefix:
                    raise ValueError(
                        f"times must have shape {(length,)} or {prefix}; got {time_array.shape}."
                    )
            augmented = jnp.concatenate((time_array[..., None], obs), axis=-1)
        else:
            if times is not None:
                raise ValueError("times cannot be passed when include_time is False.")
            augmented = obs
            time_array = None

        if valid is None:
            valid_array = jnp.ones(prefix, dtype=jnp.bool_)
        else:
            valid_array = jnp.asarray(valid, dtype=jnp.bool_)
            if valid_array.shape != prefix:
                raise ValueError(
                    f"valid must have shape {prefix}; got {valid_array.shape}."
                )

        batch = RecurrentBatch(
            augmented,
            valid_array,
            reset=reset,
            time=time_array,
        )
        return run_recurrent(self.cell, batch, initial_state=initial_state)

    def __call__(
        self,
        observations: ArrayLike,
        /,
        *,
        times: ArrayLike | None = None,
        valid: ArrayLike | None = None,
        reset: ArrayLike | None = None,
        initial_state: SignatureRecurrentState | None = None,
    ) -> Array:
        result = self.encode_stream(
            observations,
            times=times,
            valid=valid,
            reset=reset,
            initial_state=initial_state,
        )
        return jnp.asarray(result.outputs)


@final
class CrossSectionalRankTransform(StrictModule):
    """Differentiable cross-sectional ranking and soft top-k selection.

    Wraps :mod:`phydrax.transport` ordering operators (:func:`fast_soft_rank`,
    :class:`PAVOrdering`, :class:`WeightedPAVOrdering`, :class:`SinkhornOrdering`,
    :class:`StraightThroughOrdering`, and :func:`soft_topk_values`) to produce
    end-to-end differentiable cross-sectional rank representations.
    """

    mode: CrossSectionalRankMode = eqx.field(static=True)
    temperature: float = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    descending: bool = eqx.field(static=True)
    center: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: CrossSectionalRankMode = "pav",
        temperature: float = 0.25,
        axis: int = -1,
        descending: bool = False,
        center: bool = True,
    ) -> None:
        resolved_mode = parse(mode, CrossSectionalRankMode, "mode")
        resolved_temperature = float(temperature)
        if not math.isfinite(resolved_temperature) or resolved_temperature <= 0.0:
            raise ValueError("temperature must be finite and strictly positive.")
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError("axis must be an integer.")
        if not isinstance(descending, bool):
            raise TypeError("descending must be a bool.")
        if not isinstance(center, bool):
            raise TypeError("center must be a bool.")
        self.mode = resolved_mode
        self.temperature = resolved_temperature
        self.axis = axis
        self.descending = descending
        self.center = center

    def _raw_ranks(self, scores: Array, weights: Array | None, /) -> Array:
        match self.mode:
            case "pav":
                if weights is not None:
                    raise ValueError(
                        "weights are only supported for 'weighted_pav' or 'sinkhorn' modes."
                    )
                return fast_soft_rank(
                    scores,
                    temperature=self.temperature,
                    axis=self.axis,
                    descending=self.descending,
                )
            case "weighted_pav":
                if weights is None:
                    raise ValueError(
                        "mode='weighted_pav' requires strictly positive weights."
                    )
                return ordered_ranks(
                    scores,
                    WeightedPAVOrdering(self.temperature),
                    weights=weights,
                    axis=self.axis,
                    descending=self.descending,
                )
            case "sinkhorn":
                return ordered_ranks(
                    scores,
                    SinkhornOrdering(self.temperature),
                    weights=weights,
                    axis=self.axis,
                    descending=self.descending,
                )
            case "straight_through_pav":
                if weights is not None:
                    raise ValueError(
                        "weights are not supported with mode='straight_through_pav'."
                    )
                return ordered_ranks(
                    scores,
                    StraightThroughOrdering(PAVOrdering(self.temperature)),
                    axis=self.axis,
                    descending=self.descending,
                )
            case _:
                assert_never(self.mode)

    def __call__(
        self,
        scores: ArrayLike,
        /,
        *,
        weights: ArrayLike | None = None,
    ) -> Array:
        score_array = _as_real_floating(scores, "scores")
        if score_array.ndim < 1:
            raise ValueError("scores must have at least one dimension.")
        axis_size = score_array.shape[self.axis]
        if axis_size <= 0:
            raise ValueError("Ranked cross-sectional axis must be non-empty.")
        weight_array = (
            None
            if weights is None
            else _as_real_floating(weights, "weights").astype(score_array.dtype)
        )
        ranks = self._raw_ranks(score_array, weight_array)
        if axis_size == 1:
            return jnp.zeros_like(ranks)
        if self.mode == "weighted_pav":
            if weight_array is None:
                raise ValueError(
                    "mode='weighted_pav' requires strictly positive weights."
                )
            scale = jnp.sum(weight_array, axis=self.axis, keepdims=True).astype(
                ranks.dtype
            )
        else:
            scale = jnp.asarray(axis_size - 1, dtype=ranks.dtype)
        normalized = ranks / scale
        if self.center:
            return jnp.asarray(2.0, dtype=ranks.dtype) * normalized - jnp.asarray(
                1.0, dtype=ranks.dtype
            )
        return normalized

    def top_k_values(
        self,
        scores: ArrayLike,
        k: int,
        /,
        *,
        weights: ArrayLike | None = None,
    ) -> Array:
        """Return differentiable values in the top-``k`` cross-sectional bins."""
        score_array = _as_real_floating(scores, "scores")
        if score_array.ndim < 1:
            raise ValueError("scores must have at least one dimension.")
        resolved_k = positive_integer(k, "k")
        axis_size = score_array.shape[self.axis]
        if resolved_k > axis_size:
            raise ValueError(f"k ({resolved_k}) cannot exceed axis size ({axis_size}).")
        weight_array = (
            None
            if weights is None
            else _as_real_floating(weights, "weights").astype(score_array.dtype)
        )
        values = soft_topk_values(
            score_array,
            resolved_k,
            weights=weight_array,
            axis=self.axis,
            epsilon=self.temperature,
        )
        if self.descending:
            return jnp.flip(values, axis=self.axis)
        return values


@final
class DifferentiableTreeAdapter(StrictModule):
    """Differentiable soft gradient-boosted tree adapter over :mod:`phydrax.ml.tree`.

    Retains the fitted :class:`SoftGradientBoostedTrees` parameters as dynamic
    JAX leaves so downstream portfolio or decision losses can backpropagate
    directly through tree gates, thresholds, and leaf values.
    """

    model: SoftGradientBoostedTrees
    feature_count: int = eqx.field(static=True)

    @checked
    def __init__(self, model: SoftGradientBoostedTrees) -> None:
        self.model = model
        self.feature_count = model.in_size

    def __call__(self, features: ArrayLike, /) -> Array:
        x = _as_real_floating(features, "features")
        if x.ndim < 1 or x.shape[-1] != self.feature_count:
            raise ValueError(
                f"features must have trailing dimension {self.feature_count}; got {x.shape}."
            )
        return self.model(x)

    def predict_raw(self, features: ArrayLike, /) -> Array:
        x = _as_real_floating(features, "features")
        if x.ndim < 1 or x.shape[-1] != self.feature_count:
            raise ValueError(
                f"features must have trailing dimension {self.feature_count}; got {x.shape}."
            )
        return self.model.predict_raw(x)

    def feature_gate_probabilities(self) -> Array:
        """Return mean differentiable gate selection probabilities per feature."""
        probs = self.model.feature_probabilities()
        reduce_axes = tuple(range(probs.ndim - 1))
        return jnp.mean(probs, axis=reduce_axes)

    def harden(self) -> TreeEnsemble:
        """Return an independent axis-aligned hard :class:`TreeEnsemble`."""
        return self.model.harden()


@final
class DifferentiableTreeFitResult(StrictModule):
    """Container pairing :class:`DifferentiableTreeAdapter` with native fit evidence."""

    adapter: DifferentiableTreeAdapter
    fit_result: FitResult
    valid: Array
    objective: Array


@checked
def fit_differentiable_tree(
    features: ArrayLike,
    targets: ArrayLike,
    /,
    *,
    key: PRNGKey,
    n_estimators: int = 8,
    depth: int = 2,
    iterations: int = 120,
    learning_rate: float = 0.05,
    objective: SoftObjective = "squared_error",
    initial_temperature: float = 1.0,
    final_temperature: float = 0.2,
    temperature_schedule: TemperatureSchedule = "geometric",
    sparsity: float = 0.0,
    tree_learning_rate: float = 0.25,
    sample_weight: ArrayLike | None = None,
) -> DifferentiableTreeFitResult:
    """Fit a differentiable :class:`DifferentiableTreeAdapter` on continuous features."""
    x = _as_real_floating(features, "features")
    y = _as_real_floating(targets, "targets")
    if x.ndim < 2:
        raise ValueError("features must have shape (..., samples, feature_count).")
    recipe = SoftGradientBoostedTreesRecipe(
        n_estimators=n_estimators,
        depth=depth,
        iterations=iterations,
        learning_rate=learning_rate,
        objective=objective,
        initial_temperature=initial_temperature,
        final_temperature=final_temperature,
        temperature_schedule=temperature_schedule,
        sparsity=sparsity,
        tree_learning_rate=tree_learning_rate,
    )
    fitted = ml_fit(recipe, x, y, sample_weight=sample_weight, key=key)
    raw_model = fitted.model
    model = raw_model.as_trainable() if isinstance(raw_model, FrozenModel) else raw_model
    if not isinstance(model, SoftGradientBoostedTrees):
        raise TypeError("Expected SoftGradientBoostedTrees from tree fit.")
    adapter = DifferentiableTreeAdapter(model)
    return DifferentiableTreeFitResult(
        adapter=adapter,
        fit_result=fitted,
        valid=jnp.asarray(fitted.valid, dtype=jnp.bool_),
        objective=jnp.asarray(fitted.diagnostics.objective),
    )


@final
class IrregularSSMForecastAdapter(StrictModule):
    """Irregular-timestamp state-space sequence forecaster via :class:`SelectiveStateSpaceMixer`.

    Handles non-uniform inter-observation durations, explicit padding masks, and
    segment resets using exact exponential ZOH/linear discretization. Supports
    both serial recurrent evaluation and mathematically identical parallel
    associative scan execution, exposing step-extrapolation diagnostics.
    """

    mixer: SelectiveStateSpaceMixer
    readout_weight: Array
    readout_bias: Array
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        state_size: int = 16,
        hidden_channels: int | None = None,
        input_integration: SelectiveInputIntegration = "zoh",
        execution: SelectiveExecution = "recurrent",
        initial_decay: float = 0.25,
        min_decay: float = 1e-4,
        min_step_scale: float = 1e-4,
        training_delta_range: tuple[float, float] | None = None,
        dtype: DTypeLike = jnp.float64,
        key: PRNGKey,
    ) -> None:
        in_dim = positive_integer(in_channels, "in_channels")
        out_dim = positive_integer(out_channels, "out_channels")
        hid_dim = (
            in_dim
            if hidden_channels is None
            else positive_integer(hidden_channels, "hidden_channels")
        )
        real_dtype = jnp.dtype(dtype)
        if not jnp.issubdtype(real_dtype, jnp.floating):
            raise TypeError("dtype must be a real floating dtype.")
        mixer_key, head_key = jax.random.split(key, 2)
        self.mixer = SelectiveStateSpaceMixer(
            in_channels=in_dim,
            out_channels=hid_dim,
            state_size=state_size,
            input_integration=input_integration,
            execution=execution,
            initial_decay=initial_decay,
            min_decay=min_decay,
            min_step_scale=min_step_scale,
            training_delta_range=training_delta_range,
            dtype=real_dtype,
            key=mixer_key,
        )
        scale = jnp.asarray(1.0 / math.sqrt(hid_dim), dtype=real_dtype)
        self.readout_weight = (
            jax.random.normal(head_key, (out_dim, hid_dim), dtype=real_dtype) * scale
        )
        self.readout_bias = jnp.zeros((out_dim,), dtype=real_dtype)
        self.in_channels = in_dim
        self.out_channels = out_dim
        self.hidden_channels = hid_dim

    def evaluate_with_diagnostics(
        self,
        inputs: ArrayLike,
        times: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
        reset: ArrayLike | None = None,
        initial_state: ArrayLike | None = None,
        execution: SelectiveExecution | None = None,
    ) -> tuple[Array, SelectiveStateSpaceDiagnostics]:
        """Evaluate irregular sequence forecasts and physical-step diagnostics."""
        mixer_dtype = self.mixer.raw_decay.dtype
        x = _as_real_floating(inputs, "inputs").astype(mixer_dtype)
        t = _as_real_floating(times, "times").astype(mixer_dtype)
        mask_arr = None if mask is None else jnp.asarray(mask, dtype=jnp.bool_)
        reset_arr = None if reset is None else jnp.asarray(reset, dtype=jnp.bool_)
        state_arr = (
            None
            if initial_state is None
            else _as_real_floating(initial_state, "initial_state").astype(mixer_dtype)
        )
        hidden, diagnostics = self.mixer.evaluate_with_diagnostics(
            x,
            t,
            mask=mask_arr,
            reset=reset_arr,
            initial_state=state_arr,
            execution=execution,
        )
        out_dtype = jnp.dtype(
            join_precision_dtype(
                hidden.dtype, self.readout_weight.dtype, self.readout_bias.dtype
            )
        )
        bias = jnp.reshape(
            self.readout_bias.astype(out_dtype),
            (1,) * (hidden.ndim - 1) + (self.out_channels,),
        )
        forecast = (
            hidden.astype(out_dtype) @ self.readout_weight.astype(out_dtype).T + bias
        )
        if mask_arr is not None:
            forecast = jnp.where(mask_arr[..., None], forecast, jnp.zeros_like(forecast))
        return forecast, diagnostics

    def __call__(
        self,
        inputs: ArrayLike,
        times: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
        reset: ArrayLike | None = None,
        initial_state: ArrayLike | None = None,
        execution: SelectiveExecution | None = None,
    ) -> Array:
        forecast, _ = self.evaluate_with_diagnostics(
            inputs,
            times,
            mask=mask,
            reset=reset,
            initial_state=initial_state,
            execution=execution,
        )
        return forecast


__all__ = [
    "CrossSectionalRankMode",
    "CrossSectionalRankTransform",
    "DifferentiableTreeAdapter",
    "DifferentiableTreeFitResult",
    "IrregularSSMForecastAdapter",
    "StreamingSignatureEncoder",
    "fit_differentiable_tree",
]
