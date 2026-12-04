#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Queue-reactive and exponential Hawkes order-flow references."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ...stochastic import ExponentialHawkesProcess, SumOfExponentialsHawkesProcess
from ...stochastic._jump import JumpProcess
from ...typing import checked, parse


type HawkesHistorySide = Literal["left", "ordered"]


def _identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _finite_vector(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{owner} must be a nonempty rank-one vector.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    array = array.astype(inexact_result_type(array))
    if not bool(jnp.all(jnp.isfinite(array))):
        raise ValueError(f"{owner} must be finite.")
    return array


def _finite_matrix(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{owner} must be a nonempty rank-two matrix.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    array = array.astype(inexact_result_type(array))
    if not bool(jnp.all(jnp.isfinite(array))):
        raise ValueError(f"{owner} must be finite.")
    return array


@final
class QueueReactiveModel(StrictModule):
    """Exponential-link channel intensities driven by normalized queue depth."""

    baseline_intensity: Array
    queue_loading: Array
    action_loading: Array
    channel_queue_deltas: Array
    num_channels: int = eqx.field(static=True)
    num_queues: int = eqx.field(static=True)
    action_size: int = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        baseline_intensity: ArrayLike,
        queue_loading: ArrayLike,
        action_loading: ArrayLike,
        channel_queue_deltas: ArrayLike,
        /,
        *,
        model_id: str,
    ) -> None:
        baseline = _finite_vector(baseline_intensity, "baseline_intensity")
        queue_coefficients = _finite_matrix(queue_loading, "queue_loading")
        action_coefficients = _finite_matrix(action_loading, "action_loading")
        deltas = _finite_matrix(channel_queue_deltas, "channel_queue_deltas")
        channels = baseline.size
        if bool(jnp.any(baseline < jnp.asarray(0.0, dtype=baseline.dtype))):
            raise ValueError("baseline_intensity must be nonnegative.")
        if queue_coefficients.shape[0] != channels:
            raise ValueError("queue_loading must have one row per channel.")
        if action_coefficients.shape[0] != channels:
            raise ValueError("action_loading must have one row per channel.")
        if deltas.shape != queue_coefficients.shape:
            raise ValueError(
                "channel_queue_deltas must match the channel-by-queue layout."
            )
        dtype = inexact_result_type(
            baseline, queue_coefficients, action_coefficients, deltas
        )
        self.baseline_intensity = baseline.astype(dtype)
        self.queue_loading = queue_coefficients.astype(dtype)
        self.action_loading = action_coefficients.astype(dtype)
        self.channel_queue_deltas = deltas.astype(dtype)
        self.num_channels = channels
        self.num_queues = queue_coefficients.shape[1]
        self.action_size = action_coefficients.shape[1]
        self.model_id = _identifier(model_id, "model_id")

    def intensities(self, queue_depth: ArrayLike, action: ArrayLike, /) -> Array:
        """Evaluate nonnegative intensities for one declared queue/action state."""

        queues = jnp.asarray(queue_depth)
        controls = jnp.asarray(action)
        if queues.shape != (self.num_queues,):
            raise ValueError(f"queue_depth must have shape ({self.num_queues},).")
        if controls.shape != (self.action_size,):
            raise ValueError(f"action must have shape ({self.action_size},).")
        if jnp.issubdtype(queues.dtype, jnp.complexfloating) or jnp.issubdtype(
            controls.dtype, jnp.complexfloating
        ):
            raise TypeError("queue_depth and action must be real-valued.")
        dtype = inexact_result_type(
            queues,
            controls,
            self.baseline_intensity,
            self.queue_loading,
            self.action_loading,
        )
        queues = queues.astype(dtype)
        controls = controls.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        queues = eqx.error_if(
            queues,
            ~jnp.all(jnp.isfinite(queues)) | jnp.any(queues < zero),
            "queue_depth must be finite and nonnegative.",
        )
        controls = eqx.error_if(
            controls,
            ~jnp.all(jnp.isfinite(controls)),
            "action must be finite.",
        )
        total = jnp.sum(queues)
        positive_total = total > zero
        # Guard divisor before division so reverse-mode VJP at zero queue is finite.
        safe_total = jnp.where(positive_total, total, one)
        normalized = jnp.where(
            positive_total, queues / safe_total, jnp.zeros_like(queues)
        )
        log_multiplier = (
            self.queue_loading.astype(dtype) @ normalized
            + self.action_loading.astype(dtype) @ controls
        )
        values = self.baseline_intensity.astype(dtype) * jnp.exp(log_multiplier)
        values = eqx.error_if(
            values,
            ~jnp.all(jnp.isfinite(values)),
            "Queue-reactive intensities overflowed or became nonfinite.",
        )
        return values

    def apply_channel(self, queue_depth: ArrayLike, channel: ArrayLike, /) -> Array:
        """Apply one queue delta, masking decrements that would cross zero."""

        queues = jnp.asarray(queue_depth)
        channel_value = jnp.asarray(channel)
        if queues.shape != (self.num_queues,):
            raise ValueError(f"queue_depth must have shape ({self.num_queues},).")
        if jnp.issubdtype(queues.dtype, jnp.complexfloating):
            raise TypeError("queue_depth must be real-valued.")
        if channel_value.shape != () or not jnp.issubdtype(
            channel_value.dtype, jnp.integer
        ):
            raise TypeError("channel must be an integer scalar.")
        dtype = inexact_result_type(queues, self.channel_queue_deltas)
        queues = queues.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)
        num_ch_i32 = jnp.asarray(self.num_channels, dtype=jnp.int32)
        channel_i32 = channel_value.astype(jnp.int32)
        queues = eqx.error_if(
            queues,
            (channel_i32 < zero_i32) | (channel_i32 >= num_ch_i32),
            "channel lies outside the declared channel layout.",
        )
        safe_channel = jnp.clip(
            channel_i32, zero_i32, jnp.asarray(self.num_channels - 1, dtype=jnp.int32)
        )
        delta = self.channel_queue_deltas.astype(dtype)[safe_channel]
        candidate = queues + delta
        return jnp.where(candidate < zero, queues, candidate)


@final
class QueueIntensityEvidence(StrictModule):
    """Finite/nonnegative diagnostics over caller-supplied queue/action probes."""

    minimum_intensity: Array
    maximum_intensity: Array
    finite: Array
    nonnegative: Array
    passed: Array
    model_id: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def diagnose_queue_intensities(
    model: QueueReactiveModel,
    queue_depths: ArrayLike,
    actions: ArrayLike,
    /,
) -> QueueIntensityEvidence:
    """Evaluate paired queue/action probes without extrapolating beyond them."""

    if not isinstance(model, QueueReactiveModel):
        raise TypeError("model must be a QueueReactiveModel.")
    queues = jnp.asarray(queue_depths)
    controls = jnp.asarray(actions)
    if queues.ndim != 2 or queues.shape[0] == 0 or queues.shape[1] != model.num_queues:
        raise ValueError(
            f"queue_depths must have shape (probes, {model.num_queues}) with probes >= 1."
        )
    if controls.shape != (queues.shape[0], model.action_size):
        raise ValueError(
            f"actions must have shape ({queues.shape[0]}, {model.action_size})."
        )
    values = jax.vmap(model.intensities)(queues, controls)
    zero = jnp.asarray(0.0, dtype=values.dtype)
    finite = jnp.all(jnp.isfinite(values))
    nonnegative = jnp.all(values >= zero)
    return QueueIntensityEvidence(
        minimum_intensity=jnp.min(values),
        maximum_intensity=jnp.max(values),
        finite=finite,
        nonnegative=nonnegative,
        passed=finite & nonnegative,
        model_id=model.model_id,
        scope="caller-supplied-queue-action-probes-only",
    )


def queue_reactive_jump_process(
    model: QueueReactiveModel,
    /,
    *,
    process_id: str,
) -> JumpProcess:
    """Adapt queue dynamics to the generic jump substrate used by control rollouts."""

    if not isinstance(model, QueueReactiveModel):
        raise TypeError("model must be a QueueReactiveModel.")

    def intensity(
        time: ArrayLike, state: ArrayLike, controlled_args: tuple[Array, object]
    ) -> Array:
        del time
        action, _ = controlled_args
        return model.intensities(state, action)

    def jump(
        state: ArrayLike,
        channel: ArrayLike,
        mark: ArrayLike,
        controlled_args: tuple[Array, object],
    ) -> Array:
        del mark, controlled_args
        return model.apply_channel(state, channel)

    return JumpProcess(
        intensity,
        jump,
        state_shape=(model.num_queues,),
        num_channels=model.num_channels,
        process_id=_identifier(process_id, "process_id"),
    )


@final
class HawkesOrderFlowModel(StrictModule):
    """Multichannel Hawkes order-flow law composing stochastic Hawkes kernels."""

    process: ExponentialHawkesProcess | SumOfExponentialsHawkesProcess
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        baseline_intensity: ArrayLike,
        excitation: ArrayLike,
        decay_rates: ArrayLike,
        /,
        *,
        model_id: str,
    ) -> None:
        baseline = jnp.asarray(baseline_intensity)
        excitation_array = jnp.asarray(excitation)
        decay = jnp.asarray(decay_rates)
        if (
            jnp.issubdtype(baseline.dtype, jnp.complexfloating)
            or jnp.issubdtype(excitation_array.dtype, jnp.complexfloating)
            or jnp.issubdtype(decay.dtype, jnp.complexfloating)
        ):
            raise TypeError("Hawkes parameters must be real-valued.")
        if baseline.ndim != 1 or baseline.size == 0:
            raise ValueError("baseline_intensity must be a nonempty rank-one vector.")
        channels = baseline.shape[0]
        process: ExponentialHawkesProcess | SumOfExponentialsHawkesProcess
        if excitation_array.ndim == 2:
            if excitation_array.shape != (channels, channels):
                raise ValueError(
                    "excitation must have shape (num_channels, num_channels), with "
                    "rows as affected channels and columns as event channels."
                )
            if decay.shape == (channels,):
                decay_matrix = jnp.broadcast_to(decay[:, None], (channels, channels))
            elif decay.shape == (channels, channels):
                decay_matrix = decay
            else:
                raise ValueError(
                    "decay_rates must have shape (num_channels,) or "
                    "(num_channels, num_channels)."
                )
            process = ExponentialHawkesProcess(baseline, excitation_array, decay_matrix)
        elif excitation_array.ndim == 3:
            if excitation_array.shape[0] < 1 or excitation_array.shape[1:] != (
                channels,
                channels,
            ):
                raise ValueError(
                    "multi-kernel excitation must have shape "
                    "(num_kernels, num_channels, num_channels)."
                )
            process = SumOfExponentialsHawkesProcess(baseline, excitation_array, decay)
        else:
            raise ValueError(
                "excitation must have shape (num_channels, num_channels) or "
                "(num_kernels, num_channels, num_channels)."
            )
        self.process = process
        self.model_id = _identifier(model_id, "model_id")

    @classmethod
    @checked
    def from_process(
        cls,
        process: ExponentialHawkesProcess | SumOfExponentialsHawkesProcess,
        /,
        *,
        model_id: str,
    ) -> HawkesOrderFlowModel:
        """Wrap an existing stochastic Hawkes process with order-flow identity."""

        return cls(
            process.baseline,
            process.excitation,
            process.decay,
            model_id=model_id,
        )

    @property
    def num_channels(self) -> int:
        return self.process.channel_count

    @property
    def kernel_count(self) -> int:
        return (
            self.process.kernel_count
            if isinstance(self.process, SumOfExponentialsHawkesProcess)
            else 1
        )

    @property
    def baseline_intensity(self) -> Array:
        return self.process.baseline

    @property
    def excitation(self) -> Array:
        return self.process.excitation

    @property
    def decay_rates(self) -> Array:
        return self.process.decay

    @property
    def branching_matrix(self) -> Array:
        return self.process.branching_matrix

    @property
    def spectral_radius(self) -> Array:
        return self.process.spectral_radius

    @property
    def stable(self) -> Array:
        return self.process.stable

    def decay_excitation(
        self, excitation_state: ArrayLike, elapsed: ArrayLike, /
    ) -> Array:
        state = jnp.asarray(excitation_state)
        duration = jnp.asarray(elapsed)
        if jnp.issubdtype(state.dtype, jnp.complexfloating) or jnp.issubdtype(
            duration.dtype, jnp.complexfloating
        ):
            raise TypeError("excitation_state and elapsed must be real-valued.")
        if duration.shape != ():
            raise ValueError("elapsed must be a scalar.")
        dtype = inexact_result_type(state, duration, self.process.decay)
        state = state.astype(dtype)
        duration = duration.astype(dtype)
        if state.shape == self.process.excitation.shape:
            decay = self.process.decay.astype(dtype)
        elif isinstance(self.process, ExponentialHawkesProcess) and state.shape == (
            self.num_channels,
        ):
            non_uniform = jnp.any(self.process.decay != self.process.decay[:, :1])
            state = eqx.error_if(
                state,
                non_uniform,
                "vector excitation_state requires source-independent per-channel decay rates.",
            )
            decay = self.process.decay[:, 0].astype(dtype)
        else:
            raise ValueError(
                f"excitation_state must have shape {self.process.excitation.shape}"
                + (
                    f" or ({self.num_channels},)."
                    if isinstance(self.process, ExponentialHawkesProcess)
                    else "."
                )
            )
        invalid = (
            ~jnp.isfinite(duration)
            | (duration < 0.0)
            | jnp.any(~jnp.isfinite(state) | (state < 0.0))
        )
        state = eqx.error_if(
            state,
            invalid,
            "excitation_state and elapsed must be finite and nonnegative.",
        )
        return state * jnp.exp(-decay * duration)

    def apply_event(self, excitation_state: ArrayLike, channel: ArrayLike, /) -> Array:
        state = jnp.asarray(excitation_state)
        channel_value = jnp.asarray(channel)
        if jnp.issubdtype(state.dtype, jnp.complexfloating):
            raise TypeError("excitation_state must be real-valued.")
        if channel_value.shape != () or not jnp.issubdtype(
            channel_value.dtype, jnp.integer
        ):
            raise TypeError("channel must be an integer scalar.")
        dtype = inexact_result_type(state, self.process.excitation)
        state = state.astype(dtype)
        out_of_range = (channel_value < 0) | (channel_value >= self.num_channels)
        state = eqx.error_if(
            state,
            out_of_range,
            "channel lies outside the declared channel layout.",
        )
        safe_channel = jnp.clip(channel_value, 0, self.num_channels - 1)
        if state.shape == self.process.excitation.shape:
            return state.at[..., safe_channel].add(
                self.process.excitation[..., safe_channel].astype(dtype)
            )
        if isinstance(self.process, ExponentialHawkesProcess) and state.shape == (
            self.num_channels,
        ):
            return state + self.process.excitation[:, safe_channel].astype(dtype)
        raise ValueError(
            f"excitation_state must have shape {self.process.excitation.shape}"
            + (
                f" or ({self.num_channels},)."
                if isinstance(self.process, ExponentialHawkesProcess)
                else "."
            )
        )


@final
class HawkesStabilityEvidence(StrictModule):
    """Spectral-radius evidence for the declared linear exponential Hawkes law."""

    branching_matrix: Array
    spectral_radius: Array
    stability_margin: Array
    tolerance: Array
    finite: Array
    stable: Array
    model_id: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def diagnose_hawkes_stability(
    model: HawkesOrderFlowModel,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> HawkesStabilityEvidence:
    """Check subcriticality of the integrated excitation matrix."""

    if not isinstance(model, HawkesOrderFlowModel):
        raise TypeError("model must be a HawkesOrderFlowModel.")
    threshold = float(tolerance)
    if not isfinite(threshold) or threshold < 0.0:
        raise ValueError("tolerance must be finite and nonnegative.")
    branching = model.process.branching_matrix
    radius = model.process.spectral_radius
    dtype = radius.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    threshold_arr = jnp.asarray(threshold, dtype=dtype)
    finite = jnp.isfinite(radius) & jnp.all(jnp.isfinite(branching))
    margin = one - radius
    stable = finite & (radius < one - threshold_arr)
    scope = (
        "linear-sum-of-exponentials-integrated-kernel-spectral-radius"
        if isinstance(model.process, SumOfExponentialsHawkesProcess)
        else "linear-exponential-integrated-kernel-spectral-radius"
    )
    return HawkesStabilityEvidence(
        branching_matrix=branching,
        spectral_radius=radius,
        stability_margin=margin,
        tolerance=threshold_arr,
        finite=finite,
        stable=stable,
        model_id=model.model_id,
        scope=scope,
    )


@final
class HawkesIntensityPath(StrictModule):
    """Causal intensities at supplied queries with an explicit history-side rule."""

    query_times: Array
    intensities: Array
    side: HawkesHistorySide = eqx.field(static=True)
    model_id: str = eqx.field(static=True)


def _hawkes_kernel_tensors(
    process: ExponentialHawkesProcess | SumOfExponentialsHawkesProcess,
    /,
) -> tuple[Array, Array, Array]:
    if isinstance(process, SumOfExponentialsHawkesProcess):
        return process.baseline, process.excitation, process.decay
    return process.baseline, process.excitation[None, :, :], process.decay[None, :, :]


def hawkes_intensity_path(
    model: HawkesOrderFlowModel,
    event_times: ArrayLike,
    event_channels: ArrayLike,
    query_times: ArrayLike,
    /,
    *,
    side: HawkesHistorySide = "left",
) -> HawkesIntensityPath:
    """Evaluate causal intensity in O((N + Q) * K) pure JAX via ``lax.scan``.

    ``left`` excludes events with time equal to a query. ``ordered`` includes all
    events at equal time, so it is intended only after their sequence has already
    been resolved by the caller.
    """

    if not isinstance(model, HawkesOrderFlowModel):
        raise TypeError("model must be a HawkesOrderFlowModel.")
    side = parse(side, HawkesHistorySide, "side")
    times = jnp.asarray(event_times)
    if times.ndim != 1 or jnp.issubdtype(times.dtype, jnp.complexfloating):
        raise TypeError("event_times must be a real rank-one vector.")
    channels = jnp.asarray(event_channels)
    if channels.shape != times.shape or not jnp.issubdtype(channels.dtype, jnp.integer):
        raise TypeError(
            "event_channels must be an integer vector aligned with event_times."
        )
    queries = jnp.asarray(query_times)
    if queries.ndim != 1 or queries.size == 0:
        raise ValueError("query_times must be a nonempty rank-one vector.")
    if jnp.issubdtype(queries.dtype, jnp.complexfloating):
        raise TypeError("query_times must be real-valued.")

    baseline_raw, excitation_raw, decay_raw = _hawkes_kernel_tensors(model.process)
    dtype = inexact_result_type(times, queries, baseline_raw, excitation_raw, decay_raw)
    times = times.astype(dtype)
    queries = queries.astype(dtype)
    channels = channels.astype(jnp.int32)
    baseline = baseline_raw.astype(dtype)
    excitation = excitation_raw.astype(dtype)
    decay = decay_raw.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    invalid_events = (
        jnp.any(~jnp.isfinite(times))
        | jnp.any(jnp.diff(times) < zero)
        | jnp.any((channels < 0) | (channels >= model.num_channels))
    )
    invalid_queries = jnp.any(~jnp.isfinite(queries)) | jnp.any(jnp.diff(queries) < zero)
    queries = eqx.error_if(
        queries,
        invalid_events | invalid_queries,
        "event_times and query_times must be finite and nondecreasing, with valid event_channels.",
    )

    event_count = times.shape[0]
    query_count = queries.shape[0]
    safe_channels = jnp.clip(channels, 0, model.num_channels - 1)
    all_times = jnp.concatenate((times, queries))
    all_is_query = jnp.concatenate(
        (
            jnp.zeros((event_count,), dtype=jnp.bool_),
            jnp.ones((query_count,), dtype=jnp.bool_),
        )
    )
    all_channels = jnp.concatenate(
        (safe_channels, jnp.zeros((query_count,), dtype=jnp.int32))
    )
    match side:
        case "left":
            # Queries precede events at equal timestamps so strictly prior events apply.
            priority = jnp.where(all_is_query, 0, 1).astype(jnp.int32)
        case "ordered":
            # Events precede queries at equal timestamps so same-time events are included.
            priority = jnp.where(all_is_query, 1, 0).astype(jnp.int32)
        case _:
            assert_never(side)

    order = jnp.lexsort((priority, all_times))
    sorted_times = all_times[order]
    sorted_is_query = all_is_query[order]
    sorted_channels = all_channels[order]

    def scan_step(
        carry: tuple[Array, Array],
        inputs: tuple[Array, Array, Array],
    ) -> tuple[tuple[Array, Array], Array]:
        state, prev_time = carry
        time, is_query, channel = inputs
        elapsed = jnp.maximum(time - prev_time, zero)
        decayed = state * jnp.exp(-decay * elapsed)
        intensity = baseline + jnp.sum(decayed, axis=(0, 2))
        next_state = jnp.where(
            is_query,
            decayed,
            decayed.at[:, :, channel].add(excitation[:, :, channel]),
        )
        return (next_state, time), intensity

    initial_state = jnp.zeros_like(excitation)
    _, sorted_intensities = jax.lax.scan(
        scan_step,
        (initial_state, sorted_times[0]),
        (sorted_times, sorted_is_query, sorted_channels),
    )
    inv_order = (
        jnp.empty_like(order).at[order].set(jnp.arange(order.shape[0], dtype=order.dtype))
    )
    query_intensities = sorted_intensities[inv_order[event_count:]]
    return HawkesIntensityPath(
        query_times=queries,
        intensities=query_intensities,
        side=side,
        model_id=model.model_id,
    )


__all__ = [
    "HawkesHistorySide",
    "HawkesIntensityPath",
    "HawkesOrderFlowModel",
    "HawkesStabilityEvidence",
    "QueueIntensityEvidence",
    "QueueReactiveModel",
    "diagnose_hawkes_stability",
    "diagnose_queue_intensities",
    "hawkes_intensity_path",
    "queue_reactive_jump_process",
]
