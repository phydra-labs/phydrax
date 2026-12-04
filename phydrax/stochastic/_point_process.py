#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from .._dtype_names import inexact_result_type
from .._strict import StrictModule
from ..typing import checked, parse, PRNGKey


type HawkesTiePolicy = Literal["simultaneous", "ordered"]
type HawkesLikelihoodStatus = Literal[0, 1, 2, 3]
type MarkImpactFn = Callable[[Array], ArrayLike]
type _HawkesSimulationCarry = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array
]

HAWKES_SUCCESS = 0
HAWKES_UNSTABLE = 1
HAWKES_NONPOSITIVE_INTENSITY = 2
HAWKES_NONFINITE = 3


@final
class PointProcessObservation(StrictModule):
    """A fixed-capacity marked point-process observation window."""

    times: Array
    channels: Array
    valid: Array
    start_time: Array
    end_time: Array
    capacity: int = eqx.field(static=True)
    channel_count: int = eqx.field(static=True)

    def __init__(
        self,
        times: ArrayLike,
        channels: ArrayLike,
        valid: ArrayLike,
        /,
        *,
        start_time: ArrayLike,
        end_time: ArrayLike,
        channel_count: int,
    ) -> None:
        times_ = jnp.asarray(times)
        channels_ = jnp.asarray(channels, dtype=jnp.int32)
        valid_ = jnp.asarray(valid, dtype=jnp.bool_)
        if times_.ndim != 1 or times_.shape[0] < 1:
            raise ValueError("times must have shape (capacity,) with capacity >= 1.")
        if channels_.shape != times_.shape or valid_.shape != times_.shape:
            raise ValueError("channels and valid must have the same shape as times.")
        if not jnp.issubdtype(times_.dtype, jnp.inexact):
            times_ = times_.astype(jnp.float64)
        channels_count = int(channel_count)
        if channels_count < 1:
            raise ValueError("channel_count must be positive.")
        start = jnp.asarray(start_time, dtype=times_.dtype)
        end = jnp.asarray(end_time, dtype=times_.dtype)
        if start.ndim != 0 or end.ndim != 0:
            raise ValueError("start_time and end_time must be scalars.")
        times_ = eqx.error_if(
            times_,
            ~jnp.isfinite(start) | ~jnp.isfinite(end) | (end <= start),
            "observation bounds must be finite and end_time must exceed start_time.",
        )
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)
        ch_i32 = jnp.asarray(channels_count, dtype=jnp.int32)
        invalid_prefix = jnp.any(valid_[1:] & ~valid_[:-1])
        invalid_time = jnp.any(
            valid_ & (~jnp.isfinite(times_) | (times_ < start) | (times_ >= end))
        )
        invalid_channel = jnp.any(
            valid_ & ((channels_ < zero_i32) | (channels_ >= ch_i32))
        )
        safe_times = jnp.where(valid_, times_, end)
        out_of_order = jnp.any(valid_[1:] & (safe_times[1:] < safe_times[:-1]))
        times_ = eqx.error_if(
            times_,
            invalid_prefix | invalid_time | invalid_channel | out_of_order,
            "active events must form a finite, ordered prefix inside the window with valid channels.",
        )
        self.times = times_
        self.channels = channels_
        self.valid = valid_
        self.start_time = start
        self.end_time = end
        self.capacity = times_.shape[0]
        self.channel_count = channels_count

    @property
    def event_count(self) -> Array:
        return jnp.sum(self.valid).astype(jnp.int32)


@final
class ExponentialHawkesProcess(StrictModule):
    """Linear multivariate Hawkes intensity with exponential kernels.

    ``excitation[target, source]`` is the instantaneous intensity jump caused by
    one source event. ``decay[target, source]`` is its exponential decay rate.
    """

    baseline: Array
    excitation: Array
    decay: Array
    branching_matrix: Array
    spectral_radius: Array
    stable: Array
    channel_count: int = eqx.field(static=True)

    def __init__(
        self,
        baseline: ArrayLike,
        excitation: ArrayLike,
        decay: ArrayLike,
        /,
    ) -> None:
        baseline_ = jnp.asarray(baseline)
        excitation_ = jnp.asarray(excitation)
        decay_ = jnp.asarray(decay)
        if baseline_.ndim != 1 or baseline_.shape[0] < 1:
            raise ValueError("baseline must have shape (channels,).")
        channels = baseline_.shape[0]
        if excitation_.shape != (channels, channels):
            raise ValueError("excitation must have shape (channels, channels).")
        if decay_.shape not in ((), (channels, channels)):
            raise ValueError("decay must be scalar or have shape (channels, channels).")
        dtype = inexact_result_type(baseline_, excitation_, decay_)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        baseline_ = baseline_.astype(dtype)
        excitation_ = excitation_.astype(dtype)
        decay_ = jnp.broadcast_to(decay_.astype(dtype), (channels, channels))
        invalid = (
            jnp.any(~jnp.isfinite(baseline_) | (baseline_ <= zero))
            | jnp.any(~jnp.isfinite(excitation_) | (excitation_ < zero))
            | jnp.any(~jnp.isfinite(decay_) | (decay_ <= zero))
        )
        baseline_ = eqx.error_if(
            baseline_,
            invalid,
            "baseline and decay must be finite and positive; excitation must be finite and nonnegative.",
        )
        branching = excitation_ / decay_
        radius = jnp.max(jnp.abs(jnp.linalg.eigvals(branching))).real.astype(dtype)
        self.baseline = baseline_
        self.excitation = excitation_
        self.decay = decay_
        self.branching_matrix = branching
        self.spectral_radius = radius
        self.stable = jnp.isfinite(radius) & (radius < one)
        self.channel_count = channels


@final
class SumOfExponentialsHawkesProcess(StrictModule):
    """Linear multivariate Hawkes intensity with a sum of K exponential kernels.

    ``excitation[kernel, target, source]`` is the instantaneous intensity jump
    for kernel ``kernel`` caused by one source event. ``decay[kernel, target, source]``
    is its exponential decay rate. The exact branching matrix is
    ``sum_k excitation[k] / decay[k]``.
    """

    baseline: Array
    excitation: Array
    decay: Array
    branching_matrix: Array
    spectral_radius: Array
    stable: Array
    channel_count: int = eqx.field(static=True)
    kernel_count: int = eqx.field(static=True)

    def __init__(
        self,
        baseline: ArrayLike,
        excitation: ArrayLike,
        decay: ArrayLike,
        /,
    ) -> None:
        baseline_ = jnp.asarray(baseline)
        excitation_ = jnp.asarray(excitation)
        decay_ = jnp.asarray(decay)
        if (
            jnp.issubdtype(baseline_.dtype, jnp.complexfloating)
            or jnp.issubdtype(excitation_.dtype, jnp.complexfloating)
            or jnp.issubdtype(decay_.dtype, jnp.complexfloating)
        ):
            raise TypeError("Hawkes parameters must be real-valued.")
        if baseline_.ndim != 1 or baseline_.shape[0] < 1:
            raise ValueError("baseline must have shape (channels,).")
        channels = baseline_.shape[0]
        if (
            excitation_.ndim != 3
            or excitation_.shape[0] < 1
            or excitation_.shape[1:] != (channels, channels)
        ):
            raise ValueError(
                "excitation must have shape (kernels, channels, channels) with kernels >= 1."
            )
        kernels = excitation_.shape[0]
        if decay_.shape == (kernels,):
            decay_ = jnp.broadcast_to(
                decay_[:, None, None], (kernels, channels, channels)
            )
        elif decay_.shape == (kernels, channels):
            decay_ = jnp.broadcast_to(decay_[:, :, None], (kernels, channels, channels))
        elif decay_.shape != (kernels, channels, channels):
            raise ValueError(
                "decay must have shape (kernels,), (kernels, channels), or "
                "(kernels, channels, channels)."
            )
        dtype = inexact_result_type(baseline_, excitation_, decay_)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        baseline_ = baseline_.astype(dtype)
        excitation_ = excitation_.astype(dtype)
        decay_ = decay_.astype(dtype)
        invalid = (
            jnp.any(~jnp.isfinite(baseline_) | (baseline_ <= zero))
            | jnp.any(~jnp.isfinite(excitation_) | (excitation_ < zero))
            | jnp.any(~jnp.isfinite(decay_) | (decay_ <= zero))
        )
        baseline_ = eqx.error_if(
            baseline_,
            invalid,
            "baseline and decay must be finite and positive; excitation must be finite and nonnegative.",
        )
        branching = jnp.sum(excitation_ / decay_, axis=0)
        radius = jnp.max(jnp.abs(jnp.linalg.eigvals(branching))).real.astype(dtype)
        self.baseline = baseline_
        self.excitation = excitation_
        self.decay = decay_
        self.branching_matrix = branching
        self.spectral_radius = radius
        self.stable = jnp.isfinite(radius) & (radius < one)
        self.channel_count = channels
        self.kernel_count = kernels


@final
class MarkedHawkesProcess(StrictModule):
    """Marked multivariate Hawkes process with mark-modulated excitation scaling.

    Each event ``(t_n, c_n, m_n)`` jumps kernel/target intensities by
    ``mark_impact(m_n) * excitation[:, :, c_n]``, where ``mark_impact(m_n)`` may
    return a scalar, a target-channel vector of shape ``(channels,)``, or a
    ``(kernels, channels)`` matrix.

    Stability is governed by the expected marked branching matrix:
    - For scalar or target-channel ``expected_mark_impact`` of shape ``(channels,)``:
      ``branching_matrix[i, j] = expected_mark_impact[i] * sum_k alpha[k, i, j] / beta[k, i, j]``.
    - For ``(target, source)`` matrix ``expected_mark_impact`` of shape ``(channels, channels)``:
      ``branching_matrix[i, j] = expected_mark_impact[i, j] * sum_k alpha[k, i, j] / beta[k, i, j]``.
    """

    base_process: SumOfExponentialsHawkesProcess
    mark_impact: MarkImpactFn
    expected_mark_impact: Array
    branching_matrix: Array
    spectral_radius: Array
    stable: Array
    channel_count: int = eqx.field(static=True)
    kernel_count: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        base_process: ExponentialHawkesProcess | SumOfExponentialsHawkesProcess,
        mark_impact: MarkImpactFn,
        /,
        *,
        expected_mark_impact: ArrayLike = 1.0,
    ) -> None:
        base = (
            SumOfExponentialsHawkesProcess(
                base_process.baseline,
                base_process.excitation[None, :, :],
                base_process.decay[None, :, :],
            )
            if isinstance(base_process, ExponentialHawkesProcess)
            else base_process
        )
        channels = base.channel_count
        expected = jnp.asarray(expected_mark_impact)
        if jnp.issubdtype(expected.dtype, jnp.complexfloating):
            raise TypeError("expected_mark_impact must be real-valued.")
        if expected.shape == ():
            expected = jnp.broadcast_to(expected, (channels,))
        elif expected.shape not in ((channels,), (channels, channels)):
            raise ValueError(
                "expected_mark_impact must be scalar, shape (channels,) for target-channel "
                "scaling, or shape (channels, channels) for (target, source) scaling."
            )
        dtype = inexact_result_type(base.baseline, expected)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        expected = expected.astype(dtype)
        expected = eqx.error_if(
            expected,
            jnp.any(~jnp.isfinite(expected) | (expected < zero)),
            "expected_mark_impact must be finite and nonnegative.",
        )
        branching_scale = expected[:, None] if expected.ndim == 1 else expected
        branching = base.branching_matrix.astype(dtype) * branching_scale
        radius = jnp.max(jnp.abs(jnp.linalg.eigvals(branching))).real.astype(dtype)
        self.base_process = base
        self.mark_impact = mark_impact
        self.expected_mark_impact = expected
        self.branching_matrix = branching
        self.spectral_radius = radius
        self.stable = jnp.isfinite(radius) & (radius < one)
        self.channel_count = channels
        self.kernel_count = base.kernel_count

    @property
    def baseline(self) -> Array:
        return self.base_process.baseline

    @property
    def excitation(self) -> Array:
        return self.base_process.excitation

    @property
    def decay(self) -> Array:
        return self.base_process.decay


@final
class HawkesLikelihoodPlan(StrictModule):
    """Prepared shape and same-time convention for Hawkes likelihood evaluation."""

    capacity: int = eqx.field(static=True)
    channel_count: int = eqx.field(static=True)
    tie_policy: HawkesTiePolicy = eqx.field(static=True)
    require_stable: bool = eqx.field(static=True)

    def __init__(
        self,
        capacity: int,
        channel_count: int,
        /,
        *,
        tie_policy: HawkesTiePolicy = "simultaneous",
        require_stable: bool = True,
    ) -> None:
        capacity_ = int(capacity)
        channels = int(channel_count)
        if capacity_ < 1 or channels < 1:
            raise ValueError("capacity and channel_count must be positive.")
        tie_policy = parse(tie_policy, HawkesTiePolicy, "tie_policy")
        self.capacity = capacity_
        self.channel_count = channels
        self.tie_policy = tie_policy
        self.require_stable = bool(require_stable)


@final
class HawkesLikelihoodResult(StrictModule):
    """Exact exponential-Hawkes log likelihood and compensator evidence."""

    log_likelihood: Array
    event_log_likelihood: Array
    compensator: Array
    event_intensity: Array
    channel_intensity: Array
    event_mask: Array
    event_count: Array
    tied_event_count: Array
    spectral_radius: Array
    stable: Array
    finite: Array
    positive_intensity: Array
    status: Array
    plan: HawkesLikelihoodPlan = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.status == jnp.asarray(HAWKES_SUCCESS, dtype=jnp.int32)


@final
class HawkesProcessResult(StrictModule):
    """Fixed-capacity simulation with total-count and overflow evidence."""

    observation: PointProcessObservation
    generated_event_count: Array
    stored_event_count: Array
    proposal_count: Array
    overflow: Array
    proposal_exhausted: Array
    stable: Array
    max_proposals: int = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.stable & ~self.overflow & ~self.proposal_exhausted


def prepare_hawkes_likelihood(
    observation: PointProcessObservation,
    process: ExponentialHawkesProcess
    | SumOfExponentialsHawkesProcess
    | MarkedHawkesProcess,
    /,
    *,
    tie_policy: HawkesTiePolicy = "simultaneous",
    require_stable: bool = True,
) -> HawkesLikelihoodPlan:
    """Bind observation and channel shapes before numerical likelihood evaluation."""

    if not isinstance(observation, PointProcessObservation):
        raise TypeError("observation must be a PointProcessObservation.")
    if not isinstance(
        process,
        (ExponentialHawkesProcess, SumOfExponentialsHawkesProcess, MarkedHawkesProcess),
    ):
        raise TypeError(
            "process must be an ExponentialHawkesProcess, SumOfExponentialsHawkesProcess, "
            "or MarkedHawkesProcess."
        )
    if observation.channel_count != process.channel_count:
        raise ValueError("observation and process channel counts must match.")
    return HawkesLikelihoodPlan(
        observation.capacity,
        observation.channel_count,
        tie_policy=tie_policy,
        require_stable=require_stable,
    )


@checked
def evaluate_hawkes_likelihood(
    observation: PointProcessObservation,
    process: ExponentialHawkesProcess,
    /,
    *,
    plan: HawkesLikelihoodPlan | None = None,
) -> HawkesLikelihoodResult:
    """Evaluate the exact finite-window likelihood of an exponential Hawkes model."""

    plan_ = prepare_hawkes_likelihood(observation, process) if plan is None else plan
    if (
        plan_.capacity != observation.capacity
        or plan_.channel_count != observation.channel_count
        or plan_.channel_count != process.channel_count
    ):
        raise ValueError("plan shapes must match observation and process.")

    dtype = inexact_result_type(
        observation.times,
        observation.start_time,
        observation.end_time,
        process.baseline,
        process.excitation,
        process.decay,
    )
    times = observation.times.astype(dtype)
    start_time = observation.start_time.astype(dtype)
    end_time = observation.end_time.astype(dtype)
    baseline = process.baseline.astype(dtype)
    excitation = process.excitation.astype(dtype)
    decay = process.decay.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    channels = jnp.where(observation.valid, observation.channels, zero_i32)
    initial_history = jnp.zeros_like(excitation)
    initial_pending = jnp.zeros_like(excitation)

    def likelihood_step(
        carry: tuple[Array, Array, Array], inputs: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array], Array]:
        history, pending, previous_time = carry
        time, channel, valid = inputs
        # Mask padded timestamps before computing elapsed time so padded values
        # (including NaN or out-of-order entries) never contaminate gradients.
        safe_time = jnp.where(valid, time, previous_time)
        elapsed = jnp.maximum(safe_time - previous_time, zero)
        match plan_.tie_policy:
            case "simultaneous":
                next_group = elapsed > zero
                advanced = (history + pending) * jnp.exp(-decay * elapsed)
                evaluated_history = jnp.where(next_group, advanced, history)
                pending = jnp.where(next_group, zero, pending)
                intensity = baseline + jnp.sum(evaluated_history, axis=-1)
                next_history = evaluated_history
                next_pending = pending.at[:, channel].add(excitation[:, channel])
            case "ordered":
                evaluated_history = history * jnp.exp(-decay * elapsed)
                intensity = baseline + jnp.sum(evaluated_history, axis=-1)
                next_history = evaluated_history.at[:, channel].add(
                    excitation[:, channel]
                )
                next_pending = pending
            case _:
                assert_never(plan_.tie_policy)
        return (
            (
                jnp.where(valid, next_history, history),
                jnp.where(valid, next_pending, pending),
                safe_time,
            ),
            jnp.where(valid, intensity, baseline),
        )

    _, channel_intensity = jax.lax.scan(
        likelihood_step,
        (initial_history, initial_pending, start_time),
        (times, channels, observation.valid),
    )
    event_intensity = jnp.take_along_axis(channel_intensity, channels[:, None], axis=-1)[
        :, 0
    ]
    positive = jnp.all(jnp.where(observation.valid, event_intensity > zero, true_b))
    event_log = jnp.where(
        observation.valid,
        jnp.log(jnp.maximum(event_intensity, tiny)),
        zero,
    )

    remaining = jnp.where(observation.valid, end_time - times, zero)
    integrated_event = (
        excitation[..., None]
        / decay[..., None]
        * (one - jnp.exp(-decay[..., None] * remaining[None, None, :]))
    )
    integrated_by_source = jnp.sum(integrated_event, axis=0)
    event_compensator = integrated_by_source[
        channels, jnp.arange(observation.capacity, dtype=jnp.int32)
    ]
    compensator = jnp.sum(baseline) * (end_time - start_time) + jnp.sum(
        jnp.where(observation.valid, event_compensator, zero)
    )
    likelihood = jnp.sum(event_log) - compensator
    finite = (
        jnp.isfinite(likelihood)
        & jnp.isfinite(compensator)
        & jnp.all(jnp.where(observation.valid, jnp.isfinite(event_intensity), true_b))
    )
    stable = process.stable
    status = jnp.where(
        ~finite,
        jnp.asarray(HAWKES_NONFINITE, dtype=jnp.int32),
        jnp.where(
            ~positive,
            jnp.asarray(HAWKES_NONPOSITIVE_INTENSITY, dtype=jnp.int32),
            jnp.where(
                jnp.asarray(plan_.require_stable, dtype=jnp.bool_) & ~stable,
                jnp.asarray(HAWKES_UNSTABLE, dtype=jnp.int32),
                jnp.asarray(HAWKES_SUCCESS, dtype=jnp.int32),
            ),
        ),
    )
    tied = jnp.sum(
        observation.valid[1:] & observation.valid[:-1] & (times[1:] == times[:-1])
    ).astype(jnp.int32)
    return HawkesLikelihoodResult(
        log_likelihood=likelihood,
        event_log_likelihood=event_log,
        compensator=compensator,
        event_intensity=event_intensity,
        channel_intensity=channel_intensity,
        event_mask=observation.valid,
        event_count=observation.event_count,
        tied_event_count=tied,
        spectral_radius=process.spectral_radius.astype(dtype),
        stable=stable,
        finite=finite,
        positive_intensity=positive,
        status=status,
        plan=plan_,
    )


def simulate_hawkes(
    process: ExponentialHawkesProcess,
    key: PRNGKey,
    /,
    *,
    start_time: float,
    end_time: float,
    capacity: int,
    max_proposals: int = 4096,
    require_stable: bool = True,
) -> HawkesProcessResult:
    """Simulate by Ogata thinning with early exit once candidate reaches end_time."""

    if not isinstance(process, ExponentialHawkesProcess):
        raise TypeError("process must be an ExponentialHawkesProcess.")
    start = float(start_time)
    end = float(end_time)
    capacity_ = int(capacity)
    proposals = int(max_proposals)
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError("finite end_time must exceed start_time.")
    if capacity_ < 1 or proposals < 1:
        raise ValueError("capacity and max_proposals must be positive.")
    baseline = process.baseline
    if require_stable:
        baseline = eqx.error_if(
            baseline,
            ~process.stable,
            "stable Hawkes simulation requires spectral radius below one.",
        )
    dtype = baseline.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    end_val = jnp.asarray(end, dtype=dtype)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    cap_i32 = jnp.asarray(capacity_, dtype=jnp.int32)
    cap_last_i32 = jnp.asarray(capacity_ - 1, dtype=jnp.int32)
    ch_last_i32 = jnp.asarray(process.channel_count - 1, dtype=jnp.int32)
    max_prop_i32 = jnp.asarray(proposals, dtype=jnp.int32)
    initial_times = jnp.zeros((capacity_,), dtype=dtype)
    initial_channels = jnp.zeros((capacity_,), dtype=jnp.int32)
    initial_excitation = jnp.zeros_like(process.excitation)

    def cond(state: _HawkesSimulationCarry) -> Array:
        _, _, _, _, _, proposal_count, active, _ = state
        return active & (proposal_count < max_prop_i32)

    def body(state: _HawkesSimulationCarry) -> _HawkesSimulationCarry:
        (
            current_time,
            excitation_state,
            times,
            channels,
            generated,
            proposal_count,
            active,
            rng_key,
        ) = state
        next_key, exp_key, uni_key = jr.split(rng_key, 3)
        intensity_upper = baseline + jnp.sum(excitation_state, axis=-1)
        rate_upper = jnp.sum(intensity_upper)
        wait = jr.exponential(exp_key, dtype=dtype) / rate_upper
        candidate = current_time + wait
        inside = candidate < end_val
        proposal_count = proposal_count + one_i32
        elapsed = jnp.where(inside, wait, zero)
        decayed = excitation_state * jnp.exp(-process.decay * elapsed)
        intensity = baseline + jnp.sum(decayed, axis=-1)
        rate = jnp.sum(intensity)
        accept_probability = jnp.minimum(rate / rate_upper, one)
        uniform = jr.uniform(uni_key, shape=(2,), dtype=dtype)
        accepted = inside & (uniform[0] < accept_probability)
        cumulative = jnp.cumsum(intensity) / rate
        channel = jnp.searchsorted(cumulative, uniform[1], side="right").astype(jnp.int32)
        channel = jnp.minimum(channel, ch_last_i32)
        store = accepted & (generated < cap_i32)
        slot = jnp.minimum(generated, cap_last_i32)
        times = times.at[slot].set(jnp.where(store, candidate, times[slot]))
        channels = channels.at[slot].set(jnp.where(store, channel, channels[slot]))
        updated_excitation = decayed.at[:, channel].add(process.excitation[:, channel])
        excitation_state = jnp.where(accepted, updated_excitation, decayed)
        generated = generated + accepted.astype(jnp.int32)
        current_time = jnp.where(inside, candidate, current_time)
        active = active & inside
        return (
            current_time,
            excitation_state,
            times,
            channels,
            generated,
            proposal_count,
            active,
            next_key,
        )

    initial: _HawkesSimulationCarry = (
        jnp.asarray(start, dtype=dtype),
        initial_excitation,
        initial_times,
        initial_channels,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(True, dtype=jnp.bool_),
        key,
    )
    _, _, times, channels, generated, proposal_count, active, _ = jax.lax.while_loop(
        cond, body, initial
    )
    stored = jnp.minimum(generated, cap_i32)
    valid = jnp.arange(capacity_, dtype=jnp.int32) < stored
    observation = PointProcessObservation(
        times,
        channels,
        valid,
        start_time=jnp.asarray(start, dtype=dtype),
        end_time=end_val,
        channel_count=process.channel_count,
    )
    return HawkesProcessResult(
        observation=observation,
        generated_event_count=generated,
        stored_event_count=stored,
        proposal_count=proposal_count,
        overflow=generated > cap_i32,
        proposal_exhausted=active,
        stable=process.stable,
        max_proposals=proposals,
    )


def _normalize_mark_scales(
    raw_scales: Array,
    /,
    *,
    capacity: int,
    kernels: int,
    channels: int,
) -> Array:
    if jnp.issubdtype(raw_scales.dtype, jnp.complexfloating):
        raise TypeError("mark_impact must return real-valued excitation scales.")
    if raw_scales.shape == (capacity,):
        return raw_scales[:, None, None]
    if raw_scales.shape == (capacity, channels):
        return raw_scales[:, None, :]
    if raw_scales.shape == (capacity, kernels, channels):
        return raw_scales
    raise ValueError(
        "mark_impact(mark) must return a scalar, shape (channels,), or shape "
        "(kernels, channels) per event."
    )


def _evaluate_multi_kernel_hawkes_likelihood(
    observation: PointProcessObservation,
    baseline: Array,
    excitation: Array,
    decay: Array,
    spectral_radius: Array,
    stable: Array,
    plan: HawkesLikelihoodPlan,
    /,
    *,
    mark_scales: Array | None = None,
    marks_finite: Array | None = None,
) -> HawkesLikelihoodResult:
    if (
        plan.capacity != observation.capacity
        or plan.channel_count != observation.channel_count
        or plan.channel_count != baseline.shape[0]
    ):
        raise ValueError("plan shapes must match observation and process.")

    dtype = (
        inexact_result_type(
            observation.times,
            observation.start_time,
            observation.end_time,
            baseline,
            excitation,
            decay,
        )
        if mark_scales is None
        else inexact_result_type(
            observation.times,
            observation.start_time,
            observation.end_time,
            baseline,
            excitation,
            decay,
            mark_scales,
        )
    )
    times = observation.times.astype(dtype)
    start_time = observation.start_time.astype(dtype)
    end_time = observation.end_time.astype(dtype)
    baseline_ = baseline.astype(dtype)
    excitation_ = excitation.astype(dtype)
    decay_ = decay.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    channels = jnp.where(observation.valid, observation.channels, zero_i32)
    scales = (
        jnp.ones((observation.capacity, 1, 1), dtype=dtype)
        if mark_scales is None
        else jnp.where(
            observation.valid[:, None, None],
            mark_scales.astype(dtype),
            zero,
        )
    )
    initial_history = jnp.zeros_like(excitation_)
    initial_pending = jnp.zeros_like(excitation_)

    def likelihood_step(
        carry: tuple[Array, Array, Array],
        inputs: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], Array]:
        history, pending, previous_time = carry
        time, channel, scale, valid = inputs
        # Mask padded timestamps before computing elapsed time so padded values
        # never contaminate gradients.
        safe_time = jnp.where(valid, time, previous_time)
        elapsed = jnp.maximum(safe_time - previous_time, zero)
        jump = excitation_[:, :, channel] * scale
        match plan.tie_policy:
            case "simultaneous":
                next_group = elapsed > zero
                advanced = (history + pending) * jnp.exp(-decay_ * elapsed)
                evaluated_history = jnp.where(next_group, advanced, history)
                pending = jnp.where(next_group, zero, pending)
                intensity = baseline_ + jnp.sum(evaluated_history, axis=(0, 2))
                next_history = evaluated_history
                next_pending = pending.at[:, :, channel].add(jump)
            case "ordered":
                evaluated_history = history * jnp.exp(-decay_ * elapsed)
                intensity = baseline_ + jnp.sum(evaluated_history, axis=(0, 2))
                next_history = evaluated_history.at[:, :, channel].add(jump)
                next_pending = pending
            case _:
                assert_never(plan.tie_policy)
        return (
            (
                jnp.where(valid, next_history, history),
                jnp.where(valid, next_pending, pending),
                safe_time,
            ),
            jnp.where(valid, intensity, baseline_),
        )

    _, channel_intensity = jax.lax.scan(
        likelihood_step,
        (initial_history, initial_pending, start_time),
        (times, channels, scales, observation.valid),
    )
    event_intensity = jnp.take_along_axis(channel_intensity, channels[:, None], axis=-1)[
        :, 0
    ]
    positive = jnp.all(jnp.where(observation.valid, event_intensity > zero, true_b))
    event_log = jnp.where(
        observation.valid,
        jnp.log(jnp.maximum(event_intensity, tiny)),
        zero,
    )

    remaining = jnp.where(observation.valid, end_time - times, zero)
    alpha_src = excitation_[:, :, channels]
    beta_src = decay_[:, :, channels]
    integrated_event = (
        alpha_src / beta_src * (one - jnp.exp(-beta_src * remaining[None, None, :]))
    )
    if mark_scales is not None:
        integrated_event = integrated_event * jnp.transpose(scales, (1, 2, 0))
    event_compensator = jnp.sum(integrated_event, axis=(0, 1))
    compensator = jnp.sum(baseline_) * (end_time - start_time) + jnp.sum(
        jnp.where(observation.valid, event_compensator, zero)
    )
    likelihood = jnp.sum(event_log) - compensator
    finite = (
        jnp.isfinite(likelihood)
        & jnp.isfinite(compensator)
        & jnp.all(jnp.where(observation.valid, jnp.isfinite(event_intensity), true_b))
    )
    if marks_finite is not None:
        finite = finite & marks_finite
    status = jnp.where(
        ~finite,
        jnp.asarray(HAWKES_NONFINITE, dtype=jnp.int32),
        jnp.where(
            ~positive,
            jnp.asarray(HAWKES_NONPOSITIVE_INTENSITY, dtype=jnp.int32),
            jnp.where(
                jnp.asarray(plan.require_stable, dtype=jnp.bool_) & ~stable,
                jnp.asarray(HAWKES_UNSTABLE, dtype=jnp.int32),
                jnp.asarray(HAWKES_SUCCESS, dtype=jnp.int32),
            ),
        ),
    )
    tied = jnp.sum(
        observation.valid[1:] & observation.valid[:-1] & (times[1:] == times[:-1])
    ).astype(jnp.int32)
    return HawkesLikelihoodResult(
        log_likelihood=likelihood,
        event_log_likelihood=event_log,
        compensator=compensator,
        event_intensity=event_intensity,
        channel_intensity=channel_intensity,
        event_mask=observation.valid,
        event_count=observation.event_count,
        tied_event_count=tied,
        spectral_radius=spectral_radius.astype(dtype),
        stable=stable,
        finite=finite,
        positive_intensity=positive,
        status=status,
        plan=plan,
    )


@checked
def evaluate_sum_of_exponentials_hawkes_likelihood(
    observation: PointProcessObservation,
    process: SumOfExponentialsHawkesProcess,
    /,
    *,
    plan: HawkesLikelihoodPlan | None = None,
) -> HawkesLikelihoodResult:
    """Evaluate exact O(N * K) finite-window likelihood for a sum-of-exponentials Hawkes model."""

    plan_ = prepare_hawkes_likelihood(observation, process) if plan is None else plan
    return _evaluate_multi_kernel_hawkes_likelihood(
        observation,
        process.baseline,
        process.excitation,
        process.decay,
        process.spectral_radius,
        process.stable,
        plan_,
    )


@checked
def evaluate_marked_hawkes_likelihood(
    observation: PointProcessObservation,
    process: MarkedHawkesProcess,
    /,
    marks: ArrayLike,
    *,
    plan: HawkesLikelihoodPlan | None = None,
) -> HawkesLikelihoodResult:
    """Evaluate exact O(N * K) ground log-likelihood for a mark-modulated Hawkes model."""

    marks_ = jnp.asarray(marks)
    if marks_.ndim < 1 or marks_.shape[0] != observation.capacity:
        raise ValueError(
            "marks must have leading dimension equal to observation.capacity."
        )
    plan_ = prepare_hawkes_likelihood(observation, process) if plan is None else plan
    raw_scales = jax.vmap(lambda mark: jnp.asarray(process.mark_impact(mark)))(marks_)
    normalized_scales = _normalize_mark_scales(
        raw_scales,
        capacity=observation.capacity,
        kernels=process.kernel_count,
        channels=process.channel_count,
    )
    scale_dtype = inexact_result_type(normalized_scales)
    normalized_scales = normalized_scales.astype(scale_dtype)
    zero_scale = jnp.asarray(0.0, dtype=scale_dtype)
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    active_negative = jnp.any(
        jnp.where(
            observation.valid[:, None, None], normalized_scales < zero_scale, false_b
        )
    )
    normalized_scales = eqx.error_if(
        normalized_scales,
        active_negative,
        "mark_impact must return nonnegative excitation scales for active events.",
    )
    marks_finite = jnp.all(
        jnp.where(
            observation.valid[:, None, None], jnp.isfinite(normalized_scales), true_b
        )
    )
    return _evaluate_multi_kernel_hawkes_likelihood(
        observation,
        process.baseline,
        process.excitation,
        process.decay,
        process.spectral_radius,
        process.stable,
        plan_,
        mark_scales=normalized_scales,
        marks_finite=marks_finite,
    )


@checked
def simulate_sum_of_exponentials_hawkes(
    process: SumOfExponentialsHawkesProcess,
    key: PRNGKey,
    /,
    *,
    start_time: float,
    end_time: float,
    capacity: int,
    max_proposals: int = 4096,
    require_stable: bool = True,
) -> HawkesProcessResult:
    """Simulate a sum-of-exponentials Hawkes process by Ogata thinning with early exit."""

    start = float(start_time)
    end = float(end_time)
    capacity_ = int(capacity)
    proposals = int(max_proposals)
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError("finite end_time must exceed start_time.")
    if capacity_ < 1 or proposals < 1:
        raise ValueError("capacity and max_proposals must be positive.")
    baseline = process.baseline
    if require_stable:
        baseline = eqx.error_if(
            baseline,
            ~process.stable,
            "stable Hawkes simulation requires spectral radius below one.",
        )
    dtype = baseline.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    end_val = jnp.asarray(end, dtype=dtype)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    cap_i32 = jnp.asarray(capacity_, dtype=jnp.int32)
    cap_last_i32 = jnp.asarray(capacity_ - 1, dtype=jnp.int32)
    ch_last_i32 = jnp.asarray(process.channel_count - 1, dtype=jnp.int32)
    max_prop_i32 = jnp.asarray(proposals, dtype=jnp.int32)
    initial_times = jnp.zeros((capacity_,), dtype=dtype)
    initial_channels = jnp.zeros((capacity_,), dtype=jnp.int32)
    initial_excitation = jnp.zeros_like(process.excitation)

    def cond(state: _HawkesSimulationCarry) -> Array:
        _, _, _, _, _, proposal_count, active, _ = state
        return active & (proposal_count < max_prop_i32)

    def body(state: _HawkesSimulationCarry) -> _HawkesSimulationCarry:
        (
            current_time,
            excitation_state,
            times,
            channels,
            generated,
            proposal_count,
            active,
            rng_key,
        ) = state
        next_key, exp_key, uni_key = jr.split(rng_key, 3)
        intensity_upper = baseline + jnp.sum(excitation_state, axis=(0, 2))
        rate_upper = jnp.sum(intensity_upper)
        wait = jr.exponential(exp_key, dtype=dtype) / rate_upper
        candidate = current_time + wait
        inside = candidate < end_val
        proposal_count = proposal_count + one_i32
        elapsed = jnp.where(inside, wait, zero)
        decayed = excitation_state * jnp.exp(-process.decay * elapsed)
        intensity = baseline + jnp.sum(decayed, axis=(0, 2))
        rate = jnp.sum(intensity)
        accept_probability = jnp.minimum(rate / rate_upper, one)
        uniform = jr.uniform(uni_key, shape=(2,), dtype=dtype)
        accepted = inside & (uniform[0] < accept_probability)
        cumulative = jnp.cumsum(intensity) / rate
        channel = jnp.searchsorted(cumulative, uniform[1], side="right").astype(jnp.int32)
        channel = jnp.minimum(channel, ch_last_i32)
        store = accepted & (generated < cap_i32)
        slot = jnp.minimum(generated, cap_last_i32)
        times = times.at[slot].set(jnp.where(store, candidate, times[slot]))
        channels = channels.at[slot].set(jnp.where(store, channel, channels[slot]))
        updated_excitation = decayed.at[:, :, channel].add(
            process.excitation[:, :, channel]
        )
        excitation_state = jnp.where(accepted, updated_excitation, decayed)
        generated = generated + accepted.astype(jnp.int32)
        current_time = jnp.where(inside, candidate, current_time)
        active = active & inside
        return (
            current_time,
            excitation_state,
            times,
            channels,
            generated,
            proposal_count,
            active,
            next_key,
        )

    initial: _HawkesSimulationCarry = (
        jnp.asarray(start, dtype=dtype),
        initial_excitation,
        initial_times,
        initial_channels,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(True, dtype=jnp.bool_),
        key,
    )
    _, _, times, channels, generated, proposal_count, active, _ = jax.lax.while_loop(
        cond, body, initial
    )
    stored = jnp.minimum(generated, cap_i32)
    valid = jnp.arange(capacity_, dtype=jnp.int32) < stored
    observation = PointProcessObservation(
        times,
        channels,
        valid,
        start_time=jnp.asarray(start, dtype=dtype),
        end_time=end_val,
        channel_count=process.channel_count,
    )
    return HawkesProcessResult(
        observation=observation,
        generated_event_count=generated,
        stored_event_count=stored,
        proposal_count=proposal_count,
        overflow=generated > cap_i32,
        proposal_exhausted=active,
        stable=process.stable,
        max_proposals=proposals,
    )


__all__ = [
    "HAWKES_NONFINITE",
    "HAWKES_NONPOSITIVE_INTENSITY",
    "HAWKES_SUCCESS",
    "HAWKES_UNSTABLE",
    "ExponentialHawkesProcess",
    "HawkesLikelihoodPlan",
    "HawkesLikelihoodResult",
    "HawkesProcessResult",
    "HawkesTiePolicy",
    "MarkImpactFn",
    "MarkedHawkesProcess",
    "PointProcessObservation",
    "SumOfExponentialsHawkesProcess",
    "evaluate_hawkes_likelihood",
    "evaluate_marked_hawkes_likelihood",
    "evaluate_sum_of_exponentials_hawkes_likelihood",
    "prepare_hawkes_likelihood",
    "simulate_hawkes",
    "simulate_sum_of_exponentials_hawkes",
]
