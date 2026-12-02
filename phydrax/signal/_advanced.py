#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""IIR, time-frequency, streaming, multitaper, and irregular-sample DSP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import assert_never, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.signal as scipy_signal
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._interpolation import linear_interpolate
from .._numerics._error_free import PhasorSign, reduced_product_cycles, two_product_fma
from .._strict import StrictModule
from .._validation import nonnegative_integer
from ..typing import parse
from ._axis import _normalize_axis, _positive_int
from ._framing import overlap_add


type IIRDesignKind = Literal["butterworth", "chebyshev1", "chebyshev2", "elliptic"]


def _positive_static_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _positive_finite_real(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _multitaper_parameters(
    sample_count: int,
    time_bandwidth: float,
    taper_count: int | None,
    sample_spacing: float,
    /,
) -> tuple[float, int, float]:
    bandwidth = _positive_finite_real(time_bandwidth, "time_bandwidth")
    spacing = _positive_finite_real(sample_spacing, "sample_spacing")
    if bandwidth >= 0.5 * sample_count:
        raise ValueError("time_bandwidth must be less than half the signal length.")
    count = (
        max(1, int(2.0 * bandwidth) - 1)
        if taper_count is None
        else _positive_static_int(taper_count, "taper_count")
    )
    if count > sample_count:
        raise ValueError("taper_count must not exceed the signal length.")
    return bandwidth, count, spacing


class SOSFilterState(StrictModule):
    delays: Array
    plan_id: str = eqx.field(static=True)


@dataclass(frozen=True, slots=True)
class SOSFilterResult:
    values: Array
    state: SOSFilterState
    finite: Array


@dataclass(frozen=True, slots=True)
class SOSFilterPlan:
    """Direct-form-II-transposed second-order-section cascade."""

    sections: Array
    plan_id: str

    def __init__(self, sections: ArrayLike, /) -> None:
        sections_ = np.asarray(sections, dtype=np.float64)
        if sections_.ndim != 2 or sections_.shape[1] != 6 or sections_.shape[0] == 0:
            raise ValueError("sections must have shape (section, 6).")
        if not np.all(np.isfinite(sections_)) or np.any(sections_[:, 3] == 0.0):
            raise ValueError("SOS coefficients must be finite with nonzero a0.")
        sections_ = sections_ / sections_[:, 3:4]
        payload = {"kind": "sos-filter-plan", "sections": sections_.tolist()}
        object.__setattr__(self, "sections", jnp.asarray(sections_))
        object.__setattr__(self, "plan_id", canonical_fingerprint(payload))

    def initial_state(
        self,
        sample_shape: tuple[int, ...] = (),
        *,
        dtype: jnp.dtype | None = None,
    ) -> SOSFilterState:
        resolved_dtype = (
            self.sections.dtype
            if dtype is None
            else jnp.result_type(self.sections.dtype, dtype)
        )
        return SOSFilterState(
            jnp.zeros((self.sections.shape[0], 2, *sample_shape), dtype=resolved_dtype),
            self.plan_id,
        )

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        state: SOSFilterState | None = None,
    ) -> SOSFilterResult:
        signal = jnp.asarray(values)
        if signal.ndim < 1:
            raise ValueError("SOS input must begin with a time axis.")
        dtype = jnp.result_type(signal.dtype, self.sections.dtype)
        signal = signal.astype(dtype)
        state_ = (
            self.initial_state(signal.shape[1:], dtype=dtype) if state is None else state
        )
        if not isinstance(state_, SOSFilterState) or state_.plan_id != self.plan_id:
            raise ValueError("SOS state was created by a different filter plan.")
        if state_.delays.shape != (self.sections.shape[0], 2, *signal.shape[1:]):
            raise ValueError("SOS state does not match sections and sample shape.")
        if state_.delays.dtype != dtype:
            raise TypeError("SOS state dtype does not match the promoted signal dtype.")

        def section(output: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
            coefficients, delays = inputs
            b0, b1, b2, _, a1, a2 = coefficients
            first, second = delays
            filtered = b0 * output + first
            return filtered, jnp.stack(
                (b1 * output - a1 * filtered + second, b2 * output - a2 * filtered)
            )

        def sample_step(delays: Array, sample: Array) -> tuple[Array, Array]:
            output, updated = jax.lax.scan(section, sample, (self.sections, delays))
            return updated, output

        final, filtered = jax.lax.scan(sample_step, state_.delays, signal)
        return SOSFilterResult(
            filtered,
            SOSFilterState(final, self.plan_id),
            jnp.all(jnp.isfinite(filtered)),
        )


def design_iir_sos(
    kind: IIRDesignKind,
    order: int,
    cutoff: float | tuple[float, float],
    /,
    *,
    btype: Literal["lowpass", "highpass", "bandpass", "bandstop"] = "lowpass",
    ripple_db: float = 1.0,
    attenuation_db: float = 40.0,
) -> SOSFilterPlan:
    """Design a normalized-digital IIR filter and return one stable SOS plan."""

    order_ = _positive_static_int(order, "IIR order")
    kind = parse(kind, IIRDesignKind, "kind")
    match kind:
        case "butterworth":
            sections = scipy_signal.butter(order_, cutoff, btype=btype, output="sos")
        case "chebyshev1":
            sections = scipy_signal.cheby1(
                order_, ripple_db, cutoff, btype=btype, output="sos"
            )
        case "chebyshev2":
            sections = scipy_signal.cheby2(
                order_, attenuation_db, cutoff, btype=btype, output="sos"
            )
        case "elliptic":
            sections = scipy_signal.ellip(
                order_, ripple_db, attenuation_db, cutoff, btype=btype, output="sos"
            )
        case _:
            assert_never(kind)
    return SOSFilterPlan(sections)


def design_fir(
    taps: int,
    cutoff: float | tuple[float, float],
    /,
    *,
    pass_zero: bool | Literal["bandpass", "lowpass", "highpass", "bandstop"] = True,
    window: str = "hann",
) -> Array:
    """Design one normalized-digital linear-phase FIR response."""

    count = _positive_static_int(taps, "FIR tap count")
    return jnp.asarray(
        scipy_signal.firwin(count, cutoff, pass_zero=pass_zero, window=window)
    )


@dataclass(frozen=True, slots=True)
class STFTPlan:
    """Framed Fourier analysis and weighted overlap-add synthesis."""

    window: Array
    hop_size: int
    fft_size: int
    complex_input: bool | None
    plan_id: str

    def __init__(
        self,
        window: ArrayLike,
        hop_size: int,
        /,
        *,
        fft_size: int | None = None,
        complex_input: bool | None = None,
    ) -> None:
        window_ = np.asarray(window, dtype=np.float64)
        hop = _positive_static_int(hop_size, "hop_size")
        fft = (
            window_.size
            if fft_size is None
            else _positive_static_int(fft_size, "fft_size")
        )
        if complex_input is not None and not isinstance(complex_input, bool):
            raise TypeError("complex_input must be a bool or None.")
        if window_.ndim != 1 or window_.size == 0 or not np.all(np.isfinite(window_)):
            raise ValueError("STFT window must be a finite non-empty vector.")
        if hop > window_.size or fft < window_.size:
            raise ValueError("STFT hop/FFT sizes are incompatible with the window.")
        payload: dict[str, object] = {
            "kind": "stft-plan",
            "window": window_.tolist(),
            "hop_size": hop,
            "fft_size": fft,
        }
        if complex_input is not None:
            payload["complex_input"] = complex_input
        object.__setattr__(self, "window", jnp.asarray(window_))
        object.__setattr__(self, "hop_size", hop)
        object.__setattr__(self, "fft_size", fft)
        object.__setattr__(self, "complex_input", complex_input)
        object.__setattr__(self, "plan_id", canonical_fingerprint(payload))

    def transform(self, values: ArrayLike, /) -> Array:
        signal = jnp.asarray(values)
        if signal.ndim != 1 or signal.size < self.window.size:
            raise ValueError("STFT input must be a long-enough one-dimensional signal.")
        is_complex_signal = bool(jnp.issubdtype(signal.dtype, jnp.complexfloating))
        if self.complex_input is False and is_complex_signal:
            raise TypeError(
                "STFTPlan with complex_input=False requires a real-valued signal."
            )
        use_complex = self.complex_input is True or is_complex_signal
        if self.complex_input is None and use_complex and self.fft_size <= 2:
            raise ValueError(
                "Complex STFTs at fft_size <= 2 require complex_input=True "
                "to distinguish their spectrum from one-sided real spectra."
            )
        if not jnp.issubdtype(signal.dtype, jnp.inexact):
            signal = signal.astype(self.window.dtype)
        frame_count = 1 + (signal.size - self.window.size) // self.hop_size
        starts = jnp.arange(frame_count, dtype=jnp.int32) * self.hop_size
        frames = jax.vmap(
            lambda start: jax.lax.dynamic_slice(signal, (start,), (self.window.size,))
        )(starts)
        window = self.window.astype(frames.dtype)[None, :]
        windowed = frames * window
        if use_complex:
            return jnp.fft.fft(windowed, n=self.fft_size, axis=-1)
        return jnp.fft.rfft(windowed, n=self.fft_size, axis=-1)

    def inverse(self, spectrum: ArrayLike, /, *, length: int | None = None) -> Array:
        coefficients = jnp.asarray(spectrum)
        if coefficients.ndim != 2 or coefficients.shape[0] == 0:
            raise ValueError("STFT spectrum shape does not match the plan.")
        one_sided_bins = self.fft_size // 2 + 1
        if self.complex_input is True:
            if coefficients.shape[1] != self.fft_size:
                raise ValueError("STFT spectrum shape does not match the plan.")
            use_complex = True
        elif self.complex_input is False:
            if coefficients.shape[1] != one_sided_bins:
                raise ValueError("STFT spectrum shape does not match the plan.")
            use_complex = False
        elif coefficients.shape[1] == one_sided_bins:
            use_complex = False
        elif coefficients.shape[1] == self.fft_size:
            use_complex = True
        else:
            raise ValueError("STFT spectrum shape does not match the plan.")

        if use_complex:
            raw_frames = jnp.fft.ifft(coefficients, n=self.fft_size, axis=-1)[
                :, : self.window.size
            ]
        else:
            raw_frames = jnp.fft.irfft(coefficients, n=self.fft_size, axis=-1)[
                :, : self.window.size
            ]
        real_window = self.window.astype(raw_frames.real.dtype)
        frames = raw_frames * real_window.astype(raw_frames.dtype)[None, :]
        output = overlap_add(frames, self.hop_size, frame_axis=0, sample_axis=1)
        window_sq = jnp.broadcast_to(
            (real_window * real_window)[None, :], (frames.shape[0], self.window.size)
        )
        normalization = overlap_add(window_sq, self.hop_size, frame_axis=0, sample_axis=1)
        zero = jnp.asarray(0.0, dtype=normalization.dtype)
        one = jnp.asarray(1.0, dtype=normalization.dtype)
        safe = jnp.where(normalization > zero, normalization, one)
        reconstructed = output / safe.astype(output.dtype)
        if length is None:
            return reconstructed
        output_size = nonnegative_integer(length, "length")
        return reconstructed[:output_size]


class FFTConvolutionState(StrictModule):
    history: Array
    plan_id: str = eqx.field(static=True)


@dataclass(frozen=True, slots=True)
class StreamingFFTConvolutionPlan:
    kernel: Array
    block_size: int
    fft_size: int
    plan_id: str

    def __init__(self, kernel: ArrayLike, block_size: int, /) -> None:
        raw_kernel = np.asarray(kernel)
        if np.iscomplexobj(raw_kernel):
            raise TypeError("Streaming convolution kernel must be real-valued.")
        kernel_ = np.asarray(raw_kernel, dtype=np.float64)
        block = _positive_static_int(block_size, "block_size")
        if kernel_.ndim != 1 or kernel_.size == 0 or not np.all(np.isfinite(kernel_)):
            raise ValueError("Streaming convolution kernel must be a finite vector.")
        fft = 1
        while fft < block + kernel_.size - 1:
            fft *= 2
        payload = {
            "kind": "streaming-fft-convolution",
            "kernel": kernel_.tolist(),
            "block": block,
        }
        object.__setattr__(self, "kernel", jnp.asarray(kernel_))
        object.__setattr__(self, "block_size", block)
        object.__setattr__(self, "fft_size", fft)
        object.__setattr__(self, "plan_id", canonical_fingerprint(payload))

    def initial_state(self) -> FFTConvolutionState:
        return FFTConvolutionState(
            jnp.zeros((self.kernel.size - 1,), dtype=self.kernel.dtype),
            self.plan_id,
        )

    def apply(
        self, block: ArrayLike, state: FFTConvolutionState, /
    ) -> tuple[Array, FFTConvolutionState]:
        values = jnp.asarray(block)
        if values.shape != (self.block_size,):
            raise ValueError("Streaming block shape does not match the plan.")
        if jnp.issubdtype(values.dtype, jnp.complexfloating):
            raise TypeError("Streaming FFT convolution requires real-valued blocks.")
        if not isinstance(state, FFTConvolutionState) or state.plan_id != self.plan_id:
            raise ValueError("FFT convolution state was created by a different plan.")
        expected_dtype = jnp.result_type(values.dtype, self.kernel.dtype)
        if state.history.shape != (self.kernel.size - 1,):
            raise ValueError(
                "FFT convolution state history shape does not match the plan."
            )
        if state.history.dtype != expected_dtype:
            raise TypeError(
                "FFT convolution state dtype does not match the promoted signal dtype."
            )
        values = values.astype(expected_dtype)
        extended = jnp.concatenate((state.history, values))
        transformed = jnp.fft.rfft(extended, self.fft_size) * jnp.fft.rfft(
            self.kernel, self.fft_size
        )
        full = jnp.fft.irfft(transformed, self.fft_size)
        history_length = self.kernel.size - 1
        output = full[history_length : history_length + self.block_size]
        next_history = (
            jnp.zeros((0,), dtype=extended.dtype)
            if history_length == 0
            else extended[-history_length:]
        )
        return output, FFTConvolutionState(next_history, self.plan_id)


@dataclass(frozen=True, slots=True)
class MultitaperSpectrumResult:
    frequencies: Array
    spectrum: Array
    individual_spectra: Array
    degrees_of_freedom: float


def multitaper_spectrum(
    values: ArrayLike,
    /,
    *,
    time_bandwidth: float = 3.5,
    taper_count: int | None = None,
    sample_spacing: float = 1.0,
    complex_input: bool | None = None,
) -> MultitaperSpectrumResult:
    signal = jnp.asarray(values)
    if signal.ndim != 1 or signal.size < 2:
        raise ValueError("Multitaper input must be a one-dimensional signal.")
    if complex_input is not None and not isinstance(complex_input, bool):
        raise TypeError("complex_input must be a bool or None.")
    is_complex_signal = bool(jnp.issubdtype(signal.dtype, jnp.complexfloating))
    if complex_input is False and is_complex_signal:
        raise TypeError(
            "multitaper_spectrum with complex_input=False requires a real-valued signal."
        )
    use_complex = complex_input is True or is_complex_signal
    if not jnp.issubdtype(signal.dtype, jnp.inexact):
        signal = signal.astype(jnp.float64)
    bandwidth, count, spacing = _multitaper_parameters(
        signal.size, time_bandwidth, taper_count, sample_spacing
    )
    tapers = jnp.asarray(
        scipy_signal.windows.dpss(signal.size, bandwidth, Kmax=count),
        dtype=signal.real.dtype,
    ).astype(signal.dtype)
    windowed = tapers * signal[None, :]
    if use_complex:
        transformed = jnp.fft.fft(windowed, axis=-1)
        frequencies = jnp.fft.fftfreq(signal.size, d=spacing)
    else:
        transformed = jnp.fft.rfft(windowed, axis=-1)
        frequencies = jnp.fft.rfftfreq(signal.size, d=spacing)
    individual = jnp.abs(transformed) ** 2
    spectrum = jnp.mean(individual, axis=0)
    return MultitaperSpectrumResult(frequencies, spectrum, individual, float(2 * count))


def cross_spectrum_and_coherence(
    left: ArrayLike,
    right: ArrayLike,
    /,
    *,
    time_bandwidth: float = 3.5,
    taper_count: int | None = None,
    sample_spacing: float = 1.0,
    complex_input: bool | None = None,
) -> tuple[Array, Array, Array]:
    left_ = jnp.asarray(left)
    right_ = jnp.asarray(right)
    if left_.shape != right_.shape or left_.ndim != 1 or left_.size < 2:
        raise ValueError("Cross-spectrum signals must be aligned nontrivial vectors.")
    if complex_input is not None and not isinstance(complex_input, bool):
        raise TypeError("complex_input must be a bool or None.")
    is_complex_signal = bool(
        jnp.issubdtype(left_.dtype, jnp.complexfloating)
        or jnp.issubdtype(right_.dtype, jnp.complexfloating)
    )
    if complex_input is False and is_complex_signal:
        raise TypeError(
            "cross_spectrum_and_coherence with complex_input=False requires real-valued signals."
        )
    use_complex = complex_input is True or is_complex_signal
    promoted = jnp.result_type(left_.dtype, right_.dtype)
    if not jnp.issubdtype(promoted, jnp.inexact):
        promoted = jnp.dtype(jnp.float64)
    left_ = left_.astype(promoted)
    right_ = right_.astype(promoted)
    bandwidth, count, spacing = _multitaper_parameters(
        left_.size, time_bandwidth, taper_count, sample_spacing
    )
    tapers = jnp.asarray(
        scipy_signal.windows.dpss(left_.size, bandwidth, Kmax=count),
        dtype=left_.real.dtype,
    ).astype(promoted)
    if use_complex:
        left_fft = jnp.fft.fft(tapers * left_[None, :], axis=-1)
        right_fft = jnp.fft.fft(tapers * right_[None, :], axis=-1)
        frequencies = jnp.fft.fftfreq(left_.size, d=spacing)
    else:
        left_fft = jnp.fft.rfft(tapers * left_[None, :], axis=-1)
        right_fft = jnp.fft.rfft(tapers * right_[None, :], axis=-1)
        frequencies = jnp.fft.rfftfreq(left_.size, d=spacing)
    cross = jnp.mean(left_fft * jnp.conj(right_fft), axis=0)
    left_power = jnp.mean(jnp.abs(left_fft) ** 2, axis=0)
    right_power = jnp.mean(jnp.abs(right_fft) ** 2, axis=0)
    tiny = jnp.asarray(jnp.finfo(left_power.dtype).tiny, dtype=left_power.dtype)
    denominator = jnp.maximum(left_power * right_power, tiny)
    coherence = jnp.clip(
        jnp.abs(cross) ** 2 / denominator,
        jnp.asarray(0.0, dtype=left_power.dtype),
        jnp.asarray(1.0, dtype=left_power.dtype),
    )
    return frequencies, cross, coherence


def analytic_signal(values: ArrayLike, /, *, axis: int = -1) -> Array:
    """Compute the complex analytic signal via the discrete Hilbert transform."""
    signal = jnp.asarray(values)
    if jnp.issubdtype(signal.dtype, jnp.complexfloating):
        raise TypeError("analytic_signal requires a real-valued signal.")
    if signal.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("analytic_signal requires a numeric signal, not bool.")
    if not jnp.issubdtype(signal.dtype, jnp.floating):
        signal = signal.astype(jnp.float64)
    resolved_axis = _normalize_axis(axis, signal.ndim)
    canonical = jnp.moveaxis(signal, resolved_axis, -1)
    length = canonical.shape[-1]
    if length <= 0:
        raise ValueError("analytic_signal requires a nonempty signal axis.")
    spectrum = jnp.fft.fft(canonical, axis=-1)
    multiplier = jnp.zeros((length,), dtype=canonical.dtype)
    if length % 2 == 0:
        multiplier = (
            multiplier.at[0]
            .set(jnp.asarray(1.0, dtype=canonical.dtype))
            .at[length // 2]
            .set(jnp.asarray(1.0, dtype=canonical.dtype))
            .at[1 : length // 2]
            .set(jnp.asarray(2.0, dtype=canonical.dtype))
        )
    else:
        multiplier = (
            multiplier.at[0]
            .set(jnp.asarray(1.0, dtype=canonical.dtype))
            .at[1 : (length + 1) // 2]
            .set(jnp.asarray(2.0, dtype=canonical.dtype))
        )
    broadcast_shape = (1,) * (canonical.ndim - 1) + (length,)
    scaled = spectrum * multiplier.reshape(broadcast_shape).astype(spectrum.dtype)
    analytic = jnp.fft.ifft(scaled, axis=-1)
    return jnp.moveaxis(analytic, -1, resolved_axis)


def nco_mix(
    values: ArrayLike,
    frequency_hz: ArrayLike,
    sample_rate_hz: ArrayLike,
    /,
    *,
    axis: int = -1,
    initial_time_s: ArrayLike = 0.0,
    initial_phase_rad: ArrayLike = 0.0,
    sign: PhasorSign = -1,
    error_free: bool = True,
) -> Array:
    """Digitally mix ``values`` with a complex NCO carrier along ``axis``.

    Computes ``values[..., n] * exp(sign * i * (2*pi*f*(t0 + n/fs) + phi0))``.
    When ``error_free=True`` (default), uses a compensated phase increment
    per sample and separates the initial timestamp to avoid losing phase.
    """
    if not isinstance(error_free, bool):
        raise TypeError("error_free must be a bool.")
    if isinstance(sign, bool) or not isinstance(sign, Integral):
        raise TypeError("sign must be -1 or 1.")
    sign_int = int(sign)
    if sign_int == -1:
        resolved_sign: PhasorSign = -1
    elif sign_int == 1:
        resolved_sign = 1
    else:
        raise ValueError(f"sign must be -1 or 1; got {sign!r}.")

    signal = jnp.asarray(values)
    if signal.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("nco_mix requires numeric signal values, not bool.")
    if not jnp.issubdtype(signal.dtype, jnp.inexact):
        signal = signal.astype(jnp.float64)
    resolved_axis = _normalize_axis(axis, signal.ndim)
    canonical = jnp.moveaxis(signal, resolved_axis, -1)
    length = canonical.shape[-1]
    if length <= 0:
        raise ValueError("nco_mix requires a nonempty signal axis.")

    real_dtype = jnp.promote_types(canonical.real.dtype, jnp.dtype(jnp.float32))
    freq = jnp.asarray(frequency_hz, dtype=real_dtype)
    fs = jnp.asarray(sample_rate_hz, dtype=real_dtype)
    t0 = jnp.asarray(initial_time_s, dtype=real_dtype)
    phi0 = jnp.asarray(initial_phase_rad, dtype=real_dtype)
    if freq.ndim != 0 or fs.ndim != 0 or t0.ndim != 0 or phi0.ndim != 0:
        raise ValueError(
            "frequency_hz, sample_rate_hz, initial_time_s, and initial_phase_rad must be scalars."
        )
    fs = eqx.error_if(
        fs,
        ~jnp.isfinite(fs) | (fs <= jnp.asarray(0.0, dtype=real_dtype)),
        "sample_rate_hz must be finite and positive.",
    )
    indices = jnp.arange(length, dtype=real_dtype)
    two_pi_sign = jnp.asarray(2.0 * math.pi * resolved_sign, dtype=real_dtype)
    if error_free:
        # Refine f / fs before multiplying by the sample index. Computing n / fs
        # first rounds every sample timestamp independently, producing phase noise.
        increment = freq / fs
        prod_hi, prod_lo = two_product_fma(increment, fs)
        increment_lo = ((freq - prod_hi) - prod_lo) / fs
        relative_cycles = reduced_product_cycles(
            increment, indices
        ) + reduced_product_cycles(increment_lo, indices)
        angle = two_pi_sign * (relative_cycles + reduced_product_cycles(freq, t0))
    else:
        angle = two_pi_sign * freq * (t0 + indices / fs)
    carrier = jax.lax.complex(jnp.cos(angle), jnp.sin(angle))

    phase_angle = jnp.asarray(float(resolved_sign), dtype=real_dtype) * phi0
    phase_phasor = jax.lax.complex(jnp.cos(phase_angle), jnp.sin(phase_angle))
    carrier = carrier * phase_phasor
    broadcast_shape = (1,) * (canonical.ndim - 1) + (length,)
    mixed = canonical.astype(carrier.dtype) * carrier.reshape(broadcast_shape)
    return jnp.moveaxis(mixed, -1, resolved_axis)


def _spatial_smooth(covariance: Array, subarray_size: int, /) -> Array:
    dimension = covariance.shape[-1]
    subarrays = dimension - subarray_size + 1
    starts = jnp.arange(subarrays, dtype=jnp.int32)
    flat = covariance.reshape((-1, dimension, dimension))

    def _one_matrix(mat: Array) -> Array:
        blocks = jax.vmap(
            lambda start: jax.lax.dynamic_slice(
                mat, (start, start), (subarray_size, subarray_size)
            )
        )(starts)
        return jnp.mean(blocks, axis=0)

    smoothed = jax.vmap(_one_matrix)(flat)
    return smoothed.reshape((*covariance.shape[:-2], subarray_size, subarray_size))


def _normalize_snapshot_weights(
    mask: ArrayLike | None,
    batch_shape: tuple[int, ...],
    samples: int,
    real_dtype: jnp.dtype,
    /,
) -> Array:
    """Validate and broadcast optional snapshot validity weights to ``(*batch, 1, K)``."""
    if mask is None:
        return jnp.ones((*batch_shape, 1, samples), dtype=real_dtype)
    raw_mask = jnp.asarray(mask)
    if jnp.issubdtype(raw_mask.dtype, jnp.complexfloating):
        raise TypeError("mask must be boolean or real-valued.")
    if raw_mask.ndim == 1:
        if raw_mask.shape[0] != samples:
            raise ValueError("1D mask length must match snapshot count.")
        expanded = raw_mask.reshape((1,) * len(batch_shape) + (1, samples))
        weights = jnp.broadcast_to(
            expanded.astype(real_dtype), (*batch_shape, 1, samples)
        )
    elif raw_mask.shape == (*batch_shape, samples):
        weights = raw_mask.astype(real_dtype)[..., None, :]
    else:
        raise ValueError("mask must have shape (samples,) or (*batch_shape, samples).")
    zero = jnp.asarray(0.0, dtype=real_dtype)
    return eqx.error_if(
        weights,
        ~jnp.all(jnp.isfinite(weights)) | jnp.any(weights < zero),
        "mask weights must be finite and nonnegative.",
    )


def sample_covariance_matrix(
    snapshots: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    forward_backward: bool = False,
    subarray_size: int | None = None,
    center: bool = False,
) -> Array:
    """Estimate Hermitian sample covariance from ``(..., channels, snapshots)`` data.

    Supports optional snapshot validity weights/masks, weighted mean centering,
    overlapping spatial smoothing of size ``subarray_size`` for coherent signal
    decorrelation, and forward-backward mirror averaging ``0.5 * (R + J R* J)``.
    """
    if not isinstance(forward_backward, bool):
        raise TypeError("forward_backward must be a bool.")
    if not isinstance(center, bool):
        raise TypeError("center must be a bool.")
    data = jnp.asarray(snapshots)
    if data.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("sample_covariance_matrix requires numeric snapshots, not bool.")
    if not jnp.issubdtype(data.dtype, jnp.inexact):
        data = data.astype(jnp.float64)
    if data.ndim < 2 or data.shape[-2] == 0 or data.shape[-1] == 0:
        raise ValueError(
            "snapshots must have shape (..., channels, samples) with positive trailing sizes."
        )

    channels = data.shape[-2]
    samples = data.shape[-1]
    batch_shape = data.shape[:-2]
    real_dtype = data.real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)

    weights = _normalize_snapshot_weights(mask, batch_shape, samples, real_dtype)
    weight_sum = jnp.sum(weights, axis=-1, keepdims=True)
    positive = weight_sum > zero
    safe_sum = jnp.where(positive, weight_sum, one)
    if mask is not None:
        # Zero weights exclude snapshots, including missing (NaN) samples.
        missing = (weights == zero) & ~jnp.isfinite(data)
        data = jnp.where(missing, jnp.zeros_like(data), data)
    if center:
        weighted_mean = jnp.sum(
            data * weights.astype(data.dtype), axis=-1, keepdims=True
        ) / safe_sum.astype(data.dtype)
        data = data - weighted_mean

    # Apply each weight once, avoiding sqrt's undefined derivative at zero weight.
    weighted = data * weights.astype(data.dtype)
    gram = weighted @ jnp.swapaxes(jnp.conj(data), -1, -2)
    # A weighted product rounds each triangle independently; restore Hermitian symmetry.
    gram = 0.5 * gram + 0.5 * jnp.swapaxes(jnp.conj(gram), -1, -2)
    covariance = jnp.where(
        positive, gram / safe_sum.astype(gram.dtype), jnp.zeros_like(gram)
    )

    if subarray_size is not None:
        sub = _positive_int(subarray_size, "subarray_size")
        if sub > channels:
            raise ValueError(
                f"subarray_size ({sub}) must not exceed channel count ({channels})."
            )
        if sub < channels:
            covariance = _spatial_smooth(covariance, sub)

    if forward_backward:
        half = jnp.asarray(0.5, dtype=real_dtype).astype(covariance.dtype)
        mirrored = jnp.conj(covariance[..., ::-1, ::-1])
        covariance = half * (covariance + mirrored)

    return covariance


def resample_nonuniform(
    source_times: ArrayLike,
    values: ArrayLike,
    target_times: ArrayLike,
    /,
) -> Array:
    """Piecewise-linear resampling from strictly increasing irregular samples."""

    source = jnp.asarray(source_times)
    field = jnp.asarray(values)
    target = jnp.asarray(target_times)
    if source.ndim != 1 or target.ndim != 1 or field.shape[0] != source.size:
        raise ValueError("Nonuniform resampling requires aligned leading sample axes.")
    source = eqx.error_if(
        source,
        jnp.any(~jnp.isfinite(source)) | jnp.any(jnp.diff(source) <= 0.0),
        "source_times must be finite and strictly increasing.",
    )
    return linear_interpolate(
        source,
        field,
        target,
        axis=0,
        bounds="clip",
    ).values


__all__ = [
    "FFTConvolutionState",
    "IIRDesignKind",
    "MultitaperSpectrumResult",
    "SOSFilterPlan",
    "SOSFilterResult",
    "SOSFilterState",
    "STFTPlan",
    "StreamingFFTConvolutionPlan",
    "analytic_signal",
    "cross_spectrum_and_coherence",
    "design_fir",
    "design_iir_sos",
    "multitaper_spectrum",
    "nco_mix",
    "resample_nonuniform",
    "sample_covariance_matrix",
]
