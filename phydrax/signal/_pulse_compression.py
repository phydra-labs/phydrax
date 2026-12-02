#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable matched filtering, spectral-weighting FIR design, and ambiguity."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._numerics._error_free import compensated_phasor
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import DenseLinearOperator, LinearSystem, solve
from ..typing import (
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Inexact,
    Int32,
    parse,
    Scalar,
    Size,
    VariadicDim,
)
from ._axis import _normalize_axis
from ._convolution import convolve


type PulseCompressionMode = Literal["input-length", "full", "valid"]
type PulseCompressionScaling = Literal["none", "unit-energy", "unit-peak"]
type PulseCompressionMethod = Literal["fft", "direct"]
type AmbiguityKind = Literal["narrowband", "wideband"]


class _RefDim(Dim):
    """Reference waveform sample count."""


class _SignalDims(VariadicDim):
    """Arbitrary compressed signal tensor shape."""


class _BatchDims(VariadicDim):
    """Leading batch axes of compressed peak diagnostics."""


def _as_complex_or_real_1d(values: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(values)
    if array.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be numeric, not bool.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    if array.ndim != 1 or array.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array.")
    return array


@final
class PulseCompressionPlan(StrictModule, NonTrainableState):
    """Static matched-filter pulse-compression configuration."""

    mode: PulseCompressionMode = eqx.field(static=True)
    scaling: PulseCompressionScaling = eqx.field(static=True)
    method: PulseCompressionMethod = eqx.field(static=True)
    fft_size: int | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: PulseCompressionMode = "input-length",
        scaling: PulseCompressionScaling = "unit-energy",
        method: PulseCompressionMethod = "fft",
        fft_size: int | None = None,
    ) -> None:
        resolved_mode = parse(mode, PulseCompressionMode, "mode")
        resolved_scaling = parse(scaling, PulseCompressionScaling, "scaling")
        resolved_method = parse(method, PulseCompressionMethod, "method")
        resolved_fft = (
            None if fft_size is None else positive_integer(fft_size, "fft_size")
        )
        self.mode = resolved_mode
        self.scaling = resolved_scaling
        self.method = resolved_method
        self.fft_size = resolved_fft
        self.plan_id = canonical_fingerprint(
            {
                "kind": "pulse-compression-plan",
                "mode": resolved_mode,
                "scaling": resolved_scaling,
                "method": resolved_method,
                "fft_size": resolved_fft,
            }
        )


@final
class PulseCompressionResult(StrictModule, NonTrainableState):
    """Compressed pulse waveform and peak detection evidence."""

    __strict_contract__ = True

    compressed: Inexact[_SignalDims]
    peak_index: Int32[_BatchDims]
    peak_magnitude: Float[_BatchDims]
    finite: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)
    prepared_id: Identifier = eqx.field(static=True)


def _convolve_full_with_optional_fft_size(
    canonical: Array,
    kernel: Array,
    method: PulseCompressionMethod,
    fft_size: int | None,
    /,
) -> Array:
    sample_count = canonical.shape[-1]
    ref_len = kernel.shape[0]
    full_len = sample_count + ref_len - 1
    if fft_size is None:
        return convolve(canonical, kernel, axis=-1, mode="full", method=method)
    if fft_size < full_len:
        raise ValueError(
            f"fft_size ({fft_size}) must be at least signal + reference - 1 ({full_len})."
        )
    if jnp.issubdtype(canonical.dtype, jnp.complexfloating) or jnp.issubdtype(
        kernel.dtype, jnp.complexfloating
    ):
        c_dtype = (
            jnp.dtype(jnp.complex128)
            if canonical.real.dtype == jnp.dtype(jnp.float64)
            else jnp.dtype(jnp.complex64)
        )
        sig_fft = jnp.fft.fft(canonical.astype(c_dtype), n=fft_size, axis=-1)
        ker_fft = jnp.fft.fft(kernel.astype(c_dtype), n=fft_size)
        bshape = (1,) * (canonical.ndim - 1) + (fft_size,)
        full = jnp.fft.ifft(sig_fft * ker_fft.reshape(bshape), n=fft_size, axis=-1)
    else:
        sig_fft = jnp.fft.rfft(canonical, n=fft_size, axis=-1)
        ker_fft = jnp.fft.rfft(kernel.astype(canonical.dtype), n=fft_size)
        bshape = (1,) * (canonical.ndim - 1) + (sig_fft.shape[-1],)
        full = jnp.fft.irfft(sig_fft * ker_fft.reshape(bshape), n=fft_size, axis=-1)
    return full[..., :full_len]


@final
class PreparedPulseCompression(StrictModule, NonTrainableState):
    """Prepared matched/mismatched pulse-compression filter with energy evidence."""

    __strict_contract__ = True

    plan: PulseCompressionPlan
    reference_length: Size[_RefDim] = eqx.field(static=True)
    matched_kernel: Inexact[_RefDim]
    reference_energy: Float[Scalar]
    kernel_energy: Float[Scalar]
    peak_gain: Float[Scalar]
    prepared_id: Identifier = eqx.field(static=True)

    def apply(
        self,
        received: ArrayLike,
        /,
        *,
        axis: int = -1,
    ) -> PulseCompressionResult:
        """Apply prepared matched filter along ``axis``."""
        signal = jnp.asarray(received)
        if signal.dtype == jnp.dtype(jnp.bool_):
            raise TypeError("received must be numeric, not bool.")
        if not jnp.issubdtype(signal.dtype, jnp.inexact):
            signal = signal.astype(jnp.float64)
        resolved_axis = _normalize_axis(axis, signal.ndim)
        canonical = jnp.moveaxis(signal, resolved_axis, -1)
        sample_count = canonical.shape[-1]
        if sample_count <= 0:
            raise ValueError("received signal axis must be nonempty.")

        kernel = self.matched_kernel
        if jnp.issubdtype(canonical.dtype, jnp.complexfloating) or jnp.issubdtype(
            kernel.dtype, jnp.complexfloating
        ):
            real_dtype = (
                jnp.dtype(jnp.float64)
                if canonical.real.dtype == jnp.dtype(jnp.float64)
                or kernel.real.dtype == jnp.dtype(jnp.float64)
                else jnp.dtype(jnp.float32)
            )
            target_dtype = (
                jnp.dtype(jnp.complex128)
                if real_dtype == jnp.dtype(jnp.float64)
                else jnp.dtype(jnp.complex64)
            )
        else:
            target_dtype = (
                jnp.dtype(jnp.float64)
                if canonical.dtype == jnp.dtype(jnp.float64)
                or kernel.dtype == jnp.dtype(jnp.float64)
                else jnp.dtype(jnp.float32)
            )

        canonical = canonical.astype(target_dtype)
        kernel = kernel.astype(target_dtype)
        full = _convolve_full_with_optional_fft_size(
            canonical, kernel, self.plan.method, self.plan.fft_size
        )

        ref_len = self.reference_length
        match self.plan.mode:
            case "full":
                sliced = full
            case "input-length":
                start = ref_len - 1
                sliced = full[..., start : start + sample_count]
            case "valid":
                if sample_count < ref_len:
                    raise ValueError(
                        f"valid mode requires received length ({sample_count}) >= reference length ({ref_len})."
                    )
                start = ref_len - 1
                sliced = full[..., start:sample_count]
            case _:
                assert_never(self.plan.mode)

        magnitudes = jnp.abs(sliced).astype(sliced.real.dtype)
        peak_index = jnp.argmax(magnitudes, axis=-1).astype(jnp.int32)
        peak_magnitude = jnp.max(magnitudes, axis=-1).astype(sliced.real.dtype)
        compressed = jnp.moveaxis(sliced, -1, resolved_axis)
        finite = jnp.all(jnp.isfinite(compressed))
        return PulseCompressionResult(
            compressed=compressed,
            peak_index=peak_index,
            peak_magnitude=peak_magnitude,
            finite=finite,
            plan_id=self.plan.plan_id,
            prepared_id=self.prepared_id,
        )


@checked
def prepare_pulse_compression(
    plan: PulseCompressionPlan,
    reference: ArrayLike,
    /,
    *,
    window: ArrayLike | None = None,
) -> PreparedPulseCompression:
    """Prepare a matched (or windowed mismatched) pulse-compression kernel."""
    ref = _as_complex_or_real_1d(reference, "reference")
    ref_len = ref.shape[0]
    real_dtype = ref.real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)

    if window is None:
        weighted = ref
    else:
        win = _as_complex_or_real_1d(window, "window")
        if win.shape[0] != ref_len:
            raise ValueError(
                f"window length ({win.shape[0]}) must match reference length ({ref_len})."
            )
        weighted = ref * win.astype(ref.dtype)

    raw_kernel = jnp.conj(weighted[::-1])
    ref_energy = jnp.sum(jnp.real(ref * jnp.conj(ref))).astype(real_dtype)
    raw_energy = jnp.sum(jnp.real(raw_kernel * jnp.conj(raw_kernel))).astype(real_dtype)
    zero_lag = jnp.sum(ref * jnp.conj(weighted))
    raw_peak = jnp.abs(zero_lag).astype(real_dtype)

    match plan.scaling:
        case "none":
            kernel = raw_kernel
        case "unit-energy":
            safe_energy = eqx.error_if(
                raw_energy,
                ~jnp.isfinite(raw_energy) | (raw_energy <= zero),
                "Cannot apply unit-energy scaling to a zero-energy reference kernel.",
            )
            kernel = raw_kernel / jnp.sqrt(safe_energy).astype(raw_kernel.dtype)
        case "unit-peak":
            safe_peak = eqx.error_if(
                raw_peak,
                ~jnp.isfinite(raw_peak) | (raw_peak <= zero),
                "Cannot apply unit-peak scaling when zero-lag response is zero.",
            )
            kernel = raw_kernel / safe_peak.astype(raw_kernel.dtype)
        case _:
            assert_never(plan.scaling)

    kernel_energy = jnp.sum(jnp.real(kernel * jnp.conj(kernel))).astype(real_dtype)
    peak_gain = jnp.abs(jnp.sum(ref * kernel[::-1])).astype(real_dtype)
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-pulse-compression",
            "plan_id": plan.plan_id,
            "reference_length": ref_len,
            "has_window": window is not None,
        }
    )
    return PreparedPulseCompression(
        plan=plan,
        reference_length=ref_len,
        matched_kernel=kernel,
        reference_energy=ref_energy,
        kernel_energy=kernel_energy,
        peak_gain=peak_gain,
        prepared_id=prepared_id,
    )


def design_spectral_weighting_fir(
    reference: ArrayLike,
    /,
    *,
    filter_length: int | None = None,
    target_window: ArrayLike | None = None,
    regularization: float = 1.0e-4,
) -> Array:
    """Design a finite sidelobe-suppressing mismatched FIR filter via native `phydrax.linalg.solve`.

    Solves ``(S^H S + reg * I) h = S^H d`` where ``S`` is the Toeplitz convolution
    matrix of ``reference`` and ``d`` is the desired impulse (or windowed
    autocorrelation) response, normalized to unit compressed peak.
    """
    ref = _as_complex_or_real_1d(reference, "reference")
    ref_len = ref.shape[0]
    taps = (
        ref_len
        if filter_length is None
        else positive_integer(filter_length, "filter_length")
    )
    if taps < ref_len:
        raise ValueError(
            f"filter_length ({taps}) must be at least reference length ({ref_len})."
        )
    reg = finite_real_scalar(regularization, "regularization")
    if reg < 0.0:
        raise ValueError("regularization must be finite and nonnegative.")

    out_len = ref_len + taps - 1
    dtype = ref.dtype
    real_dtype = ref.real.dtype
    row_idx = jnp.arange(out_len, dtype=jnp.int32)[:, None]
    col_idx = jnp.arange(taps, dtype=jnp.int32)[None, :]
    lag = row_idx - col_idx
    valid = (lag >= 0) & (lag < ref_len)
    safe_lag = jnp.where(valid, lag, jnp.asarray(0, dtype=jnp.int32))
    conv_matrix = jnp.where(valid, ref[safe_lag], jnp.asarray(0.0, dtype=dtype))

    peak_pos = (out_len - 1) // 2
    if target_window is None:
        desired = (
            jnp.zeros((out_len,), dtype=dtype)
            .at[peak_pos]
            .set(jnp.asarray(1.0, dtype=dtype))
        )
    else:
        win = _as_complex_or_real_1d(target_window, "target_window")
        if win.shape[0] == out_len:
            desired = win.astype(dtype)
        elif win.shape[0] == ref_len:
            weighted_auto = convolve(
                ref,
                jnp.conj((ref * win.astype(dtype))[::-1]),
                mode="full",
                method="direct",
            )
            pad_left = peak_pos - (ref_len - 1)
            desired = jnp.zeros((out_len,), dtype=dtype)
            desired = desired.at[pad_left : pad_left + 2 * ref_len - 1].set(weighted_auto)
            peak_val = jnp.abs(desired[peak_pos]).astype(real_dtype)
            safe_peak = jnp.where(
                peak_val > jnp.asarray(0.0, dtype=real_dtype),
                peak_val,
                jnp.asarray(1.0, dtype=real_dtype),
            )
            desired = desired / safe_peak.astype(dtype)
        else:
            raise ValueError(
                f"target_window length ({win.shape[0]}) must equal reference length ({ref_len}) or full output length ({out_len})."
            )

    gram = jnp.conj(conv_matrix.T) @ conv_matrix
    scale = jnp.real(jnp.trace(gram)).astype(real_dtype) / jnp.asarray(
        float(taps), dtype=real_dtype
    )
    diag_load = (
        jnp.asarray(reg, dtype=real_dtype)
        * jnp.maximum(scale, jnp.asarray(1.0, dtype=real_dtype))
    ).astype(dtype)
    system_matrix = gram + diag_load * jnp.eye(taps, dtype=dtype)
    rhs = jnp.conj(conv_matrix.T) @ desired

    result = solve(LinearSystem(DenseLinearOperator(system_matrix)), rhs)
    fir = result.value
    # Normalize to unit compressed peak at `peak_pos`.
    peak_response = jnp.abs((conv_matrix @ fir)[peak_pos]).astype(real_dtype)
    safe_resp = jnp.where(
        peak_response > jnp.asarray(0.0, dtype=real_dtype),
        peak_response,
        jnp.asarray(1.0, dtype=real_dtype),
    )
    return fir / safe_resp.astype(dtype)


def _sinc_kernel(delta: Array, /) -> Array:
    """Differentiable normalized ``sin(pi * x) / (pi * x)`` without 0/0 NaN."""
    dtype = delta.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    pi = jnp.asarray(math.pi, dtype=dtype)
    nonzero = jnp.abs(delta) > jnp.asarray(1.0e-12, dtype=dtype)
    safe = jnp.where(nonzero, delta, one)
    return jnp.where(nonzero, jnp.sin(pi * safe) / (pi * safe), one + zero * delta)


def ambiguity_function(
    waveform: ArrayLike,
    delays: ArrayLike,
    dopplers: ArrayLike,
    /,
    *,
    sample_rate_hz: float = 1.0,
    reference_waveform: ArrayLike | None = None,
    kind: AmbiguityKind = "narrowband",
    carrier_frequency_hz: float | None = None,
) -> Array:
    """Evaluate narrowband or wideband (cross-)ambiguity function ``chi(tau, f_D)``.

    Returns an array of shape ``(len(delays), len(dopplers))`` obeying the exact
    radar volume conservation identity ``sum |chi|^2 dtau df_D == |chi(0, 0)|^2``
    on full integer-lag / Nyquist-Doppler grids.
    """
    u = _as_complex_or_real_1d(waveform, "waveform")
    v = (
        u
        if reference_waveform is None
        else _as_complex_or_real_1d(reference_waveform, "reference_waveform")
    )
    if v.shape[0] != u.shape[0]:
        raise ValueError("waveform and reference_waveform must have the same length.")
    fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
    resolved_kind = parse(kind, AmbiguityKind, "kind")

    tau_arr = jnp.asarray(delays)
    fd_arr = jnp.asarray(dopplers)
    if (
        tau_arr.ndim != 1
        or fd_arr.ndim != 1
        or tau_arr.shape[0] == 0
        or fd_arr.shape[0] == 0
    ):
        raise ValueError("delays and dopplers must be nonempty 1D arrays.")

    real_dtype = u.real.dtype
    complex_dtype = (
        jnp.dtype(jnp.complex128)
        if real_dtype == jnp.dtype(jnp.float64)
        else jnp.dtype(jnp.complex64)
    )
    u_c = u.astype(complex_dtype)
    v_c = v.astype(complex_dtype)
    tau = tau_arr.astype(real_dtype)
    fd = fd_arr.astype(real_dtype)
    n_samples = u.shape[0]
    dt = jnp.asarray(1.0 / fs, dtype=real_dtype)
    fs_a = jnp.asarray(fs, dtype=real_dtype)
    n_idx = jnp.arange(n_samples, dtype=real_dtype)
    t_n = n_idx * dt

    # Doppler phasor matrix exp(+i * 2 * pi * f_D * t_n) of shape (F, N).
    doppler_phasor = compensated_phasor(fd[:, None], t_n[None, :], sign=1).astype(
        complex_dtype
    )

    match resolved_kind:
        case "narrowband":
            # Evaluate v*(t_n - tau) via exact bandlimited sinc shift: shape (D, N).
            tau_samples = tau * fs_a
            # delta[d, n, m] = n - tau_samples[d] - m
            delta = (
                n_idx[None, :, None] - tau_samples[:, None, None] - n_idx[None, None, :]
            )
            interp_weights = _sinc_kernel(delta).astype(complex_dtype)
            v_shifted = interp_weights @ v_c  # (D, N)
            # chi[d, f] = dt * sum_n u[n] * conj(v_shifted[d, n]) * doppler_phasor[f, n]
            weighted_u = u_c[None, :] * jnp.conj(v_shifted)  # (D, N)
            chi = (weighted_u @ doppler_phasor.T) * dt.astype(complex_dtype)
            return chi
        case "wideband":
            if carrier_frequency_hz is None:
                raise ValueError(
                    "carrier_frequency_hz is required for wideband ambiguity evaluation."
                )
            fc = jnp.asarray(
                positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz"),
                dtype=real_dtype,
            )
            alpha = jnp.asarray(1.0, dtype=real_dtype) + fd / fc  # (F,)
            alpha = eqx.error_if(
                alpha,
                jnp.any(alpha <= jnp.asarray(0.0, dtype=real_dtype)),
                "Wideband Doppler scale 1 + f_D / f_c must be strictly positive.",
            )
            # Sample argument alpha[f] * (n - tau[d] * fs) for all (d, f, n):
            tau_samples = tau * fs_a
            scaled_pos = alpha[None, :, None] * (
                n_idx[None, None, :] - tau_samples[:, None, None]
            )  # (D, F, N)
            delta = scaled_pos[:, :, :, None] - n_idx[None, None, None, :]  # (D, F, N, N)
            v_shifted = _sinc_kernel(delta).astype(complex_dtype) @ v_c  # (D, F, N)
            integrand = (
                u_c[None, None, :] * jnp.conj(v_shifted) * doppler_phasor[None, :, :]
            )
            scale = (dt * jnp.sqrt(alpha))[None, :].astype(complex_dtype)
            return jnp.sum(integrand, axis=-1) * scale
        case _:
            assert_never(resolved_kind)


__all__ = [
    "AmbiguityKind",
    "PreparedPulseCompression",
    "PulseCompressionMethod",
    "PulseCompressionMode",
    "PulseCompressionPlan",
    "PulseCompressionResult",
    "PulseCompressionScaling",
    "ambiguity_function",
    "design_spectral_weighting_fir",
    "prepare_pulse_compression",
]
