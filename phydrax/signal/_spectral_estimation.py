#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import nonnegative_integer
from ..typing import parse
from ._axis import _normalize_axis, _positive_int
from ._framing import frame
from ._windows import blackman_harris_window, hann_window, tukey_window


type WelchDetrendKind = Literal["none", "mean"]
type WelchWindowKind = Literal["hann", "tukey", "blackman-harris"]
type WelchAverageKind = Literal["mean", "median"]


class WelchSpectrumResult(StrictModule):
    frequencies: Array
    power_spectral_density: Array
    segment_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


def _median_bias(count: int, dtype: DTypeLike, /) -> Array:
    pairs = 2.0 * np.arange(1, (count - 1) // 2 + 1, dtype=np.float64)
    bias = 1.0 + np.sum(1.0 / (pairs + 1.0) - 1.0 / pairs)
    return jnp.asarray(bias, dtype=dtype)


class WelchSpectrumPlan(StrictModule, NonTrainableState):
    """Welch PSD estimator supporting real one-sided and complex two-sided signals."""

    sample_interval: float = eqx.field(static=True)
    segment_length: int = eqx.field(static=True)
    overlap: int = eqx.field(static=True)
    detrend: WelchDetrendKind = eqx.field(static=True)
    window: WelchWindowKind = eqx.field(static=True)
    average: WelchAverageKind = eqx.field(static=True)
    tukey_alpha: float = eqx.field(static=True)
    complex_input: bool | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        sample_interval: float,
        segment_length: int,
        /,
        *,
        overlap: int | None = None,
        detrend: WelchDetrendKind = "mean",
        window: WelchWindowKind = "hann",
        average: WelchAverageKind = "mean",
        tukey_alpha: float = 0.5,
        complex_input: bool | None = None,
    ) -> None:
        interval = float(sample_interval)
        length = _positive_int(segment_length, "segment_length")
        overlap_ = (
            length // 2 if overlap is None else nonnegative_integer(overlap, "overlap")
        )
        detrend_ = parse(detrend, WelchDetrendKind, "detrend")
        window_ = parse(window, WelchWindowKind, "window")
        average_ = parse(average, WelchAverageKind, "average")
        alpha = float(tukey_alpha)
        if complex_input is not None and not isinstance(complex_input, bool):
            raise TypeError("complex_input must be a bool or None.")
        if (
            not np.isfinite(interval)
            or interval <= 0.0
            or length < 2
            or not 0 <= overlap_ < length
            or not np.isfinite(alpha)
            or not 0.0 <= alpha <= 1.0
        ):
            raise ValueError(
                "Welch sampling, segment, overlap, detrend, window, or averaging is invalid."
            )
        self.sample_interval = interval
        self.segment_length = length
        self.overlap = overlap_
        self.detrend = detrend_
        self.window = window_
        self.average = average_
        self.tukey_alpha = alpha
        self.complex_input = complex_input
        payload: dict[str, object] = {
            "kind": "welch-spectrum",
            "sample_interval": interval,
            "segment_length": length,
            "overlap": overlap_,
            "detrend": detrend_,
            "window": {
                "kind": window_,
                "periodic": True,
                "tukey_alpha": alpha if window_ == "tukey" else None,
            },
            "average": average_,
            "scaling": "two-sided-density"
            if complex_input is True
            else "one-sided-density",
        }
        if complex_input is not None:
            payload["complex_input"] = complex_input
        self.plan_id = canonical_fingerprint(payload)

    def _window_weights(self, dtype: jnp.dtype, /) -> Array:
        match self.window:
            case "hann":
                return hann_window(self.segment_length, periodic=True, dtype=dtype)
            case "tukey":
                return tukey_window(
                    self.segment_length,
                    self.tukey_alpha,
                    periodic=True,
                    dtype=dtype,
                )
            case "blackman-harris":
                return blackman_harris_window(
                    self.segment_length, periodic=True, dtype=dtype
                )
            case _:
                assert_never(self.window)

    def evaluate(self, values: ArrayLike, /, *, axis: int = -1) -> WelchSpectrumResult:
        signal = jnp.asarray(values)
        if not jnp.issubdtype(signal.dtype, jnp.inexact):
            raise TypeError("Welch spectrum requires an inexact signal.")
        if signal.dtype in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
            signal = signal.astype(jnp.float32)
        is_complex_signal = bool(jnp.iscomplexobj(signal))
        if self.complex_input is False and is_complex_signal:
            raise TypeError(
                "Welch spectrum with complex_input=False requires a real inexact signal."
            )
        use_complex = self.complex_input is True or is_complex_signal
        if signal.ndim == 0:
            raise ValueError("Welch spectrum requires at least one signal axis.")
        resolved_axis = _normalize_axis(axis, signal.ndim)
        canonical = jnp.moveaxis(signal, resolved_axis, -1)
        framed = frame(
            canonical,
            self.segment_length,
            self.segment_length - self.overlap,
            axis=-1,
        )
        match self.detrend:
            case "mean":
                framed = framed - jnp.mean(framed, axis=-1, keepdims=True)
            case "none":
                pass
            case _:
                assert_never(self.detrend)
        real_dtype = signal.real.dtype
        window = self._window_weights(real_dtype)
        window_broadcast = window.reshape(
            (1,) * (framed.ndim - 1) + (self.segment_length,)
        )
        windowed = framed * window_broadcast.astype(framed.dtype)
        sample_frequency = jnp.asarray(1.0 / self.sample_interval, dtype=real_dtype)
        window_energy = jnp.sum(window * window).astype(real_dtype)

        if use_complex:
            transformed = jnp.fft.fft(windowed, axis=-1)
            density = (jnp.abs(transformed) ** 2).astype(real_dtype) / (
                sample_frequency * window_energy
            )
            frequencies = jnp.fft.fftfreq(
                self.segment_length, d=self.sample_interval
            ).astype(real_dtype)
        else:
            transformed = jnp.fft.rfft(windowed, axis=-1)
            density = (jnp.abs(transformed) ** 2).astype(real_dtype) / (
                sample_frequency * window_energy
            )
            one_sided_factor = (
                jnp.full((density.shape[-1],), 2.0, dtype=real_dtype)
                .at[0]
                .set(jnp.asarray(1.0, dtype=real_dtype))
            )
            if self.segment_length % 2 == 0:
                one_sided_factor = one_sided_factor.at[-1].set(
                    jnp.asarray(1.0, dtype=real_dtype)
                )
            factor_broadcast = one_sided_factor.reshape(
                (1,) * (density.ndim - 1) + (density.shape[-1],)
            )
            density = density * factor_broadcast
            frequencies = jnp.fft.rfftfreq(
                self.segment_length, d=self.sample_interval
            ).astype(real_dtype)

        match self.average:
            case "mean":
                averaged = jnp.mean(density, axis=-2)
            case "median":
                averaged = jnp.median(density, axis=-2) / _median_bias(
                    framed.shape[-2], density.dtype
                )
            case _:
                assert_never(self.average)
        return WelchSpectrumResult(
            frequencies,
            averaged,
            framed.shape[-2],
            self.plan_id,
        )


__all__ = [
    "WelchAverageKind",
    "WelchDetrendKind",
    "WelchSpectrumPlan",
    "WelchSpectrumResult",
    "WelchWindowKind",
]
