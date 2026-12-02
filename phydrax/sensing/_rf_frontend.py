#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Composable differentiable RF receiver front-end chain and noise accounting."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import scipy.signal as scipy_signal
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._likelihoods import (
    CircularComplexGaussianLikelihood,
    ComplexGaussianLikelihood,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..signal._advanced import (
    analytic_signal,
    design_iir_sos,
    SOSFilterPlan,
)
from ..typing import Bool, checked, Identifier, parse, PRNGKey, Scalar


BOLTZMANN_CONSTANT_J_PER_K: float = 1.380649e-23

type STCMode = Literal["power-law", "explicit"]
type PhaseNoiseModel = Literal["none", "wiener", "leeson"]
type AnalogFilterKind = Literal[
    "butterworth", "chebyshev1", "chebyshev2", "elliptic", "bessel"
]
type AnalogFilterBand = Literal["lowpass", "highpass", "bandpass", "bandstop"]
type AmplifierModelKind = Literal["linear", "rapp", "saleh", "memory-polynomial"]


class RFFrontEndStageRank(IntEnum):
    """Canonical physical ordering of RF receiver front-end stages."""

    STC = 1
    THERMAL_NOISE = 2
    OSCILLATOR_PHASE_NOISE = 3
    ANALOG_FILTER = 4
    AMPLIFIER_NONLINEARITY = 5
    IQ_IMBALANCE = 6
    DC_OFFSET = 7
    ADC_QUANTIZER = 8


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _as_inexact_signal(signal: ArrayLike, /) -> Array:
    array = jnp.asarray(signal)
    if array.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("RF front-end signal must be numeric, not bool.")
    if array.ndim < 1 or array.shape[-1] == 0:
        raise ValueError("RF front-end signal must have a nonempty trailing sample axis.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.float64)
    return array


def _require_key(key: PRNGKey | None, stage_name: str, /) -> PRNGKey:
    if key is None:
        raise ValueError(f"{stage_name} requires an explicit PRNGKey.")
    return parse(key, PRNGKey, "key")


def _filter_noise_metrics(
    sections: np.ndarray, sample_rate_hz: float, /
) -> tuple[float, float, float]:
    """Return ``(noise_power_ratio, passband_power_gain, two_sided_enbw_hz)``."""
    frequencies, response = scipy_signal.sosfreqz(sections, worN=4096, fs=sample_rate_hz)
    power = np.abs(response) ** 2
    peak_gain = float(np.max(power))
    if not math.isfinite(peak_gain) or peak_gain <= 0.0:
        raise ValueError("Analog filter has nonpositive passband gain.")
    integral = float(np.trapezoid(power, frequencies))
    noise_ratio = 2.0 * integral / sample_rate_hz
    two_sided_enbw = 2.0 * integral / peak_gain
    return noise_ratio, peak_gain, two_sided_enbw


@final
class SignalDescription(StrictModule, NonTrainableState):
    """Analytical noise, bandwidth, circularity, and quantization accounting."""

    sample_rate_hz: float = eqx.field(static=True)
    noise_power_w: float = eqx.field(static=True)
    enbw_hz: float = eqx.field(static=True)
    quantization_step: float = eqx.field(static=True)
    circular: bool = eqx.field(static=True)
    gain_linear: float = eqx.field(static=True)
    noise_variance_i_w: float = eqx.field(static=True)
    noise_variance_q_w: float = eqx.field(static=True)
    noise_covariance_iq_w: float = eqx.field(static=True)
    is_complex: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        sample_rate_hz: float,
        noise_power_w: float = 0.0,
        enbw_hz: float | None = None,
        quantization_step: float = 0.0,
        circular: bool = True,
        gain_linear: float = 1.0,
        noise_variance_i_w: float | None = None,
        noise_variance_q_w: float | None = None,
        noise_covariance_iq_w: float = 0.0,
        is_complex: bool = True,
    ) -> None:
        fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
        noise = _nonnegative_finite_float(noise_power_w, "noise_power_w")
        if not isinstance(is_complex, bool):
            raise TypeError("is_complex must be a bool.")
        if not isinstance(circular, bool):
            raise TypeError("circular must be a bool.")
        default_bw = fs if is_complex else 0.5 * fs
        bw = default_bw if enbw_hz is None else positive_finite_float(enbw_hz, "enbw_hz")
        qstep = _nonnegative_finite_float(quantization_step, "quantization_step")
        gain = positive_finite_float(gain_linear, "gain_linear")
        cov_iq = finite_real_scalar(noise_covariance_iq_w, "noise_covariance_iq_w")
        if noise_variance_i_w is None and noise_variance_q_w is None:
            var_i = 0.5 * noise if is_complex else noise
            var_q = 0.5 * noise if is_complex else 0.0
        else:
            var_i = _nonnegative_finite_float(
                0.0 if noise_variance_i_w is None else noise_variance_i_w,
                "noise_variance_i_w",
            )
            var_q = _nonnegative_finite_float(
                0.0 if noise_variance_q_w is None else noise_variance_q_w,
                "noise_variance_q_w",
            )
            noise = var_i + var_q
        if cov_iq * cov_iq > var_i * var_q + 1.0e-30:
            raise ValueError("I/Q noise covariance matrix must be positive semidefinite.")
        self.sample_rate_hz = fs
        self.noise_power_w = noise
        self.enbw_hz = bw
        self.quantization_step = qstep
        self.circular = circular and is_complex
        self.gain_linear = gain
        self.noise_variance_i_w = var_i
        self.noise_variance_q_w = var_q
        self.noise_covariance_iq_w = cov_iq
        self.is_complex = is_complex

    def noise_likelihood(
        self,
    ) -> CircularComplexGaussianLikelihood | ComplexGaussianLikelihood:
        """Construct the owning Phydrax complex Gaussian noise likelihood."""
        if not self.is_complex:
            raise ValueError(
                "Complex noise likelihood requires a complex SignalDescription."
            )
        if self.noise_power_w <= 0.0:
            raise ValueError("Noise likelihood requires strictly positive noise_power_w.")
        if self.circular:
            return CircularComplexGaussianLikelihood(math.sqrt(self.noise_power_w))
        covariance = jnp.asarray([[self.noise_power_w + 0.0j]], dtype=jnp.complex128)
        pseudo = jnp.asarray(
            [
                [
                    complex(
                        self.noise_variance_i_w - self.noise_variance_q_w,
                        2.0 * self.noise_covariance_iq_w,
                    )
                ]
            ],
            dtype=jnp.complex128,
        )
        return ComplexGaussianLikelihood(covariance, pseudo)


class AbstractRFFrontEndStage(StrictModule, NonTrainableState):
    """Base contract for one physically ordered RF receiver stage."""

    @property
    @abstractmethod
    def stage_rank(self) -> RFFrontEndStageRank:
        raise NotImplementedError

    @property
    @abstractmethod
    def stage_name(self) -> str:
        raise NotImplementedError

    @property
    def is_stochastic(self) -> bool:
        return False

    @abstractmethod
    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        raise NotImplementedError


@final
class STCStage(AbstractRFFrontEndStage):
    """Sensitivity Time Control (STC) fast-time range gain attenuation."""

    mode: STCMode = eqx.field(static=True)
    reference_time_s: float = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    reference_gain_linear: float = eqx.field(static=True)
    min_gain_linear: float = eqx.field(static=True)
    gain_curve: Array | None

    def __init__(
        self,
        *,
        mode: STCMode = "power-law",
        reference_time_s: float = 1.0e-6,
        exponent: float = 2.0,
        reference_gain_linear: float = 1.0,
        min_gain_linear: float = 1.0e-4,
        gain_curve: ArrayLike | None = None,
    ) -> None:
        resolved_mode = parse(mode, STCMode, "mode")
        ref_t = positive_finite_float(reference_time_s, "reference_time_s")
        exp = _nonnegative_finite_float(exponent, "exponent")
        ref_g = positive_finite_float(reference_gain_linear, "reference_gain_linear")
        min_g = _nonnegative_finite_float(min_gain_linear, "min_gain_linear")
        if min_g > ref_g:
            raise ValueError("min_gain_linear must not exceed reference_gain_linear.")
        curve_array: Array | None = None
        if resolved_mode == "explicit":
            if gain_curve is None:
                raise ValueError("gain_curve is required when mode='explicit'.")
            raw = np.asarray(gain_curve, dtype=np.float64)
            if raw.ndim != 1 or raw.size == 0 or not np.all(np.isfinite(raw)):
                raise ValueError("gain_curve must be a finite nonempty 1D array.")
            if np.any(raw < 0.0):
                raise ValueError("gain_curve entries must be nonnegative.")
            curve_array = jnp.asarray(raw, dtype=jnp.float64)
        elif gain_curve is not None:
            raise ValueError("gain_curve is only accepted when mode='explicit'.")
        self.mode = resolved_mode
        self.reference_time_s = ref_t
        self.exponent = exp
        self.reference_gain_linear = ref_g
        self.min_gain_linear = min_g
        self.gain_curve = curve_array

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.STC

    @property
    def stage_name(self) -> str:
        return "stc"

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        gain = self.reference_gain_linear
        scale2 = gain * gain
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=description.noise_power_w * scale2,
            enbw_hz=description.enbw_hz,
            quantization_step=description.quantization_step * gain,
            circular=description.circular,
            gain_linear=description.gain_linear * gain,
            noise_variance_i_w=description.noise_variance_i_w * scale2,
            noise_variance_q_w=description.noise_variance_q_w * scale2,
            noise_covariance_iq_w=description.noise_covariance_iq_w * scale2,
            is_complex=description.is_complex,
        )

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        real_dtype = signal.real.dtype
        length = signal.shape[-1]
        match self.mode:
            case "power-law":
                times = (
                    jnp.arange(length, dtype=real_dtype)
                    + jnp.asarray(0.5, dtype=real_dtype)
                ) / jnp.asarray(description.sample_rate_hz, dtype=real_dtype)
                ratio = times / jnp.asarray(self.reference_time_s, dtype=real_dtype)
                raw_gain = jnp.asarray(
                    self.reference_gain_linear, dtype=real_dtype
                ) * jnp.power(
                    jnp.minimum(ratio, jnp.asarray(1.0, dtype=real_dtype)),
                    jnp.asarray(self.exponent, dtype=real_dtype),
                )
                gain = jnp.maximum(
                    raw_gain, jnp.asarray(self.min_gain_linear, dtype=real_dtype)
                )
            case "explicit":
                if self.gain_curve is None or self.gain_curve.shape[0] != length:
                    raise ValueError(
                        "Explicit STC gain_curve length must match the trailing sample axis."
                    )
                gain = self.gain_curve.astype(real_dtype)
            case _:
                assert_never(self.mode)
        shape = (1,) * (signal.ndim - 1) + (length,)
        return signal * gain.reshape(shape).astype(
            signal.dtype
        ), self.propagate_description(description)


@final
class ThermalNoiseStage(AbstractRFFrontEndStage):
    """Additive receiver thermal noise ``k_B T F B`` via Phydrax Gaussian likelihood."""

    temperature_k: float = eqx.field(static=True)
    noise_figure_db: float = eqx.field(static=True)
    bandwidth_hz: float | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        temperature_k: float = 290.0,
        noise_figure_db: float = 0.0,
        bandwidth_hz: float | None = None,
    ) -> None:
        self.temperature_k = positive_finite_float(temperature_k, "temperature_k")
        self.noise_figure_db = _nonnegative_finite_float(
            noise_figure_db, "noise_figure_db"
        )
        self.bandwidth_hz = (
            None
            if bandwidth_hz is None
            else positive_finite_float(bandwidth_hz, "bandwidth_hz")
        )

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.THERMAL_NOISE

    @property
    def stage_name(self) -> str:
        return "thermal-noise"

    @property
    def is_stochastic(self) -> bool:
        return True

    def added_noise_power_w(self, description: SignalDescription, /) -> float:
        bw = description.enbw_hz if self.bandwidth_hz is None else self.bandwidth_hz
        noise_factor = 10.0 ** (self.noise_figure_db / 10.0)
        return BOLTZMANN_CONSTANT_J_PER_K * self.temperature_k * noise_factor * bw

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        added = self.added_noise_power_w(description)
        if description.is_complex:
            var_i = description.noise_variance_i_w + 0.5 * added
            var_q = description.noise_variance_q_w + 0.5 * added
        else:
            var_i = description.noise_variance_i_w + added
            var_q = description.noise_variance_q_w
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=var_i + var_q,
            enbw_hz=description.enbw_hz,
            quantization_step=description.quantization_step,
            circular=description.circular,
            gain_linear=description.gain_linear,
            noise_variance_i_w=var_i,
            noise_variance_q_w=var_q,
            noise_covariance_iq_w=description.noise_covariance_iq_w,
            is_complex=description.is_complex,
        )

    def noise_likelihood(
        self, description: SignalDescription, /
    ) -> CircularComplexGaussianLikelihood:
        """Return the owning ``CircularComplexGaussianLikelihood`` for this stage."""
        return CircularComplexGaussianLikelihood(
            math.sqrt(self.added_noise_power_w(description))
        )

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        prng = _require_key(key, "ThermalNoiseStage")
        added = self.added_noise_power_w(description)
        sigma = math.sqrt(added)
        if jnp.issubdtype(signal.dtype, jnp.complexfloating):
            real_dtype = signal.real.dtype
            real_key, imag_key = jr.split(prng)
            axis_std = jnp.asarray(sigma / math.sqrt(2.0), dtype=real_dtype)
            noise = jax.lax.complex(
                axis_std * jr.normal(real_key, shape=signal.shape, dtype=real_dtype),
                axis_std * jr.normal(imag_key, shape=signal.shape, dtype=real_dtype),
            )
            noisy = signal + noise.astype(signal.dtype)
        else:
            real_dtype = signal.dtype
            noise = jnp.asarray(sigma, dtype=real_dtype) * jr.normal(
                prng, shape=signal.shape, dtype=real_dtype
            )
            noisy = signal + noise
        return noisy, self.propagate_description(description)


@final
class OscillatorPhaseNoiseStage(AbstractRFFrontEndStage):
    """Deterministic polynomial drift plus Wiener or Leeson PLL stochastic phase noise."""

    polynomial_coefficients: tuple[float, ...] = eqx.field(static=True)
    model: PhaseNoiseModel = eqx.field(static=True)
    linewidth_hz: float = eqx.field(static=True)
    noise_floor_rad2_per_hz: float = eqx.field(static=True)
    corner_frequency_hz: float = eqx.field(static=True)
    loop_bandwidth_hz: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        polynomial_coefficients: Sequence[float] = (),
        model: PhaseNoiseModel = "none",
        linewidth_hz: float = 0.0,
        noise_floor_rad2_per_hz: float = 0.0,
        corner_frequency_hz: float = 1.0e3,
        loop_bandwidth_hz: float = 1.0e5,
    ) -> None:
        coeffs = tuple(
            finite_real_scalar(c, "polynomial_coefficients")
            for c in polynomial_coefficients
        )
        resolved_model = parse(model, PhaseNoiseModel, "model")
        linewidth = _nonnegative_finite_float(linewidth_hz, "linewidth_hz")
        floor = _nonnegative_finite_float(
            noise_floor_rad2_per_hz, "noise_floor_rad2_per_hz"
        )
        corner = positive_finite_float(corner_frequency_hz, "corner_frequency_hz")
        loop_bw = positive_finite_float(loop_bandwidth_hz, "loop_bandwidth_hz")
        self.polynomial_coefficients = coeffs
        self.model = resolved_model
        self.linewidth_hz = linewidth
        self.noise_floor_rad2_per_hz = floor
        self.corner_frequency_hz = corner
        self.loop_bandwidth_hz = loop_bw

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.OSCILLATOR_PHASE_NOISE

    @property
    def stage_name(self) -> str:
        return "oscillator-phase-noise"

    @property
    def is_stochastic(self) -> bool:
        return self.model != "none"

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        return description

    def _stochastic_phase(
        self,
        shape: tuple[int, ...],
        sample_rate_hz: float,
        real_dtype: jnp.dtype,
        key: PRNGKey | None,
        /,
    ) -> Array:
        length = shape[-1]
        match self.model:
            case "none":
                return jnp.zeros(shape, dtype=real_dtype)
            case "wiener":
                prng = _require_key(key, "OscillatorPhaseNoiseStage")
                step_std = math.sqrt(2.0 * math.pi * self.linewidth_hz / sample_rate_hz)
                increments = jnp.asarray(step_std, dtype=real_dtype) * jr.normal(
                    prng, shape=shape, dtype=real_dtype
                )
                return jnp.cumsum(increments, axis=-1)
            case "leeson":
                prng = _require_key(key, "OscillatorPhaseNoiseStage")
                freqs = jnp.fft.rfftfreq(length, d=1.0 / sample_rate_hz).astype(
                    real_dtype
                )
                df = jnp.asarray(sample_rate_hz / float(length), dtype=real_dtype)
                f_eff = jnp.maximum(jnp.abs(freqs), df)
                corner = jnp.asarray(self.corner_frequency_hz, dtype=real_dtype)
                loop_bw = jnp.asarray(self.loop_bandwidth_hz, dtype=real_dtype)
                floor = jnp.asarray(self.noise_floor_rad2_per_hz, dtype=real_dtype)
                one = jnp.asarray(1.0, dtype=real_dtype)
                psd = (
                    floor * (one + (corner / f_eff) ** 2) / (one + (f_eff / loop_bw) ** 2)
                )
                psd = psd.at[0].set(jnp.asarray(0.0, dtype=real_dtype))
                white = jr.normal(prng, shape=shape, dtype=real_dtype)
                spec = jnp.fft.rfft(white, axis=-1)
                scale = jnp.sqrt(psd * jnp.asarray(sample_rate_hz, dtype=real_dtype))
                bshape = (1,) * (len(shape) - 1) + (scale.shape[0],)
                return jnp.fft.irfft(
                    spec * scale.reshape(bshape).astype(spec.dtype),
                    n=length,
                    axis=-1,
                ).astype(real_dtype)
            case _:
                assert_never(self.model)

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        real_dtype = signal.real.dtype
        length = signal.shape[-1]
        times = jnp.arange(length, dtype=real_dtype) / jnp.asarray(
            description.sample_rate_hz, dtype=real_dtype
        )
        phase_det = jnp.zeros((length,), dtype=real_dtype)
        for power, coeff in enumerate(self.polynomial_coefficients):
            phase_det = phase_det + jnp.asarray(coeff, dtype=real_dtype) * (times**power)
        phase_stoch = self._stochastic_phase(
            signal.shape, description.sample_rate_hz, real_dtype, key
        )
        bshape = (1,) * (signal.ndim - 1) + (length,)
        total_phase = phase_stoch + phase_det.reshape(bshape)
        phasor = jax.lax.complex(jnp.cos(total_phase), jnp.sin(total_phase))
        if jnp.issubdtype(signal.dtype, jnp.complexfloating):
            return (signal * phasor.astype(signal.dtype)), description
        modulated = jnp.real(analytic_signal(signal, axis=-1) * phasor)
        return modulated.astype(real_dtype), description


@final
class AnalogFilterStage(AbstractRFFrontEndStage):
    """Anti-aliasing / channel-select IIR analog filter with exact ENBW accounting."""

    kind: AnalogFilterKind = eqx.field(static=True)
    order: int = eqx.field(static=True)
    cutoff_hz: float | tuple[float, float] = eqx.field(static=True)
    sample_rate_hz: float = eqx.field(static=True)
    btype: AnalogFilterBand = eqx.field(static=True)
    ripple_db: float = eqx.field(static=True)
    attenuation_db: float = eqx.field(static=True)
    noise_power_ratio: float = eqx.field(static=True)
    passband_gain_linear: float = eqx.field(static=True)
    two_sided_enbw_hz: float = eqx.field(static=True)
    sos_plan: SOSFilterPlan = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: AnalogFilterKind = "butterworth",
        order: int = 4,
        cutoff_hz: float | tuple[float, float],
        sample_rate_hz: float,
        btype: AnalogFilterBand = "lowpass",
        ripple_db: float = 1.0,
        attenuation_db: float = 40.0,
    ) -> None:
        resolved_kind = parse(kind, AnalogFilterKind, "kind")
        resolved_btype = parse(btype, AnalogFilterBand, "btype")
        order_ = positive_integer(order, "order")
        fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
        ripple = positive_finite_float(ripple_db, "ripple_db")
        atten = positive_finite_float(attenuation_db, "attenuation_db")
        nyquist = 0.5 * fs
        if isinstance(cutoff_hz, tuple):
            if len(cutoff_hz) != 2:
                raise ValueError("cutoff_hz tuple must contain (low_hz, high_hz).")
            low = positive_finite_float(cutoff_hz[0], "cutoff_hz[0]")
            high = positive_finite_float(cutoff_hz[1], "cutoff_hz[1]")
            if not (0.0 < low < high < nyquist):
                raise ValueError(
                    "Band cutoff frequencies must satisfy 0 < low < high < sample_rate_hz / 2."
                )
            resolved_cutoff: float | tuple[float, float] = (low, high)
            normalized: float | tuple[float, float] = (low / nyquist, high / nyquist)
        else:
            cut = positive_finite_float(cutoff_hz, "cutoff_hz")
            if cut >= nyquist:
                raise ValueError(
                    "cutoff_hz must be strictly less than sample_rate_hz / 2."
                )
            resolved_cutoff = cut
            normalized = cut / nyquist
        match resolved_kind:
            case "butterworth" | "chebyshev1" | "chebyshev2" | "elliptic":
                plan = design_iir_sos(
                    resolved_kind,
                    order_,
                    normalized,
                    btype=resolved_btype,
                    ripple_db=ripple,
                    attenuation_db=atten,
                )
            case "bessel":
                sections = scipy_signal.bessel(
                    order_, normalized, btype=resolved_btype, norm="phase", output="sos"
                )
                plan = SOSFilterPlan(sections)
            case _:
                assert_never(resolved_kind)
        noise_ratio, peak_gain, two_sided_enbw = _filter_noise_metrics(
            np.asarray(plan.sections, dtype=np.float64), fs
        )
        self.kind = resolved_kind
        self.order = order_
        self.cutoff_hz = resolved_cutoff
        self.sample_rate_hz = fs
        self.btype = resolved_btype
        self.ripple_db = ripple
        self.attenuation_db = atten
        self.noise_power_ratio = noise_ratio
        self.passband_gain_linear = math.sqrt(peak_gain)
        self.two_sided_enbw_hz = two_sided_enbw
        self.sos_plan = plan

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.ANALOG_FILTER

    @property
    def stage_name(self) -> str:
        return "analog-filter"

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        if not math.isclose(
            description.sample_rate_hz, self.sample_rate_hz, rel_tol=1.0e-9, abs_tol=0.0
        ):
            raise ValueError(
                "AnalogFilterStage sample_rate_hz does not match SignalDescription."
            )
        new_enbw = (
            self.two_sided_enbw_hz
            if description.is_complex
            else 0.5 * self.two_sided_enbw_hz
        )
        ratio = self.noise_power_ratio
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=description.noise_power_w * ratio,
            enbw_hz=min(description.enbw_hz, new_enbw),
            quantization_step=description.quantization_step * self.passband_gain_linear,
            circular=description.circular,
            gain_linear=description.gain_linear * self.passband_gain_linear,
            noise_variance_i_w=description.noise_variance_i_w * ratio,
            noise_variance_q_w=description.noise_variance_q_w * ratio,
            noise_covariance_iq_w=description.noise_covariance_iq_w * ratio,
            is_complex=description.is_complex,
        )

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        updated = self.propagate_description(description)
        time_first = jnp.moveaxis(signal, -1, 0)
        if jnp.issubdtype(time_first.dtype, jnp.complexfloating):
            real_dtype = time_first.real.dtype
            re_f = self.sos_plan.apply(
                jnp.real(time_first).astype(jnp.float64)
            ).values.astype(real_dtype)
            im_f = self.sos_plan.apply(
                jnp.imag(time_first).astype(jnp.float64)
            ).values.astype(real_dtype)
            filtered = jax.lax.complex(re_f, im_f)
        else:
            filtered = self.sos_plan.apply(time_first.astype(jnp.float64)).values.astype(
                time_first.dtype
            )
        return jnp.moveaxis(filtered, 0, -1), updated


@final
class AmplifierNonlinearityStage(AbstractRFFrontEndStage):
    """RF amplifier stage supporting linear, Rapp, Saleh, and memory-polynomial models."""

    model: AmplifierModelKind = eqx.field(static=True)
    gain_linear: float = eqx.field(static=True)
    saturation_amplitude: float = eqx.field(static=True)
    smoothness: float = eqx.field(static=True)
    saleh_alpha_a: float = eqx.field(static=True)
    saleh_beta_a: float = eqx.field(static=True)
    saleh_alpha_phi: float = eqx.field(static=True)
    saleh_beta_phi: float = eqx.field(static=True)
    memory_coefficients: Array | None

    def __init__(
        self,
        *,
        model: AmplifierModelKind = "linear",
        gain_linear: float = 1.0,
        saturation_amplitude: float = 1.0,
        smoothness: float = 2.0,
        saleh_alpha_a: float = 2.0,
        saleh_beta_a: float = 1.0,
        saleh_alpha_phi: float = 4.0,
        saleh_beta_phi: float = 9.0,
        memory_coefficients: ArrayLike | None = None,
    ) -> None:
        resolved_model = parse(model, AmplifierModelKind, "model")
        gain = positive_finite_float(gain_linear, "gain_linear")
        a_sat = positive_finite_float(saturation_amplitude, "saturation_amplitude")
        p = positive_finite_float(smoothness, "smoothness")
        alpha_a = positive_finite_float(saleh_alpha_a, "saleh_alpha_a")
        beta_a = _nonnegative_finite_float(saleh_beta_a, "saleh_beta_a")
        alpha_phi = finite_real_scalar(saleh_alpha_phi, "saleh_alpha_phi")
        beta_phi = _nonnegative_finite_float(saleh_beta_phi, "saleh_beta_phi")
        coeffs: Array | None = None
        if resolved_model == "memory-polynomial":
            if memory_coefficients is None:
                raise ValueError(
                    "memory_coefficients is required when model='memory-polynomial'."
                )
            arr = jnp.asarray(memory_coefficients)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(
                    "memory_coefficients must have nonempty shape (memory_depth, num_orders)."
                )
            if not jnp.issubdtype(arr.dtype, jnp.inexact):
                arr = arr.astype(jnp.float64)
            coeffs = arr
        elif memory_coefficients is not None:
            raise ValueError(
                "memory_coefficients is only accepted when model='memory-polynomial'."
            )
        self.model = resolved_model
        self.gain_linear = gain
        self.saturation_amplitude = a_sat
        self.smoothness = p
        self.saleh_alpha_a = alpha_a
        self.saleh_beta_a = beta_a
        self.saleh_alpha_phi = alpha_phi
        self.saleh_beta_phi = beta_phi
        self.memory_coefficients = coeffs

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.AMPLIFIER_NONLINEARITY

    @property
    def stage_name(self) -> str:
        return "amplifier-nonlinearity"

    def _small_signal_gain(self) -> float:
        match self.model:
            case "linear" | "rapp":
                return self.gain_linear
            case "saleh":
                return self.gain_linear * self.saleh_alpha_a
            case "memory-polynomial":
                if self.memory_coefficients is None:
                    return self.gain_linear
                linear_sum = complex(np.sum(np.asarray(self.memory_coefficients[:, 0])))
                mag = abs(linear_sum)
                return self.gain_linear * (mag if mag > 0.0 else 1.0)
            case _:
                assert_never(self.model)

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        g = self._small_signal_gain()
        g2 = g * g
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=description.noise_power_w * g2,
            enbw_hz=description.enbw_hz,
            quantization_step=description.quantization_step * g,
            circular=description.circular,
            gain_linear=description.gain_linear * g,
            noise_variance_i_w=description.noise_variance_i_w * g2,
            noise_variance_q_w=description.noise_variance_q_w * g2,
            noise_covariance_iq_w=description.noise_covariance_iq_w * g2,
            is_complex=description.is_complex,
        )

    def _apply_memory_polynomial(self, scaled: Array, /) -> Array:
        coeffs = self.memory_coefficients
        if coeffs is None:
            return scaled
        depth, num_orders = coeffs.shape
        length = scaled.shape[-1]
        dtype = jnp.result_type(scaled.dtype, coeffs.dtype)
        x = scaled.astype(dtype)
        c = coeffs.astype(dtype)
        real_dtype = x.real.dtype
        pad_width = ((0, 0),) * (x.ndim - 1) + ((depth - 1, 0),)
        padded = jnp.pad(x, pad_width)
        output = jnp.zeros_like(x)
        for tap in range(depth):
            start = depth - 1 - tap
            delayed = padded[..., start : start + length]
            env_sq = jnp.real(delayed * jnp.conj(delayed)).astype(real_dtype)
            power = jnp.ones_like(env_sq)
            for order_idx in range(num_orders):
                output = output + c[tap, order_idx] * delayed * power.astype(dtype)
                if order_idx + 1 < num_orders:
                    power = power * env_sq
        return output

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        real_dtype = signal.real.dtype
        scaled = (
            jnp.asarray(self.gain_linear, dtype=real_dtype).astype(signal.dtype) * signal
        )
        one = jnp.asarray(1.0, dtype=real_dtype)
        match self.model:
            case "linear":
                out = scaled
            case "rapp":
                amp_sq = jnp.real(scaled * jnp.conj(scaled)).astype(real_dtype)
                a_sat_sq = jnp.asarray(
                    self.saturation_amplitude * self.saturation_amplitude,
                    dtype=real_dtype,
                )
                p = jnp.asarray(self.smoothness, dtype=real_dtype)
                denom = jnp.power(one + jnp.power(amp_sq / a_sat_sq, p), one / (2.0 * p))
                out = scaled / denom.astype(scaled.dtype)
            case "saleh":
                amp_sq = jnp.real(scaled * jnp.conj(scaled)).astype(real_dtype)
                alpha_a = jnp.asarray(self.saleh_alpha_a, dtype=real_dtype)
                beta_a = jnp.asarray(self.saleh_beta_a, dtype=real_dtype)
                alpha_phi = jnp.asarray(self.saleh_alpha_phi, dtype=real_dtype)
                beta_phi = jnp.asarray(self.saleh_beta_phi, dtype=real_dtype)
                gain_factor = alpha_a / (one + beta_a * amp_sq)
                phase_shift = (alpha_phi * amp_sq) / (one + beta_phi * amp_sq)
                if jnp.issubdtype(scaled.dtype, jnp.complexfloating):
                    phasor = jax.lax.complex(jnp.cos(phase_shift), jnp.sin(phase_shift))
                    out = (
                        scaled
                        * gain_factor.astype(scaled.dtype)
                        * phasor.astype(scaled.dtype)
                    )
                else:
                    out = scaled * gain_factor
            case "memory-polynomial":
                out = self._apply_memory_polynomial(scaled)
            case _:
                assert_never(self.model)
        return out, self.propagate_description(description)


@final
class IQImbalanceStage(AbstractRFFrontEndStage):
    """Quadrature gain and phase imbalance ``I' = g_I I, Q' = g_Q (sin ε I + cos ε Q)``."""

    gain_i: float = eqx.field(static=True)
    gain_q: float = eqx.field(static=True)
    phase_error_rad: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        gain_i: float = 1.0,
        gain_q: float = 1.0,
        phase_error_rad: float = 0.0,
    ) -> None:
        self.gain_i = positive_finite_float(gain_i, "gain_i")
        self.gain_q = positive_finite_float(gain_q, "gain_q")
        self.phase_error_rad = finite_real_scalar(phase_error_rad, "phase_error_rad")

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.IQ_IMBALANCE

    @property
    def stage_name(self) -> str:
        return "iq-imbalance"

    @property
    def image_rejection_ratio_linear(self) -> float:
        """Exact linear image-rejection ratio ``|alpha|^2 / |beta|^2``."""
        gi = self.gain_i
        gq = self.gain_q
        cos_e = math.cos(self.phase_error_rad)
        num = gi * gi + gq * gq + 2.0 * gi * gq * cos_e
        den = gi * gi + gq * gq - 2.0 * gi * gq * cos_e
        if den <= 0.0:
            return math.inf
        return num / den

    @property
    def image_rejection_ratio_db(self) -> float:
        """Exact image-rejection ratio in decibels."""
        ratio = self.image_rejection_ratio_linear
        return math.inf if not math.isfinite(ratio) else 10.0 * math.log10(ratio)

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        if not description.is_complex:
            raise ValueError("IQImbalanceStage requires a complex SignalDescription.")
        gi = self.gain_i
        gq = self.gain_q
        sin_e = math.sin(self.phase_error_rad)
        cos_e = math.cos(self.phase_error_rad)
        vi = description.noise_variance_i_w
        vq = description.noise_variance_q_w
        c = description.noise_covariance_iq_w
        new_vi = gi * gi * vi
        new_vq = (
            gq * gq * (sin_e * sin_e * vi + 2.0 * sin_e * cos_e * c + cos_e * cos_e * vq)
        )
        new_c = gi * gq * (sin_e * vi + cos_e * c)
        is_balanced = (
            math.isclose(gi, gq, rel_tol=1.0e-12, abs_tol=1.0e-15)
            and abs(sin_e) <= 1.0e-15
        )
        avg_gain = math.sqrt(0.5 * (gi * gi + gq * gq))
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=new_vi + new_vq,
            enbw_hz=description.enbw_hz,
            quantization_step=description.quantization_step * avg_gain,
            circular=description.circular and is_balanced,
            gain_linear=description.gain_linear * avg_gain,
            noise_variance_i_w=new_vi,
            noise_variance_q_w=new_vq,
            noise_covariance_iq_w=new_c,
            is_complex=True,
        )

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        if not jnp.issubdtype(signal.dtype, jnp.complexfloating):
            raise TypeError("IQImbalanceStage requires a complex signal.")
        real_dtype = signal.real.dtype
        in_phase = jnp.real(signal)
        quadrature = jnp.imag(signal)
        gi = jnp.asarray(self.gain_i, dtype=real_dtype)
        gq = jnp.asarray(self.gain_q, dtype=real_dtype)
        sin_e = jnp.asarray(math.sin(self.phase_error_rad), dtype=real_dtype)
        cos_e = jnp.asarray(math.cos(self.phase_error_rad), dtype=real_dtype)
        out_i = gi * in_phase
        out_q = gq * (sin_e * in_phase + cos_e * quadrature)
        return jax.lax.complex(out_i, out_q), self.propagate_description(description)


@final
class DCOffsetStage(AbstractRFFrontEndStage):
    """Deterministic complex or real receiver DC offset injection."""

    offset_i: float = eqx.field(static=True)
    offset_q: float = eqx.field(static=True)

    def __init__(self, *, offset_i: float = 0.0, offset_q: float = 0.0) -> None:
        self.offset_i = finite_real_scalar(offset_i, "offset_i")
        self.offset_q = finite_real_scalar(offset_q, "offset_q")

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.DC_OFFSET

    @property
    def stage_name(self) -> str:
        return "dc-offset"

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        return description

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        if jnp.issubdtype(signal.dtype, jnp.complexfloating):
            offset = jnp.asarray(
                complex(self.offset_i, self.offset_q), dtype=signal.dtype
            )
            return signal + offset, description
        offset_real = jnp.asarray(self.offset_i, dtype=signal.dtype)
        return signal + offset_real, description


@final
class ADCQuantizerStage(AbstractRFFrontEndStage):
    """2–24 bit mid-tread two's-complement ADC quantizer with rail clipping and STE."""

    bits: int = eqx.field(static=True)
    full_scale: float = eqx.field(static=True)
    straight_through: bool = eqx.field(static=True)
    quantization_step: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        bits: int = 12,
        full_scale: float = 1.0,
        straight_through: bool = False,
    ) -> None:
        bit_count = positive_integer(bits, "bits")
        if not 2 <= bit_count <= 24:
            raise ValueError("ADC bits must lie in [2, 24].")
        fs = positive_finite_float(full_scale, "full_scale")
        if not isinstance(straight_through, bool):
            raise TypeError("straight_through must be a bool.")
        self.bits = bit_count
        self.full_scale = fs
        self.straight_through = straight_through
        self.quantization_step = (2.0 * fs) / float(1 << bit_count)

    @property
    def stage_rank(self) -> RFFrontEndStageRank:
        return RFFrontEndStageRank.ADC_QUANTIZER

    @property
    def stage_name(self) -> str:
        return "adc-quantizer"

    def quantization_noise_power_w(self, *, is_complex: bool = True) -> float:
        """Return analytical uniform quantization noise power (``Δ²/6`` or ``Δ²/12``)."""
        step2 = self.quantization_step * self.quantization_step
        return step2 / 6.0 if is_complex else step2 / 12.0

    def propagate_description(
        self, description: SignalDescription, /
    ) -> SignalDescription:
        q_axis = (self.quantization_step * self.quantization_step) / 12.0
        var_i = description.noise_variance_i_w + q_axis
        var_q = description.noise_variance_q_w + (
            q_axis if description.is_complex else 0.0
        )
        return SignalDescription(
            sample_rate_hz=description.sample_rate_hz,
            noise_power_w=var_i + var_q,
            enbw_hz=description.enbw_hz,
            quantization_step=self.quantization_step,
            circular=description.circular,
            gain_linear=description.gain_linear,
            noise_variance_i_w=var_i,
            noise_variance_q_w=var_q,
            noise_covariance_iq_w=description.noise_covariance_iq_w,
            is_complex=description.is_complex,
        )

    def _quantize_real(self, values: Array, /) -> tuple[Array, Array]:
        dtype = values.dtype
        half_codes = float(1 << (self.bits - 1))
        step = jnp.asarray(self.quantization_step, dtype=dtype)
        low_code = jnp.asarray(-half_codes, dtype=dtype)
        high_code = jnp.asarray(half_codes - 1.0, dtype=dtype)
        low_rail = low_code * step
        high_rail = high_code * step
        clipped_mask = (values < low_rail) | (values > high_rail)
        clipped = jnp.clip(values, low_rail, high_rail)
        quantized_codes = jnp.clip(jnp.round(clipped / step), low_code, high_code)
        quantized = quantized_codes * step
        if self.straight_through:
            quantized = clipped + jax.lax.stop_gradient(quantized - clipped)
        return quantized, clipped_mask

    def apply(
        self,
        signal: Array,
        description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Array, SignalDescription]:
        del key
        if jnp.issubdtype(signal.dtype, jnp.complexfloating):
            qi, _ = self._quantize_real(jnp.real(signal))
            qq, _ = self._quantize_real(jnp.imag(signal))
            out = jax.lax.complex(qi, qq)
        else:
            out, _ = self._quantize_real(signal)
        return out, self.propagate_description(description)

    def apply_with_clipping(
        self, signal: Array, description: SignalDescription, /
    ) -> tuple[Array, SignalDescription, Array]:
        """Quantize ``signal`` and return ``(quantized, description, clipped_fraction)``."""
        real_dtype = signal.real.dtype
        if jnp.issubdtype(signal.dtype, jnp.complexfloating):
            qi, ci = self._quantize_real(jnp.real(signal))
            qq, cq = self._quantize_real(jnp.imag(signal))
            out = jax.lax.complex(qi, qq)
            clipped_fraction = jnp.mean((ci | cq).astype(real_dtype))
        else:
            out, clipped = self._quantize_real(signal)
            clipped_fraction = jnp.mean(clipped.astype(real_dtype))
        return out, self.propagate_description(description), clipped_fraction


@final
class RFFrontEndResult(StrictModule, NonTrainableState):
    """Output signal, analytical noise description, and clipping evidence."""

    __strict_contract__ = True

    signal: Array
    clipped_fraction: Array
    finite: Bool[Scalar]
    description: SignalDescription = eqx.field(static=True)
    stage_descriptions: tuple[SignalDescription, ...] = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)


def _stage_fingerprint_payload(stage: AbstractRFFrontEndStage, /) -> dict[str, object]:
    payload: dict[str, object] = {
        "name": stage.stage_name,
        "rank": int(stage.stage_rank),
    }
    if isinstance(stage, STCStage):
        payload["mode"] = stage.mode
        payload["reference_time_s"] = stage.reference_time_s
        payload["exponent"] = stage.exponent
        payload["reference_gain_linear"] = stage.reference_gain_linear
        payload["min_gain_linear"] = stage.min_gain_linear
        if stage.gain_curve is not None:
            payload["gain_curve"] = array_tree_fingerprint(stage.gain_curve)
    elif isinstance(stage, ThermalNoiseStage):
        payload["temperature_k"] = stage.temperature_k
        payload["noise_figure_db"] = stage.noise_figure_db
        payload["bandwidth_hz"] = stage.bandwidth_hz
    elif isinstance(stage, OscillatorPhaseNoiseStage):
        payload["polynomial_coefficients"] = list(stage.polynomial_coefficients)
        payload["model"] = stage.model
        payload["linewidth_hz"] = stage.linewidth_hz
        payload["noise_floor_rad2_per_hz"] = stage.noise_floor_rad2_per_hz
        payload["corner_frequency_hz"] = stage.corner_frequency_hz
        payload["loop_bandwidth_hz"] = stage.loop_bandwidth_hz
    elif isinstance(stage, AnalogFilterStage):
        payload["sos_plan_id"] = stage.sos_plan.plan_id
        payload["sample_rate_hz"] = stage.sample_rate_hz
    elif isinstance(stage, AmplifierNonlinearityStage):
        payload["model"] = stage.model
        payload["gain_linear"] = stage.gain_linear
        payload["saturation_amplitude"] = stage.saturation_amplitude
        payload["smoothness"] = stage.smoothness
        if stage.memory_coefficients is not None:
            payload["memory_coefficients"] = array_tree_fingerprint(
                stage.memory_coefficients
            )
    elif isinstance(stage, IQImbalanceStage):
        payload["gain_i"] = stage.gain_i
        payload["gain_q"] = stage.gain_q
        payload["phase_error_rad"] = stage.phase_error_rad
    elif isinstance(stage, DCOffsetStage):
        payload["offset_i"] = stage.offset_i
        payload["offset_q"] = stage.offset_q
    elif isinstance(stage, ADCQuantizerStage):
        payload["bits"] = stage.bits
        payload["full_scale"] = stage.full_scale
        payload["straight_through"] = stage.straight_through
    return payload


@final
class RFFrontEndChainPlan(StrictModule, NonTrainableState):
    """Physically ordered RF receiver chain enforcing canonical stage precedence."""

    stages: tuple[AbstractRFFrontEndStage, ...]
    plan_id: str = eqx.field(static=True)

    def __init__(self, stages: Sequence[AbstractRFFrontEndStage], /) -> None:
        stage_tuple = tuple(stages)
        if not stage_tuple:
            raise ValueError("RFFrontEndChainPlan requires at least one stage.")
        previous_rank = 0
        for stage in stage_tuple:
            if not isinstance(stage, AbstractRFFrontEndStage):
                raise TypeError("Every stage must implement AbstractRFFrontEndStage.")
            rank = int(stage.stage_rank)
            if rank <= previous_rank:
                raise ValueError(
                    "RF front-end stages must follow strictly increasing canonical physical "
                    f"order; got {stage.stage_name!r} (rank {rank}) after rank {previous_rank}."
                )
            previous_rank = rank
        self.stages = stage_tuple
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rf-front-end-chain-plan",
                "stages": [_stage_fingerprint_payload(s) for s in stage_tuple],
            }
        )

    @checked
    def propagate_description(self, initial: SignalDescription, /) -> SignalDescription:
        """Analytically propagate ``SignalDescription`` through all stages."""
        current = initial
        for stage in self.stages:
            current = stage.propagate_description(current)
        return current

    @checked
    def apply(
        self,
        signal: ArrayLike,
        initial_description: SignalDescription,
        /,
        *,
        key: PRNGKey | None = None,
    ) -> RFFrontEndResult:
        """Apply every stage in canonical order and return full analytical evidence."""
        current_signal = _as_inexact_signal(signal)
        is_complex_sig = bool(jnp.issubdtype(current_signal.dtype, jnp.complexfloating))
        if is_complex_sig != initial_description.is_complex:
            raise TypeError(
                "Signal real/complex kind must match initial_description.is_complex."
            )
        stochastic_count = sum(1 for stage in self.stages if stage.is_stochastic)
        stage_keys: list[PRNGKey | None] = [None] * len(self.stages)
        if stochastic_count > 0:
            prng = _require_key(key, "RFFrontEndChainPlan")
            split_keys = jr.split(prng, stochastic_count)
            slot = 0
            for idx, stage in enumerate(self.stages):
                if stage.is_stochastic:
                    stage_keys[idx] = split_keys[slot]
                    slot += 1

        current_desc = initial_description
        descriptions: list[SignalDescription] = []
        clipped_fraction = jnp.asarray(0.0, dtype=current_signal.real.dtype)
        for stage, stage_key in zip(self.stages, stage_keys, strict=True):
            if isinstance(stage, ADCQuantizerStage):
                current_signal, current_desc, clipped_fraction = (
                    stage.apply_with_clipping(current_signal, current_desc)
                )
            else:
                current_signal, current_desc = stage.apply(
                    current_signal, current_desc, key=stage_key
                )
            descriptions.append(current_desc)

        return RFFrontEndResult(
            signal=current_signal,
            clipped_fraction=clipped_fraction,
            finite=jnp.all(jnp.isfinite(current_signal)),
            description=current_desc,
            stage_descriptions=tuple(descriptions),
            plan_id=self.plan_id,
        )


__all__ = [
    "ADCQuantizerStage",
    "AbstractRFFrontEndStage",
    "AmplifierModelKind",
    "AmplifierNonlinearityStage",
    "AnalogFilterBand",
    "AnalogFilterKind",
    "AnalogFilterStage",
    "BOLTZMANN_CONSTANT_J_PER_K",
    "DCOffsetStage",
    "IQImbalanceStage",
    "OscillatorPhaseNoiseStage",
    "PhaseNoiseModel",
    "RFFrontEndChainPlan",
    "RFFrontEndResult",
    "RFFrontEndStageRank",
    "STCMode",
    "STCStage",
    "SignalDescription",
    "ThermalNoiseStage",
]
