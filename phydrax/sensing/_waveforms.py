#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Open differentiable radar waveforms, pulse timelines, and coherent echo synthesis."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from .._fingerprint import canonical_fingerprint
from .._numerics._error_free import compensated_phasor
from .._strict import StrictModule
from .._trainable import NonTrainableState, ParameterOwner
from .._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..electromagnetics.propagation._field_replay import CoherentChannelPaths
from ..signal._ofdm import OFDMPlan, OFDMResourceGrid
from ..typing import (
    Bool,
    checked,
    Complex,
    Dim,
    Float64,
    Identifier,
    parse,
    PRNGKey,
    Scalar,
    Size,
)
from ._rf_frontend import SignalDescription


SPEED_OF_LIGHT_MPS: float = 299_792_458.0

type LFMSweepDirection = Literal["up", "down"]
type FMCWRampKind = Literal["up", "down", "triangle"]
type PhaseCodeFamily = Literal[
    "barker", "frank", "p1", "p2", "p3", "p4", "zadoff-chu", "custom"
]
type RadarTimelineKind = Literal["fixed-prf", "staggered-pri", "explicit"]
type RadarSynthesisDomain = Literal["fast-time", "fd-stepped", "dechirped"]
type RadarMIMOMode = Literal["none", "tdm", "ddm"]


class _ChipDim(Dim, minimum=1):
    """Number of phase-code or PMCW chips."""


class _SampleDim(Dim, minimum=1):
    """Number of lookup samples in a sampled baseband waveform."""


class _SymbolDim(Dim, minimum=1):
    """Number of OFDM radar symbols per frame."""


class _SubcarrierDim(Dim, minimum=1):
    """Number of OFDM radar subcarriers."""


class _ChannelDim(Dim, minimum=1):
    """Number of receiver channels in a synthesized radar cube."""


class _PulseDim(Dim, minimum=1):
    """Number of coherent pulses or chirps in a radar CPI."""


class _FastDim(Dim, minimum=1):
    """Number of fast-time or stepped-frequency samples per pulse."""


_BARKER_CODES: dict[int, tuple[float, ...]] = {
    2: (1.0, -1.0),
    3: (1.0, 1.0, -1.0),
    4: (1.0, 1.0, -1.0, 1.0),
    5: (1.0, 1.0, 1.0, -1.0, 1.0),
    7: (1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0),
    11: (1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0),
    13: (1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
}

# Primitive GF(2) LFSR feedback taps (1-based) producing maximal-length periods 2^m - 1.
_LFSR_PRIMITIVE_TAPS: dict[int, tuple[int, ...]] = {
    2: (2, 1),
    3: (3, 1),
    4: (4, 1),
    5: (5, 2),
    6: (6, 1),
    7: (7, 1),
    8: (8, 6, 5, 4),
    9: (9, 5),
    10: (10, 7),
    11: (11, 9),
    12: (12, 11, 8, 6),
}


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _as_real_array(values: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(values)
    if arr.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be real numeric, not bool.")
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be real-valued.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    return arr


def _as_complex_array(values: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(values)
    if arr.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be numeric, not bool.")
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        return arr
    if arr.dtype == jnp.dtype(jnp.float32):
        return arr.astype(jnp.complex64)
    return arr.astype(jnp.complex128)


def _complex_dtype_for_real(real_dtype: jnp.dtype, /) -> jnp.dtype:
    return (
        jnp.dtype(jnp.complex64)
        if real_dtype == jnp.dtype(jnp.float32)
        else jnp.dtype(jnp.complex128)
    )


def _perfect_square_root(length: int, family: str, /) -> int:
    root = math.isqrt(length)
    if root < 2 or root * root != length:
        raise ValueError(
            f"{family} phase code requires a perfect-square length M^2 with M >= 2; "
            f"got {length}."
        )
    return root


def _square_polyphase_chips(
    family: Literal["frank", "p1", "p2"], length: int, /
) -> np.ndarray:
    m = _perfect_square_root(length, family)
    p = np.arange(m, dtype=np.float64)[:, None]
    q = np.arange(m, dtype=np.float64)[None, :]
    match family:
        case "frank":
            phases = (2.0 * math.pi / float(m)) * p * q
        case "p1":
            phases = (
                -(math.pi / float(m)) * (float(m) - 1.0 - 2.0 * p) * (p * float(m) + q)
            )
        case "p2":
            if m % 2 != 0:
                raise ValueError(
                    f"p2 phase code requires an even square-root M (length = M^2); got M={m}."
                )
            phases = (
                -(math.pi / (2.0 * float(m)))
                * (2.0 * p + 1.0 - float(m))
                * (2.0 * q + 1.0 - float(m))
            )
        case _:
            assert_never(family)
    return np.exp(1.0j * phases.reshape((length,))).astype(np.complex128)


def _zadoff_chu_chips(length: int, root_index: int, /) -> np.ndarray:
    u = positive_integer(root_index, "root_index")
    if math.gcd(u, length) != 1:
        raise ValueError(
            f"Zadoff-Chu root_index ({u}) must be coprime with length ({length})."
        )
    n = np.arange(length, dtype=np.float64)
    if length % 2 == 1:
        phases = -math.pi * float(u) * n * (n + 1.0) / float(length)
    else:
        phases = -math.pi * float(u) * n * n / float(length)
    return np.exp(1.0j * phases).astype(np.complex128)


def phase_code_sequence(
    family: PhaseCodeFamily,
    length: int,
    /,
    *,
    root_index: int = 1,
) -> Array:
    """Generate unit-modulus complex phase-code chips for a closed radar code family."""
    resolved = parse(family, PhaseCodeFamily, "family")
    n = positive_integer(length, "length")
    match resolved:
        case "barker":
            if n not in _BARKER_CODES:
                valid = ", ".join(str(k) for k in sorted(_BARKER_CODES))
                raise ValueError(
                    f"Unsupported Barker length {n}; valid lengths are {valid}."
                )
            chips = np.asarray(_BARKER_CODES[n], dtype=np.complex128)
        case "frank":
            chips = _square_polyphase_chips("frank", n)
        case "p1":
            chips = _square_polyphase_chips("p1", n)
        case "p2":
            chips = _square_polyphase_chips("p2", n)
        case "p3":
            if n < 2:
                raise ValueError("p3 phase code requires length >= 2.")
            idx = np.arange(n, dtype=np.float64)
            chips = np.exp(1.0j * (math.pi / float(n)) * idx * idx).astype(np.complex128)
        case "p4":
            if n < 2:
                raise ValueError("p4 phase code requires length >= 2.")
            idx = np.arange(n, dtype=np.float64)
            chips = np.exp(1.0j * (math.pi / float(n)) * idx * (idx - float(n))).astype(
                np.complex128
            )
        case "zadoff-chu":
            if n < 2:
                raise ValueError("zadoff-chu phase code requires length >= 2.")
            chips = _zadoff_chu_chips(n, root_index)
        case "custom":
            raise ValueError(
                "phase_code_sequence does not synthesize 'custom' codes; pass explicit chips."
            )
        case _:
            assert_never(resolved)
    return jnp.asarray(chips, dtype=jnp.complex128)


def _lfsr_m_sequence(order: int, /) -> np.ndarray:
    m = positive_integer(order, "order")
    if m not in _LFSR_PRIMITIVE_TAPS:
        raise ValueError("m-sequence order must lie in [2, 12].")
    taps = _LFSR_PRIMITIVE_TAPS[m]
    length = (1 << m) - 1
    state = [1] * m
    bits = np.empty(length, dtype=np.float64)
    for idx in range(length):
        bits[idx] = 1.0 - 2.0 * float(state[-1])
        feedback = 0
        for tap in taps:
            feedback ^= state[tap - 1]
        state = [feedback, *state[:-1]]
    return bits.astype(np.complex128)


def _catmull_rom_interpolate(samples: Array, positions: Array, /) -> Array:
    """Evaluate C1-continuous 4-tap Catmull-Rom cubic interpolation at ``positions``."""
    num_samples = samples.shape[0]
    real_dtype = positions.dtype
    complex_dtype = _complex_dtype_for_real(real_dtype)
    padded = jnp.pad(samples.astype(complex_dtype), ((2, 2),))
    idx_f = jnp.floor(positions)
    s = positions - idx_f
    idx = idx_f.astype(jnp.int32)
    safe_i = jnp.clip(
        idx,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(num_samples - 1, dtype=jnp.int32),
    )
    offset = safe_i + jnp.asarray(2, dtype=jnp.int32)
    y_m1 = padded[offset - jnp.asarray(1, dtype=jnp.int32)]
    y_0 = padded[offset]
    y_1 = padded[offset + jnp.asarray(1, dtype=jnp.int32)]
    y_2 = padded[offset + jnp.asarray(2, dtype=jnp.int32)]

    s2 = s * s
    s3 = s2 * s
    half = jnp.asarray(0.5, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    one_half = jnp.asarray(1.5, dtype=real_dtype)
    two = jnp.asarray(2.0, dtype=real_dtype)
    two_half = jnp.asarray(2.5, dtype=real_dtype)

    w_m1 = (-half * s + s2 - half * s3).astype(complex_dtype)
    w_0 = (one - two_half * s2 + one_half * s3).astype(complex_dtype)
    w_1 = (half * s + two * s2 - one_half * s3).astype(complex_dtype)
    w_2 = (-half * s2 + half * s3).astype(complex_dtype)
    return w_m1 * y_m1 + w_0 * y_0 + w_1 * y_1 + w_2 * y_2


class AbstractRadarWaveform(StrictModule):
    """Open composable contract for differentiable complex baseband radar waveforms.

    Stays neutral (not ``NonTrainableState``) so subclasses such as
    :class:`PhaseCodeWaveform`, :class:`SampledWaveform`, :class:`OFDMRadarWaveform`,
    and :class:`PMCWWaveform` can inherit :class:`ParameterOwner` for end-to-end
    waveform co-design.
    """

    @property
    @abstractmethod
    def carrier_frequency_hz(self) -> float:
        raise NotImplementedError

    @property
    @abstractmethod
    def bandwidth_hz(self) -> float:
        raise NotImplementedError

    @property
    @abstractmethod
    def duration_s(self) -> float:
        raise NotImplementedError

    @property
    @abstractmethod
    def waveform_id(self) -> str:
        raise NotImplementedError

    @property
    def wavelength_m(self) -> float:
        """Free-space carrier wavelength ``c / f_c`` in meters."""
        return SPEED_OF_LIGHT_MPS / self.carrier_frequency_hz

    @abstractmethod
    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate complex baseband envelope ``s(t)`` at arbitrary real ``times_s``."""
        raise NotImplementedError

    def sample_uniform(
        self,
        sample_rate_hz: float,
        /,
        *,
        num_samples: int | None = None,
        start_time_s: float = 0.0,
        dtype: jnp.dtype = jnp.dtype(jnp.complex128),
    ) -> Array:
        """Sample the baseband envelope uniformly at ``start_time_s + n / sample_rate_hz``."""
        fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
        t0 = finite_real_scalar(start_time_s, "start_time_s")
        resolved_dtype = jnp.dtype(dtype)
        if not jnp.issubdtype(resolved_dtype, jnp.complexfloating):
            raise TypeError("sample_uniform requires a complex floating dtype.")
        real_dtype = (
            jnp.dtype(jnp.float32)
            if resolved_dtype == jnp.dtype(jnp.complex64)
            else jnp.dtype(jnp.float64)
        )
        count = (
            max(1, int(round(self.duration_s * fs)))
            if num_samples is None
            else positive_integer(num_samples, "num_samples")
        )
        times = jnp.asarray(t0, dtype=real_dtype) + jnp.arange(
            count, dtype=real_dtype
        ) / jnp.asarray(fs, dtype=real_dtype)
        return self.sample_envelope(times).astype(resolved_dtype)

    def tx_multiplexing_weights(
        self,
        pulse_indices: Array,
        num_tx: int,
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.complex128),
    ) -> Array:
        """Return TX multiplexing weight matrix of shape ``(num_tx, num_pulses)``."""
        n_tx = positive_integer(num_tx, "num_tx")
        return jnp.ones((n_tx, pulse_indices.shape[0]), dtype=dtype)


@final
class LFMWaveform(AbstractRadarWaveform, NonTrainableState):
    """Linear frequency-modulated (chirp) baseband radar waveform."""

    _carrier_frequency_hz: float = eqx.field(static=True)
    _bandwidth_hz: float = eqx.field(static=True)
    _duration_s: float = eqx.field(static=True)
    direction: LFMSweepDirection = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    initial_phase_rad: float = eqx.field(static=True)
    _waveform_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        carrier_frequency_hz: float,
        bandwidth_hz: float,
        duration_s: float,
        direction: LFMSweepDirection = "up",
        amplitude: float = 1.0,
        initial_phase_rad: float = 0.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        bw = positive_finite_float(bandwidth_hz, "bandwidth_hz")
        dur = positive_finite_float(duration_s, "duration_s")
        resolved_dir = parse(direction, LFMSweepDirection, "direction")
        amp = positive_finite_float(amplitude, "amplitude")
        phi0 = finite_real_scalar(initial_phase_rad, "initial_phase_rad")
        self._carrier_frequency_hz = fc
        self._bandwidth_hz = bw
        self._duration_s = dur
        self.direction = resolved_dir
        self.amplitude = amp
        self.initial_phase_rad = phi0
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "lfm-waveform",
                "carrier_frequency_hz": fc,
                "bandwidth_hz": bw,
                "duration_s": dur,
                "direction": resolved_dir,
                "amplitude": amp,
                "initial_phase_rad": phi0,
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return self._bandwidth_hz

    @property
    def duration_s(self) -> float:
        return self._duration_s

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    @property
    def chirp_slope_hz_per_s(self) -> float:
        """Signed linear frequency sweep rate ``S = ±B / T`` in Hz/s."""
        slope = self._bandwidth_hz / self._duration_s
        match self.direction:
            case "up":
                return slope
            case "down":
                return -slope
            case _:
                assert_never(self.direction)

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate centered LFM chirp ``exp(j 2π (0.5 S t² ∓ 0.5 B t) + j φ₀)``."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self._duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        safe_t = jnp.where(active, t, zero)
        two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
        half = jnp.asarray(0.5, dtype=real_dtype)
        slope = jnp.asarray(self.chirp_slope_hz_per_s, dtype=real_dtype)
        bw = jnp.asarray(self._bandwidth_hz, dtype=real_dtype)
        linear_coeff = -half * bw if self.direction == "up" else half * bw
        phi0 = jnp.asarray(self.initial_phase_rad, dtype=real_dtype)
        phase = two_pi * (half * slope * safe_t * safe_t + linear_coeff * safe_t) + phi0
        amp = jnp.asarray(self.amplitude, dtype=real_dtype)
        env = jax.lax.complex(amp * jnp.cos(phase), amp * jnp.sin(phase))
        return jnp.where(active, env, jnp.zeros_like(env, dtype=complex_dtype))


@final
class FMCWWaveform(AbstractRadarWaveform, NonTrainableState):
    """FMCW sawtooth/triangle chirp with optional TDM or DDM MIMO multiplexing."""

    _carrier_frequency_hz: float = eqx.field(static=True)
    _bandwidth_hz: float = eqx.field(static=True)
    _duration_s: float = eqx.field(static=True)
    ramp_kind: FMCWRampKind = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    tx_sequence: tuple[int, ...] | None = eqx.field(static=True)
    code_phase_cycles: tuple[float, ...] | None = eqx.field(static=True)
    _waveform_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        carrier_frequency_hz: float,
        bandwidth_hz: float,
        duration_s: float,
        ramp_kind: FMCWRampKind = "up",
        amplitude: float = 1.0,
        tx_sequence: Sequence[int] | None = None,
        code_phase_cycles: Sequence[float] | None = None,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        bw = positive_finite_float(bandwidth_hz, "bandwidth_hz")
        dur = positive_finite_float(duration_s, "duration_s")
        resolved_ramp = parse(ramp_kind, FMCWRampKind, "ramp_kind")
        amp = positive_finite_float(amplitude, "amplitude")
        if tx_sequence is not None and code_phase_cycles is not None:
            raise ValueError(
                "FMCWWaveform accepts at most one of tx_sequence (TDM) or code_phase_cycles (DDM)."
            )
        seq: tuple[int, ...] | None = None
        if tx_sequence is not None:
            seq = tuple(nonnegative_integer(v, "tx_sequence") for v in tx_sequence)
            if not seq or set(seq) != set(range(len(seq))):
                raise ValueError(
                    "tx_sequence must be a nonempty permutation of range(num_tx)."
                )
        codes: tuple[float, ...] | None = None
        if code_phase_cycles is not None:
            codes = tuple(
                finite_real_scalar(v, "code_phase_cycles") for v in code_phase_cycles
            )
            if not codes:
                raise ValueError("code_phase_cycles must be nonempty when provided.")
        self._carrier_frequency_hz = fc
        self._bandwidth_hz = bw
        self._duration_s = dur
        self.ramp_kind = resolved_ramp
        self.amplitude = amp
        self.tx_sequence = seq
        self.code_phase_cycles = codes
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "fmcw-waveform",
                "carrier_frequency_hz": fc,
                "bandwidth_hz": bw,
                "duration_s": dur,
                "ramp_kind": resolved_ramp,
                "amplitude": amp,
                "tx_sequence": None if seq is None else list(seq),
                "code_phase_cycles": None if codes is None else list(codes),
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return self._bandwidth_hz

    @property
    def duration_s(self) -> float:
        return self._duration_s

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    @property
    def mimo_mode(self) -> RadarMIMOMode:
        """Active MIMO transmit multiplexing mode."""
        if self.tx_sequence is not None:
            return "tdm"
        if self.code_phase_cycles is not None:
            return "ddm"
        return "none"

    @property
    def chirp_slope_hz_per_s(self) -> float:
        """Signed ramp slope in Hz/s (positive half-ramp slope for ``'triangle'``)."""
        match self.ramp_kind:
            case "up":
                return self._bandwidth_hz / self._duration_s
            case "down":
                return -self._bandwidth_hz / self._duration_s
            case "triangle":
                return (2.0 * self._bandwidth_hz) / self._duration_s
            case _:
                assert_never(self.ramp_kind)

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate sawtooth or continuous-phase triangle FMCW baseband envelope."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        half = jnp.asarray(0.5, dtype=real_dtype)
        two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
        dur = jnp.asarray(self._duration_s, dtype=real_dtype)
        bw = jnp.asarray(self._bandwidth_hz, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        safe_t = jnp.where(active, t, zero)
        match self.ramp_kind:
            case "up":
                slope = bw / dur
                phase = two_pi * (half * slope * safe_t * safe_t - half * bw * safe_t)
            case "down":
                slope = -bw / dur
                phase = two_pi * (half * slope * safe_t * safe_t + half * bw * safe_t)
            case "triangle":
                half_dur = half * dur
                slope = bw / half_dur
                u = safe_t - half_dur
                up_phase = two_pi * (half * slope * safe_t * safe_t - half * bw * safe_t)
                down_phase = two_pi * (half * bw * u - half * slope * u * u)
                phase = jnp.where(safe_t < half_dur, up_phase, down_phase)
            case _:
                assert_never(self.ramp_kind)
        amp = jnp.asarray(self.amplitude, dtype=real_dtype)
        env = jax.lax.complex(amp * jnp.cos(phase), amp * jnp.sin(phase))
        return jnp.where(active, env, jnp.zeros_like(env, dtype=complex_dtype))

    def tx_multiplexing_weights(
        self,
        pulse_indices: Array,
        num_tx: int,
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.complex128),
    ) -> Array:
        """Return TDM one-hot or DDM phase-coded transmit weights ``(num_tx, num_pulses)``."""
        n_tx = positive_integer(num_tx, "num_tx")
        real_dtype = (
            jnp.dtype(jnp.float32)
            if jnp.dtype(dtype) == jnp.dtype(jnp.complex64)
            else jnp.dtype(jnp.float64)
        )
        if self.tx_sequence is not None:
            if len(self.tx_sequence) != n_tx:
                raise ValueError(
                    f"FMCWWaveform tx_sequence length ({len(self.tx_sequence)}) "
                    f"must match num_tx ({n_tx})."
                )
            seq = jnp.asarray(self.tx_sequence, dtype=jnp.int32)
            active_tx = seq[
                jnp.mod(
                    pulse_indices.astype(jnp.int32), jnp.asarray(n_tx, dtype=jnp.int32)
                )
            ]
            tx_ids = jnp.arange(n_tx, dtype=jnp.int32)[:, None]
            return (tx_ids == active_tx[None, :]).astype(real_dtype).astype(dtype)
        if self.code_phase_cycles is not None:
            if len(self.code_phase_cycles) != n_tx:
                raise ValueError(
                    f"FMCWWaveform code_phase_cycles length ({len(self.code_phase_cycles)}) "
                    f"must match num_tx ({n_tx})."
                )
            codes = jnp.asarray(self.code_phase_cycles, dtype=real_dtype)[:, None]
            pulses = pulse_indices.astype(real_dtype)[None, :]
            return compensated_phasor(codes, pulses, sign=1).astype(dtype)
        return jnp.ones((n_tx, pulse_indices.shape[0]), dtype=dtype)


@final
class PhaseCodeWaveform(AbstractRadarWaveform, ParameterOwner):
    """Differentiable phase-coded pulsed radar waveform (Barker, Frank, P1-P4, ZC, custom)."""

    __strict_contract__ = True

    chips: Complex[_ChipDim]
    _carrier_frequency_hz: float = eqx.field(static=True)
    chip_duration_s: float = eqx.field(static=True)
    family: PhaseCodeFamily = eqx.field(static=True)
    num_chips: Size[_ChipDim] = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    _waveform_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        carrier_frequency_hz: float,
        chip_duration_s: float,
        family: PhaseCodeFamily = "barker",
        length: int | None = None,
        root_index: int = 1,
        chips: ArrayLike | None = None,
        amplitude: float = 1.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        t_chip = positive_finite_float(chip_duration_s, "chip_duration_s")
        resolved_family = parse(family, PhaseCodeFamily, "family")
        amp = positive_finite_float(amplitude, "amplitude")
        if resolved_family == "custom":
            if chips is None:
                raise ValueError("PhaseCodeWaveform with family='custom' requires chips.")
            chip_arr = _as_complex_array(chips, "chips")
            if chip_arr.ndim != 1 or chip_arr.shape[0] < 1:
                raise ValueError("chips must be a nonempty 1D array.")
            if (
                length is not None
                and positive_integer(length, "length") != chip_arr.shape[0]
            ):
                raise ValueError("length does not match chips.shape[0].")
        else:
            if chips is not None:
                raise ValueError(
                    "Built-in phase-code families do not accept custom chips."
                )
            if length is None:
                raise ValueError(
                    f"PhaseCodeWaveform with family={resolved_family!r} requires length."
                )
            chip_arr = phase_code_sequence(resolved_family, length, root_index=root_index)
        n_chips = chip_arr.shape[0]
        self.chips = chip_arr
        self._carrier_frequency_hz = fc
        self.chip_duration_s = t_chip
        self.family = resolved_family
        self.num_chips = n_chips
        self.amplitude = amp
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "phase-code-waveform",
                "carrier_frequency_hz": fc,
                "chip_duration_s": t_chip,
                "family": resolved_family,
                "num_chips": n_chips,
                "root_index": root_index if resolved_family == "zadoff-chu" else None,
                "amplitude": amp,
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return 1.0 / self.chip_duration_s

    @property
    def duration_s(self) -> float:
        return float(self.num_chips) * self.chip_duration_s

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate piecewise-constant complex chip envelope (differentiable wrt ``chips``)."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self.duration_s, dtype=real_dtype)
        t_chip = jnp.asarray(self.chip_duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        idx = jnp.floor(jnp.where(active, t, zero) / t_chip).astype(jnp.int32)
        safe_idx = jnp.clip(
            idx,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(self.num_chips - 1, dtype=jnp.int32),
        )
        amp = jnp.asarray(self.amplitude, dtype=real_dtype).astype(complex_dtype)
        sampled = amp * self.chips.astype(complex_dtype)[safe_idx]
        return jnp.where(active, sampled, jnp.zeros_like(sampled))


@final
class SteppedFMWaveform(AbstractRadarWaveform, NonTrainableState):
    """Phase-restarted stepped-frequency radar waveform."""

    _carrier_frequency_hz: float = eqx.field(static=True)
    frequency_step_hz: float = eqx.field(static=True)
    num_steps: int = eqx.field(static=True)
    step_duration_s: float = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    _waveform_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        carrier_frequency_hz: float,
        frequency_step_hz: float,
        num_steps: int,
        step_duration_s: float,
        amplitude: float = 1.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        df = positive_finite_float(frequency_step_hz, "frequency_step_hz")
        steps = positive_integer(num_steps, "num_steps")
        t_step = positive_finite_float(step_duration_s, "step_duration_s")
        amp = positive_finite_float(amplitude, "amplitude")
        self._carrier_frequency_hz = fc
        self.frequency_step_hz = df
        self.num_steps = steps
        self.step_duration_s = t_step
        self.amplitude = amp
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "stepped-fm-waveform",
                "carrier_frequency_hz": fc,
                "frequency_step_hz": df,
                "num_steps": steps,
                "step_duration_s": t_step,
                "amplitude": amp,
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return float(self.num_steps) * self.frequency_step_hz

    @property
    def duration_s(self) -> float:
        return float(self.num_steps) * self.step_duration_s

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    @property
    def baseband_frequencies_hz(self) -> Array:
        """Centered step frequency offsets relative to ``carrier_frequency_hz``."""
        k = jnp.arange(self.num_steps, dtype=jnp.float64) - jnp.asarray(
            0.5 * (self.num_steps - 1), dtype=jnp.float64
        )
        return k * jnp.asarray(self.frequency_step_hz, dtype=jnp.float64)

    @property
    def step_frequencies_hz(self) -> Array:
        """Absolute RF frequency of each stepped subpulse in Hz."""
        return (
            jnp.asarray(self._carrier_frequency_hz, dtype=jnp.float64)
            + self.baseband_frequencies_hz
        )

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate phase-restarted frequency steps on ``[0, num_steps * step_duration_s)``."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self.duration_s, dtype=real_dtype)
        t_step = jnp.asarray(self.step_duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        safe_t = jnp.where(active, t, zero)
        step_idx = jnp.clip(
            jnp.floor(safe_t / t_step).astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(self.num_steps - 1, dtype=jnp.int32),
        )
        local_t = safe_t - step_idx.astype(real_dtype) * t_step
        freqs = self.baseband_frequencies_hz.astype(real_dtype)
        step_freq = freqs[step_idx]
        two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
        phase = two_pi * step_freq * local_t
        amp = jnp.asarray(self.amplitude, dtype=real_dtype)
        env = jax.lax.complex(amp * jnp.cos(phase), amp * jnp.sin(phase))
        return jnp.where(active, env, jnp.zeros_like(env, dtype=complex_dtype))


@final
class OFDMRadarWaveform(AbstractRadarWaveform, ParameterOwner):
    """Differentiable OFDM radar/ISAC waveform backed by ``OFDMResourceGrid``."""

    __strict_contract__ = True

    grid: OFDMResourceGrid
    subcarrier_symbols: Complex[_SymbolDim, _SubcarrierDim]
    _carrier_frequency_hz: float = eqx.field(static=True)
    unit_power_fft: bool = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    _waveform_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: OFDMResourceGrid,
        subcarrier_symbols: ArrayLike,
        /,
        *,
        carrier_frequency_hz: float,
        unit_power_fft: bool = True,
        amplitude: float = 1.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        if not isinstance(unit_power_fft, bool):
            raise TypeError("unit_power_fft must be a bool.")
        amp = positive_finite_float(amplitude, "amplitude")
        symbols = _as_complex_array(subcarrier_symbols, "subcarrier_symbols")
        expected = (grid.num_symbols, grid.fft_size)
        if symbols.shape != expected:
            raise ValueError(
                f"subcarrier_symbols must have shape {expected}; got {symbols.shape}."
            )
        self.grid = grid
        self.subcarrier_symbols = symbols
        self._carrier_frequency_hz = fc
        self.unit_power_fft = unit_power_fft
        self.amplitude = amp
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "ofdm-radar-waveform",
                "grid_id": grid.grid_id,
                "carrier_frequency_hz": fc,
                "unit_power_fft": unit_power_fft,
                "amplitude": amp,
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return self.grid.sample_rate_hz

    @property
    def duration_s(self) -> float:
        return float(self.grid.frame_length_samples) / self.grid.sample_rate_hz

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    @property
    def subcarrier_frequencies_hz(self) -> Array:
        """Centered baseband subcarrier frequencies matching ``OFDMPlan``."""
        k = jnp.arange(self.grid.fft_size, dtype=jnp.float64) - jnp.asarray(
            float(self.grid.fft_size // 2), dtype=jnp.float64
        )
        return k * jnp.asarray(self.grid.subcarrier_spacing_hz, dtype=jnp.float64)

    def time_domain_frame(self) -> Array:
        """Modulate the OFDM resource grid into discrete baseband samples via ``OFDMPlan``."""
        plan = OFDMPlan(self.grid, unit_power_fft=self.unit_power_fft)
        frame = plan.modulate(self.subcarrier_symbols)
        scale = jnp.asarray(self.amplitude, dtype=frame.real.dtype).astype(frame.dtype)
        return scale * frame

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate exact continuous-time OFDM baseband envelope with cyclic prefix."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self.duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        safe_t = jnp.where(active, t, zero)

        fs = jnp.asarray(self.grid.sample_rate_hz, dtype=real_dtype)
        t_sym = jnp.asarray(float(self.grid.symbol_length_samples), dtype=real_dtype) / fs
        t_cp = jnp.asarray(float(self.grid.cyclic_prefix_length), dtype=real_dtype) / fs
        sym_idx = jnp.clip(
            jnp.floor(safe_t / t_sym).astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(self.grid.num_symbols - 1, dtype=jnp.int32),
        )
        t_body = safe_t - sym_idx.astype(real_dtype) * t_sym - t_cp

        active_sc = self.grid.active_mask[None, :]
        masked_symbols = jnp.where(
            active_sc,
            self.subcarrier_symbols.astype(complex_dtype),
            jnp.zeros_like(self.subcarrier_symbols, dtype=complex_dtype),
        )
        selected_symbols = masked_symbols[sym_idx]  # (*t.shape, fft_size)
        freqs = self.subcarrier_frequencies_hz.astype(real_dtype)
        freq_b = freqs.reshape((1,) * t.ndim + (self.grid.fft_size,))
        two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
        phase = two_pi * t_body[..., None] * freq_b
        basis = jax.lax.complex(jnp.cos(phase), jnp.sin(phase))
        norm = (
            1.0 / math.sqrt(float(self.grid.fft_size))
            if self.unit_power_fft
            else 1.0 / float(self.grid.fft_size)
        )
        scale = jnp.asarray(self.amplitude * norm, dtype=real_dtype).astype(complex_dtype)
        env = scale * jnp.sum(selected_symbols * basis, axis=-1)
        return jnp.where(active, env, jnp.zeros_like(env))


@final
class PMCWWaveform(AbstractRadarWaveform, ParameterOwner):
    """Differentiable Phase-Modulated Continuous Wave (PMCW) radar waveform."""

    __strict_contract__ = True

    code: Complex[_ChipDim]
    _carrier_frequency_hz: float = eqx.field(static=True)
    chip_rate_hz: float = eqx.field(static=True)
    code_length: Size[_ChipDim] = eqx.field(static=True)
    num_repetitions: int = eqx.field(static=True)
    periodic: bool = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    _waveform_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        code: ArrayLike,
        /,
        *,
        carrier_frequency_hz: float,
        chip_rate_hz: float,
        num_repetitions: int = 1,
        periodic: bool = True,
        amplitude: float = 1.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        rate = positive_finite_float(chip_rate_hz, "chip_rate_hz")
        reps = positive_integer(num_repetitions, "num_repetitions")
        if not isinstance(periodic, bool):
            raise TypeError("periodic must be a bool.")
        amp = positive_finite_float(amplitude, "amplitude")
        code_arr = _as_complex_array(code, "code")
        if code_arr.ndim != 1 or code_arr.shape[0] < 1:
            raise ValueError("code must be a nonempty 1D array.")
        length = code_arr.shape[0]
        self.code = code_arr
        self._carrier_frequency_hz = fc
        self.chip_rate_hz = rate
        self.code_length = length
        self.num_repetitions = reps
        self.periodic = periodic
        self.amplitude = amp
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "pmcw-waveform",
                "carrier_frequency_hz": fc,
                "chip_rate_hz": rate,
                "code_length": length,
                "num_repetitions": reps,
                "periodic": periodic,
                "amplitude": amp,
            }
        )

    @classmethod
    def from_m_sequence(
        cls,
        order: int,
        /,
        *,
        carrier_frequency_hz: float,
        chip_rate_hz: float,
        num_repetitions: int = 1,
        periodic: bool = True,
        amplitude: float = 1.0,
    ) -> PMCWWaveform:
        """Build a binary maximal-length LFSR m-sequence PMCW waveform of length ``2^order - 1``."""
        seq = _lfsr_m_sequence(order)
        return cls(
            jnp.asarray(seq, dtype=jnp.complex128),
            carrier_frequency_hz=carrier_frequency_hz,
            chip_rate_hz=chip_rate_hz,
            num_repetitions=num_repetitions,
            periodic=periodic,
            amplitude=amplitude,
        )

    @classmethod
    def from_phase_code(
        cls,
        family: PhaseCodeFamily,
        length: int,
        /,
        *,
        carrier_frequency_hz: float,
        chip_rate_hz: float,
        root_index: int = 1,
        num_repetitions: int = 1,
        periodic: bool = True,
        amplitude: float = 1.0,
    ) -> PMCWWaveform:
        """Build a PMCW waveform from any closed phase-code family (e.g. Zadoff-Chu, P4)."""
        seq = phase_code_sequence(family, length, root_index=root_index)
        return cls(
            seq,
            carrier_frequency_hz=carrier_frequency_hz,
            chip_rate_hz=chip_rate_hz,
            num_repetitions=num_repetitions,
            periodic=periodic,
            amplitude=amplitude,
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return self.chip_rate_hz

    @property
    def chip_duration_s(self) -> float:
        return 1.0 / self.chip_rate_hz

    @property
    def sequence_duration_s(self) -> float:
        return float(self.code_length) / self.chip_rate_hz

    @property
    def duration_s(self) -> float:
        return float(self.num_repetitions) * self.sequence_duration_s

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate periodic CW or finite-frame PMCW baseband envelope."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        rate = jnp.asarray(self.chip_rate_hz, dtype=real_dtype)
        length_i = jnp.asarray(self.code_length, dtype=jnp.int32)
        chip_idx = jnp.mod(jnp.floor(t * rate).astype(jnp.int32), length_i)
        amp = jnp.asarray(self.amplitude, dtype=real_dtype).astype(complex_dtype)
        sampled = amp * self.code.astype(complex_dtype)[chip_idx]
        if self.periodic:
            return sampled
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self.duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        return jnp.where(active, sampled, jnp.zeros_like(sampled))


@final
class SampledWaveform(AbstractRadarWaveform, ParameterOwner):
    """Differentiable lookup-table waveform with 4-tap Catmull-Rom cubic interpolation."""

    __strict_contract__ = True

    samples: Complex[_SampleDim]
    _carrier_frequency_hz: float = eqx.field(static=True)
    sample_rate_hz: float = eqx.field(static=True)
    _bandwidth_hz: float = eqx.field(static=True)
    num_samples: Size[_SampleDim] = eqx.field(static=True)
    amplitude: float = eqx.field(static=True)
    _waveform_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        samples: ArrayLike,
        /,
        *,
        carrier_frequency_hz: float,
        sample_rate_hz: float,
        bandwidth_hz: float | None = None,
        amplitude: float = 1.0,
    ) -> None:
        fc = positive_finite_float(carrier_frequency_hz, "carrier_frequency_hz")
        fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
        bw = (
            fs
            if bandwidth_hz is None
            else positive_finite_float(bandwidth_hz, "bandwidth_hz")
        )
        amp = positive_finite_float(amplitude, "amplitude")
        arr = _as_complex_array(samples, "samples")
        if arr.ndim != 1 or arr.shape[0] < 1:
            raise ValueError("samples must be a nonempty 1D array.")
        count = arr.shape[0]
        self.samples = arr
        self._carrier_frequency_hz = fc
        self.sample_rate_hz = fs
        self._bandwidth_hz = bw
        self.num_samples = count
        self.amplitude = amp
        self._waveform_id = canonical_fingerprint(
            {
                "kind": "sampled-waveform",
                "carrier_frequency_hz": fc,
                "sample_rate_hz": fs,
                "bandwidth_hz": bw,
                "num_samples": count,
                "amplitude": amp,
            }
        )

    @property
    def carrier_frequency_hz(self) -> float:
        return self._carrier_frequency_hz

    @property
    def bandwidth_hz(self) -> float:
        return self._bandwidth_hz

    @property
    def duration_s(self) -> float:
        return float(self.num_samples) / self.sample_rate_hz

    @property
    def waveform_id(self) -> str:
        return self._waveform_id

    def sample_envelope(self, times_s: ArrayLike, /) -> Array:
        """Evaluate Catmull-Rom interpolated baseband waveform (differentiable wrt ``samples``)."""
        t = _as_real_array(times_s, "times_s")
        real_dtype = t.dtype
        complex_dtype = _complex_dtype_for_real(real_dtype)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        dur = jnp.asarray(self.duration_s, dtype=real_dtype)
        active = (t >= zero) & (t < dur)
        safe_t = jnp.where(active, t, zero)
        positions = safe_t * jnp.asarray(self.sample_rate_hz, dtype=real_dtype)
        interp = _catmull_rom_interpolate(self.samples, positions)
        amp = jnp.asarray(self.amplitude, dtype=real_dtype).astype(complex_dtype)
        return jnp.where(active, amp * interp, jnp.zeros_like(interp))


def _validate_timeline_schedule(
    kind: RadarTimelineKind,
    num_pulses: int | None,
    fill_pulses: int,
    prf_hz: float | None,
    stagger_pris_s: Sequence[float] | None,
    explicit_pulse_times_s: Sequence[float] | None,
    /,
) -> tuple[int, float | None, tuple[float, ...], tuple[float, ...]]:
    match kind:
        case "fixed-prf":
            if (
                prf_hz is None
                or stagger_pris_s is not None
                or explicit_pulse_times_s is not None
            ):
                raise ValueError(
                    "fixed-prf timeline requires prf_hz and forbids stagger_pris_s/explicit_pulse_times_s."
                )
            if num_pulses is None:
                raise ValueError("fixed-prf timeline requires num_pulses.")
            return (
                positive_integer(num_pulses, "num_pulses"),
                positive_finite_float(prf_hz, "prf_hz"),
                (),
                (),
            )
        case "staggered-pri":
            if (
                stagger_pris_s is None
                or prf_hz is not None
                or explicit_pulse_times_s is not None
            ):
                raise ValueError(
                    "staggered-pri timeline requires stagger_pris_s and forbids prf_hz/explicit_pulse_times_s."
                )
            if num_pulses is None:
                raise ValueError("staggered-pri timeline requires num_pulses.")
            pris = tuple(
                positive_finite_float(v, "stagger_pris_s") for v in stagger_pris_s
            )
            if not pris:
                raise ValueError("stagger_pris_s must be nonempty.")
            return positive_integer(num_pulses, "num_pulses"), None, pris, ()
        case "explicit":
            if (
                explicit_pulse_times_s is None
                or prf_hz is not None
                or stagger_pris_s is not None
            ):
                raise ValueError(
                    "explicit timeline requires explicit_pulse_times_s and forbids prf_hz/stagger_pris_s."
                )
            times = tuple(
                finite_real_scalar(v, "explicit_pulse_times_s")
                for v in explicit_pulse_times_s
            )
            if len(times) <= fill_pulses:
                raise ValueError(
                    "explicit_pulse_times_s must contain more entries than fill_pulses."
                )
            if any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
                raise ValueError("explicit_pulse_times_s must be strictly increasing.")
            inferred = len(times) - fill_pulses
            resolved_n = (
                inferred
                if num_pulses is None
                else positive_integer(num_pulses, "num_pulses")
            )
            if resolved_n != inferred:
                raise ValueError(
                    f"num_pulses ({resolved_n}) must equal len(explicit_pulse_times_s) - fill_pulses ({inferred})."
                )
            return resolved_n, None, (), times
        case _:
            assert_never(kind)


@final
class RadarTimelinePlan(StrictModule, NonTrainableState):
    """Coherent pulse-interval schedule with fixed-PRF, staggered-PRI, jitter, and fill pulses."""

    kind: RadarTimelineKind = eqx.field(static=True)
    num_pulses: int = eqx.field(static=True)
    fill_pulses: int = eqx.field(static=True)
    prf_hz: float | None = eqx.field(static=True)
    stagger_pris_s: tuple[float, ...] = eqx.field(static=True)
    explicit_pulse_times_s: tuple[float, ...] = eqx.field(static=True)
    jitter_std_s: float = eqx.field(static=True)
    start_time_s: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: RadarTimelineKind = "fixed-prf",
        num_pulses: int | None = None,
        fill_pulses: int = 0,
        prf_hz: float | None = None,
        stagger_pris_s: Sequence[float] | None = None,
        explicit_pulse_times_s: Sequence[float] | None = None,
        jitter_std_s: float = 0.0,
        start_time_s: float = 0.0,
    ) -> None:
        resolved_kind = parse(kind, RadarTimelineKind, "kind")
        fills = nonnegative_integer(fill_pulses, "fill_pulses")
        jitter = _nonnegative_finite_float(jitter_std_s, "jitter_std_s")
        t0 = finite_real_scalar(start_time_s, "start_time_s")
        n_pulses, resolved_prf, resolved_stagger, resolved_explicit = (
            _validate_timeline_schedule(
                resolved_kind,
                num_pulses,
                fills,
                prf_hz,
                stagger_pris_s,
                explicit_pulse_times_s,
            )
        )
        self.kind = resolved_kind
        self.num_pulses = n_pulses
        self.fill_pulses = fills
        self.prf_hz = resolved_prf
        self.stagger_pris_s = resolved_stagger
        self.explicit_pulse_times_s = resolved_explicit
        self.jitter_std_s = jitter
        self.start_time_s = t0
        self.plan_id = canonical_fingerprint(
            {
                "kind": "radar-timeline-plan",
                "timeline_kind": resolved_kind,
                "num_pulses": n_pulses,
                "fill_pulses": fills,
                "prf_hz": resolved_prf,
                "stagger_pris_s": list(resolved_stagger),
                "explicit_pulse_times_s": list(resolved_explicit),
                "jitter_std_s": jitter,
                "start_time_s": t0,
            }
        )

    @property
    def total_pulses(self) -> int:
        """Total pulse count including pre-CPI fill pulses."""
        return self.fill_pulses + self.num_pulses

    @property
    def nominal_pri_s(self) -> float:
        """Nominal mean pulse repetition interval in seconds."""
        match self.kind:
            case "fixed-prf":
                if self.prf_hz is None:
                    raise RuntimeError("fixed-prf timeline lacks prf_hz.")
                return 1.0 / self.prf_hz
            case "staggered-pri":
                return sum(self.stagger_pris_s) / float(len(self.stagger_pris_s))
            case "explicit":
                if len(self.explicit_pulse_times_s) < 2:
                    return 0.0
                diffs = [
                    b - a
                    for a, b in zip(
                        self.explicit_pulse_times_s[:-1],
                        self.explicit_pulse_times_s[1:],
                        strict=True,
                    )
                ]
                return sum(diffs) / float(len(diffs))
            case _:
                assert_never(self.kind)

    def active_pulse_mask(self) -> Array:
        """Boolean mask of length ``total_pulses`` selecting active CPI pulses."""
        idx = jnp.arange(self.total_pulses, dtype=jnp.int32)
        return idx >= jnp.asarray(self.fill_pulses, dtype=jnp.int32)

    def _deterministic_pulse_times(self) -> Array:
        total = self.total_pulses
        t0 = jnp.asarray(self.start_time_s, dtype=jnp.float64)
        match self.kind:
            case "fixed-prf":
                if self.prf_hz is None:
                    raise RuntimeError("fixed-prf timeline lacks prf_hz.")
                return t0 + jnp.arange(total, dtype=jnp.float64) / jnp.asarray(
                    self.prf_hz, dtype=jnp.float64
                )
            case "staggered-pri":
                if total == 1:
                    return jnp.asarray([self.start_time_s], dtype=jnp.float64)
                cycle = len(self.stagger_pris_s)
                pris = np.asarray(
                    [self.stagger_pris_s[i % cycle] for i in range(total - 1)],
                    dtype=np.float64,
                )
                cumulative = np.concatenate(([0.0], np.cumsum(pris)))
                return t0 + jnp.asarray(cumulative, dtype=jnp.float64)
            case "explicit":
                return jnp.asarray(self.explicit_pulse_times_s, dtype=jnp.float64)
            case _:
                assert_never(self.kind)

    def pulse_times(
        self,
        *,
        key: PRNGKey | None = None,
        include_fill: bool = False,
    ) -> Array:
        """Return pulse transmission start times in seconds."""
        if not isinstance(include_fill, bool):
            raise TypeError("include_fill must be a bool.")
        times = self._deterministic_pulse_times()
        if self.jitter_std_s > 0.0:
            if key is None:
                raise ValueError(
                    "RadarTimelinePlan with jitter_std_s > 0 requires an explicit PRNGKey."
                )
            prng = parse(key, PRNGKey, "key")
            jitter = jnp.asarray(self.jitter_std_s, dtype=jnp.float64) * jr.normal(
                prng, shape=times.shape, dtype=jnp.float64
            )
            times = times + jitter
        return times if include_fill else times[self.fill_pulses :]


@final
class RadarEchoResult(StrictModule, NonTrainableState):
    """Synthesized coherent radar baseband cube ``(rx, pulses, samples)`` and metadata."""

    __strict_contract__ = True

    baseband: Complex[_ChannelDim, _PulseDim, _FastDim]
    pulse_times_s: Float64[_PulseDim]
    sample_axis: Float64[_FastDim]
    finite: Bool[Scalar]
    domain: RadarSynthesisDomain = eqx.field(static=True)
    signal_description: SignalDescription = eqx.field(static=True)
    waveform_id: Identifier = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def to_fmcw_adc(self) -> Array:
        """Return ``(pulses, samples, rx)`` view aligned with ``FMCWTransformPlan``."""
        return jnp.moveaxis(self.baseband, 0, -1)


def _infer_tx_count(waveform: AbstractRadarWaveform, /) -> int:
    if isinstance(waveform, FMCWWaveform):
        if waveform.tx_sequence is not None:
            return len(waveform.tx_sequence)
        if waveform.code_phase_cycles is not None:
            return len(waveform.code_phase_cycles)
    return 1


def _resolve_target_arrays(
    waveform: AbstractRadarWaveform,
    ranges_m: ArrayLike,
    range_rates_mps: ArrayLike,
    complex_amplitudes: ArrayLike,
    rx_ranges_m: ArrayLike | None,
    tx_steering: ArrayLike | None,
    rx_steering: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array]:
    r_tx = _as_real_array(ranges_m, "ranges_m")
    r_rx = r_tx if rx_ranges_m is None else _as_real_array(rx_ranges_m, "rx_ranges_m")
    rdot = _as_real_array(range_rates_mps, "range_rates_mps")
    amps = _as_complex_array(complex_amplitudes, "complex_amplitudes")
    real_dtype = jnp.result_type(r_tx.dtype, r_rx.dtype, rdot.dtype, amps.real.dtype)
    complex_dtype = _complex_dtype_for_real(real_dtype)
    r_tx = r_tx.astype(real_dtype)
    r_rx = r_rx.astype(real_dtype)
    rdot = rdot.astype(real_dtype)
    amps = amps.astype(complex_dtype)

    if r_tx.ndim == 1:
        num_targets = r_tx.shape[0]
        if num_targets < 1:
            raise ValueError("ranges_m must be nonempty.")
        if r_rx.shape != (num_targets,) or rdot.shape != (num_targets,):
            raise ValueError(
                "ranges_m, rx_ranges_m, and range_rates_mps must share shape (num_targets,)."
            )
        if amps.ndim == 1:
            if amps.shape != (num_targets,):
                raise ValueError("1D complex_amplitudes must have shape (num_targets,).")
            rx_s = (
                jnp.ones((1, num_targets), dtype=complex_dtype)
                if rx_steering is None
                else _as_complex_array(rx_steering, "rx_steering").astype(complex_dtype)
            )
            default_tx = _infer_tx_count(waveform)
            tx_s = (
                jnp.ones((default_tx, num_targets), dtype=complex_dtype)
                if tx_steering is None
                else _as_complex_array(tx_steering, "tx_steering").astype(complex_dtype)
            )
            if rx_s.ndim != 2 or rx_s.shape[1] != num_targets:
                raise ValueError("rx_steering must have shape (num_rx, num_targets).")
            if tx_s.ndim != 2 or tx_s.shape[1] != num_targets:
                raise ValueError("tx_steering must have shape (num_tx, num_targets).")
            amps_3d = amps[None, None, :] * rx_s[:, None, :] * tx_s[None, :, :]
        elif amps.ndim == 3 and amps.shape[2] == num_targets:
            amps_3d = amps
        else:
            raise ValueError(
                "complex_amplitudes must have shape (num_targets,) or (num_rx, num_tx, num_targets)."
            )
        r_tx_3d = jnp.broadcast_to(r_tx[None, None, :], amps_3d.shape)
        r_rx_3d = jnp.broadcast_to(r_rx[None, None, :], amps_3d.shape)
        return r_tx_3d, r_rx_3d, rdot, amps_3d

    if r_tx.ndim == 3 and r_rx.shape == r_tx.shape and amps.shape == r_tx.shape:
        num_targets = r_tx.shape[2]
        if rdot.shape != (num_targets,):
            raise ValueError("range_rates_mps must have shape (num_targets,).")
        return r_tx, r_rx, rdot, amps
    raise ValueError(
        "ranges_m must have shape (num_targets,) or (num_rx, num_tx, num_targets)."
    )


def _synthesize_fast_time_cube(
    waveform: AbstractRadarWaveform,
    amplitudes_rtk: Array,
    delays_rtk: Array,
    doppler_k: Array,
    tx_weights_tp: Array,
    pulse_times_p: Array,
    t_fast_n: Array,
    include_range_migration: bool,
    /,
) -> Array:
    real_dtype = delays_rtk.dtype
    complex_dtype = amplitudes_rtk.dtype
    inv_fc = jnp.asarray(1.0 / waveform.carrier_frequency_hz, dtype=real_dtype)

    def _one_pulse(t_p: Array, w_t: Array) -> Array:
        doppler_phase = compensated_phasor(
            doppler_k, jnp.full_like(doppler_k, t_p), sign=1
        ).astype(complex_dtype)
        eff_amp = (
            amplitudes_rtk
            * w_t[None, :, None].astype(complex_dtype)
            * doppler_phase[None, None, :]
        )
        if include_range_migration:
            delta_tau = -(doppler_k * inv_fc) * t_p
            tau_rtk = delays_rtk + delta_tau[None, None, :]
        else:
            tau_rtk = delays_rtk
        eval_times = t_fast_n[None, None, None, :] - tau_rtk[:, :, :, None]
        env = waveform.sample_envelope(eval_times).astype(complex_dtype)
        return ein.contract("rtk,rtkn->rn", eff_amp, env)

    per_pulse = jax.vmap(_one_pulse, in_axes=(0, 1))(
        pulse_times_p.astype(real_dtype), tx_weights_tp
    )
    return jnp.moveaxis(per_pulse, 0, 1)


def _dechirp_fast_time_kernel(
    waveform: LFMWaveform | FMCWWaveform,
    tau_rtk: Array,
    t_fast_n: Array,
    include_rvp: bool,
    complex_dtype: jnp.dtype,
    /,
) -> Array:
    real_dtype = tau_rtk.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    dur = jnp.asarray(waveform.duration_s, dtype=real_dtype)
    active = (t_fast_n >= zero) & (t_fast_n < dur)
    safe_t = jnp.where(active, t_fast_n, zero)
    tau_4d = tau_rtk[:, :, :, None]
    t_4d = safe_t[None, None, None, :]

    if isinstance(waveform, FMCWWaveform) and waveform.ramp_kind == "triangle":
        half_dur = jnp.asarray(0.5 * waveform.duration_s, dtype=real_dtype)
        slope_mag = jnp.asarray(waveform.chirp_slope_hz_per_s, dtype=real_dtype)
        first_half = safe_t < half_dur
        signed_slope = jnp.where(first_half, slope_mag, -slope_mag)[None, None, None, :]
        local_t = jnp.where(first_half, safe_t, safe_t - half_dur)[None, None, None, :]
        beat_freq = signed_slope * tau_4d
        beat = compensated_phasor(beat_freq, local_t, sign=1).astype(complex_dtype)
        if include_rvp:
            rvp_freq = jnp.asarray(0.5, dtype=real_dtype) * signed_slope * tau_4d
            rvp = compensated_phasor(rvp_freq, tau_4d, sign=-1).astype(complex_dtype)
            beat = beat * rvp
    else:
        slope = jnp.asarray(waveform.chirp_slope_hz_per_s, dtype=real_dtype)
        beat_freq = slope * tau_4d
        beat = compensated_phasor(beat_freq, t_4d, sign=1).astype(complex_dtype)
        if include_rvp:
            rvp_freq = jnp.asarray(0.5, dtype=real_dtype) * slope * tau_rtk
            rvp = compensated_phasor(rvp_freq, tau_rtk, sign=-1).astype(complex_dtype)
            beat = beat * rvp[:, :, :, None]

    amp = jnp.asarray(waveform.amplitude, dtype=real_dtype).astype(complex_dtype)
    return jnp.where(active[None, None, None, :], amp * beat, jnp.zeros_like(beat))


def _synthesize_dechirped_cube(
    waveform: AbstractRadarWaveform,
    amplitudes_rtk: Array,
    delays_rtk: Array,
    doppler_k: Array,
    tx_weights_tp: Array,
    pulse_times_p: Array,
    t_fast_n: Array,
    include_range_migration: bool,
    include_rvp: bool,
    /,
) -> Array:
    if not isinstance(waveform, (LFMWaveform, FMCWWaveform)):
        raise TypeError("domain='dechirped' requires an LFMWaveform or FMCWWaveform.")
    real_dtype = delays_rtk.dtype
    complex_dtype = amplitudes_rtk.dtype
    inv_fc = jnp.asarray(1.0 / waveform.carrier_frequency_hz, dtype=real_dtype)

    def _one_pulse(t_p: Array, w_t: Array) -> Array:
        doppler_phase = compensated_phasor(
            doppler_k, jnp.full_like(doppler_k, t_p), sign=1
        ).astype(complex_dtype)
        eff_amp = (
            amplitudes_rtk
            * w_t[None, :, None].astype(complex_dtype)
            * doppler_phase[None, None, :]
        )
        if include_range_migration:
            delta_tau = -(doppler_k * inv_fc) * t_p
            tau_rtk = delays_rtk + delta_tau[None, None, :]
        else:
            tau_rtk = delays_rtk
        kernel = _dechirp_fast_time_kernel(
            waveform, tau_rtk, t_fast_n, include_rvp, complex_dtype
        )
        return ein.contract("rtk,rtkn->rn", eff_amp, kernel)

    per_pulse = jax.vmap(_one_pulse, in_axes=(0, 1))(
        pulse_times_p.astype(real_dtype), tx_weights_tp
    )
    return jnp.moveaxis(per_pulse, 0, 1)


def _resolve_fd_grid(
    waveform: AbstractRadarWaveform,
    baseband_frequencies_hz: ArrayLike | None,
    pulse_indices: Array,
    complex_dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    """Return ``(delta_f_hz, spectral_weights_pf)`` for ``domain='fd-stepped'``."""
    num_pulses = pulse_indices.shape[0]
    if baseband_frequencies_hz is not None:
        freqs = _as_real_array(baseband_frequencies_hz, "baseband_frequencies_hz").astype(
            jnp.float64
        )
        if freqs.ndim != 1 or freqs.shape[0] < 1:
            raise ValueError("baseband_frequencies_hz must be a nonempty 1D array.")
        weights = jnp.ones((num_pulses, freqs.shape[0]), dtype=complex_dtype)
        return freqs, weights
    if isinstance(waveform, SteppedFMWaveform):
        freqs = waveform.baseband_frequencies_hz
        amp = jnp.asarray(waveform.amplitude, dtype=jnp.float64).astype(complex_dtype)
        weights = jnp.full((num_pulses, freqs.shape[0]), amp, dtype=complex_dtype)
        return freqs, weights
    if isinstance(waveform, OFDMRadarWaveform):
        freqs = waveform.subcarrier_frequencies_hz
        active_sc = waveform.grid.active_mask[None, :]
        sym_grid = jnp.where(
            active_sc,
            waveform.subcarrier_symbols.astype(complex_dtype),
            jnp.zeros_like(waveform.subcarrier_symbols, dtype=complex_dtype),
        )
        sym_idx = jnp.mod(
            pulse_indices.astype(jnp.int32),
            jnp.asarray(waveform.grid.num_symbols, dtype=jnp.int32),
        )
        amp = jnp.asarray(waveform.amplitude, dtype=jnp.float64).astype(complex_dtype)
        return freqs, amp * sym_grid[sym_idx]
    raise ValueError(
        "domain='fd-stepped' requires SteppedFMWaveform, OFDMRadarWaveform, "
        "or explicit baseband_frequencies_hz."
    )


def _synthesize_fd_stepped_cube(
    waveform: AbstractRadarWaveform,
    amplitudes_rtk: Array,
    delays_rtk: Array,
    doppler_k: Array,
    tx_weights_tp: Array,
    pulse_times_p: Array,
    delta_f_n: Array,
    spectral_weights_pn: Array,
    include_range_migration: bool,
    /,
) -> Array:
    real_dtype = delays_rtk.dtype
    complex_dtype = amplitudes_rtk.dtype
    inv_fc = jnp.asarray(1.0 / waveform.carrier_frequency_hz, dtype=real_dtype)
    df_4d = delta_f_n.astype(real_dtype)[None, None, None, :]

    def _one_pulse(t_p: Array, w_t: Array, spec_w: Array) -> Array:
        doppler_phase = compensated_phasor(
            doppler_k, jnp.full_like(doppler_k, t_p), sign=1
        ).astype(complex_dtype)
        eff_amp = (
            amplitudes_rtk
            * w_t[None, :, None].astype(complex_dtype)
            * doppler_phase[None, None, :]
        )
        if include_range_migration:
            delta_tau = -(doppler_k * inv_fc) * t_p
            tau_rtk = delays_rtk + delta_tau[None, None, :]
        else:
            tau_rtk = delays_rtk
        freq_phasors = compensated_phasor(df_4d, tau_rtk[:, :, :, None], sign=-1).astype(
            complex_dtype
        )
        weighted = freq_phasors * spec_w[None, None, None, :]
        return ein.contract("rtk,rtkn->rn", eff_amp, weighted)

    per_pulse = jax.vmap(_one_pulse, in_axes=(0, 1, 0))(
        pulse_times_p.astype(real_dtype), tx_weights_tp, spectral_weights_pn
    )
    return jnp.moveaxis(per_pulse, 0, 1)


@final
class RadarEchoSynthesisPlan(StrictModule, NonTrainableState):
    """Differentiable coherent radar echo synthesizer for trajectories and EM paths."""

    timeline: RadarTimelinePlan
    domain: RadarSynthesisDomain = eqx.field(static=True)
    sample_rate_hz: float | None = eqx.field(static=True)
    num_samples: int | None = eqx.field(static=True)
    fast_time_start_s: float = eqx.field(static=True)
    apply_radar_equation: bool = eqx.field(static=True)
    transmit_power_w: float = eqx.field(static=True)
    tx_gain_linear: float = eqx.field(static=True)
    rx_gain_linear: float = eqx.field(static=True)
    system_loss_linear: float = eqx.field(static=True)
    include_range_migration: bool = eqx.field(static=True)
    include_residual_video_phase: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        timeline: RadarTimelinePlan,
        /,
        *,
        domain: RadarSynthesisDomain = "fast-time",
        sample_rate_hz: float | None = None,
        num_samples: int | None = None,
        fast_time_start_s: float = 0.0,
        apply_radar_equation: bool = True,
        transmit_power_w: float = 1.0,
        tx_gain_linear: float = 1.0,
        rx_gain_linear: float = 1.0,
        system_loss_linear: float = 1.0,
        include_range_migration: bool = True,
        include_residual_video_phase: bool = True,
    ) -> None:
        resolved_domain = parse(domain, RadarSynthesisDomain, "domain")
        fs = (
            None
            if sample_rate_hz is None
            else positive_finite_float(sample_rate_hz, "sample_rate_hz")
        )
        if resolved_domain in ("fast-time", "dechirped") and fs is None:
            raise ValueError(
                f"RadarEchoSynthesisPlan with domain={resolved_domain!r} requires sample_rate_hz."
            )
        n_samp = (
            None if num_samples is None else positive_integer(num_samples, "num_samples")
        )
        t_start = finite_real_scalar(fast_time_start_s, "fast_time_start_s")
        for flag_name, flag_val in (
            ("apply_radar_equation", apply_radar_equation),
            ("include_range_migration", include_range_migration),
            ("include_residual_video_phase", include_residual_video_phase),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"{flag_name} must be a bool.")
        p_tx = positive_finite_float(transmit_power_w, "transmit_power_w")
        g_tx = positive_finite_float(tx_gain_linear, "tx_gain_linear")
        g_rx = positive_finite_float(rx_gain_linear, "rx_gain_linear")
        loss = positive_finite_float(system_loss_linear, "system_loss_linear")

        self.timeline = timeline
        self.domain = resolved_domain
        self.sample_rate_hz = fs
        self.num_samples = n_samp
        self.fast_time_start_s = t_start
        self.apply_radar_equation = apply_radar_equation
        self.transmit_power_w = p_tx
        self.tx_gain_linear = g_tx
        self.rx_gain_linear = g_rx
        self.system_loss_linear = loss
        self.include_range_migration = include_range_migration
        self.include_residual_video_phase = include_residual_video_phase
        self.plan_id = canonical_fingerprint(
            {
                "kind": "radar-echo-synthesis-plan",
                "timeline_id": timeline.plan_id,
                "domain": resolved_domain,
                "sample_rate_hz": fs,
                "num_samples": n_samp,
                "fast_time_start_s": t_start,
                "apply_radar_equation": apply_radar_equation,
                "transmit_power_w": p_tx,
                "tx_gain_linear": g_tx,
                "rx_gain_linear": g_rx,
                "system_loss_linear": loss,
                "include_range_migration": include_range_migration,
                "include_residual_video_phase": include_residual_video_phase,
            }
        )

    def _fast_time_axis(self, waveform: AbstractRadarWaveform, /) -> tuple[Array, float]:
        if self.sample_rate_hz is None:
            raise ValueError("sample_rate_hz is required for time-domain synthesis.")
        fs = self.sample_rate_hz
        count = (
            max(1, int(round(waveform.duration_s * fs)))
            if self.num_samples is None
            else self.num_samples
        )
        t_axis = jnp.asarray(self.fast_time_start_s, dtype=jnp.float64) + jnp.arange(
            count, dtype=jnp.float64
        ) / jnp.asarray(fs, dtype=jnp.float64)
        return t_axis, fs

    def _run_domain(
        self,
        waveform: AbstractRadarWaveform,
        amplitudes_rtk: Array,
        delays_rtk: Array,
        doppler_k: Array,
        pulse_times_p: Array,
        baseband_frequencies_hz: ArrayLike | None,
        /,
    ) -> RadarEchoResult:
        num_tx = amplitudes_rtk.shape[1]
        num_pulses = pulse_times_p.shape[0]
        pulse_indices = jnp.arange(num_pulses, dtype=jnp.int32)
        tx_weights = waveform.tx_multiplexing_weights(
            pulse_indices, num_tx, dtype=amplitudes_rtk.dtype
        )

        match self.domain:
            case "fast-time":
                sample_axis, eff_fs = self._fast_time_axis(waveform)
                baseband = _synthesize_fast_time_cube(
                    waveform,
                    amplitudes_rtk,
                    delays_rtk,
                    doppler_k,
                    tx_weights,
                    pulse_times_p,
                    sample_axis.astype(delays_rtk.dtype),
                    self.include_range_migration,
                )
            case "dechirped":
                sample_axis, eff_fs = self._fast_time_axis(waveform)
                baseband = _synthesize_dechirped_cube(
                    waveform,
                    amplitudes_rtk,
                    delays_rtk,
                    doppler_k,
                    tx_weights,
                    pulse_times_p,
                    sample_axis.astype(delays_rtk.dtype),
                    self.include_range_migration,
                    self.include_residual_video_phase,
                )
            case "fd-stepped":
                delta_f, spec_w = _resolve_fd_grid(
                    waveform, baseband_frequencies_hz, pulse_indices, amplitudes_rtk.dtype
                )
                sample_axis = delta_f
                eff_fs = (
                    waveform.bandwidth_hz
                    if self.sample_rate_hz is None
                    else self.sample_rate_hz
                )
                baseband = _synthesize_fd_stepped_cube(
                    waveform,
                    amplitudes_rtk,
                    delays_rtk,
                    doppler_k,
                    tx_weights,
                    pulse_times_p,
                    delta_f,
                    spec_w,
                    self.include_range_migration,
                )
            case _:
                assert_never(self.domain)

        desc = SignalDescription(
            sample_rate_hz=eff_fs,
            noise_power_w=0.0,
            enbw_hz=eff_fs,
            circular=True,
            gain_linear=1.0,
            is_complex=True,
        )
        return RadarEchoResult(
            baseband=baseband,
            pulse_times_s=pulse_times_p,
            sample_axis=sample_axis,
            finite=jnp.all(jnp.isfinite(baseband)),
            domain=self.domain,
            signal_description=desc,
            waveform_id=waveform.waveform_id,
            plan_id=self.plan_id,
        )

    @checked
    def synthesize(
        self,
        waveform: AbstractRadarWaveform,
        ranges_m: ArrayLike,
        range_rates_mps: ArrayLike,
        complex_amplitudes: ArrayLike,
        /,
        *,
        rx_ranges_m: ArrayLike | None = None,
        tx_steering: ArrayLike | None = None,
        rx_steering: ArrayLike | None = None,
        baseband_frequencies_hz: ArrayLike | None = None,
        key: PRNGKey | None = None,
        include_fill: bool = False,
    ) -> RadarEchoResult:
        """Synthesize coherent echoes from point-scatterer trajectories."""
        r_tx, r_rx, rdot, amps = _resolve_target_arrays(
            waveform,
            ranges_m,
            range_rates_mps,
            complex_amplitudes,
            rx_ranges_m,
            tx_steering,
            rx_steering,
        )
        real_dtype = r_tx.dtype
        complex_dtype = amps.dtype
        inv_c = jnp.asarray(1.0 / SPEED_OF_LIGHT_MPS, dtype=real_dtype)
        delays_0 = (r_tx + r_rx) * inv_c
        fc = jnp.asarray(waveform.carrier_frequency_hz, dtype=real_dtype)
        lam = jnp.asarray(waveform.wavelength_m, dtype=real_dtype)
        doppler_k = (jnp.asarray(-2.0, dtype=real_dtype) * rdot) / lam

        carrier = compensated_phasor(
            jnp.full_like(delays_0, fc), delays_0, sign=-1
        ).astype(complex_dtype)
        eff_amps = amps * carrier
        if self.apply_radar_equation:
            link_factor = math.sqrt(
                (self.transmit_power_w * self.tx_gain_linear * self.rx_gain_linear)
                / self.system_loss_linear
            ) * (waveform.wavelength_m / ((4.0 * math.pi) ** 1.5))
            r_prod = jnp.maximum(r_tx * r_rx, jnp.asarray(1.0e-12, dtype=real_dtype))
            radar_gain = (jnp.asarray(link_factor, dtype=real_dtype) / r_prod).astype(
                complex_dtype
            )
            eff_amps = eff_amps * radar_gain

        pulse_times = self.timeline.pulse_times(key=key, include_fill=include_fill)
        return self._run_domain(
            waveform,
            eff_amps,
            delays_0,
            doppler_k,
            pulse_times,
            baseband_frequencies_hz,
        )

    @checked
    def synthesize_from_paths(
        self,
        waveform: AbstractRadarWaveform,
        paths: CoherentChannelPaths,
        /,
        *,
        baseband_frequencies_hz: ArrayLike | None = None,
        key: PRNGKey | None = None,
        include_fill: bool = False,
    ) -> RadarEchoResult:
        """Synthesize coherent echoes directly from Wave 4 ``CoherentChannelPaths``."""
        valid = paths.valid_mask[None, None, :]
        zero_c = jnp.asarray(0.0 + 0.0j, dtype=paths.amplitudes.dtype)
        zero_r = jnp.asarray(0.0, dtype=paths.delays_s.dtype)
        eff_amps = jnp.where(valid, paths.amplitudes, zero_c)
        delays_0 = jnp.where(valid, paths.delays_s, zero_r)
        doppler_k = jnp.where(paths.valid_mask, paths.doppler_hz, zero_r)
        pulse_times = self.timeline.pulse_times(key=key, include_fill=include_fill)
        return self._run_domain(
            waveform,
            eff_amps,
            delays_0,
            doppler_k,
            pulse_times,
            baseband_frequencies_hz,
        )


__all__ = [
    "AbstractRadarWaveform",
    "FMCWRampKind",
    "FMCWWaveform",
    "LFMSweepDirection",
    "LFMWaveform",
    "OFDMRadarWaveform",
    "PMCWWaveform",
    "PhaseCodeFamily",
    "PhaseCodeWaveform",
    "RadarEchoResult",
    "RadarEchoSynthesisPlan",
    "RadarMIMOMode",
    "RadarSynthesisDomain",
    "RadarTimelineKind",
    "RadarTimelinePlan",
    "SPEED_OF_LIGHT_MPS",
    "SampledWaveform",
    "SteppedFMWaveform",
    "phase_code_sequence",
]
