#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable coherent and energy acoustic ray tracing with wedge diffraction.

Reuses Wave 1's deterministic path discovery (:func:`discover_wave_paths`),
Fermat stationary-path refinement (:func:`refine_fermat_paths`), and
:class:`WedgeTopology`, combining acoustic surface impedance/absorption,
ISO 9613-1 atmospheric attenuation, and Pierce/UTD acoustic barrier diffraction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._numerics._error_free import compensated_phasor
from .._strict import StrictModule
from .._trainable import NonTrainableState, ParameterOwner
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..electromagnetics.propagation._utd_po import utd_wedge_diffraction_coefficients
from ..geometry._path_discovery import (
    discover_wave_paths,
    FermatStationPlan,
    PathDiscoveryPlan,
    PathInteractionKind,
    refine_fermat_paths,
    RefinedWavePaths,
)
from ..geometry._triangle_ray import (
    prepare_triangle_ray_query,
    PreparedTriangleRayQuery,
    TriangleRayGeometryState,
    TriangleRayQueryPlan,
)
from ..geometry._wedges import extract_wedge_topology, WedgeTopology
from ..typing import Bool, checked, Complex128, Dim, Float64, Int32, parse, Scalar, Size
from ._core import AcousticMedium


type AcousticResponseMode = Literal["coherent", "energy"]
type AcousticBoundaryKind = Literal["rigid", "soft"]


class AcousticTraceStatus(IntEnum):
    """Terminal status of an acoustic ray-tracing impulse response evaluation."""

    SUCCESS = 0
    NO_VALID_PATHS = 1
    NONFINITE = 2


class AcousticPathDim(Dim, minimum=1):
    """Fixed path capacity of an acoustic ray-tracing result."""


class AcousticSampleDim(Dim, minimum=1):
    """Number of discrete time samples in an acoustic impulse response."""


def _scalar_f64_checked(
    value: ArrayLike,
    name: str,
    /,
    *,
    lower: float | None = None,
    upper: float | None = None,
    strict_lower: bool = False,
) -> Array:
    arr = jnp.asarray(value, dtype=jnp.float64)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    if isinstance(value, (int, float, np.number)) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        num = finite_real_scalar(float(value), name)
        if lower is not None:
            if strict_lower and num <= lower:
                raise ValueError(f"{name} must exceed {lower}; got {num}.")
            if not strict_lower and num < lower:
                raise ValueError(f"{name} must be at least {lower}; got {num}.")
        if upper is not None and num > upper:
            raise ValueError(f"{name} must be at most {upper}; got {num}.")
    return arr


@final
class AcousticSurfaceMaterial(StrictModule, ParameterOwner):
    """Differentiable acoustic wall absorption, scattering, and complex impedance model."""

    __strict_contract__ = True

    absorption: Float64[Scalar]
    scattering: Float64[Scalar]
    phase_shift_rad: Float64[Scalar]
    normalized_impedance_real: Float64[Scalar]
    normalized_impedance_imag: Float64[Scalar]
    use_impedance: bool = eqx.field(static=True)
    name: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        absorption: ArrayLike = 0.1,
        scattering: ArrayLike = 0.0,
        phase_shift_rad: ArrayLike = 0.0,
        normalized_impedance_real: ArrayLike = 20.0,
        normalized_impedance_imag: ArrayLike = 0.0,
        use_impedance: bool = False,
        name: str = "acoustic-surface",
    ) -> None:
        if not isinstance(use_impedance, bool):
            raise TypeError("use_impedance must be a bool.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string.")
        self.absorption = _scalar_f64_checked(
            absorption, "absorption", lower=0.0, upper=1.0
        )
        self.scattering = _scalar_f64_checked(
            scattering, "scattering", lower=0.0, upper=1.0
        )
        self.phase_shift_rad = _scalar_f64_checked(phase_shift_rad, "phase_shift_rad")
        self.normalized_impedance_real = _scalar_f64_checked(
            normalized_impedance_real,
            "normalized_impedance_real",
            lower=0.0,
            strict_lower=True,
        )
        self.normalized_impedance_imag = _scalar_f64_checked(
            normalized_impedance_imag, "normalized_impedance_imag"
        )
        self.use_impedance = use_impedance
        self.name = name.strip()

    def reflection_coefficient(self, cos_theta_i: ArrayLike = 1.0, /) -> Array:
        """Evaluate complex pressure reflection coefficient ``R(theta_i)``."""
        cos_i = jnp.clip(
            jnp.asarray(cos_theta_i, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        one = jnp.asarray(1.0, dtype=jnp.float64)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        s_clamped = jnp.clip(self.scattering, zero, one)
        spec_red = jnp.where(
            s_clamped < one,
            jnp.sqrt(jnp.maximum(one - s_clamped, jnp.asarray(1.0e-30))),
            zero,
        )
        if self.use_impedance:
            zeta = jax.lax.complex(
                self.normalized_impedance_real, self.normalized_impedance_imag
            )
            zc = zeta * cos_i.astype(jnp.complex128)
            one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
            return ((zc - one_c) / (zc + one_c)) * spec_red.astype(jnp.complex128)
        alpha = jnp.clip(self.absorption, zero, one)
        mag = (
            jnp.where(
                alpha < one,
                jnp.sqrt(
                    jnp.maximum(one - alpha, jnp.asarray(1.0e-30, dtype=jnp.float64))
                ),
                zero,
            )
            * spec_red
        )
        phasor = jax.lax.complex(
            jnp.cos(self.phase_shift_rad), jnp.sin(self.phase_shift_rad)
        )
        return jnp.broadcast_to(mag.astype(jnp.complex128) * phasor, cos_i.shape)


def iso9613_air_attenuation_np_m(
    frequency_hz: ArrayLike,
    /,
    *,
    temperature_k: ArrayLike = 293.15,
    relative_humidity_pct: ArrayLike = 50.0,
    pressure_pa: ArrayLike = 101325.0,
) -> Array:
    """ISO 9613-1 atmospheric acoustic pressure attenuation in Np/m."""
    f = jnp.maximum(jnp.asarray(frequency_hz, dtype=jnp.float64), jnp.asarray(0.0))
    t = jnp.asarray(temperature_k, dtype=jnp.float64)
    hr = jnp.asarray(relative_humidity_pct, dtype=jnp.float64)
    pa = jnp.asarray(pressure_pa, dtype=jnp.float64)

    pr = jnp.asarray(101325.0, dtype=jnp.float64)
    t0 = jnp.asarray(293.15, dtype=jnp.float64)
    t01 = jnp.asarray(273.16, dtype=jnp.float64)
    pa_ratio = pa / pr
    t_ratio = t / t0

    c_sat = jnp.asarray(-6.8346, dtype=jnp.float64) * ((t01 / t) ** 1.261) + jnp.asarray(
        4.6151, dtype=jnp.float64
    )
    h = hr * (jnp.asarray(10.0, dtype=jnp.float64) ** c_sat) / pa_ratio
    fr_o = pa_ratio * (
        jnp.asarray(24.0, dtype=jnp.float64)
        + jnp.asarray(4.04e4, dtype=jnp.float64)
        * h
        * (jnp.asarray(0.02, dtype=jnp.float64) + h)
        / (jnp.asarray(0.391, dtype=jnp.float64) + h)
    )
    fr_n = (
        pa_ratio
        * (t_ratio ** jnp.asarray(-0.5, dtype=jnp.float64))
        * (
            jnp.asarray(9.0, dtype=jnp.float64)
            + jnp.asarray(280.0, dtype=jnp.float64)
            * h
            * jnp.exp(
                jnp.asarray(-4.170, dtype=jnp.float64)
                * ((t_ratio ** jnp.asarray(-1.0 / 3.0, dtype=jnp.float64)) - 1.0)
            )
        )
    )
    f2 = f * f
    term_class = jnp.asarray(1.84e-11, dtype=jnp.float64) / pa_ratio * jnp.sqrt(t_ratio)
    term_o = (
        jnp.asarray(0.01275, dtype=jnp.float64)
        * jnp.exp(jnp.asarray(-2239.1, dtype=jnp.float64) / t)
        / (fr_o + f2 / fr_o)
    )
    term_n = (
        jnp.asarray(0.1068, dtype=jnp.float64)
        * jnp.exp(jnp.asarray(-3352.0, dtype=jnp.float64) / t)
        / (fr_n + f2 / fr_n)
    )
    alpha_db_m = (
        jnp.asarray(8.686, dtype=jnp.float64)
        * f2
        * (
            term_class
            + (t_ratio ** jnp.asarray(-2.5, dtype=jnp.float64)) * (term_o + term_n)
        )
    )
    return alpha_db_m * jnp.asarray(math.log(10.0) / 20.0, dtype=jnp.float64)


@final
class AcousticRayTracingPlan(StrictModule, NonTrainableState):
    """Configuration for scalar coherent/energy acoustic ray tracing and diffraction."""

    medium: AcousticMedium = eqx.field(static=True)
    discovery_plan: PathDiscoveryPlan
    fermat_plan: FermatStationPlan
    reference_frequency_hz: float = eqx.field(static=True)
    sample_rate_hz: float = eqx.field(static=True)
    impulse_length: int = eqx.field(static=True)
    response_mode: AcousticResponseMode = eqx.field(static=True)
    diffraction_boundary: AcousticBoundaryKind = eqx.field(static=True)
    include_los: bool = eqx.field(static=True)
    include_specular: bool = eqx.field(static=True)
    include_diffraction: bool = eqx.field(static=True)
    use_iso9613_air_attenuation: bool = eqx.field(static=True)
    temperature_k: float = eqx.field(static=True)
    relative_humidity_pct: float = eqx.field(static=True)
    pressure_pa: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        medium: AcousticMedium | None = None,
        discovery_plan: PathDiscoveryPlan = PathDiscoveryPlan(),
        fermat_plan: FermatStationPlan = FermatStationPlan(),
        reference_frequency_hz: float = 1000.0,
        sample_rate_hz: float = 16000.0,
        impulse_length: int = 4096,
        response_mode: AcousticResponseMode = "coherent",
        diffraction_boundary: AcousticBoundaryKind = "rigid",
        include_los: bool = True,
        include_specular: bool = True,
        include_diffraction: bool = True,
        use_iso9613_air_attenuation: bool = False,
        temperature_k: float = 293.15,
        relative_humidity_pct: float = 50.0,
        pressure_pa: float = 101325.0,
    ) -> None:
        med = (
            AcousticMedium(
                density_kg_m3=1.204, sound_speed_m_s=343.0, attenuation_np_m=0.0
            )
            if medium is None
            else medium
        )
        freq = positive_finite_float(reference_frequency_hz, "reference_frequency_hz")
        fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
        n_samp = positive_integer(impulse_length, "impulse_length")
        rmode = parse(response_mode, AcousticResponseMode, "response_mode")
        dbound = parse(diffraction_boundary, AcousticBoundaryKind, "diffraction_boundary")
        for fname, fval in (
            ("include_los", include_los),
            ("include_specular", include_specular),
            ("include_diffraction", include_diffraction),
            ("use_iso9613_air_attenuation", use_iso9613_air_attenuation),
        ):
            if not isinstance(fval, bool):
                raise TypeError(f"{fname} must be a bool.")
        temp = positive_finite_float(temperature_k, "temperature_k")
        rh = finite_real_scalar(relative_humidity_pct, "relative_humidity_pct")
        if rh < 0.0 or rh > 100.0:
            raise ValueError("relative_humidity_pct must lie in [0, 100].")
        press = positive_finite_float(pressure_pa, "pressure_pa")

        self.medium = med
        self.discovery_plan = discovery_plan
        self.fermat_plan = fermat_plan
        self.reference_frequency_hz = freq
        self.sample_rate_hz = fs
        self.impulse_length = n_samp
        self.response_mode = rmode
        self.diffraction_boundary = dbound
        self.include_los = include_los
        self.include_specular = include_specular
        self.include_diffraction = include_diffraction
        self.use_iso9613_air_attenuation = use_iso9613_air_attenuation
        self.temperature_k = temp
        self.relative_humidity_pct = rh
        self.pressure_pa = press
        self.plan_id = canonical_fingerprint(
            {
                "kind": "acoustic-ray-tracing-plan",
                "sound_speed": med.sound_speed_m_s,
                "density": med.density_kg_m3,
                "attenuation": med.attenuation_np_m,
                "discovery_id": discovery_plan.plan_id,
                "fermat_id": fermat_plan.plan_id,
                "reference_frequency_hz": freq,
                "sample_rate_hz": fs,
                "impulse_length": n_samp,
                "response_mode": rmode,
                "diffraction_boundary": dbound,
                "include_los": include_los,
                "include_specular": include_specular,
                "include_diffraction": include_diffraction,
                "use_iso9613_air_attenuation": use_iso9613_air_attenuation,
                **(
                    {
                        "temperature_k": temp,
                        "relative_humidity_pct": rh,
                        "pressure_pa": press,
                    }
                    if use_iso9613_air_attenuation
                    else {}
                ),
            }
        )


@final
class AcousticImpulseResponseResult(StrictModule, NonTrainableState):
    """Differentiable acoustic path list, discrete RIR, Schroeder EDC, and RT60 estimate."""

    __strict_contract__ = True

    path_amplitudes: Complex128[AcousticPathDim]
    path_delays_s: Float64[AcousticPathDim]
    path_lengths_m: Float64[AcousticPathDim]
    valid_mask: Bool[AcousticPathDim]
    bounce_counts: Int32[AcousticPathDim]
    impulse_response: Float64[AcousticSampleDim]
    energy_decay_curve_db: Float64[AcousticSampleDim]
    estimated_rt60_s: Float64[Scalar]
    reference_frequency_hz: Float64[Scalar]
    sample_rate_hz: Float64[Scalar]
    status: Int32[Scalar]
    max_paths: Size[AcousticPathDim] = eqx.field(static=True)
    impulse_length: Size[AcousticSampleDim] = eqx.field(static=True)

    def frequency_response(self, frequencies_hz: ArrayLike, /) -> Array:
        """Synthesize coherent complex acoustic transfer function ``H(f)`` in ``exp(-i omega t)``."""
        freqs = jnp.asarray(frequencies_hz, dtype=jnp.float64)
        if freqs.ndim != 1 or freqs.shape[0] < 1:
            raise ValueError("frequencies_hz must be a non-empty 1D array.")

        def response(frequency: Array) -> Array:
            phase = compensated_phasor(
                frequency - self.reference_frequency_hz, self.path_delays_s, sign=1
            )
            return jnp.sum(self.path_amplitudes * phase)

        return jax.lax.map(response, freqs)


class _AcousticMaterialBank(StrictModule):
    absorption: Array
    scattering: Array
    phase_shift: Array
    z_real: Array
    z_imag: Array
    use_impedance: Array


def _stack_acoustic_materials(
    materials: tuple[AcousticSurfaceMaterial, ...], /
) -> _AcousticMaterialBank:
    return _AcousticMaterialBank(
        absorption=jnp.stack([m.absorption for m in materials]),
        scattering=jnp.stack([m.scattering for m in materials]),
        phase_shift=jnp.stack([m.phase_shift_rad for m in materials]),
        z_real=jnp.stack([m.normalized_impedance_real for m in materials]),
        z_imag=jnp.stack([m.normalized_impedance_imag for m in materials]),
        use_impedance=jnp.asarray([m.use_impedance for m in materials], dtype=jnp.bool_),
    )


def _eval_acoustic_reflection(
    bank: _AcousticMaterialBank, mat_idx: Array, cos_i: Array, /
) -> Array:
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)
    one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    s = jnp.clip(bank.scattering[mat_idx], zero, one)
    spec_red = jnp.where(s < one, jnp.sqrt(jnp.maximum(one - s, tiny)), zero)

    alpha = jnp.clip(bank.absorption[mat_idx], zero, one)
    mag = (
        jnp.where(alpha < one, jnp.sqrt(jnp.maximum(one - alpha, tiny)), zero) * spec_red
    )
    phi = bank.phase_shift[mat_idx]
    r_abs = mag.astype(jnp.complex128) * jax.lax.complex(jnp.cos(phi), jnp.sin(phi))

    zeta = jax.lax.complex(bank.z_real[mat_idx], bank.z_imag[mat_idx])
    zc = zeta * jnp.clip(cos_i, zero, one).astype(jnp.complex128)
    r_imp = ((zc - one_c) / (zc + one_c)) * spec_red.astype(jnp.complex128)
    return jnp.where(bank.use_impedance[mat_idx], r_imp, r_abs)


def _normalize3(vec: Array, /) -> Array:
    norm = jnp.sqrt(
        jnp.maximum(
            jnp.sum(vec * vec, axis=-1, keepdims=True),
            jnp.asarray(1.0e-30, dtype=jnp.float64),
        )
    )
    return vec / norm


def _safe_arctan2(y: Array, x: Array, /) -> Array:
    """Differentiable ``arctan2`` with zero gradient at ``(0, 0)``."""
    nz = (x * x + y * y) > jnp.asarray(1.0e-30, dtype=jnp.float64)
    safe_x = jnp.where(nz, x, jnp.asarray(1.0, dtype=jnp.float64))
    safe_y = jnp.where(nz, y, jnp.asarray(0.0, dtype=jnp.float64))
    return jnp.where(nz, jnp.arctan2(safe_y, safe_x), jnp.asarray(0.0, dtype=jnp.float64))


def _pierce_utd_scalar_diffraction(
    d_in: Array,
    d_out: Array,
    edge_axis: Array,
    normal_zero: Array,
    n_factor: Array,
    s_prime: Array,
    s_dist: Array,
    wavenumber: Array,
    boundary: AcousticBoundaryKind,
    /,
) -> Array:
    """Pierce/Kouyoumjian-Pathak scalar acoustic wedge diffraction coefficient."""
    e_hat = _normalize3(edge_axis)
    n0_hat = _normalize3(normal_zero)
    t0_hat = _normalize3(jnp.cross(n0_hat, e_hat))
    cos_b0 = jnp.dot(d_in, e_hat)
    sin_b0 = jnp.sqrt(
        jnp.maximum(
            jnp.asarray(1.0, dtype=jnp.float64) - cos_b0 * cos_b0,
            jnp.asarray(1.0e-12, dtype=jnp.float64),
        )
    )
    u_p = _normalize3(-d_in + cos_b0 * e_hat)
    u_o = _normalize3(d_out - jnp.dot(d_out, e_hat) * e_hat)
    two_pi = jnp.asarray(2.0 * math.pi, dtype=jnp.float64)
    phi_p = jnp.mod(_safe_arctan2(jnp.dot(u_p, n0_hat), jnp.dot(u_p, t0_hat)), two_pi)
    phi = jnp.mod(_safe_arctan2(jnp.dot(u_o, n0_hat), jnp.dot(u_o, t0_hat)), two_pi)
    sp = jnp.maximum(s_prime, jnp.asarray(1.0e-12, dtype=jnp.float64))
    sd = jnp.maximum(s_dist, jnp.asarray(1.0e-12, dtype=jnp.float64))
    l_param = (sp * sd / (sp + sd)) * (sin_b0 * sin_b0)
    d_soft, d_hard = utd_wedge_diffraction_coefficients(
        phi,
        phi_p,
        n_factor,
        wavenumber,
        l_param,
        sin_beta0=sin_b0,
        r0_soft=-1.0,
        rn_soft=-1.0,
        r0_hard=1.0,
        rn_hard=1.0,
        formulation="weight-free",
    )
    match boundary:
        case "rigid":
            return d_hard
        case "soft":
            return d_soft
        case _ as unreachable:
            assert_never(unreachable)


def _synthesize_rir_and_edc(
    amplitudes: Array,
    delays_s: Array,
    valid: Array,
    plan: AcousticRayTracingPlan,
    /,
) -> tuple[Array, Array, Array]:
    """Synthesize discrete impulse response, Schroeder EDC (dB), and RT60 estimate."""
    n_samp = plan.impulse_length
    fs = jnp.asarray(plan.sample_rate_hz, dtype=jnp.float64)
    t_grid = jnp.arange(n_samp, dtype=jnp.float64) / fs

    match plan.response_mode:
        case "coherent":
            # Inverse transform of the frozen positive-frequency pressure gain
            # and its conjugate at negative frequencies, over the Nyquist band.
            real_gain = jnp.where(valid, jnp.real(amplitudes), 0.0)
            imag_gain = jnp.where(valid, jnp.imag(amplitudes), 0.0)

            def pressure(time_s: Array) -> Array:
                x = fs * (time_s - delays_s)
                quadrature = (math.pi / 2.0) * x * jnp.sinc(0.5 * x) ** 2
                return jnp.sum(real_gain * jnp.sinc(x) + imag_gain * quadrature)

            rir = jax.lax.map(pressure, t_grid)
            energy_seq = rir * rir
        case "energy":
            # Linear-binned energy impulse response (|p|^2).
            idx_f = delays_s * fs
            idx0 = jnp.floor(idx_f).astype(jnp.int32)
            frac = idx_f - idx0.astype(jnp.float64)
            p_energy = jnp.where(valid, jnp.abs(amplitudes) ** 2, jnp.asarray(0.0))
            in0 = (idx0 >= 0) & (idx0 < n_samp)
            in1 = (idx0 + 1 >= 0) & (idx0 + 1 < n_samp)
            rir = jnp.zeros((n_samp,), dtype=jnp.float64)
            rir = rir.at[jnp.clip(idx0, 0, n_samp - 1)].add(
                jnp.where(in0, p_energy * (1.0 - frac), 0.0)
            )
            rir = rir.at[jnp.clip(idx0 + 1, 0, n_samp - 1)].add(
                jnp.where(in1, p_energy * frac, 0.0)
            )
            energy_seq = rir
        case _ as unreachable:
            assert_never(unreachable)

    # Schroeder backward integration for Energy Decay Curve (EDC) in dB.
    rev_cumsum = jnp.cumsum(energy_seq[::-1])[::-1]
    total_energy = jnp.maximum(rev_cumsum[0], jnp.asarray(1.0e-30, dtype=jnp.float64))
    edc_lin = jnp.maximum(
        rev_cumsum / total_energy, jnp.asarray(1.0e-12, dtype=jnp.float64)
    )
    edc_db = jnp.asarray(10.0, dtype=jnp.float64) * jnp.log10(edc_lin)

    # Robust linear-regression RT60 estimate over [-5 dB, -25 dB] (T20) or active decay window.
    in_t20 = (edc_db <= jnp.asarray(-5.0)) & (edc_db >= jnp.asarray(-25.0))
    fallback_win = (edc_db < jnp.asarray(-0.5)) & (edc_db > jnp.asarray(-50.0))
    use_mask = jnp.where(jnp.sum(in_t20) >= jnp.int32(2), in_t20, fallback_win)
    w = use_mask.astype(jnp.float64)
    w_sum = jnp.maximum(jnp.sum(w), jnp.asarray(1.0, dtype=jnp.float64))
    t_mean = jnp.sum(w * t_grid) / w_sum
    y_mean = jnp.sum(w * edc_db) / w_sum
    num = jnp.sum(w * (t_grid - t_mean) * (edc_db - y_mean))
    den = jnp.sum(w * (t_grid - t_mean) ** 2)
    valid_fit = (
        (jnp.sum(use_mask) >= jnp.int32(2)) & (den > jnp.asarray(1.0e-20)) & (num < 0.0)
    )
    slope = jnp.where(
        valid_fit, num / jnp.where(valid_fit, den, jnp.asarray(1.0)), jnp.asarray(-1.0)
    )
    rt60 = jnp.where(
        valid_fit, jnp.asarray(-60.0, dtype=jnp.float64) / slope, jnp.asarray(0.0)
    )
    return rir, edc_db, rt60


def _bind_acoustic_materials(
    materials: Sequence[AcousticSurfaceMaterial],
    face_material_ids: ArrayLike,
    triangle_count: int,
    /,
) -> tuple[_AcousticMaterialBank, Array]:
    mats = tuple(materials)
    if not mats:
        raise ValueError("At least one AcousticSurfaceMaterial is required.")
    for item in mats:
        if not isinstance(item, AcousticSurfaceMaterial):
            raise TypeError(
                f"materials entries must be AcousticSurfaceMaterial; got {type(item).__name__}."
            )
    ids = jnp.asarray(face_material_ids)
    if not jnp.issubdtype(ids.dtype, jnp.integer):
        raise TypeError("face_material_ids must contain integer indices.")
    if ids.shape != (triangle_count,):
        raise ValueError(
            f"face_material_ids must have shape ({triangle_count},); got {ids.shape}."
        )
    ids = eqx.error_if(
        ids,
        jnp.any((ids < 0) | (ids >= len(mats))),
        "face_material_ids must index a declared acoustic material.",
    )
    return _stack_acoustic_materials(mats), ids.astype(jnp.int32)


def _resolve_acoustic_paths(
    prepared: PreparedTriangleRayQuery,
    face_material_ids: Array,
    source_position: ArrayLike,
    receiver_position: ArrayLike,
    plan: AcousticRayTracingPlan,
    wedges: WedgeTopology | None,
    geometry: TriangleRayGeometryState | None,
    refined_paths: RefinedWavePaths | None,
    /,
) -> tuple[WedgeTopology, RefinedWavePaths]:
    if wedges is None:
        tris = np.asarray(prepared.triangles, dtype=np.int32)
        vertices = np.zeros((prepared.vertex_count, 3), dtype=np.float64)
        vertices[tris] = np.asarray(
            prepared.reference_geometry.triangle_vertices, dtype=np.float64
        )
        wedges, _ = extract_wedge_topology(
            vertices, tris, face_material_ids=face_material_ids
        )
    if refined_paths is None:
        candidates = discover_wave_paths(
            prepared,
            source_position,
            receiver_position,
            plan.discovery_plan,
            wedges=wedges,
            geometry=geometry,
        )
        refined_paths = refine_fermat_paths(
            candidates,
            prepared,
            source_position,
            receiver_position,
            plan.fermat_plan,
            geometry=geometry,
            wedges=wedges,
        )
    return wedges, refined_paths


@checked
def trace_acoustic_impulse_response(
    mesh: PreparedTriangleRayQuery | TriangleRayQueryPlan,
    materials: Sequence[AcousticSurfaceMaterial],
    face_material_ids: ArrayLike,
    source_position: ArrayLike,
    receiver_position: ArrayLike,
    plan: AcousticRayTracingPlan,
    /,
    *,
    wedges: WedgeTopology | None = None,
    geometry: TriangleRayGeometryState | None = None,
    refined_paths: RefinedWavePaths | None = None,
) -> AcousticImpulseResponseResult:
    """Trace scalar coherent/energy acoustic impulse response with UTD barrier diffraction."""
    prepared = (
        prepare_triangle_ray_query(mesh)
        if isinstance(mesh, TriangleRayQueryPlan)
        else mesh
    )
    bank, mat_ids_arr = _bind_acoustic_materials(
        materials, face_material_ids, prepared.triangle_count
    )
    wedges_, refined = _resolve_acoustic_paths(
        prepared,
        mat_ids_arr,
        source_position,
        receiver_position,
        plan,
        wedges,
        geometry,
        refined_paths,
    )
    freq = jnp.asarray(plan.reference_frequency_hz, dtype=jnp.float64)
    c_sound = jnp.asarray(plan.medium.sound_speed_m_s, dtype=jnp.float64)
    k_num = jnp.asarray(2.0 * math.pi, dtype=jnp.float64) * freq / c_sound
    alpha_air = jnp.asarray(plan.medium.attenuation_np_m, dtype=jnp.float64)
    if plan.use_iso9613_air_attenuation:
        alpha_air = alpha_air + iso9613_air_attenuation_np_m(
            freq,
            temperature_k=plan.temperature_k,
            relative_humidity_pct=plan.relative_humidity_pct,
            pressure_pa=plan.pressure_pa,
        )

    if wedges_.edge_count > 0:
        e_axes = wedges_.edge_axis
        e_n0 = wedges_.normal_zero
        e_nfac = wedges_.exterior_wedge_factor
    else:
        e_axes = jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64)
        e_n0 = jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64)
        e_nfac = jnp.asarray([2.0], dtype=jnp.float64)

    mb = refined.max_bounces

    def _eval_one(
        normals: Array,
        path_len: Array,
        seg_lens: Array,
        seg_dirs: Array,
        f_idx: Array,
        e_idx: Array,
        kinds: Array,
        bcount: Array,
        valid: Array,
        vis_w: Array,
    ) -> tuple[Array, Array, Array]:
        def _step(k_i: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            gain, ok = carry
            active = valid & (k_i < bcount)
            kind = kinds[k_i]
            is_spec = kind == jnp.int32(int(PathInteractionKind.SPECULAR))
            is_diff = kind == jnp.int32(int(PathInteractionKind.DIFFRACTION))
            unit_x = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
            unit_y = jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64)
            unit_z = jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64)
            d_in = jnp.where(active, seg_dirs[k_i], unit_x)
            d_out = jnp.where(active, seg_dirs[k_i + jnp.int32(1)], unit_y)
            n_vec = jnp.where(active, normals[k_i], unit_z)
            cos_i = jnp.abs(jnp.dot(d_in, n_vec))
            safe_f = jnp.clip(
                f_idx[k_i], jnp.int32(0), jnp.int32(prepared.triangle_count - 1)
            )
            r_spec = _eval_acoustic_reflection(bank, mat_ids_arr[safe_f], cos_i)

            safe_e = jnp.clip(e_idx[k_i], jnp.int32(0), jnp.int32(e_axes.shape[0] - 1))
            diff_active = active & is_diff
            d_in_d = jnp.where(diff_active, d_in, unit_x)
            d_out_d = jnp.where(diff_active, d_out, unit_y)
            d_utd = _pierce_utd_scalar_diffraction(
                d_in_d,
                d_out_d,
                e_axes[safe_e],
                e_n0[safe_e],
                e_nfac[safe_e],
                seg_lens[k_i],
                seg_lens[k_i + jnp.int32(1)],
                k_num,
                plan.diffraction_boundary,
            )
            enabled = (is_spec & jnp.asarray(plan.include_specular)) | (
                is_diff & jnp.asarray(plan.include_diffraction)
            )
            factor = jnp.where(
                is_spec,
                r_spec,
                jnp.where(is_diff, d_utd, jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)),
            )
            return jnp.where(active, gain * factor, gain), ok & ((~active) | enabled)

        initial = (jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128), jnp.asarray(True))
        # Even an empty fori_loop traces its body; a zero-bounce chain has no slots.
        coeff, bounces_ok = jax.lax.fori_loop(0, mb, _step, initial) if mb else initial
        is_los = bcount == jnp.int32(0)
        path_ok = (
            valid
            & bounces_ok
            & ((~is_los) | jnp.asarray(plan.include_los))
            & (path_len > jnp.asarray(1.0e-12))
        )
        is_single_diff = (
            (bcount == jnp.int32(1))
            & (kinds[0] == jnp.int32(int(PathInteractionKind.DIFFRACTION)))
            if mb > 0
            else jnp.asarray(False)
        )
        safe_len = jnp.where(path_ok, path_len, jnp.asarray(1.0, dtype=jnp.float64))
        if mb > 0:
            sp = jnp.maximum(seg_lens[0], jnp.asarray(1.0e-12))
            sd = jnp.maximum(seg_lens[1], jnp.asarray(1.0e-12))
            spread_diff = jnp.asarray(1.0, dtype=jnp.float64) / jnp.sqrt(
                sp * sd * (sp + sd)
            )
        else:
            spread_diff = jnp.asarray(1.0, dtype=jnp.float64) / safe_len
        spread = jnp.where(
            is_single_diff, spread_diff, jnp.asarray(1.0, dtype=jnp.float64) / safe_len
        )
        delay = path_len / c_sound
        air_loss = jnp.exp(-alpha_air * path_len)
        amp = coeff * (
            spread * air_loss * vis_w / jnp.asarray(4.0 * math.pi, dtype=jnp.float64)
        ).astype(jnp.complex128)
        amp = jnp.where(path_ok, amp, jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
        delay = jnp.where(path_ok, delay, jnp.asarray(0.0, dtype=jnp.float64))
        return amp, delay, path_ok

    gains, delays, valid_out = jax.vmap(_eval_one)(
        refined.normals,
        refined.path_lengths,
        refined.segment_lengths,
        refined.segment_directions,
        refined.face_indices,
        refined.edge_indices,
        refined.interaction_kinds,
        refined.bounce_counts,
        refined.valid_mask,
        refined.visibility_weights,
    )
    rir, edc_db, rt60 = _synthesize_rir_and_edc(gains, delays, valid_out, plan)
    amps = gains * compensated_phasor(freq, delays, sign=1)
    finite = jnp.all(jnp.isfinite(amps)) & jnp.all(jnp.isfinite(rir))
    status = jnp.where(
        ~finite,
        jnp.int32(int(AcousticTraceStatus.NONFINITE)),
        jnp.where(
            jnp.any(valid_out),
            jnp.int32(int(AcousticTraceStatus.SUCCESS)),
            jnp.int32(int(AcousticTraceStatus.NO_VALID_PATHS)),
        ),
    )
    return AcousticImpulseResponseResult(
        path_amplitudes=amps,
        path_delays_s=delays,
        path_lengths_m=jnp.where(valid_out, refined.path_lengths, jnp.asarray(0.0)),
        valid_mask=valid_out,
        bounce_counts=refined.bounce_counts,
        impulse_response=rir,
        energy_decay_curve_db=edc_db,
        estimated_rt60_s=rt60,
        reference_frequency_hz=freq,
        sample_rate_hz=jnp.asarray(plan.sample_rate_hz, dtype=jnp.float64),
        status=status,
        max_paths=refined.max_paths,
        impulse_length=plan.impulse_length,
    )


__all__ = [
    "AcousticBoundaryKind",
    "AcousticImpulseResponseResult",
    "AcousticPathDim",
    "AcousticRayTracingPlan",
    "AcousticResponseMode",
    "AcousticSampleDim",
    "AcousticSurfaceMaterial",
    "AcousticTraceStatus",
    "iso9613_air_attenuation_np_m",
    "trace_acoustic_impulse_response",
]
