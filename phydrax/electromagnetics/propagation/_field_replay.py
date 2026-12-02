#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Coherent polarized wave-path field replay, CIR/taps/CFR synthesis, and sensing RCS.

Replays Wave 1 :class:`RefinedWavePaths` with exact 3D polarimetric dyadic and
carried 2x2 Jones transport in ``exp(-i omega t)`` convention:

- Exact thin-slab lossy Fresnel reflections/transmissions (with roughness and
  Degli-Esposti specular scaling);
- Exact Kouyoumjian-Pathak / impedance-wedge UTD edge diffraction with
  astigmatic spreading ``1 / sqrt(s * s' * (s + s'))``;
- Error-free carrier phasors via ``phydrax._numerics.compensated_phasor``;
- Multi-bounce rigid/moving scatterer Doppler ``f_D = (1/lambda) sum v_k . (u_out - u_in)``;
- Exact Lorentz electromagnetic reciprocity ``H_AB == H_BA^T`` across arbitrary
  multi-bounce paths, diffraction wedges, polarizations, and antenna arrays;
- Physical Optics target RCS path synthesis and channel path concatenation.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._error_free import compensated_phasor, PhasorSign
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...ein import contract
from ...geometry._path_discovery import (
    discover_wave_paths,
    FermatStationPlan,
    PathDiscoveryPlan,
    PathInteractionKind,
    refine_fermat_paths,
    RefinedWavePaths,
)
from ...geometry._triangle_ray import (
    intersect_triangle_rays,
    TriangleRayGeometryState,
    TriangleRayIntersectionStatus,
)
from ...typing import (
    Bool,
    checked,
    Complex128,
    ConvertibleToArray,
    Dim,
    Float64,
    Int32,
    parse,
    Scalar,
    Size,
)
from ._materials import (
    _airy_thin_slab,
    _passive_sqrt,
    RFMaterialSpec,
    roughness_attenuation_factor,
    SPEED_OF_LIGHT_M_S,
    VACUUM_PERMITTIVITY_F_M,
)
from ._scene import PropagationScene, TransceiverPlacement
from ._utd_po import (
    evaluate_physical_optics_triangle,
    utd_wedge_diffraction_coefficients,
    UTDFormulation,
)


class PropagationStatus(IntEnum):
    """Fail-closed status of a coherent channel replay or sensing solve."""

    SUCCESS = 0
    NO_VALID_PATHS = 1
    TRUNCATED = 2
    NONFINITE = 3
    RAY_QUERY_FAILED = 4


class RxElemDim(Dim, minimum=1):
    """Number of receiver antenna elements."""


class TxElemDim(Dim, minimum=1):
    """Number of transmitter antenna elements."""


class ChannelPathDim(Dim, minimum=1):
    """Fixed path capacity of a coherent channel result."""


class ChannelBounceDim(Dim, minimum=0):
    """Fixed bounce capacity of a coherent channel result."""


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


def _transverse_frame(direction: Array, /) -> tuple[Array, Array]:
    """Right-handed orthonormal frame ``(e1, e2)`` with ``e1 x e2 = direction``."""
    d = _normalize3(direction)
    ref = jnp.where(
        jnp.abs(d[..., 2:3]) < jnp.asarray(0.9, dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64), d.shape),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64), d.shape),
    )
    e1 = _normalize3(jnp.cross(ref, d))
    e2 = _normalize3(jnp.cross(d, e1))
    return e1, e2


def _safe_unit_cross(a: Array, b: Array, fallback: Array, /) -> Array:
    raw = jnp.cross(a, b)
    n2 = jnp.sum(raw * raw, axis=-1, keepdims=True)
    ok = n2 > jnp.asarray(1.0e-24, dtype=a.dtype)
    safe_n = jnp.sqrt(jnp.where(ok, n2, jnp.asarray(1.0, dtype=a.dtype)))
    return jnp.where(ok, raw / safe_n, fallback)


@final
class CoherentFieldReplayPlan(StrictModule, NonTrainableState):
    """Configuration for coherent polarized EM field replay."""

    frequency_hz: float = eqx.field(static=True)
    utd_formulation: UTDFormulation = eqx.field(static=True)
    include_los: bool = eqx.field(static=True)
    include_specular: bool = eqx.field(static=True)
    include_diffraction: bool = eqx.field(static=True)
    include_transmission: bool = eqx.field(static=True)
    include_ris: bool = eqx.field(static=True)
    apply_roughness: bool = eqx.field(static=True)
    apply_scattering_reduction: bool = eqx.field(static=True)
    single_interface_fresnel: bool = eqx.field(static=True)
    synthetic_array: bool | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        frequency_hz: float,
        /,
        *,
        utd_formulation: UTDFormulation = "exact-weights",
        include_los: bool = True,
        include_specular: bool = True,
        include_diffraction: bool = True,
        include_transmission: bool = True,
        include_ris: bool = True,
        apply_roughness: bool = True,
        apply_scattering_reduction: bool = True,
        single_interface_fresnel: bool = False,
        synthetic_array: bool | None = None,
    ) -> None:
        freq = positive_finite_float(frequency_hz, "frequency_hz")
        utd = parse(utd_formulation, UTDFormulation, "utd_formulation")
        flags = (
            ("include_los", include_los),
            ("include_specular", include_specular),
            ("include_diffraction", include_diffraction),
            ("include_transmission", include_transmission),
            ("include_ris", include_ris),
            ("apply_roughness", apply_roughness),
            ("apply_scattering_reduction", apply_scattering_reduction),
            ("single_interface_fresnel", single_interface_fresnel),
        )
        for fname, fval in flags:
            if not isinstance(fval, bool):
                raise TypeError(f"{fname} must be a bool.")
        if synthetic_array is not None and not isinstance(synthetic_array, bool):
            raise TypeError("synthetic_array must be a bool or None.")
        self.frequency_hz = freq
        self.utd_formulation = utd
        self.include_los = include_los
        self.include_specular = include_specular
        self.include_diffraction = include_diffraction
        self.include_transmission = include_transmission
        self.include_ris = include_ris
        self.apply_roughness = apply_roughness
        self.apply_scattering_reduction = apply_scattering_reduction
        self.single_interface_fresnel = single_interface_fresnel
        self.synthetic_array = synthetic_array
        self.plan_id = canonical_fingerprint(
            {
                "kind": "coherent-field-replay-plan",
                "frequency_hz": freq,
                "utd_formulation": utd,
                "include_los": include_los,
                "include_specular": include_specular,
                "include_diffraction": include_diffraction,
                "include_transmission": include_transmission,
                "include_ris": include_ris,
                "apply_roughness": apply_roughness,
                "apply_scattering_reduction": apply_scattering_reduction,
                "single_interface_fresnel": single_interface_fresnel,
                "synthetic_array": synthetic_array,
            }
        )


@final
class CoherentChannelPaths(StrictModule, NonTrainableState):
    """Differentiable coherent multi-antenna channel paths with CIR, taps, and CFR views."""

    __strict_contract__ = True

    amplitudes: Complex128[RxElemDim, TxElemDim, ChannelPathDim]
    delays_s: Float64[RxElemDim, TxElemDim, ChannelPathDim]
    doppler_hz: Float64[ChannelPathDim]
    path_lengths_m: Float64[ChannelPathDim]
    jones_matrices: Complex128[ChannelPathDim, Literal[2], Literal[2]]
    departure_directions: Float64[ChannelPathDim, Literal[3]]
    arrival_directions: Float64[ChannelPathDim, Literal[3]]
    valid_mask: Bool[ChannelPathDim]
    bounce_counts: Int32[ChannelPathDim]
    interaction_kinds: Int32[ChannelPathDim, ChannelBounceDim]
    carrier_frequency_hz: Float64[Scalar]
    status: Int32[Scalar]
    num_rx: Size[RxElemDim] = eqx.field(static=True)
    num_tx: Size[TxElemDim] = eqx.field(static=True)
    max_paths: Size[ChannelPathDim] = eqx.field(static=True)
    max_bounces: Size[ChannelBounceDim] = eqx.field(static=True)

    def _effective_delays(self, normalize_delays: bool, /) -> Array:
        if not isinstance(normalize_delays, bool):
            raise TypeError("normalize_delays must be a bool.")
        if not normalize_delays:
            return self.delays_s
        inf_val = jnp.asarray(jnp.inf, dtype=jnp.float64)
        masked = jnp.where(self.valid_mask[None, None, :], self.delays_s, inf_val)
        min_d = jnp.min(masked)
        min_d = jnp.where(jnp.isfinite(min_d), min_d, jnp.asarray(0.0, dtype=jnp.float64))
        return jnp.where(
            self.valid_mask[None, None, :],
            self.delays_s - min_d,
            jnp.asarray(0.0, dtype=jnp.float64),
        )

    def _doppler_shifted_amplitudes(self, time_s: ArrayLike, /) -> Array:
        t = jnp.asarray(time_s, dtype=jnp.float64)
        shift = compensated_phasor(self.doppler_hz, t, sign=1)
        return self.amplitudes * shift[None, None, :]

    def to_cir(
        self,
        *,
        normalize_delays: bool = False,
        time_s: ArrayLike = 0.0,
    ) -> tuple[Array, Array]:
        """Return baseband-equivalent CIR tuple ``(amplitudes, delays_s)``."""
        amps = self._doppler_shifted_amplitudes(time_s)
        delays = self._effective_delays(normalize_delays)
        return amps, delays

    def to_taps(
        self,
        bandwidth_hz: float,
        l_min: int,
        l_max: int,
        *,
        sampling_frequency_hz: float | None = None,
        normalize_delays: bool = False,
        time_s: ArrayLike = 0.0,
    ) -> Array:
        """Synthesize discrete bandlimited sinc-sampled channel taps ``(R, T, L)``."""
        bw = positive_finite_float(bandwidth_hz, "bandwidth_hz")
        fs = (
            bw
            if sampling_frequency_hz is None
            else positive_finite_float(sampling_frequency_hz, "sampling_frequency_hz")
        )
        if (
            isinstance(l_min, bool)
            or isinstance(l_max, bool)
            or not (
                isinstance(l_min, (int, np.integer))
                and isinstance(l_max, (int, np.integer))
            )
        ):
            raise TypeError("l_min and l_max must be integers.")
        lo, hi = int(l_min), int(l_max)
        if hi < lo:
            raise ValueError("l_max must be at least l_min.")
        amps, delays = self.to_cir(normalize_delays=normalize_delays, time_s=time_s)
        lags = jnp.arange(lo, hi + 1, dtype=jnp.float64) / jnp.asarray(
            fs, dtype=jnp.float64
        )
        # arg shape: (R, T, P, L)
        arg = jnp.asarray(bw, dtype=jnp.float64) * (
            lags[None, None, None, :] - delays[..., None]
        )
        kernel = jnp.sinc(arg).astype(jnp.complex128)
        return contract("rtp,rtpl->rtl", amps, kernel)

    def to_cfr(
        self,
        frequencies_hz: ArrayLike,
        *,
        normalize_delays: bool = False,
        time_s: ArrayLike = 0.0,
        relative_to_carrier: bool = True,
        phasor_sign: PhasorSign = 1,
    ) -> Array:
        """Synthesize wideband channel frequency response ``(R, T, F)`` via ``compensated_phasor``."""
        if not isinstance(relative_to_carrier, bool):
            raise TypeError("relative_to_carrier must be a bool.")
        freqs = jnp.asarray(frequencies_hz, dtype=jnp.float64)
        if freqs.ndim != 1 or freqs.shape[0] < 1:
            raise ValueError("frequencies_hz must be a non-empty 1D array.")
        amps, delays = self.to_cir(normalize_delays=normalize_delays, time_s=time_s)
        delta_f = freqs if relative_to_carrier else freqs - self.carrier_frequency_hz
        # phasors shape: (R, T, P, F)
        phasors = compensated_phasor(
            delta_f[None, None, None, :], delays[..., None], sign=phasor_sign
        )
        return contract("rtp,rtpf->rtf", amps, phasors)

    def narrowband_channel_matrix(self, *, time_s: ArrayLike = 0.0) -> Array:
        """Return coherent narrowband MIMO matrix ``H[r, t] = sum_p a_{r,t,p}``."""
        amps = self._doppler_shifted_amplitudes(time_s)
        return jnp.sum(amps, axis=-1)


class _MaterialBank(StrictModule):
    """Stacked differentiable material parameter arrays for vectorized bounce replay."""

    a: Array
    b: Array
    c: Array
    d: Array
    thickness: Array
    scattering: Array
    roughness: Array
    is_pec: Array
    rough_mode_code: Array  # 0=none, 1=ament, 2=miller-brown


def _stack_materials(materials: tuple[RFMaterialSpec, ...], /) -> _MaterialBank:
    mode_map = {"none": 0, "ament": 1, "miller-brown": 2}
    return _MaterialBank(
        a=jnp.stack([m.permittivity_a for m in materials]),
        b=jnp.stack([m.permittivity_b for m in materials]),
        c=jnp.stack([m.conductivity_c for m in materials]),
        d=jnp.stack([m.conductivity_d for m in materials]),
        thickness=jnp.stack([m.thickness_m for m in materials]),
        scattering=jnp.stack([m.scattering_coefficient for m in materials]),
        roughness=jnp.stack([m.roughness_rms_m for m in materials]),
        is_pec=jnp.asarray([m.is_pec for m in materials], dtype=jnp.bool_),
        rough_mode_code=jnp.asarray(
            [mode_map[m.roughness_model] for m in materials], dtype=jnp.int32
        ),
    )


def _eval_bank_fresnel(
    bank: _MaterialBank,
    mat_idx: Array,
    frequency_hz: Array,
    cos_i: Array,
    plan: CoherentFieldReplayPlan,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Differentiable stacked-material Fresnel evaluation for one bounce."""
    a = bank.a[mat_idx]
    b = bank.b[mat_idx]
    c = bank.c[mat_idx]
    d = bank.d[mat_idx]
    thick = bank.thickness[mat_idx]
    s_coeff = bank.scattering[mat_idx]
    sigma_h = bank.roughness[mat_idx]
    is_pec = bank.is_pec[mat_idx]
    rmode = bank.rough_mode_code[mat_idx]

    f_ghz = frequency_hz * jnp.asarray(1.0e-9, dtype=jnp.float64)
    eps_r = a * (f_ghz**b)
    sigma = c * (f_ghz**d)
    omega = jnp.asarray(2.0 * math.pi, dtype=jnp.float64) * frequency_hz
    eps_i = sigma / (omega * jnp.asarray(VACUUM_PERMITTIVITY_F_M, dtype=jnp.float64))
    eps_c = jax.lax.complex(eps_r, eps_i)
    n1 = _passive_sqrt(eps_c)
    n0 = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    cos_clamped = jnp.clip(
        cos_i, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)
    )
    r_s_d, r_p_d, t_s_d, t_p_d = _airy_thin_slab(
        n0, n1, n0, cos_clamped, frequency_hz, thick, plan.single_interface_fresnel
    )
    r_s = jnp.where(is_pec, jnp.asarray(-1.0 + 0.0j, dtype=jnp.complex128), r_s_d)
    r_p = jnp.where(is_pec, jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128), r_p_d)
    t_s = jnp.where(is_pec, jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128), t_s_d)
    t_p = jnp.where(is_pec, jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128), t_p_d)

    if plan.apply_roughness:
        r_ament = roughness_attenuation_factor(
            sigma_h, frequency_hz, cos_clamped, model="ament"
        )
        r_mb = roughness_attenuation_factor(
            sigma_h, frequency_hz, cos_clamped, model="miller-brown"
        )
        rough = jnp.where(
            rmode == jnp.int32(0),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.where(rmode == jnp.int32(1), r_ament, r_mb),
        )
    else:
        rough = jnp.asarray(1.0, dtype=jnp.float64)

    if plan.apply_scattering_reduction:
        s_clamped = jnp.clip(
            s_coeff,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        s_sq = s_clamped * s_clamped
        spec_red = jnp.where(
            s_sq < jnp.asarray(1.0, dtype=jnp.float64),
            jnp.sqrt(
                jnp.maximum(
                    jnp.asarray(1.0, dtype=jnp.float64) - s_sq,
                    jnp.asarray(1.0e-30, dtype=jnp.float64),
                )
            ),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    else:
        spec_red = jnp.asarray(1.0, dtype=jnp.float64)

    scale = (rough * spec_red).astype(jnp.complex128)
    return r_s * scale, r_p * scale, t_s, t_p


def _specular_dyadic(
    d_in: Array,
    d_out: Array,
    normal: Array,
    r_s: Array,
    r_p: Array,
    /,
) -> Array:
    """Reciprocal 3x3 reflection dyadic ``R_s s s^T + R_p p_out p_in^T``."""
    ref = jnp.where(
        jnp.abs(normal[2]) < jnp.asarray(0.9, dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
    )
    fallback_s = _normalize3(jnp.cross(ref, normal))
    s_hat = _safe_unit_cross(d_in, normal, fallback_s)
    p_in = _normalize3(jnp.cross(s_hat, d_in))
    p_out = _normalize3(jnp.cross(s_hat, d_out))
    s_c = s_hat.astype(jnp.complex128)
    pin_c = p_in.astype(jnp.complex128)
    pout_c = p_out.astype(jnp.complex128)
    return r_s * jnp.outer(s_c, s_c) + r_p * jnp.outer(pout_c, pin_c)


def _transmission_dyadic(
    d_in: Array,
    normal: Array,
    t_s: Array,
    t_p: Array,
    /,
) -> Array:
    """Symmetric 3x3 slab transmission dyadic ``T_s s s^T + T_p p p^T``."""
    ref = jnp.where(
        jnp.abs(normal[2]) < jnp.asarray(0.9, dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
    )
    fallback_s = _normalize3(jnp.cross(ref, normal))
    s_hat = _safe_unit_cross(d_in, normal, fallback_s)
    p_hat = _normalize3(jnp.cross(s_hat, d_in))
    s_c = s_hat.astype(jnp.complex128)
    p_c = p_hat.astype(jnp.complex128)
    return t_s * jnp.outer(s_c, s_c) + t_p * jnp.outer(p_c, p_c)


def _diffraction_dyadic_for_bank(
    d_in: Array,
    d_out: Array,
    edge_axis: Array,
    normal_zero: Array,
    n_factor: Array,
    s_prime: Array,
    s_dist: Array,
    mat_zero_idx: Array,
    mat_n_idx: Array,
    bank: _MaterialBank,
    frequency_hz: Array,
    plan: CoherentFieldReplayPlan,
    /,
) -> Array:
    """3x3 UTD dyadic using stacked material bank for impedance-wedge weights."""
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
    u_prime = _normalize3(-d_in + cos_b0 * e_hat)
    cos_bo = jnp.dot(d_out, e_hat)
    u_out = _normalize3(d_out - cos_bo * e_hat)
    two_pi = jnp.asarray(2.0 * math.pi, dtype=jnp.float64)
    phi_p = jnp.mod(
        _safe_arctan2(jnp.dot(u_prime, n0_hat), jnp.dot(u_prime, t0_hat)), two_pi
    )
    phi = jnp.mod(_safe_arctan2(jnp.dot(u_out, n0_hat), jnp.dot(u_out, t0_hat)), two_pi)

    sp = jnp.maximum(s_prime, jnp.asarray(1.0e-12, dtype=jnp.float64))
    sd = jnp.maximum(s_dist, jnp.asarray(1.0e-12, dtype=jnp.float64))
    l_param = (sp * sd / (sp + sd)) * (sin_b0 * sin_b0)
    k = jnp.asarray(2.0 * math.pi / SPEED_OF_LIGHT_M_S, dtype=jnp.float64) * frequency_hz

    if plan.utd_formulation == "exact-weights":
        cos_rsb = jnp.clip(
            sin_b0
            * jnp.abs(jnp.cos(jnp.asarray(0.5, dtype=jnp.float64) * (phi - phi_p))),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        safe_m0 = jnp.maximum(mat_zero_idx, jnp.int32(0))
        safe_mn = jnp.maximum(mat_n_idx, jnp.int32(0))
        r0_s, r0_p, _, _ = _eval_bank_fresnel(bank, safe_m0, frequency_hz, cos_rsb, plan)
        rn_s, rn_p, _, _ = _eval_bank_fresnel(bank, safe_mn, frequency_hz, cos_rsb, plan)
        has_m0 = mat_zero_idx >= jnp.int32(0)
        has_mn = mat_n_idx >= jnp.int32(0)
        r0_s = jnp.where(has_m0, r0_s, jnp.asarray(-1.0 + 0.0j, dtype=jnp.complex128))
        r0_p = jnp.where(has_m0, r0_p, jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128))
        rn_s = jnp.where(has_mn, rn_s, r0_s)
        rn_p = jnp.where(has_mn, rn_p, r0_p)
    else:
        r0_s = jnp.asarray(-1.0 + 0.0j, dtype=jnp.complex128)
        r0_p = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
        rn_s = r0_s
        rn_p = r0_p

    d_soft, d_hard = utd_wedge_diffraction_coefficients(
        phi,
        phi_p,
        n_factor,
        k,
        l_param,
        sin_beta0=sin_b0,
        r0_soft=r0_s,
        rn_soft=rn_s,
        r0_hard=r0_p,
        rn_hard=rn_p,
        formulation=plan.utd_formulation,
    )
    phi_p_hat = _safe_unit_cross(d_in, e_hat, n0_hat)
    phi_hat = _safe_unit_cross(e_hat, d_out, n0_hat)
    beta_p_hat = _normalize3(jnp.cross(d_in, phi_p_hat))
    beta_hat = _normalize3(jnp.cross(d_out, phi_hat))
    return -(
        d_soft
        * jnp.outer(beta_hat.astype(jnp.complex128), beta_p_hat.astype(jnp.complex128))
        + d_hard
        * jnp.outer(phi_hat.astype(jnp.complex128), phi_p_hat.astype(jnp.complex128))
    )


def _hit_velocity_for_actor(
    hit_point: Array,
    object_idx: Array,
    scene: PropagationScene,
    face_velocities: Array | None,
    face_idx: Array,
    /,
) -> Array:
    zero3 = jnp.zeros((3,), dtype=jnp.float64)
    if face_velocities is not None:
        safe_f = jnp.clip(face_idx, jnp.int32(0), jnp.int32(face_velocities.shape[0] - 1))
        return jnp.where(face_idx >= jnp.int32(0), face_velocities[safe_f], zero3)
    av = scene.actor_velocities
    if av is None:
        return zero3
    n_act = av.linear_velocities.shape[0]
    valid = (object_idx >= jnp.int32(0)) & (object_idx < jnp.int32(n_act))
    safe_a = jnp.clip(object_idx, jnp.int32(0), jnp.int32(n_act - 1))
    v_lin = av.linear_velocities[safe_a].astype(jnp.float64)
    omega = av.angular_velocities[safe_a].astype(jnp.float64)
    p_ref = av.reference_points[safe_a].astype(jnp.float64)
    v_hit = v_lin + jnp.cross(omega, hit_point - p_ref)
    return jnp.where(valid, v_hit, zero3)


def _replay_one_path_dyadic(
    vertices: Array,
    normals: Array,
    path_length: Array,
    seg_lengths: Array,
    seg_dirs: Array,
    face_indices: Array,
    edge_indices: Array,
    kinds: Array,
    obj_indices: Array,
    bounce_count: Array,
    valid: Array,
    vis_weight: Array,
    bank: _MaterialBank,
    edge_axes: Array,
    edge_n0: Array,
    edge_nfac: Array,
    edge_m0: Array,
    edge_mn: Array,
    scene: PropagationScene,
    tx_vel: Array,
    rx_vel: Array,
    face_velocities: Array | None,
    plan: CoherentFieldReplayPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Replay one refined path returning ``(dyadic_3x3, jones_2x2, doppler, dep, arr, ok)``."""
    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / plan.frequency_hz, dtype=jnp.float64)
    mb = kinds.shape[0]
    dep_dir = seg_dirs[0]
    last_idx = jnp.clip(bounce_count, jnp.int32(0), jnp.int32(mb))
    arr_dir = -seg_dirs[last_idx]

    eye3 = jnp.eye(3, dtype=jnp.complex128)
    d0_c = dep_dir.astype(jnp.complex128)
    init_dyadic = eye3 - jnp.outer(d0_c, d0_c)

    def bounce_step(
        k_idx: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        dyad, doppler_acc, keep_acc = carry
        active = valid & (k_idx < bounce_count)
        kind = kinds[k_idx]
        is_spec = kind == jnp.int32(int(PathInteractionKind.SPECULAR))
        is_trans = kind == jnp.int32(int(PathInteractionKind.TRANSMISSION))
        is_diff = kind == jnp.int32(int(PathInteractionKind.DIFFRACTION))

        unit_x = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
        unit_y = jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64)
        unit_z = jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64)
        d_in = jnp.where(active, seg_dirs[k_idx], unit_x)
        d_out = jnp.where(active, seg_dirs[k_idx + jnp.int32(1)], unit_y)
        n_vec = jnp.where(active, normals[k_idx], unit_z)
        f_idx = face_indices[k_idx]
        safe_f = jnp.clip(f_idx, jnp.int32(0), jnp.int32(scene.face_count - 1))
        mat_idx = scene.face_material_ids[safe_f]

        cos_i = jnp.abs(jnp.dot(d_in, n_vec))
        r_s, r_p, t_s, t_p = _eval_bank_fresnel(bank, mat_idx, freq, cos_i, plan)

        spec_mat = _specular_dyadic(d_in, d_out, n_vec, r_s, r_p)
        trans_mat = _transmission_dyadic(d_in, n_vec, t_s, t_p)

        e_idx = edge_indices[k_idx]
        safe_e = jnp.clip(e_idx, jnp.int32(0), jnp.int32(edge_axes.shape[0] - 1))
        diff_active = active & is_diff
        d_in_d = jnp.where(diff_active, d_in, unit_x)
        d_out_d = jnp.where(diff_active, d_out, unit_y)
        diff_mat = _diffraction_dyadic_for_bank(
            d_in_d,
            d_out_d,
            edge_axes[safe_e],
            edge_n0[safe_e],
            edge_nfac[safe_e],
            seg_lengths[k_idx],
            seg_lengths[k_idx + jnp.int32(1)],
            edge_m0[safe_e],
            edge_mn[safe_e],
            bank,
            freq,
            plan,
        )

        step_enabled = (
            (is_spec & jnp.asarray(plan.include_specular))
            | (is_trans & jnp.asarray(plan.include_transmission))
            | (is_diff & jnp.asarray(plan.include_diffraction))
        )
        step_mat = jnp.where(
            is_spec,
            spec_mat,
            jnp.where(is_trans, trans_mat, jnp.where(is_diff, diff_mat, eye3)),
        )
        next_dyad = jnp.where(active, step_mat @ dyad, dyad)
        next_keep = keep_acc & ((~active) | step_enabled)

        v_hit = _hit_velocity_for_actor(
            vertices[k_idx + jnp.int32(1)],
            obj_indices[k_idx],
            scene,
            face_velocities,
            f_idx,
        )
        next_dop = doppler_acc + jnp.where(
            active, jnp.dot(v_hit, d_out - d_in), jnp.asarray(0.0, dtype=jnp.float64)
        )
        return next_dyad, next_dop, next_keep

    dyad_chain, hit_doppler, bounces_ok = jax.lax.fori_loop(
        0,
        mb,
        bounce_step,
        (init_dyadic, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(True)),
    )

    is_los = bounce_count == jnp.int32(0)
    los_ok = (~is_los) | jnp.asarray(plan.include_los)
    path_ok = (
        valid
        & bounces_ok
        & los_ok
        & (path_length > jnp.asarray(1.0e-12, dtype=jnp.float64))
    )

    # Astigmatic UTD spreading for single-diffraction vs spherical 1/L for specular/LoS.
    is_single_diff = (
        (bounce_count == jnp.int32(1))
        & (kinds[0] == jnp.int32(int(PathInteractionKind.DIFFRACTION)))
        if mb > 0
        else jnp.asarray(False)
    )
    safe_len = jnp.where(path_ok, path_length, jnp.asarray(1.0, dtype=jnp.float64))
    if mb > 0:
        sp = jnp.maximum(seg_lengths[0], jnp.asarray(1.0e-12, dtype=jnp.float64))
        sd = jnp.maximum(seg_lengths[1], jnp.asarray(1.0e-12, dtype=jnp.float64))
        spread_diff = jnp.asarray(1.0, dtype=jnp.float64) / jnp.sqrt(sp * sd * (sp + sd))
    else:
        spread_diff = jnp.asarray(1.0, dtype=jnp.float64) / safe_len
    spread = jnp.where(
        is_single_diff, spread_diff, jnp.asarray(1.0, dtype=jnp.float64) / safe_len
    )

    delay_s = path_length / jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    phasor = compensated_phasor(freq, delay_s, sign=1)
    friis = (
        lam / jnp.asarray(4.0 * math.pi, dtype=jnp.float64) * spread * vis_weight
    ).astype(jnp.complex128) * phasor
    total_dyadic = jnp.where(
        path_ok,
        friis * dyad_chain,
        jnp.zeros((3, 3), dtype=jnp.complex128),
    )

    # Project into carried transverse 2x2 Jones frames.
    safe_dep = jnp.where(
        path_ok, dep_dir, jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
    )
    safe_end = jnp.where(
        path_ok, seg_dirs[last_idx], jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
    )
    e1_in, e2_in = _transverse_frame(safe_dep)
    e1_out, e2_out = _transverse_frame(safe_end)
    b_in = jnp.stack((e1_in, e2_in), axis=-1).astype(jnp.complex128)
    b_out = jnp.stack((e1_out, e2_out), axis=-1).astype(jnp.complex128)
    jones = b_out.T @ total_dyadic @ b_in

    doppler_vel = jnp.dot(tx_vel, dep_dir) + jnp.dot(rx_vel, arr_dir) + hit_doppler
    doppler_hz = jnp.where(
        path_ok, doppler_vel / lam, jnp.asarray(0.0, dtype=jnp.float64)
    )
    return total_dyadic, jones, doppler_hz, dep_dir, arr_dir, path_ok


def _project_dyadics_to_arrays(
    dyadics: Array,
    dep_dirs: Array,
    arr_dirs: Array,
    path_lengths: Array,
    valid_mask: Array,
    tx: TransceiverPlacement,
    rx: TransceiverPlacement,
    frequency_hz: float,
    /,
) -> tuple[Array, Array]:
    """Project path 3x3 dyadics onto TX & RX polarized antenna arrays (synthetic mode).

    Uses unconjugated Lorentz reciprocity projection ``F_rx^T T F_tx`` so
    swapping TX and RX yields ``H_AB == H_BA^T`` identically.
    """
    freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
    fallback_dir = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
    safe_dep = jnp.where(valid_mask[:, None], dep_dirs, fallback_dir)
    safe_arr = jnp.where(valid_mask[:, None], arr_dirs, fallback_dir)
    # Local directions: d_local = R^T d_world.
    dep_local = contract("ji,pj->pi", tx.orientation, safe_dep)
    arr_local = contract("ji,pj->pi", rx.orientation, safe_arr)

    # Element pattern vectors in world frame: (P, N_elem, 3).
    f_tx_loc = tx.array.evaluate_element_vectors(dep_local, freq)
    f_rx_loc = rx.array.evaluate_element_vectors(arr_local, freq)
    f_tx_w = contract("ij,ptj->pti", tx.orientation.astype(jnp.complex128), f_tx_loc)
    f_rx_w = contract("ij,prj->pri", rx.orientation.astype(jnp.complex128), f_rx_loc)

    # Steering phase factors exp(-i k u_local . p_m): (P, N_elem).
    a_tx = tx.array.steering_vector(dep_local, freq, apply_mutual_coupling=False)
    a_rx = rx.array.steering_vector(arr_local, freq, apply_mutual_coupling=False)
    f_tx_eff = f_tx_w * a_tx[..., None]
    f_rx_eff = f_rx_w * a_rx[..., None]

    # Unconjugated transpose contraction: H[r, t, p] = F_rx[p, r]^T @ T[p] @ F_tx[p, t].
    amps = contract("pri,pij,ptj->rtp", f_rx_eff, dyadics, f_tx_eff)
    amps = jnp.where(
        valid_mask[None, None, :], amps, jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
    )

    c_m_s = jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    tau_center = path_lengths / c_m_s
    # Far-field per-element differential delay: delta_d = -(u_dep . p_tx + u_arr . p_rx).
    d_tx = contract("pc,tc->tp", dep_local, tx.array.element_positions)
    d_rx = contract("pc,rc->rp", arr_local, rx.array.element_positions)
    delays = tau_center[None, None, :] - (d_tx[None, :, :] + d_rx[:, None, :]) / c_m_s
    delays = jnp.where(
        valid_mask[None, None, :],
        jnp.maximum(delays, jnp.asarray(0.0, dtype=jnp.float64)),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    return amps, delays


def _segment_visibility(
    scene: PropagationScene, starts: Array, ends: Array, /
) -> tuple[Array, Array]:
    """Return clear and resolved masks; failed traversal does not prove visibility."""
    tol = jnp.asarray(1.0e-4, dtype=jnp.float64)
    delta = jax.lax.stop_gradient(ends - starts)
    lengths = jnp.linalg.norm(delta, axis=-1)
    active = lengths > 2.0 * tol
    directions = delta / jnp.where(active, lengths, 1.0)[..., None]
    result = intersect_triangle_rays(
        scene.mesh,
        jax.lax.stop_gradient(starts) + tol * directions,
        directions,
        max_distances=jnp.maximum(lengths - 2.0 * tol, 0.0),
    )
    miss = result.status == jnp.int32(TriangleRayIntersectionStatus.MISS)
    # Ambiguous triangle ownership still proves an obstruction.
    blocked = result.successful | (
        result.status == jnp.int32(TriangleRayIntersectionStatus.AMBIGUOUS_HIT)
    )
    return active & miss, jnp.isfinite(lengths) & (~active | miss | blocked)


def _ris_visibility_ok(
    scene: PropagationScene,
    tx_pos: Array,
    rx_pos: Array,
    ris_center: Array,
    ris_normal: Array,
    /,
) -> tuple[Array, Array]:
    """Check whether both TX->RIS and RIS->RX paths are unoccluded in ``scene.mesh``."""
    tol = jnp.asarray(1.0e-4, dtype=jnp.float64)
    probe = ris_center + tol * ris_normal
    clear, resolved = _segment_visibility(
        scene, jnp.stack((tx_pos, probe)), jnp.stack((probe, rx_pos))
    )
    return jnp.all(clear), jnp.all(resolved)


def _append_ris_paths(
    base: CoherentChannelPaths,
    scene: PropagationScene,
    tx: TransceiverPlacement,
    rx: TransceiverPlacement,
    plan: CoherentFieldReplayPlan,
    /,
) -> CoherentChannelPaths:
    if not plan.include_ris or not scene.metasurfaces:
        return base
    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / plan.frequency_hz, dtype=jnp.float64)
    dyad_list: list[Array] = []
    jones_list: list[Array] = []
    len_list: list[Array] = []
    dep_list: list[Array] = []
    arr_list: list[Array] = []
    dop_list: list[Array] = []
    valid_list: list[Array] = []
    resolved = jnp.asarray(True)

    for ris in scene.metasurfaces:
        vis, query_ok = _ris_visibility_ok(
            scene,
            tx.position,
            rx.position,
            ris.center,
            _normalize3(ris.orientation[:, 2]),
        )
        resolved &= query_ok
        d_in_vec = ris.center - tx.position
        d_out_vec = rx.position - ris.center
        r_in = jnp.sqrt(jnp.maximum(jnp.dot(d_in_vec, d_in_vec), jnp.asarray(1.0e-24)))
        r_out = jnp.sqrt(jnp.maximum(jnp.dot(d_out_vec, d_out_vec), jnp.asarray(1.0e-24)))
        dep = d_in_vec / r_in
        arr = -d_out_vec / r_out
        dyad = jnp.zeros((3, 3), dtype=jnp.complex128)
        if ris.mode in ("reflective", "reflective-transmissive"):
            dyad = dyad + ris.evaluate_po_reradiation(
                tx.position, rx.position, freq, path_mode="reflective"
            )
        if ris.mode in ("transmissive", "reflective-transmissive"):
            dyad = dyad + ris.evaluate_po_reradiation(
                tx.position, rx.position, freq, path_mode="transmissive"
            )
        dyad = jnp.where(vis, dyad, jnp.zeros((3, 3), dtype=jnp.complex128))
        e1_in, e2_in = _transverse_frame(dep)
        e1_out, e2_out = _transverse_frame(-arr)
        b_in = jnp.stack((e1_in, e2_in), axis=-1).astype(jnp.complex128)
        b_out = jnp.stack((e1_out, e2_out), axis=-1).astype(jnp.complex128)
        jones = b_out.T @ dyad @ b_in
        dop = (jnp.dot(tx.velocity, dep) + jnp.dot(rx.velocity, arr)) / lam
        dyad_list.append(dyad)
        jones_list.append(jones)
        len_list.append(r_in + r_out)
        dep_list.append(dep)
        arr_list.append(arr)
        dop_list.append(dop)
        valid_list.append(vis)

    n_ris = len(dyad_list)
    dyads_ris = jnp.stack(dyad_list, axis=0)
    dep_ris = jnp.stack(dep_list, axis=0)
    arr_ris = jnp.stack(arr_list, axis=0)
    lens_ris = jnp.stack(len_list, axis=0)
    valid_ris = jnp.stack(valid_list, axis=0)
    amps_ris, delays_ris = _project_dyadics_to_arrays(
        dyads_ris, dep_ris, arr_ris, lens_ris, valid_ris, tx, rx, plan.frequency_hz
    )
    mb = max(base.max_bounces, 1)
    kinds_ris = (
        jnp.full((n_ris, mb), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(jnp.int32(int(PathInteractionKind.METASURFACE)))
    )
    ris_paths = CoherentChannelPaths(
        amplitudes=amps_ris,
        delays_s=delays_ris,
        doppler_hz=jnp.stack(dop_list, axis=0),
        path_lengths_m=lens_ris,
        jones_matrices=jnp.stack(jones_list, axis=0),
        departure_directions=dep_ris,
        arrival_directions=arr_ris,
        valid_mask=valid_ris,
        bounce_counts=jnp.ones((n_ris,), dtype=jnp.int32),
        interaction_kinds=kinds_ris,
        carrier_frequency_hz=base.carrier_frequency_hz,
        status=jnp.where(
            ~resolved,
            jnp.int32(PropagationStatus.RAY_QUERY_FAILED),
            jnp.where(
                jnp.any(valid_ris),
                jnp.int32(PropagationStatus.SUCCESS),
                jnp.int32(PropagationStatus.NO_VALID_PATHS),
            ),
        ),
        num_rx=base.num_rx,
        num_tx=base.num_tx,
        max_paths=n_ris,
        max_bounces=mb,
    )
    return concat_channel_paths(base, ris_paths)


def _resolve_endpoint(
    endpoints: tuple[TransceiverPlacement, ...],
    index: int,
    override: TransceiverPlacement | None,
    role: str,
    /,
) -> TransceiverPlacement:
    if override is not None:
        return override
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise TypeError(f"{role}_index must be an integer.")
    idx = int(index)
    if idx < 0 or idx >= len(endpoints):
        raise IndexError(f"{role}_index={idx} out of range for {len(endpoints)} {role}s.")
    return endpoints[idx]


@checked
def replay_coherent_paths(
    scene: PropagationScene,
    refined_paths: RefinedWavePaths,
    tx_index: int,
    rx_index: int,
    plan: CoherentFieldReplayPlan,
    /,
    *,
    tx_placement: TransceiverPlacement | None = None,
    rx_placement: TransceiverPlacement | None = None,
    face_velocities: ArrayLike | None = None,
) -> CoherentChannelPaths:
    """Replay Fermat-refined wave paths into polarized coherent multi-antenna paths."""
    tx = _resolve_endpoint(scene.transmitters, tx_index, tx_placement, "tx")
    rx = _resolve_endpoint(scene.receivers, rx_index, rx_placement, "rx")
    bank = _stack_materials(scene.materials)

    if scene.wedges.edge_count > 0:
        e_axes = scene.wedges.edge_axis
        e_n0 = scene.wedges.normal_zero
        e_nfac = scene.wedges.exterior_wedge_factor
        e_m0 = scene.wedges.face_material_zero
        e_mn = scene.wedges.face_material_n
    else:
        e_axes = jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64)
        e_n0 = jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64)
        e_nfac = jnp.asarray([2.0], dtype=jnp.float64)
        e_m0 = jnp.asarray([-1], dtype=jnp.int32)
        e_mn = jnp.asarray([-1], dtype=jnp.int32)

    fv_arr = (
        None
        if face_velocities is None
        else jnp.asarray(face_velocities, dtype=jnp.float64)
    )

    dyadics, jones, dopplers, dep_dirs, arr_dirs, path_ok = jax.vmap(
        lambda v, n, pl, sl, sd, fi, ei, ik, oi, bc, vm, vw: _replay_one_path_dyadic(
            v,
            n,
            pl,
            sl,
            sd,
            fi,
            ei,
            ik,
            oi,
            bc,
            vm,
            vw,
            bank,
            e_axes,
            e_n0,
            e_nfac,
            e_m0,
            e_mn,
            scene,
            tx.velocity,
            rx.velocity,
            fv_arr,
            plan,
        )
    )(
        refined_paths.vertices,
        refined_paths.normals,
        refined_paths.path_lengths,
        refined_paths.segment_lengths,
        refined_paths.segment_directions,
        refined_paths.face_indices,
        refined_paths.edge_indices,
        refined_paths.interaction_kinds,
        refined_paths.object_indices,
        refined_paths.bounce_counts,
        refined_paths.valid_mask,
        refined_paths.visibility_weights,
    )

    amps, delays = _project_dyadics_to_arrays(
        dyadics,
        dep_dirs,
        arr_dirs,
        refined_paths.path_lengths,
        path_ok,
        tx,
        rx,
        plan.frequency_hz,
    )
    finite = jnp.all(jnp.isfinite(amps)) & jnp.all(jnp.isfinite(delays))
    any_valid = jnp.any(path_ok)
    status = jnp.where(
        ~finite,
        jnp.int32(int(PropagationStatus.NONFINITE)),
        jnp.where(
            any_valid,
            jnp.int32(int(PropagationStatus.SUCCESS)),
            jnp.int32(int(PropagationStatus.NO_VALID_PATHS)),
        ),
    )
    base = CoherentChannelPaths(
        amplitudes=amps,
        delays_s=delays,
        doppler_hz=dopplers,
        path_lengths_m=jnp.where(path_ok, refined_paths.path_lengths, jnp.asarray(0.0)),
        jones_matrices=jones,
        departure_directions=dep_dirs,
        arrival_directions=arr_dirs,
        valid_mask=path_ok,
        bounce_counts=refined_paths.bounce_counts,
        interaction_kinds=refined_paths.interaction_kinds,
        carrier_frequency_hz=jnp.asarray(plan.frequency_hz, dtype=jnp.float64),
        status=status,
        num_rx=rx.array.num_elements,
        num_tx=tx.array.num_elements,
        max_paths=refined_paths.max_paths,
        max_bounces=refined_paths.max_bounces,
    )
    return _append_ris_paths(base, scene, tx, rx, plan)


def _append_direct_transmission_path(
    base: CoherentChannelPaths,
    scene: PropagationScene,
    tx: TransceiverPlacement,
    rx: TransceiverPlacement,
    plan: CoherentFieldReplayPlan,
    geometry: TriangleRayGeometryState | None,
    /,
) -> CoherentChannelPaths:
    """Trace direct straight-line slab/canopy transmission path from TX to RX."""
    if not plan.include_transmission:
        return base
    if isinstance(tx.position, jax_core.Tracer) or isinstance(
        rx.position, jax_core.Tracer
    ):
        raise ValueError(
            "Slab crossing discovery requires concrete endpoint positions; perform discovery before tracing."
        )
    walk_geom = scene.mesh.reference_geometry if geometry is None else geometry
    delta = rx.position - tx.position
    total_len = jnp.sqrt(jnp.maximum(jnp.dot(delta, delta), jnp.asarray(1.0e-24)))
    if float(np.asarray(jax.lax.stop_gradient(total_len))) <= 1.0e-9:
        return base
    u_dir = delta / total_len
    freq = jnp.asarray(plan.frequency_hz, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / plan.frequency_hz, dtype=jnp.float64)
    bank = _stack_materials(scene.materials)

    # Walk straight along TX -> RX collecting non-PEC slab/canopy crossings.
    cur_t = 0.0
    total_f = float(np.asarray(jax.lax.stop_gradient(total_len)))
    tx_h = np.asarray(jax.lax.stop_gradient(tx.position), dtype=np.float64)
    u_h = np.asarray(jax.lax.stop_gradient(u_dir), dtype=np.float64)
    hit_faces: list[int] = []
    hit_normals: list[Array] = []
    for _ in range(scene.face_count + 1):
        rem = total_f - cur_t - 2.0e-4
        if rem <= 1.0e-6:
            break
        orig = jnp.asarray(tx_h + (cur_t + 1.0e-4) * u_h, dtype=jnp.float64)[None, :]
        res = intersect_triangle_rays(
            scene.mesh,
            orig,
            u_dir[None, :],
            geometry=walk_geom,
            max_distances=jnp.asarray([rem], dtype=jnp.float64),
        )
        query_status = TriangleRayIntersectionStatus(int(np.asarray(res.status[0])))
        if query_status == TriangleRayIntersectionStatus.MISS:
            break
        if query_status != TriangleRayIntersectionStatus.SUCCESS:
            return eqx.tree_at(
                lambda result: result.status,
                base,
                jnp.int32(PropagationStatus.RAY_QUERY_FAILED),
            )
        f_idx = int(np.asarray(jax.lax.stop_gradient(res.triangle_indices[0])))
        mat_idx = int(np.asarray(scene.face_material_ids[f_idx]))
        if scene.materials[mat_idx].is_pec:
            return base
        hit_faces.append(f_idx)
        hit_normals.append(res.oriented_normals[0])
        cur_t = (
            cur_t
            + 1.0e-4
            + float(np.asarray(jax.lax.stop_gradient(res.intersection.distances[0])))
        )
    else:
        return eqx.tree_at(
            lambda result: result.status, base, jnp.int32(PropagationStatus.TRUNCATED)
        )

    if not hit_faces:
        return base

    eye3 = jnp.eye(3, dtype=jnp.complex128)
    u_c = u_dir.astype(jnp.complex128)
    dyad = eye3 - jnp.outer(u_c, u_c)
    for f_idx, n_vec in zip(hit_faces, hit_normals, strict=True):
        mat_idx = scene.face_material_ids[f_idx]
        cos_i = jnp.abs(jnp.dot(u_dir, n_vec))
        _, _, t_s, t_p = _eval_bank_fresnel(bank, mat_idx, freq, cos_i, plan)
        dyad = _transmission_dyadic(u_dir, n_vec, t_s, t_p) @ dyad
        can_idx = int(np.asarray(scene.canopy_face_ids[f_idx]))
        if can_idx >= 0 and can_idx < len(scene.canopies):
            can = scene.canopies[can_idx]
            thick = bank.thickness[mat_idx]
            depth = thick / jnp.maximum(cos_i, jnp.asarray(0.05, dtype=jnp.float64))
            j_can = can.transmission_jones(depth, freq)
            e1, e2 = _transverse_frame(u_dir)
            b_mat = jnp.stack((e1, e2), axis=-1).astype(jnp.complex128)
            dyad = (b_mat @ j_can @ b_mat.T) @ dyad

    delay_s = total_len / jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    phasor = compensated_phasor(freq, delay_s, sign=1)
    friis = (lam / (jnp.asarray(4.0 * math.pi, dtype=jnp.float64) * total_len)).astype(
        jnp.complex128
    ) * phasor
    total_dyadic = friis * dyad

    e1_t, e2_t = _transverse_frame(u_dir)
    b_t = jnp.stack((e1_t, e2_t), axis=-1).astype(jnp.complex128)
    jones = b_t.T @ total_dyadic @ b_t

    dep = u_dir[None, :]
    arr = (-u_dir)[None, :]
    lens = total_len[None]
    valid = jnp.asarray([True], dtype=jnp.bool_)
    amps, delays = _project_dyadics_to_arrays(
        total_dyadic[None, :, :], dep, arr, lens, valid, tx, rx, plan.frequency_hz
    )
    dop = ((jnp.dot(tx.velocity, u_dir) + jnp.dot(rx.velocity, -u_dir)) / lam)[None]
    mb = max(base.max_bounces, len(hit_faces))
    kinds = jnp.where(
        jnp.arange(mb, dtype=jnp.int32)[None, :] < len(hit_faces),
        jnp.int32(PathInteractionKind.TRANSMISSION),
        jnp.int32(-1),
    )
    trans_paths = CoherentChannelPaths(
        amplitudes=amps,
        delays_s=delays,
        doppler_hz=dop,
        path_lengths_m=lens,
        jones_matrices=jones[None, :, :],
        departure_directions=dep,
        arrival_directions=arr,
        valid_mask=valid,
        bounce_counts=jnp.asarray([len(hit_faces)], dtype=jnp.int32),
        interaction_kinds=kinds,
        carrier_frequency_hz=base.carrier_frequency_hz,
        status=jnp.int32(int(PropagationStatus.SUCCESS)),
        num_rx=base.num_rx,
        num_tx=base.num_tx,
        max_paths=1,
        max_bounces=mb,
    )
    return concat_channel_paths(base, trans_paths)


def _trace_elementwise_channel(
    scene: PropagationScene,
    tx: TransceiverPlacement,
    rx: TransceiverPlacement,
    tx_index: int,
    rx_index: int,
    discovery_plan: PathDiscoveryPlan,
    fermat_plan: FermatStationPlan,
    replay_plan: CoherentFieldReplayPlan,
    geometry: TriangleRayGeometryState | None,
    face_velocities: ArrayLike | None,
    /,
) -> CoherentChannelPaths:
    """Trace exact element-to-element paths for near-field spherical wavefront curvature."""
    from ._antennas import ArbitraryAntennaArray

    tx_pos_all = tx.world_element_positions()
    rx_pos_all = rx.world_element_positions()
    n_tx = tx.array.num_elements
    n_rx = rx.array.num_elements
    mp = discovery_plan.policy.max_paths
    mb = discovery_plan.policy.max_bounces
    amp_grid = jnp.zeros((n_rx, n_tx, mp), dtype=jnp.complex128)
    delay_grid = jnp.zeros((n_rx, n_tx, mp), dtype=jnp.float64)
    center_res: CoherentChannelPaths | None = None
    pair_plan = CoherentFieldReplayPlan(
        replay_plan.frequency_hz,
        utd_formulation=replay_plan.utd_formulation,
        include_los=replay_plan.include_los,
        include_specular=replay_plan.include_specular,
        include_diffraction=replay_plan.include_diffraction,
        include_transmission=replay_plan.include_transmission,
        include_ris=False,
        apply_roughness=replay_plan.apply_roughness,
        apply_scattering_reduction=replay_plan.apply_scattering_reduction,
        single_interface_fresnel=replay_plan.single_interface_fresnel,
        synthetic_array=True,
    )

    for r_idx in range(n_rx):
        rx_single = TransceiverPlacement(
            f"{rx.name}[{r_idx}]",
            rx_pos_all[r_idx],
            ArbitraryAntennaArray(
                jnp.zeros((1, 3), dtype=jnp.float64),
                pattern=rx.array.pattern,
                element_orientations=rx.array.element_orientations[r_idx : r_idx + 1],
                element_slant_angles=rx.array.element_slant_angles[r_idx : r_idx + 1],
                synthetic_array=True,
            ),
            orientation=rx.orientation,
            velocity=rx.velocity,
        )
        for t_idx in range(n_tx):
            tx_single = TransceiverPlacement(
                f"{tx.name}[{t_idx}]",
                tx_pos_all[t_idx],
                ArbitraryAntennaArray(
                    jnp.zeros((1, 3), dtype=jnp.float64),
                    pattern=tx.array.pattern,
                    element_orientations=tx.array.element_orientations[t_idx : t_idx + 1],
                    element_slant_angles=tx.array.element_slant_angles[t_idx : t_idx + 1],
                    synthetic_array=True,
                ),
                orientation=tx.orientation,
                velocity=tx.velocity,
            )
            cands = discover_wave_paths(
                scene.mesh,
                tx_single.position,
                rx_single.position,
                discovery_plan,
                wedges=scene.wedges,
                face_object_ids=scene.face_object_ids,
                geometry=geometry,
            )
            ref = refine_fermat_paths(
                cands,
                scene.mesh,
                tx_single.position,
                rx_single.position,
                fermat_plan,
                geometry=geometry,
                wedges=scene.wedges,
            )
            pair_res = replay_coherent_paths(
                scene,
                ref,
                tx_index,
                rx_index,
                pair_plan,
                tx_placement=tx_single,
                rx_placement=rx_single,
                face_velocities=face_velocities,
            )
            amp_grid = amp_grid.at[r_idx, t_idx, :].set(pair_res.amplitudes[0, 0, :])
            delay_grid = delay_grid.at[r_idx, t_idx, :].set(pair_res.delays_s[0, 0, :])
            if center_res is None:
                center_res = pair_res

    if center_res is None:
        raise RuntimeError("Element-wise channel tracing requires at least one element.")
    base = CoherentChannelPaths(
        amplitudes=amp_grid,
        delays_s=delay_grid,
        doppler_hz=center_res.doppler_hz,
        path_lengths_m=center_res.path_lengths_m,
        jones_matrices=center_res.jones_matrices,
        departure_directions=center_res.departure_directions,
        arrival_directions=center_res.arrival_directions,
        valid_mask=center_res.valid_mask,
        bounce_counts=center_res.bounce_counts,
        interaction_kinds=center_res.interaction_kinds,
        carrier_frequency_hz=center_res.carrier_frequency_hz,
        status=center_res.status,
        num_rx=n_rx,
        num_tx=n_tx,
        max_paths=mp,
        max_bounces=mb,
    )
    return _append_ris_paths(base, scene, tx, rx, replay_plan)


@checked
def trace_coherent_channel(
    scene: PropagationScene,
    tx_index: int,
    rx_index: int,
    discovery_plan: PathDiscoveryPlan,
    fermat_plan: FermatStationPlan,
    replay_plan: CoherentFieldReplayPlan,
    /,
    *,
    geometry: TriangleRayGeometryState | None = None,
    tx_placement: TransceiverPlacement | None = None,
    rx_placement: TransceiverPlacement | None = None,
    face_velocities: ArrayLike | None = None,
) -> CoherentChannelPaths:
    """End-to-end discovery, Fermat refinement, and coherent polarized field replay.

    Supports both ``synthetic_array=True`` (plane-wave steering from array center)
    and ``synthetic_array=False`` (exact element-to-element path tracing for
    near-field spherical wavefront curvature).
    """
    tx = _resolve_endpoint(scene.transmitters, tx_index, tx_placement, "tx")
    rx = _resolve_endpoint(scene.receivers, rx_index, rx_placement, "rx")
    use_synth = (
        replay_plan.synthetic_array
        if replay_plan.synthetic_array is not None
        else (tx.array.synthetic_array and rx.array.synthetic_array)
    )
    if use_synth or (tx.array.num_elements == 1 and rx.array.num_elements == 1):
        candidates = discover_wave_paths(
            scene.mesh,
            tx.position,
            rx.position,
            discovery_plan,
            wedges=scene.wedges,
            face_object_ids=scene.face_object_ids,
            geometry=geometry,
        )
        refined = refine_fermat_paths(
            candidates,
            scene.mesh,
            tx.position,
            rx.position,
            fermat_plan,
            geometry=geometry,
            wedges=scene.wedges,
        )
        res = replay_coherent_paths(
            scene,
            refined,
            tx_index,
            rx_index,
            replay_plan,
            tx_placement=tx,
            rx_placement=rx,
            face_velocities=face_velocities,
        )
        res = _append_direct_transmission_path(res, scene, tx, rx, replay_plan, geometry)
        trunc = candidates.discovery_overflow
        status = jnp.where(
            trunc & (res.status == jnp.int32(int(PropagationStatus.SUCCESS))),
            jnp.int32(int(PropagationStatus.TRUNCATED)),
            res.status,
        )
        return eqx.tree_at(lambda r: r.status, res, status)

    return _trace_elementwise_channel(
        scene,
        tx,
        rx,
        tx_index,
        rx_index,
        discovery_plan,
        fermat_plan,
        replay_plan,
        geometry,
        face_velocities,
    )


@checked
def concat_channel_paths(
    first: CoherentChannelPaths,
    second: CoherentChannelPaths,
    /,
) -> CoherentChannelPaths:
    """Concatenate two compatible ``CoherentChannelPaths`` along the path dimension."""
    if first.num_rx != second.num_rx or first.num_tx != second.num_tx:
        raise ValueError(
            "Cannot concatenate CoherentChannelPaths with different (num_rx, num_tx): "
            f"({first.num_rx}, {first.num_tx}) vs ({second.num_rx}, {second.num_tx})."
        )
    mb = max(first.max_bounces, second.max_bounces)

    def _pad_kinds(kinds: Array, current_b: int, /) -> Array:
        if current_b == mb:
            return kinds
        pad = jnp.full((kinds.shape[0], mb - current_b), -1, dtype=jnp.int32)
        return jnp.concatenate((kinds, pad), axis=1)

    valid = jnp.concatenate((first.valid_mask, second.valid_mask), axis=0)
    amps = jnp.concatenate((first.amplitudes, second.amplitudes), axis=-1)
    delays = jnp.concatenate((first.delays_s, second.delays_s), axis=-1)
    finite = jnp.all(jnp.isfinite(amps)) & jnp.all(jnp.isfinite(delays))
    any_valid = jnp.any(valid)
    status = jnp.where(
        ~finite,
        jnp.int32(int(PropagationStatus.NONFINITE)),
        jnp.where(
            any_valid,
            jnp.int32(int(PropagationStatus.SUCCESS)),
            jnp.int32(int(PropagationStatus.NO_VALID_PATHS)),
        ),
    )
    upstream = jnp.maximum(first.status, second.status)
    status = jnp.where(
        upstream >= jnp.int32(PropagationStatus.TRUNCATED),
        jnp.maximum(upstream, status),
        status,
    )
    return CoherentChannelPaths(
        amplitudes=amps,
        delays_s=delays,
        doppler_hz=jnp.concatenate((first.doppler_hz, second.doppler_hz), axis=0),
        path_lengths_m=jnp.concatenate(
            (first.path_lengths_m, second.path_lengths_m), axis=0
        ),
        jones_matrices=jnp.concatenate(
            (first.jones_matrices, second.jones_matrices), axis=0
        ),
        departure_directions=jnp.concatenate(
            (first.departure_directions, second.departure_directions), axis=0
        ),
        arrival_directions=jnp.concatenate(
            (first.arrival_directions, second.arrival_directions), axis=0
        ),
        valid_mask=valid,
        bounce_counts=jnp.concatenate(
            (first.bounce_counts, second.bounce_counts), axis=0
        ),
        interaction_kinds=jnp.concatenate(
            (
                _pad_kinds(first.interaction_kinds, first.max_bounces),
                _pad_kinds(second.interaction_kinds, second.max_bounces),
            ),
            axis=0,
        ),
        carrier_frequency_hz=first.carrier_frequency_hz,
        status=status,
        num_rx=first.num_rx,
        num_tx=first.num_tx,
        max_paths=first.max_paths + second.max_paths,
        max_bounces=mb,
    )


@checked
def solve_sensing_rcs_paths(
    target_vertices: ConvertibleToArray,
    target_triangles: ConvertibleToArray,
    tx_placement: TransceiverPlacement,
    rx_placement: TransceiverPlacement,
    frequency_hz: float,
    /,
    *,
    target_material: RFMaterialSpec | None = None,
    target_velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
) -> CoherentChannelPaths:
    """Synthesize bistatic/monostatic PO target-scattered paths for radar/ISAC stitching.

    Evaluates exact Physical Optics scattering for each lit target triangle and
    packs one coherent path per triangle with exact Friis radar-range scaling
    ``(lambda / 4*pi) * F / (r_tx * r_rx)`` (yielding exact bistatic radar equation
    power ``(G_t G_r lambda^2 sigma) / ((4*pi)^3 r_tx^2 r_rx^2)``).
    """
    freq_val = positive_finite_float(frequency_hz, "frequency_hz")
    freq = jnp.asarray(freq_val, dtype=jnp.float64)
    lam = jnp.asarray(SPEED_OF_LIGHT_M_S / freq_val, dtype=jnp.float64)
    verts = jnp.asarray(target_vertices, dtype=jnp.float64)
    tris = jnp.asarray(target_triangles, dtype=jnp.int32)
    tri_v = verts[tris]
    n_tris = tris.shape[0]
    v_tgt = jnp.asarray(target_velocity, dtype=jnp.float64)

    centroids = jnp.mean(tri_v, axis=1)
    d_in_vec = centroids - tx_placement.position[None, :]
    d_out_vec = rx_placement.position[None, :] - centroids
    r_in = jnp.sqrt(
        jnp.maximum(jnp.sum(d_in_vec * d_in_vec, axis=-1), jnp.asarray(1.0e-24))
    )
    r_out = jnp.sqrt(
        jnp.maximum(jnp.sum(d_out_vec * d_out_vec, axis=-1), jnp.asarray(1.0e-24))
    )
    k_in = d_in_vec / r_in[:, None]
    k_out = d_out_vec / r_out[:, None]
    arr_dirs = -k_out

    e1_in, e2_in = _transverse_frame(k_in)
    e1_out, e2_out = _transverse_frame(k_out)
    po = evaluate_physical_optics_triangle(
        tri_v[:, 0],
        tri_v[:, 1],
        tri_v[:, 2],
        k_in,
        k_out,
        jnp.broadcast_to(freq, (n_tris,)),
        material=target_material,
        tx_basis=(e1_in, e2_in),
        rx_basis=(e1_out, e2_out),
    )

    # Convert PO far-field scattering matrix F into Friis channel amplitude:
    # H = (lambda / 4*pi) * (F / (r_in * r_out)) * exp(i k (r_in + r_out - k_in.c + k_out.c))
    # Note po.phase_integral already carries exp(i k (k_in - k_out).c); remove centroid offset
    # so range phase uses exact compensated_phasor(f, (r_in + r_out) / c).
    k_num = jnp.asarray(2.0 * math.pi / SPEED_OF_LIGHT_M_S, dtype=jnp.float64) * freq
    centroid_phase = k_num * jnp.sum((k_in - k_out) * centroids, axis=-1)
    undo_centroid = jax.lax.complex(jnp.cos(centroid_phase), -jnp.sin(centroid_phase))
    path_lengths = r_in + r_out
    delay_s = path_lengths / jnp.asarray(SPEED_OF_LIGHT_M_S, dtype=jnp.float64)
    range_phasor = compensated_phasor(freq, delay_s, sign=1)
    range_scale = (
        (lam / (jnp.asarray(4.0 * math.pi, dtype=jnp.float64) * r_in * r_out)).astype(
            jnp.complex128
        )
        * range_phasor
        * undo_centroid
    )
    jones = range_scale[:, None, None] * po.scattering_matrix

    b_in = jnp.stack((e1_in, e2_in), axis=-1).astype(jnp.complex128)
    b_out = jnp.stack((e1_out, e2_out), axis=-1).astype(jnp.complex128)
    dyadics = contract("pik,pkl,pjl->pij", b_out, jones, b_in)

    cross = jnp.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    normals = _normalize3(cross)
    valid = (-jnp.sum(k_in * normals, axis=-1)) > jnp.asarray(0.0, dtype=jnp.float64)

    amps, delays = _project_dyadics_to_arrays(
        dyadics, k_in, arr_dirs, path_lengths, valid, tx_placement, rx_placement, freq_val
    )
    doppler = (
        jnp.sum(tx_placement.velocity[None, :] * k_in, axis=-1)
        + jnp.sum(rx_placement.velocity[None, :] * arr_dirs, axis=-1)
        + jnp.sum(v_tgt[None, :] * (k_out - k_in), axis=-1)
    ) / lam
    doppler = jnp.where(valid, doppler, jnp.asarray(0.0, dtype=jnp.float64))

    status = jnp.where(
        jnp.any(valid),
        jnp.int32(int(PropagationStatus.SUCCESS)),
        jnp.int32(int(PropagationStatus.NO_VALID_PATHS)),
    )
    return CoherentChannelPaths(
        amplitudes=amps,
        delays_s=delays,
        doppler_hz=doppler,
        path_lengths_m=jnp.where(valid, path_lengths, jnp.asarray(0.0)),
        jones_matrices=jones,
        departure_directions=k_in,
        arrival_directions=arr_dirs,
        valid_mask=valid,
        bounce_counts=jnp.ones((n_tris,), dtype=jnp.int32),
        interaction_kinds=jnp.full(
            (n_tris, 1), int(PathInteractionKind.SPECULAR), dtype=jnp.int32
        ),
        carrier_frequency_hz=freq,
        status=status,
        num_rx=rx_placement.array.num_elements,
        num_tx=tx_placement.array.num_elements,
        max_paths=n_tris,
        max_bounces=1,
    )


__all__ = [
    "ChannelBounceDim",
    "ChannelPathDim",
    "CoherentChannelPaths",
    "CoherentFieldReplayPlan",
    "PropagationStatus",
    "RxElemDim",
    "TxElemDim",
    "concat_channel_paths",
    "replay_coherent_paths",
    "solve_sensing_rcs_paths",
    "trace_coherent_channel",
]
