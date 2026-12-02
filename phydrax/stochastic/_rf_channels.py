#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Stochastic RF fading, RCS fluctuation, radar clutter, and spatial-temporal channels."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax import ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._numerics._error_free import compensated_phasor
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import shrink_covariance
from ..typing import (
    Bool,
    checked,
    Complex,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    parse,
    PRNGKey,
    Scalar,
)


type SwerlingCase = Literal[0, 1, 2, 3, 4]
type ClutterDistributionKind = Literal[
    "k-distribution", "weibull", "log-normal", "rayleigh"
]
type ClutterDomain = Literal["amplitude", "power"]
type FadingKind = Literal["rayleigh", "rician", "nakagami-m"]


class _TxDim(Dim):
    """Transmit antenna count."""


class _RxDim(Dim):
    """Receive antenna count."""


class _TapDim(Dim):
    """Multipath tap or cluster count."""


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _real_dtype(dtype: DTypeLike, /) -> jnp.dtype:
    resolved = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        raise TypeError("Expected a real floating dtype.")
    return resolved


def _complex_dtype(dtype: DTypeLike, /) -> jnp.dtype:
    resolved = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.complexfloating):
        raise TypeError("Expected a complex floating dtype.")
    return resolved


def _normalize_shape(shape: tuple[int, ...], /) -> tuple[int, ...]:
    return tuple(positive_integer(dim, "shape") for dim in shape)


@final
class SwerlingRCSLaw(StrictModule, NonTrainableState):
    """Swerling Cases 0–4 radar cross-section fluctuation laws."""

    case: SwerlingCase = eqx.field(static=True)
    mean_rcs: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(self, *, case: SwerlingCase = 1, mean_rcs: float = 1.0) -> None:
        resolved_case = parse(case, SwerlingCase, "case")
        mean = positive_finite_float(mean_rcs, "mean_rcs")
        self.case = resolved_case
        self.mean_rcs = mean
        self.law_id = canonical_fingerprint(
            {"kind": "swerling-rcs-law", "case": resolved_case, "mean_rcs": mean}
        )

    @property
    def degrees_of_freedom(self) -> int:
        match self.case:
            case 0:
                return 0
            case 1 | 2:
                return 2
            case 3 | 4:
                return 4
            case _:
                assert_never(self.case)

    @property
    def theoretical_mean(self) -> float:
        return self.mean_rcs

    @property
    def theoretical_variance(self) -> float:
        match self.case:
            case 0:
                return 0.0
            case 1 | 2:
                return self.mean_rcs * self.mean_rcs
            case 3 | 4:
                return 0.5 * self.mean_rcs * self.mean_rcs
            case _:
                assert_never(self.case)

    @checked
    def sample(
        self,
        key: PRNGKey,
        shape: tuple[int, ...] = (),
        /,
        *,
        num_pulses: int | None = None,
        dtype: DTypeLike = jnp.float64,
    ) -> Array:
        """Draw RCS realizations; pulse-to-pulse cases vary across ``num_pulses``."""
        resolved_dtype = _real_dtype(dtype)
        base_shape = _normalize_shape(shape)
        pulses = (
            None if num_pulses is None else positive_integer(num_pulses, "num_pulses")
        )
        out_shape = base_shape if pulses is None else (*base_shape, pulses)
        mean_arr = jnp.asarray(self.mean_rcs, dtype=resolved_dtype)
        match self.case:
            case 0:
                return jnp.full(out_shape, mean_arr, dtype=resolved_dtype)
            case 1:
                draw = mean_arr * jr.exponential(
                    key, shape=base_shape, dtype=resolved_dtype
                )
                return (
                    draw
                    if pulses is None
                    else jnp.broadcast_to(draw[..., None], out_shape)
                )
            case 2:
                return mean_arr * jr.exponential(
                    key, shape=out_shape, dtype=resolved_dtype
                )
            case 3:
                half_mean = jnp.asarray(0.5 * self.mean_rcs, dtype=resolved_dtype)
                draw = half_mean * jr.gamma(
                    key,
                    jnp.asarray(2.0, dtype=resolved_dtype),
                    shape=base_shape,
                    dtype=resolved_dtype,
                )
                return (
                    draw
                    if pulses is None
                    else jnp.broadcast_to(draw[..., None], out_shape)
                )
            case 4:
                half_mean = jnp.asarray(0.5 * self.mean_rcs, dtype=resolved_dtype)
                return half_mean * jr.gamma(
                    key,
                    jnp.asarray(2.0, dtype=resolved_dtype),
                    shape=out_shape,
                    dtype=resolved_dtype,
                )
            case _:
                assert_never(self.case)

    def log_pdf(self, rcs: ArrayLike, /) -> Array:
        """Evaluate exact Gamma log density for fluctuating Swerling Cases 1–4."""
        if self.case == 0:
            raise ValueError(
                "Swerling Case 0 is deterministic and has no Lebesgue density."
            )
        x = jnp.asarray(rcs)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            x = x.astype(jnp.float64)
        dtype = x.dtype
        positive = x > jnp.asarray(0.0, dtype=dtype)
        safe_x = jnp.where(positive, x, jnp.asarray(1.0, dtype=dtype))
        mean = jnp.asarray(self.mean_rcs, dtype=dtype)
        if self.case in (1, 2):
            density = -jnp.log(mean) - safe_x / mean
        else:
            two = jnp.asarray(2.0, dtype=dtype)
            density = (
                jnp.asarray(math.log(4.0), dtype=dtype)
                + jnp.log(safe_x)
                - two * jnp.log(mean)
                - two * safe_x / mean
            )
        return jnp.where(positive, density, jnp.asarray(-math.inf, dtype=dtype))


@final
class RadarClutterLaw(StrictModule, NonTrainableState):
    """K-distribution, Weibull, log-normal, and Rayleigh radar clutter laws."""

    kind: ClutterDistributionKind = eqx.field(static=True)
    domain: ClutterDomain = eqx.field(static=True)
    shape_param: float = eqx.field(static=True)
    scale_param: float = eqx.field(static=True)
    location_param: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: ClutterDistributionKind = "k-distribution",
        domain: ClutterDomain = "amplitude",
        shape_param: float = 2.0,
        scale_param: float = 1.0,
        location_param: float = 0.0,
    ) -> None:
        resolved_kind = parse(kind, ClutterDistributionKind, "kind")
        resolved_domain = parse(domain, ClutterDomain, "domain")
        shape_v = positive_finite_float(shape_param, "shape_param")
        scale_v = positive_finite_float(scale_param, "scale_param")
        loc_v = finite_real_scalar(location_param, "location_param")
        self.kind = resolved_kind
        self.domain = resolved_domain
        self.shape_param = shape_v
        self.scale_param = scale_v
        self.location_param = loc_v
        self.law_id = canonical_fingerprint(
            {
                "kind": "radar-clutter-law",
                "distribution": resolved_kind,
                "domain": resolved_domain,
                "shape_param": shape_v,
                "scale_param": scale_v,
                "location_param": loc_v,
            }
        )

    @property
    def theoretical_mean_amplitude(self) -> float:
        match self.kind:
            case "rayleigh":
                return self.scale_param * math.sqrt(0.5 * math.pi)
            case "weibull":
                return self.scale_param * math.gamma(1.0 + 1.0 / self.shape_param)
            case "log-normal":
                return math.exp(
                    self.location_param + 0.5 * self.scale_param * self.scale_param
                )
            case "k-distribution":
                nu = self.shape_param
                return (
                    math.sqrt(self.scale_param / nu)
                    * math.gamma(nu + 0.5)
                    * math.gamma(1.5)
                    / math.gamma(nu)
                )
            case _:
                assert_never(self.kind)

    @property
    def theoretical_mean_power(self) -> float:
        match self.kind:
            case "rayleigh":
                return 2.0 * self.scale_param * self.scale_param
            case "weibull":
                return (self.scale_param**2) * math.gamma(1.0 + 2.0 / self.shape_param)
            case "log-normal":
                return math.exp(
                    2.0 * self.location_param + 2.0 * self.scale_param * self.scale_param
                )
            case "k-distribution":
                return self.scale_param
            case _:
                assert_never(self.kind)

    @property
    def theoretical_power_variance(self) -> float:
        mean_p = self.theoretical_mean_power
        match self.kind:
            case "rayleigh":
                return mean_p * mean_p
            case "weibull":
                m4 = (self.scale_param**4) * math.gamma(1.0 + 4.0 / self.shape_param)
                return m4 - mean_p * mean_p
            case "log-normal":
                s2 = self.scale_param * self.scale_param
                m4 = math.exp(4.0 * self.location_param + 8.0 * s2)
                return m4 - mean_p * mean_p
            case "k-distribution":
                return (self.scale_param**2) * (1.0 + 2.0 / self.shape_param)
            case _:
                assert_never(self.kind)

    def _sample_amplitude(
        self, key: PRNGKey, shape: tuple[int, ...], dtype: jnp.dtype, /
    ) -> Array:
        match self.kind:
            case "rayleigh":
                scale = jnp.asarray(self.scale_param, dtype=dtype)
                two = jnp.asarray(2.0, dtype=dtype)
                return scale * jnp.sqrt(
                    two * jr.exponential(key, shape=shape, dtype=dtype)
                )
            case "weibull":
                scale = jnp.asarray(self.scale_param, dtype=dtype)
                inv_k = jnp.asarray(1.0 / self.shape_param, dtype=dtype)
                exp_draw = jr.exponential(key, shape=shape, dtype=dtype)
                return scale * jnp.power(exp_draw, inv_k)
            case "log-normal":
                mu = jnp.asarray(self.location_param, dtype=dtype)
                sigma = jnp.asarray(self.scale_param, dtype=dtype)
                return jnp.exp(mu + sigma * jr.normal(key, shape=shape, dtype=dtype))
            case "k-distribution":
                k_tex, k_spec = jr.split(key)
                nu = jnp.asarray(self.shape_param, dtype=dtype)
                tex = jnp.asarray(
                    self.scale_param / self.shape_param, dtype=dtype
                ) * jr.gamma(k_tex, nu, shape=shape, dtype=dtype)
                speckle = jr.exponential(k_spec, shape=shape, dtype=dtype)
                return jnp.sqrt(tex * speckle)
            case _:
                assert_never(self.kind)

    @checked
    def sample(
        self,
        key: PRNGKey,
        shape: tuple[int, ...] = (),
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> Array:
        """Sample radar clutter in the configured amplitude or power domain."""
        resolved_dtype = _real_dtype(dtype)
        resolved_shape = _normalize_shape(shape)
        amp = self._sample_amplitude(key, resolved_shape, resolved_dtype)
        return amp if self.domain == "amplitude" else amp * amp

    @checked
    def sample_complex(
        self,
        key: PRNGKey,
        shape: tuple[int, ...] = (),
        /,
        *,
        dtype: DTypeLike = jnp.complex128,
    ) -> Array:
        """Sample circularly symmetric complex clutter with exact envelope law."""
        c_dtype = _complex_dtype(dtype)
        r_dtype = jnp.dtype(
            jnp.float64 if c_dtype == jnp.dtype(jnp.complex128) else jnp.float32
        )
        resolved_shape = _normalize_shape(shape)
        k_amp, k_phase = jr.split(key)
        amp = self._sample_amplitude(k_amp, resolved_shape, r_dtype)
        phase = jr.uniform(
            k_phase,
            shape=resolved_shape,
            minval=jnp.asarray(0.0, dtype=r_dtype),
            maxval=jnp.asarray(2.0 * math.pi, dtype=r_dtype),
            dtype=r_dtype,
        )
        return jax.lax.complex(amp * jnp.cos(phase), amp * jnp.sin(phase))


@final
class FadingEnvelopeLaw(StrictModule, NonTrainableState):
    """Rayleigh, Rician, and Nakagami-m RF multipath fading laws."""

    kind: FadingKind = eqx.field(static=True)
    mean_power: float = eqx.field(static=True)
    k_factor: float = eqx.field(static=True)
    nakagami_m: float = eqx.field(static=True)
    los_phase_rad: float = eqx.field(static=True)
    law_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: FadingKind = "rayleigh",
        mean_power: float = 1.0,
        k_factor: float = 0.0,
        nakagami_m: float = 1.0,
        los_phase_rad: float = 0.0,
    ) -> None:
        resolved_kind = parse(kind, FadingKind, "kind")
        omega = positive_finite_float(mean_power, "mean_power")
        k_val = _nonnegative_finite_float(k_factor, "k_factor")
        m_val = positive_finite_float(nakagami_m, "nakagami_m")
        if m_val < 0.5:
            raise ValueError("nakagami_m must be at least 0.5.")
        phi = finite_real_scalar(los_phase_rad, "los_phase_rad")
        self.kind = resolved_kind
        self.mean_power = omega
        self.k_factor = k_val
        self.nakagami_m = m_val
        self.los_phase_rad = phi
        self.law_id = canonical_fingerprint(
            {
                "kind": "fading-envelope-law",
                "fading": resolved_kind,
                "mean_power": omega,
                "k_factor": k_val,
                "nakagami_m": m_val,
                "los_phase_rad": phi,
            }
        )

    @property
    def theoretical_mean_power(self) -> float:
        return self.mean_power

    @property
    def theoretical_power_variance(self) -> float:
        omega2 = self.mean_power * self.mean_power
        match self.kind:
            case "rayleigh":
                return omega2
            case "rician":
                k = self.k_factor
                return omega2 * (2.0 * k + 1.0) / ((k + 1.0) ** 2)
            case "nakagami-m":
                return omega2 / self.nakagami_m
            case _:
                assert_never(self.kind)

    @property
    def theoretical_mean_amplitude(self) -> float:
        match self.kind:
            case "rayleigh":
                return math.sqrt(0.25 * math.pi * self.mean_power)
            case "rician":
                k = self.k_factor
                # Exact Laguerre L_{1/2}(-K) via Bessel I0/I1 identity.
                half_k = 0.5 * k
                arg = jnp.asarray(half_k, dtype=jnp.float64)
                i1e = float(jax.lax.bessel_i1e(arg))
                i0e = float(jax.lax.bessel_i0e(arg))
                return math.sqrt(0.25 * math.pi * self.mean_power * (k + 1.0)) * (
                    i0e + (k / (k + 1.0)) * i1e
                )
            case "nakagami-m":
                m = self.nakagami_m
                # The gamma ratio remains finite after either gamma overflows.
                ratio = math.exp(math.lgamma(m + 0.5) - math.lgamma(m))
                return math.sqrt(self.mean_power / m) * ratio
            case _:
                assert_never(self.kind)

    @checked
    def sample_complex(
        self,
        key: PRNGKey,
        shape: tuple[int, ...] = (),
        /,
        *,
        dtype: DTypeLike = jnp.complex128,
    ) -> Array:
        """Sample complex baseband channel gain ``h``."""
        c_dtype = _complex_dtype(dtype)
        r_dtype = jnp.dtype(
            jnp.float64 if c_dtype == jnp.dtype(jnp.complex128) else jnp.float32
        )
        resolved_shape = _normalize_shape(shape)
        k1, k2 = jr.split(key)
        match self.kind:
            case "rayleigh":
                sigma = jnp.asarray(math.sqrt(0.5 * self.mean_power), dtype=r_dtype)
                re = sigma * jr.normal(k1, shape=resolved_shape, dtype=r_dtype)
                im = sigma * jr.normal(k2, shape=resolved_shape, dtype=r_dtype)
                return jax.lax.complex(re, im)
            case "rician":
                k = self.k_factor
                v = math.sqrt(self.mean_power * k / (k + 1.0))
                sigma = jnp.asarray(
                    math.sqrt(0.5 * self.mean_power / (k + 1.0)), dtype=r_dtype
                )
                los_re = jnp.asarray(v * math.cos(self.los_phase_rad), dtype=r_dtype)
                los_im = jnp.asarray(v * math.sin(self.los_phase_rad), dtype=r_dtype)
                re = los_re + sigma * jr.normal(k1, shape=resolved_shape, dtype=r_dtype)
                im = los_im + sigma * jr.normal(k2, shape=resolved_shape, dtype=r_dtype)
                return jax.lax.complex(re, im)
            case "nakagami-m":
                m = jnp.asarray(self.nakagami_m, dtype=r_dtype)
                scale = jnp.asarray(self.mean_power / self.nakagami_m, dtype=r_dtype)
                power = scale * jr.gamma(k1, m, shape=resolved_shape, dtype=r_dtype)
                amp = jnp.sqrt(power)
                phase = jr.uniform(
                    k2,
                    shape=resolved_shape,
                    minval=jnp.asarray(0.0, dtype=r_dtype),
                    maxval=jnp.asarray(2.0 * math.pi, dtype=r_dtype),
                    dtype=r_dtype,
                )
                return jax.lax.complex(amp * jnp.cos(phase), amp * jnp.sin(phase))
            case _:
                assert_never(self.kind)

    @checked
    def sample_envelope(
        self,
        key: PRNGKey,
        shape: tuple[int, ...] = (),
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> Array:
        """Sample nonnegative fading envelope ``|h|``."""
        r_dtype = _real_dtype(dtype)
        c_dtype = jnp.complex128 if r_dtype == jnp.dtype(jnp.float64) else jnp.complex64
        return jnp.abs(self.sample_complex(key, shape, dtype=c_dtype)).astype(r_dtype)


def _bessel_j0(x: Array, /) -> Array:
    """Evaluate J0 with a local series, backward recurrence, and Hankel expansion."""
    abs_x = jnp.abs(x)
    small = abs_x < 1.0
    large = abs_x > 24.0

    # The direct series avoids the overflow of backward recurrence near zero.
    series_x = jnp.where(small, x, 0.0)
    z = -0.25 * series_x * series_x
    coefficients = tuple(1.0 / (math.factorial(k) ** 2) for k in range(10))
    series = jnp.polyval(jnp.asarray(coefficients[::-1], dtype=x.dtype), z)

    recurrence_x = jnp.where(small | large, 1.0, abs_x)
    recurrence = jax.scipy.special.bessel_jn(recurrence_x, v=0, n_iter=60)[0]

    # DLMF 10.17.1 and 10.17.3, optimally well before the least term for |x| > 24.
    asymptotic_x = jnp.where(large, abs_x, 24.0)
    a = 1.0
    p = [a]
    q: list[float] = []
    for k in range(1, 19):
        a *= -((2 * k - 1) ** 2) / (8 * k)
        (q if k % 2 else p).append((-1.0) ** (k // 2) * a)
    inv_x = 1.0 / asymptotic_x
    inv_x2 = inv_x * inv_x
    p_val = jnp.polyval(jnp.asarray(p[::-1], dtype=x.dtype), inv_x2)
    q_val = inv_x * jnp.polyval(jnp.asarray(q[::-1], dtype=x.dtype), inv_x2)
    sin_x = jnp.sin(asymptotic_x)
    cos_x = jnp.cos(asymptotic_x)
    hankel = ((cos_x + sin_x) * p_val - (sin_x - cos_x) * q_val) / (
        math.sqrt(math.pi) * jnp.sqrt(asymptotic_x)
    )
    return jnp.where(small, series, jnp.where(large, hankel, recurrence))


@final
class JakesDopplerProcess(StrictModule, NonTrainableState):
    """Zheng–Xiao sum-of-sinusoids Clarke/Jakes fading process with exact ``J_0`` autocorrelation."""

    max_doppler_hz: float = eqx.field(static=True)
    num_sinusoids: int = eqx.field(static=True)
    mean_power: float = eqx.field(static=True)
    process_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_doppler_hz: float,
        num_sinusoids: int = 32,
        mean_power: float = 1.0,
    ) -> None:
        fd = _nonnegative_finite_float(max_doppler_hz, "max_doppler_hz")
        m = positive_integer(num_sinusoids, "num_sinusoids")
        omega = positive_finite_float(mean_power, "mean_power")
        self.max_doppler_hz = fd
        self.num_sinusoids = m
        self.mean_power = omega
        self.process_id = canonical_fingerprint(
            {
                "kind": "jakes-doppler-process",
                "max_doppler_hz": fd,
                "num_sinusoids": m,
                "mean_power": omega,
            }
        )

    def theoretical_autocorrelation(self, lags_s: ArrayLike, /) -> Array:
        """Return exact Clarke/Jakes autocorrelation ``mean_power * J_0(2π f_D τ)``."""
        lags = jnp.asarray(lags_s, dtype=jnp.float64)
        arg = jnp.asarray(2.0 * math.pi * self.max_doppler_hz, dtype=jnp.float64) * lags
        return jnp.asarray(self.mean_power, dtype=jnp.float64) * _bessel_j0(arg)

    @checked
    def sample(
        self,
        key: PRNGKey,
        times_s: ArrayLike,
        /,
        *,
        batch_shape: tuple[int, ...] = (),
        dtype: DTypeLike = jnp.complex128,
    ) -> Array:
        """Sample complex temporal fading paths of shape ``(*batch_shape, len(times_s))``."""
        c_dtype = _complex_dtype(dtype)
        r_dtype = jnp.dtype(
            jnp.float64 if c_dtype == jnp.dtype(jnp.complex128) else jnp.float32
        )
        times = jnp.asarray(times_s, dtype=r_dtype)
        if times.ndim != 1 or times.shape[0] == 0:
            raise ValueError("times_s must be a nonempty 1D array.")
        bshape = _normalize_shape(batch_shape)
        m = self.num_sinusoids
        k_theta, k_phi, k_psi = jr.split(key, 3)
        pi = jnp.asarray(math.pi, dtype=r_dtype)
        theta = jr.uniform(
            k_theta, shape=(*bshape, 1), minval=-pi, maxval=pi, dtype=r_dtype
        )
        phi = jr.uniform(k_phi, shape=(*bshape, m), minval=-pi, maxval=pi, dtype=r_dtype)
        psi = jr.uniform(k_psi, shape=(*bshape, m), minval=-pi, maxval=pi, dtype=r_dtype)
        n_idx = jnp.arange(1, m + 1, dtype=r_dtype)
        alpha = (
            jnp.asarray(2.0 * math.pi, dtype=r_dtype) * n_idx - pi + theta
        ) / jnp.asarray(4.0 * float(m), dtype=r_dtype)
        omega_d = jnp.asarray(2.0 * math.pi * self.max_doppler_hz, dtype=r_dtype)
        arg_i = omega_d * jnp.cos(alpha)[..., :, None] * times + phi[..., :, None]
        arg_q = omega_d * jnp.sin(alpha)[..., :, None] * times + psi[..., :, None]
        scale = jnp.asarray(math.sqrt(self.mean_power / float(m)), dtype=r_dtype)
        in_phase = scale * jnp.sum(jnp.cos(arg_i), axis=-2)
        quadrature = scale * jnp.sum(jnp.sin(arg_q), axis=-2)
        return jax.lax.complex(in_phase, quadrature)


def exponential_correlation_matrix(size: int, rho: complex | float, /) -> Array:
    """Build Hermitian Toeplitz exponential correlation matrix ``R[i, j] = rho^(i - j)``."""
    n = positive_integer(size, "size")
    c_rho = complex(rho)
    if not (math.isfinite(c_rho.real) and math.isfinite(c_rho.imag)) or abs(c_rho) >= 1.0:
        raise ValueError("Correlation coefficient rho must satisfy |rho| < 1.")
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    mat = np.where(
        diff >= 0,
        np.power(c_rho, np.maximum(diff, 0)),
        np.power(np.conj(c_rho), np.maximum(-diff, 0)),
    )
    return jnp.asarray(mat, dtype=jnp.complex128)


@final
class KroneckerSpatialCorrelation(StrictModule, NonTrainableState):
    """Kronecker MIMO spatial correlation ``H = L_rx H_w L_tx^H`` via native Cholesky."""

    __strict_contract__ = True

    tx_factor: Complex[_TxDim, _TxDim]
    rx_factor: Complex[_RxDim, _RxDim]
    successful: Bool[Scalar]
    correlation_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        tx_covariance: ArrayLike,
        rx_covariance: ArrayLike,
        /,
        *,
        loading: float = 0.0,
    ) -> None:
        r_tx = jnp.asarray(tx_covariance, dtype=jnp.complex128)
        r_rx = jnp.asarray(rx_covariance, dtype=jnp.complex128)
        if r_tx.ndim != 2 or r_tx.shape[0] != r_tx.shape[1] or r_tx.shape[0] == 0:
            raise ValueError("tx_covariance must be a nonempty square Hermitian matrix.")
        if r_rx.ndim != 2 or r_rx.shape[0] != r_rx.shape[1] or r_rx.shape[0] == 0:
            raise ValueError("rx_covariance must be a nonempty square Hermitian matrix.")
        tx_res = shrink_covariance(
            r_tx,
            r_tx.shape[0],
            method="diagonal-loading",
            loading=loading,
            compute_cholesky=True,
        )
        rx_res = shrink_covariance(
            r_rx,
            r_rx.shape[0],
            method="diagonal-loading",
            loading=loading,
            compute_cholesky=True,
        )
        if tx_res.cholesky_factor is None or rx_res.cholesky_factor is None:
            raise ValueError("Kronecker covariance Cholesky factorization failed.")
        self.tx_factor = tx_res.cholesky_factor
        self.rx_factor = rx_res.cholesky_factor
        self.successful = tx_res.successful & rx_res.successful
        self.correlation_id = canonical_fingerprint(
            {
                "kind": "kronecker-spatial-correlation",
                "tx": array_tree_fingerprint(np.asarray(r_tx)),
                "rx": array_tree_fingerprint(np.asarray(r_rx)),
                "loading": float(loading),
            }
        )

    def correlate(self, iid_channel: ArrayLike, /) -> Array:
        """Apply Kronecker correlation ``L_rx @ H_w @ L_tx^H`` to ``(..., rx, tx)`` array."""
        h_w = jnp.asarray(iid_channel, dtype=self.rx_factor.dtype)
        n_rx = self.rx_factor.shape[0]
        n_tx = self.tx_factor.shape[0]
        if h_w.ndim < 2 or h_w.shape[-2:] != (n_rx, n_tx):
            raise ValueError(f"iid_channel must end with shape ({n_rx}, {n_tx}).")
        return ein.contract(
            "ri,...ij,tj->...rt",
            self.rx_factor,
            h_w,
            jnp.conj(self.tx_factor),
        )

    @checked
    def sample(
        self,
        key: PRNGKey,
        *,
        batch_shape: tuple[int, ...] = (),
        dtype: DTypeLike = jnp.complex128,
    ) -> Array:
        """Sample correlated MIMO channel matrices of shape ``(*batch_shape, n_rx, n_tx)``."""
        c_dtype = _complex_dtype(dtype)
        r_dtype = jnp.dtype(
            jnp.float64 if c_dtype == jnp.dtype(jnp.complex128) else jnp.float32
        )
        bshape = _normalize_shape(batch_shape)
        n_rx = self.rx_factor.shape[0]
        n_tx = self.tx_factor.shape[0]
        k1, k2 = jr.split(key)
        inv_sqrt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=r_dtype)
        h_w = jax.lax.complex(
            inv_sqrt2 * jr.normal(k1, shape=(*bshape, n_rx, n_tx), dtype=r_dtype),
            inv_sqrt2 * jr.normal(k2, shape=(*bshape, n_rx, n_tx), dtype=r_dtype),
        )
        return self.correlate(h_w).astype(c_dtype)


@final
class TappedDelayLineChannel(StrictModule, NonTrainableState):
    """Parametric wideband Tapped Delay Line (TDL) multipath fading channel."""

    __strict_contract__ = True

    delays_s: Float64[_TapDim]
    powers_linear: Float64[_TapDim]
    k_factors: Float64[_TapDim]
    max_doppler_hz: float = eqx.field(static=True)
    num_sinusoids: int = eqx.field(static=True)
    channel_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        delays_s: ConvertibleToArray,
        powers_linear: ConvertibleToArray,
        k_factors: ConvertibleToArray | None = None,
        max_doppler_hz: float = 0.0,
        num_sinusoids: int = 16,
        normalize_power: bool = True,
    ) -> None:
        delays = np.asarray(delays_s, dtype=np.float64)
        powers = np.asarray(powers_linear, dtype=np.float64)
        if delays.ndim != 1 or delays.size == 0 or powers.shape != delays.shape:
            raise ValueError(
                "delays_s and powers_linear must be matching nonempty 1D arrays."
            )
        if not np.all(np.isfinite(delays)) or np.any(delays < 0.0):
            raise ValueError("delays_s must be finite and nonnegative.")
        if (
            not np.all(np.isfinite(powers))
            or np.any(powers < 0.0)
            or float(np.sum(powers)) <= 0.0
        ):
            raise ValueError(
                "powers_linear must be finite, nonnegative, and have positive sum."
            )
        if normalize_power:
            powers = powers / float(np.sum(powers))
        if k_factors is None:
            ks = np.zeros_like(delays)
        else:
            ks = np.asarray(k_factors, dtype=np.float64)
            if (
                ks.shape != delays.shape
                or not np.all(np.isfinite(ks))
                or np.any(ks < 0.0)
            ):
                raise ValueError(
                    "k_factors must match delays_s and be finite nonnegative."
                )
        fd = _nonnegative_finite_float(max_doppler_hz, "max_doppler_hz")
        m = positive_integer(num_sinusoids, "num_sinusoids")
        self.delays_s = jnp.asarray(delays, dtype=jnp.float64)
        self.powers_linear = jnp.asarray(powers, dtype=jnp.float64)
        self.k_factors = jnp.asarray(ks, dtype=jnp.float64)
        self.max_doppler_hz = fd
        self.num_sinusoids = m
        self.channel_id = canonical_fingerprint(
            {
                "kind": "tapped-delay-line-channel",
                "delays": array_tree_fingerprint(delays),
                "powers": array_tree_fingerprint(powers),
                "k_factors": array_tree_fingerprint(ks),
                "max_doppler_hz": fd,
                "num_sinusoids": m,
            }
        )

    @checked
    def sample_taps(
        self,
        key: PRNGKey,
        times_s: ArrayLike,
        /,
        *,
        batch_shape: tuple[int, ...] = (),
        dtype: DTypeLike = jnp.complex128,
    ) -> Array:
        """Sample complex tap trajectories ``(*batch_shape, num_taps, len(times_s))``."""
        c_dtype = _complex_dtype(dtype)
        r_dtype = jnp.dtype(
            jnp.float64 if c_dtype == jnp.dtype(jnp.complex128) else jnp.float32
        )
        bshape = _normalize_shape(batch_shape)
        num_taps = self.delays_s.shape[0]
        jakes = JakesDopplerProcess(
            max_doppler_hz=self.max_doppler_hz,
            num_sinusoids=self.num_sinusoids,
            mean_power=1.0,
        )
        diffuse = jakes.sample(
            key, times_s, batch_shape=(*bshape, num_taps), dtype=c_dtype
        )
        p = self.powers_linear.astype(r_dtype)
        k = self.k_factors.astype(r_dtype)
        one = jnp.asarray(1.0, dtype=r_dtype)
        diff_scale = jnp.sqrt(p / (k + one))
        los_amp = jnp.sqrt(p * k / (k + one))
        shape = (1,) * len(bshape) + (num_taps, 1)
        return (
            los_amp.reshape(shape).astype(c_dtype)
            + diff_scale.reshape(shape).astype(c_dtype) * diffuse
        )

    def frequency_response(self, taps: ArrayLike, frequencies_hz: ArrayLike, /) -> Array:
        """Synthesize wideband CFR ``H(..., freq, time)`` from ``taps(..., tap, time)``."""
        tap_arr = jnp.asarray(taps, dtype=jnp.complex128)
        freqs = jnp.asarray(frequencies_hz, dtype=jnp.float64)
        if freqs.ndim != 1 or freqs.shape[0] == 0:
            raise ValueError("frequencies_hz must be a nonempty 1D array.")
        if tap_arr.ndim < 2 or tap_arr.shape[-2] != self.delays_s.shape[0]:
            raise ValueError("taps penultimate axis must match num_taps.")
        phasor = compensated_phasor(
            freqs[:, None], self.delays_s[None, :], sign=-1
        ).astype(tap_arr.dtype)
        return ein.contract("fl,...lt->...ft", phasor, tap_arr)


@final
class ClusteredDelayLineChannel(StrictModule, NonTrainableState):
    """Parametric MIMO Clustered Delay Line (CDL) geometric multipath channel."""

    __strict_contract__ = True

    delays_s: Float64[_TapDim]
    powers_linear: Float64[_TapDim]
    aod_azimuth_rad: Float64[_TapDim]
    aoa_azimuth_rad: Float64[_TapDim]
    aod_zenith_rad: Float64[_TapDim]
    aoa_zenith_rad: Float64[_TapDim]
    angular_spread_rad: float = eqx.field(static=True)
    num_rays_per_cluster: int = eqx.field(static=True)
    max_doppler_hz: float = eqx.field(static=True)
    channel_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        delays_s: ConvertibleToArray,
        powers_linear: ConvertibleToArray,
        aod_azimuth_rad: ConvertibleToArray,
        aoa_azimuth_rad: ConvertibleToArray,
        aod_zenith_rad: ConvertibleToArray | None = None,
        aoa_zenith_rad: ConvertibleToArray | None = None,
        angular_spread_rad: float = 0.05,
        num_rays_per_cluster: int = 8,
        max_doppler_hz: float = 0.0,
        normalize_power: bool = True,
    ) -> None:
        delays = np.asarray(delays_s, dtype=np.float64)
        powers = np.asarray(powers_linear, dtype=np.float64)
        aod_az = np.asarray(aod_azimuth_rad, dtype=np.float64)
        aoa_az = np.asarray(aoa_azimuth_rad, dtype=np.float64)
        if (
            delays.ndim != 1
            or delays.size == 0
            or powers.shape != delays.shape
            or aod_az.shape != delays.shape
            or aoa_az.shape != delays.shape
        ):
            raise ValueError("CDL cluster arrays must be matching nonempty 1D arrays.")
        if np.any(delays < 0.0) or np.any(powers < 0.0) or float(np.sum(powers)) <= 0.0:
            raise ValueError("delays_s must be nonnegative and powers_linear positive.")
        if normalize_power:
            powers = powers / float(np.sum(powers))
        aod_zen = (
            np.full_like(delays, 0.5 * math.pi)
            if aod_zenith_rad is None
            else np.asarray(aod_zenith_rad, dtype=np.float64)
        )
        aoa_zen = (
            np.full_like(delays, 0.5 * math.pi)
            if aoa_zenith_rad is None
            else np.asarray(aoa_zenith_rad, dtype=np.float64)
        )
        if aod_zen.shape != delays.shape or aoa_zen.shape != delays.shape:
            raise ValueError("Zenith angle arrays must match delays_s shape.")
        spread = _nonnegative_finite_float(angular_spread_rad, "angular_spread_rad")
        rays = positive_integer(num_rays_per_cluster, "num_rays_per_cluster")
        fd = _nonnegative_finite_float(max_doppler_hz, "max_doppler_hz")
        self.delays_s = jnp.asarray(delays, dtype=jnp.float64)
        self.powers_linear = jnp.asarray(powers, dtype=jnp.float64)
        self.aod_azimuth_rad = jnp.asarray(aod_az, dtype=jnp.float64)
        self.aoa_azimuth_rad = jnp.asarray(aoa_az, dtype=jnp.float64)
        self.aod_zenith_rad = jnp.asarray(aod_zen, dtype=jnp.float64)
        self.aoa_zenith_rad = jnp.asarray(aoa_zen, dtype=jnp.float64)
        self.angular_spread_rad = spread
        self.num_rays_per_cluster = rays
        self.max_doppler_hz = fd
        self.channel_id = canonical_fingerprint(
            {
                "kind": "clustered-delay-line-channel",
                "delays": array_tree_fingerprint(delays),
                "powers": array_tree_fingerprint(powers),
                "aod_az": array_tree_fingerprint(aod_az),
                "aoa_az": array_tree_fingerprint(aoa_az),
                "angular_spread_rad": spread,
                "num_rays_per_cluster": rays,
                "max_doppler_hz": fd,
            }
        )

    @checked
    def sample_mimo_taps(
        self,
        key: PRNGKey,
        tx_positions_wavelengths: ArrayLike,
        rx_positions_wavelengths: ArrayLike,
        times_s: ArrayLike,
        /,
    ) -> Array:
        """Synthesize geometric MIMO tap tensor ``(num_clusters, n_rx, n_tx, len(times_s))``."""
        tx_pos = jnp.asarray(tx_positions_wavelengths, dtype=jnp.float64)
        rx_pos = jnp.asarray(rx_positions_wavelengths, dtype=jnp.float64)
        times = jnp.asarray(times_s, dtype=jnp.float64)
        if (
            tx_pos.ndim != 2
            or tx_pos.shape[1] != 3
            or rx_pos.ndim != 2
            or rx_pos.shape[1] != 3
        ):
            raise ValueError("tx/rx positions must have shape (num_antennas, 3).")
        if times.ndim != 1 or times.shape[0] == 0:
            raise ValueError("times_s must be a nonempty 1D array.")
        n_c = self.delays_s.shape[0]
        n_r = self.num_rays_per_cluster
        k_phi, k_off = jr.split(key)
        pi = jnp.asarray(math.pi, dtype=jnp.float64)
        ray_phases = jr.uniform(
            k_phi, shape=(n_c, n_r), minval=-pi, maxval=pi, dtype=jnp.float64
        )
        offsets = jnp.asarray(self.angular_spread_rad, dtype=jnp.float64) * jr.normal(
            k_off, shape=(2, n_c, n_r), dtype=jnp.float64
        )
        phi_d = self.aod_azimuth_rad[:, None] + offsets[0]
        phi_a = self.aoa_azimuth_rad[:, None] + offsets[1]
        th_d = jnp.broadcast_to(self.aod_zenith_rad[:, None], phi_d.shape)
        th_a = jnp.broadcast_to(self.aoa_zenith_rad[:, None], phi_a.shape)
        # Unit spherical wavevectors (n_c, n_r, 3).
        u_tx = jnp.stack(
            (
                jnp.sin(th_d) * jnp.cos(phi_d),
                jnp.sin(th_d) * jnp.sin(phi_d),
                jnp.cos(th_d),
            ),
            axis=-1,
        )
        u_rx = jnp.stack(
            (
                jnp.sin(th_a) * jnp.cos(phi_a),
                jnp.sin(th_a) * jnp.sin(phi_a),
                jnp.cos(th_a),
            ),
            axis=-1,
        )
        two_pi = jnp.asarray(2.0 * math.pi, dtype=jnp.float64)
        tx_phase = two_pi * ein.contract("crd,nd->crn", u_tx, tx_pos)
        rx_phase = two_pi * ein.contract("crd,md->crm", u_rx, rx_pos)
        a_tx = jax.lax.complex(jnp.cos(tx_phase), jnp.sin(tx_phase))
        a_rx = jax.lax.complex(jnp.cos(rx_phase), jnp.sin(rx_phase))
        doppler_phase = (
            two_pi
            * jnp.asarray(self.max_doppler_hz, dtype=jnp.float64)
            * jnp.cos(phi_a)[..., None]
            * times[None, None, :]
            + ray_phases[..., None]
        )
        ray_time = jax.lax.complex(jnp.cos(doppler_phase), jnp.sin(doppler_phase))
        amp = jnp.sqrt(self.powers_linear / float(n_r)).astype(jnp.complex128)
        return amp[:, None, None, None] * ein.contract(
            "crm,crn,crt->cmnt", a_rx, a_tx, ray_time
        )


__all__ = [
    "ClusteredDelayLineChannel",
    "ClutterDistributionKind",
    "ClutterDomain",
    "FadingEnvelopeLaw",
    "FadingKind",
    "JakesDopplerProcess",
    "KroneckerSpatialCorrelation",
    "RadarClutterLaw",
    "SwerlingCase",
    "SwerlingRCSLaw",
    "TappedDelayLineChannel",
    "exponential_correlation_matrix",
]
