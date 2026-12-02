#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Nonlinear spectral ocean wave surfaces and 6-DOF matrix-exponential seakeeping.

Provides:

* ``JONSWAPWaveSpectrum`` normalized so ``∫_0^∞ S(ω) dω = (H_s / 4)^2`` to
  quadrature precision via composite Gauss–Legendre integration.
* ``MitsuyasuGodaSpreading`` frequency-dependent ``cos^(2s)`` directional
  spreading normalized analytically so ``∫_{-π}^{π} D(θ, ω) dθ = 1``.
* ``NonlinearOceanSurfacePlan`` and ``PreparedNonlinearOceanSurface``:
  - Multi-tile incommensurate periodic 2D FFT linear wave synthesis;
  - Fixed-iteration (default 6-step) Newton Lagrangian choppy-surface inversion
    using periodic FFT-prefiltered cubic B-spline evaluation and native
    ``phydrax.linalg`` local-block solves, with explicit Jacobian fold-over
    (``J <= 0``) detection and count evidence;
  - Rank-``R`` Nyström low-rank second-order Sharma–Dean / Forristall
    bound-wave decomposition eigendecomposed via ``phydrax.linalg.eigen``,
    reducing ``O(N^4)`` quadratic pair sums to ``2R`` batched 2D FFTs.
* ``RigidBodySeakeepingPlan``: 6-DOF linear damped seakeeping integrated via
  exact ``phydrax.linalg`` matrix exponential and ``phi_1`` actions, directly
  composable with ``MarineFrequencySystem``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_bytes_digest, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar
from ...ein import contract
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSystem,
    matrix_exponential_action,
    MatrixFunctionPolicy,
    MatrixFunctionStatus,
    OperatorProperties,
    prepare_local_block_factorization,
    solve,
    solve_local_blocks_detailed,
)
from ...linalg.eigen import DenseEigh, Eigenproblem, eigensolve, EigenSolvePolicy
from ...typing import (
    as_array,
    Bool,
    Complex128,
    Dim,
    Float64,
    parse,
    PRNGKey,
    Scalar,
    Scope,
)
from ._frequency import MarineFrequencySystem


class WaveGridXDim(Dim):
    """Spatial/spectral first horizontal tile axis."""


class WaveGridYDim(Dim):
    """Spatial/spectral second horizontal tile axis."""


class WaveRankDim(Dim):
    """Nyström low-rank second-order interaction mode axis."""


class SeakeepingStepDim(Dim):
    """Time-step axis of a 6-DOF seakeeping trajectory."""


_SEAKEEPING_DOF: int = 6
_SEAKEEPING_STATE_DIM: int = 12


def _positive_finite_scalar(value: float, name: str, /) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return scalar


def _nonnegative_finite_scalar(value: float, name: str, /) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _jonswap_unnormalized_integral(
    gamma: float, sigma_low: float, sigma_high: float, /
) -> float:
    """Compute ``∫_0^∞ (ω_p^4 / ω^5) exp(-1.25 (ω_p/ω)^4) γ^{r(ω)} dω`` to ~1e-14.

    Splits at ``ω_p`` and maps ``[ω_p, ∞)`` to ``u = ω_p / ω ∈ (0, 1]`` where
    the integrand is smooth and vanishes as ``u^3`` at ``u = 0``.
    """
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def _integrate_low(a: float, b: float) -> float:
        x = 0.5 * (b - a) * nodes + 0.5 * (b + a)
        w = 0.5 * (b - a) * weights
        r = np.exp(-0.5 * ((x - 1.0) / sigma_low) ** 2)
        val = (1.0 / (x**5)) * np.exp(-1.25 / (x**4)) * (gamma**r)
        return float(np.sum(w * val))

    def _integrate_high_u(a: float, b: float) -> float:
        u = 0.5 * (b - a) * nodes + 0.5 * (b + a)
        w = 0.5 * (b - a) * weights
        r = np.exp(-0.5 * (((1.0 / u) - 1.0) / sigma_high) ** 2)
        val = (u**3) * np.exp(-1.25 * (u**4)) * (gamma**r)
        return float(np.sum(w * val))

    # Below x = 0.25, exp(-1.25 / x^4) < 1e-139.
    low_part = _integrate_low(0.25, 0.75) + _integrate_low(0.75, 1.0)
    high_part = _integrate_high_u(0.0, 0.6) + _integrate_high_u(0.6, 1.0)
    # The change to dimensionless frequency cancels omega_p from the integral.
    return low_part + high_part


@final
class JONSWAPWaveSpectrum(StrictModule, NonTrainableState):
    """JONSWAP ocean wave energy density spectrum normalized to ``(H_s / 4)^2``."""

    significant_wave_height_m: float = eqx.field(static=True)
    peak_period_s: float = eqx.field(static=True)
    gamma: float = eqx.field(static=True)
    sigma_low: float = eqx.field(static=True)
    sigma_high: float = eqx.field(static=True)
    gravity_m_s2: float = eqx.field(static=True)
    normalization_scale: float = eqx.field(static=True)
    spectrum_id: str = eqx.field(static=True)

    def __init__(
        self,
        significant_wave_height_m: float,
        peak_period_s: float,
        /,
        *,
        gamma: float = 3.3,
        sigma_low: float = 0.07,
        sigma_high: float = 0.09,
        gravity_m_s2: float = 9.80665,
    ) -> None:
        hs = _positive_finite_scalar(
            significant_wave_height_m, "significant_wave_height_m"
        )
        tp = _positive_finite_scalar(peak_period_s, "peak_period_s")
        gam = _positive_finite_scalar(gamma, "gamma")
        if gam < 1.0:
            raise ValueError("JONSWAP peak enhancement factor gamma must be >= 1.0.")
        s_lo = _positive_finite_scalar(sigma_low, "sigma_low")
        s_hi = _positive_finite_scalar(sigma_high, "sigma_high")
        grav = _positive_finite_scalar(gravity_m_s2, "gravity_m_s2")
        raw_int = _jonswap_unnormalized_integral(gam, s_lo, s_hi)
        target_m0 = (hs / 4.0) ** 2
        norm_scale = target_m0 / raw_int
        self.significant_wave_height_m = hs
        self.peak_period_s = tp
        self.gamma = gam
        self.sigma_low = s_lo
        self.sigma_high = s_hi
        self.gravity_m_s2 = grav
        self.normalization_scale = norm_scale
        self.spectrum_id = canonical_fingerprint(
            {
                "kind": "jonswap-wave-spectrum",
                "significant_wave_height_m": hs,
                "peak_period_s": tp,
                "gamma": gam,
                "sigma_low": s_lo,
                "sigma_high": s_hi,
                "gravity_m_s2": grav,
            }
        )

    @property
    def peak_angular_frequency_rad_s(self) -> float:
        return 2.0 * math.pi / self.peak_period_s

    @property
    def target_variance_m2(self) -> float:
        return (self.significant_wave_height_m / 4.0) ** 2

    def spectral_density(self, omega_rad_s: ArrayLike, /) -> Array:
        """Evaluate ``S(ω)`` in ``m^2 s / rad`` with ``∫_0^∞ S(ω) dω = (H_s / 4)^2``."""
        omega = jnp.asarray(omega_rad_s, dtype=jnp.float64)
        omega_p = jnp.asarray(self.peak_angular_frequency_rad_s, dtype=jnp.float64)
        # At ω_p/ω >= 8 exponential suppression makes the density unrepresentable.
        active = omega > omega_p / 8.0
        omega_safe = jnp.where(active, omega, omega_p)
        ratio = omega_p / omega_safe
        sigma = jnp.where(omega_safe <= omega_p, self.sigma_low, self.sigma_high)
        peak_arg = jnp.clip((omega_safe - omega_p) / (sigma * omega_p), -40.0, 40.0)
        peak_exp = jnp.exp(-0.5 * peak_arg * peak_arg)
        gamma_factor = jnp.exp(math.log(self.gamma) * peak_exp)
        ratio4 = ratio**4
        base = ratio4 * jnp.exp(-1.25 * ratio4) / omega_safe
        density = self.normalization_scale * base * gamma_factor
        return jnp.where(active, density, 0.0)

    def dispersion_omega(
        self, wavenumber_rad_m: ArrayLike, /, *, water_depth_m: float | None = None
    ) -> Array:
        """Evaluate linear gravity-wave dispersion ``ω(k)``."""
        k = jnp.asarray(wavenumber_rad_m, dtype=jnp.float64)
        pos = k > 0.0
        k_safe = jnp.where(pos, k, 1.0)
        if water_depth_m is None:
            omega = jnp.sqrt(self.gravity_m_s2 * k_safe)
        else:
            depth = _positive_finite_scalar(water_depth_m, "water_depth_m")
            omega = jnp.sqrt(self.gravity_m_s2 * k_safe * jnp.tanh(k_safe * depth))
        return jnp.where(pos, omega, 0.0)


@final
class MitsuyasuGodaSpreading(StrictModule, NonTrainableState):
    """Frequency-dependent Mitsuyasu–Goda ``cos^(2s)`` directional spreading."""

    mean_direction_rad: float = eqx.field(static=True)
    peak_spreading_exponent: float = eqx.field(static=True)
    peak_angular_frequency_rad_s: float = eqx.field(static=True)
    low_frequency_slope: float = eqx.field(static=True)
    high_frequency_slope: float = eqx.field(static=True)
    min_exponent: float = eqx.field(static=True)
    max_exponent: float = eqx.field(static=True)
    spreading_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mean_direction_rad: float = 0.0,
        peak_spreading_exponent: float = 10.0,
        peak_angular_frequency_rad_s: float = 0.6283185307179586,
        low_frequency_slope: float = 5.0,
        high_frequency_slope: float = -2.5,
        min_exponent: float = 0.5,
        max_exponent: float = 200.0,
    ) -> None:
        mean_dir = finite_real_scalar(mean_direction_rad, "mean_direction_rad")
        s_max = _positive_finite_scalar(
            peak_spreading_exponent, "peak_spreading_exponent"
        )
        omega_p = _positive_finite_scalar(
            peak_angular_frequency_rad_s, "peak_angular_frequency_rad_s"
        )
        lo_slope = finite_real_scalar(low_frequency_slope, "low_frequency_slope")
        hi_slope = finite_real_scalar(high_frequency_slope, "high_frequency_slope")
        s_min = _positive_finite_scalar(min_exponent, "min_exponent")
        s_hi_cap = _positive_finite_scalar(max_exponent, "max_exponent")
        if s_min > s_hi_cap:
            raise ValueError("min_exponent must not exceed max_exponent.")
        self.mean_direction_rad = mean_dir
        self.peak_spreading_exponent = s_max
        self.peak_angular_frequency_rad_s = omega_p
        self.low_frequency_slope = lo_slope
        self.high_frequency_slope = hi_slope
        self.min_exponent = s_min
        self.max_exponent = s_hi_cap
        self.spreading_id = canonical_fingerprint(
            {
                "kind": "mitsuyasu-goda-spreading",
                "mean_direction_rad": mean_dir,
                "peak_spreading_exponent": s_max,
                "peak_angular_frequency_rad_s": omega_p,
                "low_frequency_slope": lo_slope,
                "high_frequency_slope": hi_slope,
                "min_exponent": s_min,
                "max_exponent": s_hi_cap,
            }
        )

    def spreading_exponent(self, omega_rad_s: ArrayLike, /) -> Array:
        """Compute frequency-dependent spreading exponent ``s(ω)``."""
        omega = jnp.asarray(omega_rad_s, dtype=jnp.float64)
        omega_safe = jnp.where(omega > 0.0, omega, self.peak_angular_frequency_rad_s)
        ratio = omega_safe / self.peak_angular_frequency_rad_s
        slope = jnp.where(
            omega_safe <= self.peak_angular_frequency_rad_s,
            self.low_frequency_slope,
            self.high_frequency_slope,
        )
        raw_s = self.peak_spreading_exponent * (ratio**slope)
        return jnp.clip(raw_s, self.min_exponent, self.max_exponent)

    def directional_density(
        self, direction_rad: ArrayLike, omega_rad_s: ArrayLike, /
    ) -> Array:
        """Evaluate normalized ``D(θ, ω)`` satisfying ``∫_{-π}^{π} D(θ, ω) dθ = 1``."""
        theta = jnp.asarray(direction_rad, dtype=jnp.float64)
        s = self.spreading_exponent(omega_rad_s)
        delta = jnp.arctan2(
            jnp.sin(theta - self.mean_direction_rad),
            jnp.cos(theta - self.mean_direction_rad),
        )
        cos_half = jnp.abs(jnp.cos(0.5 * delta))
        nonzero = cos_half > 1.0e-15
        safe_cos = jnp.where(nonzero, cos_half, 1.0)
        log_norm = (
            math.log(2.0)
            + 0.5 * math.log(math.pi)
            + jax.lax.lgamma(s + 0.5)
            - jax.lax.lgamma(s + 1.0)
        )
        density = jnp.exp(2.0 * s * jnp.log(safe_cos) - log_norm)
        return jnp.where(nonzero, density, 0.0)


# ---------------------------------------------------------------------------
# Periodic FFT-prefiltered cubic B-spline interpolation for C^2 wave fields.
# ---------------------------------------------------------------------------


def _cubic_bspline_weights(t: Array, /) -> tuple[Array, Array]:
    """Return 4 cardinal cubic B-spline weights ``w`` and derivatives ``dw/dt``."""
    t2 = t * t
    t3 = t2 * t
    one_m_t = 1.0 - t
    w0 = (one_m_t * one_m_t * one_m_t) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    dw0 = -0.5 * one_m_t * one_m_t
    dw1 = 1.5 * t2 - 2.0 * t
    dw2 = -1.5 * t2 + t + 0.5
    dw3 = 0.5 * t2
    return jnp.stack((w0, w1, w2, w3), axis=-1), jnp.stack((dw0, dw1, dw2, dw3), axis=-1)


def _prefilter_periodic_cubic_bspline(field: Array, /) -> Array:
    """Compute periodic 2D cubic B-spline coefficients via exact FFT deconvolution."""
    nx, ny = field.shape
    fx = jnp.fft.fftfreq(nx)
    fy = jnp.fft.fftfreq(ny)
    bx = (2.0 / 3.0) + (1.0 / 3.0) * jnp.cos(2.0 * math.pi * fx)
    by = (2.0 / 3.0) + (1.0 / 3.0) * jnp.cos(2.0 * math.pi * fy)
    denom = (bx[:, None] * by[None, :]).astype(jnp.complex128)
    return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(field) / denom))


def _eval_periodic_cubic_bspline(
    coeffs: Array,
    points_m: Array,
    domain_length_m: float,
    /,
) -> tuple[Array, Array, Array]:
    """Evaluate a periodic cubic B-spline field and its exact ``(∂/∂x, ∂/∂y)``."""
    nx, ny = coeffs.shape
    scale_x = nx / domain_length_m
    scale_y = ny / domain_length_m
    sx = jnp.mod(points_m[..., 0] * scale_x, float(nx))
    sy = jnp.mod(points_m[..., 1] * scale_y, float(ny))
    ix0 = jnp.floor(sx).astype(jnp.int32)
    iy0 = jnp.floor(sy).astype(jnp.int32)
    tx = sx - ix0.astype(jnp.float64)
    ty = sy - iy0.astype(jnp.float64)
    wx, dwx = _cubic_bspline_weights(tx)
    wy, dwy = _cubic_bspline_weights(ty)
    offsets = jnp.asarray((-1, 0, 1, 2), dtype=jnp.int32).reshape((1,) * ix0.ndim + (4,))
    ix = jnp.mod(ix0[..., None] + offsets, jnp.asarray(nx, dtype=jnp.int32))
    iy = jnp.mod(iy0[..., None] + offsets, jnp.asarray(ny, dtype=jnp.int32))
    patch = coeffs[ix[..., :, None], iy[..., None, :]]
    val = contract("...ab,...a,...b->...", patch, wx, wy)
    dfdx = scale_x * contract("...ab,...a,...b->...", patch, dwx, wy)
    dfdy = scale_y * contract("...ab,...a,...b->...", patch, wx, dwy)
    return val, dfdx, dfdy


# ---------------------------------------------------------------------------
# Multi-tile Nonlinear Ocean Surface Plan, Choppy Newton, and Nyström 2nd-Order.
# ---------------------------------------------------------------------------


@final
class OceanWaveTileSpec(StrictModule, NonTrainableState):
    """One periodic 2D FFT spectral tile in a multi-tile ocean wave cascade."""

    domain_length_m: float = eqx.field(static=True)
    grid_size: int = eqx.field(static=True)
    min_wavenumber_rad_m: float = eqx.field(static=True)
    max_wavenumber_rad_m: float | None = eqx.field(static=True)

    def __init__(
        self,
        domain_length_m: float,
        grid_size: int,
        /,
        *,
        min_wavenumber_rad_m: float = 0.0,
        max_wavenumber_rad_m: float | None = None,
    ) -> None:
        length = _positive_finite_scalar(domain_length_m, "domain_length_m")
        if (
            isinstance(grid_size, bool)
            or not isinstance(grid_size, int)
            or grid_size < 4
            or grid_size % 2 != 0
        ):
            raise ValueError("grid_size must be an even integer >= 4.")
        k_min = _nonnegative_finite_scalar(min_wavenumber_rad_m, "min_wavenumber_rad_m")
        k_max: float | None = None
        if max_wavenumber_rad_m is not None:
            k_max = _positive_finite_scalar(max_wavenumber_rad_m, "max_wavenumber_rad_m")
            if k_max <= k_min:
                raise ValueError("max_wavenumber_rad_m must exceed min_wavenumber_rad_m.")
        self.domain_length_m = length
        self.grid_size = grid_size
        self.min_wavenumber_rad_m = k_min
        self.max_wavenumber_rad_m = k_max


@final
class PreparedOceanWaveTile(StrictModule, NonTrainableState):
    """Prepared spectral realization of one periodic ocean wave tile."""

    __strict_contract__ = True

    kx: Float64[WaveGridXDim, WaveGridYDim]
    ky: Float64[WaveGridXDim, WaveGridYDim]
    k_mag: Float64[WaveGridXDim, WaveGridYDim]
    omega: Float64[WaveGridXDim, WaveGridYDim]
    amplitude_spectrum: Complex128[WaveGridXDim, WaveGridYDim]
    variance_spectrum: Float64[WaveGridXDim, WaveGridYDim]
    active_mask: Bool[WaveGridXDim, WaveGridYDim]
    domain_length_m: float = eqx.field(static=True)
    grid_size: int = eqx.field(static=True)
    water_depth_m: float | None = eqx.field(static=True)
    choppiness: float = eqx.field(static=True)
    gravity_m_s2: float = eqx.field(static=True)


@final
class LinearOceanSurfaceState(StrictModule, NonTrainableState):
    """Linear free-wave elevation, slopes, horizontal displacement, and Jacobian."""

    __strict_contract__ = True

    elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    slope_x: Float64[WaveGridXDim, WaveGridYDim]
    slope_y: Float64[WaveGridXDim, WaveGridYDim]
    displacement_x_m: Float64[WaveGridXDim, WaveGridYDim]
    displacement_y_m: Float64[WaveGridXDim, WaveGridYDim]
    jacobian_determinant: Float64[WaveGridXDim, WaveGridYDim]


@final
class ChoppyOceanSurfaceState(StrictModule, NonTrainableState):
    """Eulerian choppy ocean surface obtained via Newton Lagrangian inversion."""

    __strict_contract__ = True

    elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    slope_x: Float64[WaveGridXDim, WaveGridYDim]
    slope_y: Float64[WaveGridXDim, WaveGridYDim]
    lagrangian_x_m: Float64[WaveGridXDim, WaveGridYDim]
    lagrangian_y_m: Float64[WaveGridXDim, WaveGridYDim]
    jacobian_determinant: Float64[WaveGridXDim, WaveGridYDim]
    min_jacobian_determinant: Float64[Scalar]
    max_newton_residual_m: Float64[Scalar]
    fold_over_count: Array
    fold_over_detected: Bool[Scalar]


@final
class PreparedSecondOrderBoundWaves(StrictModule, NonTrainableState):
    """Rank-``R`` Nyström factorization of Sharma–Dean second-order wave kernels."""

    __strict_contract__ = True

    sum_eigenvalues: Float64[WaveRankDim]
    sum_factors: Float64[WaveRankDim, WaveGridXDim, WaveGridYDim]
    diff_eigenvalues: Float64[WaveRankDim]
    diff_factors: Float64[WaveRankDim, WaveGridXDim, WaveGridYDim]
    sum_truncation_residual: Float64[Scalar]
    diff_truncation_residual: Float64[Scalar]
    rank: int = eqx.field(static=True)
    landmark_count: int = eqx.field(static=True)
    tile_index: int = eqx.field(static=True)
    eigen_status: int = eqx.field(static=True)


@final
class SecondOrderOceanSurfaceState(StrictModule, NonTrainableState):
    """Linear plus second-order Sharma–Dean bound-wave elevation decomposition."""

    __strict_contract__ = True

    linear_elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    sum_bound_elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    diff_bound_elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    bound_elevation_m: Float64[WaveGridXDim, WaveGridYDim]
    total_elevation_m: Float64[WaveGridXDim, WaveGridYDim]


def _sharma_dean_kernel_block(
    k_left: Array,
    k_right: Array,
    water_depth_m: float | None,
    sign: float,
    /,
) -> Array:
    """Compute exact Sharma–Dean (1981) / Forristall (2000) ``K^±(k_m, k_n)`` block."""
    km = jnp.sqrt(jnp.sum(k_left * k_left, axis=-1))
    kn = jnp.sqrt(jnp.sum(k_right * k_right, axis=-1))
    if water_depth_m is None:
        rm = km
        rn = kn
    else:
        rm = km * jnp.tanh(km * water_depth_m)
        rn = kn * jnp.tanh(kn * water_depth_m)
    s_rm = jnp.sqrt(jnp.maximum(rm, 1.0e-30))[:, None]
    s_rn = jnp.sqrt(jnp.maximum(rn, 1.0e-30))[None, :]
    rm_c = rm[:, None]
    rn_r = rn[None, :]
    km2 = (km * km)[:, None]
    kn2 = (kn * kn)[None, :]
    dot = contract("mi,ni->mn", k_left, k_right)
    k_comb = k_left[:, None, :] + sign * k_right[None, :, :]
    kp = jnp.sqrt(jnp.sum(k_comb * k_comb, axis=-1))
    rp = kp if water_depth_m is None else kp * jnp.tanh(kp * water_depth_m)
    s_sum = s_rm + sign * s_rn
    num = s_sum * (
        s_rn * (km2 - rm_c * rm_c) + sign * s_rm * (kn2 - rn_r * rn_r)
    ) + 2.0 * (s_sum * s_sum) * (dot - sign * rm_c * rn_r)
    den = (s_sum * s_sum) - rp
    safe_den = jnp.where(jnp.abs(den) > 1.0e-12, den, 1.0)
    d_term = jnp.where(jnp.abs(den) > 1.0e-12, num / safe_den, 0.0)
    return 0.5 * ((d_term - (dot - sign * rm_c * rn_r)) / (s_rm * s_rn) + (rm_c + rn_r))


def _nystrom_factorize_kernel(
    w_land: Array,
    c_cross: Array,
    landmark_weights: Array,
    active_flat_indices: Array,
    grid_size: int,
    rank: int,
    eigenvalue_tolerance: float,
    /,
) -> tuple[Array, Array, Array, int]:
    """Eigendecompose energy-weighted landmark kernel via ``phydrax.linalg.eigen``.

    Factorizes ``W_tilde = diag(w) W diag(w)`` so rank-``R`` truncation is
    optimal in expected wave-elevation energy, then extends unweighted factors
    ``u_r = (C @ (w * v_r)) / μ_r`` without dividing by mode weights.
    """
    w_sym = 0.5 * (w_land + w_land.T)
    w_weighted = (landmark_weights[:, None] * w_sym) * landmark_weights[None, :]
    w_weighted = 0.5 * (w_weighted + w_weighted.T)
    n_land = w_sym.shape[0]
    eff_rank = min(rank, n_land)
    op = DenseLinearOperator(
        w_weighted,
        properties=OperatorProperties(
            self_adjoint=True, evidence={"self_adjoint": "construction"}
        ),
    )
    eig_res = eigensolve(
        Eigenproblem(op),
        policy=EigenSolvePolicy(DenseEigh(), count=eff_rank, which="largest-magnitude"),
    )
    vals = jnp.asarray(eig_res.eigenvalues, dtype=jnp.float64)
    vecs = jnp.asarray(eig_res.eigenvectors, dtype=jnp.float64)
    max_abs = jnp.maximum(jnp.max(jnp.abs(vals)), 1.0e-30)
    keep = jnp.abs(vals) > (eigenvalue_tolerance * max_abs)
    safe_vals = jnp.where(keep, vals, 1.0)
    kept_vals = jnp.where(keep, vals, 0.0)
    # Energy-weighted Nyström extension: u_r = (C diag(w) v_r) / μ_r.
    weighted_vecs = landmark_weights[:, None] * vecs
    extended = (c_cross @ weighted_vecs) / safe_vals[None, :]
    extended = jnp.where(keep[None, :], extended, 0.0)
    recon = contract("mr,r,nr->mn", vecs, kept_vals, vecs)
    w_norm = jnp.maximum(jnp.sqrt(jnp.sum(w_weighted * w_weighted)), 1.0e-30)
    rel_err = jnp.sqrt(jnp.sum((w_weighted - recon) ** 2)) / w_norm
    flat_grid = jnp.zeros((eff_rank, grid_size * grid_size), dtype=jnp.float64)
    flat_grid = flat_grid.at[:, active_flat_indices].set(extended.T)
    factors = flat_grid.reshape((eff_rank, grid_size, grid_size))
    return kept_vals, factors, rel_err, int(np.asarray(eig_res.status))


def _tile_spatial_fields(
    tile: PreparedOceanWaveTile, time_s: Array, /
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute linear ``(eta, d_eta_dx, d_eta_dy, Dx, Dy, det_J)`` on one tile."""
    n = tile.grid_size
    scale = float(n * n)
    angle = tile.omega * time_s
    phase = jax.lax.complex(jnp.cos(angle), -jnp.sin(angle))
    amp = tile.amplitude_spectrum * phase
    k_safe = jnp.where(tile.active_mask, tile.k_mag, 1.0)
    if tile.water_depth_m is None:
        coth_kh = jnp.ones_like(k_safe)
    else:
        th = jnp.tanh(k_safe * tile.water_depth_m)
        coth_kh = jnp.where(tile.active_mask, 1.0 / jnp.maximum(th, 1.0e-12), 0.0)
    chop = tile.choppiness * jnp.where(tile.active_mask, coth_kh / k_safe, 0.0)
    imag_unit = jnp.asarray(1j, dtype=jnp.complex128)
    kx_c = tile.kx.astype(jnp.complex128)
    ky_c = tile.ky.astype(jnp.complex128)
    chop_c = chop.astype(jnp.complex128)
    # Batch all 8 linear spectral fields into one 2D IFFT call.
    spec_stack = jnp.stack(
        (
            amp,
            imag_unit * kx_c * amp,
            imag_unit * ky_c * amp,
            imag_unit * chop_c * kx_c * amp,
            imag_unit * chop_c * ky_c * amp,
            -chop_c * kx_c * kx_c * amp,
            -chop_c * kx_c * ky_c * amp,
            -chop_c * ky_c * ky_c * amp,
        ),
        axis=0,
    )
    spatial = jnp.real(
        jnp.asarray(scale, dtype=jnp.complex128)
        * jnp.fft.ifft2(spec_stack, axes=(-2, -1))
    )
    eta, d_eta_dx, d_eta_dy, dx, dy, jxx, jxy, jyy = (
        spatial[0],
        spatial[1],
        spatial[2],
        spatial[3],
        spatial[4],
        spatial[5],
        spatial[6],
        spatial[7],
    )
    det_j = (1.0 + jxx) * (1.0 + jyy) - jxy * jxy
    return eta, d_eta_dx, d_eta_dy, dx, dy, det_j


@final
class NonlinearOceanSurfacePlan(StrictModule, NonTrainableState):
    """Multi-tile spectral ocean wave synthesis, choppy inversion, and bound-wave plan."""

    spectrum: JONSWAPWaveSpectrum = eqx.field(static=True)
    spreading: MitsuyasuGodaSpreading = eqx.field(static=True)
    tiles: tuple[OceanWaveTileSpec, ...] = eqx.field(static=True)
    water_depth_m: float | None = eqx.field(static=True)
    choppiness: float = eqx.field(static=True)
    newton_iterations: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        spectrum: JONSWAPWaveSpectrum,
        spreading: MitsuyasuGodaSpreading,
        tiles: Sequence[OceanWaveTileSpec],
        /,
        *,
        water_depth_m: float | None = None,
        choppiness: float = 1.0,
        newton_iterations: int = 6,
    ) -> None:
        if not isinstance(spectrum, JONSWAPWaveSpectrum):
            raise TypeError("spectrum must be a JONSWAPWaveSpectrum.")
        if not isinstance(spreading, MitsuyasuGodaSpreading):
            raise TypeError("spreading must be a MitsuyasuGodaSpreading.")
        tiles_tuple = tuple(tiles)
        if not tiles_tuple or not all(
            isinstance(t, OceanWaveTileSpec) for t in tiles_tuple
        ):
            raise TypeError("tiles must be a non-empty sequence of OceanWaveTileSpec.")
        depth = (
            None
            if water_depth_m is None
            else _positive_finite_scalar(water_depth_m, "water_depth_m")
        )
        chop = _nonnegative_finite_scalar(choppiness, "choppiness")
        if (
            isinstance(newton_iterations, bool)
            or not isinstance(newton_iterations, int)
            or newton_iterations < 1
        ):
            raise ValueError("newton_iterations must be a positive integer.")
        self.spectrum = spectrum
        self.spreading = spreading
        self.tiles = tiles_tuple
        self.water_depth_m = depth
        self.choppiness = chop
        self.newton_iterations = newton_iterations
        self.plan_id = canonical_fingerprint(
            {
                "kind": "nonlinear-ocean-surface-plan",
                "spectrum": spectrum.spectrum_id,
                "spreading": spreading.spreading_id,
                "tiles": [
                    [
                        t.domain_length_m,
                        t.grid_size,
                        t.min_wavenumber_rad_m,
                        t.max_wavenumber_rad_m,
                    ]
                    for t in tiles_tuple
                ],
                "water_depth_m": depth,
                "choppiness": chop,
                "newton_iterations": newton_iterations,
            }
        )

    def prepare(self, key: PRNGKey, /) -> PreparedNonlinearOceanSurface:
        """Sample one deterministic multi-tile spectral ocean realization."""
        checked_key = parse(key, PRNGKey, "key")
        tile_keys = jax.random.split(checked_key, len(self.tiles))
        prepared_tiles: list[PreparedOceanWaveTile] = []
        for tile_spec, tkey in zip(self.tiles, tile_keys, strict=True):
            prepared_tiles.append(self._prepare_one_tile(tile_spec, tkey))
        return PreparedNonlinearOceanSurface(tuple(prepared_tiles), self)

    def _prepare_one_tile(
        self, spec: OceanWaveTileSpec, key: Array, /
    ) -> PreparedOceanWaveTile:
        n = spec.grid_size
        dk = 2.0 * math.pi / spec.domain_length_m
        k_1d = 2.0 * math.pi * jnp.fft.fftfreq(n, d=spec.domain_length_m / n)
        kx, ky = jnp.meshgrid(k_1d, k_1d, indexing="ij")
        k_mag = jnp.sqrt(kx * kx + ky * ky)
        theta = jnp.arctan2(ky, kx)
        active = k_mag > 0.0
        if spec.min_wavenumber_rad_m > 0.0:
            active = active & (k_mag >= spec.min_wavenumber_rad_m)
        if spec.max_wavenumber_rad_m is not None:
            active = active & (k_mag < spec.max_wavenumber_rad_m)
        omega = self.spectrum.dispersion_omega(k_mag, water_depth_m=self.water_depth_m)
        k_safe = jnp.where(active, k_mag, 1.0)
        omega_safe = jnp.where(active, omega, 1.0)
        if self.water_depth_m is None:
            cg_over_k = omega_safe / (2.0 * k_safe * k_safe)
        else:
            two_kh = 2.0 * k_safe * self.water_depth_m
            bounded_kh = jnp.minimum(two_kh, 50.0)
            group_factor = 0.5 * (1.0 + bounded_kh / jnp.sinh(bounded_kh))
            cg_over_k = group_factor * omega_safe / (k_safe * k_safe)
        s_omega = self.spectrum.spectral_density(omega_safe)
        d_theta = self.spreading.directional_density(theta, omega_safe)
        variance = jnp.where(active, s_omega * d_theta * cg_over_k * (dk * dk), 0.0)
        k_r, k_i = jax.random.split(key, 2)
        zr = jax.random.normal(k_r, shape=(n, n), dtype=jnp.float64)
        zi = jax.random.normal(k_i, shape=(n, n), dtype=jnp.float64)
        std = jnp.sqrt(jnp.maximum(variance, 0.0))
        amp = jax.lax.complex(std * zr, std * zi)
        return PreparedOceanWaveTile(
            kx=kx.astype(jnp.float64),
            ky=ky.astype(jnp.float64),
            k_mag=k_mag.astype(jnp.float64),
            omega=omega.astype(jnp.float64),
            amplitude_spectrum=amp.astype(jnp.complex128),
            variance_spectrum=variance.astype(jnp.float64),
            active_mask=active.astype(jnp.bool_),
            domain_length_m=spec.domain_length_m,
            grid_size=n,
            water_depth_m=self.water_depth_m,
            choppiness=self.choppiness,
            gravity_m_s2=self.spectrum.gravity_m_s2,
        )


@final
class PreparedNonlinearOceanSurface(StrictModule, NonTrainableState):
    """Prepared multi-tile ocean surface supporting linear, choppy, and 2nd-order physics."""

    tiles: tuple[PreparedOceanWaveTile, ...]
    plan: NonlinearOceanSurfacePlan = eqx.field(static=True)

    def _tile0_grid_points(self) -> Array:
        tile0 = self.tiles[0]
        n = tile0.grid_size
        coords = jnp.arange(n, dtype=jnp.float64) * (tile0.domain_length_m / n)
        gx, gy = jnp.meshgrid(coords, coords, indexing="ij")
        return jnp.stack((gx, gy), axis=-1)

    def evaluate_linear(
        self, time_s: ArrayLike, /, *, query_points_m: ArrayLike | None = None
    ) -> LinearOceanSurfaceState:
        """Evaluate linear multi-tile surface elevation, slopes, and displacements."""
        t = jnp.asarray(time_s, dtype=jnp.float64)
        if len(self.tiles) == 1 and query_points_m is None:
            eta, sx, sy, dx, dy, det_j = _tile_spatial_fields(self.tiles[0], t)
            return LinearOceanSurfaceState(eta, sx, sy, dx, dy, det_j)
        points = (
            self._tile0_grid_points()
            if query_points_m is None
            else jnp.asarray(query_points_m, dtype=jnp.float64)
        )
        if points.ndim != 3 or points.shape[-1] != 2:
            raise ValueError("query_points_m must have shape (nx, ny, 2).")
        total_eta = jnp.zeros(points.shape[:2], dtype=jnp.float64)
        total_sx = jnp.zeros_like(total_eta)
        total_sy = jnp.zeros_like(total_eta)
        total_dx = jnp.zeros_like(total_eta)
        total_dy = jnp.zeros_like(total_eta)
        jxx = jnp.zeros_like(total_eta)
        jxy = jnp.zeros_like(total_eta)
        jyx = jnp.zeros_like(total_eta)
        jyy = jnp.zeros_like(total_eta)
        for tile in self.tiles:
            eta_t, _, _, dx_t, dy_t, _ = _tile_spatial_fields(tile, t)
            c_eta = _prefilter_periodic_cubic_bspline(eta_t)
            c_dx = _prefilter_periodic_cubic_bspline(dx_t)
            c_dy = _prefilter_periodic_cubic_bspline(dy_t)
            e_val, e_x, e_y = _eval_periodic_cubic_bspline(
                c_eta, points, tile.domain_length_m
            )
            dx_val, dx_x, dx_y = _eval_periodic_cubic_bspline(
                c_dx, points, tile.domain_length_m
            )
            dy_val, dy_x, dy_y = _eval_periodic_cubic_bspline(
                c_dy, points, tile.domain_length_m
            )
            total_eta = total_eta + e_val
            total_sx = total_sx + e_x
            total_sy = total_sy + e_y
            total_dx = total_dx + dx_val
            total_dy = total_dy + dy_val
            jxx = jxx + dx_x
            jxy = jxy + dx_y
            jyx = jyx + dy_x
            jyy = jyy + dy_y
        det_j = (1.0 + jxx) * (1.0 + jyy) - jxy * jyx
        return LinearOceanSurfaceState(
            total_eta, total_sx, total_sy, total_dx, total_dy, det_j
        )

    def evaluate_choppy_eulerian(
        self,
        time_s: ArrayLike,
        /,
        *,
        eulerian_points_m: ArrayLike | None = None,
        newton_iterations: int | None = None,
    ) -> ChoppyOceanSurfaceState:
        """Invert ``u + D(u, t) = x`` via fixed-step Newton with fold-over diagnostics."""
        t = jnp.asarray(time_s, dtype=jnp.float64)
        n_iters = (
            self.plan.newton_iterations
            if newton_iterations is None
            else newton_iterations
        )
        if isinstance(n_iters, bool) or not isinstance(n_iters, int) or n_iters < 1:
            raise ValueError("newton_iterations must be a positive integer.")
        points = (
            self._tile0_grid_points()
            if eulerian_points_m is None
            else jnp.asarray(eulerian_points_m, dtype=jnp.float64)
        )
        if points.ndim != 3 or points.shape[-1] != 2:
            raise ValueError("eulerian_points_m must have shape (nx, ny, 2).")
        nx, ny, _ = points.shape
        splines: list[tuple[Array, Array, Array, float]] = []
        grid_min_det = jnp.asarray(jnp.inf, dtype=jnp.float64)
        grid_fold_count = jnp.asarray(0, dtype=jnp.int32)
        for tile in self.tiles:
            eta_t, _, _, dx_t, dy_t, det_t = _tile_spatial_fields(tile, t)
            grid_min_det = jnp.minimum(grid_min_det, jnp.min(det_t))
            grid_fold_count = grid_fold_count + jnp.sum(det_t <= 0.0, dtype=jnp.int32)
            splines.append(
                (
                    _prefilter_periodic_cubic_bspline(eta_t),
                    _prefilter_periodic_cubic_bspline(dx_t),
                    _prefilter_periodic_cubic_bspline(dy_t),
                    tile.domain_length_m,
                )
            )

        def _eval_displacement_and_jac(u: Array) -> tuple[Array, Array]:
            dx_sum = jnp.zeros((nx, ny), dtype=jnp.float64)
            dy_sum = jnp.zeros((nx, ny), dtype=jnp.float64)
            j00 = jnp.ones((nx, ny), dtype=jnp.float64)
            j01 = jnp.zeros((nx, ny), dtype=jnp.float64)
            j10 = jnp.zeros((nx, ny), dtype=jnp.float64)
            j11 = jnp.ones((nx, ny), dtype=jnp.float64)
            for _, c_dx, c_dy, length in splines:
                vx, dxx, dxy = _eval_periodic_cubic_bspline(c_dx, u, length)
                vy, dyx, dyy = _eval_periodic_cubic_bspline(c_dy, u, length)
                dx_sum = dx_sum + vx
                dy_sum = dy_sum + vy
                j00 = j00 + dxx
                j01 = j01 + dxy
                j10 = j10 + dyx
                j11 = j11 + dyy
            disp = jnp.stack((dx_sum, dy_sum), axis=-1)
            jac = jnp.stack(
                (jnp.stack((j00, j01), axis=-1), jnp.stack((j10, j11), axis=-1)),
                axis=-2,
            )
            return disp, jac

        d0, _ = _eval_displacement_and_jac(points)
        u_init = points - d0

        def _newton_step(_idx: int, u_cur: Array) -> Array:
            disp, jac = _eval_displacement_and_jac(u_cur)
            res = u_cur + disp - points
            det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
            blocks = jac.reshape((-1, 2, 2))
            rhs = (-res).reshape((-1, 2, 1))
            fact = prepare_local_block_factorization(blocks)
            solved = solve_local_blocks_detailed(fact, rhs)
            delta = solved.value.reshape((nx, ny, 2))
            valid = (~solved.failed_blocks).reshape((nx, ny)) & (det > 1.0e-12)
            safe_delta = jnp.where(valid[..., None], delta, 0.0)
            return u_cur + safe_delta

        u_star = jax.lax.fori_loop(0, n_iters, _newton_step, u_init)
        disp_star, jac_star = _eval_displacement_and_jac(u_star)
        res_star = u_star + disp_star - points
        max_res = jnp.max(jnp.sqrt(jnp.sum(res_star * res_star, axis=-1)))
        det_star = (
            jac_star[..., 0, 0] * jac_star[..., 1, 1]
            - jac_star[..., 0, 1] * jac_star[..., 1, 0]
        )
        eta_star = jnp.zeros((nx, ny), dtype=jnp.float64)
        d_eta_dux = jnp.zeros((nx, ny), dtype=jnp.float64)
        d_eta_duy = jnp.zeros((nx, ny), dtype=jnp.float64)
        for c_eta, _, _, length in splines:
            ev, ex, ey = _eval_periodic_cubic_bspline(c_eta, u_star, length)
            eta_star = eta_star + ev
            d_eta_dux = d_eta_dux + ex
            d_eta_duy = d_eta_duy + ey
        jac_t = jnp.swapaxes(jac_star, -1, -2).reshape((-1, 2, 2))
        grad_u = jnp.stack((d_eta_dux, d_eta_duy), axis=-1).reshape((-1, 2, 1))
        slope_fact = prepare_local_block_factorization(jac_t)
        slope_sol = solve_local_blocks_detailed(slope_fact, grad_u)
        slopes = slope_sol.value.reshape((nx, ny, 2))
        slope_ok = (~slope_sol.failed_blocks).reshape((nx, ny)) & (
            jnp.abs(det_star) > 1.0e-12
        )
        slope_x = jnp.where(slope_ok, slopes[..., 0], d_eta_dux)
        slope_y = jnp.where(slope_ok, slopes[..., 1], d_eta_duy)
        u_fold_count = jnp.sum(det_star <= 0.0, dtype=jnp.int32)
        total_fold_count = jnp.maximum(u_fold_count, grid_fold_count)
        min_det = jnp.minimum(jnp.min(det_star), grid_min_det)
        return ChoppyOceanSurfaceState(
            elevation_m=eta_star,
            slope_x=slope_x,
            slope_y=slope_y,
            lagrangian_x_m=u_star[..., 0],
            lagrangian_y_m=u_star[..., 1],
            jacobian_determinant=det_star,
            min_jacobian_determinant=min_det,
            max_newton_residual_m=max_res,
            fold_over_count=total_fold_count,
            fold_over_detected=total_fold_count > 0,
        )

    def prepare_second_order_bound_waves(
        self,
        /,
        *,
        rank: int = 16,
        num_landmarks: int | None = None,
        tile_index: int = 0,
        eigenvalue_tolerance: float = 1.0e-12,
    ) -> PreparedSecondOrderBoundWaves:
        """Prepare rank-``R`` Nyström factorization of Sharma–Dean 2nd-order kernels."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer.")
        if (
            isinstance(tile_index, bool)
            or not isinstance(tile_index, int)
            or tile_index < 0
            or tile_index >= len(self.tiles)
        ):
            raise ValueError("tile_index out of range for prepared ocean tiles.")
        tol = _nonnegative_finite_scalar(eigenvalue_tolerance, "eigenvalue_tolerance")
        tile = self.tiles[tile_index]
        mask_host = np.asarray(tile.active_mask).reshape((-1,))
        active_indices_host = np.flatnonzero(mask_host)
        if active_indices_host.size == 0:
            raise ValueError("Selected ocean wave tile has no active spectral modes.")
        m_active = int(active_indices_host.size)
        if num_landmarks is None:
            n_land = min(m_active, max(2 * rank, 32))
        else:
            if (
                isinstance(num_landmarks, bool)
                or not isinstance(num_landmarks, int)
                or num_landmarks < 1
            ):
                raise ValueError("num_landmarks must be a positive integer or None.")
            n_land = min(m_active, num_landmarks)
        eff_rank = min(rank, n_land)
        var_host = np.asarray(tile.variance_spectrum).reshape((-1,))[active_indices_host]
        # Deterministic landmark selection prioritized by spectral variance.
        order = np.lexsort((active_indices_host, -var_host))
        land_local = order[:n_land]
        active_idx_jax = jnp.asarray(active_indices_host, dtype=jnp.int32)
        land_idx_jax = jnp.asarray(active_indices_host[land_local], dtype=jnp.int32)
        land_var = np.maximum(var_host[land_local], 0.0)
        land_scale = max(float(np.max(land_var)), 1.0e-30)
        land_weights = jnp.asarray(
            np.sqrt(np.maximum(land_var / land_scale, 1.0e-12)), dtype=jnp.float64
        )
        k_all = jnp.stack((tile.kx.reshape((-1,)), tile.ky.reshape((-1,))), axis=-1)
        k_active = k_all[active_idx_jax]
        k_land = k_all[land_idx_jax]
        w_plus = _sharma_dean_kernel_block(k_land, k_land, tile.water_depth_m, +1.0)
        c_plus = _sharma_dean_kernel_block(k_active, k_land, tile.water_depth_m, +1.0)
        w_minus = _sharma_dean_kernel_block(k_land, k_land, tile.water_depth_m, -1.0)
        c_minus = _sharma_dean_kernel_block(k_active, k_land, tile.water_depth_m, -1.0)
        sum_vals, sum_fac, sum_err, sum_status = _nystrom_factorize_kernel(
            w_plus, c_plus, land_weights, active_idx_jax, tile.grid_size, eff_rank, tol
        )
        diff_vals, diff_fac, diff_err, diff_status = _nystrom_factorize_kernel(
            w_minus, c_minus, land_weights, active_idx_jax, tile.grid_size, eff_rank, tol
        )
        return PreparedSecondOrderBoundWaves(
            sum_eigenvalues=sum_vals,
            sum_factors=sum_fac,
            diff_eigenvalues=diff_vals,
            diff_factors=diff_fac,
            sum_truncation_residual=sum_err,
            diff_truncation_residual=diff_err,
            rank=eff_rank,
            landmark_count=n_land,
            tile_index=tile_index,
            eigen_status=max(sum_status, diff_status),
        )

    def evaluate_second_order(
        self, prepared_bound: PreparedSecondOrderBoundWaves, time_s: ArrayLike, /
    ) -> SecondOrderOceanSurfaceState:
        """Evaluate 2nd-order Sharma–Dean surface using ``2R`` batched 2D FFTs."""
        if not isinstance(prepared_bound, PreparedSecondOrderBoundWaves):
            raise TypeError(
                "prepared_bound must be a PreparedSecondOrderBoundWaves instance."
            )
        tile = self.tiles[prepared_bound.tile_index]
        t = jnp.asarray(time_s, dtype=jnp.float64)
        n = tile.grid_size
        scale_c = jnp.asarray(float(n * n), dtype=jnp.complex128)
        angle = tile.omega * t
        phase = jax.lax.complex(jnp.cos(angle), -jnp.sin(angle))
        amp = tile.amplitude_spectrum * phase
        linear = jnp.real(scale_c * jnp.fft.ifft2(amp))
        u_plus = scale_c * jnp.fft.ifft2(
            prepared_bound.sum_factors.astype(jnp.complex128) * amp[None, :, :],
            axes=(-2, -1),
        )
        u_minus = scale_c * jnp.fft.ifft2(
            prepared_bound.diff_factors.astype(jnp.complex128) * amp[None, :, :],
            axes=(-2, -1),
        )
        eta2_sum = 0.5 * contract(
            "r,rxy->xy",
            prepared_bound.sum_eigenvalues,
            jnp.real(u_plus * u_plus),
        )
        eta2_diff = 0.5 * contract(
            "r,rxy->xy",
            prepared_bound.diff_eigenvalues,
            jnp.real(u_minus * jnp.conj(u_minus)),
        )
        bound = eta2_sum + eta2_diff
        return SecondOrderOceanSurfaceState(
            linear_elevation_m=linear,
            sum_bound_elevation_m=eta2_sum,
            diff_bound_elevation_m=eta2_diff,
            bound_elevation_m=bound,
            total_elevation_m=linear + bound,
        )


# ---------------------------------------------------------------------------
# 6-DOF Linear Damped Rigid-Body Seakeeping via Matrix Exponential.
# ---------------------------------------------------------------------------


@final
class RigidBodySeakeepingStepResult(StrictModule, NonTrainableState):
    """Single-step 6-DOF seakeeping response and matrix-exponential status."""

    __strict_contract__ = True

    position: Float64[Literal[6]]
    velocity: Float64[Literal[6]]
    mechanical_energy_j: Float64[Scalar]
    successful: Bool[Scalar]


@final
class RigidBodySeakeepingTrajectoryResult(StrictModule, NonTrainableState):
    """Multi-step 6-DOF seakeeping trajectory and energy/status diagnostics."""

    __strict_contract__ = True

    times_s: Float64[SeakeepingStepDim]
    positions: Float64[SeakeepingStepDim, Literal[6]]
    velocities: Float64[SeakeepingStepDim, Literal[6]]
    mechanical_energy_j: Float64[SeakeepingStepDim]
    all_successful: Bool[Scalar]


def _validate_symmetric_6x6(
    value: ArrayLike, name: str, tolerance: float, /
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (_SEAKEEPING_DOF, _SEAKEEPING_DOF):
        raise ValueError(f"{name} must have shape (6, 6); got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite entries.")
    if not np.allclose(arr, arr.T, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be symmetric within tolerance {tolerance}.")
    return 0.5 * (arr + arr.T)


@final
class RigidBodySeakeepingPlan(StrictModule, NonTrainableState):
    """6-DOF linear damped seakeeping integrated via ``phydrax.linalg`` ``expm``."""

    __strict_contract__ = True

    effective_mass: Float64[Literal[6], Literal[6]]
    effective_damping: Float64[Literal[6], Literal[6]]
    restoring_stiffness: Float64[Literal[6], Literal[6]]
    state_matrix: Float64[Literal[12], Literal[12]]
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        effective_mass: ArrayLike,
        effective_damping: ArrayLike,
        restoring_stiffness: ArrayLike,
        /,
        *,
        symmetry_tolerance: float = 1.0e-10,
    ) -> None:
        tol = _nonnegative_finite_scalar(symmetry_tolerance, "symmetry_tolerance")
        m_np = _validate_symmetric_6x6(effective_mass, "effective_mass", tol)
        c_np = _validate_symmetric_6x6(effective_damping, "effective_damping", tol)
        k_np = _validate_symmetric_6x6(restoring_stiffness, "restoring_stiffness", tol)
        m_jax = jnp.asarray(m_np, dtype=jnp.float64)
        c_jax = jnp.asarray(c_np, dtype=jnp.float64)
        k_jax = jnp.asarray(k_np, dtype=jnp.float64)
        m_eig = eigensolve(
            Eigenproblem(
                DenseLinearOperator(
                    m_jax,
                    properties=OperatorProperties(
                        self_adjoint=True, evidence={"self_adjoint": "construction"}
                    ),
                )
            ),
            policy=EigenSolvePolicy(DenseEigh(), count=1, which="smallest-algebraic"),
        )
        if float(np.asarray(m_eig.eigenvalues[0])) <= 0.0:
            raise ValueError("effective_mass must be strictly positive definite.")
        # Build state matrix A = [[0, I], [-M^{-1} K, -M^{-1} C]] via linear solve.
        rhs = jnp.concatenate((k_jax, c_jax), axis=1)
        solved = solve(
            LinearSystem(DenseLinearOperator(m_jax)),
            rhs,
            policy=LinearSolvePolicy(DenseLU()),
        )
        if not bool(np.all(np.asarray(solved.successful))):
            raise ValueError(
                "effective_mass linear solve failed during plan construction."
            )
        m_inv_k = solved.value[:, :_SEAKEEPING_DOF]
        m_inv_c = solved.value[:, _SEAKEEPING_DOF:]
        zeros = jnp.zeros((_SEAKEEPING_DOF, _SEAKEEPING_DOF), dtype=jnp.float64)
        eye = jnp.eye(_SEAKEEPING_DOF, dtype=jnp.float64)
        top = jnp.concatenate((zeros, eye), axis=1)
        bottom = jnp.concatenate((-m_inv_k, -m_inv_c), axis=1)
        a_mat = jnp.concatenate((top, bottom), axis=0)
        self.effective_mass = m_jax
        self.effective_damping = c_jax
        self.restoring_stiffness = k_jax
        self.state_matrix = a_mat
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rigid-body-seakeeping-plan",
                "effective_mass": array_bytes_digest(m_np),
                "effective_damping": array_bytes_digest(c_np),
                "restoring_stiffness": array_bytes_digest(k_np),
            }
        )

    @classmethod
    def from_marine_frequency_system(
        cls,
        system: MarineFrequencySystem,
        /,
        *,
        frequency_index: int = 0,
    ) -> RigidBodySeakeepingPlan:
        """Construct a 6-DOF seakeeping plan at one frequency of ``MarineFrequencySystem``."""
        if not isinstance(system, MarineFrequencySystem):
            raise TypeError("system must be a MarineFrequencySystem.")
        n_freq = system.angular_frequency_rad_s.shape[0]
        if (
            isinstance(frequency_index, bool)
            or not isinstance(frequency_index, int)
            or frequency_index < 0
            or frequency_index >= n_freq
        ):
            raise ValueError(
                f"frequency_index must be in [0, {n_freq}); got {frequency_index!r}."
            )
        total_mass = system.rigid_mass + system.added_mass[frequency_index]
        total_damping = (
            system.structural_damping
            + system.radiation_damping[frequency_index]
            + system.pto_damping
        )
        return cls(total_mass, total_damping, system.hydrostatic_mooring_stiffness)

    def mechanical_energy(self, position: Array, velocity: Array, /) -> Array:
        """Compute instantaneous kinetic + potential energy ``0.5 (v^T M v + q^T K q)``."""
        kinetic = 0.5 * contract("i,ij,j->", velocity, self.effective_mass, velocity)
        potential = 0.5 * contract(
            "i,ij,j->", position, self.restoring_stiffness, position
        )
        return kinetic + potential

    def _transition(self, dt: Array, with_forcing: bool, /) -> tuple[Array, Array]:
        # Exponentiate the constant system once, independently of the initial state.
        # For zero-order-held forcing, the upper-right block maps acceleration
        # into the state, including when A is singular (e.g. a free rigid body).
        matrix = self.state_matrix
        if with_forcing:
            dof = _SEAKEEPING_DOF
            driving = jnp.concatenate(
                (
                    jnp.zeros((dof, dof), dtype=matrix.dtype),
                    jnp.eye(dof, dtype=matrix.dtype),
                )
            )
            matrix = jnp.concatenate((matrix, driving), axis=1)
            matrix = jnp.concatenate(
                (matrix, jnp.zeros((dof, matrix.shape[-1]), dtype=matrix.dtype)), axis=0
            )
        transition = matrix_exponential_action(
            DenseLinearOperator(matrix[None, :, :]),
            jnp.eye(matrix.shape[-1], dtype=matrix.dtype)[None, :, :],
            dt,
            policy=MatrixFunctionPolicy("dense"),
        )
        ok = transition.status[0] == int(MatrixFunctionStatus.SUCCESS)
        return transition.value[0, :_SEAKEEPING_STATE_DIM, :], ok

    def _advance_state(
        self,
        transition: Array,
        state: Array,
        forcing: Array | None,
        /,
    ) -> tuple[Array, Array]:
        ok = jnp.asarray(True)
        if forcing is not None:
            accel_sol = solve(
                LinearSystem(DenseLinearOperator(self.effective_mass)),
                forcing,
                policy=LinearSolvePolicy(DenseLU()),
            )
            state = jnp.concatenate((state, accel_sol.value))
            ok = jnp.all(accel_sol.successful)
        next_state = transition @ state
        return next_state, ok & jnp.all(jnp.isfinite(next_state))

    def step(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        dt_s: ArrayLike,
        /,
        *,
        forcing_n: ArrayLike | None = None,
    ) -> RigidBodySeakeepingStepResult:
        """Advance the 6-DOF state by one step ``dt_s`` via exact matrix exponential."""
        scope = Scope()
        q = as_array(position, Float64[Literal[6]], "position", scope=scope)
        v = as_array(velocity, Float64[Literal[6]], "velocity", scope=scope)
        dt = as_array(dt_s, Float64[Scalar], "dt_s", scope=scope)
        f_vec = (
            None
            if forcing_n is None
            else as_array(forcing_n, Float64[Literal[6]], "forcing_n", scope=scope)
        )
        state = jnp.concatenate((q, v), axis=0)
        transition, transition_ok = self._transition(dt, f_vec is not None)
        next_state, ok = self._advance_state(transition, state, f_vec)
        next_q = next_state[:_SEAKEEPING_DOF]
        next_v = next_state[_SEAKEEPING_DOF:]
        energy = self.mechanical_energy(next_q, next_v)
        return RigidBodySeakeepingStepResult(
            position=next_q,
            velocity=next_v,
            mechanical_energy_j=energy,
            successful=transition_ok & ok,
        )

    def integrate(
        self,
        initial_position: ArrayLike,
        initial_velocity: ArrayLike,
        dt_s: float,
        num_steps: int,
        /,
        *,
        forcing_history_n: ArrayLike | None = None,
    ) -> RigidBodySeakeepingTrajectoryResult:
        """Integrate ``num_steps`` uniform steps of size ``dt_s`` via ``jax.lax.scan``."""
        dt_scalar = _positive_finite_scalar(dt_s, "dt_s")
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        scope = Scope()
        q0 = as_array(
            initial_position, Float64[Literal[6]], "initial_position", scope=scope
        )
        v0 = as_array(
            initial_velocity, Float64[Literal[6]], "initial_velocity", scope=scope
        )
        dt = jnp.asarray(dt_scalar, dtype=jnp.float64)
        state0 = jnp.concatenate((q0, v0), axis=0)
        forces = None
        if forcing_history_n is not None:
            forces = jnp.asarray(forcing_history_n, dtype=jnp.float64)
            if forces.shape != (num_steps, _SEAKEEPING_DOF):
                raise ValueError(
                    f"forcing_history_n must have shape ({num_steps}, 6); "
                    f"got {forces.shape}."
                )
        has_forcing = forces is not None
        transition, transition_ok = self._transition(dt, has_forcing)

        def _scan_body(
            carry: Array, force_k: Array | None
        ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
            next_state, ok = self._advance_state(transition, carry, force_k)
            nq = next_state[:_SEAKEEPING_DOF]
            nv = next_state[_SEAKEEPING_DOF:]
            en = self.mechanical_energy(nq, nv)
            return next_state, (nq, nv, en, ok)

        _, (qs, vs, energies, oks) = jax.lax.scan(
            _scan_body, state0, forces, length=num_steps
        )
        times = jnp.arange(1, num_steps + 1, dtype=jnp.float64) * dt
        return RigidBodySeakeepingTrajectoryResult(
            times_s=times,
            positions=qs,
            velocities=vs,
            mechanical_energy_j=energies,
            all_successful=transition_ok & jnp.all(oks),
        )


__all__ = [
    "ChoppyOceanSurfaceState",
    "JONSWAPWaveSpectrum",
    "LinearOceanSurfaceState",
    "MitsuyasuGodaSpreading",
    "NonlinearOceanSurfacePlan",
    "OceanWaveTileSpec",
    "PreparedNonlinearOceanSurface",
    "PreparedOceanWaveTile",
    "PreparedSecondOrderBoundWaves",
    "RigidBodySeakeepingPlan",
    "RigidBodySeakeepingStepResult",
    "RigidBodySeakeepingTrajectoryResult",
    "SeakeepingStepDim",
    "SecondOrderOceanSurfaceState",
    "WaveGridXDim",
    "WaveGridYDim",
    "WaveRankDim",
]
