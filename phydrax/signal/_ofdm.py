#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable OFDM modulation, channel estimation, and Tukey delay filtering."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..linalg import DenseLinearOperator, LinearSystem, solve
from ..typing import (
    Bool,
    checked,
    Complex,
    Dim,
    Float,
    Identifier,
    parse,
    Scalar,
    Size,
    VariadicDim,
)


type OFDMInterpolationKind = Literal["linear", "nearest", "separable-lmmse"]


class _SubcarrierDim(Dim):
    """OFDM FFT / subcarrier count."""


class _SymbolDim(Dim):
    """OFDM symbol count per slot or frame."""


class _BatchDims(VariadicDim):
    """Leading antenna / stream / batch dimensions."""


def _fft_dtypes(values: Array, /) -> tuple[jnp.dtype, jnp.dtype]:
    if not jnp.issubdtype(values.dtype, jnp.inexact):
        return jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)
    if values.real.dtype == jnp.dtype(jnp.float64):
        return jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)
    return jnp.dtype(jnp.float32), jnp.dtype(jnp.complex64)


def _center_phase_ramp(fft_size: int, real_dtype: jnp.dtype, /) -> Array:
    """Return time-domain phase ramp implementing exact ``fftshift`` without permutation.

    For even ``fft_size``, this simplifies to exact alternating real ``(-1)^n``.
    """
    if fft_size % 2 == 0:
        sign = jnp.where(
            (jnp.arange(fft_size, dtype=jnp.int32) % 2) == 0,
            jnp.asarray(1.0, dtype=real_dtype),
            jnp.asarray(-1.0, dtype=real_dtype),
        )
        return jax.lax.complex(sign, jnp.zeros_like(sign))
    # Reduce the odd-size phase in integer cycles before converting to float.
    phase_indices = ((fft_size // 2) * jnp.arange(fft_size, dtype=jnp.int64)) % fft_size
    angle = phase_indices.astype(real_dtype) * jnp.asarray(
        -2.0 * math.pi / fft_size, dtype=real_dtype
    )
    return jax.lax.complex(jnp.cos(angle), jnp.sin(angle))


@final
class OFDMResourceGrid(StrictModule, NonTrainableState):
    """Static OFDM frame geometry, guard bands, DC null, and pilot layout."""

    __strict_contract__ = True

    fft_size: Size[_SubcarrierDim] = eqx.field(static=True)
    subcarrier_spacing_hz: float = eqx.field(static=True)
    num_symbols: Size[_SymbolDim] = eqx.field(static=True)
    cyclic_prefix_length: int = eqx.field(static=True)
    dc_null: bool = eqx.field(static=True)
    guard_carriers: tuple[int, int] = eqx.field(static=True)
    pilot_mask: Bool[_SymbolDim, _SubcarrierDim]
    pilot_values: Complex[_SymbolDim, _SubcarrierDim]
    grid_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        fft_size: int,
        subcarrier_spacing_hz: float,
        num_symbols: int,
        *,
        cyclic_prefix_length: int = 0,
        dc_null: bool = False,
        guard_carriers: tuple[int, int] = (0, 0),
        pilot_mask: ArrayLike | None = None,
        pilot_values: ArrayLike | None = None,
    ) -> None:
        n_fft = positive_integer(fft_size, "fft_size")
        scs = positive_finite_float(subcarrier_spacing_hz, "subcarrier_spacing_hz")
        n_sym = positive_integer(num_symbols, "num_symbols")
        cp_len = nonnegative_integer(cyclic_prefix_length, "cyclic_prefix_length")
        if cp_len > n_fft:
            raise ValueError(
                f"cyclic_prefix_length ({cp_len}) must not exceed fft_size ({n_fft})."
            )
        if not isinstance(dc_null, bool):
            raise TypeError("dc_null must be a bool.")
        if len(guard_carriers) != 2:
            raise ValueError("guard_carriers must be a (left, right) 2-tuple.")
        left_g = nonnegative_integer(guard_carriers[0], "guard_carriers[0]")
        right_g = nonnegative_integer(guard_carriers[1], "guard_carriers[1]")
        dc_is_active = dc_null and left_g <= n_fft // 2 < n_fft - right_g
        if left_g + right_g + int(dc_is_active) >= n_fft:
            raise ValueError("Guard carriers and DC null leave no active subcarriers.")

        if pilot_mask is None:
            mask = jnp.zeros((n_sym, n_fft), dtype=jnp.bool_)
        else:
            mask = jnp.asarray(pilot_mask, dtype=jnp.bool_)
            if mask.shape != (n_sym, n_fft):
                raise ValueError(
                    f"pilot_mask must have shape {(n_sym, n_fft)}; got {mask.shape}."
                )

        if pilot_values is None:
            pvals = jnp.zeros((n_sym, n_fft), dtype=jnp.complex128)
        else:
            raw_pv = jnp.asarray(pilot_values)
            if raw_pv.shape != (n_sym, n_fft):
                raise ValueError(
                    f"pilot_values must have shape {(n_sym, n_fft)}; got {raw_pv.shape}."
                )
            p_dtype = (
                jnp.dtype(jnp.complex64)
                if raw_pv.dtype in (jnp.dtype(jnp.float32), jnp.dtype(jnp.complex64))
                else jnp.dtype(jnp.complex128)
            )
            pvals = raw_pv.astype(p_dtype)

        self.fft_size = n_fft
        self.subcarrier_spacing_hz = scs
        self.num_symbols = n_sym
        self.cyclic_prefix_length = cp_len
        self.dc_null = dc_null
        self.guard_carriers = (left_g, right_g)
        self.pilot_mask = mask
        self.pilot_values = pvals
        self.grid_id = canonical_fingerprint(
            {
                "kind": "ofdm-resource-grid",
                "fft_size": n_fft,
                "subcarrier_spacing_hz": scs,
                "num_symbols": n_sym,
                "cyclic_prefix_length": cp_len,
                "dc_null": dc_null,
                "guard_carriers": (left_g, right_g),
            }
        )

    @property
    def sample_rate_hz(self) -> float:
        return self.fft_size * self.subcarrier_spacing_hz

    @property
    def symbol_length_samples(self) -> int:
        return self.fft_size + self.cyclic_prefix_length

    @property
    def frame_length_samples(self) -> int:
        return self.num_symbols * self.symbol_length_samples

    @property
    def active_mask(self) -> Array:
        """Boolean mask of active subcarriers excluding guards and optional DC null."""
        left_g, right_g = self.guard_carriers
        idx = jnp.arange(self.fft_size, dtype=jnp.int32)
        active = (idx >= left_g) & (idx < self.fft_size - right_g)
        if self.dc_null:
            active = active & (idx != self.fft_size // 2)
        return active


@final
class OFDMPlan(StrictModule, NonTrainableState):
    """Differentiable OFDM modulator/demodulator using alternating ``±1`` sign-flip."""

    grid: OFDMResourceGrid
    unit_power_fft: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: OFDMResourceGrid,
        /,
        *,
        unit_power_fft: bool = True,
    ) -> None:
        if not isinstance(unit_power_fft, bool):
            raise TypeError("unit_power_fft must be a bool.")
        self.grid = grid
        self.unit_power_fft = unit_power_fft
        self.plan_id = canonical_fingerprint(
            {
                "kind": "ofdm-plan",
                "grid_id": grid.grid_id,
                "unit_power_fft": unit_power_fft,
            }
        )

    def modulate(self, frequency_grid: ArrayLike, /) -> Array:
        """Modulate centered subcarriers ``(..., num_symbols, fft_size)`` to time samples."""
        symbols = jnp.asarray(frequency_grid)
        if symbols.ndim < 2 or symbols.shape[-2:] != (
            self.grid.num_symbols,
            self.grid.fft_size,
        ):
            raise ValueError(
                f"frequency_grid must end with {(self.grid.num_symbols, self.grid.fft_size)}; got {symbols.shape}."
            )
        real_dtype, complex_dtype = _fft_dtypes(symbols)
        freq = symbols.astype(complex_dtype)
        active = self.grid.active_mask.reshape(
            (1,) * (freq.ndim - 1) + (self.grid.fft_size,)
        )
        freq = jnp.where(active, freq, jnp.zeros_like(freq))

        norm = "ortho" if self.unit_power_fft else "backward"
        time_body = jnp.fft.ifft(freq, axis=-1, norm=norm)
        ramp = _center_phase_ramp(self.grid.fft_size, real_dtype).reshape(
            (1,) * (freq.ndim - 1) + (self.grid.fft_size,)
        )
        time_body = time_body * ramp

        cp_len = self.grid.cyclic_prefix_length
        if cp_len > 0:
            cp = time_body[..., -cp_len:]
            with_cp = jnp.concatenate((cp, time_body), axis=-1)
        else:
            with_cp = time_body
        return with_cp.reshape((*freq.shape[:-2], self.grid.frame_length_samples))

    def demodulate(self, time_samples: ArrayLike, /) -> Array:
        """Demodulate time samples ``(..., frame_length)`` to centered subcarriers."""
        samples = jnp.asarray(time_samples)
        expected_len = self.grid.frame_length_samples
        if samples.ndim < 1 or samples.shape[-1] != expected_len:
            raise ValueError(
                f"time_samples trailing axis must have length {expected_len}; got {samples.shape}."
            )
        real_dtype, complex_dtype = _fft_dtypes(samples)
        framed = samples.astype(complex_dtype).reshape(
            (*samples.shape[:-1], self.grid.num_symbols, self.grid.symbol_length_samples)
        )
        body = framed[..., self.grid.cyclic_prefix_length :]
        ramp = jnp.conj(_center_phase_ramp(self.grid.fft_size, real_dtype)).reshape(
            (1,) * (body.ndim - 1) + (self.grid.fft_size,)
        )
        norm = "ortho" if self.unit_power_fft else "backward"
        return jnp.fft.fft(body * ramp, axis=-1, norm=norm)


@checked
def ofdm_modulate(plan: OFDMPlan, frequency_grid: ArrayLike, /) -> Array:
    """Modulate one OFDM frequency resource grid with ``plan``."""
    return plan.modulate(frequency_grid)


@checked
def ofdm_demodulate(plan: OFDMPlan, time_samples: ArrayLike, /) -> Array:
    """Demodulate one OFDM time-domain frame with ``plan``."""
    return plan.demodulate(time_samples)


@final
class DelayDomainTukeyFilter(StrictModule, NonTrainableState):
    """Smooth sigmoid-gated differentiable delay-domain Tukey channel filter.

    Supports both automatic free-energy estimation of ``(tau, alpha)`` from the
    channel power delay profile and external/differentiable ``(tau, alpha)``
    supplied by callers or neural predictors.
    """

    fft_size: int = eqx.field(static=True)
    transition_sharpness: float = eqx.field(static=True)
    free_energy_threshold: float = eqx.field(static=True)
    default_alpha: float = eqx.field(static=True)
    filter_id: str = eqx.field(static=True)

    def __init__(
        self,
        fft_size: int,
        /,
        *,
        transition_sharpness: float = 0.5,
        free_energy_threshold: float = 4.0,
        default_alpha: float = 0.25,
    ) -> None:
        n_fft = positive_integer(fft_size, "fft_size")
        sharp = positive_finite_float(transition_sharpness, "transition_sharpness")
        fe_thresh = finite_real_scalar(free_energy_threshold, "free_energy_threshold")
        if fe_thresh < 0.0:
            raise ValueError("free_energy_threshold must be finite and nonnegative.")
        alpha0 = finite_real_scalar(default_alpha, "default_alpha")
        if not 0.0 < alpha0 <= 1.0:
            raise ValueError("default_alpha must lie in (0, 1].")
        self.fft_size = n_fft
        self.transition_sharpness = sharp
        self.free_energy_threshold = fe_thresh
        self.default_alpha = alpha0
        self.filter_id = canonical_fingerprint(
            {
                "kind": "delay-domain-tukey-filter",
                "fft_size": n_fft,
                "transition_sharpness": sharp,
                "free_energy_threshold": fe_thresh,
                "default_alpha": alpha0,
            }
        )

    def window(
        self,
        tau: ArrayLike,
        alpha: ArrayLike,
        /,
        *,
        dtype: jnp.dtype = jnp.dtype(jnp.float64),
    ) -> Array:
        """Evaluate smooth differentiable sigmoid-gated Tukey delay window ``W(k; tau, alpha)``."""
        tau_a = jnp.asarray(tau, dtype=dtype)
        alpha_a = jnp.asarray(alpha, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        pi = jnp.asarray(math.pi, dtype=dtype)
        eps = jnp.asarray(1.0e-6, dtype=dtype)
        beta = jnp.asarray(self.transition_sharpness, dtype=dtype)

        tau_clamped = jnp.clip(tau_a, eps, jnp.asarray(float(self.fft_size), dtype=dtype))
        alpha_clamped = jnp.clip(alpha_a, eps, one)

        k = jnp.arange(self.fft_size, dtype=dtype).reshape(
            (1,) * tau_clamped.ndim + (self.fft_size,)
        )
        tau_b = tau_clamped[..., None]
        alpha_b = alpha_clamped[..., None]

        k_low = tau_b * (one - alpha_b)
        width = jnp.maximum(alpha_b * tau_b, eps)
        u = jnp.clip((k - k_low) / width, zero, one)
        cosine_taper = half * (one + jnp.cos(pi * u))
        gate_in = jax.nn.sigmoid((tau_b - k) / beta)
        gate_taper = jax.nn.sigmoid((k - k_low) / beta)
        return ((one - gate_taper) + gate_taper * cosine_taper) * gate_in

    def estimate_parameters(self, delay_response: Array, /) -> tuple[Array, Array]:
        """Estimate ``(tau, alpha)`` automatically via free-energy tail noise floor."""
        real_dtype = delay_response.real.dtype
        power = jnp.real(delay_response * jnp.conj(delay_response)).astype(real_dtype)
        # Estimate tail noise power from upper half of delay bins.
        tail = power[..., self.fft_size // 2 :]
        noise_est = jnp.median(tail, axis=-1) / jnp.asarray(
            math.log(2.0), dtype=real_dtype
        )
        zero = jnp.asarray(0.0, dtype=real_dtype)
        excess = jnp.maximum(
            power
            - jnp.asarray(self.free_energy_threshold, dtype=real_dtype)
            * noise_est[..., None],
            zero,
        )
        # Soft free-energy support estimate: weighted 99% delay extent + margin.
        k = jnp.arange(self.fft_size, dtype=real_dtype).reshape(
            (1,) * (power.ndim - 1) + (self.fft_size,)
        )
        excess_sum = jnp.sum(excess, axis=-1)
        positive = excess_sum > zero
        safe_sum = jnp.where(positive, excess_sum, jnp.asarray(1.0, dtype=real_dtype))
        mean_k = jnp.sum(k * excess, axis=-1) / safe_sum
        var_k = jnp.sum(((k - mean_k[..., None]) ** 2) * excess, axis=-1) / safe_sum
        spread_positive = var_k > zero
        safe_var = jnp.where(spread_positive, var_k, jnp.ones_like(var_k))
        spread = jnp.where(spread_positive, jnp.sqrt(safe_var), zero)
        tau_est = (
            mean_k
            + jnp.asarray(3.0, dtype=real_dtype) * spread
            + jnp.asarray(2.0, dtype=real_dtype)
        )
        delay_limit = max(1, self.fft_size - 1)
        default_tau = jnp.asarray(
            float(min(delay_limit, max(2, self.fft_size // 4))), dtype=real_dtype
        )
        tau = jnp.where(
            positive,
            jnp.clip(
                tau_est,
                jnp.asarray(1.0, dtype=real_dtype),
                jnp.asarray(float(delay_limit), dtype=real_dtype),
            ),
            default_tau,
        )
        alpha = jnp.full_like(tau, jnp.asarray(self.default_alpha, dtype=real_dtype))
        return tau, alpha

    def apply(
        self,
        frequency_response: ArrayLike,
        /,
        *,
        tau: ArrayLike | None = None,
        alpha: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array]:
        """Filter centered frequency response ``(..., fft_size)`` in the delay domain."""
        h_freq = jnp.asarray(frequency_response)
        if h_freq.ndim < 1 or h_freq.shape[-1] != self.fft_size:
            raise ValueError(
                f"frequency_response trailing axis must have length {self.fft_size}; got {h_freq.shape}."
            )
        real_dtype, complex_dtype = _fft_dtypes(h_freq)
        h_c = h_freq.astype(complex_dtype)
        ramp = _center_phase_ramp(self.fft_size, real_dtype).reshape(
            (1,) * (h_c.ndim - 1) + (self.fft_size,)
        )
        delay_resp = jnp.fft.ifft(h_c, axis=-1) * ramp

        if tau is None or alpha is None:
            est_tau, est_alpha = self.estimate_parameters(delay_resp)
            resolved_tau = (
                est_tau
                if tau is None
                else jnp.broadcast_to(jnp.asarray(tau, dtype=real_dtype), est_tau.shape)
            )
            resolved_alpha = (
                est_alpha
                if alpha is None
                else jnp.broadcast_to(
                    jnp.asarray(alpha, dtype=real_dtype), est_alpha.shape
                )
            )
        else:
            resolved_tau = jnp.broadcast_to(
                jnp.asarray(tau, dtype=real_dtype), h_c.shape[:-1]
            )
            resolved_alpha = jnp.broadcast_to(
                jnp.asarray(alpha, dtype=real_dtype), h_c.shape[:-1]
            )

        win = self.window(resolved_tau, resolved_alpha, dtype=real_dtype)
        filtered_delay = delay_resp * win.astype(complex_dtype)
        filtered_freq = jnp.fft.fft(filtered_delay * jnp.conj(ramp), axis=-1)
        return filtered_freq, resolved_tau, resolved_alpha


@final
class OFDMChannelEstimateResult(StrictModule, NonTrainableState):
    """Estimated OFDM frequency channel with noise-floor and ISI evidence."""

    __strict_contract__ = True

    channel_estimate: Complex[_BatchDims, _SymbolDim, _SubcarrierDim]
    ls_pilots: Complex[_BatchDims, _SymbolDim, _SubcarrierDim]
    estimated_noise_variance: Float[_BatchDims]
    isi_energy_ratio: Float[_BatchDims]
    effective_tau: Float[_BatchDims]
    effective_alpha: Float[_BatchDims]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


def _interpolate_1d_axis(
    values: Array,
    pilot_indices: tuple[int, ...],
    kind: OFDMInterpolationKind,
    corr_scale: float,
    noise_var: Array,
    /,
    *,
    causal: bool = False,
) -> tuple[Array, Array]:
    """Interpolate trailing axis ``L`` from precomputed pilot indices (pure JAX runtime)."""
    length = values.shape[-1]
    real_dtype = values.real.dtype
    complex_dtype = values.dtype
    if len(pilot_indices) == length and kind != "separable-lmmse":
        return values, jnp.ones(noise_var.shape, dtype=jnp.bool_)

    pilot_idx_np = np.asarray(pilot_indices, dtype=np.int32)
    pilot_idx_arr = jnp.asarray(pilot_idx_np, dtype=jnp.int32)
    pilot_vals = jnp.take(values, pilot_idx_arr, axis=-1)
    grid_pos = np.arange(length, dtype=np.float64)
    pilot_pos = pilot_idx_np.astype(np.float64)

    match kind:
        case "nearest" | "linear":
            right = np.searchsorted(pilot_pos, grid_pos)
            left = np.clip(right - 1, 0, pilot_pos.size - 1)
            right = np.minimum(right, pilot_pos.size - 1)
            status = jnp.ones(noise_var.shape, dtype=jnp.bool_)
            if kind == "nearest":
                nearest = np.where(
                    grid_pos - pilot_pos[left] <= pilot_pos[right] - grid_pos,
                    left,
                    right,
                )
                return (
                    jnp.take(pilot_vals, jnp.asarray(nearest, dtype=jnp.int32), axis=-1),
                    status,
                )
            span = pilot_pos[right] - pilot_pos[left]
            frac = np.where(
                span > 0.0, (grid_pos - pilot_pos[left]) / np.maximum(span, 1.0), 0.0
            )
            left_values = jnp.take(
                pilot_vals, jnp.asarray(left, dtype=jnp.int32), axis=-1
            )
            right_values = jnp.take(
                pilot_vals, jnp.asarray(right, dtype=jnp.int32), axis=-1
            )
            fraction = jnp.asarray(frac, dtype=complex_dtype).reshape(
                (1,) * (values.ndim - 1) + (length,)
            )
            return left_values + fraction * (right_values - left_values), status
        case "separable-lmmse":
            diff_pp = pilot_pos[:, None] - pilot_pos[None, :]
            diff_gp = grid_pos[:, None] - pilot_pos[None, :]
            r_pp_np = np.sinc(diff_pp * corr_scale)
            r_gp_np = np.sinc(diff_gp * corr_scale)
            if causal:
                # Uniform causal delay support [0, tau_max].
                r_pp = jnp.asarray(
                    r_pp_np * np.exp(-1.0j * np.pi * diff_pp * corr_scale),
                    dtype=complex_dtype,
                )
                r_gp = jnp.asarray(
                    r_gp_np * np.exp(-1.0j * np.pi * diff_gp * corr_scale),
                    dtype=complex_dtype,
                )
            else:
                r_pp = jnp.asarray(r_pp_np, dtype=complex_dtype)
                r_gp = jnp.asarray(r_gp_np, dtype=complex_dtype)
            p_count = pilot_idx_np.size
            eye = jnp.eye(p_count, dtype=complex_dtype)
            rhs = jnp.conj(r_gp.T)
            min_reg = jnp.asarray(jnp.finfo(real_dtype).eps, dtype=real_dtype)

            def _fit(pilots: Array, noise: Array) -> tuple[Array, Array]:
                reg = jnp.maximum(noise, min_reg).astype(complex_dtype)
                sol = solve(LinearSystem(DenseLinearOperator(r_pp + reg * eye)), rhs)
                return pilots @ jnp.conj(sol.value), jnp.all(sol.successful)

            flat_pilots = pilot_vals.reshape((noise_var.size, values.shape[-2], p_count))
            estimated, successful = jax.vmap(_fit)(flat_pilots, noise_var.reshape(-1))
            return estimated.reshape(values.shape), successful.reshape(noise_var.shape)
        case _:
            assert_never(kind)


@final
class OFDMChannelEstimatorPlan(StrictModule, NonTrainableState):
    """LS pilot extraction, linear/nearest/separable-LMMSE interpolation, and Tukey delay filter."""

    grid: OFDMResourceGrid
    interpolation: OFDMInterpolationKind = eqx.field(static=True)
    delay_spread_samples: float = eqx.field(static=True)
    doppler_spread_cycles: float = eqx.field(static=True)
    delay_filter: DelayDomainTukeyFilter | None
    pilot_freq_indices: tuple[int, ...] = eqx.field(static=True)
    pilot_symbol_indices: tuple[int, ...] = eqx.field(static=True)
    _pilot_rows: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = eqx.field(
        static=True
    )
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: OFDMResourceGrid,
        /,
        *,
        interpolation: OFDMInterpolationKind = "linear",
        delay_spread_samples: float | None = None,
        doppler_spread_cycles: float = 0.05,
        delay_filter: DelayDomainTukeyFilter | None = None,
    ) -> None:
        resolved_interp = parse(interpolation, OFDMInterpolationKind, "interpolation")
        default_ds = float(max(1, grid.cyclic_prefix_length or grid.fft_size // 8))
        ds = (
            default_ds
            if delay_spread_samples is None
            else positive_finite_float(delay_spread_samples, "delay_spread_samples")
        )
        doppler = finite_real_scalar(doppler_spread_cycles, "doppler_spread_cycles")
        if doppler < 0.0:
            raise ValueError("doppler_spread_cycles must be finite and nonnegative.")
        if delay_filter is not None and delay_filter.fft_size != grid.fft_size:
            raise ValueError("delay_filter.fft_size must match grid.fft_size.")
        host_mask = np.asarray(jax.device_get(grid.pilot_mask), dtype=np.bool_)
        host_mask = host_mask & np.asarray(grid.active_mask)[None, :]
        if not np.any(host_mask):
            raise ValueError(
                "OFDM channel estimation requires at least one active pilot."
            )
        host_pilots = np.asarray(grid.pilot_values)[host_mask]
        if not np.all(np.isfinite(host_pilots)) or np.any(host_pilots == 0):
            raise ValueError(
                "OFDM pilot values must be finite and nonzero at active pilot positions."
            )
        freq_indices = tuple(int(i) for i in np.flatnonzero(np.any(host_mask, axis=0)))
        sym_indices = tuple(int(i) for i in np.flatnonzero(np.any(host_mask, axis=1)))
        row_groups: dict[tuple[int, ...], list[int]] = {}
        for row in sym_indices:
            structure = tuple(int(i) for i in np.flatnonzero(host_mask[row]))
            row_groups.setdefault(structure, []).append(row)
        pilot_rows = tuple((columns, tuple(rows)) for columns, rows in row_groups.items())
        self.grid = grid
        self.interpolation = resolved_interp
        self.delay_spread_samples = ds
        self.doppler_spread_cycles = doppler
        self.delay_filter = delay_filter
        self.pilot_freq_indices = freq_indices
        self.pilot_symbol_indices = sym_indices
        self._pilot_rows = pilot_rows
        payload: dict[str, object] = {
            "kind": "ofdm-channel-estimator-plan",
            "grid_id": grid.grid_id,
            "interpolation": resolved_interp,
            "delay_spread_samples": ds,
            "doppler_spread_cycles": doppler,
            "delay_filter": None if delay_filter is None else delay_filter.filter_id,
            "pilot_freq_indices": freq_indices,
            "pilot_symbol_indices": sym_indices,
        }
        if len(pilot_rows) > 1:
            payload["pilot_rows"] = pilot_rows
        self.plan_id = canonical_fingerprint(payload)

    def estimate(
        self,
        received_grid: ArrayLike,
        /,
        *,
        noise_variance: ArrayLike | None = None,
        tau: ArrayLike | None = None,
        alpha: ArrayLike | None = None,
    ) -> OFDMChannelEstimateResult:
        """Estimate frequency-domain channel ``(..., num_symbols, fft_size)`` from received pilots."""
        rx = jnp.asarray(received_grid)
        expected_tail = (self.grid.num_symbols, self.grid.fft_size)
        if rx.ndim < 2 or rx.shape[-2:] != expected_tail:
            raise ValueError(
                f"received_grid must end with {expected_tail}; got {rx.shape}."
            )
        real_dtype, complex_dtype = _fft_dtypes(rx)
        rx_c = rx.astype(complex_dtype)
        batch_shape = rx_c.shape[:-2]
        mask = self.grid.pilot_mask & self.grid.active_mask[None, :]
        pvals = self.grid.pilot_values.astype(complex_dtype)
        bshape = (1,) * len(batch_shape) + expected_tail
        mask_b = mask.reshape(bshape)
        pvals_b = pvals.reshape(bshape)

        zero_c = jnp.asarray(0.0, dtype=complex_dtype)
        one_c = jnp.asarray(1.0, dtype=complex_dtype)
        valid_pilot = mask_b & jnp.isfinite(pvals_b) & (pvals_b != zero_c)
        safe_pv = jnp.where(valid_pilot, pvals_b, one_c)
        ls_pilots = jnp.where(valid_pilot, rx_c / safe_pv, zero_c)

        if noise_variance is None:
            n0 = jnp.full(
                batch_shape, jnp.asarray(1.0e-3, dtype=real_dtype), dtype=real_dtype
            )
        else:
            n0 = jnp.broadcast_to(
                jnp.asarray(noise_variance, dtype=real_dtype), batch_shape
            )
            n0 = eqx.error_if(
                n0,
                ~jnp.all(jnp.isfinite(n0)) | jnp.any(n0 < 0),
                "noise_variance must be finite and nonnegative.",
            )

        success = jnp.all(~mask_b | valid_pilot)
        freq_corr = self.delay_spread_samples / self.grid.fft_size
        if len(self._pilot_rows) == 1:
            h_freq, freq_ok = _interpolate_1d_axis(
                ls_pilots,
                self.pilot_freq_indices,
                self.interpolation,
                freq_corr,
                n0,
                causal=True,
            )
            success = success & jnp.all(freq_ok)
        else:
            h_freq = jnp.zeros_like(ls_pilots)
            for columns, rows in self._pilot_rows:
                row_idx = jnp.asarray(rows, dtype=jnp.int32)
                pilot_estimates = jnp.take(ls_pilots, row_idx, axis=-2)
                filled, freq_ok = _interpolate_1d_axis(
                    pilot_estimates,
                    columns,
                    self.interpolation,
                    freq_corr,
                    n0,
                    causal=True,
                )
                h_freq = h_freq.at[..., row_idx, :].set(filled)
                success = success & jnp.all(freq_ok)
        h_swapped = jnp.swapaxes(h_freq, -1, -2)
        h_time_swapped, time_ok = _interpolate_1d_axis(
            h_swapped,
            self.pilot_symbol_indices,
            self.interpolation,
            max(self.doppler_spread_cycles, 1.0e-3),
            n0,
            causal=False,
        )
        h_est = jnp.swapaxes(h_time_swapped, -1, -2)

        # Compute delay-domain ISI evidence (energy outside cyclic prefix length).
        ramp = _center_phase_ramp(self.grid.fft_size, real_dtype).reshape(
            (1,) * (h_est.ndim - 1) + (self.grid.fft_size,)
        )
        delay_profile = jnp.fft.ifft(h_est, axis=-1) * ramp
        delay_power = jnp.mean(
            jnp.real(delay_profile * jnp.conj(delay_profile)).astype(real_dtype),
            axis=-2,
        )
        cp_cutoff = max(1, self.grid.cyclic_prefix_length + 1)
        total_delay_energy = jnp.sum(delay_power, axis=-1)
        out_cp_energy = jnp.sum(delay_power[..., cp_cutoff:], axis=-1)
        zero = jnp.asarray(0.0, dtype=real_dtype)
        one = jnp.asarray(1.0, dtype=real_dtype)
        safe_total = jnp.where(total_delay_energy > zero, total_delay_energy, one)
        isi_ratio = jnp.where(total_delay_energy > zero, out_cp_energy / safe_total, zero)

        if self.delay_filter is not None:
            h_est, eff_tau_sym, eff_alpha_sym = self.delay_filter.apply(
                h_est, tau=tau, alpha=alpha
            )
            eff_tau = jnp.mean(eff_tau_sym, axis=-1)
            eff_alpha = jnp.mean(eff_alpha_sym, axis=-1)
        else:
            eff_tau = jnp.full(
                batch_shape,
                jnp.asarray(float(self.grid.fft_size), dtype=real_dtype),
                dtype=real_dtype,
            )
            eff_alpha = jnp.zeros(batch_shape, dtype=real_dtype)

        # Refine noise floor estimate from tail of delay profile when noise_variance was omitted.
        if noise_variance is None:
            tail = delay_power[..., self.grid.fft_size // 2 :]
            n0 = jnp.median(tail, axis=-1) / jnp.asarray(math.log(2.0), dtype=real_dtype)

        successful = (
            success
            & jnp.all(time_ok)
            & jnp.all(jnp.isfinite(h_est))
            & jnp.all(jnp.isfinite(isi_ratio))
            & jnp.all(jnp.isfinite(n0))
        )
        return OFDMChannelEstimateResult(
            channel_estimate=h_est,
            ls_pilots=ls_pilots,
            estimated_noise_variance=n0,
            isi_energy_ratio=isi_ratio,
            effective_tau=eff_tau,
            effective_alpha=eff_alpha,
            successful=successful,
            plan_id=self.plan_id,
        )


__all__ = [
    "DelayDomainTukeyFilter",
    "OFDMChannelEstimateResult",
    "OFDMChannelEstimatorPlan",
    "OFDMInterpolationKind",
    "OFDMPlan",
    "OFDMResourceGrid",
    "ofdm_demodulate",
    "ofdm_modulate",
]
