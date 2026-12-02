#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable Phase Gradient Autofocus (PGA) and regularized SAR objectives."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float, positive_integer
from ...typing import Bool, Complex, Dim, Float, Identifier, Int32, Scalar


class _RowDim(Dim):
    """SAR range-line dimension."""


class _AzDim(Dim):
    """SAR azimuth / cross-range dimension."""


class _IterDim(Dim):
    """Fixed PGA scan iteration history length."""


def _image_contrast(image: Array, /) -> Array:
    """Return amplitude contrast ``std(|I|) / mean(|I|)``."""
    r_dtype = image.real.dtype
    amp = jnp.abs(image).astype(r_dtype)
    mean_amp = jnp.mean(amp)
    tiny = jnp.asarray(jnp.finfo(r_dtype).tiny, dtype=r_dtype)
    return jnp.std(amp) / jnp.maximum(mean_amp, tiny)


def _detrend_phase(phase: Array, /) -> Array:
    """Remove unobservable constant and linear phase ramps over aperture indices."""
    n = phase.shape[0]
    dtype = phase.dtype
    coords = jnp.arange(n, dtype=dtype) - jnp.asarray(0.5 * (n - 1), dtype=dtype)
    mean_phi = jnp.mean(phase)
    denom = jnp.sum(coords * coords)
    slope = jnp.sum(coords * (phase - mean_phi)) / jnp.maximum(
        denom, jnp.asarray(1.0, dtype=dtype)
    )
    return phase - (mean_phi + slope * coords)


def _circular_shift_to_zero(image: Array, /) -> Array:
    """Circularly roll each range row so its strongest scatterer sits at azimuth index 0."""
    n_az = image.shape[1]
    peaks = jnp.argmax(jnp.real(image * jnp.conj(image)), axis=1)
    cols = jnp.arange(n_az, dtype=jnp.int32)[None, :]
    gather_idx = jnp.mod(cols + peaks[:, None], n_az)
    return jnp.take_along_axis(image, gather_idx, axis=1)


def _adaptive_window_half_width(
    shifted: Array,
    min_half_width: int,
    max_half_width: int,
    threshold_db: float,
    /,
) -> Array:
    """Estimate symmetric PGA window half-width from the averaged azimuth intensity."""
    n_az = shifted.shape[1]
    r_dtype = shifted.real.dtype
    profile = jnp.mean(jnp.real(shifted * jnp.conj(shifted)), axis=0).astype(r_dtype)
    peak = jnp.maximum(profile[0], jnp.asarray(jnp.finfo(r_dtype).tiny, dtype=r_dtype))
    ratio = jnp.asarray(10.0 ** (-threshold_db / 10.0), dtype=r_dtype)
    above = profile >= peak * ratio
    dist = jnp.minimum(
        jnp.arange(n_az, dtype=jnp.int32),
        n_az - jnp.arange(n_az, dtype=jnp.int32),
    )
    est = jnp.max(jnp.where(above, dist, jnp.asarray(0, dtype=jnp.int32)))
    # Wahl et al. (1994) 1.5x safety margin prevents truncating blurred PSF sidelobes.
    padded_est = jnp.ceil(jnp.asarray(1.5, dtype=r_dtype) * est.astype(r_dtype)).astype(
        jnp.int32
    )
    return jnp.clip(
        padded_est,
        jnp.asarray(min_half_width, dtype=jnp.int32),
        jnp.asarray(max_half_width, dtype=jnp.int32),
    )


def _pga_iteration_update(
    image: Array,
    half_width: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Perform one ML phase-gradient estimation and aperture correction step."""
    n_az = image.shape[1]
    r_dtype = image.real.dtype
    shifted = _circular_shift_to_zero(image)
    dist = jnp.minimum(
        jnp.arange(n_az, dtype=jnp.int32),
        n_az - jnp.arange(n_az, dtype=jnp.int32),
    )
    win_mask = (dist <= half_width).astype(r_dtype)
    windowed = shifted * win_mask[None, :].astype(image.dtype)

    # Contiguous aperture spectrum via fftshift(fft(...)).
    aperture_win = jnp.fft.fftshift(jnp.fft.fft(windowed, axis=1), axes=1)
    # Wahl et al. (1994) ML phase-gradient estimator across adjacent pulses.
    cross = jnp.sum(jnp.conj(aperture_win[:, :-1]) * aperture_win[:, 1:], axis=0)
    grad_phi = jnp.angle(cross).astype(r_dtype)
    raw_phi = jnp.concatenate((jnp.zeros((1,), dtype=r_dtype), jnp.cumsum(grad_phi)))
    delta_phi = _detrend_phase(raw_phi)
    rms_update = jnp.sqrt(jnp.mean(delta_phi * delta_phi))

    # Apply conjugate phase correction to full image aperture spectrum.
    full_aperture = jnp.fft.fftshift(jnp.fft.fft(image, axis=1), axes=1)
    correction = jax.lax.complex(jnp.cos(-delta_phi), jnp.sin(-delta_phi)).astype(
        image.dtype
    )
    corrected_aperture = full_aperture * correction[None, :]
    corrected_image = jnp.fft.ifft(jnp.fft.ifftshift(corrected_aperture, axes=1), axis=1)
    return corrected_image, delta_phi, rms_update


@final
class PhaseGradientAutofocusResult(StrictModule, NonTrainableState):
    """Focused SAR image, recovered aperture phase error, and convergence evidence."""

    __strict_contract__ = True

    focused_image: Complex[_RowDim, _AzDim]
    estimated_phase_error_rad: Float[_AzDim]
    phase_update_rms_history: Float[_IterDim]
    contrast_history: Float[_IterDim]
    initial_contrast: Float[Scalar]
    final_contrast: Float[Scalar]
    iterations_executed: Int32[Scalar]
    converged: Bool[Scalar]
    finite: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class PhaseGradientAutofocusPlan(StrictModule, NonTrainableState):
    """Differentiable ``lax.scan`` Phase Gradient Autofocus (PGA) plan."""

    max_iterations: int = eqx.field(static=True)
    convergence_rms_rad: float = eqx.field(static=True)
    initial_window_fraction: float = eqx.field(static=True)
    window_decay: float = eqx.field(static=True)
    min_window_half_width: int = eqx.field(static=True)
    adaptive_window: bool = eqx.field(static=True)
    adaptive_threshold_db: float = eqx.field(static=True)
    azimuth_axis: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 12,
        convergence_rms_rad: float = 1.0e-3,
        initial_window_fraction: float = 0.5,
        window_decay: float = 0.75,
        min_window_half_width: int = 2,
        adaptive_window: bool = True,
        adaptive_threshold_db: float = 10.0,
        azimuth_axis: int = 1,
    ) -> None:
        iters = positive_integer(max_iterations, "max_iterations")
        tol = positive_finite_float(convergence_rms_rad, "convergence_rms_rad")
        init_frac = positive_finite_float(
            initial_window_fraction, "initial_window_fraction"
        )
        if init_frac > 1.0:
            raise ValueError("initial_window_fraction must lie in (0, 1].")
        decay = positive_finite_float(window_decay, "window_decay")
        if decay > 1.0:
            raise ValueError("window_decay must lie in (0, 1].")
        min_hw = positive_integer(min_window_half_width, "min_window_half_width")
        if not isinstance(adaptive_window, bool):
            raise TypeError("adaptive_window must be a bool.")
        thresh_db = positive_finite_float(adaptive_threshold_db, "adaptive_threshold_db")
        if azimuth_axis not in (0, 1, -1, -2):
            raise ValueError("azimuth_axis must select axis 0 or 1 of a 2D SAR image.")
        self.max_iterations = iters
        self.convergence_rms_rad = tol
        self.initial_window_fraction = init_frac
        self.window_decay = decay
        self.min_window_half_width = min_hw
        self.adaptive_window = adaptive_window
        self.adaptive_threshold_db = thresh_db
        self.azimuth_axis = azimuth_axis % 2
        self.plan_id = canonical_fingerprint(
            {
                "kind": "phase-gradient-autofocus-plan",
                "max_iterations": iters,
                "convergence_rms_rad": tol,
                "initial_window_fraction": init_frac,
                "window_decay": decay,
                "min_window_half_width": min_hw,
                "adaptive_window": adaptive_window,
                "adaptive_threshold_db": thresh_db,
                "azimuth_axis": self.azimuth_axis,
            }
        )

    def focus(self, image: ArrayLike, /) -> PhaseGradientAutofocusResult:
        """Iteratively estimate and remove 1D azimuth aperture phase error via ``lax.scan``."""
        raw = jnp.asarray(image)
        if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 4:
            raise ValueError(
                "PGA requires a 2D complex SAR image with azimuth size >= 4."
            )
        if not jnp.issubdtype(raw.dtype, jnp.complexfloating):
            raw = raw.astype(jnp.complex128)
        canonical = raw if self.azimuth_axis == 1 else jnp.swapaxes(raw, 0, 1)
        n_az = canonical.shape[1]
        r_dtype = canonical.real.dtype
        max_hw = max(
            self.min_window_half_width,
            min(n_az // 2, int(round(0.5 * self.initial_window_fraction * n_az))),
        )
        init_contrast = _image_contrast(canonical)
        tol = jnp.asarray(self.convergence_rms_rad, dtype=r_dtype)
        schedule = jnp.asarray(
            [
                max(
                    self.min_window_half_width,
                    int(round(max_hw * (self.window_decay**it))),
                )
                for it in range(self.max_iterations)
            ],
            dtype=jnp.int32,
        )

        def _step(
            carry: tuple[Array, Array, Array, Array],
            sched_hw: Array,
        ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array]]:
            cur_img, total_phi, done, executed = carry
            if self.adaptive_window:
                shifted = _circular_shift_to_zero(cur_img)
                adapt_hw = _adaptive_window_half_width(
                    shifted,
                    self.min_window_half_width,
                    max_hw,
                    self.adaptive_threshold_db,
                )
                hw = jnp.minimum(adapt_hw, sched_hw)
            else:
                hw = sched_hw
            next_img, delta_phi, rms = _pga_iteration_update(cur_img, hw)
            keep_img = jnp.where(done, cur_img, next_img)
            keep_phi = jnp.where(done, total_phi, _detrend_phase(total_phi + delta_phi))
            step_rms = jnp.where(done, jnp.asarray(0.0, dtype=r_dtype), rms)
            next_executed = executed + (~done).astype(jnp.int32)
            next_done = done | (rms <= tol)
            contrast = _image_contrast(keep_img)
            return (keep_img, keep_phi, next_done, next_executed), (step_rms, contrast)

        init_carry = (
            canonical,
            jnp.zeros((n_az,), dtype=r_dtype),
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
        )
        (focused_canon, total_phi, converged, executed), (rms_hist, contrast_hist) = (
            jax.lax.scan(_step, init_carry, schedule)
        )
        focused = (
            focused_canon if self.azimuth_axis == 1 else jnp.swapaxes(focused_canon, 0, 1)
        )
        return PhaseGradientAutofocusResult(
            focused_image=focused,
            estimated_phase_error_rad=total_phi,
            phase_update_rms_history=rms_hist,
            contrast_history=contrast_hist,
            initial_contrast=init_contrast,
            final_contrast=contrast_hist[-1],
            iterations_executed=executed,
            converged=converged,
            finite=jnp.all(jnp.isfinite(focused)) & jnp.all(jnp.isfinite(total_phi)),
            plan_id=self.plan_id,
        )


def regularized_sar_objective(
    forward_op: Callable[[Array], Array],
    phase_history: ArrayLike,
    /,
    *,
    sparsity_weight: float = 1.0e-3,
    l2_weight: float = 0.0,
    smoothing_epsilon: float = 1.0e-6,
) -> Callable[[Array], Array]:
    """Build a differentiable compressed-sensing SAR loss for ``phydrax.optim``."""
    if not callable(forward_op):
        raise TypeError("forward_op must be callable.")
    lam1 = (
        positive_finite_float(sparsity_weight, "sparsity_weight")
        if sparsity_weight > 0.0
        else 0.0
    )
    if sparsity_weight < 0.0 or not math.isfinite(sparsity_weight):
        raise ValueError("sparsity_weight must be finite and nonnegative.")
    if l2_weight < 0.0 or not math.isfinite(l2_weight):
        raise ValueError("l2_weight must be finite and nonnegative.")
    eps = positive_finite_float(smoothing_epsilon, "smoothing_epsilon")
    obs = jnp.asarray(phase_history, dtype=jnp.complex128)

    def _loss(image: Array) -> Array:
        residual = forward_op(image) - obs
        r_dtype = residual.real.dtype
        data_term = jnp.asarray(0.5, dtype=r_dtype) * jnp.sum(
            jnp.real(residual * jnp.conj(residual))
        ).astype(r_dtype)
        mag_sq = jnp.real(image * jnp.conj(image)).astype(r_dtype)
        eps_sq = jnp.asarray(eps * eps, dtype=r_dtype)
        sparse_term = jnp.asarray(lam1, dtype=r_dtype) * jnp.sum(
            jnp.sqrt(mag_sq + eps_sq) - jnp.asarray(eps, dtype=r_dtype)
        )
        ridge_term = jnp.asarray(0.5 * l2_weight, dtype=r_dtype) * jnp.sum(mag_sq)
        return data_term + sparse_term + ridge_term

    return _loss


__all__ = [
    "PhaseGradientAutofocusPlan",
    "PhaseGradientAutofocusResult",
    "regularized_sar_objective",
]
