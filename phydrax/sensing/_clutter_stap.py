#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Moving-target-indication clutter cancelers and Cholesky-solved STAP."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import (
    LinearSystem,
    shrink_covariance,
    ShrinkageEstimatorKind,
    solve,
    TriangularLinearOperator,
)
from ..signal._advanced import sample_covariance_matrix
from ..typing import (
    Bool,
    Complex,
    Dim,
    Float,
    Identifier,
    Inexact,
    parse,
    Scalar,
    VariadicDim,
)


type MTIMode = Literal[
    "mean-projection",
    "single-delay",
    "double-delay",
    "length-preserving-double-delay",
    "velocity-notch",
]
type STAPCovarianceMode = Literal["full", "diagonal-loading", "rblw", "oas"]
type STAPNormalization = Literal["distortionless", "unit-noise-gain"]


class _DataDims(VariadicDim):
    """Arbitrary radar CPI tensor shape."""


class _BatchDims(VariadicDim):
    """Leading batch axes for STAP steering hypotheses."""


class _SpaceTimeDim(Dim):
    """Joint space-time dimension ``num_elements * num_pulses``."""


def _normalize_axis(axis: int, ndim: int, /) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an integer.")
    if ndim < 1:
        raise ValueError("Input array must have rank at least 1.")
    if axis < -ndim or axis >= ndim:
        raise ValueError(f"axis {axis} out of range for rank {ndim}.")
    return axis % ndim


def _as_inexact(values: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(values)
    if arr.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be numeric, not bool.")
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = arr.astype(jnp.float64)
    return arr


@final
class MTIClutterResult(StrictModule, NonTrainableState):
    """MTI clutter-suppressed radar data cube with attenuation evidence."""

    __strict_contract__ = True

    filtered: Inexact[_DataDims]
    clutter_attenuation_db: Float[Scalar]
    finite: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class MTIClutterPlan(StrictModule, NonTrainableState):
    """Moving Target Indication (MTI) stationary-clutter suppression plan."""

    mode: MTIMode = eqx.field(static=True)
    slow_time_axis: int = eqx.field(static=True)
    prf_hz: float | None = eqx.field(static=True)
    wavelength_m: float | None = eqx.field(static=True)
    notch_velocity_mps: float | None = eqx.field(static=True)
    center_velocity_mps: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: MTIMode = "double-delay",
        slow_time_axis: int = -1,
        prf_hz: float | None = None,
        wavelength_m: float | None = None,
        notch_velocity_mps: float | None = None,
        center_velocity_mps: float = 0.0,
    ) -> None:
        resolved_mode = parse(mode, MTIMode, "mode")
        if isinstance(slow_time_axis, bool) or not isinstance(slow_time_axis, int):
            raise TypeError("slow_time_axis must be an integer.")
        prf = None if prf_hz is None else positive_finite_float(prf_hz, "prf_hz")
        wl = (
            None
            if wavelength_m is None
            else positive_finite_float(wavelength_m, "wavelength_m")
        )
        v_notch = (
            None
            if notch_velocity_mps is None
            else positive_finite_float(notch_velocity_mps, "notch_velocity_mps")
        )
        v_center = finite_real_scalar(center_velocity_mps, "center_velocity_mps")
        if resolved_mode == "velocity-notch" and (
            prf is None or wl is None or v_notch is None
        ):
            raise ValueError(
                "velocity-notch mode requires prf_hz, wavelength_m, and notch_velocity_mps."
            )
        self.mode = resolved_mode
        self.slow_time_axis = slow_time_axis
        self.prf_hz = prf
        self.wavelength_m = wl
        self.notch_velocity_mps = v_notch
        self.center_velocity_mps = v_center
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mti-clutter-plan",
                "mode": resolved_mode,
                "slow_time_axis": slow_time_axis,
                "prf_hz": prf,
                "wavelength_m": wl,
                "notch_velocity_mps": v_notch,
                "center_velocity_mps": v_center,
            }
        )

    def _apply_velocity_notch(self, canonical: Array, /) -> Array:
        pulses = canonical.shape[-1]
        real_dtype = canonical.real.dtype
        if (
            self.prf_hz is None
            or self.wavelength_m is None
            or self.notch_velocity_mps is None
        ):
            raise ValueError(
                "velocity-notch mode requires prf_hz, wavelength_m, and notch_velocity_mps."
            )
        doppler_hz = jnp.fft.fftfreq(pulses, d=1.0 / self.prf_hz).astype(real_dtype)
        velocities = jnp.asarray(0.5 * self.wavelength_m, dtype=real_dtype) * doppler_hz
        center = jnp.asarray(self.center_velocity_mps, dtype=real_dtype)
        half_width = jnp.asarray(self.notch_velocity_mps, dtype=real_dtype)
        pass_mask = (jnp.abs(velocities - center) > half_width).astype(real_dtype)
        bshape = (1,) * (canonical.ndim - 1) + (pulses,)
        spectrum = jnp.fft.fft(canonical, axis=-1)
        notched = jnp.fft.ifft(
            spectrum * pass_mask.reshape(bshape).astype(spectrum.dtype), axis=-1
        )
        if jnp.issubdtype(canonical.dtype, jnp.complexfloating):
            return notched.astype(canonical.dtype)
        return jnp.real(notched).astype(canonical.dtype)

    def apply(self, data: ArrayLike, /) -> MTIClutterResult:
        """Suppress stationary or low-Doppler clutter along ``slow_time_axis``."""
        arr = _as_inexact(data, "data")
        axis = _normalize_axis(self.slow_time_axis, arr.ndim)
        canonical = jnp.moveaxis(arr, axis, -1)
        pulses = canonical.shape[-1]
        match self.mode:
            case "mean-projection":
                if pulses < 1:
                    raise ValueError("mean-projection requires at least 1 pulse.")
                out = canonical - jnp.mean(canonical, axis=-1, keepdims=True)
            case "single-delay":
                if pulses < 2:
                    raise ValueError("single-delay MTI requires at least 2 pulses.")
                out = canonical[..., 1:] - canonical[..., :-1]
            case "double-delay":
                if pulses < 3:
                    raise ValueError("double-delay MTI requires at least 3 pulses.")
                two = jnp.asarray(2.0, dtype=canonical.real.dtype).astype(canonical.dtype)
                out = (
                    canonical[..., 2:] - two * canonical[..., 1:-1] + canonical[..., :-2]
                )
            case "length-preserving-double-delay":
                if pulses < 3:
                    raise ValueError(
                        "length-preserving-double-delay MTI requires at least 3 pulses."
                    )
                two = jnp.asarray(2.0, dtype=canonical.real.dtype).astype(canonical.dtype)
                first = canonical[..., 1:2] - canonical[..., 0:1]
                middle = (
                    canonical[..., 2:] - two * canonical[..., 1:-1] + canonical[..., :-2]
                )
                last = canonical[..., -1:] - canonical[..., -2:-1]
                out = jnp.concatenate((first, middle, last), axis=-1)
            case "velocity-notch":
                if pulses < 2:
                    raise ValueError("velocity-notch MTI requires at least 2 pulses.")
                out = self._apply_velocity_notch(canonical)
            case _:
                assert_never(self.mode)

        filtered = jnp.moveaxis(out, -1, axis)
        real_dtype = arr.real.dtype
        tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
        in_energy = jnp.mean(jnp.real(arr * jnp.conj(arr))).astype(real_dtype)
        out_energy = jnp.mean(jnp.real(filtered * jnp.conj(filtered))).astype(real_dtype)
        ten = jnp.asarray(10.0, dtype=real_dtype)
        attenuation_db = ten * jnp.log10(
            jnp.maximum(in_energy, tiny) / jnp.maximum(out_energy, tiny)
        )
        return MTIClutterResult(
            filtered=filtered,
            clutter_attenuation_db=attenuation_db,
            finite=jnp.all(jnp.isfinite(filtered)),
            plan_id=self.plan_id,
        )


def space_time_steering_vector(
    spatial_frequencies: ArrayLike,
    doppler_frequencies: ArrayLike,
    num_elements: int,
    num_pulses: int,
    /,
) -> Array:
    """Build Kronecker space-time steering vector ``a_d(f_d) ⊗ a_s(f_s)``.

    Normalized spatial frequency ``f_s = (d / lambda) sin(theta)`` and normalized
    Doppler frequency ``f_d = f_D / PRF`` are cycles per element/pulse.
    """
    n_el = positive_integer(num_elements, "num_elements")
    n_pu = positive_integer(num_pulses, "num_pulses")
    fs = _as_inexact(spatial_frequencies, "spatial_frequencies")
    fd = _as_inexact(doppler_frequencies, "doppler_frequencies")
    if jnp.issubdtype(fs.dtype, jnp.complexfloating) or jnp.issubdtype(
        fd.dtype, jnp.complexfloating
    ):
        raise TypeError("spatial_frequencies and doppler_frequencies must be real.")
    real_dtype = jnp.result_type(fs.dtype, fd.dtype)
    fs_b, fd_b = jnp.broadcast_arrays(fs.astype(real_dtype), fd.astype(real_dtype))
    two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
    lead = (1,) * fs_b.ndim
    el_idx = jnp.arange(n_el, dtype=real_dtype).reshape((*lead, n_el))
    pu_idx = jnp.arange(n_pu, dtype=real_dtype).reshape((*lead, n_pu))
    phase_s = two_pi * fs_b[..., None] * el_idx
    phase_d = two_pi * fd_b[..., None] * pu_idx
    a_s = jax.lax.complex(jnp.cos(phase_s), jnp.sin(phase_s))
    a_d = jax.lax.complex(jnp.cos(phase_d), jnp.sin(phase_d))
    kron = a_d[..., :, None] * a_s[..., None, :]
    return kron.reshape((*fs_b.shape, n_pu * n_el))


def _solve_cholesky_system(factor: Array, rhs: Array, /) -> tuple[Array, Array]:
    """Solve ``(L L^H) x = rhs`` via native triangular solves without inversion."""
    lower_op = TriangularLinearOperator(factor, lower=True)
    upper_op = TriangularLinearOperator(jnp.conj(factor.T), lower=False)
    res_u = solve(LinearSystem(lower_op), rhs)
    res_x = solve(LinearSystem(upper_op), jnp.asarray(res_u.value))
    return jnp.asarray(res_x.value), res_u.successful & res_x.successful


@final
class STAPResult(StrictModule, NonTrainableState):
    """STAP adaptive weight vector, SINR improvement, and conditioning evidence."""

    __strict_contract__ = True

    weights: Complex[_BatchDims, _SpaceTimeDim]
    output: Complex[_BatchDims] | None
    output_sinr_linear: Float[_BatchDims]
    sinr_improvement_db: Float[_BatchDims]
    shrinkage_intensity: Float[Scalar]
    condition_number: Float[Scalar]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class STAPPlan(StrictModule, NonTrainableState):
    """Space-Time Adaptive Processing plan backed by native covariance shrinkage & Cholesky."""

    covariance_mode: STAPCovarianceMode = eqx.field(static=True)
    diagonal_loading: float = eqx.field(static=True)
    normalization: STAPNormalization = eqx.field(static=True)
    forward_backward: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        covariance_mode: STAPCovarianceMode = "rblw",
        diagonal_loading: float = 1.0e-6,
        normalization: STAPNormalization = "distortionless",
        forward_backward: bool = False,
    ) -> None:
        resolved_mode = parse(covariance_mode, STAPCovarianceMode, "covariance_mode")
        resolved_norm = parse(normalization, STAPNormalization, "normalization")
        loading = finite_real_scalar(diagonal_loading, "diagonal_loading")
        if loading < 0.0:
            raise ValueError("diagonal_loading must be finite and nonnegative.")
        if not isinstance(forward_backward, bool):
            raise TypeError("forward_backward must be a bool.")
        self.covariance_mode = resolved_mode
        self.diagonal_loading = loading
        self.normalization = resolved_norm
        self.forward_backward = forward_backward
        self.plan_id = canonical_fingerprint(
            {
                "kind": "stap-plan",
                "covariance_mode": resolved_mode,
                "diagonal_loading": loading,
                "normalization": resolved_norm,
                "forward_backward": forward_backward,
            }
        )

    def _shrink_method(self) -> tuple[ShrinkageEstimatorKind, float]:
        match self.covariance_mode:
            case "full":
                return "diagonal-loading", 0.0
            case "diagonal-loading":
                return "diagonal-loading", self.diagonal_loading
            case "rblw":
                return "rblw", self.diagonal_loading
            case "oas":
                return "oas", self.diagonal_loading
            case _:
                assert_never(self.covariance_mode)

    def solve(
        self,
        steering_vectors: ArrayLike,
        /,
        *,
        covariance: ArrayLike | None = None,
        training_snapshots: ArrayLike | None = None,
        training_mask: ArrayLike | None = None,
        sample_count: int | None = None,
        cut_snapshot: ArrayLike | None = None,
    ) -> STAPResult:
        """Compute Cholesky-solved STAP weights from covariance or training snapshots."""
        if (covariance is None) == (training_snapshots is None):
            raise ValueError("Provide exactly one of covariance or training_snapshots.")
        if covariance is not None:
            raw_cov = _as_inexact(covariance, "covariance")
            if raw_cov.ndim != 2 or raw_cov.shape[0] != raw_cov.shape[1]:
                raise ValueError("covariance must be a 2D square Hermitian matrix.")
            k_samples = (
                raw_cov.shape[0]
                if sample_count is None
                else positive_integer(sample_count, "sample_count")
            )
        elif training_snapshots is not None:
            snaps = _as_inexact(training_snapshots, "training_snapshots")
            if snaps.ndim != 2:
                raise ValueError(
                    "training_snapshots must have shape (space_time_dim, num_snapshots)."
                )
            raw_cov = sample_covariance_matrix(
                snaps, mask=training_mask, forward_backward=self.forward_backward
            )
            k_samples = (
                snaps.shape[-1]
                if sample_count is None
                else positive_integer(sample_count, "sample_count")
            )
        else:
            raise ValueError("Provide exactly one of covariance or training_snapshots.")

        dim = raw_cov.shape[0]
        steering = _as_inexact(steering_vectors, "steering_vectors")
        if steering.ndim < 1 or steering.shape[-1] != dim:
            raise ValueError(
                f"steering_vectors trailing axis must match space-time dimension {dim}."
            )
        complex_dtype = (
            jnp.dtype(jnp.complex128)
            if jnp.result_type(raw_cov.real.dtype, steering.real.dtype)
            == jnp.dtype(jnp.float64)
            else jnp.dtype(jnp.complex64)
        )
        cov_c = raw_cov.astype(complex_dtype)
        steer_c = steering.astype(complex_dtype)
        batch_shape = steer_c.shape[:-1]
        real_dtype = cov_c.real.dtype

        method, loading = self._shrink_method()
        shrunk = shrink_covariance(
            cov_c, k_samples, method=method, loading=loading, compute_cholesky=True
        )
        if shrunk.cholesky_factor is None:
            raise ValueError("Cholesky factorization was not populated by shrinkage.")
        factor = shrunk.cholesky_factor
        flat_steer = steer_c.reshape((-1, dim))
        # Solve R w_raw = s via vmap over hypotheses using native triangular solves.
        raw_weights, solve_ok = jax.vmap(lambda s: _solve_cholesky_system(factor, s))(
            flat_steer
        )
        quad_form = jnp.real(jnp.sum(jnp.conj(flat_steer) * raw_weights, axis=-1)).astype(
            real_dtype
        )
        tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
        safe_quad = jnp.maximum(quad_form, tiny)

        match self.normalization:
            case "distortionless":
                norm_weights = raw_weights / safe_quad[:, None].astype(complex_dtype)
            case "unit-noise-gain":
                norm_weights = raw_weights / jnp.sqrt(safe_quad)[:, None].astype(
                    complex_dtype
                )
            case _:
                assert_never(self.normalization)

        # Compare adaptive SINR against non-adaptive matched filter (w_mf = s).
        mf_denom = jnp.real(
            jnp.sum(
                jnp.conj(flat_steer) * (flat_steer @ shrunk.shrunk_covariance.T),
                axis=-1,
            )
        ).astype(real_dtype)
        steer_norm2 = jnp.real(
            jnp.sum(jnp.conj(flat_steer) * flat_steer, axis=-1)
        ).astype(real_dtype)
        mf_sinr = (steer_norm2 * steer_norm2) / jnp.maximum(mf_denom, tiny)
        ten = jnp.asarray(10.0, dtype=real_dtype)
        sinr_gain_db = ten * jnp.log10(
            jnp.maximum(quad_form, tiny) / jnp.maximum(mf_sinr, tiny)
        )

        weights = norm_weights.reshape((*batch_shape, dim))
        output: Array | None = None
        if cut_snapshot is not None:
            cut = _as_inexact(cut_snapshot, "cut_snapshot").astype(complex_dtype)
            if cut.shape != (dim,):
                raise ValueError(
                    f"cut_snapshot must have shape ({dim},); got {cut.shape}."
                )
            cut_b = cut.reshape((1,) * len(batch_shape) + (dim,))
            output = jnp.sum(jnp.conj(weights) * cut_b, axis=-1)

        all_ok = (
            shrunk.successful
            & jnp.all(solve_ok)
            & jnp.all(jnp.isfinite(weights))
            & jnp.all(quad_form > jnp.asarray(0.0, dtype=real_dtype))
        )
        return STAPResult(
            weights=weights,
            output=output,
            output_sinr_linear=quad_form.reshape(batch_shape),
            sinr_improvement_db=sinr_gain_db.reshape(batch_shape),
            shrinkage_intensity=shrunk.shrinkage_intensity,
            condition_number=shrunk.condition_number,
            successful=all_ok,
            plan_id=self.plan_id,
        )


__all__ = [
    "MTIClutterPlan",
    "MTIClutterResult",
    "MTIMode",
    "STAPCovarianceMode",
    "STAPNormalization",
    "STAPPlan",
    "STAPResult",
    "space_time_steering_vector",
]
