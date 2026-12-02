#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Polarized antenna patterns, arrays, and Maxwell far-field multiscale bridge.

All complex radiation vectors follow the ``exp(-i omega t)`` convention and the
spherical polarization basis ``(theta_hat, phi_hat)`` matching
:class:`phydrax.solver.MaxwellFarFieldPlan`:

    phi_hat   = normalize(z_hat x r_hat)
    theta_hat = phi_hat x r_hat
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar, positive_finite_float, positive_integer
from ...ein import contract
from ...solver._maxwell_far_field import MaxwellFarFieldResult
from ...typing import (
    checked,
    Complex128,
    ConvertibleToArray,
    Dim,
    Float64,
    parse,
    Size,
)
from ._materials import SPEED_OF_LIGHT_M_S


type AntennaPatternKind = Literal[
    "isotropic",
    "dipole",
    "half-wave-dipole",
    "tr38901",
    "microstrip-patch",
    "gaussian",
    "sinc",
    "cos-power",
    "tabulated",
]

type PolarizationKind = Literal[
    "V",
    "H",
    "VH",
    "cross-45",
    "rhcp",
    "lhcp",
    "custom",
]

_HALF_WAVE_DIPOLE_GAIN_NORM: float = math.sqrt(1.6409223769262583)


class PatternFreqDim(Dim, minimum=1):
    """Frequency samples in a tabulated antenna pattern."""


class PatternThetaDim(Dim, minimum=1):
    """Polar angle grid samples in a tabulated antenna pattern."""


class PatternPhiDim(Dim, minimum=1):
    """Azimuth angle grid samples in a tabulated antenna pattern."""


class PatternSampleDirDim(Dim, minimum=1):
    """Unstructured far-field sample directions bridged from full-wave Maxwell."""


class ArrayElementDim(Dim, minimum=1):
    """Number of radiating elements in an antenna array."""


def _normalize3(vec: Array, /) -> Array:
    norm = jnp.sqrt(
        jnp.maximum(jnp.sum(vec * vec, axis=-1, keepdims=True), jnp.asarray(1.0e-30))
    )
    return vec / norm


def _safe_arctan2(y: Array, x: Array, /) -> Array:
    zero = jnp.asarray(0.0, dtype=y.dtype)
    one = jnp.asarray(1.0, dtype=y.dtype)
    nonzero = (x * x + y * y) > jnp.asarray(1.0e-30, dtype=y.dtype)
    return jnp.where(
        nonzero,
        jnp.arctan2(jnp.where(nonzero, y, zero), jnp.where(nonzero, x, one)),
        zero,
    )


def _safe_arccos(x: Array, /) -> Array:
    one = jnp.asarray(1.0, dtype=x.dtype)
    zero = jnp.asarray(0.0, dtype=x.dtype)
    pi = jnp.asarray(math.pi, dtype=x.dtype)
    clipped = jnp.clip(x, -one, one)
    interior = jnp.abs(clipped) < jnp.asarray(1.0 - 1.0e-12, dtype=x.dtype)
    safe_x = jnp.where(interior, clipped, zero)
    pole_val = jnp.where(clipped >= zero, zero, pi)
    return jnp.where(interior, jnp.arccos(safe_x), pole_val)


def spherical_basis_from_direction(
    directions: ArrayLike, /
) -> tuple[Array, Array, Array, Array]:
    """Compute ``(theta, phi, theta_hat, phi_hat)`` from unit direction vectors.

    Matches :class:`phydrax.solver.MaxwellFarFieldPlan` with reference axis
    ``(0, 0, 1)`` and right-handed triple ``(theta_hat, phi_hat, r_hat)``.
    """
    r_hat = _normalize3(jnp.asarray(directions, dtype=jnp.float64))
    rx = r_hat[..., 0]
    ry = r_hat[..., 1]
    rz = r_hat[..., 2]
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    theta = _safe_arccos(rz)
    phi = _safe_arctan2(ry, rx)

    rho_sq = rx * rx + ry * ry
    non_polar = rho_sq > jnp.asarray(1.0e-24, dtype=jnp.float64)
    safe_rho = jnp.sqrt(jnp.where(non_polar, rho_sq, one))
    phi_hat_reg = jnp.stack((-ry / safe_rho, rx / safe_rho, jnp.zeros_like(rx)), axis=-1)
    phi_hat_pole = jnp.broadcast_to(
        jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64), r_hat.shape
    )
    phi_hat = jnp.where(non_polar[..., None], phi_hat_reg, phi_hat_pole)
    theta_hat = jnp.cross(phi_hat, r_hat)
    pole_sign = jnp.where(rz >= zero, one, -one)
    theta_hat_pole = jnp.stack(
        (pole_sign, jnp.zeros_like(rx), jnp.zeros_like(rx)), axis=-1
    )
    theta_hat = jnp.where(non_polar[..., None], theta_hat, theta_hat_pole)
    return theta, phi, theta_hat, phi_hat


def _bilinear_spherical_eval(
    theta_grid: Array,
    phi_grid: Array,
    values: Array,
    theta: Array,
    phi: Array,
    /,
) -> Array:
    """Bilinearly interpolate ``values`` of shape ``(T, P)`` at ``(theta, phi)``."""
    n_t = theta_grid.shape[0]
    n_p = phi_grid.shape[0]
    t_clamped = jnp.clip(theta, theta_grid[0], theta_grid[-1])
    two_pi = jnp.asarray(2.0 * math.pi, dtype=jnp.float64)
    p_shift = jnp.mod(phi - phi_grid[0], two_pi) + phi_grid[0]
    p_clamped = jnp.clip(p_shift, phi_grid[0], phi_grid[-1])

    if n_t == 1:
        it0 = jnp.zeros(theta.shape, dtype=jnp.int32)
        it1 = it0
        wt = jnp.zeros(theta.shape, dtype=jnp.float64)
    else:
        it1 = jnp.clip(
            jnp.searchsorted(theta_grid, t_clamped, side="right"),
            jnp.int32(1),
            jnp.int32(n_t - 1),
        )
        it0 = it1 - jnp.int32(1)
        dt = jnp.maximum(theta_grid[it1] - theta_grid[it0], jnp.asarray(1.0e-15))
        wt = jnp.clip(
            (t_clamped - theta_grid[it0]) / dt, jnp.asarray(0.0), jnp.asarray(1.0)
        )

    if n_p == 1:
        ip0 = jnp.zeros(phi.shape, dtype=jnp.int32)
        ip1 = ip0
        wp = jnp.zeros(phi.shape, dtype=jnp.float64)
    else:
        ip1 = jnp.clip(
            jnp.searchsorted(phi_grid, p_clamped, side="right"),
            jnp.int32(1),
            jnp.int32(n_p - 1),
        )
        ip0 = ip1 - jnp.int32(1)
        dp = jnp.maximum(phi_grid[ip1] - phi_grid[ip0], jnp.asarray(1.0e-15))
        wp = jnp.clip(
            (p_clamped - phi_grid[ip0]) / dp, jnp.asarray(0.0), jnp.asarray(1.0)
        )

    wt_c = wt.astype(jnp.complex128)
    wp_c = wp.astype(jnp.complex128)
    one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    v00 = values[it0, ip0]
    v01 = values[it0, ip1]
    v10 = values[it1, ip0]
    v11 = values[it1, ip1]
    return (
        (one_c - wt_c) * (one_c - wp_c) * v00
        + (one_c - wt_c) * wp_c * v01
        + wt_c * (one_c - wp_c) * v10
        + wt_c * wp_c * v11
    )


def _frequency_interpolate_table(
    frequencies_hz: Array,
    table: Array,
    frequency_hz: Array,
    /,
) -> Array:
    """Linearly interpolate a frequency-indexed table along axis 0."""
    n_f = frequencies_hz.shape[0]
    if n_f == 1:
        return table[0]
    f_clamped = jnp.clip(frequency_hz, frequencies_hz[0], frequencies_hz[-1])
    i1 = jnp.clip(
        jnp.searchsorted(frequencies_hz, f_clamped, side="right"),
        jnp.int32(1),
        jnp.int32(n_f - 1),
    )
    i0 = i1 - jnp.int32(1)
    df = jnp.maximum(frequencies_hz[i1] - frequencies_hz[i0], jnp.asarray(1.0e-15))
    w = ((f_clamped - frequencies_hz[i0]) / df).astype(jnp.complex128)
    return (jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128) - w) * table[i0] + w * table[i1]


def _validate_increasing_1d(
    value: ConvertibleToArray, name: str, /, *, positive: bool = False
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0 and positive:
        arr = arr[None]
    if arr.ndim != 1 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    if arr.shape[0] > 1 and not np.all(np.diff(arr) > 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return arr


def _validate_direction_cloud(
    sample_directions: ConvertibleToArray | None,
    sample_theta_basis: ConvertibleToArray | None,
    sample_phi_basis: ConvertibleToArray | None,
    sample_field_spectrum: ConvertibleToArray | None,
    n_freq: int,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array | None, object]:
    inputs = (
        sample_directions,
        sample_theta_basis,
        sample_phi_basis,
        sample_field_spectrum,
    )
    has_cloud = any(item is not None for item in inputs)
    if not has_cloud:
        return None, None, None, None, None
    if not all(item is not None for item in inputs):
        raise ValueError("Direction-cloud fields must all be provided together.")
    sd_h = np.asarray(sample_directions, dtype=np.float64)
    st_h = np.asarray(sample_theta_basis, dtype=np.float64)
    sp_h = np.asarray(sample_phi_basis, dtype=np.float64)
    sf_h = np.asarray(sample_field_spectrum, dtype=np.complex128)
    n_dir = sd_h.shape[0]
    if (
        sd_h.shape != (n_dir, 3)
        or st_h.shape != (n_dir, 3)
        or sp_h.shape != (n_dir, 3)
        or sf_h.shape != (n_freq, n_dir, 2)
    ):
        raise ValueError("Direction-cloud arrays have incompatible shapes.")
    return (
        jnp.asarray(sd_h, dtype=jnp.float64),
        jnp.asarray(st_h, dtype=jnp.float64),
        jnp.asarray(sp_h, dtype=jnp.float64),
        jnp.asarray(sf_h, dtype=jnp.complex128),
        array_tree_fingerprint({"dirs": sd_h, "spec": sf_h}),
    )


@final
class TabulatedAntennaPattern(StrictModule, NonTrainableState):
    """Spherical complex ``(E_theta, E_phi)`` tabulated radiation pattern.

    Supports both regular ``(theta, phi)`` bilinear tables and zero-loss
    unstructured direction clouds bridged directly from
    :class:`phydrax.solver.MaxwellFarFieldResult`.
    """

    __strict_contract__ = True

    frequencies_hz: Float64[PatternFreqDim]
    theta_grid: Float64[PatternThetaDim]
    phi_grid: Float64[PatternPhiDim]
    e_theta: Complex128[PatternFreqDim, PatternThetaDim, PatternPhiDim]
    e_phi: Complex128[PatternFreqDim, PatternThetaDim, PatternPhiDim]
    sample_directions: Float64[PatternSampleDirDim, Literal[3]] | None
    sample_theta_basis: Float64[PatternSampleDirDim, Literal[3]] | None
    sample_phi_basis: Float64[PatternSampleDirDim, Literal[3]] | None
    sample_field_spectrum: (
        Complex128[PatternFreqDim, PatternSampleDirDim, Literal[2]] | None
    )
    is_regular_grid: bool = eqx.field(static=True)
    frequency_count: Size[PatternFreqDim] = eqx.field(static=True)
    theta_count: Size[PatternThetaDim] = eqx.field(static=True)
    phi_count: Size[PatternPhiDim] = eqx.field(static=True)
    pattern_id: str = eqx.field(static=True)

    def __init__(
        self,
        theta_grid: ConvertibleToArray,
        phi_grid: ConvertibleToArray,
        e_theta: ConvertibleToArray,
        e_phi: ConvertibleToArray,
        /,
        *,
        frequencies_hz: ConvertibleToArray = (1.0e9,),
        sample_directions: ConvertibleToArray | None = None,
        sample_theta_basis: ConvertibleToArray | None = None,
        sample_phi_basis: ConvertibleToArray | None = None,
        sample_field_spectrum: ConvertibleToArray | None = None,
        is_regular_grid: bool = True,
    ) -> None:
        if not isinstance(is_regular_grid, bool):
            raise TypeError("is_regular_grid must be a bool.")
        freq_h = _validate_increasing_1d(frequencies_hz, "frequencies_hz", positive=True)
        t_h = _validate_increasing_1d(theta_grid, "theta_grid")
        p_h = _validate_increasing_1d(phi_grid, "phi_grid")

        et_h = np.asarray(e_theta, dtype=np.complex128)
        ep_h = np.asarray(e_phi, dtype=np.complex128)
        if et_h.ndim == 2:
            et_h = et_h[None, :, :]
        if ep_h.ndim == 2:
            ep_h = ep_h[None, :, :]
        expected_shape = (freq_h.shape[0], t_h.shape[0], p_h.shape[0])
        if et_h.shape != expected_shape or ep_h.shape != expected_shape:
            raise ValueError(
                f"e_theta and e_phi must have shape {expected_shape}; "
                f"got {et_h.shape} and {ep_h.shape}."
            )
        if not (np.all(np.isfinite(et_h)) and np.all(np.isfinite(ep_h))):
            raise ValueError("e_theta and e_phi must be finite.")

        sd, st, sp, sf, cloud_fp = _validate_direction_cloud(
            sample_directions,
            sample_theta_basis,
            sample_phi_basis,
            sample_field_spectrum,
            freq_h.shape[0],
        )
        self.frequencies_hz = jnp.asarray(freq_h, dtype=jnp.float64)
        self.theta_grid = jnp.asarray(t_h, dtype=jnp.float64)
        self.phi_grid = jnp.asarray(p_h, dtype=jnp.float64)
        self.e_theta = jnp.asarray(et_h, dtype=jnp.complex128)
        self.e_phi = jnp.asarray(ep_h, dtype=jnp.complex128)
        self.sample_directions = sd
        self.sample_theta_basis = st
        self.sample_phi_basis = sp
        self.sample_field_spectrum = sf
        self.is_regular_grid = is_regular_grid
        self.frequency_count = freq_h.shape[0]
        self.theta_count = t_h.shape[0]
        self.phi_count = p_h.shape[0]
        self.pattern_id = canonical_fingerprint(
            {
                "kind": "tabulated-antenna-pattern",
                "is_regular_grid": is_regular_grid,
                "arrays": array_tree_fingerprint(
                    {
                        "freq": freq_h,
                        "theta": t_h,
                        "phi": p_h,
                        "e_theta": et_h,
                        "e_phi": ep_h,
                    }
                ),
                "cloud": cloud_fp,
            }
        )

    def evaluate_direction(
        self, directions: ArrayLike, frequency_hz: ArrayLike, /
    ) -> tuple[Array, Array]:
        """Evaluate ``(E_theta, E_phi)`` on the local spherical basis for ``directions``."""
        r_hat = _normalize3(jnp.asarray(directions, dtype=jnp.float64))
        freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
        theta, phi, theta_hat, phi_hat = spherical_basis_from_direction(r_hat)
        if self.is_regular_grid or self.sample_directions is None:
            et_slice = _frequency_interpolate_table(
                self.frequencies_hz, self.e_theta, freq
            )
            ep_slice = _frequency_interpolate_table(self.frequencies_hz, self.e_phi, freq)
            et = _bilinear_spherical_eval(
                self.theta_grid, self.phi_grid, et_slice, theta, phi
            )
            ep = _bilinear_spherical_eval(
                self.theta_grid, self.phi_grid, ep_slice, theta, phi
            )
            return et, ep

        if (
            self.sample_theta_basis is None
            or self.sample_phi_basis is None
            or self.sample_field_spectrum is None
        ):
            raise RuntimeError(
                "Direction-cloud tabulated pattern is missing sample buffers."
            )
        spec = _frequency_interpolate_table(
            self.frequencies_hz, self.sample_field_spectrum, freq
        )
        # Reconstruct 3D complex far-field vectors at each sample direction and interpolate on S^2.
        sample_vec = spec[:, 0:1] * self.sample_theta_basis.astype(jnp.complex128) + spec[
            :, 1:2
        ] * self.sample_phi_basis.astype(jnp.complex128)
        dots = jnp.clip(
            contract("...c,dc->...d", r_hat, self.sample_directions),
            jnp.asarray(-1.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        dist_sq = jnp.maximum(jnp.asarray(2.0, dtype=jnp.float64) * (1.0 - dots), 0.0)
        exact_mask = dist_sq <= jnp.asarray(1.0e-22, dtype=jnp.float64)
        has_exact = jnp.any(exact_mask, axis=-1, keepdims=True)
        inv_d = jnp.asarray(1.0, dtype=jnp.float64) / jnp.maximum(dist_sq, 1.0e-24)
        raw_w = jnp.where(has_exact, exact_mask.astype(jnp.float64), inv_d)
        weights = raw_w / jnp.maximum(jnp.sum(raw_w, axis=-1, keepdims=True), 1.0e-30)
        interp_vec = contract("...d,dc->...c", weights.astype(jnp.complex128), sample_vec)
        et = jnp.sum(interp_vec * theta_hat.astype(jnp.complex128), axis=-1)
        ep = jnp.sum(interp_vec * phi_hat.astype(jnp.complex128), axis=-1)
        return et, ep


@checked
def antenna_pattern_from_maxwell_far_field(
    result: MaxwellFarFieldResult,
    /,
    *,
    frequency_index: int | None = 0,
) -> TabulatedAntennaPattern:
    """Zero-loss multiscale bridge from ``MaxwellFarFieldResult`` to ``TabulatedAntennaPattern``.

    Preserves the exact ``(theta_hat, phi_hat)`` polarization basis and
    ``exp(-i omega t)`` complex field spectrum ``F(r_hat)`` without resampling loss.
    """
    n_freq = result.angular_frequencies.shape[0]
    if frequency_index is None:
        omegas = np.asarray(result.angular_frequencies, dtype=np.float64)
        spec = np.asarray(result.field_spectrum, dtype=np.complex128)
    else:
        if isinstance(frequency_index, bool) or not isinstance(
            frequency_index, (int, np.integer)
        ):
            raise TypeError("frequency_index must be an integer or None.")
        idx = int(frequency_index)
        if idx < 0 or idx >= n_freq:
            raise ValueError(
                f"frequency_index={idx} out of range for {n_freq} acquired frequencies."
            )
        omegas = np.asarray(result.angular_frequencies[idx : idx + 1], dtype=np.float64)
        spec = np.asarray(result.field_spectrum[idx : idx + 1], dtype=np.complex128)

    freqs_hz = omegas / (2.0 * math.pi)
    dirs = np.asarray(result.directions, dtype=np.float64)
    t_basis = np.asarray(result.theta_basis, dtype=np.float64)
    p_basis = np.asarray(result.phi_basis, dtype=np.float64)
    theta_vals = np.arccos(np.clip(dirs[:, 2], -1.0, 1.0))
    phi_vals = np.arctan2(dirs[:, 1], dirs[:, 0])

    # Detect exact regular (theta, phi) product grids preserving unrounded coordinates.
    rounded_t = np.unique(np.round(theta_vals, decimals=11))
    rounded_p = np.unique(np.round(phi_vals, decimals=11))
    if rounded_t.size * rounded_p.size == dirs.shape[0]:
        exact_t = np.asarray(
            [
                float(np.mean(theta_vals[np.abs(theta_vals - rv) < 1.0e-10]))
                for rv in rounded_t
            ],
            dtype=np.float64,
        )
        exact_p = np.asarray(
            [
                float(np.mean(phi_vals[np.abs(phi_vals - rv) < 1.0e-10]))
                for rv in rounded_p
            ],
            dtype=np.float64,
        )
        et_grid = np.zeros(
            (freqs_hz.size, exact_t.size, exact_p.size), dtype=np.complex128
        )
        ep_grid = np.zeros(
            (freqs_hz.size, exact_t.size, exact_p.size), dtype=np.complex128
        )
        filled = np.zeros((exact_t.size, exact_p.size), dtype=np.bool_)
        for d_i in range(dirs.shape[0]):
            ti = int(np.argmin(np.abs(exact_t - theta_vals[d_i])))
            pi_idx = int(np.argmin(np.abs(exact_p - phi_vals[d_i])))
            et_grid[:, ti, pi_idx] = spec[:, d_i, 0]
            ep_grid[:, ti, pi_idx] = spec[:, d_i, 1]
            filled[ti, pi_idx] = True
        if bool(np.all(filled)):
            return TabulatedAntennaPattern(
                exact_t,
                exact_p,
                et_grid,
                ep_grid,
                frequencies_hz=freqs_hz,
                sample_directions=dirs,
                sample_theta_basis=t_basis,
                sample_phi_basis=p_basis,
                sample_field_spectrum=spec,
                is_regular_grid=True,
            )

    dummy_t = np.asarray([float(np.mean(theta_vals))], dtype=np.float64)
    dummy_p = np.asarray([float(np.mean(phi_vals))], dtype=np.float64)
    mean_et = np.mean(spec[:, :, 0], axis=1)[:, None, None]
    mean_ep = np.mean(spec[:, :, 1], axis=1)[:, None, None]
    return TabulatedAntennaPattern(
        dummy_t,
        dummy_p,
        mean_et,
        mean_ep,
        frequencies_hz=freqs_hz,
        sample_directions=dirs,
        sample_theta_basis=t_basis,
        sample_phi_basis=p_basis,
        sample_field_spectrum=spec,
        is_regular_grid=False,
    )


def _polarization_jones(
    polarization: PolarizationKind,
    slant_angle_rad: Array,
    custom_jones: Array,
    /,
) -> tuple[Array, Array]:
    """Return unit-norm ``(c_theta, c_phi)`` polarization weights in ``exp(-i omega t)``."""
    zero_c = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
    one_c = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
    inv_s2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=jnp.complex128)
    match polarization:
        case "V":
            return one_c, zero_c
        case "H":
            return zero_c, one_c
        case "VH" | "cross-45":
            c = jnp.cos(slant_angle_rad).astype(jnp.complex128)
            s = jnp.sin(slant_angle_rad).astype(jnp.complex128)
            return c, s
        case "rhcp":
            return inv_s2, jnp.asarray(1.0j, dtype=jnp.complex128) * inv_s2
        case "lhcp":
            return inv_s2, jnp.asarray(-1.0j, dtype=jnp.complex128) * inv_s2
        case "custom":
            return custom_jones[0], custom_jones[1]
        case _ as unreachable:
            assert_never(unreachable)


def _scalar_analytical_pattern(
    kind: AntennaPatternKind,
    r_hat: Array,
    theta: Array,
    phi: Array,
    max_gain_dbi: float,
    beamwidth_h_rad: float,
    beamwidth_v_rad: float,
    cos_power: float,
    /,
) -> Array:
    """Evaluate real scalar field magnitude pattern ``F(theta, phi)``."""
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    half_pi = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    match kind:
        case "isotropic":
            return jnp.ones(theta.shape, dtype=jnp.float64)
        case "dipole":
            return jnp.asarray(math.sqrt(1.5), dtype=jnp.float64) * jnp.sin(theta)
        case "half-wave-dipole":
            sin_t = jnp.sin(theta)
            safe_sin = jnp.where(sin_t > jnp.asarray(1.0e-12), sin_t, one)
            num = jnp.cos(half_pi * jnp.cos(theta))
            val = jnp.where(sin_t > jnp.asarray(1.0e-12), num / safe_sin, zero)
            return jnp.asarray(_HALF_WAVE_DIPOLE_GAIN_NORM, dtype=jnp.float64) * val
        case "tr38901":
            # 3GPP TR 38.901 Table 7.3-1 directional element pattern (boresight +x).
            a_v = -jnp.minimum(
                jnp.asarray(12.0, dtype=jnp.float64)
                * ((theta - half_pi) / jnp.asarray(beamwidth_v_rad, dtype=jnp.float64))
                ** 2,
                jnp.asarray(30.0, dtype=jnp.float64),
            )
            a_h = -jnp.minimum(
                jnp.asarray(12.0, dtype=jnp.float64)
                * (phi / jnp.asarray(beamwidth_h_rad, dtype=jnp.float64)) ** 2,
                jnp.asarray(30.0, dtype=jnp.float64),
            )
            a_db = jnp.asarray(max_gain_dbi, dtype=jnp.float64) - jnp.minimum(
                -(a_v + a_h), jnp.asarray(30.0, dtype=jnp.float64)
            )
            return jnp.power(
                jnp.asarray(10.0, dtype=jnp.float64), a_db / jnp.asarray(20.0)
            )
        case "microstrip-patch":
            cos_bore = jnp.maximum(r_hat[..., 0], zero)
            e_plane = jnp.cos(half_pi * r_hat[..., 2])
            h_plane = jnp.sinc(jnp.asarray(0.5, dtype=jnp.float64) * r_hat[..., 1])
            return jnp.asarray(2.0, dtype=jnp.float64) * cos_bore * e_plane * h_plane
        case "gaussian":
            psi = jnp.arccos(jnp.clip(r_hat[..., 0], -one, one))
            half_bw = jnp.asarray(0.5 * beamwidth_h_rad, dtype=jnp.float64)
            return jnp.exp(
                -jnp.asarray(math.log(2.0), dtype=jnp.float64) * (psi / half_bw) ** 2
            )
        case "sinc":
            th_h = phi / jnp.asarray(beamwidth_h_rad, dtype=jnp.float64)
            th_v = (theta - half_pi) / jnp.asarray(beamwidth_v_rad, dtype=jnp.float64)
            front = (r_hat[..., 0] > zero).astype(jnp.float64)
            return front * jnp.sinc(th_h) * jnp.sinc(th_v)
        case "cos-power":
            cos_bore = jnp.maximum(r_hat[..., 0], zero)
            norm = math.sqrt(2.0 * (2.0 * cos_power + 1.0))
            pos = cos_bore > zero
            safe_c = jnp.where(pos, cos_bore, one)
            return jnp.asarray(norm, dtype=jnp.float64) * jnp.where(
                pos, safe_c ** jnp.asarray(cos_power, dtype=jnp.float64), zero
            )
        case "tabulated":
            raise ValueError(
                "Tabulated patterns are evaluated through TabulatedAntennaPattern."
            )
        case _ as unreachable:
            assert_never(unreachable)


@final
class AntennaPattern(StrictModule, NonTrainableState):
    """Single-element polarized radiation pattern (analytical or tabulated)."""

    __strict_contract__ = True

    kind: AntennaPatternKind = eqx.field(static=True)
    polarization: PolarizationKind = eqx.field(static=True)
    slant_angle_rad: float = eqx.field(static=True)
    max_gain_dbi: float = eqx.field(static=True)
    beamwidth_h_rad: float = eqx.field(static=True)
    beamwidth_v_rad: float = eqx.field(static=True)
    cos_power: float = eqx.field(static=True)
    custom_jones: Complex128[Literal[2]]
    tabulated: TabulatedAntennaPattern | None
    pattern_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        kind: AntennaPatternKind = "isotropic",
        *,
        polarization: PolarizationKind = "V",
        slant_angle_rad: float = 0.25 * math.pi,
        max_gain_dbi: float = 8.0,
        beamwidth_h_rad: float = math.radians(65.0),
        beamwidth_v_rad: float = math.radians(65.0),
        cos_power: float = 1.0,
        custom_jones: ConvertibleToArray = (1.0 + 0.0j, 0.0 + 0.0j),
        tabulated: TabulatedAntennaPattern | None = None,
    ) -> None:
        kind_ = parse(kind, AntennaPatternKind, "kind")
        pol_ = parse(polarization, PolarizationKind, "polarization")
        slant = finite_real_scalar(slant_angle_rad, "slant_angle_rad")
        gain = finite_real_scalar(max_gain_dbi, "max_gain_dbi")
        bwh = positive_finite_float(beamwidth_h_rad, "beamwidth_h_rad")
        bwv = positive_finite_float(beamwidth_v_rad, "beamwidth_v_rad")
        cpow = positive_finite_float(cos_power, "cos_power")
        cj_h = np.asarray(custom_jones, dtype=np.complex128)
        if cj_h.shape != (2,) or not np.all(np.isfinite(cj_h)):
            raise ValueError("custom_jones must be a finite complex length-2 vector.")
        cj_norm = float(np.linalg.norm(cj_h))
        if cj_norm <= 0.0:
            raise ValueError("custom_jones must have positive norm.")
        cj_h = cj_h / cj_norm
        if kind_ == "tabulated" and tabulated is None:
            raise ValueError("kind='tabulated' requires a TabulatedAntennaPattern.")
        if kind_ != "tabulated" and tabulated is not None:
            raise ValueError("tabulated may only be supplied when kind='tabulated'.")
        self.kind = kind_
        self.polarization = pol_
        self.slant_angle_rad = slant
        self.max_gain_dbi = gain
        self.beamwidth_h_rad = bwh
        self.beamwidth_v_rad = bwv
        self.cos_power = cpow
        self.custom_jones = jnp.asarray(cj_h, dtype=jnp.complex128)
        self.tabulated = tabulated
        self.pattern_id = canonical_fingerprint(
            {
                "kind": "antenna-pattern",
                "pattern_kind": kind_,
                "polarization": pol_,
                "slant_angle_rad": slant,
                "max_gain_dbi": gain,
                "beamwidth_h_rad": bwh,
                "beamwidth_v_rad": bwv,
                "cos_power": cpow,
                "custom_jones": array_tree_fingerprint(cj_h),
                "tabulated_id": None if tabulated is None else tabulated.pattern_id,
            }
        )

    def evaluate_spherical(
        self,
        directions_local: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        slant_angle_rad: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Evaluate local spherical components ``(E_theta, E_phi)`` for ``directions_local``."""
        r_hat = _normalize3(jnp.asarray(directions_local, dtype=jnp.float64))
        if self.kind == "tabulated":
            if self.tabulated is None:
                raise RuntimeError("Tabulated AntennaPattern is missing tabulated data.")
            return self.tabulated.evaluate_direction(r_hat, frequency_hz)
        theta, phi, _, _ = spherical_basis_from_direction(r_hat)
        amp = _scalar_analytical_pattern(
            self.kind,
            r_hat,
            theta,
            phi,
            self.max_gain_dbi,
            self.beamwidth_h_rad,
            self.beamwidth_v_rad,
            self.cos_power,
        ).astype(jnp.complex128)
        slant = (
            jnp.asarray(self.slant_angle_rad, dtype=jnp.float64)
            if slant_angle_rad is None
            else jnp.asarray(slant_angle_rad, dtype=jnp.float64)
        )
        c_theta, c_phi = _polarization_jones(self.polarization, slant, self.custom_jones)
        return amp * c_theta, amp * c_phi

    def evaluate_vector(
        self,
        directions_local: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        slant_angle_rad: ArrayLike | None = None,
    ) -> Array:
        """Evaluate 3D complex radiation vector ``E_theta * theta_hat + E_phi * phi_hat``."""
        r_hat = _normalize3(jnp.asarray(directions_local, dtype=jnp.float64))
        _, _, theta_hat, phi_hat = spherical_basis_from_direction(r_hat)
        e_theta, e_phi = self.evaluate_spherical(
            r_hat, frequency_hz, slant_angle_rad=slant_angle_rad
        )
        return e_theta[..., None] * theta_hat.astype(jnp.complex128) + e_phi[
            ..., None
        ] * phi_hat.astype(jnp.complex128)


def _validate_mutual_coupling(
    mutual_coupling: ArrayLike | None, n_elem: int, /
) -> Array | None:
    if mutual_coupling is None:
        return None
    mc = np.asarray(mutual_coupling, dtype=np.complex128)
    if mc.shape != (n_elem, n_elem) or not np.all(np.isfinite(mc)):
        raise ValueError(
            f"mutual_coupling must be finite with shape ({n_elem}, {n_elem})."
        )
    return jnp.asarray(mc, dtype=jnp.complex128)


class AntennaArray(StrictModule, NonTrainableState):
    """Abstract polarized antenna array supporting element-wise and synthetic modes."""

    __strict_abstract__ = True

    element_positions: eqx.AbstractVar[Float64[ArrayElementDim, Literal[3]]]
    element_orientations: eqx.AbstractVar[
        Float64[ArrayElementDim, Literal[3], Literal[3]]
    ]
    element_slant_angles: eqx.AbstractVar[Float64[ArrayElementDim]]
    pattern: eqx.AbstractVar[AntennaPattern]
    mutual_coupling: eqx.AbstractVar[Complex128[ArrayElementDim, ArrayElementDim] | None]
    synthetic_array: eqx.AbstractVar[bool]
    num_elements: eqx.AbstractVar[Size[ArrayElementDim]]
    array_id: eqx.AbstractVar[str]

    @abstractmethod
    def describe_geometry(self) -> str:
        raise NotImplementedError

    def steering_vector(
        self,
        directions_local: ArrayLike,
        frequency_hz: ArrayLike,
        /,
        *,
        apply_mutual_coupling: bool = True,
    ) -> Array:
        """Plane-wave steering vector ``exp(-i k u_hat . p_m)`` in ``exp(-i omega t)``."""
        if not isinstance(apply_mutual_coupling, bool):
            raise TypeError("apply_mutual_coupling must be a bool.")
        u_hat = _normalize3(jnp.asarray(directions_local, dtype=jnp.float64))
        freq = jnp.asarray(frequency_hz, dtype=jnp.float64)
        k = jnp.asarray(2.0 * math.pi / SPEED_OF_LIGHT_M_S, dtype=jnp.float64) * freq
        proj = contract("...c,mc->...m", u_hat, self.element_positions)
        if k.ndim == 0:
            k_bc = jnp.reshape(k, (1,) * proj.ndim)
        else:
            pad = proj.ndim - 1 - k.ndim
            k_bc = jnp.reshape(k, ((1,) * max(pad, 0)) + k.shape + (1,))
        phase = -k_bc * proj
        sv = jax.lax.complex(jnp.cos(phase), jnp.sin(phase))
        if apply_mutual_coupling and self.mutual_coupling is not None:
            sv = contract("mn,...n->...m", self.mutual_coupling, sv)
        return sv

    def evaluate_element_vectors(
        self,
        directions_local: ArrayLike,
        frequency_hz: ArrayLike,
        /,
    ) -> Array:
        """Evaluate 3D complex pattern vectors per element in the array's local frame."""
        u_hat = _normalize3(jnp.asarray(directions_local, dtype=jnp.float64))
        # Rotate ray direction into each element's local frame: u_elem = R_m^T u_local.
        u_elem = contract("mji,...j->...mi", self.element_orientations, u_hat)
        e_elem = self.pattern.evaluate_vector(
            u_elem, frequency_hz, slant_angle_rad=self.element_slant_angles
        )
        # Rotate element radiation vector back to array local frame: e_arr = R_m e_elem.
        e_arr = contract(
            "mij,...mj->...mi",
            self.element_orientations.astype(jnp.complex128),
            e_elem,
        )
        if self.mutual_coupling is not None:
            e_arr = contract("mn,...nc->...mc", self.mutual_coupling, e_arr)
        return e_arr


@final
class PlanarAntennaArray(AntennaArray):
    """Uniform planar array in the local ``y-z`` plane (boresight along ``+x``)."""

    __strict_contract__ = True

    element_positions: Float64[ArrayElementDim, Literal[3]]
    element_orientations: Float64[ArrayElementDim, Literal[3], Literal[3]]
    element_slant_angles: Float64[ArrayElementDim]
    pattern: AntennaPattern
    mutual_coupling: Complex128[ArrayElementDim, ArrayElementDim] | None
    synthetic_array: bool = eqx.field(static=True)
    num_rows: int = eqx.field(static=True)
    num_cols: int = eqx.field(static=True)
    row_spacing_m: float = eqx.field(static=True)
    col_spacing_m: float = eqx.field(static=True)
    dual_polarization: bool = eqx.field(static=True)
    num_elements: Size[ArrayElementDim] = eqx.field(static=True)
    array_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        num_rows: int = 1,
        num_cols: int = 1,
        row_spacing_m: float = 0.05,
        col_spacing_m: float = 0.05,
        pattern: AntennaPattern = AntennaPattern(),
        dual_polarization: bool | None = None,
        mutual_coupling: ArrayLike | None = None,
        synthetic_array: bool = False,
    ) -> None:
        nr = positive_integer(num_rows, "num_rows")
        nc = positive_integer(num_cols, "num_cols")
        rs = positive_finite_float(row_spacing_m, "row_spacing_m")
        cs = positive_finite_float(col_spacing_m, "col_spacing_m")
        if not isinstance(synthetic_array, bool):
            raise TypeError("synthetic_array must be a bool.")
        if dual_polarization is None:
            dual_pol = pattern.polarization in ("VH", "cross-45")
        else:
            if not isinstance(dual_polarization, bool):
                raise TypeError("dual_polarization must be a bool or None.")
            dual_pol = dual_polarization

        ys = (np.arange(nc, dtype=np.float64) - 0.5 * (nc - 1)) * cs
        zs = (np.arange(nr, dtype=np.float64) - 0.5 * (nr - 1)) * rs
        positions: list[tuple[float, float, float]] = []
        slants: list[float] = []
        base_slant = 0.0 if pattern.polarization == "VH" else pattern.slant_angle_rad
        for z_val in zs:
            for y_val in ys:
                if dual_pol:
                    positions.append((0.0, float(y_val), float(z_val)))
                    positions.append((0.0, float(y_val), float(z_val)))
                    slants.append(base_slant)
                    slants.append(base_slant - 0.5 * math.pi)
                else:
                    positions.append((0.0, float(y_val), float(z_val)))
                    slants.append(base_slant)

        pos_arr = np.asarray(positions, dtype=np.float64)
        n_elem = pos_arr.shape[0]
        ori_arr = np.broadcast_to(np.eye(3, dtype=np.float64), (n_elem, 3, 3)).copy()
        slant_arr = np.asarray(slants, dtype=np.float64)
        mc = _validate_mutual_coupling(mutual_coupling, n_elem)

        self.element_positions = jnp.asarray(pos_arr, dtype=jnp.float64)
        self.element_orientations = jnp.asarray(ori_arr, dtype=jnp.float64)
        self.element_slant_angles = jnp.asarray(slant_arr, dtype=jnp.float64)
        self.pattern = pattern
        self.mutual_coupling = mc
        self.synthetic_array = synthetic_array
        self.num_rows = nr
        self.num_cols = nc
        self.row_spacing_m = rs
        self.col_spacing_m = cs
        self.dual_polarization = dual_pol
        self.num_elements = n_elem
        self.array_id = canonical_fingerprint(
            {
                "kind": "planar-antenna-array",
                "num_rows": nr,
                "num_cols": nc,
                "row_spacing_m": rs,
                "col_spacing_m": cs,
                "dual_polarization": dual_pol,
                "synthetic_array": synthetic_array,
                "pattern_id": pattern.pattern_id,
                "has_mc": mc is not None,
            }
        )

    def describe_geometry(self) -> str:
        return (
            f"planar({self.num_rows}x{self.num_cols}, dual_pol={self.dual_polarization})"
        )


@final
class ArbitraryAntennaArray(AntennaArray):
    """Arbitrary 3D antenna array with per-element local positions and orientations."""

    __strict_contract__ = True

    element_positions: Float64[ArrayElementDim, Literal[3]]
    element_orientations: Float64[ArrayElementDim, Literal[3], Literal[3]]
    element_slant_angles: Float64[ArrayElementDim]
    pattern: AntennaPattern
    mutual_coupling: Complex128[ArrayElementDim, ArrayElementDim] | None
    synthetic_array: bool = eqx.field(static=True)
    num_elements: Size[ArrayElementDim] = eqx.field(static=True)
    array_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        element_positions: ArrayLike,
        *,
        pattern: AntennaPattern = AntennaPattern(),
        element_orientations: ArrayLike | None = None,
        element_slant_angles: ArrayLike | None = None,
        mutual_coupling: ArrayLike | None = None,
        synthetic_array: bool = False,
    ) -> None:
        if not isinstance(synthetic_array, bool):
            raise TypeError("synthetic_array must be a bool.")
        pos = np.asarray(element_positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
            raise ValueError("element_positions must have shape (num_elements >= 1, 3).")
        if not np.all(np.isfinite(pos)):
            raise ValueError("element_positions must be finite.")
        n_elem = pos.shape[0]
        if element_orientations is None:
            ori = np.broadcast_to(np.eye(3, dtype=np.float64), (n_elem, 3, 3)).copy()
        else:
            ori = np.asarray(element_orientations, dtype=np.float64)
            if ori.shape != (n_elem, 3, 3) or not np.all(np.isfinite(ori)):
                raise ValueError(
                    f"element_orientations must be finite with shape ({n_elem}, 3, 3)."
                )
        if element_slant_angles is None:
            slants = np.full((n_elem,), pattern.slant_angle_rad, dtype=np.float64)
        else:
            slants = np.asarray(element_slant_angles, dtype=np.float64)
            if slants.shape != (n_elem,) or not np.all(np.isfinite(slants)):
                raise ValueError(
                    f"element_slant_angles must be finite with shape ({n_elem},)."
                )
        mc = _validate_mutual_coupling(mutual_coupling, n_elem)
        self.element_positions = jnp.asarray(pos, dtype=jnp.float64)
        self.element_orientations = jnp.asarray(ori, dtype=jnp.float64)
        self.element_slant_angles = jnp.asarray(slants, dtype=jnp.float64)
        self.pattern = pattern
        self.mutual_coupling = mc
        self.synthetic_array = synthetic_array
        self.num_elements = n_elem
        self.array_id = canonical_fingerprint(
            {
                "kind": "arbitrary-antenna-array",
                "positions": array_tree_fingerprint(pos),
                "orientations": array_tree_fingerprint(ori),
                "slants": array_tree_fingerprint(slants),
                "pattern_id": pattern.pattern_id,
                "synthetic_array": synthetic_array,
            }
        )

    def describe_geometry(self) -> str:
        return f"arbitrary({self.num_elements})"


@final
class VirtualMIMOArray(AntennaArray):
    """Virtual MIMO radar aperture formed by pairwise TX + RX element phase centers."""

    __strict_contract__ = True

    element_positions: Float64[ArrayElementDim, Literal[3]]
    element_orientations: Float64[ArrayElementDim, Literal[3], Literal[3]]
    element_slant_angles: Float64[ArrayElementDim]
    pattern: AntennaPattern
    mutual_coupling: Complex128[ArrayElementDim, ArrayElementDim] | None
    synthetic_array: bool = eqx.field(static=True)
    tx_element_count: int = eqx.field(static=True)
    rx_element_count: int = eqx.field(static=True)
    num_elements: Size[ArrayElementDim] = eqx.field(static=True)
    array_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        tx_array: AntennaArray,
        rx_array: AntennaArray,
        /,
        *,
        pattern: AntennaPattern | None = None,
    ) -> None:
        tx_pos = np.asarray(tx_array.element_positions, dtype=np.float64)
        rx_pos = np.asarray(rx_array.element_positions, dtype=np.float64)
        virt = (tx_pos[:, None, :] + rx_pos[None, :, :]).reshape((-1, 3))
        n_elem = virt.shape[0]
        pat = tx_array.pattern if pattern is None else pattern
        ori = np.broadcast_to(np.eye(3, dtype=np.float64), (n_elem, 3, 3)).copy()
        slants = np.full((n_elem,), pat.slant_angle_rad, dtype=np.float64)
        self.element_positions = jnp.asarray(virt, dtype=jnp.float64)
        self.element_orientations = jnp.asarray(ori, dtype=jnp.float64)
        self.element_slant_angles = jnp.asarray(slants, dtype=jnp.float64)
        self.pattern = pat
        self.mutual_coupling = None
        self.synthetic_array = True
        self.tx_element_count = tx_array.num_elements
        self.rx_element_count = rx_array.num_elements
        self.num_elements = n_elem
        self.array_id = canonical_fingerprint(
            {
                "kind": "virtual-mimo-array",
                "tx_array_id": tx_array.array_id,
                "rx_array_id": rx_array.array_id,
                "pattern_id": pat.pattern_id,
            }
        )

    def describe_geometry(self) -> str:
        return f"virtual-mimo({self.tx_element_count}x{self.rx_element_count})"


__all__ = [
    "AntennaArray",
    "AntennaPattern",
    "AntennaPatternKind",
    "ArbitraryAntennaArray",
    "ArrayElementDim",
    "PatternFreqDim",
    "PatternPhiDim",
    "PatternSampleDirDim",
    "PatternThetaDim",
    "PlanarAntennaArray",
    "PolarizationKind",
    "TabulatedAntennaPattern",
    "VirtualMIMOArray",
    "antenna_pattern_from_maxwell_far_field",
    "spherical_basis_from_direction",
]
