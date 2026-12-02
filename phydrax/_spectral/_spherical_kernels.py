#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native JAX and host-NumPy spherical harmonic and Wigner-D transforms.

Sampling, quadrature, and transform kernels are adapted from S2FFT 1.5.0
(https://github.com/astro-informatics/s2fft/tree/v1.5.0), especially the
Fourier–Risbo kernel construction. See LICENSES/S2FFT-MIT.txt and
Price & McEwen (2024), https://doi.org/10.1016/j.jcp.2024.113109.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, assert_never, Literal, TypeAlias

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from jax import Array, lax
from jax.core import ShapedArray
from jax.extend import core as jax_core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike, DTypeLike
from numpy.typing import NDArray
from scipy.special import gammaln, roots_legendre

import phydrax.ein as ein

from ..typing import parse


SphericalSampling: TypeAlias = Literal["mw", "mwss", "dh", "gl"]

MAX_RECURSIVE_SPIN = 6


# ---------------------------------------------------------------------------
# Dtype & sign helpers
# ---------------------------------------------------------------------------


def _real_dtype(dtype: DTypeLike, /) -> np.dtype[Any]:
    resolved = jnp.dtype(dtype)
    if resolved in (jnp.dtype(jnp.float32), jnp.dtype(jnp.complex64)):
        return jnp.dtype(jnp.float32)
    return jnp.dtype(jnp.float64)


def _complex_dtype(dtype: DTypeLike, /) -> np.dtype[Any]:
    resolved = jnp.dtype(dtype)
    if resolved in (jnp.dtype(jnp.float32), jnp.dtype(jnp.complex64)):
        return jnp.dtype(jnp.complex64)
    return jnp.dtype(jnp.complex128)


def _parity_sign_jax(value: Array, dtype: DTypeLike, /) -> Array:
    one = jnp.asarray(1.0, dtype=dtype)
    return jnp.where((value & 1) == 0, one, -one)


def _contract_real_kernel(
    subscripts: str,
    kernel: Array,
    values: Array,
    /,
) -> Array:
    real_dt = _real_dtype(values.dtype)
    k = kernel.astype(real_dt)
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        re = ein.contract(subscripts, k, jnp.real(values), backend="jax")
        im = ein.contract(subscripts, k, jnp.imag(values), backend="jax")
        return lax.complex(re, im)
    return ein.contract(subscripts, k, values.astype(real_dt), backend="jax")


# ---------------------------------------------------------------------------
# Sampling grid geometry (MW, MWSS, DH, GL)
# ---------------------------------------------------------------------------


def _parse_sampling(sampling: str, /) -> SphericalSampling:
    return parse(str(sampling).lower(), SphericalSampling, "sampling")


def ntheta(bandlimit: int, sampling: SphericalSampling = "mw") -> int:
    """Number of polar (theta) samples for the given bandlimit and sampling scheme."""
    scheme = _parse_sampling(sampling)
    match scheme:
        case "mw" | "gl":
            return bandlimit
        case "mwss":
            return bandlimit + 1
        case "dh":
            return 2 * bandlimit
        case _:
            assert_never(scheme)


def nphi_equiang(bandlimit: int, sampling: SphericalSampling = "mw") -> int:
    """Number of azimuthal (phi) samples for an equiangular sampling scheme."""
    scheme = _parse_sampling(sampling)
    match scheme:
        case "mw" | "dh" | "gl":
            return 2 * bandlimit - 1
        case "mwss":
            return 2 * bandlimit
        case _:
            assert_never(scheme)


def thetas(bandlimit: int, sampling: SphericalSampling = "mw") -> np.ndarray:
    """Polar sample nodes in ``[0, pi]`` in ascending order."""
    scheme = _parse_sampling(sampling)
    match scheme:
        case "mw":
            t = np.arange(bandlimit, dtype=np.float64)
            return (2.0 * t + 1.0) * np.pi / (2 * bandlimit - 1)
        case "mwss":
            t = np.arange(bandlimit + 1, dtype=np.float64)
            return t * np.pi / bandlimit
        case "dh":
            t = np.arange(2 * bandlimit, dtype=np.float64)
            return (2.0 * t + 1.0) * np.pi / (4 * bandlimit)
        case "gl":
            nodes, _ = roots_legendre(bandlimit)
            return np.arccos(nodes[::-1])
        case _:
            assert_never(scheme)


def phis_equiang(bandlimit: int, sampling: SphericalSampling = "mw") -> np.ndarray:
    """Azimuthal sample nodes in ``[0, 2*pi)``."""
    count = nphi_equiang(bandlimit, sampling)
    return 2.0 * np.pi * np.arange(count, dtype=np.float64) / count


def f_shape(bandlimit: int, sampling: SphericalSampling = "mw") -> tuple[int, int]:
    """Spatial sample array shape ``(n_theta, n_phi)`` on S^2."""
    return ntheta(bandlimit, sampling), nphi_equiang(bandlimit, sampling)


def flm_shape(bandlimit: int) -> tuple[int, int]:
    """Spherical harmonic coefficient shape ``(bandlimit, 2 * bandlimit - 1)``."""
    return bandlimit, 2 * bandlimit - 1


def so3_f_shape(
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
) -> tuple[int, int, int]:
    """Spatial sample array shape ``(n_gamma, n_beta, n_alpha)`` on SO(3)."""
    return (
        2 * directional_bandlimit - 1,
        ntheta(bandlimit, sampling),
        nphi_equiang(bandlimit, sampling),
    )


def flmn_shape(bandlimit: int, directional_bandlimit: int) -> tuple[int, int, int]:
    """Wigner coefficient shape ``(2 * N - 1, L, 2 * L - 1)``."""
    return 2 * directional_bandlimit - 1, bandlimit, 2 * bandlimit - 1


# ---------------------------------------------------------------------------
# Quadrature weights (host NumPy)
# ---------------------------------------------------------------------------


def _mw_fourier_weights(orders: np.ndarray, /) -> np.ndarray:
    """Exact Fourier weights ``int_0^pi sin(theta) exp(i * m' * theta) dtheta``."""
    weights = np.zeros(orders.shape, dtype=np.complex128)
    even = (orders & 1) == 0
    even_orders = orders[even].astype(np.float64)
    weights[even] = 2.0 / (1.0 - even_orders * even_orders)
    weights[orders == 1] = 0.5j * np.pi
    weights[orders == -1] = -0.5j * np.pi
    return weights


def _quad_weights_mw_theta(bandlimit: int, spin: int = 0) -> np.ndarray:
    orders = np.arange(-(bandlimit - 1), bandlimit, dtype=np.int64)
    w = _mw_fourier_weights(orders)
    w *= np.exp(-1j * orders * np.pi / (2 * bandlimit - 1))
    wr = np.real(np.fft.fft(np.fft.ifftshift(w), norm="backward")) / (2 * bandlimit - 1)
    q = wr[:bandlimit].copy()
    if bandlimit > 1:
        parity = -1.0 if (spin & 1) else 1.0
        q[: bandlimit - 1] += parity * wr[-1 : bandlimit - 1 : -1]
    return q


def _quad_weights_mwss_theta(bandlimit: int, spin: int = 0) -> np.ndarray:
    orders = np.arange(-(bandlimit - 1), bandlimit, dtype=np.int64)
    w = np.zeros(2 * bandlimit, dtype=np.complex128)
    w[1:] = _mw_fourier_weights(orders)
    wr = np.real(np.fft.fft(np.fft.ifftshift(w), norm="backward")) / (2 * bandlimit)
    q = wr[: bandlimit + 1].copy()
    if bandlimit > 1:
        parity = -1.0 if (spin & 1) else 1.0
        q[1:bandlimit] += parity * wr[-1:bandlimit:-1]
    return q


def _quad_weights_dh_theta(bandlimit: int) -> np.ndarray:
    theta = thetas(bandlimit, "dh")
    odd = (2 * np.arange(bandlimit, dtype=np.int64) + 1).astype(np.float64)
    series = np.sum(np.sin(theta[:, None] * odd[None, :]) / odd[None, :], axis=-1)
    return (2.0 / bandlimit) * np.sin(theta) * series


def quad_weights(
    bandlimit: int,
    sampling: SphericalSampling = "mw",
    spin: int = 0,
) -> np.ndarray:
    """Pixel quadrature weights per polar ring (including azimuthal factor ``2*pi/n_phi``)."""
    scheme = _parse_sampling(sampling)
    match scheme:
        case "mw":
            return _quad_weights_mw_theta(bandlimit, spin) * (
                2.0 * np.pi / (2 * bandlimit - 1)
            )
        case "mwss":
            return _quad_weights_mwss_theta(bandlimit, spin) * (
                2.0 * np.pi / (2 * bandlimit)
            )
        case "dh":
            return _quad_weights_dh_theta(bandlimit) * (2.0 * np.pi / (2 * bandlimit - 1))
        case "gl":
            _, gl_weights = roots_legendre(bandlimit)
            return gl_weights[::-1] * (2.0 * np.pi / (2 * bandlimit - 1))
        case _:
            assert_never(scheme)


def quad_weights_transform(
    bandlimit: int,
    sampling: SphericalSampling = "mwss",
) -> np.ndarray:
    """Quadrature weights folded into forward spherical/Wigner transforms.

    For MW and MWSS, forward transforms resample onto MWSS at polar bandlimit
    ``2 * bandlimit`` while retaining ``2 * bandlimit`` azimuthal samples.
    """
    scheme = _parse_sampling(sampling)
    match scheme:
        case "mw" | "mwss":
            return _quad_weights_mwss_theta(2 * bandlimit, spin=0) * (
                2.0 * np.pi / (2 * bandlimit)
            )
        case "dh":
            return quad_weights(bandlimit, "dh", spin=0)
        case "gl":
            return quad_weights(bandlimit, "gl", spin=0)
        case _:
            assert_never(scheme)


# ---------------------------------------------------------------------------
# MW / MWSS periodic extension and resampling (JAX)
# ---------------------------------------------------------------------------


def _periodic_extension_mw(f: Array, bandlimit: int, spin: int | Array) -> Array:
    """Extend a batched MW field ``(B, L, 2L-1)`` from ``[0, pi]`` to ``[0, 2*pi)``."""
    c_dtype = _complex_dtype(f.dtype)
    r_dtype = _real_dtype(f.dtype)
    if bandlimit == 1:
        return f.astype(c_dtype)
    nphi = 2 * bandlimit - 1
    f_phi = jnp.fft.fftshift(
        jnp.fft.fft(f.astype(c_dtype), axis=-1, norm="backward"),
        axes=-1,
    )
    orders = jnp.arange(-(bandlimit - 1), bandlimit, dtype=jnp.int32)
    m_parity = _parity_sign_jax(orders, r_dtype)
    spin_arr = jnp.asarray(spin, dtype=jnp.int32)
    spin_parity = _parity_sign_jax(spin_arr, r_dtype)
    reflected = jnp.flip(f_phi[:, : bandlimit - 1, :], axis=-2) * m_parity[None, None, :]
    if spin_parity.ndim == 0:
        reflected = reflected * spin_parity
    else:
        reflected = reflected * spin_parity[:, None, None]
    f_ext_phi = jnp.concatenate((f_phi, reflected), axis=-2)
    return (
        jnp.conj(
            jnp.fft.fft(
                jnp.fft.ifftshift(jnp.conj(f_ext_phi), axes=-1),
                axis=-1,
                norm="backward",
            )
        )
        / nphi
    )


def mw_to_mwss(f_mw: Array, bandlimit: int, spin: int | Array = 0) -> Array:
    """Resample an MW field ``([B,] L, 2L-1)`` onto the MWSS grid ``([B,] L+1, 2L)``."""
    was_2d = f_mw.ndim == 2
    batched = f_mw[None, :, :] if was_2d else f_mw
    c_dtype = _complex_dtype(batched.dtype)
    r_dtype = _real_dtype(batched.dtype)

    # Polar resampling: extend to [0, 2*pi), shift half-step, pad to 2L, unextend to L+1.
    f_ext = _periodic_extension_mw(batched, bandlimit, spin)
    freq_theta = jnp.fft.fftshift(
        jnp.fft.fft(f_ext, axis=-2, norm="forward"),
        axes=-2,
    )
    orders = jnp.arange(-(bandlimit - 1), bandlimit, dtype=r_dtype)
    shift = jnp.exp((-1j * math.pi / (2 * bandlimit - 1)) * orders).astype(c_dtype)
    shifted = freq_theta * shift[None, :, None]
    zero_nyq_theta = jnp.zeros(
        (batched.shape[0], 1, 2 * bandlimit - 1),
        dtype=c_dtype,
    )
    padded_theta = jnp.concatenate((zero_nyq_theta, shifted), axis=-2)
    f_mwss_ext = jnp.conj(
        jnp.fft.fft(
            jnp.fft.ifftshift(jnp.conj(padded_theta), axes=-2),
            axis=-2,
            norm="backward",
        )
    )
    f_theta = f_mwss_ext[:, : bandlimit + 1, :]

    # Azimuthal resampling: zero-pad Fourier modes from 2L-1 to 2L.
    freq_phi = jnp.fft.fftshift(
        jnp.fft.fft(f_theta, axis=-1, norm="forward"),
        axes=-1,
    )
    zero_nyq_phi = jnp.zeros((batched.shape[0], bandlimit + 1, 1), dtype=c_dtype)
    padded_phi = jnp.concatenate((zero_nyq_phi, freq_phi), axis=-1)
    result = jnp.conj(
        jnp.fft.fft(
            jnp.fft.ifftshift(jnp.conj(padded_phi), axes=-1),
            axis=-1,
            norm="backward",
        )
    )
    return result[0] if was_2d else result


def upsample_by_two_mwss(f: Array, bandlimit: int, spin: int | Array = 0) -> Array:
    """Upsample an MWSS field ``([B,] L+1, 2L)`` in theta to ``([B,] 2L+1, 2L)``."""
    was_2d = f.ndim == 2
    batched = f[None, :, :] if was_2d else f
    c_dtype = _complex_dtype(batched.dtype)
    r_dtype = _real_dtype(batched.dtype)

    # Spatial periodic extension in theta to length 2L.
    batch_size = batched.shape[0]
    ntheta_in = bandlimit + 1
    nphi = 2 * bandlimit
    batched_c = batched.astype(c_dtype)
    if bandlimit > 1:
        spin_parity = _parity_sign_jax(jnp.asarray(spin, dtype=jnp.int32), r_dtype)
        reflected = jnp.fft.fftshift(
            jnp.flip(batched_c[:, 1 : ntheta_in - 1, :], axis=-2),
            axes=-1,
        )
        if spin_parity.ndim == 0:
            reflected = reflected * spin_parity
        else:
            reflected = reflected * spin_parity[:, None, None]
        f_ext = jnp.concatenate((batched_c, reflected), axis=-2)
    else:
        f_ext = batched_c

    # Zero-pad polar Fourier modes from 2L to 4L and unextend to [0, pi].
    freq = jnp.fft.fftshift(jnp.fft.fft(f_ext, axis=-2, norm="forward"), axes=-2)
    pad = jnp.zeros((batch_size, bandlimit, nphi), dtype=c_dtype)
    freq_up = jnp.concatenate((pad, freq, pad), axis=-2)
    f_up_ext = jnp.conj(
        jnp.fft.fft(
            jnp.fft.ifftshift(jnp.conj(freq_up), axes=-2),
            axis=-2,
            norm="backward",
        )
    )
    result = f_up_ext[:, : 2 * bandlimit + 1, :]
    return result[0] if was_2d else result


# ---------------------------------------------------------------------------
# Risbo Wigner small-d recursion (JAX & host NumPy)
# ---------------------------------------------------------------------------


def _risbo_half_step_jax(matrix: Array, coshb: Array, sinhb: Array) -> Array:
    """Advance one half-integer step in Risbo's recursion for ``d^l_{m, m'}(beta)``."""
    j = matrix.shape[0]
    idx = jnp.arange(j, dtype=matrix.dtype)
    w_down = jnp.sqrt(j - idx)
    w_up = jnp.sqrt(idx + 1.0)
    out = jnp.zeros((j + 1, j + 1), dtype=matrix.dtype)
    out = out.at[:j, :j].add((w_down[:, None] * w_down[None, :]) * matrix * coshb)
    out = out.at[:j, 1:].add((w_down[:, None] * (-w_up[None, :])) * matrix * sinhb)
    out = out.at[1:, :j].add((w_up[:, None] * w_down[None, :]) * matrix * sinhb)
    out = out.at[1:, 1:].add((w_up[:, None] * w_up[None, :]) * matrix * coshb)
    return out / j


@partial(jax.jit, static_argnums=(2, 3))
def risbo_wigner_d_full(
    dl: Array,
    beta: ArrayLike,
    bandlimit: int,
    degree: int,
) -> Array:
    """Advance one degree in Risbo's half-angle recursion for full Wigner-d planes.

    Given ``dl`` populated for ``degree - 1`` (or zeros when ``degree == 0``),
    returns the ``(2*bandlimit - 1, 2*bandlimit - 1)`` plane with entries
    ``dl[bandlimit - 1 + m, bandlimit - 1 + m'] = d^{degree}_{m, m'}(beta)``.
    """
    dtype = dl.dtype
    angle = jnp.asarray(beta, dtype=dtype)
    center = bandlimit - 1
    if degree == 0:
        return dl.at[center, center].set(jnp.asarray(1.0, dtype=dtype))
    coshb = jnp.cos(angle / 2.0)
    sinhb = jnp.sin(angle / 2.0)
    # Make the south-pole value exact without losing its angle derivatives.
    coshb = jnp.where(
        angle == jnp.asarray(math.pi, dtype=dtype),
        coshb - lax.stop_gradient(coshb),
        coshb,
    )
    if degree == 1:
        c2 = coshb * coshb
        s2 = sinhb * sinhb
        cosb = c2 - s2
        sin_s2 = jnp.sqrt(jnp.asarray(2.0, dtype=dtype)) * coshb * sinhb
        block = jnp.array(
            [
                [c2, sin_s2, s2],
                [-sin_s2, cosb, sin_s2],
                [s2, -sin_s2, c2],
            ],
            dtype=dtype,
        )
        return dl.at[center - 1 : center + 2, center - 1 : center + 2].set(block)

    coshb = -coshb
    prev_start = center - (degree - 1)
    prev_stop = center + degree
    prev = dl[prev_start:prev_stop, prev_start:prev_stop]
    half = _risbo_half_step_jax(prev, coshb, sinhb)
    curr = _risbo_half_step_jax(half, coshb, sinhb)
    start = center - degree
    stop = center + degree + 1
    return dl.at[start:stop, start:stop].set(curr)


def _risbo_half_step_numpy(
    matrix: np.ndarray,
    coshb: np.ndarray,
    sinhb: np.ndarray,
) -> np.ndarray:
    """Vectorized host-NumPy half-step supporting leading batch dimensions."""
    j = matrix.shape[-1]
    idx = np.arange(j, dtype=np.float64)
    w_down = np.sqrt(j - idx)
    w_up = np.sqrt(idx + 1.0)
    out = np.zeros((*matrix.shape[:-2], j + 1, j + 1), dtype=np.float64)
    c_mat = matrix * coshb[..., None, None]
    s_mat = matrix * sinhb[..., None, None]
    out[..., :j, :j] += (w_down[:, None] * w_down[None, :]) * c_mat
    out[..., :j, 1:] += (w_down[:, None] * (-w_up[None, :])) * s_mat
    out[..., 1:, :j] += (w_up[:, None] * w_down[None, :]) * s_mat
    out[..., 1:, 1:] += (w_up[:, None] * w_up[None, :]) * c_mat
    out /= j
    return out


def _risbo_step_numpy(
    dl: np.ndarray,
    beta: np.ndarray,
    bandlimit: int,
    degree: int,
) -> np.ndarray:
    """Advance batched or unbatched host-NumPy Wigner-d plane by one degree."""
    center = bandlimit - 1
    if degree == 0:
        dl[..., center, center] = 1.0
        return dl
    if degree == 1:
        cosb = np.cos(beta)
        sinb = np.sin(beta)
        coshb = np.cos(beta / 2.0)
        sinhb = np.sin(beta / 2.0)
        sin_s2 = sinb / math.sqrt(2.0)
        c2 = coshb * coshb
        s2 = sinhb * sinhb
        dl[..., center - 1, center - 1] = c2
        dl[..., center - 1, center] = sin_s2
        dl[..., center - 1, center + 1] = s2
        dl[..., center, center - 1] = -sin_s2
        dl[..., center, center] = cosb
        dl[..., center, center + 1] = sin_s2
        dl[..., center + 1, center - 1] = s2
        dl[..., center + 1, center] = -sin_s2
        dl[..., center + 1, center + 1] = c2
        return dl

    coshb = -np.cos(beta / 2.0)
    sinhb = np.sin(beta / 2.0)
    prev_start = center - (degree - 1)
    prev_stop = center + degree
    prev = dl[..., prev_start:prev_stop, prev_start:prev_stop]
    half = _risbo_half_step_numpy(prev, coshb, sinhb)
    curr = _risbo_half_step_numpy(half, coshb, sinhb)
    start = center - degree
    stop = center + degree + 1
    dl[..., start:stop, start:stop] = curr
    return dl


# ---------------------------------------------------------------------------
# Price-McEwen precomputes & O(L^2) log-renormalized recursion (JAX)
# ---------------------------------------------------------------------------


def _interior_polar_layout(
    bandlimit: int,
    sampling: SphericalSampling,
    forward: bool,
) -> tuple[np.ndarray, bool, bool, int]:
    """Return ``(interior_thetas, has_north, has_south, m_offset)`` for a pass."""
    scheme = _parse_sampling(sampling)
    if forward and scheme in ("mw", "mwss"):
        return thetas(2 * bandlimit, "mwss")[1:-1], True, True, 1
    match scheme:
        case "mw":
            return thetas(bandlimit, "mw")[:-1], False, True, 0
        case "mwss":
            return thetas(bandlimit, "mwss")[1:-1], True, True, 1
        case "dh":
            return thetas(bandlimit, "dh"), False, False, 0
        case "gl":
            return thetas(bandlimit, "gl"), False, False, 0
        case _:
            assert_never(scheme)


def _price_mcewen_ladders(
    bandlimit: int, degrees: NDArray[np.int64], /
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rolled ladder coefficients shared across angles, orders, and backends."""
    rows = np.arange(bandlimit + 1, dtype=np.int64)[:, None]
    q = (rows - (bandlimit - degrees - 1)) % (bandlimit + 1)
    denominator = (q + 1) * (2 * degrees - q)
    active = (q < bandlimit) & (denominator > 0)
    safe_denominator = np.where(active, denominator, 1)
    ladder = np.where(active, 2.0 / np.sqrt(safe_denominator), 0.0)
    previous = q * (2 * degrees - q + 1)
    previous = np.sqrt(np.where(active, previous, 0) / safe_denominator)
    return ladder, previous


def _price_mcewen_host_seeds(
    log_cos: NDArray[np.float64],
    log_sin: NDArray[np.float64],
    bandlimit: int,
    degrees: NDArray[np.int64],
    spin: int,
    /,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Log-magnitude and parity of Price–McEwen's two extreme-order seeds."""
    twice_degrees = 2 * degrees
    k_pair = np.stack((degrees - spin, degrees + spin))
    active = (k_pair >= 0) & (k_pair <= twice_degrees)
    k = np.where(active, k_pair, 0)
    complementary_k = twice_degrees - k
    log_binomial = 0.5 * (
        gammaln(twice_degrees + 1) - gammaln(k + 1) - gammaln(complementary_k + 1)
    )
    log_seeds = (
        log_binomial[:, None, :]
        + complementary_k[:, None, :] * log_cos[None, :, None]
        + k[:, None, :] * log_sin[None, :, None]
    )
    columns = np.arange(2 * bandlimit - 1, dtype=np.int64)
    negative_phase = np.where(columns < bandlimit - 1, columns - spin + 1 + bandlimit, 0)
    sign_exponents = negative_phase[:, None] + degrees - spin
    signs = np.where((sign_exponents & 1) == 0, 1.0, -1.0)
    return np.where(active[:, None, :], log_seeds, 0.0), signs


def _compute_price_mcewen_tables(
    beta: Array,
    bandlimit: int,
    spin: int | Array,
    lower_bandlimit: int = 0,
) -> tuple[Array, Array, Array, Array]:
    """Compute ``(lrenorm, vsign, cpi, cp2)`` analytically with zero NaNs."""
    dtype = beta.dtype
    mm = -jnp.asarray(spin, dtype=jnp.int32)
    el_int = jnp.arange(lower_bandlimit, bandlimit, dtype=jnp.int32)
    el = el_int.astype(dtype)

    # Edge-row log magnitudes:
    # log |d^l_{+/-l, m'}(beta)| = 0.5 * log C(2l, k) + (2l - k) log|cos(b/2)| + k log|sin(b/2)|
    log_c2 = jnp.log(jnp.abs(jnp.cos(beta / 2.0)))
    log_s2 = jnp.log(jnp.abs(jnp.sin(beta / 2.0)))
    k_pair = jnp.stack((el_int + mm, el_int - mm), axis=0)
    valid_k = (k_pair >= 0) & (k_pair <= 2 * el_int[None, :])
    safe_k = jnp.where(valid_k, k_pair, 0).astype(dtype)
    two_el = 2.0 * el[None, :]
    log_binom = 0.5 * (
        jsp.gammaln(two_el + 1.0)
        - jsp.gammaln(safe_k + 1.0)
        - jsp.gammaln(two_el - safe_k + 1.0)
    )
    lrenorm = (
        log_binom[:, None, :]
        + (two_el - safe_k)[:, None, :] * log_c2[None, :, None]
        + safe_k[:, None, :] * log_s2[None, :, None]
    )
    lrenorm = jnp.where(valid_k[:, None, :], lrenorm, jnp.asarray(0.0, dtype=dtype))

    # Sign matrix vsign[m_idx, el_idx].
    msign = jnp.concatenate(
        (
            _parity_sign_jax(jnp.arange(bandlimit - 1, dtype=jnp.int32), dtype),
            jnp.ones((bandlimit,), dtype=dtype),
        ),
        axis=0,
    )
    lsign = _parity_sign_jax(mm + el_int, dtype)
    vsign = msign[:, None] * lsign[None, :]
    neg_half_phase = _parity_sign_jax(mm + 1 + bandlimit, dtype)
    vsign = vsign.at[: bandlimit - 1].multiply(neg_half_phase)

    degrees = np.arange(lower_bandlimit, bandlimit, dtype=np.int64)
    cpi, cp2 = _price_mcewen_ladders(bandlimit, degrees)
    return lrenorm, vsign, jnp.asarray(cpi, dtype=dtype), jnp.asarray(cp2, dtype=dtype)


def generate_spherical_precomputes(
    bandlimit: int,
    spin: int = 0,
    sampling: SphericalSampling = "mw",
    forward: bool = False,
    lower_bandlimit: int = 0,
) -> tuple[Array, Array, Array, Array]:
    """Generate ``O(L^2)`` Price-McEwen recursion tables for interior polar nodes."""
    interior, _, _, _ = _interior_polar_layout(bandlimit, sampling, forward)
    degrees = np.arange(lower_bandlimit, bandlimit, dtype=np.int64)
    lrenorm, vsign = _price_mcewen_host_seeds(
        np.log(np.cos(interior / 2)),
        np.log(np.sin(interior / 2)),
        bandlimit,
        degrees,
        spin,
    )
    cpi, cp2 = _price_mcewen_ladders(bandlimit, degrees)
    return jnp.asarray(lrenorm), jnp.asarray(vsign), jnp.asarray(cpi), jnp.asarray(cp2)


def recursive_precompute_bytes(
    bandlimit: int,
    sampling: SphericalSampling,
    /,
    *,
    directional_orders: int = 1,
    lower_bandlimit: int = 0,
) -> int:
    """Float64 upper bound on the retained forward and inverse recurrence tables."""
    if sampling in ("mw", "mwss"):
        forward_interior = 2 * bandlimit - 1
        inverse_interior = bandlimit - 1
    else:
        forward_interior = inverse_interior = ntheta(bandlimit, sampling)
    active_degrees = bandlimit - lower_bandlimit
    log_seeds = 2 * (forward_interior + inverse_interior) * directional_orders
    signs = 2 * (2 * bandlimit - 1) * directional_orders
    shared_ladders = 4 * (bandlimit + 1)
    return (
        (log_seeds + signs + shared_ladders)
        * active_degrees
        * np.dtype(np.float64).itemsize
    )


def generate_wigner_precomputes(
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
    forward: bool = False,
    lower_bandlimit: int = 0,
) -> tuple[Array, Array, Array, Array]:
    """Generate ``O(N * L^2)`` Price-McEwen tables shared across directional orders."""
    interior, _, _, _ = _interior_polar_layout(bandlimit, sampling, forward)
    degrees = np.arange(lower_bandlimit, bandlimit, dtype=np.int64)
    order_count = 2 * directional_bandlimit - 1
    lrenorm = np.empty((order_count, 2, interior.size, degrees.size), dtype=np.float64)
    vsign = np.empty((order_count, 2 * bandlimit - 1, degrees.size), dtype=np.float64)
    log_cos = np.log(np.cos(interior / 2))
    log_sin = np.log(np.sin(interior / 2))
    for index, spin in enumerate(
        range(directional_bandlimit - 1, -directional_bandlimit, -1)
    ):
        lrenorm[index], vsign[index] = _price_mcewen_host_seeds(
            log_cos, log_sin, bandlimit, degrees, spin
        )
    cpi, cp2 = _price_mcewen_ladders(bandlimit, degrees)
    return jnp.asarray(lrenorm), jnp.asarray(vsign), jnp.asarray(cpi), jnp.asarray(cp2)


def _renormalize_step(
    dl_iter_0: Array,
    dl_iter_1: Array,
    dl_entry: Array,
    lrenorm: Array,
    active: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Log-renormalize the two-term recurrence state without zero divisions."""
    mag = jnp.maximum(jnp.abs(dl_iter_1), jnp.abs(dl_entry))
    one = jnp.asarray(1.0, dtype=dl_entry.dtype)
    scale = lax.stop_gradient(jnp.where(active[None, :] & (mag > 0.0), mag, one))
    inv_scale = one / scale
    log_scale = jnp.log(scale)
    next_0 = jnp.where(active[None, :], dl_iter_1 * inv_scale, dl_iter_0)
    next_1 = jnp.where(active[None, :], dl_entry * inv_scale, dl_iter_1)
    next_lrenorm = jnp.where(active[None, :], lrenorm + log_scale, lrenorm)
    return next_0, next_1, next_lrenorm


@partial(jax.jit, static_argnums=(1,))
def price_mcewen_slices(
    theta: Array,
    bandlimit: int,
    spin: int | Array,
) -> Array:
    """Compute Wigner-d slices ``d^l_{m, -spin}(theta)`` via Price-McEwen recursion.

    Returns an array of shape ``(2 * bandlimit - 1, theta.size, bandlimit)`` with
    ascending order index ``m = -(bandlimit - 1), ..., (bandlimit - 1)`` along axis 0,
    polar angle along axis 1, and degree ``ell = 0, ..., bandlimit - 1`` along axis 2.
    Poles ``theta == 0`` and ``theta == pi`` are evaluated analytically.
    """
    angles = jnp.asarray(theta).reshape((-1,))
    dtype = _real_dtype(angles.dtype)
    angles = angles.astype(dtype)
    n_theta = angles.shape[0]
    spin_int = jnp.asarray(spin, dtype=jnp.int32)
    el_int = jnp.arange(bandlimit, dtype=jnp.int32)
    valid_el = el_int >= jnp.abs(spin_int)

    if bandlimit == 1:
        val = jnp.where(
            valid_el, jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype)
        )
        return jnp.broadcast_to(val[None, None, :], (1, n_theta, 1))

    pole_tol = jnp.asarray(1e-14, dtype=dtype)
    at_north = jnp.abs(angles) <= pole_tol
    at_south = jnp.abs(angles - jnp.asarray(math.pi, dtype=dtype)) <= pole_tol
    safe_angles = jnp.where(
        at_north | at_south,
        jnp.asarray(0.5 * math.pi, dtype=dtype),
        angles,
    )

    out = fold_price_mcewen_slices(
        safe_angles,
        bandlimit,
        spin_int,
        jnp.zeros((2 * bandlimit - 1, n_theta, bandlimit), dtype=dtype),
        lambda table, column, values: table.at[column].set(values),
    )

    # d^l_{m,-s}(0) = delta_{m,-s}, d^l_{m,-s}(pi) = (-1)^{l-s} delta_{m,+s}.
    orders = jnp.arange(1 - bandlimit, bandlimit, dtype=jnp.int32)
    north_slice = (orders[:, None] == -spin_int) & valid_el
    south_slice = ((orders[:, None] == spin_int) & valid_el) * _parity_sign_jax(
        el_int - spin_int, dtype
    )
    out = jnp.where(at_north[None, :, None], north_slice[:, None, :], out)
    return jnp.where(at_south[None, :, None], south_slice[:, None, :], out)


def fold_price_mcewen_slices(
    angles: Array,
    bandlimit: int,
    spin: int | Array,
    initial: Array,
    consume: Callable[[Array, Array, Array], Array],
    /,
) -> Array:
    """Fold interior-angle slices over orders without storing a point-mode table."""
    dtype = angles.dtype
    n_theta = angles.size
    spin_int = jnp.asarray(spin, dtype=jnp.int32)
    el_int = jnp.arange(bandlimit, dtype=jnp.int32)
    valid_el = el_int >= jnp.abs(spin_int)
    lrenorm_all, vsign, cpi, cp2 = _compute_price_mcewen_tables(
        angles, bandlimit, spin_int, lower_bandlimit=0
    )
    tan_h = jnp.tan(0.5 * angles)
    cot_h = 1.0 / tan_h
    mm = (-spin_int).astype(dtype)
    lind = bandlimit - 1
    out = initial

    for pass_idx in (0, 1):
        sind = 0 if pass_idx == 0 else 2 * bandlimit - 2
        sgn = 1 if pass_idx == 0 else -1
        b_sign = -mm if pass_idx == 0 else mm
        lrenorm = lrenorm_all[pass_idx]

        dl_iter_0 = jnp.ones((n_theta, bandlimit), dtype=dtype)
        dl_iter_1 = jnp.ones((n_theta, bandlimit), dtype=dtype)
        a_1 = jnp.asarray(1 - bandlimit, dtype=dtype)
        lamb_1 = 0.5 * ((a_1 + b_sign) * cot_h + (b_sign - a_1) * tan_h)
        dl_iter_1 = dl_iter_1.at[:, lind].set(cpi[0, lind] * lamb_1)

        # m_step = 0 (|m| = L - 1, ell = L - 1).
        d0 = vsign[sind, lind] * jnp.exp(lrenorm[:, lind])
        d0 = jnp.where(valid_el[lind], d0, jnp.asarray(0.0, dtype=dtype))
        out = consume(out, jnp.asarray(sind), jnp.zeros_like(lrenorm).at[:, lind].set(d0))

        # m_step = 1 (|m| = L - 2), skip for L == 2 on pass 0 (handled by pass 1 at m = 0).
        if bandlimit > 2 or pass_idx == 1:
            col_1 = sind + sgn
            active_1 = (el_int >= bandlimit - 2) & valid_el
            d1 = jnp.where(
                active_1[None, :],
                dl_iter_1 * vsign[col_1][None, :] * jnp.exp(lrenorm),
                jnp.asarray(0.0, dtype=dtype),
            )
            out = consume(out, jnp.asarray(col_1), d1)

        def _body(
            m: Array,
            carry: tuple[Array, Array, Array, Array],
            *,
            sind: int = sind,
            sgn: int = sgn,
            b_sign: Array = b_sign,
        ) -> tuple[Array, Array, Array, Array]:
            out_arr, d_prev, d_curr, lr = carry
            col = sind + sgn * m
            min_el = bandlimit - 1 - m
            active = (el_int >= min_el) & valid_el
            is_seed = el_int == min_el
            recur = (el_int > min_el) & valid_el
            a_m = (m - bandlimit).astype(dtype)
            lamb = 0.5 * ((a_m + b_sign) * cot_h + (b_sign - a_m) * tan_h)
            dl_next = (cpi[m - 1][None, :] * lamb[:, None]) * d_curr - cp2[m - 1][
                None, :
            ] * d_prev
            dl_entry = jnp.where(
                is_seed[None, :],
                jnp.asarray(1.0, dtype=dtype),
                jnp.where(recur[None, :], dl_next, jnp.asarray(0.0, dtype=dtype)),
            )
            d_val = jnp.where(
                active[None, :],
                dl_entry * vsign[col][None, :] * jnp.exp(lr),
                jnp.asarray(0.0, dtype=dtype),
            )
            out_arr = consume(out_arr, col, d_val)
            d_prev, d_curr, lr = _renormalize_step(d_prev, d_curr, dl_entry, lr, active)
            return out_arr, d_prev, d_curr, lr

        out, _, _, _ = lax.fori_loop(
            2,
            bandlimit - 1 + pass_idx,
            _body,
            (out, dl_iter_0, dl_iter_1, lrenorm),
        )

    return out


# ---------------------------------------------------------------------------
# Latitudinal recursion linear primitive (exact O(L^2) forward/transpose pair)
# ---------------------------------------------------------------------------


def _matvec_real_left(matrix: Array, vec: Array) -> Array:
    """Compute ``matrix @ vec`` for real ``(T, L)`` matrix and real/complex ``(L,)``."""
    if jnp.issubdtype(vec.dtype, jnp.complexfloating):
        return lax.complex(matrix @ jnp.real(vec), matrix @ jnp.imag(vec))
    return matrix @ vec


def _matvec_real_right(vec: Array, matrix: Array) -> Array:
    """Compute ``vec @ matrix`` for real/complex ``(T,)`` and real ``(T, L)`` matrix."""
    if jnp.issubdtype(vec.dtype, jnp.complexfloating):
        return lax.complex(jnp.real(vec) @ matrix, jnp.imag(vec) @ matrix)
    return vec @ matrix


def _latitudinal_forward_unbatched(
    ftm: Array,
    interior_thetas: Array,
    spin: Array,
    precomputes: tuple[Array, Array, Array, Array],
    *,
    bandlimit: int,
    lower_bandlimit: int,
    m_offset: int,
    has_north: bool,
    has_south: bool,
    reality: bool,
) -> Array:
    """Contract ``ftm`` with Wigner-d slices over theta to produce ``flm``."""
    c_dtype = ftm.dtype
    r_dtype = _real_dtype(c_dtype)
    spin_int = jnp.asarray(spin, dtype=jnp.int32)
    el_int = jnp.arange(lower_bandlimit, bandlimit, dtype=jnp.int32)
    valid_el = el_int >= jnp.abs(spin_int)

    if bandlimit == 1:
        summed = jnp.sum(ftm[:, m_offset], axis=0)
        val = jnp.where(valid_el[0], summed, jnp.asarray(0.0, dtype=c_dtype))
        return val.reshape((1, 1))

    theta_start = 1 if has_north else 0
    theta_stop = ftm.shape[0] - (1 if has_south else 0)
    ftm_int_t = ftm[theta_start:theta_stop].T
    n_int = interior_thetas.shape[0]
    n_el = bandlimit - lower_bandlimit
    flm_ml = jnp.zeros((2 * bandlimit - 1, n_el), dtype=c_dtype)

    if n_int > 0:
        lrenorm_all, vsign_raw, cpi_raw, cp2_raw = precomputes
        lrenorm_all = lrenorm_all.astype(r_dtype)
        vsign = vsign_raw.astype(r_dtype)
        cpi = cpi_raw.astype(r_dtype)
        cp2 = cp2_raw.astype(r_dtype)
        beta = interior_thetas.astype(r_dtype)
        tan_h = jnp.tan(0.5 * beta)
        cot_h = 1.0 / tan_h
        mm = (-spin_int).astype(r_dtype)
        lind = bandlimit - 1 - lower_bandlimit
        passes = (1,) if reality else (0, 1)

        for pass_idx in passes:
            sind = 0 if pass_idx == 0 else 2 * bandlimit - 2
            sgn = 1 if pass_idx == 0 else -1
            b_sign = -mm if pass_idx == 0 else mm
            lrenorm = lrenorm_all[pass_idx]

            dl_iter_0 = jnp.ones((n_int, n_el), dtype=r_dtype)
            dl_iter_1 = jnp.ones((n_int, n_el), dtype=r_dtype)
            a_1 = jnp.asarray(1 - bandlimit, dtype=r_dtype)
            lamb_1 = 0.5 * ((a_1 + b_sign) * cot_h + (b_sign - a_1) * tan_h)
            dl_iter_1 = dl_iter_1.at[:, lind].set(cpi[0, lind] * lamb_1)

            # m_step = 0 (|m| = L - 1, ell = L - 1).
            d0 = vsign[sind, lind] * jnp.exp(lrenorm[:, lind])
            d0 = jnp.where(valid_el[lind], d0, jnp.asarray(0.0, dtype=r_dtype))
            flm_ml = flm_ml.at[sind, lind].set(
                jnp.sum(d0 * ftm_int_t[sind + m_offset], axis=0)
            )

            # m_step = 1 (|m| = L - 2).
            if bandlimit > 2 or pass_idx == 1:
                col_1 = sind + sgn
                active_1 = (el_int >= bandlimit - 2) & valid_el
                d1 = jnp.where(
                    active_1[None, :],
                    dl_iter_1 * vsign[col_1][None, :] * jnp.exp(lrenorm),
                    jnp.asarray(0.0, dtype=r_dtype),
                )
                flm_ml = flm_ml.at[col_1].set(
                    _matvec_real_right(ftm_int_t[col_1 + m_offset], d1)
                )

            def _body(
                m: Array,
                carry: tuple[Array, Array, Array, Array],
                *,
                sind: int = sind,
                sgn: int = sgn,
                b_sign: Array = b_sign,
            ) -> tuple[Array, Array, Array, Array]:
                flm_arr, d_prev, d_curr, lr = carry
                col = sind + sgn * m
                min_el = bandlimit - 1 - m
                active = (el_int >= min_el) & valid_el
                is_seed = el_int == min_el
                recur = (el_int > min_el) & valid_el
                a_m = (m - bandlimit).astype(r_dtype)
                lamb = 0.5 * ((a_m + b_sign) * cot_h + (b_sign - a_m) * tan_h)
                dl_next = (cpi[m - 1][None, :] * lamb[:, None]) * d_curr - cp2[m - 1][
                    None, :
                ] * d_prev
                dl_entry = jnp.where(
                    is_seed[None, :],
                    jnp.asarray(1.0, dtype=r_dtype),
                    jnp.where(recur[None, :], dl_next, jnp.asarray(0.0, dtype=r_dtype)),
                )
                d_val = jnp.where(
                    active[None, :],
                    dl_entry * vsign[col][None, :] * jnp.exp(lr),
                    jnp.asarray(0.0, dtype=r_dtype),
                )
                flm_arr = flm_arr.at[col].set(
                    _matvec_real_right(ftm_int_t[col + m_offset], d_val)
                )
                d_prev, d_curr, lr = _renormalize_step(
                    d_prev, d_curr, dl_entry, lr, active
                )
                return flm_arr, d_prev, d_curr, lr

            flm_ml, _, _, _ = lax.fori_loop(
                2,
                bandlimit - 1 + pass_idx,
                _body,
                (flm_ml, dl_iter_0, dl_iter_1, lrenorm),
            )

    flm_active = flm_ml.T

    # Analytical pole contributions.
    if has_south:
        col_south = bandlimit - 1 + spin_int
        south_weight = jnp.where(
            valid_el,
            _parity_sign_jax(el_int - spin_int, r_dtype),
            jnp.asarray(0.0, dtype=r_dtype),
        )
        flm_active = flm_active.at[:, col_south].add(
            south_weight * ftm[-1, col_south + m_offset]
        )
    if has_north:
        col_north = bandlimit - 1 - spin_int
        north_weight = jnp.where(
            valid_el,
            jnp.asarray(1.0, dtype=r_dtype),
            jnp.asarray(0.0, dtype=r_dtype),
        )
        flm_active = flm_active.at[:, col_north].add(
            north_weight * ftm[0, col_north + m_offset]
        )

    if lower_bandlimit == 0:
        return flm_active
    flm = jnp.zeros((bandlimit, 2 * bandlimit - 1), dtype=c_dtype)
    return flm.at[lower_bandlimit:].set(flm_active)


def _latitudinal_inverse_unbatched(
    flm: Array,
    interior_thetas: Array,
    spin: Array,
    precomputes: tuple[Array, Array, Array, Array],
    *,
    bandlimit: int,
    lower_bandlimit: int,
    m_offset: int,
    has_north: bool,
    has_south: bool,
    reality: bool,
) -> Array:
    """Contract ``flm`` with Wigner-d slices over degree ``ell`` to produce ``ftm``."""
    c_dtype = flm.dtype
    r_dtype = _real_dtype(c_dtype)
    spin_int = jnp.asarray(spin, dtype=jnp.int32)
    el_int = jnp.arange(lower_bandlimit, bandlimit, dtype=jnp.int32)
    valid_el = el_int >= jnp.abs(spin_int)
    n_int = interior_thetas.shape[0]
    n_total = n_int + (1 if has_north else 0) + (1 if has_south else 0)
    m_width = 2 * bandlimit - 1 + m_offset
    ftm = jnp.zeros((n_total, m_width), dtype=c_dtype)

    if bandlimit == 1:
        val = jnp.where(valid_el[0], flm[0, 0], jnp.asarray(0.0, dtype=c_dtype))
        return ftm.at[:, m_offset].set(val)

    flm_active = flm[lower_bandlimit:]
    theta_start = 1 if has_north else 0
    theta_stop = n_total - (1 if has_south else 0)

    if n_int > 0:
        lrenorm_all, vsign_raw, cpi_raw, cp2_raw = precomputes
        lrenorm_all = lrenorm_all.astype(r_dtype)
        vsign = vsign_raw.astype(r_dtype)
        cpi = cpi_raw.astype(r_dtype)
        cp2 = cp2_raw.astype(r_dtype)
        beta = interior_thetas.astype(r_dtype)
        tan_h = jnp.tan(0.5 * beta)
        cot_h = 1.0 / tan_h
        mm = (-spin_int).astype(r_dtype)
        n_el = bandlimit - lower_bandlimit
        lind = bandlimit - 1 - lower_bandlimit
        passes = (1,) if reality else (0, 1)
        flm_ml = flm_active.T
        ftm_mt = jnp.zeros((m_width, n_int), dtype=c_dtype)

        for pass_idx in passes:
            sind = 0 if pass_idx == 0 else 2 * bandlimit - 2
            sgn = 1 if pass_idx == 0 else -1
            b_sign = -mm if pass_idx == 0 else mm
            lrenorm = lrenorm_all[pass_idx]

            dl_iter_0 = jnp.ones((n_int, n_el), dtype=r_dtype)
            dl_iter_1 = jnp.ones((n_int, n_el), dtype=r_dtype)
            a_1 = jnp.asarray(1 - bandlimit, dtype=r_dtype)
            lamb_1 = 0.5 * ((a_1 + b_sign) * cot_h + (b_sign - a_1) * tan_h)
            dl_iter_1 = dl_iter_1.at[:, lind].set(cpi[0, lind] * lamb_1)

            # m_step = 0 (|m| = L - 1, ell = L - 1).
            d0 = vsign[sind, lind] * jnp.exp(lrenorm[:, lind])
            d0 = jnp.where(valid_el[lind], d0, jnp.asarray(0.0, dtype=r_dtype))
            ftm_mt = ftm_mt.at[sind + m_offset].set(d0 * flm_ml[sind, lind])

            # m_step = 1 (|m| = L - 2).
            if bandlimit > 2 or pass_idx == 1:
                col_1 = sind + sgn
                active_1 = (el_int >= bandlimit - 2) & valid_el
                d1 = jnp.where(
                    active_1[None, :],
                    dl_iter_1 * vsign[col_1][None, :] * jnp.exp(lrenorm),
                    jnp.asarray(0.0, dtype=r_dtype),
                )
                ftm_mt = ftm_mt.at[col_1 + m_offset].set(
                    _matvec_real_left(d1, flm_ml[col_1])
                )

            def _body(
                m: Array,
                carry: tuple[Array, Array, Array, Array],
                *,
                sind: int = sind,
                sgn: int = sgn,
                b_sign: Array = b_sign,
            ) -> tuple[Array, Array, Array, Array]:
                ftm_arr, d_prev, d_curr, lr = carry
                col = sind + sgn * m
                min_el = bandlimit - 1 - m
                active = (el_int >= min_el) & valid_el
                is_seed = el_int == min_el
                recur = (el_int > min_el) & valid_el
                a_m = (m - bandlimit).astype(r_dtype)
                lamb = 0.5 * ((a_m + b_sign) * cot_h + (b_sign - a_m) * tan_h)
                dl_next = (cpi[m - 1][None, :] * lamb[:, None]) * d_curr - cp2[m - 1][
                    None, :
                ] * d_prev
                dl_entry = jnp.where(
                    is_seed[None, :],
                    jnp.asarray(1.0, dtype=r_dtype),
                    jnp.where(recur[None, :], dl_next, jnp.asarray(0.0, dtype=r_dtype)),
                )
                d_val = jnp.where(
                    active[None, :],
                    dl_entry * vsign[col][None, :] * jnp.exp(lr),
                    jnp.asarray(0.0, dtype=r_dtype),
                )
                ftm_arr = ftm_arr.at[col + m_offset].set(
                    _matvec_real_left(d_val, flm_ml[col])
                )
                d_prev, d_curr, lr = _renormalize_step(
                    d_prev, d_curr, dl_entry, lr, active
                )
                return ftm_arr, d_prev, d_curr, lr

            ftm_mt, _, _, _ = lax.fori_loop(
                2,
                bandlimit - 1 + pass_idx,
                _body,
                (ftm_mt, dl_iter_0, dl_iter_1, lrenorm),
            )
        ftm = ftm.at[theta_start:theta_stop].set(ftm_mt.T)

    # Analytical pole contributions.
    if has_south:
        col_south = bandlimit - 1 + spin_int
        south_weight = jnp.where(
            valid_el,
            _parity_sign_jax(el_int - spin_int, r_dtype),
            jnp.asarray(0.0, dtype=r_dtype),
        )
        ftm = ftm.at[-1, col_south + m_offset].set(
            jnp.sum(south_weight * flm_active[:, col_south], axis=0)
        )
    if has_north:
        col_north = bandlimit - 1 - spin_int
        north_weight = jnp.where(
            valid_el,
            jnp.asarray(1.0, dtype=r_dtype),
            jnp.asarray(0.0, dtype=r_dtype),
        )
        ftm = ftm.at[0, col_north + m_offset].set(
            jnp.sum(north_weight * flm_active[:, col_north], axis=0)
        )
    return ftm


def _latitudinal_step_impl(
    data: Array,
    interior_thetas: Array,
    spin: Array,
    lrenorm: Array,
    vsign: Array,
    cpi: Array,
    cp2: Array,
    *,
    bandlimit: int,
    lower_bandlimit: int,
    m_offset: int,
    has_north: bool,
    has_south: bool,
    reality: bool,
    forward: bool,
) -> Array:
    def _single(
        item: Array,
        s: Array,
        p0: Array,
        p1: Array,
        p2: Array,
        p3: Array,
    ) -> Array:
        fn = _latitudinal_forward_unbatched if forward else _latitudinal_inverse_unbatched
        return fn(
            item,
            interior_thetas,
            s,
            (p0, p1, p2, p3),
            bandlimit=bandlimit,
            lower_bandlimit=lower_bandlimit,
            m_offset=m_offset,
            has_north=has_north,
            has_south=has_south,
            reality=reality,
        )

    n_batch = data.ndim - 2
    batched_fn: Any = _single
    for _ in range(n_batch):
        batched_fn = jax.vmap(batched_fn, in_axes=(0, 0, 0, 0, 0, 0))
    return batched_fn(data, spin, lrenorm, vsign, cpi, cp2)


def _latitudinal_step_abstract(
    data: ShapedArray,
    interior_thetas: ShapedArray,
    spin: ShapedArray,
    lrenorm: ShapedArray,
    vsign: ShapedArray,
    cpi: ShapedArray,
    cp2: ShapedArray,
    *,
    bandlimit: int,
    lower_bandlimit: int,
    m_offset: int,
    has_north: bool,
    has_south: bool,
    reality: bool,
    forward: bool,
) -> ShapedArray:
    del spin, lrenorm, vsign, cpi, cp2, lower_bandlimit, reality
    batch_shape = data.shape[:-2]
    if forward:
        return ShapedArray(batch_shape + (bandlimit, 2 * bandlimit - 1), data.dtype)
    n_total = interior_thetas.shape[0] + (1 if has_north else 0) + (1 if has_south else 0)
    m_width = 2 * bandlimit - 1 + m_offset
    return ShapedArray(batch_shape + (n_total, m_width), data.dtype)


_latitudinal_step_p = jax_core.Primitive("phydrax_spherical_latitudinal_step")
_latitudinal_step_p.def_impl(_latitudinal_step_impl)
_latitudinal_step_p.def_abstract_eval(_latitudinal_step_abstract)
mlir.register_lowering(
    _latitudinal_step_p,
    mlir.lower_fun(_latitudinal_step_impl, multiple_results=False),
)


def _latitudinal_step_jvp(
    primals: Sequence[Array],
    tangents: Sequence[Array | ad.Zero],
    **params: Any,
) -> tuple[Array, Array | ad.Zero]:
    data, *rest = primals
    data_t, *rest_t = tangents
    if any(not isinstance(t, ad.Zero) for t in rest_t):
        raise ValueError(
            "Latitudinal spherical recursion tables are fixed preparation state."
        )
    primal_out = _latitudinal_step_p.bind(data, *rest, **params)
    if isinstance(data_t, ad.Zero):
        return primal_out, ad.Zero(jax.typeof(primal_out))
    tangent_out = _latitudinal_step_p.bind(data_t, *rest, **params)
    return primal_out, tangent_out


def _latitudinal_step_transpose(
    cotangent: Array | ad.Zero,
    data: ad.UndefinedPrimal,
    *rest: Array | ad.UndefinedPrimal,
    **params: Any,
) -> tuple[Array | ad.Zero | None, ...]:
    if any(ad.is_undefined_primal(item) for item in rest):
        raise ValueError(
            "Latitudinal spherical recursion tables are fixed preparation state."
        )
    if isinstance(cotangent, ad.Zero):
        return (ad.Zero(data.aval), *(None for _ in rest))
    transposed_params = {**params, "forward": not params["forward"]}
    cot_data = _latitudinal_step_p.bind(cotangent, *rest, **transposed_params)
    return (cot_data, *(None for _ in rest))


def _lift_batch_operand(operand: Array, axis: int | None, batch_size: int) -> Array:
    if axis is None:
        return jnp.broadcast_to(operand, (batch_size, *operand.shape))
    return jnp.moveaxis(operand, axis, 0)


def _latitudinal_step_batch(
    operands: Sequence[Array],
    axes: Sequence[int | None],
    **params: Any,
) -> tuple[Array, int | None]:
    data, interior_thetas, spin, *precomps = operands
    data_ax, theta_ax, spin_ax, *precomp_axes = axes
    if theta_ax is not None:
        raise ValueError("Batch fields or spins, not static polar sampling nodes.")
    paired = [(data, data_ax), (spin, spin_ax), *zip(precomps, precomp_axes, strict=True)]
    batch_size = next((arr.shape[ax] for arr, ax in paired if ax is not None), None)
    if batch_size is None:
        return _latitudinal_step_p.bind(*operands, **params), None
    data_b = _lift_batch_operand(data, data_ax, batch_size)
    spin_b = _lift_batch_operand(spin, spin_ax, batch_size)
    precomps_b = tuple(
        _lift_batch_operand(p, ax, batch_size)
        for p, ax in zip(precomps, precomp_axes, strict=True)
    )
    out = _latitudinal_step_p.bind(data_b, interior_thetas, spin_b, *precomps_b, **params)
    return out, 0


ad.primitive_jvps[_latitudinal_step_p] = _latitudinal_step_jvp
ad.primitive_transposes[_latitudinal_step_p] = _latitudinal_step_transpose
batching.primitive_batchers[_latitudinal_step_p] = _latitudinal_step_batch


# ---------------------------------------------------------------------------
# Recursive spherical harmonic transforms (JAX)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnums=(1, 3, 4, 6))
def recursive_spherical_forward(
    f: Array,
    bandlimit: int,
    spin: int | Array = 0,
    sampling: SphericalSampling = "mw",
    reality: bool = False,
    precomputes: Sequence[Array] | None = None,
    lower_bandlimit: int = 0,
) -> Array:
    """Forward spin-weighted spherical harmonic transform using Price-McEwen recursion."""
    scheme = _parse_sampling(sampling)
    spin_arr = jnp.asarray(spin, dtype=jnp.int32)
    r_dtype = _real_dtype(f.dtype)
    c_dtype = _complex_dtype(f.dtype)

    if scheme == "mw":
        f = mw_to_mwss(f, bandlimit, spin_arr)
    if scheme in ("mw", "mwss"):
        eff_scheme: SphericalSampling = "mwss"
        f = upsample_by_two_mwss(f, bandlimit, spin_arr)
    else:
        eff_scheme = scheme

    interior_np, has_north, has_south, m_offset = _interior_polar_layout(
        bandlimit, eff_scheme, forward=True
    )
    interior = jnp.asarray(interior_np, dtype=r_dtype)
    weights = jnp.asarray(quad_weights_transform(bandlimit, eff_scheme), dtype=r_dtype)

    # Azimuthal FFT along phi.
    if reality:
        pos_ftm = jnp.fft.rfft(jnp.real(f).astype(r_dtype), axis=-1, norm="backward")
        if m_offset:
            pos_ftm = pos_ftm[:, :-1]
        ftm = jnp.zeros((f.shape[0], 2 * bandlimit - 1 + m_offset), dtype=c_dtype)
        ftm = ftm.at[:, bandlimit - 1 + m_offset :].set(pos_ftm)
    else:
        ftm = jnp.fft.fftshift(
            jnp.fft.fft(f.astype(c_dtype), axis=-1, norm="backward"),
            axes=-1,
        )

    ftm = ftm * weights[:, None]
    if precomputes is None:
        tables = _compute_price_mcewen_tables(
            interior,
            bandlimit,
            spin_arr,
            lower_bandlimit=lower_bandlimit,
        )
    else:
        tables = (precomputes[0], precomputes[1], precomputes[2], precomputes[3])

    flm = _latitudinal_step_p.bind(
        ftm,
        interior,
        spin_arr,
        *tables,
        bandlimit=bandlimit,
        lower_bandlimit=lower_bandlimit,
        m_offset=m_offset,
        has_north=has_north,
        has_south=has_south,
        reality=reality,
        forward=True,
    )

    # Harmonic degree normalization.
    el_active = jnp.arange(lower_bandlimit, bandlimit, dtype=r_dtype)
    norm = jnp.sqrt((2.0 * el_active + 1.0) / (4.0 * math.pi))
    flm = flm.at[lower_bandlimit:].multiply(norm[:, None])

    # Conjugate symmetry for real spin-0 fields.
    if reality and bandlimit > 1:
        m_start = bandlimit - 1
        signs = _parity_sign_jax(jnp.arange(1, bandlimit, dtype=jnp.int32), r_dtype)
        neg = jnp.flip(signs[None, :] * jnp.conj(flm[:, m_start + 1 :]), axis=-1)
        flm = flm.at[:, :m_start].set(neg)

    # Enforce spin degree lower bound and (-1)^spin Condon-Shortley phase.
    degrees = jnp.arange(bandlimit, dtype=jnp.int32)[:, None]
    flm = jnp.where(degrees >= jnp.abs(spin_arr), flm, jnp.asarray(0.0, dtype=c_dtype))
    return flm * _parity_sign_jax(spin_arr, r_dtype)


@partial(jax.jit, static_argnums=(1, 3, 4, 6))
def recursive_spherical_inverse(
    flm: Array,
    bandlimit: int,
    spin: int | Array = 0,
    sampling: SphericalSampling = "mw",
    reality: bool = False,
    precomputes: Sequence[Array] | None = None,
    lower_bandlimit: int = 0,
) -> Array:
    """Inverse spin-weighted spherical harmonic transform using Price-McEwen recursion."""
    scheme = _parse_sampling(sampling)
    spin_arr = jnp.asarray(spin, dtype=jnp.int32)
    r_dtype = _real_dtype(flm.dtype)
    c_dtype = _complex_dtype(flm.dtype)
    flm_c = flm.astype(c_dtype)

    interior_np, has_north, has_south, m_offset = _interior_polar_layout(
        bandlimit, scheme, forward=False
    )
    interior = jnp.asarray(interior_np, dtype=r_dtype)

    # Apply harmonic degree normalization.
    el_active = jnp.arange(lower_bandlimit, bandlimit, dtype=r_dtype)
    norm = jnp.sqrt((2.0 * el_active + 1.0) / (4.0 * math.pi))
    flm_scaled = flm_c.at[lower_bandlimit:].multiply(norm[:, None])

    if precomputes is None:
        tables = _compute_price_mcewen_tables(
            interior,
            bandlimit,
            spin_arr,
            lower_bandlimit=lower_bandlimit,
        )
    else:
        tables = (precomputes[0], precomputes[1], precomputes[2], precomputes[3])

    ftm = _latitudinal_step_p.bind(
        flm_scaled,
        interior,
        spin_arr,
        *tables,
        bandlimit=bandlimit,
        lower_bandlimit=lower_bandlimit,
        m_offset=m_offset,
        has_north=has_north,
        has_south=has_south,
        reality=reality,
        forward=False,
    )

    ftm = ftm * _parity_sign_jax(spin_arr, r_dtype)
    if reality:
        nphi = nphi_equiang(bandlimit, scheme)
        return jnp.real(
            jnp.fft.irfft(
                ftm[:, bandlimit - 1 + m_offset :],
                n=nphi,
                axis=-1,
                norm="forward",
            )
        )
    ftm_shifted = jnp.conj(jnp.fft.ifftshift(ftm, axes=-1))
    return jnp.conj(jnp.fft.fft(ftm_shifted, axis=-1, norm="backward"))


# ---------------------------------------------------------------------------
# Precomputed spherical harmonic kernels & transforms
# ---------------------------------------------------------------------------


def _uniform_nsamps(n_theta: int, sampling: SphericalSampling) -> int:
    match sampling:
        case "mw":
            return 2 * n_theta - 1
        case "mwss":
            return 2 * n_theta - 2
        case "dh":
            return 2 * n_theta
        case "gl":
            raise ValueError("Fourier-Risbo kernel synthesis requires uniform theta.")
        case _:
            assert_never(sampling)


def _price_mcewen_slices_numpy(
    theta: NDArray[np.float64],
    bandlimit: int,
    spin: int,
    reality: bool,
) -> NDArray[np.float64]:
    """Build the low-spin GL kernel on host, retaining one order slice at a time."""
    degrees = np.arange(bandlimit, dtype=np.int64)
    log_seeds, signs = _price_mcewen_host_seeds(
        np.log(np.cos(theta / 2)), np.log(np.sin(theta / 2)), bandlimit, degrees, spin
    )
    cpi, cp2 = _price_mcewen_ladders(bandlimit, degrees)
    tan_half = np.tan(theta / 2)[:, None]
    cot_half = 1.0 / tan_half
    width = 2 * bandlimit - 1
    order_start = bandlimit - 1 if reality else 0
    kernel = np.empty((theta.size, bandlimit, width - order_start), dtype=np.float64)

    for half in (1,) if reality else (0, 1):
        start, direction, b = (width - 1, -1, -spin) if half else (0, 1, spin)
        log_scale = log_seeds[half]
        previous = np.zeros_like(log_scale)
        current = np.zeros_like(log_scale)
        for step in range(bandlimit - 1 + half):
            column = start + direction * step
            order = bandlimit - 1 - step
            seed = (degrees == order) & (degrees >= abs(spin))
            if step:
                a = step - bandlimit
                factor = 0.5 * ((a + b) * cot_half + (b - a) * tan_half)
                next_value = cpi[step - 1] * factor * current - cp2[step - 1] * previous
                active = (degrees > order) & (degrees >= abs(spin))
                entry = np.where(seed, 1.0, np.where(active, next_value, 0.0))
            else:
                entry = np.broadcast_to(seed, log_scale.shape)
            kernel[:, :, column - order_start] = entry * signs[column] * np.exp(log_scale)

            # Rescale the two recurrence states together instead of exponentiating
            # their cumulative norms until each order is written.
            scale = np.maximum(np.abs(current), np.abs(entry))
            scale = np.where(scale > 0, scale, 1.0)
            previous, current = current / scale, entry / scale
            log_scale += np.log(scale)
    return kernel


def spin_spherical_kernel(
    bandlimit: int,
    spin: int = 0,
    reality: bool = False,
    sampling: SphericalSampling = "mw",
    forward: bool = True,
) -> np.ndarray:
    """Precompute real Wigner-d transform kernel on host for spherical transforms.

    Uses ``O(L^3 log L)`` Fourier-Risbo synthesis for uniform polar grids
    (``mw``, ``mwss``, ``dh``) across all spins ``|spin| < L``, Price-McEwen for
    ``gl`` with ``|spin| <= 6``, and vectorized Risbo for ``gl`` with ``|spin| > 6``.
    """
    scheme = _parse_sampling(sampling)
    if reality and spin != 0:
        raise ValueError("reality acceleration is valid only for spin-zero fields.")
    m_start = bandlimit - 1 if reality else 0
    m_dim = bandlimit if reality else 2 * bandlimit - 1

    if forward and scheme in ("mw", "mwss"):
        eff_scheme: SphericalSampling = "mwss"
        theta = thetas(2 * bandlimit, "mwss")
    else:
        eff_scheme = scheme
        theta = thetas(bandlimit, eff_scheme)

    n_theta = theta.shape[0]
    if bandlimit == 1:
        dl = np.ones((n_theta, 1, 1), dtype=np.float64)
    elif eff_scheme in ("mw", "mwss", "dh"):
        dl = np.zeros((n_theta, bandlimit, m_dim), dtype=np.float64)
        nsamps = _uniform_nsamps(n_theta, eff_scheme)
        delta = np.zeros((2 * bandlimit - 1, 2 * bandlimit - 1), dtype=np.float64)
        half_pi = np.asarray(0.5 * np.pi, dtype=np.float64)
        a_orders = np.arange(-(bandlimit - 1), bandlimit, dtype=np.int64)
        m_orders = a_orders[m_start:]
        phase_m = (1j) ** ((-spin - m_orders) % 4)
        phase_a = np.exp(1j * a_orders * theta[0])
        for el in range(bandlimit):
            delta = _risbo_step_numpy(delta, half_pi, bandlimit, el)
            if el < abs(spin):
                continue
            temp = (
                delta[:, m_start:]
                * delta[:, bandlimit - 1 - spin : bandlimit - spin]
                * phase_m[None, :]
                * phase_a[:, None]
            )
            evaluated = np.fft.irfft(
                temp[bandlimit - 1 :],
                n=nsamps,
                axis=0,
                norm="forward",
            )
            dl[:, el, :] = evaluated[:n_theta]
    elif abs(spin) <= MAX_RECURSIVE_SPIN:
        dl = _price_mcewen_slices_numpy(theta, bandlimit, spin, reality)
    else:
        dl = np.zeros((n_theta, bandlimit, m_dim), dtype=np.float64)
        delta_batch = np.zeros(
            (n_theta, 2 * bandlimit - 1, 2 * bandlimit - 1),
            dtype=np.float64,
        )
        for el in range(bandlimit):
            delta_batch = _risbo_step_numpy(delta_batch, theta, bandlimit, el)
            if el >= abs(spin):
                dl[:, el, :] = delta_batch[:, m_start:, bandlimit - 1 - spin]

    # Fold harmonic normalization and (for forward) quadrature weights.
    norm = np.sqrt((2.0 * np.arange(bandlimit, dtype=np.float64) + 1.0) / (4.0 * np.pi))
    dl *= norm[None, :, None]
    if abs(spin) > 0:
        dl[:, : abs(spin), :] = 0.0
    if forward:
        weights = quad_weights_transform(bandlimit, eff_scheme)
        dl *= weights[:, None, None]
    return dl


@partial(jax.jit, static_argnums=(2, 3, 4, 5))
def precomputed_spherical_forward(
    f: Array,
    kernel: Array,
    bandlimit: int,
    sampling: SphericalSampling = "mw",
    reality: bool = False,
    spin: int = 0,
) -> Array:
    """Forward spin-weighted spherical harmonic transform using a precomputed kernel."""
    scheme = _parse_sampling(sampling)
    r_dtype = _real_dtype(f.dtype)
    c_dtype = _complex_dtype(f.dtype)

    if scheme == "mw":
        f = mw_to_mwss(f, bandlimit, spin)
    if scheme in ("mw", "mwss"):
        eff_scheme: SphericalSampling = "mwss"
        f = upsample_by_two_mwss(f, bandlimit, spin)
    else:
        eff_scheme = scheme

    m_offset = 1 if eff_scheme == "mwss" else 0
    if reality:
        ftm = jnp.fft.rfft(jnp.real(f).astype(r_dtype), axis=-1, norm="backward")
        if m_offset:
            ftm = ftm[:, :-1]
    else:
        ftm = jnp.fft.fftshift(
            jnp.fft.fft(f.astype(c_dtype), axis=-1, norm="backward"),
            axes=-1,
        )[:, m_offset:]

    pos = _contract_real_kernel("tlm,tm->lm", kernel, ftm)
    if reality:
        if bandlimit > 1:
            signs = _parity_sign_jax(jnp.arange(1, bandlimit, dtype=jnp.int32), r_dtype)
            neg = jnp.flip(signs[None, :] * jnp.conj(pos[:, 1:]), axis=-1)
            flm = jnp.concatenate((neg, pos), axis=-1)
        else:
            flm = pos
    else:
        flm = pos
    return -flm if (spin & 1) else flm


@partial(jax.jit, static_argnums=(2, 3, 4, 5))
def precomputed_spherical_inverse(
    flm: Array,
    kernel: Array,
    bandlimit: int,
    sampling: SphericalSampling = "mw",
    reality: bool = False,
    spin: int = 0,
) -> Array:
    """Inverse spin-weighted spherical harmonic transform using a precomputed kernel."""
    scheme = _parse_sampling(sampling)
    c_dtype = _complex_dtype(flm.dtype)
    flm_c = flm.astype(c_dtype)
    m_offset = 1 if scheme == "mwss" else 0
    m_start = bandlimit - 1 if reality else 0

    ftm_active = _contract_real_kernel("tlm,lm->tm", kernel, flm_c[:, m_start:])
    if spin & 1:
        ftm_active = -ftm_active

    if reality:
        nphi = nphi_equiang(bandlimit, scheme)
        return jnp.real(jnp.fft.irfft(ftm_active, n=nphi, axis=-1, norm="forward"))
    if m_offset:
        pad = jnp.zeros((ftm_active.shape[0], 1), dtype=c_dtype)
        ftm = jnp.concatenate((pad, ftm_active), axis=-1)
    else:
        ftm = ftm_active
    return jnp.fft.ifft(jnp.fft.ifftshift(ftm, axes=-1), axis=-1, norm="forward")


# ---------------------------------------------------------------------------
# Precomputed & recursive Wigner-D transforms on SO(3)
# ---------------------------------------------------------------------------


def wigner_kernel(
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
    forward: bool = False,
) -> np.ndarray:
    """Precompute real Wigner-d kernel ``(2N-1, n_beta_eff, L, 2L-1)`` on host."""
    scheme = _parse_sampling(sampling)
    n_dim = 2 * directional_bandlimit - 1
    if forward and scheme in ("mw", "mwss"):
        eff_scheme: SphericalSampling = "mwss"
        theta = thetas(2 * bandlimit, "mwss")
    else:
        eff_scheme = scheme
        theta = thetas(bandlimit, eff_scheme)

    n_theta = theta.shape[0]
    if bandlimit == 1:
        dl = np.ones((1, n_theta, 1, 1), dtype=np.float64)
    else:
        use_fft = eff_scheme in ("mw", "mwss", "dh") and directional_bandlimit <= int(
            bandlimit / math.log(bandlimit)
        )
        n_orders = np.arange(
            -(directional_bandlimit - 1),
            directional_bandlimit,
            dtype=np.int64,
        )
        dl = np.zeros((n_dim, n_theta, bandlimit, 2 * bandlimit - 1), dtype=np.float64)
        if use_fft:
            nsamps = _uniform_nsamps(n_theta, eff_scheme)
            delta = np.zeros(
                (2 * bandlimit - 1, 2 * bandlimit - 1),
                dtype=np.float64,
            )
            half_pi = np.asarray(0.5 * np.pi, dtype=np.float64)
            m_orders = np.arange(-(bandlimit - 1), bandlimit, dtype=np.int64)
            phase_m = (1j) ** ((-m_orders) % 4)
            phase_n = (1j) ** (n_orders % 4)
            phase_a = np.exp(1j * m_orders * theta[0])
            for el in range(bandlimit):
                delta = _risbo_step_numpy(delta, half_pi, bandlimit, el)
                temp = (
                    delta[:, :, None]
                    * delta[:, None, bandlimit - 1 + n_orders]
                    * phase_m[None, :, None]
                    * phase_n[None, None, :]
                    * phase_a[:, None, None]
                )
                evaluated = np.fft.irfft(
                    temp[bandlimit - 1 :],
                    n=nsamps,
                    axis=0,
                    norm="forward",
                )
                dl[:, :, el, :] = np.moveaxis(evaluated[:n_theta], -1, 0)
        else:
            delta_batch = np.zeros(
                (n_theta, 2 * bandlimit - 1, 2 * bandlimit - 1),
                dtype=np.float64,
            )
            for el in range(bandlimit):
                delta_batch = _risbo_step_numpy(delta_batch, theta, bandlimit, el)
                dl[:, :, el, :] = np.moveaxis(
                    delta_batch[:, :, bandlimit - 1 + n_orders],
                    -1,
                    0,
                )

    if forward:
        weights = quad_weights_transform(bandlimit, eff_scheme)
        dl *= weights[None, :, None, None] * (2.0 * np.pi / n_dim)
    else:
        norm = (2.0 * np.arange(bandlimit, dtype=np.float64) + 1.0) / (
            8.0 * np.pi * np.pi
        )
        dl *= norm[None, None, :, None]
    return dl


@partial(jax.jit, static_argnums=(2, 3, 4))
def precomputed_wigner_forward(
    f: Array,
    kernel: Array,
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
) -> Array:
    """Forward complex Wigner-D transform on SO(3) using a precomputed kernel."""
    scheme = _parse_sampling(sampling)
    c_dtype = _complex_dtype(f.dtype)
    fban = jnp.fft.fftshift(
        jnp.fft.fft(f.astype(c_dtype), axis=-3, norm="backward"),
        axes=-3,
    )
    spins = -jnp.arange(
        -(directional_bandlimit - 1),
        directional_bandlimit,
        dtype=jnp.int32,
    )
    if scheme == "mw":
        fban = mw_to_mwss(fban, bandlimit, spins)
    if scheme in ("mw", "mwss"):
        eff_scheme: SphericalSampling = "mwss"
        fban = upsample_by_two_mwss(fban, bandlimit, spins)
    else:
        eff_scheme = scheme

    m_offset = 1 if eff_scheme == "mwss" else 0
    fban = jnp.fft.fftshift(
        jnp.fft.fft(fban, axis=-1, norm="backward"),
        axes=-1,
    )[:, :, m_offset:]
    return _contract_real_kernel("ntlm,ntm->nlm", kernel, fban)


@partial(jax.jit, static_argnums=(2, 3, 4))
def precomputed_wigner_inverse(
    flmn: Array,
    kernel: Array,
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
) -> Array:
    """Inverse complex Wigner-D transform on SO(3) using a precomputed kernel."""
    del directional_bandlimit
    scheme = _parse_sampling(sampling)
    c_dtype = _complex_dtype(flmn.dtype)
    flmn_c = flmn.astype(c_dtype)
    m_offset = 1 if scheme == "mwss" else 0

    fnab_active = _contract_real_kernel("ntlm,nlm->ntm", kernel, flmn_c)
    if m_offset:
        pad = jnp.zeros((fnab_active.shape[0], fnab_active.shape[1], 1), dtype=c_dtype)
        fnab = jnp.concatenate((pad, fnab_active), axis=-1)
    else:
        fnab = fnab_active
    fnab_shifted = jnp.conj(jnp.fft.ifftshift(fnab, axes=(-1, -3)))
    return jnp.conj(jnp.fft.fft2(fnab_shifted, axes=(-1, -3), norm="backward"))


@partial(jax.jit, static_argnums=(1, 2, 3, 5))
def recursive_wigner_forward(
    f: Array,
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
    precomputes: Sequence[Array] | None = None,
    lower_bandlimit: int = 0,
) -> Array:
    """Forward complex Wigner-D transform on SO(3) using Price-McEwen recursion."""
    scheme = _parse_sampling(sampling)
    r_dtype = _real_dtype(f.dtype)
    c_dtype = _complex_dtype(f.dtype)
    if precomputes is None:
        tables = generate_wigner_precomputes(
            bandlimit,
            directional_bandlimit,
            scheme,
            forward=True,
            lower_bandlimit=lower_bandlimit,
        )
    else:
        tables = (precomputes[0], precomputes[1], precomputes[2], precomputes[3])

    n_dim = 2 * directional_bandlimit - 1
    fban = jnp.fft.fftshift(
        jnp.fft.fft(f.astype(c_dtype), axis=0, norm="backward"),
        axes=0,
    ) * jnp.asarray(2.0 * math.pi / n_dim, dtype=r_dtype)
    orders_n = jnp.arange(
        -(directional_bandlimit - 1),
        directional_bandlimit,
        dtype=jnp.int32,
    )
    cpi_shared = tables[2]
    cp2_shared = tables[3]

    def _one_order(
        slice_f: Array,
        order_n: Array,
        lrenorm_n: Array,
        vsign_n: Array,
    ) -> Array:
        coeffs = recursive_spherical_forward(
            slice_f,
            bandlimit,
            -order_n,
            scheme,
            False,
            (lrenorm_n, vsign_n, cpi_shared, cp2_shared),
            lower_bandlimit,
        )
        return _parity_sign_jax(order_n, r_dtype) * coeffs

    flmn = jax.vmap(_one_order, in_axes=(0, 0, 0, 0))(
        fban, orders_n, tables[0], tables[1]
    )
    el_active = jnp.arange(lower_bandlimit, bandlimit, dtype=r_dtype)
    degree_scale = jnp.sqrt(4.0 * math.pi / (2.0 * el_active + 1.0))
    return flmn.at[:, lower_bandlimit:].multiply(degree_scale[None, :, None])


@partial(jax.jit, static_argnums=(1, 2, 3, 5))
def recursive_wigner_inverse(
    flmn: Array,
    bandlimit: int,
    directional_bandlimit: int,
    sampling: SphericalSampling = "mw",
    precomputes: Sequence[Array] | None = None,
    lower_bandlimit: int = 0,
) -> Array:
    """Inverse complex Wigner-D transform on SO(3) using Price-McEwen recursion."""
    scheme = _parse_sampling(sampling)
    r_dtype = _real_dtype(flmn.dtype)
    c_dtype = _complex_dtype(flmn.dtype)
    if precomputes is None:
        tables = generate_wigner_precomputes(
            bandlimit,
            directional_bandlimit,
            scheme,
            forward=False,
            lower_bandlimit=lower_bandlimit,
        )
    else:
        tables = (precomputes[0], precomputes[1], precomputes[2], precomputes[3])

    el_active = jnp.arange(lower_bandlimit, bandlimit, dtype=r_dtype)
    degree_scale = jnp.sqrt((2.0 * el_active + 1.0) / (16.0 * math.pi**3))
    flmn_scaled = (
        flmn.astype(c_dtype).at[:, lower_bandlimit:].multiply(degree_scale[None, :, None])
    )
    orders_n = jnp.arange(
        -(directional_bandlimit - 1),
        directional_bandlimit,
        dtype=jnp.int32,
    )
    cpi_shared = tables[2]
    cp2_shared = tables[3]

    def _one_order(
        slice_flm: Array,
        order_n: Array,
        lrenorm_n: Array,
        vsign_n: Array,
    ) -> Array:
        values = recursive_spherical_inverse(
            slice_flm,
            bandlimit,
            -order_n,
            scheme,
            False,
            (lrenorm_n, vsign_n, cpi_shared, cp2_shared),
            lower_bandlimit,
        )
        return _parity_sign_jax(order_n, r_dtype) * values

    fban = jax.vmap(_one_order, in_axes=(0, 0, 0, 0))(
        flmn_scaled, orders_n, tables[0], tables[1]
    )
    return jnp.fft.ifft(jnp.fft.ifftshift(fban, axes=0), axis=0, norm="forward")


__all__ = [
    "SphericalSampling",
    "f_shape",
    "flm_shape",
    "flmn_shape",
    "fold_price_mcewen_slices",
    "generate_spherical_precomputes",
    "generate_wigner_precomputes",
    "mw_to_mwss",
    "nphi_equiang",
    "ntheta",
    "phis_equiang",
    "precomputed_spherical_forward",
    "precomputed_spherical_inverse",
    "precomputed_wigner_forward",
    "precomputed_wigner_inverse",
    "price_mcewen_slices",
    "quad_weights",
    "quad_weights_transform",
    "recursive_precompute_bytes",
    "recursive_spherical_forward",
    "recursive_spherical_inverse",
    "recursive_wigner_forward",
    "recursive_wigner_inverse",
    "risbo_wigner_d_full",
    "so3_f_shape",
    "spin_spherical_kernel",
    "thetas",
    "upsample_by_two_mwss",
    "wigner_kernel",
]
