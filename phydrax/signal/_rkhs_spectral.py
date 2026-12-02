#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Separable 1D–3D RKHS spectral estimation with fixed-capacity Matching Pursuit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import HermitianSpectrum
from ..typing import (
    Bool,
    checked,
    Complex,
    Dim,
    Float,
    Float64,
    Identifier,
    Int32,
    Scalar,
    Size,
    VariadicDim,
)
from ._windows import blackman_harris_window


class _ObsDims(VariadicDim):
    """Separable 1D–3D observation grid axes."""


class _ModeDim(Dim):
    """Retained separable RKHS eigenmode count."""


class _AtomDim(Dim):
    """Fixed-capacity Matching Pursuit atom slots."""


class _AxisDim(Dim):
    """Number of separable spectral dimensions (1, 2, or 3)."""


def _positive_shape(values: Sequence[int], name: str, /) -> tuple[int, ...]:
    resolved = tuple(positive_integer(size, name) for size in values)
    if not 1 <= len(resolved) <= 3:
        raise ValueError(f"{name} must have length 1, 2, or 3; got {len(resolved)}.")
    return resolved


def _axis_slepian_modes(
    obs_size: int,
    grid_size: int,
    bandwidth: float,
    max_rank: int,
    energy_threshold: float,
    /,
) -> tuple[Array, Array, Array]:
    """Compute retained Slepian eigenmodes and cross-atom deflation table for one axis."""
    idx = np.arange(obs_size, dtype=np.float64)
    diff = idx[:, None] - idx[None, :]
    # Exact bandlimited kernel K(n, n') = 2W * sinc(2W * (n - n')).
    kernel = (2.0 * bandwidth) * np.sinc((2.0 * bandwidth) * diff)
    spectrum = HermitianSpectrum(jnp.asarray(kernel, dtype=jnp.float64))
    # Sort descending by eigenvalue on host preparation.
    evals_all = np.asarray(spectrum.eigenvalues, dtype=np.float64)[::-1]
    evecs_all = np.asarray(spectrum.eigenvectors, dtype=np.float64)[:, ::-1].T
    evals_pos = np.maximum(evals_all, 0.0)
    total_energy = float(np.sum(evals_pos))
    if total_energy <= 0.0:
        raise ValueError("RKHS kernel matrix has nonpositive trace.")
    cumulative = np.cumsum(evals_pos) / total_energy
    threshold_rank = int(np.searchsorted(cumulative, energy_threshold)) + 1
    positive_count = int(np.sum(evals_pos > 1.0e-14 * evals_pos[0]))
    rank = max(1, min(max_rank, obs_size, max(1, positive_count), threshold_rank))
    evals = evals_pos[:rank].copy()
    evecs = evecs_all[:rank, :].copy()

    # Cross-atom correlation table G[dm, r, r'] = FFT_M(u_r * u_{r'})[dm].
    products = evecs[:, None, :] * evecs[None, :, :]  # (R, R, N)
    deflation = np.fft.fft(products, n=grid_size, axis=-1)  # (R, R, M)
    deflation = np.moveaxis(deflation, -1, 0)  # (M, R, R)
    return (
        jnp.asarray(evals, dtype=jnp.float64),
        jnp.asarray(evecs, dtype=jnp.float64),
        jnp.asarray(deflation, dtype=jnp.complex128),
    )


def _outer_product_modes(arrays: tuple[Array, ...], /) -> Array:
    """Build flattened Kronecker product over 1, 2, or 3 axis arrays."""
    ndim = len(arrays)
    if ndim == 1:
        return arrays[0]
    if ndim == 2:
        a0, a1 = arrays
        if a0.ndim == 1:
            return (a0[:, None] * a1[None, :]).reshape((-1,))
        return (a0[:, None, :, None] * a1[None, :, None, :]).reshape(
            (-1, a0.shape[1], a1.shape[1])
        )
    a0, a1, a2 = arrays
    if a0.ndim == 1:
        return (a0[:, None, None] * a1[None, :, None] * a2[None, None, :]).reshape((-1,))
    return (
        a0[:, None, None, :, None, None]
        * a1[None, :, None, None, :, None]
        * a2[None, None, :, None, None, :]
    ).reshape((-1, a0.shape[1], a1.shape[1], a2.shape[1]))


@final
class RKHSSpectralPlan(StrictModule, NonTrainableState):
    """Static plan for separable 1D–3D RKHS spectral estimation and Matching Pursuit."""

    observation_shape: tuple[int, ...] = eqx.field(static=True)
    grid_shape: tuple[int, ...] = eqx.field(static=True)
    bandwidths: tuple[float, ...] = eqx.field(static=True)
    max_ranks: tuple[int, ...] = eqx.field(static=True)
    energy_threshold: float = eqx.field(static=True)
    max_atoms: int = eqx.field(static=True)
    stopping_snr: float = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        observation_shape: Sequence[int],
        /,
        *,
        grid_shape: Sequence[int] | None = None,
        bandwidths: Sequence[float] | None = None,
        max_ranks: Sequence[int] | None = None,
        energy_threshold: float = 0.9999,
        max_atoms: int = 8,
        stopping_snr: float = 3.0,
        relative_tolerance: float = 1.0e-10,
    ) -> None:
        obs = _positive_shape(observation_shape, "observation_shape")
        ndim = len(obs)
        grid = (
            tuple(2 * size for size in obs)
            if grid_shape is None
            else _positive_shape(grid_shape, "grid_shape")
        )
        if len(grid) != ndim:
            raise ValueError("grid_shape must match observation_shape rank.")
        for axis_idx, (n_obs, n_grid) in enumerate(zip(obs, grid, strict=True)):
            if n_grid < n_obs:
                raise ValueError(
                    f"grid_shape[{axis_idx}] ({n_grid}) must be >= observation_shape[{axis_idx}] ({n_obs})."
                )
        bw = (
            tuple(0.5 / size for size in grid)
            if bandwidths is None
            else tuple(positive_finite_float(val, "bandwidths") for val in bandwidths)
        )
        if len(bw) != ndim or any(val > 0.5 for val in bw):
            raise ValueError("bandwidths must match rank and lie in (0, 0.5].")
        ranks = (
            tuple(min(4, size) for size in obs)
            if max_ranks is None
            else tuple(positive_integer(val, "max_ranks") for val in max_ranks)
        )
        if len(ranks) != ndim:
            raise ValueError("max_ranks must match observation_shape rank.")
        ranks = tuple(min(r, n) for r, n in zip(ranks, obs, strict=True))
        thresh = finite_real_scalar(energy_threshold, "energy_threshold")
        if not 0.0 < thresh <= 1.0:
            raise ValueError("energy_threshold must lie in (0, 1].")
        atoms = positive_integer(max_atoms, "max_atoms")
        snr = finite_real_scalar(stopping_snr, "stopping_snr")
        if snr < 0.0:
            raise ValueError("stopping_snr must be finite and nonnegative.")
        rel_tol = finite_real_scalar(relative_tolerance, "relative_tolerance")
        if rel_tol < 0.0:
            raise ValueError("relative_tolerance must be finite and nonnegative.")

        self.observation_shape = obs
        self.grid_shape = grid
        self.bandwidths = bw
        self.max_ranks = ranks
        self.energy_threshold = thresh
        self.max_atoms = atoms
        self.stopping_snr = snr
        self.relative_tolerance = rel_tol
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rkhs-spectral-plan",
                "observation_shape": obs,
                "grid_shape": grid,
                "bandwidths": bw,
                "max_ranks": ranks,
                "energy_threshold": thresh,
                "max_atoms": atoms,
                "stopping_snr": snr,
                "relative_tolerance": rel_tol,
            }
        )


@final
class PreparedRKHSSpectral(StrictModule, NonTrainableState):
    """Precomputed separable Slepian eigenmodes and cross-atom deflation tables."""

    __strict_contract__ = True

    plan: RKHSSpectralPlan
    ranks: tuple[int, ...] = eqx.field(static=True)
    total_modes: Size[_ModeDim] = eqx.field(static=True)
    mode_eigenvalues: Float64[_ModeDim]
    mode_tapers: Float64[_ModeDim, _ObsDims]
    noise_window: Float64[_ObsDims]
    axis_eigenvalues: tuple[Array, ...]
    axis_eigenvectors: tuple[Array, ...]
    deflation_tables: tuple[Array, ...]
    prepared_id: Identifier = eqx.field(static=True)


@final
class RKHSSpectralResult(StrictModule, NonTrainableState):
    """Estimated sparse RKHS spectral atoms, denoised field, and residual evidence."""

    __strict_contract__ = True

    reconstructed: Complex[_ObsDims]
    atom_indices: Int32[_AtomDim, _AxisDim]
    atom_frequencies: Float[_AtomDim, _AxisDim]
    atom_coefficients: Complex[_AtomDim, _ModeDim]
    atom_active: Bool[_AtomDim]
    active_atom_count: Int32[Scalar]
    noise_variance: Float[Scalar]
    residual_norm: Float[Scalar]
    relative_residual: Float[Scalar]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)
    prepared_id: Identifier = eqx.field(static=True)


@checked
def prepare_rkhs_spectral(plan: RKHSSpectralPlan, /) -> PreparedRKHSSpectral:
    """Precompute separable Slepian kernel eigenmodes and cross-atom deflation tables."""
    axis_evals: list[Array] = []
    axis_evecs: list[Array] = []
    tables: list[Array] = []
    ranks: list[int] = []
    for n_obs, n_grid, bw, max_r in zip(
        plan.observation_shape,
        plan.grid_shape,
        plan.bandwidths,
        plan.max_ranks,
        strict=True,
    ):
        evals, evecs, deflation = _axis_slepian_modes(
            n_obs, n_grid, bw, max_r, plan.energy_threshold
        )
        axis_evals.append(evals)
        axis_evecs.append(evecs)
        tables.append(deflation)
        ranks.append(evals.shape[0])

    eval_tuple = tuple(axis_evals)
    evec_tuple = tuple(axis_evecs)
    table_tuple = tuple(tables)
    rank_tuple = tuple(ranks)
    mode_evals = _outer_product_modes(eval_tuple)
    mode_tapers = _outer_product_modes(evec_tuple)
    noise_axes = tuple(
        blackman_harris_window(
            size, periodic=False, normalization="unit-energy", dtype=jnp.float64
        )
        for size in plan.observation_shape
    )
    if len(noise_axes) == 1:
        noise_window = noise_axes[0]
    elif len(noise_axes) == 2:
        noise_window = noise_axes[0][:, None] * noise_axes[1][None, :]
    else:
        noise_window = (
            noise_axes[0][:, None, None]
            * noise_axes[1][None, :, None]
            * noise_axes[2][None, None, :]
        )
    total_modes = mode_evals.shape[0]
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-rkhs-spectral",
            "plan_id": plan.plan_id,
            "ranks": rank_tuple,
        }
    )
    return PreparedRKHSSpectral(
        plan=plan,
        ranks=rank_tuple,
        total_modes=total_modes,
        mode_eigenvalues=mode_evals,
        mode_tapers=mode_tapers,
        noise_window=noise_window,
        axis_eigenvalues=eval_tuple,
        axis_eigenvectors=evec_tuple,
        deflation_tables=table_tuple,
        prepared_id=prepared_id,
    )


def _deflate_projection(
    weights_flat: Array,
    grid_index: Array,
    prepared: PreparedRKHSSpectral,
    /,
) -> Array:
    """Compute cross-atom residual update across the full spectral grid via mode-d contractions."""
    ranks = prepared.ranks
    grid_shape = prepared.plan.grid_shape
    weights = weights_flat.reshape(ranks)
    shifted = tuple(
        prepared.deflation_tables[d].astype(weights_flat.dtype)[
            (jnp.arange(grid_shape[d], dtype=jnp.int32) - grid_index[d]) % grid_shape[d]
        ]
        for d in range(len(ranks))
    )
    if len(ranks) == 1:
        delta = ein.contract("mij,j->im", shifted[0], weights)
        return delta.reshape((prepared.total_modes, *grid_shape))
    if len(ranks) == 2:
        t0 = ein.contract("mij,jk->imk", shifted[0], weights)
        delta = ein.contract("nkl,iml->ikmn", shifted[1], t0)
        return delta.reshape((prepared.total_modes, *grid_shape))
    t0 = ein.contract("mij,jkl->imkl", shifted[0], weights)
    t1 = ein.contract("nkp,impl->ikmnl", shifted[1], t0)
    delta = ein.contract("olq,ikmnq->iklmno", shifted[2], t1)
    return delta.reshape((prepared.total_modes, *grid_shape))


def _synthesize_atoms(
    atom_indices: Array,
    atom_coefficients: Array,
    atom_active: Array,
    prepared: PreparedRKHSSpectral,
    /,
) -> Array:
    """Synthesize denoised observation field from selected RKHS atoms."""
    ranks = prepared.ranks
    obs_shape = prepared.plan.observation_shape
    grid_shape = prepared.plan.grid_shape
    complex_dtype = atom_coefficients.dtype
    real_dtype = atom_coefficients.real.dtype
    two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)

    def _one_atom(idx: Array, coeff: Array, active: Array) -> Array:
        basis: list[Array] = []
        for d in range(len(ranks)):
            n = jnp.arange(obs_shape[d], dtype=real_dtype)
            freq = idx[d].astype(real_dtype) / jnp.asarray(
                float(grid_shape[d]), dtype=real_dtype
            )
            angle = two_pi * freq * n
            phasor = jax.lax.complex(jnp.cos(angle), jnp.sin(angle))
            evec = prepared.axis_eigenvectors[d].astype(real_dtype).astype(complex_dtype)
            basis.append(evec * phasor[None, :])
        w = coeff.reshape(ranks)
        if len(ranks) == 1:
            field = ein.contract("i,in->n", w, basis[0])
        elif len(ranks) == 2:
            field = ein.contract("ij,im,jn->mn", w, basis[0], basis[1])
        else:
            field = ein.contract("ijk,il,jm,kn->lmn", w, basis[0], basis[1], basis[2])
        zero = jnp.zeros_like(field)
        return jnp.where(active, field, zero)

    atoms = jax.vmap(_one_atom)(atom_indices, atom_coefficients, atom_active)
    return jnp.sum(atoms, axis=0)


def _estimate_noise_floor(
    obs_complex: Array,
    prepared: PreparedRKHSSpectral,
    noise_variance: ArrayLike | None,
    quiet_mask: ArrayLike | None,
    /,
) -> Array:
    real_dtype = obs_complex.real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    if noise_variance is not None:
        n0 = jnp.asarray(noise_variance, dtype=real_dtype)
        if n0.ndim != 0:
            raise ValueError("noise_variance must be a scalar.")
        return eqx.error_if(
            n0,
            ~jnp.isfinite(n0) | (n0 < zero),
            "noise_variance must be finite and nonnegative.",
        )
    # Unit-energy Blackman–Harris projection suppresses strong-tone sidelobes by 92 dB
    # while preserving exact Exp(1) white-noise power statistics in quiet bins.
    window = prepared.noise_window.astype(real_dtype).astype(obs_complex.dtype)
    quiet_fft = jnp.fft.fftn(obs_complex * window, s=prepared.plan.grid_shape)
    quiet_power = jnp.real(quiet_fft * jnp.conj(quiet_fft)).astype(real_dtype)
    if quiet_mask is not None:
        mask = jnp.asarray(quiet_mask, dtype=jnp.bool_)
        if mask.shape != prepared.plan.grid_shape:
            raise ValueError(
                f"quiet_mask must have shape {prepared.plan.grid_shape}; got {mask.shape}."
            )
        count = jnp.sum(mask).astype(real_dtype)
        count = eqx.error_if(
            count, count == zero, "quiet_mask must select at least one bin."
        )
        return jnp.sum(jnp.where(mask, quiet_power, zero)) / count
    median_power = jnp.median(quiet_power).astype(real_dtype)
    ln2 = jnp.asarray(math.log(2.0), dtype=real_dtype)
    return jnp.maximum(median_power / ln2, zero)


def _run_matching_pursuit(
    projection: Array,
    noise_floor: Array,
    prepared: PreparedRKHSSpectral,
    /,
) -> tuple[Array, Array, Array]:
    plan = prepared.plan
    grid_shape = plan.grid_shape
    ndim = len(grid_shape)
    real_dtype = projection.real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    evals = prepared.mode_eigenvalues.astype(real_dtype)
    eval_sum = jnp.sum(evals)
    total_modes_f = jnp.asarray(float(prepared.total_modes), dtype=real_dtype)
    initial_peak = jnp.max(
        jnp.sum(jnp.real(projection * jnp.conj(projection)), axis=0)
    ).astype(real_dtype)
    # Below the noise contribution every Wiener gain is zero, regardless of the
    # user-selected stopping SNR, so no atom can reduce the residual.
    noise_stop = (
        jnp.asarray(max(plan.stopping_snr, 1.0), dtype=real_dtype)
        * total_modes_f
        * noise_floor
    )
    rel_stop = jnp.asarray(plan.relative_tolerance, dtype=real_dtype) * initial_peak
    threshold = jnp.maximum(noise_stop, rel_stop)

    grid_strides_np = np.cumprod((1, *grid_shape[:0:-1]))[::-1]
    grid_strides = jnp.asarray(grid_strides_np, dtype=jnp.int32)
    grid_sizes = jnp.asarray(grid_shape, dtype=jnp.int32)

    def _step(
        carry: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        residual_proj, still_running = carry
        # Exact L2 residual reduction over orthonormal mode block at each grid cell.
        energy = jnp.sum(
            jnp.real(residual_proj * jnp.conj(residual_proj)), axis=0
        ).astype(real_dtype)
        flat_energy = energy.reshape((-1,))
        flat_idx = jnp.argmax(flat_energy).astype(jnp.int32)
        peak_energy = flat_energy[flat_idx]
        multi_idx = (flat_idx // grid_strides) % grid_sizes

        active = still_running & (peak_energy > threshold) & (peak_energy > zero)
        flat_proj = residual_proj.reshape((prepared.total_modes, -1))
        coeff_raw = flat_proj[:, flat_idx]

        # Wiener shrinkage per eigenmode: g_r = (lambda_r * S_hat) / (lambda_r * S_hat + N0).
        psd_est = jnp.maximum(
            (peak_energy - total_modes_f * noise_floor) / eval_sum,
            zero,
        )
        signal_term = evals * psd_est
        denom = signal_term + noise_floor
        safe_denom = jnp.where(denom > zero, denom, one)
        wiener_gain = jnp.where(
            noise_floor <= zero,
            one,
            jnp.where(denom > zero, signal_term / safe_denom, zero),
        )
        weights = jnp.where(
            active,
            coeff_raw * wiener_gain.astype(coeff_raw.dtype),
            jnp.zeros_like(coeff_raw),
        )
        deflation = _deflate_projection(weights, multi_idx, prepared)
        updated_proj = jnp.where(active, residual_proj - deflation, residual_proj)
        return (updated_proj, active), (multi_idx, weights, active)

    init_running = jnp.asarray(True, dtype=jnp.bool_)
    _, (indices, coeffs, active_mask) = jax.lax.scan(
        _step,
        (projection, init_running),
        None,
        length=plan.max_atoms,
    )
    if ndim == 1:
        indices = indices.reshape((plan.max_atoms, 1))
    return indices, coeffs, active_mask


def estimate_rkhs_spectrum(
    prepared_or_plan: PreparedRKHSSpectral | RKHSSpectralPlan,
    observations: ArrayLike,
    /,
    *,
    noise_variance: ArrayLike | None = None,
    quiet_mask: ArrayLike | None = None,
) -> RKHSSpectralResult:
    """Estimate sparse separable 1D–3D RKHS spectral field via Matching Pursuit."""
    if isinstance(prepared_or_plan, RKHSSpectralPlan):
        prepared = prepare_rkhs_spectral(prepared_or_plan)
    elif isinstance(prepared_or_plan, PreparedRKHSSpectral):
        prepared = prepared_or_plan
    else:
        raise TypeError(
            "prepared_or_plan must be a PreparedRKHSSpectral or RKHSSpectralPlan."
        )

    obs = jnp.asarray(observations)
    if obs.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("observations must be numeric, not bool.")
    if not jnp.issubdtype(obs.dtype, jnp.inexact):
        obs = obs.astype(jnp.float64)
    if obs.shape != prepared.plan.observation_shape:
        raise ValueError(
            f"observations must have shape {prepared.plan.observation_shape}; got {obs.shape}."
        )

    real_dtype = obs.real.dtype
    complex_dtype = (
        jnp.dtype(jnp.complex128)
        if real_dtype == jnp.dtype(jnp.float64)
        else jnp.dtype(jnp.complex64)
    )
    obs_complex = obs.astype(complex_dtype)
    tapers = prepared.mode_tapers.astype(real_dtype).astype(complex_dtype)
    fft_axes = tuple(range(1, obs.ndim + 1))
    projection = jnp.fft.fftn(
        tapers * obs_complex[None, ...],
        s=prepared.plan.grid_shape,
        axes=fft_axes,
    )

    noise_floor = _estimate_noise_floor(obs_complex, prepared, noise_variance, quiet_mask)
    atom_indices, atom_coeffs, atom_active = _run_matching_pursuit(
        projection, noise_floor, prepared
    )

    reconstructed = _synthesize_atoms(atom_indices, atom_coeffs, atom_active, prepared)
    residual = obs_complex - reconstructed
    obs_norm = jnp.sqrt(jnp.sum(jnp.real(obs_complex * jnp.conj(obs_complex)))).astype(
        real_dtype
    )
    res_norm = jnp.sqrt(jnp.sum(jnp.real(residual * jnp.conj(residual)))).astype(
        real_dtype
    )
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    safe_obs_norm = jnp.where(obs_norm > zero, obs_norm, one)
    rel_res = jnp.where(obs_norm > zero, res_norm / safe_obs_norm, zero)

    grid_sizes = jnp.asarray(prepared.plan.grid_shape, dtype=real_dtype)
    atom_freqs = atom_indices.astype(real_dtype) / grid_sizes[None, :]
    active_count = jnp.sum(atom_active, dtype=jnp.int32)
    successful = (
        jnp.all(jnp.isfinite(obs_complex))
        & jnp.all(jnp.isfinite(reconstructed))
        & jnp.isfinite(noise_floor)
    )
    return RKHSSpectralResult(
        reconstructed=reconstructed,
        atom_indices=atom_indices,
        atom_frequencies=atom_freqs,
        atom_coefficients=atom_coeffs,
        atom_active=atom_active,
        active_atom_count=active_count,
        noise_variance=noise_floor,
        residual_norm=res_norm,
        relative_residual=rel_res,
        successful=successful,
        plan_id=prepared.plan.plan_id,
        prepared_id=prepared.prepared_id,
    )


__all__ = [
    "PreparedRKHSSpectral",
    "RKHSSpectralPlan",
    "RKHSSpectralResult",
    "estimate_rkhs_spectrum",
    "prepare_rkhs_spectral",
]
