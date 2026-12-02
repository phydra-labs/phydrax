#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Virtual MIMO demultiplexing and device-sparse array DOA spectral estimation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import (
    DenseLinearOperator,
    DenseQR,
    FailurePolicy,
    HermitianSpectrum,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSystem,
    shrink_covariance,
    ShrinkageEstimatorKind,
    solve,
    TriangularLinearOperator,
)
from ..linalg.eigen import schur_eigensolve, SchurEigenproblem, SchurSolvePolicy
from ..signal._advanced import sample_covariance_matrix
from ..typing import (
    Bool,
    Complex,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    Scalar,
    VariadicDim,
)


type MIMOMultiplexing = Literal["tdm", "ddm"]
type DOAMethod = Literal[
    "bartlett", "mvdr", "music", "root-music", "esprit-1d", "esprit-2d"
]


class _ElementDim(Dim):
    """Effective array element count."""


class _GridDim(Dim):
    """Spatial scan grid count."""


class _SourceDim(Dim):
    """Fixed-capacity source angle slots."""


class _BatchDims(VariadicDim):
    """Leading batch axes for sparse-detection DOA estimation."""


class _ConstraintDim(Dim):
    """Linear constraint count for LCMV beamforming."""


def _as_complex_array(values: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(values)
    if arr.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be numeric, not bool.")
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = arr.astype(jnp.float64)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        return arr
    return arr.astype(
        jnp.complex128 if arr.dtype == jnp.dtype(jnp.float64) else jnp.complex64
    )


def ula_steering_matrix(
    angles_rad: ArrayLike,
    num_elements: int,
    /,
    *,
    element_spacing_wavelengths: float = 0.5,
) -> Array:
    """Return ULA steering matrix ``A`` of shape ``(num_elements, num_angles)``."""
    count = positive_integer(num_elements, "num_elements")
    spacing = positive_finite_float(
        element_spacing_wavelengths, "element_spacing_wavelengths"
    )
    angles = jnp.asarray(angles_rad)
    if angles.ndim != 1 or angles.shape[0] == 0:
        raise ValueError("angles_rad must be a nonempty 1D array.")
    if jnp.issubdtype(angles.dtype, jnp.complexfloating):
        raise TypeError("angles_rad must be real-valued.")
    if not jnp.issubdtype(angles.dtype, jnp.floating):
        angles = angles.astype(jnp.float64)
    dtype = angles.dtype
    two_pi_d = jnp.asarray(2.0 * math.pi * spacing, dtype=dtype)
    idx = jnp.arange(count, dtype=dtype)[:, None]
    phase = two_pi_d * idx * jnp.sin(angles)[None, :]
    return jax.lax.complex(jnp.cos(phase), jnp.sin(phase))


def ura_steering_matrix(
    azimuths_rad: ArrayLike,
    elevations_rad: ArrayLike,
    num_x: int,
    num_y: int,
    /,
    *,
    spacing_x_wavelengths: float = 0.5,
    spacing_y_wavelengths: float = 0.5,
) -> Array:
    """Return flattened row-major URA steering vectors ``(num_x * num_y, num_points)``."""
    nx = positive_integer(num_x, "num_x")
    ny = positive_integer(num_y, "num_y")
    dx = positive_finite_float(spacing_x_wavelengths, "spacing_x_wavelengths")
    dy = positive_finite_float(spacing_y_wavelengths, "spacing_y_wavelengths")
    az = jnp.asarray(azimuths_rad)
    el = jnp.asarray(elevations_rad)
    if az.shape != el.shape or az.ndim != 1 or az.shape[0] == 0:
        raise ValueError("azimuths_rad and elevations_rad must be matching 1D arrays.")
    dtype = jnp.result_type(az.dtype, el.dtype, jnp.float32)
    az_f = az.astype(dtype)
    el_f = el.astype(dtype)
    ux = jnp.cos(el_f) * jnp.sin(az_f)
    uy = jnp.sin(el_f)
    two_pi = jnp.asarray(2.0 * math.pi, dtype=dtype)
    ix = jnp.arange(nx, dtype=dtype)[:, None, None]
    iy = jnp.arange(ny, dtype=dtype)[None, :, None]
    phase = two_pi * (
        jnp.asarray(dx, dtype=dtype) * ix * ux[None, None, :]
        + jnp.asarray(dy, dtype=dtype) * iy * uy[None, None, :]
    )
    return jax.lax.complex(jnp.cos(phase), jnp.sin(phase)).reshape((nx * ny, az.shape[0]))


@final
class VirtualMIMOPlan(StrictModule, NonTrainableState):
    """TDM and FMCW DDM virtual MIMO aperture synthesis and Doppler compensation."""

    multiplexing: MIMOMultiplexing = eqx.field(static=True)
    num_tx: int = eqx.field(static=True)
    num_rx: int = eqx.field(static=True)
    tx_sequence: tuple[int, ...] = eqx.field(static=True)
    code_phase_cycles: tuple[float, ...] = eqx.field(static=True)
    tx_positions: Array
    rx_positions: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        multiplexing: MIMOMultiplexing = "tdm",
        tx_positions: ArrayLike,
        rx_positions: ArrayLike,
        tx_sequence: Sequence[int] | None = None,
        code_phase_cycles: Sequence[float] | None = None,
    ) -> None:
        mode = parse(multiplexing, MIMOMultiplexing, "multiplexing")
        tx_pos = np.asarray(tx_positions, dtype=np.float64)
        rx_pos = np.asarray(rx_positions, dtype=np.float64)
        if tx_pos.ndim != 2 or rx_pos.ndim != 2 or tx_pos.shape[1] != rx_pos.shape[1]:
            raise ValueError(
                "tx_positions and rx_positions must be 2D arrays with matching coordinate columns."
            )
        if tx_pos.shape[0] < 1 or rx_pos.shape[0] < 1:
            raise ValueError("VirtualMIMOPlan requires at least one TX and one RX.")
        if not np.all(np.isfinite(tx_pos)) or not np.all(np.isfinite(rx_pos)):
            raise ValueError("Antenna positions must be finite.")
        n_tx = int(tx_pos.shape[0])
        n_rx = int(rx_pos.shape[0])
        if tx_sequence is None:
            seq = tuple(range(n_tx))
        else:
            seq = tuple(int(v) for v in tx_sequence)
            if len(seq) != n_tx or set(seq) != set(range(n_tx)):
                raise ValueError("tx_sequence must be a permutation of range(num_tx).")
        if code_phase_cycles is None:
            codes = tuple(float(idx) / float(n_tx) for idx in range(n_tx))
        else:
            codes = tuple(
                finite_real_scalar(v, "code_phase_cycles") for v in code_phase_cycles
            )
            if len(codes) != n_tx:
                raise ValueError("code_phase_cycles length must equal num_tx.")
        self.multiplexing = mode
        self.num_tx = n_tx
        self.num_rx = n_rx
        self.tx_sequence = seq
        self.code_phase_cycles = codes
        self.tx_positions = jnp.asarray(tx_pos, dtype=jnp.float64)
        self.rx_positions = jnp.asarray(rx_pos, dtype=jnp.float64)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "virtual-mimo-plan",
                "multiplexing": mode,
                "tx_sequence": list(seq),
                "code_phase_cycles": list(codes),
                "tx_positions": array_tree_fingerprint(tx_pos),
                "rx_positions": array_tree_fingerprint(rx_pos),
            }
        )

    @property
    def virtual_positions(self) -> Array:
        """Return virtual phase-center coordinates ``(num_tx * num_rx, coord_dim)``."""
        combined = self.tx_positions[:, None, :] + self.rx_positions[None, :, :]
        return combined.reshape((self.num_tx * self.num_rx, self.tx_positions.shape[1]))

    def deinterleave_tdm(
        self,
        data: ArrayLike,
        /,
        *,
        doppler_cycles_per_chirp: ArrayLike | None = None,
    ) -> Array:
        """Deinterleave ``(rx, total_chirps, ...)`` TDM cube and compensate TX Doppler."""
        if self.multiplexing != "tdm":
            raise ValueError("deinterleave_tdm requires multiplexing='tdm'.")
        cube = _as_complex_array(data, "data")
        if cube.ndim < 2 or cube.shape[0] != self.num_rx:
            raise ValueError(
                f"data must have leading shape ({self.num_rx}, total_chirps, ...)."
            )
        total_chirps = cube.shape[1]
        if total_chirps % self.num_tx != 0:
            raise ValueError("total_chirps must be divisible by num_tx for TDM.")
        frames = total_chirps // self.num_tx
        tail = cube.shape[2:]
        reshaped = cube.reshape((self.num_rx, frames, self.num_tx, *tail))
        # Reorder slots into canonical TX index order 0..num_tx-1.
        slot_of_tx = [0] * self.num_tx
        for slot_idx, tx_idx in enumerate(self.tx_sequence):
            slot_of_tx[tx_idx] = slot_idx
        order = jnp.asarray(slot_of_tx, dtype=jnp.int32)
        ordered = jnp.take(reshaped, order, axis=2)  # (rx, frames, tx, *tail)
        ordered = jnp.moveaxis(ordered, 2, 0)  # (tx, rx, frames, *tail)
        if doppler_cycles_per_chirp is not None:
            real_dtype = cube.real.dtype
            fd = jnp.asarray(doppler_cycles_per_chirp, dtype=real_dtype)
            slots = jnp.asarray(slot_of_tx, dtype=real_dtype)
            two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
            # Broadcast slots (tx, 1, ...) against fd (scalar or frames/...).
            slot_shape = (self.num_tx, 1) + (1,) * (ordered.ndim - 2)
            phase = -two_pi * slots.reshape(slot_shape) * fd
            comp = jax.lax.complex(jnp.cos(phase), jnp.sin(phase)).astype(cube.dtype)
            ordered = ordered * comp
        return ordered.reshape((self.num_tx * self.num_rx, frames, *tail))

    def separate_ddm(self, data: ArrayLike, /) -> Array:
        """Separate DDM slow-time bands from ``(rx, chirps, ...)`` into virtual channels."""
        if self.multiplexing != "ddm":
            raise ValueError("separate_ddm requires multiplexing='ddm'.")
        cube = _as_complex_array(data, "data")
        if cube.ndim < 2 or cube.shape[0] != self.num_rx:
            raise ValueError(
                f"data must have leading shape ({self.num_rx}, chirps, ...)."
            )
        chirps = cube.shape[1]
        if chirps % self.num_tx != 0:
            raise ValueError(
                "chirps must be divisible by num_tx for DDM band extraction."
            )
        real_dtype = cube.real.dtype
        two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
        k = jnp.arange(chirps, dtype=real_dtype)
        sub_len = chirps // self.num_tx
        tail = cube.shape[2:]
        bands: list[Array] = []
        for code in self.code_phase_cycles:
            phase = -two_pi * jnp.asarray(code, dtype=real_dtype) * k
            demod = jax.lax.complex(jnp.cos(phase), jnp.sin(phase)).astype(cube.dtype)
            bshape = (1, chirps) + (1,) * len(tail)
            spectrum = jnp.fft.fft(cube * demod.reshape(bshape), axis=1)
            # Extract baseband Doppler sub-band centered at DC (bins [0:sub/2] & [-sub/2:]).
            pos = (sub_len + 1) // 2
            neg = sub_len - pos
            if neg > 0:
                sub_spec = jnp.concatenate(
                    (spectrum[:, :pos], spectrum[:, chirps - neg :]), axis=1
                )
            else:
                sub_spec = spectrum[:, :pos]
            scale = jnp.asarray(float(sub_len) / float(chirps), dtype=real_dtype).astype(
                cube.dtype
            )
            bands.append(jnp.fft.ifft(sub_spec, axis=1) * scale)
        stacked = jnp.stack(bands, axis=0)  # (tx, rx, sub_len, *tail)
        return stacked.reshape((self.num_tx * self.num_rx, sub_len, *tail))


def _lower_solve(factor: Array, rhs: Array, /) -> tuple[Array, Array]:
    res = solve(LinearSystem(TriangularLinearOperator(factor, lower=True)), rhs)
    return jnp.asarray(res.value), res.successful


def _upper_solve(factor_h: Array, rhs: Array, /) -> tuple[Array, Array]:
    res = solve(LinearSystem(TriangularLinearOperator(factor_h, lower=False)), rhs)
    return jnp.asarray(res.value), res.successful


@final
class PreparedMVDR(StrictModule, NonTrainableState):
    """Cholesky-factored Hermitian covariance enabling inversion-free MVDR/LCMV scans."""

    __strict_contract__ = True

    cholesky_factor: Complex[_ElementDim, _ElementDim]
    shrinkage_intensity: Float[Scalar]
    condition_number: Float[Scalar]
    successful: Bool[Scalar]
    prepared_id: Identifier = eqx.field(static=True)

    def spectrum(self, steering_vectors: ArrayLike, /) -> Array:
        """Evaluate Capon/MVDR power ``1 / ||L^{-1} a(θ)||^2`` over ``(M, G)`` vectors."""
        steer = _as_complex_array(steering_vectors, "steering_vectors").astype(
            self.cholesky_factor.dtype
        )
        m = self.cholesky_factor.shape[0]
        if steer.ndim != 2 or steer.shape[0] != m:
            raise ValueError(
                f"steering_vectors must have shape ({m}, num_angles); got {steer.shape}."
            )
        whitened, _ = jax.vmap(
            lambda col: _lower_solve(self.cholesky_factor, col),
            in_axes=1,
            out_axes=(1, 0),
        )(steer)
        real_dtype = self.cholesky_factor.real.dtype
        denom = jnp.sum(jnp.real(whitened * jnp.conj(whitened)), axis=0).astype(
            real_dtype
        )
        tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
        return jnp.asarray(1.0, dtype=real_dtype) / jnp.maximum(denom, tiny)

    def mvdr_weights(self, steering_vector: ArrayLike, /) -> Array:
        """Compute distortionless MVDR weights via two triangular solves."""
        steer = _as_complex_array(steering_vector, "steering_vector").astype(
            self.cholesky_factor.dtype
        )
        if steer.shape != (self.cholesky_factor.shape[0],):
            raise ValueError("steering_vector must be 1D matching array size.")
        u, _ = _lower_solve(self.cholesky_factor, steer)
        v, _ = _upper_solve(jnp.conj(self.cholesky_factor.T), u)
        real_dtype = self.cholesky_factor.real.dtype
        denom = jnp.sum(jnp.real(u * jnp.conj(u))).astype(real_dtype)
        tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
        return v / jnp.maximum(denom, tiny).astype(v.dtype)

    def lcmv_weights(
        self, constraint_matrix: ArrayLike, response_vector: ArrayLike, /
    ) -> Array:
        """Compute LCMV weights ``R^{-1} C (C^H R^{-1} C)^{-1} g`` without inverses."""
        c_mat = _as_complex_array(constraint_matrix, "constraint_matrix").astype(
            self.cholesky_factor.dtype
        )
        resp = _as_complex_array(response_vector, "response_vector").astype(
            self.cholesky_factor.dtype
        )
        m = self.cholesky_factor.shape[0]
        if c_mat.ndim != 2 or c_mat.shape[0] != m or c_mat.shape[1] == 0:
            raise ValueError(f"constraint_matrix must have shape ({m}, num_constraints).")
        k = c_mat.shape[1]
        if resp.shape != (k,):
            raise ValueError(f"response_vector must have shape ({k},).")
        u_mat, _ = jax.vmap(
            lambda col: _lower_solve(self.cholesky_factor, col),
            in_axes=1,
            out_axes=(1, 0),
        )(c_mat)
        gram = jnp.conj(u_mat.T) @ u_mat
        gram_shrunk = shrink_covariance(
            gram, k, method="diagonal-loading", loading=1.0e-12, compute_cholesky=True
        )
        if gram_shrunk.cholesky_factor is None:
            raise ValueError("Constraint Gram Cholesky factorization failed.")
        g_factor = gram_shrunk.cholesky_factor
        tmp, _ = _lower_solve(g_factor, resp)
        alpha, _ = _upper_solve(jnp.conj(g_factor.T), tmp)
        w, _ = _upper_solve(jnp.conj(self.cholesky_factor.T), u_mat @ alpha)
        return w


def prepare_mvdr(
    covariance: ArrayLike,
    /,
    *,
    sample_count: int | None = None,
    shrinkage: ShrinkageEstimatorKind = "diagonal-loading",
    loading: float = 1.0e-6,
) -> PreparedMVDR:
    """Factor a Hermitian spatial covariance via shrinkage + Cholesky for MVDR/LCMV."""
    cov = _as_complex_array(covariance, "covariance")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("covariance must be a 2D square Hermitian matrix.")
    k_samples = (
        cov.shape[0]
        if sample_count is None
        else positive_integer(sample_count, "sample_count")
    )
    shrunk = shrink_covariance(
        cov, k_samples, method=shrinkage, loading=loading, compute_cholesky=True
    )
    if shrunk.cholesky_factor is None:
        raise ValueError("Cholesky factorization was not populated by shrinkage.")
    return PreparedMVDR(
        cholesky_factor=shrunk.cholesky_factor,
        shrinkage_intensity=shrunk.shrinkage_intensity,
        condition_number=shrunk.condition_number,
        successful=shrunk.successful,
        prepared_id=canonical_fingerprint(
            {
                "kind": "prepared-mvdr",
                "dimension": cov.shape[0],
                "shrinkage": shrinkage,
                "loading": float(loading),
            }
        ),
    )


@final
class EFTSourceCountResult(StrictModule, NonTrainableState):
    """Quinlan 4th-order Exponential Fitting Test source-count estimate."""

    __strict_contract__ = True

    source_count: Int32[Scalar]
    relative_mismatches: Float[_ElementDim]
    thresholds: Float[_ElementDim]
    eigenvalues: Float[_ElementDim]


def estimate_source_count_eft(
    eigenvalues: ArrayLike,
    sample_count: int,
    /,
    *,
    threshold_scale: float = 1.0,
    complex_snapshots: bool = True,
) -> EFTSourceCountResult:
    """Estimate signal subspace rank via Quinlan's 4th-order Exponential Fitting Test."""
    eigs = jnp.asarray(eigenvalues)
    if eigs.ndim != 1 or eigs.shape[0] < 2:
        raise ValueError("eigenvalues must be a 1D array with at least 2 entries.")
    if jnp.issubdtype(eigs.dtype, jnp.complexfloating):
        raise TypeError("eigenvalues must be real-valued.")
    if not jnp.issubdtype(eigs.dtype, jnp.floating):
        eigs = eigs.astype(jnp.float64)
    k_samples = positive_integer(sample_count, "sample_count")
    scale = positive_finite_float(threshold_scale, "threshold_scale")
    if not isinstance(complex_snapshots, bool):
        raise TypeError("complex_snapshots must be a bool.")

    dtype = eigs.dtype
    m = eigs.shape[0]
    desc = jnp.sort(jnp.maximum(eigs, jnp.asarray(0.0, dtype=dtype)))[::-1]
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    # Bottom-up test for P = 2..m noise eigenvalues at indices [m-P .. m-1].
    mismatches = jnp.zeros((m,), dtype=dtype)
    thresholds = jnp.zeros((m,), dtype=dtype)
    detected_noise = jnp.asarray(m, dtype=jnp.int32)
    still_noise = jnp.asarray(True, dtype=jnp.bool_)

    for p in range(2, m + 1):
        # Exact 4th-order geometric decay matching Wishart eigenvalue variance.
        var_ratio = float(p if complex_snapshots else (p + 1)) / float(k_samples)
        a_coef = float(p * p - 1) / 12.0
        b_coef = float(p**4 + 5 * p * p - 6) / 720.0
        disc = max(a_coef * a_coef - 4.0 * b_coef * var_ratio, 0.0)
        j_sq = (a_coef - math.sqrt(disc)) / (2.0 * b_coef)
        q_p = math.exp(-math.sqrt(max(j_sq, 0.0)))
        geom_first = (1.0 - q_p) / max(1.0 - q_p**p, 1.0e-15)
        tail_sum = jnp.sum(desc[m - p : m])
        predicted_top = tail_sum * jnp.asarray(geom_first, dtype=dtype)
        observed_top = desc[m - p]
        excess = (observed_top - predicted_top) / jnp.maximum(predicted_top, tiny)
        eta = scale * (2.6 + 0.5 * math.log(float(m))) / math.sqrt(float(k_samples))
        eta_arr = jnp.asarray(eta, dtype=dtype)
        idx = m - p
        mismatches = mismatches.at[idx].set(excess)
        thresholds = thresholds.at[idx].set(eta_arr)
        is_signal = excess > eta_arr
        detected_noise = jnp.where(
            still_noise & is_signal,
            jnp.asarray(p - 1, dtype=jnp.int32),
            detected_noise,
        )
        still_noise = still_noise & (~is_signal)

    source_count = jnp.asarray(m, dtype=jnp.int32) - detected_noise
    return EFTSourceCountResult(
        source_count=source_count,
        relative_mismatches=mismatches,
        thresholds=thresholds,
        eigenvalues=desc,
    )


def _schur_eigenvalues(matrix: Array, /) -> tuple[Array, Array, Array]:
    """Compute eigenvalues and unitary Schur vectors via native ``phydrax.linalg.eigen``."""
    finite_in = jnp.all(jnp.isfinite(matrix))
    safe_matrix = jnp.where(
        finite_in, matrix, jnp.eye(matrix.shape[0], dtype=matrix.dtype)
    )
    pol = SchurSolvePolicy(failure=FailurePolicy("status"))
    res = schur_eigensolve(
        SchurEigenproblem(DenseLinearOperator(safe_matrix)), policy=pol
    )
    return res.eigenvalues, res.schur_vectors, finite_in & jnp.all(res.successful)


def _root_music_from_projector(
    noise_projector: Array,
    max_sources: int,
    spacing_wavelengths: float,
    /,
) -> tuple[Array, Array]:
    """Extract Root-MUSIC angles from noise-subspace projector via companion Schur solve."""
    m = noise_projector.shape[0]
    deg = 2 * m - 2
    c_dtype = noise_projector.dtype
    r_dtype = noise_projector.real.dtype
    coeffs: list[Array] = []
    for k in range(deg + 1):
        offset = k - (m - 1)
        coeffs.append(jnp.sum(jnp.diagonal(noise_projector, offset=offset)))
    poly = jnp.stack(coeffs)  # poly[0] + poly[1] z + ... + poly[deg] z^deg
    lead = poly[deg]
    tiny = jnp.asarray(jnp.finfo(r_dtype).tiny, dtype=r_dtype)
    safe_lead = jnp.where(
        jnp.abs(lead) > tiny, lead, jnp.asarray(1.0 + 0.0j, dtype=c_dtype)
    )
    monic = poly[:-1] / safe_lead
    # Build companion matrix C with eigenvalues equal to roots of monic polynomial.
    companion = jnp.zeros((deg, deg), dtype=c_dtype)
    if deg > 1:
        companion = companion.at[1:, :-1].set(jnp.eye(deg - 1, dtype=c_dtype))
    companion = companion.at[:, deg - 1].set(-monic)
    roots, _, ok = _schur_eigenvalues(companion)
    mags = jnp.abs(roots)
    inside = mags <= jnp.asarray(1.0 + 1.0e-7, dtype=r_dtype)
    dist = jnp.where(
        inside,
        jnp.abs(jnp.asarray(1.0, dtype=r_dtype) - mags),
        jnp.asarray(math.inf, dtype=r_dtype),
    )
    order = jnp.argsort(dist)[:max_sources]
    selected = roots[order]
    omega = jnp.angle(selected)
    two_pi_d = jnp.asarray(2.0 * math.pi * spacing_wavelengths, dtype=r_dtype)
    sin_theta = jnp.clip(
        omega / two_pi_d,
        jnp.asarray(-1.0, dtype=r_dtype),
        jnp.asarray(1.0, dtype=r_dtype),
    )
    return jnp.arcsin(sin_theta), ok


def _esprit_shift_operator(u1: Array, u2: Array, /) -> tuple[Array, Array]:
    """Solve ``u1 @ psi = u2`` via native ``phydrax.linalg`` DenseQR least squares."""
    ls_res = solve(
        LeastSquaresProblem(DenseLinearOperator(u1)),
        u2,
        policy=LinearSolvePolicy(DenseQR(), failure=FailurePolicy("status")),
    )
    return jnp.asarray(ls_res.value), jnp.all(ls_res.successful)


def _esprit_1d_from_subspace(
    signal_subspace: Array,
    spacing_wavelengths: float,
    /,
) -> tuple[Array, Array]:
    r_dtype = signal_subspace.real.dtype
    u1 = signal_subspace[:-1, :]
    u2 = signal_subspace[1:, :]
    psi, ls_ok = _esprit_shift_operator(u1, u2)
    eigs, _, schur_ok = _schur_eigenvalues(psi)
    omega = jnp.angle(eigs)
    two_pi_d = jnp.asarray(2.0 * math.pi * spacing_wavelengths, dtype=r_dtype)
    sin_theta = jnp.clip(
        omega / two_pi_d,
        jnp.asarray(-1.0, dtype=r_dtype),
        jnp.asarray(1.0, dtype=r_dtype),
    )
    return jnp.arcsin(sin_theta), ls_ok & schur_ok


def _esprit_2d_from_subspace(
    signal_subspace: Array,
    num_x: int,
    num_y: int,
    spacing_x: float,
    spacing_y: float,
    /,
) -> tuple[Array, Array, Array]:
    """2D Dual ESPRIT with automatic pairing via simultaneous unitary Schur transform."""
    d = signal_subspace.shape[1]
    r_dtype = signal_subspace.real.dtype
    grid = signal_subspace.reshape((num_x, num_y, d))
    ux1 = grid[:-1, :, :].reshape(((num_x - 1) * num_y, d))
    ux2 = grid[1:, :, :].reshape(((num_x - 1) * num_y, d))
    uy1 = grid[:, :-1, :].reshape((num_x * (num_y - 1), d))
    uy2 = grid[:, 1:, :].reshape((num_x * (num_y - 1), d))
    psi_x, ok_x = _esprit_shift_operator(ux1, ux2)
    psi_y, ok_y = _esprit_shift_operator(uy1, uy2)
    # Simultaneous Schur triangularization on a non-degenerate linear combination.
    c1 = jnp.asarray(math.cos(0.61803398875), dtype=r_dtype).astype(psi_x.dtype)
    c2 = jnp.asarray(math.sin(0.61803398875), dtype=r_dtype).astype(psi_x.dtype)
    _, q_mat, ok_s = _schur_eigenvalues(c1 * psi_x + c2 * psi_y)
    qh = jnp.conj(q_mat.T)
    lam_x = jnp.diagonal(qh @ psi_x @ q_mat)
    lam_y = jnp.diagonal(qh @ psi_y @ q_mat)
    ux = jnp.angle(lam_x) / jnp.asarray(2.0 * math.pi * spacing_x, dtype=r_dtype)
    uy = jnp.angle(lam_y) / jnp.asarray(2.0 * math.pi * spacing_y, dtype=r_dtype)
    uy_clamped = jnp.clip(
        uy, jnp.asarray(-1.0, dtype=r_dtype), jnp.asarray(1.0, dtype=r_dtype)
    )
    elevations = jnp.arcsin(uy_clamped)
    cos_el = jnp.maximum(jnp.cos(elevations), jnp.asarray(1.0e-12, dtype=r_dtype))
    sin_az = jnp.clip(
        ux / cos_el,
        jnp.asarray(-1.0, dtype=r_dtype),
        jnp.asarray(1.0, dtype=r_dtype),
    )
    azimuths = jnp.arcsin(sin_az)
    return azimuths, elevations, ok_x & ok_y & ok_s


@final
class SpatialSpectrumResult(StrictModule, NonTrainableState):
    """Output of array spatial spectrum or parametric subspace DOA estimation."""

    __strict_contract__ = True

    spectrum: Float[_BatchDims, _GridDim] | None
    azimuths_rad: Float[_BatchDims, _SourceDim]
    elevations_rad: Float[_BatchDims, _SourceDim] | None
    source_count: Int32[_BatchDims]
    valid_mask: Bool[_BatchDims]
    successful: Bool[_BatchDims]
    plan_id: Identifier = eqx.field(static=True)


@final
class SpatialSpectrumPlan(StrictModule, NonTrainableState):
    """Unified Bartlett, MVDR, MUSIC, Root-MUSIC, and 1D/2D Dual ESPRIT DOA plan."""

    method: DOAMethod = eqx.field(static=True)
    num_sources: int | None = eqx.field(static=True)
    max_sources: int = eqx.field(static=True)
    element_spacing_wavelengths: float = eqx.field(static=True)
    ura_shape: tuple[int, int] | None = eqx.field(static=True)
    ura_spacing_wavelengths: tuple[float, float] = eqx.field(static=True)
    shrinkage: ShrinkageEstimatorKind = eqx.field(static=True)
    diagonal_loading: float = eqx.field(static=True)
    forward_backward: bool = eqx.field(static=True)
    subarray_size: int | None = eqx.field(static=True)
    eft_threshold_scale: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        method: DOAMethod = "music",
        num_sources: int | None = None,
        max_sources: int | None = None,
        element_spacing_wavelengths: float = 0.5,
        ura_shape: tuple[int, int] | None = None,
        ura_spacing_wavelengths: tuple[float, float] = (0.5, 0.5),
        shrinkage: ShrinkageEstimatorKind = "diagonal-loading",
        diagonal_loading: float = 1.0e-6,
        forward_backward: bool = False,
        subarray_size: int | None = None,
        eft_threshold_scale: float = 1.0,
    ) -> None:
        resolved_method = parse(method, DOAMethod, "method")
        resolved_shrink = parse(shrinkage, ShrinkageEstimatorKind, "shrinkage")
        n_src = (
            None if num_sources is None else positive_integer(num_sources, "num_sources")
        )
        cap_src = (
            (1 if n_src is None else n_src)
            if max_sources is None
            else positive_integer(max_sources, "max_sources")
        )
        if n_src is not None and cap_src < n_src:
            raise ValueError("max_sources must be at least num_sources.")
        spacing = positive_finite_float(
            element_spacing_wavelengths, "element_spacing_wavelengths"
        )
        resolved_ura: tuple[int, int] | None = None
        if ura_shape is not None:
            resolved_ura = (
                positive_integer(ura_shape[0], "ura_shape[0]"),
                positive_integer(ura_shape[1], "ura_shape[1]"),
            )
            if resolved_ura[0] < 2 or resolved_ura[1] < 2:
                raise ValueError("ura_shape dimensions must be at least 2.")
        if resolved_method == "esprit-2d" and resolved_ura is None:
            raise ValueError("esprit-2d requires ura_shape=(num_x, num_y).")
        dx = positive_finite_float(
            ura_spacing_wavelengths[0], "ura_spacing_wavelengths[0]"
        )
        dy = positive_finite_float(
            ura_spacing_wavelengths[1], "ura_spacing_wavelengths[1]"
        )
        loading = finite_real_scalar(diagonal_loading, "diagonal_loading")
        if loading < 0.0:
            raise ValueError("diagonal_loading must be finite and nonnegative.")
        if not isinstance(forward_backward, bool):
            raise TypeError("forward_backward must be a bool.")
        sub = (
            None
            if subarray_size is None
            else positive_integer(subarray_size, "subarray_size")
        )
        eft_scale = positive_finite_float(eft_threshold_scale, "eft_threshold_scale")
        self.method = resolved_method
        self.num_sources = n_src
        self.max_sources = cap_src
        self.element_spacing_wavelengths = spacing
        self.ura_shape = resolved_ura
        self.ura_spacing_wavelengths = (dx, dy)
        self.shrinkage = resolved_shrink
        self.diagonal_loading = loading
        self.forward_backward = forward_backward
        self.subarray_size = sub
        self.eft_threshold_scale = eft_scale
        self.plan_id = canonical_fingerprint(
            {
                "kind": "spatial-spectrum-plan",
                "method": resolved_method,
                "num_sources": n_src,
                "max_sources": cap_src,
                "element_spacing_wavelengths": spacing,
                "ura_shape": None if resolved_ura is None else list(resolved_ura),
                "ura_spacing_wavelengths": [dx, dy],
                "shrinkage": resolved_shrink,
                "diagonal_loading": loading,
                "forward_backward": forward_backward,
                "subarray_size": sub,
                "eft_threshold_scale": eft_scale,
            }
        )

    def _top_grid_angles(self, spectrum: Array, angles_rad: Array, /) -> Array:
        """Pick top ``max_sources`` local peaks (with fallback to global top-k)."""
        r_dtype = spectrum.dtype
        length = spectrum.shape[0]
        if length >= 3:
            left = jnp.concatenate(
                (jnp.asarray([-math.inf], dtype=r_dtype), spectrum[:-1])
            )
            right = jnp.concatenate(
                (spectrum[1:], jnp.asarray([-math.inf], dtype=r_dtype))
            )
            is_peak = (spectrum >= left) & (spectrum >= right)
            peak_scores = jnp.where(
                is_peak, spectrum, jnp.asarray(-math.inf, dtype=r_dtype)
            )
        else:
            peak_scores = spectrum
        order = jnp.argsort(-peak_scores, stable=True)
        # If fewer local peaks than max_sources, fall back to raw spectrum order.
        fallback_order = jnp.argsort(-spectrum, stable=True)
        chosen = jnp.where(
            jnp.isfinite(peak_scores[order[: self.max_sources]]),
            order[: self.max_sources],
            fallback_order[: self.max_sources],
        )
        return angles_rad[chosen]

    def _estimate_single_covariance(
        self,
        covariance: Array,
        sample_count: int,
        angles_rad: Array | None,
        steering_vectors: Array | None,
        /,
    ) -> tuple[Array | None, Array, Array | None, Array, Array]:
        m = covariance.shape[0]
        r_dtype = covariance.real.dtype
        c_dtype = covariance.dtype
        spec = HermitianSpectrum(covariance)
        # Eigenvalues ascending -> reverse to descending.
        evals_desc = spec.eigenvalues[::-1]
        evecs_desc = spec.eigenvectors[:, ::-1]
        if self.num_sources is not None:
            d_est = jnp.asarray(self.num_sources, dtype=jnp.int32)
        else:
            eft = estimate_source_count_eft(
                evals_desc,
                sample_count,
                threshold_scale=self.eft_threshold_scale,
            )
            d_est = jnp.clip(
                eft.source_count,
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(min(self.max_sources, m - 1), dtype=jnp.int32),
            )
        d_static = self.num_sources if self.num_sources is not None else self.max_sources

        match self.method:
            case "bartlett":
                steer, grid_angles = self._resolve_grid(
                    m, angles_rad, steering_vectors, r_dtype, c_dtype
                )
                proj = covariance @ steer
                power = jnp.real(jnp.sum(jnp.conj(steer) * proj, axis=0)).astype(r_dtype)
                norm2 = jnp.real(jnp.sum(jnp.conj(steer) * steer, axis=0)).astype(r_dtype)
                spectrum = power / jnp.maximum(
                    norm2, jnp.asarray(jnp.finfo(r_dtype).tiny, dtype=r_dtype)
                )
                az = self._top_grid_angles(spectrum, grid_angles)
                return spectrum, az, None, d_est, spec.valid
            case "mvdr":
                steer, grid_angles = self._resolve_grid(
                    m, angles_rad, steering_vectors, r_dtype, c_dtype
                )
                prep = prepare_mvdr(
                    covariance,
                    sample_count=sample_count,
                    shrinkage=self.shrinkage,
                    loading=self.diagonal_loading,
                )
                spectrum = prep.spectrum(steer)
                az = self._top_grid_angles(spectrum, grid_angles)
                return spectrum, az, None, d_est, prep.successful
            case "music":
                steer, grid_angles = self._resolve_grid(
                    m, angles_rad, steering_vectors, r_dtype, c_dtype
                )
                idx = jnp.arange(m, dtype=jnp.int32)
                noise_mask = (idx >= d_est).astype(r_dtype)
                weighted_u = evecs_desc * noise_mask[None, :].astype(c_dtype)
                proj_n = weighted_u @ jnp.conj(evecs_desc.T)
                denom = jnp.real(
                    ein.contract("mg,mn,ng->g", jnp.conj(steer), proj_n, steer)
                ).astype(r_dtype)
                tiny = jnp.asarray(jnp.finfo(r_dtype).tiny, dtype=r_dtype)
                spectrum = jnp.asarray(1.0, dtype=r_dtype) / jnp.maximum(denom, tiny)
                az = self._top_grid_angles(spectrum, grid_angles)
                return spectrum, az, None, d_est, spec.valid
            case "root-music":
                idx = jnp.arange(m, dtype=jnp.int32)
                noise_mask = (idx >= d_est).astype(r_dtype)
                weighted_u = evecs_desc * noise_mask[None, :].astype(c_dtype)
                proj_n = weighted_u @ jnp.conj(evecs_desc.T)
                az, ok = _root_music_from_projector(
                    proj_n, self.max_sources, self.element_spacing_wavelengths
                )
                return None, az, None, d_est, spec.valid & ok
            case "esprit-1d":
                if d_static >= m:
                    raise ValueError("esprit-1d requires source count < num_elements.")
                sig_sub = evecs_desc[:, :d_static]
                az, ok = _esprit_1d_from_subspace(
                    sig_sub, self.element_spacing_wavelengths
                )
                az_padded = self._pad_angles(az, r_dtype)
                return None, az_padded, None, d_est, spec.valid & ok
            case "esprit-2d":
                if self.ura_shape is None:
                    raise ValueError("esprit-2d requires ura_shape.")
                nx, ny = self.ura_shape
                if nx * ny != m:
                    raise ValueError(
                        f"Covariance size {m} does not match ura_shape {self.ura_shape}."
                    )
                if d_static >= min((nx - 1) * ny, nx * (ny - 1)):
                    raise ValueError("esprit-2d source count exceeds subarray aperture.")
                sig_sub = evecs_desc[:, :d_static]
                az, el, ok = _esprit_2d_from_subspace(
                    sig_sub,
                    nx,
                    ny,
                    self.ura_spacing_wavelengths[0],
                    self.ura_spacing_wavelengths[1],
                )
                return (
                    None,
                    self._pad_angles(az, r_dtype),
                    self._pad_angles(el, r_dtype),
                    d_est,
                    spec.valid & ok,
                )
            case _:
                assert_never(self.method)

    def _pad_angles(self, angles: Array, dtype: jnp.dtype, /) -> Array:
        if angles.shape[0] == self.max_sources:
            return angles.astype(dtype)
        pad = jnp.full((self.max_sources - angles.shape[0],), jnp.nan, dtype=dtype)
        return jnp.concatenate((angles.astype(dtype), pad))

    def _resolve_grid(
        self,
        num_elements: int,
        angles_rad: Array | None,
        steering_vectors: Array | None,
        real_dtype: jnp.dtype,
        complex_dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array]:
        if steering_vectors is not None:
            steer = steering_vectors.astype(complex_dtype)
            grid = (
                jnp.arange(steer.shape[1], dtype=real_dtype)
                if angles_rad is None
                else angles_rad.astype(real_dtype)
            )
            return steer, grid
        if angles_rad is None:
            raise ValueError(
                f"{self.method} requires either angles_rad or steering_vectors."
            )
        grid = angles_rad.astype(real_dtype)
        steer = ula_steering_matrix(
            grid,
            num_elements,
            element_spacing_wavelengths=self.element_spacing_wavelengths,
        ).astype(complex_dtype)
        return steer, grid

    def estimate(
        self,
        *,
        covariance: ArrayLike | None = None,
        snapshots: ArrayLike | None = None,
        snapshot_mask: ArrayLike | None = None,
        sample_count: int | None = None,
        angles_rad: ArrayLike | None = None,
        steering_vectors: ArrayLike | None = None,
    ) -> SpatialSpectrumResult:
        """Run spatial spectrum or parametric DOA on one covariance or snapshot matrix."""
        if (covariance is None) == (snapshots is None):
            raise ValueError("Provide exactly one of covariance or snapshots.")
        if covariance is not None:
            cov = _as_complex_array(covariance, "covariance")
            if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
                raise ValueError("covariance must be a 2D square Hermitian matrix.")
            k_samples = (
                cov.shape[0]
                if sample_count is None
                else positive_integer(sample_count, "sample_count")
            )
        elif snapshots is not None:
            snaps = _as_complex_array(snapshots, "snapshots")
            if snaps.ndim != 2:
                raise ValueError("snapshots must have shape (elements, num_snapshots).")
            cov = sample_covariance_matrix(
                snaps,
                mask=snapshot_mask,
                forward_backward=self.forward_backward,
                subarray_size=self.subarray_size,
            )
            k_samples = (
                snaps.shape[-1]
                if sample_count is None
                else positive_integer(sample_count, "sample_count")
            )
        else:
            raise ValueError("Provide exactly one of covariance or snapshots.")
        grid_arr = None if angles_rad is None else jnp.asarray(angles_rad)
        steer_arr = (
            None
            if steering_vectors is None
            else _as_complex_array(steering_vectors, "steering_vectors")
        )
        spectrum, az, el, d_est, ok = self._estimate_single_covariance(
            cov, k_samples, grid_arr, steer_arr
        )
        return SpatialSpectrumResult(
            spectrum=spectrum,
            azimuths_rad=az,
            elevations_rad=el,
            source_count=d_est,
            valid_mask=jnp.asarray(True, dtype=jnp.bool_),
            successful=ok,
            plan_id=self.plan_id,
        )

    def estimate_sparse(
        self,
        snapshots: ArrayLike,
        valid_mask: ArrayLike,
        /,
        *,
        angles_rad: ArrayLike | None = None,
        steering_vectors: ArrayLike | None = None,
    ) -> SpatialSpectrumResult:
        """Run batched DOA over fixed-capacity masked sparse snapshots with zero host sync.

        ``snapshots`` has shape ``(slots, elements, num_snapshots)`` and ``valid_mask``
        has shape ``(slots,)``. Inactive slots evaluate a safe identity covariance
        and are cleanly masked out in the returned result.
        """
        snaps = _as_complex_array(snapshots, "snapshots")
        mask = jnp.asarray(valid_mask, dtype=jnp.bool_)
        if snaps.ndim != 3:
            raise ValueError(
                "snapshots must have shape (slots, elements, num_snapshots)."
            )
        if mask.shape != (snaps.shape[0],):
            raise ValueError("valid_mask must have shape (slots,).")
        grid_arr = None if angles_rad is None else jnp.asarray(angles_rad)
        steer_arr = (
            None
            if steering_vectors is None
            else _as_complex_array(steering_vectors, "steering_vectors")
        )
        k_samples = snaps.shape[2]
        eff_m = (
            snaps.shape[1]
            if self.subarray_size is None
            else min(self.subarray_size, snaps.shape[1])
        )
        real_dtype = snaps.real.dtype
        idx = jnp.arange(eff_m, dtype=real_dtype)
        safe_dummy = jnp.power(
            jnp.asarray(0.5, dtype=real_dtype),
            jnp.abs(idx[:, None] - idx[None, :]),
        ).astype(snaps.dtype)

        def _one_slot(
            slot_snaps: Array, is_valid: Array
        ) -> tuple[Array | None, Array, Array | None, Array, Array]:
            raw_cov = sample_covariance_matrix(
                slot_snaps,
                forward_backward=self.forward_backward,
                subarray_size=self.subarray_size,
            )
            safe_cov = jnp.where(is_valid, raw_cov, safe_dummy)
            spectrum, az, el, d_est, ok = self._estimate_single_covariance(
                safe_cov, k_samples, grid_arr, steer_arr
            )
            zero_r = jnp.asarray(0.0, dtype=az.dtype)
            out_spec = None if spectrum is None else jnp.where(is_valid, spectrum, zero_r)
            out_az = jnp.where(is_valid, az, zero_r)
            out_el = None if el is None else jnp.where(is_valid, el, zero_r)
            out_d = jnp.where(is_valid, d_est, jnp.asarray(0, dtype=jnp.int32))
            return out_spec, out_az, out_el, out_d, ok | (~is_valid)

        spectrum, az, el, d_est, ok = jax.vmap(_one_slot)(snaps, mask)
        return SpatialSpectrumResult(
            spectrum=spectrum,
            azimuths_rad=az,
            elevations_rad=el,
            source_count=d_est,
            valid_mask=mask,
            successful=ok,
            plan_id=self.plan_id,
        )


__all__ = [
    "DOAMethod",
    "EFTSourceCountResult",
    "MIMOMultiplexing",
    "PreparedMVDR",
    "SpatialSpectrumPlan",
    "SpatialSpectrumResult",
    "VirtualMIMOPlan",
    "estimate_source_count_eft",
    "prepare_mvdr",
    "ula_steering_matrix",
    "ura_steering_matrix",
]
