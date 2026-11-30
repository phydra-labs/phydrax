#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Method of Regularized Stokeslets (Cortez 2005) with separated quadrature and caching."""

from __future__ import annotations

import math
from functools import partial
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jax import Array
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

import phydrax.ein as ein

from ...._admissibility import domain_guard
from ...._dtype_names import inexact_result_type
from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ...._validation import canonical_identifier, integer
from ....geometry import (
    CompiledGeometry,
    DesignState,
    GeometryKernel,
    GeometryTolerance,
    ParameterSchema,
    PreparedSurfaceDiscretization,
)
from ....linalg import (
    DenseCholesky,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorProperties,
    solve,
)
from ....typing import checked, ConvertibleToArray, Dim, Float64, parse, Scalar
from ._confined_stokes3d import (
    _prepare_chunk_quad_indices,
    _promoted_real_dtype,
)


type MRSFormulation = Literal["separated-quadrature", "point-force"]

_HIGHEST = jax.lax.Precision.HIGHEST
_MAX_FORCE_SUM_BLOCK_DEPTH = 248
_DEFAULT_FORCE_SUM_BLOCK_DEPTH = 240


class _SpaceDim(Dim):
    """Three-dimensional Euclidean coordinate axis."""


def _validate_real_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued.")
    return arr


def _validate_point_batch(points: ConvertibleToArray, name: str, /) -> Array:
    arr = _validate_real_array(points, name)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"{name} must have shape (count, 3) with count >= 1.")
    return arr


def _validate_real_scalar(value: ArrayLike, name: str, /) -> Array:
    arr = _validate_real_array(value, name)
    if arr.shape != ():
        raise ValueError(f"{name} must be a scalar.")
    return arr


def _validate_vector3(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _validate_real_array(value, name)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,).")
    return arr


def _validate_rotation3(rotation: ArrayLike, /) -> Array:
    arr = _validate_real_array(rotation, "rotation_3x3")
    if arr.shape != (3, 3):
        raise ValueError("rotation_3x3 must have shape (3, 3).")
    return arr


def _regularized_stokeslet_blocks(
    targets: Array,
    sources: Array,
    blob_radius: Array,
    viscosity: Array,
    /,
) -> Array:
    """Cortez (2005) regularized Stokeslet blocks ``(Nt, Ns, 3, 3)``."""
    dtype = _promoted_real_dtype(targets, sources, blob_radius, viscosity)
    t_arr = targets.astype(dtype)
    s_arr = sources.astype(dtype)
    eps = blob_radius.astype(dtype)
    mu = viscosity.astype(dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)

    diff = t_arr[:, None, :] - s_arr[None, :, :]
    r_sq = jnp.sum(diff * diff, axis=-1)
    eps_sq = eps * eps
    r_eff_sq = r_sq + eps_sq

    valid_r = r_eff_sq > zero
    valid_mu = mu > zero
    safe_r_eff_sq = domain_guard(valid_r, r_eff_sq, one)
    safe_mu = domain_guard(valid_mu, mu, one)

    inv_r3 = one / (safe_r_eff_sq * jnp.sqrt(safe_r_eff_sq))
    eye3 = jnp.eye(3, dtype=dtype)[None, None, :, :]
    numer = (r_sq + two * eps_sq)[..., None, None] * eye3 + (
        diff[..., :, None] * diff[..., None, :]
    )
    raw = numer * (inv_r3 / (eight_pi * safe_mu))[..., None, None]
    return jnp.where((valid_r & valid_mu)[..., None, None], raw, zero)


def _regularized_rotlet_blocks(
    targets: Array,
    sources: Array,
    blob_radius: Array,
    viscosity: Array,
    /,
) -> Array:
    """Cortez (2005) regularized rotlet blocks ``(Nt, Ns, 3, 3)`` with ``R T = T x r``."""
    dtype = _promoted_real_dtype(targets, sources, blob_radius, viscosity)
    t_arr = targets.astype(dtype)
    s_arr = sources.astype(dtype)
    eps = blob_radius.astype(dtype)
    mu = viscosity.astype(dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    five_halves = jnp.asarray(2.5, dtype=dtype)
    eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)

    diff = t_arr[:, None, :] - s_arr[None, :, :]
    r_sq = jnp.sum(diff * diff, axis=-1)
    eps_sq = eps * eps
    r_eff_sq = r_sq + eps_sq

    valid_r = r_eff_sq > zero
    valid_mu = mu > zero
    safe_r_eff_sq = domain_guard(valid_r, r_eff_sq, one)
    safe_mu = domain_guard(valid_mu, mu, one)

    inv_r5 = one / (safe_r_eff_sq * safe_r_eff_sq * jnp.sqrt(safe_r_eff_sq))
    coeff = (r_sq + five_halves * eps_sq) * inv_r5 / (eight_pi * safe_mu)

    rx = diff[..., 0]
    ry = diff[..., 1]
    rz = diff[..., 2]
    z_arr = jnp.zeros_like(rx)
    # R_ij T_j = (T x r)_i: rows are (0, rz, -ry), (-rz, 0, rx), (ry, -rx, 0)
    row0 = jnp.stack((z_arr, rz, -ry), axis=-1)
    row1 = jnp.stack((-rz, z_arr, rx), axis=-1)
    row2 = jnp.stack((ry, -rx, z_arr), axis=-1)
    cross_mat = jnp.stack((row0, row1, row2), axis=-2)

    raw = coeff[..., None, None] * cross_mat
    return jnp.where((valid_r & valid_mu)[..., None, None], raw, zero)


def _regularized_potential_dipole_blocks(
    targets: Array,
    sources: Array,
    blob_radius: Array,
    viscosity: Array,
    /,
) -> Array:
    """Cortez (2005) Stokes potential dipole ``[(r^2 - 2 eps^2) I - 3 r r^T]/(8 pi mu r_eps^5)``."""
    dtype = _promoted_real_dtype(targets, sources, blob_radius, viscosity)
    t_arr = targets.astype(dtype)
    s_arr = sources.astype(dtype)
    eps = blob_radius.astype(dtype)
    mu = viscosity.astype(dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)

    diff = t_arr[:, None, :] - s_arr[None, :, :]
    r_sq = jnp.sum(diff * diff, axis=-1)
    eps_sq = eps * eps
    r_eff_sq = r_sq + eps_sq

    valid_r = r_eff_sq > zero
    valid_mu = mu > zero
    safe_r_eff_sq = domain_guard(valid_r, r_eff_sq, one)
    safe_mu = domain_guard(valid_mu, mu, one)

    inv_r5 = one / (safe_r_eff_sq * safe_r_eff_sq * jnp.sqrt(safe_r_eff_sq))
    eye3 = jnp.eye(3, dtype=dtype)[None, None, :, :]
    numer = (r_sq - two * eps_sq)[..., None, None] * eye3 - (
        three * diff[..., :, None] * diff[..., None, :]
    )
    raw = numer * (inv_r5 / (eight_pi * safe_mu))[..., None, None]
    return jnp.where((valid_r & valid_mu)[..., None, None], raw, zero)


@final
class RegularizedStokesKernel3D(StrictModule, NonTrainableState):
    """Cortez (2005) 3D regularized Stokeslet, rotlet, and potential dipole kernels."""

    __strict_contract__ = True

    viscosity: Float64[Scalar]
    blob_radius: Float64[Scalar]
    kernel_id: str = eqx.field(static=True)

    def __init__(
        self,
        viscosity: ArrayLike,
        blob_radius: ArrayLike,
        /,
        *,
        kernel_id: str | None = None,
    ) -> None:
        mu_raw = _validate_real_scalar(viscosity, "viscosity")
        eps_raw = _validate_real_scalar(blob_radius, "blob_radius")
        mu = mu_raw.astype(jnp.float64)
        eps = eps_raw.astype(jnp.float64)

        traced = isinstance(mu, jax.core.Tracer) or isinstance(eps, jax.core.Tracer)
        if not traced:
            mu_f = float(mu)
            eps_f = float(eps)
            if not math.isfinite(mu_f) or mu_f <= 0.0:
                raise ValueError("viscosity must be a finite positive scalar.")
            if not math.isfinite(eps_f) or eps_f <= 0.0:
                raise ValueError("blob_radius must be a finite positive scalar.")
            generated = canonical_fingerprint(
                {
                    "kind": "regularized-stokes-kernel-3d",
                    "blob": "cortez-2005-algebraic-7-2",
                    "viscosity": mu_f,
                    "blob_radius": eps_f,
                }
            )
        else:
            generated = "regularized-stokes-kernel-3d-traced"

        self.viscosity = mu
        self.blob_radius = eps
        self.kernel_id = (
            generated
            if kernel_id is None
            else canonical_identifier(kernel_id, "kernel_id")
        )

    def stokeslet(self, targets: ArrayLike, sources: ArrayLike, /) -> Array:
        """Evaluate Cortez (2005) regularized Stokeslet blocks ``(Nt, Ns, 3, 3)``."""
        t_arr = _validate_point_batch(targets, "targets")
        s_arr = _validate_point_batch(sources, "sources")
        return _regularized_stokeslet_blocks(
            t_arr, s_arr, self.blob_radius, self.viscosity
        )

    def rotlet(self, targets: ArrayLike, sources: ArrayLike, /) -> Array:
        """Evaluate regularized rotlet blocks ``(Nt, Ns, 3, 3)`` with ``R T = T x r``."""
        t_arr = _validate_point_batch(targets, "targets")
        s_arr = _validate_point_batch(sources, "sources")
        return _regularized_rotlet_blocks(t_arr, s_arr, self.blob_radius, self.viscosity)

    def potential_dipole(self, targets: ArrayLike, sources: ArrayLike, /) -> Array:
        """Evaluate divergence-free regularized Stokes potential dipole ``(Nt, Ns, 3, 3)``."""
        t_arr = _validate_point_batch(targets, "targets")
        s_arr = _validate_point_batch(sources, "sources")
        return _regularized_potential_dipole_blocks(
            t_arr, s_arr, self.blob_radius, self.viscosity
        )


def assemble_mrs_point_force_matrix(
    force_points: ArrayLike,
    blob_radius: ArrayLike,
    viscosity: ArrayLike,
    /,
) -> Array:
    """Assemble the symmetric ``(3N, 3N)`` point-force regularized Stokeslet matrix."""
    pts = _validate_point_batch(force_points, "force_points")
    eps = _validate_real_scalar(blob_radius, "blob_radius")
    mu = _validate_real_scalar(viscosity, "viscosity")
    blocks = _regularized_stokeslet_blocks(pts, pts, eps, mu)
    count = pts.shape[0]
    return jnp.transpose(blocks, (0, 2, 1, 3)).reshape((3 * count, 3 * count))


def assemble_mrs_separated_matrix(
    force_points: ArrayLike,
    quad_points: ArrayLike,
    quad_weights: ArrayLike,
    chunk_points: ArrayLike,
    chunk_slots: ArrayLike,
    chunk_starts: ArrayLike,
    cell_count: int,
    blob_radius: ArrayLike,
    viscosity: ArrayLike,
    /,
) -> Array:
    """Assemble the ``(3N, 3M)`` separated-quadrature MRS matrix via bounded ``lax.scan``."""
    targets_raw = _validate_point_batch(force_points, "force_points")
    sources_raw = _validate_point_batch(quad_points, "quad_points")
    weights_raw = jnp.asarray(quad_weights)
    if (
        jnp.issubdtype(weights_raw.dtype, jnp.bool_)
        or jnp.issubdtype(weights_raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(weights_raw.dtype, jnp.number)
    ):
        raise TypeError("quad_weights must be real-valued.")
    eps_raw = _validate_real_scalar(blob_radius, "blob_radius")
    mu_raw = _validate_real_scalar(viscosity, "viscosity")
    cells = integer(cell_count, "cell_count")
    if cells < 1:
        raise ValueError("cell_count must be at least 1.")

    quad_idx, slots_i32, valid_chunks = _prepare_chunk_quad_indices(
        sources_raw,
        weights_raw,
        jnp.asarray(chunk_points),
        jnp.asarray(chunk_slots),
        jnp.asarray(chunk_starts),
        cells,
    )

    dtype = _promoted_real_dtype(targets_raw, sources_raw, weights_raw, eps_raw, mu_raw)
    targets = targets_raw.astype(dtype)
    sources = sources_raw.astype(dtype)
    weights = weights_raw.astype(dtype)
    eps = eps_raw.astype(dtype)
    mu = mu_raw.astype(dtype)
    num_targets = targets.shape[0]
    zero_f = jnp.asarray(0.0, dtype=dtype)

    def _scan_body(
        blocks_acc: Array,
        chunk: tuple[Array, Array, Array],
        /,
    ) -> tuple[Array, None]:
        c_qidx, c_slots, c_valid = chunk
        safe_q = jnp.where(c_valid, c_qidx, jnp.zeros_like(c_qidx))
        safe_slots = jnp.where(c_valid, c_slots, jnp.zeros_like(c_slots))
        c_sources = sources[safe_q]
        c_weights = jnp.where(c_valid, weights[safe_q], zero_f)
        c_blocks = _regularized_stokeslet_blocks(targets, c_sources, eps, mu)
        weighted = c_blocks * c_weights[None, :, None, None]
        blocks_acc = blocks_acc.at[:, safe_slots, :, :].add(weighted)
        return blocks_acc, None

    init_blocks = jnp.zeros((num_targets, cells, 3, 3), dtype=dtype)
    blocks_acc, _ = jax.lax.scan(
        _scan_body,
        init_blocks,
        (quad_idx, slots_i32, valid_chunks),
    )
    return jnp.transpose(blocks_acc, (0, 2, 1, 3)).reshape((3 * num_targets, 3 * cells))


def rigid_velocity_modes(
    points: ConvertibleToArray, center: ConvertibleToArray, /
) -> Array:
    """Return ``(3N, 6)`` rigid-body velocity modes ``[I_3, e_a x (x_m - center)]``."""
    pts_raw = _validate_point_batch(points, "points")
    center_raw = _validate_vector3(center, "center")
    dtype = _promoted_real_dtype(pts_raw, center_raw)
    pts = pts_raw.astype(dtype)
    c = center_raw.astype(dtype)

    num_pts = pts.shape[0]
    rel = pts - c[None, :]
    rx = rel[:, 0]
    ry = rel[:, 1]
    rz = rel[:, 2]
    z_arr = jnp.zeros_like(rx)

    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype)[None, :, :], (num_pts, 3, 3))
    # omega x (x - c) = [ (0, rz, -ry), (-rz, 0, rx), (ry, -rx, 0) ] @ omega
    rot_row0 = jnp.stack((z_arr, rz, -ry), axis=-1)
    rot_row1 = jnp.stack((-rz, z_arr, rx), axis=-1)
    rot_row2 = jnp.stack((ry, -rx, z_arr), axis=-1)
    rot_blocks = jnp.stack((rot_row0, rot_row1, rot_row2), axis=-2)

    modes = jnp.concatenate((eye3, rot_blocks), axis=-1)
    return modes.reshape((3 * num_pts, 6))


def wrench_projection(
    centroids: ConvertibleToArray,
    areas: ConvertibleToArray,
    center: ConvertibleToArray,
    /,
) -> Array:
    """Return ``(3N, 6)`` wrench projection ``W`` such that ``W^T f = (F, tau)``."""
    cent_raw = _validate_point_batch(centroids, "centroids")
    areas_raw = jnp.asarray(areas)
    if (
        jnp.issubdtype(areas_raw.dtype, jnp.bool_)
        or jnp.issubdtype(areas_raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(areas_raw.dtype, jnp.number)
    ):
        raise TypeError("areas must be real-valued.")
    if areas_raw.shape != (cent_raw.shape[0],):
        raise ValueError("areas must have shape (point_count,).")
    center_raw = _validate_vector3(center, "center")
    dtype = _promoted_real_dtype(cent_raw, areas_raw, center_raw)
    n_pts = cent_raw.shape[0]
    modes = rigid_velocity_modes(
        cent_raw.astype(dtype), center_raw.astype(dtype)
    ).reshape((n_pts, 3, 6))
    weighted = areas_raw.astype(dtype)[:, None, None] * modes
    return weighted.reshape((3 * n_pts, 6))


def force_sums(
    wrench_modes: ArrayLike,
    solved_forces: ArrayLike,
    /,
    *,
    block_depth: int = _DEFAULT_FORCE_SUM_BLOCK_DEPTH,
) -> Array:
    """Deterministic block-summed contraction ``wrench_modes^T @ solved_forces``.

    Partitions the contraction axis into fixed blocks of depth ``<= 248`` and
    accumulates them sequentially via ``lax.scan`` with optimization barriers so
    hybrid P/E-core L1d GEMM blocking cannot introduce reduction-order drift.
    """
    depth = integer(block_depth, "block_depth")
    if depth < 1 or depth > _MAX_FORCE_SUM_BLOCK_DEPTH:
        raise ValueError(
            f"block_depth must lie in [1, {_MAX_FORCE_SUM_BLOCK_DEPTH}]; got {depth}."
        )
    w_raw = _validate_real_array(wrench_modes, "wrench_modes")
    f_raw = _validate_real_array(solved_forces, "solved_forces")
    if w_raw.ndim != 2 or w_raw.shape[0] == 0 or w_raw.shape[1] == 0:
        raise ValueError("wrench_modes must be a non-empty 2-D array (K, D).")
    if f_raw.ndim not in (1, 2) or f_raw.shape[0] != w_raw.shape[0]:
        raise ValueError(
            "solved_forces must have shape (K,) or (K, C) matching wrench_modes.shape[0]."
        )

    dtype = _promoted_real_dtype(w_raw, f_raw)
    w_arr = w_raw.astype(dtype)
    squeeze_rhs = f_raw.ndim == 1
    f_arr = f_raw.astype(dtype)[:, None] if squeeze_rhs else f_raw.astype(dtype)

    k_len, d_out = w_arr.shape
    c_cols = f_arr.shape[1]
    num_blocks = (k_len + depth - 1) // depth
    padded = num_blocks * depth
    pad_len = padded - k_len
    if pad_len > 0:
        w_arr = jnp.concatenate((w_arr, jnp.zeros((pad_len, d_out), dtype=dtype)), axis=0)
        f_arr = jnp.concatenate(
            (f_arr, jnp.zeros((pad_len, c_cols), dtype=dtype)), axis=0
        )

    w_blocks = w_arr.reshape((num_blocks, depth, d_out))
    f_blocks = f_arr.reshape((num_blocks, depth, c_cols))

    def _accum_block(
        acc: Array,
        pair: tuple[Array, Array],
        /,
    ) -> tuple[Array, None]:
        w_blk, f_blk = pair
        partial_sum = jax.lax.optimization_barrier(
            jnp.matmul(jnp.swapaxes(w_blk, -1, -2), f_blk, precision=_HIGHEST)
        )
        return acc + partial_sum, None

    init = jnp.zeros((d_out, c_cols), dtype=dtype)
    total, _ = jax.lax.scan(_accum_block, init, (w_blocks, f_blocks))
    return total[:, 0] if squeeze_rhs else total


def rotate_block_matrix(matrix_3n: ArrayLike, rotation_3x3: ArrayLike, /) -> Array:
    """Apply block-diagonal similarity transform ``(I_N kron Q) A (I_N kron Q)^T``."""
    mat_raw = jnp.asarray(matrix_3n)
    if (
        jnp.issubdtype(mat_raw.dtype, jnp.bool_)
        or jnp.issubdtype(mat_raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(mat_raw.dtype, jnp.number)
    ):
        raise TypeError("matrix_3n must be real-valued.")
    if mat_raw.ndim != 2 or mat_raw.shape[0] != mat_raw.shape[1]:
        raise ValueError("matrix_3n must be a square 2-D array (3N, 3N).")
    dim = mat_raw.shape[0]
    if dim == 0 or dim % 3 != 0:
        raise ValueError("matrix_3n dimension must be a positive multiple of 3.")
    rot_raw = _validate_rotation3(rotation_3x3)

    dtype = _promoted_real_dtype(mat_raw, rot_raw)
    n_nodes = dim // 3
    blocks = mat_raw.astype(dtype).reshape((n_nodes, 3, n_nodes, 3))
    rot = rot_raw.astype(dtype)
    left = ein.contract(
        "ab,mbnc->manc",
        rot,
        blocks,
        use_blas=False,
        precision=_HIGHEST,
    )
    rotated = ein.contract(
        "manc,dc->mand",
        left,
        rot,
        use_blas=False,
        precision=_HIGHEST,
    )
    return rotated.reshape((dim, dim))


def rotate_resistance_6x6(resistance_6x6: ArrayLike, rotation_3x3: ArrayLike, /) -> Array:
    """Rotate a 6x6 grand resistance tensor via ``diag(Q, Q) R diag(Q, Q)^T``."""
    res_raw = jnp.asarray(resistance_6x6)
    if (
        jnp.issubdtype(res_raw.dtype, jnp.bool_)
        or jnp.issubdtype(res_raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(res_raw.dtype, jnp.number)
    ):
        raise TypeError("resistance_6x6 must be real-valued.")
    if res_raw.shape != (6, 6):
        raise ValueError("resistance_6x6 must have shape (6, 6).")
    rot_raw = _validate_rotation3(rotation_3x3)

    dtype = _promoted_real_dtype(res_raw, rot_raw)
    res = res_raw.astype(dtype)
    rot = rot_raw.astype(dtype)
    zero3 = jnp.zeros((3, 3), dtype=dtype)
    top = jnp.concatenate((rot, zero3), axis=1)
    bot = jnp.concatenate((zero3, rot), axis=1)
    t_mat = jnp.concatenate((top, bot), axis=0)
    tmp = jnp.matmul(t_mat, res, precision=_HIGHEST)
    return jnp.matmul(tmp, jnp.swapaxes(t_mat, -1, -2), precision=_HIGHEST)


# ---------------------------------------------------------------------------
# Body-frame MRS cache with custom-JVP held_or_made shape differentiation
# ---------------------------------------------------------------------------


type _StaticMRSBuildContext = tuple[
    ParameterSchema,
    GeometryTolerance,
    MRSFormulation,
    int,
]
type _MRSLiveInputs = tuple[tuple[Array, ...], Array, Array, Array]
type _MRSCachedArrays = tuple[
    Array,  # free_matrix (3N, 3N)
    Array,  # free_resistance (6, 6)
    Array,  # force_points (N, 3)
    Array,  # cell_centroids (N, 3)
    Array,  # cell_areas (N,)
    Array,  # quad_points (Q, 3)
    Array,  # quad_weights (Q,)
    Array,  # blob_radius ()
    Array,  # reference_center (3,)
    Array,  # solve_ok () bool
]


def _mrs_linear_policy(formulation: MRSFormulation, /) -> LinearSolvePolicy:
    derivative_solve = LinearDerivativeSolvePolicy(route="primal-factors")
    match formulation:
        case "point-force":
            return LinearSolvePolicy(
                DenseCholesky(),
                differentiation=DifferentiationPolicy("mathematical"),
                derivative_solve=derivative_solve,
                failure=FailurePolicy("status"),
            )
        case "separated-quadrature":
            return LinearSolvePolicy(
                DenseLU(),
                differentiation=DifferentiationPolicy("mathematical"),
                derivative_solve=derivative_solve,
                failure=FailurePolicy("status"),
            )
        case _:
            assert_never(formulation)


def _solve_body_frame_mrs_raw(
    static_ctx: _StaticMRSBuildContext,
    kernel: GeometryKernel,
    discretization: PreparedSurfaceDiscretization,
    live_inputs: _MRSLiveInputs,
    /,
) -> tuple[_MRSCachedArrays, LinearSolveResult]:
    schema, tolerance, formulation, block_depth = static_ctx
    theta_values, viscosity, blob_ratio, ref_center = live_inputs
    live_geom = CompiledGeometry(
        kernel,
        DesignState(schema, theta_values),
        tolerance=tolerance,
    )
    eval_surf = discretization.evaluate(live_geom)
    dtype = inexact_result_type(
        jnp.result_type(
            eval_surf.force_points.dtype,
            viscosity.dtype,
            blob_ratio.dtype,
            ref_center.dtype,
        )
    )
    mu = viscosity.astype(dtype)
    ratio = blob_ratio.astype(dtype)
    center = ref_center.astype(dtype)
    n_nodes = discretization.num_force_nodes
    inv_n = jnp.asarray(1.0 / float(n_nodes), dtype=dtype)
    eps = ratio * jnp.sqrt(
        jnp.maximum(eval_surf.total_area.astype(dtype) * inv_n, jnp.finfo(dtype).tiny)
    )

    modes = rigid_velocity_modes(eval_surf.force_points, center)
    match formulation:
        case "separated-quadrature":
            a_free = assemble_mrs_separated_matrix(
                eval_surf.force_points,
                eval_surf.quad_points,
                eval_surf.quad_weights,
                discretization.chunk_quad_indices,
                discretization.chunk_slots,
                discretization.chunk_starts,
                n_nodes,
                eps,
                mu,
            )
            wrench_mat = wrench_projection(
                eval_surf.cell_centroids, eval_surf.cell_areas, center
            )
            op = DenseLinearOperator(a_free)
        case "point-force":
            a_free = assemble_mrs_point_force_matrix(eval_surf.force_points, eps, mu)
            wrench_mat = modes
            props = OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                },
            )
            op = DenseLinearOperator(a_free, properties=props)
        case _:
            assert_never(formulation)

    solve_result = solve(
        LinearSystem(op, problem_id="mrs-body-frame-free-space"),
        modes,
        policy=_mrs_linear_policy(formulation),
    )
    solved_forces = jnp.asarray(solve_result.value, dtype=dtype)
    r_free = force_sums(wrench_mat, solved_forces, block_depth=block_depth)
    solve_ok = jnp.all(solve_result.successful)
    arrays: _MRSCachedArrays = (
        a_free,
        r_free,
        eval_surf.force_points.astype(dtype),
        eval_surf.cell_centroids.astype(dtype),
        eval_surf.cell_areas.astype(dtype),
        eval_surf.quad_points.astype(dtype),
        eval_surf.quad_weights.astype(dtype),
        eps,
        center,
        solve_ok,
    )
    return arrays, solve_result


def _build_body_frame_mrs_arrays(
    static_ctx: _StaticMRSBuildContext,
    kernel: GeometryKernel,
    discretization: PreparedSurfaceDiscretization,
    live_inputs: _MRSLiveInputs,
    /,
) -> _MRSCachedArrays:
    arrays, _ = _solve_body_frame_mrs_raw(static_ctx, kernel, discretization, live_inputs)
    return arrays


def _inputs_equal(live: _MRSLiveInputs, cached: _MRSLiveInputs, /) -> Array:
    live_theta, live_mu, live_ratio, live_center = live
    cached_theta, cached_mu, cached_ratio, cached_center = cached
    same = (
        jnp.array_equal(live_mu, cached_mu)
        & jnp.array_equal(live_ratio, cached_ratio)
        & jnp.array_equal(live_center, cached_center)
    )
    for lv, cv in zip(live_theta, cached_theta, strict=True):
        same = same & jnp.array_equal(lv, cv)
    return same


type _MRSCachedTangents = tuple[
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
    Array | SymbolicZero,
]


def _is_symbolic_zero_tree(tree: object, /) -> bool:
    return all(isinstance(leaf, SymbolicZero) for leaf in jax.tree.leaves(tree))


def _materialize_leaf_tangent(primal: Array, tangent: Array | SymbolicZero, /) -> Array:
    if isinstance(tangent, SymbolicZero):
        if eqx.is_inexact_array(primal):
            return jnp.zeros_like(primal)
        return jnp.zeros(primal.shape, dtype=jax.dtypes.float0)
    return tangent


def _materialize_tangents[T](primals: T, tangents: object, /) -> T:
    return jax.tree.map(_materialize_leaf_tangent, primals, tangents)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _held_or_made_mrs(
    static_ctx: _StaticMRSBuildContext,
    kernel: GeometryKernel,
    discretization: PreparedSurfaceDiscretization,
    live_inputs: _MRSLiveInputs,
    cached_inputs: _MRSLiveInputs,
    cached_outputs: _MRSCachedArrays,
    /,
) -> _MRSCachedArrays:
    same = _inputs_equal(live_inputs, cached_inputs)
    return jax.lax.cond(
        same,
        lambda _: cached_outputs,
        lambda li: _build_body_frame_mrs_arrays(static_ctx, kernel, discretization, li),
        live_inputs,
    )


def _held_or_made_mrs_jvp(
    static_ctx: _StaticMRSBuildContext,
    primals: tuple[
        GeometryKernel,
        PreparedSurfaceDiscretization,
        _MRSLiveInputs,
        _MRSLiveInputs,
        _MRSCachedArrays,
    ],
    tangents: tuple[object, object, object, object, object],
) -> tuple[_MRSCachedArrays, _MRSCachedTangents]:
    kernel, discretization, live_inputs, cached_inputs, cached_outputs = primals
    t_kernel, t_disc, t_live, _, _ = tangents
    if _is_symbolic_zero_tree((t_kernel, t_disc, t_live)):
        out = _held_or_made_mrs(
            static_ctx,
            kernel,
            discretization,
            live_inputs,
            cached_inputs,
            cached_outputs,
        )
        zero_out: _MRSCachedTangents = (
            SymbolicZero(jax.typeof(out[0]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[1]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[2]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[3]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[4]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[5]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[6]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[7]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[8]).to_tangent_aval()),
            SymbolicZero(jax.typeof(out[9]).to_tangent_aval()),
        )
        return out, zero_out

    if not _is_symbolic_zero_tree((t_kernel, t_disc)):
        raise ValueError(
            "Differentiating BodyFrameMRSCache with respect to GeometryKernel or "
            "PreparedSurfaceDiscretization leaves is not supported; differentiate "
            "with respect to geometry state parameters, viscosity, blob_ratio, or "
            "reference_center_body."
        )

    mat_live = _materialize_tangents(live_inputs, t_live)

    def _recompute(li: _MRSLiveInputs) -> _MRSCachedArrays:
        return _build_body_frame_mrs_arrays(static_ctx, kernel, discretization, li)

    primal_out, tangent_out = jax.jvp(
        jax.checkpoint(_recompute),
        (live_inputs,),
        (mat_live,),
    )
    return primal_out, tangent_out


_held_or_made_mrs.defjvp(_held_or_made_mrs_jvp, symbolic_zeros=True)


@final
class BodyFrameMRSEvaluation(StrictModule, NonTrainableState):
    """Evaluated body-frame MRS free-space operator, resistance, and surface data."""

    free_matrix: Array
    free_resistance: Array
    force_points: Array
    cell_centroids: Array
    cell_areas: Array
    quad_points: Array
    quad_weights: Array
    blob_radius: Array
    reference_center: Array
    solve_ok: Array


@final
class BodyFrameMRSCache(StrictModule, NonTrainableState):
    """Cached body-frame MRS free-space operator with exact shape-AD ``held_or_made``.

    At fixed geometry (``geometry.state.values == cached_theta``), ``evaluate``
    returns precomputed body-frame ``A_free`` and ``R_free`` in ``O(1)``. When
    geometry parameters move, ``evaluate`` recomputes cleanly without staleness.
    Forward and reverse derivatives with respect to geometry parameters,
    viscosity, blob ratio, or reference center propagate through
    ``@jax.custom_jvp`` + ``jax.checkpoint`` even at the exact cached point.
    """

    __strict_contract__ = True

    geometry: CompiledGeometry
    discretization: PreparedSurfaceDiscretization
    viscosity: Float64[Scalar]
    blob_ratio: Float64[Scalar]
    reference_center_body: Float64[_SpaceDim]
    formulation: MRSFormulation = eqx.field(static=True)
    block_depth: int = eqx.field(static=True)
    cached_theta: tuple[Array, ...]
    cached_viscosity: Float64[Scalar]
    cached_blob_ratio: Float64[Scalar]
    cached_reference_center_body: Float64[_SpaceDim]
    cached_free_matrix: Array
    cached_free_resistance: Array
    cached_force_points: Array
    cached_cell_centroids: Array
    cached_cell_areas: Array
    cached_quad_points: Array
    cached_quad_weights: Array
    cached_blob_radius: Float64[Scalar]
    cached_solve_ok: Array
    cached_linear_result: LinearSolveResult
    cache_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: CompiledGeometry,
        discretization: PreparedSurfaceDiscretization,
        /,
        *,
        viscosity: ArrayLike,
        blob_ratio: ArrayLike = 0.25,
        formulation: MRSFormulation = "separated-quadrature",
        reference_center_body: ConvertibleToArray = (0.0, 0.0, 0.0),
        block_depth: int = _DEFAULT_FORCE_SUM_BLOCK_DEPTH,
    ) -> None:
        formulation_ = parse(formulation, MRSFormulation, "formulation")
        depth = integer(block_depth, "block_depth")
        if depth < 1 or depth > _MAX_FORCE_SUM_BLOCK_DEPTH:
            raise ValueError(
                f"block_depth must lie in [1, {_MAX_FORCE_SUM_BLOCK_DEPTH}]; got {depth}."
            )
        mu = _validate_real_scalar(viscosity, "viscosity").astype(jnp.float64)
        ratio = _validate_real_scalar(blob_ratio, "blob_ratio").astype(jnp.float64)
        center = _validate_vector3(reference_center_body, "reference_center_body").astype(
            jnp.float64
        )
        if not isinstance(mu, jax.core.Tracer):
            if not math.isfinite(float(mu)) or float(mu) <= 0.0:
                raise ValueError("viscosity must be finite and positive.")
        if not isinstance(ratio, jax.core.Tracer):
            if not math.isfinite(float(ratio)) or float(ratio) <= 0.0:
                raise ValueError("blob_ratio must be finite and positive.")
        if not isinstance(center, jax.core.Tracer):
            if not bool(jnp.all(jnp.isfinite(center))):
                raise ValueError("reference_center_body must be finite.")

        static_ctx: _StaticMRSBuildContext = (
            geometry.schema,
            geometry.tolerance,
            formulation_,
            depth,
        )
        cached_theta = tuple(jnp.asarray(v) for v in geometry.state.values)
        live_inputs: _MRSLiveInputs = (cached_theta, mu, ratio, center)
        arrays, linear_result = _solve_body_frame_mrs_raw(
            static_ctx,
            geometry.kernel,
            discretization,
            live_inputs,
        )

        self.geometry = geometry
        self.discretization = discretization
        self.viscosity = mu
        self.blob_ratio = ratio
        self.reference_center_body = center
        self.formulation = formulation_
        self.block_depth = depth
        self.cached_theta = cached_theta
        self.cached_viscosity = mu
        self.cached_blob_ratio = ratio
        self.cached_reference_center_body = center
        self.cached_free_matrix = arrays[0]
        self.cached_free_resistance = arrays[1]
        self.cached_force_points = arrays[2]
        self.cached_cell_centroids = arrays[3]
        self.cached_cell_areas = arrays[4]
        self.cached_quad_points = arrays[5]
        self.cached_quad_weights = arrays[6]
        self.cached_blob_radius = arrays[7]
        self.cached_solve_ok = arrays[9]
        self.cached_linear_result = linear_result
        self.cache_id = canonical_fingerprint(
            {
                "kind": "body-frame-mrs-cache",
                "discretization": discretization.prepared_id,
                "schema": geometry.schema.schema_id,
                "formulation": formulation_,
                "block_depth": depth,
                "viscosity": array_tree_fingerprint(mu),
                "blob_ratio": array_tree_fingerprint(ratio),
                "reference_center_body": array_tree_fingerprint(center),
                "theta": array_tree_fingerprint(cached_theta),
            }
        )

    @checked
    def evaluate(
        self,
        geometry: CompiledGeometry | None = None,
        /,
    ) -> BodyFrameMRSEvaluation:
        """Return body-frame MRS arrays via ``held_or_made`` (cached or fresh + AD)."""
        live_geom = self.geometry if geometry is None else geometry
        if live_geom.schema != self.geometry.schema:
            raise ValueError(
                "Live geometry schema must match BodyFrameMRSCache baseline schema."
            )
        if type(live_geom.kernel) is not type(self.geometry.kernel):
            raise ValueError(
                "Live geometry kernel type must match BodyFrameMRSCache baseline kernel."
            )
        static_ctx: _StaticMRSBuildContext = (
            self.geometry.schema,
            self.geometry.tolerance,
            self.formulation,
            self.block_depth,
        )
        live_inputs: _MRSLiveInputs = (
            live_geom.state.values,
            self.viscosity,
            self.blob_ratio,
            self.reference_center_body,
        )
        cached_inputs: _MRSLiveInputs = (
            self.cached_theta,
            self.cached_viscosity,
            self.cached_blob_ratio,
            self.cached_reference_center_body,
        )
        cached_outputs: _MRSCachedArrays = (
            self.cached_free_matrix,
            self.cached_free_resistance,
            self.cached_force_points,
            self.cached_cell_centroids,
            self.cached_cell_areas,
            self.cached_quad_points,
            self.cached_quad_weights,
            self.cached_blob_radius,
            self.cached_reference_center_body,
            self.cached_solve_ok,
        )
        out = _held_or_made_mrs(
            static_ctx,
            live_geom.kernel,
            self.discretization,
            live_inputs,
            cached_inputs,
            cached_outputs,
        )
        return BodyFrameMRSEvaluation(
            free_matrix=out[0],
            free_resistance=out[1],
            force_points=out[2],
            cell_centroids=out[3],
            cell_areas=out[4],
            quad_points=out[5],
            quad_weights=out[6],
            blob_radius=out[7],
            reference_center=out[8],
            solve_ok=out[9],
        )


__all__ = [
    "BodyFrameMRSCache",
    "BodyFrameMRSEvaluation",
    "MRSFormulation",
    "RegularizedStokesKernel3D",
    "assemble_mrs_point_force_matrix",
    "assemble_mrs_separated_matrix",
    "force_sums",
    "rigid_velocity_modes",
    "rotate_block_matrix",
    "rotate_resistance_6x6",
    "wrench_projection",
]
