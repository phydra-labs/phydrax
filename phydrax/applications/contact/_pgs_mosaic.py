#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""World-batched matrix-free whitened block-PGS primitive with Mosaic GPU lowering.

One JAX primitive (:data:`_pgs_whitened_p`) executes bounded Gauss-Seidel sweeps
over mass-whitened contact rows ``Z_i = J_i Pᵀ L⁻ᵀ`` with ``O(row_nnz)``
incremental updates on the whitened generalized momentum ``y = Zᵀ p``.

* Leading world axis ``W``: operands have leading extent ``W`` or ``1``; extent-1
  operands are shared across worlds in place without tiling. ``jax.vmap`` folds
  leading world axes into ``W``.
* On an admitted CUDA target (Ampere or newer, via
  :func:`phydrax.backends._mosaic.lower_mosaic_or_reference`), the primitive
  lowers to one Mosaic GPU kernel with one thread per world executing the full
  sweep loop on device without per-iteration kernel launches.
* Any other target, dtype, or shape lowers the canonical JAX reference.
  Derivatives (:func:`jax.jvp` / :func:`jax.vjp`) always differentiate the
  canonical reference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax._src import dispatch
from jax._src.core import ShapedArray
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike, DTypeLike

from ...backends._mosaic import lower_mosaic_or_reference
from ...ein import contract
from ...typing import parse
from ._cone import _elliptic_friction_diagonal, ContactBlockLaw
from ._cone_pgs import (
    _solve_coulomb_general,
    PGSLocalSolverKind,
    solve_bilateral_block_subproblem,
    solve_box_block_subproblem,
    solve_elliptic_cone_block_subproblem,
)


if TYPE_CHECKING:
    from jax.extend.mlir import ir


type Tangent = Array | ad.Zero

_TILE = 128
_MAXIMUM_CONTACTS = 512
_MAXIMUM_DOFS = 256
_MAXIMUM_ROW_NNZ = 64
_MAXIMUM_ITERATIONS = 256
_INT32_LIMIT = (1 << 31) - 1
_NATIVE_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_NATIVE_INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))


def _solve_2x2_sym_linear(
    m00: Array,
    m01: Array,
    m11: Array,
    v0: Array,
    v1: Array,
    active: Array,
    tiny: Array,
    /,
) -> tuple[Array, Array]:
    """Basis-free 2x2 symmetric linear solve ``M^{-1} v`` masked by ``active``."""
    zero = jnp.asarray(0.0, dtype=m00.dtype)
    one = jnp.asarray(1.0, dtype=m00.dtype)
    det = m00 * m11 - m01 * m01
    det_ok = active & (det > tiny)
    safe_det = jnp.where(det_ok, det, one)
    x0 = jnp.where(det_ok, (m11 * v0 - m01 * v1) / safe_det, zero)
    x1 = jnp.where(det_ok, (-m01 * v0 + m00 * v1) / safe_det, zero)
    return x0, x1


def _locate_2d_disk_eigen_state(
    g00: Array,
    g01: Array,
    g11: Array,
    b0: Array,
    b1: Array,
    radius: Array,
    regularization: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Locate 2D disk branch, eigenframe, and secular root under stop_gradient."""
    zero = jnp.asarray(0.0, dtype=g00.dtype)
    one = jnp.asarray(1.0, dtype=g00.dtype)
    half = jnp.asarray(0.5, dtype=g00.dtype)
    tiny = jnp.asarray(jnp.finfo(g00.dtype).tiny, dtype=g00.dtype)

    g00_sg = jax.lax.stop_gradient(g00)
    g01_sg = jax.lax.stop_gradient(g01)
    g11_sg = jax.lax.stop_gradient(g11)
    b0_sg = jax.lax.stop_gradient(b0)
    b1_sg = jax.lax.stop_gradient(b1)
    r_sg = jax.lax.stop_gradient(radius)

    trace = g00_sg + g11_sg
    diff = g00_sg - g11_sg
    hyp_sq = diff * diff + 4.0 * g01_sg * g01_sg
    hyp_pos = hyp_sq > zero
    hyp = jnp.where(hyp_pos, jnp.sqrt(jnp.where(hyp_pos, hyp_sq, one)), zero)
    lam1 = jnp.maximum(half * (trace + hyp), zero)
    lam2 = jnp.maximum(half * (trace - hyp), zero)

    # Kahan/Wilkinson eigenvector branching avoids underflow when g00 < g11 and |g01| is tiny.
    off_zero = jnp.abs(g01_sg) <= tiny
    ge = g00_sg >= g11_sg
    c_raw = jnp.where(
        off_zero,
        jnp.where(ge, one, zero),
        jnp.where(ge, half * (diff + hyp), g01_sg),
    )
    s_raw = jnp.where(
        off_zero,
        jnp.where(ge, zero, one),
        jnp.where(ge, g01_sg, half * (hyp - diff)),
    )
    v_norm_sq = c_raw * c_raw + s_raw * s_raw
    v_norm = jnp.sqrt(jnp.maximum(v_norm_sq, tiny))
    c = c_raw / v_norm
    s = s_raw / v_norm

    gb1 = c * b0_sg + s * b1_sg
    gb2 = -s * b0_sg + c * b1_sg
    l1_safe = jnp.maximum(lam1, regularization)
    l2_safe = jnp.maximum(lam2, regularization)
    l1_pos = lam1 > regularization
    l2_pos = lam2 > regularization
    can_t1 = l1_pos | (jnp.abs(gb1) <= tiny)
    can_t2 = l2_pos | (jnp.abs(gb2) <= tiny)
    t1_unc = jnp.where(l1_pos, -gb1 / l1_safe, zero)
    t2_unc = jnp.where(l2_pos, -gb2 / l2_safe, zero)
    unc_norm_sq = t1_unc * t1_unc + t2_unc * t2_unc

    r_pos = r_sg > zero
    r_safe = jnp.where(r_pos, r_sg, one)
    interior = r_pos & can_t1 & can_t2 & (unc_norm_sq <= r_sg * r_sg)
    gb_sq = gb1 * gb1 + gb2 * gb2
    gb_pos = gb_sq > zero
    on_boundary = r_pos & (~interior) & gb_pos

    gb_norm = jnp.where(gb_pos, jnp.sqrt(jnp.where(gb_pos, gb_sq, one)), zero)
    nu_lo = jnp.maximum(
        zero,
        jnp.maximum(jnp.abs(gb1) / r_safe - lam1, jnp.abs(gb2) / r_safe - lam2),
    )
    nu_hi = jnp.maximum(nu_lo, gb_norm / r_safe - lam2)
    val_tol = (
        jnp.asarray(16.0, dtype=g00.dtype) * jnp.finfo(g00.dtype).eps * (r_safe * r_safe)
    )

    def newton_step(
        _: Array, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        nu, lo, hi = carry
        d1 = jnp.maximum(lam1 + nu, tiny)
        d2 = jnp.maximum(lam2 + nu, tiny)
        q1 = gb1 / d1
        q2 = gb2 / d2
        val = q1 * q1 + q2 * q2 - r_safe * r_safe
        deriv = -2.0 * (q1 * q1 / d1 + q2 * q2 / d2)
        new_lo = jnp.where(val > zero, nu, lo)
        new_hi = jnp.where(val <= zero, nu, hi)
        safe_deriv = jnp.where(jnp.abs(deriv) > tiny, deriv, -one)
        trial = nu - val / safe_deriv
        converged = jnp.abs(val) <= val_tol
        inside = (trial >= new_lo) & (trial <= new_hi)
        next_nu = jnp.where(
            converged, nu, jnp.where(inside, trial, half * (new_lo + new_hi))
        )
        return next_nu, new_lo, new_hi

    nu_converged, _, _ = jax.lax.fori_loop(0, 12, newton_step, (nu_lo, nu_lo, nu_hi))
    nu_root = jax.lax.stop_gradient(
        jnp.where(on_boundary, jnp.maximum(nu_converged, zero), zero)
    )
    return nu_root, interior, on_boundary, l1_pos, l2_pos, c, s, r_pos


def _solve_2d_disk_scalar(
    g00: Array,
    g01: Array,
    g11: Array,
    b0: Array,
    b1: Array,
    radius: Array,
    regularization: Array,
    /,
) -> tuple[Array, Array]:
    """Exact 2x2 Coulomb disk trust-region solver with basis-free smooth AD."""
    zero = jnp.asarray(0.0, dtype=g00.dtype)
    one = jnp.asarray(1.0, dtype=g00.dtype)
    tiny = jnp.asarray(jnp.finfo(g00.dtype).tiny, dtype=g00.dtype)

    nu_root, interior, on_boundary, l1_pos, l2_pos, c, s, r_pos = (
        _locate_2d_disk_eigen_state(g00, g01, g11, b0, b1, radius, regularization)
    )

    # Full-rank interior solve directly in basis-free 2x2 coordinates.
    full_rank_interior = interior & l1_pos & l2_pos
    t0_full, t1_full = _solve_2x2_sym_linear(
        g00, g01, g11, -b0, -b1, full_rank_interior, tiny
    )

    # Rank-1 interior solve via stop-gradient principal direction Rayleigh quotient.
    rank1_interior = interior & l1_pos & (~l2_pos)
    l1_ray = c * c * g00 + 2.0 * c * s * g01 + s * s * g11
    safe_l1_ray = jnp.where(rank1_interior & (l1_ray > tiny), l1_ray, one)
    gb1_live = c * b0 + s * b1
    t_r1_mag = jnp.where(rank1_interior, -gb1_live / safe_l1_ray, zero)
    t0_r1 = c * t_r1_mag
    t1_r1 = s * t_r1_mag

    # Active boundary solve: one-step basis-free IFT Newton polish at nu_root.
    m00_r = g00 + nu_root
    m11_r = g11 + nu_root
    tr0, tr1 = _solve_2x2_sym_linear(m00_r, g01, m11_r, -b0, -b1, on_boundary, tiny)
    ur0, ur1 = _solve_2x2_sym_linear(m00_r, g01, m11_r, tr0, tr1, on_boundary, tiny)
    r_live = jnp.where(r_pos, radius, one)
    val_r = tr0 * tr0 + tr1 * tr1 - r_live * r_live
    deriv_r = -2.0 * (tr0 * ur0 + tr1 * ur1)
    safe_deriv_r = jnp.where(on_boundary & (jnp.abs(deriv_r) > tiny), deriv_r, -one)
    nu_step = jnp.where(on_boundary, nu_root - val_r / safe_deriv_r, zero)
    nu_star = jnp.maximum(nu_step, zero)
    t0_bnd, t1_bnd = _solve_2x2_sym_linear(
        g00 + nu_star, g01, g11 + nu_star, -b0, -b1, on_boundary, tiny
    )

    t0_int = jnp.where(
        full_rank_interior, t0_full, jnp.where(rank1_interior, t0_r1, zero)
    )
    t1_int = jnp.where(
        full_rank_interior, t1_full, jnp.where(rank1_interior, t1_r1, zero)
    )
    return (
        jnp.where(on_boundary, t0_bnd, t0_int),
        jnp.where(on_boundary, t1_bnd, t1_int),
    )


def _project_2d_disk_scalar(
    p0: Array,
    p1: Array,
    radius: Array,
    /,
) -> tuple[Array, Array]:
    """Radially project a 2D tangent impulse onto the disk of radius ``radius``."""
    zero = jnp.asarray(0.0, dtype=p0.dtype)
    one = jnp.asarray(1.0, dtype=p0.dtype)
    norm_sq = p0 * p0 + p1 * p1
    pos = norm_sq > zero
    norm = jnp.where(pos, jnp.sqrt(jnp.where(pos, norm_sq, one)), zero)
    r_pos = radius > zero
    exceeds = norm > radius
    scale = jnp.where(
        exceeds,
        jnp.where(r_pos & pos, radius / jnp.where(pos, norm, one), zero),
        one,
    )
    return p0 * scale, p1 * scale


def _pgs_whitened_world(
    z_values: Array,
    z_dofs: Array,
    z_mask: Array,
    diagonal_blocks: Array,
    free_velocity: Array,
    compliance: Array,
    friction: Array,
    adhesion: Array,
    valid: Array,
    initial_impulse: Array,
    /,
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
) -> tuple[Array, Array]:
    """Canonical single-world whitened Matrix-Free Block-PGS sweep."""
    contact_count = z_values.shape[0]
    row_nnz = z_values.shape[2]
    dtype = z_values.dtype
    reg = jnp.asarray(regularization, dtype=dtype)
    omega = jnp.asarray(relaxation, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    safe_dofs = jnp.clip(z_dofs, 0, max(dof_count - 1, 0))
    active_entries = z_mask & valid[:, None]
    masked_z = jnp.where(active_entries[:, None, :], z_values, zero)

    impulse0 = jnp.where(valid[:, None], initial_impulse, zero)
    y0 = jnp.zeros((dof_count,), dtype=dtype)
    has_dofs = dof_count > 0 and row_nnz > 0
    if contact_count > 0 and has_dofs:
        contrib = jnp.sum(masked_z * impulse0[:, :, None], axis=1)
        y0 = y0.at[safe_dofs.reshape((-1,))].add(contrib.reshape((-1,)))

    if contact_count == 0 or iterations == 0:
        return impulse0, y0

    def update_contact(idx: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        p, y = carry
        p_old = p[idx]
        z_i = masked_z[idx]
        comp_i = compliance[idx]
        if has_dofs:
            dofs_i = safe_dofs[idx]
            zy_i = jnp.sum(z_i * y[dofs_i][None, :], axis=-1)
        else:
            zy_i = jnp.zeros((3,), dtype=dtype)
        w_i = free_velocity[idx] + comp_i * p_old + zy_i
        g_i = diagonal_blocks[idx]
        g00_eff = g_i[0, 0] + comp_i[0]
        g11_eff = g_i[1, 1] + comp_i[1]
        g22_eff = g_i[2, 2] + comp_i[2]
        g12 = g_i[1, 2]

        # Normal Gauss-Seidel update with tensile adhesion floor -a_max.
        g_nn = jnp.maximum(g00_eff, reg)
        p_n_trial = p_old[0] - omega * w_i[0] / g_nn
        p_n_new = jnp.maximum(p_n_trial, -adhesion[idx])
        dp_n = p_n_new - p_old[0]

        # Effective tangent RHS after normal update: b_t = w_t + G_tn dp_n - G_tt_eff p_t_old.
        b_t0 = w_i[1] + g_i[1, 0] * dp_n - g11_eff * p_old[1] - g12 * p_old[2]
        b_t1 = w_i[2] + g_i[2, 0] * dp_n - g_i[2, 1] * p_old[1] - g22_eff * p_old[2]
        radius = friction[idx] * jnp.maximum(p_n_new + adhesion[idx], zero)
        t0_exact, t1_exact = _solve_2d_disk_scalar(
            g11_eff, g12, g22_eff, b_t0, b_t1, radius, reg
        )
        p_t0_rel = p_old[1] + omega * (t0_exact - p_old[1])
        p_t1_rel = p_old[2] + omega * (t1_exact - p_old[2])
        p_t0_new, p_t1_new = _project_2d_disk_scalar(p_t0_rel, p_t1_rel, radius)
        p_cand = jnp.stack((p_n_new, p_t0_new, p_t1_new), axis=-1)
        p_new = jnp.where(valid[idx], p_cand, zero)
        dp = p_new - p_old
        if has_dofs:
            y_next = y.at[safe_dofs[idx]].add(jnp.sum(z_i * dp[:, None], axis=0))
        else:
            y_next = y
        return p.at[idx].set(p_new), y_next

    def sweep(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        state = jax.lax.fori_loop(0, contact_count, update_contact, carry)
        if symmetric:

            def reverse_step(
                step: Array, inner: tuple[Array, Array]
            ) -> tuple[Array, Array]:
                return update_contact(contact_count - 1 - step, inner)

            state = jax.lax.fori_loop(0, contact_count, reverse_step, state)
        return state

    return jax.lax.fori_loop(0, iterations, sweep, (impulse0, y0))


def _pgs_whitened_reference(
    z_values: Array,
    z_dofs: Array,
    z_mask: Array,
    diagonal_blocks: Array,
    free_velocity: Array,
    compliance: Array,
    friction: Array,
    adhesion: Array,
    valid: Array,
    initial_impulse: Array,
    /,
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
) -> tuple[Array, Array]:
    """World-batched canonical reference; extent-1 operands are shared in place."""
    operands = (
        z_values,
        z_dofs,
        z_mask,
        diagonal_blocks,
        free_velocity,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
    )
    worlds = max(value.shape[0] for value in operands)
    in_axes = tuple(None if value.shape[0] == 1 else 0 for value in operands)
    squeezed = tuple(value[0] if value.shape[0] == 1 else value for value in operands)
    if all(axis is None for axis in in_axes):
        imp, mom = _pgs_whitened_world(
            *squeezed,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
        )
        return (
            jnp.broadcast_to(imp[None], (worlds,) + imp.shape),
            jnp.broadcast_to(mom[None], (worlds,) + mom.shape),
        )
    return jax.vmap(
        partial(
            _pgs_whitened_world,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
        ),
        in_axes=in_axes,
    )(*squeezed)


def _admitted_mosaic(
    operands: Sequence[Array],
    *,
    dof_count: int,
    iterations: int,
) -> bool:
    """Static admission gate for Mosaic GPU lowering."""
    z_values = operands[0]
    z_dofs = operands[1]
    floating = (
        operands[0],
        operands[3],
        operands[4],
        operands[5],
        operands[6],
        operands[7],
        operands[9],
    )
    floating_dtypes = {np.dtype(value.dtype) for value in floating}
    worlds = max(value.shape[0] for value in operands)
    contacts = z_values.shape[1]
    row_nnz = z_values.shape[3]
    buffers = [math.prod(value.shape) for value in operands] + [
        worlds * contacts * 3,
        worlds * dof_count,
    ]
    return (
        len(floating_dtypes) == 1
        and next(iter(floating_dtypes)) in _NATIVE_DTYPES
        and np.dtype(z_dofs.dtype) in _NATIVE_INDEX_DTYPES
        and worlds >= 1
        and 1 <= contacts <= _MAXIMUM_CONTACTS
        and 1 <= dof_count <= _MAXIMUM_DOFS
        and 1 <= row_nnz <= _MAXIMUM_ROW_NNZ
        and 1 <= iterations <= _MAXIMUM_ITERATIONS
        and worlds <= _INT32_LIMIT - _TILE
        and all(size <= _INT32_LIMIT for size in buffers)
    )


class _NativePGSContext(NamedTuple):
    idx_t: ir.Type
    real_t: ir.Type
    zero_r: ir.Value
    one_r: ir.Value
    half_r: ir.Value
    reg_r: ir.Value
    omega_r: ir.Value
    tiny_r: ir.Value
    val_tol_scale: ir.Value
    zero_idx: ir.Value
    c0: ir.Value
    c1: ir.Value
    c2: ir.Value
    true_i1: ir.Value
    zero_i: ir.Value
    max_dof_i: ir.Value
    w_idx: ir.Value
    shared: tuple[bool, ...]
    contacts: int
    dof_count: int
    row_nnz: int
    z_ref: ir.Value
    dofs_ref: ir.Value
    zmask_ref: ir.Value
    diag_ref: ir.Value
    free_ref: ir.Value
    comp_ref: ir.Value
    fric_ref: ir.Value
    adh_ref: ir.Value
    valid_ref: ir.Value
    init_ref: ir.Value
    p_out: ir.Value
    y_out: ir.Value


def _native_world_index(ctx: _NativePGSContext, op_idx: int, /) -> ir.Value:
    return ctx.zero_idx if ctx.shared[op_idx] else ctx.w_idx


def _native_clamp_dof(ctx: _NativePGSContext, raw: ir.Value, /) -> ir.Value:
    from jax.extend.mlir.dialects import arith

    clamped = arith.minsi(arith.maxsi(raw, ctx.zero_i), ctx.max_dof_i)
    return arith.index_cast(ctx.idx_t, clamped)


def _emit_init_world_mlir(ctx: _NativePGSContext, /) -> None:
    """Zero ``y_out[w, :]`` and initialize ``p_out[w, :, :]`` and ``y_out[w, :]``."""
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir.dialects import arith, memref

    @mgpu.fori(mgpu.c(ctx.dof_count, ctx.idx_t), [])
    def _zero_y(d: ir.Value, _: list[ir.Value]) -> list[ir.Value]:
        memref.store(ctx.zero_r, ctx.y_out, [ctx.w_idx, d])
        return []

    @mgpu.fori(mgpu.c(ctx.contacts, ctx.idx_t), [])
    def _init_p(c: ir.Value, _: list[ir.Value]) -> list[ir.Value]:
        is_val = memref.load(ctx.valid_ref, [_native_world_index(ctx, 8), c])
        w9 = _native_world_index(ctx, 9)
        p0 = arith.select(is_val, memref.load(ctx.init_ref, [w9, c, ctx.c0]), ctx.zero_r)
        p1 = arith.select(is_val, memref.load(ctx.init_ref, [w9, c, ctx.c1]), ctx.zero_r)
        p2 = arith.select(is_val, memref.load(ctx.init_ref, [w9, c, ctx.c2]), ctx.zero_r)
        memref.store(p0, ctx.p_out, [ctx.w_idx, c, ctx.c0])
        memref.store(p1, ctx.p_out, [ctx.w_idx, c, ctx.c1])
        memref.store(p2, ctx.p_out, [ctx.w_idx, c, ctx.c2])

        @mgpu.fori(mgpu.c(ctx.row_nnz, ctx.idx_t), [])
        def _accum_y(k: ir.Value, __: list[ir.Value]) -> list[ir.Value]:
            zm = memref.load(ctx.zmask_ref, [_native_world_index(ctx, 2), c, k])
            with mgpu.when(arith.andi(is_val, zm)):
                d = _native_clamp_dof(
                    ctx, memref.load(ctx.dofs_ref, [_native_world_index(ctx, 1), c, k])
                )
                w0 = _native_world_index(ctx, 0)
                z0 = memref.load(ctx.z_ref, [w0, c, ctx.c0, k])
                z1 = memref.load(ctx.z_ref, [w0, c, ctx.c1, k])
                z2 = memref.load(ctx.z_ref, [w0, c, ctx.c2, k])
                cur = memref.load(ctx.y_out, [ctx.w_idx, d])
                upd = arith.addf(
                    cur,
                    arith.addf(
                        arith.mulf(z0, p0),
                        arith.addf(arith.mulf(z1, p1), arith.mulf(z2, p2)),
                    ),
                )
                memref.store(upd, ctx.y_out, [ctx.w_idx, d])
            return []

        return []


def _emit_2d_eigen_mlir(
    ctx: _NativePGSContext,
    g11: ir.Value,
    g12: ir.Value,
    g22: ir.Value,
    b0: ir.Value,
    b1: ir.Value,
    /,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit Kahan/Wilkinson 2x2 symmetric eigendecomposition and RHS projection."""
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir.dialects import arith, math as mlir_math

    tr = arith.addf(g11, g22)
    df = arith.subf(g11, g22)
    hyp = mlir_math.sqrt(
        arith.maximumf(
            arith.addf(
                arith.mulf(df, df),
                arith.mulf(mgpu.c(4.0, ctx.real_t), arith.mulf(g12, g12)),
            ),
            ctx.zero_r,
        )
    )
    l1 = arith.maximumf(arith.mulf(ctx.half_r, arith.addf(tr, hyp)), ctx.zero_r)
    l2 = arith.maximumf(arith.mulf(ctx.half_r, arith.subf(tr, hyp)), ctx.zero_r)
    off0 = arith.cmpf(arith.CmpFPredicate.OLE, mlir_math.absf(g12), ctx.tiny_r)
    ge11 = arith.cmpf(arith.CmpFPredicate.OGE, g11, g22)
    cr = arith.select(
        off0,
        arith.select(ge11, ctx.one_r, ctx.zero_r),
        arith.select(ge11, arith.mulf(ctx.half_r, arith.addf(df, hyp)), g12),
    )
    sr = arith.select(
        off0,
        arith.select(ge11, ctx.zero_r, ctx.one_r),
        arith.select(ge11, g12, arith.mulf(ctx.half_r, arith.subf(hyp, df))),
    )
    vn = mlir_math.sqrt(
        arith.maximumf(arith.addf(arith.mulf(cr, cr), arith.mulf(sr, sr)), ctx.tiny_r)
    )
    cs = arith.divf(cr, vn)
    sn = arith.divf(sr, vn)
    gb1 = arith.addf(arith.mulf(cs, b0), arith.mulf(sn, b1))
    gb2 = arith.subf(arith.mulf(cs, b1), arith.mulf(sn, b0))
    return l1, l2, cs, sn, gb1, gb2


def _emit_2d_disk_mlir(
    ctx: _NativePGSContext,
    g11: ir.Value,
    g12: ir.Value,
    g22: ir.Value,
    b0: ir.Value,
    b1: ir.Value,
    rad: ir.Value,
    /,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Emit exact 2x2 eigenbasis Coulomb disk trust-region solver in MLIR."""
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir.dialects import arith, math as mlir_math

    l1, l2, cs, sn, gb1, gb2 = _emit_2d_eigen_mlir(ctx, g11, g12, g22, b0, b1)
    l1_pos = arith.cmpf(arith.CmpFPredicate.OGT, l1, ctx.reg_r)
    l2_pos = arith.cmpf(arith.CmpFPredicate.OGT, l2, ctx.reg_r)
    can_t1 = arith.ori(
        l1_pos, arith.cmpf(arith.CmpFPredicate.OLE, mlir_math.absf(gb1), ctx.tiny_r)
    )
    can_t2 = arith.ori(
        l2_pos, arith.cmpf(arith.CmpFPredicate.OLE, mlir_math.absf(gb2), ctx.tiny_r)
    )
    t1_u = arith.select(
        l1_pos,
        arith.negf(arith.divf(gb1, arith.maximumf(l1, ctx.reg_r))),
        ctx.zero_r,
    )
    t2_u = arith.select(
        l2_pos,
        arith.negf(arith.divf(gb2, arith.maximumf(l2, ctx.reg_r))),
        ctx.zero_r,
    )
    r_pos = arith.cmpf(arith.CmpFPredicate.OGT, rad, ctx.zero_r)
    r_safe = arith.select(r_pos, rad, ctx.one_r)
    r_sq = arith.mulf(r_safe, r_safe)
    unc_sq = arith.addf(arith.mulf(t1_u, t1_u), arith.mulf(t2_u, t2_u))
    interior = arith.andi(
        r_pos,
        arith.andi(
            arith.andi(can_t1, can_t2),
            arith.cmpf(arith.CmpFPredicate.OLE, unc_sq, r_sq),
        ),
    )
    gb_sq = arith.addf(arith.mulf(gb1, gb1), arith.mulf(gb2, gb2))
    gb_pos = arith.cmpf(arith.CmpFPredicate.OGT, gb_sq, ctx.zero_r)
    on_boundary = arith.andi(r_pos, arith.andi(arith.xori(interior, ctx.true_i1), gb_pos))
    gb_n = mlir_math.sqrt(arith.maximumf(gb_sq, ctx.zero_r))
    lo0 = arith.maximumf(
        ctx.zero_r,
        arith.maximumf(
            arith.subf(arith.divf(mlir_math.absf(gb1), r_safe), l1),
            arith.subf(arith.divf(mlir_math.absf(gb2), r_safe), l2),
        ),
    )
    hi0 = arith.maximumf(lo0, arith.subf(arith.divf(gb_n, r_safe), l2))
    val_tol = arith.mulf(ctx.val_tol_scale, r_sq)

    @mgpu.fori(mgpu.c(12, ctx.idx_t), [lo0, lo0, hi0])
    def _sec(_: ir.Value, st: list[ir.Value]) -> list[ir.Value]:
        nu, lo, hi = st
        d1 = arith.maximumf(arith.addf(l1, nu), ctx.tiny_r)
        d2 = arith.maximumf(arith.addf(l2, nu), ctx.tiny_r)
        q1 = arith.divf(gb1, d1)
        q2 = arith.divf(gb2, d2)
        q1sq = arith.mulf(q1, q1)
        q2sq = arith.mulf(q2, q2)
        val = arith.subf(arith.addf(q1sq, q2sq), r_sq)
        der = arith.mulf(
            mgpu.c(-2.0, ctx.real_t),
            arith.addf(arith.divf(q1sq, d1), arith.divf(q2sq, d2)),
        )
        gt0 = arith.cmpf(arith.CmpFPredicate.OGT, val, ctx.zero_r)
        nlo = arith.select(gt0, nu, lo)
        nhi = arith.select(gt0, hi, nu)
        sder = arith.select(
            arith.cmpf(arith.CmpFPredicate.OGT, mlir_math.absf(der), ctx.tiny_r),
            der,
            arith.negf(ctx.one_r),
        )
        tr_nu = arith.subf(nu, arith.divf(val, sder))
        conv = arith.cmpf(arith.CmpFPredicate.OLE, mlir_math.absf(val), val_tol)
        ok_tr = arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGE, tr_nu, nlo),
            arith.cmpf(arith.CmpFPredicate.OLE, tr_nu, nhi),
        )
        nnu = arith.select(
            conv,
            nu,
            arith.select(ok_tr, tr_nu, arith.mulf(ctx.half_r, arith.addf(nlo, nhi))),
        )
        return [nnu, nlo, nhi]

    nu_s = arith.maximumf(_sec[0], ctx.zero_r)
    t1_b = arith.negf(arith.divf(gb1, arith.maximumf(arith.addf(l1, nu_s), ctx.tiny_r)))
    t2_b = arith.negf(arith.divf(gb2, arith.maximumf(arith.addf(l2, nu_s), ctx.tiny_r)))
    t1 = arith.select(interior, t1_u, arith.select(on_boundary, t1_b, ctx.zero_r))
    t2 = arith.select(interior, t2_u, arith.select(on_boundary, t2_b, ctx.zero_r))
    te0 = arith.subf(arith.mulf(cs, t1), arith.mulf(sn, t2))
    te1 = arith.addf(arith.mulf(sn, t1), arith.mulf(cs, t2))
    return te0, te1, r_pos


def _emit_project_disk_mlir(
    ctx: _NativePGSContext,
    p1_rel: ir.Value,
    p2_rel: ir.Value,
    rad: ir.Value,
    r_pos: ir.Value,
    /,
) -> tuple[ir.Value, ir.Value]:
    """Emit radial projection of relaxed tangent impulse onto disk of radius ``rad``."""
    from jax.extend.mlir.dialects import arith, math as mlir_math

    norm_sq = arith.addf(arith.mulf(p1_rel, p1_rel), arith.mulf(p2_rel, p2_rel))
    norm_pos = arith.cmpf(arith.CmpFPredicate.OGT, norm_sq, ctx.zero_r)
    norm = arith.select(
        norm_pos,
        mlir_math.sqrt(arith.select(norm_pos, norm_sq, ctx.one_r)),
        ctx.zero_r,
    )
    exceeds = arith.cmpf(arith.CmpFPredicate.OGT, norm, rad)
    scale = arith.select(
        exceeds,
        arith.select(
            arith.andi(r_pos, norm_pos),
            arith.divf(rad, arith.select(norm_pos, norm, ctx.one_r)),
            ctx.zero_r,
        ),
        ctx.one_r,
    )
    return arith.mulf(p1_rel, scale), arith.mulf(p2_rel, scale)


def _emit_contact_update_mlir(ctx: _NativePGSContext, c: ir.Value, /) -> None:
    """Emit one matrix-free whitened block-PGS contact update in MLIR."""
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir.dialects import arith, memref

    is_val = memref.load(ctx.valid_ref, [_native_world_index(ctx, 8), c])
    with mgpu.when(is_val):
        c0, c1, c2 = ctx.c0, ctx.c1, ctx.c2
        p0 = memref.load(ctx.p_out, [ctx.w_idx, c, c0])
        p1 = memref.load(ctx.p_out, [ctx.w_idx, c, c1])
        p2 = memref.load(ctx.p_out, [ctx.w_idx, c, c2])
        w4 = _native_world_index(ctx, 4)
        w5 = _native_world_index(ctx, 5)
        comp0 = memref.load(ctx.comp_ref, [w5, c, c0])
        comp1 = memref.load(ctx.comp_ref, [w5, c, c1])
        comp2 = memref.load(ctx.comp_ref, [w5, c, c2])
        w0 = arith.addf(memref.load(ctx.free_ref, [w4, c, c0]), arith.mulf(comp0, p0))
        w1 = arith.addf(memref.load(ctx.free_ref, [w4, c, c1]), arith.mulf(comp1, p1))
        w2 = arith.addf(memref.load(ctx.free_ref, [w4, c, c2]), arith.mulf(comp2, p2))

        @mgpu.fori(mgpu.c(ctx.row_nnz, ctx.idx_t), [w0, w1, w2])
        def _dot_zy(k: ir.Value, acc: list[ir.Value]) -> list[ir.Value]:
            zm = memref.load(ctx.zmask_ref, [_native_world_index(ctx, 2), c, k])
            d = _native_clamp_dof(
                ctx, memref.load(ctx.dofs_ref, [_native_world_index(ctx, 1), c, k])
            )
            yv = arith.select(zm, memref.load(ctx.y_out, [ctx.w_idx, d]), ctx.zero_r)
            wz = _native_world_index(ctx, 0)
            z0 = memref.load(ctx.z_ref, [wz, c, c0, k])
            z1 = memref.load(ctx.z_ref, [wz, c, c1, k])
            z2 = memref.load(ctx.z_ref, [wz, c, c2, k])
            return [
                arith.addf(acc[0], arith.mulf(z0, yv)),
                arith.addf(acc[1], arith.mulf(z1, yv)),
                arith.addf(acc[2], arith.mulf(z2, yv)),
            ]

        w0_f, w1_f, w2_f = _dot_zy
        wd = _native_world_index(ctx, 3)
        g00_eff = arith.addf(memref.load(ctx.diag_ref, [wd, c, c0, c0]), comp0)
        g10 = memref.load(ctx.diag_ref, [wd, c, c1, c0])
        g20 = memref.load(ctx.diag_ref, [wd, c, c2, c0])
        g11_eff = arith.addf(memref.load(ctx.diag_ref, [wd, c, c1, c1]), comp1)
        g12 = memref.load(ctx.diag_ref, [wd, c, c1, c2])
        g22_eff = arith.addf(memref.load(ctx.diag_ref, [wd, c, c2, c2]), comp2)
        adh = memref.load(ctx.adh_ref, [_native_world_index(ctx, 7), c])
        fric = memref.load(ctx.fric_ref, [_native_world_index(ctx, 6), c])
        g00_s = arith.maximumf(g00_eff, ctx.reg_r)
        p0_n = arith.maximumf(
            arith.subf(p0, arith.divf(arith.mulf(ctx.omega_r, w0_f), g00_s)),
            arith.negf(adh),
        )
        dp0 = arith.subf(p0_n, p0)
        b0 = arith.subf(
            arith.addf(w1_f, arith.mulf(g10, dp0)),
            arith.addf(arith.mulf(g11_eff, p1), arith.mulf(g12, p2)),
        )
        b1 = arith.subf(
            arith.addf(w2_f, arith.mulf(g20, dp0)),
            arith.addf(arith.mulf(g12, p1), arith.mulf(g22_eff, p2)),
        )
        rad = arith.mulf(fric, arith.maximumf(arith.addf(p0_n, adh), ctx.zero_r))
        te0, te1, r_pos = _emit_2d_disk_mlir(ctx, g11_eff, g12, g22_eff, b0, b1, rad)
        p1_rel = arith.addf(p1, arith.mulf(ctx.omega_r, arith.subf(te0, p1)))
        p2_rel = arith.addf(p2, arith.mulf(ctx.omega_r, arith.subf(te1, p2)))
        p1_n, p2_n = _emit_project_disk_mlir(ctx, p1_rel, p2_rel, rad, r_pos)
        dp1 = arith.subf(p1_n, p1)
        dp2 = arith.subf(p2_n, p2)
        memref.store(p0_n, ctx.p_out, [ctx.w_idx, c, c0])
        memref.store(p1_n, ctx.p_out, [ctx.w_idx, c, c1])
        memref.store(p2_n, ctx.p_out, [ctx.w_idx, c, c2])

        @mgpu.fori(mgpu.c(ctx.row_nnz, ctx.idx_t), [])
        def _upd_y(k: ir.Value, _: list[ir.Value]) -> list[ir.Value]:
            zm = memref.load(ctx.zmask_ref, [_native_world_index(ctx, 2), c, k])
            with mgpu.when(zm):
                d = _native_clamp_dof(
                    ctx, memref.load(ctx.dofs_ref, [_native_world_index(ctx, 1), c, k])
                )
                wz = _native_world_index(ctx, 0)
                z0 = memref.load(ctx.z_ref, [wz, c, c0, k])
                z1 = memref.load(ctx.z_ref, [wz, c, c1, k])
                z2 = memref.load(ctx.z_ref, [wz, c, c2, k])
                cur = memref.load(ctx.y_out, [ctx.w_idx, d])
                upd = arith.addf(
                    cur,
                    arith.addf(
                        arith.mulf(z0, dp0),
                        arith.addf(arith.mulf(z1, dp1), arith.mulf(z2, dp2)),
                    ),
                )
                memref.store(upd, ctx.y_out, [ctx.w_idx, d])
            return []


def _build_native_pgs_context(
    refs: Sequence[ir.Value],
    w_idx: ir.Value,
    *,
    dtype: np.dtype,
    index_dtype: np.dtype,
    regularization: float,
    relaxation: float,
    shared: tuple[bool, ...],
    contacts: int,
    dof_count: int,
    row_nnz: int,
) -> _NativePGSContext:
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir import ir

    idx_t = ir.IndexType.get()
    int_t = ir.IntegerType.get_signless(8 * index_dtype.itemsize)
    real_t = ir.F32Type.get() if dtype == np.dtype(np.float32) else ir.F64Type.get()
    return _NativePGSContext(
        idx_t=idx_t,
        real_t=real_t,
        zero_r=mgpu.c(0.0, real_t),
        one_r=mgpu.c(1.0, real_t),
        half_r=mgpu.c(0.5, real_t),
        reg_r=mgpu.c(float(regularization), real_t),
        omega_r=mgpu.c(float(relaxation), real_t),
        tiny_r=mgpu.c(float(np.finfo(dtype).tiny), real_t),
        val_tol_scale=mgpu.c(float(16.0 * np.finfo(dtype).eps), real_t),
        zero_idx=mgpu.c(0, idx_t),
        c0=mgpu.c(0, idx_t),
        c1=mgpu.c(1, idx_t),
        c2=mgpu.c(2, idx_t),
        true_i1=mgpu.c(1, ir.IntegerType.get_signless(1)),
        zero_i=mgpu.c(0, int_t),
        max_dof_i=mgpu.c(dof_count - 1, int_t),
        w_idx=w_idx,
        shared=shared,
        contacts=contacts,
        dof_count=dof_count,
        row_nnz=row_nnz,
        z_ref=refs[0],
        dofs_ref=refs[1],
        zmask_ref=refs[2],
        diag_ref=refs[3],
        free_ref=refs[4],
        comp_ref=refs[5],
        fric_ref=refs[6],
        adh_ref=refs[7],
        valid_ref=refs[8],
        init_ref=refs[9],
        p_out=refs[10],
        y_out=refs[11],
    )


def _pgs_whitened_native(
    z_values: Array,
    z_dofs: Array,
    z_mask: Array,
    diagonal_blocks: Array,
    free_velocity: Array,
    compliance: Array,
    friction: Array,
    adhesion: Array,
    valid: Array,
    initial_impulse: Array,
    /,
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
) -> tuple[Array, Array]:
    """One Mosaic GPU kernel: one thread per world owns all PGS sweeps on device."""
    operands = (
        z_values,
        z_dofs,
        z_mask,
        diagonal_blocks,
        free_velocity,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
    )
    if not _admitted_mosaic(operands, dof_count=dof_count, iterations=iterations):
        return _pgs_whitened_reference(
            *operands,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
        )

    from jax.experimental import pallas as pl
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.pallas import mosaic_gpu as plgpu
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, vector

    dtype = np.dtype(z_values.dtype)
    index_dtype = np.dtype(z_dofs.dtype)
    worlds = max(value.shape[0] for value in operands)
    contacts = z_values.shape[1]
    row_nnz = z_values.shape[3]
    shared = tuple(value.shape[0] == 1 for value in operands)
    tiles = -(-worlds // _TILE)
    layout = plgpu.Layout.WG_STRIDED((_TILE,), vec_size=1)
    out_type = (
        jax.ShapeDtypeStruct((worlds, contacts, 3), dtype),
        jax.ShapeDtypeStruct((worlds, dof_count), dtype),
    )

    @plgpu.inline_mgpu(
        arg_types=(layout,) + (plgpu.RefType(),) * (len(operands) + len(out_type))
    )
    def run_worlds(_: object, lane_array: mgpu.FragmentedArray, *refs: ir.Value) -> None:
        i32 = ir.IntegerType.get_signless(32)
        idx_t = ir.IndexType.get()
        (register,) = lane_array.registers.flat
        lane = vector.extract(register, [], [0])
        with mgpu.when(arith.cmpi(arith.CmpIPredicate.slt, lane, mgpu.c(worlds, i32))):
            ctx = _build_native_pgs_context(
                refs,
                arith.index_cast(idx_t, lane),
                dtype=dtype,
                index_dtype=index_dtype,
                regularization=regularization,
                relaxation=relaxation,
                shared=shared,
                contacts=contacts,
                dof_count=dof_count,
                row_nnz=row_nnz,
            )
            _emit_init_world_mlir(ctx)

            @mgpu.fori(mgpu.c(iterations, idx_t), [])
            def _outer(_: ir.Value, __: list[ir.Value]) -> list[ir.Value]:
                @mgpu.fori(mgpu.c(contacts, idx_t), [])
                def _fwd(c: ir.Value, ___: list[ir.Value]) -> list[ir.Value]:
                    _emit_contact_update_mlir(ctx, c)
                    return []

                if symmetric:

                    @mgpu.fori(mgpu.c(contacts, idx_t), [])
                    def _rev(step: ir.Value, ___: list[ir.Value]) -> list[ir.Value]:
                        c = arith.subi(mgpu.c(contacts - 1, idx_t), step)
                        _emit_contact_update_mlir(ctx, c)
                        return []

                return []

    def kernel(*refs: jax.Ref) -> None:
        start = jax.lax.axis_index("lanes") * _TILE
        ids = start + plgpu.broadcasted_iota(jnp.int32, (_TILE,), 0, layout=layout)
        run_worlds(plgpu.layout_cast(ids, layout), *refs)

    passes = 2 if symmetric else 1
    flops = worlds * iterations * passes * contacts * (16 * row_nnz + 180)
    bytes_acc = (
        worlds * iterations * passes * contacts * (row_nnz * 4 + 24) * dtype.itemsize
    )
    result = plgpu.kernel(
        kernel,
        out_type=out_type,
        grid=(tiles,),
        grid_names=("lanes",),
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Lane
        ),
        cost_estimate=pl.CostEstimate(
            flops=flops, transcendentals=0, bytes_accessed=bytes_acc
        ),
    )(*operands)
    return tuple(result)


_pgs_whitened_p = core.Primitive("phydrax_pgs_whitened_sweep")
_pgs_whitened_p.multiple_results = True


def _pgs_abstract(
    *avals: ShapedArray,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
) -> tuple[ShapedArray, ShapedArray]:
    del iterations, relaxation, regularization, symmetric
    worlds = max(aval.shape[0] for aval in avals)
    contacts = avals[0].shape[1]
    dtype = avals[0].dtype
    return (
        ShapedArray((worlds, contacts, 3), dtype),
        ShapedArray((worlds, dof_count), dtype),
    )


def _pgs_jvp(
    primals: Sequence[Array],
    tangents: Sequence[Tangent],
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    (
        z_values,
        z_dofs,
        z_mask,
        diagonal_blocks,
        free_velocity,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
    ) = primals
    floating_indices = (0, 3, 4, 5, 6, 7, 9)
    flt_primals = (
        z_values,
        diagonal_blocks,
        free_velocity,
        compliance,
        friction,
        adhesion,
        initial_impulse,
    )
    flt_tangents = tuple(
        jnp.zeros_like(primals[i]) if isinstance(tangents[i], ad.Zero) else tangents[i]
        for i in floating_indices
    )

    def _ref_floating(
        z_val: Array,
        diag: Array,
        free_vel: Array,
        comp: Array,
        fric: Array,
        adh: Array,
        init_imp: Array,
    ) -> tuple[Array, Array]:
        return _pgs_whitened_reference(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free_vel,
            comp,
            fric,
            adh,
            valid,
            init_imp,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
        )

    out_p, out_t = jax.jvp(_ref_floating, flt_primals, flt_tangents)
    return out_p, out_t


def _pgs_batch(
    batched_args: Sequence[Array],
    batch_dims: Sequence[int | None],
    **params: object,
) -> tuple[tuple[Array, Array], tuple[int, int]]:
    mapped_sizes = {
        arg.shape[dim]
        for arg, dim in zip(batched_args, batch_dims, strict=True)
        if dim is not None
    }
    size = next(iter(mapped_sizes))
    base_worlds = max(
        arg.shape[1 if dim == 0 else 0]
        for arg, dim in zip(batched_args, batch_dims, strict=True)
    )
    if base_worlds == 1:
        # Squeeze the old extent-1 world axis on mapped operands so shape is (size, ...).
        packed = tuple(
            jnp.squeeze(jnp.moveaxis(arg, dim, 0), axis=1) if dim is not None else arg
            for arg, dim in zip(batched_args, batch_dims, strict=True)
        )
        imp, mom = _pgs_whitened_p.bind(*packed, **params)
        return (imp[:, None], mom[:, None]), (0, 0)
    # Nested world batch: flatten (size, base_worlds) into leading axis.
    expanded = []
    for arg, dim in zip(batched_args, batch_dims, strict=True):
        if dim is None:
            if arg.shape[0] == 1:
                expanded.append(arg)
            else:
                tiled = jnp.broadcast_to(arg[None], (size,) + arg.shape)
                expanded.append(tiled.reshape((size * arg.shape[0],) + arg.shape[1:]))
        else:
            moved_arg = jnp.moveaxis(arg, dim, 0)
            w_ext = moved_arg.shape[1]
            if w_ext == 1:
                tiled = jnp.broadcast_to(
                    moved_arg, (size, base_worlds) + moved_arg.shape[2:]
                )
                expanded.append(
                    tiled.reshape((size * base_worlds,) + moved_arg.shape[2:])
                )
            else:
                expanded.append(moved_arg.reshape((size * w_ext,) + moved_arg.shape[2:]))
    imp, mom = _pgs_whitened_p.bind(*expanded, **params)
    return (
        imp.reshape((size, base_worlds) + imp.shape[1:]),
        mom.reshape((size, base_worlds) + mom.shape[1:]),
    ), (0, 0)


_pgs_whitened_p.def_impl(partial(dispatch.apply_primitive, _pgs_whitened_p))
_pgs_whitened_p.def_abstract_eval(_pgs_abstract)
ad.primitive_jvps[_pgs_whitened_p] = _pgs_jvp
batching.primitive_batchers[_pgs_whitened_p] = _pgs_batch
mlir.register_lowering(
    _pgs_whitened_p,
    mlir.lower_fun(_pgs_whitened_reference, multiple_results=True),
)
mlir.register_lowering(
    _pgs_whitened_p,
    partial(
        lower_mosaic_or_reference,
        _pgs_whitened_native,
        _pgs_whitened_reference,
    ),
    platform="cuda",
)


def _validate_real_operand(
    value: ArrayLike,
    expected_shape: tuple[int, ...],
    dtype: DTypeLike,
    name: str,
    /,
) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must have a real numeric dtype.")
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    return array.astype(dtype)


def _validate_bool_operand(
    value: ArrayLike,
    expected_shape: tuple[int, ...],
    name: str,
    /,
) -> Array:
    array = jnp.asarray(value)
    if array.dtype != jnp.bool_:
        raise TypeError(f"{name} must have a boolean dtype.")
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    return array


def _validate_pgs_operands(
    z_values: ArrayLike,
    z_dofs: ArrayLike,
    z_mask: ArrayLike,
    diagonal_blocks: ArrayLike,
    free_velocity: ArrayLike,
    compliance: ArrayLike,
    friction: ArrayLike,
    adhesion: ArrayLike,
    valid: ArrayLike,
    initial_impulse: ArrayLike,
    /,
) -> tuple[Array, ...]:
    z_val = jnp.asarray(z_values)
    if z_val.dtype == jnp.bool_ or jnp.issubdtype(z_val.dtype, jnp.complexfloating):
        raise TypeError("z_values must have a real numeric dtype.")
    if z_val.ndim != 3 or z_val.shape[1] != 3:
        raise ValueError("z_values must have shape (contacts, 3, row_nnz).")
    dtype = z_val.dtype if jnp.issubdtype(z_val.dtype, jnp.floating) else jnp.float64
    contacts, _, row_nnz = z_val.shape
    z_dofs_arr = jnp.asarray(z_dofs)
    if not jnp.issubdtype(z_dofs_arr.dtype, jnp.integer):
        raise TypeError("z_dofs must have an integer dtype.")
    if z_dofs_arr.shape != (contacts, row_nnz):
        raise ValueError(f"z_dofs must have shape {(contacts, row_nnz)}.")
    return (
        z_val.astype(dtype)[None],
        z_dofs_arr.astype(jnp.int32)[None],
        _validate_bool_operand(z_mask, (contacts, row_nnz), "z_mask")[None],
        _validate_real_operand(
            diagonal_blocks, (contacts, 3, 3), dtype, "diagonal_blocks"
        )[None],
        _validate_real_operand(free_velocity, (contacts, 3), dtype, "free_velocity")[
            None
        ],
        _validate_real_operand(compliance, (contacts, 3), dtype, "compliance")[None],
        _validate_real_operand(friction, (contacts,), dtype, "friction")[None],
        _validate_real_operand(adhesion, (contacts,), dtype, "adhesion")[None],
        _validate_bool_operand(valid, (contacts,), "valid")[None],
        _validate_real_operand(initial_impulse, (contacts, 3), dtype, "initial_impulse")[
            None
        ],
    )


_SUPPORTED_BLOCK_WIDTHS = (3, 4, 6)


def _default_component_mask(law_kinds: Array, width: int, /) -> Array:
    """Derive default ``(contacts, width)`` component masks from block laws."""
    cols = jnp.arange(width, dtype=jnp.int32)[None, :]
    is_normal = law_kinds == int(ContactBlockLaw.NORMAL_ONLY)
    is_coulomb = law_kinds == int(ContactBlockLaw.COULOMB)
    is_torsional = law_kinds == int(ContactBlockLaw.COULOMB_TORSIONAL)
    active_width = jnp.where(
        is_normal,
        1,
        jnp.where(
            is_coulomb, min(3, width), jnp.where(is_torsional, min(4, width), width)
        ),
    )
    return cols < active_width[:, None]


def _project_general_block(
    candidate: Array,
    law_i: Array,
    mask_i: Array,
    mu_t_i: Array,
    mu_comp_i: Array,
    adhesion_i: Array,
    box_lo_i: Array,
    box_hi_i: Array,
    /,
) -> Array:
    """Project an over-relaxed generalized block impulse onto its exact feasible set."""

    width = candidate.shape[-1]
    dtype = candidate.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    p_n = jnp.maximum(candidate[0], -adhesion_i)
    s_n = p_n + adhesion_i
    normal_proj = jnp.zeros((width,), dtype=dtype).at[0].set(p_n)
    t1, t2 = _project_2d_disk_scalar(candidate[1], candidate[2], mu_t_i * s_n)
    coulomb_proj = (
        jnp.zeros((width,), dtype=dtype).at[0].set(p_n).at[1].set(t1).at[2].set(t2)
    )
    box_proj = jnp.clip(candidate, box_lo_i, box_hi_i)
    is_coulomb = law_i == int(ContactBlockLaw.COULOMB)
    is_bilateral = law_i == int(ContactBlockLaw.BILATERAL)
    is_box = law_i == int(ContactBlockLaw.BOX)
    proj = jnp.where(
        is_coulomb,
        coulomb_proj,
        jnp.where(is_bilateral, candidate, jnp.where(is_box, box_proj, normal_proj)),
    )
    if width >= 4:
        is_elliptic = (law_i == int(ContactBlockLaw.COULOMB_TORSIONAL)) | (
            law_i == int(ContactBlockLaw.COULOMB_SPATIAL)
        )
        f_raw = candidate[1:]
        f_mask = mask_i[1:] & (mu_comp_i > zero)
        safe_mu = jnp.where(f_mask, mu_comp_i, one)
        scaled = jnp.where(f_mask, f_raw / safe_mu, zero)
        rho_sq = jnp.sum(scaled * scaled)
        rho_pos = rho_sq > zero
        rho = jnp.where(rho_pos, jnp.sqrt(jnp.where(rho_pos, rho_sq, one)), zero)
        exceeds = rho > s_n
        scale = jnp.where(
            exceeds,
            jnp.where((s_n > zero) & rho_pos, s_n / jnp.where(rho_pos, rho, one), zero),
            one,
        )
        f_proj = jnp.where(f_mask, f_raw * scale, zero)
        elliptic_proj = jnp.concatenate((p_n[None], f_proj), axis=0)
        proj = jnp.where(is_elliptic, elliptic_proj, proj)
    return proj


def _general_block_local_solve(
    G_i: Array,
    r_i: Array,
    p_old: Array,
    law_i: Array,
    mask_i: Array,
    valid_i: Array,
    mu_t_i: Array,
    mu_comp_i: Array,
    adhesion_i: Array,
    box_lo_i: Array,
    box_hi_i: Array,
    omega: Array,
    local_solver: PGSLocalSolverKind,
    /,
    *,
    over_relaxed: bool = False,
) -> Array:
    """Solve one generalized padded block (width 3, 4, or 6) across all 6 laws."""
    width = G_i.shape[-1]
    dtype = G_i.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    g00 = jnp.maximum(G_i[0, 0], zero)
    safe_g00 = jnp.where(g00 > zero, g00, jnp.asarray(1.0, dtype=dtype))
    normal_sol = (
        jnp.zeros((width,), dtype=dtype)
        .at[0]
        .set(jnp.maximum(-r_i[0] / safe_g00, -adhesion_i))
    )
    coulomb_sol = _solve_coulomb_general(
        G_i,
        r_i,
        p_old,
        mu_t_i,
        adhesion_i,
        mask_i,
        mu_comp_i,
        local_solver,
        0.0,
    )
    bilateral_sol = solve_bilateral_block_subproblem(G_i, r_i, mask_i, regularization=0.0)
    box_sol = solve_box_block_subproblem(
        G_i, r_i, box_lo_i, box_hi_i, mask_i, regularization=0.0
    )
    is_coulomb = law_i == int(ContactBlockLaw.COULOMB)
    is_bilateral = law_i == int(ContactBlockLaw.BILATERAL)
    is_box = law_i == int(ContactBlockLaw.BOX)
    sol = jnp.where(
        is_coulomb,
        coulomb_sol,
        jnp.where(is_bilateral, bilateral_sol, jnp.where(is_box, box_sol, normal_sol)),
    )
    if width >= 4:
        is_elliptic = (law_i == int(ContactBlockLaw.COULOMB_TORSIONAL)) | (
            law_i == int(ContactBlockLaw.COULOMB_SPATIAL)
        )
        elliptic_sol = solve_elliptic_cone_block_subproblem(
            G_i, r_i, mu_comp_i, adhesion_i, mask_i, regularization=0.0
        )
        sol = jnp.where(is_elliptic, elliptic_sol, sol)
    relaxed = p_old + omega * (sol - p_old)
    if over_relaxed:
        relaxed = _project_general_block(
            relaxed,
            law_i,
            mask_i,
            mu_t_i,
            mu_comp_i,
            adhesion_i,
            box_lo_i,
            box_hi_i,
        )
    return jnp.where(mask_i & valid_i, relaxed, zero)


def _pgs_whitened_general_stage(
    masked_z: Array,
    safe_dofs: Array,
    diagonal_blocks: Array,
    free_velocity: Array,
    compliance: Array,
    law_kinds: Array,
    component_mask: Array,
    friction_t: Array,
    torsional_friction: Array,
    rolling_friction: Array,
    adhesion: Array,
    box_lower: Array,
    box_upper: Array,
    valid: Array,
    initial_impulse: Array,
    block_order: Array,
    slab_scale: Array,
    schur_coupling: Array | None,
    schur_solved: Array | None,
    /,
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
    local_solver: PGSLocalSolverKind,
) -> tuple[Array, Array, Array]:
    """Run one generalized whitened PGS stage supporting widths (3,4,6), mixed laws & Schur."""
    contact_count, width, row_nnz = masked_z.shape
    dtype = masked_z.dtype
    reg = jnp.asarray(regularization, dtype=dtype)
    omega = jnp.asarray(relaxation, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    eye = jnp.eye(width, dtype=dtype)

    has_dofs = dof_count > 0 and row_nnz > 0
    has_schur = (
        schur_coupling is not None
        and schur_solved is not None
        and schur_coupling.shape[2] > 0
    )
    r_b = 0 if (not has_schur or schur_coupling is None) else schur_coupling.shape[2]

    impulse0 = jnp.where(component_mask & valid[:, None], initial_impulse, zero)
    y0 = jnp.zeros((dof_count,), dtype=dtype)
    if contact_count > 0 and has_dofs:
        contrib = jnp.sum(masked_z * impulse0[:, :, None], axis=1)
        y0 = y0.at[safe_dofs.reshape((-1,))].add(contrib.reshape((-1,)))
    s0 = jnp.zeros((r_b,), dtype=dtype)
    if contact_count > 0 and has_schur and schur_solved is not None:
        s0 = contract("mwr,mw->r", schur_solved, impulse0)

    if contact_count == 0 or iterations == 0 or block_order.shape[0] == 0:
        return impulse0, y0, s0

    mu_comp = _elliptic_friction_diagonal(
        width,
        law_kinds,
        friction_t,
        torsional_friction,
        rolling_friction,
    )
    G_all = (
        slab_scale[:, None, None] * diagonal_blocks
        + compliance[:, :, None] * eye[None, :, :]
        + reg * eye[None, :, :]
    )
    over_relaxed = relaxation > 1.0
    pass_len = block_order.shape[0]

    type _GenCarry = tuple[Array, Array, Array]

    def update_block(idx: Array, carry: _GenCarry) -> _GenCarry:
        p, y, s_bil = carry
        p_old = p[idx]
        z_i = masked_z[idx]
        if has_dofs:
            dofs_i = safe_dofs[idx]
            zy_i = jnp.sum(z_i * y[dofs_i][None, :], axis=-1)
        else:
            zy_i = jnp.zeros((width,), dtype=dtype)
        if has_schur and schur_coupling is not None:
            zy_i = zy_i - contract("wr,r->w", schur_coupling[idx], s_bil)
        w_i = free_velocity[idx] + compliance[idx] * p_old + zy_i
        G_i = G_all[idx]
        r_i = w_i - G_i @ p_old
        p_new = _general_block_local_solve(
            G_i,
            r_i,
            p_old,
            law_kinds[idx],
            component_mask[idx],
            valid[idx],
            friction_t[idx],
            mu_comp[idx],
            adhesion[idx],
            box_lower[idx],
            box_upper[idx],
            omega,
            local_solver,
            over_relaxed=over_relaxed,
        )
        dp = p_new - p_old
        if has_dofs:
            y_next = y.at[safe_dofs[idx]].add(jnp.sum(z_i * dp[:, None], axis=0))
        else:
            y_next = y
        if has_schur and schur_solved is not None:
            s_next = s_bil + contract("wr,w->r", schur_solved[idx], dp)
        else:
            s_next = s_bil
        return p.at[idx].set(p_new), y_next, s_next

    def sweep(_: Array, carry: _GenCarry) -> _GenCarry:
        def fwd_step(pos: Array, inner: _GenCarry) -> _GenCarry:
            return update_block(block_order[pos], inner)

        state = jax.lax.fori_loop(0, pass_len, fwd_step, carry)
        if symmetric:

            def rev_step(pos: Array, inner: _GenCarry) -> _GenCarry:
                return update_block(block_order[pass_len - 1 - pos], inner)

            state = jax.lax.fori_loop(0, pass_len, rev_step, state)
        return state

    return jax.lax.fori_loop(0, iterations, sweep, (impulse0, y0, s0))


def _two_stage_sticking_mask(
    w_raw: Array,
    free_velocity: Array,
    component_mask: Array,
    valid: Array,
    static_friction: Array,
    torsional_friction: Array,
    rolling_friction: Array,
    /,
) -> Array:
    """Compute masked, unit-consistent ``[m/s]`` stick classification for 2-stage PGS."""

    dtype = w_raw.dtype
    width = w_raw.shape[-1]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active_mask = component_mask & valid[:, None]
    w_masked = jnp.where(active_mask, w_raw, zero)
    free_masked = jnp.where(active_mask, free_velocity, zero)

    ones_col = jnp.ones((w_raw.shape[0],), dtype=dtype)
    safe_mu_s = jnp.where(static_friction > zero, static_friction, one)
    r_spin = jnp.where(
        static_friction > zero, torsional_friction / safe_mu_s, torsional_friction
    )
    r_roll = jnp.where(
        static_friction > zero, rolling_friction / safe_mu_s, rolling_friction
    )
    scale_cols: list[Array] = [ones_col, ones_col, ones_col]
    if width >= 4:
        scale_cols.append(r_spin)
    if width >= 6:
        scale_cols.extend((r_roll, r_roll))
    unit_scale = jnp.stack(scale_cols[:width], axis=-1)

    w_scaled = w_masked * unit_scale
    free_scaled = free_masked * unit_scale
    tang_sq = jnp.sum(w_scaled[:, 1:] * w_scaled[:, 1:], axis=-1)
    tang_slip = jnp.where(
        tang_sq > zero, jnp.sqrt(jnp.where(tang_sq > zero, tang_sq, one)), zero
    )
    free_sq = jnp.sum(free_scaled * free_scaled, axis=-1)
    free_mag = jnp.where(
        free_sq > zero, jnp.sqrt(jnp.where(free_sq > zero, free_sq, one)), zero
    )
    slip_tol = jnp.asarray(1.0e-6, dtype=dtype) * (one + free_mag)
    return tang_slip <= slip_tol


def _pgs_whitened_general_world(
    z_values: Array,
    z_dofs: Array,
    z_mask: Array,
    diagonal_blocks: Array,
    free_velocity: Array,
    compliance: Array,
    friction: Array,
    adhesion: Array,
    valid: Array,
    initial_impulse: Array,
    law_kinds: Array,
    component_mask: Array,
    box_lower: Array,
    box_upper: Array,
    static_friction: Array | None,
    torsional_friction: Array,
    rolling_friction: Array,
    block_order: Array,
    slab_scale: Array,
    schur_coupling: Array | None,
    schur_solved: Array | None,
    /,
    *,
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    symmetric: bool,
    local_solver: PGSLocalSolverKind,
) -> tuple[Array, Array]:
    """Single-world generalized whitened PGS with optional 2-stage stick/slip."""
    dtype = z_values.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_dofs = jnp.clip(z_dofs, 0, max(dof_count - 1, 0))
    active_entries = z_mask & valid[:, None]
    masked_z = jnp.where(active_entries[:, None, :], z_values, zero)

    if static_friction is None:
        imp, mom, _s = _pgs_whitened_general_stage(
            masked_z,
            safe_dofs,
            diagonal_blocks,
            free_velocity,
            compliance,
            law_kinds,
            component_mask,
            friction,
            torsional_friction,
            rolling_friction,
            adhesion,
            box_lower,
            box_upper,
            valid,
            initial_impulse,
            block_order,
            slab_scale,
            schur_coupling,
            schur_solved,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
            local_solver=local_solver,
        )
        return imp, mom

    is_frictional = (
        (law_kinds == int(ContactBlockLaw.COULOMB))
        | (law_kinds == int(ContactBlockLaw.COULOMB_TORSIONAL))
        | (law_kinds == int(ContactBlockLaw.COULOMB_SPATIAL))
    )
    has_two_stage = jnp.any((static_friction > friction) & valid & is_frictional)

    def two_stage_branch(_unused: None) -> tuple[Array, Array]:
        p_st, y_st, s_st = _pgs_whitened_general_stage(
            masked_z,
            safe_dofs,
            diagonal_blocks,
            free_velocity,
            compliance,
            law_kinds,
            component_mask,
            static_friction,
            torsional_friction,
            rolling_friction,
            adhesion,
            box_lower,
            box_upper,
            valid,
            initial_impulse,
            block_order,
            slab_scale,
            schur_coupling,
            schur_solved,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
            local_solver=local_solver,
        )
        has_dofs = dof_count > 0 and masked_z.shape[2] > 0
        zy = (
            contract("mwk,mk->mw", masked_z, y_st[safe_dofs])
            if (masked_z.shape[0] > 0 and has_dofs)
            else jnp.zeros_like(free_velocity)
        )
        if schur_coupling is not None and schur_coupling.shape[2] > 0:
            zy = zy - contract("mwr,r->mw", schur_coupling, s_st)
        w_st = free_velocity + compliance * p_st + zy
        sticking = _two_stage_sticking_mask(
            w_st,
            free_velocity,
            component_mask,
            valid,
            static_friction,
            torsional_friction,
            rolling_friction,
        )
        selected_mu = jnp.where(sticking, static_friction, friction)
        p_fin, y_fin, _s_fin = _pgs_whitened_general_stage(
            masked_z,
            safe_dofs,
            diagonal_blocks,
            free_velocity,
            compliance,
            law_kinds,
            component_mask,
            selected_mu,
            torsional_friction,
            rolling_friction,
            adhesion,
            box_lower,
            box_upper,
            valid,
            p_st,
            block_order,
            slab_scale,
            schur_coupling,
            schur_solved,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
            local_solver=local_solver,
        )
        return p_fin, y_fin

    def single_stage_branch(_unused: None) -> tuple[Array, Array]:
        p_fin, y_fin, _s_fin = _pgs_whitened_general_stage(
            masked_z,
            safe_dofs,
            diagonal_blocks,
            free_velocity,
            compliance,
            law_kinds,
            component_mask,
            friction,
            torsional_friction,
            rolling_friction,
            adhesion,
            box_lower,
            box_upper,
            valid,
            initial_impulse,
            block_order,
            slab_scale,
            schur_coupling,
            schur_solved,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=relaxation,
            regularization=regularization,
            symmetric=symmetric,
            local_solver=local_solver,
        )
        return p_fin, y_fin

    return jax.lax.cond(has_two_stage, two_stage_branch, single_stage_branch, None)


def _validate_general_pgs_operands(
    z_values: ArrayLike,
    z_dofs: ArrayLike,
    z_mask: ArrayLike,
    diagonal_blocks: ArrayLike,
    free_velocity: ArrayLike,
    compliance: ArrayLike,
    friction: ArrayLike,
    adhesion: ArrayLike,
    valid: ArrayLike,
    initial_impulse: ArrayLike,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    int,
    int,
    np.dtype,
]:
    z_val = jnp.asarray(z_values)
    if z_val.dtype == jnp.bool_ or jnp.issubdtype(z_val.dtype, jnp.complexfloating):
        raise TypeError("z_values must have a real numeric dtype.")
    if z_val.ndim != 3 or z_val.shape[1] not in _SUPPORTED_BLOCK_WIDTHS:
        raise ValueError(
            "z_values must have shape (contacts, width, row_nnz) with width in (3, 4, 6)."
        )
    dtype = np.dtype(
        z_val.dtype if jnp.issubdtype(z_val.dtype, jnp.floating) else jnp.float64
    )
    contacts, width, row_nnz = z_val.shape
    z_dofs_arr = jnp.asarray(z_dofs)
    if not jnp.issubdtype(z_dofs_arr.dtype, jnp.integer):
        raise TypeError("z_dofs must have an integer dtype.")
    if z_dofs_arr.shape != (contacts, row_nnz):
        raise ValueError(f"z_dofs must have shape {(contacts, row_nnz)}.")
    return (
        z_val.astype(dtype),
        z_dofs_arr.astype(jnp.int32),
        _validate_bool_operand(z_mask, (contacts, row_nnz), "z_mask"),
        _validate_real_operand(
            diagonal_blocks, (contacts, width, width), dtype, "diagonal_blocks"
        ),
        _validate_real_operand(free_velocity, (contacts, width), dtype, "free_velocity"),
        _validate_real_operand(compliance, (contacts, width), dtype, "compliance"),
        _validate_real_operand(friction, (contacts,), dtype, "friction"),
        _validate_real_operand(adhesion, (contacts,), dtype, "adhesion"),
        _validate_bool_operand(valid, (contacts,), "valid"),
        _validate_real_operand(
            initial_impulse, (contacts, width), dtype, "initial_impulse"
        ),
        contacts,
        width,
        dtype,
    )


def _normalize_general_pgs_options(
    contacts: int,
    width: int,
    dtype: np.dtype,
    *,
    law_kinds: ArrayLike | None,
    component_mask: ArrayLike | None,
    box_lower: ArrayLike | None,
    box_upper: ArrayLike | None,
    static_friction: ArrayLike | None,
    torsional_friction: ArrayLike | None,
    rolling_friction: ArrayLike | None,
    block_order: ArrayLike | None,
    slab_scale: ArrayLike | None,
    schur_coupling: ArrayLike | None,
    schur_solved: ArrayLike | None,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array | None,
    Array,
    Array,
    Array,
    Array,
    Array | None,
    Array | None,
]:
    """Validate and materialize optional generalized PGS block-law arrays."""

    if law_kinds is None:
        laws = jnp.full((contacts,), int(ContactBlockLaw.COULOMB), dtype=jnp.int8)
    else:
        laws = jnp.asarray(law_kinds, dtype=jnp.int8)
        if laws.shape != (contacts,):
            raise ValueError(f"law_kinds must have shape {(contacts,)}.")
    if component_mask is None:
        comp_mask = _default_component_mask(laws, width)
    else:
        comp_mask = _validate_bool_operand(
            component_mask, (contacts, width), "component_mask"
        )
    lo_arr = (
        jnp.full((contacts, width), -jnp.inf, dtype=dtype)
        if box_lower is None
        else _validate_real_operand(box_lower, (contacts, width), dtype, "box_lower")
    )
    hi_arr = (
        jnp.full((contacts, width), jnp.inf, dtype=dtype)
        if box_upper is None
        else _validate_real_operand(box_upper, (contacts, width), dtype, "box_upper")
    )
    static_arr = (
        None
        if static_friction is None
        else _validate_real_operand(
            static_friction, (contacts,), dtype, "static_friction"
        )
    )
    tors_arr = (
        jnp.zeros((contacts,), dtype=dtype)
        if torsional_friction is None
        else _validate_real_operand(
            torsional_friction, (contacts,), dtype, "torsional_friction"
        )
    )
    roll_arr = (
        jnp.zeros((contacts,), dtype=dtype)
        if rolling_friction is None
        else _validate_real_operand(
            rolling_friction, (contacts,), dtype, "rolling_friction"
        )
    )
    if block_order is None:
        order_arr = jnp.arange(contacts, dtype=jnp.int32)
    else:
        order_arr = jnp.asarray(block_order, dtype=jnp.int32)
        if order_arr.ndim != 1:
            raise ValueError("block_order must be a 1D integer array.")
    if slab_scale is None:
        slab_arr = jnp.ones((contacts,), dtype=dtype)
    else:
        slab_arr = jnp.maximum(
            _validate_real_operand(slab_scale, (contacts,), dtype, "slab_scale"),
            jnp.asarray(1.0, dtype=dtype),
        )
    if (schur_coupling is None) != (schur_solved is None):
        raise ValueError(
            "schur_coupling and schur_solved must be both provided or both None."
        )
    schur_u: Array | None = None
    schur_s: Array | None = None
    if schur_coupling is not None and schur_solved is not None:
        schur_u = jnp.asarray(schur_coupling, dtype=dtype)
        schur_s = jnp.asarray(schur_solved, dtype=dtype)
        if schur_u.ndim != 3 or schur_u.shape[:2] != (contacts, width):
            raise ValueError(
                f"schur_coupling must have shape ({contacts}, {width}, bilateral_rows)."
            )
        if schur_s.shape != schur_u.shape:
            raise ValueError("schur_solved must match schur_coupling shape.")
    return (
        laws,
        comp_mask,
        lo_arr,
        hi_arr,
        static_arr,
        tors_arr,
        roll_arr,
        order_arr,
        slab_arr,
        schur_u,
        schur_s,
    )


def _validate_pgs_sweep_controls(
    dof_count: int,
    iterations: int,
    relaxation: float,
    regularization: float,
    local_solver: PGSLocalSolverKind,
    /,
) -> tuple[float, float, PGSLocalSolverKind]:
    if isinstance(dof_count, bool) or not isinstance(dof_count, int) or dof_count < 0:
        raise ValueError("dof_count must be a nonnegative integer.")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer.")
    omega = float(relaxation)
    reg = float(regularization)
    if not (math.isfinite(omega) and 0.0 < omega < 2.0):
        raise ValueError("relaxation must lie in (0, 2).")
    if not (math.isfinite(reg) and reg > 0.0):
        raise ValueError("regularization must be finite and positive.")
    return omega, reg, parse(local_solver, PGSLocalSolverKind, "local_solver")


def pgs_whitened_sweep(
    z_values: ArrayLike,
    z_dofs: ArrayLike,
    z_mask: ArrayLike,
    diagonal_blocks: ArrayLike,
    free_velocity: ArrayLike,
    compliance: ArrayLike,
    friction: ArrayLike,
    adhesion: ArrayLike,
    valid: ArrayLike,
    initial_impulse: ArrayLike,
    /,
    *,
    dof_count: int,
    iterations: int = 24,
    relaxation: float = 1.0,
    regularization: float = 1.0e-12,
    symmetric: bool = False,
    law_kinds: ArrayLike | None = None,
    component_mask: ArrayLike | None = None,
    box_lower: ArrayLike | None = None,
    box_upper: ArrayLike | None = None,
    static_friction: ArrayLike | None = None,
    torsional_friction: ArrayLike | None = None,
    rolling_friction: ArrayLike | None = None,
    block_order: ArrayLike | None = None,
    slab_scale: ArrayLike | None = None,
    schur_coupling: ArrayLike | None = None,
    schur_solved: ArrayLike | None = None,
    local_solver: PGSLocalSolverKind = "split-2d-disk",
) -> tuple[Array, Array]:
    """Run one single-world (vmap-friendly) whitened Matrix-Free Block-PGS solve.

    Pure width-3 Coulomb ``split-2d-disk`` calls without generalized options
    bind the dedicated Mosaic GPU primitive ``_pgs_whitened_p`` directly;
    ``coupled-3d`` / ``elliptic`` local solvers, mixed laws, widths in
    ``(3, 4, 6)``, two-stage static/dynamic friction, staged block orders,
    Tonge active-slab scaling, and Woodbury bilateral Schur coupling dispatch
    deterministically to the exact smooth-differentiable generalized whitened
    PGS kernel.
    """
    omega, reg, local_solver_ = _validate_pgs_sweep_controls(
        dof_count, iterations, relaxation, regularization, local_solver
    )
    z_shape = jnp.asarray(z_values).shape
    is_general = (
        local_solver_ != "split-2d-disk"
        or any(
            opt is not None
            for opt in (
                law_kinds,
                component_mask,
                box_lower,
                box_upper,
                static_friction,
                torsional_friction,
                rolling_friction,
                block_order,
                slab_scale,
                schur_coupling,
                schur_solved,
            )
        )
        or len(z_shape) != 3
        or z_shape[1] != 3
    )
    if not is_general:
        operands = _validate_pgs_operands(
            z_values,
            z_dofs,
            z_mask,
            diagonal_blocks,
            free_velocity,
            compliance,
            friction,
            adhesion,
            valid,
            initial_impulse,
        )
        imp, mom = _pgs_whitened_p.bind(
            *operands,
            dof_count=dof_count,
            iterations=iterations,
            relaxation=omega,
            regularization=reg,
            symmetric=bool(symmetric),
        )
        return imp[0], mom[0]

    base = _validate_general_pgs_operands(
        z_values,
        z_dofs,
        z_mask,
        diagonal_blocks,
        free_velocity,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
    )
    contacts, width, dtype = base[10], base[11], base[12]
    opts = _normalize_general_pgs_options(
        contacts,
        width,
        dtype,
        law_kinds=law_kinds,
        component_mask=component_mask,
        box_lower=box_lower,
        box_upper=box_upper,
        static_friction=static_friction,
        torsional_friction=torsional_friction,
        rolling_friction=rolling_friction,
        block_order=block_order,
        slab_scale=slab_scale,
        schur_coupling=schur_coupling,
        schur_solved=schur_solved,
    )
    return _pgs_whitened_general_world(
        *base[:10],
        *opts,
        dof_count=dof_count,
        iterations=iterations,
        relaxation=omega,
        regularization=reg,
        symmetric=bool(symmetric),
        local_solver=local_solver_,
    )


__all__ = ["pgs_whitened_sweep"]
