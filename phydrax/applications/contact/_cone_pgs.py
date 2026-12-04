#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Matrix-free block Projected Gauss-Seidel solvers and exact local cone kernels.

Provides exact local block subproblem solvers for 2D Coulomb disks, coupled 3D
Signorini--Coulomb cones, 4D/6D elliptic torsional/spatial friction cones,
bilateral equalities, and bounded box constraints, together with deterministic
body-conflict graph coloring and matrix-free block-PGS sweeps over factored,
dense, block-diagonal, or general operator responses.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
from math import prod
from numbers import Integral
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from ..._compute._coloring import (
    color_hypergraph_degree,
    coloring_compute_available,
)
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.particle._articulated_sparse_mass import (
    ConstrainedMassWhitenedRows,
    MassWhitenedRows,
)
from ...ein import contract
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseLinearOperator,
    DualSpace,
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
    prepare_local_block_factorization,
    SmallLinearSolvePlan,
    solve_local_blocks_detailed,
    solve_small_linear,
)
from ...typing import ConvertibleToArray, parse
from ._cone import (
    _certify,
    _elliptic_friction_diagonal,
    build_contact_cone_result,
    component_scales,
    ContactBlockLaw,
    ContactConeProgram,
    ContactConeResult,
    project_contact_blocks,
)


type PGSLocalSolverKind = Literal["split-2d-disk", "coupled-3d", "elliptic"]
type PGSSweepOrder = Literal["gauss-seidel", "symmetric-gauss-seidel", "colored"]


def _safe_hypot(x: Array, y: Array, /) -> Array:
    """Differentiable, scale-safe 2D Euclidean norm with zero gradient at the origin."""

    ax = jnp.abs(x)
    ay = jnp.abs(y)
    scale = jnp.maximum(ax, ay)
    pos = scale > 0.0
    one = jnp.asarray(1.0, dtype=scale.dtype)
    zero = jnp.asarray(0.0, dtype=scale.dtype)
    safe_scale = jnp.where(pos, scale, one)
    rx = jnp.where(pos, x / safe_scale, zero)
    ry = jnp.where(pos, y / safe_scale, zero)
    return jnp.where(
        pos, safe_scale * jnp.sqrt(jnp.where(pos, rx * rx + ry * ry, one)), zero
    )


def _safe_norm(x: Array, /) -> Array:
    """Differentiable, scale-safe Euclidean norm along the trailing axis."""

    scale = jnp.max(jnp.abs(x), axis=-1, initial=0.0)
    pos = scale > 0.0
    one = jnp.asarray(1.0, dtype=scale.dtype)
    zero = jnp.asarray(0.0, dtype=scale.dtype)
    safe_scale = jnp.where(pos, scale, one)
    scaled = jnp.where(pos[..., None], x / safe_scale[..., None], zero)
    sq = jnp.sum(scaled * scaled, axis=-1)
    return jnp.where(pos, safe_scale * jnp.sqrt(jnp.where(pos, sq, one)), zero)


def _solve_local_block_linear(
    matrices: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    """Solve batched small square linear systems ``M x = rhs`` for any width."""

    batch_shape = matrices.shape[:-2]
    width = matrices.shape[-1]
    batch_size = prod(batch_shape) if batch_shape else 1
    if batch_size == 0:
        return jnp.zeros_like(rhs), jnp.ones(batch_shape, dtype=jnp.bool_)
    if width <= 4:
        plan = SmallLinearSolvePlan(width)
        result = solve_small_linear(plan, matrices, rhs)
        return result.value, result.successful
    flat_m = matrices.reshape((batch_size, width, width))
    flat_rhs = rhs.reshape((batch_size, width))
    factorization = prepare_local_block_factorization(flat_m)
    detailed = solve_local_blocks_detailed(factorization, flat_rhs)
    return (
        detailed.value.reshape(rhs.shape),
        (~detailed.failed_blocks).reshape(batch_shape),
    )


def _solve_elliptic_newton_pair(
    shifted: Array,
    neg_b_tilde: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Solve ``M p = -b`` and ``M dp = (0, -p_f)`` reusing one factorization."""

    batch_shape = shifted.shape[:-2]
    width = shifted.shape[-1]
    batch_size = prod(batch_shape) if batch_shape else 1
    if batch_size == 0:
        zeros = jnp.zeros_like(neg_b_tilde)
        return zeros, zeros, jnp.ones(batch_shape, dtype=jnp.bool_)
    if width <= 4:
        plan = SmallLinearSolvePlan(width)
        first = solve_small_linear(plan, shifted, neg_b_tilde)
        p_t = first.value
        rhs_dp = jnp.zeros_like(p_t).at[..., 1:].set(-p_t[..., 1:])
        second = solve_small_linear(plan, shifted, rhs_dp)
        return p_t, second.value, first.successful & second.successful
    flat_m = shifted.reshape((batch_size, width, width))
    factorization = prepare_local_block_factorization(flat_m)
    first_res = solve_local_blocks_detailed(
        factorization, neg_b_tilde.reshape((batch_size, width))
    )
    p_flat = first_res.value
    rhs_dp_flat = jnp.zeros_like(p_flat).at[:, 1:].set(-p_flat[:, 1:])
    second_res = solve_local_blocks_detailed(factorization, rhs_dp_flat)
    ok = (~first_res.failed_blocks) & (~second_res.failed_blocks)
    return (
        p_flat.reshape(neg_b_tilde.shape),
        second_res.value.reshape(neg_b_tilde.shape),
        ok.reshape(batch_shape),
    )


def solve_coulomb_2d_disk_subproblem(
    G_tt: Array,
    b_t: Array,
    radius: Array,
    /,
    *,
    regularization: float = 1.0e-12,
    newton_iterations: int = 8,
) -> Array:
    """Solve ``min_{||t|| <= r} 0.5 t^T G_tt t + b_t^T t`` exactly on a 2D disk.

    Uses a branch-safe closed-form 2x2 symmetric eigendecomposition followed by
    safeguarded Newton-bisection on the globally concave secular function
    ``S(nu)^(-1/2) - 1/r = 0``.  Handles isotropic, rank-1, rank-0, and zero-radius
    inputs without NaN or branch discontinuities.
    """

    dtype = G_tt.dtype
    reg = jnp.asarray(regularization, dtype=dtype)
    r = jnp.maximum(jnp.asarray(radius, dtype=dtype), 0.0)
    g00 = G_tt[..., 0, 0]
    g11 = G_tt[..., 1, 1]
    g01 = 0.5 * (G_tt[..., 0, 1] + G_tt[..., 1, 0])
    trace = g00 + g11
    diff = g00 - g11
    disc = _safe_hypot(diff, 2.0 * g01)
    l1 = jnp.maximum(0.5 * (trace + disc), 0.0) + reg
    l2 = jnp.maximum(0.5 * (trace - disc), 0.0) + reg
    isotropic = (g01 == 0.0) & (diff == 0.0)
    theta = jnp.where(
        isotropic,
        0.0,
        0.5 * jnp.arctan2(2.0 * g01, jnp.where(isotropic, 1.0, diff)),
    )
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    b0 = b_t[..., 0]
    b1 = b_t[..., 1]
    d1 = cos_t * b0 + sin_t * b1
    d2 = -sin_t * b0 + cos_t * b1
    d_norm = _safe_hypot(d1, d2)
    pos1 = l1 > 0.0
    pos2 = l2 > 0.0
    u1_0 = jnp.where(pos1, -d1 / jnp.where(pos1, l1, 1.0), 0.0)
    u2_0 = jnp.where(pos2, -d2 / jnp.where(pos2, l2, 1.0), 0.0)
    can_interior = (pos1 | (d1 == 0.0)) & (pos2 | (d2 == 0.0))
    has_radius = r > 0.0
    is_interior = has_radius & can_interior & ((u1_0**2 + u2_0**2) <= r * r)
    is_boundary = has_radius & (~is_interior) & (d_norm > 0.0)
    safe_r = jnp.where(is_boundary, r, 1.0)
    inv_r = 1.0 / safe_r
    r_sq = safe_r * safe_r
    nu_lo0 = jnp.maximum(
        jnp.asarray(0.0, dtype=dtype),
        jnp.maximum(d_norm * inv_r - l1, jnp.abs(d2) * inv_r - l2),
    )
    nu_lo0 = jnp.maximum(nu_lo0, jnp.abs(d1) * inv_r - l1)
    nu_hi0 = jnp.maximum(nu_lo0, d_norm * inv_r - l2)
    d1_sq = d1 * d1
    d2_sq = d2 * d2

    def secular_step(
        _: Array, state: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        nu, lo, hi = state
        den1 = jnp.where(is_boundary, l1 + nu, 1.0)
        den2 = jnp.where(is_boundary, l2 + nu, 1.0)
        den1 = jnp.where(den1 > 0.0, den1, 1.0)
        den2 = jnp.where(den2 > 0.0, den2, 1.0)
        t1 = d1_sq / (den1 * den1)
        t2 = d2_sq / (den2 * den2)
        s_val = t1 + t2
        sp_val = -2.0 * (t1 / den1 + t2 / den2)
        lo_next = jnp.where(s_val > r_sq, jnp.maximum(lo, nu), lo)
        hi_next = jnp.where(s_val < r_sq, jnp.minimum(hi, nu), hi)
        safe_s = jnp.where(is_boundary & (s_val > 0.0), s_val, r_sq)
        safe_sp = jnp.where(is_boundary & (sp_val < 0.0), sp_val, -1.0)
        newton = nu + 2.0 * safe_s * (1.0 - jnp.sqrt(safe_s) * inv_r) / safe_sp
        mid = 0.5 * (lo_next + hi_next)
        inside = (newton >= lo_next) & (newton <= hi_next) & jnp.isfinite(newton)
        nu_next = jnp.where(is_boundary, jnp.where(inside, newton, mid), nu)
        return nu_next, lo_next, hi_next

    nu_star, _, _ = jax.lax.fori_loop(
        0, newton_iterations, secular_step, (nu_lo0, nu_lo0, nu_hi0)
    )
    den1 = jnp.where(is_boundary & ((l1 + nu_star) > 0.0), l1 + nu_star, 1.0)
    den2 = jnp.where(is_boundary & ((l2 + nu_star) > 0.0), l2 + nu_star, 1.0)
    u1_b = jnp.where(is_boundary, -d1 / den1, 0.0)
    u2_b = jnp.where(is_boundary, -d2 / den2, 0.0)
    u1 = jnp.where(is_interior, u1_0, u1_b)
    u2 = jnp.where(is_interior, u2_0, u2_b)
    t0 = cos_t * u1 - sin_t * u2
    t1 = sin_t * u1 + cos_t * u2
    return jnp.where(has_radius[..., None], jnp.stack((t0, t1), axis=-1), 0.0)


def _schur_3d_eval(
    g00: Array,
    g01: Array,
    g02: Array,
    g11: Array,
    g12: Array,
    g22: Array,
    b0: Array,
    b1: Array,
    b2: Array,
    nu: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Evaluate ``p(nu)`` and ``p'(nu)`` for ``(G + diag(0, nu, nu)) p = -b``."""

    h11 = g11 + nu
    h22 = g22 + nu
    det = h11 * h22 - g12 * g12
    safe_det = jnp.where(det > 0.0, det, 1.0)
    inv_det = 1.0 / safe_det
    # H^{-1} g_tn and H^{-1} b_t
    hg1 = (h22 * g01 - g12 * g02) * inv_det
    hg2 = (-g12 * g01 + h11 * g02) * inv_det
    hb1 = (h22 * b1 - g12 * b2) * inv_det
    hb2 = (-g12 * b1 + h11 * b2) * inv_det
    schur = g00 - (g01 * hg1 + g02 * hg2)
    safe_schur = jnp.where(schur > 0.0, schur, 1.0)
    pn = (-b0 + g01 * hb1 + g02 * hb2) / safe_schur
    pt1 = -(hb1 + hg1 * pn)
    pt2 = -(hb2 + hg2 * pn)
    # Derivative p'(nu) solves (G + diag(0, nu, nu)) p' = (0, -pt1, -pt2)^T
    hp1 = (h22 * pt1 - g12 * pt2) * inv_det
    hp2 = (-g12 * pt1 + h11 * pt2) * inv_det
    dpn = (g01 * hp1 + g02 * hp2) / safe_schur
    dpt1 = -(hp1 + hg1 * dpn)
    dpt2 = -(hp2 + hg2 * dpn)
    return pn, pt1, pt2, dpn, dpt1, dpt2


def _solve_coulomb_3d_sliding(
    G_reg: Array,
    b: Array,
    mu: Array,
    adhesion: Array,
    need_slide: Array,
    /,
    *,
    regularization: float,
    newton_iterations: int,
) -> Array:
    """Solve coupled 3D sliding via Schur-complement 1D secular Newton."""

    dtype = G_reg.dtype
    g00 = G_reg[..., 0, 0]
    g01 = 0.5 * (G_reg[..., 0, 1] + G_reg[..., 1, 0])
    g02 = 0.5 * (G_reg[..., 0, 2] + G_reg[..., 2, 0])
    g11 = G_reg[..., 1, 1]
    g12 = 0.5 * (G_reg[..., 1, 2] + G_reg[..., 2, 1])
    g22 = G_reg[..., 2, 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    max_nu = jnp.asarray(0.25, dtype=dtype) * jnp.sqrt(
        jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    )
    raw_delta_n = -b0 / safe_g00 + adhesion
    delta_n = jnp.where(
        need_slide & (raw_delta_n > 0.0),
        jnp.maximum(raw_delta_n, eps),
        one,
    )
    safe_mu = jnp.where(need_slide & (mu > 0.0), mu, one)
    bt_norm = _safe_hypot(b1, b2)
    gnt_norm = _safe_hypot(g01, g02)
    nu_hi0_raw = jnp.maximum(
        (bt_norm + gnt_norm * (jnp.abs(b0) / safe_g00 + adhesion)) / (safe_mu * delta_n),
        jnp.maximum(4.0 * (gnt_norm**2) / safe_g00, jnp.asarray(1.0e-6, dtype=dtype)),
    )
    nu_hi0 = jnp.where(need_slide, jnp.minimum(nu_hi0_raw, max_nu), one)

    def expand_step(_: Array, nu_hi: Array) -> Array:
        pn, pt1, pt2, _, _, _ = _schur_3d_eval(
            g00, g01, g02, g11, g12, g22, b0, b1, b2, nu_hi
        )
        phi = _safe_hypot(pt1, pt2) - mu * (pn + adhesion)
        too_small = (
            need_slide & ((phi > 0.0) | ((pn + adhesion) < 0.0)) & (nu_hi < max_nu)
        )
        return jnp.where(too_small, jnp.minimum(4.0 * nu_hi, max_nu), nu_hi)

    nu_hi = jax.lax.fori_loop(0, 12, expand_step, nu_hi0)
    nu_lo = jnp.zeros_like(nu_hi)
    nu_init = 0.5 * nu_hi

    def newton_step(
        _: Array, state: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        nu, lo, hi = state
        pn, pt1, pt2, dpn, dpt1, dpt2 = _schur_3d_eval(
            g00, g01, g02, g11, g12, g22, b0, b1, b2, nu
        )
        pt_norm = _safe_hypot(pt1, pt2)
        phi = pt_norm - mu * (pn + adhesion)
        safe_norm = jnp.where(pt_norm > 0.0, pt_norm, 1.0)
        dphi = jnp.where(pt_norm > 0.0, (pt1 * dpt1 + pt2 * dpt2) / safe_norm, 0.0) - (
            mu * dpn
        )
        lo_next = jnp.where(phi > 0.0, jnp.maximum(lo, nu), lo)
        hi_next = jnp.where(phi <= 0.0, jnp.minimum(hi, nu), hi)
        safe_dphi = jnp.where(need_slide & (dphi < 0.0), dphi, -1.0)
        cand = nu - phi / safe_dphi
        mid = 0.5 * (lo_next + hi_next)
        inside = (cand >= lo_next) & (cand <= hi_next) & (dphi < 0.0) & jnp.isfinite(cand)
        nu_next = jnp.where(need_slide, jnp.where(inside, cand, mid), nu)
        return nu_next, lo_next, hi_next

    nu_star, _, _ = jax.lax.fori_loop(
        0, newton_iterations, newton_step, (nu_init, nu_lo, nu_hi)
    )
    pn, pt1, pt2, _, _, _ = _schur_3d_eval(
        g00, g01, g02, g11, g12, g22, b0, b1, b2, nu_star
    )
    coupled = jnp.stack((pn, pt1, pt2), axis=-1)
    pt_norm = _safe_hypot(pt1, pt2)
    phi_final = jnp.abs(pt_norm - mu * (pn + adhesion))
    scale_ref = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype), mu * jnp.maximum(pn + adhesion, 0.0)
    )
    coupled_ok = (
        jnp.all(jnp.isfinite(coupled), axis=-1)
        & ((pn + adhesion) >= -1.0e-12)
        & (phi_final <= 1.0e-5 * scale_ref)
    )
    # Safeguarded alternating fallback for pathological or indefinite blocks
    pn_alt = jnp.maximum(-b0 / safe_g00, -adhesion)
    pt_alt = jnp.zeros(b.shape[:-1] + (2,), dtype=dtype)
    G_tt = G_reg[..., 1:3, 1:3]
    g_tn = G_reg[..., 1:3, 0]

    def alt_step(_: Array, state: tuple[Array, Array]) -> tuple[Array, Array]:
        pn_cur, pt_cur = state
        pn_next = jnp.maximum(
            -(b0 + g01 * pt_cur[..., 0] + g02 * pt_cur[..., 1]) / safe_g00,
            -adhesion,
        )
        bt_eff = b[..., 1:3] + g_tn * pn_next[..., None]
        pt_next = solve_coulomb_2d_disk_subproblem(
            G_tt,
            bt_eff,
            mu * (pn_next + adhesion),
            regularization=0.0,
        )
        return pn_next, pt_next

    pn_fb, pt_fb = jax.lax.fori_loop(0, 4, alt_step, (pn_alt, pt_alt))
    fallback = jnp.concatenate((pn_fb[..., None], pt_fb), axis=-1)
    return jnp.where(coupled_ok[..., None], coupled, fallback)


def solve_coulomb_3d_block_subproblem(
    G: Array,
    b: Array,
    mu: Array,
    adhesion: Array,
    /,
    *,
    regularization: float = 1.0e-12,
    newton_iterations: int = 12,
) -> Array:
    """Solve the coupled 3D Signorini--Coulomb block NCP with adhesion.

    Handles exact separation, frictionless contact, exact sticking via 3x3
    linear solve, and strongly coupled sliding (including off-diagonal
    normal-tangent coupling ``G_nt != 0``) via Schur-complement 1D secular
    Newton with safeguarded alternating fallback.
    """

    dtype = G.dtype
    reg = jnp.asarray(regularization, dtype=dtype)
    mu_ = jnp.maximum(jnp.asarray(mu, dtype=dtype), 0.0)
    adh = jnp.maximum(jnp.asarray(adhesion, dtype=dtype), 0.0)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=dtype), G.shape)
    G_sym = 0.5 * (G + jnp.swapaxes(G, -1, -2))
    G_reg = G_sym + reg * eye
    g00 = G_reg[..., 0, 0]
    safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
    separating = (b[..., 0] - g00 * adh) >= 0.0
    p_sep = jnp.zeros_like(b).at[..., 0].set(-adh)
    frictionless = mu_ <= 0.0
    p_fricless = (
        jnp.zeros_like(b).at[..., 0].set(jnp.maximum(-b[..., 0] / safe_g00, -adh))
    )
    stick_plan = SmallLinearSolvePlan(3)
    stick_res = solve_small_linear(stick_plan, G_reg, -b)
    p_stick = stick_res.value
    stick_pn = p_stick[..., 0] + adh
    stick_pt_norm = _safe_hypot(p_stick[..., 1], p_stick[..., 2])
    stick_ok = (
        stick_res.successful & (stick_pn >= 0.0) & (stick_pt_norm <= mu_ * stick_pn)
    )
    need_slide = (~separating) & (~frictionless) & (~stick_ok)
    p_slide = _solve_coulomb_3d_sliding(
        G_reg,
        b,
        mu_,
        adh,
        need_slide,
        regularization=regularization,
        newton_iterations=newton_iterations,
    )
    return jnp.where(
        separating[..., None],
        p_sep,
        jnp.where(
            frictionless[..., None],
            p_fricless,
            jnp.where(stick_ok[..., None], p_stick, p_slide),
        ),
    )


def _solve_elliptic_sliding_newton(
    G_tilde: Array,
    b_tilde: Array,
    fric_active: Array,
    adhesion: Array,
    g00: Array,
    b0: Array,
    need_slide: Array,
    /,
    *,
    iterations: int,
) -> Array:
    """Solve rescaled unit-cone sliding ``(G_tilde + diag(0, nu I)) p~ = -b~``."""

    dtype = G_tilde.dtype
    width = G_tilde.shape[-1]
    eye_fric = jnp.broadcast_to(
        jnp.zeros((width,), dtype=dtype).at[1:].set(1.0), G_tilde.shape[:-1]
    )
    fric_diag = jnp.where(
        jnp.concatenate(
            (jnp.zeros(fric_active.shape[:-1] + (1,), dtype=jnp.bool_), fric_active),
            axis=-1,
        ),
        eye_fric,
        0.0,
    )
    safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    max_nu = jnp.asarray(0.25, dtype=dtype) * jnp.sqrt(
        jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    )
    raw_delta_n = -b0 / safe_g00 + adhesion
    delta_n = jnp.where(
        need_slide & (raw_delta_n > 0.0),
        jnp.maximum(raw_delta_n, eps),
        one,
    )
    bt_norm = _safe_norm(b_tilde[..., 1:])
    gnt_norm = _safe_norm(G_tilde[..., 0, 1:])
    nu_hi0_raw = jnp.maximum(
        (bt_norm + gnt_norm * (jnp.abs(b0) / safe_g00 + adhesion)) / delta_n,
        jnp.maximum(4.0 * (gnt_norm**2) / safe_g00, jnp.asarray(1.0e-6, dtype=dtype)),
    )
    nu_hi0 = jnp.where(need_slide, jnp.minimum(nu_hi0_raw, max_nu), one)

    diag_eye = jnp.broadcast_to(jnp.eye(width, dtype=dtype), G_tilde.shape)

    def eval_p(nu: Array) -> tuple[Array, Array, Array]:
        shifted = G_tilde + (nu[..., None] * fric_diag)[..., :, None] * diag_eye
        p_tilde, ok = _solve_local_block_linear(shifted, -b_tilde)
        pn = p_tilde[..., 0]
        pf_norm = _safe_norm(p_tilde[..., 1:])
        return p_tilde, pf_norm - (pn + adhesion), ok

    def expand_step(_: Array, nu_hi: Array) -> Array:
        p_t, phi, _ = eval_p(nu_hi)
        too_small = (
            need_slide
            & ((phi > 0.0) | ((p_t[..., 0] + adhesion) < 0.0))
            & (nu_hi < max_nu)
        )
        return jnp.where(too_small, jnp.minimum(4.0 * nu_hi, max_nu), nu_hi)

    nu_hi = jax.lax.fori_loop(0, 12, expand_step, nu_hi0)
    nu_lo = jnp.zeros_like(nu_hi)
    nu_init = 0.5 * nu_hi

    def newton_step(
        _: Array, state: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        nu, lo, hi = state
        shifted = G_tilde + (nu[..., None] * fric_diag)[..., :, None] * diag_eye
        p_t, dp_t, ok = _solve_elliptic_newton_pair(shifted, -b_tilde)
        pn = p_t[..., 0]
        pf = p_t[..., 1:]
        pf_norm = _safe_norm(pf)
        phi = pf_norm - (pn + adhesion)
        safe_norm = jnp.where(pf_norm > 0.0, pf_norm, 1.0)
        dphi = (
            jnp.where(
                pf_norm > 0.0,
                jnp.sum(pf * dp_t[..., 1:], axis=-1) / safe_norm,
                0.0,
            )
            - dp_t[..., 0]
        )
        lo_next = jnp.where(phi > 0.0, jnp.maximum(lo, nu), lo)
        hi_next = jnp.where(phi <= 0.0, jnp.minimum(hi, nu), hi)
        safe_dphi = jnp.where(need_slide & (dphi < 0.0), dphi, -1.0)
        cand = nu - phi / safe_dphi
        mid = 0.5 * (lo_next + hi_next)
        inside = (
            ok & (cand >= lo_next) & (cand <= hi_next) & (dphi < 0.0) & jnp.isfinite(cand)
        )
        nu_next = jnp.where(need_slide, jnp.where(inside, cand, mid), nu)
        return nu_next, lo_next, hi_next

    nu_star, _, _ = jax.lax.fori_loop(0, iterations, newton_step, (nu_init, nu_lo, nu_hi))
    p_star, _, _ = eval_p(nu_star)
    return p_star


def solve_elliptic_cone_block_subproblem(
    G: Array,
    b: Array,
    mu_components: Array,
    adhesion: Array,
    active_mask: Array,
    /,
    *,
    regularization: float = 1.0e-12,
    iterations: int = 12,
) -> Array:
    """Solve coupled elliptic friction cone block NCP (``COULOMB_TORSIONAL`` / ``COULOMB_SPATIAL``).

    Rescales active frictional directions by ``p~_k = p_k / mu_k`` so the
    elliptic maximum-dissipation sliding optimality condition reduces to an
    isotropic unit-cone coupled secular equation in one scalar multiplier.
    """

    dtype = G.dtype
    width = G.shape[-1]
    reg = jnp.asarray(regularization, dtype=dtype)
    adh = jnp.maximum(jnp.asarray(adhesion, dtype=dtype), 0.0)
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    eye = jnp.broadcast_to(jnp.eye(width, dtype=dtype), G.shape)
    G_sym = 0.5 * (G + jnp.swapaxes(G, -1, -2))
    active_2d = mask[..., :, None] & mask[..., None, :]
    G_reg = jnp.where(active_2d, G_sym + reg * eye, eye)
    b_masked = jnp.where(mask, b, 0.0)
    g00 = G_reg[..., 0, 0]
    safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
    separating = (b_masked[..., 0] - g00 * adh) >= 0.0
    p_sep = jnp.zeros_like(b).at[..., 0].set(jnp.where(mask[..., 0], -adh, 0.0))
    if width == 1:
        p_n = jnp.maximum(-b_masked[..., 0] / safe_g00, -adh)
        return jnp.where(
            mask, jnp.where(separating[..., None], p_sep, p_n[..., None]), 0.0
        )
    mu_c = jnp.where(
        mask[..., 1:], jnp.maximum(jnp.asarray(mu_components, dtype=dtype), 0.0), 0.0
    )
    fric_active = mask[..., 1:] & (mu_c > 0.0)
    has_fric = jnp.any(fric_active, axis=-1)
    p_fricless = (
        jnp.zeros_like(b)
        .at[..., 0]
        .set(
            jnp.where(mask[..., 0], jnp.maximum(-b_masked[..., 0] / safe_g00, -adh), 0.0)
        )
    )
    stick_mask = jnp.concatenate((mask[..., :1], fric_active), axis=-1)
    stick_2d = stick_mask[..., :, None] & stick_mask[..., None, :]
    G_stick = jnp.where(stick_2d, G_sym + reg * eye, eye)
    b_stick = jnp.where(stick_mask, b, 0.0)
    p_stick, stick_solved = _solve_local_block_linear(G_stick, -b_stick)
    p_stick = jnp.where(stick_mask, p_stick, 0.0)
    stick_pn = p_stick[..., 0] + adh
    safe_mu = jnp.where(fric_active, mu_c, 1.0)
    elliptic_norm = _safe_norm(jnp.where(fric_active, p_stick[..., 1:] / safe_mu, 0.0))
    stick_ok = stick_solved & (stick_pn >= 0.0) & (elliptic_norm <= stick_pn)
    need_slide = (~separating) & has_fric & (~stick_ok)
    # Rescale active frictional DOFs: D = diag(1, mu_1, ..., mu_{w-1})
    scale_vec = jnp.concatenate(
        (
            jnp.ones(mu_c.shape[:-1] + (1,), dtype=dtype),
            jnp.where(fric_active, mu_c, 1.0),
        ),
        axis=-1,
    )
    G_scaled = scale_vec[..., :, None] * G_stick * scale_vec[..., None, :]
    G_tilde = jnp.where(stick_2d, G_scaled, eye)
    b_tilde = jnp.where(stick_mask, scale_vec * b_stick, 0.0)
    p_tilde = _solve_elliptic_sliding_newton(
        G_tilde,
        b_tilde,
        fric_active,
        adh,
        g00,
        b_masked[..., 0],
        need_slide,
        iterations=iterations,
    )
    p_slide = jnp.where(stick_mask, scale_vec * p_tilde, 0.0)
    result = jnp.where(
        separating[..., None],
        p_sep,
        jnp.where(
            (~has_fric)[..., None],
            p_fricless,
            jnp.where(stick_ok[..., None], p_stick, p_slide),
        ),
    )
    return jnp.where(mask, result, 0.0)


def solve_bilateral_block_subproblem(
    G: Array,
    b: Array,
    active_mask: Array,
    /,
    *,
    regularization: float = 1.0e-12,
) -> Array:
    """Solve active bilateral equality block ``G_active p_active = -b_active``."""

    dtype = G.dtype
    width = G.shape[-1]
    reg = jnp.asarray(regularization, dtype=dtype)
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    eye = jnp.broadcast_to(jnp.eye(width, dtype=dtype), G.shape)
    active_2d = mask[..., :, None] & mask[..., None, :]
    M = jnp.where(active_2d, G + reg * eye, eye)
    rhs = jnp.where(mask, -b, 0.0)
    sol, _ = _solve_local_block_linear(M, rhs)
    return jnp.where(mask, sol, 0.0)


def _box_coordinate_sweep(
    G_reg: Array,
    b_masked: Array,
    lower: Array,
    upper: Array,
    mask: Array,
    p: Array,
    /,
) -> Array:
    """One strictly monotone coordinate Gauss-Seidel sweep on a box QP block."""

    width = G_reg.shape[-1]
    for col in range(width):
        row = G_reg[..., col, :]
        diag = row[..., col]
        safe_diag = jnp.where(diag > 0.0, diag, 1.0)
        dot = jnp.sum(row * p, axis=-1) - diag * p[..., col]
        target = -(b_masked[..., col] + dot) / safe_diag
        clamped = jnp.clip(target, lower[..., col], upper[..., col])
        p = p.at[..., col].set(jnp.where(mask[..., col], clamped, 0.0))
    return p


def solve_box_block_subproblem(
    G: Array,
    b: Array,
    lower: Array,
    upper: Array,
    active_mask: Array,
    /,
    *,
    regularization: float = 1.0e-12,
    iterations: int = 12,
) -> Array:
    """Solve bounded box QP block ``min_{l <= p <= u} 0.5 p^T G p + b^T p``.

    Uses exact closed-form clipping for width 1 and Primal-Dual Active Set
    (PDAS) with strictly monotone coordinate-descent safeguarding for general
    widths.
    """

    dtype = G.dtype
    width = G.shape[-1]
    reg = jnp.asarray(regularization, dtype=dtype)
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    b_masked = jnp.where(mask, b, 0.0)
    if width == 1:
        diag = jnp.maximum(G[..., 0, 0], 0.0) + reg
        safe_diag = jnp.where(diag > 0.0, diag, 1.0)
        sol = jnp.clip(-b_masked[..., 0] / safe_diag, lo[..., 0], hi[..., 0])
        return jnp.where(mask, sol[..., None], 0.0)
    eye = jnp.broadcast_to(jnp.eye(width, dtype=dtype), G.shape)
    G_sym = 0.5 * (G + jnp.swapaxes(G, -1, -2))
    active_2d = mask[..., :, None] & mask[..., None, :]
    G_reg = jnp.where(active_2d, G_sym + reg * eye, eye)
    p_uncon, ok_uncon = _solve_local_block_linear(G_reg, -b_masked)
    p_uncon = jnp.where(mask, p_uncon, 0.0)
    interior = ok_uncon & jnp.all((~mask) | ((p_uncon >= lo) & (p_uncon <= hi)), axis=-1)
    p0 = jnp.where(mask, jnp.clip(p_uncon, lo, hi), 0.0)
    finite_lo = jnp.isfinite(lo)
    finite_hi = jnp.isfinite(hi)
    safe_lo = jnp.where(finite_lo, lo, 0.0)
    safe_hi = jnp.where(finite_hi, hi, 0.0)
    diag_g = jnp.maximum(jnp.diagonal(G_reg, axis1=-2, axis2=-1), reg)
    safe_diag_g = jnp.where(diag_g > 0.0, diag_g, 1.0)

    def energy(point: Array) -> Array:
        gp = contract("...ij,...j->...i", G_reg, point)
        return 0.5 * jnp.sum(point * gp, axis=-1) + jnp.sum(b_masked * point, axis=-1)

    def pdas_step(_: Array, p_cur: Array) -> Array:
        grad = contract("...ij,...j->...i", G_reg, p_cur) + b_masked
        trial = p_cur - grad / safe_diag_g
        at_lo = mask & finite_lo & (trial <= safe_lo)
        at_hi = mask & finite_hi & (trial >= safe_hi) & (~at_lo)
        free = mask & (~at_lo) & (~at_hi)
        p_pin = jnp.where(at_lo, safe_lo, jnp.where(at_hi, safe_hi, 0.0))
        rhs_free = -(b_masked + contract("...ij,...j->...i", G_reg, p_pin))
        free_2d = free[..., :, None] & free[..., None, :]
        M_free = jnp.where(free_2d, G_reg, eye)
        p_free, ok_free = _solve_local_block_linear(
            M_free, jnp.where(free, rhs_free, 0.0)
        )
        p_cand = jnp.where(
            mask,
            jnp.clip(jnp.where(free, p_free, p_pin), lo, hi),
            0.0,
        )
        accept = ok_free & (energy(p_cand) < energy(p_cur))
        p_gs = _box_coordinate_sweep(G_reg, b_masked, lo, hi, mask, p_cur)
        return jnp.where(accept[..., None], p_cand, p_gs)

    p_solved = jax.lax.fori_loop(0, iterations, pdas_step, p0)
    return jnp.where(interior[..., None], p_uncon, p_solved)


def _extract_mobile_block_bodies(
    left: np.ndarray,
    right: np.ndarray,
    valid: np.ndarray,
    static_set: set[int],
    /,
) -> tuple[list[tuple[int, ...]], dict[int, int]]:
    body_degree: dict[int, int] = {}
    block_bodies: list[tuple[int, ...]] = []
    for idx in range(left.shape[0]):
        if not valid[idx]:
            block_bodies.append(())
            continue
        bodies: list[int] = []
        for bid in (int(left[idx]), int(right[idx])):
            if bid >= 0 and bid not in static_set and bid not in bodies:
                bodies.append(bid)
                body_degree[bid] = body_degree.get(bid, 0) + 1
        block_bodies.append(tuple(bodies))
    return block_bodies, body_degree


def _greedy_color_blocks(
    block_bodies: list[tuple[int, ...]],
    body_degree: dict[int, int],
    /,
) -> tuple[np.ndarray, list[int]]:
    num_items = len(block_bodies)
    if num_items == 0:
        return np.empty((0,), dtype=np.int32), [0]
    if coloring_compute_available():
        body_to_res = {bid: idx for idx, bid in enumerate(body_degree)}
        offsets = np.empty((num_items + 1,), dtype=np.int64)
        offsets[0] = 0
        flat_res: list[int] = []
        for idx, incident in enumerate(block_bodies):
            for bid in incident:
                flat_res.append(body_to_res[bid])
            offsets[idx + 1] = len(flat_res)
        _, order, color_offsets, _ = color_hypergraph_degree(
            num_items,
            len(body_to_res),
            offsets,
            np.asarray(flat_res, dtype=np.int32),
        )
        return order, color_offsets.tolist()

    priority = sorted(
        range(num_items),
        key=lambda i: (
            -max((body_degree[b] for b in block_bodies[i]), default=0),
            i,
        ),
    )
    body_colors: dict[int, set[int]] = {}
    color_groups: list[list[int]] = []
    for idx in priority:
        incident = block_bodies[idx]
        if not incident:
            color = 0
        else:
            forbidden: set[int] = set()
            for bid in incident:
                forbidden.update(body_colors.get(bid, ()))
            color = 0
            while color in forbidden:
                color += 1
            for bid in incident:
                body_colors.setdefault(bid, set()).add(color)
        while len(color_groups) <= color:
            color_groups.append([])
        color_groups[color].append(idx)
    order_list: list[int] = []
    offsets_list: list[int] = [0]
    for group in color_groups:
        group.sort()
        order_list.extend(group)
        offsets_list.append(len(order_list))
    return np.asarray(order_list, dtype=np.int32), offsets_list


@final
class ContactColoringPlan(StrictModule, NonTrainableState):
    """Deterministic host graph coloring partitioning blocks into conflict-free colors.

    Blocks within each color slice ``block_order[color_offsets[c]:color_offsets[c+1]]``
    share no mobile body and may be updated in parallel during colored block-PGS.
    """

    block_order: Array
    color_offsets: tuple[int, ...] = eqx.field(static=True)
    color_count: int = eqx.field(static=True)
    coloring_id: str = eqx.field(static=True)

    def __init__(
        self,
        block_order: ConvertibleToArray,
        color_offsets: Sequence[int],
        /,
    ) -> None:
        order = np.asarray(block_order, dtype=np.int32)
        offsets = tuple(int(offset) for offset in color_offsets)
        if order.ndim != 1:
            raise ValueError("block_order must be a 1D integer array.")
        count = order.shape[0]
        if not offsets or offsets[0] != 0 or offsets[-1] != count:
            raise ValueError("color_offsets must start at 0 and end at block count.")
        if any(offsets[i] > offsets[i + 1] for i in range(len(offsets) - 1)):
            raise ValueError("color_offsets must be non-decreasing.")
        if count and not np.array_equal(np.sort(order), np.arange(count, dtype=np.int32)):
            raise ValueError("block_order must be a permutation of 0..blocks-1.")
        self.block_order = jnp.asarray(order)
        self.color_offsets = offsets
        self.color_count = len(offsets) - 1
        self.coloring_id = canonical_fingerprint(
            {
                "kind": "contact-coloring-plan",
                "offsets": list(offsets),
                "order": array_tree_fingerprint(order),
            }
        )

    @classmethod
    def from_body_pairs(
        cls,
        left_body_ids: ConvertibleToArray,
        right_body_ids: ConvertibleToArray,
        valid_mask: ConvertibleToArray,
        /,
        *,
        static_body_ids: Sequence[int] = (),
    ) -> ContactColoringPlan:
        """Build a deterministic greedy graph coloring over mobile body conflicts."""

        left = np.asarray(left_body_ids, dtype=np.int64)
        right = np.asarray(right_body_ids, dtype=np.int64)
        valid = np.asarray(valid_mask, dtype=np.bool_)
        if left.ndim != 1 or right.shape != left.shape or valid.shape != left.shape:
            raise ValueError("Body IDs and valid_mask must have matching 1D shapes.")
        if left.shape[0] == 0:
            return cls(np.empty((0,), dtype=np.int32), (0,))
        static_set = {int(body_id) for body_id in static_body_ids}
        block_bodies, body_degree = _extract_mobile_block_bodies(
            left, right, valid, static_set
        )
        order, offsets = _greedy_color_blocks(block_bodies, body_degree)
        return cls(order, offsets)


class AbstractFactoredContactResponse(AbstractLinearOperator):
    """Base operator for matrix-free O(1)/O(depth) factored PGS contact responses.

    Subclasses maintain a factored velocity state ``s`` (for example
    ``Delta v = M^-1 J^T p``) so individual block velocities ``(W p)_i`` and
    incremental impulse updates ``Delta p_i`` execute without forming the dense
    Delassus matrix.
    """

    @abc.abstractmethod
    def diagonal_blocks(self, /) -> Array:
        """Return ``(blocks, width, width)`` diagonal response blocks ``W_ii``."""
        raise NotImplementedError

    @abc.abstractmethod
    def initial_state(self, impulse: Array, /) -> PyTree[Array]:
        """Initialize the factored velocity state for starting ``impulse``."""
        raise NotImplementedError

    @abc.abstractmethod
    def block_velocity(self, state: PyTree[Array], block_index: Array, /) -> Array:
        """Evaluate ``(W p)_i`` at ``block_index`` from factored ``state``."""
        raise NotImplementedError

    @abc.abstractmethod
    def update_state(
        self,
        state: PyTree[Array],
        block_index: Array,
        impulse_delta: Array,
        /,
    ) -> PyTree[Array]:
        """Update factored ``state`` for an impulse increment on ``block_index``."""
        raise NotImplementedError

    def batch_velocities(self, state: PyTree[Array], block_indices: Array, /) -> Array:
        """Evaluate ``(W p)_i`` for a batch of conflict-free ``block_indices``."""

        return jax.vmap(lambda idx: self.block_velocity(state, idx))(block_indices)

    def update_state_batch(
        self,
        state: PyTree[Array],
        block_indices: Array,
        impulse_deltas: Array,
        /,
    ) -> PyTree[Array]:
        """Apply incremental updates for a batch of ``block_indices``."""

        def body(pos: Array, current: PyTree[Array]) -> PyTree[Array]:
            return self.update_state(current, block_indices[pos], impulse_deltas[pos])

        return jax.lax.fori_loop(0, block_indices.shape[0], body, state)


def _extract_diagonal_blocks(
    response: AbstractLinearOperator,
    count: int,
    width: int,
    dtype: DTypeLike,
    /,
    *,
    diagonal_blocks: ConvertibleToArray | None = None,
) -> Array:
    """Extract ``(count, width, width)`` diagonal blocks ``W_ii`` of ``response``."""

    if diagonal_blocks is not None:
        blocks = jnp.asarray(diagonal_blocks, dtype=dtype)
        if blocks.shape != (count, width, width):
            raise ValueError("diagonal_blocks must have shape (blocks, width, width).")
        return blocks
    if count == 0:
        return jnp.empty((0, width, width), dtype=dtype)
    if isinstance(response, AbstractFactoredContactResponse):
        blocks = jnp.asarray(response.diagonal_blocks(), dtype=dtype)
        if blocks.shape != (count, width, width):
            raise ValueError("Factored diagonal_blocks has invalid shape.")
        return blocks
    if isinstance(response, DenseLinearOperator):
        matrix = jnp.asarray(response.matrix, dtype=dtype).reshape(
            (count, width, count, width)
        )
        indices = jnp.arange(count)
        return matrix[indices, :, indices, :]
    if response.properties.block_diagonal:
        columns = []
        for col in range(width):
            basis = jnp.zeros((count, width), dtype=dtype).at[:, col].set(1.0)
            columns.append(jnp.asarray(response.mv(basis), dtype=dtype))
        return jnp.stack(columns, axis=-1)

    def probe_block(block_index: Array) -> Array:
        cols = []
        for col in range(width):
            basis = jnp.zeros((count, width), dtype=dtype).at[block_index, col].set(1.0)
            cols.append(jnp.asarray(response.mv(basis), dtype=dtype)[block_index])
        return jnp.stack(cols, axis=-1)

    return jax.lax.map(probe_block, jnp.arange(count))


@final
class TongeActiveSlabPolicy(StrictModule, NonTrainableState):
    """Tonge dynamic active-slab mass-splitting policy for high-mass-ratio PGS/TGS."""

    enable_dynamic_mass_splitting: bool = eqx.field(static=True)
    max_slabs: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        enable_dynamic_mass_splitting: bool = False,
        max_slabs: int = 8,
    ) -> None:
        if not isinstance(enable_dynamic_mass_splitting, bool):
            raise TypeError("enable_dynamic_mass_splitting must be a bool.")
        if isinstance(max_slabs, bool) or not isinstance(max_slabs, Integral):
            raise TypeError("max_slabs must be a positive integer.")
        slabs = int(max_slabs)
        if slabs < 1:
            raise ValueError("max_slabs must be >= 1.")
        self.enable_dynamic_mass_splitting = enable_dynamic_mass_splitting
        self.max_slabs = slabs
        self.policy_id = canonical_fingerprint(
            {
                "kind": "tonge-active-slab-policy",
                "enable_dynamic_mass_splitting": enable_dynamic_mass_splitting,
                "max_slabs": slabs,
            }
        )


def _resolve_active_slab_body_count(
    left_body_indices: ConvertibleToArray,
    right_body_indices: ConvertibleToArray,
    body_count: int | None,
    /,
) -> int:
    """Resolve static dynamic-body count without device-to-host synchronization."""

    if body_count is not None:
        if isinstance(body_count, bool) or not isinstance(body_count, int):
            raise TypeError("body_count must be an int or None.")
        if body_count < 0:
            raise ValueError("body_count must be nonnegative.")
        return body_count
    if isinstance(left_body_indices, (jax_core.Tracer, jax.Array)) or isinstance(
        right_body_indices, (jax_core.Tracer, jax.Array)
    ):
        raise ValueError(
            "body_count must be provided as an explicit static integer when "
            "body index inputs are JAX arrays or tracers."
        )
    left_host = np.asarray(left_body_indices, dtype=np.int32)
    right_host = np.asarray(right_body_indices, dtype=np.int32)
    if left_host.size == 0:
        return 0
    return max(1, int(np.maximum(np.max(left_host), np.max(right_host))) + 1)


def compute_active_slab_scales(
    left_body_indices: ConvertibleToArray,
    right_body_indices: ConvertibleToArray,
    active_mask: ConvertibleToArray,
    /,
    *,
    max_slabs: int = 8,
    body_count: int | None = None,
    dtype: DTypeLike = jnp.float64,
) -> Array:
    """Compute per-block Tonge active-slab split scale ``ref_i >= 1`` in pure JAX.

    Counts active constraints incident to each dynamic body (body index >= 0),
    clamps ``ref_b = clip(max(1, count_b), 1, max_slabs)``, and returns
    ``max(ref_left, ref_right)`` for every active block (``1.0`` for inactive
    or purely static blocks). When ``left_body_indices`` or ``right_body_indices``
    are JAX arrays or tracers, ``body_count`` must be supplied as an explicit
    static integer so no host synchronization occurs.
    """

    left = jnp.asarray(left_body_indices, dtype=jnp.int32)
    right = jnp.asarray(right_body_indices, dtype=jnp.int32)
    active = jnp.asarray(active_mask, dtype=jnp.bool_)
    if left.ndim != 1 or right.shape != left.shape or active.shape != left.shape:
        raise ValueError("Body indices and active_mask must have matching 1D shapes.")
    count = left.shape[0]
    out_dtype = jnp.dtype(dtype)
    if count == 0:
        return jnp.ones((0,), dtype=out_dtype)
    num_bodies = _resolve_active_slab_body_count(
        left_body_indices, right_body_indices, body_count
    )
    if num_bodies == 0:
        return jnp.ones((count,), dtype=out_dtype)
    counts = jnp.zeros((num_bodies,), dtype=jnp.int32)
    left_dyn = active & (left >= 0) & (left < num_bodies)
    right_dyn = active & (right >= 0) & (right < num_bodies)
    safe_left = jnp.where(left_dyn, left, 0)
    safe_right = jnp.where(right_dyn, right, 0)
    counts = counts.at[safe_left].add(left_dyn.astype(jnp.int32))
    counts = counts.at[safe_right].add(right_dyn.astype(jnp.int32))
    ref_body = jnp.clip(jnp.maximum(counts, 1), 1, int(max_slabs))
    ref_left = jnp.where(left_dyn, ref_body[safe_left], 1)
    ref_right = jnp.where(right_dyn, ref_body[safe_right], 1)
    ref_pair = jnp.maximum(ref_left, ref_right)
    return jnp.where(
        active, ref_pair.astype(out_dtype), jnp.asarray(1.0, dtype=out_dtype)
    )


@final
class PGSStageSchedule(StrictModule, NonTrainableState):
    """Ordered block sweep schedule for multi-stage PGS (e.g., grasping brackets)."""

    block_order: Array
    stage_offsets: tuple[int, ...] = eqx.field(static=True)
    block_count: int = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(
        self,
        block_order: ConvertibleToArray,
        /,
        *,
        block_count: int | None = None,
        stage_offsets: Sequence[int] | None = None,
    ) -> None:
        order = np.asarray(block_order, dtype=np.int32)
        if order.ndim != 1:
            raise ValueError("block_order must be a 1D integer array.")
        total_steps = order.shape[0]
        resolved_blocks = total_steps if block_count is None else int(block_count)
        if resolved_blocks < 0:
            raise ValueError("block_count must be nonnegative.")
        if total_steps > 0 and (
            int(np.min(order)) < 0 or int(np.max(order)) >= resolved_blocks
        ):
            raise ValueError("block_order indices must lie in [0, block_count).")
        offsets = (
            (0, total_steps)
            if stage_offsets is None
            else tuple(int(offset) for offset in stage_offsets)
        )
        if not offsets or offsets[0] != 0 or offsets[-1] != total_steps:
            raise ValueError("stage_offsets must start at 0 and end at len(block_order).")
        if any(offsets[i] > offsets[i + 1] for i in range(len(offsets) - 1)):
            raise ValueError("stage_offsets must be non-decreasing.")
        self.block_order = jnp.asarray(order)
        self.stage_offsets = offsets
        self.block_count = resolved_blocks
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "pgs-stage-schedule",
                "block_count": resolved_blocks,
                "stage_offsets": list(offsets),
                "order": array_tree_fingerprint(order),
            }
        )

    @classmethod
    def from_stages(
        cls, stages: Sequence[ConvertibleToArray], block_count: int, /
    ) -> PGSStageSchedule:
        """Build a multi-stage sweep schedule by concatenating stage index arrays."""
        chunks: list[np.ndarray] = []
        offsets: list[int] = [0]
        for stage in stages:
            arr = np.asarray(stage, dtype=np.int32)
            if arr.ndim != 1:
                raise ValueError("Each stage must be a 1D integer index array.")
            chunks.append(arr)
            offsets.append(offsets[-1] + arr.shape[0])
        order = (
            np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.int32)
        )
        return cls(order, block_count=block_count, stage_offsets=offsets)

    @classmethod
    def articulation_contact_last(
        cls, contact_count: int, total_blocks: int, /
    ) -> PGSStageSchedule:
        """Order articulation constraints first and contact blocks last."""
        contacts = int(contact_count)
        total = int(total_blocks)
        if contacts < 0 or total < contacts:
            raise ValueError("Require 0 <= contact_count <= total_blocks.")
        articulation_idx = np.arange(contacts, total, dtype=np.int32)
        contact_idx = np.arange(0, contacts, dtype=np.int32)
        return cls.from_stages((articulation_idx, contact_idx), total)


@final
class MatrixFreePGSContactSolverPlan(StrictModule, NonTrainableState):
    """Matrix-free block Projected Gauss-Seidel solver controls."""

    maximum_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    local_solver: PGSLocalSolverKind = eqx.field(static=True)
    sweep_order: PGSSweepOrder = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    active_slab_policy: TongeActiveSlabPolicy | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_iterations: int = 100,
        tolerance: float = 1.0e-8,
        relaxation: float = 1.0,
        local_solver: PGSLocalSolverKind = "coupled-3d",
        sweep_order: PGSSweepOrder = "gauss-seidel",
        regularization: float = 1.0e-12,
        active_slab_policy: TongeActiveSlabPolicy | None = None,
    ) -> None:
        iterations = int(maximum_iterations)
        tolerance_ = float(tolerance)
        relaxation_ = float(relaxation)
        local_solver_ = parse(local_solver, PGSLocalSolverKind, "local_solver")
        sweep_order_ = parse(sweep_order, PGSSweepOrder, "sweep_order")
        regularization_ = float(regularization)
        if active_slab_policy is not None and not isinstance(
            active_slab_policy, TongeActiveSlabPolicy
        ):
            raise TypeError("active_slab_policy must be TongeActiveSlabPolicy or None.")
        if iterations <= 0:
            raise ValueError("maximum_iterations must be positive.")
        if tolerance_ <= 0.0 or not np.isfinite(tolerance_):
            raise ValueError("tolerance must be finite and positive.")
        if not 0.0 < relaxation_ < 2.0 or not np.isfinite(relaxation_):
            raise ValueError("relaxation must lie in (0, 2).")
        if regularization_ < 0.0 or not np.isfinite(regularization_):
            raise ValueError("regularization must be finite and nonnegative.")
        self.maximum_iterations = iterations
        self.tolerance = tolerance_
        self.relaxation = relaxation_
        self.local_solver = local_solver_
        self.sweep_order = sweep_order_
        self.regularization = regularization_
        self.active_slab_policy = active_slab_policy
        payload: dict[str, object] = {
            "kind": "matrix-free-pgs-contact-solver-plan",
            "maximum_iterations": iterations,
            "tolerance": tolerance_.hex(),
            "relaxation": relaxation_.hex(),
            "local_solver": local_solver_,
            "sweep_order": sweep_order_,
            "regularization": regularization_.hex(),
        }
        if active_slab_policy is not None:
            payload["active_slab_policy"] = active_slab_policy.policy_id
        self.plan_id = canonical_fingerprint(payload)

    @property
    def absolute_tolerance(self) -> float:
        return self.tolerance

    @property
    def relative_tolerance(self) -> float:
        return 0.0


def _solve_coulomb_general(
    G: Array,
    r: Array,
    p_cur: Array,
    mu_t: Array,
    adhesion: Array,
    mask: Array,
    mu_comp: Array,
    local_solver: PGSLocalSolverKind,
    regularization: float,
    /,
) -> Array:
    """Dispatch Coulomb block local solve for arbitrary width and local solver."""

    dtype = G.dtype
    width = G.shape[-1]
    reg = jnp.asarray(regularization, dtype=dtype)
    if width == 1:
        g00 = jnp.maximum(G[..., 0, 0], 0.0) + reg
        safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
        return jnp.maximum(-r[..., 0] / safe_g00, -adhesion)[..., None]
    if width == 2:
        g00 = jnp.maximum(G[..., 0, 0], 0.0) + reg
        safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
        g11 = jnp.maximum(G[..., 1, 1], 0.0) + reg
        safe_g11 = jnp.where(g11 > 0.0, g11, 1.0)
        match local_solver:
            case "split-2d-disk":
                pn = jnp.maximum(
                    -(r[..., 0] + G[..., 0, 1] * p_cur[..., 1]) / safe_g00, -adhesion
                )
                lim = mu_t * (pn + adhesion)
                pt = jnp.clip(-(r[..., 1] + G[..., 1, 0] * pn) / safe_g11, -lim, lim)
                return jnp.stack((pn, pt), axis=-1)
            case "coupled-3d":
                pad_G = jnp.zeros(G.shape[:-2] + (3, 3), dtype=dtype)
                pad_G = pad_G.at[..., :2, :2].set(G).at[..., 2, 2].set(1.0)
                pad_r = jnp.zeros(r.shape[:-1] + (3,), dtype=dtype).at[..., :2].set(r)
                return solve_coulomb_3d_block_subproblem(
                    pad_G, pad_r, mu_t, adhesion, regularization=regularization
                )[..., :2]
            case "elliptic":
                return solve_elliptic_cone_block_subproblem(
                    G, r, mu_comp, adhesion, mask, regularization=regularization
                )
            case _ as unreachable:
                assert_never(unreachable)
    G3 = G[..., :3, :3]
    r3 = r[..., :3]
    match local_solver:
        case "split-2d-disk":
            g00 = jnp.maximum(G3[..., 0, 0], 0.0) + reg
            safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
            pn = jnp.maximum(
                -(
                    r3[..., 0]
                    + G3[..., 0, 1] * p_cur[..., 1]
                    + G3[..., 0, 2] * p_cur[..., 2]
                )
                / safe_g00,
                -adhesion,
            )
            bt = r3[..., 1:3] + G3[..., 1:3, 0] * pn[..., None]
            pt = solve_coulomb_2d_disk_subproblem(
                G3[..., 1:3, 1:3],
                bt,
                mu_t * (pn + adhesion),
                regularization=regularization,
            )
            sol3 = jnp.concatenate((pn[..., None], pt), axis=-1)
        case "coupled-3d":
            sol3 = solve_coulomb_3d_block_subproblem(
                G3, r3, mu_t, adhesion, regularization=regularization
            )
        case "elliptic":
            return solve_elliptic_cone_block_subproblem(
                G, r, mu_comp, adhesion, mask, regularization=regularization
            )
        case _ as unreachable:
            assert_never(unreachable)
    if width == 3:
        return sol3
    return jnp.zeros_like(r).at[..., :3].set(sol3)


def _solve_mixed_block_batch(
    G: Array,
    r: Array,
    p_cur: Array,
    law: Array,
    mask: Array,
    valid: Array,
    mu_t: Array,
    mu_comp: Array,
    adhesion: Array,
    box_lower: Array,
    box_upper: Array,
    solver: MatrixFreePGSContactSolverPlan,
    /,
) -> Array:
    """Solve one block or batch of blocks across all six declared block laws."""

    width = G.shape[-1]
    # G already includes proximal regularization ``reg * I`` (canceled via ``r = w - G p_cur``).
    local_reg = 0.0
    g00 = jnp.maximum(G[..., 0, 0], 0.0)
    safe_g00 = jnp.where(g00 > 0.0, g00, 1.0)
    normal_sol = (
        jnp.zeros_like(r).at[..., 0].set(jnp.maximum(-r[..., 0] / safe_g00, -adhesion))
    )
    coulomb_sol = _solve_coulomb_general(
        G,
        r,
        p_cur,
        mu_t,
        adhesion,
        mask,
        mu_comp,
        solver.local_solver,
        local_reg,
    )
    bilateral_sol = solve_bilateral_block_subproblem(G, r, mask, regularization=local_reg)
    box_sol = solve_box_block_subproblem(
        G, r, box_lower, box_upper, mask, regularization=local_reg
    )
    is_coulomb = law == int(ContactBlockLaw.COULOMB)
    is_bilateral = law == int(ContactBlockLaw.BILATERAL)
    is_box = law == int(ContactBlockLaw.BOX)
    sol = jnp.where(
        is_coulomb[..., None],
        coulomb_sol,
        jnp.where(
            is_bilateral[..., None],
            bilateral_sol,
            jnp.where(is_box[..., None], box_sol, normal_sol),
        ),
    )
    if width >= 4:
        is_elliptic = (law == int(ContactBlockLaw.COULOMB_TORSIONAL)) | (
            law == int(ContactBlockLaw.COULOMB_SPATIAL)
        )
        elliptic_sol = solve_elliptic_cone_block_subproblem(
            G, r, mu_comp, adhesion, mask, regularization=local_reg
        )
        sol = jnp.where(is_elliptic[..., None], elliptic_sol, sol)
    active = mask & valid[..., None]
    relaxed = p_cur + solver.relaxation * (sol - p_cur)
    return jnp.where(active, relaxed, 0.0)


def _factored_pgs_sweeper(
    factored: AbstractFactoredContactResponse,
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    resolve_G: Callable[[Array], Array],
    solve_indexed: Callable[[Array, Array, Array, Array], Array],
    solve_all: Callable[[Array, Array, Array], Array],
    maybe_project: Callable[[Array], Array],
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    /,
) -> Callable[[Array], Array]:
    count = program.contact_count
    dtype = program.free_velocity.dtype
    compliance = program.compliance
    v_law_free = program.law_free_velocity
    order = None if stage_schedule is None else stage_schedule.block_order
    pass_len = count if order is None else order.shape[0]

    def factored_pass(
        p: Array, state: PyTree[Array], G_step: Array, *, reverse: bool
    ) -> tuple[Array, PyTree[Array]]:
        def step(
            pos: Array, carry: tuple[Array, PyTree[Array]]
        ) -> tuple[Array, PyTree[Array]]:
            p_cur, st = carry
            seq_idx = (pass_len - 1 - pos) if reverse else pos
            i = seq_idx if order is None else order[seq_idx]
            w_i = (
                factored.block_velocity(st, i) + compliance[i] * p_cur[i] + v_law_free[i]
            )
            r_i = w_i - G_step[i] @ p_cur[i]
            p_new = solve_indexed(G_step[i], i, r_i, p_cur[i])
            return p_cur.at[i].set(p_new), factored.update_state(st, i, p_new - p_cur[i])

        return jax.lax.fori_loop(0, pass_len, step, (p, state))

    def sweep_colored(p: Array, state: PyTree[Array], G_step: Array) -> Array:
        if coloring is None:
            w = jnp.asarray(factored.mv(p), dtype=dtype) + compliance * p + v_law_free
            r = w - contract("bij,bj->bi", G_step, p)
            return solve_all(G_step, r, p)
        p_cur, st = p, state
        for c in range(coloring.color_count):
            start, stop = coloring.color_offsets[c], coloring.color_offsets[c + 1]
            if start == stop:
                continue
            idx = coloring.block_order[start:stop]
            w_b = (
                factored.batch_velocities(st, idx)
                + compliance[idx] * p_cur[idx]
                + v_law_free[idx]
            )
            r_b = w_b - contract("bij,bj->bi", G_step[idx], p_cur[idx])
            p_new = solve_indexed(G_step[idx], idx, r_b, p_cur[idx])
            dp = p_new - p_cur[idx]
            p_cur = p_cur.at[idx].set(p_new)
            st = factored.update_state_batch(st, idx, dp)
        return p_cur

    def sweep(p: Array) -> Array:
        G_step = resolve_G(p)
        state = factored.initial_state(p)
        match solver.sweep_order:
            case "gauss-seidel":
                p_next, _ = factored_pass(p, state, G_step, reverse=False)
            case "symmetric-gauss-seidel":
                p_mid, st_mid = factored_pass(p, state, G_step, reverse=False)
                p_next, _ = factored_pass(p_mid, st_mid, G_step, reverse=True)
            case "colored":
                p_next = sweep_colored(p, state, G_step)
            case _ as unreachable:
                assert_never(unreachable)
        return maybe_project(p_next)

    return sweep


def _dense_pgs_sweeper(
    dense: DenseLinearOperator,
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    resolve_G: Callable[[Array], Array],
    solve_indexed: Callable[[Array, Array, Array, Array], Array],
    solve_all: Callable[[Array, Array, Array], Array],
    maybe_project: Callable[[Array], Array],
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    /,
) -> Callable[[Array], Array]:
    count = program.contact_count
    width = program.local_dimension
    dtype = program.free_velocity.dtype
    compliance = program.compliance
    v_law_free = program.law_free_velocity
    W_rows = jnp.asarray(dense.matrix, dtype=dtype).reshape((count, width, count * width))
    order = None if stage_schedule is None else stage_schedule.block_order
    pass_len = count if order is None else order.shape[0]

    def dense_pass(p: Array, G_step: Array, *, reverse: bool) -> Array:
        def step(pos: Array, p_cur: Array) -> Array:
            seq_idx = (pass_len - 1 - pos) if reverse else pos
            i = seq_idx if order is None else order[seq_idx]
            w_i = (
                W_rows[i] @ p_cur.reshape((-1,))
                + compliance[i] * p_cur[i]
                + v_law_free[i]
            )
            r_i = w_i - G_step[i] @ p_cur[i]
            return p_cur.at[i].set(solve_indexed(G_step[i], i, r_i, p_cur[i]))

        return jax.lax.fori_loop(0, pass_len, step, p)

    def sweep_colored(p: Array, G_step: Array) -> Array:
        if coloring is None:
            w = jnp.asarray(dense.mv(p), dtype=dtype) + compliance * p + v_law_free
            r = w - contract("bij,bj->bi", G_step, p)
            return solve_all(G_step, r, p)
        p_cur = p
        for c in range(coloring.color_count):
            start, stop = coloring.color_offsets[c], coloring.color_offsets[c + 1]
            if start == stop:
                continue
            idx = coloring.block_order[start:stop]
            w_b = (
                contract("bwd,d->bw", W_rows[idx], p_cur.reshape((-1,)))
                + compliance[idx] * p_cur[idx]
                + v_law_free[idx]
            )
            r_b = w_b - contract("bij,bj->bi", G_step[idx], p_cur[idx])
            p_cur = p_cur.at[idx].set(solve_indexed(G_step[idx], idx, r_b, p_cur[idx]))
        return p_cur

    def sweep(p: Array) -> Array:
        G_step = resolve_G(p)
        match solver.sweep_order:
            case "gauss-seidel":
                p_next = dense_pass(p, G_step, reverse=False)
            case "symmetric-gauss-seidel":
                p_next = dense_pass(
                    dense_pass(p, G_step, reverse=False), G_step, reverse=True
                )
            case "colored":
                p_next = sweep_colored(p, G_step)
            case _ as unreachable:
                assert_never(unreachable)
        return maybe_project(p_next)

    return sweep


def _general_pgs_sweeper(
    response: AbstractLinearOperator,
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    resolve_G: Callable[[Array], Array],
    solve_indexed: Callable[[Array, Array, Array, Array], Array],
    solve_all: Callable[[Array, Array, Array], Array],
    maybe_project: Callable[[Array], Array],
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    /,
) -> Callable[[Array], Array]:
    count = program.contact_count
    dtype = program.free_velocity.dtype
    compliance = program.compliance
    v_law_free = program.law_free_velocity
    order = None if stage_schedule is None else stage_schedule.block_order
    pass_len = count if order is None else order.shape[0]

    def general_pass(p: Array, G_step: Array, *, reverse: bool) -> Array:
        def step(pos: Array, p_cur: Array) -> Array:
            seq_idx = (pass_len - 1 - pos) if reverse else pos
            i = seq_idx if order is None else order[seq_idx]
            w_i = (
                jnp.asarray(response.mv(p_cur), dtype=dtype)[i]
                + compliance[i] * p_cur[i]
                + v_law_free[i]
            )
            r_i = w_i - G_step[i] @ p_cur[i]
            return p_cur.at[i].set(solve_indexed(G_step[i], i, r_i, p_cur[i]))

        return jax.lax.fori_loop(0, pass_len, step, p)

    def sweep_colored(p: Array, G_step: Array) -> Array:
        if coloring is None:
            w = jnp.asarray(response.mv(p), dtype=dtype) + compliance * p + v_law_free
            r = w - contract("bij,bj->bi", G_step, p)
            return solve_all(G_step, r, p)
        p_cur = p
        for c in range(coloring.color_count):
            start, stop = coloring.color_offsets[c], coloring.color_offsets[c + 1]
            if start == stop:
                continue
            idx = coloring.block_order[start:stop]
            w_all = jnp.asarray(response.mv(p_cur), dtype=dtype)
            w_b = w_all[idx] + compliance[idx] * p_cur[idx] + v_law_free[idx]
            r_b = w_b - contract("bij,bj->bi", G_step[idx], p_cur[idx])
            p_cur = p_cur.at[idx].set(solve_indexed(G_step[idx], idx, r_b, p_cur[idx]))
        return p_cur

    def sweep(p: Array) -> Array:
        G_step = resolve_G(p)
        match solver.sweep_order:
            case "gauss-seidel":
                p_next = general_pass(p, G_step, reverse=False)
            case "symmetric-gauss-seidel":
                p_next = general_pass(
                    general_pass(p, G_step, reverse=False), G_step, reverse=True
                )
            case "colored":
                p_next = sweep_colored(p, G_step)
            case _ as unreachable:
                assert_never(unreachable)
        return maybe_project(p_next)

    return sweep


def _build_pgs_sweeper(
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    diag_W: Array,
    G_blocks: Array,
    friction_t: Array,
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    dynamic_slab_pairs: tuple[Array, Array] | None,
    body_count: int | None,
    /,
) -> Callable[[Array], Array]:
    """Build one PGS sweep ``p -> p_next`` specialized to operator and sweep order."""

    dtype = program.free_velocity.dtype
    width = program.local_dimension
    law = program.layout.law
    mask = program.layout.component_mask
    valid = program.valid
    adhesion = program.adhesion
    box_lower = program.box_lower
    box_upper = program.box_upper
    v_law_free = program.law_free_velocity
    mu_comp = _elliptic_friction_diagonal(
        width,
        law,
        friction_t,
        program.torsional_friction,
        program.rolling_friction,
    )
    length = program.certificate.characteristic_length.astype(dtype)[
        program.layout.unit_family
    ]
    response = program.response
    reg = jnp.asarray(solver.regularization, dtype=dtype)
    eye = jnp.eye(width, dtype=dtype)[None, :, :]
    comp_diag = program.compliance[:, :, None] * eye
    G_reg_static = G_blocks + reg * eye
    slab_policy = solver.active_slab_policy
    use_dynamic_slabs = (
        slab_policy is not None
        and slab_policy.enable_dynamic_mass_splitting
        and dynamic_slab_pairs is not None
    )
    is_noncontact = (law == int(ContactBlockLaw.BILATERAL)) | (
        law == int(ContactBlockLaw.BOX)
    )

    def resolve_G(p_cur: Array) -> Array:
        if not use_dynamic_slabs or dynamic_slab_pairs is None or slab_policy is None:
            return G_reg_static
        left_b, right_b = dynamic_slab_pairs
        active_slabs = valid & (
            (p_cur[:, 0] > 0.0) | (v_law_free[:, 0] <= 0.0) | is_noncontact
        )
        ref = compute_active_slab_scales(
            left_b,
            right_b,
            active_slabs,
            max_slabs=slab_policy.max_slabs,
            body_count=body_count,
            dtype=dtype,
        )
        return ref[:, None, None] * diag_W + comp_diag + reg * eye

    def solve_indexed(G_sel: Array, idx: Array, r: Array, p_cur: Array) -> Array:
        return _solve_mixed_block_batch(
            G_sel,
            r,
            p_cur,
            law[idx],
            mask[idx],
            valid[idx],
            friction_t[idx],
            mu_comp[idx],
            adhesion[idx],
            box_lower[idx],
            box_upper[idx],
            solver,
        )

    def solve_all(G_step: Array, r: Array, p_cur: Array) -> Array:
        return _solve_mixed_block_batch(
            G_step,
            r,
            p_cur,
            law,
            mask,
            valid,
            friction_t,
            mu_comp,
            adhesion,
            box_lower,
            box_upper,
            solver,
        )

    def maybe_project(impulse: Array) -> Array:
        if solver.relaxation <= 1.0:
            return impulse
        return project_contact_blocks(
            impulse,
            friction_t,
            program.layout,
            valid,
            adhesion=adhesion,
            box_lower=box_lower,
            box_upper=box_upper,
            torsional_friction=program.torsional_friction,
            rolling_friction=program.rolling_friction,
            characteristic_length=length,
        )

    if response.properties.block_diagonal:

        def block_diag_sweep(p: Array) -> Array:
            G_step = resolve_G(p)
            w = (
                jnp.asarray(response.mv(p), dtype=dtype)
                + program.compliance * p
                + v_law_free
            )
            r = w - contract("bij,bj->bi", G_step, p)
            return maybe_project(solve_all(G_step, r, p))

        return block_diag_sweep
    if isinstance(response, AbstractFactoredContactResponse):
        return _factored_pgs_sweeper(
            response,
            program,
            solver,
            resolve_G,
            solve_indexed,
            solve_all,
            maybe_project,
            coloring,
            stage_schedule,
        )
    if isinstance(response, DenseLinearOperator):
        return _dense_pgs_sweeper(
            response,
            program,
            solver,
            resolve_G,
            solve_indexed,
            solve_all,
            maybe_project,
            coloring,
            stage_schedule,
        )
    return _general_pgs_sweeper(
        response,
        program,
        solver,
        resolve_G,
        solve_indexed,
        solve_all,
        maybe_project,
        coloring,
        stage_schedule,
    )


def _run_pgs_stage(
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    diag_W: Array,
    G_blocks: Array,
    friction_t: Array,
    initial: Array,
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    dynamic_slab_pairs: tuple[Array, Array] | None,
    body_count: int | None,
    *,
    require_certificate: bool,
) -> tuple[Array, Array, Array, Array]:
    """Run one PGS stage with fixed tangential friction ``friction_t``."""

    dtype = program.free_velocity.dtype
    scale = component_scales(program)
    length = program.certificate.characteristic_length.astype(dtype)[
        program.layout.unit_family
    ]
    scaled_adhesion = program.adhesion / scale[:, 0]
    scaled_box_lower = program.box_lower / scale
    scaled_box_upper = program.box_upper / scale
    scaled_torsional = program.torsional_friction / length
    scaled_rolling = program.rolling_friction / length
    tolerance = jnp.asarray(solver.tolerance, dtype=dtype)
    sweep = _build_pgs_sweeper(
        program,
        solver,
        diag_W,
        G_blocks,
        friction_t,
        coloring,
        stage_schedule,
        dynamic_slab_pairs,
        body_count,
    )
    zero_int = jnp.asarray(0, dtype=jnp.int32)
    false = jnp.asarray(False)

    def scaled_residual(p: Array, response_p: Array) -> Array:
        w = (
            (response_p + program.free_velocity + program.compliance * p)
            .at[:, 0]
            .add(program.normal_bias)
        )
        x = p / scale
        proj = project_contact_blocks(
            x - scale * w,
            friction_t,
            program.layout,
            program.valid,
            adhesion=scaled_adhesion,
            box_lower=scaled_box_lower,
            box_upper=scaled_box_upper,
            torsional_friction=scaled_torsional,
            rolling_friction=scaled_rolling,
        )
        diff = x - proj
        return jnp.sqrt(jnp.sum(diff * diff))

    def check_done(p: Array) -> tuple[Array, Array]:
        response_p = program.response_action(p)
        res = scaled_residual(p, response_p)
        within = res <= tolerance
        if not require_certificate:
            return within, res

        def cert_check(_: None) -> Array:
            cert = _certify(program, p, response_p)
            unrecoverable = ~(
                cert.numeric_inputs_valid & cert.material_law_complete & cert.finite
            )
            return cert.successful | unrecoverable

        def skip_check(_: None) -> Array:
            return false

        return jax.lax.cond(within, cert_check, skip_check, None), res

    type _State = tuple[Array, Array, Array, Array]

    def cond(state: _State) -> Array:
        index, _, converged, _ = state
        return (index < solver.maximum_iterations) & (~converged)

    def body(state: _State) -> _State:
        index, p, _, _ = state
        p_next = sweep(p)
        done, res = check_done(p_next)
        return index + 1, p_next, done, res

    done0, res0 = check_done(initial)
    iterations, p_final, converged, residual = jax.lax.while_loop(
        cond,
        body,
        (zero_int, initial, done0, res0),
    )
    return p_final, converged, iterations, residual


def _validate_pgs_solve_inputs(
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan | None,
    initial_impulse: ConvertibleToArray | None,
    coloring: ContactColoringPlan | None,
    stage_schedule: PGSStageSchedule | None,
    /,
) -> tuple[MatrixFreePGSContactSolverPlan, Array]:
    """Validate outer inputs and build the masked initial impulse for block-PGS."""

    if not isinstance(program, ContactConeProgram):
        raise TypeError("program must be ContactConeProgram.")
    solver_ = MatrixFreePGSContactSolverPlan() if solver is None else solver
    if not isinstance(solver_, MatrixFreePGSContactSolverPlan):
        raise TypeError("solver must be MatrixFreePGSContactSolverPlan or None.")
    shape = program.free_velocity.shape
    dtype = program.free_velocity.dtype
    count = shape[0]
    if coloring is not None:
        if not isinstance(coloring, ContactColoringPlan):
            raise TypeError("coloring must be ContactColoringPlan or None.")
        if coloring.block_order.shape != (count,):
            raise ValueError("coloring block_order length must match block count.")
    if stage_schedule is not None:
        if not isinstance(stage_schedule, PGSStageSchedule):
            raise TypeError("stage_schedule must be PGSStageSchedule or None.")
        if stage_schedule.block_count != count:
            raise ValueError("stage_schedule block_count must match program block count.")
    initial = (
        jnp.zeros(shape, dtype=dtype)
        if initial_impulse is None
        else jnp.asarray(initial_impulse, dtype=dtype)
    )
    if initial.shape != shape:
        raise ValueError("initial_impulse has invalid shape.")
    masked_initial = jnp.where(
        program.layout.component_mask & program.valid[:, None], initial, 0.0
    )
    return solver_, masked_initial


def _prepare_pgs_diagonal_and_slabs(
    program: ContactConeProgram,
    solver: MatrixFreePGSContactSolverPlan,
    diagonal_blocks: ConvertibleToArray | None,
    slab_scale: ConvertibleToArray | None,
    block_body_pairs: tuple[ConvertibleToArray, ConvertibleToArray] | None,
    body_count: int | None,
    /,
) -> tuple[Array, Array, tuple[Array, Array] | None, int | None]:
    """Extract local Delassus diagonal blocks and resolve active-slab settings."""

    count, width = program.free_velocity.shape
    dtype = program.free_velocity.dtype
    diag_W = _extract_diagonal_blocks(
        program.response, count, width, dtype, diagonal_blocks=diagonal_blocks
    )
    dynamic_pairs: tuple[Array, Array] | None = None
    resolved_body_count = body_count
    if block_body_pairs is not None:
        raw_left, raw_right = block_body_pairs
        left_b = jnp.asarray(raw_left, dtype=jnp.int32)
        right_b = jnp.asarray(raw_right, dtype=jnp.int32)
        if left_b.shape != (count,) or right_b.shape != (count,):
            raise ValueError("block_body_pairs arrays must have shape (blocks,).")
        dynamic_pairs = (left_b, right_b)
        if (
            solver.active_slab_policy is not None
            and solver.active_slab_policy.enable_dynamic_mass_splitting
        ):
            resolved_body_count = _resolve_active_slab_body_count(
                raw_left, raw_right, body_count
            )
    if slab_scale is not None:
        scale_arr = jnp.maximum(
            jnp.asarray(slab_scale, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
        )
        if scale_arr.shape != (count,):
            raise ValueError("slab_scale must have shape (blocks,).")
        if solver.active_slab_policy is not None:
            scale_arr = jnp.minimum(
                scale_arr,
                jnp.asarray(float(solver.active_slab_policy.max_slabs), dtype=dtype),
            )
        diag_W_eff = scale_arr[:, None, None] * diag_W
    else:
        diag_W_eff = diag_W
    G_blocks = (
        diag_W_eff
        + program.compliance[:, :, None] * jnp.eye(width, dtype=dtype)[None, :, :]
    )
    return diag_W, G_blocks, dynamic_pairs, resolved_body_count


def solve_contact_pgs(
    program: ContactConeProgram,
    /,
    *,
    solver: MatrixFreePGSContactSolverPlan | None = None,
    initial_impulse: ConvertibleToArray | None = None,
    coloring: ContactColoringPlan | None = None,
    diagonal_blocks: ConvertibleToArray | None = None,
    stage_schedule: PGSStageSchedule | None = None,
    slab_scale: ConvertibleToArray | None = None,
    block_body_pairs: tuple[ConvertibleToArray, ConvertibleToArray] | None = None,
    body_count: int | None = None,
) -> ContactConeResult:
    """Solve a contact/constraint cone program with matrix-free block-PGS.

    Supports Gauss-Seidel, symmetric Gauss-Seidel, staged grasping schedules,
    Tonge active-slab dynamic mass splitting, and graph-colored parallel sweeps
    over factored, dense, block-diagonal, or general linear response operators,
    including two-stage static/dynamic friction.
    """

    solver_, initial = _validate_pgs_solve_inputs(
        program, solver, initial_impulse, coloring, stage_schedule
    )
    dtype = program.free_velocity.dtype
    count = program.free_velocity.shape[0]
    if count == 0:
        return build_contact_cone_result(
            program,
            solver_,
            initial,
            converged=jnp.asarray(True),
            iterations=jnp.asarray(0, dtype=jnp.int32),
            fixed_point_residual=jnp.asarray(0.0, dtype=dtype),
            iteration_tolerance=jnp.asarray(solver_.tolerance, dtype=dtype),
            step_size=jnp.asarray(solver_.relaxation, dtype=dtype),
            step_reductions=jnp.asarray(0, dtype=jnp.int32),
            step_budget_exhausted=jnp.asarray(False),
        )
    diag_W, G_blocks, dynamic_pairs, resolved_body_count = (
        _prepare_pgs_diagonal_and_slabs(
            program,
            solver_,
            diagonal_blocks,
            slab_scale,
            block_body_pairs,
            body_count,
        )
    )
    law = program.layout.law
    is_frictional = (
        (law == int(ContactBlockLaw.COULOMB))
        | (law == int(ContactBlockLaw.COULOMB_TORSIONAL))
        | (law == int(ContactBlockLaw.COULOMB_SPATIAL))
    )
    has_two_stage = jnp.any(
        (program.static_friction > program.dynamic_friction)
        & program.valid
        & is_frictional
    )

    def run_static(_unused: None) -> tuple[Array, Array, Array]:
        p_static, _, iters_static, _ = _run_pgs_stage(
            program,
            solver_,
            diag_W,
            G_blocks,
            program.static_friction,
            initial,
            coloring,
            stage_schedule,
            dynamic_pairs,
            resolved_body_count,
            require_certificate=False,
        )
        cert = _certify(program, p_static, program.response_action(p_static))
        sticking = (cert.law_slip_speed <= cert.slip_speed_tolerance) & (
            cert.cone_defect <= cert.impulse_tolerance
        )
        selected = jnp.where(sticking, program.static_friction, program.dynamic_friction)
        return p_static, selected, iters_static

    def skip_static(_: None) -> tuple[Array, Array, Array]:
        return (
            initial,
            program.dynamic_friction,
            jnp.asarray(0, dtype=jnp.int32),
        )

    stage2_start, selected_friction, static_iterations = jax.lax.cond(
        has_two_stage, run_static, skip_static, None
    )
    candidate, converged, iterations, residual = _run_pgs_stage(
        program,
        solver_,
        diag_W,
        G_blocks,
        selected_friction,
        stage2_start,
        coloring,
        stage_schedule,
        dynamic_pairs,
        resolved_body_count,
        require_certificate=True,
    )
    return build_contact_cone_result(
        program,
        solver_,
        candidate,
        converged=converged,
        iterations=static_iterations + iterations,
        fixed_point_residual=residual,
        iteration_tolerance=jnp.asarray(solver_.tolerance, dtype=dtype),
        step_size=jnp.asarray(solver_.relaxation, dtype=dtype),
        step_reductions=jnp.asarray(0, dtype=jnp.int32),
        step_budget_exhausted=jnp.asarray(False),
    )


@final
class MassWhitenedContactResponse(AbstractFactoredContactResponse):
    """Factored ``O(row_nnz)`` contact response ``W = Z Zᵀ = J M̃⁻¹ Jᵀ``."""

    rows: MassWhitenedRows

    def __init__(
        self,
        rows: MassWhitenedRows,
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        if not isinstance(rows, MassWhitenedRows):
            raise TypeError("rows must be MassWhitenedRows.")
        space = ArraySpace(
            (rows.contact_count, rows.width),
            dtype=rows.z_values.dtype,
        )
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "mass-whitened-contact-response",
                    "contacts": rows.contact_count,
                    "width": rows.width,
                    "dof_count": rows.dof_count,
                    "max_row_nnz": rows.max_row_nnz,
                    "dtype": np.dtype(rows.z_values.dtype).str,
                }
            )
            if operator_id is None
            else str(operator_id)
        )
        if not identifier:
            raise ValueError("operator_id must be nonempty.")
        self.rows = rows
        self.source = DualSpace(space)
        self.target = space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = identifier

    def _active_z(self, /) -> tuple[Array, Array]:
        rows = self.rows
        dtype = rows.z_values.dtype
        safe_dofs = jnp.clip(rows.z_dofs, 0, max(rows.dof_count - 1, 0))
        active = rows.z_mask & rows.valid[:, None]
        z_eff = jnp.where(
            active[:, None, :], rows.z_values, jnp.asarray(0.0, dtype=dtype)
        )
        return safe_dofs, z_eff

    def diagonal_blocks(self, /) -> Array:
        return self.rows.diagonal_blocks

    def initial_state(self, impulse: Array, /) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        y0 = jnp.zeros((rows.dof_count,), dtype=dtype)
        if rows.contact_count == 0 or rows.dof_count == 0 or rows.max_row_nnz == 0:
            return y0
        p = jnp.where(
            rows.valid[:, None],
            jnp.asarray(impulse, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
        )
        safe_dofs, z_eff = self._active_z()
        contrib = contract("mwk,mw->mk", z_eff, p)
        return y0.at[safe_dofs.reshape((-1,))].add(contrib.reshape((-1,)))

    def block_velocity(self, state: Array, block_index: Array, /) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        if rows.dof_count == 0 or rows.max_row_nnz == 0:
            return jnp.zeros((rows.width,), dtype=dtype)
        safe_dofs_i = jnp.clip(rows.z_dofs[block_index], 0, rows.dof_count - 1)
        active_i = rows.z_mask[block_index] & rows.valid[block_index]
        z_i = jnp.where(
            active_i[None, :],
            rows.z_values[block_index],
            jnp.asarray(0.0, dtype=dtype),
        )
        return contract("wk,k->w", z_i, state[safe_dofs_i])

    def update_state(
        self,
        state: Array,
        block_index: Array,
        impulse_delta: Array,
        /,
    ) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        if rows.dof_count == 0 or rows.max_row_nnz == 0:
            return state
        safe_dofs_i = jnp.clip(rows.z_dofs[block_index], 0, rows.dof_count - 1)
        active_i = rows.z_mask[block_index] & rows.valid[block_index]
        z_i = jnp.where(
            active_i[None, :],
            rows.z_values[block_index],
            jnp.asarray(0.0, dtype=dtype),
        )
        delta_y = contract("wk,w->k", z_i, jnp.asarray(impulse_delta, dtype=dtype))
        return state.at[safe_dofs_i].add(delta_y)

    def batch_velocities(self, state: Array, block_indices: Array, /) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        if rows.dof_count == 0 or rows.max_row_nnz == 0:
            return jnp.zeros((block_indices.shape[0], rows.width), dtype=dtype)
        safe_dofs_b = jnp.clip(rows.z_dofs[block_indices], 0, rows.dof_count - 1)
        active_b = rows.z_mask[block_indices] & rows.valid[block_indices, None]
        z_b = jnp.where(
            active_b[:, None, :],
            rows.z_values[block_indices],
            jnp.asarray(0.0, dtype=dtype),
        )
        return contract("bwk,bk->bw", z_b, state[safe_dofs_b])

    def update_state_batch(
        self,
        state: Array,
        block_indices: Array,
        impulse_deltas: Array,
        /,
    ) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        if rows.dof_count == 0 or rows.max_row_nnz == 0:
            return state
        safe_dofs_b = jnp.clip(rows.z_dofs[block_indices], 0, rows.dof_count - 1)
        active_b = rows.z_mask[block_indices] & rows.valid[block_indices, None]
        z_b = jnp.where(
            active_b[:, None, :],
            rows.z_values[block_indices],
            jnp.asarray(0.0, dtype=dtype),
        )
        contrib = contract("bwk,bw->bk", z_b, jnp.asarray(impulse_deltas, dtype=dtype))
        return state.at[safe_dofs_b.reshape((-1,))].add(contrib.reshape((-1,)))

    def _apply_zz_t(self, impulse: Array, /) -> Array:
        rows = self.rows
        dtype = rows.z_values.dtype
        if rows.contact_count == 0 or rows.dof_count == 0 or rows.max_row_nnz == 0:
            return jnp.zeros((rows.contact_count, rows.width), dtype=dtype)
        y = self.initial_state(impulse)
        safe_dofs, z_eff = self._active_z()
        return contract("mwk,mk->mw", z_eff, y[safe_dofs])

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(self._apply_zz_t(value))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(self._apply_zz_t(value))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Mass-whitened contact response does not materialize a dense matrix."
        )


@final
class ConstrainedMassWhitenedContactResponse(AbstractFactoredContactResponse):
    """Factored ``O(row_nnz + bilateral_rows)`` Schur-complement contact response.

    Wraps :class:`ConstrainedMassWhitenedRows` so closed-loop and bilateral-mimic
    coupled contact solves evaluate ``W_eff = Z Zᵀ - U S⁻¹ Uᵀ`` incrementally
    without ever falling back to O(M²) Delassus probing.
    """

    constrained: ConstrainedMassWhitenedRows

    def __init__(
        self,
        constrained: ConstrainedMassWhitenedRows,
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        if not isinstance(constrained, ConstrainedMassWhitenedRows):
            raise TypeError("constrained must be ConstrainedMassWhitenedRows.")
        rows = constrained.rows
        space = ArraySpace(
            (rows.contact_count, rows.width),
            dtype=rows.z_values.dtype,
        )
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "constrained-mass-whitened-contact-response",
                    "contacts": rows.contact_count,
                    "width": rows.width,
                    "dof_count": rows.dof_count,
                    "max_row_nnz": rows.max_row_nnz,
                    "bilateral_rows": constrained.schur_coupling.shape[2],
                    "dtype": np.dtype(rows.z_values.dtype).str,
                }
            )
            if operator_id is None
            else str(operator_id)
        )
        if not identifier:
            raise ValueError("operator_id must be nonempty.")
        self.constrained = constrained
        self.source = DualSpace(space)
        self.target = space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = identifier

    def diagonal_blocks(self, /) -> Array:
        return self.constrained.diagonal_blocks

    def initial_state(self, impulse: Array, /) -> tuple[Array, Array]:
        return self.constrained.initial_state(impulse)

    def block_velocity(self, state: PyTree[Array], block_index: Array, /) -> Array:
        y, s_bilateral = state
        return self.constrained.block_velocity((y, s_bilateral), block_index)

    def update_state(
        self,
        state: PyTree[Array],
        block_index: Array,
        impulse_delta: Array,
        /,
    ) -> tuple[Array, Array]:
        y, s_bilateral = state
        return self.constrained.update_state((y, s_bilateral), block_index, impulse_delta)

    def batch_velocities(self, state: PyTree[Array], block_indices: Array, /) -> Array:
        y, s_bilateral = state
        return self.constrained.batch_velocities((y, s_bilateral), block_indices)

    def update_state_batch(
        self,
        state: PyTree[Array],
        block_indices: Array,
        impulse_deltas: Array,
        /,
    ) -> tuple[Array, Array]:
        y, s_bilateral = state
        return self.constrained.update_state_batch(
            (y, s_bilateral), block_indices, impulse_deltas
        )

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(self.constrained.apply_response(value))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(self.constrained.apply_response(value))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Constrained mass-whitened contact response does not materialize a dense matrix."
        )


__all__ = [
    "AbstractFactoredContactResponse",
    "ConstrainedMassWhitenedContactResponse",
    "ContactColoringPlan",
    "MassWhitenedContactResponse",
    "MatrixFreePGSContactSolverPlan",
    "PGSLocalSolverKind",
    "PGSStageSchedule",
    "PGSSweepOrder",
    "TongeActiveSlabPolicy",
    "compute_active_slab_scales",
    "solve_bilateral_block_subproblem",
    "solve_box_block_subproblem",
    "solve_contact_pgs",
    "solve_coulomb_2d_disk_subproblem",
    "solve_coulomb_3d_block_subproblem",
    "solve_elliptic_cone_block_subproblem",
]
