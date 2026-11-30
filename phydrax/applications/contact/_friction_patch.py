#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Opt-in pooled-normal coplanar friction-patch reduction on device.

Coplanar contacts sharing one canonical body pair and aligned unit normals are
grouped into fixed-capacity friction patches without host synchronization.
Elongated patches reduce to two tangential friction anchors placed at the
principal axial extremes with lever-rule normal weights and support-edge
transverse/normal averaging, preserving both total normal load and the
three-dimensional center of pressure while resisting torsion through the anchor
lever arm.  Point or isotropic patches reduce to one anchor at the weighted
centroid together with an optional torsional radius budget.  Internal
two-dimensional tangent covariance and analytic eigendecomposition run in
``float64`` for narrow-patch stability.  Overflow fails closed.
"""

from __future__ import annotations

import math
from typing import final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._distance import contact_tangent_basis
from ...typing import checked, ConvertibleToArray


_F64 = jnp.float64


def _validate_real_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float.")
    return float(value)


@final
class ContactFrictionPatchPolicy(StrictModule, NonTrainableState):
    """Clustering, degeneracy, and capacity policy for coplanar friction patches."""

    normal_cosine_threshold: float = eqx.field(static=True)
    coplanarity_tolerance_m: float = eqx.field(static=True)
    span_degeneracy_tolerance_m: float = eqx.field(static=True)
    max_patches: int = eqx.field(static=True)
    enable_torsional_budget: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        normal_cosine_threshold: float = 0.995,
        coplanarity_tolerance_m: float = 1.0e-3,
        span_degeneracy_tolerance_m: float = 1.0e-5,
        max_patches: int = 64,
        enable_torsional_budget: bool = True,
        policy_id: str | None = None,
    ) -> None:
        cosine = _validate_real_float(normal_cosine_threshold, "normal_cosine_threshold")
        if not (math.isfinite(cosine) and 0.0 < cosine <= 1.0):
            raise ValueError("normal_cosine_threshold must lie in (0, 1].")
        coplanarity = _validate_real_float(
            coplanarity_tolerance_m, "coplanarity_tolerance_m"
        )
        if not (math.isfinite(coplanarity) and coplanarity >= 0.0):
            raise ValueError("coplanarity_tolerance_m must be finite and nonnegative.")
        span_tol = _validate_real_float(
            span_degeneracy_tolerance_m, "span_degeneracy_tolerance_m"
        )
        if not (math.isfinite(span_tol) and span_tol > 0.0):
            raise ValueError("span_degeneracy_tolerance_m must be finite and positive.")
        if isinstance(max_patches, bool) or not isinstance(max_patches, int):
            raise TypeError("max_patches must be an integer.")
        if max_patches < 1:
            raise ValueError("max_patches must be at least 1.")
        if not isinstance(enable_torsional_budget, bool):
            raise TypeError("enable_torsional_budget must be a bool.")
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "contact-friction-patch-policy",
                    "normal_cosine_threshold": float(cosine).hex(),
                    "coplanarity_tolerance_m": float(coplanarity).hex(),
                    "span_degeneracy_tolerance_m": float(span_tol).hex(),
                    "max_patches": max_patches,
                    "enable_torsional_budget": enable_torsional_budget,
                }
            )
            if policy_id is None
            else str(policy_id)
        )
        if not identifier:
            raise ValueError("policy_id must be nonempty.")
        self.normal_cosine_threshold = cosine
        self.coplanarity_tolerance_m = coplanarity
        self.span_degeneracy_tolerance_m = span_tol
        self.max_patches = max_patches
        self.enable_torsional_budget = enable_torsional_budget
        self.policy_id = identifier


@final
class ContactFrictionPatchResult(StrictModule):
    """Fixed-capacity pooled-normal friction-patch representation and evidence."""

    patch_valid: Array
    patch_body_pairs: Array
    patch_normal: Array
    patch_centroid: Array
    anchor_positions: Array
    anchor_valid: Array
    anchor_normal_weights: Array
    patch_span: Array
    torsional_radius: Array
    contact_to_patch: Array
    patch_margin: Array
    overflow: Array
    finite: Array
    successful: Array
    policy_id: str = eqx.field(static=True)


class _ClusterCarry(NamedTuple):
    patch_count: Array
    patch_valid: Array
    patch_pairs: Array
    w_normal_sum: Array
    w_pos_sum: Array
    weight_sum: Array
    u_normal_sum: Array
    u_pos_sum: Array
    member_count: Array
    contact_to_patch: Array
    overflow: Array


def _canonical_pairs(body_pairs: Array, /) -> Array:
    left = jnp.minimum(body_pairs[:, 0], body_pairs[:, 1])
    right = jnp.maximum(body_pairs[:, 0], body_pairs[:, 1])
    return jnp.stack((left, right), axis=-1)


def _empty_result(
    policy: ContactFrictionPatchPolicy,
    contact_count: int,
    dtype: DTypeLike,
    /,
    *,
    overflow: Array,
    finite: Array,
) -> ContactFrictionPatchResult:
    p = policy.max_patches
    zero = jnp.asarray(0.0, dtype=dtype)
    return ContactFrictionPatchResult(
        patch_valid=jnp.zeros((p,), dtype=jnp.bool_),
        patch_body_pairs=jnp.full((p, 2), -1, dtype=jnp.int32),
        patch_normal=jnp.zeros((p, 3), dtype=dtype),
        patch_centroid=jnp.zeros((p, 3), dtype=dtype),
        anchor_positions=jnp.zeros((p, 2, 3), dtype=dtype),
        anchor_valid=jnp.zeros((p, 2), dtype=jnp.bool_),
        anchor_normal_weights=jnp.zeros((p, 2), dtype=dtype),
        patch_span=jnp.zeros((p, 2), dtype=dtype),
        torsional_radius=jnp.zeros((p,), dtype=dtype),
        contact_to_patch=jnp.full((contact_count,), -1, dtype=jnp.int32),
        patch_margin=zero,
        overflow=overflow,
        finite=finite,
        successful=finite & ~overflow,
        policy_id=policy.policy_id,
    )


class _ClusterContext(NamedTuple):
    order: Array
    canon_pairs: Array
    positions: Array
    unit_normals: Array
    weights: Array
    valid: Array
    cos_thresh: Array
    coplanarity_tol: Array
    max_patches: int


def _cluster_step(
    step_idx: Array, carry: _ClusterCarry, ctx: _ClusterContext, /
) -> _ClusterCarry:
    zero_f = jnp.asarray(0.0, dtype=_F64)
    one_f = jnp.asarray(1.0, dtype=_F64)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    max_p_i = jnp.asarray(ctx.max_patches, dtype=jnp.int32)
    last_p_i = jnp.asarray(ctx.max_patches - 1, dtype=jnp.int32)
    neg_sentinel = jnp.asarray(-1.0e30, dtype=_F64)

    orig = ctx.order[step_idx]
    is_valid = ctx.valid[orig]
    pair = ctx.canon_pairs[orig]
    pos = ctx.positions[orig]
    nrm = ctx.unit_normals[orig]
    w_val = ctx.weights[orig]

    has_w = carry.weight_sum > zero_f
    u_denom = jnp.maximum(carry.member_count.astype(_F64), one_f)
    w_denom = jnp.where(has_w, carry.weight_sum, one_f)
    p_centroid = jnp.where(
        has_w[:, None],
        carry.w_pos_sum / w_denom[:, None],
        carry.u_pos_sum / u_denom[:, None],
    )
    raw_n = jnp.where(has_w[:, None], carry.w_normal_sum, carry.u_normal_sum)
    n_sq = jnp.sum(raw_n * raw_n, axis=-1)
    n_ok = carry.patch_valid & (n_sq > zero_f)
    n_norm = jnp.sqrt(jnp.where(n_ok, n_sq, one_f))
    p_normal = jnp.where(n_ok[:, None], raw_n / n_norm[:, None], zero_f)

    pair_match = (carry.patch_pairs[:, 0] == pair[0]) & (
        carry.patch_pairs[:, 1] == pair[1]
    )
    cos_sim = jnp.sum(p_normal * nrm[None, :], axis=-1)
    plane_dist = jnp.abs(jnp.sum((pos[None, :] - p_centroid) * p_normal, axis=-1))
    matches = (
        carry.patch_valid
        & pair_match
        & (cos_sim >= ctx.cos_thresh)
        & (plane_dist <= ctx.coplanarity_tol)
    )
    has_match = jnp.any(matches)
    best_match = jnp.argmax(
        jnp.where(matches, cos_sim - plane_dist, neg_sentinel)
    ).astype(jnp.int32)

    need_new = is_valid & ~has_match
    new_overflow = carry.overflow | (need_new & (carry.patch_count >= max_p_i))
    can_open = need_new & (carry.patch_count < max_p_i) & ~new_overflow
    target_idx = jnp.where(
        has_match, best_match, jnp.minimum(carry.patch_count, last_p_i)
    )
    do_update = is_valid & (has_match | can_open) & ~new_overflow
    return _ClusterCarry(
        patch_count=jnp.where(can_open, carry.patch_count + one_i, carry.patch_count),
        patch_valid=jnp.where(
            can_open, carry.patch_valid.at[target_idx].set(True), carry.patch_valid
        ),
        patch_pairs=jnp.where(
            can_open, carry.patch_pairs.at[target_idx].set(pair), carry.patch_pairs
        ),
        w_normal_sum=jnp.where(
            do_update,
            carry.w_normal_sum.at[target_idx].add(w_val * nrm),
            carry.w_normal_sum,
        ),
        w_pos_sum=jnp.where(
            do_update, carry.w_pos_sum.at[target_idx].add(w_val * pos), carry.w_pos_sum
        ),
        weight_sum=jnp.where(
            do_update, carry.weight_sum.at[target_idx].add(w_val), carry.weight_sum
        ),
        u_normal_sum=jnp.where(
            do_update, carry.u_normal_sum.at[target_idx].add(nrm), carry.u_normal_sum
        ),
        u_pos_sum=jnp.where(
            do_update, carry.u_pos_sum.at[target_idx].add(pos), carry.u_pos_sum
        ),
        member_count=jnp.where(
            do_update, carry.member_count.at[target_idx].add(one_i), carry.member_count
        ),
        contact_to_patch=jnp.where(
            do_update,
            carry.contact_to_patch.at[orig].set(target_idx),
            carry.contact_to_patch,
        ),
        overflow=new_overflow,
    )


def _assign_coplanar_patches(
    policy: ContactFrictionPatchPolicy,
    canon_pairs: Array,
    positions: Array,
    unit_normals: Array,
    weights: Array,
    valid: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Bounded deterministic clustering of valid contacts into at most P patches."""

    p = policy.max_patches
    c = positions.shape[0]
    order = jnp.lexsort(
        (
            weights,
            unit_normals[:, 2],
            unit_normals[:, 1],
            unit_normals[:, 0],
            positions[:, 2],
            positions[:, 1],
            positions[:, 0],
            canon_pairs[:, 1],
            canon_pairs[:, 0],
            ~valid,
        )
    )
    ctx = _ClusterContext(
        order=order,
        canon_pairs=canon_pairs,
        positions=positions,
        unit_normals=unit_normals,
        weights=weights,
        valid=valid,
        cos_thresh=jnp.asarray(policy.normal_cosine_threshold, dtype=_F64),
        coplanarity_tol=jnp.asarray(policy.coplanarity_tolerance_m, dtype=_F64),
        max_patches=p,
    )
    init = _ClusterCarry(
        patch_count=jnp.asarray(0, dtype=jnp.int32),
        patch_valid=jnp.zeros((p,), dtype=jnp.bool_),
        patch_pairs=jnp.full((p, 2), -1, dtype=jnp.int32),
        w_normal_sum=jnp.zeros((p, 3), dtype=_F64),
        w_pos_sum=jnp.zeros((p, 3), dtype=_F64),
        weight_sum=jnp.zeros((p,), dtype=_F64),
        u_normal_sum=jnp.zeros((p, 3), dtype=_F64),
        u_pos_sum=jnp.zeros((p, 3), dtype=_F64),
        member_count=jnp.zeros((p,), dtype=jnp.int32),
        contact_to_patch=jnp.full((c,), -1, dtype=jnp.int32),
        overflow=jnp.asarray(False, dtype=jnp.bool_),
    )
    final_carry = jax.lax.fori_loop(
        0, c, lambda idx, carry: _cluster_step(idx, carry, ctx), init
    )
    return (
        final_carry.patch_valid,
        final_carry.patch_pairs,
        final_carry.contact_to_patch,
        final_carry.overflow,
    )


def _tangent_covariance_frame(
    alpha: Array,
    u: Array,
    v: Array,
    t1: Array,
    t2: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Exact float64 analytic 2x2 tangent covariance eigendecomposition."""

    zero = jnp.asarray(0.0, dtype=_F64)
    one = jnp.asarray(1.0, dtype=_F64)
    half = jnp.asarray(0.5, dtype=_F64)
    two = jnp.asarray(2.0, dtype=_F64)
    c00 = jnp.sum(alpha * u * u, axis=-1)
    c01 = jnp.sum(alpha * u * v, axis=-1)
    c11 = jnp.sum(alpha * v * v, axis=-1)
    half_diff = half * (c00 - c11)
    trace_half = half * (c00 + c11)
    rad_sq = half_diff * half_diff + c01 * c01
    anisotropic = rad_sq > jnp.asarray(1.0e-30, dtype=_F64)
    radius = jnp.where(anisotropic, jnp.sqrt(jnp.where(anisotropic, rad_sq, one)), zero)
    lambda_1 = jnp.maximum(trace_half + radius, zero)
    lambda_2 = jnp.maximum(trace_half - radius, zero)
    sigma_1 = jnp.where(
        lambda_1 > zero, jnp.sqrt(jnp.where(lambda_1 > zero, lambda_1, one)), zero
    )
    sigma_2 = jnp.where(
        lambda_2 > zero, jnp.sqrt(jnp.where(lambda_2 > zero, lambda_2, one)), zero
    )
    spectral_gap = jnp.maximum(sigma_1 - sigma_2, zero)
    safe_c01 = jnp.where(anisotropic, c01, zero)
    safe_diff = jnp.where(anisotropic, c00 - c11, one)
    angle = half * jnp.arctan2(two * safe_c01, safe_diff)
    cos_a = jnp.cos(angle)
    sin_a = jnp.sin(angle)
    e1 = cos_a[:, None] * t1 + sin_a[:, None] * t2
    e2 = -sin_a[:, None] * t1 + cos_a[:, None] * t2
    return e1, e2, cos_a, sin_a, spectral_gap


def _patch_anchors_and_spans(
    policy: ContactFrictionPatchPolicy,
    member: Array,
    alpha: Array,
    w_member: Array,
    w_sum: Array,
    x_bar: Array,
    n_bar: Array,
    u: Array,
    v: Array,
    d_n: Array,
    t1: Array,
    t2: Array,
    patch_valid: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute principal spans, 2-anchor or 1-anchor payloads, and torsional radius."""

    zero = jnp.asarray(0.0, dtype=_F64)
    one = jnp.asarray(1.0, dtype=_F64)
    half = jnp.asarray(0.5, dtype=_F64)
    span_tol = jnp.asarray(policy.span_degeneracy_tolerance_m, dtype=_F64)
    e1, e2, cos_a, sin_a, spectral_gap = _tangent_covariance_frame(alpha, u, v, t1, t2)
    a = cos_a[:, None] * u + sin_a[:, None] * v
    b = -sin_a[:, None] * u + cos_a[:, None] * v
    a_pad = jnp.max(jnp.abs(a), axis=-1) + one
    b_pad = jnp.max(jnp.abs(b), axis=-1) + one
    a_min = jnp.where(
        patch_valid, jnp.min(jnp.where(member, a, a_pad[:, None]), axis=-1), zero
    )
    a_max = jnp.where(
        patch_valid, jnp.max(jnp.where(member, a, -a_pad[:, None]), axis=-1), zero
    )
    b_min = jnp.where(
        patch_valid, jnp.min(jnp.where(member, b, b_pad[:, None]), axis=-1), zero
    )
    b_max = jnp.where(
        patch_valid, jnp.max(jnp.where(member, b, -b_pad[:, None]), axis=-1), zero
    )
    s1 = jnp.where(patch_valid, jnp.maximum(a_max - a_min, zero), zero)
    s2 = jnp.where(patch_valid, jnp.maximum(b_max - b_min, zero), zero)
    use_two = patch_valid & (s1 > span_tol) & (spectral_gap > span_tol)

    safe_s1 = jnp.where(use_two, s1, one)
    tau = jnp.clip((a - a_min[:, None]) / safe_s1[:, None], zero, one)
    w0_geo = alpha * (one - tau)
    w1_geo = alpha * tau
    w0_sum = jnp.sum(w0_geo, axis=-1)
    w1_sum = jnp.sum(w1_geo, axis=-1)
    safe_w0 = jnp.where(w0_sum > zero, w0_sum, one)
    safe_w1 = jnp.where(w1_sum > zero, w1_sum, one)
    b0 = jnp.sum(w0_geo * b, axis=-1) / safe_w0
    b1 = jnp.sum(w1_geo * b, axis=-1) / safe_w1
    dn0 = jnp.sum(w0_geo * d_n, axis=-1) / safe_w0
    dn1 = jnp.sum(w1_geo * d_n, axis=-1) / safe_w1
    pos0_two = x_bar + a_min[:, None] * e1 + b0[:, None] * e2 + dn0[:, None] * n_bar
    pos1_two = x_bar + a_max[:, None] * e1 + b1[:, None] * e2 + dn1[:, None] * n_bar
    weight0_two = jnp.sum(w_member * (one - tau), axis=-1)
    weight1_two = jnp.sum(w_member * tau, axis=-1)

    anchor_0 = jnp.where(
        patch_valid[:, None], jnp.where(use_two[:, None], pos0_two, x_bar), zero
    )
    anchor_1 = jnp.where(use_two[:, None], pos1_two, zero)
    anchor_positions = jnp.stack((anchor_0, anchor_1), axis=1)
    anchor_valid = jnp.stack((patch_valid, use_two), axis=1)
    w_anchor_0 = jnp.where(patch_valid, jnp.where(use_two, weight0_two, w_sum), zero)
    w_anchor_1 = jnp.where(use_two, weight1_two, zero)
    anchor_weights = jnp.stack((w_anchor_0, w_anchor_1), axis=1)
    patch_span = jnp.stack((s1, s2), axis=-1)

    span_sq = s1 * s1 + s2 * s2
    has_span = span_sq > zero
    half_diag = half * jnp.sqrt(jnp.where(has_span, span_sq, one))
    single_radius = jnp.where(has_span, half_diag, zero)
    if policy.enable_torsional_budget:
        torsional_radius = jnp.where(patch_valid & ~use_two, single_radius, zero)
    else:
        torsional_radius = jnp.zeros_like(s1)
    return (
        anchor_positions,
        anchor_valid,
        anchor_weights,
        patch_span,
        torsional_radius,
        spectral_gap,
    )


def _compute_patch_margin(
    policy: ContactFrictionPatchPolicy,
    canon_pairs: Array,
    positions: Array,
    unit_normals: Array,
    valid: Array,
    patch_valid: Array,
    patch_pairs: Array,
    x_bar: Array,
    n_bar: Array,
    contact_to_patch: Array,
    s1: Array,
    spectral_gap: Array,
    /,
) -> Array:
    """Minimum margin to normal, coplanarity, reclustering, and span thresholds."""

    p = policy.max_patches
    zero = jnp.asarray(0.0, dtype=_F64)
    large = jnp.asarray(1.0e30, dtype=_F64)
    cos_thresh = jnp.asarray(policy.normal_cosine_threshold, dtype=_F64)
    coplanarity_tol = jnp.asarray(policy.coplanarity_tolerance_m, dtype=_F64)
    span_tol = jnp.asarray(policy.span_degeneracy_tolerance_m, dtype=_F64)

    patch_ids = jnp.arange(p, dtype=jnp.int32)[:, None]
    assigned = (
        patch_valid[:, None] & valid[None, :] & (contact_to_patch[None, :] == patch_ids)
    )
    cos_all = contract("pi,ci->pc", n_bar, unit_normals)
    rel_all = positions[None, :, :] - x_bar[:, None, :]
    plane_all = jnp.abs(contract("pci,pi->pc", rel_all, n_bar))

    m_cos_in = jnp.min(jnp.where(assigned, cos_all - cos_thresh, large))
    m_plane_in = jnp.min(jnp.where(assigned, coplanarity_tol - plane_all, large))

    same_pair = (patch_pairs[:, None, 0] == canon_pairs[None, :, 0]) & (
        patch_pairs[:, None, 1] == canon_pairs[None, :, 1]
    )
    other_patch = (
        patch_valid[:, None]
        & valid[None, :]
        & same_pair
        & (contact_to_patch[None, :] != patch_ids)
    )
    out_gap = jnp.maximum(cos_thresh - cos_all, plane_all - coplanarity_tol)
    m_out = jnp.min(jnp.where(other_patch, out_gap, large))

    m_span = jnp.min(jnp.where(patch_valid, jnp.abs(s1 - span_tol), large))
    m_iso = jnp.min(jnp.where(patch_valid, jnp.abs(spectral_gap - span_tol), large))
    margin = jnp.minimum(
        jnp.minimum(jnp.minimum(m_cos_in, m_plane_in), m_out),
        jnp.minimum(m_span, m_iso),
    )
    has_any = jnp.any(patch_valid)
    return jnp.where(has_any, margin, zero)


class _PreparedPatchInputs(NamedTuple):
    canon_pairs: Array
    safe_pos: Array
    unit_normals: Array
    safe_weights: Array
    effective_valid: Array
    inputs_valid: Array


def _prepare_patch_inputs(
    pairs: Array,
    positions: Array,
    normals: Array,
    weights: Array,
    valid: Array,
    /,
) -> _PreparedPatchInputs:
    zero = jnp.asarray(0.0, dtype=_F64)
    one = jnp.asarray(1.0, dtype=_F64)
    e_z = jnp.array((0.0, 0.0, 1.0), dtype=_F64)
    pos_f64 = positions.astype(_F64)
    nrm_f64 = normals.astype(_F64)
    w_f64 = weights.astype(_F64)

    safe_pos = jnp.where(valid[:, None], pos_f64, zero)
    safe_nrm = jnp.where(valid[:, None], nrm_f64, e_z[None, :])
    n_sq = jnp.sum(safe_nrm * safe_nrm, axis=-1)
    n_pos = n_sq > zero
    n_norm = jnp.sqrt(jnp.where(n_pos, n_sq, one))
    unit_normals = jnp.where(
        valid[:, None] & n_pos[:, None], safe_nrm / n_norm[:, None], zero
    )
    swapped = pairs[:, 0] > pairs[:, 1]
    unit_normals = jnp.where(swapped[:, None], -unit_normals, unit_normals)
    safe_w = jnp.where(valid, jnp.maximum(w_f64, zero), zero)
    inputs_valid = jnp.all(
        jnp.where(
            valid,
            jnp.all(jnp.isfinite(pos_f64), axis=-1)
            & jnp.all(jnp.isfinite(nrm_f64), axis=-1)
            & jnp.isfinite(w_f64)
            & n_pos
            & (w_f64 >= zero),
            True,
        )
    )
    effective_valid = valid & inputs_valid
    return _PreparedPatchInputs(
        canon_pairs=_canonical_pairs(pairs),
        safe_pos=jnp.where(effective_valid[:, None], safe_pos, zero),
        unit_normals=jnp.where(effective_valid[:, None], unit_normals, zero),
        safe_weights=jnp.where(effective_valid, safe_w, zero),
        effective_valid=effective_valid,
        inputs_valid=inputs_valid,
    )


class _PooledPatchGeometry(NamedTuple):
    member: Array
    alpha: Array
    w_member: Array
    w_sum: Array
    x_bar: Array
    n_bar: Array
    t1: Array
    t2: Array
    u: Array
    v: Array
    d_n: Array


def _pool_patch_geometry(
    policy: ContactFrictionPatchPolicy,
    active_patch: Array,
    contact_to_patch: Array,
    prepared: _PreparedPatchInputs,
    /,
) -> _PooledPatchGeometry:
    zero = jnp.asarray(0.0, dtype=_F64)
    one = jnp.asarray(1.0, dtype=_F64)
    e_z = jnp.array((0.0, 0.0, 1.0), dtype=_F64)
    patch_ids = jnp.arange(policy.max_patches, dtype=jnp.int32)[:, None]
    member = (
        active_patch[:, None]
        & prepared.effective_valid[None, :]
        & (contact_to_patch[None, :] == patch_ids)
    )
    w_member = jnp.where(member, prepared.safe_weights[None, :], zero)
    w_sum = jnp.sum(w_member, axis=-1)
    m_count = jnp.sum(member.astype(_F64), axis=-1)
    has_w = w_sum > zero
    w_denom = jnp.where(has_w, w_sum, one)
    m_denom = jnp.where(m_count > zero, m_count, one)
    alpha = jnp.where(
        active_patch[:, None],
        jnp.where(
            has_w[:, None],
            w_member / w_denom[:, None],
            member.astype(_F64) / m_denom[:, None],
        ),
        zero,
    )
    x_bar = contract("pc,ci->pi", alpha, prepared.safe_pos)
    n_raw = contract("pc,ci->pi", alpha, prepared.unit_normals)
    n_raw_safe = jnp.where(active_patch[:, None], n_raw, e_z[None, :])
    n_raw_sq = jnp.sum(n_raw_safe * n_raw_safe, axis=-1)
    n_raw_ok = n_raw_sq > zero
    n_raw_norm = jnp.sqrt(jnp.where(n_raw_ok, n_raw_sq, one))
    n_bar_safe = jnp.where(
        n_raw_ok[:, None], n_raw_safe / n_raw_norm[:, None], e_z[None, :]
    )
    n_bar = jnp.where(active_patch[:, None], n_bar_safe, zero)
    tangent_basis = contact_tangent_basis(n_bar_safe)
    t1 = tangent_basis[:, :, 0]
    t2 = tangent_basis[:, :, 1]
    rel = prepared.safe_pos[None, :, :] - x_bar[:, None, :]
    return _PooledPatchGeometry(
        member=member,
        alpha=alpha,
        w_member=w_member,
        w_sum=w_sum,
        x_bar=x_bar,
        n_bar=n_bar,
        t1=t1,
        t2=t2,
        u=contract("pci,pi->pc", rel, t1),
        v=contract("pci,pi->pc", rel, t2),
        d_n=contract("pci,pi->pc", rel, n_bar),
    )


def _validate_patch_arrays(
    body_pairs: ConvertibleToArray,
    positions: ConvertibleToArray,
    normals: ConvertibleToArray,
    normal_weights: ConvertibleToArray,
    valid: ConvertibleToArray,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    pairs_raw = jnp.asarray(body_pairs)
    if (
        pairs_raw.ndim != 2
        or pairs_raw.shape[1] != 2
        or not jnp.issubdtype(pairs_raw.dtype, jnp.integer)
    ):
        raise TypeError("body_pairs must be an integer array with shape (C, 2).")
    pairs = pairs_raw.astype(jnp.int32)
    count = pairs.shape[0]
    positions_ = jnp.asarray(positions)
    if not jnp.issubdtype(positions_.dtype, jnp.floating):
        positions_ = positions_.astype(_F64)
    dtype = positions_.dtype
    normals_ = jnp.asarray(normals, dtype=dtype)
    weights_ = jnp.asarray(normal_weights, dtype=dtype)
    valid_ = jnp.asarray(valid, dtype=jnp.bool_)
    if positions_.shape != (count, 3) or normals_.shape != (count, 3):
        raise ValueError("positions and normals must have shape (C, 3).")
    if weights_.shape != (count,) or valid_.shape != (count,):
        raise ValueError("normal_weights and valid must have shape (C,).")
    return pairs, positions_, normals_, weights_, valid_


@checked
def build_coplanar_friction_patches(
    policy: ContactFrictionPatchPolicy,
    body_pairs: ConvertibleToArray,
    positions: ConvertibleToArray,
    normals: ConvertibleToArray,
    normal_weights: ConvertibleToArray,
    valid: ConvertibleToArray,
    /,
) -> ContactFrictionPatchResult:
    """Group coplanar contacts into pooled-normal 2-anchor or 1-anchor patches."""

    pairs, positions_, normals_, weights_, valid_ = _validate_patch_arrays(
        body_pairs, positions, normals, normal_weights, valid
    )
    count = pairs.shape[0]
    dtype = positions_.dtype
    if count == 0:
        return _empty_result(
            policy,
            0,
            dtype,
            overflow=jnp.asarray(False, dtype=jnp.bool_),
            finite=jnp.asarray(True, dtype=jnp.bool_),
        )

    zero = jnp.asarray(0.0, dtype=_F64)
    e_z = jnp.array((0.0, 0.0, 1.0), dtype=_F64)
    prepared = _prepare_patch_inputs(pairs, positions_, normals_, weights_, valid_)
    patch_valid, patch_pairs, contact_to_patch, overflow = jax.lax.stop_gradient(
        _assign_coplanar_patches(
            policy,
            prepared.canon_pairs,
            prepared.safe_pos,
            jnp.where(
                prepared.effective_valid[:, None], prepared.unit_normals, e_z[None, :]
            ),
            prepared.safe_weights,
            prepared.effective_valid,
        )
    )
    active_patch = patch_valid & ~overflow & prepared.inputs_valid
    pooled = _pool_patch_geometry(policy, active_patch, contact_to_patch, prepared)
    (
        anchor_positions,
        anchor_valid,
        anchor_weights,
        patch_span,
        torsional_radius,
        spectral_gap,
    ) = _patch_anchors_and_spans(
        policy,
        pooled.member,
        pooled.alpha,
        pooled.w_member,
        pooled.w_sum,
        pooled.x_bar,
        pooled.n_bar,
        pooled.u,
        pooled.v,
        pooled.d_n,
        pooled.t1,
        pooled.t2,
        active_patch,
    )
    margin = _compute_patch_margin(
        policy,
        prepared.canon_pairs,
        prepared.safe_pos,
        prepared.unit_normals,
        prepared.effective_valid,
        active_patch,
        patch_pairs,
        pooled.x_bar,
        pooled.n_bar,
        contact_to_patch,
        patch_span[:, 0],
        spectral_gap,
    )

    out_ok = ~overflow & prepared.inputs_valid
    out_normal = pooled.n_bar.astype(dtype)
    out_centroid = jnp.where(active_patch[:, None], pooled.x_bar, zero).astype(dtype)
    out_anchors = anchor_positions.astype(dtype)
    out_weights = anchor_weights.astype(dtype)
    out_span = patch_span.astype(dtype)
    out_torsional = torsional_radius.astype(dtype)
    out_margin = jnp.where(out_ok, margin, zero).astype(dtype)
    finite = (
        prepared.inputs_valid
        & jnp.all(jnp.isfinite(out_normal))
        & jnp.all(jnp.isfinite(out_centroid))
        & jnp.all(jnp.isfinite(out_anchors))
        & jnp.all(jnp.isfinite(out_weights))
        & jnp.all(jnp.isfinite(out_span))
        & jnp.all(jnp.isfinite(out_torsional))
        & jnp.isfinite(out_margin)
    )
    return ContactFrictionPatchResult(
        patch_valid=active_patch,
        patch_body_pairs=jnp.where(
            active_patch[:, None], patch_pairs, jnp.asarray(-1, dtype=jnp.int32)
        ),
        patch_normal=out_normal,
        patch_centroid=out_centroid,
        anchor_positions=out_anchors,
        anchor_valid=anchor_valid,
        anchor_normal_weights=out_weights,
        patch_span=out_span,
        torsional_radius=out_torsional,
        contact_to_patch=jnp.where(
            out_ok & prepared.effective_valid,
            contact_to_patch,
            jnp.asarray(-1, dtype=jnp.int32),
        ),
        patch_margin=out_margin,
        overflow=overflow,
        finite=finite,
        successful=finite & ~overflow,
        policy_id=policy.policy_id,
    )


__all__ = [
    "ContactFrictionPatchPolicy",
    "ContactFrictionPatchResult",
    "build_coplanar_friction_patches",
]
