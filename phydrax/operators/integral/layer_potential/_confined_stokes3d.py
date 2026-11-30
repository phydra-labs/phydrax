#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Confined wall-image Stokes Green's functions in three dimensions."""

from __future__ import annotations

import math
from abc import abstractmethod
from functools import partial
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.special as sp
from jax import Array
from jax.typing import ArrayLike

from ...._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    reason_bits_where,
    safe_norm,
)
from ...._dtype_names import inexact_result_type
from ...._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ...._interpolation import (
    AxisInterpolationScheme,
    PreparedSplineTable,
    SplineAxisSpec,
    SplineTablePlan,
)
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ...._validation import integer
from ....typing import (
    as_host_array,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    HostFloat64,
    parse,
    Scalar,
)


class _SpaceDim(Dim):
    """Three-dimensional Euclidean coordinate axis."""


class _KnotDim(Dim):
    """One-dimensional spline knot axis."""


_STANDARD_REASON_MASKS = (
    int(AdmissibilityReason.NONFINITE),
    int(AdmissibilityReason.OUTSIDE_SUPPORT),
    int(AdmissibilityReason.UNCERTAINTY_UNRESOLVED),
    int(AdmissibilityReason.CAPACITY_INSUFFICIENT),
    int(AdmissibilityReason.TRANSITION_NOT_ACCEPTED_BOUNDARY),
)
_STANDARD_REASON_UNION = 0
for _mask in _STANDARD_REASON_MASKS:
    _STANDARD_REASON_UNION |= _mask

_DPHI_PARITY_HOST = np.asarray(
    (
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
    ),
    dtype=np.float64,
)
_DZ_PARITY_HOST = np.asarray(
    (
        (1.0, 1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ),
    dtype=np.float64,
)


def _validate_point_batch(points: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(points)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating) or not jnp.issubdtype(
        arr.dtype, jnp.number
    ):
        raise TypeError(f"{name} must be real-valued.")
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"{name} must have shape (count, 3) with count >= 1.")
    return arr


def _validate_scalar_viscosity(viscosity: ArrayLike, /) -> Array:
    arr = jnp.asarray(viscosity)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating) or not jnp.issubdtype(
        arr.dtype, jnp.number
    ):
        raise TypeError("viscosity must be real-valued.")
    if arr.shape != ():
        raise ValueError("viscosity must be a scalar.")
    return arr


def _promoted_real_dtype(*arrays: Array) -> jnp.dtype:
    return inexact_result_type(jnp.result_type(*(arr.dtype for arr in arrays)))


def _prepare_chunk_quad_indices(
    quad_sources: Array,
    quad_weights: Array,
    chunk_points: Array,
    chunk_slots: Array,
    chunk_starts: Array,
    cell_count: int,
    /,
) -> tuple[Array, Array, Array]:
    """Resolve per-chunk quadrature indices, valid masks, and cell slots."""
    num_quad = quad_sources.shape[0]
    if quad_weights.shape != (num_quad,):
        raise ValueError("quad_weights must have shape (quad_count,).")
    if chunk_slots.ndim != 2 or not jnp.issubdtype(chunk_slots.dtype, jnp.integer):
        raise ValueError(
            "chunk_slots must be a 2-D integer array (num_chunks, chunk_size)."
        )
    num_chunks, chunk_size = chunk_slots.shape
    if num_chunks == 0 or chunk_size == 0:
        raise ValueError("chunk_slots must be non-empty.")
    if chunk_starts.shape != (num_chunks,) or not jnp.issubdtype(
        chunk_starts.dtype, jnp.integer
    ):
        raise ValueError("chunk_starts must be a 1-D integer array (num_chunks,).")

    if chunk_points.ndim == 2 and jnp.issubdtype(chunk_points.dtype, jnp.integer):
        if chunk_points.shape != (num_chunks, chunk_size):
            raise ValueError(
                "Integer chunk_points must match chunk_slots shape (num_chunks, chunk_size)."
            )
        quad_idx = chunk_points.astype(jnp.int32)
    elif chunk_points.ndim == 3 and chunk_points.shape == (num_chunks, chunk_size, 3):
        if jnp.issubdtype(chunk_points.dtype, jnp.complexfloating) or not jnp.issubdtype(
            chunk_points.dtype, jnp.number
        ):
            raise TypeError("Coordinate chunk_points must be real-valued.")
        offsets = jnp.arange(chunk_size, dtype=jnp.int32)[None, :]
        quad_idx = chunk_starts.astype(jnp.int32)[:, None] + offsets
    else:
        raise ValueError(
            "chunk_points must have shape (num_chunks, chunk_size) of integers or "
            "(num_chunks, chunk_size, 3) of real coordinates."
        )

    slots_i32 = chunk_slots.astype(jnp.int32)
    valid = (
        (slots_i32 >= 0)
        & (slots_i32 < cell_count)
        & (quad_idx >= 0)
        & (quad_idx < num_quad)
    )
    return quad_idx, slots_i32, valid


def _reduce_chunk_admissibility(
    wall_id: str,
    evidence_id: str,
    margin_acc: Array,
    bit_acc: Array,
    extra_bits: Array,
    seen_acc: Array,
    /,
) -> AdmissibilityHeader:
    """Assemble final per-(target, cell) admissibility from chunk scan state."""
    zero_f = jnp.asarray(0.0, dtype=margin_acc.dtype)
    seen_mask = (seen_acc > 0)[None, :]
    margin = jnp.where(seen_mask, margin_acc, zero_f)
    masks_u32 = jnp.asarray(_STANDARD_REASON_MASKS, dtype=jnp.uint32)[:, None, None]
    reasons = jnp.sum(
        jnp.where(bit_acc, masks_u32, jnp.asarray(0, dtype=jnp.uint32)),
        axis=0,
        dtype=jnp.uint32,
    )
    reasons = reasons | extra_bits[:, None]
    reasons = jnp.where(seen_mask, reasons, jnp.asarray(0, dtype=jnp.uint32))
    return AdmissibilityHeader(margin, reasons, wall_id, evidence_id)


class AbstractStokesWallKernel3D(StrictModule, NonTrainableState):
    """Abstract wall-image Stokes velocity kernel ``G_image(x, y)`` in 3D."""

    __strict_abstract__ = True

    wall_id: eqx.AbstractVar[str]
    is_free_space: eqx.AbstractVar[bool]

    @abstractmethod
    def image_blocks(
        self,
        targets: ArrayLike,
        sources: ArrayLike,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        """Return ``((Nt, Ns, 3, 3), admissibility)`` wall-image velocity blocks."""
        raise NotImplementedError

    def cell_integrated_image(
        self,
        force_targets: ArrayLike,
        quad_sources: ArrayLike,
        quad_weights: ArrayLike,
        chunk_points: ArrayLike,
        chunk_slots: ArrayLike,
        chunk_starts: ArrayLike,
        cell_count: int,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        """Integrate ``image_blocks`` over source quadrature cells via ``lax.scan``."""
        targets_raw = _validate_point_batch(force_targets, "force_targets")
        sources_raw = _validate_point_batch(quad_sources, "quad_sources")
        weights_raw = jnp.asarray(quad_weights)
        if jnp.issubdtype(weights_raw.dtype, jnp.complexfloating) or not jnp.issubdtype(
            weights_raw.dtype, jnp.number
        ):
            raise TypeError("quad_weights must be real-valued.")
        mu_raw = _validate_scalar_viscosity(viscosity)
        cells = integer(cell_count, "cell_count")
        if cells < 1:
            raise ValueError("cell_count must be at least 1.")

        chunk_pts_arr = jnp.asarray(chunk_points)
        chunk_slots_arr = jnp.asarray(chunk_slots)
        chunk_starts_arr = jnp.asarray(chunk_starts)
        quad_idx, slots_i32, valid_chunks = _prepare_chunk_quad_indices(
            sources_raw,
            weights_raw,
            chunk_pts_arr,
            chunk_slots_arr,
            chunk_starts_arr,
            cells,
        )

        dtype = _promoted_real_dtype(targets_raw, sources_raw, weights_raw, mu_raw)
        targets = targets_raw.astype(dtype)
        sources = sources_raw.astype(dtype)
        weights = weights_raw.astype(dtype)
        mu = mu_raw.astype(dtype)
        num_targets = targets.shape[0]

        reason_masks = jnp.asarray(_STANDARD_REASON_MASKS, dtype=jnp.uint32)[
            :, None, None
        ]
        extra_mask = jnp.asarray(~_STANDARD_REASON_UNION & 0xFFFFFFFF, dtype=jnp.uint32)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        inf_f = jnp.asarray(jnp.inf, dtype=dtype)
        zero_u32 = jnp.asarray(0, dtype=jnp.uint32)

        def _scan_body(
            carry: tuple[Array, Array, Array, Array, Array],
            chunk: tuple[Array, Array, Array],
            /,
        ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
            blocks_acc, margin_acc, bit_acc, extra_acc, seen_acc = carry
            c_qidx, c_slots, c_valid = chunk
            safe_q = jnp.where(c_valid, c_qidx, jnp.zeros_like(c_qidx))
            safe_slots = jnp.where(c_valid, c_slots, jnp.zeros_like(c_slots))
            c_sources = sources[safe_q]
            c_weights = jnp.where(c_valid, weights[safe_q], zero_f)

            c_blocks, c_adm = self.image_blocks(targets, c_sources, mu)
            weighted = c_blocks * c_weights[None, :, None, None]
            blocks_acc = blocks_acc.at[:, safe_slots, :, :].add(weighted)

            c_margin = jnp.where(c_valid[None, :], c_adm.margin.astype(dtype), inf_f)
            margin_acc = margin_acc.at[:, safe_slots].min(c_margin)

            c_reasons = jnp.where(c_valid[None, :], c_adm.reason_bits, zero_u32)
            c_flags = (c_reasons[None, :, :] & reason_masks) != zero_u32
            bit_acc = bit_acc.at[:, :, safe_slots].max(c_flags)

            c_extra = jnp.bitwise_or.reduce(c_reasons & extra_mask, axis=1)
            extra_acc = extra_acc | c_extra
            seen_acc = seen_acc.at[safe_slots].add(c_valid.astype(jnp.int32))
            return (blocks_acc, margin_acc, bit_acc, extra_acc, seen_acc), None

        init_carry = (
            jnp.zeros((num_targets, cells, 3, 3), dtype=dtype),
            jnp.full((num_targets, cells), inf_f, dtype=dtype),
            jnp.zeros((len(_STANDARD_REASON_MASKS), num_targets, cells), dtype=jnp.bool_),
            jnp.zeros((num_targets,), dtype=jnp.uint32),
            jnp.zeros((cells,), dtype=jnp.int32),
        )
        (blocks_acc, margin_acc, bit_acc, extra_acc, seen_acc), _ = jax.lax.scan(
            _scan_body,
            init_carry,
            (quad_idx, slots_i32, valid_chunks),
        )
        evidence_id = canonical_fingerprint(
            {
                "kind": "stokes-wall-cell-integrated-image",
                "wall_id": self.wall_id,
                "cell_count": cells,
            }
        )
        admissibility = _reduce_chunk_admissibility(
            self.wall_id,
            evidence_id,
            margin_acc,
            bit_acc,
            extra_acc,
            seen_acc,
        )
        return blocks_acc, admissibility


@final
class FreeSpaceStokesWall3D(AbstractStokesWallKernel3D):
    """Unconfined free-space Stokes wall kernel returning exact zero image blocks."""

    wall_id: str = eqx.field(static=True)
    is_free_space: bool = eqx.field(static=True)

    def __init__(self) -> None:
        self.wall_id = "free-space-stokes-wall-3d"
        self.is_free_space = True

    def image_blocks(
        self,
        targets: ArrayLike,
        sources: ArrayLike,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        targets_raw = _validate_point_batch(targets, "targets")
        sources_raw = _validate_point_batch(sources, "sources")
        mu_raw = _validate_scalar_viscosity(viscosity)
        dtype = _promoted_real_dtype(targets_raw, sources_raw, mu_raw)
        targets_arr = targets_raw.astype(dtype)
        sources_arr = sources_raw.astype(dtype)
        mu = mu_raw.astype(dtype)

        nt = targets_arr.shape[0]
        ns = sources_arr.shape[0]
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        finite_t = jnp.all(jnp.isfinite(targets_arr), axis=-1)[:, None]
        finite_s = jnp.all(jnp.isfinite(sources_arr), axis=-1)[None, :]
        finite_mu = jnp.isfinite(mu)
        finite = finite_t & finite_s & finite_mu
        mu_positive = finite_mu & (mu > zero)
        margin = jnp.where(
            finite,
            jnp.where(mu_positive, jnp.broadcast_to(mu, (nt, ns)), -one),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )
        reasons = reason_bits_where(finite, AdmissibilityReason.NONFINITE) | (
            reason_bits_where(
                jnp.broadcast_to(mu_positive, (nt, ns)),
                AdmissibilityReason.OUTSIDE_SUPPORT,
            )
        )
        blocks = jnp.zeros((nt, ns, 3, 3), dtype=dtype)
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            self.wall_id,
            "free-space-stokes-wall-image",
        )
        return blocks, admissibility

    def cell_integrated_image(
        self,
        force_targets: ArrayLike,
        quad_sources: ArrayLike,
        quad_weights: ArrayLike,
        chunk_points: ArrayLike,
        chunk_slots: ArrayLike,
        chunk_starts: ArrayLike,
        cell_count: int,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        targets_raw = _validate_point_batch(force_targets, "force_targets")
        sources_raw = _validate_point_batch(quad_sources, "quad_sources")
        weights_raw = jnp.asarray(quad_weights)
        if jnp.issubdtype(weights_raw.dtype, jnp.complexfloating) or not jnp.issubdtype(
            weights_raw.dtype, jnp.number
        ):
            raise TypeError("quad_weights must be real-valued.")
        mu_raw = _validate_scalar_viscosity(viscosity)
        cells = integer(cell_count, "cell_count")
        if cells < 1:
            raise ValueError("cell_count must be at least 1.")
        _prepare_chunk_quad_indices(
            sources_raw,
            weights_raw,
            jnp.asarray(chunk_points),
            jnp.asarray(chunk_slots),
            jnp.asarray(chunk_starts),
            cells,
        )
        dtype = _promoted_real_dtype(targets_raw, sources_raw, weights_raw, mu_raw)
        nt = targets_raw.shape[0]
        mu = mu_raw.astype(dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        finite_t = jnp.all(jnp.isfinite(targets_raw), axis=-1)[:, None]
        finite_s = jnp.all(jnp.isfinite(sources_raw)) & jnp.all(jnp.isfinite(weights_raw))
        finite_mu = jnp.isfinite(mu)
        finite = jnp.broadcast_to(finite_t & finite_s & finite_mu, (nt, cells))
        mu_positive = jnp.broadcast_to(finite_mu & (mu > zero), (nt, cells))
        margin = jnp.where(
            finite,
            jnp.where(mu_positive, jnp.broadcast_to(mu, (nt, cells)), -one),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )
        reasons = reason_bits_where(finite, AdmissibilityReason.NONFINITE) | (
            reason_bits_where(mu_positive, AdmissibilityReason.OUTSIDE_SUPPORT)
        )
        blocks = jnp.zeros((nt, cells, 3, 3), dtype=dtype)
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            self.wall_id,
            "free-space-stokes-wall-cell-integrated",
        )
        return blocks, admissibility


@final
class PlaneWallBlakeKernel3D(AbstractStokesWallKernel3D):
    """Exact Blake (1971) / Ainley et al. (2008) no-slip plane-wall image kernel."""

    __strict_contract__ = True

    plane_point: Float64[_SpaceDim]
    plane_normal: Float64[_SpaceDim]
    blob_radius: Float64[Scalar]
    wall_id: str = eqx.field(static=True)
    is_free_space: bool = eqx.field(static=True)

    def __init__(
        self,
        plane_point: ConvertibleToArray,
        plane_normal: ConvertibleToArray,
        /,
        *,
        blob_radius: ArrayLike = 0.0,
    ) -> None:
        point_host = as_host_array(plane_point, HostFloat64[_SpaceDim], "plane_point")
        if point_host.shape != (3,) or not np.all(np.isfinite(point_host)):
            raise ValueError("plane_point must be a finite three-vector.")
        normal_host = as_host_array(plane_normal, HostFloat64[_SpaceDim], "plane_normal")
        if normal_host.shape != (3,) or not np.all(np.isfinite(normal_host)):
            raise ValueError("plane_normal must be a finite three-vector.")
        normal_norm = float(np.linalg.norm(normal_host))
        if not math.isfinite(normal_norm) or normal_norm <= 0.0:
            raise ValueError("plane_normal must have positive length.")
        unit_normal = normal_host / normal_norm

        eps_host = np.asarray(blob_radius, dtype=np.float64)
        if (
            eps_host.shape != ()
            or not math.isfinite(float(eps_host))
            or float(eps_host) < 0.0
        ):
            raise ValueError("blob_radius must be a finite nonnegative scalar.")

        self.plane_point = jnp.asarray(point_host, dtype=jnp.float64)
        self.plane_normal = jnp.asarray(unit_normal, dtype=jnp.float64)
        self.blob_radius = jnp.asarray(float(eps_host), dtype=jnp.float64)
        self.is_free_space = False
        self.wall_id = canonical_fingerprint(
            {
                "kind": "plane-wall-blake-kernel-3d",
                "plane_point": array_tree_fingerprint(self.plane_point),
                "plane_normal": array_tree_fingerprint(self.plane_normal),
                "blob_radius": float(eps_host),
            }
        )

    def image_blocks(
        self,
        targets: ArrayLike,
        sources: ArrayLike,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        targets_raw = _validate_point_batch(targets, "targets")
        sources_raw = _validate_point_batch(sources, "sources")
        mu_raw = _validate_scalar_viscosity(viscosity)
        dtype = _promoted_real_dtype(
            targets_raw,
            sources_raw,
            mu_raw,
            self.plane_point,
            self.plane_normal,
            self.blob_radius,
        )
        targets_arr = targets_raw.astype(dtype)
        sources_arr = sources_raw.astype(dtype)
        mu = mu_raw.astype(dtype)
        x0 = self.plane_point.astype(dtype)
        n = self.plane_normal.astype(dtype)
        eps = self.blob_radius.astype(dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        three = jnp.asarray(3.0, dtype=dtype)
        eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)

        h_t = jnp.matmul(
            targets_arr - x0[None, :], n, precision=jax.lax.Precision.HIGHEST
        )
        h_s = jnp.matmul(
            sources_arr - x0[None, :], n, precision=jax.lax.Precision.HIGHEST
        )
        y_star = sources_arr - (two * h_s)[:, None] * n[None, :]
        rel = targets_arr[:, None, :] - y_star[None, :, :]
        r_sq = jnp.sum(rel * rel, axis=-1)
        eps_sq = eps * eps
        r_eff_sq = r_sq + eps_sq

        nonsingular = r_eff_sq > zero
        mu_positive = jnp.isfinite(mu) & (mu > zero)
        safe_r_eff_sq = domain_guard(nonsingular, r_eff_sq, one)
        safe_mu = domain_guard(mu_positive, mu, one)

        r_eff = jnp.sqrt(safe_r_eff_sq)
        inv_r3 = one / (safe_r_eff_sq * r_eff)
        inv_r5 = inv_r3 / safe_r_eff_sq

        eye3 = jnp.eye(3, dtype=dtype)
        q_mat = eye3 - two * jnp.outer(n, n)
        q_rel = jnp.matmul(rel, q_mat, precision=jax.lax.Precision.HIGHEST)

        # Exact Blake (1971) / Ainley et al. (2008) image tensor:
        #   8*pi*mu*G_img = -(R^2 + 2 eps^2)/r_eff^3 I - (R otimes R)/r_eff^3
        #     - 2 h_t h_s [ (R^2 - 2 eps^2)/r_eff^5 Q - 3 (R otimes QR)/r_eff^5 ]
        #     + 2 h_s / r_eff^3 [ R otimes n + n otimes QR ]
        stokes_img = (
            -(r_sq + two * eps_sq)[..., None, None] * eye3[None, None, :, :]
            - rel[..., :, None] * rel[..., None, :]
        ) * inv_r3[..., None, None]

        dipole_term = (
            -(two * h_t[:, None] * h_s[None, :])[..., None, None]
            * (
                (r_sq - two * eps_sq)[..., None, None] * q_mat[None, None, :, :]
                - three * rel[..., :, None] * q_rel[..., None, :]
            )
            * inv_r5[..., None, None]
        )

        doublet_term = (two * h_s[None, :] * inv_r3)[..., None, None] * (
            rel[..., :, None] * n[None, None, None, :]
            + n[None, None, :, None] * q_rel[..., None, :]
        )

        raw_blocks = (stokes_img + dipole_term + doublet_term) / (eight_pi * safe_mu)

        finite_t = jnp.all(jnp.isfinite(targets_arr), axis=-1)[:, None]
        finite_s = jnp.all(jnp.isfinite(sources_arr), axis=-1)[None, :]
        finite_in = finite_t & finite_s & jnp.isfinite(mu)
        valid_eval = nonsingular & mu_positive & finite_in
        blocks = jnp.where(valid_eval[..., None, None], raw_blocks, zero)

        min_h = jnp.minimum(h_t[:, None], h_s[None, :])
        in_support = (h_t[:, None] > zero) & (h_s[None, :] > zero) & mu_positive
        finite_out = finite_in & jnp.all(jnp.isfinite(blocks), axis=(-1, -2))
        margin = jnp.where(
            finite_out,
            jnp.where(mu_positive, min_h, -one),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )
        reasons = reason_bits_where(in_support, AdmissibilityReason.OUTSIDE_SUPPORT) | (
            reason_bits_where(finite_out, AdmissibilityReason.NONFINITE)
        )
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            self.wall_id,
            "plane-wall-blake-image",
        )
        return blocks, admissibility


# ---------------------------------------------------------------------------
# Liron-Shahar (1978) infinite no-slip circular tube host solver & verifier
# ---------------------------------------------------------------------------


def _log_ive_host(order: int, x: np.ndarray, /) -> np.ndarray:
    """Compute ``log(exp(-x) * I_{|order|}(x))`` for ``x > 0`` without underflow."""
    m = abs(order)
    val = sp.ive(m, x)
    safe = val > 1.0e-250
    out = np.empty_like(x, dtype=np.float64)
    if np.any(safe):
        out[safe] = np.log(val[safe])
    if np.any(~safe):
        xs = x[~safe]
        t = 0.25 * xs * xs
        series = np.ones_like(xs)
        term = np.ones_like(xs)
        for j in range(1, 14):
            term = term * t / float(j * (m + j))
            series = series + term
        out[~safe] = m * np.log(0.5 * xs) - math.lgamma(m + 1) + np.log(series) - xs
    return out


def _log_kve_host(order: int, x: np.ndarray, /) -> np.ndarray:
    """Compute ``log(exp(x) * K_{|order|}(x))`` for ``x > 0`` without overflow."""
    m = abs(order)
    val = sp.kve(m, x)
    safe = np.isfinite(val) & (val > 0.0) & (val < 1.0e250)
    out = np.empty_like(x, dtype=np.float64)
    if np.any(safe):
        out[safe] = np.log(val[safe])
    if np.any(~safe):
        xs = x[~safe]
        if m == 0:
            small = xs < 1.0
            out_unsafe = np.empty_like(xs, dtype=np.float64)
            if np.any(small):
                x_sm = xs[small]
                t_sm = 0.25 * x_sm * x_sm
                k0_sm = (
                    -(np.log(0.5 * x_sm) + float(np.euler_gamma)) * (1.0 + t_sm) + t_sm
                )
                out_unsafe[small] = np.log(k0_sm) + x_sm
            if np.any(~small):
                x_lg = xs[~small]
                out_unsafe[~small] = 0.5 * (
                    math.log(0.5 * math.pi) - np.log(x_lg)
                ) - 1.0 / (8.0 * x_lg)
            out[~safe] = out_unsafe
        else:
            t = 0.25 * xs * xs
            series = np.ones_like(xs)
            term = np.ones_like(xs)
            for j in range(1, min(m, 14)):
                term = -term * t / float(j * (m - j))
                series = series + term
            out[~safe] = (
                math.lgamma(m)
                - math.log(2.0)
                - m * np.log(0.5 * xs)
                + np.log(series)
                + xs
            )
    return out


def _tube_k_quadrature(n_k: int, /) -> tuple[np.ndarray, np.ndarray]:
    """Build two-panel Gauss-Legendre rule on ``k in (0, inf)`` resolving ``log k``."""
    n1 = max(8, n_k // 3)
    n2 = n_k - n1
    t1, w1 = np.polynomial.legendre.leggauss(n1)
    s_lo = -24.0
    s_hi = math.log(0.6)
    s = 0.5 * (s_hi - s_lo) * t1 + 0.5 * (s_hi + s_lo)
    ds = 0.5 * (s_hi - s_lo) * w1
    k1 = np.exp(s)
    dk1 = k1 * ds

    t2, w2 = np.polynomial.legendre.leggauss(n2)
    u2 = 0.5 * (t2 + 1.0)
    du2 = 0.5 * w2
    scale = 4.0
    k2 = 0.6 + scale * u2 / (1.0 - u2)
    dk2 = du2 * scale / ((1.0 - u2) ** 2)
    return np.concatenate((k1, k2)), np.concatenate((dk1, dk2))


def _precompute_unit_wall_bessel(
    ks: np.ndarray, n_max: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute ``log_ive(m, ks)`` and ``log_kve(m, ks)`` for ``m = 0..n_max+2``."""
    max_order = n_max + 2
    log_i1 = np.empty((max_order + 1, ks.size), dtype=np.float64)
    log_k1 = np.empty((max_order + 1, ks.size), dtype=np.float64)
    for m in range(max_order + 1):
        log_i1[m] = _log_ive_host(m, ks)
        log_k1[m] = _log_kve_host(m, ks)
    return log_i1, log_k1


def _precompute_radial_log_ive(
    ks: np.ndarray, rho: float, max_order: int, /
) -> np.ndarray | None:
    """Precompute ``log_ive(m, ks * rho)`` for ``m = 0..max_order`` when ``rho > 0``."""
    if rho <= 0.0:
        return None
    out = np.empty((max_order + 1, ks.size), dtype=np.float64)
    x = ks * rho
    for m in range(max_order + 1):
        out[m] = _log_ive_host(m, x)
    return out


def _ik_from_tables(
    a: int,
    b: int,
    ks: np.ndarray,
    r0: float,
    log_i_r0: np.ndarray | None,
    log_k1: np.ndarray,
    /,
) -> np.ndarray:
    """Compute ``I_{|a|}(k r0) * K_{|b|}(k)`` from precomputed log-Bessel tables."""
    a_abs = abs(a)
    b_abs = abs(b)
    if log_i_r0 is None:
        if a_abs != 0:
            return np.zeros_like(ks)
        return np.exp(log_k1[b_abs] - ks)
    return np.exp(log_i_r0[a_abs] + log_k1[b_abs] - ks * (1.0 - r0))


def _free_space_wall_modes(
    ks: np.ndarray,
    n: int,
    r0: float,
    log_i_r0: np.ndarray | None,
    log_k1: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Fourier-Bessel free-space velocity modes at ``r = 1``."""

    def ik(a: int, b: int) -> np.ndarray:
        return _ik_from_tables(a, b, ks, r0, log_i_r0, log_k1)

    up_fp = 2.0 * ks * ik(n - 1, n) - 2.0 * ks * r0 * ik(n, n + 1)
    um_fp = (
        4.0 * ik(n - 1, n - 1)
        + 2.0 * ks * ik(n - 1, n - 2)
        - 2.0 * ks * r0 * ik(n, n - 1)
    )
    uz_fp = -2.0j * ks * ik(n - 1, n - 1) + 2.0j * ks * r0 * ik(n, n)

    up_fm = (
        4.0 * ik(n + 1, n + 1)
        + 2.0 * ks * ik(n + 1, n + 2)
        - 2.0 * ks * r0 * ik(n, n + 1)
    )
    um_fm = 2.0 * ks * ik(n + 1, n) - 2.0 * ks * r0 * ik(n, n - 1)
    uz_fm = -2.0j * ks * ik(n + 1, n + 1) + 2.0j * ks * r0 * ik(n, n)

    up_x = 0.5 * (up_fp + up_fm)
    um_x = 0.5 * (um_fp + um_fm)
    uz_x = 0.5 * (uz_fp + uz_fm)

    up_y = -0.5j * (up_fp - up_fm)
    um_y = -0.5j * (um_fp - um_fm)
    uz_y = -0.5j * (uz_fp - uz_fm)

    # Cancellation-free axial-force Fourier derivatives d/dk [k I_n(k r0) K_m(k)]:
    m_abs = abs(n)
    dk_inc = ks * r0 * ik(m_abs + 1, m_abs + 1) - ks * ik(m_abs, m_abs)
    dk_same = (
        ik(m_abs, m_abs) + ks * r0 * ik(m_abs + 1, m_abs) - ks * ik(m_abs, m_abs - 1)
    )
    if m_abs == 0:
        dk_dec = dk_inc
    else:
        dk_dec = ks * r0 * ik(m_abs - 1, m_abs - 1) - ks * ik(m_abs, m_abs)

    if n >= 0:
        up_z = 2.0j * dk_inc
        um_z = 2.0j * dk_dec
    else:
        up_z = 2.0j * dk_dec
        um_z = 2.0j * dk_inc
    uz_z = 2.0 * ik(m_abs, m_abs) + 2.0 * dk_same

    up_free = np.stack((up_x, up_y, up_z), axis=-1)
    um_free = np.stack((um_x, um_y, um_z), axis=-1)
    uz_free = np.stack((uz_x, uz_y, uz_z), axis=-1)
    return up_free, um_free, uz_free


def _solve_tube_mode(
    ks: np.ndarray,
    n: int,
    r0: float,
    log_i_r0: np.ndarray | None,
    log_i1: np.ndarray,
    log_k1: np.ndarray,
    /,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Solve wall-normalized Liron-Shahar mode coefficients for one ``(n, r0)``."""
    up_free, um_free, uz_free = _free_space_wall_modes(ks, n, r0, log_i_r0, log_k1)
    m = abs(n)
    li0 = log_i1[m]
    lip = log_i1[abs(n + 1)]
    lim = log_i1[abs(n - 1)]
    kp = ks * np.exp(li0 - lip)
    km = ks * np.exp(li0 - lim)

    if m == 0:
        denom = ks * (np.exp(log_i1[1] - log_i1[0]) - np.exp(log_i1[2] - log_i1[1]))
    else:
        denom = (
            1.0
            + ks * np.exp(log_i1[m + 1] - log_i1[m])
            - 0.5 * ks * np.exp(log_i1[m + 2] - log_i1[m + 1])
            - 0.5 * ks * np.exp(log_i1[m] - log_i1[m - 1])
        )

    rhs_c = (
        (1.0j * ks)[:, None] * uz_free
        + (0.5 * kp)[:, None] * up_free
        + (0.5 * km)[:, None] * um_free
    )
    c_hat = rhs_c / denom[:, None]
    ap_hat = -up_free - c_hat
    am_hat = -um_free - c_hat
    return ap_hat, am_hat, c_hat, kp, km, up_free, um_free


def _evaluate_tube_mode_at_radius(
    ks: np.ndarray,
    n: int,
    r: float,
    log_i_r: np.ndarray | None,
    log_i1: np.ndarray,
    mode_sol: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cylindrical velocity and pressure mode ``(u_r, u_th, u_z, p)`` at ``r``."""
    ap_hat, am_hat, c_hat, kp, km, up_free, um_free = mode_sol
    m = abs(n)
    np_abs = abs(n + 1)
    nm_abs = abs(n - 1)
    li0_k = log_i1[m]

    if log_i_r is None:
        rp = (np.exp(-log_i1[0] - ks) if np_abs == 0 else np.zeros_like(ks))[:, None]
        rm = (np.exp(-log_i1[0] - ks) if nm_abs == 0 else np.zeros_like(ks))[:, None]
        r0_b = (np.exp(-log_i1[0] - ks) if m == 0 else np.zeros_like(ks))[:, None]
        i0p_over_i0k = (0.5 * np.exp(-li0_k - ks) if m == 1 else np.zeros_like(ks))[
            :, None
        ]
    else:
        decay = ks * (1.0 - r)
        rp = np.exp(log_i_r[np_abs] - log_i1[np_abs] - decay)[:, None]
        rm = np.exp(log_i_r[nm_abs] - log_i1[nm_abs] - decay)[:, None]
        r0_b = np.exp(log_i_r[m] - li0_k - decay)[:, None]
        t_m = np.exp(log_i_r[nm_abs] - li0_k - decay)
        t_p = np.exp(log_i_r[np_abs] - li0_k - decay)
        i0p_over_i0k = (0.5 * (t_m + t_p))[:, None]

    up = ap_hat * rp + c_hat * (r * r0_b)
    um = am_hat * rm + c_hat * (r * r0_b)

    if m == 0:
        c_r0_coeff = (-np.exp(log_i1[2] - log_i1[1]))[:, None]
    else:
        c_r0_coeff = (
            float(1 - m) / ks
            - 0.5 * np.exp(log_i1[m + 2] - log_i1[m + 1])
            - 0.5 * np.exp(log_i1[m] - log_i1[m - 1])
        )[:, None]

    inv_k = 1.0 / ks
    uz = 1.0j * (
        -0.5 * (up_free * (kp * inv_k)[:, None] + um_free * (km * inv_k)[:, None]) * r0_b
        + c_hat * (c_r0_coeff * r0_b + r * i0p_over_i0k)
    )
    p_mode = 2.0 * c_hat * r0_b
    u_r = 0.5 * (up + um)
    u_th = -0.5j * (up - um)
    return u_r, u_th, uz, p_mode


def _evaluate_tube_point_host(
    r: float,
    theta: float,
    z: float,
    r0: float,
    ks: np.ndarray,
    dks: np.ndarray,
    log_i1: np.ndarray,
    log_k1: np.ndarray,
    n_max: int,
    /,
    *,
    azimuthal_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate single-point cylindrical image tensor ``B`` and pressure ``p``."""
    max_order = n_max + 2
    log_i_r0 = _precompute_radial_log_ive(ks, r0, max_order)
    log_i_r = _precompute_radial_log_ive(ks, r, max_order)
    u_k = np.zeros((3, ks.size, 3), dtype=np.complex128)
    p_k = np.zeros((ks.size, 3), dtype=np.complex128)
    for n in range(-n_max, n_max + 1):
        sol = _solve_tube_mode(ks, n, r0, log_i_r0, log_i1, log_k1)
        u_r, u_th, uz, pm = _evaluate_tube_mode_at_radius(ks, n, r, log_i_r, log_i1, sol)
        phase = complex(math.cos(n * theta), math.sin(n * theta))
        u_k[0] += phase * u_r
        u_k[1] += phase * u_th
        u_k[2] += phase * uz
        p_k += phase * pm

    ekz = np.exp(1.0j * ks * z) * dks
    inv_norm = 1.0 / (8.0 * math.pi * math.pi)
    blocks = np.real(np.matmul(ekz[None, :], u_k))[:, 0, :] * inv_norm
    pressure = np.real(ekz @ p_k) * inv_norm
    if azimuthal_sign != 1.0:
        blocks[:, 1] *= azimuthal_sign
    return blocks, pressure


def _free_stokeslet_unit_host(x: np.ndarray, y: np.ndarray, /) -> np.ndarray:
    diff = x - y
    r2 = float(np.dot(diff, diff))
    r = math.sqrt(r2)
    return (np.eye(3, dtype=np.float64) / r + np.outer(diff, diff) / (r2 * r)) / (
        8.0 * math.pi
    )


def _cyl_rotation_host(angle: float, /) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.asarray(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


@final
class TubeWallTableVerificationReport(StrictModule, NonTrainableState):
    """Independent PDE, no-slip, and reciprocity verification report for tube tables."""

    passed: bool = eqx.field(static=True)
    wall_noslip_residual_radial: float = eqx.field(static=True)
    wall_noslip_residual_azimuthal: float = eqx.field(static=True)
    wall_noslip_residual_axial: float = eqx.field(static=True)
    reciprocity_residual: float = eqx.field(static=True)
    divergence_residual_radial: float = eqx.field(static=True)
    divergence_residual_azimuthal: float = eqx.field(static=True)
    divergence_residual_axial: float = eqx.field(static=True)
    momentum_residual_radial: float = eqx.field(static=True)
    momentum_residual_azimuthal: float = eqx.field(static=True)
    momentum_residual_axial: float = eqx.field(static=True)
    tolerance_noslip: float = eqx.field(static=True)
    tolerance_reciprocity: float = eqx.field(static=True)
    tolerance_divergence: float = eqx.field(static=True)
    tolerance_momentum: float = eqx.field(static=True)
    n_max: int = eqx.field(static=True)
    n_k: int = eqx.field(static=True)
    report_id: str = eqx.field(static=True)

    @property
    def max_wall_noslip_residual(self) -> float:
        return max(
            self.wall_noslip_residual_radial,
            self.wall_noslip_residual_azimuthal,
            self.wall_noslip_residual_axial,
        )

    @property
    def max_divergence_residual(self) -> float:
        return max(
            self.divergence_residual_radial,
            self.divergence_residual_azimuthal,
            self.divergence_residual_axial,
        )

    @property
    def max_momentum_residual(self) -> float:
        return max(
            self.momentum_residual_radial,
            self.momentum_residual_azimuthal,
            self.momentum_residual_axial,
        )


def _verify_tube_interior_pde(
    ks: np.ndarray,
    dks: np.ndarray,
    log_i1: np.ndarray,
    log_k1: np.ndarray,
    n_max: int,
    azimuthal_sign: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Check interior incompressibility and Stokes momentum via central FD."""
    eps = 1.0e-4
    rt, tht, zt, rs = 0.42, 0.63, 0.51, 0.37

    def eval_cart_up(pt: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
        rp = math.hypot(float(pt[0]), float(pt[1]))
        thp = math.atan2(float(pt[1]), float(pt[0]))
        b_loc, p_loc = _evaluate_tube_point_host(
            rp,
            thp,
            float(pt[2]),
            rs,
            ks,
            dks,
            log_i1,
            log_k1,
            n_max,
            azimuthal_sign=azimuthal_sign,
        )
        return _cyl_rotation_host(thp).T @ b_loc, p_loc

    p0 = np.asarray((rt * math.cos(tht), rt * math.sin(tht), zt), dtype=np.float64)
    u0, _ = eval_cart_up(p0)
    div = np.zeros((3,), dtype=np.float64)
    lap = np.zeros((3, 3), dtype=np.float64)
    grad_p = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        step = np.zeros((3,), dtype=np.float64)
        step[axis] = eps
        u_plus, p_plus = eval_cart_up(p0 + step)
        u_minus, p_minus = eval_cart_up(p0 - step)
        div += (u_plus[axis] - u_minus[axis]) / (2.0 * eps)
        lap += (u_plus - 2.0 * u0 + u_minus) / (eps * eps)
        grad_p[axis] = (p_plus - p_minus) / (2.0 * eps)

    div_res = np.abs(div)
    lap_scale = np.maximum(np.max(np.abs(lap), axis=0), 1.0e-12)
    mom_res = np.max(np.abs(lap - grad_p), axis=0) / lap_scale
    return div_res, mom_res


def _verify_unit_tube_solver(
    ks: np.ndarray,
    dks: np.ndarray,
    log_i1: np.ndarray,
    log_k1: np.ndarray,
    *,
    n_max: int,
    n_k: int,
    azimuthal_sign: float = 1.0,
) -> TubeWallTableVerificationReport:
    """Verify wall no-slip, reciprocity, incompressibility, and Stokes momentum."""
    wall_res = np.zeros((3,), dtype=np.float64)
    for r0, theta, z in ((0.0, 0.41, 0.55), (0.35, 0.73, 0.62)):
        b_img, _ = _evaluate_tube_point_host(
            1.0,
            theta,
            z,
            r0,
            ks,
            dks,
            log_i1,
            log_k1,
            n_max,
            azimuthal_sign=azimuthal_sign,
        )
        x_wall = np.asarray((math.cos(theta), math.sin(theta), z), dtype=np.float64)
        y_src = np.asarray((r0, 0.0, 0.0), dtype=np.float64)
        b_free = _cyl_rotation_host(theta) @ _free_stokeslet_unit_host(x_wall, y_src)
        wall_res = np.maximum(wall_res, np.max(np.abs(b_free + b_img), axis=0))

    r1, r2, dphi, dz = 0.35, 0.52, 0.85, 0.41
    b12, _ = _evaluate_tube_point_host(
        r1, dphi, dz, r2, ks, dks, log_i1, log_k1, n_max, azimuthal_sign=azimuthal_sign
    )
    b21, _ = _evaluate_tube_point_host(
        r2, -dphi, -dz, r1, ks, dks, log_i1, log_k1, n_max, azimuthal_sign=azimuthal_sign
    )
    rot1 = _cyl_rotation_host(dphi)
    reciprocity_res = float(np.max(np.abs(rot1.T @ b12 - (b21 @ rot1).T)))

    div_res, mom_res = _verify_tube_interior_pde(
        ks, dks, log_i1, log_k1, n_max, azimuthal_sign
    )
    tol_noslip = 1.0e-3 if n_max < 14 or n_k < 40 else 1.0e-5
    tol_recip, tol_div, tol_mom = 1.0e-6, 1.0e-5, 1.0e-4

    passed = bool(
        np.all(np.isfinite(wall_res))
        and math.isfinite(reciprocity_res)
        and np.all(np.isfinite(div_res))
        and np.all(np.isfinite(mom_res))
        and float(np.max(wall_res)) <= tol_noslip
        and reciprocity_res <= tol_recip
        and float(np.max(div_res)) <= tol_div
        and float(np.max(mom_res)) <= tol_mom
    )
    report = TubeWallTableVerificationReport(
        passed=passed,
        wall_noslip_residual_radial=float(wall_res[0]),
        wall_noslip_residual_azimuthal=float(wall_res[1]),
        wall_noslip_residual_axial=float(wall_res[2]),
        reciprocity_residual=reciprocity_res,
        divergence_residual_radial=float(div_res[0]),
        divergence_residual_azimuthal=float(div_res[1]),
        divergence_residual_axial=float(div_res[2]),
        momentum_residual_radial=float(mom_res[0]),
        momentum_residual_azimuthal=float(mom_res[1]),
        momentum_residual_axial=float(mom_res[2]),
        tolerance_noslip=tol_noslip,
        tolerance_reciprocity=tol_recip,
        tolerance_divergence=tol_div,
        tolerance_momentum=tol_mom,
        n_max=n_max,
        n_k=n_k,
        report_id=canonical_fingerprint(
            {
                "kind": "tube-wall-table-verification-report",
                "passed": passed,
                "n_max": n_max,
                "n_k": n_k,
                "wall_res": tuple(float(v) for v in wall_res),
                "reciprocity": reciprocity_res,
                "div_res": tuple(float(v) for v in div_res),
                "mom_res": tuple(float(v) for v in mom_res),
            }
        ),
    )
    if not passed:
        raise ValueError(
            "Unit-tube Liron-Shahar verification failed: "
            f"wall_noslip(r,phi,z)=({wall_res[0]:.3e}, {wall_res[1]:.3e}, {wall_res[2]:.3e}) "
            f"[tol={tol_noslip:.1e}], "
            f"reciprocity={reciprocity_res:.3e} [tol={tol_recip:.1e}], "
            f"divergence(r,phi,z)=({div_res[0]:.3e}, {div_res[1]:.3e}, {div_res[2]:.3e}) "
            f"[tol={tol_div:.1e}], "
            f"momentum_rel(r,phi,z)=({mom_res[0]:.3e}, {mom_res[1]:.3e}, {mom_res[2]:.3e}) "
            f"[tol={tol_mom:.1e}]."
        )
    return report


def _validate_tube_table_knots(
    rho_knots: ConvertibleToArray,
    dphi_knots: ConvertibleToArray,
    dz_knots: ConvertibleToArray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho = as_host_array(rho_knots, HostFloat64[_KnotDim], "rho_knots")
    dphi = as_host_array(dphi_knots, HostFloat64[_KnotDim], "dphi_knots")
    dz = as_host_array(dz_knots, HostFloat64[_KnotDim], "dz_knots")
    for name, arr in (("rho_knots", rho), ("dphi_knots", dphi), ("dz_knots", dz)):
        if arr.size < 2 or not np.all(np.isfinite(arr)) or np.any(np.diff(arr) <= 0.0):
            raise ValueError(
                f"{name} must be strictly increasing finite knots (size >= 2)."
            )
    if float(rho[0]) < 0.0 or float(rho[-1]) >= 1.0:
        raise ValueError(
            "rho_knots must satisfy 0.0 <= rho_knots[0] < rho_knots[-1] < 1.0."
        )
    if abs(float(dphi[0])) > 1.0e-12 or abs(float(dphi[-1]) - math.pi) > 1.0e-12:
        raise ValueError("dphi_knots must span [0.0, pi].")
    if abs(float(dz[0])) > 1.0e-12 or float(dz[-1]) <= 0.0:
        raise ValueError("dz_knots must start at 0.0 and end strictly positive.")
    return rho, dphi, dz


def _assemble_unit_tube_source_frame_grid(
    rho: np.ndarray,
    dphi: np.ndarray,
    dz: np.ndarray,
    ks: np.ndarray,
    dks: np.ndarray,
    log_i1: np.ndarray,
    log_k1: np.ndarray,
    n_max: int,
    /,
) -> np.ndarray:
    """Assemble ``H(rho_t, rho_s, dphi, dz)`` in source cylindrical frame."""
    nr = rho.size
    np_count = dphi.size
    nz = dz.size
    max_order = n_max + 2
    modes = np.arange(-n_max, n_max + 1, dtype=np.int32)
    num_modes = modes.size
    # phase_n: (num_modes, np_count)
    phase_n = np.exp(1.0j * modes[:, None] * dphi[None, :])
    # ekz: (nk, nz)
    ekz = np.exp(1.0j * ks[:, None] * dz[None, :]) * dks[:, None]
    inv_norm = 1.0 / (8.0 * math.pi * math.pi)

    radial_log_i = [_precompute_radial_log_ive(ks, float(r), max_order) for r in rho]
    rot_t = np.zeros((np_count, 3, 3), dtype=np.float64)
    rot_t[:, 0, 0] = np.cos(dphi)
    rot_t[:, 0, 1] = -np.sin(dphi)
    rot_t[:, 1, 0] = np.sin(dphi)
    rot_t[:, 1, 1] = np.cos(dphi)
    rot_t[:, 2, 2] = 1.0

    table_h = np.empty((nr, nr, np_count, nz, 3, 3), dtype=np.float64)
    # Solve mode linear systems once per rho_s knot (rho_s-binning)
    for s_idx in range(nr):
        r0 = float(rho[s_idx])
        log_i_r0 = radial_log_i[s_idx]
        mode_sols = [
            _solve_tube_mode(ks, int(n), r0, log_i_r0, log_i1, log_k1) for n in modes
        ]
        for t_idx in range(nr):
            rt = float(rho[t_idx])
            log_i_rt = radial_log_i[t_idx]
            u_modes = np.empty((num_modes, ks.size, 3, 3), dtype=np.complex128)
            for m_idx, n in enumerate(modes):
                u_r, u_th, uz, _ = _evaluate_tube_mode_at_radius(
                    ks, int(n), rt, log_i_rt, log_i1, mode_sols[m_idx]
                )
                u_modes[m_idx, :, 0, :] = u_r
                u_modes[m_idx, :, 1, :] = u_th
                u_modes[m_idx, :, 2, :] = uz
            # Contract over n -> (np_count, nk, 3, 3)
            u_flat = u_modes.reshape((num_modes, ks.size * 9))
            u_phi = (phase_n.T @ u_flat).reshape((np_count, ks.size, 9))
            # Contract over k -> (np_count, nz, 3, 3)
            b_block = (
                np.real(np.matmul(np.swapaxes(u_phi, 1, 2), ekz)) * inv_norm
            )  # (np_count, 9, nz)
            b_block = np.transpose(b_block.reshape((np_count, 3, 3, nz)), (0, 3, 1, 2))
            # Rotate into source cylindrical frame: H = R(dphi)^T @ B
            h_block = np.matmul(rot_t[:, None, :, :], b_block)
            table_h[t_idx, s_idx] = h_block
    return table_h


def _enforce_exact_table_symmetries(
    table_h: np.ndarray, rho: np.ndarray, /
) -> np.ndarray:
    """Zero roundoff noise in exact odd boundary entries and verify axis invariance."""
    out = np.array(table_h, dtype=np.float64, copy=True)
    odd_dphi = _DPHI_PARITY_HOST < 0.0
    odd_dz = _DZ_PARITY_HOST < 0.0
    if float(np.max(np.abs(out[:, :, 0, :, odd_dphi]))) > 1.0e-9:
        raise ValueError("Unit-tube table violated odd dphi=0 parity symmetry.")
    if float(np.max(np.abs(out[:, :, -1, :, odd_dphi]))) > 1.0e-9:
        raise ValueError("Unit-tube table violated odd dphi=pi parity symmetry.")
    if float(np.max(np.abs(out[:, :, :, 0, odd_dz]))) > 1.0e-9:
        raise ValueError("Unit-tube table violated odd dz=0 parity symmetry.")
    out[:, :, 0, :, odd_dphi] = 0.0
    out[:, :, -1, :, odd_dphi] = 0.0
    out[:, :, :, 0, odd_dz] = 0.0
    if float(rho[0]) == 0.0:
        axis_diff = float(np.max(np.abs(out[0, :, :, :] - out[0, :, 0:1, :])))
        if axis_diff > 1.0e-8:
            raise ValueError(
                f"Unit-tube source-frame table is not angle-independent at rho_t=0 "
                f"(max diff {axis_diff:.3e})."
            )
    return out


def generate_unit_tube_stokes_table(
    *,
    rho_knots: ConvertibleToArray,
    dphi_knots: ConvertibleToArray,
    dz_knots: ConvertibleToArray,
    n_max: int = 15,
    n_k: int = 48,
    scheme: AxisInterpolationScheme = "cubic-natural",
    store_float32_values: bool = False,
    verify: bool = True,
) -> tuple[PreparedSplineTable, TubeWallTableVerificationReport]:
    """Generate and verify a unit-tube (``R=1, mu=1``) Liron-Shahar spline table."""
    rho, dphi, dz = _validate_tube_table_knots(rho_knots, dphi_knots, dz_knots)
    n_max_ = integer(n_max, "n_max")
    n_k_ = integer(n_k, "n_k")
    if n_max_ < 2:
        raise ValueError("n_max must be at least 2.")
    if n_k_ < 16:
        raise ValueError("n_k must be at least 16.")
    scheme_ = parse(scheme, AxisInterpolationScheme, "scheme")
    if scheme_ in ("log-linear", "log-cubic"):
        raise ValueError(
            "Unit-tube Stokes table knots include 0.0 and require a non-log scheme."
        )
    if not isinstance(store_float32_values, bool):
        raise TypeError("store_float32_values must be a bool.")
    if not isinstance(verify, bool):
        raise TypeError("verify must be a bool.")

    ks, dks = _tube_k_quadrature(n_k_)
    log_i1, log_k1 = _precompute_unit_wall_bessel(ks, n_max_)

    if verify:
        report = _verify_unit_tube_solver(ks, dks, log_i1, log_k1, n_max=n_max_, n_k=n_k_)
    else:
        report = TubeWallTableVerificationReport(
            passed=False,
            wall_noslip_residual_radial=math.nan,
            wall_noslip_residual_azimuthal=math.nan,
            wall_noslip_residual_axial=math.nan,
            reciprocity_residual=math.nan,
            divergence_residual_radial=math.nan,
            divergence_residual_azimuthal=math.nan,
            divergence_residual_axial=math.nan,
            momentum_residual_radial=math.nan,
            momentum_residual_azimuthal=math.nan,
            momentum_residual_axial=math.nan,
            tolerance_noslip=0.0,
            tolerance_reciprocity=0.0,
            tolerance_divergence=0.0,
            tolerance_momentum=0.0,
            n_max=n_max_,
            n_k=n_k_,
            report_id=canonical_fingerprint(
                {
                    "kind": "tube-wall-table-verification-skipped",
                    "n_max": n_max_,
                    "n_k": n_k_,
                }
            ),
        )

    table_h = _assemble_unit_tube_source_frame_grid(
        rho, dphi, dz, ks, dks, log_i1, log_k1, n_max_
    )
    table_h = _enforce_exact_table_symmetries(table_h, rho)

    axes = (
        SplineAxisSpec(rho, scheme=scheme_, lower_symmetry="none", upper_symmetry="none"),
        SplineAxisSpec(rho, scheme=scheme_, lower_symmetry="none", upper_symmetry="none"),
        SplineAxisSpec(
            dphi, scheme=scheme_, lower_symmetry="even", upper_symmetry="even"
        ),
        SplineAxisSpec(dz, scheme=scheme_, lower_symmetry="even", upper_symmetry="none"),
    )
    ones_mask = np.ones((3, 3), dtype=np.float64)
    lower_parity = np.stack(
        (ones_mask, ones_mask, _DPHI_PARITY_HOST, _DZ_PARITY_HOST), axis=0
    )
    upper_parity = np.stack((ones_mask, ones_mask, _DPHI_PARITY_HOST, ones_mask), axis=0)
    plan = SplineTablePlan(
        axes,
        table_h,
        lower_parity=lower_parity,
        upper_parity=upper_parity,
        value_structure="unstructured",
        store_float32_values=store_float32_values,
        recomputed_in_reverse=True,
    )
    return plan.prepare(), report


def _orthonormal_tube_frame(axis_unit: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic orthonormal transverse basis ``(e1, e2)`` for ``axis``."""
    abs_axis = np.abs(axis_unit)
    ref = np.zeros((3,), dtype=np.float64)
    ref[int(np.argmin(abs_axis))] = 1.0
    e1 = np.cross(axis_unit, ref)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(axis_unit, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def _tube_table_support_admissibility(
    table: PreparedSplineTable,
    rho_t: Array,
    rho_s: Array,
    dz_abs: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    """Compute pairwise ``(in_bounds, margin, reason_bits)`` from table axis bounds."""
    lo0, hi0 = table.axes[0].readable_bounds
    lo1, hi1 = table.axes[1].readable_bounds
    lo3, hi3 = table.axes[3].readable_bounds
    rt_lo = jnp.asarray(lo0, dtype=dtype)
    rt_hi = jnp.asarray(hi0, dtype=dtype)
    rs_lo = jnp.asarray(lo1, dtype=dtype)
    rs_hi = jnp.asarray(hi1, dtype=dtype)
    dz_lo = jnp.asarray(lo3, dtype=dtype)
    dz_hi = jnp.asarray(hi3, dtype=dtype)

    m_rt = jnp.minimum(rho_t - rt_lo, rt_hi - rho_t)
    m_rs = jnp.minimum(rho_s - rs_lo, rs_hi - rho_s)
    m_dz = jnp.minimum(dz_abs - dz_lo, dz_hi - dz_abs)

    # Symmetric support margin for both (t, s) and (s, t)
    m_rt_swap = jnp.minimum(rho_s - rt_lo, rt_hi - rho_s)
    m_rs_swap = jnp.minimum(rho_t - rs_lo, rs_hi - rho_t)
    margin_r_t = jnp.minimum(m_rt, m_rs_swap)
    margin_r_s = jnp.minimum(m_rs, m_rt_swap)
    margin = jnp.minimum(jnp.minimum(margin_r_t[:, None], margin_r_s[None, :]), m_dz)
    finite = jnp.isfinite(margin)
    in_bounds = finite & (margin >= jnp.asarray(0.0, dtype=dtype))
    reasons = reason_bits_where(in_bounds, AdmissibilityReason.OUTSIDE_SUPPORT) | (
        reason_bits_where(finite, AdmissibilityReason.NONFINITE)
    )
    return in_bounds, margin, reasons


def _project_tube_cylindrical(
    points: Array,
    center: Array,
    e1: Array,
    e2: Array,
    e3: Array,
    inv_r: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Project world points into dimensionless tube coordinates and cylindrical frame."""
    dtype = points.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    frame = jnp.stack((e1, e2, e3), axis=0)
    local = (
        jnp.matmul(
            points - center[None, :],
            frame.T,
            precision=jax.lax.Precision.HIGHEST,
        )
        * inv_r
    )
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    rho_sq = x * x + y * y
    rho = safe_norm(local[:, :2], axis=-1)
    on_axis = rho_sq == zero
    safe_rho = jnp.where(on_axis, one, rho)
    c = jnp.where(on_axis, one, x / safe_rho)
    s = jnp.where(on_axis, zero, y / safe_rho)
    rot = jnp.stack(
        (
            c[:, None] * e1[None, :] + s[:, None] * e2[None, :],
            -s[:, None] * e1[None, :] + c[:, None] * e2[None, :],
            jnp.broadcast_to(e3[None, :], (points.shape[0], 3)),
        ),
        axis=1,
    )
    return x, y, z, rho, rho_sq, c, s, rot


def _eval_tube_h_polar(
    table: PreparedSplineTable,
    rho_t_1d: Array,
    rho_s_1d: Array,
    u_t: Array,
    v_t: Array,
    dz_raw: Array,
    /,
) -> Array:
    """Evaluate signed source-frame tensor ``H(t, s)`` with pre-located radial axes."""
    dtype = u_t.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    loc_rt = table.locate_axis(0, rho_t_1d[:, None])
    loc_rs = table.locate_axis(1, rho_s_1d[None, :])

    rho_pair = safe_norm(jnp.stack((u_t, v_t), axis=-1), axis=-1)
    on_axis = (u_t == zero) & (v_t == zero)
    safe_r = jnp.where(on_axis, one, rho_pair)
    cos_d = jnp.where(on_axis, one, u_t / safe_r)
    sin_d = jnp.where(on_axis, zero, v_t / safe_r)
    dphi_raw = jnp.arctan2(sin_d, cos_d)

    neg_dphi = dphi_raw < zero
    dphi_abs = jnp.where(neg_dphi, -dphi_raw, dphi_raw)
    dphi_sign = jnp.where(neg_dphi, -one, one)

    neg_dz = dz_raw < zero
    dz_abs = jnp.where(neg_dz, -dz_raw, dz_raw)
    dz_sign = jnp.where(neg_dz, -one, one)

    loc_dphi = table.locate_axis(2, dphi_abs)
    loc_dz = table.locate_axis(3, dz_abs)
    eval_res = table.evaluate_located((loc_rt, loc_rs, loc_dphi, loc_dz))

    dphi_odd = jnp.asarray(_DPHI_PARITY_HOST < 0.0, dtype=jnp.bool_)
    dz_odd = jnp.asarray(_DZ_PARITY_HOST < 0.0, dtype=jnp.bool_)
    sign_phi = jnp.where(dphi_odd[None, None, :, :], dphi_sign[..., None, None], one)
    sign_z = jnp.where(dz_odd[None, None, :, :], dz_sign[..., None, None], one)
    return jnp.where(
        eval_res.in_bounds[..., None, None],
        eval_res.values * sign_phi * sign_z,
        zero,
    )


def _eval_tube_h_axis_radial_slope(
    table: PreparedSplineTable,
    rho_s_1d: Array,
    dz_raw: Array,
    dphi_angle: float,
    /,
) -> Array:
    """Evaluate exact ``dH/drho_t`` at ``rho_t = 0`` along ``dphi_angle``."""
    dtype = dz_raw.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nt, ns = dz_raw.shape
    neg_dz = dz_raw < zero
    dz_abs = jnp.where(neg_dz, -dz_raw, dz_raw)
    dz_sign = jnp.where(neg_dz, -one, one)

    def _at_rho(rho_val: Array, /) -> Array:
        loc_rt = table.locate_axis(0, jnp.broadcast_to(rho_val, (nt, 1)))
        loc_rs = table.locate_axis(1, rho_s_1d[None, :])
        loc_dphi = table.locate_axis(2, jnp.full((nt, ns), dphi_angle, dtype=dtype))
        loc_dz = table.locate_axis(3, dz_abs)
        ev = table.evaluate_located((loc_rt, loc_rs, loc_dphi, loc_dz))
        dz_odd = jnp.asarray(_DZ_PARITY_HOST < 0.0, dtype=jnp.bool_)
        sign_z = jnp.where(dz_odd[None, None, :, :], dz_sign[..., None, None], one)
        return jnp.where(ev.in_bounds[..., None, None], ev.values * sign_z, zero)

    _, slope = jax.jvp(_at_rho, (zero,), (one,))
    return slope


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _eval_tube_h_smooth(
    table: PreparedSplineTable,
    rho_t_1d: Array,
    rho_s_1d: Array,
    u_t: Array,
    v_t: Array,
    dz_raw: Array,
    /,
) -> Array:
    """Smoothly evaluate source-frame ``H(t, s)`` with exact on-axis JVP/VJP."""
    return _eval_tube_h_polar(table, rho_t_1d, rho_s_1d, u_t, v_t, dz_raw)


@_eval_tube_h_smooth.defjvp
def _eval_tube_h_smooth_jvp(
    table: PreparedSplineTable,
    primals: tuple[Array, Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array, Array],
) -> tuple[Array, Array]:
    rho_t_1d, rho_s_1d, u_t, v_t, dz_raw = primals
    t_rt, t_rs, t_u, t_v, t_dz = tangents
    zero = jnp.asarray(0.0, dtype=u_t.dtype)

    def _polar_val(rt: Array, rs: Array, u: Array, v: Array, dz: Array, /) -> Array:
        return _eval_tube_h_polar(table, rt, rs, u, v, dz)

    primal_out, polar_tangent = jax.jvp(
        _polar_val,
        (rho_t_1d, rho_s_1d, u_t, v_t, dz_raw),
        (t_rt, t_rs, t_u, t_v, t_dz),
    )

    on_axis = (u_t == zero) & (v_t == zero)
    half = jnp.asarray(0.5, dtype=u_t.dtype)
    dphi_parity = jnp.asarray(_DPHI_PARITY_HOST, dtype=u_t.dtype)[None, None, :, :]
    slope_0 = _eval_tube_h_axis_radial_slope(table, rho_s_1d, dz_raw, 0.0)
    slope_pi = _eval_tube_h_axis_radial_slope(table, rho_s_1d, dz_raw, math.pi)
    slope_half_pi = _eval_tube_h_axis_radial_slope(table, rho_s_1d, dz_raw, 0.5 * math.pi)
    dh_du = half * (slope_0 - slope_pi)
    dh_dv = half * (slope_half_pi - dphi_parity * slope_half_pi)
    _, rs_dz_tangent = jax.jvp(
        lambda rs, dz: _polar_val(
            jnp.zeros_like(rho_t_1d),
            rs,
            jnp.zeros_like(u_t),
            jnp.zeros_like(v_t),
            dz,
        ),
        (rho_s_1d, dz_raw),
        (t_rs, t_dz),
    )
    axis_tangent = (
        t_u[..., None, None] * dh_du + t_v[..., None, None] * dh_dv + rs_dz_tangent
    )
    tangent_out = jnp.where(on_axis[..., None, None], axis_tangent, polar_tangent)
    return primal_out, tangent_out


def _eval_tube_h_smooth_chunked(
    table: PreparedSplineTable,
    rho_t_1d: Array,
    rho_s_1d: Array,
    u_t: Array,
    v_t: Array,
    dz_raw: Array,
    /,
) -> Array:
    """Chunk target rows through ``_eval_tube_h_smooth`` to respect route budgets."""
    n_t = rho_t_1d.shape[0]
    n_s = rho_s_1d.shape[0]
    routes_per_pair = math.prod(spec.stencil_width for spec in table.axes)
    max_pairs = min(
        16384, max(1, table.resources.maximum_routes // max(1, 2 * routes_per_pair))
    )
    if n_t * n_s <= max_pairs:
        return _eval_tube_h_smooth(table, rho_t_1d, rho_s_1d, u_t, v_t, dz_raw)
    row_chunk = max(1, min(n_t, max_pairs // max(n_s, 1)))
    num_chunks = (n_t + row_chunk - 1) // row_chunk
    padded_t = num_chunks * row_chunk
    pad_len = padded_t - n_t
    if pad_len > 0:
        rho_t_pad = jnp.concatenate(
            (rho_t_1d, jnp.broadcast_to(rho_t_1d[-1:], (pad_len,))), axis=0
        )
        u_pad = jnp.concatenate(
            (u_t, jnp.broadcast_to(u_t[-1:, :], (pad_len, n_s))), axis=0
        )
        v_pad = jnp.concatenate(
            (v_t, jnp.broadcast_to(v_t[-1:, :], (pad_len, n_s))), axis=0
        )
        dz_pad = jnp.concatenate(
            (dz_raw, jnp.broadcast_to(dz_raw[-1:, :], (pad_len, n_s))), axis=0
        )
    else:
        rho_t_pad, u_pad, v_pad, dz_pad = rho_t_1d, u_t, v_t, dz_raw

    xs = (
        rho_t_pad.reshape((num_chunks, row_chunk)),
        u_pad.reshape((num_chunks, row_chunk, n_s)),
        v_pad.reshape((num_chunks, row_chunk, n_s)),
        dz_pad.reshape((num_chunks, row_chunk, n_s)),
    )

    def _scan_body(
        _: None, chunk: tuple[Array, Array, Array, Array]
    ) -> tuple[None, Array]:
        rt_c, u_c, v_c, dz_c = chunk
        return None, _eval_tube_h_smooth(table, rt_c, rho_s_1d, u_c, v_c, dz_c)

    _, chunks = jax.lax.scan(_scan_body, None, xs)
    return chunks.reshape((padded_t, n_s, 3, 3))[:n_t]


@final
class CircularTubeStokesWall3D(AbstractStokesWallKernel3D):
    """Confined infinite circular-tube Stokes wall kernel backed by a spline table."""

    __strict_contract__ = True

    tube_center: Float64[_SpaceDim]
    tube_axis: Float64[_SpaceDim]
    tube_e1: Float64[_SpaceDim]
    tube_e2: Float64[_SpaceDim]
    tube_radius: Float64[Scalar]
    table: PreparedSplineTable
    wall_id: str = eqx.field(static=True)
    is_free_space: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        tube_center: ConvertibleToArray,
        tube_axis: ConvertibleToArray,
        tube_radius: ArrayLike,
        /,
        *,
        table: PreparedSplineTable,
    ) -> None:
        center_host = as_host_array(tube_center, HostFloat64[_SpaceDim], "tube_center")
        if center_host.shape != (3,) or not np.all(np.isfinite(center_host)):
            raise ValueError("tube_center must be a finite three-vector.")
        axis_host = as_host_array(tube_axis, HostFloat64[_SpaceDim], "tube_axis")
        if axis_host.shape != (3,) or not np.all(np.isfinite(axis_host)):
            raise ValueError("tube_axis must be a finite three-vector.")
        axis_norm = float(np.linalg.norm(axis_host))
        if not math.isfinite(axis_norm) or axis_norm <= 0.0:
            raise ValueError("tube_axis must have positive length.")
        unit_axis = axis_host / axis_norm
        e1_host, e2_host = _orthonormal_tube_frame(unit_axis)

        radius_host = np.asarray(tube_radius, dtype=np.float64)
        if (
            radius_host.shape != ()
            or not math.isfinite(float(radius_host))
            or float(radius_host) <= 0.0
        ):
            raise ValueError("tube_radius must be a finite positive scalar.")

        if table.ndim != 4 or table.value_shape != (3, 3):
            raise ValueError(
                "CircularTubeStokesWall3D requires a 4-D PreparedSplineTable with "
                f"value_shape (3, 3); got ndim={table.ndim}, "
                f"value_shape={table.value_shape}."
            )

        self.tube_center = jnp.asarray(center_host, dtype=jnp.float64)
        self.tube_axis = jnp.asarray(unit_axis, dtype=jnp.float64)
        self.tube_e1 = jnp.asarray(e1_host, dtype=jnp.float64)
        self.tube_e2 = jnp.asarray(e2_host, dtype=jnp.float64)
        self.tube_radius = jnp.asarray(float(radius_host), dtype=jnp.float64)
        self.table = table
        self.is_free_space = False
        self.wall_id = canonical_fingerprint(
            {
                "kind": "circular-tube-stokes-wall-3d",
                "tube_center": array_tree_fingerprint(self.tube_center),
                "tube_axis": array_tree_fingerprint(self.tube_axis),
                "tube_radius": float(radius_host),
                "table_plan_id": table.plan_id,
            }
        )

    def image_blocks(
        self,
        targets: ArrayLike,
        sources: ArrayLike,
        viscosity: ArrayLike,
        /,
    ) -> tuple[Array, AdmissibilityHeader]:
        targets_raw = _validate_point_batch(targets, "targets")
        sources_raw = _validate_point_batch(sources, "sources")
        mu_raw = _validate_scalar_viscosity(viscosity)
        dtype = _promoted_real_dtype(
            targets_raw,
            sources_raw,
            mu_raw,
            self.tube_center,
            self.tube_axis,
            self.tube_radius,
        )
        targets_arr = targets_raw.astype(dtype)
        sources_arr = sources_raw.astype(dtype)
        mu = mu_raw.astype(dtype)
        center = self.tube_center.astype(dtype)
        e1 = self.tube_e1.astype(dtype)
        e2 = self.tube_e2.astype(dtype)
        e3 = self.tube_axis.astype(dtype)
        inv_r = jnp.asarray(1.0, dtype=dtype) / self.tube_radius.astype(dtype)

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)

        xt, yt, zt, rho_t, rho_t_sq, ct, st, rot_t = _project_tube_cylindrical(
            targets_arr, center, e1, e2, e3, inv_r
        )
        xs, ys, zs, rho_s, rho_s_sq, cs, ss, rot_s = _project_tube_cylindrical(
            sources_arr, center, e1, e2, e3, inv_r
        )

        denom = rho_t_sq[:, None] + rho_s_sq[None, :]
        both_on_axis = denom == zero

        u_ts = xt[:, None] * cs[None, :] + yt[:, None] * ss[None, :]
        v_ts = -xt[:, None] * ss[None, :] + yt[:, None] * cs[None, :]
        dz_ts = zt[:, None] - zs[None, :]
        h_ts = _eval_tube_h_smooth_chunked(self.table, rho_t, rho_s, u_ts, v_ts, dz_ts)

        u_st = xs[:, None] * ct[None, :] + ys[:, None] * st[None, :]
        v_st = -xs[:, None] * st[None, :] + ys[:, None] * ct[None, :]
        # When both target and source lie on the tube axis, w_ts carries full
        # (x_t, y_t, z_t, z_s, frame) derivatives while w_st_t carries full
        # (x_s, y_s) derivatives; stopping dz and rot_t on the swapped branch
        # prevents doubling axial/frame tangents without halving transverse ones.
        dz_st_raw = -dz_ts.T
        dz_st = jnp.where(both_on_axis.T, jax.lax.stop_gradient(dz_st_raw), dz_st_raw)
        h_st = _eval_tube_h_smooth_chunked(self.table, rho_s, rho_t, u_st, v_st, dz_st)

        rot_s_t = jnp.swapaxes(rot_s, -1, -2)
        w_ts = jnp.matmul(
            jnp.matmul(rot_s_t[None, :, :, :], h_ts, precision=jax.lax.Precision.HIGHEST),
            rot_s[None, :, :, :],
            precision=jax.lax.Precision.HIGHEST,
        )
        rot_t_pair = jnp.where(
            both_on_axis.T[..., None, None],
            jax.lax.stop_gradient(rot_t[None, :, :, :]),
            rot_t[None, :, :, :],
        )
        rot_t_pair_t = jnp.swapaxes(rot_t_pair, -1, -2)
        w_st = jnp.matmul(
            jnp.matmul(rot_t_pair_t, h_st, precision=jax.lax.Precision.HIGHEST),
            rot_t_pair,
            precision=jax.lax.Precision.HIGHEST,
        )
        w_st_t = jnp.transpose(w_st, (1, 0, 3, 2))

        safe_denom = jnp.where(both_on_axis, one, denom)
        weight = jnp.where(both_on_axis, half, rho_s_sq[None, :] / safe_denom)
        w_off = weight[..., None, None] * w_ts + (one - weight)[..., None, None] * w_st_t
        w_both = (
            w_ts
            + (w_st_t - jax.lax.stop_gradient(w_st_t))
            + half * jax.lax.stop_gradient(w_st_t - w_ts)
        )
        w_sym = jnp.where(both_on_axis[..., None, None], w_both, w_off)

        mu_positive = jnp.isfinite(mu) & (mu > zero)
        safe_mu = domain_guard(mu_positive, mu, one)
        scale = inv_r / safe_mu

        dz_abs = jnp.where(dz_ts < zero, -dz_ts, dz_ts)
        in_table, margin_table, table_reasons = _tube_table_support_admissibility(
            self.table, rho_t, rho_s, dz_abs, dtype
        )
        finite_in = (
            jnp.all(jnp.isfinite(targets_arr), axis=-1)[:, None]
            & jnp.all(jnp.isfinite(sources_arr), axis=-1)[None, :]
            & jnp.isfinite(mu)
        )
        valid_eval = in_table & mu_positive & finite_in
        blocks = jnp.where(valid_eval[..., None, None], scale * w_sym, zero)

        finite_out = finite_in & jnp.all(jnp.isfinite(blocks), axis=(-1, -2))
        margin = jnp.where(
            finite_out,
            jnp.where(mu_positive, margin_table, -one),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )
        reasons = (
            table_reasons
            | reason_bits_where(
                jnp.broadcast_to(mu_positive, margin.shape),
                AdmissibilityReason.OUTSIDE_SUPPORT,
            )
            | reason_bits_where(finite_out, AdmissibilityReason.NONFINITE)
        )
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            self.wall_id,
            "circular-tube-stokes-wall-image",
        )
        return blocks, admissibility


__all__ = [
    "AbstractStokesWallKernel3D",
    "CircularTubeStokesWall3D",
    "FreeSpaceStokesWall3D",
    "PlaneWallBlakeKernel3D",
    "TubeWallTableVerificationReport",
    "generate_unit_tube_stokes_table",
]
