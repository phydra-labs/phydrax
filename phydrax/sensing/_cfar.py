#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Device-sparse 1D/2D/cascade CFAR detection with zero host synchronization."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..typing import (
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    PRNGKey,
    Scalar,
    VariadicDim,
)


type CFARVariant = Literal["ca", "go", "so", "os"]
type CFARBoundary = Literal["clip", "circular"]
type CFARThresholdMethod = Literal["analytic", "monte-carlo"]


class CFARStatus(IntEnum):
    """Portable execution status for fixed-capacity CFAR detection."""

    SUCCESS = 0
    CAPACITY_OVERFLOW = 1
    NONFINITE_INPUT = 2


class _SlotDim(Dim):
    """Fixed-capacity sparse detection slot count."""


class _AxisDim(Dim):
    """Coordinate rank of each detection index (1 for 1D, 2 for 2D)."""


class _MapDims(VariadicDim):
    """Spatial/range-Doppler map axes for optional smooth detection probabilities."""


def _bisect_monotone_decreasing(
    fn_log_pfa: object,
    target_log_pfa: float,
    /,
    *,
    low: float = 1.0e-12,
    high: float = 1.0,
) -> float:
    """Solve ``fn_log_pfa(alpha) == target_log_pfa`` for positive decreasing ``fn``."""
    # Expand upper bracket until below target.
    hi = high
    while fn_log_pfa(hi) > target_log_pfa:  # ty: ignore[call-non-callable]
        hi *= 2.0
        if hi > 1.0e12:
            return hi
    lo = low
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if fn_log_pfa(mid) > target_log_pfa:  # ty: ignore[call-non-callable]
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _log_pfa_ca_multilook(alpha: float, ref_count: int, num_looks: int, /) -> float:
    x = alpha / float(ref_count)
    ln = float(num_looks * ref_count)
    log_base = -ln * math.log1p(x)
    log_terms: list[float] = []
    log_x = math.log(max(x, 1.0e-300))
    log_1px = math.log1p(x)
    for idx in range(num_looks):
        comb = math.lgamma(ln + idx) - math.lgamma(ln) - math.lgamma(float(idx + 1))
        log_terms.append(comb + idx * (log_x - log_1px))
    max_term = max(log_terms)
    sum_exp = sum(math.exp(t - max_term) for t in log_terms)
    return log_base + max_term + math.log(sum_exp)


def _log_pfa_so_single_look(alpha: float, half_count: int, /) -> float:
    a = alpha / float(half_count)
    log_2pa = math.log(2.0 + a)
    m = float(half_count)
    log_terms: list[float] = []
    for idx in range(half_count):
        comb = math.lgamma(m + idx) - math.lgamma(m) - math.lgamma(float(idx + 1))
        log_terms.append(comb - (m + idx) * log_2pa)
    max_term = max(log_terms)
    return (
        math.log(2.0)
        + max_term
        + math.log(sum(math.exp(t - max_term) for t in log_terms))
    )


def _log_pfa_go_single_look(alpha: float, half_count: int, /) -> float:
    a = alpha / float(half_count)
    log_first = math.log(2.0) - float(half_count) * math.log1p(a)
    log_so = _log_pfa_so_single_look(alpha, half_count)
    diff = 1.0 - math.exp(min(log_so - log_first, -1.0e-15))
    return log_first + math.log(max(diff, 1.0e-300))


def _log_pfa_os_single_look(alpha: float, ref_count: int, os_rank: int, /) -> float:
    n = float(ref_count)
    k = float(os_rank)
    return (
        math.lgamma(n + 1.0)
        - math.lgamma(n - k + 1.0)
        + math.lgamma(alpha + n - k + 1.0)
        - math.lgamma(alpha + n + 1.0)
    )


def analytic_cfar_multiplier(
    variant: CFARVariant,
    false_alarm_rate: float,
    reference_count: int,
    /,
    *,
    os_rank: int | None = None,
    num_looks: int = 1,
) -> float:
    """Compute exact analytical CFAR threshold multiplier ``alpha`` for noise power."""
    resolved_variant = parse(variant, CFARVariant, "variant")
    p_fa = positive_finite_float(false_alarm_rate, "false_alarm_rate")
    if p_fa >= 1.0:
        raise ValueError("false_alarm_rate must lie strictly in (0, 1).")
    ref_n = positive_integer(reference_count, "reference_count")
    looks = positive_integer(num_looks, "num_looks")
    target = math.log(p_fa)
    match resolved_variant:
        case "ca":
            if looks == 1:
                return float(ref_n) * (p_fa ** (-1.0 / float(ref_n)) - 1.0)
            return _bisect_monotone_decreasing(
                lambda a: _log_pfa_ca_multilook(a, ref_n, looks), target
            )
        case "go":
            if looks != 1:
                raise ValueError(
                    "Analytic GO-CFAR multiplier supports num_looks=1; use threshold_method='monte-carlo' for multi-look."
                )
            half_n = max(1, ref_n // 2)
            return _bisect_monotone_decreasing(
                lambda a: _log_pfa_go_single_look(a, half_n), target
            )
        case "so":
            if looks != 1:
                raise ValueError(
                    "Analytic SO-CFAR multiplier supports num_looks=1; use threshold_method='monte-carlo' for multi-look."
                )
            half_n = max(1, ref_n // 2)
            return _bisect_monotone_decreasing(
                lambda a: _log_pfa_so_single_look(a, half_n), target
            )
        case "os":
            if looks != 1:
                raise ValueError(
                    "Analytic OS-CFAR multiplier supports num_looks=1; use threshold_method='monte-carlo' for multi-look."
                )
            rank = (
                max(1, min(ref_n, int(round(0.75 * ref_n))))
                if os_rank is None
                else positive_integer(os_rank, "os_rank")
            )
            if rank > ref_n:
                raise ValueError("os_rank must not exceed reference_count.")
            return _bisect_monotone_decreasing(
                lambda a: _log_pfa_os_single_look(a, ref_n, rank), target
            )
        case _:
            assert_never(resolved_variant)


def _calibrate_mc_multiplier(
    variant: CFARVariant,
    false_alarm_rate: float,
    reference_count: int,
    num_looks: int,
    os_rank: int,
    trials: int,
    key: PRNGKey,
    /,
    *,
    num_groups: int = 2,
) -> float:
    """Calibrate CFAR multiplier via Philox Monte Carlo on Gamma(L, 1) noise power."""
    cut_key, ref_key = jr.split(key)
    shape_looks = jnp.asarray(float(num_looks), dtype=jnp.float64)
    cut_power = jr.gamma(cut_key, shape_looks, shape=(trials,), dtype=jnp.float64)
    ref_power = jr.gamma(
        ref_key, shape_looks, shape=(trials, reference_count), dtype=jnp.float64
    )
    match variant:
        case "ca":
            noise_est = jnp.mean(ref_power, axis=-1)
        case "go" | "so":
            group_size = max(1, reference_count // num_groups)
            usable = group_size * num_groups
            grouped = jnp.mean(
                ref_power[:, :usable].reshape((trials, num_groups, group_size)),
                axis=-1,
            )
            noise_est = (
                jnp.max(grouped, axis=-1)
                if variant == "go"
                else jnp.min(grouped, axis=-1)
            )
        case "os":
            sorted_ref = jnp.sort(ref_power, axis=-1)
            noise_est = sorted_ref[:, os_rank - 1]
        case _:
            assert_never(variant)
    ratios = cut_power / jnp.maximum(noise_est, jnp.asarray(1.0e-30, dtype=jnp.float64))
    return float(jnp.quantile(ratios, 1.0 - false_alarm_rate))


def _extract_power_map(data: ArrayLike, *, input_is_power: bool) -> Array:
    arr = jnp.asarray(data)
    if arr.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("CFAR input must be numeric, not bool.")
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = arr.astype(jnp.float64)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        return jnp.real(arr * jnp.conj(arr)).astype(arr.real.dtype)
    return arr if input_is_power else (arr * arr)


def _1d_reference_gather(
    power: Array,
    offsets: Array,
    boundary: CFARBoundary,
    /,
) -> tuple[Array, Array]:
    length = power.shape[0]
    idx = jnp.arange(length, dtype=jnp.int32)[:, None] + offsets[None, :]
    match boundary:
        case "circular":
            wrapped = jnp.mod(idx, length)
            return power[wrapped], jnp.ones(idx.shape, dtype=jnp.bool_)
        case "clip":
            valid = (idx >= 0) & (idx < length)
            safe = jnp.clip(idx, 0, length - 1)
            return jnp.where(
                valid, power[safe], jnp.asarray(0.0, dtype=power.dtype)
            ), valid
        case _:
            assert_never(boundary)


def _noise_estimate_1d(
    power: Array,
    variant: CFARVariant,
    guard: int,
    training: int,
    os_rank: int,
    boundary: CFARBoundary,
    /,
) -> Array:
    dtype = power.dtype
    left_offsets = -jnp.arange(guard + 1, guard + training + 1, dtype=jnp.int32)
    right_offsets = jnp.arange(guard + 1, guard + training + 1, dtype=jnp.int32)
    left_vals, left_valid = _1d_reference_gather(power, left_offsets, boundary)
    right_vals, right_valid = _1d_reference_gather(power, right_offsets, boundary)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    match variant:
        case "ca":
            total_sum = jnp.sum(left_vals, axis=-1) + jnp.sum(right_vals, axis=-1)
            total_cnt = jnp.sum(left_valid.astype(dtype), axis=-1) + jnp.sum(
                right_valid.astype(dtype), axis=-1
            )
            return total_sum / jnp.maximum(total_cnt, one)
        case "go" | "so":
            left_cnt = jnp.sum(left_valid.astype(dtype), axis=-1)
            right_cnt = jnp.sum(right_valid.astype(dtype), axis=-1)
            left_mean = jnp.sum(left_vals, axis=-1) / jnp.maximum(left_cnt, one)
            right_mean = jnp.sum(right_vals, axis=-1) / jnp.maximum(right_cnt, one)
            both = (left_cnt > zero) & (right_cnt > zero)
            combined = (
                jnp.maximum(left_mean, right_mean)
                if variant == "go"
                else jnp.minimum(left_mean, right_mean)
            )
            fallback = jnp.where(left_cnt > zero, left_mean, right_mean)
            return jnp.where(both, combined, fallback)
        case "os":
            vals = jnp.concatenate((left_vals, right_vals), axis=-1)
            valid = jnp.concatenate((left_valid, right_valid), axis=-1)
            inf_val = jnp.asarray(math.inf, dtype=dtype)
            sorted_vals = jnp.sort(jnp.where(valid, vals, inf_val), axis=-1)
            valid_cnt = jnp.sum(valid, axis=-1, dtype=jnp.int32)
            full_n = 2 * training
            scaled_idx = jnp.rint(
                jnp.asarray(float(os_rank - 1), dtype=dtype)
                * jnp.maximum(valid_cnt - 1, 0).astype(dtype)
                / jnp.asarray(float(max(full_n - 1, 1)), dtype=dtype)
            ).astype(jnp.int32)
            idx = jnp.clip(scaled_idx, 0, jnp.maximum(valid_cnt - 1, 0))
            return jnp.take_along_axis(sorted_vals, idx[:, None], axis=-1)[:, 0]
        case _:
            assert_never(variant)


def _2d_annulus_offsets(
    guard: tuple[int, int], training: tuple[int, int], /
) -> tuple[Array, Array, Array]:
    """Return ``(dr, dc, quadrant_id)`` for every reference cell in a 2D annulus."""
    gr, gc = guard
    tr, tc = training
    hr, hc = gr + tr, gc + tc
    dr_list: list[int] = []
    dc_list: list[int] = []
    quad_list: list[int] = []
    for dr in range(-hr, hr + 1):
        for dc in range(-hc, hc + 1):
            if abs(dr) <= gr and abs(dc) <= gc:
                continue
            dr_list.append(dr)
            dc_list.append(dc)
            quad_list.append((0 if dr < 0 else 2) + (0 if dc < 0 else 1))
    return (
        jnp.asarray(dr_list, dtype=jnp.int32),
        jnp.asarray(dc_list, dtype=jnp.int32),
        jnp.asarray(quad_list, dtype=jnp.int32),
    )


def _noise_estimate_2d(
    power: Array,
    variant: CFARVariant,
    guard: tuple[int, int],
    training: tuple[int, int],
    os_rank: int,
    boundary: CFARBoundary,
    /,
) -> Array:
    rows, cols = power.shape
    dtype = power.dtype
    dr, dc, quad = _2d_annulus_offsets(guard, training)
    rr = jnp.arange(rows, dtype=jnp.int32)[:, None, None] + dr[None, None, :]
    cc = jnp.arange(cols, dtype=jnp.int32)[None, :, None] + dc[None, None, :]
    match boundary:
        case "circular":
            rr_safe = jnp.mod(rr, rows)
            cc_safe = jnp.mod(cc, cols)
            valid = jnp.ones((rows, cols, dr.shape[0]), dtype=jnp.bool_)
            vals = power[rr_safe, cc_safe]
        case "clip":
            valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
            rr_safe = jnp.clip(rr, 0, rows - 1)
            cc_safe = jnp.clip(cc, 0, cols - 1)
            vals = jnp.where(
                valid, power[rr_safe, cc_safe], jnp.asarray(0.0, dtype=dtype)
            )
        case _:
            assert_never(boundary)

    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    match variant:
        case "ca":
            cnt = jnp.sum(valid.astype(dtype), axis=-1)
            return jnp.sum(vals, axis=-1) / jnp.maximum(cnt, one)
        case "go" | "so":
            quad_means: list[Array] = []
            quad_has: list[Array] = []
            for q_id in range(4):
                q_mask = valid & (quad[None, None, :] == q_id)
                q_cnt = jnp.sum(q_mask.astype(dtype), axis=-1)
                q_sum = jnp.sum(jnp.where(q_mask, vals, zero), axis=-1)
                quad_means.append(q_sum / jnp.maximum(q_cnt, one))
                quad_has.append(q_cnt > zero)
            stacked = jnp.stack(quad_means, axis=-1)
            has_any = jnp.stack(quad_has, axis=-1)
            if variant == "go":
                sentinel = jnp.asarray(-math.inf, dtype=dtype)
                return jnp.max(jnp.where(has_any, stacked, sentinel), axis=-1)
            sentinel = jnp.asarray(math.inf, dtype=dtype)
            return jnp.min(jnp.where(has_any, stacked, sentinel), axis=-1)
        case "os":
            inf_val = jnp.asarray(math.inf, dtype=dtype)
            sorted_vals = jnp.sort(jnp.where(valid, vals, inf_val), axis=-1)
            valid_cnt = jnp.sum(valid, axis=-1, dtype=jnp.int32)
            full_n = dr.shape[0]
            scaled_idx = jnp.rint(
                jnp.asarray(float(os_rank - 1), dtype=dtype)
                * jnp.maximum(valid_cnt - 1, 0).astype(dtype)
                / jnp.asarray(float(max(full_n - 1, 1)), dtype=dtype)
            ).astype(jnp.int32)
            idx = jnp.clip(scaled_idx, 0, jnp.maximum(valid_cnt - 1, 0))
            return jnp.take_along_axis(sorted_vals, idx[..., None], axis=-1)[..., 0]
        case _:
            assert_never(variant)


def _apply_peak_suppression(power: Array, boundary: CFARBoundary, /) -> Array:
    """Return boolean mask where each cell is a local maximum in its 3-cell neighborhood."""
    dtype = power.dtype
    neg_inf = jnp.asarray(-math.inf, dtype=dtype)
    if power.ndim == 1:
        if boundary == "circular":
            left = jnp.roll(power, 1, axis=0)
            right = jnp.roll(power, -1, axis=0)
        else:
            pad = jnp.pad(power, (1, 1), constant_values=neg_inf)
            left = pad[:-2]
            right = pad[2:]
        return (power >= left) & (power >= right)
    # 2D 3x3 local maximum.
    if boundary == "circular":
        padded = jnp.pad(power, ((1, 1), (1, 1)), mode="wrap")
    else:
        padded = jnp.pad(power, ((1, 1), (1, 1)), constant_values=neg_inf)
    local_max = jax.lax.reduce_window(
        padded,
        neg_inf,
        jax.lax.max,
        window_dimensions=(3, 3),
        window_strides=(1, 1),
        padding="VALID",
    )
    return power >= local_max


def _pack_sparse_detections(
    power: Array,
    thresholds: Array,
    noise_est: Array,
    det_mask: Array,
    max_detections: int,
    finite_input: Array,
    soft_probabilities: Array | None,
    plan_id: str,
    /,
) -> SparseDetectionTable:
    """Pack arbitrary 1D/2D detection mask into fixed-capacity device-sparse table."""
    dtype = power.dtype
    flat_power = power.reshape((-1,))
    flat_thresh = thresholds.reshape((-1,))
    flat_noise = noise_est.reshape((-1,))
    flat_mask = det_mask.reshape((-1,)) & finite_input
    total_cells = flat_power.shape[0]
    cap = max_detections

    # Deterministic descending sort of active detections; inactive pushed to -inf.
    scores = jnp.where(flat_mask, flat_power, jnp.asarray(-math.inf, dtype=dtype))
    order = jnp.argsort(-scores, stable=True)
    if cap <= total_cells:
        top_flat = order[:cap]
        slot_in_range = jnp.ones((cap,), dtype=jnp.bool_)
    else:
        pad_len = cap - total_cells
        top_flat = jnp.concatenate((order, jnp.zeros((pad_len,), dtype=order.dtype)))
        slot_in_range = jnp.arange(cap, dtype=jnp.int32) < total_cells

    slot_valid = slot_in_range & flat_mask[top_flat]
    zero = jnp.asarray(0.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    slot_powers = jnp.where(slot_valid, flat_power[top_flat], zero)
    slot_thresholds = jnp.where(slot_valid, flat_thresh[top_flat], zero)
    slot_snr = jnp.where(
        slot_valid,
        flat_power[top_flat] / jnp.maximum(flat_noise[top_flat], tiny),
        zero,
    )
    coords = jnp.unravel_index(top_flat, power.shape)
    stacked_coords = jnp.stack([c.astype(jnp.int32) for c in coords], axis=-1)
    minus_one = jnp.asarray(-1, dtype=jnp.int32)
    slot_indices = jnp.where(slot_valid[:, None], stacked_coords, minus_one)

    total_det = jnp.sum(flat_mask, dtype=jnp.int32)
    valid_count = jnp.minimum(total_det, jnp.asarray(cap, dtype=jnp.int32))
    overflow = total_det > jnp.asarray(cap, dtype=jnp.int32)
    status = jnp.where(
        ~finite_input,
        jnp.asarray(int(CFARStatus.NONFINITE_INPUT), dtype=jnp.int32),
        jnp.where(
            overflow,
            jnp.asarray(int(CFARStatus.CAPACITY_OVERFLOW), dtype=jnp.int32),
            jnp.asarray(int(CFARStatus.SUCCESS), dtype=jnp.int32),
        ),
    )
    return SparseDetectionTable(
        valid_mask=slot_valid,
        valid_count=valid_count,
        total_detections=total_det,
        indices=slot_indices,
        powers=slot_powers,
        thresholds=slot_thresholds,
        snr_linear=slot_snr,
        overflow=overflow,
        status=status,
        soft_probabilities=soft_probabilities,
        plan_id=plan_id,
    )


@final
class SparseDetectionTable(StrictModule, NonTrainableState):
    """Fixed-capacity masked detection table produced without host synchronization."""

    __strict_contract__ = True

    valid_mask: Bool[_SlotDim]
    valid_count: Int32[Scalar]
    total_detections: Int32[Scalar]
    indices: Int32[_SlotDim, _AxisDim]
    powers: Float[_SlotDim]
    thresholds: Float[_SlotDim]
    snr_linear: Float[_SlotDim]
    overflow: Bool[Scalar]
    status: Int32[Scalar]
    soft_probabilities: Float[_MapDims] | None
    plan_id: Identifier = eqx.field(static=True)


def _normalize_cell_spec(
    value: int | tuple[int, int], name: str, *, allow_zero: bool
) -> tuple[int, ...]:
    validator = nonnegative_integer if allow_zero else positive_integer
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"{name} tuple must have length 2 for 2D CFAR.")
        return (validator(value[0], f"{name}[0]"), validator(value[1], f"{name}[1]"))
    return (validator(value, name),)


def _reference_cell_count(guard: tuple[int, ...], training: tuple[int, ...], /) -> int:
    if len(guard) == 1:
        return 2 * training[0]
    outer = (2 * (guard[0] + training[0]) + 1) * (2 * (guard[1] + training[1]) + 1)
    inner = (2 * guard[0] + 1) * (2 * guard[1] + 1)
    return outer - inner


@final
class CFARPlan(StrictModule, NonTrainableState):
    """Static 1D or 2D CA/GO/SO/OS-CFAR detector plan with fixed-capacity output."""

    variant: CFARVariant = eqx.field(static=True)
    guard_cells: tuple[int, ...] = eqx.field(static=True)
    training_cells: tuple[int, ...] = eqx.field(static=True)
    false_alarm_rate: float = eqx.field(static=True)
    max_detections: int = eqx.field(static=True)
    boundary: CFARBoundary = eqx.field(static=True)
    threshold_method: CFARThresholdMethod = eqx.field(static=True)
    os_rank: int = eqx.field(static=True)
    num_looks: int = eqx.field(static=True)
    peak_suppression: bool = eqx.field(static=True)
    smooth_temperature: float | None = eqx.field(static=True)
    threshold_multiplier: float = eqx.field(static=True)
    reference_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        variant: CFARVariant = "ca",
        guard_cells: int | tuple[int, int] = 2,
        training_cells: int | tuple[int, int] = 8,
        false_alarm_rate: float = 1.0e-4,
        max_detections: int = 64,
        boundary: CFARBoundary = "clip",
        threshold_method: CFARThresholdMethod = "analytic",
        os_rank: int | None = None,
        num_looks: int = 1,
        peak_suppression: bool = False,
        smooth_temperature: float | None = None,
        calibration_key: PRNGKey | None = None,
        calibration_trials: int = 8192,
    ) -> None:
        resolved_variant = parse(variant, CFARVariant, "variant")
        resolved_boundary = parse(boundary, CFARBoundary, "boundary")
        resolved_method = parse(threshold_method, CFARThresholdMethod, "threshold_method")
        guard = _normalize_cell_spec(guard_cells, "guard_cells", allow_zero=True)
        training = _normalize_cell_spec(
            training_cells, "training_cells", allow_zero=False
        )
        if len(guard) != len(training):
            raise ValueError("guard_cells and training_cells must have matching rank.")
        p_fa = positive_finite_float(false_alarm_rate, "false_alarm_rate")
        if p_fa >= 1.0:
            raise ValueError("false_alarm_rate must lie strictly in (0, 1).")
        cap = positive_integer(max_detections, "max_detections")
        looks = positive_integer(num_looks, "num_looks")
        if not isinstance(peak_suppression, bool):
            raise TypeError("peak_suppression must be a bool.")
        temp = (
            None
            if smooth_temperature is None
            else positive_finite_float(smooth_temperature, "smooth_temperature")
        )
        ref_n = _reference_cell_count(guard, training)
        rank = (
            max(1, min(ref_n, int(round(0.75 * ref_n))))
            if os_rank is None
            else positive_integer(os_rank, "os_rank")
        )
        if rank > ref_n:
            raise ValueError("os_rank must not exceed reference_count.")

        match resolved_method:
            case "analytic":
                alpha = analytic_cfar_multiplier(
                    resolved_variant, p_fa, ref_n, os_rank=rank, num_looks=looks
                )
            case "monte-carlo":
                if calibration_key is None:
                    raise ValueError(
                        "calibration_key is required when threshold_method='monte-carlo'."
                    )
                prng = parse(calibration_key, PRNGKey, "calibration_key")
                trials = positive_integer(calibration_trials, "calibration_trials")
                alpha = _calibrate_mc_multiplier(
                    resolved_variant,
                    p_fa,
                    ref_n,
                    looks,
                    rank,
                    trials,
                    prng,
                    num_groups=2 if len(guard) == 1 else 4,
                )
            case _:
                assert_never(resolved_method)

        self.variant = resolved_variant
        self.guard_cells = guard
        self.training_cells = training
        self.false_alarm_rate = p_fa
        self.max_detections = cap
        self.boundary = resolved_boundary
        self.threshold_method = resolved_method
        self.os_rank = rank
        self.num_looks = looks
        self.peak_suppression = peak_suppression
        self.smooth_temperature = temp
        self.threshold_multiplier = alpha
        self.reference_count = ref_n
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cfar-plan",
                "variant": resolved_variant,
                "guard_cells": list(guard),
                "training_cells": list(training),
                "false_alarm_rate": p_fa,
                "max_detections": cap,
                "boundary": resolved_boundary,
                "threshold_method": resolved_method,
                "os_rank": rank,
                "num_looks": looks,
                "peak_suppression": peak_suppression,
                "smooth_temperature": temp,
                "threshold_multiplier": alpha,
            }
        )

    def evaluate_map(
        self,
        data: ArrayLike,
        /,
        *,
        input_is_power: bool = True,
    ) -> tuple[Array, Array, Array, Array]:
        """Return ``(power, noise_estimate, thresholds, detection_mask)``."""
        if not isinstance(input_is_power, bool):
            raise TypeError("input_is_power must be a bool.")
        power = _extract_power_map(data, input_is_power=input_is_power)
        expected_ndim = len(self.guard_cells)
        if power.ndim != expected_ndim:
            raise ValueError(
                f"CFARPlan expects rank-{expected_ndim} input; got shape {power.shape}."
            )
        if expected_ndim == 1:
            noise_est = _noise_estimate_1d(
                power,
                self.variant,
                self.guard_cells[0],
                self.training_cells[0],
                self.os_rank,
                self.boundary,
            )
        else:
            noise_est = _noise_estimate_2d(
                power,
                self.variant,
                (self.guard_cells[0], self.guard_cells[1]),
                (self.training_cells[0], self.training_cells[1]),
                self.os_rank,
                self.boundary,
            )
        alpha = jnp.asarray(self.threshold_multiplier, dtype=power.dtype)
        thresholds = alpha * noise_est
        detected = power > thresholds
        if self.peak_suppression:
            detected = detected & _apply_peak_suppression(power, self.boundary)
        return power, noise_est, thresholds, detected

    def detect(
        self,
        data: ArrayLike,
        /,
        *,
        input_is_power: bool = True,
    ) -> SparseDetectionTable:
        """Run CFAR detection and pack hits into a fixed-capacity device-sparse table."""
        power, noise_est, thresholds, detected = self.evaluate_map(
            data, input_is_power=input_is_power
        )
        finite_input = jnp.all(jnp.isfinite(power))
        soft: Array | None = None
        if self.smooth_temperature is not None:
            temp = jnp.asarray(self.smooth_temperature, dtype=power.dtype)
            tiny = jnp.asarray(jnp.finfo(power.dtype).tiny, dtype=power.dtype)
            scale = temp * jnp.maximum(thresholds, tiny)
            soft = jax.nn.sigmoid((power - thresholds) / scale)
        return _pack_sparse_detections(
            power,
            thresholds,
            noise_est,
            detected,
            self.max_detections,
            finite_input,
            soft,
            self.plan_id,
        )


@final
class RangeDopplerCFARCascadePlan(StrictModule, NonTrainableState):
    """Two-stage orthogonal 1D CFAR cascade along Doppler then Range axes."""

    doppler_plan: CFARPlan
    range_plan: CFARPlan
    max_detections: int = eqx.field(static=True)
    peak_suppression: bool = eqx.field(static=True)
    smooth_temperature: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        doppler_plan: CFARPlan,
        range_plan: CFARPlan,
        /,
        *,
        max_detections: int = 64,
        peak_suppression: bool = False,
        smooth_temperature: float | None = None,
    ) -> None:
        if len(doppler_plan.guard_cells) != 1 or len(range_plan.guard_cells) != 1:
            raise ValueError(
                "RangeDopplerCFARCascadePlan requires two 1D CFARPlan stages."
            )
        cap = positive_integer(max_detections, "max_detections")
        if not isinstance(peak_suppression, bool):
            raise TypeError("peak_suppression must be a bool.")
        temp = (
            None
            if smooth_temperature is None
            else positive_finite_float(smooth_temperature, "smooth_temperature")
        )
        self.doppler_plan = doppler_plan
        self.range_plan = range_plan
        self.max_detections = cap
        self.peak_suppression = peak_suppression
        self.smooth_temperature = temp
        self.plan_id = canonical_fingerprint(
            {
                "kind": "range-doppler-cfar-cascade-plan",
                "doppler_plan_id": doppler_plan.plan_id,
                "range_plan_id": range_plan.plan_id,
                "max_detections": cap,
                "peak_suppression": peak_suppression,
                "smooth_temperature": temp,
            }
        )

    def detect(
        self,
        range_doppler_map: ArrayLike,
        /,
        *,
        input_is_power: bool = True,
    ) -> SparseDetectionTable:
        """Apply Doppler-axis then Range-axis 1D CFAR to a ``(range, doppler)`` map."""
        if not isinstance(input_is_power, bool):
            raise TypeError("input_is_power must be a bool.")
        power = _extract_power_map(range_doppler_map, input_is_power=input_is_power)
        if power.ndim != 2:
            raise ValueError(
                "RangeDopplerCFARCascadePlan requires a 2D (range, doppler) map."
            )
        _, noise_d, thresh_d, mask_d = jax.vmap(
            lambda row: self.doppler_plan.evaluate_map(row, input_is_power=True),
            in_axes=0,
            out_axes=0,
        )(power)
        _, noise_r, thresh_r, mask_r = jax.vmap(
            lambda col: self.range_plan.evaluate_map(col, input_is_power=True),
            in_axes=1,
            out_axes=1,
        )(power)
        detected = mask_d & mask_r
        if self.peak_suppression:
            detected = detected & _apply_peak_suppression(power, self.range_plan.boundary)
        combined_thresh = jnp.maximum(thresh_d, thresh_r)
        combined_noise = jnp.maximum(noise_d, noise_r)
        finite_input = jnp.all(jnp.isfinite(power))
        soft: Array | None = None
        if self.smooth_temperature is not None:
            temp = jnp.asarray(self.smooth_temperature, dtype=power.dtype)
            tiny = jnp.asarray(jnp.finfo(power.dtype).tiny, dtype=power.dtype)
            p_d = jax.nn.sigmoid(
                (power - thresh_d) / (temp * jnp.maximum(thresh_d, tiny))
            )
            p_r = jax.nn.sigmoid(
                (power - thresh_r) / (temp * jnp.maximum(thresh_r, tiny))
            )
            soft = p_d * p_r
        return _pack_sparse_detections(
            power,
            combined_thresh,
            combined_noise,
            detected,
            self.max_detections,
            finite_input,
            soft,
            self.plan_id,
        )


__all__ = [
    "CFARBoundary",
    "CFARPlan",
    "CFARStatus",
    "CFARThresholdMethod",
    "CFARVariant",
    "RangeDopplerCFARCascadePlan",
    "SparseDetectionTable",
    "analytic_cfar_multiplier",
]
