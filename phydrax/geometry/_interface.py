#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax.numpy as jnp
from jax import Array, lax
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._strict import StrictModule
from .._validation import positive_integer


@final
class PhaseGeometryMetrics(StrictModule):
    """Quadrature-based phase measure and centroid evidence."""

    measure: Array
    centroid: Array
    centroid_defined: Array

    def __init__(
        self,
        *,
        measure: ArrayLike,
        centroid: ArrayLike,
        centroid_defined: ArrayLike,
    ) -> None:
        self.measure = jnp.asarray(measure)
        self.centroid = jnp.asarray(centroid)
        self.centroid_defined = jnp.asarray(centroid_defined, dtype=jnp.bool_)


@final
class InterfaceDistanceMetrics(StrictModule):
    """Symmetric point-set distances between predicted and reference interfaces."""

    symmetric_mean_distance: Array
    hausdorff_distance: Array
    percentile_hausdorff_distance: Array
    interface_workspace_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        symmetric_mean_distance: ArrayLike,
        hausdorff_distance: ArrayLike,
        percentile_hausdorff_distance: ArrayLike,
        interface_workspace_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        self.interface_workspace_bytes = positive_integer(
            interface_workspace_bytes, "interface_workspace_bytes"
        )
        self.symmetric_mean_distance = jnp.asarray(symmetric_mean_distance)
        self.hausdorff_distance = jnp.asarray(hausdorff_distance)
        self.percentile_hausdorff_distance = jnp.asarray(percentile_hausdorff_distance)


def _real_array(value: ArrayLike, name: str, /) -> Array:
    values = jnp.asarray(value)
    if jnp.iscomplexobj(values):
        raise TypeError(f"{name} must be real-valued.")
    return values.astype("float64")


def _positive_width(width: float, /) -> float:
    value = float(width)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("width must be finite and positive.")
    return value


def regularized_heaviside_values(
    level_set_values: ArrayLike,
    /,
    *,
    width: float,
) -> Array:
    """Evaluate the compact cosine Heaviside regularization on real values."""

    values = _real_array(level_set_values, "level_set_values")
    width_ = _positive_width(width)
    scaled = values / width_
    interior = 0.5 * (1.0 + scaled + jnp.sin(jnp.pi * scaled) / jnp.pi)
    return jnp.where(
        values <= -width_,
        0.0,
        jnp.where(values >= width_, 1.0, interior),
    )


def regularized_delta_values(
    level_set_values: ArrayLike,
    /,
    *,
    width: float,
) -> Array:
    """Evaluate the compact derivative of the cosine Heaviside regularization."""

    values = _real_array(level_set_values, "level_set_values")
    width_ = _positive_width(width)
    scaled = values / width_
    interior = (1.0 + jnp.cos(jnp.pi * scaled)) / (2.0 * width_)
    return jnp.where(jnp.abs(values) < width_, interior, 0.0)


def _point_cloud(value: ArrayLike, name: str, /) -> Array:
    points = _real_array(value, name)
    if points.ndim < 2 or points.shape[-2] <= 0 or points.shape[-1] <= 0:
        raise ValueError(f"{name} must end in non-empty (point, coordinate) axes.")
    return points


def _point_mask_shape(
    mask: ArrayLike | None, count: int, name: str, /
) -> tuple[tuple[int, ...], Array | None]:
    if mask is None:
        return (), None
    values = jnp.asarray(mask, dtype=jnp.bool_)
    if values.ndim < 1 or values.shape[-1] != count:
        raise ValueError(f"{name} must end in a point axis of length {count}.")
    return tuple(values.shape[:-1]), values


def _broadcast_point_mask(
    mask: Array | None,
    case_shape: tuple[int, ...],
    count: int,
    /,
) -> Array:
    values = jnp.ones((count,), dtype=jnp.bool_) if mask is None else mask
    return jnp.broadcast_to(values, case_shape + (count,))


def _checked_active_points(points: Array, mask: Array, name: str, /) -> Array:
    active_finite = (~mask) | jnp.all(jnp.isfinite(points), axis=-1)
    points = eqx.error_if(
        points,
        jnp.any(~active_finite),
        f"Active {name} must be finite.",
    )
    points = eqx.error_if(
        points,
        jnp.any(jnp.sum(mask, axis=-1) == 0),
        f"Every {name} case must contain at least one active point.",
    )
    return jnp.where(mask[..., None], points, 0.0)


def _interface_tiles(
    source: Array,
    target: Array,
    chunk_size: int | None,
    target_chunk_size: int | None,
    interface_workspace_bytes: int,
) -> tuple[int, int]:
    source_count = source.shape[-2]
    target_count = target.shape[-2]
    source_tile = source_count if chunk_size is None else min(chunk_size, source_count)
    if target_chunk_size is None or chunk_size is None:
        pair_capacity = max(
            1,
            interface_workspace_bytes
            // (max(1, math.prod(source.shape[:-2])) * source.dtype.itemsize),
        )
        if chunk_size is None:
            source_tile = min(source_tile, pair_capacity)
        target_tile = (
            min(target_count, max(1, pair_capacity // source_tile))
            if target_chunk_size is None
            else min(target_chunk_size, target_count)
        )
        if chunk_size is None and target_chunk_size is not None:
            source_tile = min(source_count, max(1, pair_capacity // target_tile))
    else:
        target_tile = min(target_chunk_size, target_count)
    return source_tile, target_tile


def _directed_nearest_distances(
    source: Array,
    target: Array,
    target_mask: Array,
    /,
    *,
    chunk_size: int | None,
    target_chunk_size: int | None,
    interface_workspace_bytes: int = 2 * 1024 * 1024,
) -> Array:
    source_count = source.shape[-2]
    target_count = target.shape[-2]
    source_tile, target_tile = _interface_tiles(
        source, target, chunk_size, target_chunk_size, interface_workspace_bytes
    )
    if source_tile == source_count and target_tile == target_count:
        source_square = jnp.sum(source * source, axis=-1, keepdims=True)
        target_square = jnp.sum(target * target, axis=-1)
        cross = ein.contract("...id,...jd->...ij", source, target)
        squared = jnp.maximum(
            source_square + target_square[..., None, :] - 2.0 * cross, 0.0
        )
        squared = jnp.where(target_mask[..., None, :], squared, jnp.inf)
        return jnp.sqrt(jnp.min(squared, axis=-1))
    source_padding = (-source_count) % source_tile
    target_padding = (-target_count) % target_tile
    point_padding = [(0, 0)] * source.ndim
    point_padding[-2] = (0, source_padding)
    source = jnp.pad(source, point_padding)
    point_padding[-2] = (0, target_padding)
    target = jnp.pad(target, point_padding)
    mask_padding = [(0, 0)] * target_mask.ndim
    mask_padding[-1] = (0, target_padding)
    target_mask = jnp.pad(target_mask, mask_padding, constant_values=False)
    case_shape = source.shape[:-2]
    output = jnp.zeros(case_shape + (source_count + source_padding,), dtype=source.dtype)

    def source_body(index: Array, distances: Array) -> Array:
        start = index * source_tile
        block = lax.dynamic_slice_in_dim(source, start, source_tile, axis=-2)
        block_square = jnp.sum(block * block, axis=-1, keepdims=True)

        def target_body(target_index: Array, minima: Array) -> Array:
            target_start = target_index * target_tile
            candidates = lax.dynamic_slice_in_dim(
                target, target_start, target_tile, axis=-2
            )
            active = lax.dynamic_slice_in_dim(
                target_mask, target_start, target_tile, axis=-1
            )
            target_square = jnp.sum(candidates * candidates, axis=-1)
            cross = ein.contract("...id,...jd->...ij", block, candidates)
            squared = jnp.maximum(
                block_square + target_square[..., None, :] - 2.0 * cross, 0.0
            )
            # Padded candidates cannot displace an active target's minimum.
            squared = jnp.where(active[..., None, :], squared, jnp.inf)
            return jnp.minimum(minima, jnp.min(squared, axis=-1))

        minima = lax.fori_loop(
            0,
            (target_count + target_padding) // target_tile,
            target_body,
            jnp.full(case_shape + (source_tile,), jnp.inf, dtype=source.dtype),
        )
        return lax.dynamic_update_slice_in_dim(
            distances, jnp.sqrt(minima), start, axis=-1
        )

    output = lax.fori_loop(
        0, (source_count + source_padding) // source_tile, source_body, output
    )
    return output[..., :source_count]


def _masked_mean(values: Array, mask: Array, /) -> Array:
    count = jnp.sum(mask, axis=-1)
    return jnp.sum(jnp.where(mask, values, 0.0), axis=-1) / count


def _masked_max(values: Array, mask: Array, /) -> Array:
    return jnp.max(jnp.where(mask, values, -jnp.inf), axis=-1)


def _masked_quantile(values: Array, mask: Array, quantile: float, /) -> Array:
    ordered = jnp.sort(jnp.where(mask, values, jnp.inf), axis=-1)
    count = jnp.sum(mask, axis=-1).astype(jnp.int32)
    position = quantile * (count.astype(values.dtype) - 1.0)
    lower = jnp.floor(position).astype(jnp.int32)
    upper = jnp.ceil(position).astype(jnp.int32)
    lower_value = jnp.take_along_axis(ordered, lower[..., None], axis=-1)[..., 0]
    upper_value = jnp.take_along_axis(ordered, upper[..., None], axis=-1)[..., 0]
    fraction = position - lower.astype(position.dtype)
    return lower_value + fraction * (upper_value - lower_value)


def phase_geometry_metrics(
    phase_fraction: ArrayLike,
    coordinates: ArrayLike,
    quadrature_weights: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
) -> PhaseGeometryMetrics:
    """Measure one phase and its centroid from flattened physical quadrature.

    ``phase_fraction`` and ``quadrature_weights`` end in one point axis;
    ``coordinates`` ends in ``(point, coordinate)``. Shared arrays broadcast over
    leading cases. Active phase fractions must lie in ``[0, 1]`` and quadrature
    weights must be finite and nonnegative. A zero-measure phase has a NaN
    centroid and ``centroid_defined=False``.
    """

    fraction = _real_array(phase_fraction, "phase_fraction")
    points = _point_cloud(coordinates, "coordinates")
    weights = _real_array(quadrature_weights, "quadrature_weights")
    if fraction.ndim < 1:
        raise ValueError("phase_fraction must end in a point axis.")
    count = fraction.shape[-1]
    if points.shape[-2] != count:
        raise ValueError("coordinates and phase_fraction point counts must match.")
    if weights.ndim < 1 or weights.shape[-1] != count:
        raise ValueError("quadrature_weights must match the phase point count.")
    mask_case, mask_ = _point_mask_shape(mask, count, "mask")
    case_shape = jnp.broadcast_shapes(
        tuple(fraction.shape[:-1]),
        tuple(points.shape[:-2]),
        tuple(weights.shape[:-1]),
        mask_case,
    )
    dimension = points.shape[-1]
    fraction = jnp.broadcast_to(fraction, case_shape + (count,))
    points = jnp.broadcast_to(points, case_shape + (count, dimension))
    weights = jnp.broadcast_to(weights, case_shape + (count,))
    active = _broadcast_point_mask(mask_, case_shape, count)

    valid_fraction = (~active) | (
        jnp.isfinite(fraction) & (fraction >= 0.0) & (fraction <= 1.0)
    )
    valid_weights = (~active) | (jnp.isfinite(weights) & (weights >= 0.0))
    fraction = eqx.error_if(
        fraction,
        jnp.any(~valid_fraction),
        "Active phase fractions must be finite and lie in [0, 1].",
    )
    weights = eqx.error_if(
        weights,
        jnp.any(~valid_weights),
        "Active phase quadrature weights must be finite and nonnegative.",
    )
    safe_points = _checked_active_points(points, active, "phase coordinates")
    effective = jnp.where(active, fraction * weights, 0.0)
    measure = jnp.sum(effective, axis=-1)
    numerator = ein.contract("...n,...nd->...d", effective, safe_points)
    defined = measure > 0.0
    safe_measure = jnp.where(defined, measure, 1.0)
    centroid = numerator / safe_measure[..., None]
    centroid = jnp.where(defined[..., None], centroid, jnp.nan)
    return PhaseGeometryMetrics(
        measure=measure,
        centroid=centroid,
        centroid_defined=defined,
    )


def interface_distance_metrics(
    predicted_points: ArrayLike,
    reference_points: ArrayLike,
    /,
    *,
    predicted_mask: ArrayLike | None = None,
    reference_mask: ArrayLike | None = None,
    percentile: float = 0.95,
    chunk_size: int | None = None,
    target_chunk_size: int | None = None,
    interface_workspace_bytes: int = 2 * 1024 * 1024,
) -> InterfaceDistanceMetrics:
    """Return symmetric mean, Hausdorff, and percentile-Hausdorff distances.

    Point sets end in ``(point, coordinate)`` and may carry broadcast-compatible
    leading case axes. Masks support fixed-capacity padded point sets. The
    symmetric mean averages the two directed nearest-point means; Hausdorff
    quantities take the maximum of their two directed values. Percentiles use
    linear interpolation over active directed distances.
    ``None`` source/target chunk sizes derive tiles from
    ``interface_workspace_bytes`` (default 2 MiB), counting broadcast cases and
    dtype item size for the pair table. Full-fit sets use the dense parallel
    computation without tile loops. Explicit positive chunk sizes override the
    respective automatic tile; supplying both bypasses budget derivation.
    All controls must be static under JIT. The budget excludes inputs, outputs,
    percentile sorting, and other compiler scratch; it is not a process-RSS
    limit. At least one pair is processed even under a smaller budget.
    All active targets remain candidates under either route.
    """

    predicted = _point_cloud(predicted_points, "predicted_points")
    reference = _point_cloud(reference_points, "reference_points")
    if predicted.shape[-1] != reference.shape[-1]:
        raise ValueError("Predicted and reference coordinate dimensions must match.")
    percentile_ = float(percentile)
    if not math.isfinite(percentile_) or not 0.0 <= percentile_ <= 1.0:
        raise ValueError("percentile must be finite and lie in [0, 1].")
    chunk = None if chunk_size is None else positive_integer(chunk_size, "chunk_size")
    target_chunk = (
        None
        if target_chunk_size is None
        else positive_integer(target_chunk_size, "target_chunk_size")
    )
    workspace = positive_integer(interface_workspace_bytes, "interface_workspace_bytes")

    predicted_count = predicted.shape[-2]
    reference_count = reference.shape[-2]
    predicted_mask_case, predicted_mask_ = _point_mask_shape(
        predicted_mask,
        predicted_count,
        "predicted_mask",
    )
    reference_mask_case, reference_mask_ = _point_mask_shape(
        reference_mask,
        reference_count,
        "reference_mask",
    )
    case_shape = jnp.broadcast_shapes(
        tuple(predicted.shape[:-2]),
        tuple(reference.shape[:-2]),
        predicted_mask_case,
        reference_mask_case,
    )
    dimension = predicted.shape[-1]
    predicted = jnp.broadcast_to(
        predicted,
        case_shape + (predicted_count, dimension),
    )
    reference = jnp.broadcast_to(
        reference,
        case_shape + (reference_count, dimension),
    )
    predicted_active = _broadcast_point_mask(
        predicted_mask_,
        case_shape,
        predicted_count,
    )
    reference_active = _broadcast_point_mask(
        reference_mask_,
        case_shape,
        reference_count,
    )
    predicted = _checked_active_points(
        predicted,
        predicted_active,
        "predicted interface",
    )
    reference = _checked_active_points(
        reference,
        reference_active,
        "reference interface",
    )

    predicted_to_reference = _directed_nearest_distances(
        predicted,
        reference,
        reference_active,
        chunk_size=chunk,
        target_chunk_size=target_chunk,
        interface_workspace_bytes=workspace,
    )
    reference_to_predicted = _directed_nearest_distances(
        reference,
        predicted,
        predicted_active,
        chunk_size=chunk,
        target_chunk_size=target_chunk,
        interface_workspace_bytes=workspace,
    )
    mean_distance = 0.5 * (
        _masked_mean(predicted_to_reference, predicted_active)
        + _masked_mean(reference_to_predicted, reference_active)
    )
    hausdorff = jnp.maximum(
        _masked_max(predicted_to_reference, predicted_active),
        _masked_max(reference_to_predicted, reference_active),
    )
    percentile_hausdorff = jnp.maximum(
        _masked_quantile(predicted_to_reference, predicted_active, percentile_),
        _masked_quantile(reference_to_predicted, reference_active, percentile_),
    )
    return InterfaceDistanceMetrics(
        symmetric_mean_distance=mean_distance,
        hausdorff_distance=hausdorff,
        percentile_hausdorff_distance=percentile_hausdorff,
        interface_workspace_bytes=workspace,
    )


__all__ = [
    "InterfaceDistanceMetrics",
    "PhaseGeometryMetrics",
    "interface_distance_metrics",
    "phase_geometry_metrics",
    "regularized_delta_values",
    "regularized_heaviside_values",
]
