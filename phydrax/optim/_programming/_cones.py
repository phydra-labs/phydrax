#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt
from operator import index
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..._cone import AbstractConvexCone
from ..._fingerprint import canonical_fingerprint


def _cone_dimension(value: int, name: str, minimum: int, /) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} dimension must be an integer.")
    size = index(value)
    if size < minimum:
        raise ValueError(f"{name} dimension must be at least {minimum}.")
    return size


def _safe_norm(value: Array, /, *, keepdims: bool = False) -> Array:
    """Euclidean norm along the trailing axis with zero-safe reverse-mode VJP."""
    if value.shape[-1] == 0:
        shape = value.shape[:-1] + ((1,) if keepdims else ())
        return jnp.zeros(shape, dtype=value.dtype)
    scale = jnp.max(jnp.abs(value), axis=-1, keepdims=True)
    nz = scale > 0.0
    safe_scale = jax.lax.stop_gradient(jnp.where(nz, scale, 1.0))
    scaled = value / safe_scale
    sq = jnp.sum(scaled * scaled, axis=-1, keepdims=keepdims)
    out_scale = safe_scale if keepdims else jnp.squeeze(safe_scale, axis=-1)
    out_nz = nz if keepdims else jnp.squeeze(nz, axis=-1)
    return jnp.where(out_nz, out_scale * jnp.sqrt(jnp.where(out_nz, sq, 1.0)), 0.0)


@final
class ZeroCone(AbstractConvexCone):
    """The singleton cone containing only the origin."""

    def __init__(self, dimension: int, /) -> None:
        size = _cone_dimension(dimension, "ZeroCone", 0)
        self.dimension = size
        self.cone_id = canonical_fingerprint({"kind": "zero-cone", "dimension": size})

    def project(self, value: Any, /) -> Array:
        return jnp.zeros_like(self._validate(value))

    def project_dual(self, value: Any, /) -> Array:
        return self._validate(value)

    def interior_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        return -_safe_norm(array)

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        return jnp.full(array.shape[:-1], jnp.inf, dtype=array.dtype)


@final
class NonnegativeCone(AbstractConvexCone):
    """Elementwise nonnegative orthant."""

    def __init__(self, dimension: int, /) -> None:
        size = _cone_dimension(dimension, "NonnegativeCone", 0)
        self.dimension = size
        self.cone_id = canonical_fingerprint(
            {"kind": "nonnegative-cone", "dimension": size}
        )

    def project(self, value: Any, /) -> Array:
        return jnp.maximum(self._validate(value), 0.0)

    def project_dual(self, value: Any, /) -> Array:
        return self.project(value)

    def interior_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        if self.dimension == 0:
            return jnp.full(array.shape[:-1], jnp.inf, dtype=array.dtype)
        return jnp.min(array, axis=-1)

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        if self.dimension == 0:
            return jnp.full(array.shape[:-1], jnp.inf, dtype=array.dtype)
        return jnp.min(jnp.abs(array), axis=-1)


@final
class SecondOrderCone(AbstractConvexCone):
    """Lorentz cone ``(t, x)`` satisfying ``||x||₂ <= t``."""

    def __init__(self, dimension: int, /) -> None:
        size = _cone_dimension(dimension, "SecondOrderCone", 2)
        self.dimension = size
        self.cone_id = canonical_fingerprint(
            {"kind": "second-order-cone", "dimension": size}
        )

    def project(self, value: Any, /) -> Array:
        array = self._validate(value)
        scalar = array[..., :1]
        vector = array[..., 1:]
        norm = _safe_norm(vector, keepdims=True)
        safe_norm = jnp.where(norm > 0.0, norm, 1.0)
        middle_scalar = 0.5 * (norm + scalar)
        middle_vector = 0.5 * (1.0 + scalar / safe_norm) * vector
        middle = jnp.concatenate((middle_scalar, middle_vector), axis=-1)
        inside = norm <= scalar
        polar = norm <= -scalar
        return jnp.where(inside, array, jnp.where(polar, jnp.zeros_like(array), middle))

    def project_dual(self, value: Any, /) -> Array:
        return self.project(value)

    def interior_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        return array[..., 0] - _safe_norm(array[..., 1:])

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        scalar = array[..., 0]
        norm = _safe_norm(array[..., 1:])
        return jnp.minimum(jnp.abs(norm - scalar), jnp.abs(norm + scalar))


@final
class RotatedSecondOrderCone(AbstractConvexCone):
    """Rotated cone ``(x, y, z)`` satisfying ``2xy >= ||z||₂²`` and ``x,y >= 0``."""

    _soc: SecondOrderCone

    def __init__(self, dimension: int, /) -> None:
        size = _cone_dimension(dimension, "RotatedSecondOrderCone", 3)
        self.dimension = size
        self._soc = SecondOrderCone(size)
        self.cone_id = canonical_fingerprint(
            {"kind": "rotated-second-order-cone", "dimension": size}
        )

    @staticmethod
    def _to_soc(value: Array, /) -> Array:
        scale = jnp.asarray(1.0 / sqrt(2.0), dtype=value.dtype)
        return jnp.concatenate(
            (
                (value[..., :1] + value[..., 1:2]) * scale,
                (value[..., :1] - value[..., 1:2]) * scale,
                value[..., 2:],
            ),
            axis=-1,
        )

    @staticmethod
    def _from_soc(value: Array, /) -> Array:
        scale = jnp.asarray(1.0 / sqrt(2.0), dtype=value.dtype)
        return jnp.concatenate(
            (
                (value[..., :1] + value[..., 1:2]) * scale,
                (value[..., :1] - value[..., 1:2]) * scale,
                value[..., 2:],
            ),
            axis=-1,
        )

    def project(self, value: Any, /) -> Array:
        array = self._validate(value)
        return self._from_soc(self._soc.project(self._to_soc(array)))

    def project_dual(self, value: Any, /) -> Array:
        return self.project(value)

    def interior_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        return self._soc.interior_margin(self._to_soc(array))

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        return self._soc.dual_projection_smoothness_margin(self._to_soc(array))


@final
class ProductCone(AbstractConvexCone):
    """Ordered product of cone blocks over one flat trailing axis."""

    cones: tuple[AbstractConvexCone, ...]
    slices: tuple[slice, ...] = eqx.field(static=True)
    _runs: tuple[tuple[int, slice, int], ...] = eqx.field(static=True)

    def __init__(self, cones: Sequence[AbstractConvexCone] = (), /) -> None:
        requested = tuple(cones)
        if any(not isinstance(cone, AbstractConvexCone) for cone in requested):
            raise TypeError("ProductCone blocks must be AbstractConvexCone values.")
        cones_ = tuple(
            block
            for cone in requested
            for block in (cone.cones if isinstance(cone, ProductCone) else (cone,))
        )
        if not cones_:
            cones_ = (ZeroCone(0),)
        if any(
            isinstance(cone.dimension, bool) or index(cone.dimension) < 0
            for cone in cones_
        ):
            raise ValueError(
                "ProductCone block dimensions must be non-negative integers."
            )
        cursor = 0
        slices: list[slice] = []
        runs: list[tuple[int, slice, int]] = []
        for idx, cone in enumerate(cones_):
            dimension = index(cone.dimension)
            block = slice(cursor, cursor + dimension)
            slices.append(block)
            cursor += dimension
            if (
                runs
                and dimension > 0
                and type(cones_[runs[-1][0]]) is type(cone)
                and cones_[runs[-1][0]].cone_id == cone.cone_id
                and runs[-1][1].stop == block.start
            ):
                prev_idx, prev_slice, prev_count = runs[-1]
                runs[-1] = (
                    prev_idx,
                    slice(prev_slice.start, block.stop),
                    prev_count + 1,
                )
            else:
                runs.append((idx, block, 1))
        self.cones = cones_
        self.slices = tuple(slices)
        self._runs = tuple(runs)
        self.dimension = cursor
        self.cone_id = canonical_fingerprint(
            {"kind": "product-cone", "blocks": [cone.cone_id for cone in cones_]}
        )

    def split(self, value: Any, /) -> tuple[Array, ...]:
        array = self._validate(value)
        return tuple(array[..., block] for block in self.slices)

    def _join(self, blocks: tuple[Array, ...], reference: Array, /) -> Array:
        if not blocks:
            return jnp.empty(reference.shape[:-1] + (0,), dtype=reference.dtype)
        return jnp.concatenate(blocks, axis=-1)

    def _project_runs(self, array: Array, /, *, dual: bool) -> Array:
        batch_shape = array.shape[:-1]
        blocks: list[Array] = []
        for cone_idx, run_slice, count in self._runs:
            cone = self.cones[cone_idx]
            segment = array[..., run_slice]
            fn = cone.project_dual if dual else cone.project
            if count == 1:
                blocks.append(fn(segment))
            else:
                grouped = segment.reshape(batch_shape + (count, cone.dimension))
                blocks.append(
                    fn(grouped).reshape(batch_shape + (count * cone.dimension,))
                )
        return self._join(tuple(blocks), array)

    def project(self, value: Any, /) -> Array:
        return self._project_runs(self._validate(value), dual=False)

    def project_dual(self, value: Any, /) -> Array:
        return self._project_runs(self._validate(value), dual=True)

    def _margin_runs(self, array: Array, /, *, smoothness: bool) -> Array:
        if not self.cones:
            return jnp.full(array.shape[:-1], jnp.inf, dtype=array.dtype)
        batch_shape = array.shape[:-1]
        margins: list[Array] = []
        for cone_idx, run_slice, count in self._runs:
            cone = self.cones[cone_idx]
            segment = array[..., run_slice]
            fn = (
                cone.dual_projection_smoothness_margin
                if smoothness
                else cone.interior_margin
            )
            if count == 1:
                margins.append(fn(segment)[..., None])
            else:
                grouped = segment.reshape(batch_shape + (count, cone.dimension))
                margins.append(fn(grouped))
        return jnp.min(jnp.concatenate(margins, axis=-1), axis=-1)

    def interior_margin(self, value: Any, /) -> Array:
        return self._margin_runs(self._validate(value), smoothness=False)

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        return self._margin_runs(self._validate(value), smoothness=True)

    def block_complementarity(self, primal: Any, dual: Any, /) -> Array:
        primal_arr = self._validate(primal)
        dual_arr = self._validate(dual)
        if not self.cones:
            return jnp.empty(primal_arr.shape[:-1] + (0,), dtype=primal_arr.dtype)
        batch_shape = primal_arr.shape[:-1]
        values: list[Array] = []
        for cone_idx, run_slice, count in self._runs:
            cone = self.cones[cone_idx]
            p_seg = primal_arr[..., run_slice]
            d_seg = dual_arr[..., run_slice]
            if count == 1:
                values.append(cone.complementarity(p_seg, d_seg)[..., None])
            else:
                p_grp = p_seg.reshape(batch_shape + (count, cone.dimension))
                d_grp = d_seg.reshape(batch_shape + (count, cone.dimension))
                values.append(cone.complementarity(p_grp, d_grp))
        return jnp.concatenate(values, axis=-1)


__all__ = [
    "AbstractConvexCone",
    "NonnegativeCone",
    "ProductCone",
    "RotatedSecondOrderCone",
    "SecondOrderCone",
    "ZeroCone",
]
