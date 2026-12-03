#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native stateless dyadic Virtual Brownian Tree with exact Lévy areas."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import assert_never, final, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.custom_batching import sequential_vmap
from jax.typing import ArrayLike, DTypeLike

from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse, PRNGKey


LevyAreaKind: TypeAlias = Literal["brownian", "space_time", "space_time_time"]
BrownianDType: TypeAlias = Literal["float32", "float64"]

_BOUNDARY_ULP_MARGIN = 64.0
_DEFAULT_MAX_DEPTH_F64 = 53
_DEFAULT_MAX_DEPTH_F32 = 23
_LEAF_SUB_DEPTH = 7


@final
class _TreeValues(NamedTuple):
    """Un-barred `(W, H, K)` values on a dyadic node or query interval."""

    w: Array
    h: Array | None
    k: Array | None


@final
class _ScaledIncrement(NamedTuple):
    """Span-normalized `(h_rel, W, h_rel * H, h_rel^2 * K)` for Chen composition."""

    h_rel: Array
    w: Array
    bar_h: Array | None
    bar_k: Array | None


@final
class _LcaState(NamedTuple):
    """While-loop carry for shared descent to the lowest common ancestor."""

    level: Array
    s: Array
    width: Array
    key: Array
    values: _TreeValues


@final
class _DescentState(NamedTuple):
    """While-loop carry for additive left-suffix or right-prefix descent."""

    level: Array
    s: Array
    width: Array
    key: Array
    values: _TreeValues
    acc: _ScaledIncrement


def _validate_increment_array(
    value: Array,
    name: str,
    /,
    *,
    reference: Array | None = None,
) -> Array:
    if not isinstance(value, Array):
        raise TypeError(f"{name} must be a JAX Array; got {type(value).__name__}.")
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError(f"{name} must have a floating-point dtype; got {value.dtype}.")
    if reference is not None:
        if value.shape != reference.shape:
            raise ValueError(
                f"{name} shape {value.shape} must match W shape {reference.shape}."
            )
        if value.dtype != reference.dtype:
            raise TypeError(
                f"{name} dtype {value.dtype} must match W dtype {reference.dtype}."
            )
    return value


class AbstractBrownianIncrement(StrictModule, NonTrainableState):
    """Abstract base for Brownian increments and higher-order Lévy areas."""

    dt: eqx.AbstractVar[Array]
    W: eqx.AbstractVar[Array]


@final
class BrownianIncrement(AbstractBrownianIncrement):
    """Brownian increment ``(dt, W)`` over one time interval."""

    dt: Array
    W: Array

    def __init__(self, dt: Array, W: Array) -> None:
        self.dt = _validate_increment_array(dt, "BrownianIncrement.dt")
        self.W = _validate_increment_array(W, "BrownianIncrement.W")


@final
class SpaceTimeLevyArea(AbstractBrownianIncrement):
    """Brownian increment and space-time Lévy area ``(dt, W, H)``.

    Uses the Foster (2020) convention
    ``H_{s,t} = (1 / (t - s)) * int_s^t (W_u - W_s - ((u - s) / (t - s)) W_{s,t}) du``,
    with ``Var(H_{s,t}) = |t - s| / 12`` independent of ``W_{s,t}``.
    """

    dt: Array
    W: Array
    H: Array

    def __init__(self, dt: Array, W: Array, H: Array) -> None:
        dt_val = _validate_increment_array(dt, "SpaceTimeLevyArea.dt")
        w_val = _validate_increment_array(W, "SpaceTimeLevyArea.W")
        h_val = _validate_increment_array(H, "SpaceTimeLevyArea.H", reference=w_val)
        self.dt = dt_val
        self.W = w_val
        self.H = h_val


@final
class SpaceTimeTimeLevyArea(AbstractBrownianIncrement):
    """Brownian increment, space-time area, and space-time-time area ``(dt, W, H, K)``.

    Uses the Jelinčič–Foster–Kidger (2024) convention
    ``K_{s,t} = (1 / (t - s)^2) * int_s^t (W_u - W_s - ((u - s) / (t - s)) W_{s,t}) * ((s + t) / 2 - u) du``,
    with ``Var(K_{s,t}) = |t - s| / 720`` independent of ``(W_{s,t}, H_{s,t})``.
    """

    dt: Array
    W: Array
    H: Array
    K: Array

    def __init__(self, dt: Array, W: Array, H: Array, K: Array) -> None:
        dt_val = _validate_increment_array(dt, "SpaceTimeTimeLevyArea.dt")
        w_val = _validate_increment_array(W, "SpaceTimeTimeLevyArea.W")
        h_val = _validate_increment_array(H, "SpaceTimeTimeLevyArea.H", reference=w_val)
        k_val = _validate_increment_array(K, "SpaceTimeTimeLevyArea.K", reference=w_val)
        self.dt = dt_val
        self.W = w_val
        self.H = h_val
        self.K = k_val


def _require_array(value: Array | None, label: str, /) -> Array:
    if value is None:
        raise RuntimeError(f"Expected {label} array for selected Lévy area.")
    return value


def _as_host_float(value: ArrayLike, /) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (np.integer, np.floating)):
        return float(value.item())
    return None


def _as_scalar_clock(value: ArrayLike, name: str, /) -> Array:
    raw = jnp.asarray(value)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating) or raw.dtype == jnp.bool_:
        raise TypeError(f"{name} must be a real scalar; got dtype {raw.dtype}.")
    if raw.ndim != 0:
        raise ValueError(f"{name} must be a scalar; got shape {raw.shape}.")
    return jnp.asarray(raw, dtype=jnp.float64)


def _resolve_dtype(dtype: DTypeLike, /) -> BrownianDType:
    resolved = jnp.dtype(dtype)
    if resolved == jnp.dtype(jnp.float64):
        return "float64"
    if resolved == jnp.dtype(jnp.float32):
        return "float32"
    raise ValueError(
        f"VirtualBrownianTree dtype must be float32 or float64; got {resolved}."
    )


def _validate_brownian_key(key: PRNGKey, name: str, /) -> Array:
    validated = parse(key, PRNGKey, name)
    if str(jr.key_impl(validated)) == "unsafe_rbg":
        raise ValueError(
            f"{name}: unsafe_rbg fold_in collisions are incompatible with "
            "hierarchical Brownian key addresses."
        )
    return validated


def _resolve_shape(shape: Sequence[int], /) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise TypeError("VirtualBrownianTree shape must be a sequence of integers.")
    resolved = tuple(shape)
    if any(isinstance(dim, bool) or not isinstance(dim, int) for dim in resolved):
        raise TypeError("VirtualBrownianTree shape entries must be integers.")
    if any(dim <= 0 for dim in resolved):
        raise ValueError("VirtualBrownianTree shape dimensions must be positive.")
    return resolved


def _resolve_max_depth(
    t0: ArrayLike,
    t1: ArrayLike,
    tol: ArrayLike,
    dtype_name: BrownianDType,
    max_depth: int | None,
    /,
) -> int:
    limit = _DEFAULT_MAX_DEPTH_F64 if dtype_name == "float64" else _DEFAULT_MAX_DEPTH_F32
    if max_depth is not None:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int):
            raise TypeError("VirtualBrownianTree max_depth must be an int or None.")
        if max_depth < 0:
            raise ValueError("VirtualBrownianTree max_depth must be non-negative.")
        depth_cap = min(max_depth, limit)
    else:
        depth_cap = limit

    t0_f = _as_host_float(t0)
    t1_f = _as_host_float(t1)
    tol_f = _as_host_float(tol)
    if t0_f is not None and t1_f is not None and tol_f is not None:
        if not (math.isfinite(t0_f) and math.isfinite(t1_f) and t1_f > t0_f):
            raise ValueError("VirtualBrownianTree requires finite bounds with t1 > t0.")
        if not (math.isfinite(tol_f) and tol_f > 0.0):
            raise ValueError("VirtualBrownianTree tol must be finite and positive.")
        rel_tol = tol_f / (t1_f - t0_f)
        tol_depth = 0 if rel_tol >= 1.0 else math.ceil(-math.log2(rel_tol))
        return min(depth_cap, tol_depth)
    return depth_cap


def _where_opt(
    predicate: Array, on_true: Array | None, on_false: Array | None, label: str, /
) -> Array | None:
    if on_true is None:
        return None
    return jnp.where(predicate, on_true, _require_array(on_false, label))


def _select_values(
    predicate: Array, on_true: _TreeValues, on_false: _TreeValues, /
) -> _TreeValues:
    return _TreeValues(
        w=jnp.where(predicate, on_true.w, on_false.w),
        h=_where_opt(predicate, on_true.h, on_false.h, "H"),
        k=_where_opt(predicate, on_true.k, on_false.k, "K"),
    )


def _select_scaled(
    predicate: Array, on_true: _ScaledIncrement, on_false: _ScaledIncrement, /
) -> _ScaledIncrement:
    return _ScaledIncrement(
        h_rel=jnp.where(predicate, on_true.h_rel, on_false.h_rel),
        w=jnp.where(predicate, on_true.w, on_false.w),
        bar_h=_where_opt(predicate, on_true.bar_h, on_false.bar_h, "bar_H"),
        bar_k=_where_opt(predicate, on_true.bar_k, on_false.bar_k, "bar_K"),
    )


def _to_scaled(
    h_rel: Array,
    values: _TreeValues,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> _ScaledIncrement:
    match levy_area:
        case "brownian":
            return _ScaledIncrement(h_rel=h_rel, w=values.w, bar_h=None, bar_k=None)
        case "space_time":
            h_d = jnp.asarray(h_rel, dtype=dtype)
            bar_h = h_d * _require_array(values.h, "H")
            return _ScaledIncrement(h_rel=h_rel, w=values.w, bar_h=bar_h, bar_k=None)
        case "space_time_time":
            h_d = jnp.asarray(h_rel, dtype=dtype)
            bar_h = h_d * _require_array(values.h, "H")
            bar_k = (h_d * h_d) * _require_array(values.k, "K")
            return _ScaledIncrement(h_rel=h_rel, w=values.w, bar_h=bar_h, bar_k=bar_k)
        case _:
            assert_never(levy_area)


def _invert_scaled(inc: _ScaledIncrement, /) -> _ScaledIncrement:
    return _ScaledIncrement(
        h_rel=-inc.h_rel,
        w=-inc.w,
        bar_h=None if inc.bar_h is None else -inc.bar_h,
        bar_k=None if inc.bar_k is None else -inc.bar_k,
    )


def _chen_compose(
    first: _ScaledIncrement,
    second: _ScaledIncrement,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> _ScaledIncrement:
    """Exact group multiplication on ``(h_rel, W, bar_H, bar_K)``."""
    h_rel = first.h_rel + second.h_rel
    w = first.w + second.w
    match levy_area:
        case "brownian":
            return _ScaledIncrement(h_rel=h_rel, w=w, bar_h=None, bar_k=None)
        case "space_time":
            h1 = jnp.asarray(first.h_rel, dtype=dtype)
            h2 = jnp.asarray(second.h_rel, dtype=dtype)
            half = jnp.asarray(0.5, dtype=dtype)
            bar_h = (
                _require_array(first.bar_h, "first.bar_h")
                + _require_array(second.bar_h, "second.bar_h")
                + half * (h2 * first.w - h1 * second.w)
            )
            return _ScaledIncrement(h_rel=h_rel, w=w, bar_h=bar_h, bar_k=None)
        case "space_time_time":
            h1 = jnp.asarray(first.h_rel, dtype=dtype)
            h2 = jnp.asarray(second.h_rel, dtype=dtype)
            half = jnp.asarray(0.5, dtype=dtype)
            inv12 = jnp.asarray(1.0 / 12.0, dtype=dtype)
            bh1 = _require_array(first.bar_h, "first.bar_h")
            bh2 = _require_array(second.bar_h, "second.bar_h")
            bk1 = _require_array(first.bar_k, "first.bar_k")
            bk2 = _require_array(second.bar_k, "second.bar_k")
            cross = h2 * first.w - h1 * second.w
            bar_h = bh1 + bh2 + half * cross
            bar_k = (
                bk1
                + bk2
                + (half * h2) * bh1
                - (half * h1) * bh2
                + ((h2 - h1) * inv12) * cross
            )
            return _ScaledIncrement(h_rel=h_rel, w=w, bar_h=bar_h, bar_k=bar_k)
        case _:
            assert_never(levy_area)


@lru_cache(maxsize=32)
def _sequential_normal_sampler(
    shape: tuple[int, ...], dtype: jnp.dtype, /
) -> Callable[[Array], Array]:
    @sequential_vmap
    def draw(key: Array) -> Array:
        return jr.normal(key, shape, dtype)

    return draw


def _draw_normal(key: Array, shape: tuple[int, ...], dtype: jnp.dtype, /) -> Array:
    # JAX's RBG samplers otherwise use only the first key under vmap.
    if str(jr.key_impl(key)) == "rbg":
        return _sequential_normal_sampler(shape, dtype)(key)
    return jr.normal(key, shape, dtype)


def _draw_root(
    root_key: Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> tuple[Array, _TreeValues]:
    """Draw terminal ``(W_{0,1}, [H_{0,1}], [K_{0,1}])`` and root descent key."""
    term_key = jr.fold_in(root_key, jnp.uint32(0))
    tree_key = jr.fold_in(root_key, jnp.uint32(1))
    match levy_area:
        case "brownian":
            return tree_key, _TreeValues(
                w=_draw_normal(term_key, shape, dtype), h=None, k=None
            )
        case "space_time":
            zs = _draw_normal(term_key, (2, *shape), dtype)
            w0 = zs[0]
            h0 = zs[1] * jnp.asarray(1.0 / math.sqrt(12.0), dtype=dtype)
            return tree_key, _TreeValues(w=w0, h=h0, k=None)
        case "space_time_time":
            zs = _draw_normal(term_key, (3, *shape), dtype)
            w0 = zs[0]
            h0 = zs[1] * jnp.asarray(1.0 / math.sqrt(12.0), dtype=dtype)
            k0 = zs[2] * jnp.asarray(1.0 / math.sqrt(720.0), dtype=dtype)
            return tree_key, _TreeValues(w=w0, h=h0, k=k0)
        case _:
            assert_never(levy_area)


def _midpoint_from_normals(
    zs: Array,
    width: Array,
    values: _TreeValues,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> tuple[_TreeValues, _TreeValues]:
    """Apply exact conditional midpoint split from pre-drawn standard normals."""
    root_w = jnp.asarray(jnp.sqrt(width), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    w_su = values.w
    match levy_area:
        case "brownian":
            z = (root_w * half) * zs
            half_w = half * w_su
            return (
                _TreeValues(w=half_w + z, h=None, k=None),
                _TreeValues(w=half_w - z, h=None, k=None),
            )
        case "space_time":
            h_su = _require_array(values.h, "H")
            z = (root_w * jnp.asarray(0.25, dtype=dtype)) * zs[0]
            n = (root_w * jnp.asarray(1.0 / math.sqrt(12.0), dtype=dtype)) * zs[1]
            w_even = half * w_su
            w_odd = jnp.asarray(1.5, dtype=dtype) * h_su + z
            h_even = jnp.asarray(0.25, dtype=dtype) * h_su - half * z
            h_odd = half * n
            return (
                _TreeValues(w=w_even + w_odd, h=h_even + h_odd, k=None),
                _TreeValues(w=w_even - w_odd, h=h_even - h_odd, k=None),
            )
        case "space_time_time":
            h_su = _require_array(values.h, "H")
            k_su = _require_array(values.k, "K")
            z = (root_w * jnp.asarray(0.25, dtype=dtype)) * zs[0]
            x1 = (root_w * jnp.asarray(1.0 / math.sqrt(768.0), dtype=dtype)) * zs[1]
            x2 = (root_w * jnp.asarray(1.0 / math.sqrt(2880.0), dtype=dtype)) * zs[2]
            w_even = half * w_su
            w_odd = jnp.asarray(1.5, dtype=dtype) * h_su + z
            h_even = jnp.asarray(0.25, dtype=dtype) * h_su - half * z
            h_odd = jnp.asarray(15.0 / 4.0, dtype=dtype) * k_su + x1
            k_even = jnp.asarray(0.125, dtype=dtype) * k_su - half * x1
            return (
                _TreeValues(w=w_even + w_odd, h=h_even + h_odd, k=k_even + x2),
                _TreeValues(w=w_even - w_odd, h=h_even - h_odd, k=k_even - x2),
            )
        case _:
            assert_never(levy_area)


def _midpoint_normal_shape(
    shape: tuple[int, ...], levy_area: LevyAreaKind, /
) -> tuple[int, ...]:
    match levy_area:
        case "brownian":
            return shape
        case "space_time":
            return (2, *shape)
        case "space_time_time":
            return (3, *shape)
        case _:
            assert_never(levy_area)


def _midpoint_split(
    key: Array,
    width: Array,
    values: _TreeValues,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> tuple[_TreeValues, _TreeValues]:
    """Exact conditional midpoint split in un-barred ``(W, H, K)`` coordinates.

    Implements Foster (2020) Theorem 6.1.6 for ``space_time`` and
    Jelinčič–Foster–Kidger (2024) Theorem 3.7 for ``space_time_time``.
    """
    mid_key = jr.fold_in(key, jnp.uint32(0))
    zs = _draw_normal(mid_key, _midpoint_normal_shape(shape, levy_area), dtype)
    return _midpoint_from_normals(zs, width, values, dtype, levy_area)


def _deterministic_leaf_prefix(
    alpha: Array,
    values: _TreeValues,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> _TreeValues:
    """Exact Chen-consistent polynomial prefix matching ``(W, H, K)`` on a sub-cell."""
    a = jnp.asarray(alpha, dtype=dtype)
    match levy_area:
        case "brownian":
            return _TreeValues(w=a * values.w, h=None, k=None)
        case "space_time":
            b = jnp.asarray(jnp.float64(1.0) - alpha, dtype=dtype)
            h_su = _require_array(values.h, "H")
            return _TreeValues(
                w=a * values.w + (jnp.asarray(6.0, dtype=dtype) * a * b) * h_su,
                h=(a * a) * h_su,
                k=None,
            )
        case "space_time_time":
            b = jnp.asarray(jnp.float64(1.0) - alpha, dtype=dtype)
            ab = a * b
            a2 = a * a
            a3 = a2 * a
            half = jnp.asarray(0.5, dtype=dtype)
            h_su = _require_array(values.h, "H")
            k_su = _require_array(values.k, "K")
            return _TreeValues(
                w=a * values.w
                + (jnp.asarray(6.0, dtype=dtype) * ab) * h_su
                + (jnp.asarray(120.0, dtype=dtype) * ab * (half - a)) * k_su,
                h=a2 * (h_su + (jnp.asarray(30.0, dtype=dtype) * b) * k_su),
                k=a3 * k_su,
            )
        case _:
            assert_never(levy_area)


def _deterministic_leaf_interval(
    alpha: Array,
    span: Array,
    values: _TreeValues,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> _TreeValues:
    """Restrict the terminal polynomial without subtracting large prefixes."""
    a = jnp.asarray(alpha, dtype=dtype)
    d = jnp.asarray(span, dtype=dtype)
    if levy_area == "brownian":
        return _TreeValues(w=d * values.w, h=None, k=None)

    # For p(x) = x W + 6 x (1-x) H + 120 x (1-x) (1/2-x) K,
    # integrate the re-centered polynomial p(a+d*x)-p(a) on x in [0, 1].
    one = jnp.asarray(1.0, dtype=dtype)
    centered = one - (a + a + d)
    h = _require_array(values.h, "H")
    w_slope = values.w + jnp.asarray(6.0, dtype=dtype) * centered * h
    d2 = d * d
    if levy_area == "space_time":
        return _TreeValues(w=d * w_slope, h=d2 * h, k=None)
    k = _require_array(values.k, "K")
    quarter = jnp.asarray(0.25, dtype=dtype)
    w_slope = (
        w_slope
        + (jnp.asarray(120.0, dtype=dtype) * quarter)
        * (jnp.asarray(3.0, dtype=dtype) * centered * centered + d2 - one)
        * k
    )
    return _TreeValues(
        w=d * w_slope,
        h=d2 * (h + jnp.asarray(30.0, dtype=dtype) * centered * k),
        k=d2 * d * k,
    )


def _rescale_increment(
    inc: _ScaledIncrement,
    factor: Array,
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> _ScaledIncrement:
    h_rel = inc.h_rel * factor
    match levy_area:
        case "brownian":
            return _ScaledIncrement(h_rel=h_rel, w=inc.w, bar_h=None, bar_k=None)
        case "space_time":
            f_d = jnp.asarray(factor, dtype=dtype)
            return _ScaledIncrement(
                h_rel=h_rel,
                w=inc.w,
                bar_h=f_d * _require_array(inc.bar_h, "bar_H"),
                bar_k=None,
            )
        case "space_time_time":
            f_d = jnp.asarray(factor, dtype=dtype)
            return _ScaledIncrement(
                h_rel=h_rel,
                w=inc.w,
                bar_h=f_d * _require_array(inc.bar_h, "bar_H"),
                bar_k=(f_d * f_d) * _require_array(inc.bar_k, "bar_K"),
            )
        case _:
            assert_never(levy_area)


def _leaf_subcell_index(alpha: Array, /) -> Array:
    return jnp.minimum(
        jnp.floor(alpha * jnp.float64(1 << _LEAF_SUB_DEPTH)).astype(jnp.uint32),
        jnp.uint32((1 << _LEAF_SUB_DEPTH) - 1),
    )


def _leaf_prefix_scaled(
    key: Array,
    width: Array,
    alpha: Array,
    values: _TreeValues,
    leaf_scale: Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    levy_area: LevyAreaKind,
    /,
) -> tuple[_ScaledIncrement, _TreeValues]:
    """Return a Chen-consistent prefix and the terminal subcell's values.

    Refines the leaf by ``_LEAF_SUB_DEPTH`` dyadic levels with heap-indexed node
    keys so any two queries in the same leaf share ancestor bridge modes while
    separating independently once their sub-paths diverge, then closes the final
    ``2^-_LEAF_SUB_DEPTH`` sub-cell with exact deterministic polynomial interpolation.
    """
    leaf_key = jr.fold_in(key, jnp.uint32(3))
    sub_scale = jnp.float64(1 << _LEAF_SUB_DEPTH)
    sub_cell_w = jnp.float64(1.0 / (1 << _LEAF_SUB_DEPTH))
    cell_idx = _leaf_subcell_index(alpha)

    levels = jnp.arange(_LEAF_SUB_DEPTH, dtype=jnp.uint32)
    shifts = jnp.uint32(_LEAF_SUB_DEPTH) - levels
    node_ids = (jnp.uint32(1) << levels) + (cell_idx >> shifts)
    draw_shape = _midpoint_normal_shape(shape, levy_area)
    node_keys = jax.vmap(lambda nid: jr.fold_in(leaf_key, nid))(node_ids)
    zs_all = jax.vmap(lambda k: _draw_normal(k, draw_shape, dtype))(node_keys)
    bits = ((cell_idx >> (shifts - jnp.uint32(1))) & jnp.uint32(1)) != jnp.uint32(0)
    widths_rel = jnp.float64(0.5) ** jnp.arange(_LEAF_SUB_DEPTH, dtype=jnp.float64)

    def step(
        carry: tuple[_ScaledIncrement, _TreeValues],
        inputs: tuple[Array, Array, Array],
    ) -> tuple[tuple[_ScaledIncrement, _TreeValues], None]:
        acc_c, vals_c = carry
        zs_d, w_rel, go_right = inputs
        left, right = _midpoint_from_normals(
            zs_d, width * w_rel, vals_c, dtype, levy_area
        )
        half_w = jnp.float64(0.5) * w_rel
        piece = _to_scaled(half_w, left, dtype, levy_area)
        next_acc = _select_scaled(
            go_right, _chen_compose(acc_c, piece, dtype, levy_area), acc_c
        )
        next_vals = _select_values(go_right, right, left)
        return (next_acc, next_vals), None

    (acc, cur), _ = lax.scan(
        step,
        (_zero_scaled(shape, dtype, levy_area), values),
        (zs_all, widths_rel, bits),
    )
    cell_start = cell_idx.astype(jnp.float64) * sub_cell_w
    rem_width = jnp.clip(alpha - cell_start, jnp.float64(0.0), sub_cell_w)
    rem_alpha = jnp.clip(rem_width * sub_scale, jnp.float64(0.0), jnp.float64(1.0))
    rem_pref = _deterministic_leaf_prefix(rem_alpha, cur, dtype, levy_area)
    rem_scaled = _to_scaled(rem_width, rem_pref, dtype, levy_area)
    leaf_inc = _chen_compose(acc, rem_scaled, dtype, levy_area)
    return _rescale_increment(leaf_inc, leaf_scale, dtype, levy_area), cur


def _zero_scaled(
    shape: tuple[int, ...], dtype: jnp.dtype, levy_area: LevyAreaKind, /
) -> _ScaledIncrement:
    zero = jnp.zeros(shape, dtype=dtype)
    zero_h = None if levy_area == "brownian" else zero
    zero_k = zero if levy_area == "space_time_time" else None
    return _ScaledIncrement(h_rel=jnp.float64(0.0), w=zero, bar_h=zero_h, bar_k=zero_k)


@final
class VirtualBrownianTree(StrictModule, NonTrainableState):
    """Stateless dyadic Virtual Brownian Tree supporting all three Lévy areas.

    Defines one reproducible Brownian path (optionally with space-time Lévy area ``H``
    or space-time-time Lévy area ``K``) over ``[t0, t1]`` addressed with
    ``jax.random.fold_in``. Interval queries descend to the lowest common ancestor of
    ``[t0, t1]`` and accumulate span-normalized Chen compositions to eliminate
    catastrophic cancellation on small subintervals in both ``float64`` and ``float32``.
    """

    t0: Array
    t1: Array
    tol: Array
    tolerance: Array
    root_key: Array
    sign: Array
    shape: tuple[int, ...] = eqx.field(static=True)
    dtype: BrownianDType = eqx.field(static=True)
    levy_area: LevyAreaKind = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        tol: ArrayLike,
        shape: Sequence[int],
        key: PRNGKey,
        *,
        dtype: DTypeLike = jnp.float64,
        levy_area: LevyAreaKind = "brownian",
        max_depth: int | None = None,
        sign: ArrayLike = 1.0,
    ) -> None:
        validated_key = _validate_brownian_key(key, "key")
        resolved_shape = _resolve_shape(shape)
        dtype_name = _resolve_dtype(dtype)
        resolved_levy = parse(levy_area, LevyAreaKind, "levy_area")
        resolved_max_depth = _resolve_max_depth(t0, t1, tol, dtype_name, max_depth)

        t0_arr = _as_scalar_clock(t0, "VirtualBrownianTree.t0")
        t1_arr = _as_scalar_clock(t1, "VirtualBrownianTree.t1")
        tol_arr = _as_scalar_clock(tol, "VirtualBrownianTree.tol")
        sign_arr = _as_scalar_clock(sign, "VirtualBrownianTree.sign")

        invalid_bounds = (
            (~jnp.isfinite(t0_arr)) | (~jnp.isfinite(t1_arr)) | (t1_arr <= t0_arr)
        )
        t0_arr = eqx.error_if(
            t0_arr,
            invalid_bounds,
            "VirtualBrownianTree requires finite bounds with t1 > t0.",
        )
        invalid_tol = (~jnp.isfinite(tol_arr)) | (tol_arr <= jnp.float64(0.0))
        tol_arr = eqx.error_if(
            tol_arr,
            invalid_tol,
            "VirtualBrownianTree tol must be finite and positive.",
        )
        invalid_sign = ~((sign_arr == jnp.float64(1.0)) | (sign_arr == jnp.float64(-1.0)))
        sign_arr = eqx.error_if(
            sign_arr,
            invalid_sign,
            "VirtualBrownianTree sign must be +1 or -1.",
        )
        value_dtype = (
            jnp.dtype(jnp.float64) if dtype_name == "float64" else jnp.dtype(jnp.float32)
        )

        self.t0 = t0_arr
        self.t1 = t1_arr
        self.tolerance = tol_arr
        self.tol = tol_arr / (t1_arr - t0_arr)
        self.root_key = validated_key
        self.sign = jnp.asarray(sign_arr, dtype=value_dtype)
        self.shape = resolved_shape
        self.dtype = dtype_name
        self.levy_area = resolved_levy
        self.max_depth = resolved_max_depth

    def _value_dtype(self) -> jnp.dtype:
        return (
            jnp.dtype(jnp.float64) if self.dtype == "float64" else jnp.dtype(jnp.float32)
        )

    def _normalize_time(self, t: ArrayLike, /) -> Array:
        t_f64 = _as_scalar_clock(t, "VirtualBrownianTree query time")
        r = (t_f64 - self.t0) / (self.t1 - self.t0)
        margin = jnp.float64(_BOUNDARY_ULP_MARGIN) * jnp.finfo(jnp.float64).eps
        out_of_bounds = (
            (~jnp.isfinite(r)) | (r < -margin) | (r > jnp.float64(1.0) + margin)
        )
        r = eqx.error_if(
            r,
            out_of_bounds,
            "VirtualBrownianTree query time lies outside [t0, t1].",
        )
        return jnp.clip(r, jnp.float64(0.0), jnp.float64(1.0))

    def _normalize_time_unchecked(self, t: ArrayLike, /) -> Array:
        t_f64 = _as_scalar_clock(t, "VirtualBrownianTree query time")
        r = (t_f64 - self.t0) / (self.t1 - self.t0)
        return jnp.clip(r, jnp.float64(0.0), jnp.float64(1.0))

    def _find_lca(
        self, lo: Array, hi: Array, positive_span: Array, dtype: jnp.dtype, /
    ) -> _LcaState:
        """Descend from root ``[0, 1]`` to the lowest common ancestor of ``[lo, hi]``."""
        tree_key, root_values = _draw_root(
            self.root_key, self.shape, dtype, self.levy_area
        )
        max_depth = jnp.int32(self.max_depth)

        def cond(state: _LcaState) -> Array:
            mid = state.s + jnp.float64(0.5) * state.width
            same_side = (hi <= mid) | (lo >= mid)
            exact_node = (lo <= state.s) & (hi >= state.s + state.width)
            return (
                positive_span
                & (state.level < max_depth)
                & (state.width > self.tol)
                & same_side
                & (~exact_node)
            )

        def body(state: _LcaState) -> _LcaState:
            left, right = _midpoint_split(
                state.key, state.width, state.values, self.shape, dtype, self.levy_area
            )
            half_w = jnp.float64(0.5) * state.width
            mid = state.s + half_w
            go_right = lo >= mid
            return _LcaState(
                level=state.level + jnp.int32(1),
                s=jnp.where(go_right, mid, state.s),
                width=half_w,
                key=jr.fold_in(
                    state.key, jnp.where(go_right, jnp.uint32(2), jnp.uint32(1))
                ),
                values=_select_values(go_right, right, left),
            )

        return lax.while_loop(
            cond,
            body,
            _LcaState(
                level=jnp.int32(0),
                s=jnp.float64(0.0),
                width=jnp.float64(1.0),
                key=tree_key,
                values=root_values,
            ),
        )

    def _descend_side(
        self,
        init_node: _LcaState,
        target: Array,
        inv_span: Array,
        dtype: jnp.dtype,
        /,
        *,
        suffix: bool,
    ) -> _ScaledIncrement:
        """Accumulate ``[target, b]`` (``suffix=True``) or ``[a, target]`` (``False``)."""
        zero_acc = _zero_scaled(self.shape, dtype, self.levy_area)
        max_depth = jnp.int32(self.max_depth)

        def cond(state: _DescentState) -> Array:
            return (
                (state.level < max_depth)
                & (state.width > self.tol)
                & (target > state.s)
                & (target < state.s + state.width)
            )

        def body(state: _DescentState) -> _DescentState:
            left, right = _midpoint_split(
                state.key, state.width, state.values, self.shape, dtype, self.levy_area
            )
            half_w = jnp.float64(0.5) * state.width
            mid = state.s + half_w
            go_right = target > mid
            if suffix:
                next_acc = lax.cond(
                    go_right,
                    lambda _: state.acc,
                    lambda _: _chen_compose(
                        _to_scaled(half_w * inv_span, right, dtype, self.levy_area),
                        state.acc,
                        dtype,
                        self.levy_area,
                    ),
                    None,
                )
            else:
                next_acc = lax.cond(
                    go_right,
                    lambda _: _chen_compose(
                        state.acc,
                        _to_scaled(half_w * inv_span, left, dtype, self.levy_area),
                        dtype,
                        self.levy_area,
                    ),
                    lambda _: state.acc,
                    None,
                )
            return _DescentState(
                level=state.level + jnp.int32(1),
                s=jnp.where(go_right, mid, state.s),
                width=half_w,
                key=jr.fold_in(
                    state.key, jnp.where(go_right, jnp.uint32(2), jnp.uint32(1))
                ),
                values=_select_values(go_right, right, left),
                acc=next_acc,
            )

        final_state = lax.while_loop(
            cond,
            body,
            _DescentState(
                level=init_node.level,
                s=init_node.s,
                width=init_node.width,
                key=init_node.key,
                values=init_node.values,
                acc=zero_acc,
            ),
        )
        interior = (target > final_state.s) & (target < final_state.s + final_state.width)
        leaf_scale = final_state.width * inv_span
        scaled_full = _to_scaled(leaf_scale, final_state.values, dtype, self.levy_area)
        if suffix:
            boundary_rem = _select_scaled(target <= final_state.s, scaled_full, zero_acc)
        else:
            boundary_rem = _select_scaled(
                target >= final_state.s + final_state.width, scaled_full, zero_acc
            )

        def _leaf_body(
            carry: tuple[Array, _ScaledIncrement],
        ) -> tuple[Array, _ScaledIncrement]:
            run_flag, cur_rem = carry
            alpha = jnp.clip(
                (target - final_state.s) / final_state.width,
                jnp.float64(0.0),
                jnp.float64(1.0),
            )
            scaled_prefix, _ = _leaf_prefix_scaled(
                final_state.key,
                final_state.width,
                alpha,
                final_state.values,
                leaf_scale,
                self.shape,
                dtype,
                self.levy_area,
            )
            rem = (
                _chen_compose(
                    _invert_scaled(scaled_prefix), scaled_full, dtype, self.levy_area
                )
                if suffix
                else scaled_prefix
            )
            return jnp.asarray(False, dtype=jnp.bool_), _select_scaled(
                run_flag, rem, cur_rem
            )

        _, leaf_rem = lax.while_loop(
            lambda carry: carry[0],
            _leaf_body,
            (interior, boundary_rem),
        )
        if suffix:
            return _chen_compose(leaf_rem, final_state.acc, dtype, self.levy_area)
        return _chen_compose(final_state.acc, leaf_rem, dtype, self.levy_area)

    def _evaluate_unit(self, r0: Array, r1: Array, /) -> _TreeValues:
        """Evaluate unscaled ``(W, H, K)`` on normalized ``[r0, r1] subset [0, 1]``."""
        dtype = self._value_dtype()
        reverse = r1 < r0
        lo = jnp.minimum(r0, r1)
        hi = jnp.maximum(r0, r1)
        span = hi - lo
        positive_span = span > jnp.float64(0.0)
        inv_span = jnp.where(
            positive_span,
            jnp.float64(1.0) / jnp.where(positive_span, span, jnp.float64(1.0)),
            jnp.float64(0.0),
        )
        lca = self._find_lca(lo, hi, positive_span, dtype)
        lca_mid = lca.s + jnp.float64(0.5) * lca.width
        exact_node = (lo <= lca.s) & (hi >= lca.s + lca.width)
        splits_here = (
            positive_span
            & (lca.level < jnp.int32(self.max_depth))
            & (lca.width > self.tol)
            & (lo < lca_mid)
            & (hi > lca_mid)
            & (~exact_node)
        )
        need_sub_leaf = (~splits_here) & positive_span & (~exact_node)

        zero = jnp.zeros(self.shape, dtype=dtype)
        zero_values = _TreeValues(
            w=zero,
            h=None if self.levy_area == "brownian" else zero,
            k=zero if self.levy_area == "space_time_time" else None,
        )
        base_values = _select_values(positive_span, lca.values, zero_values)

        def _split_body(carry: tuple[Array, _TreeValues]) -> tuple[Array, _TreeValues]:
            run_flag, cur_vals = carry
            left, right = _midpoint_split(
                lca.key, lca.width, lca.values, self.shape, dtype, self.levy_area
            )
            half_w = jnp.float64(0.5) * lca.width
            next_level = lca.level + jnp.int32(1)
            left_inc = self._descend_side(
                _LcaState(
                    next_level,
                    lca.s,
                    half_w,
                    jr.fold_in(lca.key, jnp.uint32(1)),
                    left,
                ),
                lo,
                inv_span,
                dtype,
                suffix=True,
            )
            right_inc = self._descend_side(
                _LcaState(
                    next_level,
                    lca_mid,
                    half_w,
                    jr.fold_in(lca.key, jnp.uint32(2)),
                    right,
                ),
                hi,
                inv_span,
                dtype,
                suffix=False,
            )
            total = _chen_compose(left_inc, right_inc, dtype, self.levy_area)
            split_vals = _TreeValues(w=total.w, h=total.bar_h, k=total.bar_k)
            return jnp.asarray(False, dtype=jnp.bool_), _select_values(
                run_flag, split_vals, cur_vals
            )

        def _subleaf_body(carry: tuple[Array, _TreeValues]) -> tuple[Array, _TreeValues]:
            run_flag, cur_vals = carry
            a_lo = jnp.clip((lo - lca.s) / lca.width, jnp.float64(0.0), jnp.float64(1.0))
            a_hi = jnp.clip((hi - lca.s) / lca.width, jnp.float64(0.0), jnp.float64(1.0))
            sub_width = jnp.float64(1.0 / (1 << _LEAF_SUB_DEPTH))
            sub_start = _leaf_subcell_index(a_lo).astype(jnp.float64) * sub_width
            same_subcell = a_hi <= sub_start + sub_width
            # Do not create separately magnified H/K prefixes to cancel when
            # both endpoints can be evaluated directly in one polynomial piece.
            leaf_scale = jnp.where(same_subcell, jnp.float64(1.0), lca.width * inv_span)
            s_lo, cell_values = _leaf_prefix_scaled(
                lca.key,
                lca.width,
                a_lo,
                lca.values,
                leaf_scale,
                self.shape,
                dtype,
                self.levy_area,
            )
            s_hi, _ = _leaf_prefix_scaled(
                lca.key,
                lca.width,
                a_hi,
                lca.values,
                leaf_scale,
                self.shape,
                dtype,
                self.levy_area,
            )
            diff = _chen_compose(_invert_scaled(s_lo), s_hi, dtype, self.levy_area)
            composed = _TreeValues(w=diff.w, h=diff.bar_h, k=diff.bar_k)
            local = _deterministic_leaf_interval(
                (a_lo - sub_start) / sub_width,
                (span / lca.width) / sub_width,
                cell_values,
                dtype,
                self.levy_area,
            )
            sub_vals = _select_values(same_subcell, local, composed)
            return jnp.asarray(False, dtype=jnp.bool_), _select_values(
                run_flag, sub_vals, cur_vals
            )

        _, values_after_split = lax.while_loop(
            lambda carry: carry[0],
            _split_body,
            (splits_here, base_values),
        )
        _, values = lax.while_loop(
            lambda carry: carry[0],
            _subleaf_body,
            (need_sub_leaf, values_after_split),
        )
        w_out = jnp.where(reverse, -values.w, values.w)
        k_out = None if values.k is None else jnp.where(reverse, -values.k, values.k)
        return _TreeValues(w=w_out, h=values.h, k=k_out)

    def _evaluate_normalized(self, r0: Array, r1: Array, /) -> AbstractBrownianIncrement:
        dtype = self._value_dtype()
        interval_len = self.t1 - self.t0
        dt = jnp.asarray((r1 - r0) * interval_len, dtype=dtype)
        scale = self.sign * jnp.asarray(jnp.sqrt(interval_len), dtype=dtype)
        unit = self._evaluate_unit(r0, r1)
        w_phys = scale * unit.w

        match self.levy_area:
            case "brownian":
                return BrownianIncrement(dt=dt, W=w_phys)
            case "space_time":
                h_phys = scale * _require_array(unit.h, "H")
                return SpaceTimeLevyArea(dt=dt, W=w_phys, H=h_phys)
            case "space_time_time":
                h_phys = scale * _require_array(unit.h, "H")
                k_phys = scale * _require_array(unit.k, "K")
                return SpaceTimeTimeLevyArea(dt=dt, W=w_phys, H=h_phys, K=k_phys)
            case _:
                assert_never(self.levy_area)

    def _evaluate_unchecked(
        self,
        t0: ArrayLike,
        t1: ArrayLike | None = None,
    ) -> AbstractBrownianIncrement:
        """Internal solver-hotpath evaluation bypassing runtime ``eqx.error_if`` checks."""
        if t1 is None:
            r0 = jnp.float64(0.0)
            r1 = self._normalize_time_unchecked(t0)
        else:
            r0 = self._normalize_time_unchecked(t0)
            r1 = self._normalize_time_unchecked(t1)
        return self._evaluate_normalized(r0, r1)

    def evaluate(
        self,
        t0: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> AbstractBrownianIncrement:
        """Evaluate the Brownian increment (and configured Lévy areas) on ``[t0, t1]``.

        When ``t1`` is ``None``, evaluates on ``[self.t0, t0]``. Supports reverse
        traversal ``t1 < t0`` with exact Chen group inversion: ``W`` and ``K`` negate
        while ``H`` is invariant under interval reversal.
        """
        if not isinstance(left, bool):
            raise TypeError("VirtualBrownianTree.evaluate left must be a bool.")
        if t1 is None:
            r0 = jnp.float64(0.0)
            r1 = self._normalize_time(t0)
        else:
            r0 = self._normalize_time(t0)
            r1 = self._normalize_time(t1)
        return self._evaluate_normalized(r0, r1)

    def evaluate_increment(
        self,
        t0: ArrayLike,
        t1: ArrayLike | None = None,
    ) -> Array:
        """Return only the Brownian increment array ``W`` on ``[t0, t1]``."""
        return self.evaluate(t0, t1).W


__all__ = [
    "AbstractBrownianIncrement",
    "BrownianDType",
    "BrownianIncrement",
    "LevyAreaKind",
    "SpaceTimeLevyArea",
    "SpaceTimeTimeLevyArea",
    "VirtualBrownianTree",
]
