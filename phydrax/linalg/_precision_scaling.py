#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Power-of-two exponent scaling for safe mixed-precision casting.

Scaling coordinates or column blocks by an exact power of two in the parent
floating-point format moves their dynamic range into the target format's normal
range without introducing mantissa rounding error. Unscaling promotes to the
output format before restoring the binary exponent so neither cast overflows or
underflows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import assert_never, Literal, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from .._dtype_names import (
    canonical_dtype,
    precision_dtype_name,
)


PrecisionCastScaling: TypeAlias = Literal["power-of-two", "none"]


def default_exponent_bias(dtype: DTypeLike, /) -> int:
    """Return the default power-of-two exponent bias for one precision dtype.

    Returns ``8`` for ``float16`` so scaled column maxima land in ``[128, 256)``,
    maximizing normal-range headroom above the ``float16`` subnormal floor, and
    ``0`` for all other supported linear-algebra precision formats.
    """
    name = precision_dtype_name(dtype)
    match name:
        case "float16":
            return 8
        case "bfloat16" | "float32" | "float64" | "complex64" | "complex128":
            return 0
        case "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz" | "float8_e5m2fnuz":
            raise ValueError(f"Precision scaling does not support float8 dtype {name!r}.")
        case _:
            assert_never(name)


def _resolve_target(
    dtype: DTypeLike,
    exponent_bias: int | None,
    /,
) -> tuple[np.dtype, int]:
    default_bias = default_exponent_bias(dtype)
    target = canonical_dtype(dtype)
    if exponent_bias is None:
        return target, default_bias
    if isinstance(exponent_bias, bool) or not isinstance(exponent_bias, int):
        raise TypeError("exponent_bias must be an int or None.")
    maxexp = jnp.finfo(target).maxexp
    if exponent_bias < -maxexp or exponent_bias > maxexp:
        raise ValueError(
            f"exponent_bias must lie in [{-maxexp}, {maxexp}] for dtype "
            f"{target.name!r}; got {exponent_bias}."
        )
    return target, exponent_bias


def _validate_complex_compatibility(
    source_dtype: np.dtype,
    dest_dtype: np.dtype,
    name: str,
    /,
) -> None:
    if jnp.issubdtype(source_dtype, jnp.complexfloating) and not jnp.issubdtype(
        dest_dtype, jnp.complexfloating
    ):
        raise TypeError(
            f"Cannot cast complex {name} of dtype {source_dtype} to real dtype {dest_dtype}."
        )


def _real_ieee_spec(dtype: np.dtype, /) -> tuple[np.dtype, int, int, int, int]:
    """Return ``(uint_dtype, bit_width, mantissa_bits, exp_mask, exp_bias)``."""
    match canonical_dtype(dtype).name:
        case "float16":
            return np.dtype(np.uint16), 16, 10, 0x1F, 15
        case "bfloat16":
            return np.dtype(np.uint16), 16, 7, 0xFF, 127
        case "float32":
            return np.dtype(np.uint32), 32, 23, 0xFF, 127
        case "float64":
            return np.dtype(np.uint64), 64, 52, 0x7FF, 1023
        case other:
            raise TypeError(f"Unsupported real floating-point dtype {other!r}.")


def _real_magnitude_bits(value: Array, /) -> Array:
    """Clear the IEEE sign bit without invoking FP ops that flush subnormals."""
    uint_dtype, width, _, _, _ = _real_ieee_spec(value.dtype)
    bits = jax.lax.bitcast_convert_type(value, uint_dtype)
    mag_mask = jnp.asarray((1 << (width - 1)) - 1, dtype=uint_dtype)
    return bits & mag_mask


def _max_magnitude_bits(value: Array, /, *, axis: int | None) -> Array:
    if jnp.iscomplexobj(value):
        real_bits = _real_magnitude_bits(jnp.real(value))
        imag_bits = _real_magnitude_bits(jnp.imag(value))
        mag_bits = jnp.maximum(real_bits, imag_bits)
    else:
        mag_bits = _real_magnitude_bits(value)
    return jnp.max(mag_bits, axis=axis)


def _frexp_info_from_bits(
    mag_bits: Array,
    real_dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array]:
    """Extract ``(nonfinite, nonzero, frexp_exponent)`` from unsigned magnitude bits."""
    uint_dtype, width, mant_bits, exp_mask, bias = _real_ieee_spec(real_dtype)
    zero_u = jnp.asarray(0, dtype=uint_dtype)
    one_u = jnp.asarray(1, dtype=uint_dtype)
    m_u = jnp.asarray(mant_bits, dtype=uint_dtype)
    exp_mask_u = jnp.asarray(exp_mask, dtype=uint_dtype)
    frac_mask = jnp.asarray((1 << mant_bits) - 1, dtype=uint_dtype)

    exp_field = (mag_bits >> m_u) & exp_mask_u
    frac = mag_bits & frac_mask
    nonfinite = exp_field == exp_mask_u
    nonzero = mag_bits != zero_u
    is_subnormal = (exp_field == zero_u) & (frac != zero_u)

    safe_frac = jnp.where(is_subnormal, frac, one_u)
    sub_lshift = jnp.maximum(
        jax.lax.clz(safe_frac).astype(jnp.int32)
        - jnp.asarray(width - 1 - mant_bits, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    unbiased_exp_field = jnp.where(
        is_subnormal,
        jnp.asarray(1, dtype=jnp.int32) - sub_lshift,
        exp_field.astype(jnp.int32),
    )
    frexp_exp = unbiased_exp_field - jnp.asarray(bias - 1, dtype=jnp.int32)
    return nonfinite, nonzero, frexp_exp


def _ldexp_real_bits(value: Array, shift: Array, /) -> tuple[Array, Array]:
    """Bit-exact FTZ-immune IEEE-754 ``value * 2**shift`` plus subnormal mask."""
    uint_dtype, width, mant_bits, exp_mask, _ = _real_ieee_spec(value.dtype)
    zero_u = jnp.asarray(0, dtype=uint_dtype)
    one_u = jnp.asarray(1, dtype=uint_dtype)
    m_u = jnp.asarray(mant_bits, dtype=uint_dtype)
    sign_mask = jnp.asarray(1 << (width - 1), dtype=uint_dtype)
    frac_mask = jnp.asarray((1 << mant_bits) - 1, dtype=uint_dtype)
    implicit_one = jnp.asarray(1 << mant_bits, dtype=uint_dtype)
    exp_mask_u = jnp.asarray(exp_mask, dtype=uint_dtype)

    bits = jax.lax.bitcast_convert_type(value, uint_dtype)
    sign = bits & sign_mask
    exp_field = (bits >> m_u) & exp_mask_u
    frac = bits & frac_mask
    is_zero = (exp_field == zero_u) & (frac == zero_u)
    is_special = exp_field == exp_mask_u
    is_subnormal = (exp_field == zero_u) & (frac != zero_u)

    safe_frac = jnp.where(is_subnormal, frac, one_u)
    sub_lshift = jnp.maximum(
        jax.lax.clz(safe_frac).astype(jnp.int32)
        - jnp.asarray(width - 1 - mant_bits, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    sig = jnp.where(
        is_subnormal,
        safe_frac << sub_lshift.astype(uint_dtype),
        implicit_one | frac,
    )
    unbiased_exp_field = jnp.where(
        is_subnormal,
        jnp.asarray(1, dtype=jnp.int32) - sub_lshift,
        exp_field.astype(jnp.int32),
    )
    new_exp_field = unbiased_exp_field + shift.astype(jnp.int32)
    is_overflow = new_exp_field >= jnp.asarray(exp_mask, dtype=jnp.int32)
    is_out_subnormal = new_exp_field <= jnp.asarray(0, dtype=jnp.int32)

    safe_exp = jnp.clip(
        new_exp_field,
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(exp_mask - 1, dtype=jnp.int32),
    ).astype(uint_dtype)
    normal_bits = sign | (safe_exp << m_u) | (sig & frac_mask)

    rshift = jnp.asarray(1, dtype=jnp.int32) - new_exp_field
    underflow = rshift > jnp.asarray(mant_bits + 1, dtype=jnp.int32)
    safe_rshift = jnp.clip(
        rshift,
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(mant_bits + 1, dtype=jnp.int32),
    ).astype(uint_dtype)
    quot = sig >> safe_rshift
    lsb = quot & one_u
    half = one_u << (safe_rshift - one_u)
    rem = sig & ((one_u << safe_rshift) - one_u)
    round_up = ((rem > half) | ((rem == half) & (lsb == one_u))).astype(uint_dtype)
    sub_bits = jnp.where(underflow, sign, sign | (quot + round_up))

    inf_bits = sign | (exp_mask_u << m_u)
    out_bits = jnp.where(
        is_zero | is_special,
        bits,
        jnp.where(
            is_overflow, inf_bits, jnp.where(is_out_subnormal, sub_bits, normal_bits)
        ),
    )
    use_bits = jax.lax.stop_gradient(
        (~is_zero & ~is_special) & (is_subnormal | is_out_subnormal)
    )
    return jax.lax.bitcast_convert_type(out_bits, value.dtype), use_bits


def _ldexp_real(value: Array, shift: Array, /) -> Array:
    if value.dtype == jnp.float16:
        # float16 subnormals (down to 2^-24) are normal in float32, so promoting
        # avoids jnp.ldexp flushing subnormal inputs or underflowing outputs.
        return jnp.ldexp(value.astype(jnp.float32), shift).astype(jnp.float16)
    shift_i32 = shift.astype(jnp.int32)
    y_bits, use_bits = _ldexp_real_bits(value, shift_i32)
    # Normal values keep native jnp.ldexp so both forward- and reverse-mode AD
    # differentiate cleanly, while subnormal paths stay bit-exact under FTZ/DAZ.
    safe_value = jnp.where(use_bits, jnp.zeros_like(value), value)
    y_diff = jnp.ldexp(safe_value, shift_i32)
    return jnp.where(use_bits, y_bits, y_diff)


def _ldexp_array(value: Array, shift: Array, /) -> Array:
    if jnp.iscomplexobj(value):
        return jax.lax.complex(
            _ldexp_real(jnp.real(value), shift),
            _ldexp_real(jnp.imag(value), shift),
        )
    return _ldexp_real(value, shift)


def _scale_for_cast(value: Array, shift: Array, target: np.dtype, /) -> Array:
    work = (
        value.astype(jnp.float32)
        if value.dtype == jnp.float16 and target != jnp.dtype(jnp.float16)
        else value
    )
    return _ldexp_array(work, shift).astype(target)


def _exponent_shift_from_bits(
    max_bits: Array,
    real_dtype: np.dtype,
    zeta: int,
    /,
) -> Array:
    nonfinite, nonzero, raw_exp = _frexp_info_from_bits(max_bits, real_dtype)
    safe = nonzero & ~nonfinite
    bias = jnp.full_like(raw_exp, zeta)
    shift = jnp.where(safe, raw_exp - bias, jnp.zeros_like(raw_exp)).astype(jnp.int32)
    return jax.lax.stop_gradient(shift)


def _leaf_frexp_info(leaf: Array, /) -> tuple[Array, Array, Array]:
    if leaf.size == 0:
        return (
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(-(1 << 30), dtype=jnp.int32),
        )
    max_bits = _max_magnitude_bits(leaf, axis=None)
    nonfinite, nonzero, raw_exp = _frexp_info_from_bits(max_bits, leaf.real.dtype)
    safe_exp = jnp.where(
        nonzero & ~nonfinite, raw_exp, jnp.asarray(-(1 << 30), dtype=jnp.int32)
    )
    return nonfinite, nonzero, safe_exp


def power_of_two_scale_columns(
    columns: ArrayLike,
    /,
    *,
    target_dtype: DTypeLike,
    exponent_bias: int | None = None,
    collective_max: Callable[[Array], Array] | None = None,
) -> tuple[Array, Array]:
    """Scale column blocks ``(..., n, k)`` by exact powers of two and cast.

    Computes one integer binary exponent shift per column along axis ``-2``
    using component-wise magnitudes (``max(|Re|, |Im|)`` for complex arrays),
    applies ``ldexp(..., -shift)`` in the parent dtype, and casts to
    ``target_dtype``. Zero or non-finite columns receive a shift of zero.
    """
    columns_ = jnp.asarray(columns)
    if columns_.ndim < 2:
        raise ValueError(
            f"columns must have at least two dimensions (..., n, k); got {columns_.shape}."
        )
    if not jnp.issubdtype(columns_.dtype, jnp.inexact):
        raise TypeError(f"columns must have an inexact dtype; got {columns_.dtype}.")
    target, zeta = _resolve_target(target_dtype, exponent_bias)
    _validate_complex_compatibility(columns_.dtype, target, "columns")
    if collective_max is not None and not callable(collective_max):
        raise TypeError("collective_max must be callable or None.")

    real_dtype = columns_.real.dtype
    uint_dtype = _real_ieee_spec(real_dtype)[0]
    if columns_.shape[-2] == 0:
        col_max_bits = jnp.zeros(
            columns_.shape[:-2] + (columns_.shape[-1],),
            dtype=uint_dtype,
        )
    else:
        col_max_bits = _max_magnitude_bits(columns_, axis=-2)

    if collective_max is not None:
        col_max_float = jax.lax.bitcast_convert_type(col_max_bits, real_dtype)
        col_max_bits = _real_magnitude_bits(collective_max(col_max_float))

    shift = _exponent_shift_from_bits(col_max_bits, real_dtype, zeta)
    scaled = _scale_for_cast(columns_, -shift[..., None, :], target)
    return scaled, shift


def _restoration_exponents(value: ArrayLike, name: str, /) -> Array:
    # Beyond ±4096 every supported finite nonzero format, including binary64
    # subnormals, has already overflowed or rounded to zero. Bound BEFORE int32
    # arithmetic and before host input canonicalization when JAX x64 is off.
    bound = 4096
    if isinstance(value, int) and not isinstance(value, bool):
        return jnp.asarray(max(-bound, min(bound, value)), dtype=jnp.int32)
    if (
        isinstance(value, (np.ndarray, np.integer))
        and value.dtype.itemsize >= 4
        and np.issubdtype(value.dtype, np.integer)
    ):
        lower = max(-bound, np.iinfo(value.dtype).min)
        return jnp.asarray(np.clip(value, lower, bound).astype(np.int32, copy=False))
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.integer):
        raise TypeError(f"{name} must have an integer dtype; got {array.dtype}.")
    if array.dtype.itemsize >= 2:
        lower = max(-bound, np.iinfo(array.dtype).min)
        array = jnp.clip(
            array, jnp.asarray(lower, array.dtype), jnp.asarray(bound, array.dtype)
        )
    return array.astype(jnp.int32)


def power_of_two_unscale_columns(
    columns: ArrayLike,
    exponents: ArrayLike,
    /,
    *,
    output_dtype: DTypeLike,
) -> Array:
    """Promote scaled column blocks to ``output_dtype`` and restore exponents."""
    columns_ = jnp.asarray(columns)
    exponents_ = _restoration_exponents(exponents, "exponents")
    if columns_.ndim < 2:
        raise ValueError(
            f"columns must have at least two dimensions (..., n, k); got {columns_.shape}."
        )
    if not jnp.issubdtype(columns_.dtype, jnp.inexact):
        raise TypeError(f"columns must have an inexact dtype; got {columns_.dtype}.")
    expected_shape = columns_.shape[:-2] + (columns_.shape[-1],)
    if exponents_.shape != expected_shape:
        raise ValueError(
            f"exponents must have shape {expected_shape}; got {exponents_.shape}."
        )
    out_dtype, _ = _resolve_target(output_dtype, None)
    _validate_complex_compatibility(columns_.dtype, out_dtype, "columns")

    promoted = columns_.astype(out_dtype)
    shift = exponents_
    return _ldexp_array(promoted, shift[..., None, :])


def power_of_two_scale_tree(
    tree: PyTree[ArrayLike],
    /,
    *,
    target_dtype: DTypeLike,
    exponent_bias: int | None = None,
) -> tuple[PyTree[Array], Array]:
    """Scale every array leaf of ``tree`` by one shared power of two and cast."""
    target, zeta = _resolve_target(target_dtype, exponent_bias)
    leaves, treedef = jax.tree.flatten(tree)
    if not leaves:
        return tree, jnp.asarray(0, dtype=jnp.int32)

    arrays = [jnp.asarray(leaf) for leaf in leaves]
    for leaf in arrays:
        if not jnp.issubdtype(leaf.dtype, jnp.inexact):
            raise TypeError(f"tree leaves must have inexact dtypes; got {leaf.dtype}.")
        _validate_complex_compatibility(leaf.dtype, target, "tree leaf")

    any_nonfinite, any_nonzero, max_exp = _leaf_frexp_info(arrays[0])
    for leaf in arrays[1:]:
        leaf_nonfinite, leaf_nonzero, leaf_exp = _leaf_frexp_info(leaf)
        any_nonfinite = any_nonfinite | leaf_nonfinite
        any_nonzero = any_nonzero | leaf_nonzero
        max_exp = jnp.maximum(max_exp, leaf_exp)

    safe = any_nonzero & ~any_nonfinite
    shift = jax.lax.stop_gradient(
        jnp.where(
            safe,
            max_exp - jnp.asarray(zeta, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ).astype(jnp.int32)
    )
    neg_shift = -shift
    scaled_leaves = [
        _scale_for_cast(leaf, jnp.reshape(neg_shift, (1,) * leaf.ndim), target)
        for leaf in arrays
    ]
    return jax.tree.unflatten(treedef, scaled_leaves), shift


def power_of_two_unscale_tree(
    tree: PyTree[ArrayLike],
    exponent: ArrayLike,
    /,
    *,
    output_dtype: DTypeLike,
) -> PyTree[Array]:
    """Promote every array leaf of ``tree`` to ``output_dtype`` and restore ``exponent``."""
    out_dtype, _ = _resolve_target(output_dtype, None)
    exponent_ = _restoration_exponents(exponent, "exponent")
    if exponent_.ndim != 0:
        raise ValueError(f"exponent must be a scalar array; got shape {exponent_.shape}.")
    leaves, treedef = jax.tree.flatten(tree)
    if not leaves:
        return tree

    shift = exponent_
    unscaled_leaves: list[Array] = []
    for leaf in leaves:
        array = jnp.asarray(leaf)
        if not jnp.issubdtype(array.dtype, jnp.inexact):
            raise TypeError(f"tree leaves must have inexact dtypes; got {array.dtype}.")
        _validate_complex_compatibility(array.dtype, out_dtype, "tree leaf")
        promoted = array.astype(out_dtype)
        unscaled_leaves.append(
            _ldexp_array(promoted, jnp.reshape(shift, (1,) * promoted.ndim))
        )
    return jax.tree.unflatten(treedef, unscaled_leaves)


__all__ = [
    "PrecisionCastScaling",
    "default_exponent_bias",
    "power_of_two_scale_columns",
    "power_of_two_scale_tree",
    "power_of_two_unscale_columns",
    "power_of_two_unscale_tree",
]
