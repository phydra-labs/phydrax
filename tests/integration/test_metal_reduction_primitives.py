"""Bounded primitive qualification on the real, explicitly selected MPS device.

Host NumPy calculations are independent references, never numerical fallbacks.
Run this device file with METAL_STARTUP_ENVIRONMENT (mps only, x64 enabled).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from phydrax._jax_config import default_device
from phydrax.linalg._low_rank_updates import _array_tree_lineage
from tests._support.metal_qualification import metal_device, record_metal_execution


pytestmark = pytest.mark.metal_native

type RecordProperty = Callable[[str, object], None]


@pytest.fixture
def device() -> Iterator[jax.Device]:
    selected = metal_device()
    with default_device(selected):
        yield selected


def _put(value: np.ndarray, device: jax.Device) -> jax.Array:
    result = jax.device_put(value, device)
    assert result.dtype == value.dtype
    return result


def _assert_float_bits(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(
        actual.view(np.uint32)[valid], expected.view(np.uint32)[valid]
    )


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize(
    "case", ["ordinary", "empty-reduced", "no-axes", "scalar", "empty-output"]
)
def test_reduce_extrema_initial_values_and_empty_axes(
    device: jax.Device, record_property: RecordProperty, kind: str, case: str
) -> None:
    shape, axes = {
        "ordinary": ((2, 3), (1,)),
        "empty-reduced": ((2, 0), (1,)),
        "no-axes": ((2, 3), ()),
        "scalar": ((), ()),
        "empty-output": ((0, 3), (1,)),
    }[case]
    host = (np.arange(np.prod(shape, dtype=np.int64), dtype=np.float32) - 3).reshape(
        shape
    )
    # lax.reduce requires an identity init; StableHLO's reduce schedule may
    # insert any number of init leaves (spec.md, reduce / Semantics).
    # Unlike NumPy's seed-once initial, a nonidentity init is not portable:
    # https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce.html
    initial = np.float32(-np.inf if kind == "max" else np.inf)
    reducer = lax.max if kind == "max" else lax.min
    reference = np.maximum if kind == "max" else np.minimum
    result = jax.jit(lambda x, init: lax.reduce(x, init, reducer, axes))(
        _put(host, device), _put(np.asarray(initial), device)
    )
    expected = reference.reduce(host, axis=axes, initial=initial)
    _assert_float_bits(np.asarray(result), np.asarray(expected, dtype=np.float32))
    record_metal_execution(record_property, result)


def test_neutral_sum_and_mean_scientific_axes(
    device: jax.Device, record_property: RecordProperty
) -> None:
    # Every partial sum is exactly representable, irrespective of reassociation.
    # Ordinary add reductions must not acquire a compensation policy.
    host = np.asarray([[[1, 2, 3], [4, 5, 6]], [[-4, -3, -2], [7, 8, 9]]], np.float32)
    cancellation = np.asarray([2**12, 1, -(2**12)], np.float32)
    empty = np.empty((2, 0), np.float32)

    @jax.jit
    def program(x: jax.Array, y: jax.Array, z: jax.Array) -> tuple[jax.Array, ...]:
        return (
            jnp.sum(x, axis=(0, 2)),
            jnp.mean(x, axis=(0, 2)),
            jnp.sum(y),
            jnp.sum(z, axis=1),
        )

    results = program(_put(host, device), _put(cancellation, device), _put(empty, device))
    references = (
        host.astype(np.float64).sum(axis=(0, 2)),
        host.astype(np.float64).mean(axis=(0, 2)),
        np.asarray(1, np.float32),
        np.zeros(2, np.float32),
    )
    for result, expected in zip(results, references, strict=True):
        assert result.dtype == np.float32
        np.testing.assert_allclose(np.asarray(result), expected, rtol=2**-22, atol=0)
    record_metal_execution(record_property, *results)


@pytest.mark.parametrize("large_index", [0, 500_000, 1_000_000])
def test_long_mixed_magnitude_sum_host64_accuracy(
    device: jax.Device, record_property: RecordProperty, large_index: int
) -> None:
    host = np.full(1_000_001, np.float32(1e-8), np.float32)
    host[large_index] = np.float32(1)
    expected = host.astype(np.float64).sum()
    result = jax.jit(jnp.sum)(_put(host, device))
    assert result.dtype == np.float32
    # Predeclared absolute error budget: two parts per million near unity,
    # retaining at least 99.98% of the small terms' 0.01 contribution.
    # This is an accuracy contract for this well-conditioned positive fixture,
    # not a pinned FP32 tree/order or a compensation requirement. A sequential
    # FP32 fold starting with 1 loses the entire small-term contribution.
    np.testing.assert_allclose(np.asarray(result), expected, rtol=0, atol=2e-6)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("axes", [(0,), (1,), (0, 2), (0, 1, 2)])
def test_parallel_sum_arbitrary_axes_declared_fp32(
    device: jax.Device, record_property: RecordProperty, axes: tuple[int, ...]
) -> None:
    host = ((np.arange(257 * 3 * 129) % 31) - 15).astype(np.float32).reshape(257, 3, 129)
    result = jax.jit(lambda x: jnp.sum(x, axis=axes))(_put(host, device))
    assert result.dtype == np.float32
    # All partial sums fit exactly in FP32, independently of the ordinary tree.
    expected = host.astype(np.float64).sum(axis=axes)
    np.testing.assert_array_equal(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize(
    "dtype_name",
    ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"],
)
@pytest.mark.parametrize("kind", ["sum", "prod"])
@pytest.mark.parametrize("axes", [(0,), (0, 2), (0, 1, 2)])
def test_associative_integer_reduction_exact_declared_width(
    device: jax.Device,
    record_property: RecordProperty,
    dtype_name: str,
    kind: str,
    axes: tuple[int, ...],
) -> None:
    dtype = np.dtype(dtype_name)
    width = np.iinfo(dtype).bits
    # Odd high-bit operands exercise multiplication and modular overflow,
    # including values far outside floating-point exact-integer ranges.
    raw = np.arange(33 * 3 * 65, dtype=np.uint64) * np.uint64(2)
    raw += np.uint64((1 << (width - 2)) + 1)
    host = raw.astype(dtype).reshape(33, 3, 65)
    reducer = lax.add if kind == "sum" else lax.mul
    initial = np.asarray(0 if kind == "sum" else 1, dtype=dtype)
    result = jax.jit(lambda x, init: lax.reduce(x, init, reducer, axes))(
        _put(host, device), _put(initial, device)
    )
    reference = np.add if kind == "sum" else np.multiply
    expected = reference.reduce(host, axis=axes, dtype=dtype)
    assert result.dtype == dtype
    np.testing.assert_array_equal(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("kind", ["all", "any"])
@pytest.mark.parametrize("axes", [(0,), (0, 2), (0, 1, 2)])
def test_associative_boolean_reduction_exact(
    device: jax.Device,
    record_property: RecordProperty,
    kind: str,
    axes: tuple[int, ...],
) -> None:
    host = (np.arange(257 * 3 * 129).reshape(257, 3, 129) % 7) == 0
    host[:, 1, :] = True
    host[:, 2, :] = False
    reducer = lax.bitwise_and if kind == "all" else lax.bitwise_or
    initial = np.asarray(kind == "all", dtype=np.bool_)
    result = jax.jit(lambda x, init: lax.reduce(x, init, reducer, axes))(
        _put(host, device), _put(initial, device)
    )
    reference = np.all if kind == "all" else np.any
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(np.asarray(result), reference(host, axis=axes))
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("kind", ["sum", "prod", "all", "any", "xor"])
@pytest.mark.parametrize("case", ["empty-reduced", "no-axes", "scalar", "empty-output"])
def test_associative_reduction_empty_and_no_axes(
    device: jax.Device, record_property: RecordProperty, kind: str, case: str
) -> None:
    shape, axes = {
        "empty-reduced": ((2, 0), (1,)),
        "no-axes": ((2, 3), ()),
        "scalar": ((), ()),
        "empty-output": ((0, 3), (1,)),
    }[case]
    dtype = np.dtype(np.bool_ if kind in ("all", "any") else np.int64)
    host = (np.arange(np.prod(shape, dtype=np.int64)) % 3).astype(dtype).reshape(shape)
    reducer, reference, identity = {
        "sum": (lax.add, np.add, 0),
        "prod": (lax.mul, np.multiply, 1),
        "all": (lax.bitwise_and, np.bitwise_and, True),
        "any": (lax.bitwise_or, np.bitwise_or, False),
        "xor": (lax.bitwise_xor, np.bitwise_xor, 0),
    }[kind]
    initial = np.asarray(identity, dtype=dtype)
    result = jax.jit(lambda x, init: lax.reduce(x, init, reducer, axes))(
        _put(host, device), _put(initial, device)
    )
    expected = reference.reduce(host, axis=axes, initial=initial, dtype=dtype)
    assert result.dtype == dtype
    np.testing.assert_array_equal(np.asarray(result), expected)
    record_metal_execution(record_property, result)


_BITWISE_DTYPES = [
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
]


def _bit_pattern(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    count = int(np.prod(shape, dtype=np.int64))
    # Odd-multiplier mixing reaches every bit of the 64-bit word, including the
    # top (sign) bit, so truncation exercises every declared width.
    raw = np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    raw ^= raw >> np.uint64(29)
    if dtype == np.bool_:
        return ((raw >> np.uint64(63)) == 1).reshape(shape)
    return raw.astype(dtype).reshape(shape)


def _xor_initial(dtype: np.dtype, kind: str) -> np.ndarray:
    if kind == "neutral":
        return np.zeros((), dtype)
    if dtype == np.bool_:
        return np.asarray(True)
    top = np.asarray(1 << (np.iinfo(dtype).bits - 1), np.uint64)
    return top.astype(dtype)


# The neutral (zero/False) initial value is the portable lax.reduce contract and
# the one the lineage consumer uses; it is the primary qualification.
# "nonidentity-plugin-specific" pins THIS plugin's bounded serial shader, which
# folds the supplied initial value exactly once per output. That is NOT a
# portable lax.reduce/StableHLO contract: StableHLO intersperses "an
# implementation-defined amount of init_values at implementation-defined
# positions" (StableHLO spec, reduce), so programs must not rely on a
# non-identity XOR initial value:
# https://github.com/openxla/stablehlo/blob/908d6b7a21b3f02772671e0dd83c47f937015e81/docs/spec.md#reduce


@pytest.mark.parametrize("dtype_name", _BITWISE_DTYPES)
@pytest.mark.parametrize("axes", [(0,), (0, 2), (0, 1, 2)])
@pytest.mark.parametrize("initial_kind", ["neutral", "nonidentity-plugin-specific"])
def test_xor_reduction_exact_declared_width_and_initial(
    device: jax.Device,
    record_property: RecordProperty,
    dtype_name: str,
    axes: tuple[int, ...],
    initial_kind: str,
) -> None:
    dtype = np.dtype(dtype_name)
    host = _bit_pattern((33, 3, 65), dtype)
    initial = _xor_initial(dtype, initial_kind)
    result = jax.jit(lambda x, init: lax.reduce(x, init, lax.bitwise_xor, axes))(
        _put(host, device), _put(initial, device)
    )
    # Neutral: the portable result. Non-identity: this plugin folds the initial
    # value exactly once per output (implementation-specific, see above).
    expected = np.bitwise_xor(
        np.bitwise_xor.reduce(host, axis=axes, dtype=dtype), initial
    )
    actual = np.asarray(result)
    assert actual.dtype == expected.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("dtype_name", ["bool", "int8", "uint64"])
@pytest.mark.parametrize("layout", ["long-axis", "many-outputs"])
def test_xor_reduction_long_axes_and_many_outputs(
    device: jax.Device, record_property: RecordProperty, dtype_name: str, layout: str
) -> None:
    shape, axes = {
        "long-axis": ((1_048_577,), (0,)),
        "many-outputs": ((17, 65_536), (0,)),
    }[layout]
    dtype = np.dtype(dtype_name)
    host = _bit_pattern(shape, dtype)
    initial = _xor_initial(dtype, "neutral")
    result = jax.jit(lambda x, init: lax.reduce(x, init, lax.bitwise_xor, axes))(
        _put(host, device), _put(initial, device)
    )
    expected = np.bitwise_xor(
        np.bitwise_xor.reduce(host, axis=axes, dtype=dtype), initial
    )
    actual = np.asarray(result)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    record_metal_execution(record_property, result)


_WINDOW_CASES = {
    "padded": ((4,), (3,), (2,), ((1, 2),), (1,), (1,)),
    "cumulative": ((4,), (4,), (1,), ((3, 0),), (1,), (1,)),
    "dilated": ((4,), (3,), (1,), ((2, 1),), (2,), (2,)),
    "cropped-two-axis": ((2, 3), (2, 2), (1, 2), ((1, 0), (-1, 2)), (2, 1), (1, 2)),
    "empty-input": ((0,), (2,), (1,), ((1, 2),), (1,), (1,)),
    "scalar": ((), (), (), (), (), ()),
}


def _window_reference(
    host: np.ndarray,
    initial: np.generic,
    kind: str,
    window: tuple[int, ...],
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    base_dilation: tuple[int, ...],
    window_dilation: tuple[int, ...],
) -> np.ndarray:
    shape = tuple(
        max(
            0,
            (
                (0 if size == 0 else (size - 1) * base + 1)
                + low
                + high
                - ((width - 1) * dilation + 1)
            )
            // stride
            + 1,
        )
        for size, base, (low, high), width, dilation, stride in zip(
            host.shape,
            base_dilation,
            padding,
            window,
            window_dilation,
            strides,
            strict=True,
        )
    )
    result = np.empty(shape, host.dtype)
    combine = {
        "max": np.maximum,
        "min": np.minimum,
        "sum": np.add,
        "prod": np.multiply,
        "xor": np.bitwise_xor,
    }[kind]
    # This small host-only oracle enumerates specified padding/dilation slots;
    # it does not call JAX, MLX, or the plugin under qualification.
    # All callers use neutral init values: extra init leaves cannot change the
    # result, while padding/dilation slots still contribute the specified init.
    for output in np.ndindex(shape):
        accumulator = initial
        for coordinate in np.ndindex(window):
            padded = tuple(
                o * s - pad[0] + w * dilation
                for o, s, pad, w, dilation in zip(
                    output, strides, padding, coordinate, window_dilation, strict=True
                )
            )
            valid = all(
                p >= 0 and p % base == 0 and p // base < size
                for p, base, size in zip(padded, base_dilation, host.shape, strict=True)
            )
            index = tuple(
                p // base for p, base in zip(padded, base_dilation, strict=True)
            )
            value = host[index] if valid else initial
            accumulator = host.dtype.type(combine(accumulator, value))
        result[output] = accumulator
    return result


@pytest.mark.parametrize("kind", ["max", "min", "sum", "prod"])
@pytest.mark.parametrize("case", list(_WINDOW_CASES))
def test_reduce_window_padding_dilation_and_initial_values(
    device: jax.Device, record_property: RecordProperty, kind: str, case: str
) -> None:
    shape, window, strides, padding, base, dilation = _WINDOW_CASES[case]
    size = int(np.prod(shape, dtype=np.int64))
    host = ((np.arange(size, dtype=np.float32) % 5) - 2).reshape(shape)
    initial = np.float32({"max": -np.inf, "min": np.inf, "sum": 0, "prod": 1}[kind])
    reducer = {"max": lax.max, "min": lax.min, "sum": lax.add, "prod": lax.mul}[kind]
    result = jax.jit(
        lambda x, init: lax.reduce_window(
            x,
            init,
            reducer,
            window,
            strides,
            padding,
            base_dilation=base,
            window_dilation=dilation,
        )
    )(_put(host, device), _put(np.asarray(initial), device))
    expected = _window_reference(
        host, initial, kind, window, strides, padding, base, dilation
    )
    _assert_float_bits(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("dtype_name", ["bool", "int8", "uint64"])
@pytest.mark.parametrize("case", list(_WINDOW_CASES))
def test_reduce_window_xor_exact_padding_and_dilation(
    device: jax.Device, record_property: RecordProperty, dtype_name: str, case: str
) -> None:
    shape, window, strides, padding, base, dilation = _WINDOW_CASES[case]
    dtype = np.dtype(dtype_name)
    host = _bit_pattern(shape, dtype)
    initial = np.zeros((), dtype)
    result = jax.jit(
        lambda x, init: lax.reduce_window(
            x,
            init,
            lax.bitwise_xor,
            window,
            strides,
            padding,
            base_dilation=base,
            window_dilation=dilation,
        )
    )(_put(host, device), _put(initial, device))
    expected = _window_reference(
        host, dtype.type(0), "xor", window, strides, padding, base, dilation
    )
    actual = np.asarray(result)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_reduce_extrema_nan_and_signed_zero(
    device: jax.Device, record_property: RecordProperty, kind: str
) -> None:
    host = np.asarray(
        [[-0.0, 0.0], [-0.0, -0.0], [0.0, 0.0], [np.nan, 1.0], [1.0, np.nan]], np.float32
    )
    reducer = lax.max if kind == "max" else lax.min
    initial = np.asarray(-np.inf if kind == "max" else np.inf, np.float32)
    result = jax.jit(lambda x, init: lax.reduce(x, init, reducer, (1,)))(
        _put(host, device), _put(initial, device)
    )
    expected = np.asarray(
        [0.0 if kind == "max" else -0.0, -0.0, 0.0, np.nan, np.nan], np.float32
    )
    _assert_float_bits(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("index_kind", ["int64", "uint64"])
def test_paired_arg_reduction_full_width_ties_and_nan(
    device: jax.Device, record_property: RecordProperty, kind: str, index_kind: str
) -> None:
    dtype = np.dtype(index_kind)
    offset = 2**63 if index_kind == "uint64" else 2**60
    indices = np.asarray([[9, 3, 5], [8, 6, 2], [7, 1, 4]], dtype=dtype) + np.asarray(
        offset, dtype=dtype
    )
    host = np.asarray([[4, 4, 4], [np.nan, 5, np.nan], [-0.0, 0.0, -0.0]], np.float32)
    initial = np.asarray(-np.inf if kind == "max" else np.inf, np.float32)
    initial_index = np.asarray(np.iinfo(dtype).max, dtype=dtype)

    def reducer(
        left: tuple[jax.Array, jax.Array], right: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        a, ai = left
        b, bi = right
        nan_a, nan_b = a != a, b != b
        better = (a > b) if kind == "max" else (a < b)
        better = better | (nan_a & ~nan_b)
        equal = (a == b) | (nan_a & nan_b)
        choose_left = better | (equal & (ai < bi))
        return lax.select(choose_left, a, b), lax.select(choose_left, ai, bi)

    @jax.jit
    def program(
        x: jax.Array, ids: jax.Array, init: jax.Array, init_id: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return lax.reduce((x, ids), (init, init_id), reducer, (1,))

    result, index = program(
        _put(host, device),
        _put(indices, device),
        _put(initial, device),
        _put(initial_index, device),
    )
    assert index.dtype == dtype
    np.testing.assert_array_equal(np.asarray(index), indices[np.arange(3), [1, 2, 1]])
    _assert_float_bits(np.asarray(result), np.asarray([4, np.nan, 0.0], np.float32))
    record_metal_execution(record_property, result, index)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_jax_arg_reduction_declares_int64_and_uses_first_tie(
    device: jax.Device, record_property: RecordProperty, kind: str
) -> None:
    host = np.asarray([[2, 2, 2], [np.nan, 3, np.nan], [-0.0, 0.0, -0.0]], np.float32)
    operation = jnp.argmax if kind == "max" else jnp.argmin
    result = jax.jit(lambda x: operation(x, axis=1))(_put(host, device))
    assert result.dtype == np.int64
    np.testing.assert_array_equal(np.asarray(result), np.zeros(3, np.int64))
    record_metal_execution(record_property, result)


def test_sign_preserves_nan_signed_zero_and_subnormal_sign(
    device: jax.Device, record_property: RecordProperty
) -> None:
    bits = np.asarray(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x807FFFFF,
            0x3F800000,
            0xBF800000,
            0x7F800000,
            0xFF800000,
            0x7FC01234,
            0xFFC05678,
        ],
        np.uint32,
    )
    host = bits.view(np.float32)
    result = jax.jit(lax.sign)(_put(host, device))
    # NumPy sign need not preserve -0, whereas StableHLO sign must.
    expected = np.where(host == 0, host, np.sign(host)).astype(np.float32)
    _assert_float_bits(np.asarray(result), expected)
    # Also require the unchanged payload for the quiet NaNs in this fixture.
    np.testing.assert_array_equal(np.asarray(result).view(np.uint32)[-2:], bits[-2:])
    record_metal_execution(record_property, result)


def test_floating_remainder_extreme_exponents_subnormals_and_special_values(
    device: jax.Device, record_property: RecordProperty
) -> None:
    positive_bits = np.asarray(
        [
            0,
            1,
            2,
            0x007FFFFF,
            0x00800000,
            0x00800001,
            0x3DCCCCCD,
            0x3F800000,
            0x40400000,
            0x4B800001,
            0x7F000001,
            0x7F7FFFFF,
            0x7F800000,
            0x7FC01234,
        ],
        np.uint32,
    )
    signed = np.concatenate((positive_bits, positive_bits | np.uint32(0x80000000))).view(
        np.float32
    )
    lhs, rhs = np.broadcast_arrays(signed[:, None], signed[None, :])
    lhs, rhs = lhs.copy(), rhs.copy()
    with np.errstate(invalid="ignore", divide="ignore", under="ignore"):
        expected = np.fmod(lhs, rhs)
    result = jax.jit(lax.rem)(_put(lhs, device), _put(rhs, device))
    _assert_float_bits(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("index_kind", ["int64", "uint64"])
def test_integer_remainder_never_passes_through_float(
    device: jax.Device, record_property: RecordProperty, index_kind: str
) -> None:
    dtype = np.dtype(index_kind)
    if index_kind == "int64":
        left = [-(2**63), -(2**61) - 17, -17, 0, 17, 2**61 + 17, 2**63 - 1]
        right = [7, -(2**53) - 1, 5, -7, -5, 2**53 + 3, -11]
    else:
        left = [0, 17, 2**53 + 1, 2**63, 2**64 - 1, 2**64 - 5, 2**61 + 17]
        right = [7, 5, 11, 2**53 + 1, 2**63 + 3, 17, 2**53 + 3]
    expected = np.asarray(
        [
            (abs(a) % abs(b)) * (-1 if a < 0 else 1)
            for a, b in zip(left, right, strict=True)
        ],
        dtype=dtype,
    )
    result = jax.jit(lax.rem)(
        _put(np.asarray(left, dtype=dtype), device),
        _put(np.asarray(right, dtype=dtype), device),
    )
    assert result.dtype == dtype
    np.testing.assert_array_equal(np.asarray(result), expected)
    record_metal_execution(record_property, result)


def test_cbrt_fp32_ulp_bound_and_special_values(
    device: jax.Device, record_property: RecordProperty
) -> None:
    bits = [0, 1, 2, 0x007FFFFF, 0x7F800000, 0x7FC01234]
    bits += [
        (exponent << 23) | fraction
        for exponent in (1, 2, 5, 32, 64, 126, 127, 128, 191, 252, 254)
        for fraction in (0, 1, 0x400000, 0x7FFFFF)
    ]
    positive = np.asarray(bits, np.uint32)
    host = np.concatenate((positive, positive | np.uint32(0x80000000))).view(np.float32)
    host = np.concatenate(
        (host, np.asarray([-27, -8, -1, 0.125, 1, 8, 27, 64], np.float32))
    )
    expected = np.cbrt(host.astype(np.float64)).astype(np.float32)
    result = jax.jit(lax.cbrt)(_put(host, device))
    actual = np.asarray(result)
    assert actual.dtype == np.float32
    special = ~np.isfinite(expected) | (expected == 0)
    _assert_float_bits(actual[special], expected[special])
    finite = ~special
    np.testing.assert_array_equal(
        np.signbit(actual[finite]), np.signbit(expected[finite])
    )
    actual_magnitude = (actual[finite].view(np.uint32) & np.uint32(0x7FFFFFFF)).astype(
        np.int64
    )
    expected_magnitude = (
        expected[finite].view(np.uint32) & np.uint32(0x7FFFFFFF)
    ).astype(np.int64)
    ulp_error = np.abs(actual_magnitude - expected_magnitude)
    assert np.all(ulp_error <= 2), f"FP32 cbrt exceeds two ULP: {ulp_error.tolist()}"
    record_metal_execution(record_property, result)


_WORD_MASK = (1 << 64) - 1


def _host_lineage_words(leaf: np.ndarray) -> list[int]:
    parts = (leaf.real, leaf.imag) if np.iscomplexobj(leaf) else (leaf,)
    words: list[int] = []
    for part in parts:
        contiguous = np.ascontiguousarray(part)
        if contiguous.dtype.kind == "f":
            contiguous = contiguous.view(f"u{contiguous.dtype.itemsize}")
        # Python integers: signed values sign-extend to 64 bits, bools are 0/1.
        words.extend(int(value) & _WORD_MASK for value in contiguous.ravel().tolist())
    return words


def _host_tree_lineage(leaves: list[np.ndarray]) -> tuple[int, int]:
    # Independent arbitrary-precision host bit mix of the documented lineage
    # formula; it calls neither JAX nor the plugin under qualification.
    prime = 1099511628211
    mixer = 11400714819323198485
    first, second = 1469598103934665603, 1099511628211
    for leaf_index, leaf in enumerate(leaves):
        words = _host_lineage_words(leaf)
        if not words:
            continue
        salt = (leaf_index + 1) * mixer
        mixed = [
            word ^ (((index + 1) * mixer + salt) & _WORD_MASK)
            for index, word in enumerate(words)
        ]
        folded = 0
        for value in mixed:
            folded ^= value
        first = ((first ^ folded) * prime) & _WORD_MASK
        second = (
            second + sum((value ^ (value >> 29)) * prime for value in mixed)
        ) & _WORD_MASK
    return first, second


def _lineage_leaves() -> list[np.ndarray]:
    return [
        np.asarray([[0.0, 1.5, -2.25], [3.0e38, np.inf, -7.0]], np.float32),
        np.asarray([-1, 2**62 + 5, -(2**63)], np.int64),
        np.asarray([2**64 - 1, 2**63, 12345], np.uint64),
        np.zeros((0,), np.float32),
        np.asarray([True, False, True]),
        np.asarray([1 + 2j, -0.5 + 0.25j], np.complex64),
        np.asarray([-128, 127, -1], np.int8),
    ]


def _flip_bit(
    leaves: list[np.ndarray], leaf: int, index: tuple[int, ...], bit: int
) -> list[np.ndarray]:
    changed = [value.copy() for value in leaves]
    unsigned = changed[leaf].view(f"u{changed[leaf].dtype.itemsize}")
    unsigned[index] ^= np.asarray(1 << bit, unsigned.dtype)
    return changed


def test_array_tree_lineage_uint64_matches_independent_host_mix(
    device: jax.Device, record_property: RecordProperty
) -> None:
    base = _lineage_leaves()
    variants = {
        "base": base,
        "uint64-bit-63": _flip_bit(base, 2, (2,), 63),
        "int64-bit-63": _flip_bit(base, 1, (1,), 63),
        "int8-sign-extension": _flip_bit(base, 6, (1,), 7),
        "float32-sign-of-zero": _flip_bit(base, 0, (0, 0), 31),
    }
    program = jax.jit(_array_tree_lineage)
    results = []
    observed: dict[str, tuple[int, int]] = {}
    for name, leaves in variants.items():
        result = program(tuple(_put(leaf, device) for leaf in leaves))
        actual = np.asarray(result)
        assert actual.dtype == np.uint64 and actual.shape == (2,), name
        expected = _host_tree_lineage(leaves)
        # Identical to the formula's host value: existing lineage IDs are unchanged.
        assert tuple(int(value) for value in actual.tolist()) == expected, name
        observed[name] = expected
        results.append(result)
    # Each single high-bit change, including sign extension into the upper 32
    # bits of a 64-bit word, changes the lineage of that tree. Variants are not
    # required to differ from each other: a bit-63 flip contributes the same
    # delta to the XOR fold and the wrapped sum whichever word it hits, so
    # uint64-bit-63 and int64-bit-63 share one lineage by construction.
    for name, lineage in observed.items():
        if name != "base":
            assert lineage != observed["base"], name
    record_metal_execution(record_property, *results)


def _ieee754_float32_extrema(
    values: np.ndarray, initial: np.float32, kind: str, axis: int
) -> np.ndarray:
    # Independent host IEEE-754 oracle for StableHLO maximum/minimum:
    # NaN propagates from any lane; +0.0 > -0.0 for signed-zero tie-breaking.
    moved = np.moveaxis(np.asarray(values, dtype=np.float32), axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    out = np.empty(flat.shape[0], dtype=np.float32)
    init_is_nan = bool(np.isnan(initial))
    init_arr = np.asarray([initial], dtype=np.float32)
    for idx in range(flat.shape[0]):
        row = flat[idx]
        if init_is_nan or bool(np.any(np.isnan(row))):
            out[idx] = np.float32(np.nan)
            continue
        combined = np.concatenate((init_arr, row))
        extreme = np.max(combined) if kind == "max" else np.min(combined)
        if extreme == np.float32(0.0):
            zero_bits = combined[combined == np.float32(0.0)].view(np.uint32)
            bits = (
                np.bitwise_and.reduce(zero_bits)
                if kind == "max"
                else np.bitwise_or.reduce(zero_bits)
            )
            out[idx] = np.asarray(bits, dtype=np.uint32).view(np.float32)
        else:
            out[idx] = np.float32(extreme)
    return out.reshape(moved.shape[:-1])


@pytest.mark.parametrize("kind", ["max", "min"])
def test_parallel_float32_extrema_large_nan_signed_zero_and_init(
    device: jax.Device, record_property: RecordProperty, kind: str
) -> None:
    count = 1_048_576
    reducer = lax.max if kind == "max" else lax.min
    identity = np.float32(-np.inf if kind == "max" else np.inf)
    program = jax.jit(lambda x, init: lax.reduce(x, init, reducer, (0,)))
    init_dev = _put(np.asarray(identity, dtype=np.float32), device)
    results: list[jax.Array] = []

    ordinary = ((np.arange(count, dtype=np.int64) * 37) % 10_000 - 5_000).astype(
        np.float32
    ) / np.float32(1000.0)
    ordinary[333_333] = np.float32(7.5)
    ordinary[777_777] = np.float32(-7.5)
    res_ordinary = program(_put(ordinary, device), init_dev)
    expected_ordinary = np.asarray(7.5 if kind == "max" else -7.5, dtype=np.float32)
    _assert_float_bits(np.asarray(res_ordinary), expected_ordinary)
    results.append(res_ordinary)

    for nan_index in (0, 257, count // 2, count - 1):
        with_nan = ordinary.copy()
        with_nan[nan_index] = np.float32(np.nan)
        res_nan = program(_put(with_nan, device), init_dev)
        _assert_float_bits(np.asarray(res_nan), np.asarray(np.nan, dtype=np.float32))
        results.append(res_nan)

    all_neg_zero = np.full(count, np.float32(-0.0), dtype=np.float32)
    res_all_neg = program(_put(all_neg_zero, device), init_dev)
    actual_all_neg = np.asarray(res_all_neg)
    assert actual_all_neg.dtype == np.float32
    assert actual_all_neg.view(np.uint32) == np.uint32(0x80000000)
    results.append(res_all_neg)

    single_pos_zero = all_neg_zero.copy()
    single_pos_zero[524_289] = np.float32(0.0)
    res_single_pos = program(_put(single_pos_zero, device), init_dev)
    actual_single_pos = np.asarray(res_single_pos)
    assert actual_single_pos.dtype == np.float32
    expected_bits = np.uint32(0x00000000 if kind == "max" else 0x80000000)
    assert actual_single_pos.view(np.uint32) == expected_bits
    results.append(res_single_pos)

    dominating_init = np.float32(10.0 if kind == "max" else -10.0)
    res_dom_init = program(
        _put(ordinary, device),
        _put(np.asarray(dominating_init, dtype=np.float32), device),
    )
    _assert_float_bits(
        np.asarray(res_dom_init), np.asarray(dominating_init, dtype=np.float32)
    )
    results.append(res_dom_init)

    dominated_init = np.float32(-10.0 if kind == "max" else 10.0)
    res_sub_init = program(
        _put(ordinary, device), _put(np.asarray(dominated_init, dtype=np.float32), device)
    )
    _assert_float_bits(np.asarray(res_sub_init), expected_ordinary)
    results.append(res_sub_init)

    record_metal_execution(record_property, *results)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_parallel_float32_extrema_multi_output_and_strided(
    device: jax.Device, record_property: RecordProperty, kind: str
) -> None:
    reducer = lax.max if kind == "max" else lax.min
    identity = np.float32(-np.inf if kind == "max" else np.inf)
    init_dev = _put(np.asarray(identity, dtype=np.float32), device)

    rows, cols = 64, 1024
    host = ((np.arange(rows * cols, dtype=np.int64) * 19 + 7) % 4099 - 2049).astype(
        np.float32
    ).reshape(rows, cols) / np.float32(256.0)
    # Row 0: all -0.0; row 1: -0.0 with one +0.0; row 2: +0.0 with one -0.0.
    host[0, :] = np.float32(-0.0)
    host[1, :] = np.float32(-0.0)
    host[1, 777] = np.float32(0.0)
    host[2, :] = np.float32(0.0)
    host[2, 513] = np.float32(-0.0)
    # Per-row NaN lanes at leading, trailing, and interior positions.
    host[3, 0] = np.float32(np.nan)
    host[4, cols - 1] = np.float32(np.nan)
    host[5, 511] = np.float32(np.nan)
    # Signed-zero columns for column-reduce verification.
    host[:, 10] = np.float32(-0.0)
    host[:, 11] = np.float32(-0.0)
    host[37, 11] = np.float32(0.0)

    host_dev = _put(host, device)
    row_reduce = jax.jit(lambda x, init: lax.reduce(x, init, reducer, (1,)))
    col_reduce = jax.jit(lambda x, init: lax.reduce(x, init, reducer, (0,)))
    transpose_op = jax.jit(lambda x: x.T)

    res_row = row_reduce(host_dev, init_dev)
    expected_row = _ieee754_float32_extrema(host, identity, kind, axis=1)
    _assert_float_bits(np.asarray(res_row), expected_row)

    res_col = col_reduce(host_dev, init_dev)
    expected_col = _ieee754_float32_extrema(host, identity, kind, axis=0)
    _assert_float_bits(np.asarray(res_col), expected_col)

    # Pre-materialized non-contiguous x.T views (length-1024 reduced axes).
    transposed_dev = transpose_op(host_dev)
    res_t_col = col_reduce(transposed_dev, init_dev)
    _assert_float_bits(np.asarray(res_t_col), expected_row)

    host_t_dev = _put(np.ascontiguousarray(host.T), device)
    transposed_rows_dev = transpose_op(host_t_dev)
    res_t_row = row_reduce(transposed_rows_dev, init_dev)
    _assert_float_bits(np.asarray(res_t_row), expected_row)

    # Transposed view created directly inside the compiled reduction.
    res_inline_t = jax.jit(lambda x, init: lax.reduce(x.T, init, reducer, (0,)))(
        host_dev, init_dev
    )
    _assert_float_bits(np.asarray(res_inline_t), expected_row)

    record_metal_execution(
        record_property, res_row, res_col, res_t_col, res_t_row, res_inline_t
    )


@pytest.mark.parametrize(
    "dtype_name", ["int8", "uint8", "int32", "uint32", "int64", "uint64"]
)
@pytest.mark.parametrize("kind", ["max", "min"])
def test_parallel_integer_extrema_full_width_boundaries(
    device: jax.Device,
    record_property: RecordProperty,
    dtype_name: str,
    kind: str,
) -> None:
    dtype = np.dtype(dtype_name)
    info = np.iinfo(dtype)
    reducer = lax.max if kind == "max" else lax.min
    reference = np.maximum if kind == "max" else np.minimum
    identity = np.asarray(info.min if kind == "max" else info.max, dtype=dtype)
    program = jax.jit(lambda x, init: lax.reduce(x, init, reducer, (0,)))
    init_dev = _put(identity, device)
    results: list[jax.Array] = []

    count = 4096
    interior = ((np.arange(count, dtype=np.int64) % 17) + 10).astype(dtype)

    # Full-width boundary values including INT64_MIN, INT64_MAX, UINT64_MAX, and 0.
    extremes = interior.copy()
    extremes[137] = dtype.type(info.min)
    extremes[1025] = dtype.type(info.min + 1)
    extremes[2049] = dtype.type(info.max)
    extremes[3073] = dtype.type(info.max - 1)
    extremes[3999] = dtype.type(0)
    res_extremes = program(_put(extremes, device), init_dev)
    expected_extremes = reference.reduce(extremes, axis=(0,), initial=identity)
    assert res_extremes.dtype == dtype
    np.testing.assert_array_equal(np.asarray(res_extremes), expected_extremes)
    results.append(res_extremes)

    # Distinguish max-1 from max (and min+1 from min) at full 64-bit integer width.
    near_target = info.max - 1 if kind == "max" else info.min + 1
    near_fill = info.max - 2 if kind == "max" else info.min + 2
    near_boundary = np.full(count, dtype.type(near_fill), dtype=dtype)
    near_boundary[257] = dtype.type(near_target)
    res_near = program(_put(near_boundary, device), init_dev)
    assert res_near.dtype == dtype
    np.testing.assert_array_equal(
        np.asarray(res_near), np.asarray(near_target, dtype=dtype)
    )
    results.append(res_near)

    # Non-identity init dominating and dominated by interior values in [10, 26].
    dominating_init = np.asarray(
        info.max - 1 if kind == "max" else info.min + 1, dtype=dtype
    )
    res_dom = program(_put(interior, device), _put(dominating_init, device))
    assert res_dom.dtype == dtype
    np.testing.assert_array_equal(np.asarray(res_dom), dominating_init)
    results.append(res_dom)

    dominated_init = np.asarray(15, dtype=dtype)
    res_sub = program(_put(interior, device), _put(dominated_init, device))
    expected_sub = reference.reduce(interior, axis=(0,), initial=dominated_init)
    assert res_sub.dtype == dtype
    np.testing.assert_array_equal(np.asarray(res_sub), expected_sub)
    results.append(res_sub)

    record_metal_execution(record_property, *results)
