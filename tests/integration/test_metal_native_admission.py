"""Native admission and numerical regression on the explicitly selected MPS device.

Inherited CPU LAPACK custom-call targets are refused when the program is
compiled, wherever they appear (entry, unselected branch, branch nested in a
loop), so no executable can run them on the CPU under the GPU device label.
Admitted GPU targets keep executing on the device. Host NumPy calculations and
published known-answer vectors are independent references.
Run this device file with METAL_STARTUP_ENVIRONMENT (mps only, x64 enabled).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from phydrax._jax_config import default_device
from tests._support.metal_qualification import metal_device, record_metal_execution


pytestmark = pytest.mark.metal_native

type RecordProperty = Callable[[str, object], None]
type Factor = Callable[[jax.Array], jax.Array]


@pytest.fixture
def device() -> Iterator[jax.Device]:
    selected = metal_device()
    with default_device(selected):
        yield selected


def _put(value: np.ndarray, device: jax.Device) -> jax.Array:
    result = jax.device_put(value, device)
    assert result.dtype == value.dtype
    return result


# Finite, symmetric, well-conditioned input: refusal never depends on values.
_MATRIX = np.asarray([[4, 1, 0, 0], [1, 3, 1, 0], [0, 1, 2, 1], [0, 0, 1, 5]], np.float32)
_SQUARE = jax.ShapeDtypeStruct((4, 4), np.float32)
_VECTOR = jax.ShapeDtypeStruct((4,), np.float32)
_STATUS = jax.ShapeDtypeStruct((), np.int32)

# Result signature of each CPU LAPACK target and the index of its 4x4 factor.
_CPU_LAPACK_TARGETS: dict[str, tuple[tuple[jax.ShapeDtypeStruct, ...], int]] = {
    "mps.eigh": ((_SQUARE, _VECTOR), 0),
    "mps.qr": ((_SQUARE, _SQUARE), 0),
    "mps.svd": ((_VECTOR, _SQUARE, _SQUARE), 1),
    "lapack_ssyevd_ffi": ((_SQUARE, _VECTOR, _STATUS), 0),
}

_PLACEMENTS = ["entry", "unselected-cond-branch", "while-nested-switch-branch"]


def _cpu_lapack_factor(target: str) -> Factor:
    results, square = _CPU_LAPACK_TARGETS[target]

    def factor(matrix: jax.Array) -> jax.Array:
        return jax.ffi.ffi_call(target, results)(matrix)[square]

    return factor


def _gpu_factor(matrix: jax.Array) -> jax.Array:
    # Float32 contraction of small integers: exact on the GPU.
    return matrix @ matrix.T + matrix


def _host_factor(matrix: np.ndarray) -> np.ndarray:
    return matrix @ matrix.T + matrix


def _program(
    placement: str, factor: Factor
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    if placement == "entry":
        return lambda matrix, selector: factor(matrix)
    if placement == "unselected-cond-branch":
        return lambda matrix, selector: lax.cond(
            selector > 0, factor, lambda value: value + 1.0, matrix
        )

    def nested(matrix: jax.Array, selector: jax.Array) -> jax.Array:
        def body(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            step, value = state
            branch = jnp.clip(selector, 0, 1)
            return step + 1, lax.switch(branch, [lambda v: v * 0.5, factor], value)

        return lax.while_loop(lambda state: state[0] < 2, body, (jnp.int32(0), matrix))[1]

    return nested


def _host_program(placement: str, matrix: np.ndarray) -> np.ndarray:
    # Reference for selector=1, which selects the factor branch.
    result = _host_factor(matrix)
    if placement == "while-nested-switch-branch":
        result = _host_factor(result)
    return result


@pytest.mark.parametrize("target", list(_CPU_LAPACK_TARGETS))
@pytest.mark.parametrize("placement", _PLACEMENTS)
def test_cpu_lapack_custom_call_refused_at_compile(
    device: jax.Device, record_property: RecordProperty, target: str, placement: str
) -> None:
    matrix = _put(_MATRIX, device)
    selector = _put(np.asarray(0, np.int32), device)
    refusal = (
        rf"(?s)(?=.*phydrax-metal)"
        rf"(?=.*custom_call target '{re.escape(target)}')(?=.*not supported)"
    )
    # Refused when compiled: the selector is a runtime value, so the target is
    # refused even where execution would never select its branch.
    with pytest.raises(jax.errors.JaxRuntimeError, match=refusal):
        jax.jit(_program(placement, _cpu_lapack_factor(target))).lower(
            matrix, selector
        ).compile()
    # The same control structure with a GPU branch executes on the device.
    result = jax.jit(_program(placement, _gpu_factor))(
        matrix, _put(np.asarray(1, np.int32), device)
    )
    expected = _host_program(placement, _MATRIX.astype(np.float64)).astype(np.float32)
    actual = np.asarray(result)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    record_metal_execution(record_property, result)


# Threefry-2x32 with R=20 rounds (the schedule jax.random uses and the plugin's
# mps.threefry2x32 kernel implements: five 4-round blocks, key injection after
# each). Rows copied verbatim from the Random123 known-answer file, whose row
# layout is ``name R CTR KEY EXPECTED`` with EXPECTED = (x0, x1):
# https://github.com/DEShawResearch/random123/blob/9545ff6413f258be2f04c1d319d99aaef7521150/tests/kat_vectors#L48-L50
# JAX checks the same three answers (key, count argument order) in
# testThreefry2x32 of https://github.com/jax-ml/jax/blob/main/tests/random_test.py
# Entries: (counter0, counter1), (key0, key1), (out0, out1).
_THREEFRY2X32_20_KNOWN_ANSWERS = (
    ((0x00000000, 0x00000000), (0x00000000, 0x00000000), (0x6B200159, 0x99BA4EFE)),
    ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), (0x1CB996FC, 0xBB002BE7)),
    ((0x243F6A88, 0x85A308D3), (0x13198A2E, 0x03707344), (0xC4923A9C, 0x483DF7A0)),
)


@pytest.mark.parametrize("placement", ["entry", "selected-cond-branch"])
def test_admitted_gpu_custom_call_executes_in_branches(
    device: jax.Device, record_property: RecordProperty, placement: str
) -> None:
    lanes = np.asarray(_THREEFRY2X32_20_KNOWN_ANSWERS, np.uint32)
    counts, keys, expected = lanes[:, 0], lanes[:, 1], lanes[:, 2]
    lane = jax.ShapeDtypeStruct((lanes.shape[0],), np.uint32)

    def threefry(operands: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        first, second = jax.ffi.ffi_call("mps.threefry2x32", (lane, lane))(*operands)
        return first, second

    def program(
        operands: tuple[jax.Array, ...], selector: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if placement == "entry":
            return threefry(operands)
        return lax.cond(
            selector > 0,
            threefry,
            lambda values: (values[0] ^ values[2], values[1] ^ values[3]),
            operands,
        )

    # mps.threefry2x32 operands are (key0, key1, count0, count1); results are
    # (out0, out1), i.e. Random123's (x0, x1).
    operands = tuple(
        _put(np.ascontiguousarray(column), device)
        for column in (keys[:, 0], keys[:, 1], counts[:, 0], counts[:, 1])
    )
    first, second = jax.jit(program)(operands, _put(np.asarray(1, np.int32), device))
    assert first.dtype == second.dtype == np.uint32
    np.testing.assert_array_equal(np.asarray(first), expected[:, 0])
    np.testing.assert_array_equal(np.asarray(second), expected[:, 1])
    record_metal_execution(record_property, first, second)


_F32_EPS = float(np.finfo(np.float32).eps)


def test_scaled_complex_division(
    device: jax.Device, record_property: RecordProperty
) -> None:
    lhs = np.asarray(
        [
            1e20 + 1e20j,
            1e-30 + 1e-30j,
            3e38 + 3e38j,
            3e-30 - 2e-30j,
            1e38 + 0j,
            1e38 + 1e-30j,
        ],
        dtype=np.complex64,
    )
    rhs = np.asarray(
        [1e20 + 1e20j, 1e-30 + 1e-30j, 3e38 + 3e38j, 1e-30 + 4e-30j, 1e10 + 1e-36j, 1],
        dtype=np.complex64,
    )
    result = jax.jit(lax.div)(_put(lhs, device), _put(rhs, device))
    assert result.dtype == np.complex64
    actual = np.asarray(result)
    # Compare the two components independently: a normwise complex comparison
    # would pass even when the representable cross term in lane 4 is lost.
    expected = lhs.astype(np.complex128) / rhs.astype(np.complex128)
    np.testing.assert_allclose(actual.real, expected.real, rtol=12 * _F32_EPS, atol=0)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=12 * _F32_EPS, atol=0)
    np.testing.assert_array_equal(actual[:3], np.ones(3, dtype=np.complex64))
    record_metal_execution(record_property, result)


def test_complex_division_signed_zero_and_nonfinite_policy(
    device: jax.Device, record_property: RecordProperty
) -> None:
    lhs = np.asarray(
        [complex(2, -0.0), 1 + 2j, 1 + 2j, 1 + 2j, 1e38 + 1e-30j],
        dtype=np.complex64,
    )
    rhs = np.asarray(
        [1 + 0j, complex(0, -0.0), complex(np.inf, 0), complex(np.nan, 1), 1e-10],
        dtype=np.complex64,
    )
    result = jax.jit(lax.div)(_put(lhs, device), _put(rhs, device))
    assert result.dtype == np.complex64
    actual = np.asarray(result)
    assert actual.real[0] == 2
    assert actual.imag[0] == 0 and np.signbit(actual.imag[0])
    # The prior complex formula yields NaN in both components for these
    # divisors. The last lane instead has genuine overflow only in the real part.
    assert np.all(np.isnan(actual.real[1:4])) and np.all(np.isnan(actual.imag[1:4]))
    assert np.isposinf(actual.real[-1])
    np.testing.assert_allclose(actual.imag[-1], 1e-20, rtol=12 * _F32_EPS, atol=0)
    record_metal_execution(record_property, result)


def test_scaled_complex_magnitude(
    device: jax.Device, record_property: RecordProperty
) -> None:
    values = np.asarray(
        [
            1e20 - 1e20j,
            -2.5e-30 + 3e-30j,
            3e38 + 0j,
            1e-19j,
            complex(-0.0, -0.0),
            complex(np.inf, np.nan),
            complex(np.nan, -np.inf),
            complex(np.nan, 1),
            3e38 + 3e38j,
        ],
        dtype=np.complex64,
    )
    result = jax.jit(lax.abs)(_put(values, device))
    assert result.dtype == np.float32
    actual = np.asarray(result)
    with np.errstate(over="ignore"):
        expected = np.abs(values.astype(np.complex128)).astype(np.float32)
    np.testing.assert_allclose(
        actual, expected, rtol=8 * _F32_EPS, atol=0, equal_nan=True
    )
    assert actual[4] == 0 and not np.signbit(actual[4])
    record_metal_execution(record_property, result)


def test_scaled_magnitude_complex_consumers(
    device: jax.Device, record_property: RecordProperty
) -> None:
    values = np.asarray([1e20 - 1e20j, -2.5e-30 + 3e-30j, 3e38 + 0j], dtype=np.complex64)
    exponents = np.full(values.shape, 0.5 + 0.25j, dtype=np.complex64)

    @jax.jit
    def evaluate(z: jax.Array, p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return lax.log(z), lax.sign(z), lax.pow(z, p)

    logarithm, direction, power = evaluate(_put(values, device), _put(exponents, device))
    host = values.astype(np.complex128)
    assert logarithm.dtype == direction.dtype == power.dtype == np.complex64
    np.testing.assert_allclose(logarithm, np.log(host), rtol=12 * _F32_EPS, atol=0)
    np.testing.assert_allclose(direction, host / np.abs(host), rtol=12 * _F32_EPS, atol=0)
    np.testing.assert_allclose(
        power, host ** exponents.astype(np.complex128), rtol=3e-5, atol=0
    )
    record_metal_execution(record_property, logarithm, direction, power)


@pytest.mark.parametrize("scale", [1e20, 1e-30], ids=["large", "small"])
def test_scaled_complex_triangular_solve(
    device: jax.Device, record_property: RecordProperty, scale: float
) -> None:
    t = scale * np.asarray([[1 + 1j, 0], [0.25 - 0.5j, 2 - 1j]], dtype=np.complex128)
    matrix = t.astype(np.complex64)
    expected = np.asarray([[1 + 2j, -1j], [2 - 1j, -0.5 + 0.25j]], dtype=np.complex128)
    rhs = (matrix.astype(np.complex128) @ expected).astype(np.complex64)

    @jax.jit
    def solve(a: jax.Array, b: jax.Array) -> jax.Array:
        return lax.linalg.triangular_solve(a, b, left_side=True, lower=True)

    result = solve(_put(matrix, device), _put(rhs, device))
    assert result.dtype == np.complex64
    actual = np.asarray(result, dtype=np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=16 * _F32_EPS, atol=0)
    # Compute the forward residual at the represented inputs in higher precision.
    a, b = matrix.astype(np.complex128), rhs.astype(np.complex128)
    residual = np.linalg.norm(a @ actual - b, ord=np.inf)
    denominator = np.linalg.norm(a, ord=np.inf) * np.linalg.norm(
        actual, ord=np.inf
    ) + np.linalg.norm(b, ord=np.inf)
    assert residual <= 32 * _F32_EPS * denominator
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("lengths", [(1,), (4, 1)], ids=["batched-1d", "trailing-nd"])
def test_singleton_real_fft_dtype_and_components(
    device: jax.Device, record_property: RecordProperty, lengths: tuple[int, ...]
) -> None:
    time = np.asarray([[1], [-2], [4], [9]], dtype=np.float32)
    # Intentionally not a valid Hermitian spectrum. IRFFT length one must take
    # the real component after any preceding inverse axes, not reinterpret bytes.
    spectrum = np.asarray([[3 + 9j], [-4 + 2j], [5 - 7j], [1 - 3j]], dtype=np.complex64)

    @jax.jit
    def transform(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        return lax.fft(x, lax.FftType.RFFT, lengths), lax.fft(
            y, lax.FftType.IRFFT, lengths
        )

    forward, inverse = transform(_put(time, device), _put(spectrum, device))
    assert forward.dtype == np.complex64 and inverse.dtype == np.float32
    assert forward.shape == inverse.shape == time.shape
    axes = tuple(range(-len(lengths), 0))
    np.testing.assert_allclose(
        forward, np.fft.rfftn(time, axes=axes), rtol=8 * _F32_EPS, atol=8 * _F32_EPS
    )
    np.testing.assert_allclose(
        inverse,
        np.fft.irfftn(spectrum, s=lengths, axes=axes),
        rtol=8 * _F32_EPS,
        atol=8 * _F32_EPS,
    )
    if len(lengths) == 1:
        np.testing.assert_array_equal(np.asarray(forward).imag, np.zeros_like(time))
        np.testing.assert_array_equal(inverse, spectrum.real)
    record_metal_execution(record_property, forward, inverse)


def test_singleton_complex_fft_same_dtype(
    device: jax.Device, record_property: RecordProperty
) -> None:
    values = np.asarray([[3 + 9j], [5 - 7j], [-8 + 2j], [6 - 4j]], dtype=np.complex64)

    @jax.jit
    def transform(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        return lax.fft(z, lax.FftType.FFT, (1,)), lax.fft(z, lax.FftType.IFFT, (1,))

    forward, inverse = transform(_put(values, device))
    assert forward.dtype == inverse.dtype == np.complex64
    np.testing.assert_array_equal(forward, values)
    np.testing.assert_array_equal(inverse, values)
    record_metal_execution(record_property, forward, inverse)
