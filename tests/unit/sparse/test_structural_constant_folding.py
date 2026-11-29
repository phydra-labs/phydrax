#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from fractions import Fraction
from typing import Any, Literal

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from jax.typing import DTypeLike

import phydrax as phx


_SOURCE = phx.linalg.ArraySpace((2,), dtype=jnp.float64)
_TARGET = phx.linalg.ArraySpace((1,), dtype=jnp.float64)
_POINT = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
_BINADE_FLOOR = Fraction(2) ** -1022


def _traced_pattern(plan: phx.sparse.SparseDerivativePlan, shape: tuple[int, int]) -> Any:
    relation = plan.coloring.pattern.relation
    pattern = np.zeros(shape, dtype=np.bool_)
    pattern[np.asarray(relation.target_indices), np.asarray(relation.source_indices)] = (
        True
    )
    return pattern


def _branch_selector(predicate: Any) -> Any:
    def function(value: Any, _: Any) -> Any:
        return jnp.where(predicate(), value[0], value[1])[None]

    return function


def test_subnormal_power_predicate_keeps_both_where_branches() -> None:
    # WIN-8 I-49: k**y is a nonzero subnormal. NumPy keeps it, XLA CPU flushes it,
    # so the sign test is decided by backend floating-point behavior. The traced
    # pattern must contain the runtime Jacobian on every backend: both branches.
    base = float.fromhex("0x1.fffe1eff06008p-1")
    exponent = float.fromhex("0x1.813338038fedap+25")
    with mpmath.workdps(40):
        exact = mpmath.power(mpmath.mpf(base), mpmath.mpf(exponent))
        assert 0 < exact < mpmath.mpf(2) ** -1022
    bases = jnp.asarray([base], dtype=jnp.float64)
    exponents = jnp.asarray([exponent], dtype=jnp.float64)
    function = _branch_selector(lambda: jnp.power(bases, exponents)[0] > 0.0)

    plan = phx.sparse.compile_sparse_jacobian(
        function, _POINT, source=_SOURCE, target=_TARGET, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (1, 2)), [[True, True]])
    runtime = np.asarray(jax.jacfwd(function)(_POINT, None))
    assert np.array_equal(np.asarray(plan.operator(_POINT).as_dense()), runtime)
    assert phx.sparse.verify_sparse_derivative(plan, _POINT, key=jax.random.key(0)).passed


def test_subnormal_float_data_predicate_keeps_both_where_branches() -> None:
    # A subnormal constant is read as zero by denormals-are-zero backends.
    tiny = jnp.asarray([float.fromhex("0x0.0000000000001p-1022")], dtype=jnp.float64)
    assert 0 < Fraction(float(tiny[0])) < _BINADE_FLOOR
    function = _branch_selector(lambda: tiny[0] > 0.0)

    plan = phx.sparse.compile_sparse_jacobian(
        function, _POINT, source=_SOURCE, target=_TARGET, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (1, 2)), [[True, True]])


def test_normal_float_data_predicate_still_selects_one_branch() -> None:
    # Exact, normal binary64 data compares identically on every IEEE backend.
    level = jnp.asarray([0.75], dtype=jnp.float64)
    function = _branch_selector(lambda: level[0] > 0.5)

    plan = phx.sparse.compile_sparse_jacobian(
        function, _POINT, source=_SOURCE, target=_TARGET, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (1, 2)), [[True, False]])


def test_rounding_sensitive_float_predicate_keeps_both_branches() -> None:
    # With c = fl(a*b), unfused a*b - c is exactly 0, so "a*b - c >= 0" holds,
    # while the exact (and multiply-add contracted) residual is negative.
    a, b = 0.1, 3.0
    c = a * b
    assert Fraction(a) * Fraction(b) - Fraction(c) < 0
    factors = jnp.asarray([a, b, c], dtype=jnp.float64)
    function = _branch_selector(lambda: factors[0] * factors[1] - factors[2] >= 0.0)

    plan = phx.sparse.compile_sparse_jacobian(
        function, _POINT, source=_SOURCE, target=_TARGET, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (1, 2)), [[True, True]])


def test_float_arithmetic_far_from_threshold_still_selects_one_branch() -> None:
    # linspace(0, 1, 3)[1] is 1/2 up to a few ulps on every backend.
    function = _branch_selector(lambda: jnp.linspace(0.0, 1.0, 3)[1] > 0.4)

    plan = phx.sparse.compile_sparse_jacobian(
        function, _POINT, source=_SOURCE, target=_TARGET, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (1, 2)), [[True, False]])


_SIZE = 4
_DIVIDENDS = tuple(range(-3, _SIZE - 3))
# lax.div truncates toward zero; lax.rem takes the dividend's sign.
_QUOTIENTS = tuple(int(Fraction(value, 2)) for value in _DIVIDENDS)
_REMAINDERS = tuple(
    value - 2 * quotient for value, quotient in zip(_DIVIDENDS, _QUOTIENTS, strict=True)
)
_INTEGER_INDEX_CASES: dict[str, tuple[Any, tuple[int, ...]]] = {
    "div": (
        lambda value, _: value[jax.lax.div(jnp.arange(_SIZE) - 3, 2)],
        _QUOTIENTS,
    ),
    "rem": (
        lambda value, _: value[jax.lax.rem(jnp.arange(_SIZE) - 3, 2)],
        _REMAINDERS,
    ),
}


@pytest.mark.parametrize("case", tuple(_INTEGER_INDEX_CASES))
def test_integer_index_arithmetic_folds_with_lax_semantics(case: str) -> None:
    # Negative gather indices wrap, so floor semantics would read the wrong
    # source entries.
    assert _QUOTIENTS == (-1, -1, 0, 0)
    assert _REMAINDERS == (-1, 0, -1, 0)
    function, indices = _INTEGER_INDEX_CASES[case]
    space = phx.linalg.ArraySpace((_SIZE,), dtype=jnp.float64)
    point = jnp.arange(1.0, _SIZE + 1.0, dtype=jnp.float64)
    expected = np.zeros((_SIZE, _SIZE), dtype=np.bool_)
    expected[np.arange(_SIZE), np.asarray(indices) % _SIZE] = True

    plan = phx.sparse.compile_sparse_jacobian(
        function, point, source=space, target=space, compiler="auto"
    )

    assert np.array_equal(_traced_pattern(plan, (_SIZE, _SIZE)), expected)
    runtime = np.asarray(jax.jacfwd(function)(point, None))
    assert np.array_equal(runtime != 0, expected)


@pytest.mark.strict_jax
@pytest.mark.parametrize("differentiate", ("fwd", "rev"))
@pytest.mark.parametrize("mode", ("drop", "clip"))
@pytest.mark.parametrize(
    ("start", "dtype"),
    (
        (2**63 - 1, jnp.int64),
        (2**63, jnp.uint64),
        (2**64 - 1, jnp.uint64),
    ),
)
def test_structural_scatter_checks_full_width_starts_before_narrowing(
    start: int, dtype: DTypeLike, mode: str, differentiate: Literal["fwd", "rev"]
) -> None:
    indices = jnp.asarray([start], dtype=dtype)
    dims = jax.lax.ScatterDimensionNumbers((0,), (), (0,))
    point = jnp.arange(1, 8, dtype=jnp.float64)
    source = phx.linalg.ArraySpace((7,), dtype=point.dtype)
    target = phx.linalg.ArraySpace((5,), dtype=point.dtype)

    def function(value: jax.Array, _: None) -> jax.Array:
        return jax.lax.scatter_add(value[:5], indices, value[5:], dims, mode=mode)

    expected = np.eye(5, 7, dtype=np.float64)
    if mode == "clip":
        expected[3, 5] = expected[4, 6] = 1.0
    plan = phx.sparse.compile_sparse_jacobian(
        function, point, source=source, target=target, mode=differentiate, compiler="auto"
    )
    np.testing.assert_array_equal(_traced_pattern(plan, expected.shape), expected != 0)
    direction = point[::-1]
    value, jvp = jax.jvp(lambda x: function(x, None), (point,), (direction,))
    np.testing.assert_array_equal(value, expected @ np.asarray(point))
    np.testing.assert_array_equal(jvp, expected @ np.asarray(direction))
    operator = plan.operator(point)
    np.testing.assert_array_equal(operator.mv(direction), jvp)
    cotangent = jnp.arange(2, 7, dtype=point.dtype)
    # The exact transpose of the closed-form Jacobian is independent of
    # backend gather behavior in raw JAX's scatter-add transpose.
    np.testing.assert_array_equal(
        operator.transpose_mv(cotangent), expected.T @ np.asarray(cotangent)
    )


@pytest.mark.parametrize("start", (3, 4, 2**64 - 1))
def test_structural_scatter_checks_static_in_bounds_promise(start: int) -> None:
    point = jnp.arange(1, 8, dtype=jnp.float64)
    source = phx.linalg.ArraySpace((7,), dtype=point.dtype)
    target = phx.linalg.ArraySpace((5,), dtype=point.dtype)
    indices = jnp.asarray([start], dtype=jnp.uint64)
    dims = jax.lax.ScatterDimensionNumbers((0,), (), (0,))

    def function(value: jax.Array, _: None) -> jax.Array:
        return jax.lax.scatter(
            value[:5], indices, value[5:], dims, mode="promise_in_bounds"
        )

    if start != 3:
        with pytest.raises(ValueError, match="PROMISE_IN_BOUNDS"):
            phx.sparse.compile_sparse_jacobian(
                function, point, source=source, target=target, compiler="auto"
            )
        return
    plan = phx.sparse.compile_sparse_jacobian(
        function, point, source=source, target=target, compiler="auto"
    )
    expected = np.zeros((5, 7), dtype=np.bool_)
    expected[np.arange(5), [0, 1, 2, 5, 6]] = True
    np.testing.assert_array_equal(_traced_pattern(plan, expected.shape), expected)


@pytest.mark.strict_jax
def test_structural_scatter_falls_back_for_uint64_interval_over_capacity() -> None:
    point = jnp.arange(1, 9, dtype=jnp.float64)
    source = phx.linalg.ArraySpace((8,), dtype=point.dtype)
    target = phx.linalg.ArraySpace((5,), dtype=point.dtype)
    dims = jax.lax.ScatterDimensionNumbers((0,), (), (0,))

    def function(value: jax.Array, _: None) -> jax.Array:
        index = jnp.where(value[7] > 0, jnp.uint64(2**64 - 1), jnp.uint64(3))
        return jax.lax.scatter(value[:5], index[None], value[5:7], dims, mode="drop")

    plan = phx.sparse.compile_sparse_jacobian(
        function, point, source=source, target=target, compiler="auto"
    )
    expected = np.ones((5, 8), dtype=np.bool_)
    expected[:, 7] = False
    np.testing.assert_array_equal(_traced_pattern(plan, expected.shape), expected)
    for sample in (point, -point):
        dense = jax.jacfwd(function)(sample, None)
        np.testing.assert_array_equal(plan.operator(sample).as_dense(), dense)


def test_structural_scatter_preserves_scalar_and_zero_sized_updates() -> None:
    point = jnp.arange(1, 4, dtype=jnp.float64)
    source = phx.linalg.ArraySpace((3,), dtype=point.dtype)
    target = phx.linalg.ArraySpace((3,), dtype=point.dtype)
    empty_vector = jnp.empty((0,), dtype=jnp.int32)
    scalar_dims = jax.lax.ScatterDimensionNumbers((), (), ())
    vector_dims = jax.lax.ScatterDimensionNumbers((0,), (), (0,))

    def function(value: jax.Array, _: None) -> jax.Array:
        scalar = jax.lax.scatter(value[0], empty_vector, value[1], scalar_dims)
        index = jnp.floor(value[2]).astype(jnp.int32)[None]
        identity = jax.lax.scatter(value[1:], index, value[:0], vector_dims, mode="drop")
        return jnp.concatenate((scalar[None], identity))

    expected = np.asarray([[0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.bool_)
    plan = phx.sparse.compile_sparse_jacobian(
        function, point, source=source, target=target, compiler="auto"
    )
    np.testing.assert_array_equal(_traced_pattern(plan, expected.shape), expected)
    dense = jax.jacfwd(function)(point, None)
    np.testing.assert_array_equal(dense != 0, expected)
    np.testing.assert_array_equal(plan.operator(point).as_dense(), dense)
