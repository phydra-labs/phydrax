#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from collections.abc import Callable
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def test_ein_public_facade_exposes_native_operations() -> None:
    assert phx.ein.__all__ == [
        "contract",
        "contract_path_shapes",
        "get_symbol",
        "rearrange",
        "reduce",
        "repeat",
    ]
    assert phx.ein.contract.__module__ == "phydrax.ein._contract"
    assert phx.ein.get_symbol(0) == "a"
    assert phx.ein.get_symbol(25) == "z"
    assert phx.ein.get_symbol(26) == "A"
    assert phx.ein.get_symbol(51) == "Z"
    assert phx.ein.get_symbol(52) == chr(192)
    assert phx.ein.get_symbol(200) == chr(340)
    last_before_surrogates = 0xD800 - 140 - 1
    assert phx.ein.get_symbol(last_before_surrogates) == "\ud7ff"
    assert phx.ein.get_symbol(last_before_surrogates + 1) == "\ue000"
    with pytest.raises(ValueError, match="nonnegative"):
        phx.ein.get_symbol(-1)
    with pytest.raises(TypeError, match="integer"):
        phx.ein.get_symbol(True)


def test_ein_contract_subscript_forms_and_operand_counts() -> None:
    rng = np.random.default_rng(7)
    matrix = jnp.asarray(rng.normal(size=(4, 4)), dtype=jnp.float64)
    cube = jnp.asarray(rng.normal(size=(2, 3, 3)), dtype=jnp.float64)
    batch_cube = jnp.asarray(rng.normal(size=(2, 4, 3, 4)), dtype=jnp.float64)

    assert jnp.allclose(
        phx.ein.contract("ii->", matrix, backend="jax"),
        np.einsum("ii->", np.asarray(matrix)),
    )
    assert jnp.allclose(
        phx.ein.contract("ii->i", matrix, backend="jax"),
        np.einsum("ii->i", np.asarray(matrix)),
    )
    assert jnp.allclose(
        phx.ein.contract("...ii->...", cube, backend="jax"),
        np.einsum("...ii->...", np.asarray(cube)),
    )
    assert jnp.allclose(
        phx.ein.contract("ijj->i", cube, backend="jax"),
        np.einsum("ijj->i", np.asarray(cube)),
    )
    assert jnp.allclose(
        phx.ein.contract("...iji->...j", batch_cube, backend="jax"),
        np.einsum("...iji->...j", np.asarray(batch_cube)),
    )
    # Implicit output (no '->') with and without ellipsis.
    left = jnp.asarray(rng.normal(size=(2, 3)), dtype=jnp.float64)
    right = jnp.asarray(rng.normal(size=(3, 4)), dtype=jnp.float64)
    assert jnp.allclose(
        phx.ein.contract("ij,jk", left, right, backend="jax"),
        np.einsum("ij,jk", np.asarray(left), np.asarray(right)),
    )
    vec_a = jnp.asarray(rng.normal(size=(2, 3, 5)), dtype=jnp.float64)
    vec_b = jnp.asarray(rng.normal(size=(3, 5)), dtype=jnp.float64)
    assert jnp.allclose(
        phx.ein.contract("...i,...i", vec_a, vec_b, backend="jax"),
        np.einsum("...i,...i", np.asarray(vec_a), np.asarray(vec_b)),
    )
    assert jnp.allclose(
        phx.ein.contract("i,i->", left[0], left[1], backend="jax"),
        np.einsum("i,i->", np.asarray(left[0]), np.asarray(left[1])),
    )
    # 7-operand chain contraction.
    dims = (2, 3, 4, 2, 5, 3, 4, 2)
    np_chain = [rng.normal(size=(dims[i], dims[i + 1])) for i in range(7)]
    jax_chain = [jnp.asarray(arr, dtype=jnp.float64) for arr in np_chain]
    expected_chain = np.einsum("ab,bc,cd,de,ef,fg,gh->ah", *np_chain, optimize=True)
    for opt in ("auto", "greedy", "optimal"):
        observed = phx.ein.contract(
            "ab,bc,cd,de,ef,fg,gh->ah",
            *jax_chain,
            optimize=opt,
            backend="jax",
        )
        assert jnp.allclose(observed, expected_chain)


def test_ein_contract_interleaved_int_string_ellipsis_and_large_symbol_counts() -> None:
    rng = np.random.default_rng(13)
    values_np = rng.normal(size=(2, 3))
    weight_np = rng.normal(size=(3, 4))
    values_j = jnp.asarray(values_np, dtype=jnp.float64)
    weight_j = jnp.asarray(weight_np, dtype=jnp.float64)
    expected = values_np @ weight_np

    # String labels on both JAX and NumPy backends.
    jax_named = phx.ein.contract(
        values_j,
        ("batch", "feature"),
        weight_j,
        ("feature", "output"),
        ("batch", "output"),
        backend="jax",
    )
    np_named = phx.ein.contract(
        values_np,
        ("batch", "feature"),
        weight_np,
        ("feature", "output"),
        ("batch", "output"),
        backend="numpy",
    )
    assert isinstance(jax_named, jax.Array)
    assert isinstance(np_named, np.ndarray)
    assert jnp.allclose(jax_named, expected)
    np.testing.assert_allclose(np_named, expected)

    # Integer labels with implicit output and Ellipsis.
    batch_a = jnp.asarray(rng.normal(size=(2, 3, 4)), dtype=jnp.float64)
    batch_b = jnp.asarray(rng.normal(size=(3, 4)), dtype=jnp.float64)
    interleaved_ellipsis = phx.ein.contract(
        batch_a, [Ellipsis, 0], batch_b, [Ellipsis, 0], backend="jax"
    )
    assert jnp.allclose(
        interleaved_ellipsis,
        np.einsum("...a,...a", np.asarray(batch_a), np.asarray(batch_b)),
    )

    # Scalar output via empty output list and mixed hashable labels with explicit output.
    scalar_out = phx.ein.contract(values_j, (0, 1), values_j, (0, 1), [], backend="jax")
    assert scalar_out.shape == ()
    assert jnp.allclose(scalar_out, np.sum(values_np * values_np))

    mixed_labels = phx.ein.contract(
        values_j, ("batch", 0), weight_j, (0, "out"), ("batch", "out"), backend="jax"
    )
    assert jnp.allclose(mixed_labels, expected)

    # More than 52 distinct labels (> ASCII alphabet) on both backends.
    chain_len = 56
    factors_np = [np.full((2, 2), 0.5, dtype=np.float64) for _ in range(chain_len)]
    factors_j = [jnp.asarray(arr) for arr in factors_np]
    args_np: list[Any] = []
    args_j: list[Any] = []
    for index in range(chain_len):
        args_np.extend((factors_np[index], (index, index + 1)))
        args_j.extend((factors_j[index], (index, index + 1)))
    args_np.append((0, chain_len))
    args_j.append((0, chain_len))
    res_j = phx.ein.contract(*args_j, optimize="greedy", backend="jax")
    res_np = phx.ein.contract(*args_np, optimize="greedy", backend="numpy")
    expected_56 = np.full((2, 2), 0.5, dtype=np.float64)
    assert jnp.allclose(res_j, expected_56)
    np.testing.assert_allclose(res_np, expected_56)
    for args, backend in ((args_np, "numpy"), (args_j, "jax")):
        with pytest.raises(ValueError, match="reduce to one"):
            phx.ein.contract(*args, optimize=[(0, 1)], backend=backend)


@pytest.mark.parametrize("backend", ("jax", "numpy"))
def test_interleaved_implicit_output_follows_label_order_past_lowercase(
    backend: Any,
) -> None:
    labels = tuple(range(27))
    value = np.arange(6).reshape((1,) * 25 + (2, 3))
    expected = np.einsum(value, labels)
    observed = phx.ein.contract(value, labels, backend=backend)
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("backend", ("jax", "numpy"))
@pytest.mark.parametrize("batch,contracted", ((2, 3), (0, 3), (2, 0)))
def test_contract_broadcasts_ellipses_and_diagonals_with_empty_axes(
    backend: Any, batch: int, contracted: int
) -> None:
    matrix = np.arange(batch * contracted**2, dtype=np.float32).reshape(
        batch, 1, contracted, contracted
    )
    weight = np.arange(8, dtype=np.float32).reshape(1, 4, 1, 2)
    scale = np.asarray([0.5, -2], dtype=np.float32)
    equation = "...jj,...jk,k->k..."
    expected = np.einsum(equation, matrix, weight, scale)
    for optimize in ("greedy", "optimal", False, ((0, 1), (0, 1))):
        observed = phx.ein.contract(
            equation, matrix, weight, scale, backend=backend, optimize=optimize
        )
        np.testing.assert_array_equal(observed, expected, strict=True)


@pytest.mark.parametrize("backend", ("jax", "numpy"))
def test_empty_reduction_does_not_multiply_zero_by_nonfinite_inputs(
    backend: Any,
) -> None:
    empty = np.empty((2, 0), dtype=np.float32)
    weights = np.asarray([[np.inf, np.nan]], dtype=np.float32)
    equation = "ij,jk->ki"
    expected = np.einsum(equation, empty, weights)
    for optimize in ("auto", False):
        np.testing.assert_array_equal(
            phx.ein.contract(
                equation, empty, weights, backend=backend, optimize=optimize
            ),
            expected,
            strict=True,
        )


def test_empty_reduction_has_zero_jax_gradient() -> None:
    empty = jnp.empty((0,), dtype=jnp.float32)
    weights = jnp.asarray([jnp.inf, jnp.nan], dtype=jnp.float32)

    def loss(vector: jax.Array) -> jax.Array:
        return phx.ein.contract("i,j->", empty, vector, backend="jax")

    np.testing.assert_array_equal(jax.grad(loss)(weights), jnp.zeros_like(weights))


@pytest.mark.parametrize("backend", ("jax", "numpy"))
def test_contract_rejects_mismatched_diagonal_extents(backend: Any) -> None:
    matrix = np.ones((1, 2), dtype=np.float32)
    vector = np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError, match="Repeated label"):
        phx.ein.contract("ii,i->i", matrix, vector, backend=backend, optimize=False)
    with pytest.raises(ValueError, match="Repeated label"):
        phx.ein.contract_path_shapes("ii,i->i", (matrix.shape, vector.shape))


@pytest.mark.parametrize("use_blas", (True, False))
def test_numpy_contract_planned_steps_keep_global_calculation_dtype(
    use_blas: bool,
) -> None:
    narrow = np.full((2, 2), 100, dtype=np.int8)
    wide = np.ones((2, 2), dtype=np.float64)
    equation = "ij,jk,kl->il"
    expected = np.einsum(equation, narrow, narrow, wide)
    np.testing.assert_array_equal(
        phx.ein.contract(
            equation,
            narrow,
            narrow,
            wide,
            backend="numpy",
            optimize=((0, 1), (0, 1)),
            use_blas=use_blas,
        ),
        expected,
        strict=True,
    )

    # Input-only reductions and narrow products must use the out buffer's
    # calculation dtype, not just cast the final overflowing result.
    vector = narrow[0]
    expected_out = np.empty((2,), dtype=np.float64)
    np.einsum("ij,k->j", narrow, vector, out=expected_out)
    out = np.empty_like(expected_out)
    observed = phx.ein.contract(
        "ij,k->j", narrow, vector, out=out, use_blas=use_blas, backend="numpy"
    )
    assert observed is out
    np.testing.assert_array_equal(observed, expected_out, strict=True)


@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_memory_limit_checks_local_path_shapes_and_not_final_output(
    backend: Any,
) -> None:
    left = np.arange(3, dtype=np.float32).reshape(1, 3)
    right = np.arange(6, dtype=np.float32).reshape(3, 2)
    spread = np.arange(5, dtype=np.float32)
    equation = "ab,bc,a->ac"
    expected = np.einsum(equation, left, right, spread)
    # First result is (1, 2), smaller than its eventual broadcast to (5, 2).
    compact = ((0, 1), (0, 1))
    for memory_limit in (2, "max_input"):
        np.testing.assert_array_equal(
            phx.ein.contract(
                equation,
                left,
                right,
                spread,
                optimize=compact,
                memory_limit=memory_limit,
                backend=backend,
            ),
            expected,
        )
    with pytest.raises(MemoryError, match="memory_limit"):
        phx.ein.contract(
            equation,
            left,
            right,
            spread,
            optimize=compact,
            memory_limit=1,
            backend=backend,
        )
    with pytest.raises(MemoryError, match="memory_limit"):
        phx.ein.contract(
            equation,
            left,
            right,
            spread,
            optimize=((0, 2), (0, 1)),
            memory_limit="max_input",
            backend=backend,
        )


def test_ein_contract_backends_precision_explicit_path_and_validation() -> None:
    a_np = np.arange(6.0, dtype=np.float64).reshape((2, 3))
    b_np = np.arange(12.0, dtype=np.float64).reshape((3, 4))
    a_j = jnp.asarray(a_np)
    b_j = jnp.asarray(b_np)

    # backend="auto" inference: JAX if any operand is JAX, else NumPy.
    assert isinstance(phx.ein.contract("ij,jk->ik", a_np, b_np), np.ndarray)
    assert isinstance(phx.ein.contract("ij,jk->ik", a_j, b_j), jax.Array)
    assert isinstance(phx.ein.contract("ij,jk->ik", a_np, b_j), jax.Array)
    assert isinstance(phx.ein.contract("ij,jk->ik", a_j, b_j, optimize=False), jax.Array)
    assert isinstance(
        phx.ein.contract("i,i->", a_np[0], a_np[1], backend="numpy"), np.ndarray
    )

    # Explicit unary path [(0,)] with precision and use_blas=False on both backends.
    sq_j = jnp.arange(9.0, dtype=jnp.float64).reshape((3, 3))
    sq_np = np.asarray(sq_j)
    diag_j = phx.ein.contract(
        sq_j,
        (0, 0),
        (0,),
        optimize=[(0,)],
        backend="jax",
        use_blas=False,
        precision=jax.lax.Precision.HIGHEST,
    )
    diag_np = phx.ein.contract(
        sq_np,
        (0, 0),
        (0,),
        optimize=[(0,)],
        backend="numpy",
    )
    assert jnp.array_equal(diag_j, jnp.asarray([0.0, 4.0, 8.0], dtype=jnp.float64))
    np.testing.assert_array_equal(diag_np, np.asarray([0.0, 4.0, 8.0], dtype=np.float64))

    # NumPy out= buffer supported; JAX out= refused.
    out_buf = np.empty((2, 4), dtype=np.float64)
    out_res = phx.ein.contract("ij,jk->ik", a_np, b_np, out=out_buf, backend="numpy")
    assert out_res is out_buf
    np.testing.assert_allclose(out_buf, a_np @ b_np)
    with pytest.raises(ValueError, match="out"):
        phx.ein.contract("ij,jk->ik", a_j, b_j, out=out_buf, backend="jax")  # ty: ignore[no-matching-overload]

    # Precision on NumPy and invalid selectors refused.
    with pytest.raises(ValueError, match="precision"):
        phx.ein.contract(  # ty: ignore[no-matching-overload]
            "ij,jk->ik",
            a_np,
            b_np,
            backend="numpy",
            precision=jax.lax.Precision.HIGHEST,
        )
    with pytest.raises(ValueError):
        phx.ein.contract("ij,jk->ik", a_j, b_j, backend="cupy")  # ty: ignore[no-matching-overload]
    with pytest.raises(ValueError):
        phx.ein.contract("ij,jk->ik", a_j, b_j, optimize="unknown")
    with pytest.raises(ValueError):
        phx.ein.contract("ij,jk->ik", a_j, b_j, memory_limit=0)


def test_ein_contract_path_shapes_optimality_flops_and_deadline() -> None:
    # Unary & binary exact FLOP conventions.
    assert phx.ein.contract_path_shapes("ii->", ((3, 3),)) == (((0,),), 6)
    assert phx.ein.contract_path_shapes("ij->ji", ((2, 3),)) == (((0,),), 6)
    assert phx.ein.contract_path_shapes("ij,jk->ki", ((2, 3), (3, 4))) == (
        ((0, 1),),
        2 * 2 * 3 * 4,
    )
    assert phx.ein.contract_path_shapes("i,j->ij", ((2,), (3,))) == (((0, 1),), 6)

    # Chain where optimal strictly beats greedy's memory-removed heuristic.
    chain_shapes = ((10, 20), (20, 3), (3, 100), (100, 2))
    greedy_path, greedy_flops = phx.ein.contract_path_shapes(
        "ab,bc,cd,de->ae", chain_shapes, optimize="greedy"
    )
    optimal_path, optimal_flops = phx.ein.contract_path_shapes(
        "ab,bc,cd,de->ae", chain_shapes, optimize="optimal"
    )
    assert greedy_flops == 2520
    assert optimal_flops == 2240
    assert optimal_flops < greedy_flops
    assert len(greedy_path) == len(optimal_path) == 3

    # Outer-product contraction that strictly beats contraction-only orderings.
    outer_shapes = ((2,), (2,), (2, 2, 50), (50, 2))
    _, outer_opt_flops = phx.ein.contract_path_shapes(
        "i,j,ijk,kl->l", outer_shapes, optimize="optimal"
    )
    assert outer_opt_flops == 604

    # Ellipsis broadcasting, hyperedges, and disconnected subgraphs.
    ell_path, ell_flops = phx.ein.contract_path_shapes(
        "...ij,...jk->...ik", ((2, 1, 3, 4), (1, 5, 4, 6)), optimize="greedy"
    )
    assert ell_path == ((0, 1),)
    assert ell_flops == 2 * (2 * 5 * 3 * 4 * 6)

    hyper_path, hyper_flops = phx.ein.contract_path_shapes(
        "a,a,a->", ((4,), (4,), (4,)), optimize="greedy"
    )
    assert hyper_path == ((0, 1), (0, 1))
    assert hyper_flops == 4 + 8

    disc_path, disc_flops = phx.ein.contract_path_shapes(
        "ab,bc,de,ef->acdf", ((2, 3), (3, 2), (2, 3), (3, 2)), optimize="optimal"
    )
    assert len(disc_path) == 3
    assert disc_flops == 2 * 12 + 2 * 12 + 16

    # Expired deadline raises TimeoutError on both greedy and optimal.
    expired = perf_counter() - 1.0
    for mode in ("greedy", "optimal"):
        with pytest.raises(
            TimeoutError, match="Contraction planning exceeded maximum_planning_seconds."
        ):
            phx.ein.contract_path_shapes(
                "ab,bc,cd->ad",
                ((2, 3), (3, 4), (4, 5)),
                optimize=mode,
                deadline=expired,
            )
    for invalid in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="deadline must be finite"):
            phx.ein.contract_path_shapes("i->i", ((1,),), deadline=invalid)


def test_ein_rearrange_preserves_order_and_zero_elements() -> None:
    values = jnp.arange(6.0).reshape(2, 3)
    weight = jnp.arange(12.0).reshape(3, 4)
    apply = jax.jit(
        lambda x, matrix: phx.ein.contract(
            "...i,ij->...j",
            x,
            matrix,
            backend="jax",
        )
    )

    result = apply(values, weight)
    expected = values @ weight
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    assert jnp.array_equal(result, expected)
    values = jnp.arange(2 * 12 * 5, dtype=jnp.int32).reshape(2, 12, 5)
    result = phx.ein.rearrange(
        values,
        "batch (height patch) channel -> batch height channel patch",
        patch=4,
    )
    expected = values.reshape(2, 3, 4, 5).transpose(0, 1, 3, 2)
    assert result.dtype == values.dtype
    assert jnp.array_equal(result, expected)

    restored = phx.ein.rearrange(
        result,
        "batch height channel patch -> batch (height patch) channel",
    )
    assert jnp.array_equal(restored, values)

    singleton = phx.ein.rearrange(
        jnp.arange(6).reshape(2, 3),
        "batch channel -> 1 channel batch 1",
    )
    assert singleton.shape == (1, 3, 2, 1)
    assert jnp.array_equal(singleton[0, :, :, 0], jnp.arange(6).reshape(2, 3).T)

    ellipsis = jnp.arange(24).reshape(2, 3, 4)
    collapsed = phx.ein.rearrange(ellipsis, "... channel -> channel (...)")
    assert jnp.array_equal(collapsed, ellipsis.transpose(2, 0, 1).reshape(4, 6))

    scalar = jnp.asarray(3.0)
    grouped_empty_ellipsis = phx.ein.rearrange(scalar, "... -> (...)")
    assert grouped_empty_ellipsis.shape == (1,)
    assert grouped_empty_ellipsis[0] == scalar

    empty = jnp.empty((0,))
    factored_empty = phx.ein.rearrange(
        empty,
        "(row column) -> row column",
        row=2,
    )
    assert factored_empty.shape == (2, 0)


def test_ein_reduce_matches_axis_reference_and_precision() -> None:
    cases = (
        ("sum", jnp.sum, jnp.arange(24).reshape(2, 3, 4)),
        ("mean", jnp.mean, jnp.arange(24.0).reshape(2, 3, 4)),
        ("prod", jnp.prod, jnp.arange(1, 25).reshape(2, 3, 4)),
        ("min", jnp.min, jnp.arange(24).reshape(2, 3, 4)),
        ("max", jnp.max, jnp.arange(24).reshape(2, 3, 4)),
        ("all", jnp.all, jnp.asarray([True, False] * 12).reshape(2, 3, 4)),
        ("any", jnp.any, jnp.asarray([True, False] * 12).reshape(2, 3, 4)),
    )
    for name, function, values in cases:
        result = phx.ein.reduce(
            values,
            "batch time channel -> batch channel",
            name,
        )
        expected = function(values, axis=1)
        assert result.shape == expected.shape, name
        assert result.dtype == expected.dtype, name
        assert jnp.array_equal(result, expected), name
    numeric = jnp.empty((2, 0, 3), dtype=jnp.int32)
    boolean = jnp.empty((2, 0, 3), dtype=jnp.bool_)

    for name, function, values in (
        ("sum", jnp.sum, numeric),
        ("prod", jnp.prod, numeric),
        ("all", jnp.all, boolean),
        ("any", jnp.any, boolean),
    ):
        result = phx.ein.reduce(
            values,
            "batch time channel -> batch channel",
            name,
        )
        expected = function(values, axis=1)
        assert result.dtype == expected.dtype
        assert jnp.array_equal(result, expected)

    floating = numeric.astype(jnp.float64)
    mean = phx.ein.reduce(
        floating,
        "batch time channel -> batch channel",
        "mean",
    )
    expected_mean = jnp.mean(floating, axis=1)
    assert mean.dtype == expected_mean.dtype
    assert jnp.allclose(mean, expected_mean, equal_nan=True)

    for name in ("min", "max"):
        with pytest.raises(ValueError, match="zero-size array"):
            phx.ein.reduce(
                numeric,
                "batch time channel -> batch channel",
                name,
            )


def test_ein_repeat_preserves_existing_axes_and_empty_support() -> None:
    values = jnp.arange(6).reshape(2, 3)
    repeated = phx.ein.repeat(
        values,
        "batch channel -> batch replica channel",
        replica=4,
    )
    expected = jnp.broadcast_to(values[:, None, :], (2, 4, 3))
    assert jnp.array_equal(repeated, expected)

    grouped = phx.ein.repeat(
        values,
        "batch channel -> batch (replica channel)",
        replica=4,
    )
    assert jnp.array_equal(grouped, expected.reshape(2, 12))

    scalar = phx.ein.repeat(jnp.asarray(2.0), "-> replica", replica=3)
    assert jnp.array_equal(scalar, jnp.full((3,), 2.0))

    empty = phx.ein.repeat(
        jnp.empty((0, 3)),
        "batch channel -> batch replica channel",
        replica=2,
    )
    assert empty.shape == (0, 2, 3)


def test_ein_pattern_errors_report_source_location() -> None:
    cases: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: phx.ein.rearrange(jnp.ones((2,)), "axis"), "exactly one"),
        (
            lambda: phx.ein.rearrange(jnp.ones((2,)), "((axis)) -> axis"),
            "nested groups",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2,)), "2 -> 1"),
            "only anonymous literal",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2, 2)), "axis axis -> axis"),
            "appears more than once",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2, 2)), "axis -> axis"),
            "input rank",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2,)), "axis -> axis", other=2),
            "unused axis",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((6,)), "(row column) -> row column"),
            "multiple unresolved factors",
        ),
        (
            lambda: phx.ein.rearrange(
                jnp.ones((5,)),
                "(row column) -> row column",
                row=2,
            ),
            "not divisible",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2,)), "axis -> ... axis"),
            "requires an input ellipsis",
        ),
        (
            lambda: phx.ein.rearrange(jnp.ones((2, 3)), "row column -> row"),
            "cannot remove",
        ),
        (
            lambda: phx.ein.reduce(jnp.ones((2,)), "axis -> axis other", "sum"),
            "cannot add",
        ),
        (
            lambda: phx.ein.repeat(jnp.ones((2, 3)), "row column -> row"),
            "cannot remove",
        ),
        (
            lambda: phx.ein.repeat(jnp.ones((2,)), "axis -> copy axis"),
            "requires a size",
        ),
        (
            lambda: phx.ein.reduce(jnp.asarray(1.0), "... ->", "sum"),
            "must remove at least one axis",
        ),
        (
            lambda: phx.ein.repeat(jnp.ones((2,)), "axis -> axis"),
            "must add at least one named axis",
        ),
        (
            lambda: phx.ein.reduce(jnp.ones((2,)), "axis ->", "median"),
            "unsupported reduction",
        ),
        (
            lambda: phx.ein.repeat(
                jnp.ones((2,)),
                "axis -> copy axis",
                copy=True,
            ),
            "static integer",
        ),
        (
            lambda: phx.ein.repeat(
                jnp.ones((2,)),
                "axis -> copy axis",
                copy=0,
            ),
            "must be positive",
        ),
    )
    for call, message in cases:
        with pytest.raises((TypeError, ValueError), match=message) as error:
            call()
        assert "^" in str(error.value), message


def test_ein_transform_requires_static_integer_extent() -> None:
    transform = jax.jit(
        lambda values, copies: phx.ein.repeat(
            values,
            "axis -> copy axis",
            copy=copies,
        )
    )
    with pytest.raises(ValueError, match="static integer"):
        transform(jnp.ones((2,)), jnp.asarray(2))


def test_transforms_compose_under_jit_grad_jvp_and_vmap() -> None:
    weight = jnp.arange(12.0).reshape(3, 4) / 7.0

    def objective(values: Any, matrix: Any) -> Any:
        heads = phx.ein.rearrange(
            values,
            "batch (head channel) -> batch head channel",
            head=2,
        )
        replicated = phx.ein.repeat(
            heads,
            "batch head channel -> batch replica head channel",
            replica=2,
        )
        projected = phx.ein.contract(
            "brhc,cf->brhf",
            replicated,
            matrix,
            backend="jax",
        )
        return phx.ein.reduce(
            projected,
            "batch replica head feature ->",
            "sum",
        )

    def reference(values: Any, matrix: Any) -> Any:
        heads = values.reshape(values.shape[0], 2, 3)
        replicated = jnp.broadcast_to(
            heads[:, None, :, :],
            (values.shape[0], 2, 2, 3),
        )
        return jnp.sum(replicated @ matrix)

    values = jnp.arange(18.0).reshape(3, 6) / 5.0
    assert jnp.allclose(objective(values, weight), reference(values, weight))
    assert jnp.allclose(
        jax.jit(objective)(values, weight),
        jax.jit(reference)(values, weight),
    )
    assert jnp.allclose(
        jax.grad(objective)(values, weight),
        jax.grad(reference)(values, weight),
    )

    tangent = jnp.ones_like(values)
    _, transformed_tangent = jax.jvp(
        lambda x: objective(x, weight),
        (values,),
        (tangent,),
    )
    _, reference_tangent = jax.jvp(
        lambda x: reference(x, weight),
        (values,),
        (tangent,),
    )
    assert jnp.allclose(transformed_tangent, reference_tangent)

    ensemble = jnp.stack([values, values + 1.0])
    transformed_batch = jax.vmap(lambda x: objective(x, weight))(ensemble)
    reference_batch = jax.vmap(lambda x: reference(x, weight))(ensemble)
    assert jnp.allclose(transformed_batch, reference_batch)
