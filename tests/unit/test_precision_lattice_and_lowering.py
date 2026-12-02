#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for the precision lattice, power-of-two scaling, lowering, and sparse equilibration."""

from __future__ import annotations

from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

import phydrax as phx
from phydrax.linalg._equilibration import (
    build_transform,
    equilibrated_problem,
    equilibration_materialization_bytes,
    equilibration_requires_materialization,
)
from phydrax.linalg._lowering import lower_operator_with_kind
from phydrax.linalg._precision_scaling import (
    power_of_two_scale_columns,
    power_of_two_scale_tree,
    power_of_two_unscale_columns,
    power_of_two_unscale_tree,
)
from phydrax.precision import (
    accumulation_dtype_for,
    format_embeds,
    is_precision_dtype,
    join_precision_dtype,
    PrecisionRequest,
    strictly_narrower,
)


pytestmark = pytest.mark.strict_jax

la = phx.linalg


_ALL_PRECISION_DTYPES: tuple[str, ...] = (
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)


def _dense_ruiz_reference(
    matrix: np.ndarray,
    *,
    symmetric: bool,
    max_steps: int,
    tolerance: float,
    minimum_scale: float = 1e-12,
    maximum_scale: float = 1e12,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Independent NumPy float64 Ruiz / symmetric-Ruiz equilibration oracle."""
    n = matrix.shape[0]
    abs_matrix = np.abs(matrix).astype(np.float64)
    left = np.ones((n,), dtype=np.float64)
    right = np.ones((n,), dtype=np.float64)
    row_norm = np.max(abs_matrix, axis=1)
    col_norm = np.max(abs_matrix, axis=0)
    tiny = float(np.finfo(np.float64).tiny)
    steps = 0
    for _ in range(max_steps):
        if symmetric:
            sym_norm = np.maximum(row_norm, col_norm)
            left_step = np.where(
                sym_norm > 0.0,
                1.0 / np.sqrt(np.where(sym_norm > 0.0, sym_norm, 1.0)),
                1.0,
            )
            right_step = left_step
        else:
            left_step = np.where(
                row_norm > 0.0,
                1.0 / np.sqrt(np.where(row_norm > 0.0, row_norm, 1.0)),
                1.0,
            )
            right_step = np.where(
                col_norm > 0.0,
                1.0 / np.sqrt(np.where(col_norm > 0.0, col_norm, 1.0)),
                1.0,
            )
        left = np.clip(left * left_step, minimum_scale, maximum_scale)
        right = np.clip(right * right_step, minimum_scale, maximum_scale)
        scaled = left[:, None] * abs_matrix * right[None, :]
        row_norm = np.max(scaled, axis=1)
        col_norm = np.max(scaled, axis=0)
        steps += 1
        combined = np.concatenate((row_norm, col_norm))
        err = float(np.max(np.abs(np.log(np.maximum(combined, tiny)))))
        if err <= tolerance:
            break
    return left, right, steps


def _ill_scaled_sparse_matrix(
    n: int,
    *,
    symmetric: bool,
) -> tuple[phx.sparse.SparseCoordinateOperator, np.ndarray]:
    """Build an ill-scaled sparse tridiagonal matrix with scales spanning 1e-6..1e6."""
    row_exponents = np.linspace(-6.0, 6.0, n, dtype=np.float64)
    row_scales = np.power(10.0, row_exponents)
    col_scales = (
        row_scales
        if symmetric
        else np.power(10.0, np.linspace(5.0, -5.0, n, dtype=np.float64))
    )
    rows_list: list[int] = []
    cols_list: list[int] = []
    vals_list: list[float] = []
    for i in range(n):
        rows_list.append(i)
        cols_list.append(i)
        vals_list.append(4.0 * row_scales[i] * col_scales[i])
        if i + 1 < n:
            off = -0.9 if symmetric else -1.2
            rows_list.append(i)
            cols_list.append(i + 1)
            vals_list.append(off * row_scales[i] * col_scales[i + 1])
            off_lower = -0.9 if symmetric else -0.4
            rows_list.append(i + 1)
            cols_list.append(i)
            vals_list.append(off_lower * row_scales[i + 1] * col_scales[i])
    rows = np.asarray(rows_list, dtype=np.int32)
    cols = np.asarray(cols_list, dtype=np.int32)
    vals = np.asarray(vals_list, dtype=np.float64)
    dense = np.zeros((n, n), dtype=np.float64)
    dense[rows, cols] = vals

    relation = phx.sparse.EdgeRelation(
        jnp.asarray(cols, dtype=jnp.int32),
        jnp.asarray(rows, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space = la.ArraySpace((n,), dtype=jnp.float64)
    props = (
        la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        )
        if symmetric
        else la.OperatorProperties()
    )
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals, dtype=jnp.float64),
        source=space,
        target=space,
        properties=props,
    )
    return operator, dense


# ---------------------------------------------------------------------------
# 1. Precision lattice & closed selector aliases
# ---------------------------------------------------------------------------


def test_precision_lattice_exact_chains_and_antisymmetry() -> None:
    chains: tuple[tuple[str, ...], ...] = (
        ("float8_e4m3fn", "float16", "float32", "float64"),
        ("float8_e5m2", "bfloat16", "float32", "float64"),
        ("complex64", "complex128"),
    )
    for chain in chains:
        for i, child in enumerate(chain):
            for j, parent in enumerate(chain):
                if i < j:
                    assert format_embeds(child, parent) is True
                    assert strictly_narrower(child, parent) is True
                    assert format_embeds(parent, child) is False
                    assert strictly_narrower(parent, child) is False
                elif i == j:
                    assert format_embeds(child, parent) is True
                    assert strictly_narrower(child, parent) is False

    # Dtype objects resolve identically to canonical string names.
    assert format_embeds(jnp.float16, jnp.float32) is True
    assert strictly_narrower(np.float32, np.float64) is True
    assert format_embeds(jnp.complex64, jnp.complex128) is True


def test_fp8_finite_embeddings_match_every_encoded_numerical_value() -> None:
    values = {}
    for dtype in _ALL_PRECISION_DTYPES[:4]:
        decoded = np.arange(256, dtype=np.uint8).view(np.dtype(dtype)).astype(np.float32)
        values[dtype] = set(decoded[np.isfinite(decoded)].tolist())
    for child, finite in values.items():
        for parent, allowed in values.items():
            assert format_embeds(child, parent) == (finite <= allowed), (child, parent)


def test_precision_lattice_incomparability_and_reflexivity() -> None:
    assert format_embeds("float16", "bfloat16") is False
    assert format_embeds("bfloat16", "float16") is False
    assert strictly_narrower("float16", "bfloat16") is False
    assert strictly_narrower("bfloat16", "float16") is False

    # Real and complex families do not embed in each other.
    for real_dt in ("float16", "bfloat16", "float32", "float64"):
        for complex_dt in ("complex64", "complex128"):
            assert format_embeds(real_dt, complex_dt) is False
            assert format_embeds(complex_dt, real_dt) is False
            assert strictly_narrower(real_dt, complex_dt) is False
            assert strictly_narrower(complex_dt, real_dt) is False

    for dtype_name in _ALL_PRECISION_DTYPES:
        assert format_embeds(dtype_name, dtype_name) is True
        assert strictly_narrower(dtype_name, dtype_name) is False


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ("float8_e4m3fn", "float32"),
        ("float8_e5m2", "float32"),
        ("float8_e4m3fnuz", "float32"),
        ("float8_e5m2fnuz", "float32"),
        ("float16", "float32"),
        ("bfloat16", "float32"),
        ("float32", "float32"),
        ("float64", "float64"),
        ("complex64", "complex64"),
        ("complex128", "complex128"),
    ],
    ids=[
        "fp8_e4m3",
        "fp8_e5m2",
        "fp8_e4m3fnuz",
        "fp8_e5m2fnuz",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ],
)
def test_accumulation_dtype_for_promotes_only_sub_float32_reals(
    storage: str,
    expected: str,
) -> None:
    assert accumulation_dtype_for(storage) == expected


def test_is_precision_dtype_classifies_supported_and_non_precision_dtypes() -> None:
    for dtype_name in _ALL_PRECISION_DTYPES:
        assert is_precision_dtype(dtype_name) is True, dtype_name
        assert is_precision_dtype(jnp.dtype(dtype_name)) is True, dtype_name

    for non_precision in (jnp.int32, jnp.int64, jnp.uint8, jnp.bool_, np.int16):
        assert is_precision_dtype(non_precision) is False, str(non_precision)


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        (("float16", "bfloat16"), "float32"),
        (("bfloat16", "float16"), "float32"),
        (("float16", "complex64"), "complex64"),
        (("bfloat16", "complex64"), "complex64"),
        (("float32", "complex64"), "complex64"),
        (("float64", "complex64"), "complex128"),
        (("float16", "complex128"), "complex128"),
        (("float32", "complex128"), "complex128"),
        (("float8_e4m3fn", "float8_e5m2"), "float32"),
        (("float8_e4m3fn", "float8_e4m3fnuz"), "float32"),
        (("float8_e5m2", "float8_e5m2fnuz"), "float8_e5m2fnuz"),
        (("float8_e5m2fnuz", "float8_e5m2"), "float8_e5m2fnuz"),
        (("float8_e4m3fn", "float16"), "float16"),
        (("float8_e5m2", "bfloat16"), "bfloat16"),
        (("float8_e4m3fn", "float16", "bfloat16"), "float32"),
    ],
    ids=[
        "f16-bf16",
        "bf16-f16",
        "f16-c64",
        "bf16-c64",
        "f32-c64",
        "f64-c64",
        "f16-c128",
        "f32-c128",
        "fp8-e4m3-e5m2",
        "fp8-e4m3-e4m3fnuz",
        "fp8-e5m2-e5m2fnuz",
        "fp8-e5m2fnuz-e5m2",
        "fp8-e4m3-f16",
        "fp8-e5m2-bf16",
        "fp8-f16-bf16",
    ],
)
def test_join_precision_dtype_computes_exact_lattice_join(
    inputs: tuple[str, ...],
    expected: str,
) -> None:
    assert join_precision_dtype(*inputs) == expected


def test_join_precision_dtype_preserves_identical_dtypes_and_refuses_empty() -> None:
    for dtype_name in _ALL_PRECISION_DTYPES:
        assert join_precision_dtype(dtype_name) == dtype_name, dtype_name
        assert join_precision_dtype(dtype_name, dtype_name) == dtype_name, dtype_name

    with pytest.raises(ValueError, match="at least one precision dtype"):
        join_precision_dtype()


def test_closed_selector_aliases_expose_non_empty_literal_members() -> None:
    scaling_members = get_args(la.PrecisionCastScaling)
    lowering_members = get_args(la.LoweringKind)
    equilibration_members = get_args(la.EquilibrationMode)

    assert scaling_members == ("power-of-two", "none")
    assert lowering_members == ("identity", "native-lowered", "cast-wrapper")
    assert equilibration_members == (
        "none",
        "ruiz",
        "symmetric-ruiz",
        "symmetric-jacobi",
        "explicit",
    )


# ---------------------------------------------------------------------------
# 2. PrecisionRequest sub-float32 refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ("accumulation", "residual", "certification"))
@pytest.mark.parametrize("narrow_dtype", ("float16", "bfloat16", "float8_e4m3fn"))
def test_precision_request_refuses_sub_float32_for_protected_roles(
    role: str,
    narrow_dtype: str,
) -> None:
    with pytest.raises(ValueError, match="requires float32 or wider"):
        PrecisionRequest("linear-solve", {role: narrow_dtype})


@pytest.mark.parametrize("role", ("compute", "storage"))
@pytest.mark.parametrize("narrow_dtype", ("float16", "bfloat16"))
def test_precision_request_accepts_sub_float32_for_compute_and_storage(
    role: str,
    narrow_dtype: str,
) -> None:
    request = PrecisionRequest(
        "linear-solve",
        {role: narrow_dtype, "accumulation": "float32", "residual": "float64"},
    )
    assert dict(request.requested)[role] == narrow_dtype
    assert dict(request.requested)["accumulation"] == "float32"
    assert dict(request.requested)["residual"] == "float64"


# ---------------------------------------------------------------------------
# 3. Power-of-two scaling (columns & PyTrees, extreme exponents, subnormals, jit & grad)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_dtype", "rtol"),
    [
        (jnp.float32, 1e-6),
        (jnp.float16, 2e-3),
        (jnp.bfloat16, 1.5e-2),
    ],
    ids=["float32", "float16", "bfloat16"],
)
def test_power_of_two_columns_roundtrip_extreme_exponents_without_overflow(
    target_dtype: DTypeLike,
    rtol: float,
) -> None:
    rng = np.random.default_rng(17)
    base = rng.uniform(0.5, 1.5, size=(6, 3)).astype(np.float64)
    col_scales = np.asarray([1e200, 1e-200, 1.0], dtype=np.float64)
    columns_np = base * col_scales[None, :]
    columns = jnp.asarray(columns_np, dtype=jnp.float64)

    @jax.jit
    def roundtrip(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        scaled, shift = power_of_two_scale_columns(x, target_dtype=target_dtype)
        restored = power_of_two_unscale_columns(scaled, shift, output_dtype=jnp.float64)
        return scaled, shift, restored

    scaled, shift, restored = roundtrip(columns)
    assert scaled.dtype == jnp.dtype(target_dtype)
    assert shift.dtype == jnp.dtype(jnp.int32)
    assert restored.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(jnp.isfinite(scaled)))
    assert bool(jnp.all(jnp.isfinite(restored)))
    np.testing.assert_allclose(np.asarray(restored), columns_np, rtol=rtol, atol=0.0)

    # Exact dyadic mantissas roundtrip bit-for-bit across huge exponent gaps.
    dyadic_np = np.asarray(
        [
            [np.ldexp(1.5, 600), np.ldexp(-1.25, -600)],
            [np.ldexp(-0.75, 600), np.ldexp(0.5, -600)],
        ],
        dtype=np.float64,
    )
    _, _, dyadic_restored = roundtrip(jnp.asarray(dyadic_np, dtype=jnp.float64))
    np.testing.assert_array_equal(np.asarray(dyadic_restored), dyadic_np)


def test_power_of_two_columns_handles_zero_and_nonfinite_columns_independently() -> None:
    columns = jnp.asarray(
        [
            [0.0, np.nan, np.inf, 1.5e200],
            [0.0, 1.0, 2.0, -3.0e200],
            [0.0, -1.0, 3.0, 0.75e200],
        ],
        dtype=jnp.float64,
    )
    scaled, shift = power_of_two_scale_columns(columns, target_dtype=jnp.float32)
    restored = power_of_two_unscale_columns(scaled, shift, output_dtype=jnp.float64)

    np.testing.assert_array_equal(np.asarray(shift[:3]), np.zeros((3,), dtype=np.int32))
    assert int(shift[3]) > 600
    np.testing.assert_array_equal(
        np.asarray(restored[:, 0]), np.zeros((3,), dtype=np.float64)
    )
    assert bool(jnp.isnan(restored[0, 1]))
    assert bool(jnp.isinf(restored[0, 2]))
    assert bool(jnp.all(jnp.isfinite(restored[:, 3])))
    np.testing.assert_allclose(
        np.asarray(restored[:, 3]),
        np.asarray([1.5e200, -3.0e200, 0.75e200], dtype=np.float64),
        rtol=1e-6,
    )


def test_power_of_two_scaling_complex128_to_complex64_columns_and_tree() -> None:
    cols_np = np.asarray(
        [
            [(3.0 + 4.0j) * 1e200, (1.0 - 2.0j) * 1e-200],
            [(-1.5 + 0.25j) * 1e200, (0.5 + 0.75j) * 1e-200],
        ],
        dtype=np.complex128,
    )
    scaled, shift = power_of_two_scale_columns(
        jnp.asarray(cols_np, dtype=jnp.complex128),
        target_dtype=jnp.complex64,
    )
    restored = power_of_two_unscale_columns(scaled, shift, output_dtype=jnp.complex128)
    assert scaled.dtype == jnp.dtype(jnp.complex64)
    assert restored.dtype == jnp.dtype(jnp.complex128)
    assert bool(jnp.all(jnp.isfinite(scaled)))
    np.testing.assert_allclose(np.asarray(restored), cols_np, rtol=1e-6, atol=0.0)

    tree_np = {
        "a": np.asarray([2.0 - 1.0j, -0.5 + 3.0j], dtype=np.complex128) * 1e200,
        "b": (np.asarray([[1.0 + 1.0j]], dtype=np.complex128) * 1e200,),
    }
    tree_in = jax.tree.map(lambda arr: jnp.asarray(arr, dtype=jnp.complex128), tree_np)
    scaled_tree, tree_shift = power_of_two_scale_tree(tree_in, target_dtype=jnp.complex64)
    restored_tree = power_of_two_unscale_tree(
        scaled_tree, tree_shift, output_dtype=jnp.complex128
    )
    assert tree_shift.ndim == 0
    for leaf_ref, leaf_scaled, leaf_out in zip(
        jax.tree.leaves(tree_np),
        jax.tree.leaves(scaled_tree),
        jax.tree.leaves(restored_tree),
        strict=True,
    ):
        assert leaf_scaled.dtype == jnp.dtype(jnp.complex64)
        assert leaf_out.dtype == jnp.dtype(jnp.complex128)
        assert bool(jnp.all(jnp.isfinite(leaf_scaled)))
        np.testing.assert_allclose(np.asarray(leaf_out), leaf_ref, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    ("target_dtype", "rtol"),
    [
        (jnp.float32, 1e-6),
        (jnp.float16, 2e-3),
        (jnp.bfloat16, 1.5e-2),
    ],
    ids=["float32", "float16", "bfloat16"],
)
@pytest.mark.parametrize("scale", (1e200, 1e-200), ids=["overflow", "underflow"])
def test_power_of_two_tree_roundtrip_and_zero_tree(
    target_dtype: DTypeLike,
    rtol: float,
    scale: float,
) -> None:
    tree_np = {
        "u": np.asarray([1.25, -0.75, 0.5], dtype=np.float64) * scale,
        "v": (np.asarray([[1.0, -0.5], [0.25, 1.5]], dtype=np.float64) * scale,),
    }
    tree = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), tree_np)

    @jax.jit
    def roundtrip(t: dict[str, object]) -> tuple[object, jax.Array, object]:
        s, exp = power_of_two_scale_tree(t, target_dtype=target_dtype)
        u = power_of_two_unscale_tree(s, exp, output_dtype=jnp.float64)
        return s, exp, u

    scaled, exp, restored = roundtrip(tree)
    assert exp.dtype == jnp.dtype(jnp.int32)
    for ref, s_leaf, r_leaf in zip(
        jax.tree.leaves(tree_np),
        jax.tree.leaves(scaled),
        jax.tree.leaves(restored),
        strict=True,
    ):
        assert s_leaf.dtype == jnp.dtype(target_dtype)
        assert r_leaf.dtype == jnp.dtype(jnp.float64)
        assert bool(jnp.all(jnp.isfinite(s_leaf)))
        np.testing.assert_allclose(np.asarray(r_leaf), ref, rtol=rtol, atol=0.0)

    zeros = jax.tree.map(jnp.zeros_like, tree)
    _, zero_exp, zero_restored = roundtrip(zeros)
    assert int(zero_exp) == 0
    for leaf in jax.tree.leaves(zero_restored):
        np.testing.assert_array_equal(
            np.asarray(leaf), np.zeros(leaf.shape, dtype=np.float64)
        )


def test_power_of_two_scale_tree_handles_mixed_bfloat16_and_float16_leaves() -> None:
    bf16_leaf = jnp.asarray([1.5, -0.5, 2.0], dtype=jnp.bfloat16)
    f16_leaf = jnp.asarray([[0.25, -1.25], [3.5, 0.75]], dtype=jnp.float16)
    tree = {"bf16": bf16_leaf, "f16": f16_leaf}

    scaled, shift = power_of_two_scale_tree(tree, target_dtype=jnp.float32)
    restored = power_of_two_unscale_tree(scaled, shift, output_dtype=jnp.float32)

    assert shift.dtype == jnp.dtype(jnp.int32)
    for orig, s_leaf, r_leaf in zip(
        (bf16_leaf, f16_leaf),
        (scaled["bf16"], scaled["f16"]),
        (restored["bf16"], restored["f16"]),
        strict=True,
    ):
        assert s_leaf.dtype == jnp.dtype(jnp.float32)
        assert r_leaf.dtype == jnp.dtype(jnp.float32)
        np.testing.assert_array_equal(
            np.asarray(r_leaf),
            np.asarray(orig.astype(jnp.float32)),
        )


def test_power_of_two_scaling_preserves_float16_and_float64_subnormals() -> None:
    # float16(6e-5) lies below float16 min normal (2^-14 ~= 6.1035e-5).
    f16_sub_val = np.float16(6e-5)
    assert abs(float(f16_sub_val)) < float(np.finfo(np.float16).tiny)
    f16_cols = jnp.asarray([[f16_sub_val], [-f16_sub_val]], dtype=jnp.float16)
    scaled_f16, shift_f16 = power_of_two_scale_columns(f16_cols, target_dtype=jnp.float16)
    restored_f16 = power_of_two_unscale_columns(
        scaled_f16, shift_f16, output_dtype=jnp.float16
    )
    assert bool(jnp.all(jnp.isfinite(scaled_f16)))
    assert bool(jnp.all(scaled_f16 != jnp.zeros((), dtype=jnp.float16)))
    np.testing.assert_array_equal(np.asarray(restored_f16), np.asarray(f16_cols))

    scaled_f16_tree, shift_f16_tree = power_of_two_scale_tree(
        {"sub": f16_cols[:, 0]}, target_dtype=jnp.float16
    )
    restored_f16_tree = power_of_two_unscale_tree(
        scaled_f16_tree, shift_f16_tree, output_dtype=jnp.float16
    )
    np.testing.assert_array_equal(
        np.asarray(restored_f16_tree["sub"]),
        np.asarray(f16_cols[:, 0]),
    )

    # float64(1e-308) lies below float64 min normal (~2.225e-308).
    f64_sub_np = np.asarray([[1e-308, -1e-308], [-0.5e-308, 0.25e-308]], dtype=np.float64)
    assert float(np.max(np.abs(f64_sub_np))) < float(np.finfo(np.float64).tiny)
    f64_cols = jnp.asarray(f64_sub_np, dtype=jnp.float64)

    scaled_f64_to_f32, shift_f64_to_f32 = power_of_two_scale_columns(
        f64_cols, target_dtype=jnp.float32
    )
    restored_f64_from_f32 = power_of_two_unscale_columns(
        scaled_f64_to_f32, shift_f64_to_f32, output_dtype=jnp.float64
    )
    assert bool(jnp.all(jnp.isfinite(scaled_f64_to_f32)))
    assert bool(jnp.all(scaled_f64_to_f32 != jnp.zeros((), dtype=jnp.float32)))
    np.testing.assert_allclose(
        np.asarray(restored_f64_from_f32), f64_sub_np, rtol=1e-6, atol=0.0
    )

    scaled_f64_tree, shift_f64_tree = power_of_two_scale_tree(
        {"sub": f64_cols}, target_dtype=jnp.float64
    )
    restored_f64_tree = power_of_two_unscale_tree(
        scaled_f64_tree, shift_f64_tree, output_dtype=jnp.float64
    )
    np.testing.assert_allclose(
        np.asarray(restored_f64_tree["sub"]), f64_sub_np, rtol=1e-12, atol=0.0
    )


def test_power_of_two_columns_collective_max_controls_shared_shift() -> None:
    cols_np = np.asarray([[1.0, 2.0], [-0.5, 1.5]], dtype=np.float64)
    cols = jnp.asarray(cols_np, dtype=jnp.float64)
    peer_bound = jnp.asarray([16.0, 32.0], dtype=jnp.float64)

    def peer_max(local_max: jax.Array) -> jax.Array:
        return jnp.maximum(local_max, peer_bound)

    _, local_shift = power_of_two_scale_columns(cols, target_dtype=jnp.float32)
    scaled, shared_shift = power_of_two_scale_columns(
        cols,
        target_dtype=jnp.float32,
        collective_max=peer_max,
    )
    restored = power_of_two_unscale_columns(
        scaled, shared_shift, output_dtype=jnp.float64
    )

    assert bool(jnp.all(shared_shift > local_shift))
    np.testing.assert_allclose(np.asarray(restored), cols_np, rtol=1e-6, atol=0.0)

    with pytest.raises(TypeError, match="collective_max must be callable or None"):
        power_of_two_scale_columns(
            cols,
            target_dtype=jnp.float32,
            collective_max=123,  # ty: ignore[invalid-argument-type]
        )


def test_power_of_two_scaling_rejects_invalid_exponent_bias_and_float8() -> None:
    cols = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float64)
    tree = {"a": jnp.asarray([1.0, 2.0], dtype=jnp.float64)}

    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="exponent_bias must be an int or None"):
            power_of_two_scale_columns(
                cols, target_dtype=jnp.float32, exponent_bias=bad_bool
            )
        with pytest.raises(TypeError, match="exponent_bias must be an int or None"):
            power_of_two_scale_tree(
                tree, target_dtype=jnp.float32, exponent_bias=bad_bool
            )

    for bad_bias in (100, -100):
        with pytest.raises(ValueError, match="exponent_bias must lie in"):
            power_of_two_scale_columns(
                cols, target_dtype=jnp.float16, exponent_bias=bad_bias
            )
        with pytest.raises(ValueError, match="exponent_bias must lie in"):
            power_of_two_scale_tree(
                tree, target_dtype=jnp.float16, exponent_bias=bad_bias
            )

    with pytest.raises(ValueError, match="does not support float8"):
        power_of_two_scale_columns(cols, target_dtype="float8_e4m3fn")


@pytest.mark.parametrize("scale", (1.0, 1e200, 1e-200), ids=["unit", "large", "small"])
def test_power_of_two_scaling_gradients_stop_shift_and_preserve_ldexp_derivative(
    scale: float,
) -> None:
    weights_cols = jnp.asarray(
        [[1.25, -0.5], [0.75, 2.0], [-1.5, 0.25]],
        dtype=jnp.float64,
    )
    x_cols = (
        jnp.asarray([[1.0, 2.0], [-0.5, 1.5], [0.25, -1.0]], dtype=jnp.float64) * scale
    )
    # Normalize weights by scale so the cotangent at the float32 intermediate stays
    # O(1) while verifying stop_gradient on the exponent shift and exact ldexp VJP.
    scaled_weights = weights_cols / jnp.asarray(scale, dtype=jnp.float64)

    @jax.jit
    def col_objective(x: jax.Array) -> jax.Array:
        scaled, shift = power_of_two_scale_columns(x, target_dtype=jnp.float32)
        unscaled = power_of_two_unscale_columns(scaled, shift, output_dtype=jnp.float64)
        return jnp.sum(scaled_weights * unscaled)

    grad_cols = jax.grad(col_objective)(x_cols)
    assert grad_cols.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(jnp.isfinite(grad_cols)))
    np.testing.assert_allclose(
        np.asarray(grad_cols) * scale,
        np.asarray(weights_cols),
        rtol=1e-6,
        atol=1e-12,
    )

    # Check direct gradient of scale_columns alone: d/dx sum(ldexp(x, -s)) = 2^(-s),
    # for both float64 and float32 target outputs at extreme exponents.
    _, expected_shift = power_of_two_scale_columns(x_cols, target_dtype=jnp.float64)
    expected_direct = np.broadcast_to(
        np.ldexp(np.ones((1, 2), dtype=np.float64), -np.asarray(expected_shift)[None, :]),
        x_cols.shape,
    )
    direct_grad_f64 = jax.grad(
        lambda x: jnp.sum(power_of_two_scale_columns(x, target_dtype=jnp.float64)[0])
    )(x_cols)
    np.testing.assert_allclose(np.asarray(direct_grad_f64), expected_direct, rtol=1e-14)

    direct_grad_f32 = jax.grad(
        lambda x: jnp.sum(
            power_of_two_scale_columns(x, target_dtype=jnp.float32)[0]
        ).astype(jnp.float64)
    )(x_cols)
    np.testing.assert_allclose(np.asarray(direct_grad_f32), expected_direct, rtol=1e-6)

    # Check PyTree scale/unscale gradient at the same extreme scale.
    tree_x = {"p": x_cols[:, 0], "q": x_cols[:, 1]}
    tree_w = {"p": scaled_weights[:, 0], "q": scaled_weights[:, 1]}

    @jax.jit
    def tree_objective(t: dict[str, jax.Array]) -> jax.Array:
        scaled, shift = power_of_two_scale_tree(t, target_dtype=jnp.float32)
        unscaled = power_of_two_unscale_tree(scaled, shift, output_dtype=jnp.float64)
        leaves = jax.tree.leaves(unscaled)
        w_leaves = jax.tree.leaves(tree_w)
        total = jnp.zeros((), dtype=jnp.float64)
        for w, u in zip(w_leaves, leaves, strict=True):
            total = total + jnp.sum(w * u)
        return total

    grad_tree = jax.grad(tree_objective)(tree_x)
    for key in ("p", "q"):
        assert bool(jnp.all(jnp.isfinite(grad_tree[key])))
        np.testing.assert_allclose(
            np.asarray(grad_tree[key]) * scale,
            np.asarray(tree_w[key]) * scale,
            rtol=1e-6,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 4. lower_space & complex64 strict_jax lowering/application
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_dtype",
    (jnp.float32, jnp.float16, jnp.bfloat16),
    ids=["float32", "float16", "bfloat16"],
)
def test_lower_space_supports_all_canonical_real_spaces(
    target_dtype: DTypeLike,
) -> None:
    expected = np.dtype(target_dtype)

    euclidean_arr = la.ArraySpace((4,), dtype=jnp.float64)
    lowered_arr = la.lower_space(euclidean_arr, target_dtype)
    assert isinstance(lowered_arr, la.ArraySpace)
    assert lowered_arr.dtype == expected
    assert isinstance(lowered_arr.pairing, la.EuclideanPairing)

    diag_weights = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    diag_arr = la.ArraySpace(
        (4,), dtype=jnp.float64, pairing=la.DiagonalPairing(diag_weights)
    )
    lowered_diag = la.lower_space(diag_arr, target_dtype)
    assert isinstance(lowered_diag, la.ArraySpace)
    assert lowered_diag.dtype == expected
    assert isinstance(lowered_diag.pairing, la.DiagonalPairing)
    assert lowered_diag.pairing.weights.dtype == expected

    pytree_space = la.PyTreeSpace(
        {
            "a": jax.ShapeDtypeStruct((3,), jnp.float64),
            "b": jax.ShapeDtypeStruct((2, 2), jnp.float64),
        },
        pairing=la.DiagonalPairing(
            {
                "a": jnp.ones((3,), dtype=jnp.float64),
                "b": jnp.full((2, 2), 2.0, dtype=jnp.float64),
            }
        ),
    )
    lowered_pytree = la.lower_space(pytree_space, target_dtype)
    assert isinstance(lowered_pytree, la.PyTreeSpace)
    assert all(
        np.dtype(spec.dtype) == expected
        for spec in jax.tree.leaves(lowered_pytree.structure())
    )
    assert isinstance(lowered_pytree.pairing, la.DiagonalPairing)
    assert all(
        leaf.dtype == expected for leaf in jax.tree.leaves(lowered_pytree.pairing.weights)
    )

    block_space = la.BlockSpace((euclidean_arr, diag_arr), names=("u", "p"))
    lowered_block = la.lower_space(block_space, target_dtype)
    assert isinstance(lowered_block, la.BlockSpace)
    assert lowered_block.names == ("u", "p")
    assert all(
        np.dtype(spec.dtype) == expected
        for spec in jax.tree.leaves(lowered_block.structure())
    )

    tensor_space = la.TensorProductSpace(
        (
            la.ArraySpace((2,), dtype=jnp.float64),
            la.ArraySpace((3,), dtype=jnp.float64),
        )
    )
    lowered_tensor = la.lower_space(tensor_space, target_dtype)
    assert isinstance(lowered_tensor, la.TensorProductSpace)
    assert np.dtype(lowered_tensor.structure().dtype) == expected

    dual_space = la.DualSpace(diag_arr)
    lowered_dual = la.lower_space(dual_space, target_dtype)
    assert isinstance(lowered_dual, la.DualSpace)
    assert isinstance(lowered_dual.primal, la.ArraySpace)
    assert lowered_dual.primal.dtype == expected


def test_lower_space_complex128_to_complex64_and_identity() -> None:
    arr = la.ArraySpace(
        (3,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.complex128)),
    )
    assert la.lower_space(arr, jnp.complex128) is arr

    lowered = la.lower_space(arr, jnp.complex64)
    assert isinstance(lowered, la.ArraySpace)
    assert lowered.dtype == np.dtype(np.complex64)
    assert isinstance(lowered.pairing, la.DiagonalPairing)
    assert lowered.pairing.weights.dtype == np.dtype(np.complex64)

    dual_lowered = la.lower_space(la.DualSpace(arr), jnp.complex64)
    assert isinstance(dual_lowered, la.DualSpace)
    assert np.dtype(dual_lowered.primal.structure().dtype) == np.dtype(np.complex64)


def test_complex64_strict_jax_lowering_and_application_for_diagonal_pairing_and_tensor_product() -> (
    None
):
    # DiagonalPairing with real weights on a complex128 space lowers weights to float32
    # and applies cleanly to complex64 vectors under strict_jax.
    weights_np = np.asarray([1.5, 2.5, 4.0], dtype=np.float64)
    diag_space = la.ArraySpace(
        (3,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(weights_np, dtype=jnp.float64)),
    )
    low_diag = la.lower_space(diag_space, jnp.complex64)
    assert isinstance(low_diag, la.ArraySpace)
    assert low_diag.dtype == np.dtype(np.complex64)
    assert isinstance(low_diag.pairing, la.DiagonalPairing)
    assert low_diag.pairing.weights.dtype == np.dtype(np.float32)

    u_np = np.asarray([1.0 + 2.0j, -0.5 + 1.5j, 3.0 - 0.25j], dtype=np.complex64)
    v_np = np.asarray([-2.0 + 0.5j, 1.0 - 1.0j, 0.5 + 2.0j], dtype=np.complex64)
    u = jnp.asarray(u_np, dtype=jnp.complex64)
    v = jnp.asarray(v_np, dtype=jnp.complex64)

    inner_val = low_diag.inner(u, v)
    riesz_val = low_diag.riesz(u)
    inv_riesz_val = low_diag.inverse_riesz(riesz_val)
    assert inner_val.dtype == jnp.dtype(jnp.complex64)
    assert riesz_val.dtype == jnp.dtype(jnp.complex64)
    assert inv_riesz_val.dtype == jnp.dtype(jnp.complex64)
    np.testing.assert_allclose(
        complex(inner_val),
        complex(np.vdot(u_np, weights_np.astype(np.float32) * v_np)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(riesz_val),
        weights_np.astype(np.float32) * u_np,
        rtol=1e-6,
    )
    np.testing.assert_allclose(np.asarray(inv_riesz_val), u_np, rtol=1e-6)

    # TensorProductSpace of complex128 spaces lowers to complex64 and applies cleanly.
    w1_np = np.asarray([1.0, 2.0], dtype=np.float64)
    w2_np = np.asarray([0.5, 1.5, 3.0], dtype=np.float64)
    f1 = la.ArraySpace(
        (2,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(w1_np, dtype=jnp.float64)),
    )
    f2 = la.ArraySpace(
        (3,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(w2_np, dtype=jnp.float64)),
    )
    tp_space = la.TensorProductSpace((f1, f2))
    low_tp = la.lower_space(tp_space, jnp.complex64)
    assert isinstance(low_tp, la.TensorProductSpace)
    assert np.dtype(low_tp.structure().dtype) == np.dtype(np.complex64)

    a_np = (
        np.arange(1, 7, dtype=np.float32) + 1j * np.arange(6, 0, -1, dtype=np.float32)
    ).reshape((2, 3))
    b_np = (
        np.arange(2, 8, dtype=np.float32) - 0.5j * np.arange(1, 7, dtype=np.float32)
    ).reshape((2, 3))
    metric_np = np.outer(w1_np, w2_np).astype(np.float32)
    a = jnp.asarray(a_np, dtype=jnp.complex64)
    b = jnp.asarray(b_np, dtype=jnp.complex64)

    tp_inner = low_tp.inner(a, b)
    tp_riesz = low_tp.riesz(a)
    tp_inv = low_tp.inverse_riesz(tp_riesz)
    assert tp_inner.dtype == jnp.dtype(jnp.complex64)
    assert tp_riesz.dtype == jnp.dtype(jnp.complex64)
    np.testing.assert_allclose(
        complex(tp_inner),
        complex(np.vdot(a_np.ravel(), (metric_np * b_np).ravel())),
        rtol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(tp_riesz), metric_np * a_np, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(tp_inv), a_np, rtol=1e-6)


def test_complex64_strict_jax_lowering_and_application_for_symmetric_low_rank() -> None:
    rng = np.random.default_rng(77)
    factor_np = (rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))).astype(
        np.complex128
    )
    weights_np = np.asarray([1.5, 2.5], dtype=np.float64)
    op = la.SymmetricLowRankLinearOperator(
        jnp.asarray(factor_np, dtype=jnp.complex128),
        weights=jnp.asarray(weights_np, dtype=jnp.float64),
        positive_semidefinite=True,
    )

    lowered, kind = lower_operator_with_kind(op, jnp.complex64)
    assert kind == "native-lowered"
    assert isinstance(lowered, la.SymmetricLowRankLinearOperator)
    assert lowered.factor.dtype == jnp.dtype(jnp.complex64)
    assert lowered.weights.dtype == jnp.dtype(jnp.float32)

    dense_ref = (factor_np * weights_np[None, :]) @ factor_np.conj().T
    x_np = (rng.normal(size=(4,)) + 1j * rng.normal(size=(4,))).astype(np.complex64)
    x = jnp.asarray(x_np, dtype=jnp.complex64)

    mv_out = lowered.mv(x)
    t_out = lowered.transpose_mv(x)
    adj_out = lowered.adjoint_mv(x)
    mat_out = la.materialize(lowered, la.MaterializationPolicy())
    diag_out = la.assemble_diagonal(lowered)

    for arr in (mv_out, t_out, adj_out, mat_out, diag_out):
        assert arr.dtype == jnp.dtype(jnp.complex64)

    np.testing.assert_allclose(np.asarray(mv_out), dense_ref @ x_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(t_out), dense_ref.T @ x_np, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(adj_out), dense_ref.conj().T @ x_np, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(mat_out), dense_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(diag_out), np.diag(dense_ref), rtol=1e-5, atol=1e-5
    )


def test_lower_space_refuses_widening_incomparable_and_operator_pairing() -> None:
    f32_space = la.ArraySpace((4,), dtype=jnp.float32)
    f16_space = la.ArraySpace((4,), dtype=jnp.float16)
    bf16_space = la.ArraySpace((4,), dtype=jnp.bfloat16)

    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.lower_space(f32_space, jnp.float64)
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.lower_space(f16_space, jnp.bfloat16)
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.lower_space(bf16_space, jnp.float16)
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.lower_space(f32_space, jnp.complex64)

    spd_mat = jnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=jnp.float64)
    spd_op = la.DenseLinearOperator(
        spd_mat,
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    op_pairing = la.OperatorPairing(
        spd_op,
        prepared_inverse=la.prepare(la.LinearSystem(spd_op)),
    )
    paired_space = la.ArraySpace((2,), dtype=jnp.float64, pairing=op_pairing)
    with pytest.raises(la.LinearCapabilityError, match="OperatorPairing"):
        la.lower_space(paired_space, jnp.float32)


# ---------------------------------------------------------------------------
# 5. lower_operator / lower_operator_with_kind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_dtype", "tol"),
    [
        (jnp.float32, 1e-5),
        (jnp.float16, 2e-2),
        (jnp.bfloat16, 2e-2),
    ],
    ids=["float32", "float16", "bfloat16"],
)
def test_lower_operator_sparse_preserves_relation_pattern_and_accumulates_float32(
    target_dtype: DTypeLike,
    tol: float,
) -> None:
    n = 6
    sparse_op, _ = _ill_scaled_sparse_matrix(n, symmetric=True)
    scaled_vals = jnp.asarray(
        np.where(
            np.arange(sparse_op.coefficients.size) % 3 == 0,
            4.0,
            -0.5,
        ),
        dtype=jnp.float64,
    )
    op = sparse_op.with_coefficients(scaled_vals)
    dense_ref = np.asarray(op.as_dense(), dtype=np.float64)
    ref_storage = op.sparse_storage()

    lowered, kind = lower_operator_with_kind(op, target_dtype)
    assert kind == "native-lowered"
    assert isinstance(lowered, phx.sparse.SparseCoordinateOperator)
    assert lowered.relation is op.relation
    assert lowered.coefficients.dtype == jnp.dtype(target_dtype)
    assert lowered.accumulation_dtype == np.dtype(np.float32)

    low_storage = lowered.sparse_storage()
    assert low_storage.values.dtype == jnp.dtype(target_dtype)
    np.testing.assert_array_equal(
        np.asarray(low_storage.indices), np.asarray(ref_storage.indices)
    )
    np.testing.assert_array_equal(
        np.asarray(low_storage.indptr), np.asarray(ref_storage.indptr)
    )

    x_np = np.linspace(0.25, 1.75, n, dtype=np.float64)
    y_low = lowered.mv(jnp.asarray(x_np, dtype=target_dtype))
    assert y_low.dtype == jnp.dtype(target_dtype)
    np.testing.assert_allclose(
        np.asarray(y_low, dtype=np.float64),
        dense_ref @ x_np,
        rtol=tol,
        atol=tol,
    )


def test_lower_operator_sparse_identity_coefficient_narrowing_and_with_coefficients() -> (
    None
):
    n = 4
    rows = jnp.asarray([0, 0, 1, 2, 3], dtype=jnp.int32)
    cols = jnp.asarray([0, 1, 1, 2, 3], dtype=jnp.int32)
    relation = phx.sparse.EdgeRelation(cols, rows, source_size=n, target_size=n)
    space_f64 = la.ArraySpace((n,), dtype=jnp.float64)
    space_f32 = la.ArraySpace((n,), dtype=jnp.float32)
    vals_f64 = jnp.asarray([4.0, -0.5, 3.0, 2.0, 5.0], dtype=jnp.float64)

    op_f64 = phx.sparse.SparseCoordinateOperator(
        relation, vals_f64, source=space_f64, target=space_f64
    )
    same, same_kind = lower_operator_with_kind(op_f64, jnp.float64)
    assert same is op_f64
    assert same_kind == "identity"

    # A SparseCoordinateOperator whose spaces are already float32 but coefficients
    # are float64 must still narrow its coefficients rather than returning identity.
    mixed_op = phx.sparse.SparseCoordinateOperator(
        relation, vals_f64, source=space_f32, target=space_f32
    )
    narrowed, narrowed_kind = lower_operator_with_kind(mixed_op, jnp.float32)
    assert narrowed_kind == "native-lowered"
    assert isinstance(narrowed, phx.sparse.SparseCoordinateOperator)
    assert narrowed.coefficients.dtype == jnp.dtype(jnp.float32)

    # Lowering to float16 sets float32 accumulation, and with_coefficients preserves it.
    lowered_f16 = la.lower_operator(op_f64, jnp.float16)
    assert isinstance(lowered_f16, phx.sparse.SparseCoordinateOperator)
    assert lowered_f16.accumulation_dtype == np.dtype(np.float32)
    new_vals_f16 = jnp.asarray([5.0, -0.25, 4.0, 3.0, 6.0], dtype=jnp.float16)
    rebound = lowered_f16.with_coefficients(new_vals_f16)
    assert rebound.coefficients.dtype == jnp.dtype(jnp.float16)
    assert rebound.accumulation_dtype == np.dtype(np.float32)
    assert rebound.operator_id == lowered_f16.operator_id


def test_lower_operator_batched_sparse_linear_map_sub_float32_uses_cast_wrapper() -> None:
    n = 4
    rows = jnp.asarray([0, 0, 1, 2, 3], dtype=jnp.int32)
    cols = jnp.asarray([0, 1, 1, 2, 3], dtype=jnp.int32)
    relation = phx.sparse.EdgeRelation(cols, rows, source_size=n, target_size=n)

    unbatched_coeffs = jnp.asarray([4.0, -0.5, 3.0, 2.0, 5.0], dtype=jnp.float64)
    unbatched_map = phx.sparse.SparseLinearMap(relation, unbatched_coeffs)
    low_unbatched, unbatched_kind = lower_operator_with_kind(unbatched_map, jnp.float16)
    assert unbatched_kind == "native-lowered"
    assert isinstance(low_unbatched, phx.sparse.SparseCoordinateOperator)
    assert low_unbatched.accumulation_dtype == np.dtype(np.float32)

    batched_coeffs_np = np.asarray(
        [
            [4.0, -0.5, 3.0, 2.0, 5.0],
            [2.0, 0.25, 6.0, 1.5, 3.5],
        ],
        dtype=np.float64,
    )
    batched_map = phx.sparse.SparseLinearMap(
        relation, jnp.asarray(batched_coeffs_np, dtype=jnp.float64)
    )
    low_f32, kind_f32 = lower_operator_with_kind(batched_map, jnp.float32)
    assert kind_f32 == "native-lowered"
    assert isinstance(low_f32, phx.sparse.SparseLinearMap)
    assert low_f32.coefficients.dtype == jnp.dtype(jnp.float32)

    x_np = np.asarray(
        [[1.0, 2.0, -1.0, 0.5], [-0.5, 1.5, 2.0, -1.0]],
        dtype=np.float64,
    )
    y_ref = np.asarray(
        batched_map.mv(jnp.asarray(x_np, dtype=jnp.float64)), dtype=np.float64
    )
    for sub_dtype in (jnp.float16, jnp.bfloat16):
        low_sub, kind_sub = lower_operator_with_kind(batched_map, sub_dtype)
        assert kind_sub == "cast-wrapper", str(sub_dtype)
        assert isinstance(low_sub, la.CastLinearOperator), str(sub_dtype)
        y_sub = low_sub.mv(jnp.asarray(x_np, dtype=sub_dtype))
        assert y_sub.dtype == jnp.dtype(sub_dtype), str(sub_dtype)
        np.testing.assert_allclose(
            np.asarray(y_sub, dtype=np.float64),
            y_ref,
            rtol=2e-2,
            atol=2e-2,
            err_msg=str(sub_dtype),
        )


def test_lower_operator_native_structured_and_composite_operators() -> None:
    n = 5
    rng = np.random.default_rng(42)
    mat_a_np = rng.normal(size=(n, n)).astype(np.float64)
    mat_b_np = rng.normal(size=(n, n)).astype(np.float64)
    x_np = rng.normal(size=(n,)).astype(np.float64)
    x_f32 = jnp.asarray(x_np, dtype=jnp.float32)

    dense_a = la.DenseLinearOperator(jnp.asarray(mat_a_np, dtype=jnp.float64))
    dense_b = la.DenseLinearOperator(jnp.asarray(mat_b_np, dtype=jnp.float64))
    diag_op = la.DiagonalLinearOperator(jnp.linspace(1.0, 5.0, n, dtype=jnp.float64))
    tri_op = la.TridiagonalLinearOperator(
        jnp.full((n - 1,), -0.5, dtype=jnp.float64),
        jnp.full((n,), 3.0, dtype=jnp.float64),
        jnp.full((n - 1,), 0.25, dtype=jnp.float64),
    )
    bands = jnp.asarray(
        [
            [0.0, 0.2, 0.3, 0.4, 0.5],
            [2.0, 2.5, 3.0, 3.5, 4.0],
            [-0.1, -0.2, -0.3, -0.4, 0.0],
        ],
        dtype=jnp.float64,
    )
    banded_op = la.BandedLinearOperator(bands, lower_bandwidth=1, upper_bandwidth=1)
    two_sided_op = la.TwoSidedScaledLinearOperator(
        dense_a,
        jnp.linspace(0.5, 2.5, n, dtype=jnp.float64),
        jnp.linspace(2.0, 0.4, n, dtype=jnp.float64),
    )

    operators: dict[str, la.AbstractLinearOperator] = {
        "dense": dense_a,
        "diagonal": diag_op,
        "tridiagonal": tri_op,
        "banded": banded_op,
        "two_sided": two_sided_op,
        "sum": la.SumLinearOperator(dense_a, diag_op),
        "composed": la.ComposedLinearOperator(dense_a, dense_b),
        "scaled": la.ScaledLinearOperator(dense_a, jnp.asarray(2.5, dtype=jnp.float64)),
        "transpose": la.TransposeLinearOperator(dense_a),
        "adjoint": la.AdjointLinearOperator(dense_a),
    }

    for name, op in operators.items():
        lowered, kind = lower_operator_with_kind(op, jnp.float32)
        assert kind == "native-lowered", name
        assert type(lowered) is type(op), name
        y_ref = np.asarray(op.mv(jnp.asarray(x_np, dtype=jnp.float64)), dtype=np.float64)
        y_low = lowered.mv(x_f32)
        assert y_low.dtype == jnp.dtype(jnp.float32), name
        np.testing.assert_allclose(
            np.asarray(y_low, dtype=np.float64),
            y_ref,
            rtol=1e-5,
            atol=1e-5,
            err_msg=name,
        )

    # BlockLinearOperator lowers each block natively.
    block_space = la.BlockSpace((dense_a.source, tri_op.source), names=("a", "b"))
    block_op = la.BlockLinearOperator(
        ((dense_a, diag_op), (None, tri_op)),
        source=block_space,
        target=block_space,
    )
    lowered_block, block_kind = lower_operator_with_kind(block_op, jnp.float32)
    assert block_kind == "native-lowered"
    assert isinstance(lowered_block, la.BlockLinearOperator)
    x_block_f64 = (
        jnp.asarray(x_np, dtype=jnp.float64),
        jnp.asarray(x_np * 0.5, dtype=jnp.float64),
    )
    x_block_f32 = (x_f32, jnp.asarray(x_np * 0.5, dtype=jnp.float32))
    y_block_ref = block_op.mv(x_block_f64)
    y_block_low = lowered_block.mv(x_block_f32)
    for ref_part, low_part in zip(y_block_ref, y_block_low, strict=True):
        assert low_part.dtype == jnp.dtype(jnp.float32)
        np.testing.assert_allclose(
            np.asarray(low_part, dtype=np.float64),
            np.asarray(ref_part, dtype=np.float64),
            rtol=1e-5,
            atol=1e-5,
        )


def test_lower_operator_matrix_free_function_falls_back_to_cast_wrapper() -> None:
    n = 4
    rng = np.random.default_rng(7)
    mat_np = rng.normal(size=(n, n)).astype(np.float64)
    mat = jnp.asarray(mat_np, dtype=jnp.float64)
    space = la.ArraySpace((n,), dtype=jnp.float64)

    def matvec(v: jax.Array) -> jax.Array:
        return mat @ v

    func_op = la.FunctionLinearOperator(matvec, source=space, target=space)
    lowered, kind = lower_operator_with_kind(func_op, jnp.float32)
    assert kind == "cast-wrapper"
    assert isinstance(lowered, la.CastLinearOperator)
    assert lowered.capabilities.materialize is False
    assert lowered.capabilities.transpose is True
    assert lowered.capabilities.adjoint is True

    x_np = rng.normal(size=(n,)).astype(np.float64)
    x_f32 = jnp.asarray(x_np, dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(lowered.mv(x_f32), dtype=np.float64),
        mat_np @ x_np,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(lowered.transpose_mv(x_f32), dtype=np.float64),
        mat_np.T @ x_np,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(lowered.adjoint_mv(x_f32), dtype=np.float64),
        mat_np.T @ x_np,
        rtol=1e-5,
        atol=1e-5,
    )


def test_lower_operator_strict_narrowing_demotes_definiteness_and_distinguishes_operator_id() -> (
    None
):
    n = 4
    diag_vals = jnp.asarray([2.0, 3.0, 4.0, 5.0], dtype=jnp.float64)
    full_props = la.OperatorProperties(
        diagonal=True,
        triangular=True,
        self_adjoint=True,
        positive_definite=True,
        positive_semidefinite=True,
        rank=n,
        evidence={
            "diagonal": "construction",
            "triangular": "construction",
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
            "rank": "construction",
        },
    )
    dense_spd = la.DenseLinearOperator(jnp.diag(diag_vals), properties=full_props)
    lowered = la.lower_operator(dense_spd, jnp.float32)
    assert lowered.properties.self_adjoint is True
    assert lowered.properties.diagonal is True
    assert lowered.properties.triangular is True
    assert lowered.properties.positive_definite is False
    assert lowered.properties.positive_semidefinite is False
    assert lowered.properties.rank is None

    preserved = la.lower_operator(dense_spd, jnp.float32, preserve_definite=True)
    assert preserved.properties.positive_definite is True
    assert preserved.properties.positive_semidefinite is True
    assert preserved.properties.rank == n
    assert lowered.operator_id != preserved.operator_id

    # SparseCoordinateOperator and CastLinearOperator also assign distinct operator_ids.
    sparse_spd, _ = _ill_scaled_sparse_matrix(n, symmetric=True)
    sparse_demoted = la.lower_operator(sparse_spd, jnp.float32, preserve_definite=False)
    sparse_preserved = la.lower_operator(sparse_spd, jnp.float32, preserve_definite=True)
    assert sparse_demoted.operator_id != sparse_preserved.operator_id

    space = la.ArraySpace((n,), dtype=jnp.float64)
    func_spd = la.FunctionLinearOperator(
        lambda v: diag_vals * v,
        source=space,
        target=space,
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    cast_demoted = la.lower_operator(func_spd, jnp.float32, preserve_definite=False)
    cast_preserved = la.lower_operator(func_spd, jnp.float32, preserve_definite=True)
    assert cast_demoted.operator_id != cast_preserved.operator_id

    # Non-narrowing identity lowering preserves all properties unchanged.
    same = la.lower_operator(dense_spd, jnp.float64)
    assert same is dense_spd
    assert same.properties.positive_definite is True


def test_lower_operator_non_euclidean_pairing_drops_self_adjoint_on_strict_narrowing() -> (
    None
):
    # Under M = diag(1, 2, 4), A is M-self-adjoint iff M A = A^T M.
    weights = jnp.asarray([1.0, 2.0, 4.0], dtype=jnp.float64)
    space = la.ArraySpace(
        (3,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(weights),
    )
    mat_np = np.asarray(
        [
            [4.0, 0.2, 0.0],
            [0.1, 3.0, 0.4],
            [0.0, 0.2, 5.0],
        ],
        dtype=np.float64,
    )
    spd_props = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    dense_op = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float64),
        source=space,
        target=space,
        properties=spd_props,
    )
    lowered_dense = la.lower_operator(dense_op, jnp.float32, preserve_definite=True)
    assert lowered_dense.properties.self_adjoint is False
    assert lowered_dense.properties.positive_definite is False

    rows_idx, cols_idx = np.nonzero(mat_np)
    rel = phx.sparse.EdgeRelation(
        jnp.asarray(cols_idx, dtype=jnp.int32),
        jnp.asarray(rows_idx, dtype=jnp.int32),
        source_size=3,
        target_size=3,
    )
    sparse_op = phx.sparse.SparseCoordinateOperator(
        rel,
        jnp.asarray(mat_np[rows_idx, cols_idx], dtype=jnp.float64),
        source=space,
        target=space,
        properties=spd_props,
    )
    lowered_sparse = la.lower_operator(sparse_op, jnp.float32, preserve_definite=True)
    assert lowered_sparse.properties.self_adjoint is False
    assert lowered_sparse.properties.positive_definite is False

    # A DiagonalLinearOperator commutes with DiagonalPairing and retains self_adjoint.
    diag_op = la.DiagonalLinearOperator(
        jnp.asarray([4.0, 3.0, 5.0], dtype=jnp.float64),
        space=space,
        properties=la.OperatorProperties(
            diagonal=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "diagonal": "construction",
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    lowered_diag = la.lower_operator(diag_op, jnp.float32, preserve_definite=False)
    assert lowered_diag.properties.self_adjoint is True
    assert lowered_diag.properties.positive_definite is False


def test_lower_operator_nested_cast_wrapper_unwraps_without_restoring_dropped_definiteness() -> (
    None
):
    n = 3
    diag = jnp.asarray([2.0, 3.0, 4.0], dtype=jnp.float64)
    space = la.ArraySpace((n,), dtype=jnp.float64)
    spd_props = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        positive_semidefinite=True,
        rank=n,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
            "rank": "construction",
        },
    )
    func_op = la.FunctionLinearOperator(
        lambda v: diag * v,
        source=space,
        target=space,
        properties=spd_props,
    )

    cast_f32 = la.lower_operator(func_op, jnp.float32, preserve_definite=False)
    assert isinstance(cast_f32, la.CastLinearOperator)
    assert cast_f32.properties.positive_definite is False
    assert cast_f32.properties.rank is None

    # Re-lowering the cast wrapper with preserve_definite=True unwraps cleanly to the
    # original operator without fabricating previously dropped definiteness or rank.
    cast_f16, kind = lower_operator_with_kind(
        cast_f32, jnp.float16, preserve_definite=True
    )
    assert kind == "cast-wrapper"
    assert isinstance(cast_f16, la.CastLinearOperator)
    assert cast_f16.operator is func_op
    assert cast_f16.properties.positive_definite is False
    assert cast_f16.properties.positive_semidefinite is False
    assert cast_f16.properties.rank is None

    # When the intermediate cast wrapper kept definiteness, unwrapping preserves it.
    cast_f32_kept = la.lower_operator(func_op, jnp.float32, preserve_definite=True)
    cast_f16_kept = la.lower_operator(cast_f32_kept, jnp.float16, preserve_definite=True)
    assert isinstance(cast_f16_kept, la.CastLinearOperator)
    assert cast_f16_kept.operator is func_op
    assert cast_f16_kept.properties.positive_definite is True
    assert cast_f16_kept.properties.rank == n


# ---------------------------------------------------------------------------
# 6. Native O(nnz) sparse equilibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "symmetric"),
    [
        ("ruiz", False),
        ("symmetric-ruiz", True),
    ],
    ids=["ruiz", "symmetric-ruiz"],
)
def test_sparse_ruiz_equilibration_matches_dense_without_materialization(
    mode: la.EquilibrationMode,
    symmetric: bool,
) -> None:
    n = 16
    sparse_op, dense_np = _ill_scaled_sparse_matrix(n, symmetric=symmetric)
    sparse_policy = la.EquilibrationPolicy(
        mode,
        max_steps=20,
        tolerance=1e-10,
        diagnose_condition=False,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=1),
    )
    assert equilibration_requires_materialization(sparse_op, sparse_policy) is False
    assert equilibration_materialization_bytes(sparse_op, sparse_policy) == 0

    sparse_problem = la.LinearSystem(sparse_op)
    sparse_tf, cond_before, cond_after = build_transform(sparse_problem, sparse_policy)
    assert bool(jnp.isnan(cond_before))
    assert bool(jnp.isnan(cond_after))

    # Compare against dense Ruiz via Phydrax and against the independent NumPy oracle.
    dense_op = la.DenseLinearOperator(
        jnp.asarray(dense_np, dtype=jnp.float64),
        properties=sparse_op.properties,
    )
    dense_policy = la.EquilibrationPolicy(
        mode,
        max_steps=20,
        tolerance=1e-10,
        diagnose_condition=False,
    )
    dense_tf, _, _ = build_transform(la.LinearSystem(dense_op), dense_policy)
    ref_left, ref_right, ref_steps = _dense_ruiz_reference(
        dense_np,
        symmetric=symmetric,
        max_steps=20,
        tolerance=1e-10,
    )

    np.testing.assert_allclose(
        np.asarray(sparse_tf.left_scale),
        np.asarray(dense_tf.left_scale),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(sparse_tf.right_scale),
        np.asarray(dense_tf.right_scale),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(sparse_tf.left_scale),
        ref_left,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(sparse_tf.right_scale),
        ref_right,
        rtol=1e-12,
        atol=1e-12,
    )
    assert int(sparse_tf.steps) == int(dense_tf.steps) == ref_steps
    if symmetric:
        np.testing.assert_array_equal(
            np.asarray(sparse_tf.left_scale),
            np.asarray(sparse_tf.right_scale),
        )

    # Structure-preserving equilibration scales sparse coefficients in place.
    eq_prob = equilibrated_problem(sparse_problem, sparse_tf)
    assert isinstance(eq_prob.operator, phx.sparse.SparseCoordinateOperator)
    x_np = np.linspace(1.0, 2.0, n, dtype=np.float64)
    expected_y = (ref_left[:, None] * dense_np * ref_right[None, :]) @ x_np
    np.testing.assert_allclose(
        np.asarray(eq_prob.operator.mv(jnp.asarray(x_np, dtype=jnp.float64))),
        expected_y,
        rtol=1e-12,
        atol=1e-12,
    )


def test_equilibration_diagnose_condition_controls_materialization_and_diagnostics() -> (
    None
):
    n = 12
    sparse_op, dense_np = _ill_scaled_sparse_matrix(n, symmetric=True)
    problem = la.LinearSystem(sparse_op)
    rhs_np = np.linspace(1.0, 2.0, n, dtype=np.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    expected_x = np.linalg.solve(dense_np, rhs_np)

    # With diagnose_condition=False, a 1-entry materialization budget succeeds on the
    # 12x12 sparse operator and leaves condition diagnostics as NaN.
    policy_no_diag = la.EquilibrationPolicy(
        "symmetric-ruiz",
        max_steps=16,
        tolerance=1e-8,
        diagnose_condition=False,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=1),
    )
    _, cond_before_nan, cond_after_nan = build_transform(problem, policy_no_diag)
    assert bool(jnp.isnan(cond_before_nan))
    assert bool(jnp.isnan(cond_after_nan))

    no_diag_result = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.PCG(), failure=la.FailurePolicy("status")),
                equilibration=policy_no_diag,
            ),
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=16),
        ),
    )
    assert int(no_diag_result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert no_diag_result.refinement is not None
    assert bool(jnp.isnan(no_diag_result.refinement.condition_before))
    assert bool(jnp.isnan(no_diag_result.refinement.condition_after))
    assert bool(jnp.isfinite(no_diag_result.refinement.equilibration_row_spread))
    assert bool(jnp.isfinite(no_diag_result.refinement.equilibration_column_spread))
    np.testing.assert_allclose(
        np.asarray(no_diag_result.value), expected_x, rtol=1e-8, atol=1e-9
    )

    # With diagnose_condition=True, an insufficient materialization budget is refused.
    policy_diag_too_small = la.EquilibrationPolicy(
        "symmetric-ruiz",
        max_steps=16,
        tolerance=1e-8,
        diagnose_condition=True,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=1),
    )
    with pytest.raises(ValueError, match="exceeds max_entries"):
        build_transform(problem, policy_diag_too_small)

    # With sufficient materialization budget, condition numbers match NumPy cond.
    policy_diag = la.EquilibrationPolicy(
        "symmetric-ruiz",
        max_steps=16,
        tolerance=1e-8,
        diagnose_condition=True,
        materialization=la.MaterializationPolicy(max_entries=n * n),
    )
    tf, cond_before, cond_after = build_transform(problem, policy_diag)
    assert bool(jnp.isfinite(cond_before))
    assert bool(jnp.isfinite(cond_after))
    assert float(cond_after) < float(cond_before)

    expected_before = float(np.linalg.cond(dense_np))
    scaled_np = (
        np.asarray(tf.left_scale)[:, None]
        * dense_np
        * np.asarray(tf.right_scale)[None, :]
    )
    expected_after = float(np.linalg.cond(scaled_np))
    np.testing.assert_allclose(float(cond_before), expected_before, rtol=1e-10)
    np.testing.assert_allclose(float(cond_after), expected_after, rtol=1e-10)

    diag_result = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.PCG(), failure=la.FailurePolicy("status")),
                equilibration=policy_diag,
            ),
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=16),
        ),
    )
    assert int(diag_result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert diag_result.refinement is not None
    np.testing.assert_allclose(
        float(diag_result.refinement.condition_before), expected_before, rtol=1e-10
    )
    np.testing.assert_allclose(
        float(diag_result.refinement.condition_after), expected_after, rtol=1e-10
    )


@pytest.mark.parametrize(
    "mode", ("ruiz", "symmetric-ruiz"), ids=["ruiz", "symmetric-ruiz"]
)
def test_float16_ruiz_equilibration_with_diagnose_condition_under_strict_jax(
    mode: la.EquilibrationMode,
) -> None:
    mat_np = np.asarray(
        [
            [100.0, 0.5, 0.0],
            [0.5, 1.0, 0.25],
            [0.0, 0.25, 0.01],
        ],
        dtype=np.float16,
    )
    op = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float16),
        properties=la.OperatorProperties(
            self_adjoint=True,
            evidence={"self_adjoint": "construction"},
        ),
    )
    policy = la.EquilibrationPolicy(
        mode,
        max_steps=12,
        tolerance=1e-3,
        diagnose_condition=True,
    )
    tf, cond_before, cond_after = build_transform(la.LinearSystem(op), policy)

    assert tf.left_scale.dtype == jnp.dtype(jnp.float16)
    assert tf.right_scale.dtype == jnp.dtype(jnp.float16)
    assert cond_before.dtype == jnp.dtype(jnp.float16)
    assert cond_after.dtype == jnp.dtype(jnp.float16)
    assert bool(jnp.isfinite(cond_before))
    assert bool(jnp.isfinite(cond_after))
    assert float(cond_after) < float(cond_before)

    mat_f64 = mat_np.astype(np.float64)
    scaled_f64 = (
        np.asarray(tf.left_scale, dtype=np.float64)[:, None]
        * mat_f64
        * np.asarray(tf.right_scale, dtype=np.float64)[None, :]
    )
    np.testing.assert_allclose(
        float(cond_before), float(np.linalg.cond(mat_f64)), rtol=2e-2
    )
    np.testing.assert_allclose(
        float(cond_after), float(np.linalg.cond(scaled_f64)), rtol=2e-2
    )


def test_traced_jit_sparse_ruiz_coalesces_duplicate_cancelling_edges() -> None:
    n = 3
    rows = jnp.asarray([0, 0, 0, 1, 2], dtype=jnp.int32)
    cols = jnp.asarray([0, 1, 1, 1, 2], dtype=jnp.int32)
    # Duplicate (0, 1) entries [+100, -100] cancel to 0; coalesced matrix is diag(4, 9, 16).
    vals = jnp.asarray([4.0, 100.0, -100.0, 9.0, 16.0], dtype=jnp.float64)
    space = la.ArraySpace((n,), dtype=jnp.float64)
    policy = la.EquilibrationPolicy(
        "ruiz", max_steps=10, tolerance=1e-10, diagnose_condition=False
    )

    def run(
        r: jax.Array, c: jax.Array, v: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        rel = phx.sparse.EdgeRelation(c, r, source_size=n, target_size=n)
        op = phx.sparse.SparseCoordinateOperator(
            rel,
            v,
            source=space,
            target=space,
            operator_id="traced-ruiz-cancelling-duplicates",
        )
        tf, _, _ = build_transform(la.LinearSystem(op), policy)
        return tf.left_scale, tf.right_scale, tf.steps

    eager_left, eager_right, eager_steps = run(rows, cols, vals)
    jit_left, jit_right, jit_steps = jax.jit(run)(rows, cols, vals)
    expected_scale = np.asarray([0.5, 1.0 / 3.0, 0.25], dtype=np.float64)

    np.testing.assert_allclose(np.asarray(jit_left), np.asarray(eager_left), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(jit_right), np.asarray(eager_right), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(jit_left), expected_scale, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(jit_right), expected_scale, rtol=1e-13)
    assert int(jit_steps) == int(eager_steps) == 1


def test_equilibrated_problem_transforms_batched_left_nullspace_under_strict_jax() -> (
    None
):
    n = 4
    weights_np = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    space = la.ArraySpace(
        (n,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray(weights_np, dtype=jnp.float64)),
    )
    # Rank-2 matrix whose image lies in span{e_2, e_3}, so e_0 and e_1 span its M-left nullspace.
    mat_np = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, -2.0, 50.0, 0.0],
            [0.5, 3.0, 0.0, 0.02],
        ],
        dtype=np.float64,
    )
    op = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float64),
        source=space,
        target=space,
    )
    basis_np = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    left_null = la.LinearSubspace(
        space,
        jnp.asarray(basis_np, dtype=jnp.float64),
        dimension=jnp.asarray([1, 2], dtype=jnp.int32),
    )
    problem = la.LinearSystem(op, nullspace_policy=la.NullspacePolicy(left=left_null))
    tf, _, _ = build_transform(problem, la.EquilibrationPolicy("ruiz", max_steps=10))
    eq_prob = equilibrated_problem(problem, tf, preserve_structure=True)

    assert eq_prob.nullspace_policy is not None
    assert eq_prob.nullspace_policy.left is not None
    transformed_left = eq_prob.nullspace_policy.left
    assert transformed_left.batch_shape == (2,)
    assert transformed_left.basis.shape == (2, n, 2)
    assert transformed_left.basis.dtype == jnp.dtype(jnp.float64)

    # Verify <u_tilde, A_tilde y>_M == 0 for every active batched basis column.
    y = jnp.asarray([1.2, -0.7, 0.4, 2.5], dtype=jnp.float64)
    ay = eq_prob.operator.mv(y)
    for batch_idx, dim in enumerate((1, 2)):
        for col_idx in range(dim):
            u_tilde = transformed_left.basis[batch_idx, :, col_idx]
            inner_val = float(space.inner(u_tilde, ay))
            assert abs(inner_val) <= 1e-12


@pytest.mark.parametrize("bad_value", (np.nan, np.inf), ids=["nan", "inf"])
@pytest.mark.parametrize(
    ("mode", "storage_kind"),
    [
        ("ruiz", "dense"),
        ("ruiz", "sparse"),
        ("symmetric-ruiz", "dense"),
        ("symmetric-ruiz", "sparse"),
        ("symmetric-jacobi", "dense"),
        ("symmetric-jacobi", "sparse"),
    ],
    ids=[
        "ruiz-dense",
        "ruiz-sparse",
        "sym-ruiz-dense",
        "sym-ruiz-sparse",
        "sym-jacobi-dense",
        "sym-jacobi-sparse",
    ],
)
def test_equilibration_propagates_nonfinite_entries_as_nan_and_unconverged(
    bad_value: float,
    mode: la.EquilibrationMode,
    storage_kind: str,
) -> None:
    n = 3
    mat_np = np.asarray(
        [
            [bad_value, 0.5, 0.0],
            [0.5, 4.0, 0.25],
            [0.0, 0.25, 9.0],
        ],
        dtype=np.float64,
    )
    space = la.ArraySpace((n,), dtype=jnp.float64)
    if storage_kind == "dense":
        op: la.AbstractLinearOperator = la.DenseLinearOperator(
            jnp.asarray(mat_np, dtype=jnp.float64),
            source=space,
            target=space,
        )
    else:
        rows_idx = np.asarray([0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
        cols_idx = np.asarray([0, 1, 0, 1, 2, 1, 2], dtype=np.int32)
        rel = phx.sparse.EdgeRelation(
            jnp.asarray(cols_idx, dtype=jnp.int32),
            jnp.asarray(rows_idx, dtype=jnp.int32),
            source_size=n,
            target_size=n,
        )
        op = phx.sparse.SparseCoordinateOperator(
            rel,
            jnp.asarray(mat_np[rows_idx, cols_idx], dtype=jnp.float64),
            source=space,
            target=space,
        )

    tf, _, _ = build_transform(
        la.LinearSystem(op),
        la.EquilibrationPolicy(mode, max_steps=6, diagnose_condition=False),
    )
    assert bool(tf.converged) is False
    assert bool(jnp.isnan(tf.left_scale[0]))
    assert bool(jnp.isnan(tf.right_scale[0]))


@pytest.mark.parametrize(
    "mode",
    ("symmetric-ruiz", "symmetric-jacobi"),
    ids=["symmetric-ruiz", "symmetric-jacobi"],
)
def test_symmetric_equilibration_preserve_structure_rejects_complex_non_endomorphism_and_operator_pairing(
    mode: la.EquilibrationMode,
) -> None:
    # 1. Complex coordinate dtype is rejected.
    complex_op = la.DenseLinearOperator(jnp.eye(3, dtype=jnp.complex128))
    complex_prob = la.LinearSystem(complex_op)
    complex_tf = la.DiagonalSystemTransform(
        left_scale=jnp.ones((3,), dtype=jnp.complex128),
        right_scale=jnp.ones((3,), dtype=jnp.complex128),
        converged=True,
        steps=1,
        row_spread=jnp.asarray(1.0, dtype=jnp.float64),
        column_spread=jnp.asarray(1.0, dtype=jnp.float64),
        mode=mode,
        transform_id=f"tf-complex-{mode}",
    )
    with pytest.raises(ValueError, match="requires real coordinate dtypes"):
        build_transform(complex_prob, la.EquilibrationPolicy(mode))
    with pytest.raises(ValueError, match="requires real coordinate dtypes"):
        equilibrated_problem(complex_prob, complex_tf, preserve_structure=True)

    # 2. Non-endomorphism (incompatible source/target spaces) is rejected.
    non_endo_op = la.DenseLinearOperator(
        jnp.eye(4, dtype=jnp.float64),
        source=la.ArraySpace((4,), dtype=jnp.float64),
        target=la.ArraySpace((2, 2), dtype=jnp.float64),
    )
    non_endo_prob = la.LinearSystem(non_endo_op)
    non_endo_tf = la.DiagonalSystemTransform(
        left_scale=jnp.ones((4,), dtype=jnp.float64),
        right_scale=jnp.ones((4,), dtype=jnp.float64),
        converged=True,
        steps=1,
        row_spread=jnp.asarray(1.0, dtype=jnp.float64),
        column_spread=jnp.asarray(1.0, dtype=jnp.float64),
        mode=mode,
        transform_id=f"tf-non-endo-{mode}",
    )
    with pytest.raises(ValueError, match="endomorphism"):
        build_transform(non_endo_prob, la.EquilibrationPolicy(mode))
    with pytest.raises(ValueError, match="endomorphism"):
        equilibrated_problem(non_endo_prob, non_endo_tf, preserve_structure=True)

    # 3. Non-diagonal pairing (OperatorPairing) is rejected.
    spd = la.DenseLinearOperator(
        jnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=jnp.float64),
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    op_pairing = la.OperatorPairing(
        spd, prepared_inverse=la.prepare(la.LinearSystem(spd))
    )
    paired_space = la.ArraySpace((2,), dtype=jnp.float64, pairing=op_pairing)
    paired_op = la.DenseLinearOperator(
        jnp.eye(2, dtype=jnp.float64),
        source=paired_space,
        target=paired_space,
    )
    paired_prob = la.LinearSystem(paired_op)
    paired_tf = la.DiagonalSystemTransform(
        left_scale=jnp.ones((2,), dtype=jnp.float64),
        right_scale=jnp.ones((2,), dtype=jnp.float64),
        converged=True,
        steps=1,
        row_spread=jnp.asarray(1.0, dtype=jnp.float64),
        column_spread=jnp.asarray(1.0, dtype=jnp.float64),
        mode=mode,
        transform_id=f"tf-op-pairing-{mode}",
    )
    with pytest.raises(ValueError, match="diagonal-pairing endomorphism"):
        build_transform(paired_prob, la.EquilibrationPolicy(mode))
    with pytest.raises(ValueError, match="diagonal-pairing endomorphism"):
        equilibrated_problem(paired_prob, paired_tf, preserve_structure=True)


def test_equilibration_distinct_transform_and_operator_ids_across_hyperparameters() -> (
    None
):
    sparse_op, _ = _ill_scaled_sparse_matrix(6, symmetric=False)
    problem = la.LinearSystem(sparse_op)

    policies: dict[str, la.EquilibrationPolicy] = {
        "base": la.EquilibrationPolicy(
            "ruiz",
            max_steps=8,
            tolerance=1e-2,
            minimum_scale=1e-12,
            maximum_scale=1e12,
        ),
        "max_steps": la.EquilibrationPolicy(
            "ruiz",
            max_steps=12,
            tolerance=1e-2,
            minimum_scale=1e-12,
            maximum_scale=1e12,
        ),
        "tolerance": la.EquilibrationPolicy(
            "ruiz",
            max_steps=8,
            tolerance=1e-4,
            minimum_scale=1e-12,
            maximum_scale=1e12,
        ),
        "minimum_scale": la.EquilibrationPolicy(
            "ruiz",
            max_steps=8,
            tolerance=1e-2,
            minimum_scale=1e-8,
            maximum_scale=1e12,
        ),
        "maximum_scale": la.EquilibrationPolicy(
            "ruiz",
            max_steps=8,
            tolerance=1e-2,
            minimum_scale=1e-12,
            maximum_scale=1e8,
        ),
    }

    transforms = {
        name: build_transform(problem, policy)[0] for name, policy in policies.items()
    }
    transform_ids = {tf.transform_id for tf in transforms.values()}
    assert len(transform_ids) == len(policies)

    eq_operators = {
        name: equilibrated_problem(problem, tf, preserve_structure=True).operator
        for name, tf in transforms.items()
    }
    operator_ids = {op.operator_id for op in eq_operators.values()}
    assert len(operator_ids) == len(policies)

    # preserve_structure=True vs False produces distinct operator_id and problem_id.
    base_tf = transforms["base"]
    eq_preserved = equilibrated_problem(problem, base_tf, preserve_structure=True)
    eq_wrapped = equilibrated_problem(problem, base_tf, preserve_structure=False)
    assert isinstance(eq_preserved.operator, phx.sparse.SparseCoordinateOperator)
    assert isinstance(eq_wrapped.operator, la.TwoSidedScaledLinearOperator)
    assert eq_preserved.operator.operator_id != eq_wrapped.operator.operator_id
    assert eq_preserved.problem_id != eq_wrapped.problem_id


@pytest.mark.parametrize(
    "source", ["signed-host", "unsigned-host", "signed-jit", "unsigned-jit"]
)
def test_wide_binary_exponents_never_alias_to_small_shifts(source: str) -> None:
    positive = 2**32
    signed = source.startswith("signed")
    exponents = np.asarray(
        [positive, -positive if signed else positive],
        dtype=np.int64 if signed else np.uint64,
    )
    x = jnp.asarray([[1.0, -1.0], [0.0, -0.0], [np.inf, -np.inf]], dtype=jnp.float64)

    def restore(e: jax.Array) -> jax.Array:
        return power_of_two_unscale_columns(x, e, output_dtype=jnp.float64)

    result = np.asarray(
        jax.jit(restore)(jnp.asarray(exponents))
        if source.endswith("jit")
        else power_of_two_unscale_columns(x, exponents, output_dtype=jnp.float64)
    )
    expected = np.asarray(
        [[np.inf, -0.0 if signed else -np.inf], [0.0, -0.0], [np.inf, -np.inf]]
    )
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))
    restored = power_of_two_unscale_tree(
        jnp.asarray([1.0]), exponents[0], output_dtype=jnp.float64
    )
    assert bool(jnp.isposinf(restored[0]))
