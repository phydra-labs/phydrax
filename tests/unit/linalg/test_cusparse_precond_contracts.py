#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host contract, AD, batching, and GPU parity tests for cuSPARSE preconditioners."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._cuda_native import (
    cuda_component_status,
    cuda_native_resources,
    cuda_partition_key,
    CudaNativeComponent,
)
from phydrax.linalg._sparse_contract import SparseStorage
from phydrax.linalg._sparse_factorizations import (
    SparseFactorizationPolicy,
    SparseFactorizationStatus,
)
from phydrax.linalg._sparse_triangular import SparseTriangle, SparseTriangularStatus
from phydrax.linalg.backends import _cusparse_precond_ffi as ffi
from tools import build_cuda_wheels as cuda_build


def _dense_to_csr(
    matrix: np.ndarray,
    *,
    index_dtype: np.dtype = np.dtype(np.int32),
    sorted_indices: bool = True,
    canonical: bool = True,
) -> SparseStorage:
    rows, cols = np.nonzero(matrix)
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    values = matrix[rows, cols]
    counts = np.bincount(rows, minlength=matrix.shape[0])
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(index_dtype)
    indices = cols.astype(index_dtype)
    return SparseStorage(
        jnp.asarray(values),
        jnp.asarray(indices),
        jnp.asarray(indptr),
        shape=(matrix.shape[0], matrix.shape[1]),
        sorted_indices=sorted_indices,
        canonical=canonical,
    )


def _sample_spd_dense(dtype: np.dtype, n: int = 4) -> np.ndarray:
    diag = np.full(n, 4.0, dtype=np.float64)
    off = np.full(n - 1, -0.5, dtype=np.float64)
    base = np.diag(diag) + np.diag(off, k=-1) + np.diag(off, k=1)
    if np.issubdtype(dtype, np.complexfloating):
        imag = np.diag(np.full(n - 1, 0.25, dtype=np.float64), k=-1)
        base = base + 1j * (imag - imag.T)
    return base.astype(dtype)


def _sample_triangular_dense(
    dtype: np.dtype,
    triangle: SparseTriangle,
    unit_diagonal: bool,
) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        mat = np.array(
            [
                [3.0 + 0.5j, 0.0, 0.0, 0.0],
                [-0.4 + 0.2j, 2.5 - 0.3j, 0.0, 0.0],
                [0.2 - 0.1j, 0.5 + 0.4j, 4.0 + 0.1j, 0.0],
                [0.0, -0.3 + 0.1j, 0.25 - 0.2j, 3.5 + 0.25j],
            ],
            dtype=dtype,
        )
    else:
        mat = np.array(
            [
                [3.0, 0.0, 0.0, 0.0],
                [-0.4, 2.5, 0.0, 0.0],
                [0.2, 0.5, 4.0, 0.0],
                [0.0, -0.3, 0.25, 3.5],
            ],
            dtype=dtype,
        )
    if triangle == "upper":
        mat = mat.T.copy()
    if unit_diagonal:
        np.fill_diagonal(mat, 1.0)
    return mat


def _effective_triangular_dense(
    offsets: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    triangle: SparseTriangle,
    unit_diagonal: bool,
) -> np.ndarray:
    n = offsets.shape[0] - 1
    dense = np.zeros((n, n), dtype=values.dtype)
    for row in range(n):
        for pos in range(offsets[row], offsets[row + 1]):
            col = columns[pos]
            if triangle == "lower":
                keep = col < row if unit_diagonal else col <= row
            else:
                keep = col > row if unit_diagonal else col >= row
            if keep:
                dense[row, col] = values[pos]
    if unit_diagonal:
        np.fill_diagonal(dense, 1.0)
    return dense


def _install_host_triangular_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub CUDA loading and FFI execution on CPU using exact NumPy solves."""
    fake_component = CudaNativeComponent(
        name="cusparse_precond",
        path="/virtual/libphydrax_cuda_cusparse_precond.so",
        version="0.2.2",
        build_hash="a" * 64,
        major=13,
        preloaded=(),
    )
    monkeypatch.setattr(ffi, "load_cuda_component", lambda _name: fake_component)

    def fake_call(
        operation: str,
        dtype: np.dtype,
        results: tuple[jax.ShapeDtypeStruct, ...],
        operands: tuple[Array, ...],
        config: ffi.Config,
        /,
        *,
        effect: bool,
        batch: int | None = None,
        op_code: int | None = None,
    ) -> tuple[Array, ...]:
        del dtype, effect, batch
        _, _, mode_code, tri_code, unit_code = config
        triangle: SparseTriangle = "lower" if tri_code == 0 else "upper"
        unit_diagonal = unit_code == 1
        if operation == "analyze":
            return (
                jnp.asarray([7], dtype=jnp.int32),
                jnp.asarray([0], dtype=jnp.int32),
            )
        if operation == "factor":
            _, _, _, _, values = operands
            return (
                jnp.asarray([8], dtype=jnp.int32),
                values,
                jnp.asarray([0], dtype=jnp.int32),
                jnp.asarray([0], dtype=jnp.int32),
            )
        if operation == "solve":
            _, offsets, columns, _, values, rhs = operands
            assert mode_code == 2

            def host_solve(
                off_arr: np.ndarray,
                col_arr: np.ndarray,
                val_arr: np.ndarray,
                rhs_arr: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                mat = _effective_triangular_dense(
                    np.asarray(off_arr),
                    np.asarray(col_arr),
                    np.asarray(val_arr),
                    triangle,
                    unit_diagonal,
                )
                if op_code == 1:
                    mat = mat.T
                elif op_code == 2:
                    mat = mat.conj().T
                rhs_np = np.asarray(rhs_arr)
                flat_rhs = rhs_np.reshape((-1, mat.shape[0]))
                sol = np.linalg.solve(mat, flat_rhs.T).T.reshape(rhs_np.shape)
                return (
                    sol.astype(rhs_np.dtype),
                    np.asarray([0], dtype=np.int32),
                    np.asarray([0], dtype=np.int32),
                )

            out_sol, out_status, out_rebuilt = jax.pure_callback(
                host_solve,
                results,
                offsets,
                columns,
                values,
                rhs,
            )
            return (out_sol, out_status, out_rebuilt)
        raise AssertionError(f"Unexpected operation {operation!r}")

    monkeypatch.setattr(ffi, "_call", fake_call)


@pytest.mark.parametrize(
    "dtype",
    [
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    ],
)
@pytest.mark.parametrize("mode", ["ilu0", "ic0", "triangular"])
def test_admission_accepts_supported_dtypes_and_modes(
    dtype: np.dtype,
    mode: ffi.CusparsePrecondMode,
) -> None:
    storage = _dense_to_csr(_sample_spd_dense(dtype))
    assert ffi.cusparse_precond_admits(storage, mode=mode)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_admission_rejects_narrow_dtypes(dtype: jnp.dtype) -> None:
    mat = _sample_spd_dense(np.dtype(np.float32))
    storage = _dense_to_csr(mat)
    narrow = SparseStorage(
        storage.values.astype(dtype),
        storage.indices,
        storage.indptr,
        shape=storage.shape,
    )
    assert not ffi.cusparse_precond_admits(narrow, mode="ilu0")
    assert not ffi.cusparse_precond_admits(narrow, mode="triangular")


def test_admission_enforces_csr_storage_invariants() -> None:
    mat = _sample_spd_dense(np.dtype(np.float64))
    assert not ffi.cusparse_precond_admits(
        _dense_to_csr(mat, index_dtype=np.dtype(np.int64))
    )
    assert not ffi.cusparse_precond_admits(_dense_to_csr(mat, sorted_indices=False))
    assert not ffi.cusparse_precond_admits(_dense_to_csr(mat, canonical=False))
    rectangular = SparseStorage(
        jnp.ones((2,), dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([0, 1, 2], dtype=jnp.int32),
        shape=(2, 3),
    )
    assert not ffi.cusparse_precond_admits(rectangular)
    empty = SparseStorage(
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.int32),
        jnp.zeros((1,), dtype=jnp.int32),
        shape=(0, 0),
    )
    assert not ffi.cusparse_precond_admits(empty)


def test_admission_enforces_policy_constraints() -> None:
    storage = _dense_to_csr(_sample_spd_dense(np.dtype(np.float64)))
    assert ffi.cusparse_precond_admits(
        storage, policy=SparseFactorizationPolicy("lu", fill_level=0)
    )
    assert ffi.cusparse_precond_admits(
        storage, mode="ilu0", policy=SparseFactorizationPolicy("lu", fill_level=0)
    )
    assert ffi.cusparse_precond_admits(
        storage, mode="ic0", policy=SparseFactorizationPolicy("cholesky", fill_level=0)
    )
    # Kind/mode mismatch refused.
    assert not ffi.cusparse_precond_admits(
        storage, mode="ic0", policy=SparseFactorizationPolicy("lu", fill_level=0)
    )
    assert not ffi.cusparse_precond_admits(
        storage, mode="ilu0", policy=SparseFactorizationPolicy("cholesky", fill_level=0)
    )
    assert not ffi.cusparse_precond_admits(
        storage, mode="triangular", policy=SparseFactorizationPolicy("lu", fill_level=0)
    )
    # Non-ILU0/IC0 policy knobs refused.
    rejected_policies = (
        SparseFactorizationPolicy("lu", fill_level=None),
        SparseFactorizationPolicy("lu", fill_level=1),
        SparseFactorizationPolicy("lu", fill_level=0, drop_tolerance=1e-4),
        SparseFactorizationPolicy("lu", fill_level=0, maximum_fill_per_row=4),
        SparseFactorizationPolicy("lu", fill_level=0, allow_pivot_replacement=True),
        SparseFactorizationPolicy("lu", fill_level=0, pivot_tolerance=1e-8),
        SparseFactorizationPolicy("lu", fill_level=0, diagonal_shift=1e-3),
    )
    for policy in rejected_policies:
        assert not ffi.cusparse_precond_admits(storage, policy=policy)
    # Direct keyword checks without a policy object.
    assert not ffi.cusparse_precond_admits(storage, fill_level=1)
    assert not ffi.cusparse_precond_admits(storage, fill_level=None)
    assert not ffi.cusparse_precond_admits(storage, drop_tolerance=1e-6)
    assert not ffi.cusparse_precond_admits(storage, maximum_fill_per_row=8)
    assert not ffi.cusparse_precond_admits(storage, allow_pivot_replacement=True)
    assert not ffi.cusparse_precond_admits(storage, pivot_tolerance=1e-12)
    assert not ffi.cusparse_precond_admits(storage, diagonal_shift=1e-6)
    # Triangular mode admits nonzero pivot_tolerance.
    assert ffi.cusparse_precond_admits(storage, mode="triangular", pivot_tolerance=1e-12)


def test_admission_type_and_selector_errors() -> None:
    storage = _dense_to_csr(_sample_spd_dense(np.dtype(np.float64)))
    with pytest.raises(TypeError, match="SparseStorage"):
        ffi.cusparse_precond_admits(object())  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="SparseFactorizationPolicy"):
        ffi.cusparse_precond_admits(storage, policy="bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="mode"):
        ffi.cusparse_precond_admits(storage, mode="invalid")  # ty: ignore[invalid-argument-type]


def test_expand_structure_overflow_and_fingerprint_sensitivity() -> None:
    offsets = jax.ShapeDtypeStruct((2**30 + 1,), jnp.int32)
    columns = jax.ShapeDtypeStruct((1,), jnp.int32)
    with pytest.raises(ValueError, match="overflow int32"):
        jax.eval_shape(
            lambda off, col: ffi._expand_structure(off, col, 4),
            offsets,
            columns,
        )
    off = jnp.asarray([0, 2, 3], dtype=jnp.int32)
    col_a = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    col_b = jnp.asarray([0, 1, 0], dtype=jnp.int32)
    fp_a = ffi._structure_fingerprint(off, col_a)
    fp_b = ffi._structure_fingerprint(off, col_b)
    assert fp_a.dtype == jnp.dtype(jnp.uint32)
    assert fp_a.shape == (2,)
    assert not bool(jnp.array_equal(fp_a, fp_b))
    exp_off, exp_col, _ = ffi._expand_structure(off, col_a, 2)
    np.testing.assert_array_equal(np.asarray(exp_off), [0, 2, 3, 5, 6])
    np.testing.assert_array_equal(np.asarray(exp_col), [0, 1, 1, 2, 3, 3])


def test_analyze_validates_inputs_before_loading_cuda() -> None:
    off = jnp.asarray([0, 1], dtype=jnp.int32)
    col = jnp.asarray([0], dtype=jnp.int32)
    val = jnp.asarray([2.0], dtype=jnp.float64)
    with pytest.raises(ValueError, match="float32/float64/complex64/complex128"):
        ffi.analyze(val.astype(jnp.float16), off, col, partition=1, capacity=1)
    with pytest.raises(ValueError, match="partition"):
        ffi.analyze(val, off, col, partition=0, capacity=1)
    with pytest.raises(ValueError, match="capacity"):
        ffi.analyze(val, off, col, partition=1, capacity=0)
    with pytest.raises(ValueError, match="triangle='lower' and unit_diagonal=False"):
        ffi.analyze(val, off, col, partition=1, capacity=1, mode="ilu0", triangle="upper")
    with pytest.raises(ValueError, match="triangle='lower' and unit_diagonal=False"):
        ffi.analyze(
            val, off, col, partition=1, capacity=1, mode="ic0", unit_diagonal=True
        )


@pytest.mark.parametrize(
    "dtype",
    [np.dtype(np.float64), np.dtype(np.complex128)],
)
@pytest.mark.parametrize("triangle", ["lower", "upper"])
@pytest.mark.parametrize("unit_diagonal", [False, True])
@pytest.mark.parametrize("op", ["non_transpose", "transpose", "conjugate_transpose"])
def test_triangular_implicit_ad_and_vmap_via_host_stub(
    monkeypatch: pytest.MonkeyPatch,
    dtype: np.dtype,
    triangle: SparseTriangle,
    unit_diagonal: bool,
    op: ffi.CusparseSolveOp,
) -> None:
    _install_host_triangular_stub(monkeypatch)
    mat = _sample_triangular_dense(dtype, triangle, unit_diagonal)
    storage = _dense_to_csr(mat)
    if np.issubdtype(dtype, np.complexfloating):
        rhs = jnp.asarray([1.0 - 0.5j, -0.3 + 0.8j, 0.7 + 0.2j, -1.1 + 0.4j], dtype=dtype)
        weights = jnp.asarray(
            [0.5 + 0.2j, -0.3 + 0.7j, 0.9 - 0.4j, 0.2 + 0.6j], dtype=dtype
        )
    else:
        rhs = jnp.asarray([1.0, -0.3, 0.7, -1.1], dtype=dtype)
        weights = jnp.asarray([0.5, -0.3, 0.9, 0.2], dtype=dtype)

    def run_solve(values: Array, b: Array) -> tuple[Array, Array, Array]:
        tok = ffi.analyze(
            values,
            storage.indptr,
            storage.indices,
            partition=11,
            capacity=4,
            mode="triangular",
            triangle=triangle,
            unit_diagonal=unit_diagonal,
        )
        fac = ffi.factorize(tok, values)
        return ffi.solve(fac, b, op=op)

    solution, status, rebuilt = run_solve(storage.values, rhs)
    assert int(status[0]) == SparseTriangularStatus.SUCCESS.value
    assert int(rebuilt[0]) == 0
    op_mat = (
        mat if op == "non_transpose" else (mat.T if op == "transpose" else mat.conj().T)
    )
    expected = np.linalg.solve(op_mat, np.asarray(rhs))
    np.testing.assert_allclose(np.asarray(solution), expected, rtol=1e-11, atol=1e-11)

    # Compare JAX reverse-mode gradient (via lax.custom_linear_solve) against
    # finite differences for real scalar loss Re(<weights, x>).
    def loss(values: Array, b: Array) -> Array:
        sol, _, _ = run_solve(values, b)
        return jnp.real(jnp.vdot(weights, sol))

    grad_v, grad_b = jax.grad(loss, argnums=(0, 1))(storage.values, rhs)
    eps = 1e-6
    rng = np.random.default_rng(42)
    dv_raw = rng.standard_normal(storage.values.shape)
    db_raw = rng.standard_normal(rhs.shape)
    if np.issubdtype(dtype, np.complexfloating):
        dv_raw = dv_raw + 1j * rng.standard_normal(storage.values.shape)
        db_raw = db_raw + 1j * rng.standard_normal(rhs.shape)
    dv = jnp.asarray(dv_raw, dtype=dtype)
    db = jnp.asarray(db_raw, dtype=dtype)
    # Forward-mode JVP must match reverse-mode inner product and finite difference.
    _, jvp_val = jax.jvp(loss, (storage.values, rhs), (dv, db))
    fd_val = (
        loss(storage.values + eps * dv, rhs + eps * db)
        - loss(storage.values - eps * dv, rhs - eps * db)
    ) / (2.0 * eps)
    # In JAX, grad(L) for real-valued L(z) satisfies dL = Re(sum(g * dz)).
    vjp_val = jnp.real(jnp.sum(grad_v * dv) + jnp.sum(grad_b * db))
    np.testing.assert_allclose(float(jvp_val), float(fd_val), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(vjp_val), float(fd_val), rtol=1e-5, atol=1e-5)


def test_zero_pivot_and_nonfinite_never_report_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_host_triangular_stub(monkeypatch)
    mat = _sample_triangular_dense(np.dtype(np.float64), "lower", False)
    mat[2, 2] = 0.0
    storage = _dense_to_csr(mat)
    # Explicitly include the zero diagonal entry in CSR so pattern has a diagonal.
    diag_mat = mat.copy()
    diag_mat[2, 2] = 1.0
    template = _dense_to_csr(diag_mat)
    zero_vals = template.values.at[5].set(0.0)
    tok = ffi.analyze(
        zero_vals,
        template.indptr,
        template.indices,
        partition=13,
        capacity=2,
        mode="triangular",
        triangle="lower",
        unit_diagonal=False,
    )
    fac = ffi.factorize(tok, zero_vals)
    assert int(fac.status[0]) == SparseTriangularStatus.ZERO_PIVOT.value
    _, solve_status, _ = ffi.solve(fac, jnp.ones((4,), dtype=jnp.float64))
    assert int(solve_status[0]) == SparseTriangularStatus.ZERO_PIVOT.value

    # Missing structural diagonal also reports ZERO_PIVOT (never SUCCESS).
    tok_missing = ffi.analyze(
        storage.values,
        storage.indptr,
        storage.indices,
        partition=13,
        capacity=2,
        mode="triangular",
        triangle="lower",
        unit_diagonal=False,
    )
    fac_missing = ffi.factorize(tok_missing, storage.values)
    assert int(fac_missing.status[0]) == SparseTriangularStatus.ZERO_PIVOT.value

    # Non-finite input overrides zero-pivot and reports NONFINITE.
    nan_vals = zero_vals.at[0].set(jnp.nan)
    fac_nan = ffi.factorize(tok, nan_vals)
    assert int(fac_nan.status[0]) == SparseTriangularStatus.NONFINITE.value
    _, nan_solve_status, _ = ffi.solve(fac_nan, jnp.ones((4,), dtype=jnp.float64))
    assert int(nan_solve_status[0]) == SparseTriangularStatus.NONFINITE.value

    # Non-finite RHS reports NONFINITE even on a healthy factor.
    healthy = ffi.factorize(tok, template.values)
    assert int(healthy.status[0]) == SparseTriangularStatus.SUCCESS.value
    _, rhs_nan_status, _ = ffi.solve(
        healthy, jnp.asarray([1.0, jnp.inf, 0.0, 1.0], dtype=jnp.float64)
    )
    assert int(rhs_nan_status[0]) == SparseTriangularStatus.NONFINITE.value


def test_vmap_batching_via_host_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_host_triangular_stub(monkeypatch)
    mat_a = _sample_triangular_dense(np.dtype(np.float64), "lower", False)
    mat_b = mat_a * 2.0
    storage_a = _dense_to_csr(mat_a)
    storage_b = _dense_to_csr(mat_b)
    batched_vals = jnp.stack((storage_a.values, storage_b.values), axis=0)
    batched_rhs = jnp.asarray(
        [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]], dtype=jnp.float64
    )

    def single(values: Array, rhs: Array) -> tuple[Array, Array, Array]:
        tok = ffi.analyze(
            values,
            storage_a.indptr,
            storage_a.indices,
            partition=19,
            capacity=4,
            mode="triangular",
            triangle="lower",
            unit_diagonal=False,
        )
        fac = ffi.factorize(tok, values)
        return ffi.solve(fac, rhs)

    solutions, statuses, _ = jax.vmap(single)(batched_vals, batched_rhs)
    assert np.all(np.asarray(statuses) == SparseTriangularStatus.SUCCESS.value)
    np.testing.assert_allclose(
        np.asarray(solutions[0]),
        np.linalg.solve(mat_a, np.asarray(batched_rhs[0])),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(solutions[1]),
        np.linalg.solve(mat_b, np.asarray(batched_rhs[1])),
        rtol=1e-12,
    )


def test_cuda_wheel_build_config_registers_cusparse_precond() -> None:
    assert "cusparse_precond" in cuda_build.OPTIONAL_COMPONENTS
    assert "cusparse_precond" in cuda_build.HOST_ONLY_COMPONENTS
    exports = cuda_build.expected_windows_exports("cusparse_precond")
    expected_handlers = {
        f"phydrax_cusparse_precond_{op}_{dt}"
        for op in ("analyze", "factor", "solve")
        for dt in ("f32", "f64", "c64", "c128")
    } | {"phydrax_cusparse_precond_release"}
    assert expected_handlers.issubset(exports)


def test_empty_unit_triangular_identity_and_eager_release_host_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_host_triangular_stub(monkeypatch)
    # Empty unit-diagonal lower triangular matrix represents the identity.
    indptr = jnp.zeros((5,), dtype=jnp.int32)
    indices = jnp.zeros((0,), dtype=jnp.int32)
    values = jnp.zeros((0,), dtype=jnp.float64)
    rhs = jnp.asarray([1.0, -2.0, 3.0, -4.0], dtype=jnp.float64)
    tok = ffi.analyze(
        values,
        indptr,
        indices,
        partition=23,
        capacity=2,
        mode="triangular",
        triangle="lower",
        unit_diagonal=True,
    )
    fac = ffi.factorize(tok, values)
    assert int(fac.status[0]) == SparseTriangularStatus.SUCCESS.value
    sol, status, _ = ffi.solve(fac, rhs)
    assert int(status[0]) == SparseTriangularStatus.SUCCESS.value
    np.testing.assert_allclose(np.asarray(sol), np.asarray(rhs), rtol=1e-12)

    released_calls: list[tuple[str, int, tuple[int, ...]]] = []

    def fake_release(name: str, partition: int, ids: Array) -> int:
        released_calls.append((name, partition, tuple(int(x) for x in np.asarray(ids))))
        return 1

    monkeypatch.setattr(ffi, "release_cuda_entries", fake_release)
    assert ffi.release(fac) is True
    assert released_calls == [("cusparse_precond", 23, (8,))]


def _require_cusparse_precond() -> None:
    available, reason, _, _ = cuda_component_status("cusparse_precond")
    if not available:
        pytest.skip(reason)


@pytest.mark.cuda_native
@pytest.mark.parametrize(
    "dtype",
    [
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    ],
)
@pytest.mark.parametrize("mode", ["ilu0", "ic0"])
def test_gpu_ilu0_and_ic0_parity_and_lifecycle(
    dtype: np.dtype,
    mode: Literal["ilu0", "ic0"],
) -> None:
    _require_cusparse_precond()
    mat = _sample_spd_dense(dtype, n=6)
    storage = _dense_to_csr(mat)
    rhs = jnp.ones((6,), dtype=dtype)
    partition = cuda_partition_key(f"cusparse-precond-gpu-{mode}-{dtype.name}")
    tok = ffi.analyze(
        storage.values,
        storage.indptr,
        storage.indices,
        partition=partition,
        capacity=4,
        mode=mode,
    )
    try:
        fac = ffi.factorize(tok, storage.values)
        assert int(fac.status[0]) == SparseFactorizationStatus.SUCCESS.value
        # For a tridiagonal SPD/HPD matrix, ILU(0) and IC(0) are exact!
        sol, status, rebuilt = ffi.solve(fac, rhs)
        assert int(status[0]) == SparseFactorizationStatus.SUCCESS.value
        assert int(rebuilt[0]) == 0
        expected = np.linalg.solve(mat, np.asarray(rhs))
        tol = 1e-5 if dtype in (np.dtype(np.float32), np.dtype(np.complex64)) else 1e-11
        np.testing.assert_allclose(np.asarray(sol), expected, rtol=tol, atol=tol)
    finally:
        ffi.release_partition(partition)


@pytest.mark.cuda_native
@pytest.mark.parametrize(
    "dtype",
    [
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    ],
)
@pytest.mark.parametrize("triangle", ["lower", "upper"])
@pytest.mark.parametrize("unit_diagonal", [False, True])
@pytest.mark.parametrize("op", ["non_transpose", "transpose", "conjugate_transpose"])
def test_gpu_triangular_spsv_parity(
    dtype: np.dtype,
    triangle: SparseTriangle,
    unit_diagonal: bool,
    op: ffi.CusparseSolveOp,
) -> None:
    _require_cusparse_precond()
    mat = _sample_triangular_dense(dtype, triangle, unit_diagonal)
    storage = _dense_to_csr(mat)
    rhs = jnp.asarray([1.0, -2.0, 0.5, 3.0], dtype=dtype)
    partition = cuda_partition_key(
        f"cusparse-precond-tri-{dtype.name}-{triangle}-{unit_diagonal}-{op}"
    )
    tok = ffi.analyze(
        storage.values,
        storage.indptr,
        storage.indices,
        partition=partition,
        capacity=4,
        mode="triangular",
        triangle=triangle,
        unit_diagonal=unit_diagonal,
    )
    try:
        fac = ffi.factorize(tok, storage.values)
        sol, status, _ = ffi.solve(fac, rhs, op=op)
        assert int(status[0]) == SparseTriangularStatus.SUCCESS.value
        op_mat = (
            mat
            if op == "non_transpose"
            else (mat.T if op == "transpose" else mat.conj().T)
        )
        expected = np.linalg.solve(op_mat, np.asarray(rhs))
        tol = 1e-5 if dtype in (np.dtype(np.float32), np.dtype(np.complex64)) else 1e-11
        np.testing.assert_allclose(np.asarray(sol), expected, rtol=tol, atol=tol)
    finally:
        ffi.release_partition(partition)


@pytest.mark.cuda_native
def test_gpu_lru_eviction_transparent_rebuild_and_zero_pivots() -> None:
    _require_cusparse_precond()
    partition = cuda_partition_key("cusparse-precond-lru-eviction")
    mat_a = _sample_spd_dense(np.dtype(np.float64), n=4)
    mat_b = _sample_spd_dense(np.dtype(np.float64), n=5)
    stor_a = _dense_to_csr(mat_a)
    stor_b = _dense_to_csr(mat_b)
    try:
        tok_a = ffi.factorize(
            ffi.analyze(
                stor_a.values,
                stor_a.indptr,
                stor_a.indices,
                partition=partition,
                capacity=1,
                mode="ilu0",
            ),
            stor_a.values,
        )
        # Capacity 1 evicts tok_a when tok_b is inserted.
        _ = ffi.factorize(
            ffi.analyze(
                stor_b.values,
                stor_b.indptr,
                stor_b.indices,
                partition=partition,
                capacity=1,
                mode="ilu0",
            ),
            stor_b.values,
        )
        rhs_a = jnp.ones((4,), dtype=jnp.float64)
        sol_a, status_a, rebuilt_a = ffi.solve(tok_a, rhs_a)
        assert int(status_a[0]) == SparseFactorizationStatus.SUCCESS.value
        assert int(rebuilt_a[0]) == 1
        np.testing.assert_allclose(
            np.asarray(sol_a), np.linalg.solve(mat_a, np.asarray(rhs_a)), rtol=1e-11
        )
        partitions = [
            item
            for item in cuda_native_resources().partitions
            if item.component == "cusparse_precond" and item.partition == partition
        ]
        assert partitions and partitions[0].rebuilds >= 1

        # Indefinite matrix triggers IC0 NONPOSITIVE_PIVOT (never SUCCESS).
        indef = mat_a.copy()
        indef[1, 1] = -4.0
        stor_indef = _dense_to_csr(indef)
        fac_indef = ffi.factorize(
            ffi.analyze(
                stor_indef.values,
                stor_indef.indptr,
                stor_indef.indices,
                partition=partition,
                capacity=2,
                mode="ic0",
            ),
            stor_indef.values,
        )
        assert (
            int(fac_indef.status[0]) == SparseFactorizationStatus.NONPOSITIVE_PIVOT.value
        )
    finally:
        ffi.release_partition(partition)
