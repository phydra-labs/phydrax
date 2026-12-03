#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import typing

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
import scipy.linalg
from jax import Array

import phydrax.linalg as la
from phydrax._model import (
    artifact_value,
    artifact_value_id,
    model_from_structure_recipe,
    model_structure_recipe,
)
from phydrax._model._archive_registry import _register_model_archive_types
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator
from tests._support.differentiation import (
    assert_coordinate_transpose_duality,
    assert_hilbert_adjoint_duality,
)


pytestmark = [pytest.mark.filterwarnings("error")]


_MATERIALIZATION = la.MaterializationPolicy(max_entries=10_000, max_bytes=1_000_000)


def _symmetric_spd_matrix(size: int = 5) -> npt.NDArray[np.float64]:
    diag = np.linspace(0.6, 3.2, size, dtype=np.float64)
    off = np.full((size - 1,), -0.35, dtype=np.float64)
    return np.asarray(
        np.diag(diag) + np.diag(off, 1) + np.diag(off, -1), dtype=np.float64
    )


def _self_adjoint_operator(
    matrix: npt.NDArray[np.float64],
    *,
    operator_id: str = "spd-dense",
) -> la.DenseLinearOperator:
    return la.DenseLinearOperator(
        jnp.asarray(matrix, dtype=jnp.float64),
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
        operator_id=operator_id,
    )


def _eigendecomposition_spectral(
    matrix: npt.NDArray[np.float64],
    operator: la.AbstractLinearOperator,
) -> la.TransformDiagonalRepresentation:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    analysis = jnp.asarray(eigenvectors.T, dtype=jnp.float64)
    synthesis = jnp.asarray(eigenvectors, dtype=jnp.float64)
    return la.TransformDiagonalRepresentation(
        operator,
        jnp.asarray(eigenvalues, dtype=jnp.float64),
        analysis,
        synthesis,
    )


def _triangle_complex(*, complex_values: bool = False) -> la.HilbertComplex:
    dtype = jnp.complex128 if complex_values else jnp.float64
    weights = ((2.0, 3.0, 5.0), (7.0, 11.0, 13.0), (17.0,))
    sizes = (3, 3, 1)
    spaces = tuple(
        la.ArraySpace(
            (size,),
            dtype=dtype,
            pairing=la.DiagonalPairing(jnp.asarray(weights[k], dtype=jnp.float64)),
            space_id=f"spectral-triangle:{complex_values}:{k}",
        )
        for k, size in enumerate(sizes)
    )
    d0 = jnp.asarray([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]], dtype=dtype)
    if complex_values:
        d0 = d0 * jnp.asarray(1.0 + 0.5j, dtype=jnp.complex128)
    d1 = jnp.asarray([[1.0, 1.0, -1.0]], dtype=dtype)
    operators: list[la.AbstractLinearOperator] = []
    for k, mat in enumerate((d0, d1)):
        rows, cols = np.nonzero(np.asarray(mat))
        relation = EdgeRelation(
            jnp.asarray(cols, dtype=jnp.int32),
            jnp.asarray(rows, dtype=jnp.int32),
            source_size=spaces[k].size,
            target_size=spaces[k + 1].size,
        )
        operators.append(
            SparseCoordinateOperator(
                relation,
                mat[rows, cols],
                source=spaces[k],
                target=spaces[k + 1],
                operator_id=f"spectral-triangle:d:{complex_values}:{k}",
            )
        )
    return la.HilbertComplex(
        spaces,
        operators,
        complex_id=f"spectral-triangle:{complex_values}",
    )


def _dense_chebyshev_reference(
    matrix: np.ndarray,
    vector: np.ndarray,
    coefficients: np.ndarray,
    spectral_bounds: tuple[float, float],
) -> np.ndarray:
    low, high = spectral_bounds
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    rescaled = (2.0 * eigenvalues - (low + high)) / (high - low)
    response = np.polynomial.chebyshev.chebval(rescaled, coefficients)
    return eigenvectors @ (response * (eigenvectors.T @ vector))


def _dense_rational_reference(
    matrix: np.ndarray,
    vector: np.ndarray,
    function: la.PartialFractionRationalFunction,
) -> np.ndarray:
    poles = np.asarray(function.poles)
    residues = np.asarray(function.residues)
    poly = np.asarray(function.polynomial_coefficients)
    dtype = np.result_type(matrix.dtype, vector.dtype, poles.dtype)
    total = np.zeros(vector.shape, dtype=dtype)
    power = vector.astype(dtype)
    for index, coeff in enumerate(poly):
        if index > 0:
            power = matrix @ power
        total = total + coeff * power
    identity = np.eye(matrix.shape[0], dtype=dtype)
    for pole, residue in zip(poles, residues, strict=True):
        total = total + residue * np.linalg.solve(pole * identity - matrix, vector)
    return total


@pytest.mark.strict_jax
@pytest.mark.parametrize("degree", [0, 1, 5, 16], ids=["K0", "K1", "K5", "K16"])
def test_chebyshev_filter_action_matches_eigendecomposition(degree: int) -> None:
    matrix = _symmetric_spd_matrix(6)
    operator = _self_adjoint_operator(matrix)
    rng = np.random.default_rng(100 + degree)
    coeffs = rng.normal(size=(degree + 1,)).astype(np.float64)
    vector = rng.normal(size=(6,)).astype(np.float64)
    bounds = (0.0, 4.5)

    actual = la.chebyshev_filter_action(
        operator,
        jnp.asarray(vector, dtype=jnp.float64),
        jnp.asarray(coeffs, dtype=jnp.float64),
        spectral_bounds=bounds,
    )
    expected = _dense_chebyshev_reference(matrix, vector, coeffs, bounds)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.strict_jax
def test_chebyshev_filter_action_boundary_eigenvalues_and_nonzero_lower_bound() -> None:
    low, high = 1.5, 5.5
    eigenvalues = np.asarray([low, 2.75, 4.1, high], dtype=np.float64)
    q, _ = np.linalg.qr(
        np.asarray(
            [
                [1.0, 2.0, -1.0, 0.5],
                [0.5, -1.0, 2.0, 1.5],
                [-1.5, 0.25, 1.0, -2.0],
                [2.0, 1.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )
    matrix = q @ np.diag(eigenvalues) @ q.T
    operator = _self_adjoint_operator(matrix, operator_id="cheb-bounds")
    coeffs = np.asarray([0.4, -0.7, 0.3, 0.15, -0.25, 0.1], dtype=np.float64)
    vector = np.asarray([1.2, -0.8, 0.5, 2.1], dtype=np.float64)

    actual = la.chebyshev_filter_action(
        operator,
        jnp.asarray(vector, dtype=jnp.float64),
        jnp.asarray(coeffs, dtype=jnp.float64),
        spectral_bounds=(low, high),
    )
    expected = _dense_chebyshev_reference(matrix, vector, coeffs, (low, high))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # Pure boundary eigenvectors satisfy T_k(-1) = (-1)^k and T_k(1) = 1.
    v_low = q[:, 0]
    v_high = q[:, -1]
    signs = (-1.0) ** np.arange(coeffs.size, dtype=np.float64)
    np.testing.assert_allclose(
        la.chebyshev_filter_action(
            operator,
            jnp.asarray(v_low, dtype=jnp.float64),
            jnp.asarray(coeffs, dtype=jnp.float64),
            spectral_bounds=(low, high),
        ),
        np.sum(coeffs * signs) * v_low,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        la.chebyshev_filter_action(
            operator,
            jnp.asarray(v_high, dtype=jnp.float64),
            jnp.asarray(coeffs, dtype=jnp.float64),
            spectral_bounds=(low, high),
        ),
        np.sum(coeffs) * v_high,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.strict_jax
def test_chebyshev_filter_action_supports_pytree_space_and_gradients() -> None:
    matrix_np = _symmetric_spd_matrix(4)
    matrix = jnp.asarray(matrix_np, dtype=jnp.float64)
    vector = jnp.asarray([0.7, -1.3, 0.4, 1.1], dtype=jnp.float64)
    coeffs = jnp.asarray([0.5, -0.3, 0.2, 0.15, -0.1], dtype=jnp.float64)
    weights = jnp.asarray([1.1, -0.4, 0.9, -0.6], dtype=jnp.float64)
    bounds = (0.2, 4.2)

    def cheb_loss(mat: Array, vec: Array, c: Array) -> Array:
        op = la.DenseLinearOperator(mat, operator_id="cheb-grad")
        out = la.chebyshev_filter_action(op, vec, c, spectral_bounds=bounds)
        return jnp.sum(weights * out)

    def dense_loss(mat: Array, vec: Array, c: Array) -> Array:
        scale_a = 2.0 / (bounds[1] - bounds[0])
        shift_b = (bounds[0] + bounds[1]) / (bounds[1] - bounds[0])
        a_tilde = scale_a * mat - shift_b * jnp.eye(4, dtype=jnp.float64)
        t0 = vec
        t1 = a_tilde @ vec
        t2 = 2.0 * (a_tilde @ t1) - t0
        t3 = 2.0 * (a_tilde @ t2) - t1
        t4 = 2.0 * (a_tilde @ t3) - t2
        out = c[0] * t0 + c[1] * t1 + c[2] * t2 + c[3] * t3 + c[4] * t4
        return jnp.sum(weights * out)

    actual_grads = jax.jit(jax.grad(cheb_loss, argnums=(0, 1, 2)))(matrix, vector, coeffs)
    expected_grads = jax.grad(dense_loss, argnums=(0, 1, 2))(matrix, vector, coeffs)
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
        np.testing.assert_allclose(actual_g, expected_g, rtol=1e-11, atol=1e-11)

    # PyTreeSpace action matches flattened dense action without flattening inside recurrence.
    tree_space = la.PyTreeSpace(
        {
            "left": jnp.zeros((2,), dtype=jnp.float64),
            "right": jnp.zeros((2,), dtype=jnp.float64),
        }
    )

    def tree_mv(value: dict[str, Array]) -> dict[str, Array]:
        flat = jnp.concatenate((value["left"], value["right"]))
        applied = matrix @ flat
        return {"left": applied[:2], "right": applied[2:]}

    tree_op = la.FunctionLinearOperator(tree_mv, source=tree_space, target=tree_space)
    tree_vec = {"left": vector[:2], "right": vector[2:]}
    tree_out = la.chebyshev_filter_action(
        tree_op, tree_vec, coeffs, spectral_bounds=bounds
    )
    expected = _dense_chebyshev_reference(
        matrix_np, np.asarray(vector), np.asarray(coeffs), bounds
    )
    np.testing.assert_allclose(
        jnp.concatenate((tree_out["left"], tree_out["right"])),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.strict_jax
def test_monomial_filter_action_matches_dense_powers_and_gradients() -> None:
    matrix_np = np.asarray(
        [
            [0.8, 0.3, -0.2],
            [-0.1, 1.1, 0.4],
            [0.2, -0.3, 0.6],
        ],
        dtype=np.float64,
    )
    matrix = jnp.asarray(matrix_np, dtype=jnp.float64)
    vector_np = np.asarray([1.0, -0.5, 0.75], dtype=np.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)
    coeffs_np = np.asarray([0.5, -0.4, 0.3, -0.2, 0.1], dtype=np.float64)
    coeffs = jnp.asarray(coeffs_np, dtype=jnp.float64)

    operator = la.DenseLinearOperator(matrix, operator_id="monomial-dense")
    actual = la.monomial_filter_action(operator, vector, coeffs)
    expected = np.zeros_like(vector_np)
    power = vector_np.copy()
    for index, c in enumerate(coeffs_np):
        if index > 0:
            power = matrix_np @ power
        expected = expected + c * power
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # K = 0 returns c_0 * v directly.
    np.testing.assert_allclose(
        la.monomial_filter_action(
            operator, vector, jnp.asarray([2.5], dtype=jnp.float64)
        ),
        2.5 * vector_np,
        rtol=1e-13,
        atol=1e-13,
    )

    # Differentiability w.r.t. matrix, vector, and coefficients.
    probe = jnp.asarray([0.3, -0.7, 1.2], dtype=jnp.float64)

    def mono_loss(mat: Array, vec: Array, c: Array) -> Array:
        op = la.DenseLinearOperator(mat, operator_id="mono-grad")
        return jnp.sum(probe * la.monomial_filter_action(op, vec, c))

    def dense_loss(mat: Array, vec: Array, c: Array) -> Array:
        p1 = mat @ vec
        p2 = mat @ p1
        p3 = mat @ p2
        p4 = mat @ p3
        out = c[0] * vec + c[1] * p1 + c[2] * p2 + c[3] * p3 + c[4] * p4
        return jnp.sum(probe * out)

    actual_grads = jax.jit(jax.grad(mono_loss, argnums=(0, 1, 2)))(matrix, vector, coeffs)
    expected_grads = jax.grad(dense_loss, argnums=(0, 1, 2))(matrix, vector, coeffs)
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
        np.testing.assert_allclose(actual_g, expected_g, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_heat_filter_action_matches_dense_across_krylov_taylor_and_modal() -> None:
    matrix = _symmetric_spd_matrix(5)
    operator = _self_adjoint_operator(matrix, operator_id="heat-spd")
    spectral = _eigendecomposition_spectral(matrix, operator)
    vector_np = np.asarray([1.0, -0.5, 0.25, 1.5, -0.75], dtype=np.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)
    scales_np = np.asarray([0.0, 0.35, 1.2], dtype=np.float64)
    weights_np = np.asarray([0.5, -1.25, 0.8], dtype=np.float64)
    scales = jnp.asarray(scales_np, dtype=jnp.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)

    expected = sum(
        w * (scipy.linalg.expm(-t * matrix) @ vector_np)
        for t, w in zip(scales_np, weights_np, strict=True)
    )

    krylov_value, krylov_results = la.heat_filter_action(
        operator,
        vector,
        scales,
        weights,
        policy=la.MatrixFunctionPolicy(error_tolerance=1e-12),
    )
    np.testing.assert_allclose(krylov_value, expected, rtol=1e-11, atol=1e-11)
    assert len(krylov_results) == 3
    assert all(bool(result.successful) for result in krylov_results)
    assert int(krylov_results[0].diagnostics.action_matvec_count) == 0

    taylor_policy = la.TaylorExponentialPolicy(error_tolerance=1e-12)
    taylor_value, taylor_results = la.heat_filter_action(
        operator,
        vector,
        scales,
        weights,
        policy=taylor_policy,
    )
    np.testing.assert_allclose(taylor_value, expected, rtol=1e-11, atol=1e-11)
    assert len(taylor_results) == 3
    assert all(bool(result.successful) for result in taylor_results)
    # Taylor delegates uniformly (no concrete zero-scale special case) so eager and JIT match.
    assert (
        taylor_results[0].provenance.prepared_id
        == taylor_results[1].provenance.prepared_id
    )
    jitted_taylor_value, jitted_taylor_results = jax.jit(
        lambda s: la.heat_filter_action(
            operator, vector, s, weights, policy=taylor_policy
        )
    )(scales)
    np.testing.assert_allclose(jitted_taylor_value, taylor_value, rtol=1e-13, atol=1e-13)
    assert int(taylor_results[0].diagnostics.action_matvec_count) == int(
        jitted_taylor_results[0].diagnostics.action_matvec_count
    )
    assert int(taylor_results[0].diagnostics.selected_degree) == int(
        jitted_taylor_results[0].diagnostics.selected_degree
    )
    assert int(taylor_results[0].diagnostics.scaling_count) == int(
        jitted_taylor_results[0].diagnostics.scaling_count
    )

    modal_value, modal_results = la.heat_filter_action(
        operator,
        vector,
        scales,
        weights,
        spectral=spectral,
    )
    np.testing.assert_allclose(modal_value, expected, rtol=1e-12, atol=1e-12)
    assert len(modal_results) == 1
    assert bool(modal_results[0].successful)
    assert modal_results[0].provenance.method == "spectral"
    assert int(modal_results[0].diagnostics.action_matvec_count) == 0
    assert bool(modal_results[0].diagnostics.error_bound_certified)


@pytest.mark.strict_jax
def test_heat_filter_action_refuses_negative_scales_eager_and_traced() -> None:
    matrix = _symmetric_spd_matrix(4)
    operator = _self_adjoint_operator(matrix, operator_id="heat-neg")
    spectral = _eigendecomposition_spectral(matrix, operator)
    vector = jnp.asarray([1.0, -1.0, 0.5, 0.25], dtype=jnp.float64)
    bad_scales_host = np.asarray([0.2, -0.1], dtype=np.float64)
    bad_scales = jnp.asarray(bad_scales_host, dtype=jnp.float64)
    weights = jnp.asarray([1.0, 0.5], dtype=jnp.float64)

    # Host-array scales and concrete SpectralFilterOperator construction raise ValueError.
    with pytest.raises(ValueError, match="non-negative"):
        la.heat_filter_action(operator, vector, bad_scales_host, weights)

    with pytest.raises(ValueError, match="non-negative"):
        la.heat_filter_action(
            operator, vector, bad_scales_host, weights, spectral=spectral
        )

    with pytest.raises(ValueError, match="non-negative"):
        la.SpectralFilterOperator(
            operator, "heat", scales=bad_scales, coefficients=weights
        )

    # Device arrays use eqx.error_if both eagerly and under jit (no hidden bool host sync).
    with pytest.raises(RuntimeError, match="non-negative"):
        la.heat_filter_action(operator, vector, bad_scales, weights)

    with pytest.raises(RuntimeError, match="non-negative"):
        la.heat_filter_action(operator, vector, bad_scales, weights, spectral=spectral)

    jitted_modal = jax.jit(
        lambda s: la.heat_filter_action(operator, vector, s, weights, spectral=spectral)[
            0
        ]
    )
    with pytest.raises(RuntimeError, match="non-negative"):
        jitted_modal(bad_scales).block_until_ready()

    jitted_general = jax.jit(
        lambda s: la.heat_filter_action(operator, vector, s, weights)[0]
    )
    with pytest.raises(RuntimeError, match="non-negative"):
        jitted_general(bad_scales).block_until_ready()


def test_rational_filter_action_negative_real_and_complex_conjugate_poles() -> None:
    matrix = _symmetric_spd_matrix(5)
    operator = _self_adjoint_operator(matrix, operator_id="rat-spd")
    vector_np = np.asarray([0.8, -1.2, 0.5, 1.4, -0.3], dtype=np.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)
    policy = la.RationalFunctionPolicy(shifted=la.ShiftedSolvePolicy(max_dimension=5))

    real_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-0.5, -2.0, -5.0], dtype=jnp.float64),
        jnp.asarray([1.2, -0.7, 0.4], dtype=jnp.float64),
        polynomial_coefficients=jnp.asarray([0.3], dtype=jnp.float64),
    )
    real_res = la.rational_filter_action(operator, vector, real_fn, policy=policy)
    real_expected = _dense_rational_reference(matrix, vector_np, real_fn)
    assert int(real_res.status) == int(la.RationalFunctionStatus.SUCCESS)
    assert bool(real_res.successful)
    assert float(real_res.diagnostics.residual_indicator) < 1e-11
    np.testing.assert_allclose(real_res.value, real_expected, rtol=1e-11, atol=1e-11)

    # Complex-conjugate pole pairs produce a real-valued response.
    conj_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.0 + 1.5j, -1.0 - 1.5j], dtype=jnp.complex128),
        jnp.asarray([0.6 + 0.4j, 0.6 - 0.4j], dtype=jnp.complex128),
        polynomial_coefficients=jnp.asarray([0.25 + 0.0j], dtype=jnp.complex128),
    )
    conj_res = la.rational_filter_action(operator, vector, conj_fn, policy=policy)
    conj_expected = _dense_rational_reference(matrix, vector_np, conj_fn)
    assert int(conj_res.status) == int(la.RationalFunctionStatus.SUCCESS)
    assert bool(conj_res.successful)
    assert float(conj_res.diagnostics.residual_indicator) < 1e-11
    np.testing.assert_allclose(conj_res.value, conj_expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(jnp.imag(conj_res.value), 0.0, atol=1e-12)

    # Prepared rational reuse works both for matching vector and refreshed vector.
    prepared = la.prepare_rational_function_action(operator, vector, real_fn, policy)
    reused = la.rational_filter_action(operator, vector, real_fn, prepared=prepared)
    assert reused.provenance.prepared_id == prepared.prepared_id
    assert int(reused.provenance.numeric_version) == 0
    np.testing.assert_allclose(reused.value, real_expected, rtol=1e-11, atol=1e-11)

    vector2_np = np.asarray([-0.3, 0.9, -1.1, 0.2, 0.6], dtype=np.float64)
    refreshed = la.rational_filter_action(
        operator,
        jnp.asarray(vector2_np, dtype=jnp.float64),
        real_fn,
        prepared=prepared,
    )
    assert int(refreshed.provenance.numeric_version) == 1
    np.testing.assert_allclose(
        refreshed.value,
        _dense_rational_reference(matrix, vector2_np, real_fn),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.strict_jax
def test_modal_filter_action_callable_and_array_response() -> None:
    matrix = _symmetric_spd_matrix(5)
    operator = _self_adjoint_operator(matrix, operator_id="modal-spd")
    spectral = _eigendecomposition_spectral(matrix, operator)
    vector_np = np.asarray([1.5, -0.4, 0.9, -1.1, 0.2], dtype=np.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)

    def low_pass(lam: Array) -> Array:
        return jnp.reciprocal(jnp.asarray(1.0, dtype=lam.dtype) + lam * lam)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    expected = eigenvectors @ (
        (1.0 / (1.0 + eigenvalues**2)) * (eigenvectors.T @ vector_np)
    )

    from_callable = la.modal_filter_action(spectral, vector, low_pass)
    from_array = la.modal_filter_action(spectral, vector, low_pass(spectral.modal_values))
    np.testing.assert_allclose(from_callable, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(from_array, expected, rtol=1e-12, atol=1e-12)

    # Complex modal multipliers work on real eigenbasis transforms too.
    complex_mult = jnp.asarray(
        np.exp(-0.5 * eigenvalues) + 0.25j * eigenvalues,
        dtype=jnp.complex128,
    )
    complex_out = la.modal_filter_action(spectral, vector, complex_mult)
    complex_expected = eigenvectors @ (
        np.asarray(complex_mult) * (eigenvectors.T @ vector_np)
    )
    np.testing.assert_allclose(complex_out, complex_expected, rtol=1e-12, atol=1e-12)

    with pytest.raises(TypeError, match="TransformDiagonalRepresentation"):
        la.modal_filter_action(operator, vector, low_pass)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="shape"):
        la.modal_filter_action(spectral, vector, jnp.ones((3,), dtype=jnp.float64))


@pytest.mark.strict_jax
def test_spectral_filter_operator_self_adjoint_real_parity_and_materialize() -> None:
    matrix = _symmetric_spd_matrix(4)
    operator = _self_adjoint_operator(matrix, operator_id="op-real-sa")
    spectral = _eigendecomposition_spectral(matrix, operator)
    x = jnp.asarray([1.0, -0.6, 0.4, 1.3], dtype=jnp.float64)
    y = jnp.asarray([-0.5, 1.2, 0.8, -0.9], dtype=jnp.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    cheb_coeffs = jnp.asarray([0.6, -0.3, 0.2, 0.1], dtype=jnp.float64)
    cheb_bounds = (0.0, 4.5)
    mono_coeffs = jnp.asarray([0.4, -0.25, 0.1], dtype=jnp.float64)
    heat_scales = jnp.asarray([0.0, 0.4], dtype=jnp.float64)
    heat_weights = jnp.asarray([0.3, 0.7], dtype=jnp.float64)
    modal_fn = lambda lam: jnp.exp(-0.3 * lam)

    cases = [
        (
            "chebyshev",
            la.SpectralFilterOperator(
                operator,
                "chebyshev",
                coefficients=cheb_coeffs,
                spectral_bounds=cheb_bounds,
            ),
            eigenvectors
            @ np.diag(
                np.polynomial.chebyshev.chebval(
                    (2.0 * eigenvalues - sum(cheb_bounds))
                    / (cheb_bounds[1] - cheb_bounds[0]),
                    np.asarray(cheb_coeffs),
                )
            )
            @ eigenvectors.T,
        ),
        (
            "monomial",
            la.SpectralFilterOperator(operator, "monomial", coefficients=mono_coeffs),
            0.4 * np.eye(4) - 0.25 * matrix + 0.1 * (matrix @ matrix),
        ),
        (
            "heat-krylov",
            la.SpectralFilterOperator(
                operator,
                "heat",
                scales=heat_scales,
                coefficients=heat_weights,
                matrix_policy=la.MatrixFunctionPolicy(error_tolerance=1e-12),
            ),
            0.3 * np.eye(4) + 0.7 * scipy.linalg.expm(-0.4 * matrix),
        ),
        (
            "heat-modal",
            la.SpectralFilterOperator(
                operator,
                "heat",
                scales=heat_scales,
                coefficients=heat_weights,
                spectral=spectral,
            ),
            0.3 * np.eye(4) + 0.7 * scipy.linalg.expm(-0.4 * matrix),
        ),
        (
            "modal",
            la.SpectralFilterOperator(
                operator,
                "modal",
                spectral=spectral,
                coefficients=modal_fn,
            ),
            scipy.linalg.expm(-0.3 * matrix),
        ),
    ]

    for label, filt, expected_matrix in cases:
        assert filt.properties.certifies("self_adjoint"), label
        assert filt.properties.evidence_for("self_adjoint") == "transformed", label
        mv_x = filt.mv(x)
        adj_x = filt.adjoint_mv(x)
        np.testing.assert_allclose(mv_x, adj_x, rtol=1e-12, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(
            mv_x,
            expected_matrix @ np.asarray(x),
            rtol=1e-11,
            atol=1e-11,
            err_msg=label,
        )
        np.testing.assert_allclose(
            la.materialize(filt, _MATERIALIZATION),
            expected_matrix,
            rtol=1e-11,
            atol=1e-11,
            err_msg=label,
        )
        assert_hilbert_adjoint_duality(filt, x, y, rtol=1e-11, atol=1e-11)
        assert_coordinate_transpose_duality(filt, x, y, rtol=1e-11, atol=1e-11)

    # Materialization respects MaterializationPolicy limits.
    tiny_policy = la.MaterializationPolicy(max_entries=4, max_bytes=32)
    with pytest.raises(la.LinearCapabilityError, match="entries"):
        la.materialize(cases[0][1], tiny_policy)


@pytest.mark.strict_jax
def test_spectral_filter_operator_complex_adjoint_and_transpose_duality() -> None:
    # Non-Hermitian complex matrix with distinct eigenvalues.
    base_matrix = np.asarray(
        [
            [2.0 + 0.3j, 0.5 - 0.2j, -0.1 + 0.4j],
            [0.2 + 0.6j, 3.0 - 0.1j, 0.4 + 0.1j],
            [-0.3 - 0.2j, 0.1 - 0.5j, 1.5 + 0.2j],
        ],
        dtype=np.complex128,
    )
    eigvals, eigvecs = np.linalg.eig(base_matrix)
    operator = la.DenseLinearOperator(
        jnp.asarray(base_matrix, dtype=jnp.complex128),
        operator_id="complex-nonhermitian",
    )
    spectral = la.TransformDiagonalRepresentation(
        operator,
        jnp.asarray(eigvals, dtype=jnp.complex128),
        jnp.asarray(np.linalg.inv(eigvecs), dtype=jnp.complex128),
        jnp.asarray(eigvecs, dtype=jnp.complex128),
    )
    x = jnp.asarray([1.0 - 0.5j, -0.3 + 1.2j, 0.8 + 0.4j], dtype=jnp.complex128)
    y = jnp.asarray([-0.4 + 0.9j, 1.1 + 0.2j, -0.7 - 0.6j], dtype=jnp.complex128)

    filters = [
        (
            "chebyshev-complex",
            la.SpectralFilterOperator(
                operator,
                "chebyshev",
                coefficients=jnp.asarray(
                    [0.5 + 0.3j, -0.2 + 0.4j, 0.1 - 0.25j], dtype=jnp.complex128
                ),
                spectral_bounds=(0.0, 5.0),
            ),
        ),
        (
            "monomial-complex",
            la.SpectralFilterOperator(
                operator,
                "monomial",
                coefficients=jnp.asarray(
                    [0.3 - 0.4j, 0.2 + 0.1j, -0.05 + 0.08j], dtype=jnp.complex128
                ),
            ),
        ),
        (
            "heat-complex-modal",
            la.SpectralFilterOperator(
                operator,
                "heat",
                scales=jnp.asarray([0.1, 0.4], dtype=jnp.float64),
                coefficients=jnp.asarray([0.6 + 0.1j, -0.2 + 0.5j], dtype=jnp.complex128),
                spectral=spectral,
            ),
        ),
        (
            "modal-complex",
            la.SpectralFilterOperator(
                operator,
                "modal",
                spectral=spectral,
                coefficients=jnp.asarray(
                    [0.8 + 0.3j, -0.5 + 0.7j, 1.2 - 0.4j], dtype=jnp.complex128
                ),
            ),
        ),
    ]

    for label, filt in filters:
        assert not filt.properties.certifies("self_adjoint"), label
        mat = la.materialize(filt, _MATERIALIZATION)
        np.testing.assert_allclose(
            filt.mv(x), mat @ x, rtol=1e-11, atol=1e-11, err_msg=label
        )
        np.testing.assert_allclose(
            filt.transpose_mv(y), mat.T @ y, rtol=1e-11, atol=1e-11, err_msg=label
        )
        np.testing.assert_allclose(
            filt.adjoint_mv(y),
            jnp.conj(mat.T) @ y,
            rtol=1e-11,
            atol=1e-11,
            err_msg=label,
        )
        assert_hilbert_adjoint_duality(filt, x, y, rtol=1e-11, atol=1e-11)
        assert_coordinate_transpose_duality(filt, x, y, rtol=1e-11, atol=1e-11)


def test_spectral_filter_operator_rational_real_and_complex_duality() -> None:
    real_matrix = _symmetric_spd_matrix(4)
    real_op = _self_adjoint_operator(real_matrix, operator_id="op-rat-real-sa")
    real_x = jnp.asarray([1.0, -0.6, 0.4, 1.3], dtype=jnp.float64)
    real_y = jnp.asarray([-0.5, 1.2, 0.8, -0.9], dtype=jnp.float64)
    real_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.0, -3.0], dtype=jnp.float64),
        jnp.asarray([0.8, -0.2], dtype=jnp.float64),
        polynomial_coefficients=jnp.asarray([0.5], dtype=jnp.float64),
    )
    real_filt = la.SpectralFilterOperator(
        real_op,
        "rational",
        rational_function=real_fn,
        rational_policy=la.RationalFunctionPolicy(
            shifted=la.ShiftedSolvePolicy(max_dimension=4)
        ),
    )
    real_expected = (
        0.5 * np.eye(4)
        + 0.8 * np.linalg.inv(-1.0 * np.eye(4) - real_matrix)
        - 0.2 * np.linalg.inv(-3.0 * np.eye(4) - real_matrix)
    )
    assert real_filt.properties.certifies("self_adjoint")
    assert real_filt.properties.evidence_for("self_adjoint") == "transformed"
    np.testing.assert_allclose(
        real_filt.mv(real_x), real_filt.adjoint_mv(real_x), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        la.materialize(real_filt, _MATERIALIZATION),
        real_expected,
        rtol=1e-11,
        atol=1e-11,
    )
    assert_hilbert_adjoint_duality(real_filt, real_x, real_y, rtol=1e-11, atol=1e-11)
    assert_coordinate_transpose_duality(real_filt, real_x, real_y, rtol=1e-11, atol=1e-11)

    complex_matrix = np.asarray(
        [
            [2.0 + 0.3j, 0.5 - 0.2j, -0.1 + 0.4j],
            [0.2 + 0.6j, 3.0 - 0.1j, 0.4 + 0.1j],
            [-0.3 - 0.2j, 0.1 - 0.5j, 1.5 + 0.2j],
        ],
        dtype=np.complex128,
    )
    complex_op = la.DenseLinearOperator(
        jnp.asarray(complex_matrix, dtype=jnp.complex128),
        operator_id="op-rat-complex",
    )
    complex_x = jnp.asarray([1.0 - 0.5j, -0.3 + 1.2j, 0.8 + 0.4j], dtype=jnp.complex128)
    complex_y = jnp.asarray([-0.4 + 0.9j, 1.1 + 0.2j, -0.7 - 0.6j], dtype=jnp.complex128)
    complex_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.5 + 1.0j, -3.0 - 0.5j], dtype=jnp.complex128),
        jnp.asarray([0.9 - 0.3j, -0.4 + 0.6j], dtype=jnp.complex128),
        polynomial_coefficients=jnp.asarray([0.2 + 0.1j], dtype=jnp.complex128),
    )
    complex_filt = la.SpectralFilterOperator(
        complex_op,
        "rational",
        rational_function=complex_fn,
        rational_policy=la.RationalFunctionPolicy(
            shifted=la.ShiftedSolvePolicy(max_dimension=3)
        ),
    )
    assert not complex_filt.properties.certifies("self_adjoint")
    mat = la.materialize(complex_filt, _MATERIALIZATION)
    np.testing.assert_allclose(
        complex_filt.mv(complex_x), mat @ complex_x, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        complex_filt.transpose_mv(complex_y), mat.T @ complex_y, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        complex_filt.adjoint_mv(complex_y),
        jnp.conj(mat.T) @ complex_y,
        rtol=1e-11,
        atol=1e-11,
    )
    assert_hilbert_adjoint_duality(
        complex_filt, complex_x, complex_y, rtol=1e-11, atol=1e-11
    )
    assert_coordinate_transpose_duality(
        complex_filt, complex_x, complex_y, rtol=1e-11, atol=1e-11
    )

    # Complex non-Hermitian Krylov (Arnoldi) heat filter duality and materialization.
    heat_complex_krylov = la.SpectralFilterOperator(
        complex_op,
        "heat",
        scales=jnp.asarray([0.0, 0.3], dtype=jnp.float64),
        coefficients=jnp.asarray([0.4 + 0.2j, 0.7 - 0.3j], dtype=jnp.complex128),
        matrix_policy=la.MatrixFunctionPolicy(error_tolerance=1e-12),
    )
    assert not heat_complex_krylov.properties.certifies("self_adjoint")
    heat_mat = la.materialize(heat_complex_krylov, _MATERIALIZATION)
    np.testing.assert_allclose(
        heat_complex_krylov.mv(complex_x),
        heat_mat @ complex_x,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        heat_complex_krylov.transpose_mv(complex_y),
        heat_mat.T @ complex_y,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        heat_complex_krylov.adjoint_mv(complex_y),
        jnp.conj(heat_mat.T) @ complex_y,
        rtol=1e-11,
        atol=1e-11,
    )
    assert_hilbert_adjoint_duality(
        heat_complex_krylov, complex_x, complex_y, rtol=1e-11, atol=1e-11
    )
    assert_coordinate_transpose_duality(
        heat_complex_krylov, complex_x, complex_y, rtol=1e-11, atol=1e-11
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
def test_spectral_filter_operator_composes_with_dense_and_hilbert_complex(
    complex_values: bool,
) -> None:
    hilbert_complex = _triangle_complex(complex_values=complex_values)
    laplacian = la.hodge_laplacian(hilbert_complex, 1)
    lap_mat = np.asarray(la.materialize(laplacian, _MATERIALIZATION))
    max_eig = float(np.max(np.abs(np.linalg.eigvals(lap_mat)))) + 1.0
    dtype = jnp.complex128 if complex_values else jnp.float64
    coeffs = (
        jnp.asarray([0.5 + 0.2j, -0.3 + 0.1j, 0.15 - 0.05j], dtype=jnp.complex128)
        if complex_values
        else jnp.asarray([0.5, -0.3, 0.15], dtype=jnp.float64)
    )
    filt = la.SpectralFilterOperator(
        laplacian,
        "chebyshev",
        coefficients=coeffs,
        spectral_bounds=(0.0, max_eig),
    )
    x = jnp.asarray([1.0, -2.0, 0.5], dtype=dtype)
    y = jnp.asarray([-0.5, 0.75, 1.5], dtype=dtype)
    if complex_values:
        x = x + jnp.asarray([0.2j, -0.4j, 0.6j], dtype=jnp.complex128)
        y = y + jnp.asarray([-0.3j, 0.5j, -0.2j], dtype=jnp.complex128)

    assert filt.properties.certifies("self_adjoint") is (not complex_values)
    assert_hilbert_adjoint_duality(filt, x, y, rtol=1e-11, atol=1e-11)
    assert_coordinate_transpose_duality(filt, x, y, rtol=1e-11, atol=1e-11)

    # Filter commutes with its base operator under operator composition.
    left_comp = filt @ laplacian
    right_comp = laplacian @ filt
    np.testing.assert_allclose(left_comp.mv(x), right_comp.mv(x), rtol=1e-11, atol=1e-11)

    # Composition with an independent DenseLinearOperator on the same Hilbert space.
    dense_mat = jnp.asarray(
        [[1.2, -0.3, 0.1], [0.4, 0.9, -0.2], [-0.1, 0.5, 1.4]],
        dtype=dtype,
    )
    dense_op = la.DenseLinearOperator(
        dense_mat,
        source=laplacian.source,
        target=laplacian.target,
        operator_id=f"dense-compose:{complex_values}",
    )
    composed = dense_op @ filt
    np.testing.assert_allclose(
        composed.mv(x),
        dense_op.mv(filt.mv(x)),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        la.materialize(composed, _MATERIALIZATION),
        dense_mat @ la.materialize(filt, _MATERIALIZATION),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.strict_jax
def test_spectral_filter_refusals_and_artifact_registration() -> None:
    matrix = _symmetric_spd_matrix(3)
    operator = _self_adjoint_operator(matrix, operator_id="refusal-op")
    spectral = _eigendecomposition_spectral(matrix, operator)
    rect_op = la.DenseLinearOperator(
        jnp.ones((2, 3), dtype=jnp.float64),
        operator_id="rect-op",
    )

    with pytest.raises(ValueError, match="kind"):
        la.SpectralFilterOperator(
            operator,
            "unknown",  # ty: ignore[invalid-argument-type]
            coefficients=jnp.ones((2,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError, match="endomorphism"):
        la.SpectralFilterOperator(
            rect_op,
            "chebyshev",
            coefficients=jnp.ones((2,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError, match="high > low"):
        la.chebyshev_filter_action(
            operator,
            jnp.ones((3,), dtype=jnp.float64),
            jnp.ones((2,), dtype=jnp.float64),
            spectral_bounds=(2.0, 1.0),
        )

    with pytest.raises(ValueError, match="nonempty 1D"):
        la.chebyshev_filter_action(
            operator,
            jnp.ones((3,), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError, match="coefficients"):
        la.SpectralFilterOperator(operator, "chebyshev")

    with pytest.raises(ValueError, match="does not accept"):
        la.SpectralFilterOperator(
            operator,
            "chebyshev",
            coefficients=jnp.ones((2,), dtype=jnp.float64),
            scales=jnp.ones((2,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError, match="scales"):
        la.SpectralFilterOperator(
            operator,
            "heat",
            coefficients=jnp.ones((2,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError, match="rational_function"):
        la.SpectralFilterOperator(operator, "rational")

    with pytest.raises(ValueError, match="spectral"):
        la.SpectralFilterOperator(
            operator,
            "modal",
            coefficients=jnp.ones((3,), dtype=jnp.float64),
        )

    with pytest.raises(TypeError, match="produces dtype"):
        la.SpectralFilterOperator(
            operator,
            "chebyshev",
            coefficients=jnp.asarray([1.0 + 1.0j, 0.5], dtype=jnp.complex128),
        )

    with pytest.raises(ValueError, match="TaylorExponentialPolicy"):
        la.heat_filter_action(
            operator,
            jnp.ones((3,), dtype=jnp.float64),
            jnp.asarray([0.5], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
            policy=la.TaylorExponentialPolicy(),
            spectral=spectral,
        )

    # Portable artifact registration contract.
    assert (
        artifact_value_id(la.SpectralFilterOperator)
        == "phydrax.linalg:SpectralFilterOperator"
    )
    assert (
        artifact_value("phydrax.linalg:SpectralFilterOperator")
        is la.SpectralFilterOperator
    )

    # Dynamic leaves stay traceable under filter_jit.
    filt = la.SpectralFilterOperator(
        operator,
        "chebyshev",
        coefficients=jnp.asarray([0.4, 0.3, -0.1], dtype=jnp.float64),
        spectral_bounds=(0.0, 4.5),
    )
    vec = jnp.asarray([1.0, -0.5, 0.25], dtype=jnp.float64)
    np.testing.assert_allclose(
        eqx.filter_jit(lambda op, v: op.mv(v))(filt, vec),
        filt.mv(vec),
        rtol=1e-13,
        atol=1e-13,
    )


def test_spectral_filter_kind_selector_members_introspectable() -> None:
    assert typing.get_args(la.SpectralFilterKind) == (
        "chebyshev",
        "rational",
        "heat",
        "monomial",
        "modal",
    )


@pytest.mark.strict_jax
def test_spectral_filter_operator_guards_heat_failure_status_across_actions() -> None:
    matrix = _symmetric_spd_matrix(5)
    operator = _self_adjoint_operator(matrix, operator_id="heat-status-guard")
    vector = jnp.asarray([1.0, -0.5, 0.25, 1.5, -0.75], dtype=jnp.float64)
    scales = jnp.asarray([0.2, 1.5], dtype=jnp.float64)
    weights = jnp.asarray([0.5, 0.5], dtype=jnp.float64)

    # Krylov unconverged in status mode: heat_filter_action reports structured status,
    # while SpectralFilterOperator fails closed in mv, transpose_mv, and adjoint_mv.
    bad_krylov_policy = la.MatrixFunctionPolicy(
        max_dimension=1,
        error_tolerance=1e-12,
        failure=la.FailurePolicy("status"),
    )
    _, raw_krylov_results = la.heat_filter_action(
        operator, vector, scales, weights, policy=bad_krylov_policy
    )
    assert any(not bool(res.successful) for res in raw_krylov_results)

    non_sa_op = la.DenseLinearOperator(
        jnp.asarray(matrix, dtype=jnp.float64),
        operator_id="heat-status-guard-nonsa",
    )
    krylov_filt = la.SpectralFilterOperator(
        non_sa_op,
        "heat",
        scales=scales,
        coefficients=weights,
        matrix_policy=bad_krylov_policy,
    )
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        krylov_filt.mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        krylov_filt.transpose_mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        krylov_filt.adjoint_mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        eqx.filter_jit(lambda op, v: op.mv(v))(krylov_filt, vector).block_until_ready()

    # Taylor resource exhaustion in status mode is also guarded by SpectralFilterOperator.
    bad_taylor_policy = la.TaylorExponentialPolicy(
        error_tolerance=1e-12,
        resources=la.TaylorExponentialResourcePolicy(max_action_matvec_count=1),
        failure=la.FailurePolicy("status"),
    )
    _, raw_taylor_results = la.heat_filter_action(
        operator, vector, scales, weights, policy=bad_taylor_policy
    )
    assert any(not bool(res.successful) for res in raw_taylor_results)
    taylor_filt = la.SpectralFilterOperator(
        operator,
        "heat",
        scales=scales,
        coefficients=weights,
        matrix_policy=bad_taylor_policy,
    )
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        taylor_filt.mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        taylor_filt.adjoint_mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        eqx.filter_jit(lambda op, v: op.mv(v))(taylor_filt, vector).block_until_ready()

    # Truncated modal heat representation reports status failure and fails closed in operator.
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    truncated_spectral = la.TransformDiagonalRepresentation(
        operator,
        jnp.asarray(eigenvalues[:3], dtype=jnp.float64),
        jnp.asarray(eigenvectors[:, :3].T, dtype=jnp.float64),
        jnp.asarray(eigenvectors[:, :3], dtype=jnp.float64),
    )
    _, raw_modal_results = la.heat_filter_action(
        operator,
        vector,
        scales,
        weights,
        spectral=truncated_spectral,
        policy=la.MatrixFunctionPolicy(failure=la.FailurePolicy("status")),
    )
    assert not bool(raw_modal_results[0].successful)
    truncated_filt = la.SpectralFilterOperator(
        operator,
        "heat",
        scales=scales,
        coefficients=weights,
        spectral=truncated_spectral,
        matrix_policy=la.MatrixFunctionPolicy(failure=la.FailurePolicy("status")),
    )
    assert not truncated_filt.properties.certifies("self_adjoint")
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        truncated_filt.mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        truncated_filt.transpose_mv(vector)
    with pytest.raises(RuntimeError, match="Heat spectral filter action"):
        truncated_filt.adjoint_mv(vector)

    # Complete modal heat with FailurePolicy("error") supports transpose_mv and adjoint_mv cleanly.
    full_spectral = _eigendecomposition_spectral(matrix, operator)
    error_modal_filt = la.SpectralFilterOperator(
        non_sa_op,
        "heat",
        scales=scales,
        coefficients=weights,
        spectral=la.TransformDiagonalRepresentation(
            non_sa_op,
            jnp.asarray(eigenvalues, dtype=jnp.float64),
            jnp.asarray(eigenvectors.T, dtype=jnp.float64),
            jnp.asarray(eigenvectors, dtype=jnp.float64),
        ),
        matrix_policy=la.MatrixFunctionPolicy(failure=la.FailurePolicy("error")),
    )
    y = jnp.asarray([-0.3, 0.8, -0.5, 0.4, 1.1], dtype=jnp.float64)
    assert_coordinate_transpose_duality(
        error_modal_filt, vector, y, rtol=1e-11, atol=1e-11
    )
    assert_hilbert_adjoint_duality(error_modal_filt, vector, y, rtol=1e-11, atol=1e-11)
    assert full_spectral.rank == 5


def test_spectral_filter_operator_guards_rational_failure_status_across_actions() -> None:
    matrix = _symmetric_spd_matrix(5)
    non_sa_op = la.DenseLinearOperator(
        jnp.asarray(matrix, dtype=jnp.float64),
        operator_id="rat-status-guard",
    )
    vector = jnp.asarray([0.8, -1.2, 0.5, 1.4, -0.3], dtype=jnp.float64)
    # Insufficient Krylov dimension leaves shifted solve unconverged in status mode.
    bad_policy = la.RationalFunctionPolicy(
        shifted=la.ShiftedSolvePolicy(
            max_dimension=1,
            relative_tolerance=1e-12,
            absolute_tolerance=1e-14,
        ),
        failure=la.FailurePolicy("status"),
    )
    rat_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-0.5, -2.0], dtype=jnp.float64),
        jnp.asarray([1.0, -0.5], dtype=jnp.float64),
    )
    raw = la.rational_filter_action(non_sa_op, vector, rat_fn, policy=bad_policy)
    assert not bool(raw.successful)

    filt = la.SpectralFilterOperator(
        non_sa_op,
        "rational",
        rational_function=rat_fn,
        rational_policy=bad_policy,
    )
    with pytest.raises(RuntimeError, match="Rational spectral filter action"):
        filt.mv(vector)
    with pytest.raises(RuntimeError, match="Rational spectral filter action"):
        filt.transpose_mv(vector)
    with pytest.raises(RuntimeError, match="Rational spectral filter action"):
        filt.adjoint_mv(vector)
    with pytest.raises(RuntimeError, match="Rational spectral filter action"):
        eqx.filter_jit(lambda op, v: op.mv(v))(filt, vector).block_until_ready()


@pytest.mark.strict_jax
def test_modal_heat_filter_action_function_linear_operator_stop_gradient_modes() -> None:
    matrix = _symmetric_spd_matrix(4)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    space = la.ArraySpace((4,), dtype=jnp.float64)
    mat_jax = jnp.asarray(matrix, dtype=jnp.float64)

    def apply_mat(x: Array) -> Array:
        return mat_jax @ x

    fn_op = la.FunctionLinearOperator(
        apply_mat,
        source=space,
        target=space,
        operator_id="fn-modal-heat",
    )
    analysis = jnp.asarray(eigenvectors.T, dtype=jnp.float64)
    synthesis = jnp.asarray(eigenvectors, dtype=jnp.float64)
    eigvals_jax = jnp.asarray(eigenvalues, dtype=jnp.float64)
    vector = jnp.asarray([1.0, -0.5, 0.75, -0.25], dtype=jnp.float64)
    scales = jnp.asarray([0.1, 0.6], dtype=jnp.float64)
    weights = jnp.asarray([0.4, 0.6], dtype=jnp.float64)
    probe = jnp.asarray([0.5, -1.0, 0.25, 0.75], dtype=jnp.float64)

    base_spec = la.TransformDiagonalRepresentation(
        fn_op, eigvals_jax, analysis, synthesis
    )

    def run_loss(
        v: Array,
        s: Array,
        w: Array,
        lam: Array,
        mode: la.DifferentiationMode,
    ) -> Array:
        spec = eqx.tree_at(lambda item: item.modal_values, base_spec, lam)
        out, _ = la.heat_filter_action(
            fn_op,
            v,
            s,
            w,
            spectral=spec,
            policy=la.MatrixFunctionPolicy(
                differentiation=la.DifferentiationPolicy(mode),
            ),
        )
        return jnp.sum(probe * out)

    rhs_grads = jax.grad(
        lambda v, s, w, lam: run_loss(v, s, w, lam, "rhs-only"),
        argnums=(0, 1, 2, 3),
    )(vector, scales, weights, eigvals_jax)
    expected_rhs_v_grad = (
        0.4 * scipy.linalg.expm(-0.1 * matrix) + 0.6 * scipy.linalg.expm(-0.6 * matrix)
    ).T @ np.asarray(probe)
    np.testing.assert_allclose(rhs_grads[0], expected_rhs_v_grad, rtol=1e-12, atol=1e-12)
    assert not np.allclose(rhs_grads[1], 0.0)
    assert not np.allclose(rhs_grads[2], 0.0)
    np.testing.assert_array_equal(rhs_grads[3], jnp.zeros_like(eigvals_jax))

    none_grads = jax.grad(
        lambda v, s, w, lam: run_loss(v, s, w, lam, "none"),
        argnums=(0, 1, 2, 3),
    )(vector, scales, weights, eigvals_jax)
    for grad_leaf in none_grads:
        np.testing.assert_array_equal(grad_leaf, jnp.zeros_like(grad_leaf))


@pytest.mark.strict_jax
def test_heat_filter_complex_modal_values_never_falsely_certify_self_adjoint() -> None:
    # Hermitian operator on complex128 space with complex modal_values and real weights/scales.
    hermitian_mat = jnp.asarray(
        [
            [2.0 + 0.0j, 0.3 - 0.2j, 0.0 + 0.0j],
            [0.3 + 0.2j, 1.5 + 0.0j, 0.1 + 0.4j],
            [0.0 + 0.0j, 0.1 - 0.4j, 3.0 + 0.0j],
        ],
        dtype=jnp.complex128,
    )
    operator = la.DenseLinearOperator(
        hermitian_mat,
        properties=la.OperatorProperties(
            self_adjoint=True,
            evidence={"self_adjoint": "construction"},
        ),
        operator_id="hermitian-complex-modal-heat",
    )
    identity = jnp.eye(3, dtype=jnp.complex128)
    complex_modal_values = jnp.asarray(
        [1.0 + 0.8j, 2.0 - 0.6j, 3.0 + 0.4j], dtype=jnp.complex128
    )
    spectral = la.TransformDiagonalRepresentation(
        operator,
        complex_modal_values,
        identity,
        identity,
    )
    filt = la.SpectralFilterOperator(
        operator,
        "heat",
        scales=jnp.asarray([0.2, 0.7], dtype=jnp.float64),
        coefficients=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        spectral=spectral,
    )
    assert not filt.properties.certifies("self_adjoint")

    x = jnp.asarray([1.0 - 0.4j, 0.5 + 0.9j, -0.7 + 0.2j], dtype=jnp.complex128)
    y = jnp.asarray([0.3 + 0.6j, -1.1 - 0.2j, 0.8 - 0.5j], dtype=jnp.complex128)
    mat = la.materialize(filt, _MATERIALIZATION)
    assert not np.allclose(filt.mv(y), filt.adjoint_mv(y))
    np.testing.assert_allclose(
        filt.adjoint_mv(y), jnp.conj(mat.T) @ y, rtol=1e-12, atol=1e-12
    )
    assert_hilbert_adjoint_duality(filt, x, y, rtol=1e-12, atol=1e-12)
    assert_coordinate_transpose_duality(filt, x, y, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_heat_filter_taylor_zero_scale_gradient_and_multiscale_krylov_reuse() -> None:
    matrix = _symmetric_spd_matrix(5)
    operator = _self_adjoint_operator(matrix, operator_id="heat-reuse-grad")
    vector_np = np.asarray([1.0, -0.5, 0.25, 1.5, -0.75], dtype=np.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)
    scales_np = np.asarray([0.15, 0.55, 1.15], dtype=np.float64)
    weights_np = np.asarray([0.4, -0.7, 0.9], dtype=np.float64)
    scales = jnp.asarray(scales_np, dtype=jnp.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    expected = sum(
        w * (scipy.linalg.expm(-t * matrix) @ vector_np)
        for t, w in zip(scales_np, weights_np, strict=True)
    )

    # 1. Taylor at t=0 preserves exact scale derivative d/dt exp(-t A) v|_{t=0} = -A v.
    taylor_policy = la.TaylorExponentialPolicy(error_tolerance=1e-12)
    probe = jnp.asarray([0.2, -0.6, 0.4, 0.8, -0.3], dtype=jnp.float64)

    def taylor_scale_loss(s: Array) -> Array:
        val, _ = la.heat_filter_action(
            operator,
            vector,
            s,
            jnp.asarray([1.0], dtype=jnp.float64),
            policy=taylor_policy,
        )
        return jnp.sum(probe * val)

    grad_t0 = jax.grad(taylor_scale_loss)(jnp.asarray([0.0], dtype=jnp.float64))
    expected_grad_t0 = np.asarray(
        [-float(np.dot(np.asarray(probe), matrix @ vector_np))], dtype=np.float64
    )
    np.testing.assert_allclose(grad_t0, expected_grad_t0, rtol=1e-11, atol=1e-11)

    # 2. Multi-scale Krylov with differentiation="none" builds ONE Krylov projection
    #    and reuses it across all scales (eager, jax.jit, eqx.filter_jit, counted matvecs).
    space = la.ArraySpace((5,), dtype=jnp.float64)
    mat_jax = jnp.asarray(matrix, dtype=jnp.float64)
    matvec_calls: list[int] = []

    def counted_mv(x: Array) -> Array:
        matvec_calls.append(1)
        return mat_jax @ x

    counted_op = la.FunctionLinearOperator(
        counted_mv,
        source=space,
        target=space,
        properties=la.OperatorProperties(
            self_adjoint=True,
            evidence={"self_adjoint": "construction"},
        ),
        operator_id="counted-multiscale-krylov",
    )
    none_policy = la.MatrixFunctionPolicy(
        error_tolerance=1e-12,
        differentiation=la.DifferentiationPolicy("none"),
    )
    reused_val, reused_results = la.heat_filter_action(
        counted_op,
        vector,
        scales,
        weights,
        policy=none_policy,
    )
    np.testing.assert_allclose(reused_val, expected, rtol=1e-11, atol=1e-11)
    # Lanczos traces counted_mv once inside lax.fori_loop: 1 Krylov build across 3 scales.
    assert len(matvec_calls) == 1
    assert all(bool(res.successful) for res in reused_results)
    assert all(int(res.diagnostics.action_matvec_count) == 0 for res in reused_results)
    assert all(not bool(res.diagnostics.derivative_valid) for res in reused_results)
    prepared_ids = {res.provenance.prepared_id for res in reused_results}
    assert len(prepared_ids) == 1 and None not in prepared_ids

    # Reused Krylov works cleanly under eqx.filter_jit with traced operator/vector/scales.
    jitted_val, jitted_results = eqx.filter_jit(
        lambda op, v, s, w: la.heat_filter_action(op, v, s, w, policy=none_policy)
    )(operator, vector, scales, weights)
    np.testing.assert_allclose(jitted_val, expected, rtol=1e-11, atol=1e-11)
    assert all(int(res.diagnostics.action_matvec_count) == 0 for res in jitted_results)
    assert len({res.provenance.prepared_id for res in jitted_results}) == 1

    # Zero gradients guaranteed under differentiation="none".
    none_grads = jax.grad(
        lambda v, s, w: jnp.sum(
            probe * la.heat_filter_action(operator, v, s, w, policy=none_policy)[0]
        ),
        argnums=(0, 1, 2),
    )(vector, scales, weights)
    for g_leaf in none_grads:
        np.testing.assert_array_equal(g_leaf, jnp.zeros_like(g_leaf))

    # 3. Differentiable multi-scale Krylov preserves exact algorithmic gradients.
    alg_policy = la.MatrixFunctionPolicy(
        error_tolerance=1e-12,
        differentiation=la.DifferentiationPolicy("algorithmic"),
    )

    def alg_loss(m: Array, v: Array, s: Array) -> Array:
        op_m = la.DenseLinearOperator(
            0.5 * (m + m.T),
            properties=la.OperatorProperties(
                self_adjoint=True,
                evidence={"self_adjoint": "construction"},
            ),
            operator_id="alg-krylov-grad",
        )
        out, _ = la.heat_filter_action(op_m, v, s, weights, policy=alg_policy)
        return jnp.sum(probe * out)

    def ref_loss(m: Array, v: Array, s: Array) -> Array:
        sym = 0.5 * (m + m.T)
        out = sum(weights[i] * (jax.scipy.linalg.expm(-s[i] * sym) @ v) for i in range(3))
        return jnp.sum(probe * out)

    alg_grads = jax.grad(alg_loss, argnums=(0, 1, 2))(mat_jax, vector, scales)
    ref_grads = jax.grad(ref_loss, argnums=(0, 1, 2))(mat_jax, vector, scales)
    for actual_g, expected_g in zip(alg_grads, ref_grads, strict=True):
        np.testing.assert_allclose(actual_g, expected_g, rtol=1e-9, atol=1e-9)


def test_prepared_rational_filter_action_under_jit_no_host_sync() -> None:
    matrix = _symmetric_spd_matrix(4)
    operator = _self_adjoint_operator(matrix, operator_id="rat-jit-prepared")
    vector = jnp.asarray([0.8, -1.2, 0.5, 1.4], dtype=jnp.float64)
    vector2 = jnp.asarray([-0.4, 0.9, -0.7, 0.3], dtype=jnp.float64)
    rat_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.0, -3.0], dtype=jnp.float64),
        jnp.asarray([0.8, -0.3], dtype=jnp.float64),
        polynomial_coefficients=jnp.asarray([0.2], dtype=jnp.float64),
    )
    policy = la.RationalFunctionPolicy(shifted=la.ShiftedSolvePolicy(max_dimension=4))
    prepared = la.prepare_rational_function_action(operator, vector, rat_fn, policy)

    # Traced execution inside jax.jit succeeds without device-to-host array_equal sync.
    jitted = jax.jit(
        lambda v: la.rational_filter_action(operator, v, rat_fn, prepared=prepared)
    )
    res2 = jitted(vector2)
    assert bool(res2.successful)
    assert int(res2.provenance.numeric_version) == 1
    np.testing.assert_allclose(
        res2.value,
        _dense_rational_reference(matrix, np.asarray(vector2), rat_fn),
        rtol=1e-11,
        atol=1e-11,
    )


def test_spectral_filter_artifact_registrations_and_recipe_roundtrip_all_kinds() -> None:
    _register_model_archive_types()

    for expected_id, cls in (
        ("phydrax.linalg:TaylorExponentialPolicy", la.TaylorExponentialPolicy),
        (
            "phydrax.linalg:TaylorExponentialResourcePolicy",
            la.TaylorExponentialResourcePolicy,
        ),
        ("phydrax.linalg:RationalFunctionPolicy", la.RationalFunctionPolicy),
        (
            "phydrax.linalg:RationalFunctionResourcePolicy",
            la.RationalFunctionResourcePolicy,
        ),
        (
            "phydrax.linalg:PartialFractionRationalFunction",
            la.PartialFractionRationalFunction,
        ),
        ("phydrax.linalg:ShiftedSolvePolicy", la.ShiftedSolvePolicy),
        ("phydrax.linalg:ShiftedSolveResourcePolicy", la.ShiftedSolveResourcePolicy),
        ("phydrax.linalg:DenseLinearTransform", la.DenseLinearTransform),
    ):
        assert artifact_value_id(cls) == expected_id
        assert artifact_value(expected_id) is cls

    space = la.ArraySpace((3,), dtype=jnp.float64)
    relation = EdgeRelation(
        jnp.asarray([0, 1, 2], dtype=jnp.int32),
        jnp.asarray([0, 1, 2], dtype=jnp.int32),
        source_size=3,
        target_size=3,
    )
    sparse_op = SparseCoordinateOperator(
        relation,
        jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64),
        source=space,
        target=space,
        operator_id="artifact-sparse-diag",
    )
    eye = jnp.eye(3, dtype=jnp.float64)
    spectral = la.TransformDiagonalRepresentation(
        sparse_op,
        jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64),
        eye,
        eye,
    )
    rat_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.0, -2.5], dtype=jnp.float64),
        jnp.asarray([0.7, -0.3], dtype=jnp.float64),
        polynomial_coefficients=jnp.asarray([0.2], dtype=jnp.float64),
    )

    filters = (
        (
            "chebyshev",
            la.SpectralFilterOperator(
                sparse_op,
                "chebyshev",
                coefficients=jnp.asarray([0.5, -0.2, 0.1], dtype=jnp.float64),
                spectral_bounds=(0.0, 4.0),
            ),
        ),
        (
            "monomial",
            la.SpectralFilterOperator(
                sparse_op,
                "monomial",
                coefficients=jnp.asarray([0.5, -0.2, 0.1], dtype=jnp.float64),
            ),
        ),
        (
            "heat-taylor",
            la.SpectralFilterOperator(
                sparse_op,
                "heat",
                scales=jnp.asarray([0.1, 0.5], dtype=jnp.float64),
                coefficients=jnp.asarray([0.4, 0.6], dtype=jnp.float64),
                matrix_policy=la.TaylorExponentialPolicy(error_tolerance=1e-10),
            ),
        ),
        (
            "heat-krylov",
            la.SpectralFilterOperator(
                sparse_op,
                "heat",
                scales=jnp.asarray([0.1, 0.5], dtype=jnp.float64),
                coefficients=jnp.asarray([0.4, 0.6], dtype=jnp.float64),
                matrix_policy=la.MatrixFunctionPolicy(error_tolerance=1e-10),
            ),
        ),
        (
            "heat-modal",
            la.SpectralFilterOperator(
                sparse_op,
                "heat",
                scales=jnp.asarray([0.1, 0.5], dtype=jnp.float64),
                coefficients=jnp.asarray([0.4, 0.6], dtype=jnp.float64),
                spectral=spectral,
            ),
        ),
        (
            "rational",
            la.SpectralFilterOperator(
                sparse_op,
                "rational",
                rational_function=rat_fn,
                rational_policy=la.RationalFunctionPolicy(
                    shifted=la.ShiftedSolvePolicy(max_dimension=3)
                ),
            ),
        ),
        (
            "modal",
            la.SpectralFilterOperator(
                sparse_op,
                "modal",
                spectral=spectral,
                coefficients=jnp.asarray([1.0, 0.5, 0.25], dtype=jnp.float64),
            ),
        ),
    )

    for label, filt in filters:
        recipe = model_structure_recipe(filt)
        restored = model_from_structure_recipe(recipe, limits=None)
        assert type(restored) is la.SpectralFilterOperator, label
        assert restored.kind == filt.kind, label
        assert restored.operator_id == filt.operator_id, label
        assert restored.spectral_bounds == filt.spectral_bounds, label
        assert model_structure_recipe(restored) == recipe, label


@pytest.mark.strict_jax
def test_integer_coefficients_canonicalize_to_operator_real_dtype() -> None:
    matrix32 = jnp.asarray([[1.0, 0.2], [0.2, 1.5]], dtype=jnp.float32)
    op32 = la.DenseLinearOperator(
        matrix32,
        properties=la.OperatorProperties(
            self_adjoint=True, evidence={"self_adjoint": "construction"}
        ),
        operator_id="op-f32-int-coeffs",
    )
    vec32 = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
    int_coeffs = np.asarray([1, 0, -1], dtype=np.int64)
    jax_int_coeffs = jnp.asarray([1, 0, -1], dtype=jnp.int32)

    cheb_out = la.chebyshev_filter_action(
        op32, vec32, int_coeffs, spectral_bounds=(0.0, 2.0)
    )
    mono_out = la.monomial_filter_action(op32, vec32, jax_int_coeffs)
    assert isinstance(cheb_out, Array) and cheb_out.dtype == jnp.float32
    assert isinstance(mono_out, Array) and mono_out.dtype == jnp.float32

    cheb_op = la.SpectralFilterOperator(op32, "chebyshev", coefficients=int_coeffs)
    mono_op = la.SpectralFilterOperator(op32, "monomial", coefficients=jax_int_coeffs)
    assert cheb_op.spectral_bounds == (0.0, 2.0)
    assert mono_op.spectral_bounds is None
    np.testing.assert_allclose(cheb_out, cheb_op.mv(vec32), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mono_out, mono_op.mv(vec32), rtol=1e-6, atol=1e-6)


def test_spectral_filter_operator_spectral_bounds_default_and_refusals() -> None:
    matrix = _symmetric_spd_matrix(3)
    operator = _self_adjoint_operator(matrix, operator_id="bounds-policy-op")
    spectral = _eigendecomposition_spectral(matrix, operator)
    rat_fn = la.PartialFractionRationalFunction(
        jnp.asarray([-1.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )

    assert la.SpectralFilterOperator(
        operator,
        "chebyshev",
        coefficients=jnp.ones((2,), dtype=jnp.float64),
    ).spectral_bounds == (0.0, 2.0)
    assert (
        la.SpectralFilterOperator(
            operator,
            "monomial",
            coefficients=jnp.ones((2,), dtype=jnp.float64),
        ).spectral_bounds
        is None
    )
    assert (
        la.SpectralFilterOperator(
            operator,
            "heat",
            scales=jnp.asarray([0.2], dtype=jnp.float64),
            coefficients=jnp.asarray([1.0], dtype=jnp.float64),
        ).spectral_bounds
        is None
    )
    assert (
        la.SpectralFilterOperator(
            operator, "rational", rational_function=rat_fn
        ).spectral_bounds
        is None
    )
    assert (
        la.SpectralFilterOperator(
            operator,
            "modal",
            spectral=spectral,
            coefficients=jnp.ones((3,), dtype=jnp.float64),
        ).spectral_bounds
        is None
    )

    with pytest.raises(ValueError, match="does not accept spectral_bounds"):
        la.SpectralFilterOperator(
            operator,
            "monomial",
            coefficients=jnp.ones((2,), dtype=jnp.float64),
            spectral_bounds=(0.0, 2.0),
        )
    with pytest.raises(ValueError, match="does not accept spectral_bounds"):
        la.SpectralFilterOperator(
            operator,
            "heat",
            scales=jnp.asarray([0.2], dtype=jnp.float64),
            coefficients=jnp.asarray([1.0], dtype=jnp.float64),
            spectral_bounds=(0.0, 2.0),
        )
    with pytest.raises(ValueError, match="does not accept spectral_bounds"):
        la.SpectralFilterOperator(
            operator,
            "rational",
            rational_function=rat_fn,
            spectral_bounds=(0.0, 2.0),
        )
    with pytest.raises(ValueError, match="does not accept spectral_bounds"):
        la.SpectralFilterOperator(
            operator,
            "modal",
            spectral=spectral,
            coefficients=jnp.ones((3,), dtype=jnp.float64),
            spectral_bounds=(0.0, 2.0),
        )
