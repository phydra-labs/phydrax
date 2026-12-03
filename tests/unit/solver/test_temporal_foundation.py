#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the native temporal engine foundation modules."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._temporal_precision import TemporalPrecisionPolicy
from phydrax._trainable import require_parameter_roles
from phydrax.linalg import (
    ArraySpace,
    ComplexCartesianCoordinates,
    GMRES,
    LinearSolvePolicy,
)
from phydrax.solver._stage_solver import (
    ImplicitStagePolicy,
    init_stage_cache,
    solve_implicit_stage,
    StageDerivativeRoute,
    StageJacobianReusePolicy,
)
from phydrax.solver._temporal_controllers import (
    ClipStepSizeController,
    ConstantStepSize,
    DynamicBreakpointController,
    max_norm,
    PIDController,
    select_initial_step,
    StepTo,
    wrms_norm,
)
from phydrax.solver._temporal_interpolation import (
    LocalLinearInterpolation,
    NativeDenseInterpolation,
    polynomial_rk_coeffs,
    PolynomialRKInterpolation,
    ThirdOrderHermiteInterpolation,
)
from phydrax.solver._temporal_status import (
    is_temporal_event,
    is_temporal_okay,
    temporal_status_array,
    temporal_status_message,
    TemporalStatus,
)
from phydrax.solver._temporal_tableau import (
    BOSH3_TABLEAU,
    ButcherTableau,
    DOPRI5_TABLEAU,
    DOPRI8_TABLEAU,
    EULER_TABLEAU,
    EXPLICIT_MIDPOINT_TABLEAU,
    HEUN_TABLEAU,
    IMEXTableau,
    IMPLICIT_EULER_TABLEAU,
    KENCARP3_TABLEAU,
    KENCARP4_TABLEAU,
    KENCARP5_TABLEAU,
    KVAERNO3_TABLEAU,
    KVAERNO4_TABLEAU,
    KVAERNO5_TABLEAU,
    RALSTON_TABLEAU,
    SIL3_TABLEAU,
    TSIT5_TABLEAU,
)


ALL_BUTCHER_TABLEAUX: tuple[tuple[str, ButcherTableau], ...] = (
    ("Euler", EULER_TABLEAU),
    ("Heun", HEUN_TABLEAU),
    ("ExplicitMidpoint", EXPLICIT_MIDPOINT_TABLEAU),
    ("Ralston", RALSTON_TABLEAU),
    ("Bosh3", BOSH3_TABLEAU),
    ("Tsit5", TSIT5_TABLEAU),
    ("Dopri5", DOPRI5_TABLEAU),
    ("Dopri8", DOPRI8_TABLEAU),
    ("ImplicitEuler", IMPLICIT_EULER_TABLEAU),
    ("Kvaerno3", KVAERNO3_TABLEAU),
    ("Kvaerno4", KVAERNO4_TABLEAU),
    ("Kvaerno5", KVAERNO5_TABLEAU),
)

ALL_IMEX_TABLEAUX: tuple[tuple[str, IMEXTableau], ...] = (
    ("KenCarp3", KENCARP3_TABLEAU),
    ("KenCarp4", KENCARP4_TABLEAU),
    ("KenCarp5", KENCARP5_TABLEAU),
    ("Sil3", SIL3_TABLEAU),
)


# ---------------------------------------------------------------------------
# 1. Temporal Status
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_temporal_status_codes_predicates_and_messages() -> None:
    members = tuple(TemporalStatus)
    assert [int(member) for member in members] == list(range(13))
    for member in members:
        code = temporal_status_array(member)
        assert code.dtype == jnp.int32
        assert code.shape == ()
        assert int(code) == int(member)
        message = temporal_status_message(member)
        assert isinstance(message, str) and len(message) > 0
        assert bool(is_temporal_okay(code)) is (
            member in (TemporalStatus.SUCCESS, TemporalStatus.EVENT_OCCURRED)
        )
        assert bool(is_temporal_event(code)) is (member is TemporalStatus.EVENT_OCCURRED)

    batch = jnp.asarray([0, 1, 2, 4, 12], dtype=jnp.int32)
    assert np.array_equal(
        np.asarray(is_temporal_okay(batch)), np.array([True, True, False, False, False])
    )
    assert np.array_equal(
        np.asarray(is_temporal_event(batch)),
        np.array([False, True, False, False, False]),
    )
    with pytest.raises(TypeError):
        temporal_status_array(0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        temporal_status_message(True)
    with pytest.raises(ValueError):
        temporal_status_message(999)


# ---------------------------------------------------------------------------
# 2. Butcher & IMEX Tableaux Mathematical Order & Stability Verification
# ---------------------------------------------------------------------------


def _stability_function(a_mat: np.ndarray, b_vec: np.ndarray, z: complex) -> complex:
    size = b_vec.shape[0]
    eye = np.eye(size, dtype=np.complex128)
    ones = np.ones(size, dtype=np.complex128)
    rhs = np.linalg.solve(eye - z * a_mat.astype(np.complex128), ones)
    return complex(1.0 + z * np.dot(b_vec.astype(np.complex128), rhs))


def _exact_esdirk_r_infinity(tableau: ButcherTableau) -> float:
    a_full = tableau.a_full
    b_sol = tableau.b_sol
    if tableau.explicit_first_stage:
        a_sub = a_full[1:, 1:]
        a0 = a_full[1:, 0]
        b_sub = b_sol[1:]
        # Exact Schur limit as z -> -infinity for ESDIRK (row 0 == 0):
        # coeff_z = b0 - b_sub^T A_sub^{-1} a0 must vanish; constant term is
        # 1 - b_sub^T A_sub^{-1} 1 - b_sub^T A_sub^{-2} a0.
        a_inv_a0 = np.linalg.solve(a_sub, a0)
        coeff_z = float(b_sol[0] - np.dot(b_sub, a_inv_a0))
        assert abs(coeff_z) < 1e-10
        a_inv_1 = np.linalg.solve(a_sub, np.ones_like(b_sub))
        a_inv2_a0 = np.linalg.solve(a_sub, a_inv_a0)
        return float(1.0 - np.dot(b_sub, a_inv_1) - np.dot(b_sub, a_inv2_a0))
    return float(1.0 - np.dot(b_sol, np.linalg.solve(a_full, np.ones_like(b_sol))))


def _verify_butcher_trees(
    a_mat: np.ndarray,
    c_vec: np.ndarray,
    b_vec: np.ndarray,
    order: int,
    *,
    tol: float = 1e-10,
) -> None:
    # Quadrature conditions up to order: sum(b_i * c_i^(q-1)) = 1/q.
    for q in range(1, order + 1):
        err = abs(float(np.dot(b_vec, c_vec ** (q - 1))) - 1.0 / q)
        assert err < tol, f"Quadrature order {q} failed: err={err:.3e}"
    # Tall-tree conditions b^T A^(q-2) c = 1/q! up to order.
    vec = c_vec.copy()
    fact = 2.0
    for q in range(3, order + 1):
        fact *= float(q)
        vec = a_mat @ vec
        err = abs(float(np.dot(b_vec, vec)) - 1.0 / fact)
        assert err < tol, f"Tall-tree order {q} failed: err={err:.3e}"
    if order >= 4:
        ac = a_mat @ c_vec
        ac2 = a_mat @ (c_vec**2)
        assert abs(float(np.dot(b_vec, c_vec * ac)) - 1.0 / 8.0) < tol
        assert abs(float(np.dot(b_vec, ac2)) - 1.0 / 12.0) < tol
    if order >= 5:
        ac = a_mat @ c_vec
        ac2 = a_mat @ (c_vec**2)
        ac3 = a_mat @ (c_vec**3)
        a2c = a_mat @ ac
        assert abs(float(np.dot(b_vec, (c_vec**2) * ac)) - 1.0 / 10.0) < tol
        assert abs(float(np.dot(b_vec, ac * ac)) - 1.0 / 20.0) < tol
        assert abs(float(np.dot(b_vec, c_vec * ac2)) - 1.0 / 15.0) < tol
        assert abs(float(np.dot(b_vec, c_vec * a2c)) - 1.0 / 30.0) < tol
        assert abs(float(np.dot(b_vec, ac3)) - 1.0 / 20.0) < tol
        assert abs(float(np.dot(b_vec, a_mat @ (c_vec * ac))) - 1.0 / 40.0) < tol
        assert abs(float(np.dot(b_vec, a_mat @ ac2)) - 1.0 / 60.0) < tol


def _verify_dense_order_conditions(
    a_mat: np.ndarray,
    c_vec: np.ndarray,
    b_sol: np.ndarray,
    b_dense: np.ndarray,
    dense_order: int,
    *,
    tol: float = 1e-10,
) -> None:
    assert np.allclose(b_dense.sum(axis=1), b_sol, atol=tol, rtol=1e-10)
    degree = b_dense.shape[1]
    for theta in (0.17, 0.5, 0.83):
        powers = np.array([theta**m for m in range(1, degree + 1)], dtype=np.float64)
        b_th = b_dense @ powers
        for q in range(1, dense_order + 1):
            err = abs(float(np.dot(b_th, c_vec ** (q - 1))) - (theta**q) / q)
            assert err < tol, f"Dense quadrature order {q} at theta={theta}: {err:.3e}"
        vec = c_vec.copy()
        fact = 2.0
        for q in range(3, dense_order + 1):
            fact *= float(q)
            vec = a_mat @ vec
            err = abs(float(np.dot(b_th, vec)) - (theta**q) / fact)
            assert err < tol, f"Dense tall-tree order {q} at theta={theta}: {err:.3e}"


@pytest.mark.parametrize(("name", "tableau"), ALL_BUTCHER_TABLEAUX)
def test_butcher_tableau_mathematical_invariants(
    name: str, tableau: ButcherTableau
) -> None:
    del name
    require_parameter_roles(tableau, context="butcher-tableau")
    assert hash(tableau) == hash(tableau)
    assert not tableau.a_lower.flags.writeable
    assert not tableau.c.flags.writeable
    assert not tableau.b_sol.flags.writeable

    a_full = tableau.a_full
    assert np.allclose(a_full.sum(axis=1), tableau.c, atol=1e-10)
    assert np.isclose(tableau.b_sol.sum(), 1.0, atol=1e-10)
    _verify_butcher_trees(a_full, tableau.c, tableau.b_sol, tableau.order)

    if tableau.b_error is not None:
        assert tableau.embedded_order is not None
        assert np.isclose(tableau.b_error.sum(), 0.0, atol=1e-10)
        b_hat = tableau.b_sol - tableau.b_error
        _verify_butcher_trees(a_full, tableau.c, b_hat, tableau.embedded_order)

    if tableau.b_error_secondary is not None:
        assert np.isclose(tableau.b_error_secondary.sum(), 0.0, atol=1e-10)
        b_hat3 = tableau.b_sol - tableau.b_error_secondary
        _verify_butcher_trees(a_full, tableau.c, b_hat3, 3)

    if tableau.a_predictor is not None and tableau.num_stages > 1:
        assert np.allclose(tableau.a_predictor[1:].sum(axis=1), 1.0, atol=1e-10)

    if tableau.b_dense is not None:
        _verify_dense_order_conditions(
            a_full, tableau.c, tableau.b_sol, tableau.b_dense, tableau.dense_order
        )

    if tableau.a_stable:
        imag_grid = np.logspace(-4, 4, 400)
        max_mag = max(
            abs(_stability_function(a_full, tableau.b_sol, 1j * float(y)))
            for y in imag_grid
        )
        assert max_mag <= 1.0 + 1e-12

    if tableau.l_stable:
        assert abs(_exact_esdirk_r_infinity(tableau)) < 1e-10


@pytest.mark.parametrize(("name", "imex"), ALL_IMEX_TABLEAUX)
def test_imex_tableau_mathematical_invariants(name: str, imex: IMEXTableau) -> None:
    del name
    require_parameter_roles(imex, context="imex-tableau")
    assert hash(imex) == hash(imex)
    assert imex.explicit.num_stages == imex.implicit.num_stages == imex.num_stages
    assert np.allclose(imex.explicit.c, imex.implicit.c, atol=1e-10)

    ae = imex.explicit.a_full
    ai = imex.implicit.a_full
    c = imex.c
    # Verify individual partitions up to IMEX order (note KenCarp5 rational table tol=1e-9).
    tol = 1e-9 if imex is KENCARP5_TABLEAU else 1e-10
    _verify_butcher_trees(ae, c, imex.explicit.b_sol, imex.order, tol=tol)
    _verify_butcher_trees(ai, c, imex.implicit.b_sol, imex.order, tol=tol)
    # Verify coupling order-3 conditions for order >= 3 ARK methods.
    if imex.order >= 3:
        assert abs(float(np.dot(imex.explicit.b_sol, ai @ c)) - 1.0 / 6.0) < tol
        assert abs(float(np.dot(imex.implicit.b_sol, ae @ c)) - 1.0 / 6.0) < tol
    if imex.embedded_order is not None:
        assert imex.explicit.b_error is not None and imex.implicit.b_error is not None
        _verify_butcher_trees(
            ae,
            c,
            imex.explicit.b_sol - imex.explicit.b_error,
            imex.embedded_order,
            tol=tol,
        )
        _verify_butcher_trees(
            ai,
            c,
            imex.implicit.b_sol - imex.implicit.b_error,
            imex.embedded_order,
            tol=tol,
        )
    if imex.b_dense is not None:
        assert imex.b_sol is not None
        _verify_dense_order_conditions(
            ae, c, imex.b_sol, imex.b_dense, imex.dense_order, tol=tol
        )
        _verify_dense_order_conditions(
            ai, c, imex.b_sol, imex.b_dense, imex.dense_order, tol=tol
        )
    # Implicit partition A-stability & L-stability.
    imag_grid = np.logspace(-4, 4, 400)
    max_mag = max(
        abs(_stability_function(ai, imex.implicit.b_sol, 1j * float(y)))
        for y in imag_grid
    )
    assert max_mag <= 1.0 + 1e-12
    assert abs(_exact_esdirk_r_infinity(imex.implicit)) < 1e-9


def test_tableau_auto_derived_flags_and_validation_errors() -> None:
    assert not EULER_TABLEAU.fsal and not EULER_TABLEAU.implicit
    assert BOSH3_TABLEAU.fsal and BOSH3_TABLEAU.ssal and not BOSH3_TABLEAU.implicit
    assert TSIT5_TABLEAU.fsal and DOPRI5_TABLEAU.fsal
    assert DOPRI8_TABLEAU.fsal and DOPRI8_TABLEAU.fsal_stage == 12
    assert DOPRI8_TABLEAU.num_extra_dense_stages == 3 and DOPRI8_TABLEAU.step_stages == 13
    assert IMPLICIT_EULER_TABLEAU.implicit and IMPLICIT_EULER_TABLEAU.fsal
    assert (
        IMPLICIT_EULER_TABLEAU.stiffly_accurate
        and not IMPLICIT_EULER_TABLEAU.varying_diagonal
    )
    assert KVAERNO3_TABLEAU.fsal and KVAERNO4_TABLEAU.fsal and KVAERNO5_TABLEAU.fsal
    assert not KVAERNO3_TABLEAU.varying_diagonal
    assert SIL3_TABLEAU.implicit.varying_diagonal
    assert SIL3_TABLEAU.fsal and SIL3_TABLEAU.ssal and not SIL3_TABLEAU.shared_weights
    assert KENCARP3_TABLEAU.shared_weights and not KENCARP3_TABLEAU.fsal

    with pytest.raises(ValueError, match="row sums"):
        ButcherTableau(
            a_lower=np.zeros((2, 2), dtype=np.float64),
            c=np.array([0.0, 0.5], dtype=np.float64),
            b_sol=np.array([0.5, 0.5], dtype=np.float64),
            order=1,
            dense_order=1,
        )
    with pytest.raises(ValueError, match="sum to one"):
        ButcherTableau(
            a_lower=np.zeros((1, 1), dtype=np.float64),
            c=np.array([0.0], dtype=np.float64),
            b_sol=np.array([0.9], dtype=np.float64),
            order=1,
            dense_order=1,
        )
    with pytest.raises(ValueError, match="sum to zero"):
        ButcherTableau(
            a_lower=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64),
            c=np.array([0.0, 1.0], dtype=np.float64),
            b_sol=np.array([0.5, 0.5], dtype=np.float64),
            b_error=np.array([0.2, 0.2], dtype=np.float64),
            order=2,
            embedded_order=1,
            dense_order=1,
        )


# ---------------------------------------------------------------------------
# 3. Local & Dense Interpolation
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_local_interpolants_exactness_pytree_complex_and_precision_preservation() -> None:
    t0 = jnp.asarray(1.25, dtype=jnp.float64)
    t1 = jnp.asarray(2.75, dtype=jnp.float64)
    dt = t1 - t0

    # Cubic polynomial on a mixed float32 + complex64 PyTree with float64 clocks!
    def poly(t: Array) -> dict[str, Array]:
        tau = t - t0
        tau_c = tau.astype(jnp.complex128)
        r = (1.0 - 2.0 * tau + 0.5 * tau**2 - 0.25 * tau**3).astype(jnp.float32)
        z = (
            jnp.asarray(1.0 + 0.5j, dtype=jnp.complex128)
            + jnp.asarray(0.3 - 0.7j, dtype=jnp.complex128) * tau_c
            + jnp.asarray(-0.2 + 0.4j, dtype=jnp.complex128) * (tau_c**2)
            + jnp.asarray(0.1 + 0.2j, dtype=jnp.complex128) * (tau_c**3)
        ).astype(jnp.complex64)
        two_j = jnp.asarray(2.0j, dtype=jnp.complex64)
        return {"real": jnp.stack((r, -r)), "cplx": jnp.stack((z, two_j * z))}

    def dpoly(t: Array) -> dict[str, Array]:
        tau = t - t0
        tau_c = tau.astype(jnp.complex128)
        dr = (-2.0 + 1.0 * tau - 0.75 * tau**2).astype(jnp.float32)
        dz = (
            jnp.asarray(0.3 - 0.7j, dtype=jnp.complex128)
            + jnp.asarray(-0.4 + 0.8j, dtype=jnp.complex128) * tau_c
            + jnp.asarray(0.3 + 0.6j, dtype=jnp.complex128) * (tau_c**2)
        ).astype(jnp.complex64)
        two_j = jnp.asarray(2.0j, dtype=jnp.complex64)
        return {"real": jnp.stack((dr, -dr)), "cplx": jnp.stack((dz, two_j * dz))}

    y0 = poly(t0)
    y1 = poly(t1)
    k0 = jax.tree.map(lambda f: dt.astype(f.real.dtype).astype(f.dtype) * f, dpoly(t0))
    k1 = jax.tree.map(lambda f: dt.astype(f.real.dtype).astype(f.dtype) * f, dpoly(t1))

    hermite = ThirdOrderHermiteInterpolation(t0, t1, y0, y1, k0, k1)
    t_mid = jnp.asarray(1.9, dtype=jnp.float64)
    val = hermite.evaluate(t_mid)
    dval = hermite.derivative(t_mid)
    assert val["real"].dtype == jnp.float32
    assert val["cplx"].dtype == jnp.complex64
    assert dval["real"].dtype == jnp.float32
    assert dval["cplx"].dtype == jnp.complex64
    assert np.allclose(val["real"], poly(t_mid)["real"], atol=1e-5)
    assert np.allclose(val["cplx"], poly(t_mid)["cplx"], atol=1e-5)
    assert np.allclose(dval["real"], dpoly(t_mid)["real"], atol=1e-5)
    assert np.allclose(dval["cplx"], dpoly(t_mid)["cplx"], atol=1e-5)

    # Increment form evaluate(ta, tb) == evaluate(tb) - evaluate(ta).
    t_b = jnp.asarray(2.4, dtype=jnp.float64)
    inc = hermite.evaluate(t_mid, t_b)
    assert np.allclose(
        inc["real"], hermite.evaluate(t_b)["real"] - val["real"], atol=1e-6
    )
    assert np.allclose(
        inc["cplx"], hermite.evaluate(t_b)["cplx"] - val["cplx"], atol=1e-6
    )

    # Linear interpolant exactness & increment.
    lin = LocalLinearInterpolation(t0, t1, y0, y1)
    val_lin = lin.evaluate(t_mid)
    assert val_lin["real"].dtype == jnp.float32 and val_lin["cplx"].dtype == jnp.complex64
    expected_real = y0["real"] + ((t_mid - t0) / dt).astype(jnp.float32) * (
        y1["real"] - y0["real"]
    )
    assert np.allclose(val_lin["real"], expected_real, atol=1e-6)
    assert np.allclose(
        lin.derivative(t_mid)["real"],
        (y1["real"] - y0["real"]) / dt.astype(jnp.float32),
        atol=1e-6,
    )


def test_polynomial_rk_interpolation_tsit5_and_dopri8_dense_order() -> None:
    # Exact degree-4 ODE y' = 4 t^3 on [0, 1] using Tsit5 stages + b_dense.
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    y0 = jnp.asarray([1.0, -2.0], dtype=jnp.float64)

    def make_rk_stages(tableau: ButcherTableau, power: int) -> Array:
        # Exact solution y(t) = y0 + [t^p, -2*t^p], f(t) = [p*t^(p-1), -2*p*t^(p-1)].
        c = jnp.asarray(tableau.c, dtype=jnp.float64)
        df = float(power) * (c ** (power - 1))
        return jnp.stack((df, -2.0 * df), axis=-1)

    assert TSIT5_TABLEAU.b_dense is not None
    tsit_coeffs = polynomial_rk_coeffs(
        y0, make_rk_stages(TSIT5_TABLEAU, 4), TSIT5_TABLEAU.b_dense
    )
    tsit_interp = PolynomialRKInterpolation(t0, t1, tsit_coeffs)
    for t_q in (0.0, 0.23, 0.5, 0.79, 1.0):
        tq = jnp.asarray(t_q, dtype=jnp.float64)
        exact = y0 + jnp.asarray([t_q**4, -2.0 * (t_q**4)], dtype=jnp.float64)
        dexact = jnp.asarray([4.0 * (t_q**3), -8.0 * (t_q**3)], dtype=jnp.float64)
        assert np.allclose(tsit_interp.evaluate(tq), exact, atol=1e-13)
        assert np.allclose(tsit_interp.derivative(tq), dexact, atol=1e-13)

    assert DOPRI8_TABLEAU.b_dense is not None
    dop8_coeffs = polynomial_rk_coeffs(
        y0, make_rk_stages(DOPRI8_TABLEAU, 7), DOPRI8_TABLEAU.b_dense
    )
    dop8_interp = PolynomialRKInterpolation(t0, t1, dop8_coeffs)
    for t_q in (0.0, 0.19, 0.61, 1.0):
        tq = jnp.asarray(t_q, dtype=jnp.float64)
        exact = y0 + jnp.asarray([t_q**7, -2.0 * (t_q**7)], dtype=jnp.float64)
        dexact = jnp.asarray([7.0 * (t_q**6), -14.0 * (t_q**6)], dtype=jnp.float64)
        assert np.allclose(dop8_interp.evaluate(tq), exact, atol=1e-12)
        assert np.allclose(dop8_interp.derivative(tq), dexact, atol=1e-11)


@pytest.mark.strict_jax
def test_native_dense_interpolation_resets_truncation_batches_and_adapter() -> None:
    # 1. Repeated reset knot at t=1.0 AND event-truncated segment 0:
    # Segment 0 was computed over step [0.0, 1.5] for y(t) = t^2, truncated at knot t*=1.0.
    # Segment 1 is zero-width reset [1.0, 1.0].
    # Segment 2 covers [1.0, 2.0] with reset state y(t) = 10 + 3*(t - 1).
    knot_ts = jnp.asarray([0.0, 1.0, 1.0, 2.0, 2.0], dtype=jnp.float64)
    step_t0 = jnp.asarray([0.0, 1.0, 1.0, 2.0], dtype=jnp.float64)
    step_t1 = jnp.asarray([1.5, 1.0, 2.0, 2.0], dtype=jnp.float64)

    # Polynomial coefficients in theta = (t - step_t0) / (step_t1 - step_t0):
    # Seg 0: t = 1.5*theta => t^2 = 2.25 * theta^2 -> coeffs [0, 0, 2.25].
    # Seg 2: t = 1 + theta => 10 + 3*theta -> coeffs [10, 3, 0].
    coeffs = jnp.asarray(
        [
            [[0.0], [0.0], [2.25]],
            [[1.0], [0.0], [0.0]],
            [[10.0], [3.0], [0.0]],
            [[0.0], [0.0], [0.0]],
        ],
        dtype=jnp.float64,
    )
    dense = NativeDenseInterpolation(
        knot_ts,
        step_t0,
        step_t1,
        coeffs,
        jnp.asarray(3, dtype=jnp.int32),
        PolynomialRKInterpolation,
    )

    # Verify truncated segment preserves true step_t0/step_t1 domain!
    assert np.allclose(dense.evaluate(0.75), jnp.asarray([0.75**2]), atol=1e-14)
    assert np.allclose(dense.derivative(0.75), jnp.asarray([1.5]), atol=1e-14)

    # Verify exact left vs right limits at repeated reset knot t = 1.0!
    assert np.allclose(dense.evaluate(1.0, left=True), jnp.asarray([1.0]), atol=1e-14)
    assert np.allclose(dense.evaluate(1.0, left=False), jnp.asarray([10.0]), atol=1e-14)
    assert np.allclose(dense.derivative(1.0, left=True), jnp.asarray([2.0]), atol=1e-14)
    assert np.allclose(dense.derivative(1.0, left=False), jnp.asarray([3.0]), atol=1e-14)

    # 2. Batched sample_shape=(2, 3), 2D query grid, and state_adapter unpacking complex!
    space = ArraySpace((2,), dtype=jnp.complex128)
    coord_map = ComplexCartesianCoordinates(space)

    class _Adapter:
        def unpack_state(self, packed: Array) -> Array:
            return coord_map.from_real_coordinates(packed)

    scales = jnp.arange(1, 7, dtype=jnp.float64).reshape((2, 3))
    scales_c = scales.astype(jnp.complex128)
    b_knots = jnp.broadcast_to(jnp.asarray([0.0, 1.0, 2.0]), (2, 3, 3))
    b_t0 = jnp.broadcast_to(jnp.asarray([0.0, 1.0]), (2, 3, 2))
    b_t1 = jnp.broadcast_to(jnp.asarray([1.0, 2.0]), (2, 3, 2))
    # Packed real coordinates shape (2, 2) per state -> y(t) = scale * (t + i*2t)
    y0_complex = (
        scales_c[..., None, None]
        * jnp.asarray(
            [[0.0 + 0.0j, 0.0 + 0.0j], [1.0 + 2.0j, 1.0 + 2.0j]], dtype=jnp.complex128
        )[None, None, :, :]
    )
    y1_complex = (
        scales_c[..., None, None]
        * jnp.asarray(
            [[1.0 + 2.0j, 1.0 + 2.0j], [2.0 + 4.0j, 2.0 + 4.0j]], dtype=jnp.complex128
        )[None, None, :, :]
    )
    pack_vmap = jax.vmap(jax.vmap(jax.vmap(coord_map.to_real_coordinates)))
    batched_dense = NativeDenseInterpolation(
        b_knots,
        b_t0,
        b_t1,
        (pack_vmap(y0_complex), pack_vmap(y1_complex)),
        jnp.full((2, 3), 2, dtype=jnp.int32),
        LocalLinearInterpolation,
        precision=TemporalPrecisionPolicy(output_dtype="complex64"),
        sample_shape=(2, 3),
        state_adapter=_Adapter(),
    )
    qgrid = jnp.asarray([[0.25, 0.5], [1.5, 2.0]], dtype=jnp.float64)
    out = jax.jit(lambda q: batched_dense.evaluate(q))(qgrid)
    assert out.shape == (2, 3, 2, 2, 2)
    assert out.dtype == jnp.complex64
    expected = (
        scales_c[:, :, None, None, None]
        * qgrid.astype(jnp.complex128)[None, None, :, :, None]
        * jnp.asarray(1.0 + 2.0j, dtype=jnp.complex128)
    ).astype(jnp.complex64)
    assert np.allclose(out, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Norms, Initial Step Selection & Step-Size Controllers
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_wrms_and_max_norm_u1_invariance_and_decision_dtype() -> None:
    y0 = {
        "psi": jnp.asarray([1.0 + 2.0j, -0.5 + 0.25j], dtype=jnp.complex64),
        "x": jnp.asarray([3.0, -1.0], dtype=jnp.float32),
    }
    y1 = {
        "psi": jnp.asarray([1.1 + 1.9j, -0.4 + 0.3j], dtype=jnp.complex64),
        "x": jnp.asarray([2.9, -1.1], dtype=jnp.float32),
    }
    err = {
        "psi": jnp.asarray([1e-3 - 2e-3j, 5e-4 + 1e-4j], dtype=jnp.complex64),
        "x": jnp.asarray([1e-3, -2e-3], dtype=jnp.float32),
    }
    base_wrms = wrms_norm(err, y0, y1, 1e-3, 1e-5, decision_dtype=jnp.float64)
    base_max = max_norm(err, y0, y1, 1e-3, 1e-5, decision_dtype=jnp.float64)
    assert base_wrms.dtype == jnp.float64 and base_max.dtype == jnp.float64

    for phi in (0.37, 1.5707963, -2.41):
        phase = jnp.exp(jnp.asarray(1j * phi, dtype=jnp.complex64))
        err_rot = {"psi": phase * err["psi"], "x": err["x"]}
        y0_rot = {"psi": phase * y0["psi"], "x": y0["x"]}
        y1_rot = {"psi": phase * y1["psi"], "x": y1["x"]}
        assert np.isclose(
            wrms_norm(err_rot, y0_rot, y1_rot, 1e-3, 1e-5, decision_dtype=jnp.float64),
            base_wrms,
            rtol=1e-6,
            atol=1e-12,
        )
        assert np.isclose(
            max_norm(err_rot, y0_rot, y1_rot, 1e-3, 1e-5, decision_dtype=jnp.float64),
            base_max,
            rtol=1e-6,
            atol=1e-12,
        )

    # Overflow/underflow safety & zero-error behavior.
    huge = jnp.asarray([1e200, 1e200], dtype=jnp.float64)
    assert jnp.isfinite(wrms_norm(huge, jnp.ones(2), jnp.ones(2), 1.0, 1.0))
    assert float(wrms_norm(jnp.zeros(2), jnp.zeros(2), jnp.zeros(2), 0.0, 0.0)) == 0.0
    assert jnp.isnan(
        wrms_norm(jnp.asarray([jnp.nan, 0.0]), jnp.ones(2), jnp.ones(2), 1e-3, 1e-6)
    )


def test_select_initial_step_forward_backward_and_jit() -> None:
    def rhs(_t: Array, y: dict[str, Array], lam: Array) -> dict[str, Array]:
        return {"u": -lam * y["u"], "v": (-1j * lam) * y["v"]}

    y0 = {
        "u": jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        "v": jnp.asarray([1.0 + 0.5j], dtype=jnp.complex128),
    }
    lam = jnp.asarray(10.0, dtype=jnp.float64)
    f0 = rhs(jnp.asarray(0.0), y0, lam)
    h_fwd = jax.jit(
        lambda: select_initial_step(rhs, 0.0, y0, f0, lam, 5, 1e-6, 1e-8, direction=1.0)
    )()
    h_bwd = jax.jit(
        lambda: select_initial_step(rhs, 1.0, y0, f0, lam, 5, 1e-6, 1e-8, direction=-1.0)
    )()
    assert jnp.isfinite(h_fwd) and 1e-6 < float(h_fwd) < 0.1
    assert jnp.isfinite(h_bwd) and 1e-6 < float(h_bwd) < 0.1


def test_constant_and_stepto_exact_landing_and_jumps() -> None:
    # ConstantStepSize with exact 0-ULP landing on step_ts and jump_ts.
    ctrl = ConstantStepSize(step_ts=[0.25], jump_ts=[0.4])
    require_parameter_roles(ctrl, context="constant-controller")
    y = jnp.asarray([1.0], dtype=jnp.float64)
    prop = ctrl.init(0.0, 1.0, y, 0.3)
    assert float(prop.t1) == 0.25
    assert not bool(prop.hit_jump)

    ad1 = ctrl.adapt_step_size(
        0.0, prop.t1, y, y, None, prop.controller_state, error_order=1, t_final=1.0
    )
    assert bool(ad1.keep_step) and not bool(ad1.made_jump)
    assert float(ad1.t0_next) == 0.25 and float(ad1.t1_next) == 0.4
    assert bool(ad1.hit_jump)

    ad2 = ctrl.adapt_step_size(
        ad1.t0_next,
        ad1.t1_next,
        y,
        y,
        None,
        ad1.controller_state,
        error_order=1,
        t_final=1.0,
    )
    assert bool(ad2.keep_step) and bool(ad2.made_jump)
    assert float(ad2.t0_next) == 0.4 and np.isclose(float(ad2.t1_next), 0.7, atol=1e-15)
    assert not bool(ad2.hit_jump)

    # StepTo along exact grid including jump_ts.
    grid = [0.0, 0.2, 0.5, 1.0]
    stepto = StepTo(grid, jump_ts=[0.5])
    require_parameter_roles(stepto, context="stepto-controller")
    sp = stepto.init(0.0, 1.0, y, None)
    visited = [0.0]
    jumps = []
    t_curr = jnp.asarray(0.0, dtype=jnp.float64)
    t_next = sp.t1
    st = sp.controller_state
    for _ in range(3):
        visited.append(float(t_next))
        ad = stepto.adapt_step_size(
            t_curr, t_next, y, y, None, st, error_order=1, t_final=1.0
        )
        jumps.append(bool(ad.made_jump))
        t_curr, t_next, st = ad.t0_next, ad.t1_next, ad.controller_state
    assert visited == grid
    assert jumps == [False, True, False]


def test_pid_and_clip_controller_exact_jump_reset_dtmin_and_frozen_schedule() -> None:
    y = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
    pid = PIDController(
        rtol=1e-4,
        atol=1e-6,
        pcoeff=0.4,
        icoeff=0.3,
        dcoeff=0.0,
        dtmin=1e-3,
        force_dtmin=False,
        step_ts=[0.12],
        jump_ts=[0.25],
    )
    require_parameter_roles(pid, context="pid-controller")

    prop = pid.init(0.0, 1.0, y, 0.2)
    # Must land EXACTLY (0-ULP!) on step_ts=0.12.
    assert float(prop.t1) == 0.12
    assert not bool(prop.hit_jump)

    # Accepted step with small error; nominal dt must not collapse below 0.2!
    small_err = jnp.asarray([1e-6, 1e-6], dtype=jnp.float64)
    ad1 = pid.adapt_step_size(
        0.0, prop.t1, y, y, small_err, prop.controller_state, error_order=5, t_final=1.0
    )
    assert bool(ad1.keep_step) and not bool(ad1.made_jump)
    assert float(ad1.t0_next) == 0.12
    # Nominal dt >= 0.2 so 0.12 + dt > 0.25 -> lands EXACTLY on jump_ts=0.25!
    assert float(ad1.t1_next) == 0.25
    assert bool(ad1.hit_jump)

    # Crossing jump_ts=0.25 must set made_jump=True and reset PID error history to 1.0!
    ad2 = pid.adapt_step_size(
        ad1.t0_next,
        ad1.t1_next,
        y,
        y,
        small_err,
        ad1.controller_state,
        error_order=5,
        t_final=1.0,
    )
    assert bool(ad2.keep_step) and bool(ad2.made_jump)
    assert float(ad2.controller_state.prev_error) == 1.0
    assert float(ad2.controller_state.prev_prev_error) == 1.0
    assert float(ad2.t0_next) == 0.25 and float(ad2.t1_next) > 0.25

    # Zero error must NOT produce NaN (0 * inf guard!).
    ad_zero = pid.adapt_step_size(
        ad2.t0_next,
        ad2.t1_next,
        y,
        y,
        jnp.zeros_like(y),
        ad2.controller_state,
        error_order=5,
        t_final=1.0,
    )
    assert bool(ad_zero.keep_step) and jnp.isfinite(ad_zero.t1_next)

    # Nonlinear failure shrinks step by nonlinear_shrink without accepting.
    ad_nl = pid.adapt_step_size(
        0.25,
        0.45,
        y,
        y,
        small_err,
        ad2.controller_state,
        error_order=5,
        t_final=1.0,
        nonlinear_failed=True,
    )
    assert not bool(ad_nl.keep_step)
    assert np.isclose(float(ad_nl.t1_next - ad_nl.t0_next), 0.1, atol=1e-14)

    # DT_MIN_REACHED when force_dtmin=False and huge error shrinks below dtmin.
    huge_err = jnp.asarray([1e6, 1e6], dtype=jnp.float64)
    ad_min = pid.adapt_step_size(
        0.25,
        0.251,
        y,
        y,
        huge_err,
        ad2.controller_state,
        error_order=5,
        t_final=1.0,
    )
    assert not bool(ad_min.keep_step)
    assert int(ad_min.status) == int(TemporalStatus.DT_MIN_REACHED)

    # Frozen-schedule stop_gradient: gradient of t1_next wrt error must be zero.
    def next_t1_from_err(err_val: Array) -> Array:
        return pid.adapt_step_size(
            0.0,
            0.12,
            y,
            y,
            err_val,
            prop.controller_state,
            error_order=5,
            t_final=1.0,
        ).t1_next

    grad_err = jax.grad(next_t1_from_err)(jnp.asarray([1e-5, 2e-5], dtype=jnp.float64))
    assert np.all(np.asarray(grad_err) == 0.0)

    # ClipStepSizeController wrapping PIDController without internal targets.
    base_pid = PIDController(rtol=1e-4, atol=1e-6, pcoeff=0.4, icoeff=0.3)
    clipped = ClipStepSizeController(base_pid, step_ts=[0.15], jump_ts=[0.3])
    require_parameter_roles(clipped, context="clip-controller")
    assert clipped.is_adaptive
    cp = clipped.init(0.0, 1.0, y, 0.25)
    assert float(cp.t1) == 0.15 and not bool(cp.hit_jump)
    cad = clipped.adapt_step_size(
        0.0, cp.t1, y, y, small_err, cp.controller_state, error_order=5, t_final=1.0
    )
    assert float(cad.t1_next) == 0.3 and bool(cad.hit_jump)


# ---------------------------------------------------------------------------
# 5. Stiff Implicit Stage Solver: 1-Iter Linear, Complex, 3-Tier Reuse, Vmap & IFT AD
# ---------------------------------------------------------------------------


def test_stage_solver_linear_one_iteration_convergence() -> None:
    # Stiff linear system f(y) = A y with eigenvalues -1 and -1e4.
    a_mat = jnp.asarray([[-1.0, 0.5], [0.0, -1e4]], dtype=jnp.float64)

    def f_imp(_t: Array, y: Array, mat: Array) -> Array:
        return mat @ y

    y_part = jnp.asarray([1.0, -2.0], dtype=jnp.float64)
    k_pred = jnp.zeros_like(y_part)
    h = jnp.asarray(0.5, dtype=jnp.float64)
    a_ii = jnp.asarray(0.435866521508459, dtype=jnp.float64)

    res = jax.jit(
        lambda: solve_implicit_stage(f_imp, 0.5, y_part, k_pred, h, a_ii, a_mat)
    )()
    assert int(res.status) == int(TemporalStatus.SUCCESS)
    assert int(res.iterations) == 1
    assert int(res.jacobian_evals) == 1
    assert int(res.lu_factorizations) == 1
    # Verify exact linear solution (I - h * a_ii * A) k = h * A y_part.
    expected_k = jnp.linalg.solve(
        jnp.eye(2, dtype=jnp.float64) - (h * a_ii) * a_mat,
        h * (a_mat @ y_part),
    )
    assert np.allclose(res.k, expected_k, rtol=1e-12, atol=1e-12)


def test_unrolled_stage_reports_exhausted_newton_budget() -> None:
    y = jnp.asarray(1.0, dtype=jnp.float64)
    out = solve_implicit_stage(
        lambda t, state, args: -(state**3),
        1.0,
        y,
        jnp.zeros_like(y),
        1.0,
        1.0,
        None,
        policy=ImplicitStagePolicy(differentiation_mode="unrolled", max_newton_steps=1),
    )
    assert int(out.status) == int(TemporalStatus.NONLINEAR_SOLVE_FAILED)


def test_implicit_stage_rejects_nonfinite_rhs_after_small_correction() -> None:
    def drift(t: Array, y: Array, args: None) -> Array:
        del t, args
        return jnp.where(y < 0.0, jnp.nan, 1e8 * y + 0.02)

    y = jnp.asarray(1e-9, dtype=jnp.float64)
    out = solve_implicit_stage(
        drift,
        1.0,
        y,
        jnp.zeros_like(y),
        1.0,
        1.0,
        None,
        policy=ImplicitStagePolicy(atol=0.01),
    )
    assert int(out.status) == int(TemporalStatus.NONFINITE_STATE)


def test_integer_stage_step_preserves_fractional_diagonal() -> None:
    y = jnp.asarray(1.0, dtype=jnp.float64)
    out = solve_implicit_stage(
        lambda t, state, args: -state, 1.0, y, jnp.zeros_like(y), 1, 0.5, None
    )
    assert int(out.status) == int(TemporalStatus.SUCCESS)
    np.testing.assert_allclose(out.y_stage, 2.0 / 3.0, rtol=1e-14)


def test_stage_solver_nonlinear_real_complex_holomorphic_and_pytree() -> None:
    h = jnp.asarray(0.1, dtype=jnp.float64)
    a_ii = jnp.asarray(0.25, dtype=jnp.float64)

    # 1. Non-holomorphic complex Ginzburg-Landau / NLS: f(u) = -10 u - 2 |u|^2 u + 0.5j conj(u).
    def f_nonholo(_t: Array, u: Array, _args: Any) -> Array:
        return -10.0 * u - 2.0 * (jnp.abs(u) ** 2) * u + 0.5j * jnp.conj(u)

    u0 = jnp.asarray([0.8 + 0.4j, -0.5 + 0.6j], dtype=jnp.complex128)
    res_nh = solve_implicit_stage(
        f_nonholo,
        0.1,
        u0,
        jnp.zeros_like(u0),
        h,
        a_ii,
        None,
        policy=ImplicitStagePolicy(complex_jacobian="real_split", rtol=1e-10, atol=1e-12),
    )
    assert int(res_nh.status) == int(TemporalStatus.SUCCESS)
    residual_nh = res_nh.k - h * f_nonholo(jnp.asarray(0.1), res_nh.y_stage, None)
    assert float(jnp.max(jnp.abs(residual_nh))) < 1e-11

    # 2. Holomorphic complex Schrodinger: f(psi) = -1j * H @ psi.
    hamiltonian = jnp.asarray(
        [[2.0, 0.5 - 0.2j], [0.5 + 0.2j, -3.0]], dtype=jnp.complex128
    )

    def f_holo(_t: Array, psi: Array, h_mat: Array) -> Array:
        return -1j * (h_mat @ psi)

    psi0 = jnp.asarray([1.0 + 0.0j, 0.0 + 1.0j], dtype=jnp.complex128) / jnp.sqrt(2.0)
    res_h = solve_implicit_stage(
        f_holo,
        0.1,
        psi0,
        jnp.zeros_like(psi0),
        h,
        a_ii,
        hamiltonian,
        policy=ImplicitStagePolicy(
            complex_jacobian="holomorphic", rtol=1e-10, atol=1e-12
        ),
    )
    assert int(res_h.status) == int(TemporalStatus.SUCCESS)
    assert int(res_h.iterations) == 1
    residual_h = res_h.k - h * f_holo(jnp.asarray(0.1), res_h.y_stage, hamiltonian)
    assert float(jnp.max(jnp.abs(residual_h))) < 1e-13

    # 3. Mixed real + complex PyTree state under real_split.
    def f_tree(_t: Array, s: dict[str, Array], _args: Any) -> dict[str, Array]:
        return {
            "real": -50.0 * s["real"] - s["real"] ** 3 + jnp.real(s["cplx"]),
            "cplx": -5.0 * s["cplx"] - (jnp.abs(s["cplx"]) ** 2) * s["cplx"] + s["real"],
        }

    s0 = {
        "real": jnp.asarray([0.5, -0.3], dtype=jnp.float64),
        "cplx": jnp.asarray([0.4 + 0.2j, -0.1 + 0.5j], dtype=jnp.complex128),
    }
    res_t = solve_implicit_stage(
        f_tree,
        0.1,
        s0,
        jax.tree.map(jnp.zeros_like, s0),
        h,
        a_ii,
        None,
        policy=ImplicitStagePolicy(complex_jacobian="real_split", rtol=1e-10, atol=1e-12),
    )
    assert int(res_t.status) == int(TemporalStatus.SUCCESS)
    ft_val = f_tree(jnp.asarray(0.1), res_t.y_stage, None)
    assert float(jnp.max(jnp.abs(res_t.k["real"] - h * ft_val["real"]))) < 1e-11
    assert float(jnp.max(jnp.abs(res_t.k["cplx"] - h * ft_val["cplx"]))) < 1e-11


def test_stage_solver_three_tier_reuse_and_stale_retry() -> None:
    def f_nl(_t: Array, y: Array, _args: Any) -> Array:
        return -20.0 * y - 5.0 * (y**3)

    reuse = StageJacobianReusePolicy(
        reuse_across_steps=True,
        max_jacobian_age=3,
        factor_step_ratio_tol=0.2,
        rate_refresh_threshold=0.5,
        retry_on_stale_failure=True,
    )
    policy = ImplicitStagePolicy(reuse_policy=reuse, rtol=1e-8, atol=1e-10)
    y0 = jnp.asarray([0.6, -0.4], dtype=jnp.float64)
    k0 = jnp.zeros_like(y0)
    cache = init_stage_cache(y0, policy)

    # Call 1 (cold cache) -> Tier 2: 1 jac, 1 LU.
    r1 = solve_implicit_stage(
        f_nl, 0.1, y0, k0, 0.1, 1.0 / 6.0, None, cache=cache, policy=policy
    )
    assert int(r1.status) == int(TemporalStatus.SUCCESS)
    assert int(r1.reuse_tier) == 2
    assert int(r1.jacobian_evals) == 1 and int(r1.lu_factorizations) == 1
    assert int(r1.stale_retries) == 0

    # Call 2 (same h*a_ii, fresh cache) -> Tier 0: 0 jac, 0 LU!
    r2 = solve_implicit_stage(
        f_nl,
        0.2,
        y0 * 0.99,
        k0,
        0.1,
        1.0 / 6.0,
        None,
        cache=r1.cache,
        policy=policy,
        new_step=False,
    )
    assert int(r2.status) == int(TemporalStatus.SUCCESS)
    assert int(r2.reuse_tier) == 0
    assert int(r2.jacobian_evals) == 0 and int(r2.lu_factorizations) == 0

    # Call 3 (Sil3 varying diagonal 1/6 -> 1/3, >20% change) -> Tier 1: 0 jac, 1 LU!
    r3 = solve_implicit_stage(
        f_nl,
        0.3,
        y0 * 0.99,
        k0,
        0.1,
        1.0 / 3.0,
        None,
        cache=r2.cache,
        policy=policy,
        new_step=False,
    )
    assert int(r3.status) == int(TemporalStatus.SUCCESS)
    assert int(r3.reuse_tier) == 1
    assert int(r3.jacobian_evals) == 0 and int(r3.lu_factorizations) == 1

    # Poison cache with completely wrong Jacobian so Tier 0 diverges -> triggers in-place stale retry!
    bad_jac = jnp.asarray([[500.0, 0.0], [0.0, 500.0]], dtype=jnp.float64)
    space = ArraySpace((2,), dtype=jnp.float64)
    from phydrax.linalg import DenseLinearOperator, FactorizationPolicy, factorize

    bad_fac = factorize(
        DenseLinearOperator(
            jnp.eye(2) - (0.1 / 3.0) * bad_jac, source=space, target=space
        ),
        FactorizationPolicy("lu"),
    )
    poisoned_cache = type(r3.cache)(
        jacobian=bad_jac,
        prepared_factor=bad_fac,
        factor_h_gamma=r3.cache.factor_h_gamma,
        age=jnp.asarray(0, dtype=jnp.int32),
        last_rate=jnp.asarray(0.0, dtype=jnp.float64),
        valid=jnp.asarray(True, dtype=jnp.bool_),
        jac_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    r4 = solve_implicit_stage(
        f_nl, 0.4, y0, k0, 0.1, 1.0 / 3.0, None, cache=poisoned_cache, policy=policy
    )
    assert int(r4.status) == int(TemporalStatus.SUCCESS)
    assert int(r4.stale_retries) == 1
    assert int(r4.jacobian_evals) == 1
    assert int(r4.reuse_tier) == 2
    res4 = r4.k - 0.1 * f_nl(jnp.asarray(0.4), r4.y_stage, None)
    assert float(jnp.max(jnp.abs(res4))) < 1e-8


def test_stage_solver_krylov_path_and_vmap_stiff_batch() -> None:
    def f_stiff(_t: Array, y: Array, rate: Array) -> Array:
        return -rate * y - 2.0 * (y**3)

    # 1. Matrix-free Krylov path (explicit GMRES policy + dense_threshold=1).
    krylov_policy = ImplicitStagePolicy(
        linear_policy=LinearSolvePolicy(GMRES(restart=10)),
        dense_threshold=1,
        rtol=1e-9,
        atol=1e-11,
    )
    y0 = jnp.asarray([1.0, -0.5, 0.25, -0.75], dtype=jnp.float64)
    rk = jax.jit(
        lambda: solve_implicit_stage(
            f_stiff,
            0.1,
            y0,
            jnp.zeros_like(y0),
            0.2,
            0.5,
            jnp.asarray(50.0),
            policy=krylov_policy,
        )
    )()
    assert int(rk.status) == int(TemporalStatus.SUCCESS)
    assert int(rk.lu_factorizations) == 0 and int(rk.jacobian_evals) == 0
    assert rk.cache.jacobian is None and rk.cache.prepared_factor is None
    res_k = rk.k - 0.2 * f_stiff(jnp.asarray(0.1), rk.y_stage, jnp.asarray(50.0))
    assert float(jnp.max(jnp.abs(res_k))) < 1e-9

    # 2. Batched jax.vmap over N=16 heterogeneous stiff systems!
    batch_rates = jnp.geomspace(1.0, 1e4, 16, dtype=jnp.float64)
    batch_y0 = jnp.stack(
        [
            jnp.asarray([1.0 + 0.05 * i, -0.5 - 0.02 * i], dtype=jnp.float64)
            for i in range(16)
        ]
    )
    policy = ImplicitStagePolicy(max_newton_steps=16, rtol=1e-10, atol=1e-12)

    @jax.jit
    def solve_batch(ys: Array, rates: Array) -> tuple[Array, Array]:
        def one(y: Array, rate: Array) -> tuple[Array, Array]:
            out = solve_implicit_stage(
                f_stiff,
                0.1,
                y,
                jnp.zeros_like(y),
                0.1,
                0.435866521508459,
                rate,
                policy=policy,
            )
            return out.y_stage, out.status

        return jax.vmap(one)(ys, rates)

    y_stages, statuses = solve_batch(batch_y0, batch_rates)
    assert y_stages.shape == (16, 2)
    assert np.all(np.asarray(statuses) == int(TemporalStatus.SUCCESS))
    # Verify every batch member satisfies the implicit stage equation!
    h_gamma = 0.1 * 0.435866521508459
    residuals = (y_stages - batch_y0) - h_gamma * jax.vmap(
        lambda y, r: f_stiff(jnp.asarray(0.1), y, r)
    )(y_stages, batch_rates)
    assert float(jnp.max(jnp.abs(residuals))) < 1e-10


@pytest.mark.parametrize(
    "route",
    ("lu-preconditioned-gmres", "dense-lu", "krylov"),
)
def test_stage_solver_ift_reverse_forward_and_vmap_grad_vs_fd(
    route: StageDerivativeRoute,
) -> None:
    def f_nl(_t: Array, y: Array, params: tuple[Array, Array]) -> Array:
        alpha, beta = params
        return -alpha * y - beta * (y**3)

    policy = ImplicitStagePolicy(
        differentiation_mode="implicit",
        derivative_route=route,
        max_newton_steps=30,
        rtol=1e-12,
        atol=1e-14,
        kappa=1e-3,
    )
    y0 = jnp.asarray([1.1, -0.7, 0.4], dtype=jnp.float64)
    h = jnp.asarray(0.25, dtype=jnp.float64)
    a_ii = jnp.asarray(0.5, dtype=jnp.float64)

    def loss(alpha: Array, beta: Array, y_in: Array) -> Array:
        out = solve_implicit_stage(
            f_nl, 0.25, y_in, jnp.zeros_like(y_in), h, a_ii, (alpha, beta), policy=policy
        )
        return jnp.sum(out.y_stage**2)

    alpha0 = jnp.asarray(8.0, dtype=jnp.float64)
    beta0 = jnp.asarray(3.0, dtype=jnp.float64)
    primal = solve_implicit_stage(
        f_nl, 0.25, y0, jnp.zeros_like(y0), h, a_ii, (alpha0, beta0), policy=policy
    )
    assert int(primal.status) == int(TemporalStatus.SUCCESS)
    primal_res = primal.k - h * f_nl(jnp.asarray(0.25), primal.y_stage, (alpha0, beta0))
    assert float(jnp.max(jnp.abs(primal_res))) < 1e-12
    eps = 1e-6
    fd_alpha = (loss(alpha0 + eps, beta0, y0) - loss(alpha0 - eps, beta0, y0)) / (
        2.0 * eps
    )
    fd_beta = (loss(alpha0, beta0 + eps, y0) - loss(alpha0, beta0 - eps, y0)) / (
        2.0 * eps
    )

    ga, gb, gy = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(alpha0, beta0, y0)
    _, jvp_alpha = jax.jit(
        lambda: jax.jvp(lambda a: loss(a, beta0, y0), (alpha0,), (jnp.asarray(1.0),))
    )()
    assert abs(float(ga - fd_alpha)) < 1e-7
    assert abs(float(gb - fd_beta)) < 1e-7
    assert abs(float(jvp_alpha - ga)) < 1e-11
    assert jnp.all(jnp.isfinite(gy))

    # vmap(grad) across batch of parameters!
    alphas = jnp.asarray([2.0, 5.0, 12.0, 25.0], dtype=jnp.float64)
    vga = jax.jit(jax.vmap(lambda a: jax.grad(lambda aa: loss(aa, beta0, y0))(a)))(alphas)
    assert vga.shape == (4,) and jnp.all(jnp.isfinite(vga))


def test_stage_ift_does_not_return_failed_krylov_iterate() -> None:
    # A 90-degree rotation has zero projection onto the initial residual, so
    # GMRES(1) stagnates on the derivative system although the root is regular.
    rotation = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    seed = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    y = jnp.zeros_like(seed)

    def drift(t: Array, state: Array, forcing: Array) -> Array:
        del t
        return state - rotation @ state + forcing * seed

    def solve(forcing: Array, policy: ImplicitStagePolicy) -> Array:
        return solve_implicit_stage(drift, 1.0, y, y, 1.0, 1.0, forcing, policy=policy).k

    parameter = jnp.float64(0.0)
    stalled = ImplicitStagePolicy(
        linear_policy=LinearSolvePolicy(GMRES(restart=1, stagnation_iterations=1)),
        derivative_route="krylov",
    )
    reference = ImplicitStagePolicy(derivative_route="dense-lu")
    value, tangent = jax.jvp(
        lambda a: solve(a, stalled), (parameter,), (jnp.float64(1.0),)
    )
    _, exact_tangent = jax.jvp(
        lambda a: solve(a, reference), (parameter,), (jnp.float64(1.0),)
    )
    np.testing.assert_array_equal(value, y)
    np.testing.assert_array_equal(exact_tangent, [0.0, -1.0])
    assert bool(jnp.all(jnp.isnan(tangent)))


def test_stage_solver_complex_and_unrolled_ad_vs_fd() -> None:
    h = jnp.asarray(0.2, dtype=jnp.float64)
    a_ii = jnp.asarray(0.5, dtype=jnp.float64)

    # 1. Non-holomorphic complex IFT AD (real_split + lu-preconditioned-gmres).
    def f_nonholo(_t: Array, u: Array, alpha: Array) -> Array:
        return -alpha * u - (jnp.abs(u) ** 2) * u + 0.3j * jnp.conj(u)

    pol_nh = ImplicitStagePolicy(
        complex_jacobian="real_split",
        differentiation_mode="implicit",
        derivative_route="lu-preconditioned-gmres",
        rtol=1e-12,
        atol=1e-14,
        kappa=1e-3,
    )
    u0 = jnp.asarray([0.9 + 0.4j, -0.3 + 0.7j], dtype=jnp.complex128)
    alpha0 = jnp.asarray(4.0, dtype=jnp.float64)

    def loss_nh(a: Array) -> Array:
        out = solve_implicit_stage(
            f_nonholo, 0.2, u0, jnp.zeros_like(u0), h, a_ii, a, policy=pol_nh
        )
        return jnp.sum(jnp.abs(out.y_stage) ** 2)

    eps = 1e-6
    fd_nh = (loss_nh(alpha0 + eps) - loss_nh(alpha0 - eps)) / (2.0 * eps)
    grad_nh = jax.jit(jax.grad(loss_nh))(alpha0)
    _, jvp_nh = jax.jit(lambda: jax.jvp(loss_nh, (alpha0,), (jnp.asarray(1.0),)))()
    assert abs(float(grad_nh - fd_nh)) < 1e-7
    assert abs(float(jvp_nh - grad_nh)) < 1e-11

    # 2. Holomorphic complex IFT AD.
    def f_holo(_t: Array, psi: Array, omega: Array) -> Array:
        return (-1j * omega - 0.5) * psi - 0.2 * (psi**2)

    pol_h = ImplicitStagePolicy(
        complex_jacobian="holomorphic",
        differentiation_mode="implicit",
        derivative_route="lu-preconditioned-gmres",
        rtol=1e-12,
        atol=1e-14,
        kappa=1e-3,
    )
    psi0 = jnp.asarray([0.6 + 0.3j, -0.2 + 0.5j], dtype=jnp.complex128)
    omega0 = jnp.asarray(2.5, dtype=jnp.float64)

    def loss_h(w: Array) -> Array:
        out = solve_implicit_stage(
            f_holo, 0.2, psi0, jnp.zeros_like(psi0), h, a_ii, w, policy=pol_h
        )
        return jnp.sum(jnp.abs(out.y_stage) ** 2)

    fd_h = (loss_h(omega0 + eps) - loss_h(omega0 - eps)) / (2.0 * eps)
    grad_h = jax.jit(jax.grad(loss_h))(omega0)
    _, jvp_h = jax.jit(lambda: jax.jvp(loss_h, (omega0,), (jnp.asarray(1.0),)))()
    assert abs(float(grad_h - fd_h)) < 1e-7
    assert abs(float(jvp_h - grad_h)) < 1e-11

    # 3. Unrolled opt-in differentiation mode matches IFT derivative!
    pol_unroll = ImplicitStagePolicy(
        complex_jacobian="real_split",
        differentiation_mode="unrolled",
        max_newton_steps=10,
    )

    def loss_unroll(a: Array) -> Array:
        out = solve_implicit_stage(
            f_nonholo, 0.2, u0, jnp.zeros_like(u0), h, a_ii, a, policy=pol_unroll
        )
        return jnp.sum(jnp.abs(out.y_stage) ** 2)

    grad_unroll = jax.jit(jax.grad(loss_unroll))(alpha0)
    assert abs(float(grad_unroll - grad_nh)) < 1e-9

    # 4. Stale-cache Tier-0 primal + lu-preconditioned-gmres IFT still computes exact root derivative!
    def f_stale(_t: Array, y: Array, alpha: Array) -> Array:
        return -alpha * y - 2.0 * (y**3)

    stale_policy = ImplicitStagePolicy(
        differentiation_mode="implicit",
        derivative_route="lu-preconditioned-gmres",
        max_newton_steps=30,
        rtol=1e-12,
        atol=1e-14,
        kappa=1e-3,
    )
    y_init = jnp.asarray([0.8, -0.6], dtype=jnp.float64)
    seed = solve_implicit_stage(
        f_stale,
        0.1,
        y_init * 0.7,
        jnp.zeros_like(y_init),
        h,
        a_ii,
        jnp.asarray(5.5, dtype=jnp.float64),
        policy=stale_policy,
    )
    stale_cache = seed.cache

    def loss_stale(a: Array) -> Array:
        out = solve_implicit_stage(
            f_stale,
            0.2,
            y_init,
            jnp.zeros_like(y_init),
            h,
            a_ii,
            a,
            cache=stale_cache,
            policy=stale_policy,
            new_step=False,
        )
        return jnp.sum(out.y_stage**2)

    a_test = jnp.asarray(6.0, dtype=jnp.float64)
    primal_stale = solve_implicit_stage(
        f_stale,
        0.2,
        y_init,
        jnp.zeros_like(y_init),
        h,
        a_ii,
        a_test,
        cache=stale_cache,
        policy=stale_policy,
        new_step=False,
    )
    assert int(primal_stale.status) == int(TemporalStatus.SUCCESS)
    assert int(primal_stale.reuse_tier) == 0
    fd_stale = (loss_stale(a_test + eps) - loss_stale(a_test - eps)) / (2.0 * eps)
    grad_stale = jax.jit(jax.grad(loss_stale))(a_test)
    assert abs(float(grad_stale - fd_stale)) < 1e-7


@pytest.mark.strict_jax
def test_controllers_clear_made_jump_after_accepted_non_jump_step() -> None:
    y = jnp.asarray([1.0], dtype=jnp.float64)
    tiny_err = jnp.asarray([1e-12], dtype=jnp.float64)
    huge_err = jnp.asarray([1e3], dtype=jnp.float64)
    rhs = lambda _t, state, _a: -state

    controllers: tuple[tuple[str, Any], ...] = (
        ("constant", ConstantStepSize(jump_ts=(0.1,))),
        ("step_to", StepTo(ts=(0.0, 0.1, 0.3, 0.5), jump_ts=(0.1,))),
        ("pid", PIDController(rtol=1e-6, atol=1e-8, jump_ts=(0.1,))),
        (
            "clip",
            ClipStepSizeController(
                PIDController(rtol=1e-6, atol=1e-8, dtmax=0.2),
                jump_ts=(0.1,),
            ),
        ),
        (
            "dynamic",
            DynamicBreakpointController(
                PIDController(rtol=1e-6, atol=1e-8, dtmax=0.2),
                jump_ts=jnp.asarray([0.1], dtype=jnp.float64),
            ),
        ),
    )
    for label, ctrl in controllers:
        proposal = ctrl.init(
            0.0, 0.5, y, 0.2, rhs=rhs, order=5, decision_dtype=jnp.float64
        )
        assert np.isclose(float(proposal.t1), 0.1, atol=1e-14), label
        # Step 1 accepts on the jump target t=0.1 -> made_jump must become True.
        step1 = ctrl.adapt_step_size(
            0.0,
            proposal.t1,
            y,
            y,
            tiny_err,
            proposal.controller_state,
            error_order=5,
            t_final=0.5,
            made_jump=jnp.asarray(False, dtype=jnp.bool_),
            decision_dtype=jnp.float64,
        )
        assert bool(step1.keep_step), label
        assert bool(step1.made_jump), label

        # On adaptive controllers, a rejected step right after a jump MUST preserve made_jump=True.
        if ctrl.is_adaptive:
            rej = ctrl.adapt_step_size(
                step1.t0_next,
                step1.t1_next,
                y,
                y,
                huge_err,
                step1.controller_state,
                error_order=5,
                t_final=0.5,
                made_jump=step1.made_jump,
                decision_dtype=jnp.float64,
            )
            assert not bool(rej.keep_step), label
            assert bool(rej.made_jump), label

        # Step 2 accepts a non-jump step -> made_jump MUST clear back to False!
        step2 = ctrl.adapt_step_size(
            step1.t0_next,
            step1.t1_next,
            y,
            y,
            tiny_err,
            step1.controller_state,
            error_order=5,
            t_final=0.5,
            made_jump=step1.made_jump,
            decision_dtype=jnp.float64,
        )
        assert bool(step2.keep_step), label
        assert not bool(step2.made_jump), label


@pytest.mark.strict_jax
def test_pid_controller_retries_at_dtmin_before_reporting_dt_min_reached() -> None:
    y = jnp.asarray([1.0], dtype=jnp.float64)
    huge_err = jnp.asarray([1e6], dtype=jnp.float64)
    ctrl = PIDController(rtol=1e-6, atol=1e-8, dtmin=0.01, force_dtmin=False)
    proposal = ctrl.init(
        0.0,
        1.0,
        y,
        0.04,
        rhs=lambda _t, state, _a: -state,
        order=5,
        decision_dtype=jnp.float64,
    )
    assert np.isclose(float(proposal.t1), 0.04, atol=1e-14)

    # Rejection from dt=0.04 with factormin=0.2 proposes 0.008 < dtmin=0.01:
    # must clamp retry step to dtmin=0.01 (SUCCESS), NOT abort prematurely.
    retry = ctrl.adapt_step_size(
        0.0,
        proposal.t1,
        y,
        y,
        huge_err,
        proposal.controller_state,
        error_order=5,
        t_final=1.0,
        made_jump=jnp.asarray(False, dtype=jnp.bool_),
        decision_dtype=jnp.float64,
    )
    assert not bool(retry.keep_step)
    assert int(retry.status) == int(TemporalStatus.SUCCESS)
    assert np.isclose(float(retry.t1_next - retry.t0_next), 0.01, rtol=1e-12)

    # Rejecting a step actually taken at dtmin MUST report DT_MIN_REACHED.
    abort = ctrl.adapt_step_size(
        retry.t0_next,
        retry.t1_next,
        y,
        y,
        huge_err,
        retry.controller_state,
        error_order=5,
        t_final=1.0,
        made_jump=retry.made_jump,
        decision_dtype=jnp.float64,
    )
    assert not bool(abort.keep_step)
    assert int(abort.status) == int(TemporalStatus.DT_MIN_REACHED)


@pytest.mark.strict_jax
def test_dynamic_breakpoint_controller_roles_and_zero_segment_dense_interpolation() -> (
    None
):
    ctrl = DynamicBreakpointController(
        PIDController(rtol=1e-6, atol=1e-8),
        jump_ts=jnp.asarray([0.25, 0.75], dtype=jnp.float64),
    )
    require_parameter_roles(ctrl, context="dynamic-breakpoint-test")

    # Zero-segment (t0 == t1) NativeDenseInterpolation with explicit initial_state
    knots = jnp.asarray([1.5, 1.5, 1.5], dtype=jnp.float64)
    st0 = jnp.asarray([1.5, 1.5], dtype=jnp.float64)
    st1 = jnp.asarray([1.5, 1.5], dtype=jnp.float64)
    y_init = jnp.asarray([2.5, -1.25], dtype=jnp.float64)
    local_zeros = (
        jnp.zeros((2, 2), dtype=jnp.float64),
        jnp.zeros((2, 2), dtype=jnp.float64),
    )
    dense_zero = NativeDenseInterpolation(
        knots,
        st0,
        st1,
        local_zeros,
        jnp.asarray(0, dtype=jnp.int32),
        LocalLinearInterpolation,
        initial_state=y_init,
    )
    assert np.allclose(dense_zero.evaluate(1.5), y_init, atol=1e-15)
    assert np.allclose(dense_zero.derivative(1.5), jnp.zeros_like(y_init), atol=1e-15)
    assert np.allclose(
        dense_zero.evaluate(jnp.asarray([1.5, 1.5], dtype=jnp.float64)),
        jnp.stack((y_init, y_init)),
        atol=1e-15,
    )
