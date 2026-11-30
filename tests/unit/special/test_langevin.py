from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from jax import Array

import phydrax as phx


def _mp_langevin(x: float) -> float:
    with mp.workdps(50):
        z = mp.mpf(x)
        if z == 0:
            return 0.0
        return float(mp.coth(z) - mp.mpf(1) / z)


def _mp_langevin_lambert_cf(x: float, depth: int = 40) -> float:
    """Independent Lambert continued-fraction oracle for L(x)."""
    with mp.workdps(50):
        z = mp.mpf(x)
        if z == 0:
            return 0.0
        z2 = z * z
        acc = mp.mpf(0)
        for k in range(depth, 1, -1):
            acc = z2 / (mp.mpf(2 * k + 1) + acc)
        return float(z / (mp.mpf(3) + acc))


def _mp_langevin_derivative(x: float) -> float:
    with mp.workdps(50):
        z = mp.mpf(x)
        if z == 0:
            return float(mp.mpf(1) / mp.mpf(3))
        csch = mp.mpf(1) / mp.sinh(z)
        return float(mp.mpf(1) / (z * z) - csch * csch)


def _mp_langevin_second_derivative(x: float) -> float:
    with mp.workdps(50):
        z = mp.mpf(x)
        if z == 0:
            return 0.0
        csch = mp.mpf(1) / mp.sinh(z)
        return float(mp.mpf(2) * mp.coth(z) * csch * csch - mp.mpf(2) / (z * z * z))


def _mp_langevin_third_derivative(x: float) -> float:
    with mp.workdps(50):
        z = mp.mpf(x)
        if z == 0:
            return float(mp.mpf(-2) / mp.mpf(15))
        csch2 = mp.mpf(1) / (mp.sinh(z) ** 2)
        coth = mp.coth(z)
        return float(
            mp.mpf(-2) * csch2 * csch2
            - mp.mpf(4) * coth * coth * csch2
            + mp.mpf(6) / (z**4)
        )


def _mp_inverse_langevin(y: float) -> float:
    with mp.workdps(50):
        target = mp.mpf(y)
        if target == 0:
            return 0.0
        sign = mp.mpf(-1) if target < 0 else mp.mpf(1)
        abs_y = abs(target)
        if abs_y > mp.mpf("0.99999"):
            return float(sign / (mp.mpf(1) - abs_y))
        y_f = float(abs_y)
        seed = (
            y_f * (3.0 - 2.6 * y_f + 0.7 * y_f * y_f) / ((1.0 - y_f) * (1.0 + 0.1 * y_f))
        )
        root = mp.findroot(lambda t: mp.coth(t) - mp.mpf(1) / t - abs_y, mp.mpf(seed))
        return float(sign * root)


def _forward_derivatives_1_2_3(
    fn: Callable[[Array], Array], x: Array
) -> tuple[Array, Array, Array]:
    one = jnp.ones_like(x)
    d1 = lambda t: jax.jvp(fn, (t,), (one,))[1]
    d2 = lambda t: jax.jvp(d1, (t,), (one,))[1]
    d3 = lambda t: jax.jvp(d2, (t,), (one,))[1]
    return d1(x), d2(x), d3(x)


def _reverse_derivatives_1_2_3(
    fn: Callable[[Array], Array], x: Array
) -> tuple[Array, Array, Array]:
    g1 = jax.grad(fn)
    g2 = jax.grad(g1)
    g3 = jax.grad(g2)
    return g1(x), g2(x), g3(x)


@pytest.mark.strict_jax
def test_langevin_and_derivative_against_mpmath_and_lambert_cf_float64() -> None:
    points = np.asarray(
        [
            -1000.0,
            -100.0,
            -10.0,
            -2.5,
            -0.7 - 1e-12,
            -0.7,
            -0.7 + 1e-12,
            -0.1 - 1e-12,
            -0.1,
            -0.1 + 1e-12,
            -1e-6,
            -1e-12,
            0.0,
            1e-12,
            1e-6,
            0.1 - 1e-12,
            0.1,
            0.1 + 1e-12,
            0.7 - 1e-12,
            0.7,
            0.7 + 1e-12,
            2.5,
            10.0,
            100.0,
            1000.0,
        ],
        dtype=np.float64,
    )
    x = jnp.asarray(points, dtype=jnp.float64)
    actual_l = np.asarray(phx.special.langevin(x))
    actual_d = np.asarray(phx.special.langevin_derivative(x))

    expected_l = np.asarray([_mp_langevin(float(v)) for v in points], dtype=np.float64)
    expected_d = np.asarray(
        [_mp_langevin_derivative(float(v)) for v in points], dtype=np.float64
    )

    np.testing.assert_allclose(actual_l, expected_l, rtol=5e-15, atol=0.0)
    np.testing.assert_allclose(actual_d, expected_d, rtol=5e-15, atol=0.0)

    # Cross-check small/moderate points with Lambert's continued fraction oracle.
    cf_points = np.asarray(
        [-5.0, -1.0, -0.7, -0.1, -1e-4, 0.0, 1e-4, 0.1, 0.7, 1.0, 5.0],
        dtype=np.float64,
    )
    cf_expected = np.asarray(
        [_mp_langevin_lambert_cf(float(v)) for v in cf_points], dtype=np.float64
    )
    cf_actual = np.asarray(
        phx.special.langevin(jnp.asarray(cf_points, dtype=jnp.float64))
    )
    np.testing.assert_allclose(cf_actual, cf_expected, rtol=5e-15, atol=0.0)


@pytest.mark.strict_jax
def test_langevin_and_derivative_float32_no_overflow_and_accuracy() -> None:
    points = np.asarray(
        [
            -1000.0,
            -100.0,
            -10.0,
            -1.5,
            -0.7,
            -0.1,
            -1e-4,
            0.0,
            1e-4,
            0.1,
            0.7,
            1.5,
            10.0,
            100.0,
            1000.0,
        ],
        dtype=np.float32,
    )
    x = jnp.asarray(points, dtype=jnp.float32)
    actual_l = phx.special.langevin(x)
    actual_d = phx.special.langevin_derivative(x)

    assert actual_l.dtype == jnp.float32
    assert actual_d.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(actual_l)))
    assert np.all(np.isfinite(np.asarray(actual_d)))

    expected_l = np.asarray([_mp_langevin(float(v)) for v in points], dtype=np.float32)
    expected_d = np.asarray(
        [_mp_langevin_derivative(float(v)) for v in points], dtype=np.float32
    )
    np.testing.assert_allclose(np.asarray(actual_l), expected_l, rtol=2e-6, atol=0.0)
    np.testing.assert_allclose(np.asarray(actual_d), expected_d, rtol=2e-6, atol=0.0)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("jax_dtype", "np_dtype"),
    [(jnp.float32, np.float32), (jnp.float64, np.float64)],
    ids=["float32", "float64"],
)
def test_langevin_special_values_subnormals_and_infinities(
    jax_dtype: jnp.dtype, np_dtype: type[np.floating]
) -> None:
    subnormal = np.finfo(np_dtype).smallest_subnormal
    tiny = np.finfo(np_dtype).tiny
    small_normal = np_dtype(10.0) * tiny
    values = np.asarray(
        [
            -np.inf,
            -small_normal,
            -tiny,
            -subnormal,
            -0.0,
            0.0,
            subnormal,
            tiny,
            small_normal,
            np.inf,
            np.nan,
        ],
        dtype=np_dtype,
    )
    x = jnp.asarray(values, dtype=jax_dtype)
    l_out = np.asarray(phx.special.langevin(x))
    d_out = np.asarray(phx.special.langevin_derivative(x))

    assert l_out[0] == np_dtype(-1.0)
    assert l_out[9] == np_dtype(1.0)
    assert d_out[0] == np_dtype(0.0)
    assert d_out[9] == np_dtype(0.0)

    assert l_out[4] == np_dtype(0.0) and bool(np.signbit(l_out[4]))
    assert l_out[5] == np_dtype(0.0) and not bool(np.signbit(l_out[5]))
    assert np.all(np.isfinite(l_out[1:9]))
    assert np.all(np.isfinite(d_out[1:9]))
    # Under XLA FTZ, subnormal outputs flush to signed zero while normal outputs
    # above 3 * tiny preserve full accuracy.
    assert bool(np.signbit(l_out[2])) and bool(np.signbit(l_out[3]))
    assert not bool(np.signbit(l_out[6])) and not bool(np.signbit(l_out[7]))
    np.testing.assert_allclose(
        l_out[[1, 8]], values[[1, 8]] / np_dtype(3.0), rtol=1e-6, atol=0.0
    )
    np.testing.assert_allclose(d_out[1:9], np.full(8, np_dtype(1.0 / 3.0)), rtol=1e-6)

    assert np.isnan(l_out[10])
    assert np.isnan(d_out[10])


@pytest.mark.strict_jax
def test_langevin_exact_higher_order_ad_at_zero_and_large_x() -> None:
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    fwd_1, fwd_2, fwd_3 = _forward_derivatives_1_2_3(phx.special.langevin, zero)
    rev_1, rev_2, rev_3 = _reverse_derivatives_1_2_3(phx.special.langevin, zero)

    expected_zero = (1.0 / 3.0, 0.0, -2.0 / 15.0)
    for actual, target in zip((fwd_1, fwd_2, fwd_3), expected_zero, strict=True):
        np.testing.assert_allclose(np.asarray(actual), target, rtol=1e-15, atol=1e-15)
    for actual, target in zip((rev_1, rev_2, rev_3), expected_zero, strict=True):
        np.testing.assert_allclose(np.asarray(actual), target, rtol=1e-15, atol=1e-15)

    # Check 1st, 2nd, and 3rd derivatives across small, crossover, and large |x|.
    test_points = (-1000.0, -10.0, -0.7, -0.1, 0.1, 0.7, 10.0, 1000.0)
    for pt in test_points:
        x = jnp.asarray(pt, dtype=jnp.float64)
        f1, f2, f3 = _forward_derivatives_1_2_3(phx.special.langevin, x)
        r1, r2, r3 = _reverse_derivatives_1_2_3(phx.special.langevin, x)
        e1 = _mp_langevin_derivative(pt)
        e2 = _mp_langevin_second_derivative(pt)
        e3 = _mp_langevin_third_derivative(pt)

        for got_f, got_r, expected, rtol in (
            (f1, r1, e1, 5e-14),
            (f2, r2, e2, 5e-13),
            (f3, r3, e3, 5e-12),
        ):
            assert np.isfinite(float(got_f))
            assert np.isfinite(float(got_r))
            np.testing.assert_allclose(float(got_f), expected, rtol=rtol, atol=0.0)
            np.testing.assert_allclose(float(got_r), expected, rtol=rtol, atol=0.0)

    # Infinite arguments have exact zero 1st, 2nd, and 3rd derivatives (NaN-free).
    for inf_val in (-jnp.inf, jnp.inf):
        x_inf = jnp.asarray(inf_val, dtype=jnp.float64)
        f1, f2, f3 = _forward_derivatives_1_2_3(phx.special.langevin, x_inf)
        r1, r2, r3 = _reverse_derivatives_1_2_3(phx.special.langevin, x_inf)
        for deriv in (f1, f2, f3, r1, r2, r3):
            assert float(deriv) == 0.0

    # Direct differentiation of langevin_derivative matches L'' and L'''.
    d1_zero = jax.grad(phx.special.langevin_derivative)(zero)
    d2_zero = jax.grad(jax.grad(phx.special.langevin_derivative))(zero)
    assert float(d1_zero) == 0.0
    np.testing.assert_allclose(float(d2_zero), -2.0 / 15.0, rtol=1e-15, atol=0.0)

    # Float32 AD at 0 and 1000 must stay finite and NaN-free.
    for pt_f32 in (0.0, 1000.0, -1000.0):
        x32 = jnp.asarray(pt_f32, dtype=jnp.float32)
        f1, f2, f3 = _forward_derivatives_1_2_3(phx.special.langevin, x32)
        r1, r2, r3 = _reverse_derivatives_1_2_3(phx.special.langevin, x32)
        assert all(np.isfinite(float(v)) for v in (f1, f2, f3, r1, r2, r3))


@pytest.mark.strict_jax
def test_inverse_langevin_roundtrip_oracle_and_domain() -> None:
    x_grid = np.concatenate(
        [
            np.linspace(-50.0, -1.0, 50, dtype=np.float64),
            np.linspace(-1.0, 1.0, 41, dtype=np.float64),
            np.linspace(1.0, 50.0, 50, dtype=np.float64),
        ]
    )
    x_arr = jnp.asarray(x_grid, dtype=jnp.float64)
    y_arr = phx.special.langevin(x_arr)
    recovered = phx.special.inverse_langevin(y_arr)
    np.testing.assert_allclose(np.asarray(recovered), x_grid, rtol=5e-14, atol=1e-15)

    # Float32 roundtrip across [-50, 50].
    x32 = jnp.asarray(x_grid, dtype=jnp.float32)
    recovered32 = phx.special.inverse_langevin(phx.special.langevin(x32))
    assert recovered32.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(recovered32), np.asarray(x32), rtol=5e-5, atol=1e-6
    )

    # Independent mpmath oracle across (-1, 1) including extreme tails near +-1.
    y_oracle = np.asarray(
        [
            -(1.0 - 1e-12),
            -0.999,
            -0.9,
            -0.5,
            -0.1,
            -1e-12,
            0.0,
            1e-12,
            0.1,
            0.5,
            0.9,
            0.999,
            1.0 - 1e-12,
        ],
        dtype=np.float64,
    )
    expected_inv = np.asarray(
        [_mp_inverse_langevin(float(v)) for v in y_oracle], dtype=np.float64
    )
    actual_inv = np.asarray(
        phx.special.inverse_langevin(jnp.asarray(y_oracle, dtype=jnp.float64))
    )
    np.testing.assert_allclose(actual_inv, expected_inv, rtol=5e-15, atol=0.0)

    # Signed zero, subnormal safety, and smallest-normal exactness.
    sub = np.finfo(np.float64).smallest_subnormal
    tiny = np.finfo(np.float64).tiny
    tiny_y = jnp.asarray([-tiny, -sub, -0.0, 0.0, sub, tiny], dtype=jnp.float64)
    tiny_out = np.asarray(phx.special.inverse_langevin(tiny_y))
    assert np.all(np.isfinite(tiny_out))
    assert tiny_out[2] == 0.0 and bool(np.signbit(tiny_out[2]))
    assert tiny_out[3] == 0.0 and not bool(np.signbit(tiny_out[3]))
    assert bool(np.signbit(tiny_out[1])) and not bool(np.signbit(tiny_out[4]))
    np.testing.assert_allclose(
        tiny_out[[0, 5]], np.asarray([-3.0 * tiny, 3.0 * tiny]), rtol=1e-15, atol=0.0
    )

    # Out-of-domain |y| >= 1 and NaN return NaN.
    outside = jnp.asarray(
        [-jnp.inf, -2.0, -1.0, 1.0, 2.0, jnp.inf, jnp.nan], dtype=jnp.float64
    )
    outside_out = np.asarray(phx.special.inverse_langevin(outside))
    assert np.all(np.isnan(outside_out))

    # Iterations parameter refinement check.
    y_mid = jnp.asarray(0.75, dtype=jnp.float64)
    ref_mid = _mp_inverse_langevin(0.75)
    err_1 = abs(float(phx.special.inverse_langevin(y_mid, iterations=1)) - ref_mid)
    err_4 = abs(float(phx.special.inverse_langevin(y_mid, iterations=4)) - ref_mid)
    assert err_1 < 1e-4
    assert err_4 <= err_1
    assert err_4 < 1e-14


@pytest.mark.strict_jax
def test_inverse_langevin_higher_order_ad_and_lane_isolation() -> None:
    y0 = jnp.asarray(0.0, dtype=jnp.float64)
    f1, f2, f3 = _forward_derivatives_1_2_3(phx.special.inverse_langevin, y0)
    r1, r2, r3 = _reverse_derivatives_1_2_3(phx.special.inverse_langevin, y0)
    # L^{-1}(y) = 3 y + (9/5) y^3 + ... => f'(0)=3, f''(0)=0, f'''(0)=54/5=10.8.
    for got in ((f1, f2, f3), (r1, r2, r3)):
        np.testing.assert_allclose(float(got[0]), 3.0, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(float(got[1]), 0.0, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(float(got[2]), 10.8, rtol=1e-14, atol=0.0)

    # Interior points: exact implicit derivatives up to 3rd order.
    for y_val in (-0.95, -0.5, -0.1, 0.1, 0.5, 0.95):
        y = jnp.asarray(y_val, dtype=jnp.float64)
        x_val = float(phx.special.inverse_langevin(y))
        lp = _mp_langevin_derivative(x_val)
        lpp = _mp_langevin_second_derivative(x_val)
        lppp = _mp_langevin_third_derivative(x_val)
        expected_1 = 1.0 / lp
        expected_2 = -lpp / (lp**3)
        expected_3 = -(lppp * lp - 3.0 * lpp * lpp) / (lp**5)

        f1, f2, f3 = _forward_derivatives_1_2_3(phx.special.inverse_langevin, y)
        r1, r2, r3 = _reverse_derivatives_1_2_3(phx.special.inverse_langevin, y)
        for got_f, got_r, expected, rtol in (
            (f1, r1, expected_1, 5e-14),
            (f2, r2, expected_2, 5e-13),
            (f3, r3, expected_3, 5e-12),
        ):
            np.testing.assert_allclose(float(got_f), expected, rtol=rtol, atol=0.0)
            np.testing.assert_allclose(float(got_r), expected, rtol=rtol, atol=0.0)

    # Mixed valid/invalid batch: invalid lane returns NaN without poisoning valid lanes.
    batch = jnp.asarray([-0.5, 0.0, 0.5, 1.0, -2.0], dtype=jnp.float64)
    grads = np.asarray(jax.jit(jax.vmap(jax.grad(phx.special.inverse_langevin)))(batch))
    assert np.all(np.isfinite(grads[:3]))
    np.testing.assert_allclose(grads[1], 3.0, rtol=1e-15)
    assert np.all(np.isnan(grads[3:]))


@pytest.mark.strict_jax
def test_langevin_symbolic_zero_jit_vmap_dtype_and_errors() -> None:
    # SymbolicZero tangent path when differentiating with respect to an unrelated arg.
    assert (
        float(
            jax.grad(lambda x, y: phx.special.langevin(x) + y, argnums=1)(
                jnp.asarray(jnp.inf, dtype=jnp.float64),
                jnp.asarray(2.0, dtype=jnp.float64),
            )
        )
        == 1.0
    )
    assert (
        float(
            jax.grad(lambda x, y: phx.special.langevin_derivative(x) + y, argnums=1)(
                jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(2.0, dtype=jnp.float64)
            )
        )
        == 1.0
    )
    assert (
        float(
            jax.grad(lambda x, y: phx.special.inverse_langevin(x) + y, argnums=1)(
                jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(2.0, dtype=jnp.float64)
            )
        )
        == 1.0
    )

    # Dtype promotion and 2D shape preservation under jit and vmap.
    for fn in (
        phx.special.langevin,
        phx.special.langevin_derivative,
        phx.special.inverse_langevin,
    ):
        assert fn(jnp.asarray(0.5, dtype=jnp.float16)).dtype == jnp.float32
        assert fn(jnp.asarray(0.5, dtype=jnp.bfloat16)).dtype == jnp.float32
        assert fn(jnp.asarray(0.5, dtype=jnp.float32)).dtype == jnp.float32
        assert fn(jnp.asarray(0.5, dtype=jnp.float64)).dtype == jnp.float64
        assert fn(0).dtype == jnp.float64

        with pytest.raises(TypeError, match="does not support complex-valued inputs"):
            fn(0.5 + 0.1j)
        with pytest.raises(TypeError, match="does not support complex-valued inputs"):
            fn(jnp.asarray([0.2 + 0.0j], dtype=jnp.complex64))

    matrix = jnp.asarray([[-0.5, 0.0, 0.5], [-0.25, 0.25, 0.75]], dtype=jnp.float64)
    compiled = jax.jit(
        lambda values: (
            phx.special.langevin(values),
            phx.special.langevin_derivative(values),
            phx.special.inverse_langevin(values),
        )
    )
    l_mat, d_mat, inv_mat = compiled(matrix)
    assert l_mat.shape == matrix.shape
    assert d_mat.shape == matrix.shape
    assert inv_mat.shape == matrix.shape
    np.testing.assert_allclose(
        np.asarray(jax.vmap(phx.special.langevin)(matrix)),
        np.asarray(l_mat),
        rtol=0.0,
        atol=0.0,
    )

    # Invalid iterations validation.
    with pytest.raises(ValueError, match="iterations must be at least 1"):
        phx.special.inverse_langevin(0.5, iterations=0)
    with pytest.raises(ValueError, match="iterations must be at least 1"):
        phx.special.inverse_langevin(0.5, iterations=-3)
    with pytest.raises(TypeError, match="iterations must be a positive integer"):
        phx.special.inverse_langevin(0.5, iterations=True)
    with pytest.raises(TypeError, match="iterations must be a positive integer"):
        # ty: ignore[invalid-argument-type]
        phx.special.inverse_langevin(0.5, iterations=2.5)
