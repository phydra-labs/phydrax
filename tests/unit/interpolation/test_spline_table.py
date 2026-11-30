#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from jax import Array

from phydrax._admissibility import AdmissibilityReason
from phydrax._interpolation import (
    AxisInterpolationScheme,
    InterpolationResourcePolicy,
    PreparedSplineAxis,
    PreparedSplineTable,
    SplineAxisSpec,
    SplineTablePlan,
)
from phydrax._trainable import ArrayRole, require_parameter_roles
from phydrax.typing import validate


pytestmark = pytest.mark.strict_jax


def _poly3(x: np.ndarray, c0: float, c1: float, c2: float, c3: float) -> np.ndarray:
    return c0 + c1 * x + c2 * x**2 + c3 * x**3


def _dpoly3(x: np.ndarray, c1: float, c2: float, c3: float) -> np.ndarray:
    return c1 + 2.0 * c2 * x + 3.0 * c3 * x**2


def _make_spd_matrix(entries: np.ndarray, dim: int, shift: float = 0.25) -> np.ndarray:
    a = entries.reshape((dim, dim))
    return a @ a.T + shift * np.eye(dim, dtype=np.float64)


def test_linear_polynomial_reproduction_1d_2d_4d() -> None:
    # 1D nonuniform linear
    knots_1d = np.array([-1.5, -0.3, 0.4, 2.2], dtype=np.float64)
    vals_1d = 3.25 * knots_1d - 1.75
    table_1d = SplineTablePlan(
        (SplineAxisSpec(knots_1d, scheme="linear"),),
        vals_1d,
    ).prepare()
    q1 = jnp.asarray([-1.5, -0.9, 0.05, 1.3, 2.2], dtype=jnp.float64)
    ev1 = table_1d.evaluate((q1,))
    assert jnp.all(ev1.in_bounds)
    assert jnp.all(ev1.finite)
    assert bool(ev1.admissibility.globally_eligible)
    assert jnp.allclose(ev1.values, 3.25 * q1 - 1.75, atol=1e-13, rtol=1e-13)

    # 2D nonuniform bilinear with vector payload
    x = np.array([0.0, 0.2, 0.9, 2.0], dtype=np.float64)
    y = np.array([-2.0, -0.5, 1.5], dtype=np.float64)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    vals_2d = np.stack(
        (1.0 + 2.0 * xx - 3.0 * yy + 0.5 * xx * yy, -4.0 + xx + 2.5 * yy),
        axis=-1,
    )
    table_2d = SplineTablePlan(
        (
            SplineAxisSpec(x, scheme="linear"),
            SplineAxisSpec(y, scheme="linear"),
        ),
        vals_2d,
    ).prepare()
    qx = jnp.asarray([0.1, 0.55, 1.7], dtype=jnp.float64)
    qy = jnp.asarray([-1.25, 0.25, 1.1], dtype=jnp.float64)
    ev2 = table_2d.evaluate((qx, qy))
    expected_2d = jnp.stack(
        (1.0 + 2.0 * qx - 3.0 * qy + 0.5 * qx * qy, -4.0 + qx + 2.5 * qy),
        axis=-1,
    )
    assert jnp.allclose(ev2.values, expected_2d, atol=1e-13, rtol=1e-13)

    # 4D nonuniform multilinear
    axes_4d = (
        np.array([0.0, 0.4, 1.0], dtype=np.float64),
        np.array([-1.0, 0.2, 1.5], dtype=np.float64),
        np.array([2.0, 3.1, 5.0], dtype=np.float64),
        np.array([-0.5, 0.0, 0.8], dtype=np.float64),
    )
    g0, g1, g2, g3 = np.meshgrid(*axes_4d, indexing="ij")
    vals_4d = (
        1.2 + 0.7 * g0 - 1.3 * g1 + 0.4 * g2 + 2.1 * g3 + 0.25 * g0 * g2 - 0.3 * g1 * g3
    )
    table_4d = SplineTablePlan(
        tuple(SplineAxisSpec(k, scheme="linear") for k in axes_4d),
        vals_4d,
    ).prepare()
    q4 = (
        jnp.asarray([0.2, 0.75], dtype=jnp.float64),
        jnp.asarray([-0.4, 0.9], dtype=jnp.float64),
        jnp.asarray([2.5, 4.2], dtype=jnp.float64),
        jnp.asarray([-0.2, 0.55], dtype=jnp.float64),
    )
    ev4 = table_4d.evaluate(q4)
    expected_4d = (
        1.2
        + 0.7 * q4[0]
        - 1.3 * q4[1]
        + 0.4 * q4[2]
        + 2.1 * q4[3]
        + 0.25 * q4[0] * q4[2]
        - 0.3 * q4[1] * q4[3]
    )
    assert jnp.allclose(ev4.values, expected_4d, atol=1e-13, rtol=1e-13)


def test_cubic_natural_polynomial_reproduction_1d_2d_4d() -> None:
    # 1D nonuniform cubic
    x = np.array([-1.2, -0.45, 0.1, 0.85, 1.7, 2.6], dtype=np.float64)
    vals_1d = _poly3(x, 1.5, -2.3, 0.7, -1.1)
    table_1d = SplineTablePlan(
        (SplineAxisSpec(x, scheme="cubic-natural"),),
        vals_1d,
    ).prepare()
    q = jnp.asarray([-1.2, -0.8, -0.1, 0.42, 1.25, 2.1, 2.6], dtype=jnp.float64)
    ev1 = table_1d.evaluate((q,))
    expected_1d = _poly3(np.asarray(q), 1.5, -2.3, 0.7, -1.1)
    assert jnp.allclose(ev1.values, expected_1d, atol=1e-12, rtol=1e-12)

    grad_1d = jax.vmap(lambda z: jax.grad(lambda s: table_1d.evaluate((s,)).values)(z))(q)
    expected_grad_1d = _dpoly3(np.asarray(q), -2.3, 0.7, -1.1)
    assert jnp.allclose(grad_1d, expected_grad_1d, atol=1e-11, rtol=1e-11)

    # 2D nonuniform tensor-product cubic
    y = np.array([0.0, 0.3, 0.75, 1.4, 2.0], dtype=np.float64)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    vals_2d = _poly3(xx, 0.5, -0.4, 0.8, -0.2) * _poly3(yy, 1.0, 0.6, -0.5, 0.3)
    table_2d = SplineTablePlan(
        (
            SplineAxisSpec(x, scheme="cubic-natural"),
            SplineAxisSpec(y, scheme="cubic-natural"),
        ),
        vals_2d,
    ).prepare()
    qx = jnp.asarray([-0.9, 0.35, 1.9], dtype=jnp.float64)
    qy = jnp.asarray([0.15, 0.95, 1.75], dtype=jnp.float64)
    ev2 = table_2d.evaluate((qx, qy))
    expected_2d = _poly3(np.asarray(qx), 0.5, -0.4, 0.8, -0.2) * _poly3(
        np.asarray(qy), 1.0, 0.6, -0.5, 0.3
    )
    assert jnp.allclose(ev2.values, expected_2d, atol=1e-11, rtol=1e-11)

    # 4D nonuniform cubic
    axes_4d = (
        np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64),
        np.array([-1.0, -0.2, 0.5, 1.2], dtype=np.float64),
        np.array([0.5, 1.1, 1.9, 2.5], dtype=np.float64),
        np.array([-0.6, -0.1, 0.35, 0.9], dtype=np.float64),
    )
    g0, g1, g2, g3 = np.meshgrid(*axes_4d, indexing="ij")
    vals_4d = (
        _poly3(g0, 0.2, 0.5, -0.3, 0.7)
        + _poly3(g1, -0.1, 0.4, 0.6, -0.2)
        + _poly3(g2, 0.3, -0.2, 0.1, 0.05) * _poly3(g3, 0.8, -0.3, 0.4, -0.5)
    )
    table_4d = SplineTablePlan(
        tuple(SplineAxisSpec(k, scheme="cubic-natural") for k in axes_4d),
        vals_4d,
    ).prepare()
    q4 = (
        jnp.asarray([0.12, 0.51, 0.88], dtype=jnp.float64),
        jnp.asarray([-0.65, 0.14, 0.92], dtype=jnp.float64),
        jnp.asarray([0.82, 1.45, 2.21], dtype=jnp.float64),
        jnp.asarray([-0.35, 0.11, 0.67], dtype=jnp.float64),
    )
    ev4 = table_4d.evaluate(q4)
    expected_4d = (
        _poly3(np.asarray(q4[0]), 0.2, 0.5, -0.3, 0.7)
        + _poly3(np.asarray(q4[1]), -0.1, 0.4, 0.6, -0.2)
        + _poly3(np.asarray(q4[2]), 0.3, -0.2, 0.1, 0.05)
        * _poly3(np.asarray(q4[3]), 0.8, -0.3, 0.4, -0.5)
    )
    assert jnp.allclose(ev4.values, expected_4d, atol=1e-11, rtol=1e-11)


def test_cubic_catmull_rom_polynomial_reproduction_and_cubic_convergence() -> None:
    # Exact quadratic reproduction on nonuniform 1D, 2D, and 4D grids
    axes_4d = (
        np.array([-1.0, -0.35, 0.2, 0.9, 1.8], dtype=np.float64),
        np.array([0.0, 0.15, 0.55, 1.2], dtype=np.float64),
        np.array([1.0, 1.6, 2.1, 3.0], dtype=np.float64),
        np.array([-0.8, -0.1, 0.4, 1.1], dtype=np.float64),
    )
    g0, g1, g2, g3 = np.meshgrid(*axes_4d, indexing="ij")
    vals_4d = (
        1.5
        - 0.8 * g0
        + 0.6 * g0**2
        + (0.4 - 0.5 * g1 + 0.3 * g1**2) * (1.2 + 0.2 * g2 - 0.1 * g2**2)
        + (0.7 * g3 - 0.9 * g3**2)
    )
    table_4d = SplineTablePlan(
        tuple(SplineAxisSpec(k, scheme="cubic-catmull-rom") for k in axes_4d),
        vals_4d,
    ).prepare()
    q4 = (
        jnp.asarray([-0.72, 0.05, 1.41], dtype=jnp.float64),
        jnp.asarray([0.08, 0.37, 0.95], dtype=jnp.float64),
        jnp.asarray([1.25, 1.85, 2.62], dtype=jnp.float64),
        jnp.asarray([-0.45, 0.15, 0.77], dtype=jnp.float64),
    )
    ev4 = table_4d.evaluate(q4)
    expected_4d = (
        1.5
        - 0.8 * q4[0]
        + 0.6 * q4[0] ** 2
        + (0.4 - 0.5 * q4[1] + 0.3 * q4[1] ** 2) * (1.2 + 0.2 * q4[2] - 0.1 * q4[2] ** 2)
        + (0.7 * q4[3] - 0.9 * q4[3] ** 2)
    )
    assert jnp.allclose(ev4.values, expected_4d, atol=1e-12, rtol=1e-12)

    # Uniform Catmull-Rom reproduces cubics at knots/midpoints and converges at O(h^3)
    errors: list[float] = []
    for n in (9, 17, 33):
        x = np.linspace(0.0, 2.0, n, dtype=np.float64)
        table = SplineTablePlan(
            (SplineAxisSpec(x, scheme="cubic-catmull-rom"),),
            x**3,
        ).prepare()
        midpoints = jnp.asarray(0.5 * (x[:-1] + x[1:]), dtype=jnp.float64)
        assert jnp.allclose(
            table.evaluate((midpoints,)).values,
            midpoints**3,
            atol=1e-12,
        )
        probe = jnp.asarray(np.linspace(0.25, 1.75, 41), dtype=jnp.float64)
        err = float(jnp.max(jnp.abs(table.evaluate((probe,)).values - probe**3)))
        errors.append(err)
    assert errors[0] / errors[1] > 7.5
    assert errors[1] / errors[2] > 7.5


def test_log_schemes_reproduction_and_dweights_chain_rule() -> None:
    knots = np.geomspace(1e-3, 10.0, 9, dtype=np.float64)
    # Perturb to be nonuniform in log-space as well
    knots = knots * np.array([1.0, 1.05, 0.96, 1.08, 0.97, 1.04, 0.95, 1.03, 1.0])
    log_k = np.log(knots)

    # log-linear reproduces a + b * log(x)
    lin_table = SplineTablePlan(
        (SplineAxisSpec(knots, scheme="log-linear"),),
        2.0 - 3.5 * log_k,
    ).prepare()
    q = jnp.asarray([2e-3, 0.05, 0.7, 5.5], dtype=jnp.float64)
    ev_lin = lin_table.evaluate((q,))
    assert jnp.allclose(ev_lin.values, 2.0 - 3.5 * jnp.log(q), atol=1e-13, rtol=1e-13)
    grad_lin = jax.vmap(lambda z: jax.grad(lambda s: lin_table.evaluate((s,)).values)(z))(
        q
    )
    assert jnp.allclose(grad_lin, -3.5 / q, atol=1e-11, rtol=1e-11)

    # log-cubic reproduces cubic in log(x)
    cub_table = SplineTablePlan(
        (SplineAxisSpec(knots, scheme="log-cubic"),),
        _poly3(log_k, 1.0, -0.5, 0.25, -0.05),
    ).prepare()
    ev_cub = cub_table.evaluate((q,))
    expected_cub = _poly3(np.log(np.asarray(q)), 1.0, -0.5, 0.25, -0.05)
    assert jnp.allclose(ev_cub.values, expected_cub, atol=1e-11, rtol=1e-11)
    grad_cub = jax.vmap(lambda z: jax.grad(lambda s: cub_table.evaluate((s,)).values)(z))(
        q
    )
    expected_grad_cub = _dpoly3(np.log(np.asarray(q)), -0.5, 0.25, -0.05) / np.asarray(q)
    assert jnp.allclose(grad_cub, expected_grad_cub, atol=1e-10, rtol=1e-10)

    # Verify loc.dweights matches exact JAX Jacobian of loc.weights for all 5 schemes
    all_schemes: tuple[AxisInterpolationScheme, ...] = (
        "linear",
        "cubic-catmull-rom",
        "cubic-natural",
        "log-linear",
        "log-cubic",
    )
    probe = jnp.asarray(0.42, dtype=jnp.float64)
    for scheme in all_schemes:
        tbl = SplineTablePlan(
            (SplineAxisSpec(knots, scheme=scheme),),
            np.sin(log_k),
        ).prepare()
        loc = tbl.locate_axis(0, probe)
        ad_dw = jax.jacfwd(lambda s: tbl.locate_axis(0, s).weights)(probe)
        assert jnp.allclose(loc.dweights, ad_dw, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("scheme", ["cubic-catmull-rom", "cubic-natural"])
def test_symmetry_c1_continuity_and_mixed_parity_masks(
    scheme: AxisInterpolationScheme,
) -> None:
    # 1D even symmetry (nonuniform grid on [0, pi], f = cos(x))
    x_even = np.array([0.0, 0.25, 0.7, 1.35, 2.2, np.pi], dtype=np.float64)
    even_table = SplineTablePlan(
        (
            SplineAxisSpec(
                x_even,
                scheme=scheme,
                lower_symmetry="even",
                upper_symmetry="even",
            ),
        ),
        np.cos(x_even),
    ).prepare()
    slope_lo = jax.grad(lambda s: even_table.evaluate((s,)).values)(
        jnp.asarray(0.0, dtype=jnp.float64)
    )
    slope_hi = jax.grad(lambda s: even_table.evaluate((s,)).values)(
        jnp.asarray(np.pi, dtype=jnp.float64)
    )
    assert jnp.allclose(slope_lo, 0.0, atol=1e-13)
    assert jnp.allclose(slope_hi, 0.0, atol=1e-13)

    # 1D odd symmetry (nonuniform grid on [0, pi], f = sin(x))
    odd_table = SplineTablePlan(
        (
            SplineAxisSpec(
                x_even,
                scheme=scheme,
                lower_symmetry="odd",
                upper_symmetry="odd",
            ),
        ),
        np.sin(x_even),
    ).prepare()
    assert jnp.allclose(
        odd_table.evaluate((jnp.asarray(0.0, dtype=jnp.float64),)).values,
        0.0,
        atol=1e-14,
    )
    if scheme == "cubic-natural":
        # C^2 odd symmetry requires vanishing second derivative at x = 0 and x = pi
        d2_lo = jax.grad(
            lambda z: jax.grad(lambda s: odd_table.evaluate((s,)).values)(z)
        )(jnp.asarray(0.0, dtype=jnp.float64))
        assert jnp.allclose(d2_lo, 0.0, atol=1e-12)

    # 1D periodic symmetry on nonuniform [0, 2pi]
    phi = np.array([0.0, 0.5, 1.3, 2.6, 4.1, 5.4, 2.0 * np.pi], dtype=np.float64)
    f_per = np.cos(phi) + 0.4 * np.sin(2.0 * phi)
    per_table = SplineTablePlan(
        (
            SplineAxisSpec(
                phi,
                scheme=scheme,
                lower_symmetry="periodic",
                upper_symmetry="periodic",
            ),
        ),
        f_per,
    ).prepare()
    d_start = jax.grad(lambda s: per_table.evaluate((s,)).values)(
        jnp.asarray(0.0, dtype=jnp.float64)
    )
    d_end = jax.grad(lambda s: per_table.evaluate((s,)).values)(
        jnp.asarray(2.0 * np.pi, dtype=jnp.float64)
    )
    assert jnp.allclose(d_start, d_end, atol=1e-12, rtol=1e-12)

    # 2D cylindrical Stokeslet-like mixed parity across dphi in {0, pi} and dz = 0
    dphi = np.linspace(0.0, np.pi, 9, dtype=np.float64)
    dz = np.array([0.0, 0.15, 0.4, 0.85, 1.5, 2.5], dtype=np.float64)
    pp, zz = np.meshgrid(dphi, dz, indexing="ij")
    even_z = 1.0 / (1.0 + zz**2)
    odd_z = zz / (1.0 + zz**2)
    # Components: (0,0)=even/even, (0,1)=odd/even, (1,0)=even/odd, (1,1)=odd/odd
    tensor_vals = np.stack(
        (
            np.stack((np.cos(pp) * even_z, np.sin(pp) * even_z), axis=-1),
            np.stack((np.cos(pp) * odd_z, np.sin(pp) * odd_z), axis=-1),
        ),
        axis=-2,
    )
    lower_parity = np.array(
        [
            [[1.0, -1.0], [1.0, -1.0]],  # dphi = 0
            [[1.0, 1.0], [-1.0, -1.0]],  # dz = 0
        ],
        dtype=np.float64,
    )
    upper_parity = np.array(
        [
            [[1.0, -1.0], [1.0, -1.0]],  # dphi = pi
            [[1.0, 1.0], [1.0, 1.0]],  # dz = z_max ("none" end)
        ],
        dtype=np.float64,
    )
    mixed_table = SplineTablePlan(
        (
            SplineAxisSpec(
                dphi,
                scheme=scheme,
                lower_symmetry="even",
                upper_symmetry="even",
            ),
            SplineAxisSpec(
                dz,
                scheme=scheme,
                lower_symmetry="even",
                upper_symmetry="none",
            ),
        ),
        tensor_vals,
        lower_parity=lower_parity,
        upper_parity=upper_parity,
    ).prepare()

    def _eval_point(p_val: Array, z_val: Array) -> Array:
        return mixed_table.evaluate((p_val, z_val)).values

    # At dphi = 0, dz = 0.5: d/dphi vanishes on even-in-phi components (:, 0)
    dp_0 = jax.jacfwd(_eval_point, argnums=0)(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.5, dtype=jnp.float64),
    )
    assert jnp.allclose(dp_0[:, 0], 0.0, atol=1e-13)
    assert jnp.allclose(
        _eval_point(
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
        )[:, 1],
        0.0,
        atol=1e-13,
    )
    # At dphi = pi, dz = 0.5: d/dphi vanishes on (:, 0), value vanishes on (:, 1)
    dp_pi = jax.jacfwd(_eval_point, argnums=0)(
        jnp.asarray(np.pi, dtype=jnp.float64),
        jnp.asarray(0.5, dtype=jnp.float64),
    )
    assert jnp.allclose(dp_pi[:, 0], 0.0, atol=1e-13)
    assert jnp.allclose(
        _eval_point(
            jnp.asarray(np.pi, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
        )[:, 1],
        0.0,
        atol=1e-13,
    )
    # At dphi = 0.7, dz = 0: d/dz vanishes on (0, :), value vanishes on (1, :)
    dz_0 = jax.jacfwd(_eval_point, argnums=1)(
        jnp.asarray(0.7, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert jnp.allclose(dz_0[0, :], 0.0, atol=1e-13)
    assert jnp.allclose(
        _eval_point(
            jnp.asarray(0.7, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )[1, :],
        0.0,
        atol=1e-13,
    )

    # 2-knot symmetric cubic axis works cleanly
    two_knot = SplineTablePlan(
        (
            SplineAxisSpec(
                np.array([0.0, 1.0], dtype=np.float64),
                scheme=scheme,
                lower_symmetry="even",
                upper_symmetry="even",
            ),
        ),
        np.array([2.0, 5.0], dtype=np.float64),
    ).prepare()
    assert jnp.allclose(
        jax.grad(lambda s: two_knot.evaluate((s,)).values)(
            jnp.asarray(0.0, dtype=jnp.float64)
        ),
        0.0,
        atol=1e-13,
    )


def test_cholesky_spd_with_reflection_parity_and_knot_exactness() -> None:
    z = np.array([0.0, 0.25, 0.7, 1.3, 2.0], dtype=np.float64)
    # 3x3 SPD resistance matrix where R(-z) = S R(z) S with S = diag(+1, -1, +1)
    mats = np.empty((z.size, 3, 3), dtype=np.float64)
    for i, zv in enumerate(z):
        diag_part = np.diag([2.0 + 0.5 * zv**2, 1.5 + 0.3 * zv**2, 3.0 + 0.2 * zv**2])
        c02 = 0.4 / (1.0 + zv**2)  # even
        c01 = 0.35 * zv / (1.0 + zv**2)  # odd
        c12 = -0.25 * zv / (1.0 + zv**2)  # odd
        mats[i] = diag_part + np.array(
            [
                [0.0, c01, c02],
                [c01, 0.0, c12],
                [c02, c12, 0.0],
            ],
            dtype=np.float64,
        )
    signs = np.array([1.0, -1.0, 1.0], dtype=np.float64)
    lower_parity = np.outer(signs, signs)[None, :, :]
    table = SplineTablePlan(
        (
            SplineAxisSpec(
                z,
                scheme="cubic-natural",
                lower_symmetry="even",
                upper_symmetry="none",
            ),
        ),
        mats,
        lower_parity=lower_parity,
        value_structure="cholesky-spd",
    ).prepare()
    # Packed lower-triangular storage length = 3 * 4 // 2 = 6
    assert table.stored_values.shape == (z.size + 2, 6)

    # Exact reproduction on knots
    ev_knots = table.evaluate((jnp.asarray(z, dtype=jnp.float64),))
    assert jnp.allclose(ev_knots.values, mats, atol=1e-12, rtol=1e-12)

    # Off-knot SPD and exact symmetry at z = 0
    q = jnp.asarray(np.linspace(0.0, 2.0, 25), dtype=jnp.float64)
    ev = table.evaluate((q,))
    assert jnp.allclose(ev.values, jnp.swapaxes(ev.values, -1, -2), atol=1e-14)
    eigvals = jnp.linalg.eigvalsh(ev.values)
    assert bool(jnp.all(eigvals > 0.0))

    d_at_0 = jax.jacfwd(lambda s: table.evaluate((s,)).values)(
        jnp.asarray(0.0, dtype=jnp.float64)
    )
    assert jnp.allclose(d_at_0[0, 0], 0.0, atol=1e-12)
    assert jnp.allclose(d_at_0[1, 1], 0.0, atol=1e-12)
    assert jnp.allclose(d_at_0[2, 2], 0.0, atol=1e-12)
    assert jnp.allclose(d_at_0[0, 2], 0.0, atol=1e-12)


@settings(max_examples=20, deadline=None)
@given(
    scheme=st.sampled_from(["linear", "cubic-catmull-rom", "cubic-natural"]),
    raw_factors=st.lists(
        st.lists(
            st.floats(
                min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False
            ),
            min_size=9,
            max_size=9,
        ),
        min_size=5,
        max_size=5,
    ),
    query_frac=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
)
def test_cholesky_spd_hypothesis_strict_positive_definite(
    scheme: AxisInterpolationScheme,
    raw_factors: list[list[float]],
    query_frac: float,
) -> None:
    knots = np.array([0.0, 0.2, 0.55, 0.8, 1.0], dtype=np.float64)
    mats = np.stack(
        [
            _make_spd_matrix(np.asarray(row, dtype=np.float64), 3, shift=0.1)
            for row in raw_factors
        ],
        axis=0,
    )
    table = SplineTablePlan(
        (SplineAxisSpec(knots, scheme=scheme),),
        mats,
        value_structure="cholesky-spd",
    ).prepare()
    ev = table.evaluate((jnp.asarray(query_frac, dtype=jnp.float64),))
    assert bool(ev.in_bounds)
    assert bool(ev.finite)
    assert jnp.allclose(ev.values, ev.values.T, atol=1e-13)
    eigvals = jnp.linalg.eigvalsh(ev.values)
    assert bool(jnp.all(eigvals > 0.0))


@pytest.mark.parametrize("recomputed_in_reverse", [True, False])
def test_prebroadcast_locate_axis_matches_evaluate_bit_exact_pairwise(
    recomputed_in_reverse: bool,
) -> None:
    rng = np.random.default_rng(7)
    x_knots = np.linspace(0.0, 2.0, 6, dtype=np.float64)
    y_knots = np.geomspace(0.1, 4.0, 5, dtype=np.float64)
    vals = rng.normal(size=(x_knots.size, y_knots.size, 3, 2))
    table = SplineTablePlan(
        (
            SplineAxisSpec(x_knots, scheme="cubic-catmull-rom"),
            SplineAxisSpec(y_knots, scheme="log-cubic"),
        ),
        vals,
        recomputed_in_reverse=recomputed_in_reverse,
    ).prepare()

    n = 11
    qx = jnp.asarray(np.linspace(0.05, 1.95, n), dtype=jnp.float64)
    qy = jnp.asarray(np.geomspace(0.12, 3.8, n), dtype=jnp.float64)

    loc0 = table.locate_axis(0, qx[:, None])
    loc1 = table.locate_axis(1, qy[None, :])
    assert loc0.query_shape == (n, 1)
    assert loc1.query_shape == (1, n)

    ev_loc = table.evaluate_located((loc0, loc1))
    qx_pair = jnp.broadcast_to(qx[:, None], (n, n))
    qy_pair = jnp.broadcast_to(qy[None, :], (n, n))
    ev_direct = table.evaluate((qx_pair, qy_pair))

    assert ev_loc.values.shape == (n, n, 3, 2)
    assert bool(jnp.array_equal(ev_loc.values, ev_direct.values))
    assert bool(jnp.array_equal(ev_loc.in_bounds, ev_direct.in_bounds))
    assert bool(
        jnp.array_equal(ev_loc.admissibility.eligible, ev_direct.admissibility.eligible)
    )


def _compare_recomputed_vs_materialized(
    table_recomp: PreparedSplineTable,
    table_mat: PreparedSplineTable,
    coords: tuple[Array, ...],
) -> None:
    def _loss(tbl: PreparedSplineTable, values: Array, qs: tuple[Array, ...]) -> Array:
        updated = eqx.tree_at(lambda t: t.stored_values, tbl, values)
        return jnp.sum(updated.evaluate(qs).values ** 2)

    # Primal (also under eqx.filter_jit and jax.jit)
    ev_r = eqx.filter_jit(table_recomp.evaluate)(coords)
    ev_m = jax.jit(lambda tbl, qs: tbl.evaluate(qs))(table_mat, coords)
    assert jnp.allclose(ev_r.values, ev_m.values, atol=1e-12, rtol=1e-12)

    # JVP wrt stored_values and coordinates
    t_vals = jnp.ones_like(table_recomp.stored_values) * 0.1
    t_coords = tuple(jnp.ones_like(c) * 0.05 for c in coords)
    p_r, jvp_r = jax.jvp(
        lambda v, qs: _loss(table_recomp, v, qs),
        (table_recomp.stored_values, coords),
        (t_vals, t_coords),
    )
    p_m, jvp_m = jax.jvp(
        lambda v, qs: _loss(table_mat, v, qs),
        (table_mat.stored_values, coords),
        (t_vals, t_coords),
    )
    assert jnp.allclose(p_r, p_m, atol=1e-12, rtol=1e-12)
    assert jnp.allclose(jvp_r, jvp_m, atol=1e-11, rtol=1e-11)

    # Reverse VJP / grad wrt stored_values and coordinates
    val_r, vjp_r = jax.vjp(
        lambda v, qs: _loss(table_recomp, v, qs),
        table_recomp.stored_values,
        coords,
    )
    val_m, vjp_m = jax.vjp(
        lambda v, qs: _loss(table_mat, v, qs),
        table_mat.stored_values,
        coords,
    )
    gv_r, gc_r = vjp_r(jnp.asarray(1.0, dtype=val_r.dtype))
    gv_m, gc_m = vjp_m(jnp.asarray(1.0, dtype=val_m.dtype))
    assert jnp.allclose(gv_r, gv_m, atol=1e-11, rtol=1e-11)
    for g_r, g_m in zip(gc_r, gc_m, strict=True):
        assert jnp.allclose(g_r, g_m, atol=1e-11, rtol=1e-11)


def test_recomputed_in_reverse_matches_materialized_3d_spd_and_4d() -> None:
    rng = np.random.default_rng(42)

    # 3D mixed-scheme Cholesky-SPD table
    axes_3d = (
        SplineAxisSpec(np.geomspace(0.1, 2.0, 5), scheme="log-cubic"),
        SplineAxisSpec(
            np.linspace(0.0, np.pi, 5),
            scheme="cubic-catmull-rom",
            lower_symmetry="even",
            upper_symmetry="even",
        ),
        SplineAxisSpec(np.linspace(-1.0, 1.0, 4), scheme="linear"),
    )
    raw_3d = rng.normal(size=(5, 5, 4, 2, 2))
    spd_3d = np.matmul(raw_3d, np.swapaxes(raw_3d, -1, -2)) + 0.5 * np.eye(2)
    t3_recomp = SplineTablePlan(
        axes_3d, spd_3d, value_structure="cholesky-spd", recomputed_in_reverse=True
    ).prepare()
    t3_mat = SplineTablePlan(
        axes_3d, spd_3d, value_structure="cholesky-spd", recomputed_in_reverse=False
    ).prepare()
    q3 = (
        jnp.asarray([0.25, 1.15, 1.8], dtype=jnp.float64),
        jnp.asarray([0.4, 1.7, 2.6], dtype=jnp.float64),
        jnp.asarray([-0.6, 0.1, 0.75], dtype=jnp.float64),
    )
    _compare_recomputed_vs_materialized(t3_recomp, t3_mat, q3)

    # 4D cubic table (also verifies backward jaxpr does not materialize 4^4 corners)
    axes_4d = (
        SplineAxisSpec(np.linspace(0.0, 1.0, 4), scheme="cubic-natural"),
        SplineAxisSpec(np.linspace(0.0, 1.0, 4), scheme="cubic-catmull-rom"),
        SplineAxisSpec(np.geomspace(0.2, 2.0, 4), scheme="log-cubic"),
        SplineAxisSpec(np.linspace(-1.0, 1.0, 4), scheme="cubic-natural"),
    )
    vals_4d = rng.normal(size=(4, 4, 4, 4, 3))
    t4_recomp = SplineTablePlan(axes_4d, vals_4d, recomputed_in_reverse=True).prepare()
    t4_mat = SplineTablePlan(axes_4d, vals_4d, recomputed_in_reverse=False).prepare()
    q4 = (
        jnp.asarray([0.2, 0.7], dtype=jnp.float64),
        jnp.asarray([0.35, 0.85], dtype=jnp.float64),
        jnp.asarray([0.5, 1.4], dtype=jnp.float64),
        jnp.asarray([-0.4, 0.6], dtype=jnp.float64),
    )
    _compare_recomputed_vs_materialized(t4_recomp, t4_mat, q4)

    # Verify recomputed backward jaxpr never materializes the (2, 4, 4, 4, 4, 3) tensor
    _, vjp_recomp = jax.vjp(lambda qs: t4_recomp.evaluate(qs).values, q4)
    _, vjp_mat = jax.vjp(lambda qs: t4_mat.evaluate(qs).values, q4)
    jaxpr_recomp = str(jax.make_jaxpr(vjp_recomp)(jnp.ones((2, 3), dtype=jnp.float64)))
    jaxpr_mat = str(jax.make_jaxpr(vjp_mat)(jnp.ones((2, 3), dtype=jnp.float64)))
    assert "[2,4,4,4,4,3]" not in jaxpr_recomp
    assert "[2,4,4,4,4,3]" in jaxpr_mat


def test_out_of_bounds_admissibility_and_unpoisoned_in_bounds_ad() -> None:
    knots = np.geomspace(0.5, 8.0, 6, dtype=np.float64)
    table = SplineTablePlan(
        (
            SplineAxisSpec(
                knots,
                scheme="log-cubic",
                readable_bounds=(1.0, 6.0),
            ),
        ),
        np.log(knots) ** 2 + 1.0,
    ).prepare()

    # Mix of in-bounds, below readable_bounds, above readable_bounds, negative, zero, NaN
    queries = jnp.asarray([1.0, 2.5, 0.75, 7.0, -2.0, 0.0, jnp.nan], dtype=jnp.float64)
    ev = table.evaluate((queries,))
    expected_in = jnp.asarray(
        [True, True, False, False, False, False, False], dtype=jnp.bool_
    )
    assert bool(jnp.array_equal(ev.in_bounds, expected_in))
    assert bool(jnp.array_equal(ev.finite, expected_in))
    assert bool(jnp.array_equal(ev.admissibility.eligible, expected_in))
    assert bool(jnp.all(jnp.isnan(ev.values[~expected_in])))
    outside_bits = ev.admissibility.reason_bits[~expected_in]
    assert bool(jnp.all((outside_bits & int(AdmissibilityReason.OUTSIDE_SUPPORT)) != 0))
    assert bool(jnp.all(ev.admissibility.reason_bits[expected_in] == 0))

    # In-bounds AD remains exact and unpoisoned by OOB siblings while OOB emits NaN.
    def _masked_sum(q: Array) -> Array:
        res = table.evaluate((q,))
        return jnp.sum(jnp.where(res.in_bounds, res.values, jnp.zeros_like(res.values)))

    grads = jax.grad(_masked_sum)(queries)
    assert bool(jnp.all(jnp.isfinite(grads[:2])))
    assert jnp.allclose(
        grads[:2],
        2.0 * jnp.log(queries[:2]) / queries[:2],
        atol=1e-11,
        rtol=1e-11,
    )
    assert bool(jnp.all(jnp.isnan(grads[2:])))

    # Double-where input masking yields exact in-bounds gradients and zero on OOB.
    def _input_masked_sum(q: Array) -> Array:
        valid = jnp.isfinite(q) & (q >= 1.0) & (q <= 6.0)
        safe_q = jnp.where(valid, q, jnp.asarray(1.0, dtype=q.dtype))
        vals = table.evaluate((safe_q,)).values
        return jnp.sum(jnp.where(valid, vals, jnp.zeros_like(vals)))

    safe_grads = jax.grad(_input_masked_sum)(queries)
    assert bool(jnp.all(jnp.isfinite(safe_grads)))
    assert jnp.allclose(
        safe_grads[:2],
        2.0 * jnp.log(queries[:2]) / queries[:2],
        atol=1e-11,
        rtol=1e-11,
    )
    assert jnp.allclose(safe_grads[2:], 0.0, atol=1e-14)


@pytest.mark.parametrize("recomputed_in_reverse", [True, False], ids=["recomp", "mat"])
def test_out_of_bounds_forward_and_reverse_ad_emit_nan(
    recomputed_in_reverse: bool,
) -> None:
    knots = np.geomspace(0.5, 8.0, 6, dtype=np.float64)
    table = SplineTablePlan(
        (SplineAxisSpec(knots, scheme="log-cubic", readable_bounds=(1.0, 6.0)),),
        np.log(knots) ** 2 + 1.0,
        recomputed_in_reverse=recomputed_in_reverse,
    ).prepare()

    q_in = jnp.asarray(2.5, dtype=jnp.float64)
    q_oob_lo = jnp.asarray(0.75, dtype=jnp.float64)
    q_oob_hi = jnp.asarray(7.0, dtype=jnp.float64)

    expected_d_in = 2.0 * jnp.log(q_in) / q_in
    assert jnp.allclose(
        jax.jacfwd(lambda q: table.evaluate((q,)).values)(q_in),
        expected_d_in,
        atol=1e-11,
        rtol=1e-11,
    )
    assert jnp.allclose(
        jax.grad(lambda q: table.evaluate((q,)).values)(q_in),
        expected_d_in,
        atol=1e-11,
        rtol=1e-11,
    )
    for q_oob in (q_oob_lo, q_oob_hi):
        assert bool(jnp.isnan(table.evaluate((q_oob,)).values))
        assert bool(jnp.isnan(jax.jacfwd(lambda q: table.evaluate((q,)).values)(q_oob)))
        assert bool(jnp.isnan(jax.grad(lambda q: table.evaluate((q,)).values)(q_oob)))


@pytest.mark.parametrize("num_knots", [2, 3, 4], ids=["n2", "n3", "n4"])
@pytest.mark.parametrize("parity", [1.0, -1.0], ids=["periodic", "antiperiodic"])
def test_periodic_cubic_natural_c2_continuity_for_small_knot_counts(
    num_knots: int, parity: float
) -> None:
    knots = np.linspace(0.0, 2.0 * np.pi, num_knots, dtype=np.float64)
    if parity > 0.0:
        values = np.cos(knots) + 0.4 * np.sin(knots) + 1.2
    else:
        values = np.cos(0.5 * knots) + 0.3 * np.sin(0.5 * knots)
    values[-1] = parity * values[0]

    table = SplineTablePlan(
        (
            SplineAxisSpec(
                knots,
                scheme="cubic-natural",
                lower_symmetry="periodic",
                upper_symmetry="periodic",
            ),
        ),
        values,
        lower_parity=np.asarray([parity], dtype=np.float64),
        upper_parity=np.asarray([parity], dtype=np.float64),
    ).prepare()

    def _eval_s(s: Array) -> Array:
        return table.evaluate((s,)).values

    s0 = jnp.asarray(0.0, dtype=jnp.float64)
    s1 = jnp.asarray(2.0 * np.pi, dtype=jnp.float64)
    d1_0 = jax.grad(_eval_s)(s0)
    d1_1 = jax.grad(_eval_s)(s1)
    d2_0 = jax.grad(jax.grad(_eval_s))(s0)
    d2_1 = jax.grad(jax.grad(_eval_s))(s1)

    assert float(jnp.abs(d1_0 - parity * d1_1)) < 1e-12
    assert float(jnp.abs(d2_0 - parity * d2_1)) < 1e-12


def test_prepared_spline_table_has_zero_host_numpy_pytree_leaves() -> None:
    axes = (
        SplineAxisSpec(
            np.linspace(0.0, 1.0, 5, dtype=np.float64),
            scheme="cubic-natural",
            readable_bounds=(0.1, 0.9),
        ),
        SplineAxisSpec(
            np.geomspace(0.2, 2.0, 4, dtype=np.float64),
            scheme="log-cubic",
        ),
    )
    table = SplineTablePlan(axes, np.ones((5, 4), dtype=np.float64)).prepare()

    assert all(isinstance(ax, PreparedSplineAxis) for ax in table.axes)
    assert table.axes[0].readable_bounds == (0.1, 0.9)
    assert table.axes[0].node_count == 5
    assert table.axes[0].stencil_width == 4
    leaves = jax.tree_util.tree_leaves(table)
    assert len(leaves) > 0
    assert all(not isinstance(leaf, np.ndarray) for leaf in leaves)
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)


def test_float32_storage_validation_and_strict_eval() -> None:
    knots = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    good_vals = np.array([0.0, 0.5, 1.25, 2.0, 3.0], dtype=np.float64)
    plan = SplineTablePlan(
        (SplineAxisSpec(knots, scheme="linear"),),
        good_vals,
        store_float32_values=True,
    )
    table = plan.prepare()
    assert table.stored_values.dtype == jnp.float32
    q = jnp.asarray([0.25, 0.75], dtype=jnp.float64)
    ev = table.evaluate((q,))
    assert ev.values.dtype == jnp.float64
    assert jnp.allclose(ev.values, jnp.asarray([0.5, 2.0], dtype=jnp.float64), atol=1e-6)
    g_vals, g_q = jax.grad(
        lambda v, x: jnp.sum(
            eqx.tree_at(lambda t: t.stored_values, table, v).evaluate((x,)).values
        ),
        argnums=(0, 1),
    )(table.stored_values, q)
    assert g_vals.dtype == jnp.float32
    assert g_q.dtype == jnp.float64
    assert bool(jnp.all(jnp.isfinite(g_vals)))
    assert bool(jnp.all(jnp.isfinite(g_q)))

    # Overflow refusal at plan time
    with pytest.raises(ValueError, match="float32 finite range"):
        SplineTablePlan(
            (SplineAxisSpec(knots, scheme="linear"),),
            np.array([0.0, 1.0, 1e39, 2.0, 3.0], dtype=np.float64),
            store_float32_values=True,
        )

    # Subnormal / zero-flush refusal at plan time
    with pytest.raises(ValueError, match="subnormal or zero"):
        SplineTablePlan(
            (SplineAxisSpec(knots, scheme="linear"),),
            np.array([0.0, 1e-40, 1.0, 2.0, 3.0], dtype=np.float64),
            store_float32_values=True,
        )


def test_resource_limits_contracts_roles_and_validation_errors() -> None:
    knots = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    axis = SplineAxisSpec(knots, scheme="cubic-natural")

    # Resource refusal at plan time (per-query stencil corners > maximum_routes)
    with pytest.raises(ValueError, match="maximum_routes"):
        SplineTablePlan(
            (axis, axis, axis, axis),
            np.zeros((5, 5, 5, 5), dtype=np.float64),
            resources=InterpolationResourcePolicy(maximum_routes=100),
        )

    # Resource refusal at plan time (stored bytes > maximum_weight_bytes)
    with pytest.raises(ValueError, match="maximum_weight_bytes"):
        SplineTablePlan(
            (axis, axis),
            np.zeros((5, 5, 4), dtype=np.float64),
            resources=InterpolationResourcePolicy(maximum_weight_bytes=64),
        )

    # Resource refusal at evaluation time
    small_table = SplineTablePlan(
        (axis, axis),
        np.ones((5, 5), dtype=np.float64),
        resources=InterpolationResourcePolicy(maximum_routes=32),
    ).prepare()
    with pytest.raises(ValueError, match="maximum_routes"):
        small_table.evaluate(
            (
                jnp.asarray([0.1, 0.5, 0.9], dtype=jnp.float64),
                jnp.asarray([0.2, 0.4, 0.8], dtype=jnp.float64),
            )
        )

    # Contract validation, role resolution, and deterministic plan_id
    plan_a = SplineTablePlan((axis,), knots**2)
    plan_b = SplineTablePlan((axis,), knots**2)
    plan_c = SplineTablePlan((axis,), knots**2 + 1.0)
    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_c.plan_id

    table = plan_a.prepare()
    loc = table.locate_axis(0, jnp.asarray([0.25, 0.75], dtype=jnp.float64))
    ev = table.evaluate_located((loc,))
    validate(axis)
    validate(plan_a)
    validate(table)
    validate(loc)
    validate(ev)
    roles = require_parameter_roles(table, context="spline-table-test")
    assert all(role is ArrayRole.FIXED for role in roles.roles)

    # Axis & plan refusal cases
    with pytest.raises(ValueError, match="at least 2 knots"):
        SplineAxisSpec(np.array([1.0], dtype=np.float64))
    with pytest.raises(ValueError, match="strictly increasing"):
        SplineAxisSpec(np.array([0.0, 1.0, 1.0], dtype=np.float64))
    with pytest.raises(ValueError, match="strictly positive"):
        SplineAxisSpec(np.array([0.0, 1.0, 2.0], dtype=np.float64), scheme="log-cubic")
    with pytest.raises(ValueError, match="Periodic symmetry"):
        SplineAxisSpec(knots, lower_symmetry="periodic", upper_symmetry="none")
    with pytest.raises(ValueError, match="readable_bounds"):
        SplineAxisSpec(knots, readable_bounds=(-0.1, 1.0))
    with pytest.raises(ValueError, match="symmetric positive definite"):
        bad_spd = np.broadcast_to(
            np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64), (5, 2, 2)
        ).copy()
        SplineTablePlan((axis,), bad_spd, value_structure="cholesky-spd")
    with pytest.raises(ValueError, match="rank-1 sign conjugation"):
        good_spd = np.broadcast_to(np.eye(2, dtype=np.float64), (5, 2, 2)).copy()
        SplineTablePlan(
            (SplineAxisSpec(knots, lower_symmetry="odd"),),
            good_spd,
            value_structure="cholesky-spd",
        )
    with pytest.raises(ValueError, match="scheme"):
        SplineAxisSpec(knots, scheme="bogus")  # ty: ignore[invalid-argument-type]
