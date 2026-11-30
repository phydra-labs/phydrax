#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.integration as pxint
import phydrax.typing as pxtyping
from phydrax import NonTrainableState
from phydrax.integration import (
    InterpolatoryAliasingAudit,
    InterpolatoryAxisSpec,
    InterpolatoryMomentPlan,
    NodeRuleKind,
    prepare_interpolatory_moments,
    PreparedInterpolatoryMoments,
)


pytestmark = pytest.mark.strict_jax


def _stable_cosh_ratio(nu: float, y: np.ndarray, /) -> np.ndarray:
    """Overflow-safe ``cosh(nu * pi * y) / cosh(nu * pi)`` on ``[0, 1]``."""
    alpha = nu * math.pi
    return (np.exp(alpha * (y - 1.0)) + np.exp(-alpha * (y + 1.0))) / (
        1.0 + math.exp(-2.0 * alpha)
    )


def _exact_oscillatory_2d_integral(nu: int, /) -> float:
    """Closed-form ``∫_{[0,1]^2} sin(νπx) [cosh(νπy)/cosh(νπ)] [e^x cos(2y) + x^3 y^2] dx dy``."""
    alpha = nu * math.pi
    sign = -1.0 if nu % 2 else 1.0
    ix1 = alpha * (1.0 - sign * math.e) / (1.0 + alpha * alpha)
    iy1 = (alpha * math.tanh(alpha) * math.cos(2.0) + 2.0 * math.sin(2.0)) / (
        alpha * alpha + 4.0
    )
    ix2 = sign * (6.0 / (alpha**3) - 1.0 / alpha)
    iy2 = math.tanh(alpha) * (1.0 / alpha + 2.0 / (alpha**3)) - 2.0 / (alpha * alpha)
    return ix1 * iy1 + ix2 * iy2


def _exact_exp_ix_integral(nu: int, /) -> complex:
    """Closed-form ``∫_0^1 e^{i ν π x} e^x dx`` for integer ``ν >= 1``."""
    alpha = nu * math.pi
    sign = -1.0 if nu % 2 else 1.0
    return (sign * math.e - 1.0) / complex(1.0, alpha)


def _exact_sin_monomial_cos2y_integral(nu: int, /) -> float:
    """Closed-form ``∫_{[0,1]^2} sin(νπx) cos(2y) [e^x cos(2y) + x^3 y^2] dx dy``."""
    alpha = nu * math.pi
    sign = -1.0 if nu % 2 else 1.0
    ix1 = alpha * (1.0 - sign * math.e) / (1.0 + alpha * alpha)
    iy1 = 0.5 + 0.125 * math.sin(4.0)
    ix2 = sign * (6.0 / (alpha**3) - 1.0 / alpha)
    iy2 = (math.sin(2.0) / 2.0) + (math.cos(2.0) / 2.0) - (math.sin(2.0) / 4.0)
    return ix1 * iy1 + ix2 * iy2


def test_public_exports_and_canonical_plan_id() -> None:
    expected_exports = {
        "InterpolatoryAliasingAudit",
        "InterpolatoryAxisSpec",
        "InterpolatoryMomentPlan",
        "NodeRuleKind",
        "PreparedInterpolatoryMoments",
        "prepare_interpolatory_moments",
    }
    assert expected_exports.issubset(set(pxint.__all__))
    assert NodeRuleKind is pxint.NodeRuleKind

    def fx(x: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(x), np.sin(math.pi * x)], axis=0)

    axis_a = InterpolatoryAxisSpec(0.0, 1.0, 8, node_rule="gauss-legendre")
    axis_b = InterpolatoryAxisSpec(0.0, 1.0, 8, node_rule="gauss-legendre")
    axis_cheb = InterpolatoryAxisSpec(0.0, 1.0, 8, node_rule="chebyshev-lobatto")
    plan_a = InterpolatoryMomentPlan((axis_a,), ((fx,),), num_tests=2)
    plan_b = InterpolatoryMomentPlan((axis_b,), ((fx,),), num_tests=2)
    plan_cheb = InterpolatoryMomentPlan((axis_cheb,), ((fx,),), num_tests=2)

    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_cheb.plan_id

    prepared = prepare_interpolatory_moments(plan_a)
    assert isinstance(prepared, PreparedInterpolatoryMoments)
    assert isinstance(prepared.audit, InterpolatoryAliasingAudit)
    assert prepared.plan_id == plan_a.plan_id

    pxtyping.validate(axis_a)
    pxtyping.validate(plan_a)
    pxtyping.validate(prepared)


@pytest.mark.parametrize("grid_n", [20, 32], ids=["grid20", "grid32"])
def test_oscillatory_2d_exactness_beats_direct_gauss_aliasing(grid_n: int) -> None:
    modes = (1, 16, 32, 64)
    base_axis = InterpolatoryAxisSpec(
        0.0, 1.0, grid_n, node_rule="gauss-legendre", fine_quadrature_order=32
    )
    recommended = base_axis.auto_fine_subintervals(float(max(modes)))
    axis_x = InterpolatoryAxisSpec(
        0.0,
        1.0,
        grid_n,
        node_rule="gauss-legendre",
        fine_subintervals=recommended,
        fine_quadrature_order=32,
    )
    axis_y = InterpolatoryAxisSpec(
        0.0,
        1.0,
        grid_n,
        node_rule="gauss-legendre",
        fine_subintervals=recommended,
        fine_quadrature_order=32,
    )

    def factor_x(x: np.ndarray) -> np.ndarray:
        return np.stack([np.sin(nu * math.pi * x) for nu in modes], axis=0)

    def factor_y(y: np.ndarray) -> np.ndarray:
        return np.stack([_stable_cosh_ratio(float(nu), y) for nu in modes], axis=0)

    plan = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y),
        (factor_x, factor_y),
        num_tests=len(modes),
    )
    prepared = prepare_interpolatory_moments(plan)

    assert prepared.audit.interpolation_grid_shape == (grid_n, grid_n)
    assert prepared.audit.polynomial_exactness_degrees == (grid_n - 1, grid_n - 1)
    assert prepared.audit.fine_points_per_axis == (recommended * 32, recommended * 32)
    assert prepared.audit.fine_convergence_defect < 1e-12
    # Gauss--Legendre Lebesgue constant scales as O(sqrt(N)): ~8.2 for N=20, ~10.3 for N=32.
    assert 1.0 <= prepared.audit.max_lebesgue_estimate < 20.0
    assert prepared.audit.max_factor_variation > 100.0

    coords = prepared.coordinates()
    x_grid = coords[:, 0].reshape((grid_n, grid_n))
    y_grid = coords[:, 1].reshape((grid_n, grid_n))
    q_grid = jnp.exp(x_grid) * jnp.cos(2.0 * y_grid) + (x_grid**3) * (y_grid**2)

    computed = prepared.moments(q_grid)
    expected = jnp.asarray(
        [_exact_oscillatory_2d_integral(nu) for nu in modes], dtype=jnp.float64
    )
    abs_errors = jnp.abs(computed - expected)
    rel_errors = abs_errors / jnp.abs(expected)
    assert float(jnp.max(abs_errors)) < 1e-12
    assert float(jnp.max(rel_errors)) < 1e-12

    # Contrast against direct pointwise grid_n x grid_n Gauss--Legendre quadrature at nu=64.
    gl_ref, gl_w = np.polynomial.legendre.leggauss(grid_n)
    gl_x = 0.5 * (gl_ref + 1.0)
    gl_wx = 0.5 * gl_w
    xx, yy = np.meshgrid(gl_x, gl_x, indexing="ij")
    q_host = np.exp(xx) * np.cos(2.0 * yy) + (xx**3) * (yy**2)
    phi_64 = np.sin(64.0 * math.pi * xx) * _stable_cosh_ratio(64.0, yy)
    direct_64 = float(np.sum((gl_wx[:, None] * gl_wx[None, :]) * phi_64 * q_host))
    direct_rel_error = abs(direct_64 - float(expected[-1])) / abs(float(expected[-1]))
    assert direct_rel_error > 1.0

    # Also verify O(1e-2) absolute aliasing on unit-amplitude sin(64 pi x) cos(2 y).
    direct_unit = float(
        np.sum(
            (gl_wx[:, None] * gl_wx[None, :])
            * np.sin(64.0 * math.pi * xx)
            * np.cos(2.0 * yy)
            * q_host
        )
    )
    exact_unit = _exact_sin_monomial_cos2y_integral(64)
    assert abs(direct_unit - exact_unit) > 1e-2

    unit_plan = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y),
        (
            lambda x: np.sin(64.0 * math.pi * x)[None, :],
            lambda y: np.cos(2.0 * y)[None, :],
        ),
    )
    unit_prepared = prepare_interpolatory_moments(unit_plan)
    unit_value = unit_prepared.moments(q_grid)[0]
    assert abs(float(unit_value) - exact_unit) < 1e-12


def test_all_node_rules_exact_on_polynomials_and_coincident_nodes() -> None:
    lower, upper = -1.5, 2.5
    num_nodes = 9
    # Symmetric custom nodes including midpoint 0.5 so odd-order fine GL nodes hit x_i exactly.
    stretched = np.linspace(-1.0, 1.0, num_nodes, dtype=np.float64)
    custom = 0.5 * (lower + upper) + 0.5 * (upper - lower) * np.sign(stretched) * (
        np.abs(stretched) ** 1.3
    )

    rules: tuple[tuple[NodeRuleKind, np.ndarray | None], ...] = (
        ("gauss-legendre", None),
        ("chebyshev-lobatto", None),
        ("uniform", None),
        ("custom", custom),
    )

    def test_factor(x: np.ndarray) -> np.ndarray:
        return np.stack([np.cos(12.0 * math.pi * x), np.sin(18.0 * math.pi * x)], axis=0)

    # Polynomial of degree N - 1 = 8 must be integrated identically across all rules.
    def poly(x: jax.Array) -> jax.Array:
        u = (x - 0.5) / 2.0
        return 1.0 - 0.5 * u + 2.0 * (u**3) - 1.25 * (u**6) + 0.75 * (u**8)

    # Independent high-order composite reference integral on [lower, upper].
    t_ref, w_ref = np.polynomial.legendre.leggauss(64)
    panels = 32
    edges = np.linspace(lower, upper, panels + 1, dtype=np.float64)
    ref_x = np.concatenate(
        [
            0.5 * (edges[i + 1] - edges[i]) * t_ref + 0.5 * (edges[i] + edges[i + 1])
            for i in range(panels)
        ]
    )
    ref_w = np.concatenate(
        [0.5 * (edges[i + 1] - edges[i]) * w_ref for i in range(panels)]
    )
    u_ref = (ref_x - 0.5) / 2.0
    poly_ref = (
        1.0 - 0.5 * u_ref + 2.0 * (u_ref**3) - 1.25 * (u_ref**6) + 0.75 * (u_ref**8)
    )
    expected = test_factor(ref_x) @ (ref_w * poly_ref)

    lebesgue_by_rule: dict[str, float] = {}
    for rule, custom_nodes in rules:
        probe = InterpolatoryAxisSpec(
            lower,
            upper,
            num_nodes,
            node_rule=rule,
            custom_nodes=custom_nodes,
            fine_quadrature_order=31,
        )
        subintervals = probe.auto_fine_subintervals(18.0)
        axis = InterpolatoryAxisSpec(
            lower,
            upper,
            num_nodes,
            node_rule=rule,
            custom_nodes=custom_nodes,
            fine_subintervals=subintervals,
            fine_quadrature_order=31,
        )
        plan = InterpolatoryMomentPlan.from_separable_factors(
            (axis,), (test_factor,), num_tests=2
        )
        prepared = prepare_interpolatory_moments(plan)
        values = poly(prepared.nodes_per_axis[0])
        computed = prepared.moments(values)
        # Stretched custom nodes have Lebesgue constant ~45.4 and small oscillatory
        # row scale (~1.76e-2), setting the IEEE-754 relative cancellation floor ~1.2e-12.
        defect_tol = 5e-12 if rule == "custom" else 1e-12
        assert prepared.audit.fine_convergence_defect < defect_tol
        assert np.allclose(np.asarray(computed), expected, rtol=1e-12, atol=1e-12)
        lebesgue_by_rule[rule] = prepared.audit.max_lebesgue_estimate

    # High-N uniform grid exhibits Runge Lebesgue growth relative to Chebyshev--Lobatto.
    cheb_16 = prepare_interpolatory_moments(
        InterpolatoryMomentPlan.from_separable_factors(
            (InterpolatoryAxisSpec(0.0, 1.0, 16, node_rule="chebyshev-lobatto"),),
            (lambda x: np.ones((1, x.shape[0]), dtype=np.float64),),
        )
    )
    unif_16 = prepare_interpolatory_moments(
        InterpolatoryMomentPlan.from_separable_factors(
            (InterpolatoryAxisSpec(0.0, 1.0, 16, node_rule="uniform"),),
            (lambda x: np.ones((1, x.shape[0]), dtype=np.float64),),
        )
    )
    assert cheb_16.audit.max_lebesgue_estimate < 4.0
    assert unif_16.audit.max_lebesgue_estimate > 100.0
    assert lebesgue_by_rule["chebyshev-lobatto"] < lebesgue_by_rule["uniform"]


@pytest.mark.parametrize(
    ("grid_shape", "bounds"),
    [
        ((11,), ((-1.0, 2.0),)),
        ((9, 13), ((0.0, 1.0), (-0.5, 1.5))),
        ((5, 7, 6), ((0.0, 1.0), (0.0, 2.0), (-1.0, 1.0))),
    ],
    ids=["1d", "2d", "3d"],
)
def test_axis_by_axis_moments_matches_dense_weight_matrix(
    grid_shape: tuple[int, ...],
    bounds: tuple[tuple[float, float], ...],
) -> None:
    num_tests = 4
    axes = tuple(
        InterpolatoryAxisSpec(
            lo,
            hi,
            n,
            node_rule="gauss-legendre" if idx % 2 == 0 else "chebyshev-lobatto",
            fine_subintervals=4,
            fine_quadrature_order=24,
        )
        for idx, ((lo, hi), n) in enumerate(zip(bounds, grid_shape, strict=True))
    )

    def term0_fn(axis_id: int) -> Callable[[np.ndarray], np.ndarray]:
        def _eval(x: np.ndarray) -> np.ndarray:
            return np.stack(
                [np.sin((k + 1 + axis_id) * math.pi * x) for k in range(num_tests)],
                axis=0,
            )

        return _eval

    def term1_fn(axis_id: int) -> Callable[[np.ndarray], np.ndarray]:
        def _eval(x: np.ndarray) -> np.ndarray:
            return np.stack(
                [np.cos((2 * k + 1 + axis_id) * math.pi * x) for k in range(num_tests)],
                axis=0,
            )

        return _eval

    evaluators = (
        tuple(term0_fn(d) for d in range(len(grid_shape))),
        tuple(term1_fn(d) for d in range(len(grid_shape))),
    )
    plan = InterpolatoryMomentPlan(axes, evaluators, num_tests=num_tests)
    prepared = prepare_interpolatory_moments(plan)

    coords = prepared.coordinates()
    assert coords.shape == (math.prod(grid_shape), len(grid_shape))

    flat_values = jnp.exp(0.3 * coords[:, 0]) + jnp.sum(jnp.sin(coords + 0.25), axis=1)
    grid_values = flat_values.reshape(grid_shape)

    moments_grid = prepared.moments(grid_values)
    moments_flat = prepared.moments(flat_values)
    dense_w = prepared.dense_weight_matrix()
    moments_dense = dense_w @ flat_values

    assert dense_w.shape == (num_tests, math.prod(grid_shape))
    assert moments_grid.shape == (num_tests,)
    assert float(jnp.max(jnp.abs(moments_grid - moments_flat))) < 1e-14
    assert float(jnp.max(jnp.abs(moments_grid - moments_dense))) < 1e-14


def test_batch_axes_jit_vmap_grad_and_complex_factors() -> None:
    modes = (1, 16, 48)
    probe = InterpolatoryAxisSpec(0.0, 1.0, 20, fine_quadrature_order=32)
    subintervals = probe.auto_fine_subintervals(float(max(modes)))
    axis_x = InterpolatoryAxisSpec(
        0.0, 1.0, 20, fine_subintervals=subintervals, fine_quadrature_order=32
    )
    axis_y = InterpolatoryAxisSpec(
        0.0, 1.0, 20, fine_subintervals=subintervals, fine_quadrature_order=32
    )

    # Mixed complex128 (axis x) and float64 (axis y) factor evaluators.
    def complex_x(x: np.ndarray) -> np.ndarray:
        return np.stack([np.exp(1j * nu * math.pi * x) for nu in modes], axis=0)

    def real_y(y: np.ndarray) -> np.ndarray:
        return np.stack([_stable_cosh_ratio(float(nu), y) for nu in modes], axis=0)

    plan = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y), (complex_x, real_y)
    )
    assert plan.num_tests == len(modes)
    prepared = prepare_interpolatory_moments(plan)
    assert prepared.audit.fine_convergence_defect < 1e-12

    coords = prepared.coordinates()
    xx = coords[:, 0].reshape((20, 20))
    yy = coords[:, 1].reshape((20, 20))
    q_real = jnp.exp(xx) * jnp.cos(2.0 * yy)

    exact = np.asarray(
        [
            _exact_exp_ix_integral(nu)
            * (
                (
                    nu * math.pi * math.tanh(nu * math.pi) * math.cos(2.0)
                    + 2.0 * math.sin(2.0)
                )
                / ((nu * math.pi) ** 2 + 4.0)
            )
            for nu in modes
        ],
        dtype=np.complex128,
    )
    computed_pytree_jit = jax.jit(lambda op, values: op.moments(values))(prepared, q_real)
    computed = jax.jit(lambda values: prepared.moments(values))(q_real)
    assert computed.dtype == jnp.complex128
    assert float(jnp.max(jnp.abs(computed - computed_pytree_jit))) == 0.0
    assert float(jnp.max(jnp.abs(computed - jnp.asarray(exact)))) < 1e-12

    # Complex input values + leading batch axes (2, 3, 20, 20) and (2, 3, 400).
    scales = jnp.asarray(
        [[1.0 + 0.5j, -2.0 + 1.0j, 0.25 - 0.75j], [0.5 + 0.0j, 1.5j, -1.0 - 1.0j]],
        dtype=jnp.complex128,
    )
    batched_grid = (
        scales[:, :, None, None] * q_real.astype(jnp.complex128)[None, None, :, :]
    )
    batched_flat = batched_grid.reshape((2, 3, 400))

    eval_jit = jax.jit(lambda values: prepared.moments(values))
    out_grid = eval_jit(batched_grid)
    out_flat = eval_jit(batched_flat)
    expected_batched = scales[:, :, None] * computed[None, None, :]
    assert out_grid.shape == (2, 3, len(modes))
    assert float(jnp.max(jnp.abs(out_grid - expected_batched))) < 1e-13
    assert float(jnp.max(jnp.abs(out_flat - expected_batched))) < 1e-13

    # vmap over leading batch axis.
    vmapped = jax.vmap(prepared.moments)(batched_grid.reshape((6, 20, 20)))
    assert float(jnp.max(jnp.abs(vmapped - out_grid.reshape((6, len(modes)))))) < 1e-14

    # grad w.r.t. real grid values matches exact real-part adjoint Re(W^T @ weights).
    cotangent = jnp.asarray([1.0, -0.5, 2.0], dtype=jnp.float64)

    def objective(values: jax.Array) -> jax.Array:
        result = prepared.moments(values)
        return jnp.sum(jnp.real(result) * cotangent)

    grad_val = jax.jit(jax.grad(objective))(q_real)
    dense_w = prepared.dense_weight_matrix()
    expected_grad = (jnp.real(dense_w).T @ cotangent).reshape((20, 20))
    assert grad_val.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(grad_val - expected_grad))) < 1e-14


def test_from_separable_factors_explicit_and_inferred_num_tests() -> None:
    axis_x = InterpolatoryAxisSpec(0.0, 1.0, 12, fine_quadrature_order=16)
    axis_y = InterpolatoryAxisSpec(-1.0, 1.0, 10, fine_quadrature_order=16)
    assert axis_x.auto_fine_subintervals(0.0) == 1
    assert axis_y.auto_fine_subintervals(16.0) > axis_y.auto_fine_subintervals(1.0)

    def fx(x: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(x), x, x**2], axis=0)

    def fy(y: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(y), np.cos(y), np.sin(y)], axis=0)

    plan_direct = InterpolatoryMomentPlan((axis_x, axis_y), ((fx, fy),), num_tests=3)
    plan_explicit = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y), (fx, fy), num_tests=3
    )
    plan_inferred = InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y), (fx, fy)
    )

    assert plan_explicit.plan_id == plan_direct.plan_id
    assert plan_inferred.plan_id == plan_direct.plan_id
    assert plan_inferred.num_tests == 3
    assert plan_inferred.ndim == 2
    assert plan_inferred.num_terms == 1
    assert plan_inferred.grid_shape == (12, 10)

    prepared_a = prepare_interpolatory_moments(plan_direct)
    prepared_b = prepare_interpolatory_moments(plan_inferred)
    values = jnp.ones((12, 10), dtype=jnp.float64)
    assert (
        float(jnp.max(jnp.abs(prepared_a.moments(values) - prepared_b.moments(values))))
        == 0.0
    )


def test_underresolved_fine_quadrature_reported_in_audit() -> None:
    coarse_axis = InterpolatoryAxisSpec(
        0.0, 1.0, 20, fine_subintervals=1, fine_quadrature_order=16
    )
    plan_coarse = InterpolatoryMomentPlan.from_separable_factors(
        (coarse_axis,),
        (lambda x: np.sin(64.0 * math.pi * x)[None, :],),
    )
    prepared_coarse = prepare_interpolatory_moments(plan_coarse)
    assert prepared_coarse.audit.fine_convergence_defect > 1e-2

    fine_axis = InterpolatoryAxisSpec(
        0.0,
        1.0,
        20,
        fine_subintervals=coarse_axis.auto_fine_subintervals(64.0),
        fine_quadrature_order=16,
    )
    plan_fine = InterpolatoryMomentPlan.from_separable_factors(
        (fine_axis,),
        (lambda x: np.sin(64.0 * math.pi * x)[None, :],),
    )
    prepared_fine = prepare_interpolatory_moments(plan_fine)
    assert prepared_fine.audit.fine_convergence_defect < 1e-12


def test_high_frequency_nu500_aliasing_audit_and_prepared_id_sensitivity() -> None:
    # M1 regression: at nu = 500, 1D moments have magnitude O(1/(500 pi)) ~ 6e-4;
    # per-test-row relative scaling must expose O(100%) aliasing rather than
    # normalizing by max(1.0, ref_norm) or by a low-frequency row.
    coarse_axis = InterpolatoryAxisSpec(
        0.0, 1.0, 20, fine_subintervals=1, fine_quadrature_order=16
    )

    def mixed_modes(x: np.ndarray) -> np.ndarray:
        return np.stack(
            [np.ones_like(x), np.sin(500.0 * math.pi * x)],
            axis=0,
        )

    plan_under = InterpolatoryMomentPlan.from_separable_factors(
        (coarse_axis,), (mixed_modes,), num_tests=2
    )
    prepared_under = prepare_interpolatory_moments(plan_under)
    assert prepared_under.audit.fine_convergence_defect > 0.5

    resolved_axis = InterpolatoryAxisSpec(
        0.0,
        1.0,
        20,
        fine_subintervals=coarse_axis.auto_fine_subintervals(500.0),
        fine_quadrature_order=32,
    )
    plan_ok = InterpolatoryMomentPlan.from_separable_factors(
        (resolved_axis,), (mixed_modes,), num_tests=2
    )
    prepared_ok = prepare_interpolatory_moments(plan_ok)
    assert prepared_ok.audit.fine_convergence_defect < 1e-11

    # H4 regression: explicit evaluator_ids disambiguate closures in plan_id, and
    # prepared_id hashes factor_matrices even when two closures share a qualname.
    def make_sin_factor(freq: float) -> Callable[[np.ndarray], np.ndarray]:
        def _factor(x: np.ndarray) -> np.ndarray:
            return np.sin(freq * math.pi * x)[None, :]

        return _factor

    axis = InterpolatoryAxisSpec(
        0.0, 1.0, 12, fine_subintervals=4, fine_quadrature_order=16
    )
    f1 = make_sin_factor(1.0)
    f2 = make_sin_factor(3.0)
    plan_id_a = InterpolatoryMomentPlan.from_separable_factors(
        (axis,), (f1,), evaluator_ids=("sin-freq-1",)
    )
    plan_id_b = InterpolatoryMomentPlan.from_separable_factors(
        (axis,), (f2,), evaluator_ids=("sin-freq-3",)
    )
    assert plan_id_a.plan_id != plan_id_b.plan_id

    plan_default_1 = InterpolatoryMomentPlan.from_separable_factors((axis,), (f1,))
    plan_default_2 = InterpolatoryMomentPlan.from_separable_factors((axis,), (f2,))
    prep_1 = prepare_interpolatory_moments(plan_default_1)
    prep_2 = prepare_interpolatory_moments(plan_default_2)
    prep_1_repeat = prepare_interpolatory_moments(plan_default_1)
    assert prep_1.prepared_id == prep_1_repeat.prepared_id
    assert prep_1.prepared_id != prep_2.prepared_id

    # L1 regression: InterpolatoryAliasingAudit is non-trainable.
    assert isinstance(prep_1.audit, NonTrainableState)


def test_resource_cap_and_invalid_inputs_refusal() -> None:
    axes = (
        InterpolatoryAxisSpec(0.0, 1.0, 8),
        InterpolatoryAxisSpec(0.0, 1.0, 10),
    )
    plan = InterpolatoryMomentPlan.from_separable_factors(
        axes,
        (
            lambda x: np.ones((4, x.shape[0]), dtype=np.float64),
            lambda y: np.ones((4, y.shape[0]), dtype=np.float64),
        ),
        num_tests=4,
        max_dense_elements=100,
    )
    prepared = prepare_interpolatory_moments(plan)
    # 4 * (8 * 10) = 320 > 100 -> dense_weight_matrix refuses, moments still works!
    with pytest.raises(ValueError, match="max_dense_elements"):
        prepared.dense_weight_matrix()
    out = prepared.moments(jnp.ones((8, 10), dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(out - 1.0))) < 1e-14

    # Invalid node rule selector.
    with pytest.raises(ValueError, match="node_rule"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            8,
            node_rule="chebyshev",  # ty: ignore[invalid-argument-type]
        )

    # Invalid axis bounds, node counts, subintervals, frequency.
    with pytest.raises(ValueError, match="strictly less"):
        InterpolatoryAxisSpec(1.0, 1.0, 4)
    with pytest.raises(ValueError, match="strictly less"):
        InterpolatoryAxisSpec(2.0, 1.0, 4)
    with pytest.raises(ValueError, match="at least 2"):
        InterpolatoryAxisSpec(0.0, 1.0, 1)
    with pytest.raises(ValueError, match="positive"):
        InterpolatoryAxisSpec(0.0, 1.0, 4, fine_subintervals=0)
    with pytest.raises(ValueError, match="positive"):
        InterpolatoryAxisSpec(0.0, 1.0, 4, fine_quadrature_order=0)
    with pytest.raises(ValueError, match="nonnegative"):
        axes[0].auto_fine_subintervals(-1.0)

    # Invalid custom nodes contracts.
    with pytest.raises(ValueError, match="custom_nodes is required"):
        InterpolatoryAxisSpec(0.0, 1.0, 4, node_rule="custom")
    with pytest.raises(ValueError, match="only be provided"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            4,
            node_rule="gauss-legendre",
            custom_nodes=np.linspace(0.0, 1.0, 4, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            4,
            node_rule="custom",
            custom_nodes=np.asarray([0.0, 0.5, 0.5, 1.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            4,
            node_rule="custom",
            custom_nodes=np.asarray([0.0, 0.7, 0.3, 1.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="inside"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            4,
            node_rule="custom",
            custom_nodes=np.asarray([-0.1, 0.3, 0.7, 1.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="finite"):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            3,
            node_rule="custom",
            custom_nodes=np.asarray([0.0, np.nan, 1.0], dtype=np.float64),
        )
    with pytest.raises(ValueError):
        InterpolatoryAxisSpec(
            0.0,
            1.0,
            4,
            node_rule="custom",
            custom_nodes=np.asarray([0.0, 0.5, 1.0], dtype=np.float64),
        )

    # @checked boundary on prepare_interpolatory_moments.
    with pytest.raises(TypeError):
        prepare_interpolatory_moments(
            "not-a-plan"  # ty: ignore[invalid-argument-type]
        )

    # Evaluator returning wrong shape or non-finite values.
    bad_shape_plan = InterpolatoryMomentPlan(
        (axes[0],),
        ((lambda x: np.ones((3, x.shape[0]), dtype=np.float64),),),
        num_tests=2,
    )
    with pytest.raises(ValueError, match="must return shape"):
        prepare_interpolatory_moments(bad_shape_plan)

    bad_nan_plan = InterpolatoryMomentPlan(
        (axes[0],),
        ((lambda x: np.full((2, x.shape[0]), np.nan, dtype=np.float64),),),
        num_tests=2,
    )
    with pytest.raises(ValueError, match="non-finite"):
        prepare_interpolatory_moments(bad_nan_plan)

    # Invalid values passed to moments().
    with pytest.raises(ValueError, match="incompatible"):
        prepared.moments(jnp.ones((7, 10), dtype=jnp.float64))
    with pytest.raises(TypeError, match="numeric dtype"):
        prepared.moments(jnp.ones((8, 10), dtype=jnp.bool_))
