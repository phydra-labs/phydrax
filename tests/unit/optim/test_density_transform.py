from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def test_conic_filter_has_positive_normalized_rows_and_preserves_box() -> None:
    plan = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [0.4], [1.1], [2.0]]),
        1.25,
        jnp.ones((4,), dtype="bool"),
        None,
        jnp.asarray([0.2, 0.4, 0.7, 1.1]),
    )
    prepared = plan.prepare()

    coefficients = np.asarray(prepared.operator.coefficients)
    # ty: ignore[missing-union-attribute]
    targets = np.asarray(prepared.operator.relation.target_indices)
    row_sums = np.bincount(targets, weights=coefficients, minlength=4)
    assert np.all(coefficients > 0.0)
    np.testing.assert_allclose(row_sums, 1.0, rtol=0.0, atol=2.0e-15)

    constant = prepared.apply(jnp.full((4,), 0.37))
    bounded = prepared.apply(jnp.asarray([0.0, 0.2, 0.8, 1.0]))
    np.testing.assert_allclose(constant, 0.37, rtol=0.0, atol=2.0e-15)
    assert bool(jnp.all((bounded >= 0.0) & (bounded <= 1.0)))


def test_conic_filter_uses_physical_distance_and_nonuniform_measures() -> None:
    prepared = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [0.5], [2.0]]),
        1.1,
        jnp.ones((3,), dtype="bool"),
        None,
        jnp.asarray([1.0, 3.0, 2.0]),
    ).prepare()

    filtered = prepared.apply(jnp.asarray([0.0, 1.0, 0.25]))
    expected = jnp.asarray(
        [
            (0.6 * 3.0) / (1.1 * 1.0 + 0.6 * 3.0),
            (1.1 * 3.0) / (0.6 * 1.0 + 1.1 * 3.0),
            0.25,
        ]
    )
    np.testing.assert_allclose(filtered, expected, rtol=2.0e-14, atol=2.0e-14)


def test_fixed_region_is_context_not_a_design_input_and_is_restored_exactly() -> None:
    filter_plan = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [1.0], [2.0]]),
        1.5,
        jnp.asarray([False, True, False]),
        jnp.asarray([1.0, 0.0, 0.25]),
    )
    prepared_filter = filter_plan.prepare()

    first = prepared_filter.apply(jnp.asarray([0.1, 0.0, 0.9]))
    second = prepared_filter.apply(jnp.asarray([0.9, 0.0, 0.1]))
    expected_design_value = (0.5 * 1.0 + 0.5 * 0.25) / (0.5 + 1.5 + 0.5)
    np.testing.assert_allclose(first, [1.0, expected_design_value, 0.25])
    np.testing.assert_allclose(second, first)

    transform = phx.optim.DensityTransformPlan(
        filter_plan,
        phx.optim.TanhDensityProjectionPlan(jnp.asarray(0.5)),
    ).prepare()
    physical = transform.apply(jnp.asarray([0.6, 0.0, 0.8]), jnp.asarray(5.0))
    assert float(physical[0]) == 1.0
    assert float(physical[2]) == 0.25


def test_omitted_fixed_density_is_explicit_fixed_void() -> None:
    prepared = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [1.0]]),
        0.0,
        jnp.asarray([True, False]),
    ).prepare()
    np.testing.assert_array_equal(prepared.apply(jnp.asarray([0.4, 0.9])), [0.4, 0.0])


def test_zero_radius_is_identity_on_the_design_region() -> None:
    prepared = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [0.3], [1.8]]),
        0.0,
        jnp.asarray([True, False, True]),
        jnp.asarray([0.0, 0.75, 0.0]),
        jnp.asarray([0.2, 2.0, 0.5]),
    ).prepare()
    result = prepared.apply(jnp.asarray([0.1, 0.2, 0.9]))
    np.testing.assert_array_equal(result, [0.1, 0.75, 0.9])


def test_tanh_projection_is_monotone_bounded_and_supports_dynamic_beta() -> None:
    projection = phx.optim.TanhDensityProjectionPlan(jnp.asarray(0.5))
    density = jnp.linspace(0.0, 1.0, 41)
    low_beta = projection.apply(density, jnp.asarray(1.0))
    high_beta = projection.apply(density, jnp.asarray(12.0))

    assert bool(jnp.all(jnp.diff(low_beta) >= 0.0))
    assert bool(jnp.all(jnp.diff(high_beta) >= 0.0))
    endpoints = jnp.asarray([0, -1])
    np.testing.assert_allclose(low_beta[endpoints], [0.0, 1.0], atol=2.0e-15)
    np.testing.assert_allclose(high_beta[endpoints], [0.0, 1.0], atol=2.0e-15)
    assert float(high_beta[10]) < float(low_beta[10])


def test_radius_eta_beta_and_measures_are_validated() -> None:
    coordinates = jnp.asarray([[0.0], [1.0]])
    mask = jnp.ones((2,), dtype="bool")
    for radius in (-1.0, jnp.nan, jnp.inf):
        with pytest.raises(ValueError, match="radius"):
            phx.optim.ConicDensityFilterPlan(coordinates, radius, mask)

    for measures in (jnp.asarray([1.0, 0.0]), jnp.asarray([1.0, -0.1])):
        with pytest.raises(ValueError, match="measures"):
            phx.optim.ConicDensityFilterPlan(coordinates, 1.0, mask, None, measures)

    for eta in (0.0, 1.0, -0.1, 1.1, jnp.nan, jnp.inf):
        with pytest.raises(ValueError, match="eta"):
            phx.optim.TanhDensityProjectionPlan(eta)

    projection = phx.optim.TanhDensityProjectionPlan(0.5)
    for beta in (0.0, -1.0, jnp.nan, jnp.inf):
        with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="beta"):
            projection.apply(jnp.asarray([0.25, 0.75]), beta)
    with pytest.raises(ValueError, match="scalar"):
        projection.apply(jnp.asarray([0.25, 0.75]), jnp.asarray([2.0]))


def test_sparse_resource_limit_fails_before_route_materialization() -> None:
    plan = phx.optim.ConicDensityFilterPlan(
        jnp.asarray([[0.0], [0.1], [0.2]]),
        1.0,
        jnp.ones((3,), dtype="bool"),
        maximum_connections=4,
    )
    with pytest.raises(ValueError, match="maximum_connections"):
        plan.prepare()


def test_threshold_density_is_binary_inclusive_and_forward_only() -> None:
    density = jnp.asarray([0.0, 0.49, 0.5, 0.9, 1.0])
    binary = phx.optim.threshold_density(density, jnp.asarray(0.5))
    np.testing.assert_array_equal(binary, [0.0, 0.0, 1.0, 1.0, 1.0])

    gradient = jax.grad(lambda value: jnp.sum(phx.optim.threshold_density(value)))(
        density
    )
    np.testing.assert_array_equal(gradient, jnp.zeros_like(density))

    for eta in (-0.1, 1.1, jnp.nan):
        with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="eta"):
            phx.optim.threshold_density(density, eta)


def test_density_transform_vjp_matches_centered_directional_difference() -> None:
    prepared = phx.optim.DensityTransformPlan(
        phx.optim.ConicDensityFilterPlan(
            jnp.asarray([[0.0], [0.5], [1.4], [2.2]]),
            1.6,
            jnp.ones((4,), dtype="bool"),
            None,
            jnp.asarray([0.4, 0.7, 1.1, 0.6]),
        ),
        phx.optim.TanhDensityProjectionPlan(jnp.asarray(0.45)),
    ).prepare()
    density = jnp.asarray([0.22, 0.41, 0.63, 0.78])
    direction = jnp.asarray([0.3, -0.2, 0.1, 0.25])
    cotangent = jnp.asarray([0.7, -0.4, 0.5, 0.2])
    beta = jnp.asarray(3.5)

    _, pullback = jax.vjp(lambda value: prepared.apply(value, beta), density)
    (gradient,) = pullback(cotangent)
    directional_vjp = jnp.vdot(gradient, direction)

    step = 1.0e-4
    upper = jnp.vdot(cotangent, prepared.apply(density + step * direction, beta))
    lower = jnp.vdot(cotangent, prepared.apply(density - step * direction, beta))
    finite_difference = (upper - lower) / (2.0 * step)
    np.testing.assert_allclose(
        directional_vjp,
        finite_difference,
        rtol=2.0e-3,
        atol=2.0e-5,
    )


def _rect_discretization(
    nx: int = 5, ny: int = 5
) -> phx.discretization.FiniteElementDiscretization:
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1)
    triangles = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v0 = i * ny + j
            v1 = (i + 1) * ny + j
            v2 = (i + 1) * ny + (j + 1)
            v3 = i * ny + (j + 1)
            triangles.append([v0, v1, v2])
            triangles.append([v0, v2, v3])
    mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(vertices), jnp.asarray(triangles, dtype=jnp.int32)
    )
    element = phx.discretization.lagrange_element("triangle", 1)
    return phx.discretization.FiniteElementPlan(
        mesh, phx.discretization.FiniteElementFieldSpec("rho", element)
    ).prepare()


def _u_shaped_discretization() -> tuple[
    phx.discretization.FiniteElementDiscretization, np.ndarray
]:
    xs = np.asarray([0.0, 0.2, 0.4, 0.5, 0.7, 0.9], dtype=np.float64)
    ys = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    nx, ny = xs.shape[0], ys.shape[0]
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1)
    triangles = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            # Omit the gap between x=0.4 and x=0.5 above the bottom bridge y=0.2.
            if i == 2 and j >= 1:
                continue
            v0 = i * ny + j
            v1 = (i + 1) * ny + j
            v2 = (i + 1) * ny + (j + 1)
            v3 = i * ny + (j + 1)
            triangles.append([v0, v1, v2])
            triangles.append([v0, v2, v3])
    mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(vertices), jnp.asarray(triangles, dtype=jnp.int32)
    )
    element = phx.discretization.lagrange_element("triangle", 1)
    discretization = phx.discretization.FiniteElementPlan(
        mesh, phx.discretization.FiniteElementFieldSpec("rho", element)
    ).prepare()
    return discretization, vertices


def test_helmholtz_filter_conservation_constants_and_zero_radius() -> None:
    discretization = _rect_discretization(5, 5)
    dof_count = discretization.dof_maps[0].global_dof_count
    mask = jnp.ones((dof_count,), dtype=jnp.bool_)
    radius = 0.6
    plan = phx.optim.HelmholtzDensityFilterPlan(discretization, "rho", radius, mask)
    prepared = plan.prepare()

    assert isinstance(plan, phx.optim.AbstractDensityFilterPlan)
    assert isinstance(prepared, phx.optim.AbstractPreparedDensityFilter)
    assert plan.helmholtz_length == pytest.approx(radius / (2.0 * np.sqrt(3.0)))
    assert float(jnp.sum(plan.measures)) == pytest.approx(1.0, abs=1.0e-12)
    assert bool(jnp.all(plan.measures > 0.0))

    constant = prepared.apply(jnp.full((dof_count,), 0.42))
    np.testing.assert_allclose(constant, 0.42, rtol=1.0e-9, atol=1.0e-10)

    raw = jnp.linspace(0.05, 0.95, dof_count)
    filtered = prepared.apply(raw)
    # Homogeneous Neumann BCs conserve exact FE integral: 1^T M rho_tilde == 1^T M rho.
    np.testing.assert_allclose(
        jnp.sum(plan.measures * filtered),
        jnp.sum(plan.measures * raw),
        rtol=1.0e-9,
        atol=1.0e-10,
    )

    partial_mask = mask.at[:3].set(False)
    fixed = jnp.zeros((dof_count,)).at[:3].set(jnp.asarray([1.0, 0.25, 0.0]))
    zero_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization, "rho", 0.0, partial_mask, fixed
    )
    zero_prepared = zero_plan.prepare()
    candidate = jnp.full((dof_count,), 0.6)
    expected_zero = jnp.where(partial_mask, candidate, fixed)
    np.testing.assert_allclose(zero_prepared.apply(candidate), expected_zero)

    masked_prepared = phx.optim.HelmholtzDensityFilterPlan(
        discretization, "rho", radius, partial_mask, fixed
    ).prepare()
    first = masked_prepared.apply(candidate.at[:3].set(0.1))
    second = masked_prepared.apply(candidate.at[:3].set(0.9))
    np.testing.assert_allclose(first, second, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(first[:3], fixed[:3], rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="mathematical"):
        phx.optim.HelmholtzDensityFilterPlan(
            discretization,
            "rho",
            radius,
            mask,
            linear_policy=phx.linalg.LinearSolvePolicy(
                phx.linalg.PCG(),
                differentiation=phx.linalg.DifferentiationPolicy("none"),
            ),
        )
    with pytest.raises(ValueError, match="radius"):
        phx.optim.HelmholtzDensityFilterPlan(discretization, "rho", -0.1, mask)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="Design density"):
        prepared.apply(jnp.full((dof_count,), 1.2))


def test_helmholtz_filter_no_bleeding_across_u_gap_vs_conic() -> None:
    discretization, vertices = _u_shaped_discretization()
    dof_count = vertices.shape[0]
    mask = jnp.ones((dof_count,), dtype=jnp.bool_)
    radius = 0.35

    left_tip = (vertices[:, 0] <= 0.4 + 1.0e-12) & (vertices[:, 1] >= 0.8 - 1.0e-12)
    right_tip = (vertices[:, 0] >= 0.5 - 1.0e-12) & (vertices[:, 1] >= 0.8 - 1.0e-12)
    raw = jnp.asarray(left_tip, dtype=jnp.float64)

    helmholtz = phx.optim.HelmholtzDensityFilterPlan(
        discretization, "rho", radius, mask
    ).prepare()
    conic = phx.optim.ConicDensityFilterPlan(
        jnp.asarray(vertices),
        radius,
        mask,
        None,
        helmholtz.plan.measures,
    ).prepare()

    helmholtz_out = np.asarray(helmholtz.apply(raw))
    conic_out = np.asarray(conic.apply(raw))

    # Conic filter bleeds across the 0.1 Euclidean gap; Helmholtz respects domain topology.
    conic_right_max = float(np.max(conic_out[right_tip]))
    helmholtz_right_max = float(np.max(np.abs(helmholtz_out[right_tip])))
    assert conic_right_max > 0.25
    assert helmholtz_right_max < 1.0e-3
    assert helmholtz_right_max < 0.01 * conic_right_max
    # Helmholtz still diffuses smoothly down the left arm.
    left_mid = (vertices[:, 0] <= 0.4 + 1.0e-12) & (
        np.abs(vertices[:, 1] - 0.6) < 1.0e-12
    )
    assert float(np.max(helmholtz_out[left_mid])) > 0.05


def test_helmholtz_filter_exact_vjp_and_jvp_vs_finite_differences() -> None:
    discretization = _rect_discretization(4, 4)
    dof_count = discretization.dof_maps[0].global_dof_count
    mask = jnp.ones((dof_count,), dtype=jnp.bool_)
    filter_plan = phx.optim.HelmholtzDensityFilterPlan(discretization, "rho", 0.7, mask)
    prepared_filter = filter_plan.prepare()
    prepared_transform = phx.optim.DensityTransformPlan(
        filter_plan, phx.optim.TanhDensityProjectionPlan(jnp.asarray(0.45))
    ).prepare()

    density = jnp.linspace(0.2, 0.8, dof_count)
    direction = jnp.cos(jnp.arange(dof_count, dtype=jnp.float64)) * 0.25
    cotangent = jnp.sin(jnp.arange(dof_count, dtype=jnp.float64) + 0.5)
    beta = jnp.asarray(3.0)
    step = 1.0e-5

    _, filter_pullback = jax.vjp(prepared_filter.apply, density)
    (filter_grad,) = filter_pullback(cotangent)
    _, filter_jvp = jax.jvp(prepared_filter.apply, (density,), (direction,))
    filter_fd = (
        jnp.vdot(cotangent, prepared_filter.apply(density + step * direction))
        - jnp.vdot(cotangent, prepared_filter.apply(density - step * direction))
    ) / (2.0 * step)
    np.testing.assert_allclose(
        jnp.vdot(filter_grad, direction), filter_fd, rtol=1.0e-5, atol=1.0e-7
    )
    np.testing.assert_allclose(
        jnp.vdot(cotangent, filter_jvp), filter_fd, rtol=1.0e-5, atol=1.0e-7
    )

    _, transform_pullback = jax.vjp(
        lambda value: prepared_transform.apply(value, beta), density
    )
    (transform_grad,) = transform_pullback(cotangent)
    transform_fd = (
        jnp.vdot(cotangent, prepared_transform.apply(density + step * direction, beta))
        - jnp.vdot(cotangent, prepared_transform.apply(density - step * direction, beta))
    ) / (2.0 * step)
    np.testing.assert_allclose(
        jnp.vdot(transform_grad, direction), transform_fd, rtol=1.0e-5, atol=1.0e-7
    )

    jitted_grad = eqx.filter_jit(
        jax.grad(lambda value: jnp.vdot(cotangent, prepared_filter.apply(value)))
    )
    np.testing.assert_allclose(
        jitted_grad(density), filter_grad, rtol=1.0e-9, atol=1.0e-10
    )


def test_helmholtz_filter_policy_fingerprint_and_unknown_field_error() -> None:
    discretization = _rect_discretization(4, 4)
    dof_count = discretization.dof_maps[0].global_dof_count
    mask = jnp.ones((dof_count,), dtype=jnp.bool_)
    radius = 0.5

    base_plan = phx.optim.HelmholtzDensityFilterPlan(discretization, "rho", radius, mask)
    same_plan = phx.optim.HelmholtzDensityFilterPlan(discretization, "rho", radius, mask)
    assert base_plan.filter_id == same_plan.filter_id

    tol_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization,
        "rho",
        radius,
        mask,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            tolerance=phx.linalg.TolerancePolicy(relative=1.0e-6, absolute=1.0e-12),
            preconditioning=phx.linalg.PreconditioningPolicy(
                phx.linalg.JacobiPreconditionerBuilder()
            ),
            differentiation=phx.linalg.DifferentiationPolicy("mathematical"),
            derivative_solve=phx.linalg.LinearDerivativeSolvePolicy(
                relative_tolerance=1.0e-10,
                absolute_tolerance=1.0e-12,
            ),
        ),
    )
    gmres16_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization,
        "rho",
        radius,
        mask,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.GMRES(restart=16),
            differentiation=phx.linalg.DifferentiationPolicy("mathematical"),
        ),
    )
    gmres32_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization,
        "rho",
        radius,
        mask,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.GMRES(restart=32),
            differentiation=phx.linalg.DifferentiationPolicy("mathematical"),
        ),
    )
    no_precond_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization,
        "rho",
        radius,
        mask,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            tolerance=phx.linalg.TolerancePolicy(relative=1.0e-10, absolute=1.0e-12),
            preconditioning=None,
            differentiation=phx.linalg.DifferentiationPolicy("mathematical"),
            derivative_solve=phx.linalg.LinearDerivativeSolvePolicy(
                relative_tolerance=1.0e-10,
                absolute_tolerance=1.0e-12,
            ),
        ),
    )
    deriv_tol_plan = phx.optim.HelmholtzDensityFilterPlan(
        discretization,
        "rho",
        radius,
        mask,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            tolerance=phx.linalg.TolerancePolicy(relative=1.0e-10, absolute=1.0e-12),
            preconditioning=phx.linalg.PreconditioningPolicy(
                phx.linalg.JacobiPreconditionerBuilder()
            ),
            differentiation=phx.linalg.DifferentiationPolicy("mathematical"),
            derivative_solve=phx.linalg.LinearDerivativeSolvePolicy(
                relative_tolerance=1.0e-6,
                absolute_tolerance=1.0e-12,
            ),
        ),
    )
    ids = {
        base_plan.filter_id,
        tol_plan.filter_id,
        gmres16_plan.filter_id,
        gmres32_plan.filter_id,
        no_precond_plan.filter_id,
        deriv_tol_plan.filter_id,
    }
    assert len(ids) == 6

    with pytest.raises(ValueError, match="Unknown finite-element field"):
        phx.optim.HelmholtzDensityFilterPlan(discretization, "missing", radius, mask)
