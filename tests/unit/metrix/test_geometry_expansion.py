#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.metrix._operator_kernels import density_divergence
from phydrax.metrix._stochastic import _divergence_vector_point


def test_immersion_pullback_map_geometry_and_density_calculus() -> None:
    source = phx.metrix.CoordinateChart("plane", ("u", "v"))
    target = phx.metrix.CoordinateChart("space", ("x", "y", "z"))
    immersion = phx.metrix.Immersion(
        source,
        target,
        lambda q: jnp.asarray([q[0], q[1], q[0] * q[1]]),
    )
    point = jnp.asarray([0.2, -0.3])
    report = phx.metrix.validate_immersion(immersion, point)
    ambient = phx.metrix.euclidean_metric(target)
    induced = phx.metrix.pullback_metric(ambient, immersion)
    geometry = phx.metrix.RiemannianMapGeometry(immersion, induced, ambient)

    assert bool(report.valid)
    assert jnp.allclose(
        induced(point),
        immersion.jacobian(point).T @ immersion.jacobian(point),
    )
    assert jnp.allclose(geometry.isometry_residual(point), 0.0, atol=1e-6)
    assert geometry.energy_density(point) == pytest.approx(1.0)

    density = phx.metrix.VolumeDensity(
        lambda q: jnp.exp(q[0]),
        chart=source,
        log_coefficient=lambda q: q[0],
    )
    assert bool(phx.metrix.validate_volume_density(density, point).valid)

    coefficients = jnp.zeros((2, 2, 2)).at[0, 0, 0].set(1.0)
    connection = phx.metrix.CallableAffineConnection(
        lambda q: coefficients,
        chart=source,
    )
    derivative = phx.metrix.affine_covariant_derivative(
        lambda q: jnp.exp(q[0]),
        connection,
        phx.metrix.TensorType(density_weight=1.0),
        jnp.zeros((2,)),
    )
    assert jnp.allclose(derivative, 0.0)


def test_weighted_measure_boundary_and_numerical_geodesic() -> None:
    chart = phx.metrix.CoordinateChart("plane", ("x", "y"))
    metric = phx.metrix.diagonal_metric(
        lambda q: jnp.asarray([4.0, 1.0]),
        chart=chart,
    )
    measure = phx.metrix.WeightedRiemannianMeasure(
        metric,
        lambda q: -0.5 * jnp.dot(q, q),
    )
    point = jnp.asarray([0.3, -0.2])
    value = measure.laplacian(lambda q: q[0] ** 2 + q[1] ** 2, point)
    expected = 2.0 / 4.0 + 2.0 - (point[0] ** 2 / 2.0 + 2.0 * point[1] ** 2)
    assert jnp.allclose(value, expected)

    boundary = phx.metrix.RiemannianHypersurface(
        metric,
        lambda q: jnp.asarray([1.0, 0.0]),
    )
    assert jnp.allclose(boundary.unit_conormal(point), jnp.asarray([2.0, 0.0]))
    assert jnp.allclose(boundary.unit_normal(point), jnp.asarray([0.5, 0.0]))

    euclidean = phx.metrix.euclidean_metric(chart)
    result = phx.metrix.integrate_metric_geodesic(
        euclidean,
        point,
        jnp.asarray([0.4, -0.1]),
        steps=4,
    )
    assert jnp.allclose(result.endpoint, point + jnp.asarray([0.4, -0.1]))
    assert jnp.allclose(result.final_velocity, jnp.asarray([0.4, -0.1]))


def test_exact_geodesic_manifolds_and_intrinsic_statistics() -> None:
    sphere = phx.metrix.SphereManifold(3)
    point = jnp.asarray([1.0, 0.0, 0.0])
    tangent = jnp.asarray([0.0, 0.3, 0.0])
    destination = sphere.exp(point, tangent)
    assert jnp.allclose(sphere.log(point, destination), tangent, atol=1e-6)
    assert sphere.squared_distance(point, destination) == pytest.approx(0.09)

    samples = jnp.asarray([[1.0, 0.0, 0.0], [jnp.cos(0.2), jnp.sin(0.2), 0.0]])
    mean = phx.metrix.frechet_mean(sphere, samples, iterations=8)
    assert jnp.allclose(
        mean.point, jnp.asarray([jnp.cos(0.1), jnp.sin(0.1), 0.0]), atol=1e-5
    )

    spd = phx.metrix.AffineInvariantSPDManifold(2)
    matrix = jnp.eye(2)
    step = jnp.diag(jnp.asarray([0.2, -0.1]))
    target = spd.exp(matrix, step)
    assert jnp.allclose(spd.log(matrix, target), step, atol=1e-6)

    empty = jnp.empty((0, 3))
    with pytest.raises(ValueError, match="at least one sample"):
        phx.metrix.frechet_objective(sphere, point, empty)
    with pytest.raises(ValueError, match="at least one sample"):
        phx.metrix.frechet_mean(sphere, empty)


def test_complex_projective_unitary_and_hpd_geometry() -> None:
    projective = phx.metrix.ComplexProjectiveManifold(2)
    point = jnp.asarray([1.0 + 0.0j, 0.0j])
    tangent = jnp.asarray([0.0j, 0.25 + 0.1j])
    destination = projective.exp(point, tangent)
    phase = jnp.exp(0.7j)
    assert jnp.allclose(
        projective.squared_distance(point, destination),
        projective.squared_distance(phase * point, destination),
    )
    assert jnp.allclose(projective.log(point, destination), tangent, atol=1e-6)
    parameters = {"psi": point}
    parameter_geometry = phx.optim.ParameterGeometry.from_leaf_paths(
        parameters,
        {"['psi']": projective},
    )
    gradient = {"psi": tangent}
    update = parameter_geometry.retract(
        parameters,
        parameter_geometry.egrad_to_rgrad(parameters, gradient),
    )
    assert bool(projective.contains(update["psi"]))

    unitary = phx.metrix.UnitaryGroup(2)
    algebra = jnp.asarray([[0.0j, 0.2j], [0.2j, 0.0j]])
    element = unitary.exp(algebra)
    assert bool(unitary.contains(element))
    assert jnp.allclose(unitary.exp(unitary.log(element)), element, atol=1e-5)

    special = phx.metrix.SpecialUnitaryGroup(2)
    special_element = special.exp(algebra)
    assert bool(special.contains(special_element))

    hpd = phx.metrix.AffineInvariantHPDManifold(2)
    matrix = jnp.asarray([[2.0 + 0.0j, 0.2j], [-0.2j, 1.2 + 0.0j]])
    step = jnp.asarray([[0.1 + 0.0j, 0.03j], [-0.03j, -0.05 + 0.0j]])
    destination = hpd.exp(matrix, step)
    assert bool(hpd.contains(destination))
    assert jnp.allclose(hpd.log(matrix, destination), step, atol=2e-5)


def test_flat_kahler_local_su_and_wirtinger_calculus() -> None:
    chart = phx.metrix.CoordinateChart("complex-line", ("x", "y"))
    convention = phx.metrix.ComplexCoordinateConvention(chart)
    complex_structure = phx.metrix.standard_complex_structure(convention)
    metric = phx.metrix.euclidean_metric(chart)
    hermitian = phx.metrix.HermitianStructure(metric, complex_structure)
    kahler = phx.metrix.KahlerStructure(hermitian)
    points = jnp.asarray([[0.1, -0.2], [0.4, 0.3]])

    assert bool(phx.metrix.validate_kahler_structure(kahler, points).valid)
    derivative, conjugate_derivative = phx.metrix.wirtinger_derivatives(
        lambda q: q[0] + 1j * q[1],
        convention,
        jnp.asarray([0.2, -0.1]),
    )
    assert jnp.allclose(derivative, jnp.asarray([1.0]))
    assert jnp.allclose(conjugate_derivative, 0.0)

    volume = phx.metrix.DifferentialForm(
        lambda q: jnp.asarray([1.0 + 0.0j, 1.0j]),
        chart=chart,
        degree=1,
    )
    structure = phx.metrix.LocalSUNStructure(kahler, volume, volume_bidegree=(1, 0))
    report = phx.metrix.validate_local_su_structure(structure, points)
    assert bool(report.valid)
    assert report.maximum_ricci_residual < 1e-8


def test_hessian_bundle_and_atlas_geometry() -> None:
    chart = phx.metrix.CoordinateChart("source", ("x", "y"))
    hessian = phx.metrix.HessianGeometry(
        lambda q: 0.5 * jnp.dot(q, q),
        chart=chart,
    )
    point = jnp.asarray([0.2, -0.1])
    assert bool(phx.metrix.validate_hessian_geometry(hessian, point).valid)
    assert jnp.allclose(
        hessian.bregman_divergence(jnp.asarray([1.0, 0.0]), jnp.zeros((2,))),
        0.5,
    )

    connection = phx.metrix.VectorBundleConnection(
        lambda q: jnp.zeros((1, 1, 2), dtype="complex128"),
        chart=chart,
        fiber_dimension=1,
    )
    gauge = lambda q: jnp.asarray([[jnp.exp(1j * q[0])]])
    assert jnp.allclose(
        phx.metrix.gauge_curvature_residual(connection, gauge, point),
        0.0,
        atol=1e-6,
    )

    target = phx.metrix.CoordinateChart("target", ("u", "v"))
    transition = phx.metrix.ChartTransition(
        chart,
        target,
        lambda q: jnp.asarray([2.0 * q[0], 3.0 * q[1]]),
        inverse=lambda q: jnp.asarray([q[0] / 2.0, q[1] / 3.0]),
    )
    atlas = phx.metrix.CoordinateAtlas((chart, target), (transition,))
    report = phx.metrix.validate_coordinate_atlas(atlas, (point,))
    assert bool(report.valid)
    field = phx.metrix.PatchwiseScalarField(
        atlas,
        (lambda q: q[0] + q[1], lambda q: q[0] / 2.0 + q[1] / 3.0),
    )
    assert jnp.allclose(field.transition_residual(0, 1, point), 0.0)


def test_sub_riemannian_control_metric_and_hamiltonian_rhs() -> None:
    chart = phx.metrix.CoordinateChart("control", ("x", "y"))
    cometric = phx.metrix.HorizontalCometric(
        lambda q: jnp.eye(2),
        chart,
        2,
        control_metric=lambda q: jnp.diag(jnp.asarray([2.0, 4.0])),
    )
    point = jnp.asarray([0.0, 0.0])
    assert jnp.allclose(cometric(point), jnp.diag(jnp.asarray([0.5, 0.25])))
    state = jnp.asarray([0.0, 0.0, 2.0, 4.0])
    rhs = phx.metrix.sub_riemannian_hamiltonian_rhs(cometric, state)
    assert jnp.allclose(rhs, jnp.asarray([1.0, 1.0, 0.0, 0.0]))
    compiled = jax.jit(
        lambda value: phx.metrix.sub_riemannian_hamiltonian_rhs(cometric, value)
    )
    assert jnp.all(jnp.isfinite(compiled(state)))


@pytest.mark.parametrize(
    ("left_component", "right_component", "sign"),
    [(0, 5, 1), (1, 4, -1), (2, 3, 1)],
)
def test_chern_character_matrix_product_preserves_complement_signs(
    left_component: int, right_component: int, sign: int
) -> None:
    first = 1.0j * jnp.asarray([[1.0, 0.0], [0.0, 2.0]])
    second = 1.0j * jnp.asarray([[3.0, 1.0], [1.0, 4.0]])
    curvature = jnp.zeros((6, 2, 2), dtype=first.dtype)
    curvature = curvature.at[left_component].set(first)
    curvature = curvature.at[right_component].set(second)
    character = phx.metrix.chern_character_form(
        curvature, 2, 4, source_id="analytic-constant-curvature"
    )
    # Tr(A B + B A) = -22; ch_2 = -Tr(F wedge F)/(8 pi^2).
    expected = jnp.asarray([sign * 11.0 / (4.0 * jnp.pi**2)])
    assert jnp.allclose(character.coefficients, expected, atol=1e-12)


@pytest.mark.parametrize("owner", ["density", "connection", "stochastic"])
def test_trace_only_divergence_matches_dense_and_gradient(owner: str) -> None:
    rng = np.random.default_rng(713)
    matrix = jnp.asarray(rng.normal(size=(5, 5)))
    point = jnp.asarray(rng.normal(size=5))
    chart = phx.metrix.CoordinateChart("trace-chart", ("a", "b", "c", "d", "e"))
    metric = phx.metrix.diagonal_metric(lambda q: jnp.exp(0.2 * q), chart=chart)
    connection = phx.metrix.LeviCivitaConnection(metric)
    density = phx.metrix.VolumeDensity(
        lambda q: jnp.exp(jnp.sum(q**2) / 10.0),
        chart=chart,
        log_coefficient=lambda q: jnp.sum(q**2) / 10.0,
    )

    def field(q: jax.Array) -> jax.Array:
        return jnp.sin(matrix @ q) + q**3

    def actual(q: jax.Array) -> jax.Array:
        match owner:
            case "density":
                return density_divergence(field, density, q)
            case "connection":
                return phx.metrix.connection_divergence(field, connection, q)
            case "stochastic":
                return _divergence_vector_point(field, metric, q)
            case _:
                raise ValueError(owner)

    def dense(q: jax.Array) -> jax.Array:
        trace = jnp.trace(jax.jacfwd(field)(q))
        if owner == "density":
            return trace + jnp.dot(field(q), jax.grad(density.log_value)(q))
        return trace + jnp.einsum("iik,k->", connection.coefficients(q), field(q))

    np.testing.assert_allclose(actual(point), dense(point), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(
        jax.grad(actual)(point), jax.grad(dense)(point), atol=2e-11, rtol=2e-12
    )
