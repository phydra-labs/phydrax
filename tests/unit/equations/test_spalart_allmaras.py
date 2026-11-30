from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

import phydrax as phx
from phydrax.applications.compressible_flow import (
    FlatWallDistancePlan,
    SpalartAllmarasManufacturedPlan,
    SpalartAllmarasWallBoundary,
)


def _base_system(
    dimension: int = 2,
    *,
    multispecies: bool = False,
) -> phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem:
    if multispecies:
        schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
            ("N2", "O2"),
            (
                phx.equations.ChemicalPhaseKind.GAS,
                phx.equations.ChemicalPhaseKind.GAS,
            ),
            jnp.asarray((0.0280134, 0.0319988)),
            ("N", "O"),
            jnp.asarray(((2, 0), (0, 2)), dtype=jnp.int32),
            jnp.asarray((0, 0), dtype=jnp.int32),
            gas_standard_pressure=1.0e5,
        )
        calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
            schema,
            jnp.asarray(
                (
                    2.5 * phx.equations.UNIVERSAL_GAS_CONSTANT,
                    2.5 * phx.equations.UNIVERSAL_GAS_CONSTANT,
                )
            ),
            jnp.asarray((0.0, 0.0)),
            reference_temperature=300.0,
            minimum_temperature=100.0,
            maximum_temperature=3000.0,
        )
    else:
        schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
            ("air",),
            (phx.equations.ChemicalPhaseKind.GAS,),
            jnp.asarray((0.02897,)),
            ("air",),
            jnp.asarray(((1,),), dtype=jnp.int32),
            jnp.asarray((0,), dtype=jnp.int32),
            gas_standard_pressure=1.0e5,
        )
        calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
            schema,
            jnp.asarray((2.5 * phx.equations.UNIVERSAL_GAS_CONSTANT,)),
            jnp.asarray((0.0,)),
            reference_temperature=300.0,
            minimum_temperature=100.0,
            maximum_temperature=3000.0,
        )
    thermodynamics = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(schema, calorics),
        phx.equations.ZeroResidualHelmholtzTerm(schema),
    )
    return phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem(
        thermodynamics,
        phx.equations.ConstantTransport(1.0e-5, 0.02),
        dimension,
    )


def _sa_scalar_outputs(
    plan: phx.equations.SpalartAllmarasNegativePlan,
    density: Array,
    molecular: Array,
    working: Array,
    velocity_gradient: Array,
    working_gradient: Array,
    wall_distance: Array,
) -> Array:
    evaluation = plan.evaluate(
        density,
        molecular,
        working,
        velocity_gradient,
        working_gradient,
        wall_distance,
    )
    return jnp.stack(
        (
            evaluation.eddy_viscosity,
            evaluation.modified_strain,
            evaluation.production,
            evaluation.destruction,
            evaluation.cross_diffusion,
            evaluation.source,
            evaluation.diffusion_coefficient,
        )
    )


def test_sa_contracts() -> None:
    plan = phx.equations.SpalartAllmarasNegativePlan()
    gradient = jnp.asarray(((0.0, 2.0), (0.0, 0.0)))
    working_gradient = jnp.asarray((0.01, -0.02))
    positive = plan.evaluate(1.0, 1.0e-5, 2.0e-4, gradient, working_gradient, 0.1)
    negative = plan.evaluate(1.0, 1.0e-5, -5.0e-6, gradient, working_gradient, 0.1)

    assert bool(positive.successful)
    assert bool(negative.successful)
    assert positive.eddy_viscosity > 0.0
    np.testing.assert_allclose(negative.eddy_viscosity, 0.0, atol=0.0)
    assert negative.source > 0.0
    assert positive.diffusion_coefficient > 0.0
    assert negative.diffusion_coefficient > 0.0
    base = _base_system()
    system = phx.equations.SpalartAllmarasCompressibleSystem(base)
    wall = SpalartAllmarasWallBoundary(
        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.asarray((0.0, 0.0)))
    )
    interior = system.primitive_to_conserved(jnp.asarray((1.0, 2.0, 0.0, 500.0, 3.0e-4)))
    exterior = wall.exterior_state(
        system,
        jnp.asarray(0.0),
        interior,
        jnp.asarray((0.5, 0.1)),
        jnp.asarray((0.0, -1.0)),
        1,
        None,
    )
    np.testing.assert_allclose(
        0.5 * (system.working_variable(interior) + system.working_variable(exterior)),
        0.0,
        atol=1.0e-12,
    )

    centers = jnp.asarray((((0.25, 0.1), (0.25, 0.3)), ((0.75, 0.1), (0.75, 0.3))))
    distance = FlatWallDistancePlan(1, 0.0, "lower").prepare(
        centers, geometry_id="flat-test"
    )
    np.testing.assert_allclose(distance.distance, centers[..., 1], atol=0.0)
    system = phx.equations.SpalartAllmarasCompressibleSystem(_base_system())
    manufactured = SpalartAllmarasManufacturedPlan(
        system,
        lambda point, args: jnp.asarray(
            (
                1.0 + 0.02 * point[0],
                0.3 + 0.1 * point[1],
                0.05 * point[0],
                500.0 + 3.0 * point[1],
                2.0e-4 + 1.0e-5 * point[0],
            )
        ),
        lambda point, args: point[1] + 0.5,
        case_id="sa-negative-manufactured",
    )
    points = jnp.asarray(((0.2, 0.3), (0.7, 0.6)))
    evidence = manufactured.evaluate(points)

    assert bool(jnp.all(evidence.successful))
    assert evidence.exact_rate.shape == (2, system.component_count)
    assert jnp.all(jnp.isfinite(evidence.exact_rate))


def test_sa_system_roundtrip_diffusion_and_source_ledger() -> None:
    base = _base_system()
    system = phx.equations.SpalartAllmarasCompressibleSystem(base)

    def state_at(y: Array) -> Array:
        primitive = jnp.asarray((1.0, y, 0.0, 500.0, 2.0e-4))
        return system.primitive_to_conserved(primitive)

    state = state_at(jnp.asarray(0.1))
    derivative = jax.jacfwd(state_at)(jnp.asarray(0.1))
    gradient = jnp.stack((jnp.zeros_like(derivative), derivative), axis=-1)
    arguments = phx.equations.SpalartAllmarasArguments(jnp.asarray(0.1))
    diffusion = system.diffusion_evaluation(state, gradient, arguments)

    assert bool(diffusion.successful)
    assert diffusion.flux.shape == (system.component_count, system.dimension)
    assert diffusion.source.shape == (system.component_count,)
    np.testing.assert_allclose(diffusion.source[system.energy_index], 0.0, atol=0.0)
    assert diffusion.source[system.turbulence_index] != 0.0
    np.testing.assert_allclose(
        system.conserved_to_primitive(state),
        jnp.asarray((1.0, 0.1, 0.0, 500.0, 2.0e-4)),
        rtol=2.0e-6,
        atol=2.0e-6,
    )
    assert bool(system.admissible(state))
    assert system.maximum_diffusivity(state, arguments) > 0.0


def test_sa_negative_noft2_c1_continuity_and_negative_production() -> None:
    assert get_args(phx.equations.SpalartAllmarasVariant) == (
        "sa-negative-noft2",
        "sa-negative",
    )
    plan = phx.equations.SpalartAllmarasNegativePlan()
    assert plan.variant == "sa-negative-noft2"
    assert plan.ct3 == 0.0
    assert plan.ct4 == 0.5
    assert plan.minimum_working_ratio == -10.0

    density = jnp.asarray(1.2)
    molecular = jnp.asarray(1.0e-5)
    vorticity = 2.0
    gradient = jnp.asarray(((0.0, vorticity), (0.0, 0.0)))
    working_gradient = jnp.asarray((0.0, 0.0))
    wall_distance = jnp.asarray(0.1)

    for chi in (-0.5, -3.0, -7.1):
        working = jnp.asarray(chi * 1.0e-5)
        evaluation = plan.evaluate(
            density, molecular, working, gradient, working_gradient, wall_distance
        )
        assert bool(evaluation.successful)
        assert evaluation.production < 0.0
        np.testing.assert_allclose(
            evaluation.production,
            plan.cb1 * vorticity * working,
            rtol=1.0e-12,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            evaluation.destruction,
            -plan.cw1 * (working / wall_distance) ** 2,
            rtol=1.0e-12,
            atol=1.0e-15,
        )
        assert evaluation.diffusion_coefficient > 0.0

    inadmissible = plan.evaluate(
        density,
        molecular,
        jnp.asarray(-11.0 * 1.0e-5),
        gradient,
        working_gradient,
        wall_distance,
    )
    assert not bool(inadmissible.successful)

    def production_of(working_value: Array) -> Array:
        return plan.evaluate(
            density, molecular, working_value, gradient, working_gradient, wall_distance
        ).production

    expected_slope = plan.cb1 * vorticity
    eps = jnp.asarray(1.0e-10)
    slope_left = jax.grad(production_of)(-eps)
    slope_zero = jax.grad(production_of)(jnp.asarray(0.0))
    slope_right = jax.grad(production_of)(eps)
    np.testing.assert_allclose(slope_left, expected_slope, rtol=1.0e-6)
    np.testing.assert_allclose(slope_zero, expected_slope, rtol=1.0e-6)
    np.testing.assert_allclose(slope_right, expected_slope, rtol=1.0e-6)
    np.testing.assert_allclose(production_of(jnp.asarray(0.0)), 0.0, atol=0.0)


def test_sa_negative_with_ft2_formulas_and_c1_continuity() -> None:
    noft2 = phx.equations.SpalartAllmarasNegativePlan("sa-negative-noft2")
    with_ft2 = phx.equations.SpalartAllmarasNegativePlan("sa-negative")
    assert with_ft2.variant == "sa-negative"
    assert with_ft2.ct3 == 1.2
    assert with_ft2.ct4 == 0.5
    assert with_ft2.plan_id != noft2.plan_id

    density = jnp.asarray(1.2)
    molecular = jnp.asarray(1.0e-5)
    vorticity = 2.5
    gradient = jnp.asarray(((0.0, vorticity), (0.0, 0.0)))
    working_gradient = jnp.asarray((0.0, 0.0))
    wall_distance = jnp.asarray(0.1)

    chi_pos = 1.5
    working_pos = jnp.asarray(chi_pos * 1.0e-5)
    eval_noft2 = noft2.evaluate(
        density, molecular, working_pos, gradient, working_gradient, wall_distance
    )
    eval_ft2 = with_ft2.evaluate(
        density, molecular, working_pos, gradient, working_gradient, wall_distance
    )
    expected_ft2 = with_ft2.ct3 * np.exp(-with_ft2.ct4 * chi_pos**2)
    np.testing.assert_allclose(
        eval_ft2.production,
        (1.0 - expected_ft2) * eval_noft2.production,
        rtol=1.0e-12,
    )
    expected_destruction_delta = (
        -(with_ft2.cb1 / with_ft2.kappa**2)
        * expected_ft2
        * (float(working_pos) / float(wall_distance)) ** 2
    )
    np.testing.assert_allclose(
        eval_ft2.destruction - eval_noft2.destruction,
        expected_destruction_delta,
        rtol=1.0e-12,
        atol=1.0e-18,
    )

    working_neg = jnp.asarray(-3.0 * 1.0e-5)
    eval_neg = with_ft2.evaluate(
        density, molecular, working_neg, gradient, working_gradient, wall_distance
    )
    assert bool(eval_neg.successful)
    np.testing.assert_allclose(
        eval_neg.production,
        with_ft2.cb1 * (1.0 - with_ft2.ct3) * vorticity * working_neg,
        rtol=1.0e-12,
    )
    assert eval_neg.production > 0.0

    def production_of(working_value: Array) -> Array:
        return with_ft2.evaluate(
            density, molecular, working_value, gradient, working_gradient, wall_distance
        ).production

    expected_slope = with_ft2.cb1 * (1.0 - with_ft2.ct3) * vorticity
    eps = jnp.asarray(1.0e-10)
    np.testing.assert_allclose(jax.grad(production_of)(-eps), expected_slope, rtol=1.0e-6)
    np.testing.assert_allclose(
        jax.grad(production_of)(jnp.asarray(0.0)), expected_slope, rtol=1.0e-6
    )
    np.testing.assert_allclose(jax.grad(production_of)(eps), expected_slope, rtol=1.0e-6)

    system = phx.equations.SpalartAllmarasCompressibleSystem(_base_system(), with_ft2)
    admissible_neg = system.primitive_to_conserved(
        jnp.asarray((1.0, 2.0, 0.0, 500.0, -3.0e-5))
    )
    inadmissible_neg = system.primitive_to_conserved(
        jnp.asarray((1.0, 2.0, 0.0, 500.0, -1.1e-4))
    )
    assert bool(system.admissible(admissible_neg))
    assert not bool(system.admissible(inadmissible_neg))


def test_sa_negative_plan_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="variant"):
        phx.equations.SpalartAllmarasNegativePlan(
            "sa-standard"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="variant"):
        phx.equations.SpalartAllmarasNegativePlan(
            123  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="real float"):
        phx.equations.SpalartAllmarasNegativePlan(sigma=True)
    with pytest.raises(TypeError, match="real float"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative", ct3=True)
    with pytest.raises(TypeError, match="real float"):
        phx.equations.SpalartAllmarasNegativePlan(minimum_working_ratio=False)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative-noft2", ct3=1.2)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative-noft2", ct3=-0.1)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative", ct3=0.0)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative", ct3=-0.5)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan("sa-negative", ct4=0.0)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan(cv2=0.7, cv3=0.7)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan(cv2=0.8, cv3=0.7)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan(cv2=0.7, cv3=1.0)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan(minimum_working_ratio=0.0)
    with pytest.raises(ValueError, match="SA-neg"):
        phx.equations.SpalartAllmarasNegativePlan(minimum_working_ratio=0.5)

    plan = phx.equations.SpalartAllmarasNegativePlan()
    for bad_gradient in (jnp.asarray(1.0), jnp.asarray((1.0, 2.0))):
        with pytest.raises(ValueError, match="at least two axes"):
            plan.evaluate(1.0, 1.0e-5, 2.0e-4, bad_gradient, jnp.asarray((0.0, 0.0)), 0.1)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "variant",
    ("sa-negative-noft2", "sa-negative"),
    ids=("noft2", "ft2"),
)
@pytest.mark.parametrize(
    ("working_ratio", "shear"),
    (
        pytest.param(0.0, 0.0, id="freestream-zero-working"),
        pytest.param(5.0, 0.0, id="freestream-positive-fv2-negative"),
        pytest.param(-3.0, 0.0, id="freestream-negative-chi-minus-3"),
        pytest.param(0.0, 2.0, id="sheared-zero-working"),
        pytest.param(-3.0, 2.0, id="sheared-negative-chi-minus-3"),
        pytest.param(-7.1, 2.0, id="sheared-negative-chi-minus-cv1"),
        pytest.param(16.0 ** (1.0 / 3.0), 2.0, id="sheared-positive-chi-cn1-cbrt"),
    ),
)
def test_sa_ad_finiteness_jvp_and_vjp(
    variant: phx.equations.SpalartAllmarasVariant,
    working_ratio: float,
    shear: float,
) -> None:
    plan = phx.equations.SpalartAllmarasNegativePlan(variant)
    density = jnp.asarray(1.2, dtype=jnp.float64)
    molecular = jnp.asarray(1.0e-5, dtype=jnp.float64)
    working = jnp.asarray(working_ratio * 1.0e-5, dtype=jnp.float64)
    velocity_gradient = jnp.asarray(((0.0, shear), (0.0, 0.0)), dtype=jnp.float64)
    working_gradient = jnp.asarray((0.01, -0.02), dtype=jnp.float64)
    wall_distance = jnp.asarray(0.1, dtype=jnp.float64)
    inputs = (
        density,
        molecular,
        working,
        velocity_gradient,
        working_gradient,
        wall_distance,
    )

    def outputs_fn(
        rho: Array,
        nu: Array,
        nu_tilde: Array,
        vel_grad: Array,
        nu_grad: Array,
        dist: Array,
    ) -> Array:
        return _sa_scalar_outputs(plan, rho, nu, nu_tilde, vel_grad, nu_grad, dist)

    primals = outputs_fn(*inputs)
    assert bool(jnp.all(jnp.isfinite(primals)))

    jacobians = jax.jacfwd(outputs_fn, argnums=(0, 1, 2, 3, 4, 5))(*inputs)
    for jacobian in jacobians:
        assert bool(jnp.all(jnp.isfinite(jacobian)))

    def scalar_objective(
        rho: Array,
        nu: Array,
        nu_tilde: Array,
        vel_grad: Array,
        nu_grad: Array,
        dist: Array,
    ) -> Array:
        return jnp.sum(outputs_fn(rho, nu, nu_tilde, vel_grad, nu_grad, dist))

    gradients = jax.grad(scalar_objective, argnums=(0, 1, 2, 3, 4, 5))(*inputs)
    for gradient in gradients:
        assert bool(jnp.all(jnp.isfinite(gradient)))


@pytest.mark.strict_jax
def test_sa_batched_evaluation_strict_jax() -> None:
    plan = phx.equations.SpalartAllmarasNegativePlan("sa-negative")
    density = jnp.asarray((1.0, 1.2, 0.9), dtype=jnp.float64)
    molecular = jnp.asarray((1.0e-5, 1.2e-5, 1.5e-5), dtype=jnp.float64)
    working = jnp.asarray((-3.0e-5, 0.0, 2.0e-4), dtype=jnp.float64)
    velocity_gradient = jnp.asarray(
        (
            ((0.0, 0.0), (0.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0)),
            ((0.0, 3.0), (0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    working_gradient = jnp.asarray(
        ((0.0, 0.0), (0.01, -0.01), (0.02, 0.03)), dtype=jnp.float64
    )
    wall_distance = jnp.asarray((0.1, 0.2, 0.3), dtype=jnp.float64)

    evaluation = plan.evaluate(
        density, molecular, working, velocity_gradient, working_gradient, wall_distance
    )
    assert bool(jnp.all(evaluation.successful))
    assert evaluation.source.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(evaluation.source)))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("dimension", "multispecies", "normal_tuple", "working_value"),
    (
        pytest.param(1, False, (1.0,), 2.0e-4, id="1d-single-unit"),
        pytest.param(1, False, (-1.7,), -3.0e-5, id="1d-single-scaled-negative"),
        pytest.param(2, False, (0.6, 0.8), 2.0e-4, id="2d-single-rotated"),
        pytest.param(2, False, (1.5, -0.9), -3.0e-5, id="2d-single-scaled-negative"),
        pytest.param(3, False, (0.3, -0.4, 0.8660254037844386), 2.5e-4, id="3d-single"),
        pytest.param(2, True, (0.6, 0.8), 2.0e-4, id="2d-multispecies-rotated"),
        pytest.param(
            3,
            True,
            (0.4, 0.8, -0.4472135954999579),
            -2.0e-5,
            id="3d-multispecies-negative",
        ),
    ),
)
def test_sa_compressible_eigensystem_exact(
    dimension: int,
    multispecies: bool,
    normal_tuple: tuple[float, ...],
    working_value: float,
) -> None:
    system = phx.equations.SpalartAllmarasCompressibleSystem(
        _base_system(dimension, multispecies=multispecies)
    )
    assert isinstance(system, phx.equations.AbstractCharacteristicSystem)
    assert isinstance(system, phx.equations.AbstractNormalCharacteristicSystem)
    assert isinstance(system, phx.equations.AbstractNormalFrameSystem)

    species_left = (0.7, 0.35) if multispecies else (1.1,)
    species_right = (0.85, 0.25) if multispecies else (0.95,)
    velocity_left = tuple(120.0 + 35.0 * axis for axis in range(dimension))
    velocity_right = tuple(90.0 - 20.0 * axis for axis in range(dimension))
    primitive_left = jnp.asarray(
        (*species_left, *velocity_left, 480.0, working_value), dtype=jnp.float64
    )
    primitive_right = jnp.asarray(
        (*species_right, *velocity_right, 530.0, working_value * 1.4),
        dtype=jnp.float64,
    )
    left = system.primitive_to_conserved(primitive_left)
    right = system.primitive_to_conserved(primitive_right)
    normal = jnp.asarray(normal_tuple, dtype=jnp.float64)

    left_matrix, right_matrix, speeds = system.normal_eigensystem(left, right, normal)
    identity = jnp.eye(system.component_count, dtype=jnp.float64)
    np.testing.assert_allclose(left_matrix @ right_matrix, identity, atol=5.0e-12)
    # Energy-row entries in SI units scale as O(1e5), so R_gas @ L_gas has
    # O(1e-11) floating-point rounding in the gas energy row; the SA row is exact.
    right_left = right_matrix @ left_matrix
    np.testing.assert_allclose(right_left, identity, atol=1.0e-10)
    np.testing.assert_allclose(
        right_left[system.turbulence_index],
        identity[system.turbulence_index],
        atol=1.0e-14,
    )

    average_state = system.primitive_to_conserved(
        0.5 * (primitive_left + primitive_right)
    )
    flux_jacobian = jax.jacfwd(lambda state: system.physical_normal_flux(state, normal))(
        average_state
    )
    reconstructed = (right_matrix * speeds[None, :]) @ left_matrix
    np.testing.assert_allclose(reconstructed, flux_jacobian, rtol=1.0e-10, atol=1.0e-10)

    for axis in range(dimension):
        left_axis, right_axis, speeds_axis = system.eigensystem(left, right, axis)
        unit_axis = jax.nn.one_hot(axis, dimension, dtype=jnp.float64)
        left_n, right_n, speeds_n = system.normal_eigensystem(left, right, unit_axis)
        np.testing.assert_allclose(left_axis, left_n, atol=1.0e-14)
        np.testing.assert_allclose(right_axis, right_n, atol=1.0e-14)
        np.testing.assert_allclose(speeds_axis, speeds_n, atol=1.0e-14)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "dtype",
    (jnp.float32, jnp.float64),
    ids=("float32", "float64"),
)
def test_sa_compressible_eigensystem_batched(
    dtype: DTypeLike,
) -> None:
    system = phx.equations.SpalartAllmarasCompressibleSystem(
        _base_system(2, multispecies=True)
    )
    left = system.primitive_to_conserved(
        jnp.asarray((0.7, 0.35, 120.0, 155.0, 480.0, 2.0e-4), dtype=dtype)
    )
    right = system.primitive_to_conserved(
        jnp.asarray((0.85, 0.25, 90.0, 70.0, 530.0, -3.0e-5), dtype=dtype)
    )
    normal = jnp.asarray((0.6, 0.8), dtype=dtype)
    batched_left = jnp.stack((left, right), axis=0)
    batched_right = jnp.stack((right, left), axis=0)
    left_b, right_b, speeds_b = system.normal_eigensystem(
        batched_left, batched_right, normal
    )
    assert left_b.dtype == dtype
    assert right_b.dtype == dtype
    assert speeds_b.dtype == dtype
    identity = jnp.eye(system.component_count, dtype=dtype)
    assert left_b.shape == (2, system.component_count, system.component_count)
    assert right_b.shape == (2, system.component_count, system.component_count)
    assert speeds_b.shape == (2, system.component_count)
    atol = 1.0e-4 if dtype == jnp.float32 else 1.0e-12
    np.testing.assert_allclose(
        left_b @ right_b,
        jnp.broadcast_to(identity, (2, system.component_count, system.component_count)),
        atol=atol,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "shear",
    (
        pytest.param(0.5, id="r-around-1"),
        pytest.param(0.05, id="r-around-5"),
        pytest.param(0.02, id="r-around-8"),
        pytest.param(0.001, id="r-saturated-10"),
    ),
)
def test_sa_fw_float32_vs_float64_primal_and_ad_accuracy(shear: float) -> None:
    plan = phx.equations.SpalartAllmarasNegativePlan("sa-negative-noft2")

    def eval_destruction_and_grad(
        dtype: DTypeLike,
    ) -> tuple[Array, Array, Array]:
        density = jnp.asarray(1.2, dtype=dtype)
        molecular = jnp.asarray(1.0e-5, dtype=dtype)
        working = jnp.asarray(5.0e-4, dtype=dtype)
        velocity_gradient = jnp.asarray(((0.0, shear), (0.0, 0.0)), dtype=dtype)
        working_gradient = jnp.asarray((0.01, -0.02), dtype=dtype)
        wall_distance = jnp.asarray(0.05, dtype=dtype)

        def destruction_of(nu_tilde: Array, vel_grad: Array) -> Array:
            return plan.evaluate(
                density, molecular, nu_tilde, vel_grad, working_gradient, wall_distance
            ).destruction

        primal = destruction_of(working, velocity_gradient)
        grad_w, grad_vg = jax.grad(destruction_of, argnums=(0, 1))(
            working, velocity_gradient
        )
        jac_w = jax.jacfwd(destruction_of, argnums=0)(working, velocity_gradient)
        assert bool(jnp.isfinite(jac_w))
        return primal, grad_w, grad_vg

    p32, gw32, gvg32 = eval_destruction_and_grad(jnp.float32)
    p64, gw64, gvg64 = eval_destruction_and_grad(jnp.float64)
    assert bool(jnp.isfinite(p32))
    assert bool(jnp.isfinite(gw32))
    assert bool(jnp.all(jnp.isfinite(gvg32)))
    np.testing.assert_allclose(float(p32), float(p64), rtol=1.0e-4, atol=1.0e-10)
    np.testing.assert_allclose(float(gw32), float(gw64), rtol=1.0e-3, atol=1.0e-8)
    np.testing.assert_allclose(
        np.asarray(gvg32, dtype=np.float64),
        np.asarray(gvg64, dtype=np.float64),
        rtol=1.0e-3,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "variant",
    ("sa-negative-noft2", "sa-negative"),
    ids=("noft2", "ft2"),
)
@pytest.mark.parametrize(
    "dtype",
    (jnp.float32, jnp.float64),
    ids=("float32", "float64"),
)
@pytest.mark.parametrize(
    ("molecular_value", "working_value", "distance_value"),
    (
        pytest.param(0.0, 2.0e-4, 0.1, id="zero-mu-positive-working"),
        pytest.param(0.0, 0.0, 0.1, id="zero-mu-zero-working"),
        pytest.param(0.0, -3.0e-5, 0.1, id="zero-mu-negative-working"),
        pytest.param(1.0e-5, 2.0e-4, 0.0, id="zero-dist-positive-working"),
        pytest.param(1.0e-5, 0.0, 0.0, id="zero-dist-zero-working"),
        pytest.param(1.0e-5, -3.0e-5, 0.0, id="zero-dist-negative-working"),
        pytest.param(0.0, -3.0e-5, 0.0, id="zero-mu-zero-dist-negative"),
    ),
)
def test_sa_zero_molecular_and_wall_distance_finite_outputs_and_ad(
    variant: phx.equations.SpalartAllmarasVariant,
    dtype: DTypeLike,
    molecular_value: float,
    working_value: float,
    distance_value: float,
) -> None:
    plan = phx.equations.SpalartAllmarasNegativePlan(variant)
    inputs = (
        jnp.asarray(1.2, dtype=dtype),
        jnp.asarray(molecular_value, dtype=dtype),
        jnp.asarray(working_value, dtype=dtype),
        jnp.asarray(((0.0, 2.0), (0.0, 0.0)), dtype=dtype),
        jnp.asarray((0.01, -0.02), dtype=dtype),
        jnp.asarray(distance_value, dtype=dtype),
    )

    evaluation = plan.evaluate(*inputs)
    assert not bool(evaluation.successful)
    assert bool(evaluation.finite)

    def outputs_fn(
        rho: Array,
        nu: Array,
        nu_tilde: Array,
        vel_grad: Array,
        nu_grad: Array,
        dist: Array,
    ) -> Array:
        return _sa_scalar_outputs(plan, rho, nu, nu_tilde, vel_grad, nu_grad, dist)

    primals = outputs_fn(*inputs)
    assert primals.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(primals)))

    for jacobian in jax.jacfwd(outputs_fn, argnums=(0, 1, 2, 3, 4, 5))(*inputs):
        assert bool(jnp.all(jnp.isfinite(jacobian)))

    def scalar_objective(
        rho: Array,
        nu: Array,
        nu_tilde: Array,
        vel_grad: Array,
        nu_grad: Array,
        dist: Array,
    ) -> Array:
        return jnp.sum(outputs_fn(rho, nu, nu_tilde, vel_grad, nu_grad, dist))

    for gradient in jax.grad(scalar_objective, argnums=(0, 1, 2, 3, 4, 5))(*inputs):
        assert bool(jnp.all(jnp.isfinite(gradient)))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("dimension", "multispecies", "normal_tuple"),
    (
        pytest.param(1, False, (1.0,), id="1d"),
        pytest.param(2, False, (0.6, 0.8), id="2d-single"),
        pytest.param(2, True, (-0.8, 0.6), id="2d-multispecies"),
        pytest.param(3, False, (0.3, -0.4, 0.8660254037844386), id="3d-single"),
    ),
)
def test_sa_normal_frame_rotation_roundtrip_and_equivariance(
    dimension: int,
    multispecies: bool,
    normal_tuple: tuple[float, ...],
) -> None:
    system = phx.equations.SpalartAllmarasCompressibleSystem(
        _base_system(dimension, multispecies=multispecies)
    )
    species = (0.7, 0.35) if multispecies else (1.1,)
    velocity = tuple(110.0 - 25.0 * axis for axis in range(dimension))
    state = system.primitive_to_conserved(
        jnp.asarray((*species, *velocity, 500.0, 2.5e-4), dtype=jnp.float64)
    )
    normal = jnp.asarray(normal_tuple, dtype=jnp.float64)

    rotated_state = system.rotate_state_to_normal_frame(state, normal)
    np.testing.assert_allclose(
        rotated_state[..., system.turbulence_index],
        state[..., system.turbulence_index],
        atol=0.0,
    )
    np.testing.assert_allclose(
        system.rotate_flux_from_normal_frame(rotated_state, normal),
        state,
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    normal_flux = system.physical_normal_flux(state, normal)
    rotated_flux = system.rotate_flux_to_normal_frame(normal_flux, normal)
    np.testing.assert_allclose(
        rotated_flux[..., system.turbulence_index],
        normal_flux[..., system.turbulence_index],
        atol=0.0,
    )
    np.testing.assert_allclose(
        system.rotate_flux_from_normal_frame(rotated_flux, normal),
        normal_flux,
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    axis_zero_rotated_flux = system.physical_flux(rotated_state, 0)
    np.testing.assert_allclose(
        system.rotate_flux_from_normal_frame(axis_zero_rotated_flux, normal),
        normal_flux,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.parametrize(
    "geometry_kind",
    ("structured", "unstructured", "triangle"),
    ids=("structured", "unstructured", "triangle"),
)
def test_hllc_compilation_admission_for_mixture_and_sa_systems(
    geometry_kind: str,
) -> None:
    ns_base = _base_system(dimension=2)
    euler_base = ns_base.inviscid
    sa_system = phx.equations.SpalartAllmarasCompressibleSystem(ns_base)
    shallow = phx.equations.ShallowWaterSystem(2)
    vertices = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
    )
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(2, periodic=True),
            phx.discretization.UniformCellAxisSpec(2, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.stack((jnp.zeros(2), jnp.ones(2))))

    def compile_case(
        system: phx.equations.AbstractConservationSystem,
        solver: phx.discretization.HLLCFluxPlan | phx.discretization.EinfeldtHLLFluxPlan,
    ) -> phx.equations.CompiledConservationProblem:
        if geometry_kind == "structured":
            discretization = phx.discretization.FiniteVolumePlan(
                grid, component_names=system.component_names
            ).prepare()
            boundaries = phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y"))
            method = phx.discretization.FiniteVolumeMethodPlan(
                phx.discretization.PiecewiseConstantReconstruction(), solver
            )
        elif geometry_kind == "unstructured":
            discretization = phx.discretization.UnstructuredFiniteVolumePlan(
                vertices,
                quadrilaterals=np.asarray(((0, 1, 2, 3),), dtype=np.int32),
                component_names=system.component_names,
            ).prepare()
            boundaries = phx.discretization.UnstructuredFiniteVolumeBoundarySet(
                discretization.boundary_patch_names,
                {
                    name: phx.discretization.ExtrapolationBoundary()
                    for name in discretization.boundary_patch_names
                },
            )
            method = phx.discretization.UnstructuredFiniteVolumeMethodPlan(
                phx.discretization.PiecewiseConstantReconstruction(), solver
            )
        else:
            discretization = phx.discretization.TriangleFiniteVolumePlan(
                vertices,
                np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32),
                component_names=system.component_names,
            ).prepare()
            boundaries = phx.discretization.TriangleFiniteVolumeBoundarySet(
                discretization.boundary_patch_names,
                {
                    name: phx.discretization.ExtrapolationBoundary()
                    for name in discretization.boundary_patch_names
                },
            )
            method = phx.discretization.TriangleFiniteVolumeMethodPlan(
                phx.discretization.PiecewiseConstantReconstruction(), solver
            )
        problem = phx.equations.ConservationProblemIR(
            f"hllc-admission-{geometry_kind}", "state", system, boundaries
        )
        return phx.equations.compile_conservation_problem(problem, discretization, method)

    hllc = phx.discretization.HLLCFluxPlan()
    einfeldt = phx.discretization.EinfeldtHLLFluxPlan()
    for system in (euler_base, ns_base, sa_system):
        compiled = compile_case(system, hllc)
        assert compiled.problem.system.system_id == system.system_id
        with pytest.raises(ValueError, match="Euler-compatible"):
            compile_case(system, einfeldt)
    with pytest.raises(ValueError, match="Euler-compatible"):
        compile_case(shallow, hllc)
