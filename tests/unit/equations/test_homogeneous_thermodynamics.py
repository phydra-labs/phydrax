#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

import phydrax as phx


R = phx.equations.UNIVERSAL_GAS_CONSTANT


def _model() -> phx.equations.HomogeneousHelmholtzPlan:
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("A", "B"),
        (
            phx.equations.ChemicalPhaseKind.GAS,
            phx.equations.ChemicalPhaseKind.GAS,
        ),
        jnp.asarray((0.002, 0.028)),
        ("A", "B"),
        jnp.asarray(((1, 0), (0, 1)), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    thermodynamics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray(((2.5 * R,), (3.0 * R,))),
        jnp.asarray((1.0e4, 2.0e4)),
        reference_molar_entropy=jnp.asarray((100.0, 120.0)),
        reference_temperature=300.0,
        minimum_temperature=200.0,
        maximum_temperature=2000.0,
    )
    ideal = phx.equations.IdealGasReferenceHelmholtzTerm(schema, thermodynamics)
    return phx.equations.HomogeneousHelmholtzPlan(
        ideal, phx.equations.ZeroResidualHelmholtzTerm(schema)
    )


def _polynomial_cv_model() -> phx.equations.HomogeneousHelmholtzPlan:
    base = _model()
    poly_thermo = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        base.schema,
        jnp.asarray(((2.5 * R, 1.0e-3 * R), (3.0 * R, 1.5e-3 * R))),
        jnp.asarray((1.0e4, 2.0e4)),
        reference_molar_entropy=jnp.asarray((100.0, 120.0)),
        reference_temperature=300.0,
        minimum_temperature=200.0,
        maximum_temperature=2000.0,
    )
    return phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(base.schema, poly_thermo),
        phx.equations.ZeroResidualHelmholtzTerm(base.schema),
    )


def _nasa7_model() -> phx.equations.HomogeneousHelmholtzPlan:
    base = _model()
    coefficients = jnp.asarray(
        (
            ((3.5, 1.0e-4, 0.0, 0.0, 0.0, 100.0, 5.0),),
            ((4.0, 1.5e-4, 0.0, 0.0, 0.0, 200.0, 6.0),),
        )
    )
    nasa_thermo = phx.equations.NASASpeciesThermodynamicsPlan(
        base.schema,
        phx.equations.NASAPolynomialKind.NASA7,
        coefficients,
        jnp.asarray(((200.0,), (200.0,))),
        jnp.asarray(((2000.0,), (2000.0,))),
    )
    return phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(base.schema, nasa_thermo),
        phx.equations.ZeroResidualHelmholtzTerm(base.schema),
    )


def test_ideal_mixture_helmholtz_derives_consistent_caloric_state() -> None:
    model = _model()
    temperature = jnp.asarray(700.0)
    density = jnp.asarray(3.0)
    composition = jnp.asarray((0.25, 0.75))

    state = model.evaluate(temperature, density, composition)
    chemical = model.evaluate_chemical(temperature, density, composition)

    np.testing.assert_allclose(state.pressure, density * R * temperature, rtol=1e-11)
    np.testing.assert_allclose(
        state.molar_enthalpy,
        state.molar_internal_energy + state.pressure / density,
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        state.molar_gibbs_energy,
        jnp.sum(composition * chemical.chemical_potential),
        rtol=1e-9,
    )
    np.testing.assert_allclose(chemical.log_fugacity_coefficient, 0.0, atol=1e-10)
    assert bool(state.evidence.successful)
    assert bool(chemical.successful)


def test_density_energy_round_trip_is_batched_and_jittable() -> None:
    model = _model()
    species_density = jnp.asarray(((0.2, 0.8), (0.1, 0.5)))
    temperature = jnp.asarray((500.0, 1200.0))
    direct = model.evaluate_density_temperature(species_density, temperature)
    molar_density = jnp.sum(species_density / model.schema.molar_masses, axis=-1)
    energy_density = molar_density * direct.molar_internal_energy

    solved = eqx.filter_jit(model.solve_density_energy)(species_density, energy_density)

    np.testing.assert_allclose(solved.state.temperature, temperature, rtol=1e-10)
    np.testing.assert_allclose(solved.energy_residual, 0.0, atol=1e-6)
    np.testing.assert_array_equal(solved.successful, (True, True))


def test_thermodynamic_validity_is_per_batch_entry() -> None:
    model = _model()
    state = model.evaluate(
        jnp.asarray((500.0, 5000.0)),
        jnp.asarray((2.0, 2.0)),
        jnp.asarray(((0.5, 0.5), (0.5, 0.5))),
    )

    np.testing.assert_array_equal(state.evidence.successful, (True, False))


def test_component_catalog_supports_repeated_phase_occurrences() -> None:
    catalog = phx.equations.ChemicalComponentCatalog(
        ("water",),
        jnp.asarray((0.01801528,)),
        ("H", "O"),
        jnp.asarray(((2,), (1,)), dtype=jnp.int32),
        charges=jnp.asarray((0,), dtype=jnp.int32),
    )
    gas = phx.equations.ChemicalPhaseSpec(
        "vapor",
        phx.equations.ChemicalPhaseKind.GAS,
        3,
        standard_pressure=1.0e5,
    )
    liquid_one = phx.equations.ChemicalPhaseSpec(
        "liquid-one", phx.equations.ChemicalPhaseKind.LIQUID, 3
    )
    liquid_two = phx.equations.ChemicalPhaseSpec(
        "liquid-two", phx.equations.ChemicalPhaseKind.LIQUID, 3
    )
    schema = phx.equations.ChemicalSpeciesSchema(
        catalog,
        ("H2O(g)", "H2O(l1)", "H2O(l2)"),
        jnp.asarray((0, 0, 0), dtype=jnp.int32),
        (gas, liquid_one, liquid_two),
        jnp.asarray((0, 1, 2), dtype=jnp.int32),
    )

    np.testing.assert_allclose(schema.component_amount(jnp.asarray((1.0, 2.0, 3.0))), 6.0)
    assert schema.phase_count == 3
    assert schema.phase_slot_species_indices(2) == (2,)


def test_homogeneous_mixture_euler_round_trip_flux_and_reflection() -> None:
    model = _model()
    system = phx.equations.HomogeneousMixtureEulerSystem(model, 2)
    primitive = jnp.asarray((0.2, 0.8, 3.0, -1.0, 900.0))

    state = system.primitive_to_conserved(primitive)
    recovered = system.conserved_to_primitive(state)
    flux = system.physical_flux(state, 0)
    reflected = system.reflect_normal_state(state, jnp.asarray((1.0, 0.0)))

    np.testing.assert_allclose(recovered, primitive, rtol=1e-10)
    assert flux.shape == state.shape
    assert bool(system.admissible(state))
    np.testing.assert_allclose(
        reflected[system.species_count : -1],
        jnp.asarray((-state[system.species_count], state[system.species_count + 1])),
    )


def test_solve_density_energy_exact_ad_ideal_and_polynomial() -> None:
    model_const = _model()
    rho = jnp.asarray((0.3, 0.7), dtype=jnp.float64)
    t_target = jnp.asarray(650.0, dtype=jnp.float64)
    direct = model_const.evaluate_density_temperature(rho, t_target)
    u_density = direct.molar_density * direct.molar_internal_energy

    # Independent closed-form analytical ideal-gas reference plus Helmholtz identities.
    molar_masses = np.asarray((0.002, 0.028), dtype=np.float64)
    cv_species = np.asarray((2.5 * R, 3.0 * R), dtype=np.float64)
    u_ref = np.asarray((1.0e4, 2.0e4), dtype=np.float64)
    s_ref = np.asarray((100.0, 120.0), dtype=np.float64)
    c_species = np.asarray((0.3, 0.7), dtype=np.float64) / molar_masses
    c_total = float(np.sum(c_species))
    x = c_species / c_total
    t_val = 650.0
    p_expected = c_total * R * t_val
    u_expected = float(np.sum(x * (u_ref + cv_species * (t_val - 300.0))))
    s_expected = float(
        np.sum(
            x
            * (
                s_ref
                + (cv_species + R) * np.log(t_val / 300.0)
                - R * np.log(x * c_total * R * t_val / 1.0e5)
            )
        )
    )
    cv_expected = float(np.sum(x * cv_species))
    gamma_expected = (cv_expected + R) / cv_expected
    sound_sq_expected = gamma_expected * R * t_val / float(np.sum(x * molar_masses))
    np.testing.assert_allclose(direct.pressure, p_expected, rtol=1e-13)
    np.testing.assert_allclose(direct.molar_internal_energy, u_expected, rtol=1e-13)
    np.testing.assert_allclose(direct.molar_entropy, s_expected, rtol=1e-13)
    np.testing.assert_allclose(
        direct.frozen_sound_speed_squared, sound_sq_expected, rtol=1e-13
    )

    a_val = model_const.molar_helmholtz_energy(
        direct.temperature, direct.molar_density, direct.mole_fraction
    )
    da_dt, da_dc = jax.grad(model_const.molar_helmholtz_energy, argnums=(0, 1))(
        direct.temperature, direct.molar_density, direct.mole_fraction
    )
    np.testing.assert_allclose(
        direct.pressure, direct.molar_density**2 * da_dc, rtol=1e-13
    )
    np.testing.assert_allclose(direct.molar_entropy, -da_dt, rtol=1e-13)
    np.testing.assert_allclose(
        direct.molar_internal_energy,
        a_val - direct.temperature * da_dt,
        rtol=1e-13,
    )

    def _check_ad(model: phx.equations.HomogeneousHelmholtzPlan, u_val: Array) -> None:
        def temp_and_p(r: Array, u: Array) -> Array:
            res = model.solve_density_energy(r, u)
            return res.state.temperature + 1.0e-5 * res.state.pressure

        grad_r, grad_u = jax.grad(temp_and_p, argnums=(0, 1))(rho, u_val)
        assert float(grad_u) > 0.0
        eps_u = 1.0e-3
        fd_u = float(
            (temp_and_p(rho, u_val + eps_u) - temp_and_p(rho, u_val - eps_u))
            / (2.0 * eps_u)
        )
        np.testing.assert_allclose(float(grad_u), fd_u, rtol=1e-6, atol=1e-8)
        eps_r = 1.0e-6
        for idx in range(2):
            step = jnp.zeros_like(rho).at[idx].set(eps_r)
            fd_r = float(
                (temp_and_p(rho + step, u_val) - temp_and_p(rho - step, u_val))
                / (2.0 * eps_r)
            )
            np.testing.assert_allclose(float(grad_r[idx]), fd_r, rtol=1e-6, atol=1e-8)

    _check_ad(model_const, u_density)

    # Higher-degree polynomial cv(T) exercises bisection + implicit-function AD polish.
    model_poly = _polynomial_cv_model()
    direct_poly = model_poly.evaluate_density_temperature(rho, t_target)
    u_poly = direct_poly.molar_density * direct_poly.molar_internal_energy
    _check_ad(model_poly, u_poly)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "dtype",
    (jnp.float32, jnp.float64),
    ids=("float32", "float64"),
)
@pytest.mark.parametrize(
    "model_kind",
    ("constant-cv", "polynomial-cv", "nasa7"),
    ids=("constant-cv", "polynomial-cv", "nasa7"),
)
def test_batched_thermodynamics_and_euler_eigensystem_strict_jax(
    dtype: DTypeLike,
    model_kind: str,
) -> None:
    if model_kind == "constant-cv":
        model = _model()
    elif model_kind == "polynomial-cv":
        model = _polynomial_cv_model()
    else:
        model = _nasa7_model()
    temperatures = jnp.asarray((450.0, 950.0, 1400.0), dtype=dtype)
    molar_densities = jnp.asarray((1.5, 2.5, 3.0), dtype=dtype)
    compositions = jnp.asarray(((0.2, 0.8), (0.6, 0.4), (1.0, 0.0)), dtype=dtype)

    evaluated = model.evaluate(temperatures, molar_densities, compositions)
    assert evaluated.pressure.dtype == dtype
    assert evaluated.pressure.shape == (3,)
    assert bool(jnp.all(evaluated.evidence.successful))

    species_densities = jnp.asarray(((0.2, 0.8), (0.5, 0.4), (1.0, 0.0)), dtype=dtype)
    direct = model.evaluate_density_temperature(species_densities, temperatures)
    assert direct.temperature.dtype == dtype
    assert bool(jnp.all(direct.evidence.successful))

    u_density = direct.molar_density * direct.molar_internal_energy
    solved = model.solve_density_energy(species_densities, u_density)
    assert solved.state.temperature.dtype == dtype
    assert bool(jnp.all(solved.successful))
    rtol = 1.0e-4 if dtype == jnp.float32 else 1.0e-10
    np.testing.assert_allclose(solved.state.temperature, temperatures, rtol=rtol)

    euler = phx.equations.HomogeneousMixtureEulerSystem(model, 2)
    prim_l = jnp.asarray(
        ((0.4, 0.6, 100.0, -20.0, 500.0), (0.7, 0.3, 80.0, 30.0, 750.0)),
        dtype=dtype,
    )
    prim_r = jnp.asarray(
        ((0.5, 0.5, 90.0, 10.0, 550.0), (0.6, 0.4, 110.0, -15.0, 800.0)),
        dtype=dtype,
    )
    left = euler.primitive_to_conserved(prim_l)
    right = euler.primitive_to_conserved(prim_r)
    normal = jnp.asarray((0.6, 0.8), dtype=dtype)
    left_mat, right_mat, speeds = euler.normal_eigensystem(left, right, normal)
    assert left_mat.dtype == dtype
    assert right_mat.dtype == dtype
    assert speeds.dtype == dtype
    identity = jnp.broadcast_to(
        jnp.eye(euler.component_count, dtype=dtype),
        (2, euler.component_count, euler.component_count),
    )
    atol = 5.0e-4 if dtype == jnp.float32 else 1.0e-12
    np.testing.assert_allclose(left_mat @ right_mat, identity, atol=atol)


def test_pure_species_zero_mole_fraction_ad_matches_fd() -> None:
    rho = jnp.asarray((1.0, 0.0), dtype=jnp.float64)
    t_target = jnp.asarray(650.0, dtype=jnp.float64)
    eps_r = 1.0e-6

    for model in (_model(), _polynomial_cv_model()):

        def eval_objective(r: Array, t: Array) -> Array:
            st = model.evaluate_density_temperature(r, t)
            return (
                st.molar_density * st.molar_internal_energy
                + 1.0e-3 * st.pressure
                + st.frozen_sound_speed_squared
            )

        grad_r, grad_t = jax.grad(eval_objective, argnums=(0, 1))(rho, t_target)
        fd_t = float(
            (
                eval_objective(rho, t_target + 1.0e-4)
                - eval_objective(rho, t_target - 1.0e-4)
            )
            / 2.0e-4
        )
        np.testing.assert_allclose(float(grad_t), fd_t, rtol=1e-6)
        fd_r0 = float(
            (
                eval_objective(rho + jnp.asarray((eps_r, 0.0)), t_target)
                - eval_objective(rho - jnp.asarray((eps_r, 0.0)), t_target)
            )
            / (2.0 * eps_r)
        )
        fd_r1 = float(
            (
                eval_objective(rho + jnp.asarray((0.0, eps_r)), t_target)
                - eval_objective(rho, t_target)
            )
            / eps_r
        )
        np.testing.assert_allclose(float(grad_r[0]), fd_r0, rtol=1e-5)
        np.testing.assert_allclose(float(grad_r[1]), fd_r1, rtol=1e-4)

        direct = model.evaluate_density_temperature(rho, t_target)
        u_density = direct.molar_density * direct.molar_internal_energy

        def solve_objective(r: Array, u: Array) -> Array:
            res = model.solve_density_energy(r, u)
            return res.state.temperature + 1.0e-5 * res.state.pressure

        s_grad_r, s_grad_u = jax.grad(solve_objective, argnums=(0, 1))(rho, u_density)
        eps_u = 1.0e-2
        s_fd_u = float(
            (
                solve_objective(rho, u_density + eps_u)
                - solve_objective(rho, u_density - eps_u)
            )
            / (2.0 * eps_u)
        )
        s_fd_r0 = float(
            (
                solve_objective(rho + jnp.asarray((eps_r, 0.0)), u_density)
                - solve_objective(rho - jnp.asarray((eps_r, 0.0)), u_density)
            )
            / (2.0 * eps_r)
        )
        s_fd_r1 = float(
            (
                solve_objective(rho + jnp.asarray((0.0, eps_r)), u_density)
                - solve_objective(rho, u_density)
            )
            / eps_r
        )
        np.testing.assert_allclose(float(s_grad_u), s_fd_u, rtol=1e-6)
        np.testing.assert_allclose(float(s_grad_r[0]), s_fd_r0, rtol=1e-5)
        np.testing.assert_allclose(float(s_grad_r[1]), s_fd_r1, rtol=1e-4)


@pytest.mark.parametrize(
    "model_kind",
    ("constant-cv", "polynomial-cv"),
    ids=("constant-cv", "polynomial-cv"),
)
@pytest.mark.parametrize(
    ("boundary_temp", "direction"),
    (
        pytest.param(200.0, 1.0, id="t-min"),
        pytest.param(2000.0, -1.0, id="t-max"),
    ),
)
def test_solve_density_energy_exact_temperature_bounds_and_ad(
    model_kind: str,
    boundary_temp: float,
    direction: float,
) -> None:
    model = _model() if model_kind == "constant-cv" else _polynomial_cv_model()
    rho = jnp.asarray((0.3, 0.7), dtype=jnp.float64)
    t_bound = jnp.asarray(boundary_temp, dtype=jnp.float64)
    direct = model.evaluate_density_temperature(rho, t_bound)
    u_bound = direct.molar_density * direct.molar_internal_energy

    solved = model.solve_density_energy(rho, u_bound)
    assert bool(solved.successful)
    np.testing.assert_allclose(solved.state.temperature, t_bound, rtol=1e-12)
    assert float(solved.state.temperature) >= model.thermodynamics.minimum_temperature
    assert float(solved.state.temperature) <= model.thermodynamics.maximum_temperature

    def temp_of_u(u: Array) -> Array:
        return model.solve_density_energy(rho, u).state.temperature

    grad_u = float(jax.grad(temp_of_u)(u_bound))
    eps_u = 1.0 * direction
    fd_u = float((temp_of_u(u_bound + eps_u) - temp_of_u(u_bound)) / eps_u)
    np.testing.assert_allclose(grad_u, fd_u, rtol=1e-5)

    if model_kind == "polynomial-cv":
        few_iters = model.solve_density_energy(rho, u_bound, maximum_iterations=4)
        assert (
            float(few_iters.state.temperature) >= model.thermodynamics.minimum_temperature
        )
        assert (
            float(few_iters.state.temperature) <= model.thermodynamics.maximum_temperature
        )
        assert bool(jnp.isfinite(few_iters.energy_residual))


@pytest.mark.strict_jax
def test_solve_density_energy_mixed_dtypes_strict_jax() -> None:
    for model in (_model(), _polynomial_cv_model()):
        rho_f32 = jnp.asarray((0.3, 0.7), dtype=jnp.float32)
        rho_f64 = jnp.asarray((0.3, 0.7), dtype=jnp.float64)
        direct = model.evaluate_density_temperature(
            rho_f64, jnp.asarray(700.0, dtype=jnp.float64)
        )
        u_f64 = direct.molar_density * direct.molar_internal_energy
        u_f32 = u_f64.astype(jnp.float32)

        res_32_64 = model.solve_density_energy(rho_f32, u_f64)
        res_64_32 = model.solve_density_energy(rho_f64, u_f32)
        assert res_32_64.state.temperature.dtype == jnp.float64
        assert res_64_32.state.temperature.dtype == jnp.float64
        assert bool(res_32_64.successful)
        assert bool(res_64_32.successful)
