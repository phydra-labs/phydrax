#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Comprehensive unit tests for Wave 2 MPM constitutive, poromechanics, and workflow modules."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax import StrictModule
from phydrax.applications.porous_media import VanGenuchtenMualem
from phydrax.applications.solid_mechanics import (
    DruckerPragerMPMConstitutivePlan,
    DruckerPragerParameters,
    evaluate_free_surface_bed_transition,
    FiniteStrainJ2MPMConstitutivePlan,
    FiniteStrainJ2Parameters,
    FixedCorotatedMPMConstitutivePlan,
    FixedCorotatedParameters,
    GeneralizedNewtonianMPMConstitutivePlan,
    GeneralizedNewtonianMPMParameters,
    ImmersedBoundaryMPMProjectionPlan,
    JohnsonCookStrengthLaw,
    LodeAngleFormulation,
    MeshObjectiveJohnsonCookDamage,
    MieGruneisenShockEOS,
    MPMArtificialViscosityPlan,
    MuIModifiedCamClayMPMConstitutivePlan,
    MuIModifiedCamClayParameters,
    MuIMPMConstitutivePlan,
    NonAssociativeCamClayMPMConstitutivePlan,
    NonAssociativeCamClayParameters,
    NonlocalSofteningPlan,
    SANISANDMSMPMConstitutivePlan,
    SANISANDMSParameters,
    SeepageFaceHydraulicBoundaryPlan,
    ShockImpactMPMConstitutivePlan,
    ShockImpactParameters,
    SinglePointTwoPhaseMPMPlan,
    SinglePointUnsaturatedMPMPlan,
    StateDependentGeotechMPMConstitutivePlan,
    StateDependentGeotechParameters,
    SteinbergGuinanStrengthLaw,
    step_thermal_conduction_p2g_g2p,
    StrainSofteningMohrCoulombMPMPlan,
    StrainSofteningMohrCoulombParameters,
    StructuredSubloadingMCCMPMConstitutivePlan,
    StructuredSubloadingMCCParameters,
    SwiftHardeningLaw,
    TaitFluidMPMConstitutivePlan,
    TaitFluidParameters,
    TaylorQuinneyThermalCoupling,
    TensileVolumeMemoryMPMWrapper,
    ViscoplasticFormulation,
    ViscoplasticMPMWrapperPlan,
)
from phydrax.discretization.mpm import (
    AdhesiveMPMContactPlan,
    BasalFrictionField,
    CundallDynamicRelaxationPlan,
    geostatic_k0_state,
    KelvinVoigtBoundaryPlan,
    LysmerKuhlemeyerDashpot,
    MaterialInducedBoundaryFrictionPlan,
    MovingWindowGridOffsetPlan,
    MPMParticleLifecyclePlan,
    MPMParticleState,
    StagedExcavationConstructionPlan,
)
from phydrax.rheology import GeneralizedNewtonianLaw, MuIParameters


pytestmark = pytest.mark.strict_jax


class _HalfSpacePlane(StrictModule):
    """Simple rigid half-space ``z >= z0`` for contact unit tests."""

    z0: float

    def signed_distance(self, coordinates: Array) -> Array:
        return coordinates[..., -1] - self.z0

    def boundary_normal(self, coordinates: Array) -> Array:
        zeros = jnp.zeros_like(coordinates)
        return zeros.at[..., -1].set(1.0)


# ===========================================================================
# 1. Shock / Impact MPM Constitutive Stack
# ===========================================================================


def test_mie_gruneisen_hugoniot_jump_tension_cutoff_and_denominator_guard() -> None:
    rho0, c0, s, gamma0 = 7850.0, 4569.0, 1.49, 2.17
    eos = MieGruneisenShockEOS(rho0, c0, s, gamma0, minimum_pressure=-2.0e9)

    # Reference state J = 1, e = 0: zero pressure, exact bulk sound speed c0.
    r0 = eos.evaluate(jnp.asarray(1.0, dtype=jnp.float64), 0.0)
    assert bool(r0.admissible)
    np.testing.assert_allclose(float(r0.pressure), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(float(r0.sound_speed), c0, rtol=1.0e-12)

    # Shock compression J = 0.85 with internal energy e_int = 1.5e5 J/kg.
    jac, e_int = 0.85, 1.5e5
    mu_c = 1.0 / jac - 1.0
    p_h_ref = (
        rho0
        * c0**2
        * mu_c
        * (1.0 + (1.0 - 0.5 * gamma0) * mu_c)
        / (1.0 - (s - 1.0) * mu_c) ** 2
    )
    p_ref = p_h_ref + gamma0 * rho0 * e_int
    r_comp = eos.evaluate(jnp.asarray(jac, dtype=jnp.float64), e_int)
    assert bool(r_comp.admissible)
    np.testing.assert_allclose(float(r_comp.hugoniot_pressure), p_h_ref, rtol=1.0e-12)
    np.testing.assert_allclose(float(r_comp.pressure), p_ref, rtol=1.0e-12)
    assert float(r_comp.sound_speed) > c0

    # Tension cutoff clamps pressure at p_min under large expansion.
    r_tens = eos.evaluate(jnp.asarray(1.25, dtype=jnp.float64), 0.0)
    assert bool(r_tens.admissible)
    assert bool(r_tens.tension_cutoff_active)
    np.testing.assert_allclose(float(r_tens.pressure), -2.0e9, rtol=1.0e-12)

    # Fail-closed Hugoniot denominator guard: 1 - (s - 1) * mu_c <= 0 when mu_c >= 1/(s-1).
    mu_crit = 1.0 / (s - 1.0)
    j_singular = 1.0 / (1.0 + mu_crit + 0.05)
    r_bad = eos.evaluate(jnp.asarray(j_singular, dtype=jnp.float64), 0.0)
    assert not bool(r_bad.admissible)
    assert float(r_bad.hugoniot_denominator) <= 0.0
    assert bool(jnp.isfinite(r_bad.pressure))


def test_strength_laws_exact_static_yield_without_rate_shift() -> None:
    jc = JohnsonCookStrengthLaw(
        77.0e9, 792.0e6, 510.0e6, 0.26, 0.014, 1.0, 1.03, 293.0, 1793.0
    )
    eps_p = jnp.asarray(0.15, dtype=jnp.float64)
    temp = jnp.asarray(293.0, dtype=jnp.float64)
    press = jnp.asarray(0.0, dtype=jnp.float64)
    expected_static = 792.0e6 + 510.0e6 * (0.15**0.26)

    # At eps_p_dot <= eps_dot_0, rate factor MUST be identically 1.0 (no 2^C shift).
    for rate in (0.0, 0.25, 1.0):
        y = jc.yield_stress(eps_p, jnp.asarray(rate, dtype=jnp.float64), temp, press)
        np.testing.assert_allclose(float(y), expected_static, rtol=1.0e-12)

    # Above reference rate, exact (1 + C * ln(rate / eps_dot_0)).
    y_fast = jc.yield_stress(eps_p, jnp.asarray(100.0, dtype=jnp.float64), temp, press)
    np.testing.assert_allclose(
        float(y_fast), expected_static * (1.0 + 0.014 * math.log(100.0)), rtol=1.0e-12
    )

    # Swift law exact power-law hardening and static rate invariance.
    swift = SwiftHardeningLaw(77.0e9, 600.0e6, 0.02, 0.22, rate_sensitivity=0.02)
    y_sw = swift.yield_stress(eps_p, jnp.asarray(0.5, dtype=jnp.float64), temp, press)
    np.testing.assert_allclose(float(y_sw), 600.0e6 * (0.02 + 0.15) ** 0.22, rtol=1.0e-12)

    # Steinberg-Guinan pressure stiffening & Y_max saturation cap.
    sg = SteinbergGuinanStrengthLaw(
        77.0e9, 340.0e6, 1200.0e6, 43.0, 0.35, 2.0e-11, 4.0e-4
    )
    g_zero = float(sg.shear_modulus(jnp.asarray(0.0, dtype=jnp.float64), temp))
    g_high_p = float(sg.shear_modulus(jnp.asarray(5.0e9, dtype=jnp.float64), temp))
    assert g_high_p > g_zero
    y_cap = float(
        sg.yield_stress(
            jnp.asarray(10.0, dtype=jnp.float64),
            jnp.asarray(1.0e3, dtype=jnp.float64),
            jnp.asarray(300.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    )
    np.testing.assert_allclose(y_cap, 1200.0e6, rtol=1.0e-12)


def test_shock_impact_single_damage_degradation_and_taylor_quinney_heating() -> None:
    eos = MieGruneisenShockEOS(7850.0, 4569.0, 1.49, 2.17)
    jc = JohnsonCookStrengthLaw(
        77.0e9, 400.0e6, 200.0e6, 0.5, 0.015, 1.0, 1.0, 300.0, 1800.0
    )
    dmg = MeshObjectiveJohnsonCookDamage(
        0.05, 3.44, -2.12, 0.002, 0.61, characteristic_length=0.01, cell_size=0.005
    )
    thermal = TaylorQuinneyThermalCoupling(
        taylor_quinney_beta=0.9, specific_heat=460.0, initial_temperature=300.0
    )
    av = MPMArtificialViscosityPlan(linear_coefficient=0.06, quadratic_coefficient=1.5)
    plan = ShockImpactMPMConstitutivePlan(
        eos, jc, damage=dmg, thermal=thermal, artificial_viscosity=av
    )
    state0 = plan.initialize_state((2,), jnp.float64)
    # Apply pure volume-preserving shear (particle 0) and compressed shear (particle 1).
    f0 = jnp.asarray(
        [[1.0, 0.05, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    f1 = jnp.asarray(
        [[0.95, 0.05, 0.0], [0.0, 0.98, 0.0], [0.0, 0.0, 0.98]], dtype=jnp.float64
    )
    f = jnp.stack((f0, f1), axis=0)
    rho = jnp.asarray([7850.0, 7850.0], dtype=jnp.float64)
    params = ShockImpactParameters(cell_size=0.005)
    resp = plan.evaluate(f, state0, rho, params, 0.0, 1.0e-4)
    assert bool(jnp.all(resp.successful))
    assert bool(jnp.all(resp.diagnostics["root_converged"]))

    # Verify SINGLE (1 - D) degradation (not (1 - D)^2).
    d_val = resp.diagnostics["damage"]
    q_dmg = resp.diagnostics["equivalent_stress"]
    q_undmg = resp.diagnostics["undamaged_equivalent_stress"]
    assert bool(jnp.all(d_val > 0.0))
    np.testing.assert_allclose(q_dmg, (1.0 - d_val) * q_undmg, rtol=1.0e-12)

    # Verify compressive EOS pressure is NOT degraded by damage.
    assert float(resp.diagnostics["eos_pressure"][1]) > 0.0
    np.testing.assert_allclose(
        float(resp.diagnostics["pressure"][1]),
        float(resp.diagnostics["eos_pressure"][1])
        + float(resp.diagnostics["artificial_viscosity_pressure"][1]),
        rtol=1.0e-12,
    )

    # Verify exact Taylor-Quinney adiabatic heating dT = beta / (rho * c_p) * dW_p.
    d_temp = resp.diagnostics["temperature"] - 300.0
    expected_dt = 0.9 * resp.diagnostics["plastic_work_density"] / (7850.0 * 460.0)
    np.testing.assert_allclose(d_temp, expected_dt, rtol=1.0e-12)

    # Verify artificial viscosity activates in compression and vanishes in zero-div shear.
    np.testing.assert_allclose(
        float(resp.diagnostics["artificial_viscosity_pressure"][0]), 0.0, atol=1.0e-12
    )
    assert float(resp.diagnostics["artificial_viscosity_pressure"][1]) > 0.0
    assert float(resp.diagnostics["artificial_viscosity_dissipation"][1]) > 0.0

    # Verify mesh-objective crack-band scaling: doubling cell size doubles dD.
    dmg_coarse = dmg.advance(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.05, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(300.0, dtype=jnp.float64),
        jnp.asarray(-1.0e8, dtype=jnp.float64),
        jnp.asarray(3.0e8, dtype=jnp.float64),
        cell_size=jnp.asarray(0.01, dtype=jnp.float64),
    )
    dmg_fine = dmg.advance(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.05, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(300.0, dtype=jnp.float64),
        jnp.asarray(-1.0e8, dtype=jnp.float64),
        jnp.asarray(3.0e8, dtype=jnp.float64),
        cell_size=jnp.asarray(0.005, dtype=jnp.float64),
    )
    np.testing.assert_allclose(
        float(dmg_coarse.damage_increment),
        2.0 * float(dmg_fine.damage_increment),
        rtol=1.0e-12,
    )

    # Verify linearized tangent is finite.
    lin = plan.evaluate_linearized(f, state0, rho, params, 0.0, 1.0e-4)
    assert bool(jnp.all(lin.tangent_successful))


def test_thermal_conduction_p2g_g2p_energy_conservation() -> None:
    # 1D two-cell grid (3 nodes at x = 0, 1, 2), 2 particles at x = 0.5, 1.5.
    weights = jnp.asarray([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]], dtype=jnp.float64)
    grad_w = jnp.asarray(
        [[[-1.0], [1.0], [0.0]], [[0.0], [-1.0], [1.0]]], dtype=jnp.float64
    )
    t_p = jnp.asarray([400.0, 300.0], dtype=jnp.float64)
    m_p = jnp.asarray([2.0, 2.0], dtype=jnp.float64)
    v_p = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    res = step_thermal_conduction_p2g_g2p(
        t_p, m_p, v_p, weights, grad_w, 500.0, 50.0, 0.1
    )
    assert bool(res.successful)
    # Heat flows from hot particle 0 to cold particle 1.
    assert float(res.particle_temperature[0]) < 400.0
    assert float(res.particle_temperature[1]) > 300.0
    # Exact discrete conservation of total thermal energy.
    np.testing.assert_allclose(
        float(res.thermal_energy_after), float(res.thermal_energy_before), rtol=1.0e-13
    )
    assert float(res.energy_conservation_defect) < 1.0e-10


def test_artificial_viscosity_positive_dissipation_and_expansion_cutoff() -> None:
    av = MPMArtificialViscosityPlan(linear_coefficient=0.1, quadratic_coefficient=2.0)
    div_v = jnp.asarray([-500.0, 0.0, 250.0], dtype=jnp.float64)
    resp = av.evaluate(2700.0, 5000.0, 0.01, div_v, 1.0e-5)
    assert bool(resp.successful)
    assert bool(resp.active[0]) and not bool(resp.active[1]) and not bool(resp.active[2])
    assert float(resp.viscous_pressure[0]) > 0.0
    assert float(resp.dissipation_increment[0]) > 0.0
    np.testing.assert_allclose(resp.viscous_pressure[1:], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(resp.dissipation_increment[1:], 0.0, atol=1.0e-15)


# ===========================================================================
# 2. Snow / Foam, Fixed-Corotated, and Fluid MPM Constitutive Plans
# ===========================================================================


def test_nacc_elliptic_return_tensile_cap_and_p0_guard() -> None:
    # Constructor guard refuses p0 >= 0.5 * kappa (Wolper et al. 2019 admissibility bound).
    with pytest.raises(ValueError, match="0.5 \\* bulk_modulus"):
        NonAssociativeCamClayParameters(1.0e5, 2.0e5, 1.2, 0.3, 5.0, 1.0e5)

    plan = NonAssociativeCamClayMPMConstitutivePlan()
    params = NonAssociativeCamClayParameters(1.0e5, 2.0e5, 1.2, 0.3, 4.0, 2.0e4)
    state0 = plan.initialize_state((), jnp.float64)

    # Elliptic shear return: moderate compression + large shear -> exact f = 0.
    f_shear = jnp.asarray(
        [[0.98, 0.25, 0.0], [0.0, 0.98, 0.0], [0.0, 0.0, 0.98]], dtype=jnp.float64
    )
    resp = plan.evaluate(f_shear, state0, 400.0, params, 0.0, 1.0e-3)
    assert bool(resp.successful)
    assert int(resp.branch_code) == 3
    np.testing.assert_allclose(
        float(resp.diagnostics["yield_residual"]), 0.0, atol=1.0e-8
    )
    assert float(resp.dissipation_increment) > 0.0

    # Tensile cap projection: large isotropic expansion clamps at p = -beta * p0, q = 0.
    f_tens = jnp.diag(jnp.asarray([1.15, 1.15, 1.15], dtype=jnp.float64))
    resp_t = plan.evaluate(f_tens, state0, 400.0, params, 0.0, 1.0e-3)
    assert bool(resp_t.successful)
    assert int(resp_t.branch_code) == 2
    np.testing.assert_allclose(
        float(resp_t.diagnostics["mean_pressure"]), -0.3 * 2.0e4, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        float(resp_t.diagnostics["equivalent_stress"]), 0.0, atol=1.0e-12
    )

    # Runtime p0 >= 0.5 * kappa refusal with zero NaNs when alpha pushes p0 past limit.
    bad_state = state0.at[6].set(1.0)  # p0 = 2e4 * exp(4) > 1e5 = 0.5 * kappa
    resp_bad = plan.evaluate(
        jnp.eye(3, dtype=jnp.float64), bad_state, 400.0, params, 0.0, 1.0e-3
    )
    assert not bool(resp_bad.admissible)
    assert not bool(resp_bad.successful)
    assert bool(jnp.all(jnp.isfinite(resp_bad.first_piola)))

    # Linearized tangent finite on strict branch.
    lin = plan.evaluate_linearized(f_shear, state0, 400.0, params, 0.0, 1.0e-3)
    assert bool(lin.tangent_successful)


def test_fixed_corotated_rotation_invariance_and_inversion() -> None:
    plan = FixedCorotatedMPMConstitutivePlan(3)
    params = FixedCorotatedParameters(1.0e5, 2.0e5)
    state0 = plan.initialize_state((), jnp.float64)

    # Exact 90-degree rotation around z-axis -> zero stress and zero free energy.
    rot90 = jnp.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    r_rot = plan.evaluate(rot90, state0, 1000.0, params, 0.0, 1.0e-3)
    assert bool(r_rot.successful)
    np.testing.assert_allclose(r_rot.first_piola, jnp.zeros((3, 3)), atol=1.0e-12)
    np.testing.assert_allclose(float(r_rot.reference_energy_density), 0.0, atol=1.0e-12)

    # Smooth linearized tangent at F = I (repeated singular values!).
    lin_id = plan.evaluate_linearized(
        jnp.eye(3, dtype=jnp.float64), state0, 1000.0, params, 0.0, 1.0e-3
    )
    assert bool(lin_id.tangent_successful)
    assert bool(jnp.all(jnp.isfinite(lin_id.algorithmic_tangent)))

    # Severe inversion det(F) = -0.5 -> finite restoring stress with zero NaNs.
    f_inv = jnp.diag(jnp.asarray([-0.5, 1.0, 1.0], dtype=jnp.float64))
    r_inv = plan.evaluate(f_inv, state0, 1000.0, params, 0.0, 1.0e-3)
    assert bool(r_inv.successful)
    assert float(r_inv.diagnostics["determinant"]) < 0.0
    assert bool(jnp.all(jnp.isfinite(r_inv.first_piola)))
    # Restoring P_00 pushes F_00 = -0.5 back toward +1.0 (negative stress derivative -> P_00 < 0).
    assert float(r_inv.first_piola[0, 0]) < 0.0


def test_tait_fluid_and_bingham_generalized_newtonian_parity() -> None:
    # Tait fluid exact EOS pressure + objective Hencky Newtonian shear stress.
    tait = TaitFluidMPMConstitutivePlan(3)
    t_par = TaitFluidParameters(2.0e6, 7.0, 0.5)
    t_state = tait.initialize_state((), jnp.float64)
    dt = 0.01
    gamma_dot = 10.0
    # Pure shear F = exp(dt * D_0) has exact spatial Hencky rate D_0 = (gamma_dot/2)(e1 e2 + e2 e1).
    half_g = 0.5 * gamma_dot * dt
    ch, sh = math.cosh(half_g), math.sinh(half_g)
    f_pure_shear = jnp.asarray(
        [[ch, sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    r_tait = tait.evaluate(f_pure_shear, t_state, 1000.0, t_par, 0.0, dt)
    assert bool(r_tait.successful)
    # J = cosh^2 - sinh^2 = 1 to float64 eps (~2e-16), so |p| <= 1e-13 * B.
    np.testing.assert_allclose(float(r_tait.diagnostics["pressure"]), 0.0, atol=1.0e-7)
    tau_tait = r_tait.first_piola @ f_pure_shear.T
    np.testing.assert_allclose(float(tau_tait[0, 1]), 0.5 * gamma_dot, rtol=1.0e-12)

    # Exact SO(3) frame objectivity: pure rotation yields zero stress, and P(Q F) == Q P(F).
    theta = 0.73
    c_r, s_r = math.cos(theta), math.sin(theta)
    rot_q = jnp.asarray(
        [[c_r, -s_r, 0.0], [s_r, c_r, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    r_rot_only = tait.evaluate(rot_q, t_state, 1000.0, t_par, 0.0, dt)
    assert bool(r_rot_only.successful)
    np.testing.assert_allclose(
        r_rot_only.first_piola, jnp.zeros((3, 3), dtype=jnp.float64), atol=1.0e-12
    )
    np.testing.assert_allclose(
        float(r_rot_only.diagnostics["shear_rate"]), 0.0, atol=1.0e-12
    )
    r_tait_rot = tait.evaluate(rot_q @ f_pure_shear, t_state, 1000.0, t_par, 0.0, dt)
    np.testing.assert_allclose(
        r_tait_rot.first_piola, rot_q @ r_tait.first_piola, rtol=1.0e-12, atol=1.0e-12
    )

    # Compression pressure parity p = B ((1/J)^7 - 1).
    f_comp = jnp.diag(jnp.asarray([0.98, 1.0, 1.0], dtype=jnp.float64))
    r_comp = tait.evaluate(f_comp, t_state, 1000.0, t_par, 0.0, dt)
    np.testing.assert_allclose(
        float(r_comp.diagnostics["pressure"]),
        2.0e6 * ((1.0 / 0.98) ** 7 - 1.0),
        rtol=1.0e-12,
    )

    # Bingham GeneralizedNewtonianMPM exact parity with phydrax.rheology.GeneralizedNewtonianLaw.
    bingham = GeneralizedNewtonianLaw(
        "bingham",
        zero_shear_viscosity_pa_s=0.0,
        consistency_pa_s_n=2.5,
        yield_stress_pa=40.0,
        regularization_s=100.0,
    )
    gn_plan = GeneralizedNewtonianMPMConstitutivePlan(bingham, dimension=3)
    gn_par = GeneralizedNewtonianMPMParameters(1.0e6)
    gn_state = gn_plan.initialize_state((), jnp.float64)
    r_gn = gn_plan.evaluate(f_pure_shear, gn_state, 1200.0, gn_par, 0.0, dt)
    assert bool(r_gn.successful)
    expected_mu = float(bingham.viscosity(gamma_dot).viscosity_pa_s)
    np.testing.assert_allclose(
        float(r_gn.diagnostics["apparent_viscosity"]), expected_mu, rtol=1.0e-12
    )
    tau_gn = r_gn.first_piola @ f_pure_shear.T
    np.testing.assert_allclose(float(tau_gn[0, 1]), expected_mu * gamma_dot, rtol=1.0e-12)
    r_gn_rot = gn_plan.evaluate(rot_q @ f_pure_shear, gn_state, 1200.0, gn_par, 0.0, dt)
    np.testing.assert_allclose(
        r_gn_rot.first_piola, rot_q @ r_gn.first_piola, rtol=1.0e-12, atol=1.0e-12
    )


# ===========================================================================
# 3. Advanced Geotech MPM Constitutive Models & Wrappers
# ===========================================================================


@pytest.mark.parametrize("formulation", ["duvaut-lions", "perzyna"])
def test_viscoplastic_wrapper_asymptotic_limits(
    formulation: ViscoplasticFormulation,
) -> None:
    base = FiniteStrainJ2MPMConstitutivePlan()
    params = FiniteStrainJ2Parameters(1.0e7, 2.0e7, 1.0e5, 5.0e5)
    state0 = base.initialize_state((), jnp.float64)
    f_yield = jnp.asarray(
        [[1.0, 0.04, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    dt = 0.01

    ep_resp = base.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)

    # Rate-independent limit eta -> 0 matches base elastoplastic response.
    vp_fast = ViscoplasticMPMWrapperPlan(
        base,
        formulation=formulation,
        viscosity=1.0e-12,
        reference_stress=1.0e5,
    )
    r_fast = vp_fast.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)
    assert bool(r_fast.successful)
    np.testing.assert_allclose(
        r_fast.first_piola, ep_resp.first_piola, rtol=1.0e-6, atol=1.0e-4
    )

    # Pure elastic limit eta -> inf recovers elastic trial stress (far above yield).
    vp_slow = ViscoplasticMPMWrapperPlan(
        base,
        formulation=formulation,
        viscosity=1.0e12,
        reference_stress=1.0e5,
    )
    r_slow = vp_slow.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)
    assert bool(r_slow.successful)
    # Elastic shear stress is much larger than returned yield stress.
    assert float(jnp.linalg.norm(r_slow.first_piola)) > 2.0 * float(
        jnp.linalg.norm(ep_resp.first_piola)
    )
    np.testing.assert_allclose(r_slow.trial_state[6], 0.0, atol=1.0e-8)

    # Intermediate eta lies strictly between rate-independent and pure elastic.
    vp_mid = ViscoplasticMPMWrapperPlan(
        base,
        formulation=formulation,
        viscosity=0.02,
        reference_stress=1.0e5,
    )
    r_mid = vp_mid.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)
    assert bool(r_mid.successful)
    n_ep = float(jnp.linalg.norm(ep_resp.first_piola))
    n_mid = float(jnp.linalg.norm(r_mid.first_piola))
    n_el = float(jnp.linalg.norm(r_slow.first_piola))
    assert n_ep < n_mid < n_el


def test_mu_i_mcc_rate_sensitivity() -> None:
    plan = MuIModifiedCamClayMPMConstitutivePlan()
    g, k, mu_s, mu_2, i0, diam, rho_s, comp = (
        5.0e6,
        1.0e7,
        0.38,
        0.64,
        0.279,
        2.0e-3,
        2600.0,
        0.1,
    )
    params = MuIModifiedCamClayParameters(g, k, mu_s, mu_2, i0, diam, rho_s, comp)
    stress0 = -1.0e5 * jnp.eye(3, dtype=jnp.float64)
    init = plan.initialize_state_from_stress(
        stress0, params, preconsolidation_pressure=2.0e5, initial_void_ratio=0.55
    )
    assert bool(init.admissible)

    f_load = jnp.asarray(
        [[1.0, 0.05, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    r_slow = plan.evaluate(f_load, init.state, 1600.0, params, 0.0, 10.0)
    r_fast = plan.evaluate(f_load, init.state, 1600.0, params, 0.0, 1.0e-3)
    assert bool(r_slow.successful) and bool(r_fast.successful)
    assert float(r_fast.diagnostics["inertial_number"]) > float(
        r_slow.diagnostics["inertial_number"]
    )
    assert float(r_fast.diagnostics["effective_slope"]) > float(
        r_slow.diagnostics["effective_slope"]
    )
    assert float(r_fast.diagnostics["equivalent_stress"]) > float(
        r_slow.diagnostics["equivalent_stress"]
    )

    # Quantitative verification of exact mu(I) law, MCC yield surface, and H9 hardening consistency.
    for resp, dt_val in ((r_slow, 10.0), (r_fast, 1.0e-3)):
        inertial = float(resp.diagnostics["inertial_number"])
        m_eff = float(resp.diagnostics["effective_slope"])
        expected_m = math.sqrt(3.0) * (mu_s + (mu_2 - mu_s) * inertial / (i0 + inertial))
        np.testing.assert_allclose(m_eff, expected_m, rtol=1.0e-12)
        p_val = float(resp.diagnostics["mean_pressure"])
        q_val = float(resp.diagnostics["equivalent_stress"])
        pc_val = float(resp.diagnostics["preconsolidation_pressure"])
        yield_val = (q_val / m_eff) ** 2 + p_val * (p_val - pc_val)
        np.testing.assert_allclose(yield_val, 0.0, atol=1.0e-4)
        # Verify H9 hardening consistency pc_new = pc_old * exp(-(p_new - p_tr) / (K * comp))
        # (for volume-preserving f_load, p_tr == 1e5).
        np.testing.assert_allclose(
            pc_val, 2.0e5 * math.exp(-(p_val - 1.0e5) / (k * comp)), rtol=1.0e-10
        )
        # Verify H9 rate consistency with d_eps_q = (q_tr - q) / (3 G) from exact trial q_tr.
        q_tr = 2.0 * g * math.sqrt(3.0) * math.asinh(0.05 / 2.0)
        d_eps_q = max(q_tr - q_val, 0.0) / (3.0 * g)
        expected_i = (math.sqrt(3.0) * d_eps_q / dt_val) * diam * math.sqrt(rho_s / p_val)
        np.testing.assert_allclose(inertial, expected_i, rtol=1.0e-10)


def test_sanisand_ms_cyclic_liquefaction_and_objectivity() -> None:
    plan = SANISANDMSMPMConstitutivePlan(substeps=8)
    params = SANISANDMSParameters(atmospheric_pressure=101325.0)
    stress0 = -1.0e5 * jnp.eye(3, dtype=jnp.float64)
    init = plan.initialize_state_from_stress(stress0, params, initial_void_ratio=0.92)
    assert bool(init.admissible)

    # Undrained (det F = 1) cyclic simple shearing drives pore pressure buildup (p drop).
    state = init.state
    pressures: list[float] = [1.0e5]
    gamma_amp = 0.008
    for cycle in range(6):
        for sign in (1.0, 0.0, -1.0, 0.0):
            f_cyc = jnp.asarray(
                [[1.0, sign * gamma_amp, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float64,
            )
            resp = plan.evaluate(f_cyc, state, 1900.0, params, float(cycle), 0.01)
            assert bool(resp.successful)
            state = resp.trial_state
            pressures.append(float(resp.diagnostics["mean_pressure"]))
    # Loose sand under cyclic undrained shear loses effective mean stress substantially.
    assert pressures[-1] < 0.7 * pressures[0]
    assert float(state[24]) > float(params.yield_opening)  # Memory surface expanded.

    # Material objectivity: P(Q @ F) == Q @ P(F) for finite rotation Q in SO(3).
    theta = 0.63
    c, s = math.cos(theta), math.sin(theta)
    rot_q = jnp.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    f_step = jnp.asarray(
        [[1.0, 0.01, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    r_base = plan.evaluate(f_step, init.state, 1900.0, params, 0.0, 0.01)
    r_rot = plan.evaluate(rot_q @ f_step, init.state, 1900.0, params, 0.0, 0.01)
    np.testing.assert_allclose(
        r_rot.first_piola, rot_q @ r_base.first_piola, rtol=1.0e-10, atol=1.0e-8
    )


@pytest.mark.parametrize("lode_formulation", ["abbo-sloan", "willam-warnke"])
def test_state_dependent_geotech_smooth_lode_corners_and_state_effect(
    lode_formulation: LodeAngleFormulation,
) -> None:
    plan = StateDependentGeotechMPMConstitutivePlan(lode_formulation=lode_formulation)
    coh = 5.0e3
    params = StateDependentGeotechParameters(
        2.0e7, 4.0e7, 1.2, cohesion=coh, csl_intercept=0.85, csl_slope=0.05
    )

    # Dense (e0 = 0.55 -> psi < 0) has higher peak slope M_p than loose (e0 = 0.95 -> psi > 0).
    state_dense = plan.initialize_state((), jnp.float64).at[6].set(0.55)
    state_loose = plan.initialize_state((), jnp.float64).at[6].set(0.95)
    # Triaxial compression (c3 = +1) AND triaxial extension (c3 = -1) right on corners.
    f_tc = jnp.diag(jnp.asarray([0.96, 1.015, 1.015], dtype=jnp.float64))
    f_te = jnp.diag(jnp.asarray([1.02, 0.975, 0.975], dtype=jnp.float64))

    r_dense_tc = plan.evaluate_linearized(f_tc, state_dense, 2000.0, params, 0.0, 0.01)
    r_loose_tc = plan.evaluate_linearized(f_tc, state_loose, 2000.0, params, 0.0, 0.01)
    r_dense_te = plan.evaluate_linearized(f_te, state_dense, 2000.0, params, 0.0, 0.01)

    assert bool(r_dense_tc.response.successful)
    assert bool(r_loose_tc.response.successful)
    assert bool(r_dense_te.response.successful)
    assert bool(r_dense_tc.tangent_successful)
    assert bool(r_dense_te.tangent_successful)
    assert float(r_dense_tc.response.diagnostics["peak_slope"]) > float(
        r_loose_tc.response.diagnostics["peak_slope"]
    )

    # Verify algorithmic tangent against central finite differences on BOTH corners.
    direction = jnp.asarray(
        [[0.2, 0.15, -0.1], [0.15, -0.1, 0.25], [-0.05, 0.1, 0.12]],
        dtype=jnp.float64,
    )
    eps = 1.0e-6
    for f_pt, lin_res in ((f_tc, r_dense_tc), (f_te, r_dense_te)):
        p_plus = plan.evaluate(
            f_pt + eps * direction, state_dense, 2000.0, params, 0.0, 0.01
        ).first_piola
        p_minus = plan.evaluate(
            f_pt - eps * direction, state_dense, 2000.0, params, 0.0, 0.01
        ).first_piola
        fd_action = (p_plus - p_minus) / (2.0 * eps)
        ad_action = jnp.einsum("ijkl,kl->ij", lin_res.algorithmic_tangent, direction)
        np.testing.assert_allclose(ad_action, fd_action, rtol=1.0e-5, atol=1.0e-1)

    # Verify C2 Willam-Warnke exact normalization: g(TC, c3=+1) == 1.0, g(TE, c3=-1) == e_ecc.
    if lode_formulation == "willam-warnke":
        for f_pt, res_obj, is_tc in (
            (f_tc, r_dense_tc.response, True),
            (f_te, r_dense_te.response, False),
        ):
            tau = res_obj.first_piola @ f_pt.T
            p_val = -float(jnp.trace(tau)) / 3.0
            s_val = tau + p_val * jnp.eye(3, dtype=jnp.float64)
            q_val = math.sqrt(1.5 * float(jnp.sum(s_val * s_val)))
            m_p = float(res_obj.diagnostics["peak_slope"])
            sin_phi_p = min(max(3.0 * m_p / (6.0 + m_p), 0.0), 0.95)
            e_ecc = min(max((3.0 - sin_phi_p) / (3.0 + sin_phi_p), 0.55), 1.0)
            g_realized = q_val / (m_p * p_val + coh)
            expected_g = 1.0 if is_tc else e_ecc
            np.testing.assert_allclose(g_realized, expected_g, rtol=1.0e-6)

    # Verify M4: explicit hydrostatic tension apex return succeeds with branch_code == 2.
    f_hydro_tens = jnp.diag(jnp.asarray([1.02, 1.02, 1.02], dtype=jnp.float64))
    r_apex = plan.evaluate_linearized(
        f_hydro_tens, state_dense, 2000.0, params, 0.0, 0.01
    )
    assert bool(r_apex.response.successful)
    assert int(r_apex.response.branch_code) == 2
    assert bool(r_apex.tangent_successful)
    tau_apex = r_apex.response.first_piola @ f_hydro_tens.T
    p_apex = -float(jnp.trace(tau_apex)) / 3.0
    m_p_apex = float(r_apex.response.diagnostics["peak_slope"])
    np.testing.assert_allclose(p_apex, -coh / m_p_apex, rtol=1.0e-5)


def test_structured_subloading_mcc_smooth_sub_yield_plasticity() -> None:
    plan = StructuredSubloadingMCCMPMConstitutivePlan()
    params = StructuredSubloadingMCCParameters(8.0e6, 1.5e7, 1.2, 0.12, 15.0, 40.0)
    # Overconsolidated initial stress p0 = 60 kPa strictly inside normal consolidation pc = 200 kPa.
    stress0 = -6.0e4 * jnp.eye(3, dtype=jnp.float64)
    init = plan.initialize_state_from_stress(
        stress0,
        params,
        preconsolidation_pressure=2.0e5,
        structure_ratio=0.5,
    )
    assert bool(init.admissible)
    r_star_0 = float(init.state[7])
    r_sub_0 = float(init.state[8])
    assert r_star_0 == pytest.approx(0.5)
    assert r_sub_0 < 0.25

    # Small shear step yields smoothly EVEN THOUGH p << pc!
    f_shear = jnp.asarray(
        [[1.0, 0.015, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    resp = plan.evaluate(f_shear, init.state, 1800.0, params, 0.0, 0.01)
    assert bool(resp.successful)
    assert int(resp.branch_code) == 1
    assert float(resp.diagnostics["plastic_multiplier"]) > 0.0
    assert float(resp.diagnostics["mean_pressure"]) < 2.0e5
    assert float(resp.diagnostics["structure_ratio"]) > r_star_0
    assert float(resp.diagnostics["subloading_ratio"]) > r_sub_0
    assert float(resp.diagnostics["structure_ratio"]) <= 1.0
    assert float(resp.diagnostics["subloading_ratio"]) <= 1.0


def test_strain_softening_mc_and_nonlocal_composition() -> None:
    plan = StrainSofteningMohrCoulombMPMPlan()
    knots = np.asarray([0.0, 0.02, 0.05], dtype=np.float64)
    coh_table = np.asarray([5.0e4, 2.0e4, 5.0e3], dtype=np.float64)
    phi_table = np.asarray(
        [math.radians(35.0), math.radians(28.0), math.radians(22.0)],
        dtype=np.float64,
    )
    psi_table = np.asarray([math.radians(10.0), math.radians(4.0), 0.0], dtype=np.float64)
    params = StrainSofteningMohrCoulombParameters(
        1.0e7, 2.0e7, knots, coh_table, phi_table, psi_table
    )
    state = plan.initialize_state((), jnp.float64)
    # Apply repeated plastic shear increments and verify implicit single-step softening matches table.
    cohesions: list[float] = []
    for k in range(1, 6):
        f_k = jnp.asarray(
            [[0.99, 0.045 + 0.015 * k, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 0.99]],
            dtype=jnp.float64,
        )
        resp = plan.evaluate(f_k, state, 2000.0, params, float(k), 0.01)
        assert bool(resp.successful)
        eps_p = float(resp.diagnostics["equivalent_plastic_strain"])
        np.testing.assert_allclose(
            float(resp.diagnostics["cohesion"]),
            float(np.interp(eps_p, knots, coh_table)),
            rtol=1.0e-12,
        )
        np.testing.assert_allclose(
            float(resp.diagnostics["friction_angle"]),
            float(np.interp(eps_p, knots, phi_table)),
            rtol=1.0e-12,
        )
        np.testing.assert_allclose(
            float(resp.diagnostics["dilation_angle"]),
            float(np.interp(eps_p, knots, psi_table)),
            rtol=1.0e-12,
        )
        cohesions.append(float(resp.diagnostics["cohesion"]))
        state = resp.trial_state
    # M3 implicit softening: cohesion softens ALREADY on step 1 (< 5e4) and monotonically thereafter.
    assert cohesions[0] < 5.0e4
    assert cohesions[-1] < cohesions[0]

    # Verify M3 implicit softening tangent against central finite differences on a yielding step.
    f_step1 = jnp.asarray(
        [[0.99, 0.055, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 0.99]], dtype=jnp.float64
    )
    state0 = plan.initialize_state((), jnp.float64)
    lin1 = plan.evaluate_linearized(f_step1, state0, 2000.0, params, 0.0, 0.01)
    assert bool(lin1.tangent_successful)
    direction = jnp.asarray(
        [[0.1, 0.3, -0.1], [0.2, -0.05, 0.1], [0.0, 0.1, 0.05]], dtype=jnp.float64
    )
    eps = 1.0e-6
    p_plus = plan.evaluate(
        f_step1 + eps * direction, state0, 2000.0, params, 0.0, 0.01
    ).first_piola
    p_minus = plan.evaluate(
        f_step1 - eps * direction, state0, 2000.0, params, 0.0, 0.01
    ).first_piola
    fd_action = (p_plus - p_minus) / (2.0 * eps)
    ad_action = jnp.einsum("ijkl,kl->ij", lin1.algorithmic_tangent, direction)
    np.testing.assert_allclose(ad_action, fd_action, rtol=1.0e-5, atol=1.0e-1)

    # Compose directly with NonlocalSofteningPlan: verify elastic step does NOT diffuse local eps_p!
    nonlocal_plan = NonlocalSofteningPlan(viscosity=0.05)
    f_elastic = jnp.diag(jnp.asarray([0.999, 0.999, 0.999], dtype=jnp.float64))
    r_nl_el = plan.evaluate_with_nonlocal(
        f_elastic,
        state0,
        2000.0,
        params,
        nonlocal_plan,
        jnp.asarray(0.03, dtype=jnp.float64),
        0.0,
        0.01,
    )
    assert bool(r_nl_el.successful)
    assert int(r_nl_el.branch_code) == 0
    # Local history[6] stays identically 0.0 while driving strain uses regularized nonlocal value!
    np.testing.assert_allclose(float(r_nl_el.trial_state[6]), 0.0, atol=1.0e-15)
    expected_reg = 0.01 / (0.05 + 0.01) * 0.03
    np.testing.assert_allclose(
        float(r_nl_el.diagnostics["driving_plastic_strain"]), expected_reg, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        float(r_nl_el.diagnostics["cohesion"]),
        float(np.interp(expected_reg, knots, coh_table)),
        rtol=1.0e-12,
    )

    # Plastic nonlocal step advances local history[6] by gamma only.
    r_nl = plan.evaluate_with_nonlocal(
        jnp.asarray(
            [[0.99, 0.08, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 0.99]], dtype=jnp.float64
        ),
        state,
        2000.0,
        params,
        nonlocal_plan,
        jnp.asarray(0.03, dtype=jnp.float64),
        0.0,
        0.01,
    )
    assert bool(r_nl.successful)
    np.testing.assert_allclose(
        float(r_nl.trial_state[6]),
        float(state[6]) + float(r_nl.diagnostics["plastic_multiplier"]),
        rtol=1.0e-12,
    )


def test_tensile_volume_memory_expansion_and_recompaction() -> None:
    dp = DruckerPragerMPMConstitutivePlan()
    params = DruckerPragerParameters(
        1.0e7,
        2.0e7,
        0.0,
        math.radians(30.0),
        math.radians(5.0),
        0.0,
        tensile_strength=0.0,
    )
    wrapper = TensileVolumeMemoryMPMWrapper(dp)
    state0 = wrapper.initialize_state((), jnp.float64)

    # 1. Isotropic tensile expansion to J = 1.2 -> v_gain accumulates ln(1.2), zero stress.
    f_exp = (1.2 ** (1.0 / 3.0)) * jnp.eye(3, dtype=jnp.float64)
    r1 = wrapper.evaluate(f_exp, state0, 1600.0, params, 0.0, 0.01)
    assert bool(r1.successful)
    np.testing.assert_allclose(
        float(r1.diagnostics["volume_gain"]), math.log(1.2), rtol=1.0e-10
    )
    np.testing.assert_allclose(r1.first_piola, jnp.zeros((3, 3)), atol=1.0e-8)

    # 2. Partial re-compaction to J = 1.1 -> absorbs compression in v_gain with ZERO spurious pressure!
    f_mid = (1.1 ** (1.0 / 3.0)) * jnp.eye(3, dtype=jnp.float64)
    r2 = wrapper.evaluate(f_mid, r1.trial_state, 1600.0, params, 0.01, 0.01)
    assert bool(r2.successful)
    np.testing.assert_allclose(r2.first_piola, jnp.zeros((3, 3)), atol=1.0e-8)
    np.testing.assert_allclose(
        float(r2.diagnostics["volume_gain"]), math.log(1.1), rtol=1.0e-10
    )

    # 3. Full re-compaction to J = 0.95 -> v_gain drains to 0 and compressive stress engages smoothly!
    f_comp = (0.95 ** (1.0 / 3.0)) * jnp.eye(3, dtype=jnp.float64)
    r3 = wrapper.evaluate(f_comp, r2.trial_state, 1600.0, params, 0.02, 0.01)
    assert bool(r3.successful)
    np.testing.assert_allclose(float(r3.diagnostics["volume_gain"]), 0.0, atol=1.0e-12)
    tau3 = r3.first_piola @ f_comp.T
    expected_p = -2.0e7 * math.log(0.95)
    np.testing.assert_allclose(-float(jnp.trace(tau3)) / 3.0, expected_p, rtol=1.0e-10)


# ===========================================================================
# 4. Poromechanics (Two-Phase, Three-Phase Unsaturated, Seepage, Transition, IBM)
# ===========================================================================


def test_single_point_two_phase_terzaghi_dissipation_and_low_k_stability() -> None:
    # Unconditional stability test at ultra-low permeability k = 1e-12 m/s and large dt = 1.0 s.
    clay_plan = SinglePointTwoPhaseMPMPlan(2.2e9, 1.0e-12, 1000.0, 2650.0)
    ms = jnp.asarray([1600.0, 1600.0], dtype=jnp.float64)
    mw = jnp.asarray([400.0, 400.0], dtype=jnp.float64)
    vs = jnp.asarray([[0.0], [0.0]], dtype=jnp.float64)
    vw = jnp.asarray([[0.1], [-0.2]], dtype=jnp.float64)
    fs = jnp.asarray([[10.0], [-5.0]], dtype=jnp.float64)
    fw = jnp.asarray([[-10.0], [5.0]], dtype=jnp.float64)
    porosity = jnp.asarray([0.4, 0.4], dtype=jnp.float64)
    vol = jnp.asarray([1.0, 1.0], dtype=jnp.float64)

    res_low_k = clay_plan.solve_nodal_momentum(ms, mw, vs, vw, fs, fw, porosity, vol, 1.0)
    assert bool(res_low_k.successful)
    assert float(res_low_k.momentum_conservation_defect) < 1.0e-11
    # Ultra-low permeability locks solid and fluid velocities together (undrained limit).
    np.testing.assert_allclose(
        res_low_k.solid_velocity, res_low_k.fluid_velocity, atol=1.0e-9
    )
    assert bool(jnp.all(res_low_k.drag_dissipation >= 0.0))

    # 1D Terzaghi consolidation pore-pressure dissipation on a 10-cell saturated column.
    n_cells = 10
    dz = 0.1
    n0 = 0.4
    kw = 1.0e7
    k_hyd = 1.0e-3
    e_oed = 1.0e7
    plan = SinglePointTwoPhaseMPMPlan(kw, k_hyd, 1000.0, 2650.0)
    pw = jnp.full((n_cells,), 1.0e4, dtype=jnp.float64)
    eps_s = jnp.zeros((n_cells,), dtype=jnp.float64)
    vs_n = jnp.zeros((n_cells + 1, 1), dtype=jnp.float64)
    vw_n = jnp.zeros((n_cells + 1, 1), dtype=jnp.float64)
    ms_n = jnp.full((n_cells + 1,), (1.0 - n0) * 2650.0 * dz, dtype=jnp.float64)
    mw_n = jnp.full((n_cells + 1,), n0 * 1000.0 * dz, dtype=jnp.float64)
    n_n = jnp.full((n_cells + 1,), n0, dtype=jnp.float64)
    vol_n = jnp.full((n_cells + 1,), dz, dtype=jnp.float64)
    dt = 1.0e-4
    initial_pw_mean = float(jnp.mean(pw))
    total_drag_diss = 0.0

    for _ in range(120):
        # Top boundary node (-1) is drained (pw = 0); bottom node (0) is fixed/impermeable.
        sig_eff = e_oed * eps_s
        p_ext_top = 1.0e4
        # Nodal internal forces from effective stress + pore pressure gradient.
        fs_i = jnp.zeros((n_cells + 1, 1), dtype=jnp.float64)
        fw_i = jnp.zeros((n_cells + 1, 1), dtype=jnp.float64)
        for i in range(1, n_cells):
            fs_i = fs_i.at[i, 0].set(
                (sig_eff[i] - sig_eff[i - 1]) - (1.0 - n0) * (pw[i] - pw[i - 1])
            )
            fw_i = fw_i.at[i, 0].set(-n0 * (pw[i] - pw[i - 1]))
        # Top node: surcharge -p_ext_top balanced by internal stress & drained pw=0 outside.
        fs_i = fs_i.at[n_cells, 0].set(
            -sig_eff[n_cells - 1] + (1.0 - n0) * pw[n_cells - 1] - p_ext_top
        )
        fw_i = fw_i.at[n_cells, 0].set(n0 * pw[n_cells - 1])

        mom = plan.solve_nodal_momentum(
            ms_n, mw_n, vs_n, vw_n, fs_i, fw_i, n_n, vol_n, dt
        )
        assert bool(mom.successful)
        vs_n = mom.solid_velocity.at[0, 0].set(0.0)
        vw_n = mom.fluid_velocity.at[0, 0].set(0.0)
        total_drag_diss += float(jnp.sum(mom.drag_dissipation))

        div_s = (vs_n[1:, 0] - vs_n[:-1, 0]) / dz
        div_w = (vw_n[1:, 0] - vw_n[:-1, 0]) / dz
        eps_s = eps_s + div_s * dt
        p_res = plan.update_pore_pressure(pw, jnp.full((n_cells,), n0), div_s, div_w, dt)
        assert bool(p_res.successful)
        pw = p_res.pore_pressure

    assert float(jnp.mean(pw)) < initial_pw_mean
    assert total_drag_diss > 0.0

    # Material-segregated smoothing never smears pore pressures across distinct materials.
    weights = jnp.asarray([[0.5, 0.5], [0.5, 0.5]], dtype=jnp.float64)
    p_two = jnp.asarray([100.0, 0.0], dtype=jnp.float64)
    smoothed = plan.smooth_pore_pressure_by_material(
        p_two, weights, jnp.asarray([1.0, 1.0]), jnp.asarray([0, 1]), alpha=1.0
    )
    np.testing.assert_allclose(smoothed, p_two, atol=1.0e-12)


def test_single_point_unsaturated_van_genuchten_bishop_and_2x2_balance() -> None:
    retention = VanGenuchtenMualem(1.0e-4, 2.0, residual_saturation=0.1)
    plan = SinglePointUnsaturatedMPMPlan(retention, water_bulk_modulus=2.2e9)

    pw = jnp.asarray([-2.0e4, 5.0e3], dtype=jnp.float64)
    pg = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    ret = plan.evaluate_retention(pw, pg)
    assert 0.1 < float(ret.saturation[0]) < 1.0
    assert float(ret.water_relative_permeability[0]) < 1.0
    assert float(ret.gas_relative_permeability[0]) > 0.0
    np.testing.assert_allclose(float(ret.saturation[1]), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(float(ret.gas_relative_permeability[1]), 0.0, atol=1.0e-12)

    # Bishop effective stress sigma' = sigma + (S_w p_w + (1 - S_w) p_g) I.
    sigma_tot = jnp.broadcast_to(-1.0e5 * jnp.eye(3, dtype=jnp.float64), (2, 3, 3))
    sigma_eff, chi = plan.bishop_effective_stress(sigma_tot, pw, pg)
    np.testing.assert_allclose(chi, ret.saturation, rtol=1.0e-12)
    expected_p_eff = ret.saturation[0] * pw[0] + (1.0 - ret.saturation[0]) * pg[0]
    np.testing.assert_allclose(
        sigma_eff[0], sigma_tot[0] + expected_p_eff * jnp.eye(3), rtol=1.0e-12
    )

    # Coupled 2x2 drainage update: positive water divergence (drainage) drops pw and Sw.
    bal = plan.update_pore_pressures(
        pw,
        pg,
        jnp.asarray([0.4, 0.4], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.02, 0.0], dtype=jnp.float64),
        jnp.asarray([-0.02, 0.0], dtype=jnp.float64),
        0.1,
    )
    assert bool(jnp.all(bal.successful))
    assert float(bal.delta_water_pressure[0]) < 0.0
    assert float(bal.saturation[0]) < float(ret.saturation[0])
    np.testing.assert_allclose(float(bal.delta_gas_pressure[1]), 0.0, atol=1.0e-12)


def test_seepage_face_free_surface_transition_and_ibm_projection() -> None:
    # 1. Seepage face & infiltration complementarity BCs.
    bc = SeepageFaceHydraulicBoundaryPlan(
        seepage_mask=np.asarray([True, True, False, False], dtype=np.bool_),
        infiltration_mask=np.asarray([False, False, True, True], dtype=np.bool_),
        infiltration_flux=np.asarray([0.0, 0.0, 0.05, 0.05], dtype=np.float64),
        ponding_pressure=0.0,
    )
    res_bc = bc.apply(
        trial_pore_pressure=np.asarray([500.0, -300.0, -100.0, 200.0], dtype=np.float64),
        trial_normal_flux=np.asarray([0.01, -0.02, 0.0, 0.0], dtype=np.float64),
        hydraulic_conductance=1.0e-4,
    )
    assert bool(res_bc.successful)
    # Node 0: saturated seepage -> pw clamped to 0, outflow q_n > 0.
    np.testing.assert_allclose(float(res_bc.pore_pressure[0]), 0.0, atol=1.0e-12)
    assert float(res_bc.normal_flux[0]) > 0.0
    assert bool(res_bc.seepage_active[0])
    # Node 1: unsaturated seepage -> suction retained, ZERO non-physical inflow.
    np.testing.assert_allclose(float(res_bc.pore_pressure[1]), -300.0, atol=1.0e-12)
    np.testing.assert_allclose(float(res_bc.normal_flux[1]), 0.0, atol=1.0e-12)
    # Node 2: unsaturated infiltration -> inward flux q_n = -0.05, no runoff.
    np.testing.assert_allclose(float(res_bc.normal_flux[2]), -0.05, atol=1.0e-12)
    np.testing.assert_allclose(float(res_bc.runoff_flux[2]), 0.0, atol=1.0e-12)
    # Node 3: ponding infiltration -> pw capped at 0, positive runoff.
    np.testing.assert_allclose(float(res_bc.pore_pressure[3]), 0.0, atol=1.0e-12)
    assert bool(res_bc.ponding_active[3])
    assert float(res_bc.runoff_flux[3]) > 0.0

    # 2. Free-surface <-> porous-bed continuous n -> 1 transition.
    tr = evaluate_free_surface_bed_transition(
        np.asarray([0.4, 0.85, 1.0], dtype=np.float64),
        np.asarray([0.2, 0.2, 0.2], dtype=np.float64),
        1.0e-3,
        1000.0,
        1.0e-3,
    )
    assert bool(tr.successful)
    assert list(np.asarray(tr.regime_code)) == [0, 1, 2]
    assert float(tr.total_drag_coefficient[0]) > float(tr.total_drag_coefficient[1]) > 0.0
    np.testing.assert_allclose(float(tr.total_drag_coefficient[2]), 0.0, atol=1.0e-15)

    # 3. Pre/Post-projection IBM rigid coupling eliminates pressure-projection slip.
    ibm = ImmersedBoundaryMPMProjectionPlan()
    vel0 = jnp.asarray([[1.0, 0.0], [0.5, 0.2], [0.3, -0.1]], dtype=jnp.float64)
    alpha_ibm = jnp.asarray([1.0, 0.5, 0.0], dtype=jnp.float64)
    v_rigid = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    mass = jnp.asarray([2.0, 2.0, 2.0], dtype=jnp.float64)
    dt = 0.01

    pre = ibm.pre_project_velocity(vel0, alpha_ibm, v_rigid, mass, dt)
    assert bool(pre.successful)
    np.testing.assert_allclose(float(pre.maximum_slip_error), 0.0, atol=1.0e-14)
    # Simulate a pore-pressure projection step that perturbs velocity inside rigid body.
    v_after_pressure = pre.velocity + jnp.asarray(
        [[0.05, -0.02], [0.01, 0.0], [0.02, 0.0]]
    )
    post = ibm.post_project_velocity(
        v_after_pressure, alpha_ibm, v_rigid, mass, dt, pre_impulse=pre.impulse
    )
    assert bool(post.successful)
    np.testing.assert_allclose(float(post.maximum_slip_error), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(post.velocity[0], v_rigid, atol=1.0e-14)
    assert float(jnp.linalg.norm(post.rigid_reaction_force)) > 0.0


# ===========================================================================
# 5. Geotech Workflows
# ===========================================================================


def test_geostatic_k0_state_zero_initial_unbalanced_acceleration() -> None:
    # 1D column of height H = 4 m with 4 uniform cells of dz = 1 m (midpoints at z = 0.5, 1.5, 2.5, 3.5).
    z_mid = jnp.asarray([0.5, 1.5, 2.5, 3.5], dtype=jnp.float64)
    rho = 2000.0
    g = 9.81
    k0 = 0.5
    geo = geostatic_k0_state(
        z_mid, 4.0, rho, k0, gravity=g, water_table_elevation=2.0, fluid_density=1000.0
    )
    assert bool(geo.admissible)
    # Verify exact analytical stresses and hydrostatic pore pressure.
    expected_sv_tot = -rho * g * (4.0 - z_mid)
    expected_pw = 1000.0 * g * jnp.maximum(2.0 - z_mid, 0.0)
    np.testing.assert_allclose(geo.pore_pressure, expected_pw, rtol=1.0e-12)
    np.testing.assert_allclose(
        geo.vertical_stress_effective, expected_sv_tot + expected_pw, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        geo.horizontal_stress_effective, k0 * geo.vertical_stress_effective, rtol=1.0e-12
    )

    # Verify ZERO initial unbalanced nodal acceleration on interior nodes (i = 1, 2, 3)
    # of a linear 1D MPM mesh: f_int_i = -sum_p V_p sigma_zz grad_N_i, f_ext_i = -sum_p m_p g N_i.
    dz = 1.0
    sigma_zz = geo.total_stress[:, 2, 2]
    for i in range(1, 4):
        # Node i receives half mass from element i-1 and element i.
        f_int = -dz * (sigma_zz[i - 1] * (1.0 / dz) + sigma_zz[i] * (-1.0 / dz))
        f_ext = -rho * dz * g * (0.5 + 0.5)
        np.testing.assert_allclose(float(f_int + f_ext), 0.0, atol=1.0e-10)


def test_cundall_dynamic_relaxation_decays_kinetic_energy() -> None:
    plan = CundallDynamicRelaxationPlan(
        0.75, force_tolerance=1.0e-3, kinetic_tolerance=1.0e-7
    )
    k_spring = 100.0
    mass = jnp.asarray([1.0], dtype=jnp.float64)
    u = jnp.asarray([[0.0]], dtype=jnp.float64)
    v = jnp.asarray([[0.0]], dtype=jnp.float64)
    f_ext = jnp.asarray([[-10.0]], dtype=jnp.float64)
    dt = 0.02
    peak_ke = 0.0
    converged = False
    for _ in range(400):
        f_int = -k_spring * u
        res = plan.apply(f_int, f_ext, v, mass, dt)
        assert bool(res.successful)
        v = res.velocity
        u = u + dt * v
        peak_ke = max(peak_ke, float(res.kinetic_energy))
        if bool(res.converged):
            converged = True
            break
    assert converged
    assert float(res.kinetic_energy) < 1.0e-5 * peak_ke
    np.testing.assert_allclose(float(u[0, 0]), -0.1, rtol=1.0e-2)


def test_mibf_basal_friction_field_and_adhesive_contact() -> None:
    plane = _HalfSpacePlane(0.0)
    # Basal friction field varies from 0.2 at x=0 to 1.0 at x=1.
    grid_mu = BasalFrictionField.from_grid(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        np.asarray([[0.2, 0.2], [1.0, 1.0]], dtype=np.float64),
    )
    mibf = MaterialInducedBoundaryFrictionPlan(
        plane, grid_mu, material_friction_angle=math.radians(30.0)
    )
    coords = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    eff_mu = mibf.effective_friction(coords)
    # At x=0: basal 0.2 < tan(30 deg) -> 0.2; at x=1: basal 1.0 > tan(30 deg) -> capped at tan(30 deg).
    np.testing.assert_allclose(float(eff_mu[0]), 0.2, rtol=1.0e-12)
    np.testing.assert_allclose(
        float(eff_mu[1]), math.tan(math.radians(30.0)), rtol=1.0e-12
    )

    vel = jnp.asarray([[2.0, -1.0], [2.0, -1.0]], dtype=jnp.float64)
    mass = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    res_mibf = mibf.apply(coords, vel, mass, 0.01)
    assert bool(res_mibf.successful)
    # Both nodes stop penetrating (v_y == 0); node 1 decelerates more tangentially due to higher mu.
    np.testing.assert_allclose(res_mibf.velocity[:, 1], 0.0, atol=1.0e-12)
    assert float(res_mibf.velocity[1, 0]) < float(res_mibf.velocity[0, 0])

    # Adhesive MPM contact: holds weak pull-off, breaks on strong pull-off, then zero tension.
    adh = AdhesiveMPMContactPlan(
        plane, friction_coefficient=0.3, tensile_bond_strength=100.0
    )
    bonded = jnp.asarray([True, True], dtype=jnp.bool_)
    area = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    # Max tensile impulse = 100 * 1 * 0.01 = 1.0; node 0 pulls with 0.5 (holds), node 1 with 3.0 (breaks).
    v_pull = jnp.asarray([[0.0, 0.5], [0.0, 3.0]], dtype=jnp.float64)
    r_adh1 = adh.apply(coords, v_pull, mass, bonded, area, 0.01)
    assert bool(r_adh1.constraint.successful)
    assert bool(r_adh1.bonded[0]) and not bool(r_adh1.bonded[1])
    assert int(r_adh1.debonded_count) == 1
    np.testing.assert_allclose(float(r_adh1.constraint.velocity[0, 1]), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(float(r_adh1.constraint.velocity[1, 1]), 2.0, atol=1.0e-12)

    # Subsequent pull on debonded node 1 experiences zero tensile restoring force.
    r_adh2 = adh.apply(coords, v_pull, mass, r_adh1.bonded, area, 0.01)
    np.testing.assert_allclose(float(r_adh2.constraint.velocity[1, 1]), 3.0, atol=1.0e-12)


def test_kelvin_voigt_boundary_eliminates_static_drift_vs_pure_dashpot() -> None:
    areas = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
    # Dashpot damping c_n = rho * c_p * A = 200 * 50 * 1 = 1e4; spring k_n = 1e5
    # gives relaxation time tau = c_n / k_n = 0.1 s, settling to u_eq = F / k_n = 0.1 m.
    dashpot = LysmerKuhlemeyerDashpot(areas, 200.0, 50.0, 30.0)
    kv = KelvinVoigtBoundaryPlan(
        dashpot, normal_stiffness=1.0e5, tangential_stiffness=5.0e4
    )

    f_const = jnp.asarray([[1.0e4, 0.0]], dtype=jnp.float64)
    m = 500.0
    dt = 2.0e-3
    u_dash, v_dash = (
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
    )
    u_kv, v_kv = (
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
    )

    for _ in range(500):
        fd = dashpot.evaluate(v_dash, dt).force
        v_dash = v_dash + dt * (f_const + fd) / m
        u_dash = u_dash + dt * v_dash

        r_kv = kv.evaluate(u_kv, v_kv, dt)
        assert bool(r_kv.successful)
        v_kv = v_kv + dt * (f_const + r_kv.force) / m
        u_kv = u_kv + dt * v_kv

    # Kelvin-Voigt converges to exact analytical static equilibrium u_eq = F / k_n = 0.1 m;
    # pure dashpot drifts continuously (u_dash ~ F * t / c_n = 1.0 m >> u_eq).
    np.testing.assert_allclose(float(u_kv[0, 0]), 0.1, rtol=1.0e-2)
    assert float(u_dash[0, 0]) > 5.0 * float(u_kv[0, 0])


def test_staged_excavation_construction_and_moving_window_ale() -> None:
    # 1. Staged excavation & construction mass/active-mask accounting.
    cap = 6
    lc_plan = MPMParticleLifecyclePlan(cap)
    lc_state, valid = lc_plan.initialize(
        jnp.arange(cap, dtype=jnp.int64),
        jnp.asarray([10.0, 10.0, 15.0, 15.0, 20.0, 20.0], dtype=jnp.float64),
        jnp.asarray([True, True, True, True, False, False], dtype=jnp.bool_),
    )
    assert bool(valid)
    dummy_particles = MPMParticleState(
        jnp.zeros((cap, 2), dtype=jnp.float64),
        jnp.zeros((cap, 2), dtype=jnp.float64),
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (cap, 2, 2)),
        jnp.zeros((cap, 2, 2), dtype=jnp.float64),
        jnp.ones((cap,), dtype=jnp.float64),
        jnp.zeros((cap, 2, 2), dtype=jnp.float64),
        jnp.zeros((cap,), dtype=jnp.float64),
        jnp.ones((cap,), dtype=jnp.float64),
        jnp.zeros((cap, 0), dtype=jnp.float64),
    )
    cohorts = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
    # Stage 0: foundation(0) + slope(1); Stage 1: build embankment(2); Stage 2: excavate slope(1).
    staged = StagedExcavationConstructionPlan(
        lc_plan, cohorts, [[0, 1], [0, 1, 2], [0, 2]]
    )
    s1 = staged.apply_stage(dummy_particles, lc_state, 1)
    assert bool(s1.successful)
    np.testing.assert_allclose(float(s1.added_mass), 40.0, atol=1.0e-12)
    np.testing.assert_allclose(float(s1.active_mass_after), 90.0, atol=1.0e-12)
    np.testing.assert_allclose(float(s1.mass_balance_defect), 0.0, atol=1.0e-12)

    s2 = staged.apply_stage(dummy_particles, s1.lifecycle, 2)
    assert bool(s2.successful)
    np.testing.assert_allclose(float(s2.removed_mass), 30.0, atol=1.0e-12)
    np.testing.assert_allclose(float(s2.active_mass_after), 60.0, atol=1.0e-12)
    assert int(s2.active_count) == 4
    np.testing.assert_allclose(float(s2.mass_balance_defect), 0.0, atol=1.0e-12)

    # 2. Moving-window ALE offset invariance & integer-cell nodal shifting.
    window = MovingWindowGridOffsetPlan(
        np.asarray([0.5, 0.5], dtype=np.float64),
        (10, 10),
        axis_mask=(True, False),
        recenter_margin_cells=1.0,
    )
    w_state = window.initialize(np.asarray([0.0, 0.0], dtype=np.float64))
    pts = jnp.asarray([[4.1, 2.3], [4.4, 2.7]], dtype=jnp.float64)
    frac_before = jnp.mod(window.world_to_window(pts, w_state) / 0.5, 1.0)
    upd = window.update(pts, w_state)
    assert bool(upd.successful) and bool(upd.shifted)
    # Horizontal x shifted by exact integer cells; vertical y stayed fixed (axis_mask[1]=False).
    assert int(upd.delta_cells[0]) > 0
    assert int(upd.delta_cells[1]) == 0
    # Exact round-trip and fractional cell coordinate invariance!
    np.testing.assert_allclose(
        window.window_to_world(upd.window_positions, upd.state), pts, atol=1.0e-14
    )
    frac_after = jnp.mod(upd.window_positions / 0.5, 1.0)
    np.testing.assert_allclose(frac_after, frac_before, atol=1.0e-13)

    # Nodal field shifts cleanly with zero interpolation error.
    nodal = jnp.arange(100, dtype=jnp.float64).reshape((10, 10))
    shifted = window.shift_nodal_field(nodal, upd.delta_cells)
    dx_cells = int(upd.delta_cells[0])
    np.testing.assert_allclose(
        shifted[: 10 - dx_cells, :], nodal[dx_cells:, :], atol=1.0e-14
    )
    np.testing.assert_allclose(shifted[10 - dx_cells :, :], 0.0, atol=1.0e-14)


def test_shock_impact_swift_and_steinberg_guinan_end_to_end() -> None:
    eos = MieGruneisenShockEOS(2700.0, 5328.0, 1.34, 2.0)
    f = jnp.asarray(
        [[0.94, 0.06, 0.0], [0.0, 0.98, 0.0], [0.0, 0.0, 0.98]], dtype=jnp.float64
    )

    swift = SwiftHardeningLaw(26.0e9, 450.0e6, 0.01, 0.2)
    plan_sw = ShockImpactMPMConstitutivePlan(eos, swift)
    r_sw = plan_sw.evaluate(
        f, plan_sw.initialize_state((), jnp.float64), 2700.0, None, 0.0, 1.0e-4
    )
    assert bool(r_sw.successful) and int(r_sw.branch_code) == 1
    np.testing.assert_allclose(
        float(r_sw.diagnostics["undamaged_equivalent_stress"]),
        float(r_sw.diagnostics["yield_stress"]),
        rtol=1.0e-8,
    )

    sg = SteinbergGuinanStrengthLaw(26.0e9, 290.0e6, 680.0e6, 125.0, 0.1, 6.5e-11, 6.2e-4)
    plan_sg = ShockImpactMPMConstitutivePlan(eos, sg)
    r_sg = plan_sg.evaluate(
        f, plan_sg.initialize_state((), jnp.float64), 2700.0, None, 0.0, 1.0e-4
    )
    assert bool(r_sg.successful) and int(r_sg.branch_code) == 1
    assert float(r_sg.diagnostics["shear_modulus"]) > 26.0e9
    np.testing.assert_allclose(
        float(r_sg.diagnostics["undamaged_equivalent_stress"]),
        float(r_sg.diagnostics["yield_stress"]),
        rtol=1.0e-8,
    )


def test_closed_selector_refusals_and_viscoplastic_softening_composition() -> None:
    base = StrainSofteningMohrCoulombMPMPlan()
    with pytest.raises(ValueError, match="formulation"):
        ViscoplasticMPMWrapperPlan(base, formulation="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="lode_formulation"):
        StateDependentGeotechMPMConstitutivePlan(
            lode_formulation="invalid"  # ty: ignore[invalid-argument-type]
        )

    # Compose StrainSofteningMohrCoulombMPMPlan inside ViscoplasticMPMWrapperPlan.
    vp_ssmc = ViscoplasticMPMWrapperPlan(base, formulation="duvaut-lions", viscosity=0.01)
    params = StrainSofteningMohrCoulombParameters(
        1.0e7,
        2.0e7,
        np.asarray([0.0, 0.05], dtype=np.float64),
        np.asarray([4.0e4, 1.0e4], dtype=np.float64),
        np.asarray([math.radians(32.0), math.radians(24.0)], dtype=np.float64),
        np.asarray([math.radians(6.0), 0.0], dtype=np.float64),
    )
    f = jnp.asarray(
        [[0.99, 0.03, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 0.99]], dtype=jnp.float64
    )
    r = vp_ssmc.evaluate(
        f, vp_ssmc.initialize_state((), jnp.float64), 2000.0, params, 0.0, 0.01
    )
    assert bool(r.successful)


def test_finite_difference_tangent_parity_and_layered_geostatic_prestress() -> None:
    # Finite-difference tangent check for FixedCorotatedMPMConstitutivePlan.
    fc = FixedCorotatedMPMConstitutivePlan(3)
    fc_par = FixedCorotatedParameters.from_young_poisson(3.0e6, 0.3)
    fc_state = fc.initialize_state((), jnp.float64)
    f0 = jnp.asarray(
        [[1.05, 0.08, -0.02], [0.01, 0.96, 0.04], [0.0, -0.03, 1.02]], dtype=jnp.float64
    )
    lin = fc.evaluate_linearized(f0, fc_state, 1000.0, fc_par, 0.0, 0.01)
    assert bool(lin.tangent_successful)
    eps = 1.0e-6
    for i in range(3):
        for j in range(3):
            df = jnp.zeros((3, 3), dtype=jnp.float64).at[i, j].set(eps)
            p_plus = fc.evaluate(f0 + df, fc_state, 1000.0, fc_par, 0.0, 0.01).first_piola
            p_minus = fc.evaluate(
                f0 - df, fc_state, 1000.0, fc_par, 0.0, 0.01
            ).first_piola
            fd = (p_plus - p_minus) / (2.0 * eps)
            np.testing.assert_allclose(
                lin.algorithmic_tangent[:, :, i, j], fd, rtol=1.0e-6, atol=1.0e-4
            )

    # Layered geostatic_k0_state + PrestressedMaterialState integration with NACC.
    nacc = NonAssociativeCamClayMPMConstitutivePlan()
    nacc_par = NonAssociativeCamClayParameters(1.0e7, 2.0e7, 1.2, 0.2, 3.0, 2.0e6)
    z = jnp.asarray([1.0, 3.0], dtype=jnp.float64)
    geo = geostatic_k0_state(
        z,
        4.0,
        2000.0,
        0.5,
        layer_top_elevations=np.asarray([4.0, 2.0], dtype=np.float64),
        layer_densities=np.asarray([1800.0, 2200.0], dtype=np.float64),
        constitutive_plan=nacc,
        parameters=nacc_par,
    )
    assert bool(geo.admissible)
    assert geo.prestressed_state is not None
    assert bool(jnp.all(geo.prestressed_state.admissible))
    # Depth integral at z=1: 2m of 1800 kg/m^3 + 1m of 2200 kg/m^3.
    expected_z1 = -(2.0 * 1800.0 + 1.0 * 2200.0) * 9.81
    np.testing.assert_allclose(
        float(geo.vertical_stress_effective[0]), expected_z1, rtol=1.0e-12
    )


# ===========================================================================
# 6. Targeted Audit Regressions, JIT Compilation, and AD Invariants
# ===========================================================================


class _ZeroNormalGeometry(StrictModule):
    """Degenerate geometry with zero boundary normal to test fail-closed guards."""

    z0: float

    def signed_distance(self, coordinates: Array) -> Array:
        return coordinates[..., -1] - self.z0

    def boundary_normal(self, coordinates: Array) -> Array:
        return jnp.zeros_like(coordinates)


def test_shock_impact_cauchy_yield_at_compression_jit_init_and_energy_budget() -> None:
    eos = MieGruneisenShockEOS(7850.0, 4569.0, 1.49, 2.17)
    jc = JohnsonCookStrengthLaw(
        77.0e9, 400.0e6, 200.0e6, 0.5, 0.015, 1.0, 1.0, 300.0, 1800.0
    )
    thermal = TaylorQuinneyThermalCoupling(
        taylor_quinney_beta=0.85, specific_heat=460.0, initial_temperature=325.0
    )
    dmg = MeshObjectiveJohnsonCookDamage(
        0.05, 3.44, -2.12, 0.002, 0.61, characteristic_length=0.01, cell_size=0.005
    )

    # C4: initialize_state must compile cleanly under eqx.filter_jit with attached thermal.
    plan_undmg = ShockImpactMPMConstitutivePlan(eos, jc, thermal=thermal)
    jit_init = eqx.filter_jit(lambda p: p.initialize_state((2,), jnp.float64))(plan_undmg)
    eager_init = plan_undmg.initialize_state((2,), jnp.float64)
    np.testing.assert_allclose(jit_init, eager_init, rtol=1.0e-14)
    np.testing.assert_allclose(jit_init[:, 8], 325.0, rtol=1.0e-14)

    # C3: Under strong compression J = 0.7 + plastic shear, Cauchy Mises stress q(sigma)
    # must match Cauchy yield_stress (NOT J-unscaled Kirchhoff yield!).
    jac_target = 0.7
    s_iso = jac_target ** (1.0 / 3.0)
    f_comp_shear = s_iso * jnp.asarray(
        [[1.0, 0.08, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    state0 = plan_undmg.initialize_state((), jnp.float64)
    resp = eqx.filter_jit(plan_undmg.evaluate)(
        f_comp_shear, state0, 7850.0, None, 0.0, 1.0e-4
    )
    assert bool(resp.successful)
    assert int(resp.branch_code) == 1
    sigma = (resp.first_piola @ f_comp_shear.T) / jac_target
    dev_sigma = sigma - (jnp.trace(sigma) / 3.0) * jnp.eye(3, dtype=jnp.float64)
    q_cauchy_actual = float(jnp.sqrt(1.5 * jnp.sum(dev_sigma * dev_sigma)))
    sig_y = float(resp.diagnostics["yield_stress"])
    np.testing.assert_allclose(q_cauchy_actual, sig_y, rtol=1.0e-8)
    np.testing.assert_allclose(
        float(resp.diagnostics["undamaged_equivalent_stress"]), sig_y, rtol=1.0e-8
    )

    # C3 + M7: With damage at J = 0.7, triaxiality uses Cauchy q_cauchy, plastic work
    # is degraded by (1 - D), and thermal internal energy deposition scales by beta.
    plan_dmg = ShockImpactMPMConstitutivePlan(eos, jc, damage=dmg, thermal=thermal)
    resp_d = eqx.filter_jit(plan_dmg.evaluate)(
        f_comp_shear, state0, 7850.0, ShockImpactParameters(cell_size=0.005), 0.0, 1.0e-4
    )
    assert bool(resp_d.successful)
    p_eos = float(resp_d.diagnostics["eos_pressure"])
    q_undmg_cauchy = float(resp_d.diagnostics["undamaged_equivalent_stress"])
    np.testing.assert_allclose(
        float(resp_d.diagnostics["triaxiality"]), -p_eos / q_undmg_cauchy, rtol=1.0e-12
    )
    dg = float(resp_d.diagnostics["equivalent_plastic_strain"])
    degrad = float(resp_d.diagnostics["degradation_factor"])
    expected_wp = degrad * (jac_target * q_undmg_cauchy) * dg
    np.testing.assert_allclose(
        float(resp_d.diagnostics["plastic_work_density"]), expected_wp, rtol=1.0e-10
    )
    expected_e_int = (-p_eos * (jac_target - 1.0) + 0.85 * expected_wp) / 7850.0
    np.testing.assert_allclose(
        float(resp_d.diagnostics["specific_internal_energy"]),
        expected_e_int,
        rtol=1.0e-10,
    )

    # M7: @checked rejects invalid component types cleanly.
    with pytest.raises(TypeError):
        ShockImpactMPMConstitutivePlan(
            eos,
            jc,
            damage="invalid",  # ty: ignore[invalid-argument-type]
        )


def test_fixed_corotated_2d_inversion_no_reflection_and_3d_repeated_sv_tangent() -> None:
    params = FixedCorotatedParameters(1.0e5, 2.0e5)
    mu, lam = 1.0e5, 2.0e5

    # C5: 2D inversion with BOTH in-plane singular values > 1 (diag(-2.0, 3.0))
    # must select R_2d = I_2 in SO(2) with ZERO spurious +4*mu out-of-plane energy.
    plan_2d = FixedCorotatedMPMConstitutivePlan(2)
    state_2d = plan_2d.initialize_state((), jnp.float64)
    f_inv_2d = jnp.diag(jnp.asarray([-2.0, 3.0], dtype=jnp.float64))
    r_2d = eqx.filter_jit(plan_2d.evaluate)(f_inv_2d, state_2d, 1000.0, params, 0.0, 0.01)
    assert bool(r_2d.successful)
    expected_energy_2d = (
        mu * ((-2.0 - 1.0) ** 2 + (3.0 - 1.0) ** 2) + 0.5 * lam * ((-6.0) - 1.0) ** 2
    )
    np.testing.assert_allclose(
        float(r_2d.reference_energy_density), expected_energy_2d, rtol=1.0e-12
    )
    # Verify 2D linearized tangent at inverted diag(-0.5, 1.0) against central FD.
    f_2d_pt = jnp.diag(jnp.asarray([-0.5, 1.0], dtype=jnp.float64))
    lin_2d = plan_2d.evaluate_linearized(f_2d_pt, state_2d, 1000.0, params, 0.0, 0.01)
    assert bool(lin_2d.tangent_successful)
    eps = 1.0e-6
    for i in range(2):
        for j in range(2):
            df = jnp.zeros((2, 2), dtype=jnp.float64).at[i, j].set(eps)
            p_plus = plan_2d.evaluate(
                f_2d_pt + df, state_2d, 1000.0, params, 0.0, 0.01
            ).first_piola
            p_minus = plan_2d.evaluate(
                f_2d_pt - df, state_2d, 1000.0, params, 0.0, 0.01
            ).first_piola
            np.testing.assert_allclose(
                lin_2d.algorithmic_tangent[:, :, i, j],
                (p_plus - p_minus) / (2.0 * eps),
                rtol=1.0e-6,
                atol=1.0e-3,
            )

    # H5: 3D inverted repeated singular values diag(-0.5, 1.0, 1.0) must have finite
    # exact Sylvester-equation tangent matching central finite differences and exact reverse AD.
    plan_3d = FixedCorotatedMPMConstitutivePlan(3)
    state_3d = plan_3d.initialize_state((), jnp.float64)
    f_inv_3d = jnp.diag(jnp.asarray([-0.5, 1.0, 1.0], dtype=jnp.float64))
    lin_3d = plan_3d.evaluate_linearized(f_inv_3d, state_3d, 1000.0, params, 0.0, 0.01)
    assert bool(lin_3d.tangent_successful)
    assert bool(jnp.all(jnp.isfinite(lin_3d.algorithmic_tangent)))
    direction = jnp.asarray(
        [[0.2, 0.3, -0.1], [-0.25, 0.15, 0.2], [0.1, -0.15, 0.3]], dtype=jnp.float64
    )
    p_plus = plan_3d.evaluate(
        f_inv_3d + eps * direction, state_3d, 1000.0, params, 0.0, 0.01
    ).first_piola
    p_minus = plan_3d.evaluate(
        f_inv_3d - eps * direction, state_3d, 1000.0, params, 0.0, 0.01
    ).first_piola
    np.testing.assert_allclose(
        jnp.einsum("ijkl,kl->ij", lin_3d.algorithmic_tangent, direction),
        (p_plus - p_minus) / (2.0 * eps),
        rtol=1.0e-6,
        atol=1.0e-3,
    )
    # Reverse-mode jax.grad on a mixed batch (proper + inverted) must be NaN-free and exact.
    f_batch = jnp.stack((jnp.eye(3, dtype=jnp.float64), f_inv_3d), axis=0)
    state_batch = plan_3d.initialize_state((2,), jnp.float64)
    rho_batch = jnp.asarray([1000.0, 1000.0], dtype=jnp.float64)
    grad_energy = jax.grad(
        lambda fb: jnp.sum(
            plan_3d.evaluate(
                fb, state_batch, rho_batch, params, 0.0, 0.01
            ).reference_energy_density
        )
    )(f_batch)
    assert bool(jnp.all(jnp.isfinite(grad_energy)))
    resp_batch = plan_3d.evaluate(f_batch, state_batch, rho_batch, params, 0.0, 0.01)
    np.testing.assert_allclose(
        grad_energy, resp_batch.first_piola, rtol=1.0e-10, atol=1.0e-8
    )


def test_sanisand_cyclic_reversal_bounded_alpha_and_fabric_ad() -> None:
    plan = SANISANDMSMPMConstitutivePlan(substeps=8)
    params = SANISANDMSParameters(atmospheric_pressure=101325.0)
    init = plan.initialize_state_from_stress(
        -1.0e5 * jnp.eye(3, dtype=jnp.float64), params, initial_void_ratio=0.80
    )
    state = init.state
    jit_eval = eqx.filter_jit(plan.evaluate)
    # Large alternating cyclic reversals that previously exploded back-stress alpha.
    for cycle in range(5):
        for shear in (0.04, -0.04):
            f_cyc = jnp.asarray(
                [[1.0, shear, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float64,
            )
            resp = jit_eval(f_cyc, state, 1900.0, params, float(cycle), 0.01)
            assert bool(resp.successful)
            state = resp.trial_state
            a_pack = state[6:12]
            a_mat = jnp.asarray(
                [
                    [a_pack[0], a_pack[5], a_pack[4]],
                    [a_pack[5], a_pack[1], a_pack[3]],
                    [a_pack[4], a_pack[3], a_pack[2]],
                ],
                dtype=jnp.float64,
            )
            alpha_norm = float(jnp.linalg.norm(a_mat))
            # Back-stress norm must remain strictly bounded (order M_b * sqrt(2/3) < 2.5).
            assert math.isfinite(alpha_norm) and alpha_norm < 2.5

    # H7: AD through SANISAND-MS including fabric_norm when fabric == 0 must have zero NaNs.
    f_step = jnp.asarray(
        [[1.0, 0.005, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )

    def loss_fn(f_in: Array) -> Array:
        res = plan.evaluate(f_in, init.state, 1900.0, params, 0.0, 0.01)
        return jnp.sum(res.first_piola**2) + res.diagnostics["fabric_norm"]

    grad_f = jax.grad(loss_fn)(f_step)
    assert bool(jnp.all(jnp.isfinite(grad_f)))


def test_viscoplastic_free_energy_dissipation_and_wrapper_contract_refusals() -> None:
    base = FiniteStrainJ2MPMConstitutivePlan()
    params = FiniteStrainJ2Parameters(1.0e7, 2.0e7, 1.0e5, 5.0e5)
    state0 = base.initialize_state((), jnp.float64)
    f_yield = jnp.asarray(
        [[1.0, 0.04, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    dt = 0.01

    # H8: Elastic limit (eta -> inf) must report exact elastic trial Hencky energy,
    # NOT rate-independent base energy!
    vp_el = ViscoplasticMPMWrapperPlan(
        base, formulation="duvaut-lions", viscosity=1.0e12, reference_stress=1.0e5
    )
    r_el = eqx.filter_jit(vp_el.evaluate)(f_yield, state0, 2000.0, params, 0.0, dt)
    assert bool(r_el.successful)
    tau_el = r_el.first_piola @ f_yield.T
    mean_el = float(jnp.trace(tau_el)) / 3.0
    dev_el = tau_el - mean_el * jnp.eye(3, dtype=jnp.float64)
    expected_energy = float(jnp.sum(dev_el * dev_el)) / (4.0 * 1.0e7) + mean_el**2 / (
        2.0 * 2.0e7
    )
    np.testing.assert_allclose(
        float(r_el.reference_energy_density), expected_energy, rtol=1.0e-10
    )
    ep_resp = base.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)
    assert float(r_el.reference_energy_density) > 5.0 * float(
        ep_resp.reference_energy_density
    )

    # H8: Intermediate viscosity dissipation exceeds weight * ep.dissipation due to overstress.
    vp_mid = ViscoplasticMPMWrapperPlan(
        base, formulation="duvaut-lions", viscosity=0.02, reference_stress=1.0e5
    )
    r_mid = vp_mid.evaluate(f_yield, state0, 2000.0, params, 0.0, dt)
    w_mid = float(r_mid.diagnostics["viscoplastic_relaxation_weight"])
    assert float(r_mid.dissipation_increment) > w_mid * float(
        ep_resp.dissipation_increment
    )

    # H8 + M5: Reject incompatible non-C_p^-1 base plans cleanly at construction.
    for bad_plan in (
        SANISANDMSMPMConstitutivePlan(),
        MuIMPMConstitutivePlan(1.0e6, 2.0e6),
        TaitFluidMPMConstitutivePlan(3),
    ):
        with pytest.raises(ValueError, match="C_p"):
            ViscoplasticMPMWrapperPlan(bad_plan)
        with pytest.raises(ValueError, match="C_p"):
            TensileVolumeMemoryMPMWrapper(bad_plan)


def test_tensile_volume_memory_does_not_accumulate_under_compressive_dilation() -> None:
    # M5: Dilative shear under compression (J_e < 1) must NOT accumulate v_gain > 0.
    dp = DruckerPragerMPMConstitutivePlan()
    params = DruckerPragerParameters(
        1.0e7,
        2.0e7,
        0.0,
        math.radians(30.0),
        math.radians(15.0),
        0.0,
        tensile_strength=0.0,
    )
    wrapper = TensileVolumeMemoryMPMWrapper(dp)
    state0 = wrapper.initialize_state((), jnp.float64)
    # Strong compressive volumetric strain (J = 0.96 < 1) plus shear driving dilative plastic flow.
    f_comp_dil = jnp.asarray(
        [[0.985, 0.08, 0.0], [0.0, 0.985, 0.0], [0.0, 0.0, 0.989]], dtype=jnp.float64
    )
    r_cd = wrapper.evaluate(f_comp_dil, state0, 1800.0, params, 0.0, 0.01)
    assert bool(r_cd.successful)
    np.testing.assert_allclose(float(r_cd.diagnostics["volume_gain"]), 0.0, atol=1.0e-14)


def test_subloading_mcc_implicit_hardening_and_fd_tangent() -> None:
    # H9: Verify StructuredSubloadingMCC hardening consistency and FD tangent parity.
    plan = StructuredSubloadingMCCMPMConstitutivePlan()
    g, k, m, comp = 8.0e6, 1.5e7, 1.2, 0.12
    params = StructuredSubloadingMCCParameters(g, k, m, comp, 15.0, 40.0)
    init = plan.initialize_state_from_stress(
        -6.0e4 * jnp.eye(3, dtype=jnp.float64),
        params,
        preconsolidation_pressure=2.0e5,
        structure_ratio=0.5,
    )
    f_shear = jnp.asarray(
        [[0.995, 0.015, 0.0], [0.0, 0.995, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    lin = plan.evaluate_linearized(f_shear, init.state, 1800.0, params, 0.0, 0.01)
    assert bool(lin.response.successful)
    assert bool(lin.tangent_successful)
    p_val = float(lin.response.diagnostics["mean_pressure"])
    pc_val = float(lin.response.diagnostics["preconsolidation_pressure"])
    p_tr = 6.0e4 - k * math.log(0.995 * 0.995)
    np.testing.assert_allclose(
        pc_val, 2.0e5 * math.exp(-(p_val - p_tr) / (k * comp)), rtol=1.0e-10
    )
    direction = jnp.asarray(
        [[0.15, 0.25, -0.05], [0.1, -0.1, 0.2], [0.0, 0.05, 0.1]], dtype=jnp.float64
    )
    eps = 1.0e-6
    p_plus = plan.evaluate(
        f_shear + eps * direction, init.state, 1800.0, params, 0.0, 0.01
    ).first_piola
    p_minus = plan.evaluate(
        f_shear - eps * direction, init.state, 1800.0, params, 0.0, 0.01
    ).first_piola
    np.testing.assert_allclose(
        jnp.einsum("ijkl,kl->ij", lin.algorithmic_tangent, direction),
        (p_plus - p_minus) / (2.0 * eps),
        rtol=1.0e-5,
        atol=1.0e-1,
    )


def test_poromechanics_ad_near_saturation_segment_smoothing_fingerprints_and_guards() -> (
    None
):
    # H11: jax.grad of evaluate_retention near and at saturation must produce zero NaNs.
    retention = VanGenuchtenMualem(1.0e-4, 2.0, residual_saturation=0.1)
    unsat = SinglePointUnsaturatedMPMPlan(retention, water_bulk_modulus=2.2e9)
    pw_probe = jnp.asarray([-5.0e3, -1.0e-3, 0.0, 2.0e3], dtype=jnp.float64)
    pg_probe = jnp.zeros_like(pw_probe)
    grad_krg = jax.grad(
        lambda pw: jnp.sum(
            unsat.evaluate_retention(pw, pg_probe).gas_relative_permeability
        )
    )(pw_probe)
    assert bool(jnp.all(jnp.isfinite(grad_krg)))

    # H12: Segment-based smoothing matches reference eager, JIT+material_count, and JIT-auto.
    two_phase = SinglePointTwoPhaseMPMPlan(2.2e9, 1.0e-4)
    rng = np.random.default_rng(7)
    n_p, n_n = 24, 6
    raw_w = rng.uniform(0.1, 1.0, size=(n_p, n_n))
    weights = jnp.asarray(raw_w / raw_w.sum(axis=1, keepdims=True), dtype=jnp.float64)
    pw_in = jnp.asarray(rng.uniform(-100.0, 500.0, size=(n_p,)), dtype=jnp.float64)
    vols = jnp.asarray(rng.uniform(0.5, 2.0, size=(n_p,)), dtype=jnp.float64)
    mats = jnp.asarray(rng.integers(0, 3, size=(n_p,)), dtype=jnp.int32)
    sm_eager = two_phase.smooth_pore_pressure_by_material(
        pw_in, weights, vols, mats, alpha=0.8
    )
    sm_jit_m = eqx.filter_jit(
        lambda p, w, v, m: two_phase.smooth_pore_pressure_by_material(
            p, w, v, m, alpha=0.8, material_count=3
        )
    )(pw_in, weights, vols, mats)
    sm_jit_auto = eqx.filter_jit(
        lambda p, w, v, m: two_phase.smooth_pore_pressure_by_material(
            p, w, v, m, alpha=0.8
        )
    )(pw_in, weights, vols, mats)
    np.testing.assert_allclose(sm_jit_m, sm_eager, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(sm_jit_auto, sm_eager, rtol=1.0e-13, atol=1.0e-13)

    # M2: SeepageFaceHydraulicBoundaryPlan.plan_id distinguishes masks with equal counts.
    bc_a = SeepageFaceHydraulicBoundaryPlan(np.asarray([True, False], dtype=np.bool_))
    bc_b = SeepageFaceHydraulicBoundaryPlan(np.asarray([False, True], dtype=np.bool_))
    assert bc_a.plan_id != bc_b.plan_id

    # M9: solve_nodal_momentum refuses invalid n <= 0, vol < 0, k_hyd <= 0, ms < 0, mw < 0.
    ms = jnp.asarray([10.0], dtype=jnp.float64)
    mw = jnp.asarray([5.0], dtype=jnp.float64)
    vs = jnp.asarray([[0.1]], dtype=jnp.float64)
    vw = jnp.asarray([[0.2]], dtype=jnp.float64)
    f0 = jnp.asarray([[0.0]], dtype=jnp.float64)
    n_ok = jnp.asarray([0.4], dtype=jnp.float64)
    v_ok = jnp.asarray([1.0], dtype=jnp.float64)
    assert not bool(
        two_phase.solve_nodal_momentum(
            ms, mw, vs, vw, f0, f0, jnp.asarray([0.0], dtype=jnp.float64), v_ok, 0.01
        ).successful
    )
    assert not bool(
        two_phase.solve_nodal_momentum(
            ms, mw, vs, vw, f0, f0, n_ok, jnp.asarray([-1.0], dtype=jnp.float64), 0.01
        ).successful
    )
    assert not bool(
        two_phase.solve_nodal_momentum(
            ms, mw, vs, vw, f0, f0, n_ok, v_ok, 0.01, hydraulic_conductivity=-1.0e-4
        ).successful
    )
    assert not bool(
        two_phase.solve_nodal_momentum(
            jnp.asarray([-1.0], dtype=jnp.float64), mw, vs, vw, f0, f0, n_ok, v_ok, 0.01
        ).successful
    )

    # M9: IBM projection jax.grad at alpha == 1.0 must produce zero NaNs.
    ibm = ImmersedBoundaryMPMProjectionPlan()
    vel_ibm = jnp.asarray([[1.0, 0.0], [0.5, -0.2]], dtype=jnp.float64)
    alpha_ibm = jnp.asarray([1.0, 0.5], dtype=jnp.float64)
    v_rig = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    m_ibm = jnp.asarray([2.0, 2.0], dtype=jnp.float64)
    grad_ibm = jax.grad(
        lambda v: (
            ibm.pre_project_velocity(v, alpha_ibm, v_rig, m_ibm, 0.01).maximum_slip_error
            + jnp.sum(
                ibm.pre_project_velocity(v, alpha_ibm, v_rig, m_ibm, 0.01).velocity ** 2
            )
        )
    )(vel_ibm)
    assert bool(jnp.all(jnp.isfinite(grad_ibm)))


def test_geotech_workflows_dissipation_ad_ponded_seabed_fingerprints_and_subcell_ale() -> (
    None
):
    # H10: MIBF sticking dissipation == 0.5 * m * v_t^2 (exact KE loss, not 2x!)
    # and jax.grad at v_t == 0 is finite.
    plane0 = _HalfSpacePlane(0.0)
    plane5 = _HalfSpacePlane(5.0)
    grid_mu = BasalFrictionField.from_grid(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        np.asarray([[0.5, 0.5], [0.5, 0.5]], dtype=jnp.float64),
    )
    # M9: BasalFrictionField.evaluate compiles cleanly under eqx.filter_jit.
    coords = jnp.asarray([[0.5, 0.0]], dtype=jnp.float64)
    np.testing.assert_allclose(
        eqx.filter_jit(grid_mu.evaluate)(coords), jnp.asarray([0.5], dtype=jnp.float64)
    )
    mibf0 = MaterialInducedBoundaryFrictionPlan(
        plane0, grid_mu, material_friction_angle=math.radians(40.0)
    )
    mibf5 = MaterialInducedBoundaryFrictionPlan(
        plane5, grid_mu, material_friction_angle=math.radians(40.0)
    )
    assert mibf0.plan_id != mibf5.plan_id  # M2: geometry identity included in plan_id.

    mass = jnp.asarray([2.0], dtype=jnp.float64)
    # Sticking contact: v_n = -4 -> j_n = 8, cap_t = 0.5 * 8 = 4 >= m * v_t = 2 * 1.5 = 3.
    vel_stick = jnp.asarray([[1.5, -4.0]], dtype=jnp.float64)
    res_stick = mibf0.apply(coords, vel_stick, mass, 0.01)
    assert bool(res_stick.successful)
    np.testing.assert_allclose(
        float(res_stick.dissipation), 0.5 * 2.0 * 1.5**2, rtol=1.0e-12
    )
    # Sliding contact: v_t = 3.0 -> j_t = 4.0 < 6.0, exact KE loss = 4*(3 - 4/(2*2)) = 8.0.
    vel_slide = jnp.asarray([[3.0, -4.0]], dtype=jnp.float64)
    res_slide = mibf0.apply(coords, vel_slide, mass, 0.01)
    ke_t_before = 0.5 * 2.0 * 3.0**2
    ke_t_after = 0.5 * 2.0 * float(res_slide.velocity[0, 0]) ** 2
    np.testing.assert_allclose(
        float(res_slide.dissipation), ke_t_before - ke_t_after, rtol=1.0e-12
    )
    # H10: jax.grad at v_t == 0 is finite for BOTH MIBF and AdhesiveMPMContactPlan.
    vel_zero_t = jnp.asarray([[0.0, -2.0]], dtype=jnp.float64)
    grad_mibf = jax.grad(
        lambda v: (
            jnp.sum(mibf0.apply(coords, v, mass, 0.01).velocity ** 2)
            + mibf0.apply(coords, v, mass, 0.01).dissipation
        )
    )(vel_zero_t)
    assert bool(jnp.all(jnp.isfinite(grad_mibf)))

    adh0 = AdhesiveMPMContactPlan(
        plane0, friction_coefficient=0.4, tensile_bond_strength=100.0
    )
    adh5 = AdhesiveMPMContactPlan(
        plane5, friction_coefficient=0.4, tensile_bond_strength=100.0
    )
    assert adh0.plan_id != adh5.plan_id  # M2: geometry identity included in plan_id.
    bonded = jnp.asarray([True], dtype=jnp.bool_)
    area = jnp.asarray([1.0], dtype=jnp.float64)
    grad_adh = jax.grad(
        lambda v: (
            jnp.sum(
                adh0.apply(coords, v, mass, bonded, area, 0.01).constraint.velocity ** 2
            )
            + adh0.apply(coords, v, mass, bonded, area, 0.01).constraint.dissipation
        )
    )(vel_zero_t)
    assert bool(jnp.all(jnp.isfinite(grad_adh)))

    # H10: AdhesiveMPMContactPlan pure-tangential shear at v_n == 0 is active & continuous.
    v_pure_shear = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
    r_vn0 = adh0.apply(coords, v_pure_shear, mass, bonded, area, 0.01)
    assert bool(r_vn0.constraint.successful)
    assert bool(r_vn0.constraint.active_mask[0])
    # Max bonded shear impulse = mu * sigma_adh * area * dt = 0.4 * 100 * 1 * 0.01 = 0.4.
    np.testing.assert_allclose(
        float(r_vn0.constraint.velocity[0, 0]), 1.0 - 0.4 / 2.0, rtol=1.0e-12
    )
    # H10: Degenerate normal flags successful == False.
    adh_bad = AdhesiveMPMContactPlan(
        _ZeroNormalGeometry(0.0), friction_coefficient=0.4, tensile_bond_strength=100.0
    )
    assert not bool(
        adh_bad.apply(
            coords, v_pure_shear, mass, bonded, area, 0.01
        ).constraint.successful
    )

    # M2: CundallDynamicRelaxationPlan fingerprints kinetic_tolerance and rejects NaN.
    c1 = CundallDynamicRelaxationPlan(0.75, kinetic_tolerance=1.0e-4)
    c2 = CundallDynamicRelaxationPlan(0.75, kinetic_tolerance=1.0e-6)
    c_inf = CundallDynamicRelaxationPlan(0.75)
    assert len({c1.plan_id, c2.plan_id, c_inf.plan_id}) == 3
    with pytest.raises(ValueError):
        CundallDynamicRelaxationPlan(0.75, kinetic_tolerance=float("nan"))

    # M6: geostatic_k0_state ponded seabed (z_wt = 10 > z_surf = 4) produces buoyant compression.
    z_seabed = jnp.asarray([1.0, 3.0], dtype=jnp.float64)
    geo_pond = geostatic_k0_state(
        z_seabed,
        4.0,
        2000.0,
        0.5,
        gravity=9.81,
        water_table_elevation=10.0,
        fluid_density=1000.0,
    )
    assert bool(geo_pond.admissible)
    expected_eff = -(2000.0 - 1000.0) * 9.81 * (4.0 - z_seabed)
    np.testing.assert_allclose(
        geo_pond.vertical_stress_effective, expected_eff, rtol=1.0e-12
    )
    assert bool(jnp.all(geo_pond.vertical_stress_effective < 0.0))
    # M6: Mismatched single layer argument raises ValueError; non-descending tops -> inadmissible.
    with pytest.raises(ValueError, match="layer_top_elevations"):
        geostatic_k0_state(
            z_seabed,
            4.0,
            2000.0,
            0.5,
            layer_top_elevations=np.asarray([4.0, 2.0], dtype=np.float64),
        )
    geo_bad_tops = geostatic_k0_state(
        z_seabed,
        4.0,
        2000.0,
        0.5,
        layer_top_elevations=np.asarray([2.0, 4.0], dtype=np.float64),
        layer_densities=np.asarray([1800.0, 2200.0], dtype=np.float64),
    )
    assert not bool(geo_bad_tops.admissible)

    # M9: MovingWindowGridOffsetPlan sub-cell recenter_margin_cells < |drift| < 1.0 shifts!
    win = MovingWindowGridOffsetPlan(
        np.asarray([1.0], dtype=np.float64), (10,), recenter_margin_cells=0.5
    )
    w_state = win.initialize(np.asarray([0.0], dtype=np.float64))
    # Window center is 5.0; centroid 5.7 gives drift_cells = +0.7 in (0.5, 1.0).
    upd = win.update(jnp.asarray([[5.7]], dtype=jnp.float64), w_state)
    assert bool(upd.successful) and bool(upd.shifted)
    assert int(upd.delta_cells[0]) == 1


def test_traced_parameter_construction_under_jit_grad_and_barker_gray_creep() -> None:
    # Traced dynamic-leaf parameter construction inside jax.grad & jax.jit.
    f_test = jnp.asarray(
        [[1.04, 0.05, 0.0], [0.0, 0.98, 0.0], [0.0, 0.0, 0.99]], dtype=jnp.float64
    )
    fc_plan = FixedCorotatedMPMConstitutivePlan(3)
    fc_state = fc_plan.initialize_state((), jnp.float64)

    @jax.jit
    def grad_mu(mu_val: Array) -> Array:
        return jax.grad(
            lambda m: (
                fc_plan.evaluate(
                    f_test,
                    fc_state,
                    1000.0,
                    FixedCorotatedParameters(m, 2.0e5),
                    0.0,
                    0.01,
                ).reference_energy_density
            )
        )(mu_val)

    g_mu = grad_mu(jnp.asarray(1.0e5, dtype=jnp.float64))
    assert bool(jnp.isfinite(g_mu)) and float(g_mu) > 0.0

    # Traced MieGruneisenShockEOS inside jax.grad.
    g_c0 = jax.jit(
        jax.grad(
            lambda c0: (
                MieGruneisenShockEOS(7850.0, c0, 1.49, 2.17)
                .evaluate(jnp.asarray(0.9, dtype=jnp.float64), 0.0)
                .pressure
            )
        )
    )(jnp.asarray(4569.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(g_c0)) and float(g_c0) > 0.0

    # Barker-Gray low-branch deep creep: finite Hadamard margin with zero 0 * inf NaNs.
    bg_plan = MuIMPMConstitutivePlan(1.0e5, 2.0e5, regularization="barker-gray-2017")
    bg_params = MuIParameters(
        0.38,
        0.64,
        0.28,
        1.0e-3,
        2500.0,
        barker_alpha=1.9,
        barker_mu_infinity=0.05,
    )
    # Very tiny shear under positive confining pressure activates deep low-I creep branch.
    f_creep = jnp.diag(
        jnp.exp(jnp.asarray([-0.01 + 1.0e-4, -0.01 - 1.0e-4, -0.01], dtype=jnp.float64))
    )
    r_bg = bg_plan.evaluate(
        f_creep, bg_plan.initialize_state((), jnp.float64), 1500.0, bg_params, 0.0, 0.01
    )
    assert bool(r_bg.successful)
    assert bool(jnp.isfinite(r_bg.diagnostics["hadamard_margin"]))
    assert bool(jnp.isfinite(r_bg.diagnostics["relaxation_time"]))
