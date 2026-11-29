#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization.particle import (
    AlphaShapeMembraneConfinementPlan,
    AntiRatchetingTangentialLaw,
    AuxiliaryContactWildcardState,
    AzmirDryingPlan,
    BSHPViscoelasticNormalLaw,
    CoarseGrainingKernelKind,
    ContactWildcardManager,
    CoreShellMeltingContactLaw,
    detect_meniscus_fusion,
    duriez_wan_capillary_stress,
    EEPANormalLaw,
    EPSDRollingResistanceLaw,
    FamilyTransitionRule,
    flip_periodic_cell,
    FutureDriftRegulator,
    HGridOptimizer,
    HierarchicalRadiusParticleNeighborhoodPlan,
    ImplicitLogGapLubricationPlan,
    IrvingKirkwoodCoarseGrainingPlan,
    JKRThorntonNingNormalLaw,
    kruyt_voigt_tangent_stiffness,
    LudingNormalLaw,
    optimize_hgrid_levels,
    ParallelDamageableBondContactLaw,
    ParhamiMcMeekingSinteringLaw,
    ParticleBox,
    ParticleFamilyPlan,
    Peri3dStressControllerPlan,
    PredictiveVerletHorizonPlan,
    QuantizedVoxelCoordinatePlan,
    SolidifyingBridgePlan,
    split_ruptured_bridge_volume,
    StaticDynamicFrictionLaw,
    YoungLaplaceSuctionCapillaryPlan,
)
from phydrax.equations import (
    added_mass_force,
    ContinuousParticleStreamPlan,
    hertz_critical_timestep,
    holzer_sommerfeld_drag_coefficient,
    HolzerSommerfeldDragPlan,
    magnus_lift_force,
    rotational_drag_torque,
    saffman_lift_force,
    step_crank_nicolson_interphase,
)


pytestmark = pytest.mark.strict_jax

_PAIR_KEY_WIDTH = 5
_PAIR_TAG = 1


# ---------------------------------------------------------------------------
# 1. Powder, Hysteretic-Adhesive, Friction, Rolling, Bonded & Thermal Laws
# ---------------------------------------------------------------------------


def test_eepa_normal_law_hysteresis_and_pull_off() -> None:
    law = EEPANormalLaw(
        1.0e4, 2.5e4, 8.0e3, exponent=1.5, adhesion_exponent=1.5, f_0=-0.5
    )
    state = law.initialize_state((1,))
    dt = jnp.asarray(1.0e-4, dtype=jnp.float64)

    # Virgin loading up to delta_max = 0.01
    d_max = 0.01
    for d in np.linspace(0.002, d_max, 5):
        ev = law.evaluate(jnp.asarray([d]), jnp.asarray([0.0]), state, dt)
        assert bool(ev.successful)
        state = ev.next_state
    expected_peak = law.f_0 + law.k_1 * (d_max**1.5)
    assert np.isclose(float(ev.normal_force[0]), expected_peak, rtol=1.0e-12)
    expected_dp = d_max * ((1.0 - law.k_1 / law.k_2) ** (1.0 / 1.5))
    assert np.isclose(float(state.delta_p[0]), expected_dp, rtol=1.0e-12)
    expected_fmin = law.f_0 - law.k_adh * ((d_max - expected_dp) ** 1.5)
    assert np.isclose(float(ev.minimum_force[0]), expected_fmin, rtol=1.0e-12)

    # Unload down through plastic overlap into tensile adhesive branch and back to 0.
    min_observed = float("inf")
    for d in np.linspace(d_max, 1.0e-5, 200):
        ev = law.evaluate(jnp.asarray([d]), jnp.asarray([0.0]), state, dt)
        state = ev.next_state
        min_observed = min(min_observed, float(ev.normal_force[0]))
    assert min_observed < law.f_0
    assert np.isclose(min_observed, expected_fmin, rtol=2.0e-2)
    assert float(state.cumulative_dissipated_energy[0]) > 0.0


def test_luding_normal_law_stiffness_interpolation_and_cycle_dissipation() -> None:
    law = LudingNormalLaw(1.0e3, 4.0e3, 6.0e2, 0.02)
    state = law.initialize_state((1,))
    dt = jnp.asarray(1.0e-4, dtype=jnp.float64)

    # Load to half of delta_max_star => k_2 = 1000 + 0.5 * 3000 = 2500.
    d_peak = 0.01
    n_steps = 400
    for d in np.linspace(0.0, d_peak, n_steps + 1)[1:]:
        ev = law.evaluate(jnp.asarray([d]), jnp.asarray([0.0]), state, dt)
        state = ev.next_state
    assert bool(ev.successful)
    assert np.isclose(float(ev.effective_unloading_stiffness[0]), 2500.0, rtol=1.0e-12)
    analytical_cycle = float(ev.cycle_analytical_dissipation[0])

    # Unload smoothly back to 0 and check cumulative hysteresis loss matches exact loop area.
    for d in np.linspace(d_peak, 0.0, n_steps + 1)[1:]:
        ev = law.evaluate(jnp.asarray([d]), jnp.asarray([0.0]), state, dt)
        state = ev.next_state
    assert np.isclose(
        float(state.cumulative_dissipated_energy[0]), analytical_cycle, rtol=1.0e-2
    )

    # Exceeding delta_max_star saturates k_2 at k_2_max.
    ev_sat = law.evaluate(jnp.asarray([0.03]), jnp.asarray([0.0]), state, dt)
    assert np.isclose(
        float(ev_sat.effective_unloading_stiffness[0]), 4000.0, rtol=1.0e-12
    )


def test_jkr_thornton_ning_exact_pull_off_snap_off_and_hysteresis() -> None:
    e_star = 1.0e7
    gamma = 0.25
    r_star = 1.0e-3
    law = JKRThorntonNingNormalLaw(e_star, gamma)
    state = law.initialize_state((1,))

    delta_f = float(law.snap_off_overlap(r_star))
    f_pull = float(law.pull_off_force(r_star))
    expected_delta_f = -0.75 * ((math.pi**2 * gamma**2 * r_star) / (e_star**2)) ** (
        1.0 / 3.0
    )
    expected_f_pull = -1.5 * math.pi * gamma * r_star
    assert np.isclose(delta_f, expected_delta_f, rtol=1.0e-13)
    assert np.isclose(f_pull, expected_f_pull, rtol=1.0e-13)
    assert delta_f < 0.0

    # 1. On approach with delta < 0, no adhesion engages yet.
    ev_app = law.evaluate(jnp.asarray([0.5 * delta_f]), jnp.asarray([r_star]), state)
    assert not bool(ev_app.active[0])
    assert float(ev_app.normal_force[0]) == 0.0

    # 2. First touch at delta == 0 jumps into contact with exact F(0) = -(4/3) pi gamma R*.
    ev_touch = law.evaluate(jnp.asarray([0.0]), jnp.asarray([r_star]), ev_app.next_state)
    assert bool(ev_touch.successful)
    assert bool(ev_touch.jumped_in[0])
    assert np.isclose(
        float(ev_touch.normal_force[0]),
        -(4.0 / 3.0) * math.pi * gamma * r_star,
        rtol=1.0e-10,
    )

    # 3. Unload through tension down to delta_f: passes through exact F_pull = -1.5 pi gamma R*.
    a_pull = ((9.0 * math.pi * gamma * r_star**2) / (8.0 * e_star)) ** (1.0 / 3.0)
    delta_pull = -(1.0 / 3.0) * (a_pull**2 / r_star)
    ev_pull = law.evaluate(
        jnp.asarray([delta_pull]), jnp.asarray([r_star]), ev_touch.next_state
    )
    assert bool(ev_pull.active[0])
    assert np.isclose(float(ev_pull.normal_force[0]), expected_f_pull, rtol=1.0e-10)
    # Verify exact implicit JKR relation delta = a^2 / R* - sqrt(2 pi gamma a / E*).
    a_val = float(ev_pull.contact_radius[0])
    assert np.isclose(
        a_val**2 / r_star - math.sqrt(2.0 * math.pi * gamma * a_val / e_star),
        delta_pull,
        atol=1.0e-14,
    )

    # 4. At snap-off boundary delta_f (still adhered) -> then below delta_f snaps off!
    ev_edge = law.evaluate(
        jnp.asarray([delta_f * 0.9999]), jnp.asarray([r_star]), ev_pull.next_state
    )
    assert bool(ev_edge.active[0])
    ev_snap = law.evaluate(
        jnp.asarray([delta_f * 1.01]), jnp.asarray([r_star]), ev_edge.next_state
    )
    assert bool(ev_snap.snapped_off[0])
    assert not bool(ev_snap.active[0])
    assert float(ev_snap.normal_force[0]) == 0.0

    # 5. Total Thornton–Ning hysteresis work matches 7.0908 * (gamma^5 R*^4 / E*^2)^(1/3).
    expected_ws = 7.09083 * ((gamma**5 * r_star**4) / (e_star**2)) ** (1.0 / 3.0)
    assert np.isclose(
        float(ev_snap.next_state.cumulative_dissipated_energy[0]),
        expected_ws,
        rtol=2.0e-3,
    )

    # 6. Implicit differentiation through LocalRootPlan yields finite gradient dF/ddelta.
    def force_of_delta(d_scalar: jax.Array) -> jax.Array:
        out = law.evaluate(
            jnp.asarray([d_scalar]), jnp.asarray([r_star]), ev_touch.next_state
        )
        return out.normal_force[0]

    stiffness = jax.grad(force_of_delta)(jnp.asarray(1.0e-5))
    assert np.isfinite(float(stiffness)) and float(stiffness) > 0.0


def test_bshp_viscoelastic_hertz_sqrt_delta_and_clamp() -> None:
    e_star = 2.0e6
    a_diss = 5.0e-4
    r_star = 2.0e-3
    law = BSHPViscoelasticNormalLaw(e_star, a_diss)

    # Approach: verify exact formula and sqrt(delta) viscous dissipation scaling.
    deltas = jnp.asarray([1.0e-5, 4.0e-5], dtype=jnp.float64)
    v_app = jnp.asarray([0.1, 0.1], dtype=jnp.float64)
    ev = law.evaluate(deltas, v_app, jnp.full_like(deltas, r_star))
    assert bool(ev.successful)
    expected = (
        (4.0 / 3.0)
        * e_star
        * np.sqrt(r_star)
        * (np.asarray(deltas) ** 1.5 + 1.5 * a_diss * np.sqrt(np.asarray(deltas)) * 0.1)
    )
    assert np.allclose(ev.normal_force, expected, rtol=1.0e-13)
    # 4x larger overlap => 2x larger sqrt(delta) dissipation power at equal velocity.
    assert np.isclose(
        float(ev.dissipation_power[1] / ev.dissipation_power[0]), 2.0, rtol=1.0e-12
    )

    # Fast rebound triggers non-negative clamp while keeping P_diss >= 0.
    ev_reb = law.evaluate(
        jnp.asarray([1.0e-5]), jnp.asarray([-50.0]), jnp.asarray([r_star])
    )
    assert float(ev_reb.normal_force[0]) == 0.0
    assert float(ev_reb.dissipation_power[0]) > 0.0


def test_static_dynamic_friction_stick_slip_drop() -> None:
    law = StaticDynamicFrictionLaw(1.0e4, static_friction=0.6, dynamic_friction=0.4)
    state = law.initialize_state(1, 3)
    f_n = jnp.asarray([100.0], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    # Ramp tangential displacement: at F_t = 50 N (between mu_d*Fn=40 and mu_s*Fn=60), still sticking!
    ev1 = law.evaluate(jnp.asarray([[5.0, 0.0, 0.0]]), f_n, state, dt)
    assert bool(ev1.sticking[0]) and not bool(ev1.slipping[0])
    assert np.isclose(float(jnp.linalg.norm(ev1.tangential_force[0])), 50.0, rtol=1.0e-12)

    # Push past mu_s * Fn = 60 N => slips and drops cleanly to mu_d * Fn = 40 N!
    ev2 = law.evaluate(jnp.asarray([[2.0, 0.0, 0.0]]), f_n, ev1.next_state, dt)
    assert bool(ev2.slipping[0]) and not bool(ev2.sticking[0])
    assert np.isclose(float(jnp.linalg.norm(ev2.tangential_force[0])), 40.0, rtol=1.0e-12)
    assert float(ev2.step_dissipated_energy[0]) > 0.0

    # Reverse velocity gently so trial drops below mu_d * Fn => cleanly re-sticks!
    ev3 = law.evaluate(jnp.asarray([[-1.0, 0.0, 0.0]]), f_n, ev2.next_state, dt)
    assert bool(ev3.sticking[0]) and not bool(ev3.slipping[0])
    assert np.isclose(float(jnp.linalg.norm(ev3.tangential_force[0])), 30.0, rtol=1.0e-12)


def test_anti_ratcheting_tangential_law_energy_bound() -> None:
    law = AntiRatchetingTangentialLaw(5.0e3, friction=0.5, unloading_scaling=1.0)
    state = law.initialize_state(1, 3)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    # Load tangentially under F_n = 100 N, then cycle F_n down to 40 N and back up with small v_t.
    total_work_in = 0.0
    for step in range(40):
        fn = 70.0 + 30.0 * math.cos(2.0 * math.pi * step / 10.0)
        vt = 0.2 * math.sin(2.0 * math.pi * step / 10.0)
        ev = law.evaluate(
            jnp.asarray([[vt, 0.0, 0.0]]),
            jnp.asarray([fn]),
            state,
            dt,
        )
        assert bool(ev.successful)
        # Mechanical work input by external agent pushing at vt against restoring force F_t.
        total_work_in += float(-ev.tangential_force[0, 0] * vt * dt)
        state = ev.next_state

    # Check unloading triggers ratchet_scale < 1 and no artificial energy creation occurs.
    assert (
        float(ev.elastic_energy[0]) + float(state.cumulative_dissipated_energy[0]) >= 0.0
    )
    assert float(state.cumulative_dissipated_energy[0]) > 0.0
    # Unloading step explicitly rescales tangential spring.
    ev_hi = law.evaluate(
        jnp.asarray([[1.0, 0.0, 0.0]]),
        jnp.asarray([100.0]),
        law.initialize_state(1, 3),
        dt,
    )
    ev_lo = law.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]]), jnp.asarray([50.0]), ev_hi.next_state, dt
    )
    assert np.isclose(float(ev_lo.ratchet_scale[0]), 0.5, rtol=1.0e-12)
    assert np.isclose(
        float(jnp.linalg.norm(ev_lo.tangential_force[0])),
        0.5 * float(jnp.linalg.norm(ev_hi.tangential_force[0])),
        rtol=1.0e-12,
    )


def test_epsd_rolling_resistance_and_schwartz_activation_delay() -> None:
    kt = 1.0e4
    mu_r = 0.2
    eta_r = 1.0e-3
    delay = 3.0e-3
    law = EPSDRollingResistanceLaw(
        kt, mu_r, viscous_damping=eta_r, activation_delay=delay
    )
    state = law.initialize_state(1, 3)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    r_star = jnp.asarray([0.01], dtype=jnp.float64)
    f_n = jnp.asarray([50.0], dtype=jnp.float64)
    omega = jnp.asarray([[0.0, 0.0, 2.0]], dtype=jnp.float64)

    # First two steps: contact_age = 1e-3, 2e-3 < delay => zero rolling torque!
    for _ in range(2):
        ev = law.evaluate(omega, f_n, r_star, state, dt)
        assert not bool(ev.rolling_activated[0])
        assert float(jnp.linalg.norm(ev.rolling_torque[0])) == 0.0
        state = ev.next_state

    # Third step: contact_age == 3e-3 >= delay => activates with k_r = k_t * R*^2!
    ev3 = law.evaluate(omega, f_n, r_star, state, dt)
    assert bool(ev3.rolling_activated[0])
    assert np.isclose(float(ev3.rolling_stiffness[0]), kt * (0.01**2), rtol=1.0e-12)
    assert np.isclose(float(ev3.torque_limit[0]), mu_r * 0.01 * 50.0, rtol=1.0e-12)
    assert float(jnp.linalg.norm(ev3.rolling_torque[0])) > 0.0

    # Large rolling velocity saturates cleanly at M_r_max = mu_r * R* * F_n.
    ev_yield = law.evaluate(
        jnp.asarray([[0.0, 0.0, 1.0e4]]), f_n, r_star, ev3.next_state, dt
    )
    assert bool(ev_yield.yielded[0])
    assert np.isclose(
        float(jnp.linalg.norm(ev_yield.rolling_torque[0])),
        mu_r * 0.01 * 50.0,
        rtol=1.0e-12,
    )


def test_parallel_damageable_bond_brittle_and_softening() -> None:
    # Brittle bond + linear unilateral contact.
    brittle = ParallelDamageableBondContactLaw(
        bond_normal_stiffness=1.0e5,
        bond_shear_stiffness=5.0e4,
        tensile_strength=1.0e6,
        shear_strength=1.0e6,
        bond_radius=0.01,
        contact_stiffness=2.0e5,
        bond_bending_stiffness=1.0e2,
        bond_twisting_stiffness=1.0e2,
        contact_kind="linear",
        softening_rate=0.0,
    )
    state = brittle.initialize_state((1,))
    zero_v = jnp.zeros((1, 3), dtype=jnp.float64)
    # Small tension below yield => intact bond pulls negatively.
    ev_intact = brittle.evaluate(
        jnp.asarray([0.0]), jnp.asarray([1.0e-4]), zero_v, zero_v, zero_v, state
    )
    assert float(ev_intact.damage[0]) == 0.0
    assert float(ev_intact.bond_normal_force[0]) < 0.0

    # Huge tension breaks bond (D == 1), but compressive overlap still produces unilateral contact!
    ev_break = brittle.evaluate(
        jnp.asarray([0.0]),
        jnp.asarray([0.1]),
        zero_v,
        zero_v,
        zero_v,
        ev_intact.next_state,
    )
    assert bool(ev_break.bond_broken[0])
    assert np.isclose(float(ev_break.damage[0]), 1.0)
    assert float(ev_break.bond_normal_force[0]) == 0.0

    ev_comp = brittle.evaluate(
        jnp.asarray([0.002]),
        jnp.asarray([-0.002]),
        zero_v,
        zero_v,
        zero_v,
        ev_break.next_state,
    )
    assert np.isclose(float(ev_comp.total_normal_force[0]), 2.0e5 * 0.002, rtol=1.0e-12)

    # Softening bond degrades smoothly (0 < D < 1) and monotonically.
    soft = ParallelDamageableBondContactLaw(
        1.0e5, 5.0e4, 1.0e6, 1.0e6, 0.01, 2.0e5, contact_kind="hertz", softening_rate=0.5
    )
    ev_s1 = soft.evaluate(
        jnp.asarray([1.0e-4]),
        jnp.asarray([4.0e-3]),
        zero_v,
        zero_v,
        zero_v,
        soft.initialize_state((1,)),
        effective_radius=jnp.asarray([0.01]),
    )
    assert 0.0 < float(ev_s1.damage[0]) < 1.0


def test_parhami_mcmeeking_sintering_and_core_shell_melting() -> None:
    sint = ParhamiMcMeekingSinteringLaw(
        surface_energy=1.5,
        atomic_volume=1.2e-29,
        pre_exponential_gb_diffusivity=1.0e-14,
        activation_energy=1.5e5,
    )
    r_star = jnp.asarray([5.0e-5, 5.0e-5], dtype=jnp.float64)
    state = sint.initialize_state(r_star, initial_neck_ratio=0.05)
    temps = jnp.asarray([900.0, 1300.0], dtype=jnp.float64)
    ev = sint.evaluate(r_star, jnp.asarray([0.0, 0.0]), temps, state, jnp.asarray(1.0))
    assert bool(ev.successful)
    # Exact compression-positive capillary term -(9/8) pi gamma_s R* when v_n = 0 (attractive!).
    assert np.allclose(
        ev.sintering_force, -(9.0 / 8.0) * math.pi * 1.5 * 5.0e-5, rtol=1.0e-12
    )
    # Positive approach velocity produces dissipative compressive viscous resistance,
    # vanishing at the exact free-sintering shrinkage rate v_eq = 9 gamma_s R* Delta_b / a^4.
    v_eq = (9.0 * 1.5 * 5.0e-5 * ev.diffusion_parameter) / (state.neck_radius**4)
    ev_eq = sint.evaluate(r_star, v_eq, temps, state, jnp.asarray(1.0, dtype=jnp.float64))
    assert np.allclose(ev_eq.sintering_force, 0.0, atol=1.0e-15)
    # Higher temperature yields exponentially higher diffusivity and faster neck growth.
    assert float(ev.diffusion_parameter[1]) > 10.0 * float(ev.diffusion_parameter[0])
    assert float(ev.next_state.neck_radius[1]) > float(ev.next_state.neck_radius[0])
    # Exact Coble a^6 growth relation.
    a0 = float(state.neck_radius[1])
    a1 = float(ev.next_state.neck_radius[1])
    expected_a1 = (
        a0**6 + 108.0 * float(ev.diffusion_parameter[1]) * 1.5 * (5.0e-5**2)
    ) ** (1.0 / 6.0)
    assert np.isclose(a1, expected_a1, rtol=1.0e-12)

    # Core-shell melting transitions smoothly from pure Hertz core to pure molten bridge.
    melt = CoreShellMeltingContactLaw(
        solidus_temperature=1000.0,
        liquidus_temperature=1100.0,
        core_young_modulus=1.0e9,
        melt_surface_tension=1.2,
        melt_viscosity=5.0e-3,
    )
    r = jnp.asarray([1.0e-3, 1.0e-3, 1.0e-3], dtype=jnp.float64)
    dist = jnp.asarray([1.99e-3, 1.99e-3, 1.99e-3], dtype=jnp.float64)
    t = jnp.asarray([900.0, 1050.0, 1200.0], dtype=jnp.float64)
    ev_m = melt.evaluate(dist, jnp.zeros((3,)), r, r, t, t)
    assert bool(ev_m.successful)
    assert float(ev_m.melt_fraction[0]) == 0.0
    assert np.isclose(float(ev_m.melt_fraction[1]), 0.5, rtol=1.0e-12)
    assert float(ev_m.melt_fraction[2]) == 1.0
    assert (
        float(ev_m.core_elastic_force[0]) > 0.0 and float(ev_m.capillary_force[0]) == 0.0
    )
    assert (
        float(ev_m.core_elastic_force[2]) == 0.0 and float(ev_m.capillary_force[2]) < 0.0
    )


# ---------------------------------------------------------------------------
# 2. Implicit Log-Gap Lubrication, Bridge Split, Solidification, Drying & Suction
# ---------------------------------------------------------------------------


def test_implicit_log_gap_lubrication_unconditional_positivity_and_tangential() -> None:
    plan = ImplicitLogGapLubricationPlan(dynamic_viscosity=1.0e-2, theta=1.0)
    a = 1.0e-3
    # Extreme near-contact u = 1e-12 * a with huge squeezing velocity & external load!
    u0 = jnp.asarray([1.0e-12 * a, 1.0e-3 * a], dtype=jnp.float64)
    v_n = jnp.asarray([-100.0, -0.5], dtype=jnp.float64)
    v_t = jnp.asarray([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=jnp.float64)
    omega_r = jnp.asarray([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=jnp.float64)
    r_star = jnp.asarray([a, a], dtype=jnp.float64)
    m_star = jnp.asarray([1.0e-5, 1.0e-5], dtype=jnp.float64)
    f_ext = jnp.asarray([-10.0, -0.1], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    ev = plan.evaluate_step(u0, v_n, v_t, omega_r, r_star, m_star, f_ext, dt)
    assert bool(ev.successful)
    # Gap remains strictly positive even at u0 = 1e-12 * a!
    assert bool(jnp.all(ev.next_gap > 0.0))
    # Exact momentum-log-gap impulse balance.
    c_lub = 6.0 * math.pi * plan.dynamic_viscosity * (a**2)
    d_prev = jnp.log(u0 / a)
    lhs = m_star * (ev.next_normal_velocity - v_n)
    rhs = dt * f_ext - c_lub * (ev.next_log_gap - d_prev)
    assert np.allclose(lhs, rhs, rtol=1.0e-11, atol=1.0e-14)
    # Smaller gap gives strictly stronger tangential & rolling lubrication resistance.
    assert float(ev.tangential_resistance[0]) > float(ev.tangential_resistance[1]) > 0.0
    assert float(ev.rolling_resistance[0]) > float(ev.rolling_resistance[1]) > 0.0
    assert float(ev.tangential_lubrication_force[0, 0]) < 0.0
    assert float(ev.rolling_lubrication_torque[0, 2]) < 0.0


def test_polydisperse_split_solidification_drying_and_duriez_wan_stress() -> None:
    # 1. Polydisperse radius-weighted bridge split conserves total volume to machine precision.
    vb = jnp.asarray([1.2e-10, 3.5e-10], dtype=jnp.float64)
    ri = jnp.asarray([2.0e-3, 1.0e-3], dtype=jnp.float64)
    rj = jnp.asarray([1.0e-3, 3.0e-3], dtype=jnp.float64)
    split = split_ruptured_bridge_volume(vb, ri, rj, radius_exponent=2.0)
    assert bool(split.successful)
    assert np.allclose(split.left_volume + split.right_volume, vb, rtol=0.0, atol=1.0e-24)
    assert np.isclose(float(split.left_fraction[0]), 4.0 / 5.0, rtol=1.0e-13)
    assert np.isclose(float(split.left_fraction[1]), 1.0 / 10.0, rtol=1.0e-13)

    # 2. Solidifying bridge converts dissolved solute into solid neck bond conserving solute mass.
    solid_plan = SolidifyingBridgePlan(
        saturation_concentration=300.0,
        solid_density=2160.0,
        crystallization_rate=5.0,
        solid_young_modulus=2.0e10,
        solid_tensile_strength=1.0e7,
    )
    s_state = solid_plan.initialize_state(jnp.asarray([1.0e-9]), jnp.asarray([250.0]))
    ev_s1 = solid_plan.step(
        s_state, jnp.asarray([5.0e-10]), jnp.asarray([1.0e-5]), jnp.asarray(1.0)
    )
    assert bool(ev_s1.successful)
    assert float(ev_s1.precipitated_mass[0]) > 0.0
    assert float(ev_s1.bond_stiffness[0]) > 0.0
    ev_s2 = solid_plan.step(
        ev_s1.next_state, jnp.asarray([6.0e-10]), jnp.asarray([1.0e-5]), jnp.asarray(1.0)
    )
    assert bool(ev_s2.successful)
    assert bool(ev_s2.next_state.bond_converted[0])
    assert np.isclose(
        float(ev_s2.next_state.solidification_fraction[0]), 1.0, atol=1.0e-12
    )

    # 3. Azmir drying decreases bridge volume when RH < 1 and stops at RH = 1.
    drying = AzmirDryingPlan()
    ev_dry = drying.step(
        jnp.asarray([1.0e-9, 1.0e-9]),
        jnp.asarray([1.0e-6, 1.0e-6]),
        jnp.asarray([2.0e-3, 2.0e-3]),
        jnp.asarray([2.0, 2.0]),
        jnp.asarray([320.0, 320.0]),
        jnp.asarray([320.0, 320.0]),
        jnp.asarray([0.2, 1.0]),
        jnp.asarray(0.5),
    )
    assert bool(ev_dry.successful)
    assert float(ev_dry.evaporated_volume[0]) > 0.0
    assert float(ev_dry.next_bridge_volume[0]) < 1.0e-9
    assert float(ev_dry.evaporated_volume[1]) == 0.0
    assert float(ev_dry.latent_heat_rate[0]) > 0.0

    # 4. Suction-controlled Young–Laplace capillarity + meniscus fusion + Duriez–Wan stress.
    yl = YoungLaplaceSuctionCapillaryPlan(surface_tension=0.072, contact_angle=0.0)
    p_c = jnp.asarray([500.0, 2000.0], dtype=jnp.float64)
    ev_yl = yl.evaluate(p_c, jnp.asarray([0.0, 0.0]), jnp.asarray([1.0e-3, 1.0e-3]))
    assert bool(ev_yl.successful)
    assert bool(jnp.all(ev_yl.active))
    implied_pc = 0.072 * (1.0 / ev_yl.meridional_radius - 1.0 / ev_yl.neck_radius)
    assert np.allclose(implied_pc, p_c, rtol=1.0e-8)
    assert float(ev_yl.filling_angle[0]) > float(ev_yl.filling_angle[1])

    # Meniscus fusion: two bridges on grain 0 separated by 30 deg with phi = 20 deg => fused!
    fusion = detect_meniscus_fusion(
        jnp.asarray([0, 0, 0]),
        jnp.asarray([1, 2, 3]),
        jnp.asarray(
            [
                [1.0, 0.0, 0.0],
                [math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0],
                [-1.0, 0.0, 0.0],
            ]
        ),
        jnp.asarray([math.radians(20.0), math.radians(20.0), math.radians(20.0)]),
    )
    assert int(fusion.fused_pair_count) == 1
    assert bool(fusion.bridge_fused_mask[0]) and bool(fusion.bridge_fused_mask[1])
    assert not bool(fusion.bridge_fused_mask[2])

    # Duriez–Wan capillary stress exact verification.
    f_cap = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=jnp.float64)
    l_b = jnp.asarray([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=jnp.float64)
    suct = jnp.asarray([1000.0, 500.0], dtype=jnp.float64)
    bvol = jnp.asarray([1.0e-6, 2.0e-6], dtype=jnp.float64)
    vol = 0.1
    dw = duriez_wan_capillary_stress(f_cap, l_b, suct, bvol, vol)
    assert bool(dw.successful)
    expected_sigma = np.diag([0.01 + 2.0e-3, 0.04 + 2.0e-3, 2.0e-3]) / vol
    assert np.allclose(dw.capillary_stress, expected_sigma, rtol=1.0e-13)


# ---------------------------------------------------------------------------
# 3. Crank–Nicolson CFD–DEM, Hydrodynamic Forces, Hertz t_H & Stream Insertion
# ---------------------------------------------------------------------------


def test_crank_nicolson_interphase_stiff_stability_and_conservation() -> None:
    # St = tau_p / dt = 1e-6 => K * dt / m_p = 1e6 (explicit Euler would explode by 1e6!).
    dt = 1.0e-2
    m_p = jnp.asarray([1.0e-4, 2.0e-4, 1.5e-4], dtype=jnp.float64)
    m_f = jnp.asarray([1.0e-2, 1.5e-2], dtype=jnp.float64)
    k_d = (m_p / dt) * 1.0e6
    v_p = jnp.asarray(
        [[5.0, -2.0, 1.0], [-3.0, 4.0, 0.5], [1.0, 1.0, -2.0]], dtype=jnp.float64
    )
    u_f = jnp.asarray([[0.5, 0.2, -0.1], [-0.4, 0.3, 0.6]], dtype=jnp.float64)
    cell_idx = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    t_p = jnp.asarray([400.0, 350.0, 310.0], dtype=jnp.float64)
    t_f = jnp.asarray([300.0, 320.0], dtype=jnp.float64)
    c_p = m_p * 800.0
    c_f = m_f * 1000.0
    h_cond = (c_p / dt) * 1.0e5
    y_p = jnp.asarray([0.8, 0.4, 0.2], dtype=jnp.float64)
    y_f = jnp.asarray([0.1, 0.3], dtype=jnp.float64)
    g_cond = (m_p / dt) * 1.0e4

    res = step_crank_nicolson_interphase(
        v_p,
        u_f,
        m_p,
        m_f,
        k_d,
        cell_idx,
        dt,
        theta=0.5,
        particle_temperature=t_p,
        fluid_temperature=t_f,
        particle_heat_capacity=c_p,
        fluid_cell_heat_capacity=c_f,
        heat_conductance=h_cond,
        particle_species=y_p,
        fluid_species=y_f,
        species_conductance=g_cond,
    )
    assert bool(res.successful)
    # Boundedness at St = 1e-6: slip norm strictly contracts.
    old_slip = jnp.linalg.norm(u_f[cell_idx] - v_p, axis=-1)
    new_slip = jnp.linalg.norm(
        res.fluid_velocity[cell_idx] - res.particle_velocity, axis=-1
    )
    assert bool(jnp.all(new_slip <= old_slip + 1.0e-12))
    # Exact momentum, enthalpy, and species conservation.
    assert float(jnp.linalg.norm(res.momentum_residual)) < 1.0e-12
    assert (
        res.enthalpy_residual is not None and abs(float(res.enthalpy_residual)) < 1.0e-11
    )
    assert res.species_residual is not None and abs(float(res.species_residual)) < 1.0e-13


def test_hydrodynamic_forces_nonspherical_drag_hertz_dt_and_stream_insertion() -> None:
    # Added mass, Saffman lift, Magnus lift, rotational drag.
    f_vm = added_mass_force(
        1000.0, 1.0e-6, jnp.asarray([2.0, 0.0, 0.0]), jnp.asarray([0.5, 0.0, 0.0])
    )
    assert np.allclose(f_vm, [0.5 * 1000.0 * 1.0e-6 * 1.5, 0.0, 0.0], rtol=1.0e-13)

    f_saff = saffman_lift_force(
        1000.0, 1.0e-3, 1.0e-3, jnp.asarray([1.0, 0.0, 0.0]), jnp.asarray([0.0, 0.0, 4.0])
    )
    expected_saff_y = -1.615 * 1000.0 * (1.0e-3**2) * math.sqrt(1.0e-6 / 4.0) * 4.0
    assert np.allclose(f_saff, [0.0, expected_saff_y, 0.0], rtol=1.0e-12)

    # Backspin omega_p = +z in +x flow produces downward -y Magnus lift.
    f_mag = magnus_lift_force(
        1000.0,
        1.0e-3,
        jnp.asarray([2.0, 0.0, 0.0]),
        jnp.asarray([0.0, 0.0, 10.0]),
        jnp.zeros((3,)),
    )
    assert np.allclose(
        f_mag, [0.0, -math.pi * (1.0e-3**3) * 1000.0 * 20.0, 0.0], rtol=1.0e-12
    )

    t_rot = rotational_drag_torque(
        1.0e-3, 2.0e-3, jnp.asarray([0.0, 0.0, 5.0]), jnp.asarray([0.0, 0.0, 4.0])
    )
    assert np.allclose(
        t_rot, [0.0, 0.0, -8.0 * math.pi * 1.0e-3 * (2.0e-3**3) * 3.0], rtol=1.0e-12
    )

    # Hölzer–Sommerfeld: sphere limit and nonspherical drag increase.
    cd_sphere = float(holzer_sommerfeld_drag_coefficient(10.0, 1.0))
    assert np.isclose(cd_sphere, 24.0 / 10.0 + 3.0 / math.sqrt(10.0) + 0.42, rtol=1.0e-12)
    cd_plate = float(
        holzer_sommerfeld_drag_coefficient(
            10.0, 0.6, crosswise_sphericity=0.5, lengthwise_sphericity=0.8
        )
    )
    assert cd_plate > cd_sphere
    hs_plan = HolzerSommerfeldDragPlan(0.7, crosswise_sphericity=0.6)
    hs_eval = hs_plan.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), 1.0e-3, 1.2, 1.8e-5
    )
    assert bool(hs_eval.successful)
    assert float(jnp.linalg.norm(hs_eval.particle_drag_force[0])) == 0.0
    assert float(hs_eval.particle_drag_force[1, 0]) > 0.0

    # Hertz t_H diagnostic.
    diag = hertz_critical_timestep(1.0e-4, 5.0e-4, 1.0e9, 2.0, safety_factor=0.2)
    assert bool(diag.successful)
    expected_th = 2.87 * ((1.0e-8 / (5.0e-4 * 1.0e18 * 2.0)) ** 0.2)
    assert np.isclose(float(diag.impact_duration), expected_th, rtol=1.0e-13)
    assert np.isclose(float(diag.critical_timestep), 0.2 * expected_th, rtol=1.0e-13)

    # Continuous PDF stream insertion exact mass-flow conservation.
    stream = ContinuousParticleStreamPlan(
        particle_capacity=256,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        inlet_tangent_basis=np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        ),
        inlet_extents=np.asarray([0.1, 0.1], dtype=np.float64),
        mean_velocity=np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
        velocity_std=np.asarray([0.05, 0.05, 0.05], dtype=np.float64),
        radius_distribution="uniform",
        radius_min=0.002,
        radius_max=0.004,
    )
    s_state = stream.initialize_state()
    key = jax.random.key(42)
    dt = 0.02
    for _ in range(10):
        key, sub = jax.random.split(key)
        step_res = stream.step(s_state, sub, dt)
        assert bool(step_res.successful)
        s_state = step_res.next_state
    total_accounted = float(s_state.total_inserted_mass + s_state.mass_deficit)
    assert np.isclose(total_accounted, 0.05 * 10 * dt, rtol=1.0e-13)
    assert int(s_state.total_inserted_count) > 0

    # Verify lognormal and discrete PDF modes + fail-closed pool exhaustion.
    discrete_stream = ContinuousParticleStreamPlan(
        particle_capacity=4,
        target_mass_flow_rate=10.0,
        particle_density=2500.0,
        inlet_origin=np.asarray([0.0, 0.0], dtype=np.float64),
        inlet_tangent_basis=np.asarray([[1.0, 0.0]], dtype=np.float64),
        inlet_extents=np.asarray([0.1], dtype=np.float64),
        mean_velocity=np.asarray([0.0, -1.0], dtype=np.float64),
        radius_distribution="discrete",
        discrete_radii=np.asarray([0.002, 0.004], dtype=np.float64),
        discrete_probabilities=np.asarray([0.3, 0.7], dtype=np.float64),
    )
    d_state = discrete_stream.initialize_state()
    d_step = discrete_stream.step(d_state, jax.random.key(99), 1.0)
    assert bool(d_step.pool_exhausted)
    assert not bool(d_step.successful)


# ---------------------------------------------------------------------------
# 4. Periodic Cell Flip, Peri3d Stress Controller & Alpha-Shape Membrane
# ---------------------------------------------------------------------------


def _brute_min_image_distance(
    h_col: np.ndarray, xa: np.ndarray, xb: np.ndarray, bound: int = 3
) -> float:
    diff = xa - xb
    # Center near fractional zero first, then exhaustively search integer lattice shifts.
    frac = np.linalg.solve(h_col, diff)
    base = np.round(frac)
    grid = np.arange(-bound, bound + 1, dtype=np.float64)
    if h_col.shape[0] == 2:
        n0, n1 = np.meshgrid(grid, grid, indexing="ij")
        shifts = np.stack((n0.ravel(), n1.ravel()), axis=-1) + base[None, :]
    else:
        n0, n1, n2 = np.meshgrid(grid, grid, grid, indexing="ij")
        shifts = np.stack((n0.ravel(), n1.ravel(), n2.ravel()), axis=-1) + base[None, :]
    cands = diff[None, :] - shifts @ h_col.T
    return float(np.min(np.linalg.norm(cands, axis=-1)))


def test_flip_periodic_cell_unimodular_and_distance_invariant() -> None:
    gamma = 10.3
    h_sheared = np.asarray(
        [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    rng = np.random.default_rng(7)
    frac = rng.uniform(0.0, 1.0, size=(8, 3))
    pos = frac @ h_sheared.T

    res = flip_periodic_cell(h_sheared, pos)
    assert bool(res.successful)
    assert bool(res.flipped)
    assert int(res.determinant) == 1
    assert np.allclose(
        res.cell_matrix, h_sheared @ np.asarray(res.unimodular_matrix), atol=1.0e-12
    )
    # Condition number collapses from >100 down to <2!
    cond_before = float(np.linalg.cond(h_sheared))
    cond_after = float(np.linalg.cond(np.asarray(res.cell_matrix)))
    assert cond_before > 100.0 and cond_after < 2.0

    # Exact minimum-image pairwise distances are preserved to machine precision.
    # The unflipped cell needs bound >= ceil(gamma) + 2 to reach the true shortest image!
    h_new = np.asarray(res.cell_matrix)
    pos_new = np.asarray(res.positions)
    for i in range(pos.shape[0]):
        for j in range(i + 1, pos.shape[0]):
            d_old = _brute_min_image_distance(h_sheared, pos[i], pos[j], bound=13)
            d_new = _brute_min_image_distance(h_new, pos_new[i], pos_new[j], bound=2)
            assert np.isclose(d_old, d_new, rtol=1.0e-11, atol=1.0e-12)

    # Extreme simple shear gamma = 120.4 also collapses cleanly with det(T) == 1.
    h_extreme = np.asarray(
        [[1.0, 120.4, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    res_ext = flip_periodic_cell(h_extreme, pos)
    assert bool(res_ext.successful)
    assert int(res_ext.determinant) == 1
    assert float(np.linalg.cond(np.asarray(res_ext.cell_matrix))) < 2.0


def test_peri3d_stress_controller_triaxial_convergence_and_objectivity() -> None:
    # Triaxial PI stress-path test: lateral xx, yy stress-controlled at -100 kPa;
    # axial zz strain-controlled at -0.05/s; shear stresses stress-controlled at 0.
    controller = Peri3dStressControllerPlan(
        stress_mask=np.asarray([True, True, False, True, True, True], dtype=np.bool_),
        target_stress=np.asarray([-1.0e5, -1.0e5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target_strain_rate=np.asarray([0.0, 0.0, -0.05, 0.0, 0.0, 0.0], dtype=np.float64),
        max_strain_rate=1.0,
        kp_gain=1.0e-6,
        ki_gain=2.0e-5,
    )
    h0 = jnp.eye(3, dtype=jnp.float64)
    h = h0
    state = controller.initialize_state()
    lam, mu = 2.0e7, 1.5e7
    dt = 0.01

    for _ in range(250):
        # Co-rotational linear elasticity on periodic cell F = H @ H0^{-1}.
        eps = 0.5 * (h + h.T) - jnp.eye(3, dtype=jnp.float64)
        sigma = lam * jnp.trace(eps) * jnp.eye(3, dtype=jnp.float64) + 2.0 * mu * eps
        ev = controller.step(h, sigma, dt, reference_cell=h0, state=state)
        assert bool(ev.successful)
        h = ev.next_cell_matrix
        state = ev.next_state

    # Lateral stresses converge accurately to -100 kPa while axial compression progresses.
    assert np.isclose(float(ev.objective_stress_voigt[0]), -1.0e5, rtol=1.0e-3)
    assert np.isclose(float(ev.objective_stress_voigt[1]), -1.0e5, rtol=1.0e-3)
    assert float(h[2, 2]) < 0.9

    # Objective frame invariance under rigid rotation Q in SO(3).
    angle = 0.73
    q = jnp.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    sigma_base = jnp.diag(jnp.asarray([-8.0e4, -9.0e4, -1.2e5], dtype=jnp.float64))
    ev_ref = controller.step(h0, sigma_base, dt, reference_cell=h0)
    ev_rot = controller.step(q @ h0, q @ sigma_base @ q.T, dt, reference_cell=h0)
    assert np.allclose(ev_rot.rotation_matrix, q, atol=1.0e-12)
    assert np.allclose(
        ev_rot.strain_rate_objective, ev_ref.strain_rate_objective, atol=1.0e-12
    )
    assert np.allclose(
        ev_rot.strain_rate_lab, q @ ev_ref.strain_rate_lab @ q.T, atol=1.0e-12
    )


@pytest.mark.meshcore
def test_alpha_shape_membrane_confinement_zero_net_force() -> None:
    # 3D cluster: 3x3x3 slightly perturbed lattice (27 grains: 26 surface + 1 interior).
    xs = np.linspace(-1.0, 1.0, 3)
    grid = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1).reshape((-1, 3))
    rng = np.random.default_rng(123)
    points = grid + rng.uniform(-0.04, 0.04, size=grid.shape)
    # Place center grain cleanly at origin.
    points[13] = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)

    membrane = AlphaShapeMembraneConfinementPlan(alpha=2.5, confining_pressure=1.0e5)
    ev = membrane.evaluate(points)
    assert bool(ev.successful)
    assert ev.kept_tetrahedra_count > 0
    assert float(ev.enclosed_volume) > 6.0
    # Divergence theorem: net confining fluid pressure force on any closed surface is zero!
    assert float(jnp.linalg.norm(ev.net_force_residual)) < 1.0e-9
    # Interior grain receives zero membrane force; surface grains pushed inward.
    assert not bool(ev.surface_particle_mask[13])
    assert np.allclose(ev.particle_forces[13], 0.0, atol=1.0e-15)
    surface_idx = np.flatnonzero(np.asarray(ev.surface_particle_mask))
    radial_dot = np.sum(
        np.asarray(ev.particle_forces)[surface_idx] * points[surface_idx], axis=-1
    )
    assert np.all(radial_dot < 0.0)


# ---------------------------------------------------------------------------
# 5. Exact Closed-Form Irving–Kirkwood CG, Weinhart Splitting & Kruyt Tangent
# ---------------------------------------------------------------------------


def _quadrature_segment_integral(
    plan: IrvingKirkwoodCoarseGrainingPlan,
    probe: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    *,
    compact: bool,
) -> float:
    l_vec = end - start
    l2 = float(np.dot(l_vec, l_vec))
    cuts = [0.0, 1.0]
    if compact and l2 > 0.0:
        d0 = start - probe
        bb = 2.0 * float(np.dot(d0, l_vec))
        cc = float(np.dot(d0, d0)) - plan.width * plan.width
        disc = bb * bb - 4.0 * l2 * cc
        if disc > 0.0:
            for sign in (-1.0, 1.0):
                root = (-bb + sign * math.sqrt(disc)) / (2.0 * l2)
                if 0.0 < root < 1.0:
                    cuts.append(root)
        cuts.sort()
    acc = 0.0
    for s_lo, s_hi in zip(cuts[:-1], cuts[1:], strict=True):
        sn = 0.5 * (s_hi - s_lo) * nodes + 0.5 * (s_hi + s_lo)
        wn = 0.5 * (s_hi - s_lo) * weights
        seg = start[None, :] + sn[:, None] * l_vec[None, :]
        vals = np.asarray(plan.kernel_value(jnp.asarray(probe[None, :] - seg)))
        acc += float(np.sum(wn * vals))
    return acc


@pytest.mark.parametrize("kernel", ["gaussian", "polynomial", "lucy"])
@pytest.mark.parametrize("dim", [2, 3])
def test_irving_kirkwood_exact_line_integrals_match_quadrature(
    kernel: CoarseGrainingKernelKind, dim: int
) -> None:
    width = 0.6
    plan = IrvingKirkwoodCoarseGrainingPlan(width, kernel=kernel, ambient_dimension=dim)
    rng = np.random.default_rng(100 + dim)
    probes = jnp.asarray(rng.uniform(-0.8, 0.8, size=(6, dim)), dtype=jnp.float64)
    starts = jnp.asarray(rng.uniform(-0.7, 0.7, size=(5, dim)), dtype=jnp.float64)
    ends = starts + jnp.asarray(rng.uniform(-0.6, 0.6, size=(5, dim)), dtype=jnp.float64)
    # Include a zero-length degenerate branch to verify smooth point fallback.
    ends = ends.at[4].set(starts[4])

    exact = np.asarray(plan.line_integral(probes, starts, ends))
    nodes, weights = np.polynomial.legendre.leggauss(128)
    quad = np.zeros_like(exact)
    p_np, a_np, b_np = np.asarray(probes), np.asarray(starts), np.asarray(ends)
    for p_idx in range(p_np.shape[0]):
        for c_idx in range(a_np.shape[0]):
            quad[p_idx, c_idx] = _quadrature_segment_integral(
                plan,
                p_np[p_idx],
                a_np[c_idx],
                b_np[c_idx],
                nodes,
                weights,
                compact=(kernel != "gaussian"),
            )
    assert np.allclose(exact, quad, rtol=1.0e-11, atol=1.0e-12)


def test_weinhart_boundary_momentum_balance_and_cg_observables() -> None:
    # Two-grain static vertical stack resting on a floor wall at z = 0 under gravity g = -10.
    # Grain 0 at z = 0.5 (mass 2), Grain 1 at z = 1.5 (mass 1).
    # Contact (0, 1): force on 0 from 1 is f_01 = (0, 0, -10).
    # Wall contact on grain 0 at x_w = (0, 0, 0): force on 0 from wall is f_0w = (0, 0, +30).
    # Static balance: F_0 = f_01 + f_0w + m_0 g = -10 + 30 - 20 = 0; F_1 = -f_01 + m_1 g = +10 - 10 = 0!
    plan = IrvingKirkwoodCoarseGrainingPlan(0.8, kernel="gaussian", ambient_dimension=3)
    pos = jnp.asarray([[0.0, 0.0, 0.5], [0.0, 0.0, 1.5]], dtype=jnp.float64)
    vel = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)
    masses = jnp.asarray([2.0, 1.0], dtype=jnp.float64)
    radii = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    g_vec = jnp.asarray([0.0, 0.0, -10.0], dtype=jnp.float64)

    x_il = jnp.asarray([[0.0, 0.0, 0.5]], dtype=jnp.float64)
    x_ir = jnp.asarray([[0.0, 0.0, 1.5]], dtype=jnp.float64)
    f_int = jnp.asarray([[0.0, 0.0, -10.0]], dtype=jnp.float64)
    x_wp = jnp.asarray([[0.0, 0.0, 0.5]], dtype=jnp.float64)
    x_wc = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)
    f_wall = jnp.asarray([[0.0, 0.0, 30.0]], dtype=jnp.float64)

    def stress_at_point(point: jax.Array) -> jax.Array:
        ev = plan.evaluate_boundary_traction_stress(
            point[None, :],
            interior_left_positions=x_il,
            interior_right_positions=x_ir,
            interior_forces=f_int,
            wall_particle_positions=x_wp,
            wall_contact_positions=x_wc,
            wall_forces_on_particles=f_wall,
        )
        return ev.total_contact_stress[0]

    # Check exact continuum momentum balance div(sigma) + t_b(r) + rho(r) g == 0 even right at z = 0!
    test_points = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [0.0, 0.0, 1.0], [0.2, 0.1, 1.4]],
        dtype=jnp.float64,
    )
    weinhart = plan.evaluate_boundary_traction_stress(
        test_points,
        interior_left_positions=x_il,
        interior_right_positions=x_ir,
        interior_forces=f_int,
        wall_particle_positions=x_wp,
        wall_contact_positions=x_wc,
        wall_forces_on_particles=f_wall,
    )
    fields = plan.evaluate_fields(
        test_points,
        pos,
        vel,
        masses,
        radii,
        contact_left_indices=jnp.asarray([0], dtype=jnp.int32),
        contact_right_indices=jnp.asarray([1], dtype=jnp.int32),
        contact_forces=f_int,
        bridge_volumes=jnp.asarray([1.0e-4], dtype=jnp.float64),
    )
    assert bool(weinhart.successful) and bool(fields.successful)
    for idx in range(test_points.shape[0]):
        jac = jax.jacfwd(stress_at_point)(
            test_points[idx]
        )  # jac[i, j, k] = d sigma_ij / d x_k
        div_sigma = jnp.trace(jac, axis1=1, axis2=2)
        balance = (
            div_sigma
            + weinhart.boundary_traction_density[idx]
            + fields.density[idx] * g_vec
        )
        assert float(jnp.linalg.norm(balance)) < 1.0e-11

    # Satake fabric tensor trace == 1.0, liquid bridge density > 0, PSD mean radius == 0.5.
    assert np.allclose(
        jnp.trace(fields.fabric_tensor, axis1=-2, axis2=-1), 1.0, atol=1.0e-12
    )
    assert bool(jnp.all(fields.liquid_bridge_density > 0.0))
    assert np.allclose(fields.psd_mean_radius, 0.5, atol=1.0e-12)
    # Volume-weighted Love–Weber stress sums identically to global contact virial -f_int otimes (x_l - x_r).
    assert fields.per_body_love_weber_stress is not None
    p_vols = (4.0 / 3.0) * math.pi * (radii**3)
    lw_virial = jnp.sum(p_vols[:, None, None] * fields.per_body_love_weber_stress, axis=0)
    global_virial = -jnp.outer(f_int[0], x_il[0] - x_ir[0])
    assert np.allclose(lw_virial, global_virial, atol=1.0e-12)


def test_kruyt_voigt_tangent_symmetry_psd_and_energy_identity() -> None:
    rng = np.random.default_rng(55)
    normals = rng.normal(size=(64, 3))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    lengths = rng.uniform(0.01, 0.02, size=(64,))
    k_n = rng.uniform(1.0e4, 2.0e4, size=(64,))
    k_t = rng.uniform(3.0e3, 8.0e3, size=(64,))
    vol = 0.05

    res = kruyt_voigt_tangent_stiffness(normals, lengths, k_n, k_t, vol)
    assert bool(res.successful)
    c_voigt = np.asarray(res.voigt_matrix)
    assert c_voigt.shape == (6, 6)
    assert np.allclose(c_voigt, c_voigt.T, atol=1.0e-12)
    eigvals = np.linalg.eigvalsh(c_voigt)
    assert float(np.min(eigvals)) >= -1.0e-12

    # Exact quadratic elastic energy identity: e_eng^T C_voigt e_eng == (1/V) sum [k_n u_n^2 + k_t ||u_t||^2].
    eps_sym = np.asarray(
        [[0.01, 0.003, -0.002], [0.003, -0.005, 0.004], [-0.002, 0.004, 0.007]]
    )
    e_eng = np.asarray(
        [
            eps_sym[0, 0],
            eps_sym[1, 1],
            eps_sym[2, 2],
            2.0 * eps_sym[1, 2],
            2.0 * eps_sym[0, 2],
            2.0 * eps_sym[0, 1],
        ]
    )
    quad_voigt = float(e_eng @ c_voigt @ e_eng)
    u = lengths[:, None] * (normals @ eps_sym.T)
    u_n = np.sum(u * normals, axis=-1)
    u_t = u - u_n[:, None] * normals
    direct = float(np.sum(k_n * (u_n**2) + k_t * np.sum(u_t**2, axis=-1)) / vol)
    assert np.isclose(quad_voigt, direct, rtol=1.0e-12)


# ---------------------------------------------------------------------------
# 6. Quantized Coordinates, 256 Families, Wildcards, Verlet Horizon & HGrid
# ---------------------------------------------------------------------------


def test_quantized_voxel_coordinates_large_offset_precision_and_near_edge() -> None:
    plan = QuantizedVoxelCoordinatePlan(
        resolution=1.0e-9, cell_size=1.0e-2, near_edge_epsilon=1.0e-5, ambient_dimension=3
    )
    offset = 1.0e6
    delta_true = np.asarray([2.5e-7, -1.2e-7, 3.3e-7], dtype=np.float64)
    p0 = np.asarray([offset, offset, offset], dtype=np.float64)
    p1 = p0 + delta_true
    positions = np.stack((p0, p1), axis=0)

    # Raw FP32 loses 100% of precision at 1e6 m offset!
    raw_fp32_diff = jnp.asarray(p1, dtype=jnp.float32) - jnp.asarray(
        p0, dtype=jnp.float32
    )
    assert float(jnp.linalg.norm(raw_fp32_diff)) == 0.0

    q = plan.quantize(positions, eval_dtype=jnp.float32)
    assert bool(q.successful)
    dx_quant = plan.pairwise_displacement(
        q.ticks[1:2], q.ticks[0:1], eval_dtype=jnp.float32
    )[0]
    assert np.allclose(dx_quant, delta_true, atol=2.0e-9)

    # Cell-local poscell stays within [0, cell_size) and near_edge flags face-grazing particle.
    assert bool(
        jnp.all((q.cell_local_position >= 0.0) & (q.cell_local_position < plan.cell_size))
    )
    edge_pts = np.asarray(
        [[1.0e-2 - 1.0e-7, 5.0e-3, 5.0e-3], [5.0e-3, 5.0e-3, 5.0e-3]], dtype=np.float64
    )
    bins, near_edge = plan.assign_bins_guarded(edge_pts)
    assert bool(near_edge[0]) and not bool(near_edge[1])
    assert int(bins[0, 0]) == 0 and int(bins[1, 0]) == 0


def test_particle_family_256_bitmask_and_dynamic_transitions() -> None:
    mat = np.ones((256, 256), dtype=np.bool_)
    mat[0, 200] = False
    mat[200, 0] = False
    mat[63, 255] = False
    mat[255, 63] = False
    margins = np.zeros((256,), dtype=np.float64)
    margins[5] = 0.002
    margins[200] = 0.005

    rules = (
        FamilyTransitionRule(0, 5, "force_above", 100.0),
        FamilyTransitionRule(5, 200, "position_above", 1.0, axis=2),
    )
    plan = ParticleFamilyPlan(
        256, interaction_matrix=mat, detection_margins=margins, transition_rules=rules
    )
    assert not bool(plan.can_interact(0, 200))
    assert not bool(plan.can_interact(200, 0))
    assert not bool(plan.can_interact(63, 255))
    assert bool(plan.can_interact(5, 200))
    assert np.isclose(float(plan.pair_detection_margin(5, 200)), 0.007, rtol=1.0e-13)

    step_fn = jax.jit(
        lambda f, fm, pos: plan.apply_transitions(f, force_magnitude=fm, positions=pos)
    )
    fams = jnp.asarray([0, 0, 5], dtype=jnp.int32)
    forces = jnp.asarray([50.0, 150.0, 0.0], dtype=jnp.float64)
    positions = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=jnp.float64
    )
    next_fams, changed = step_fn(fams, forces, positions)
    # Particle 0 stays 0; particle 1 transitions 0 -> 5 -> 200; particle 2 transitions 5 -> 200.
    assert np.array_equal(np.asarray(next_fams), np.asarray([0, 200, 200]))
    assert np.array_equal(np.asarray(changed), np.asarray([False, True, True]))


def test_contact_wildcard_persistence_pinning_and_lost_contact_sentry() -> None:
    cap = 4
    manager = ContactWildcardManager(cap, fail_on_lost_active=True)

    def make_key(i: int, j: int) -> list[int]:
        return [_PAIR_TAG, i, j, 0, 0]

    old_keys = jnp.asarray(
        [make_key(1, 2), make_key(2, 3), make_key(3, 4), [-1] * _PAIR_KEY_WIDTH],
        dtype=jnp.int64,
    )
    old_valid = jnp.asarray([True, True, True, False], dtype=jnp.bool_)
    old_active = jnp.asarray([True, True, False, False], dtype=jnp.bool_)
    old_pinned = jnp.asarray([True, False, False, False], dtype=jnp.bool_)
    wildcards = {
        "bond_age": jnp.asarray([10.0, 20.0, 30.0, 0.0], dtype=jnp.float64),
        "vector": jnp.asarray(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0]], dtype=jnp.float64
        ),
    }
    state = AuxiliaryContactWildcardState(
        contact_wildcards=wildcards,
        owner_wildcards={"tag": jnp.asarray([7, 8, 9], dtype=jnp.int32)},
        pair_keys=old_keys,
        valid=old_valid,
        active=old_active,
        pinned=old_pinned,
    )

    # Candidate rebuild drops pinned (1, 2) and reorders (2, 3) + adds new (4, 5).
    cand_keys = jnp.asarray(
        [
            make_key(4, 5),
            make_key(2, 3),
            [-1] * _PAIR_KEY_WIDTH,
            [-1] * _PAIR_KEY_WIDTH,
        ],
        dtype=jnp.int64,
    )
    cand_valid = jnp.asarray([True, True, False, False], dtype=jnp.bool_)
    rebuilt = manager.rebuild(state, cand_keys, cand_valid)
    assert bool(rebuilt.successful)
    assert int(rebuilt.pinned_retained_count) == 1
    assert int(rebuilt.lost_active_contact_count) == 0
    assert int(rebuilt.lost_pinned_contact_count) == 0
    # Pinned contact (1, 2) was injected into free slot 2 with exact wildcard age 10.0!
    assert np.isclose(float(rebuilt.next_state.contact_wildcards["bond_age"][2]), 10.0)
    assert np.allclose(rebuilt.next_state.contact_wildcards["vector"][2], [1.0, 2.0])
    # Reordered contact (2, 3) moved to slot 1 with exact wildcard age 20.0!
    assert np.isclose(float(rebuilt.next_state.contact_wildcards["bond_age"][1]), 20.0)

    # Now drop unpinned active contact (2, 3) => fail-closed sentry triggers!
    cand_drop = jnp.asarray(
        [
            make_key(4, 5),
            [-1] * _PAIR_KEY_WIDTH,
            [-1] * _PAIR_KEY_WIDTH,
            [-1] * _PAIR_KEY_WIDTH,
        ],
        dtype=jnp.int64,
    )
    cand_drop_valid = jnp.asarray([True, False, False, False], dtype=jnp.bool_)
    lost_res = manager.rebuild(state, cand_drop, cand_drop_valid)
    assert not bool(lost_res.successful)
    assert int(lost_res.lost_active_contact_count) == 1


def test_predictive_verlet_horizon_and_asymmetric_drift_regulator() -> None:
    horizon = PredictiveVerletHorizonPlan(maximum_horizon_steps=500, safety_factor=1.0)
    skin = 0.02
    v_max = 1.0
    a_max = 10.0
    w_max = 5.0
    r_max = 0.1
    dt = 1.0e-3
    ev = horizon.evaluate(skin, v_max, a_max, w_max, r_max, dt)
    assert bool(ev.successful)
    t = float(ev.time_horizon)
    v_eff = v_max + w_max * r_max
    # Exact quadratic equation 0.5 * a_max * t^2 + v_eff * t == 0.5 * skin!
    assert np.isclose(0.5 * a_max * t * t + v_eff * t, 0.5 * skin, rtol=1.0e-12)
    assert int(ev.step_horizon) == math.floor(t / dt)

    # Zero acceleration edge case: t = 0.5 * skin / v_eff.
    ev_zero_a = horizon.evaluate(skin, v_max, 0.0, w_max, r_max, dt)
    assert np.isclose(float(ev_zero_a.time_horizon), 0.5 * skin / v_eff, rtol=1.0e-12)

    # Asymmetric EMA regulator: fast upward reaction, slow downward decay.
    reg = FutureDriftRegulator(
        increase_alpha=0.6,
        decay_alpha=0.05,
        minimum_skin=1.0e-4,
        maximum_skin=1.0,
        target_rebuild_steps=10,
    )
    st0 = reg.initialize_state(1.0)
    st_up = reg.update(st0, 3.0, dt)
    st_dn = reg.update(st0, 0.0, dt)
    assert np.isclose(float(st_up.ema_drift_rate), 1.0 + 0.6 * (3.0 - 1.0), rtol=1.0e-12)
    assert np.isclose(float(st_dn.ema_drift_rate), 1.0 + 0.05 * (0.0 - 1.0), rtol=1.0e-12)
    assert float(st_up.ema_drift_rate - st0.ema_drift_rate) > 10.0 * float(
        st0.ema_drift_rate - st_dn.ema_drift_rate
    )


def test_ogarko_luding_hgrid_optimizer_beats_uniform_grid() -> None:
    # 10:1 bimodal distribution: 1000 small grains (r = 0.1) + 10 large grains (r = 1.0).
    radii = np.concatenate((np.full((1000,), 0.1), np.full((10,), 1.0)))
    res = optimize_hgrid_levels(radii, max_levels=8, min_ratio=1.05, dimension=3)
    assert res.level_count == 2
    assert res.speedup_ratio > 10.0
    assert res.estimated_cost < res.uniform_grid_cost
    assert np.array_equal(np.asarray(res.level_populations), np.asarray([1000, 10]))

    # Class wrapper and direct wiring into HierarchicalRadiusParticleNeighborhoodPlan.
    opt = HGridOptimizer(max_levels=6, min_ratio=1.05, dimension=3)
    small_radii = np.asarray([0.1, 0.1, 0.1, 0.1, 1.0, 1.0], dtype=np.float64)
    small_res = opt.optimize(small_radii)
    box = ParticleBox(
        np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(small_radii.size, dtype=jnp.int64),
        jnp.ones((small_radii.size,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    nb_plan = HierarchicalRadiusParticleNeighborhoodPlan(
        small_radii, small_res.level_edges, 8, 32, box
    )
    prepared = nb_plan.prepare(particles)
    pos = jnp.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.15, 1.0, 1.0],
            [5.0, 5.0, 5.0],
            [5.15, 5.0, 5.0],
            [2.5, 2.5, 2.5],
            [4.0, 2.5, 2.5],
        ],
        dtype=jnp.float64,
    )
    nb_state = prepared.build(pos)
    assert int(nb_state.pair_count) >= 2
    assert not bool(nb_state.cell_overflow) and not bool(nb_state.pair_overflow)

    # Continuous polydisperse lognormal distribution also beats uniform grid.
    rng = np.random.default_rng(99)
    poly = np.exp(rng.normal(loc=0.0, scale=0.8, size=(500,)))
    poly_res = opt.optimize(poly)
    assert poly_res.level_count >= 2
    assert poly_res.speedup_ratio > 2.0


def test_lubrication_goldman_cox_brenner_and_young_laplace_radius_convention() -> None:
    # 1. Exact Goldman-Cox-Brenner (1967) tangential & rotational resistance coefficients
    #    in reduced radius R* without the extraneous 1/6 factor!
    mu = 1.5e-2
    r_star = 1.0e-3
    u0 = 1.0e-2 * r_star
    plan = ImplicitLogGapLubricationPlan(dynamic_viscosity=mu, theta=1.0)
    ev = plan.evaluate_step(
        jnp.asarray([u0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([r_star], dtype=jnp.float64),
        jnp.asarray([1.0e-4], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray(1.0e-6, dtype=jnp.float64),
    )
    assert bool(ev.successful)
    log_inv = math.log(r_star / float(ev.next_gap[0]))
    expected_ct = 6.0 * math.pi * mu * r_star * ((8.0 / 15.0) * log_inv + 0.9588)
    expected_cr = 8.0 * math.pi * mu * (r_star**3) * ((2.0 / 5.0) * log_inv + 0.3817)
    np.testing.assert_allclose(ev.tangential_resistance[0], expected_ct, rtol=1.0e-11)
    np.testing.assert_allclose(ev.rolling_resistance[0], expected_cr, rtol=1.0e-11)

    # 2. Young-Laplace suction model uses equal-sphere radius R = 2 R*:
    #    touching limit at high suction approaches 4*pi*gamma*R*cos(theta) = 8*pi*gamma*R*!
    gamma = 0.072
    r_sphere = 2.0e-3
    r_eff = 0.5 * r_sphere
    yl = YoungLaplaceSuctionCapillaryPlan(surface_tension=gamma, contact_angle=0.0)
    ev_yl = yl.evaluate(
        jnp.asarray([1.0e6], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([r_eff], dtype=jnp.float64),
    )
    assert bool(ev_yl.successful) and bool(ev_yl.active[0])
    # In the small-filling-angle touching limit, F_cap -> 2*pi*gamma*R (toroidal gorge limit)
    # and neck radius r2 = R*sin(phi) - r1*(1-sin(phi+theta)) uses R = 2*r_eff!
    phi = float(ev_yl.filling_angle[0])
    r1 = float(ev_yl.meridional_radius[0])
    r2 = float(ev_yl.neck_radius[0])
    np.testing.assert_allclose(
        r1, r_sphere * (1.0 - math.cos(phi)) / math.cos(phi), rtol=1.0e-10
    )
    np.testing.assert_allclose(
        r2, r_sphere * math.sin(phi) - r1 * (1.0 - math.sin(phi)), rtol=1.0e-10
    )
    # At large suction (small phi), touching capillary force approaches 2*pi*gamma*R = 4*pi*gamma*R*.
    np.testing.assert_allclose(
        ev_yl.capillary_force_magnitude[0], 2.0 * math.pi * gamma * r_sphere, rtol=0.05
    )

    # 3. Safe AD gradients for duriez_wan_capillary_stress and collinear meniscus fusion check.
    g_dw = jax.grad(
        lambda fc: (
            duriez_wan_capillary_stress(
                fc,
                jnp.asarray([[0.01, 0.0, 0.0]], dtype=jnp.float64),
                jnp.asarray([500.0], dtype=jnp.float64),
                jnp.asarray([1.0e-6], dtype=jnp.float64),
                0.1,
            ).symmetry_defect
        )
    )(jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_dw)))

    fus_collinear = detect_meniscus_fusion(
        jnp.asarray([0, 0], dtype=jnp.int32),
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.2, 0.2], dtype=jnp.float64),
    )
    assert bool(fus_collinear.successful) and int(fus_collinear.fused_pair_count) == 1


def test_friction_damped_slip_no_backward_spring_windup_and_eepa_luding_fixes() -> None:
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    f_n = jnp.asarray([100.0], dtype=jnp.float64)

    # 1. StaticDynamicFrictionLaw with strong tangential damping during slip:
    #    spring displacement MUST stay positive (+x) and NEVER catapult on next rest step!
    sd_law = StaticDynamicFrictionLaw(
        1.0e4, static_friction=0.6, dynamic_friction=0.4, tangential_damping=500.0
    )
    sd_st = sd_law.initialize_state(1, 3)
    ev_slip = sd_law.evaluate(
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64), f_n, sd_st, dt
    )
    assert bool(ev_slip.slipping[0])
    np.testing.assert_allclose(
        ev_slip.tangential_force[0], [-40.0, 0.0, 0.0], atol=1.0e-12
    )
    # Spring u_t = -F_slip / k_t = +0.004 m (NEVER negative backward wind-up!).
    np.testing.assert_allclose(
        ev_slip.next_state.displacement[0], [0.004, 0.0, 0.0], atol=1.0e-14
    )
    # Next step at zero velocity stays aligned with -40 N (does NOT flip sign!).
    ev_rest = sd_law.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64), f_n, ev_slip.next_state, dt
    )
    np.testing.assert_allclose(
        ev_rest.tangential_force[0], [-40.0, 0.0, 0.0], atol=1.0e-12
    )

    # 2. AntiRatchetingTangentialLaw with strong tangential damping during slip: same invariant!
    ar_law = AntiRatchetingTangentialLaw(
        1.0e4, friction=0.4, tangential_damping=500.0, unloading_scaling=1.0
    )
    ar_st = ar_law.initialize_state(1, 3)
    ar_slip = ar_law.evaluate(
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64), f_n, ar_st, dt
    )
    assert bool(ar_slip.sliding[0])
    np.testing.assert_allclose(
        ar_slip.tangential_force[0], [-40.0, 0.0, 0.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        ar_slip.next_state.displacement[0], [0.004, 0.0, 0.0], atol=1.0e-14
    )
    ar_rest = ar_law.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64), f_n, ar_slip.next_state, dt
    )
    np.testing.assert_allclose(
        ar_rest.tangential_force[0], [-40.0, 0.0, 0.0], atol=1.0e-12
    )

    # 3. EEPANormalLaw virgin-loading 1-ULP invariance across ratios k_2 / k_1.
    for ratio in (2.3, 3.0, 3.7, 7.0):
        eepa = EEPANormalLaw(1.0e4, ratio * 1.0e4, 8.0e3, exponent=1.5, f_0=0.0)
        st = eepa.initialize_state((1,))
        for d in np.linspace(0.001, 0.01, 10):
            ev = eepa.evaluate(
                jnp.asarray([d], dtype=jnp.float64),
                jnp.asarray([0.0], dtype=jnp.float64),
                st,
                dt,
            )
            np.testing.assert_allclose(
                ev.normal_force[0], eepa.k_1 * (d**1.5), rtol=1.0e-13
            )
            st = ev.next_state

    # 4. Zero spurious elastic dissipation when f_0 < 0 in EEPA & Luding (reversible k_2 == k_1)!
    eepa_el = EEPANormalLaw(1.0e4, 1.0e4, 0.0, exponent=1.0, f_0=-10.0)
    st_e = eepa_el.initialize_state((1,))
    ev_e1 = eepa_el.evaluate(
        jnp.asarray([0.005], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        st_e,
        dt,
    )
    ev_e2 = eepa_el.evaluate(
        jnp.asarray([0.002], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        ev_e1.next_state,
        dt,
    )
    np.testing.assert_allclose(ev_e2.step_dissipated_energy[0], 0.0, atol=1.0e-13)

    lud_el = LudingNormalLaw(1.0e4, 1.0e4, 0.0, 0.02, f_0=-10.0)
    st_l = lud_el.initialize_state((1,))
    ev_l1 = lud_el.evaluate(
        jnp.asarray([0.005], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        st_l,
        dt,
    )
    ev_l2 = lud_el.evaluate(
        jnp.asarray([0.002], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        ev_l1.next_state,
        dt,
    )
    np.testing.assert_allclose(ev_l2.step_dissipated_energy[0], 0.0, atol=1.0e-13)


def test_cfd_dem_stream_plan_id_and_holzer_sommerfeld_safe_grad() -> None:
    origin = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    basis = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    extents = np.asarray([0.1, 0.1], dtype=np.float64)
    mean_v = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    s_v0 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        velocity_std=np.asarray([0.01, 0.01, 0.01], dtype=np.float64),
        radius_distribution="uniform",
        radius_min=0.002,
        radius_max=0.004,
    )
    s_v1 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        velocity_std=np.asarray([0.25, 0.01, 0.01], dtype=np.float64),
        radius_distribution="uniform",
        radius_min=0.002,
        radius_max=0.004,
    )
    assert s_v0.plan_id != s_v1.plan_id

    s_ln0 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        radius_distribution="lognormal",
        lognormal_mu=-6.0,
        lognormal_sigma=0.2,
    )
    s_ln1 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        radius_distribution="lognormal",
        lognormal_mu=-5.5,
        lognormal_sigma=0.4,
    )
    assert s_ln0.plan_id != s_ln1.plan_id

    s_d0 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        radius_distribution="discrete",
        discrete_radii=np.asarray([0.002, 0.004], dtype=np.float64),
        discrete_probabilities=np.asarray([0.3, 0.7], dtype=np.float64),
    )
    s_d1 = ContinuousParticleStreamPlan(
        particle_capacity=16,
        target_mass_flow_rate=0.05,
        particle_density=2500.0,
        inlet_origin=origin,
        inlet_tangent_basis=basis,
        inlet_extents=extents,
        mean_velocity=mean_v,
        radius_distribution="discrete",
        discrete_radii=np.asarray([0.002, 0.005], dtype=np.float64),
        discrete_probabilities=np.asarray([0.5, 0.5], dtype=np.float64),
    )
    assert s_d0.plan_id != s_d1.plan_id

    # Zero-NaN jax.grad for HolzerSommerfeldDragPlan at slip == 0 and phi == 1.0,
    # plus saffman_lift_force at zero vorticity!
    hs = HolzerSommerfeldDragPlan(1.0)
    g_hs = jax.grad(
        lambda v: jnp.sum(hs.evaluate(v, 1.0e-3, 1.2, 1.8e-5).particle_drag_force)
    )(jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_hs)))

    g_phi = jax.grad(lambda phi: holzer_sommerfeld_drag_coefficient(10.0, phi))(
        jnp.asarray(1.0, dtype=jnp.float64)
    )
    assert bool(jnp.isfinite(g_phi))

    g_saff = jax.grad(
        lambda w: jnp.sum(
            saffman_lift_force(
                1000.0,
                1.0e-3,
                1.0e-3,
                jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
                w,
            )
        )
    )(jnp.zeros((3,), dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_saff)))


def test_coarse_graining_kruyt_pre_sym_defect_and_zero_distance_ad() -> None:
    # 1. Kruyt Voigt stiffness computes symmetry_defect cleanly and has finite jax.grad!
    normals = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)
    lengths = jnp.asarray([0.01, 0.02], dtype=jnp.float64)
    kn = jnp.asarray([1.0e4, 2.0e4], dtype=jnp.float64)
    kt = jnp.asarray([5.0e3, 6.0e3], dtype=jnp.float64)
    g_kruyt = jax.grad(
        lambda k: (
            kruyt_voigt_tangent_stiffness(normals, lengths, k, kt, 0.1).symmetry_defect
            + jnp.sum(
                kruyt_voigt_tangent_stiffness(normals, lengths, k, kt, 0.1).voigt_matrix
            )
        )
    )(kn)
    assert bool(jnp.all(jnp.isfinite(g_kruyt)))

    # 2. Zero-distance & zero-length line-integral AD safety for all CG kernels (incl. Lucy)!
    for kernel in ("gaussian", "polynomial", "lucy"):
        cg = IrvingKirkwoodCoarseGrainingPlan(0.5, kernel=kernel, ambient_dimension=3)
        g_k = jax.grad(lambda d: jnp.sum(cg.kernel_value(d)))(
            jnp.asarray([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=jnp.float64)
        )
        assert bool(jnp.all(jnp.isfinite(g_k)))

        g_line = jax.grad(
            lambda p: jnp.sum(
                cg.line_integral(
                    p,
                    jnp.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=jnp.float64),
                    jnp.asarray([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=jnp.float64),
                )
            )
        )(jnp.asarray([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(g_line)))


def test_peri3d_basis_layout_anti_windup_and_dem_scale_jit_guards() -> None:
    # 1. Peri3dStressControllerPlan supports both "columns" and "rows" basis conventions identically!
    mask = np.asarray([True, True, True, True, True, True], dtype=np.bool_)
    target = np.asarray([-1.0e5, -1.0e5, -1.0e5, 0.0, 0.0, 0.0], dtype=np.float64)
    zero_sr = np.zeros((6,), dtype=np.float64)
    ctrl_col = Peri3dStressControllerPlan(
        mask,
        target,
        zero_sr,
        max_strain_rate=0.5,
        kp_gain=1.0e-5,
        ki_gain=1.0e-4,
        basis="columns",
    )
    ctrl_row = Peri3dStressControllerPlan(
        mask,
        target,
        zero_sr,
        max_strain_rate=0.5,
        kp_gain=1.0e-5,
        ki_gain=1.0e-4,
        basis="rows",
    )
    assert ctrl_col.plan_id != ctrl_row.plan_id

    h_col = jnp.asarray(
        [[1.0, 0.25, 0.0], [0.05, 1.0, 0.1], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    sigma = jnp.asarray(
        [[-5.0e4, 1.0e4, 0.0], [1.0e4, -6.0e4, 0.0], [0.0, 0.0, -7.0e4]],
        dtype=jnp.float64,
    )
    ev_col = ctrl_col.step(h_col, sigma, 0.01)
    ev_row = ctrl_row.step(h_col.T, sigma, 0.01)
    np.testing.assert_allclose(
        ev_row.next_cell_matrix.T, ev_col.next_cell_matrix, atol=1.0e-13
    )
    np.testing.assert_allclose(
        ev_row.strain_rate_lab, ev_col.strain_rate_lab, atol=1.0e-13
    )

    # 2. Anti-windup guard: under huge stress error saturating max_strain_rate, integral freezes!
    st = ctrl_col.initialize_state()
    huge_sigma = jnp.zeros(
        (3, 3), dtype=jnp.float64
    )  # error = -1e5 -> kp*err = -1.0 saturates 0.5!
    ev_sat = ctrl_col.step(jnp.eye(3, dtype=jnp.float64), huge_sigma, 0.1, state=st)
    np.testing.assert_allclose(
        ev_sat.next_state.integral_error_voigt[:3], 0.0, atol=1.0e-15
    )

    # 3. ParticleFamilyPlan refuses out-of-bounds rule.axis on 2-D positions!
    fam_plan = ParticleFamilyPlan(
        4, transition_rules=(FamilyTransitionRule(0, 1, "position_above", 0.5, axis=2),)
    )
    with pytest.raises(ValueError, match="axis"):
        fam_plan.apply_transitions(
            jnp.asarray([0], dtype=jnp.int32),
            positions=jnp.asarray([[1.0, 2.0]], dtype=jnp.float64),
        )

    # 4. QuantizedVoxelCoordinatePlan.quantize and PredictiveVerletHorizonPlan.evaluate run under jax.jit
    #    with traced arguments, and PredictiveVerletHorizonPlan has zero-NaN grad at zero velocity/accel!
    vox_plan = QuantizedVoxelCoordinatePlan(1.0e-6, 1.0e-2, ambient_dimension=3)
    q_jit = jax.jit(lambda p: vox_plan.quantize(p))(
        jnp.asarray([[1.0, 2.0, 3.0]], dtype=jnp.float64)
    )
    assert bool(q_jit.successful)

    hor_plan = PredictiveVerletHorizonPlan(maximum_horizon_steps=500, safety_factor=0.9)
    hor_jit = jax.jit(lambda sk, v, a, w, r, dt: hor_plan.evaluate(sk, v, a, w, r, dt))(
        jnp.asarray(0.02, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(5.0, dtype=jnp.float64),
        jnp.asarray(2.0, dtype=jnp.float64),
        jnp.asarray(0.1, dtype=jnp.float64),
        jnp.asarray(1.0e-3, dtype=jnp.float64),
    )
    assert bool(hor_jit.successful)
    g_hor = jax.grad(
        lambda v: (
            hor_plan.evaluate(
                jnp.asarray(0.02, dtype=jnp.float64),
                v,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.1, dtype=jnp.float64),
                jnp.asarray(1.0e-3, dtype=jnp.float64),
            ).time_horizon
        )
    )(jnp.asarray(0.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(g_hor))
