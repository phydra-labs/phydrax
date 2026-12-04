#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Synthetic ground-truth tests for WS-4 (Pillar 6) and WS-10 process-tensor memory."""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phydrax.dynamics import ContinuousSystem, StateLayout
from phydrax.finance.core import PhysicalLaw, PricingLaw
from phydrax.finance.econometrics._geometry_topology import (
    bures_wasserstein_covariance_step,
    clean_covariance_rie,
    covariance_frechet_mean,
    DiscreteContagionGraph,
    evaluate_correlation_vineyard,
    evaluate_zigzag_regimes,
    fit_precision_graph,
    infer_contagion_marginals,
    PrecisionGraphDefinition,
    RIECleaningDefinition,
    RiemannianCovarianceTracker,
    track_factor_subspace_grassmann,
)
from phydrax.finance.econometrics._koopman import (
    estimate_hayashi_yoshida_covariance,
    estimate_nonuniform_cross_spectrum,
    estimate_realized_kernel,
    fit_koopman_slow_modes,
    fit_weak_sindy_financial_dynamics,
    NonlinearSlowModePlan,
    NonuniformCrossSpectrumDefinition,
    WeakSINDyDynamicsDefinition,
)
from phydrax.finance.econometrics._latent_dynamics import (
    AmortizedFilterDefinition,
    BaumWelchDefinition,
    build_sing_gp_drift,
    fit_amortized_financial_filter,
    fit_baum_welch_regime_model,
    fit_nonlinear_stochastic_volatility,
    fit_sing_stochastic_dynamics,
    fit_state_space_gp_curve,
    IMMRegimeDefinition,
    NonlinearSVDefinition,
    run_imm_regime_filter,
    SINGDynamicsDefinition,
    StateSpaceGPCurveDefinition,
)
from phydrax.finance.econometrics._process_tensor import (
    contract_sequence_probability,
    fit_market_process_tensor,
    MarketProcessTensorSpec,
    predict_non_markovian_transitions,
)
from phydrax.kernels import Matern52Kernel, SquaredExponentialKernel
from phydrax.nn.parameters import ParameterSubspace
from phydrax.optim import adam
from phydrax.solver import WienerTerm
from phydrax.stochastic import (
    EulerMaruyamaTransitionKernel,
    GaussianStatePrior,
    LinearGaussianObservationModel,
    LinearGaussianTransitionKernel,
    ObservationSequence,
    StateSpaceModel,
    StateSpaceProblem,
)
from phydrax.uq._multi_target_tracking import IMM_STATE_DIM, KinematicModeSpec


def _physical_law(name: str = "historical-synthetic") -> PhysicalLaw:
    return PhysicalLaw(
        name, "authored-synthetic", "latent-factors", "observed-filtration"
    )


# ---------------------------------------------------------------------------
# 1. Continuous-Time Latent Dynamics (SING, Nonlinear SV, Baum–Welch, IMM, Amortized, GP)
# ---------------------------------------------------------------------------


def test_sing_stochastic_dynamics_smoother_and_gp_drift() -> None:
    rng = np.random.default_rng(101)
    steps = 30
    dt = 0.1
    times = np.arange(1, steps + 1, dtype=np.float64) * dt
    theta = 0.8
    sigma = 0.35
    obs_std = 0.15
    true_x = np.zeros((steps,), dtype=np.float64)
    x = 1.2
    for t in range(steps):
        x = x + (-theta * x) * dt + sigma * math.sqrt(dt) * rng.normal()
        true_x[t] = x
    obs = true_x + obs_std * rng.normal(size=steps)

    layout = StateLayout((1,), axes=("state",), component_names=("x",))
    rate = jnp.asarray([theta], dtype=jnp.float64)
    system = ContinuousSystem(
        lambda t, state, args: -rate * state,
        state_layout=layout,
        system_id="ou-latent",
    )
    wiener = WienerTerm(
        "brownian",
        lambda t, state, args: jnp.asarray([[sigma]], dtype=jnp.float64),
        (1,),
        representation="dense",
    )
    transition = EulerMaruyamaTransitionKernel(
        system,
        (wiener,),
        state_shape=(1,),
        noise_shape=(1,),
        process_id="ou-euler",
    )
    prior = GaussianStatePrior(
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([[0.5]], dtype=jnp.float64),
        state_shape=(1,),
        prior_id="ou-prior",
    )
    observation = LinearGaussianObservationModel(
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([[obs_std * obs_std]], dtype=jnp.float64),
        state_shape=(1,),
        observation_shape=(1,),
    )
    model = StateSpaceModel(prior, transition, observation, model_id="sing-ou-model")
    sequence = ObservationSequence(
        jnp.asarray(times, dtype=jnp.float64),
        jnp.asarray(obs[:, None], dtype=jnp.float64),
        case_ids=("ou-case",),
        sequence_id="ou-seq",
    )
    problem = StateSpaceProblem(
        model, sequence, initial_time=0.0, problem_id="sing-ou-problem"
    )
    law = _physical_law("sing-law")

    gp_drift = build_sing_gp_drift(
        jnp.linspace(-2.0, 2.0, 5, dtype=jnp.float64)[:, None],
        (SquaredExponentialKernel(length_scale=jnp.asarray(1.0, dtype=jnp.float64)),),
    )
    assert bool(gp_drift.valid)
    assert jnp.all(jnp.isfinite(gp_drift.fitc_variance(jnp.asarray([0.2]))))
    assert jnp.isfinite(gp_drift.kl_divergence())

    definition = SINGDynamicsDefinition("sing-ou-model", max_iterations=16)
    with pytest.raises(ValueError, match="gp_drift"):
        fit_sing_stochastic_dynamics(
            problem,
            "ou-observations",
            definition,
            law,
            gp_drift=gp_drift,
        )

    fit = fit_sing_stochastic_dynamics(
        problem,
        "ou-observations",
        definition,
        law,
    )
    assert bool(fit.valid)
    assert fit.gp_drift is None
    assert jnp.isfinite(fit.elbo)
    assert fit.smoothed_means.shape == (steps, 1)
    smoother_rmse = float(
        np.sqrt(np.mean((np.asarray(fit.smoothed_means[:, 0]) - true_x) ** 2))
    )
    raw_rmse = float(np.sqrt(np.mean((obs - true_x) ** 2)))
    assert smoother_rmse < raw_rmse + 0.05
    assert fit.law_id == law.law_id
    assert len(fit.evidence.use_evidence_ids) == 1

    # Alternating SING learning route optimizing a Sparse GP drift parameter subspace.
    from phydrax._strict import StrictModule
    from phydrax.uq._sing_gp import SINGSparseGPDrift

    class _TrainableGPField(StrictModule):
        drift: SINGSparseGPDrift

        def __call__(self, t: jax.Array, state: jax.Array, args: object) -> jax.Array:
            del t, args
            return self.drift(state)

    gp_system = ContinuousSystem(
        _TrainableGPField(drift=gp_drift),
        state_layout=layout,
        system_id="gp-ou-latent",
    )
    gp_transition = EulerMaruyamaTransitionKernel(
        gp_system,
        (wiener,),
        state_shape=(1,),
        noise_shape=(1,),
        process_id="gp-ou-euler",
    )
    gp_model = StateSpaceModel(
        prior, gp_transition, observation, model_id="sing-gp-model"
    )
    gp_problem = StateSpaceProblem(
        gp_model, sequence, initial_time=0.0, problem_id="sing-gp-problem"
    )
    gp_leaf_paths = [
        path
        for path in ParameterSubspace.array_leaf_paths(gp_problem)
        if path.endswith("whitened_mean")
    ]
    subspace_gp = ParameterSubspace.from_leaf_paths(gp_problem, gp_leaf_paths)
    learn_def = SINGDynamicsDefinition(
        "sing-gp-model",
        posterior_steps=4,
        parameter_steps=2,
        max_outer_iterations=2,
        full_audit_every=1,
    )
    learn_fit = fit_sing_stochastic_dynamics(
        gp_problem,
        "ou-observations-learn",
        learn_def,
        law,
        key=jr.key(11),
        parameter_subspace=subspace_gp,
        optimizer=adam(1.0e-2),
        gp_drift=gp_drift,
    )
    assert bool(learn_fit.valid)
    assert learn_fit.learning_result is not None
    assert learn_fit.route == "sing-alternating-learning"
    assert learn_fit.gp_drift is not None
    assert not jnp.allclose(learn_fit.gp_drift.whitened_mean, gp_drift.whitened_mean)


def test_nonlinear_stochastic_volatility_rbpf_bootstrap_and_cd_gaussian() -> None:
    rng = np.random.default_rng(202)
    steps = 45
    h_true = np.concatenate(
        [
            np.full(15, -2.5, dtype=np.float64),
            np.full(15, 0.5, dtype=np.float64),
            np.full(15, -2.2, dtype=np.float64),
        ]
    )
    returns = np.exp(0.5 * h_true) * rng.normal(size=steps)
    law = _physical_law("sv-law")

    rbpf_def = NonlinearSVDefinition(
        method="rbpf",
        mean_log_vol=-1.2,
        persistence=0.92,
        vol_of_vol=0.45,
        num_particles=48,
        smooth=True,
        smoother_draws=8,
    )
    rbpf_fit = fit_nonlinear_stochastic_volatility(
        returns, "sv-synth", rbpf_def, law, key=jr.key(202)
    )
    assert bool(rbpf_fit.valid)
    assert rbpf_fit.smoothed_log_vol_mean is not None
    assert rbpf_fit.filtered_drift_mean is not None
    assert float(rbpf_fit.min_ess) > 1.0
    assert jnp.isfinite(rbpf_fit.log_marginal_likelihood)
    # High-volatility middle block should have higher inferred log-volatility than quiet blocks.
    rbpf_h = np.asarray(rbpf_fit.smoothed_log_vol_mean)
    assert float(np.mean(rbpf_h[15:30])) > float(np.mean(rbpf_h[:15])) + 0.5

    boot_def = NonlinearSVDefinition(
        method="bootstrap-pf",
        mean_log_vol=-1.2,
        persistence=0.92,
        vol_of_vol=0.45,
        num_particles=64,
        smooth=False,
    )
    boot_fit = fit_nonlinear_stochastic_volatility(
        returns, "sv-synth-boot", boot_def, law, key=jr.key(203)
    )
    assert bool(boot_fit.valid)
    assert float(boot_fit.min_ess) > 1.0
    assert jnp.isfinite(boot_fit.log_marginal_likelihood)

    cd_def = NonlinearSVDefinition(
        method="cd-gaussian",
        mean_log_vol=-1.2,
        persistence=0.92,
        vol_of_vol=0.45,
        smooth=True,
        cd_method="unscented",
    )
    cd_fit = fit_nonlinear_stochastic_volatility(
        returns, "sv-synth-cd", cd_def, law, key=jr.key(204)
    )
    assert bool(cd_fit.valid)
    assert cd_fit.smoothed_log_vol_mean is not None
    cd_h = np.asarray(cd_fit.smoothed_log_vol_mean)
    assert float(np.mean(cd_h[15:30])) > float(np.mean(cd_h[:15])) + 0.5


def test_baum_welch_gaussian_and_discrete_em_monotonic_and_recovery() -> None:
    rng = np.random.default_rng(303)
    steps = 140
    true_trans = np.asarray([[0.93, 0.07], [0.09, 0.91]], dtype=np.float64)
    true_means = np.asarray([[-2.0], [2.2]], dtype=np.float64)
    true_stds = np.asarray([0.45, 0.55], dtype=np.float64)

    states = np.zeros((steps,), dtype=np.int32)
    states[0] = 0
    for t in range(1, steps):
        states[t] = rng.choice(2, p=true_trans[states[t - 1]])
    obs = true_means[states, 0] + true_stds[states] * rng.normal(size=steps)
    law = _physical_law("hmm-law")

    g_def = BaumWelchDefinition(
        2, emission_kind="gaussian", max_iterations=40, tolerance=1.0e-7
    )
    g_fit = fit_baum_welch_regime_model(
        obs[:, None],
        "gauss-hmm",
        g_def,
        law,
        initial_transition_matrix=np.asarray([[0.7, 0.3], [0.3, 0.7]], dtype=np.float64),
        initial_means=np.asarray([[-0.5], [0.5]], dtype=np.float64),
    )
    assert bool(g_fit.valid)
    assert bool(g_fit.monotonic)
    n_iters = int(g_fit.iterations)
    assert n_iters >= 2
    ll_hist = np.asarray(g_fit.log_likelihood_history[:n_iters])
    assert np.all(np.diff(ll_hist) >= -1.0e-6)
    assert ll_hist[-1] > ll_hist[0]

    assert g_fit.emission_means is not None
    est_means = np.sort(np.asarray(g_fit.emission_means[:, 0]))
    assert np.allclose(est_means, np.asarray([-2.0, 2.2]), atol=0.3)
    # Match permutation and verify Viterbi regime recovery accuracy.
    order = np.argsort(np.asarray(g_fit.emission_means[:, 0]))
    inv_order = np.argsort(order)
    aligned_viterbi = inv_order[np.asarray(g_fit.most_likely_states)]
    accuracy = float(np.mean(aligned_viterbi == states))
    assert accuracy > 0.92
    aligned_trans = np.asarray(g_fit.transition_matrix)[np.ix_(order, order)]
    assert np.allclose(np.diag(aligned_trans), np.diag(true_trans), atol=0.12)

    # Discrete 2-state, 3-category HMM EM.
    true_emis = np.asarray([[0.8, 0.15, 0.05], [0.05, 0.2, 0.75]], dtype=np.float64)
    disc_obs = np.asarray([rng.choice(3, p=true_emis[s]) for s in states], dtype=np.int32)
    d_def = BaumWelchDefinition(
        2, emission_kind="discrete", num_categories=3, max_iterations=40, tolerance=1.0e-7
    )
    d_fit = fit_baum_welch_regime_model(
        disc_obs,
        "disc-hmm",
        d_def,
        law,
        initial_transition_matrix=np.asarray([[0.7, 0.3], [0.3, 0.7]], dtype=np.float64),
        initial_emission_probabilities=np.asarray(
            [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], dtype=np.float64
        ),
    )
    assert bool(d_fit.valid)
    assert bool(d_fit.monotonic)
    assert d_fit.emission_probabilities is not None
    d_iters = int(d_fit.iterations)
    d_hist = np.asarray(d_fit.log_likelihood_history[:d_iters])
    assert np.all(np.diff(d_hist) >= -1.0e-6)
    assert d_hist[-1] > d_hist[0]


def test_imm_regime_filter_tracks_switching_dynamics() -> None:
    rng = np.random.default_rng(404)
    dt = 0.25
    steps = 40
    meas = np.zeros((steps, 2), dtype=np.float64)
    px, py, vx, vy = 0.0, 0.0, 1.0, 0.0
    for t in range(steps):
        if t < 20:
            px += vx * dt
            py += vy * dt
        else:
            # Accelerating / turning maneuver.
            vx += 0.2 * dt
            vy += 0.6 * dt
            px += vx * dt
            py += vy * dt
        meas[t] = [px, py] + 0.05 * rng.normal(size=2)

    law = _physical_law("imm-law")
    imm_def = IMMRegimeDefinition(
        models=(
            KinematicModeSpec("cv", process_noise_std=0.05),
            KinematicModeSpec("ca", process_noise_std=0.8),
        ),
        observation_covariance=0.05**2 * np.eye(2, dtype=np.float64),
    )
    res = run_imm_regime_filter(
        meas,
        dt,
        "imm-switching-track",
        imm_def,
        law,
        initial_mean=jnp.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
        initial_covariance=0.1 * jnp.eye(IMM_STATE_DIM, dtype=jnp.float64),
    )
    assert bool(res.valid)
    assert jnp.isfinite(res.total_log_likelihood)
    probs = np.asarray(res.mode_probabilities)
    assert probs.shape == (steps, 2)
    assert np.allclose(np.sum(probs, axis=-1), 1.0, atol=1.0e-6)
    # Mode 1 (CA) should gain probability relative to Mode 0 (CV) after maneuver onset.
    assert float(np.mean(probs[24:, 1])) > float(np.mean(probs[4:18, 1]))


def test_amortized_financial_filter_and_state_space_gp_curve() -> None:
    rng = np.random.default_rng(505)
    steps = 20
    times = np.arange(1, steps + 1, dtype=np.float64) * 0.5
    true_x = np.sin(0.4 * times)
    obs = true_x + 0.1 * rng.normal(size=steps)
    law = _physical_law("amort-gp-law")

    prior = GaussianStatePrior(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
        state_shape=(1,),
        prior_id="amort-prior",
    )
    transition = LinearGaussianTransitionKernel(
        jnp.asarray([[0.95]], dtype=jnp.float64),
        jnp.asarray([[0.1]], dtype=jnp.float64),
        state_shape=(1,),
        process_id="amort-trans",
    )
    observation = LinearGaussianObservationModel(
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([[0.05]], dtype=jnp.float64),
        state_shape=(1,),
        observation_shape=(1,),
    )
    model = StateSpaceModel(prior, transition, observation, model_id="amort-model")
    seq = ObservationSequence(
        jnp.asarray(times, dtype=jnp.float64),
        jnp.asarray(obs[:, None], dtype=jnp.float64),
        case_ids=("amort-case",),
        sequence_id="amort-seq",
    )
    problem = StateSpaceProblem(model, seq, initial_time=0.0, problem_id="amort-prob")
    amort_def = AmortizedFilterDefinition(
        "amort-model",
        hidden_size=16,
        num_steps=20,
        samples_per_step=4,
        num_posterior_samples=32,
    )
    amort_fit = fit_amortized_financial_filter(
        problem, "amort-obs", amort_def, law, key=jr.key(505)
    )
    assert bool(amort_fit.valid)
    assert jnp.isfinite(amort_fit.elbo_estimate)
    assert amort_fit.posterior_mean.shape == (steps + 1, 1)
    assert amort_fit.posterior_std.shape == (steps + 1, 1)
    assert bool(jnp.all(amort_fit.posterior_std > 0.0))

    # O(T) state-space GP curve interpolation.
    train_t = np.linspace(0.0, 5.0, 25, dtype=np.float64)
    train_y = np.sin(train_t) + 0.02 * rng.normal(size=train_t.shape[0])
    query_t = np.asarray([0.5, 2.5, 4.5, 6.0], dtype=np.float64)
    gp_def = StateSpaceGPCurveDefinition(
        Matern52Kernel(length_scale=jnp.asarray(1.2, dtype=jnp.float64)),
        noise_scale=0.03,
    )
    gp_fit = fit_state_space_gp_curve(
        train_t, train_y, query_t, "yield-curve-synth", gp_def, law
    )
    assert bool(gp_fit.valid)
    assert jnp.isfinite(gp_fit.log_marginal_likelihood)
    # In-sample interior queries accurately recover sin(t) with tighter variance than extrapolation.
    assert np.allclose(
        np.asarray(gp_fit.posterior_mean[:3]), np.sin(query_t[:3]), atol=0.1
    )
    assert float(gp_fit.posterior_variance[3]) > float(gp_fit.posterior_variance[1])


def test_physical_law_separation_rejects_pricing_law() -> None:
    pricing_law = PricingLaw(
        "risk-neutral",
        "synthetic",
        "factors",
        "filtration",
        "Q",
        "money-market",
        "ois",
    )
    with pytest.raises(TypeError):
        fit_baum_welch_regime_model(
            jnp.zeros((10, 1), dtype=jnp.float64),
            "bad-law",
            BaumWelchDefinition(2),
            pricing_law,  # ty: ignore[invalid-argument-type]
        )


# ---------------------------------------------------------------------------
# 2. Koopman / VAMP / Weak-SINDy / Hayashi–Yoshida / Realized Kernel / Spectra
# ---------------------------------------------------------------------------


def test_koopman_vamp_recovers_nonlinear_slow_mode_and_delay_embedding() -> None:
    rng = np.random.default_rng(606)
    steps = 600
    slow = np.zeros((steps,), dtype=np.float64)
    fast = np.zeros((steps,), dtype=np.float64)
    for t in range(1, steps):
        slow[t] = 0.96 * slow[t - 1] + math.sqrt(1.0 - 0.96**2) * rng.normal()
        fast[t] = 0.20 * fast[t - 1] + math.sqrt(1.0 - 0.20**2) * rng.normal()
    # Nonlinear observation map hiding the slow mode inside a quadratic curve.
    obs = np.stack([slow + 0.1 * fast, slow**2 + 0.3 * fast], axis=-1)
    law = _physical_law("koopman-law")

    vamp_plan = NonlinearSlowModePlan(
        method="vamp", lag=2, n_modes=2, polynomial_degree=2, regularization=1.0e-5
    )
    vamp_res = fit_koopman_slow_modes(obs, vamp_plan, law, data_id="nonlinear-slow")
    assert bool(vamp_res.valid)
    assert float(vamp_res.vamp2_score) > 0.8
    assert float(vamp_res.spectral_gap) > 0.0
    assert bool(vamp_res.timescale_admissible[0])
    assert float(vamp_res.implied_timescales[0]) > 10.0
    corr = abs(float(np.corrcoef(np.asarray(vamp_res.slow_modes[:, 0]), slow)[0, 1]))
    assert corr > 0.92

    # Takens delay embedding + TICA and EDMD routes.
    tica_plan = NonlinearSlowModePlan(method="tica", lag=2, n_modes=2, delays=(0, 1))
    tica_res = fit_koopman_slow_modes(obs, tica_plan, law, data_id="delay-tica")
    assert bool(tica_res.valid)
    assert tica_res.slow_modes.shape == (steps, 2)

    edmd_plan = NonlinearSlowModePlan(
        method="edmd", lag=1, n_modes=2, polynomial_degree=2
    )
    edmd_res = fit_koopman_slow_modes(obs, edmd_plan, law, data_id="edmd-test")
    assert bool(edmd_res.valid)
    assert edmd_res.eigenvalues.shape == (2,)


def test_weak_sindy_discovers_synthetic_governing_equations() -> None:
    dt = 0.02
    steps = 400
    times = np.arange(steps, dtype=np.float64) * dt
    # Exact linear damped oscillator: dx/dt = -0.4 x + 1.5 y, dy/dt = -1.5 x - 0.2 y.
    a_true = np.asarray([[-0.4, 1.5], [-1.5, -0.2]], dtype=np.float64)
    states = np.zeros((steps, 2), dtype=np.float64)
    x = np.asarray([1.5, -0.5], dtype=np.float64)
    for t in range(steps):
        states[t] = x
        k1 = a_true @ x
        k2 = a_true @ (x + 0.5 * dt * k1)
        k3 = a_true @ (x + 0.5 * dt * k2)
        k4 = a_true @ (x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    rng = np.random.default_rng(707)
    noisy = states + 1.0e-3 * rng.normal(size=states.shape)

    law = _physical_law("sindy-law")
    definition = WeakSINDyDynamicsDefinition(
        polynomial_degree=2,
        include_bias=True,
        window_size=24,
        stride=4,
        test_orders=(2, 3),
        threshold=0.05,
        ridge=1.0e-8,
    )
    res = fit_weak_sindy_financial_dynamics(
        noisy, definition, law, times=times, data_id="damped-oscillator"
    )
    assert bool(res.valid)
    # Polynomial degree 2 with bias has features: [1, x_0, x_1, x_0^2, x_0*x_1, x_1^2].
    coeffs = np.asarray(res.coefficients)
    assert np.allclose(coeffs[:, 1:3], a_true, atol=0.04)
    # Nonlinear and constant spurious terms should be thresholded to zero.
    assert np.allclose(coeffs[:, 0], 0.0, atol=0.02)
    assert np.allclose(coeffs[:, 3:], 0.0, atol=0.02)


def test_hayashi_yoshida_exact_asynchronous_covariance() -> None:
    rng = np.random.default_rng(808)
    true_cov = np.asarray(
        [[1.0, 0.75, -0.5], [0.75, 1.0, -0.4], [-0.5, -0.4, 1.0]],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(true_cov)
    # Fine grid simulating continuous-time correlated Brownian motion on [0, 1].
    n_fine = 4000
    dt = 1.0 / n_fine
    fine_times = np.arange(n_fine + 1, dtype=np.float64) * dt
    dW = math.sqrt(dt) * (rng.normal(size=(n_fine, 3)) @ chol.T)
    path = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(dW, axis=0)])

    # Irregular asynchronous observation schedules per asset with different active lengths.
    capacity = 700
    values = np.zeros((3, capacity), dtype=np.float64)
    times_ns = np.zeros((3, capacity), dtype=np.float64)
    valid_mask = np.zeros((3, capacity), dtype=np.bool_)
    counts = (620, 540, 480)
    for asset, count in enumerate(counts):
        idx = np.sort(rng.choice(np.arange(1, n_fine), size=count - 2, replace=False))
        full_idx = np.concatenate([[0], idx, [n_fine]])
        values[asset, :count] = path[full_idx, asset]
        times_ns[asset, :count] = fine_times[full_idx] * 1.0e9
        valid_mask[asset, :count] = True

    law = _physical_law("hy-law")
    jitted_hy = jax.jit(
        lambda v, t, m: estimate_hayashi_yoshida_covariance(
            v, t, m, law, data_id="async-bm"
        )
    )
    res = jitted_hy(jnp.asarray(values), jnp.asarray(times_ns), jnp.asarray(valid_mask))
    assert bool(res.valid)
    est_cov = np.asarray(res.covariance)
    est_corr = np.asarray(res.correlation)
    assert np.allclose(est_cov, est_cov.T, atol=1.0e-12)
    # Matches true integrated covariance and correlation closely despite asynchronicity.
    assert np.allclose(est_corr, true_cov, atol=0.12)

    # Independent brute-force O(M^2) verification on a small irregular 2-asset slice.
    small_v = values[:2, :25]
    small_t = times_ns[:2, :25]
    small_m = valid_mask[:2, :25]
    small_res = estimate_hayashi_yoshida_covariance(
        small_v, small_t, small_m, law, data_id="small-hy"
    )
    dv0 = np.diff(small_v[0])
    dv1 = np.diff(small_v[1])
    s0, e0 = small_t[0, :-1], small_t[0, 1:]
    s1, e1 = small_t[1, :-1], small_t[1, 1:]
    overlap = (s0[:, None] < e1[None, :]) & (s1[None, :] < e0[:, None])
    brute_01 = float(np.sum(np.outer(dv0, dv1) * overlap))
    assert float(small_res.covariance[0, 1]) == pytest.approx(brute_01, abs=1.0e-12)

    # Increments input mode matches levels mode identically.
    inc_v = np.diff(small_v, axis=1)
    inc_res = estimate_hayashi_yoshida_covariance(
        inc_v,
        small_t[:, 1:],
        np.ones_like(inc_v, dtype=np.bool_),
        law,
        input_kind="increments",
        interval_start_ns=small_t[:, :-1],
        data_id="small-hy-inc",
    )
    assert np.allclose(
        np.asarray(inc_res.covariance), np.asarray(small_res.covariance), atol=1.0e-12
    )


def test_realized_kernel_nonnegative_and_microstructure_noise_robust() -> None:
    rng = np.random.default_rng(909)
    steps = 1200
    true_iv = 1.0
    noise_std = 0.03
    dt = 1.0 / steps
    latent_log_price = np.cumsum(math.sqrt(true_iv * dt) * rng.normal(size=steps + 1))
    noisy_price = latent_log_price + noise_std * rng.normal(size=steps + 1)
    noisy_returns = np.diff(noisy_price)

    law = _physical_law("rk-law")
    jitted_rk = jax.jit(
        lambda r: estimate_realized_kernel(r, law, bandwidth=20, data_id="noisy-hf")
    )
    res = jitted_rk(jnp.asarray(noisy_returns, dtype=jnp.float64))
    assert bool(res.valid)
    rk_val = float(res.realized_kernel)
    rv_val = float(res.realized_variance)
    assert rk_val >= 0.0
    # Naive RV explodes by ~2 * steps * noise_std^2 (~2.16), while Parzen RK removes noise.
    assert rv_val > true_iv + 1.0
    assert abs(rk_val - true_iv) < abs(rv_val - true_iv) * 0.35

    # Multivariate automatic bandwidth guarantees PSD realized kernel matrix.
    r2 = np.stack(
        [noisy_returns, 0.6 * noisy_returns + 0.02 * rng.normal(size=steps)], axis=0
    )
    res_mv = estimate_realized_kernel(r2, law, bandwidth=None, max_bandwidth=32)
    assert bool(res_mv.valid)
    evals = np.linalg.eigvalsh(np.asarray(res_mv.realized_kernel))
    assert float(np.min(evals)) >= -1.0e-12


def test_nonuniform_cross_spectrum_recovers_coherence_and_lead_lag() -> None:
    rng = np.random.default_rng(1010)
    f0 = 1.0
    true_lag = 0.15
    t_left = np.sort(rng.uniform(0.0, 8.0, size=240))
    t_right = np.sort(rng.uniform(0.0, 8.0, size=220))
    left_vals = np.sin(2.0 * math.pi * f0 * t_left) + 0.05 * rng.normal(size=t_left.size)
    # Right lags left by true_lag: right(t) = left(t - true_lag).
    right_vals = np.sin(2.0 * math.pi * f0 * (t_right - true_lag)) + 0.05 * rng.normal(
        size=t_right.size
    )

    law = _physical_law("spec-law")
    definition = NonuniformCrossSpectrumDefinition(
        grid_size=128, time_bandwidth=3.0, include_rkhs=True
    )
    res = estimate_nonuniform_cross_spectrum(
        t_left, left_vals, t_right, right_vals, definition, law, data_id="lead-lag-pair"
    )
    assert bool(res.valid)
    assert float(res.dominant_frequency) == pytest.approx(f0, abs=0.15)
    assert float(res.dominant_coherence) > 0.90
    assert float(res.estimated_lead_lag) == pytest.approx(true_lag, abs=0.03)
    assert res.left_rkhs is not None and bool(res.left_rkhs.successful)
    assert res.right_rkhs is not None and bool(res.right_rkhs.successful)


# ---------------------------------------------------------------------------
# 3. RIE Nonlinear Shrinkage, GraphicalLasso, SPD/Grassmann, Topology, PGM
# ---------------------------------------------------------------------------


def test_rie_nonlinear_shrinkage_beats_sample_covariance_on_spiked_wishart() -> None:
    rng = np.random.default_rng(1111)
    p = 30
    n = 60
    # True spiked covariance: 3 distinct strong spikes + unit isotropic bulk.
    q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    true_evals = np.ones((p,), dtype=np.float64)
    true_evals[-3:] = np.asarray([6.0, 10.0, 18.0], dtype=np.float64)
    true_cov = (q * true_evals[None, :]) @ q.T
    samples = rng.multivariate_normal(np.zeros(p), true_cov, size=n)
    sample_cov = (samples.T @ samples) / float(n)

    law = _physical_law("rie-law")
    rie_def = RIECleaningDefinition(preserve_trace=True, isotonic=True)
    res = clean_covariance_rie(sample_cov, n, rie_def, law, source_id="spiked-wishart")

    assert bool(res.valid)
    cleaned = np.asarray(res.covariance.matrix)
    cleaned_evals = np.asarray(res.cleaned_eigenvalues)
    assert float(np.min(cleaned_evals)) > 0.0
    assert np.all(np.diff(cleaned_evals) >= -1.0e-12)
    assert float(res.trace_after) == pytest.approx(float(res.trace_before), rel=1.0e-6)
    assert float(res.condition_after) < float(res.condition_before)
    sample_err = float(np.linalg.norm(sample_cov - true_cov, ord="fro"))
    rie_err = float(np.linalg.norm(cleaned - true_cov, ord="fro"))
    # Exact oracle RIE (best possible eigenvalue choice for sample eigenvectors).
    _, sample_evecs = np.linalg.eigh(sample_cov)
    oracle_evals = np.diag(sample_evecs.T @ true_cov @ sample_evecs)
    oracle_cov = (sample_evecs * oracle_evals[None, :]) @ sample_evecs.T
    oracle_err = float(np.linalg.norm(oracle_cov - true_cov, ord="fro"))
    assert rie_err < sample_err * 0.90
    assert rie_err < oracle_err * 1.15

    # High-dimensional bulk-dominated spiked Wishart: substantial Frobenius reduction (>35%).
    p_bulk = 50
    n_bulk = 70
    q_b, _ = np.linalg.qr(rng.normal(size=(p_bulk, p_bulk)))
    true_evals_b = np.ones((p_bulk,), dtype=np.float64)
    true_evals_b[-2:] = np.asarray([4.0, 7.0], dtype=np.float64)
    true_cov_b = (q_b * true_evals_b[None, :]) @ q_b.T
    samples_b = rng.multivariate_normal(np.zeros(p_bulk), true_cov_b, size=n_bulk)
    sample_cov_b = (samples_b.T @ samples_b) / float(n_bulk)
    bulk_res = clean_covariance_rie(
        sample_cov_b, n_bulk, rie_def, law, source_id="bulk-spiked-wishart"
    )
    assert bool(bulk_res.valid)
    assert float(
        np.linalg.norm(np.asarray(bulk_res.covariance.matrix) - true_cov_b, ord="fro")
    ) < 0.65 * float(np.linalg.norm(sample_cov_b - true_cov_b, ord="fro"))

    # Singular p > n case also stays strictly SPD and well-conditioned.
    n_small = 15
    small_samples = rng.multivariate_normal(np.zeros(p), true_cov, size=n_small)
    singular_cov = (small_samples.T @ small_samples) / float(n_small)
    sing_res = clean_covariance_rie(
        singular_cov, n_small, rie_def, law, source_id="singular-wishart"
    )
    assert bool(sing_res.valid)
    assert float(np.min(np.asarray(sing_res.cleaned_eigenvalues))) > 0.0
    assert float(
        np.linalg.norm(np.asarray(sing_res.covariance.matrix) - true_cov, ord="fro")
    ) < float(np.linalg.norm(singular_cov - true_cov, ord="fro"))


def test_precision_graph_recovers_conditional_independence_network() -> None:
    rng = np.random.default_rng(1212)
    p = 5
    # Tridiagonal chain precision matrix: conditional edges only on |i - j| == 1.
    true_prec = np.eye(p, dtype=np.float64) * 2.0
    for i in range(p - 1):
        true_prec[i, i + 1] = -0.75
        true_prec[i + 1, i] = -0.75
    true_cov = np.linalg.inv(true_prec)
    samples = rng.multivariate_normal(np.zeros(p), true_cov, size=800)

    law = _physical_law("glasso-law")
    definition = PrecisionGraphDefinition(
        penalty=0.06, max_iterations=400, step_size=0.2, edge_threshold=0.05
    )
    res = fit_precision_graph(samples, definition, law, data_id="chain-returns")
    assert bool(res.valid)
    assert bool(jnp.all(res.ml_fit.valid))
    pcorr = np.asarray(res.partial_correlation)
    adj_vals = [abs(pcorr[i, i + 1]) for i in range(p - 1)]
    non_adj_vals = [abs(pcorr[i, j]) for i in range(p) for j in range(i + 2, p)]
    assert min(adj_vals) > max(non_adj_vals) + 0.15
    assert float(res.sparsity) > 0.0

    # Unconverged GraphicalLasso fit must propagate ml_fit.valid=False into PrecisionGraphResult.valid.
    unconverged_def = PrecisionGraphDefinition(
        penalty=0.06, max_iterations=2, step_size=0.08, edge_threshold=0.05
    )
    unconverged_res = fit_precision_graph(
        samples, unconverged_def, law, data_id="chain-returns-unconverged"
    )
    assert not bool(jnp.all(unconverged_res.ml_fit.valid))
    assert not bool(unconverged_res.valid)


def test_riemannian_spd_bures_wasserstein_and_grassmann_subspace_tracking() -> None:
    law = _physical_law("riemann-law")
    cov_a = jnp.asarray(
        [[2.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 1.0]], dtype=jnp.float64
    )
    cov_b = jnp.asarray(
        [[1.2, -0.3, 0.1], [-0.3, 2.4, 0.5], [0.1, 0.5, 1.8]], dtype=jnp.float64
    )

    # Single Bures–Wasserstein step preserves strict SPD and distance > 0.
    mid, dist = bures_wasserstein_covariance_step(cov_a, cov_b, step_size=0.5)
    assert float(dist) > 0.0
    assert float(jnp.min(jnp.linalg.eigvalsh(mid))) > 0.0
    assert jnp.allclose(mid, mid.T, atol=1.0e-12)

    # Tracker sequence remains strictly SPD under both metrics.
    seq = jnp.stack([cov_a, cov_b, cov_a, cov_b], axis=0)
    for metric in ("bures-wasserstein", "affine-invariant"):
        tracker = RiemannianCovarianceTracker(3, metric=metric, step_size=0.35)
        tracked, step_dists = tracker.track(cov_a, seq)
        assert tracked.shape == (4, 3, 3)
        min_evals = jax.vmap(lambda m: jnp.min(jnp.linalg.eigvalsh(m)))(tracked)
        assert bool(jnp.all(min_evals > 0.0))
        assert bool(jnp.all(step_dists >= 0.0))

        mean_res = covariance_frechet_mean(seq, law, metric=metric, iterations=12)
        assert bool(mean_res.valid)
        assert float(mean_res.residual_norm) < 1.0e-4
        assert float(jnp.min(jnp.linalg.eigvalsh(mean_res.mean.matrix))) > 0.0

    # Grassmann factor subspace tracking on smoothly rotating rank-1 dominant factor.
    angles_true = np.linspace(0.0, 0.6, 5, dtype=np.float64)
    cov_seq = []
    for theta in angles_true:
        v = np.asarray([math.cos(theta), math.sin(theta), 0.0, 0.0], dtype=np.float64)
        cov_seq.append(0.1 * np.eye(4, dtype=np.float64) + 4.0 * np.outer(v, v))
    grass_res = track_factor_subspace_grassmann(
        np.stack(cov_seq, axis=0), 1, law, step_size=1.0
    )
    assert bool(grass_res.valid)
    assert np.allclose(
        np.asarray(grass_res.geodesic_distances),
        np.diff(angles_true),
        atol=1.0e-3,
    )
    assert float(jnp.max(grass_res.projection_residuals)) < 1.0e-8


def test_correlation_vineyard_and_zigzag_regimes_detect_topological_shift() -> None:
    # 4-asset regime transition:
    # Window 0: two disconnected high-corr pairs (0,1) and (2,3) -> 2 components at d <= 0.8.
    # Window 1: 4-cycle ring (0-1-2-3-0) with weak diagonals -> H1 loop at d <= 0.85.
    # Window 2: all-correlated single cluster -> 1 component, no loop.
    c0 = np.asarray(
        [
            [1.0, 0.9, 0.0, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.9],
            [0.0, 0.0, 0.9, 1.0],
        ],
        dtype=np.float64,
    )
    c1 = np.asarray(
        [
            [1.0, 0.85, 0.0, 0.85],
            [0.85, 1.0, 0.85, 0.0],
            [0.0, 0.85, 1.0, 0.85],
            [0.85, 0.0, 0.85, 1.0],
        ],
        dtype=np.float64,
    )
    c2 = np.full((4, 4), 0.9, dtype=np.float64)
    np.fill_diagonal(c2, 1.0)
    mats = np.stack([c0, c1, c2], axis=0)
    law = _physical_law("topo-law")

    vin_res = evaluate_correlation_vineyard(mats, law, max_dimension=2)
    assert bool(vin_res.valid)
    assert vin_res.persistence_images_h0.shape[0] == 3
    assert vin_res.betti_curves_h0.shape[0] == 3
    assert vin_res.wasserstein_distances.shape == (2,)
    assert float(jnp.max(vin_res.wasserstein_distances)) > 0.1

    # Zigzag threshold 0.8 captures:
    # Window 0: b0=2, b1=0; Window 1: b0=1, b1=1 (4-cycle!); Window 2: b0=1, b1=0 (filled).
    zz_res = evaluate_zigzag_regimes(mats, 0.8, law, max_dimension=2)
    assert bool(zz_res.valid)
    betti = np.asarray(zz_res.window_betti_numbers)
    assert tuple(betti[0, :2]) == (2, 0)
    assert tuple(betti[1, :2]) == (1, 1)
    assert tuple(betti[2, :2]) == (1, 0)


def test_discrete_contagion_graph_exact_marginals_and_belief_propagation() -> None:
    fields = np.asarray([-0.4, -0.2, 0.1, -0.3], dtype=np.float64)
    edges = np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    couplings = np.asarray([0.6, 0.5, 0.7], dtype=np.float64)
    graph = DiscreteContagionGraph.from_ising(fields, edges, couplings)
    law = _physical_law("pgm-law")

    # Brute-force reference over all 2^4 = 16 states (spin s_i = 2 x_i - 1).
    scores = np.zeros((16,), dtype=np.float64)
    configs = list(itertools.product((0, 1), repeat=4))
    for idx, cfg in enumerate(configs):
        spins = np.asarray([2 * x - 1 for x in cfg], dtype=np.float64)
        score = float(np.dot(fields, spins))
        for (u, v), j_val in zip(edges, couplings, strict=True):
            score += float(j_val * spins[u] * spins[v])
        scores[idx] = score
    log_z_ref = float(np.log(np.sum(np.exp(scores))))
    probs = np.exp(scores - log_z_ref)
    marg_ref = np.zeros((4, 2), dtype=np.float64)
    for cfg, prob in zip(configs, probs, strict=True):
        for i, val in enumerate(cfg):
            marg_ref[i, val] += prob

    jt_res = infer_contagion_marginals(graph, law, method="junction-tree")
    assert bool(jt_res.valid)
    assert jt_res.exact
    assert float(jt_res.log_normalizer) == pytest.approx(log_z_ref, abs=1.0e-10)
    assert np.allclose(np.asarray(jt_res.node_marginals), marg_ref, atol=1.0e-10)

    # On a tree graph, implicit BP and standard BP match exact junction-tree marginals.
    ibp_res = infer_contagion_marginals(graph, law, method="implicit-bp")
    assert bool(ibp_res.valid)
    assert np.allclose(np.asarray(ibp_res.node_marginals), marg_ref, atol=1.0e-6)

    bp_res = infer_contagion_marginals(graph, law, method="belief-propagation")
    assert bool(bp_res.valid)
    assert np.allclose(np.asarray(bp_res.node_marginals), marg_ref, atol=1.0e-6)

    # Clamping distress evidence (state 1) on node 0 raises neighbor node 1 distress probability.
    ev = np.zeros((4, 2), dtype=np.float64)
    ev[0, 0] = -20.0
    clamped_res = infer_contagion_marginals(
        graph, law, method="junction-tree", evidence_log_potentials=ev
    )
    assert bool(clamped_res.valid)
    assert (
        float(clamped_res.node_marginals[1, 1]) > float(jt_res.node_marginals[1, 1]) + 0.1
    )


# ---------------------------------------------------------------------------
# 4. WS-10: Non-Markovian MPO Process-Tensor Memory
# ---------------------------------------------------------------------------


def test_market_process_tensor_causality_and_non_markovian_memory_lift() -> None:
    rng = np.random.default_rng(1414)

    def sample_xor_memory(length: int) -> np.ndarray:
        seq = np.zeros((length,), dtype=np.int32)
        seq[0] = rng.integers(0, 2)
        seq[1] = rng.integers(0, 2)
        for t in range(2, length):
            target = seq[t - 2] ^ seq[t - 1]
            seq[t] = target if rng.random() < 0.90 else (1 - target)
        return seq

    train_seq = sample_xor_memory(1200)
    held_out_seq = sample_xor_memory(400)
    law = _physical_law("process-tensor-law")
    spec = MarketProcessTensorSpec(
        2,
        4,
        max_bond_dimension=8,
        smoothing=1.0e-2,
        causality_tolerance=1.0e-10,
        compression_tolerance=1.0e-3,
    )
    res = fit_market_process_tensor(
        train_seq,
        spec,
        law,
        held_out_sequences=held_out_seq,
        data_id="xor-non-markovian",
    )
    assert res.candidate_only is True
    assert bool(res.valid)
    assert float(res.causality_residual) < 1.0e-10
    assert bool(res.causality_report.valid)
    assert res.causal_process is not None and bool(res.causal_process.valid)
    assert res.compression_result is not None and bool(res.compression_result.valid)
    # Non-Markovian process tensor decisively beats Markov-1 on held-out log-loss.
    assert float(res.held_out_log_loss) < float(res.markov1_baseline_log_loss) - 0.15

    # Check exact conditional predictions for all 4 two-step XOR prefixes at slot 2.
    prefixes = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    pred = predict_non_markovian_transitions(res, prefixes)
    assert bool(pred.valid)
    probs = np.asarray(pred.next_state_probabilities)
    assert probs[0, 0] > 0.80  # 0 ^ 0 = 0
    assert probs[1, 1] > 0.80  # 0 ^ 1 = 1
    assert probs[2, 1] > 0.80  # 1 ^ 0 = 1
    assert probs[3, 0] > 0.80  # 1 ^ 1 = 0

    # Verify ProcessTensorMPO projective contraction matches exact sequence probability.
    probe = np.asarray([0, 1, 1, 0], dtype=np.int32)
    mpo_prob = float(contract_sequence_probability(res, probe))
    pred_3 = predict_non_markovian_transitions(res, probe[:3])
    chain_prob = float(
        pred_3.prefix_probabilities * pred_3.next_state_probabilities[probe[3]]
    )
    assert mpo_prob == pytest.approx(chain_prob, abs=1.0e-12)

    # Pure Markov-1 sequence compresses to bond dimension <= alphabet_size.
    markov_seq = np.zeros((800,), dtype=np.int32)
    for t in range(1, 800):
        stay = 0.85 if markov_seq[t - 1] == 0 else 0.80
        markov_seq[t] = (
            markov_seq[t - 1] if rng.random() < stay else (1 - markov_seq[t - 1])
        )
    comp_spec = MarketProcessTensorSpec(
        2,
        4,
        max_bond_dimension=4,
        smoothing=1.0e-2,
        compression_tolerance=0.15,
    )
    comp_res = fit_market_process_tensor(
        markov_seq, comp_spec, law, data_id="markov1-compressible"
    )
    assert bool(comp_res.valid)
    assert float(comp_res.causality_residual) < 1.0e-10
    assert max(comp_res.bond_dimensions) <= 2


# ---------------------------------------------------------------------------
# 5. Audited Bug Regressions (Latent Dynamics, Koopman, Geometry/Topology, Process Tensor)
# ---------------------------------------------------------------------------


def test_nonlinear_sv_intraday_offset_zero_drift_std_and_time_validation() -> None:
    rng = np.random.default_rng(1515)
    steps = 80
    # Intraday volatility regime: std = 1e-4 => h_true = 2 * log(1e-4) ~= -18.42.
    # A hardcoded 1e-8 offset biases log(r^2 + offset) upward toward log(1e-8) ~= -18.42 + log(2).
    h_true = 2.0 * math.log(1.0e-4)
    returns = np.exp(0.5 * h_true) * rng.normal(size=steps)
    law = _physical_law("sv-intraday-law")

    adaptive_def = NonlinearSVDefinition(
        method="cd-gaussian",
        mean_log_vol=h_true,
        persistence=0.95,
        vol_of_vol=0.15,
        smooth=True,
        cd_method="unscented",
        log_squared_offset=None,
    )
    adaptive_fit = fit_nonlinear_stochastic_volatility(
        returns, "sv-intraday-adaptive", adaptive_def, law, key=jr.key(15)
    )
    assert bool(adaptive_fit.valid)
    assert adaptive_fit.smoothed_log_vol_mean is not None
    assert float(jnp.mean(adaptive_fit.smoothed_log_vol_mean)) == pytest.approx(
        h_true, abs=1.0
    )

    explicit_def = NonlinearSVDefinition(
        method="cd-gaussian",
        mean_log_vol=h_true,
        persistence=0.95,
        vol_of_vol=0.15,
        smooth=True,
        cd_method="unscented",
        log_squared_offset=1.0e-14,
    )
    explicit_fit = fit_nonlinear_stochastic_volatility(
        returns, "sv-intraday-explicit", explicit_def, law, key=jr.key(16)
    )
    assert bool(explicit_fit.valid)
    assert explicit_fit.smoothed_log_vol_mean is not None
    assert float(jnp.mean(explicit_fit.smoothed_log_vol_mean)) == pytest.approx(
        h_true, abs=1.0
    )
    assert explicit_def.definition_id != adaptive_def.definition_id

    # Honoring drift_innovation_std=0.0 keeps linear drift identically zero (no 1e-10 clamp).
    rbpf_zero_def = NonlinearSVDefinition(
        method="rbpf",
        mean_log_vol=-2.0,
        persistence=0.9,
        vol_of_vol=0.3,
        drift_innovation_std=0.0,
        num_particles=24,
        smooth=True,
        smoother_draws=4,
    )
    unit_returns = np.exp(-1.0) * rng.normal(size=25)
    rbpf_zero = fit_nonlinear_stochastic_volatility(
        unit_returns, "sv-zero-drift", rbpf_zero_def, law, key=jr.key(17)
    )
    assert bool(rbpf_zero.valid)
    assert rbpf_zero.filtered_drift_mean is not None
    assert rbpf_zero.smoothed_drift_mean is not None
    assert np.allclose(np.asarray(rbpf_zero.filtered_drift_mean), 0.0, atol=1.0e-12)
    assert np.allclose(np.asarray(rbpf_zero.smoothed_drift_mean), 0.0, atol=1.0e-12)

    # Non-increasing or duplicate observation times are rejected.
    bad_times = np.arange(steps, dtype=np.float64)
    bad_times[10] = bad_times[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        fit_nonlinear_stochastic_volatility(
            returns, "sv-bad-times", adaptive_def, law, key=jr.key(18), times=bad_times
        )


def test_baum_welch_discrete_invalid_symbol_handling_and_masking() -> None:
    rng = np.random.default_rng(1616)
    states = np.zeros((60,), dtype=np.int32)
    for t in range(1, 60):
        states[t] = states[t - 1] if rng.random() < 0.85 else (1 - states[t - 1])
    emis = np.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)
    obs = np.asarray([rng.choice(2, p=emis[s]) for s in states], dtype=np.int32)
    law = _physical_law("hmm-disc-valid-law")
    d_def = BaumWelchDefinition(
        2, emission_kind="discrete", num_categories=2, max_iterations=15
    )

    fit_ok = fit_baum_welch_regime_model(obs, "disc-ok", d_def, law)
    assert bool(fit_ok.valid)
    assert bool(fit_ok.monotonic)
    assert jnp.isfinite(fit_ok.final_log_likelihood)

    # Unmasked out-of-range symbols fail closed with valid=False (without crashing).
    bad_obs = obs.copy()
    bad_obs[5] = 2
    fit_bad = fit_baum_welch_regime_model(bad_obs, "disc-bad", d_def, law)
    assert not bool(fit_bad.valid)

    neg_obs = obs.copy()
    neg_obs[3] = -1
    fit_neg = fit_baum_welch_regime_model(neg_obs, "disc-neg", d_def, law)
    assert not bool(fit_neg.valid)

    # Masking out the out-of-range slot keeps the fit valid and finite.
    mask = np.ones((60,), dtype=np.bool_)
    mask[5] = False
    fit_masked = fit_baum_welch_regime_model(
        bad_obs, "disc-masked", d_def, law, valid_mask=mask
    )
    assert bool(fit_masked.valid)
    assert jnp.isfinite(fit_masked.final_log_likelihood)


def test_imm_regime_filter_default_prior_does_not_peek_at_first_measurement() -> None:
    dt = 0.25
    meas = np.asarray(
        [[10.0, -8.0], [10.2, -7.8], [10.4, -7.6], [10.6, -7.4], [10.8, -7.2]],
        dtype=np.float64,
    )
    law = _physical_law("imm-no-peek-law")
    imm_def = IMMRegimeDefinition(
        models=(
            KinematicModeSpec("cv", process_noise_std=0.1),
            KinematicModeSpec("ca", process_noise_std=0.5),
        ),
        observation_covariance=0.1 * np.eye(2, dtype=np.float64),
    )
    default_res = run_imm_regime_filter(meas, dt, "imm-default", imm_def, law)
    zero_prior_res = run_imm_regime_filter(
        meas,
        dt,
        "imm-zero-prior",
        imm_def,
        law,
        initial_mean=jnp.zeros((IMM_STATE_DIM,), dtype=jnp.float64),
    )
    assert bool(default_res.valid)
    assert np.allclose(
        np.asarray(default_res.log_likelihoods),
        np.asarray(zero_prior_res.log_likelihoods),
        atol=1.0e-12,
    )
    assert np.allclose(
        np.asarray(default_res.combined_means),
        np.asarray(zero_prior_res.combined_means),
        atol=1.0e-12,
    )


def test_koopman_edmd_lag_gt_1_and_unstable_vamp2_semantics() -> None:
    rng = np.random.default_rng(1717)
    steps = 500
    phi = 0.85
    x = np.zeros((steps, 1), dtype=np.float64)
    for t in range(1, steps):
        x[t, 0] = phi * x[t - 1, 0] + math.sqrt(1.0 - phi * phi) * rng.normal()
    law = _physical_law("edmd-lag-law")

    # Polynomial degree 1 includes the constant basis (eigenvalue 1.0); mode 1 is the
    # non-trivial AR(1) decay eigenvalue (phi at lag=1, phi^2 at lag=2).
    res_lag1 = fit_koopman_slow_modes(
        x,
        NonlinearSlowModePlan(method="edmd", lag=1, n_modes=2, polynomial_degree=1),
        law,
        data_id="ar1-lag1",
    )
    res_lag2 = fit_koopman_slow_modes(
        x,
        NonlinearSlowModePlan(method="edmd", lag=2, n_modes=2, polynomial_degree=1),
        law,
        data_id="ar1-lag2",
    )
    assert bool(res_lag1.valid) and bool(res_lag2.valid)
    lam1 = float(jnp.abs(res_lag1.eigenvalues[1]))
    lam2 = float(jnp.abs(res_lag2.eigenvalues[1]))
    assert lam1 == pytest.approx(phi, abs=0.06)
    assert lam2 == pytest.approx(phi * phi, abs=0.08)
    assert lam2 < lam1 - 0.05
    assert float(res_lag2.implied_timescales[1]) == pytest.approx(
        float(res_lag1.implied_timescales[1]), rel=0.25
    )

    # Unstable mode |lambda| > 1 must NOT be clipped into a finite VAMP-2 score.
    unstable = np.asarray([1.15**t for t in range(18)], dtype=np.float64)[:, None]
    unstable_res = fit_koopman_slow_modes(
        unstable,
        NonlinearSlowModePlan(
            method="edmd", lag=1, n_modes=1, polynomial_degree=1, regularization=1.0e-12
        ),
        law,
        data_id="unstable-edmd",
    )
    assert float(jnp.abs(unstable_res.eigenvalues[0])) > 1.05
    assert not bool(unstable_res.timescale_admissible[0])
    assert bool(jnp.isnan(unstable_res.vamp2_score))


def test_hayashi_yoshida_int64_epoch_ns_precision_and_padded_overlap_counts() -> None:
    # Realistic Unix epoch nanosecond timestamps (~1.7e18): float64 ULP is 256 ns,
    # so 1-ns interval ordering and overlap boundaries MUST remain exact int64.
    base = np.int64(1_700_000_000_000_000_000)
    capacity = 8
    values = np.zeros((2, capacity), dtype=np.float64)
    times_ns = np.zeros((2, capacity), dtype=np.int64)
    valid_mask = np.zeros((2, capacity), dtype=np.bool_)

    # Asset 0 has 4 intervals: [0, 1], [1, 2], [2, 3], [3, 4] (5 timestamps)
    values[0, :5] = [0.0, 1.0, 3.0, 6.0, 10.0]  # increments: [1, 2, 3, 4]
    times_ns[0, :5] = base + np.asarray([0, 1, 2, 3, 4], dtype=np.int64)
    valid_mask[0, :5] = True

    # Asset 1 finishes earlier with 2 intervals: [1, 2], [2, 3] (3 timestamps, 5 padded slots!)
    values[1, :3] = [0.0, 5.0, 12.0]  # increments: [5, 7]
    times_ns[1, :3] = base + np.asarray([1, 2, 3], dtype=np.int64)
    valid_mask[1, :3] = True

    law = _physical_law("hy-int64-law")
    res = estimate_hayashi_yoshida_covariance(
        values, times_ns, valid_mask, law, data_id="epoch-ns-hy"
    )
    assert bool(res.valid)
    # Exact overlaps:
    # [0,1] overlaps none; [1,2] overlaps [1,2] (2*5=10); [2,3] overlaps [2,3] (3*7=21); [3,4] overlaps none.
    # Total cov_01 = 31.0, exact overlap count = 2 (padded slots of asset 1 NOT counted!).
    assert float(res.covariance[0, 1]) == pytest.approx(31.0, abs=1.0e-12)
    assert float(res.covariance[1, 0]) == pytest.approx(31.0, abs=1.0e-12)
    assert int(res.overlap_counts[0, 1]) == 2
    assert int(res.overlap_counts[1, 0]) == 2
    assert int(res.active_interval_counts[0]) == 4
    assert int(res.active_interval_counts[1]) == 2


def test_realized_kernel_respects_missing_bar_gaps_and_padding_invariance() -> None:
    law = _physical_law("rk-gap-law")
    # Missing interior bar at index 3 must NOT stitch index 2 and index 4 into a lag-1 pair.
    returns = np.asarray([0.0, 0.0, 1.0, 999.0, 1.0, 0.0, 0.0], dtype=np.float64)
    mask = np.asarray([True, True, True, False, True, True, True], dtype=np.bool_)
    gap_res = estimate_realized_kernel(
        returns, law, valid_mask=mask, bandwidth=1, data_id="gap-rk"
    )
    assert bool(gap_res.valid)
    # Only lag-0 (1^2 + 1^2 = 2.0) and lag-1 (zero because index 3 is masked) enter H=1.
    assert float(gap_res.realized_variance) == pytest.approx(2.0, abs=1.0e-12)
    assert float(gap_res.realized_kernel) == pytest.approx(2.0, abs=1.0e-12)

    # Automatic Parzen bandwidth and estimate must be invariant to trailing padded capacity.
    rng = np.random.default_rng(1818)
    n_active = 120
    active_r = 0.01 * rng.normal(size=n_active)
    padded_r = np.zeros((2400,), dtype=np.float64)
    padded_r[:n_active] = active_r
    padded_mask = np.zeros((2400,), dtype=np.bool_)
    padded_mask[:n_active] = True

    unpadded_res = estimate_realized_kernel(
        active_r, law, bandwidth=None, max_bandwidth=32, data_id="rk-unpadded"
    )
    padded_res = estimate_realized_kernel(
        padded_r,
        law,
        valid_mask=padded_mask,
        bandwidth=None,
        max_bandwidth=32,
        data_id="rk-padded",
    )
    assert bool(unpadded_res.valid) and bool(padded_res.valid)
    assert int(padded_res.bandwidth) == int(unpadded_res.bandwidth)
    assert float(padded_res.realized_kernel) == pytest.approx(
        float(unpadded_res.realized_kernel), rel=1.0e-12, abs=1.0e-15
    )
    assert float(padded_res.noise_variance_estimate) == pytest.approx(
        float(unpadded_res.noise_variance_estimate), rel=1.0e-12, abs=1.0e-15
    )


def test_nonuniform_cross_spectrum_rejects_non_increasing_timestamps() -> None:
    law = _physical_law("spec-order-law")
    definition = NonuniformCrossSpectrumDefinition(grid_size=32, include_rkhs=False)
    t_ok = np.linspace(0.0, 2.0, 20, dtype=np.float64)
    vals = np.sin(t_ok)

    t_unsorted = t_ok.copy()
    t_unsorted[5], t_unsorted[6] = t_unsorted[6], t_unsorted[5]
    with pytest.raises(ValueError, match="strictly increasing"):
        estimate_nonuniform_cross_spectrum(t_unsorted, vals, t_ok, vals, definition, law)

    t_dup = t_ok.copy()
    t_dup[4] = t_dup[3]
    with pytest.raises(ValueError, match="strictly increasing"):
        estimate_nonuniform_cross_spectrum(t_ok, vals, t_dup, vals, definition, law)


def test_rie_demeaned_p_ge_n_and_rank_deficient_no_collapse() -> None:
    rng = np.random.default_rng(1919)
    law = _physical_law("rie-dof-law")
    rie_def = RIECleaningDefinition(preserve_trace=True, isotonic=True)

    # Case 1: Demeaned Wishart with p == N (np.cov has rank N - 1 < p, 1 zero eigenvalue).
    p_eq = 24
    n_eq = 24
    true_cov_eq = np.eye(p_eq, dtype=np.float64)
    samples_eq = rng.multivariate_normal(np.zeros(p_eq), true_cov_eq, size=n_eq)
    cov_eq = np.cov(samples_eq, rowvar=False)
    res_eq = clean_covariance_rie(
        cov_eq, n_eq, rie_def, law, demeaned=True, source_id="demeaned-p-eq-n"
    )
    assert bool(res_eq.valid)
    assert float(res_eq.concentration_ratio) == pytest.approx(p_eq / (n_eq - 1))
    assert float(jnp.min(res_eq.cleaned_eigenvalues)) > 0.2
    assert float(
        np.linalg.norm(np.asarray(res_eq.covariance.matrix) - true_cov_eq, ord="fro")
    ) < float(np.linalg.norm(cov_eq - true_cov_eq, ord="fro"))

    # Case 2: Demeaned Wishart with p > N (np.cov has rank N - 1).
    p_gt = 30
    n_gt = 20
    true_cov_gt = np.eye(p_gt, dtype=np.float64)
    samples_gt = rng.multivariate_normal(np.zeros(p_gt), true_cov_gt, size=n_gt)
    cov_gt = np.cov(samples_gt, rowvar=False)
    res_gt = clean_covariance_rie(
        cov_gt, n_gt, rie_def, law, demeaned=True, source_id="demeaned-p-gt-n"
    )
    assert bool(res_gt.valid)
    assert float(res_gt.concentration_ratio) == pytest.approx(p_gt / (n_gt - 1))
    assert float(jnp.min(res_gt.cleaned_eigenvalues)) > 0.2
    assert float(
        np.linalg.norm(np.asarray(res_gt.covariance.matrix) - true_cov_gt, ord="fro")
    ) < float(np.linalg.norm(cov_gt - true_cov_gt, ord="fro"))

    # Case 3: Truly rank-deficient matrix with p <= n_eff stays finite and positive.
    dup_samples = rng.normal(size=(40, 10))
    dup_samples[:, -1] = dup_samples[:, 0]
    rank_def_cov = np.cov(dup_samples, rowvar=False)
    res_rd = clean_covariance_rie(
        rank_def_cov, 40, rie_def, law, demeaned=True, source_id="rank-deficient"
    )
    assert bool(res_rd.valid)
    assert bool(jnp.all(jnp.isfinite(res_rd.cleaned_eigenvalues)))
    assert float(jnp.min(res_rd.cleaned_eigenvalues)) >= rie_def.eigenvalue_floor

    # Case 4: n_eff < 1 fails closed with ValueError.
    with pytest.raises(ValueError, match="effective degree of freedom"):
        clean_covariance_rie(np.eye(3, dtype=np.float64), 1, rie_def, law, demeaned=True)


def test_grassmann_multi_rank_partial_step_invalid_propagation_and_topology_finiteness() -> (
    None
):
    law = _physical_law("grassmann-reg-law")
    # Rank-2 subspace rotating in two orthogonal 2D planes by distinct angles (0.3, 0.5).
    theta1, theta2 = 0.3, 0.5
    u0 = np.zeros((4, 2), dtype=np.float64)
    u0[0, 0] = 1.0
    u0[2, 1] = 1.0
    u1 = np.zeros((4, 2), dtype=np.float64)
    u1[0, 0], u1[1, 0] = math.cos(theta1), math.sin(theta1)
    u1[2, 1], u1[3, 1] = math.cos(theta2), math.sin(theta2)
    cov0 = 0.1 * np.eye(4, dtype=np.float64) + 5.0 * (u0 @ u0.T)
    cov1 = 0.1 * np.eye(4, dtype=np.float64) + 5.0 * (u1 @ u1.T)

    step = 0.4
    grass = track_factor_subspace_grassmann(
        np.stack([cov0, cov1], axis=0), 2, law, step_size=step
    )
    expected_dist = step * math.hypot(theta1, theta2)
    assert bool(grass.valid)
    assert float(grass.geodesic_distances[0]) == pytest.approx(expected_dist, abs=1.0e-10)
    assert float(jnp.max(grass.projection_residuals)) < 1.0e-12

    # Non-finite matrix propagates valid=False via HermitianSpectrum.valid.
    bad_cov1 = cov1.copy()
    bad_cov1[0, 1] = np.nan
    bad_cov1[1, 0] = np.nan
    bad_grass = track_factor_subspace_grassmann(
        np.stack([cov0, bad_cov1], axis=0), 2, law, step_size=1.0
    )
    assert not bool(bad_grass.valid)

    # Correlation vineyard and zigzag refuse non-finite correlation matrices.
    c_nan = np.eye(3, dtype=np.float64)[None, :, :].copy()
    c_nan[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_correlation_vineyard(c_nan, law)
    with pytest.raises(ValueError, match="finite"):
        evaluate_zigzag_regimes(c_nan, 0.5, law)

    # Missing node in junction-tree cliques fails explicitly instead of uniform 1/K fallback.
    from phydrax.finance.econometrics._geometry_topology import (
        _node_marginals_from_junction_tree,
    )
    from phydrax.pgm import JunctionTreeResult

    small_graph = DiscreteContagionGraph.from_ising(
        np.asarray([0.1, -0.1], dtype=np.float64),
        np.asarray([[0, 1]], dtype=np.int32),
        np.asarray([0.4], dtype=np.float64),
    )
    jt_2node = infer_contagion_marginals(small_graph, law, method="junction-tree").backend
    assert isinstance(jt_2node, JunctionTreeResult)
    with pytest.raises(
        ValueError, match="absent from all calibrated junction-tree cliques"
    ):
        _node_marginals_from_junction_tree(jt_2node, 3, 2)


def test_process_tensor_markov1_no_double_counting_and_vectorized_lumping() -> None:
    law = _physical_law("pt-reg-law")
    # Short 1D sequence with memory_length=5: verify Markov-1 log-loss uses exact
    # non-overlapping single-counted bigrams (len(seq) - 1 transitions), NOT (L-1)x copies.
    train_seq = np.asarray([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1], dtype=np.int32)
    held_out = np.asarray([0, 0, 1, 0, 1, 1, 0, 0], dtype=np.int32)
    smoothing = 0.5
    spec = MarketProcessTensorSpec(
        2,
        5,
        max_bond_dimension=4,
        smoothing=smoothing,
        compression_tolerance=1.0e-3,
    )
    res = fit_market_process_tensor(
        train_seq, spec, law, held_out_sequences=held_out, data_id="pt-bigram-exact"
    )
    assert bool(res.valid)

    # Independent hand reference of Markov-1 bigram log-loss trained on exact non-overlapping
    # transitions (len(train_seq) - 1) and evaluated on the aligned terminal window transitions.
    counts = np.full((2, 2), smoothing, dtype=np.float64)
    for prev_s, next_s in zip(train_seq[:-1], train_seq[1:], strict=True):
        counts[prev_s, next_s] += 1.0
    probs = counts / np.sum(counts, axis=1, keepdims=True)
    eval_start = spec.memory_length - 2
    expected_ll = -float(
        np.mean(
            [
                math.log(probs[prev_s, next_s])
                for prev_s, next_s in zip(
                    held_out[eval_start:-1], held_out[eval_start + 1 :], strict=True
                )
            ]
        )
    )
    # Confirm this differs from what (L-1)x double-counted sliding-window bigrams would yield.
    windows_train = np.lib.stride_tricks.sliding_window_view(
        train_seq, spec.memory_length
    )
    double_counts = np.full((2, 2), smoothing, dtype=np.float64)
    for prev_s, next_s in zip(
        windows_train[:, :-1].reshape(-1),
        windows_train[:, 1:].reshape(-1),
        strict=True,
    ):
        double_counts[prev_s, next_s] += 1.0
    double_probs = double_counts / np.sum(double_counts, axis=1, keepdims=True)
    double_ll = -float(
        np.mean(
            [
                math.log(double_probs[prev_s, next_s])
                for prev_s, next_s in zip(
                    held_out[eval_start:-1], held_out[eval_start + 1 :], strict=True
                )
            ]
        )
    )
    assert abs(expected_ll - double_ll) > 1.0e-3
    assert float(res.markov1_baseline_log_loss) == pytest.approx(expected_ll, abs=1.0e-10)

    # Larger alphabet/memory Markov-1 sequence exercises vectorized predictive-state lumping.
    rng = np.random.default_rng(2020)
    trans3 = np.asarray(
        [[0.75, 0.15, 0.10], [0.10, 0.75, 0.15], [0.15, 0.10, 0.75]], dtype=np.float64
    )
    seq3 = np.zeros((2500,), dtype=np.int32)
    for t in range(1, 2500):
        seq3[t] = rng.choice(3, p=trans3[seq3[t - 1]])
    spec3 = MarketProcessTensorSpec(
        3,
        4,
        max_bond_dimension=6,
        smoothing=1.0e-2,
        compression_tolerance=0.25,
    )
    res3 = fit_market_process_tensor(seq3, spec3, law, data_id="pt-3state-lump")
    assert bool(res3.valid)
    assert float(res3.causality_residual) < 1.0e-10
    assert max(res3.bond_dimensions) <= 4
