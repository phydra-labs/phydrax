from typing import Any

import jax
import jax.numpy as jnp
import pytest

import phydrax as phx
from phydrax.terms._transport_learning import audit_transport_map
from phydrax.transport._gaussian_mixture import (
    gaussian_mixture_transport_problem,
    solve_gaussian_mixture_transport,
)
from phydrax.transport._gromov import gromov_wasserstein_problem, GromovWasserstein


def _weighted(points: Any, probabilities: Any, name: Any) -> Any:
    return phx.integration.weighted(
        jnp.asarray(points, dtype="float64"),
        jnp.log(jnp.asarray(probabilities, dtype="float64")),
        normalized=True,
        independent=False,
        sample_axes=0,
        provenance=name,
    )


def test_gromov_wasserstein_is_small_for_isometric_relabeling() -> None:
    source = _weighted([[0.0], [1.0]], [0.5, 0.5], "gw-source")
    target = _weighted([[1.0], [0.0]], [0.5, 0.5], "gw-target")
    relation = jnp.asarray([[0.0, 1.0], [1.0, 0.0]])
    problem = gromov_wasserstein_problem(
        source,
        target,
        source_relation=relation,
        target_relation=relation,
    )
    result = GromovWasserstein(
        1.0e-3,
        max_outer_iterations=8,
        tolerance=1.0e-5,
    )(problem)

    assert result.approximation_kind == "finite-entropic-gw-local-solve"
    assert result.coupling.shape == (2, 2)
    assert result.objective < 1.0e-3
    assert jnp.all(jnp.isfinite(result.objective_history))


def test_gromov_rejects_non_symmetric_relational_costs() -> None:
    target = _weighted([[0.0], [1.0]], [0.5, 0.5], "invalid-gw")
    with pytest.raises(ValueError, match="symmetric"):
        gromov_wasserstein_problem(
            target,
            target,
            source_relation=jnp.asarray([[0.0, 1.0], [0.0, 0.0]]),
            target_relation=jnp.asarray([[0.0, 1.0], [1.0, 0.0]]),
        )


def test_fused_gromov_alpha_zero_uses_declared_feature_cost() -> None:
    source = _weighted([[0.0], [1.0]], [0.5, 0.5], "fgw-source")
    target = _weighted([[0.0], [2.0]], [0.5, 0.5], "fgw-target")
    relation = jnp.asarray([[0.0, 1.0], [1.0, 0.0]])
    feature = jnp.asarray([[0.0, 4.0], [1.0, 1.0]])
    problem = gromov_wasserstein_problem(
        source,
        target,
        source_relation=relation,
        target_relation=2.0 * relation,
        feature_cost=feature,
        alpha=0.0,
    )
    result = GromovWasserstein(1.0e-3, max_outer_iterations=4)(problem)

    assert jnp.allclose(
        result.objective,
        jnp.sum(result.coupling * feature),
        atol=1.0e-6,
    )


def test_single_gaussian_mixture_transport_matches_analytic_w2() -> None:
    problem = gaussian_mixture_transport_problem(
        _single_gaussian(0.0, 1.0),
        _single_gaussian(2.0, 4.0),
    )
    result = solve_gaussian_mixture_transport(
        problem,
        phx.transport.Sinkhorn(0.05, max_iterations=64),
    )

    assert result.approximation_kind == "exact-single-gaussian-w2"
    assert jnp.allclose(result.objective, 5.0, atol=1.0e-6)
    assert jnp.allclose(result.coupling, jnp.ones((1, 1)))


def _single_gaussian(mean: Any, variance: Any) -> Any:
    covariance = jnp.asarray([[[variance]]])
    return phx.ml.mixture.GaussianMixtureModel(
        jnp.asarray([1.0]),
        jnp.asarray([[mean]]),
        covariance,
        jnp.asarray([[[1.0 / variance]]]),
        jnp.asarray([jnp.log(variance)]),
        covariance_type="full",
    )


def test_learned_transport_audit_has_jit_and_gradient_contract() -> None:
    represented_cost = lambda value: (
        audit_transport_map(
            value,
            jnp.asarray(0.02),
            jnp.asarray(0.01),
            full_finite_pairs=True,
        ).represented_cost
    )
    compiled = jax.jit(represented_cost)(jnp.asarray(1.3))
    derivative = jax.grad(represented_cost)(jnp.asarray(1.3))
    audit = audit_transport_map(1.3, 0.02, 0.01, full_finite_pairs=True)

    assert jnp.allclose(compiled, 1.3)
    assert jnp.allclose(derivative, 1.0)
    assert audit.valid
    assert audit.semantics == "finite-dual-audit"


def _full_gmm(
    weights: jax.Array,
    means: jax.Array,
    covariances: jax.Array,
) -> phx.ml.mixture.GaussianMixtureModel:
    precisions = jnp.linalg.inv(covariances)
    _, log_dets = jnp.linalg.slogdet(covariances)
    return phx.ml.mixture.GaussianMixtureModel(
        weights,
        means,
        covariances,
        precisions,
        log_dets,
        covariance_type="full",
    )


@pytest.mark.strict_jax
def test_gaussian_mixture_transport_float32_and_mixed_dtypes() -> None:
    means_f32 = jnp.asarray(
        [[0.0, 0.5, -0.2], [1.2, -0.4, 0.8], [-0.9, 1.1, 0.3]],
        dtype=jnp.float32,
    )
    covs_f32 = jnp.asarray(
        [
            [[1.4, 0.2, -0.1], [0.2, 0.9, 0.15], [-0.1, 0.15, 1.1]],
            [[0.8, -0.25, 0.1], [-0.25, 1.3, -0.05], [0.1, -0.05, 0.7]],
            [[1.1, 0.1, 0.3], [0.1, 1.5, -0.2], [0.3, -0.2, 1.2]],
        ],
        dtype=jnp.float32,
    )
    weights_f32 = jnp.asarray([0.25, 0.45, 0.30], dtype=jnp.float32)
    gmm_f32 = _full_gmm(weights_f32, means_f32, covs_f32)

    # Float32 self-transport: trace-scaled roundoff guard keeps diagonal costs valid and zero.
    self_problem = gaussian_mixture_transport_problem(gmm_f32, gmm_f32)
    assert self_problem.component_costs.shape == (3, 3)
    assert self_problem.component_costs.dtype == jnp.dtype(jnp.float32)
    assert bool(jnp.all(self_problem.component_valid))
    assert jnp.allclose(
        jnp.diag(self_problem.component_costs),
        jnp.zeros((3,), dtype=jnp.float32),
        atol=1e-5,
    )
    solver = phx.transport.Sinkhorn(0.05, max_iterations=128)
    self_result = solve_gaussian_mixture_transport(self_problem, solver)
    assert bool(self_result.valid)
    assert self_result.approximation_kind == "gaussian-component-coupling-upper-bound"
    assert float(self_result.objective) < 1e-3

    # Mixed float32 source and float64 target promote cleanly and agree with direct BW cost.
    means_f64 = jnp.asarray(
        [[0.4, -0.1, 0.5], [-0.6, 0.9, -0.3]],
        dtype=jnp.float64,
    )
    covs_f64 = jnp.asarray(
        [
            [[1.2, 0.15, 0.0], [0.15, 1.0, -0.1], [0.0, -0.1, 0.95]],
            [[0.9, -0.1, 0.2], [-0.1, 1.4, 0.05], [0.2, 0.05, 1.15]],
        ],
        dtype=jnp.float64,
    )
    weights_f64 = jnp.asarray([0.4, 0.6], dtype=jnp.float64)
    gmm_f64 = _full_gmm(weights_f64, means_f64, covs_f64)

    mixed_problem = gaussian_mixture_transport_problem(gmm_f32, gmm_f64)
    assert mixed_problem.component_costs.shape == (3, 2)
    assert mixed_problem.component_costs.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(mixed_problem.component_valid))

    for i in range(3):
        for j in range(2):
            bw_sq, bw_ok = phx.metrix.bures_wasserstein_squared_distance(
                covs_f32[i], covs_f64[j]
            )
            assert bool(bw_ok)
            mean_sq = jnp.sum((means_f32[i].astype(jnp.float64) - means_f64[j]) ** 2)
            assert jnp.allclose(
                mixed_problem.component_costs[i, j],
                mean_sq + bw_sq,
                rtol=1e-12,
                atol=1e-12,
            )

    mixed_solver = phx.transport.Sinkhorn(0.2, max_iterations=512)
    mixed_result = solve_gaussian_mixture_transport(mixed_problem, mixed_solver)
    assert bool(mixed_result.valid)
    assert bool(jnp.isfinite(mixed_result.objective))

    # Both problem construction and solve work cleanly under jax.jit.
    jitted_objective = jax.jit(
        lambda src, dst: (
            solve_gaussian_mixture_transport(
                gaussian_mixture_transport_problem(src, dst), mixed_solver
            ).objective
        )
    )(gmm_f32, gmm_f64)
    assert jnp.allclose(jitted_objective, mixed_result.objective, rtol=1e-12, atol=1e-12)

    # Validation refusals on mass_tolerance.
    with pytest.raises(TypeError, match="finite real number"):
        gaussian_mixture_transport_problem(
            gmm_f32,
            gmm_f64,
            mass_tolerance="bad",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="nonnegative"):
        gaussian_mixture_transport_problem(gmm_f32, gmm_f64, mass_tolerance=-1.0)

    # Non-PSD component covariance raises ValueError eagerly and fails under jax.jit.
    bad_covs = jnp.asarray([[[1.0, 0.0], [0.0, -0.5]]], dtype=jnp.float64)
    bad_gmm = phx.ml.mixture.GaussianMixtureModel(
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        bad_covs,
        jnp.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        covariance_type="full",
    )
    good_2d = _full_gmm(
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=jnp.float64),
    )
    bad_problem = gaussian_mixture_transport_problem(bad_gmm, good_2d)
    assert not bool(jnp.all(bad_problem.component_valid))
    with pytest.raises(ValueError, match="not PSD"):
        solve_gaussian_mixture_transport(bad_problem, solver)
    with pytest.raises(Exception, match="not PSD"):
        jax.jit(lambda prob: solve_gaussian_mixture_transport(prob, solver).objective)(
            bad_problem
        )
