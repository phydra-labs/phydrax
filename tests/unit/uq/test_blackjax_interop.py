#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib.util
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _gaussian_problem() -> tuple[phx.uq.PosteriorProblem, jax.Array, jax.Array]:
    mean = jnp.asarray([0.6, -0.4], dtype=jnp.float64)
    precision = jnp.asarray([[2.5, 0.4], [0.4, 1.8]], dtype=jnp.float64)
    covariance = jnp.linalg.inv(precision)
    space = phx.uq.ParameterSpace(
        jnp.zeros((2,), dtype=jnp.float64),
        log_prior=lambda _: jnp.zeros((), dtype=jnp.float64),
    )
    problem = phx.uq.PosteriorProblem(
        space,
        lambda value: -0.5 * (value - mean) @ precision @ (value - mean),
    )
    return problem, mean, covariance


def test_blackjax_kernel_raises_clean_import_error_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_find_spec = importlib.util.find_spec

    def hide_blackjax(name: str, package: str | None = None) -> Any:
        if name == "blackjax":
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", hide_blackjax)
    with pytest.raises(
        ImportError,
        match=r"optional 'uq' dependency extra.*pip install phydrax\[uq\]",
    ):
        phx.uq.BlackJAXKernel(lambda *args, **kwargs: None, step_size=0.1)


def test_blackjax_kernel_with_mala_and_sample_kernel() -> None:
    blackjax = pytest.importorskip("blackjax")
    problem, mean, covariance = _gaussian_problem()
    kernel = phx.uq.BlackJAXKernel(
        blackjax.mala,
        step_size=jnp.asarray(0.15, dtype=jnp.float64),
    )

    assert isinstance(kernel, phx.uq.AbstractMCMCTransitionKernel)
    assert kernel.kernel_id == "blackjax:mala"
    assert not kernel.requires_init_key
    assert "step_size" in kernel.dynamic_parameters
    assert "step_size" not in kernel.parameters

    result = phx.uq.sample_kernel(
        problem,
        kernel,
        key=jr.key(11),
        num_chains=2,
        num_warmup=150,
        num_samples=600,
        chain_method="vectorized",
    )

    assert isinstance(result, phx.uq.MCMCResult)
    assert result.algorithm == "blackjax:mala"
    assert result.samples.shape == (2, 600, 2)
    assert result.log_density.shape == (2, 600)
    assert result.acceptance_rate.shape == (2, 600)
    assert bool(jnp.all(jnp.isfinite(result.log_density)))
    assert bool(jnp.all(jnp.isfinite(result.acceptance_rate)))
    assert float(result.diagnostics.max_rhat) < 1.05
    assert jnp.allclose(jnp.mean(result.samples, axis=(0, 1)), mean, atol=0.12)
    flat = result.samples.reshape((-1, 2))
    assert jnp.allclose(jnp.cov(flat, rowvar=False), covariance, atol=0.15)


def test_blackjax_kernel_with_nuts_and_dynamic_parameter_updates() -> None:
    blackjax = pytest.importorskip("blackjax")
    problem, mean, _ = _gaussian_problem()
    kernel = phx.uq.BlackJAXKernel(
        blackjax.nuts,
        step_size=jnp.asarray(0.25, dtype=jnp.float64),
        inverse_mass_matrix=jnp.ones((2,), dtype=jnp.float64),
        max_num_doublings=6,
    )

    assert kernel.kernel_id == "blackjax:nuts"
    assert set(kernel.dynamic_parameters) == {"step_size", "inverse_mass_matrix"}
    assert dict(kernel.parameters) == {"max_num_doublings": 6}

    # Dynamic parameter update via eqx.tree_at preserves PyTree structure & JIT compatibility.
    updated_kernel = eqx.tree_at(
        lambda k: k.dynamic_parameters["step_size"],
        kernel,
        jnp.asarray(0.12, dtype=jnp.float64),
    )
    assert float(updated_kernel.dynamic_parameters["step_size"]) == pytest.approx(0.12)

    @eqx.filter_jit
    def one_step(
        k: phx.uq.BlackJAXKernel, key: jax.Array, state: Any
    ) -> tuple[Any, phx.uq.MCMCTransitionEvidence]:
        return k.step(key, state, problem.log_density)

    init_state = kernel.init(problem.initial_position, problem.log_density)
    state_a, evidence_a = one_step(kernel, jr.key(21), init_state)
    state_b, evidence_b = one_step(updated_kernel, jr.key(21), init_state)

    assert isinstance(evidence_a, phx.uq.MCMCTransitionEvidence)
    assert isinstance(evidence_b, phx.uq.MCMCTransitionEvidence)
    assert bool(jnp.isfinite(evidence_a.energy))
    assert int(evidence_a.num_integration_steps) >= 1
    assert int(evidence_a.num_trajectory_expansions) >= 1
    assert not jnp.allclose(kernel.position(state_a), updated_kernel.position(state_b))

    result = phx.uq.sample_kernel(
        problem,
        updated_kernel,
        key=jr.key(22),
        num_chains=2,
        num_warmup=40,
        num_samples=200,
        chain_method="sequential",
    )
    assert result.samples.shape == (2, 200, 2)
    assert float(result.diagnostics.max_rhat) < 1.05
    assert jnp.allclose(jnp.mean(result.samples, axis=(0, 1)), mean, atol=0.15)


def test_blackjax_kernel_custom_info_adapter_and_position_extractor() -> None:
    blackjax = pytest.importorskip("blackjax")
    problem, _, _ = _gaussian_problem()

    def custom_adapter(state: Any, info: Any) -> phx.uq.MCMCTransitionEvidence:
        return phx.uq.MCMCTransitionEvidence(
            acceptance_rate=info.acceptance_rate,
            divergent=False,
            energy=-state.logdensity,
            num_integration_steps=2,
            num_trajectory_expansions=0,
            log_density=state.logdensity,
        )

    kernel = phx.uq.BlackJAXKernel(
        blackjax.mala,
        name="custom-mala",
        step_size=0.1,
        info_adapter=custom_adapter,
        position_extractor=lambda state: state.position,
    )
    assert kernel.kernel_id == "blackjax:custom-mala"
    state = kernel.init(problem.initial_position, problem.log_density)
    next_state, evidence = kernel.step(jr.key(31), state, problem.log_density)
    assert int(evidence.num_integration_steps) == 2
    assert jnp.allclose(evidence.energy, -evidence.log_density)
    assert kernel.position(next_state).shape == (2,)


def test_blackjax_keyed_kernel_preserves_invalid_transition_evidence() -> None:
    blackjax = pytest.importorskip("blackjax")
    kernel = phx.uq.BlackJAXKernel(blackjax.mclmc, step_size=0.2, L=1.0)

    def log_density(position: jax.Array) -> jax.Array:
        return jnp.where(
            jnp.linalg.norm(position) < 1e-8, -jnp.vdot(position, position), jnp.nan
        )

    position = jnp.zeros(2)
    with pytest.raises(ValueError, match="requires a PRNG key"):
        kernel.init(position, log_density)
    state = kernel.init(position, log_density, key=jr.key(4))
    next_state, evidence = kernel.step(jr.key(5), state, log_density)

    assert jnp.array_equal(kernel.position(next_state), position)
    assert bool(evidence.divergent)
    assert jnp.isfinite(evidence.log_density)
