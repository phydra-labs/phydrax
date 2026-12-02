#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jax import Array

from phydrax.uq._chain_diagnostics import (
    effective_sample_size,
    ess_bulk,
    ess_tail,
    potential_scale_reduction,
    rhat,
)


def _simulate_ar1(key: Array, *, num_chains: int, num_draws: int, phi: float) -> Array:
    """Draw stationary unit-variance AR(1) chains with autocorrelation ``phi``."""
    innovations = jr.normal(key, (num_chains, num_draws), dtype=jnp.float64)
    scale = jnp.sqrt(jnp.asarray(1.0 - phi * phi, dtype=jnp.float64))
    phi_arr = jnp.asarray(phi, dtype=jnp.float64)

    def one_chain(noise: Array) -> Array:
        def step(prev: Array, eps: Array) -> tuple[Array, Array]:
            nxt = phi_arr * prev + scale * eps
            return nxt, nxt

        _, draws = jax.lax.scan(step, noise[0], noise[1:])
        return jnp.concatenate((noise[:1], draws), axis=0)

    return jax.vmap(one_chain)(innovations)


def test_analytical_ar1_ess_matches_theoretical_autocorrelation_time() -> None:
    num_chains = 4
    num_draws = 4000
    phi = 0.7
    chains = _simulate_ar1(
        jr.key(101), num_chains=num_chains, num_draws=num_draws, phi=phi
    )
    expected_ess = num_chains * num_draws * (1.0 - phi) / (1.0 + phi)

    raw_ess = effective_sample_size(chains)
    bulk = ess_bulk(chains)
    tail = ess_tail(chains, prob=0.90)

    assert raw_ess.shape == ()
    assert bulk.shape == ()
    assert tail.shape == ()
    assert float(raw_ess) == pytest.approx(expected_ess, rel=0.15)
    assert float(bulk) == pytest.approx(expected_ess, rel=0.15)
    assert float(tail) > 0.25 * expected_ess
    assert float(rhat(chains)) < 1.01


def test_split_rhat_distinguishes_convergence_from_mean_and_scale_divergence() -> None:
    stationary = jr.normal(jr.key(202), (4, 1000, 2), dtype=jnp.float64)
    converged_rhat = rhat(stationary)
    assert converged_rhat.shape == (2,)
    assert jnp.all(converged_rhat < 1.01)

    # Shifted chain means fail split-R-hat strongly.
    shifts = jnp.asarray([0.0, 2.0, -2.0, 4.0], dtype=jnp.float64)[:, None]
    mean_diverged = stationary[:, :, 0] + shifts
    assert float(rhat(mean_diverged)) > 1.5

    # Equal-mean chains with different scales are caught by the folded split-R-hat.
    scales = jnp.asarray([0.2, 0.2, 5.0, 5.0], dtype=jnp.float64)[:, None]
    scale_diverged = stationary[:, :, 1] * scales
    assert float(rhat(scale_diverged)) > 1.2

    # Within-chain non-stationary drift is caught by chain splitting.
    trend = jnp.linspace(-3.0, 3.0, 1000, dtype=jnp.float64)[None, :]
    drifting = jr.normal(jr.key(203), (4, 1000), dtype=jnp.float64) * 0.2 + trend
    assert float(rhat(drifting)) > 1.5


def test_constant_chains_report_nan_rhat_and_zero_ess() -> None:
    constant = jnp.full((4, 64, 3), 3.5, dtype=jnp.float64)

    rhat_vals = rhat(constant)
    bulk_vals = ess_bulk(constant)
    tail_vals = ess_tail(constant)

    assert rhat_vals.shape == (3,)
    assert bulk_vals.shape == (3,)
    assert tail_vals.shape == (3,)
    assert bool(jnp.all(jnp.isnan(rhat_vals)))
    assert jnp.array_equal(bulk_vals, jnp.zeros((3,), dtype=jnp.float64))
    assert jnp.array_equal(tail_vals, jnp.zeros((3,), dtype=jnp.float64))


def test_odd_draw_counts_split_at_midpoint_and_preserve_shapes() -> None:
    odd_draws = jr.normal(jr.key(303), (4, 101, 2), dtype=jnp.float64)
    odd_draws = odd_draws.at[:, 50, :].set(1000.0)
    even_without_midpoint = jnp.concatenate(
        (odd_draws[:, :50], odd_draws[:, 51:]), axis=1
    )

    assert jnp.array_equal(rhat(odd_draws), rhat(even_without_midpoint))
    assert jnp.array_equal(ess_bulk(odd_draws), ess_bulk(even_without_midpoint))
    assert jnp.array_equal(ess_tail(odd_draws), ess_tail(even_without_midpoint))

    minimal_odd = jr.normal(jr.key(304), (2, 5, 1), dtype=jnp.float64)
    assert rhat(minimal_odd).shape == (1,)
    assert ess_bulk(minimal_odd).shape == (1,)
    assert ess_tail(minimal_odd).shape == (1,)
    assert bool(jnp.all(jnp.isfinite(ess_bulk(minimal_odd))))


def test_axis_transposition_nan_isolation_and_input_validation() -> None:
    draws = jr.normal(jr.key(404), (4, 128, 2), dtype=jnp.float64)
    transposed = jnp.transpose(draws, (2, 1, 0))
    assert jnp.allclose(
        rhat(transposed, chain_axis=2, sample_axis=1),
        rhat(draws),
    )
    assert jnp.allclose(
        ess_bulk(transposed, chain_axis=2, sample_axis=1),
        ess_bulk(draws),
    )
    assert jnp.allclose(
        ess_tail(transposed, chain_axis=2, sample_axis=1),
        ess_tail(draws),
    )

    contaminated = draws.at[0, 10, 0].set(jnp.nan)
    assert bool(jnp.isnan(rhat(contaminated)[0]))
    assert bool(jnp.isfinite(rhat(contaminated)[1]))
    assert bool(jnp.isnan(ess_bulk(contaminated)[0]))
    assert bool(jnp.isfinite(ess_bulk(contaminated)[1]))
    assert bool(jnp.isnan(ess_tail(contaminated)[0]))
    assert bool(jnp.isfinite(ess_tail(contaminated)[1]))

    with pytest.raises(ValueError, match="at least two chains"):
        potential_scale_reduction(jnp.zeros((1, 10), dtype=jnp.float64))
    with pytest.raises(ValueError, match="at least two chains and four draws"):
        rhat(jnp.zeros((2, 3), dtype=jnp.float64))
    with pytest.raises(ValueError, match="prob"):
        ess_tail(draws, prob=1.0)
    with pytest.raises(ValueError, match="in range"):
        rhat(draws, chain_axis=3)


def test_folded_constant_does_not_hide_separation_or_nonfinite_input() -> None:
    separated = jnp.broadcast_to(jnp.array([[-1.0], [1.0]]), (2, 20))
    assert float(rhat(separated)) == jnp.inf
    # The independent sample units are the chains, not their identical draws.
    assert float(ess_bulk(separated)) == pytest.approx(40.0 / 19.0)

    finite = jr.normal(jr.key(33), (2, 21))
    # Even an infinite middle draw (which is not ranked) invalidates diagnostics.
    bad = finite.at[1, 10].set(jnp.inf)
    for diagnostic in (
        potential_scale_reduction,
        rhat,
        effective_sample_size,
        ess_bulk,
        ess_tail,
    ):
        assert bool(jnp.isnan(diagnostic(bad)))
