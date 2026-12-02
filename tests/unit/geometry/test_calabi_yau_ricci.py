#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.geometry.complex import evaluate_calabi_yau_ricci, KahlerMetricJet


def _jet() -> KahlerMetricJet:
    metric = np.asarray(
        [
            [[2.0, 0.3j], [-0.3j, 1.0]],
            [[1.0, 0.15], [0.15, 3.0]],
            [[3.0, 0.2 - 0.1j], [0.2 + 0.1j, 2.0]],
        ],
        dtype=np.complex128,
    )
    rng = np.random.default_rng(61)
    first = 0.1 * (rng.normal(size=(3, 2, 2, 2)) + 1j * rng.normal(size=(3, 2, 2, 2)))
    second = first.conj().swapaxes(-1, -2)
    mixed = 0.05 * rng.normal(size=(3, 2, 2, 2, 2))
    return KahlerMetricJet(metric, first, second, mixed, ("first", "second", "third"))


def _reference(
    jet: KahlerMetricJet, metric: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    holo = np.linalg.solve(metric[:, None], np.asarray(jet.holomorphic_derivative))
    anti = np.linalg.solve(metric[:, None], np.asarray(jet.antiholomorphic_derivative))
    mixed = np.linalg.solve(metric[:, None, None], np.asarray(jet.mixed_derivative))
    ricci = -np.trace(mixed, axis1=-2, axis2=-1) + np.einsum("sbjk,sakj->sab", anti, holo)
    scalar = np.trace(np.linalg.solve(metric, ricci), axis1=-2, axis2=-1).real
    return ricci, scalar


def test_batched_complex_ricci_and_reverse_metric_sensitivity() -> None:
    jet = _jet()
    metric = np.asarray(jet.metric)
    reference_tensors, reference_scalars = _reference(jet, metric)
    evidence = evaluate_calabi_yau_ricci(jet, maximum_ricci_norm=1.0)
    assert bool(evidence.accepted)
    np.testing.assert_allclose(
        evidence.ricci_tensors, reference_tensors, rtol=2e-13, atol=2e-14
    )
    np.testing.assert_allclose(
        evidence.scalar_curvatures, reference_scalars, rtol=2e-13, atol=2e-14
    )

    perturbation = np.asarray([[0.15, -0.2j], [0.2j, -0.1]], dtype=np.complex128)
    weights = np.asarray([1.0, -0.4, 0.6], dtype=np.float64)

    def weighted_curvature(scale: Array, /) -> Array:
        shifted = eqx.tree_at(
            lambda value: value.metric, jet, jet.metric + scale * perturbation
        )
        scalars = evaluate_calabi_yau_ricci(
            shifted, maximum_ricci_norm=1.0
        ).scalar_curvatures
        return jnp.asarray(weights) @ scalars

    step = 1e-5
    plus = _reference(jet, metric + step * perturbation)[1]
    minus = _reference(jet, metric - step * perturbation)[1]
    expected = weights @ (plus - minus) / (2.0 * step)
    derivative = jax.grad(weighted_curvature)(jnp.asarray(0.0, dtype=jnp.float64))
    np.testing.assert_allclose(derivative, expected, rtol=3e-8, atol=1e-10)


def test_one_singular_sample_refuses_ricci_evidence_for_the_batch() -> None:
    jet = _jet()
    metric = jet.metric.at[1].set(jnp.zeros((2, 2), dtype=jnp.complex128))
    jet = eqx.tree_at(lambda value: value.metric, jet, metric)
    evidence = evaluate_calabi_yau_ricci(jet, maximum_ricci_norm=1.0)
    assert not bool(evidence.finite)
    assert not bool(evidence.positive)
    assert not bool(evidence.accepted)


@pytest.mark.parametrize(
    "samples,dimension", [(0, 2), (3, 0)], ids=["no-samples", "no-metric"]
)
def test_empty_ricci_axes_are_rejected(samples: int, dimension: int) -> None:
    jet = KahlerMetricJet(
        np.zeros((samples,) + (dimension,) * 2, dtype=np.complex128),
        np.zeros((samples,) + (dimension,) * 3, dtype=np.complex128),
        np.zeros((samples,) + (dimension,) * 3, dtype=np.complex128),
        np.zeros((samples,) + (dimension,) * 4, dtype=np.complex128),
        tuple(f"sample-{i}" for i in range(samples)),
    )
    with pytest.raises(ValueError, match="nonempty sample and metric dimensions"):
        evaluate_calabi_yau_ricci(jet, maximum_ricci_norm=1.0)
