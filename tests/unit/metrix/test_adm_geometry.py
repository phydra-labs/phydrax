#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from math import pi
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.ein as ein


def _chart(name: Any = "adm_spacetime") -> Any:
    return phx.metrix.CoordinateChart(name, ("t", "x", "y", "z"))


def test_adm_contracts() -> None:
    for convention, timelike_sign in (("mostly_plus", -1.0), ("mostly_minus", 1.0)):
        metric = phx.metrix.adm_metric(
            lambda q: 1.3 + 0.1 * q[0],
            lambda q: jnp.array([0.2, -0.1 * q[1], 0.05]),
            lambda q: jnp.array([[1.4, 0.1, 0.0], [0.1, 1.8, -0.05], [0.0, -0.05, 2.1]]),
            chart=_chart(),
            convention=convention,
        )
        point = jnp.array([0.2, -0.3, 0.1, 0.4])
        normal = phx.metrix.adm_normal_vector(metric, point)
        conormal = phx.metrix.adm_normal_covector(metric, point)
        projector = phx.metrix.adm_spacetime_projector(metric, point)

        assert normal[0] > 0.0
        assert jnp.allclose(metric(point) @ normal, conormal)
        assert jnp.allclose(normal @ conormal, timelike_sign)
        assert jnp.allclose(projector @ normal, 0.0)
        assert jnp.allclose(projector @ projector, projector)
        assert jnp.allclose(jnp.trace(projector), 3.0)
    for convention in ("mostly_plus", "mostly_minus"):
        metric = _inhomogeneous_metric(convention)
        point = jnp.array([0.3, 0.2, 0.1, -0.1])
        decomposition = phx.metrix.decompose_adm_metric(metric, point)
        normal = phx.metrix.adm_normal_vector(metric, point)
        einstein = phx.metrix.einstein_tensor(metric, point)

        hamiltonian = phx.metrix.adm_hamiltonian_constraint(
            metric,
            point,
            einstein_coupling=0.0,
        )
        momentum = phx.metrix.adm_momentum_constraint(
            metric,
            point,
            einstein_coupling=0.0,
        )
        expected_hamiltonian = 2.0 * ein.contract(
            "i,ij,j->",
            normal,
            einstein,
            normal,
        )
        expected_momentum = -decomposition.spatial_inverse @ ein.contract(
            "m,mj->j",
            normal,
            einstein[:, 1:],
        )

        assert jnp.allclose(hamiltonian, expected_hamiltonian, atol=1e-10)
        assert jnp.allclose(momentum, expected_momentum, atol=1e-10)
    metric = phx.metrix.minkowski_metric(_chart())
    points = jnp.zeros((2, 4))

    with pytest.raises(ValueError, match="energy_density"):
        phx.metrix.adm_hamiltonian_constraint(
            metric,
            points,
            energy_density=jnp.zeros((2, 1)),
        )
    with pytest.raises(ValueError, match="momentum_density"):
        phx.metrix.adm_momentum_constraint(
            metric,
            points,
            momentum_density=jnp.zeros((2, 2)),
        )


def _inhomogeneous_metric(convention: Any = "mostly_plus") -> Any:
    def matrix(coordinates: Any) -> Any:
        time, x, _, _ = coordinates
        lapse = jnp.exp(0.2 * x)
        spatial = jnp.diag(
            jnp.array(
                [
                    jnp.exp(2.0 * (0.2 * time + 0.1 * x)),
                    jnp.exp(2.0 * (-0.1 * time + 0.05 * x)),
                    jnp.exp(2.0 * (0.15 * time - 0.08 * x)),
                ]
            )
        )
        signsafe = phx.metrix.adm_metric(
            lambda q: lapse + 0.0 * q[0],
            lambda q: jnp.zeros((3,), dtype=q.dtype),
            lambda q: spatial + 0.0 * q[0],
            chart=_chart("inhomogeneous"),
            convention=convention,
        )
        return signsafe(coordinates)

    return phx.metrix.LorentzianMetric(
        matrix,
        chart=_chart("inhomogeneous"),
        convention=convention,
    )


def test_adm_extrinsic_curvature_and_sourced_constraints_match_flat_flrw() -> None:
    chart = _chart("flat_flrw")
    expansion_rate = 0.2

    def metric_from_rate(rate: Any) -> Any:
        return phx.metrix.LorentzianMetric(
            lambda q: jnp.diag(
                jnp.array(
                    [
                        -1.0,
                        jnp.exp(2.0 * rate * q[0]),
                        jnp.exp(2.0 * rate * q[0]),
                        jnp.exp(2.0 * rate * q[0]),
                    ]
                )
            ),
            chart=chart,
        )

    point = jnp.array([0.3, 0.1, -0.2, 0.4])
    metric = metric_from_rate(expansion_rate)
    decomposition = phx.metrix.decompose_adm_metric(metric, point)
    extrinsic = phx.metrix.adm_extrinsic_curvature(metric, point)
    coupling = 8.0 * pi
    energy_density = 3.0 * expansion_rate**2 / coupling
    constraints = phx.metrix.adm_constraint_residuals(
        metric,
        point,
        energy_density=energy_density,
        momentum_density=jnp.zeros((3,)),
        einstein_coupling=coupling,
    )

    def vacuum_hamiltonian(rate: Any) -> Any:
        return phx.metrix.adm_hamiltonian_constraint(
            metric_from_rate(rate),
            point,
            einstein_coupling=0.0,
        )

    derivative = jax.jit(jax.grad(vacuum_hamiltonian))(jnp.asarray(expansion_rate))

    assert jnp.allclose(
        extrinsic,
        -expansion_rate * decomposition.spatial_metric,
    )
    assert jnp.allclose(constraints.hamiltonian, 0.0, atol=1e-10)
    assert jnp.allclose(constraints.momentum, 0.0, atol=1e-10)
    assert constraints.maximum_absolute < 1e-10
    assert jnp.allclose(derivative, 12.0 * expansion_rate)


def test_adm_selected_derivatives_match_dense_and_gradient() -> None:
    rng = np.random.default_rng(712)
    metric = phx.metrix.adm_metric(
        lambda q: jnp.exp(0.1 * q[0]),
        lambda q: jnp.sin(q[1:]) + 0.2 * q[0],
        lambda q: jnp.diag(jnp.exp(0.2 * q[1:] + 0.3 * q[0])),
        chart=_chart("directional-adm"),
    )
    point = jnp.asarray(rng.normal(size=4))

    def dense(q: jax.Array) -> jax.Array:
        decomposition = phx.metrix.decompose_adm_metric(metric, q)

        def spatial(x: jax.Array) -> jax.Array:
            return phx.metrix.decompose_adm_metric(metric, x).spatial_metric

        def shift(x: jax.Array) -> jax.Array:
            fields = phx.metrix.decompose_adm_metric(metric, x)
            return fields.spatial_metric @ fields.shift

        slice_metric = phx.metrix.RiemannianMetric(
            lambda x: spatial(q.at[1:].set(x)),
            chart=phx.metrix.CoordinateChart("directional-slice", ("x", "y", "z")),
        )
        connection = phx.metrix.LeviCivitaConnection(slice_metric).coefficients(q[1:])
        covariant = jax.jacfwd(shift)(q)[:, 1:].T - jnp.einsum(
            "kij,k->ij", connection, shift(q)
        )
        return (covariant + covariant.T - jax.jacfwd(spatial)(q)[..., 0]) / (
            2.0 * decomposition.lapse
        )

    np.testing.assert_allclose(
        phx.metrix.adm_extrinsic_curvature(metric, point),
        dense(point),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        jax.jacfwd(lambda q: phx.metrix.adm_extrinsic_curvature(metric, q))(point),
        jax.jacfwd(dense)(point),
        atol=1e-12,
        rtol=1e-12,
    )
