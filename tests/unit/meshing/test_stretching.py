import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.meshing import (
    GeometricStretchingPlan,
    TanhStretchingPlan,
    VinokurStretchingPlan,
)


@pytest.mark.strict_jax
def test_geometric_stretching_modes_and_fingerprints() -> None:
    clustered = GeometricStretchingPlan(24, 1.0e-4, length=4.0)
    nodes = np.asarray(clustered.nodes())
    widths = np.asarray(clustered.widths())
    assert nodes.shape == (25,)
    np.testing.assert_allclose(nodes[0], 0.0, atol=0.0)
    np.testing.assert_allclose(nodes[-1], 4.0, atol=1.0e-13)
    np.testing.assert_allclose(widths[0], 1.0e-4, rtol=1.0e-10)
    np.testing.assert_allclose(np.sum(widths), 4.0, rtol=1.0e-12)
    assert clustered.growth_ratio > 1.0

    # Uniform limit r == 1.
    uniform = GeometricStretchingPlan(10, 0.2, length=2.0)
    np.testing.assert_allclose(uniform.growth_ratio, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(uniform.widths()), 0.2, rtol=1.0e-12)

    # Reverse clustering (first spacing larger than uniform -> r < 1).
    reverse = GeometricStretchingPlan(10, 0.4, length=2.0)
    assert 0.0 < reverse.growth_ratio < 1.0
    rev_widths = np.asarray(reverse.widths())
    np.testing.assert_allclose(rev_widths[0], 0.4, rtol=1.0e-10)
    assert np.all(np.diff(rev_widths) < 0.0)

    # Deterministic canonical fingerprint.
    assert clustered.plan_id == GeometricStretchingPlan(24, 1.0e-4, length=4.0).plan_id
    assert clustered.plan_id != uniform.plan_id


@pytest.mark.strict_jax
def test_tanh_and_vinokur_stretching_regimes() -> None:
    tanh_plan = TanhStretchingPlan(16, 3.5, length=3.0)
    nodes = np.asarray(tanh_plan.nodes())
    widths = np.asarray(tanh_plan.widths())
    np.testing.assert_allclose(nodes[0], 0.0, atol=0.0)
    np.testing.assert_allclose(nodes[-1], 3.0, atol=1.0e-14)
    assert np.all(widths > 0.0)
    assert np.all(np.diff(widths) > 0.0)

    # Boundary clustering (B > 1).
    vin_boundary = VinokurStretchingPlan(32, 1.0e-3, 2.0e-3, length=1.0)
    assert vin_boundary.hyperbolic
    b_widths = np.asarray(vin_boundary.widths())
    assert b_widths[0] < b_widths[16]
    assert b_widths[-1] < b_widths[16]
    assert b_widths[0] < b_widths[-1]

    # Interior clustering (B < 1): endpoint spacings wider than uniform 1/16 = 0.0625.
    vin_interior = VinokurStretchingPlan(16, 0.12, 0.12, length=1.0)
    assert not vin_interior.hyperbolic
    i_widths = np.asarray(vin_interior.widths())
    assert i_widths[0] > i_widths[8]
    assert i_widths[-1] > i_widths[8]

    # Uniform Vinokur (B == 1).
    vin_uniform = VinokurStretchingPlan(16, 1.0 / 16.0, 1.0 / 16.0, length=1.0)
    np.testing.assert_allclose(np.asarray(vin_uniform.widths()), 1.0 / 16.0, rtol=1.0e-10)
    assert jnp.all(vin_uniform.unit_nodes() >= 0.0)


@pytest.mark.strict_jax
def test_geometric_stretching_large_count_and_near_uniform() -> None:
    large = GeometricStretchingPlan(1500, 1.0e-6, length=1.0)
    nodes = np.asarray(large.nodes())
    widths = np.asarray(large.widths())
    assert nodes.shape == (1501,)
    np.testing.assert_allclose(nodes[0], 0.0, atol=0.0)
    np.testing.assert_allclose(nodes[-1], 1.0, atol=1.0e-14)
    np.testing.assert_allclose(widths[0], 1.0e-6, rtol=1.0e-10)
    assert np.all(widths > 0.0)
    assert np.all(np.diff(widths) > 0.0)

    # Near-uniform spacing (previously hit a dead zone around |r - 1| <= 1e-12).
    near_uniform = GeometricStretchingPlan(100, 0.01 * (1.0 - 1.0e-9), length=1.0)
    nu_widths = np.asarray(near_uniform.widths())
    np.testing.assert_allclose(nu_widths[0], 0.01 * (1.0 - 1.0e-9), rtol=1.0e-11)
    assert np.all(nu_widths > 0.0)


@pytest.mark.strict_jax
def test_tanh_and_vinokur_extreme_clustering_cancellation_free() -> None:
    # beta >= 20 previously collapsed to exact 0.0 widths via 1 - tanh cancellation.
    strong_tanh = TanhStretchingPlan(32, 30.0, length=2.0)
    tanh_nodes = np.asarray(strong_tanh.nodes())
    tanh_widths = np.asarray(strong_tanh.widths())
    np.testing.assert_allclose(tanh_nodes[0], 0.0, atol=0.0)
    np.testing.assert_allclose(tanh_nodes[-1], 2.0, atol=1.0e-14)
    assert np.all(np.isfinite(tanh_nodes))
    assert np.all(tanh_widths > 0.0)
    assert np.all(np.diff(tanh_widths) > 0.0)

    # Vinokur delta >= 37 previously collapsed to exact 0.0 widths.
    strong_vin = VinokurStretchingPlan(16, 1.0e-16, 2.0e-16, length=1.0)
    assert strong_vin.hyperbolic
    assert strong_vin.parameter > 37.0
    vin_nodes = np.asarray(strong_vin.nodes())
    vin_widths = np.asarray(strong_vin.widths())
    np.testing.assert_allclose(vin_nodes[0], 0.0, atol=0.0)
    np.testing.assert_allclose(vin_nodes[-1], 1.0, atol=1.0e-14)
    assert np.all(np.isfinite(vin_nodes))
    assert np.all(vin_widths > 0.0)
    assert vin_widths[0] < vin_widths[-1] < vin_widths[8]


def test_stretching_invalid_inputs_fail_closed() -> None:
    with pytest.raises(ValueError):
        GeometricStretchingPlan(1, 0.1)
    with pytest.raises(ValueError):
        GeometricStretchingPlan(8, 1.5, length=1.0)
    with pytest.raises(ValueError):
        TanhStretchingPlan(8, 0.0)
    with pytest.raises(ValueError):
        TanhStretchingPlan(8, 1000.0)
    with pytest.raises(ValueError):
        VinokurStretchingPlan(8, 0.6, 0.5, length=1.0)
    with pytest.raises(ValueError):
        VinokurStretchingPlan(8, -0.01, 0.05, length=1.0)
    with pytest.raises(TypeError):
        GeometricStretchingPlan(True, 0.1)
    with pytest.raises(TypeError):
        GeometricStretchingPlan("8", 0.1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        GeometricStretchingPlan(8, True)
    with pytest.raises(TypeError):
        TanhStretchingPlan(8, False)
    with pytest.raises(TypeError):
        VinokurStretchingPlan(8, True, 0.1)
