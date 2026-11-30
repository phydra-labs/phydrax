from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

import phydrax as phx


def _sst_scalar_outputs(
    plan: phx.equations.SSTTurbulencePlan,
    density: Array,
    viscosity: Array,
    kinetic: Array,
    omega: Array,
    velocity_gradient: Array,
    kinetic_gradient: Array,
    omega_gradient: Array,
    wall_distance: Array,
) -> Array:
    evaluation = plan.evaluate(
        density,
        viscosity,
        kinetic,
        omega,
        velocity_gradient,
        kinetic_gradient,
        omega_gradient,
        wall_distance,
    )
    return jnp.stack(
        (
            evaluation.eddy_viscosity,
            evaluation.blending_f1,
            evaluation.blending_f2,
            evaluation.turbulent_kinetic_energy_source,
            evaluation.specific_dissipation_source,
            evaluation.turbulent_kinetic_energy_diffusivity,
            evaluation.specific_dissipation_diffusivity,
            evaluation.production,
            evaluation.cross_diffusion,
        )
    )


def test_sst_variants_export_and_physics_distinctions() -> None:
    assert get_args(phx.equations.SSTVariant) == (
        "sst-1994-m",
        "sst-2003-m",
        "sst-2003-v",
    )
    plan_1994 = phx.equations.SSTTurbulencePlan("sst-1994-m")
    plan_2003_m = phx.equations.SSTTurbulencePlan("sst-2003-m")
    plan_2003_v = phx.equations.SSTTurbulencePlan("sst-2003-v")
    assert len({plan_1994.plan_id, plan_2003_m.plan_id, plan_2003_v.plan_id}) == 3

    # Pure extensional strain has zero vorticity and large strain magnitude:
    # - sst-1994-m limits eddy viscosity with Omega (=0) and clips strain production at 20x.
    # - sst-2003-m limits eddy viscosity with S (>0) and clips strain production at 10x.
    # - sst-2003-v limits eddy viscosity with S (matching sst-2003-m) and uses vorticity production (=0).
    density = jnp.asarray(1.2, dtype=jnp.float64)
    viscosity = jnp.asarray(1.8e-5, dtype=jnp.float64)
    kinetic = jnp.asarray(0.5, dtype=jnp.float64)
    omega = jnp.asarray(5.0, dtype=jnp.float64)
    pure_strain = jnp.asarray(((80.0, 0.0), (0.0, -80.0)), dtype=jnp.float64)
    k_grad = jnp.asarray((0.02, -0.01), dtype=jnp.float64)
    w_grad = jnp.asarray((0.1, 0.05), dtype=jnp.float64)
    distance = jnp.asarray(0.005, dtype=jnp.float64)

    eval_1994 = plan_1994.evaluate(
        density, viscosity, kinetic, omega, pure_strain, k_grad, w_grad, distance
    )
    eval_2003_m = plan_2003_m.evaluate(
        density, viscosity, kinetic, omega, pure_strain, k_grad, w_grad, distance
    )
    eval_2003_v = plan_2003_v.evaluate(
        density, viscosity, kinetic, omega, pure_strain, k_grad, w_grad, distance
    )
    assert bool(eval_1994.successful)
    assert bool(eval_2003_m.successful)
    assert bool(eval_2003_v.successful)
    assert eval_1994.eddy_viscosity > eval_2003_m.eddy_viscosity
    np.testing.assert_allclose(
        eval_2003_v.eddy_viscosity, eval_2003_m.eddy_viscosity, rtol=1.0e-13
    )
    np.testing.assert_allclose(
        eval_1994.production,
        20.0 * plan_1994.beta_star * density * kinetic * omega,
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        eval_2003_m.production,
        10.0 * plan_2003_m.beta_star * density * kinetic * omega,
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(eval_2003_v.production, 0.0, atol=0.0)

    # Pure rotation exercises vorticity production on sst-2003-v (clipped at 10x).
    pure_rotation = jnp.asarray(((0.0, 80.0), (-80.0, 0.0)), dtype=jnp.float64)
    eval_2003_v_rot = plan_2003_v.evaluate(
        density, viscosity, kinetic, omega, pure_rotation, k_grad, w_grad, distance
    )
    np.testing.assert_allclose(
        eval_2003_v_rot.production,
        10.0 * plan_2003_v.beta_star * density * kinetic * omega,
        rtol=1.0e-12,
    )

    # Weak cross-diffusion (CD_raw ~ 2e-15) separates the 1e-20 (1994) vs 1e-10 (2003) floor.
    weak_k_grad = jnp.asarray((1.0e-8, 0.0), dtype=jnp.float64)
    weak_w_grad = jnp.asarray((1.0e-8, 0.0), dtype=jnp.float64)
    weak_1994 = plan_1994.evaluate(
        density,
        viscosity,
        jnp.asarray(1.0e-12, dtype=jnp.float64),
        jnp.asarray(0.1, dtype=jnp.float64),
        jnp.asarray(((0.0, 0.0), (0.0, 0.0)), dtype=jnp.float64),
        weak_k_grad,
        weak_w_grad,
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    weak_2003 = plan_2003_m.evaluate(
        density,
        viscosity,
        jnp.asarray(1.0e-12, dtype=jnp.float64),
        jnp.asarray(0.1, dtype=jnp.float64),
        jnp.asarray(((0.0, 0.0), (0.0, 0.0)), dtype=jnp.float64),
        weak_k_grad,
        weak_w_grad,
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    assert weak_1994.blending_f1 > weak_2003.blending_f1


def test_sst_rejects_invalid_variant_and_transport_numbers() -> None:
    with pytest.raises(ValueError, match="variant"):
        phx.equations.SSTTurbulencePlan(
            "sst-2020"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="variant"):
        phx.equations.SSTTurbulencePlan(
            42  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="real float"):
        phx.equations.SSTTurbulencePlan("sst-2003-m", turbulent_prandtl=True)
    with pytest.raises(TypeError, match="real float"):
        phx.equations.SSTTurbulencePlan("sst-2003-m", turbulent_schmidt=False)
    with pytest.raises(ValueError, match="turbulent transport"):
        phx.equations.SSTTurbulencePlan("sst-2003-m", turbulent_prandtl=0.0)
    with pytest.raises(ValueError, match="turbulent transport"):
        phx.equations.SSTTurbulencePlan("sst-2003-m", turbulent_schmidt=-0.5)

    plan = phx.equations.SSTTurbulencePlan("sst-2003-m")
    for bad_gradient in (jnp.asarray(1.0), jnp.asarray((1.0, 2.0))):
        with pytest.raises(ValueError, match="at least two axes"):
            plan.evaluate(
                1.0,
                1.8e-5,
                0.1,
                10.0,
                bad_gradient,
                jnp.asarray((0.0, 0.0)),
                jnp.asarray((0.0, 0.0)),
                0.01,
            )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "variant",
    ("sst-1994-m", "sst-2003-m", "sst-2003-v"),
    ids=("sst-1994-m", "sst-2003-m", "sst-2003-v"),
)
@pytest.mark.parametrize(
    ("kinetic_value", "velocity_gradient_tuple"),
    (
        pytest.param(0.0, ((0.0, 0.0), (0.0, 0.0)), id="zero-k-and-zero-grad"),
        pytest.param(0.0, ((0.0, 20.0), (0.0, 0.0)), id="zero-k-sheared"),
        pytest.param(0.1, ((0.0, 0.0), (0.0, 0.0)), id="positive-k-zero-grad"),
        pytest.param(0.1, ((10.0, 0.0), (0.0, -10.0)), id="positive-k-pure-strain"),
        pytest.param(0.1, ((0.0, 10.0), (-10.0, 0.0)), id="positive-k-pure-rotation"),
        pytest.param(
            0.1,
            ((1.0, 4.0, -2.0), (-1.0, -2.0, 3.0), (2.0, 0.5, 1.0)),
            id="positive-k-general-3d",
        ),
    ),
)
def test_sst_ad_finiteness_jvp_and_vjp(
    variant: phx.equations.SSTVariant,
    kinetic_value: float,
    velocity_gradient_tuple: tuple[tuple[float, ...], ...],
) -> None:
    plan = phx.equations.SSTTurbulencePlan(variant)
    dimension = len(velocity_gradient_tuple)
    density = jnp.asarray(1.1, dtype=jnp.float64)
    viscosity = jnp.asarray(1.8e-5, dtype=jnp.float64)
    kinetic = jnp.asarray(kinetic_value, dtype=jnp.float64)
    omega = jnp.asarray(10.0, dtype=jnp.float64)
    velocity_gradient = jnp.asarray(velocity_gradient_tuple, dtype=jnp.float64)
    kinetic_gradient = jnp.asarray(
        tuple(0.01 * (axis + 1) for axis in range(dimension)), dtype=jnp.float64
    )
    omega_gradient = jnp.asarray(
        tuple(0.1 * (axis + 1) for axis in range(dimension)), dtype=jnp.float64
    )
    wall_distance = jnp.asarray(0.01, dtype=jnp.float64)
    inputs = (
        density,
        viscosity,
        kinetic,
        omega,
        velocity_gradient,
        kinetic_gradient,
        omega_gradient,
        wall_distance,
    )

    def outputs_fn(
        rho: Array,
        mu: Array,
        k: Array,
        w: Array,
        vel_grad: Array,
        k_grad: Array,
        w_grad: Array,
        dist: Array,
    ) -> Array:
        return _sst_scalar_outputs(plan, rho, mu, k, w, vel_grad, k_grad, w_grad, dist)

    primals = outputs_fn(*inputs)
    assert bool(jnp.all(jnp.isfinite(primals)))

    jacobians = jax.jacfwd(outputs_fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*inputs)
    for jacobian in jacobians:
        assert bool(jnp.all(jnp.isfinite(jacobian)))

    def scalar_objective(
        rho: Array,
        mu: Array,
        k: Array,
        w: Array,
        vel_grad: Array,
        k_grad: Array,
        w_grad: Array,
        dist: Array,
    ) -> Array:
        return jnp.sum(outputs_fn(rho, mu, k, w, vel_grad, k_grad, w_grad, dist))

    gradients = jax.grad(scalar_objective, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*inputs)
    for gradient in gradients:
        assert bool(jnp.all(jnp.isfinite(gradient)))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "variant",
    ("sst-1994-m", "sst-2003-m", "sst-2003-v"),
    ids=("sst-1994-m", "sst-2003-m", "sst-2003-v"),
)
@pytest.mark.parametrize(
    ("dtype", "kinetic_value", "omega_value", "distance_value", "expect_successful"),
    (
        pytest.param(jnp.float32, 1.0e-3, 1.0, 1.0e-6, True, id="near-wall-float32"),
        pytest.param(jnp.float64, 0.1, 0.0, 0.01, False, id="zero-omega-float64"),
        pytest.param(jnp.float64, 0.1, 10.0, 0.0, False, id="zero-distance-float64"),
        pytest.param(jnp.float32, 0.1, 0.0, 0.0, False, id="zero-omega-dist-float32"),
    ),
)
def test_sst_ad_near_wall_float32_and_zero_omega_distance(
    variant: phx.equations.SSTVariant,
    dtype: DTypeLike,
    kinetic_value: float,
    omega_value: float,
    distance_value: float,
    expect_successful: bool,
) -> None:
    plan = phx.equations.SSTTurbulencePlan(variant)
    inputs = (
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(1.5e-5, dtype=dtype),
        jnp.asarray(kinetic_value, dtype=dtype),
        jnp.asarray(omega_value, dtype=dtype),
        jnp.asarray(((0.0, 15.0), (-2.0, 0.0)), dtype=dtype),
        jnp.asarray((0.02, -0.01), dtype=dtype),
        jnp.asarray((0.1, 0.05), dtype=dtype),
        jnp.asarray(distance_value, dtype=dtype),
    )

    evaluation = plan.evaluate(*inputs)
    assert bool(evaluation.successful) is expect_successful
    assert bool(evaluation.finite)

    def outputs_fn(
        rho: Array,
        mu: Array,
        k: Array,
        w: Array,
        vel_grad: Array,
        k_grad: Array,
        w_grad: Array,
        dist: Array,
    ) -> Array:
        return _sst_scalar_outputs(plan, rho, mu, k, w, vel_grad, k_grad, w_grad, dist)

    primals = outputs_fn(*inputs)
    assert primals.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(primals)))

    for jacobian in jax.jacfwd(outputs_fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*inputs):
        assert bool(jnp.all(jnp.isfinite(jacobian)))

    def scalar_objective(
        rho: Array,
        mu: Array,
        k: Array,
        w: Array,
        vel_grad: Array,
        k_grad: Array,
        w_grad: Array,
        dist: Array,
    ) -> Array:
        return jnp.sum(outputs_fn(rho, mu, k, w, vel_grad, k_grad, w_grad, dist))

    for gradient in jax.grad(scalar_objective, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*inputs):
        assert bool(jnp.all(jnp.isfinite(gradient)))


@pytest.mark.strict_jax
def test_sst_batched_evaluation_strict_jax() -> None:
    plan = phx.equations.SSTTurbulencePlan("sst-2003-v")
    density = jnp.asarray((1.0, 1.2), dtype=jnp.float64)
    viscosity = jnp.asarray((1.8e-5, 2.0e-5), dtype=jnp.float64)
    kinetic = jnp.asarray((0.0, 0.15), dtype=jnp.float64)
    omega = jnp.asarray((10.0, 25.0), dtype=jnp.float64)
    velocity_gradient = jnp.asarray(
        (((0.0, 0.0), (0.0, 0.0)), ((0.0, 15.0), (-5.0, 0.0))), dtype=jnp.float64
    )
    kinetic_gradient = jnp.asarray(((0.0, 0.0), (0.02, -0.01)), dtype=jnp.float64)
    omega_gradient = jnp.asarray(((0.0, 0.0), (0.1, 0.05)), dtype=jnp.float64)
    wall_distance = jnp.asarray((0.01, 0.02), dtype=jnp.float64)

    evaluation = plan.evaluate(
        density,
        viscosity,
        kinetic,
        omega,
        velocity_gradient,
        kinetic_gradient,
        omega_gradient,
        wall_distance,
    )
    assert bool(jnp.all(evaluation.successful))
    assert evaluation.eddy_viscosity.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(evaluation.eddy_viscosity)))
