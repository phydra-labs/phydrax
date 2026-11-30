from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _tight_policy(
    *,
    damping: float = 1.0e-2,
    damping_mode: phx.optim.PullbackDampingMode = "fixed",
    minimum_damping: float = 1.0e-8,
    use_warm_start: bool = True,
) -> phx.optim.PullbackMetricPolicy:
    return phx.optim.PullbackMetricPolicy(
        damping=damping,
        damping_mode=damping_mode,
        minimum_damping=minimum_damping,
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            tolerance=phx.linalg.TolerancePolicy(
                relative=1.0e-12, absolute=1.0e-14, max_steps=64
            ),
        ),
        use_warm_start=use_warm_start,
    )


def _nonlinear_decoder(latent: jax.Array) -> jax.Array:
    weights = jnp.asarray(
        [
            [1.2, -0.4, 0.3, 0.7],
            [-0.5, 1.1, 0.6, -0.2],
            [0.4, 0.8, -1.3, 0.5],
            [0.9, -0.7, 0.2, 1.4],
            [-0.6, 0.3, 1.0, -0.9],
            [0.2, 1.5, -0.5, 0.4],
            [1.1, 0.2, 0.8, -0.6],
            [-0.8, -0.9, 0.4, 1.2],
            [0.5, -0.3, -1.1, 0.8],
        ],
        dtype=jnp.float64,
    )
    linear = weights @ latent
    return jnp.sin(linear) + 0.35 * linear + 0.15 * linear**2


def test_pullback_natural_gradient_matches_dense_exact_system() -> None:
    latent = jnp.asarray([0.3, -0.5, 0.7, 0.2], dtype=jnp.float64)
    physical_grad = jnp.linspace(-0.8, 1.1, 9, dtype=jnp.float64)
    damping = 2.5e-2
    policy = _tight_policy(damping=damping, damping_mode="fixed")

    result = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
    )

    jacobian = np.asarray(jax.jacfwd(_nonlinear_decoder)(latent))
    g_phys = np.asarray(physical_grad)
    expected_raw = jacobian.T @ g_phys
    metric = jacobian.T @ jacobian + damping * np.eye(latent.shape[0])
    expected_step = np.linalg.solve(metric, expected_raw)
    expected_norm = float(np.sqrt(expected_step @ (metric @ expected_step)))

    assert isinstance(result, phx.optim.PullbackNaturalGradientResult)
    assert bool(result.accepted)
    assert float(result.effective_damping) == pytest.approx(damping, rel=0.0, abs=1.0e-15)
    np.testing.assert_allclose(
        result.raw_gradient, expected_raw, rtol=1.0e-12, atol=1.0e-13
    )
    np.testing.assert_allclose(result.step, expected_step, rtol=1.0e-10, atol=1.0e-12)
    assert float(result.metric_norm) == pytest.approx(expected_norm, rel=1.0e-10)

    # Structured PyTree latent and physical spaces.
    def pytree_decode(z: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        joined = jnp.concatenate((z["a"], z["b"]))
        out = _nonlinear_decoder(joined)
        return out[:4], out[4:]

    z_tree = {
        "a": latent[:2],
        "b": latent[2:],
    }
    g_tree = (physical_grad[:4], physical_grad[4:])
    tree_result = phx.optim.pullback_natural_gradient(
        pytree_decode, z_tree, g_tree, policy=policy
    )
    assert bool(tree_result.accepted)
    tree_step = jnp.concatenate((tree_result.step["a"], tree_result.step["b"]))
    np.testing.assert_allclose(tree_step, expected_step, rtol=1.0e-10, atol=1.0e-12)


def test_pullback_natural_gradient_single_primal_evaluation_count() -> None:
    call_count = 0

    def counted_decoder(latent: jax.Array) -> jax.Array:
        nonlocal call_count
        call_count += 1
        return _nonlinear_decoder(latent)

    latent = jnp.asarray([0.4, -0.2, 0.9, -0.6], dtype=jnp.float64)
    physical_grad = jnp.asarray(
        [1.0, -0.5, 0.3, 0.8, -1.2, 0.4, 0.7, -0.9, 0.6], dtype=jnp.float64
    )
    result = phx.optim.pullback_natural_gradient(
        counted_decoder,
        latent,
        physical_grad,
        policy=_tight_policy(damping=1.0e-3, damping_mode="fixed"),
    )

    assert bool(result.accepted)
    assert int(result.linear_result.diagnostics.iterations) >= 3
    assert call_count == 1


def test_pullback_natural_gradient_physical_metric_and_active_weight_mask() -> None:
    latent = jnp.asarray([0.2, 0.6, -0.4, 0.5], dtype=jnp.float64)
    physical_grad = jnp.linspace(0.2, 1.4, 9, dtype=jnp.float64)
    damping = 1.5e-2
    policy = _tight_policy(damping=damping, damping_mode="fixed")

    # Non-diagonal SPD physical mass matrix M (tridiagonal FE-like mass).
    mass_matrix = (
        2.0 * np.eye(9, dtype=np.float64)
        + 0.4 * np.eye(9, k=1, dtype=np.float64)
        + 0.4 * np.eye(9, k=-1, dtype=np.float64)
    )
    mass_op = phx.linalg.DenseLinearOperator(
        jnp.asarray(mass_matrix),
        properties=phx.linalg.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )
    weight_mask = jnp.asarray([1.0, 0.0, 0.5, 1.0, 0.25, 0.0, 0.8, 0.0, 1.0])

    result_op = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        physical_metric=mass_op,
        weight_mask=weight_mask,
    )
    result_callable = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        physical_metric=lambda vec: jnp.asarray(mass_matrix) @ vec,
        weight_mask=weight_mask,
    )

    jacobian = np.asarray(jax.jacfwd(_nonlinear_decoder)(latent))
    sqrt_w = np.diag(np.sqrt(np.asarray(weight_mask)))
    weighted_mass = sqrt_w @ mass_matrix @ sqrt_w
    metric = jacobian.T @ weighted_mass @ jacobian + damping * np.eye(4)
    expected_step = np.linalg.solve(metric, jacobian.T @ np.asarray(physical_grad))

    assert bool(result_op.accepted)
    assert bool(result_callable.accepted)
    np.testing.assert_allclose(result_op.step, expected_step, rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_allclose(
        result_callable.step, expected_step, rtol=1.0e-10, atol=1.0e-12
    )

    # Boolean active-band mask without explicit physical_metric.
    bool_mask = jnp.asarray([True, False, True, True, False, True, False, True, False])
    result_bool = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        weight_mask=bool_mask,
    )
    expected_bool_metric = jacobian.T @ np.diag(
        np.asarray(bool_mask, dtype=np.float64)
    ) @ jacobian + damping * np.eye(4)
    expected_bool_step = np.linalg.solve(
        expected_bool_metric, jacobian.T @ np.asarray(physical_grad)
    )
    assert bool(result_bool.accepted)
    np.testing.assert_allclose(
        result_bool.step, expected_bool_step, rtol=1.0e-10, atol=1.0e-12
    )


def test_pullback_natural_gradient_rayleigh_damping_scaling_invariance() -> None:
    latent = jnp.asarray([0.3, -0.4, 0.5, 0.1], dtype=jnp.float64)
    physical_grad = jnp.linspace(-0.5, 0.9, 9, dtype=jnp.float64)
    policy = _tight_policy(
        damping=1.0e-2,
        damping_mode="rayleigh_relative",
        minimum_damping=1.0e-12,
    )

    base = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder, latent, physical_grad, policy=policy
    )
    jacobian = np.asarray(jax.jacfwd(_nonlinear_decoder)(latent))
    g_z = jacobian.T @ np.asarray(physical_grad)
    rayleigh = float((g_z @ (jacobian.T @ jacobian @ g_z)) / (g_z @ g_z))
    assert float(base.effective_damping) == pytest.approx(1.0e-2 * rayleigh, rel=1.0e-12)

    # Gradient scaling leaves effective_damping identical and scales step linearly.
    grad_scale = 7.5
    scaled_grad = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder, latent, grad_scale * physical_grad, policy=policy
    )
    assert float(scaled_grad.effective_damping) == pytest.approx(
        float(base.effective_damping), rel=1.0e-12
    )
    np.testing.assert_allclose(
        scaled_grad.step, grad_scale * base.step, rtol=1.0e-10, atol=1.0e-12
    )

    # Physical metric scaling scales effective_damping proportionally so relative damping is invariant.
    metric_scale = 100.0
    scaled_metric = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        physical_metric=lambda vec: metric_scale * vec,
    )
    assert float(scaled_metric.effective_damping) == pytest.approx(
        metric_scale * float(base.effective_damping), rel=1.0e-12
    )
    np.testing.assert_allclose(
        scaled_metric.step, base.step / metric_scale, rtol=1.0e-10, atol=1.0e-12
    )

    # Zero gradient safely falls back to minimum_damping with zero step.
    zero_result = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        jnp.zeros_like(physical_grad),
        policy=policy,
    )
    assert bool(zero_result.accepted)
    assert float(zero_result.effective_damping) == pytest.approx(
        policy.minimum_damping, rel=0.0, abs=1.0e-18
    )
    np.testing.assert_array_equal(zero_result.step, jnp.zeros_like(latent))


def test_pullback_natural_gradient_warm_start_parameterization_and_validation() -> None:
    latent = jnp.asarray([0.35, -0.25, 0.65, -0.15], dtype=jnp.float64)
    physical_grad = jnp.linspace(0.1, 0.9, 9, dtype=jnp.float64)
    policy_warm = _tight_policy(damping=1.0e-3, damping_mode="fixed", use_warm_start=True)
    policy_cold = _tight_policy(
        damping=1.0e-3, damping_mode="fixed", use_warm_start=False
    )

    cold = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder, latent, physical_grad, policy=policy_warm
    )
    warm = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy_warm,
        initial_step=cold.step,
    )
    ignored = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy_cold,
        initial_step=cold.step,
    )

    assert int(cold.linear_result.diagnostics.iterations) >= 3
    assert int(warm.linear_result.diagnostics.iterations) == 0
    assert int(ignored.linear_result.diagnostics.iterations) == int(
        cold.linear_result.diagnostics.iterations
    )
    np.testing.assert_allclose(warm.step, cold.step, rtol=1.0e-12, atol=1.0e-12)

    # StateDesignParameterization.natural_gradient convenience method and JIT.
    physical_problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: jnp.sum((state - 0.5) ** 2),
        problem_id="pullback-param-test",
    )
    parameterization = phx.optim.reparameterize_state_design(
        physical_problem,
        _nonlinear_decoder,
        latent,
        _nonlinear_decoder(latent),
        decoder_id="test-decoder",
        realization_id="test-realization",
    )
    via_method = parameterization.natural_gradient(
        latent, physical_grad, policy=policy_warm
    )
    via_func = phx.optim.pullback_natural_gradient(
        parameterization, latent, physical_grad, policy=policy_warm
    )
    np.testing.assert_allclose(via_method.step, cold.step, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(via_func.step, via_method.step, rtol=0.0, atol=0.0)

    jitted = eqx.filter_jit(
        lambda z, g: parameterization.natural_gradient(z, g, policy=policy_warm).step
    )
    np.testing.assert_allclose(jitted(latent, physical_grad), cold.step, rtol=1.0e-12)

    # Validation checks.
    with pytest.raises(ValueError, match="damping_mode"):
        # ty: ignore[invalid-argument-type]
        phx.optim.PullbackMetricPolicy(damping_mode="unknown")
    with pytest.raises(ValueError, match="damping"):
        phx.optim.PullbackMetricPolicy(damping=0.0)
    with pytest.raises(TypeError, match="damping"):
        phx.optim.PullbackMetricPolicy(damping=True)
    with pytest.raises(TypeError, match="damping"):
        # ty: ignore[invalid-argument-type]
        phx.optim.PullbackMetricPolicy(damping="0.01")
    with pytest.raises(TypeError, match="minimum_damping"):
        # ty: ignore[invalid-argument-type]
        phx.optim.PullbackMetricPolicy(minimum_damping="1e-8")
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="weight_mask"):
        phx.optim.pullback_natural_gradient(
            _nonlinear_decoder,
            latent,
            physical_grad,
            weight_mask=jnp.full((9,), -0.1),
        )
    with pytest.raises(TypeError, match="decode_or_parameterization"):
        phx.optim.pullback_natural_gradient(
            # ty: ignore[invalid-argument-type]
            "not-callable",
            latent,
            physical_grad,
        )


def test_pullback_natural_gradient_rayleigh_huge_gradient_no_overflow() -> None:
    def linear_decoder(z: jax.Array) -> jax.Array:
        basis = jnp.asarray(
            [
                [1.2, -0.4, 0.3, 0.7],
                [-0.5, 1.1, 0.6, -0.2],
                [0.4, 0.8, -1.3, 0.5],
                [0.9, -0.7, 0.2, 1.4],
                [-0.6, 0.3, 1.0, -0.9],
                [0.2, 1.5, -0.5, 0.4],
            ],
            dtype=z.dtype,
        )
        return basis @ z

    for dtype, scale, tol_rel, tol_abs in (
        (jnp.float32, 1.0e20, 1.0e-5, 1.0e-7),
        (jnp.float64, 1.0e160, 1.0e-12, 1.0e-14),
    ):
        policy = phx.optim.PullbackMetricPolicy(
            damping=1.0e-2,
            damping_mode="rayleigh_relative",
            minimum_damping=1.0e-12,
            linear_policy=phx.linalg.LinearSolvePolicy(
                phx.linalg.PCG(),
                tolerance=phx.linalg.TolerancePolicy(
                    relative=tol_rel, absolute=tol_abs, max_steps=64
                ),
            ),
        )
        latent = jnp.asarray((0.3, -0.4, 0.5, 0.1), dtype=dtype)
        unit_grad = jnp.asarray((-0.5, 0.8, -0.3, 0.6, -0.7, 0.4), dtype=dtype)
        base = phx.optim.pullback_natural_gradient(
            linear_decoder, latent, unit_grad, policy=policy
        )
        huge_grad = unit_grad * jnp.asarray(scale, dtype=dtype)
        huge = eqx.filter_jit(
            lambda z, g, p=policy: phx.optim.pullback_natural_gradient(
                linear_decoder, z, g, policy=p
            )
        )(latent, huge_grad)

        assert bool(base.accepted)
        assert bool(huge.accepted)
        assert bool(jnp.isfinite(huge.effective_damping))
        assert bool(jnp.all(jnp.isfinite(huge.step)))
        assert bool(jnp.isfinite(huge.metric_norm))
        rtol = 1.0e-4 if dtype == jnp.float32 else 1.0e-10
        np.testing.assert_allclose(
            huge.effective_damping, base.effective_damping, rtol=rtol
        )
        np.testing.assert_allclose(
            huge.step / jnp.asarray(scale, dtype=dtype), base.step, rtol=rtol
        )
        np.testing.assert_allclose(
            huge.metric_norm / jnp.asarray(scale, dtype=dtype),
            base.metric_norm,
            rtol=rtol,
        )


def test_pullback_policy_and_operator_fingerprints() -> None:
    p_pcg = phx.optim.PullbackMetricPolicy(
        linear_policy=phx.linalg.LinearSolvePolicy(phx.linalg.PCG())
    )
    p_gmres16 = phx.optim.PullbackMetricPolicy(
        linear_policy=phx.linalg.LinearSolvePolicy(phx.linalg.GMRES(restart=16))
    )
    p_gmres32 = phx.optim.PullbackMetricPolicy(
        linear_policy=phx.linalg.LinearSolvePolicy(phx.linalg.GMRES(restart=32))
    )
    p_precond = phx.optim.PullbackMetricPolicy(
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            preconditioning=phx.linalg.PreconditioningPolicy(
                phx.linalg.JacobiPreconditionerBuilder()
            ),
        )
    )
    p_deriv = phx.optim.PullbackMetricPolicy(
        linear_policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.PCG(),
            derivative_solve=phx.linalg.LinearDerivativeSolvePolicy(
                relative_tolerance=1.0e-5
            ),
        )
    )
    assert (
        len(
            {
                p_pcg.policy_id,
                p_gmres16.policy_id,
                p_gmres32.policy_id,
                p_precond.policy_id,
                p_deriv.policy_id,
            }
        )
        == 5
    )

    latent = jnp.asarray((0.3, -0.5, 0.7, 0.2), dtype=jnp.float64)
    physical_grad = jnp.linspace(-0.8, 1.1, 9, dtype=jnp.float64)
    policy = _tight_policy(damping=1.0e-2, damping_mode="fixed")

    r_plain = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder, latent, physical_grad, policy=policy
    )
    r_mask_a = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        weight_mask=jnp.asarray((1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
    )
    r_mask_b = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        weight_mask=jnp.asarray((0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
    )
    spd_props = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        positive_semidefinite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )
    op_a = phx.linalg.DenseLinearOperator(
        2.0 * jnp.eye(9, dtype=jnp.float64), properties=spd_props
    )
    op_b = phx.linalg.DenseLinearOperator(
        3.0 * jnp.eye(9, dtype=jnp.float64), properties=spd_props
    )
    r_op_a = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        physical_metric=op_a,
    )
    r_op_b = phx.optim.pullback_natural_gradient(
        _nonlinear_decoder,
        latent,
        physical_grad,
        policy=policy,
        physical_metric=op_b,
    )
    problem_ids = {
        r_plain.linear_result.provenance.problem_id,
        r_mask_a.linear_result.provenance.problem_id,
        r_mask_b.linear_result.provenance.problem_id,
        r_op_a.linear_result.provenance.problem_id,
        r_op_b.linear_result.provenance.problem_id,
    }
    assert len(problem_ids) == 5

    # Dynamic traced weight_mask inside jax.jit remains clean and finite.
    jitted_masked = eqx.filter_jit(
        lambda z, g, w: (
            phx.optim.pullback_natural_gradient(
                _nonlinear_decoder, z, g, policy=policy, weight_mask=w
            ).step
        )
    )
    w_arr = jnp.asarray((1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    np.testing.assert_allclose(
        jitted_masked(latent, physical_grad, w_arr),
        r_mask_a.step,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
