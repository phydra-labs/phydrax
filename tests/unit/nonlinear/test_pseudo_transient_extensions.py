#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax import Array

import phydrax as phx
import phydrax.linalg as la
import phydrax.nonlinear as nl
from phydrax import StrictModule


def _tight_termination(*, maximum_steps: int = 80) -> nl.NonlinearTermination:
    return nl.NonlinearTermination(
        absolute_residual=1e-10,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=maximum_steps,
    )


class _WeightedObservable(StrictModule):
    """Array-bearing callable module verifying dynamic PyTree preservation."""

    weights: Array

    def __call__(self, state: Any, args: Any) -> Array:
        del args
        return jnp.asarray([jnp.dot(self.weights, state), state[0]])


def test_local_diagonal_mass_operator_outperforms_global_scalar_on_stiff_anisotropy() -> (
    None
):
    scales = jnp.asarray([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], dtype=jnp.float64)
    target = jnp.asarray([1.5, -1.2, 2.0, -0.8, 1.1, 1.8], dtype=jnp.float64)
    space = la.ArraySpace((6,), dtype=jnp.float64, space_id="anisotropic-state")

    def residual(state: Array, args: None) -> Array:
        del args
        shifted = state - target
        coupled = shifted + 0.25 * shifted**3
        return scales * coupled

    def local_mass(state: Array, res: Array, args: None) -> la.AbstractLinearOperator:
        del state, res, args
        return la.DiagonalLinearOperator(scales, space=space)

    problem = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        problem_id="anisotropic-stiff-root",
    )
    initial = jnp.zeros(6, dtype=jnp.float64)
    linear = la.LinearSolvePolicy(la.DenseLU())
    termination = _tight_termination(maximum_steps=60)

    scalar_pt = nl.PseudoTransient(
        linear=linear,
        initial_step=0.5,
        growth_limit=2.0,
    )
    local_pt = nl.PseudoTransient(
        linear=linear,
        initial_step=0.5,
        growth_limit=2.0,
        mass_operator_factory=local_mass,
        mass_operator_id="local-scale-diagonal",
    )

    scalar_result = scalar_pt.solve(problem, initial, termination=termination)
    local_result = local_pt.solve(problem, initial, termination=termination)

    assert bool(local_result.successful)
    assert jnp.allclose(local_result.state, target, rtol=1e-9, atol=1e-10)
    assert float(local_result.diagnostics.final_residual_norm) <= 1e-10
    assert int(local_result.diagnostics.iterations) < int(
        scalar_result.diagnostics.iterations
    )
    assert int(local_result.diagnostics.iterations) <= 12
    assert int(scalar_result.diagnostics.iterations) >= 20
    assert "mass=local-scale-diagonal" in local_result.provenance.notes


def test_defect_correction_converges_to_exact_residual_and_implicit_derivatives() -> None:
    matrix_a = jnp.asarray(
        [
            [3.0, -0.4, 0.1],
            [-0.3, 3.5, -0.2],
            [0.2, -0.5, 4.0],
        ],
        dtype=jnp.float64,
    )
    matrix_b = jnp.asarray(
        [
            [0.4, 0.2, -0.1],
            [-0.2, 0.5, 0.3],
            [0.1, -0.3, 0.4],
        ],
        dtype=jnp.float64,
    )
    space = la.ArraySpace((3,), dtype=jnp.float64, space_id="defect-root-space")

    def residual_r1(state: Array, params: Array) -> Array:
        return matrix_a @ state + 0.25 * state**3 - params

    def residual_r2(state: Array, params: Array) -> Array:
        return (
            residual_r1(state, params)
            + 0.18 * jnp.sin(matrix_b @ state)
            + (0.12 * params * state**2)
        )

    problem_r2 = nl.NonlinearSystemProblem(
        residual_r2,
        state_space=space,
        residual_space=space,
        problem_id="defect-r2",
    )
    problem_r1 = nl.NonlinearSystemProblem(
        residual_r1,
        state_space=space,
        residual_space=space,
        problem_id="defect-r1",
    )
    linear = la.LinearSolvePolicy(la.DenseLU())
    defect_method = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        growth_limit=4.0,
        linearization_residual=residual_r1,
        linearization_residual_id="first-order-r1",
    )
    derivative_policy = nl.ImplicitRootDerivativePolicy(tangent_linear_policy=linear)
    params = jnp.asarray([1.2, -0.8, 1.5], dtype=jnp.float64)
    initial = jnp.zeros(3, dtype=jnp.float64)
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=80,
    )

    primal = defect_method.solve(
        problem_r2, initial, termination=termination, args=params
    )
    assert bool(primal.successful)
    assert float(jnp.linalg.norm(residual_r2(primal.state, params))) <= 1e-11
    assert float(jnp.linalg.norm(residual_r1(primal.state, params))) > 0.05
    assert defect_method.capabilities.implicit_differentiation
    assert defect_method.method_id == "pseudo-transient-ser/defect-correction"
    assert "linearization=first-order-r1" in primal.provenance.derivative_id
    assert "linearization=first-order-r1" in primal.provenance.notes

    def root_r2(theta: Array) -> Array:
        return nl.implicit_root_result(
            problem_r2,
            initial,
            method=defect_method,
            termination=termination,
            derivative_policy=derivative_policy,
            args=theta,
        ).state

    def root_r1(theta: Array) -> Array:
        return nl.implicit_root_result(
            problem_r1,
            initial,
            method=nl.PseudoTransient(linear=linear, initial_step=1.0),
            termination=termination,
            derivative_policy=derivative_policy,
            args=theta,
        ).state

    tangent_dir = jnp.asarray([0.3, -0.5, 0.2], dtype=jnp.float64)
    weights = jnp.asarray([1.0, -0.7, 0.4], dtype=jnp.float64)

    value, jvp_tangent = jax.jvp(root_r2, (params,), (tangent_dir,))
    grad_r2 = jax.grad(lambda theta: jnp.vdot(weights, root_r2(theta)))(params)
    grad_r1 = jax.grad(lambda theta: jnp.vdot(weights, root_r1(theta)))(params)

    eps = 1e-6
    fd_jvp = (
        root_r2(params + eps * tangent_dir) - root_r2(params - eps * tangent_dir)
    ) / (2.0 * eps)
    fd_grad = jnp.asarray(
        [
            (
                jnp.vdot(weights, root_r2(params + eps * jnp.eye(3)[i]))
                - jnp.vdot(weights, root_r2(params - eps * jnp.eye(3)[i]))
            )
            / (2.0 * eps)
            for i in range(3)
        ],
        dtype=jnp.float64,
    )

    assert jnp.allclose(value, primal.state, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(jvp_tangent, fd_jvp, rtol=1e-6, atol=1e-7)
    assert jnp.allclose(grad_r2, fd_grad, rtol=1e-6, atol=1e-7)
    assert float(jnp.linalg.norm(grad_r2 - grad_r1)) > 0.02

    # Also verify implicit_root_output differentiates exact R_2 and observable.
    def scalar_output(theta: Array) -> Array:
        solved = defect_method.solve(
            problem_r2,
            initial,
            termination=termination,
            args=jax.lax.stop_gradient(theta),
        )
        _, receipt = nl.implicit_root_output(
            solved.state,
            theta,
            jnp.vdot(weights, solved.state) + 0.5 * jnp.sum(theta**2),
            solved.successful,
            residual_and_output=lambda s, p: (
                residual_r2(s, p),
                jnp.vdot(weights, s) + 0.5 * jnp.sum(p**2),
            ),
            root_space=space,
            prepare_linear_solve=lambda op: la.prepare(la.LinearSystem(op), linear),
        )
        return receipt

    output_grad = jax.grad(scalar_output)(params)
    assert jnp.allclose(output_grad, fd_grad + params, rtol=1e-6, atol=1e-7)


def test_linear_setup_and_builder_preconditioning_receive_pseudo_time_shift() -> None:
    space = la.ArraySpace((3,), dtype=jnp.float64, space_id="precond-pt-space")
    diag_scales = jnp.asarray([2.0, 5.0, 10.0], dtype=jnp.float64)
    target = jnp.asarray([4.0, 9.0, 16.0], dtype=jnp.float64)

    def residual(state: Array, args: None) -> Array:
        del args
        return state**2 - target

    def setup(state: Array, args: None) -> la.AbstractLinearOperator:
        del args
        return la.DiagonalLinearOperator(2.0 * state, space=space)

    def mass_factory(state: Array, res: Array, args: None) -> la.AbstractLinearOperator:
        del state, res, args
        return la.DiagonalLinearOperator(diag_scales, space=space)

    # One FGMRES step succeeds iff the Jacobi builder sees the exact shifted diagonal
    # (2 * state + diag_scales / pseudo_step), with dense materialization forbidden.
    one_step_policy = la.LinearSolvePolicy(
        la.FGMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-12, max_steps=1),
        preconditioning=la.PreconditioningPolicy(la.JacobiPreconditionerBuilder()),
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
    )

    problem_with_setup = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        linear_setup=setup,
        problem_id="pt-with-linear-setup",
    )
    method = nl.PseudoTransient(
        linear=one_step_policy,
        initial_step=0.5,
        mass_operator_factory=mass_factory,
        mass_operator_id="diag-mass",
    )
    solved_with_setup = eqx.filter_jit(
        lambda x0: method.solve(
            problem_with_setup, x0, termination=_tight_termination(maximum_steps=40)
        )
    )(jnp.ones(3, dtype=jnp.float64))

    assert bool(solved_with_setup.successful)
    assert jnp.allclose(solved_with_setup.state, jnp.sqrt(target), rtol=1e-9, atol=1e-10)
    assert int(solved_with_setup.diagnostics.linear_iterations) == int(
        solved_with_setup.diagnostics.linear_solves
    )

    # Without problem.linear_setup, a builder sees `operator = J + M / pseudo_step` directly.
    dense_builder_policy = la.LinearSolvePolicy(
        la.GMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-12, max_steps=1),
        preconditioning=la.PreconditioningPolicy(
            la.DenseInversePreconditionerBuilder(), side="right"
        ),
    )
    problem_plain = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        problem_id="pt-builder-direct",
    )
    method_direct = nl.PseudoTransient(
        linear=dense_builder_policy,
        initial_step=0.5,
        mass_operator_factory=mass_factory,
        mass_operator_id="diag-mass",
    )
    solved_direct = method_direct.solve(
        problem_plain,
        jnp.ones(3, dtype=jnp.float64),
        termination=_tight_termination(maximum_steps=40),
    )

    assert bool(solved_direct.successful)
    assert jnp.allclose(solved_direct.state, jnp.sqrt(target), rtol=1e-9, atol=1e-10)
    assert int(solved_direct.diagnostics.linear_iterations) == int(
        solved_direct.diagnostics.linear_solves
    )


def test_linear_reduction_and_peak_reference_handle_nonmonotone_startup() -> None:
    # Non-normal coupling causes unavoidable transient residual growth at small/moderate
    # pseudo steps when starting near the nearly-cancelled state (-50, 1).
    coupling = jnp.asarray([[1.0, 50.0], [0.0, 1.0]], dtype=jnp.float64)

    def residual(state: Array, args: None) -> Array:
        del args
        return coupling @ state + 1e-4 * state**3

    problem = nl.NonlinearSystemProblem(residual, problem_id="nonmonotone-startup")
    initial = jnp.asarray([-50.0, 1.0], dtype=jnp.float64)
    linear = la.LinearSolvePolicy(la.DenseLU())
    termination = _tight_termination(maximum_steps=40)

    monotone = nl.PseudoTransient(
        linear=linear,
        initial_step=0.5,
        minimum_step=1e-3,
        rejection_shrink=0.25,
        acceptance="monotone",
        norm_reference="initial",
    )
    monotone_result = monotone.solve(problem, initial, termination=termination)
    assert not bool(monotone_result.successful)
    assert int(monotone_result.status) == int(nl.NonlinearStatus.LINE_SEARCH_FAILED)

    linear_reduction = nl.PseudoTransient(
        linear=linear,
        initial_step=0.5,
        minimum_step=1e-3,
        rejection_shrink=0.25,
        acceptance="linear-reduction",
        linear_reduction_tolerance=0.9,
        norm_reference="peak",
    )
    lr_result = linear_reduction.solve(problem, initial, termination=termination)
    assert bool(lr_result.successful)
    assert jnp.allclose(lr_result.state, jnp.zeros(2, dtype=jnp.float64), atol=1e-9)
    assert linear_reduction.method_id == "pseudo-transient-ser/linear-reduction"
    assert (
        lr_result.provenance.globalization_id == "pseudo-time-ser:linear-reduction:peak"
    )
    assert "acceptance=linear-reduction" in lr_result.provenance.notes
    assert "norm-reference=peak" in lr_result.provenance.notes

    # Verify norm_reference="peak" uses the startup peak norm (> initial_norm) for
    # relative residual thresholds, stopping earlier than norm_reference="initial".
    rel_term = nl.NonlinearTermination(
        absolute_residual=0.0,
        relative_residual=0.05,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=40,
    )
    peak_rel = linear_reduction.solve(problem, initial, termination=rel_term)
    initial_rel = nl.PseudoTransient(
        linear=linear,
        initial_step=0.5,
        minimum_step=1e-3,
        rejection_shrink=0.25,
        acceptance="linear-reduction",
        norm_reference="initial",
    ).solve(problem, initial, termination=rel_term)

    assert bool(peak_rel.successful)
    assert bool(initial_rel.successful)
    assert float(peak_rel.diagnostics.final_residual_norm) > 0.05 * float(
        peak_rel.diagnostics.initial_residual_norm
    )
    assert int(peak_rel.diagnostics.iterations) < int(initial_rel.diagnostics.iterations)


def test_linear_reduction_accepts_inexact_krylov_steps_meeting_tolerance() -> None:
    size = 8
    diag = jnp.linspace(1.0, 4.0, size, dtype=jnp.float64)
    off = jnp.full((size - 1,), -0.2, dtype=jnp.float64)
    matrix = jnp.diag(diag) + jnp.diag(off, 1) + jnp.diag(off, -1)
    rhs = jnp.ones(size, dtype=jnp.float64)

    def residual(state: Array, args: None) -> Array:
        del args
        return matrix @ state + 0.05 * state**3 - rhs

    # GMRES capped at 1 step cannot reach 1e-12, so diagnostics.converged is False,
    # yet 1 Krylov step reduces the linear residual well below 0.9.
    inexact_linear = la.LinearSolvePolicy(
        la.GMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-12, max_steps=1),
    )
    problem = nl.NonlinearSystemProblem(residual, problem_id="inexact-krylov-lr")
    initial = jnp.zeros(size, dtype=jnp.float64)
    termination = nl.NonlinearTermination(
        absolute_residual=1e-8,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=60,
    )

    monotone = nl.PseudoTransient(
        linear=inexact_linear,
        initial_step=1.0,
        minimum_step=1e-3,
        acceptance="monotone",
    ).solve(problem, initial, termination=termination)
    assert not bool(monotone.successful)

    lr = nl.PseudoTransient(
        linear=inexact_linear,
        initial_step=1.0,
        minimum_step=1e-3,
        acceptance="linear-reduction",
        linear_reduction_tolerance=0.9,
    ).solve(problem, initial, termination=termination)
    assert bool(lr.successful)
    assert float(lr.diagnostics.final_residual_norm) <= 1e-8


def test_per_field_step_relaxation_and_step_limit() -> None:
    # Multi-field PyTree state: "turbulence" must stay strictly positive while
    # "flow" can take an undamped Newton/PTC step.
    def residual(state: dict[str, Array], args: None) -> dict[str, Array]:
        del args
        flow = state["flow"]
        turb = state["turbulence"]
        return {
            "flow": flow - jnp.asarray([3.0, -2.0], dtype=jnp.float64),
            "turbulence": jnp.log(turb) - jnp.asarray([-4.0], dtype=jnp.float64),
        }

    def per_field_relax(
        state: dict[str, Array], direction: dict[str, Array], args: None
    ) -> dict[str, Array]:
        del args
        turb = state["turbulence"]
        d_turb = direction["turbulence"]
        # Prevent turbulence from dropping below 50% of its current positive value,
        # while leaving the flow update completely untouched.
        damped_turb = jnp.maximum(d_turb, -0.5 * turb)
        return {"flow": direction["flow"], "turbulence": damped_turb}

    problem = nl.NonlinearSystemProblem(
        residual,
        trial_validity=lambda s, _: jnp.all(s["turbulence"] > 0.0),
        trial_validity_id="positive-turbulence",
        problem_id="multi-field-relaxation",
    )
    initial = {
        "flow": jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        "turbulence": jnp.asarray([1.0], dtype=jnp.float64),
    }
    linear = la.LinearSolvePolicy(la.DenseLU())
    relaxed = nl.PseudoTransient(
        linear=linear,
        initial_step=1e6,
        growth_limit=2.0,
        step_relaxation=per_field_relax,
        step_relaxation_id="positivity-turb-only",
    )

    # On step 1, raw Newton step for turbulence is -4.0 (would cross 0 to -3.0),
    # while flow moves essentially all the way to [3.0, -2.0] in one step!
    step1 = relaxed.solve(
        problem,
        initial,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=1,
        ),
    )
    assert jnp.allclose(
        step1.state["flow"], jnp.asarray([3.0, -2.0], dtype=jnp.float64), atol=1e-4
    )
    assert jnp.allclose(step1.state["turbulence"], jnp.asarray([0.5], dtype=jnp.float64))
    assert int(step1.diagnostics.domain_failures) == 0

    full = relaxed.solve(
        problem, initial, termination=_tight_termination(maximum_steps=60)
    )
    assert bool(full.successful)
    assert jnp.allclose(
        full.state["flow"], jnp.asarray([3.0, -2.0], dtype=jnp.float64), atol=1e-9
    )
    assert jnp.allclose(
        full.state["turbulence"],
        jnp.asarray([jnp.exp(-4.0)], dtype=jnp.float64),
        atol=1e-9,
    )
    assert int(full.diagnostics.domain_failures) == 0
    assert "step-relaxation=positivity-turb-only" in full.provenance.notes

    # Also verify problem.step_limit scales the direction cleanly and rejects invalid bounds.
    limited_problem = nl.NonlinearSystemProblem(
        lambda state, _: state - jnp.asarray([4.0], dtype=jnp.float64),
        step_limit=lambda state, direction, _: jnp.asarray(0.5, dtype=jnp.float64),
        step_limit_id="half-step-limit",
        problem_id="step-limited-pt",
    )
    limited_one = nl.PseudoTransient(
        linear=linear,
        initial_step=1e8,
    ).solve(
        limited_problem,
        jnp.asarray([0.0], dtype=jnp.float64),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=1,
        ),
    )
    assert jnp.allclose(
        limited_one.state, jnp.asarray([2.0], dtype=jnp.float64), atol=1e-5
    )

    invalid_limit_problem = nl.NonlinearSystemProblem(
        lambda state, _: state - jnp.asarray([4.0], dtype=jnp.float64),
        step_limit=lambda state, direction, _: jnp.asarray(-0.2, dtype=jnp.float64),
        step_limit_id="invalid-negative-limit",
        problem_id="invalid-step-limit-pt",
    )
    invalid_limit_result = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        minimum_step=0.5,
        rejection_shrink=0.25,
    ).solve(
        invalid_limit_problem,
        jnp.asarray([0.0], dtype=jnp.float64),
        termination=_tight_termination(maximum_steps=5),
    )
    assert not bool(invalid_limit_result.successful)
    assert int(invalid_limit_result.diagnostics.domain_failures) >= 1
    assert jnp.array_equal(
        invalid_limit_result.state, jnp.asarray([0.0], dtype=jnp.float64)
    )


def test_stalled_steps_detects_frozen_residual_and_resets_on_progress() -> None:
    # Constant nonzero residual has zero Jacobian: shifted operator (1/dt) I gives
    # nonzero step -dt * c while residual norm stays bitwise identical.
    constant = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    frozen_problem = nl.NonlinearSystemProblem(
        lambda state, _: jnp.broadcast_to(constant, state.shape),
        problem_id="frozen-residual",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        acceptance="linear-reduction",
        stalled_steps=3,
    )
    result = method.solve(
        frozen_problem,
        jnp.zeros(2, dtype=jnp.float64),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-8,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=20,
        ),
    )

    assert not bool(result.successful)
    assert int(result.status) == int(nl.NonlinearStatus.RESIDUAL_STAGNATION)
    assert int(result.diagnostics.iterations) == 3
    assert int(result.diagnostics.accepted_steps) == 3
    assert "stalled-steps=3" in result.provenance.notes

    # Normal converging problem never triggers stalled_steps.
    converging = method.solve(
        nl.NonlinearSystemProblem(lambda state, _: state**2 - jnp.asarray([4.0, 9.0])),
        jnp.ones(2, dtype=jnp.float64),
        termination=_tight_termination(maximum_steps=30),
    )
    assert bool(converging.successful)


def test_observable_settled_policy_honors_residual_gate_and_stops_cleanly() -> None:
    # State = [fast, slow]:
    # - fast converges almost immediately and drives the observable (C_L, C_D)
    # - slow decays monotonically by ~0.5x per step and dominates the residual norm
    def residual(state: Array, args: None) -> Array:
        del args
        fast = state[0] - 2.0
        slow = state[1]
        return jnp.asarray([fast, slow], dtype=state.dtype)

    def mass_factory(state: Array, res: Array, args: None) -> la.AbstractLinearOperator:
        del state, res, args
        return la.DiagonalLinearOperator(
            jnp.asarray([1e-3, 1.0], dtype=jnp.float64),
            space=la.ArraySpace((2,), dtype=jnp.float64),
        )

    def observable(state: Array, args: None) -> Array:
        del args
        return jnp.asarray(
            [state[0] + 1e-6 * state[1], 0.25 * state[0]], dtype=state.dtype
        )

    problem = nl.NonlinearSystemProblem(
        residual,
        state_space=la.ArraySpace((2,), dtype=jnp.float64),
        residual_space=la.ArraySpace((2,), dtype=jnp.float64),
        problem_id="observable-settled-problem",
    )
    initial = jnp.asarray([2.0, 10.0], dtype=jnp.float64)
    linear = la.LinearSolvePolicy(la.DenseLU())

    # Tight residual termination alone would need many more steps to reach 1e-14.
    very_tight = nl.NonlinearTermination(
        absolute_residual=1e-14,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=50,
    )

    # 1. Refuses to stop early while residual is above relative_residual_gate,
    #    even though the observable is already flat across > window steps!
    gated_policy = nl.ObservableSettledPolicy(
        observable=observable,
        window=3,
        tolerance=1e-3,
        relative_residual_gate=1e-6,
        policy_id="cl-cd-strict-gate",
    )
    gated_method = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        growth_limit=1.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="two-scale-mass",
        observable_settled=gated_policy,
    )
    blocked = gated_method.solve(
        problem,
        initial,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-14,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=5,
        ),
    )
    assert not bool(blocked.successful)
    assert int(blocked.status) == int(nl.NonlinearStatus.MAXIMUM_STEPS_REACHED)
    assert float(blocked.diagnostics.final_residual_norm) > 1e-6 * float(
        blocked.diagnostics.initial_residual_norm
    )

    # 2. Stops cleanly with SUCCESS once residual crosses relative_residual_gate
    #    and observable peak-to-peak spread is within tolerance across window steps.
    settled_policy = nl.ObservableSettledPolicy(
        observable=observable,
        window=3,
        tolerance=1e-3,
        relative_residual_gate=0.1,
        policy_id="cl-cd-settled",
    )
    settled_method = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        growth_limit=1.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="two-scale-mass",
        observable_settled=settled_policy,
    )
    result = eqx.filter_jit(
        lambda x0: settled_method.solve(problem, x0, termination=very_tight)
    )(initial)
    assert bool(result.successful)
    assert int(result.status) == int(nl.NonlinearStatus.SUCCESS)
    assert int(result.diagnostics.accepted_steps) >= 3
    assert float(result.diagnostics.final_residual_norm) <= 0.1 * float(
        result.diagnostics.initial_residual_norm
    )
    assert float(result.diagnostics.final_residual_norm) > 1e-10
    assert "observable-settled=cl-cd-settled" in result.provenance.notes

    # 3. Array-bearing StrictModule observable works cleanly under eqx.filter_jit.
    weighted_policy = nl.ObservableSettledPolicy(
        observable=_WeightedObservable(jnp.asarray([1.0, 1e-6], dtype=jnp.float64)),
        window=3,
        tolerance=1e-3,
        relative_residual_gate=0.1,
        policy_id="weighted-module-obs",
    )
    weighted_method = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        growth_limit=1.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="two-scale-mass",
        observable_settled=weighted_policy,
    )
    weighted_result = eqx.filter_jit(
        lambda m, x0: m.solve(problem, x0, termination=very_tight)
    )(weighted_method, initial)
    assert bool(weighted_result.successful)

    # 4. Non-finite observable value refuses to declare settledness.
    nan_policy = nl.ObservableSettledPolicy(
        observable=lambda state, _: jnp.asarray([jnp.nan], dtype=state.dtype),
        window=2,
        tolerance=1e3,
        relative_residual_gate=1.0,
        policy_id="nan-observable",
    )
    nan_result = nl.PseudoTransient(
        linear=linear,
        initial_step=1.0,
        growth_limit=1.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="two-scale-mass",
        observable_settled=nan_policy,
    ).solve(
        problem,
        initial,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-14,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=4,
        ),
    )
    assert not bool(nan_result.successful)


def test_validation_rejects_invalid_parameters_and_mismatched_ids() -> None:
    identity_fn = lambda s, a: s
    relax_fn = lambda s, d, a: d
    mass_fn = lambda s, r, a: la.IdentityLinearOperator(la.PyTreeSpace(s))

    # ObservableSettledPolicy validation
    with pytest.raises(TypeError, match="observable must be callable"):
        nl.ObservableSettledPolicy(
            observable="not-callable",  # ty: ignore[invalid-argument-type]
            policy_id="bad",
        )
    with pytest.raises(TypeError, match="window must be an exact integer"):
        nl.ObservableSettledPolicy(
            observable=identity_fn,
            window=True,
            policy_id="bad",
        )
    with pytest.raises(ValueError, match="window must be at least 2"):
        nl.ObservableSettledPolicy(observable=identity_fn, window=1, policy_id="bad")
    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        nl.ObservableSettledPolicy(observable=identity_fn, tolerance=0.0, policy_id="bad")
    with pytest.raises(
        ValueError, match="relative_residual_gate must be finite and positive"
    ):
        nl.ObservableSettledPolicy(
            observable=identity_fn, relative_residual_gate=-1e-2, policy_id="bad"
        )
    with pytest.raises(ValueError, match="policy_id must be a non-empty string"):
        nl.ObservableSettledPolicy(observable=identity_fn, policy_id="")
    with pytest.raises(TypeError, match="policy_id must be a string"):
        nl.ObservableSettledPolicy(
            observable=identity_fn,
            policy_id=123,  # ty: ignore[invalid-argument-type]
        )

    # PseudoTransient paired-ID validation
    with pytest.raises(ValueError, match="mass_operator_factory and mass_operator_id"):
        nl.PseudoTransient(mass_operator_factory=mass_fn)
    with pytest.raises(ValueError, match="mass_operator_factory and mass_operator_id"):
        nl.PseudoTransient(mass_operator_id="mass")
    with pytest.raises(TypeError, match="mass_operator_factory must be callable"):
        nl.PseudoTransient(
            mass_operator_factory="bad",  # ty: ignore[invalid-argument-type]
            mass_operator_id="mass",
        )
    with pytest.raises(ValueError, match="mass_operator_id must be a non-empty string"):
        nl.PseudoTransient(mass_operator_factory=mass_fn, mass_operator_id="")

    with pytest.raises(
        ValueError, match="linearization_residual and linearization_residual_id"
    ):
        nl.PseudoTransient(linearization_residual=identity_fn)
    with pytest.raises(
        ValueError, match="linearization_residual and linearization_residual_id"
    ):
        nl.PseudoTransient(linearization_residual_id="lhs")

    with pytest.raises(ValueError, match="step_relaxation and step_relaxation_id"):
        nl.PseudoTransient(step_relaxation=relax_fn)
    with pytest.raises(ValueError, match="step_relaxation and step_relaxation_id"):
        nl.PseudoTransient(step_relaxation_id="relax")

    # Selectors and scalar controls
    with pytest.raises(ValueError, match="acceptance"):
        nl.PseudoTransient(
            acceptance="invalid"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="norm_reference"):
        nl.PseudoTransient(
            norm_reference="invalid"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="linear_reduction_tolerance"):
        nl.PseudoTransient(linear_reduction_tolerance=0.0)
    with pytest.raises(ValueError, match="linear_reduction_tolerance"):
        nl.PseudoTransient(linear_reduction_tolerance=1.2)
    with pytest.raises(TypeError, match="linear_reduction_tolerance"):
        nl.PseudoTransient(linear_reduction_tolerance=True)
    with pytest.raises(ValueError, match="stalled_steps must be at least 2"):
        nl.PseudoTransient(stalled_steps=1)
    with pytest.raises(TypeError, match="stalled_steps must be an exact integer"):
        nl.PseudoTransient(stalled_steps=True)
    with pytest.raises(TypeError, match="observable_settled must be"):
        nl.PseudoTransient(
            observable_settled=object()  # ty: ignore[invalid-argument-type]
        )

    # Runtime validation for mass_operator_factory return and observable shape/dtype
    problem = nl.NonlinearSystemProblem(lambda s, _: s - 1.0)
    term = _tight_termination(maximum_steps=5)
    with pytest.raises(TypeError, match="must return an AbstractLinearOperator"):
        nl.PseudoTransient(
            mass_operator_factory=lambda s, r, a: "bad",  # ty: ignore[invalid-argument-type]
            mass_operator_id="bad-mass",
        ).solve(problem, jnp.zeros(2, dtype=jnp.float64), termination=term)

    with pytest.raises(ValueError, match="scalar or 1D array"):
        nl.PseudoTransient(
            observable_settled=nl.ObservableSettledPolicy(
                observable=lambda s, _: jnp.ones((2, 2), dtype=jnp.float64),
                policy_id="bad-2d-obs",
            )
        ).solve(problem, jnp.zeros(2, dtype=jnp.float64), termination=term)

    with pytest.raises(TypeError, match="real floating values"):
        nl.PseudoTransient(
            observable_settled=nl.ObservableSettledPolicy(
                observable=lambda s, _: jnp.asarray([1, 2], dtype=jnp.int32),
                policy_id="bad-int-obs",
            )
        ).solve(problem, jnp.zeros(2, dtype=jnp.float64), termination=term)

    # linear_setup without preconditioning policy fails closed
    setup_problem = nl.NonlinearSystemProblem(
        lambda s, _: s - 1.0,
        linear_setup=lambda s, _: la.IdentityLinearOperator(la.PyTreeSpace(s)),
    )
    with pytest.raises(ValueError, match="preconditioning policy"):
        nl.PseudoTransient(linear=la.LinearSolvePolicy(la.DenseLU())).solve(
            setup_problem, jnp.zeros(2, dtype=jnp.float64), termination=term
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_pseudo_transient_extensions_are_strict_jax_and_jit_compatible(
    dtype: Any,
) -> None:
    space = la.ArraySpace((2,), dtype=dtype, space_id=f"strict-pt-{dtype}")
    target = jnp.asarray([4.0, 9.0], dtype=dtype)
    scales = jnp.asarray([1.0, 4.0], dtype=dtype)

    def residual_r1(state: Array, args: None) -> Array:
        del args
        return state**2 - target

    def residual_r2(state: Array, args: None) -> Array:
        del args
        return state**2 - target + jnp.asarray(0.05, dtype=dtype) * jnp.sin(state)

    def mass_factory(state: Array, res: Array, args: None) -> la.AbstractLinearOperator:
        del state, res, args
        return la.DiagonalLinearOperator(scales, space=space)

    def relax(state: Array, direction: Array, args: None) -> Array:
        del state, args
        return jnp.clip(
            direction,
            jnp.asarray(-2.0, dtype=dtype),
            jnp.asarray(2.0, dtype=dtype),
        )

    problem = nl.NonlinearSystemProblem(
        residual_r2,
        state_space=space,
        residual_space=space,
        problem_id=f"strict-pt-problem-{dtype}",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        growth_limit=4.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="strict-mass",
        linearization_residual=residual_r1,
        linearization_residual_id="strict-r1",
        acceptance="linear-reduction",
        linear_reduction_tolerance=0.9,
        norm_reference="peak",
        step_relaxation=relax,
        step_relaxation_id="strict-clip",
        stalled_steps=5,
        observable_settled=nl.ObservableSettledPolicy(
            observable=lambda s, _: jnp.sum(s),
            window=2,
            tolerance=1e-5,
            relative_residual_gate=1e-4,
            policy_id="strict-sum",
        ),
    )
    tol = 1e-5 if dtype == jnp.float32 else 1e-10
    termination = nl.NonlinearTermination(
        absolute_residual=tol,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=50,
    )

    @jax.jit
    def run(x0: Array) -> nl.NonlinearResult:
        return method.solve(problem, x0, termination=termination)

    result = run(jnp.ones(2, dtype=dtype))
    assert bool(result.successful)
    assert result.state.dtype == jnp.dtype(dtype)
    assert float(result.diagnostics.final_residual_norm) <= 1e-3
    assert float(jnp.linalg.norm(residual_r2(result.state, None))) <= 1e-3
    assert phx.nonlinear.ObservableSettledPolicy is nl.ObservableSettledPolicy


def test_linear_reduction_rejects_breakdown_and_singular_linear_solves() -> None:
    space = la.ArraySpace((2,), dtype=jnp.float64, space_id="linear-failure-space")
    zero_mass = lambda state, res, args: la.DiagonalLinearOperator(
        jnp.zeros(2, dtype=jnp.float64), space=space
    )
    term = _tight_termination(maximum_steps=10)

    # 1. BiCGStab breakdown on a skew-symmetric linear operator produces finite
    #    relative_residual == 1.0 with status == BREAKDOWN. Even with
    #    linear_reduction_tolerance == 1.0, linear-reduction must refuse it.
    skew = jnp.asarray([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.float64)
    skew_rhs = jnp.asarray([-1.0, 0.0], dtype=jnp.float64)
    breakdown_problem = nl.NonlinearSystemProblem(
        lambda state, _: skew @ state - skew_rhs,
        state_space=space,
        residual_space=space,
        problem_id="bicgstab-breakdown",
    )
    breakdown_method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.BiCGStab()),
        initial_step=0.5,
        minimum_step=0.25,
        rejection_shrink=0.25,
        mass_operator_factory=zero_mass,
        mass_operator_id="zero-mass",
        acceptance="linear-reduction",
        linear_reduction_tolerance=1.0,
    )
    breakdown_result = breakdown_method.solve(
        breakdown_problem, jnp.zeros(2, dtype=jnp.float64), termination=term
    )
    assert not bool(breakdown_result.successful)
    assert int(breakdown_result.diagnostics.accepted_steps) == 0
    assert int(breakdown_result.diagnostics.final_linear_status) == int(
        la.LinearSolveStatus.BREAKDOWN
    )
    assert int(breakdown_result.status) == int(nl.NonlinearStatus.LINE_SEARCH_FAILED)
    assert jnp.array_equal(breakdown_result.state, jnp.zeros(2, dtype=jnp.float64))

    # 2. Singular Jacobian + zero mass produces LinearSolveStatus.SINGULAR and must
    #    be rejected even under linear-reduction.
    singular = jnp.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64)
    singular_problem = nl.NonlinearSystemProblem(
        lambda state, _: singular @ state - jnp.ones(2, dtype=jnp.float64),
        state_space=space,
        residual_space=space,
        problem_id="dense-singular",
    )
    singular_method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        minimum_step=0.25,
        rejection_shrink=0.25,
        mass_operator_factory=zero_mass,
        mass_operator_id="zero-mass",
        acceptance="linear-reduction",
        linear_reduction_tolerance=1.0,
    )
    singular_result = singular_method.solve(
        singular_problem, jnp.zeros(2, dtype=jnp.float64), termination=term
    )
    assert not bool(singular_result.successful)
    assert int(singular_result.diagnostics.accepted_steps) == 0
    assert int(singular_result.diagnostics.final_linear_status) == int(
        la.LinearSolveStatus.SINGULAR
    )
    assert int(singular_result.status) == int(nl.NonlinearStatus.LINE_SEARCH_FAILED)
    assert jnp.array_equal(singular_result.state, jnp.zeros(2, dtype=jnp.float64))


def test_stalled_steps_works_under_monotone_and_does_not_reset_on_rejection() -> None:
    constant = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    frozen_problem = nl.NonlinearSystemProblem(
        lambda state, _: jnp.broadcast_to(constant, state.shape),
        problem_id="monotone-stalled-frozen",
    )
    termination = nl.NonlinearTermination(
        absolute_residual=1e-8,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=20,
    )

    # Under monotone acceptance, rejected non-improving steps increment stall_count
    # and terminate with RESIDUAL_STAGNATION well before hitting minimum_step.
    monotone_stalled = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=1.0,
        minimum_step=1e-12,
        rejection_shrink=0.5,
        acceptance="monotone",
        stalled_steps=3,
    )
    monotone_result = monotone_stalled.solve(
        frozen_problem, jnp.zeros(2, dtype=jnp.float64), termination=termination
    )
    assert not bool(monotone_result.successful)
    assert int(monotone_result.status) == int(nl.NonlinearStatus.RESIDUAL_STAGNATION)
    assert int(monotone_result.diagnostics.iterations) == 3
    assert int(monotone_result.diagnostics.rejected_steps) == 3

    # Under linear-reduction, a rejected step between non-improving accepted steps
    # must not reset stall_count.
    # Step 1 (x0 = 0): bound=1.0 -> accepted non-improving (x0 = -0.5), stall_count=1.
    # Step 2 (x0 = -0.5): bound=-0.5 -> rejected (x0 stays -0.5), stall_count=2.
    # Step 3 (x0 = -0.5): wait — flip via pseudo_step < 0.3 on step 2 or state-based!
    # Use state[0] < -0.25 with step_limit returning -0.1 so step 1 is accepted
    # (non-improving, x0 moves from 0 to -0.5) and steps 2-3 are rejected, hitting
    # stall_count == 3 at iteration 3 without resetting on rejection.
    mixed_problem = nl.NonlinearSystemProblem(
        lambda state, _: jnp.broadcast_to(constant, state.shape),
        step_limit=lambda state, direction, _: jnp.where(
            state[0] < -0.25,
            jnp.asarray(-0.1, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        ),
        step_limit_id="reject-after-first",
        problem_id="mixed-stalled",
    )
    lr_stalled = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        minimum_step=1e-12,
        rejection_shrink=0.5,
        acceptance="linear-reduction",
        stalled_steps=3,
    )
    mixed_result = lr_stalled.solve(
        mixed_problem, jnp.zeros(2, dtype=jnp.float64), termination=termination
    )
    assert not bool(mixed_result.successful)
    assert int(mixed_result.status) == int(nl.NonlinearStatus.RESIDUAL_STAGNATION)
    assert int(mixed_result.diagnostics.iterations) == 3
    assert int(mixed_result.diagnostics.accepted_steps) == 1
    assert int(mixed_result.diagnostics.rejected_steps) == 2


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128], ids=["c64", "c128"])
def test_complex_state_with_step_limit_under_strict_jax(dtype: Any) -> None:
    real_dtype = jnp.real(jnp.zeros((), dtype=dtype)).dtype
    target = jnp.asarray([3.0 + 4.0j, -1.0 + 2.0j], dtype=dtype)
    space = la.ArraySpace((2,), dtype=dtype, space_id=f"complex-pt-{dtype}")

    problem = nl.NonlinearSystemProblem(
        lambda state, _: state**2 - target,
        state_space=space,
        residual_space=space,
        step_limit=lambda state, direction, _: jnp.asarray(0.5, dtype=real_dtype),
        step_limit_id="half-complex-step",
        problem_id=f"complex-step-limit-{dtype}",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=1.0,
        growth_limit=4.0,
    )
    tol = 1e-4 if dtype == jnp.complex64 else 1e-10
    result = method.solve(
        problem,
        jnp.asarray([1.5 + 1.0j, 0.5 + 1.0j], dtype=dtype),
        termination=nl.NonlinearTermination(
            absolute_residual=tol,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=60,
        ),
    )

    assert bool(result.successful)
    assert result.state.dtype == jnp.dtype(dtype)
    assert jnp.allclose(result.state**2, target, rtol=1e-4, atol=tol * 10.0)


def test_observable_settled_refuses_implicit_differentiation_and_records_provenance() -> (
    None
):
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state**2 - target,
        problem_id="obs-implicit-refusal",
    )
    policy = nl.ObservableSettledPolicy(
        observable=lambda state, _: jnp.sum(state),
        window=3,
        tolerance=1e-4,
        relative_residual_gate=0.05,
        policy_id="cl-cd-gate",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        observable_settled=policy,
    )
    assert not method.capabilities.implicit_differentiation

    with pytest.raises(
        ValueError, match="does not support implicit root differentiation"
    ):
        nl.implicit_root_result(
            problem,
            jnp.ones(2, dtype=jnp.float64),
            method=method,
            termination=_tight_termination(maximum_steps=20),
            derivative_policy=nl.ImplicitRootDerivativePolicy(
                tangent_linear_policy=la.LinearSolvePolicy(la.DenseLU())
            ),
            args=jnp.asarray([4.0, 9.0], dtype=jnp.float64),
        )

    result = method.solve(
        problem,
        jnp.ones(2, dtype=jnp.float64),
        termination=_tight_termination(maximum_steps=40),
        args=jnp.asarray([4.0, 9.0], dtype=jnp.float64),
    )
    assert bool(result.successful)
    notes = result.provenance.notes
    assert "observable-settled=cl-cd-gate" in notes
    assert "observable-window=3" in notes
    assert "observable-tolerance=0.0001" in notes
    assert "observable-residual-gate=0.05" in notes


def test_initial_domain_failure_and_evaluation_budget_statuses() -> None:
    positive_problem = nl.NonlinearSystemProblem(
        lambda state, _: state**2 - 4.0,
        trial_validity=lambda state, _: jnp.all(state > 0.0),
        trial_validity_id="positive-state",
        problem_id="initial-domain-check",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
    )
    term = _tight_termination(maximum_steps=20)

    # Finite but domain-invalid initial state -> UNRECOVERABLE_DOMAIN_FAILURE.
    domain_bad = method.solve(
        positive_problem, jnp.asarray([-1.0], dtype=jnp.float64), termination=term
    )
    assert not bool(domain_bad.successful)
    assert int(domain_bad.status) == int(nl.NonlinearStatus.UNRECOVERABLE_DOMAIN_FAILURE)
    assert int(domain_bad.diagnostics.iterations) == 0
    assert int(domain_bad.diagnostics.domain_failures) == 1
    assert int(domain_bad.diagnostics.nonfinite_trials) == 0

    # Non-finite initial state -> NONFINITE_INPUT.
    nan_bad = method.solve(
        positive_problem, jnp.asarray([jnp.nan], dtype=jnp.float64), termination=term
    )
    assert not bool(nan_bad.successful)
    assert int(nan_bad.status) == int(nl.NonlinearStatus.NONFINITE_INPUT)
    assert int(nan_bad.diagnostics.nonfinite_trials) == 1

    # Evaluation budget exhausted before maximum_steps -> MAXIMUM_EVALUATIONS_REACHED.
    budget_problem = nl.NonlinearSystemProblem(
        lambda state, _: state**2 - jnp.asarray([4.0, 9.0], dtype=jnp.float64),
        problem_id="eval-budget-check",
    )
    budget_result = method.solve(
        budget_problem,
        jnp.ones(2, dtype=jnp.float64),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=50,
            maximum_evaluations=3,
        ),
    )
    assert not bool(budget_result.successful)
    assert int(budget_result.status) == int(
        nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED
    )
    assert int(budget_result.diagnostics.iterations) < 50


def test_distinct_spaces_mass_operator_and_has_aux_defect_correction() -> None:
    state_space = la.ArraySpace((2,), dtype=jnp.float64, space_id="distinct-state")
    residual_space = la.ArraySpace((2,), dtype=jnp.float64, space_id="distinct-residual")
    assert not state_space.compatible(residual_space)
    target = jnp.asarray([4.0, 9.0], dtype=jnp.float64)

    def residual_r1(state: Array, args: None) -> Array:
        del args
        return state**2 - target

    def residual_r2_aux(state: Array, args: None) -> tuple[Array, dict[str, Array]]:
        del args
        res = state**2 - target + 0.1 * jnp.sin(state)
        return res, {"double_state": 2.0 * state}

    def mass_factory(state: Array, res: Array, args: None) -> la.AbstractLinearOperator:
        del state, res, args
        return la.DenseLinearOperator(
            jnp.diag(jnp.asarray([1.0, 2.0], dtype=jnp.float64)),
            source=state_space,
            target=residual_space,
        )

    problem = nl.NonlinearSystemProblem(
        residual_r2_aux,
        state_space=state_space,
        residual_space=residual_space,
        has_aux=True,
        problem_id="distinct-spaces-has-aux-defect",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=0.5,
        growth_limit=4.0,
        mass_operator_factory=mass_factory,
        mass_operator_id="mapped-diagonal-mass",
        linearization_residual=residual_r1,
        linearization_residual_id="first-order-no-aux",
    )
    result = method.solve(
        problem,
        jnp.ones(2, dtype=jnp.float64),
        termination=_tight_termination(maximum_steps=50),
    )

    assert bool(result.successful)
    expected_res, expected_aux = residual_r2_aux(result.state, None)
    assert float(jnp.linalg.norm(expected_res)) <= 1e-10
    assert jnp.allclose(result.auxiliary["double_state"], expected_aux["double_state"])


def test_rejected_step_preserves_final_step_norm_and_skips_invalid_bound_eval() -> None:
    # Step 1 (x = 0 -> 0.5): valid bound 0.5, accepted with step_norm == 0.5.
    # Step 2 (x = 0.5): step_limit returns -0.2 (invalid bound) -> step rejected,
    # problem.evaluate is NOT called on the invalid bound, and final_step_norm
    # retains the accepted step 1 norm (0.5), never overwritten by 0.0 / rejected norm.
    def residual(state: Array, args: None) -> Array:
        del args
        return state - jnp.asarray([1.0], dtype=jnp.float64)

    def step_limit(state: Array, direction: Array, args: None) -> Array:
        del direction, args
        return jnp.where(
            state[0] > 0.25,
            jnp.asarray(-0.2, dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
        )

    problem = nl.NonlinearSystemProblem(
        residual,
        step_limit=step_limit,
        step_limit_id="accept-one-then-invalid-bound",
        problem_id="rejected-step-norm-and-bound-guard",
    )
    method = nl.PseudoTransient(
        linear=la.LinearSolvePolicy(la.DenseLU()),
        initial_step=1e8,
        minimum_step=1e-12,
        rejection_shrink=0.5,
    )
    result = method.solve(
        problem,
        jnp.asarray([0.0], dtype=jnp.float64),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
        ),
    )

    assert not bool(result.successful)
    assert int(result.diagnostics.accepted_steps) == 1
    assert int(result.diagnostics.rejected_steps) == 1
    assert int(result.diagnostics.domain_failures) == 1
    assert jnp.allclose(result.state, jnp.asarray([0.5], dtype=jnp.float64), atol=1e-5)
    assert float(result.diagnostics.final_step_norm) == pytest.approx(0.5, rel=1e-5)
    # 1 initial eval + 2 evals on step 1 (1 jacobian + 1 candidate) + 1 eval on step 2
    # (1 jacobian + 0 skipped candidate eval because bound_valid is False) = 4.
    assert int(result.diagnostics.residual_evaluations) == 4
