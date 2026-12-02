from __future__ import annotations

from typing import Any, final

import equinox as eqx
import jax.numpy as jnp
import pytest

import phydrax as phx


def _termination(steps: Any = 80) -> Any:
    return phx.optim.OptimizationTermination(
        absolute_optimality=2.0e-5,
        relative_optimality=0.0,
        absolute_step=1.0e-11,
        relative_step=0.0,
        maximum_steps=steps,
    )


def _problem(*, state_dependent: Any = False) -> Any:
    constraint = phx.optim.StateDesignConstraint(
        (
            (lambda state, design, _: state)
            if state_dependent
            else (lambda state, design, _: design)
        ),
        upper=0.8 if state_dependent else 1.0,
        constraint_id="state-limit" if state_dependent else "design-limit",
        depends_on_state=state_dependent,
    )
    return phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (state - 2.0) ** 2 + 0.1 * design**2,
        design_bounds=phx.optim.Bounds(0.05, 3.0),
        constraints=(constraint,),
        problem_id="analytic-constrained-state-design",
    )


def test_reduced_mma_solves_design_only_constraint_with_adjoint_gradient() -> None:
    result = phx.optim.solve_state_design(
        _problem(),
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(),
        termination=_termination(),
    )

    assert result.successful
    assert float(result.design) == pytest.approx(1.0, abs=3.0e-4)
    assert float(result.state) == pytest.approx(1.0, abs=3.0e-4)
    assert result.certificate is not None
    assert result.certificate.inequality_sources == ("design-limit:upper",)
    assert result.diagnostics.primal_feasibility <= 2.0e-5
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)


def test_reduced_mma_solves_state_dependent_constraint() -> None:
    result = phx.optim.solve_state_design(
        _problem(state_dependent=True),
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(),
        termination=_termination(steps=100),
    )

    assert result.successful
    assert float(result.design) == pytest.approx(0.8, abs=4.0e-4)
    assert float(result.state) == pytest.approx(0.8, abs=4.0e-4)
    assert result.diagnostics.linear_solves >= result.diagnostics.iterations


def test_other_state_design_methods_reject_unhandled_constraints() -> None:
    problem = _problem()
    with pytest.raises(ValueError, match="use ReducedMMA"):
        phx.optim.solve_state_design(
            problem,
            jnp.asarray(0.5),
            jnp.asarray(0.5),
            method=phx.optim.ReducedAdjoint(),
            termination=_termination(steps=2),
        )
    with pytest.raises(ValueError, match="does not support"):
        phx.optim.solve_state_design(
            problem,
            jnp.asarray(0.5),
            jnp.asarray(0.5),
            method=phx.optim.SimultaneousKKT(),
            termination=_termination(steps=2),
        )


def test_state_design_constraint_requires_scalar_finite_inequality_for_reduced_mma() -> (
    None
):
    vector_constraint = phx.optim.StateDesignConstraint(
        lambda state, design, _: jnp.stack((design, state)),
        upper=1.0,
        constraint_id="vector",
    )
    problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (state - 1.0) ** 2,
        design_bounds=phx.optim.Bounds(0.0, 2.0),
        constraints=(vector_constraint,),
    )
    with pytest.raises(ValueError, match="scalar"):
        phx.optim.solve_state_design(
            problem,
            jnp.asarray(0.5),
            jnp.asarray(0.5),
            method=phx.optim.ReducedMMA(),
            termination=_termination(steps=2),
        )


@final
class _BarrierStateSolver(phx.optim.AbstractStateSolver):
    """Exact solver below ``barrier`` that returns nonfinite rejected state above it."""

    barrier: float = eqx.field(static=True)

    def __init__(self, barrier: float, /) -> None:
        self.barrier = float(barrier)

    @property
    def method_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return f"barrier-state-solver/{self.barrier}"

    def solve(
        self,
        problem: phx.optim.StateDesignProblem,
        design: Any,
        initial_state: Any,
        /,
        *,
        args: Any,
    ) -> phx.optim.StateEquationResult:
        del initial_state
        valid = jnp.all(design <= self.barrier)
        state = jnp.where(valid, design, jnp.full_like(design, jnp.nan))
        residual = problem.residual(state, design, args)
        status = jnp.where(
            valid,
            int(phx.optim.OptimizationStatus.SUCCESS),
            int(phx.optim.OptimizationStatus.BACKEND_FAILED),
        ).astype(jnp.int32)
        acceptance = problem.state_evidence(
            state,
            design,
            residual,
            status,
            reference_norm=jnp.asarray(1.0, dtype=design.dtype),
            args=args,
        )
        return phx.optim.StateEquationResult(
            state,
            residual,
            status,
            phx.optim.OptimizationDiagnostics(
                iterations=jnp.asarray(1, dtype=jnp.int32),
                linear_iterations=jnp.asarray(1, dtype=jnp.int32),
            ),
            acceptance,
        )


def test_reduced_mma_gcmma_nonconvex_convergence() -> None:
    constraint = phx.optim.StateDesignConstraint(
        lambda state, design, _: state + 0.1 * jnp.cos(5.0 * state),
        upper=1.1,
        constraint_id="nonconvex-state-limit",
        depends_on_state=True,
    )
    problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (
            (state - 1.4) ** 2 + 1.5 * jnp.sin(5.0 * state) + 0.2 * design**2
        ),
        design_bounds=phx.optim.Bounds(0.1, 2.5),
        constraints=(constraint,),
        problem_id="nonconvex-state-design-gcmma",
    )
    policy = phx.optim.MMAPolicy(
        globalization="gcmma",
        move_limit=0.8,
        max_inner_steps=12,
    )
    result = phx.optim.solve_state_design(
        problem,
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(policy=policy),
        termination=_termination(steps=180),
    )

    assert result.successful
    assert result.state_acceptance.accepted
    assert result.provenance.globalization == (
        "reduced-globally-convergent-moving-asymptotes"
    )
    assert float(result.diagnostics.primal_feasibility) <= 2.0e-5
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    assert result.method_evidence.inner_iterations is not None
    assert int(result.method_evidence.inner_iterations) > 0


def test_reduced_mma_gcmma_state_failure_rejection_and_recovery() -> None:
    constraint = phx.optim.StateDesignConstraint(
        lambda state, design, _: design,
        upper=1.8,
        constraint_id="design-cap",
        depends_on_state=False,
    )
    problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (state - 2.0) ** 2 + 0.05 * design**2,
        state_solver=_BarrierStateSolver(1.15),
        design_bounds=phx.optim.Bounds(0.05, 3.0),
        constraints=(constraint,),
        problem_id="barrier-state-design-gcmma",
    )
    policy = phx.optim.MMAPolicy(
        globalization="gcmma",
        move_limit=0.7,
        minimum_move=1.0e-3,
        max_inner_steps=12,
    )
    result = phx.optim.solve_state_design(
        problem,
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(policy=policy),
        termination=_termination(steps=25),
    )

    assert bool(result.state_acceptance.accepted)
    assert bool(jnp.isfinite(result.design))
    assert bool(jnp.isfinite(result.state))
    assert float(result.design) <= 1.15 + 1.0e-9
    assert float(result.design) > 0.8
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    assert result.method_evidence.inner_iterations is not None
    assert int(result.method_evidence.inner_iterations) > 0

    always_fail_problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (state - 2.0) ** 2,
        state_solver=_BarrierStateSolver(0.5),
        design_bounds=phx.optim.Bounds(0.05, 3.0),
        constraints=(constraint,),
        problem_id="always-fail-barrier-gcmma",
    )
    fail_policy = phx.optim.MMAPolicy(
        globalization="gcmma",
        move_limit=0.1,
        minimum_move=0.05,
        asymptote_shrink=0.5,
        max_inner_steps=4,
    )
    failed = phx.optim.solve_state_design(
        always_fail_problem,
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(policy=fail_policy),
        termination=_termination(steps=10),
    )
    assert int(failed.status) == int(phx.optim.OptimizationStatus.BACKEND_FAILED)
    assert bool(jnp.isfinite(failed.design))
    assert float(failed.design) == pytest.approx(0.5, abs=1.0e-12)
    assert int(failed.diagnostics.rejected_steps) >= 1


def test_reduced_mma_gcmma_eval_counts_and_rejected_multiplier_preservation() -> None:
    constraint = phx.optim.StateDesignConstraint(
        lambda state, design, _: state + 0.1 * jnp.cos(5.0 * state),
        upper=1.1,
        constraint_id="nonconvex-state-limit",
        depends_on_state=True,
    )
    problem = phx.optim.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: (
            (state - 1.4) ** 2 + 1.5 * jnp.sin(5.0 * state) + 0.2 * design**2
        ),
        design_bounds=phx.optim.Bounds(0.1, 2.5),
        constraints=(constraint,),
        problem_id="eval-count-gcmma",
    )
    policy = phx.optim.MMAPolicy(
        globalization="gcmma",
        move_limit=0.8,
        max_inner_steps=8,
    )
    result = phx.optim.solve_state_design(
        problem,
        jnp.asarray(0.5),
        jnp.asarray(0.5),
        method=phx.optim.ReducedMMA(policy=policy),
        termination=_termination(steps=12),
    )
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    assert result.method_evidence.inner_iterations is not None
    iters = int(result.diagnostics.iterations)
    inner_iters = int(result.method_evidence.inner_iterations)
    # Initial (1) + final (1) + per-outer reduced eval (iters) + inner trials (iters + inner_iters).
    expected_evals = 2 + 2 * iters + inner_iters
    assert int(result.diagnostics.objective_evaluations) == expected_evals
    assert int(result.diagnostics.constraint_evaluations) == expected_evals

    # Rejected steps preserve the last accepted multipliers and subproblem residual.
    for globalization in ("none", "gcmma"):
        cap = phx.optim.StateDesignConstraint(
            lambda state, design, _: design,
            upper=0.55,
            constraint_id="tight-cap",
            depends_on_state=False,
        )
        step_policy = phx.optim.MMAPolicy(
            globalization=globalization,
            move_limit=0.1,
            minimum_move=0.05,
            asymptote_shrink=0.5,
            max_inner_steps=3,
        )
        # Barrier right at the initial point rejects every trial (accepted_steps == 0),
        # so the nonzero subproblem multiplier of rejected trials MUST NOT overwrite 0.0.
        barrier_problem = phx.optim.StateDesignProblem(
            lambda state, design, _: state - design,
            lambda state, design, _: (state - 2.0) ** 2,
            state_solver=_BarrierStateSolver(0.5),
            design_bounds=phx.optim.Bounds(0.05, 3.0),
            constraints=(cap,),
            problem_id=f"mult-barrier-{globalization}",
        )
        rejected = phx.optim.solve_state_design(
            barrier_problem,
            jnp.asarray(0.5),
            jnp.asarray(0.5),
            method=phx.optim.ReducedMMA(policy=step_policy),
            termination=phx.optim.OptimizationTermination(
                absolute_optimality=0.0,
                relative_optimality=0.0,
                absolute_step=0.0,
                relative_step=0.0,
                maximum_steps=4,
            ),
        )
        assert int(rejected.status) == int(phx.optim.OptimizationStatus.BACKEND_FAILED)
        assert int(rejected.diagnostics.accepted_steps) == 0
        assert int(rejected.diagnostics.rejected_steps) >= 1
        assert rejected.certificate is not None
        assert isinstance(rejected.method_evidence, phx.optim.MMAEvidence)
        assert float(rejected.certificate.inequality_multipliers[0]) == 0.0
        assert float(rejected.method_evidence.subproblem_residual) == 0.0
