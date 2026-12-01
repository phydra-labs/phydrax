"""Public multi-precision iterative refinement, lowering, and equilibration contracts."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from typing_extensions import assert_type

from phydrax.linalg import (
    AbstractLinearOperator,
    AbstractVectorSpace,
    ArraySpace,
    DenseLinearOperator,
    DenseLU,
    EquilibrationMode,
    EquilibrationPolicy,
    FGMRES,
    GMRES,
    IterativeRefinement,
    LinearSolvePolicy,
    LinearSolvePreconditionerBuilder,
    LinearSolveResult,
    LinearSystem,
    lower_operator,
    lower_space,
    LoweringKind,
    MixedPrecisionPolicy,
    PCG,
    PrecisionCastScaling,
    RefinementAcceptancePolicy,
    RefinementCriterion,
    RefinementDiagnostics,
    RefinementViolationAction,
    ResidualAccumulationMode,
    ResidualScalingMode,
    solve,
    ZeroResidualGuard,
)
from phydrax.precision import (
    accumulation_dtype_for,
    format_embeds,
    is_precision_dtype,
    join_precision_dtype,
    ScalarPrecisionDType,
    strictly_narrower,
)


def selector_alias_contracts(
    scaling: PrecisionCastScaling,
    lowering_kind: LoweringKind,
    equilibration_mode: EquilibrationMode,
    criterion: RefinementCriterion,
    on_violation: RefinementViolationAction,
    residual_scaling: ResidualScalingMode,
    residual_accumulation: ResidualAccumulationMode,
    zero_guard: ZeroResidualGuard,
) -> None:
    assert_type(scaling, PrecisionCastScaling)
    assert_type(lowering_kind, LoweringKind)
    assert_type(equilibration_mode, EquilibrationMode)
    assert_type(criterion, RefinementCriterion)
    assert_type(on_violation, RefinementViolationAction)
    assert_type(residual_scaling, ResidualScalingMode)
    assert_type(residual_accumulation, ResidualAccumulationMode)
    assert_type(zero_guard, ZeroResidualGuard)

    policy = RefinementAcceptancePolicy(
        criterion=criterion,
        on_violation=on_violation,
        residual_scaling=residual_scaling,
        residual_accumulation=residual_accumulation,
        zero_guard=zero_guard,
    )
    assert_type(policy, RefinementAcceptancePolicy)
    eq_policy = EquilibrationPolicy(equilibration_mode)
    assert_type(eq_policy, EquilibrationPolicy)

    valid_scaling: PrecisionCastScaling = "power-of-two"
    valid_lowering: LoweringKind = "native-lowered"
    valid_eq_mode: EquilibrationMode = "symmetric-ruiz"
    valid_criterion: RefinementCriterion = "energy"
    valid_violation: RefinementViolationAction = "fallback"
    valid_res_scaling: ResidualScalingMode = "none"
    valid_res_accum: ResidualAccumulationMode = "float64"
    valid_zero_guard: ZeroResidualGuard = "identity"
    del (
        valid_scaling,
        valid_lowering,
        valid_eq_mode,
        valid_criterion,
        valid_violation,
        valid_res_scaling,
        valid_res_accum,
        valid_zero_guard,
    )

    # Deliberate closed-selector static misuse checks.
    bad_scaling: PrecisionCastScaling = "max"  # ty: ignore[invalid-assignment]
    bad_lowering: LoweringKind = "dense"  # ty: ignore[invalid-assignment]
    bad_eq_mode: EquilibrationMode = "l1"  # ty: ignore[invalid-assignment]
    bad_criterion: RefinementCriterion = "norm"  # ty: ignore[invalid-assignment]
    bad_violation: RefinementViolationAction = "ignore"  # ty: ignore[invalid-assignment]
    bad_res_scaling: ResidualScalingMode = "unit"  # ty: ignore[invalid-assignment]
    bad_res_accum: ResidualAccumulationMode = "double"  # ty: ignore[invalid-assignment]
    bad_zero_guard: ZeroResidualGuard = "skip"  # ty: ignore[invalid-assignment]
    del (
        bad_scaling,
        bad_lowering,
        bad_eq_mode,
        bad_criterion,
        bad_violation,
        bad_res_scaling,
        bad_res_accum,
        bad_zero_guard,
    )


def refinement_contracts(matrix: Array, rhs: Array) -> None:
    acceptance = RefinementAcceptancePolicy(
        criterion="residual",
        on_violation="fallback",
        residual_scaling="power-of-two",
        residual_accumulation="compensated",
        zero_guard="identity",
        damping=True,
        progress_threshold=0.8,
    )
    assert_type(acceptance, RefinementAcceptancePolicy)
    assert_type(acceptance.criterion, RefinementCriterion)
    assert_type(acceptance.on_violation, RefinementViolationAction)
    assert_type(acceptance.residual_scaling, ResidualScalingMode)
    assert_type(acceptance.residual_accumulation, ResidualAccumulationMode)
    assert_type(acceptance.zero_guard, ZeroResidualGuard)

    equilibration = EquilibrationPolicy("ruiz", max_steps=6)
    assert_type(equilibration, EquilibrationPolicy)
    assert_type(equilibration.mode, EquilibrationMode)

    mixed_precision = MixedPrecisionPolicy(
        factorization_dtype="float32",
        maximum_refinement_steps=4,
    )
    assert_type(mixed_precision, MixedPrecisionPolicy)

    builder = LinearSolvePreconditionerBuilder(LinearSolvePolicy(DenseLU()))
    assert_type(builder, LinearSolvePreconditionerBuilder)

    method = IterativeRefinement(
        LinearSolvePolicy(DenseLU()),
        child_dtype="float32",
        equilibration=equilibration,
        acceptance=acceptance,
        gmres_fallback=GMRES(restart=16),
        fallback=LinearSolvePolicy(DenseLU()),
        reuse_direct_factors_only=True,
    )
    assert_type(method, IterativeRefinement)

    flexible = IterativeRefinement(
        LinearSolvePolicy(GMRES(restart=8)),
        gmres_fallback=FGMRES(restart=16),
    )
    assert_type(flexible, IterativeRefinement)

    space = ArraySpace((4,), dtype=jnp.float64)
    lowered_space = lower_space(space, "float32")
    assert_type(lowered_space, AbstractVectorSpace)

    operator = DenseLinearOperator(matrix)
    lowered_op = lower_operator(operator, jnp.float32)
    assert_type(lowered_op, AbstractLinearOperator)

    assert_type(is_precision_dtype("float32"), bool)
    assert_type(is_precision_dtype(jnp.float64), bool)
    assert_type(join_precision_dtype("float16", "bfloat16"), ScalarPrecisionDType)
    assert_type(join_precision_dtype("float32", "complex64"), ScalarPrecisionDType)
    assert_type(format_embeds("float32", "float64"), bool)
    assert_type(strictly_narrower("float16", "float32"), bool)
    assert_type(accumulation_dtype_for("float16"), ScalarPrecisionDType)

    result = solve(LinearSystem(operator), rhs, policy=LinearSolvePolicy(method))
    assert_type(result, LinearSolveResult)
    assert_type(result.refinement, RefinementDiagnostics | None)
    if result.refinement is not None:
        assert_type(result.refinement, RefinementDiagnostics)
        assert_type(result.refinement.backward_error, Array)
        assert_type(result.refinement.active_tier, Array)
        assert_type(result.refinement.escalations, Array)

    # Deliberate static misuse checks (each must trigger a narrow ty diagnostic).
    RefinementAcceptancePolicy(criterion="norm")  # ty: ignore[invalid-argument-type]
    RefinementAcceptancePolicy(
        residual_accumulation="double"  # ty: ignore[invalid-argument-type]
    )
    RefinementAcceptancePolicy(on_violation="ignore")  # ty: ignore[invalid-argument-type]
    RefinementAcceptancePolicy(zero_guard="skip")  # ty: ignore[invalid-argument-type]
    RefinementAcceptancePolicy(damping="yes")  # ty: ignore[invalid-argument-type]
    EquilibrationPolicy("l1")  # ty: ignore[invalid-argument-type]
    IterativeRefinement("dense-lu")  # ty: ignore[invalid-argument-type]
    IterativeRefinement(acceptance="residual")  # ty: ignore[invalid-argument-type]
    IterativeRefinement(gmres_fallback=PCG())  # ty: ignore[invalid-argument-type]
    LinearSolvePreconditionerBuilder("lu")  # ty: ignore[invalid-argument-type]
    is_precision_dtype(object())  # ty: ignore[invalid-argument-type]
    join_precision_dtype(object())  # ty: ignore[invalid-argument-type]
