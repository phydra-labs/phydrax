#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Matrix-free pullback-metric natural gradient for parameterized designs."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import (
    tree_allfinite,
    tree_inner,
    validate_real_inexact_tree,
)
from .._validation import finite_real_scalar
from ..linalg import (
    AbstractLinearOperator,
    AbstractPreconditioner,
    AbstractPreconditionerBuilder,
    FunctionLinearOperator,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorProperties,
    PCG,
    PreconditioningPolicy,
    prepare_linearization,
    PreparedLinearization,
    solve as solve_linear_system,
    TolerancePolicy,
)
from ..typing import parse
from ._state_design_parameterization import StateDesignParameterization


type PullbackDampingMode = Literal["fixed", "rayleigh_relative"]
type _PhysicalMetric = AbstractLinearOperator | Callable[[PyTree[Array]], PyTree[Array]]


def _default_pullback_linear_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        PCG(),
        tolerance=TolerancePolicy(relative=1.0e-4, absolute=1.0e-10, max_steps=64),
    )


def _canonical_policy_value(value: object, /) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, core.Tracer):
        return {"tracer": (list(value.shape), str(value.dtype))}
    if isinstance(value, AbstractLinearOperator):
        return {"operator_id": value.operator_id}
    if isinstance(value, AbstractPreconditioner):
        return {"preconditioner_id": value.preconditioner_id}
    if isinstance(value, AbstractPreconditionerBuilder):
        return {"builder_id": value.builder_id}
    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        return array_tree_fingerprint(value)
    if isinstance(value, (tuple, list)):
        return [_canonical_policy_value(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                field.name: _canonical_policy_value(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _preconditioning_identity(
    preconditioning: PreconditioningPolicy | None, /
) -> dict[str, object] | None:
    if preconditioning is None:
        return None
    return {
        "preconditioner": (
            None
            if preconditioning.preconditioner is None
            else preconditioning.preconditioner.preconditioner_id
        ),
        "builder": (
            None
            if preconditioning.builder is None
            else preconditioning.builder.builder_id
        ),
        "setup_operator": (
            None
            if preconditioning.setup_operator is None
            else preconditioning.setup_operator.operator_id
        ),
        "side": preconditioning.side,
        "refresh_policy": preconditioning.refresh_policy,
    }


def _linear_policy_identity(policy: LinearSolvePolicy, /) -> dict[str, object]:
    ds = policy.derivative_solve
    prec = policy.precision
    rec = policy.recycling
    return {
        "method": {
            "name": policy.method.name,
            "parameters": _canonical_policy_value(policy.method),
        },
        "tolerance": {
            "relative": policy.tolerance.relative,
            "absolute": policy.tolerance.absolute,
            "max_steps": policy.tolerance.max_steps,
        },
        "rank": {
            "relative_cutoff": policy.rank.relative_cutoff,
            "absolute_cutoff": policy.rank.absolute_cutoff,
            "require_full_rank": policy.rank.require_full_rank,
        },
        "materialization": {
            "max_entries": policy.materialization.max_entries,
            "max_bytes": policy.materialization.max_bytes,
            "max_workspace_bytes": policy.materialization.max_workspace_bytes,
        },
        "preconditioning": _preconditioning_identity(policy.preconditioning),
        "recycling": (
            None
            if rec is None
            else {
                "capacity": rec.capacity,
                "extraction": rec.extraction,
                "refresh": rec.refresh,
            }
        ),
        "differentiation": policy.differentiation.mode,
        "derivative_solve": {
            "relative_tolerance": ds.relative_tolerance,
            "absolute_tolerance": ds.absolute_tolerance,
            "maximum_steps": ds.maximum_steps,
            "nullspace_tolerance": ds.nullspace_tolerance,
            "stability_lower_bound": (
                None
                if ds.stability_lower_bound is None
                else ds.stability_lower_bound.certificate_id
            ),
            "require_nullspace": ds.require_nullspace,
            "route": ds.route,
        },
        "failure": policy.failure.mode,
        "resources": {
            "factorization_bytes": policy.resources.factorization_bytes,
            "workspace_bytes": policy.resources.workspace_bytes,
            "krylov_basis_bytes": policy.resources.krylov_basis_bytes,
            "preconditioner_bytes": policy.resources.preconditioner_bytes,
            "recycling_state_bytes": policy.resources.recycling_state_bytes,
        },
        "precision": (
            None
            if prec is None
            else {
                "operator_dtype": prec.operator_dtype,
                "factorization_dtype": prec.factorization_dtype,
                "preconditioner_dtype": prec.preconditioner_dtype,
                "krylov_dtype": prec.krylov_dtype,
                "residual_dtype": prec.residual_dtype,
                "accumulation_dtype": prec.accumulation_dtype,
                "maximum_refinement_steps": prec.maximum_refinement_steps,
                "condition_limit": prec.condition_limit,
            }
        ),
        "require_device_binding": policy.require_device_binding,
    }


def _tree_identity(tree: PyTree[Array], /) -> dict[str, object]:
    leaves = jax.tree.leaves(tree)
    if any(isinstance(leaf, core.Tracer) for leaf in leaves):
        return {
            "traced": True,
            "structure": str(jax.tree.structure(tree)),
            "leaves": [(list(leaf.shape), str(leaf.dtype)) for leaf in leaves],
        }
    return {"traced": False, "value": array_tree_fingerprint(tree)}


def _physical_metric_identity(
    physical_metric: _PhysicalMetric | None, /
) -> dict[str, object]:
    if physical_metric is None:
        return {"kind": "none"}
    if isinstance(physical_metric, AbstractLinearOperator):
        return {
            "kind": "operator",
            "operator_id": physical_metric.operator_id,
            "leaves": _tree_identity(physical_metric),
        }
    payload: dict[str, object] = {
        "kind": "callable",
        "type": f"{type(physical_metric).__module__}.{type(physical_metric).__qualname__}",
        "module": str(getattr(physical_metric, "__module__", "")),
        "qualname": str(
            getattr(physical_metric, "__qualname__", type(physical_metric).__qualname__)
        ),
    }
    code = getattr(physical_metric, "__code__", None)
    if code is not None:
        payload["co_code"] = code.co_code.hex()
        payload["co_consts"] = [_canonical_policy_value(c) for c in code.co_consts]
    closure = getattr(physical_metric, "__closure__", None)
    if closure is not None:
        payload["closure"] = [
            _canonical_policy_value(cell.cell_contents) for cell in closure
        ]
    if jax.tree_util.is_tree_node(type(physical_metric)):
        payload["pytree"] = _tree_identity(physical_metric)
    return payload


@final
class PullbackMetricPolicy(StrictModule, NonTrainableState):
    """Damping and matrix-free linear-solve policy for pullback natural gradients."""

    damping: float = eqx.field(static=True)
    damping_mode: PullbackDampingMode = eqx.field(static=True)
    minimum_damping: float = eqx.field(static=True)
    linear_policy: LinearSolvePolicy
    use_warm_start: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        damping: float = 1.0e-3,
        damping_mode: PullbackDampingMode = "rayleigh_relative",
        minimum_damping: float = 1.0e-8,
        linear_policy: LinearSolvePolicy | None = None,
        use_warm_start: bool = True,
    ) -> None:
        damping_ = finite_real_scalar(damping, "damping")
        min_damping = finite_real_scalar(minimum_damping, "minimum_damping")
        if damping_ <= 0.0:
            raise ValueError("damping must be finite and strictly positive.")
        if min_damping <= 0.0:
            raise ValueError("minimum_damping must be finite and strictly positive.")
        mode = parse(damping_mode, PullbackDampingMode, "damping_mode")
        if not isinstance(use_warm_start, bool):
            raise TypeError("use_warm_start must be a bool.")
        policy = (
            _default_pullback_linear_policy() if linear_policy is None else linear_policy
        )
        if not isinstance(policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be LinearSolvePolicy or None.")
        self.damping = damping_
        self.damping_mode = mode
        self.minimum_damping = min_damping
        self.linear_policy = policy
        self.use_warm_start = use_warm_start
        self.policy_id = canonical_fingerprint(
            {
                "kind": "pullback-metric-policy",
                "damping": self.damping,
                "damping_mode": self.damping_mode,
                "minimum_damping": self.minimum_damping,
                "use_warm_start": self.use_warm_start,
                "linear_policy": _linear_policy_identity(self.linear_policy),
            }
        )


@final
class PullbackNaturalGradientResult(StrictModule):
    """Pullback-metric natural gradient step and underlying linear-solve evidence."""

    step: PyTree[Array]
    raw_gradient: PyTree[Array]
    effective_damping: Array
    linear_result: LinearSolveResult
    metric_norm: Array
    accepted: Array


@final
class _PhysicalMetricAction(StrictModule):
    """Symmetric PSD physical metric action with optional active-band weighting."""

    physical_metric: _PhysicalMetric | None
    weight_mask: PyTree[Array] | None
    sqrt_weight_mask: PyTree[Array] | None

    def _apply_metric(self, vector: PyTree[Array], /) -> PyTree[Array]:
        metric = self.physical_metric
        if metric is None:
            return vector
        if isinstance(metric, AbstractLinearOperator):
            return metric.mv(vector)
        return metric(vector)

    def __call__(self, tangent: PyTree[Array], /) -> PyTree[Array]:
        if self.physical_metric is None:
            if self.weight_mask is None:
                return tangent
            return jax.tree.map(lambda w, x: w * x, self.weight_mask, tangent)
        if self.sqrt_weight_mask is None:
            return self._apply_metric(tangent)
        # Symmetric sandwich W^{1/2} M W^{1/2} preserves self-adjointness and PSD
        # even for non-diagonal physical metrics (e.g. consistent FE mass M), and
        # reduces identically to M (w * u) when M is diagonal or identity.
        weighted = jax.tree.map(lambda s, x: s * x, self.sqrt_weight_mask, tangent)
        mapped = self._apply_metric(weighted)
        return jax.tree.map(lambda s, x: s * x, self.sqrt_weight_mask, mapped)


@final
class _PullbackMetricAction(StrictModule):
    """Matrix-free damped Gauss-Newton / pullback metric action on latent space."""

    linearization: PreparedLinearization
    metric_action: _PhysicalMetricAction
    damping: Array

    def __call__(self, tangent: PyTree[Array], /) -> PyTree[Array]:
        pushed = self.linearization.jvp(tangent)
        metric_pushed = self.metric_action(pushed)
        pulled = self.linearization.vjp(metric_pushed)
        return jax.tree.map(
            lambda pulled_leaf, tangent_leaf: (
                pulled_leaf + self.damping.astype(tangent_leaf.dtype) * tangent_leaf
            ),
            pulled,
            tangent,
        )


def _normalize_weight_mask(
    weight_mask: PyTree[ArrayLike] | None,
    primal: PyTree[Array],
    /,
) -> tuple[PyTree[Array] | None, PyTree[Array] | None]:
    if weight_mask is None:
        return None, None
    if jax.tree.structure(weight_mask) != jax.tree.structure(primal):
        raise ValueError(
            "weight_mask must have the same PyTree structure as the decoded physical design."
        )
    mask_leaves, treedef = jax.tree.flatten(weight_mask)
    primal_leaves = jax.tree.leaves(primal)
    normalized: list[Array] = []
    for mask_leaf, primal_leaf in zip(mask_leaves, primal_leaves, strict=True):
        arr = jnp.asarray(mask_leaf)
        if arr.shape != primal_leaf.shape:
            raise ValueError(
                f"weight_mask leaf shape {arr.shape} must match physical shape {primal_leaf.shape}."
            )
        if jnp.issubdtype(arr.dtype, jnp.complexfloating) or not (
            jnp.issubdtype(arr.dtype, jnp.floating)
            or jnp.issubdtype(arr.dtype, jnp.integer)
            or arr.dtype == jnp.bool_
        ):
            raise TypeError("weight_mask leaves must be real-valued or boolean.")
        real_mask = arr.astype(primal_leaf.dtype)
        real_mask = eqx.error_if(
            real_mask,
            jnp.any(~jnp.isfinite(real_mask) | (real_mask < 0.0)),
            "weight_mask must be finite and non-negative.",
        )
        normalized.append(real_mask)
    weights = jax.tree.unflatten(treedef, normalized)
    sqrt_weights = jax.tree.map(jnp.sqrt, weights)
    return weights, sqrt_weights


def _tree_max_abs(tree: PyTree[Array], scalar_dtype: jnp.dtype, /) -> Array:
    zero = jnp.asarray(0.0, dtype=scalar_dtype)
    scale = zero
    for leaf in jax.tree.leaves(tree):
        leaf_max = jnp.max(jnp.abs(leaf), initial=jnp.asarray(0.0, dtype=leaf.dtype))
        scale = jnp.maximum(scale, leaf_max.astype(scalar_dtype))
    return scale


def _resolve_damping(
    policy: PullbackMetricPolicy,
    linearization: PreparedLinearization,
    metric_action: _PhysicalMetricAction,
    raw_gradient: PyTree[Array],
    scalar_dtype: jnp.dtype,
    /,
) -> Array:
    match policy.damping_mode:
        case "fixed":
            return jnp.asarray(policy.damping, dtype=scalar_dtype)
        case "rayleigh_relative":
            zero = jnp.asarray(0.0, dtype=scalar_dtype)
            one = jnp.asarray(1.0, dtype=scalar_dtype)
            scale = _tree_max_abs(raw_gradient, scalar_dtype)
            has_signal = jnp.isfinite(scale) & (scale > zero)
            safe_scale = jnp.where(has_signal, scale, one)
            unit_grad = jax.tree.map(
                lambda leaf: leaf / safe_scale.astype(leaf.dtype),
                raw_gradient,
            )
            pushed = linearization.jvp(unit_grad)
            metric_pushed = metric_action(pushed)
            rayleigh_num = jnp.maximum(
                tree_inner(pushed, metric_pushed).astype(scalar_dtype),
                zero,
            )
            unit_norm_sq = tree_inner(unit_grad, unit_grad).astype(scalar_dtype)
            safe_denom = jnp.where(unit_norm_sq > zero, unit_norm_sq, one)
            rayleigh = jnp.where(
                has_signal & (unit_norm_sq > zero),
                rayleigh_num / safe_denom,
                zero,
            )
            return jnp.maximum(
                jnp.asarray(policy.damping, dtype=scalar_dtype) * rayleigh,
                jnp.asarray(policy.minimum_damping, dtype=scalar_dtype),
            )
        case _:
            assert_never(policy.damping_mode)


def _validate_physical_metric(
    physical_metric: _PhysicalMetric | None,
    linearization: PreparedLinearization,
    /,
) -> None:
    if physical_metric is None:
        return
    if not isinstance(physical_metric, AbstractLinearOperator) and not callable(
        physical_metric
    ):
        raise TypeError(
            "physical_metric must be an AbstractLinearOperator, callable, or None."
        )
    sample = linearization.target.structure()

    def apply(value: PyTree[Array]) -> PyTree[Array]:
        if isinstance(physical_metric, AbstractLinearOperator):
            return physical_metric.mv(value)
        return physical_metric(value)

    output = jax.eval_shape(apply, sample)
    if eqx.tree_equal(output, sample) is not True:
        raise ValueError(
            "physical_metric output structure, shapes, and dtypes must match the physical space."
        )


def _solve_scaled_pullback_system(
    metric_operator: AbstractLinearOperator,
    raw_gradient: PyTree[Array],
    guess: PyTree[Array] | None,
    linear_policy: LinearSolvePolicy,
    scalar_dtype: jnp.dtype,
    /,
) -> tuple[PyTree[Array], LinearSolveResult, Array]:
    """Solve ``M step = raw_gradient`` with overflow-safe RHS and norm scaling."""
    zero = jnp.asarray(0.0, dtype=scalar_dtype)
    one = jnp.asarray(1.0, dtype=scalar_dtype)
    grad_scale = _tree_max_abs(raw_gradient, scalar_dtype)
    overflow_guard = jnp.asarray(
        math.sqrt(float(np.finfo(np.dtype(scalar_dtype)).max)) * 1.0e-4,
        dtype=scalar_dtype,
    )
    solve_scale = jnp.where(
        jnp.isfinite(grad_scale) & (grad_scale > overflow_guard),
        grad_scale,
        one,
    )
    solve_rhs = jax.tree.map(
        lambda leaf: leaf / solve_scale.astype(leaf.dtype),
        raw_gradient,
    )
    solve_guess = (
        None
        if guess is None
        else jax.tree.map(
            lambda leaf: leaf / solve_scale.astype(leaf.dtype),
            guess,
        )
    )
    linear_result = solve_linear_system(
        LinearSystem(metric_operator),
        solve_rhs,
        policy=linear_policy,
        initial_guess=solve_guess,
    )
    scaled_step = linear_result.value
    step = jax.tree.map(
        lambda leaf: leaf * solve_scale.astype(leaf.dtype),
        scaled_step,
    )
    step_scale = _tree_max_abs(scaled_step, scalar_dtype)
    has_step = jnp.isfinite(step_scale) & (step_scale > zero)
    safe_step_scale = jnp.where(has_step, step_scale, one)
    unit_step = jax.tree.map(
        lambda leaf: leaf / safe_step_scale.astype(leaf.dtype),
        scaled_step,
    )
    unit_quad = tree_inner(unit_step, metric_operator.mv(unit_step)).astype(scalar_dtype)
    metric_norm = jnp.where(
        has_step,
        solve_scale * safe_step_scale * jnp.sqrt(jnp.maximum(unit_quad, zero)),
        jnp.where(jnp.isfinite(step_scale), zero, step_scale),
    )
    return step, linear_result, metric_norm


def pullback_natural_gradient(
    decode_or_parameterization: Callable[[PyTree[Array]], PyTree[Array]]
    | StateDesignParameterization,
    latent: PyTree[Array],
    physical_gradient: PyTree[Array],
    /,
    *,
    policy: PullbackMetricPolicy | None = None,
    physical_metric: _PhysicalMetric | None = None,
    weight_mask: PyTree[ArrayLike] | None = None,
    initial_step: PyTree[Array] | None = None,
) -> PullbackNaturalGradientResult:
    """Compute a damped pullback-metric natural gradient via matrix-free SPD solve.

    Evaluates ``prepare_linearization(decode, latent)`` once and reuses its tangent
    and cotangent maps across every Krylov iteration of
    ``(J^T M_w J + lambda I) step = J^T physical_gradient``.
    """
    if isinstance(decode_or_parameterization, StateDesignParameterization):
        decode: Callable[[PyTree[Array]], PyTree[Array]] = (
            decode_or_parameterization.decode
        )
    elif callable(decode_or_parameterization):
        decode = decode_or_parameterization
    else:
        raise TypeError(
            "decode_or_parameterization must be callable or StateDesignParameterization."
        )
    policy_ = PullbackMetricPolicy() if policy is None else policy
    if not isinstance(policy_, PullbackMetricPolicy):
        raise TypeError("policy must be PullbackMetricPolicy or None.")

    latent_ = validate_real_inexact_tree(latent, name="latent")
    linearization = prepare_linearization(decode, latent_)
    physical_gradient_ = linearization.target.validate(
        validate_real_inexact_tree(physical_gradient, name="physical_gradient")
    )
    _validate_physical_metric(physical_metric, linearization)
    weights, sqrt_weights = _normalize_weight_mask(weight_mask, linearization.primal)
    metric_action = _PhysicalMetricAction(
        physical_metric,
        weights,
        sqrt_weights if physical_metric is not None else None,
    )

    guess: PyTree[Array] | None = None
    if initial_step is not None:
        validated_initial = linearization.source.validate(
            validate_real_inexact_tree(initial_step, name="initial_step")
        )
        if policy_.use_warm_start:
            guess = validated_initial

    raw_gradient = linearization.vjp(physical_gradient_)
    scalar_dtype = jnp.result_type(
        *(leaf.dtype for leaf in jax.tree.leaves(raw_gradient))
    )
    effective_damping = _resolve_damping(
        policy_, linearization, metric_action, raw_gradient, scalar_dtype
    )

    action = _PullbackMetricAction(linearization, metric_action, effective_damping)
    metric_operator = FunctionLinearOperator(
        action,
        source=linearization.source,
        target=linearization.source,
        transpose_action=action,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
        operator_id=canonical_fingerprint(
            {
                "kind": "pullback-metric-operator",
                "linearization": linearization.linearization_id,
                "policy": policy_.policy_id,
                "physical_metric": _physical_metric_identity(physical_metric),
                "weight_mask": None if weights is None else _tree_identity(weights),
            }
        ),
        closure_convert=False,
    )
    step, linear_result, metric_norm = _solve_scaled_pullback_system(
        metric_operator,
        raw_gradient,
        guess,
        policy_.linear_policy,
        scalar_dtype,
    )
    accepted = (
        linear_result.diagnostics.converged
        & linear_result.diagnostics.finite
        & tree_allfinite(step)
        & tree_allfinite(raw_gradient)
        & jnp.isfinite(effective_damping)
        & jnp.isfinite(metric_norm)
    )
    return PullbackNaturalGradientResult(
        step,
        raw_gradient,
        effective_damping,
        linear_result,
        metric_norm,
        accepted,
    )


__all__ = [
    "PullbackDampingMode",
    "PullbackMetricPolicy",
    "PullbackNaturalGradientResult",
    "pullback_natural_gradient",
]
