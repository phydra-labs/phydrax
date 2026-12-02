#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Jet-factored rank-<=m dense and matrix-free residual linearizations.

For a PDE residual vector ``r(theta) = R(z*(theta), theta) in R^{N_c}`` where
``z*(theta) in R^m`` solves a Global Relation optimality system
``C(z*(theta); theta) = 0``, the exact Jacobian decomposes as

    J = d r / d theta = J_dir + (d R / d z) (D_theta z*),
    D_theta z* = -(J_C*)^{-1} (d C / d theta),

where ``z*(theta)`` and the factored ``m x m`` defining Jacobian ``J_C*``
(LU for ``"root"``/``"projected"``, Cholesky for ``"least-squares"``) are
computed once. Sensitivity ``D_theta z*`` requires only ``min(m, P)`` sweeps
plus a single multi-RHS solve on the factored ``J_C*``, and ``d R / d z``
requires ``m`` forward-mode sweeps.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein
from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, nonnegative_integer, positive_integer
from ..conditions._ir import Condition
from ..domain import DomainFunction
from ..domain._function import _drop_model_construction_certificates
from ..enforcement._compile import EnforcementProgram
from ..enforcement._global_relation import (
    _build_residual_operators,
    _CompletedGlobalRelationEvaluator,
    _evaluate_domain_function_on_coords,
    _make_optimality_fn,
    _source_only_lifecycle_state,
    _use_linear_fast_path,
    _WARM_START_KEY,
    CompletionRule,
    GlobalRelationCompletion,
    GlobalRelationSolution,
    PreparedGlobalRelation,
    solve_global_relation,
)
from ..enforcement._lifecycle import (
    commit_refresh,
    EnforcementState,
    propose_refresh,
    RealizationLifecycleState,
    validate_refresh,
)
from ..enforcement._realization import ConditionEvaluationContext
from ..enforcement._spec import EnforcementSpec
from ..linalg import (
    AbstractVectorSpace,
    ArraySpace,
    DenseLinearOperator,
    DifferentiationPolicy,
    FactorizationPolicy,
    factorize,
    HermitianSpectrum,
    LinearizationPolicy,
    LinearSolveStatus,
    MaterializationPolicy,
    OperatorProperties,
    prepare_linearization,
    PreparedLinearization,
    PyTreeSpace,
    RHSLayout,
    SolveResourcePolicy,
)
from ..nonlinear import SensitivityStatus
from ..operators.differential._runtime import derivative_runtime_context
from ..optim._kernel_rules import ResidualLinearizationBuilder
from ..typing import Bool, checked, Float64, parse, Scalar
from ._functional_kernel import functional_lanes
from ._functional_residual import (
    _blocks_to_vector,
    _evaluate_prepared_residual_term_enforced,
    _reconstruct_functions,
    materialize_prepared_residual_terms,
)
from ._functional_surrogate import PreparedFunctionalUpdate


type LinearizationSweepMode = Literal["auto", "reverse", "forward"]
type JetLinearizationStorage = Literal["dense", "factored"]
type _SweepDirection = Literal["reverse", "forward"]


# ---------------------------------------------------------------------------
# Policy, Evidence, and Structured Input Containers
# ---------------------------------------------------------------------------


@final
class JetFactoredLinearizationPolicy(StrictModule, NonTrainableState):
    """Execution and storage policy for jet-factored residual linearizations."""

    storage: JetLinearizationStorage = eqx.field(static=True)
    sweep_mode: LinearizationSweepMode = eqx.field(static=True)
    max_dense_elements: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        storage: JetLinearizationStorage = "factored",
        sweep_mode: LinearizationSweepMode = "auto",
        max_dense_elements: int = 64_000_000,
    ) -> None:
        storage_ = parse(storage, JetLinearizationStorage, "storage")
        sweep_ = parse(sweep_mode, LinearizationSweepMode, "sweep_mode")
        cap = positive_integer(max_dense_elements, "max_dense_elements")
        self.storage = storage_
        self.sweep_mode = sweep_
        self.max_dense_elements = cap
        self.policy_id = canonical_fingerprint(
            {
                "kind": "jet-factored-linearization-policy",
                "storage": storage_,
                "sweep_mode": sweep_,
                "max_dense_elements": cap,
            }
        )


@final
class JetFactoredLinearizationEvidence(StrictModule, NonTrainableState):
    """Structural and conditioning evidence for one jet-factored linearization."""

    __strict_contract__ = True

    num_residuals: int = eqx.field(static=True)
    num_parameters: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    storage: JetLinearizationStorage = eqx.field(static=True)
    rank_update_bound: int = eqx.field(static=True)
    defining_condition_number: Float64[Scalar]
    certified: Bool[Scalar]

    def __init__(
        self,
        *,
        num_residuals: int,
        num_parameters: int,
        num_unknowns: int,
        storage: JetLinearizationStorage,
        rank_update_bound: int,
        defining_condition_number: ArrayLike,
        certified: ArrayLike = True,
    ) -> None:
        n_res = nonnegative_integer(num_residuals, "num_residuals")
        n_par = nonnegative_integer(num_parameters, "num_parameters")
        n_unk = nonnegative_integer(num_unknowns, "num_unknowns")
        storage_ = parse(storage, JetLinearizationStorage, "storage")
        rank_bound = nonnegative_integer(rank_update_bound, "rank_update_bound")
        cond = jnp.asarray(defining_condition_number, dtype=jnp.float64).reshape(())
        cert = jnp.asarray(certified, dtype=jnp.bool_).reshape(())
        self.num_residuals = n_res
        self.num_parameters = n_par
        self.num_unknowns = n_unk
        self.storage = storage_
        self.rank_update_bound = rank_bound
        self.defining_condition_number = cond
        self.certified = cert


@final
class JetFactoredCompletion(StrictModule):
    """Bundled primal completion solution and its defining optimality map."""

    solution: GlobalRelationSolution
    optimality_fn: Callable[[Array, PyTree[Any]], Array] | None = eqx.field(static=True)
    rule: CompletionRule = eqx.field(static=True)
    pd_tolerance: float = eqx.field(static=True)
    require_pd_for_least_squares: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        solution: GlobalRelationSolution,
        *,
        optimality_fn: Callable[[Array, PyTree[Any]], Array] | None = None,
        rule: CompletionRule = "root",
        pd_tolerance: float = 1e-12,
        require_pd_for_least_squares: bool = True,
    ) -> None:
        if optimality_fn is not None and not callable(optimality_fn):
            raise TypeError("optimality_fn must be callable or None.")
        rule_ = parse(rule, CompletionRule, "rule")
        pd_tol = finite_real_scalar(pd_tolerance, "pd_tolerance")
        if pd_tol < 0.0:
            raise ValueError("pd_tolerance must be nonnegative.")
        if not isinstance(require_pd_for_least_squares, bool):
            raise TypeError("require_pd_for_least_squares must be boolean.")
        self.solution = solution
        self.optimality_fn = optimality_fn
        self.rule = rule_
        self.pd_tolerance = pd_tol
        self.require_pd_for_least_squares = require_pd_for_least_squares


@final
class PointwiseJetDecomposition(StrictModule):
    """Optional pointwise jet factorization ``R_i(z, theta) = F_i(jet_i(theta), z)``."""

    jet_fn: Callable[[PyTree[Any]], Array] = eqx.field(static=True)
    residual_from_jet: Callable[[Array, Array], Array] = eqx.field(static=True)

    def __init__(
        self,
        jet_fn: Callable[[PyTree[Any]], Array],
        residual_from_jet: Callable[[Array, Array], Array],
        /,
    ) -> None:
        if not callable(jet_fn):
            raise TypeError("jet_fn must be callable.")
        if not callable(residual_from_jet):
            raise TypeError("residual_from_jet must be callable.")
        self.jet_fn = jet_fn
        self.residual_from_jet = residual_from_jet


# ---------------------------------------------------------------------------
# PyTree-Safe Linearization Actions
# ---------------------------------------------------------------------------


@final
class _DenseResidualPushforward(StrictModule):
    jacobian: Array
    source: PyTreeSpace
    target_shape: tuple[int, ...] = eqx.field(static=True)
    target_dtype: np.dtype = eqx.field(static=True)

    def __call__(self, tangent: PyTree[Any], /) -> Array:
        v_flat = self.source.flatten(tangent).astype(self.jacobian.dtype)
        out = self.jacobian @ v_flat
        return out.astype(self.target_dtype).reshape(self.target_shape)


@final
class _DenseResidualPullback(StrictModule):
    jacobian: Array
    source: PyTreeSpace

    def __call__(self, cotangent: Array, /) -> PyTree[Array]:
        w_flat = jnp.asarray(cotangent).reshape((-1,)).astype(self.jacobian.dtype)
        return self.source.unflatten(self.jacobian.T @ w_flat)


@final
class _FactoredResidualPushforward(StrictModule):
    direct: PreparedLinearization
    dr_dz: Array
    dz_dtheta: Array
    certified: Array
    source: PyTreeSpace
    target_shape: tuple[int, ...] = eqx.field(static=True)
    target_dtype: np.dtype = eqx.field(static=True)

    def __call__(self, tangent: PyTree[Any], /) -> Array:
        direct_out = jnp.asarray(self.direct.jvp(tangent)).reshape((-1,))
        if self.dz_dtheta.shape[0] == 0:
            out = direct_out.astype(self.target_dtype).reshape(self.target_shape)
        else:
            v_flat = self.source.flatten(tangent).astype(self.dz_dtheta.dtype)
            imp_out = self.dr_dz @ (self.dz_dtheta @ v_flat)
            total = direct_out.astype(imp_out.dtype) + imp_out
            out = total.astype(self.target_dtype).reshape(self.target_shape)
        return jnp.where(self.certified, out, jnp.full_like(out, jnp.nan))


@final
class _FactoredResidualPullback(StrictModule):
    direct: PreparedLinearization
    dr_dz: Array
    dz_dtheta: Array
    certified: Array
    source: PyTreeSpace

    def __call__(self, cotangent: Array, /) -> PyTree[Array]:
        direct_vjp = self.direct.vjp(cotangent)
        if self.dz_dtheta.shape[0] == 0:
            out = direct_vjp
        else:
            w_flat = jnp.asarray(cotangent).reshape((-1,)).astype(self.dr_dz.dtype)
            imp_flat = self.dz_dtheta.T @ (self.dr_dz.T @ w_flat)
            imp_tree = self.source.unflatten(imp_flat)
            out = jax.tree.map(lambda a, b: a + b, direct_vjp, imp_tree)
        return jax.tree.map(
            lambda leaf: jnp.where(self.certified, leaf, jnp.full_like(leaf, jnp.nan)),
            out,
        )


# ---------------------------------------------------------------------------
# Core Factored Linear-Algebra & AD Kernels
# ---------------------------------------------------------------------------


def _select_sweep_direction(
    mode: LinearizationSweepMode,
    rows: int,
    cols: int,
    /,
) -> _SweepDirection:
    match mode:
        case "reverse":
            return "reverse"
        case "forward":
            return "forward"
        case "auto":
            return "reverse" if rows <= cols else "forward"
        case _:
            assert_never(mode)


def _jacobian_of_vector_fn(
    fn: Callable[[Array], Array],
    x: Array,
    *,
    rows: int,
    cols: int,
    mode: LinearizationSweepMode,
) -> Array:
    if rows == 0 or cols == 0:
        return jnp.zeros((rows, cols), dtype=jnp.float64)
    direction = _select_sweep_direction(mode, rows, cols)
    match direction:
        case "reverse":
            jac = jax.jacrev(fn)(x)
        case "forward":
            jac = jax.jacfwd(fn)(x)
        case _:
            assert_never(direction)
    return jnp.asarray(jac, dtype=jnp.float64).reshape((rows, cols))


def _factorization_policies(
    m: int,
    num_rhs: int,
    /,
) -> tuple[MaterializationPolicy, SolveResourcePolicy]:
    entries = max(1_000_000, m * m)
    mat_bytes = max(64 * 1024 * 1024, entries * 8 * 2)
    work_bytes = max(64 * 1024 * 1024, m * max(m, num_rhs, 1) * 8 * 8)
    return (
        MaterializationPolicy(
            max_entries=entries,
            max_bytes=mat_bytes,
            max_workspace_bytes=work_bytes,
        ),
        SolveResourcePolicy(
            factorization_bytes=work_bytes,
            workspace_bytes=work_bytes,
        ),
    )


def _solve_defining_multi_rhs(
    j_c: Array,
    rhs: Array,
    *,
    rule: CompletionRule,
    pd_tolerance: float,
    require_pd: bool,
) -> Array:
    """Solve ``J_C* @ X = rhs`` once via LU (root/projected) or Cholesky (least-squares)."""
    m, p_size = rhs.shape
    if m == 0 or p_size == 0:
        return jnp.zeros((m, p_size), dtype=jnp.float64)

    mat_pol, res_pol = _factorization_policies(m, p_size)
    rhs_layout = RHSLayout((p_size,))
    jc_s = jax.lax.stop_gradient(j_c).astype(jnp.float64)
    jc_fin = jnp.all(jnp.isfinite(jc_s))
    safe_jc = jnp.where(jc_fin, jc_s, jnp.eye(m, dtype=jnp.float64))
    nan_out = jnp.full((m, p_size), jnp.nan, dtype=jnp.float64)

    match rule:
        case "root" | "projected":
            lu_fac = factorize(
                DenseLinearOperator(safe_jc),
                FactorizationPolicy(
                    "lu",
                    materialization=mat_pol,
                    resources=res_pol,
                    differentiation=DifferentiationPolicy("none"),
                ),
            )
            solved = lu_fac.solve(rhs, rhs_layout=rhs_layout)
            ok = jc_fin & jnp.all(
                solved.status
                == jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=solved.status.dtype)
            )
            return jnp.where(ok, solved.value.astype(jnp.float64), nan_out)
        case "least-squares":
            sym = jnp.asarray(0.5, dtype=jnp.float64) * (safe_jc + safe_jc.T)
            spec = HermitianSpectrum(sym, tolerance=pd_tolerance)
            is_pd = (
                jc_fin
                & spec.valid
                & (spec.minimum_eigenvalue > jnp.asarray(pd_tolerance, dtype=jnp.float64))
            )
            safe_pd = jnp.where(is_pd, sym, jnp.eye(m, dtype=jnp.float64))
            chol_op = DenseLinearOperator(
                safe_pd,
                properties=OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={"positive_definite": "verified"},
                ),
            )
            chol_fac = factorize(
                chol_op,
                FactorizationPolicy(
                    "cholesky",
                    materialization=mat_pol,
                    resources=res_pol,
                    differentiation=DifferentiationPolicy("none"),
                ),
            )
            chol_res = chol_fac.solve(rhs, rhs_layout=rhs_layout)
            chol_ok = is_pd & jnp.all(
                chol_res.status
                == jnp.asarray(
                    int(LinearSolveStatus.SUCCESS), dtype=chol_res.status.dtype
                )
            )
            if require_pd:
                return jnp.where(chol_ok, chol_res.value.astype(jnp.float64), nan_out)
            lu_fac = factorize(
                DenseLinearOperator(sym),
                FactorizationPolicy(
                    "lu",
                    materialization=mat_pol,
                    resources=res_pol,
                    differentiation=DifferentiationPolicy("none"),
                ),
            )
            lu_res = lu_fac.solve(rhs, rhs_layout=rhs_layout)
            lu_ok = jc_fin & jnp.all(
                lu_res.status
                == jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=lu_res.status.dtype)
            )
            fallback = jnp.where(lu_ok, lu_res.value.astype(jnp.float64), nan_out)
            return jnp.where(chol_ok, chol_res.value.astype(jnp.float64), fallback)
        case _:
            assert_never(rule)


def _compute_dz_dtheta_from_optimality(
    z_star: Array,
    j_c: Array,
    optimality_fn: Callable[[Array, PyTree[Any]], Array],
    source: PyTreeSpace,
    flat_params: Array,
    *,
    rule: CompletionRule,
    pd_tolerance: float,
    require_pd: bool,
    sweep_mode: LinearizationSweepMode,
) -> Array:
    m = z_star.shape[0]
    p_size = flat_params.shape[0]
    if m == 0 or p_size == 0:
        return jnp.zeros((m, p_size), dtype=jnp.float64)

    def c_of_flat(flat_p: Array) -> Array:
        out = jnp.asarray(
            optimality_fn(z_star, source.unflatten(flat_p)), dtype=jnp.float64
        )
        if out.shape != (m,):
            raise ValueError(f"optimality_fn must return shape ({m},); got {out.shape}.")
        return out

    dc_dtheta = _jacobian_of_vector_fn(
        c_of_flat,
        flat_params,
        rows=m,
        cols=p_size,
        mode=sweep_mode,
    )
    return _solve_defining_multi_rhs(
        j_c,
        -dc_dtheta,
        rule=rule,
        pd_tolerance=pd_tolerance,
        require_pd=require_pd,
    )


def _is_solution_certified(
    sol: GlobalRelationSolution,
    *,
    require_pd: bool,
) -> Array:
    """Return traced scalar bool certifying convergence, finiteness, PD, and nonsingularity."""
    ev = sol.evidence
    pd_ok = (
        jnp.asarray(ev.pd_certified, dtype=jnp.bool_).reshape(())
        if require_pd
        else jnp.asarray(True, dtype=jnp.bool_)
    )
    nonsingular = jnp.asarray(ev.sensitivity_status_code, dtype=jnp.int32).reshape(
        ()
    ) != jnp.asarray(SensitivityStatus.SINGULAR.value, dtype=jnp.int32)
    return (
        jnp.asarray(ev.converged, dtype=jnp.bool_).reshape(())
        & jnp.asarray(ev.finite, dtype=jnp.bool_).reshape(())
        & pd_ok
        & nonsingular
    )


def _mask_uncertified_completion(
    z_star: Array,
    cond: Array,
    dz_dtheta: Array,
    certified: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Mask ``(z_star, cond, dz_dtheta)`` to NaN whenever completion is uncertified."""
    cert = certified & jnp.all(jnp.isfinite(dz_dtheta))
    return (
        jnp.where(cert, z_star, jnp.full_like(z_star, jnp.nan)),
        jnp.where(cert, cond, jnp.asarray(jnp.nan, dtype=jnp.float64)),
        jnp.where(cert, dz_dtheta, jnp.full_like(dz_dtheta, jnp.nan)),
        cert,
    )


def _compute_dz_dtheta_from_completion_fn(
    completion_fn: Callable[[PyTree[Any]], GlobalRelationSolution],
    source: PyTreeSpace,
    flat_params: Array,
    *,
    require_pd: bool,
    sweep_mode: LinearizationSweepMode,
) -> tuple[Array, Array, Array, Array]:
    """Compute ``(z_star, cond, dz_dtheta, certified)`` running primal ``completion_fn`` once."""
    p_size = flat_params.shape[0]

    def z_and_aux(flat_p: Array) -> tuple[Array, tuple[Array, Array]]:
        sol = completion_fn(source.unflatten(flat_p))
        if not isinstance(sol, GlobalRelationSolution):
            raise TypeError(
                "completion_fn must return GlobalRelationSolution or JetFactoredCompletion."
            )
        z_val = jnp.asarray(sol.z, dtype=jnp.float64)
        cond_val = jax.lax.stop_gradient(
            jnp.asarray(sol.evidence.condition_number, dtype=jnp.float64).reshape(())
        )
        cert_val = jax.lax.stop_gradient(
            _is_solution_certified(sol, require_pd=require_pd)
        )
        return z_val, (cond_val, cert_val)

    probe_z, _ = jax.eval_shape(z_and_aux, flat_params)
    m = probe_z.shape[0]
    if m == 0 or p_size == 0:
        z_val, (cond_val, cert_val) = z_and_aux(flat_params)
        return _mask_uncertified_completion(
            jax.lax.stop_gradient(z_val),
            cond_val,
            jnp.zeros((m, p_size), dtype=jnp.float64),
            cert_val,
        )

    direction = _select_sweep_direction(sweep_mode, m, p_size)
    match direction:
        case "reverse":
            z_val, vjp_fn, (cond_val, cert_val) = jax.vjp(
                z_and_aux, flat_params, has_aux=True
            )
            basis = jnp.eye(m, dtype=jnp.float64)
            dz_dtheta = (
                jax.vmap(lambda cot: vjp_fn(cot)[0])(basis)
                .astype(jnp.float64)
                .reshape((m, p_size))
            )
        case "forward":
            z_val, jvp_fn, (cond_val, cert_val) = jax.linearize(
                z_and_aux, flat_params, has_aux=True
            )
            basis = jnp.eye(p_size, dtype=flat_params.dtype)
            dz_dtheta = jax.vmap(jvp_fn)(basis).astype(jnp.float64).T.reshape((m, p_size))
        case _:
            assert_never(direction)
    return _mask_uncertified_completion(
        jax.lax.stop_gradient(z_val), cond_val, dz_dtheta, cert_val
    )


def _primal_and_dr_dz(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    z_star: Array,
    validated_params: PyTree[Any],
    m: int,
    /,
) -> tuple[Array, Array]:
    """Evaluate residual primal once and compute ``dR/dz`` without duplicate primal replay."""
    if m == 0:
        primal_raw = jnp.asarray(residual_of_z_and_params(z_star, validated_params))
        return primal_raw, jnp.zeros((primal_raw.size, 0), dtype=jnp.float64)

    def r_of_z(z_val: Array) -> Array:
        return jnp.asarray(residual_of_z_and_params(z_val, validated_params))

    primal_raw, jvp_z = jax.linearize(r_of_z, z_star)
    n_res = primal_raw.size
    if n_res == 0:
        return primal_raw, jnp.zeros((0, m), dtype=jnp.float64)
    dr_dz = (
        jax.vmap(jvp_z)(jnp.eye(m, dtype=z_star.dtype))
        .astype(jnp.float64)
        .reshape((m, n_res))
        .T
    )
    return primal_raw, dr_dz


def _assemble_pointwise_direct_jacobian(
    pointwise_jet: PointwiseJetDecomposition,
    z_star: Array,
    flat_params: Array,
    source: PyTreeSpace,
    *,
    n_res: int,
    p_size: int,
) -> Array:
    jet_val = jnp.asarray(
        pointwise_jet.jet_fn(source.unflatten(flat_params)), dtype=jnp.float64
    )
    if jet_val.ndim != 2 or jet_val.shape[0] != n_res:
        raise ValueError(
            f"pointwise_jet.jet_fn must return shape ({n_res}, K_jet); "
            f"got {jet_val.shape}."
        )
    k_jet = jet_val.shape[1]
    if n_res == 0 or p_size == 0:
        return jnp.zeros((n_res, p_size), dtype=jnp.float64)

    def sum_residual(jet_arr: Array) -> Array:
        return jnp.sum(
            jnp.asarray(
                pointwise_jet.residual_from_jet(jet_arr, z_star), dtype=jnp.float64
            )
        )

    dr_djet = jax.grad(sum_residual)(jet_val)

    if p_size <= n_res:

        def jet_of_flat(flat_p: Array) -> Array:
            return jnp.asarray(
                pointwise_jet.jet_fn(source.unflatten(flat_p)), dtype=jnp.float64
            )

        djet_dp = jax.jacfwd(jet_of_flat)(flat_params).reshape((n_res, k_jet, p_size))
        return ein.contract("nk,nkp->np", dr_djet, djet_dp)

    def jet_weighted_pullback(flat_p: Array) -> Array:
        jt = jnp.asarray(
            pointwise_jet.jet_fn(source.unflatten(flat_p)), dtype=jnp.float64
        )
        return ein.contract("nk,nk->n", jax.lax.stop_gradient(dr_djet), jt)

    return jnp.asarray(jax.jacrev(jet_weighted_pullback)(flat_params), dtype=jnp.float64)


def _check_dense_element_cap(n_res: int, p_size: int, max_dense_elements: int, /) -> None:
    dense_elements = n_res * p_size
    if dense_elements > max_dense_elements:
        raise ValueError(
            f"Dense jet-factored Jacobian requires {dense_elements} elements "
            f"({n_res} x {p_size}), exceeding max_dense_elements="
            f"{max_dense_elements}. Use storage='factored' or increase "
            "max_dense_elements."
        )


def _assemble_dense_direct_jacobian(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    z_star: Array,
    flat_params: Array,
    source: PyTreeSpace,
    *,
    m: int,
    p_size: int,
    max_dense_elements: int,
    sweep_mode: LinearizationSweepMode,
) -> tuple[Array, Array, Array]:
    """Evaluate primal once and return ``(primal_raw, dr_dz, j_dir)`` for dense storage."""

    def r_of_z_and_flat(z_in: Array, flat_p: Array) -> Array:
        return jnp.asarray(residual_of_z_and_params(z_in, source.unflatten(flat_p)))

    if m == 0 and p_size == 0:
        primal_raw = r_of_z_and_flat(z_star, flat_params)
        n_res = primal_raw.size
        return (
            primal_raw,
            jnp.zeros((n_res, 0), dtype=jnp.float64),
            jnp.zeros((n_res, 0), dtype=jnp.float64),
        )

    primal_raw, jvp_fn = jax.linearize(r_of_z_and_flat, z_star, flat_params)
    n_res = primal_raw.size
    _check_dense_element_cap(n_res, p_size, max_dense_elements)

    zeros_p = jnp.zeros_like(flat_params)
    zeros_z = jnp.zeros_like(z_star)
    if m > 0 and n_res > 0:
        dr_dz = (
            jax.vmap(lambda ez: jvp_fn(ez, zeros_p))(jnp.eye(m, dtype=z_star.dtype))
            .astype(jnp.float64)
            .reshape((m, n_res))
            .T
        )
    else:
        dr_dz = jnp.zeros((n_res, m), dtype=jnp.float64)

    if p_size == 0 or n_res == 0:
        return primal_raw, dr_dz, jnp.zeros((n_res, p_size), dtype=jnp.float64)

    direction = _select_sweep_direction(sweep_mode, n_res, p_size)
    match direction:
        case "forward":
            j_dir = (
                jax.vmap(lambda ep: jvp_fn(zeros_z, ep))(
                    jnp.eye(p_size, dtype=flat_params.dtype)
                )
                .astype(jnp.float64)
                .reshape((p_size, n_res))
                .T
            )
        case "reverse":
            vjp_p = jax.linear_transpose(lambda dp: jvp_fn(zeros_z, dp), flat_params)
            basis = jnp.eye(n_res, dtype=primal_raw.dtype).reshape(
                (n_res, *primal_raw.shape)
            )
            j_dir = jax.vmap(lambda cot: vjp_p(cot)[0])(basis).astype(jnp.float64)
        case _:
            assert_never(direction)
    return primal_raw, dr_dz, j_dir


def _unpack_from_optimality(
    sol: GlobalRelationSolution,
    optimality_fn: Callable[[Array, PyTree[Any]], Array],
    source: PyTreeSpace,
    flat_params: Array,
    *,
    rule: CompletionRule,
    pd_tolerance: float,
    require_pd: bool,
    sweep_mode: LinearizationSweepMode,
) -> tuple[Array, Array, Array, Array]:
    z_star = jax.lax.stop_gradient(jnp.asarray(sol.z, dtype=jnp.float64))
    j_c = jax.lax.stop_gradient(jnp.asarray(sol.defining_jacobian, dtype=jnp.float64))
    cond = jax.lax.stop_gradient(
        jnp.asarray(sol.evidence.condition_number, dtype=jnp.float64).reshape(())
    )
    certified = jax.lax.stop_gradient(_is_solution_certified(sol, require_pd=require_pd))
    dz_dtheta = _compute_dz_dtheta_from_optimality(
        z_star,
        j_c,
        optimality_fn,
        source,
        flat_params,
        rule=rule,
        pd_tolerance=pd_tolerance,
        require_pd=require_pd,
        sweep_mode=sweep_mode,
    )
    return _mask_uncertified_completion(z_star, cond, dz_dtheta, certified)


def _unpack_completion(
    completion_fn: Callable[
        [PyTree[Any]], GlobalRelationSolution | JetFactoredCompletion
    ],
    params: PyTree[Any],
    *,
    optimality_fn: Callable[[Array, PyTree[Any]], Array] | None,
    rule: CompletionRule,
    pd_tolerance: float,
    require_pd_for_least_squares: bool,
    source: PyTreeSpace,
    flat_params: Array,
    sweep_mode: LinearizationSweepMode,
) -> tuple[Array, Array, Array, Array]:
    """Compute ``(z_star, defining_condition_number, dz_dtheta, certified)`` once."""
    if optimality_fn is not None:
        raw = completion_fn(params)
        sol = raw.solution if isinstance(raw, JetFactoredCompletion) else raw
        if not isinstance(sol, GlobalRelationSolution):
            raise TypeError(
                "completion_fn must return GlobalRelationSolution or JetFactoredCompletion."
            )
        return _unpack_from_optimality(
            sol,
            optimality_fn,
            source,
            flat_params,
            rule=rule,
            pd_tolerance=pd_tolerance,
            require_pd=require_pd_for_least_squares,
            sweep_mode=sweep_mode,
        )

    # Probe return type without running twice when JetFactoredCompletion supplies optimality_fn.
    sample = jax.eval_shape(completion_fn, params)
    if isinstance(sample, JetFactoredCompletion) and sample.optimality_fn is not None:
        bundle = completion_fn(params)
        if not isinstance(bundle, JetFactoredCompletion) or bundle.optimality_fn is None:
            raise RuntimeError("JetFactoredCompletion lost its optimality_fn.")
        return _unpack_from_optimality(
            bundle.solution,
            bundle.optimality_fn,
            source,
            flat_params,
            rule=bundle.rule,
            pd_tolerance=bundle.pd_tolerance,
            require_pd=bundle.require_pd_for_least_squares,
            sweep_mode=sweep_mode,
        )

    effective_require_pd = (
        sample.require_pd_for_least_squares
        if isinstance(sample, JetFactoredCompletion)
        else require_pd_for_least_squares
    )

    def solution_only(candidate: PyTree[Any]) -> GlobalRelationSolution:
        result = completion_fn(candidate)
        return result.solution if isinstance(result, JetFactoredCompletion) else result

    return _compute_dz_dtheta_from_completion_fn(
        solution_only,
        source,
        flat_params,
        require_pd=effective_require_pd,
        sweep_mode=sweep_mode,
    )


def _validate_linearization_inputs(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    completion_fn: Callable[
        [PyTree[Any]], GlobalRelationSolution | JetFactoredCompletion
    ],
    *,
    policy: JetFactoredLinearizationPolicy | None,
    optimality_fn: Callable[[Array, PyTree[Any]], Array] | None,
    rule: CompletionRule,
    pd_tolerance: float,
    require_pd_for_least_squares: bool,
    pointwise_jet: PointwiseJetDecomposition | None,
) -> tuple[JetFactoredLinearizationPolicy, CompletionRule, float]:
    if not callable(residual_of_z_and_params):
        raise TypeError("residual_of_z_and_params must be callable.")
    if not callable(completion_fn):
        raise TypeError("completion_fn must be callable.")
    if optimality_fn is not None and not callable(optimality_fn):
        raise TypeError("optimality_fn must be callable or None.")
    if pointwise_jet is not None and not isinstance(
        pointwise_jet, PointwiseJetDecomposition
    ):
        raise TypeError("pointwise_jet must be PointwiseJetDecomposition or None.")
    policy_ = JetFactoredLinearizationPolicy() if policy is None else policy
    if not isinstance(policy_, JetFactoredLinearizationPolicy):
        raise TypeError("policy must be JetFactoredLinearizationPolicy or None.")
    if policy_.storage == "factored" and pointwise_jet is not None:
        raise ValueError("pointwise_jet is only supported with storage='dense'.")
    rule_ = parse(rule, CompletionRule, "rule")
    pd_tol = finite_real_scalar(pd_tolerance, "pd_tolerance")
    if pd_tol < 0.0:
        raise ValueError("pd_tolerance must be nonnegative.")
    if not isinstance(require_pd_for_least_squares, bool):
        raise TypeError("require_pd_for_least_squares must be boolean.")
    return policy_, rule_, pd_tol


def _build_dense_linearization_actions(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    z_star: Array,
    dz_dtheta: Array,
    certified: Array,
    validated_params: PyTree[Any],
    flat_params: Array,
    source: PyTreeSpace,
    *,
    policy: JetFactoredLinearizationPolicy,
    pointwise_jet: PointwiseJetDecomposition | None,
) -> tuple[
    Array,
    AbstractVectorSpace,
    Callable[[PyTree[Any]], Array],
    Callable[[Array], PyTree[Array]],
]:
    m = z_star.shape[0]
    p_size = source.size
    if pointwise_jet is None:
        primal_raw, dr_dz, j_dir = _assemble_dense_direct_jacobian(
            residual_of_z_and_params,
            z_star,
            flat_params,
            source,
            m=m,
            p_size=p_size,
            max_dense_elements=policy.max_dense_elements,
            sweep_mode=policy.sweep_mode,
        )
        target = ArraySpace(primal_raw.shape, dtype=primal_raw.dtype)
        primal = target.validate(primal_raw)
    else:
        primal_raw, dr_dz = _primal_and_dr_dz(
            residual_of_z_and_params, z_star, validated_params, m
        )
        target = ArraySpace(primal_raw.shape, dtype=primal_raw.dtype)
        primal = target.validate(primal_raw)
        _check_dense_element_cap(target.size, p_size, policy.max_dense_elements)
        j_dir = _assemble_pointwise_direct_jacobian(
            pointwise_jet,
            z_star,
            flat_params,
            source,
            n_res=target.size,
            p_size=p_size,
        )
    j_total = j_dir + (dr_dz @ dz_dtheta) if m > 0 else j_dir
    j_total = jnp.where(certified, j_total, jnp.full_like(j_total, jnp.nan))
    pushforward: Callable[[PyTree[Any]], Array] = _DenseResidualPushforward(
        jacobian=j_total,
        source=source,
        target_shape=target.shape,
        target_dtype=target.dtype,
    )
    pullback: Callable[[Array], PyTree[Array]] = _DenseResidualPullback(
        jacobian=j_total,
        source=source,
    )
    return primal, target, pushforward, pullback


def _build_factored_linearization_actions(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    z_star: Array,
    dz_dtheta: Array,
    certified: Array,
    validated_params: PyTree[Any],
    source: PyTreeSpace,
    /,
) -> tuple[
    Array,
    AbstractVectorSpace,
    Callable[[PyTree[Any]], Array],
    Callable[[Array], PyTree[Array]],
]:
    m = z_star.shape[0]

    def direct_of_params(candidate: PyTree[Any]) -> Array:
        return jnp.asarray(residual_of_z_and_params(z_star, candidate))

    direct_lin = prepare_linearization(
        direct_of_params,
        validated_params,
        source=source,
    )
    primal = jnp.asarray(direct_lin.primal)
    target = direct_lin.target
    n_res = target.size

    if m > 0 and n_res > 0:

        def residual_of_z(z_val: Array) -> Array:
            return jnp.asarray(
                residual_of_z_and_params(z_val, validated_params), dtype=jnp.float64
            ).reshape((-1,))

        dr_dz = jnp.asarray(jax.jacfwd(residual_of_z)(z_star), dtype=jnp.float64).reshape(
            (n_res, m)
        )
    else:
        dr_dz = jnp.zeros((n_res, m), dtype=jnp.float64)

    pushforward: Callable[[PyTree[Any]], Array] = _FactoredResidualPushforward(
        direct=direct_lin,
        dr_dz=dr_dz,
        dz_dtheta=dz_dtheta,
        certified=certified,
        source=source,
        target_shape=primal.shape,
        target_dtype=np.dtype(primal.dtype),
    )
    pullback: Callable[[Array], PyTree[Array]] = _FactoredResidualPullback(
        direct=direct_lin,
        dr_dz=dr_dz,
        dz_dtheta=dz_dtheta,
        certified=certified,
        source=source,
    )
    return primal, target, pushforward, pullback


def build_jet_factored_residual_linearization(
    residual_of_z_and_params: Callable[[Array, PyTree[Any]], Array],
    completion_fn: Callable[
        [PyTree[Any]], GlobalRelationSolution | JetFactoredCompletion
    ],
    params: PyTree[Any],
    /,
    *,
    policy: JetFactoredLinearizationPolicy | None = None,
    optimality_fn: Callable[[Array, PyTree[Any]], Array] | None = None,
    rule: CompletionRule = "root",
    pd_tolerance: float = 1e-12,
    require_pd_for_least_squares: bool = True,
    pointwise_jet: PointwiseJetDecomposition | None = None,
) -> tuple[PreparedLinearization, JetFactoredLinearizationEvidence]:
    """Build a canonical jet-factored ``PreparedLinearization`` and its evidence.

    Suitable for direct use as the ``residual_linearization`` provider of
    ``NonlinearLeastSquaresProblem`` and ``CompositeLeastSquaresProblem``.
    """
    policy_, rule_, pd_tol = _validate_linearization_inputs(
        residual_of_z_and_params,
        completion_fn,
        policy=policy,
        optimality_fn=optimality_fn,
        rule=rule,
        pd_tolerance=pd_tolerance,
        require_pd_for_least_squares=require_pd_for_least_squares,
        pointwise_jet=pointwise_jet,
    )
    source = PyTreeSpace(params)
    validated_params = source.validate(params)
    flat_params = source.flatten(validated_params)
    p_size = source.size

    z_star, cond, dz_dtheta, certified = _unpack_completion(
        completion_fn,
        validated_params,
        optimality_fn=optimality_fn,
        rule=rule_,
        pd_tolerance=pd_tol,
        require_pd_for_least_squares=require_pd_for_least_squares,
        source=source,
        flat_params=flat_params,
        sweep_mode=policy_.sweep_mode,
    )
    m = z_star.shape[0]

    match policy_.storage:
        case "dense":
            primal, target, pushforward, pullback = _build_dense_linearization_actions(
                residual_of_z_and_params,
                z_star,
                dz_dtheta,
                certified,
                validated_params,
                flat_params,
                source,
                policy=policy_,
                pointwise_jet=pointwise_jet,
            )
        case "factored":
            primal, target, pushforward, pullback = _build_factored_linearization_actions(
                residual_of_z_and_params,
                z_star,
                dz_dtheta,
                certified,
                validated_params,
                source,
            )
        case _:
            assert_never(policy_.storage)

    primal = jnp.where(certified, primal, jnp.full_like(primal, jnp.nan))

    n_res = target.size
    evidence = JetFactoredLinearizationEvidence(
        num_residuals=n_res,
        num_parameters=p_size,
        num_unknowns=m,
        storage=policy_.storage,
        rank_update_bound=min(m, p_size, n_res),
        defining_condition_number=cond,
        certified=certified,
    )
    linearization_id = canonical_fingerprint(
        {
            "kind": "jet-factored-residual-linearization",
            "policy": policy_.policy_id,
            "source": source.space_id,
            "target": target.space_id,
            "num_unknowns": m,
        }
    )
    linearization = PreparedLinearization(
        source=source,
        target=target,
        point=validated_params,
        primal=primal,
        pushforward=pushforward,
        pullback=pullback,
        auxiliary=evidence,
        policy=LinearizationPolicy(),
        linearization_id=linearization_id,
    )
    return linearization, evidence


# ---------------------------------------------------------------------------
# FunctionalSolver EnforcementProgram Integration
# ---------------------------------------------------------------------------


def _resolve_completion_inputs(
    completion: GlobalRelationCompletion,
    condition: Condition,
    enforcement_state: EnforcementState | None,
    key: Any,
    /,
) -> tuple[Mapping[str, Any], Array | None]:
    """Resolve boundary_data and warm-start z_init identically to realize()."""
    accepted_step = 0 if enforcement_state is None else enforcement_state.accepted_step
    current = (
        RealizationLifecycleState.initial()
        if enforcement_state is None
        else enforcement_state.realizations.get(
            condition.condition_id, RealizationLifecycleState.initial()
        )
    )
    context = ConditionEvaluationContext(
        condition,
        accepted_step=accepted_step,
        attempt=0,
        prng_key=key,
        exact_required=True,
    )
    src_state = _source_only_lifecycle_state(
        current, completion.boundary_data_source.name
    )
    proposal = propose_refresh(
        (completion.boundary_data_source,), src_state, context=context
    )
    validation = validate_refresh(proposal)
    ready = commit_refresh(src_state, proposal, validation)
    if not validation.accepted:
        raise RuntimeError(
            f"GlobalRelationCompletion boundary_data refresh failed: {validation.message}"
        )
    boundary_data = ready.values[completion.boundary_data_source.name]
    if not isinstance(boundary_data, Mapping):
        raise TypeError("Resolved boundary_data_source value must be a Mapping.")

    prev_z = current.values.get(_WARM_START_KEY)
    z_init: Array | None = None
    if prev_z is not None:
        prev_arr = jnp.asarray(prev_z, dtype=jnp.float64)
        if prev_arr.shape == (completion.prepared_relation.num_unknowns,):
            z_init = jax.lax.stop_gradient(prev_arr)
    return boundary_data, z_init


def _apply_realization_specs(
    specs: tuple[EnforcementSpec, ...],
    fields: Mapping[str, Any],
    enforcement_state: EnforcementState | None,
    key: Any,
    /,
) -> frozendict[str, Any]:
    out = frozendict(fields)
    if not specs:
        return out
    accepted_step = 0 if enforcement_state is None else enforcement_state.accepted_step
    realization_states = (
        {} if enforcement_state is None else dict(enforcement_state.realizations)
    )
    for spec in specs:
        realization = spec.realization
        condition = spec.condition
        if realization is None or not isinstance(condition, Condition):
            raise RuntimeError("Invalid EnforcementSpec in EnforcementProgram.")
        context = ConditionEvaluationContext(
            condition,
            accepted_step=accepted_step,
            attempt=0,
            prng_key=key,
            exact_required=True,
        )
        result = realization.realize(
            out,
            realization_states.get(condition.condition_id),
            context=context,
        )
        if not result.successful or result.fields is None:
            raise RuntimeError(result.message)
        out = frozendict(result.fields)
        realization_states[condition.condition_id] = result.state
    return out


def _make_prepared_optimality_evaluator(
    prepared: PreparedGlobalRelation,
    nonlinear_term: Any,
    boundary_data: Mapping[str, Any],
    *,
    is_linear_fast_path: bool,
) -> Callable[[Array, Array, Array | None], Array]:
    """Return ``(z, v_at_volume, v_at_end) -> C(z; v)`` matching solve_global_relation."""

    def evaluate(z: Array, v_vol: Array, v_end: Array | None) -> Array:
        b_eff, moment_fn, residual_fn = _build_residual_operators(
            prepared, v_vol, nonlinear_term, boundary_data, v_end
        )
        m = prepared.num_unknowns
        if m == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        if is_linear_fast_path:
            m_0 = moment_fn(jnp.zeros((m,), dtype=jnp.float64))
            match prepared.rule:
                case "root":
                    return prepared.K_star @ z + m_0 - b_eff
                case "least-squares":
                    return prepared.K_star.T @ (prepared.K_star @ z + m_0 - b_eff)
                case "projected":
                    return z - prepared.apply_k_star_pinv(b_eff - m_0)
                case _:
                    assert_never(prepared.rule)
        return _make_optimality_fn(prepared, b_eff, moment_fn, residual_fn)(z)

    return evaluate


def _certified_solution_mask(
    solution: GlobalRelationSolution,
    *,
    require_pd: bool,
) -> GlobalRelationSolution:
    """Mask non-certified primal ``z*`` to NaN consistently with realize()."""
    certified = _is_solution_certified(solution, require_pd=require_pd)
    z_masked = jnp.where(certified, solution.z, jnp.full_like(solution.z, jnp.nan))
    return GlobalRelationSolution(
        z=z_masked,
        defining_jacobian=solution.defining_jacobian,
        evidence=solution.evidence,
    )


def _locate_single_global_relation_spec(
    enforcement: EnforcementProgram | None, /
) -> tuple[int, GlobalRelationCompletion, Condition] | None:
    if enforcement is None or not enforcement.realization_specs:
        return None
    matches: list[tuple[int, GlobalRelationCompletion, Condition]] = []
    for idx, spec in enumerate(enforcement.realization_specs):
        if isinstance(spec.realization, GlobalRelationCompletion):
            if not isinstance(spec.condition, Condition):
                raise RuntimeError("GlobalRelationCompletion requires a Condition.")
            matches.append((idx, spec.realization, spec.condition))
    if len(matches) != 1:
        return None
    return matches[0]


def _require_source_domain_function(
    pre_fields: Mapping[str, Any],
    source_field: str,
    /,
) -> DomainFunction:
    base_field = pre_fields[source_field]
    if not isinstance(base_field, DomainFunction):
        raise TypeError(
            f"GlobalRelationCompletion field {source_field!r} "
            f"must be a DomainFunction; got {type(base_field).__name__}."
        )
    return base_field


def _evaluate_source_v_traces(
    pre_fields: Mapping[str, Any],
    source_field: str,
    prepared_rel: PreparedGlobalRelation,
    key: Any,
    /,
) -> tuple[DomainFunction, Array, Array | None]:
    base_field = _require_source_domain_function(pre_fields, source_field)
    v_vol = _evaluate_domain_function_on_coords(
        base_field, prepared_rel.volume_coords, key=key
    )
    v_end = (
        _evaluate_domain_function_on_coords(base_field, prepared_rel.end_coords, key=key)
        if prepared_rel.end_coords is not None
        else None
    )
    return base_field, v_vol, v_end


def _evaluate_completed_residual(
    pre_fields: Mapping[str, Any],
    z: Array,
    *,
    completion: GlobalRelationCompletion,
    boundary_data: Mapping[str, Any],
    suffix_specs: tuple[EnforcementSpec, ...],
    enforcement_state: EnforcementState | None,
    key: Any,
    terms: tuple[Any, ...],
    iteration: Any,
) -> Array:
    base_field = _require_source_domain_function(pre_fields, completion.source_field)
    completed = DomainFunction(
        domain=base_field.domain,
        deps=base_field.deps,
        func=_CompletedGlobalRelationEvaluator(
            base_field.func,
            completion.prepared_relation.lift,
            z,
            boundary_data,
        ),
        metadata=_drop_model_construction_certificates(base_field.metadata),
    )
    updated = dict(pre_fields)
    updated[completion.source_field] = completed
    with derivative_runtime_context():
        enforced = _apply_realization_specs(suffix_specs, updated, enforcement_state, key)
        pieces = tuple(
            _blocks_to_vector(
                _evaluate_prepared_residual_term_enforced(
                    enforced,
                    term,
                    iteration=iteration,
                )
            )
            for term in terms
        )
    return pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=0)


def _build_attempt_linearizer(
    *,
    enforcement: EnforcementProgram,
    completion: GlobalRelationCompletion,
    condition: Condition,
    prefix_specs: tuple[EnforcementSpec, ...],
    suffix_specs: tuple[EnforcementSpec, ...],
    is_linear_fp: bool,
    policy: JetFactoredLinearizationPolicy,
    model_state: Any,
    fixed: Any,
    physical: Any,
    terms: tuple[Any, ...],
) -> Callable[[PyTree[Any]], PreparedLinearization]:
    prepared_rel = completion.prepared_relation
    cfg = completion.solver_config
    enforcement_state = physical.enforcement_state
    key = physical.model_loss_key
    boundary_data, z_init = _resolve_completion_inputs(
        completion, condition, enforcement_state, key
    )
    opt_eval = _make_prepared_optimality_evaluator(
        prepared_rel,
        completion.nonlinear_term,
        boundary_data,
        is_linear_fast_path=is_linear_fp,
    )

    def _pre_fields(parameters: PyTree[Any]) -> frozendict[str, Any]:
        trained, held = functional_lanes(parameters, model_state, fixed)
        raw_functions = _reconstruct_functions(trained, held)
        with derivative_runtime_context():
            local = enforcement._apply_local(raw_functions)
            return _apply_realization_specs(prefix_specs, local, enforcement_state, key)

    def completion_fn(parameters: PyTree[Any]) -> GlobalRelationSolution:
        _, v_vol, v_end = _evaluate_source_v_traces(
            _pre_fields(parameters), completion.source_field, prepared_rel, key
        )
        sol = solve_global_relation(
            prepared_rel,
            v_vol,
            completion.nonlinear_term,
            boundary_data,
            z_init=z_init,
            config=cfg,
            v_at_end=v_end,
        )
        return _certified_solution_mask(sol, require_pd=cfg.require_pd_for_least_squares)

    def optimality_fn(z: Array, parameters: PyTree[Any]) -> Array:
        _, v_vol, v_end = _evaluate_source_v_traces(
            _pre_fields(parameters), completion.source_field, prepared_rel, key
        )
        return opt_eval(z, v_vol, v_end)

    def residual_of_z_and_params(z: Array, parameters: PyTree[Any]) -> Array:
        return _evaluate_completed_residual(
            _pre_fields(parameters),
            z,
            completion=completion,
            boundary_data=boundary_data,
            suffix_specs=suffix_specs,
            enforcement_state=enforcement_state,
            key=key,
            terms=terms,
            iteration=physical.iteration,
        )

    def linearize(parameters: PyTree[Any]) -> PreparedLinearization:
        lin, _ = build_jet_factored_residual_linearization(
            residual_of_z_and_params,
            completion_fn,
            parameters,
            policy=policy,
            optimality_fn=optimality_fn,
            rule=prepared_rel.rule,
            pd_tolerance=cfg.pd_tolerance,
            require_pd_for_least_squares=cfg.require_pd_for_least_squares,
        )
        return lin

    return linearize


def _noop_attempt_builder(
    _model_state: Any, _fixed: Any, _prepared: Any, /
) -> Callable[[PyTree[Any]], PreparedLinearization] | None:
    return None


@final
class _JetFactoredAttemptBuilder(StrictModule):
    """Static-hashable attempt linearizer reading dynamic enforcement from payload."""

    policy: JetFactoredLinearizationPolicy = eqx.field(static=True)
    require_all_terms: bool = eqx.field(static=True)

    def __call__(
        self,
        model_state: Any,
        fixed: Any,
        prepared: Any,
        /,
    ) -> Callable[[PyTree[Any]], PreparedLinearization] | None:
        if isinstance(prepared, PreparedFunctionalUpdate):
            if prepared.residual is None or prepared.residual.transform is not None:
                return None
            physical = prepared.physical
        else:
            physical = prepared
        enforcement = physical.enforcement
        located = _locate_single_global_relation_spec(enforcement)
        if located is None or enforcement is None:
            return None
        terms = materialize_prepared_residual_terms(
            physical, require_all=self.require_all_terms
        )
        if not terms:
            return None
        gr_index, completion, condition = located
        prefix_specs = enforcement.realization_specs[:gr_index]
        suffix_specs = enforcement.realization_specs[gr_index + 1 :]
        is_linear_fp = _use_linear_fast_path(
            completion.prepared_relation, completion.solver_config
        )
        return _build_attempt_linearizer(
            enforcement=enforcement,
            completion=completion,
            condition=condition,
            prefix_specs=prefix_specs,
            suffix_specs=suffix_specs,
            is_linear_fp=is_linear_fp,
            policy=self.policy,
            model_state=model_state,
            fixed=fixed,
            physical=physical,
            terms=terms,
        )


@checked
def functional_jet_factored_linearization_builder(
    enforcement: EnforcementProgram | None,
    *,
    policy: JetFactoredLinearizationPolicy,
    require_all_terms: bool = True,
) -> ResidualLinearizationBuilder:
    """Build an attempt-bound jet-factored ``ResidualLinearizationBuilder``.

    Detects an active ``GlobalRelationCompletion`` in ``enforcement`` and
    returns a ``(model_state, fixed, prepared) -> (params -> PreparedLinearization) | None``
    builder compatible with ``LeastSquaresUpdateRule`` and
    ``CompositeLeastSquaresProblem``. Returns ``None`` per attempt when no
    supported ``GlobalRelationCompletion`` is active or when a surrogate
    residual transform overrides the physical residual map.
    """
    located = _locate_single_global_relation_spec(enforcement)
    if located is None or enforcement is None:
        return _noop_attempt_builder
    if not isinstance(require_all_terms, bool):
        raise TypeError("require_all_terms must be boolean.")
    return _JetFactoredAttemptBuilder(policy, require_all_terms)


__all__ = [
    "JetFactoredCompletion",
    "JetFactoredLinearizationEvidence",
    "JetFactoredLinearizationPolicy",
    "JetLinearizationStorage",
    "LinearizationSweepMode",
    "PointwiseJetDecomposition",
    "build_jet_factored_residual_linearization",
    "functional_jet_factored_linearization_builder",
]
