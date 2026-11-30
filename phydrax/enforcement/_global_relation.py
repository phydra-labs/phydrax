#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Global Relation boundary-trace completion engine and field realization."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._callable import _ensure_special_kwonly_args
from .._custom_root import custom_root
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
    real_number_array,
)
from ..conditions._evidence import ConditionRealizationStamp
from ..conditions._ir import Condition, ConditionQuantifier
from ..domain import AbstractScalarDomain, DomainFunction
from ..domain._evaluation import resolve_batch_evaluator
from ..domain._function import _drop_model_construction_certificates
from ..equations._evolution_green_identity import EvolutionGreenIdentity
from ..equations._green_identity import (
    _extract_ad_trace_for_label,
    AbstractGreenIdentity,
    BiharmonicGreenIdentity,
    BoundaryPartition,
    EllipticGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from ..equations.trefftz._core import AbstractTrefftzBasis
from ..equations.trefftz._global_relation_tests import (
    evaluate_trefftz_traces,
    SupportsTraceEvaluation,
)
from ..geometry._affine_trace_lift import AbstractAffineTraceLift
from ..geometry._spacetime_lift import SpaceTimeIncrementalLift
from ..integration._interpolatory_moments import PreparedInterpolatoryMoments
from ..linalg import (
    ConstraintOperatorPlan,
    DenseLinearOperator,
    DenseLU,
    DenseQR,
    DifferentiationPolicy,
    FactorizationPolicy,
    factorize,
    HermitianSpectrum,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSolveStatus,
    LinearSystem,
    MaterializationPolicy,
    OperatorProperties,
    prepare_constraint_operator,
    PreparedFactorization,
    RankPolicy,
    solve as solve_linear,
    SolveResourcePolicy,
)
from ..nonlinear._batched import pooled_small_root, RootPoolEvidence
from ..nonlinear._sensitivity import SensitivityStatus
from ..nonlinear._types import NonlinearStatus
from ..typing import (
    as_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    parse,
    PRNGKey,
    Scalar,
    Scope,
    Size,
)
from ._lifecycle import (
    AbstractRealizationSource,
    commit_refresh,
    FixedRealizationSource,
    propose_refresh,
    RealizationFailure,
    RealizationLifecyclePhase,
    RealizationLifecycleState,
    RealizationSourceKind,
    RealizationSourceStamp,
    validate_refresh,
)
from ._realization import (
    AbstractFieldRealization,
    ConditionEvaluationContext,
    FieldMap,
    FieldRealizationResult,
    RealizationAdmission,
    RealizationStatus,
)


# ---------------------------------------------------------------------------
# Nominal Dimensions & Closed Selectors
# ---------------------------------------------------------------------------


class TestDim(Dim, minimum=1):
    """Number of adjoint test equations in a Global Relation."""


class UnknownDim(Dim, minimum=0):
    """Number of encoded unknown boundary trace degrees of freedom."""


class AuxDim(Dim, minimum=0):
    """Number of auxiliary unknown boundary trace degrees of freedom."""


class ReducedDim(Dim, minimum=1):
    """Number of reduced test equations after auxiliary annihilation."""


class VolumeQuadDim(Dim, minimum=1):
    """Number of volume quadrature or collocation points."""


class BoundaryQuadDim(Dim, minimum=1):
    """Number of quadrature points on one boundary patch."""


class _CoordDim(Dim, minimum=1):
    """Coordinate dimension of quadrature points."""


class _NormalDim(Dim, minimum=1):
    """Normal vector dimension on a boundary patch."""


type CompletionRule = Literal["root", "least-squares", "projected"]
type LinearFastPathPolicy = Literal["auto", "always", "never"]
type BatchExecutionMode = Literal["vmap", "pooled"]
type RhsEvaluator = Callable[[Mapping[str, Any]], Array]
type NonlinearTerm = Callable[..., Any]

_WARM_START_KEY = "global_relation_z"
_GATE_ZERO_TOLERANCE = 1e-10
_PRIMAL_OK = 0
_PRIMAL_NONFINITE = 1
_PRIMAL_LINEAR_FAILED = 2
_PRIMAL_LINE_SEARCH_FAILED = 3
_PRIMAL_MAX_ITERATIONS = 4


# ---------------------------------------------------------------------------
# Small Helpers
# ---------------------------------------------------------------------------


def _is_traced(*values: Any) -> bool:
    return any(isinstance(value, jax_core.Tracer) for value in values)


def _positional_arity(fn: Callable[..., Any], /) -> int | None:
    """Return positional parameter count, or ``None`` if variadic ``*args``."""
    sig = inspect.signature(fn)
    count = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


def _host_float64_array(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = real_number_array(value, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite entries.")
    return arr


def _finite_fingerprint_float(value: float, /) -> float | str:
    if math.isfinite(value):
        return value
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    return "nan"


def _linalg_policies(
    rows: int, cols: int, /
) -> tuple[MaterializationPolicy, SolveResourcePolicy]:
    entries = max(1_000_000, rows * cols)
    n_max = max(rows, cols, 1)
    mat_bytes = max(64 * 1024 * 1024, entries * 8 * 2)
    work_bytes = max(64 * 1024 * 1024, n_max * n_max * 8 * 8)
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


def _evaluate_basis_batch(basis: AbstractTrefftzBasis, coords: Array, /) -> Array:
    """Evaluate any ``AbstractTrefftzBasis`` on 2D ``coords`` of shape ``(N, D)``."""
    if isinstance(basis, SupportsTraceEvaluation):
        return jnp.asarray(basis.evaluate(coords), dtype=jnp.float64)
    return jax.vmap(lambda pt: jnp.asarray(basis.evaluate(pt), dtype=jnp.float64))(coords)


def _expected_coord_dim(identity: AbstractGreenIdentity, /) -> int:
    if isinstance(identity, EvolutionGreenIdentity):
        return identity.spatial_dim + 1
    return identity.spatial_dim


def _spatial_identity_of(identity: AbstractGreenIdentity, /) -> AbstractGreenIdentity:
    if isinstance(identity, EvolutionGreenIdentity):
        return identity.spatial_identity
    return identity


def _has_conservative_flux(identity: AbstractGreenIdentity, /) -> bool:
    spatial = _spatial_identity_of(identity)
    return (
        isinstance(spatial, OrderR1DGreenIdentity)
        and spatial.conservative_flux is not None
    )


def _validate_aux_bases(
    aux_bases: Mapping[str, ConvertibleToArray] | None,
    num_points: int,
    /,
) -> frozendict[str, Array]:
    if aux_bases is None:
        return frozendict()
    if not isinstance(aux_bases, Mapping):
        raise TypeError("aux_bases must be a mapping from trace label to 2D basis array.")
    normalized: dict[str, Array] = {}
    for raw_label, raw_basis in aux_bases.items():
        label = canonical_identifier(raw_label, "aux_bases key")
        host = _host_float64_array(raw_basis, f"aux_bases[{label!r}]")
        if host.ndim != 2 or host.shape[0] != num_points or host.shape[1] < 1:
            raise ValueError(
                f"aux_bases[{label!r}] must have shape ({num_points}, m_aux >= 1); "
                f"got {host.shape}."
            )
        normalized[label] = jnp.asarray(host, dtype=jnp.float64)
    return frozendict(normalized)


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@final
class BoundaryPatchQuadrature(StrictModule, NonTrainableState):
    """Quadrature nodes, outward normals, weights, and optional auxiliary bases for one patch."""

    __strict_contract__ = True

    coords: Float64[BoundaryQuadDim, _CoordDim]
    normals: Float64[BoundaryQuadDim, _NormalDim]
    weights: Float64[BoundaryQuadDim]
    aux_bases: frozendict[str, Array]

    def __init__(
        self,
        coords: ConvertibleToArray,
        normals: ConvertibleToArray,
        weights: ConvertibleToArray,
        *,
        aux_bases: Mapping[str, ConvertibleToArray] | None = None,
    ) -> None:
        coords_host = _host_float64_array(coords, "coords")
        normals_host = _host_float64_array(normals, "normals")
        weights_host = _host_float64_array(weights, "weights")
        scope = Scope()
        coords_arr = as_array(
            coords_host, Float64[BoundaryQuadDim, _CoordDim], "coords", scope=scope
        )
        normals_arr = as_array(
            normals_host, Float64[BoundaryQuadDim, _NormalDim], "normals", scope=scope
        )
        weights_arr = as_array(
            weights_host, Float64[BoundaryQuadDim], "weights", scope=scope
        )
        coord_dim = coords_arr.shape[1]
        normal_dim = normals_arr.shape[1]
        if normal_dim not in (coord_dim, coord_dim - 1):
            raise ValueError(
                f"normals trailing dimension {normal_dim} must match coords dimension "
                f"{coord_dim} (or {coord_dim - 1} for space-time lateral patches)."
            )
        self.coords = coords_arr
        self.normals = normals_arr
        self.weights = weights_arr
        self.aux_bases = _validate_aux_bases(aux_bases, coords_arr.shape[0])


@final
class VolumeQuadrature(StrictModule, NonTrainableState):
    """Interior volume (or space-time) quadrature nodes and weights."""

    __strict_contract__ = True

    coords: Float64[VolumeQuadDim, _CoordDim]
    weights: Float64[VolumeQuadDim]

    def __init__(
        self,
        coords: ConvertibleToArray,
        weights: ConvertibleToArray,
    ) -> None:
        coords_host = _host_float64_array(coords, "coords")
        weights_host = _host_float64_array(weights, "weights")
        scope = Scope()
        self.coords = as_array(
            coords_host, Float64[VolumeQuadDim, _CoordDim], "coords", scope=scope
        )
        self.weights = as_array(
            weights_host, Float64[VolumeQuadDim], "weights", scope=scope
        )


@final
class GlobalRelationSolverConfig(StrictModule, NonTrainableState):
    """Solver tolerances, globalization, and fast-path controls for completion."""

    max_iterations: int = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    step_tolerance: float = eqx.field(static=True)
    pd_tolerance: float = eqx.field(static=True)
    armijo_c1: float = eqx.field(static=True)
    max_line_search_steps: int = eqx.field(static=True)
    linear_fast_path: LinearFastPathPolicy = eqx.field(static=True)
    gauss_newton_polish_steps: int = eqx.field(static=True)
    require_pd_for_least_squares: bool = eqx.field(static=True)
    config_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 25,
        residual_tolerance: float = 1e-11,
        step_tolerance: float = 1e-12,
        pd_tolerance: float = 1e-12,
        armijo_c1: float = 1e-4,
        max_line_search_steps: int = 12,
        linear_fast_path: LinearFastPathPolicy = "auto",
        gauss_newton_polish_steps: int = 1,
        require_pd_for_least_squares: bool = True,
    ) -> None:
        max_iter = positive_integer(max_iterations, "max_iterations")
        res_tol = positive_finite_float(residual_tolerance, "residual_tolerance")
        step_tol = finite_real_scalar(step_tolerance, "step_tolerance")
        if step_tol < 0.0:
            raise ValueError("step_tolerance must be nonnegative.")
        pd_tol = finite_real_scalar(pd_tolerance, "pd_tolerance")
        if pd_tol < 0.0:
            raise ValueError("pd_tolerance must be nonnegative.")
        c1 = finite_real_scalar(armijo_c1, "armijo_c1")
        if not 0.0 < c1 < 0.5:
            raise ValueError("armijo_c1 must lie strictly in (0, 0.5).")
        ls_steps = positive_integer(max_line_search_steps, "max_line_search_steps")
        fast_path = parse(linear_fast_path, LinearFastPathPolicy, "linear_fast_path")
        polish = nonnegative_integer(
            gauss_newton_polish_steps, "gauss_newton_polish_steps"
        )
        if not isinstance(require_pd_for_least_squares, bool):
            raise TypeError("require_pd_for_least_squares must be boolean.")

        self.max_iterations = max_iter
        self.residual_tolerance = res_tol
        self.step_tolerance = step_tol
        self.pd_tolerance = pd_tol
        self.armijo_c1 = c1
        self.max_line_search_steps = ls_steps
        self.linear_fast_path = fast_path
        self.gauss_newton_polish_steps = polish
        self.require_pd_for_least_squares = require_pd_for_least_squares
        self.config_id = canonical_fingerprint(
            {
                "kind": "global-relation-solver-config",
                "max_iterations": max_iter,
                "residual_tolerance": res_tol,
                "step_tolerance": step_tol,
                "pd_tolerance": pd_tol,
                "armijo_c1": c1,
                "max_line_search_steps": ls_steps,
                "linear_fast_path": fast_path,
                "gauss_newton_polish_steps": polish,
                "require_pd_for_least_squares": require_pd_for_least_squares,
            }
        )


@final
class GlobalRelationEvidence(StrictModule, NonTrainableState):
    """Numerical convergence, conditioning, PD, contraction, and sensitivity evidence."""

    residual_norm: Array
    stationarity_norm: Array
    condition_number: Array
    min_hessian_eigenvalue: Array
    contraction_rate: Array
    pd_certified: Array
    converged: Array
    finite: Array
    iterations: Array
    sensitivity_status_code: Array
    status: RealizationStatus = eqx.field(static=True)
    sensitivity_status: SensitivityStatus = eqx.field(static=True)

    def __init__(
        self,
        *,
        residual_norm: ArrayLike,
        stationarity_norm: ArrayLike,
        condition_number: ArrayLike,
        min_hessian_eigenvalue: ArrayLike,
        contraction_rate: ArrayLike,
        pd_certified: ArrayLike,
        converged: ArrayLike,
        finite: ArrayLike,
        iterations: ArrayLike,
        status: RealizationStatus,
        sensitivity_status: SensitivityStatus,
        sensitivity_status_code: ArrayLike | None = None,
    ) -> None:
        if not isinstance(status, RealizationStatus):
            raise TypeError("status must be a RealizationStatus.")
        if not isinstance(sensitivity_status, SensitivityStatus):
            raise TypeError("sensitivity_status must be a SensitivityStatus.")
        res_arr = jnp.asarray(residual_norm, dtype=jnp.float64)
        stat_arr = jnp.asarray(stationarity_norm, dtype=jnp.float64)
        cond_arr = jnp.asarray(condition_number, dtype=jnp.float64)
        eig_arr = jnp.asarray(min_hessian_eigenvalue, dtype=jnp.float64)
        contr_arr = jnp.asarray(contraction_rate, dtype=jnp.float64)
        pd_arr = jnp.asarray(pd_certified, dtype=jnp.bool_)
        conv_arr = jnp.asarray(converged, dtype=jnp.bool_)
        fin_arr = jnp.asarray(finite, dtype=jnp.bool_)
        iter_arr = jnp.asarray(iterations, dtype=jnp.int32)
        code_arr = (
            jnp.full(res_arr.shape, int(sensitivity_status), dtype=jnp.int32)
            if sensitivity_status_code is None
            else jnp.asarray(sensitivity_status_code, dtype=jnp.int32)
        )
        self.residual_norm = res_arr
        self.stationarity_norm = stat_arr
        self.condition_number = cond_arr
        self.min_hessian_eigenvalue = eig_arr
        self.contraction_rate = contr_arr
        self.pd_certified = pd_arr
        self.converged = conv_arr
        self.finite = fin_arr
        self.iterations = iter_arr
        self.sensitivity_status_code = code_arr
        self.status = status
        self.sensitivity_status = sensitivity_status


@final
class GlobalRelationSolution(StrictModule):
    """Completed unknown trace coordinates, defining Jacobian, and evidence."""

    z: Array
    defining_jacobian: Array
    evidence: GlobalRelationEvidence

    @checked
    def __init__(
        self,
        *,
        z: ArrayLike,
        defining_jacobian: ArrayLike,
        evidence: GlobalRelationEvidence,
    ) -> None:
        z_arr = jnp.asarray(z, dtype=jnp.float64)
        jac_arr = jnp.asarray(defining_jacobian, dtype=jnp.float64)
        if z_arr.ndim != 1:
            raise ValueError(f"z must be 1D; got shape {z_arr.shape}.")
        m = z_arr.shape[0]
        if jac_arr.shape != (m, m):
            raise ValueError(
                f"defining_jacobian must have shape ({m}, {m}); got {jac_arr.shape}."
            )
        self.z = z_arr
        self.defining_jacobian = jac_arr
        self.evidence = evidence


@final
class GlobalRelationBatchSolution(StrictModule):
    """Batched Global Relation completion outputs with per-case evidence."""

    z: Array
    defining_jacobian: Array
    evidence: GlobalRelationEvidence
    all_certified: Array
    execution: BatchExecutionMode = eqx.field(static=True)
    pool_evidence: RootPoolEvidence | None

    @checked
    def __init__(
        self,
        *,
        z: ArrayLike,
        defining_jacobian: ArrayLike,
        evidence: GlobalRelationEvidence,
        all_certified: ArrayLike,
        execution: BatchExecutionMode,
        pool_evidence: RootPoolEvidence | None = None,
    ) -> None:
        exec_mode = parse(execution, BatchExecutionMode, "execution")
        self.z = jnp.asarray(z, dtype=jnp.float64)
        self.defining_jacobian = jnp.asarray(defining_jacobian, dtype=jnp.float64)
        self.evidence = evidence
        self.all_certified = jnp.asarray(all_certified, dtype=jnp.bool_).reshape(())
        self.execution = exec_mode
        self.pool_evidence = pool_evidence


@final
class GlobalRelationAuditReport(StrictModule, NonTrainableState):
    """Independent exact-solution verification report for a prepared Global Relation."""

    __strict_contract__ = True

    residual_norm: Float64[Scalar]
    linear_term_norm: Float64[Scalar]
    nonlinear_moment_norm: Float64[Scalar]
    relative_residual: Float64[Scalar]
    z_error: Float64[Scalar]
    tolerance: float = eqx.field(static=True)
    certified: Bool[Scalar]
    solution: GlobalRelationSolution

    @checked
    def __init__(
        self,
        *,
        residual_norm: ArrayLike,
        linear_term_norm: ArrayLike,
        nonlinear_moment_norm: ArrayLike,
        relative_residual: ArrayLike,
        z_error: ArrayLike,
        tolerance: float,
        certified: ArrayLike,
        solution: GlobalRelationSolution,
    ) -> None:
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be nonnegative.")
        self.residual_norm = jnp.asarray(residual_norm, dtype=jnp.float64).reshape(())
        self.linear_term_norm = jnp.asarray(linear_term_norm, dtype=jnp.float64).reshape(
            ()
        )
        self.nonlinear_moment_norm = jnp.asarray(
            nonlinear_moment_norm, dtype=jnp.float64
        ).reshape(())
        self.relative_residual = jnp.asarray(
            relative_residual, dtype=jnp.float64
        ).reshape(())
        self.z_error = jnp.asarray(z_error, dtype=jnp.float64).reshape(())
        self.tolerance = tol
        self.certified = jnp.asarray(certified, dtype=jnp.bool_).reshape(())
        self.solution = solution


# ---------------------------------------------------------------------------
# Offline Global Relation Plan
# ---------------------------------------------------------------------------


def _validate_plan_boundary_quadrature(
    boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    partition: BoundaryPartition,
    coord_dim: int,
    spatial_dim: int,
    /,
) -> frozendict[str, BoundaryPatchQuadrature]:
    if not isinstance(boundary_quadrature, Mapping):
        raise TypeError(
            "boundary_quadrature must map patch names to BoundaryPatchQuadrature."
        )
    expected = set(partition.patch_order)
    provided = set(boundary_quadrature.keys())
    if provided != expected:
        raise ValueError(
            f"boundary_quadrature keys {sorted(provided)} must match "
            f"partition.patch_order {list(partition.patch_order)}."
        )
    normalized: dict[str, BoundaryPatchQuadrature] = {}
    for patch in partition.patch_order:
        quad = boundary_quadrature[patch]
        if not isinstance(quad, BoundaryPatchQuadrature):
            raise TypeError(
                f"boundary_quadrature[{patch!r}] must be BoundaryPatchQuadrature; "
                f"got {type(quad).__name__}."
            )
        if quad.coords.shape[1] != coord_dim:
            raise ValueError(
                f"boundary_quadrature[{patch!r}].coords dim {quad.coords.shape[1]} "
                f"does not match expected coordinate dim {coord_dim}."
            )
        if quad.normals.shape[1] not in (spatial_dim, coord_dim):
            raise ValueError(
                f"boundary_quadrature[{patch!r}].normals dim {quad.normals.shape[1]} "
                f"must equal spatial_dim {spatial_dim} or coord_dim {coord_dim}."
            )
        for aux_comp in partition.unknown_auxiliary[patch]:
            if aux_comp.label not in quad.aux_bases:
                raise ValueError(
                    f"boundary_quadrature[{patch!r}].aux_bases is missing required "
                    f"auxiliary trace {aux_comp.label!r}."
                )
        normalized[patch] = quad
    return frozendict(normalized)


def _validate_temporal_quadrature(
    quad: VolumeQuadrature | None,
    green_identity: AbstractGreenIdentity,
    name: str,
    /,
) -> VolumeQuadrature | None:
    if quad is None:
        return None
    if not isinstance(green_identity, EvolutionGreenIdentity):
        raise ValueError(f"{name} is only supported with EvolutionGreenIdentity.")
    if quad.coords.shape[1] not in (
        green_identity.spatial_dim,
        green_identity.spatial_dim + 1,
    ):
        raise ValueError(
            f"{name}.coords dim {quad.coords.shape[1]} must match spatial_dim "
            f"{green_identity.spatial_dim} or space-time dim "
            f"{green_identity.spatial_dim + 1}."
        )
    return quad


def _fingerprint_volume_quadrature(
    vol_quad: VolumeQuadrature | PreparedInterpolatoryMoments, /
) -> dict[str, Any]:
    if isinstance(vol_quad, PreparedInterpolatoryMoments):
        return {"kind": "interpolatory-moments", "plan_id": vol_quad.plan_id}
    return {
        "kind": "volume-quadrature",
        "data": array_tree_fingerprint((vol_quad.coords, vol_quad.weights)),
    }


def _fingerprint_boundary_quadrature(
    boundary_quad: Mapping[str, BoundaryPatchQuadrature],
    patch_order: tuple[str, ...],
    /,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for patch in patch_order:
        q = boundary_quad[patch]
        records.append(
            {
                "patch": patch,
                "quad": array_tree_fingerprint((q.coords, q.normals, q.weights)),
                "aux_bases": [
                    {
                        "label": label,
                        "basis": array_tree_fingerprint(q.aux_bases[label]),
                    }
                    for label in sorted(q.aux_bases)
                ],
            }
        )
    return records


def _validate_plan_scalars(
    rule: CompletionRule,
    is_linear: bool,
    annihilator_rcond: float,
    max_unknowns: int,
    max_tests: int,
    /,
) -> tuple[CompletionRule, float, int, int]:
    rule_ = parse(rule, CompletionRule, "rule")
    if not isinstance(is_linear, bool):
        raise TypeError("is_linear must be boolean.")
    rcond = finite_real_scalar(annihilator_rcond, "annihilator_rcond")
    if not 0.0 <= rcond < 1.0:
        raise ValueError("annihilator_rcond must lie in [0, 1).")
    max_u = positive_integer(max_unknowns, "max_unknowns")
    max_t = positive_integer(max_tests, "max_tests")
    return rule_, rcond, max_u, max_t


def _validate_plan_dimensions_and_volume(
    coord_dim: int,
    test_basis: AbstractTrefftzBasis,
    lift: AbstractAffineTraceLift,
    volume_quadrature: VolumeQuadrature | PreparedInterpolatoryMoments,
    max_unknowns: int,
    max_tests: int,
    flux_boundary_quadrature: BoundaryPatchQuadrature | None,
    /,
) -> None:
    if test_basis.dimension != coord_dim:
        raise ValueError(
            f"test_basis.dimension ({test_basis.dimension}) must equal "
            f"expected coordinate dimension {coord_dim}."
        )
    if lift.spatial_dim != coord_dim:
        raise ValueError(
            f"lift.spatial_dim ({lift.spatial_dim}) must equal "
            f"expected coordinate dimension {coord_dim}."
        )
    if lift.num_unknowns > max_unknowns:
        raise ValueError(
            f"lift.num_unknowns ({lift.num_unknowns}) exceeds max_unknowns={max_unknowns}."
        )
    if test_basis.rank > max_tests:
        raise ValueError(
            f"test_basis.rank ({test_basis.rank}) exceeds max_tests={max_tests}."
        )
    if isinstance(volume_quadrature, PreparedInterpolatoryMoments):
        if volume_quadrature.ndim != coord_dim:
            raise ValueError(
                f"volume_quadrature.ndim ({volume_quadrature.ndim}) must equal "
                f"coordinate dimension {coord_dim}."
            )
        if volume_quadrature.num_tests != test_basis.rank:
            raise ValueError(
                f"volume_quadrature.num_tests ({volume_quadrature.num_tests}) "
                f"must match test_basis.rank ({test_basis.rank})."
            )
    elif volume_quadrature.coords.shape[1] != coord_dim:
        raise ValueError(
            f"volume_quadrature.coords dim ({volume_quadrature.coords.shape[1]}) "
            f"must equal coordinate dimension {coord_dim}."
        )
    if flux_boundary_quadrature is not None and (
        flux_boundary_quadrature.coords.shape[1] != coord_dim
    ):
        raise ValueError(
            f"flux_boundary_quadrature.coords dim "
            f"({flux_boundary_quadrature.coords.shape[1]}) must equal {coord_dim}."
        )


def _build_plan_id(
    *,
    green_identity: AbstractGreenIdentity,
    partition: BoundaryPartition,
    test_basis: AbstractTrefftzBasis,
    lift: AbstractAffineTraceLift,
    volume_quadrature: VolumeQuadrature | PreparedInterpolatoryMoments,
    boundary_quadrature: frozendict[str, BoundaryPatchQuadrature],
    terminal_quadrature: VolumeQuadrature | None,
    initial_quadrature: VolumeQuadrature | None,
    flux_boundary_quadrature: BoundaryPatchQuadrature | None,
    rule: CompletionRule,
    is_linear: bool,
    annihilator_rcond: float,
    max_unknowns: int,
    max_tests: int,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "global-relation-plan",
            "identity_id": green_identity.identity_id,
            "partition_id": partition.partition_id,
            "test_basis_id": test_basis.basis_id,
            "lift_id": lift.lift_id,
            "volume": _fingerprint_volume_quadrature(volume_quadrature),
            "boundary": _fingerprint_boundary_quadrature(
                boundary_quadrature, partition.patch_order
            ),
            "terminal": (
                None
                if terminal_quadrature is None
                else array_tree_fingerprint(
                    (terminal_quadrature.coords, terminal_quadrature.weights)
                )
            ),
            "initial": (
                None
                if initial_quadrature is None
                else array_tree_fingerprint(
                    (initial_quadrature.coords, initial_quadrature.weights)
                )
            ),
            "flux_boundary": (
                None
                if flux_boundary_quadrature is None
                else array_tree_fingerprint(
                    (
                        flux_boundary_quadrature.coords,
                        flux_boundary_quadrature.normals,
                        flux_boundary_quadrature.weights,
                    )
                )
            ),
            "rule": rule,
            "is_linear": is_linear,
            "annihilator_rcond": annihilator_rcond,
            "max_unknowns": max_unknowns,
            "max_tests": max_tests,
        }
    )


@final
class GlobalRelationPlan(StrictModule, NonTrainableState):
    """Immutable declarative plan for preparing one Global Relation operator."""

    green_identity: AbstractGreenIdentity
    partition: BoundaryPartition
    test_basis: AbstractTrefftzBasis
    lift: AbstractAffineTraceLift
    volume_quadrature: VolumeQuadrature | PreparedInterpolatoryMoments
    boundary_quadrature: frozendict[str, BoundaryPatchQuadrature]
    terminal_quadrature: VolumeQuadrature | None
    initial_quadrature: VolumeQuadrature | None
    flux_boundary_quadrature: BoundaryPatchQuadrature | None
    rule: CompletionRule = eqx.field(static=True)
    is_linear: bool = eqx.field(static=True)
    annihilator_rcond: float = eqx.field(static=True)
    max_unknowns: int = eqx.field(static=True)
    max_tests: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        green_identity: AbstractGreenIdentity,
        partition: BoundaryPartition,
        test_basis: AbstractTrefftzBasis,
        lift: AbstractAffineTraceLift,
        volume_quadrature: VolumeQuadrature | PreparedInterpolatoryMoments,
        boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
        rule: CompletionRule = "root",
        is_linear: bool = False,
        annihilator_rcond: float = 1e-12,
        max_unknowns: int = 1024,
        max_tests: int = 4096,
        terminal_quadrature: VolumeQuadrature | None = None,
        initial_quadrature: VolumeQuadrature | None = None,
        flux_boundary_quadrature: BoundaryPatchQuadrature | None = None,
    ) -> None:
        partition.validate_against_identity(green_identity)
        rule_, rcond, max_u, max_t = _validate_plan_scalars(
            rule, is_linear, annihilator_rcond, max_unknowns, max_tests
        )
        coord_dim = _expected_coord_dim(green_identity)
        _validate_plan_dimensions_and_volume(
            coord_dim,
            test_basis,
            lift,
            volume_quadrature,
            max_u,
            max_t,
            flux_boundary_quadrature,
        )
        b_quad = _validate_plan_boundary_quadrature(
            boundary_quadrature, partition, coord_dim, green_identity.spatial_dim
        )
        term_q = _validate_temporal_quadrature(
            terminal_quadrature, green_identity, "terminal_quadrature"
        )
        init_q = _validate_temporal_quadrature(
            initial_quadrature, green_identity, "initial_quadrature"
        )

        self.green_identity = green_identity
        self.partition = partition
        self.test_basis = test_basis
        self.lift = lift
        self.volume_quadrature = volume_quadrature
        self.boundary_quadrature = b_quad
        self.terminal_quadrature = term_q
        self.initial_quadrature = init_q
        self.flux_boundary_quadrature = flux_boundary_quadrature
        self.rule = rule_
        self.is_linear = is_linear
        self.annihilator_rcond = rcond
        self.max_unknowns = max_u
        self.max_tests = max_t
        self.plan_id = _build_plan_id(
            green_identity=green_identity,
            partition=partition,
            test_basis=test_basis,
            lift=lift,
            volume_quadrature=volume_quadrature,
            boundary_quadrature=b_quad,
            terminal_quadrature=term_q,
            initial_quadrature=init_q,
            flux_boundary_quadrature=flux_boundary_quadrature,
            rule=rule_,
            is_linear=is_linear,
            annihilator_rcond=rcond,
            max_unknowns=max_u,
            max_tests=max_t,
        )


# ---------------------------------------------------------------------------
# Trace Mapping, Gate Checks & Offline Assembly Helpers
# ---------------------------------------------------------------------------


def _component_to_lift_trace_kind(component: TraceComponent, /) -> str | None:
    """Map a Green identity ``TraceComponent`` to ``AbstractAffineTraceLift`` trace kind."""
    match component.kind:
        case "dirichlet":
            return "dirichlet"
        case "neumann":
            return "neumann"
        case "laplacian":
            return "laplacian"
        case "normal_laplacian":
            return "normal_laplacian"
        case "derivative":
            if component.order == 0:
                return "dirichlet"
            if component.order in (1, 2, 3):
                return f"derivative_{component.order}"
            return None
        case "conormal" | "robin":
            return None
        case _:
            assert_never(component.kind)


def _spatial_normals_for_patch(
    quad: BoundaryPatchQuadrature,
    identity: AbstractGreenIdentity,
    /,
) -> Array:
    d = identity.spatial_dim
    if quad.normals.shape[1] == d:
        return quad.normals
    return quad.normals[:, :d]


def _extract_lift_basis_trace(
    lift: AbstractAffineTraceLift,
    identity: AbstractGreenIdentity,
    component: TraceComponent,
    coords: Array,
    spatial_normals: Array,
    /,
) -> Array:
    """Evaluate trace ``component`` of ``lift.basis`` at boundary ``coords``."""
    n_b = coords.shape[0]
    m = lift.num_unknowns
    if m == 0:
        return jnp.zeros((n_b, 0), dtype=jnp.float64)

    lift_kind = _component_to_lift_trace_kind(component)
    if isinstance(identity, EvolutionGreenIdentity):
        if isinstance(lift, SpaceTimeIncrementalLift) and lift_kind is not None:
            x = coords[:, :-1]
            t = coords[:, -1]
            sp_traces = lift.spatial_lift.basis_traces(x, spatial_normals, (lift_kind,))
            psi_t = lift.temporal_basis(t)
            sp_val = sp_traces[lift_kind]
            return (sp_val[:, :, None] * psi_t[:, None, :]).reshape((n_b, m))
        # General space-time lift: extract spatial trace at fixed time slice via AD.
        spatial_id = identity.spatial_identity
        diff = (
            spatial_id.diffusion
            if isinstance(spatial_id, EllipticGreenIdentity)
            else None
        )

        def _basis_at_x_t(pt_xt: Array, n_x: Array, /) -> Array:
            x_pt = pt_xt[:-1]
            t_pt = pt_xt[-1:]

            def _slice(xv: Array, /) -> Array:
                return lift.basis(jnp.concatenate((xv, t_pt), axis=0))

            return _extract_ad_trace_for_label(
                _slice, x_pt, n_x, component.label, diffusion=diff
            )

        return jax.vmap(_basis_at_x_t)(coords, spatial_normals).astype(jnp.float64)

    if lift_kind is not None:
        return lift.basis_traces(coords, spatial_normals, (lift_kind,))[lift_kind].astype(
            jnp.float64
        )
    diff = identity.diffusion if isinstance(identity, EllipticGreenIdentity) else None
    return _extract_ad_trace_for_label(
        lift.basis, coords, spatial_normals, component.label, diffusion=diff
    ).astype(jnp.float64)


def _extract_lift_particular_trace(
    lift: AbstractAffineTraceLift,
    identity: AbstractGreenIdentity,
    component: TraceComponent,
    coords: Array,
    spatial_normals: Array,
    boundary_data: Mapping[str, Any],
    /,
) -> Array:
    """Evaluate trace ``component`` of ``lift.particular(·, boundary_data)``."""
    lift_kind = _component_to_lift_trace_kind(component)
    if isinstance(identity, EvolutionGreenIdentity):
        spatial_id = identity.spatial_identity
        diff = (
            spatial_id.diffusion
            if isinstance(spatial_id, EllipticGreenIdentity)
            else None
        )

        def _part_at_x_t(pt_xt: Array, n_x: Array, /) -> Array:
            x_pt = pt_xt[:-1]
            t_pt = pt_xt[-1:]

            def _slice(xv: Array, /) -> Array:
                return lift.particular(jnp.concatenate((xv, t_pt), axis=0), boundary_data)

            return _extract_ad_trace_for_label(
                _slice, x_pt, n_x, component.label, diffusion=diff
            )

        return jax.vmap(_part_at_x_t)(coords, spatial_normals).astype(jnp.float64)

    if lift_kind is not None:
        return lift.particular_traces(
            coords, spatial_normals, boundary_data, (lift_kind,)
        )[lift_kind].astype(jnp.float64)
    diff = identity.diffusion if isinstance(identity, EllipticGreenIdentity) else None

    def _part_fn(x: Array, /) -> Array:
        return lift.particular(x, boundary_data)

    return _extract_ad_trace_for_label(
        _part_fn, coords, spatial_normals, component.label, diffusion=diff
    ).astype(jnp.float64)


def _gate_check_labels(comp: TraceComponent, spatial_dim: int, /) -> tuple[str, ...]:
    """Return ordered trace labels up to ``comp.order`` that the gate must annihilate."""
    if spatial_dim == 1:
        return tuple("u" if k == 0 else f"d{k}_u" for k in range(comp.order + 1))
    multidim_map = {0: "u", 1: "dn_u", 2: "lap_u", 3: "dn_lap_u"}
    labels: list[str] = []
    for check_order in range(comp.order + 1):
        if check_order == comp.order:
            labels.append(comp.label)
        elif check_order in multidim_map:
            labels.append(multidim_map[check_order])
        else:
            raise ValueError(
                f"Unsupported multidimensional gate check order {check_order} "
                f"for trace component {comp.label!r}."
            )
    return tuple(labels)


def _evaluate_gate_trace_label(
    lift: AbstractAffineTraceLift,
    identity: AbstractGreenIdentity,
    coords: Array,
    normals: Array,
    check_label: str,
    diffusion: Array | None,
    /,
) -> Array:
    if isinstance(identity, EvolutionGreenIdentity):
        if isinstance(lift, SpaceTimeIncrementalLift):
            return _extract_ad_trace_for_label(
                lift.spatial_lift.gate,
                coords[:, :-1],
                normals,
                check_label,
                diffusion=diffusion,
            )
        return jax.vmap(
            lambda pt, n: _extract_ad_trace_for_label(
                lambda xv: lift.gate(jnp.concatenate((xv, pt[-1:]), axis=0)),
                pt[:-1],
                n,
                check_label,
                diffusion=diffusion,
            )
        )(coords, normals)
    return _extract_ad_trace_for_label(
        lift.gate, coords, normals, check_label, diffusion=diffusion
    )


def _verify_initial_quadrature_preservation(
    lift: AbstractAffineTraceLift,
    identity: AbstractGreenIdentity,
    initial_quadrature: VolumeQuadrature | None,
    /,
) -> None:
    """Verify ``beta(x, t_0) == 0`` and ``l(x, t_0) == 0`` on prescribed initial slice."""
    if initial_quadrature is None or not isinstance(identity, EvolutionGreenIdentity):
        return
    init_coords = _stamp_time_coords(
        initial_quadrature.coords, identity.spatial_dim, identity.t_start
    )
    gate_vals = np.asarray(lift.gate(init_coords), dtype=np.float64)
    if not np.all(np.isfinite(gate_vals)):
        raise ValueError("Lift gate produced non-finite values on initial_quadrature.")
    gate_defect = float(np.max(np.abs(gate_vals)))
    if gate_defect > _GATE_ZERO_TOLERANCE:
        raise ValueError(
            f"Lift gate vanishes insufficiently on initial_quadrature at "
            f"t_start={identity.t_start} (max gate defect={gate_defect:.3e})."
        )
    if lift.num_unknowns > 0:
        basis_vals = np.asarray(lift.basis(init_coords), dtype=np.float64)
        if not np.all(np.isfinite(basis_vals)):
            raise ValueError(
                "Lift basis produced non-finite values on initial_quadrature."
            )
        basis_defect = float(np.max(np.abs(basis_vals)))
        if basis_defect > _GATE_ZERO_TOLERANCE:
            raise ValueError(
                f"Lift basis must vanish on initial_quadrature at "
                f"t_start={identity.t_start} so prescribed initial data is not "
                f"contaminated by unknown traces (max basis defect={basis_defect:.3e})."
            )


def _verify_gate_preservation(
    lift: AbstractAffineTraceLift,
    identity: AbstractGreenIdentity,
    partition: BoundaryPartition,
    boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    initial_quadrature: VolumeQuadrature | None = None,
    /,
) -> None:
    """Verify that the gate ``beta`` does not contaminate encoded or initial traces."""
    _verify_initial_quadrature_preservation(lift, identity, initial_quadrature)
    spatial_id = _spatial_identity_of(identity)
    diff = spatial_id.diffusion if isinstance(spatial_id, EllipticGreenIdentity) else None
    for patch in partition.patch_order:
        encoded = partition.unknown_encoded[patch]
        if not encoded:
            continue
        quad = boundary_quadrature[patch]
        normals = _spatial_normals_for_patch(quad, identity)
        for comp in encoded:
            if comp.order < lift.gate_vanishing_order:
                continue
            for check_label in _gate_check_labels(comp, spatial_id.spatial_dim):
                vals = _evaluate_gate_trace_label(
                    lift, identity, quad.coords, normals, check_label, diff
                )
                defect = float(np.max(np.abs(np.asarray(vals, dtype=np.float64))))
                if defect > _GATE_ZERO_TOLERANCE:
                    raise ValueError(
                        f"Lift gate vanishes insufficiently on patch {patch!r} for "
                        f"unknown_encoded trace {comp.label!r} (checked {check_label!r}, "
                        f"order={comp.order}, "
                        f"gate_vanishing_order={lift.gate_vanishing_order}, "
                        f"max gate trace defect={defect:.3e})."
                    )


def _lookup_prescribed_spec(
    boundary_data: Mapping[Any, Any],
    patch: str,
    label: str,
    /,
) -> tuple[bool, Any]:
    """Deterministically resolve an explicit prescribed trace datum if provided."""
    prescribed_block = boundary_data.get("prescribed")
    if isinstance(prescribed_block, Mapping):
        if (patch, label) in prescribed_block:
            return True, prescribed_block[(patch, label)]
        patch_entry = prescribed_block.get(patch)
        if isinstance(patch_entry, Mapping) and label in patch_entry:
            return True, patch_entry[label]
    patch_map = boundary_data.get(patch)
    if isinstance(patch_map, Mapping) and label in patch_map:
        return True, patch_map[label]
    if (patch, label) in boundary_data:
        return True, boundary_data[(patch, label)]
    colon_key = f"{patch}:{label}"
    if colon_key in boundary_data:
        return True, boundary_data[colon_key]
    if label in boundary_data:
        return True, boundary_data[label]
    return False, None


def _eval_prescribed_spec(
    spec: Any,
    coords: Array,
    normals: Array,
    /,
) -> Array:
    """Evaluate a prescribed trace datum (scalar, array, or callable) at ``coords``."""
    n_b = coords.shape[0]
    if callable(spec):
        arity = _positional_arity(spec)
        raw = spec(coords) if arity == 1 else spec(coords, normals)
        arr = jnp.asarray(raw, dtype=jnp.float64)
    else:
        arr = jnp.asarray(spec, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_b,))
    if arr.shape == (n_b, 1):
        return arr[:, 0]
    if arr.shape == (n_b,):
        return arr
    raise ValueError(
        f"Prescribed boundary trace must have shape ({n_b},), ({n_b}, 1), or (); "
        f"got {arr.shape}."
    )


def _stamp_time_coords(
    coords: Array,
    spatial_dim: int,
    time_value: float,
    /,
) -> Array:
    if coords.shape[1] == spatial_dim + 1:
        return coords
    t_col = jnp.full((coords.shape[0], 1), time_value, dtype=jnp.float64)
    return jnp.concatenate((coords, t_col), axis=-1)


def _assemble_patch_operators(
    plan: GlobalRelationPlan,
    /,
) -> tuple[
    Array,
    Array,
    tuple[tuple[str, BoundaryPatchQuadrature, Array, frozendict[str, Array]], ...],
]:
    """Assemble host operators ``B``, ``B_prime`` and cached per-patch concomitant matrices."""
    p = plan.test_basis.rank
    m = plan.lift.num_unknowns
    b_mat = jnp.zeros((p, m), dtype=jnp.float64)
    b_prime_blocks: list[Array] = []
    patch_cache: list[
        tuple[str, BoundaryPatchQuadrature, Array, frozendict[str, Array]]
    ] = []

    for patch in plan.partition.patch_order:
        quad = plan.boundary_quadrature[patch]
        spatial_normals = _spatial_normals_for_patch(quad, plan.green_identity)
        phi_traces = evaluate_trefftz_traces(
            plan.test_basis,
            quad.coords,
            spatial_normals,
            plan.green_identity.required_test_traces,
        )
        conc_weights = plan.green_identity.concomitant_weights(
            phi_traces, spatial_normals, quad.coords
        )
        weighted_conc: dict[str, Array] = {}
        for comp in plan.green_identity.cauchy_traces:
            w_raw = jnp.asarray(conc_weights[comp.label], dtype=jnp.float64)
            if w_raw.ndim == 1:
                w_raw = w_raw[:, None]
            # Shape (p, N_b): row k holds w_q * concomitant_weight(phi_k, x_q).
            weighted_conc[comp.label] = (quad.weights[:, None] * w_raw).T

        for comp in plan.partition.unknown_encoded[patch]:
            if m > 0:
                lift_trace = _extract_lift_basis_trace(
                    plan.lift,
                    plan.green_identity,
                    comp,
                    quad.coords,
                    spatial_normals,
                )
                b_mat = b_mat + weighted_conc[comp.label] @ lift_trace

        for comp in plan.partition.unknown_auxiliary[patch]:
            aux_basis = quad.aux_bases[comp.label]
            b_prime_blocks.append(weighted_conc[comp.label] @ aux_basis)

        patch_cache.append((patch, quad, spatial_normals, frozendict(weighted_conc)))

    b_prime = (
        jnp.concatenate(b_prime_blocks, axis=1)
        if b_prime_blocks
        else jnp.zeros((p, 0), dtype=jnp.float64)
    )
    return b_mat, b_prime, tuple(patch_cache)


@final
class _PlanPatchRhsData(StrictModule, NonTrainableState):
    """Per-patch quadrature, normals, and weighted concomitant operators as PyTree leaves."""

    quad: BoundaryPatchQuadrature
    spatial_normals: Array
    weighted_conc: frozendict[str, Array]
    patch: str = eqx.field(static=True)


@final
class _PlanRhsEvaluator(StrictModule, NonTrainableState):
    """Callable PyTree module evaluating ``f(d)`` without hiding arrays in closures."""

    green_identity: AbstractGreenIdentity
    partition: BoundaryPartition
    lift: AbstractAffineTraceLift
    patches: tuple[_PlanPatchRhsData, ...]
    end_coords: Array | None
    end_test_weights: Array | None
    init_coords: Array | None
    init_test_weights: Array | None
    num_tests: int = eqx.field(static=True)

    def _patch_rhs(
        self,
        entry: _PlanPatchRhsData,
        boundary_data: Mapping[str, Any],
        /,
    ) -> Array:
        delta = jnp.zeros((self.num_tests,), dtype=jnp.float64)
        for comp in self.partition.prescribed[entry.patch]:
            found, spec = _lookup_prescribed_spec(boundary_data, entry.patch, comp.label)
            if found:
                trace_val = _eval_prescribed_spec(
                    spec, entry.quad.coords, entry.spatial_normals
                )
            else:
                trace_val = _extract_lift_particular_trace(
                    self.lift,
                    self.green_identity,
                    comp,
                    entry.quad.coords,
                    entry.spatial_normals,
                    boundary_data,
                )
            delta = delta - entry.weighted_conc[comp.label] @ trace_val

        for comp in self.partition.unknown_encoded[entry.patch]:
            part_trace = _extract_lift_particular_trace(
                self.lift,
                self.green_identity,
                comp,
                entry.quad.coords,
                entry.spatial_normals,
                boundary_data,
            )
            delta = delta - entry.weighted_conc[comp.label] @ part_trace
        return delta

    def __call__(self, boundary_data: Mapping[str, Any], /) -> Array:
        rhs = jnp.zeros((self.num_tests,), dtype=jnp.float64)
        for entry in self.patches:
            rhs = rhs + self._patch_rhs(entry, boundary_data)

        if self.end_coords is not None and self.end_test_weights is not None:
            l0_end = self.lift.particular(self.end_coords, boundary_data).astype(
                jnp.float64
            )
            rhs = rhs - self.end_test_weights @ l0_end

        if self.init_coords is not None and self.init_test_weights is not None:
            if "u0" in boundary_data and boundary_data["u0"] is not None:
                u0_spec = boundary_data["u0"]
                spatial_init = self.init_coords[:, : self.green_identity.spatial_dim]
                u0_vals = _eval_prescribed_spec(
                    u0_spec, spatial_init, jnp.zeros_like(spatial_init)
                )
            else:
                u0_vals = self.lift.particular(self.init_coords, boundary_data).astype(
                    jnp.float64
                )
            rhs = rhs + self.init_test_weights @ u0_vals

        return rhs


def _build_plan_rhs_evaluator(
    plan: GlobalRelationPlan,
    patch_cache: tuple[
        tuple[str, BoundaryPatchQuadrature, Array, frozendict[str, Array]], ...
    ],
    end_coords: Array | None,
    end_test_weights: Array | None,
    init_coords: Array | None,
    init_test_weights: Array | None,
    /,
) -> RhsEvaluator:
    """Build deterministic ``f(d)`` PyTree evaluator over prescribed, particular, and initial data."""
    patch_entries = tuple(
        _PlanPatchRhsData(
            quad=quad,
            spatial_normals=spatial_normals,
            weighted_conc=weighted_conc,
            patch=patch,
        )
        for patch, quad, spatial_normals, weighted_conc in patch_cache
    )
    return _PlanRhsEvaluator(
        green_identity=plan.green_identity,
        partition=plan.partition,
        lift=plan.lift,
        patches=patch_entries,
        end_coords=end_coords,
        end_test_weights=end_test_weights,
        init_coords=init_coords,
        init_test_weights=init_test_weights,
        num_tests=plan.test_basis.rank,
    )


def _build_conservative_flux_weights(
    plan: GlobalRelationPlan,
    volume_coords: Array,
    volume_weights: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Precompute conservative-flux test gradients and boundary test values."""
    identity = plan.green_identity
    spatial_dim = identity.spatial_dim
    zero_vol_normals = jnp.zeros((volume_coords.shape[0], spatial_dim), dtype=jnp.float64)
    vol_grad = evaluate_trefftz_traces(
        plan.test_basis, volume_coords, zero_vol_normals, ("grad_u",)
    )["grad_u"].astype(jnp.float64)
    # Shape (N_v, D_x, p) with volume quadrature weights folded in.
    flux_vol_grad = volume_weights[:, None, None] * vol_grad[:, :spatial_dim, :]

    if plan.flux_boundary_quadrature is not None:
        fb_q = plan.flux_boundary_quadrature
        fb_coords = fb_q.coords
        fb_normals = _spatial_normals_for_patch(fb_q, identity)
        fb_weights = fb_q.weights
    else:
        patches = tuple(
            plan.boundary_quadrature[name] for name in plan.partition.patch_order
        )
        fb_coords = jnp.concatenate(tuple(q.coords for q in patches), axis=0)
        fb_normals = jnp.concatenate(
            tuple(_spatial_normals_for_patch(q, identity) for q in patches), axis=0
        )
        fb_weights = jnp.concatenate(tuple(q.weights for q in patches), axis=0)

    fb_phi = evaluate_trefftz_traces(plan.test_basis, fb_coords, fb_normals, ("u",))[
        "u"
    ].astype(jnp.float64)
    return flux_vol_grad, fb_coords, fb_normals, fb_weights, fb_phi


def _build_annihilator(
    b_prime: Array,
    rcond: float,
    /,
) -> tuple[Array, int, float]:
    """Compute orthonormal left annihilator ``T`` satisfying ``T @ B_prime == 0``."""
    p, m_prime = b_prime.shape
    if m_prime == 0:
        return jnp.eye(p, dtype=jnp.float64), 0, 0.0
    mat_policy, res_policy = _linalg_policies(m_prime, p)
    op = DenseLinearOperator(b_prime.T)
    plan = ConstraintOperatorPlan(
        op,
        require_full_row_rank=False,
        rank=RankPolicy(relative_cutoff=rcond, require_full_rank=False),
        resources=res_policy,
        materialization=mat_policy,
        factorization_kind="svd",
    )
    prepared = prepare_constraint_operator(plan)
    nullity = prepared.nullity
    if nullity < 1:
        raise ValueError(
            f"Auxiliary operator B_prime (shape {(p, m_prime)}, rank={prepared.rank}) "
            "exhausts all test equations (reduced dimension n == 0)."
        )
    t_mat = prepared.nullspace_basis.T.astype(jnp.float64)
    s_vals = np.asarray(prepared.evidence.singular_values, dtype=np.float64)
    sigma_min = float(s_vals[prepared.rank - 1]) if prepared.rank > 0 else 0.0
    return t_mat, prepared.rank, sigma_min


def _analyze_matrix_svd(
    matrix: Array,
    rcond: float,
    /,
) -> tuple[int, float, float, PreparedFactorization | None]:
    """Compute rank, smallest singular value, condition number, and SVD factorization via ``phydrax.linalg``."""
    rows, cols = matrix.shape
    if cols == 0:
        return 0, 0.0, 1.0, None
    mat_policy, res_policy = _linalg_policies(rows, cols)
    fac = factorize(
        DenseLinearOperator(matrix),
        FactorizationPolicy(
            "svd",
            rank=RankPolicy(relative_cutoff=rcond, require_full_rank=False),
            materialization=mat_policy,
            resources=res_policy,
            differentiation=DifferentiationPolicy("rhs-only"),
        ),
    )
    rank = int(np.asarray(fac.rank()))
    s_vals = np.asarray(fac.singular_values(), dtype=np.float64)
    sigma_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    sigma_min = float(s_vals[-1]) if s_vals.size > 0 else 0.0
    cond = float(sigma_max / sigma_min) if sigma_min > 0.0 else math.inf
    return rank, sigma_min, cond, fac


class _ValidatedAssembledOperators(NamedTuple):
    rule: CompletionRule
    rcond: float
    mass_shift: float
    b_jnp: Array
    bp_jnp: Array
    num_tests: int
    num_unknowns: int
    num_aux: int


def _validate_assembled_operators(
    *,
    B: ConvertibleToArray,
    B_prime: ConvertibleToArray | None,
    lift: AbstractAffineTraceLift,
    rule: CompletionRule,
    is_linear: bool,
    annihilator_rcond: float,
    max_unknowns: int,
    max_tests: int,
    stage_mass_shift: float,
) -> _ValidatedAssembledOperators:
    rule_, rcond, max_u, max_t = _validate_plan_scalars(
        rule, is_linear, annihilator_rcond, max_unknowns, max_tests
    )
    mass_shift = finite_real_scalar(stage_mass_shift, "stage_mass_shift")
    b_host = _host_float64_array(B, "B")
    if b_host.ndim != 2 or b_host.shape[0] < 1:
        raise ValueError(f"B must have shape (p >= 1, m >= 0); got {b_host.shape}.")
    p, m = b_host.shape
    if m != lift.num_unknowns:
        raise ValueError(
            f"B column count ({m}) must match lift.num_unknowns ({lift.num_unknowns})."
        )
    if m > max_u:
        raise ValueError(f"Number of unknowns {m} exceeds max_unknowns={max_u}.")
    if p > max_t:
        raise ValueError(f"Number of tests {p} exceeds max_tests={max_t}.")
    if B_prime is None:
        bp_host = np.zeros((p, 0), dtype=np.float64)
    else:
        bp_host = _host_float64_array(B_prime, "B_prime")
        if bp_host.ndim != 2 or bp_host.shape[0] != p:
            raise ValueError(
                f"B_prime must have shape ({p}, m_aux >= 0); got {bp_host.shape}."
            )
    return _ValidatedAssembledOperators(
        rule=rule_,
        rcond=rcond,
        mass_shift=mass_shift,
        b_jnp=jnp.asarray(b_host, dtype=jnp.float64),
        bp_jnp=jnp.asarray(bp_host, dtype=jnp.float64),
        num_tests=p,
        num_unknowns=m,
        num_aux=bp_host.shape[1],
    )


def _build_assembled_fingerprints(
    *,
    plan_id: str | None,
    val: _ValidatedAssembledOperators,
    t_mat: Array,
    ks: _PreparedKStarData,
    vol_coords_arr: Array,
    vol_weights_arr: Array | None,
    interpolatory_moments: PreparedInterpolatoryMoments | None,
    end_coords_arr: Array | None,
    end_weights_arr: Array | None,
    green_identity: AbstractGreenIdentity | None,
    flux_bundle: tuple[
        Array | None, Array | None, Array | None, Array | None, Array | None
    ],
    lift: AbstractAffineTraceLift,
    is_linear: bool,
    num_reduced: int,
    rank_bp: int,
) -> tuple[str, str]:
    volume_fp = {
        "volume_coords": array_tree_fingerprint(vol_coords_arr),
        "volume_test_weights": (
            None if vol_weights_arr is None else array_tree_fingerprint(vol_weights_arr)
        ),
        "interpolatory_moments_plan_id": (
            None if interpolatory_moments is None else interpolatory_moments.plan_id
        ),
    }
    aux_fp = {
        "J_end": (None if ks.j_end_jnp is None else array_tree_fingerprint(ks.j_end_jnp)),
        "end_coords": (
            None if end_coords_arr is None else array_tree_fingerprint(end_coords_arr)
        ),
        "end_test_weights": (
            None if end_weights_arr is None else array_tree_fingerprint(end_weights_arr)
        ),
        "green_identity_id": (
            None if green_identity is None else green_identity.identity_id
        ),
        "flux": (None if flux_bundle[0] is None else array_tree_fingerprint(flux_bundle)),
    }
    resolved_plan_id = (
        canonical_identifier(plan_id, "plan_id")
        if plan_id is not None
        else canonical_fingerprint(
            {
                "kind": "assembled-global-relation-plan",
                "B": array_tree_fingerprint(val.b_jnp),
                "B_prime": array_tree_fingerprint(val.bp_jnp),
                "lift_id": lift.lift_id,
                "rule": val.rule,
                "is_linear": is_linear,
                "rcond": val.rcond,
                "stage_mass_shift": val.mass_shift,
                **volume_fp,
                **aux_fp,
            }
        )
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-global-relation",
            "plan_id": resolved_plan_id,
            "num_tests": val.num_tests,
            "num_unknowns": val.num_unknowns,
            "num_aux": val.num_aux,
            "num_reduced": num_reduced,
            "rank_B_prime": rank_bp,
            "rank_K": ks.rank_k,
            "rank_K_star": ks.rank_ks,
            "cond_K_star": _finite_fingerprint_float(ks.cond_ks),
            "K_star": array_tree_fingerprint(ks.k_star),
            "T": array_tree_fingerprint(t_mat),
            "stage_mass_shift": val.mass_shift,
            **volume_fp,
            **aux_fp,
        }
    )
    return resolved_plan_id, prepared_id


class _PreparedKStarData(NamedTuple):
    k_mat: Array
    j_end_jnp: Array | None
    k_star: Array
    rank_k: int
    sigma_min_k: float
    cond_k: float
    rank_ks: int
    sigma_min_ks: float
    cond_ks: float
    factorization: PreparedFactorization | None


def _prepare_k_star_system(
    *,
    t_mat: Array,
    b_jnp: Array,
    j_end: ConvertibleToArray | None,
    lift_basis_vol: Array,
    vol_weights_arr: Array | None,
    interpolatory_moments: PreparedInterpolatoryMoments | None,
    rule: CompletionRule,
    mass_shift: float,
    rcond: float,
    p: int,
    m: int,
) -> _PreparedKStarData:
    k_mat = t_mat @ b_jnp
    j_end_jnp = _validate_optional_j_end(j_end, p, m)
    k_star = k_mat if j_end_jnp is None else (k_mat + t_mat @ j_end_jnp)
    if mass_shift != 0.0 and m > 0:
        j_mass = _compute_stage_mass_matrix(
            lift_basis_vol, vol_weights_arr, interpolatory_moments
        )
        k_star = k_star + jnp.asarray(mass_shift, dtype=jnp.float64) * (t_mat @ j_mass)

    rank_k, sigma_min_k, cond_k, svd_k = _analyze_matrix_svd(k_mat, rcond)
    if j_end_jnp is None and (mass_shift == 0.0 or m == 0):
        rank_ks, sigma_min_ks, cond_ks, svd_ks = rank_k, sigma_min_k, cond_k, svd_k
    else:
        rank_ks, sigma_min_ks, cond_ks, svd_ks = _analyze_matrix_svd(k_star, rcond)

    k_star_fac = _prepare_k_star_factorization(k_star, rule, m, rank_ks, svd_ks, rcond)
    return _PreparedKStarData(
        k_mat=k_mat,
        j_end_jnp=j_end_jnp,
        k_star=k_star,
        rank_k=rank_k,
        sigma_min_k=sigma_min_k,
        cond_k=cond_k,
        rank_ks=rank_ks,
        sigma_min_ks=sigma_min_ks,
        cond_ks=cond_ks,
        factorization=k_star_fac,
    )


# ---------------------------------------------------------------------------
# Prepared Global Relation
# ---------------------------------------------------------------------------


@final
class PreparedGlobalRelation(StrictModule, NonTrainableState):
    """Offline-assembled, annihilated, and certified Global Relation operator."""

    __strict_contract__ = True

    B: Float64[TestDim, UnknownDim]
    B_prime: Float64[TestDim, AuxDim]
    T: Float64[ReducedDim, TestDim]
    K: Float64[ReducedDim, UnknownDim]
    J_end: Float64[TestDim, UnknownDim] | None
    K_star: Float64[ReducedDim, UnknownDim]
    k_star_factorization: PreparedFactorization | None
    volume_coords: Float64[VolumeQuadDim, _CoordDim]
    volume_test_weights: Float64[TestDim, VolumeQuadDim] | None
    reduced_volume_weights: Float64[ReducedDim, VolumeQuadDim] | None
    interpolatory_moments: PreparedInterpolatoryMoments | None
    lift_basis_at_volume: Float64[VolumeQuadDim, UnknownDim]
    gate_at_volume: Float64[VolumeQuadDim]
    end_coords: Array | None
    end_test_weights: Array | None
    reduced_end_weights: Array | None
    gate_at_end: Array | None
    green_identity: AbstractGreenIdentity | None
    flux_volume_grad_weights_reduced: Array | None
    flux_boundary_coords: Array | None
    flux_boundary_normals: Array | None
    flux_boundary_weights_phi_reduced: Array | None
    flux_boundary_lift_basis: Array | None
    lift: AbstractAffineTraceLift
    rhs_evaluator: RhsEvaluator
    rule: CompletionRule = eqx.field(static=True)
    is_linear: bool = eqx.field(static=True)
    annihilator_rcond: float = eqx.field(static=True)
    stage_mass_shift: float = eqx.field(static=True)
    num_tests: Size[TestDim] = eqx.field(static=True)
    num_unknowns: Size[UnknownDim] = eqx.field(static=True)
    num_aux: Size[AuxDim] = eqx.field(static=True)
    num_reduced: Size[ReducedDim] = eqx.field(static=True)
    rank_B_prime: int = eqx.field(static=True)
    sigma_min_B_prime: float = eqx.field(static=True)
    rank_K: int = eqx.field(static=True)
    sigma_min_K: float = eqx.field(static=True)
    cond_K: float = eqx.field(static=True)
    rank_K_star: int = eqx.field(static=True)
    sigma_min_K_star: float = eqx.field(static=True)
    cond_K_star: float = eqx.field(static=True)
    linear_kernel_dim: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)
    prepared_id: Identifier = eqx.field(static=True)

    @classmethod
    @checked
    def from_assembled_operators(
        cls,
        *,
        B: ConvertibleToArray,
        B_prime: ConvertibleToArray | None = None,
        volume_coords: ConvertibleToArray | None = None,
        volume_test_weights: ConvertibleToArray | None = None,
        interpolatory_moments: PreparedInterpolatoryMoments | None = None,
        lift: AbstractAffineTraceLift,
        rhs_evaluator: RhsEvaluator,
        J_end: ConvertibleToArray | None = None,
        rule: CompletionRule = "root",
        is_linear: bool = False,
        annihilator_rcond: float = 1e-12,
        max_unknowns: int = 1024,
        max_tests: int = 4096,
        plan_id: str | None = None,
        end_coords: ConvertibleToArray | None = None,
        end_test_weights: ConvertibleToArray | None = None,
        green_identity: AbstractGreenIdentity | None = None,
        flux_volume_grad_weights: ConvertibleToArray | None = None,
        flux_boundary_coords: ConvertibleToArray | None = None,
        flux_boundary_normals: ConvertibleToArray | None = None,
        flux_boundary_weights: ConvertibleToArray | None = None,
        flux_boundary_phi: ConvertibleToArray | None = None,
        stage_mass_shift: float = 0.0,
    ) -> PreparedGlobalRelation:
        """Prepare a Global Relation directly from pre-assembled host operators."""
        val = _validate_assembled_operators(
            B=B,
            B_prime=B_prime,
            lift=lift,
            rule=rule,
            is_linear=is_linear,
            annihilator_rcond=annihilator_rcond,
            max_unknowns=max_unknowns,
            max_tests=max_tests,
            stage_mass_shift=stage_mass_shift,
        )
        p, m, m_prime = val.num_tests, val.num_unknowns, val.num_aux
        vol_coords_arr, vol_weights_arr = _resolve_assembled_volume(
            volume_coords, volume_test_weights, interpolatory_moments, p, lift.spatial_dim
        )
        t_mat, rank_bp, sigma_min_bp = _build_annihilator(val.bp_jnp, val.rcond)
        n = t_mat.shape[0]
        _validate_rule_dimensions(val.rule, n, m)

        lift_basis_vol = lift.basis(vol_coords_arr).astype(jnp.float64)
        gate_vol = lift.gate(vol_coords_arr).astype(jnp.float64)
        reduced_vol = None if vol_weights_arr is None else (t_mat @ vol_weights_arr)
        ks = _prepare_k_star_system(
            t_mat=t_mat,
            b_jnp=val.b_jnp,
            j_end=J_end,
            lift_basis_vol=lift_basis_vol,
            vol_weights_arr=vol_weights_arr,
            interpolatory_moments=interpolatory_moments,
            rule=val.rule,
            mass_shift=val.mass_shift,
            rcond=val.rcond,
            p=p,
            m=m,
        )
        end_c_arr, end_w_arr, red_end_w, gate_end = _prepare_terminal_arrays(
            end_coords, end_test_weights, t_mat, lift, p
        )
        flux_bundle = _prepare_flux_arrays(
            green_identity=green_identity,
            flux_volume_grad_weights=flux_volume_grad_weights,
            flux_boundary_coords=flux_boundary_coords,
            flux_boundary_normals=flux_boundary_normals,
            flux_boundary_weights=flux_boundary_weights,
            flux_boundary_phi=flux_boundary_phi,
            t_mat=t_mat,
            lift=lift,
            p=p,
            n_vol=vol_coords_arr.shape[0],
        )
        resolved_plan_id, prepared_id = _build_assembled_fingerprints(
            plan_id=plan_id,
            val=val,
            t_mat=t_mat,
            ks=ks,
            vol_coords_arr=vol_coords_arr,
            vol_weights_arr=vol_weights_arr,
            interpolatory_moments=interpolatory_moments,
            end_coords_arr=end_c_arr,
            end_weights_arr=end_w_arr,
            green_identity=green_identity,
            flux_bundle=flux_bundle,
            lift=lift,
            is_linear=is_linear,
            num_reduced=n,
            rank_bp=rank_bp,
        )
        return cls(
            B=val.b_jnp,
            B_prime=val.bp_jnp,
            T=t_mat,
            K=ks.k_mat,
            J_end=ks.j_end_jnp,
            K_star=ks.k_star,
            k_star_factorization=ks.factorization,
            volume_coords=vol_coords_arr,
            volume_test_weights=vol_weights_arr,
            reduced_volume_weights=reduced_vol,
            interpolatory_moments=interpolatory_moments,
            lift_basis_at_volume=lift_basis_vol,
            gate_at_volume=gate_vol,
            end_coords=end_c_arr,
            end_test_weights=end_w_arr,
            reduced_end_weights=red_end_w,
            gate_at_end=gate_end,
            green_identity=green_identity,
            flux_volume_grad_weights_reduced=flux_bundle[0],
            flux_boundary_coords=flux_bundle[1],
            flux_boundary_normals=flux_bundle[2],
            flux_boundary_weights_phi_reduced=flux_bundle[3],
            flux_boundary_lift_basis=flux_bundle[4],
            lift=lift,
            rhs_evaluator=rhs_evaluator,
            rule=val.rule,
            is_linear=is_linear,
            annihilator_rcond=val.rcond,
            stage_mass_shift=val.mass_shift,
            num_tests=p,
            num_unknowns=m,
            num_aux=m_prime,
            num_reduced=n,
            rank_B_prime=rank_bp,
            sigma_min_B_prime=sigma_min_bp,
            rank_K=ks.rank_k,
            sigma_min_K=ks.sigma_min_k,
            cond_K=ks.cond_k,
            rank_K_star=ks.rank_ks,
            sigma_min_K_star=ks.sigma_min_ks,
            cond_K_star=ks.cond_ks,
            linear_kernel_dim=m - ks.rank_k,
            plan_id=resolved_plan_id,
            prepared_id=prepared_id,
        )

    @property
    def has_conservative_flux(self) -> bool:
        return (
            self.green_identity is not None
            and self.flux_volume_grad_weights_reduced is not None
            and self.flux_boundary_coords is not None
            and self.flux_boundary_normals is not None
            and self.flux_boundary_weights_phi_reduced is not None
            and self.flux_boundary_lift_basis is not None
        )

    def apply_k_star_pinv(self, vec: Array, /) -> Array:
        """Apply factored SVD pseudoinverse ``K_*^+ @ vec`` without normal equations."""
        if self.num_unknowns == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        if self.rule != "projected" or self.k_star_factorization is None:
            raise ValueError(
                "Factored K_star pseudoinverse is only available for rule='projected'."
            )
        return self.k_star_factorization.solve(vec).value.astype(jnp.float64)

    def reduced_volume_moments(self, q_vol: Array, /) -> Array:
        """Compute ``T @ (int_Omega phi q dx)`` using dense weights or factorized moments."""
        if self.interpolatory_moments is not None:
            return self.T @ self.interpolatory_moments.moments(q_vol).astype(jnp.float64)
        if self.reduced_volume_weights is None:
            raise RuntimeError("PreparedGlobalRelation lost its volume moment weights.")
        return self.reduced_volume_weights @ q_vol

    def _infer_exact_z_ref(
        self,
        u_exact_fn: Callable[[Array], Array],
        u_vol_exact: Array,
        nonlinear_term: NonlinearTerm | None,
        boundary_data: Mapping[str, Any],
        /,
    ) -> Array:
        m = self.num_unknowns
        k_geom = self.K if self.J_end is None else (self.K + self.T @ self.J_end)
        if self.rank_K < m and self.J_end is None:
            raise ValueError(
                "z_exact is required for audit_exact_solution when K_star is rank-deficient."
            )
        b_full = self.rhs_evaluator(boundary_data).astype(jnp.float64)
        b_red = self.T @ b_full
        q_exact = _eval_nonlinear_term(
            nonlinear_term, u_vol_exact, self.volume_coords, boundary_data
        )
        m_exact = self.reduced_volume_moments(q_exact)
        if self.stage_mass_shift != 0.0:
            m_exact = m_exact + jnp.asarray(
                self.stage_mass_shift, dtype=jnp.float64
            ) * self.reduced_volume_moments(u_vol_exact)
        if self.has_conservative_flux:
            if (
                self.green_identity is None
                or self.flux_boundary_coords is None
                or self.flux_boundary_normals is None
                or self.flux_boundary_weights_phi_reduced is None
                or self.flux_volume_grad_weights_reduced is None
            ):
                raise RuntimeError("PreparedGlobalRelation lost conservative-flux data.")
            u_fb_exact = _eval_point_fn_on_batch(u_exact_fn, self.flux_boundary_coords)
            ibp_exact = self.green_identity.nonlinear_flux_ibp(
                u_boundary=u_fb_exact,
                phi_boundary=self.flux_boundary_weights_phi_reduced,
                boundary_normals=self.flux_boundary_normals,
                u_volume=u_vol_exact,
                phi_grad_volume=self.flux_volume_grad_weights_reduced,
            )
            if ibp_exact is not None:
                m_exact = m_exact + (
                    jnp.sum(ibp_exact.boundary_integrand, axis=0)
                    + jnp.sum(ibp_exact.volume_integrand, axis=0)
                ).astype(jnp.float64)
        qr_res = solve_linear(
            LeastSquaresProblem(DenseLinearOperator(k_geom)),
            b_red - m_exact,
            policy=LinearSolvePolicy(
                DenseQR(),
                rank=RankPolicy(
                    relative_cutoff=self.annihilator_rcond,
                    require_full_rank=True,
                ),
            ),
        )
        qr_ok = (
            qr_res.status == jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
        ) & jnp.all(jnp.isfinite(qr_res.value))
        if not bool(qr_ok):
            raise ValueError(
                "z_exact is required for audit_exact_solution when K + T @ J_end "
                "is rank-deficient."
            )
        return qr_res.value.astype(jnp.float64)

    @checked
    def audit_exact_solution(
        self,
        u_exact_fn: Callable[[Array], Array],
        nonlinear_term: NonlinearTerm | None,
        boundary_data: Mapping[str, Any],
        *,
        z_exact: ArrayLike | None = None,
        tolerance: float = 1e-9,
        config: GlobalRelationSolverConfig | None = None,
    ) -> GlobalRelationAuditReport:
        """Audit exact Global Relation residual and solved ``z*`` error on a known solution."""
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be nonnegative.")
        cfg_eff = GlobalRelationSolverConfig() if config is None else config
        u_vol_exact = _eval_point_fn_on_batch(u_exact_fn, self.volume_coords)
        l0_vol = self.lift.particular(self.volume_coords, boundary_data).astype(
            jnp.float64
        )
        m = self.num_unknowns
        has_z_exact = z_exact is not None
        if z_exact is not None:
            z_ref = jnp.asarray(z_exact, dtype=jnp.float64)
            if z_ref.shape != (m,):
                raise ValueError(f"z_exact must have shape ({m},); got {z_ref.shape}.")
        elif m == 0:
            z_ref = jnp.zeros((0,), dtype=jnp.float64)
        else:
            z_ref = self._infer_exact_z_ref(
                u_exact_fn, u_vol_exact, nonlinear_term, boundary_data
            )

        v_at_volume = _recover_gated_interior(
            u_vol_exact, l0_vol, self.lift_basis_at_volume, z_ref, self.gate_at_volume
        )
        v_at_end: Array | None = None
        if self.end_coords is not None and self.gate_at_end is not None:
            u_end_exact = _eval_point_fn_on_batch(u_exact_fn, self.end_coords)
            l0_end = self.lift.particular(self.end_coords, boundary_data).astype(
                jnp.float64
            )
            l_end = self.lift.basis(self.end_coords).astype(jnp.float64)
            v_at_end = _recover_gated_interior(
                u_end_exact, l0_end, l_end, z_ref, self.gate_at_end
            )

        b_eff, moment_fn, residual_fn = _build_residual_operators(
            self, v_at_volume, nonlinear_term, boundary_data, v_at_end
        )
        lin_vec = self.K_star @ z_ref - b_eff if m > 0 else -b_eff
        nl_vec = moment_fn(z_ref)
        res_vec = residual_fn(z_ref)
        res_norm = jnp.linalg.norm(res_vec)
        lin_norm = jnp.linalg.norm(lin_vec)
        nl_norm = jnp.linalg.norm(nl_vec)
        scale = jnp.maximum(
            jnp.maximum(lin_norm, nl_norm), jnp.asarray(1.0, dtype=jnp.float64)
        )
        rel_res = res_norm / scale

        solution = solve_global_relation(
            self,
            v_at_volume,
            nonlinear_term,
            boundary_data,
            z_init=None,
            config=cfg_eff,
            v_at_end=v_at_end,
        )
        z_err = (
            jnp.linalg.norm(solution.z - z_ref)
            if has_z_exact
            else jnp.asarray(jnp.nan, dtype=jnp.float64)
        )
        tol_arr = jnp.asarray(tol, dtype=jnp.float64)
        z_ok = (
            (
                z_err
                <= tol_arr
                * jnp.maximum(jnp.asarray(1.0, dtype=jnp.float64), jnp.linalg.norm(z_ref))
            )
            if has_z_exact
            else jnp.asarray(True, dtype=jnp.bool_)
        )
        finite = (
            jnp.isfinite(res_norm)
            & jnp.isfinite(rel_res)
            & solution.evidence.finite
            & (jnp.isfinite(z_err) if has_z_exact else jnp.asarray(True, dtype=jnp.bool_))
        )
        pd_ok = (
            solution.evidence.pd_certified
            if cfg_eff.require_pd_for_least_squares
            else jnp.asarray(True, dtype=jnp.bool_)
        )
        nonsingular = solution.evidence.sensitivity_status_code != jnp.asarray(
            SensitivityStatus.SINGULAR.value, dtype=jnp.int32
        )
        certified = (
            finite
            & (rel_res <= tol_arr)
            & solution.evidence.converged
            & pd_ok
            & nonsingular
            & z_ok
        )
        return GlobalRelationAuditReport(
            residual_norm=res_norm,
            linear_term_norm=lin_norm,
            nonlinear_moment_norm=nl_norm,
            relative_residual=rel_res,
            z_error=z_err,
            tolerance=tol,
            certified=certified,
            solution=solution,
        )


def _resolve_assembled_volume(
    volume_coords: ConvertibleToArray | None,
    volume_test_weights: ConvertibleToArray | None,
    interpolatory_moments: PreparedInterpolatoryMoments | None,
    p: int,
    spatial_dim: int,
    /,
) -> tuple[Array, Array | None]:
    if (volume_test_weights is None) == (interpolatory_moments is None):
        raise ValueError(
            "Exactly one of volume_test_weights or interpolatory_moments must be provided."
        )
    if interpolatory_moments is not None:
        if interpolatory_moments.num_tests != p:
            raise ValueError(
                f"interpolatory_moments.num_tests ({interpolatory_moments.num_tests}) "
                f"must match B rows ({p})."
            )
        if interpolatory_moments.ndim != spatial_dim:
            raise ValueError(
                f"interpolatory_moments.ndim ({interpolatory_moments.ndim}) must match "
                f"lift.spatial_dim ({spatial_dim})."
            )
        coords_arr = interpolatory_moments.coordinates().astype(jnp.float64)
        if volume_coords is not None:
            vc = _host_float64_array(volume_coords, "volume_coords")
            if vc.shape != coords_arr.shape:
                raise ValueError(
                    f"volume_coords shape {vc.shape} does not match "
                    f"interpolatory_moments.coordinates() shape {coords_arr.shape}."
                )
        return coords_arr, None

    if volume_coords is None or volume_test_weights is None:
        raise ValueError("volume_coords and volume_test_weights must both be provided.")
    vc_host = _host_float64_array(volume_coords, "volume_coords")
    vw_host = _host_float64_array(volume_test_weights, "volume_test_weights")
    if vc_host.ndim != 2 or vc_host.shape[0] < 1 or vc_host.shape[1] != spatial_dim:
        raise ValueError(
            f"volume_coords must have shape (N_v >= 1, {spatial_dim}); got {vc_host.shape}."
        )
    if vw_host.shape != (p, vc_host.shape[0]):
        raise ValueError(
            f"volume_test_weights must have shape ({p}, {vc_host.shape[0]}); "
            f"got {vw_host.shape}."
        )
    return jnp.asarray(vc_host, dtype=jnp.float64), jnp.asarray(
        vw_host, dtype=jnp.float64
    )


def _validate_rule_dimensions(rule: CompletionRule, n: int, m: int, /) -> None:
    if m == 0:
        return
    match rule:
        case "root":
            if n != m:
                raise ValueError(
                    f"Completion rule 'root' requires square reduced system n == m; "
                    f"got n={n}, m={m}."
                )
        case "least-squares" | "projected":
            if n < m:
                raise ValueError(
                    f"Completion rule {rule!r} requires n >= m; got n={n}, m={m}."
                )
        case _:
            assert_never(rule)


def _validate_optional_j_end(
    j_end: ConvertibleToArray | None, p: int, m: int, /
) -> Array | None:
    if j_end is None:
        return None
    host = _host_float64_array(j_end, "J_end")
    if host.shape != (p, m):
        raise ValueError(f"J_end must have shape ({p}, {m}); got {host.shape}.")
    return jnp.asarray(host, dtype=jnp.float64)


def _compute_stage_mass_matrix(
    lift_basis_vol: Array,
    vol_weights_arr: Array | None,
    interpolatory_moments: PreparedInterpolatoryMoments | None,
    /,
) -> Array:
    if vol_weights_arr is not None:
        return vol_weights_arr @ lift_basis_vol
    if interpolatory_moments is None:
        raise RuntimeError("Missing volume moment operator for stage mass shift.")
    return interpolatory_moments.moments(lift_basis_vol.T).T.astype(jnp.float64)


def _prepare_k_star_factorization(
    k_star: Array,
    rule: CompletionRule,
    m: int,
    rank_k_star: int,
    svd_fac: PreparedFactorization | None,
    rcond: float,
    /,
) -> PreparedFactorization | None:
    """Prepare and cache one ``rhs-only`` factorization of fixed ``K_star``."""
    if m == 0:
        return None
    rows, cols = k_star.shape
    mat_policy, res_policy = _linalg_policies(rows, cols)
    match rule:
        case "projected":
            if rank_k_star < m or svd_fac is None:
                raise ValueError(
                    f"Completion rule 'projected' requires full column rank K_star "
                    f"(rank={rank_k_star} < m={m})."
                )
            return svd_fac
        case "root":
            return factorize(
                DenseLinearOperator(k_star),
                FactorizationPolicy(
                    "lu",
                    materialization=mat_policy,
                    resources=res_policy,
                    differentiation=DifferentiationPolicy("rhs-only"),
                ),
            )
        case "least-squares":
            return factorize(
                DenseLinearOperator(k_star),
                FactorizationPolicy(
                    "qr",
                    rank=RankPolicy(relative_cutoff=rcond, require_full_rank=True),
                    materialization=mat_policy,
                    resources=res_policy,
                    differentiation=DifferentiationPolicy("rhs-only"),
                ),
            )
        case _:
            assert_never(rule)


def _prepare_terminal_arrays(
    end_coords: ConvertibleToArray | None,
    end_test_weights: ConvertibleToArray | None,
    t_mat: Array,
    lift: AbstractAffineTraceLift,
    p: int,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
    if end_coords is None and end_test_weights is None:
        return None, None, None, None
    if end_coords is None or end_test_weights is None:
        raise ValueError("end_coords and end_test_weights must be provided together.")
    ec = _host_float64_array(end_coords, "end_coords")
    ew = _host_float64_array(end_test_weights, "end_test_weights")
    if ec.ndim != 2 or ec.shape[0] < 1 or ec.shape[1] != lift.spatial_dim:
        raise ValueError(
            f"end_coords must have shape (N_e >= 1, {lift.spatial_dim}); got {ec.shape}."
        )
    if ew.shape != (p, ec.shape[0]):
        raise ValueError(
            f"end_test_weights must have shape ({p}, {ec.shape[0]}); got {ew.shape}."
        )
    ec_jnp = jnp.asarray(ec, dtype=jnp.float64)
    ew_jnp = jnp.asarray(ew, dtype=jnp.float64)
    return ec_jnp, ew_jnp, t_mat @ ew_jnp, lift.gate(ec_jnp).astype(jnp.float64)


def _validate_flux_host_arrays(
    *,
    flux_volume_grad_weights: ConvertibleToArray,
    flux_boundary_coords: ConvertibleToArray,
    flux_boundary_normals: ConvertibleToArray,
    flux_boundary_weights: ConvertibleToArray,
    flux_boundary_phi: ConvertibleToArray,
    spatial_dim: int,
    p: int,
    n_vol: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fg_host = _host_float64_array(flux_volume_grad_weights, "flux_volume_grad_weights")
    fbc_host = _host_float64_array(flux_boundary_coords, "flux_boundary_coords")
    fbn_host = _host_float64_array(flux_boundary_normals, "flux_boundary_normals")
    fbw_host = _host_float64_array(flux_boundary_weights, "flux_boundary_weights")
    fbp_host = _host_float64_array(flux_boundary_phi, "flux_boundary_phi")

    if fg_host.ndim != 3 or fg_host.shape[0] != n_vol or fg_host.shape[2] != p:
        raise ValueError(
            f"flux_volume_grad_weights must have shape ({n_vol}, D_x, {p}); "
            f"got {fg_host.shape}."
        )
    if fbc_host.ndim != 2 or fbc_host.shape[1] != spatial_dim:
        raise ValueError(
            f"flux_boundary_coords must have shape (N_fb, {spatial_dim}); "
            f"got {fbc_host.shape}."
        )
    n_fb = fbc_host.shape[0]
    if fbn_host.ndim != 2 or fbn_host.shape[0] != n_fb:
        raise ValueError(
            f"flux_boundary_normals must have shape ({n_fb}, D_x); got {fbn_host.shape}."
        )
    if fbw_host.shape != (n_fb,):
        raise ValueError(
            f"flux_boundary_weights must have shape ({n_fb},); got {fbw_host.shape}."
        )
    if fbp_host.shape != (n_fb, p):
        raise ValueError(
            f"flux_boundary_phi must have shape ({n_fb}, {p}); got {fbp_host.shape}."
        )
    return fg_host, fbc_host, fbn_host, fbw_host, fbp_host


def _prepare_flux_arrays(
    *,
    green_identity: AbstractGreenIdentity | None,
    flux_volume_grad_weights: ConvertibleToArray | None,
    flux_boundary_coords: ConvertibleToArray | None,
    flux_boundary_normals: ConvertibleToArray | None,
    flux_boundary_weights: ConvertibleToArray | None,
    flux_boundary_phi: ConvertibleToArray | None,
    t_mat: Array,
    lift: AbstractAffineTraceLift,
    p: int,
    n_vol: int,
) -> tuple[Array | None, Array | None, Array | None, Array | None, Array | None]:
    flux_inputs = (
        flux_volume_grad_weights,
        flux_boundary_coords,
        flux_boundary_normals,
        flux_boundary_weights,
        flux_boundary_phi,
    )
    if all(item is None for item in flux_inputs):
        return None, None, None, None, None
    if (
        green_identity is None
        or flux_volume_grad_weights is None
        or flux_boundary_coords is None
        or flux_boundary_normals is None
        or flux_boundary_weights is None
        or flux_boundary_phi is None
    ):
        raise ValueError(
            "Conservative flux preparation requires green_identity and all flux arrays."
        )
    fg_host, fbc_host, fbn_host, fbw_host, fbp_host = _validate_flux_host_arrays(
        flux_volume_grad_weights=flux_volume_grad_weights,
        flux_boundary_coords=flux_boundary_coords,
        flux_boundary_normals=flux_boundary_normals,
        flux_boundary_weights=flux_boundary_weights,
        flux_boundary_phi=flux_boundary_phi,
        spatial_dim=lift.spatial_dim,
        p=p,
        n_vol=n_vol,
    )
    fg_jnp = jnp.asarray(fg_host, dtype=jnp.float64)
    fbc_jnp = jnp.asarray(fbc_host, dtype=jnp.float64)
    fbn_jnp = jnp.asarray(fbn_host, dtype=jnp.float64)
    fbw_jnp = jnp.asarray(fbw_host, dtype=jnp.float64)
    fbp_jnp = jnp.asarray(fbp_host, dtype=jnp.float64)

    fg_red = ein.contract("vdp,np->vdn", fg_jnp, t_mat)
    fbp_red = fbw_jnp[:, None] * (fbp_jnp @ t_mat.T)
    fb_lift = lift.basis(fbc_jnp).astype(jnp.float64)
    return fg_red, fbc_jnp, fbn_jnp, fbp_red, fb_lift


def _eval_point_fn_on_batch(fn: Callable[[Array], Array], coords: Array, /) -> Array:
    """Evaluate a user exact solution ``fn`` on ``coords`` of shape ``(N, D)``."""
    out = jnp.asarray(fn(coords), dtype=jnp.float64)
    if out.shape == (coords.shape[0],):
        return out
    if out.shape == (coords.shape[0], 1):
        return out[:, 0]
    if out.ndim == 0:
        return jnp.broadcast_to(out, (coords.shape[0],))
    # Fallback to pointwise vmap for functions expecting single 1D points (D,).
    vmapped = jax.vmap(lambda pt: jnp.asarray(fn(pt), dtype=jnp.float64))(coords)
    if vmapped.shape == (coords.shape[0], 1):
        return vmapped[:, 0]
    return vmapped.reshape((coords.shape[0],))


def _recover_gated_interior(
    u_exact: Array,
    l0_vals: Array,
    lift_basis_vals: Array,
    z_ref: Array,
    gate_vals: Array,
    /,
) -> Array:
    lift_part = lift_basis_vals @ z_ref if z_ref.shape[0] > 0 else jnp.zeros_like(u_exact)
    remainder = u_exact - l0_vals - lift_part
    nonzero = jnp.abs(gate_vals) > jnp.asarray(0.0, dtype=jnp.float64)
    safe_gate = jnp.where(nonzero, gate_vals, jnp.ones_like(gate_vals))
    return jnp.where(nonzero, remainder / safe_gate, jnp.zeros_like(remainder))


# ---------------------------------------------------------------------------
# Offline Preparation Entrypoints
# ---------------------------------------------------------------------------


@checked
def prepare_global_relation(
    plan: GlobalRelationPlan,
    /,
    *,
    stage_mass_shift: float = 0.0,
) -> PreparedGlobalRelation:
    """Assemble and certify a ``PreparedGlobalRelation`` from a ``GlobalRelationPlan``."""
    _verify_gate_preservation(
        plan.lift,
        plan.green_identity,
        plan.partition,
        plan.boundary_quadrature,
        plan.initial_quadrature,
    )
    b_mat, b_prime, patch_cache = _assemble_patch_operators(plan)

    if isinstance(plan.volume_quadrature, PreparedInterpolatoryMoments):
        vol_coords: Array | None = plan.volume_quadrature.coordinates().astype(
            jnp.float64
        )
        vol_test_weights: Array | None = None
        interp_moments: PreparedInterpolatoryMoments | None = plan.volume_quadrature
        vol_weights_raw: Array | None = None
    else:
        vol_coords = plan.volume_quadrature.coords
        vol_weights_raw = plan.volume_quadrature.weights
        phi_vol = _evaluate_basis_batch(plan.test_basis, vol_coords)
        vol_test_weights = (vol_weights_raw[:, None] * phi_vol).T
        interp_moments = None

    j_end: Array | None = None
    end_coords: Array | None = None
    end_test_weights: Array | None = None
    init_coords: Array | None = None
    init_test_weights: Array | None = None

    if isinstance(plan.green_identity, EvolutionGreenIdentity):
        d_space = plan.green_identity.spatial_dim
        if plan.terminal_quadrature is not None:
            end_coords = _stamp_time_coords(
                plan.terminal_quadrature.coords, d_space, plan.green_identity.t_end
            )
            phi_end = _evaluate_basis_batch(plan.test_basis, end_coords)
            end_test_weights = (plan.terminal_quadrature.weights[:, None] * phi_end).T
            j_end = end_test_weights @ plan.lift.basis(end_coords).astype(jnp.float64)
        if plan.initial_quadrature is not None:
            init_coords = _stamp_time_coords(
                plan.initial_quadrature.coords, d_space, plan.green_identity.t_start
            )
            phi_init = _evaluate_basis_batch(plan.test_basis, init_coords)
            init_test_weights = (plan.initial_quadrature.weights[:, None] * phi_init).T

    flux_vol_grad: Array | None = None
    fb_coords: Array | None = None
    fb_normals: Array | None = None
    fb_weights: Array | None = None
    fb_phi: Array | None = None
    if _has_conservative_flux(plan.green_identity):
        if vol_weights_raw is None or vol_coords is None:
            raise ValueError(
                "Conservative nonlinear flux IBP requires VolumeQuadrature (not "
                "PreparedInterpolatoryMoments)."
            )
        flux_vol_grad, fb_coords, fb_normals, fb_weights, fb_phi = (
            _build_conservative_flux_weights(plan, vol_coords, vol_weights_raw)
        )

    rhs_eval = _build_plan_rhs_evaluator(
        plan, patch_cache, end_coords, end_test_weights, init_coords, init_test_weights
    )
    return PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        B_prime=b_prime,
        volume_coords=vol_coords,
        volume_test_weights=vol_test_weights,
        interpolatory_moments=interp_moments,
        lift=plan.lift,
        rhs_evaluator=rhs_eval,
        J_end=j_end,
        rule=plan.rule,
        is_linear=plan.is_linear,
        annihilator_rcond=plan.annihilator_rcond,
        max_unknowns=plan.max_unknowns,
        max_tests=plan.max_tests,
        plan_id=plan.plan_id,
        end_coords=end_coords,
        end_test_weights=end_test_weights,
        green_identity=plan.green_identity if flux_vol_grad is not None else None,
        flux_volume_grad_weights=flux_vol_grad,
        flux_boundary_coords=fb_coords,
        flux_boundary_normals=fb_normals,
        flux_boundary_weights=fb_weights,
        flux_boundary_phi=fb_phi,
        stage_mass_shift=stage_mass_shift,
    )


def _shift_spatial_identity(
    spatial_identity: AbstractGreenIdentity,
    stage_shift: float,
    /,
) -> tuple[AbstractGreenIdentity, float | complex]:
    """Return a copy of ``spatial_identity`` shifted by ``+stage_shift``."""
    if isinstance(spatial_identity, EllipticGreenIdentity):
        total = spatial_identity.shift + stage_shift
        return (
            EllipticGreenIdentity(
                spatial_identity.spatial_dim,
                diffusion=spatial_identity.diffusion,
                shift=total,
            ),
            total,
        )
    if isinstance(spatial_identity, BiharmonicGreenIdentity):
        total = spatial_identity.shift + stage_shift
        return BiharmonicGreenIdentity(spatial_identity.spatial_dim, shift=total), total
    if isinstance(spatial_identity, OrderR1DGreenIdentity):
        total = spatial_identity.shift + stage_shift
        flux_id = (
            f"stage-{spatial_identity.identity_id[:16]}"
            if spatial_identity.conservative_flux is not None
            else None
        )
        return (
            OrderR1DGreenIdentity(
                spatial_identity.coefficients,
                shift=total,
                conservative_flux=spatial_identity.conservative_flux,
                flux_id=flux_id,
            ),
            total,
        )
    raise TypeError(
        f"prepare_stage_global_relation requires a concrete spatial Green identity; "
        f"got {type(spatial_identity).__name__}."
    )


@checked
def prepare_stage_global_relation(
    spatial_identity: AbstractGreenIdentity,
    partition: BoundaryPartition,
    test_basis_factory: Callable[[float | complex], AbstractTrefftzBasis],
    lift: AbstractAffineTraceLift,
    volume_quadrature: VolumeQuadrature | PreparedInterpolatoryMoments,
    boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    *,
    dt: float,
    theta_shift: float = 1.0,
    rule: CompletionRule = "root",
    is_linear: bool = False,
    annihilator_rcond: float = 1e-12,
    max_unknowns: int = 1024,
    max_tests: int = 4096,
    flux_boundary_quadrature: BoundaryPatchQuadrature | None = None,
) -> PreparedGlobalRelation:
    """Prepare the shifted elliptic Global Relation for an implicit time-stepping stage.

    Constructs ``(L_x + theta_shift/dt) u^l + [N[u^l] + (1 - theta_shift)/dt u^l - F_l] = 0``
    for ``theta_shift in [0.0, 1.0]`` (covering Backward Euler, Crank--Nicolson,
    BDF2, and DIRK stages with effective step ``dt``).
    """
    if isinstance(spatial_identity, EvolutionGreenIdentity):
        raise ValueError(
            "prepare_stage_global_relation expects a spatial AbstractGreenIdentity, "
            "not EvolutionGreenIdentity."
        )
    dt_val = positive_finite_float(dt, "dt")
    theta_val = finite_real_scalar(theta_shift, "theta_shift")
    if not 0.0 <= theta_val <= 1.0:
        raise ValueError("theta_shift must lie in [0.0, 1.0].")

    shifted_identity, total_shift = _shift_spatial_identity(
        spatial_identity, theta_val / dt_val
    )
    test_basis = test_basis_factory(total_shift)
    if not isinstance(test_basis, AbstractTrefftzBasis):
        raise TypeError(
            f"test_basis_factory must return an AbstractTrefftzBasis; "
            f"got {type(test_basis).__name__}."
        )
    plan = GlobalRelationPlan(
        green_identity=shifted_identity,
        partition=partition,
        test_basis=test_basis,
        lift=lift,
        volume_quadrature=volume_quadrature,
        boundary_quadrature=boundary_quadrature,
        rule=rule,
        is_linear=is_linear,
        annihilator_rcond=annihilator_rcond,
        max_unknowns=max_unknowns,
        max_tests=max_tests,
        flux_boundary_quadrature=flux_boundary_quadrature,
    )
    return prepare_global_relation(plan, stage_mass_shift=(1.0 - theta_val) / dt_val)


# ---------------------------------------------------------------------------
# Differentiable Completion Kernel
# ---------------------------------------------------------------------------


def _eval_nonlinear_term(
    nonlinear_term: NonlinearTerm | None,
    u_vol: Array,
    coords: Array,
    boundary_data: Mapping[str, Any],
    /,
) -> Array:
    if nonlinear_term is None:
        return jnp.zeros_like(u_vol)
    arity = _positional_arity(nonlinear_term)
    if arity == 1:
        raw = nonlinear_term(u_vol)
    elif arity is None or arity == 2:
        raw = nonlinear_term(u_vol, coords)
    else:
        raw = nonlinear_term(u_vol, coords, boundary_data)
    out = jnp.asarray(raw, dtype=jnp.float64)
    if out.ndim == 0:
        return jnp.broadcast_to(out, u_vol.shape)
    if out.shape == (u_vol.shape[0], 1):
        return out[:, 0]
    if out.shape != u_vol.shape:
        raise ValueError(
            f"nonlinear_term returned shape {out.shape}; expected {u_vol.shape}."
        )
    return out


def _eval_conservative_flux_moment(
    prepared: PreparedGlobalRelation,
    u_vol: Array,
    l0_fb: Array | None,
    z: Array,
    /,
) -> Array | None:
    if (
        not prepared.has_conservative_flux
        or prepared.green_identity is None
        or prepared.flux_boundary_weights_phi_reduced is None
        or prepared.flux_boundary_normals is None
        or prepared.flux_volume_grad_weights_reduced is None
        or prepared.flux_boundary_lift_basis is None
        or l0_fb is None
    ):
        return None
    u_fb = (
        l0_fb + prepared.flux_boundary_lift_basis @ z
        if prepared.num_unknowns > 0
        else l0_fb
    )
    ibp = prepared.green_identity.nonlinear_flux_ibp(
        u_boundary=u_fb,
        phi_boundary=prepared.flux_boundary_weights_phi_reduced,
        boundary_normals=prepared.flux_boundary_normals,
        u_volume=u_vol,
        phi_grad_volume=prepared.flux_volume_grad_weights_reduced,
    )
    if ibp is None:
        return None
    return (
        jnp.sum(ibp.boundary_integrand, axis=0) + jnp.sum(ibp.volume_integrand, axis=0)
    ).astype(jnp.float64)


def _build_residual_operators(
    prepared: PreparedGlobalRelation,
    v_at_volume: Array,
    nonlinear_term: NonlinearTerm | None,
    boundary_data: Mapping[str, Any],
    v_at_end: Array | None,
    /,
) -> tuple[Array, Callable[[Array], Array], Callable[[Array], Array]]:
    """Build ``(b_eff, moment_fn, residual_fn)`` with lift/gate/particular pre-evaluated."""
    b_full = jnp.asarray(prepared.rhs_evaluator(boundary_data), dtype=jnp.float64)
    if b_full.shape != (prepared.num_tests,):
        raise ValueError(
            f"rhs_evaluator returned shape {b_full.shape}; expected ({prepared.num_tests},)."
        )
    b_eff = prepared.T @ b_full
    if v_at_end is not None:
        if prepared.reduced_end_weights is None or prepared.gate_at_end is None:
            raise ValueError(
                "v_at_end was provided for a PreparedGlobalRelation without terminal weights."
            )
        end_term = prepared.reduced_end_weights @ (prepared.gate_at_end * v_at_end)
        b_eff = b_eff - end_term

    l0_vol = prepared.lift.particular(prepared.volume_coords, boundary_data).astype(
        jnp.float64
    )
    u_base_vol = l0_vol + prepared.gate_at_volume * v_at_volume
    mass_shift = prepared.stage_mass_shift
    stage_base_moment = (
        jnp.asarray(mass_shift, dtype=jnp.float64)
        * prepared.reduced_volume_moments(u_base_vol)
        if mass_shift != 0.0
        else None
    )
    l0_fb = (
        prepared.lift.particular(prepared.flux_boundary_coords, boundary_data).astype(
            jnp.float64
        )
        if prepared.has_conservative_flux and prepared.flux_boundary_coords is not None
        else None
    )

    def _moment_fn(z: Array, /) -> Array:
        u_vol = (
            u_base_vol + prepared.lift_basis_at_volume @ z
            if prepared.num_unknowns > 0
            else u_base_vol
        )
        q_vol = _eval_nonlinear_term(
            nonlinear_term, u_vol, prepared.volume_coords, boundary_data
        )
        m_val = prepared.reduced_volume_moments(q_vol)
        if stage_base_moment is not None:
            m_val = m_val + stage_base_moment
        flux_contrib = _eval_conservative_flux_moment(prepared, u_vol, l0_fb, z)
        if flux_contrib is not None:
            m_val = m_val + flux_contrib
        return m_val

    def _residual_fn(z: Array, /) -> Array:
        m_val = _moment_fn(z)
        if prepared.num_unknowns == 0:
            return m_val - b_eff
        return prepared.K_star @ z + m_val - b_eff

    return b_eff, _moment_fn, _residual_fn


def _make_optimality_fn(
    prepared: PreparedGlobalRelation,
    b_eff: Array,
    moment_fn: Callable[[Array], Array],
    residual_fn: Callable[[Array], Array],
    /,
) -> Callable[[Array], Array]:
    match prepared.rule:
        case "root":
            return residual_fn
        case "least-squares":

            def _ls_opt(z: Array, /) -> Array:
                r_val = residual_fn(z)
                j_r = jax.jacfwd(residual_fn)(z)
                return ein.contract("nm,n->m", j_r, r_val)

            return _ls_opt
        case "projected":

            def _proj_opt(z: Array, /) -> Array:
                return z - prepared.apply_k_star_pinv(b_eff - moment_fn(z))

            return _proj_opt
        case _:
            assert_never(prepared.rule)


# Rationale for lean inner nonlinear loops:
# Global Relation completion solves small-m (typically m <= 64) dense inner
# boundary systems inside outer jit(vmap(...)) training loops and attaches an
# exact factored J_C* IFT rule via custom_root. Using a DifferentiationPolicy("none")
# jax.lax.while_loop with phydrax.linalg DenseLU/DenseQR avoids nested traced
# nonlinear-solver scaffolding overhead (benchmarked at ~11x faster under
# outer jit(vmap)) while preserving full linear-solve status propagation.


def _primal_init_flags(
    z0: Array, norm0: Array, tol_r: Array, /
) -> tuple[Array, Array, Array]:
    init_fin = jnp.all(jnp.isfinite(z0)) & jnp.isfinite(norm0)
    init_conv = init_fin & (norm0 <= tol_r)
    init_stag = ~init_fin
    init_reason = jnp.where(
        init_stag,
        jnp.asarray(_PRIMAL_NONFINITE, dtype=jnp.int32),
        jnp.where(
            init_conv,
            jnp.asarray(_PRIMAL_OK, dtype=jnp.int32),
            jnp.asarray(_PRIMAL_MAX_ITERATIONS, dtype=jnp.int32),
        ),
    )
    return init_conv, init_stag, init_reason


def _primal_step_reason(conv: Array, lin_ok: Array, ls_ok: Array, /) -> Array:
    return jnp.where(
        conv,
        jnp.asarray(_PRIMAL_OK, dtype=jnp.int32),
        jnp.where(
            ~lin_ok,
            jnp.asarray(_PRIMAL_LINEAR_FAILED, dtype=jnp.int32),
            jnp.where(
                ~ls_ok,
                jnp.asarray(_PRIMAL_LINE_SEARCH_FAILED, dtype=jnp.int32),
                jnp.asarray(_PRIMAL_MAX_ITERATIONS, dtype=jnp.int32),
            ),
        ),
    )


def _damped_newton_solve(
    opt_fn: Callable[[Array], Array],
    z0: Array,
    *,
    max_iterations: int,
    residual_tolerance: float,
    step_tolerance: float,
    armijo_c1: float,
    max_line_search_steps: int,
) -> tuple[Array, Array, Array, Array]:
    """Damped Newton solver on square ``opt_fn(z) = 0`` via ``jax.lax.while_loop``."""
    tol_r = jnp.asarray(residual_tolerance, dtype=jnp.float64)
    tol_s = jnp.asarray(step_tolerance, dtype=jnp.float64)
    c1 = jnp.asarray(armijo_c1, dtype=jnp.float64)
    half = jnp.asarray(0.5, dtype=jnp.float64)
    two = jnp.asarray(2.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    success_code = jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
    lu_policy = LinearSolvePolicy(
        DenseLU(), differentiation=DifferentiationPolicy("none")
    )
    init_conv, init_stag, init_reason = _primal_init_flags(
        z0, jnp.linalg.norm(opt_fn(z0)), tol_r
    )
    max_iter_arr = jnp.asarray(max_iterations, dtype=jnp.int32)
    max_ls_arr = jnp.asarray(max_line_search_steps, dtype=jnp.int32)

    def _cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, iters, conv, stag, _ = carry
        return (iters < max_iter_arr) & (~conv) & (~stag)

    def _body(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        z, iters, _, _, _ = carry
        c_val = opt_fn(z)
        phi_0 = half * jnp.dot(c_val, c_val)
        jac = jax.jacfwd(opt_fn)(z)
        lin_res = solve_linear(
            LinearSystem(DenseLinearOperator(jac)), -c_val, policy=lu_policy
        )
        dz = lin_res.value
        lin_ok = (
            (lin_res.status == success_code)
            & jnp.all(jnp.isfinite(dz))
            & jnp.isfinite(phi_0)
        )
        safe_dz = jnp.where(lin_ok, dz, jnp.zeros_like(z))

        def _ls_cond(ls_carry: tuple[Array, Array, Array]) -> Array:
            ls_i, _, accepted = ls_carry
            return lin_ok & (ls_i < max_ls_arr) & (~accepted)

        def _ls_body(ls_carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            ls_i, alpha, _ = ls_carry
            c_try = opt_fn(z + alpha * safe_dz)
            phi_try = half * jnp.dot(c_try, c_try)
            ok = jnp.isfinite(phi_try) & (phi_try <= (one - two * c1 * alpha) * phi_0)
            next_alpha = jnp.where(ok, alpha, half * alpha)
            return ls_i + jnp.asarray(1, dtype=jnp.int32), next_alpha, ok

        _, alpha_star, ls_ok = jax.lax.while_loop(
            _ls_cond,
            _ls_body,
            (jnp.asarray(0, dtype=jnp.int32), one, jnp.asarray(False, dtype=jnp.bool_)),
        )
        step_ok = lin_ok & ls_ok
        step = alpha_star * safe_dz
        z_next = jnp.where(step_ok, z + step, z)
        c_next_norm = jnp.linalg.norm(opt_fn(z_next))
        step_norm = jnp.linalg.norm(step)
        conv = step_ok & jnp.isfinite(c_next_norm) & (c_next_norm <= tol_r)
        stag = (~step_ok) | ((~conv) & (step_norm <= tol_s))
        reason = _primal_step_reason(conv, lin_ok, ls_ok)
        return z_next, iters + jnp.asarray(1, dtype=jnp.int32), conv, stag, reason

    z_final, iters_final, conv_final, _, reason_final = jax.lax.while_loop(
        _cond,
        _body,
        (z0, jnp.asarray(0, dtype=jnp.int32), init_conv, init_stag, init_reason),
    )
    return z_final, iters_final, conv_final, reason_final


def _qr_gauss_newton_and_polish(
    residual_fn: Callable[[Array], Array],
    opt_fn: Callable[[Array], Array],
    z0: Array,
    cfg: GlobalRelationSolverConfig,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Reduced-QR Gauss--Newton followed by exact Hessian Newton polish on ``J_r^T r = 0``."""
    tol_r = jnp.asarray(cfg.residual_tolerance, dtype=jnp.float64)
    tol_s = jnp.asarray(cfg.step_tolerance, dtype=jnp.float64)
    c1 = jnp.asarray(cfg.armijo_c1, dtype=jnp.float64)
    half = jnp.asarray(0.5, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    success_code = jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
    qr_policy = LinearSolvePolicy(
        DenseQR(), differentiation=DifferentiationPolicy("none")
    )
    init_conv, init_stag, init_reason = _primal_init_flags(
        z0, jnp.linalg.norm(opt_fn(z0)), tol_r
    )
    max_iter_arr = jnp.asarray(cfg.max_iterations, dtype=jnp.int32)
    max_ls_arr = jnp.asarray(cfg.max_line_search_steps, dtype=jnp.int32)

    def _cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, iters, conv, stag, _ = carry
        return (iters < max_iter_arr) & (~conv) & (~stag)

    def _body(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        z, iters, _, _, _ = carry
        r_val = residual_fn(z)
        j_r = jax.jacfwd(residual_fn)(z)
        grad_phi = ein.contract("nm,n->m", j_r, r_val)
        phi_0 = half * jnp.dot(r_val, r_val)
        qr_res = solve_linear(
            LeastSquaresProblem(DenseLinearOperator(j_r)), -r_val, policy=qr_policy
        )
        dz = qr_res.value
        slope = jnp.dot(grad_phi, dz)
        lin_ok = (
            (qr_res.status == success_code)
            & jnp.all(jnp.isfinite(dz))
            & jnp.isfinite(slope)
            & (slope < zero)
        )
        safe_dz = jnp.where(lin_ok, dz, jnp.zeros_like(z))

        def _ls_cond(ls_carry: tuple[Array, Array, Array]) -> Array:
            ls_i, _, accepted = ls_carry
            return lin_ok & (ls_i < max_ls_arr) & (~accepted)

        def _ls_body(ls_carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            ls_i, alpha, _ = ls_carry
            r_try = residual_fn(z + alpha * safe_dz)
            phi_try = half * jnp.dot(r_try, r_try)
            ok = jnp.isfinite(phi_try) & (phi_try <= phi_0 + c1 * alpha * slope)
            next_alpha = jnp.where(ok, alpha, half * alpha)
            return ls_i + jnp.asarray(1, dtype=jnp.int32), next_alpha, ok

        _, alpha_star, ls_ok = jax.lax.while_loop(
            _ls_cond,
            _ls_body,
            (jnp.asarray(0, dtype=jnp.int32), one, jnp.asarray(False, dtype=jnp.bool_)),
        )
        step_ok = lin_ok & ls_ok
        step = alpha_star * safe_dz
        z_next = jnp.where(step_ok, z + step, z)
        grad_norm = jnp.linalg.norm(opt_fn(z_next))
        step_norm = jnp.linalg.norm(step)
        conv = step_ok & jnp.isfinite(grad_norm) & (grad_norm <= tol_r)
        # Small step without stationarity indicates nonzero-residual GN stall;
        # exit GN loop cleanly as stagnated so Newton polish takes over.
        stag = (~step_ok) | ((~conv) & (step_norm <= tol_s))
        reason = _primal_step_reason(conv, lin_ok, ls_ok)
        return z_next, iters + jnp.asarray(1, dtype=jnp.int32), conv, stag, reason

    z_gn, iters_gn, _, _, reason_gn = jax.lax.while_loop(
        _cond,
        _body,
        (z0, jnp.asarray(0, dtype=jnp.int32), init_conv, init_stag, init_reason),
    )

    if cfg.gauss_newton_polish_steps > 0:
        z_pol, iters_pol, conv_pol, reason_pol = _damped_newton_solve(
            opt_fn,
            z_gn,
            max_iterations=cfg.gauss_newton_polish_steps,
            residual_tolerance=cfg.residual_tolerance,
            step_tolerance=cfg.step_tolerance,
            armijo_c1=cfg.armijo_c1,
            max_line_search_steps=cfg.max_line_search_steps,
        )
        return z_pol, iters_gn + iters_pol, conv_pol, reason_pol

    final_stat = jnp.linalg.norm(opt_fn(z_gn))
    final_conv = (
        jnp.all(jnp.isfinite(z_gn)) & jnp.isfinite(final_stat) & (final_stat <= tol_r)
    )
    final_reason = jnp.where(
        final_conv, jnp.asarray(_PRIMAL_OK, dtype=jnp.int32), reason_gn
    )
    return z_gn, iters_gn, final_conv, final_reason


@jax.custom_jvp
def _gate_tangent(z: Array, valid: Array) -> Array:
    """Identity on primal ``z``; scale tangents by ``NaN`` when ``~valid``.

    Implemented via ``@jax.custom_jvp`` (rather than ``@jax.custom_vjp``) so
    forward-mode AD (``jvp``, ``jacfwd``) and arbitrary-order AD (``hessian``,
    HVP, ``jacfwd(jacfwd)``) remain supported. Because JAX derives reverse-mode
    ``grad`` by linearly transposing ``scale * dz`` and IEEE-754 evaluates
    ``NaN * 0.0 == NaN``, any uncertified (``~valid``) lane in a batch poisons
    shared parameter gradients under whole-batch reverse-mode AD even when that
    lane carries a zero cotangent; callers differentiating a subset of lanes
    must verify ``all_certified`` or solve certified cases separately.
    """
    del valid
    return z


@_gate_tangent.defjvp
def _gate_tangent_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    z, valid = primals
    dz, _ = tangents
    scale = jnp.where(
        jax.lax.stop_gradient(valid),
        jnp.asarray(1.0, dtype=dz.dtype),
        jnp.asarray(jnp.nan, dtype=dz.dtype),
    )
    return z, scale * dz


def _checked_solve_value(res: LinearSolveResult, rhs: Array, /) -> Array:
    """Return solved value when status is ``SUCCESS`` and finite, else ``NaN``."""
    success_code = jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
    ok = (res.status == success_code) & jnp.all(jnp.isfinite(res.value))
    return jnp.where(ok, res.value, jnp.full_like(rhs, jnp.nan))


def _build_factored_tangent_solve(
    rule: CompletionRule,
    m: int,
    pd_tolerance: float,
    require_pd: bool,
    /,
) -> Callable[[Callable[[Array], Array], Array], Array]:
    """Return a ``custom_root`` tangent solver reusing factored ``J_C*`` (LU/Cholesky)."""

    def _tangent_solve(
        linearized: Callable[[Array], Array],
        right_hand_side: Array,
    ) -> Array:
        zeros = jnp.zeros((m,), dtype=jnp.float64)
        j_c = jax.jacfwd(linearized)(zeros)
        j_c_stopped = jax.lax.stop_gradient(j_c)

        if rule == "least-squares":
            jc_fin = jnp.all(jnp.isfinite(j_c_stopped))
            safe_jc = jnp.where(jc_fin, j_c_stopped, jnp.eye(m, dtype=jnp.float64))
            spec = HermitianSpectrum(safe_jc, tolerance=max(pd_tolerance, 1e-10))
            is_pd = (
                jc_fin
                & spec.valid
                & (spec.minimum_eigenvalue > jnp.asarray(pd_tolerance, dtype=jnp.float64))
            )
            safe_sym = jnp.where(is_pd, spec.matrix, jnp.eye(m, dtype=jnp.float64))
            chol_op = DenseLinearOperator(
                safe_sym,
                properties=OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={"positive_definite": "verified"},
                ),
            )
            chol_fac = factorize(
                chol_op,
                FactorizationPolicy(
                    "cholesky", differentiation=DifferentiationPolicy("rhs-only")
                ),
            )
            lu_fac = (
                None
                if require_pd
                else factorize(
                    DenseLinearOperator(spec.matrix),
                    FactorizationPolicy(
                        "lu", differentiation=DifferentiationPolicy("rhs-only")
                    ),
                )
            )

            def _solve_ls(_: Callable[[Array], Array], rhs: Array) -> Array:
                chol_val = _checked_solve_value(chol_fac.solve(rhs), rhs)
                if lu_fac is None:
                    return jnp.where(is_pd, chol_val, jnp.full_like(rhs, jnp.nan))
                lu_val = _checked_solve_value(lu_fac.solve(rhs), rhs)
                return jnp.where(is_pd, chol_val, lu_val)

            def _tsolve_ls(_: Callable[[Array], Array], rhs: Array) -> Array:
                chol_val = _checked_solve_value(chol_fac.solve_transpose(rhs), rhs)
                if lu_fac is None:
                    return jnp.where(is_pd, chol_val, jnp.full_like(rhs, jnp.nan))
                lu_val = _checked_solve_value(lu_fac.solve_transpose(rhs), rhs)
                return jnp.where(is_pd, chol_val, lu_val)

            return jax.lax.custom_linear_solve(
                lambda v: j_c @ v,
                right_hand_side,
                solve=_solve_ls,
                transpose_solve=_tsolve_ls,
                symmetric=True,
            )

        lu_fac = factorize(
            DenseLinearOperator(j_c_stopped),
            FactorizationPolicy("lu", differentiation=DifferentiationPolicy("rhs-only")),
        )

        def _solve_lu(_: Callable[[Array], Array], rhs: Array) -> Array:
            return _checked_solve_value(lu_fac.solve(rhs), rhs)

        def _tsolve_lu(_: Callable[[Array], Array], rhs: Array) -> Array:
            return _checked_solve_value(lu_fac.solve_transpose(rhs), rhs)

        return jax.lax.custom_linear_solve(
            lambda v: j_c @ v,
            right_hand_side,
            solve=_solve_lu,
            transpose_solve=_tsolve_lu,
        )

    return _tangent_solve


def _classify_status(
    *,
    finite: Array,
    converged: Array,
    pd_certified: Array,
    singular: Array,
    require_pd: bool,
) -> tuple[Array, RealizationStatus, SensitivityStatus]:
    """Compute tracer-safe status codes and concrete eager enums without host sync when traced."""
    pd_gate = pd_certified if require_pd else jnp.ones_like(pd_certified)
    sens_code = jnp.where(
        ~finite,
        jnp.asarray(int(SensitivityStatus.NONFINITE), dtype=jnp.int32),
        jnp.where(
            singular,
            jnp.asarray(int(SensitivityStatus.SINGULAR), dtype=jnp.int32),
            jnp.where(
                ~converged,
                jnp.asarray(int(SensitivityStatus.PRIMAL_FAILED), dtype=jnp.int32),
                jnp.where(
                    ~pd_gate,
                    jnp.asarray(int(SensitivityStatus.SINGULAR), dtype=jnp.int32),
                    jnp.asarray(int(SensitivityStatus.SUCCESS), dtype=jnp.int32),
                ),
            ),
        ),
    )
    if _is_traced(finite, converged, pd_gate, singular, sens_code):
        return sens_code, RealizationStatus.SUCCESS, SensitivityStatus.SUCCESS

    all_fin = bool(jnp.all(finite))
    all_conv = bool(jnp.all(converged))
    all_pd = bool(jnp.all(pd_gate))
    any_sing = bool(jnp.any(singular))
    if not all_fin:
        return sens_code, RealizationStatus.NONFINITE, SensitivityStatus.NONFINITE
    if not all_conv:
        sens = SensitivityStatus.SINGULAR if any_sing else SensitivityStatus.PRIMAL_FAILED
        return sens_code, RealizationStatus.SOLVE_FAILED, sens
    if not all_pd:
        return sens_code, RealizationStatus.VALIDATION_FAILED, SensitivityStatus.SINGULAR
    if any_sing:
        return sens_code, RealizationStatus.SOLVE_FAILED, SensitivityStatus.SINGULAR
    return sens_code, RealizationStatus.SUCCESS, SensitivityStatus.SUCCESS


def _compute_jacobian_diagnostics(
    prepared: PreparedGlobalRelation,
    z_star: Array,
    j_c: Array,
    moment_fn: Callable[[Array], Array],
    cfg: GlobalRelationSolverConfig,
    *,
    is_linear_step: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute stopped-gradient ``(cond, min_eig, contraction_rate, pd_cert, singular)``."""
    m = prepared.num_unknowns
    nan_val = jnp.asarray(jnp.nan, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    true_val = jnp.asarray(True, dtype=jnp.bool_)
    false_val = jnp.asarray(False, dtype=jnp.bool_)
    if m == 0:
        return one, one, zero, true_val, false_val

    jc_s = jax.lax.stop_gradient(j_c)
    jc_fin = jnp.all(jnp.isfinite(jc_s))
    safe_jc = jnp.where(jc_fin, jc_s, jnp.eye(m, dtype=jnp.float64))

    match prepared.rule:
        case "least-squares":
            spec = HermitianSpectrum(safe_jc, tolerance=max(cfg.pd_tolerance, 1e-10))
            min_eig = jnp.where(jc_fin, spec.minimum_eigenvalue, nan_val)
            cond = jnp.where(
                jc_fin, spec.condition_number, jnp.asarray(jnp.inf, dtype=jnp.float64)
            )
            pd_cert = (
                jc_fin
                & spec.valid
                & (
                    spec.minimum_eigenvalue
                    > jnp.asarray(cfg.pd_tolerance, dtype=jnp.float64)
                )
            )
            singular = (
                (~jc_fin)
                | (~spec.valid)
                | (spec.numerical_rank < jnp.asarray(m, dtype=spec.numerical_rank.dtype))
            )
            return cond, min_eig, nan_val, pd_cert, singular
        case "root" | "projected":
            svd_fac = factorize(
                DenseLinearOperator(safe_jc),
                FactorizationPolicy(
                    "svd",
                    rank=RankPolicy(
                        relative_cutoff=prepared.annihilator_rcond,
                        require_full_rank=False,
                    ),
                    differentiation=DifferentiationPolicy("none"),
                ),
            )
            s_vals = svd_fac.singular_values()
            s_max = s_vals[0]
            s_min = s_vals[-1]
            tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
            cond = jnp.where(
                jc_fin & (s_min > tiny),
                s_max / jnp.maximum(s_min, tiny),
                jnp.asarray(jnp.inf, dtype=jnp.float64),
            )
            svd_rank = svd_fac.rank()
            singular = (~jc_fin) | (svd_rank < jnp.asarray(m, dtype=svd_rank.dtype))
            if prepared.rule == "root":
                return cond, nan_val, nan_val, true_val, singular
            if is_linear_step:
                return cond, nan_val, zero, true_val, singular
            # For projected rule, J_C = I + K_*^+ D_z M = I - A -> A = I - J_C.
            a_mat = jnp.eye(m, dtype=jnp.float64) - safe_jc
            a_svd = factorize(
                DenseLinearOperator(a_mat),
                FactorizationPolicy(
                    "svd",
                    rank=RankPolicy(relative_cutoff=0.0, require_full_rank=False),
                    differentiation=DifferentiationPolicy("none"),
                ),
            )
            q_rate = jnp.where(jc_fin, a_svd.singular_values()[0], nan_val)
            del moment_fn, z_star
            return cond, nan_val, q_rate, true_val, singular
        case _:
            assert_never(prepared.rule)


def _solve_linear_fast_path(
    prepared: PreparedGlobalRelation,
    b_eff: Array,
    moment_fn: Callable[[Array], Array],
    residual_fn: Callable[[Array], Array],
    cfg: GlobalRelationSolverConfig,
    /,
) -> GlobalRelationSolution:
    """Direct zero-iteration linear completion reusing cached ``K_star`` factorization."""
    m = prepared.num_unknowns
    if prepared.k_star_factorization is None:
        raise RuntimeError("PreparedGlobalRelation lost its cached K_star factorization.")
    z_zero = jnp.zeros((m,), dtype=jnp.float64)
    m_0 = moment_fn(z_zero)
    rhs = b_eff - m_0
    iters = jnp.asarray(0, dtype=jnp.int32)
    success_code = jnp.asarray(LinearSolveStatus.SUCCESS.value, dtype=jnp.int32)
    full_col_rank = jnp.asarray(prepared.rank_K_star == m, dtype=jnp.bool_)
    tol_r = jnp.asarray(cfg.residual_tolerance, dtype=jnp.float64)

    rhs_finite = jnp.all(jnp.isfinite(rhs))
    zero_rhs_link = jnp.broadcast_to(
        jnp.asarray(0.0, dtype=jnp.float64) * jnp.sum(rhs), (m,)
    )
    match prepared.rule:
        case "root":
            lin_res = prepared.k_star_factorization.solve(rhs)
            solve_ok = (lin_res.status == success_code) & full_col_rank
            z_raw = lin_res.value.astype(jnp.float64)
            z = jnp.where(
                solve_ok | (~rhs_finite),
                z_raw,
                zero_rhs_link,
            )
            j_c = prepared.K_star
            r_val = residual_fn(z)
            r_norm = jnp.linalg.norm(r_val)
            stat_norm = r_norm
            scale = jnp.maximum(jnp.linalg.norm(rhs), jnp.asarray(1.0, dtype=jnp.float64))
            converged = (
                solve_ok & jnp.all(jnp.isfinite(z_raw)) & (r_norm <= tol_r * scale)
            )
        case "least-squares":
            qr_res = prepared.k_star_factorization.solve(rhs)
            solve_ok = (qr_res.status == success_code) & full_col_rank
            z_raw = qr_res.value.astype(jnp.float64)
            z = jnp.where(
                solve_ok | (~rhs_finite),
                z_raw,
                zero_rhs_link,
            )
            j_c = (prepared.K_star.T @ prepared.K_star).astype(jnp.float64)
            r_val = residual_fn(z)
            r_norm = jnp.linalg.norm(r_val)
            stat_norm = jnp.linalg.norm(prepared.K_star.T @ r_val)
            scale = jnp.maximum(
                jnp.linalg.norm(prepared.K_star.T @ rhs),
                jnp.asarray(1.0, dtype=jnp.float64),
            )
            converged = (
                solve_ok & jnp.all(jnp.isfinite(z_raw)) & (stat_norm <= tol_r * scale)
            )
        case "projected":
            z = prepared.apply_k_star_pinv(rhs)
            j_c = jnp.eye(m, dtype=jnp.float64)
            r_val = residual_fn(z)
            r_norm = jnp.linalg.norm(r_val)
            stat_norm = jnp.linalg.norm(
                z - prepared.apply_k_star_pinv(b_eff - moment_fn(z))
            )
            scale = jnp.maximum(jnp.linalg.norm(z), jnp.asarray(1.0, dtype=jnp.float64))
            converged = (
                full_col_rank
                & jnp.all(jnp.isfinite(z))
                & jnp.isfinite(r_norm)
                & jnp.isfinite(stat_norm)
                & (stat_norm <= tol_r * scale)
            )
        case _:
            assert_never(prepared.rule)

    finite = jnp.all(jnp.isfinite(z)) & jnp.isfinite(r_norm) & jnp.isfinite(stat_norm)
    cond, min_eig, q_rate, pd_cert, singular = _compute_jacobian_diagnostics(
        prepared, z, j_c, moment_fn, cfg, is_linear_step=True
    )
    pd_gate = pd_cert if cfg.require_pd_for_least_squares else jnp.ones_like(pd_cert)
    z_out = _gate_tangent(z, finite & converged & pd_gate & (~singular))
    sens_code, status, sens_status = _classify_status(
        finite=finite,
        converged=converged,
        pd_certified=pd_cert,
        singular=singular,
        require_pd=cfg.require_pd_for_least_squares,
    )
    evidence = GlobalRelationEvidence(
        residual_norm=jax.lax.stop_gradient(r_norm),
        stationarity_norm=jax.lax.stop_gradient(stat_norm),
        condition_number=cond,
        min_hessian_eigenvalue=min_eig,
        contraction_rate=q_rate,
        pd_certified=pd_cert,
        converged=converged,
        finite=finite,
        iterations=iters,
        status=status,
        sensitivity_status=sens_status,
        sensitivity_status_code=sens_code,
    )
    return GlobalRelationSolution(z=z_out, defining_jacobian=j_c, evidence=evidence)


def _solve_zero_dof_path(
    prepared: PreparedGlobalRelation,
    residual_fn: Callable[[Array], Array],
    /,
) -> GlobalRelationSolution:
    z = jnp.zeros((0,), dtype=jnp.float64)
    j_c = jnp.zeros((0, 0), dtype=jnp.float64)
    r_val = residual_fn(z)
    r_norm = jnp.linalg.norm(r_val)
    finite = jnp.isfinite(r_norm)
    true_val = jnp.asarray(True, dtype=jnp.bool_)
    false_val = jnp.asarray(False, dtype=jnp.bool_)
    sens_code, status, sens_status = _classify_status(
        finite=finite,
        converged=finite,
        pd_certified=true_val,
        singular=false_val,
        require_pd=False,
    )
    evidence = GlobalRelationEvidence(
        residual_norm=jax.lax.stop_gradient(r_norm),
        stationarity_norm=jnp.asarray(0.0, dtype=jnp.float64),
        condition_number=jnp.asarray(1.0, dtype=jnp.float64),
        min_hessian_eigenvalue=jnp.asarray(1.0, dtype=jnp.float64),
        contraction_rate=jnp.asarray(0.0, dtype=jnp.float64),
        pd_certified=true_val,
        converged=finite,
        finite=finite,
        iterations=jnp.asarray(0, dtype=jnp.int32),
        status=status,
        sensitivity_status=sens_status,
        sensitivity_status_code=sens_code,
    )
    return GlobalRelationSolution(z=z, defining_jacobian=j_c, evidence=evidence)


def _finalize_nonlinear_solution(
    prepared: PreparedGlobalRelation,
    z_star: Array,
    iters: Array,
    primal_conv: Array,
    moment_fn: Callable[[Array], Array],
    residual_fn: Callable[[Array], Array],
    opt_fn: Callable[[Array], Array],
    cfg: GlobalRelationSolverConfig,
    /,
) -> GlobalRelationSolution:
    """Compute defining Jacobian and stopped-gradient evidence at ``z_star``."""
    j_c = jax.jacfwd(opt_fn)(z_star)
    z_s = jax.lax.stop_gradient(z_star)
    r_norm = jax.lax.stop_gradient(jnp.linalg.norm(residual_fn(z_s)))
    stat_norm = jax.lax.stop_gradient(jnp.linalg.norm(opt_fn(z_s)))
    finite = (
        jnp.all(jnp.isfinite(z_s))
        & jnp.isfinite(r_norm)
        & jnp.isfinite(stat_norm)
        & jnp.all(jnp.isfinite(jax.lax.stop_gradient(j_c)))
    )
    tol_r = jnp.asarray(cfg.residual_tolerance, dtype=jnp.float64)
    converged = finite & primal_conv & (stat_norm <= tol_r)
    cond, min_eig, q_rate, pd_cert, singular = _compute_jacobian_diagnostics(
        prepared, z_s, j_c, moment_fn, cfg, is_linear_step=False
    )
    pd_gate = pd_cert if cfg.require_pd_for_least_squares else jnp.ones_like(pd_cert)
    z_out = _gate_tangent(z_star, converged & pd_gate & (~singular))
    sens_code, status, sens_status = _classify_status(
        finite=finite,
        converged=converged,
        pd_certified=pd_cert,
        singular=singular,
        require_pd=cfg.require_pd_for_least_squares,
    )
    evidence = GlobalRelationEvidence(
        residual_norm=r_norm,
        stationarity_norm=stat_norm,
        condition_number=cond,
        min_hessian_eigenvalue=min_eig,
        contraction_rate=q_rate,
        pd_certified=pd_cert,
        converged=converged,
        finite=finite,
        iterations=iters.astype(jnp.int32),
        status=status,
        sensitivity_status=sens_status,
        sensitivity_status_code=sens_code,
    )
    return GlobalRelationSolution(z=z_out, defining_jacobian=j_c, evidence=evidence)


def _use_linear_fast_path(
    prepared: PreparedGlobalRelation, cfg: GlobalRelationSolverConfig, /
) -> bool:
    match cfg.linear_fast_path:
        case "auto":
            return prepared.is_linear
        case "always":
            return True
        case "never":
            return False
        case _:
            assert_never(cfg.linear_fast_path)


def _solve_single_core(
    prepared: PreparedGlobalRelation,
    v_at_volume: Array,
    nonlinear_term: NonlinearTerm | None,
    boundary_data: Mapping[str, Any],
    z_init: Array | None,
    cfg: GlobalRelationSolverConfig,
    v_at_end: Array | None,
) -> GlobalRelationSolution:
    b_eff, moment_fn, residual_fn = _build_residual_operators(
        prepared, v_at_volume, nonlinear_term, boundary_data, v_at_end
    )
    if prepared.num_unknowns == 0:
        return _solve_zero_dof_path(prepared, residual_fn)
    if _use_linear_fast_path(prepared, cfg):
        return _solve_linear_fast_path(prepared, b_eff, moment_fn, residual_fn, cfg)

    m = prepared.num_unknowns
    z0 = (
        jnp.zeros((m,), dtype=jnp.float64)
        if z_init is None
        else jnp.asarray(z_init, dtype=jnp.float64)
    )
    opt_fn = _make_optimality_fn(prepared, b_eff, moment_fn, residual_fn)
    tangent_solve = _build_factored_tangent_solve(
        prepared.rule, m, cfg.pd_tolerance, cfg.require_pd_for_least_squares
    )

    def _primal_solve(
        f_opt: Callable[[Array], Array], guess: Array
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        match prepared.rule:
            case "root" | "projected":
                z_s, iters, conv, reason = _damped_newton_solve(
                    f_opt,
                    guess,
                    max_iterations=cfg.max_iterations,
                    residual_tolerance=cfg.residual_tolerance,
                    step_tolerance=cfg.step_tolerance,
                    armijo_c1=cfg.armijo_c1,
                    max_line_search_steps=cfg.max_line_search_steps,
                )
            case "least-squares":
                z_s, iters, conv, reason = _qr_gauss_newton_and_polish(
                    residual_fn, f_opt, guess, cfg
                )
            case _:
                assert_never(prepared.rule)
        return z_s, (
            iters.astype(jnp.float64),
            conv.astype(jnp.float64),
            reason.astype(jnp.float64),
        )

    z_star, (iters_f, conv_f, _reason_f) = custom_root(
        opt_fn,
        z0,
        _primal_solve,
        tangent_solve,
        has_aux=True,
    )
    iters = jnp.rint(iters_f).astype(jnp.int32)
    primal_conv = conv_f > jnp.asarray(0.5, dtype=jnp.float64)
    return _finalize_nonlinear_solution(
        prepared, z_star, iters, primal_conv, moment_fn, residual_fn, opt_fn, cfg
    )


@checked
def solve_global_relation(
    prepared: PreparedGlobalRelation,
    v_at_volume: ArrayLike,
    nonlinear_term: NonlinearTerm | None,
    boundary_data: Mapping[str, Any],
    *,
    z_init: ArrayLike | None = None,
    config: GlobalRelationSolverConfig | None = None,
    v_at_end: ArrayLike | None = None,
) -> GlobalRelationSolution:
    """Solve the prepared Global Relation for ``z*`` with exact implicit differentiation."""
    if not isinstance(boundary_data, Mapping):
        raise TypeError("boundary_data must be a mapping.")
    cfg = GlobalRelationSolverConfig() if config is None else config
    v_vol = jnp.asarray(v_at_volume, dtype=jnp.float64)
    n_v = prepared.volume_coords.shape[0]
    if v_vol.shape != (n_v,):
        raise ValueError(f"v_at_volume must have shape ({n_v},); got {v_vol.shape}.")
    z0_arr: Array | None = None
    if z_init is not None:
        z0_arr = jnp.asarray(z_init, dtype=jnp.float64)
        if z0_arr.shape != (prepared.num_unknowns,):
            raise ValueError(
                f"z_init must have shape ({prepared.num_unknowns},); got {z0_arr.shape}."
            )
    v_end_arr: Array | None = None
    if v_at_end is not None:
        if prepared.end_coords is None:
            raise ValueError(
                "v_at_end was supplied, but prepared has no terminal quadrature."
            )
        v_end_arr = jnp.asarray(v_at_end, dtype=jnp.float64)
        n_e = prepared.end_coords.shape[0]
        if v_end_arr.shape != (n_e,):
            raise ValueError(f"v_at_end must have shape ({n_e},); got {v_end_arr.shape}.")
    return _solve_single_core(
        prepared, v_vol, nonlinear_term, boundary_data, z0_arr, cfg, v_end_arr
    )


# ---------------------------------------------------------------------------
# Batched Completion (Wave 3.1: vmap & pooled)
# ---------------------------------------------------------------------------


def _normalize_batched_boundary_keys(
    batched_boundary_keys: Sequence[str] | None,
    boundary_data: Mapping[str, Any],
    /,
) -> frozenset[str] | None:
    if batched_boundary_keys is None:
        return None
    if isinstance(batched_boundary_keys, (str, bytes)):
        raise TypeError(
            "batched_boundary_keys must be a sequence of string keys or None."
        )
    keys: set[str] = set()
    for raw in batched_boundary_keys:
        if not isinstance(raw, str):
            raise TypeError(
                f"batched_boundary_keys entries must be str; got {type(raw).__name__}."
            )
        keys.add(raw)
    unknown = sorted(keys - set(boundary_data.keys()))
    if unknown:
        raise KeyError(
            f"batched_boundary_keys contains keys not in batched_boundary_data: {unknown!r}."
        )
    return frozenset(keys)


def _partition_batched_boundary_data(
    boundary_data: Mapping[str, Any],
    case_shape: tuple[int, ...],
    num_cases: int,
    batched_keys: frozenset[str] | None = None,
    /,
) -> tuple[Any, Any]:
    """Split ``boundary_data`` into ``(per_case_flat_tree, shared_tree)``.

    When ``batched_keys`` is provided, only entries whose top-level key is in
    ``batched_keys`` are sliced along ``case_shape``; every other key remains
    shared across all cases even if its shape coincides with ``case_shape``.
    """
    lead_ndim = len(case_shape)
    if batched_keys is not None:
        per_case_dict: dict[str, Any] = {}
        shared_dict: dict[str, Any] = {}
        for key, val in boundary_data.items():
            if key in batched_keys:
                array_leaves = [
                    leaf for leaf in jax.tree.leaves(val) if eqx.is_array(leaf)
                ]
                if not array_leaves:
                    raise ValueError(
                        f"Batched boundary key {key!r} must contain at least one array "
                        f"leaf with leading case_shape {case_shape}; got "
                        f"{type(val).__name__}."
                    )
                for leaf in array_leaves:
                    if leaf.ndim < lead_ndim or leaf.shape[:lead_ndim] != case_shape:
                        raise ValueError(
                            f"Batched boundary key {key!r} leaf has shape {leaf.shape}, "
                            f"which does not start with case_shape {case_shape}."
                        )
                p_val, s_val = eqx.partition(val, eqx.is_array)
            else:
                p_val, s_val = eqx.partition(val, lambda _: False)
            per_case_dict[key] = p_val
            shared_dict[key] = s_val
        per_case: Any = per_case_dict
        shared: Any = shared_dict
    else:

        def _is_batched(leaf: Any) -> bool:
            return (
                eqx.is_array(leaf)
                and leaf.ndim >= lead_ndim
                and leaf.shape[:lead_ndim] == case_shape
            )

        per_case, shared = eqx.partition(boundary_data, _is_batched)

    per_case_flat = jax.tree.map(
        lambda x: x.reshape((num_cases, *x.shape[lead_ndim:])),
        per_case,
    )
    return per_case_flat, shared


def _prepare_batch_z_init(
    z_init: ArrayLike | None,
    case_shape: tuple[int, ...],
    num_cases: int,
    m: int,
    /,
) -> Array:
    if z_init is None:
        return jnp.zeros((num_cases, m), dtype=jnp.float64)
    z0 = jnp.asarray(z_init, dtype=jnp.float64)
    if z0.shape == (m,):
        return jnp.broadcast_to(z0[None, :], (num_cases, m))
    if z0.shape == (*case_shape, m):
        return z0.reshape((num_cases, m))
    raise ValueError(
        f"z_init must have shape ({m},) or {(*case_shape, m)}; got {z0.shape}."
    )


def _reshape_batch_evidence(
    ev: GlobalRelationEvidence,
    case_shape: tuple[int, ...],
    require_pd: bool,
    /,
) -> tuple[GlobalRelationEvidence, Array]:
    res = ev.residual_norm.reshape(case_shape)
    stat = ev.stationarity_norm.reshape(case_shape)
    cond = ev.condition_number.reshape(case_shape)
    eig = ev.min_hessian_eigenvalue.reshape(case_shape)
    contr = ev.contraction_rate.reshape(case_shape)
    pd_c = ev.pd_certified.reshape(case_shape)
    conv = ev.converged.reshape(case_shape)
    fin = ev.finite.reshape(case_shape)
    iters = ev.iterations.reshape(case_shape)
    code = ev.sensitivity_status_code.reshape(case_shape)
    sing = code == jnp.asarray(SensitivityStatus.SINGULAR.value, dtype=jnp.int32)
    _, status, sens_status = _classify_status(
        finite=fin,
        converged=conv,
        pd_certified=pd_c,
        singular=sing,
        require_pd=require_pd,
    )
    pd_gate = pd_c if require_pd else jnp.ones_like(pd_c)
    nonsingular = ~sing
    all_cert = jnp.all(conv & fin & pd_gate & nonsingular)
    return (
        GlobalRelationEvidence(
            residual_norm=res,
            stationarity_norm=stat,
            condition_number=cond,
            min_hessian_eigenvalue=eig,
            contraction_rate=contr,
            pd_certified=pd_c,
            converged=conv,
            finite=fin,
            iterations=iters,
            status=status,
            sensitivity_status=sens_status,
            sensitivity_status_code=code,
        ),
        all_cert,
    )


def _run_pooled_nonlinear_batch(
    prepared: PreparedGlobalRelation,
    v_vol_flat: Array,
    v_end_flat: Array | None,
    per_case_bd_flat: Any,
    shared_bd: Any,
    z0_flat: Array,
    nonlinear_term: NonlinearTerm | None,
    cfg: GlobalRelationSolverConfig,
    num_cases: int,
    lane_count: int | None,
    /,
) -> tuple[GlobalRelationSolution, RootPoolEvidence]:
    """Execute pooled lane completion via ``pooled_small_root`` + exact per-case IFT.

    Note: ``pooled`` solves the square optimality system ``opt_fn(z) = 0`` directly
    for all completion rules (on ``"least-squares"`` this solves the exact-Hessian
    stationarity system ``J_r^T r = 0`` without a Gauss--Newton warm-up, whereas
    ``"vmap"`` runs reduced-QR Gauss--Newton plus Newton polish), then verifies
    ``pd_certified``, convergence, and singularity per case in ``_finalize_nonlinear_solution``.
    """
    m = prepared.num_unknowns
    lanes = (
        min(num_cases, 32)
        if lane_count is None
        else positive_integer(lane_count, "lane_count")
    )

    def _opt_for_case(z: Array, case_args: tuple[Array, Any, Any]) -> Array:
        v_i, v_e_i, bd_i = case_args
        bd_full = eqx.combine(bd_i, shared_bd)
        b_eff, moment_fn, residual_fn = _build_residual_operators(
            prepared, v_i, nonlinear_term, bd_full, v_e_i
        )
        return _make_optimality_fn(prepared, b_eff, moment_fn, residual_fn)(z)

    def _stop_tree(tree: Any) -> Any:
        return jax.tree.map(
            lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
            tree,
        )

    pooled_args = _stop_tree((v_vol_flat, v_end_flat, per_case_bd_flat))
    min_damp = max(2.0 ** (-cfg.max_line_search_steps), 1e-8)
    pooled = pooled_small_root(
        _opt_for_case,
        jax.lax.stop_gradient(z0_flat),
        pooled_args,
        lane_count=lanes,
        maximum_dimension=max(m, 1),
        maximum_steps=cfg.max_iterations,
        absolute_tolerance=cfg.residual_tolerance,
        relative_tolerance=0.0,
        minimum_damping=min_damp,
    )
    z_pooled = jax.lax.stop_gradient(pooled.result.state).astype(jnp.float64)
    iters_pooled = pooled.result.iterations.astype(jnp.int32)
    conv_pooled = pooled.result.status == jnp.asarray(
        int(NonlinearStatus.SUCCESS), dtype=jnp.int32
    )

    tangent_solve = _build_factored_tangent_solve(
        prepared.rule, m, cfg.pd_tolerance, cfg.require_pd_for_least_squares
    )

    def _attach_ift_one(
        v_i: Array,
        v_e_i: Any,
        bd_i: Any,
        z_p_i: Array,
        it_i: Array,
        cv_i: Array,
    ) -> GlobalRelationSolution:
        bd_full = eqx.combine(bd_i, shared_bd)
        b_eff, moment_fn, residual_fn = _build_residual_operators(
            prepared, v_i, nonlinear_term, bd_full, v_e_i
        )
        opt_fn = _make_optimality_fn(prepared, b_eff, moment_fn, residual_fn)
        z_star = custom_root(
            opt_fn,
            z_p_i,
            lambda _f, guess: guess,
            tangent_solve,
            has_aux=False,
        )
        return _finalize_nonlinear_solution(
            prepared, z_star, it_i, cv_i, moment_fn, residual_fn, opt_fn, cfg
        )

    v_end_axis = None if v_end_flat is None else 0
    vmapped = jax.vmap(_attach_ift_one, in_axes=(0, v_end_axis, 0, 0, 0, 0))(
        v_vol_flat, v_end_flat, per_case_bd_flat, z_pooled, iters_pooled, conv_pooled
    )
    return vmapped, pooled.evidence


def _flatten_batched_v_end(
    prepared: PreparedGlobalRelation,
    batched_v_at_end: ArrayLike | None,
    case_shape: tuple[int, ...],
    num_cases: int,
    /,
) -> Array | None:
    if batched_v_at_end is None:
        return None
    if prepared.end_coords is None:
        raise ValueError(
            "batched_v_at_end supplied for prepared without terminal quadrature."
        )
    n_e = prepared.end_coords.shape[0]
    v_end = jnp.asarray(batched_v_at_end, dtype=jnp.float64)
    if v_end.shape != (*case_shape, n_e):
        raise ValueError(
            f"batched_v_at_end must have shape {(*case_shape, n_e)}; got {v_end.shape}."
        )
    return v_end.reshape((num_cases, n_e))


def _execute_flat_batch(
    prepared: PreparedGlobalRelation,
    exec_mode: BatchExecutionMode,
    v_vol_flat: Array,
    v_end_flat: Array | None,
    per_case_bd: Any,
    shared_bd: Any,
    z0_flat: Array,
    nonlinear_term: NonlinearTerm | None,
    cfg: GlobalRelationSolverConfig,
    num_cases: int,
    lane_count: int | None,
    /,
) -> tuple[GlobalRelationSolution, RootPoolEvidence | None]:
    match exec_mode:
        case "vmap":
            use_pool = False
        case "pooled":
            use_pool = prepared.num_unknowns > 0 and not _use_linear_fast_path(
                prepared, cfg
            )
        case _:
            assert_never(exec_mode)
    if use_pool:
        return _run_pooled_nonlinear_batch(
            prepared,
            v_vol_flat,
            v_end_flat,
            per_case_bd,
            shared_bd,
            z0_flat,
            nonlinear_term,
            cfg,
            num_cases,
            lane_count,
        )
    v_end_axis = None if v_end_flat is None else 0

    def _solve_one(
        v_i: Array, v_e_i: Any, bd_i: Any, z0_i: Array
    ) -> GlobalRelationSolution:
        bd_full = eqx.combine(bd_i, shared_bd)
        return _solve_single_core(
            prepared, v_i, nonlinear_term, bd_full, z0_i, cfg, v_e_i
        )

    flat_sol = jax.vmap(_solve_one, in_axes=(0, v_end_axis, 0, 0))(
        v_vol_flat, v_end_flat, per_case_bd, z0_flat
    )
    return flat_sol, None


@checked
def complete_global_relation_batch(
    prepared: PreparedGlobalRelation,
    batched_v_at_volume: ArrayLike,
    nonlinear_term: NonlinearTerm | None,
    batched_boundary_data: Mapping[str, Any],
    *,
    execution: BatchExecutionMode = "vmap",
    z_init: ArrayLike | None = None,
    config: GlobalRelationSolverConfig | None = None,
    batched_v_at_end: ArrayLike | None = None,
    lane_count: int | None = None,
    batched_boundary_keys: Sequence[str] | None = None,
) -> GlobalRelationBatchSolution:
    """Solve a batch of Global Relations over arbitrary leading ``case_shape``.

    Parameters
    ----------
    batched_boundary_keys:
        Optional explicit sequence of top-level keys in ``batched_boundary_data``
        that vary per batch case. Pass this whenever a shared boundary vector's
        shape coincides with ``case_shape``; when omitted, any array leaf whose
        leading shape equals ``case_shape`` is treated as per-case.
    execution:
        ``"vmap"`` runs per-case Newton (or reduced-QR Gauss--Newton + Newton
        polish on ``"least-squares"``) under ``jax.vmap``. ``"pooled"`` solves
        the square optimality equations ``opt_fn(z) = 0`` across lanes via
        ``pooled_small_root`` (directly solving ``J_r^T r = 0`` on
        ``"least-squares"``) and then attaches per-case factored IFT and
        ``pd_certified`` / singularity certification.
    """
    if not isinstance(batched_boundary_data, Mapping):
        raise TypeError("batched_boundary_data must be a mapping.")
    exec_mode = parse(execution, BatchExecutionMode, "execution")
    cfg = GlobalRelationSolverConfig() if config is None else config
    batched_keys = _normalize_batched_boundary_keys(
        batched_boundary_keys, batched_boundary_data
    )

    v_vol = jnp.asarray(batched_v_at_volume, dtype=jnp.float64)
    n_v = prepared.volume_coords.shape[0]
    if v_vol.ndim < 1 or v_vol.shape[-1] != n_v:
        raise ValueError(
            f"batched_v_at_volume must end in {n_v}; got shape {v_vol.shape}."
        )
    case_shape = v_vol.shape[:-1]
    if not case_shape:
        sol = solve_global_relation(
            prepared,
            v_vol,
            nonlinear_term,
            batched_boundary_data,
            z_init=z_init,
            config=cfg,
            v_at_end=batched_v_at_end,
        )
        pd_gate = (
            sol.evidence.pd_certified
            if cfg.require_pd_for_least_squares
            else jnp.asarray(True, dtype=jnp.bool_)
        )
        nonsingular = sol.evidence.sensitivity_status_code != jnp.asarray(
            SensitivityStatus.SINGULAR.value, dtype=jnp.int32
        )
        return GlobalRelationBatchSolution(
            z=sol.z,
            defining_jacobian=sol.defining_jacobian,
            evidence=sol.evidence,
            all_certified=(
                sol.evidence.converged & sol.evidence.finite & pd_gate & nonsingular
            ),
            execution=exec_mode,
            pool_evidence=None,
        )

    num_cases = math.prod(case_shape)
    if num_cases < 1:
        raise ValueError(f"case_shape {case_shape} must be non-empty.")

    m = prepared.num_unknowns
    v_vol_flat = v_vol.reshape((num_cases, n_v))
    v_end_flat = _flatten_batched_v_end(prepared, batched_v_at_end, case_shape, num_cases)
    z0_flat = _prepare_batch_z_init(z_init, case_shape, num_cases, m)
    per_case_bd, shared_bd = _partition_batched_boundary_data(
        batched_boundary_data, case_shape, num_cases, batched_keys
    )
    flat_sol, pool_ev = _execute_flat_batch(
        prepared,
        exec_mode,
        v_vol_flat,
        v_end_flat,
        per_case_bd,
        shared_bd,
        z0_flat,
        nonlinear_term,
        cfg,
        num_cases,
        lane_count,
    )
    evidence, all_cert = _reshape_batch_evidence(
        flat_sol.evidence, case_shape, cfg.require_pd_for_least_squares
    )
    return GlobalRelationBatchSolution(
        z=flat_sol.z.reshape((*case_shape, m)),
        defining_jacobian=flat_sol.defining_jacobian.reshape((*case_shape, m, m)),
        evidence=evidence,
        all_certified=all_cert,
        execution=exec_mode,
        pool_evidence=pool_ev,
    )


# ---------------------------------------------------------------------------
# Field Realization Integration (GlobalRelationCompletion)
# ---------------------------------------------------------------------------


@final
class _CompletedGlobalRelationEvaluator(StrictModule):
    """Differentiable evaluator for ``u(x) = L_0(d)(x) + l(x) @ z* + beta(x) v(x)``."""

    base_func: Callable[..., Any]
    lift: AbstractAffineTraceLift
    z: Array
    boundary_data: Any
    spatial_dim: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        base_func: Callable[..., Any],
        lift: AbstractAffineTraceLift,
        z: Array,
        boundary_data: Any,
        /,
    ) -> None:
        self.base_func = _ensure_special_kwonly_args(base_func)
        self.lift = lift
        self.z = z
        self.boundary_data = boundary_data
        self.spatial_dim = lift.spatial_dim

    @staticmethod
    def _columnize_spatial_arg(
        x: Array, d_space: int, t_ndim: int, /
    ) -> tuple[tuple[int, ...], Array]:
        if d_space > 1:
            return x.shape[:-1], x
        if x.ndim >= 2 and x.shape[-1] == 1:
            return x.shape[:-1], x
        if x.ndim == 1 and t_ndim == 0 and x.shape[0] == 1:
            return (), x
        return x.shape, x[..., None]

    def _pack_two_coords(self, x_raw: Any, t_raw: Any, /) -> Array:
        x = jnp.asarray(x_raw, dtype=jnp.float64)
        t = jnp.asarray(t_raw, dtype=jnp.float64)
        d_space = self.spatial_dim - 1
        x_lead, x_col = self._columnize_spatial_arg(x, d_space, t.ndim)
        if t.shape == (*x_lead, 1):
            return jnp.concatenate((x_col, t), axis=-1)
        if t.shape == x_lead:
            return jnp.concatenate((x_col, t[..., None]), axis=-1)
        if t.ndim == 0:
            return jnp.concatenate((x_col, jnp.broadcast_to(t, (*x_lead, 1))), axis=-1)
        if x_lead == () and t.shape == (1,):
            return jnp.concatenate((x_col, t), axis=-1)
        has_trailing_one = t.ndim >= 2 and t.shape[-1] == 1
        t_lead = t.shape[:-1] if has_trailing_one else t.shape
        t_pre = t if has_trailing_one else t[..., None]
        common = jnp.broadcast_shapes(x_lead, t_lead)
        return jnp.concatenate(
            (
                jnp.broadcast_to(x_col, (*common, d_space)),
                jnp.broadcast_to(t_pre, (*common, 1)),
            ),
            axis=-1,
        )

    def _pack_coords(self, args: tuple[Any, ...], /) -> Array:
        if len(args) == 1:
            x = jnp.asarray(args[0], dtype=jnp.float64)
            if x.ndim == 0 and self.spatial_dim == 1:
                return x.reshape((1,))
            return x
        if len(args) == 2 and self.spatial_dim >= 2:
            return self._pack_two_coords(args[0], args[1])
        parts = [
            jnp.asarray(arg, dtype=jnp.float64).reshape((-1,))
            if jnp.asarray(arg).ndim <= 1
            else jnp.asarray(arg, dtype=jnp.float64)
            for arg in args
        ]
        return jnp.concatenate(parts, axis=-1)

    def _eval_point(
        self,
        args: tuple[Any, ...],
        key: PRNGKey | None,
        kwargs: Mapping[str, Any],
        /,
    ) -> Array:
        coords = self._pack_coords(args)
        v_raw = jnp.asarray(self.base_func(*args, key=key, **kwargs), dtype=jnp.float64)
        point_shape = coords.shape[:-1]
        squeeze_trailing = v_raw.shape == (*point_shape, 1)
        v_val = v_raw[..., 0] if squeeze_trailing else v_raw
        u_val = self.lift.completed_value(coords, self.z, v_val, self.boundary_data)
        return u_val[..., None] if squeeze_trailing else u_val

    def __call__(
        self,
        *args: Any,
        key: PRNGKey | None = None,
        **kwargs: Any,
    ) -> Array:
        coord_positions = tuple(
            idx for idx, arg in enumerate(args) if isinstance(arg, tuple)
        )
        if not coord_positions:
            return self._eval_point(args, key, kwargs)

        coord_values = tuple(
            jnp.asarray(coord, dtype=jnp.float64).reshape((-1,))
            for idx in coord_positions
            for coord in args[idx]
        )

        def _call_point(*values: Array) -> Array:
            point_args = list(args)
            offset = 0
            for idx in coord_positions:
                count = len(args[idx])
                point_args[idx] = jnp.stack(values[offset : offset + count])
                offset += count
            return self._eval_point(tuple(point_args), key, kwargs)

        mapped: Callable[..., Array] = _call_point
        for pos in reversed(range(len(coord_values))):
            in_axes = tuple(0 if i == pos else None for i in range(len(coord_values)))
            mapped = jax.vmap(mapped, in_axes=in_axes, out_axes=0)
        return mapped(*coord_values)


def _split_dep_coords(
    field: DomainFunction,
    coords: Array,
    /,
) -> tuple[Array, ...]:
    deps = field.deps
    if len(deps) == 1:
        factor = field.domain.factor(deps[0])
        pts = (
            coords[:, 0]
            if isinstance(factor, AbstractScalarDomain) and coords.shape[1] == 1
            else coords
        )
        return (pts,)
    if len(deps) == 2:
        factor0 = field.domain.factor(deps[0])
        x_pts = (
            coords[:, 0]
            if isinstance(factor0, AbstractScalarDomain) and coords.shape[1] == 2
            else coords[:, :-1]
        )
        return (x_pts, coords[:, -1])
    raise ValueError(
        f"GlobalRelationCompletion supports 0, 1, or 2 domain dependencies; got {deps!r}."
    )


def _evaluate_domain_function_on_coords(
    field: DomainFunction,
    coords: Array,
    /,
    *,
    key: PRNGKey | None,
) -> Array:
    """Evaluate a base ``DomainFunction`` at ``coords`` of shape ``(N, D)``."""
    n_pts = coords.shape[0]
    deps = field.deps
    if not deps:
        safe_fn = _ensure_special_kwonly_args(field.func)
        val = jnp.asarray(safe_fn(key=key), dtype=jnp.float64).reshape(())
        return jnp.broadcast_to(val, (n_pts,))

    arg_arrays = _split_dep_coords(field, coords)
    if resolve_batch_evaluator(field.func) is not None:
        batch = field.domain.component().points(dict(zip(deps, arg_arrays, strict=True)))
        raw = jnp.asarray(field(batch, key=key).data, dtype=jnp.float64)
        return raw[:, 0] if raw.shape == (n_pts, 1) else raw.reshape((n_pts,))

    safe_fn = _ensure_special_kwonly_args(field.func)
    if len(arg_arrays) == 1:
        raw = jax.vmap(lambda x: jnp.asarray(safe_fn(x, key=key), dtype=jnp.float64))(
            arg_arrays[0]
        )
    else:
        raw = jax.vmap(
            lambda x, t: jnp.asarray(safe_fn(x, t, key=key), dtype=jnp.float64)
        )(arg_arrays[0], arg_arrays[1])
    return raw[:, 0] if raw.shape == (n_pts, 1) else raw.reshape((n_pts,))


def _source_only_lifecycle_state(
    state: RealizationLifecycleState,
    source_name: str,
    /,
) -> RealizationLifecycleState:
    """View ``state`` restricted to ``source_name`` for clean source refresh."""
    if source_name not in state.values:
        return RealizationLifecycleState(
            phase=RealizationLifecyclePhase.UNINITIALIZED,
            generation=state.generation,
            accepted_step=state.accepted_step,
            parameter_revision=state.parameter_revision,
        )
    return RealizationLifecycleState(
        phase=RealizationLifecyclePhase.READY,
        generation=state.generation,
        accepted_step=state.accepted_step,
        parameter_revision=state.parameter_revision,
        values={source_name: state.values[source_name]},
        source_stamps={source_name: state.source_stamps[source_name]},
        realization_stamp=state.realization_stamp,
    )


@final
class GlobalRelationCompletion(AbstractFieldRealization):
    """Deterministic field realization completing unknown boundary traces via a Global Relation."""

    prepared_relation: PreparedGlobalRelation
    source_field: str = eqx.field(static=True)
    nonlinear_term: NonlinearTerm | None
    boundary_data_source: AbstractRealizationSource
    solver_config: GlobalRelationSolverConfig
    provider_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prepared_relation: PreparedGlobalRelation,
        *,
        source_field: str = "u",
        nonlinear_term: NonlinearTerm | None = None,
        boundary_data_source: AbstractRealizationSource | None = None,
        boundary_data: Mapping[str, Any] | None = None,
        solver_config: GlobalRelationSolverConfig | None = None,
        provider_id: str | None = None,
    ) -> None:
        field_name = canonical_identifier(source_field, "source_field")
        if boundary_data_source is not None and boundary_data is not None:
            raise ValueError(
                "Specify either boundary_data_source or boundary_data, not both."
            )
        if boundary_data_source is not None:
            if boundary_data_source.name == _WARM_START_KEY:
                raise ValueError(
                    f"boundary_data_source.name cannot use reserved key "
                    f"{_WARM_START_KEY!r}."
                )
            source: AbstractRealizationSource = boundary_data_source
        else:
            bd_map = frozendict() if boundary_data is None else frozendict(boundary_data)
            source = FixedRealizationSource("boundary_data", bd_map)

        cfg = GlobalRelationSolverConfig() if solver_config is None else solver_config
        resolved_id = (
            canonical_identifier(provider_id, "provider_id")
            if provider_id is not None
            else f"phydrax.enforcement.global_relation/{prepared_relation.prepared_id[:16]}"
        )
        self.prepared_relation = prepared_relation
        self.source_field = field_name
        self.nonlinear_term = nonlinear_term
        self.boundary_data_source = source
        self.solver_config = cfg
        self.provider_id = resolved_id

    @checked
    def admission(self, condition: Condition, /) -> RealizationAdmission:
        reads = tuple(dict.fromkeys((self.source_field, *condition.fields.sources)))
        return RealizationAdmission(
            reads=reads,
            writes=(self.source_field,),
            establishes=(condition.condition_id,),
        )

    def _failed_lifecycle(
        self,
        current: RealizationLifecycleState,
        status: RealizationStatus,
        message: str,
        context: ConditionEvaluationContext,
        evidence: Any = None,
    ) -> RealizationLifecycleState:
        return RealizationLifecycleState(
            phase=RealizationLifecyclePhase.FAILED,
            generation=current.generation,
            accepted_step=current.accepted_step,
            parameter_revision=current.parameter_revision,
            values=current.values,
            source_stamps=current.source_stamps,
            realization_stamp=current.realization_stamp,
            last_failure=RealizationFailure(
                status,
                message,
                accepted_step=context.accepted_step,
                attempt=context.attempt,
                evidence=evidence,
            ),
        )

    def _committed_state(
        self,
        current: RealizationLifecycleState,
        ready: RealizationLifecycleState,
        z_accepted: Array,
        stamp: ConditionRealizationStamp,
        context: ConditionEvaluationContext,
        /,
    ) -> RealizationLifecycleState:
        next_gen = current.generation + 1
        values = dict(ready.values)
        stamps = dict(ready.source_stamps)
        values[_WARM_START_KEY] = jax.lax.stop_gradient(z_accepted)
        stamps[_WARM_START_KEY] = RealizationSourceStamp(
            _WARM_START_KEY,
            RealizationSourceKind.ADAPTIVE,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            generation=next_gen,
        )
        return RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values=values,
            source_stamps=stamps,
            realization_stamp=stamp,
        )

    def _resolve_warm_start(self, current: RealizationLifecycleState, /) -> Array | None:
        prev_z = current.values.get(_WARM_START_KEY)
        if prev_z is None:
            return None
        prev_arr = jnp.asarray(prev_z, dtype=jnp.float64)
        if prev_arr.shape != (self.prepared_relation.num_unknowns,):
            return None
        prev_stopped = jax.lax.stop_gradient(prev_arr)
        return jnp.where(
            jnp.all(jnp.isfinite(prev_stopped)),
            prev_stopped,
            jnp.zeros_like(prev_stopped),
        )

    def _build_completed_fields(
        self,
        fields: FieldMap,
        base_field: DomainFunction,
        z_value: Array,
        boundary_data: Mapping[str, Any],
        /,
    ) -> dict[str, Any]:
        completed = DomainFunction(
            domain=base_field.domain,
            deps=base_field.deps,
            func=_CompletedGlobalRelationEvaluator(
                base_field.func,
                self.prepared_relation.lift,
                z_value,
                boundary_data,
            ),
            metadata=_drop_model_construction_certificates(base_field.metadata),
        )
        updated = dict(fields)
        updated[self.source_field] = completed
        return updated

    @staticmethod
    def _classify_realization_failure(
        ev: GlobalRelationEvidence,
        pd_ok: Array,
        nonsingular: Array,
        /,
    ) -> tuple[RealizationStatus, str]:
        if not bool(ev.finite):
            return (
                RealizationStatus.NONFINITE,
                "Global Relation completion produced non-finite values.",
            )
        if not bool(ev.converged):
            return (
                RealizationStatus.SOLVE_FAILED,
                "Global Relation completion failed to converge to required tolerance.",
            )
        if not bool(pd_ok):
            return (
                RealizationStatus.VALIDATION_FAILED,
                "Global Relation least-squares Hessian failed positive-definiteness certification.",
            )
        if not bool(nonsingular):
            return (
                RealizationStatus.SOLVE_FAILED,
                "Global Relation defining Jacobian is singular; implicit sensitivity is undefined.",
            )
        return (
            RealizationStatus.SOLVE_FAILED,
            "Global Relation completion failed certification.",
        )

    def _finalize_realization(
        self,
        fields: FieldMap,
        base_field: DomainFunction,
        current: RealizationLifecycleState,
        ready: RealizationLifecycleState,
        boundary_data: Mapping[str, Any],
        solution: GlobalRelationSolution,
        context: ConditionEvaluationContext,
        /,
    ) -> FieldRealizationResult:
        ev = solution.evidence
        pd_ok = (
            ev.pd_certified
            if self.solver_config.require_pd_for_least_squares
            else jnp.asarray(True, dtype=jnp.bool_)
        )
        nonsingular = ev.sensitivity_status_code != jnp.asarray(
            SensitivityStatus.SINGULAR.value, dtype=jnp.int32
        )
        certified = ev.converged & ev.finite & pd_ok & nonsingular
        tol = jnp.asarray(self.solver_config.residual_tolerance, dtype=jnp.float64)
        exact_flag = certified & (ev.residual_norm <= tol)
        traced = _is_traced(
            certified,
            ev.finite,
            ev.converged,
            ev.pd_certified,
            ev.sensitivity_status_code,
            ev.residual_norm,
            ev.iterations,
            solution.z,
        )
        next_gen = current.generation + 1
        stamp = ConditionRealizationStamp(
            context.condition_id,
            f"{self.source_field}:{self.prepared_relation.prepared_id}",
            canonical_fingerprint(
                {
                    "kind": "global-relation-realization",
                    "condition": context.condition_id,
                    "prepared_id": self.prepared_relation.prepared_id,
                    "config_id": self.solver_config.config_id,
                    "accepted_step": context.accepted_step,
                    "parameter_revision": context.parameter_revision,
                    "generation": next_gen,
                }
            ),
            self.provider_id,
            quantifier=context.quantifier,
            exact=False if traced else bool(exact_flag),
        )
        if traced:
            z_out = jnp.where(certified, solution.z, jnp.full_like(solution.z, jnp.nan))
            updated = self._build_completed_fields(
                fields, base_field, z_out, boundary_data
            )
            committed = self._committed_state(current, ready, z_out, stamp, context)
            return FieldRealizationResult.success(
                updated,
                state=committed,
                stamp=stamp,
                evidence=ev,
                unchanged=False,
            )
        if not bool(certified):
            status, msg = self._classify_realization_failure(ev, pd_ok, nonsingular)
            failed = self._failed_lifecycle(current, status, msg, context, ev)
            return FieldRealizationResult.failure(
                status, state=failed, message=msg, evidence=ev
            )
        updated = self._build_completed_fields(
            fields, base_field, solution.z, boundary_data
        )
        committed = self._committed_state(current, ready, solution.z, stamp, context)
        return FieldRealizationResult.success(
            updated,
            state=committed,
            stamp=stamp,
            evidence=ev,
            unchanged=False,
        )

    @checked
    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        if not isinstance(fields, Mapping):
            raise TypeError("fields must be a mapping.")
        if self.source_field not in fields:
            raise KeyError(
                f"GlobalRelationCompletion missing source field {self.source_field!r}."
            )
        base_field = fields[self.source_field]
        if not isinstance(base_field, DomainFunction):
            raise TypeError(
                f"GlobalRelationCompletion field {self.source_field!r} must be a "
                f"DomainFunction; got {type(base_field).__name__}."
            )
        current = RealizationLifecycleState.initial() if state is None else state
        if context.quantifier not in (
            ConditionQuantifier.deterministic,
            ConditionQuantifier.samplewise,
        ):
            msg = (
                "GlobalRelationCompletion cannot certify expectation, almost-sure, "
                "or chance quantifiers from one deterministic evaluation."
            )
            failed = self._failed_lifecycle(
                current, RealizationStatus.UNSUPPORTED, msg, context
            )
            return FieldRealizationResult.failure(
                RealizationStatus.UNSUPPORTED, state=failed, message=msg
            )
        if context.accepted_step < current.accepted_step:
            msg = "GlobalRelationCompletion cannot rewind accepted_step."
            failed = self._failed_lifecycle(
                current, RealizationStatus.REFRESH_FAILED, msg, context
            )
            return FieldRealizationResult.failure(
                RealizationStatus.REFRESH_FAILED, state=failed, message=msg
            )

        z_init = self._resolve_warm_start(current)
        src_state = _source_only_lifecycle_state(current, self.boundary_data_source.name)
        proposal = propose_refresh(
            (self.boundary_data_source,), src_state, context=context
        )
        validation = validate_refresh(proposal)
        ready = commit_refresh(src_state, proposal, validation)
        if not validation.accepted:
            failed = self._failed_lifecycle(
                current,
                validation.status,
                validation.message,
                context,
                validation.evidence,
            )
            return FieldRealizationResult.failure(
                validation.status,
                state=failed,
                message=validation.message,
                evidence=validation.evidence,
            )

        boundary_data = ready.values[self.boundary_data_source.name]
        if not isinstance(boundary_data, Mapping):
            msg = "Resolved boundary_data_source value must be a Mapping."
            failed = self._failed_lifecycle(
                current, RealizationStatus.INVALID_INPUT, msg, context
            )
            return FieldRealizationResult.failure(
                RealizationStatus.INVALID_INPUT, state=failed, message=msg
            )

        v_at_volume = _evaluate_domain_function_on_coords(
            base_field, self.prepared_relation.volume_coords, key=context.prng_key
        )
        v_at_end = (
            _evaluate_domain_function_on_coords(
                base_field, self.prepared_relation.end_coords, key=context.prng_key
            )
            if self.prepared_relation.end_coords is not None
            else None
        )
        solution = solve_global_relation(
            self.prepared_relation,
            v_at_volume,
            self.nonlinear_term,
            boundary_data,
            z_init=z_init,
            config=self.solver_config,
            v_at_end=v_at_end,
        )
        return self._finalize_realization(
            fields, base_field, current, ready, boundary_data, solution, context
        )


__all__ = [
    "AuxDim",
    "BatchExecutionMode",
    "BoundaryPatchQuadrature",
    "BoundaryQuadDim",
    "CompletionRule",
    "GlobalRelationAuditReport",
    "GlobalRelationBatchSolution",
    "GlobalRelationCompletion",
    "GlobalRelationEvidence",
    "GlobalRelationPlan",
    "GlobalRelationSolution",
    "GlobalRelationSolverConfig",
    "LinearFastPathPolicy",
    "PreparedGlobalRelation",
    "ReducedDim",
    "RhsEvaluator",
    "TestDim",
    "UnknownDim",
    "VolumeQuadDim",
    "VolumeQuadrature",
    "complete_global_relation_batch",
    "prepare_global_relation",
    "prepare_stage_global_relation",
    "solve_global_relation",
]
