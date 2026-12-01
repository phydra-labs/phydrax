#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Segregated collocated unstructured finite-volume CFD solvers.

Implements scalar advection-diffusion transport, steady SIMPLE with exact
discrete implicit adjoints via ``phydrax.nonlinear.implicit_root_output``, and
unified transient PISO (``outer_correctors=1``) / PIMPLE
(``outer_correctors>=2``) with BDF1/BDF2 time integration, transient Rhie--Chow
flux correction, rollback on failure, and checkpointed multi-step rollouts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._numerics._checkpointed_scan import checkpointed_scan
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization.finite_volume import (
    assemble_fv_system,
    AssembledFVSystem,
    CollocatedFVBoundarySet,
    ConvectionSchemeKind,
    ddt_flux_correction,
    EvaluatedFVBoundaryData,
    extract_momentum_coupling,
    face_flux_courant_number,
    FaceNormalGradientKind,
    FVBoundaryContext,
    FVConvectionTerm,
    FVDiffusionTerm,
    FVExplicitSourceTerm,
    FVLinearSourceTerm,
    FVTemporalTerm,
    GradientLimiterKind,
    GradientSchemeKind,
    MomentumCouplingData,
    pin_cells,
    pin_reference_cell,
    PreparedFaceCSRAssemblyPlan,
    PreparedUnstructuredCollocatedOperators,
    reconstruct_pressure_face_flux,
    relax_field,
    relax_matrix,
    SlipFVBoundary,
    SymmetryFVBoundary,
    to_component_sparse_operator,
    to_sparse_operator,
    UnstructuredFVTerm,
)
from ..linalg import (
    ArraySpace,
    BiCGStab,
    DenseInversePreconditionerBuilder,
    FailurePolicy,
    FGMRES,
    GMRES,
    JacobiPreconditionerBuilder,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSolveStatus,
    LinearSystem,
    MultigridCyclePolicy,
    OperatorProperties,
    PairwiseAggregationHierarchyBuilder,
    PairwiseAggregationPolicy,
    PreconditioningPolicy,
    prepare,
    PreparedLinearSolve,
    refresh,
    RHSLayout,
    solve as solve_linear,
    solve_many,
    TolerancePolicy,
)
from ..nonlinear import implicit_root_output
from ..sparse import SparseCoordinateOperator
from ..typing import (
    Bool,
    checked,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    Scalar,
    VariadicDim,
)


class _CellDim(Dim):
    """Cell axis of one collocated unstructured finite-volume mesh."""


class _FaceDim(Dim):
    """All-face axis of one collocated unstructured finite-volume mesh."""


class _BoundaryFaceDim(Dim):
    """Boundary-face axis of one collocated unstructured finite-volume mesh."""


class _SpatialDim(Dim, minimum=1):
    """Spatial vector-component axis of one collocated finite-volume field."""


class _FieldTailDims(VariadicDim):
    """Optional trailing component axes of one collocated finite-volume field."""


SegregatedTemporalScheme: TypeAlias = Literal["bdf1", "bdf2"]
SegregatedCheckpointingKind: TypeAlias = Literal["none", "step", "block"]


@final
class UnstructuredSegregatedStatus(IntEnum):
    """Fail-closed status codes for segregated unstructured CFD solvers."""

    SUCCESS = 0
    MAXIMUM_ITERATIONS_REACHED = 1
    MOMENTUM_LINEAR_FAILED = 2
    PRESSURE_LINEAR_FAILED = 3
    NONFINITE = 4
    STEP_REJECTED = 5


type _SimpleCarry = tuple[
    Array,  # velocity (n_cells, d)
    Array,  # pressure (n_cells,)
    Array,  # face_flux (n_faces,)
    Array,  # prescribed_sn_grad (n_boundary,)
    Array,  # status int32 ()
    Array,  # iterations int32 ()
    Array,  # converged bool ()
    Array,  # mom_res ()
    Array,  # pres_res ()
    Array,  # cont_res ()
    Array,  # mom_steps int32 ()
    Array,  # pres_steps int32 ()
]

type _PressureLoopCarry = tuple[
    Array,  # p_curr (n_cells,)
    Array,  # status int32 ()
    Array,  # pres_steps int32 ()
]

type _PisoCarry = tuple[
    Array,  # velocity (n_cells, d)
    Array,  # pressure (n_cells,)
    Array,  # face_flux (n_faces,)
    Array,  # prescribed_sn_grad (n_boundary,)
    Array,  # status int32 ()
    Array,  # pres_steps int32 ()
]

type _OuterPimpleCarry = tuple[
    Array,  # velocity (n_cells, d)
    Array,  # pressure (n_cells,)
    Array,  # face_flux (n_faces,)
    Array,  # prescribed_sn_grad (n_boundary,)
    Array,  # status int32 ()
    Array,  # outer_iterations int32 ()
    Array,  # mom_steps int32 ()
    Array,  # pres_steps int32 ()
]

type _CoupledAdjointParams = tuple[
    Array,
    Array | None,
    Array | None,
    CollocatedFVBoundarySet,
    CollocatedFVBoundarySet,
]

type _IntegrateCarry = tuple[
    UnstructuredSegregatedStepState,
    Array,  # status int32 ()
    Array,  # outer_iterations int32 ()
    Array,  # continuity_residual ()
    Array,  # max_courant ()
    Array,  # mean_courant ()
    Array,  # momentum_linear_steps int32 ()
    Array,  # pressure_linear_steps int32 ()
]

_MULTIGRID_MIN_COARSE_SIZE = 8


@dataclass(frozen=True, slots=True)
class _CoupledSchemeOptions:
    """Validated discretization, relaxation, and gauge options for SIMPLE/PIMPLE."""

    convection_scheme: ConvectionSchemeKind
    bounded_convection: bool
    diffusion_sn_grad: FaceNormalGradientKind
    pressure_sn_grad: FaceNormalGradientKind
    nonorthogonal_limit_coeff: float
    nonorthogonal_correctors: int
    gradient_scheme: GradientSchemeKind
    gradient_limiter: GradientLimiterKind
    velocity_relaxation: float
    pressure_relaxation: float
    reference_cell: int | None
    reference_pressure: float


@dataclass(frozen=True, slots=True)
class _PressureLoopConfig:
    """Static discretization and gauge configuration for pressure correction loops."""

    pressure_sn_grad: FaceNormalGradientKind
    nonorthogonal_limit_coeff: float
    nonorthogonal_correctors: int
    gradient_scheme: GradientSchemeKind
    reference_cell: int | None
    reference_pressure: float


@dataclass(frozen=True, slots=True)
class _PressureLoopInputs:
    """Dynamic per-sweep fields entering the non-orthogonal pressure corrector loop."""

    p_init: Array
    u_ref: Array
    phi_hbya: Array
    r_au_face: Array
    prescribed_sn_grad: Array
    div_phi_hbya: Array


# ---------------------------------------------------------------------------
# Validation, normalization, and geometry/algebra helpers
# ---------------------------------------------------------------------------


def _dtype_eps(dtype: jnp.dtype, /) -> float:
    return float(np.finfo(np.dtype(dtype)).eps)


def _floor_for_dtype(dtype: jnp.dtype, /) -> Array:
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    return eps * eps


def _status_code(status: UnstructuredSegregatedStatus, /) -> Array:
    return jnp.asarray(int(status), dtype=jnp.int32)


def _stop_gradient_tree[T](tree: T, /) -> T:
    return jax.tree.map(
        lambda value: (
            jax.lax.stop_gradient(value) if eqx.is_inexact_array(value) else value
        ),
        tree,
    )


def _validate_bool_flag(value: bool, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def _validate_positive_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float, not bool.")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _validate_unit_interval_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float, not bool.")
    val = float(value)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1].")
    return val


def _validate_relaxation(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float, not bool.")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and lie in (0, 1].")
    return val


def _validate_runtime_relaxation(
    relaxation: ArrayLike | None,
    default: float,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Convert and validate an optional runtime relaxation factor in ``(0, 1]``."""
    alpha_arr = _as_real_floating_allow_nonfinite(
        default if relaxation is None else relaxation,
        "relaxation",
        dtype,
    )
    if alpha_arr.ndim != 0:
        raise ValueError(f"relaxation must be a scalar; got shape {alpha_arr.shape}.")
    if not isinstance(alpha_arr, jax.core.Tracer):
        alpha_host = float(np.asarray(alpha_arr))
        if np.isfinite(alpha_host) and (alpha_host <= 0.0 or alpha_host > 1.0):
            raise ValueError("relaxation must be finite and lie in (0, 1].")
    return alpha_arr


def _validate_runtime_dt(dt: ArrayLike, dtype: jnp.dtype, /) -> Array:
    """Convert and validate a runtime time-step scalar ``dt > 0``."""
    dt_arr = _as_real_floating_allow_nonfinite(dt, "dt", dtype)
    if dt_arr.ndim != 0:
        raise ValueError(f"dt must be a scalar; got shape {dt_arr.shape}.")
    if not isinstance(dt_arr, jax.core.Tracer):
        dt_host = float(np.asarray(dt_arr))
        if np.isfinite(dt_host) and dt_host <= 0.0:
            raise ValueError("dt must be strictly positive.")
    return dt_arr


def _validate_positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1; got {value}.")
    return value


def _validate_nonnegative_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0; got {value}.")
    return value


def _as_real_floating_allow_nonfinite(
    value: ArrayLike,
    name: str,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Convert numeric input to a real floating array, preserving non-finite values."""
    if isinstance(value, (bool, str, bytes, Mapping)):
        raise TypeError(
            f"{name} must be a real numeric scalar or array; got {type(value).__name__}."
        )
    raw = jnp.asarray(value)
    if (
        raw.dtype == jnp.bool_
        or jnp.issubdtype(raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(raw.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must have a real numeric dtype; got {raw.dtype}.")
    return raw.astype(dtype)


def _validate_discretization_alignment(
    operators: PreparedUnstructuredCollocatedOperators,
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    *boundary_sets: CollocatedFVBoundarySet,
) -> None:
    disc_id = operators.discretization.prepared_id
    if assembly_plan.discretization_id != disc_id:
        raise ValueError(
            "assembly_plan belongs to a different discretization than operators."
        )
    for bset in boundary_sets:
        if bset.discretization_id != disc_id:
            raise ValueError(
                "CollocatedFVBoundarySet belongs to a different discretization than "
                "operators."
            )


def _resolve_reference_cell(
    reference_cell: int | None,
    pressure_boundaries: CollocatedFVBoundarySet,
    cell_count: int,
    /,
) -> int | None:
    if reference_cell is None:
        if not pressure_boundaries.has_unconditional_fixed_value and cell_count > 0:
            return 0
        return None
    if isinstance(reference_cell, bool) or not isinstance(reference_cell, int):
        raise TypeError("reference_cell must be an int or None.")
    if reference_cell < 0 or reference_cell >= cell_count:
        raise ValueError(
            f"reference_cell {reference_cell} out of range [0, {cell_count})."
        )
    return reference_cell


def _extract_slip_boundary_mask(
    velocity_boundaries: CollocatedFVBoundarySet,
    /,
) -> Array:
    """Build static boundary-slot mask covering Slip and Symmetry patches."""
    n_boundary = velocity_boundaries.boundary_face_indices.shape[0]
    mask = np.zeros((n_boundary,), dtype=np.bool_)
    for patch, slots in zip(
        velocity_boundaries.patches,
        velocity_boundaries.patch_boundary_slots,
        strict=True,
    ):
        if isinstance(patch, (SlipFVBoundary, SymmetryFVBoundary)):
            mask[np.asarray(slots, dtype=np.int32)] = True
    return jnp.asarray(mask, dtype=jnp.bool_)


def _build_graph_laplacian_template(
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    *,
    spd: bool,
    reference_cell: int | None = None,
) -> SparseCoordinateOperator:
    """Build an M-matrix graph Laplacian template sharing exact CSR topology."""
    dtype = assembly_plan.template_operator.coefficients.dtype
    n_cells = assembly_plan.cell_count
    n_int = assembly_plan.interior_face_count
    deg_host = np.zeros((n_cells,), dtype=np.float64)
    if n_int > 0:
        own_host = np.asarray(assembly_plan.interior_owners, dtype=np.int32)
        nei_host = np.asarray(assembly_plan.interior_neighbors, dtype=np.int32)
        np.add.at(deg_host, own_host, 1.0)
        np.add.at(deg_host, nei_host, 1.0)
    diag_shift = 1.0e-3 if spd else 1.0
    diag_host = deg_host + diag_shift
    if spd and reference_cell is not None and n_cells > 0:
        diag_host[reference_cell] += 1.0
    diag = jnp.asarray(diag_host, dtype=dtype)
    upper = -jnp.ones((n_int,), dtype=dtype)
    lower = -jnp.ones((n_int,), dtype=dtype)
    props = (
        OperatorProperties(self_adjoint=True, positive_definite=True)
        if spd
        else OperatorProperties()
    )
    return assembly_plan.build_sparse_operator(diag, upper, lower, properties=props)


def _default_scalar_linear_policy(dtype: jnp.dtype, /) -> LinearSolvePolicy:
    eps = _dtype_eps(dtype)
    return LinearSolvePolicy(
        BiCGStab(),
        tolerance=TolerancePolicy(
            relative=max(1.0e-8, 100.0 * eps),
            absolute=max(1.0e-10, 10.0 * eps),
            max_steps=200,
        ),
        preconditioning=PreconditioningPolicy(
            JacobiPreconditionerBuilder(), side="right"
        ),
        failure=FailurePolicy("status"),
    )


def _default_momentum_linear_policy(*, absolute: float = 1.0e-7) -> LinearSolvePolicy:
    return LinearSolvePolicy(
        BiCGStab(),
        tolerance=TolerancePolicy(
            relative=0.1,
            absolute=absolute,
            max_steps=100,
            residual_scaling="l1-mean-shifted",
        ),
        preconditioning=PreconditioningPolicy(
            JacobiPreconditionerBuilder(), side="right"
        ),
        failure=FailurePolicy("status"),
    )


def _default_pressure_linear_policy(
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    *,
    relative: float = 0.05,
    absolute: float = 1.0e-7,
) -> LinearSolvePolicy:
    use_mg = (
        assembly_plan.cell_count > _MULTIGRID_MIN_COARSE_SIZE
        and assembly_plan.interior_face_count > 0
    )
    if use_mg:
        preconditioner = PairwiseAggregationHierarchyBuilder(
            PairwiseAggregationPolicy(
                merge_levels=2,
                minimum_coarse_size=_MULTIGRID_MIN_COARSE_SIZE,
            ),
            JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
            DenseInversePreconditionerBuilder(),
            cycle_policy=MultigridCyclePolicy(
                "v", coarse_correction_scaling="rayleigh-jacobi"
            ),
            refresh_mode="reuse-symbolic-sparse-products",
        )
    else:
        preconditioner = DenseInversePreconditionerBuilder()
    return LinearSolvePolicy(
        FGMRES(restart=30),
        tolerance=TolerancePolicy(
            relative=relative,
            absolute=absolute,
            max_steps=100,
            residual_scaling="l1-mean-shifted",
        ),
        preconditioning=PreconditioningPolicy(preconditioner, side="right"),
        failure=FailurePolicy("status"),
    )


def _default_adjoint_linear_policy(n_dof: int, dtype: jnp.dtype, /) -> LinearSolvePolicy:
    eps = _dtype_eps(dtype)
    restart = min(60, max(1, n_dof))
    max_steps = max(400, 2 * n_dof) if n_dof <= 600 else 400
    return LinearSolvePolicy(
        GMRES(
            restart=restart,
            stagnation_iterations=max_steps,
            orthogonalization="cgs2",
        ),
        tolerance=TolerancePolicy(
            relative=max(1.0e-10, 100.0 * eps),
            absolute=max(1.0e-12, 10.0 * eps),
            max_steps=max_steps,
        ),
        failure=FailurePolicy("status"),
    )


def _resolve_simple_tolerances_and_policies(
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    momentum_tolerance: float | None,
    pressure_tolerance: float | None,
    continuity_tolerance: float | None,
    momentum_linear_policy: LinearSolvePolicy | None,
    pressure_linear_policy: LinearSolvePolicy | None,
    /,
) -> tuple[float, float, float, LinearSolvePolicy, LinearSolvePolicy]:
    """Resolve dtype-aware outer convergence tolerances and inner linear policies."""
    dtype = assembly_plan.template_operator.coefficients.dtype
    eps = _dtype_eps(dtype)
    default_outer = max(1.0e-6, 500.0 * eps)
    mom_tol = (
        default_outer
        if momentum_tolerance is None
        else _validate_positive_float(momentum_tolerance, "momentum_tolerance")
    )
    pres_tol = (
        default_outer
        if pressure_tolerance is None
        else _validate_positive_float(pressure_tolerance, "pressure_tolerance")
    )
    cont_tol = (
        default_outer
        if continuity_tolerance is None
        else _validate_positive_float(continuity_tolerance, "continuity_tolerance")
    )
    default_abs = max(10.0 * eps, min(1.0e-7, 0.01 * min(mom_tol, pres_tol, cont_tol)))
    u_policy = (
        _default_momentum_linear_policy(absolute=default_abs)
        if momentum_linear_policy is None
        else momentum_linear_policy
    )
    p_policy = (
        _default_pressure_linear_policy(assembly_plan, absolute=default_abs)
        if pressure_linear_policy is None
        else pressure_linear_policy
    )
    return mom_tol, pres_tol, cont_tol, u_policy, p_policy


def _resolve_pimple_linear_policies(
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    momentum_linear_policy: LinearSolvePolicy | None,
    pressure_linear_policy: LinearSolvePolicy | None,
    final_pressure_linear_policy: LinearSolvePolicy | None,
    /,
) -> tuple[LinearSolvePolicy, LinearSolvePolicy, LinearSolvePolicy]:
    """Resolve dtype-aware default momentum, pressure, and final-pressure policies."""
    dtype = assembly_plan.template_operator.coefficients.dtype
    eps = _dtype_eps(dtype)
    u_abs = max(1.0e-10, 10.0 * eps)
    p_rel = max(1.0e-3, 100.0 * eps)
    p_abs = max(1.0e-10, 10.0 * eps)
    p_final_rel = max(1.0e-8, 100.0 * eps)
    p_final_abs = max(1.0e-12, 10.0 * eps)
    u_policy = (
        _default_momentum_linear_policy(absolute=u_abs)
        if momentum_linear_policy is None
        else momentum_linear_policy
    )
    p_policy = (
        _default_pressure_linear_policy(assembly_plan, relative=p_rel, absolute=p_abs)
        if pressure_linear_policy is None
        else pressure_linear_policy
    )
    p_final_policy = (
        (
            _default_pressure_linear_policy(
                assembly_plan, relative=p_final_rel, absolute=p_final_abs
            )
            if pressure_linear_policy is None
            else pressure_linear_policy
        )
        if final_pressure_linear_policy is None
        else final_pressure_linear_policy
    )
    return u_policy, p_policy, p_final_policy


def _prepare_momentum_solve(
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    policy: LinearSolvePolicy,
    *,
    has_implicit_slip: bool,
    spatial_dim: int,
) -> PreparedLinearSolve:
    template = _build_graph_laplacian_template(assembly_plan, spd=False)
    if has_implicit_slip:
        return prepare(LinearSystem(template), policy)
    return prepare(
        LinearSystem(template),
        policy,
        rhs_layout=RHSLayout((spatial_dim,)),
    )


def _normalize_viscosity_to_face(
    operators: PreparedUnstructuredCollocatedOperators,
    viscosity: Array,
    name: str = "viscosity",
    /,
) -> Array:
    """Broadcast scalar or interpolate cell viscosity to all faces `(n_faces,)`."""
    n_cells = operators.discretization.cell_count
    n_faces = operators.discretization.face_measures.size
    if not isinstance(viscosity, jax.core.Tracer):
        host = np.asarray(viscosity)
        if np.all(np.isfinite(host)) and np.any(host < 0.0):
            raise ValueError(f"{name} must be nonnegative.")
    if viscosity.ndim == 0:
        return jnp.broadcast_to(viscosity, (n_faces,))
    if viscosity.shape == (n_faces,):
        return viscosity
    if viscosity.shape == (n_cells,):
        return operators.interpolate_cell_to_face(viscosity)
    raise ValueError(
        f"{name} must be scalar (), cell-centered {(n_cells,)}, or face-centered "
        f"{(n_faces,)}; got shape {viscosity.shape}."
    )


def _normalize_body_force(
    body_force: Array | None,
    cell_count: int,
    spatial_dim: int,
    /,
) -> Array | None:
    if body_force is None:
        return None
    if body_force.ndim == 0:
        return jnp.broadcast_to(body_force, (cell_count, spatial_dim))
    if body_force.shape == (spatial_dim,):
        return jnp.broadcast_to(body_force[None, :], (cell_count, spatial_dim))
    if body_force.shape == (cell_count, spatial_dim):
        return body_force
    raise ValueError(
        f"body_force must be scalar (), vector {(spatial_dim,)}, or cell field "
        f"{(cell_count, spatial_dim)}; got shape {body_force.shape}."
    )


def _normalize_darcy_drag(
    darcy_drag: Array | None,
    cell_count: int,
    /,
) -> Array | None:
    if darcy_drag is None:
        return None
    if darcy_drag.ndim == 0 or darcy_drag.shape == (cell_count,):
        return darcy_drag
    raise ValueError(
        f"darcy_drag must be scalar () or cell scalar {(cell_count,)}; "
        f"got shape {darcy_drag.shape}."
    )


def _scatter_boundary_values(
    face_count: int,
    boundary_face_indices: Array,
    boundary_values: Array,
    empty_face: Array,
    /,
) -> Array:
    """Scatter boundary-face tensor values into an all-face `(n_faces, *tail)` array."""
    dtype = boundary_values.dtype
    tail = boundary_values.shape[1:]
    out = jnp.zeros((face_count, *tail), dtype=dtype)
    n_boundary = boundary_face_indices.shape[0]
    if n_boundary == 0:
        return out
    active_mask = (~empty_face).reshape((n_boundary, *((1,) * len(tail))))
    cleaned = jnp.where(active_mask, boundary_values, jnp.zeros_like(boundary_values))
    return out.at[boundary_face_indices].set(
        cleaned, indices_are_sorted=True, unique_indices=True
    )


def _all_face_boundary_values(
    plan: PreparedFaceCSRAssemblyPlan,
    boundary_values: Array,
    empty_face: Array,
    /,
) -> Array:
    """Scatter boundary-face tensor values into an all-face `(n_faces, *tail)` array."""
    return _scatter_boundary_values(
        plan.face_count, plan.boundary_face_indices, boundary_values, empty_face
    )


def _integrated_face_divergence(
    operators: PreparedUnstructuredCollocatedOperators,
    face_flux: Array,
    /,
) -> Array:
    """Compute volume-integrated divergence ``sum_{f ni P} sigma_{P,f} phi_f``."""
    dtype = face_flux.dtype
    indices = operators.cell_face_indices
    cell_count, max_deg = indices.shape
    if max_deg == 0:
        return jnp.zeros((cell_count,), dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    sign = jnp.where(operators.cell_face_is_owner, one, -one)
    signed_valid = jnp.where(operators.cell_face_valid, sign, zero)
    return jnp.sum(signed_valid * face_flux[indices], axis=1)


def _apply_fv_matrix(system: AssembledFVSystem, field: Array, /) -> Array:
    """Apply ``A @ field`` via atomic-free cell-centric gather."""
    plan = system.plan
    dtype = system.diag.dtype
    tail = field.shape[1:]
    tail_ones = (1,) * len(tail)
    diag_term = system.diag.reshape((plan.cell_count, *tail_ones)) * field
    if system.diag_component_offset is not None:
        diag_term = diag_term + system.diag_component_offset * field
    if plan.interior_face_count == 0:
        return diag_term
    indices = plan.cell_interior_faces
    cell_count, max_deg = indices.shape
    if max_deg == 0:
        return diag_term
    upper_bc = system.upper.reshape((plan.interior_face_count, *tail_ones))
    lower_bc = system.lower.reshape((plan.interior_face_count, *tail_ones))
    own_contrib = upper_bc * field[plan.interior_neighbors]
    nei_contrib = lower_bc * field[plan.interior_owners]
    is_owner = plan.cell_interior_is_owner.reshape((cell_count, max_deg, *tail_ones))
    valid = plan.cell_interior_valid.reshape((cell_count, max_deg, *tail_ones))
    gathered = jnp.where(is_owner, own_contrib[indices], nei_contrib[indices])
    offdiag = jnp.sum(jnp.where(valid, gathered, jnp.zeros((), dtype=dtype)), axis=1)
    return diag_term + offdiag


def _pressure_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    plan: PreparedFaceCSRAssemblyPlan,
    pressure: Array,
    pressure_bdata: EvaluatedFVBoundaryData,
    /,
) -> Array:
    all_p_bvals = _all_face_boundary_values(
        plan, pressure_bdata.value.astype(pressure.dtype), pressure_bdata.empty_face
    )
    return operators.gauss_green_gradient(pressure, boundary_values=all_p_bvals)


def _momentum_residual(
    system: AssembledFVSystem,
    velocity: Array,
    momentum_rhs: Array,
    pressure_force: Array,
    /,
) -> Array:
    dtype = velocity.dtype
    au = _apply_fv_matrix(system, velocity)
    num = jnp.linalg.norm(au - momentum_rhs)
    force_ref = jnp.maximum(jnp.linalg.norm(system.rhs), jnp.linalg.norm(pressure_force))
    ref = jnp.maximum(
        jnp.maximum(jnp.linalg.norm(momentum_rhs), jnp.linalg.norm(au)), force_ref
    )
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    has_ref = ref > eps
    return jnp.where(has_ref, num / jnp.where(has_ref, ref, one), num)


def _pressure_change_residual(p_corr: Array, p_prev: Array, /) -> Array:
    dtype = p_corr.dtype
    num = jnp.linalg.norm(p_corr - p_prev)
    ref = jnp.maximum(jnp.linalg.norm(p_corr), jnp.linalg.norm(p_prev))
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    has_ref = ref > eps
    return jnp.where(has_ref, num / jnp.where(has_ref, ref, one), num)


def _continuity_residual(
    operators: PreparedUnstructuredCollocatedOperators,
    face_flux: Array,
    reference_flux: Array | None = None,
    /,
) -> Array:
    dtype = face_flux.dtype
    div_int = _integrated_face_divergence(operators, face_flux)
    num = jnp.linalg.norm(div_int)
    scale = jnp.linalg.norm(face_flux)
    if reference_flux is not None:
        scale = jnp.maximum(scale, jnp.linalg.norm(reference_flux))
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    has_scale = scale > eps
    return jnp.where(has_scale, num / jnp.where(has_scale, scale, one), num)


def _reduce_linear_result(
    result: LinearSolveResult,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Extract ``(value, scalar_status, total_steps, max_residual)``."""
    value = result.value
    if not isinstance(value, Array):
        raise TypeError("Expected an Array result from sparse collocated linear solve.")
    statuses = jnp.asarray(result.status, dtype=jnp.int32)
    steps = jnp.asarray(result.diagnostics.iterations, dtype=jnp.int32)
    res_norm = jnp.asarray(result.diagnostics.residual_norm)
    if statuses.ndim == 0:
        return value, statuses, steps, res_norm
    success = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    failed = statuses != success
    first_fail = jnp.argmax(failed)
    scalar_status = jnp.where(jnp.any(failed), statuses[first_fail], success)
    return value, scalar_status, jnp.sum(steps, dtype=jnp.int32), jnp.max(res_norm)


def _solve_momentum_linear(
    system: AssembledFVSystem,
    rhs: Array,
    initial_guess: Array,
    prepared: PreparedLinearSolve,
    *,
    has_implicit_slip: bool,
) -> tuple[Array, Array, Array, Array]:
    """Solve vector momentum equations via batched or component-wise linear solve."""
    if not has_implicit_slip:
        op = to_sparse_operator(system, properties=OperatorProperties())
        refreshed = refresh(prepared, LinearSystem(op))
        result = solve_many(refreshed, rhs, initial_guess=initial_guess)
        return _reduce_linear_result(result)
    n_comp = rhs.shape[1]
    success = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    cols: list[Array] = []
    agg_status = success
    total_steps = jnp.asarray(0, dtype=jnp.int32)
    max_res = jnp.asarray(0.0, dtype=rhs.dtype)
    for comp in range(n_comp):
        op_c = to_component_sparse_operator(system, comp, properties=OperatorProperties())
        refreshed_c = refresh(prepared, LinearSystem(op_c))
        res_c = solve_linear(
            refreshed_c, rhs[:, comp], initial_guess=initial_guess[:, comp]
        )
        val_c, st_c, it_c, rn_c = _reduce_linear_result(res_c)
        cols.append(val_c)
        agg_status = jnp.where(agg_status == success, st_c, agg_status)
        total_steps = total_steps + it_c
        max_res = jnp.maximum(max_res, rn_c)
    return jnp.stack(cols, axis=1), agg_status, total_steps, max_res


def _solve_pressure_linear(
    system: AssembledFVSystem,
    initial_guess: Array,
    prepared: PreparedLinearSolve,
    /,
) -> tuple[Array, Array, Array]:
    op = to_sparse_operator(
        system,
        properties=OperatorProperties(self_adjoint=True, positive_definite=True),
    )
    refreshed = refresh(prepared, LinearSystem(op))
    result = solve_linear(refreshed, system.rhs, initial_guess=initial_guess)
    val, st, steps, _ = _reduce_linear_result(result)
    return val, st, steps


def _constrain_h_by_a_boundary(
    h_by_a: Array,
    u_bdata: EvaluatedFVBoundaryData,
    plan: PreparedFaceCSRAssemblyPlan,
    unit_normals: Array,
    slip_patch_mask: Array,
    fixed_flux_pressure_mask: Array,
    /,
) -> Array:
    """Build all-face boundary values for ``HbyA`` respecting velocity/pressure BCs."""
    dtype = h_by_a.dtype
    n_boundary = plan.boundary_face_count
    spatial_dim = h_by_a.shape[1]
    if n_boundary == 0:
        return jnp.zeros((plan.face_count, spatial_dim), dtype=dtype)
    bnd_idx = plan.boundary_face_indices
    n_b = unit_normals.astype(dtype)[bnd_idx]
    h_bnd = h_by_a[plan.boundary_owners]
    # Preserve owner HbyA on FixedFluxPressure faces so snGrad(p) absorbs normal forces.
    constrain = ~fixed_flux_pressure_mask
    fixes_u = (constrain & u_bdata.fixes_value)[:, None]
    h_bnd = jnp.where(fixes_u, u_bdata.value.astype(dtype), h_bnd)
    slip_mask = (constrain & (slip_patch_mask | u_bdata.implicit_normal_damping))[:, None]
    h_tangential = h_bnd - jnp.sum(h_bnd * n_b, axis=-1, keepdims=True) * n_b
    h_bnd = jnp.where(slip_mask, h_tangential, h_bnd)
    return _all_face_boundary_values(plan, h_bnd, u_bdata.empty_face)


def _validate_coupled_scheme_options(
    *,
    convection_scheme: ConvectionSchemeKind,
    bounded_convection: bool,
    diffusion_sn_grad: FaceNormalGradientKind,
    pressure_sn_grad: FaceNormalGradientKind,
    nonorthogonal_limit_coeff: float,
    nonorthogonal_correctors: int,
    gradient_scheme: GradientSchemeKind,
    gradient_limiter: GradientLimiterKind,
    velocity_relaxation: float,
    pressure_relaxation: float,
    reference_cell: int | None,
    reference_pressure: float,
    pressure_boundaries: CollocatedFVBoundarySet,
    cell_count: int,
) -> _CoupledSchemeOptions:
    """Validate and canonicalize scheme/relaxation/gauge options shared by SIMPLE/PIMPLE."""
    conv_ = parse(convection_scheme, ConvectionSchemeKind, "convection_scheme")
    bounded_ = _validate_bool_flag(bounded_convection, "bounded_convection")
    diff_sn_ = parse(diffusion_sn_grad, FaceNormalGradientKind, "diffusion_sn_grad")
    pres_sn_ = parse(pressure_sn_grad, FaceNormalGradientKind, "pressure_sn_grad")
    limit_ = _validate_unit_interval_float(
        nonorthogonal_limit_coeff, "nonorthogonal_limit_coeff"
    )
    nonortho_ = _validate_nonnegative_int(
        nonorthogonal_correctors, "nonorthogonal_correctors"
    )
    grad_ = parse(gradient_scheme, GradientSchemeKind, "gradient_scheme")
    limiter_ = parse(gradient_limiter, GradientLimiterKind, "gradient_limiter")
    u_rel_ = _validate_relaxation(velocity_relaxation, "velocity_relaxation")
    p_rel_ = _validate_relaxation(pressure_relaxation, "pressure_relaxation")
    ref_cell_ = _resolve_reference_cell(reference_cell, pressure_boundaries, cell_count)
    if isinstance(reference_pressure, bool):
        raise TypeError("reference_pressure must be a real float, not bool.")
    ref_p_ = float(reference_pressure)
    if not np.isfinite(ref_p_):
        raise ValueError("reference_pressure must be finite.")
    return _CoupledSchemeOptions(
        convection_scheme=conv_,
        bounded_convection=bounded_,
        diffusion_sn_grad=diff_sn_,
        pressure_sn_grad=pres_sn_,
        nonorthogonal_limit_coeff=limit_,
        nonorthogonal_correctors=nonortho_,
        gradient_scheme=grad_,
        gradient_limiter=limiter_,
        velocity_relaxation=u_rel_,
        pressure_relaxation=p_rel_,
        reference_cell=ref_cell_,
        reference_pressure=ref_p_,
    )


def _prepare_coupled_solvers(
    operators: PreparedUnstructuredCollocatedOperators,
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    velocity_boundaries: CollocatedFVBoundarySet,
    reference_cell: int | None,
    u_policy: LinearSolvePolicy,
    p_policy: LinearSolvePolicy,
    p_final_policy: LinearSolvePolicy | None = None,
    /,
) -> tuple[
    bool,
    Array,
    PreparedLinearSolve,
    PreparedLinearSolve,
    PreparedLinearSolve,
]:
    """Pre-prepare momentum, pressure, and optional final-pressure linear solves."""
    implicit_slip = velocity_boundaries.has_implicit_normal_damping
    slip_mask = _extract_slip_boundary_mask(velocity_boundaries)
    prepared_u = _prepare_momentum_solve(
        assembly_plan,
        u_policy,
        has_implicit_slip=implicit_slip,
        spatial_dim=operators.discretization.cell_dimension,
    )
    p_template = _build_graph_laplacian_template(
        assembly_plan, spd=True, reference_cell=reference_cell
    )
    prepared_p = prepare(LinearSystem(p_template), p_policy)
    prepared_p_final = (
        prepared_p
        if p_final_policy is None or p_final_policy is p_policy
        else prepare(LinearSystem(p_template), p_final_policy)
    )
    return implicit_slip, slip_mask, prepared_u, prepared_p, prepared_p_final


def _coupled_plan_fingerprint(
    kind: str,
    operators: PreparedUnstructuredCollocatedOperators,
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    velocity_boundaries: CollocatedFVBoundarySet,
    pressure_boundaries: CollocatedFVBoundarySet,
    scheme_opts: _CoupledSchemeOptions,
    extra: Mapping[str, object],
    /,
) -> str:
    """Compute canonical deterministic plan ID for SIMPLE and PIMPLE plans."""
    payload: dict[str, object] = {
        "kind": kind,
        "operators": operators.prepared_id,
        "assembly_plan": assembly_plan.plan_id,
        "velocity_boundaries": velocity_boundaries.boundary_set_id,
        "pressure_boundaries": pressure_boundaries.boundary_set_id,
        "convection_scheme": scheme_opts.convection_scheme,
        "bounded_convection": scheme_opts.bounded_convection,
        "diffusion_sn_grad": scheme_opts.diffusion_sn_grad,
        "pressure_sn_grad": scheme_opts.pressure_sn_grad,
        "nonorthogonal_limit_coeff": scheme_opts.nonorthogonal_limit_coeff,
        "nonorthogonal_correctors": scheme_opts.nonorthogonal_correctors,
        "gradient_scheme": scheme_opts.gradient_scheme,
        "gradient_limiter": scheme_opts.gradient_limiter,
        "velocity_relaxation": scheme_opts.velocity_relaxation,
        "pressure_relaxation": scheme_opts.pressure_relaxation,
        "reference_cell": scheme_opts.reference_cell,
        "reference_pressure": scheme_opts.reference_pressure,
    }
    payload.update(extra)
    return canonical_fingerprint(payload)


def _compute_h_by_a_face_flux(
    operators: PreparedUnstructuredCollocatedOperators,
    plan: PreparedFaceCSRAssemblyPlan,
    coupling: MomentumCouplingData,
    u_bdata: EvaluatedFVBoundaryData,
    slip_patch_mask: Array,
    fixed_flux_pressure_mask: Array,
    *,
    ddt_corr: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Build boundary-constrained ``phi_HbyA``, ``r_au_f``, ``snGrad(p)``, and divergence."""
    dtype = coupling.h_by_a.dtype
    area_vectors = operators.discretization.area_vectors.astype(dtype)
    h_bnd_all = _constrain_h_by_a_boundary(
        coupling.h_by_a,
        u_bdata,
        plan,
        operators.unit_normals,
        slip_patch_mask,
        fixed_flux_pressure_mask,
    )
    h_face = operators.interpolate_cell_to_face(
        coupling.h_by_a, boundary_values=h_bnd_all
    )
    r_au_ok = jnp.all(jnp.isfinite(coupling.r_au) & (coupling.r_au > 0.0))
    safe_r_au = jnp.where(r_au_ok, coupling.r_au, jnp.ones_like(coupling.r_au))
    r_au_f = operators.interpolate_inverse_momentum_weighted(safe_r_au)
    phi_hbya = jnp.sum(area_vectors * h_face, axis=-1)
    if ddt_corr is not None:
        phi_hbya = phi_hbya + r_au_f * ddt_corr
    if plan.boundary_face_count > 0:
        phi_hbya = phi_hbya.at[plan.boundary_face_indices].set(
            jnp.where(
                u_bdata.empty_face,
                jnp.asarray(0.0, dtype=dtype),
                phi_hbya[plan.boundary_face_indices],
            ),
            indices_are_sorted=True,
            unique_indices=True,
        )
    prescribed_sn_grad = _constrain_pressure_normal_gradient_with_indices(
        operators, plan.boundary_face_indices, u_bdata, phi_hbya, r_au_f
    )
    div_phi_hbya = _integrated_face_divergence(operators, phi_hbya)
    return phi_hbya, r_au_f, r_au_ok, prescribed_sn_grad, div_phi_hbya


def _compute_initial_face_flux(
    operators: PreparedUnstructuredCollocatedOperators,
    velocity: Array,
    velocity_boundaries: CollocatedFVBoundarySet,
    /,
) -> Array:
    dtype = velocity.dtype
    face_count = operators.discretization.face_measures.size
    bnd_idx = velocity_boundaries.boundary_face_indices
    u_bdata = velocity_boundaries.evaluate(velocity, operators)
    all_u_bvals = _scatter_boundary_values(
        face_count, bnd_idx, u_bdata.value.astype(dtype), u_bdata.empty_face
    )
    u_face = operators.interpolate_cell_to_face(velocity, boundary_values=all_u_bvals)
    area_vectors = operators.discretization.area_vectors.astype(dtype)
    phi = jnp.sum(area_vectors * u_face, axis=-1)
    if bnd_idx.shape[0] > 0:
        zero_bnd = jnp.where(
            u_bdata.empty_face,
            jnp.asarray(0.0, dtype=dtype),
            phi[bnd_idx],
        )
        phi = phi.at[bnd_idx].set(zero_bnd, indices_are_sorted=True, unique_indices=True)
    return phi


def _extract_boundary_slice(
    array: Array,
    boundary_indices: Array,
    n_faces: int,
    n_boundary: int,
    name: str,
    /,
) -> Array:
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array; got shape {array.shape}.")
    if array.shape[0] == n_faces:
        return array[boundary_indices]
    if array.shape[0] == n_boundary:
        return array
    raise ValueError(
        f"{name} length {array.shape[0]} must equal n_faces ({n_faces}) "
        f"or n_boundary ({n_boundary})."
    )


def _constrain_pressure_normal_gradient_with_indices(
    operators: PreparedUnstructuredCollocatedOperators,
    boundary_indices: Array,
    velocity_boundary_data: EvaluatedFVBoundaryData,
    h_by_a_flux: Array,
    r_au_face: Array,
    *,
    target_boundary_flux: Array | None = None,
) -> Array:
    """Compute prescribed ``snGrad(p)`` using precomputed sorted boundary face indices."""
    n_faces = operators.discretization.face_measures.size
    n_boundary = boundary_indices.shape[0]
    dtype = h_by_a_flux.dtype
    if n_boundary == 0:
        return jnp.empty((0,), dtype=dtype)
    phi_hbya_b = _extract_boundary_slice(
        h_by_a_flux, boundary_indices, n_faces, n_boundary, "h_by_a_flux"
    ).astype(dtype)
    r_au_b = _extract_boundary_slice(
        r_au_face, boundary_indices, n_faces, n_boundary, "r_au_face"
    ).astype(dtype)
    area_b = operators.discretization.area_vectors.astype(dtype)[boundary_indices]
    area_mag_b = operators.discretization.face_measures.astype(dtype)[boundary_indices]
    if target_boundary_flux is None:
        if velocity_boundary_data.value.shape != area_b.shape:
            raise ValueError(
                "velocity_boundary_data.value must match boundary area vector shape "
                f"{area_b.shape}; got {velocity_boundary_data.value.shape}."
            )
        target_b = jnp.sum(area_b * velocity_boundary_data.value.astype(dtype), axis=-1)
    else:
        target_b = _extract_boundary_slice(
            target_boundary_flux,
            boundary_indices,
            n_faces,
            n_boundary,
            "target_boundary_flux",
        ).astype(dtype)
    denom = r_au_b * area_mag_b
    floor = _floor_for_dtype(dtype)
    active = (~velocity_boundary_data.empty_face) & (jnp.abs(denom) > floor)
    safe_denom = jnp.where(active, denom, jnp.ones_like(denom))
    return jnp.where(
        active,
        (phi_hbya_b - target_b) / safe_denom,
        jnp.zeros_like(denom),
    )


@checked
def constrain_pressure_normal_gradient(
    operators: PreparedUnstructuredCollocatedOperators,
    velocity_boundary_data: EvaluatedFVBoundaryData,
    h_by_a_flux: Array,
    r_au_face: Array,
    *,
    target_boundary_flux: Array | None = None,
) -> Array:
    """Compute per-boundary-face prescribed pressure normal gradient ``snGrad(p)``.

    Returns ``(phi_HbyA_b - phi_target_b) / (r_au_b * |S_b|)`` on active
    boundary faces (with AD-safe denominator guarding and zero on empty faces).
    """
    dtype = h_by_a_flux.dtype
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError(f"h_by_a_flux must have a floating dtype; got {dtype}.")
    if not jnp.issubdtype(r_au_face.dtype, jnp.floating):
        raise TypeError(f"r_au_face must have a floating dtype; got {r_au_face.dtype}.")
    if target_boundary_flux is not None and not jnp.issubdtype(
        target_boundary_flux.dtype, jnp.floating
    ):
        raise TypeError(
            "target_boundary_flux must have a floating dtype; "
            f"got {target_boundary_flux.dtype}."
        )
    n_boundary = velocity_boundary_data.value.shape[0]
    if not isinstance(operators.interior_faces, jax.core.Tracer):
        bnd_host = np.flatnonzero(~np.asarray(operators.interior_faces, dtype=np.bool_))
        if n_boundary != bnd_host.shape[0]:
            raise ValueError(
                f"velocity_boundary_data boundary face count ({n_boundary}) must match "
                f"operators boundary face count ({bnd_host.shape[0]})."
            )
        boundary_indices = jnp.asarray(bnd_host, dtype=jnp.int32)
    else:
        actual_count = jnp.sum(~operators.interior_faces, dtype=jnp.int32)
        boundary_indices = jnp.flatnonzero(~operators.interior_faces, size=n_boundary)
        boundary_indices = eqx.error_if(
            boundary_indices,
            actual_count != jnp.asarray(n_boundary, dtype=jnp.int32),
            "velocity_boundary_data boundary face count must match operators.",
        )
    return _constrain_pressure_normal_gradient_with_indices(
        operators,
        boundary_indices,
        velocity_boundary_data,
        h_by_a_flux,
        r_au_face,
        target_boundary_flux=target_boundary_flux,
    )


def _solve_nonorthogonal_pressure_loop(
    operators: PreparedUnstructuredCollocatedOperators,
    assembly_plan: PreparedFaceCSRAssemblyPlan,
    pressure_boundaries: CollocatedFVBoundarySet,
    prepared_pressure: PreparedLinearSolve,
    config: _PressureLoopConfig,
    inputs: _PressureLoopInputs,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Run ``nonorthogonal_correctors + 1`` pressure solves and reconstruct flux."""
    dtype = inputs.p_init.dtype
    lin_success = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    seg_success = _status_code(UnstructuredSegregatedStatus.SUCCESS)
    seg_p_fail = _status_code(UnstructuredSegregatedStatus.PRESSURE_LINEAR_FAILED)
    seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)

    def one_pass(p_in: Array) -> tuple[AssembledFVSystem, Array, Array, Array]:
        p_ctx = FVBoundaryContext(
            face_flux=inputs.phi_hbya,
            velocity=inputs.u_ref,
            pressure=p_in,
            prescribed_normal_gradient=inputs.prescribed_sn_grad,
        )
        p_sys = assemble_fv_system(
            assembly_plan,
            operators,
            p_in,
            pressure_boundaries,
            (
                FVDiffusionTerm(
                    inputs.r_au_face,
                    sn_grad=config.pressure_sn_grad,
                    limit_coeff=config.nonorthogonal_limit_coeff,
                    gradient_scheme=config.gradient_scheme,
                    keep_face_flux_correction=True,
                ),
                FVExplicitSourceTerm(-inputs.div_phi_hbya, integrated=True),
            ),
            boundary_context=p_ctx,
        )
        if config.reference_cell is not None:
            p_sys = pin_reference_cell(
                p_sys, config.reference_cell, config.reference_pressure
            )
        p_sol, lin_st, steps = _solve_pressure_linear(p_sys, p_in, prepared_pressure)
        finite_p = jnp.all(jnp.isfinite(p_sol))
        pass_status = jnp.where(
            ~finite_p,
            seg_nonfinite,
            jnp.where(lin_st == lin_success, seg_success, seg_p_fail),
        )
        return p_sys, p_sol, pass_status, steps

    def body(_: Array, carry: _PressureLoopCarry) -> _PressureLoopCarry:
        def run_pass(operand: _PressureLoopCarry) -> _PressureLoopCarry:
            p_cur, _, stp = operand
            _, p_next, next_st, it = one_pass(p_cur)
            return jnp.where(next_st == seg_success, p_next, p_cur), next_st, stp + it

        return jax.lax.cond(carry[1] == seg_success, run_pass, lambda x: x, carry)

    init_carry: _PressureLoopCarry = (
        inputs.p_init,
        seg_success,
        jnp.asarray(0, dtype=jnp.int32),
    )
    if config.nonorthogonal_correctors > 0:
        p_mid, status_mid, steps_mid = jax.lax.fori_loop(
            0, config.nonorthogonal_correctors, body, init_carry
        )
    else:
        p_mid, status_mid, steps_mid = init_carry

    def final_pass(
        operand: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        p_cur, _, stp = operand
        p_sys, p_sol, next_st, it = one_pass(p_cur)
        ok = next_st == seg_success
        safe_p = jnp.where(ok, p_sol, p_cur)
        phi_p = reconstruct_pressure_face_flux(p_sys, safe_p, operators)
        phi_new = inputs.phi_hbya - phi_p
        phi_finite = jnp.all(jnp.isfinite(phi_new))
        final_st = jnp.where(ok & (~phi_finite), seg_nonfinite, next_st)
        return safe_p, phi_new, final_st, stp + it

    def skip_final(
        operand: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        p_cur, st_cur, stp = operand
        return p_cur, jnp.zeros((assembly_plan.face_count,), dtype=dtype), st_cur, stp

    return jax.lax.cond(
        status_mid == seg_success,
        final_pass,
        skip_final,
        (p_mid, status_mid, steps_mid),
    )


# ---------------------------------------------------------------------------
# Class 1: Unstructured Scalar (or Component) Advection-Diffusion Transport
# ---------------------------------------------------------------------------


@final
class UnstructuredScalarTransportResult(StrictModule):
    """Immutable outcome and linear diagnostics of one scalar/vector transport solve."""

    __strict_contract__ = True

    value: Float[_CellDim, _FieldTailDims]
    status: Int32[Scalar]
    linear_status: Int32[Scalar]
    linear_steps: Int32[Scalar]
    residual_norm: Float[Scalar]

    @property
    def successful(self) -> Array:
        """Whether the transport solve succeeded with finite output."""
        return self.status == _status_code(UnstructuredSegregatedStatus.SUCCESS)


@final
class UnstructuredScalarTransportPlan(StrictModule, NonTrainableState):
    """Prepared collocated unstructured finite-volume scalar/vector transport plan."""

    __strict_contract__ = True

    operators: PreparedUnstructuredCollocatedOperators
    assembly_plan: PreparedFaceCSRAssemblyPlan
    boundaries: CollocatedFVBoundarySet
    convection_scheme: ConvectionSchemeKind = eqx.field(static=True)
    bounded_convection: bool = eqx.field(static=True)
    diffusion_sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    nonorthogonal_limit_coeff: float = eqx.field(static=True)
    gradient_scheme: GradientSchemeKind = eqx.field(static=True)
    gradient_limiter: GradientLimiterKind = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    linear_policy: LinearSolvePolicy
    prepared_linear: PreparedLinearSolve
    prepared_vector_linear: PreparedLinearSolve
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operators: PreparedUnstructuredCollocatedOperators,
        assembly_plan: PreparedFaceCSRAssemblyPlan,
        boundaries: CollocatedFVBoundarySet,
        *,
        convection_scheme: ConvectionSchemeKind = "linear-upwind",
        bounded_convection: bool = True,
        diffusion_sn_grad: FaceNormalGradientKind = "limited-corrected",
        nonorthogonal_limit_coeff: float = 0.5,
        gradient_scheme: GradientSchemeKind = "gauss-green",
        gradient_limiter: GradientLimiterKind = "barth-jespersen",
        relaxation: float = 1.0,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        _validate_discretization_alignment(operators, assembly_plan, boundaries)
        conv_ = parse(convection_scheme, ConvectionSchemeKind, "convection_scheme")
        bounded_ = _validate_bool_flag(bounded_convection, "bounded_convection")
        sn_grad_ = parse(diffusion_sn_grad, FaceNormalGradientKind, "diffusion_sn_grad")
        limit_ = _validate_unit_interval_float(
            nonorthogonal_limit_coeff, "nonorthogonal_limit_coeff"
        )
        grad_ = parse(gradient_scheme, GradientSchemeKind, "gradient_scheme")
        limiter_ = parse(gradient_limiter, GradientLimiterKind, "gradient_limiter")
        relax_ = _validate_relaxation(relaxation, "relaxation")
        dtype = assembly_plan.template_operator.coefficients.dtype
        policy_ = (
            _default_scalar_linear_policy(dtype)
            if linear_policy is None
            else linear_policy
        )
        template_op = _build_graph_laplacian_template(assembly_plan, spd=False)
        prepared_linear = prepare(LinearSystem(template_op), policy_)
        spatial_dim = operators.discretization.cell_dimension
        prepared_vector = prepare(
            LinearSystem(template_op),
            policy_,
            rhs_layout=RHSLayout((spatial_dim,)),
        )
        self.operators = operators
        self.assembly_plan = assembly_plan
        self.boundaries = boundaries
        self.convection_scheme = conv_
        self.bounded_convection = bounded_
        self.diffusion_sn_grad = sn_grad_
        self.nonorthogonal_limit_coeff = limit_
        self.gradient_scheme = grad_
        self.gradient_limiter = limiter_
        self.relaxation = relax_
        self.linear_policy = policy_
        self.prepared_linear = prepared_linear
        self.prepared_vector_linear = prepared_vector
        self.plan_id = canonical_fingerprint(
            {
                "kind": "unstructured-scalar-transport-plan",
                "operators": operators.prepared_id,
                "assembly_plan": assembly_plan.plan_id,
                "boundaries": boundaries.boundary_set_id,
                "convection_scheme": conv_,
                "bounded_convection": bounded_,
                "diffusion_sn_grad": sn_grad_,
                "nonorthogonal_limit_coeff": limit_,
                "gradient_scheme": grad_,
                "gradient_limiter": limiter_,
                "relaxation": relax_,
                "linear_plan": prepared_linear.plan.plan_id,
            }
        )

    def _solve_assembled(
        self,
        system: AssembledFVSystem,
        initial_guess: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        if system.rhs.ndim == 1:
            op = to_sparse_operator(system, properties=OperatorProperties())
            refreshed = refresh(self.prepared_linear, LinearSystem(op))
            res = solve_linear(refreshed, system.rhs, initial_guess=initial_guess)
            return _reduce_linear_result(res)
        spatial_dim = self.operators.discretization.cell_dimension
        if system.diag_component_offset is None and system.rhs.shape[1] == spatial_dim:
            op = to_sparse_operator(system, properties=OperatorProperties())
            refreshed = refresh(self.prepared_vector_linear, LinearSystem(op))
            res = solve_many(refreshed, system.rhs, initial_guess=initial_guess)
            return _reduce_linear_result(res)
        return _solve_momentum_linear(
            system,
            system.rhs,
            initial_guess,
            self.prepared_linear,
            has_implicit_slip=True,
        )

    def _validate_scalar_inputs(
        self,
        field: ArrayLike,
        face_flux: ArrayLike,
        face_diffusivity: ArrayLike,
        pinned_mask: ArrayLike | None,
        pinned_values: ArrayLike | None,
        relaxation: ArrayLike | None,
        /,
    ) -> tuple[Array, Array, Array, Array, Array | None, Array | None, Array, Array]:
        if (pinned_mask is None) != (pinned_values is None):
            raise ValueError(
                "pinned_mask and pinned_values must be supplied together or both omitted."
            )
        dtype = self.assembly_plan.template_operator.coefficients.dtype
        field_arr = _as_real_floating_allow_nonfinite(field, "field", dtype)
        if (
            field_arr.ndim not in (1, 2)
            or field_arr.shape[0] != self.assembly_plan.cell_count
            or (field_arr.ndim == 2 and field_arr.shape[1] < 1)
        ):
            raise ValueError(
                f"field must be rank-1 or rank-2 with leading cell_count "
                f"{self.assembly_plan.cell_count} and >= 1 component; "
                f"got shape {field_arr.shape}."
            )
        flux_arr = _as_real_floating_allow_nonfinite(face_flux, "face_flux", dtype)
        if flux_arr.shape != (self.assembly_plan.face_count,):
            raise ValueError(
                f"face_flux must have shape {(self.assembly_plan.face_count,)}; "
                f"got {flux_arr.shape}."
            )
        diff_raw = _as_real_floating_allow_nonfinite(
            face_diffusivity, "face_diffusivity", dtype
        )
        diff_face = _normalize_viscosity_to_face(
            self.operators, diff_raw, "face_diffusivity"
        )
        alpha_arr = _validate_runtime_relaxation(relaxation, self.relaxation, dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inputs_finite = (
            jnp.all(jnp.isfinite(field_arr))
            & jnp.all(jnp.isfinite(flux_arr))
            & jnp.all(jnp.isfinite(diff_raw))
            & jnp.all(jnp.isfinite(diff_face))
            & jnp.isfinite(alpha_arr)
        )
        inputs_domain_valid = (
            jnp.all(diff_raw >= zero)
            & jnp.all(diff_face >= zero)
            & (alpha_arr > zero)
            & (alpha_arr <= one)
        )
        pin_mask_arr = (
            None if pinned_mask is None else jnp.asarray(pinned_mask, dtype=jnp.bool_)
        )
        pin_val_arr = (
            None
            if pinned_values is None
            else _as_real_floating_allow_nonfinite(pinned_values, "pinned_values", dtype)
        )
        if pin_val_arr is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(pin_val_arr))
        return (
            field_arr,
            flux_arr,
            diff_face,
            alpha_arr,
            pin_mask_arr,
            pin_val_arr,
            inputs_finite,
            inputs_domain_valid,
        )

    @checked
    def solve(
        self,
        field: ArrayLike,
        face_flux: ArrayLike,
        face_diffusivity: ArrayLike,
        *,
        temporal: FVTemporalTerm | None = None,
        linear_source: FVLinearSourceTerm | None = None,
        explicit_source: FVExplicitSourceTerm | None = None,
        pinned_mask: ArrayLike | None = None,
        pinned_values: ArrayLike | None = None,
        boundary_context: FVBoundaryContext | None = None,
        relaxation: ArrayLike | None = None,
    ) -> UnstructuredScalarTransportResult:
        """Assemble and solve one scalar or vector advection-diffusion equation."""
        (
            field_arr,
            flux_arr,
            diff_face,
            alpha_arr,
            pin_mask_arr,
            pin_val_arr,
            inputs_finite,
            inputs_domain_valid,
        ) = self._validate_scalar_inputs(
            field, face_flux, face_diffusivity, pinned_mask, pinned_values, relaxation
        )
        dtype = field_arr.dtype
        inputs_ok = inputs_finite & inputs_domain_valid

        def run_valid(_operand: None) -> tuple[Array, Array, Array, Array, Array]:
            safe_field = jnp.where(inputs_ok, field_arr, jnp.zeros_like(field_arr))
            safe_flux = jnp.where(inputs_ok, flux_arr, jnp.zeros_like(flux_arr))
            safe_diff = jnp.where(inputs_ok, diff_face, jnp.zeros_like(diff_face))
            safe_alpha = jnp.where(inputs_ok, alpha_arr, jnp.asarray(1.0, dtype=dtype))
            terms: list[UnstructuredFVTerm] = [
                FVConvectionTerm(
                    safe_flux,
                    scheme=self.convection_scheme,
                    bounded=self.bounded_convection,
                    gradient_scheme=self.gradient_scheme,
                    gradient_limiter=self.gradient_limiter,
                ),
                FVDiffusionTerm(
                    safe_diff,
                    sn_grad=self.diffusion_sn_grad,
                    limit_coeff=self.nonorthogonal_limit_coeff,
                    gradient_scheme=self.gradient_scheme,
                ),
            ]
            if temporal is not None:
                terms.append(temporal)
            if linear_source is not None:
                terms.append(linear_source)
            if explicit_source is not None:
                terms.append(explicit_source)
            ctx = (
                FVBoundaryContext(face_flux=safe_flux)
                if boundary_context is None
                else boundary_context
            )
            system = assemble_fv_system(
                self.assembly_plan,
                self.operators,
                safe_field,
                self.boundaries,
                tuple(terms),
                boundary_context=ctx,
            )
            # Under-relax before pinning so pinned cells hold exact Dirichlet values.
            system = relax_matrix(system, safe_field, safe_alpha)
            if pin_mask_arr is not None and pin_val_arr is not None:
                safe_pvals = jnp.where(
                    inputs_ok, pin_val_arr, jnp.zeros_like(pin_val_arr)
                )
                system = pin_cells(system, pin_mask_arr, safe_pvals)
            sol, lin_st, lin_steps, res_norm = self._solve_assembled(system, safe_field)
            out_finite = jnp.all(jnp.isfinite(sol)) & jnp.isfinite(res_norm)
            lin_ok = lin_st == jnp.asarray(
                int(LinearSolveStatus.SUCCESS), dtype=jnp.int32
            )
            status = jnp.where(
                ~out_finite,
                _status_code(UnstructuredSegregatedStatus.NONFINITE),
                jnp.where(
                    lin_ok,
                    _status_code(UnstructuredSegregatedStatus.SUCCESS),
                    _status_code(UnstructuredSegregatedStatus.STEP_REJECTED),
                ),
            )
            val_out = jnp.where(out_finite & lin_ok, sol, field_arr)
            return val_out, status, lin_st, lin_steps, res_norm

        def return_invalid(_operand: None) -> tuple[Array, Array, Array, Array, Array]:
            status = jnp.where(
                ~inputs_finite,
                _status_code(UnstructuredSegregatedStatus.NONFINITE),
                _status_code(UnstructuredSegregatedStatus.STEP_REJECTED),
            )
            lin_status = jnp.where(
                ~inputs_finite,
                jnp.asarray(int(LinearSolveStatus.NONFINITE_INPUT), dtype=jnp.int32),
                jnp.asarray(int(LinearSolveStatus.CAPABILITY_REJECTED), dtype=jnp.int32),
            )
            return (
                field_arr,
                status,
                lin_status,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(jnp.nan, dtype=dtype),
            )

        val_out, status, lin_st, lin_steps, res_norm = jax.lax.cond(
            inputs_ok, run_valid, return_invalid, None
        )
        return UnstructuredScalarTransportResult(
            value=val_out,
            status=status,
            linear_status=lin_st,
            linear_steps=lin_steps,
            residual_norm=res_norm,
        )


# ---------------------------------------------------------------------------
# Class 2: Steady SIMPLE with Exact Discrete Implicit Adjoint
# ---------------------------------------------------------------------------


@final
class UnstructuredSIMPLEResult(StrictModule):
    """Immutable steady SIMPLE velocity/pressure/flux solution and diagnostics."""

    __strict_contract__ = True

    velocity: Float[_CellDim, _SpatialDim]
    pressure: Float[_CellDim]
    face_flux: Float[_FaceDim]
    status: Int32[Scalar]
    iterations: Int32[Scalar]
    momentum_residual: Float[Scalar]
    pressure_residual: Float[Scalar]
    continuity_residual: Float[Scalar]
    momentum_linear_steps: Int32[Scalar]
    pressure_linear_steps: Int32[Scalar]

    @property
    def successful(self) -> Array:
        """Whether the steady SIMPLE iteration converged with finite fields."""
        return self.status == _status_code(UnstructuredSegregatedStatus.SUCCESS)


def _pack_coupled_state(
    velocity: Array,
    pressure: Array,
    face_flux: Array,
    face_scale: Array,
    /,
) -> Array:
    """Pack ``(velocity, pressure, face_flux / face_scale)`` into a flat DOF vector."""
    n_u = velocity.shape[0] * velocity.shape[1]
    return jnp.concatenate(
        (velocity.reshape((n_u,)), pressure, face_flux / face_scale),
        axis=0,
    )


def _unpack_coupled_state(
    flat_state: Array,
    cell_count: int,
    spatial_dim: int,
    face_scale: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Unpack flat coupled DOF vector back into ``(velocity, pressure, face_flux)``."""
    n_u = cell_count * spatial_dim
    return (
        flat_state[:n_u].reshape((cell_count, spatial_dim)),
        flat_state[n_u : n_u + cell_count],
        flat_state[n_u + cell_count :] * face_scale,
    )


@final
class UnstructuredSIMPLEPlan(StrictModule, NonTrainableState):
    """Prepared steady collocated SIMPLE solver with exact discrete implicit adjoint."""

    __strict_contract__ = True

    operators: PreparedUnstructuredCollocatedOperators
    assembly_plan: PreparedFaceCSRAssemblyPlan
    velocity_boundaries: CollocatedFVBoundarySet
    pressure_boundaries: CollocatedFVBoundarySet
    convection_scheme: ConvectionSchemeKind = eqx.field(static=True)
    bounded_convection: bool = eqx.field(static=True)
    diffusion_sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    pressure_sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    nonorthogonal_limit_coeff: float = eqx.field(static=True)
    nonorthogonal_correctors: int = eqx.field(static=True)
    gradient_scheme: GradientSchemeKind = eqx.field(static=True)
    gradient_limiter: GradientLimiterKind = eqx.field(static=True)
    velocity_relaxation: float = eqx.field(static=True)
    pressure_relaxation: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    momentum_tolerance: float = eqx.field(static=True)
    pressure_tolerance: float = eqx.field(static=True)
    continuity_tolerance: float = eqx.field(static=True)
    reference_cell: int | None = eqx.field(static=True)
    reference_pressure: float = eqx.field(static=True)
    has_implicit_slip: bool = eqx.field(static=True)
    velocity_slip_boundary_mask: Bool[_BoundaryFaceDim]
    momentum_linear_policy: LinearSolvePolicy
    pressure_linear_policy: LinearSolvePolicy
    prepared_momentum: PreparedLinearSolve
    prepared_pressure: PreparedLinearSolve
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operators: PreparedUnstructuredCollocatedOperators,
        assembly_plan: PreparedFaceCSRAssemblyPlan,
        velocity_boundaries: CollocatedFVBoundarySet,
        pressure_boundaries: CollocatedFVBoundarySet,
        *,
        convection_scheme: ConvectionSchemeKind = "linear-upwind-v",
        bounded_convection: bool = True,
        diffusion_sn_grad: FaceNormalGradientKind = "limited-corrected",
        pressure_sn_grad: FaceNormalGradientKind = "limited-corrected",
        nonorthogonal_limit_coeff: float = 0.5,
        nonorthogonal_correctors: int = 1,
        gradient_scheme: GradientSchemeKind = "gauss-green",
        gradient_limiter: GradientLimiterKind = "barth-jespersen",
        velocity_relaxation: float = 0.7,
        pressure_relaxation: float = 0.3,
        maximum_iterations: int = 200,
        momentum_tolerance: float | None = None,
        pressure_tolerance: float | None = None,
        continuity_tolerance: float | None = None,
        reference_cell: int | None = None,
        reference_pressure: float = 0.0,
        momentum_linear_policy: LinearSolvePolicy | None = None,
        pressure_linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        _validate_discretization_alignment(
            operators, assembly_plan, velocity_boundaries, pressure_boundaries
        )
        scheme_opts = _validate_coupled_scheme_options(
            convection_scheme=convection_scheme,
            bounded_convection=bounded_convection,
            diffusion_sn_grad=diffusion_sn_grad,
            pressure_sn_grad=pressure_sn_grad,
            nonorthogonal_limit_coeff=nonorthogonal_limit_coeff,
            nonorthogonal_correctors=nonorthogonal_correctors,
            gradient_scheme=gradient_scheme,
            gradient_limiter=gradient_limiter,
            velocity_relaxation=velocity_relaxation,
            pressure_relaxation=pressure_relaxation,
            reference_cell=reference_cell,
            reference_pressure=reference_pressure,
            pressure_boundaries=pressure_boundaries,
            cell_count=assembly_plan.cell_count,
        )
        max_iter_ = _validate_positive_int(maximum_iterations, "maximum_iterations")
        mom_tol_, pres_tol_, cont_tol_, u_policy, p_policy = (
            _resolve_simple_tolerances_and_policies(
                assembly_plan,
                momentum_tolerance,
                pressure_tolerance,
                continuity_tolerance,
                momentum_linear_policy,
                pressure_linear_policy,
            )
        )
        implicit_slip, slip_mask, prepared_u, prepared_p, _ = _prepare_coupled_solvers(
            operators,
            assembly_plan,
            velocity_boundaries,
            scheme_opts.reference_cell,
            u_policy,
            p_policy,
        )
        self.operators = operators
        self.assembly_plan = assembly_plan
        self.velocity_boundaries = velocity_boundaries
        self.pressure_boundaries = pressure_boundaries
        self.convection_scheme = scheme_opts.convection_scheme
        self.bounded_convection = scheme_opts.bounded_convection
        self.diffusion_sn_grad = scheme_opts.diffusion_sn_grad
        self.pressure_sn_grad = scheme_opts.pressure_sn_grad
        self.nonorthogonal_limit_coeff = scheme_opts.nonorthogonal_limit_coeff
        self.nonorthogonal_correctors = scheme_opts.nonorthogonal_correctors
        self.gradient_scheme = scheme_opts.gradient_scheme
        self.gradient_limiter = scheme_opts.gradient_limiter
        self.velocity_relaxation = scheme_opts.velocity_relaxation
        self.pressure_relaxation = scheme_opts.pressure_relaxation
        self.reference_cell = scheme_opts.reference_cell
        self.reference_pressure = scheme_opts.reference_pressure
        self.maximum_iterations = max_iter_
        self.momentum_tolerance = mom_tol_
        self.pressure_tolerance = pres_tol_
        self.continuity_tolerance = cont_tol_
        self.has_implicit_slip = implicit_slip
        self.velocity_slip_boundary_mask = slip_mask
        self.momentum_linear_policy = u_policy
        self.pressure_linear_policy = p_policy
        self.prepared_momentum = prepared_u
        self.prepared_pressure = prepared_p
        self.plan_id = _coupled_plan_fingerprint(
            "unstructured-simple-plan",
            operators,
            assembly_plan,
            velocity_boundaries,
            pressure_boundaries,
            scheme_opts,
            {
                "maximum_iterations": max_iter_,
                "momentum_tolerance": mom_tol_,
                "pressure_tolerance": pres_tol_,
                "continuity_tolerance": cont_tol_,
                "momentum_linear_plan": prepared_u.plan.plan_id,
                "pressure_linear_plan": prepared_p.plan.plan_id,
            },
        )

    def _pressure_loop_config(self) -> _PressureLoopConfig:
        return _PressureLoopConfig(
            pressure_sn_grad=self.pressure_sn_grad,
            nonorthogonal_limit_coeff=self.nonorthogonal_limit_coeff,
            nonorthogonal_correctors=self.nonorthogonal_correctors,
            gradient_scheme=self.gradient_scheme,
            reference_cell=self.reference_cell,
            reference_pressure=self.reference_pressure,
        )

    def _assemble_momentum_base(
        self,
        velocity: Array,
        face_flux: Array,
        nu_face: Array,
        u_ctx: FVBoundaryContext,
        *,
        velocity_boundaries: CollocatedFVBoundarySet | None = None,
        body_force: Array | None = None,
        darcy_drag: Array | None = None,
    ) -> AssembledFVSystem:
        u_bcs = (
            self.velocity_boundaries
            if velocity_boundaries is None
            else velocity_boundaries
        )
        terms: list[UnstructuredFVTerm] = [
            FVConvectionTerm(
                face_flux,
                scheme=self.convection_scheme,
                bounded=self.bounded_convection,
                gradient_scheme=self.gradient_scheme,
                gradient_limiter=self.gradient_limiter,
            ),
            FVDiffusionTerm(
                nu_face,
                sn_grad=self.diffusion_sn_grad,
                limit_coeff=self.nonorthogonal_limit_coeff,
                gradient_scheme=self.gradient_scheme,
            ),
        ]
        if darcy_drag is not None:
            terms.append(FVLinearSourceTerm(darcy_drag, mode="sign-split"))
        if body_force is not None:
            terms.append(FVExplicitSourceTerm(body_force, integrated=False))
        return assemble_fv_system(
            self.assembly_plan,
            self.operators,
            velocity,
            u_bcs,
            tuple(terms),
            boundary_context=u_ctx,
        )

    def _finish_simple_pressure_step(
        self,
        u_sys_rel: AssembledFVSystem,
        u_pred: Array,
        u_curr: Array,
        p_curr: Array,
        phi_curr: Array,
        prev_sn_grad: Array,
        next_iter: Array,
        mom_res: Array,
        mom_steps_next: Array,
        pres_steps: Array,
        /,
    ) -> _SimpleCarry:
        ops = self.operators
        plan = self.assembly_plan
        dtype = u_curr.dtype
        volumes = ops.discretization.cell_volumes.astype(dtype)
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)
        coupling = extract_momentum_coupling(u_sys_rel, u_pred, volumes)
        u_bdata_pred = self.velocity_boundaries.evaluate(
            u_pred,
            ops,
            context=FVBoundaryContext(
                face_flux=phi_curr, velocity=u_pred, pressure=p_curr
            ),
        )
        phi_hbya, r_au_f, r_au_ok, prescribed_sn_grad, div_phi_hbya = (
            _compute_h_by_a_face_flux(
                ops,
                plan,
                coupling,
                u_bdata_pred,
                self.velocity_slip_boundary_mask,
                self.pressure_boundaries.fixed_flux_pressure_mask,
            )
        )
        p_corr, phi_new, p_st, p_it = _solve_nonorthogonal_pressure_loop(
            ops,
            plan,
            self.pressure_boundaries,
            self.prepared_pressure,
            self._pressure_loop_config(),
            _PressureLoopInputs(
                p_init=p_curr,
                u_ref=u_pred,
                phi_hbya=phi_hbya,
                r_au_face=r_au_f,
                prescribed_sn_grad=prescribed_sn_grad,
                div_phi_hbya=div_phi_hbya,
            ),
        )
        pres_steps_next = pres_steps + p_it
        step_st = jnp.where(~r_au_ok, seg_nonfinite, p_st)
        p_ctx_corr = FVBoundaryContext(
            face_flux=phi_hbya,
            velocity=u_pred,
            pressure=p_corr,
            prescribed_normal_gradient=prescribed_sn_grad,
        )
        p_bdata_corr = self.pressure_boundaries.evaluate(p_corr, ops, context=p_ctx_corr)
        grad_p_corr = _pressure_gradient(ops, plan, p_corr, p_bdata_corr)
        u_new = coupling.h_by_a - coupling.r_au[:, None] * grad_p_corr
        p_new = relax_field(p_corr, p_curr, self.pressure_relaxation)
        pres_res = _pressure_change_residual(p_corr, p_curr)
        cont_res = _continuity_residual(ops, phi_new, phi_hbya)
        all_finite = (
            jnp.all(jnp.isfinite(u_new))
            & jnp.all(jnp.isfinite(p_new))
            & jnp.all(jnp.isfinite(phi_new))
            & jnp.isfinite(pres_res)
            & jnp.isfinite(cont_res)
        )
        final_st = jnp.where((step_st == seg_ok) & (~all_finite), seg_nonfinite, step_st)
        ok = final_st == seg_ok
        conv = (
            ok
            & (mom_res <= jnp.asarray(self.momentum_tolerance, dtype=dtype))
            & (pres_res <= jnp.asarray(self.pressure_tolerance, dtype=dtype))
            & (cont_res <= jnp.asarray(self.continuity_tolerance, dtype=dtype))
        )
        return (
            jnp.where(ok, u_new, u_curr),
            jnp.where(ok, p_new, p_curr),
            jnp.where(ok, phi_new, phi_curr),
            jnp.where(ok, prescribed_sn_grad, prev_sn_grad),
            final_st,
            next_iter,
            conv,
            mom_res,
            pres_res,
            cont_res,
            mom_steps_next,
            pres_steps_next,
        )

    def _simple_sweep(
        self,
        carry: _SimpleCarry,
        nu_face: Array,
        body_force: Array | None,
        darcy_drag: Array | None,
        /,
    ) -> _SimpleCarry:
        (
            u_curr,
            p_curr,
            phi_curr,
            prev_sn_grad,
            _,
            iteration,
            _,
            _,
            _,
            _,
            mom_steps,
            pres_steps,
        ) = carry
        ops = self.operators
        plan = self.assembly_plan
        dtype = u_curr.dtype
        volumes = ops.discretization.cell_volumes.astype(dtype)
        lin_ok_code = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_mom_fail = _status_code(UnstructuredSegregatedStatus.MOMENTUM_LINEAR_FAILED)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)

        u_ctx = FVBoundaryContext(face_flux=phi_curr, velocity=u_curr, pressure=p_curr)
        p_ctx_curr = FVBoundaryContext(
            face_flux=phi_curr,
            velocity=u_curr,
            pressure=p_curr,
            prescribed_normal_gradient=prev_sn_grad,
        )
        p_bdata_curr = self.pressure_boundaries.evaluate(p_curr, ops, context=p_ctx_curr)
        grad_p = _pressure_gradient(ops, plan, p_curr, p_bdata_curr)

        u_sys_base = self._assemble_momentum_base(
            u_curr,
            phi_curr,
            nu_face,
            u_ctx,
            body_force=body_force,
            darcy_drag=darcy_drag,
        )
        pressure_force = volumes[:, None] * grad_p
        mom_rhs_unrel = u_sys_base.rhs - pressure_force
        mom_res = _momentum_residual(u_sys_base, u_curr, mom_rhs_unrel, pressure_force)

        u_sys_rel = relax_matrix(u_sys_base, u_curr, self.velocity_relaxation)
        mom_rhs_rel = u_sys_rel.rhs - pressure_force
        u_pred, u_lin_st, u_it, _ = _solve_momentum_linear(
            u_sys_rel,
            mom_rhs_rel,
            u_curr,
            self.prepared_momentum,
            has_implicit_slip=self.has_implicit_slip,
        )
        mom_steps_next = mom_steps + u_it
        u_finite = jnp.all(jnp.isfinite(u_pred)) & jnp.isfinite(mom_res)
        u_status = jnp.where(
            ~u_finite,
            seg_nonfinite,
            jnp.where(u_lin_st == lin_ok_code, seg_ok, seg_mom_fail),
        )
        next_iter = iteration + jnp.asarray(1, dtype=jnp.int32)

        def finish(_operand: None) -> _SimpleCarry:
            return self._finish_simple_pressure_step(
                u_sys_rel,
                u_pred,
                u_curr,
                p_curr,
                phi_curr,
                prev_sn_grad,
                next_iter,
                mom_res,
                mom_steps_next,
                pres_steps,
            )

        def abort_momentum(_operand: None) -> _SimpleCarry:
            return (
                u_curr,
                p_curr,
                phi_curr,
                prev_sn_grad,
                u_status,
                next_iter,
                jnp.asarray(False, dtype=jnp.bool_),
                mom_res,
                jnp.asarray(jnp.nan, dtype=dtype),
                jnp.asarray(jnp.nan, dtype=dtype),
                mom_steps_next,
                pres_steps,
            )

        return jax.lax.cond(u_status == seg_ok, finish, abort_momentum, None)

    def _validate_and_normalize_inputs(
        self,
        initial_velocity: ArrayLike,
        initial_pressure: ArrayLike,
        viscosity: ArrayLike,
        body_force: ArrayLike | None,
        darcy_drag: ArrayLike | None,
        initial_face_flux: ArrayLike | None,
        /,
    ) -> tuple[Array, Array, Array, Array | None, Array | None, Array | None]:
        dtype = self.assembly_plan.template_operator.coefficients.dtype
        n_cells = self.assembly_plan.cell_count
        spatial_dim = self.operators.discretization.cell_dimension
        u0 = _as_real_floating_allow_nonfinite(
            initial_velocity, "initial_velocity", dtype
        )
        if u0.shape != (n_cells, spatial_dim):
            raise ValueError(
                f"initial_velocity must have shape {(n_cells, spatial_dim)}; "
                f"got {u0.shape}."
            )
        p0 = _as_real_floating_allow_nonfinite(
            initial_pressure, "initial_pressure", dtype
        )
        if p0.shape != (n_cells,):
            raise ValueError(
                f"initial_pressure must have shape {(n_cells,)}; got {p0.shape}."
            )
        nu_raw = _as_real_floating_allow_nonfinite(viscosity, "viscosity", dtype)
        # Validate viscosity shape eagerly without forcing interpolation yet.
        _ = _normalize_viscosity_to_face(self.operators, nu_raw, "viscosity")
        body_raw = (
            None
            if body_force is None
            else _as_real_floating_allow_nonfinite(body_force, "body_force", dtype)
        )
        body_norm = _normalize_body_force(body_raw, n_cells, spatial_dim)
        drag_raw = (
            None
            if darcy_drag is None
            else _as_real_floating_allow_nonfinite(darcy_drag, "darcy_drag", dtype)
        )
        drag_norm = _normalize_darcy_drag(drag_raw, n_cells)
        phi0 = (
            None
            if initial_face_flux is None
            else _as_real_floating_allow_nonfinite(
                initial_face_flux, "initial_face_flux", dtype
            )
        )
        if phi0 is not None and phi0.shape != (self.assembly_plan.face_count,):
            raise ValueError(
                f"initial_face_flux must have shape {(self.assembly_plan.face_count,)}; "
                f"got {phi0.shape}."
            )
        return u0, p0, nu_raw, body_norm, drag_norm, phi0

    def solve(
        self,
        initial_velocity: ArrayLike,
        initial_pressure: ArrayLike,
        viscosity: ArrayLike,
        *,
        body_force: ArrayLike | None = None,
        darcy_drag: ArrayLike | None = None,
        initial_face_flux: ArrayLike | None = None,
    ) -> UnstructuredSIMPLEResult:
        """Run steady collocated SIMPLE sweeps to convergence or fail-closed status."""
        u0, p0, nu_raw, body_arr, drag_arr, phi0_opt = (
            self._validate_and_normalize_inputs(
                initial_velocity,
                initial_pressure,
                viscosity,
                body_force,
                darcy_drag,
                initial_face_flux,
            )
        )
        dtype = u0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        nu_face = _normalize_viscosity_to_face(self.operators, nu_raw, "viscosity")
        inputs_finite = (
            jnp.all(jnp.isfinite(u0))
            & jnp.all(jnp.isfinite(p0))
            & jnp.all(jnp.isfinite(nu_raw))
            & jnp.all(jnp.isfinite(nu_face))
        )
        if body_arr is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(body_arr))
        if drag_arr is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(drag_arr))
        if phi0_opt is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(phi0_opt))
            phi0 = phi0_opt
        else:
            safe_u0 = jnp.where(inputs_finite, u0, jnp.zeros_like(u0))
            phi0 = _compute_initial_face_flux(
                self.operators, safe_u0, self.velocity_boundaries
            )
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(phi0))

        inputs_domain_valid = jnp.all(nu_raw >= zero) & jnp.all(nu_face >= zero)
        inputs_ok = inputs_finite & inputs_domain_valid
        safe_nu = jnp.where(inputs_ok, nu_face, jnp.ones_like(nu_face))
        safe_body = (
            None
            if body_arr is None
            else jnp.where(inputs_ok, body_arr, jnp.zeros_like(body_arr))
        )
        safe_drag = (
            None
            if drag_arr is None
            else jnp.where(inputs_ok, drag_arr, jnp.zeros_like(drag_arr))
        )
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)
        seg_rejected = _status_code(UnstructuredSegregatedStatus.STEP_REJECTED)
        seg_max_iter = _status_code(
            UnstructuredSegregatedStatus.MAXIMUM_ITERATIONS_REACHED
        )
        init_status = jnp.where(
            ~inputs_finite,
            seg_nonfinite,
            jnp.where(~inputs_domain_valid, seg_rejected, seg_ok),
        )
        init_res = jnp.where(
            inputs_ok,
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.asarray(jnp.nan, dtype=dtype),
        )
        init_sn = jnp.zeros((self.assembly_plan.boundary_face_count,), dtype=dtype)
        init_carry: _SimpleCarry = (
            u0,
            p0,
            phi0,
            init_sn,
            init_status,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False, dtype=jnp.bool_),
            init_res,
            init_res,
            init_res,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        max_iters = jnp.asarray(self.maximum_iterations, dtype=jnp.int32)

        def cond_fn(carry: _SimpleCarry) -> Array:
            return (carry[4] == seg_ok) & (~carry[6]) & (carry[5] < max_iters)

        def body_fn(carry: _SimpleCarry) -> _SimpleCarry:
            return self._simple_sweep(carry, safe_nu, safe_body, safe_drag)

        (
            u_fin,
            p_fin,
            phi_fin,
            _,
            st_fin,
            it_fin,
            conv_fin,
            mom_res,
            pres_res,
            cont_res,
            mom_steps,
            pres_steps,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_carry)

        final_status = jnp.where((st_fin == seg_ok) & (~conv_fin), seg_max_iter, st_fin)
        return UnstructuredSIMPLEResult(
            velocity=u_fin,
            pressure=p_fin,
            face_flux=phi_fin,
            status=final_status,
            iterations=it_fin,
            momentum_residual=mom_res,
            pressure_residual=pres_res,
            continuity_residual=cont_res,
            momentum_linear_steps=mom_steps,
            pressure_linear_steps=pres_steps,
        )

    def _coupled_fixed_point_residual(
        self,
        velocity: Array,
        pressure: Array,
        face_flux: Array,
        params: _CoupledAdjointParams,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Evaluate exact coupled discrete SIMPLE fixed-point residuals ``(R_U, R_p, R_phi)``."""
        nu_raw, body_raw, drag_raw, u_bcs, p_bcs = params
        ops = self.operators
        plan = self.assembly_plan
        dtype = velocity.dtype
        n_cells = plan.cell_count
        spatial_dim = ops.discretization.cell_dimension
        volumes = ops.discretization.cell_volumes.astype(dtype)
        nu_face = _normalize_viscosity_to_face(ops, nu_raw, "viscosity")
        body_norm = _normalize_body_force(body_raw, n_cells, spatial_dim)
        drag_norm = _normalize_darcy_drag(drag_raw, n_cells)

        u_ctx = FVBoundaryContext(
            face_flux=face_flux, velocity=velocity, pressure=pressure
        )
        u_bdata = u_bcs.evaluate(velocity, ops, context=u_ctx)
        u_sys_base = self._assemble_momentum_base(
            velocity,
            face_flux,
            nu_face,
            u_ctx,
            velocity_boundaries=u_bcs,
            body_force=body_norm,
            darcy_drag=drag_norm,
        )
        u_sys_rel = relax_matrix(u_sys_base, velocity, self.velocity_relaxation)
        coupling: MomentumCouplingData = extract_momentum_coupling(
            u_sys_rel, velocity, volumes
        )
        phi_hbya, r_au_f, _, prescribed_sn_grad, div_phi_hbya = _compute_h_by_a_face_flux(
            ops,
            plan,
            coupling,
            u_bdata,
            self.velocity_slip_boundary_mask,
            p_bcs.fixed_flux_pressure_mask,
        )
        p_ctx = FVBoundaryContext(
            face_flux=phi_hbya,
            velocity=velocity,
            pressure=pressure,
            prescribed_normal_gradient=prescribed_sn_grad,
        )
        p_bdata = p_bcs.evaluate(pressure, ops, context=p_ctx)
        grad_p = _pressure_gradient(ops, plan, pressure, p_bdata)

        r_u = _apply_fv_matrix(u_sys_base, velocity) - (
            u_sys_base.rhs - volumes[:, None] * grad_p
        )
        p_sys = assemble_fv_system(
            plan,
            ops,
            pressure,
            p_bcs,
            (
                FVDiffusionTerm(
                    r_au_f,
                    sn_grad=self.pressure_sn_grad,
                    limit_coeff=self.nonorthogonal_limit_coeff,
                    gradient_scheme=self.gradient_scheme,
                    keep_face_flux_correction=True,
                ),
                FVExplicitSourceTerm(-div_phi_hbya, integrated=True),
            ),
            boundary_context=p_ctx,
        )
        if self.reference_cell is not None:
            p_sys = pin_reference_cell(
                p_sys, self.reference_cell, self.reference_pressure
            )
        r_p = _apply_fv_matrix(p_sys, pressure) - p_sys.rhs
        phi_p = reconstruct_pressure_face_flux(p_sys, pressure, ops)
        r_phi = face_flux - (phi_hbya - phi_p)
        return r_u, r_p, r_phi, u_sys_rel.diag, p_sys.diag

    def _compute_adjoint_scales(
        self,
        stopped_self: UnstructuredSIMPLEPlan,
        primal: UnstructuredSIMPLEResult,
        params: _CoupledAdjointParams,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array, Array]:
        """Compute frozen primal diagonal equilibration scales for coupled adjoint AD."""
        floor = _floor_for_dtype(dtype)
        face_scale = jax.lax.stop_gradient(
            self.operators.discretization.face_measures.astype(dtype)
        )
        safe_face_scale = jnp.where(
            face_scale > floor, face_scale, jnp.ones_like(face_scale)
        )
        n_cells = self.assembly_plan.cell_count
        nu_s, body_s, drag_s, u_bcs_s, p_bcs_s = _stop_gradient_tree(params)
        ok_s = jax.lax.stop_gradient(primal.successful)
        operand = (
            ok_s,
            jax.lax.stop_gradient(primal.velocity),
            jax.lax.stop_gradient(primal.pressure),
            jax.lax.stop_gradient(primal.face_flux),
            nu_s,
            body_s,
            drag_s,
        )

        def compute_scales(
            op: tuple[Array, Array, Array, Array, Array, Array | None, Array | None],
        ) -> tuple[Array, Array]:
            ok_t, u_t, p_t, phi_t, nu_t, body_t, drag_t = op
            safe_u = jnp.where(ok_t, u_t, jnp.zeros_like(u_t))
            safe_p = jnp.where(ok_t, p_t, jnp.zeros_like(p_t))
            safe_phi = jnp.where(ok_t, phi_t, jnp.zeros_like(phi_t))
            safe_nu = jnp.where(ok_t, nu_t, jnp.ones_like(nu_t))
            safe_body = (
                None
                if body_t is None
                else jnp.where(ok_t, body_t, jnp.zeros_like(body_t))
            )
            safe_drag = (
                None
                if drag_t is None
                else jnp.where(ok_t, drag_t, jnp.zeros_like(drag_t))
            )
            _, _, _, u_diag_star, p_diag_star = (
                stopped_self._coupled_fixed_point_residual(
                    safe_u,
                    safe_p,
                    safe_phi,
                    (safe_nu, safe_body, safe_drag, u_bcs_s, p_bcs_s),
                )
            )
            u_scale = jnp.where(
                jnp.abs(u_diag_star) > floor,
                jnp.abs(u_diag_star),
                jnp.ones_like(u_diag_star),
            )
            p_scale = jnp.where(
                jnp.abs(p_diag_star) > floor,
                jnp.abs(p_diag_star),
                jnp.ones_like(p_diag_star),
            )
            return u_scale, p_scale

        def unit_scales(
            _op: tuple[Array, Array, Array, Array, Array, Array | None, Array | None],
        ) -> tuple[Array, Array]:
            ones = jnp.ones((n_cells,), dtype=dtype)
            return ones, ones

        u_row_scale, p_row_scale = jax.lax.cond(
            ok_s, compute_scales, unit_scales, operand
        )
        return (
            jax.lax.stop_gradient(u_row_scale),
            jax.lax.stop_gradient(p_row_scale),
            safe_face_scale,
        )

    def _flat_scaled_residual_and_output(
        self,
        z: Array,
        params: _CoupledAdjointParams,
        u_row_scale: Array,
        p_row_scale: Array,
        face_scale: Array,
        /,
    ) -> tuple[Array, Array]:
        n_cells = self.assembly_plan.cell_count
        spatial_dim = self.operators.discretization.cell_dimension
        n_u = n_cells * spatial_dim
        u, p, phi = _unpack_coupled_state(z, n_cells, spatial_dim, face_scale)
        r_u, r_p, r_phi, _, _ = self._coupled_fixed_point_residual(u, p, phi, params)
        flat_r = jnp.concatenate(
            (
                (r_u / u_row_scale[:, None]).reshape((n_u,)),
                r_p / p_row_scale,
                r_phi / face_scale,
            ),
            axis=0,
        )
        return flat_r, z

    @checked
    def solve_differentiable(
        self,
        initial_velocity: ArrayLike,
        initial_pressure: ArrayLike,
        viscosity: ArrayLike,
        *,
        body_force: ArrayLike | None = None,
        darcy_drag: ArrayLike | None = None,
        initial_face_flux: ArrayLike | None = None,
        observable: Callable[[Array, Array, Array], Any] | None = None,
        adjoint_linear_policy: LinearSolvePolicy | None = None,
    ) -> tuple[UnstructuredSIMPLEResult, Any]:
        """Solve steady SIMPLE and attach exact discrete implicit tangent/adjoint AD."""
        u0, p0, nu_raw, body_norm, drag_norm, phi0_opt = (
            self._validate_and_normalize_inputs(
                initial_velocity,
                initial_pressure,
                viscosity,
                body_force,
                darcy_drag,
                initial_face_flux,
            )
        )
        dtype = u0.dtype
        n_cells = self.assembly_plan.cell_count
        spatial_dim = self.operators.discretization.cell_dimension
        n_dof = n_cells * spatial_dim + n_cells + self.assembly_plan.face_count
        body_param = (
            None
            if body_force is None
            else _as_real_floating_allow_nonfinite(body_force, "body_force", dtype)
        )
        drag_param = (
            None
            if darcy_drag is None
            else _as_real_floating_allow_nonfinite(darcy_drag, "darcy_drag", dtype)
        )
        stopped_self = _stop_gradient_tree(self)
        primal = stopped_self.solve(
            jax.lax.stop_gradient(u0),
            jax.lax.stop_gradient(p0),
            jax.lax.stop_gradient(nu_raw),
            body_force=None if body_norm is None else jax.lax.stop_gradient(body_norm),
            darcy_drag=None if drag_norm is None else jax.lax.stop_gradient(drag_norm),
            initial_face_flux=(
                None if phi0_opt is None else jax.lax.stop_gradient(phi0_opt)
            ),
        )
        params: _CoupledAdjointParams = (
            nu_raw,
            body_param,
            drag_param,
            self.velocity_boundaries,
            self.pressure_boundaries,
        )
        u_row_scale, p_row_scale, safe_face_scale = self._compute_adjoint_scales(
            stopped_self, primal, params, dtype
        )
        adj_policy = (
            _default_adjoint_linear_policy(n_dof, dtype)
            if adjoint_linear_policy is None
            else adjoint_linear_policy
        )
        root_space = ArraySpace(
            (n_dof,), dtype=dtype, space_id=f"{self.plan_id}:coupled-state"
        )
        z_star = _pack_coupled_state(
            primal.velocity, primal.pressure, primal.face_flux, safe_face_scale
        )
        z_diff, _ = implicit_root_output(
            z_star,
            params,
            z_star,
            primal.successful,
            residual_and_output=lambda z, p_args: (
                stopped_self._flat_scaled_residual_and_output(
                    z, p_args, u_row_scale, p_row_scale, safe_face_scale
                )
            ),
            root_space=root_space,
            prepare_linear_solve=lambda op: prepare(LinearSystem(op), adj_policy),
        )
        u_diff, p_diff, phi_diff = _unpack_coupled_state(
            z_diff, n_cells, spatial_dim, safe_face_scale
        )
        result = eqx.tree_at(
            lambda r: (r.velocity, r.pressure, r.face_flux),
            primal,
            (u_diff, p_diff, phi_diff),
        )
        output = (
            (u_diff, p_diff, phi_diff)
            if observable is None
            else observable(u_diff, p_diff, phi_diff)
        )
        return result, output


# ---------------------------------------------------------------------------
# Class 3: Transient Unified PISO / PIMPLE Solver
# ---------------------------------------------------------------------------


@final
class UnstructuredSegregatedStepState(StrictModule):
    """Immutable transient segregated CFD state with two-level history."""

    __strict_contract__ = True

    time: Float[Scalar]
    velocity: Float[_CellDim, _SpatialDim]
    pressure: Float[_CellDim]
    face_flux: Float[_FaceDim]
    previous_velocity: Float[_CellDim, _SpatialDim]
    previous_face_flux: Float[_FaceDim]
    previous2_velocity: Float[_CellDim, _SpatialDim]
    previous2_face_flux: Float[_FaceDim]
    history_depth: Int32[Scalar]
    accepted_steps: Int32[Scalar]

    @classmethod
    @checked
    def initialize(
        cls,
        operators: PreparedUnstructuredCollocatedOperators,
        velocity: ArrayLike,
        pressure: ArrayLike,
        velocity_boundaries: CollocatedFVBoundarySet,
        *,
        time: ArrayLike = 0.0,
        face_flux: ArrayLike | None = None,
    ) -> UnstructuredSegregatedStepState:
        """Construct an initial transient state with consistent boundary face flux."""
        if velocity_boundaries.discretization_id != operators.discretization.prepared_id:
            raise ValueError(
                "velocity_boundaries belongs to a different discretization than "
                "operators."
            )
        dtype = operators.discretization.cell_centers.dtype
        u0 = operators.validate_cell_velocity(velocity).astype(dtype)
        p0 = operators.validate_cell_scalar(pressure, "Pressure").astype(dtype)
        t0 = _as_real_floating_allow_nonfinite(time, "time", dtype)
        if t0.ndim != 0:
            raise ValueError(f"time must be a scalar; got shape {t0.shape}.")
        if face_flux is None:
            phi0 = _compute_initial_face_flux(operators, u0, velocity_boundaries)
        else:
            phi0 = operators.validate_face_scalar(face_flux, "Face flux").astype(dtype)
        return cls(
            time=t0,
            velocity=u0,
            pressure=p0,
            face_flux=phi0,
            previous_velocity=u0,
            previous_face_flux=phi0,
            previous2_velocity=u0,
            previous2_face_flux=phi0,
            history_depth=jnp.asarray(1, dtype=jnp.int32),
            accepted_steps=jnp.asarray(0, dtype=jnp.int32),
        )


def _validate_step_state_shapes(
    state: UnstructuredSegregatedStepState,
    n_cells: int,
    spatial_dim: int,
    n_faces: int,
    /,
) -> None:
    """Validate current and historical field shapes against discretization counts."""
    vel_shape = (n_cells, spatial_dim)
    face_shape = (n_faces,)
    expected = (
        (state.velocity, vel_shape),
        (state.pressure, (n_cells,)),
        (state.face_flux, face_shape),
        (state.previous_velocity, vel_shape),
        (state.previous_face_flux, face_shape),
        (state.previous2_velocity, vel_shape),
        (state.previous2_face_flux, face_shape),
    )
    if any(arr.shape != shape for arr, shape in expected):
        raise ValueError("state field shapes do not match the prepared discretization.")


def _cast_step_state_dtype(
    state: UnstructuredSegregatedStepState,
    dtype: jnp.dtype,
    /,
) -> UnstructuredSegregatedStepState:
    """Cast all floating leaves of one transient step state to the plan dtype."""
    return UnstructuredSegregatedStepState(
        time=state.time.astype(dtype),
        velocity=state.velocity.astype(dtype),
        pressure=state.pressure.astype(dtype),
        face_flux=state.face_flux.astype(dtype),
        previous_velocity=state.previous_velocity.astype(dtype),
        previous_face_flux=state.previous_face_flux.astype(dtype),
        previous2_velocity=state.previous2_velocity.astype(dtype),
        previous2_face_flux=state.previous2_face_flux.astype(dtype),
        history_depth=state.history_depth,
        accepted_steps=state.accepted_steps,
    )


def _rotate_step_state(
    state: UnstructuredSegregatedStepState,
    accepted: Array,
    dt: Array,
    velocity: Array,
    pressure: Array,
    face_flux: Array,
    /,
) -> UnstructuredSegregatedStepState:
    """Commit accepted step by rotating immutable history slots, or roll back."""
    dtype = dt.dtype
    return UnstructuredSegregatedStepState(
        time=jnp.where(accepted, state.time.astype(dtype) + dt, state.time),
        velocity=jnp.where(accepted, velocity, state.velocity),
        pressure=jnp.where(accepted, pressure, state.pressure),
        face_flux=jnp.where(accepted, face_flux, state.face_flux),
        previous_velocity=jnp.where(accepted, state.velocity, state.previous_velocity),
        previous_face_flux=jnp.where(accepted, state.face_flux, state.previous_face_flux),
        previous2_velocity=jnp.where(
            accepted, state.previous_velocity, state.previous2_velocity
        ),
        previous2_face_flux=jnp.where(
            accepted, state.previous_face_flux, state.previous2_face_flux
        ),
        history_depth=jnp.where(
            accepted,
            jnp.minimum(
                state.history_depth + jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            ),
            state.history_depth,
        ),
        accepted_steps=jnp.where(
            accepted,
            state.accepted_steps + jnp.asarray(1, dtype=jnp.int32),
            state.accepted_steps,
        ),
    )


@final
class UnstructuredPIMPLEStepResult(StrictModule):
    """Immutable outcome, state, and Courant diagnostics of transient PISO/PIMPLE."""

    __strict_contract__ = True

    state: UnstructuredSegregatedStepState
    status: Int32[Scalar]
    outer_iterations: Int32[Scalar]
    continuity_residual: Float[Scalar]
    max_courant: Float[Scalar]
    mean_courant: Float[Scalar]
    momentum_linear_steps: Int32[Scalar]
    pressure_linear_steps: Int32[Scalar]

    @property
    def successful(self) -> Array:
        """Whether the transient step or rollout succeeded."""
        return self.status == _status_code(UnstructuredSegregatedStatus.SUCCESS)


@final
class UnstructuredPIMPLEPlan(StrictModule, NonTrainableState):
    """Unified transient PISO (``outer_correctors=1``) and PIMPLE solver plan."""

    __strict_contract__ = True

    operators: PreparedUnstructuredCollocatedOperators
    assembly_plan: PreparedFaceCSRAssemblyPlan
    velocity_boundaries: CollocatedFVBoundarySet
    pressure_boundaries: CollocatedFVBoundarySet
    outer_correctors: int = eqx.field(static=True)
    pressure_correctors: int = eqx.field(static=True)
    nonorthogonal_correctors: int = eqx.field(static=True)
    temporal_scheme: SegregatedTemporalScheme = eqx.field(static=True)
    use_ddt_flux_correction: bool = eqx.field(static=True)
    velocity_relaxation: float = eqx.field(static=True)
    pressure_relaxation: float = eqx.field(static=True)
    convection_scheme: ConvectionSchemeKind = eqx.field(static=True)
    bounded_convection: bool = eqx.field(static=True)
    diffusion_sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    pressure_sn_grad: FaceNormalGradientKind = eqx.field(static=True)
    nonorthogonal_limit_coeff: float = eqx.field(static=True)
    gradient_scheme: GradientSchemeKind = eqx.field(static=True)
    gradient_limiter: GradientLimiterKind = eqx.field(static=True)
    reference_cell: int | None = eqx.field(static=True)
    reference_pressure: float = eqx.field(static=True)
    has_implicit_slip: bool = eqx.field(static=True)
    velocity_slip_boundary_mask: Bool[_BoundaryFaceDim]
    momentum_linear_policy: LinearSolvePolicy
    pressure_linear_policy: LinearSolvePolicy
    final_pressure_linear_policy: LinearSolvePolicy
    prepared_momentum: PreparedLinearSolve
    prepared_pressure: PreparedLinearSolve
    prepared_final_pressure: PreparedLinearSolve
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operators: PreparedUnstructuredCollocatedOperators,
        assembly_plan: PreparedFaceCSRAssemblyPlan,
        velocity_boundaries: CollocatedFVBoundarySet,
        pressure_boundaries: CollocatedFVBoundarySet,
        *,
        outer_correctors: int = 1,
        pressure_correctors: int = 2,
        nonorthogonal_correctors: int = 1,
        temporal_scheme: SegregatedTemporalScheme = "bdf1",
        use_ddt_flux_correction: bool = True,
        velocity_relaxation: float = 0.7,
        pressure_relaxation: float = 0.3,
        convection_scheme: ConvectionSchemeKind = "linear-upwind-v",
        bounded_convection: bool = True,
        diffusion_sn_grad: FaceNormalGradientKind = "limited-corrected",
        pressure_sn_grad: FaceNormalGradientKind = "limited-corrected",
        nonorthogonal_limit_coeff: float = 0.5,
        gradient_scheme: GradientSchemeKind = "gauss-green",
        gradient_limiter: GradientLimiterKind = "barth-jespersen",
        reference_cell: int | None = None,
        reference_pressure: float = 0.0,
        momentum_linear_policy: LinearSolvePolicy | None = None,
        pressure_linear_policy: LinearSolvePolicy | None = None,
        final_pressure_linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        _validate_discretization_alignment(
            operators, assembly_plan, velocity_boundaries, pressure_boundaries
        )
        outer_ = _validate_positive_int(outer_correctors, "outer_correctors")
        p_corr_ = _validate_positive_int(pressure_correctors, "pressure_correctors")
        temporal_ = parse(temporal_scheme, SegregatedTemporalScheme, "temporal_scheme")
        ddt_corr_ = _validate_bool_flag(
            use_ddt_flux_correction, "use_ddt_flux_correction"
        )
        scheme_opts = _validate_coupled_scheme_options(
            convection_scheme=convection_scheme,
            bounded_convection=bounded_convection,
            diffusion_sn_grad=diffusion_sn_grad,
            pressure_sn_grad=pressure_sn_grad,
            nonorthogonal_limit_coeff=nonorthogonal_limit_coeff,
            nonorthogonal_correctors=nonorthogonal_correctors,
            gradient_scheme=gradient_scheme,
            gradient_limiter=gradient_limiter,
            velocity_relaxation=velocity_relaxation,
            pressure_relaxation=pressure_relaxation,
            reference_cell=reference_cell,
            reference_pressure=reference_pressure,
            pressure_boundaries=pressure_boundaries,
            cell_count=assembly_plan.cell_count,
        )
        u_policy, p_policy, p_final_policy = _resolve_pimple_linear_policies(
            assembly_plan,
            momentum_linear_policy,
            pressure_linear_policy,
            final_pressure_linear_policy,
        )
        implicit_slip, slip_mask, prepared_u, prepared_p, prepared_p_final = (
            _prepare_coupled_solvers(
                operators,
                assembly_plan,
                velocity_boundaries,
                scheme_opts.reference_cell,
                u_policy,
                p_policy,
                p_final_policy,
            )
        )
        self.operators = operators
        self.assembly_plan = assembly_plan
        self.velocity_boundaries = velocity_boundaries
        self.pressure_boundaries = pressure_boundaries
        self.outer_correctors = outer_
        self.pressure_correctors = p_corr_
        self.temporal_scheme = temporal_
        self.use_ddt_flux_correction = ddt_corr_
        self.convection_scheme = scheme_opts.convection_scheme
        self.bounded_convection = scheme_opts.bounded_convection
        self.diffusion_sn_grad = scheme_opts.diffusion_sn_grad
        self.pressure_sn_grad = scheme_opts.pressure_sn_grad
        self.nonorthogonal_limit_coeff = scheme_opts.nonorthogonal_limit_coeff
        self.nonorthogonal_correctors = scheme_opts.nonorthogonal_correctors
        self.gradient_scheme = scheme_opts.gradient_scheme
        self.gradient_limiter = scheme_opts.gradient_limiter
        self.velocity_relaxation = scheme_opts.velocity_relaxation
        self.pressure_relaxation = scheme_opts.pressure_relaxation
        self.reference_cell = scheme_opts.reference_cell
        self.reference_pressure = scheme_opts.reference_pressure
        self.has_implicit_slip = implicit_slip
        self.velocity_slip_boundary_mask = slip_mask
        self.momentum_linear_policy = u_policy
        self.pressure_linear_policy = p_policy
        self.final_pressure_linear_policy = p_final_policy
        self.prepared_momentum = prepared_u
        self.prepared_pressure = prepared_p
        self.prepared_final_pressure = prepared_p_final
        self.plan_id = _coupled_plan_fingerprint(
            "unstructured-pimple-plan",
            operators,
            assembly_plan,
            velocity_boundaries,
            pressure_boundaries,
            scheme_opts,
            {
                "outer_correctors": outer_,
                "pressure_correctors": p_corr_,
                "temporal_scheme": temporal_,
                "use_ddt_flux_correction": ddt_corr_,
                "momentum_linear_plan": prepared_u.plan.plan_id,
                "pressure_linear_plan": prepared_p.plan.plan_id,
                "final_pressure_linear_plan": prepared_p_final.plan.plan_id,
            },
        )

    def _pressure_loop_config(self) -> _PressureLoopConfig:
        return _PressureLoopConfig(
            pressure_sn_grad=self.pressure_sn_grad,
            nonorthogonal_limit_coeff=self.nonorthogonal_limit_coeff,
            nonorthogonal_correctors=self.nonorthogonal_correctors,
            gradient_scheme=self.gradient_scheme,
            reference_cell=self.reference_cell,
            reference_pressure=self.reference_pressure,
        )

    def _assemble_transient_momentum(
        self,
        state: UnstructuredSegregatedStepState,
        velocity: Array,
        face_flux: Array,
        dt: Array,
        nu_face: Array,
        u_ctx: FVBoundaryContext,
        *,
        body_force: Array | None,
        darcy_drag: Array | None,
    ) -> AssembledFVSystem:
        terms: list[UnstructuredFVTerm] = [
            FVTemporalTerm(
                scheme=self.temporal_scheme,
                dt=dt,
                previous=state.velocity,
                previous2=(
                    state.previous_velocity if self.temporal_scheme == "bdf2" else None
                ),
                history_depth=state.history_depth,
            ),
            FVConvectionTerm(
                face_flux,
                scheme=self.convection_scheme,
                bounded=self.bounded_convection,
                gradient_scheme=self.gradient_scheme,
                gradient_limiter=self.gradient_limiter,
            ),
            FVDiffusionTerm(
                nu_face,
                sn_grad=self.diffusion_sn_grad,
                limit_coeff=self.nonorthogonal_limit_coeff,
                gradient_scheme=self.gradient_scheme,
            ),
        ]
        if darcy_drag is not None:
            terms.append(FVLinearSourceTerm(darcy_drag, mode="sign-split"))
        if body_force is not None:
            terms.append(FVExplicitSourceTerm(body_force, integrated=False))
        return assemble_fv_system(
            self.assembly_plan,
            self.operators,
            velocity,
            self.velocity_boundaries,
            tuple(terms),
            boundary_context=u_ctx,
        )

    def _compute_ddt_correction_raw(
        self,
        state: UnstructuredSegregatedStepState,
        dt: Array,
        /,
    ) -> Array:
        dtype = state.velocity.dtype
        n_faces = self.assembly_plan.face_count
        if not self.use_ddt_flux_correction:
            return jnp.zeros((n_faces,), dtype=dtype)
        return ddt_flux_correction(
            self.operators,
            state.velocity,
            state.face_flux,
            dt,
            scheme=self.temporal_scheme,
            velocity_old2=(
                state.previous_velocity if self.temporal_scheme == "bdf2" else None
            ),
            face_flux_old2=(
                state.previous_face_flux if self.temporal_scheme == "bdf2" else None
            ),
            history_depth=state.history_depth,
            zero_boundary_mask=jnp.zeros((n_faces,), dtype=jnp.bool_),
        )

    def _mask_ddt_correction_boundary(
        self,
        ddt_corr_raw: Array,
        u_bdata: EvaluatedFVBoundaryData,
        /,
    ) -> Array:
        plan = self.assembly_plan
        if plan.boundary_face_count == 0:
            return ddt_corr_raw
        bnd_zero = (
            u_bdata.fixes_value
            | self.velocity_slip_boundary_mask
            | u_bdata.implicit_normal_damping
            | u_bdata.empty_face
        )
        bnd_idx = plan.boundary_face_indices
        zero = jnp.asarray(0.0, dtype=ddt_corr_raw.dtype)
        return ddt_corr_raw.at[bnd_idx].set(
            jnp.where(bnd_zero, zero, ddt_corr_raw[bnd_idx]),
            indices_are_sorted=True,
            unique_indices=True,
        )

    def _run_piso_corrector(
        self,
        carry: _PisoCarry,
        u_sys_rel: AssembledFVSystem,
        ddt_corr_raw: Array,
        *,
        alpha_p: float,
        prepared_pressure: PreparedLinearSolve,
    ) -> _PisoCarry:
        u_curr, p_curr, phi_curr, prev_sn_grad, status_curr, pres_steps = carry
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)
        ops = self.operators
        plan = self.assembly_plan
        dtype = u_curr.dtype
        volumes = ops.discretization.cell_volumes.astype(dtype)

        def run_corrector(_operand: None) -> _PisoCarry:
            coupling = extract_momentum_coupling(u_sys_rel, u_curr, volumes)
            u_bdata = self.velocity_boundaries.evaluate(
                u_curr,
                ops,
                context=FVBoundaryContext(
                    face_flux=phi_curr, velocity=u_curr, pressure=p_curr
                ),
            )
            ddt_corr = (
                self._mask_ddt_correction_boundary(ddt_corr_raw, u_bdata)
                if self.use_ddt_flux_correction
                else None
            )
            phi_hbya, r_au_f, r_au_ok, prescribed_sn_grad, div_phi_hbya = (
                _compute_h_by_a_face_flux(
                    ops,
                    plan,
                    coupling,
                    u_bdata,
                    self.velocity_slip_boundary_mask,
                    self.pressure_boundaries.fixed_flux_pressure_mask,
                    ddt_corr=ddt_corr,
                )
            )
            p_corr, phi_new, p_st, p_it = _solve_nonorthogonal_pressure_loop(
                ops,
                plan,
                self.pressure_boundaries,
                prepared_pressure,
                self._pressure_loop_config(),
                _PressureLoopInputs(
                    p_init=p_curr,
                    u_ref=u_curr,
                    phi_hbya=phi_hbya,
                    r_au_face=r_au_f,
                    prescribed_sn_grad=prescribed_sn_grad,
                    div_phi_hbya=div_phi_hbya,
                ),
            )
            step_st = jnp.where(~r_au_ok, seg_nonfinite, p_st)
            p_ctx_corr = FVBoundaryContext(
                face_flux=phi_hbya,
                velocity=u_curr,
                pressure=p_corr,
                prescribed_normal_gradient=prescribed_sn_grad,
            )
            p_bdata_corr = self.pressure_boundaries.evaluate(
                p_corr, ops, context=p_ctx_corr
            )
            grad_p_corr = _pressure_gradient(ops, plan, p_corr, p_bdata_corr)
            u_new = coupling.h_by_a - coupling.r_au[:, None] * grad_p_corr
            p_new = relax_field(p_corr, p_curr, alpha_p)
            all_finite = (
                jnp.all(jnp.isfinite(u_new))
                & jnp.all(jnp.isfinite(p_new))
                & jnp.all(jnp.isfinite(phi_new))
            )
            final_st = jnp.where(
                (step_st == seg_ok) & (~all_finite), seg_nonfinite, step_st
            )
            ok = final_st == seg_ok
            return (
                jnp.where(ok, u_new, u_curr),
                jnp.where(ok, p_new, p_curr),
                jnp.where(ok, phi_new, phi_curr),
                jnp.where(ok, prescribed_sn_grad, prev_sn_grad),
                final_st,
                pres_steps + p_it,
            )

        return jax.lax.cond(status_curr == seg_ok, run_corrector, lambda _: carry, None)

    def _run_outer_corrector(
        self,
        carry: _OuterPimpleCarry,
        state: UnstructuredSegregatedStepState,
        dt: Array,
        nu_face: Array,
        ddt_corr_raw: Array,
        body_force: Array | None,
        darcy_drag: Array | None,
        *,
        is_final: bool,
    ) -> _OuterPimpleCarry:
        (
            u_curr,
            p_curr,
            phi_curr,
            prev_sn_grad,
            status_curr,
            outer_iters,
            mom_steps,
            pres_steps,
        ) = carry
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_mom_fail = _status_code(UnstructuredSegregatedStatus.MOMENTUM_LINEAR_FAILED)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)
        lin_ok = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
        ops = self.operators
        plan = self.assembly_plan
        dtype = u_curr.dtype
        volumes = ops.discretization.cell_volumes.astype(dtype)
        alpha_u = 1.0 if is_final else self.velocity_relaxation
        alpha_p = 1.0 if is_final else self.pressure_relaxation
        final_p_solver = (
            self.prepared_final_pressure if is_final else self.prepared_pressure
        )

        def run_outer(_operand: None) -> _OuterPimpleCarry:
            next_outer = outer_iters + jnp.asarray(1, dtype=jnp.int32)
            u_ctx = FVBoundaryContext(
                face_flux=phi_curr, velocity=u_curr, pressure=p_curr
            )
            p_ctx = FVBoundaryContext(
                face_flux=phi_curr,
                velocity=u_curr,
                pressure=p_curr,
                prescribed_normal_gradient=prev_sn_grad,
            )
            p_bdata = self.pressure_boundaries.evaluate(p_curr, ops, context=p_ctx)
            grad_p = _pressure_gradient(ops, plan, p_curr, p_bdata)
            u_sys_base = self._assemble_transient_momentum(
                state,
                u_curr,
                phi_curr,
                dt,
                nu_face,
                u_ctx,
                body_force=body_force,
                darcy_drag=darcy_drag,
            )
            u_sys_rel = relax_matrix(u_sys_base, u_curr, alpha_u)
            mom_rhs = u_sys_rel.rhs - volumes[:, None] * grad_p
            u_pred, u_lin_st, u_it, _ = _solve_momentum_linear(
                u_sys_rel,
                mom_rhs,
                u_curr,
                self.prepared_momentum,
                has_implicit_slip=self.has_implicit_slip,
            )
            u_finite = jnp.all(jnp.isfinite(u_pred))
            u_st = jnp.where(
                ~u_finite,
                seg_nonfinite,
                jnp.where(u_lin_st == lin_ok, seg_ok, seg_mom_fail),
            )
            piso_carry: _PisoCarry = (
                jnp.where(u_st == seg_ok, u_pred, u_curr),
                p_curr,
                phi_curr,
                prev_sn_grad,
                u_st,
                pres_steps,
            )
            if self.pressure_correctors > 1:

                def piso_body(_: Array, inner: _PisoCarry) -> _PisoCarry:
                    return self._run_piso_corrector(
                        inner,
                        u_sys_rel,
                        ddt_corr_raw,
                        alpha_p=alpha_p,
                        prepared_pressure=self.prepared_pressure,
                    )

                piso_carry = jax.lax.fori_loop(
                    0, self.pressure_correctors - 1, piso_body, piso_carry
                )
            piso_carry = self._run_piso_corrector(
                piso_carry,
                u_sys_rel,
                ddt_corr_raw,
                alpha_p=alpha_p,
                prepared_pressure=final_p_solver,
            )
            u_out, p_out, phi_out, sn_out, st_out, p_steps_out = piso_carry
            return (
                u_out,
                p_out,
                phi_out,
                sn_out,
                st_out,
                next_outer,
                mom_steps + u_it,
                p_steps_out,
            )

        return jax.lax.cond(status_curr == seg_ok, run_outer, lambda _: carry, None)

    def _validate_step_inputs(
        self,
        state: UnstructuredSegregatedStepState,
        dt: ArrayLike,
        viscosity: ArrayLike,
        body_force: ArrayLike | None,
        darcy_drag: ArrayLike | None,
        /,
    ) -> tuple[
        UnstructuredSegregatedStepState,
        Array,
        Array,
        Array | None,
        Array | None,
        Array,
        Array,
    ]:
        dtype = self.assembly_plan.template_operator.coefficients.dtype
        n_cells = self.assembly_plan.cell_count
        spatial_dim = self.operators.discretization.cell_dimension
        n_faces = self.assembly_plan.face_count
        _validate_step_state_shapes(state, n_cells, spatial_dim, n_faces)
        state_cast = _cast_step_state_dtype(state, dtype)
        dt_arr = _validate_runtime_dt(dt, dtype)
        nu_raw = _as_real_floating_allow_nonfinite(viscosity, "viscosity", dtype)
        nu_face = _normalize_viscosity_to_face(self.operators, nu_raw, "viscosity")
        body_raw = (
            None
            if body_force is None
            else _as_real_floating_allow_nonfinite(body_force, "body_force", dtype)
        )
        body_arr = _normalize_body_force(body_raw, n_cells, spatial_dim)
        drag_raw = (
            None
            if darcy_drag is None
            else _as_real_floating_allow_nonfinite(darcy_drag, "darcy_drag", dtype)
        )
        drag_arr = _normalize_darcy_drag(drag_raw, n_cells)
        zero = jnp.asarray(0.0, dtype=dtype)
        inputs_finite = (
            jnp.isfinite(state_cast.time)
            & jnp.all(jnp.isfinite(state_cast.velocity))
            & jnp.all(jnp.isfinite(state_cast.pressure))
            & jnp.all(jnp.isfinite(state_cast.face_flux))
            & jnp.all(jnp.isfinite(state_cast.previous_velocity))
            & jnp.all(jnp.isfinite(state_cast.previous_face_flux))
            & jnp.all(jnp.isfinite(state_cast.previous2_velocity))
            & jnp.all(jnp.isfinite(state_cast.previous2_face_flux))
            & jnp.isfinite(dt_arr)
            & jnp.all(jnp.isfinite(nu_raw))
            & jnp.all(jnp.isfinite(nu_face))
        )
        if body_arr is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(body_arr))
        if drag_arr is not None:
            inputs_finite = inputs_finite & jnp.all(jnp.isfinite(drag_arr))
        inputs_domain_valid = (
            (dt_arr > zero) & jnp.all(nu_raw >= zero) & jnp.all(nu_face >= zero)
        )
        return (
            state_cast,
            dt_arr,
            nu_face,
            body_arr,
            drag_arr,
            inputs_finite,
            inputs_domain_valid,
        )

    @checked
    def step(
        self,
        state: UnstructuredSegregatedStepState,
        dt: ArrayLike,
        viscosity: ArrayLike,
        *,
        body_force: ArrayLike | None = None,
        darcy_drag: ArrayLike | None = None,
    ) -> UnstructuredPIMPLEStepResult:
        """Advance one transient PISO/PIMPLE time step with rollback on failure."""
        (
            state_cast,
            dt_arr,
            nu_face,
            body_arr,
            drag_arr,
            inputs_finite,
            inputs_domain_valid,
        ) = self._validate_step_inputs(state, dt, viscosity, body_force, darcy_drag)
        dtype = dt_arr.dtype
        inputs_ok = inputs_finite & inputs_domain_valid
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        seg_nonfinite = _status_code(UnstructuredSegregatedStatus.NONFINITE)
        seg_rejected = _status_code(UnstructuredSegregatedStatus.STEP_REJECTED)
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        nan_s = jnp.asarray(jnp.nan, dtype=dtype)

        def run_step(_operand: None) -> UnstructuredPIMPLEStepResult:
            safe_dt = jnp.where(inputs_ok, dt_arr, jnp.asarray(1.0, dtype=dtype))
            safe_nu = jnp.where(inputs_ok, nu_face, jnp.ones_like(nu_face))
            safe_body = (
                None
                if body_arr is None
                else jnp.where(inputs_ok, body_arr, jnp.zeros_like(body_arr))
            )
            safe_drag = (
                None
                if drag_arr is None
                else jnp.where(inputs_ok, drag_arr, jnp.zeros_like(drag_arr))
            )
            ddt_corr_raw = self._compute_ddt_correction_raw(state_cast, safe_dt)
            init_sn = jnp.zeros((self.assembly_plan.boundary_face_count,), dtype=dtype)
            outer_carry: _OuterPimpleCarry = (
                state_cast.velocity,
                state_cast.pressure,
                state_cast.face_flux,
                init_sn,
                seg_ok,
                zero_i,
                zero_i,
                zero_i,
            )
            if self.outer_correctors > 1:

                def outer_body(_: Array, carry: _OuterPimpleCarry) -> _OuterPimpleCarry:
                    return self._run_outer_corrector(
                        carry,
                        state_cast,
                        safe_dt,
                        safe_nu,
                        ddt_corr_raw,
                        safe_body,
                        safe_drag,
                        is_final=False,
                    )

                outer_carry = jax.lax.fori_loop(
                    0, self.outer_correctors - 1, outer_body, outer_carry
                )
            u_fin, p_fin, phi_fin, _, st_fin, outer_iters, mom_steps, pres_steps = (
                self._run_outer_corrector(
                    outer_carry,
                    state_cast,
                    safe_dt,
                    safe_nu,
                    ddt_corr_raw,
                    safe_body,
                    safe_drag,
                    is_final=True,
                )
            )
            all_finite = (
                jnp.all(jnp.isfinite(u_fin))
                & jnp.all(jnp.isfinite(p_fin))
                & jnp.all(jnp.isfinite(phi_fin))
            )
            final_st = jnp.where(
                (st_fin == seg_ok) & (~all_finite), seg_nonfinite, st_fin
            )
            ok = final_st == seg_ok
            safe_phi = jnp.where(ok, phi_fin, jnp.zeros_like(state_cast.face_flux))
            _, max_co, mean_co = face_flux_courant_number(
                self.operators, safe_phi, safe_dt
            )
            cont_res = _continuity_residual(self.operators, safe_phi)
            next_state = _rotate_step_state(
                state_cast, ok, safe_dt, u_fin, p_fin, phi_fin
            )
            return UnstructuredPIMPLEStepResult(
                state=next_state,
                status=final_st,
                outer_iterations=outer_iters,
                continuity_residual=jnp.where(ok, cont_res, nan_s),
                max_courant=jnp.where(ok, max_co, nan_s),
                mean_courant=jnp.where(ok, mean_co, nan_s),
                momentum_linear_steps=mom_steps,
                pressure_linear_steps=pres_steps,
            )

        def reject_invalid(_operand: None) -> UnstructuredPIMPLEStepResult:
            return UnstructuredPIMPLEStepResult(
                state=state_cast,
                status=jnp.where(~inputs_finite, seg_nonfinite, seg_rejected),
                outer_iterations=zero_i,
                continuity_residual=nan_s,
                max_courant=nan_s,
                mean_courant=nan_s,
                momentum_linear_steps=zero_i,
                pressure_linear_steps=zero_i,
            )

        return jax.lax.cond(inputs_ok, run_step, reject_invalid, None)

    @checked
    def integrate(
        self,
        initial_state: UnstructuredSegregatedStepState,
        dt: ArrayLike,
        steps: int,
        viscosity: ArrayLike,
        *,
        body_force: ArrayLike | None = None,
        darcy_drag: ArrayLike | None = None,
        checkpointing: SegregatedCheckpointingKind = "step",
        block_size: int | None = None,
    ) -> UnstructuredPIMPLEStepResult:
        """Advance ``steps`` transient time steps using ``checkpointed_scan``."""
        step_count = _validate_positive_int(steps, "steps")
        ckpt = parse(checkpointing, SegregatedCheckpointingKind, "checkpointing")
        match ckpt:
            case "none":
                scan_mode: Literal["full", "step", "block"] = "full"
                resolved_block: int | None = None
            case "step":
                scan_mode = "step"
                resolved_block = None
            case "block":
                scan_mode = "block"
                resolved_block = (
                    max(1, math.isqrt(step_count))
                    if block_size is None
                    else _validate_positive_int(block_size, "block_size")
                )
            case _ as unreachable:
                assert_never(unreachable)
        if ckpt != "block" and block_size is not None:
            raise ValueError("block_size is valid only when checkpointing='block'.")

        dtype = self.assembly_plan.template_operator.coefficients.dtype
        init_state = _cast_step_state_dtype(initial_state, dtype)
        seg_ok = _status_code(UnstructuredSegregatedStatus.SUCCESS)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        init_carry: _IntegrateCarry = (
            init_state,
            seg_ok,
            zero_i,
            zero_f,
            zero_f,
            zero_f,
            zero_i,
            zero_i,
        )

        def scan_body(carry: _IntegrateCarry, _: Array) -> tuple[_IntegrateCarry, None]:
            st_state, st_code, outer_tot, _, _, _, mom_tot, pres_tot = carry

            def advance(_: None) -> _IntegrateCarry:
                res = self.step(
                    st_state,
                    dt,
                    viscosity,
                    body_force=body_force,
                    darcy_drag=darcy_drag,
                )
                return (
                    res.state,
                    res.status,
                    outer_tot + res.outer_iterations,
                    res.continuity_residual,
                    res.max_courant,
                    res.mean_courant,
                    mom_tot + res.momentum_linear_steps,
                    pres_tot + res.pressure_linear_steps,
                )

            next_carry = jax.lax.cond(st_code == seg_ok, advance, lambda _: carry, None)
            return next_carry, None

        xs = jnp.arange(step_count, dtype=jnp.int32)
        final_carry, _ = checkpointed_scan(
            scan_body,
            init_carry,
            xs,
            length=step_count,
            mode=scan_mode,
            block_size=resolved_block,
        )
        (
            final_state,
            final_status,
            outer_tot,
            cont_res,
            max_co,
            mean_co,
            mom_tot,
            pres_tot,
        ) = final_carry
        return UnstructuredPIMPLEStepResult(
            state=final_state,
            status=final_status,
            outer_iterations=outer_tot,
            continuity_residual=cont_res,
            max_courant=max_co,
            mean_courant=mean_co,
            momentum_linear_steps=mom_tot,
            pressure_linear_steps=pres_tot,
        )


__all__ = [
    "SegregatedCheckpointingKind",
    "SegregatedTemporalScheme",
    "UnstructuredPIMPLEPlan",
    "UnstructuredPIMPLEStepResult",
    "UnstructuredSIMPLEPlan",
    "UnstructuredSIMPLEResult",
    "UnstructuredScalarTransportPlan",
    "UnstructuredScalarTransportResult",
    "UnstructuredSegregatedStatus",
    "UnstructuredSegregatedStepState",
    "constrain_pressure_normal_gradient",
]
