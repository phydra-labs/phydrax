#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical 6-DOF grand hydrodynamic resistance and mobility solver ladder."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    combine_admissibility,
    domain_guard,
    reason_bits_where,
    safe_norm,
)
from .._dtype_names import inexact_result_type
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._polynomial._orthogonal import _gauss_legendre_host_table
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, integer
from ..geometry import (
    CompiledGeometry,
    DesignState,
    GeometryCapability,
    HelicalFilament,
    ParameterId,
    PreparedSurfaceDiscretization,
    VesselLumen,
)
from ..linalg import (
    DenseCholesky,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorProperties,
    solve,
    verify_dense_properties,
)
from ..operators.integral.layer_potential._confined_stokes3d import (
    AbstractStokesWallKernel3D,
    CircularTubeStokesWall3D,
    FreeSpaceStokesWall3D,
    PlaneWallBlakeKernel3D,
)
from ..operators.integral.layer_potential._regularized_stokes3d import (
    _DEFAULT_FORCE_SUM_BLOCK_DEPTH,
    _MAX_FORCE_SUM_BLOCK_DEPTH,
    BodyFrameMRSCache,
    force_sums,
    MRSFormulation,
    RegularizedStokesKernel3D,
    rigid_velocity_modes,
    rotate_block_matrix,
    rotate_resistance_6x6,
    wrench_projection,
)
from ..operators.integral.layer_potential._stokes_cdl3d import StokesCDLOperator3D
from ..typing import checked, ConvertibleToArray, Dim, Float64, parse, Scalar


type AnalyticalStokesShape = Literal["sphere", "spheroid"]
type RFTDragLaw = Literal["lighthill", "gray-hancock"]
type LubricationWall = (
    PlaneWallBlakeKernel3D | CircularTubeStokesWall3D | CompiledGeometry | VesselLumen
)

_HIGHEST = jax.lax.Precision.HIGHEST
_TWO_PI = 2.0 * math.pi


class _SpaceDim(Dim):
    """Three-dimensional Euclidean coordinate axis."""


class _SampleDim(Dim, minimum=1):
    """Filament centerline quadrature station axis."""


# ---------------------------------------------------------------------------
# Shared numeric validation, pose, rotation, and admissibility helpers
# ---------------------------------------------------------------------------


def _validate_real_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued.")
    return arr


def _validate_positive_scalar(value: ArrayLike, name: str, /) -> Array:
    arr = _validate_real_array(value, name).astype(jnp.float64)
    if arr.shape != ():
        raise ValueError(f"{name} must be a scalar.")
    if not isinstance(arr, jax.core.Tracer):
        val = float(arr)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    return arr


def _require_concrete_finite(arr: Array, name: str, /) -> None:
    if not isinstance(arr, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError(f"{name} must be finite.")


def _safe_unit_vectors(vectors: Array, /) -> Array:
    """Normalize along the last axis without 0/0 or sqrt(0) gradient singularities."""
    dtype = vectors.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    norms = safe_norm(vectors, axis=-1)
    valid = norms > zero
    safe_n = domain_guard(valid, norms, one)
    return jnp.where(valid[..., None], vectors / safe_n[..., None], zero)


def _validate_unit_vector3(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _validate_real_array(value, name).astype(jnp.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,).")
    if not isinstance(arr, jax.core.Tracer):
        if not bool(jnp.all(jnp.isfinite(arr))):
            raise ValueError(f"{name} must be finite.")
        norm_val = float(jnp.linalg.norm(arr))
        if not math.isfinite(norm_val) or norm_val <= 0.0:
            raise ValueError(f"{name} must have positive norm.")
    return _safe_unit_vectors(arr)


def _validate_symmetry_tolerance(tolerance: float, /) -> float:
    if isinstance(tolerance, bool):
        raise TypeError("symmetry_tolerance must be a real float, not bool.")
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("symmetry_tolerance must be finite and nonnegative.")
    return tol


def _quaternion_to_rotation_matrix(quat: Array, /) -> Array:
    """Convert scalar-first quaternion ``(w, x, y, z)`` to a ``(3, 3)`` matrix."""
    dtype = quat.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    q_norm = safe_norm(quat)
    valid = q_norm > zero
    safe_qn = domain_guard(valid, q_norm, one)
    identity_q = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    q = jnp.where(valid, quat / safe_qn, identity_q)
    w, x, y, z = q[0], q[1], q[2], q[3]
    row0 = jnp.stack(
        (one - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w))
    )
    row1 = jnp.stack(
        (two * (x * y + z * w), one - two * (x * x + z * z), two * (y * z - x * w))
    )
    row2 = jnp.stack(
        (two * (x * z - y * w), two * (y * z + x * w), one - two * (x * x + y * y))
    )
    return jnp.stack((row0, row1, row2), axis=0)


def _normalize_pose(
    position: ConvertibleToArray,
    orientation: ConvertibleToArray,
    base_dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, jnp.dtype]:
    pos_raw = _validate_real_array(position, "position")
    ori_raw = _validate_real_array(orientation, "orientation")
    if pos_raw.shape != (3,):
        raise ValueError("position must have shape (3,).")
    if ori_raw.shape not in ((3, 3), (4,)):
        raise ValueError(
            "orientation must be a (3, 3) rotation matrix or a (4,) unit quaternion."
        )
    dtype = inexact_result_type(jnp.result_type(base_dtype, pos_raw.dtype, ori_raw.dtype))
    pos = pos_raw.astype(dtype)
    rot = (
        ori_raw.astype(dtype)
        if ori_raw.shape == (3, 3)
        else _quaternion_to_rotation_matrix(ori_raw.astype(dtype))
    )
    return pos, rot, dtype


def _rotate_wrench_6(wrench_6: Array, rotation_3x3: Array, /) -> Array:
    """Rotate a ``(6,)`` wrench ``(F, tau)`` via ``diag(Q, Q)``."""
    force = jnp.matmul(rotation_3x3, wrench_6[:3], precision=_HIGHEST)
    torque = jnp.matmul(rotation_3x3, wrench_6[3:], precision=_HIGHEST)
    return jnp.concatenate((force, torque), axis=0)


def _evaluate_background_velocities(
    background_velocity_fn: Callable[[Array], Array],
    points_world: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Evaluate pointwise ``u_bg(x)`` on ``(N, 3)`` points via ``jax.vmap``."""
    velocities = jax.vmap(background_velocity_fn)(points_world)
    vel_arr = jnp.asarray(velocities, dtype=dtype)
    if vel_arr.shape != points_world.shape:
        raise ValueError(
            "background_velocity_fn must map shape (3,) to shape (3,); "
            f"evaluated batch had shape {vel_arr.shape} vs expected {points_world.shape}."
        )
    return vel_arr


def _scalar_admissibility_summary(
    header: AdmissibilityHeader,
    dtype: jnp.dtype,
    /,
) -> AdmissibilityHeader:
    """Reduce an array-shaped admissibility header to a scalar summary header."""
    min_margin = jnp.min(header.margin.astype(dtype))
    combined_bits = jnp.bitwise_or.reduce(header.reason_bits.reshape((-1,)))
    return AdmissibilityHeader(
        min_margin,
        combined_bits,
        header.model_id,
        header.evidence_id,
    )


def _build_resistance_admissibility(
    analysis: ResistanceMatrixAnalysis,
    *,
    symmetry_tolerance: float,
    linear_ok: Array,
    extra_admissibility: AdmissibilityHeader | None,
    model_id: str,
    evidence_id: str,
) -> AdmissibilityHeader:
    dtype = analysis.min_eigenvalue.dtype
    tol = jnp.asarray(symmetry_tolerance, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

    sym_ok = analysis.symmetry_defect <= tol
    base_ok = analysis.is_spd & linear_ok
    sym_margin = tol - analysis.symmetry_defect
    margin = jnp.where(
        analysis.finite,
        jnp.where(
            base_ok,
            analysis.min_eigenvalue,
            jnp.where(
                sym_ok,
                jnp.minimum(analysis.min_eigenvalue, -one),
                jnp.minimum(sym_margin, zero),
            ),
        ),
        neg_inf,
    )
    reasons = reason_bits_where(analysis.finite, AdmissibilityReason.NONFINITE) | (
        reason_bits_where(base_ok, AdmissibilityReason.OUTSIDE_SUPPORT)
    )
    base_header = AdmissibilityHeader(margin, reasons, model_id, evidence_id)
    if extra_admissibility is None:
        return base_header
    extra_scalar = _scalar_admissibility_summary(extra_admissibility, dtype)
    return combine_admissibility(
        (base_header, extra_scalar),
        model_id,
        evidence_id=evidence_id,
    )


def _skew_matrix3(vector: Array, /) -> Array:
    """Return ``[v]_x`` such that ``[v]_x u = v x u``."""
    z = jnp.zeros((), dtype=vector.dtype)
    vx, vy, vz = vector[0], vector[1], vector[2]
    row0 = jnp.stack((z, -vz, vy))
    row1 = jnp.stack((vz, z, -vx))
    row2 = jnp.stack((-vy, vx, z))
    return jnp.stack((row0, row1, row2), axis=0)


# ---------------------------------------------------------------------------
# Canonical resistance analysis and result containers
# ---------------------------------------------------------------------------


@final
class ResistanceMatrixAnalysis(StrictModule, NonTrainableState):
    """Spectral and symmetry audit of a grand resistance matrix (never mutating)."""

    symmetry_defect: Array
    min_eigenvalue: Array
    condition_number: Array
    is_spd: Array
    eigenvalues: Array
    finite: Array


def analyze_resistance_matrix(
    resistance: ArrayLike,
    /,
    *,
    symmetry_tolerance: float = 1.0e-2,
) -> ResistanceMatrixAnalysis:
    """Audit symmetry, eigenvalues, conditioning, and SPD status via ``phydrax.linalg``.

    Never modifies, symmetrizes, or clips the supplied resistance matrix.
    """
    tol_f = _validate_symmetry_tolerance(symmetry_tolerance)
    raw = _validate_real_array(resistance, "resistance")
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] == 0:
        raise ValueError("resistance must be a non-empty square 2-D matrix.")
    dtype = inexact_result_type(raw.dtype)
    mat = raw.astype(dtype)
    dim = mat.shape[0]

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tol = jnp.asarray(tol_f, dtype=dtype)

    finite = jnp.all(jnp.isfinite(mat))
    safe_mat = domain_guard(finite, mat, jnp.eye(dim, dtype=dtype))

    diff = safe_mat - jnp.swapaxes(safe_mat, -1, -2)
    asym_norm = safe_norm(diff.reshape((-1,)))
    mat_norm = safe_norm(safe_mat.reshape((-1,)))
    has_norm = mat_norm > zero
    safe_norm_val = domain_guard(has_norm, mat_norm, one)
    symmetry_defect = jnp.where(
        finite,
        jnp.where(has_norm, asym_norm / safe_norm_val, zero),
        inf,
    )

    evidence = verify_dense_properties(safe_mat)
    eigenvalues = evidence.eigenvalues.astype(dtype)
    min_eig = jnp.where(finite, jnp.min(eigenvalues), -inf)
    max_abs_eig = jnp.max(jnp.abs(eigenvalues))
    eig_pos = min_eig > zero
    safe_min_eig = domain_guard(eig_pos, min_eig, one)
    condition_number = jnp.where(finite & eig_pos, max_abs_eig / safe_min_eig, inf)
    is_spd = finite & (symmetry_defect <= tol) & eig_pos

    return ResistanceMatrixAnalysis(
        symmetry_defect=symmetry_defect,
        min_eigenvalue=min_eig,
        condition_number=condition_number,
        is_spd=is_spd,
        eigenvalues=jnp.where(finite, eigenvalues, -inf),
        finite=finite,
    )


@final
class GrandResistanceResult(StrictModule, NonTrainableState):
    """Canonical 6-DOF (or ``6B``-DOF multi-body) grand hydrodynamic resistance result."""

    resistance_6x6: Array
    background_wrench_6: Array
    reference_center: Array
    symmetry_defect: Array
    min_eigenvalue: Array
    condition_number: Array
    is_spd: Array
    includes_lubrication: bool = eqx.field(static=True)
    linear_result: LinearSolveResult | None
    admissibility: AdmissibilityHeader


class AbstractHydrodynamicResistancePlan(StrictModule, NonTrainableState):
    """Abstract plan evaluating low-Reynolds-number grand resistance and Faxen load."""

    __strict_abstract__ = True

    plan_id: eqx.AbstractVar[str]
    includes_lubrication: eqx.AbstractVar[bool]

    @abstractmethod
    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        """Evaluate world-frame resistance ``R`` and stationary background wrench ``W_bg``."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. AnalyticalStokesResistancePlan (sphere + exact Perrin/Jeffery spheroid)
# ---------------------------------------------------------------------------


def _spheroid_resistance_scalars(
    semi_axis_parallel: Array,
    semi_axis_perpendicular: Array,
    viscosity: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Exact Perrin/Jeffery translational and rotational drag for prolate/oblate spheroids.

    Returns ``(r_tt_par, r_tt_perp, r_rr_par, r_rr_perp)`` smoothly across ``a == b``.
    """
    dtype = semi_axis_parallel.dtype
    a = semi_axis_parallel
    b = semi_axis_perpendicular
    mu = viscosity

    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    six_pi = jnp.asarray(6.0 * math.pi, dtype=dtype)
    eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)
    small_tol = jnp.asarray(1.0e-4, dtype=dtype)
    safe_e = jnp.asarray(0.5, dtype=dtype)

    rel_diff = (a - b) / jnp.maximum(a, b)
    is_prolate = rel_diff > small_tol
    is_oblate = rel_diff < -small_tol

    # Prolate branch (a > b): e = sqrt(1 - (b/a)^2)
    e2_p = one - (b / a) * (b / a)
    e_p = jnp.sqrt(domain_guard(is_prolate, e2_p, safe_e * safe_e))
    e2_p_s = e_p * e_p
    e3_p = e2_p_s * e_p
    log_p = jnp.log((one + e_p) / (one - e_p))
    den_p_a = -two * e_p + (one + e2_p_s) * log_p
    xa_p = (jnp.asarray(8.0 / 3.0, dtype=dtype) * e3_p) / den_p_a
    ya_p = (jnp.asarray(16.0 / 3.0, dtype=dtype) * e3_p) / (
        two * e_p + (three * e2_p_s - one) * log_p
    )
    xc_p = (jnp.asarray(4.0 / 3.0, dtype=dtype) * e3_p * (one - e2_p_s)) / (
        two * e_p - (one - e2_p_s) * log_p
    )
    yc_p = (jnp.asarray(4.0 / 3.0, dtype=dtype) * e3_p * (two - e2_p_s)) / den_p_a
    r_tt_par_p = six_pi * mu * a * xa_p
    r_tt_perp_p = six_pi * mu * a * ya_p
    r_rr_par_p = eight_pi * mu * (a * a * a) * xc_p
    r_rr_perp_p = eight_pi * mu * (a * a * a) * yc_p

    # Oblate branch (a < b): e = sqrt(1 - (a/b)^2)
    e2_o = one - (a / b) * (a / b)
    e_o = jnp.sqrt(domain_guard(is_oblate, e2_o, safe_e * safe_e))
    e2_o_s = e_o * e_o
    e3_o = e2_o_s * e_o
    s_o = jnp.sqrt(one - e2_o_s)
    phi_o = jnp.arcsin(e_o)
    den_o_a = (two * e2_o_s - one) * phi_o + e_o * s_o
    xa_o = (jnp.asarray(4.0 / 3.0, dtype=dtype) * e3_o) / den_o_a
    ya_o = (jnp.asarray(8.0 / 3.0, dtype=dtype) * e3_o) / (
        (two * e2_o_s + one) * phi_o - e_o * s_o
    )
    xc_o = (jnp.asarray(2.0 / 3.0, dtype=dtype) * e3_o) / (phi_o - e_o * s_o)
    yc_o = (jnp.asarray(2.0 / 3.0, dtype=dtype) * e3_o * (two - e2_o_s)) / den_o_a
    r_tt_par_o = six_pi * mu * b * xa_o
    r_tt_perp_o = six_pi * mu * b * ya_o
    r_rr_par_o = eight_pi * mu * (b * b * b) * xc_o
    r_rr_perp_o = eight_pi * mu * (b * b * b) * yc_o

    # Near-spherical 2nd-order Taylor expansion in delta = (a - b) / b
    delta = (a - b) / b
    d2 = delta * delta
    r_tt_par_s = (
        six_pi
        * mu
        * b
        * (
            one
            + jnp.asarray(0.2, dtype=dtype) * delta
            + jnp.asarray(2.0 / 175.0, dtype=dtype) * d2
        )
    )
    r_tt_perp_s = (
        six_pi
        * mu
        * b
        * (
            one
            + jnp.asarray(0.4, dtype=dtype) * delta
            - jnp.asarray(9.0 / 350.0, dtype=dtype) * d2
        )
    )
    r_rr_par_s = (
        eight_pi
        * mu
        * (b * b * b)
        * (
            one
            + jnp.asarray(0.6, dtype=dtype) * delta
            + jnp.asarray(3.0 / 175.0, dtype=dtype) * d2
        )
    )
    r_rr_perp_s = (
        eight_pi
        * mu
        * (b * b * b)
        * (
            one
            + jnp.asarray(1.2, dtype=dtype) * delta
            + jnp.asarray(249.0 / 350.0, dtype=dtype) * d2
        )
    )
    del four

    r_tt_par = jnp.where(
        is_prolate, r_tt_par_p, jnp.where(is_oblate, r_tt_par_o, r_tt_par_s)
    )
    r_tt_perp = jnp.where(
        is_prolate, r_tt_perp_p, jnp.where(is_oblate, r_tt_perp_o, r_tt_perp_s)
    )
    r_rr_par = jnp.where(
        is_prolate, r_rr_par_p, jnp.where(is_oblate, r_rr_par_o, r_rr_par_s)
    )
    r_rr_perp = jnp.where(
        is_prolate, r_rr_perp_p, jnp.where(is_oblate, r_rr_perp_o, r_rr_perp_s)
    )
    return r_tt_par, r_tt_perp, r_rr_par, r_rr_perp


def _analytical_faxen_wrench(
    background_velocity_fn: Callable[[Array], Array],
    position: Array,
    r_tt: Array,
    r_rr: Array,
    r_rr_perp: Array,
    axis_world: Array,
    semi_axis_parallel: Array,
    semi_axis_perpendicular: Array,
    /,
) -> Array:
    """Exact Faxen force and Jeffery torque in an arbitrary Stokes background flow."""
    dtype = position.dtype
    u_val = jnp.asarray(background_velocity_fn(position), dtype=dtype)
    if u_val.shape != (3,):
        raise ValueError("background_velocity_fn must map shape (3,) to shape (3,).")

    def _u_typed(point: Array) -> Array:
        return jnp.asarray(background_velocity_fn(point), dtype=dtype)

    jac = jax.jacfwd(_u_typed)(position)
    hess = jax.jacfwd(jax.jacfwd(_u_typed))(position)

    a2 = semi_axis_parallel * semi_axis_parallel
    b2 = semi_axis_perpendicular * semi_axis_perpendicular
    eye3 = jnp.eye(3, dtype=dtype)
    faxen_tensor = b2 * eye3 + (a2 - b2) * jnp.outer(axis_world, axis_world)
    faxen_corr = jnp.asarray(1.0 / 6.0, dtype=dtype) * ein.contract(
        "jk,ijk->i",
        faxen_tensor,
        hess,
        use_blas=False,
        precision=_HIGHEST,
    )
    force_bg = jnp.matmul(r_tt, u_val + faxen_corr, precision=_HIGHEST)

    half = jnp.asarray(0.5, dtype=dtype)
    omega_bg = half * jnp.stack(
        (jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1])
    )
    rate_of_strain = half * (jac + jnp.swapaxes(jac, -1, -2))
    jeffery_coeff = (a2 - b2) / (a2 + b2)
    e_dot_d = jnp.matmul(rate_of_strain, axis_world, precision=_HIGHEST)
    jeffery_torque = (jeffery_coeff * r_rr_perp) * jnp.cross(axis_world, e_dot_d)
    torque_bg = jnp.matmul(r_rr, omega_bg, precision=_HIGHEST) + jeffery_torque
    return jnp.concatenate((force_bg, torque_bg), axis=0)


@final
class AnalyticalStokesResistancePlan(AbstractHydrodynamicResistancePlan):
    """Exact closed-form 6x6 Stokes resistance + Faxen/Jeffery load for spheres/spheroids."""

    __strict_contract__ = True

    shape: AnalyticalStokesShape = eqx.field(static=True)
    viscosity: Float64[Scalar]
    semi_axis_parallel: Float64[Scalar]
    semi_axis_perpendicular: Float64[Scalar]
    symmetry_axis_body: Float64[_SpaceDim]
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    def __init__(
        self,
        shape: AnalyticalStokesShape,
        *,
        viscosity: ArrayLike,
        radius: ArrayLike | None = None,
        semi_axis_parallel: ArrayLike | None = None,
        semi_axis_perpendicular: ArrayLike | None = None,
        symmetry_axis_body: ConvertibleToArray = (0.0, 0.0, 1.0),
        plan_id: str | None = None,
    ) -> None:
        shape_ = parse(shape, AnalyticalStokesShape, "shape")
        mu = _validate_positive_scalar(viscosity, "viscosity")
        axis = _validate_unit_vector3(symmetry_axis_body, "symmetry_axis_body")

        match shape_:
            case "sphere":
                if radius is None:
                    raise ValueError("shape='sphere' requires a positive radius.")
                if semi_axis_parallel is not None or semi_axis_perpendicular is not None:
                    raise ValueError(
                        "shape='sphere' accepts radius only, not semi_axis_* parameters."
                    )
                a = _validate_positive_scalar(radius, "radius")
                b = a
            case "spheroid":
                if radius is not None:
                    raise ValueError(
                        "shape='spheroid' requires semi_axis_parallel and semi_axis_perpendicular, not radius."
                    )
                if semi_axis_parallel is None or semi_axis_perpendicular is None:
                    raise ValueError(
                        "shape='spheroid' requires both semi_axis_parallel and semi_axis_perpendicular."
                    )
                a = _validate_positive_scalar(semi_axis_parallel, "semi_axis_parallel")
                b = _validate_positive_scalar(
                    semi_axis_perpendicular, "semi_axis_perpendicular"
                )
            case _:
                assert_never(shape_)

        generated = canonical_fingerprint(
            {
                "kind": "analytical-stokes-resistance-plan",
                "shape": shape_,
                "viscosity": array_tree_fingerprint(mu),
                "semi_axis_parallel": array_tree_fingerprint(a),
                "semi_axis_perpendicular": array_tree_fingerprint(b),
                "symmetry_axis_body": array_tree_fingerprint(axis),
            }
        )
        self.shape = shape_
        self.viscosity = mu
        self.semi_axis_parallel = a
        self.semi_axis_perpendicular = b
        self.symmetry_axis_body = axis
        self.includes_lubrication = False
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @property
    def radius(self) -> Array:
        """Primary semi-axis (exact radius for ``shape='sphere'``)."""
        return self.semi_axis_parallel

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        del geometry
        pos, rot, dtype = _normalize_pose(position, orientation, self.viscosity.dtype)
        mu = self.viscosity.astype(dtype)
        a = self.semi_axis_parallel.astype(dtype)
        b = self.semi_axis_perpendicular.astype(dtype)
        axis_body = self.symmetry_axis_body.astype(dtype)
        eye3 = jnp.eye(3, dtype=dtype)
        zero3 = jnp.zeros((3, 3), dtype=dtype)

        match self.shape:
            case "sphere":
                r_t = jnp.asarray(6.0 * math.pi, dtype=dtype) * mu * a
                r_r = jnp.asarray(8.0 * math.pi, dtype=dtype) * mu * (a * a * a)
                r_tt_body = r_t * eye3
                r_rr_body = r_r * eye3
                r_rr_perp = r_r
            case "spheroid":
                r_tt_par, r_tt_perp, r_rr_par, r_rr_perp = _spheroid_resistance_scalars(
                    a, b, mu
                )
                proj_axis = jnp.outer(axis_body, axis_body)
                r_tt_body = r_tt_perp * eye3 + (r_tt_par - r_tt_perp) * proj_axis
                r_rr_body = r_rr_perp * eye3 + (r_rr_par - r_rr_perp) * proj_axis
            case _:
                assert_never(self.shape)

        top = jnp.concatenate((r_tt_body, zero3), axis=1)
        bot = jnp.concatenate((zero3, r_rr_body), axis=1)
        r_body = jnp.concatenate((top, bot), axis=0)
        r_world = rotate_resistance_6x6(r_body, rot)

        if background_velocity_fn is None:
            bg_wrench = jnp.zeros((6,), dtype=dtype)
        else:
            axis_world = jnp.matmul(rot, axis_body, precision=_HIGHEST)
            bg_wrench = _analytical_faxen_wrench(
                background_velocity_fn,
                pos,
                r_world[:3, :3],
                r_world[3:, 3:],
                r_rr_perp,
                axis_world,
                a,
                b,
            )

        analysis = analyze_resistance_matrix(r_world)
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=1.0e-2,
            linear_ok=jnp.asarray(True, dtype=jnp.bool_),
            extra_admissibility=None,
            model_id=self.plan_id,
            evidence_id="analytical-stokes-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=pos,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=None,
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 2 & 3. ResistiveForceTheoryPlan and SlenderBodyTheoryPlan
# ---------------------------------------------------------------------------


def _validate_centerline_geometry(
    points: ConvertibleToArray,
    tangents: ConvertibleToArray,
    ds_weights: ConvertibleToArray,
    reference_center: ConvertibleToArray,
    /,
) -> tuple[Array, Array, Array, Array]:
    pts = _validate_real_array(points, "centerline_points_body").astype(jnp.float64)
    tans = _validate_real_array(tangents, "centerline_tangents_body").astype(jnp.float64)
    wts = _validate_real_array(ds_weights, "ds_weights").astype(jnp.float64)
    center = _validate_real_array(reference_center, "reference_center_body").astype(
        jnp.float64
    )
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError("centerline_points_body must have shape (S, 3) with S >= 1.")
    if tans.shape != pts.shape:
        raise ValueError(
            "centerline_tangents_body must match centerline_points_body shape."
        )
    if wts.shape != (pts.shape[0],):
        raise ValueError("ds_weights must have shape (S,).")
    if center.shape != (3,):
        raise ValueError("reference_center_body must have shape (3,).")

    _require_concrete_finite(pts, "centerline_points_body")
    _require_concrete_finite(tans, "centerline_tangents_body")
    _require_concrete_finite(wts, "ds_weights")
    if not isinstance(wts, jax.core.Tracer) and not bool(jnp.all(wts > 0.0)):
        raise ValueError("ds_weights must be finite and strictly positive.")
    _require_concrete_finite(center, "reference_center_body")

    t_norms = safe_norm(tans)
    if not isinstance(t_norms, jax.core.Tracer) and not bool(jnp.all(t_norms > 0.0)):
        raise ValueError("centerline_tangents_body must have nonzero norms.")
    unit_tans = _safe_unit_vectors(tans)
    return pts, unit_tans, wts, center


def _sample_helical_filament_centerline(
    filament: HelicalFilament,
    num_samples: int,
    state: DesignState | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    count = integer(num_samples, "num_samples")
    if count < 2:
        raise ValueError("num_samples must be at least 2.")
    design_state = filament.compile().state if state is None else state
    nodes_h, weights_h = _gauss_legendre_host_table(count)
    s_frac = jnp.asarray(0.5 * (nodes_h + 1.0), dtype=jnp.float64)
    w_frac = jnp.asarray(0.5 * weights_h, dtype=jnp.float64)
    positions, tangents, _, _ = filament.centerline_frames(design_state, s_frac)

    schema = design_state.schema
    rh = design_state.values[
        schema.index(ParameterId(filament.feature_id, "helix_radius"))
    ]
    pitch = design_state.values[schema.index(ParameterId(filament.feature_id, "pitch"))]
    turns = design_state.values[schema.index(ParameterId(filament.feature_id, "turns"))]
    rw = design_state.values[
        schema.index(ParameterId(filament.feature_id, "wire_radius"))
    ]
    center = design_state.values[schema.index(ParameterId(filament.feature_id, "center"))]

    b = pitch / jnp.asarray(_TWO_PI, dtype=jnp.float64)
    turn_arc = jnp.asarray(_TWO_PI, dtype=jnp.float64) * jnp.sqrt(rh * rh + b * b)
    total_arc = turns * turn_arc
    ds_weights = w_frac * total_arc
    return positions, tangents, ds_weights, center, rw, turn_arc, pitch


@final
class ResistiveForceTheoryPlan(AbstractHydrodynamicResistancePlan):
    """Local anisotropic Resistive Force Theory (Gray-Hancock / Lighthill) plan."""

    __strict_contract__ = True

    xi_parallel: Float64[Scalar]
    xi_perp: Float64[Scalar]
    centerline_points_body: Float64[_SampleDim, _SpaceDim]
    centerline_tangents_body: Float64[_SampleDim, _SpaceDim]
    ds_weights: Float64[_SampleDim]
    reference_center_body: Float64[_SpaceDim]
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    def __init__(
        self,
        xi_parallel: ArrayLike,
        xi_perp: ArrayLike,
        centerline_points_body: ArrayLike,
        centerline_tangents_body: ArrayLike,
        ds_weights: ArrayLike,
        *,
        reference_center_body: ConvertibleToArray = (0.0, 0.0, 0.0),
        plan_id: str | None = None,
    ) -> None:
        xi_par = _validate_positive_scalar(xi_parallel, "xi_parallel")
        xi_n = _validate_positive_scalar(xi_perp, "xi_perp")
        pts, tans, wts, center = _validate_centerline_geometry(
            centerline_points_body,
            centerline_tangents_body,
            ds_weights,
            reference_center_body,
        )
        generated = canonical_fingerprint(
            {
                "kind": "resistive-force-theory-plan",
                "xi_parallel": array_tree_fingerprint(xi_par),
                "xi_perp": array_tree_fingerprint(xi_n),
                "points": array_tree_fingerprint(pts),
                "tangents": array_tree_fingerprint(tans),
                "ds_weights": array_tree_fingerprint(wts),
                "reference_center_body": array_tree_fingerprint(center),
            }
        )
        self.xi_parallel = xi_par
        self.xi_perp = xi_n
        self.centerline_points_body = pts
        self.centerline_tangents_body = tans
        self.ds_weights = wts
        self.reference_center_body = center
        self.includes_lubrication = False
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @classmethod
    @checked
    def from_helical_filament(
        cls,
        filament: HelicalFilament,
        viscosity: ArrayLike,
        /,
        *,
        num_samples: int = 128,
        drag_law: RFTDragLaw = "lighthill",
        state: DesignState | None = None,
    ) -> ResistiveForceTheoryPlan:
        """Build RFT plan directly from a ``HelicalFilament`` using Lighthill or Gray-Hancock."""
        law = parse(drag_law, RFTDragLaw, "drag_law")
        mu = _validate_positive_scalar(viscosity, "viscosity")
        pts, tans, ds_w, center, rw, turn_arc, pitch = (
            _sample_helical_filament_centerline(filament, num_samples, state)
        )
        two_pi = jnp.asarray(_TWO_PI, dtype=jnp.float64)
        four_pi = jnp.asarray(4.0 * math.pi, dtype=jnp.float64)
        match law:
            case "lighthill":
                # Lighthill (1976): q = 0.09 * Lambda_arc -> ln(2 q / r_w) = ln(0.18 * Lambda_arc / r_w)
                ratio = jnp.asarray(0.18, dtype=jnp.float64) * turn_arc / rw
                log_arg = jnp.log(ratio)
                denom_par = log_arg
                denom_perp = log_arg + jnp.asarray(0.5, dtype=jnp.float64)
            case "gray-hancock":
                # Gray-Hancock (1955): ln(2 * pitch / r_w) +/- 1/2
                log_arg = jnp.log(jnp.asarray(2.0, dtype=jnp.float64) * pitch / rw)
                denom_par = log_arg - jnp.asarray(0.5, dtype=jnp.float64)
                denom_perp = log_arg + jnp.asarray(0.5, dtype=jnp.float64)
            case _:
                assert_never(law)

        if not isinstance(denom_par, jax.core.Tracer) and float(denom_par) <= 0.0:
            raise ValueError(
                f"HelicalFilament is too thick for {law!r} RFT asymptotics "
                f"(parallel log denominator = {float(denom_par):.4g} <= 0)."
            )
        xi_par = two_pi * mu / denom_par
        xi_perp = four_pi * mu / denom_perp
        return cls(
            xi_par,
            xi_perp,
            pts,
            tans,
            ds_w,
            reference_center_body=center,
        )

    def distributed_drag_density(
        self,
        positions_world: ArrayLike,
        tangents_world: ArrayLike,
        velocities_world: ArrayLike,
        background_velocities: ArrayLike | None = None,
    ) -> Array:
        """Return hydrodynamic drag force per unit length ``(S, 3)`` on a flexible filament.

        Exerted by the fluid on the filament: ``f_drag = C(t) @ (u_bg - v)``.
        """
        pos_raw = _validate_real_array(positions_world, "positions_world")
        tan_raw = _validate_real_array(tangents_world, "tangents_world")
        vel_raw = _validate_real_array(velocities_world, "velocities_world")
        if pos_raw.ndim != 2 or pos_raw.shape[1] != 3 or pos_raw.shape[0] < 1:
            raise ValueError("positions_world must have shape (S, 3) with S >= 1.")
        if tan_raw.shape != pos_raw.shape or vel_raw.shape != pos_raw.shape:
            raise ValueError(
                "tangents_world and velocities_world must match positions_world shape (S, 3)."
            )

        if background_velocities is None:
            dtype = inexact_result_type(
                jnp.result_type(
                    self.xi_parallel.dtype,
                    pos_raw.dtype,
                    tan_raw.dtype,
                    vel_raw.dtype,
                )
            )
            rel_vel = -vel_raw.astype(dtype)
        else:
            bg_raw = _validate_real_array(background_velocities, "background_velocities")
            if bg_raw.shape != pos_raw.shape:
                raise ValueError(
                    "background_velocities must match positions_world shape (S, 3)."
                )
            dtype = inexact_result_type(
                jnp.result_type(
                    self.xi_parallel.dtype,
                    pos_raw.dtype,
                    tan_raw.dtype,
                    vel_raw.dtype,
                    bg_raw.dtype,
                )
            )
            rel_vel = bg_raw.astype(dtype) - vel_raw.astype(dtype)

        tans = tan_raw.astype(dtype)
        t_unit = _safe_unit_vectors(tans)
        xi_par = self.xi_parallel.astype(dtype)
        xi_n = self.xi_perp.astype(dtype)
        par_proj = jnp.sum(rel_vel * t_unit, axis=-1, keepdims=True) * t_unit
        return xi_n * rel_vel + (xi_par - xi_n) * par_proj

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        del geometry
        pos, rot, dtype = _normalize_pose(position, orientation, self.xi_parallel.dtype)
        pts_b = self.centerline_points_body.astype(dtype)
        tans_b = self.centerline_tangents_body.astype(dtype)
        wts = self.ds_weights.astype(dtype)
        ref_b = self.reference_center_body.astype(dtype)
        xi_par = self.xi_parallel.astype(dtype)
        xi_n = self.xi_perp.astype(dtype)

        rot_t = jnp.swapaxes(rot, -1, -2)
        rel_world = jnp.matmul(pts_b - ref_b[None, :], rot_t, precision=_HIGHEST)
        pts_world = pos[None, :] + rel_world
        t_world = jnp.matmul(tans_b, rot_t, precision=_HIGHEST)

        eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
        c_mats = xi_n * eye3 + (xi_par - xi_n) * (
            t_world[:, :, None] * t_world[:, None, :]
        )
        modes = rigid_velocity_modes(pts_world, pos).reshape((pts_world.shape[0], 3, 6))
        c_modes = ein.contract(
            "sij,sjk->sik",
            c_mats,
            modes,
            use_blas=False,
            precision=_HIGHEST,
        )
        r_world = ein.contract(
            "s,sia,sib->ab",
            wts,
            modes,
            c_modes,
            use_blas=False,
            precision=_HIGHEST,
        )

        if background_velocity_fn is None:
            bg_wrench = jnp.zeros((6,), dtype=dtype)
        else:
            u_bg = _evaluate_background_velocities(
                background_velocity_fn, pts_world, dtype
            )
            c_u = ein.contract(
                "sij,sj->si",
                c_mats,
                u_bg,
                use_blas=False,
                precision=_HIGHEST,
            )
            bg_wrench = ein.contract(
                "s,sia,si->a",
                wts,
                modes,
                c_u,
                use_blas=False,
                precision=_HIGHEST,
            )

        analysis = analyze_resistance_matrix(r_world)
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=1.0e-2,
            linear_ok=jnp.asarray(True, dtype=jnp.bool_),
            extra_admissibility=None,
            model_id=self.plan_id,
            evidence_id="rft-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=pos,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=None,
            admissibility=admissibility,
        )


@final
class SlenderBodyTheoryPlan(AbstractHydrodynamicResistancePlan):
    """Non-local regularized Lighthill/Cortez slender-body centerline resistance plan."""

    __strict_contract__ = True

    viscosity: Float64[Scalar]
    wire_radius: Float64[Scalar]
    regularization_ratio: Float64[Scalar]
    centerline_points_body: Float64[_SampleDim, _SpaceDim]
    centerline_tangents_body: Float64[_SampleDim, _SpaceDim]
    ds_weights: Float64[_SampleDim]
    reference_center_body: Float64[_SpaceDim]
    symmetry_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    def __init__(
        self,
        viscosity: ArrayLike,
        wire_radius: ArrayLike,
        centerline_points_body: ArrayLike,
        centerline_tangents_body: ArrayLike,
        ds_weights: ArrayLike,
        *,
        reference_center_body: ConvertibleToArray = (0.0, 0.0, 0.0),
        regularization_ratio: ArrayLike = math.e,
        symmetry_tolerance: float = 1.0e-2,
        plan_id: str | None = None,
    ) -> None:
        mu = _validate_positive_scalar(viscosity, "viscosity")
        rw = _validate_positive_scalar(wire_radius, "wire_radius")
        reg_ratio = _validate_positive_scalar(
            regularization_ratio, "regularization_ratio"
        )
        min_ratio = math.sqrt(math.e)
        if not isinstance(reg_ratio, jax.core.Tracer) and float(reg_ratio) <= min_ratio:
            raise ValueError(
                f"regularization_ratio must exceed sqrt(e) ~= {min_ratio:.4f} so the "
                "second-kind local Lighthill-Cortez operator stays strictly SPD."
            )
        pts, tans, wts, center = _validate_centerline_geometry(
            centerline_points_body,
            centerline_tangents_body,
            ds_weights,
            reference_center_body,
        )
        sym_tol = _validate_symmetry_tolerance(symmetry_tolerance)
        generated = canonical_fingerprint(
            {
                "kind": "slender-body-theory-plan",
                "viscosity": array_tree_fingerprint(mu),
                "wire_radius": array_tree_fingerprint(rw),
                "regularization_ratio": array_tree_fingerprint(reg_ratio),
                "points": array_tree_fingerprint(pts),
                "tangents": array_tree_fingerprint(tans),
                "ds_weights": array_tree_fingerprint(wts),
                "reference_center_body": array_tree_fingerprint(center),
            }
        )
        self.viscosity = mu
        self.wire_radius = rw
        self.regularization_ratio = reg_ratio
        self.centerline_points_body = pts
        self.centerline_tangents_body = tans
        self.ds_weights = wts
        self.reference_center_body = center
        self.symmetry_tolerance = sym_tol
        self.includes_lubrication = False
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @classmethod
    @checked
    def from_helical_filament(
        cls,
        filament: HelicalFilament,
        viscosity: ArrayLike,
        /,
        *,
        num_samples: int = 64,
        regularization_ratio: ArrayLike = math.e,
        symmetry_tolerance: float = 1.0e-2,
        state: DesignState | None = None,
    ) -> SlenderBodyTheoryPlan:
        """Build a regularized slender-body plan directly from a ``HelicalFilament``."""
        pts, tans, ds_w, center, rw, _, _ = _sample_helical_filament_centerline(
            filament, num_samples, state
        )
        return cls(
            viscosity,
            rw,
            pts,
            tans,
            ds_w,
            reference_center_body=center,
            regularization_ratio=regularization_ratio,
            symmetry_tolerance=symmetry_tolerance,
        )

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        del geometry
        pos, rot, dtype = _normalize_pose(position, orientation, self.viscosity.dtype)
        mu = self.viscosity.astype(dtype)
        rw = self.wire_radius.astype(dtype)
        reg = self.regularization_ratio.astype(dtype)
        pts_b = self.centerline_points_body.astype(dtype)
        tans_b = self.centerline_tangents_body.astype(dtype)
        wts = self.ds_weights.astype(dtype)
        ref_b = self.reference_center_body.astype(dtype)
        num_s = pts_b.shape[0]

        eps = reg * rw
        kernel = RegularizedStokesKernel3D(mu, eps)
        s_blocks = kernel.stokeslet(pts_b, pts_b).astype(dtype)
        d_blocks = kernel.potential_dipole(pts_b, pts_b).astype(dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        k_blocks = s_blocks + (half * rw * rw) * d_blocks
        a_nl = jnp.transpose(
            k_blocks * wts[None, :, None, None],
            (0, 2, 1, 3),
        ).reshape((3 * num_s, 3 * num_s))

        # Exact matched local operator: (2 ln(eps/a) - 1 + (a/eps)^2) / (8 pi mu) * (I + t t^T)
        two = jnp.asarray(2.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)
        c_loc = (two * jnp.log(reg) - one + one / (reg * reg)) / (eight_pi * mu)
        eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
        local_blocks = c_loc * (eye3 + tans_b[:, :, None] * tans_b[:, None, :])
        diag_idx = jnp.arange(num_s, dtype=jnp.int32)
        a_body_blocks = a_nl.reshape((num_s, 3, num_s, 3))
        a_body_blocks = a_body_blocks.at[diag_idx, :, diag_idx, :].add(local_blocks)
        a_body = a_body_blocks.reshape((3 * num_s, 3 * num_s))

        modes_b = rigid_velocity_modes(pts_b, ref_b)
        wrench_b = wrench_projection(pts_b, wts, ref_b)
        if background_velocity_fn is None:
            rhs = modes_b
        else:
            rot_t = jnp.swapaxes(rot, -1, -2)
            pts_world = pos[None, :] + jnp.matmul(
                pts_b - ref_b[None, :], rot_t, precision=_HIGHEST
            )
            u_bg_world = _evaluate_background_velocities(
                background_velocity_fn, pts_world, dtype
            )
            u_bg_body = jnp.matmul(u_bg_world, rot, precision=_HIGHEST).reshape(
                (3 * num_s, 1)
            )
            rhs = jnp.concatenate((modes_b, u_bg_body), axis=1)

        policy = LinearSolvePolicy(
            DenseLU(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        )
        solve_res = solve(
            LinearSystem(
                DenseLinearOperator(a_body), problem_id=f"sbt-{self.plan_id[:16]}"
            ),
            rhs,
            policy=policy,
        )
        solved = jnp.asarray(solve_res.value, dtype=dtype)
        projected = force_sums(wrench_b, solved)
        r_world = rotate_resistance_6x6(projected[:, :6], rot)
        bg_wrench = (
            jnp.zeros((6,), dtype=dtype)
            if background_velocity_fn is None
            else _rotate_wrench_6(projected[:, 6], rot)
        )

        analysis = analyze_resistance_matrix(
            r_world, symmetry_tolerance=self.symmetry_tolerance
        )
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=self.symmetry_tolerance,
            linear_ok=jnp.all(solve_res.successful),
            extra_admissibility=None,
            model_id=self.plan_id,
            evidence_id="sbt-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=pos,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=solve_res,
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 4. MRSHydrodynamicResistancePlan (cached free-space + Blake/Tube walls)
# ---------------------------------------------------------------------------


@final
class MRSHydrodynamicResistancePlan(AbstractHydrodynamicResistancePlan):
    """Method of Regularized Stokeslets grand resistance plan (free-space & confined)."""

    __strict_contract__ = True

    geometry: CompiledGeometry
    discretization: PreparedSurfaceDiscretization
    viscosity: Float64[Scalar]
    blob_ratio: Float64[Scalar]
    wall: AbstractStokesWallKernel3D
    wall_refinement: int = eqx.field(static=True)
    formulation: MRSFormulation = eqx.field(static=True)
    symmetry_tolerance: float = eqx.field(static=True)
    block_depth: int = eqx.field(static=True)
    body_cache: BodyFrameMRSCache
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        geometry: CompiledGeometry,
        discretization: PreparedSurfaceDiscretization,
        /,
        *,
        viscosity: ArrayLike,
        blob_ratio: ArrayLike = 0.25,
        wall: AbstractStokesWallKernel3D | None = None,
        wall_refinement: int = 1,
        formulation: MRSFormulation = "separated-quadrature",
        symmetry_tolerance: float = 1.0e-2,
        reference_center_body: ConvertibleToArray = (0.0, 0.0, 0.0),
        block_depth: int = _DEFAULT_FORCE_SUM_BLOCK_DEPTH,
        plan_id: str | None = None,
    ) -> None:
        wall_ = FreeSpaceStokesWall3D() if wall is None else wall
        w_ref = integer(wall_refinement, "wall_refinement")
        if w_ref != 1 and w_ref != 2:
            raise ValueError(
                "wall_refinement must be 1 (centroid) or 2 (cell-quadrature)."
            )
        formulation_ = parse(formulation, MRSFormulation, "formulation")
        sym_tol = _validate_symmetry_tolerance(symmetry_tolerance)
        depth = integer(block_depth, "block_depth")
        if depth < 1 or depth > _MAX_FORCE_SUM_BLOCK_DEPTH:
            raise ValueError(
                f"block_depth must lie in [1, {_MAX_FORCE_SUM_BLOCK_DEPTH}]; got {depth}."
            )

        mu = _validate_positive_scalar(viscosity, "viscosity")
        ratio = _validate_positive_scalar(blob_ratio, "blob_ratio")
        body_cache = BodyFrameMRSCache(
            geometry,
            discretization,
            viscosity=mu,
            blob_ratio=ratio,
            formulation=formulation_,
            reference_center_body=reference_center_body,
            block_depth=depth,
        )
        generated = canonical_fingerprint(
            {
                "kind": "mrs-hydrodynamic-resistance-plan",
                "cache": body_cache.cache_id,
                "wall": wall_.wall_id,
                "wall_refinement": w_ref,
                "symmetry_tolerance": sym_tol,
            }
        )
        self.geometry = geometry
        self.discretization = discretization
        self.viscosity = mu
        self.blob_ratio = ratio
        self.wall = wall_
        self.wall_refinement = w_ref
        self.formulation = formulation_
        self.symmetry_tolerance = sym_tol
        self.block_depth = depth
        self.body_cache = body_cache
        self.includes_lubrication = False
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def _evaluate_free_space_with_background(
        self,
        pos: Array,
        rot: Array,
        dtype: jnp.dtype,
        cached_free_matrix: Array,
        force_points_body: Array,
        cell_centroids_body: Array,
        cell_areas: Array,
        ref_center_body: Array,
        background_velocity_fn: Callable[[Array], Array],
        /,
    ) -> tuple[Array, Array, LinearSolveResult]:
        n_nodes = force_points_body.shape[0]
        rot_t = jnp.swapaxes(rot, -1, -2)
        force_pts_world = pos[None, :] + jnp.matmul(
            force_points_body - ref_center_body[None, :],
            rot_t,
            precision=_HIGHEST,
        )
        u_bg_world = _evaluate_background_velocities(
            background_velocity_fn, force_pts_world, dtype
        )
        u_bg_body = jnp.matmul(u_bg_world, rot, precision=_HIGHEST).reshape(
            (3 * n_nodes, 1)
        )
        modes_b = rigid_velocity_modes(force_points_body, ref_center_body)
        rhs = jnp.concatenate((modes_b, u_bg_body), axis=1)

        match self.formulation:
            case "point-force":
                wrench_b = modes_b
                props = OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_definite": "construction",
                    },
                )
                op = DenseLinearOperator(
                    cached_free_matrix.astype(dtype), properties=props
                )
                policy = LinearSolvePolicy(
                    DenseCholesky(),
                    differentiation=DifferentiationPolicy("mathematical"),
                    derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
                    failure=FailurePolicy("status"),
                )
            case "separated-quadrature":
                wrench_b = wrench_projection(
                    cell_centroids_body, cell_areas, ref_center_body
                )
                op = DenseLinearOperator(cached_free_matrix.astype(dtype))
                policy = LinearSolvePolicy(
                    DenseLU(),
                    differentiation=DifferentiationPolicy("mathematical"),
                    derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
                    failure=FailurePolicy("status"),
                )
            case _:
                assert_never(self.formulation)

        solve_res = solve(
            LinearSystem(op, problem_id=f"mrs-free-bg-{self.plan_id[:16]}"),
            rhs,
            policy=policy,
        )
        solved = jnp.asarray(solve_res.value, dtype=dtype)
        projected = force_sums(wrench_b, solved, block_depth=self.block_depth)
        r_world = rotate_resistance_6x6(projected[:, :6], rot)
        bg_wrench = _rotate_wrench_6(projected[:, 6], rot)
        return r_world, bg_wrench, solve_res

    def _evaluate_confined(
        self,
        pos: Array,
        rot: Array,
        dtype: jnp.dtype,
        cached_free_matrix: Array,
        force_points_body: Array,
        cell_centroids_body: Array,
        cell_areas: Array,
        quad_points_body: Array,
        quad_weights: Array,
        ref_center_body: Array,
        background_velocity_fn: Callable[[Array], Array] | None,
        /,
    ) -> tuple[Array, Array, LinearSolveResult, AdmissibilityHeader]:
        n_nodes = force_points_body.shape[0]
        rot_t = jnp.swapaxes(rot, -1, -2)
        force_pts_w = pos[None, :] + jnp.matmul(
            force_points_body - ref_center_body[None, :], rot_t, precision=_HIGHEST
        )
        centroids_w = pos[None, :] + jnp.matmul(
            cell_centroids_body - ref_center_body[None, :], rot_t, precision=_HIGHEST
        )
        mu = self.viscosity.astype(dtype)

        if self.wall_refinement == 1:
            match self.formulation:
                case "separated-quadrature":
                    g_img, wall_adm = self.wall.image_blocks(force_pts_w, centroids_w, mu)
                    wall_blocks = g_img.astype(dtype) * cell_areas[None, :, None, None]
                case "point-force":
                    g_img, wall_adm = self.wall.image_blocks(force_pts_w, force_pts_w, mu)
                    wall_blocks = g_img.astype(dtype)
                case _:
                    assert_never(self.formulation)
        else:
            quad_pts_w = pos[None, :] + jnp.matmul(
                quad_points_body - ref_center_body[None, :], rot_t, precision=_HIGHEST
            )
            g_cell, wall_adm = self.wall.cell_integrated_image(
                force_pts_w,
                quad_pts_w,
                quad_weights,
                self.discretization.chunk_quad_indices,
                self.discretization.chunk_slots,
                self.discretization.chunk_starts,
                n_nodes,
                mu,
            )
            match self.formulation:
                case "separated-quadrature":
                    wall_blocks = g_cell.astype(dtype)
                case "point-force":
                    safe_areas = jnp.maximum(cell_areas, jnp.finfo(dtype).tiny)
                    wall_blocks = g_cell.astype(dtype) / safe_areas[None, :, None, None]
                case _:
                    assert_never(self.formulation)

        a_free_w = rotate_block_matrix(cached_free_matrix.astype(dtype), rot)
        a_wall_w = jnp.transpose(wall_blocks, (0, 2, 1, 3)).reshape(
            (3 * n_nodes, 3 * n_nodes)
        )
        a_total = a_free_w + a_wall_w

        modes_w = rigid_velocity_modes(force_pts_w, pos)
        if background_velocity_fn is None:
            rhs = modes_w
        else:
            u_bg_w = _evaluate_background_velocities(
                background_velocity_fn, force_pts_w, dtype
            ).reshape((3 * n_nodes, 1))
            rhs = jnp.concatenate((modes_w, u_bg_w), axis=1)

        policy = LinearSolvePolicy(
            DenseLU(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        )
        solve_res = solve(
            LinearSystem(
                DenseLinearOperator(a_total),
                problem_id=f"mrs-confined-{self.plan_id[:16]}",
            ),
            rhs,
            policy=policy,
        )
        solved = jnp.asarray(solve_res.value, dtype=dtype)
        wrench_w = (
            wrench_projection(centroids_w, cell_areas, pos)
            if self.formulation == "separated-quadrature"
            else modes_w
        )
        projected = force_sums(wrench_w, solved, block_depth=self.block_depth)
        r_world = projected[:, :6]
        bg_wrench = (
            jnp.zeros((6,), dtype=dtype)
            if background_velocity_fn is None
            else projected[:, 6]
        )
        return r_world, bg_wrench, solve_res, wall_adm

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        pos, rot, dtype = _normalize_pose(position, orientation, self.viscosity.dtype)
        cached = self.body_cache.evaluate(geometry)

        wall_adm: AdmissibilityHeader | None = None
        linear_res: LinearSolveResult | None
        if self.wall.is_free_space and background_velocity_fn is None:
            r_world = rotate_resistance_6x6(cached.free_resistance.astype(dtype), rot)
            bg_wrench = jnp.zeros((6,), dtype=dtype)
            linear_res = (
                self.body_cache.cached_linear_result if geometry is None else None
            )
            linear_ok = cached.solve_ok
        elif self.wall.is_free_space:
            if background_velocity_fn is None:
                raise RuntimeError("Unreachable branch: background_velocity_fn is None.")
            r_world, bg_wrench, linear_res = self._evaluate_free_space_with_background(
                pos,
                rot,
                dtype,
                cached.free_matrix,
                cached.force_points.astype(dtype),
                cached.cell_centroids.astype(dtype),
                cached.cell_areas.astype(dtype),
                cached.reference_center.astype(dtype),
                background_velocity_fn,
            )
            linear_ok = jnp.all(linear_res.successful)
        else:
            r_world, bg_wrench, linear_res, wall_adm = self._evaluate_confined(
                pos,
                rot,
                dtype,
                cached.free_matrix,
                cached.force_points.astype(dtype),
                cached.cell_centroids.astype(dtype),
                cached.cell_areas.astype(dtype),
                cached.quad_points.astype(dtype),
                cached.quad_weights.astype(dtype),
                cached.reference_center.astype(dtype),
                background_velocity_fn,
            )
            linear_ok = jnp.all(linear_res.successful)

        analysis = analyze_resistance_matrix(
            r_world, symmetry_tolerance=self.symmetry_tolerance
        )
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=self.symmetry_tolerance,
            linear_ok=linear_ok,
            extra_admissibility=wall_adm,
            model_id=self.plan_id,
            evidence_id="mrs-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=pos,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=linear_res,
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 5. CDLBEMHydrodynamicResistancePlan (single- and multi-body CDL-BEM)
# ---------------------------------------------------------------------------


def _default_cdl_resistance_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )


@final
class CDLBEMHydrodynamicResistancePlan(AbstractHydrodynamicResistancePlan):
    """Completed Double-Layer BEM grand resistance plan for single or multi-body systems."""

    operator: StokesCDLOperator3D
    linear: LinearSolvePolicy
    symmetry_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operator: StokesCDLOperator3D,
        /,
        *,
        linear: LinearSolvePolicy | None = None,
        symmetry_tolerance: float = 1.0e-2,
        plan_id: str | None = None,
    ) -> None:
        selected = _default_cdl_resistance_policy() if linear is None else linear
        sym_tol = _validate_symmetry_tolerance(symmetry_tolerance)
        generated = canonical_fingerprint(
            {
                "kind": "cdl-bem-hydrodynamic-resistance-plan",
                "operator": operator.operator_id,
                "method": selected.method.name,
                "symmetry_tolerance": sym_tol,
            }
        )
        self.operator = operator
        self.linear = selected
        self.symmetry_tolerance = sym_tol
        self.includes_lubrication = False
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def _assemble_cdl_rhs_columns(
        self,
        dtype: jnp.dtype,
        background_velocity_fn: Callable[[Array], Array] | None,
        pos: Array,
        rot: Array,
        rotate_single_body: bool,
        /,
    ) -> Array:
        binding = self.operator.binding
        num_bodies = binding.body_count
        vel_dim = 3 * binding.total_face_count
        sys_dim = vel_dim + 6 * num_bodies

        rhs_modes = jnp.zeros((sys_dim, 6 * num_bodies), dtype=dtype)
        for b in range(num_bodies):
            f_start = binding.body_face_offsets[b]
            f_stop = binding.body_face_offsets[b + 1]
            modes_b = binding.body_nullspaces[b].rigid_velocity_modes.astype(dtype)
            rhs_modes = rhs_modes.at[3 * f_start : 3 * f_stop, 6 * b : 6 * b + 6].set(
                modes_b
            )

        if background_velocity_fn is None:
            return rhs_modes

        body_face_count = binding.body_face_offsets[-1]
        body_centroids = binding.face_centroids[:body_face_count].astype(dtype)
        if rotate_single_body:
            c0 = binding.body_reference_centers[0].astype(dtype)
            rot_t = jnp.swapaxes(rot, -1, -2)
            pts_eval = pos[None, :] + jnp.matmul(
                body_centroids - c0[None, :], rot_t, precision=_HIGHEST
            )
            u_bg_world = _evaluate_background_velocities(
                background_velocity_fn, pts_eval, dtype
            )
            u_bg_mesh = jnp.matmul(u_bg_world, rot, precision=_HIGHEST)
        else:
            u_bg_mesh = _evaluate_background_velocities(
                background_velocity_fn, body_centroids, dtype
            )

        rhs_bg = jnp.zeros((sys_dim, 1), dtype=dtype)
        rhs_bg = rhs_bg.at[: 3 * body_face_count, 0].set(u_bg_mesh.reshape((-1,)))
        return jnp.concatenate((rhs_modes, rhs_bg), axis=1)

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        del geometry
        binding = self.operator.binding
        num_bodies = binding.body_count
        pos, rot, dtype = _normalize_pose(
            position, orientation, self.operator.system_matrix.dtype
        )
        rotate_single = num_bodies == 1 and not binding.has_cavity
        pose_extra_adm: AdmissibilityHeader | None = None
        if not rotate_single:
            expected_pos = (
                binding.body_reference_centers[0].astype(dtype)
                if num_bodies == 1
                else jnp.zeros((3,), dtype=dtype)
            )
            eye3 = jnp.eye(3, dtype=dtype)
            pos_scale = jnp.asarray(max(binding.body_scales), dtype=dtype)
            safe_scale = jnp.maximum(
                pos_scale, jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
            )
            pos_err = safe_norm(pos - expected_pos) / safe_scale
            rot_err = safe_norm((rot - eye3).reshape((-1,)))
            pose_err = jnp.maximum(pos_err, rot_err)
            pose_tol = jnp.asarray(1.0e-6, dtype=dtype)
            pose_ok = jnp.isfinite(pose_err) & (pose_err <= pose_tol)
            if not isinstance(pose_ok, jax.core.Tracer):
                if not bool(pose_ok):
                    raise ValueError(
                        "CDLBEMHydrodynamicResistancePlan with a cavity or multiple "
                        "bodies is fixed to its prepared mesh configuration and cannot "
                        "evaluate a shifted or rotated pose."
                    )
            else:
                pose_extra_adm = AdmissibilityHeader(
                    pose_tol - pose_err,
                    reason_bits_where(pose_ok, AdmissibilityReason.OUTSIDE_SUPPORT)
                    | reason_bits_where(
                        jnp.isfinite(pose_err), AdmissibilityReason.NONFINITE
                    ),
                    self.plan_id,
                    "cdl-bem-fixed-pose",
                )
        rhs = self._assemble_cdl_rhs_columns(
            dtype, background_velocity_fn, pos, rot, rotate_single
        )
        solve_res = solve(
            LinearSystem(
                self.operator.operator,
                problem_id=f"cdl-bem-resistance-{self.plan_id[:16]}",
            ),
            rhs,
            policy=self.linear,
        )
        sol = jnp.asarray(solve_res.value, dtype=dtype)
        vel_dim = 3 * binding.total_face_count
        wrench_scales = self.operator.wrench_scales.astype(dtype)
        wrenches_all = sol[vel_dim:, :] * wrench_scales[:, None]
        r_mesh = wrenches_all[:, : 6 * num_bodies]

        if rotate_single:
            r_world = rotate_resistance_6x6(r_mesh, rot)
            bg_wrench = (
                jnp.zeros((6,), dtype=dtype)
                if background_velocity_fn is None
                else _rotate_wrench_6(wrenches_all[:, 6], rot)
            )
            ref_center = pos
        else:
            r_world = r_mesh
            bg_wrench = (
                jnp.zeros((6 * num_bodies,), dtype=dtype)
                if background_velocity_fn is None
                else wrenches_all[:, 6 * num_bodies]
            )
            ref_center = (
                binding.body_reference_centers[0].astype(dtype)
                if num_bodies == 1
                else binding.body_reference_centers.astype(dtype)
            )

        analysis = analyze_resistance_matrix(
            r_world, symmetry_tolerance=self.symmetry_tolerance
        )
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=self.symmetry_tolerance,
            linear_ok=jnp.all(solve_res.successful),
            extra_admissibility=pose_extra_adm,
            model_id=self.plan_id,
            evidence_id="cdl-bem-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=ref_center,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=solve_res,
            admissibility=admissibility,
        )


# ---------------------------------------------------------------------------
# 6. LubricatedHydrodynamicResistancePlan (full 6-DOF Goldman-Cox-Brenner)
# ---------------------------------------------------------------------------


@final
class LubricationGapEvidence(StrictModule, NonTrainableState):
    """Pointwise near-wall gap and Goldman-Cox-Brenner lubrication coefficients."""

    min_gap_m: Array
    effective_gap_m: Array
    wall_normal: Array
    blend_weight: Array
    wall_normal_lubrication_coef: Array
    wall_tangential_lubrication_coef: Array
    wall_rolling_coupling_coef: Array
    wall_rotation_lubrication_coef: Array


def _wall_gap_and_normal(
    wall: PlaneWallBlakeKernel3D | CircularTubeStokesWall3D | CompiledGeometry,
    position: Array,
    effective_radius: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Return ``(surface_gap, wall_to_fluid_normal, directional_weight)``."""
    dtype = position.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    if isinstance(wall, PlaneWallBlakeKernel3D):
        n_hat = wall.plane_normal.astype(dtype)
        center_height = jnp.sum((position - wall.plane_point.astype(dtype)) * n_hat)
        return center_height - effective_radius, n_hat, one

    if isinstance(wall, CircularTubeStokesWall3D):
        center = wall.tube_center.astype(dtype)
        axis = wall.tube_axis.astype(dtype)
        radius = wall.tube_radius.astype(dtype)
        rel = position - center
        axial = jnp.sum(rel * axis)
        perp = rel - axial * axis
        rho = safe_norm(perp)
        tol = (
            jnp.asarray(64.0, dtype=dtype)
            * jnp.finfo(dtype).eps
            * jnp.maximum(radius, one)
        )
        off_axis = rho > tol
        safe_rho = domain_guard(off_axis, rho, one)
        inward_n = jnp.where(off_axis, -perp / safe_rho, jnp.zeros((3,), dtype=dtype))
        # Smoothly attenuate directional single-wall lubrication near the tube
        # centerline where the nearest wall point is azimuthally degenerate.
        axis_transition = jnp.asarray(0.05, dtype=dtype) * radius
        directional_weight = _quintic_smoothstep(rho / axis_transition)
        center_height = radius - rho
        return center_height - effective_radius, inward_n, directional_weight

    # CompiledGeometry lumen (VesselLumen convention: signed_distance <= 0 inside fluid,
    # oriented_normal points outward into wall -> inward wall-to-fluid normal is -normal)
    cp = wall.closest_point(position[None, :])
    center_height = -cp.normal_coordinate[0].astype(dtype)
    inward_n = _safe_unit_vectors(-cp.oriented_normal[0].astype(dtype))
    return center_height - effective_radius, inward_n, one


def _quintic_smoothstep(s: Array, /) -> Array:
    """C^2 quintic Hermite step mapping ``[0, 1] -> [0, 1]``."""
    dtype = s.dtype
    s_clamped = jnp.clip(s, jnp.asarray(0.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    return (
        s_clamped
        * s_clamped
        * s_clamped
        * (
            jnp.asarray(10.0, dtype=dtype)
            - jnp.asarray(15.0, dtype=dtype) * s_clamped
            + jnp.asarray(6.0, dtype=dtype) * s_clamped * s_clamped
        )
    )


def _goldman_cox_brenner_6x6(
    evidence: LubricationGapEvidence,
    /,
) -> Array:
    """Assemble basis-independent symmetric PSD 6x6 Goldman-Cox-Brenner lubrication block."""
    n_hat = evidence.wall_normal
    dtype = n_hat.dtype
    eye3 = jnp.eye(3, dtype=dtype)
    p_n = jnp.outer(n_hat, n_hat)
    p_t = eye3 - p_n
    n_skew = _skew_matrix3(n_hat)

    r_tt = (
        evidence.wall_normal_lubrication_coef * p_n
        + evidence.wall_tangential_lubrication_coef * p_t
    )
    r_tr = evidence.wall_rolling_coupling_coef * n_skew
    r_rt = -r_tr
    r_rr = evidence.wall_rotation_lubrication_coef * p_t

    top = jnp.concatenate((r_tt, r_tr), axis=1)
    bot = jnp.concatenate((r_rt, r_rr), axis=1)
    return jnp.concatenate((top, bot), axis=0)


@final
class LubricatedHydrodynamicResistancePlan(AbstractHydrodynamicResistancePlan):
    """Wraps a non-lubricated plan with smooth 6-DOF Goldman-Cox-Brenner wall lubrication."""

    __strict_contract__ = True

    base: AbstractHydrodynamicResistancePlan
    wall: PlaneWallBlakeKernel3D | CircularTubeStokesWall3D | CompiledGeometry
    effective_radius_m: Float64[Scalar]
    viscosity: Float64[Scalar]
    cutoff_gap_m: Float64[Scalar]
    minimum_gap_m: Float64[Scalar]
    blend_width_m: Float64[Scalar]
    symmetry_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        base: AbstractHydrodynamicResistancePlan,
        wall: LubricationWall,
        /,
        *,
        effective_radius_m: ArrayLike,
        viscosity: ArrayLike,
        cutoff_gap_m: ArrayLike,
        minimum_gap_m: ArrayLike,
        blend_width_m: ArrayLike,
        symmetry_tolerance: float = 1.0e-2,
        plan_id: str | None = None,
    ) -> None:
        if base.includes_lubrication:
            raise ValueError(
                "LubricatedHydrodynamicResistancePlan refuses to wrap a plan that "
                "already includes lubrication (base.includes_lubrication is True)."
            )
        if (
            isinstance(base, CDLBEMHydrodynamicResistancePlan)
            and base.operator.binding.has_cavity
        ):
            raise ValueError(
                "LubricatedHydrodynamicResistancePlan refuses to wrap a cavity-confined "
                "CDLBEMHydrodynamicResistancePlan without a free-space overlap reference."
            )
        wall_: PlaneWallBlakeKernel3D | CircularTubeStokesWall3D | CompiledGeometry
        if isinstance(wall, VesselLumen):
            wall_ = wall.compile()
        elif isinstance(
            wall, (PlaneWallBlakeKernel3D, CircularTubeStokesWall3D, CompiledGeometry)
        ):
            wall_ = wall
        else:
            raise TypeError(
                "wall must be PlaneWallBlakeKernel3D, CircularTubeStokesWall3D, "
                "VesselLumen, or CompiledGeometry with CLOSEST_POINT capability."
            )
        if isinstance(wall_, CompiledGeometry):
            wall_.require(GeometryCapability.CLOSEST_POINT)

        a = _validate_positive_scalar(effective_radius_m, "effective_radius_m")
        mu = _validate_positive_scalar(viscosity, "viscosity")
        cutoff = _validate_positive_scalar(cutoff_gap_m, "cutoff_gap_m")
        min_gap = _validate_positive_scalar(minimum_gap_m, "minimum_gap_m")
        blend = _validate_positive_scalar(blend_width_m, "blend_width_m")
        sym_tol = _validate_symmetry_tolerance(symmetry_tolerance)

        if not (
            isinstance(cutoff, jax.core.Tracer)
            or isinstance(min_gap, jax.core.Tracer)
            or isinstance(blend, jax.core.Tracer)
        ):
            if float(min_gap) >= float(cutoff):
                raise ValueError(
                    "minimum_gap_m must be strictly smaller than cutoff_gap_m."
                )
            if float(blend) > float(cutoff):
                raise ValueError("blend_width_m must not exceed cutoff_gap_m.")

        wall_id = (
            wall_.wall_id
            if isinstance(wall_, (PlaneWallBlakeKernel3D, CircularTubeStokesWall3D))
            else wall_.schema.schema_id
        )
        generated = canonical_fingerprint(
            {
                "kind": "lubricated-hydrodynamic-resistance-plan",
                "base": base.plan_id,
                "wall": wall_id,
                "effective_radius_m": array_tree_fingerprint(a),
                "viscosity": array_tree_fingerprint(mu),
                "cutoff_gap_m": array_tree_fingerprint(cutoff),
                "minimum_gap_m": array_tree_fingerprint(min_gap),
                "blend_width_m": array_tree_fingerprint(blend),
                "symmetry_tolerance": sym_tol,
            }
        )
        self.base = base
        self.wall = wall_
        self.effective_radius_m = a
        self.viscosity = mu
        self.cutoff_gap_m = cutoff
        self.minimum_gap_m = min_gap
        self.blend_width_m = blend
        self.symmetry_tolerance = sym_tol
        self.includes_lubrication = True
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def lubrication_evidence(
        self, position: ConvertibleToArray, /
    ) -> LubricationGapEvidence:
        """Compute gap distance, inward wall normal, and blended GCB lubrication terms."""
        pos_raw = _validate_real_array(position, "position")
        if pos_raw.shape != (3,):
            raise ValueError("position must have shape (3,).")
        dtype = inexact_result_type(jnp.result_type(self.viscosity.dtype, pos_raw.dtype))
        pos = pos_raw.astype(dtype)
        a = self.effective_radius_m.astype(dtype)
        mu = self.viscosity.astype(dtype)
        cutoff = self.cutoff_gap_m.astype(dtype)
        min_gap = self.minimum_gap_m.astype(dtype)
        blend = self.blend_width_m.astype(dtype)

        min_gap_m, wall_normal, directional_weight = _wall_gap_and_normal(
            self.wall, pos, a
        )
        eff_gap = jnp.maximum(min_gap_m, min_gap)
        weight = _quintic_smoothstep((cutoff - min_gap_m) / blend) * directional_weight

        zero = jnp.asarray(0.0, dtype=dtype)
        six_pi = jnp.asarray(6.0 * math.pi, dtype=dtype)
        eight_pi = jnp.asarray(8.0 * math.pi, dtype=dtype)
        log_term = jnp.maximum(jnp.log(a / eff_gap), zero)

        c_nn = weight * (six_pi * mu * (a * a) / eff_gap)
        c_tt = weight * (
            six_pi * mu * a * jnp.asarray(8.0 / 15.0, dtype=dtype) * log_term
        )
        c_tr = weight * (
            six_pi * mu * (a * a) * jnp.asarray(2.0 / 15.0, dtype=dtype) * log_term
        )
        c_rr = weight * (
            eight_pi * mu * (a * a * a) * jnp.asarray(0.4, dtype=dtype) * log_term
        )
        return LubricationGapEvidence(
            min_gap_m=min_gap_m,
            effective_gap_m=eff_gap,
            wall_normal=wall_normal,
            blend_weight=weight,
            wall_normal_lubrication_coef=c_nn,
            wall_tangential_lubrication_coef=c_tt,
            wall_rolling_coupling_coef=c_tr,
            wall_rotation_lubrication_coef=c_rr,
        )

    def evaluate(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> GrandResistanceResult:
        base_res = self.base.evaluate(
            position,
            orientation,
            background_velocity_fn=background_velocity_fn,
            geometry=geometry,
        )
        if base_res.resistance_6x6.shape != (6, 6):
            raise ValueError(
                "LubricatedHydrodynamicResistancePlan requires a single-body (6, 6) base "
                f"resistance matrix; got shape {base_res.resistance_6x6.shape}."
            )
        evidence = self.lubrication_evidence(position)
        dtype = base_res.resistance_6x6.dtype
        r_lub = _goldman_cox_brenner_6x6(evidence).astype(dtype)
        active_base_adm = base_res.admissibility
        if (
            isinstance(self.base, MRSHydrodynamicResistancePlan)
            and not self.base.wall.is_free_space
        ):
            # Brady-Bossis convex overlap blending removes the confined base wall
            # squeeze smoothly as single-wall lubrication turns on, preventing
            # double-counting while preserving guaranteed SPD across the blend.
            _, rot, _ = _normalize_pose(position, orientation, dtype)
            cached = self.base.body_cache.evaluate(geometry)
            r_free = rotate_resistance_6x6(cached.free_resistance.astype(dtype), rot)
            w_blend = evidence.blend_weight.astype(dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            r_total = (one - w_blend) * base_res.resistance_6x6 + w_blend * r_free + r_lub
            base_active = w_blend < one
            base_margin = jnp.where(
                base_active,
                base_res.admissibility.margin.astype(dtype),
                jnp.where(cached.solve_ok, one, -one),
            )
            base_reasons = jnp.where(
                base_active,
                base_res.admissibility.reason_bits,
                reason_bits_where(cached.solve_ok, AdmissibilityReason.OUTSIDE_SUPPORT),
            )
            active_base_adm = AdmissibilityHeader(
                base_margin,
                base_reasons,
                base_res.admissibility.model_id,
                base_res.admissibility.evidence_id,
            )
        else:
            r_total = base_res.resistance_6x6 + r_lub

        analysis = analyze_resistance_matrix(
            r_total, symmetry_tolerance=self.symmetry_tolerance
        )
        gap_val = evidence.min_gap_m.astype(dtype)
        gap_finite = jnp.isfinite(gap_val)
        gap_positive = gap_finite & (gap_val > jnp.asarray(0.0, dtype=dtype))
        gap_reasons = reason_bits_where(gap_finite, AdmissibilityReason.NONFINITE) | (
            reason_bits_where(gap_positive, AdmissibilityReason.OUTSIDE_SUPPORT)
        )
        gap_adm = AdmissibilityHeader(
            gap_val,
            gap_reasons,
            self.plan_id,
            "lubrication-gap",
        )
        combined_extra = combine_admissibility(
            (active_base_adm, gap_adm),
            self.plan_id,
            evidence_id="lubricated-base-and-gap",
        )
        admissibility = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=self.symmetry_tolerance,
            linear_ok=jnp.asarray(True, dtype=jnp.bool_),
            extra_admissibility=combined_extra,
            model_id=self.plan_id,
            evidence_id="lubricated-resistance",
        )
        return GrandResistanceResult(
            resistance_6x6=r_total,
            background_wrench_6=base_res.background_wrench_6,
            reference_center=base_res.reference_center,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=base_res.linear_result,
            admissibility=admissibility,
        )


__all__ = [
    "AbstractHydrodynamicResistancePlan",
    "AnalyticalStokesResistancePlan",
    "AnalyticalStokesShape",
    "CDLBEMHydrodynamicResistancePlan",
    "GrandResistanceResult",
    "LubricatedHydrodynamicResistancePlan",
    "LubricationGapEvidence",
    "LubricationWall",
    "MRSHydrodynamicResistancePlan",
    "RFTDragLaw",
    "ResistanceMatrixAnalysis",
    "ResistiveForceTheoryPlan",
    "SlenderBodyTheoryPlan",
    "analyze_resistance_matrix",
]
