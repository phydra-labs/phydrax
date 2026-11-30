#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Leakage-safe, SPD-constrained 6x6 hydrodynamic resistance surrogate closure."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from types import FunctionType
from typing import final, Literal, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    combine_admissibility,
    domain_guard,
    guard_derivative_validity,
    reason_bits_where,
    safe_norm,
)
from .._dtype_names import inexact_result_type
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._identity import NumericRevision, SemanticProvenance
from .._model import AbstractArrayModel, FrozenModel
from .._strict import StrictModule
from .._trainable import ExplicitFreeze, NonTrainableState
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    normalized_identifier,
    unique_identifiers,
)
from ..discretization.particle._rigid_body import quaternion_rotation_matrix
from ..geometry import CompiledGeometry
from ..linalg import (
    DenseCholesky,
    DenseLinearOperator,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    OperatorProperties,
    prepare,
)
from ..nn.parameters._transforms import PositiveDefiniteTransform
from ..operators.integral.layer_potential._regularized_stokes3d import (
    rotate_resistance_6x6,
)
from ..solver._stokes_hydrodynamics import (
    AbstractHydrodynamicResistancePlan,
    analyze_resistance_matrix,
    GrandResistanceResult,
    ResistanceMatrixAnalysis,
)
from ..typing import (
    as_host_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Float64,
    HostFloat64,
    Identifier,
    Identifiers,
    Scalar,
    Scope,
)
from ._dataset import TrainOnlyNormalizer


_HIGHEST = jax.lax.Precision.HIGHEST
_CHOLESKY_DIM = 6
_PACKED_CHOLESKY_SIZE = _CHOLESKY_DIM * (_CHOLESKY_DIM + 1) // 2
_SPD_ASSERTED_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
)
_BASE_TUBE_FEATURE_NAMES: tuple[str, ...] = (
    "rho_over_tube_radius",
    "cos_tilt",
    "sin_tilt",
)
_AZIMUTHAL_TUBE_FEATURE_NAMES: tuple[str, ...] = (
    "axis_radial",
    "axis_azimuthal",
)


class _FeatureDim(Dim, minimum=1):
    """Surrogate feature axis shared across support bounds and feature names."""


class _StaticShapeFeatureDim(Dim, minimum=0):
    """Optional static body-shape feature axis."""


# ---------------------------------------------------------------------------
# Host and device validation, pose conversion, and Cholesky packing helpers
# ---------------------------------------------------------------------------


def _validate_positive_float(value: object, name: str, /) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return scalar


def _validate_nonnegative_float(value: object, name: str, /) -> float:
    scalar = finite_real_scalar(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _validate_real_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued.")
    return arr


def _validate_unit_host_vector3(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    vec = as_host_array(value, HostFloat64[Literal[3]], name)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be finite.")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{name} must have positive length.")
    return vec / norm


def _orthonormal_transverse_vector(axis_unit: np.ndarray, /) -> np.ndarray:
    """Return one deterministic unit vector orthogonal to ``axis_unit``."""
    ref = np.zeros((3,), dtype=np.float64)
    ref[int(np.argmin(np.abs(axis_unit)))] = 1.0
    transverse = np.cross(axis_unit, ref)
    return transverse / float(np.linalg.norm(transverse))


def _rotation_matrix_to_quaternion(rotation: Array, /) -> Array:
    """Convert a proper ``(3, 3)`` rotation matrix to a scalar-first unit quaternion."""
    dtype = rotation.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    quarter = jnp.asarray(0.25, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    r00, r01, r02 = rotation[0, 0], rotation[0, 1], rotation[0, 2]
    r10, r11, r12 = rotation[1, 0], rotation[1, 1], rotation[1, 2]
    r20, r21, r22 = rotation[2, 0], rotation[2, 1], rotation[2, 2]

    t0 = one + r00 + r11 + r22
    t1 = one + r00 - r11 - r22
    t2 = one - r00 + r11 - r22
    t3 = one - r00 - r11 + r22

    s0 = two * jnp.sqrt(jnp.maximum(t0, eps))
    q0 = jnp.stack((quarter * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0))

    s1 = two * jnp.sqrt(jnp.maximum(t1, eps))
    q1 = jnp.stack(((r21 - r12) / s1, quarter * s1, (r01 + r10) / s1, (r02 + r20) / s1))

    s2 = two * jnp.sqrt(jnp.maximum(t2, eps))
    q2 = jnp.stack(((r02 - r20) / s2, (r01 + r10) / s2, quarter * s2, (r12 + r21) / s2))

    s3 = two * jnp.sqrt(jnp.maximum(t3, eps))
    q3 = jnp.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, quarter * s3))

    candidates = jnp.stack((q0, q1, q2, q3), axis=0)
    radicands = jnp.stack((t0, t1, t2, t3), axis=0)
    best = jnp.argmax(radicands)
    selected = candidates[best]
    norm = safe_norm(selected)
    safe_n = domain_guard(norm > eps, norm, one)
    unit = selected / safe_n
    sign = jnp.where(
        unit[0] < jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(-1.0, dtype=dtype),
        one,
    )
    return unit * sign


def _normalize_pose_to_quaternion(
    position: ConvertibleToArray,
    orientation: ConvertibleToArray,
    /,
) -> tuple[Array, Array, Array, Array, Array, np.dtype]:
    """Validate pose and return ``(pos, ori_raw, quat, q_body, pose_valid, dtype)``."""
    pos_raw = _validate_real_array(position, "position")
    ori_raw = _validate_real_array(orientation, "orientation")
    if pos_raw.shape != (3,):
        raise ValueError("position must have shape (3,).")
    if ori_raw.shape not in ((4,), (3, 3)):
        raise ValueError(
            "orientation must be a (4,) unit quaternion or a (3, 3) rotation matrix."
        )
    dtype = inexact_result_type(pos_raw.dtype, ori_raw.dtype)
    pos = pos_raw.astype(dtype)
    ori = ori_raw.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    finite_pose = jnp.all(jnp.isfinite(pos)) & jnp.all(jnp.isfinite(ori))
    if ori.shape == (4,):
        quat_nonzero = jnp.sum(ori * ori) > zero
        pose_valid = finite_pose & quat_nonzero
        safe_quat = domain_guard(
            pose_valid,
            ori,
            jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
        )
        quat = safe_quat
        q_body = quaternion_rotation_matrix(safe_quat)
    else:
        pose_valid = finite_pose
        safe_rot = domain_guard(pose_valid, ori, jnp.eye(3, dtype=dtype))
        q_body = safe_rot
        quat = _rotation_matrix_to_quaternion(safe_rot)
    return pos, ori, quat, q_body, pose_valid, dtype


def _inverse_softplus(positive_value: Array, /) -> Array:
    """Overflow- and cancellation-safe inverse of ``jax.nn.softplus``."""
    dtype = positive_value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    threshold = jnp.asarray(20.0, dtype=dtype)
    valid = jnp.isfinite(positive_value) & (positive_value > zero)
    is_large = positive_value > threshold
    safe_small = domain_guard(valid & ~is_large, positive_value, one)
    safe_large = domain_guard(valid & is_large, positive_value, threshold)
    small_val = jnp.log(jnp.expm1(safe_small))
    large_val = safe_large + jnp.log1p(-jnp.exp(-safe_large))
    return jnp.where(
        valid,
        jnp.where(is_large, large_val, small_val),
        jnp.asarray(jnp.nan, dtype=dtype),
    )


def _nondimensionalize_resistance_6x6(
    resistance: Array,
    viscosity_pa_s: float,
    reference_length_m: float,
    /,
) -> Array:
    """Nondimensionalize ``(..., 6, 6)`` resistance blocks by ``(mu L, mu L^2, mu L^3)``."""
    dtype = resistance.dtype
    mu = jnp.asarray(viscosity_pa_s, dtype=dtype)
    l_ref = jnp.asarray(reference_length_m, dtype=dtype)
    scale_tt = mu * l_ref
    scale_tr = scale_tt * l_ref
    scale_rr = scale_tr * l_ref
    r_tt = resistance[..., :3, :3] / scale_tt
    r_tr = resistance[..., :3, 3:] / scale_tr
    r_rt = resistance[..., 3:, :3] / scale_tr
    r_rr = resistance[..., 3:, 3:] / scale_rr
    top = jnp.concatenate((r_tt, r_tr), axis=-1)
    bot = jnp.concatenate((r_rt, r_rr), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def _rescale_resistance_6x6(
    r_nondim: Array,
    viscosity_pa_s: float,
    reference_length_m: float,
    /,
) -> Array:
    """Rescale nondimensional ``(..., 6, 6)`` resistance blocks into physical SI units."""
    dtype = r_nondim.dtype
    mu = jnp.asarray(viscosity_pa_s, dtype=dtype)
    l_ref = jnp.asarray(reference_length_m, dtype=dtype)
    scale_tt = mu * l_ref
    scale_tr = scale_tt * l_ref
    scale_rr = scale_tr * l_ref
    r_tt = scale_tt * r_nondim[..., :3, :3]
    r_tr = scale_tr * r_nondim[..., :3, 3:]
    r_rt = scale_tr * r_nondim[..., 3:, :3]
    r_rr = scale_rr * r_nondim[..., 3:, 3:]
    top = jnp.concatenate((r_tt, r_tr), axis=-1)
    bot = jnp.concatenate((r_rt, r_rr), axis=-1)
    return jnp.concatenate((top, bot), axis=-2)


def _model_floating_dtype(model: AbstractArrayModel, fallback: np.dtype, /) -> np.dtype:
    for leaf in jax.tree.leaves(model):
        if eqx.is_array(leaf) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.dtype
    return fallback


def _extractor_identity(extractor: CholeskyResistanceFeatureExtractor, /) -> str:
    if isinstance(extractor, TubeBodyResistanceFeatures):
        return extractor.extractor_id
    if isinstance(extractor, FunctionType):
        return f"{extractor.__module__}.{extractor.__qualname__}"
    cls = type(extractor)
    return f"{cls.__module__}.{cls.__qualname__}"


def _extract_features_and_frame(
    extractor: CholeskyResistanceFeatureExtractor,
    position_world: Array,
    orientation_quat: Array,
    q_body: Array,
    expected_feature_count: int,
    /,
) -> tuple[Array, Array]:
    extracted = extractor(position_world, orientation_quat)
    if isinstance(extracted, tuple):
        if len(extracted) != 2:
            raise ValueError(
                "feature_extractor must return raw_features (F,) or "
                "(raw_features (F,), frame_rotation (3, 3))."
            )
        raw_features = jnp.asarray(extracted[0])
        q_frame = jnp.asarray(extracted[1])
    else:
        raw_features = jnp.asarray(extracted)
        q_frame = q_body
    if raw_features.shape != (expected_feature_count,):
        raise ValueError(
            "feature_extractor returned raw_features with shape "
            f"{raw_features.shape}; expected ({expected_feature_count},)."
        )
    if q_frame.shape != (3, 3):
        raise ValueError(
            f"feature_extractor returned frame_rotation with shape {q_frame.shape}; "
            "expected (3, 3)."
        )
    if not jnp.issubdtype(raw_features.dtype, jnp.floating):
        raise TypeError("feature_extractor raw_features must be real floating.")
    if not jnp.issubdtype(q_frame.dtype, jnp.floating):
        raise TypeError("feature_extractor frame_rotation must be real floating.")
    return raw_features, q_frame


def _leading_background_wrench(
    background_velocity_fn: Callable[[Array], Array],
    safe_position: Array,
    resistance_6x6: Array,
    /,
) -> Array:
    """Compute leading-order Faxen/vorticity background wrench ``R @ [u(x); 0.5 curl u(x)]``."""
    dtype = resistance_6x6.dtype
    pos = safe_position.astype(dtype)

    def _u_typed(point: Array, /) -> Array:
        return jnp.asarray(background_velocity_fn(point), dtype=dtype)

    u_val = _u_typed(pos)
    if u_val.shape != (3,):
        raise ValueError("background_velocity_fn must map shape (3,) to shape (3,).")
    jac = jax.jacfwd(_u_typed)(pos)
    half = jnp.asarray(0.5, dtype=dtype)
    omega_bg = half * jnp.stack(
        (jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1])
    )
    twist_bg = jnp.concatenate((u_val, omega_bg), axis=0)
    return jnp.matmul(resistance_6x6, twist_bg, precision=_HIGHEST)


def _build_surrogate_admissibility(
    analysis: ResistanceMatrixAnalysis,
    *,
    min_margin: Array,
    features_finite: Array,
    q_frame_finite: Array,
    model_output_finite: Array,
    bg_finite: Array,
    within_support: Array,
    plan_id: str,
) -> AdmissibilityHeader:
    dtype = analysis.min_eigenvalue.dtype
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    neg_one = jnp.asarray(-1.0, dtype=dtype)

    inputs_finite = features_finite & q_frame_finite
    support_margin = jnp.where(inputs_finite, min_margin.astype(dtype), neg_inf)
    support_reasons = reason_bits_where(inputs_finite, AdmissibilityReason.NONFINITE) | (
        reason_bits_where(within_support, AdmissibilityReason.OUTSIDE_SUPPORT)
    )
    support_header = AdmissibilityHeader(
        support_margin,
        support_reasons,
        plan_id,
        "resistance-surrogate-support",
    )

    outputs_finite = analysis.finite & model_output_finite & bg_finite
    mat_ok = analysis.is_spd & outputs_finite
    mat_margin = jnp.where(
        outputs_finite,
        jnp.where(
            mat_ok,
            analysis.min_eigenvalue,
            jnp.minimum(analysis.min_eigenvalue, neg_one),
        ),
        neg_inf,
    )
    mat_reasons = reason_bits_where(outputs_finite, AdmissibilityReason.NONFINITE) | (
        reason_bits_where(mat_ok, AdmissibilityReason.OUTSIDE_SUPPORT)
    )
    mat_header = AdmissibilityHeader(
        mat_margin,
        mat_reasons,
        plan_id,
        "resistance-surrogate-spd",
    )
    return combine_admissibility(
        (support_header, mat_header),
        plan_id,
        evidence_id="learned-resistance-surrogate",
    )


# ---------------------------------------------------------------------------
# Numeric revision & Cholesky target packing
# ---------------------------------------------------------------------------


@checked
def hydrodynamic_resistance_numeric_revision(
    semantic_provenance: SemanticProvenance | str,
    model: AbstractArrayModel,
    /,
) -> NumericRevision:
    """Bind one resistance-surrogate model's array leaves to declared semantics."""
    if isinstance(semantic_provenance, SemanticProvenance):
        semantic = semantic_provenance.semantic_id
    elif isinstance(semantic_provenance, str):
        semantic = semantic_provenance.strip()
    else:
        raise TypeError("semantic_provenance must be SemanticProvenance or str.")
    if not semantic:
        raise ValueError("semantic_provenance must identify non-empty semantics.")
    target = model.as_trainable() if isinstance(model, FrozenModel) else model
    leaves = tuple(leaf for leaf in jax.tree.leaves(target) if eqx.is_array(leaf))
    if not leaves:
        raise ValueError(
            "Hydrodynamic-resistance surrogate models require dynamic array leaves."
        )
    return NumericRevision(semantic, {"model_array_leaves": leaves})


def pack_spd_cholesky_targets(
    resistances_6x6: ConvertibleToArray,
    viscosity_pa_s: float,
    reference_length_m: float,
    minimum_diagonal: float = 1.0e-5,
    *,
    symmetry_tolerance: float = 1.0e-2,
) -> Array:
    """Convert ground-truth 6x6 SPD resistances to unconstrained 21-D Cholesky targets.

    Applies nondimensionalization by ``(mu L, mu L^2, mu L^3)``, factors the
    nondimensionalized SPD tensor via ``phydrax.linalg.DenseCholesky``, and
    inverts ``PositiveDefiniteTransform(minimum_diagonal=minimum_diagonal)``
    exactly on the 6 Cholesky diagonals so training targets round-trip to
    machine precision.
    """
    mu = _validate_positive_float(viscosity_pa_s, "viscosity_pa_s")
    l_ref = _validate_positive_float(reference_length_m, "reference_length_m")
    min_diag = _validate_positive_float(minimum_diagonal, "minimum_diagonal")
    sym_tol = _validate_nonnegative_float(symmetry_tolerance, "symmetry_tolerance")

    raw = _validate_real_array(resistances_6x6, "resistances_6x6")
    if raw.ndim < 2 or raw.shape[-2:] != (_CHOLESKY_DIM, _CHOLESKY_DIM) or raw.size == 0:
        raise ValueError(
            "resistances_6x6 must be a non-empty array with trailing shape (6, 6)."
        )
    dtype = inexact_result_type(raw.dtype)
    r_phys = raw.astype(dtype)
    r_nondim = _nondimensionalize_resistance_6x6(r_phys, mu, l_ref)

    diff = r_nondim - jnp.swapaxes(r_nondim, -1, -2)
    asym_norm = jnp.sqrt(jnp.sum(diff * diff, axis=(-2, -1)))
    mat_norm = jnp.sqrt(jnp.sum(r_nondim * r_nondim, axis=(-2, -1)))
    safe_mat_norm = jnp.where(
        mat_norm > jnp.asarray(0.0, dtype=dtype),
        mat_norm,
        jnp.asarray(1.0, dtype=dtype),
    )
    sym_defect = asym_norm / safe_mat_norm
    if not isinstance(r_nondim, jax.core.Tracer):
        if not bool(jnp.all(jnp.isfinite(r_nondim))):
            raise ValueError("resistances_6x6 must be finite.")
        if bool(jnp.any(sym_defect > sym_tol)):
            raise ValueError(
                f"resistances_6x6 asymmetry exceeds symmetry_tolerance ({sym_tol:g})."
            )

    half = jnp.asarray(0.5, dtype=dtype)
    r_sym = half * (r_nondim + jnp.swapaxes(r_nondim, -1, -2))
    policy = LinearSolvePolicy(
        DenseCholesky(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )

    def _factor_single(mat_6x6: Array, /) -> tuple[Array, Array]:
        operator = DenseLinearOperator(
            mat_6x6,
            properties=_SPD_ASSERTED_PROPERTIES,
            operator_id="pack-spd-cholesky-targets",
        )
        prepared = prepare(
            LinearSystem(operator, problem_id="pack-spd-cholesky-targets"),
            policy,
        )
        return (
            jnp.asarray(prepared.state.factor, dtype=dtype),
            jnp.asarray(prepared.state.invalid, dtype=jnp.bool_),
        )

    if r_sym.ndim == 2:
        factor, invalid = _factor_single(r_sym)
    else:
        batch_shape = r_sym.shape[:-2]
        flat = r_sym.reshape((-1, _CHOLESKY_DIM, _CHOLESKY_DIM))
        factor_flat, invalid_flat = jax.vmap(_factor_single)(flat)
        factor = factor_flat.reshape((*batch_shape, _CHOLESKY_DIM, _CHOLESKY_DIM))
        invalid = invalid_flat.reshape(batch_shape)
    if not isinstance(factor, jax.core.Tracer) and bool(jnp.any(invalid)):
        raise ValueError("resistances_6x6 must be strictly symmetric positive definite.")

    diagonal = jnp.diagonal(factor, axis1=-2, axis2=-1)
    shifted = diagonal - jnp.asarray(min_diag, dtype=dtype)
    if not isinstance(shifted, jax.core.Tracer) and bool(jnp.any(shifted <= 0.0)):
        raise ValueError(
            "Nondimensional Cholesky diagonal must strictly exceed minimum_diagonal."
        )

    unconstrained_diag = _inverse_softplus(shifted)
    diag_idx = jnp.arange(_CHOLESKY_DIM)
    unconstrained_factor = factor.at[..., diag_idx, diag_idx].set(unconstrained_diag)
    row, col = jnp.tril_indices(_CHOLESKY_DIM)
    return unconstrained_factor[..., row, col]


# ---------------------------------------------------------------------------
# Feature extractor protocol and straight-tube canonical frame extractor
# ---------------------------------------------------------------------------


@runtime_checkable
class CholeskyResistanceFeatureExtractor(Protocol):
    """Callable mapping ``(position_world (3,), orientation_quat (4,))`` to features.

    Implementations return either ``(raw_features (F,), frame_rotation (3, 3))``
    for canonical-frame resistance prediction rotated covariantly into world
    coordinates via ``diag(Q, Q) R_canonical diag(Q, Q)^T``, or ``raw_features
    (F,)`` alone (using the body rotation matrix from ``orientation_quat``).
    """

    def __call__(
        self,
        position_world: Array,
        orientation_quat: Array,
        /,
    ) -> tuple[Array, Array] | Array: ...


@final
class TubeBodyResistanceFeatures(StrictModule, NonTrainableState):
    """Pure-JAX straight-tube confinement + body-orientation feature extractor.

    Extracts tube-symmetry-invariant features
    ``(rho / R_tube, cos_tilt, sin_tilt, [axis_radial, axis_azimuthal,] *shape)``
    together with a right-handed canonical frame ``Q_frame in SO(3)`` that
    transforms equivariantly ``Q_frame' = U_phi Q_frame`` under arbitrary
    rotations ``U_phi`` about the tube axis and translations along the tube axis.
    """

    __strict_contract__ = True

    tube_center: Float64[Literal[3]]
    tube_axis: Float64[Literal[3]]
    tube_e1: Float64[Literal[3]]
    tube_radius_m: Float64[Scalar]
    body_axis_local: Float64[Literal[3]]
    body_ref_local: Float64[Literal[3]]
    static_shape_features: Float64[_StaticShapeFeatureDim]
    static_shape_feature_names: tuple[str, ...] = eqx.field(static=True)
    include_azimuthal: bool = eqx.field(static=True)
    extractor_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        tube_radius_m: float,
        *,
        tube_center: ConvertibleToArray = (0.0, 0.0, 0.0),
        tube_axis: ConvertibleToArray = (0.0, 0.0, 1.0),
        body_axis_local: ConvertibleToArray = (0.0, 0.0, 1.0),
        static_shape_features: ConvertibleToArray = (),
        static_shape_feature_names: Sequence[str] | None = None,
        include_azimuthal: bool = False,
    ) -> None:
        radius_f = _validate_positive_float(tube_radius_m, "tube_radius_m")
        if not isinstance(include_azimuthal, bool):
            raise TypeError("include_azimuthal must be a bool.")

        center_h = as_host_array(tube_center, HostFloat64[Literal[3]], "tube_center")
        if not np.all(np.isfinite(center_h)):
            raise ValueError("tube_center must be finite.")
        axis_h = _validate_unit_host_vector3(tube_axis, "tube_axis")
        e1_h = _orthonormal_transverse_vector(axis_h)
        body_axis_h = _validate_unit_host_vector3(body_axis_local, "body_axis_local")
        body_ref_h = _orthonormal_transverse_vector(body_axis_h)

        shape_h = as_host_array(
            static_shape_features,
            HostFloat64[_StaticShapeFeatureDim],
            "static_shape_features",
        )
        if not np.all(np.isfinite(shape_h)):
            raise ValueError("static_shape_features must be finite.")
        n_static = shape_h.shape[0]

        base_names = (
            (*_BASE_TUBE_FEATURE_NAMES, *_AZIMUTHAL_TUBE_FEATURE_NAMES)
            if include_azimuthal
            else _BASE_TUBE_FEATURE_NAMES
        )
        if static_shape_feature_names is None:
            shape_names = tuple(f"shape_feature_{index}" for index in range(n_static))
        else:
            shape_names = unique_identifiers(
                static_shape_feature_names,
                "static_shape_feature_names",
                allow_empty=(n_static == 0),
            )
            if len(shape_names) != n_static:
                raise ValueError(
                    "static_shape_feature_names length must match static_shape_features."
                )
            if set(shape_names) & set(base_names):
                raise ValueError(
                    "static_shape_feature_names must not collide with base tube feature names."
                )

        center_arr = jnp.asarray(center_h, dtype=jnp.float64)
        axis_arr = jnp.asarray(axis_h, dtype=jnp.float64)
        e1_arr = jnp.asarray(e1_h, dtype=jnp.float64)
        radius_arr = jnp.asarray(radius_f, dtype=jnp.float64)
        body_axis_arr = jnp.asarray(body_axis_h, dtype=jnp.float64)
        body_ref_arr = jnp.asarray(body_ref_h, dtype=jnp.float64)
        shape_arr = jnp.asarray(shape_h, dtype=jnp.float64)

        self.tube_center = center_arr
        self.tube_axis = axis_arr
        self.tube_e1 = e1_arr
        self.tube_radius_m = radius_arr
        self.body_axis_local = body_axis_arr
        self.body_ref_local = body_ref_arr
        self.static_shape_features = shape_arr
        self.static_shape_feature_names = shape_names
        self.include_azimuthal = include_azimuthal
        self.extractor_id = canonical_fingerprint(
            {
                "kind": "tube-body-resistance-features",
                "tube_radius_m": radius_f,
                "tube_center": array_tree_fingerprint(center_arr),
                "tube_axis": array_tree_fingerprint(axis_arr),
                "body_axis_local": array_tree_fingerprint(body_axis_arr),
                "static_shape_features": array_tree_fingerprint(shape_arr),
                "static_shape_feature_names": list(shape_names),
                "include_azimuthal": include_azimuthal,
            }
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Ordered canonical feature names emitted by this extractor."""
        base = (
            (*_BASE_TUBE_FEATURE_NAMES, *_AZIMUTHAL_TUBE_FEATURE_NAMES)
            if self.include_azimuthal
            else _BASE_TUBE_FEATURE_NAMES
        )
        return (*base, *self.static_shape_feature_names)

    def __call__(
        self,
        position_world: Array,
        orientation_quat: Array,
        /,
    ) -> tuple[Array, Array]:
        """Return ``(raw_features (F,), canonical_frame_rotation (3, 3))``."""
        pos_raw = _validate_real_array(position_world, "position_world")
        quat_raw = _validate_real_array(orientation_quat, "orientation_quat")
        if pos_raw.shape != (3,):
            raise ValueError("position_world must have shape (3,).")
        if quat_raw.shape != (4,):
            raise ValueError("orientation_quat must have shape (4,).")
        dtype = inexact_result_type(pos_raw.dtype, quat_raw.dtype)
        pos = pos_raw.astype(dtype)
        quat = quat_raw.astype(dtype)

        center = self.tube_center.astype(dtype)
        axis = self.tube_axis.astype(dtype)
        tube_e1 = self.tube_e1.astype(dtype)
        radius = self.tube_radius_m.astype(dtype)
        body_axis = self.body_axis_local.astype(dtype)
        body_ref = self.body_ref_local.astype(dtype)

        one = jnp.asarray(1.0, dtype=dtype)
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        sixty_four = jnp.asarray(64.0, dtype=dtype)

        rel = pos - center
        r_perp = rel - jnp.sum(rel * axis) * axis
        rho = safe_norm(r_perp)
        rho_over_r = rho / radius

        q_body = quaternion_rotation_matrix(quat)
        d_world = jnp.matmul(q_body, body_axis, precision=_HIGHEST)
        raw_cos_tilt = jnp.sum(d_world * axis)
        cos_tilt = jnp.clip(raw_cos_tilt, -one, one)
        d_perp = d_world - raw_cos_tilt * axis
        sin_tilt = jnp.minimum(safe_norm(d_perp), one)

        tol_r = sixty_four * eps * radius
        has_rho = rho > tol_r
        safe_rho = domain_guard(has_rho, rho, radius)
        e1_rho = r_perp / safe_rho

        tol_d = sixty_four * eps
        has_tilt = sin_tilt > tol_d
        safe_sin = domain_guard(has_tilt, sin_tilt, one)
        e1_tilt = d_perp / safe_sin

        p_world = jnp.matmul(q_body, body_ref, precision=_HIGHEST)
        p_perp = p_world - jnp.sum(p_world * axis) * axis
        p_norm = safe_norm(p_perp)
        has_p = p_norm > tol_d
        safe_p = domain_guard(has_p, p_norm, one)
        e1_body = jnp.where(has_p, p_perp / safe_p, tube_e1)

        e1 = jnp.where(has_rho, e1_rho, jnp.where(has_tilt, e1_tilt, e1_body))
        e2 = jnp.cross(axis, e1)
        q_frame = jnp.stack((e1, e2, axis), axis=1)

        if self.include_azimuthal:
            axis_radial = jnp.clip(jnp.sum(d_world * e1), -one, one)
            axis_azimuthal = jnp.clip(jnp.sum(d_world * e2), -one, one)
            dynamic_features = jnp.stack(
                (rho_over_r, cos_tilt, sin_tilt, axis_radial, axis_azimuthal),
                axis=0,
            )
        else:
            dynamic_features = jnp.stack((rho_over_r, cos_tilt, sin_tilt), axis=0)

        if self.static_shape_features.shape[0] > 0:
            raw_features = jnp.concatenate(
                (dynamic_features, self.static_shape_features.astype(dtype)),
                axis=0,
            )
        else:
            raw_features = dynamic_features
        return raw_features, q_frame


# ---------------------------------------------------------------------------
# Support envelope, support evidence, plan, and frozen prepared deployment
# ---------------------------------------------------------------------------


@final
class ResistanceSupportEnvelope(StrictModule, NonTrainableState):
    """Closed feature-space support envelope certified for a learned resistance model."""

    __strict_contract__ = True

    lower_bounds: Float64[_FeatureDim]
    upper_bounds: Float64[_FeatureDim]
    feature_names: Identifiers[_FeatureDim] = eqx.field(static=True)
    maximum_reynolds: float = eqx.field(static=True)
    reference_length_m: float = eqx.field(static=True)
    schema_id: Identifier = eqx.field(static=True)
    normalizer_id: Identifier = eqx.field(static=True)
    training_preparation_id: Identifier = eqx.field(static=True)
    envelope_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        lower_bounds: ConvertibleToArray,
        upper_bounds: ConvertibleToArray,
        maximum_reynolds: float,
        reference_length_m: float,
        schema_id: str,
        normalizer_id: str,
        training_preparation_id: str,
    ) -> None:
        names = unique_identifiers(feature_names, "feature_names")
        scope = Scope()
        lo_host = as_host_array(
            lower_bounds, HostFloat64[_FeatureDim], "lower_bounds", scope=scope
        )
        hi_host = as_host_array(
            upper_bounds, HostFloat64[_FeatureDim], "upper_bounds", scope=scope
        )
        if lo_host.shape != (len(names),):
            raise ValueError(
                "lower_bounds and upper_bounds length must match feature_names."
            )
        if not np.all(np.isfinite(lo_host)) or not np.all(np.isfinite(hi_host)):
            raise ValueError("Resistance support bounds must be finite.")
        if bool(np.any(lo_host > hi_host)):
            raise ValueError("Resistance support requires lower_bounds <= upper_bounds.")

        max_re = _validate_positive_float(maximum_reynolds, "maximum_reynolds")
        ref_len = _validate_positive_float(reference_length_m, "reference_length_m")
        schema = normalized_identifier(schema_id, "schema_id")
        normalizer = normalized_identifier(normalizer_id, "normalizer_id")
        training_prep = normalized_identifier(
            training_preparation_id, "training_preparation_id"
        )

        lo_arr = jnp.asarray(lo_host, dtype=jnp.float64)
        hi_arr = jnp.asarray(hi_host, dtype=jnp.float64)
        self.lower_bounds = lo_arr
        self.upper_bounds = hi_arr
        self.feature_names = names
        self.maximum_reynolds = max_re
        self.reference_length_m = ref_len
        self.schema_id = schema
        self.normalizer_id = normalizer
        self.training_preparation_id = training_prep
        self.envelope_id = canonical_fingerprint(
            {
                "kind": "resistance-support-envelope",
                "feature_names": list(names),
                "lower_bounds": array_tree_fingerprint(lo_arr),
                "upper_bounds": array_tree_fingerprint(hi_arr),
                "maximum_reynolds": max_re,
                "reference_length_m": ref_len,
                "schema_id": schema,
                "normalizer_id": normalizer,
                "training_preparation_id": training_prep,
            }
        )

    @property
    def feature_count(self) -> int:
        """Number of declared input features covered by this envelope."""
        return len(self.feature_names)


@final
class ResistanceSupportEvidence(StrictModule, NonTrainableState):
    """Per-evaluation support, Cholesky-diagonal, conditioning, and finiteness evidence."""

    __strict_contract__ = True

    signed_margins: Float[_FeatureDim]
    min_margin: Float[Scalar]
    within_support: Bool[Scalar]
    min_cholesky_diagonal: Float[Scalar]
    condition_number: Float[Scalar]
    model_output_finite: Bool[Scalar]
    finite: Bool[Scalar]
    successful: Bool[Scalar]
    envelope_id: Identifier = eqx.field(static=True)
    normalizer_id: Identifier = eqx.field(static=True)
    model_artifact_id: Identifier | None = eqx.field(static=True)


def _validate_surrogate_plan_compatibility(
    normalizer: TrainOnlyNormalizer,
    cholesky_output_normalizer: TrainOnlyNormalizer | None,
    support: ResistanceSupportEnvelope,
    feature_extractor: CholeskyResistanceFeatureExtractor,
    /,
) -> None:
    if support.normalizer_id != normalizer.normalizer_id:
        raise ValueError("Support normalizer_id does not match normalizer.")
    if support.schema_id != normalizer.provenance.schema_id:
        raise ValueError("Support schema_id does not match normalizer provenance.")
    if normalizer.mean.shape != (support.feature_count,) or (
        normalizer.scale.shape != (support.feature_count,)
    ):
        raise ValueError(
            "Feature normalizer shape does not match support envelope feature count."
        )
    if cholesky_output_normalizer is not None:
        if cholesky_output_normalizer.mean.shape != (_PACKED_CHOLESKY_SIZE,) or (
            cholesky_output_normalizer.scale.shape != (_PACKED_CHOLESKY_SIZE,)
        ):
            raise ValueError(
                "cholesky_output_normalizer must have shape (21,) matching "
                "packed 6x6 Cholesky coordinates."
            )
        if (
            cholesky_output_normalizer.provenance.partition_id
            != normalizer.provenance.partition_id
        ):
            raise ValueError(
                "cholesky_output_normalizer must share the leakage-safe partition "
                "provenance of the feature normalizer."
            )
    if (
        isinstance(feature_extractor, TubeBodyResistanceFeatures)
        and len(feature_extractor.feature_names) != support.feature_count
    ):
        raise ValueError(
            "TubeBodyResistanceFeatures feature count does not match support envelope."
        )


@final
class LearnedResistanceSurrogatePlan(StrictModule, NonTrainableState):
    """Leakage-safe, SPD-constrained 6x6 hydrodynamic resistance surrogate plan."""

    normalizer: TrainOnlyNormalizer
    cholesky_output_normalizer: TrainOnlyNormalizer | None
    support: ResistanceSupportEnvelope
    feature_extractor: CholeskyResistanceFeatureExtractor
    viscosity_pa_s: float = eqx.field(static=True)
    minimum_diagonal: float = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)
    strict_support: bool = eqx.field(static=True)
    symmetry_tolerance: float = eqx.field(static=True)
    semantic_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        normalizer: TrainOnlyNormalizer,
        support: ResistanceSupportEnvelope,
        feature_extractor: CholeskyResistanceFeatureExtractor,
        *,
        viscosity_pa_s: float,
        cholesky_output_normalizer: TrainOnlyNormalizer | None = None,
        minimum_diagonal: float = 1.0e-5,
        includes_lubrication: bool = False,
        strict_support: bool = False,
        symmetry_tolerance: float = 1.0e-2,
        semantic_id: str | None = None,
        plan_id: str | None = None,
    ) -> None:
        if not callable(feature_extractor):
            raise TypeError("feature_extractor must be callable.")
        mu = _validate_positive_float(viscosity_pa_s, "viscosity_pa_s")
        min_diag = _validate_positive_float(minimum_diagonal, "minimum_diagonal")
        sym_tol = _validate_nonnegative_float(symmetry_tolerance, "symmetry_tolerance")
        if not isinstance(includes_lubrication, bool):
            raise TypeError("includes_lubrication must be a bool.")
        if not isinstance(strict_support, bool):
            raise TypeError("strict_support must be a bool.")

        _validate_surrogate_plan_compatibility(
            normalizer,
            cholesky_output_normalizer,
            support,
            feature_extractor,
        )

        generated = canonical_fingerprint(
            {
                "kind": "learned-resistance-surrogate-plan",
                "normalizer": normalizer.normalizer_id,
                "normalizer_provenance": normalizer.provenance.provenance_id,
                "cholesky_output_normalizer": (
                    None
                    if cholesky_output_normalizer is None
                    else cholesky_output_normalizer.normalizer_id
                ),
                "support": support.envelope_id,
                "feature_extractor": _extractor_identity(feature_extractor),
                "viscosity_pa_s": mu,
                "minimum_diagonal": min_diag,
                "includes_lubrication": includes_lubrication,
                "strict_support": strict_support,
                "symmetry_tolerance": sym_tol,
                "semantic_id": semantic_id,
            }
        )
        resolved_plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )
        resolved_semantic_id = (
            resolved_plan_id
            if semantic_id is None
            else normalized_identifier(semantic_id, "semantic_id")
        )

        self.normalizer = normalizer
        self.cholesky_output_normalizer = cholesky_output_normalizer
        self.support = support
        self.feature_extractor = feature_extractor
        self.viscosity_pa_s = mu
        self.minimum_diagonal = min_diag
        self.includes_lubrication = includes_lubrication
        self.strict_support = strict_support
        self.symmetry_tolerance = sym_tol
        self.semantic_id = resolved_semantic_id
        self.plan_id = resolved_plan_id

    def _validate_model_sizes(self, model: AbstractArrayModel, /) -> None:
        expected_in = self.support.feature_count
        if model.in_size != expected_in or model.out_size != _PACKED_CHOLESKY_SIZE:
            raise ValueError(
                "Hydrodynamic-resistance surrogate model must have sizes "
                f"{expected_in}->{_PACKED_CHOLESKY_SIZE}; "
                f"got {model.in_size}->{model.out_size}."
            )

    def _evaluate_support_and_normalize(
        self,
        raw_features: Array,
        q_frame: Array,
        pose_valid: Array,
        pose_dtype: np.dtype,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Compute support margins and clamp out-of-support inputs before model call."""
        feat_dtype = inexact_result_type(raw_features.dtype, pose_dtype)
        raw_f = raw_features.astype(feat_dtype)
        lo = self.support.lower_bounds.astype(feat_dtype)
        hi = self.support.upper_bounds.astype(feat_dtype)
        reported_f = jnp.where(pose_valid, raw_f, jnp.asarray(jnp.nan, dtype=feat_dtype))
        signed_margins = jnp.minimum(reported_f - lo, hi - reported_f)
        min_margin = jnp.min(signed_margins)

        features_finite = pose_valid & jnp.all(jnp.isfinite(raw_f))
        q_frame_finite = pose_valid & jnp.all(jnp.isfinite(q_frame))
        within_support = features_finite & (
            min_margin >= jnp.asarray(0.0, dtype=feat_dtype)
        )

        # Clamp out-of-support or nonfinite inputs to train-only mean before
        # invoking the network so NaNs or wild extrapolations never leak.
        norm_dtype = self.normalizer.mean.dtype
        fallback_features = self.normalizer.mean.astype(norm_dtype)
        finite_norm_f = jnp.where(
            features_finite, raw_f.astype(norm_dtype), fallback_features
        )
        safe_features = jnp.where(within_support, finite_norm_f, fallback_features)
        normalized = self.normalizer.normalize(safe_features)
        return (
            signed_margins,
            min_margin,
            features_finite,
            q_frame_finite,
            within_support,
            normalized,
        )

    def _decode_cholesky_resistance(
        self,
        model: AbstractArrayModel,
        normalized: Array,
        pose_dtype: np.dtype,
        /,
    ) -> tuple[Array, Array, Array, np.dtype]:
        """Invoke model and map 21 Cholesky outputs to canonical-frame SPD resistance."""
        norm_dtype = self.normalizer.mean.dtype
        model_dtype = _model_floating_dtype(model, norm_dtype)
        raw_output = jnp.asarray(model(normalized.astype(model_dtype), key=None))
        if raw_output.shape != (_PACKED_CHOLESKY_SIZE,):
            raise ValueError(
                "Hydrodynamic-resistance surrogate model output must have shape (21,); "
                f"got {raw_output.shape}."
            )
        if not jnp.issubdtype(raw_output.dtype, jnp.floating):
            raise TypeError(
                "Hydrodynamic-resistance surrogate model output must be real floating."
            )

        out_norm = self.cholesky_output_normalizer
        work_dtype = inexact_result_type(
            pose_dtype,
            raw_output.dtype,
            norm_dtype,
            norm_dtype if out_norm is None else out_norm.mean.dtype,
        )
        if out_norm is not None:
            cholesky_coords = out_norm.denormalize(
                raw_output.astype(out_norm.mean.dtype)
            ).astype(work_dtype)
        else:
            cholesky_coords = raw_output.astype(work_dtype)

        model_output_finite = jnp.all(jnp.isfinite(raw_output)) & jnp.all(
            jnp.isfinite(cholesky_coords)
        )
        safe_coords = domain_guard(
            model_output_finite,
            cholesky_coords,
            jnp.zeros((_PACKED_CHOLESKY_SIZE,), dtype=work_dtype),
        )

        transform = PositiveDefiniteTransform(minimum_diagonal=self.minimum_diagonal)
        factor = transform.factor(safe_coords)
        min_cholesky_diag = jnp.min(jnp.diagonal(factor, axis1=-2, axis2=-1))
        r_nondim = jnp.matmul(factor, jnp.swapaxes(factor, -1, -2), precision=_HIGHEST)
        r_canonical = _rescale_resistance_6x6(
            r_nondim, self.viscosity_pa_s, self.support.reference_length_m
        )
        return r_canonical, min_cholesky_diag, model_output_finite, work_dtype

    @checked
    def predict_with_evidence(
        self,
        model: AbstractArrayModel,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        model_artifact_id: str | None = None,
    ) -> tuple[GrandResistanceResult, ResistanceSupportEvidence]:
        """Predict SPD 6x6 world-frame resistance with full support and audit evidence."""
        self._validate_model_sizes(model)
        artifact_id = (
            None
            if model_artifact_id is None
            else normalized_identifier(model_artifact_id, "model_artifact_id")
        )

        pos, ori_arr, quat, q_body, pose_valid, pose_dtype = (
            _normalize_pose_to_quaternion(position, orientation)
        )
        safe_pos = domain_guard(pose_valid, pos, jnp.zeros((3,), dtype=pose_dtype))
        raw_features, q_frame = _extract_features_and_frame(
            self.feature_extractor,
            safe_pos,
            quat,
            q_body,
            self.support.feature_count,
        )
        (
            signed_margins,
            min_margin,
            features_finite,
            q_frame_finite,
            within_support,
            normalized,
        ) = self._evaluate_support_and_normalize(
            raw_features, q_frame, pose_valid, pose_dtype
        )
        r_canonical, min_cholesky_diag, model_output_finite, work_dtype = (
            self._decode_cholesky_resistance(model, normalized, pose_dtype)
        )

        safe_q_frame = domain_guard(
            q_frame_finite,
            q_frame.astype(work_dtype),
            jnp.eye(3, dtype=work_dtype),
        )
        r_world_raw = rotate_resistance_6x6(r_canonical, safe_q_frame)
        analysis = analyze_resistance_matrix(
            r_world_raw, symmetry_tolerance=self.symmetry_tolerance
        )

        if background_velocity_fn is None:
            bg_wrench_raw = jnp.zeros((6,), dtype=work_dtype)
            bg_finite = jnp.asarray(True, dtype=jnp.bool_)
        else:
            bg_wrench_raw = _leading_background_wrench(
                background_velocity_fn, safe_pos, r_world_raw
            )
            bg_finite = jnp.all(jnp.isfinite(bg_wrench_raw))

        finite = (
            features_finite
            & q_frame_finite
            & model_output_finite
            & analysis.finite
            & bg_finite
        )
        successful = within_support & finite & analysis.is_spd

        deps = (pos.astype(work_dtype), ori_arr.astype(work_dtype))
        r_world, bg_wrench = guard_derivative_validity(
            (r_world_raw, bg_wrench_raw),
            successful,
            dependencies=deps,
            failure="status",
            message=(
                "Hydrodynamic resistance surrogate derivative is invalid outside "
                "declared support or on nonfinite evaluations."
            ),
        )

        admissibility = _build_surrogate_admissibility(
            analysis,
            min_margin=min_margin,
            features_finite=features_finite,
            q_frame_finite=q_frame_finite,
            model_output_finite=model_output_finite,
            bg_finite=bg_finite,
            within_support=within_support,
            plan_id=self.plan_id,
        )
        result = GrandResistanceResult(
            resistance_6x6=r_world,
            background_wrench_6=bg_wrench,
            reference_center=pos.astype(work_dtype),
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.includes_lubrication,
            linear_result=None,
            admissibility=admissibility,
        )
        reported_diag = jnp.where(
            model_output_finite,
            min_cholesky_diag,
            jnp.asarray(jnp.nan, dtype=work_dtype),
        )
        evidence = ResistanceSupportEvidence(
            signed_margins=signed_margins.astype(work_dtype),
            min_margin=min_margin.astype(work_dtype),
            within_support=within_support,
            min_cholesky_diagonal=reported_diag,
            condition_number=analysis.condition_number.astype(work_dtype),
            model_output_finite=model_output_finite,
            finite=finite,
            successful=successful,
            envelope_id=self.support.envelope_id,
            normalizer_id=self.normalizer.normalizer_id,
            model_artifact_id=artifact_id,
        )
        return result, evidence

    @checked
    def prepare(
        self,
        model: AbstractArrayModel,
        numeric_revision: NumericRevision,
        /,
        *,
        model_artifact_id: str,
    ) -> PreparedLearnedResistanceSurrogate:
        """Validate ``numeric_revision`` against ``model`` and return a frozen surrogate."""
        self._validate_model_sizes(model)
        artifact_id = normalized_identifier(model_artifact_id, "model_artifact_id")
        expected = hydrodynamic_resistance_numeric_revision(self.semantic_id, model)
        if (
            numeric_revision.semantic_id != self.semantic_id
            or numeric_revision.revision_id != expected.revision_id
        ):
            raise ValueError(
                "Numeric revision does not match the surrogate plan semantics and model."
            )
        frozen_model = model if isinstance(model, FrozenModel) else FrozenModel(model)
        return PreparedLearnedResistanceSurrogate(
            frozen_model,
            numeric_revision,
            self,
            model_artifact_id=artifact_id,
        )


@final
class PreparedLearnedResistanceSurrogate(
    AbstractHydrodynamicResistancePlan, ExplicitFreeze
):
    """Frozen, support-aware learned 6x6 hydrodynamic resistance deployment plan."""

    model: FrozenModel
    numeric_revision: NumericRevision
    plan: LearnedResistanceSurrogatePlan
    model_artifact_id: str = eqx.field(static=True)
    includes_lubrication: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: FrozenModel,
        numeric_revision: NumericRevision,
        plan: LearnedResistanceSurrogatePlan,
        /,
        *,
        model_artifact_id: str,
    ) -> None:
        plan._validate_model_sizes(model)
        artifact_id = normalized_identifier(model_artifact_id, "model_artifact_id")
        expected = hydrodynamic_resistance_numeric_revision(
            plan.semantic_id, model.as_trainable()
        )
        if (
            numeric_revision.semantic_id != plan.semantic_id
            or numeric_revision.revision_id != expected.revision_id
        ):
            raise ValueError(
                "Frozen model numeric revision does not match the surrogate plan."
            )
        self.model = model
        self.numeric_revision = numeric_revision
        self.plan = plan
        self.model_artifact_id = artifact_id
        self.includes_lubrication = plan.includes_lubrication
        self.plan_id = canonical_fingerprint(
            {
                "kind": "prepared-learned-resistance-surrogate",
                "plan": plan.plan_id,
                "numeric_revision": numeric_revision.revision_id,
                "model_artifact_id": artifact_id,
                "normalizer": plan.normalizer.normalizer_id,
                "support": plan.support.envelope_id,
                "includes_lubrication": plan.includes_lubrication,
                "strict_support": plan.strict_support,
            }
        )

    @property
    def prepared_id(self) -> str:
        """Canonical identity of this frozen resistance surrogate deployment."""
        return self.plan_id

    def evaluate_with_evidence(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> tuple[GrandResistanceResult, ResistanceSupportEvidence]:
        """Evaluate frozen resistance together with support and conditioning evidence."""
        del geometry
        return self.plan.predict_with_evidence(
            self.model,
            position,
            orientation,
            background_velocity_fn=background_velocity_fn,
            model_artifact_id=self.model_artifact_id,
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
        """Evaluate world-frame 6x6 SPD resistance, enforcing strict support if configured."""
        result, evidence = self.evaluate_with_evidence(
            position,
            orientation,
            background_velocity_fn=background_velocity_fn,
            geometry=geometry,
        )
        if self.plan.strict_support:
            checked_resistance = eqx.error_if(
                result.resistance_6x6,
                ~evidence.within_support,
                "Learned hydrodynamic resistance surrogate evaluation is outside "
                "declared support.",
            )
            checked_resistance = eqx.error_if(
                checked_resistance,
                ~evidence.finite,
                "Learned hydrodynamic resistance surrogate produced a nonfinite "
                "resistance matrix.",
            )
            return eqx.tree_at(
                lambda res: res.resistance_6x6,
                result,
                checked_resistance,
            )
        return result


__all__ = [
    "CholeskyResistanceFeatureExtractor",
    "LearnedResistanceSurrogatePlan",
    "PreparedLearnedResistanceSurrogate",
    "ResistanceSupportEnvelope",
    "ResistanceSupportEvidence",
    "TubeBodyResistanceFeatures",
    "hydrodynamic_resistance_numeric_revision",
    "pack_spd_cholesky_targets",
]
