#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Multi-DOF ``BALL`` and ``D6`` joint laws, limits, drives, and motor envelopes.

Provides pure-JAX, branchless constitutive laws for multi-DOF articulated joints:

* :class:`JointDrivePerformanceEnvelope` and :func:`clamp_drive_impulse_envelope`:
  closed-form implicit DC-motor velocity-effort
  ``|I| <= I_max - c_r |v_post|`` and back-EMF
  ``|v_post| <= v_max - g_se |I|`` bounds on ``v_post = v_0 + (I - I_0) r``.
* :class:`SwingConeLimitPlan` / :class:`PreparedSwingConeLimits`: tan-quarter-angle
  ``(4 atan2(sy, 1 + sw), 4 atan2(sz, 1 + sw))`` elliptical swing cone projection
  (:func:`ellipse_clamp`) with exact analytical Jacobian and antipodal guard.
* :class:`SwingPyramidLimitPlan` / :class:`PreparedSwingPyramidLimits`: four
  asymmetric swing planes on ``(alpha_y, alpha_z)``.
* :class:`D6JointLimitPlan` / :class:`PreparedD6JointLimits`: unified 3 linear +
  twist pair + swing cone/pyramid unilateral rows ``(J_limit, gap, active_mask)``
  in ``R^nv`` with sparse DOF indexing for ``O(m * depth)`` mass whitening.
* :class:`MultiDOFJointDrivePlan` / :class:`PreparedMultiDOFJointDrives`:
  ``"slerp"`` (with exact 3x3 symmetric decoupling via
  :func:`~phydrax.linalg.eigen.self_adjoint_spectrum` and
  :class:`~phydrax.linalg.SmallLinearSolvePlan`), ``"swing-twist"``, and
  ``"axis-independent"`` drives in ``"implicit-diagonal"`` or
  ``"box-constrained"`` mode with optional :class:`JointDrivePerformanceEnvelope`.
* :class:`MultiDOFJointDampingPlan`, :class:`MultiDOFJointFrictionPlan`, and
  :class:`MultiDOFVelocityLimitPlan` operating on ``BALL`` and ``D6`` joints.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._admissibility import domain_guard, safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    ArraySpace,
    DenseLinearOperator,
    determinant_small_linear,
    FunctionLinearOperator,
    OperatorProperties,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...linalg.eigen import Eigenproblem, self_adjoint_spectrum
from ...typing import checked, parse
from ._reduced_articulation import PreparedReducedArticulation
from ._rigid_body import (
    _normalize_quaternion,
    _principal_angle,
    _quaternion_conjugate,
    _quaternion_multiply,
    _quaternion_relative_rotation_vector,
    quaternion_rotation_matrix,
)
from ._rigid_joints import D6RotationMode, RigidJointKind


type AngularLimitKind = Literal["swing-cone", "swing-pyramid", "twist-pair"]
type MultiDOFDriveKind = Literal["slerp", "swing-twist", "axis-independent"]
type JointDriveMode = Literal["implicit-diagonal", "box-constrained"]

_SYMMETRIC_3X3_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    evidence={"self_adjoint": "construction"},
)


# ---------------------------------------------------------------------------
# Host-side validation helpers.
# ---------------------------------------------------------------------------


def _unique_joint_ids(value: ArrayLike, owner: str, /) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"{owner} joint_ids must be a rank-1 array.")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{owner} joint_ids must contain integer IDs.")
    ids = arr.astype(np.int64, copy=False)
    if np.unique(ids).size != ids.size:
        raise ValueError(f"{owner} joint_ids must be unique.")
    return ids


def _numeric_float64(value: ArrayLike, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError(f"{name} must be numeric.")
    return raw.astype(np.float64, copy=False)


def _broadcast_1d(
    value: ArrayLike,
    count: int,
    name: str,
    /,
    *,
    allow_inf: bool = False,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    arr = _numeric_float64(value, name)
    if arr.ndim == 0:
        arr = np.full((count,), arr, dtype=np.float64)
    elif arr.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},).")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN.")
    if not allow_inf and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    return arr


def _broadcast_3d(
    value: ArrayLike,
    count: int,
    name: str,
    /,
    *,
    allow_inf: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    arr = _numeric_float64(value, name)
    shape = (count, 3)
    if arr.ndim == 0:
        arr = np.full(shape, arr, dtype=np.float64)
    elif arr.shape == (3,):
        arr = np.broadcast_to(arr, shape).copy()
    elif arr.shape == (count,):
        arr = np.broadcast_to(arr[:, None], shape).copy()
    elif arr.shape != shape:
        raise ValueError(f"{name} must be scalar, (3,), ({count},), or ({count}, 3).")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN.")
    if not allow_inf and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def _broadcast_6d(
    value: ArrayLike,
    count: int,
    name: str,
    /,
    *,
    allow_inf: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    arr = _numeric_float64(value, name)
    shape = (count, 6)
    if arr.ndim == 0:
        arr = np.full(shape, arr, dtype=np.float64)
    elif arr.shape == (count,):
        arr = np.broadcast_to(arr[:, None], shape).copy()
    elif arr.shape == (3,):
        out = np.zeros(shape, dtype=np.float64)
        out[:, 3:] = arr[None, :]
        arr = out
    elif arr.shape == (count, 3):
        out = np.zeros(shape, dtype=np.float64)
        out[:, 3:] = arr
        arr = out
    elif arr.shape == (6,):
        arr = np.broadcast_to(arr, shape).copy()
    elif arr.shape != shape:
        raise ValueError(
            f"{name} must be scalar, ({count},), (3,), ({count}, 3), (6,), or ({count}, 6)."
        )
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN.")
    if not allow_inf and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def _validate_bound_pair(
    lower: np.ndarray,
    upper: np.ndarray,
    name: str,
    /,
    *,
    strict: bool = False,
    max_abs: float | None = None,
) -> None:
    if np.any(lower == np.inf) or np.any(upper == -np.inf):
        raise ValueError(f"{name} cannot use +inf lower or -inf upper bounds.")
    bad_order = (lower >= upper) if strict else (lower > upper)
    if np.any(bad_order):
        relation = "strictly below" if strict else "at most"
        raise ValueError(f"{name} lower bounds must lie {relation} upper bounds.")
    if max_abs is not None:
        fin_lo = np.isfinite(lower)
        fin_hi = np.isfinite(upper)
        if np.any(np.abs(lower[fin_lo]) >= max_abs) or np.any(
            np.abs(upper[fin_hi]) >= max_abs
        ):
            raise ValueError(
                f"Finite {name} bounds must have magnitude strictly less than {max_abs}."
            )


def _positive_tolerance(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float.")
    tol = float(value)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return tol


def _nonnegative_scalar(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return val


def _float_hex(value: float, /) -> str:
    return float.hex(float(value))


# ---------------------------------------------------------------------------
# Multi-DOF articulation binding helper.
# ---------------------------------------------------------------------------


class _ResolvedMultiDOFJoints(NamedTuple):
    edge_indices: np.ndarray
    joint_kinds: np.ndarray
    lin_q_dofs: np.ndarray  # (count, 3) int32, -1 if locked
    lin_v_dofs: np.ndarray  # (count, 3) int32, -1 if locked
    rot_q_offsets: np.ndarray  # (count,) int32, -1 if locked
    rot_q_widths: np.ndarray  # (count,) int32
    rot_v_dofs: np.ndarray  # (count, 3) int32, -1 if locked
    rot_modes: tuple[D6RotationMode, ...]


def _resolve_multidof_joints(
    articulation: PreparedReducedArticulation,
    joint_ids: np.ndarray,
    owner: str,
    /,
    *,
    require_spherical: bool = False,
) -> _ResolvedMultiDOFJoints:
    """Resolve scientific joint IDs of ``BALL`` / ``D6`` edges to DOF maps."""

    count = joint_ids.size
    edge_by_id = {
        int(identifier): edge
        for edge, identifier in enumerate(
            np.asarray(articulation.joint_ids, dtype=np.int64)
        )
    }
    edge_indices = np.empty((count,), dtype=np.int32)
    joint_kinds = np.empty((count,), dtype=np.int32)
    lin_q = np.full((count, 3), -1, dtype=np.int32)
    lin_v = np.full((count, 3), -1, dtype=np.int32)
    rot_q_off = np.full((count,), -1, dtype=np.int32)
    rot_q_wid = np.zeros((count,), dtype=np.int32)
    rot_v = np.full((count, 3), -1, dtype=np.int32)
    rot_modes: list[D6RotationMode] = []

    for row, identifier in enumerate(joint_ids.tolist()):
        edge = edge_by_id.get(int(identifier))
        if edge is None:
            raise ValueError(
                f"{owner} joint ID {int(identifier)} is not an articulation edge."
            )
        kind = articulation._kind_order[edge]
        if kind not in (int(RigidJointKind.BALL), int(RigidJointKind.D6)):
            raise ValueError(
                f"{owner} joint ID {int(identifier)} must be a BALL or D6 joint."
            )
        edge_indices[row] = edge
        joint_kinds[row] = kind
        q_start = articulation.joint_configuration_slices[edge].start
        v_start = articulation.joint_velocity_slices[edge].start
        if kind == int(RigidJointKind.BALL):
            rot_q_off[row] = q_start
            rot_q_wid[row] = 4
            rot_v[row, 0] = v_start
            rot_v[row, 1] = v_start + 1
            rot_v[row, 2] = v_start + 2
            rot_modes.append("spherical")
            continue

        mask = articulation.edge_d6_translation_masks[edge]
        mode = articulation.edge_d6_rotation_modes[edge]
        if require_spherical and mode != "spherical":
            raise ValueError(
                f"{owner} joint ID {int(identifier)} requires spherical rotation; "
                f"got D6 rotation_mode={mode!r}."
            )
        t_cursor = 0
        for axis_idx, enabled in enumerate(mask):
            if enabled:
                lin_q[row, axis_idx] = q_start + t_cursor
                lin_v[row, axis_idx] = v_start + t_cursor
                t_cursor += 1
        rot_q_start = q_start + t_cursor
        rot_v_start = v_start + t_cursor
        match mode:
            case "none":
                rot_q_off[row] = -1
                rot_q_wid[row] = 0
            case "axial-1":
                rot_q_off[row] = rot_q_start
                rot_q_wid[row] = 1
                rot_v[row, 2] = rot_v_start
            case "euler-2":
                rot_q_off[row] = rot_q_start
                rot_q_wid[row] = 2
                rot_v[row, 0] = rot_v_start
                rot_v[row, 1] = rot_v_start + 1
            case "spherical":
                rot_q_off[row] = rot_q_start
                rot_q_wid[row] = 4
                rot_v[row, 0] = rot_v_start
                rot_v[row, 1] = rot_v_start + 1
                rot_v[row, 2] = rot_v_start + 2
            case unknown:
                assert_never(unknown)
        rot_modes.append(mode)

    return _ResolvedMultiDOFJoints(
        edge_indices=edge_indices,
        joint_kinds=joint_kinds,
        lin_q_dofs=lin_q,
        lin_v_dofs=lin_v,
        rot_q_offsets=rot_q_off,
        rot_q_widths=rot_q_wid,
        rot_v_dofs=rot_v,
        rot_modes=tuple(rot_modes),
    )


def _extract_spherical_quaternions(
    configuration: Array,
    rot_q_offsets: Array,
    has_spherical: Array,
    /,
) -> Array:
    """Gather ``(count, 4)`` unit quaternions for spherical joints (identity elsewhere)."""

    dtype = configuration.dtype
    count = rot_q_offsets.shape[0]
    identity = jnp.broadcast_to(
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype), (count, 4)
    )
    if count == 0 or configuration.shape[0] < 4:
        return identity
    max_start = configuration.shape[0] - 4
    safe_start = jnp.clip(rot_q_offsets, 0, max_start)
    offsets = safe_start[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]
    gathered = configuration[offsets]
    return _normalize_quaternion(jnp.where(has_spherical[:, None], gathered, identity))


# ---------------------------------------------------------------------------
# DC-Motor Performance Envelope & Branchless Impulse Clamping.
# ---------------------------------------------------------------------------


@final
class DriveEnvelopeClampResult(StrictModule):
    """Result and saturation evidence of implicit DC-motor impulse clamping."""

    impulse: Array
    post_velocity: Array
    lower_bound: Array
    upper_bound: Array
    effort_saturated: Array
    velocity_saturated: Array
    infeasible_overspeed: Array
    finite: Array


def _linear_le_interval(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return exact interval ``(lo, hi)`` solving ``a * x <= b`` (empty if ``lo > hi``)."""

    dtype = jnp.result_type(a, b)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    pos_a = a > zero
    neg_a = a < zero
    nz_a = pos_a | neg_a
    safe_a = domain_guard(nz_a, a, one)
    b_finite = jnp.isfinite(b)
    safe_b = jnp.where(b_finite, b, zero)
    raw_ratio = safe_b / safe_a
    ratio = jnp.where(
        jnp.isposinf(b),
        jnp.where(pos_a, inf, neg_inf),
        jnp.where(jnp.isneginf(b), jnp.where(pos_a, neg_inf, inf), raw_ratio),
    )
    lo = jnp.where(
        pos_a,
        neg_inf,
        jnp.where(neg_a, ratio, jnp.where(b >= zero, neg_inf, inf)),
    )
    hi = jnp.where(
        pos_a,
        ratio,
        jnp.where(neg_a, inf, jnp.where(b >= zero, inf, neg_inf)),
    )
    return lo, hi


def _envelope_halfline_bounds(
    delta_v: Array,
    response: Array,
    max_impulse: Array,
    max_velocity: Array,
    c_r: Array,
    g_se: Array,
    *,
    positive_branch: bool,
) -> tuple[Array, Array, Array, Array]:
    """Compute ``(lo_eff, hi_eff, lo_spd, hi_spd)`` on ``I >= 0`` or ``I <= 0``."""

    dtype = delta_v.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    cr = c_r * response
    c_dv = c_r * delta_v
    if positive_branch:
        lo_s1, hi_s1 = _linear_le_interval(response + g_se, delta_v + max_velocity)
        lo_s2, hi_s2 = _linear_le_interval(g_se - response, max_velocity - delta_v)
        lo_e1, hi_e1 = _linear_le_interval(cr + one, c_dv + max_impulse)
        lo_e2, hi_e2 = _linear_le_interval(one - cr, max_impulse - c_dv)
        lo_spd = jnp.maximum(zero, jnp.maximum(lo_s1, lo_s2))
        hi_spd = jnp.minimum(inf, jnp.minimum(hi_s1, hi_s2))
        lo_eff = jnp.maximum(zero, jnp.maximum(lo_e1, lo_e2))
        hi_eff = jnp.minimum(inf, jnp.minimum(hi_e1, hi_e2))
    else:
        lo_s1, hi_s1 = _linear_le_interval(-(response + g_se), max_velocity - delta_v)
        lo_s2, hi_s2 = _linear_le_interval(response - g_se, delta_v + max_velocity)
        lo_e1, hi_e1 = _linear_le_interval(-(cr + one), max_impulse - c_dv)
        lo_e2, hi_e2 = _linear_le_interval(cr - one, c_dv + max_impulse)
        lo_spd = jnp.maximum(neg_inf, jnp.maximum(lo_s1, lo_s2))
        hi_spd = jnp.minimum(zero, jnp.minimum(hi_s1, hi_s2))
        lo_eff = jnp.maximum(neg_inf, jnp.maximum(lo_e1, lo_e2))
        hi_eff = jnp.minimum(zero, jnp.minimum(hi_e1, hi_e2))
    return lo_eff, hi_eff, lo_spd, hi_spd


def clamp_drive_impulse_envelope(
    v_0: ArrayLike,
    i_0: ArrayLike,
    i_candidate: ArrayLike,
    response: ArrayLike,
    /,
    *,
    max_impulse: ArrayLike = np.inf,
    max_velocity: ArrayLike = np.inf,
    velocity_dependent_resistance: ArrayLike = 0.0,
    speed_effort_gradient: ArrayLike = 0.0,
) -> DriveEnvelopeClampResult:
    """Branchlessly clamp drive impulse ``I`` to the implicit DC-motor envelope.

    Enforces both coupled inequalities on ``v_post(I) = v_0 + (I - i_0) * response``:

    * Velocity-effort derating: ``|I| <= max_impulse - c_r * |v_post|``
    * Back-EMF speed cap: ``|v_post| <= max_velocity - g_se * |I|``

    together with passivity (``sign(I) == sign(i_candidate)`` and
    ``|I| <= |i_candidate|``). When the joint is already overspeeding so no
    passive impulse can satisfy the envelope, returns ``impulse = 0`` with
    ``infeasible_overspeed = True``.
    """

    v0_raw = jnp.asarray(v_0)
    i0_raw = jnp.asarray(i_0)
    ic_raw = jnp.asarray(i_candidate)
    r_raw = jnp.asarray(response)
    imax_raw = jnp.asarray(max_impulse)
    vmax_raw = jnp.asarray(max_velocity)
    cr_raw = jnp.asarray(velocity_dependent_resistance)
    gse_raw = jnp.asarray(speed_effort_gradient)

    dtype = jnp.result_type(
        v0_raw, i0_raw, ic_raw, r_raw, imax_raw, vmax_raw, cr_raw, gse_raw
    )
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    shape = jnp.broadcast_shapes(
        v0_raw.shape,
        i0_raw.shape,
        ic_raw.shape,
        r_raw.shape,
        imax_raw.shape,
        vmax_raw.shape,
        cr_raw.shape,
        gse_raw.shape,
    )
    v0 = jnp.broadcast_to(v0_raw.astype(dtype), shape)
    i0 = jnp.broadcast_to(i0_raw.astype(dtype), shape)
    ic = jnp.broadcast_to(ic_raw.astype(dtype), shape)
    r = jnp.maximum(
        jnp.broadcast_to(r_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
    )
    imax = jnp.maximum(
        jnp.broadcast_to(imax_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
    )
    vmax = jnp.maximum(
        jnp.broadcast_to(vmax_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
    )
    cr = jnp.maximum(
        jnp.broadcast_to(cr_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
    )
    gse = jnp.maximum(
        jnp.broadcast_to(gse_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
    )

    zero = jnp.asarray(0.0, dtype=dtype)
    delta_v = i0 * r - v0

    lo_e_pos, hi_e_pos, lo_s_pos, hi_s_pos = _envelope_halfline_bounds(
        delta_v, r, imax, vmax, cr, gse, positive_branch=True
    )
    lo_e_neg, hi_e_neg, lo_s_neg, hi_s_neg = _envelope_halfline_bounds(
        delta_v, r, imax, vmax, cr, gse, positive_branch=False
    )

    is_pos = ic >= zero
    lo_eff = jnp.where(is_pos, lo_e_pos, lo_e_neg)
    hi_eff = jnp.where(is_pos, hi_e_pos, hi_e_neg)
    lo_spd = jnp.where(is_pos, lo_s_pos, lo_s_neg)
    hi_spd = jnp.where(is_pos, hi_s_pos, hi_s_neg)

    env_lo = jnp.maximum(lo_eff, lo_spd)
    env_hi = jnp.minimum(hi_eff, hi_spd)
    passive_lo = jnp.minimum(zero, ic)
    passive_hi = jnp.maximum(zero, ic)
    lo = jnp.maximum(env_lo, passive_lo)
    hi = jnp.minimum(env_hi, passive_hi)

    infeasible = lo > hi
    safe_lo = jnp.where(infeasible, zero, lo)
    safe_hi = jnp.where(infeasible, zero, hi)
    clamped = jnp.where(infeasible, zero, jnp.clip(ic, safe_lo, safe_hi))
    v_post = v0 + (clamped - i0) * r

    effort_saturated = (~infeasible) & (
        ((ic > hi_eff) & (hi_eff <= hi_spd)) | ((ic < lo_eff) & (lo_eff >= lo_spd))
    )
    velocity_saturated = infeasible | (
        ((ic > hi_spd) & (hi_spd <= hi_eff)) | ((ic < lo_spd) & (lo_spd >= lo_eff))
    )
    inputs_ok = (
        jnp.all(jnp.isfinite(v0))
        & jnp.all(jnp.isfinite(i0))
        & jnp.all(jnp.isfinite(ic))
        & jnp.all(jnp.isfinite(r))
        & jnp.all(~jnp.isnan(imax))
        & jnp.all(~jnp.isnan(vmax))
        & jnp.all(jnp.isfinite(cr))
        & jnp.all(jnp.isfinite(gse))
    )
    finite = inputs_ok & jnp.all(jnp.isfinite(clamped)) & jnp.all(jnp.isfinite(v_post))
    return DriveEnvelopeClampResult(
        clamped,
        v_post,
        env_lo,
        env_hi,
        effort_saturated,
        velocity_saturated,
        infeasible,
        finite,
    )


@final
class JointDrivePerformanceEnvelope(StrictModule, NonTrainableState):
    """Timestep-independent DC-motor velocity-effort and back-EMF envelope.

    Physical parameters:

    * ``max_effort`` (``tau_max >= 0``, may be ``+inf``): stall torque/force.
    * ``max_actuator_velocity`` (``v_max >= 0``, may be ``+inf``): no-load speed.
    * ``velocity_dependent_resistance`` (``c_r >= 0``): torque derating
      ``|tau| <= tau_max - c_r |v_post|`` (in impulse units ``c_I = h * c_r``).
    * ``speed_effort_gradient`` (``g_se >= 0``): back-EMF speed droop
      ``|v_post| <= v_max - g_se |tau|`` (in impulse units ``g_I = g_se / h``).
    """

    max_effort: Array
    max_actuator_velocity: Array
    velocity_dependent_resistance: Array
    speed_effort_gradient: Array
    envelope_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_effort: ArrayLike = np.inf,
        max_actuator_velocity: ArrayLike = np.inf,
        velocity_dependent_resistance: ArrayLike = 0.0,
        speed_effort_gradient: ArrayLike = 0.0,
        envelope_id: str | None = None,
    ) -> None:
        raw_tau = _numeric_float64(max_effort, "max_effort")
        raw_vel = _numeric_float64(max_actuator_velocity, "max_actuator_velocity")
        raw_cr = _numeric_float64(
            velocity_dependent_resistance, "velocity_dependent_resistance"
        )
        raw_gse = _numeric_float64(speed_effort_gradient, "speed_effort_gradient")
        shape = np.broadcast_shapes(
            raw_tau.shape, raw_vel.shape, raw_cr.shape, raw_gse.shape
        )
        tau = np.broadcast_to(raw_tau, shape).copy()
        vel = np.broadcast_to(raw_vel, shape).copy()
        cr = np.broadcast_to(raw_cr, shape).copy()
        gse = np.broadcast_to(raw_gse, shape).copy()
        if np.any(np.isnan(tau)) or np.any(tau < 0.0):
            raise ValueError("max_effort must be nonnegative and not NaN.")
        if np.any(np.isnan(vel)) or np.any(vel < 0.0):
            raise ValueError("max_actuator_velocity must be nonnegative and not NaN.")
        if not np.all(np.isfinite(cr)) or np.any(cr < 0.0):
            raise ValueError(
                "velocity_dependent_resistance must be finite and nonnegative."
            )
        if not np.all(np.isfinite(gse)) or np.any(gse < 0.0):
            raise ValueError("speed_effort_gradient must be finite and nonnegative.")
        generated = canonical_fingerprint(
            {
                "kind": "joint-drive-performance-envelope",
                "values": array_tree_fingerprint(
                    {
                        "max_effort": tau,
                        "max_actuator_velocity": vel,
                        "velocity_dependent_resistance": cr,
                        "speed_effort_gradient": gse,
                    }
                ),
            }
        )
        identifier = generated if envelope_id is None else str(envelope_id)
        if not identifier:
            raise ValueError("envelope_id must be nonempty.")
        self.max_effort = jnp.asarray(tau)
        self.max_actuator_velocity = jnp.asarray(vel)
        self.velocity_dependent_resistance = jnp.asarray(cr)
        self.speed_effort_gradient = jnp.asarray(gse)
        self.envelope_id = identifier

    def _impulse_parameters(
        self, step_size: Array, dtype: np.dtype, /
    ) -> tuple[Array, Array, Array, Array]:
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        dt = step_size.astype(dtype)
        dt_pos = jnp.isfinite(dt) & (dt > zero)
        safe_dt = domain_guard(dt_pos, dt, one)
        tau_max = self.max_effort.astype(dtype)
        v_max = self.max_actuator_velocity.astype(dtype)
        c_r = self.velocity_dependent_resistance.astype(dtype)
        g_se = self.speed_effort_gradient.astype(dtype)
        i_max = jnp.where(
            dt_pos, jnp.where(jnp.isfinite(tau_max), safe_dt * tau_max, tau_max), zero
        )
        c_i = jnp.where(dt_pos, safe_dt * c_r, zero)
        g_i = jnp.where(dt_pos, g_se / safe_dt, zero)
        return i_max, v_max, c_i, g_i

    def clamp_impulse(
        self,
        v_0: ArrayLike,
        i_0: ArrayLike,
        i_candidate: ArrayLike,
        response: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> DriveEnvelopeClampResult:
        """Clamp candidate impulse over timestep ``step_size`` to this envelope."""

        v0 = jnp.asarray(v_0)
        ic = jnp.asarray(i_candidate)
        dt = jnp.asarray(step_size)
        if dt.shape != ():
            raise ValueError("step_size must be scalar.")
        dtype = np.dtype(jnp.result_type(v0, ic, dt))
        if not np.issubdtype(dtype, np.floating):
            dtype = np.dtype(np.float64)
        i_max, v_max, c_i, g_i = self._impulse_parameters(dt, dtype)
        return clamp_drive_impulse_envelope(
            v0,
            i_0,
            ic,
            response,
            max_impulse=i_max,
            max_velocity=v_max,
            velocity_dependent_resistance=c_i,
            speed_effort_gradient=g_i,
        )

    def effective_impulse_bounds(
        self,
        v_0: ArrayLike,
        i_0: ArrayLike,
        response: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> tuple[Array, Array, Array]:
        """Return passive box impulse bounds ``(lower <= 0, upper >= 0, infeasible)``."""

        v0_raw = jnp.asarray(v_0)
        i0_raw = jnp.asarray(i_0)
        r_raw = jnp.asarray(response)
        dt = jnp.asarray(step_size)
        if dt.shape != ():
            raise ValueError("step_size must be scalar.")
        dtype = np.dtype(jnp.result_type(v0_raw, i0_raw, r_raw, dt))
        if not np.issubdtype(dtype, np.floating):
            dtype = np.dtype(np.float64)
        i_max, v_max, c_i, g_i = self._impulse_parameters(dt, dtype)
        shape = jnp.broadcast_shapes(
            v0_raw.shape,
            i0_raw.shape,
            r_raw.shape,
            i_max.shape,
            v_max.shape,
            c_i.shape,
            g_i.shape,
        )
        v0 = jnp.broadcast_to(v0_raw.astype(dtype), shape)
        i0 = jnp.broadcast_to(i0_raw.astype(dtype), shape)
        r = jnp.maximum(
            jnp.broadcast_to(r_raw.astype(dtype), shape), jnp.asarray(0.0, dtype=dtype)
        )
        delta_v = i0 * r - v0
        lo_e_pos, hi_e_pos, lo_s_pos, hi_s_pos = _envelope_halfline_bounds(
            delta_v,
            r,
            jnp.broadcast_to(i_max, shape),
            jnp.broadcast_to(v_max, shape),
            jnp.broadcast_to(c_i, shape),
            jnp.broadcast_to(g_i, shape),
            positive_branch=True,
        )
        lo_e_neg, hi_e_neg, lo_s_neg, hi_s_neg = _envelope_halfline_bounds(
            delta_v,
            r,
            jnp.broadcast_to(i_max, shape),
            jnp.broadcast_to(v_max, shape),
            jnp.broadcast_to(c_i, shape),
            jnp.broadcast_to(g_i, shape),
            positive_branch=False,
        )
        pos_lo = jnp.maximum(lo_e_pos, lo_s_pos)
        pos_hi = jnp.minimum(hi_e_pos, hi_s_pos)
        neg_lo = jnp.maximum(lo_e_neg, lo_s_neg)
        neg_hi = jnp.minimum(hi_e_neg, hi_s_neg)
        pos_ok = pos_lo <= pos_hi
        neg_ok = neg_lo <= neg_hi
        zero = jnp.asarray(0.0, dtype=dtype)
        upper = jnp.where(pos_ok, pos_hi, zero)
        lower = jnp.where(neg_ok, neg_lo, zero)
        infeasible = (~pos_ok) & (~neg_ok)
        return lower, upper, infeasible


# ---------------------------------------------------------------------------
# Swing-twist geometry, tan-quarter-angle ellipse clamp, and exact Jacobians.
# ---------------------------------------------------------------------------


def swing_twist_decomposition(
    quaternion: ArrayLike,
    /,
    *,
    antipodal_tolerance: float = 1.0e-7,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Decompose unit quaternion ``q = q_swing * q_twist`` about local x-axis.

    Returns ``(q_swing, q_twist, twist_angle, swing_y_angle, swing_z_angle,
    antipodal_warning)`` using tan-quarter-angle swing coordinates
    ``(4 atan2(sy, 1 + sw), 4 atan2(sz, 1 + sw))`` with ``sw >= 0``.
    """

    q = _normalize_quaternion(jnp.asarray(quaternion))
    dtype = q.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    tol = jnp.asarray(antipodal_tolerance, dtype=dtype)

    w = q[..., 0]
    x = q[..., 1]
    rho = safe_norm(jnp.stack((w, x), axis=-1), axis=-1)
    antipodal = rho <= tol
    safe_rho = domain_guard(~antipodal, rho, one)

    tw = jnp.where(antipodal, one, w / safe_rho)
    tx = jnp.where(antipodal, zero, x / safe_rho)
    # Canonicalize twist to tw >= 0 so q_swing has sw >= 0.
    flip_t = tw < zero
    tw_c = jnp.where(flip_t, -tw, tw)
    tx_c = jnp.where(flip_t, -tx, tx)
    zeros = jnp.zeros_like(w)
    q_twist = jnp.stack((tw_c, tx_c, zeros, zeros), axis=-1)
    q_swing = _quaternion_multiply(q, _quaternion_conjugate(q_twist))
    # Enforce canonical sw >= 0 so 1 + sw >= 1 everywhere.
    sw_raw = q_swing[..., 0]
    flip_s = sw_raw < zero
    q_swing = jnp.where(flip_s[..., None], -q_swing, q_swing)
    sw = q_swing[..., 0]
    sy = q_swing[..., 2]
    sz = q_swing[..., 3]

    twist_angle = two * jnp.arctan2(tx_c, tw_c)
    swing_y = four * jnp.arctan2(sy, one + sw)
    swing_z = four * jnp.arctan2(sz, one + sw)
    return q_swing, q_twist, twist_angle, swing_y, swing_z, antipodal


def swing_twist_velocity_jacobian(
    quaternion: ArrayLike,
    /,
    *,
    antipodal_tolerance: float = 1.0e-7,
) -> tuple[Array, Array]:
    """Exact analytical 3x3 Jacobian ``d(twist, alpha_y, alpha_z) / d(omega_local)``.

    Maps spatial local angular velocity ``omega_local`` (satisfying
    ``q_dot = 0.5 * (0, omega_local) * q``) to ``(twist_dot, alpha_y_dot, alpha_z_dot)``.
    Returns ``(jacobian, antipodal_warning)`` of shapes ``(..., 3, 3)`` and ``(...,)``.
    """

    q = _normalize_quaternion(jnp.asarray(quaternion))
    dtype = q.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    tol = jnp.asarray(antipodal_tolerance, dtype=dtype)

    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    rho = safe_norm(jnp.stack((w, x), axis=-1), axis=-1)
    antipodal = rho <= tol
    safe_rho = domain_guard(~antipodal, rho, one)
    inv_rho = one / safe_rho
    inv_rho2 = inv_rho * inv_rho

    # Canonical sign for twist ensures sw = rho >= 0 since w >= 0 from _normalize_quaternion.
    sw = jnp.where(antipodal, zero, rho)
    sy = jnp.where(antipodal, y, (y * w - z * x) * inv_rho)
    sz = jnp.where(antipodal, z, (z * w + y * x) * inv_rho)

    # d(theta_twist)/dq = (2 / rho^2) * (-x, w, 0, 0)
    dtw_dq = jnp.stack(
        (-two * x * inv_rho2, two * w * inv_rho2, jnp.zeros_like(w), jnp.zeros_like(w)),
        axis=-1,
    )
    # d(sw)/dq = (w/rho, x/rho, 0, 0)
    dsw_dq = jnp.stack(
        (w * inv_rho, x * inv_rho, jnp.zeros_like(w), jnp.zeros_like(w)),
        axis=-1,
    )
    # d(sy)/dq = ((y - sy * w/rho)/rho, (-z - sy * x/rho)/rho, w/rho, -x/rho)
    dsy_dq = jnp.stack(
        (
            (y - sy * w * inv_rho) * inv_rho,
            (-z - sy * x * inv_rho) * inv_rho,
            w * inv_rho,
            -x * inv_rho,
        ),
        axis=-1,
    )
    # d(sz)/dq = ((z - sz * w/rho)/rho, (y - sz * x/rho)/rho, x/rho, w/rho)
    dsz_dq = jnp.stack(
        (
            (z - sz * w * inv_rho) * inv_rho,
            (y - sz * x * inv_rho) * inv_rho,
            x * inv_rho,
            w * inv_rho,
        ),
        axis=-1,
    )
    one_p_sw = one + sw
    denom_y = one_p_sw * one_p_sw + sy * sy
    denom_z = one_p_sw * one_p_sw + sz * sz
    day_dq = (four / denom_y)[..., None] * (
        one_p_sw[..., None] * dsy_dq - sy[..., None] * dsw_dq
    )
    daz_dq = (four / denom_z)[..., None] * (
        one_p_sw[..., None] * dsz_dq - sz[..., None] * dsw_dq
    )

    grad_q = jnp.stack((dtw_dq, day_dq, daz_dq), axis=-2)  # (..., 3, 4)
    # dq/d(omega_local) = 0.5 * Q_left(q) of shape (..., 4, 3)
    q_left = half * jnp.stack(
        (
            jnp.stack((-x, -y, -z), axis=-1),
            jnp.stack((w, z, -y), axis=-1),
            jnp.stack((-z, w, x), axis=-1),
            jnp.stack((y, -x, w), axis=-1),
        ),
        axis=-2,
    )
    jac = contract("...ij,...jk->...ik", grad_q, q_left)
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), jac.shape)
    jac_safe = jnp.where(antipodal[..., None, None], eye3, jac)
    return jac_safe, antipodal


def _clamp_implicit_drive_terms(
    v_joint: Array,
    tau_local: Array,
    d_aug: Array,
    step_size: Array,
    effort_lower: Array,
    effort_upper: Array,
    performance_envelope: JointDrivePerformanceEnvelope | None,
    effective_response: Array | None,
    /,
) -> tuple[Array, Array]:
    """Clamp implicit-diagonal drive terms using true implicit impulse saturation.

    Evaluates saturation on the actual implicit impulse
    ``I_impl = h * tau_local / (1 + r_eff * d_aug)`` rather than the unscaled
    explicit numerator ``h * tau_local``, zeroing ``d_aug`` only when the
    implicit impulse genuinely exceeds ``[effort_lower, effort_upper]`` or the
    attached :class:`JointDrivePerformanceEnvelope`.
    """
    dtype = tau_local.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    step_pos = jnp.isfinite(step_size) & (step_size > zero)
    safe_dt = domain_guard(step_pos, step_size, one)

    if effective_response is None:
        r_impl = one
        r_env = jnp.zeros_like(v_joint)
    else:
        r_impl = jnp.maximum(effective_response, zero)
        r_env = r_impl
    denom = one + r_impl * jnp.maximum(d_aug, zero)
    i_impl = (safe_dt * tau_local) / denom

    i_lo_box = jnp.where(jnp.isfinite(effort_lower), safe_dt * effort_lower, effort_lower)
    i_hi_box = jnp.where(jnp.isfinite(effort_upper), safe_dt * effort_upper, effort_upper)

    if performance_envelope is not None:
        clamped = performance_envelope.clamp_impulse(
            v_joint,
            jnp.zeros_like(v_joint),
            i_impl,
            r_env,
            safe_dt,
        )
        sat_env = (
            clamped.effort_saturated
            | clamped.velocity_saturated
            | clamped.infeasible_overspeed
        )
        i_cand = clamped.impulse
        infeasible = clamped.infeasible_overspeed
    else:
        sat_env = jnp.zeros(tau_local.shape, dtype=jnp.bool_)
        i_cand = i_impl
        infeasible = jnp.zeros(tau_local.shape, dtype=jnp.bool_)

    box_sat = (~infeasible) & ((i_cand < i_lo_box) | (i_cand > i_hi_box))
    i_clamped = jnp.where(infeasible, zero, jnp.clip(i_cand, i_lo_box, i_hi_box))
    sat = sat_env | box_sat
    tau_out = jnp.where(sat, i_clamped / safe_dt, tau_local)
    d_out = jnp.where(sat, zero, d_aug)
    return d_out, tau_out


def ellipse_clamp(
    y: ArrayLike,
    z: ArrayLike,
    y_limit: ArrayLike,
    z_limit: ArrayLike,
    /,
    *,
    iterations: int = 24,
) -> tuple[Array, Array, Array, Array]:
    """Branchlessly project ``(y, z)`` to closest point on ``(p_y/a)^2 + (p_z/b)^2 = 1``.

    Uses Eberly's strictly monotone secular equation shifted to ``s = t + e1^2 > 0``
    (avoiding cancellation on high-eccentricity ellipses) with safeguarded
    Newton-geometric-bisection and a final implicit-function-theorem polish step
    so both primal residuals and reverse-mode AD are exact across circles,
    eccentric ellipses, axes, interior, and exterior points. Returns
    ``(p_y, p_z, normal_y, normal_z)`` where ``normal`` is the unit outward normal
    parallel to ``(p_y / a^2, p_z / b^2)``.
    """

    y_raw = jnp.asarray(y)
    z_raw = jnp.asarray(z)
    a_raw = jnp.asarray(y_limit)
    b_raw = jnp.asarray(z_limit)
    dtype = jnp.result_type(y_raw, z_raw, a_raw, b_raw)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    shape = jnp.broadcast_shapes(y_raw.shape, z_raw.shape, a_raw.shape, b_raw.shape)
    y_arr = jnp.broadcast_to(y_raw.astype(dtype), shape)
    z_arr = jnp.broadcast_to(z_raw.astype(dtype), shape)
    a_arr = jnp.broadcast_to(a_raw.astype(dtype), shape)
    b_arr = jnp.broadcast_to(b_raw.astype(dtype), shape)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    s_min = jnp.sqrt(jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype))

    swap = b_arr > a_arr
    e0 = jnp.where(swap, b_arr, a_arr)
    e1 = jnp.where(swap, a_arr, b_arr)
    y0_s = jnp.where(swap, z_arr, y_arr)
    y1_s = jnp.where(swap, y_arr, z_arr)
    y0 = jnp.abs(y0_s)
    y1 = jnp.abs(y1_s)

    e0_sq = e0 * e0
    e1_sq = e1 * e1
    diff_sq = e0_sq - e1_sq
    safe_e0 = domain_guard(e0 > zero, e0, one)
    safe_e1 = domain_guard(e1 > zero, e1, one)

    # Exact evolute test on major axis (y1 == 0):
    non_circle = diff_sq > eps * e0_sq
    safe_diff_sq = domain_guard(non_circle, diff_sq, one)
    inside_evolute = non_circle & (y0 < (diff_sq / safe_e0))
    # Secular branch is valid whenever y1 > 0 or outside the evolute with y0 > 0.
    use_secular = (y1 > zero) | ((~inside_evolute) & (y0 > zero))

    e0y0 = e0 * y0
    e1y1 = e1 * y1
    e0y0_sq = (e0 * y0_s) ** 2
    e1y1_sq = (e1 * y1_s) ** 2

    # Shifted secular equation in s = t + e1^2 > 0:
    # g(s) = (e0*y0 / (s + diff_sq))^2 + (e1*y1 / s)^2 - 1 = 0.
    g_at_zero = (y0_s / safe_e0) ** 2 + (y1_s / safe_e1) ** 2 - one
    is_exterior = g_at_zero > zero
    s_lo_raw = jnp.maximum(e1y1, e0y0 - diff_sq)
    s_lo0 = jnp.where(is_exterior, jnp.maximum(s_lo_raw, e1_sq), s_lo_raw)
    hypot_ey = safe_norm(jnp.stack((e0 * y0_s, e1 * y1_s), axis=-1), axis=-1)
    s_hi0 = jnp.where(
        is_exterior, jnp.maximum(s_lo0, hypot_ey), jnp.maximum(s_lo0, e1_sq)
    )

    s_lo_sg = jax.lax.stop_gradient(s_lo0)
    s_hi_sg = jax.lax.stop_gradient(s_hi0)
    diff_sg = jax.lax.stop_gradient(diff_sq)
    e0y0_sq_sg = jax.lax.stop_gradient(e0y0_sq)
    e1y1_sq_sg = jax.lax.stop_gradient(e1y1_sq)
    use_sec_sg = jax.lax.stop_gradient(use_secular)
    s_floor = jnp.maximum(eps * s_lo_sg, s_min)

    def secular_step(
        _: Array, state: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        s_cur, lo, hi = state
        d1 = jnp.maximum(s_cur, s_floor)
        d0 = d1 + diff_sg
        r0 = e0y0_sq_sg / (d0 * d0)
        r1 = e1y1_sq_sg / (d1 * d1)
        sum_r = r0 + r1
        g = sum_r - one
        lo_next = jnp.where(g > zero, jnp.maximum(lo, s_cur), lo)
        hi_next = jnp.where(g <= zero, jnp.minimum(hi, s_cur), hi)
        # Newton on h(s) = 1/sqrt(r0 + r1) - 1 (exact in 1 step on circles):
        f = jnp.sqrt(jnp.maximum(sum_r, eps))
        denom = r0 / d0 + r1 / d1
        safe_denom = jnp.where(denom > zero, denom, one)
        cand = s_cur + (sum_r * (f - one)) / safe_denom
        wide = (lo_next > zero) & (hi_next > four * lo_next)
        geo_mid = jnp.sqrt(jnp.maximum(lo_next * hi_next, zero))
        arith_mid = half * (lo_next + hi_next)
        mid = jnp.where(wide, geo_mid, arith_mid)
        inside = (cand >= lo_next) & (cand <= hi_next) & jnp.isfinite(cand)
        use_newton = inside & (~wide | (g <= zero))
        s_next = jnp.where(use_sec_sg, jnp.where(use_newton, cand, mid), s_cur)
        return s_next, lo_next, hi_next

    s_found, _, _ = jax.lax.fori_loop(
        0, iterations, secular_step, (s_lo_sg, s_lo_sg, s_hi_sg)
    )
    # Final IFT Newton polish step on g(s) = 0 at stop_gradient(s_found) gives both
    # machine-precision primal accuracy and exact implicit differentiation.
    s_fixed = domain_guard(use_secular, jax.lax.stop_gradient(s_found), one)
    d1_p = jnp.maximum(s_fixed, s_min)
    d0_p = d1_p + diff_sq
    r0_p = e0y0_sq / (d0_p * d0_p)
    r1_p = e1y1_sq / (d1_p * d1_p)
    g_p = r0_p + r1_p - one
    gp_p = -two * (r0_p / d0_p + r1_p / d1_p)
    safe_gp_p = domain_guard(use_secular & (gp_p < zero), gp_p, -one)
    s_star = jnp.where(use_secular, s_fixed - g_p / safe_gp_p, one)

    d1_f = domain_guard(use_secular, jnp.maximum(s_star, s_min), one)
    d0_f = d1_f + diff_sq
    x0_sec = e0_sq * y0_s / d0_f
    x1_sec = e1_sq * y1_s / d1_f

    # Exact closed-form major-axis branch inside evolute or at exact origin.
    x0_ev_abs = e0_sq * y0 / safe_diff_sq
    ratio_ev = jnp.clip(x0_ev_abs / safe_e0, zero, one)
    rad_ev = domain_guard(
        inside_evolute, jnp.maximum(one - ratio_ev * ratio_ev, zero), one
    )
    x1_ev = e1 * jnp.sqrt(rad_ev)
    x0_ev_signed = jnp.where(y0_s < zero, -x0_ev_abs, x0_ev_abs)
    x0_origin = jnp.where(y0_s < zero, -e0, e0)
    x0_zero = jnp.where(inside_evolute, x0_ev_signed, x0_origin)
    x1_zero = jnp.where(inside_evolute, x1_ev, zero)

    x0 = jnp.where(use_secular, x0_sec, x0_zero)
    x1 = jnp.where(use_secular, x1_sec, x1_zero)

    p_y = jnp.where(swap, x1, x0)
    p_z = jnp.where(swap, x0, x1)
    safe_a2 = domain_guard(a_arr > zero, a_arr * a_arr, one)
    safe_b2 = domain_guard(b_arr > zero, b_arr * b_arr, one)
    raw_ny = p_y / safe_a2
    raw_nz = p_z / safe_b2
    n_mag = safe_norm(jnp.stack((raw_ny, raw_nz), axis=-1), axis=-1)
    safe_n_mag = domain_guard(n_mag > eps, n_mag, one)
    normal_y = jnp.where(n_mag > eps, raw_ny / safe_n_mag, one)
    normal_z = jnp.where(n_mag > eps, raw_nz / safe_n_mag, zero)
    return p_y, p_z, normal_y, normal_z


def swing_cone_limit_geometry(
    quaternion: ArrayLike,
    y_limit: ArrayLike,
    z_limit: ArrayLike,
    /,
    *,
    antipodal_tolerance: float = 1.0e-7,
) -> tuple[Array, Array, Array]:
    """Compute exact inward unit limit axis ``J_local``, signed gap, and antipodal flag.

    Maps the swing quaternion via tan-quarter angles
    ``(4 atan2(sy, 1 + sw), 4 atan2(sz, 1 + sw))`` through :func:`ellipse_clamp`
    to the boundary cone line and outward normal, returning ``(inward_axis,
    signed_gap, antipodal_warning)`` with ``signed_gap >= 0`` inside the cone
    and ``d(signed_gap)/dt = inward_axis . omega_local`` on the cone boundary.
    """

    q_swing, _, _, alpha_y, alpha_z, antipodal = swing_twist_decomposition(
        quaternion, antipodal_tolerance=antipodal_tolerance
    )
    dtype = q_swing.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    quarter = jnp.asarray(0.25, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    y_lim = jnp.asarray(y_limit, dtype=dtype)
    z_lim = jnp.asarray(z_limit, dtype=dtype)
    p_y, p_z, n_y, n_z = ellipse_clamp(alpha_y, alpha_z, y_lim, z_lim)

    # Boundary cone line and exact curve tangent T_cone = D_r L(r)[t_r] on S^2.
    # For the ellipse (p_y / y_lim)^2 + (p_z / z_lim)^2 = 1 with outward normal
    # (n_y, n_z), the CCW tangent in angle space is (-n_z, n_y), which pushes
    # forward under r = tan(p / 4) to t_r proportional to
    # (-(1 + ry^2) * n_z, (1 + rz^2) * n_y). Using T_cone ensures inward_dir is
    # identically orthogonal to the cone boundary on S^2, making
    # d(signed_gap)/d(omega_local) == inward_axis exact on the entire cone.
    ry = jnp.tan(quarter * p_y)
    rz = jnp.tan(quarter * p_z)
    r_vec = jnp.stack((jnp.zeros_like(ry), ry, rz), axis=-1)

    r2 = ry * ry + rz * rz
    a_coef = one - r2
    b_coef = one / (one + r2)
    b2 = b_coef * b_coef
    v1 = two * a_coef * b2
    v2 = jnp.stack((a_coef, two * rz, -two * ry), axis=-1)
    ex = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=dtype), r_vec.shape)
    cone_line = v1[..., None] * v2 - ex

    t_ry = -(one + ry * ry) * n_z
    t_rz = (one + rz * rz) * n_y
    rt = ry * t_ry + rz * t_rz
    dv1 = -four * rt * (three - r2) * b2 * b_coef
    dv2 = jnp.stack((-two * rt, two * t_rz, -two * t_ry), axis=-1)
    cone_tangent = v1[..., None] * dv2 + dv1[..., None] * v2
    tangent_mag = safe_norm(cone_tangent, axis=-1)
    valid_tangent = tangent_mag > eps
    safe_mag = domain_guard(valid_tangent, tangent_mag, one)
    tangent_unit = jnp.where(
        valid_tangent[..., None], cone_tangent / safe_mag[..., None], zero
    )
    inward_dir = jnp.cross(cone_line, tangent_unit)
    inward_axis = -tangent_unit

    # Current child x-axis in joint frame: R(q_swing) e_x.
    twist_axis = quaternion_rotation_matrix(q_swing)[..., :, 0]
    s_proj = jnp.sum(inward_dir * twist_axis, axis=-1)
    c_proj = jnp.sum(cone_line * twist_axis, axis=-1)
    # Exact signed angular margin in radians (positive inside, negative outside up to -pi).
    raw_gap = jnp.arctan2(s_proj, c_proj)

    # Guard exact cone center (alpha_y == 0 and alpha_z == 0).
    at_center = safe_norm(jnp.stack((alpha_y, alpha_z), axis=-1), axis=-1) <= (
        jnp.asarray(16.0, dtype=dtype) * eps
    )
    center_gap = jnp.minimum(y_lim, z_lim)
    signed_gap = jnp.where(at_center, center_gap, raw_gap)
    inward_axis_safe = jnp.where(at_center[..., None], zero, inward_axis)
    return inward_axis_safe, signed_gap, antipodal


# ---------------------------------------------------------------------------
# Canonical multi-DOF unilateral limit rows & plans.
# ---------------------------------------------------------------------------


@final
class MultiDOFJointLimitRows(StrictModule):
    """Canonical unilateral limit rows ``(J_limit, gap, active_mask)`` in ``R^nv``."""

    jacobian: Array
    dof_indices: Array
    dof_weights: Array
    dof_mask: Array
    gap: Array
    active_mask: Array
    valid: Array
    antipodal_warning: Array
    finite: Array

    @property
    def row_count(self) -> int:
        return self.jacobian.shape[0]

    @property
    def nv(self) -> int:
        return self.jacobian.shape[1]


def _scatter_sparse_rows_to_dense(
    dof_indices: Array,
    dof_weights: Array,
    dof_mask: Array,
    nv: int,
    /,
) -> Array:
    """Materialize ``(m, nv)`` dense Jacobian from sparse ``(m, k)`` DOF weights."""

    m, k = dof_indices.shape
    dtype = dof_weights.dtype
    if m == 0 or nv == 0 or k == 0:
        return jnp.zeros((m, nv), dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_idx = jnp.clip(dof_indices, 0, nv - 1)
    eff_w = jnp.where(dof_mask, dof_weights, zero)
    rows = jnp.broadcast_to(jnp.arange(m, dtype=jnp.int32)[:, None], (m, k))
    return jnp.zeros((m, nv), dtype=dtype).at[rows, safe_idx].add(eff_w)


@final
class SwingConeLimitPlan(StrictModule, NonTrainableState):
    """Elliptical swing-cone limits for ``BALL`` and spherical ``D6`` joints."""

    joint_ids: Array
    y_limit: Array
    z_limit: Array
    activation_margin: float = eqx.field(static=True)
    antipodal_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        y_limit: ArrayLike,
        z_limit: ArrayLike,
        /,
        *,
        activation_margin: float = 0.0,
        antipodal_tolerance: float = 1.0e-7,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "SwingConeLimitPlan")
        count = ids.size
        y_lim = _broadcast_1d(y_limit, count, "y_limit", positive=True)
        z_lim = _broadcast_1d(z_limit, count, "z_limit", positive=True)
        if np.any(y_lim >= math.pi) or np.any(z_lim >= math.pi):
            raise ValueError("Swing cone y_limit and z_limit must lie in (0, pi).")
        margin = _nonnegative_scalar(activation_margin, "activation_margin")
        anti_tol = _positive_tolerance(antipodal_tolerance, "antipodal_tolerance")
        generated = canonical_fingerprint(
            {
                "kind": "swing-cone-limit-plan",
                "activation_margin": _float_hex(margin),
                "antipodal_tolerance": _float_hex(anti_tol),
                "values": array_tree_fingerprint(
                    {"joint_ids": ids, "y_limit": y_lim, "z_limit": z_lim}
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.y_limit = jnp.asarray(y_lim)
        self.z_limit = jnp.asarray(z_lim)
        self.activation_margin = margin
        self.antipodal_tolerance = anti_tol
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedSwingConeLimits:
        return PreparedSwingConeLimits(self, articulation)


@final
class PreparedSwingConeLimits(StrictModule, NonTrainableState):
    """Prepared elliptical swing-cone limits bound to ``BALL`` / spherical ``D6`` joints."""

    plan: SwingConeLimitPlan
    rot_q_offsets: Array
    rot_v_dofs: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: SwingConeLimitPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "SwingConeLimit",
            require_spherical=True,
        )
        self.plan = plan
        self.rot_q_offsets = jnp.asarray(resolved.rot_q_offsets)
        self.rot_v_dofs = jnp.asarray(resolved.rot_v_dofs)
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-swing-cone-limits",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    def evaluate(
        self,
        configuration: ArrayLike,
        /,
        *,
        margin: float | None = None,
    ) -> MultiDOFJointLimitRows:
        """Evaluate exact unilateral swing-cone rows ``(J_limit, gap, active_mask)``."""

        q = jnp.asarray(configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"configuration must be a floating vector of shape {(self.nq,)}."
            )
        dtype = q.dtype
        count = self.plan.count
        act_margin = (
            self.plan.activation_margin
            if margin is None
            else _nonnegative_scalar(margin, "margin")
        )
        if count == 0:
            return MultiDOFJointLimitRows(
                jnp.zeros((0, self.nv), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.int32),
                jnp.zeros((0, 3), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=dtype),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.all(jnp.isfinite(q)),
            )
        has_sph = jnp.ones((count,), dtype=jnp.bool_)
        quats = _extract_spherical_quaternions(q, self.rot_q_offsets, has_sph)
        inward_axis, gap, antipodal = swing_cone_limit_geometry(
            quats,
            self.plan.y_limit.astype(dtype),
            self.plan.z_limit.astype(dtype),
            antipodal_tolerance=self.plan.antipodal_tolerance,
        )
        dof_mask = self.rot_v_dofs >= 0
        j_dense = _scatter_sparse_rows_to_dense(
            self.rot_v_dofs, inward_axis, dof_mask, self.nv
        )
        valid = jnp.ones((count,), dtype=jnp.bool_)
        active = valid & (gap <= jnp.asarray(act_margin, dtype=dtype))
        finite = (
            jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(inward_axis))
            & jnp.all(jnp.isfinite(gap))
        )
        return MultiDOFJointLimitRows(
            j_dense,
            self.rot_v_dofs,
            inward_axis,
            dof_mask,
            gap,
            active,
            valid,
            antipodal,
            finite,
        )


@final
class SwingPyramidLimitPlan(StrictModule, NonTrainableState):
    """Four asymmetric swing-plane limits on ``(alpha_y, alpha_z)``."""

    joint_ids: Array
    y_lower: Array
    y_upper: Array
    z_lower: Array
    z_upper: Array
    activation_margin: float = eqx.field(static=True)
    antipodal_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        y_lower: ArrayLike,
        y_upper: ArrayLike,
        z_lower: ArrayLike,
        z_upper: ArrayLike,
        /,
        *,
        activation_margin: float = 0.0,
        antipodal_tolerance: float = 1.0e-7,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "SwingPyramidLimitPlan")
        count = ids.size
        y_lo = _broadcast_1d(y_lower, count, "y_lower", allow_inf=True)
        y_hi = _broadcast_1d(y_upper, count, "y_upper", allow_inf=True)
        z_lo = _broadcast_1d(z_lower, count, "z_lower", allow_inf=True)
        z_hi = _broadcast_1d(z_upper, count, "z_upper", allow_inf=True)
        _validate_bound_pair(y_lo, y_hi, "y swing", strict=True, max_abs=math.pi)
        _validate_bound_pair(z_lo, z_hi, "z swing", strict=True, max_abs=math.pi)
        if np.any(
            ~np.isfinite(y_lo)
            & ~np.isfinite(y_hi)
            & ~np.isfinite(z_lo)
            & ~np.isfinite(z_hi)
        ):
            raise ValueError(
                "Every swing pyramid joint must have at least one finite plane bound."
            )
        margin = _nonnegative_scalar(activation_margin, "activation_margin")
        anti_tol = _positive_tolerance(antipodal_tolerance, "antipodal_tolerance")
        generated = canonical_fingerprint(
            {
                "kind": "swing-pyramid-limit-plan",
                "activation_margin": _float_hex(margin),
                "antipodal_tolerance": _float_hex(anti_tol),
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "y_lower": y_lo,
                        "y_upper": y_hi,
                        "z_lower": z_lo,
                        "z_upper": z_hi,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.y_lower = jnp.asarray(y_lo)
        self.y_upper = jnp.asarray(y_hi)
        self.z_lower = jnp.asarray(z_lo)
        self.z_upper = jnp.asarray(z_hi)
        self.activation_margin = margin
        self.antipodal_tolerance = anti_tol
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedSwingPyramidLimits:
        return PreparedSwingPyramidLimits(self, articulation)


@final
class PreparedSwingPyramidLimits(StrictModule, NonTrainableState):
    """Prepared 4-plane asymmetric swing pyramid limits for ``BALL`` / spherical ``D6``."""

    plan: SwingPyramidLimitPlan
    rot_q_offsets: Array
    rot_v_dofs: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: SwingPyramidLimitPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "SwingPyramidLimit",
            require_spherical=True,
        )
        self.plan = plan
        self.rot_q_offsets = jnp.asarray(resolved.rot_q_offsets)
        self.rot_v_dofs = jnp.asarray(resolved.rot_v_dofs)
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-swing-pyramid-limits",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    def evaluate(
        self,
        configuration: ArrayLike,
        /,
        *,
        margin: float | None = None,
    ) -> MultiDOFJointLimitRows:
        """Evaluate 4 asymmetric swing-plane rows per joint ``(y_lo, y_hi, z_lo, z_hi)``."""

        q = jnp.asarray(configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"configuration must be a floating vector of shape {(self.nq,)}."
            )
        dtype = q.dtype
        count = self.plan.count
        act_margin = (
            self.plan.activation_margin
            if margin is None
            else _nonnegative_scalar(margin, "margin")
        )
        if count == 0:
            return MultiDOFJointLimitRows(
                jnp.zeros((0, self.nv), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.int32),
                jnp.zeros((0, 3), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=dtype),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.all(jnp.isfinite(q)),
            )
        zero = jnp.asarray(0.0, dtype=dtype)
        has_sph = jnp.ones((count,), dtype=jnp.bool_)
        quats = _extract_spherical_quaternions(q, self.rot_q_offsets, has_sph)
        _, _, _, alpha_y, alpha_z, antipodal = swing_twist_decomposition(
            quats, antipodal_tolerance=self.plan.antipodal_tolerance
        )
        j_st, _ = swing_twist_velocity_jacobian(
            quats, antipodal_tolerance=self.plan.antipodal_tolerance
        )
        j_ay = j_st[:, 1, :]
        j_az = j_st[:, 2, :]

        y_lo = self.plan.y_lower.astype(dtype)
        y_hi = self.plan.y_upper.astype(dtype)
        z_lo = self.plan.z_lower.astype(dtype)
        z_hi = self.plan.z_upper.astype(dtype)

        valid_4 = jnp.stack(
            (
                jnp.isfinite(y_lo),
                jnp.isfinite(y_hi),
                jnp.isfinite(z_lo),
                jnp.isfinite(z_hi),
            ),
            axis=-1,
        )
        safe_ylo = jnp.where(jnp.isfinite(y_lo), y_lo, zero)
        safe_yhi = jnp.where(jnp.isfinite(y_hi), y_hi, zero)
        safe_zlo = jnp.where(jnp.isfinite(z_lo), z_lo, zero)
        safe_zhi = jnp.where(jnp.isfinite(z_hi), z_hi, zero)
        gap_4 = jnp.stack(
            (
                alpha_y - safe_ylo,
                safe_yhi - alpha_y,
                alpha_z - safe_zlo,
                safe_zhi - alpha_z,
            ),
            axis=-1,
        )
        gap = jnp.where(valid_4, gap_4, zero).reshape((4 * count,))
        valid = valid_4.reshape((4 * count,))

        w_4 = jnp.stack((j_ay, -j_ay, j_az, -j_az), axis=1)  # (count, 4, 3)
        dof_weights = jnp.where(valid_4[:, :, None], w_4, zero).reshape((4 * count, 3))
        dof_indices = jnp.repeat(self.rot_v_dofs, 4, axis=0)
        dof_mask = (dof_indices >= 0) & valid[:, None]
        j_dense = _scatter_sparse_rows_to_dense(
            dof_indices, dof_weights, dof_mask, self.nv
        )
        active = valid & (gap <= jnp.asarray(act_margin, dtype=dtype))
        finite = (
            jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(dof_weights))
            & jnp.all(jnp.isfinite(gap))
        )
        return MultiDOFJointLimitRows(
            j_dense,
            dof_indices,
            dof_weights,
            dof_mask,
            gap,
            active,
            valid,
            antipodal,
            finite,
        )


def _validate_d6_swing_bounds(
    kind: AngularLimitKind,
    count: int,
    swing_y_limit: ArrayLike,
    swing_z_limit: ArrayLike,
    swing_y_lower: ArrayLike,
    swing_y_upper: ArrayLike,
    swing_z_lower: ArrayLike,
    swing_z_upper: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cone_y = _broadcast_1d(
        swing_y_limit, count, "swing_y_limit", allow_inf=True, positive=True
    )
    cone_z = _broadcast_1d(
        swing_z_limit, count, "swing_z_limit", allow_inf=True, positive=True
    )
    pyr_ylo = _broadcast_1d(swing_y_lower, count, "swing_y_lower", allow_inf=True)
    pyr_yhi = _broadcast_1d(swing_y_upper, count, "swing_y_upper", allow_inf=True)
    pyr_zlo = _broadcast_1d(swing_z_lower, count, "swing_z_lower", allow_inf=True)
    pyr_zhi = _broadcast_1d(swing_z_upper, count, "swing_z_upper", allow_inf=True)
    match kind:
        case "swing-cone":
            fin_y = np.isfinite(cone_y)
            fin_z = np.isfinite(cone_z)
            if np.any(fin_y != fin_z):
                raise ValueError(
                    "swing_y_limit and swing_z_limit must both be finite or both inf."
                )
            if np.any(cone_y[fin_y] >= math.pi) or np.any(cone_z[fin_z] >= math.pi):
                raise ValueError("Finite swing cone limits must lie in (0, pi).")
        case "swing-pyramid":
            _validate_bound_pair(
                pyr_ylo, pyr_yhi, "swing_y", strict=True, max_abs=math.pi
            )
            _validate_bound_pair(
                pyr_zlo, pyr_zhi, "swing_z", strict=True, max_abs=math.pi
            )
        case "twist-pair":
            pass
        case unknown:
            assert_never(unknown)
    return cone_y, cone_z, pyr_ylo, pyr_yhi, pyr_zlo, pyr_zhi


@final
class D6JointLimitPlan(StrictModule, NonTrainableState):
    """Unified linear + twist + swing cone/pyramid limits for ``D6`` and ``BALL`` joints.

    Outputs canonical unilateral rows ``(J_limit, gap, active_mask)`` in ``R^nv``:
    6 linear rows (``tx_lo, tx_hi, ty_lo, ty_hi, tz_lo, tz_hi``), 2 twist rows
    (``twist_lo, twist_hi``), and swing rows selected by ``angular_limit_kind``
    (1 cone row for ``"swing-cone"``, 4 plane rows for ``"swing-pyramid"``, or
    0 swing rows for ``"twist-pair"``). Infinite bounds or locked joint axes
    automatically mask their rows with ``valid=False``.
    """

    joint_ids: Array
    linear_lower: Array
    linear_upper: Array
    twist_lower: Array
    twist_upper: Array
    swing_y_limit: Array
    swing_z_limit: Array
    swing_y_lower: Array
    swing_y_upper: Array
    swing_z_lower: Array
    swing_z_upper: Array
    angular_limit_kind: AngularLimitKind = eqx.field(static=True)
    activation_margin: float = eqx.field(static=True)
    antipodal_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        /,
        *,
        linear_lower: ArrayLike = -np.inf,
        linear_upper: ArrayLike = np.inf,
        twist_lower: ArrayLike = -np.inf,
        twist_upper: ArrayLike = np.inf,
        angular_limit_kind: AngularLimitKind = "swing-cone",
        swing_y_limit: ArrayLike = np.inf,
        swing_z_limit: ArrayLike = np.inf,
        swing_y_lower: ArrayLike = -np.inf,
        swing_y_upper: ArrayLike = np.inf,
        swing_z_lower: ArrayLike = -np.inf,
        swing_z_upper: ArrayLike = np.inf,
        activation_margin: float = 0.0,
        antipodal_tolerance: float = 1.0e-7,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "D6JointLimitPlan")
        count = ids.size
        kind = parse(angular_limit_kind, AngularLimitKind, "angular_limit_kind")
        lin_lo = _broadcast_3d(linear_lower, count, "linear_lower", allow_inf=True)
        lin_hi = _broadcast_3d(linear_upper, count, "linear_upper", allow_inf=True)
        _validate_bound_pair(lin_lo, lin_hi, "linear", strict=False)
        tw_lo = _broadcast_1d(twist_lower, count, "twist_lower", allow_inf=True)
        tw_hi = _broadcast_1d(twist_upper, count, "twist_upper", allow_inf=True)
        _validate_bound_pair(tw_lo, tw_hi, "twist", strict=True, max_abs=math.pi)
        cone_y, cone_z, pyr_ylo, pyr_yhi, pyr_zlo, pyr_zhi = _validate_d6_swing_bounds(
            kind,
            count,
            swing_y_limit,
            swing_z_limit,
            swing_y_lower,
            swing_y_upper,
            swing_z_lower,
            swing_z_upper,
        )
        margin = _nonnegative_scalar(activation_margin, "activation_margin")
        anti_tol = _positive_tolerance(antipodal_tolerance, "antipodal_tolerance")
        generated = canonical_fingerprint(
            {
                "kind": "d6-joint-limit-plan",
                "angular_limit_kind": kind,
                "activation_margin": _float_hex(margin),
                "antipodal_tolerance": _float_hex(anti_tol),
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "linear_lower": lin_lo,
                        "linear_upper": lin_hi,
                        "twist_lower": tw_lo,
                        "twist_upper": tw_hi,
                        "swing_y_limit": cone_y,
                        "swing_z_limit": cone_z,
                        "swing_y_lower": pyr_ylo,
                        "swing_y_upper": pyr_yhi,
                        "swing_z_lower": pyr_zlo,
                        "swing_z_upper": pyr_zhi,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.linear_lower = jnp.asarray(lin_lo)
        self.linear_upper = jnp.asarray(lin_hi)
        self.twist_lower = jnp.asarray(tw_lo)
        self.twist_upper = jnp.asarray(tw_hi)
        self.swing_y_limit = jnp.asarray(cone_y)
        self.swing_z_limit = jnp.asarray(cone_z)
        self.swing_y_lower = jnp.asarray(pyr_ylo)
        self.swing_y_upper = jnp.asarray(pyr_yhi)
        self.swing_z_lower = jnp.asarray(pyr_zlo)
        self.swing_z_upper = jnp.asarray(pyr_zhi)
        self.angular_limit_kind = kind
        self.activation_margin = margin
        self.antipodal_tolerance = anti_tol
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedD6JointLimits:
        return PreparedD6JointLimits(self, articulation)


@final
class PreparedD6JointLimits(StrictModule, NonTrainableState):
    """Prepared ``D6`` / ``BALL`` limits emitting canonical unilateral rows in ``R^nv``."""

    plan: D6JointLimitPlan
    lin_q_dofs: Array
    lin_v_dofs: Array
    rot_q_offsets: Array
    rot_v_dofs: Array
    has_spherical: Array
    has_euler2: Array
    has_axial1: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: D6JointLimitPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "D6JointLimit",
            require_spherical=False,
        )
        has_sph = np.asarray(
            [mode == "spherical" for mode in resolved.rot_modes], dtype=np.bool_
        )
        has_e2 = np.asarray(
            [mode == "euler-2" for mode in resolved.rot_modes], dtype=np.bool_
        )
        has_a1 = np.asarray(
            [mode == "axial-1" for mode in resolved.rot_modes], dtype=np.bool_
        )
        self.plan = plan
        self.lin_q_dofs = jnp.asarray(resolved.lin_q_dofs)
        self.lin_v_dofs = jnp.asarray(resolved.lin_v_dofs)
        self.rot_q_offsets = jnp.asarray(resolved.rot_q_offsets)
        self.rot_v_dofs = jnp.asarray(resolved.rot_v_dofs)
        self.has_spherical = jnp.asarray(has_sph)
        self.has_euler2 = jnp.asarray(has_e2)
        self.has_axial1 = jnp.asarray(has_a1)
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-d6-joint-limits",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    def _linear_rows(self, q: Array, /) -> tuple[Array, Array, Array, Array, Array]:
        dtype = q.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_q = jnp.clip(self.lin_q_dofs, 0, max(self.nq - 1, 0))
        q_lin = q[safe_q] if self.nq > 0 else jnp.zeros((count, 3), dtype=dtype)
        axis_free = (self.lin_q_dofs >= 0) & (self.lin_v_dofs >= 0)
        lo = self.plan.linear_lower.astype(dtype)
        hi = self.plan.linear_upper.astype(dtype)
        lo_valid = axis_free & jnp.isfinite(lo)
        hi_valid = axis_free & jnp.isfinite(hi)
        gap_lo = jnp.where(lo_valid, q_lin - jnp.where(lo_valid, lo, zero), zero)
        gap_hi = jnp.where(hi_valid, jnp.where(hi_valid, hi, zero) - q_lin, zero)
        gaps = jnp.stack((gap_lo, gap_hi), axis=-1).reshape((6 * count,))
        valid = jnp.stack((lo_valid, hi_valid), axis=-1).reshape((6 * count,))
        v_rep = jnp.repeat(self.lin_v_dofs.reshape((3 * count,)), 2)
        signs = jnp.tile(jnp.asarray((one, -one), dtype=dtype), 3 * count)
        neg1 = jnp.full((6 * count, 2), -1, dtype=jnp.int32)
        dof_indices = jnp.concatenate((v_rep[:, None], neg1), axis=-1)
        dof_weights = (
            jnp.zeros((6 * count, 3), dtype=dtype)
            .at[:, 0]
            .set(jnp.where(valid, signs, zero))
        )
        dof_mask = jnp.zeros((6 * count, 3), dtype=jnp.bool_).at[:, 0].set(valid)
        return dof_indices, dof_weights, dof_mask, gaps, valid

    def _twist_rows(
        self,
        q: Array,
        twist_angle: Array,
        j_twist: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = q.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        safe_q0 = jnp.clip(self.rot_q_offsets, 0, max(self.nq - 1, 0))
        q_scalar = q[safe_q0] if self.nq > 0 else jnp.zeros((count,), dtype=dtype)
        angle = jnp.where(
            self.has_spherical,
            twist_angle,
            jnp.where(
                self.has_euler2 | self.has_axial1, _principal_angle(q_scalar), zero
            ),
        )
        has_tw = self.has_spherical | self.has_euler2 | self.has_axial1
        tw_lo = self.plan.twist_lower.astype(dtype)
        tw_hi = self.plan.twist_upper.astype(dtype)
        lo_valid = has_tw & jnp.isfinite(tw_lo)
        hi_valid = has_tw & jnp.isfinite(tw_hi)
        gap_lo = jnp.where(lo_valid, angle - jnp.where(lo_valid, tw_lo, zero), zero)
        gap_hi = jnp.where(hi_valid, jnp.where(hi_valid, tw_hi, zero) - angle, zero)
        gaps = jnp.stack((gap_lo, gap_hi), axis=-1).reshape((2 * count,))
        valid = jnp.stack((lo_valid, hi_valid), axis=-1).reshape((2 * count,))

        e_x = jnp.broadcast_to(jnp.asarray((one, zero, zero), dtype=dtype), (count, 3))
        e_z = jnp.broadcast_to(jnp.asarray((zero, zero, one), dtype=dtype), (count, 3))
        j_row = jnp.where(
            self.has_spherical[:, None],
            j_twist,
            jnp.where(
                self.has_euler2[:, None],
                e_x,
                jnp.where(self.has_axial1[:, None], e_z, zero),
            ),
        )
        w_pair = jnp.stack((j_row, -j_row), axis=1).reshape((2 * count, 3))
        dof_weights = jnp.where(valid[:, None], w_pair, zero)
        dof_indices = jnp.repeat(self.rot_v_dofs, 2, axis=0)
        dof_mask = (dof_indices >= 0) & valid[:, None]
        return dof_indices, dof_weights, dof_mask, gaps, valid

    def _swing_rows(
        self,
        quats: Array,
        alpha_y: Array,
        alpha_z: Array,
        j_st: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = quats.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        match self.plan.angular_limit_kind:
            case "twist-pair":
                return (
                    jnp.zeros((0, 3), dtype=jnp.int32),
                    jnp.zeros((0, 3), dtype=dtype),
                    jnp.zeros((0, 3), dtype=jnp.bool_),
                    jnp.zeros((0,), dtype=dtype),
                    jnp.zeros((0,), dtype=jnp.bool_),
                )
            case "swing-cone":
                y_lim = self.plan.swing_y_limit.astype(dtype)
                z_lim = self.plan.swing_z_limit.astype(dtype)
                valid = self.has_spherical & jnp.isfinite(y_lim) & jnp.isfinite(z_lim)
                safe_y = jnp.where(valid, y_lim, one)
                safe_z = jnp.where(valid, z_lim, one)
                axis, gap_raw, _ = swing_cone_limit_geometry(
                    quats,
                    safe_y,
                    safe_z,
                    antipodal_tolerance=self.plan.antipodal_tolerance,
                )
                dof_weights = jnp.where(valid[:, None], axis, zero)
                dof_mask = (self.rot_v_dofs >= 0) & valid[:, None]
                gap = jnp.where(valid, gap_raw, zero)
                return self.rot_v_dofs, dof_weights, dof_mask, gap, valid
            case "swing-pyramid":
                y_lo = self.plan.swing_y_lower.astype(dtype)
                y_hi = self.plan.swing_y_upper.astype(dtype)
                z_lo = self.plan.swing_z_lower.astype(dtype)
                z_hi = self.plan.swing_z_upper.astype(dtype)
                valid_4 = self.has_spherical[:, None] & jnp.stack(
                    (
                        jnp.isfinite(y_lo),
                        jnp.isfinite(y_hi),
                        jnp.isfinite(z_lo),
                        jnp.isfinite(z_hi),
                    ),
                    axis=-1,
                )
                gap_4 = jnp.stack(
                    (
                        alpha_y - jnp.where(jnp.isfinite(y_lo), y_lo, zero),
                        jnp.where(jnp.isfinite(y_hi), y_hi, zero) - alpha_y,
                        alpha_z - jnp.where(jnp.isfinite(z_lo), z_lo, zero),
                        jnp.where(jnp.isfinite(z_hi), z_hi, zero) - alpha_z,
                    ),
                    axis=-1,
                )
                gap = jnp.where(valid_4, gap_4, zero).reshape((4 * count,))
                valid = valid_4.reshape((4 * count,))
                j_ay = j_st[:, 1, :]
                j_az = j_st[:, 2, :]
                w_4 = jnp.stack((j_ay, -j_ay, j_az, -j_az), axis=1)
                dof_weights = jnp.where(valid_4[:, :, None], w_4, zero).reshape(
                    (4 * count, 3)
                )
                dof_indices = jnp.repeat(self.rot_v_dofs, 4, axis=0)
                dof_mask = (dof_indices >= 0) & valid[:, None]
                return dof_indices, dof_weights, dof_mask, gap, valid
            case unknown:
                assert_never(unknown)

    def evaluate(
        self,
        configuration: ArrayLike,
        /,
        *,
        margin: float | None = None,
    ) -> MultiDOFJointLimitRows:
        """Evaluate linear + twist + swing unilateral rows in ``R^nv``."""

        q = jnp.asarray(configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"configuration must be a floating vector of shape {(self.nq,)}."
            )
        dtype = q.dtype
        count = self.plan.count
        act_margin = (
            self.plan.activation_margin
            if margin is None
            else _nonnegative_scalar(margin, "margin")
        )
        if count == 0:
            return MultiDOFJointLimitRows(
                jnp.zeros((0, self.nv), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.int32),
                jnp.zeros((0, 3), dtype=dtype),
                jnp.zeros((0, 3), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=dtype),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.zeros((0,), dtype=jnp.bool_),
                jnp.all(jnp.isfinite(q)),
            )
        quats = _extract_spherical_quaternions(q, self.rot_q_offsets, self.has_spherical)
        _, _, twist_angle, alpha_y, alpha_z, antipodal_raw = swing_twist_decomposition(
            quats, antipodal_tolerance=self.plan.antipodal_tolerance
        )
        j_st, _ = swing_twist_velocity_jacobian(
            quats, antipodal_tolerance=self.plan.antipodal_tolerance
        )
        antipodal = self.has_spherical & antipodal_raw

        l_idx, l_w, l_m, l_g, l_v = self._linear_rows(q)
        t_idx, t_w, t_m, t_g, t_v = self._twist_rows(q, twist_angle, j_st[:, 0, :])
        s_idx, s_w, s_m, s_g, s_v = self._swing_rows(quats, alpha_y, alpha_z, j_st)

        dof_indices = jnp.concatenate((l_idx, t_idx, s_idx), axis=0)
        dof_weights = jnp.concatenate((l_w, t_w, s_w), axis=0)
        dof_mask = jnp.concatenate((l_m, t_m, s_m), axis=0)
        gap = jnp.concatenate((l_g, t_g, s_g), axis=0)
        valid = jnp.concatenate((l_v, t_v, s_v), axis=0)
        j_dense = _scatter_sparse_rows_to_dense(
            dof_indices, dof_weights, dof_mask, self.nv
        )
        active = valid & (gap <= jnp.asarray(act_margin, dtype=dtype))
        finite = (
            jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(dof_weights))
            & jnp.all(jnp.isfinite(gap))
        )
        return MultiDOFJointLimitRows(
            j_dense,
            dof_indices,
            dof_weights,
            dof_mask,
            gap,
            active,
            valid,
            antipodal,
            finite,
        )


# ---------------------------------------------------------------------------
# Multi-DOF Joint Drives (SLERP with 3x3 decoupling, swing-twist, axis-independent).
# ---------------------------------------------------------------------------


def _decouple_symmetric_3x3(matrices: Array, /) -> tuple[Array, Array]:
    """Diagonalize ``(count, 3, 3)`` symmetric matrices into SO(3) axes and eigenvalues."""

    dtype = matrices.dtype
    sym = jnp.asarray(0.5, dtype=dtype) * (matrices + jnp.swapaxes(matrices, -1, -2))
    count = sym.shape[0]
    eye = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (count, 3, 3))
    if count == 0:
        return jnp.zeros((0, 3), dtype=dtype), eye
    diag = jnp.diagonal(sym, axis1=-2, axis2=-1)
    off_diag = jnp.max(jnp.abs(sym - eye * diag[:, None, :]), axis=(-2, -1))
    scale = jnp.maximum(
        jnp.max(jnp.abs(sym), axis=(-2, -1)), jnp.asarray(1.0, dtype=dtype)
    )
    is_diag = (
        off_diag <= jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * scale
    )

    spectrum = self_adjoint_spectrum(
        Eigenproblem(DenseLinearOperator(sym, properties=_SYMMETRIC_3X3_PROPERTIES))
    )
    vectors = spectrum.eigenvectors.astype(dtype)
    det = determinant_small_linear(SmallLinearSolvePlan(3), vectors)
    flip = jnp.where(
        det < jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(-1.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    proper = vectors.at[:, :, 2].multiply(flip[:, None])
    basis = jnp.where(is_diag[:, None, None], eye, proper)
    principal = contract("nji,njk,nki->ni", basis, sym, basis)
    return principal, basis


@final
class MultiDOFDriveBoxRows(StrictModule):
    """Box-constrained multi-DOF drive rows for coupled velocity solvers."""

    jacobian: Array
    dof_indices: Array
    dof_weights: Array
    dof_mask: Array
    compliance: Array
    free_bias: Array
    impulse_lower: Array
    impulse_upper: Array
    valid: Array
    infeasible_overspeed: Array
    principal_axes: Array
    finite: Array


@final
class MultiDOFJointDrivePlan(StrictModule, NonTrainableState):
    """Multi-DOF drives for ``BALL`` and ``D6`` joints (SLERP, swing-twist, axis-independent).

    Supports ``"implicit-diagonal"`` and ``"box-constrained"`` modes as well as
    optional :class:`JointDrivePerformanceEnvelope` velocity-effort/back-EMF
    clamping.
    """

    joint_ids: Array
    linear_stiffness: Array
    linear_damping: Array
    angular_stiffness: Array
    angular_damping: Array
    effort_lower: Array
    effort_upper: Array
    performance_envelope: JointDrivePerformanceEnvelope | None
    drive_kind: MultiDOFDriveKind = eqx.field(static=True)
    mode: JointDriveMode = eqx.field(static=True)
    antipodal_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        *,
        angular_stiffness: ArrayLike = 0.0,
        angular_damping: ArrayLike = 0.0,
        linear_stiffness: ArrayLike = 0.0,
        linear_damping: ArrayLike = 0.0,
        effort_lower: ArrayLike = -np.inf,
        effort_upper: ArrayLike = np.inf,
        drive_kind: MultiDOFDriveKind = "slerp",
        mode: JointDriveMode = "implicit-diagonal",
        performance_envelope: JointDrivePerformanceEnvelope | None = None,
        antipodal_tolerance: float = 1.0e-7,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "MultiDOFJointDrivePlan")
        count = ids.size
        kind = parse(drive_kind, MultiDOFDriveKind, "drive_kind")
        mode_ = parse(mode, JointDriveMode, "mode")
        if performance_envelope is not None and not isinstance(
            performance_envelope, JointDrivePerformanceEnvelope
        ):
            raise TypeError(
                "performance_envelope must be JointDrivePerformanceEnvelope or None."
            )
        lin_k = _broadcast_3d(
            linear_stiffness, count, "linear_stiffness", nonnegative=True
        )
        lin_d = _broadcast_3d(linear_damping, count, "linear_damping", nonnegative=True)
        ang_k = _broadcast_3d(
            angular_stiffness, count, "angular_stiffness", nonnegative=True
        )
        ang_d = _broadcast_3d(angular_damping, count, "angular_damping", nonnegative=True)
        eff_lo = _broadcast_6d(effort_lower, count, "effort_lower", allow_inf=True)
        eff_hi = _broadcast_6d(effort_upper, count, "effort_upper", allow_inf=True)
        _validate_bound_pair(eff_lo, eff_hi, "effort", strict=False)
        anti_tol = _positive_tolerance(antipodal_tolerance, "antipodal_tolerance")
        generated = canonical_fingerprint(
            {
                "kind": "multidof-joint-drive-plan",
                "drive_kind": kind,
                "mode": mode_,
                "envelope": (
                    None
                    if performance_envelope is None
                    else performance_envelope.envelope_id
                ),
                "antipodal_tolerance": _float_hex(anti_tol),
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "linear_stiffness": lin_k,
                        "linear_damping": lin_d,
                        "angular_stiffness": ang_k,
                        "angular_damping": ang_d,
                        "effort_lower": eff_lo,
                        "effort_upper": eff_hi,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.linear_stiffness = jnp.asarray(lin_k)
        self.linear_damping = jnp.asarray(lin_d)
        self.angular_stiffness = jnp.asarray(ang_k)
        self.angular_damping = jnp.asarray(ang_d)
        self.effort_lower = jnp.asarray(eff_lo)
        self.effort_upper = jnp.asarray(eff_hi)
        self.performance_envelope = performance_envelope
        self.drive_kind = kind
        self.mode = mode_
        self.antipodal_tolerance = anti_tol
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedMultiDOFJointDrives:
        return PreparedMultiDOFJointDrives(self, articulation)


@final
class PreparedMultiDOFJointDrives(StrictModule, NonTrainableState):
    """Prepared multi-DOF drives bound to ``BALL`` and ``D6`` joints."""

    plan: MultiDOFJointDrivePlan
    lin_q_dofs: Array
    lin_v_dofs: Array
    rot_q_offsets: Array
    rot_v_dofs: Array
    has_spherical: Array
    has_euler2: Array
    has_axial1: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: MultiDOFJointDrivePlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "MultiDOFJointDrive",
            require_spherical=False,
        )
        self.plan = plan
        self.lin_q_dofs = jnp.asarray(resolved.lin_q_dofs)
        self.lin_v_dofs = jnp.asarray(resolved.lin_v_dofs)
        self.rot_q_offsets = jnp.asarray(resolved.rot_q_offsets)
        self.rot_v_dofs = jnp.asarray(resolved.rot_v_dofs)
        self.has_spherical = jnp.asarray(
            [m == "spherical" for m in resolved.rot_modes], dtype=jnp.bool_
        )
        self.has_euler2 = jnp.asarray(
            [m == "euler-2" for m in resolved.rot_modes], dtype=jnp.bool_
        )
        self.has_axial1 = jnp.asarray(
            [m == "axial-1" for m in resolved.rot_modes], dtype=jnp.bool_
        )
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-multidof-joint-drives",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    def _validate_inputs(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        target_orientation: ArrayLike | None,
        target_angular_velocity: ArrayLike | None,
        target_position: ArrayLike | None,
        target_linear_velocity: ArrayLike | None,
        step_size: ArrayLike,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        q = jnp.asarray(configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"configuration must be a floating vector of shape {(self.nq,)}."
            )
        dtype = q.dtype
        v = jnp.asarray(velocity, dtype=dtype)
        if v.shape != (self.nv,):
            raise ValueError(f"velocity must have shape {(self.nv,)}.")
        dt = jnp.asarray(step_size, dtype=dtype)
        if dt.shape != ():
            raise ValueError("step_size must be scalar.")
        count = self.plan.count
        identity_q = jnp.broadcast_to(
            jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype), (count, 4)
        )
        if target_orientation is None:
            q_tgt = identity_q
        else:
            q_tgt = _normalize_quaternion(jnp.asarray(target_orientation, dtype=dtype))
            if q_tgt.shape != (count, 4):
                raise ValueError(f"target_orientation must have shape {(count, 4)}.")
        v_ang_tgt = (
            jnp.zeros((count, 3), dtype=dtype)
            if target_angular_velocity is None
            else jnp.asarray(target_angular_velocity, dtype=dtype)
        )
        if v_ang_tgt.shape != (count, 3):
            raise ValueError(f"target_angular_velocity must have shape {(count, 3)}.")
        p_tgt = (
            jnp.zeros((count, 3), dtype=dtype)
            if target_position is None
            else jnp.asarray(target_position, dtype=dtype)
        )
        if p_tgt.shape != (count, 3):
            raise ValueError(f"target_position must have shape {(count, 3)}.")
        v_lin_tgt = (
            jnp.zeros((count, 3), dtype=dtype)
            if target_linear_velocity is None
            else jnp.asarray(target_linear_velocity, dtype=dtype)
        )
        if v_lin_tgt.shape != (count, 3):
            raise ValueError(f"target_linear_velocity must have shape {(count, 3)}.")
        return q, v, q_tgt, v_ang_tgt, p_tgt, v_lin_tgt, dt

    def _angular_error_and_gains(
        self,
        q: Array,
        q_tgt: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        """Compute rotational coordinate error, velocity Jacobian, and gains.

        Returns ``(coord_err, rot_jacobian, kp, kd)`` of shapes ``(count, 3)``,
        ``(count, 3, 3)``, ``(count, 3)``, and ``(count, 3)`` such that virtual
        work is ``tau = rot_jacobian^T @ (kp * coord_err)``.
        """

        dtype = q.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (count, 3, 3))
        kp = self.plan.angular_stiffness.astype(dtype)
        kd = self.plan.angular_damping.astype(dtype)
        quats = _extract_spherical_quaternions(q, self.rot_q_offsets, self.has_spherical)

        # Exact intrinsic XY Euler decomposition of R(q_tgt) = R_x(alpha) R_y(beta)
        # for euler-2 joints and exact R_z(gamma) extraction for axial-1 joints.
        tgt_rot = quaternion_rotation_matrix(q_tgt)
        c_beta = safe_norm(
            jnp.stack((tgt_rot[:, 1, 2], tgt_rot[:, 2, 2]), axis=-1), axis=-1
        )
        at_gimbal = c_beta <= (jnp.asarray(16.0, dtype=dtype) * eps)
        s_sign = jnp.where(tgt_rot[:, 0, 0] < zero, -one, one)
        euler_x = jnp.where(
            at_gimbal,
            jnp.arctan2(tgt_rot[:, 2, 1], tgt_rot[:, 1, 1]),
            jnp.arctan2(-s_sign * tgt_rot[:, 1, 2], s_sign * tgt_rot[:, 2, 2]),
        )
        euler_y = jnp.where(
            at_gimbal,
            jnp.arctan2(tgt_rot[:, 0, 2], zero),
            jnp.arctan2(tgt_rot[:, 0, 2], s_sign * c_beta),
        )
        axial_z = jnp.arctan2(tgt_rot[:, 1, 0], tgt_rot[:, 0, 0])
        safe_q0 = jnp.clip(self.rot_q_offsets, 0, max(self.nq - 1, 0))
        safe_q1 = jnp.clip(self.rot_q_offsets + 1, 0, max(self.nq - 1, 0))
        q0_val = q[safe_q0] if self.nq > 0 else jnp.zeros((count,), dtype=dtype)
        q1_val = q[safe_q1] if self.nq > 0 else jnp.zeros((count,), dtype=dtype)
        non_sph_err = jnp.where(
            self.has_euler2[:, None],
            jnp.stack(
                (
                    _principal_angle(euler_x - q0_val),
                    _principal_angle(euler_y - q1_val),
                    jnp.zeros((count,), dtype=dtype),
                ),
                axis=-1,
            ),
            jnp.where(
                self.has_axial1[:, None],
                jnp.stack(
                    (
                        jnp.zeros((count,), dtype=dtype),
                        jnp.zeros((count,), dtype=dtype),
                        _principal_angle(axial_z - q0_val),
                    ),
                    axis=-1,
                ),
                zero,
            ),
        )

        match self.plan.drive_kind:
            case "slerp":
                sph_err = _quaternion_relative_rotation_vector(quats, q_tgt)
                rot_jac = eye3
            case "swing-twist":
                # Separate q_err = q_tgt * conj(q_curr) = q_swing_err * q_twist_err.
                q_err = _normalize_quaternion(
                    _quaternion_multiply(q_tgt, _quaternion_conjugate(quats))
                )
                q_sw, _, tw_ang, _, _, _ = swing_twist_decomposition(
                    q_err, antipodal_tolerance=self.plan.antipodal_tolerance
                )
                id_q = jnp.broadcast_to(
                    jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype), (count, 4)
                )
                sw_vec = _quaternion_relative_rotation_vector(id_q, q_sw)
                sph_err = jnp.stack((tw_ang, sw_vec[:, 1], sw_vec[:, 2]), axis=-1)
                rot_jac = eye3
            case "axis-independent":
                _, _, tw_c, sy_c, sz_c, _ = swing_twist_decomposition(
                    quats, antipodal_tolerance=self.plan.antipodal_tolerance
                )
                _, _, tw_t, sy_t, sz_t, _ = swing_twist_decomposition(
                    q_tgt, antipodal_tolerance=self.plan.antipodal_tolerance
                )
                sph_err = jnp.stack(
                    (_principal_angle(tw_t - tw_c), sy_t - sy_c, sz_t - sz_c), axis=-1
                )
                j_st, _ = swing_twist_velocity_jacobian(
                    quats, antipodal_tolerance=self.plan.antipodal_tolerance
                )
                rot_jac = jnp.where(self.has_spherical[:, None, None], j_st, eye3)
            case unknown:
                assert_never(unknown)

        e_rot = jnp.where(self.has_spherical[:, None], sph_err, non_sph_err)
        rot_free = self.rot_v_dofs >= 0
        return jnp.where(rot_free, e_rot, zero), rot_jac, kp, kd

    def solve_coupled_slerp_impulse(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        target_orientation: ArrayLike,
        target_angular_velocity: ArrayLike,
        effective_response_3x3: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        """Solve exact coupled 3x3 implicit SLERP system via ``SmallLinearSolvePlan(3)``.

        Solves ``(W_3x3 + (h * (h * K_p + K_d))^{-1}) p = -(v_rot + b_drive)`` for
        each spherical joint, returning ``(impulses, successful)`` of shapes
        ``(count, 3)`` and ``(count,)``.
        """

        q, v, q_tgt, v_ang_tgt, _, _, dt = self._validate_inputs(
            configuration,
            velocity,
            target_orientation,
            target_angular_velocity,
            None,
            None,
            step_size,
        )
        dtype = q.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        w3 = jnp.asarray(effective_response_3x3, dtype=dtype)
        if w3.shape != (count, 3, 3):
            raise ValueError(f"effective_response_3x3 must have shape {(count, 3, 3)}.")
        if count == 0:
            return jnp.zeros((0, 3), dtype=dtype), jnp.ones((0,), dtype=jnp.bool_)
        e_rot, rot_jac, kp, kd = self._angular_error_and_gains(q, q_tgt)
        safe_v_idx = jnp.clip(self.rot_v_dofs, 0, max(self.nv - 1, 0))
        v_rot = (
            jnp.where(self.rot_v_dofs >= 0, v[safe_v_idx], zero)
            if self.nv > 0
            else jnp.zeros((count, 3), dtype=dtype)
        )
        rate_gain = kd + dt * kp
        active = self.has_spherical[:, None] & (dt > zero) & (rate_gain > zero)
        safe_dt = jnp.where(dt > zero, dt, one)
        safe_gain = jnp.where(active, rate_gain, one)
        comp = jnp.where(active, one / (safe_dt * safe_gain), zero)
        target_eff = contract("nji,nj->ni", rot_jac, kp * e_rot + kd * v_ang_tgt)
        bias = jnp.where(active, -target_eff / safe_gain, zero)

        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (count, 3, 3))
        sym_w = jnp.asarray(0.5, dtype=dtype) * (w3 + jnp.swapaxes(w3, -1, -2))
        lhs = jnp.where(
            active[:, :, None] & active[:, None, :],
            sym_w + comp[:, :, None] * eye3,
            eye3,
        )
        rhs = jnp.where(active, -(v_rot + bias), zero)
        solved = solve_small_linear(SmallLinearSolvePlan(3), lhs, rhs)
        impulses = jnp.where(active, solved.value, zero)
        return impulses, solved.successful

    def implicit_terms(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        target_orientation: ArrayLike | None = None,
        target_angular_velocity: ArrayLike | None = None,
        target_position: ArrayLike | None = None,
        target_linear_velocity: ArrayLike | None = None,
        effective_response: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Return ``(diagonal_augmentation, explicit_effort)`` of shape ``(nv,)``."""

        q, v, q_tgt, v_ang_tgt, p_tgt, v_lin_tgt, dt = self._validate_inputs(
            configuration,
            velocity,
            target_orientation,
            target_angular_velocity,
            target_position,
            target_linear_velocity,
            step_size,
        )
        dtype = q.dtype
        zeros_nv = jnp.zeros((self.nv,), dtype=dtype)
        match self.plan.mode:
            case "box-constrained":
                return zeros_nv, zeros_nv
            case "implicit-diagonal":
                pass
            case unknown:
                assert_never(unknown)
        count = self.plan.count
        if count == 0 or self.nv == 0:
            return zeros_nv, zeros_nv
        zero = jnp.asarray(0.0, dtype=dtype)

        # Linear part
        lin_free = (self.lin_q_dofs >= 0) & (self.lin_v_dofs >= 0)
        safe_lq = jnp.clip(self.lin_q_dofs, 0, max(self.nq - 1, 0))
        safe_lv = jnp.clip(self.lin_v_dofs, 0, max(self.nv - 1, 0))
        q_lin = q[safe_lq]
        v_lin = v[safe_lv]
        kl = self.plan.linear_stiffness.astype(dtype)
        dl = self.plan.linear_damping.astype(dtype)
        d_lin = jnp.where(lin_free, dt * dl + (dt * dt) * kl, zero)
        tau_lin = jnp.where(
            lin_free,
            kl * (p_tgt - q_lin - dt * v_lin) + dl * (v_lin_tgt - v_lin),
            zero,
        )

        # Angular part: conservative virtual work tau = J_rot^T (kp * dc + kd * dv)
        # with exact diagonal augmentation sum_j (dt * kd_j + dt^2 * kp_j) J_rot[j, i]^2.
        coord_err, rot_jac, ka, da = self._angular_error_and_gains(q, q_tgt)
        rot_free = self.rot_v_dofs >= 0
        safe_rv = jnp.clip(self.rot_v_dofs, 0, max(self.nv - 1, 0))
        v_rot = v[safe_rv]
        c_dot = contract("nji,ni->nj", rot_jac, v_rot)
        coord_effort = ka * (coord_err - dt * c_dot) + da * (v_ang_tgt - c_dot)
        tau_rot = jnp.where(rot_free, contract("nji,nj->ni", rot_jac, coord_effort), zero)
        ka_diag = contract("nji,nj,nji->ni", rot_jac, ka, rot_jac)
        da_diag = contract("nji,nj,nji->ni", rot_jac, da, rot_jac)
        d_rot = jnp.where(rot_free, dt * da_diag + (dt * dt) * ka_diag, zero)

        # Combine into (count, 6) for effort-bound and motor-envelope clamping
        d_all = jnp.concatenate((d_lin, d_rot), axis=-1)
        tau_all = jnp.concatenate((tau_lin, tau_rot), axis=-1)
        v_all = jnp.concatenate((v_lin, v_rot), axis=-1)
        dof_all = jnp.concatenate((self.lin_v_dofs, self.rot_v_dofs), axis=-1)
        free_all = jnp.concatenate((lin_free, rot_free), axis=-1)

        r_all = (
            None
            if effective_response is None
            else jnp.broadcast_to(
                jnp.asarray(effective_response, dtype=dtype), (count, 6)
            )
        )
        d_all, tau_all = _clamp_implicit_drive_terms(
            v_all,
            tau_all,
            d_all,
            dt,
            self.plan.effort_lower.astype(dtype),
            self.plan.effort_upper.astype(dtype),
            self.plan.performance_envelope,
            r_all,
        )

        safe_dofs = jnp.clip(dof_all, 0, self.nv - 1).reshape((-1,))
        d_flat = jnp.where(free_all, d_all, zero).reshape((-1,))
        tau_flat = jnp.where(free_all, tau_all, zero).reshape((-1,))
        return zeros_nv.at[safe_dofs].add(d_flat), zeros_nv.at[safe_dofs].add(tau_flat)

    def box_constraint_rows(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        target_orientation: ArrayLike | None = None,
        target_angular_velocity: ArrayLike | None = None,
        target_position: ArrayLike | None = None,
        target_linear_velocity: ArrayLike | None = None,
        effective_response_3x3: ArrayLike | None = None,
        effective_linear_response: ArrayLike | None = None,
        accumulated_impulse: ArrayLike | None = None,
    ) -> MultiDOFDriveBoxRows:
        """Emit compliant box-constrained multi-DOF drive rows (with SLERP decoupling)."""

        q, v, q_tgt, v_ang_tgt, p_tgt, v_lin_tgt, dt = self._validate_inputs(
            configuration,
            velocity,
            target_orientation,
            target_angular_velocity,
            target_position,
            target_linear_velocity,
            step_size,
        )
        dtype = q.dtype
        count = self.plan.count
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (count, 3, 3))
        total_rows = 6 * count

        if self.plan.mode == "implicit-diagonal" or count == 0:
            return MultiDOFDriveBoxRows(
                jnp.zeros((total_rows, self.nv), dtype=dtype),
                jnp.full((total_rows, 3), -1, dtype=jnp.int32),
                jnp.zeros((total_rows, 3), dtype=dtype),
                jnp.zeros((total_rows, 3), dtype=jnp.bool_),
                jnp.zeros((total_rows,), dtype=dtype),
                jnp.zeros((total_rows,), dtype=dtype),
                jnp.zeros((total_rows,), dtype=dtype),
                jnp.zeros((total_rows,), dtype=dtype),
                jnp.zeros((total_rows,), dtype=jnp.bool_),
                jnp.zeros((total_rows,), dtype=jnp.bool_),
                eye3,
                jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(v)) & jnp.isfinite(dt),
            )

        coord_err, rot_jac, ka, da = self._angular_error_and_gains(q, q_tgt)

        # SLERP 3x3 symmetric decoupling when effective_response_3x3 is supplied!
        if self.plan.drive_kind == "slerp" and effective_response_3x3 is not None:
            w3 = jnp.asarray(effective_response_3x3, dtype=dtype)
            if w3.shape != (count, 3, 3):
                raise ValueError(
                    f"effective_response_3x3 must have shape {(count, 3, 3)}."
                )
            principal_r, raw_axes = _decouple_symmetric_3x3(w3)
            axes = jnp.where(self.has_spherical[:, None, None], raw_axes, eye3)
            r_rot = jnp.where(self.has_spherical[:, None], principal_r, zero)
            row_jac = jnp.swapaxes(axes, -1, -2)
        elif self.plan.drive_kind == "axis-independent":
            axes = eye3
            row_jac = rot_jac
            if effective_response_3x3 is None:
                r_rot = jnp.zeros((count, 3), dtype=dtype)
            else:
                w3 = jnp.asarray(effective_response_3x3, dtype=dtype)
                if w3.shape != (count, 3, 3):
                    raise ValueError(
                        f"effective_response_3x3 must have shape {(count, 3, 3)}."
                    )
                r_rot = contract("nji,nik,njk->nj", row_jac, w3, row_jac)
        else:
            axes = eye3
            row_jac = eye3
            r_rot = (
                jnp.zeros((count, 3), dtype=dtype)
                if effective_response_3x3 is None
                else jnp.diagonal(
                    jnp.asarray(effective_response_3x3, dtype=dtype), axis1=-2, axis2=-1
                )
            )
        r_lin = (
            jnp.zeros((count, 3), dtype=dtype)
            if effective_linear_response is None
            else jnp.broadcast_to(
                jnp.asarray(effective_linear_response, dtype=dtype), (count, 3)
            )
        )

        # Linear rows (3 per joint)
        lin_free = (self.lin_q_dofs >= 0) & (self.lin_v_dofs >= 0)
        safe_lq = jnp.clip(self.lin_q_dofs, 0, max(self.nq - 1, 0))
        q_lin = q[safe_lq] if self.nq > 0 else jnp.zeros((count, 3), dtype=dtype)
        kl = self.plan.linear_stiffness.astype(dtype)
        dl = self.plan.linear_damping.astype(dtype)
        lin_gain = dl + dt * kl
        lin_active = lin_free & (dt > zero) & (lin_gain > zero)
        safe_dt = jnp.where(dt > zero, dt, one)
        safe_lg = jnp.where(lin_active, lin_gain, one)
        lin_comp = jnp.where(lin_active, one / (safe_dt * safe_lg), zero)
        lin_bias = jnp.where(
            lin_active, -(kl * (p_tgt - q_lin) + dl * v_lin_tgt) / safe_lg, zero
        )

        # Angular rows (3 per joint, in principal basis for SLERP or coordinate basis for axis-independent)
        if self.plan.drive_kind == "axis-independent":
            e_rot_p = coord_err
            v_tgt_p = v_ang_tgt
            ka_p = ka
            da_p = da
        else:
            e_rot_p = contract("nja,nj->na", axes, coord_err)
            v_tgt_p = contract("nja,nj->na", axes, v_ang_tgt)
            # Project diagonal gain tensors into principal basis: q_a^T diag(k) q_a
            ka_p = contract("nja,nj,nja->na", axes, ka, axes)
            da_p = contract("nja,nj,nja->na", axes, da, axes)
        rot_gain = da_p + dt * ka_p
        rot_free = self.rot_v_dofs >= 0
        rot_active = rot_free & (dt > zero) & (rot_gain > zero)
        safe_rg = jnp.where(rot_active, rot_gain, one)
        rot_comp = jnp.where(rot_active, one / (safe_dt * safe_rg), zero)
        rot_bias = jnp.where(
            rot_active, -(ka_p * e_rot_p + da_p * v_tgt_p) / safe_rg, zero
        )

        # Effort bounds (6 per joint) + optional DC-motor performance envelope
        active_6 = jnp.concatenate((lin_active, rot_active), axis=-1)
        comp_6 = jnp.concatenate((lin_comp, rot_comp), axis=-1)
        bias_6 = jnp.concatenate((lin_bias, rot_bias), axis=-1)
        eff_lo = self.plan.effort_lower.astype(dtype)
        eff_hi = self.plan.effort_upper.astype(dtype)
        imp_lo = jnp.where(
            active_6, jnp.where(jnp.isfinite(eff_lo), safe_dt * eff_lo, eff_lo), zero
        )
        imp_hi = jnp.where(
            active_6, jnp.where(jnp.isfinite(eff_hi), safe_dt * eff_hi, eff_hi), zero
        )
        infeasible_6 = jnp.zeros((count, 6), dtype=jnp.bool_)

        if self.plan.performance_envelope is not None:
            safe_lv = jnp.clip(self.lin_v_dofs, 0, max(self.nv - 1, 0))
            safe_rv = jnp.clip(self.rot_v_dofs, 0, max(self.nv - 1, 0))
            v_lin = v[safe_lv] if self.nv > 0 else jnp.zeros((count, 3), dtype=dtype)
            v_rot_local = (
                v[safe_rv] if self.nv > 0 else jnp.zeros((count, 3), dtype=dtype)
            )
            v_rot_p = contract("nji,ni->nj", row_jac, v_rot_local)
            v_6 = jnp.concatenate((v_lin, v_rot_p), axis=-1)
            r_6 = jnp.concatenate((r_lin, r_rot), axis=-1)
            i0_6 = (
                jnp.zeros((count, 6), dtype=dtype)
                if accumulated_impulse is None
                else jnp.asarray(accumulated_impulse, dtype=dtype).reshape((count, 6))
            )
            env_lo, env_hi, env_infeas = (
                self.plan.performance_envelope.effective_impulse_bounds(
                    v_6, i0_6, r_6, safe_dt
                )
            )
            imp_lo = jnp.where(active_6, jnp.maximum(imp_lo, env_lo), zero)
            imp_hi = jnp.where(active_6, jnp.minimum(imp_hi, env_hi), zero)
            collapsed = imp_lo > imp_hi
            infeasible_6 = active_6 & (env_infeas | collapsed)
            imp_lo = jnp.where(infeasible_6, zero, imp_lo)
            imp_hi = jnp.where(infeasible_6, zero, imp_hi)

        # Assemble sparse (6*count, 3) DOF representation and dense (6*count, nv) Jacobian
        lin_idx_3 = jnp.concatenate(
            (
                self.lin_v_dofs[:, :, None],
                jnp.full((count, 3, 2), -1, dtype=jnp.int32),
            ),
            axis=-1,
        )
        lin_w_3 = (
            jnp.zeros((count, 3, 3), dtype=dtype)
            .at[:, :, 0]
            .set(jnp.where(lin_active, one, zero))
        )
        lin_m_3 = jnp.zeros((count, 3, 3), dtype=jnp.bool_).at[:, :, 0].set(lin_active)

        rot_idx_3 = jnp.broadcast_to(self.rot_v_dofs[:, None, :], (count, 3, 3))
        rot_w_3 = jnp.where(rot_active[:, :, None], row_jac, zero)
        rot_m_3 = (rot_idx_3 >= 0) & rot_active[:, :, None]

        dof_indices = jnp.concatenate((lin_idx_3, rot_idx_3), axis=1).reshape(
            (total_rows, 3)
        )
        dof_weights = jnp.concatenate((lin_w_3, rot_w_3), axis=1).reshape((total_rows, 3))
        dof_mask = jnp.concatenate((lin_m_3, rot_m_3), axis=1).reshape((total_rows, 3))
        j_dense = _scatter_sparse_rows_to_dense(
            dof_indices, dof_weights, dof_mask, self.nv
        )
        finite = (
            jnp.all(jnp.isfinite(q))
            & jnp.all(jnp.isfinite(v))
            & jnp.isfinite(dt)
            & jnp.all(jnp.isfinite(dof_weights))
            & jnp.all(jnp.isfinite(comp_6))
            & jnp.all(jnp.isfinite(bias_6))
        )
        return MultiDOFDriveBoxRows(
            j_dense,
            dof_indices,
            dof_weights,
            dof_mask,
            comp_6.reshape((total_rows,)),
            bias_6.reshape((total_rows,)),
            imp_lo.reshape((total_rows,)),
            imp_hi.reshape((total_rows,)),
            active_6.reshape((total_rows,)),
            infeasible_6.reshape((total_rows,)),
            axes,
            finite,
        )


# ---------------------------------------------------------------------------
# Multi-DOF Viscous Damping, Joint Friction, and Velocity Limits.
# ---------------------------------------------------------------------------


@final
class MultiDOFJointDampingEvaluation(StrictModule):
    """Generalized effort and nonnegative dissipation rate for multi-DOF damping."""

    generalized_effort: Array
    dissipation_rate: Array
    finite: Array
    successful: Array


@final
class MultiDOFJointDampingPlan(StrictModule, NonTrainableState):
    """Linear viscous damping on ``BALL`` and ``D6`` joints (explicit or implicit)."""

    joint_ids: Array
    linear_damping: Array
    angular_damping: Array
    implicit: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        angular_damping: ArrayLike,
        /,
        *,
        linear_damping: ArrayLike = 0.0,
        implicit: bool = False,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(implicit, bool):
            raise TypeError("implicit must be a bool.")
        ids = _unique_joint_ids(joint_ids, "MultiDOFJointDampingPlan")
        count = ids.size
        ang_d = _broadcast_3d(angular_damping, count, "angular_damping", nonnegative=True)
        lin_d = _broadcast_3d(linear_damping, count, "linear_damping", nonnegative=True)
        generated = canonical_fingerprint(
            {
                "kind": "multidof-joint-damping-plan",
                "implicit": implicit,
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "linear_damping": lin_d,
                        "angular_damping": ang_d,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.linear_damping = jnp.asarray(lin_d)
        self.angular_damping = jnp.asarray(ang_d)
        self.implicit = implicit
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedMultiDOFJointDamping:
        return PreparedMultiDOFJointDamping(self, articulation)


@final
class PreparedMultiDOFJointDamping(StrictModule, NonTrainableState):
    """Prepared viscous damping bound to active ``BALL`` and ``D6`` velocity DOFs."""

    plan: MultiDOFJointDampingPlan
    dof_indices: Array
    coefficients: Array
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: MultiDOFJointDampingPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "MultiDOFJointDamping",
            require_spherical=False,
        )
        lin_d = np.asarray(plan.linear_damping, dtype=np.float64)
        ang_d = np.asarray(plan.angular_damping, dtype=np.float64)
        dofs: list[int] = []
        coeffs: list[float] = []
        for row in range(plan.count):
            for axis in range(3):
                dof = int(resolved.lin_v_dofs[row, axis])
                if dof >= 0:
                    dofs.append(dof)
                    coeffs.append(float(lin_d[row, axis]))
            for axis in range(3):
                dof = int(resolved.rot_v_dofs[row, axis])
                if dof >= 0:
                    dofs.append(dof)
                    coeffs.append(float(ang_d[row, axis]))
        self.plan = plan
        self.dof_indices = jnp.asarray(dofs, dtype=jnp.int32)
        self.coefficients = jnp.asarray(coeffs, dtype=np.float64)
        self.nv = articulation.nv
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-multidof-joint-damping",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    def evaluate(self, velocity: ArrayLike, /) -> MultiDOFJointDampingEvaluation:
        rate = jnp.asarray(velocity)
        if rate.shape != (self.nv,) or not jnp.issubdtype(rate.dtype, jnp.floating):
            raise ValueError(f"velocity must be a floating vector of shape {(self.nv,)}.")
        dtype = rate.dtype
        if self.dof_indices.shape[0] == 0:
            zero = jnp.asarray(0.0, dtype=dtype)
            finite = jnp.all(jnp.isfinite(rate))
            return MultiDOFJointDampingEvaluation(
                jnp.zeros_like(rate), zero, finite, finite
            )
        c = self.coefficients.astype(dtype)
        joint_rate = rate[self.dof_indices]
        effort = -c * joint_rate
        generalized = jnp.zeros_like(rate).at[self.dof_indices].add(effort)
        dissipation = jnp.sum(c * joint_rate * joint_rate)
        finite = jnp.all(jnp.isfinite(rate)) & jnp.all(jnp.isfinite(generalized))
        return MultiDOFJointDampingEvaluation(generalized, dissipation, finite, finite)

    def diagonal_augmentation(self, step_size: ArrayLike, /) -> Array:
        """Implicit backward-Euler diagonal mass augmentation ``h * c`` on ``(nv,)``."""

        step = jnp.asarray(step_size)
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        dtype = (
            step.dtype
            if jnp.issubdtype(step.dtype, jnp.floating)
            else self.coefficients.dtype
        )
        zeros = jnp.zeros((self.nv,), dtype=dtype)
        if not self.plan.implicit or self.dof_indices.shape[0] == 0:
            return zeros
        return zeros.at[self.dof_indices].add(
            step.astype(dtype) * self.coefficients.astype(dtype)
        )


@final
class MultiDOFJointFrictionPlan(StrictModule, NonTrainableState):
    """Dry plus load-dependent Coulomb friction on ``BALL`` and ``D6`` joints."""

    joint_ids: Array
    dry_friction: Array
    load_coefficient: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        dry_friction: ArrayLike,
        load_coefficient: ArrayLike = 0.0,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "MultiDOFJointFrictionPlan")
        count = ids.size
        dry = _broadcast_6d(dry_friction, count, "dry_friction", nonnegative=True)
        load = _broadcast_6d(
            load_coefficient, count, "load_coefficient", nonnegative=True
        )
        generated = canonical_fingerprint(
            {
                "kind": "multidof-joint-friction-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "dry_friction": dry,
                        "load_coefficient": load,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.dry_friction = jnp.asarray(dry)
        self.load_coefficient = jnp.asarray(load)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedMultiDOFJointFriction:
        return PreparedMultiDOFJointFriction(self, articulation)


@final
class PreparedMultiDOFJointFriction(StrictModule, NonTrainableState):
    """Dry and load-dependent friction bound to active ``BALL`` / ``D6`` velocity DOFs."""

    plan: MultiDOFJointFrictionPlan
    v_dof_indices: Array
    edge_indices: Array
    dry_coefficients: Array
    load_coefficients: Array
    nv: int = eqx.field(static=True)
    edge_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: MultiDOFJointFrictionPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "MultiDOFJointFriction",
            require_spherical=False,
        )
        dry_6 = np.asarray(plan.dry_friction, dtype=np.float64)
        load_6 = np.asarray(plan.load_coefficient, dtype=np.float64)
        dofs: list[int] = []
        edges: list[int] = []
        dry_list: list[float] = []
        load_list: list[float] = []
        for row in range(plan.count):
            edge = int(resolved.edge_indices[row])
            for axis in range(3):
                dof = int(resolved.lin_v_dofs[row, axis])
                if dof >= 0:
                    dofs.append(dof)
                    edges.append(edge)
                    dry_list.append(float(dry_6[row, axis]))
                    load_list.append(float(load_6[row, axis]))
            for axis in range(3):
                dof = int(resolved.rot_v_dofs[row, axis])
                if dof >= 0:
                    dofs.append(dof)
                    edges.append(edge)
                    dry_list.append(float(dry_6[row, 3 + axis]))
                    load_list.append(float(load_6[row, 3 + axis]))
        self.plan = plan
        self.v_dof_indices = jnp.asarray(dofs, dtype=jnp.int32)
        self.edge_indices = jnp.asarray(edges, dtype=jnp.int32)
        self.dry_coefficients = jnp.asarray(dry_list, dtype=np.float64)
        self.load_coefficients = jnp.asarray(load_list, dtype=np.float64)
        self.nv = articulation.nv
        self.edge_count = articulation.edge_count
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-multidof-joint-friction",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    @property
    def dof_count(self) -> int:
        return self.v_dof_indices.shape[0]

    def impulse_bounds(
        self,
        step_size: ArrayLike,
        joint_wrenches: ArrayLike | None = None,
        /,
    ) -> tuple[Array, Array]:
        """Return symmetric box impulse bounds ``(-h * tau_max, +h * tau_max)``."""

        step = jnp.asarray(step_size)
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        if joint_wrenches is None:
            dtype = (
                step.dtype
                if jnp.issubdtype(step.dtype, jnp.floating)
                else self.dry_coefficients.dtype
            )
            tau_max = self.dry_coefficients.astype(dtype)
        else:
            wrenches = jnp.asarray(joint_wrenches)
            if wrenches.shape != (self.edge_count, 6) or not jnp.issubdtype(
                wrenches.dtype, jnp.floating
            ):
                raise ValueError(
                    "joint_wrenches must be a floating array of shape "
                    f"{(self.edge_count, 6)}."
                )
            dtype = wrenches.dtype
            if self.dof_count == 0:
                empty = jnp.zeros((0,), dtype=dtype)
                return empty, empty
            selected = wrenches[self.edge_indices]
            force_norm = safe_norm(selected[:, :3], axis=-1)
            torque_norm = safe_norm(selected[:, 3:], axis=-1)
            tau_max = self.dry_coefficients.astype(dtype) + self.load_coefficients.astype(
                dtype
            ) * (force_norm + torque_norm)
        bound = step.astype(dtype) * tau_max
        return -bound, bound


@final
class MultiDOFVelocityLimitPlan(StrictModule, NonTrainableState):
    """Per-axis and optional isotropic speed limits on ``BALL`` and ``D6`` joints."""

    joint_ids: Array
    linear_lower: Array
    linear_upper: Array
    angular_lower: Array
    angular_upper: Array
    max_angular_speed: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        /,
        *,
        angular_lower: ArrayLike = -np.inf,
        angular_upper: ArrayLike = np.inf,
        linear_lower: ArrayLike = -np.inf,
        linear_upper: ArrayLike = np.inf,
        max_angular_speed: ArrayLike = np.inf,
        plan_id: str | None = None,
    ) -> None:
        ids = _unique_joint_ids(joint_ids, "MultiDOFVelocityLimitPlan")
        count = ids.size
        lin_lo = _broadcast_3d(linear_lower, count, "linear_lower", allow_inf=True)
        lin_hi = _broadcast_3d(linear_upper, count, "linear_upper", allow_inf=True)
        ang_lo = _broadcast_3d(angular_lower, count, "angular_lower", allow_inf=True)
        ang_hi = _broadcast_3d(angular_upper, count, "angular_upper", allow_inf=True)
        max_spd = _broadcast_1d(
            max_angular_speed,
            count,
            "max_angular_speed",
            allow_inf=True,
            nonnegative=True,
        )
        _validate_bound_pair(lin_lo, lin_hi, "linear velocity", strict=False)
        _validate_bound_pair(ang_lo, ang_hi, "angular velocity", strict=False)
        has_any = (
            np.any(np.isfinite(lin_lo), axis=1)
            | np.any(np.isfinite(lin_hi), axis=1)
            | np.any(np.isfinite(ang_lo), axis=1)
            | np.any(np.isfinite(ang_hi), axis=1)
            | np.isfinite(max_spd)
        )
        if np.any(~has_any):
            raise ValueError(
                "Every multi-DOF velocity limit joint must specify at least one finite bound."
            )
        generated = canonical_fingerprint(
            {
                "kind": "multidof-velocity-limit-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "linear_lower": lin_lo,
                        "linear_upper": lin_hi,
                        "angular_lower": ang_lo,
                        "angular_upper": ang_hi,
                        "max_angular_speed": max_spd,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.linear_lower = jnp.asarray(lin_lo)
        self.linear_upper = jnp.asarray(lin_hi)
        self.angular_lower = jnp.asarray(ang_lo)
        self.angular_upper = jnp.asarray(ang_hi)
        self.max_angular_speed = jnp.asarray(max_spd)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedMultiDOFVelocityLimits:
        return PreparedMultiDOFVelocityLimits(self, articulation)


@final
class PreparedMultiDOFVelocityLimits(StrictModule, NonTrainableState):
    """Prepared per-axis and isotropic speed unilateral limits on ``BALL`` / ``D6`` joints."""

    plan: MultiDOFVelocityLimitPlan
    row_dof: Array
    row_sign: Array
    row_bound: Array
    row_valid: Array
    rot_v_dofs: Array
    speed_valid: Array
    velocity_space: ArraySpace
    row_space: ArraySpace
    nv: int = eqx.field(static=True)
    axis_capacity: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: MultiDOFVelocityLimitPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        resolved = _resolve_multidof_joints(
            articulation,
            np.asarray(plan.joint_ids, dtype=np.int64),
            "MultiDOFVelocityLimit",
            require_spherical=False,
        )
        dtype = np.dtype(articulation.reference_position.dtype)
        lin_lo = np.asarray(plan.linear_lower, dtype=np.float64)
        lin_hi = np.asarray(plan.linear_upper, dtype=np.float64)
        ang_lo = np.asarray(plan.angular_lower, dtype=np.float64)
        ang_hi = np.asarray(plan.angular_upper, dtype=np.float64)

        dofs: list[int] = []
        signs: list[float] = []
        bounds: list[float] = []
        valid: list[bool] = []
        for row in range(plan.count):
            for axis in range(3):
                dof = int(resolved.lin_v_dofs[row, axis])
                for sign, bound in ((1.0, lin_lo[row, axis]), (-1.0, lin_hi[row, axis])):
                    is_v = dof >= 0 and math.isfinite(float(bound))
                    dofs.append(dof if dof >= 0 else 0)
                    signs.append(sign)
                    bounds.append(float(bound) if is_v else 0.0)
                    valid.append(is_v)
            for axis in range(3):
                dof = int(resolved.rot_v_dofs[row, axis])
                for sign, bound in ((1.0, ang_lo[row, axis]), (-1.0, ang_hi[row, axis])):
                    is_v = dof >= 0 and math.isfinite(float(bound))
                    dofs.append(dof if dof >= 0 else 0)
                    signs.append(sign)
                    bounds.append(float(bound) if is_v else 0.0)
                    valid.append(is_v)

        speed_max = np.asarray(plan.max_angular_speed, dtype=np.float64)
        has_rot = np.any(resolved.rot_v_dofs >= 0, axis=1)
        speed_valid = has_rot & np.isfinite(speed_max)

        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-multidof-velocity-limits",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )
        axis_cap = len(dofs)
        self.plan = plan
        self.row_dof = jnp.asarray(dofs, dtype=jnp.int32)
        self.row_sign = jnp.asarray(signs, dtype=dtype)
        self.row_bound = jnp.asarray(bounds, dtype=dtype)
        self.row_valid = jnp.asarray(valid, dtype=jnp.bool_)
        self.rot_v_dofs = jnp.asarray(resolved.rot_v_dofs, dtype=jnp.int32)
        self.speed_valid = jnp.asarray(speed_valid, dtype=jnp.bool_)
        self.velocity_space = articulation.generalized_velocity_space
        self.row_space = ArraySpace(
            (axis_cap,), dtype=dtype, space_id=f"{prepared_id}:velocity-limit-rows"
        )
        self.nv = articulation.nv
        self.axis_capacity = axis_cap
        self.prepared_id = prepared_id

    def _velocity(self, value: ArrayLike, /) -> Array:
        rate = jnp.asarray(value)
        if rate.shape != (self.nv,) or not jnp.issubdtype(rate.dtype, jnp.floating):
            raise ValueError(
                f"generalized_velocity must be a floating vector of shape {(self.nv,)}."
            )
        return rate

    def velocity_gaps(self, generalized_velocity: ArrayLike, /) -> Array:
        """Signed per-axis velocity margins ``v - lower`` and ``upper - v``."""

        rate = self._velocity(generalized_velocity)
        dtype = rate.dtype
        if self.axis_capacity == 0 or self.nv == 0:
            return jnp.zeros((self.axis_capacity,), dtype=dtype)
        gap = self.row_sign.astype(dtype) * (
            rate[self.row_dof] - self.row_bound.astype(dtype)
        )
        return jnp.where(self.row_valid, gap, jnp.asarray(0.0, dtype=dtype))

    def row_velocity(self, generalized_velocity: ArrayLike, /) -> Array:
        """``G v`` for per-axis velocity-limit rows."""

        rate = self._velocity(generalized_velocity)
        dtype = rate.dtype
        if self.axis_capacity == 0 or self.nv == 0:
            return jnp.zeros((self.axis_capacity,), dtype=dtype)
        return jnp.where(
            self.row_valid,
            self.row_sign.astype(dtype) * rate[self.row_dof],
            jnp.asarray(0.0, dtype=dtype),
        )

    def generalized_impulse(self, row_impulse: ArrayLike, /) -> Array:
        """``G* p`` for per-axis velocity-limit row impulses."""

        imp = jnp.asarray(row_impulse)
        if imp.shape != (self.axis_capacity,) or not jnp.issubdtype(
            imp.dtype, jnp.floating
        ):
            raise ValueError(
                f"row_impulse must be a floating vector of shape {(self.axis_capacity,)}."
            )
        dtype = imp.dtype
        zeros = jnp.zeros((self.nv,), dtype=dtype)
        if self.axis_capacity == 0 or self.nv == 0:
            return zeros
        signed = jnp.where(
            self.row_valid,
            self.row_sign.astype(dtype) * imp,
            jnp.asarray(0.0, dtype=dtype),
        )
        return zeros.at[self.row_dof].add(signed)

    def jacobian_operator(
        self, dtype: DTypeLike | None = None, /
    ) -> FunctionLinearOperator:
        """Row Jacobian ``G`` for per-axis multi-DOF velocity limits."""

        if dtype is None:
            source = self.velocity_space
            target = self.row_space
        else:
            target_dtype = np.dtype(dtype)
            source = ArraySpace(
                (self.nv,),
                dtype=target_dtype,
                space_id=self.velocity_space.space_id,
            )
            target = ArraySpace(
                (self.axis_capacity,),
                dtype=target_dtype,
                space_id=self.row_space.space_id,
            )
        return FunctionLinearOperator(
            self.row_velocity,
            source=source,
            target=target,
            transpose_action=self.generalized_impulse,
            operator_id=f"{self.prepared_id}:multidof-velocity-limit-jacobian",
        )

    def evaluate_rows(self, generalized_velocity: ArrayLike, /) -> MultiDOFJointLimitRows:
        """Emit per-axis plus isotropic angular-speed unilateral rows in ``R^nv``."""

        rate = self._velocity(generalized_velocity)
        dtype = rate.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        count = self.plan.count
        axis_gap = self.velocity_gaps(rate)
        axis_idx = jnp.concatenate(
            (
                jnp.where(self.row_valid, self.row_dof, jnp.asarray(-1, dtype=jnp.int32))[
                    :, None
                ],
                jnp.full((self.axis_capacity, 2), -1, dtype=jnp.int32),
            ),
            axis=-1,
        )
        axis_w = (
            jnp.zeros((self.axis_capacity, 3), dtype=dtype)
            .at[:, 0]
            .set(jnp.where(self.row_valid, self.row_sign.astype(dtype), zero))
        )
        axis_m = (
            jnp.zeros((self.axis_capacity, 3), dtype=jnp.bool_)
            .at[:, 0]
            .set(self.row_valid)
        )

        # Isotropic angular speed rows: ||omega|| <= max_angular_speed -> J = -omega / ||omega||.
        safe_rv = jnp.clip(self.rot_v_dofs, 0, max(self.nv - 1, 0))
        omega = (
            jnp.where(self.rot_v_dofs >= 0, rate[safe_rv], zero)
            if self.nv > 0
            else jnp.zeros((count, 3), dtype=dtype)
        )
        speed = safe_norm(omega, axis=-1)
        speed_nz = speed > zero
        safe_speed = domain_guard(speed_nz, speed, one)
        spd_dir = jnp.where(
            (self.speed_valid & speed_nz)[:, None], -omega / safe_speed[:, None], zero
        )
        max_spd = jnp.where(
            self.speed_valid, self.plan.max_angular_speed.astype(dtype), zero
        )
        spd_gap = jnp.where(self.speed_valid, max_spd - speed, zero)
        spd_m = (self.rot_v_dofs >= 0) & self.speed_valid[:, None]

        dof_indices = jnp.concatenate((axis_idx, self.rot_v_dofs), axis=0)
        dof_weights = jnp.concatenate((axis_w, spd_dir), axis=0)
        dof_mask = jnp.concatenate((axis_m, spd_m), axis=0)
        gap = jnp.concatenate((axis_gap, spd_gap), axis=0)
        valid = jnp.concatenate((self.row_valid, self.speed_valid), axis=0)
        j_dense = _scatter_sparse_rows_to_dense(
            dof_indices, dof_weights, dof_mask, self.nv
        )
        active = valid & (gap <= zero)
        finite = (
            jnp.all(jnp.isfinite(rate))
            & jnp.all(jnp.isfinite(dof_weights))
            & jnp.all(jnp.isfinite(gap))
        )
        return MultiDOFJointLimitRows(
            j_dense,
            dof_indices,
            dof_weights,
            dof_mask,
            gap,
            active,
            valid,
            jnp.zeros((count,), dtype=jnp.bool_),
            finite,
        )


__all__ = [
    "AngularLimitKind",
    "D6JointLimitPlan",
    "DriveEnvelopeClampResult",
    "JointDriveMode",
    "JointDrivePerformanceEnvelope",
    "MultiDOFDriveBoxRows",
    "MultiDOFDriveKind",
    "MultiDOFJointDampingEvaluation",
    "MultiDOFJointDampingPlan",
    "MultiDOFJointDrivePlan",
    "MultiDOFJointFrictionPlan",
    "MultiDOFJointLimitRows",
    "MultiDOFVelocityLimitPlan",
    "PreparedD6JointLimits",
    "PreparedMultiDOFJointDamping",
    "PreparedMultiDOFJointDrives",
    "PreparedMultiDOFJointFriction",
    "PreparedMultiDOFVelocityLimits",
    "PreparedSwingConeLimits",
    "PreparedSwingPyramidLimits",
    "SwingConeLimitPlan",
    "SwingPyramidLimitPlan",
    "clamp_drive_impulse_envelope",
    "ellipse_clamp",
    "swing_cone_limit_geometry",
    "swing_twist_decomposition",
    "swing_twist_velocity_jacobian",
]
