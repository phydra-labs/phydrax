#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Implicit-compliance vessel confinement contact with two-pass witness projection.

Composes Phydrax's native ``ContactConeProgram``, ``BarrierNormalContactLaw``,
``RegularizedCoulombContactLaw``, and ``RollingSpinningResistancePlan`` with
``ContinuousSupportConfinementWitnessPlan`` for single rigid microrobots inside
analytic straight or curved blood-vessel lumens.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import IntFlag
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    reason_bits_where,
    safe_norm,
    switch_where,
)
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ..._validation import canonical_identifier
from ...discretization.contact._confinement_geometry import (
    ConfinementWitnessEvaluation,
    ContinuousSupportConfinementWitnessPlan,
)
from ...discretization.contact._distance import contact_tangent_basis
from ...discretization.particle._rigid_body import (
    _quaternion_retract,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
)
from ...geometry._contracts import CompiledGeometry
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    DualSpace,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ...typing import checked, Identifier, parse
from ._cone import (
    contact_cone_space,
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
    ContactConeResult,
    ContactConeSolverPlan,
    dense_contact_response,
    project_signorini_coulomb_product,
    solve_contact_cone,
)
from ._impact import (
    evaluate_rolling_spinning_resistance,
    RollingSpinningResistancePlan,
)
from ._materials import ContactMaterialPairTable
from ._normal_laws import BarrierNormalContactLaw
from ._route_state import ContactRouteState
from ._tangential_laws import RegularizedCoulombContactLaw


type ConfinementContactLaw = Literal["inelastic-cone", "coulomb-cone", "smooth-barrier"]

_HIGHEST = jax.lax.Precision.HIGHEST


class ImplicitConfinementReason(IntFlag):
    """Domain admissibility reason bits for implicit vessel confinement steps."""

    NONE = 0
    NONPOSITIVE_STEP_SIZE = 1 << (DOMAIN_REASON_SHIFT + 0)
    PENETRATION = 1 << (DOMAIN_REASON_SHIFT + 1)
    UNCONVERGED = 1 << (DOMAIN_REASON_SHIFT + 2)
    INVALID_WITNESS = 1 << (DOMAIN_REASON_SHIFT + 3)
    BARRIER_INADMISSIBLE = 1 << (DOMAIN_REASON_SHIFT + 4)


def _validate_real_scalar(
    value: object,
    name: str,
    /,
    *,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    if strictly_positive:
        if scalar <= 0.0:
            raise ValueError(f"{name} must be strictly positive.")
    elif scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return scalar


def _validate_int_scalar(value: object, name: str, /, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return integer


def _unpack_single_body_kinematics(
    kinematics: RigidBodyKinematics, /
) -> tuple[Array, Array, jnp.dtype, bool, Array]:
    """Validate and extract single-body ``(position_3, quat_4, dtype, batched, finite)``."""
    pos = jnp.asarray(kinematics.position)
    vel = jnp.asarray(kinematics.velocity)
    quat = jnp.asarray(kinematics.orientation)
    omega = jnp.asarray(kinematics.angular_velocity)
    dtype = pos.dtype
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError("start_kinematics leaves must use a floating-point dtype.")
    if any(leaf.dtype != dtype for leaf in (vel, quat, omega)):
        raise TypeError("All start_kinematics leaves must share one dtype.")
    if pos.shape == (1, 3):
        if vel.shape != (1, 3) or quat.shape != (1, 4) or omega.shape != (1, 3):
            raise ValueError(
                "Single-body batched kinematics require (1, 3)/(1, 4) leaf shapes."
            )
        batched = True
        pos_3 = pos[0]
        quat_4 = quat[0]
    elif pos.shape == (3,):
        if vel.shape != (3,) or quat.shape != (4,) or omega.shape != (3,):
            raise ValueError(
                "Single-body unbatched kinematics require (3,)/(4,) leaf shapes."
            )
        batched = False
        pos_3 = pos
        quat_4 = quat
    else:
        raise ValueError(
            "ImplicitConfinementContactPlan requires a single 3-D body with "
            f"position shape (3,) or (1, 3); got {pos.shape}."
        )
    quat_nonzero = jnp.sum(quat_4 * quat_4) > jnp.asarray(0.0, dtype=dtype)
    return pos_3, quat_4, dtype, batched, tree_allfinite(kinematics) & quat_nonzero


def _pack_single_body_kinematics(
    position: Array,
    velocity: Array,
    orientation: Array,
    angular_velocity: Array,
    batched: bool,
    /,
) -> RigidBodyKinematics:
    if batched:
        return RigidBodyKinematics(
            position[None, :],
            velocity[None, :],
            orientation[None, :],
            angular_velocity[None, :],
        )
    return RigidBodyKinematics(position, velocity, orientation, angular_velocity)


def _normalize_free_velocity(free_velocity_6: ArrayLike, dtype: jnp.dtype, /) -> Array:
    raw = jnp.asarray(free_velocity_6)
    if (
        raw.dtype == jnp.bool_
        or jnp.issubdtype(raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(raw.dtype, jnp.number)
    ):
        raise TypeError("free_velocity_6 must be a real numeric array.")
    arr = raw.astype(dtype)
    if arr.shape == (1, 6):
        return arr[0]
    if arr.shape == (6,):
        return arr
    raise ValueError(f"free_velocity_6 must have shape (6,) or (1, 6); got {arr.shape}.")


def _normalize_step_size(
    step_size: ArrayLike, dtype: jnp.dtype, /
) -> tuple[Array, Array, Array]:
    raw = jnp.asarray(step_size)
    if (
        raw.dtype == jnp.bool_
        or jnp.issubdtype(raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(raw.dtype, jnp.number)
    ):
        raise TypeError("step_size must be a real scalar.")
    if raw.ndim != 0:
        raise ValueError("step_size must be a scalar.")
    dt = raw.astype(dtype)
    if not isinstance(dt, jax.core.Tracer):
        dt_host = float(np.asarray(dt))
        if not math.isfinite(dt_host) or dt_host <= 0.0:
            raise ValueError("step_size must be finite and positive.")
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    dt_positive = jnp.isfinite(dt) & (dt > zero)
    safe_dt = jnp.where(dt_positive, dt, one)
    return dt, safe_dt, dt_positive


def _prepare_compliance(
    compliance_6x6_or_op: ArrayLike | AbstractLinearOperator,
    dtype: jnp.dtype,
    /,
) -> tuple[Callable[[Array], Array], Array, Array]:
    """Normalize a 6x6 compliance matrix or ``AbstractLinearOperator``."""
    if isinstance(compliance_6x6_or_op, AbstractLinearOperator):
        if compliance_6x6_or_op.batch_shape:
            raise ValueError("Compliance operator cannot be operator-batched.")
        vel_space = ArraySpace((6,), dtype=dtype)
        effort_space = DualSpace(vel_space)
        if not compliance_6x6_or_op.target.compatible(
            vel_space
        ) or not compliance_6x6_or_op.source.compatible(effort_space):
            raise ValueError(
                "Compliance operator must map DualSpace(ArraySpace((6,))) to "
                "ArraySpace((6,))."
            )
        op = compliance_6x6_or_op

        def apply_op(wrench: Array) -> Array:
            return jnp.asarray(op.mv(wrench), dtype=dtype)

        c_matrix = jax.vmap(apply_op)(jnp.eye(6, dtype=dtype)).T
        return apply_op, c_matrix, jnp.all(jnp.isfinite(c_matrix))

    raw = jnp.asarray(compliance_6x6_or_op)
    if (
        raw.dtype == jnp.bool_
        or jnp.issubdtype(raw.dtype, jnp.complexfloating)
        or not jnp.issubdtype(raw.dtype, jnp.number)
    ):
        raise TypeError("compliance_6x6_or_op must be a real (6, 6) array or operator.")
    c_matrix = raw.astype(dtype)
    if c_matrix.shape != (6, 6):
        raise ValueError(
            f"Compliance array must have shape (6, 6); got {c_matrix.shape}."
        )

    def apply_mat(wrench: Array) -> Array:
        return contract(
            "ij,j->i",
            c_matrix,
            wrench,
            use_blas=False,
            precision=_HIGHEST,
        )

    return apply_mat, c_matrix, jnp.all(jnp.isfinite(c_matrix))


def _build_normal_jacobian(arms: Array, normals: Array, /) -> Array:
    """Build ``(M, 1, 6)`` unilateral normal Jacobian ``[n^T, (r x n)^T]``."""
    cross = jnp.cross(arms, normals)
    return jnp.concatenate((normals, cross), axis=-1)[:, None, :]


def _build_frame_jacobian(arms: Array, normals: Array, /) -> tuple[Array, Array]:
    """Build ``(M, 3, 6)`` contact-frame Jacobian and ``(M, 3, 2)`` tangent basis."""
    tangent = contact_tangent_basis(normals)
    basis = jnp.concatenate(
        (normals[:, None, :], jnp.swapaxes(tangent, -1, -2)),
        axis=-2,
    )
    arms_b = jnp.broadcast_to(arms[:, None, :], basis.shape)
    cross = jnp.cross(arms_b, basis)
    return jnp.concatenate((basis, cross), axis=-1), tangent


def _deduplicate_active_witnesses(
    arms: Array,
    normals: Array,
    priority_score: Array,
    active_mask: Array,
    /,
) -> Array:
    """Keep the most-violated witness per near-coincident cluster in pure JAX.

    Multiple contact groups whose continuous support queries converge to the
    same surface crest produce near-identical Jacobian rows and ill-conditioned
    Delassus blocks. Ordering strictly by ``(priority_score, index)`` selects
    one unique deepest representative per spatial/normal cluster without host
    synchronization.
    """
    count = arms.shape[0]
    dtype = arms.dtype
    max_arm = jnp.max(safe_norm(arms, axis=-1))
    cluster_tol = jnp.maximum(
        jnp.asarray(5.0e-3, dtype=dtype) * max_arm,
        jnp.asarray(1.0e-9, dtype=dtype),
    )
    diff = arms[:, None, :] - arms[None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    normal_dot = jnp.sum(normals[:, None, :] * normals[None, :, :], axis=-1)
    same_cluster = (
        active_mask[:, None]
        & active_mask[None, :]
        & (dist_sq <= cluster_tol * cluster_tol)
        & (normal_dot >= jnp.asarray(0.995, dtype=dtype))
    )
    indices = jnp.arange(count, dtype=jnp.int32)
    other_better = (priority_score[None, :] < priority_score[:, None]) | (
        (priority_score[None, :] == priority_score[:, None])
        & (indices[None, :] < indices[:, None])
    )
    shadowed = jnp.any(same_cluster & other_better, axis=-1)
    return active_mask & (~shadowed)


def _assemble_delassus(jacobian: Array, c_matrix: Array, /) -> tuple[Array, Array]:
    """Assemble ``W = J C J^T`` at ``Precision.HIGHEST``."""
    count, width, _ = jacobian.shape
    c_jt = contract(
        "ij,mwj->mwi",
        c_matrix,
        jacobian,
        use_blas=False,
        precision=_HIGHEST,
    )
    w_tensor = contract(
        "mwi,nvi->mwnv",
        jacobian,
        c_jt,
        use_blas=False,
        precision=_HIGHEST,
    )
    return w_tensor, w_tensor.reshape((count * width, count * width))


def _pgs_warm_start(
    w_tensor: Array,
    law_free: Array,
    valid: Array,
    friction: Array,
    *,
    is_coulomb: bool,
    iterations: int,
) -> Array:
    """Projected Gauss-Seidel warm start for fixed-width block cone programs."""
    count, width = law_free.shape
    dtype = law_free.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    idx = jnp.arange(count, dtype=jnp.int32)
    diag_n = w_tensor[idx, 0, idx, 0]
    init = jnp.zeros((count, width), dtype=dtype)

    if not is_coulomb:

        def sweep_normal(_sweep: int, lam: Array) -> Array:
            def block_step(i: int, current: Array) -> Array:
                res = jnp.sum(w_tensor[i, 0, :, 0] * current[:, 0]) + law_free[i, 0]
                d_i = diag_n[i]
                active = valid[i] & (d_i > tiny)
                safe_d = jnp.where(active, d_i, one)
                cand = jnp.maximum(current[i, 0] - res / safe_d, zero)
                return current.at[i, 0].set(jnp.where(active, cand, zero))

            return jax.lax.fori_loop(0, count, block_step, lam)

        return jax.lax.fori_loop(0, iterations, sweep_normal, init)

    diag_t = jnp.maximum(w_tensor[idx, 1, idx, 1], w_tensor[idx, 2, idx, 2])

    def sweep_coulomb(_sweep: int, lam: Array) -> Array:
        def block_step(i: int, current: Array) -> Array:
            res_n = jnp.sum(w_tensor[i, 0, :, :] * current) + law_free[i, 0]
            dn_i = diag_n[i]
            active_n = valid[i] & (dn_i > tiny)
            safe_dn = jnp.where(active_n, dn_i, one)
            lam_n = jnp.where(
                active_n, jnp.maximum(current[i, 0] - res_n / safe_dn, zero), zero
            )
            updated = current.at[i, 0].set(lam_n)

            res_t = (
                contract(
                    "vnw,nw->v",
                    w_tensor[i, 1:, :, :],
                    updated,
                    use_blas=False,
                    precision=_HIGHEST,
                )
                + law_free[i, 1:]
            )
            dt_i = diag_t[i]
            active_t = valid[i] & (dt_i > tiny)
            safe_dt = jnp.where(active_t, dt_i, one)
            lam_t = jnp.where(active_t, updated[i, 1:] - res_t / safe_dt, zero)
            trial = jnp.concatenate((lam_n[None], lam_t), axis=0)
            projected = project_signorini_coulomb_product(trial, friction[i])
            return updated.at[i, :].set(jnp.where(valid[i], projected, zero))

        return jax.lax.fori_loop(0, count, block_step, lam)

    return jax.lax.fori_loop(0, iterations, sweep_coulomb, init)


def _solve_confinement_cone(
    w_tensor: Array,
    w_2d: Array,
    free_vel: Array,
    normal_bias: Array,
    valid: Array,
    *,
    is_coulomb: bool,
    friction_coefficient: float,
    velocity_tolerance: Array,
    pgs_iterations: int,
    program_id: str,
) -> ContactConeResult:
    """Build and solve a scaled ``ContactConeProgram`` with PGS warm-starting."""
    count, width = free_vel.shape
    dtype = free_vel.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    diag_vals = jnp.abs(jnp.diagonal(w_2d))
    active_comp = jnp.repeat(valid, width)
    w_scale_raw = jnp.max(jnp.where(active_comp, diag_vals, zero))
    w_scale = jnp.where(jnp.isfinite(w_scale_raw) & (w_scale_raw > eps), w_scale_raw, one)

    law_free = free_vel.at[:, 0].add(normal_bias)
    v_mag_raw = jnp.max(jnp.where(valid[:, None], jnp.abs(law_free), zero))
    v_mag = jnp.where(
        jnp.isfinite(v_mag_raw) & (v_mag_raw > velocity_tolerance),
        v_mag_raw,
        velocity_tolerance,
    )

    ref_vel = jnp.sqrt(w_scale)
    imp_tol = velocity_tolerance / w_scale
    f_char = v_mag / w_scale
    work_tol = jnp.maximum(
        velocity_tolerance * imp_tol,
        jnp.asarray(10.0, dtype=dtype) * f_char * velocity_tolerance,
    )
    certificate = ContactCertificatePolicy(
        ("confinement",),
        reference_velocity=ref_vel,
        impulse_tolerance=imp_tol,
        law_velocity_tolerance=velocity_tolerance,
        slip_speed_tolerance=velocity_tolerance,
        complementarity_work_tolerance=work_tol,
        friction_work_tolerance=work_tol,
    )
    if is_coulomb:
        layout = ContactBlockLayout.coulomb(count, width, unit_family=0, family_count=1)
        mu_vec = jnp.full((count,), friction_coefficient, dtype=dtype)
    else:
        layout = ContactBlockLayout(
            np.full((count,), int(ContactBlockLaw.NORMAL_ONLY), dtype=np.int8),
            np.full((count,), int(ContactBlockIdentity.CONTACT_ROUTE), dtype=np.int8),
            np.ones((count, 1), dtype=np.bool_),
            np.zeros((count,), dtype=np.int32),
            family_count=1,
        )
        mu_vec = jnp.zeros((count,), dtype=dtype)

    space = contact_cone_space(count, width, dtype)
    response = dense_contact_response(
        w_2d,
        space,
        operator_id=f"{program_id}:delassus",
    )
    program = ContactConeProgram(
        response,
        free_vel,
        jnp.zeros((count, width), dtype=dtype),
        mu_vec,
        jnp.arange(count, dtype=jnp.int64),
        valid,
        layout,
        certificate,
        program_id,
        static_friction=mu_vec,
        normal_bias=normal_bias,
    )
    pgs_init = _pgs_warm_start(
        w_tensor,
        law_free,
        valid,
        mu_vec,
        is_coulomb=is_coulomb,
        iterations=pgs_iterations,
    )
    solver = ContactConeSolverPlan(
        maximum_iterations=max(8 * pgs_iterations, 80),
        absolute_tolerance=1.0e-12,
        relative_tolerance=1.0e-10,
    )
    return solve_contact_cone(program, solver=solver, initial_impulse=pgs_init)


def _apply_rolling_spinning_resistance(
    witnesses: ConfinementWitnessEvaluation,
    normal_force: Array,
    v_after_contact: Array,
    apply_c: Callable[[Array], Array],
    safe_dt: Array,
    *,
    rolling_coefficient: float,
    spinning_coefficient: float,
) -> tuple[Array, Array, Array]:
    """Evaluate rolling/spinning torque wrench without reversing angular velocity."""
    dtype = v_after_contact.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    if rolling_coefficient == 0.0 and spinning_coefficient == 0.0:
        return jnp.zeros((3,), dtype=dtype), v_after_contact, jnp.asarray(True)

    rs_plan = RollingSpinningResistancePlan(
        rolling_coefficient=rolling_coefficient,
        spinning_coefficient=spinning_coefficient,
    )
    count = witnesses.gaps.shape[0]
    omega_curr = v_after_contact[3:]
    omega_b = jnp.broadcast_to(omega_curr[None, :], (count, 3))
    eff_radius = jnp.maximum(
        safe_norm(witnesses.witness_arms_world, axis=-1),
        jnp.asarray(1.0e-12, dtype=dtype),
    )
    normal_impulse = jnp.maximum(normal_force, zero) * safe_dt
    rs = evaluate_rolling_spinning_resistance(
        rs_plan,
        normal_impulse,
        omega_b,
        witnesses.inward_normals,
        eff_radius,
    )
    per_contact_tau = (
        rs.rolling_impulse + rs.spinning_impulse[:, None] * witnesses.inward_normals
    )
    tau_impulse = jnp.sum(
        jnp.where(witnesses.valid[:, None], per_contact_tau, zero),
        axis=0,
    )
    tau_wrench = tau_impulse / safe_dt
    full_wrench = jnp.concatenate((jnp.zeros((3,), dtype=dtype), tau_wrench), axis=0)
    dv_rs = apply_c(full_wrench)

    w_sq = jnp.sum(omega_curr * omega_curr)
    w_dot_dw = jnp.sum(omega_curr * dv_rs[3:])
    overshoot = (w_sq > zero) & (w_sq + w_dot_dw < zero) & (w_dot_dw < zero)
    safe_den = jnp.where(overshoot, -w_dot_dw, one)
    alpha = jnp.where(overshoot, jnp.clip(w_sq / safe_den, zero, one), one)
    return alpha * tau_wrench, v_after_contact + alpha * dv_rs, rs.successful


def _resolve_cone_pass1(
    w1: ConfinementWitnessEvaluation,
    free_velocity_6: Array,
    apply_c: Callable[[Array], Array],
    c_matrix: Array,
    safe_dt: Array,
    *,
    is_coulomb: bool,
    friction_coefficient: float,
    rolling_coefficient: float,
    spinning_coefficient: float,
    activation_distance_m: float,
    velocity_tolerance: float,
    pgs_iterations: int,
    plan_id: str,
) -> tuple[Array, Array, Array, Array, ContactConeResult]:
    """Pass 1 velocity-level coupled Signorini or Coulomb confinement contact."""
    dtype = free_velocity_6.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if is_coulomb:
        jac, _ = _build_frame_jacobian(w1.witness_arms_world, w1.inward_normals)
    else:
        jac = _build_normal_jacobian(w1.witness_arms_world, w1.inward_normals)

    free_vel = contract(
        "gwi,i->gw",
        jac,
        free_velocity_6,
        use_blas=False,
        precision=_HIGHEST,
    )
    normal_bias = w1.gaps / safe_dt
    activation = jnp.asarray(activation_distance_m, dtype=dtype)
    v_n_free = free_vel[:, 0]

    any_trigger = jnp.any(
        w1.valid & ((w1.gaps <= activation) | (v_n_free + normal_bias <= zero))
    )
    max_arm = jnp.max(safe_norm(w1.witness_arms_world, axis=-1))
    speed_bound = (
        safe_norm(free_velocity_6[:3]) + safe_norm(free_velocity_6[3:]) * max_arm
    )
    step_reach = jnp.maximum(
        activation,
        jnp.asarray(4.0, dtype=dtype) * safe_dt * speed_bound,
    )
    raw_active = (
        w1.valid
        & any_trigger
        & ((w1.gaps <= step_reach) | (v_n_free + normal_bias <= zero))
    )
    active_blocks = _deduplicate_active_witnesses(
        w1.witness_arms_world,
        w1.inward_normals,
        v_n_free + normal_bias,
        raw_active,
    )

    w_tensor, w_2d = _assemble_delassus(jac, c_matrix)
    vel_tol = jnp.asarray(velocity_tolerance, dtype=dtype)
    cone_result = _solve_confinement_cone(
        w_tensor,
        w_2d,
        free_vel,
        normal_bias,
        active_blocks,
        is_coulomb=is_coulomb,
        friction_coefficient=friction_coefficient,
        velocity_tolerance=vel_tol,
        pgs_iterations=pgs_iterations,
        program_id=f"{plan_id}:pass1",
    )

    wrench_cone = contract(
        "gwi,gw->i",
        jac,
        cone_result.impulse,
        use_blas=False,
        precision=_HIGHEST,
    )
    v_after_cone = free_velocity_6 + apply_c(wrench_cone)
    tau_rs, v_after_rs, rs_ok = _apply_rolling_spinning_resistance(
        w1,
        cone_result.impulse[:, 0],
        v_after_cone,
        apply_c,
        safe_dt,
        rolling_coefficient=rolling_coefficient,
        spinning_coefficient=spinning_coefficient,
    )
    wrench_total = wrench_cone.at[3:].add(tau_rs)
    zero_6 = jnp.zeros((6,), dtype=dtype)
    v_post = switch_where(
        "applications.contact.confinement_pass1_velocity",
        any_trigger,
        v_after_rs,
        free_velocity_6,
    )
    impulse_pass1 = switch_where(
        "applications.contact.confinement_pass1_impulse",
        any_trigger,
        safe_dt * wrench_total,
        zero_6,
    )
    comp_res = jnp.where(
        any_trigger,
        jnp.max(cone_result.evidence.certificate.complementarity_work),
        zero,
    )
    pass1_ok = jnp.where(any_trigger, cone_result.successful & rs_ok, jnp.asarray(True))
    return v_post, impulse_pass1, comp_res, pass1_ok, cone_result


def _solve_equilibrated_barrier_system(
    j_n: Array,
    j_t: Array,
    active: Array,
    k_n: Array,
    f_n0: Array,
    eta_t: Array,
    v_app: Array,
    v_t_free: Array,
    c_matrix: Array,
    apply_c: Callable[[Array], Array],
    safe_dt: Array,
    friction_coefficient: float,
    plan_id: str,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve compliance-equilibrated implicit normal+friction barrier system."""
    dtype = c_matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    d_n = safe_dt * k_n
    k_normal = contract("gi,g,gj->ij", j_n, d_n, j_n, use_blas=False, precision=_HIGHEST)
    k_tang = contract(
        "gti,g,gtj->ij", j_t, eta_t, j_t, use_blas=False, precision=_HIGHEST
    )
    k_tot = k_normal + k_tang

    # Equilibrate by stopped-gradient diagonal compliance scale S = sqrt(diag(C))
    # so translation and rotation DOFs share O(1) scale across microscale regimes.
    diag_c = jnp.abs(jnp.diagonal(c_matrix))
    valid_c = jnp.isfinite(diag_c) & (diag_c > tiny)
    safe_diag_c = domain_guard(valid_c, diag_c, one)
    scale_s = jax.lax.stop_gradient(jnp.sqrt(safe_diag_c))
    inv_s = one / scale_s
    c_tilde = inv_s[:, None] * c_matrix * inv_s[None, :]
    k_tilde = scale_s[:, None] * k_tot * scale_s[None, :]
    sys_eq = jnp.eye(6, dtype=dtype) + contract(
        "ij,jk->ik", c_tilde, k_tilde, use_blas=False, precision=_HIGHEST
    )
    row_norm = safe_norm(sys_eq, axis=-1)
    row_scale = jax.lax.stop_gradient(jnp.maximum(row_norm, one))
    sys_scaled = sys_eq / row_scale[:, None]

    rhs_wrench = contract(
        "gi,g->i", j_n, f_n0 - d_n * v_app, use_blas=False, precision=_HIGHEST
    ) - contract("gti,g,gt->i", j_t, eta_t, v_t_free, use_blas=False, precision=_HIGHEST)
    rhs_dv_tilde = contract(
        "ij,j->i", c_tilde, scale_s * rhs_wrench, use_blas=False, precision=_HIGHEST
    )
    rhs_scaled = rhs_dv_tilde / row_scale
    lin_sys = LinearSystem(
        DenseLinearOperator(sys_scaled, operator_id=f"{plan_id}:barrier-lhs"),
        problem_id=f"{plan_id}:barrier-step",
    )
    solve_res = solve(
        lin_sys,
        rhs_scaled,
        policy=LinearSolvePolicy(
            DenseLU(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        ),
    )
    dv = scale_s * jnp.asarray(solve_res.value, dtype=dtype)

    v_n_delta = contract("gi,i->g", j_n, dv, use_blas=False, precision=_HIGHEST)
    f_n_eff = jnp.where(active, jnp.maximum(f_n0 - d_n * (v_n_delta + v_app), zero), zero)

    v_t_post = v_t_free + contract(
        "gti,i->gt", j_t, dv, use_blas=False, precision=_HIGHEST
    )
    f_t_raw = -eta_t[:, None] * v_t_post
    # Enforce the Coulomb cone ||f_t|| <= mu * f_n_eff using post-step clamped f_n_eff.
    mu_arr = jnp.asarray(friction_coefficient, dtype=dtype)
    coulomb_cap = mu_arr * f_n_eff
    ft_norm = safe_norm(f_t_raw, axis=-1)
    exceed = ft_norm > coulomb_cap
    safe_ft = domain_guard(exceed, ft_norm, one)
    f_t_eff = jnp.where(
        active[:, None],
        jnp.where(exceed[:, None], f_t_raw * (coulomb_cap / safe_ft)[:, None], f_t_raw),
        zero,
    )
    wrench_barrier = contract(
        "gi,g->i", j_n, f_n_eff, use_blas=False, precision=_HIGHEST
    ) + contract("gti,gt->i", j_t, f_t_eff, use_blas=False, precision=_HIGHEST)
    # Recompute velocity change directly from the clamped wrench for exact consistency.
    dv_consistent = apply_c(wrench_barrier)
    return f_n_eff, wrench_barrier, dv_consistent, jnp.all(solve_res.successful)


def _solve_barrier_active_set(
    j_n: Array,
    j_t: Array,
    active: Array,
    k_n: Array,
    f_n0: Array,
    v_app: Array,
    v_t_free: Array,
    v_t_reg: Array,
    c_matrix: Array,
    apply_c: Callable[[Array], Array],
    safe_dt: Array,
    friction_coefficient: float,
    plan_id: str,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Iteratively drop lifted-off contacts and update Coulomb secant damping."""
    dtype = c_matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    mu_arr = jnp.asarray(friction_coefficient, dtype=dtype)
    work = active
    f_n_est = f_n0
    f_n_eff = jnp.zeros_like(f_n0)
    wrench_barrier = jnp.zeros((6,), dtype=dtype)
    dv_consistent = jnp.zeros((6,), dtype=dtype)
    lin_ok = jnp.asarray(True, dtype=jnp.bool_)
    for _ in range(4):
        k_w = jnp.where(work, k_n, zero)
        f0_w = jnp.where(work, f_n0, zero)
        eta_w = jnp.where(work, mu_arr * f_n_est / v_t_reg, zero)
        f_n_eff, wrench_barrier, dv_consistent, step_ok = (
            _solve_equilibrated_barrier_system(
                j_n,
                j_t,
                work,
                k_w,
                f0_w,
                eta_w,
                v_app,
                v_t_free,
                c_matrix,
                apply_c,
                safe_dt,
                friction_coefficient,
                plan_id,
            )
        )
        lin_ok = lin_ok & step_ok
        work = work & (f_n_eff > zero)
        f_n_est = f_n_eff
    return f_n_eff, wrench_barrier, dv_consistent, lin_ok


def _resolve_smooth_barrier_pass1(
    witness_plan: ContinuousSupportConfinementWitnessPlan,
    w1: ConfinementWitnessEvaluation,
    free_velocity_6: Array,
    apply_c: Callable[[Array], Array],
    c_matrix: Array,
    safe_dt: Array,
    *,
    barrier_stiffness: float,
    barrier_activation_m: float,
    friction_coefficient: float,
    rolling_coefficient: float,
    spinning_coefficient: float,
    velocity_tolerance: float,
    plan_id: str,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pass 1 differentiable implicit smooth-barrier + regularized Coulomb step."""
    dtype = free_velocity_6.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    count = witness_plan.group_count

    kin_batch = witness_plan.to_contact_kinematics_batch(
        w1, free_velocity_6[:3], free_velocity_6[3:], safe_dt
    )
    materials = ContactMaterialPairTable.uniform(
        normal_stiffness=barrier_stiffness,
        static_friction=friction_coefficient,
        dynamic_friction=friction_coefficient,
    )
    pair_params = materials.lookup(
        kin_batch.left_material_ids, kin_batch.right_material_ids
    )
    route_state = ContactRouteState.empty(count, 2, plan_id, dtype=dtype)

    normal_law = BarrierNormalContactLaw(barrier_activation_m)
    tangential_law = RegularizedCoulombContactLaw(velocity_tolerance)
    normal_resp = normal_law.evaluate(kin_batch, pair_params, route_state)
    tang_resp = tangential_law.evaluate(kin_batch, pair_params, normal_resp, route_state)

    active = normal_resp.active
    any_active = jnp.any(active)
    jac, _ = _build_frame_jacobian(w1.witness_arms_world, kin_batch.normal)
    j_n = jac[:, 0, :]
    j_t = jac[:, 1:, :]

    eps_v = jnp.asarray(velocity_tolerance, dtype=dtype)
    v_n_free = kin_batch.normal_velocity
    v_app = jnp.asarray(-0.5, dtype=dtype) * (
        jnp.sqrt(v_n_free * v_n_free + eps_v * eps_v) - v_n_free
    )
    k_n = jnp.where(active, jnp.maximum(normal_resp.tangent_stiffness, zero), zero)
    f_n0 = jnp.where(active, normal_resp.traction, zero)
    v_t_free = kin_batch.tangential_velocity
    v_t_reg = jnp.sqrt(jnp.sum(v_t_free * v_t_free, axis=-1) + eps_v * eps_v)

    f_n_eff, wrench_barrier, dv_consistent, lin_ok = _solve_barrier_active_set(
        j_n,
        j_t,
        active,
        k_n,
        f_n0,
        v_app,
        v_t_free,
        v_t_reg,
        c_matrix,
        apply_c,
        safe_dt,
        friction_coefficient,
        plan_id,
    )
    v_after_barrier = free_velocity_6 + dv_consistent
    tau_rs, v_after_rs, rs_ok = _apply_rolling_spinning_resistance(
        w1,
        f_n_eff,
        v_after_barrier,
        apply_c,
        safe_dt,
        rolling_coefficient=rolling_coefficient,
        spinning_coefficient=spinning_coefficient,
    )
    wrench_total = wrench_barrier.at[3:].add(tau_rs)
    zero_6 = jnp.zeros((6,), dtype=dtype)
    v_post = switch_where(
        "applications.contact.confinement_smooth_barrier_velocity",
        any_active,
        v_after_rs,
        free_velocity_6,
    )
    impulse_pass1 = switch_where(
        "applications.contact.confinement_smooth_barrier_impulse",
        any_active,
        safe_dt * wrench_total,
        zero_6,
    )
    comp_res = jnp.where(
        any_active,
        jnp.max(
            jnp.where(
                active,
                jnp.abs(f_n_eff * jnp.maximum(w1.gaps, zero)),
                zero,
            )
        ),
        zero,
    )
    barrier_admissible = (
        jnp.all(normal_resp.admissible) & normal_resp.finite & tang_resp.finite
    )
    solve_ok = jnp.where(any_active, lin_ok & rs_ok, jnp.asarray(True))
    return v_post, impulse_pass1, comp_res, solve_ok, barrier_admissible


def _project_penetrated_step(
    witness_plan: ContinuousSupportConfinementWitnessPlan,
    ixc: Array,
    iqc: Array,
    arms_cat: Array,
    normals_cat: Array,
    gaps_cat: Array,
    valid_cat: Array,
    apply_c: Callable[[Array], Array],
    c_matrix: Array,
    safe_dt: Array,
    activation_arr: Array,
    pos_tol: Array,
    *,
    pgs_iterations: int,
    use_differentiable_pgs: bool,
    plan_id: str,
    body_geometry: CompiledGeometry | None,
) -> tuple[Array, Array, ConfinementWitnessEvaluation, Array, Array, Array, Array]:
    """Execute one Pass 2 coupled-compliance position projection update."""
    dtype = ixc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    max_pen = jnp.max(jnp.where(valid_cat, jnp.maximum(-gaps_cat, zero), zero))
    window = jnp.maximum(activation_arr, jnp.asarray(4.0, dtype=dtype) * max_pen)
    raw_active = valid_cat & (gaps_cat <= window)
    active = _deduplicate_active_witnesses(arms_cat, normals_cat, gaps_cat, raw_active)
    target_gaps = jnp.where(
        gaps_cat < zero,
        gaps_cat - jnp.asarray(2.0, dtype=dtype) * pos_tol,
        gaps_cat,
    )
    jac2 = _build_normal_jacobian(arms_cat, normals_cat)
    w2_tensor, w2_2d = _assemble_delassus(jac2, c_matrix)
    if use_differentiable_pgs:
        mu_proj = _pgs_warm_start(
            w2_tensor,
            target_gaps[:, None],
            active,
            jnp.zeros(gaps_cat.shape, dtype=dtype),
            is_coulomb=False,
            iterations=pgs_iterations,
        )
        post_gap = (
            contract(
                "mwnv,nv->mw",
                w2_tensor,
                mu_proj,
                use_blas=False,
                precision=_HIGHEST,
            )[:, 0]
            + target_gaps
        )
        proj_ok = jnp.all((~active) | (post_gap >= -pos_tol)) & jnp.all(
            jnp.isfinite(mu_proj)
        )
        step_comp = (
            jnp.max(jnp.where(active, jnp.abs(mu_proj[:, 0] * post_gap), zero)) / safe_dt
        )
        proj_impulse_local = mu_proj
    else:
        zero_free = jnp.zeros((gaps_cat.shape[0], 1), dtype=dtype)
        proj_res = _solve_confinement_cone(
            w2_tensor,
            w2_2d,
            zero_free,
            target_gaps,
            active,
            is_coulomb=False,
            friction_coefficient=0.0,
            velocity_tolerance=pos_tol,
            pgs_iterations=pgs_iterations,
            program_id=f"{plan_id}:pass2",
        )
        proj_impulse_local = proj_res.impulse
        proj_ok = proj_res.successful
        step_comp = jnp.max(proj_res.evidence.certificate.complementarity_work) / safe_dt

    imp_step = contract(
        "mwi,mw->i",
        jac2,
        proj_impulse_local,
        use_blas=False,
        precision=_HIGHEST,
    )
    delta_step = apply_c(imp_step)
    x_next = ixc + delta_step[:3]
    q_next = _quaternion_retract(iqc, delta_step[3:])
    w_next = witness_plan.evaluate(x_next, q_next, body_geometry=body_geometry)
    return x_next, q_next, w_next, delta_step, imp_step, proj_ok, step_comp


def _collect_pass2_candidates(
    witness_plan: ContinuousSupportConfinementWitnessPlan,
    w1: ConfinementWitnessEvaluation,
    p1_body: Array,
    xc: Array,
    qc: Array,
    wc: ConfinementWitnessEvaluation,
    margin_arr: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Concatenate live Pass 2 witnesses with transported Pass 1 witnesses."""
    rot_curr = quaternion_rotation_matrix(qc).astype(dtype)
    p1_curr = xc[None, :] + contract(
        "ij,gj->gi",
        rot_curr,
        p1_body,
        use_blas=False,
        precision=_HIGHEST,
    )
    cp1 = witness_plan.vessel.wall_closest_point(p1_curr)
    g1_curr = (-cp1.normal_coordinate).astype(dtype) - margin_arr
    n1_curr = (-cp1.oriented_normal).astype(dtype)
    v1_curr = (
        w1.valid
        & cp1.normal_coordinate_valid
        & jnp.isfinite(g1_curr)
        & jnp.all(jnp.isfinite(n1_curr), axis=-1)
    )
    arms_cat = jnp.concatenate((wc.witness_arms_world, p1_curr - xc[None, :]), axis=0)
    normals_cat = jnp.concatenate((wc.inward_normals, n1_curr), axis=0)
    gaps_cat = jnp.concatenate((wc.gaps, g1_curr), axis=0)
    valid_cat = jnp.concatenate((wc.valid, v1_curr), axis=0)
    return arms_cat, normals_cat, gaps_cat, valid_cat


def _run_pass2_position_projection(
    witness_plan: ContinuousSupportConfinementWitnessPlan,
    w1: ConfinementWitnessEvaluation,
    q0: Array,
    x_cand: Array,
    q_cand: Array,
    apply_c: Callable[[Array], Array],
    c_matrix: Array,
    safe_dt: Array,
    *,
    position_projection_passes: int,
    velocity_tolerance: float,
    pgs_iterations: int,
    use_differentiable_pgs: bool,
    plan_id: str,
    body_geometry: CompiledGeometry | None,
) -> tuple[
    Array,
    Array,
    ConfinementWitnessEvaluation,
    Array,
    Array,
    Array,
    Array,
]:
    """MIME-ANO-136 two-pass witness re-check and coupled compliance projection."""
    dtype = x_cand.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    rot0 = quaternion_rotation_matrix(q0).astype(dtype)
    p1_body = contract(
        "ji,gj->gi", rot0, w1.witness_arms_world, use_blas=False, precision=_HIGHEST
    )
    w_curr = witness_plan.evaluate(x_cand, q_cand, body_geometry=body_geometry)
    init_carry = (
        x_cand,
        q_cand,
        w_curr,
        jnp.zeros((6,), dtype=dtype),
        jnp.zeros((6,), dtype=dtype),
        jnp.asarray(False),
        zero,
    )
    if position_projection_passes == 0:
        return init_carry

    vel_tol = jnp.asarray(velocity_tolerance, dtype=dtype)
    pos_tol = jnp.maximum(
        jnp.minimum(vel_tol * safe_dt, vel_tol),
        jnp.asarray(1.0e-12, dtype=dtype),
    )
    margin_arr = jnp.asarray(witness_plan.margin_m, dtype=dtype)
    activation_arr = jnp.asarray(witness_plan.activation_distance_m, dtype=dtype)

    type _Pass2Carry = tuple[
        Array, Array, ConfinementWitnessEvaluation, Array, Array, Array, Array
    ]

    def pass2_body(_pass_index: int, carry: _Pass2Carry) -> _Pass2Carry:
        xc, qc, wc, d_tot, imp_tot, unc, cres = carry
        arms_cat, normals_cat, gaps_cat, valid_cat = _collect_pass2_candidates(
            witness_plan, w1, p1_body, xc, qc, wc, margin_arr, dtype
        )
        any_penetrated = jnp.any(valid_cat & (gaps_cat < zero))

        def project_branch(inner: _Pass2Carry) -> _Pass2Carry:
            ixc, iqc, _, id_tot, iimp_tot, iunc, icres = inner
            x_next, q_next, w_next, d_step, imp_step, proj_ok, step_comp = (
                _project_penetrated_step(
                    witness_plan,
                    ixc,
                    iqc,
                    arms_cat,
                    normals_cat,
                    gaps_cat,
                    valid_cat,
                    apply_c,
                    c_matrix,
                    safe_dt,
                    activation_arr,
                    pos_tol,
                    pgs_iterations=pgs_iterations,
                    use_differentiable_pgs=use_differentiable_pgs,
                    plan_id=plan_id,
                    body_geometry=body_geometry,
                )
            )
            return (
                x_next,
                q_next,
                w_next,
                id_tot + d_step,
                iimp_tot + imp_step,
                iunc | (~proj_ok),
                jnp.maximum(icres, step_comp),
            )

        return jax.lax.cond(any_penetrated, project_branch, lambda inner: inner, carry)

    return jax.lax.fori_loop(0, position_projection_passes, pass2_body, init_carry)


@final
class ImplicitConfinementStepResult(StrictModule):
    """Result and admissibility evidence for one implicit confinement contact step."""

    kinematics: RigidBodyKinematics
    contact_impulse_6: Array
    first_pass_witnesses: ConfinementWitnessEvaluation
    second_pass_witnesses: ConfinementWitnessEvaluation
    touching: Array
    unconverged: Array
    held_by_samples: Array
    support_short: Array
    min_gap_m: Array
    complementarity_residual: Array
    cone_result: ContactConeResult | None
    admissibility: AdmissibilityHeader


@final
class ImplicitConfinementContactPlan(StrictModule, NonTrainableState):
    """Implicit-compliance vessel confinement contact plan with two-pass projection."""

    __strict_contract__ = True

    witness_plan: ContinuousSupportConfinementWitnessPlan
    law: ConfinementContactLaw = eqx.field(static=True)
    friction_coefficient: float = eqx.field(static=True)
    rolling_coefficient: float = eqx.field(static=True)
    spinning_coefficient: float = eqx.field(static=True)
    barrier_stiffness: float = eqx.field(static=True)
    barrier_activation_m: float = eqx.field(static=True)
    position_projection_passes: int = eqx.field(static=True)
    velocity_tolerance: float = eqx.field(static=True)
    pgs_iterations: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        witness_plan: ContinuousSupportConfinementWitnessPlan,
        law: ConfinementContactLaw = "inelastic-cone",
        friction_coefficient: float = 0.0,
        rolling_coefficient: float = 0.0,
        spinning_coefficient: float = 0.0,
        barrier_stiffness: float = 1.0,
        barrier_activation_m: float = 1.0e-4,
        position_projection_passes: int = 2,
        velocity_tolerance: float = 1.0e-8,
        pgs_iterations: int = 40,
        plan_id: str | None = None,
    ) -> None:
        law_ = parse(law, ConfinementContactLaw, "law")
        friction_ = _validate_real_scalar(friction_coefficient, "friction_coefficient")
        rolling_ = _validate_real_scalar(rolling_coefficient, "rolling_coefficient")
        spinning_ = _validate_real_scalar(spinning_coefficient, "spinning_coefficient")
        stiffness_ = _validate_real_scalar(barrier_stiffness, "barrier_stiffness")
        barrier_act_ = _validate_real_scalar(barrier_activation_m, "barrier_activation_m")
        proj_passes_ = _validate_int_scalar(
            position_projection_passes, "position_projection_passes", minimum=0
        )
        vel_tol_ = _validate_real_scalar(
            velocity_tolerance, "velocity_tolerance", strictly_positive=True
        )
        pgs_iters_ = _validate_int_scalar(pgs_iterations, "pgs_iterations", minimum=1)

        match law_:
            case "inelastic-cone":
                if friction_ != 0.0:
                    raise ValueError(
                        "'inelastic-cone' law requires friction_coefficient == 0.0."
                    )
            case "coulomb-cone":
                if friction_ < 0.0:
                    raise ValueError(
                        "'coulomb-cone' law requires friction_coefficient >= 0.0."
                    )
            case "smooth-barrier":
                if stiffness_ <= 0.0 or barrier_act_ <= 0.0:
                    raise ValueError(
                        "'smooth-barrier' law requires barrier_stiffness > 0 and "
                        "barrier_activation_m > 0."
                    )
            case _ as unreachable:
                assert_never(unreachable)

        generated = canonical_fingerprint(
            {
                "kind": "implicit-confinement-contact-plan",
                "witness_plan": witness_plan.plan_id,
                "law": law_,
                "friction_coefficient": friction_,
                "rolling_coefficient": rolling_,
                "spinning_coefficient": spinning_,
                "barrier_stiffness": stiffness_,
                "barrier_activation_m": barrier_act_,
                "position_projection_passes": proj_passes_,
                "velocity_tolerance": vel_tol_,
                "pgs_iterations": pgs_iters_,
            }
        )
        self.witness_plan = witness_plan
        self.law = law_
        self.friction_coefficient = friction_
        self.rolling_coefficient = rolling_
        self.spinning_coefficient = spinning_
        self.barrier_stiffness = stiffness_
        self.barrier_activation_m = barrier_act_
        self.position_projection_passes = proj_passes_
        self.velocity_tolerance = vel_tol_
        self.pgs_iterations = pgs_iters_
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def _dispatch_pass1(
        self,
        w1: ConfinementWitnessEvaluation,
        v_free: Array,
        apply_c: Callable[[Array], Array],
        c_matrix: Array,
        safe_dt: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, ContactConeResult | None]:
        """Dispatch Pass 1 contact resolution according to the selected law."""
        match self.law:
            case "inelastic-cone":
                v_pass1, imp_pass1, comp1, pass1_ok, cone_result = _resolve_cone_pass1(
                    w1,
                    v_free,
                    apply_c,
                    c_matrix,
                    safe_dt,
                    is_coulomb=False,
                    friction_coefficient=0.0,
                    rolling_coefficient=self.rolling_coefficient,
                    spinning_coefficient=self.spinning_coefficient,
                    activation_distance_m=self.witness_plan.activation_distance_m,
                    velocity_tolerance=self.velocity_tolerance,
                    pgs_iterations=self.pgs_iterations,
                    plan_id=self.plan_id,
                )
                return (
                    v_pass1,
                    imp_pass1,
                    comp1,
                    pass1_ok,
                    jnp.asarray(True),
                    cone_result,
                )
            case "coulomb-cone":
                v_pass1, imp_pass1, comp1, pass1_ok, cone_result = _resolve_cone_pass1(
                    w1,
                    v_free,
                    apply_c,
                    c_matrix,
                    safe_dt,
                    is_coulomb=True,
                    friction_coefficient=self.friction_coefficient,
                    rolling_coefficient=self.rolling_coefficient,
                    spinning_coefficient=self.spinning_coefficient,
                    activation_distance_m=self.witness_plan.activation_distance_m,
                    velocity_tolerance=self.velocity_tolerance,
                    pgs_iterations=self.pgs_iterations,
                    plan_id=self.plan_id,
                )
                return (
                    v_pass1,
                    imp_pass1,
                    comp1,
                    pass1_ok,
                    jnp.asarray(True),
                    cone_result,
                )
            case "smooth-barrier":
                (
                    v_pass1,
                    imp_pass1,
                    comp1,
                    pass1_ok,
                    barrier_admissible,
                ) = _resolve_smooth_barrier_pass1(
                    self.witness_plan,
                    w1,
                    v_free,
                    apply_c,
                    c_matrix,
                    safe_dt,
                    barrier_stiffness=self.barrier_stiffness,
                    barrier_activation_m=self.barrier_activation_m,
                    friction_coefficient=self.friction_coefficient,
                    rolling_coefficient=self.rolling_coefficient,
                    spinning_coefficient=self.spinning_coefficient,
                    velocity_tolerance=self.velocity_tolerance,
                    plan_id=self.plan_id,
                )
                return v_pass1, imp_pass1, comp1, pass1_ok, barrier_admissible, None
            case _ as unreachable:
                assert_never(unreachable)

    def _build_step_admissibility(
        self,
        *,
        final_kinematics: RigidBodyKinematics,
        contact_impulse_6: Array,
        w1: ConfinementWitnessEvaluation,
        w2: ConfinementWitnessEvaluation,
        inputs_finite: Array,
        dt: Array,
        safe_dt: Array,
        dt_positive: Array,
        unconverged: Array,
        barrier_admissible: Array,
        comp_residual: Array,
        dtype: jnp.dtype,
    ) -> AdmissibilityHeader:
        """Assemble admissibility header for the resolved confinement step."""
        min_gap = w2.min_gap_m
        outputs_finite = (
            tree_allfinite(final_kinematics)
            & jnp.all(jnp.isfinite(contact_impulse_6))
            & jnp.isfinite(min_gap)
            & jnp.isfinite(comp_residual)
        )
        all_finite = inputs_finite & outputs_finite
        witnesses_valid = jnp.all(w1.valid) & jnp.all(w2.valid)
        vel_tol = jnp.asarray(self.velocity_tolerance, dtype=dtype)
        gap_tol = jnp.maximum(
            jnp.minimum(vel_tol * safe_dt, vel_tol),
            jnp.asarray(64.0, dtype=dtype)
            * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype),
        )
        no_penetration = min_gap >= -gap_tol

        reasons = (
            reason_bits_where(all_finite, AdmissibilityReason.NONFINITE)
            | reason_bits_where(
                dt_positive, ImplicitConfinementReason.NONPOSITIVE_STEP_SIZE
            )
            | reason_bits_where(no_penetration, ImplicitConfinementReason.PENETRATION)
            | reason_bits_where(~unconverged, ImplicitConfinementReason.UNCONVERGED)
            | reason_bits_where(
                witnesses_valid, ImplicitConfinementReason.INVALID_WITNESS
            )
            | reason_bits_where(
                barrier_admissible, ImplicitConfinementReason.BARRIER_INADMISSIBLE
            )
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        neg_one = jnp.asarray(-1.0, dtype=dtype)
        step_ok = (
            all_finite
            & dt_positive
            & no_penetration
            & (~unconverged)
            & witnesses_valid
            & barrier_admissible
        )
        margin = jnp.where(
            all_finite,
            jnp.where(
                step_ok,
                jnp.maximum(min_gap, zero),
                jnp.where(
                    no_penetration,
                    jnp.where(dt_positive, neg_one, jnp.minimum(dt, neg_one)),
                    min_gap,
                ),
            ),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )
        evidence_id = canonical_fingerprint(
            {
                "kind": "implicit-confinement-step-admissibility",
                "plan_id": self.plan_id,
                "law": self.law,
            }
        )
        return AdmissibilityHeader(margin, reasons, self.plan_id, evidence_id)

    @checked
    def resolve_step(
        self,
        start_kinematics: RigidBodyKinematics,
        free_velocity_6: ArrayLike,
        compliance_6x6_or_op: ArrayLike | AbstractLinearOperator,
        step_size: ArrayLike,
        /,
        *,
        body_geometry: CompiledGeometry | None = None,
    ) -> ImplicitConfinementStepResult:
        """Resolve one coupled implicit-compliance vessel confinement step."""
        x0, q0, dtype, batched, kin_finite = _unpack_single_body_kinematics(
            start_kinematics
        )
        v_free = _normalize_free_velocity(free_velocity_6, dtype)
        dt, safe_dt, dt_positive = _normalize_step_size(step_size, dtype)
        apply_c, c_matrix, c_finite = _prepare_compliance(compliance_6x6_or_op, dtype)
        inputs_finite = kin_finite & jnp.all(jnp.isfinite(v_free)) & c_finite

        w1 = self.witness_plan.evaluate(x0, q0, body_geometry=body_geometry)
        (
            v_pass1,
            imp_pass1,
            comp1,
            pass1_ok,
            barrier_admissible,
            cone_result,
        ) = self._dispatch_pass1(w1, v_free, apply_c, c_matrix, safe_dt)

        # Guard candidate pose when Pass 1 fails so Pass 2 never starts outside the lumen.
        v_pass1_safe = jnp.where(pass1_ok, v_pass1, jnp.zeros_like(v_pass1))
        x_cand = jnp.where(pass1_ok, x0 + safe_dt * v_pass1_safe[:3], x0)
        q_cand = jnp.where(
            pass1_ok, _quaternion_retract(q0, safe_dt * v_pass1_safe[3:]), q0
        )

        (
            x_final,
            q_final,
            w2,
            total_delta_pose,
            total_proj_impulse,
            pass2_unconverged,
            comp2,
        ) = _run_pass2_position_projection(
            self.witness_plan,
            w1,
            q0,
            x_cand,
            q_cand,
            apply_c,
            c_matrix,
            safe_dt,
            position_projection_passes=self.position_projection_passes,
            velocity_tolerance=self.velocity_tolerance,
            pgs_iterations=self.pgs_iterations,
            use_differentiable_pgs=(self.law == "smooth-barrier"),
            plan_id=self.plan_id,
            body_geometry=body_geometry,
        )

        projected_any = jnp.any(total_delta_pose != jnp.asarray(0.0, dtype=dtype))
        v_final = switch_where(
            "applications.contact.confinement_pass2_velocity",
            projected_any,
            v_pass1 + total_delta_pose / safe_dt,
            v_pass1,
        )
        contact_impulse_6 = switch_where(
            "applications.contact.confinement_total_impulse",
            projected_any,
            imp_pass1 + total_proj_impulse,
            imp_pass1,
        )
        final_kinematics = _pack_single_body_kinematics(
            x_final, v_final[:3], q_final, v_final[3:], batched
        )
        unconverged = (~pass1_ok) | pass2_unconverged
        comp_residual = jnp.maximum(comp1, comp2)
        admissibility = self._build_step_admissibility(
            final_kinematics=final_kinematics,
            contact_impulse_6=contact_impulse_6,
            w1=w1,
            w2=w2,
            inputs_finite=inputs_finite,
            dt=dt,
            safe_dt=safe_dt,
            dt_positive=dt_positive,
            unconverged=unconverged,
            barrier_admissible=barrier_admissible,
            comp_residual=comp_residual,
            dtype=dtype,
        )
        return ImplicitConfinementStepResult(
            kinematics=final_kinematics,
            contact_impulse_6=contact_impulse_6,
            first_pass_witnesses=w1,
            second_pass_witnesses=w2,
            touching=w1.touching | w2.touching,
            unconverged=unconverged,
            held_by_samples=w1.held_by_samples | w2.held_by_samples,
            support_short=w1.support_short | w2.support_short,
            min_gap_m=w2.min_gap_m,
            complementarity_residual=comp_residual,
            cone_result=cone_result,
            admissibility=admissibility,
        )


__all__ = [
    "ConfinementContactLaw",
    "ImplicitConfinementContactPlan",
    "ImplicitConfinementReason",
    "ImplicitConfinementStepResult",
]
