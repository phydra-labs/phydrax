#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Stiff implicit-resistance and exact overdamped SE(3) rigid-body dynamics.

Implements two unified 3D COM-centered rigid-body hydrodynamic time-stepping
regimes with ``phydrax.linalg`` direct factorizations:

1. ``"inertial-implicit"``: Velocity-delta (``Delta V``) formulation
   ``(M / dt + R + G_mid) dV = W_ext + W_bg - [0; omega x (I_w omega)] - R V``
   that eliminates catastrophic cancellation in float32 (MIME-ANO-113) and
   includes the linearly implicit midpoint gyroscopic Jacobian
   ``G_mid = 0.5 * (-[I_w omega]_x + [omega]_x I_w)`` to prevent monotonic
   rotational energy blowup on asymmetric bodies (MIME-ANO-129).
2. ``"overdamped"``: Exact ``M -> 0`` Stokes mobility limit
   ``R V' = W_ext + W_bg`` solved via ``DenseCholesky`` with explicit SPD
   certification, optional 6-DOF fluctuation-dissipation Brownian noise, and
   optional Random Finite Difference (RFD) thermal drift
   ``k_B T div(R^{-1})`` for configuration-dependent resistance tensors.

Both regimes expose :meth:`RigidImplicitResistanceStepPlan.effective_compliance_operator`,
returning an unbatched ``AbstractLinearOperator`` mapping generalized wrench
covectors ``DualSpace(ArraySpace((6N,)))`` to generalized twists
``ArraySpace((6N,))`` for direct Delassus coupling with contact cone programs.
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
    DOMAIN_REASON_SHIFT,
    guard_derivative_validity,
    reason_bits_where,
    safe_norm,
)
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ..._validation import canonical_identifier
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseCholesky,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    DualSpace,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    OperatorCapabilities,
    OperatorProperties,
    prepare,
    PreparedLinearSolve,
    RHSLayout,
    solve,
    solve_transpose,
    StructuredDirect,
    TriangularLinearOperator,
)
from ...typing import checked, Identifier, parse, PRNGKey
from ._rigid_body import (
    _normalize_quaternion,
    _quaternion_retract,
    PreparedRigidBodySet,
    RigidBodyKinematics,
    RigidBodyLoad,
)


type RigidHydrodynamicRegime = Literal["inertial-implicit", "overdamped"]


class RigidImplicitReason(IntFlag):
    """Domain-specific admissibility reason bits for implicit rigid resistance."""

    NONE = 0
    NONPOSITIVE_STEP_SIZE = 1 << (DOMAIN_REASON_SHIFT + 0)
    LINEAR_SOLVE_FAILED = 1 << (DOMAIN_REASON_SHIFT + 1)
    RESISTANCE_NOT_SPD = 1 << (DOMAIN_REASON_SHIFT + 2)
    RFD_SOLVE_FAILED = 1 << (DOMAIN_REASON_SHIFT + 3)


_SPD_ASSERTED_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
)


def _skew_matrix(vector: Array, /) -> Array:
    """Return 3x3 cross-product matrix ``[v]_x`` for trailing axis length 3."""
    x = vector[..., 0]
    y = vector[..., 1]
    z = vector[..., 2]
    zero = jnp.zeros_like(x)
    return jnp.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero),
        axis=-1,
    ).reshape(vector.shape[:-1] + (3, 3))


def _quaternion_rotation_matrix(quaternion: Array, /) -> Array:
    """Convert scalar-first unit quaternions to proper 3x3 rotation matrices."""
    q = _normalize_quaternion(quaternion)
    dtype = q.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    w, x, y, z = (q[..., index] for index in range(4))
    return jnp.stack(
        (
            one - two * (y * y + z * z),
            two * (x * y - z * w),
            two * (x * z + y * w),
            two * (x * y + z * w),
            one - two * (x * x + z * z),
            two * (y * z - x * w),
            two * (x * z - y * w),
            two * (y * z + x * w),
            one - two * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _mobile_mask(bodies: PreparedRigidBodySet, /) -> Array:
    return bodies.particles.active_mask & ~bodies.fixed_mask


def _retract_pose(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    twist: Array,
    step_size: Array,
    /,
) -> RigidBodyKinematics:
    """Retract SE(3) pose with twist ``(v, omega)`` while keeping fixed bodies frozen."""
    mobile = _mobile_mask(bodies)[:, None]
    zero = jnp.zeros((), dtype=twist.dtype)
    linear_vel = jnp.where(mobile, twist[:, :3], zero)
    angular_vel = jnp.where(mobile, twist[:, 3:], zero)
    next_position = jnp.where(
        mobile,
        kinematics.position + step_size * linear_vel,
        kinematics.position,
    )
    next_orientation = jnp.where(
        mobile,
        _quaternion_retract(kinematics.orientation, step_size * angular_vel),
        kinematics.orientation,
    )
    return RigidBodyKinematics(
        next_position,
        linear_vel,
        next_orientation,
        angular_vel,
    )


def _validate_real_numeric_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if (
        array.dtype == jnp.bool_
        or jnp.issubdtype(array.dtype, jnp.complexfloating)
        or not jnp.issubdtype(array.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be a real numeric array.")
    return array


def _validate_kinematics(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    /,
) -> tuple[jnp.dtype, Array]:
    """Validate 3D rigid-body kinematics shapes/dtypes and return ``(dtype, finite)``."""
    count = bodies.capacity
    if kinematics.position.shape != (count, 3) or kinematics.velocity.shape != (count, 3):
        raise ValueError(
            f"kinematics position and velocity must have shape {(count, 3)}."
        )
    if kinematics.orientation.shape != (count, 4):
        raise ValueError(f"kinematics orientation must have shape {(count, 4)}.")
    if kinematics.angular_velocity.shape != (count, 3):
        raise ValueError(f"kinematics angular_velocity must have shape {(count, 3)}.")
    leaves = (
        kinematics.position,
        kinematics.velocity,
        kinematics.orientation,
        kinematics.angular_velocity,
    )
    dtype = leaves[0].dtype
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError("kinematics arrays must have a real floating-point dtype.")
    if any(leaf.dtype != dtype for leaf in leaves[1:]):
        raise TypeError("All kinematics leaves must share one floating-point dtype.")
    quat_norm_sq = jnp.sum(
        kinematics.orientation * kinematics.orientation,
        axis=-1,
    )
    quat_nonzero = jnp.all(quat_norm_sq > jnp.asarray(0.0, dtype=dtype))
    return dtype, tree_allfinite(kinematics) & quat_nonzero


def _normalize_step_size(
    step_size: ArrayLike,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    """Validate scalar positive step size; raise on concrete invalid values."""
    raw = _validate_real_numeric_array(step_size, "step_size")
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


def _normalize_resistance(
    resistance: ArrayLike,
    body_count: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, bool]:
    """Normalize resistance matrix to ``(N, 6, 6)`` block or ``(6N, 6N)`` coupled."""
    raw = _validate_real_numeric_array(resistance, "resistance").astype(dtype)
    total_dofs = 6 * body_count
    if raw.ndim == 2 and raw.shape == (total_dofs, total_dofs):
        return raw, False
    if raw.ndim == 3 and raw.shape == (body_count, 6, 6):
        return raw, True
    raise ValueError(
        f"resistance must have shape {(body_count, 6, 6)} or "
        f"{(total_dofs, total_dofs)}; got {raw.shape}."
    )


def _normalize_external_load(
    bodies: PreparedRigidBodySet,
    external_load: RigidBodyLoad | None,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Convert optional external COM load into an ``(N, 6)`` wrench array."""
    count = bodies.capacity
    if external_load is None:
        return jnp.zeros((count, 6), dtype=dtype)
    force = _validate_real_numeric_array(external_load.force, "external_load.force")
    torque = _validate_real_numeric_array(external_load.torque, "external_load.torque")
    if force.shape != (count, 3) or torque.shape != (count, 3):
        raise ValueError(f"external_load force and torque must have shape {(count, 3)}.")
    return jnp.concatenate((force.astype(dtype), torque.astype(dtype)), axis=-1)


def _normalize_background_wrench(
    body_count: int,
    background_wrench: ArrayLike | None,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Convert optional background hydrodynamic wrench to shape ``(N, 6)``."""
    if background_wrench is None:
        return jnp.zeros((body_count, 6), dtype=dtype)
    raw = _validate_real_numeric_array(background_wrench, "background_wrench").astype(
        dtype
    )
    if raw.shape == (6,):
        return jnp.broadcast_to(raw[None, :], (body_count, 6))
    if raw.shape == (body_count, 6):
        return raw
    raise ValueError(
        f"background_wrench must have shape {(body_count, 6)} or (6,); got {raw.shape}."
    )


def _world_inertia(
    bodies: PreparedRigidBodySet,
    orientation: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Compute world COM inertia ``I_w = R_q I_body R_q^T`` at HIGHEST precision."""
    rotation = _quaternion_rotation_matrix(orientation)
    inertia_body = bodies.mass_properties.inertia_com.astype(dtype)
    world = contract(
        "bij,bjk,blk->bil",
        rotation,
        inertia_body,
        rotation,
        use_blas=False,
        precision=jax.lax.Precision.HIGHEST,
    )
    half = jnp.asarray(0.5, dtype=dtype)
    return half * (world + jnp.swapaxes(world, -1, -2))


def _inertial_and_gyroscopic_terms(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    safe_dt: Array,
    *,
    use_midpoint_gyroscopic: bool,
    dtype: jnp.dtype,
) -> tuple[Array, Array]:
    """Assemble per-body 6x6 inertial+gyro blocks ``(N, 6, 6)`` and gyro wrench."""
    count = bodies.capacity
    mobile = _mobile_mask(bodies)
    zero = jnp.zeros((), dtype=dtype)
    omega = jnp.where(mobile[:, None], kinematics.angular_velocity, zero)
    world_inertia = _world_inertia(bodies, kinematics.orientation, dtype)
    angular_momentum = contract(
        "bij,bj->bi",
        world_inertia,
        omega,
        use_blas=False,
        precision=jax.lax.Precision.HIGHEST,
    )
    gyro_torque = -jnp.cross(omega, angular_momentum)
    gyro_wrench = jnp.concatenate(
        (jnp.zeros((count, 3), dtype=dtype), gyro_torque),
        axis=-1,
    )

    masses = bodies.mass_properties.masses.astype(dtype)
    inv_dt = jnp.asarray(1.0, dtype=dtype) / safe_dt
    eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
    trans_block = (masses * inv_dt)[:, None, None] * eye3
    rot_block = world_inertia * inv_dt
    if use_midpoint_gyroscopic:
        omega_skew_inertia = contract(
            "bij,bjk->bik",
            _skew_matrix(omega),
            world_inertia,
            use_blas=False,
            precision=jax.lax.Precision.HIGHEST,
        )
        g_mid = jnp.asarray(0.5, dtype=dtype) * (
            -_skew_matrix(angular_momentum) + omega_skew_inertia
        )
        rot_block = rot_block + g_mid

    zero3 = jnp.zeros((count, 3, 3), dtype=dtype)
    top = jnp.concatenate((trans_block, zero3), axis=-1)
    bottom = jnp.concatenate((zero3, rot_block), axis=-1)
    blocks = jnp.concatenate((top, bottom), axis=-2)
    return blocks, gyro_wrench


def _apply_matrix(matrix: Array, twist: Array, block_diagonal: bool, /) -> Array:
    """Apply ``(N, 6, 6)`` or ``(6N, 6N)`` matrix to ``(N, 6)`` twist (HIGHEST)."""
    if block_diagonal:
        return contract(
            "bij,bj->bi",
            matrix,
            twist,
            use_blas=False,
            precision=jax.lax.Precision.HIGHEST,
        )
    count = twist.shape[0]
    flat = twist.reshape((6 * count,))
    out = contract(
        "ij,j->i",
        matrix,
        flat,
        use_blas=False,
        precision=jax.lax.Precision.HIGHEST,
    )
    return out.reshape((count, 6))


def _mask_operator_matrix(
    bodies: PreparedRigidBodySet,
    raw_matrix: Array,
    block_diagonal: bool,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Replace immobile body rows/columns with identity so solves stay nonsingular."""
    mobile = _mobile_mask(bodies)
    if block_diagonal:
        eye6 = jnp.eye(6, dtype=dtype)[None, :, :]
        return jnp.where(mobile[:, None, None], raw_matrix, eye6)
    mobile_dof = jnp.repeat(mobile, 6)
    pair_mask = mobile_dof[:, None] & mobile_dof[None, :]
    eye_full = jnp.eye(6 * bodies.capacity, dtype=dtype)
    return jnp.where(pair_mask, raw_matrix, eye_full)


def _assemble_effective_matrix(
    bodies: PreparedRigidBodySet,
    resistance: Array,
    body_blocks: Array | None,
    block_diagonal: bool,
    regime: RigidHydrodynamicRegime,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Assemble masked effective linear operator ``A_eff`` for the active regime."""
    match regime:
        case "inertial-implicit":
            if body_blocks is None:
                raise ValueError(
                    "Inertial-implicit assembly requires per-body inertial blocks."
                )
            if block_diagonal:
                raw = body_blocks + resistance
            else:
                count = bodies.capacity
                eye_body = jnp.eye(count, dtype=dtype)
                block_diag = contract(
                    "ab,aij->aibj",
                    eye_body,
                    body_blocks,
                    use_blas=False,
                    precision=jax.lax.Precision.HIGHEST,
                ).reshape((6 * count, 6 * count))
                raw = block_diag + resistance
        case "overdamped":
            raw = resistance
        case _:
            assert_never(regime)
    return _mask_operator_matrix(bodies, raw, block_diagonal, dtype)


def _equilibrate_matrix(matrix: Array, /) -> tuple[Array, Array]:
    """Congruent diagonal equilibration ``D^{-1} A D^{-1}`` with stopped scale ``D``."""
    dtype = matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    diag_abs = jnp.abs(jnp.diagonal(matrix, axis1=-2, axis2=-1))
    valid_diag = jnp.isfinite(diag_abs) & (diag_abs > zero)
    safe_diag = jnp.where(valid_diag, diag_abs, one)
    scale = jax.lax.stop_gradient(jnp.sqrt(safe_diag))
    inv_scale = one / scale
    equilibrated = inv_scale[..., :, None] * matrix * inv_scale[..., None, :]
    return equilibrated, inv_scale


def _check_symmetry(matrix: Array, symmetry_tolerance: float, /) -> Array:
    """Check relative symmetry of an equilibrated matrix or batch of matrices."""
    dtype = matrix.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    defect = jnp.max(
        jnp.abs(matrix - jnp.swapaxes(matrix, -1, -2)),
        axis=(-2, -1),
    )
    scale = jnp.maximum(jnp.max(jnp.abs(matrix), axis=(-2, -1)), one)
    strict_tol = jnp.asarray(64.0, dtype=dtype) * jnp.asarray(
        jnp.finfo(dtype).eps, dtype=dtype
    )
    rel_tol = jnp.maximum(strict_tol, jnp.asarray(symmetry_tolerance, dtype=dtype))
    tolerance = rel_tol * scale
    return jnp.all(jnp.isfinite(defect)) & jnp.all(defect <= tolerance)


def _prepare_lu_single(
    equilibrated: Array, operator_id: str, /
) -> tuple[PreparedLinearSolve, Array]:
    """Prepare one unbatched ``DenseLU`` solve on 2D ``equilibrated``."""
    dtype = equilibrated.dtype
    operator = DenseLinearOperator(equilibrated, operator_id=operator_id)
    policy = LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )
    prepared = prepare(LinearSystem(operator, problem_id=operator_id), policy)
    factor = jnp.asarray(prepared.state.factor, dtype=dtype)
    lu_singular = jnp.asarray(prepared.state.singular, dtype=jnp.bool_)
    factor_ok = jnp.all(jnp.isfinite(factor)) & ~jnp.any(lu_singular)
    return prepared, factor_ok


def _prepare_single_equilibrated_solve(
    equilibrated: Array,
    *,
    use_cholesky: bool,
    symmetry_tolerance: float = 0.0,
    need_linear_solve: bool = True,
    operator_id: str,
) -> tuple[PreparedLinearSolve, Array, Array | None]:
    """Prepare one unbatched ``DenseLU`` or ``DenseCholesky`` solve on 2D ``A``."""
    dtype = equilibrated.dtype
    if use_cholesky:
        sym_ok = _check_symmetry(equilibrated, symmetry_tolerance)
        half = jnp.asarray(0.5, dtype=dtype)
        chol_matrix = (
            half * (equilibrated + jnp.swapaxes(equilibrated, -1, -2))
            if symmetry_tolerance > 0.0
            else equilibrated
        )
        operator = DenseLinearOperator(
            chol_matrix,
            properties=_SPD_ASSERTED_PROPERTIES,
            operator_id=f"{operator_id}:chol",
        )
        policy = LinearSolvePolicy(
            DenseCholesky(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        )
        prepared_chol = prepare(
            LinearSystem(operator, problem_id=f"{operator_id}:chol"), policy
        )
        factor = jnp.asarray(prepared_chol.state.factor, dtype=dtype)
        diag = jnp.diagonal(factor, axis1=-2, axis2=-1)
        cholesky_valid = jnp.all(jnp.isfinite(factor)) & jnp.all(
            diag > jnp.asarray(0.0, dtype=dtype)
        )
        spd_ok = sym_ok & cholesky_valid
        if not need_linear_solve or symmetry_tolerance == 0.0:
            return prepared_chol, spd_ok, factor
        # Route matrices with nonzero symmetry_tolerance through DenseLU so the
        # upper triangle is never silently dropped while preserving SPD checks
        # and symmetric Cholesky factor L for Brownian FDT noise.
        prepared_lu, lu_ok = _prepare_lu_single(equilibrated, operator_id)
        return prepared_lu, spd_ok & lu_ok, factor

    prepared_lu, factor_ok = _prepare_lu_single(equilibrated, operator_id)
    return prepared_lu, factor_ok, None


def _prepare_equilibrated_solve(
    equilibrated: Array,
    *,
    block_diagonal: bool,
    use_cholesky: bool,
    symmetry_tolerance: float = 0.0,
    need_linear_solve: bool = True,
    operator_id: str,
) -> tuple[PreparedLinearSolve, Array, Array | None]:
    """Prepare ``DenseLU`` or ``DenseCholesky`` on ``(6N, 6N)`` or ``(N, 6, 6)``."""
    if not block_diagonal:
        return _prepare_single_equilibrated_solve(
            equilibrated,
            use_cholesky=use_cholesky,
            symmetry_tolerance=symmetry_tolerance,
            need_linear_solve=need_linear_solve,
            operator_id=operator_id,
        )
    if use_cholesky:

        def prepare_chol_block(
            block: Array,
        ) -> tuple[PreparedLinearSolve, Array, Array]:
            prep, ok, fac = _prepare_single_equilibrated_solve(
                block,
                use_cholesky=True,
                symmetry_tolerance=symmetry_tolerance,
                need_linear_solve=need_linear_solve,
                operator_id=operator_id,
            )
            if fac is None:
                raise RuntimeError("DenseCholesky did not return a lower factor.")
            return prep, ok, fac

        prepared, ok_blocks, factors = jax.vmap(prepare_chol_block)(equilibrated)
        return prepared, jnp.all(ok_blocks), factors

    def prepare_lu_block(block: Array) -> tuple[PreparedLinearSolve, Array]:
        prep, ok, _ = _prepare_single_equilibrated_solve(
            block,
            use_cholesky=False,
            operator_id=operator_id,
        )
        return prep, ok

    prepared, ok_blocks = jax.vmap(prepare_lu_block)(equilibrated)
    return prepared, jnp.all(ok_blocks), None


def _solve_equilibrated(
    prepared: PreparedLinearSolve,
    inv_scale: Array,
    rhs: Array,
    block_diagonal: bool,
    /,
) -> tuple[Array, Array]:
    """Solve ``A x = b`` via equilibrated prepared factors, returning ``(x, ok)``."""
    dtype = rhs.dtype
    count = rhs.shape[0]
    if block_diagonal:
        scaled_rhs = inv_scale * rhs

        def solve_block(
            prep_block: PreparedLinearSolve, rhs_block: Array
        ) -> tuple[Array, Array]:
            res = solve(prep_block, rhs_block)
            return jnp.asarray(res.value, dtype=dtype), jnp.all(res.successful)

        scaled_sol, ok_blocks = jax.vmap(solve_block)(prepared, scaled_rhs)
        return inv_scale * scaled_sol, jnp.all(ok_blocks)

    scaled_rhs = inv_scale * rhs.reshape((6 * count,))
    result = solve(prepared, scaled_rhs)
    scaled_sol = jnp.asarray(result.value, dtype=dtype)
    sol = (inv_scale * scaled_sol).reshape((count, 6))
    return sol, jnp.all(result.successful)


def _solve_equilibrated_transpose(
    prepared: PreparedLinearSolve,
    inv_scale: Array,
    rhs: Array,
    block_diagonal: bool,
    /,
) -> Array:
    """Solve ``A^T y = c`` via equilibrated prepared factors."""
    dtype = rhs.dtype
    count = rhs.shape[0]
    if block_diagonal:
        scaled_rhs = inv_scale * rhs

        def solve_block_t(prep_block: PreparedLinearSolve, rhs_block: Array) -> Array:
            return jnp.asarray(solve_transpose(prep_block, rhs_block).value, dtype=dtype)

        scaled_sol = jax.vmap(solve_block_t)(prepared, scaled_rhs)
        return inv_scale * scaled_sol

    scaled_rhs = inv_scale * rhs.reshape((6 * count,))
    result = solve_transpose(prepared, scaled_rhs)
    scaled_sol = jnp.asarray(result.value, dtype=dtype)
    return (inv_scale * scaled_sol).reshape((count, 6))


def _solve_upper_triangular(
    lower_factor: Array,
    rhs: Array,
    block_diagonal: bool,
    valid: Array,
    operator_id: str,
    /,
) -> tuple[Array, Array]:
    """Solve ``L^T u = rhs`` through ``phydrax.linalg.TriangularLinearOperator``."""
    dtype = rhs.dtype
    size = lower_factor.shape[-1]
    eye = jnp.eye(size, dtype=dtype)
    if block_diagonal:
        safe_lower = jnp.where(valid, lower_factor, eye[None, :, :])
        upper_blocks = jnp.triu(jnp.swapaxes(safe_lower, -1, -2))

        def solve_block(upper_block: Array, rhs_block: Array) -> tuple[Array, Array]:
            op = TriangularLinearOperator(
                upper_block,
                lower=False,
                operator_id=f"{operator_id}:tri-block",
            )
            res = solve(
                LinearSystem(op, problem_id=f"{operator_id}:tri-block"),
                rhs_block,
                policy=LinearSolvePolicy(
                    StructuredDirect(),
                    differentiation=DifferentiationPolicy("algorithmic"),
                    failure=FailurePolicy("status"),
                ),
            )
            return jnp.asarray(res.value, dtype=dtype), jnp.all(res.successful)

        values, ok_blocks = jax.vmap(solve_block)(upper_blocks, rhs)
        return values, jnp.all(ok_blocks)

    safe_lower = jnp.where(valid, lower_factor, eye)
    upper = jnp.triu(safe_lower.T)
    op = TriangularLinearOperator(
        upper,
        lower=False,
        operator_id=f"{operator_id}:tri-full",
    )
    res = solve(
        LinearSystem(op, problem_id=f"{operator_id}:tri-full"),
        rhs,
        policy=LinearSolvePolicy(
            StructuredDirect(),
            differentiation=DifferentiationPolicy("algorithmic"),
            failure=FailurePolicy("status"),
        ),
    )
    return jnp.asarray(res.value, dtype=dtype), jnp.all(res.successful)


def _sample_overdamped_brownian_twist(
    lower_factor: Array,
    inv_scale: Array,
    key: PRNGKey,
    mobile: Array,
    safe_dt: Array,
    thermal_energy_j: float,
    block_diagonal: bool,
    spd_ok: Array,
    operator_id: str,
    /,
) -> tuple[Array, Array]:
    """Sample ``v_th`` solving ``L_R^T v_th = sqrt(2 k_B T / dt) z``."""
    count = mobile.shape[0]
    dtype = inv_scale.dtype
    zero = jnp.zeros((), dtype=dtype)
    z = jax.random.normal(key, (count, 6), dtype=dtype)
    z = jnp.where(mobile[:, None], z, zero)
    noise_scale = jnp.sqrt(jnp.asarray(2.0 * thermal_energy_j, dtype=dtype) / safe_dt)
    rhs = (noise_scale * z) if block_diagonal else (noise_scale * z).reshape((6 * count,))
    u, tri_ok = _solve_upper_triangular(
        lower_factor, rhs, block_diagonal, spd_ok, operator_id
    )
    v_th_raw = inv_scale * u
    v_th = v_th_raw if block_diagonal else v_th_raw.reshape((count, 6))
    v_th = jnp.where(mobile[:, None], v_th, zero)
    return v_th, tri_ok & jnp.all(jnp.isfinite(v_th))


def _evaluate_rfd_drift(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    resistance_fn: Callable[[RigidBodyKinematics], ArrayLike],
    key_rfd: PRNGKey,
    thermal_energy_j: float,
    rfd_step: float,
    symmetry_tolerance: float,
    dtype: jnp.dtype,
    plan_id: str,
    /,
) -> tuple[Array, Array]:
    """Compute RFD thermal drift ``(k_B T / eps)(R_+^{-1} - R_-^{-1}) z``."""
    count = bodies.capacity
    mobile = _mobile_mask(bodies)
    zero = jnp.zeros((), dtype=dtype)
    z_rfd = jax.random.normal(key_rfd, (count, 6), dtype=dtype)
    z_rfd = jnp.where(mobile[:, None], z_rfd, zero)

    half_eps = jnp.asarray(0.5 * rfd_step, dtype=dtype)
    kin_plus = _retract_pose(bodies, kinematics, z_rfd, half_eps)
    kin_minus = _retract_pose(bodies, kinematics, -z_rfd, half_eps)

    r_plus_raw, block_plus = _normalize_resistance(resistance_fn(kin_plus), count, dtype)
    r_minus_raw, block_minus = _normalize_resistance(
        resistance_fn(kin_minus), count, dtype
    )
    r_plus = _mask_operator_matrix(bodies, r_plus_raw, block_plus, dtype)
    r_minus = _mask_operator_matrix(bodies, r_minus_raw, block_minus, dtype)

    eq_plus, inv_plus = _equilibrate_matrix(r_plus)
    eq_minus, inv_minus = _equilibrate_matrix(r_minus)
    prep_plus, spd_plus, _ = _prepare_equilibrated_solve(
        eq_plus,
        block_diagonal=block_plus,
        use_cholesky=True,
        symmetry_tolerance=symmetry_tolerance,
        operator_id=f"{plan_id}:rfd-plus",
    )
    prep_minus, spd_minus, _ = _prepare_equilibrated_solve(
        eq_minus,
        block_diagonal=block_minus,
        use_cholesky=True,
        symmetry_tolerance=symmetry_tolerance,
        operator_id=f"{plan_id}:rfd-minus",
    )
    sol_plus, ok_plus = _solve_equilibrated(prep_plus, inv_plus, z_rfd, block_plus)
    sol_minus, ok_minus = _solve_equilibrated(prep_minus, inv_minus, z_rfd, block_minus)

    drift_scale = jnp.asarray(thermal_energy_j / rfd_step, dtype=dtype)
    v_rfd = jnp.where(mobile[:, None], drift_scale * (sol_plus - sol_minus), zero)
    rfd_ok = (
        jnp.all(jnp.isfinite(r_plus_raw))
        & jnp.all(jnp.isfinite(r_minus_raw))
        & spd_plus
        & spd_minus
        & ok_plus
        & ok_minus
        & jnp.all(jnp.isfinite(v_rfd))
    )
    return v_rfd, rfd_ok


def _sample_inertial_brownian_wrench(
    bodies: PreparedRigidBodySet,
    resistance: Array,
    key: PRNGKey,
    safe_dt: Array,
    thermal_energy_j: float,
    block_diagonal: bool,
    symmetry_tolerance: float,
    dtype: jnp.dtype,
    plan_id: str,
    /,
) -> tuple[Array, Array]:
    """Sample fluctuation-dissipation wrench ``W_th = sqrt(2 k_B T / dt) L_R z``."""
    count = bodies.capacity
    mobile = _mobile_mask(bodies)
    zero = jnp.zeros((), dtype=dtype)
    r_masked = _mask_operator_matrix(bodies, resistance, block_diagonal, dtype)
    r_eq, inv_scale = _equilibrate_matrix(r_masked)
    _, spd_ok, lower_factor = _prepare_equilibrated_solve(
        r_eq,
        block_diagonal=block_diagonal,
        use_cholesky=True,
        symmetry_tolerance=symmetry_tolerance,
        need_linear_solve=False,
        operator_id=f"{plan_id}:inertial-brownian-r",
    )
    if lower_factor is None:
        raise RuntimeError("Cholesky factorization did not return a lower factor.")
    size = lower_factor.shape[-1]
    eye = jnp.eye(size, dtype=dtype)
    safe_lower = jnp.where(
        spd_ok,
        lower_factor,
        eye[None, :, :] if block_diagonal else eye,
    )
    z = jax.random.normal(key, (count, 6), dtype=dtype)
    z = jnp.where(mobile[:, None], z, zero)
    noise_scale = jnp.sqrt(jnp.asarray(2.0 * thermal_energy_j, dtype=dtype) / safe_dt)
    scale = jnp.asarray(1.0, dtype=dtype) / inv_scale
    l_z = _apply_matrix(safe_lower, noise_scale * z, block_diagonal)
    l_z_scaled = (
        scale * l_z
        if block_diagonal
        else (scale * l_z.reshape((6 * count,))).reshape((count, 6))
    )
    w_th = jnp.where(mobile[:, None], l_z_scaled, zero)
    return w_th, spd_ok & jnp.all(jnp.isfinite(w_th))


def _build_step_admissibility(
    *,
    dt: Array,
    safe_dt: Array,
    dt_positive: Array,
    inputs_finite: Array,
    outputs_finite: Array,
    linear_ok: Array,
    spd_ok: Array,
    rfd_ok: Array,
    plan_id: str,
    regime: RigidHydrodynamicRegime,
) -> AdmissibilityHeader:
    """Construct scalar ``AdmissibilityHeader`` encoding step validity and reasons."""
    dtype = safe_dt.dtype
    all_finite = inputs_finite & outputs_finite
    reasons = (
        reason_bits_where(all_finite, AdmissibilityReason.NONFINITE)
        | reason_bits_where(dt_positive, RigidImplicitReason.NONPOSITIVE_STEP_SIZE)
        | reason_bits_where(linear_ok, RigidImplicitReason.LINEAR_SOLVE_FAILED)
        | reason_bits_where(spd_ok, RigidImplicitReason.RESISTANCE_NOT_SPD)
        | reason_bits_where(rfd_ok, RigidImplicitReason.RFD_SOLVE_FAILED)
    )
    step_ok = all_finite & dt_positive & linear_ok & spd_ok & rfd_ok
    neg_one = jnp.asarray(-1.0, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    finite_failure_margin = jnp.where(dt_positive, neg_one, jnp.minimum(dt, neg_one))
    margin = jnp.where(
        all_finite,
        jnp.where(step_ok, safe_dt, finite_failure_margin),
        neg_inf,
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "rigid-implicit-step-admissibility",
            "plan_id": plan_id,
            "regime": regime,
        }
    )
    return AdmissibilityHeader(margin, reasons, plan_id, evidence_id)


@final
class RigidImplicitComplianceOperator(AbstractLinearOperator):
    """Factored effective compliance ``A_eff^{-1}`` from wrench dual to twist space.

    Maps generalized wrench/impulse covectors in ``DualSpace(ArraySpace((6N,)))``
    to generalized twists in ``ArraySpace((6N,))`` backed by the prepared
    ``DenseLU`` or ``DenseCholesky`` factors of ``A_eff = M/dt + R + G_mid``
    (in ``"inertial-implicit"`` mode) or ``R`` (in ``"overdamped"`` mode).
    Immobile body DOFs are projected to zero in both primal and transpose actions.
    """

    prepared: PreparedLinearSolve
    inv_scale: Array
    mobile_dof_mask: Array
    effective_operator: Array
    successful: Array
    body_count: int = eqx.field(static=True)
    block_diagonal: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prepared: PreparedLinearSolve,
        inv_scale: Array,
        mobile_dof_mask: Array,
        effective_operator: Array,
        successful: Array,
        velocity_space: ArraySpace,
        effort_space: DualSpace,
        /,
        *,
        body_count: int,
        block_diagonal: bool,
        operator_id: str,
    ) -> None:
        if not effort_space.primal.compatible(velocity_space):
            raise ValueError("effort_space must be the dual of velocity_space.")
        if velocity_space.shape != (6 * body_count,):
            raise ValueError(
                f"velocity_space must have shape {(6 * body_count,)}; "
                f"got {velocity_space.shape}."
            )
        self.source = effort_space
        self.target = velocity_space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
        )
        self.batch_shape = ()
        self.operator_id = canonical_identifier(operator_id, "operator_id")
        self.prepared = prepared
        self.inv_scale = inv_scale
        self.mobile_dof_mask = mobile_dof_mask
        self.effective_operator = effective_operator
        self.successful = successful
        self.body_count = body_count
        self.block_diagonal = block_diagonal

    def mv(self, vector: ArrayLike, /) -> Array:
        value = jnp.asarray(self.source.validate(vector))
        zero = jnp.zeros((), dtype=value.dtype)
        masked = jnp.where(self.mobile_dof_mask, value, zero)
        rhs = masked.reshape((self.body_count, 6))
        solved, _ = _solve_equilibrated(
            self.prepared,
            self.inv_scale,
            rhs,
            self.block_diagonal,
        )
        out = jnp.where(
            self.mobile_dof_mask,
            solved.reshape((6 * self.body_count,)),
            zero,
        )
        return jnp.asarray(self.target.validate(out))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = jnp.asarray(self.target.validate(vector))
        zero = jnp.zeros((), dtype=value.dtype)
        masked = jnp.where(self.mobile_dof_mask, value, zero)
        rhs = masked.reshape((self.body_count, 6))
        solved = _solve_equilibrated_transpose(
            self.prepared,
            self.inv_scale,
            rhs,
            self.block_diagonal,
        )
        out = jnp.where(
            self.mobile_dof_mask,
            solved.reshape((6 * self.body_count,)),
            zero,
        )
        return jnp.asarray(self.source.validate(out))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(jnp.asarray(self.target.riesz(vector)))
        return jnp.asarray(
            self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))
        )

    def _materialize(self, /) -> Array:
        size = 6 * self.body_count
        dtype = self.inv_scale.dtype
        zero = jnp.zeros((), dtype=dtype)
        eye = jnp.eye(size, dtype=dtype)
        masked_eye = jnp.where(self.mobile_dof_mask[:, None], eye, zero)
        if not self.block_diagonal:
            scaled_rhs = self.inv_scale[:, None] * masked_eye
            solved = jnp.asarray(
                solve(
                    self.prepared,
                    scaled_rhs,
                    rhs_layout=RHSLayout((size,)),
                ).value,
                dtype=dtype,
            )
            dense = self.inv_scale[:, None] * solved
            return jnp.where(self.mobile_dof_mask[:, None], dense, zero)
        return self.mv_block(eye)


@final
class RigidImplicitStepResult(StrictModule):
    """Result and admissibility evidence for one implicit rigid hydrodynamic step."""

    kinematics: RigidBodyKinematics
    delta_twist: Array
    effective_operator: Array
    hydrodynamic_wrench: RigidBodyLoad
    thermal_twist: Array | None
    linear_residual_norm: Array
    finite: Array
    successful: Array
    admissibility: AdmissibilityHeader


def _validate_real_scalar_bound(
    value: object, name: str, /, *, strictly_positive: bool
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        bound = "positive" if strictly_positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}.")
    if strictly_positive and scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    if not strictly_positive and scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


@final
class RigidImplicitResistanceStepPlan(StrictModule, NonTrainableState):
    """Implicit hydrodynamic resistance and exact overdamped SE(3) rigid stepper."""

    __strict_contract__ = True

    bodies: PreparedRigidBodySet
    regime: RigidHydrodynamicRegime = eqx.field(static=True)
    use_midpoint_gyroscopic: bool = eqx.field(static=True)
    thermal_energy_j: float = eqx.field(static=True)
    rfd_step: float = eqx.field(static=True)
    symmetry_tolerance: float = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        bodies: PreparedRigidBodySet,
        /,
        *,
        regime: RigidHydrodynamicRegime = "inertial-implicit",
        use_midpoint_gyroscopic: bool = True,
        thermal_energy_j: float = 0.0,
        rfd_step: float = 1.0e-6,
        symmetry_tolerance: float = 1.0e-2,
        plan_id: str | None = None,
    ) -> None:
        if bodies.ambient_dimension != 3:
            raise ValueError(
                "RigidImplicitResistanceStepPlan requires 3-D prepared rigid bodies."
            )
        regime_ = parse(regime, RigidHydrodynamicRegime, "regime")
        if not isinstance(use_midpoint_gyroscopic, bool):
            raise TypeError("use_midpoint_gyroscopic must be a bool.")
        thermal_energy_ = _validate_real_scalar_bound(
            thermal_energy_j, "thermal_energy_j", strictly_positive=False
        )
        rfd_step_ = _validate_real_scalar_bound(
            rfd_step, "rfd_step", strictly_positive=True
        )
        symmetry_tolerance_ = _validate_real_scalar_bound(
            symmetry_tolerance, "symmetry_tolerance", strictly_positive=False
        )

        generated = canonical_fingerprint(
            {
                "kind": "rigid-implicit-resistance-step-plan",
                "bodies": bodies.prepared_id,
                "regime": regime_,
                "use_midpoint_gyroscopic": use_midpoint_gyroscopic,
                "thermal_energy_j": thermal_energy_,
                "rfd_step": rfd_step_,
                "symmetry_tolerance": symmetry_tolerance_,
            }
        )
        self.bodies = bodies
        self.regime = regime_
        self.use_midpoint_gyroscopic = use_midpoint_gyroscopic
        self.thermal_energy_j = thermal_energy_
        self.rfd_step = rfd_step_
        self.symmetry_tolerance = symmetry_tolerance_
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @checked
    def effective_compliance_operator(
        self,
        kinematics: RigidBodyKinematics,
        resistance: ArrayLike,
        step_size: ArrayLike,
        *,
        velocity_space: ArraySpace | None = None,
    ) -> RigidImplicitComplianceOperator:
        """Build factored ``A_eff^{-1}`` mapping generalized wrenches to twists."""
        dtype, kinematics_finite = _validate_kinematics(self.bodies, kinematics)
        _, safe_dt, dt_positive = _normalize_step_size(step_size, dtype)
        resistance_arr, block_diagonal = _normalize_resistance(
            resistance, self.bodies.capacity, dtype
        )
        inputs_finite = kinematics_finite & jnp.all(jnp.isfinite(resistance_arr))

        body_blocks: Array | None = None
        match self.regime:
            case "inertial-implicit":
                body_blocks, _ = _inertial_and_gyroscopic_terms(
                    self.bodies,
                    kinematics,
                    safe_dt,
                    use_midpoint_gyroscopic=self.use_midpoint_gyroscopic,
                    dtype=dtype,
                )
                use_cholesky = False
            case "overdamped":
                use_cholesky = True
            case _:
                assert_never(self.regime)

        a_eff = _assemble_effective_matrix(
            self.bodies,
            resistance_arr,
            body_blocks,
            block_diagonal,
            self.regime,
            dtype,
        )
        equilibrated, inv_scale = _equilibrate_matrix(a_eff)
        layout_tag = "block" if block_diagonal else "coupled"
        solve_id = f"{self.plan_id}:compliance:{self.regime}:{layout_tag}"
        prepared, factor_ok, _ = _prepare_equilibrated_solve(
            equilibrated,
            block_diagonal=block_diagonal,
            use_cholesky=use_cholesky,
            symmetry_tolerance=self.symmetry_tolerance,
            operator_id=solve_id,
        )

        total_dofs = 6 * self.bodies.capacity
        target_space = (
            ArraySpace((total_dofs,), dtype=dtype)
            if velocity_space is None
            else velocity_space
        )
        if target_space.dtype != dtype:
            raise TypeError(
                f"velocity_space dtype {target_space.dtype} does not match "
                f"kinematics dtype {dtype}."
            )
        source_space = DualSpace(target_space)
        mobile_dof_mask = jnp.repeat(_mobile_mask(self.bodies), 6)
        successful = inputs_finite & dt_positive & factor_ok
        return RigidImplicitComplianceOperator(
            prepared,
            inv_scale,
            mobile_dof_mask,
            a_eff,
            successful,
            target_space,
            source_space,
            body_count=self.bodies.capacity,
            block_diagonal=block_diagonal,
            operator_id=solve_id,
        )

    def _finalize_step_result(
        self,
        kinematics: RigidBodyKinematics,
        resistance_arr: Array,
        dt: Array,
        safe_dt: Array,
        dt_positive: Array,
        ext_wrench: Array,
        bg_wrench: Array,
        inputs_finite: Array,
        candidate: tuple[
            RigidBodyKinematics,
            Array,
            Array,
            RigidBodyLoad,
            Array | None,
            Array,
            Array,
            Array,
            Array,
        ],
        dtype: jnp.dtype,
        /,
    ) -> RigidImplicitStepResult:
        (
            candidate_kin,
            candidate_dtwist,
            effective_op,
            candidate_hydro,
            candidate_thermal,
            residual_norm,
            linear_ok,
            spd_ok,
            rfd_ok,
        ) = candidate
        thermal_finite = (
            jnp.asarray(True)
            if candidate_thermal is None
            else jnp.all(jnp.isfinite(candidate_thermal))
        )
        outputs_finite = (
            tree_allfinite(candidate_kin)
            & jnp.all(jnp.isfinite(candidate_dtwist))
            & jnp.all(jnp.isfinite(effective_op))
            & tree_allfinite(candidate_hydro)
            & thermal_finite
            & jnp.isfinite(residual_norm)
        )
        admissibility = _build_step_admissibility(
            dt=dt,
            safe_dt=safe_dt,
            dt_positive=dt_positive,
            inputs_finite=inputs_finite,
            outputs_finite=outputs_finite,
            linear_ok=linear_ok,
            spd_ok=spd_ok,
            rfd_ok=rfd_ok,
            plan_id=self.plan_id,
            regime=self.regime,
        )
        successful = admissibility.globally_eligible
        zero = jnp.zeros((), dtype=dtype)
        accepted_kin = jax.tree.map(
            lambda new, old: jnp.where(successful, new, old),
            candidate_kin,
            kinematics,
        )
        accepted_dtwist = jnp.where(successful, candidate_dtwist, zero)
        accepted_hydro = RigidBodyLoad(
            jnp.where(successful, candidate_hydro.force, zero),
            jnp.where(successful, candidate_hydro.torque, zero),
        )
        accepted_thermal = (
            None
            if candidate_thermal is None
            else jnp.where(successful, candidate_thermal, zero)
        )
        accepted_kin, accepted_dtwist = guard_derivative_validity(
            (accepted_kin, accepted_dtwist),
            successful,
            dependencies=(kinematics, resistance_arr, dt, ext_wrench, bg_wrench),
            failure="status",
            message="Failed implicit rigid hydrodynamic step has no valid derivative.",
        )
        return RigidImplicitStepResult(
            kinematics=accepted_kin,
            delta_twist=accepted_dtwist,
            effective_operator=effective_op,
            hydrodynamic_wrench=accepted_hydro,
            thermal_twist=accepted_thermal,
            linear_residual_norm=residual_norm,
            finite=inputs_finite & outputs_finite,
            successful=successful,
            admissibility=admissibility,
        )

    @checked
    def step(
        self,
        kinematics: RigidBodyKinematics,
        resistance: ArrayLike,
        step_size: ArrayLike,
        *,
        external_load: RigidBodyLoad | None = None,
        background_wrench: ArrayLike | None = None,
        key: PRNGKey | None = None,
        resistance_fn: Callable[[RigidBodyKinematics], ArrayLike] | None = None,
    ) -> RigidImplicitStepResult:
        """Advance rigid-body SE(3) state by one implicit or overdamped step."""
        if self.thermal_energy_j > 0.0 and key is None:
            raise ValueError("A typed JAX PRNGKey is required when thermal_energy_j > 0.")
        if self.regime == "inertial-implicit" and resistance_fn is not None:
            raise ValueError(
                "resistance_fn (RFD thermal drift) is only supported in 'overdamped' regime."
            )
        dtype, kinematics_finite = _validate_kinematics(self.bodies, kinematics)
        dt, safe_dt, dt_positive = _normalize_step_size(step_size, dtype)
        resistance_arr, block_diagonal = _normalize_resistance(
            resistance, self.bodies.capacity, dtype
        )
        ext_wrench = _normalize_external_load(self.bodies, external_load, dtype)
        bg_wrench = _normalize_background_wrench(
            self.bodies.capacity, background_wrench, dtype
        )
        inputs_finite = (
            kinematics_finite
            & jnp.all(jnp.isfinite(resistance_arr))
            & jnp.all(jnp.isfinite(ext_wrench))
            & jnp.all(jnp.isfinite(bg_wrench))
        )

        match self.regime:
            case "inertial-implicit":
                candidate = self._step_inertial_implicit(
                    kinematics,
                    resistance_arr,
                    safe_dt,
                    ext_wrench,
                    bg_wrench,
                    block_diagonal,
                    key,
                    dtype,
                )
            case "overdamped":
                candidate = self._step_overdamped(
                    kinematics,
                    resistance_arr,
                    safe_dt,
                    ext_wrench,
                    bg_wrench,
                    block_diagonal,
                    key,
                    resistance_fn,
                    dtype,
                )
            case _:
                assert_never(self.regime)

        return self._finalize_step_result(
            kinematics,
            resistance_arr,
            dt,
            safe_dt,
            dt_positive,
            ext_wrench,
            bg_wrench,
            inputs_finite,
            candidate,
            dtype,
        )

    def _step_inertial_implicit(
        self,
        kinematics: RigidBodyKinematics,
        resistance: Array,
        safe_dt: Array,
        ext_wrench: Array,
        bg_wrench: Array,
        block_diagonal: bool,
        key: PRNGKey | None,
        dtype: jnp.dtype,
        /,
    ) -> tuple[
        RigidBodyKinematics,
        Array,
        Array,
        RigidBodyLoad,
        Array | None,
        Array,
        Array,
        Array,
        Array,
    ]:
        mobile = _mobile_mask(self.bodies)
        zero = jnp.zeros((), dtype=dtype)
        current_twist = jnp.concatenate(
            (kinematics.velocity, kinematics.angular_velocity),
            axis=-1,
        )
        current_twist = jnp.where(mobile[:, None], current_twist, zero)

        body_blocks, gyro_wrench = _inertial_and_gyroscopic_terms(
            self.bodies,
            kinematics,
            safe_dt,
            use_midpoint_gyroscopic=self.use_midpoint_gyroscopic,
            dtype=dtype,
        )
        a_eff = _assemble_effective_matrix(
            self.bodies,
            resistance,
            body_blocks,
            block_diagonal,
            "inertial-implicit",
            dtype,
        )
        equilibrated, inv_scale = _equilibrate_matrix(a_eff)
        layout_tag = "block" if block_diagonal else "coupled"
        solve_id = f"{self.plan_id}:step:inertial-implicit:{layout_tag}"
        prepared, factor_ok, _ = _prepare_equilibrated_solve(
            equilibrated,
            block_diagonal=block_diagonal,
            use_cholesky=False,
            operator_id=solve_id,
        )

        drag_current = _apply_matrix(resistance, current_twist, block_diagonal)
        rhs_det = ext_wrench + bg_wrench + gyro_wrench - drag_current
        rhs_det = jnp.where(mobile[:, None], rhs_det, zero)
        dtwist_det, solve_ok = _solve_equilibrated(
            prepared, inv_scale, rhs_det, block_diagonal
        )
        dtwist_det = jnp.where(mobile[:, None], dtwist_det, zero)
        residual = _apply_matrix(a_eff, dtwist_det, block_diagonal) - rhs_det
        residual_norm = safe_norm(residual.reshape((-1,)))

        thermal_twist: Array | None = None
        w_th = jnp.zeros_like(rhs_det)
        spd_ok = jnp.asarray(True)
        thermal_solve_ok = jnp.asarray(True)
        if self.thermal_energy_j > 0.0:
            if key is None:
                raise ValueError(
                    "A typed JAX PRNGKey is required when thermal_energy_j > 0."
                )
            w_th, spd_ok = _sample_inertial_brownian_wrench(
                self.bodies,
                resistance,
                key,
                safe_dt,
                self.thermal_energy_j,
                block_diagonal,
                self.symmetry_tolerance,
                dtype,
                self.plan_id,
            )
            thermal_twist_raw, thermal_solve_ok = _solve_equilibrated(
                prepared, inv_scale, w_th, block_diagonal
            )
            thermal_twist = jnp.where(mobile[:, None], thermal_twist_raw, zero)

        delta_twist = dtwist_det if thermal_twist is None else dtwist_det + thermal_twist
        next_twist = jnp.where(mobile[:, None], current_twist + delta_twist, zero)
        next_kinematics = _retract_pose(self.bodies, kinematics, next_twist, safe_dt)
        hydro_wrench_arr = (
            bg_wrench - _apply_matrix(resistance, next_twist, block_diagonal) + w_th
        )
        hydro_load = RigidBodyLoad(hydro_wrench_arr[:, :3], hydro_wrench_arr[:, 3:])
        return (
            next_kinematics,
            delta_twist,
            a_eff,
            hydro_load,
            thermal_twist,
            residual_norm,
            factor_ok & solve_ok & thermal_solve_ok,
            spd_ok,
            jnp.asarray(True),
        )

    def _step_overdamped(
        self,
        kinematics: RigidBodyKinematics,
        resistance: Array,
        safe_dt: Array,
        ext_wrench: Array,
        bg_wrench: Array,
        block_diagonal: bool,
        key: PRNGKey | None,
        resistance_fn: Callable[[RigidBodyKinematics], ArrayLike] | None,
        dtype: jnp.dtype,
        /,
    ) -> tuple[
        RigidBodyKinematics,
        Array,
        Array,
        RigidBodyLoad,
        Array | None,
        Array,
        Array,
        Array,
        Array,
    ]:
        mobile = _mobile_mask(self.bodies)
        zero = jnp.zeros((), dtype=dtype)
        current_twist = jnp.concatenate(
            (kinematics.velocity, kinematics.angular_velocity),
            axis=-1,
        )
        current_twist = jnp.where(mobile[:, None], current_twist, zero)

        a_eff = _assemble_effective_matrix(
            self.bodies,
            resistance,
            None,
            block_diagonal,
            "overdamped",
            dtype,
        )
        equilibrated, inv_scale = _equilibrate_matrix(a_eff)
        layout_tag = "block" if block_diagonal else "coupled"
        solve_id = f"{self.plan_id}:step:overdamped:{layout_tag}"
        prepared, spd_ok, lower_factor = _prepare_equilibrated_solve(
            equilibrated,
            block_diagonal=block_diagonal,
            use_cholesky=True,
            symmetry_tolerance=self.symmetry_tolerance,
            operator_id=solve_id,
        )
        if lower_factor is None:
            raise RuntimeError("DenseCholesky did not return a lower triangular factor.")

        rhs_det = jnp.where(mobile[:, None], ext_wrench + bg_wrench, zero)
        v_det, solve_ok = _solve_equilibrated(
            prepared, inv_scale, rhs_det, block_diagonal
        )
        v_det = jnp.where(mobile[:, None], v_det, zero)
        residual = _apply_matrix(a_eff, v_det, block_diagonal) - rhs_det
        residual_norm = safe_norm(residual.reshape((-1,)))

        thermal_twist: Array | None = None
        thermal_ok = jnp.asarray(True)
        rfd_ok = jnp.asarray(True)
        if self.thermal_energy_j > 0.0:
            if key is None:
                raise ValueError(
                    "A typed JAX PRNGKey is required when thermal_energy_j > 0."
                )
            if resistance_fn is not None:
                key_noise, key_rfd = jax.random.split(key)
            else:
                key_noise = key
                key_rfd = None
            v_brownian, thermal_ok = _sample_overdamped_brownian_twist(
                lower_factor,
                inv_scale,
                key_noise,
                mobile,
                safe_dt,
                self.thermal_energy_j,
                block_diagonal,
                spd_ok,
                solve_id,
            )
            if resistance_fn is not None and key_rfd is not None:
                v_rfd, rfd_ok = _evaluate_rfd_drift(
                    self.bodies,
                    kinematics,
                    resistance_fn,
                    key_rfd,
                    self.thermal_energy_j,
                    self.rfd_step,
                    self.symmetry_tolerance,
                    dtype,
                    self.plan_id,
                )
                thermal_twist = v_brownian + v_rfd
            else:
                thermal_twist = v_brownian

        next_twist = v_det if thermal_twist is None else v_det + thermal_twist
        next_twist = jnp.where(mobile[:, None], next_twist, zero)
        delta_twist = jnp.where(mobile[:, None], next_twist - current_twist, zero)
        next_kinematics = _retract_pose(self.bodies, kinematics, next_twist, safe_dt)
        hydro_wrench_arr = bg_wrench - _apply_matrix(resistance, v_det, block_diagonal)
        hydro_load = RigidBodyLoad(hydro_wrench_arr[:, :3], hydro_wrench_arr[:, 3:])
        return (
            next_kinematics,
            delta_twist,
            a_eff,
            hydro_load,
            thermal_twist,
            residual_norm,
            solve_ok & thermal_ok,
            spd_ok,
            rfd_ok,
        )


__all__ = [
    "RigidHydrodynamicRegime",
    "RigidImplicitComplianceOperator",
    "RigidImplicitReason",
    "RigidImplicitResistanceStepPlan",
    "RigidImplicitStepResult",
]
