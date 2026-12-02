#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable 6-DOF ground vehicle plant composing chassis, suspension, tire, drivetrain, and steering."""

from __future__ import annotations

import math
import types
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    combine_validity_reports,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    reason_bits_where,
    RegimeWatchEvaluation,
    RegimeWatchSpec,
    safe_norm,
    ValidityReport,
)
from ..._array_tree import ArrayPyTreeSchema
from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint
from ..._identity import ExecutableSignature, NumericRevision, SemanticProvenance
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ..._validation import (
    canonical_identifier,
    positive_finite_float,
    positive_integer,
)
from ...discretization.particle._rigid_body import quaternion_rotation_matrix
from ...dynamics._plant import (
    AbstractDiscretePlant,
    PlantParameters,
    PlantProposal,
    PlantStepContext,
)
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ...typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Float,
    Float64,
    Identifier,
    Int32,
    Scalar,
    Size,
)
from ...units import ONE
from ._drivetrain import (
    ClutchParameters,
    DifferentialKind,
    DifferentialParameters,
    DrivetrainPlan,
    DrivetrainState,
    DrivetrainStepResult,
    EngineParameters,
    GearboxParameters,
    GearDim,
    PreparedDrivetrain,
)
from ._steering import (
    AckermannAxleSpec,
    AckermannSteeringPlan,
    PreparedAckermannSteering,
    SteeringEvaluation,
)
from ._suspension import (
    AntiRollBarSpec,
    BumpStopConstraintRows,
    HeightFieldRoadSurface,
    PlanarRoadSurface,
    PreparedSuspension,
    query_road_surface,
    RoadSurface,
    SuspensionEvaluation,
    SuspensionParameters,
    SuspensionPlan,
    SuspensionState,
)
from ._tire import (
    MichiganTireParameters,
    MichiganTirePlan,
    PreparedMichiganTire,
    StickyTireConstraintRows,
    StickyTireParameters,
    StickyTireState,
    TireForceEvaluation,
    WheelDim,
)


_PLANT_STATUS_OK = 0
_PLANT_STATUS_NONFINITE_STATE = -1
_PLANT_STATUS_INVALID_COMMAND = -2
_PLANT_STATUS_INVALID_PARAMETERS = -3
_PLANT_STATUS_SOLVER_FAILURE = 1

_CHASSIS_REASON_QUAT_NORM = 1 << (DOMAIN_REASON_SHIFT + 0)
_CHASSIS_REASON_GYRO_SOLVE = 1 << (DOMAIN_REASON_SHIFT + 1)
_CHASSIS_REASON_STICKY_SOLVE = 1 << (DOMAIN_REASON_SHIFT + 2)
_HIGHEST = jax.lax.Precision.HIGHEST


def _as_real_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        arr.dtype == jnp.bool_
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(inexact_result_type(arr))
    return arr


def _as_scalar_float(value: ConvertibleToArray, name: str, /) -> Array:
    arr = _as_real_float(value, name)
    if arr.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {arr.shape}.")
    return arr


def _as_scalar_int32(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype == jnp.bool_ or not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError(f"{name} must be an integer scalar, got dtype {arr.dtype}.")
    if arr.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {arr.shape}.")
    return arr.astype(jnp.int32)


def _skew(vec: Array, /) -> Array:
    zero = jnp.asarray(0.0, dtype=vec.dtype)
    vx, vy, vz = vec[0], vec[1], vec[2]
    return jnp.stack(
        (
            jnp.stack((zero, -vz, vy), axis=0),
            jnp.stack((vz, zero, -vx), axis=0),
            jnp.stack((-vy, vx, zero), axis=0),
        ),
        axis=0,
    )


def _quat_multiply(q1: Array, q2: Array, /) -> Array:
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return jnp.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=0,
    )


def _normalize_quaternion(quat: Array, /) -> Array:
    dtype = quat.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    norm = safe_norm(quat)
    valid = norm > eps
    safe_n = domain_guard(valid, norm, one)
    ident = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    return jnp.where(valid, quat / safe_n, ident)


def _integrate_quaternion_expmap(quat: Array, omega_world: Array, dt: Array, /) -> Array:
    """Integrate unit quaternion via exact SO(3) exponential map with smooth small-angle series."""
    dtype = quat.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    phi = omega_world * dt
    theta = safe_norm(phi)
    half_theta = half * theta
    small = theta < jnp.asarray(1.0e-4, dtype=dtype)
    safe_theta = domain_guard(~small, theta, one)
    theta2 = theta * theta
    sinc_half_small = half * (
        one
        - theta2 / jnp.asarray(24.0, dtype=dtype)
        + (theta2 * theta2) / jnp.asarray(1920.0, dtype=dtype)
    )
    sinc_half = jnp.where(small, sinc_half_small, jnp.sin(half_theta) / safe_theta)
    delta_q = jnp.concatenate(
        (jnp.cos(half_theta).reshape((1,)), sinc_half * phi),
        axis=0,
    )
    return _normalize_quaternion(_quat_multiply(delta_q, quat))


def _solve_dense_lu_with_status(
    matrix: Array, rhs: Array, problem_id: str, /
) -> tuple[Array, Array]:
    policy = LinearSolvePolicy(
        DenseLU(),
        differentiation=DifferentiationPolicy("mathematical"),
        derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
        failure=FailurePolicy("status"),
    )
    res = solve(
        LinearSystem(
            DenseLinearOperator(matrix, operator_id=problem_id),
            problem_id=problem_id,
        ),
        rhs,
        policy=policy,
    )
    return jnp.asarray(res.value, dtype=matrix.dtype), jnp.all(res.successful)


@final
class ChassisSpec(StrictModule, NonTrainableState):
    """Static 6-DOF rigid chassis mass, SPD inertia tensor, and aerodynamic drag."""

    __strict_contract__ = True

    mass: Float64[Scalar]
    inertia_body: Float64[Literal[3], Literal[3]]
    inverse_inertia_body: Float64[Literal[3], Literal[3]]
    drag_area: Float64[Scalar]
    air_density: Float64[Scalar]
    spec_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        mass: float = 1500.0,
        inertia_body: ConvertibleToArray = (
            (550.0, 0.0, 0.0),
            (0.0, 2400.0, 0.0),
            (0.0, 0.0, 2600.0),
        ),
        drag_area: float = 0.65,
        air_density: float = 1.225,
        spec_id: str | None = None,
    ) -> None:
        m_val = positive_finite_float(mass, "mass")
        cd_a = float(drag_area)
        if not math.isfinite(cd_a) or cd_a < 0.0:
            raise ValueError("drag_area must be finite and nonnegative.")
        rho = float(air_density)
        if not math.isfinite(rho) or rho < 0.0:
            raise ValueError("air_density must be finite and nonnegative.")

        inertia_np = np.asarray(inertia_body, dtype=np.float64)
        if inertia_np.shape != (3, 3) or not np.all(np.isfinite(inertia_np)):
            raise ValueError("inertia_body must be a finite (3, 3) matrix.")
        if not np.allclose(inertia_np, inertia_np.T, atol=1.0e-10, rtol=0.0):
            raise ValueError("inertia_body must be symmetric.")
        sym = 0.5 * (inertia_np + inertia_np.T)
        if float(np.min(np.linalg.eigvalsh(sym))) <= 0.0:
            raise ValueError("inertia_body must be strictly positive definite.")
        inv_sym = np.linalg.solve(sym, np.eye(3, dtype=np.float64))

        generated_id = canonical_fingerprint(
            {
                "kind": "ground-vehicle-chassis-spec",
                "mass": m_val,
                "inertia_body": sym,
                "drag_area": cd_a,
                "air_density": rho,
            }
        )
        self.mass = jnp.asarray(m_val, dtype=jnp.float64)
        self.inertia_body = jnp.asarray(sym, dtype=jnp.float64)
        self.inverse_inertia_body = jnp.asarray(inv_sym, dtype=jnp.float64)
        self.drag_area = jnp.asarray(cd_a, dtype=jnp.float64)
        self.air_density = jnp.asarray(rho, dtype=jnp.float64)
        self.spec_id = (
            generated_id if spec_id is None else canonical_identifier(spec_id, "spec_id")
        )


@final
class WheelGeometrySpec(StrictModule, NonTrainableState):
    """Static per-wheel mounting geometry, travel directions, radii, inertias, and brakes."""

    __strict_contract__ = True

    attachment_positions: Float64[WheelDim, Literal[3]]
    suspension_travel_dirs: Float64[WheelDim, Literal[3]]
    radii: Float64[WheelDim]
    masses: Float64[WheelDim]
    mois: Float64[WheelDim]
    damping_rates: Float64[WheelDim]
    max_brake_torques: Float64[WheelDim]
    wheel_count: Size[WheelDim] = eqx.field(static=True)
    spec_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        *,
        attachment_positions: ConvertibleToArray,
        radii: ConvertibleToArray,
        masses: ConvertibleToArray,
        mois: ConvertibleToArray,
        damping_rates: ConvertibleToArray | None = None,
        max_brake_torques: ConvertibleToArray | None = None,
        suspension_travel_dirs: ConvertibleToArray | None = None,
        spec_id: str | None = None,
    ) -> None:
        attach = np.asarray(attachment_positions, dtype=np.float64)
        if attach.ndim != 2 or attach.shape[1] != 3 or attach.shape[0] < 1:
            raise ValueError("attachment_positions must have shape (N_wheels, 3).")
        if not np.all(np.isfinite(attach)):
            raise ValueError("attachment_positions must be finite.")
        count = attach.shape[0]

        if suspension_travel_dirs is None:
            dirs = np.broadcast_to(
                np.asarray((0.0, 0.0, -1.0), dtype=np.float64), (count, 3)
            ).copy()
        else:
            dirs_raw = np.asarray(suspension_travel_dirs, dtype=np.float64)
            if dirs_raw.shape != (count, 3) or not np.all(np.isfinite(dirs_raw)):
                raise ValueError("suspension_travel_dirs must have shape (N_wheels, 3).")
            norms = np.linalg.norm(dirs_raw, axis=-1, keepdims=True)
            if bool(np.any(norms <= 0.0)):
                raise ValueError("suspension_travel_dirs must be nonzero.")
            dirs = dirs_raw / norms

        def _vec1d(raw: ConvertibleToArray, name: str, positive: bool) -> np.ndarray:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape != (count,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with shape ({count},).")
            if positive and bool(np.any(arr <= 0.0)):
                raise ValueError(f"{name} must be strictly positive.")
            if not positive and bool(np.any(arr < 0.0)):
                raise ValueError(f"{name} must be nonnegative.")
            return arr

        r_np = _vec1d(radii, "radii", True)
        m_np = _vec1d(masses, "masses", True)
        moi_np = _vec1d(mois, "mois", True)
        damp_np = (
            np.full((count,), 0.25, dtype=np.float64)
            if damping_rates is None
            else _vec1d(damping_rates, "damping_rates", False)
        )
        brk_np = (
            np.full((count,), 2500.0, dtype=np.float64)
            if max_brake_torques is None
            else _vec1d(max_brake_torques, "max_brake_torques", False)
        )

        generated_id = canonical_fingerprint(
            {
                "kind": "ground-vehicle-wheel-geometry-spec",
                "attachment_positions": attach,
                "suspension_travel_dirs": dirs,
                "radii": r_np,
                "masses": m_np,
                "mois": moi_np,
                "damping_rates": damp_np,
                "max_brake_torques": brk_np,
            }
        )
        self.attachment_positions = jnp.asarray(attach, dtype=jnp.float64)
        self.suspension_travel_dirs = jnp.asarray(dirs, dtype=jnp.float64)
        self.radii = jnp.asarray(r_np, dtype=jnp.float64)
        self.masses = jnp.asarray(m_np, dtype=jnp.float64)
        self.mois = jnp.asarray(moi_np, dtype=jnp.float64)
        self.damping_rates = jnp.asarray(damp_np, dtype=jnp.float64)
        self.max_brake_torques = jnp.asarray(brk_np, dtype=jnp.float64)
        self.wheel_count = count
        self.spec_id = (
            generated_id if spec_id is None else canonical_identifier(spec_id, "spec_id")
        )


@final
class GroundVehicleParameters(StrictModule):
    """Differentiable dynamic parameters exposed for JAX AD and ``AbstractDiscretePlant``."""

    __strict_contract__ = True

    tire: MichiganTireParameters
    suspension: SuspensionParameters
    gear_ratios: Float[GearDim]
    final_ratio: Float[Scalar]
    gravity: Float[Literal[3]]

    @checked
    def __init__(
        self,
        tire: MichiganTireParameters,
        suspension: SuspensionParameters,
        gear_ratios: ConvertibleToArray,
        final_ratio: ConvertibleToArray,
        gravity: ConvertibleToArray = (0.0, 0.0, -9.80665),
    ) -> None:
        ratios = _as_real_float(gear_ratios, "gear_ratios")
        if ratios.ndim != 1 or ratios.shape[0] < 2:
            raise ValueError("gear_ratios must be a 1-D array with at least 2 entries.")
        f_ratio = _as_scalar_float(final_ratio, "final_ratio")
        grav = _as_real_float(gravity, "gravity")
        if grav.shape != (3,):
            raise ValueError(f"gravity must have shape (3,), got {grav.shape}.")
        self.tire = tire
        self.suspension = suspension
        self.gear_ratios = ratios
        self.final_ratio = f_ratio
        self.gravity = grav


@final
class GroundVehicleState(StrictModule):
    """Complete 6-DOF chassis, suspension, drivetrain, and sticky-tire vehicle state."""

    __strict_contract__ = True

    position: Float[Literal[3]]
    orientation: Float[Literal[4]]
    linear_velocity: Float[Literal[3]]
    angular_velocity: Float[Literal[3]]
    suspension: SuspensionState
    drivetrain: DrivetrainState
    sticky_tire: StickyTireState

    @checked
    def __init__(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        linear_velocity: ConvertibleToArray,
        angular_velocity: ConvertibleToArray,
        suspension: SuspensionState,
        drivetrain: DrivetrainState,
        sticky_tire: StickyTireState,
    ) -> None:
        pos = _as_real_float(position, "position")
        ori = _as_real_float(orientation, "orientation")
        vel = _as_real_float(linear_velocity, "linear_velocity")
        ang = _as_real_float(angular_velocity, "angular_velocity")
        if pos.shape != (3,) or vel.shape != (3,) or ang.shape != (3,):
            raise ValueError(
                "position, linear_velocity, and angular_velocity must have shape (3,)."
            )
        if ori.shape != (4,):
            raise ValueError(
                f"orientation quaternion must have shape (4,), got {ori.shape}."
            )
        self.position = pos
        self.orientation = ori
        self.linear_velocity = vel
        self.angular_velocity = ang
        self.suspension = suspension
        self.drivetrain = drivetrain
        self.sticky_tire = sticky_tire


@final
class GroundVehicleCommand(StrictModule):
    """Driver control command for throttle, brake, steering, clutch, gear, and tank thrust."""

    __strict_contract__ = True

    throttle: Float[Scalar]
    brake: Float[Scalar]
    steer: Float[Scalar]
    clutch: Float[Scalar]
    gear_command: Int32[Scalar]
    tank_thrust: Float[Literal[2]]

    def __init__(
        self,
        *,
        throttle: ConvertibleToArray = 0.0,
        brake: ConvertibleToArray = 0.0,
        steer: ConvertibleToArray = 0.0,
        clutch: ConvertibleToArray = 0.0,
        gear_command: ArrayLike = -1,
        tank_thrust: ConvertibleToArray = (1.0, 1.0),
    ) -> None:
        thr = _as_scalar_float(throttle, "throttle")
        brk = _as_scalar_float(brake, "brake")
        st = _as_scalar_float(steer, "steer")
        cl = _as_scalar_float(clutch, "clutch")
        gear = _as_scalar_int32(gear_command, "gear_command")
        thrust = _as_real_float(tank_thrust, "tank_thrust")
        if thrust.shape != (2,):
            raise ValueError(f"tank_thrust must have shape (2,), got {thrust.shape}.")
        dtype = jnp.result_type(thr.dtype, brk.dtype, st.dtype, cl.dtype, thrust.dtype)
        self.throttle = thr.astype(dtype)
        self.brake = brk.astype(dtype)
        self.steer = st.astype(dtype)
        self.clutch = cl.astype(dtype)
        self.gear_command = gear
        self.tank_thrust = thrust.astype(dtype)


@final
class GroundVehicleEvidence(StrictModule, NonTrainableState):
    """Per-step multiphysics diagnostic evidence and combined validity report."""

    __strict_contract__ = True

    tire: TireForceEvaluation
    suspension: SuspensionEvaluation
    drivetrain: DrivetrainStepResult
    steering: SteeringEvaluation
    sticky_constraints: StickyTireConstraintRows
    sticky_impulse_norm: Float[WheelDim]
    quaternion_norm_error: Float[Scalar]
    kinetic_energy: Float[Scalar]
    validity: ValidityReport


@final
class GroundVehicleStepResult(StrictModule):
    """Candidate, atomically accepted vehicle state, status, and diagnostic evidence."""

    __strict_contract__ = True

    candidate_state: GroundVehicleState
    accepted_state: GroundVehicleState
    successful: Bool[Scalar]
    status: Int32[Scalar]
    evidence: GroundVehicleEvidence


@final
class GroundVehicleResetEvidence(StrictModule, NonTrainableState):
    """Reset evidence payload for ``PreparedGroundVehiclePlant``."""

    __strict_contract__ = True

    plant_id: Identifier = eqx.field(static=True)


def _compute_wheel_tire_frame(
    rot: Array,
    steer_angles: Array,
    camber_compliance: Array,
    toe_compliance: Array,
    contact_normal: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = rot.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-9, dtype=dtype)

    yaw = steer_angles + toe_compliance
    cy = jnp.cos(yaw)
    sy = jnp.sin(yaw)
    cc = jnp.cos(camber_compliance)
    sc = jnp.sin(camber_compliance)
    zeros = jnp.zeros_like(yaw)

    e_long_b = jnp.stack((cy, sy, zeros), axis=-1)
    e_lat_b = jnp.stack((-sy * cc, cy * cc, sc), axis=-1)
    rot_t = jnp.swapaxes(rot, -1, -2)
    w_long = jnp.matmul(e_long_b, rot_t, precision=_HIGHEST)
    w_lat = jnp.matmul(e_lat_b, rot_t, precision=_HIGHEST)

    t_long_raw = jnp.cross(w_lat, contact_normal)
    n_long = safe_norm(t_long_raw, axis=-1, keepdims=True)
    valid_long = n_long > eps
    t_long = jnp.where(
        valid_long,
        t_long_raw / domain_guard(valid_long, n_long, one),
        w_long,
    )
    t_lat_raw = jnp.cross(contact_normal, t_long)
    n_lat = safe_norm(t_lat_raw, axis=-1, keepdims=True)
    valid_lat = n_lat > eps
    t_lat = jnp.where(
        valid_lat,
        t_lat_raw / domain_guard(valid_lat, n_lat, one),
        w_lat,
    )

    n_dot_long = jnp.sum(contact_normal * w_long, axis=-1, keepdims=True)
    proj_n = contact_normal - n_dot_long * w_long
    proj_norm = safe_norm(proj_n, axis=-1, keepdims=True)
    proj_ok = proj_norm > eps
    unit_proj = proj_n / domain_guard(proj_ok, proj_norm, one)
    sin_camber = jnp.clip(jnp.sum(unit_proj * w_lat, axis=-1), -one, one)
    camber = jnp.where(proj_ok[:, 0], jnp.arcsin(sin_camber), zero)
    return t_long, t_lat, camber


def _implicit_gyroscopic_update(
    omega_world: Array,
    torque_world: Array,
    rot: Array,
    inertia_body: Array,
    dt: Array,
    problem_id: str,
    /,
) -> tuple[Array, Array]:
    rot_t = jnp.swapaxes(rot, -1, -2)
    omega_b = jnp.matmul(rot_t, omega_world, precision=_HIGHEST)
    tau_b = jnp.matmul(rot_t, torque_world, precision=_HIGHEST)
    ang_mom = jnp.matmul(inertia_body, omega_b, precision=_HIGHEST)
    jac = inertia_body + dt * (
        jnp.matmul(_skew(omega_b), inertia_body, precision=_HIGHEST) - _skew(ang_mom)
    )
    rhs = dt * (tau_b - jnp.cross(omega_b, ang_mom))
    d_omega_b, ok = _solve_dense_lu_with_status(jac, rhs, problem_id)
    omega_star_world = jnp.matmul(rot, omega_b + d_omega_b, precision=_HIGHEST)
    return omega_star_world, ok


def _project_sticky_tire_constraints(
    v_star: Array,
    omega_star: Array,
    rot: Array,
    mass: Array,
    inertia_body: Array,
    inv_inertia_body: Array,
    rows: StickyTireConstraintRows,
    dt: Array,
    problem_id: str,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = v_star.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    num_wheels = rows.active_long.shape[0]
    rot_t = jnp.swapaxes(rot, -1, -2)

    i_world = jnp.matmul(
        jnp.matmul(rot, inertia_body, precision=_HIGHEST), rot_t, precision=_HIGHEST
    )
    inv_i_world = jnp.matmul(
        jnp.matmul(rot, inv_inertia_body, precision=_HIGHEST), rot_t, precision=_HIGHEST
    )

    j_long = jnp.concatenate((rows.linear_long, rows.angular_long), axis=-1)
    j_lat = jnp.concatenate((rows.linear_lat, rows.angular_lat), axis=-1)
    j_all = jnp.concatenate((j_long, j_lat), axis=0)
    active_all = jnp.concatenate((rows.active_long, rows.active_lat), axis=0)
    damp_all = jnp.concatenate((rows.damping_long, rows.damping_lat), axis=0)
    v_targ_all = jnp.concatenate(
        (rows.target_velocity_long, rows.target_velocity_lat), axis=0
    )

    j_act = jnp.where(active_all[:, None], j_all, zero)
    safe_damp_dt = domain_guard(active_all & (damp_all * dt > zero), damp_all * dt, one)
    # Equilibrate by chassis mass so primal and dual KKT blocks are O(1).
    c_hat = jnp.where(active_all, mass / safe_damp_dt, one)
    v_rhs = jnp.where(active_all, v_targ_all, zero)

    m_hat = jnp.zeros((6, 6), dtype=dtype)
    m_hat = m_hat.at[:3, :3].set(jnp.eye(3, dtype=dtype))
    m_hat = m_hat.at[3:, 3:].set(i_world / mass)

    u_star = jnp.concatenate((v_star, omega_star), axis=0)
    top_kkt = jnp.concatenate((m_hat, -jnp.swapaxes(j_act, -1, -2)), axis=1)
    bot_kkt = jnp.concatenate((j_act, jnp.diag(c_hat)), axis=1)
    kkt_mat = jnp.concatenate((top_kkt, bot_kkt), axis=0)
    kkt_rhs = jnp.concatenate(
        (jnp.matmul(m_hat, u_star, precision=_HIGHEST), v_rhs), axis=0
    )

    sol, ok = _solve_dense_lu_with_status(kkt_mat, kkt_rhs, problem_id)
    lam_raw = mass * sol[6:]
    lam_long = jnp.where(rows.active_long, lam_raw[:num_wheels], zero)
    lam_lat = jnp.where(rows.active_lat, lam_raw[num_wheels:], zero)

    lam_pair = jnp.stack((lam_long, lam_lat), axis=-1)
    lam_norm = safe_norm(lam_pair, axis=-1)
    over_cone = lam_norm > rows.max_impulse
    safe_ln = domain_guard(over_cone & (lam_norm > eps), lam_norm, one)
    scale = jnp.where(over_cone, rows.max_impulse / safe_ln, one)
    lam_clamped_long = lam_long * scale
    lam_clamped_lat = lam_lat * scale
    lam_clamped_all = jnp.concatenate((lam_clamped_long, lam_clamped_lat), axis=0)

    gen_impulse = jnp.matmul(
        jnp.swapaxes(j_act, -1, -2), lam_clamped_all, precision=_HIGHEST
    )
    dv = gen_impulse[:3] / mass
    domega = jnp.matmul(inv_i_world, gen_impulse[3:], precision=_HIGHEST)
    v_next = jnp.where(ok, v_star + dv, v_star)
    omega_next = jnp.where(ok, omega_star + domega, omega_star)
    impulse_norm = lam_norm * scale
    return v_next, omega_next, impulse_norm, ok


def _project_bump_stop_constraints(
    v_curr: Array,
    omega_curr: Array,
    rot: Array,
    mass: Array,
    inv_inertia_body: Array,
    rows: BumpStopConstraintRows,
    dt: Array,
    /,
) -> tuple[Array, Array]:
    dtype = v_curr.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    baumgarte = jnp.asarray(0.2, dtype=dtype)

    rot_t = jnp.swapaxes(rot, -1, -2)
    inv_i_world = jnp.matmul(
        jnp.matmul(rot, inv_inertia_body, precision=_HIGHEST), rot_t, precision=_HIGHEST
    )
    safe_dt = domain_guard(dt > zero, dt, one)
    num_wheels = rows.active.shape[0]

    v_out = v_curr
    w_out = omega_curr
    for idx in range(num_wheels):
        active = rows.active[idx]
        lin = rows.linear[idx]
        ang = rows.angular[idx]
        err = rows.geometric_error[idx]
        rest = rows.restitution[idx]

        v_n = jnp.sum(lin * v_out) + jnp.sum(ang * w_out)
        inv_i_ang = jnp.matmul(inv_i_world, ang, precision=_HIGHEST)
        eff_inv_mass = jnp.sum(lin * lin) / mass + jnp.sum(ang * inv_i_ang)
        target_vn = (
            jnp.maximum(-rest * v_n, zero) + baumgarte * jnp.maximum(-err, zero) / safe_dt
        )
        raw_imp = (target_vn - v_n) / (eff_inv_mass + eps)
        imp = jnp.where(active, jnp.maximum(raw_imp, zero), zero)
        v_out = v_out + (imp / mass) * lin
        w_out = w_out + imp * inv_i_ang
    return v_out, w_out


def _validate_command(
    command: GroundVehicleCommand, /
) -> tuple[Array, GroundVehicleCommand]:
    dtype = command.throttle.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    finite = (
        jnp.isfinite(command.throttle)
        & jnp.isfinite(command.brake)
        & jnp.isfinite(command.steer)
        & jnp.isfinite(command.clutch)
        & jnp.all(jnp.isfinite(command.tank_thrust))
    )
    in_range = (
        (command.throttle >= zero)
        & (command.throttle <= one)
        & (command.brake >= zero)
        & (command.brake <= one)
        & (command.steer >= -one)
        & (command.steer <= one)
        & (command.clutch >= zero)
        & (command.clutch <= one)
        & jnp.all((command.tank_thrust >= -one) & (command.tank_thrust <= one))
    )
    valid = finite & in_range
    safe_cmd = GroundVehicleCommand(
        throttle=jnp.where(valid, command.throttle, zero),
        brake=jnp.where(valid, command.brake, zero),
        steer=jnp.where(valid, command.steer, zero),
        clutch=jnp.where(valid, command.clutch, zero),
        gear_command=command.gear_command,
        tank_thrust=jnp.where(valid, command.tank_thrust, jnp.ones((2,), dtype=dtype)),
    )
    return valid, safe_cmd


def _default_chassis_watch_specs() -> tuple[RegimeWatchSpec, ...]:
    return (
        RegimeWatchSpec(
            "chassis.quaternion_norm_error",
            "Chassis orientation quaternion preserves unit norm.",
            "le",
            upper=1.0e-6,
            unit=ONE,
            severity="error",
            remediation="Verify SO(3) exponential-map quaternion integration.",
        ),
    )


def _integrate_chassis_substep(
    state: GroundVehicleState,
    rot: Array,
    q: Array,
    chassis: ChassisSpec,
    wheel_mois: Array,
    gravity: Array,
    susp_eval: SuspensionEvaluation,
    f_tire_world: Array,
    tau_tire_world: Array,
    sticky_rows: StickyTireConstraintRows,
    next_wheel_omega: Array,
    h: Array,
    plant_id: str,
    chassis_watch_specs: tuple[RegimeWatchSpec, ...],
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, ValidityReport]:
    dtype = state.position.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    mass = chassis.mass.astype(dtype)
    inertia_b = chassis.inertia_body.astype(dtype)
    inv_inertia_b = chassis.inverse_inertia_body.astype(dtype)
    speed = safe_norm(state.linear_velocity)
    f_aero = (
        -half
        * chassis.air_density.astype(dtype)
        * chassis.drag_area.astype(dtype)
        * speed
        * state.linear_velocity
    )
    f_total = (
        mass * gravity.astype(dtype)
        + f_aero
        + jnp.sum(susp_eval.suspension_force_world, axis=0)
        + jnp.sum(f_tire_world, axis=0)
    )
    tau_total = (
        susp_eval.anti_roll_torque_world
        + jnp.sum(susp_eval.suspension_torque_world, axis=0)
        + jnp.sum(tau_tire_world, axis=0)
    )

    v_star = state.linear_velocity + (h / mass) * f_total
    omega_star, gyro_ok = _implicit_gyroscopic_update(
        state.angular_velocity,
        tau_total,
        rot,
        inertia_b,
        h,
        f"vehicle-gyro:{plant_id}",
    )
    v_proj, omega_proj, sticky_imp_norm, sticky_ok = _project_sticky_tire_constraints(
        v_star,
        omega_star,
        rot,
        mass,
        inertia_b,
        inv_inertia_b,
        sticky_rows,
        h,
        f"vehicle-sticky:{plant_id}",
    )
    v_next, omega_next = _project_bump_stop_constraints(
        v_proj,
        omega_proj,
        rot,
        mass,
        inv_inertia_b,
        susp_eval.bump_stop_constraints,
        h,
    )
    pos_next = state.position + h * v_next
    q_next = _integrate_quaternion_expmap(q, omega_next, h)
    q_err = jnp.abs(safe_norm(q_next) - one)

    rot_next = quaternion_rotation_matrix(q_next).astype(dtype)
    omega_b_next = jnp.matmul(
        jnp.swapaxes(rot_next, -1, -2), omega_next, precision=_HIGHEST
    )
    ke_trans = half * mass * jnp.sum(v_next * v_next)
    ke_rot = half * jnp.sum(
        omega_b_next * jnp.matmul(inertia_b, omega_b_next, precision=_HIGHEST)
    )
    ke_wheels = half * jnp.sum(
        wheel_mois.astype(dtype) * next_wheel_omega * next_wheel_omega
    )
    ke_total = ke_trans + ke_rot + ke_wheels

    chassis_finite = (
        jnp.all(jnp.isfinite(pos_next))
        & jnp.all(jnp.isfinite(q_next))
        & jnp.all(jnp.isfinite(v_next))
        & jnp.all(jnp.isfinite(omega_next))
        & jnp.isfinite(ke_total)
    )
    q_ok = q_err <= jnp.asarray(1.0e-6, dtype=dtype)
    c_reasons = reason_bits_where(chassis_finite, AdmissibilityReason.NONFINITE)
    c_reasons = c_reasons | reason_bits_where(q_ok, _CHASSIS_REASON_QUAT_NORM)
    c_reasons = c_reasons | reason_bits_where(gyro_ok, _CHASSIS_REASON_GYRO_SOLVE)
    c_reasons = c_reasons | reason_bits_where(sticky_ok, _CHASSIS_REASON_STICKY_SOLVE)
    c_margin = jnp.where(
        chassis_finite & q_ok & gyro_ok & sticky_ok,
        jnp.asarray(1.0e-6, dtype=dtype) - q_err,
        jnp.asarray(-1.0, dtype=dtype),
    )
    chassis_validity = ValidityReport(
        f"chassis:{plant_id}",
        (evaluate_regime_watch(chassis_watch_specs[0], q_err),),
        AdmissibilityHeader(
            c_margin,
            c_reasons,
            f"chassis:{plant_id}",
            f"chassis-step:{plant_id}",
        ),
        declared_assumptions=(
            "6-DOF rigid chassis with implicit gyroscopic Euler update and SO(3) exp-map",
            "Saddle-point KKT sticky-tire velocity projection with Coulomb impulse cone",
        ),
        prepared_checks_passed=True,
    )
    return (
        pos_next,
        q_next,
        v_next,
        omega_next,
        sticky_imp_norm,
        q_err,
        ke_total,
        gyro_ok & sticky_ok,
        chassis_validity,
    )


def _road_surface_identity(surface: RoadSurface, /) -> str:
    if isinstance(surface, (PlanarRoadSurface, HeightFieldRoadSurface)):
        return surface.surface_id
    if isinstance(surface, types.FunctionType):
        return f"{surface.__module__}.{surface.__qualname__}"
    return f"{type(surface).__module__}.{type(surface).__qualname__}"


def _compute_drive_mask(
    diff: DifferentialParameters,
    command: GroundVehicleCommand,
    is_brake: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    match diff.kind:
        case "direct":
            driven_mask = diff.direct_drive_max_torques.astype(dtype) > zero
            drive_engaged = command.throttle.astype(dtype) > zero
        case "open" | "limited-slip" | "locked" | "multi-wheel" | "tracked-tank":
            driven_mask = jnp.abs(diff.torque_ratios.astype(dtype)) > zero
            drive_engaged = (command.throttle.astype(dtype) > zero) & (
                command.clutch.astype(dtype) < one
            )
        case _ as unreachable:
            assert_never(unreachable)
    return drive_engaged & (~is_brake) & driven_mask


def _merge_substep_evidence(
    prev: GroundVehicleEvidence,
    curr: GroundVehicleEvidence,
    /,
) -> GroundVehicleEvidence:
    prev_val = prev.validity
    curr_val = curr.validity
    prev_adm = prev_val.admissibility
    curr_adm = curr_val.admissibility
    merged_adm = AdmissibilityHeader(
        jnp.minimum(prev_adm.margin, curr_adm.margin),
        prev_adm.reason_bits | curr_adm.reason_bits,
        curr_adm.model_id,
        curr_adm.evidence_id,
    )
    merged_watches = tuple(
        RegimeWatchEvaluation(
            w_curr.spec,
            jnp.where(
                w_curr.margin <= w_prev.margin,
                w_curr.observed_value,
                w_prev.observed_value,
            ),
            jnp.minimum(w_prev.margin, w_curr.margin),
            w_prev.within_regime & w_curr.within_regime,
            w_prev.finite & w_curr.finite,
        )
        for w_prev, w_curr in zip(prev_val.watches, curr_val.watches, strict=True)
    )
    merged_validity = ValidityReport(
        curr_val.model_id,
        merged_watches,
        merged_adm,
        declared_assumptions=curr_val.declared_assumptions,
        neglected_terms=curr_val.neglected_terms,
        prepared_checks_passed=(
            prev_val.prepared_checks_passed and curr_val.prepared_checks_passed
        ),
    )
    return GroundVehicleEvidence(
        tire=curr.tire,
        suspension=curr.suspension,
        drivetrain=curr.drivetrain,
        steering=curr.steering,
        sticky_constraints=curr.sticky_constraints,
        sticky_impulse_norm=curr.sticky_impulse_norm,
        quaternion_norm_error=curr.quaternion_norm_error,
        kinetic_energy=curr.kinetic_energy,
        validity=merged_validity,
    )


@final
class PreparedGroundVehiclePlant(AbstractDiscretePlant, NonTrainableState):
    """Prepared differentiable 6-DOF ground vehicle ``AbstractDiscretePlant``."""

    __strict_contract__ = True

    chassis: ChassisSpec
    wheels: WheelGeometrySpec
    tire: PreparedMichiganTire
    suspension: PreparedSuspension
    drivetrain: PreparedDrivetrain
    steering: PreparedAckermannSteering
    road_surface: RoadSurface
    default_parameters: GroundVehicleParameters
    initial_template: GroundVehicleState
    state_schema: ArrayPyTreeSchema
    control_schema: ArrayPyTreeSchema | None
    parameter_schema: ArrayPyTreeSchema
    reset_fallback: GroundVehicleState
    semantic_provenance: SemanticProvenance
    numeric_revision: NumericRevision
    execution_signature: ExecutableSignature
    substeps: int = eqx.field(static=True)
    chassis_watch_specs: tuple[RegimeWatchSpec, ...] = eqx.field(static=True)
    require_finite_state: bool = eqx.field(static=True)
    require_finite_controls: bool = eqx.field(static=True)
    require_finite_parameters: bool = eqx.field(static=True)
    plant_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        chassis: ChassisSpec,
        wheels: WheelGeometrySpec,
        tire: PreparedMichiganTire,
        suspension: PreparedSuspension,
        drivetrain: PreparedDrivetrain,
        steering: PreparedAckermannSteering,
        road_surface: RoadSurface,
        default_parameters: GroundVehicleParameters,
        initial_template: GroundVehicleState,
        *,
        substeps: int = 4,
        plant_id: str | None = None,
    ) -> None:
        substeps_ = positive_integer(substeps, "substeps")
        cmd_template = GroundVehicleCommand()
        state_schema = ArrayPyTreeSchema.from_tree(initial_template, case_ndim=0)
        control_schema = ArrayPyTreeSchema.from_tree(cmd_template, case_ndim=0)
        parameter_schema = ArrayPyTreeSchema.from_tree(default_parameters, case_ndim=0)

        semantic = SemanticProvenance(
            {
                "kind": "ground-vehicle-discrete-plant",
                "wheel_count": wheels.wheel_count,
                "differential_kind": drivetrain.differential.kind,
                "substeps": substeps_,
                "state_schema": state_schema.content_id,
                "control_schema": control_schema.content_id,
                "parameter_schema": parameter_schema.content_id,
            }
        )
        surface_id = _road_surface_identity(road_surface)
        numeric = NumericRevision(
            semantic,
            {
                "chassis": chassis.spec_id,
                "wheels": wheels.spec_id,
                "tire": tire.plan_id,
                "suspension": suspension.plan_id,
                "drivetrain": drivetrain.plan_id,
                "steering": steering.plan_id,
                "road_surface": surface_id,
                "initial_state": initial_template,
                "default_parameters": default_parameters,
            },
        )
        dtype = np.dtype(initial_template.position.dtype)
        signature = ExecutableSignature(
            shapes={
                "position": tuple(initial_template.position.shape),
                "orientation": tuple(initial_template.orientation.shape),
                "wheel_omega": tuple(initial_template.drivetrain.wheel_omega.shape),
                "gear_ratios": tuple(default_parameters.gear_ratios.shape),
            },
            dtypes={"mechanics": dtype, "gear_index": np.dtype(np.int32)},
            space_ids={"tire": tire.plan_id, "drivetrain": drivetrain.plan_id},
            topology_ids={"chassis": chassis.spec_id, "wheels": wheels.spec_id},
            capacities={"wheel_count": wheels.wheel_count, "substeps": substeps_},
            algorithm_facts={
                "differential_kind": drivetrain.differential.kind,
                "limit_expansion_velocity": suspension.limit_expansion_velocity,
            },
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "prepared-ground-vehicle-plant",
                "semantic": semantic.semantic_id,
                "numeric": numeric.revision_id,
                "execution": signature.signature_id,
            }
        )
        self.chassis = chassis
        self.wheels = wheels
        self.tire = tire
        self.suspension = suspension
        self.drivetrain = drivetrain
        self.steering = steering
        self.road_surface = road_surface
        self.default_parameters = default_parameters
        self.initial_template = initial_template
        self.state_schema = state_schema
        self.control_schema = control_schema
        self.parameter_schema = parameter_schema
        self.reset_fallback = initial_template
        self.semantic_provenance = semantic
        self.numeric_revision = numeric
        self.execution_signature = signature
        self.substeps = substeps_
        self.chassis_watch_specs = _default_chassis_watch_specs()
        self.require_finite_state = True
        self.require_finite_controls = True
        self.require_finite_parameters = True
        self.plant_id = (
            generated_id
            if plant_id is None
            else canonical_identifier(plant_id, "plant_id")
        )

    def initial_state(
        self,
        *,
        position: ConvertibleToArray | None = None,
        orientation: ConvertibleToArray = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        angular_velocity: ConvertibleToArray = (0.0, 0.0, 0.0),
        wheel_omega: ConvertibleToArray | None = None,
        engine_omega: float = 120.0,
        gear: int = 2,
        road_surface: RoadSurface | None = None,
    ) -> GroundVehicleState:
        """Build a settled initial ``GroundVehicleState`` aligned with the road surface."""
        dtype = jnp.dtype(jnp.float64)
        ori = _normalize_quaternion(
            _as_real_float(orientation, "orientation").astype(dtype)
        )
        rot = quaternion_rotation_matrix(ori).astype(dtype)
        vel = _as_real_float(linear_velocity, "linear_velocity").astype(dtype)
        ang = _as_real_float(angular_velocity, "angular_velocity").astype(dtype)

        surface = self.road_surface if road_surface is None else road_surface

        if position is None:
            probe_origins = jnp.broadcast_to(
                jnp.asarray((0.0, 0.0, 1.0e5), dtype=dtype)[None, :],
                (self.wheels.wheel_count, 3),
            )
            probe_dirs = jnp.broadcast_to(
                jnp.asarray((0.0, 0.0, -1.0), dtype=dtype)[None, :],
                (self.wheels.wheel_count, 3),
            )
            probe_max = jnp.full(
                (self.wheels.wheel_count,), jnp.asarray(2.0e5, dtype=dtype), dtype=dtype
            )
            probe_hit, _, probe_pt, _, _ = query_road_surface(
                surface, probe_origins, probe_dirs, probe_max
            )
            z_road = jnp.where(
                jnp.asarray(probe_hit, dtype=jnp.bool_)[0],
                probe_pt[0, 2].astype(dtype),
                jnp.asarray(0.0, dtype=dtype),
            )
            g_mag = safe_norm(self.default_parameters.gravity.astype(dtype))
            eq_jounce = jnp.clip(
                self.suspension.parameters.sprung_mass.astype(dtype)
                * g_mag
                / self.suspension.parameters.stiffness.astype(dtype),
                jnp.asarray(0.0, dtype=dtype),
                self.suspension.parameters.max_travel.astype(dtype),
            )
            mean_attach_z = jnp.mean(self.wheels.attachment_positions[:, 2].astype(dtype))
            mean_reach = jnp.mean(
                self.suspension.parameters.max_travel.astype(dtype)
                + self.wheels.radii.astype(dtype)
                - eq_jounce
            )
            pos = (
                jnp.asarray((0.0, 0.0, 0.0), dtype=dtype)
                .at[2]
                .set(z_road + mean_reach - mean_attach_z)
            )
        else:
            pos = _as_real_float(position, "position").astype(dtype)

        attach_rel = jnp.matmul(
            self.wheels.attachment_positions.astype(dtype),
            jnp.swapaxes(rot, -1, -2),
            precision=_HIGHEST,
        )
        origins = pos[None, :] + attach_rel
        dirs = jnp.matmul(
            self.wheels.suspension_travel_dirs.astype(dtype),
            jnp.swapaxes(rot, -1, -2),
            precision=_HIGHEST,
        )
        max_travel = self.suspension.parameters.max_travel.astype(dtype)
        max_dist = max_travel + self.wheels.radii.astype(dtype)
        hit, dist, _, normal, _ = query_road_surface(surface, origins, dirs, max_dist)
        susp_dot_n = jnp.sum(dirs * normal, axis=-1)
        raw_jounce = max_dist - dist
        eff_hit = hit & (susp_dot_n < jnp.asarray(-1.0e-9, dtype=dtype))
        jounce = jnp.where(
            eff_hit,
            jnp.clip(raw_jounce, jnp.asarray(0.0, dtype=dtype), max_travel),
            jnp.asarray(0.0, dtype=dtype),
        )
        separation = jnp.where(
            eff_hit & (raw_jounce > max_travel),
            -(raw_jounce - max_travel) * (-susp_dot_n),
            jnp.where(
                eff_hit & (raw_jounce >= jnp.asarray(0.0, dtype=dtype)),
                jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
            ),
        )
        grounded = eff_hit & (separation <= jnp.asarray(0.0, dtype=dtype))
        susp_state = SuspensionState(
            jounce=jounce,
            jounce_speed=jnp.zeros((self.wheels.wheel_count,), dtype=dtype),
            separation=separation,
            grounded=grounded,
        )

        if wheel_omega is None:
            fwd_speed = jnp.sum(vel * rot[:, 0])
            init_wheel_omega = fwd_speed / self.wheels.radii.astype(dtype)
        else:
            init_wheel_omega = _as_real_float(wheel_omega, "wheel_omega").astype(dtype)

        dt_state = DrivetrainState.initial(
            self.wheels.wheel_count,
            wheel_omega=init_wheel_omega,
            engine_omega=engine_omega,
            gear=gear,
            dtype=dtype,
        )
        sticky_state = StickyTireState.zeros(self.wheels.wheel_count, dtype=dtype)
        return GroundVehicleState(
            position=pos,
            orientation=ori,
            linear_velocity=vel,
            angular_velocity=ang,
            suspension=susp_state,
            drivetrain=dt_state,
            sticky_tire=sticky_state,
        )

    def bind_parameters(
        self, values: GroundVehicleParameters | None = None, /
    ) -> PlantParameters:
        """Bind dynamic parameters to this plant's schema and numeric revision."""
        resolved = self.default_parameters if values is None else values
        if not isinstance(resolved, GroundVehicleParameters):
            raise TypeError("values must be GroundVehicleParameters or None.")
        self.parameter_schema.validate(resolved)
        return PlantParameters(
            resolved, self.parameter_schema.schema_id, self.numeric_revision
        )

    def _substep(
        self,
        state: GroundVehicleState,
        command: GroundVehicleCommand,
        params: GroundVehicleParameters,
        road_surface: RoadSurface,
        h: Array,
        /,
    ) -> tuple[GroundVehicleState, Array, GroundVehicleEvidence]:
        dtype = state.position.dtype
        zero = jnp.asarray(0.0, dtype=dtype)

        q = _normalize_quaternion(state.orientation)
        rot = quaternion_rotation_matrix(q).astype(dtype)
        v_chassis_long = jnp.sum(state.linear_velocity * rot[:, 0])

        steer_eval = self.steering.evaluate(command.steer, v_chassis_long)
        susp_eval = self.suspension.evaluate(
            state.suspension,
            state.position,
            rot,
            state.linear_velocity,
            state.angular_velocity,
            self.wheels.attachment_positions,
            self.wheels.suspension_travel_dirs,
            self.wheels.radii,
            self.wheels.masses,
            road_surface,
            params.gravity,
            h,
            parameters=params.suspension,
        )
        t_long, t_lat, camber = _compute_wheel_tire_frame(
            rot,
            steer_eval.wheel_steer_angles,
            susp_eval.compliance.camber,
            susp_eval.compliance.toe,
            susp_eval.contact_normal_world,
        )
        rot_t = jnp.swapaxes(rot, -1, -2)
        tire_off_world = jnp.matmul(
            susp_eval.compliance.tire_force_app_offset, rot_t, precision=_HIGHEST
        )
        r_tire = (
            susp_eval.contact_point_world - state.position[None, :]
        ) + tire_off_world
        v_patch = state.linear_velocity[None, :] + jnp.cross(
            state.angular_velocity[None, :], r_tire
        )
        v_long = jnp.sum(v_patch * t_long, axis=-1)
        v_lat = jnp.sum(v_patch * t_lat, axis=-1)

        brake_mag = command.brake.astype(dtype) * self.wheels.max_brake_torques.astype(
            dtype
        )
        is_brake = brake_mag > zero
        is_drive = _compute_drive_mask(
            self.drivetrain.differential, command, is_brake, dtype
        )

        raw_kappa, raw_alpha = self.tire.compute_slips(
            v_long,
            v_lat,
            state.drivetrain.wheel_omega,
            self.wheels.radii,
            is_drive_applied=is_drive,
            is_brake_applied=is_brake,
            parameters=params.tire,
        )
        sticky_next = self.tire.update_sticky_state(
            state.sticky_tire,
            v_long,
            v_lat,
            state.drivetrain.wheel_omega,
            self.wheels.radii,
            susp_eval.normal_force,
            susp_eval.surface_friction,
            is_drive_applied=is_drive,
            is_brake_applied=is_brake,
            dt=h,
        )
        eff_kappa = jnp.where(sticky_next.active_long, zero, raw_kappa)
        eff_alpha = jnp.where(sticky_next.active_lat, zero, raw_alpha)

        tire_eval = self.tire.evaluate_forces(
            eff_kappa,
            eff_alpha,
            camber,
            susp_eval.normal_force,
            susp_eval.surface_friction,
            self.wheels.radii,
            grounded=susp_eval.state.grounded,
            parameters=params.tire,
        )
        sticky_rows = self.tire.build_sticky_constraints(
            sticky_next,
            t_long,
            t_lat,
            r_tire,
            tire_eval.filtered_load,
            tire_eval.effective_friction,
            h,
        )

        f_tire_world = (
            tire_eval.longitudinal_force[:, None] * t_long
            + tire_eval.lateral_force[:, None] * t_lat
        )
        tau_tire_world = (
            jnp.cross(r_tire, f_tire_world)
            + tire_eval.aligning_moment[:, None] * susp_eval.contact_normal_world
        )

        dt_res = self.drivetrain.step(
            state.drivetrain,
            command.throttle,
            brake_mag,
            command.clutch,
            command.gear_command,
            tire_eval.wheel_torque,
            self.wheels.mois,
            self.wheels.damping_rates,
            self.wheels.radii,
            h,
            tank_thrust=command.tank_thrust,
            gear_ratios=params.gear_ratios,
            final_ratio=params.final_ratio,
        )

        (
            pos_next,
            q_next,
            v_next,
            omega_next,
            sticky_imp_norm,
            q_err,
            ke_total,
            chassis_ok,
            chassis_validity,
        ) = _integrate_chassis_substep(
            state,
            rot,
            q,
            self.chassis,
            self.wheels.mois,
            params.gravity,
            susp_eval,
            f_tire_world,
            tau_tire_world,
            sticky_rows,
            dt_res.state.wheel_omega,
            h,
            self.plant_id,
            self.chassis_watch_specs,
        )
        combined_validity = combine_validity_reports(
            (
                tire_eval.validity,
                susp_eval.validity,
                dt_res.validity,
                steer_eval.validity,
                chassis_validity,
            ),
            f"ground-vehicle:{self.plant_id}",
        )
        next_state = GroundVehicleState(
            position=pos_next,
            orientation=q_next,
            linear_velocity=v_next,
            angular_velocity=omega_next,
            suspension=susp_eval.state,
            drivetrain=dt_res.state,
            sticky_tire=sticky_next,
        )
        evidence = GroundVehicleEvidence(
            tire=tire_eval,
            suspension=susp_eval,
            drivetrain=dt_res,
            steering=steer_eval,
            sticky_constraints=sticky_rows,
            sticky_impulse_norm=sticky_imp_norm,
            quaternion_norm_error=q_err,
            kinetic_energy=ke_total,
            validity=combined_validity,
        )
        step_ok = (
            chassis_ok
            & dt_res.linear_solve_successful
            & combined_validity.admissibility.globally_eligible
            & combined_validity.finite
            & tree_allfinite(next_state)
        )
        return next_state, step_ok, evidence

    @checked
    def step_vehicle(
        self,
        state: GroundVehicleState,
        command: GroundVehicleCommand,
        dt: ConvertibleToArray,
        /,
        *,
        parameters: GroundVehicleParameters | None = None,
        road_surface: RoadSurface | None = None,
    ) -> GroundVehicleStepResult:
        """Advance vehicle over ``dt`` with ``substeps`` via ``lax.fori_loop`` and atomic rollback."""
        dtype = state.position.dtype
        zero = jnp.asarray(0.0, dtype=dtype)

        dt_raw = _as_scalar_float(dt, "dt").astype(dtype)
        dt_valid = jnp.isfinite(dt_raw) & (dt_raw > zero)
        safe_dt = jnp.where(dt_valid, dt_raw, jnp.asarray(1.0e-3, dtype=dtype))
        h = safe_dt / jnp.asarray(float(self.substeps), dtype=dtype)

        params = self.default_parameters if parameters is None else parameters
        surface = self.road_surface if road_surface is None else road_surface

        state_finite = tree_allfinite(state)
        params_finite = tree_allfinite(params)
        cmd_valid, safe_cmd = _validate_command(command)

        safe_state = jax.tree.map(
            lambda leaf, fb: jnp.where(state_finite, leaf, fb.astype(leaf.dtype)),
            state,
            self.initial_template,
        )
        safe_params = jax.tree.map(
            lambda leaf, fb: jnp.where(params_finite, leaf, fb.astype(leaf.dtype)),
            params,
            self.default_parameters,
        )

        s0, ok0, ev0 = self._substep(safe_state, safe_cmd, safe_params, surface, h)
        if self.substeps > 1:

            def _advance_body(
                _idx: int,
                carry: tuple[GroundVehicleState, Array, GroundVehicleEvidence],
            ) -> tuple[GroundVehicleState, Array, GroundVehicleEvidence]:
                curr_s, curr_ok, curr_ev = carry
                nxt_s, nxt_ok, nxt_ev = self._substep(
                    curr_s, safe_cmd, safe_params, surface, h
                )
                return nxt_s, curr_ok & nxt_ok, _merge_substep_evidence(curr_ev, nxt_ev)

            candidate_state, all_substeps_ok, evidence = jax.lax.fori_loop(
                1,
                self.substeps,
                _advance_body,
                (s0, ok0, ev0),
            )
        else:
            candidate_state, all_substeps_ok, evidence = s0, ok0, ev0

        candidate_finite = tree_allfinite(candidate_state)
        admissible = (
            all_substeps_ok
            & evidence.validity.admissibility.globally_eligible
            & evidence.validity.finite
        )
        successful = (
            state_finite
            & cmd_valid
            & params_finite
            & dt_valid
            & candidate_finite
            & admissible
        )

        status = jnp.where(
            ~state_finite | ~candidate_finite,
            jnp.asarray(_PLANT_STATUS_NONFINITE_STATE, dtype=jnp.int32),
            jnp.where(
                ~cmd_valid,
                jnp.asarray(_PLANT_STATUS_INVALID_COMMAND, dtype=jnp.int32),
                jnp.where(
                    ~params_finite | ~dt_valid,
                    jnp.asarray(_PLANT_STATUS_INVALID_PARAMETERS, dtype=jnp.int32),
                    jnp.where(
                        admissible,
                        jnp.asarray(_PLANT_STATUS_OK, dtype=jnp.int32),
                        jnp.asarray(_PLANT_STATUS_SOLVER_FAILURE, dtype=jnp.int32),
                    ),
                ),
            ),
        )
        accepted_state = jax.tree.map(
            lambda cand, prev: jnp.where(successful, cand, prev),
            candidate_state,
            state,
        )
        return GroundVehicleStepResult(
            candidate_state=candidate_state,
            accepted_state=accepted_state,
            successful=successful,
            status=status,
            evidence=evidence,
        )

    def propose_reset(
        self,
        keys: Array,
        parameters: PyTree[Any],
        /,
        *,
        case_shape: tuple[int, ...],
        initial_time: Array,
    ) -> PlantProposal:
        """Propose a canonical settled vehicle state for ``AbstractDiscretePlant.reset``."""
        del keys, parameters, initial_time
        if case_shape != ():
            raise ValueError(
                "PreparedGroundVehiclePlant.propose_reset supports scalar case_shape=()."
            )
        return PlantProposal(
            candidate_payload=self.initial_template,
            accepted_payload=self.initial_template,
            attempted=jnp.asarray(True, dtype=jnp.bool_),
            successful=jnp.asarray(True, dtype=jnp.bool_),
            status=jnp.asarray(0, dtype=jnp.int32),
            backend_status=jnp.asarray(0, dtype=jnp.int32),
            evidence=GroundVehicleResetEvidence(self.plant_id),
        )

    def propose_step(
        self,
        context: PlantStepContext,
        source: PyTree[Any],
        commands: PyTree[Any] | None,
        parameters: PyTree[Any],
        keys: Array,
        /,
    ) -> PlantProposal:
        """Execute one substepped vehicle transition for ``AbstractDiscretePlant.step``."""
        del keys
        if not isinstance(source, GroundVehicleState):
            raise TypeError("source payload must be a GroundVehicleState.")
        if not isinstance(parameters, GroundVehicleParameters):
            raise TypeError("parameters must be GroundVehicleParameters.")
        cmd = GroundVehicleCommand() if commands is None else commands
        if not isinstance(cmd, GroundVehicleCommand):
            raise TypeError("commands must be GroundVehicleCommand or None.")
        dt = context.duration.astype(source.position.dtype)
        result = self.step_vehicle(source, cmd, dt, parameters=parameters)
        return PlantProposal(
            candidate_payload=result.candidate_state,
            accepted_payload=result.accepted_state,
            attempted=jnp.asarray(True, dtype=jnp.bool_),
            successful=result.successful,
            status=result.status,
            backend_status=result.status,
            evidence=result.evidence,
        )


@final
class GroundVehiclePlan(StrictModule, NonTrainableState):
    """Host-validated plan composing a complete 6-DOF differentiable ground vehicle."""

    __strict_contract__ = True

    chassis: ChassisSpec
    wheels: WheelGeometrySpec
    tire: MichiganTirePlan
    suspension: SuspensionPlan
    drivetrain: DrivetrainPlan
    steering: AckermannSteeringPlan
    road_surface: RoadSurface
    gravity: Float64[Literal[3]]
    substeps: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        chassis: ChassisSpec,
        wheels: WheelGeometrySpec,
        tire: MichiganTirePlan,
        suspension: SuspensionPlan,
        drivetrain: DrivetrainPlan,
        steering: AckermannSteeringPlan,
        road_surface: RoadSurface | None = None,
        gravity: ConvertibleToArray = (0.0, 0.0, -9.80665),
        substeps: int = 4,
        plan_id: str | None = None,
    ) -> None:
        count = wheels.wheel_count
        if (
            suspension.wheel_count != count
            or drivetrain.wheel_count != count
            or steering.wheel_count != count
        ):
            raise ValueError(
                "wheels, suspension, drivetrain, and steering must agree on wheel_count; "
                f"got ({count}, {suspension.wheel_count}, {drivetrain.wheel_count}, "
                f"{steering.wheel_count})."
            )
        grav_np = np.asarray(gravity, dtype=np.float64)
        if grav_np.shape != (3,) or not np.all(np.isfinite(grav_np)):
            raise ValueError("gravity must be a finite 3-vector.")
        substeps_ = positive_integer(substeps, "substeps")
        surface = PlanarRoadSurface() if road_surface is None else road_surface
        surface_id = _road_surface_identity(surface)
        generated_id = canonical_fingerprint(
            {
                "kind": "ground-vehicle-plan",
                "chassis": chassis.spec_id,
                "wheels": wheels.spec_id,
                "tire": tire.plan_id,
                "suspension": suspension.plan_id,
                "drivetrain": drivetrain.plan_id,
                "steering": steering.plan_id,
                "road_surface": surface_id,
                "gravity": grav_np,
                "substeps": substeps_,
            }
        )
        self.chassis = chassis
        self.wheels = wheels
        self.tire = tire
        self.suspension = suspension
        self.drivetrain = drivetrain
        self.steering = steering
        self.road_surface = surface
        self.gravity = jnp.asarray(grav_np, dtype=jnp.float64)
        self.substeps = substeps_
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    @classmethod
    def passenger_sedan(
        cls,
        *,
        differential_kind: DifferentialKind = "open",
        road_surface: RoadSurface | None = None,
        substeps: int = 4,
        mass: float = 1500.0,
        wheelbase: float = 2.8,
        track_width: float = 1.5,
        wheel_radius: float = 0.34,
        tire_parameters: MichiganTireParameters | None = None,
        sticky_parameters: StickyTireParameters | None = None,
        suspension_stiffness: float = 28000.0,
        suspension_damping: float = 3500.0,
        suspension_max_travel: float = 0.28,
        anti_roll_stiffness: float = 8000.0,
        limit_expansion_velocity: bool = True,
        max_steer_angle: float = 0.55,
    ) -> GroundVehiclePlan:
        """Build a realistic 4-wheel passenger sedan plan (FL=0, FR=1, RL=2, RR=3)."""
        half_l = 0.5 * positive_finite_float(wheelbase, "wheelbase")
        half_w = 0.5 * positive_finite_float(track_width, "track_width")
        r_w = positive_finite_float(wheel_radius, "wheel_radius")
        m_val = positive_finite_float(mass, "mass")
        attachments = (
            (half_l, half_w, -0.05),
            (half_l, -half_w, -0.05),
            (-half_l, half_w, -0.05),
            (-half_l, -half_w, -0.05),
        )
        chassis = ChassisSpec(
            mass=m_val,
            inertia_body=(
                (0.38 * m_val, 0.0, 0.0),
                (0.0, 1.6 * m_val, 0.0),
                (0.0, 0.0, 1.75 * m_val),
            ),
        )
        wheels = WheelGeometrySpec(
            attachment_positions=attachments,
            radii=(r_w, r_w, r_w, r_w),
            masses=(20.0, 20.0, 20.0, 20.0),
            mois=(1.2, 1.2, 1.2, 1.2),
            damping_rates=(0.25, 0.25, 0.25, 0.25),
            max_brake_torques=(3200.0, 3200.0, 2400.0, 2400.0),
        )
        tire_plan = MichiganTirePlan(
            parameters=tire_parameters,
            sticky=sticky_parameters,
        )
        sprung = 0.25 * m_val
        susp_params = SuspensionParameters(
            stiffness=(suspension_stiffness,) * 4,
            damping=(suspension_damping,) * 4,
            max_travel=(suspension_max_travel,) * 4,
            sprung_mass=(sprung,) * 4,
        )
        susp_plan = SuspensionPlan(
            susp_params,
            anti_roll_bars=(
                AntiRollBarSpec(0, 1, anti_roll_stiffness),
                AntiRollBarSpec(2, 3, anti_roll_stiffness),
            ),
            limit_expansion_velocity=limit_expansion_velocity,
        )
        diff_params = DifferentialParameters(
            kind=differential_kind,
            torque_ratios=(0.25, 0.25, 0.25, 0.25),
            speed_weights=(0.25, 0.25, 0.25, 0.25),
            locked_pairs=((0, 1), (2, 3)),
            track_wheel_groups=((0, 2), (1, 3)),
        )
        drivetrain_plan = DrivetrainPlan(
            engine=EngineParameters(),
            clutch=ClutchParameters(),
            gearbox=GearboxParameters(),
            differential=diff_params,
        )
        steering_plan = AckermannSteeringPlan(
            4,
            max_steer_angle=max_steer_angle,
            ackermann_axles=(
                AckermannAxleSpec(
                    0,
                    1,
                    track_width=2.0 * half_w,
                    wheelbase=2.0 * half_l,
                    ackermann_strength=1.0,
                    steer_scale=1.0,
                ),
            ),
        )
        return cls(
            chassis=chassis,
            wheels=wheels,
            tire=tire_plan,
            suspension=susp_plan,
            drivetrain=drivetrain_plan,
            steering=steering_plan,
            road_surface=road_surface,
            substeps=substeps,
        )

    def prepare(self) -> PreparedGroundVehiclePlant:
        """Prepare all subsystems and assemble the executable ``AbstractDiscretePlant``."""
        prep_tire = self.tire.prepare()
        prep_susp = self.suspension.prepare()
        prep_drive = self.drivetrain.prepare()
        prep_steer = self.steering.prepare()
        default_params = GroundVehicleParameters(
            tire=prep_tire.parameters,
            suspension=prep_susp.parameters,
            gear_ratios=prep_drive.gearbox.gear_ratios,
            final_ratio=prep_drive.gearbox.final_ratio,
            gravity=self.gravity,
        )
        # Compute settled initial template using the prepared components.
        placeholder_state = GroundVehicleState(
            position=jnp.asarray((0.0, 0.0, 0.6), dtype=jnp.float64),
            orientation=jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
            linear_velocity=jnp.zeros((3,), dtype=jnp.float64),
            angular_velocity=jnp.zeros((3,), dtype=jnp.float64),
            suspension=SuspensionState.zeros(self.wheels.wheel_count),
            drivetrain=DrivetrainState.initial(self.wheels.wheel_count),
            sticky_tire=StickyTireState.zeros(self.wheels.wheel_count),
        )
        provisional = PreparedGroundVehiclePlant(
            chassis=self.chassis,
            wheels=self.wheels,
            tire=prep_tire,
            suspension=prep_susp,
            drivetrain=prep_drive,
            steering=prep_steer,
            road_surface=self.road_surface,
            default_parameters=default_params,
            initial_template=placeholder_state,
            substeps=self.substeps,
            plant_id=self.plan_id,
        )
        settled_init = provisional.initial_state()
        return PreparedGroundVehiclePlant(
            chassis=self.chassis,
            wheels=self.wheels,
            tire=prep_tire,
            suspension=prep_susp,
            drivetrain=prep_drive,
            steering=prep_steer,
            road_surface=self.road_surface,
            default_parameters=default_params,
            initial_template=settled_init,
            substeps=self.substeps,
            plant_id=self.plan_id,
        )


__all__ = [
    "ChassisSpec",
    "GroundVehicleCommand",
    "GroundVehicleEvidence",
    "GroundVehicleParameters",
    "GroundVehiclePlan",
    "GroundVehicleResetEvidence",
    "GroundVehicleState",
    "GroundVehicleStepResult",
    "PreparedGroundVehiclePlant",
    "WheelGeometrySpec",
]
