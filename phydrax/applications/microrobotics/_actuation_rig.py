#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Robotic-arm-mounted permanent magnet actuation rig with reciprocal reaction loads."""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier
from ...discretization.particle._reduced_dynamics import ReducedForwardDynamicsResult
from ...discretization.particle._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyLoad,
)
from ...electromagnetics._magnetostatics_core import MagneticFieldSample
from ...electromagnetics._magnetostatics_providers import (
    FinitePermanentMagnetFieldProvider,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
)
from ...typing import checked, ConvertibleToArray, Float64, Identifier
from ..robotics._native_model import NativeRobotModel, PreparedNativeRobotModel


type MountedPermanentMagnet = (
    PointDipoleMagneticFieldProvider | FinitePermanentMagnetFieldProvider
)

_HIGHEST = jax.lax.Precision.HIGHEST


def _quaternion_multiply(left: Array, right: Array, /) -> Array:
    """Hamilton product for scalar-first ``(w, x, y, z)`` quaternions."""
    lw = left[..., :1]
    lv = left[..., 1:]
    rw = right[..., :1]
    rv = right[..., 1:]
    prod = jnp.concatenate(
        (
            lw * rw - jnp.sum(lv * rv, axis=-1, keepdims=True),
            lw * rv + rw * lv + jnp.cross(lv, rv),
        ),
        axis=-1,
    )
    norm = safe_norm(prod, axis=-1, keepdims=True)
    safe_n = jnp.where(
        norm > jnp.asarray(0.0, dtype=prod.dtype), norm, jnp.ones_like(norm)
    )
    return prod / safe_n


def _resolve_mount_frame(
    robot: PreparedNativeRobotModel,
    mount_frame: str,
    /,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    if not isinstance(mount_frame, str) or not mount_frame.strip():
        raise ValueError("mount_frame must be a non-empty frame name string.")
    frames = robot.model.frames
    if mount_frame not in frames.names.names:
        raise ValueError(
            f"Unknown mount_frame {mount_frame!r}; "
            f"declared frames are {frames.names.names!r}."
        )
    frame_index = int(frames.names.id_for_name(mount_frame))
    body_id = int(np.asarray(frames.body_ids, dtype=np.int64)[frame_index])
    body_ids = np.asarray(robot.articulation.body_ids, dtype=np.int64)
    body_indices = np.asarray(robot.articulation.body_indices, dtype=np.int64)
    matches = np.flatnonzero(body_ids == body_id)
    if matches.size != 1:
        raise ValueError(
            f"Mount frame {mount_frame!r} body ID {body_id} is absent from articulation."
        )
    body_slot = int(body_indices[int(matches[0])])
    local_translation = np.asarray(frames.translation, dtype=np.float64)[frame_index]
    local_orientation = np.asarray(frames.orientation, dtype=np.float64)[frame_index]
    return body_id, body_slot, local_translation, local_orientation


def _magnet_characteristic_radius(magnet: MountedPermanentMagnet, /) -> Array:
    if isinstance(magnet, PointDipoleMagneticFieldProvider):
        return jnp.asarray(magnet.minimum_radius_m, dtype=jnp.float64)
    dims = magnet.dimensions_m.astype(jnp.float64)
    match magnet.shape:
        case "sphere":
            return dims[0]
        case "cylinder":
            half_len = jnp.asarray(0.5, dtype=jnp.float64) * dims[1]
            return jnp.sqrt(dims[0] * dims[0] + half_len * half_len)
        case "cuboid":
            return jnp.asarray(0.5, dtype=jnp.float64) * safe_norm(dims, axis=-1)
        case _ as unreachable:
            assert_never(unreachable)


def _magnet_dipole_axis_local(magnet: MountedPermanentMagnet, /) -> Array:
    if isinstance(magnet, PointDipoleMagneticFieldProvider):
        moment = magnet.moment_body_a_m2.astype(jnp.float64)
        norm = safe_norm(moment)
        safe_n = jnp.where(
            norm > jnp.asarray(0.0, dtype=jnp.float64),
            norm,
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        return jnp.where(
            norm > jnp.asarray(0.0, dtype=jnp.float64),
            moment / safe_n,
            jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
        )
    return magnet.dipole_axis_body.astype(jnp.float64)


def _normalize_target_vec3(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        arr.dtype == jnp.bool_
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    return arr


def _normalize_swimmer_wrench(
    target_pos: ConvertibleToArray,
    swimmer_wrench_6: ConvertibleToArray,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    pos_raw = jnp.asarray(target_pos)
    wrench_raw = jnp.asarray(swimmer_wrench_6)
    for raw, name in ((pos_raw, "target_pos"), (wrench_raw, "swimmer_wrench_6")):
        if (
            raw.dtype == jnp.bool_
            or jnp.issubdtype(raw.dtype, jnp.complexfloating)
            or not jnp.issubdtype(raw.dtype, jnp.number)
        ):
            raise TypeError(f"{name} must be real-valued, got dtype {raw.dtype}.")
    pos = pos_raw.astype(dtype)
    wrench = wrench_raw.astype(dtype)
    if pos.shape == (3,) and wrench.shape == (6,):
        return pos[None, :], wrench[None, :]
    if pos.ndim == 2 and pos.shape[1] == 3 and wrench.shape == (pos.shape[0], 6):
        return pos, wrench
    raise ValueError(
        "target_pos and swimmer_wrench_6 must have shapes (3,)/(6,) or (N, 3)/(N, 6); "
        f"got {pos.shape} and {wrench.shape}."
    )


@final
class RoboticMagnetRigPlan(StrictModule, NonTrainableState):
    """Unprepared binding of a native robot arm, mount frame, and permanent magnet."""

    __strict_contract__ = True

    robot: PreparedNativeRobotModel
    mount_frame: str = eqx.field(static=True)
    magnet: MountedPermanentMagnet
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        robot: NativeRobotModel | PreparedNativeRobotModel,
        mount_frame: str,
        magnet: MountedPermanentMagnet,
        *,
        maximum_turns: int = 1024,
        plan_id: str | None = None,
    ) -> None:
        prepared_robot = (
            robot.prepare(maximum_turns=maximum_turns)
            if isinstance(robot, NativeRobotModel)
            else robot
        )
        _resolve_mount_frame(prepared_robot, mount_frame)
        generated_id = canonical_fingerprint(
            {
                "kind": "robotic-magnet-rig-plan",
                "robot": prepared_robot.prepared_id,
                "mount_frame": mount_frame,
                "magnet": magnet.provider_id,
            }
        )
        self.robot = prepared_robot
        self.mount_frame = mount_frame
        self.magnet = magnet
        self.plan_id = (
            generated_id if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def prepare(self) -> PreparedRoboticMagnetRig:
        """Prepare frame bindings for pure-JAX kinematics, fields, and loads."""
        return PreparedRoboticMagnetRig(self.robot, self.mount_frame, self.magnet)


@final
class PreparedRoboticMagnetRig(StrictModule, NonTrainableState):
    """Differentiable arm-mounted magnet provider with exact Newton's 3rd law reaction."""

    __strict_contract__ = True

    robot: PreparedNativeRobotModel
    mount_frame: str = eqx.field(static=True)
    magnet: MountedPermanentMagnet
    mount_body_id: int = eqx.field(static=True)
    mount_body_slot: int = eqx.field(static=True)
    mount_local_translation: Float64[Literal[3]]
    mount_local_orientation: Float64[Literal[4]]
    rig_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        robot: PreparedNativeRobotModel,
        mount_frame: str,
        magnet: MountedPermanentMagnet,
        *,
        rig_id: str | None = None,
    ) -> None:
        body_id, body_slot, local_trans, local_orient = _resolve_mount_frame(
            robot, mount_frame
        )
        generated_id = canonical_fingerprint(
            {
                "kind": "prepared-robotic-magnet-rig",
                "robot": robot.prepared_id,
                "mount_frame": mount_frame,
                "mount_body_id": body_id,
                "mount_body_slot": body_slot,
                "mount_local_translation": array_tree_fingerprint(local_trans),
                "mount_local_orientation": array_tree_fingerprint(local_orient),
                "magnet": magnet.provider_id,
            }
        )
        self.robot = robot
        self.mount_frame = mount_frame
        self.magnet = magnet
        self.mount_body_id = body_id
        self.mount_body_slot = body_slot
        self.mount_local_translation = jnp.asarray(local_trans, dtype=jnp.float64)
        self.mount_local_orientation = jnp.asarray(local_orient, dtype=jnp.float64)
        self.rig_id = (
            generated_id if rig_id is None else canonical_identifier(rig_id, "rig_id")
        )

    @property
    def characteristic_radius_m(self) -> Array:
        """Characteristic bounding radius ``R_mag`` of the mounted magnet in meters."""
        return _magnet_characteristic_radius(self.magnet)

    @property
    def dipole_axis_local(self) -> Array:
        """Unit dipole axis of the mounted magnet expressed in ``mount_frame``."""
        return _magnet_dipole_axis_local(self.magnet)

    def magnet_world_pose(self, q_arm: ArrayLike, /) -> tuple[Array, Array, Array]:
        """Return ``(position_3, orientation_4, rotation_3x3)`` of the mounted magnet."""
        kin = self.robot.articulation.forward_kinematics(q_arm)
        dtype = kin.bodies.position.dtype
        p_wb = kin.bodies.position[self.mount_body_slot]
        q_wb = kin.bodies.orientation[self.mount_body_slot]
        r_wb = quaternion_rotation_matrix(q_wb).astype(dtype)
        t_bf = self.mount_local_translation.astype(dtype)
        q_bf = self.mount_local_orientation.astype(dtype)
        p_wm = p_wb + jnp.matmul(r_wb, t_bf, precision=_HIGHEST)
        q_wm = _quaternion_multiply(q_wb, q_bf)
        r_wm = quaternion_rotation_matrix(q_wm).astype(dtype)
        return p_wm, q_wm, r_wm

    def evaluate_field_at_target(
        self,
        q_arm: ArrayLike,
        target_pos: ConvertibleToArray,
        /,
        *,
        time_s: ConvertibleToArray = 0.0,
        include_hessian: bool = False,
    ) -> MagneticFieldSample:
        """Evaluate world ``(B, grad B, optional grad^2 B)`` at ``target_pos``."""
        p_wm, q_wm, _ = self.magnet_world_pose(q_arm)
        magnet_state = MovingMagnetState(p_wm, q_wm)
        return self.magnet.evaluate(
            target_pos,
            magnet_state,
            time_s,
            include_hessian=include_hessian,
        )

    def arm_magnetic_field_jacobian(
        self,
        q_arm: ArrayLike,
        target_pos: ConvertibleToArray,
        /,
        *,
        time_s: ConvertibleToArray = 0.0,
    ) -> tuple[Array, Array]:
        """Return ``(dB/dq_arm [3, nq], d(grad B)/dq_arm [3, 3, nq])`` via ``jacfwd``."""
        dtype = self.robot.articulation.reference_position.dtype
        q_arr = jnp.asarray(q_arm, dtype=dtype)
        if q_arr.shape != (self.robot.articulation.nq,):
            raise ValueError(
                f"q_arm must have shape ({self.robot.articulation.nq},); "
                f"got {q_arr.shape}."
            )
        target_3 = _normalize_target_vec3(target_pos, "target_pos").astype(dtype)

        def _field_and_gradient(configuration: Array) -> tuple[Array, Array]:
            sample = self.evaluate_field_at_target(
                configuration,
                target_3,
                time_s=time_s,
                include_hessian=False,
            )
            return sample.field_t[0], sample.gradient_t_per_m[0]

        jac_b, jac_grad_b = jax.jacfwd(_field_and_gradient)(q_arr)
        return jac_b, jac_grad_b

    def reciprocal_arm_load(
        self,
        q_arm: ArrayLike,
        target_pos: ConvertibleToArray,
        swimmer_wrench_6: ConvertibleToArray,
        /,
    ) -> RigidBodyLoad:
        """Return exact Newton's 3rd law ``RigidBodyLoad`` on the magnet-bearing link COM.

        For a swimmer wrench ``(F_sw, tau_sw)`` exerted by the magnet at ``x_sw``,
        the swimmer exerts ``F_arm = -F_sw`` and
        ``tau_arm_com = -tau_sw - (x_sw - x_body_com) x F_sw`` about the arm link COM,
        conserving total linear and angular momentum identically.
        """
        kin = self.robot.articulation.forward_kinematics(q_arm)
        dtype = kin.bodies.position.dtype
        body_com = kin.bodies.position[self.mount_body_slot]
        targets, wrenches = _normalize_swimmer_wrench(target_pos, swimmer_wrench_6, dtype)
        f_sw = wrenches[:, :3]
        tau_sw = wrenches[:, 3:]
        lever = targets - body_com[None, :]
        f_arm = -jnp.sum(f_sw, axis=0)
        tau_arm_com = jnp.sum(-tau_sw - jnp.cross(lever, f_sw), axis=0)

        capacity = self.robot.bodies.capacity
        force = jnp.zeros((capacity, 3), dtype=dtype).at[self.mount_body_slot].set(f_arm)
        torque = (
            jnp.zeros((capacity, 3), dtype=dtype)
            .at[self.mount_body_slot]
            .set(tau_arm_com)
        )
        return RigidBodyLoad(force, torque)

    def arm_forward_dynamics(
        self,
        q_arm: ArrayLike,
        v_arm: ArrayLike,
        effort: ArrayLike,
        gravity: ArrayLike,
        target_pos: ConvertibleToArray,
        swimmer_wrench_6: ConvertibleToArray,
        /,
        *,
        residual_tolerance: float = 1.0e-6,
    ) -> ReducedForwardDynamicsResult:
        """Evaluate articulated arm ABA forward dynamics with reciprocal magnetic load."""
        load = self.reciprocal_arm_load(q_arm, target_pos, swimmer_wrench_6)
        return self.robot.forward_dynamics(
            q_arm,
            v_arm,
            effort,
            gravity,
            external_load=load,
            residual_tolerance=residual_tolerance,
        )


__all__ = [
    "MountedPermanentMagnet",
    "PreparedRoboticMagnetRig",
    "RoboticMagnetRigPlan",
]
