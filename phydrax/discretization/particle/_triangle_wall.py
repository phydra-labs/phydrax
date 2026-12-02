#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from itertools import product
from math import prod
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...sparse import KeyGroupPlan, KeyGroupState
from ...typing import checked, ConvertibleToArray, parse
from ._pair_state import particle_wall_interaction_keys
from ._rigid_body import (
    _normalize_quaternion,
    _quaternion_increment,
    _quaternion_multiply,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
)
from ._rigid_contact import RigidContactGeometry
from ._rigid_sphere import (
    PreparedRigidSphereSet,
    sphere_spin_velocity,
)


type TriangleWallMotionMode = Literal[
    "static", "rigid", "fourier", "conveyor", "per_triangle", "servo"
]
type TriangleWallServoMode = Literal["force", "torque"]


@final
class TriangleWallBroadphasePlan(StrictModule, NonTrainableState):
    """Fixed-capacity spatial AABB broadphase controls for triangle walls."""

    direct_face_threshold: int = eqx.field(static=True)
    maximum_candidates_per_particle: int = eqx.field(static=True)
    cell_size: float | None = eqx.field(static=True)
    query_radius: float | None = eqx.field(static=True)
    maximum_triangles_per_cell: int | None = eqx.field(static=True)
    stencil_radius: int = eqx.field(static=True)
    search_margin: float = eqx.field(static=True)
    maximum_cells_per_triangle: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        /,
        *,
        direct_face_threshold: int = 32,
        maximum_candidates_per_particle: int = 32,
        cell_size: float | None = None,
        query_radius: float | None = None,
        maximum_triangles_per_cell: int | None = None,
        stencil_radius: int = 1,
        search_margin: float = 0.0,
        maximum_cells_per_triangle: int = 64,
        plan_id: str | None = None,
    ) -> None:
        threshold = int(direct_face_threshold)
        max_candidates = int(maximum_candidates_per_particle)
        radius = int(stencil_radius)
        max_cells = int(maximum_cells_per_triangle)
        margin = float(search_margin)
        cell = None if cell_size is None else float(cell_size)
        query = None if query_radius is None else float(query_radius)
        max_per_cell = (
            None
            if maximum_triangles_per_cell is None
            else int(maximum_triangles_per_cell)
        )
        if (
            threshold < 0
            or max_candidates <= 0
            or radius <= 0
            or max_cells <= 0
            or not np.isfinite(margin)
            or margin < 0.0
            or (cell is not None and (not np.isfinite(cell) or cell <= 0.0))
            or (query is not None and (not np.isfinite(query) or query <= 0.0))
            or (max_per_cell is not None and max_per_cell <= 0)
        ):
            raise ValueError("Triangle-wall broadphase parameters are invalid.")
        generated = canonical_fingerprint(
            {
                "kind": "triangle-wall-broadphase-plan",
                "direct_face_threshold": threshold,
                "maximum_candidates_per_particle": max_candidates,
                "cell_size": cell,
                "query_radius": query,
                "maximum_triangles_per_cell": max_per_cell,
                "stencil_radius": radius,
                "search_margin": margin,
                "maximum_cells_per_triangle": max_cells,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.direct_face_threshold = threshold
        self.maximum_candidates_per_particle = max_candidates
        self.cell_size = cell
        self.query_radius = query
        self.maximum_triangles_per_cell = max_per_cell
        self.stencil_radius = radius
        self.search_margin = margin
        self.maximum_cells_per_triangle = max_cells
        self.plan_id = identifier


@final
class TriangleWallBroadphaseIndex(StrictModule, NonTrainableState):
    """Prepared static spatial cell index over triangle AABBs via KeyGroupPlan."""

    plan: TriangleWallBroadphasePlan
    key_groups: KeyGroupState
    incidence_faces: Array
    large_triangle_indices: Array
    grid_origin: Array
    mesh_lower: Array
    mesh_upper: Array
    cell_widths: Array
    cell_strides: Array
    stencil_offsets: Array
    stencil_span: Array
    grid_shape: tuple[int, int, int] = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    maximum_triangles_per_cell: int = eqx.field(static=True)
    maximum_candidates_per_particle: int = eqx.field(static=True)
    index_id: str = eqx.field(static=True)


@final
class TriangleWallBroadphaseEvidence(StrictModule):
    """Auditable broadphase candidate counts and fail-closed overflow flags."""

    used_broadphase: Array
    candidate_count: Array
    candidate_capacity: int = eqx.field(static=True)
    maximum_candidates_required: Array
    candidate_overflow: Array
    stencil_overflow: Array
    cell_overflow: Array
    overflow: Array
    successful: Array


@final
class TriangleWallServoState(StrictModule):
    """Force- or torque-controlled auto-servo state for a moving triangle wall."""

    displacement: Array
    velocity: Array
    integral_error: Array
    previous_error: Array
    command: Array
    effective_velocity_limit: Array
    saturation_margin: Array
    skin_margin: Array
    saturated: Array


@final
class TriangleWallKinematics(StrictModule):
    """Evaluated pose and surface velocity payload for a triangle wall."""

    translation: Array
    rotation: Array
    reference_point: Array
    linear_velocity: Array
    angular_velocity: Array
    conveyor_velocity: Array
    triangle_linear_velocity: Array | None
    triangle_angular_velocity: Array | None
    triangle_displacement: Array | None
    project_conveyor_tangential: bool = eqx.field(static=True)
    is_rigid: bool = eqx.field(static=True)
    valid: Array

    def transform_points(self, points: ArrayLike, /) -> Array:
        """Map reference-frame 3-D points into the current world frame."""
        pts = jnp.asarray(points, dtype=self.translation.dtype)
        bshape = (1,) * (pts.ndim - 1) + (3,)
        ref = self.reference_point.reshape(bshape)
        trans = self.translation.reshape(bshape)
        shifted = pts - ref
        rotated = contract("ij,...j->...i", self.rotation, shifted)
        return rotated + ref + trans


def _validated_vector3(name: str, value: ConvertibleToArray | None, /) -> np.ndarray:
    if value is None:
        return np.zeros((3,), dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3-D vector.")
    return array


def _validated_quaternion(value: ConvertibleToArray | None, /) -> np.ndarray:
    if value is None:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or np.any(~np.isfinite(array)):
        raise ValueError("initial_orientation must be a finite scalar-first quaternion.")
    norm = float(np.linalg.norm(array))
    if abs(norm - 1.0) > 1.0e-5:
        raise ValueError("initial_orientation must have unit norm.")
    normalized = array / norm
    return -normalized if normalized[0] < 0.0 else normalized


def _validated_unit_axis(name: str, value: ConvertibleToArray | None, /) -> np.ndarray:
    if value is None:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    raw = _validated_vector3(name, value)
    norm = float(np.linalg.norm(raw))
    if norm <= 0.0:
        raise ValueError(f"{name} must be nonzero.")
    return raw / norm


def _validated_face_vectors(
    name: str,
    value: ConvertibleToArray | None,
    /,
) -> np.ndarray | None:
    if value is None:
        return None
    raw = np.asarray(value, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or np.any(~np.isfinite(raw)):
        raise ValueError(f"{name} must be finite with shape (faces,3).")
    return raw


def _validated_conveyor_and_triangle_fields(
    conveyor_velocity: ConvertibleToArray | None,
    triangle_linear_velocity: ConvertibleToArray | None,
    triangle_angular_velocity: ConvertibleToArray | None,
    triangle_initial_displacement: ConvertibleToArray | None,
    /,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    conv_vel = np.zeros((3,), dtype=np.float64)
    tri_lin: np.ndarray | None = None
    if conveyor_velocity is not None:
        conv_raw = np.asarray(conveyor_velocity, dtype=np.float64)
        if conv_raw.shape == (3,) and np.all(np.isfinite(conv_raw)):
            conv_vel = conv_raw
        elif (
            conv_raw.ndim == 2
            and conv_raw.shape[1] == 3
            and np.all(np.isfinite(conv_raw))
        ):
            tri_lin = conv_raw
        else:
            raise ValueError(
                "conveyor_velocity must be finite with shape (3,) or (faces,3)."
            )
    override_tri_lin = _validated_face_vectors(
        "triangle_linear_velocity", triangle_linear_velocity
    )
    if override_tri_lin is not None:
        tri_lin = override_tri_lin
    tri_ang = _validated_face_vectors(
        "triangle_angular_velocity", triangle_angular_velocity
    )
    tri_disp = _validated_face_vectors(
        "triangle_initial_displacement", triangle_initial_displacement
    )
    return conv_vel, tri_lin, tri_ang, tri_disp


def _validated_fourier_harmonics(
    fourier_angular_frequencies: ConvertibleToArray | None,
    fourier_amplitudes: ConvertibleToArray | None,
    fourier_phases: ConvertibleToArray | None,
    fourier_angular_amplitudes: ConvertibleToArray | None,
    fourier_angular_phases: ConvertibleToArray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if fourier_angular_frequencies is None:
        empty1 = np.zeros((0,), dtype=np.float64)
        return (
            empty1,
            np.zeros((0, 3), dtype=np.float64),
            empty1,
            empty1,
            empty1,
        )
    f_freq = np.atleast_1d(np.asarray(fourier_angular_frequencies, dtype=np.float64))
    if f_freq.ndim != 1 or f_freq.size == 0 or np.any(~np.isfinite(f_freq)):
        raise ValueError(
            "fourier_angular_frequencies must be a finite nonempty 1-D array."
        )
    if np.any(f_freq <= 0.0):
        raise ValueError("fourier_angular_frequencies must be positive.")
    harmonics = f_freq.size
    if fourier_amplitudes is None:
        f_amp = np.zeros((harmonics, 3), dtype=np.float64)
    else:
        raw_amp = np.asarray(fourier_amplitudes, dtype=np.float64)
        if raw_amp.shape == (3,) and harmonics == 1:
            f_amp = raw_amp[None, :]
        elif raw_amp.shape == (harmonics, 3):
            f_amp = raw_amp
        else:
            raise ValueError("fourier_amplitudes must have shape (harmonics,3) or (3,).")
        if np.any(~np.isfinite(f_amp)):
            raise ValueError("fourier_amplitudes must be finite.")
    f_phase = (
        np.zeros((harmonics,), dtype=np.float64)
        if fourier_phases is None
        else np.broadcast_to(
            np.asarray(fourier_phases, dtype=np.float64), (harmonics,)
        ).copy()
    )
    f_ang_amp = (
        np.zeros((harmonics,), dtype=np.float64)
        if fourier_angular_amplitudes is None
        else np.broadcast_to(
            np.asarray(fourier_angular_amplitudes, dtype=np.float64),
            (harmonics,),
        ).copy()
    )
    f_ang_phase = (
        np.zeros((harmonics,), dtype=np.float64)
        if fourier_angular_phases is None
        else np.broadcast_to(
            np.asarray(fourier_angular_phases, dtype=np.float64),
            (harmonics,),
        ).copy()
    )
    if (
        np.any(~np.isfinite(f_phase))
        or np.any(~np.isfinite(f_ang_amp))
        or np.any(~np.isfinite(f_ang_phase))
    ):
        raise ValueError("Fourier harmonic phases and amplitudes must be finite.")
    return f_freq, f_amp, f_phase, f_ang_amp, f_ang_phase


def _validated_servo_scalars(
    target_value: float,
    proportional_gain: float,
    integral_gain: float,
    derivative_gain: float,
    velocity_limit: float,
    gain_schedule_ratio: float,
    minimum_gain_fraction: float,
    neighbor_skin: float | None,
    /,
) -> tuple[tuple[float, ...], float | None]:
    servo_scalars = tuple(
        float(value)
        for value in (
            target_value,
            proportional_gain,
            integral_gain,
            derivative_gain,
            velocity_limit,
            gain_schedule_ratio,
            minimum_gain_fraction,
        )
    )
    skin = None if neighbor_skin is None else float(neighbor_skin)
    if (
        any(not np.isfinite(value) for value in servo_scalars)
        or servo_scalars[1] < 0.0
        or servo_scalars[2] < 0.0
        or servo_scalars[3] < 0.0
        or servo_scalars[4] <= 0.0
        or servo_scalars[5] <= 0.0
        or not 0.0 < servo_scalars[6] <= 1.0
        or (skin is not None and (not np.isfinite(skin) or skin <= 0.0))
    ):
        raise ValueError("Triangle-wall servo parameters are invalid.")
    return servo_scalars, skin


@final
class PrescribedTriangleWallMotion(StrictModule, NonTrainableState):
    """Kinematic wall motion supporting static, rigid, Fourier, conveyor, per-triangle, and servo modes."""

    mode: TriangleWallMotionMode = eqx.field(static=True)
    reference_point: Array
    initial_displacement: Array
    initial_orientation: Array
    linear_velocity: Array
    angular_velocity: Array
    conveyor_velocity: Array
    fourier_amplitudes: Array
    fourier_angular_frequencies: Array
    fourier_phases: Array
    fourier_angular_amplitudes: Array
    fourier_angular_phases: Array
    rotation_axis: Array
    triangle_linear_velocity: Array | None
    triangle_angular_velocity: Array | None
    triangle_initial_displacement: Array | None
    servo_axis: Array
    target_value: float = eqx.field(static=True)
    proportional_gain: float = eqx.field(static=True)
    integral_gain: float = eqx.field(static=True)
    derivative_gain: float = eqx.field(static=True)
    velocity_limit: float = eqx.field(static=True)
    gain_schedule_ratio: float = eqx.field(static=True)
    minimum_gain_fraction: float = eqx.field(static=True)
    neighbor_skin: float | None = eqx.field(static=True)
    servo_mode: TriangleWallServoMode = eqx.field(static=True)
    project_conveyor_tangential: bool = eqx.field(static=True)
    move_vertices: bool = eqx.field(static=True)
    motion_id: str = eqx.field(static=True)

    def __init__(
        self,
        mode: TriangleWallMotionMode = "static",
        /,
        *,
        reference_point: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        initial_orientation: ConvertibleToArray | None = None,
        linear_velocity: ConvertibleToArray | None = None,
        angular_velocity: ConvertibleToArray | None = None,
        conveyor_velocity: ConvertibleToArray | None = None,
        fourier_amplitudes: ConvertibleToArray | None = None,
        fourier_angular_frequencies: ConvertibleToArray | None = None,
        fourier_phases: ConvertibleToArray | None = None,
        fourier_angular_amplitudes: ConvertibleToArray | None = None,
        fourier_angular_phases: ConvertibleToArray | None = None,
        rotation_axis: ConvertibleToArray | None = None,
        triangle_linear_velocity: ConvertibleToArray | None = None,
        triangle_angular_velocity: ConvertibleToArray | None = None,
        triangle_initial_displacement: ConvertibleToArray | None = None,
        servo_axis: ConvertibleToArray | None = None,
        target_value: float = 0.0,
        proportional_gain: float = 0.0,
        integral_gain: float = 0.0,
        derivative_gain: float = 0.0,
        velocity_limit: float = 1.0,
        gain_schedule_ratio: float = 1.0,
        minimum_gain_fraction: float = 0.1,
        neighbor_skin: float | None = None,
        servo_mode: TriangleWallServoMode = "force",
        project_conveyor_tangential: bool = True,
        move_vertices: bool = False,
        motion_id: str | None = None,
    ) -> None:
        parsed_mode = parse(mode, TriangleWallMotionMode, "mode")
        parsed_servo_mode = parse(servo_mode, TriangleWallServoMode, "servo_mode")
        if not isinstance(project_conveyor_tangential, bool):
            raise TypeError("project_conveyor_tangential must be a bool.")
        if not isinstance(move_vertices, bool):
            raise TypeError("move_vertices must be a bool.")

        ref = _validated_vector3("reference_point", reference_point)
        init_disp = _validated_vector3("initial_displacement", initial_displacement)
        init_orient = _validated_quaternion(initial_orientation)
        lin_vel = _validated_vector3("linear_velocity", linear_velocity)
        ang_vel = _validated_vector3("angular_velocity", angular_velocity)

        conv_vel, tri_lin, tri_ang, tri_disp = _validated_conveyor_and_triangle_fields(
            conveyor_velocity,
            triangle_linear_velocity,
            triangle_angular_velocity,
            triangle_initial_displacement,
        )
        f_freq, f_amp, f_phase, f_ang_amp, f_ang_phase = _validated_fourier_harmonics(
            fourier_angular_frequencies,
            fourier_amplitudes,
            fourier_phases,
            fourier_angular_amplitudes,
            fourier_angular_phases,
        )
        rot_axis = _validated_unit_axis("rotation_axis", rotation_axis)
        s_axis = _validated_unit_axis("servo_axis", servo_axis)
        servo_scalars, skin = _validated_servo_scalars(
            target_value,
            proportional_gain,
            integral_gain,
            derivative_gain,
            velocity_limit,
            gain_schedule_ratio,
            minimum_gain_fraction,
            neighbor_skin,
        )

        if parsed_mode == "fourier" and f_freq.size == 0:
            raise ValueError(
                "Fourier triangle-wall motion requires fourier_angular_frequencies."
            )
        if parsed_mode == "per_triangle" and tri_lin is None and tri_ang is None:
            raise ValueError(
                "per_triangle wall motion requires triangle_linear_velocity or triangle_angular_velocity."
            )

        generated = canonical_fingerprint(
            {
                "kind": "prescribed-triangle-wall-motion",
                "mode": parsed_mode,
                "servo_mode": parsed_servo_mode,
                "project_conveyor_tangential": project_conveyor_tangential,
                "move_vertices": move_vertices,
                "servo_scalars": list(servo_scalars),
                "neighbor_skin": skin,
                "values": array_tree_fingerprint(
                    {
                        "ref": ref,
                        "init_disp": init_disp,
                        "init_orient": init_orient,
                        "lin_vel": lin_vel,
                        "ang_vel": ang_vel,
                        "conv_vel": conv_vel,
                        "f_amp": f_amp,
                        "f_freq": f_freq,
                        "f_phase": f_phase,
                        "f_ang_amp": f_ang_amp,
                        "f_ang_phase": f_ang_phase,
                        "rot_axis": rot_axis,
                        "tri_lin": tri_lin,
                        "tri_ang": tri_ang,
                        "tri_disp": tri_disp,
                        "s_axis": s_axis,
                    }
                ),
            }
        )
        identifier = generated if motion_id is None else str(motion_id)
        if not identifier:
            raise ValueError("motion_id must be nonempty.")

        self.mode = parsed_mode
        self.reference_point = jnp.asarray(ref)
        self.initial_displacement = jnp.asarray(init_disp)
        self.initial_orientation = jnp.asarray(init_orient)
        self.linear_velocity = jnp.asarray(lin_vel)
        self.angular_velocity = jnp.asarray(ang_vel)
        self.conveyor_velocity = jnp.asarray(conv_vel)
        self.fourier_amplitudes = jnp.asarray(f_amp)
        self.fourier_angular_frequencies = jnp.asarray(f_freq)
        self.fourier_phases = jnp.asarray(f_phase)
        self.fourier_angular_amplitudes = jnp.asarray(f_ang_amp)
        self.fourier_angular_phases = jnp.asarray(f_ang_phase)
        self.rotation_axis = jnp.asarray(rot_axis)
        self.triangle_linear_velocity = None if tri_lin is None else jnp.asarray(tri_lin)
        self.triangle_angular_velocity = None if tri_ang is None else jnp.asarray(tri_ang)
        self.triangle_initial_displacement = (
            None if tri_disp is None else jnp.asarray(tri_disp)
        )
        self.servo_axis = jnp.asarray(s_axis)
        self.target_value = servo_scalars[0]
        self.proportional_gain = servo_scalars[1]
        self.integral_gain = servo_scalars[2]
        self.derivative_gain = servo_scalars[3]
        self.velocity_limit = servo_scalars[4]
        self.gain_schedule_ratio = servo_scalars[5]
        self.minimum_gain_fraction = servo_scalars[6]
        self.neighbor_skin = skin
        self.servo_mode = parsed_servo_mode
        self.project_conveyor_tangential = project_conveyor_tangential
        self.move_vertices = move_vertices
        self.motion_id = identifier

    @classmethod
    def static(cls, *, motion_id: str | None = None) -> PrescribedTriangleWallMotion:
        return cls("static", motion_id=motion_id)

    @classmethod
    def rigid(
        cls,
        *,
        linear_velocity: ConvertibleToArray | None = None,
        angular_velocity: ConvertibleToArray | None = None,
        reference_point: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        initial_orientation: ConvertibleToArray | None = None,
        motion_id: str | None = None,
    ) -> PrescribedTriangleWallMotion:
        return cls(
            "rigid",
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            reference_point=reference_point,
            initial_displacement=initial_displacement,
            initial_orientation=initial_orientation,
            motion_id=motion_id,
        )

    @classmethod
    def fourier(
        cls,
        amplitudes: ConvertibleToArray,
        angular_frequencies: ConvertibleToArray,
        /,
        *,
        phases: ConvertibleToArray | None = None,
        angular_amplitudes: ConvertibleToArray | None = None,
        angular_phases: ConvertibleToArray | None = None,
        rotation_axis: ConvertibleToArray | None = None,
        reference_point: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        initial_orientation: ConvertibleToArray | None = None,
        motion_id: str | None = None,
    ) -> PrescribedTriangleWallMotion:
        return cls(
            "fourier",
            fourier_amplitudes=amplitudes,
            fourier_angular_frequencies=angular_frequencies,
            fourier_phases=phases,
            fourier_angular_amplitudes=angular_amplitudes,
            fourier_angular_phases=angular_phases,
            rotation_axis=rotation_axis,
            reference_point=reference_point,
            initial_displacement=initial_displacement,
            initial_orientation=initial_orientation,
            motion_id=motion_id,
        )

    @classmethod
    def conveyor(
        cls,
        surface_velocity: ConvertibleToArray,
        /,
        *,
        project_tangential: bool = True,
        linear_velocity: ConvertibleToArray | None = None,
        angular_velocity: ConvertibleToArray | None = None,
        reference_point: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        initial_orientation: ConvertibleToArray | None = None,
        motion_id: str | None = None,
    ) -> PrescribedTriangleWallMotion:
        return cls(
            "conveyor",
            conveyor_velocity=surface_velocity,
            project_conveyor_tangential=project_tangential,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            reference_point=reference_point,
            initial_displacement=initial_displacement,
            initial_orientation=initial_orientation,
            motion_id=motion_id,
        )

    @classmethod
    def per_triangle(
        cls,
        linear_velocity: ConvertibleToArray,
        /,
        *,
        angular_velocity: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        move_vertices: bool = False,
        motion_id: str | None = None,
    ) -> PrescribedTriangleWallMotion:
        return cls(
            "per_triangle",
            triangle_linear_velocity=linear_velocity,
            triangle_angular_velocity=angular_velocity,
            triangle_initial_displacement=initial_displacement,
            move_vertices=move_vertices,
            motion_id=motion_id,
        )

    @classmethod
    def servo(
        cls,
        axis: ConvertibleToArray,
        target_value: float,
        /,
        *,
        proportional_gain: float,
        integral_gain: float = 0.0,
        derivative_gain: float = 0.0,
        velocity_limit: float,
        reference_point: ConvertibleToArray | None = None,
        initial_displacement: ConvertibleToArray | None = None,
        initial_orientation: ConvertibleToArray | None = None,
        gain_schedule_ratio: float = 1.0,
        minimum_gain_fraction: float = 0.1,
        neighbor_skin: float | None = None,
        control_mode: TriangleWallServoMode = "force",
        motion_id: str | None = None,
    ) -> PrescribedTriangleWallMotion:
        return cls(
            "servo",
            servo_axis=axis,
            target_value=target_value,
            proportional_gain=proportional_gain,
            integral_gain=integral_gain,
            derivative_gain=derivative_gain,
            velocity_limit=velocity_limit,
            reference_point=reference_point,
            initial_displacement=initial_displacement,
            initial_orientation=initial_orientation,
            gain_schedule_ratio=gain_schedule_ratio,
            minimum_gain_fraction=minimum_gain_fraction,
            neighbor_skin=neighbor_skin,
            servo_mode=control_mode,
            motion_id=motion_id,
        )

    def initialize_servo(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> TriangleWallServoState:
        if self.mode != "servo":
            raise ValueError("initialize_servo is only valid for servo wall motion.")
        zero = jnp.zeros((), dtype=dtype)
        return TriangleWallServoState(
            zero,
            zero,
            zero,
            zero,
            zero,
            jnp.asarray(self.velocity_limit, dtype=dtype),
            jnp.asarray(self.velocity_limit, dtype=dtype),
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.asarray(False),
        )

    @checked
    def update_servo(
        self,
        state: TriangleWallServoState,
        reaction_force: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        reaction_torque: ArrayLike | None = None,
        minimum_radius: ArrayLike | None = None,
    ) -> TriangleWallServoState:
        """Advance force- or torque-controlled wall servo state by one step.

        ``reaction_force`` (and ``reaction_torque``) are loads acting ON the wall
        (as returned by ``DEMBoundaryResponse``), so the compressive load exerted
        BY the wall along ``servo_axis`` is ``-dot(reaction, servo_axis)``.
        """
        if self.mode != "servo":
            raise ValueError("update_servo is only valid for servo wall motion.")
        dt = jnp.asarray(step_size, dtype=state.displacement.dtype)
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt <= 0.0),
            "Servo step size must be finite and positive.",
        )
        axis = self.servo_axis.astype(dt.dtype)
        match self.servo_mode:
            case "force":
                measured = -jnp.sum(jnp.asarray(reaction_force, dtype=dt.dtype) * axis)
            case "torque":
                if reaction_torque is None:
                    raise ValueError(
                        "Torque-controlled triangle-wall servo requires reaction_torque."
                    )
                measured = -jnp.sum(jnp.asarray(reaction_torque, dtype=dt.dtype) * axis)
            case _ as unreachable:
                assert_never(unreachable)
        error = jnp.asarray(self.target_value, dtype=dt.dtype) - measured
        derivative = (error - state.previous_error) / dt
        proposed_integral = state.integral_error + dt * error
        proposed_command = (
            self.proportional_gain * error
            + self.integral_gain * proposed_integral
            + self.derivative_gain * derivative
        )
        target_scale = jnp.maximum(jnp.abs(self.target_value), 1.0)
        scheduled_fraction = jnp.clip(
            self.minimum_gain_fraction
            + self.gain_schedule_ratio * jnp.abs(error) / target_scale,
            self.minimum_gain_fraction,
            1.0,
        )
        effective_limit = self.velocity_limit * scheduled_fraction
        if minimum_radius is not None:
            radius_limit = (
                self.gain_schedule_ratio
                * jnp.asarray(minimum_radius, dtype=dt.dtype)
                / dt
            )
            effective_limit = jnp.minimum(effective_limit, radius_limit)
        skin_margin = jnp.asarray(jnp.inf, dtype=dt.dtype)
        if self.neighbor_skin is not None:
            skin_limit = self.neighbor_skin / (2.0 * dt)
            effective_limit = jnp.minimum(effective_limit, skin_limit)
            skin_margin = skin_limit - jnp.abs(proposed_command)
        saturated = jnp.abs(proposed_command) > effective_limit
        drives_inward = jnp.sign(error) != jnp.sign(proposed_command)
        integral = jnp.where(
            ~saturated | drives_inward,
            proposed_integral,
            state.integral_error,
        )
        command = (
            self.proportional_gain * error
            + self.integral_gain * integral
            + self.derivative_gain * derivative
        )
        velocity = jnp.clip(command, -effective_limit, effective_limit)
        return TriangleWallServoState(
            state.displacement + dt * velocity,
            velocity,
            integral,
            error,
            command,
            effective_limit,
            effective_limit - jnp.abs(command),
            skin_margin,
            saturated,
        )

    def evaluate(
        self,
        wall: PreparedTriangleWall,
        time: ArrayLike,
        /,
        *,
        args: TriangleWallServoState | None = None,
        dtype: DTypeLike | None = None,
    ) -> TriangleWallKinematics:
        """Evaluate wall pose and velocities at ``time``."""
        target_dtype = wall.face_vertices.dtype if dtype is None else dtype
        t = jnp.asarray(time, dtype=target_dtype)
        ref = self.reference_point.astype(target_dtype)
        init_disp = self.initial_displacement.astype(target_dtype)
        init_orient = self.initial_orientation.astype(target_dtype)
        zeros3 = jnp.zeros((3,), dtype=target_dtype)
        eye3 = jnp.eye(3, dtype=target_dtype)

        match self.mode:
            case "static":
                return TriangleWallKinematics(
                    zeros3,
                    eye3,
                    ref,
                    zeros3,
                    zeros3,
                    zeros3,
                    None,
                    None,
                    None,
                    True,
                    True,
                    jnp.asarray(True),
                )
            case "rigid":
                return self._evaluate_rigid_motion(
                    target_dtype, init_disp, t, init_orient, ref, zeros3
                )
            case "fourier":
                return self._evaluate_fourier_motion(
                    target_dtype, t, init_disp, init_orient, ref, zeros3
                )
            case "conveyor":
                return self._evaluate_conveyor_motion(
                    wall, target_dtype, init_disp, t, init_orient, ref
                )
            case "per_triangle":
                return self._evaluate_per_triangle_motion(
                    wall, target_dtype, t, zeros3, eye3, ref
                )
            case "servo":
                return self._evaluate_servo_motion(
                    args, target_dtype, init_disp, init_orient, zeros3, ref
                )
            case _ as unreachable:
                assert_never(unreachable)

    def _evaluate_rigid_motion(
        self,
        target_dtype: DTypeLike,
        init_disp: Array,
        t: Array,
        init_orient: Array,
        ref: Array,
        zeros3: Array,
        /,
    ) -> TriangleWallKinematics:
        lin_vel = self.linear_velocity.astype(target_dtype)
        ang_vel = self.angular_velocity.astype(target_dtype)
        translation = init_disp + lin_vel * t
        q = _normalize_quaternion(
            _quaternion_multiply(_quaternion_increment(ang_vel * t), init_orient)
        )
        rotation = quaternion_rotation_matrix(q)
        valid = (
            jnp.isfinite(t)
            & jnp.all(jnp.isfinite(translation))
            & jnp.all(jnp.isfinite(rotation))
        )
        return TriangleWallKinematics(
            translation,
            rotation,
            ref,
            lin_vel,
            ang_vel,
            zeros3,
            None,
            None,
            None,
            True,
            True,
            valid,
        )

    def _evaluate_fourier_motion(
        self,
        target_dtype: DTypeLike,
        t: Array,
        init_disp: Array,
        init_orient: Array,
        ref: Array,
        zeros3: Array,
        /,
    ) -> TriangleWallKinematics:
        freq = self.fourier_angular_frequencies.astype(target_dtype)
        amp = self.fourier_amplitudes.astype(target_dtype)
        phase = self.fourier_phases.astype(target_dtype)
        arg = freq * t + phase
        translation = init_disp + jnp.sum(amp * jnp.sin(arg)[:, None], axis=0)
        lin_vel = jnp.sum((freq[:, None] * amp) * jnp.cos(arg)[:, None], axis=0)
        ang_amp = self.fourier_angular_amplitudes.astype(target_dtype)
        ang_phase = self.fourier_angular_phases.astype(target_dtype)
        ang_arg = freq * t + ang_phase
        angle = jnp.sum(ang_amp * jnp.sin(ang_arg))
        omega_scalar = jnp.sum(freq * ang_amp * jnp.cos(ang_arg))
        rot_axis = self.rotation_axis.astype(target_dtype)
        ang_vel = omega_scalar * rot_axis
        q = _normalize_quaternion(
            _quaternion_multiply(_quaternion_increment(angle * rot_axis), init_orient)
        )
        rotation = quaternion_rotation_matrix(q)
        valid = (
            jnp.isfinite(t)
            & jnp.all(jnp.isfinite(translation))
            & jnp.all(jnp.isfinite(lin_vel))
            & jnp.all(jnp.isfinite(ang_vel))
        )
        return TriangleWallKinematics(
            translation,
            rotation,
            ref,
            lin_vel,
            ang_vel,
            zeros3,
            None,
            None,
            None,
            True,
            True,
            valid,
        )

    def _evaluate_conveyor_motion(
        self,
        wall: PreparedTriangleWall,
        target_dtype: DTypeLike,
        init_disp: Array,
        t: Array,
        init_orient: Array,
        ref: Array,
        /,
    ) -> TriangleWallKinematics:
        lin_vel = self.linear_velocity.astype(target_dtype)
        ang_vel = self.angular_velocity.astype(target_dtype)
        translation = init_disp + lin_vel * t
        q = _normalize_quaternion(
            _quaternion_multiply(_quaternion_increment(ang_vel * t), init_orient)
        )
        rotation = quaternion_rotation_matrix(q)
        conv_world = contract(
            "ij,j->i", rotation, self.conveyor_velocity.astype(target_dtype)
        )
        tri_lin = None
        if self.triangle_linear_velocity is not None:
            if self.triangle_linear_velocity.shape[0] != wall.face_count:
                raise ValueError(
                    "Per-triangle conveyor velocity does not match wall face count."
                )
            tri_lin = contract(
                "ij,fj->fi",
                rotation,
                self.triangle_linear_velocity.astype(target_dtype),
            )
        valid = (
            jnp.isfinite(t)
            & jnp.all(jnp.isfinite(translation))
            & jnp.all(jnp.isfinite(conv_world))
        )
        return TriangleWallKinematics(
            translation,
            rotation,
            ref,
            lin_vel,
            ang_vel,
            conv_world,
            tri_lin,
            None,
            None,
            self.project_conveyor_tangential,
            True,
            valid,
        )

    def _evaluate_per_triangle_motion(
        self,
        wall: PreparedTriangleWall,
        target_dtype: DTypeLike,
        t: Array,
        zeros3: Array,
        eye3: Array,
        ref: Array,
        /,
    ) -> TriangleWallKinematics:
        faces = wall.face_count
        tri_lin = (
            jnp.zeros((faces, 3), dtype=target_dtype)
            if self.triangle_linear_velocity is None
            else self.triangle_linear_velocity.astype(target_dtype)
        )
        tri_ang = (
            None
            if self.triangle_angular_velocity is None
            else self.triangle_angular_velocity.astype(target_dtype)
        )
        if tri_lin.shape != (faces, 3):
            raise ValueError(
                "triangle_linear_velocity shape does not match wall face count."
            )
        if tri_ang is not None and tri_ang.shape != (faces, 3):
            raise ValueError(
                "triangle_angular_velocity shape does not match wall face count."
            )
        tri_disp: Array | None = None
        is_rigid = True
        if self.triangle_initial_displacement is not None:
            if self.triangle_initial_displacement.shape != (faces, 3):
                raise ValueError(
                    "triangle_initial_displacement does not match wall face count."
                )
            tri_disp = self.triangle_initial_displacement.astype(target_dtype)
            is_rigid = False
        if self.move_vertices:
            base_disp = (
                jnp.zeros((faces, 3), dtype=target_dtype)
                if tri_disp is None
                else tri_disp
            )
            tri_disp = base_disp + tri_lin * t
            is_rigid = False
        valid = jnp.isfinite(t) & jnp.all(jnp.isfinite(tri_lin))
        if tri_ang is not None:
            valid = valid & jnp.all(jnp.isfinite(tri_ang))
        if tri_disp is not None:
            valid = valid & jnp.all(jnp.isfinite(tri_disp))
        return TriangleWallKinematics(
            zeros3,
            eye3,
            ref,
            zeros3,
            zeros3,
            zeros3,
            tri_lin,
            tri_ang,
            tri_disp,
            False,
            is_rigid,
            valid,
        )

    def _evaluate_servo_motion(
        self,
        args: TriangleWallServoState | None,
        target_dtype: DTypeLike,
        init_disp: Array,
        init_orient: Array,
        zeros3: Array,
        ref: Array,
        /,
    ) -> TriangleWallKinematics:
        if not isinstance(args, TriangleWallServoState):
            raise TypeError(
                "Servo triangle-wall motion requires TriangleWallServoState args."
            )
        axis = self.servo_axis.astype(target_dtype)
        disp = args.displacement.astype(target_dtype)
        vel = args.velocity.astype(target_dtype)
        match self.servo_mode:
            case "force":
                translation = init_disp + disp * axis
                lin_vel = vel * axis
                rotation = quaternion_rotation_matrix(init_orient)
                ang_vel = zeros3
            case "torque":
                translation = init_disp
                lin_vel = zeros3
                q = _normalize_quaternion(
                    _quaternion_multiply(_quaternion_increment(disp * axis), init_orient)
                )
                rotation = quaternion_rotation_matrix(q)
                ang_vel = vel * axis
            case _ as unreachable_servo:
                assert_never(unreachable_servo)
        skin_valid = (
            jnp.isfinite(args.skin_margin)
            if self.neighbor_skin is not None
            else ~jnp.isnan(args.skin_margin)
        )
        valid = (
            jnp.all(
                jnp.isfinite(
                    jnp.stack(
                        (
                            args.displacement,
                            args.velocity,
                            args.integral_error,
                            args.previous_error,
                            args.command,
                            args.effective_velocity_limit,
                            args.saturation_margin,
                        )
                    )
                )
            )
            & skin_valid
        )
        return TriangleWallKinematics(
            translation,
            rotation,
            ref,
            lin_vel,
            ang_vel,
            zeros3,
            None,
            None,
            None,
            True,
            True,
            valid,
        )


def _outward_edge_tangent(
    pa: np.ndarray,
    e_vec: np.ndarray,
    e_sq: float,
    p_opp: np.ndarray,
    /,
) -> np.ndarray:
    """Unit in-plane normal pointing outward from triangle across edge ``e_vec``."""
    raw = pa - p_opp
    proj = float(np.dot(raw, e_vec)) / max(e_sq, 1.0e-30)
    perp = raw - proj * e_vec
    norm = float(np.linalg.norm(perp))
    return perp / max(norm, 1.0e-30)


def _extract_edge_and_vertex_incidence(
    triangles_host: np.ndarray,
    vertex_ids_host: np.ndarray,
    triangle_ids_host: np.ndarray,
    vertex_count: int,
    /,
) -> tuple[
    np.ndarray,
    list[tuple[int, int]],
    np.ndarray,
    list[list[int]],
    np.ndarray,
    list[set[int]],
    list[list[int]],
]:
    local_edges = triangles_host[:, ((0, 1), (1, 2), (2, 0))]
    local_vertex_ids = vertex_ids_host[local_edges]
    canonical_edges = np.sort(local_vertex_ids, axis=-1)
    unique_edges = sorted(
        {tuple(value) for value in canonical_edges.reshape((-1, 2)).tolist()}
    )
    edge_lookup = {value: index for index, value in enumerate(unique_edges)}
    edge_ids = np.asarray(
        [[edge_lookup[tuple(value)] for value in row] for row in canonical_edges],
        dtype=np.int64,
    )
    edge_count = len(unique_edges)
    edge_endpoints: list[tuple[int, int]] = [(-1, -1)] * edge_count
    edge_owner = np.full((edge_count,), np.iinfo(np.int64).max, dtype=np.int64)
    edge_incident_faces: list[list[int]] = [[] for _ in range(edge_count)]
    for face_index, row in enumerate(edge_ids):
        tid = triangle_ids_host[face_index]
        for local_e, edge_id in enumerate(row):
            eid = int(edge_id)
            if edge_endpoints[eid][0] < 0:
                edge_endpoints[eid] = (
                    int(local_edges[face_index, local_e, 0]),
                    int(local_edges[face_index, local_e, 1]),
                )
            edge_owner[eid] = min(edge_owner[eid], tid)
            edge_incident_faces[eid].append(face_index)

    vertex_owner = np.full((vertex_count,), np.iinfo(np.int64).max, dtype=np.int64)
    vertex_incident_edges: list[set[int]] = [set() for _ in range(vertex_count)]
    vertex_incident_faces: list[list[int]] = [[] for _ in range(vertex_count)]
    for face_index, row in enumerate(triangles_host):
        tid = triangle_ids_host[face_index]
        for local_v, vertex in enumerate(row):
            v_idx = int(vertex)
            vertex_owner[v_idx] = min(vertex_owner[v_idx], tid)
            vertex_incident_faces[v_idx].append(face_index)
            # Local vertex 0 touches edges 0 (0-1) and 2 (2-0), etc.
            vertex_incident_edges[v_idx].add(int(edge_ids[face_index, local_v]))
            vertex_incident_edges[v_idx].add(int(edge_ids[face_index, (local_v - 1) % 3]))
    return (
        edge_ids,
        edge_endpoints,
        edge_owner,
        edge_incident_faces,
        vertex_owner,
        vertex_incident_edges,
        vertex_incident_faces,
    )


def _opposite_vertex_index(
    tri_row: np.ndarray,
    vertex_ids_host: np.ndarray,
    edge_vid_a: int,
    edge_vid_b: int,
    /,
) -> int:
    for v in tri_row:
        vid = int(vertex_ids_host[int(v)])
        if vid != edge_vid_a and vid != edge_vid_b:
            return int(v)
    return int(tri_row[0])


def _pair_dihedral_angle(
    n_a: np.ndarray,
    n_b: np.ndarray,
    *,
    two_sided: bool,
) -> float:
    dot = float(np.dot(n_a, n_b))
    if two_sided:
        dot = abs(dot)
    return float(np.arccos(np.clip(dot, -1.0, 1.0)))


def _classify_edges_and_patches(
    vertices_host: np.ndarray,
    triangles_host: np.ndarray,
    vertex_ids_host: np.ndarray,
    triangle_ids_host: np.ndarray,
    materials_host: np.ndarray,
    normals_host: np.ndarray,
    edge_endpoints: list[tuple[int, int]],
    edge_incident_faces: list[list[int]],
    *,
    two_sided: bool,
    coplanar_dihedral_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    face_count = triangles_host.shape[0]
    edge_count = len(edge_incident_faces)
    edge_dihedral = np.zeros((edge_count,), dtype=np.float64)
    edge_coplanar = np.zeros((edge_count,), dtype=np.bool_)
    edge_is_convex = np.zeros((edge_count,), dtype=np.bool_)
    edge_outward_tangents = np.zeros((edge_count, 2, 3), dtype=np.float64)
    parent = list(range(face_count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left_node: int, right_node: int) -> None:
        root_l = find(left_node)
        root_r = find(right_node)
        if root_l != root_r:
            parent[max(root_l, root_r)] = min(root_l, root_r)

    for edge_id, incident in enumerate(edge_incident_faces):
        if len(incident) == 2:
            f0, f1 = incident
            angle = _pair_dihedral_angle(
                normals_host[f0], normals_host[f1], two_sided=two_sided
            )
            edge_dihedral[edge_id] = angle
            if (
                angle <= coplanar_dihedral_tolerance
                and materials_host[f0] == materials_host[f1]
            ):
                edge_coplanar[edge_id] = True
                union(f0, f1)
            else:
                va, vb = edge_endpoints[edge_id]
                vid_a = int(vertex_ids_host[va])
                vid_b = int(vertex_ids_host[vb])
                opp0 = _opposite_vertex_index(
                    triangles_host[f0], vertex_ids_host, vid_a, vid_b
                )
                opp1 = _opposite_vertex_index(
                    triangles_host[f1], vertex_ids_host, vid_a, vid_b
                )
                pa = vertices_host[va]
                pb = vertices_host[vb]
                m_e = 0.5 * (pa + pb)
                s0 = float(np.dot(normals_host[f0], vertices_host[opp1] - m_e))
                s1 = float(np.dot(normals_host[f1], vertices_host[opp0] - m_e))
                if s0 < -1.0e-12 and s1 < -1.0e-12:
                    e_vec = pb - pa
                    e_sq = float(np.dot(e_vec, e_vec))
                    edge_is_convex[edge_id] = True
                    edge_outward_tangents[edge_id, 0] = _outward_edge_tangent(
                        pa, e_vec, e_sq, vertices_host[opp0]
                    )
                    edge_outward_tangents[edge_id, 1] = _outward_edge_tangent(
                        pa, e_vec, e_sq, vertices_host[opp1]
                    )
        elif len(incident) > 2:
            edge_dihedral[edge_id] = max(
                _pair_dihedral_angle(
                    normals_host[incident[idx_a]],
                    normals_host[incident[idx_b]],
                    two_sided=two_sided,
                )
                for idx_a in range(len(incident))
                for idx_b in range(idx_a + 1, len(incident))
            )

    component_min_tid: dict[int, int] = {}
    for face_index in range(face_count):
        root = find(face_index)
        tid = int(triangle_ids_host[face_index])
        if root not in component_min_tid or tid < component_min_tid[root]:
            component_min_tid[root] = tid
    triangle_patch_ids = np.asarray(
        [component_min_tid[find(face_index)] for face_index in range(face_count)],
        dtype=np.int64,
    )
    return (
        edge_dihedral,
        edge_coplanar,
        edge_is_convex,
        edge_outward_tangents,
        triangle_patch_ids,
    )


def _classify_vertices(
    vertex_count: int,
    vertex_incident_edges: list[set[int]],
    vertex_incident_faces: list[list[int]],
    edge_coplanar: np.ndarray,
    edge_is_convex: np.ndarray,
    triangle_patch_ids: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    vertex_coplanar_interior = np.zeros((vertex_count,), dtype=np.bool_)
    vertex_has_convex_edge = np.zeros((vertex_count,), dtype=np.bool_)
    for vertex in range(vertex_count):
        inc_edges = vertex_incident_edges[vertex]
        inc_faces = vertex_incident_faces[vertex]
        if (
            len(inc_edges) >= 3
            and all(bool(edge_coplanar[eid]) for eid in inc_edges)
            and len({int(triangle_patch_ids[f]) for f in inc_faces}) == 1
        ):
            vertex_coplanar_interior[vertex] = True
        if any(bool(edge_is_convex[eid]) for eid in inc_edges):
            vertex_has_convex_edge[vertex] = True
    return vertex_coplanar_interior, vertex_has_convex_edge


def _build_mesh_topology(
    vertices_host: np.ndarray,
    triangles_host: np.ndarray,
    vertex_ids_host: np.ndarray,
    triangle_ids_host: np.ndarray,
    materials_host: np.ndarray,
    normals_host: np.ndarray,
    vertex_count: int,
    *,
    two_sided: bool,
    coplanar_dihedral_tolerance: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute canonical edge/vertex owners, dihedral angles, convexity, and coplanar patches."""
    face_count = triangles_host.shape[0]
    if face_count == 0:
        return (
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.full((vertex_count,), np.iinfo(np.int64).max, dtype=np.int64),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=normals_host.dtype),
            np.zeros((0,), dtype=np.bool_),
            np.zeros((vertex_count,), dtype=np.bool_),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.bool_),
            np.zeros((0, 2, 3), dtype=normals_host.dtype),
            np.zeros((vertex_count,), dtype=np.bool_),
        )

    (
        edge_ids,
        edge_endpoints,
        edge_owner,
        edge_incident_faces,
        vertex_owner,
        vertex_incident_edges,
        vertex_incident_faces,
    ) = _extract_edge_and_vertex_incidence(
        triangles_host, vertex_ids_host, triangle_ids_host, vertex_count
    )
    edge_face_counts = np.asarray(
        [len(faces) for faces in edge_incident_faces], dtype=np.int32
    )
    (
        edge_dihedral,
        edge_coplanar,
        edge_is_convex,
        edge_outward_tangents,
        triangle_patch_ids,
    ) = _classify_edges_and_patches(
        vertices_host,
        triangles_host,
        vertex_ids_host,
        triangle_ids_host,
        materials_host,
        normals_host,
        edge_endpoints,
        edge_incident_faces,
        two_sided=two_sided,
        coplanar_dihedral_tolerance=coplanar_dihedral_tolerance,
    )
    vertex_coplanar_interior, vertex_has_convex_edge = _classify_vertices(
        vertex_count,
        vertex_incident_edges,
        vertex_incident_faces,
        edge_coplanar,
        edge_is_convex,
        triangle_patch_ids,
    )
    return (
        edge_ids,
        edge_owner,
        vertex_owner,
        edge_face_counts,
        edge_dihedral.astype(normals_host.dtype),
        edge_coplanar,
        vertex_coplanar_interior,
        triangle_patch_ids,
        edge_is_convex,
        edge_outward_tangents.astype(normals_host.dtype),
        vertex_has_convex_edge,
    )


def _build_broadphase_index(
    bp_plan: TriangleWallBroadphasePlan,
    aabb_lower_host: np.ndarray,
    aabb_upper_host: np.ndarray,
    dtype: DTypeLike,
    plan_wall_id: str,
) -> TriangleWallBroadphaseIndex:
    """Build static KeyGroupPlan AABB cell index over reference triangle faces."""
    face_count = aabb_lower_host.shape[0]
    if face_count == 0:
        empty_groups = KeyGroupPlan(0, 1, 0, maximum_group_size=1).build(
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.bool_),
        )
        return TriangleWallBroadphaseIndex(
            plan=bp_plan,
            key_groups=empty_groups,
            incidence_faces=jnp.zeros((0,), dtype=jnp.int32),
            large_triangle_indices=jnp.zeros((0,), dtype=jnp.int32),
            grid_origin=jnp.zeros((3,), dtype=dtype),
            mesh_lower=jnp.zeros((3,), dtype=dtype),
            mesh_upper=jnp.zeros((3,), dtype=dtype),
            cell_widths=jnp.ones((3,), dtype=dtype),
            cell_strides=jnp.asarray((1, 1, 1), dtype=jnp.int32),
            stencil_offsets=jnp.zeros((1, 3), dtype=jnp.int32),
            stencil_span=jnp.ones((3,), dtype=jnp.int32),
            grid_shape=(1, 1, 1),
            cell_count=1,
            maximum_triangles_per_cell=1,
            maximum_candidates_per_particle=0,
            index_id=canonical_fingerprint(
                {
                    "kind": "triangle-wall-broadphase-index",
                    "wall": plan_wall_id,
                    "plan": bp_plan.plan_id,
                    "empty": True,
                }
            ),
        )

    mesh_lower = np.min(aabb_lower_host, axis=0).astype(np.float64)
    mesh_upper = np.max(aabb_upper_host, axis=0).astype(np.float64)
    mesh_span = mesh_upper - mesh_lower
    if bp_plan.cell_size is not None:
        base_h = bp_plan.cell_size
    else:
        extents = np.max(aabb_upper_host - aabb_lower_host, axis=-1)
        char_extent = max(
            float(np.percentile(extents, 75)),
            float(np.mean(extents)),
            1.0e-6,
        )
        base_h = max(2.0 * char_extent, float(np.max(mesh_span)) / 32.0, 1.0e-6)
        if bp_plan.query_radius is not None:
            base_h = max(base_h, bp_plan.query_radius / bp_plan.stencil_radius)

    shape_list: list[int] = []
    width_list: list[float] = []
    for axis in range(3):
        span = float(mesh_span[axis])
        if span <= 0.0:
            shape_list.append(1)
            width_list.append(max(base_h, 1.0))
        else:
            count_axis = max(int(np.floor(span / base_h)), 1)
            shape_list.append(count_axis)
            width_list.append(span / count_axis if count_axis > 1 else max(span, base_h))
    grid_shape = (shape_list[0], shape_list[1], shape_list[2])
    cell_count = prod(grid_shape)
    if cell_count > 2**30:
        raise ValueError(
            f"Triangle-wall broadphase grid has {cell_count} cells, exceeding 2^30."
        )
    cell_widths_host = np.asarray(width_list, dtype=np.float64)
    strides_host = np.asarray(
        (grid_shape[1] * grid_shape[2], grid_shape[2], 1), dtype=np.int32
    )
    stencil_span_tuple = tuple(
        min(2 * bp_plan.stencil_radius + 1, grid_shape[axis]) for axis in range(3)
    )
    stencil_offsets_host = np.asarray(
        tuple(
            product(
                range(stencil_span_tuple[0]),
                range(stencil_span_tuple[1]),
                range(stencil_span_tuple[2]),
            )
        ),
        dtype=np.int32,
    )

    cell_ids_list: list[int] = []
    face_ids_list: list[int] = []
    large_faces: list[int] = []
    grid_upper_idx = np.asarray(grid_shape, dtype=np.int64) - 1
    for face_idx in range(face_count):
        lo = np.clip(
            np.floor((aabb_lower_host[face_idx] - mesh_lower) / cell_widths_host).astype(
                np.int64
            ),
            0,
            grid_upper_idx,
        )
        hi = np.clip(
            np.floor((aabb_upper_host[face_idx] - mesh_lower) / cell_widths_host).astype(
                np.int64
            ),
            0,
            grid_upper_idx,
        )
        spanned = int(np.prod(hi - lo + 1))
        if spanned <= bp_plan.maximum_cells_per_triangle:
            for ix in range(int(lo[0]), int(hi[0]) + 1):
                for iy in range(int(lo[1]), int(hi[1]) + 1):
                    for iz in range(int(lo[2]), int(hi[2]) + 1):
                        cid = (
                            ix * int(strides_host[0])
                            + iy * int(strides_host[1])
                            + iz * int(strides_host[2])
                        )
                        cell_ids_list.append(cid)
                        face_ids_list.append(face_idx)
        else:
            large_faces.append(face_idx)

    incidence_count = len(cell_ids_list)
    if incidence_count > 0:
        cell_ids_arr = np.asarray(cell_ids_list, dtype=np.int32)
        face_ids_arr = np.asarray(face_ids_list, dtype=np.int32)
        _, counts = np.unique(cell_ids_arr, return_counts=True)
        occupied_cells = int(counts.size)
        max_occupancy = int(np.max(counts))
        cell_capacity = (
            max_occupancy
            if bp_plan.maximum_triangles_per_cell is None
            else bp_plan.maximum_triangles_per_cell
        )
        key_group_plan = KeyGroupPlan(
            incidence_count,
            max(occupied_cells, 1),
            max(cell_count - 1, 0),
            maximum_group_size=cell_capacity,
        )
        key_groups = key_group_plan.build(
            jnp.asarray(cell_ids_arr, dtype=jnp.int32),
            jnp.ones((incidence_count,), dtype=jnp.bool_),
            stable_ids=jnp.arange(incidence_count, dtype=jnp.int32),
        )
    else:
        face_ids_arr = np.zeros((0,), dtype=np.int32)
        cell_capacity = (
            1
            if bp_plan.maximum_triangles_per_cell is None
            else bp_plan.maximum_triangles_per_cell
        )
        key_groups = KeyGroupPlan(
            0, 1, max(cell_count - 1, 0), maximum_group_size=cell_capacity
        ).build(
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.bool_),
        )

    max_candidates = min(bp_plan.maximum_candidates_per_particle, face_count)
    index_id = canonical_fingerprint(
        {
            "kind": "triangle-wall-broadphase-index",
            "wall": plan_wall_id,
            "plan": bp_plan.plan_id,
            "grid_shape": list(grid_shape),
            "cell_widths": cell_widths_host.tolist(),
            "cell_capacity": cell_capacity,
            "max_candidates": max_candidates,
            "key_group_plan": key_groups.plan.plan_id,
            "large_face_count": len(large_faces),
        }
    )
    return TriangleWallBroadphaseIndex(
        plan=bp_plan,
        key_groups=key_groups,
        incidence_faces=jnp.asarray(face_ids_arr, dtype=jnp.int32),
        large_triangle_indices=jnp.asarray(large_faces, dtype=jnp.int32),
        grid_origin=jnp.asarray(mesh_lower, dtype=dtype),
        mesh_lower=jnp.asarray(mesh_lower, dtype=dtype),
        mesh_upper=jnp.asarray(mesh_upper, dtype=dtype),
        cell_widths=jnp.asarray(cell_widths_host, dtype=dtype),
        cell_strides=jnp.asarray(strides_host, dtype=jnp.int32),
        stencil_offsets=jnp.asarray(stencil_offsets_host, dtype=jnp.int32),
        stencil_span=jnp.asarray(stencil_span_tuple, dtype=jnp.int32),
        grid_shape=grid_shape,
        cell_count=cell_count,
        maximum_triangles_per_cell=cell_capacity,
        maximum_candidates_per_particle=max_candidates,
        index_id=index_id,
    )


@final
class TriangleWallPlan(StrictModule, NonTrainableState):
    vertices: Array
    triangles: Array
    triangle_material: Array
    vertex_ids: Array
    triangle_ids: Array
    broadphase: TriangleWallBroadphasePlan
    motion: PrescribedTriangleWallMotion
    coplanar_dihedral_tolerance: float = eqx.field(static=True)
    two_sided: bool = eqx.field(static=True)
    wall_id: str = eqx.field(static=True)

    def __init__(
        self,
        vertices: ArrayLike,
        triangles: ArrayLike,
        triangle_material: ArrayLike,
        /,
        *,
        two_sided: bool = False,
        vertex_ids: ArrayLike | None = None,
        triangle_ids: ArrayLike | None = None,
        area_tolerance: float = 1.0e-14,
        coplanar_dihedral_tolerance: float = 1.0e-3,
        broadphase: TriangleWallBroadphasePlan | None = None,
        motion: PrescribedTriangleWallMotion | None = None,
        wall_id: str | None = None,
    ) -> None:
        vertices_ = np.asarray(vertices)
        triangles_ = np.asarray(triangles)
        materials = np.asarray(triangle_material)
        vertex_ids_ = (
            np.arange(vertices_.shape[0], dtype=np.int64)
            if vertex_ids is None
            else np.asarray(vertex_ids)
        )
        triangle_ids_ = (
            np.arange(triangles_.shape[0], dtype=np.int64)
            if triangle_ids is None
            else np.asarray(triangle_ids)
        )
        if vertices_.ndim != 2 or vertices_.shape[1] != 3:
            raise ValueError("vertices must have shape (vertices,3).")
        if (
            triangles_.ndim != 2
            or triangles_.shape[1] != 3
            or not np.issubdtype(triangles_.dtype, np.integer)
        ):
            raise TypeError("triangles must have shape (faces,3) with integer indices.")
        if materials.shape != (triangles_.shape[0],) or not np.issubdtype(
            materials.dtype, np.integer
        ):
            raise TypeError("triangle_material must have face shape and integer dtype.")
        dihedral_tol = float(coplanar_dihedral_tolerance)
        if not np.isfinite(dihedral_tol) or dihedral_tol < 0.0 or dihedral_tol > np.pi:
            raise ValueError("coplanar_dihedral_tolerance must be in [0, pi].")
        broadphase_ = TriangleWallBroadphasePlan() if broadphase is None else broadphase
        if not isinstance(broadphase_, TriangleWallBroadphasePlan):
            raise TypeError("broadphase must be a TriangleWallBroadphasePlan or None.")
        motion_ = PrescribedTriangleWallMotion.static() if motion is None else motion
        if not isinstance(motion_, PrescribedTriangleWallMotion):
            raise TypeError("motion must be a PrescribedTriangleWallMotion or None.")
        if (
            np.any(~np.isfinite(vertices_))
            or np.any(triangles_ < 0)
            or np.any(triangles_ >= vertices_.shape[0])
            or np.any(materials < 0)
            or vertex_ids_.shape != (vertices_.shape[0],)
            or triangle_ids_.shape != (triangles_.shape[0],)
            or not np.issubdtype(vertex_ids_.dtype, np.integer)
            or not np.issubdtype(triangle_ids_.dtype, np.integer)
            or np.any(vertex_ids_ < 0)
            or np.any(triangle_ids_ < 0)
            or np.unique(vertex_ids_).size != vertex_ids_.size
            or np.unique(triangle_ids_).size != triangle_ids_.size
        ):
            raise ValueError("Triangle wall geometry/material/stable IDs are invalid.")
        if triangles_.shape[0] > 0:
            selected = vertices_[triangles_]
            cross = np.cross(
                selected[:, 1] - selected[:, 0], selected[:, 2] - selected[:, 0]
            )
            doubled_area = np.linalg.norm(cross, axis=-1)
            if np.any(doubled_area <= float(area_tolerance)):
                raise ValueError("Triangle wall contains a degenerate face.")
        generated = canonical_fingerprint(
            {
                "kind": "triangle-wall-plan",
                "values": array_tree_fingerprint(
                    {
                        "vertices": vertices_,
                        "triangles": triangles_,
                        "materials": materials,
                        "vertex_ids": vertex_ids_.astype(np.int64),
                        "triangle_ids": triangle_ids_.astype(np.int64),
                    }
                ),
                "two_sided": bool(two_sided),
                "coplanar_dihedral_tolerance": dihedral_tol,
                "broadphase": broadphase_.plan_id,
                "motion": motion_.motion_id,
            }
        )
        self.vertices = jnp.asarray(vertices_)
        self.triangles = jnp.asarray(triangles_, dtype=jnp.int32)
        self.triangle_material = jnp.asarray(materials, dtype=jnp.int32)
        self.vertex_ids = jnp.asarray(vertex_ids_, dtype=jnp.int64)
        self.triangle_ids = jnp.asarray(triangle_ids_, dtype=jnp.int64)
        self.broadphase = broadphase_
        self.motion = motion_
        self.coplanar_dihedral_tolerance = dihedral_tol
        self.two_sided = bool(two_sided)
        self.wall_id = generated if wall_id is None else str(wall_id)
        if not self.wall_id:
            raise ValueError("wall_id must be nonempty.")

    def prepare(self) -> PreparedTriangleWall:
        return PreparedTriangleWall(self)


@final
class PreparedTriangleWall(StrictModule, NonTrainableState):
    plan: TriangleWallPlan
    face_vertices: Array
    normals: Array
    aabb_lower: Array
    aabb_upper: Array
    triangle_ids: Array
    edge_ids: Array
    edge_owner_triangle_ids: Array
    vertex_owner_triangle_ids: Array
    edge_face_counts: Array
    edge_dihedral_angles: Array
    edge_is_coplanar_seam: Array
    vertex_is_coplanar_interior: Array
    triangle_patch_ids: Array
    edge_is_convex: Array
    edge_outward_tangents: Array
    vertex_has_convex_edge: Array
    broadphase: TriangleWallBroadphaseIndex
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: TriangleWallPlan, /) -> None:
        face_vertices = plan.vertices[plan.triangles]
        if face_vertices.shape[0] > 0:
            cross = jnp.cross(
                face_vertices[:, 1] - face_vertices[:, 0],
                face_vertices[:, 2] - face_vertices[:, 0],
            )
            normals = cross / jnp.linalg.norm(cross, axis=-1, keepdims=True)
            aabb_lower = jnp.min(face_vertices, axis=1)
            aabb_upper = jnp.max(face_vertices, axis=1)
        else:
            normals = jnp.zeros((0, 3), dtype=plan.vertices.dtype)
            aabb_lower = jnp.zeros((0, 3), dtype=plan.vertices.dtype)
            aabb_upper = jnp.zeros((0, 3), dtype=plan.vertices.dtype)

        (
            edge_ids,
            edge_owner,
            vertex_owner,
            edge_face_counts,
            edge_dihedral,
            edge_coplanar,
            vertex_coplanar,
            triangle_patch_ids,
            edge_is_convex,
            edge_outward_tangents,
            vertex_has_convex_edge,
        ) = _build_mesh_topology(
            np.asarray(plan.vertices, dtype=np.float64),
            np.asarray(plan.triangles, dtype=np.int32),
            np.asarray(plan.vertex_ids, dtype=np.int64),
            np.asarray(plan.triangle_ids, dtype=np.int64),
            np.asarray(plan.triangle_material, dtype=np.int32),
            np.asarray(normals),
            plan.vertices.shape[0],
            two_sided=plan.two_sided,
            coplanar_dihedral_tolerance=plan.coplanar_dihedral_tolerance,
        )
        broadphase_index = _build_broadphase_index(
            plan.broadphase,
            np.asarray(aabb_lower),
            np.asarray(aabb_upper),
            plan.vertices.dtype,
            plan.wall_id,
        )

        self.plan = plan
        self.face_vertices = face_vertices
        self.normals = normals
        self.aabb_lower = aabb_lower
        self.aabb_upper = aabb_upper
        self.triangle_ids = plan.triangle_ids
        self.edge_ids = jnp.asarray(edge_ids, dtype=jnp.int64)
        self.edge_owner_triangle_ids = jnp.asarray(edge_owner, dtype=jnp.int64)
        self.vertex_owner_triangle_ids = jnp.asarray(vertex_owner, dtype=jnp.int64)
        self.edge_face_counts = jnp.asarray(edge_face_counts, dtype=jnp.int32)
        self.edge_dihedral_angles = jnp.asarray(edge_dihedral, dtype=plan.vertices.dtype)
        self.edge_is_coplanar_seam = jnp.asarray(edge_coplanar, dtype=jnp.bool_)
        self.vertex_is_coplanar_interior = jnp.asarray(vertex_coplanar, dtype=jnp.bool_)
        self.triangle_patch_ids = jnp.asarray(triangle_patch_ids, dtype=jnp.int64)
        self.edge_is_convex = jnp.asarray(edge_is_convex, dtype=jnp.bool_)
        self.edge_outward_tangents = jnp.asarray(
            edge_outward_tangents, dtype=plan.vertices.dtype
        )
        self.vertex_has_convex_edge = jnp.asarray(vertex_has_convex_edge, dtype=jnp.bool_)
        self.broadphase = broadphase_index
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-triangle-wall",
                "plan": plan.wall_id,
                "broadphase_index": broadphase_index.index_id,
            }
        )

    @property
    def face_count(self) -> int:
        return self.face_vertices.shape[0]

    @property
    def uses_broadphase(self) -> bool:
        motion = self.plan.motion
        non_rigid_per_triangle = motion.mode == "per_triangle" and (
            motion.move_vertices or motion.triangle_initial_displacement is not None
        )
        return (
            not non_rigid_per_triangle
            and self.face_count > self.broadphase.plan.direct_face_threshold
        )

    @property
    def candidate_capacity_per_particle(self) -> int:
        return (
            self.broadphase.maximum_candidates_per_particle
            if self.uses_broadphase
            else self.face_count
        )

    def route_capacity(self, particle_capacity: int, /) -> int:
        if particle_capacity < 0:
            raise ValueError("particle_capacity must be nonnegative.")
        return particle_capacity * self.candidate_capacity_per_particle


def _segment_closest(point: Array, start: Array, end: Array, /) -> tuple[Array, Array]:
    direction = end - start
    denominator = jnp.sum(direction * direction, axis=-1)
    parameter = jnp.sum((point - start) * direction, axis=-1) / jnp.maximum(
        denominator, jnp.finfo(point.dtype).tiny
    )
    parameter = jnp.clip(parameter, 0.0, 1.0)
    return start + parameter[:, None] * direction, parameter


def _direct_candidates(
    particle_count: int,
    face_count: int,
    active_mask: Array,
    /,
) -> tuple[Array, Array, Array, TriangleWallBroadphaseEvidence]:
    owner = jnp.broadcast_to(
        jnp.arange(particle_count, dtype=jnp.int32)[:, None],
        (particle_count, face_count),
    )
    face = jnp.broadcast_to(
        jnp.arange(face_count, dtype=jnp.int32)[None, :],
        (particle_count, face_count),
    )
    candidate_valid = jnp.broadcast_to(active_mask[:, None], (particle_count, face_count))
    total_candidates = jnp.sum(candidate_valid, dtype=jnp.int32)
    max_required = jnp.where(
        jnp.any(active_mask),
        jnp.asarray(face_count, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    evidence = TriangleWallBroadphaseEvidence(
        used_broadphase=jnp.asarray(False),
        candidate_count=total_candidates,
        candidate_capacity=particle_count * face_count,
        maximum_candidates_required=max_required,
        candidate_overflow=jnp.asarray(False),
        stencil_overflow=jnp.asarray(False),
        cell_overflow=jnp.asarray(False),
        overflow=jnp.asarray(False),
        successful=jnp.asarray(True),
    )
    return owner, face, candidate_valid, evidence


def _broadphase_candidates(
    wall: PreparedTriangleWall,
    local_positions: Array,
    radii: Array,
    active_mask: Array,
    aabb_tolerance: float,
    /,
) -> tuple[Array, Array, Array, TriangleWallBroadphaseEvidence]:
    bp = wall.broadphase
    particle_count = local_positions.shape[0]
    face_count = wall.face_count
    candidate_capacity = bp.maximum_candidates_per_particle
    dtype = local_positions.dtype
    reach = radii + jnp.asarray(bp.plan.search_margin + aabb_tolerance, dtype=dtype)
    origin = bp.grid_origin.astype(dtype)
    widths = bp.cell_widths.astype(dtype)
    mesh_lower = bp.mesh_lower.astype(dtype)
    mesh_upper = bp.mesh_upper.astype(dtype)
    grid_shape_arr = jnp.asarray(bp.grid_shape, dtype=jnp.int32)
    grid_max = grid_shape_arr - 1

    finite = jnp.all(jnp.isfinite(local_positions), axis=-1) & jnp.isfinite(reach)
    safe_pos = jnp.where(finite[:, None], local_positions, origin[None, :])
    safe_reach = jnp.where(finite, jnp.maximum(reach, 0.0), 0.0)
    in_mesh_box = (
        active_mask
        & finite
        & jnp.all(
            (safe_pos + safe_reach[:, None] >= mesh_lower[None, :])
            & (safe_pos - safe_reach[:, None] <= mesh_upper[None, :]),
            axis=-1,
        )
    )
    raw_lo = jax.lax.stop_gradient(
        jnp.floor(
            (safe_pos - safe_reach[:, None] - origin[None, :]) / widths[None, :]
        ).astype(jnp.int32)
    )
    raw_hi = jax.lax.stop_gradient(
        jnp.floor(
            (safe_pos + safe_reach[:, None] - origin[None, :]) / widths[None, :]
        ).astype(jnp.int32)
    )
    c_lo = jnp.clip(raw_lo, 0, grid_max[None, :])
    c_hi = jnp.clip(raw_hi, 0, grid_max[None, :])
    stencil_overflow = jnp.any(
        in_mesh_box & jnp.any((c_hi - c_lo) >= bp.stencil_span[None, :], axis=-1)
    )

    cell_coords = c_lo[:, None, :] + bp.stencil_offsets[None, :, :]
    cell_in_bounds = (
        in_mesh_box[:, None]
        & jnp.all(cell_coords >= 0, axis=-1)
        & jnp.all(cell_coords < grid_shape_arr[None, None, :], axis=-1)
        & jnp.all(cell_coords <= c_hi[:, None, :], axis=-1)
    )
    safe_coords = jnp.clip(cell_coords, 0, grid_max[None, None, :])
    cell_ids = jnp.sum(
        safe_coords * bp.cell_strides[None, None, :], axis=-1, dtype=jnp.int32
    )
    lookup = bp.key_groups.lookup(cell_ids, valid=cell_in_bounds)
    group_starts = bp.key_groups.group_starts[lookup.group_slots]
    group_counts = bp.key_groups.group_counts[lookup.group_slots]
    member_ranks = jnp.arange(bp.maximum_triangles_per_cell, dtype=jnp.int32)
    incidence_capacity = bp.incidence_faces.shape[0]
    if incidence_capacity > 0:
        sorted_positions = jnp.clip(
            group_starts[..., None] + member_ranks[None, None, :],
            0,
            incidence_capacity - 1,
        )
        logical_items = bp.key_groups.storage_to_logical[sorted_positions]
        cell_faces = bp.incidence_faces[logical_items]
        cell_valid = lookup.supported[..., None] & (
            member_ranks[None, None, :] < group_counts[..., None]
        )
        raw_faces = cell_faces.reshape((particle_count, -1))
        raw_valid = cell_valid.reshape((particle_count, -1))
    else:
        raw_faces = jnp.zeros((particle_count, 0), dtype=jnp.int32)
        raw_valid = jnp.zeros((particle_count, 0), dtype=jnp.bool_)

    if bp.large_triangle_indices.shape[0] > 0:
        large_faces = jnp.broadcast_to(
            bp.large_triangle_indices[None, :],
            (particle_count, bp.large_triangle_indices.shape[0]),
        )
        large_valid = jnp.broadcast_to(
            in_mesh_box[:, None],
            (particle_count, bp.large_triangle_indices.shape[0]),
        )
        raw_faces = jnp.concatenate((raw_faces, large_faces), axis=1)
        raw_valid = jnp.concatenate((raw_valid, large_valid), axis=1)

    aabb_lower = wall.aabb_lower.astype(dtype)
    aabb_upper = wall.aabb_upper.astype(dtype)

    def select_particle(
        pos_p: Array, reach_p: Array, faces_p: Array, valid_p: Array
    ) -> tuple[Array, Array, Array]:
        if candidate_capacity == 0 or faces_p.shape[0] == 0:
            return (
                jnp.zeros((candidate_capacity,), dtype=jnp.int32),
                jnp.zeros((candidate_capacity,), dtype=jnp.bool_),
                jnp.asarray(0, dtype=jnp.int32),
            )
        clamped = jnp.clip(pos_p[None, :], aabb_lower[faces_p], aabb_upper[faces_p])
        diff = pos_p[None, :] - clamped
        aabb_hit = jnp.sum(diff * diff, axis=-1) <= reach_p * reach_p
        hit_valid = valid_p & aabb_hit
        sentinel = jnp.asarray(face_count, dtype=jnp.int32)
        sortable = jnp.where(hit_valid, faces_p, sentinel)
        sorted_faces = jnp.sort(sortable)
        is_unique = (sorted_faces < sentinel) & jnp.concatenate(
            (jnp.asarray([True]), sorted_faces[1:] != sorted_faces[:-1])
        )
        unique_count = jnp.sum(is_unique, dtype=jnp.int32)
        selected_positions = jax.lax.stop_gradient(
            jnp.nonzero(is_unique, size=candidate_capacity, fill_value=0)[0]
        )
        selected_faces = sorted_faces[selected_positions]
        selected_valid = jnp.arange(candidate_capacity, dtype=jnp.int32) < jnp.minimum(
            unique_count, candidate_capacity
        )
        selected_faces = jnp.where(selected_valid, selected_faces, 0)
        return selected_faces, selected_valid, unique_count

    selected_faces, selected_valid, unique_counts = jax.vmap(select_particle)(
        safe_pos, safe_reach, raw_faces, raw_valid
    )
    owner = jnp.broadcast_to(
        jnp.arange(particle_count, dtype=jnp.int32)[:, None],
        (particle_count, candidate_capacity),
    )
    max_required = (
        jnp.max(unique_counts) if particle_count > 0 else jnp.asarray(0, dtype=jnp.int32)
    )
    candidate_overflow = jnp.any(unique_counts > candidate_capacity)
    cell_overflow = ~bp.key_groups.evidence.successful
    overflow = candidate_overflow | stencil_overflow | cell_overflow
    evidence = TriangleWallBroadphaseEvidence(
        used_broadphase=jnp.asarray(True),
        candidate_count=jnp.sum(selected_valid, dtype=jnp.int32),
        candidate_capacity=particle_count * candidate_capacity,
        maximum_candidates_required=max_required.astype(jnp.int32),
        candidate_overflow=candidate_overflow,
        stencil_overflow=stencil_overflow,
        cell_overflow=cell_overflow,
        overflow=overflow,
        successful=~overflow,
    )
    return owner, selected_faces, selected_valid, evidence


def _deduplicate_coplanar_contacts(
    valid_raw: Array,
    is_face: Array,
    is_patch_interior: Array,
    feature_owned: Array,
    is_convex_ext_vertex: Array,
    vertex_ids: Array,
    patch_ids: Array,
    distance: Array,
    triangle_ids: Array,
    tie_tolerance: float,
    /,
) -> tuple[Array, Array]:
    """Deduplicate coplanar seam and convex-vertex contacts per particle deterministically."""
    slot_count = valid_raw.shape[1]
    if slot_count == 0:
        return valid_raw, valid_raw

    def dedup_particle(
        p_valid: Array,
        p_face: Array,
        p_interior: Array,
        p_owned: Array,
        p_convex_vtx: Array,
        p_vid: Array,
        p_patch: Array,
        p_dist: Array,
        p_tid: Array,
    ) -> tuple[Array, Array]:
        patch_cand = p_valid & p_interior & (p_face | p_owned)
        ext_cand = p_valid & ~p_interior & ~p_convex_vtx & p_owned
        order = jnp.lexsort((p_tid, ~p_face, p_patch))
        s_valid = p_valid[order]
        s_patch = p_patch[order]
        s_patch_cand = patch_cand[order]
        s_is_face = p_face[order] & s_patch_cand
        s_dist = p_dist[order]
        s_ext = ext_cand[order]
        group = (
            jnp.cumsum(
                jnp.concatenate((jnp.asarray([True]), s_patch[1:] != s_patch[:-1]))
            )
            - 1
        )
        group_has_face = (
            jnp.zeros((slot_count,), dtype=jnp.int32)
            .at[group]
            .max(s_is_face.astype(jnp.int32))
            > 0
        )
        s_competing = s_patch_cand & jnp.where(group_has_face[group], s_is_face, True)
        # Compare against the closest valid feature anywhere in the patch (including
        # exterior boundary edges/vertices) so interior coplanar seams cannot emit
        # spurious contacts when the sphere projects outside the patch.
        min_all_dist = (
            jnp.full((slot_count,), jnp.inf, dtype=s_dist.dtype)
            .at[group]
            .min(jnp.where(s_valid, s_dist, jnp.inf))
        )
        near_best = s_competing & (s_dist <= min_all_dist[group] + tie_tolerance)
        ranks = jnp.arange(slot_count, dtype=jnp.int32)
        first_rank = (
            jnp.full((slot_count,), slot_count, dtype=jnp.int32)
            .at[group]
            .min(jnp.where(near_best, ranks, slot_count))
        )
        s_patch_winner = near_best & (ranks == first_rank[group])
        group_has_patch_winner = (
            jnp.zeros((slot_count,), dtype=jnp.int32)
            .at[group]
            .max(s_patch_winner.astype(jnp.int32))
            > 0
        )
        s_ext_winner = s_ext & ~group_has_patch_winner[group]
        patch_won_by_slot = (
            jnp.zeros((slot_count,), dtype=jnp.bool_)
            .at[order]
            .set(group_has_patch_winner[group])
        )

        # For exterior vertices incident to convex edges, dynamically select the
        # lowest triangle_id among front-valid incident faces hitting that vertex.
        vtx_cand = p_valid & p_convex_vtx & ~patch_won_by_slot
        v_order = jnp.lexsort((p_tid, p_vid))
        sv_vid = p_vid[v_order]
        sv_cand = vtx_cand[v_order]
        v_group = (
            jnp.cumsum(jnp.concatenate((jnp.asarray([True]), sv_vid[1:] != sv_vid[:-1])))
            - 1
        )
        v_first = (
            jnp.full((slot_count,), slot_count, dtype=jnp.int32)
            .at[v_group]
            .min(jnp.where(sv_cand, ranks, slot_count))
        )
        sv_winner = sv_cand & (ranks == v_first[v_group])
        vtx_winner = jnp.zeros((slot_count,), dtype=jnp.bool_).at[v_order].set(sv_winner)

        base_valid = (
            jnp.zeros((slot_count,), dtype=jnp.bool_)
            .at[order]
            .set(s_patch_winner | s_ext_winner)
        )
        final_valid = base_valid | vtx_winner
        use_patch_key = (
            jnp.zeros((slot_count,), dtype=jnp.bool_).at[order].set(s_patch_winner)
        )
        return final_valid, use_patch_key

    return jax.vmap(dedup_particle)(
        valid_raw,
        is_face,
        is_patch_interior,
        feature_owned,
        is_convex_ext_vertex,
        vertex_ids,
        patch_ids,
        distance,
        triangle_ids,
    )


def _wall_contact_velocities(
    wall_kinematics: TriangleWallKinematics | None,
    face_vertices_world: Array,
    face_indices: Array,
    closest_world: Array,
    normal_world: Array,
    /,
) -> tuple[Array, Array]:
    dtype = closest_world.dtype
    zeros = jnp.zeros_like(closest_world)
    if wall_kinematics is None:
        return zeros, zeros
    moved_ref = wall_kinematics.reference_point.astype(
        dtype
    ) + wall_kinematics.translation.astype(dtype)
    lin_vel = wall_kinematics.linear_velocity.astype(dtype)
    ang_vel = wall_kinematics.angular_velocity.astype(dtype)
    wall_vel = lin_vel[None, :] + jnp.cross(
        ang_vel[None, :], closest_world - moved_ref[None, :]
    )
    wall_omega = jnp.broadcast_to(ang_vel[None, :], closest_world.shape)

    conveyor_vel = wall_kinematics.conveyor_velocity.astype(dtype)
    if wall_kinematics.project_conveyor_tangential:
        conv_normal = jnp.sum(conveyor_vel[None, :] * normal_world, axis=-1)
        wall_vel = wall_vel + (
            conveyor_vel[None, :] - conv_normal[:, None] * normal_world
        )
    else:
        wall_vel = wall_vel + conveyor_vel[None, :]

    if wall_kinematics.triangle_linear_velocity is not None:
        tri_vel = wall_kinematics.triangle_linear_velocity.astype(dtype)[face_indices]
        if wall_kinematics.project_conveyor_tangential:
            tri_normal = jnp.sum(tri_vel * normal_world, axis=-1)
            tri_vel = tri_vel - tri_normal[:, None] * normal_world
        wall_vel = wall_vel + tri_vel

    if wall_kinematics.triangle_angular_velocity is not None:
        tri_omega = wall_kinematics.triangle_angular_velocity.astype(dtype)[face_indices]
        face_centroids = jnp.mean(face_vertices_world[face_indices], axis=1)
        wall_vel = wall_vel + jnp.cross(tri_omega, closest_world - face_centroids)
        wall_omega = wall_omega + tri_omega

    return wall_vel, wall_omega


def sphere_triangle_contact_geometry(
    bodies: PreparedRigidSphereSet,
    kinematics: RigidBodyKinematics,
    wall: PreparedTriangleWall,
    /,
    *,
    feature_tolerance: float = 1.0e-10,
    distance_tolerance: float = 1.0e-12,
    radii: Array | None = None,
    active_mask: Array | None = None,
    use_broadphase: bool | None = None,
    wall_motion: PrescribedTriangleWallMotion | None = None,
    wall_kinematics: TriangleWallKinematics | None = None,
    time: ArrayLike = 0.0,
    motion_args: TriangleWallServoState | None = None,
) -> TriangleWallContactResult:
    if bodies.ambient_dimension != 3:
        raise ValueError("Triangle wall contact currently requires 3-D spheres.")
    dtype = kinematics.position.dtype
    count = bodies.capacity
    faces = wall.face_count
    physical_radii = bodies.radii if radii is None else radii
    physical_active = bodies.particles.active_mask if active_mask is None else active_mask

    resolved_kinematics = wall_kinematics
    if resolved_kinematics is None:
        selected_motion = wall.plan.motion if wall_motion is None else wall_motion
        if selected_motion.mode != "static":
            resolved_kinematics = selected_motion.evaluate(
                wall, time, args=motion_args, dtype=dtype
            )

    motion_valid = (
        jnp.asarray(True)
        if resolved_kinematics is None
        else jnp.asarray(resolved_kinematics.valid, dtype=jnp.bool_)
    )
    is_rigid_motion = (
        True if resolved_kinematics is None else resolved_kinematics.is_rigid
    )
    selected_broadphase = (
        wall.uses_broadphase if use_broadphase is None else bool(use_broadphase)
    )
    if selected_broadphase and not is_rigid_motion:
        raise ValueError(
            "Triangle wall broadphase requires rigid wall motion; pass "
            "use_broadphase=False or configure the non-rigid motion on TriangleWallPlan."
        )

    if resolved_kinematics is not None and is_rigid_motion:
        ref = resolved_kinematics.reference_point.astype(dtype)
        moved_ref = ref + resolved_kinematics.translation.astype(dtype)
        wall_rot = resolved_kinematics.rotation.astype(dtype)
        query_positions = (
            contract("ji,nj->ni", wall_rot, kinematics.position - moved_ref[None, :])
            + ref[None, :]
        )
        query_face_vertices = wall.face_vertices.astype(dtype)
        query_normals = wall.normals.astype(dtype)
        face_vertices_world = (
            contract(
                "ij,fvj->fvi",
                wall_rot,
                query_face_vertices - ref[None, None, :],
            )
            + moved_ref[None, None, :]
        )
    elif (
        resolved_kinematics is not None
        and resolved_kinematics.triangle_displacement is not None
    ):
        disp = resolved_kinematics.triangle_displacement.astype(dtype)
        query_positions = kinematics.position
        query_face_vertices = wall.face_vertices.astype(dtype) + disp[:, None, :]
        query_normals = wall.normals.astype(dtype)
        face_vertices_world = query_face_vertices
        wall_rot = jnp.eye(3, dtype=dtype)
        ref = jnp.zeros((3,), dtype=dtype)
        moved_ref = ref
    else:
        query_positions = kinematics.position
        query_face_vertices = wall.face_vertices.astype(dtype)
        query_normals = wall.normals.astype(dtype)
        face_vertices_world = query_face_vertices
        wall_rot = jnp.eye(3, dtype=dtype)
        ref = jnp.zeros((3,), dtype=dtype)
        moved_ref = ref

    if selected_broadphase:
        owner_grid, face_grid, candidate_valid_grid, bp_evidence = _broadphase_candidates(
            wall,
            query_positions,
            physical_radii,
            physical_active,
            feature_tolerance + distance_tolerance,
        )
    else:
        owner_grid, face_grid, candidate_valid_grid, bp_evidence = _direct_candidates(
            count, faces, physical_active
        )

    slot_count = owner_grid.shape[1]
    owner = owner_grid.reshape((-1,))
    face = face_grid.reshape((-1,))
    candidate_valid = candidate_valid_grid.reshape((-1,))
    center_query = query_positions[owner]
    center_world = kinematics.position[owner]
    radius = physical_radii[owner]
    vertices = query_face_vertices[face]
    a, b, c = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    face_normal_query = query_normals[face]
    signed_plane = jnp.sum((center_query - a) * face_normal_query, axis=-1)
    projection = center_query - signed_plane[:, None] * face_normal_query
    v0 = b - a
    v1 = c - a
    v2 = projection - a
    d00 = jnp.sum(v0 * v0, axis=-1)
    d01 = jnp.sum(v0 * v1, axis=-1)
    d11 = jnp.sum(v1 * v1, axis=-1)
    d20 = jnp.sum(v2 * v0, axis=-1)
    d21 = jnp.sum(v2 * v1, axis=-1)
    denominator = d00 * d11 - d01 * d01
    safe_denom = jnp.where(jnp.abs(denominator) > 0.0, denominator, 1.0)
    bary_b = (d11 * d20 - d01 * d21) / safe_denom
    bary_c = (d00 * d21 - d01 * d20) / safe_denom
    bary_a = 1.0 - bary_b - bary_c
    inside = (
        (bary_a >= -feature_tolerance)
        & (bary_b >= -feature_tolerance)
        & (bary_c >= -feature_tolerance)
    )
    ab, tab = _segment_closest(center_query, a, b)
    bc, tbc = _segment_closest(center_query, b, c)
    ca, tca = _segment_closest(center_query, c, a)
    candidates = jnp.stack((projection, ab, bc, ca), axis=1)
    candidate_mask = jnp.stack(
        (inside, jnp.ones_like(inside), jnp.ones_like(inside), jnp.ones_like(inside)),
        axis=1,
    )
    distance_squared = jnp.sum((center_query[:, None, :] - candidates) ** 2, axis=-1)
    distance_squared = jnp.where(candidate_mask, distance_squared, jnp.inf)
    selected = jnp.argmin(distance_squared, axis=1)
    closest_query = jnp.take_along_axis(candidates, selected[:, None, None], axis=1)[:, 0]
    edge_parameter = jnp.stack((jnp.zeros_like(tab), tab, tbc, tca), axis=1)
    selected_parameter = jnp.take_along_axis(edge_parameter, selected[:, None], axis=1)[
        :, 0
    ]
    feature = selected.astype(jnp.int32)
    feature = jnp.where(
        (selected > 0) & (selected_parameter <= feature_tolerance),
        jnp.asarray((0, 4, 5, 6), dtype=jnp.int32)[selected],
        feature,
    )
    feature = jnp.where(
        (selected > 0) & (selected_parameter >= 1.0 - feature_tolerance),
        jnp.asarray((0, 5, 6, 4), dtype=jnp.int32)[selected],
        feature,
    )
    separation_query = center_query - closest_query
    separation_sq = jnp.sum(separation_query * separation_query, axis=-1)
    nonzero_sep = separation_sq > 0.0
    distance = jnp.where(
        nonzero_sep,
        jnp.sqrt(jnp.where(nonzero_sep, separation_sq, 1.0)),
        0.0,
    )
    positive = distance > distance_tolerance
    separation_normal_query = (
        separation_query / jnp.where(positive, distance, 1.0)[:, None]
    )
    # For convex edge/vertex contacts (feature > 0), use true radial unit separation
    # vector when distance > 0, smoothly falling back to face normal at exact zero.
    use_separation = positive & (wall.plan.two_sided | (feature > 0))
    normal_query = jnp.where(
        use_separation[:, None], separation_normal_query, face_normal_query
    )
    if resolved_kinematics is not None and is_rigid_motion:
        closest = (
            contract("ij,nj->ni", wall_rot, closest_query - ref[None, :])
            + moved_ref[None, :]
        )
        normal = contract("ij,nj->ni", wall_rot, normal_query)
    else:
        closest = closest_query
        normal = normal_query

    gap = distance - radius
    overlap = jnp.maximum(-gap, 0.0)
    active_owner = physical_active[owner] & candidate_valid
    degenerate = active_owner & (overlap > 0.0) & ~positive
    edge_index = jnp.clip(feature - 1, 0, 2)
    vertex_local = jnp.clip(feature - 4, 0, 2)
    edge_id = wall.edge_ids[face, edge_index]
    vertex_index = wall.plan.triangles[face, vertex_local]
    vertex_id = wall.plan.vertex_ids[vertex_index]
    is_face = feature == 0
    is_edge = (feature >= 1) & (feature <= 3)
    is_vertex = feature >= 4
    edge_seam = wall.edge_is_coplanar_seam[edge_id]
    vertex_interior = wall.vertex_is_coplanar_interior[vertex_index]
    is_patch_interior = is_face | (is_edge & edge_seam) | (is_vertex & vertex_interior)
    is_convex_ext_vertex = (
        is_vertex & ~vertex_interior & wall.vertex_has_convex_edge[vertex_index]
    )

    edge_convex = wall.edge_is_convex[edge_id]
    edge_tangents = wall.edge_outward_tangents[edge_id].astype(dtype)
    edge_in_voronoi = (
        jnp.sum(separation_query * edge_tangents[:, 0, :], axis=-1) >= -feature_tolerance
    ) & (
        jnp.sum(separation_query * edge_tangents[:, 1, :], axis=-1) >= -feature_tolerance
    )
    front = wall.plan.two_sided | jnp.where(
        is_edge & edge_convex,
        edge_in_voronoi,
        signed_plane >= -feature_tolerance,
    )

    feature_owned = jnp.where(
        is_face,
        True,
        jnp.where(
            is_edge,
            wall.edge_owner_triangle_ids[edge_id] == wall.triangle_ids[face],
            wall.vertex_owner_triangle_ids[vertex_index] == wall.triangle_ids[face],
        ),
    )
    valid_pre_dedup = active_owner & front & ~degenerate
    patch_ids = wall.triangle_patch_ids[face]
    triangle_ids = wall.triangle_ids[face]

    valid_grid, use_patch_key_grid = _deduplicate_coplanar_contacts(
        valid_pre_dedup.reshape((count, slot_count)),
        is_face.reshape((count, slot_count)),
        is_patch_interior.reshape((count, slot_count)),
        feature_owned.reshape((count, slot_count)),
        is_convex_ext_vertex.reshape((count, slot_count)),
        vertex_id.reshape((count, slot_count)),
        patch_ids.reshape((count, slot_count)),
        distance.reshape((count, slot_count)),
        triangle_ids.reshape((count, slot_count)),
        feature_tolerance,
    )
    valid = valid_grid.reshape((-1,))
    use_patch_key = use_patch_key_grid.reshape((-1,))

    feature_kind = jnp.where(use_patch_key, 0, jnp.where(is_edge, 1, 2))
    feature_id = jnp.where(
        use_patch_key,
        patch_ids,
        jnp.where(is_edge, edge_id, vertex_id),
    )
    object_id = jnp.where(use_patch_key, patch_ids, 0)

    owner_arm = closest - center_world
    particle_contact_velocity = kinematics.velocity[owner] + sphere_spin_velocity(
        kinematics.angular_velocity[owner], owner_arm, 3
    )
    wall_contact_velocity, wall_angular_velocity = _wall_contact_velocities(
        resolved_kinematics, face_vertices_world, face, closest, normal
    )
    relative_velocity = particle_contact_velocity - wall_contact_velocity
    normal_velocity = jnp.sum(relative_velocity * normal, axis=-1)
    tangent_velocity = relative_velocity - normal_velocity[:, None] * normal
    key = particle_wall_interaction_keys(
        bodies.particles.particle_ids[owner],
        object_id,
        feature_kind,
        feature_id,
        valid,
    )
    successful = ~jnp.any(degenerate) & bp_evidence.successful & motion_valid
    geometry = RigidContactGeometry(
        jnp.where(valid[:, None], normal, 0.0),
        jnp.where(valid, gap, 0.0),
        jnp.where(valid, overlap, 0.0),
        jnp.where(valid, radius, 0.0),
        jnp.where(valid[:, None], closest, 0.0),
        jnp.where(valid[:, None], owner_arm, 0.0),
        jnp.zeros_like(owner_arm),
        jnp.where(valid[:, None], owner_arm, 0.0),
        jnp.zeros_like(owner_arm),
        jnp.where(valid[:, None], relative_velocity, 0.0),
        jnp.where(valid, normal_velocity, 0.0),
        jnp.where(valid[:, None], tangent_velocity, 0.0),
        kinematics.angular_velocity[owner],
        jnp.where(valid[:, None], wall_angular_velocity, 0.0),
        key,
        feature,
        feature,
        valid,
        degenerate.astype(jnp.int32),
        jnp.minimum(
            jnp.min(jnp.abs(jnp.stack((bary_a, bary_b, bary_c), axis=-1)), axis=-1),
            jnp.abs(distance),
        ),
        successful,
        "rigid-contact:sphere-triangle-wall",
        owner,
        -jnp.ones_like(owner),
        jnp.where(valid[:, None], normal, 0.0),
        jnp.ones_like(gap),
        jnp.ones_like(valid),
        jnp.where(valid, jnp.abs(distance), jnp.inf),
        jnp.zeros_like(gap),
    )
    return TriangleWallContactResult(
        geometry,
        owner,
        face,
        bodies.material_ids[owner],
        wall.plan.triangle_material[face],
        wall.prepared_id,
        jnp.where(valid[:, None], wall_contact_velocity, 0.0),
        jnp.where(valid[:, None], wall_angular_velocity, 0.0),
        bp_evidence,
    )


@final
class TriangleWallContactResult(StrictModule):
    geometry: RigidContactGeometry
    owner_indices: Array
    triangle_indices: Array
    particle_material: Array
    wall_material: Array
    wall_id: str = eqx.field(static=True)
    wall_contact_velocity: Array
    wall_angular_velocity: Array
    broadphase_evidence: TriangleWallBroadphaseEvidence


__all__ = [
    "PreparedTriangleWall",
    "PrescribedTriangleWallMotion",
    "TriangleWallBroadphaseEvidence",
    "TriangleWallBroadphaseIndex",
    "TriangleWallBroadphasePlan",
    "TriangleWallContactResult",
    "TriangleWallKinematics",
    "TriangleWallMotionMode",
    "TriangleWallPlan",
    "TriangleWallServoMode",
    "TriangleWallServoState",
    "sphere_triangle_contact_geometry",
]
