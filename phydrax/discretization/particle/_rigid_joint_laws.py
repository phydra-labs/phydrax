#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from enum import StrEnum
from typing import assert_never, final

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
from ...circuit._coupled_inductance import (
    CoupledInductancePlan,
    CoupledInductanceStepResult,
    PreparedCoupledInductance,
)
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve_checked,
    TolerancePolicy,
)
from ...typing import checked, parse
from ._articulated_multidof_laws import (
    _clamp_implicit_drive_terms,
    clamp_drive_impulse_envelope,
    DriveEnvelopeClampResult,
    JointDriveMode,
    JointDrivePerformanceEnvelope,
)
from ._reduced_articulation import PreparedReducedArticulation
from ._rigid_body import (
    _quaternion_conjugate,
    _quaternion_multiply,
    _quaternion_relative_rotation_vector,
    _quaternion_retract,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ._rigid_joint_coordinates import (
    reduced_scalar_joint_coordinate_dofs,
    reduced_scalar_joint_dofs,
)
from ._rigid_joints import PreparedRigidJointGraph, RigidJointKind


class RigidJointCoordinate(StrEnum):
    FIXED_TRANSLATION = "fixed-translation"
    FIXED_ROTATION = "fixed-rotation"
    BALL_ANCHOR = "ball-anchor"
    BALL_ORIENTATION = "ball-orientation"
    HINGE_ANCHOR = "hinge-anchor"
    HINGE_AXIAL = "hinge-axial"
    PRISMATIC_AXIAL = "prismatic-axial"


_COORDINATE_DIMENSIONS = {
    RigidJointCoordinate.FIXED_TRANSLATION: 3,
    RigidJointCoordinate.FIXED_ROTATION: 3,
    RigidJointCoordinate.BALL_ANCHOR: 3,
    RigidJointCoordinate.BALL_ORIENTATION: 3,
    RigidJointCoordinate.HINGE_ANCHOR: 3,
    RigidJointCoordinate.HINGE_AXIAL: 1,
    RigidJointCoordinate.PRISMATIC_AXIAL: 1,
}
_COORDINATE_JOINT_KINDS = {
    RigidJointCoordinate.FIXED_TRANSLATION: RigidJointKind.FIXED,
    RigidJointCoordinate.FIXED_ROTATION: RigidJointKind.FIXED,
    RigidJointCoordinate.BALL_ANCHOR: RigidJointKind.BALL,
    RigidJointCoordinate.BALL_ORIENTATION: RigidJointKind.BALL,
    RigidJointCoordinate.HINGE_ANCHOR: RigidJointKind.HINGE,
    RigidJointCoordinate.HINGE_AXIAL: RigidJointKind.HINGE,
    RigidJointCoordinate.PRISMATIC_AXIAL: RigidJointKind.PRISMATIC,
}
_FREE_COORDINATES = frozenset(
    (
        RigidJointCoordinate.BALL_ORIENTATION,
        RigidJointCoordinate.HINGE_AXIAL,
        RigidJointCoordinate.PRISMATIC_AXIAL,
    )
)
_SCALAR_AXIAL_COORDINATES = frozenset(
    (RigidJointCoordinate.HINGE_AXIAL, RigidJointCoordinate.PRISMATIC_AXIAL)
)


def _joint_identifiers(value: ArrayLike, /) -> np.ndarray:
    identifiers = np.asarray(value)
    if identifiers.ndim != 1:
        raise ValueError("joint_ids must be a vector.")
    if not np.issubdtype(identifiers.dtype, np.integer):
        raise TypeError("joint_ids must contain integers.")
    identifiers = identifiers.astype(np.int64, copy=False)
    if np.unique(identifiers).size != identifiers.size:
        raise ValueError("joint_ids must be unique within a law plan.")
    return identifiers


def _coordinate_dimension(coordinate: RigidJointCoordinate, /) -> int:
    if not isinstance(coordinate, RigidJointCoordinate):
        raise TypeError("coordinate must be a RigidJointCoordinate.")
    return _COORDINATE_DIMENSIONS[coordinate]


def _coordinate_values(
    name: str,
    value: ArrayLike,
    count: int,
    dimension: int,
    /,
    *,
    positive: bool = False,
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    shape = (count, dimension)
    if values.ndim == 0:
        values = np.full(shape, values, dtype=values.dtype)
    elif dimension == 1 and values.shape == (count,):
        values = values[:, None]
    elif values.shape == (dimension,):
        values = np.broadcast_to(values, shape).copy()
    elif values.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite.")
    if positive and np.any(values <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    return values


def _scalar_values(
    name: str,
    value: ArrayLike,
    count: int,
    /,
    *,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.full((count,), values, dtype=values.dtype)
    elif values.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},).")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and np.any(values < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    if positive and np.any(values <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    return values


def _positive_semidefinite_matrices(
    name: str,
    value: ArrayLike,
    count: int,
    dimension: int,
    /,
) -> np.ndarray:
    matrices = np.asarray(value, dtype=np.float64)
    shape = (count, dimension, dimension)
    if matrices.ndim == 0:
        matrices = np.broadcast_to(
            matrices * np.eye(dimension, dtype=matrices.dtype), shape
        ).copy()
    elif matrices.shape == (dimension, dimension):
        matrices = np.broadcast_to(matrices, shape).copy()
    elif matrices.shape != shape:
        raise ValueError(
            f"{name} must be scalar, ({dimension}, {dimension}), or {shape}."
        )
    if not np.all(np.isfinite(matrices)):
        raise ValueError(f"{name} must be finite.")
    if count == 0:
        return matrices
    scale = np.maximum(np.max(np.abs(matrices), axis=(-2, -1)), 1.0)
    tolerance = 64.0 * np.finfo(matrices.dtype).eps * scale
    skew = np.max(np.abs(matrices - np.swapaxes(matrices, -1, -2)), axis=(-2, -1))
    if np.any(skew > tolerance):
        raise ValueError(f"{name} must be symmetric.")
    symmetric = 0.5 * (matrices + np.swapaxes(matrices, -1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if np.any(eigenvalues < -tolerance[:, None]):
        raise ValueError(f"{name} must be positive semidefinite.")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return contract("...ik,...k,...jk->...ij", eigenvectors, eigenvalues, eigenvectors)


def _chart_tolerance(value: float, /) -> float:
    tolerance = float(value)
    if not np.isfinite(tolerance) or tolerance < 0.0 or tolerance >= 1.0:
        raise ValueError("chart_tolerance must be finite and lie in [0, 1).")
    return tolerance


def _scalar_axial_coordinate(value: RigidJointCoordinate, /) -> RigidJointCoordinate:
    if not isinstance(value, RigidJointCoordinate):
        raise TypeError("coordinate must be a RigidJointCoordinate.")
    if value not in _SCALAR_AXIAL_COORDINATES:
        raise ValueError(
            "Scalar actuators require the hinge-axial or prismatic-axial coordinate."
        )
    return value


def _plan_identifier(
    kind: str,
    coordinate: RigidJointCoordinate,
    values: dict[str, np.ndarray],
    plan_id: str | None,
    /,
) -> str:
    generated = canonical_fingerprint(
        {
            "kind": kind,
            "coordinate": coordinate.value,
            "values": array_tree_fingerprint(values),
        }
    )
    identifier = generated if plan_id is None else str(plan_id)
    if not identifier:
        raise ValueError("plan_id must be nonempty.")
    return identifier


class CompliantRigidJointLawPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    stiffness: Array
    rest_coordinate: Array
    coordinate_scale: Array
    coordinate: RigidJointCoordinate = eqx.field(static=True)
    chart_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        coordinate: RigidJointCoordinate,
        stiffness: ArrayLike,
        /,
        *,
        rest_coordinate: ArrayLike = 0.0,
        coordinate_scale: ArrayLike = 1.0,
        chart_tolerance: float = 1.0e-8,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        dimension = _coordinate_dimension(coordinate)
        stiffness_ = _positive_semidefinite_matrices(
            "stiffness", stiffness, identifiers.size, dimension
        )
        rest = _coordinate_values(
            "rest_coordinate", rest_coordinate, identifiers.size, dimension
        )
        scale = _coordinate_values(
            "coordinate_scale",
            coordinate_scale,
            identifiers.size,
            dimension,
            positive=True,
        )
        tolerance = _chart_tolerance(chart_tolerance)
        self.joint_ids = jnp.asarray(identifiers)
        self.stiffness = jnp.asarray(stiffness_)
        self.rest_coordinate = jnp.asarray(rest)
        self.coordinate_scale = jnp.asarray(scale)
        self.coordinate = coordinate
        self.chart_tolerance = tolerance
        self.plan_id = _plan_identifier(
            "compliant-rigid-joint-law-plan",
            coordinate,
            {
                "joint_ids": identifiers,
                "stiffness": stiffness_,
                "rest_coordinate": rest,
                "coordinate_scale": scale,
                "chart_tolerance": np.asarray(tolerance),
            },
            plan_id,
        )

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, graph: PreparedRigidJointGraph, /
    ) -> PreparedCompliantRigidJointLaw:
        return PreparedCompliantRigidJointLaw(self, graph)


class DissipativeRigidJointLawPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    damping: Array
    coordinate_scale: Array
    coordinate: RigidJointCoordinate = eqx.field(static=True)
    chart_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        coordinate: RigidJointCoordinate,
        damping: ArrayLike,
        /,
        *,
        coordinate_scale: ArrayLike = 1.0,
        chart_tolerance: float = 1.0e-8,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        dimension = _coordinate_dimension(coordinate)
        damping_ = _positive_semidefinite_matrices(
            "damping", damping, identifiers.size, dimension
        )
        scale = _coordinate_values(
            "coordinate_scale",
            coordinate_scale,
            identifiers.size,
            dimension,
            positive=True,
        )
        tolerance = _chart_tolerance(chart_tolerance)
        self.joint_ids = jnp.asarray(identifiers)
        self.damping = jnp.asarray(damping_)
        self.coordinate_scale = jnp.asarray(scale)
        self.coordinate = coordinate
        self.chart_tolerance = tolerance
        self.plan_id = _plan_identifier(
            "dissipative-rigid-joint-law-plan",
            coordinate,
            {
                "joint_ids": identifiers,
                "damping": damping_,
                "coordinate_scale": scale,
                "chart_tolerance": np.asarray(tolerance),
            },
            plan_id,
        )

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, graph: PreparedRigidJointGraph, /
    ) -> PreparedDissipativeRigidJointLaw:
        return PreparedDissipativeRigidJointLaw(self, graph)


class RigidJointEffortMotorPlan(StrictModule, NonTrainableState):
    """Stateless bounded effort motors on free scalar joint coordinates.

    The commanded effort is a runtime input of `PreparedRigidJointEffortMotor`
    and is never stored in the plan.
    """

    joint_ids: Array
    effort_limit: Array
    coordinate: RigidJointCoordinate = eqx.field(static=True)
    chart_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        /,
        *,
        effort_limit: ArrayLike,
        coordinate: RigidJointCoordinate = RigidJointCoordinate.HINGE_AXIAL,
        chart_tolerance: float = 1.0e-8,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        axial = _scalar_axial_coordinate(coordinate)
        limit = _scalar_values(
            "effort_limit", effort_limit, identifiers.size, positive=True
        )
        tolerance = _chart_tolerance(chart_tolerance)
        self.joint_ids = jnp.asarray(identifiers)
        self.effort_limit = jnp.asarray(limit)[:, None]
        self.coordinate = axial
        self.chart_tolerance = tolerance
        self.plan_id = _plan_identifier(
            "rigid-joint-effort-motor-plan",
            axial,
            {
                "joint_ids": identifiers,
                "effort_limit": limit,
                "chart_tolerance": np.asarray(tolerance),
            },
            plan_id,
        )

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(self, graph: PreparedRigidJointGraph, /) -> PreparedRigidJointEffortMotor:
        return PreparedRigidJointEffortMotor(self, graph)


class RigidJointPDServoPlan(StrictModule, NonTrainableState):
    """Stateless bounded proportional-derivative servos on scalar coordinates.

    Target coordinates and rates are runtime command inputs of
    `PreparedRigidJointPDServo`; the plan owns only gains, limits, and scales.
    Hinge targets are compared with the unwrapped coordinate.
    """

    joint_ids: Array
    proportional_gain: Array
    derivative_gain: Array
    effort_limit: Array
    coordinate_scale: Array
    coordinate: RigidJointCoordinate = eqx.field(static=True)
    chart_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        /,
        *,
        proportional_gain: ArrayLike,
        derivative_gain: ArrayLike,
        effort_limit: ArrayLike,
        coordinate: RigidJointCoordinate = RigidJointCoordinate.HINGE_AXIAL,
        coordinate_scale: ArrayLike = 1.0,
        chart_tolerance: float = 1.0e-8,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        axial = _scalar_axial_coordinate(coordinate)
        proportional = _scalar_values(
            "proportional_gain",
            proportional_gain,
            identifiers.size,
            nonnegative=True,
        )
        derivative = _scalar_values(
            "derivative_gain", derivative_gain, identifiers.size, nonnegative=True
        )
        limit = _scalar_values(
            "effort_limit", effort_limit, identifiers.size, positive=True
        )
        scale = _scalar_values(
            "coordinate_scale", coordinate_scale, identifiers.size, positive=True
        )
        tolerance = _chart_tolerance(chart_tolerance)
        self.joint_ids = jnp.asarray(identifiers)
        self.proportional_gain = jnp.asarray(proportional)[:, None]
        self.derivative_gain = jnp.asarray(derivative)[:, None]
        self.effort_limit = jnp.asarray(limit)[:, None]
        self.coordinate_scale = jnp.asarray(scale)[:, None]
        self.coordinate = axial
        self.chart_tolerance = tolerance
        self.plan_id = _plan_identifier(
            "rigid-joint-pd-servo-plan",
            axial,
            {
                "joint_ids": identifiers,
                "proportional_gain": proportional,
                "derivative_gain": derivative,
                "effort_limit": limit,
                "coordinate_scale": scale,
                "chart_tolerance": np.asarray(tolerance),
            },
            plan_id,
        )

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(self, graph: PreparedRigidJointGraph, /) -> PreparedRigidJointPDServo:
        return PreparedRigidJointPDServo(self, graph)


class RigidJointLawCompatibility(StrictModule, NonTrainableState):
    joint_found: Array
    joint_kind_matches: Array
    coordinate_is_free: Array
    dimension_supported: Array
    compatible: Array
    valid: Array


def _plan_coordinate_and_ids(
    plan: (
        CompliantRigidJointLawPlan
        | DissipativeRigidJointLawPlan
        | RigidJointEffortMotorPlan
        | RigidJointPDServoPlan
    ),
    /,
) -> tuple[RigidJointCoordinate, np.ndarray]:
    if isinstance(
        plan,
        (
            CompliantRigidJointLawPlan,
            DissipativeRigidJointLawPlan,
            RigidJointEffortMotorPlan,
            RigidJointPDServoPlan,
        ),
    ):
        return plan.coordinate, np.asarray(plan.joint_ids)
    raise TypeError("plan must be a rigid-joint law or actuator plan.")


def evaluate_rigid_joint_law_compatibility(
    plan: (
        CompliantRigidJointLawPlan
        | DissipativeRigidJointLawPlan
        | RigidJointEffortMotorPlan
        | RigidJointPDServoPlan
    ),
    graph: PreparedRigidJointGraph,
    /,
) -> RigidJointLawCompatibility:
    if not isinstance(graph, PreparedRigidJointGraph):
        raise TypeError("graph must be a PreparedRigidJointGraph.")
    coordinate, requested = _plan_coordinate_and_ids(plan)
    identifiers = np.asarray(graph.row_layout.joint_ids)
    kinds = np.asarray(graph.row_layout.joint_kinds)
    if identifiers.size == 0:
        found = np.zeros(requested.shape, dtype=np.bool_)
        selected_kinds = np.zeros(requested.shape, dtype=np.int32)
    else:
        order = np.argsort(identifiers)
        sorted_identifiers = identifiers[order]
        ranks = np.searchsorted(sorted_identifiers, requested)
        safe_ranks = np.minimum(ranks, sorted_identifiers.size - 1)
        found = (ranks < sorted_identifiers.size) & (
            sorted_identifiers[safe_ranks] == requested
        )
        selected_kinds = kinds[order[safe_ranks]]
    kind_matches = found & (selected_kinds == int(_COORDINATE_JOINT_KINDS[coordinate]))
    coordinate_is_free = np.full(
        requested.shape, coordinate in _FREE_COORDINATES, dtype=np.bool_
    )
    dimension_supported = np.full(
        requested.shape, graph.bodies.ambient_dimension == 3, dtype=np.bool_
    )
    compatible = found & kind_matches & coordinate_is_free & dimension_supported
    return RigidJointLawCompatibility(
        jnp.asarray(found),
        jnp.asarray(kind_matches),
        jnp.asarray(coordinate_is_free),
        jnp.asarray(dimension_supported),
        jnp.asarray(compatible),
        jnp.asarray(np.all(compatible) and graph.bodies.ambient_dimension == 3),
    )


class RigidJointHingeCoordinateState(StrictModule):
    wrapped_coordinate: Array
    unwrapped_coordinate: Array
    chart_valid: Array


class RigidJointHingeCoordinateUpdate(StrictModule):
    candidate_state: RigidJointHingeCoordinateState
    accepted_state: RigidJointHingeCoordinateState
    successful: Array


def candidate_rigid_joint_hinge_coordinate(
    state: RigidJointHingeCoordinateState,
    wrapped_coordinate: Array,
    chart_margin: Array,
    /,
    *,
    chart_tolerance: float = 1.0e-8,
) -> RigidJointHingeCoordinateState:
    if not isinstance(state, RigidJointHingeCoordinateState):
        raise TypeError("state must be a RigidJointHingeCoordinateState.")
    wrapped = jnp.asarray(wrapped_coordinate)
    margin = jnp.asarray(chart_margin)
    if wrapped.shape != state.wrapped_coordinate.shape:
        raise ValueError("wrapped_coordinate must match the hinge state shape.")
    if margin.shape != wrapped.shape[:-1]:
        raise ValueError("chart_margin must match the hinge joint axis.")
    tolerance = _chart_tolerance(chart_tolerance)
    difference = wrapped - state.wrapped_coordinate
    increment = jnp.arctan2(jnp.sin(difference), jnp.cos(difference))
    finite = (
        jnp.all(jnp.isfinite(wrapped), axis=-1)
        & jnp.isfinite(margin)
        & jnp.all(jnp.isfinite(increment), axis=-1)
    )
    valid = finite & (margin > tolerance)
    return RigidJointHingeCoordinateState(
        wrapped,
        state.unwrapped_coordinate + increment,
        valid,
    )


def accept_rigid_joint_hinge_coordinate(
    state: RigidJointHingeCoordinateState,
    candidate: RigidJointHingeCoordinateState,
    accepted: ArrayLike,
    /,
) -> RigidJointHingeCoordinateState:
    if not isinstance(state, RigidJointHingeCoordinateState) or not isinstance(
        candidate, RigidJointHingeCoordinateState
    ):
        raise TypeError("state and candidate must be RigidJointHingeCoordinateState.")
    if (
        state.wrapped_coordinate.shape != candidate.wrapped_coordinate.shape
        or state.unwrapped_coordinate.shape != candidate.unwrapped_coordinate.shape
        or state.chart_valid.shape != candidate.chart_valid.shape
    ):
        raise ValueError("state and candidate hinge-coordinate shapes must match.")
    predicate = jnp.asarray(accepted, dtype=jnp.bool_) & jnp.all(candidate.chart_valid)
    return jax.tree.map(lambda new, old: jnp.where(predicate, new, old), candidate, state)


def update_rigid_joint_hinge_coordinate(
    state: RigidJointHingeCoordinateState,
    wrapped_coordinate: Array,
    chart_margin: Array,
    accepted: ArrayLike,
    /,
    *,
    chart_tolerance: float = 1.0e-8,
) -> RigidJointHingeCoordinateUpdate:
    candidate = candidate_rigid_joint_hinge_coordinate(
        state,
        wrapped_coordinate,
        chart_margin,
        chart_tolerance=chart_tolerance,
    )
    successful = jnp.all(candidate.chart_valid)
    accepted_state = accept_rigid_joint_hinge_coordinate(
        state, candidate, jnp.asarray(accepted, dtype=jnp.bool_) & successful
    )
    return RigidJointHingeCoordinateUpdate(candidate, accepted_state, successful)


class RigidJointLawEvidence(StrictModule):
    finite: Array
    chart_valid: Array
    compatible: Array
    valid: Array


class RigidJointLawEvaluation(StrictModule):
    coordinate: Array
    rate: Array
    effort: Array
    load: RigidBodyLoad
    stored_energy: Array
    dissipation_rate: Array
    actuator_source_power: Array
    saturation_margin: Array
    chart_margin: Array
    saturated: Array
    candidate_state: RigidJointHingeCoordinateState | None
    accepted_state: RigidJointHingeCoordinateState | None
    evidence: RigidJointLawEvidence
    successful: Array


class _PreparedRigidJointCoordinate(StrictModule, NonTrainableState):
    graph: PreparedRigidJointGraph
    indices: Array
    coordinate: RigidJointCoordinate = eqx.field(static=True)
    chart_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        graph: PreparedRigidJointGraph,
        joint_ids: Array,
        coordinate: RigidJointCoordinate,
        chart_tolerance: float,
        /,
    ) -> None:
        match _COORDINATE_JOINT_KINDS[coordinate]:
            case RigidJointKind.FIXED:
                joint_plan = graph.plan.fixed
            case RigidJointKind.BALL:
                joint_plan = graph.plan.ball
            case RigidJointKind.HINGE:
                joint_plan = graph.plan.hinge
            case RigidJointKind.PRISMATIC:
                joint_plan = graph.plan.prismatic
            case kind:
                raise ValueError(f"No scalar joint law coordinate for kind {kind!r}.")
        if joint_plan is None:
            indices = np.empty((0,), dtype=np.int32)
        else:
            available = np.asarray(joint_plan.joint_ids)
            order = np.argsort(available)
            ranks = np.searchsorted(available[order], np.asarray(joint_ids))
            indices = order[ranks].astype(np.int32)
        self.graph = graph
        self.indices = jnp.asarray(indices)
        self.coordinate = coordinate
        self.chart_tolerance = chart_tolerance

    @property
    def count(self) -> int:
        return self.indices.shape[0]

    def _relative_quaternion(
        self, kinematics: RigidBodyKinematics, left: Array, right: Array, /
    ) -> Array:
        return _quaternion_multiply(
            _quaternion_conjugate(kinematics.orientation[left]),
            kinematics.orientation[right],
        )

    def wrapped_coordinate(
        self, kinematics: RigidBodyKinematics, /
    ) -> tuple[Array, Array]:
        if self.coordinate is RigidJointCoordinate.FIXED_TRANSLATION:
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            left = self.graph.fixed_left[self.indices]
            right = self.graph.fixed_right[self.indices]
            relative = kinematics.position[right] - kinematics.position[left]
            value = (
                contract("...ji,...j->...i", rotation[left], relative)
                - self.graph.fixed_rest_offset[self.indices]
            )
            margin = jnp.ones((self.count,), dtype=value.dtype)
        elif self.coordinate is RigidJointCoordinate.FIXED_ROTATION:
            left = self.graph.fixed_left[self.indices]
            right = self.graph.fixed_right[self.indices]
            current = self._relative_quaternion(kinematics, left, right)
            reference = self.graph.fixed_rest_orientation[self.indices]
            value = _quaternion_relative_rotation_vector(reference, current)
            delta = _quaternion_multiply(_quaternion_conjugate(reference), current)
            norm = jnp.sqrt(jnp.sum(delta * delta, axis=-1))
            margin = jnp.abs(delta[..., 0]) / norm
        elif self.coordinate is RigidJointCoordinate.BALL_ANCHOR:
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            left = self.graph.ball_left[self.indices]
            right = self.graph.ball_right[self.indices]
            left_offset = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.ball_anchor_left[self.indices],
            )
            right_offset = contract(
                "...ij,...j->...i",
                rotation[right],
                self.graph.ball_anchor_right[self.indices],
            )
            value = (
                kinematics.position[left]
                + left_offset
                - kinematics.position[right]
                - right_offset
            )
            margin = jnp.ones((self.count,), dtype=value.dtype)
        elif self.coordinate is RigidJointCoordinate.BALL_ORIENTATION:
            left = self.graph.ball_left[self.indices]
            right = self.graph.ball_right[self.indices]
            relative = self._relative_quaternion(kinematics, left, right)
            reference = self.graph.ball_rest_orientation[self.indices]
            value = _quaternion_relative_rotation_vector(reference, relative)
            delta = _quaternion_multiply(_quaternion_conjugate(reference), relative)
            norm = jnp.sqrt(jnp.sum(delta * delta, axis=-1))
            margin = jnp.abs(delta[..., 0]) / norm
        elif self.coordinate is RigidJointCoordinate.HINGE_ANCHOR:
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            left = self.graph.hinge_left[self.indices]
            right = self.graph.hinge_right[self.indices]
            left_offset = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.hinge_anchor_left[self.indices],
            )
            right_offset = contract(
                "...ij,...j->...i",
                rotation[right],
                self.graph.hinge_anchor_right[self.indices],
            )
            value = (
                kinematics.position[left]
                + left_offset
                - kinematics.position[right]
                - right_offset
            )
            margin = jnp.ones((self.count,), dtype=value.dtype)
        elif self.coordinate is RigidJointCoordinate.PRISMATIC_AXIAL:
            # The signed slide along the left-frame axis; it is globally
            # defined, so the chart margin is identically one.
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            left = self.graph.prismatic_left[self.indices]
            right = self.graph.prismatic_right[self.indices]
            left_offset = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.prismatic_anchor_left[self.indices],
            )
            right_offset = contract(
                "...ij,...j->...i",
                rotation[right],
                self.graph.prismatic_anchor_right[self.indices],
            )
            axis = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.prismatic_axis_left[self.indices],
            )
            separation = (
                kinematics.position[right]
                + right_offset
                - kinematics.position[left]
                - left_offset
            )
            value = jnp.sum(axis * separation, axis=-1)[:, None]
            margin = jnp.ones((self.count,), dtype=value.dtype)
        else:
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            left = self.graph.hinge_left[self.indices]
            right = self.graph.hinge_right[self.indices]
            axis = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.hinge_axis_left[self.indices],
            )
            left_transverse = contract(
                "...ij,...j->...i",
                rotation[left],
                self.graph.hinge_transverse_left_1[self.indices],
            )
            right_transverse = contract(
                "...ij,...j->...i",
                rotation[right],
                self.graph.hinge_transverse_right_1[self.indices],
            )
            sine = jnp.sum(axis * jnp.cross(left_transverse, right_transverse), axis=-1)
            cosine = jnp.sum(left_transverse * right_transverse, axis=-1)
            value = jnp.arctan2(sine, cosine)[:, None]
            right_axis = contract(
                "...ij,...j->...i",
                rotation[right],
                self.graph.hinge_axis_right[self.indices],
            )
            alignment = jnp.sum(axis * right_axis, axis=-1)
            branch_margin = jnp.sqrt(jnp.maximum(0.5 * (1.0 + cosine), 0.0))
            margin = jnp.minimum(alignment, branch_margin)
        return value, margin

    def _coordinate_from_tangent(
        self,
        kinematics: RigidBodyKinematics,
        state: RigidJointHingeCoordinateState | None,
        translation: Array,
        rotation: Array,
        /,
    ) -> Array:
        moved = RigidBodyKinematics(
            kinematics.position + translation,
            kinematics.velocity,
            _quaternion_retract(kinematics.orientation, rotation),
            kinematics.angular_velocity,
        )
        wrapped, _ = self.wrapped_coordinate(moved)
        if self.coordinate is RigidJointCoordinate.HINGE_AXIAL and self.count > 0:
            if not isinstance(state, RigidJointHingeCoordinateState):
                raise TypeError(
                    "Hinge-axial evaluation requires RigidJointHingeCoordinateState."
                )
            difference = wrapped - state.wrapped_coordinate
            increment = jnp.arctan2(jnp.sin(difference), jnp.cos(difference))
            return state.unwrapped_coordinate + increment
        return wrapped

    def initialize_state(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointHingeCoordinateState | None:
        _validate_kinematics(self.graph, kinematics)
        if self.coordinate is not RigidJointCoordinate.HINGE_AXIAL or self.count == 0:
            return None
        wrapped, margin = self.wrapped_coordinate(kinematics)
        finite = jnp.all(jnp.isfinite(wrapped), axis=-1) & jnp.isfinite(margin)
        return RigidJointHingeCoordinateState(
            wrapped,
            wrapped,
            finite & (margin > self.chart_tolerance),
        )

    def evaluate(
        self,
        kinematics: RigidBodyKinematics,
        state: RigidJointHingeCoordinateState | None,
        /,
    ) -> tuple[
        Array,
        Array,
        Array,
        RigidJointHingeCoordinateState | None,
        RigidJointHingeCoordinateState | None,
    ]:
        _validate_kinematics(self.graph, kinematics)
        if self.coordinate is RigidJointCoordinate.HINGE_AXIAL and self.count > 0:
            if not isinstance(state, RigidJointHingeCoordinateState):
                raise TypeError(
                    "Hinge-axial evaluation requires RigidJointHingeCoordinateState."
                )
            if state.wrapped_coordinate.shape != (self.count, 1):
                raise ValueError("Hinge-coordinate state has an incompatible shape.")
        elif state is not None:
            raise TypeError("Only hinge-axial laws accept runtime coordinate state.")
        zero_translation = jnp.zeros_like(kinematics.position)
        zero_rotation = jnp.zeros_like(kinematics.angular_velocity)
        tangent_function = lambda translation, rotation: self._coordinate_from_tangent(
            kinematics, state, translation, rotation
        )
        coordinate, rate = jax.jvp(
            tangent_function,
            (zero_translation, zero_rotation),
            (kinematics.velocity, kinematics.angular_velocity),
        )
        wrapped, chart_margin = self.wrapped_coordinate(kinematics)
        if state is None:
            return coordinate, rate, chart_margin, None, None
        candidate = candidate_rigid_joint_hinge_coordinate(
            state,
            wrapped,
            chart_margin,
            chart_tolerance=self.chart_tolerance,
        )
        return coordinate, rate, chart_margin, candidate, state

    def load(
        self,
        kinematics: RigidBodyKinematics,
        state: RigidJointHingeCoordinateState | None,
        effort: Array,
        /,
    ) -> RigidBodyLoad:
        zero_translation = jnp.zeros_like(kinematics.position)
        zero_rotation = jnp.zeros_like(kinematics.angular_velocity)
        function = lambda translation, rotation: self._coordinate_from_tangent(
            kinematics, state, translation, rotation
        )
        _, pullback = jax.vjp(function, zero_translation, zero_rotation)
        force, torque = pullback(effort)
        return RigidBodyLoad(force, torque)


def _validate_kinematics(
    graph: PreparedRigidJointGraph, kinematics: RigidBodyKinematics, /
) -> None:
    if not isinstance(kinematics, RigidBodyKinematics):
        raise TypeError("kinematics must be RigidBodyKinematics.")
    capacity = graph.bodies.capacity
    if (
        kinematics.position.shape != (capacity, 3)
        or kinematics.velocity.shape != (capacity, 3)
        or kinematics.orientation.shape != (capacity, 4)
        or kinematics.angular_velocity.shape != (capacity, 3)
    ):
        raise ValueError("Rigid-body kinematics have incompatible joint-law shapes.")


def _require_compatible(
    plan: (
        CompliantRigidJointLawPlan
        | DissipativeRigidJointLawPlan
        | RigidJointEffortMotorPlan
        | RigidJointPDServoPlan
    ),
    graph: PreparedRigidJointGraph,
    /,
) -> RigidJointLawCompatibility:
    compatibility = evaluate_rigid_joint_law_compatibility(plan, graph)
    if not bool(np.asarray(compatibility.valid)):
        requested = np.asarray(plan.joint_ids)
        rejected = requested[~np.asarray(compatibility.compatible)]
        raise ValueError(
            "Rigid-joint laws require existing free three-dimensional coordinates; "
            f"incompatible joint IDs: {rejected.tolist()}."
        )
    return compatibility


def _prepared_identifier(kind: str, plan_id: str, graph_id: str, /) -> str:
    return canonical_fingerprint({"kind": kind, "plan": plan_id, "graph": graph_id})


def _evidence(
    compatibility: RigidJointLawCompatibility,
    coordinate: Array,
    rate: Array,
    effort: Array,
    load: RigidBodyLoad,
    stored_energy: Array,
    dissipation_rate: Array,
    source_power: Array,
    saturation_margin: Array,
    chart_margin: Array,
    chart_tolerance: float,
    /,
) -> RigidJointLawEvidence:
    leaves = (
        coordinate,
        rate,
        effort,
        load.force,
        load.torque,
        stored_energy,
        dissipation_rate,
        source_power,
        saturation_margin,
        chart_margin,
    )
    finite = jnp.all(jnp.stack(tuple(jnp.all(jnp.isfinite(value)) for value in leaves)))
    chart_valid = jnp.all(chart_margin > chart_tolerance)
    compatible = compatibility.valid
    valid = (
        finite
        & chart_valid
        & compatible
        & (stored_energy >= 0.0)
        & (dissipation_rate >= 0.0)
    )
    return RigidJointLawEvidence(finite, chart_valid, compatible, valid)


def _evaluation(
    coordinate: Array,
    rate: Array,
    effort: Array,
    load: RigidBodyLoad,
    stored_energy: Array,
    dissipation_rate: Array,
    source_power: Array,
    saturation_margin: Array,
    chart_margin: Array,
    saturated: Array,
    candidate_state: RigidJointHingeCoordinateState | None,
    current_state: RigidJointHingeCoordinateState | None,
    compatibility: RigidJointLawCompatibility,
    chart_tolerance: float,
    /,
) -> RigidJointLawEvaluation:
    evidence = _evidence(
        compatibility,
        coordinate,
        rate,
        effort,
        load,
        stored_energy,
        dissipation_rate,
        source_power,
        saturation_margin,
        chart_margin,
        chart_tolerance,
    )
    accepted_state = (
        None
        if current_state is None or candidate_state is None
        else accept_rigid_joint_hinge_coordinate(
            current_state, candidate_state, evidence.valid
        )
    )
    return RigidJointLawEvaluation(
        coordinate,
        rate,
        effort,
        load,
        stored_energy,
        dissipation_rate,
        source_power,
        saturation_margin,
        chart_margin,
        saturated,
        candidate_state,
        accepted_state,
        evidence,
        evidence.valid,
    )


class PreparedCompliantRigidJointLaw(StrictModule, NonTrainableState):
    plan: CompliantRigidJointLawPlan
    graph: PreparedRigidJointGraph
    compatibility: RigidJointLawCompatibility
    coordinate: _PreparedRigidJointCoordinate
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: CompliantRigidJointLawPlan, graph: PreparedRigidJointGraph, /
    ) -> None:
        compatibility = _require_compatible(plan, graph)
        self.plan = plan
        self.graph = graph
        self.compatibility = compatibility
        self.coordinate = _PreparedRigidJointCoordinate(
            graph, plan.joint_ids, plan.coordinate, plan.chart_tolerance
        )
        self.prepared_id = _prepared_identifier(
            "prepared-compliant-rigid-joint-law", plan.plan_id, graph.prepared_id
        )

    def initialize_state(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointHingeCoordinateState | None:
        return self.coordinate.initialize_state(kinematics)

    def evaluate(
        self,
        kinematics: RigidBodyKinematics,
        state: RigidJointHingeCoordinateState | None = None,
        /,
    ) -> RigidJointLawEvaluation:
        coordinate, rate, margin, candidate, current = self.coordinate.evaluate(
            kinematics, state
        )
        normalized = (coordinate - self.plan.rest_coordinate) / self.plan.coordinate_scale
        response = contract("nij,nj->ni", self.plan.stiffness, normalized)
        effort = -response / self.plan.coordinate_scale
        stored_energy = jnp.maximum(
            0.5
            * jnp.sum(
                contract("ni,nij,nj->n", normalized, self.plan.stiffness, normalized)
            ),
            0.0,
        )
        load = self.coordinate.load(kinematics, state, effort)
        zero = jnp.zeros((), dtype=coordinate.dtype)
        return _evaluation(
            coordinate,
            rate,
            effort,
            load,
            stored_energy,
            zero,
            zero,
            jnp.zeros_like(effort),
            margin,
            jnp.zeros_like(effort, dtype=jnp.bool_),
            candidate,
            current,
            self.compatibility,
            self.plan.chart_tolerance,
        )


class PreparedDissipativeRigidJointLaw(StrictModule, NonTrainableState):
    plan: DissipativeRigidJointLawPlan
    graph: PreparedRigidJointGraph
    compatibility: RigidJointLawCompatibility
    coordinate: _PreparedRigidJointCoordinate
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: DissipativeRigidJointLawPlan, graph: PreparedRigidJointGraph, /
    ) -> None:
        compatibility = _require_compatible(plan, graph)
        self.plan = plan
        self.graph = graph
        self.compatibility = compatibility
        self.coordinate = _PreparedRigidJointCoordinate(
            graph, plan.joint_ids, plan.coordinate, plan.chart_tolerance
        )
        self.prepared_id = _prepared_identifier(
            "prepared-dissipative-rigid-joint-law", plan.plan_id, graph.prepared_id
        )

    def initialize_state(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointHingeCoordinateState | None:
        return self.coordinate.initialize_state(kinematics)

    def evaluate(
        self,
        kinematics: RigidBodyKinematics,
        state: RigidJointHingeCoordinateState | None = None,
        /,
    ) -> RigidJointLawEvaluation:
        coordinate, rate, margin, candidate, current = self.coordinate.evaluate(
            kinematics, state
        )
        normalized_rate = rate / self.plan.coordinate_scale
        response = contract("nij,nj->ni", self.plan.damping, normalized_rate)
        effort = -response / self.plan.coordinate_scale
        raw_dissipation = jnp.sum(
            contract(
                "ni,nij,nj->n",
                normalized_rate,
                self.plan.damping,
                normalized_rate,
            )
        )
        dissipation = jnp.maximum(raw_dissipation, 0.0)
        load = self.coordinate.load(kinematics, state, effort)
        zero = jnp.zeros((), dtype=coordinate.dtype)
        return _evaluation(
            coordinate,
            rate,
            effort,
            load,
            zero,
            dissipation,
            zero,
            jnp.zeros_like(effort),
            margin,
            jnp.zeros_like(effort, dtype=jnp.bool_),
            candidate,
            current,
            self.compatibility,
            self.plan.chart_tolerance,
        )


class PreparedRigidJointEffortMotor(StrictModule, NonTrainableState):
    plan: RigidJointEffortMotorPlan
    graph: PreparedRigidJointGraph
    compatibility: RigidJointLawCompatibility
    coordinate: _PreparedRigidJointCoordinate
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: RigidJointEffortMotorPlan, graph: PreparedRigidJointGraph, /
    ) -> None:
        compatibility = _require_compatible(plan, graph)
        self.plan = plan
        self.graph = graph
        self.compatibility = compatibility
        self.coordinate = _PreparedRigidJointCoordinate(
            graph,
            plan.joint_ids,
            plan.coordinate,
            plan.chart_tolerance,
        )
        self.prepared_id = _prepared_identifier(
            "prepared-rigid-joint-effort-motor", plan.plan_id, graph.prepared_id
        )

    def initialize_state(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointHingeCoordinateState | None:
        return self.coordinate.initialize_state(kinematics)

    def evaluate(
        self,
        kinematics: RigidBodyKinematics,
        command: ArrayLike,
        state: RigidJointHingeCoordinateState | None = None,
        /,
    ) -> RigidJointLawEvaluation:
        """Apply the runtime commanded effort, clipped to the plan limit."""

        coordinate, rate, margin, candidate, current = self.coordinate.evaluate(
            kinematics, state
        )
        requested = _scalar_command(command, self.plan.count, coordinate.dtype)
        limit = self.plan.effort_limit.astype(coordinate.dtype)
        effort = jnp.clip(requested, -limit, limit)
        saturation_margin = limit - jnp.abs(requested)
        saturated = jnp.abs(requested) > limit
        source_power = jnp.sum(effort * rate)
        load = self.coordinate.load(kinematics, state, effort)
        zero = jnp.zeros((), dtype=coordinate.dtype)
        return _evaluation(
            coordinate,
            rate,
            effort,
            load,
            zero,
            zero,
            source_power,
            saturation_margin,
            margin,
            saturated,
            candidate,
            current,
            self.compatibility,
            self.plan.chart_tolerance,
        )


class PreparedRigidJointPDServo(StrictModule, NonTrainableState):
    plan: RigidJointPDServoPlan
    graph: PreparedRigidJointGraph
    compatibility: RigidJointLawCompatibility
    coordinate: _PreparedRigidJointCoordinate
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: RigidJointPDServoPlan, graph: PreparedRigidJointGraph, /
    ) -> None:
        compatibility = _require_compatible(plan, graph)
        self.plan = plan
        self.graph = graph
        self.compatibility = compatibility
        self.coordinate = _PreparedRigidJointCoordinate(
            graph,
            plan.joint_ids,
            plan.coordinate,
            plan.chart_tolerance,
        )
        self.prepared_id = _prepared_identifier(
            "prepared-rigid-joint-pd-servo", plan.plan_id, graph.prepared_id
        )

    def initialize_state(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointHingeCoordinateState | None:
        return self.coordinate.initialize_state(kinematics)

    def evaluate(
        self,
        kinematics: RigidBodyKinematics,
        target_coordinate: ArrayLike,
        target_rate: ArrayLike,
        state: RigidJointHingeCoordinateState | None = None,
        /,
    ) -> RigidJointLawEvaluation:
        """Track runtime targets; hinge targets use the unwrapped coordinate."""

        coordinate, rate, margin, candidate, current = self.coordinate.evaluate(
            kinematics, state
        )
        target = _scalar_command(target_coordinate, self.plan.count, coordinate.dtype)
        target_velocity = _scalar_command(target_rate, self.plan.count, coordinate.dtype)
        scale = self.plan.coordinate_scale.astype(coordinate.dtype)
        coordinate_error = (target - coordinate) / scale
        rate_error = (target_velocity - rate) / scale
        requested = (
            self.plan.proportional_gain * coordinate_error
            + self.plan.derivative_gain * rate_error
        )
        limit = self.plan.effort_limit.astype(coordinate.dtype)
        effort = jnp.clip(requested, -limit, limit)
        saturation_margin = limit - jnp.abs(requested)
        saturated = jnp.abs(requested) > limit
        source_power = jnp.sum(effort * rate)
        load = self.coordinate.load(kinematics, state, effort)
        zero = jnp.zeros((), dtype=coordinate.dtype)
        return _evaluation(
            coordinate,
            rate,
            effort,
            load,
            zero,
            zero,
            source_power,
            saturation_margin,
            margin,
            saturated,
            candidate,
            current,
            self.compatibility,
            self.plan.chart_tolerance,
        )


def _scalar_command(value: ArrayLike, count: int, dtype: DTypeLike, /) -> Array:
    command = jnp.asarray(value, dtype=dtype)
    if command.shape != (count,):
        raise ValueError(f"Scalar joint commands must have shape {(count,)}.")
    return command[:, None]


def _vector_values(
    name: str,
    value: ArrayLike,
    count: int,
    /,
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.full((count,), values, dtype=np.float64)
    elif values.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},).")
    if np.any(np.isnan(values)):
        raise ValueError(f"{name} must not contain NaN.")
    return values


class ScalarJointMotorPlan(StrictModule, NonTrainableState):
    """Stateless motors mapping a command space to reduced generalized effort.

    Motor ``i`` acts on the scalar coordinate of ``joint_ids[i]``. The
    transmission order is fixed: the command is first clipped to
    ``[command_lower, command_upper]``, multiplied by the signed ``gear``,
    and the result is clipped to ``[-effort_limit, effort_limit]``. The
    effort is then added to the joint's generalized-effort component, so a
    positive effort does positive work on a positive coordinate rate. An
    ``effort_limit`` of exactly zero is an explicitly disabled motor that
    produces zero effort for every command; infinite bounds declare an
    unbounded side. Effort units are N m on hinges and N on prismatic joints;
    command units are those implied by ``gear``.
    """

    joint_ids: Array
    gear: Array
    command_lower: Array
    command_upper: Array
    effort_limit: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        gear: ArrayLike,
        /,
        *,
        effort_limit: ArrayLike,
        command_lower: ArrayLike = -np.inf,
        command_upper: ArrayLike = np.inf,
        plan_id: str | None = None,
    ) -> None:
        identifiers = np.asarray(joint_ids)
        if identifiers.ndim != 1 or not np.issubdtype(identifiers.dtype, np.integer):
            raise TypeError("joint_ids must be a rank-1 integer array.")
        identifiers = identifiers.astype(np.int64, copy=False)
        count = identifiers.size
        gear_ = _scalar_values("gear", gear, count)
        if np.any(gear_ == 0.0):
            raise ValueError("gear must be nonzero; disable a motor by effort_limit=0.")
        lower = _vector_values("command_lower", command_lower, count)
        upper = _vector_values("command_upper", command_upper, count)
        if np.any(lower >= upper) or np.any(lower == np.inf) or np.any(upper == -np.inf):
            raise ValueError("command_lower must lie below command_upper.")
        limit = _vector_values("effort_limit", effort_limit, count)
        if np.any(limit < 0.0):
            raise ValueError("effort_limit must be nonnegative.")
        generated = canonical_fingerprint(
            {
                "kind": "scalar-joint-motor-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "gear": gear_,
                        "command_lower": lower,
                        "command_upper": upper,
                        "effort_limit": limit,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.gear = jnp.asarray(gear_)
        self.command_lower = jnp.asarray(lower)
        self.command_upper = jnp.asarray(upper)
        self.effort_limit = jnp.asarray(limit)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedScalarJointMotors:
        return PreparedScalarJointMotors(self, articulation)


class ScalarJointMotorEvaluation(StrictModule):
    """Motor efforts, saturation margins, and actuator source power.

    Margins are positive inside the linear transmission range; a negative
    margin identifies the saturated side. ``source_power`` is the exact
    generalized power ``tau . v`` delivered by the motors.
    """

    generalized_effort: Array
    actuator_effort: Array
    clamped_command: Array
    command_margin: Array
    effort_margin: Array
    command_saturated: Array
    effort_saturated: Array
    disabled: Array
    joint_rate: Array
    source_power: Array
    finite: Array
    successful: Array


class PreparedScalarJointMotors(StrictModule, NonTrainableState):
    """Scalar joint motors bound to reduced velocity DOFs by joint ID."""

    plan: ScalarJointMotorPlan
    dof_indices: Array
    hinge_mask: Array
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: ScalarJointMotorPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        dofs, hinge = reduced_scalar_joint_dofs(
            articulation, np.asarray(plan.joint_ids), "Motor"
        )
        self.plan = plan
        self.dof_indices = jnp.asarray(dofs)
        self.hinge_mask = jnp.asarray(hinge)
        self.nv = articulation.nv
        self.prepared_id = _prepared_identifier(
            "prepared-scalar-joint-motors", plan.plan_id, articulation.prepared_id
        )

    def evaluate(
        self, command: ArrayLike, velocity: ArrayLike, /
    ) -> ScalarJointMotorEvaluation:
        rate = jnp.asarray(velocity)
        if rate.shape != (self.nv,) or not jnp.issubdtype(rate.dtype, jnp.floating):
            raise ValueError(f"velocity must be a floating vector of shape {(self.nv,)}.")
        requested = jnp.asarray(command, dtype=rate.dtype)
        if requested.shape != (self.plan.count,):
            raise ValueError(f"command must have shape {(self.plan.count,)}.")
        lower = self.plan.command_lower.astype(rate.dtype)
        upper = self.plan.command_upper.astype(rate.dtype)
        limit = self.plan.effort_limit.astype(rate.dtype)
        clamped = jnp.clip(requested, lower, upper)
        transmitted = self.plan.gear.astype(rate.dtype) * clamped
        effort = jnp.clip(transmitted, -limit, limit)
        command_margin = jnp.minimum(requested - lower, upper - requested)
        effort_margin = limit - jnp.abs(transmitted)
        joint_rate = rate[self.dof_indices]
        generalized = jnp.zeros_like(rate).at[self.dof_indices].add(effort)
        source_power = jnp.sum(effort * joint_rate)
        finite = (
            jnp.all(jnp.isfinite(requested))
            & jnp.all(jnp.isfinite(rate))
            & jnp.all(jnp.isfinite(generalized))
            & jnp.isfinite(source_power)
        )
        return ScalarJointMotorEvaluation(
            generalized,
            effort,
            clamped,
            command_margin,
            effort_margin,
            (requested < lower) | (requested > upper),
            jnp.abs(transmitted) > limit,
            limit == 0.0,
            joint_rate,
            source_power,
            finite,
            finite,
        )


class ScalarJointDampingPlan(StrictModule, NonTrainableState):
    """Executed linear viscous damping on reduced scalar joint coordinates.

    The generalized effort is ``-c v`` on each listed joint and the
    dissipation rate ``c v^2`` is nonnegative. Units of ``c`` are N m s/rad on
    hinges and N s/m on prismatic joints. When ``implicit=True``, prepared
    damping also exposes the backward-Euler diagonal mass augmentation
    ``h * c`` on generalized velocity DOFs.
    """

    joint_ids: Array
    damping: Array
    plan_id: str = eqx.field(static=True)
    implicit: bool = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        damping: ArrayLike,
        /,
        *,
        implicit: bool = False,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(implicit, bool):
            raise TypeError("implicit must be a bool.")
        identifiers = _joint_identifiers(joint_ids)
        coefficients = _scalar_values(
            "damping", damping, identifiers.size, nonnegative=True
        )
        generated = canonical_fingerprint(
            {
                "kind": "scalar-joint-damping-plan",
                "implicit": implicit,
                "values": array_tree_fingerprint(
                    {"joint_ids": identifiers, "damping": coefficients}
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.damping = jnp.asarray(coefficients)
        self.plan_id = identifier
        self.implicit = implicit

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedScalarJointDamping:
        return PreparedScalarJointDamping(self, articulation)


class ScalarJointDampingEvaluation(StrictModule):
    generalized_effort: Array
    joint_rate: Array
    dissipation_rate: Array
    finite: Array
    successful: Array


class PreparedScalarJointDamping(StrictModule, NonTrainableState):
    """Viscous joint damping bound to reduced velocity DOFs by joint ID."""

    plan: ScalarJointDampingPlan
    dof_indices: Array
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: ScalarJointDampingPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        dofs, _ = reduced_scalar_joint_dofs(
            articulation, np.asarray(plan.joint_ids), "Damping"
        )
        self.plan = plan
        self.dof_indices = jnp.asarray(dofs)
        self.nv = articulation.nv
        self.prepared_id = _prepared_identifier(
            "prepared-scalar-joint-damping", plan.plan_id, articulation.prepared_id
        )

    def evaluate(self, velocity: ArrayLike, /) -> ScalarJointDampingEvaluation:
        rate = jnp.asarray(velocity)
        if rate.shape != (self.nv,) or not jnp.issubdtype(rate.dtype, jnp.floating):
            raise ValueError(f"velocity must be a floating vector of shape {(self.nv,)}.")
        coefficients = self.plan.damping.astype(rate.dtype)
        joint_rate = rate[self.dof_indices]
        effort = -coefficients * joint_rate
        generalized = jnp.zeros_like(rate).at[self.dof_indices].add(effort)
        dissipation = jnp.sum(coefficients * joint_rate * joint_rate)
        finite = jnp.all(jnp.isfinite(rate)) & jnp.all(jnp.isfinite(generalized))
        return ScalarJointDampingEvaluation(
            generalized, joint_rate, dissipation, finite, finite
        )

    def diagonal_augmentation(self, step_size: ArrayLike, /) -> Array:
        """Implicit diagonal mass-matrix augmentation ``h * c`` on ``(nv,)``."""
        step = jnp.asarray(step_size)
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        dtype = (
            step.dtype
            if jnp.issubdtype(step.dtype, jnp.floating)
            else self.plan.damping.dtype
        )
        step_ = step.astype(dtype)
        zeros = jnp.zeros((self.nv,), dtype=dtype)
        if not self.plan.implicit:
            return zeros
        coefficients = self.plan.damping.astype(dtype)
        return zeros.at[self.dof_indices].add(step_ * coefficients)


@final
class JointArmaturePlan(StrictModule, NonTrainableState):
    """Nonnegative reflected rotor inertia (armature) on reduced velocity DOFs.

    When ``joint_ids`` is provided, each armature value binds to every velocity
    DOF of the named joint. When ``joint_ids`` is ``None``, ``armature`` is a
    rank-1 vector aligned directly with the articulation's ``nv`` velocity DOFs.
    Units are kg m^2 on rotational DOFs and kg on translational DOFs.
    """

    armature: Array
    joint_ids: Array | None
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        armature: ArrayLike,
        *,
        joint_ids: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        raw_armature = np.asarray(armature)
        if np.issubdtype(raw_armature.dtype, np.bool_):
            raise TypeError("armature must be numeric.")
        if joint_ids is None:
            values = raw_armature.astype(np.float64, copy=False)
            if values.ndim != 1:
                raise ValueError("Per-DOF armature must be a rank-1 array.")
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError("armature must be finite and nonnegative.")
            identifiers: np.ndarray | None = None
            payload_values: dict[str, np.ndarray] = {"armature": values}
        else:
            identifiers = _joint_identifiers(joint_ids)
            values = _scalar_values(
                "armature", armature, identifiers.size, nonnegative=True
            )
            payload_values = {"joint_ids": identifiers, "armature": values}
        generated = canonical_fingerprint(
            {
                "kind": "joint-armature-plan",
                "per_joint": identifiers is not None,
                "values": array_tree_fingerprint(payload_values),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.armature = jnp.asarray(values)
        self.joint_ids = None if identifiers is None else jnp.asarray(identifiers)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.armature.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedJointArmature:
        return PreparedJointArmature(self, articulation)


@final
class PreparedJointArmature(StrictModule, NonTrainableState):
    """Joint armature bound to reduced velocity DOFs ``(nv,)``."""

    plan: JointArmaturePlan
    dof_indices: Array
    source_indices: Array
    nv: int = eqx.field(static=True)
    default_dtype: np.dtype = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: JointArmaturePlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        if plan.joint_ids is None:
            if plan.armature.shape != (articulation.nv,):
                raise ValueError(
                    f"Per-DOF armature length {plan.armature.shape[0]} does not "
                    f"match articulation nv={articulation.nv}."
                )
            dofs = np.arange(articulation.nv, dtype=np.int32)
            sources = np.arange(articulation.nv, dtype=np.int32)
        else:
            edges = {
                int(identifier): edge
                for edge, identifier in enumerate(
                    np.asarray(articulation.joint_ids, dtype=np.int64)
                )
            }
            dof_list: list[int] = []
            source_list: list[int] = []
            for source_idx, identifier in enumerate(
                np.asarray(plan.joint_ids, dtype=np.int64)
            ):
                edge = edges.get(int(identifier))
                if edge is None:
                    raise ValueError(
                        f"Armature joint ID {int(identifier)} is not an "
                        "articulation edge."
                    )
                v_slice = articulation.joint_velocity_slices[edge]
                if v_slice.stop <= v_slice.start:
                    raise ValueError(
                        f"Armature joint ID {int(identifier)} is a fixed edge "
                        "without velocity DOFs."
                    )
                for dof in range(v_slice.start, v_slice.stop):
                    dof_list.append(dof)
                    source_list.append(source_idx)
            dofs = np.asarray(dof_list, dtype=np.int32)
            sources = np.asarray(source_list, dtype=np.int32)
        self.plan = plan
        self.dof_indices = jnp.asarray(dofs)
        self.source_indices = jnp.asarray(sources)
        self.nv = articulation.nv
        self.default_dtype = np.dtype(articulation.reference_position.dtype)
        self.prepared_id = _prepared_identifier(
            "prepared-joint-armature", plan.plan_id, articulation.prepared_id
        )

    def diagonal_augmentation(self, dtype: DTypeLike | None = None, /) -> Array:
        """Diagonal reflected-inertia augmentation vector of shape ``(nv,)``."""
        target_dtype = self.default_dtype if dtype is None else np.dtype(dtype)
        zeros = jnp.zeros((self.nv,), dtype=target_dtype)
        return zeros.at[self.dof_indices].add(
            self.plan.armature[self.source_indices].astype(target_dtype)
        )


@final
class JointDriveBoxRows(StrictModule):
    """Box-constrained implicit PD drive rows for coupled velocity solvers.

    Each valid row enforces ``p in [impulse_lower, impulse_upper]`` orthogonal
    to ``(W + diag(compliance)) p + free_bias`` on velocity DOF ``v_dof_indices``.
    """

    v_dof_indices: Array
    compliance: Array
    free_bias: Array
    impulse_lower: Array
    impulse_upper: Array
    valid: Array


@final
class ImplicitJointDrivePlan(StrictModule, NonTrainableState):
    """Implicit PD joint drives in diagonal or box-constrained impulse mode.

    ``mode="implicit-diagonal"`` contributes exact linear backward-Euler
    diagonal mass augmentation ``h * kd + h^2 * ke`` and explicit effort
    ``ke * (q_tgt - q - h * v) + kd * (v_tgt - v)``. ``mode="box-constrained"``
    emits compliant box-constrained impulse rows enforcing
    ``[h * effort_lower, h * effort_upper]`` simultaneously with contact and
    stop impulses.
    """

    joint_ids: Array
    stiffness: Array
    damping: Array
    effort_lower: Array
    effort_upper: Array
    performance_envelope: JointDrivePerformanceEnvelope | None
    mode: JointDriveMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        stiffness: ArrayLike,
        damping: ArrayLike,
        effort_lower: ArrayLike = -np.inf,
        effort_upper: ArrayLike = np.inf,
        *,
        mode: JointDriveMode = "implicit-diagonal",
        performance_envelope: JointDrivePerformanceEnvelope | None = None,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        count = identifiers.size
        stiffness_ = _scalar_values("stiffness", stiffness, count, nonnegative=True)
        damping_ = _scalar_values("damping", damping, count, nonnegative=True)
        lower = _vector_values("effort_lower", effort_lower, count)
        upper = _vector_values("effort_upper", effort_upper, count)
        if np.any(lower > upper) or np.any(lower == np.inf) or np.any(upper == -np.inf):
            raise ValueError(
                "effort_lower must not exceed effort_upper; +inf lower and -inf "
                "upper bounds are invalid."
            )
        if performance_envelope is not None:
            if not isinstance(performance_envelope, JointDrivePerformanceEnvelope):
                raise TypeError(
                    "performance_envelope must be JointDrivePerformanceEnvelope or None."
                )
            env_shape = performance_envelope.max_effort.shape
            if env_shape not in ((), (count,)):
                raise ValueError(
                    f"performance_envelope shape {env_shape} must be scalar or ({count},)."
                )
        mode_ = parse(mode, JointDriveMode, "mode")
        fp_payload: dict[str, object] = {
            "kind": "implicit-joint-drive-plan",
            "mode": mode_,
            "values": array_tree_fingerprint(
                {
                    "joint_ids": identifiers,
                    "stiffness": stiffness_,
                    "damping": damping_,
                    "effort_lower": lower,
                    "effort_upper": upper,
                }
            ),
        }
        if performance_envelope is not None:
            fp_payload["performance_envelope"] = performance_envelope.envelope_id
        generated = canonical_fingerprint(fp_payload)
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.stiffness = jnp.asarray(stiffness_)
        self.damping = jnp.asarray(damping_)
        self.effort_lower = jnp.asarray(lower)
        self.effort_upper = jnp.asarray(upper)
        self.performance_envelope = performance_envelope
        self.mode = mode_
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedImplicitJointDrives:
        return PreparedImplicitJointDrives(self, articulation)


@final
class PreparedImplicitJointDrives(StrictModule, NonTrainableState):
    """Implicit PD drives bound to scalar configuration and velocity DOFs."""

    plan: ImplicitJointDrivePlan
    q_dof_indices: Array
    v_dof_indices: Array
    hinge_mask: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: ImplicitJointDrivePlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        q_dofs, v_dofs, hinge = reduced_scalar_joint_coordinate_dofs(
            articulation, np.asarray(plan.joint_ids), "Implicit drive"
        )
        self.plan = plan
        self.q_dof_indices = jnp.asarray(q_dofs)
        self.v_dof_indices = jnp.asarray(v_dofs)
        self.hinge_mask = jnp.asarray(hinge)
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.prepared_id = _prepared_identifier(
            "prepared-implicit-joint-drives", plan.plan_id, articulation.prepared_id
        )

    def _drive_inputs(
        self,
        lifted_configuration: ArrayLike,
        velocity: ArrayLike,
        target_position: ArrayLike,
        target_velocity: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        q = jnp.asarray(lifted_configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"lifted_configuration must be a floating vector of shape {(self.nq,)}."
            )
        v = jnp.asarray(velocity, dtype=q.dtype)
        if v.shape != (self.nv,):
            raise ValueError(f"velocity must have shape {(self.nv,)}.")
        count = self.plan.count
        q_tgt = jnp.asarray(target_position, dtype=q.dtype)
        v_tgt = jnp.asarray(target_velocity, dtype=q.dtype)
        if q_tgt.shape != (count,) or v_tgt.shape != (count,):
            raise ValueError(
                f"target_position and target_velocity must have shape {(count,)}."
            )
        step = jnp.asarray(step_size, dtype=q.dtype)
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        return q, v, q_tgt, v_tgt, step

    def clamp_impulse(
        self,
        velocity: ArrayLike,
        accumulated_impulse: ArrayLike,
        candidate_impulse: ArrayLike,
        effective_response: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> DriveEnvelopeClampResult:
        """Clamp candidate drive impulses to the configured performance envelope."""

        v = jnp.asarray(velocity)
        if v.shape != (self.nv,) or not jnp.issubdtype(v.dtype, jnp.floating):
            raise ValueError(f"velocity must be a floating vector of shape {(self.nv,)}.")
        dtype = v.dtype
        count = self.plan.count
        i0 = jnp.asarray(accumulated_impulse, dtype=dtype)
        ic = jnp.asarray(candidate_impulse, dtype=dtype)
        r = jnp.asarray(effective_response, dtype=dtype)
        step = jnp.asarray(step_size, dtype=dtype)
        if i0.shape != (count,) or ic.shape != (count,) or r.shape != (count,):
            raise ValueError(f"Impulse and response vectors must have shape {(count,)}.")
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        v_joint = v[self.v_dof_indices]
        if self.plan.performance_envelope is not None:
            return self.plan.performance_envelope.clamp_impulse(v_joint, i0, ic, r, step)
        zero = jnp.asarray(0.0, dtype=dtype)
        lower = self.plan.effort_lower.astype(dtype)
        upper = self.plan.effort_upper.astype(dtype)
        step_pos = jnp.isfinite(step) & (step > zero)
        max_abs = jnp.maximum(
            jnp.where(jnp.isfinite(lower), jnp.abs(step * lower), jnp.inf),
            jnp.where(jnp.isfinite(upper), jnp.abs(step * upper), jnp.inf),
        )
        res = clamp_drive_impulse_envelope(
            v_joint,
            i0,
            ic,
            r,
            max_impulse=jnp.where(step_pos, max_abs, zero),
        )
        lo_box = jnp.where(
            step_pos, jnp.where(jnp.isfinite(lower), step * lower, lower), zero
        )
        hi_box = jnp.where(
            step_pos, jnp.where(jnp.isfinite(upper), step * upper, upper), zero
        )
        clamped = jnp.clip(res.impulse, lo_box, hi_box)
        v_post = v_joint + (clamped - i0) * jnp.maximum(r, zero)
        return DriveEnvelopeClampResult(
            clamped,
            v_post,
            lo_box,
            hi_box,
            (ic < lo_box) | (ic > hi_box),
            jnp.zeros((count,), dtype=jnp.bool_),
            jnp.zeros((count,), dtype=jnp.bool_),
            res.finite & jnp.all(jnp.isfinite(clamped)),
        )

    def implicit_terms(
        self,
        lifted_configuration: ArrayLike,
        velocity: ArrayLike,
        target_position: ArrayLike,
        target_velocity: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        effective_response: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Return ``(diagonal_augmentation, explicit_effort)`` of shape ``(nv,)``."""
        q, v, q_tgt, v_tgt, step = self._drive_inputs(
            lifted_configuration, velocity, target_position, target_velocity, step_size
        )
        dtype = q.dtype
        zeros = jnp.zeros((self.nv,), dtype=dtype)
        match self.plan.mode:
            case "implicit-diagonal":
                ke = self.plan.stiffness.astype(dtype)
                kd = self.plan.damping.astype(dtype)
                q_joint = q[self.q_dof_indices]
                v_joint = v[self.v_dof_indices]
                d_aug_local = step * kd + (step * step) * ke
                tau_local = ke * (q_tgt - q_joint - step * v_joint) + kd * (
                    v_tgt - v_joint
                )
                count = self.plan.count
                r_eff: Array | None
                if effective_response is None:
                    r_eff = None
                else:
                    r_eff = jnp.asarray(effective_response, dtype=dtype)
                    if r_eff.shape != (count,):
                        raise ValueError(
                            f"effective_response must have shape {(count,)}."
                        )
                d_aug_local, tau_local = _clamp_implicit_drive_terms(
                    v_joint,
                    tau_local,
                    d_aug_local,
                    step,
                    self.plan.effort_lower.astype(dtype),
                    self.plan.effort_upper.astype(dtype),
                    self.plan.performance_envelope,
                    r_eff,
                )
                diagonal = zeros.at[self.v_dof_indices].add(d_aug_local)
                effort = zeros.at[self.v_dof_indices].add(tau_local)
                return diagonal, effort
            case "box-constrained":
                return zeros, zeros
            case unknown:
                assert_never(unknown)

    def box_constraint_rows(
        self,
        lifted_configuration: ArrayLike,
        velocity: ArrayLike,
        target_position: ArrayLike,
        target_velocity: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        effective_response: ArrayLike | None = None,
        accumulated_impulse: ArrayLike | None = None,
    ) -> JointDriveBoxRows:
        """Return compliant box-constrained impulse rows for coupled solvers.

        Each active row encodes ``v_1 + compliance * p + free_bias = 0`` inside
        the impulse box ``[impulse_lower, impulse_upper]``, which is algebraically
        equivalent to ``p = h * (ke * (q_tgt - q_0 - h * v_1) + kd * (v_tgt - v_1))``.
        ``free_bias`` carries only the pure target term without baking in ``v_0``.
        When a :class:`JointDrivePerformanceEnvelope` is attached, impulse box
        bounds are tightened to the implicit DC-motor velocity-effort and back-EMF
        envelope.
        """
        q, v, q_tgt, v_tgt, step = self._drive_inputs(
            lifted_configuration, velocity, target_position, target_velocity, step_size
        )
        dtype = q.dtype
        count = self.plan.count
        zeros = jnp.zeros((count,), dtype=dtype)
        false = jnp.zeros((count,), dtype=jnp.bool_)
        match self.plan.mode:
            case "implicit-diagonal":
                return JointDriveBoxRows(
                    self.v_dof_indices, zeros, zeros, zeros, zeros, false
                )
            case "box-constrained":
                zero = jnp.asarray(0.0, dtype=dtype)
                one = jnp.asarray(1.0, dtype=dtype)
                ke = self.plan.stiffness.astype(dtype)
                kd = self.plan.damping.astype(dtype)
                q_joint = q[self.q_dof_indices]
                rate_gain = kd + step * ke
                active = (step > zero) & (rate_gain > zero)
                safe_step = jnp.where(active, step, one)
                safe_gain = jnp.where(active, rate_gain, one)
                compliance = jnp.where(active, one / (safe_step * safe_gain), zero)
                target_effort = ke * (q_tgt - q_joint) + kd * v_tgt
                free_bias = jnp.where(active, -target_effort / safe_gain, zero)
                lower = self.plan.effort_lower.astype(dtype)
                upper = self.plan.effort_upper.astype(dtype)
                impulse_lower = jnp.where(
                    active,
                    jnp.where(jnp.isfinite(lower), step * lower, lower),
                    zero,
                )
                impulse_upper = jnp.where(
                    active,
                    jnp.where(jnp.isfinite(upper), step * upper, upper),
                    zero,
                )
                if self.plan.performance_envelope is not None:
                    v_joint = v[self.v_dof_indices]
                    r = (
                        zeros
                        if effective_response is None
                        else jnp.asarray(effective_response, dtype=dtype)
                    )
                    i0 = (
                        zeros
                        if accumulated_impulse is None
                        else jnp.asarray(accumulated_impulse, dtype=dtype)
                    )
                    if r.shape != (count,) or i0.shape != (count,):
                        raise ValueError(
                            f"effective_response and accumulated_impulse must have shape {(count,)}."
                        )
                    env_lo, env_hi, env_infeas = (
                        self.plan.performance_envelope.effective_impulse_bounds(
                            v_joint, i0, r, step
                        )
                    )
                    tight_lo = jnp.maximum(impulse_lower, env_lo)
                    tight_hi = jnp.minimum(impulse_upper, env_hi)
                    collapsed = env_infeas | (tight_lo > tight_hi)
                    impulse_lower = jnp.where(active & ~collapsed, tight_lo, zero)
                    impulse_upper = jnp.where(active & ~collapsed, tight_hi, zero)
                return JointDriveBoxRows(
                    self.v_dof_indices,
                    compliance,
                    free_bias,
                    impulse_lower,
                    impulse_upper,
                    active,
                )
            case unknown:
                assert_never(unknown)


@final
class JointFrictionPlan(StrictModule, NonTrainableState):
    """Dry plus load-dependent Coulomb friction on reduced scalar joints.

    The friction effort limit is ``tau_max = dry_friction + load_coefficient *
    (||F_j|| + ||T_j||)``, producing symmetric box-impulse bounds
    ``[-h * tau_max, +h * tau_max]``.
    """

    joint_ids: Array
    dry_friction: Array
    load_coefficient: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        dry_friction: ArrayLike,
        load_coefficient: ArrayLike = 0.0,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers = _joint_identifiers(joint_ids)
        count = identifiers.size
        dry = _scalar_values("dry_friction", dry_friction, count, nonnegative=True)
        load = _scalar_values(
            "load_coefficient", load_coefficient, count, nonnegative=True
        )
        generated = canonical_fingerprint(
            {
                "kind": "joint-friction-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "dry_friction": dry,
                        "load_coefficient": load,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.dry_friction = jnp.asarray(dry)
        self.load_coefficient = jnp.asarray(load)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedJointFriction:
        return PreparedJointFriction(self, articulation)


@final
class PreparedJointFriction(StrictModule, NonTrainableState):
    """Dry and load-dependent joint friction bound to reduced DOFs and edges."""

    plan: JointFrictionPlan
    v_dof_indices: Array
    edge_indices: Array
    nv: int = eqx.field(static=True)
    edge_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: JointFrictionPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        requested = np.asarray(plan.joint_ids, dtype=np.int64)
        v_dofs, _ = reduced_scalar_joint_dofs(articulation, requested, "Joint friction")
        edge_by_id = {
            int(identifier): edge
            for edge, identifier in enumerate(
                np.asarray(articulation.joint_ids, dtype=np.int64)
            )
        }
        edges = np.asarray(
            [edge_by_id[int(identifier)] for identifier in requested],
            dtype=np.int32,
        )
        self.plan = plan
        self.v_dof_indices = jnp.asarray(v_dofs)
        self.edge_indices = jnp.asarray(edges)
        self.nv = articulation.nv
        self.edge_count = articulation.edge_count
        self.prepared_id = _prepared_identifier(
            "prepared-joint-friction", plan.plan_id, articulation.prepared_id
        )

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
                else self.plan.dry_friction.dtype
            )
            tau_max = self.plan.dry_friction.astype(dtype)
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
            selected = wrenches[self.edge_indices]
            force_sq = jnp.sum(selected[:, :3] * selected[:, :3], axis=-1)
            torque_sq = jnp.sum(selected[:, 3:] * selected[:, 3:], axis=-1)
            force_norm = jnp.where(
                force_sq > 0.0,
                jnp.sqrt(jnp.where(force_sq > 0.0, force_sq, 1.0)),
                0.0,
            )
            torque_norm = jnp.where(
                torque_sq > 0.0,
                jnp.sqrt(jnp.where(torque_sq > 0.0, torque_sq, 1.0)),
                0.0,
            )
            tau_max = self.plan.dry_friction.astype(
                dtype
            ) + self.plan.load_coefficient.astype(dtype) * (force_norm + torque_norm)
        bound = step.astype(dtype) * tau_max
        return -bound, bound


def _voltage_bounds(
    value: tuple[ArrayLike, ArrayLike] | ArrayLike, count: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize motor terminal voltage bounds to ``(count,)`` arrays."""

    if isinstance(value, tuple) and len(value) == 2:
        lower = _vector_values("voltage_lower", value[0], count)
        upper = _vector_values("voltage_upper", value[1], count)
    else:
        array = np.asarray(value, dtype=np.float64)
        if array.shape == (2,):
            lower = np.full((count,), array[0], dtype=np.float64)
            upper = np.full((count,), array[1], dtype=np.float64)
        elif array.shape == (count, 2):
            lower = array[:, 0].copy()
            upper = array[:, 1].copy()
        else:
            raise ValueError(
                f"voltage_bounds must be a (lower, upper) pair or have shape "
                f"(2,) or ({count}, 2)."
            )
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("voltage_bounds must not contain NaN.")
    if np.any(lower >= upper) or np.any(lower == np.inf) or np.any(upper == -np.inf):
        raise ValueError("voltage_bounds lower must lie strictly below upper.")
    return lower, upper


@final
class ElectromechanicalMotorLedger(StrictModule):
    """Electrical and mechanical energy/power closure ledger for one dynamic step.

    Satisfies the discrete implicit-Euler electromechanical identity
    ``E_mag^{n+1} - E_mag^n + E_Joule + E_num + E_back_emf = E_elec_in`` to
    machine precision. When ``K_t == K_e`` and the effort clamp is inactive,
    ``E_back_emf == mechanical_work_j``.
    """

    initial_magnetic_energy_j: Array
    candidate_magnetic_energy_j: Array
    electrical_input_energy_j: Array
    resistive_loss_j: Array
    numerical_dissipation_j: Array
    back_emf_conversion_energy_j: Array
    mechanical_work_j: Array
    electrical_input_power_w: Array
    resistive_power_w: Array
    back_emf_power_w: Array
    mechanical_power_w: Array
    closure_residual_j: Array
    finite: Array
    successful: Array


@final
class ElectromechanicalMotorStepResult(StrictModule):
    """Dynamic RL+back-EMF implicit-Euler motor step with energy ledger."""

    candidate_current_a: Array
    accepted_current_a: Array
    current_rate_a_s: Array
    generalized_effort: Array
    actuator_effort: Array
    clamped_voltage_v: Array
    back_emf_v: Array
    net_voltage_v: Array
    voltage_margin: Array
    effort_margin: Array
    voltage_saturated: Array
    effort_saturated: Array
    disabled: Array
    joint_rate: Array
    circuit: CoupledInductanceStepResult
    ledger: ElectromechanicalMotorLedger
    finite: Array
    successful: Array


@final
class ElectromechanicalMotorEvaluation(StrictModule):
    """Quasistatic ``L -> 0`` algebraic electromechanical motor evaluation."""

    current_a: Array
    generalized_effort: Array
    actuator_effort: Array
    clamped_voltage_v: Array
    back_emf_v: Array
    net_voltage_v: Array
    voltage_margin: Array
    effort_margin: Array
    voltage_saturated: Array
    effort_saturated: Array
    disabled: Array
    joint_rate: Array
    electrical_input_power_w: Array
    resistive_power_w: Array
    back_emf_power_w: Array
    mechanical_power_w: Array
    power_closure_residual_w: Array
    linear_residual_norm: Array
    finite: Array
    successful: Array


@final
class ElectromechanicalJointMotorPlan(StrictModule, NonTrainableState):
    """Coupled RL + back-EMF electromechanical motors on scalar joints.

    Composes a reciprocal `PreparedCoupledInductance` circuit with per-motor
    torque constants ``K_t``, back-EMF constants ``K_e``, signed gear ratios
    ``N``, effort limits, and terminal voltage bounds.
    """

    joint_ids: Array
    inductance: PreparedCoupledInductance
    torque_constant_nm_per_a: Array
    back_emf_constant_v_s_per_rad: Array
    gear_ratio: Array
    effort_limit: Array
    voltage_lower: Array
    voltage_upper: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        inductance: CoupledInductancePlan | PreparedCoupledInductance,
        /,
        *,
        torque_constant_nm_per_a: ArrayLike,
        back_emf_constant_v_s_per_rad: ArrayLike | None = None,
        gear_ratio: ArrayLike = 1.0,
        effort_limit: ArrayLike = np.inf,
        voltage_bounds: tuple[ArrayLike, ArrayLike] | ArrayLike = (-np.inf, np.inf),
        plan_id: str | None = None,
    ) -> None:
        identifiers = np.asarray(joint_ids)
        if identifiers.ndim != 1 or not np.issubdtype(identifiers.dtype, np.integer):
            raise TypeError("joint_ids must be a rank-1 integer array.")
        identifiers = identifiers.astype(np.int64, copy=False)
        count = identifiers.size
        if isinstance(inductance, CoupledInductancePlan):
            prepared_circuit = inductance.prepare()
        elif isinstance(inductance, PreparedCoupledInductance):
            prepared_circuit = inductance
        else:
            raise TypeError(
                "inductance must be CoupledInductancePlan or PreparedCoupledInductance."
            )
        if prepared_circuit.winding_count != count:
            raise ValueError(
                f"inductance winding_count ({prepared_circuit.winding_count}) must "
                f"equal the number of motor joint_ids ({count})."
            )
        kt = _scalar_values(
            "torque_constant_nm_per_a",
            torque_constant_nm_per_a,
            count,
            positive=True,
        )
        ke = (
            kt.copy()
            if back_emf_constant_v_s_per_rad is None
            else _scalar_values(
                "back_emf_constant_v_s_per_rad",
                back_emf_constant_v_s_per_rad,
                count,
                positive=True,
            )
        )
        gear = _scalar_values("gear_ratio", gear_ratio, count)
        if np.any(gear == 0.0):
            raise ValueError(
                "gear_ratio must be nonzero; disable a motor with effort_limit=0."
            )
        limit = _vector_values("effort_limit", effort_limit, count)
        if np.any(limit < 0.0):
            raise ValueError("effort_limit must be nonnegative.")
        v_lower, v_upper = _voltage_bounds(voltage_bounds, count)
        generated = canonical_fingerprint(
            {
                "kind": "electromechanical-joint-motor-plan",
                "inductance": prepared_circuit.plan_id,
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "torque_constant_nm_per_a": kt,
                        "back_emf_constant_v_s_per_rad": ke,
                        "gear_ratio": gear,
                        "effort_limit": limit,
                        "voltage_lower": v_lower,
                        "voltage_upper": v_upper,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.inductance = prepared_circuit
        self.torque_constant_nm_per_a = jnp.asarray(kt)
        self.back_emf_constant_v_s_per_rad = jnp.asarray(ke)
        self.gear_ratio = jnp.asarray(gear)
        self.effort_limit = jnp.asarray(limit)
        self.voltage_lower = jnp.asarray(v_lower)
        self.voltage_upper = jnp.asarray(v_upper)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    @property
    def voltage_bounds(self) -> tuple[Array, Array]:
        return self.voltage_lower, self.voltage_upper

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedElectromechanicalJointMotors:
        return PreparedElectromechanicalJointMotors(self, articulation)


@final
class PreparedElectromechanicalJointMotors(StrictModule, NonTrainableState):
    """Electromechanical joint motors bound to reduced velocity DOFs by joint ID."""

    plan: ElectromechanicalJointMotorPlan
    inductance: PreparedCoupledInductance
    dof_indices: Array
    hinge_mask: Array
    nv: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: ElectromechanicalJointMotorPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        dofs, hinge = reduced_scalar_joint_dofs(
            articulation, np.asarray(plan.joint_ids), "Electromechanical motor"
        )
        self.plan = plan
        self.inductance = plan.inductance
        self.dof_indices = jnp.asarray(dofs)
        self.hinge_mask = jnp.asarray(hinge)
        self.nv = articulation.nv
        self.prepared_id = _prepared_identifier(
            "prepared-electromechanical-joint-motors",
            plan.plan_id,
            articulation.prepared_id,
        )

    def _electrical_drive(
        self, voltage_v: ArrayLike, joint_velocity: ArrayLike, /
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        rate = jnp.asarray(joint_velocity)
        if rate.shape != (self.nv,) or not jnp.issubdtype(rate.dtype, jnp.floating):
            raise ValueError(
                f"joint_velocity must be a floating vector of shape {(self.nv,)}."
            )
        circuit_dtype = self.inductance.inductance_h.dtype
        requested = jnp.asarray(voltage_v, dtype=circuit_dtype)
        if requested.shape != (self.plan.count,):
            raise ValueError(f"voltage_v must have shape {(self.plan.count,)}.")
        v_lower = self.plan.voltage_lower.astype(circuit_dtype)
        v_upper = self.plan.voltage_upper.astype(circuit_dtype)
        clamped = jnp.clip(requested, v_lower, v_upper)
        voltage_margin = jnp.minimum(requested - v_lower, v_upper - requested)
        voltage_saturated = (requested < v_lower) | (requested > v_upper)
        joint_rate = rate[self.dof_indices].astype(circuit_dtype)
        back_emf = (
            self.plan.back_emf_constant_v_s_per_rad.astype(circuit_dtype)
            * self.plan.gear_ratio.astype(circuit_dtype)
            * joint_rate
        )
        net_voltage = clamped - back_emf
        return (
            rate,
            requested,
            clamped,
            voltage_margin,
            voltage_saturated,
            joint_rate,
            back_emf,
            net_voltage,
        )

    def _mechanical_effort(self, current: Array, /) -> tuple[Array, Array, Array, Array]:
        dtype = current.dtype
        gear = self.plan.gear_ratio.astype(dtype)
        kt = self.plan.torque_constant_nm_per_a.astype(dtype)
        limit = self.plan.effort_limit.astype(dtype)
        transmitted = gear * kt * current
        effort = jnp.clip(transmitted, -limit, limit)
        effort_margin = limit - jnp.abs(transmitted)
        effort_saturated = jnp.abs(transmitted) > limit
        disabled = limit == 0.0
        return effort, effort_margin, effort_saturated, disabled

    def _dynamic_energy_ledger(
        self,
        circuit: CoupledInductanceStepResult,
        clamped: Array,
        back_emf: Array,
        joint_rate: Array,
        safe_dt: Array,
        /,
    ) -> ElectromechanicalMotorLedger:
        circuit_dtype = self.inductance.inductance_h.dtype
        candidate = circuit.candidate_current_a
        cand_effort, _, _, _ = self._mechanical_effort(candidate)
        elec_power = contract("i,i->", candidate, clamped)
        resistive_power = circuit.energy.resistive_power_w
        back_emf_power = contract("i,i->", candidate, back_emf)
        mech_power = contract("i,i->", cand_effort, joint_rate)
        elec_energy = safe_dt * elec_power
        back_emf_energy = safe_dt * back_emf_power
        mech_work = safe_dt * mech_power
        closure = (
            circuit.ledger.candidate_energy_j
            - circuit.ledger.initial_energy_j
            - elec_energy
            + circuit.ledger.resistive_loss_j
            + circuit.ledger.numerical_dissipation_j
            + back_emf_energy
        )
        ledger_finite = (
            circuit.ledger.finite
            & jnp.isfinite(elec_energy)
            & jnp.isfinite(back_emf_energy)
            & jnp.isfinite(mech_work)
            & jnp.isfinite(closure)
        )
        scale = jnp.maximum(
            jnp.asarray(1.0, dtype=circuit_dtype),
            jnp.maximum(
                jnp.maximum(
                    jnp.abs(circuit.ledger.initial_energy_j),
                    jnp.abs(circuit.ledger.candidate_energy_j),
                ),
                jnp.maximum(jnp.abs(elec_energy), jnp.abs(back_emf_energy)),
            ),
        )
        tolerance = 1024.0 * jnp.finfo(circuit_dtype).eps * scale
        ledger_valid = ledger_finite & (jnp.abs(closure) <= tolerance)
        return ElectromechanicalMotorLedger(
            circuit.ledger.initial_energy_j,
            circuit.ledger.candidate_energy_j,
            elec_energy,
            circuit.ledger.resistive_loss_j,
            circuit.ledger.numerical_dissipation_j,
            back_emf_energy,
            mech_work,
            elec_power,
            resistive_power,
            back_emf_power,
            mech_power,
            closure,
            ledger_finite,
            ledger_valid,
        )

    def step_dynamic(
        self,
        current_a: ArrayLike,
        voltage_v: ArrayLike,
        joint_velocity: ArrayLike,
        dt_s: ArrayLike,
        /,
    ) -> ElectromechanicalMotorStepResult:
        """Advance coupled RL winding currents with back-EMF via implicit Euler."""

        (
            rate,
            requested,
            clamped,
            voltage_margin,
            voltage_saturated,
            joint_rate,
            back_emf,
            net_voltage,
        ) = self._electrical_drive(voltage_v, joint_velocity)
        circuit_dtype = self.inductance.inductance_h.dtype
        current = jnp.asarray(current_a, dtype=circuit_dtype)
        dt = jnp.asarray(dt_s, dtype=circuit_dtype)
        if current.shape != (self.plan.count,) or dt.shape != ():
            raise ValueError(
                "current_a must match the motor count and dt_s must be scalar."
            )
        circuit = self.inductance.step_implicit_euler(current, net_voltage, dt)
        safe_dt = jnp.where(
            circuit.domain_valid, dt, jnp.asarray(1.0, dtype=circuit_dtype)
        )
        ledger = self._dynamic_energy_ledger(
            circuit, clamped, back_emf, joint_rate, safe_dt
        )
        input_finite = (
            jnp.all(jnp.isfinite(current))
            & jnp.all(jnp.isfinite(requested))
            & jnp.all(jnp.isfinite(rate))
            & jnp.isfinite(dt)
        )
        provisional_current = jnp.where(
            input_finite & circuit.successful & ledger.successful,
            circuit.accepted_current_a,
            current,
        )
        effort, effort_margin, effort_saturated, disabled = self._mechanical_effort(
            provisional_current
        )
        raw_generalized = (
            jnp.zeros_like(rate).at[self.dof_indices].add(effort.astype(rate.dtype))
        )
        finite = (
            input_finite
            & circuit.finite
            & ledger.finite
            & jnp.all(jnp.isfinite(effort))
            & jnp.all(jnp.isfinite(raw_generalized))
        )
        successful = input_finite & circuit.successful & ledger.successful & finite
        accepted_current = jnp.where(successful, circuit.accepted_current_a, current)
        accepted_effort = jnp.where(successful, effort, jnp.zeros_like(effort))
        generalized = jnp.where(
            successful, raw_generalized, jnp.zeros_like(raw_generalized)
        )
        return ElectromechanicalMotorStepResult(
            circuit.candidate_current_a,
            accepted_current,
            circuit.current_rate_a_s,
            generalized,
            accepted_effort.astype(rate.dtype),
            clamped,
            back_emf,
            net_voltage,
            voltage_margin,
            effort_margin,
            voltage_saturated,
            effort_saturated,
            disabled,
            joint_rate.astype(rate.dtype),
            circuit,
            ledger,
            finite,
            successful,
        )

    def evaluate_quasistatic(
        self, voltage_v: ArrayLike, joint_velocity: ArrayLike, /
    ) -> ElectromechanicalMotorEvaluation:
        """Evaluate the algebraic ``L -> 0`` steady-current limit ``R I = V - K_e N v``."""

        (
            rate,
            requested,
            clamped,
            voltage_margin,
            voltage_saturated,
            joint_rate,
            back_emf,
            net_voltage,
        ) = self._electrical_drive(voltage_v, joint_velocity)
        circuit_dtype = self.inductance.inductance_h.dtype
        resistance = self.inductance.resistance_ohm.astype(circuit_dtype)
        operator = DenseLinearOperator(
            resistance, operator_id=f"{self.prepared_id}:resistance"
        )
        eps = float(jnp.finfo(circuit_dtype).eps)
        policy = LinearSolvePolicy(
            DenseLU(),
            tolerance=TolerancePolicy(
                relative=max(1.0e-12, 128.0 * eps),
                absolute=max(1.0e-14, 128.0 * eps),
            ),
            differentiation=DifferentiationPolicy("mathematical"),
            failure=FailurePolicy("status"),
        )
        linear, evidence = solve_checked(
            LinearSystem(operator), net_voltage, policy=policy
        )
        candidate_current = linear.value
        effort, effort_margin, effort_saturated, disabled = self._mechanical_effort(
            candidate_current
        )
        elec_power = contract("i,i->", candidate_current, clamped)
        resistive_power = contract(
            "i,ij,j->", candidate_current, resistance, candidate_current
        )
        back_emf_power = contract("i,i->", candidate_current, back_emf)
        mech_power = contract("i,i->", effort, joint_rate)
        power_closure = resistive_power + back_emf_power - elec_power
        raw_generalized = (
            jnp.zeros_like(rate).at[self.dof_indices].add(effort.astype(rate.dtype))
        )
        input_finite = jnp.all(jnp.isfinite(requested)) & jnp.all(jnp.isfinite(rate))
        finite = (
            input_finite
            & evidence.finite
            & jnp.all(jnp.isfinite(candidate_current))
            & jnp.all(jnp.isfinite(effort))
            & jnp.all(jnp.isfinite(raw_generalized))
            & jnp.isfinite(power_closure)
        )
        successful = (
            input_finite
            & linear.successful
            & evidence.valid
            & finite
            & (resistive_power >= 0.0)
        )
        accepted_current = jnp.where(
            successful, candidate_current, jnp.zeros_like(candidate_current)
        )
        accepted_effort = jnp.where(successful, effort, jnp.zeros_like(effort))
        generalized = jnp.where(
            successful, raw_generalized, jnp.zeros_like(raw_generalized)
        )
        return ElectromechanicalMotorEvaluation(
            accepted_current,
            generalized,
            accepted_effort.astype(rate.dtype),
            clamped,
            back_emf,
            net_voltage,
            voltage_margin,
            effort_margin,
            voltage_saturated,
            effort_saturated,
            disabled,
            joint_rate.astype(rate.dtype),
            elec_power,
            resistive_power,
            back_emf_power,
            mech_power,
            power_closure,
            evidence.true_residual_norm,
            finite,
            successful,
        )


__all__ = [
    "CompliantRigidJointLawPlan",
    "DissipativeRigidJointLawPlan",
    "ElectromechanicalJointMotorPlan",
    "ElectromechanicalMotorEvaluation",
    "ElectromechanicalMotorLedger",
    "ElectromechanicalMotorStepResult",
    "ImplicitJointDrivePlan",
    "JointArmaturePlan",
    "JointDriveBoxRows",
    "JointDriveMode",
    "JointFrictionPlan",
    "PreparedCompliantRigidJointLaw",
    "PreparedDissipativeRigidJointLaw",
    "PreparedElectromechanicalJointMotors",
    "PreparedImplicitJointDrives",
    "PreparedJointArmature",
    "PreparedJointFriction",
    "PreparedRigidJointEffortMotor",
    "PreparedRigidJointPDServo",
    "PreparedScalarJointDamping",
    "PreparedScalarJointMotors",
    "RigidJointCoordinate",
    "RigidJointEffortMotorPlan",
    "RigidJointHingeCoordinateState",
    "RigidJointHingeCoordinateUpdate",
    "RigidJointLawCompatibility",
    "RigidJointLawEvaluation",
    "RigidJointLawEvidence",
    "RigidJointPDServoPlan",
    "ScalarJointDampingEvaluation",
    "ScalarJointDampingPlan",
    "ScalarJointMotorEvaluation",
    "ScalarJointMotorPlan",
    "accept_rigid_joint_hinge_coordinate",
    "candidate_rigid_joint_hinge_coordinate",
    "evaluate_rigid_joint_law_compatibility",
    "update_rigid_joint_hinge_coordinate",
]
