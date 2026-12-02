#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from enum import IntFlag
from typing import Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization._lagrangian_marker import LagrangianMarkerKinematics
from ..discretization.finite_volume._incompressible import (
    FaceVelocity,
    PreparedMACOperators,
)
from ..discretization.finite_volume._mac_boundary import (
    MACBoundaryPlan,
    MACBoundaryStageData,
    PreparedMACBoundaryPlan,
)
from ..discretization.finite_volume._mac_marker_transfer import (
    MACMarkerRelation,
    MACMarkerRouteState,
    MACMarkerTransferDiagnostics,
    PreparedMACMarkerTransfer,
)
from ..linalg import (
    ArraySpace,
    BlockLinearOperator,
    BlockSpace,
    DiagonalPairing,
    DifferentiationPolicy,
    FunctionLinearOperator,
    GMRES,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorProperties,
    RankPolicy,
    solve,
    svd as svd_linalg,
    TolerancePolicy,
)
from ..typing import checked
from ._mac_immersed_preconditioner import (
    MACImmersedPressureBlockPreconditionerPlan,
)
from ._mac_stage_inverse_general import (
    MACOperatorStageInverseMomentum,
    MACVariableDensityStageInverseMomentum,
)
from ._mac_stage_inverse_momentum import (
    MACDiagonalStageInverseMomentum,
    MACHelmholtzStageInverseMomentum,
    MACStageInverseMomentum,
    MACStageInverseMomentumDiagnostics,
)
from ._structured_incompressible import MACPressureClosureReport


MACImmersedBoundarySolveMethod: TypeAlias = Literal["iterative"]


class MACImmersedBoundaryProjectionStatus(IntFlag):
    SUCCESS = 0
    INVALID_COEFFICIENT = 1
    BOUNDARY_FAILED = 2
    TRANSFER_FAILED = 4
    LINEAR_SOLVE_FAILED = 8
    NONFINITE = 16
    PRESSURE_GAUGE_FAILED = 32
    DIVERGENCE_FAILED = 64
    MARKER_SLIP_FAILED = 128
    KKT_RESIDUAL_FAILED = 256
    ROUTE_CHANGED = 512
    MARKER_RANK_FAILED = 1024


class MACImmersedBoundaryProjectionResult(StrictModule):
    """One exact pressure-plus-marker correction with fail-closed evidence."""

    velocity: FaceVelocity
    candidate_velocity: FaceVelocity
    pressure: Array
    pressure_increment: Array
    marker_force_density: Array
    candidate_marker_force_density: Array
    relation: MACMarkerRelation
    route_state: MACMarkerRouteState
    route_unchanged: Array
    constraint_normals: Array
    differentiation_certified: Array
    transfer_diagnostics: MACMarkerTransferDiagnostics
    marker_velocity_before: Array
    marker_velocity_after: Array
    marker_slip: Array
    divergence_before: Array
    divergence_after: Array
    inverse_momentum_diagnostics: MACStageInverseMomentumDiagnostics
    stage_inverse_id: str = eqx.field(static=True)
    kkt_residual: tuple[Array, Array]
    kkt_residual_norm: Array
    gauge_defect: Array
    closure: MACPressureClosureReport
    linear: LinearSolveResult
    marker_numerical_rank: Array
    marker_condition: Array
    marker_rank_certified: Array
    status: Array
    finite: Array
    converged: Array
    pressure_block_preconditioner_id: str = eqx.field(static=True)
    constraint_mode: str = eqx.field(static=True)
    projection_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.converged


class MACImmersedBoundaryProjectionPlan(StrictModule, NonTrainableState):
    """Unit-density projection enforcing divergence and marker constraints.

    The default retains the existing full-vector no-slip constraint. Supplying
    ``marker_constraint_normals`` selects its weighted normal-only KKT restriction,
    leaving tangential momentum to an explicit traction owner.
    """

    operators: PreparedMACOperators
    boundaries: PreparedMACBoundaryPlan
    transfer: PreparedMACMarkerTransfer
    constraint_length: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    linear_policy: LinearSolvePolicy
    pressure_block_preconditioner: MACImmersedPressureBlockPreconditionerPlan
    maximum_rank_check_size: int = eqx.field(static=True)
    condition_limit: float = eqx.field(static=True)
    require_rank_certification: bool = eqx.field(static=True)
    solve_method: MACImmersedBoundarySolveMethod = eqx.field(static=True)
    closure_id: str = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operators: PreparedMACOperators,
        transfer: PreparedMACMarkerTransfer,
        /,
        *,
        boundaries: PreparedMACBoundaryPlan | MACBoundaryPlan | None = None,
        constraint_length: float | None = None,
        tolerance: float = 1.0e-9,
        maximum_iterations: int = 500,
        linear_policy: LinearSolvePolicy | None = None,
        pressure_block_preconditioner: (
            MACImmersedPressureBlockPreconditionerPlan | None
        ) = None,
        maximum_rank_check_size: int = 256,
        condition_limit: float = 1.0e10,
        require_rank_certification: bool = True,
    ) -> None:
        if transfer.operators.prepared_id != operators.prepared_id:
            raise ValueError("Transfer and projection must share MAC operators.")
        boundaries_ = (
            MACBoundaryPlan(operators).prepare()
            if boundaries is None
            else boundaries.prepare()
            if isinstance(boundaries, MACBoundaryPlan)
            else boundaries
        )
        if not isinstance(boundaries_, PreparedMACBoundaryPlan):
            raise TypeError(
                "boundaries must be a prepared or unprepared MAC boundary plan."
            )
        if boundaries_.operators.prepared_id != operators.prepared_id:
            raise ValueError("Projection boundaries must share MAC operators.")
        spacings = []
        for axis in operators.discretization.grid.structured_axes:
            widths = np.asarray(axis.interval_widths, dtype=np.float64)
            spacings.extend(float(value) for value in widths)
        length = min(spacings) if constraint_length is None else float(constraint_length)
        tolerance_ = float(tolerance)
        iterations = int(maximum_iterations)
        if (
            not np.isfinite(length)
            or length <= 0.0
            or not np.isfinite(tolerance_)
            or tolerance_ <= 0.0
            or iterations <= 0
        ):
            raise ValueError("Constraint length, tolerance, and iterations are invalid.")
        block_preconditioner = (
            MACImmersedPressureBlockPreconditionerPlan()
            if pressure_block_preconditioner is None
            else pressure_block_preconditioner
        )
        if not isinstance(
            block_preconditioner, MACImmersedPressureBlockPreconditionerPlan
        ):
            raise TypeError(
                "pressure_block_preconditioner must be an immersed pressure-block plan."
            )
        policy = (
            LinearSolvePolicy(
                GMRES(restart=min(50, iterations)),
                tolerance=TolerancePolicy(
                    relative=tolerance_, absolute=tolerance_, max_steps=iterations
                ),
                preconditioning=block_preconditioner.policy(),
                differentiation=DifferentiationPolicy("mathematical"),
            )
            if linear_policy is None
            else linear_policy
        )
        if not isinstance(policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be LinearSolvePolicy or None.")
        rank_limit = int(maximum_rank_check_size)
        if rank_limit <= 0:
            raise ValueError("maximum_rank_check_size must be positive.")
        condition_limit_ = float(condition_limit)
        if not np.isfinite(condition_limit_) or condition_limit_ <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one.")
        closure_id = canonical_fingerprint(
            {
                "kind": "mac-immersed-pressure-closure",
                "boundaries": boundaries_.prepared_id,
                "closure": boundaries_.closure_kind,
                "constraint_length": length,
            }
        )
        problem_id = canonical_fingerprint(
            {
                "kind": "mac-immersed-boundary-linear-system",
                "operators": operators.prepared_id,
                "transfer": transfer.prepared_id,
                "closure": closure_id,
            }
        )
        self.operators = operators
        self.boundaries = boundaries_
        self.transfer = transfer
        self.constraint_length = length
        self.tolerance = tolerance_
        self.linear_policy = policy
        self.pressure_block_preconditioner = block_preconditioner
        self.maximum_rank_check_size = rank_limit
        self.condition_limit = condition_limit_
        self.require_rank_certification = bool(require_rank_certification)
        self.solve_method = "iterative"
        self.closure_id = closure_id
        self.problem_id = problem_id
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mac-immersed-boundary-projection-plan",
                "problem": problem_id,
                "linear_method": policy.method.name,
                "maximum_rank_check_size": rank_limit,
                "condition_limit": condition_limit_,
                "require_rank_certification": bool(require_rank_certification),
                "pressure_block_preconditioner": block_preconditioner.plan_id,
            }
        )

    def _stage(self, stage: MACBoundaryStageData | None, /) -> MACBoundaryStageData:
        return (
            self.boundaries.evaluate(jnp.asarray(0.0), None)
            if stage is None
            else self.boundaries.validate_stage(stage)
        )

    def _bind_marker_constraint(
        self,
        relation: MACMarkerRelation,
        target_velocity: Array,
        marker_constraint_normals: ArrayLike | None,
        /,
    ) -> tuple[
        Array,
        ArraySpace,
        Callable[[FaceVelocity], Array],
        Callable[[Array], FaceVelocity],
        Callable[[Array], Array],
        Callable[[Array], Array],
        Array,
        str,
    ]:
        """Bind matching gather, spread and multiplier coordinates on one marker space."""
        dtype = self.operators.pressure_space.dtype
        markers = self.transfer.markers
        normal_mode = marker_constraint_normals is not None
        if normal_mode:
            raw_normals = jnp.asarray(marker_constraint_normals, dtype=dtype)
            expected_normal_shape = (markers.capacity, markers.ambient_dimension)
            if raw_normals.shape != expected_normal_shape:
                raise ValueError(
                    f"marker_constraint_normals must have shape {expected_normal_shape}."
                )
            active_normals = markers.active_values(raw_normals)
            normal_norm = jnp.sqrt(jnp.sum(active_normals * active_normals, axis=-1))
            active_normals = eqx.error_if(
                active_normals,
                jnp.any(~jnp.isfinite(active_normals))
                | jnp.any(~jnp.isfinite(normal_norm))
                | jnp.any(normal_norm <= 0.0),
                "Active marker constraint normals must be finite and nonzero.",
            )
            unit_normals = active_normals / normal_norm[:, None]
            active_weights = markers.material_measure.weights[
                markers.active_indices
            ].astype(dtype)
            marker_space = ArraySpace(
                (markers.active_count,),
                dtype=dtype,
                pairing=DiagonalPairing(active_weights),
            )

            def gather_constraint(face_velocity: FaceVelocity) -> Array:
                sampled = self.transfer.gather(relation, face_velocity)
                return jnp.sum(sampled * unit_normals, axis=-1)

            def spread_constraint(multiplier: Array) -> FaceVelocity:
                return self.transfer.spread(relation, multiplier[:, None] * unit_normals)

            def multiplier_vector(multiplier: Array) -> Array:
                return multiplier[:, None] * unit_normals

            def multiplier_coordinates(force_density: Array) -> Array:
                return jnp.sum(force_density * unit_normals, axis=-1)

            target_constraint = jnp.sum(target_velocity * unit_normals, axis=-1)
            constraint_mode = "normal"
        else:
            unit_normals = jnp.zeros_like(target_velocity)
            marker_space = markers.active_velocity_space

            def gather_constraint(face_velocity: FaceVelocity) -> Array:
                return self.transfer.gather(relation, face_velocity)

            def spread_constraint(multiplier: Array) -> FaceVelocity:
                return self.transfer.spread(relation, multiplier)

            def multiplier_vector(multiplier: Array) -> Array:
                return multiplier

            def multiplier_coordinates(force_density: Array) -> Array:
                return force_density

            target_constraint = target_velocity
            constraint_mode = "full-vector"
        return (
            unit_normals,
            marker_space,
            gather_constraint,
            spread_constraint,
            multiplier_vector,
            multiplier_coordinates,
            target_constraint,
            constraint_mode,
        )

    def _certify_marker_mobility(
        self,
        stage_inverse: (
            MACStageInverseMomentum
            | MACOperatorStageInverseMomentum
            | MACVariableDensityStageInverseMomentum
        ),
        marker_space: ArraySpace,
        relation: MACMarkerRelation,
        gather_constraint: Callable[[FaceVelocity], Array],
        spread_constraint: Callable[[Array], FaceVelocity],
        /,
    ) -> tuple[bool, Array, Array, Array]:
        """Certify rank on the actual marker restriction, within the planned cap."""
        dtype = self.operators.pressure_space.dtype
        marker_rank_certified = marker_space.size <= self.maximum_rank_check_size
        if marker_rank_certified:

            def mobility_action(multiplier: Array) -> Array:
                return gather_constraint(
                    stage_inverse.apply_inverse(spread_constraint(multiplier))
                )

            marker_mobility = FunctionLinearOperator(
                mobility_action,
                source=marker_space,
                target=marker_space,
                transpose_action=mobility_action,
                properties=OperatorProperties(
                    self_adjoint=True,
                    evidence={"self_adjoint": "construction"},
                ),
                operator_id=f"mac-marker-mobility/{relation.relation_id}",
            )
            marker_rank_result = svd_linalg.svd(
                svd_linalg.SVDProblem(
                    marker_mobility,
                    problem_id=f"mac-marker-rank/{relation.relation_id}",
                ),
                policy=svd_linalg.SVDSolvePolicy(
                    count=marker_space.size,
                    rank=RankPolicy(require_full_rank=True),
                ),
            )
            marker_singular_values = marker_rank_result.singular_values
            marker_smallest = jnp.min(marker_singular_values)
            marker_condition = jnp.max(marker_singular_values) / jnp.maximum(
                marker_smallest,
                jnp.finfo(marker_singular_values.dtype).tiny,
            )
            marker_rank = svd_linalg.require_exact_svd_rank(marker_rank_result)
            marker_rank_valid = (
                marker_rank_result.successful
                & jnp.isfinite(marker_condition)
                & (marker_condition <= self.condition_limit)
            )
        else:
            marker_rank = jnp.asarray(-1, dtype=jnp.int32)
            marker_condition = jnp.asarray(jnp.nan, dtype=dtype)
            marker_rank_valid = jnp.asarray(not self.require_rank_certification)
        return marker_rank_certified, marker_rank, marker_condition, marker_rank_valid

    def project(
        self,
        velocity: FaceVelocity,
        inverse_momentum: MACStageInverseMomentum | ArrayLike,
        kinematics: LagrangianMarkerKinematics,
        /,
        *,
        pressure: ArrayLike | None = None,
        marker_force_density: ArrayLike | None = None,
        boundary_stage: MACBoundaryStageData | None = None,
        expected_routes: MACMarkerRouteState | None = None,
        allow_route_refresh: bool = False,
        marker_constraint_normals: ArrayLike | None = None,
    ) -> MACImmersedBoundaryProjectionResult:
        stage = self._stage(boundary_stage)
        boundary = self.boundaries.correction_descriptor(stage)
        values = self.operators.validate_velocity(velocity)
        dtype = self.operators.pressure_space.dtype
        stage_inverse = (
            inverse_momentum
            if isinstance(
                inverse_momentum,
                (
                    MACDiagonalStageInverseMomentum,
                    MACHelmholtzStageInverseMomentum,
                    MACOperatorStageInverseMomentum,
                    MACVariableDensityStageInverseMomentum,
                ),
            )
            else MACDiagonalStageInverseMomentum(
                self.operators,
                self.boundaries,
                stage,
                inverse_momentum,
            )
        )
        if stage_inverse.operators.prepared_id != self.operators.prepared_id:
            raise ValueError("Stage inverse momentum and projection operators differ.")
        valid_coefficient = jnp.asarray(True)
        marker_state = self.transfer.markers.validate_kinematics(kinematics)
        relation = self.transfer.relation(marker_state.position)
        route_state = self.transfer.route_state(relation)
        route_unchanged = (
            jnp.asarray(True)
            if expected_routes is None
            else self.transfer.routes_match(relation, expected_routes)
        )
        route_acceptable = route_unchanged | bool(allow_route_refresh)
        markers = self.transfer.markers
        target_velocity = markers.active_values(marker_state.velocity)
        normal_mode = marker_constraint_normals is not None
        (
            unit_normals,
            marker_space,
            gather_constraint,
            spread_constraint,
            multiplier_vector,
            multiplier_coordinates,
            target_constraint,
            constraint_mode,
        ) = self._bind_marker_constraint(
            relation, target_velocity, marker_constraint_normals
        )
        bounded = boundary.affine_velocity(values)
        bounded = self.operators.validate_velocity(bounded)
        marker_before_velocity = self.transfer.gather(relation, bounded)
        marker_before = gather_constraint(bounded)
        divergence_before = self.operators.divergence(bounded)
        incoming_pressure = (
            jnp.zeros(self.operators.discretization.cell_shape, dtype=dtype)
            if pressure is None
            else self.operators.validate_pressure(pressure)
        )
        if self.boundaries.closure_kind == "neumann":
            incoming_pressure = self.operators.gauge_project(incoming_pressure)
        initial_force_density = (
            markers.active_velocity_space.zeros()
            if marker_force_density is None
            else markers.active_velocity_space.validate(
                jnp.asarray(marker_force_density, dtype=dtype)
            )
        )
        initial_multiplier = multiplier_coordinates(initial_force_density)
        ell = jnp.asarray(self.constraint_length, dtype=dtype)
        zero_pressure = jnp.zeros_like(incoming_pressure)
        marker_rank_certified, marker_rank, marker_condition, marker_rank_valid = (
            self._certify_marker_mobility(
                stage_inverse,
                marker_space,
                relation,
                gather_constraint,
                spread_constraint,
            )
        )
        boundary_gradient = boundary.pressure_gradient(zero_pressure, homogeneous=False)
        boundary_divergence = self.operators.divergence(
            stage_inverse.apply_inverse(boundary_gradient)
        )
        pressure_rhs = ell * (-divergence_before + boundary_divergence)
        if self.boundaries.closure_kind == "neumann":
            pressure_rhs = self.operators.compatibility_project(pressure_rhs)
        marker_rhs = target_constraint - marker_before
        dual_space = BlockSpace(
            (self.operators.pressure_space, marker_space),
            names=("pressure", "marker"),
        )

        def correction_rhs(dual: tuple[Array, Array]) -> tuple[FaceVelocity, Array]:
            scaled_pressure, multiplier = dual
            scaled_pressure = self.operators.validate_pressure(scaled_pressure)
            if self.boundaries.closure_kind == "neumann":
                volumes = self.operators.discretization.cell_volumes.astype(dtype)
                mean = jnp.sum(volumes * scaled_pressure) / jnp.sum(volumes)
                projected_pressure = scaled_pressure - mean
            else:
                mean = jnp.asarray(0.0, dtype=dtype)
                projected_pressure = scaled_pressure
            physical_pressure = ell * projected_pressure
            gradient = boundary.pressure_gradient(
                physical_pressure,
                homogeneous=self.boundaries.closure_kind == "neumann",
            )
            spread = spread_constraint(multiplier)
            return (
                tuple(
                    derivative - force
                    for derivative, force in zip(gradient, spread, strict=True)
                ),
                mean,
            )

        def correction(dual: tuple[Array, Array]) -> tuple[FaceVelocity, Array]:
            rhs, mean = correction_rhs(dual)
            raw = stage_inverse.apply_inverse(rhs)
            return boundary.homogeneous(raw), mean

        def dual_action(dual: tuple[Array, Array]) -> tuple[Array, Array]:
            image, mean = correction(dual)
            pressure_image = -ell * self.operators.divergence(image)
            if self.boundaries.closure_kind == "neumann":
                pressure_image = pressure_image + mean
            marker_image = -gather_constraint(image)
            return pressure_image, marker_image

        zero_marker = marker_space.zeros()

        def pressure_diagonal_action(pressure_value: Array) -> Array:
            return dual_action((pressure_value, zero_marker))[0]

        def marker_diagonal_action(marker_value: Array) -> Array:
            return dual_action((zero_pressure, marker_value))[1]

        def pressure_from_marker(marker_value: Array) -> Array:
            return dual_action((zero_pressure, marker_value))[0]

        def marker_from_pressure(pressure_value: Array) -> Array:
            return dual_action((pressure_value, zero_marker))[1]

        pressure_diagonal = FunctionLinearOperator(
            pressure_diagonal_action,
            source=self.operators.pressure_space,
            target=self.operators.pressure_space,
            transpose_action=pressure_diagonal_action,
            properties=OperatorProperties(
                self_adjoint=True,
                evidence={"self_adjoint": "construction"},
            ),
            operator_id=f"mac-immersed-pressure-block/{relation.relation_id}",
        )
        marker_diagonal = FunctionLinearOperator(
            marker_diagonal_action,
            source=marker_space,
            target=marker_space,
            transpose_action=marker_diagonal_action,
            properties=OperatorProperties(
                self_adjoint=True,
                evidence={"self_adjoint": "construction"},
            ),
            operator_id=f"mac-immersed-marker-block/{relation.relation_id}",
        )
        pressure_marker = FunctionLinearOperator(
            pressure_from_marker,
            source=marker_space,
            target=self.operators.pressure_space,
            transpose_action=marker_from_pressure,
            operator_id=f"mac-immersed-pressure-marker/{relation.relation_id}",
        )
        marker_pressure = FunctionLinearOperator(
            marker_from_pressure,
            source=self.operators.pressure_space,
            target=marker_space,
            transpose_action=pressure_from_marker,
            operator_id=f"mac-immersed-marker-pressure/{relation.relation_id}",
        )
        operator = BlockLinearOperator(
            (
                (pressure_diagonal, pressure_marker),
                (marker_pressure, marker_diagonal),
            ),
            source=dual_space,
            target=dual_space,
            properties=OperatorProperties(
                self_adjoint=True,
                evidence={"self_adjoint": "construction"},
            ),
            operator_id=f"mac-immersed-dual/{self.plan_id}",
        )
        problem = LinearSystem(operator, problem_id=self.problem_id)
        initial_guess = (incoming_pressure / ell, initial_multiplier)
        linear = solve(
            problem,
            (pressure_rhs, marker_rhs),
            policy=self.linear_policy,
            initial_guess=initial_guess,
        )
        scaled_pressure_candidate, multiplier_candidate = linear.value
        multiplier_force_candidate = multiplier_vector(multiplier_candidate)
        velocity_correction, _ = correction(linear.value)
        stage_rhs, _ = correction_rhs(linear.value)
        inverse_momentum_diagnostics = stage_inverse.diagnostics(
            stage_rhs, velocity_correction
        )
        candidate_velocity = tuple(
            original - delta
            for original, delta in zip(bounded, velocity_correction, strict=True)
        )
        physical_increment = ell * scaled_pressure_candidate
        if self.boundaries.closure_kind == "neumann":
            physical_increment = self.operators.gauge_project(physical_increment)
            pressure_candidate = self.operators.gauge_project(
                incoming_pressure + physical_increment
            )
        else:
            pressure_candidate = physical_increment
        divergence_candidate = self.operators.divergence(candidate_velocity)
        self.transfer.gather(relation, candidate_velocity)
        constraint_after_candidate = gather_constraint(candidate_velocity)
        slip_constraint_candidate = constraint_after_candidate - target_constraint
        (
            slip_constraint_candidate[:, None] * unit_normals
            if normal_mode
            else slip_constraint_candidate
        )
        residual = operator(linear.value)
        kkt_residual = (
            residual[0] - pressure_rhs,
            residual[1] - marker_rhs,
        )
        kkt_residual_norm = jnp.sqrt(
            jnp.real(dual_space.inner(kkt_residual, kkt_residual))
        )
        volumes = self.operators.discretization.cell_volumes.astype(dtype)
        rhs_norm = jnp.sqrt(
            jnp.sum(volumes * pressure_rhs**2)
            + jnp.real(marker_space.inner(marker_rhs, marker_rhs))
        )
        divergence_norm = jnp.sqrt(jnp.sum(volumes * divergence_candidate**2))
        slip_norm = jnp.sqrt(
            jnp.real(
                marker_space.inner(slip_constraint_candidate, slip_constraint_candidate)
            )
        )
        gauge_defect = (
            jnp.abs(jnp.sum(volumes * pressure_candidate))
            if self.boundaries.closure_kind == "neumann"
            else jnp.asarray(0.0, dtype=dtype)
        )
        transfer_diagnostics = self.transfer.diagnostics(
            relation, candidate_velocity, multiplier_force_candidate
        )
        scale = jnp.maximum(rhs_norm, 1.0)
        tolerance = self.tolerance * scale
        divergence_tolerance = tolerance / ell
        finite = (
            stage.finite
            & jnp.all(
                jnp.stack(
                    tuple(jnp.all(jnp.isfinite(item)) for item in candidate_velocity)
                )
            )
            & inverse_momentum_diagnostics.finite
            & jnp.all(jnp.isfinite(pressure_candidate))
            & jnp.all(jnp.isfinite(multiplier_force_candidate))
            & jnp.isfinite(kkt_residual_norm)
            & jnp.isfinite(divergence_norm)
            & jnp.isfinite(slip_norm)
            & jnp.isfinite(gauge_defect)
        )
        converged = (
            valid_coefficient
            & stage.successful
            & relation.successful
            & transfer_diagnostics.successful
            & linear.successful
            & marker_rank_valid
            & route_acceptable
            & inverse_momentum_diagnostics.converged
            & finite
            & (kkt_residual_norm <= tolerance)
            & (divergence_norm <= divergence_tolerance)
            & (slip_norm <= tolerance)
            & (gauge_defect <= self.tolerance)
        )
        status = jnp.asarray(
            int(MACImmersedBoundaryProjectionStatus.SUCCESS), dtype=jnp.int32
        )
        checks = (
            (
                inverse_momentum_diagnostics.converged,
                MACImmersedBoundaryProjectionStatus.LINEAR_SOLVE_FAILED,
            ),
            (valid_coefficient, MACImmersedBoundaryProjectionStatus.INVALID_COEFFICIENT),
            (stage.successful, MACImmersedBoundaryProjectionStatus.BOUNDARY_FAILED),
            (
                relation.successful & transfer_diagnostics.successful,
                MACImmersedBoundaryProjectionStatus.TRANSFER_FAILED,
            ),
            (linear.successful, MACImmersedBoundaryProjectionStatus.LINEAR_SOLVE_FAILED),
            (finite, MACImmersedBoundaryProjectionStatus.NONFINITE),
            (
                gauge_defect <= self.tolerance,
                MACImmersedBoundaryProjectionStatus.PRESSURE_GAUGE_FAILED,
            ),
            (
                divergence_norm <= divergence_tolerance,
                MACImmersedBoundaryProjectionStatus.DIVERGENCE_FAILED,
            ),
            (
                slip_norm <= tolerance,
                MACImmersedBoundaryProjectionStatus.MARKER_SLIP_FAILED,
            ),
            (
                kkt_residual_norm <= tolerance,
                MACImmersedBoundaryProjectionStatus.KKT_RESIDUAL_FAILED,
            ),
            (
                marker_rank_valid,
                MACImmersedBoundaryProjectionStatus.MARKER_RANK_FAILED,
            ),
            (
                route_acceptable,
                MACImmersedBoundaryProjectionStatus.ROUTE_CHANGED,
            ),
        )
        for passed, flag in checks:
            status = status | jnp.where(passed, 0, int(flag)).astype(jnp.int32)
        accepted_velocity = tuple(
            jnp.where(converged, candidate, original)
            for candidate, original in zip(candidate_velocity, bounded, strict=True)
        )
        accepted_pressure = jnp.where(converged, pressure_candidate, incoming_pressure)
        accepted_increment = jnp.where(
            converged, physical_increment, jnp.zeros_like(physical_increment)
        )
        accepted_multiplier = jnp.where(
            converged, multiplier_force_candidate, initial_force_density
        )
        marker_after = self.transfer.gather(relation, accepted_velocity)
        accepted_constraint = gather_constraint(accepted_velocity)
        slip_constraint = accepted_constraint - target_constraint
        slip = slip_constraint[:, None] * unit_normals if normal_mode else slip_constraint
        divergence_after = self.operators.divergence(accepted_velocity)
        closure = MACPressureClosureReport(
            kind=self.boundaries.closure_kind,
            gauge="zero-mean" if self.boundaries.closure_kind == "neumann" else "none",
            compatibility="projected"
            if self.boundaries.closure_kind == "neumann"
            else "unprojected",
            integrated_mass_flux=jnp.sum(volumes * divergence_after),
            mass_defect=jnp.abs(jnp.sum(volumes * divergence_after)),
            gauge_defect=gauge_defect,
            finite=finite,
            successful=converged,
            closure_id=self.closure_id,
        )
        return MACImmersedBoundaryProjectionResult(
            velocity=accepted_velocity,
            candidate_velocity=candidate_velocity,
            pressure=accepted_pressure,
            pressure_increment=accepted_increment,
            marker_force_density=accepted_multiplier,
            candidate_marker_force_density=multiplier_force_candidate,
            relation=relation,
            route_state=route_state,
            route_unchanged=route_unchanged,
            constraint_normals=unit_normals,
            differentiation_certified=(
                converged
                & route_unchanged
                & jnp.asarray(marker_rank_certified)
                & inverse_momentum_diagnostics.converged
            ),
            inverse_momentum_diagnostics=inverse_momentum_diagnostics,
            stage_inverse_id=stage_inverse.stage_id,
            transfer_diagnostics=transfer_diagnostics,
            marker_velocity_before=marker_before_velocity,
            marker_velocity_after=marker_after,
            marker_slip=slip,
            divergence_before=divergence_before,
            divergence_after=divergence_after,
            kkt_residual=kkt_residual,
            kkt_residual_norm=kkt_residual_norm,
            gauge_defect=gauge_defect,
            closure=closure,
            linear=linear,
            marker_numerical_rank=marker_rank,
            marker_condition=marker_condition,
            marker_rank_certified=jnp.asarray(marker_rank_certified),
            status=status,
            finite=finite,
            converged=converged,
            pressure_block_preconditioner_id=(self.pressure_block_preconditioner.plan_id),
            constraint_mode=constraint_mode,
            projection_id=self.plan_id,
        )


__all__ = [
    "MACImmersedBoundaryProjectionPlan",
    "MACImmersedBoundaryProjectionResult",
    "MACImmersedBoundaryProjectionStatus",
    "MACImmersedBoundarySolveMethod",
]
