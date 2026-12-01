#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Temporal Gauss-Seidel (TGS) articulated contact step with frozen-mass substeps.

Provides :class:`TemporalGaussSeidelPolicy`, :class:`PreparedTGSArticulatedStep`,
:class:`TGSStepEvidence`, and :class:`TGSArticulatedStepResult`:

* Prepares the sparse articulated mass factor ``M̃_0 = M(q_0) + diag(d)`` and
  optional bilateral Schur elimination ``M_c⁻¹`` once at ``t_0``, plus one
  broad-phase / narrow-phase contact epoch with optional Speculative CCD sweep
  inflation ``contact_offset + |v_lin| dt + k |omega| dt R_bounds``.
* Advances ``substeps`` fixed micro-steps of duration ``step_dt = dt / substeps``
  using ``jax.lax.fori_loop`` (or :func:`~phydrax._numerics._checkpointed_scan.checkpointed_scan`
  when ``checkpoint_substeps=True`` for ``O(1)`` reverse-mode AD memory):
  injects substep external forces/gravity, tracks live evolving separation via
  nonlinearly rotated 1D body-local contact anchors ``x_s = p_s + R_s r_loc``
  with bounce lookahead for speculative/impacting restitution, gates compliant
  dampers off whenever ``sep + step_dt * v_n >= 0`` (zero phantom air-damping),
  solves coupled whitened PGS in ``O(row_nnz + bilateral_rows)`` respecting
  ``pass_order="articulation-contact-last"`` and optional Tonge active-slab
  mass splitting, and integrates substep poses/velocities.
* Executes ``velocity_iterations`` unbiased post-substep velocity sweeps
  (``min_pen = 0.0``) with spring/drive rows strictly frozen so high-stiffness
  springs and PD drives never double-integrate.
* Emits :class:`~phydrax.applications.contact._cone.ContactConeCertificate`
  residuals, energy ledger diagnostics, a device-traceable
  :class:`~phydrax._admissibility.ValidityReport`, and atomic rollback on failure.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.ein import contract

from ..._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    DOMAIN_REASON_SHIFT,
    evaluate_regime_watch,
    RegimeWatchSpec,
    ValidityReport,
)
from ..._fingerprint import canonical_fingerprint
from ..._numerics._checkpointed_scan import checkpointed_scan
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedContactTrajectory,
)
from ...discretization.contact._distance import (
    contact_tangent_basis,
    offset_surface_witnesses,
)
from ...discretization.contact._participant import ContactParticipantScene
from ...discretization.contact._search import (
    ContactCandidateEpoch,
    ContactCapacityWatermarks,
)
from ...discretization.contact._stencils import evaluate_contact_stencils
from ...discretization.contact._trajectory import ContactPathEnclosure
from ...discretization.particle._articulated_bilateral import (
    _select_loop_rows,
    BilateralSchurPolicy,
    prepare_bilateral_constraints,
    PreparedBilateralConstraints,
    recover_bilateral_impulses,
    whiten_bilateral_schur_rows,
)
from ...discretization.particle._articulated_multidof_laws import (
    MultiDOFDriveBoxRows,
    MultiDOFJointLimitRows,
    PreparedD6JointLimits,
    PreparedMultiDOFJointDamping,
    PreparedMultiDOFJointDrives,
    PreparedMultiDOFJointFriction,
    PreparedMultiDOFVelocityLimits,
)
from ...discretization.particle._articulated_sparse_mass import (
    ArticulatedSparseTopology,
    ConstrainedMassWhitenedRows,
    MassWhitenedRows,
    prepare_sparse_articulated_mass,
    PreparedSparseArticulatedMass,
    whiten_constraint_rows,
)
from ...discretization.particle._articulated_tendons import (
    PreparedFixedTendon,
    PreparedSpatialTendon,
    TendonConstraintRows,
)
from ...discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
)
from ...discretization.particle._reduced_dynamics import (
    _advance_reduced_step_state,
    reduced_energy,
    reduced_forward_dynamics,
    reduced_joint_reaction_wrenches,
    ReducedSemiImplicitVelocityEulerStepPolicy,
)
from ...discretization.particle._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyGyroscopicMode,
)
from ...discretization.particle._rigid_joint_coordinates import (
    LiftedJointCoordinateState,
    PreparedLiftedJointCoordinates,
)
from ...discretization.particle._rigid_joint_laws import (
    ElectromechanicalMotorLedger,
    PreparedElectromechanicalJointMotors,
    PreparedImplicitJointDrives,
    PreparedJointArmature,
    PreparedJointFriction,
    PreparedScalarJointDamping,
    PreparedScalarJointMotors,
)
from ...discretization.particle._rigid_joints import (
    MimicJointCouplingPlan,
    PreparedRigidJointGraph,
)
from ...discretization.particle._rigid_unilateral import (
    PreparedJointVelocityLimits,
    PreparedReducedJointStops,
)
from ...linalg import AbstractLinearOperator, FunctionLinearOperator
from ...typing import ConvertibleToArray, parse
from ._articulated_step import (
    _prepare_contact,
    _right_vertex_column,
    _scene_participant,
    _validate_joint_laws,
    ArticulatedActuationMode,
    ArticulatedContactSearchBackend,
    ArticulatedContactSearchPlan,
    ArticulatedContactSource,
    ArticulatedRouteGeometry,
)
from ._cone import (
    certify_contact_cone_impulse,
    contact_cone_space,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeBranch,
    ContactConeCertificate,
    ContactConeProgram,
)
from ._cone_pgs import (
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    PGSStageSchedule,
    TongeActiveSlabPolicy,
)
from ._manifold import (
    ContactFrameTransport,
    ContactManifoldPolicy,
    ContactManifoldState,
    record_contact_response,
    update_contact_manifold,
)
from ._pgs_mosaic import pgs_whitened_sweep
from ._velocity_step import (
    _build_coupled_layout,
    _compute_body_bound_radii,
    _compute_torsional_friction_coefficients,
    _concat_whitened_rows,
    _contact_body_jacobian_blocks,
    _extra_block_counts,
    _ExtraBlockCounts,
    _normalize_torsional_table,
    _pair_speculative_margins,
    _se3_observation,
    _speculative_body_inflation,
    _validate_multidof_and_tendon_laws,
    _validate_optional_velocity_laws,
    _velocity_certificate_policy,
    _whiten_dense_jacobian_rows,
    ArticulatedPassOrder,
)


_TGS_PENETRATION_WATCH = RegimeWatchSpec(
    "tgs-maximum-penetration",
    "Post-step maximum contact or joint-limit penetration depth.",
    "le",
    upper=1.0e-2,
    severity="warning",
    remediation="Increase TGS substeps or reduce step duration.",
)
_TGS_MOMENTUM_WATCH = RegimeWatchSpec(
    "tgs-momentum-residual",
    "Momentum equation residual energy in the frozen t_0 mass metric.",
    "le",
    upper=1.0e-3,
    severity="error",
    remediation="Inspect solver conditioning or bilateral constraint rank.",
)
_TGS_COMPLEMENTARITY_WATCH = RegimeWatchSpec(
    "tgs-complementarity-work",
    "Maximum unilateral complementarity work across active contacts and limits.",
    "le",
    upper=1.0e-2,
    severity="warning",
    remediation="Increase TGS substeps or velocity_iterations.",
)
_TGS_REASON_SOLVER = jnp.uint32(1 << DOMAIN_REASON_SHIFT)


class TGSArticulatedStepStatus(IntEnum):
    """Explicit outcome codes for one TGS articulated contact step."""

    SUCCESS = 0
    INVALID_INPUT = 1
    FREE_DYNAMICS_FAILED = 2
    MASS_RESPONSE_FAILED = 3
    BILATERAL_FAILED = 4
    SEARCH_INCOMPLETE = 5
    NARROW_PHASE_FAILED = 6
    SOLVER_FAILED = 7
    HISTORY_FAILED = 8
    NONFINITE_OUTPUT = 9


def _validate_tgs_scalar_params(
    *,
    substeps: int,
    velocity_iterations: int,
    substep_pgs_iterations: int,
    speculative_margin: float,
    speculative_angular_factor: float,
    restitution: float,
    restitution_velocity_threshold: float,
    contact_compliance: float,
    contact_damping: float,
    min_torsional_patch_radius: float,
    torsional_patch_radius: float,
    max_depenetration_velocity: float,
    distance_tolerance: float,
) -> tuple[
    int, int, int, float, float, float, float, float, float, float, float, float, float
]:
    for name, val, lo in (
        ("substeps", substeps, 1),
        ("velocity_iterations", velocity_iterations, 0),
        ("substep_pgs_iterations", substep_pgs_iterations, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} must be an integer >= {lo}.")
    parsed_floats: list[float] = []
    for name, raw, allow_inf, strictly_pos, upper in (
        ("speculative_margin", speculative_margin, False, False, math.inf),
        (
            "speculative_angular_factor",
            speculative_angular_factor,
            False,
            False,
            math.inf,
        ),
        ("restitution", restitution, False, False, 1.0),
        (
            "restitution_velocity_threshold",
            restitution_velocity_threshold,
            False,
            False,
            math.inf,
        ),
        ("contact_compliance", contact_compliance, False, False, math.inf),
        ("contact_damping", contact_damping, False, False, math.inf),
        (
            "min_torsional_patch_radius",
            min_torsional_patch_radius,
            False,
            False,
            math.inf,
        ),
        ("torsional_patch_radius", torsional_patch_radius, False, False, math.inf),
        (
            "max_depenetration_velocity",
            max_depenetration_velocity,
            True,
            False,
            math.inf,
        ),
        ("distance_tolerance", distance_tolerance, False, True, math.inf),
    ):
        if isinstance(raw, bool):
            raise TypeError(f"{name} must be a real float.")
        val_f = float(raw)
        if math.isnan(val_f) or (not allow_inf and not math.isfinite(val_f)):
            raise ValueError(f"{name} must be finite.")
        if strictly_pos and val_f <= 0.0:
            raise ValueError(f"{name} must be strictly positive.")
        if not strictly_pos and val_f < 0.0:
            raise ValueError(f"{name} must be nonnegative.")
        if val_f > upper:
            raise ValueError(f"{name} must be at most {upper}.")
        parsed_floats.append(val_f)
    return (
        int(substeps),
        int(velocity_iterations),
        int(substep_pgs_iterations),
        parsed_floats[0],
        parsed_floats[1],
        parsed_floats[2],
        parsed_floats[3],
        parsed_floats[4],
        parsed_floats[5],
        parsed_floats[6],
        parsed_floats[7],
        parsed_floats[8],
        parsed_floats[9],
    )


@final
class TemporalGaussSeidelPolicy(StrictModule, NonTrainableState):
    """Configuration policy for Temporal Gauss-Seidel (TGS) articulated stepping."""

    cone_solver: MatrixFreePGSContactSolverPlan
    manifold: ContactManifoldPolicy
    bilateral_policy: BilateralSchurPolicy | None
    smooth: ReducedSemiImplicitVelocityEulerStepPolicy
    active_slab_policy: TongeActiveSlabPolicy | None
    certificate_policy: ContactCertificatePolicy | None
    substeps: int = eqx.field(static=True)
    velocity_iterations: int = eqx.field(static=True)
    substep_pgs_iterations: int = eqx.field(static=True)
    per_substep_external_forces: bool = eqx.field(static=True)
    enable_bounce_lookahead: bool = eqx.field(static=True)
    enable_speculative_ccd: bool = eqx.field(static=True)
    speculative_margin: float = eqx.field(static=True)
    speculative_angular_factor: float = eqx.field(static=True)
    restitution: float = eqx.field(static=True)
    restitution_velocity_threshold: float = eqx.field(static=True)
    contact_compliance: float = eqx.field(static=True)
    contact_damping: float = eqx.field(static=True)
    enable_torsional_friction: bool = eqx.field(static=True)
    min_torsional_patch_radius: float = eqx.field(static=True)
    torsional_patch_radius: float = eqx.field(static=True)
    pass_order: ArticulatedPassOrder = eqx.field(static=True)
    gyroscopic_mode: RigidBodyGyroscopicMode = eqx.field(static=True)
    checkpoint_substeps: bool = eqx.field(static=True)
    max_depenetration_velocity: float = eqx.field(static=True)
    distance_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        substeps: int = 8,
        velocity_iterations: int = 2,
        substep_pgs_iterations: int = 1,
        per_substep_external_forces: bool = True,
        enable_bounce_lookahead: bool = True,
        enable_speculative_ccd: bool = True,
        speculative_margin: float = 0.0,
        speculative_angular_factor: float = 1.0,
        restitution: float = 0.0,
        restitution_velocity_threshold: float = 0.5,
        contact_compliance: float = 0.0,
        contact_damping: float = 0.0,
        enable_torsional_friction: bool = False,
        min_torsional_patch_radius: float = 0.0,
        torsional_patch_radius: float = 0.0,
        pass_order: ArticulatedPassOrder = "contacts-first",
        active_slab_policy: TongeActiveSlabPolicy | None = None,
        gyroscopic_mode: RigidBodyGyroscopicMode = "cayley",
        checkpoint_substeps: bool = False,
        certificate_policy: ContactCertificatePolicy | None = None,
        cone_solver: MatrixFreePGSContactSolverPlan | None = None,
        manifold: ContactManifoldPolicy | None = None,
        bilateral_policy: BilateralSchurPolicy | None = None,
        smooth: ReducedSemiImplicitVelocityEulerStepPolicy | None = None,
        max_depenetration_velocity: float = math.inf,
        distance_tolerance: float = 1.0e-9,
        policy_id: str | None = None,
    ) -> None:
        for name, flag in (
            ("per_substep_external_forces", per_substep_external_forces),
            ("enable_bounce_lookahead", enable_bounce_lookahead),
            ("enable_speculative_ccd", enable_speculative_ccd),
            ("enable_torsional_friction", enable_torsional_friction),
            ("checkpoint_substeps", checkpoint_substeps),
        ):
            if not isinstance(flag, bool):
                raise TypeError(f"{name} must be a bool.")
        order_ = parse(pass_order, ArticulatedPassOrder, "pass_order")
        gyro_ = parse(gyroscopic_mode, RigidBodyGyroscopicMode, "gyroscopic_mode")
        if active_slab_policy is not None and not isinstance(
            active_slab_policy, TongeActiveSlabPolicy
        ):
            raise TypeError("active_slab_policy must be TongeActiveSlabPolicy or None.")
        if certificate_policy is not None and not isinstance(
            certificate_policy, ContactCertificatePolicy
        ):
            raise TypeError(
                "certificate_policy must be ContactCertificatePolicy or None."
            )
        if bilateral_policy is not None and not isinstance(
            bilateral_policy, BilateralSchurPolicy
        ):
            raise TypeError("bilateral_policy must be BilateralSchurPolicy or None.")
        solver = (
            MatrixFreePGSContactSolverPlan(
                maximum_iterations=max(1, substep_pgs_iterations),
                tolerance=1.0e-8,
                relaxation=1.0,
                local_solver="split-2d-disk",
                sweep_order="gauss-seidel",
                regularization=1.0e-12,
                active_slab_policy=active_slab_policy,
            )
            if cone_solver is None
            else cone_solver
        )
        if not isinstance(solver, MatrixFreePGSContactSolverPlan):
            raise TypeError("cone_solver must be MatrixFreePGSContactSolverPlan.")
        manifold_ = (
            ContactManifoldPolicy(frame_transport=ContactFrameTransport.SE3_ANCHORED)
            if manifold is None
            else manifold
        )
        if not isinstance(manifold_, ContactManifoldPolicy):
            raise TypeError("manifold must be ContactManifoldPolicy.")
        smooth_ = (
            ReducedSemiImplicitVelocityEulerStepPolicy(gyroscopic_mode=gyro_)
            if smooth is None
            else smooth
        )
        if not isinstance(smooth_, ReducedSemiImplicitVelocityEulerStepPolicy):
            raise TypeError("smooth must be ReducedSemiImplicitVelocityEulerStepPolicy.")
        (
            sub_n,
            vel_it,
            sub_pgs,
            spec_m,
            ang_f,
            rest,
            rest_th,
            c_comp,
            c_damp,
            min_rt,
            r_pat,
            max_depen,
            dist_tol,
        ) = _validate_tgs_scalar_params(
            substeps=substeps,
            velocity_iterations=velocity_iterations,
            substep_pgs_iterations=substep_pgs_iterations,
            speculative_margin=speculative_margin,
            speculative_angular_factor=speculative_angular_factor,
            restitution=restitution,
            restitution_velocity_threshold=restitution_velocity_threshold,
            contact_compliance=contact_compliance,
            contact_damping=contact_damping,
            min_torsional_patch_radius=min_torsional_patch_radius,
            torsional_patch_radius=torsional_patch_radius,
            max_depenetration_velocity=max_depenetration_velocity,
            distance_tolerance=distance_tolerance,
        )
        payload = {
            "kind": "temporal-gauss-seidel-policy",
            "cone_solver": solver.plan_id,
            "manifold": {
                "retention_steps": manifold_.retention_steps,
                "frame_transport": int(manifold_.frame_transport),
                "anchor_stiffness": (
                    None
                    if manifold_.anchor_stiffness is None
                    else float(manifold_.anchor_stiffness).hex()
                ),
            },
            "bilateral_policy": (
                None if bilateral_policy is None else bilateral_policy.policy_id
            ),
            "smooth": smooth_.plan_id,
            "active_slab_policy": (
                None if active_slab_policy is None else active_slab_policy.policy_id
            ),
            "certificate_policy": (
                None if certificate_policy is None else certificate_policy.policy_id
            ),
            "substeps": sub_n,
            "velocity_iterations": vel_it,
            "substep_pgs_iterations": sub_pgs,
            "per_substep_external_forces": per_substep_external_forces,
            "enable_bounce_lookahead": enable_bounce_lookahead,
            "enable_speculative_ccd": enable_speculative_ccd,
            "speculative_margin": float(spec_m).hex(),
            "speculative_angular_factor": float(ang_f).hex(),
            "restitution": float(rest).hex(),
            "restitution_velocity_threshold": float(rest_th).hex(),
            "contact_compliance": float(c_comp).hex(),
            "contact_damping": float(c_damp).hex(),
            "enable_torsional_friction": enable_torsional_friction,
            "min_torsional_patch_radius": float(min_rt).hex(),
            "torsional_patch_radius": float(r_pat).hex(),
            "pass_order": order_,
            "gyroscopic_mode": gyro_,
            "checkpoint_substeps": checkpoint_substeps,
            "max_depenetration_velocity": (
                "inf" if math.isinf(max_depen) else float(max_depen).hex()
            ),
            "distance_tolerance": float(dist_tol).hex(),
        }
        identifier = (
            canonical_fingerprint(payload) if policy_id is None else str(policy_id)
        )
        if not identifier:
            raise ValueError("policy_id must be nonempty.")
        self.cone_solver = solver
        self.manifold = manifold_
        self.bilateral_policy = bilateral_policy
        self.smooth = smooth_
        self.active_slab_policy = active_slab_policy
        self.certificate_policy = certificate_policy
        self.substeps = sub_n
        self.velocity_iterations = vel_it
        self.substep_pgs_iterations = sub_pgs
        self.per_substep_external_forces = per_substep_external_forces
        self.enable_bounce_lookahead = enable_bounce_lookahead
        self.enable_speculative_ccd = enable_speculative_ccd
        self.speculative_margin = spec_m
        self.speculative_angular_factor = ang_f
        self.restitution = rest
        self.restitution_velocity_threshold = rest_th
        self.contact_compliance = c_comp
        self.contact_damping = c_damp
        self.enable_torsional_friction = enable_torsional_friction
        self.min_torsional_patch_radius = min_rt
        self.torsional_patch_radius = r_pat
        self.pass_order = order_
        self.gyroscopic_mode = gyro_
        self.checkpoint_substeps = checkpoint_substeps
        self.max_depenetration_velocity = max_depen
        self.distance_tolerance = dist_tol
        self.policy_id = identifier


@final
class TGSStepEvidence(StrictModule):
    """Diagnostics, certificate residuals, and admissibility report for one TGS step."""

    maximum_penetration: Array
    maximum_complementarity_work: Array
    positive_contact_work: Array
    momentum_residual_energy: Array
    energy_defect: Array
    bilateral_constraint_residual: Array
    bilateral_work: Array
    active_contact_count: Array
    active_stop_count: Array
    substeps_executed: Array
    velocity_iterations_executed: Array
    certificate: ContactConeCertificate | None
    validity: ValidityReport
    peak_watermarks: ContactCapacityWatermarks | None
    finite: Array
    successful: Array
    status: Array


@final
class TGSArticulatedStepResult(StrictModule):
    """Atomic result of one Temporal Gauss-Seidel articulated contact step."""

    source: ArticulatedContactSource
    candidate: ArticulatedContactSource
    accepted: ArticulatedContactSource
    requested_duration: Array
    evidence: TGSStepEvidence
    contact_impulses: Array
    stop_impulses: Array
    bilateral_impulses: Array
    successful: Array
    status: Array
    motor_currents: Array | None = None
    motor_ledger: ElectromechanicalMotorLedger | None = None


class _MotorLedgerAccum(NamedTuple):
    """Per-substep accumulator for dynamic electromechanical energy closure."""

    initial_magnetic_energy_j: Array
    candidate_magnetic_energy_j: Array
    electrical_input_energy_j: Array
    resistive_loss_j: Array
    numerical_dissipation_j: Array
    back_emf_conversion_energy_j: Array
    mechanical_work_j: Array
    finite: Array
    successful: Array


def _init_motor_ledger_accum(dtype: np.dtype, /) -> _MotorLedgerAccum:
    zero = jnp.asarray(0.0, dtype=dtype)
    true = jnp.asarray(True)
    return _MotorLedgerAccum(zero, zero, zero, zero, zero, zero, zero, true, true)


def _update_motor_ledger_accum(
    accum: _MotorLedgerAccum,
    step_ledger: ElectromechanicalMotorLedger,
    substep_index: Array,
    /,
) -> _MotorLedgerAccum:
    is_first = substep_index == 0
    return _MotorLedgerAccum(
        initial_magnetic_energy_j=jnp.where(
            is_first,
            step_ledger.initial_magnetic_energy_j,
            accum.initial_magnetic_energy_j,
        ),
        candidate_magnetic_energy_j=step_ledger.candidate_magnetic_energy_j,
        electrical_input_energy_j=(
            accum.electrical_input_energy_j + step_ledger.electrical_input_energy_j
        ),
        resistive_loss_j=accum.resistive_loss_j + step_ledger.resistive_loss_j,
        numerical_dissipation_j=(
            accum.numerical_dissipation_j + step_ledger.numerical_dissipation_j
        ),
        back_emf_conversion_energy_j=(
            accum.back_emf_conversion_energy_j + step_ledger.back_emf_conversion_energy_j
        ),
        mechanical_work_j=accum.mechanical_work_j + step_ledger.mechanical_work_j,
        finite=accum.finite & step_ledger.finite,
        successful=accum.successful & step_ledger.successful,
    )


def _finalize_motor_ledger(
    accum: _MotorLedgerAccum,
    safe_dt: Array,
    substeps: int,
    /,
) -> ElectromechanicalMotorLedger:
    dtype = accum.initial_magnetic_energy_j.dtype
    dt = safe_dt.astype(dtype)
    closure = (
        accum.candidate_magnetic_energy_j
        - accum.initial_magnetic_energy_j
        - accum.electrical_input_energy_j
        + accum.resistive_loss_j
        + accum.numerical_dissipation_j
        + accum.back_emf_conversion_energy_j
    )
    scale = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype),
        jnp.maximum(
            jnp.maximum(
                jnp.abs(accum.initial_magnetic_energy_j),
                jnp.abs(accum.candidate_magnetic_energy_j),
            ),
            jnp.maximum(
                jnp.abs(accum.electrical_input_energy_j),
                jnp.abs(accum.back_emf_conversion_energy_j),
            ),
        ),
    )
    tol = (
        jnp.asarray(1024.0 * float(substeps), dtype=dtype) * jnp.finfo(dtype).eps * scale
    )
    elec_power = accum.electrical_input_energy_j / dt
    res_power = accum.resistive_loss_j / dt
    bemf_power = accum.back_emf_conversion_energy_j / dt
    mech_power = accum.mechanical_work_j / dt
    finite = (
        accum.finite
        & jnp.isfinite(closure)
        & jnp.isfinite(elec_power)
        & jnp.isfinite(res_power)
        & jnp.isfinite(bemf_power)
        & jnp.isfinite(mech_power)
    )
    successful = accum.successful & finite & (jnp.abs(closure) <= tol)
    return ElectromechanicalMotorLedger(
        accum.initial_magnetic_energy_j,
        accum.candidate_magnetic_energy_j,
        accum.electrical_input_energy_j,
        accum.resistive_loss_j,
        accum.numerical_dissipation_j,
        accum.back_emf_conversion_energy_j,
        accum.mechanical_work_j,
        elec_power,
        res_power,
        bemf_power,
        mech_power,
        closure,
        finite,
        successful,
    )


class _TGSContactAnchors(NamedTuple):
    """Body-local contact anchors at ``t_0`` for nonlinear substep separation updates."""

    left_local: Array
    right_local: Array
    left_world_0: Array
    right_world_0: Array
    normal_0: Array
    sep_0: Array
    active_0: Array
    mu_s: Array
    mu_d: Array
    mu_tors_tbl: Array
    avail: Array


class _TGSPreparedBlocks(NamedTuple):
    """Frozen ``t_0`` whitened blocks and static/dynamic metadata for TGS sweeps."""

    whitened: MassWhitenedRows
    constrained: ConstrainedMassWhitenedRows | None
    anchors: _TGSContactAnchors | None
    d6_limits_0: MultiDOFJointLimitRows | None
    md_drive_0: MultiDOFDriveBoxRows | None
    md_vel_0: MultiDOFJointLimitRows | None
    ft_rows_0: TendonConstraintRows | None
    st_rows_0: TendonConstraintRows | None
    is_spring_mask: Array
    is_baked_mask: Array
    is_vel_limit_mask: Array
    block_keys: Array
    block_avail: Array
    mu_s: Array
    mu_d: Array
    wrenches_0: Array | None
    evals_ok: Array


class _TGSSubstepCarry(NamedTuple):
    """State threaded through the fixed ``substeps`` TGS loop."""

    q_lifted: Array
    v: Array
    v_free_unconstrained: Array
    tau_accum_prev: Array
    dq_accum: Array
    p_accum: Array
    p_baked_total: Array
    bounced: Array
    pending_closing: Array
    motor_current: Array | None
    motor_ledger: _MotorLedgerAccum | None
    last_d6_limits: MultiDOFJointLimitRows | None
    last_md_vel: MultiDOFJointLimitRows | None
    last_v_sub_free: Array
    last_bounced_now: Array
    last_v_target: Array
    last_sep: Array
    last_active: Array
    last_comp: Array
    last_mu_tors: Array
    last_lo: Array
    last_hi: Array
    last_bias: Array
    tau_total_ext: Array
    solver_ok: Array


class _TGSStepInputs(NamedTuple):
    v0: Array
    act: Array
    grav: Array
    dt: Array
    safe_dt: Array
    step_dt: Array
    q0_lifted: Array
    drive_q_tgt: Array | None
    drive_v_tgt: Array | None
    md_drive_q_tgt: Array | None
    md_drive_v_tgt: Array | None
    motor_voltage: Array | None
    motor_current: Array | None
    geom_rev: Array
    mat_rev: Array
    input_ok: Array


def _first_tgs_failure(
    stages: tuple[tuple[Array, TGSArticulatedStepStatus], ...], /
) -> Array:
    status = jnp.asarray(int(TGSArticulatedStepStatus.SUCCESS), dtype=jnp.int32)
    for passed, failure in stages:
        status = jnp.where(
            (status == int(TGSArticulatedStepStatus.SUCCESS)) & ~passed,
            jnp.asarray(int(failure), dtype=jnp.int32),
            status,
        )
    return status


def _contact_local_anchors(
    articulation: PreparedReducedArticulation,
    rows: ArticulatedRouteGeometry,
    q0_lifted: Array,
    contact_active: Array,
    mu_s: Array,
    mu_d: Array,
    mu_tors_tbl: Array,
    avail: Array,
    /,
) -> _TGSContactAnchors:
    """Record body-local witness anchors at ``t_0`` for nonlinear substep rotation."""

    pos0, orient0 = articulation._poses(q0_lifted)
    rot0 = quaternion_rotation_matrix(orient0)
    cap = pos0.shape[0]
    dtype = pos0.dtype

    def to_local(body_ids: Array, world_pts: Array) -> Array:
        has_b = (body_ids >= 0) & (body_ids < cap)
        safe_b = jnp.clip(body_ids, 0, max(cap - 1, 0))
        rel = world_pts - pos0[safe_b]
        loc = contract("cji,cj->ci", rot0[safe_b], rel)
        return jnp.where(has_b[:, None], loc, world_pts)

    return _TGSContactAnchors(
        left_local=to_local(rows.left_body, rows.left_point),
        right_local=to_local(rows.right_body, rows.right_point),
        left_world_0=rows.left_point.astype(dtype),
        right_world_0=rows.right_point.astype(dtype),
        normal_0=rows.normal.astype(dtype),
        sep_0=rows.gap.astype(dtype),
        active_0=contact_active,
        mu_s=mu_s.astype(dtype),
        mu_d=mu_d.astype(dtype),
        mu_tors_tbl=mu_tors_tbl.astype(dtype),
        avail=avail,
    )


def _evolved_anchor_separation(
    articulation: PreparedReducedArticulation,
    rows: ArticulatedRouteGeometry,
    anchors: _TGSContactAnchors,
    q_s: Array,
    /,
) -> Array:
    """Compute nonlinearly rotated 1D contact separation ``sep_0 + n_0 · delta_x``."""

    pos_s, orient_s = articulation._poses(q_s)
    rot_s = quaternion_rotation_matrix(orient_s)
    cap = pos_s.shape[0]

    def to_world(body_ids: Array, local_pts: Array, world0: Array) -> Array:
        has_b = (body_ids >= 0) & (body_ids < cap)
        safe_b = jnp.clip(body_ids, 0, max(cap - 1, 0))
        w = pos_s[safe_b] + contract("cij,cj->ci", rot_s[safe_b], local_pts)
        return jnp.where(has_b[:, None], w, world0)

    x_l = to_world(rows.left_body, anchors.left_local, anchors.left_world_0)
    x_r = to_world(rows.right_body, anchors.right_local, anchors.right_world_0)
    delta_x = (x_l - anchors.left_world_0) - (x_r - anchors.right_world_0)
    return anchors.sep_0 + jnp.sum(anchors.normal_0 * delta_x, axis=-1)


def _spring_block_mask(
    contact_cap: int, stop_cap: int, extras: _ExtraBlockCounts, /
) -> Array:
    """Boolean mask identifying spring/drive rows frozen during velocity iterations."""

    flags: list[bool] = [False] * (contact_cap + stop_cap)
    for count_i, is_spring in (
        (extras.drive_box, True),
        (extras.friction_box, False),
        (extras.velocity_limit, False),
        (extras.multidof_limit, False),
        (extras.multidof_drive_box, True),
        (extras.multidof_friction_box, False),
        (extras.multidof_velocity_limit, False),
        (extras.fixed_tendon_spring, True),
        (extras.fixed_tendon_limit, False),
        (extras.spatial_tendon_spring, True),
        (extras.spatial_tendon_limit, False),
    ):
        flags.extend([is_spring] * count_i)
    return jnp.asarray(flags, dtype=jnp.bool_)


def _baked_block_mask(
    contact_cap: int, stop_cap: int, extras: _ExtraBlockCounts, /
) -> Array:
    """Boolean mask of per-substep laws whose substep impulse is baked into ``v_free``."""

    flags: list[bool] = [False] * (contact_cap + stop_cap)
    for count_i, is_baked in (
        (extras.drive_box, True),
        (extras.friction_box, True),
        (extras.velocity_limit, False),
        (extras.multidof_limit, False),
        (extras.multidof_drive_box, True),
        (extras.multidof_friction_box, True),
        (extras.multidof_velocity_limit, False),
        (extras.fixed_tendon_spring, True),
        (extras.fixed_tendon_limit, True),
        (extras.spatial_tendon_spring, True),
        (extras.spatial_tendon_limit, True),
    ):
        flags.extend([is_baked] * count_i)
    return jnp.asarray(flags, dtype=jnp.bool_)


def _vel_limit_block_mask(
    contact_cap: int, stop_cap: int, extras: _ExtraBlockCounts, /
) -> Array:
    """Boolean mask identifying velocity-limit rows whose bias is a velocity bound."""

    flags: list[bool] = [False] * (contact_cap + stop_cap)
    for count_i, is_vel in (
        (extras.drive_box, False),
        (extras.friction_box, False),
        (extras.velocity_limit, True),
        (extras.multidof_limit, False),
        (extras.multidof_drive_box, False),
        (extras.multidof_friction_box, False),
        (extras.multidof_velocity_limit, True),
        (extras.fixed_tendon_spring, False),
        (extras.fixed_tendon_limit, False),
        (extras.spatial_tendon_spring, False),
        (extras.spatial_tendon_limit, False),
    ):
        flags.extend([is_vel] * count_i)
    return jnp.asarray(flags, dtype=jnp.bool_)


def _splice_whitened_slice(
    base: MassWhitenedRows,
    part: MassWhitenedRows,
    start: int,
    target_width: int,
    dtype: np.dtype,
    /,
) -> MassWhitenedRows:
    """Splice a freshly whitened scalar-block slice into ``base`` at ``[start:stop]``."""

    count = part.contact_count
    stop = start + count
    max_nnz = base.max_row_nnz
    zv = part.z_values.astype(dtype)
    zd = part.z_dofs.astype(jnp.int32)
    zm = part.z_mask.astype(jnp.bool_)
    db = part.diagonal_blocks.astype(dtype)
    if part.width < target_width:
        zv = jnp.pad(zv, ((0, 0), (0, target_width - part.width), (0, 0)))
        db = jnp.pad(
            db,
            ((0, 0), (0, target_width - part.width), (0, target_width - part.width)),
        )
    if part.max_row_nnz < max_nnz:
        pad_k = max_nnz - part.max_row_nnz
        zv = jnp.pad(zv, ((0, 0), (0, 0), (0, pad_k)))
        zd = jnp.pad(zd, ((0, 0), (0, pad_k)), constant_values=-1)
        zm = jnp.pad(zm, ((0, 0), (0, pad_k)), constant_values=False)
    return MassWhitenedRows(
        z_values=base.z_values.at[start:stop].set(zv),
        z_dofs=base.z_dofs.at[start:stop].set(zd),
        z_mask=base.z_mask.at[start:stop].set(zm),
        diagonal_blocks=base.diagonal_blocks.at[start:stop].set(db),
        valid=base.valid.at[start:stop].set(part.valid.astype(jnp.bool_)),
        dof_count=base.dof_count,
        finite=base.finite & part.finite,
    )


def _tgs_step_fingerprint(
    articulation: PreparedReducedArticulation,
    coordinates: PreparedLiftedJointCoordinates,
    geometry: ArticulatedCollisionGeometry | None,
    search: ArticulatedContactSearchPlan | None,
    stops: PreparedReducedJointStops | None,
    motors: PreparedScalarJointMotors | None,
    damping: PreparedScalarJointDamping | None,
    armature: PreparedJointArmature | None,
    drives: PreparedImplicitJointDrives | None,
    joint_friction: PreparedJointFriction | None,
    velocity_limits: PreparedJointVelocityLimits | None,
    multidof_limits: PreparedD6JointLimits | None,
    multidof_drives: PreparedMultiDOFJointDrives | None,
    multidof_damping: PreparedMultiDOFJointDamping | None,
    multidof_friction: PreparedMultiDOFJointFriction | None,
    multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None,
    fixed_tendons: PreparedFixedTendon | None,
    spatial_tendons: PreparedSpatialTendon | None,
    electromechanical_motors: PreparedElectromechanicalJointMotors | None,
    loop_graph: PreparedRigidJointGraph | None,
    mimics: MimicJointCouplingPlan | None,
    policy: TemporalGaussSeidelPolicy,
    mode: ArticulatedActuationMode,
    history: int,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "prepared-tgs-articulated-step",
            "articulation": articulation.prepared_id,
            "coordinates": coordinates.prepared_id,
            "geometry": None if geometry is None else geometry.geometry_id,
            "search": None if search is None else search.plan_id,
            "stops": None if stops is None else stops.prepared_id,
            "motors": None if motors is None else motors.prepared_id,
            "damping": None if damping is None else damping.prepared_id,
            "armature": None if armature is None else armature.prepared_id,
            "drives": None if drives is None else drives.prepared_id,
            "joint_friction": (
                None if joint_friction is None else joint_friction.prepared_id
            ),
            "velocity_limits": (
                None if velocity_limits is None else velocity_limits.prepared_id
            ),
            "multidof_limits": (
                None if multidof_limits is None else multidof_limits.prepared_id
            ),
            "multidof_drives": (
                None if multidof_drives is None else multidof_drives.prepared_id
            ),
            "multidof_damping": (
                None if multidof_damping is None else multidof_damping.prepared_id
            ),
            "multidof_friction": (
                None if multidof_friction is None else multidof_friction.prepared_id
            ),
            "multidof_velocity_limits": (
                None
                if multidof_velocity_limits is None
                else multidof_velocity_limits.prepared_id
            ),
            "fixed_tendons": (
                None if fixed_tendons is None else fixed_tendons.prepared_id
            ),
            "spatial_tendons": (
                None if spatial_tendons is None else spatial_tendons.prepared_id
            ),
            "electromechanical_motors": (
                None
                if electromechanical_motors is None
                else electromechanical_motors.prepared_id
            ),
            "loop_graph": None if loop_graph is None else loop_graph.prepared_id,
            "mimics": None if mimics is None else mimics.plan_id,
            "policy": policy.policy_id,
            "actuation_mode": int(mode),
            "history_capacity": history,
        }
    )


@final
class PreparedTGSArticulatedStep(StrictModule, NonTrainableState):
    """Prepared Temporal Gauss-Seidel articulated contact step."""

    _articulation: PreparedReducedArticulation | None
    coordinates: PreparedLiftedJointCoordinates
    scene: ContactParticipantScene | None
    search: ArticulatedContactSearchPlan | None
    stops: PreparedReducedJointStops | None
    motors: PreparedScalarJointMotors | None
    damping: PreparedScalarJointDamping | None
    armature: PreparedJointArmature | None
    drives: PreparedImplicitJointDrives | None
    joint_friction: PreparedJointFriction | None
    velocity_limits: PreparedJointVelocityLimits | None
    multidof_limits: PreparedD6JointLimits | None
    multidof_drives: PreparedMultiDOFJointDrives | None
    multidof_damping: PreparedMultiDOFJointDamping | None
    multidof_friction: PreparedMultiDOFJointFriction | None
    multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None
    fixed_tendons: PreparedFixedTendon | None
    spatial_tendons: PreparedSpatialTendon | None
    electromechanical_motors: PreparedElectromechanicalJointMotors | None
    loop_graph: PreparedRigidJointGraph | None
    mimics: MimicJointCouplingPlan | None
    sparse_topology: ArticulatedSparseTopology
    policy: TemporalGaussSeidelPolicy
    layout: ContactBlockLayout | None
    feature_material_rank: Array
    static_friction_table: Array
    dynamic_friction_table: Array
    torsional_friction_table: Array
    material_available: Array
    body_bound_radii: Array
    actuation_mode: ArticulatedActuationMode = eqx.field(static=True)
    contact_capacity: int = eqx.field(static=True)
    stop_capacity: int = eqx.field(static=True)
    extra_counts: _ExtraBlockCounts = eqx.field(static=True)
    block_width: int = eqx.field(static=True)
    history_capacity: int = eqx.field(static=True)
    _has_distinct_static_friction: bool = eqx.field(static=True)
    loop_row_indices: tuple[int, ...] | None = eqx.field(static=True)
    catalogue_id: str = eqx.field(static=True)
    step_id: str = eqx.field(static=True)

    def __init__(
        self,
        articulation: PreparedReducedArticulation,
        coordinates: PreparedLiftedJointCoordinates,
        policy: TemporalGaussSeidelPolicy,
        /,
        *,
        actuation_mode: ArticulatedActuationMode = ArticulatedActuationMode.AUTONOMOUS,
        geometry: ArticulatedCollisionGeometry | None = None,
        material_pairs: ConvertibleToArray | None = None,
        static_friction: ConvertibleToArray | None = None,
        dynamic_friction: ConvertibleToArray | None = None,
        torsional_friction: ConvertibleToArray | None = None,
        stops: PreparedReducedJointStops | None = None,
        motors: PreparedScalarJointMotors | None = None,
        damping: PreparedScalarJointDamping | None = None,
        armature: PreparedJointArmature | None = None,
        drives: PreparedImplicitJointDrives | None = None,
        joint_friction: PreparedJointFriction | None = None,
        velocity_limits: PreparedJointVelocityLimits | None = None,
        multidof_limits: PreparedD6JointLimits | None = None,
        multidof_drives: PreparedMultiDOFJointDrives | None = None,
        multidof_damping: PreparedMultiDOFJointDamping | None = None,
        multidof_friction: PreparedMultiDOFJointFriction | None = None,
        multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None = None,
        fixed_tendons: PreparedFixedTendon | None = None,
        spatial_tendons: PreparedSpatialTendon | None = None,
        electromechanical_motors: PreparedElectromechanicalJointMotors | None = None,
        loop_graph: PreparedRigidJointGraph | None = None,
        mimics: MimicJointCouplingPlan | None = None,
        search_backend: ArticulatedContactSearchBackend = "exhaustive",
        route_capacities: tuple[int, int, int, int, int, int] | None = None,
        activation_distance: float | None = None,
        envelope_radius: float = 0.0,
        maximum_traversal_visits: int | None = None,
        history_capacity: int | None = None,
    ) -> None:
        if not isinstance(articulation, PreparedReducedArticulation):
            raise TypeError("articulation must be PreparedReducedArticulation.")
        if not isinstance(coordinates, PreparedLiftedJointCoordinates):
            raise TypeError("coordinates must be PreparedLiftedJointCoordinates.")
        if coordinates.articulation_id != articulation.prepared_id:
            raise ValueError("Lifted coordinates belong to another articulation.")
        if not isinstance(policy, TemporalGaussSeidelPolicy):
            raise TypeError("policy must be TemporalGaussSeidelPolicy.")
        _validate_optional_velocity_laws(
            articulation,
            armature,
            drives,
            joint_friction,
            velocity_limits,
            loop_graph,
            mimics,
        )
        _validate_multidof_and_tendon_laws(
            articulation,
            multidof_limits,
            multidof_drives,
            multidof_damping,
            multidof_friction,
            multidof_velocity_limits,
            fixed_tendons,
            spatial_tendons,
            electromechanical_motors,
        )
        mode = ArticulatedActuationMode(actuation_mode)
        backend = parse(search_backend, ArticulatedContactSearchBackend, "search_backend")
        _validate_joint_laws(articulation, mode, motors, stops)
        dtype = np.dtype(articulation.reference_position.dtype)
        contact = _prepare_contact(
            articulation,
            geometry,
            material_pairs=material_pairs,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            backend=backend,
            route_capacities=route_capacities,
            activation_distance=activation_distance,
            envelope_radius=envelope_radius,
            maximum_traversal_visits=maximum_traversal_visits,
            dtype=dtype,
        )
        c_cap = contact.contact_capacity
        s_cap = 0 if stops is None else stops.capacity
        extras = _extra_block_counts(
            drives,
            joint_friction,
            velocity_limits,
            multidof_limits,
            multidof_drives,
            multidof_friction,
            multidof_velocity_limits,
            fixed_tendons,
            spatial_tendons,
        )
        use_tors = policy.enable_torsional_friction and c_cap > 0
        layout = _build_coupled_layout(
            c_cap,
            s_cap,
            extras,
            contacts_normal_only=False,
            enable_torsional_friction=use_tors,
        )
        history = (
            0
            if contact.geometry is None
            else (c_cap if history_capacity is None else int(history_capacity))
        )
        if contact.geometry is not None and history < 1:
            raise ValueError("history_capacity must be positive.")

        self._articulation = articulation if contact.scene is None else None
        self.coordinates = coordinates
        self.scene = contact.scene
        self.search = contact.search
        self.stops, self.motors, self.damping = stops, motors, damping
        self.armature, self.drives = armature, drives
        self.joint_friction, self.velocity_limits = joint_friction, velocity_limits
        self.multidof_limits = multidof_limits
        self.multidof_drives = multidof_drives
        self.multidof_damping = multidof_damping
        self.multidof_friction = multidof_friction
        self.multidof_velocity_limits = multidof_velocity_limits
        self.fixed_tendons = fixed_tendons
        self.spatial_tendons = spatial_tendons
        self.electromechanical_motors = electromechanical_motors
        self.loop_graph, self.mimics = loop_graph, mimics
        self.sparse_topology = ArticulatedSparseTopology.from_articulation(articulation)
        self.policy = policy
        self.layout = layout
        self.feature_material_rank = jnp.asarray(contact.feature_rank)
        self.static_friction_table = jnp.asarray(contact.static_table, dtype=dtype)
        self.dynamic_friction_table = jnp.asarray(contact.dynamic_table, dtype=dtype)
        self.torsional_friction_table = _normalize_torsional_table(
            torsional_friction,
            (contact.dynamic_table.shape[0], contact.dynamic_table.shape[1]),
            dtype,
        )
        self.material_available = jnp.asarray(contact.available)
        self.body_bound_radii = _compute_body_bound_radii(
            articulation, contact.geometry, contact.scene
        )
        self.actuation_mode = mode
        self.contact_capacity, self.stop_capacity = c_cap, s_cap
        self.extra_counts, self.history_capacity = extras, history
        self.block_width = 4 if use_tors else 3
        self._has_distinct_static_friction = bool(
            np.any(contact.static_table > contact.dynamic_table)
        )
        self.loop_row_indices = (
            None
            if loop_graph is None
            else tuple(
                int(v) for v in _select_loop_rows(articulation, loop_graph).tolist()
            )
        )
        self.catalogue_id = contact.catalogue_id
        self.step_id = _tgs_step_fingerprint(
            articulation,
            coordinates,
            contact.geometry,
            contact.search,
            stops,
            motors,
            damping,
            armature,
            drives,
            joint_friction,
            velocity_limits,
            multidof_limits,
            multidof_drives,
            multidof_damping,
            multidof_friction,
            multidof_velocity_limits,
            fixed_tendons,
            spatial_tendons,
            electromechanical_motors,
            loop_graph,
            mimics,
            policy,
            mode,
            history,
        )

    @property
    def participant(self) -> object | None:
        return None if self.scene is None else _scene_participant(self.scene)

    @property
    def articulation(self) -> PreparedReducedArticulation:
        if self.scene is None:
            if self._articulation is None:
                raise RuntimeError("A contact-free TGS step must own its articulation.")
            return self._articulation
        return _scene_participant(self.scene).articulation

    @property
    def geometry(self) -> ArticulatedCollisionGeometry | None:
        return None if self.scene is None else _scene_participant(self.scene).geometry

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.articulation.reference_position.dtype)

    @property
    def block_count(self) -> int:
        return self.contact_capacity + self.stop_capacity + self.extra_counts.total

    @property
    def actuation_size(self) -> int:
        match self.actuation_mode:
            case ArticulatedActuationMode.MAPPED_MOTORS:
                if self.motors is None:
                    raise RuntimeError("Mapped actuation has no prepared motor law.")
                return int(self.motors.plan.count)
            case ArticulatedActuationMode.GENERALIZED_EFFORT:
                return self.articulation.nv
            case ArticulatedActuationMode.AUTONOMOUS:
                return 0
            case unknown:
                assert_never(unknown)

    def initial_source(
        self,
        configuration: ConvertibleToArray,
        winding: ConvertibleToArray,
        velocity: ConvertibleToArray,
        /,
    ) -> ArticulatedContactSource:
        dtype = self.dtype
        history = (
            None
            if self.geometry is None
            else ContactManifoldState.empty(
                self.history_capacity,
                catalogue_id=self.catalogue_id,
                ambient_dimension=3,
                witness_count=2,
                dtype=dtype,
                anchored=(
                    self.policy.manifold.frame_transport
                    == ContactFrameTransport.SE3_ANCHORED
                ),
            )
        )
        return ArticulatedContactSource(
            jnp.asarray(configuration, dtype=dtype),
            jnp.asarray(winding, dtype=jnp.int32),
            jnp.asarray(velocity, dtype=dtype),
            history,
            jnp.zeros((self.stop_capacity,), dtype=dtype),
            jnp.full(
                (self.stop_capacity,), int(ContactConeBranch.UNCLASSIFIED), dtype=jnp.int8
            ),
        )

    def _advance_lifted(
        self, start: Array, velocity: Array, step_size: Array, /
    ) -> Array:
        articulation = self.articulation
        if articulation.nq == articulation.nv and not articulation.quaternion_q_slices:
            return start + step_size * velocity
        advanced = articulation.integrate_configuration(start, velocity, step_size)
        hinge_pairs = tuple(
            (q_sl.start, v_sl.start)
            for q_sl, v_sl in zip(
                articulation.joint_configuration_slices,
                articulation.joint_velocity_slices,
                strict=True,
            )
            if (q_sl.stop - q_sl.start == 1)
            and (v_sl.stop - v_sl.start == 1)
            and (q_sl.start in articulation.hinge_dof_indices)
        )
        if hinge_pairs:
            q_idx = jnp.asarray([pair[0] for pair in hinge_pairs], dtype=jnp.int32)
            v_idx = jnp.asarray([pair[1] for pair in hinge_pairs], dtype=jnp.int32)
            advanced = advanced.at[q_idx].set(start[q_idx] + step_size * velocity[v_idx])
        return advanced

    def _substep_diagonal_augmentation(
        self, inputs: _TGSStepInputs, /
    ) -> tuple[Array, bool]:
        step_dt = inputs.step_dt
        dtype = step_dt.dtype
        nv = self.articulation.nv
        diag = jnp.zeros((nv,), dtype=dtype)
        has_diag = False
        if self.armature is not None:
            diag = diag + self.armature.diagonal_augmentation(dtype)
            has_diag = True
        if self.damping is not None and self.damping.plan.implicit:
            diag = diag + self.damping.diagonal_augmentation(step_dt).astype(dtype)
            has_diag = True
        if self.multidof_damping is not None and self.multidof_damping.plan.implicit:
            diag = diag + self.multidof_damping.diagonal_augmentation(step_dt).astype(
                dtype
            )
            has_diag = True
        if self.drives is not None and self.drives.plan.mode == "implicit-diagonal":
            cnt = self.drives.plan.count
            q_tgt = (
                jnp.zeros((cnt,), dtype=dtype)
                if inputs.drive_q_tgt is None
                else inputs.drive_q_tgt
            )
            v_tgt = (
                jnp.zeros((cnt,), dtype=dtype)
                if inputs.drive_v_tgt is None
                else inputs.drive_v_tgt
            )
            d_drv, _ = self.drives.implicit_terms(
                inputs.q0_lifted, inputs.v0, q_tgt, v_tgt, step_dt
            )
            diag = diag + d_drv.astype(dtype)
            has_diag = True
        if (
            self.multidof_drives is not None
            and self.multidof_drives.plan.mode == "implicit-diagonal"
        ):
            d_md, _ = self.multidof_drives.implicit_terms(
                inputs.q0_lifted,
                inputs.v0,
                step_dt,
                target_orientation=inputs.md_drive_q_tgt,
                target_angular_velocity=inputs.md_drive_v_tgt,
            )
            diag = diag + d_md.astype(dtype)
            has_diag = True
        return diag, has_diag

    def _substep_live_effort(
        self,
        q_s: Array,
        v_s: Array,
        motor_current: Array | None,
        inputs: _TGSStepInputs,
        /,
    ) -> tuple[Array, Array, Array | None, ElectromechanicalMotorLedger | None]:
        """Evaluate live actuation, damping, implicit drives, and EM motors at ``(q_s, v_s)``."""

        dtype = v_s.dtype
        nv = self.articulation.nv
        h = inputs.step_dt
        effort = jnp.zeros((nv,), dtype=dtype)
        ok = jnp.asarray(True)
        match self.actuation_mode:
            case ArticulatedActuationMode.MAPPED_MOTORS:
                if self.motors is None:
                    raise RuntimeError("Mapped actuation has no prepared motor law.")
                motor = self.motors.evaluate(inputs.act, v_s)
                effort = effort + motor.generalized_effort.astype(dtype)
                ok = ok & motor.successful
            case ArticulatedActuationMode.GENERALIZED_EFFORT:
                effort = effort + inputs.act.astype(dtype)
                ok = ok & jnp.all(jnp.isfinite(inputs.act))
            case ArticulatedActuationMode.AUTONOMOUS:
                pass
            case unknown:
                assert_never(unknown)
        if self.damping is not None:
            damp = self.damping.evaluate(v_s)
            effort = effort + damp.generalized_effort.astype(dtype)
            ok = ok & damp.successful
        if self.multidof_damping is not None:
            md_d = self.multidof_damping.evaluate(v_s)
            effort = effort + md_d.generalized_effort.astype(dtype)
            ok = ok & md_d.successful
        if self.drives is not None and self.drives.plan.mode == "implicit-diagonal":
            cnt = self.drives.plan.count
            q_tgt = (
                jnp.zeros((cnt,), dtype=dtype)
                if inputs.drive_q_tgt is None
                else inputs.drive_q_tgt
            )
            v_tgt = (
                jnp.zeros((cnt,), dtype=dtype)
                if inputs.drive_v_tgt is None
                else inputs.drive_v_tgt
            )
            _, e_drv = self.drives.implicit_terms(q_s, v_s, q_tgt, v_tgt, h)
            effort = effort + e_drv.astype(dtype)
        if (
            self.multidof_drives is not None
            and self.multidof_drives.plan.mode == "implicit-diagonal"
        ):
            _, e_md = self.multidof_drives.implicit_terms(
                q_s,
                v_s,
                h,
                target_orientation=inputs.md_drive_q_tgt,
                target_angular_velocity=inputs.md_drive_v_tgt,
            )
            effort = effort + e_md.astype(dtype)
        next_motor_current = motor_current
        sub_ledger: ElectromechanicalMotorLedger | None = None
        if self.electromechanical_motors is not None and inputs.motor_voltage is not None:
            if motor_current is not None:
                em = self.electromechanical_motors.step_dynamic(
                    motor_current, inputs.motor_voltage, v_s, h
                )
                effort = effort + em.generalized_effort.astype(dtype)
                next_motor_current = em.accepted_current_a.astype(motor_current.dtype)
                sub_ledger = em.ledger
                ok = ok & em.successful
            else:
                em_q = self.electromechanical_motors.evaluate_quasistatic(
                    inputs.motor_voltage, v_s
                )
                effort = effort + em_q.generalized_effort.astype(dtype)
                ok = ok & em_q.successful
        return effort, ok, next_motor_current, sub_ledger

    def _search(
        self,
        trajectory: ArticulatedContactTrajectory,
        body_inflation: Array | None,
        /,
    ) -> tuple[ContactCandidateEpoch, ContactCapacityWatermarks]:
        if self.search is None or self.scene is None:
            raise RuntimeError("Contact search preparation is incomplete.")
        enclosure = trajectory.enclosure(0.0, 1.0)
        if body_inflation is not None and self.geometry is not None:
            v_bodies = self.geometry.vertex_body_indices
            cap = body_inflation.shape[0]
            v_valid = (v_bodies >= 0) & (v_bodies < cap)
            safe_b = jnp.clip(v_bodies, 0, max(cap - 1, 0))
            v_inf = jnp.where(
                v_valid,
                body_inflation[safe_b].astype(enclosure.lower.dtype),
                jnp.asarray(0.0, dtype=enclosure.lower.dtype),
            )[:, None]
            enclosure = ContactPathEnclosure(
                lower=enclosure.lower - v_inf,
                upper=enclosure.upper + v_inf,
                lower_time=enclosure.lower_time,
                upper_time=enclosure.upper_time,
                guarantee_level=enclosure.guarantee_level,
                revision=enclosure.revision,
                finite=enclosure.finite & jnp.all(jnp.isfinite(v_inf)),
                successful=enclosure.successful,
                trajectory_id=enclosure.trajectory_id,
            )
        result = self.search.evaluate(
            self.scene,
            trajectory.evaluate(0.0),
            path_enclosure=enclosure,
        )
        return result.epoch, result.watermarks

    def route_geometry(
        self, epoch: ContactCandidateEpoch, configuration: Array, /
    ) -> ArticulatedRouteGeometry:
        if self.geometry is None or self.scene is None:
            raise RuntimeError("Contact route geometry preparation is incomplete.")
        geometry = self.geometry
        scene = self.scene
        positions = geometry.vertex_positions(self.articulation, configuration)
        radius = scene.feature_physical_radius.astype(positions.dtype)
        vertex_bodies = geometry.vertex_body_indices
        parts: list[ArticulatedRouteGeometry] = []
        for batch in epoch.active_batches:
            evaluation = evaluate_contact_stencils(
                batch,
                positions,
                positions,
                scene=scene,
                tolerance=self.policy.distance_tolerance,
            )
            left = jnp.maximum(batch.left_feature_indices, 0)
            right = jnp.maximum(batch.right_feature_indices, 0)
            gap, left_point, right_point = offset_surface_witnesses(
                evaluation.distance, radius[left], radius[right]
            )
            valid = evaluation.valid
            normal = jnp.where(valid[:, None], evaluation.distance.normal, 0.0)
            basis = jnp.where(valid[:, None, None], contact_tangent_basis(normal), 0.0)
            vertices = jnp.clip(batch.vertex_indices, 0, positions.shape[0] - 1)
            column = _right_vertex_column(batch.kind)
            right_body = (
                jnp.full((batch.capacity,), -1, dtype=jnp.int32)
                if column < 0
                else vertex_bodies[vertices[:, column]]
            )
            parts.append(
                ArticulatedRouteGeometry(
                    route_keys=batch.route_keys,
                    valid=valid,
                    failed=evaluation.failed,
                    gap=jnp.where(valid, gap, 0.0),
                    normal=normal,
                    tangent_basis=basis,
                    left_point=jnp.where(valid[:, None], left_point, 0.0),
                    right_point=jnp.where(valid[:, None], right_point, 0.0),
                    left_body=vertex_bodies[vertices[:, 0]].astype(jnp.int32),
                    right_body=right_body.astype(jnp.int32),
                    left_material=self.feature_material_rank[left],
                    right_material=self.feature_material_rank[right],
                    feature_margin=jnp.where(
                        valid, evaluation.distance.feature_margin, 0.0
                    ),
                    finite=jnp.asarray(evaluation.finite),
                )
            )

        def concatenate(*leaves: Array) -> Array:
            if leaves[0].ndim:
                return jnp.concatenate(leaves)
            return jnp.all(jnp.stack(leaves))

        return jax.tree.map(concatenate, *parts)

    def _contact_rates(
        self,
        rows: ArticulatedRouteGeometry,
        configuration: Array,
        velocity: Array,
        /,
        *,
        include_torsional: bool = False,
    ) -> Array:
        if self.geometry is None:
            raise RuntimeError("Contact rates require prepared geometry.")
        left = self.geometry.point_velocities(
            self.articulation, configuration, velocity, rows.left_body, rows.left_point
        )
        right = self.geometry.point_velocities(
            self.articulation, configuration, velocity, rows.right_body, rows.right_point
        )
        relative = left - right
        normal = jnp.sum(rows.normal * relative, axis=-1)
        tangent = contract("cji,cj->ci", rows.tangent_basis, relative)
        if include_torsional:
            omega = self.articulation.body_velocity_action(configuration, velocity)[:, 3:]
            cap = omega.shape[0]
            zero = jnp.asarray(0.0, dtype=velocity.dtype)
            l_ok = (rows.left_body >= 0) & (rows.left_body < cap)
            r_ok = (rows.right_body >= 0) & (rows.right_body < cap)
            l_safe = jnp.clip(rows.left_body, 0, max(cap - 1, 0))
            r_safe = jnp.clip(rows.right_body, 0, max(cap - 1, 0))
            w_l = jnp.where(l_ok[:, None], omega[l_safe], zero)
            w_r = jnp.where(r_ok[:, None], omega[r_safe], zero)
            spin = jnp.sum(rows.normal * (w_l - w_r), axis=-1)
            local = jnp.concatenate((normal[:, None], tangent, spin[:, None]), axis=-1)
        else:
            local = jnp.concatenate((normal[:, None], tangent), axis=-1)
        return jnp.where(rows.valid[:, None], local, 0.0)

    def _contact_pullback(
        self,
        rows: ArticulatedRouteGeometry,
        configuration: Array,
        impulse: Array,
        /,
        *,
        include_torsional: bool = False,
    ) -> Array:
        if self.geometry is None:
            raise RuntimeError("Contact pullback requires prepared geometry.")
        local = jnp.where(rows.valid[:, None], impulse, 0.0)
        force = rows.normal * local[:, :1] + contract(
            "cji,ci->cj", rows.tangent_basis, local[:, 1:3]
        )
        effort = self.geometry.point_force_pullback(
            self.articulation,
            configuration,
            jnp.concatenate((rows.left_body, rows.right_body)),
            jnp.concatenate((rows.left_point, rows.right_point)),
            jnp.concatenate((force, -force)),
        )
        if include_torsional:
            tau_spin = rows.normal * local[:, 3:4]
            cap = self.articulation.graph.bodies.capacity
            zero = jnp.asarray(0.0, dtype=impulse.dtype)
            l_ok = (rows.left_body >= 0) & (rows.left_body < cap)
            r_ok = (rows.right_body >= 0) & (rows.right_body < cap)
            l_safe = jnp.clip(rows.left_body, 0, max(cap - 1, 0))
            r_safe = jnp.clip(rows.right_body, 0, max(cap - 1, 0))
            wrenches = jnp.zeros((cap, 6), dtype=impulse.dtype)
            wrenches = wrenches.at[l_safe, 3:].add(
                jnp.where(l_ok[:, None], tau_spin, zero)
            )
            wrenches = wrenches.at[r_safe, 3:].add(
                jnp.where(r_ok[:, None], -tau_spin, zero)
            )
            effort = effort + self.articulation.body_jacobian_operator(
                configuration
            ).transpose_mv(wrenches)
        return effort

    def _row_specs(
        self, prepared: _TGSPreparedBlocks, /
    ) -> tuple[tuple[str, int, Array | None], ...]:
        """Ordered static descriptor of scalar constraint segments after contacts."""

        dtype = self.dtype
        extras = self.extra_counts
        specs: list[tuple[str, int, Array | None]] = []
        if self.stops is not None and self.stop_capacity > 0:
            specs.append(("stops", self.stop_capacity, None))
        if self.drives is not None and extras.drive_box > 0:
            specs.append(("dof", extras.drive_box, self.drives.v_dof_indices))
        if self.joint_friction is not None and extras.friction_box > 0:
            specs.append(("dof", extras.friction_box, self.joint_friction.v_dof_indices))
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            specs.append(("vel_lim", extras.velocity_limit, None))
        if prepared.d6_limits_0 is not None and extras.multidof_limit > 0:
            specs.append(
                (
                    "dense",
                    extras.multidof_limit,
                    prepared.d6_limits_0.jacobian.astype(dtype),
                )
            )
        if prepared.md_drive_0 is not None and extras.multidof_drive_box > 0:
            specs.append(
                (
                    "dense",
                    extras.multidof_drive_box,
                    prepared.md_drive_0.jacobian.astype(dtype),
                )
            )
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            specs.append(
                (
                    "dof",
                    extras.multidof_friction_box,
                    self.multidof_friction.v_dof_indices,
                )
            )
        if prepared.md_vel_0 is not None and extras.multidof_velocity_limit > 0:
            specs.append(
                (
                    "dense",
                    extras.multidof_velocity_limit,
                    prepared.md_vel_0.jacobian.astype(dtype),
                )
            )
        for t_rows, n_spr, n_lim in (
            (prepared.ft_rows_0, extras.fixed_tendon_spring, extras.fixed_tendon_limit),
            (
                prepared.st_rows_0,
                extras.spatial_tendon_spring,
                extras.spatial_tendon_limit,
            ),
        ):
            if t_rows is not None and n_spr > 0:
                specs.append(("dense", n_spr, t_rows.spring_jacobian.astype(dtype)))
            if t_rows is not None and n_lim > 0:
                specs.append(("dense", n_lim, t_rows.limit_jacobian.astype(dtype)))
        return tuple(specs)

    def _apply_row_specs(
        self,
        rows: ArticulatedRouteGeometry | None,
        q0_lifted: Array,
        specs: tuple[tuple[str, int, Array | None], ...],
        velocity: Array,
        /,
    ) -> Array:
        dtype = self.dtype
        width = self.block_width
        c_cap = self.contact_capacity

        def pad_scalar(rate: Array) -> Array:
            return jnp.zeros((rate.shape[0], width), dtype=dtype).at[:, 0].set(rate)

        blocks: list[Array] = []
        if rows is not None and c_cap > 0:
            blocks.append(
                self._contact_rates(
                    rows, q0_lifted, velocity, include_torsional=(width == 4)
                )
            )
        for kind, _count, payload in specs:
            if kind == "stops" and self.stops is not None:
                blocks.append(pad_scalar(self.stops.row_velocity(velocity)))
            elif kind == "vel_lim" and self.velocity_limits is not None:
                blocks.append(pad_scalar(self.velocity_limits.row_velocity(velocity)))
            elif kind == "dof" and payload is not None:
                blocks.append(pad_scalar(velocity[payload]))
            elif kind == "dense" and payload is not None:
                blocks.append(pad_scalar(contract("mn,n->m", payload, velocity)))
        return jnp.concatenate(blocks, axis=0)

    def _apply_row_specs_transpose(
        self,
        rows: ArticulatedRouteGeometry | None,
        q0_lifted: Array,
        specs: tuple[tuple[str, int, Array | None], ...],
        impulse: Array,
        /,
    ) -> Array:
        nv = self.articulation.nv
        width = self.block_width
        c_cap = self.contact_capacity
        effort = jnp.zeros((nv,), dtype=impulse.dtype)
        cursor = 0
        if rows is not None and c_cap > 0:
            effort = effort + self._contact_pullback(
                rows,
                q0_lifted,
                impulse[cursor : cursor + c_cap],
                include_torsional=(width == 4),
            )
            cursor += c_cap
        for kind, count, payload in specs:
            sl = impulse[cursor : cursor + count, 0]
            if kind == "stops" and self.stops is not None:
                effort = effort + self.stops.generalized_impulse(sl)
            elif kind == "vel_lim" and self.velocity_limits is not None:
                effort = effort + self.velocity_limits.generalized_impulse(sl)
            elif kind == "dof" and payload is not None:
                effort = effort.at[payload].add(sl)
            elif kind == "dense" and payload is not None:
                effort = effort + contract("mn,m->n", payload, sl)
            cursor += count
        return effort

    def _row_operator(
        self,
        rows: ArticulatedRouteGeometry | None,
        q0_lifted: Array,
        prepared: _TGSPreparedBlocks,
        /,
    ) -> FunctionLinearOperator:
        specs = self._row_specs(prepared)
        space = contact_cone_space(self.block_count, self.block_width, self.dtype)

        def action(velocity: Array) -> Array:
            return self._apply_row_specs(rows, q0_lifted, specs, velocity)

        def transpose_action(impulse: Array) -> Array:
            return self._apply_row_specs_transpose(rows, q0_lifted, specs, impulse)

        return FunctionLinearOperator(
            action,
            source=self.articulation.generalized_velocity_space,
            target=space,
            transpose_action=transpose_action,
            operator_id=f"{self.step_id}:tgs-rows",
        )

    def _prepare_t0_contact_and_scalar_blocks(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        rows: ArticulatedRouteGeometry | None,
        inputs: _TGSStepInputs,
        body_inflation: Array | None,
        /,
    ) -> tuple[
        list[MassWhitenedRows],
        list[Array],
        list[Array],
        list[Array],
        list[Array],
        _TGSContactAnchors | None,
    ]:
        """Whiten contact, stop, scalar drive, scalar friction, and velocity-limit rows."""

        dtype = self.dtype
        include_tors = self.block_width == 4
        c_cap = self.contact_capacity
        s_cap = self.stop_capacity
        extras = self.extra_counts
        w_parts: list[MassWhitenedRows] = []
        keys_parts: list[Array] = []
        avail_parts: list[Array] = []
        mu_s_parts: list[Array] = []
        mu_d_parts: list[Array] = []
        anchors: _TGSContactAnchors | None = None

        if rows is not None and c_cap > 0:
            base_m = jnp.asarray(self.policy.speculative_margin, dtype=dtype)
            pair_m = (
                base_m
                if body_inflation is None
                else _pair_speculative_margins(
                    body_inflation, rows.left_body, rows.right_body, base_m
                )
            )
            c_active = rows.valid & (rows.gap <= pair_m)
            mu_s = self.static_friction_table[rows.left_material, rows.right_material]
            mu_d = self.dynamic_friction_table[rows.left_material, rows.right_material]
            mu_tors_tbl = self.torsional_friction_table[
                rows.left_material, rows.right_material
            ]
            c_avail = self.material_available[rows.left_material, rows.right_material]
            anchors = _contact_local_anchors(
                self.articulation,
                rows,
                inputs.q0_lifted,
                c_active,
                mu_s,
                mu_d,
                mu_tors_tbl,
                c_avail,
            )
            lb, rb = _contact_body_jacobian_blocks(
                sparse_mass.body_positions, rows, include_torsional=include_tors
            )
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    rows.left_body,
                    rows.right_body,
                    (lb, rb),
                    valid=rows.valid,
                )
            )
            keys_parts.append(rows.route_keys.astype(jnp.int64))
            avail_parts.append(c_avail)
            mu_s_parts.append(mu_s)
            mu_d_parts.append(mu_d)

        def append_meta(n: int) -> None:
            keys_parts.append(jnp.arange(n, dtype=jnp.int64))
            avail_parts.append(jnp.ones((n,), dtype=jnp.bool_))
            mu_s_parts.append(jnp.zeros((n,), dtype=dtype))
            mu_d_parts.append(jnp.zeros((n,), dtype=dtype))

        if self.stops is not None and s_cap > 0:
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.stops.row_dof,
                    dof_weights=self.stops.row_sign.astype(dtype),
                    valid=self.stops.row_valid,
                )
            )
            append_meta(s_cap)
        if self.drives is not None and extras.drive_box > 0:
            w_parts.append(
                whiten_constraint_rows(sparse_mass, dof_indices=self.drives.v_dof_indices)
            )
            append_meta(extras.drive_box)
        if self.joint_friction is not None and extras.friction_box > 0:
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass, dof_indices=self.joint_friction.v_dof_indices
                )
            )
            append_meta(extras.friction_box)
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.velocity_limits.row_dof,
                    dof_weights=self.velocity_limits.row_sign.astype(dtype),
                    valid=self.velocity_limits.row_valid,
                )
            )
            append_meta(extras.velocity_limit)
        return w_parts, keys_parts, avail_parts, mu_s_parts, mu_d_parts, anchors

    def _prepare_t0_multidof_and_tendon_blocks(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        inputs: _TGSStepInputs,
        w_parts: list[MassWhitenedRows],
        keys_parts: list[Array],
        avail_parts: list[Array],
        mu_s_parts: list[Array],
        mu_d_parts: list[Array],
        /,
    ) -> tuple[
        MultiDOFJointLimitRows | None,
        MultiDOFDriveBoxRows | None,
        MultiDOFJointLimitRows | None,
        TendonConstraintRows | None,
        TendonConstraintRows | None,
        Array,
    ]:
        """Whiten multi-DOF limit/drive/friction/speed and fixed/spatial tendon rows."""

        dtype = self.dtype
        extras = self.extra_counts
        h = inputs.step_dt
        evals_ok = jnp.asarray(True)

        def append_meta(n: int) -> None:
            keys_parts.append(jnp.arange(n, dtype=jnp.int64))
            avail_parts.append(jnp.ones((n,), dtype=jnp.bool_))
            mu_s_parts.append(jnp.zeros((n,), dtype=dtype))
            mu_d_parts.append(jnp.zeros((n,), dtype=dtype))

        d6_lim: MultiDOFJointLimitRows | None = None
        if self.multidof_limits is not None and extras.multidof_limit > 0:
            d6_lim = self.multidof_limits.evaluate(
                inputs.q0_lifted, margin=self.policy.speculative_margin
            )
            evals_ok = evals_ok & d6_lim.finite
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=d6_lim.dof_indices,
                    dof_weights=d6_lim.dof_weights.astype(dtype),
                    dof_mask=d6_lim.dof_mask,
                    valid=d6_lim.valid,
                )
            )
            append_meta(extras.multidof_limit)

        md_drv: MultiDOFDriveBoxRows | None = None
        if self.multidof_drives is not None and extras.multidof_drive_box > 0:
            md_drv = self.multidof_drives.box_constraint_rows(
                inputs.q0_lifted,
                inputs.v0,
                h,
                target_orientation=inputs.md_drive_q_tgt,
                target_angular_velocity=inputs.md_drive_v_tgt,
            )
            evals_ok = evals_ok & md_drv.finite
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=md_drv.dof_indices,
                    dof_weights=md_drv.dof_weights.astype(dtype),
                    dof_mask=md_drv.dof_mask,
                    valid=md_drv.valid,
                )
            )
            append_meta(extras.multidof_drive_box)

        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass, dof_indices=self.multidof_friction.v_dof_indices
                )
            )
            append_meta(extras.multidof_friction_box)

        md_vel: MultiDOFJointLimitRows | None = None
        if (
            self.multidof_velocity_limits is not None
            and extras.multidof_velocity_limit > 0
        ):
            md_vel = self.multidof_velocity_limits.evaluate_rows(inputs.v0)
            evals_ok = evals_ok & md_vel.finite
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=md_vel.dof_indices,
                    dof_weights=md_vel.dof_weights.astype(dtype),
                    dof_mask=md_vel.dof_mask,
                    valid=md_vel.valid,
                )
            )
            append_meta(extras.multidof_velocity_limit)

        ft_rows: TendonConstraintRows | None = None
        if self.fixed_tendons is not None:
            ft_rows = self.fixed_tendons.constraint_rows(
                inputs.q0_lifted,
                inputs.v0,
                h,
                sparse_mass,
                articulation=self.articulation,
                activation_margin=self.policy.speculative_margin,
            )
            evals_ok = evals_ok & ft_rows.successful
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.fixed_tendons.v_dof_indices,
                    dof_weights=self.fixed_tendons.coefficients.astype(dtype),
                    dof_mask=self.fixed_tendons.slot_mask,
                )
            )
            append_meta(extras.fixed_tendon_spring)
            t_cnt = self.fixed_tendons.tendon_count
            ft_idx = jnp.repeat(self.fixed_tendons.v_dof_indices, 2, axis=0)
            ft_mask = jnp.repeat(self.fixed_tendons.slot_mask, 2, axis=0)
            signs = jnp.tile(jnp.asarray((1.0, -1.0), dtype=dtype), t_cnt)[:, None]
            ft_w = (
                jnp.repeat(self.fixed_tendons.coefficients.astype(dtype), 2, axis=0)
                * signs
            )
            w_parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=ft_idx,
                    dof_weights=ft_w,
                    dof_mask=ft_mask,
                    valid=ft_rows.limit_valid,
                )
            )
            append_meta(extras.fixed_tendon_limit)

        st_rows: TendonConstraintRows | None = None
        if self.spatial_tendons is not None:
            st_rows = self.spatial_tendons.constraint_rows(
                inputs.q0_lifted,
                inputs.v0,
                h,
                sparse_mass,
                activation_margin=self.policy.speculative_margin,
            )
            evals_ok = evals_ok & st_rows.successful
            w_parts.append(
                _whiten_dense_jacobian_rows(
                    sparse_mass, st_rows.spring_jacobian, st_rows.spring_active
                )
            )
            append_meta(extras.spatial_tendon_spring)
            w_parts.append(
                _whiten_dense_jacobian_rows(
                    sparse_mass, st_rows.limit_jacobian, st_rows.limit_valid
                )
            )
            append_meta(extras.spatial_tendon_limit)
        return d6_lim, md_drv, md_vel, ft_rows, st_rows, evals_ok

    def _prepare_t0_blocks(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        inputs: _TGSStepInputs,
        a0: Array,
        body_inflation: Array | None,
        /,
    ) -> _TGSPreparedBlocks:
        """Assemble frozen ``t_0`` whitened rows, anchors, and constraint metadata."""

        dtype = self.dtype
        width = self.block_width
        c_cap = self.contact_capacity
        s_cap = self.stop_capacity
        extras = self.extra_counts
        w_parts, keys_parts, avail_parts, mu_s_parts, mu_d_parts, anchors = (
            self._prepare_t0_contact_and_scalar_blocks(
                sparse_mass, rows, inputs, body_inflation
            )
        )
        d6_lim, md_drv, md_vel, ft_rows, st_rows, evals_ok = (
            self._prepare_t0_multidof_and_tendon_blocks(
                sparse_mass,
                inputs,
                w_parts,
                keys_parts,
                avail_parts,
                mu_s_parts,
                mu_d_parts,
            )
        )
        whitened = _concat_whitened_rows(w_parts, width, sparse_mass.nv, dtype)
        constrained = (
            whiten_bilateral_schur_rows(whitened, bilateral)
            if (
                bilateral is not None and bilateral.row_count > 0 and self.block_count > 0
            )
            else None
        )
        wrenches_0 = (
            reduced_joint_reaction_wrenches(
                self.articulation, inputs.q0_lifted, inputs.v0, a0, inputs.grav
            )
            if (extras.friction_box > 0 or extras.multidof_friction_box > 0)
            else None
        )
        return _TGSPreparedBlocks(
            whitened=whitened,
            constrained=constrained,
            anchors=anchors,
            d6_limits_0=d6_lim,
            md_drive_0=md_drv,
            md_vel_0=md_vel,
            ft_rows_0=ft_rows,
            st_rows_0=st_rows,
            is_spring_mask=_spring_block_mask(c_cap, s_cap, extras),
            is_baked_mask=_baked_block_mask(c_cap, s_cap, extras),
            is_vel_limit_mask=_vel_limit_block_mask(c_cap, s_cap, extras),
            block_keys=(
                jnp.concatenate(keys_parts)
                if keys_parts
                else jnp.zeros((0,), dtype=jnp.int64)
            ),
            block_avail=(
                jnp.concatenate(avail_parts)
                if avail_parts
                else jnp.zeros((0,), dtype=jnp.bool_)
            ),
            mu_s=(
                jnp.concatenate(mu_s_parts)
                if mu_s_parts
                else jnp.zeros((0,), dtype=dtype)
            ),
            mu_d=(
                jnp.concatenate(mu_d_parts)
                if mu_d_parts
                else jnp.zeros((0,), dtype=dtype)
            ),
            wrenches_0=wrenches_0,
            evals_ok=evals_ok
            & (whitened.finite if constrained is None else constrained.finite),
        )

    def _refresh_live_prepared_blocks(
        self,
        prepared: _TGSPreparedBlocks,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        d6_live: MultiDOFJointLimitRows | None,
        md_vel_live: MultiDOFJointLimitRows | None,
        /,
    ) -> _TGSPreparedBlocks:
        """Re-whiten live swing-cone and isotropic velocity-limit rows against ``t_0`` mass."""

        extras = self.extra_counts
        has_d6 = d6_live is not None and extras.multidof_limit > 0
        has_mv = md_vel_live is not None and extras.multidof_velocity_limit > 0
        if not (has_d6 or has_mv):
            return prepared
        dtype = self.dtype
        width = self.block_width
        whitened = prepared.whitened
        evals_ok = prepared.evals_ok
        off_d6 = (
            self.contact_capacity
            + self.stop_capacity
            + extras.drive_box
            + extras.friction_box
            + extras.velocity_limit
        )
        if has_d6 and d6_live is not None:
            w_d6 = whiten_constraint_rows(
                sparse_mass,
                dof_indices=d6_live.dof_indices,
                dof_weights=d6_live.dof_weights.astype(dtype),
                dof_mask=d6_live.dof_mask,
                valid=d6_live.valid,
            )
            whitened = _splice_whitened_slice(whitened, w_d6, off_d6, width, dtype)
            evals_ok = evals_ok & d6_live.finite
        off_mv = (
            off_d6
            + extras.multidof_limit
            + extras.multidof_drive_box
            + extras.multidof_friction_box
        )
        if has_mv and md_vel_live is not None:
            w_mv = whiten_constraint_rows(
                sparse_mass,
                dof_indices=md_vel_live.dof_indices,
                dof_weights=md_vel_live.dof_weights.astype(dtype),
                dof_mask=md_vel_live.dof_mask,
                valid=md_vel_live.valid,
            )
            whitened = _splice_whitened_slice(whitened, w_mv, off_mv, width, dtype)
            evals_ok = evals_ok & md_vel_live.finite
        constrained = (
            whiten_bilateral_schur_rows(whitened, bilateral)
            if (
                bilateral is not None and bilateral.row_count > 0 and self.block_count > 0
            )
            else None
        )
        return prepared._replace(
            whitened=whitened,
            constrained=constrained,
            d6_limits_0=d6_live if has_d6 else prepared.d6_limits_0,
            md_vel_0=md_vel_live if has_mv else prepared.md_vel_0,
            evals_ok=evals_ok
            & (whitened.finite if constrained is None else constrained.finite),
        )

    def _assemble_substep_contact_constraints(
        self,
        rows: ArticulatedRouteGeometry,
        anc: _TGSContactAnchors,
        q_s: Array,
        v_n_live: Array,
        bounced: Array,
        pending_closing: Array,
        h: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        """Compute live substep contact biases, bounce lookahead, and torsional limits."""

        dtype = v_n_live.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        c_cap = self.contact_capacity
        width = self.block_width

        sep_c = _evolved_anchor_separation(self.articulation, rows, anc, q_s)
        min_pen = (
            jnp.asarray(-math.inf, dtype=dtype)
            if math.isinf(self.policy.max_depenetration_velocity)
            else -jnp.asarray(self.policy.max_depenetration_velocity, dtype=dtype) * h
        )
        sep_clamped = jnp.maximum(min_pen, sep_c)
        close_tol = jnp.asarray(self.policy.distance_tolerance, dtype=dtype)
        contact_closed = sep_c <= close_tol
        penetrating = sep_c < zero
        will_hit = (sep_c + h * v_n_live) <= zero
        rest = jnp.asarray(self.policy.restitution, dtype=dtype)
        thresh = jnp.asarray(self.policy.restitution_velocity_threshold, dtype=dtype)
        closing = -v_n_live
        eff_closing = (
            jnp.maximum(closing, pending_closing)
            if self.policy.enable_bounce_lookahead
            else closing
        )
        # Never bounce while separated in mid-air: capture lookahead closing speed as the
        # speculative gap closes, then apply restitution once contact actually closes.
        can_bounce = (
            anc.active_0
            & (~bounced)
            & (rest > zero)
            & contact_closed
            & (eff_closing >= thresh)
        )
        capture_lookahead = (
            anc.active_0
            & (~bounced)
            & (~contact_closed)
            & will_hit
            & (rest > zero)
            & (closing >= thresh)
            if self.policy.enable_bounce_lookahead
            else jnp.zeros((c_cap,), dtype=jnp.bool_)
        )
        pending_next = jnp.where(
            can_bounce,
            zero,
            jnp.where(
                capture_lookahead,
                jnp.maximum(pending_closing, closing),
                jnp.where(contact_closed, pending_closing, zero),
            ),
        )
        bounced_now = can_bounce
        v_target_c = jnp.where(can_bounce, rest * eff_closing, zero)
        # Gate compliant dampers off when separated+not closing, bouncing, or already bounced.
        damper_active = (
            anc.active_0
            & (~can_bounce)
            & (~bounced)
            & (~capture_lookahead)
            & (penetrating | ((sep_c + h * v_n_live) < zero))
        )
        damp_denom = one + jnp.where(
            damper_active, jnp.asarray(self.policy.contact_damping, dtype=dtype), zero
        )
        c_comp = jnp.where(
            damper_active,
            jnp.asarray(self.policy.contact_compliance, dtype=dtype) / damp_denom,
            zero,
        )
        # Suppress penetration depenetration bias once bounced so penetrating contacts
        # never receive a second upward kick on subsequent substeps.
        pen_bias = jnp.where(bounced, zero, sep_clamped / (h * damp_denom))
        geom_bias = jnp.where(penetrating, pen_bias, sep_c / h)
        c_bias = jnp.where(
            anc.active_0,
            jnp.where(can_bounce, -v_target_c, geom_bias),
            zero,
        )
        c_mu_tors = (
            _compute_torsional_friction_coefficients(
                sep_c,
                anc.mu_d,
                anc.mu_tors_tbl,
                self.policy.min_torsional_patch_radius,
                self.policy.torsional_patch_radius,
            )
            if width == 4
            else jnp.zeros((c_cap,), dtype=dtype)
        )
        return (
            anc.active_0,
            c_bias,
            c_comp,
            c_mu_tors,
            jnp.full((c_cap, width), -inf_val, dtype=dtype),
            jnp.full((c_cap, width), inf_val, dtype=dtype),
            sep_c,
            bounced_now,
            pending_next,
            v_target_c,
        )

    def _append_substep_tendon_constraints(
        self,
        q_s: Array,
        v_live_raw: Array,
        h: Array,
        sparse_mass: PreparedSparseArticulatedMass,
        active_parts: list[Array],
        bias_parts: list[Array],
        comp_parts: list[Array],
        mu_tors_parts: list[Array],
        lo_parts: list[Array],
        hi_parts: list[Array],
        /,
    ) -> Array:
        """Append live fixed and spatial tendon rows with explicit wrap-validity checks."""

        dtype = v_live_raw.dtype
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        width = self.block_width
        extras = self.extra_counts
        ok = jnp.asarray(True)

        def append_scalar(
            n: int, active: Array, bias: Array, comp: Array, lo: Array, hi: Array
        ) -> None:
            active_parts.append(active)
            bias_parts.append(bias)
            comp_parts.append(comp)
            mu_tors_parts.append(jnp.zeros((n,), dtype=dtype))
            lo_parts.append(jnp.full((n, width), -inf_val, dtype=dtype).at[:, 0].set(lo))
            hi_parts.append(jnp.full((n, width), inf_val, dtype=dtype).at[:, 0].set(hi))

        if self.fixed_tendons is not None:
            ft_live = self.fixed_tendons.constraint_rows(
                q_s,
                v_live_raw,
                h,
                sparse_mass,
                articulation=self.articulation,
                activation_margin=self.policy.speculative_margin,
            )
            ok = ok & ft_live.finite
            append_scalar(
                extras.fixed_tendon_spring,
                ft_live.spring_active,
                ft_live.spring_free_bias.astype(dtype),
                ft_live.spring_compliance.astype(dtype),
                ft_live.spring_impulse_lower.astype(dtype),
                ft_live.spring_impulse_upper.astype(dtype),
            )
            append_scalar(
                extras.fixed_tendon_limit,
                ft_live.limit_active,
                ft_live.limit_free_bias.astype(dtype),
                ft_live.limit_compliance.astype(dtype),
                jnp.full((extras.fixed_tendon_limit,), -inf_val, dtype=dtype),
                jnp.full((extras.fixed_tendon_limit,), inf_val, dtype=dtype),
            )
        if self.spatial_tendons is not None:
            st_live = self.spatial_tendons.constraint_rows(
                q_s,
                v_live_raw,
                h,
                sparse_mass,
                activation_margin=self.policy.speculative_margin,
            )
            pos_s, orient_s = self.articulation._poses(q_s)
            _, _, endpoint_inside = self.spatial_tendons._lengths_from_poses(
                pos_s, orient_s
            )
            ok = ok & st_live.finite & (~jnp.any(endpoint_inside))
            append_scalar(
                extras.spatial_tendon_spring,
                st_live.spring_active,
                st_live.spring_free_bias.astype(dtype),
                st_live.spring_compliance.astype(dtype),
                st_live.spring_impulse_lower.astype(dtype),
                st_live.spring_impulse_upper.astype(dtype),
            )
            append_scalar(
                extras.spatial_tendon_limit,
                st_live.limit_active,
                st_live.limit_free_bias.astype(dtype),
                st_live.limit_compliance.astype(dtype),
                jnp.full((extras.spatial_tendon_limit,), -inf_val, dtype=dtype),
                jnp.full((extras.spatial_tendon_limit,), inf_val, dtype=dtype),
            )
        return ok

    def _assemble_substep_extra_constraints(
        self,
        prepared: _TGSPreparedBlocks,
        q_s: Array,
        v_live_raw: Array,
        d6_live: MultiDOFJointLimitRows | None,
        md_vel_live: MultiDOFJointLimitRows | None,
        inputs: _TGSStepInputs,
        sparse_mass: PreparedSparseArticulatedMass,
        active_parts: list[Array],
        bias_parts: list[Array],
        comp_parts: list[Array],
        mu_tors_parts: list[Array],
        lo_parts: list[Array],
        hi_parts: list[Array],
        /,
    ) -> Array:
        """Append live substep stop, drive, friction, multi-DOF, and tendon constraints."""

        dtype = v_live_raw.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        h = inputs.step_dt
        width = self.block_width
        s_cap = self.stop_capacity
        extras = self.extra_counts
        constraints_ok = jnp.asarray(True)

        def append_scalar(
            n: int, active: Array, bias: Array, comp: Array, lo: Array, hi: Array
        ) -> None:
            active_parts.append(active)
            bias_parts.append(bias)
            comp_parts.append(comp)
            mu_tors_parts.append(jnp.zeros((n,), dtype=dtype))
            lo_parts.append(jnp.full((n, width), -inf_val, dtype=dtype).at[:, 0].set(lo))
            hi_parts.append(jnp.full((n, width), inf_val, dtype=dtype).at[:, 0].set(hi))

        if self.stops is not None and s_cap > 0:
            s_gaps = self.stops.gaps(q_s).astype(dtype)
            s_margin = jnp.asarray(self.policy.speculative_margin, dtype=dtype)
            s_active = self.stops.row_valid & (s_gaps <= s_margin)
            append_scalar(
                s_cap,
                s_active,
                jnp.where(s_active, s_gaps / h, zero),
                jnp.zeros((s_cap,), dtype=dtype),
                jnp.full((s_cap,), -inf_val, dtype=dtype),
                jnp.full((s_cap,), inf_val, dtype=dtype),
            )
        if self.drives is not None and extras.drive_box > 0:
            n_d = extras.drive_box
            q_tgt = (
                jnp.zeros((n_d,), dtype=dtype)
                if inputs.drive_q_tgt is None
                else inputs.drive_q_tgt
            )
            v_tgt = (
                jnp.zeros((n_d,), dtype=dtype)
                if inputs.drive_v_tgt is None
                else inputs.drive_v_tgt
            )
            d_rows = self.drives.box_constraint_rows(q_s, v_live_raw, q_tgt, v_tgt, h)
            append_scalar(
                n_d,
                d_rows.valid,
                d_rows.free_bias.astype(dtype),
                d_rows.compliance.astype(dtype),
                d_rows.impulse_lower.astype(dtype),
                d_rows.impulse_upper.astype(dtype),
            )
        if self.joint_friction is not None and extras.friction_box > 0:
            n_f = extras.friction_box
            f_lo, f_hi = self.joint_friction.impulse_bounds(h, prepared.wrenches_0)
            append_scalar(
                n_f,
                jnp.ones((n_f,), dtype=jnp.bool_),
                jnp.zeros((n_f,), dtype=dtype),
                jnp.zeros((n_f,), dtype=dtype),
                f_lo.astype(dtype),
                f_hi.astype(dtype),
            )
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            n_v = extras.velocity_limit
            v_bias = -self.velocity_limits.row_sign.astype(
                dtype
            ) * self.velocity_limits.row_bound.astype(dtype)
            append_scalar(
                n_v,
                self.velocity_limits.row_valid,
                jnp.where(self.velocity_limits.row_valid, v_bias, zero),
                jnp.zeros((n_v,), dtype=dtype),
                jnp.full((n_v,), -inf_val, dtype=dtype),
                jnp.full((n_v,), inf_val, dtype=dtype),
            )
        if d6_live is not None and extras.multidof_limit > 0:
            n_l = extras.multidof_limit
            constraints_ok = constraints_ok & d6_live.finite
            append_scalar(
                n_l,
                d6_live.active_mask,
                jnp.where(d6_live.active_mask, d6_live.gap.astype(dtype) / h, zero),
                jnp.zeros((n_l,), dtype=dtype),
                jnp.full((n_l,), -inf_val, dtype=dtype),
                jnp.full((n_l,), inf_val, dtype=dtype),
            )
        if self.multidof_drives is not None and extras.multidof_drive_box > 0:
            n_md = extras.multidof_drive_box
            md_live = self.multidof_drives.box_constraint_rows(
                q_s,
                v_live_raw,
                h,
                target_orientation=inputs.md_drive_q_tgt,
                target_angular_velocity=inputs.md_drive_v_tgt,
            )
            constraints_ok = constraints_ok & md_live.finite
            append_scalar(
                n_md,
                md_live.valid,
                md_live.free_bias.astype(dtype),
                md_live.compliance.astype(dtype),
                md_live.impulse_lower.astype(dtype),
                md_live.impulse_upper.astype(dtype),
            )
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            n_mf = extras.multidof_friction_box
            mf_lo, mf_hi = self.multidof_friction.impulse_bounds(h, prepared.wrenches_0)
            append_scalar(
                n_mf,
                jnp.ones((n_mf,), dtype=jnp.bool_),
                jnp.zeros((n_mf,), dtype=dtype),
                jnp.zeros((n_mf,), dtype=dtype),
                mf_lo.astype(dtype),
                mf_hi.astype(dtype),
            )
        if md_vel_live is not None and extras.multidof_velocity_limit > 0:
            n_mv = extras.multidof_velocity_limit
            constraints_ok = constraints_ok & md_vel_live.finite
            mv_jv = contract("mn,n->m", md_vel_live.jacobian.astype(dtype), v_live_raw)
            mv_bias = jnp.where(
                md_vel_live.valid,
                md_vel_live.gap.astype(dtype) - mv_jv,
                zero,
            )
            append_scalar(
                n_mv,
                md_vel_live.valid,
                mv_bias,
                jnp.zeros((n_mv,), dtype=dtype),
                jnp.full((n_mv,), -inf_val, dtype=dtype),
                jnp.full((n_mv,), inf_val, dtype=dtype),
            )
        tendon_ok = self._append_substep_tendon_constraints(
            q_s,
            v_live_raw,
            h,
            sparse_mass,
            active_parts,
            bias_parts,
            comp_parts,
            mu_tors_parts,
            lo_parts,
            hi_parts,
        )
        return constraints_ok & tendon_ok

    def _assemble_substep_constraints(
        self,
        rows: ArticulatedRouteGeometry | None,
        prepared: _TGSPreparedBlocks,
        q_s: Array,
        v_live_raw: Array,
        live_rates: Array,
        bounced: Array,
        pending_closing: Array,
        d6_live: MultiDOFJointLimitRows | None,
        md_vel_live: MultiDOFJointLimitRows | None,
        inputs: _TGSStepInputs,
        sparse_mass: PreparedSparseArticulatedMass,
        /,
    ) -> tuple[
        Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
    ]:
        """Compute live substep constraint parameters, bounce state, and validity."""

        dtype = v_live_raw.dtype
        c_cap = self.contact_capacity
        active_parts: list[Array] = []
        bias_parts: list[Array] = []
        comp_parts: list[Array] = []
        mu_tors_parts: list[Array] = []
        lo_parts: list[Array] = []
        hi_parts: list[Array] = []
        sep_c = jnp.zeros((c_cap,), dtype=dtype)
        bounced_now = jnp.zeros((c_cap,), dtype=jnp.bool_)
        pending_next = pending_closing
        v_target_c = jnp.zeros((c_cap,), dtype=dtype)

        if rows is not None and prepared.anchors is not None and c_cap > 0:
            (
                c_act,
                c_bias,
                c_comp,
                c_mu_tors,
                c_lo,
                c_hi,
                sep_c,
                bounced_now,
                pending_next,
                v_target_c,
            ) = self._assemble_substep_contact_constraints(
                rows,
                prepared.anchors,
                q_s,
                live_rates[:c_cap, 0],
                bounced,
                pending_closing,
                inputs.step_dt,
            )
            active_parts.append(c_act)
            bias_parts.append(c_bias)
            comp_parts.append(c_comp)
            mu_tors_parts.append(c_mu_tors)
            lo_parts.append(c_lo)
            hi_parts.append(c_hi)

        constraints_ok = self._assemble_substep_extra_constraints(
            prepared,
            q_s,
            v_live_raw,
            d6_live,
            md_vel_live,
            inputs,
            sparse_mass,
            active_parts,
            bias_parts,
            comp_parts,
            mu_tors_parts,
            lo_parts,
            hi_parts,
        )
        return (
            jnp.concatenate(active_parts),
            jnp.concatenate(bias_parts),
            jnp.concatenate(comp_parts),
            jnp.concatenate(mu_tors_parts),
            jnp.concatenate(lo_parts, axis=0),
            jnp.concatenate(hi_parts, axis=0),
            sep_c,
            bounced_now,
            pending_next,
            v_target_c,
            constraints_ok,
        )

    def _run_whitened_sweep(
        self,
        prepared: _TGSPreparedBlocks,
        rows: ArticulatedRouteGeometry | None,
        free_rates: Array,
        active: Array,
        bias: Array,
        comp: Array,
        mu_tors: Array,
        lo: Array,
        hi: Array,
        warm: Array,
        iterations: int,
        /,
    ) -> tuple[Array, Array]:
        if self.layout is None:
            raise RuntimeError("Whitened TGS sweep requires a prepared layout.")
        dtype = free_rates.dtype
        width = self.block_width
        total = active.shape[0]
        w_rows = prepared.whitened
        c_rows = prepared.constrained
        schedule: PGSStageSchedule | None = None
        match self.policy.pass_order:
            case "contacts-first":
                schedule = None
            case "articulation-contact-last":
                if 0 < self.contact_capacity < total:
                    schedule = PGSStageSchedule.articulation_contact_last(
                        self.contact_capacity, total
                    )
            case unknown:
                assert_never(unknown)
        slab_scale: Array | None = None
        if (
            self.policy.active_slab_policy is not None
            and self.policy.active_slab_policy.enable_dynamic_mass_splitting
            and rows is not None
            and self.contact_capacity > 0
        ):
            left_b = (
                jnp.full((total,), -1, dtype=jnp.int32)
                .at[: self.contact_capacity]
                .set(rows.left_body)
            )
            right_b = (
                jnp.full((total,), -1, dtype=jnp.int32)
                .at[: self.contact_capacity]
                .set(rows.right_body)
            )
            slab_scale = compute_active_slab_scales(
                left_b,
                right_b,
                active,
                max_slabs=self.policy.active_slab_policy.max_slabs,
                body_count=self.articulation.graph.bodies.capacity,
                dtype=dtype,
            )
        law_free = free_rates.at[:, 0].add(bias)
        comp_mat = jnp.zeros((total, width), dtype=dtype).at[:, 0].set(comp)
        symmetric = (
            self.policy.cone_solver.sweep_order == "symmetric-gauss-seidel"
            and schedule is None
        )
        warm_masked = jnp.where(active[:, None], warm, jnp.asarray(0.0, dtype=dtype))
        return pgs_whitened_sweep(
            w_rows.z_values,
            w_rows.z_dofs,
            w_rows.z_mask,
            c_rows.diagonal_blocks if c_rows is not None else w_rows.diagonal_blocks,
            law_free,
            comp_mat,
            prepared.mu_d,
            jnp.zeros((total,), dtype=dtype),
            active,
            warm_masked,
            dof_count=w_rows.dof_count,
            iterations=iterations,
            relaxation=self.policy.cone_solver.relaxation,
            regularization=self.policy.cone_solver.regularization,
            symmetric=symmetric,
            law_kinds=self.layout.law,
            component_mask=self.layout.component_mask,
            box_lower=lo,
            box_upper=hi,
            static_friction=(
                prepared.mu_s if self._has_distinct_static_friction else None
            ),
            torsional_friction=mu_tors if width == 4 else None,
            block_order=None if schedule is None else schedule.block_order,
            slab_scale=slab_scale,
            schur_coupling=None if c_rows is None else c_rows.schur_coupling,
            schur_solved=None if c_rows is None else c_rows.schur_solved,
            local_solver=self.policy.cone_solver.local_solver,
        )

    def _prepare_step_inputs(
        self,
        source: ArticulatedContactSource,
        actuation: ConvertibleToArray,
        gravity: ConvertibleToArray,
        step_size: ConvertibleToArray,
        drive_target_position: ConvertibleToArray | None,
        drive_target_velocity: ConvertibleToArray | None,
        md_drive_q_tgt: ConvertibleToArray | None,
        md_drive_v_tgt: ConvertibleToArray | None,
        motor_voltage: ConvertibleToArray | None,
        motor_current: ConvertibleToArray | None,
        geometry_revision: ConvertibleToArray,
        material_revision: ConvertibleToArray,
        /,
    ) -> _TGSStepInputs:
        dtype = self.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        q0 = jnp.asarray(source.configuration, dtype=dtype)
        w0 = jnp.asarray(source.winding, dtype=jnp.int32)
        v0 = jnp.asarray(source.velocity, dtype=dtype)
        act = jnp.asarray(actuation, dtype=dtype)
        grav = jnp.asarray(gravity, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        geom_rev = jnp.asarray(geometry_revision, dtype=jnp.int64).reshape(())
        mat_rev = jnp.asarray(material_revision, dtype=jnp.int64).reshape(())
        winding_ok = jnp.all(self.coordinates.hinge_mask | (w0 == 0)) & jnp.all(
            jnp.abs(w0) <= self.coordinates.maximum_turns
        )
        input_ok = (
            winding_ok
            & jnp.all(jnp.isfinite(q0))
            & jnp.all(jnp.isfinite(v0))
            & jnp.all(jnp.isfinite(act))
            & jnp.all(jnp.isfinite(grav))
            & jnp.isfinite(dt)
            & (dt > zero)
        )

        def sanitize(val: ConvertibleToArray | None) -> tuple[Array | None, Array]:
            if val is None:
                return None, jnp.asarray(True)
            arr = jnp.asarray(val, dtype=dtype)
            ok = jnp.all(jnp.isfinite(arr))
            return jnp.where(jnp.isfinite(arr), arr, zero), ok

        dq, dq_ok = sanitize(drive_target_position)
        dv, dv_ok = sanitize(drive_target_velocity)
        mq, mq_ok = sanitize(md_drive_q_tgt)
        mv, mv_ok = sanitize(md_drive_v_tgt)
        m_v, mvlt_ok = sanitize(motor_voltage)
        m_c, mcur_ok = sanitize(motor_current)
        input_ok = input_ok & dq_ok & dv_ok & mq_ok & mv_ok & mvlt_ok & mcur_ok
        safe_dt = jnp.where(input_ok, dt, jnp.asarray(1.0, dtype=dtype))
        step_dt = safe_dt / jnp.asarray(self.policy.substeps, dtype=dtype)
        q0_lifted = self.coordinates.lift(q0, LiftedJointCoordinateState(w0))
        return _TGSStepInputs(
            v0,
            act,
            grav,
            dt,
            safe_dt,
            step_dt,
            q0_lifted,
            dq,
            dv,
            mq,
            mv,
            m_v,
            m_c,
            geom_rev,
            mat_rev,
            input_ok,
        )

    def _build_validity_report(
        self,
        max_pen: Array,
        mom_res_energy: Array,
        max_comp_work: Array,
        finite: Array,
        successful: Array,
        /,
    ) -> ValidityReport:
        w_pen = evaluate_regime_watch(_TGS_PENETRATION_WATCH, max_pen)
        w_mom = evaluate_regime_watch(_TGS_MOMENTUM_WATCH, mom_res_energy)
        w_comp = evaluate_regime_watch(_TGS_COMPLEMENTARITY_WATCH, max_comp_work)
        min_margin = jnp.minimum(w_pen.margin, jnp.minimum(w_mom.margin, w_comp.margin))
        reasons = jnp.where(
            finite,
            jnp.asarray(0, dtype=jnp.uint32),
            jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        )
        reasons = jnp.where(successful, reasons, reasons | _TGS_REASON_SOLVER)
        header = AdmissibilityHeader(
            min_margin, reasons, self.step_id, f"{self.step_id}:tgs-evidence"
        )
        return ValidityReport(
            self.step_id,
            (w_pen, w_mom, w_comp),
            header,
            declared_assumptions=(
                "frozen-t0-sparse-articulated-mass-across-substeps",
                "single-broadphase-narrowphase-epoch-per-step",
                "nonlinearly-rotated-1d-contact-anchors",
            ),
            neglected_terms=("intra-step-mass-matrix-relinearization",),
            prepared_checks_passed=True,
        )

    def _update_manifold_state(
        self,
        source_history: ContactManifoldState | None,
        rows_post: ArticulatedRouteGeometry | None,
        q1_lifted: Array,
        contact_impulses: Array,
        contact_active: Array,
        dt: Array,
        v1: Array,
        geom_rev: Array,
        mat_rev: Array,
        /,
    ) -> tuple[ContactManifoldState | None, Array]:
        if rows_post is None or source_history is None:
            return None, jnp.asarray(True)
        dtype = v1.dtype
        obs = _se3_observation(
            self.articulation,
            rows_post,
            q1_lifted,
            geom_rev,
            mat_rev,
            self.catalogue_id,
            self.policy.manifold.frame_transport,
        )
        transition = update_contact_manifold(
            source_history, obs, policy=self.policy.manifold
        )
        rates_1 = self._contact_rates(rows_post, q1_lifted, v1, include_torsional=False)
        slip_vel = jnp.where(
            contact_active[:, None], rates_1[:, 1:3], jnp.asarray(0.0, dtype=dtype)
        )
        branches = jnp.where(
            contact_active,
            jnp.where(
                contact_impulses[:, 0] > 0.0,
                int(ContactConeBranch.STICKING),
                int(ContactConeBranch.SEPARATING),
            ),
            int(ContactConeBranch.UNCLASSIFIED),
        ).astype(jnp.int8)
        recorded = record_contact_response(
            transition.state,
            rows_post.route_keys.astype(jnp.int64),
            contact_impulses[:, :3],
            branches,
            slip_vel,
            step_size=dt,
            valid=contact_active,
        )
        return recorded, transition.successful

    def _certify_final_impulses(
        self,
        prepared: _TGSPreparedBlocks,
        v_base: Array,
        row_op: FunctionLinearOperator,
        p_final: Array,
        active: Array,
        bias: Array,
        comp: Array,
        mu_tors: Array,
        lo: Array,
        hi: Array,
        /,
    ) -> ContactConeCertificate | None:
        if self.layout is None or self.block_count == 0:
            return None
        dtype = self.dtype
        cert_policy = (
            _velocity_certificate_policy(dtype)
            if self.policy.certificate_policy is None
            else self.policy.certificate_policy
        )
        resp: MassWhitenedContactResponse | ConstrainedMassWhitenedContactResponse = (
            ConstrainedMassWhitenedContactResponse(prepared.constrained)
            if prepared.constrained is not None
            else MassWhitenedContactResponse(prepared.whitened)
        )
        comp_mat = (
            jnp.zeros((active.shape[0], self.block_width), dtype=dtype).at[:, 0].set(comp)
        )
        prog = ContactConeProgram(
            resp,
            row_op.mv(v_base),
            comp_mat,
            prepared.mu_d,
            prepared.block_keys,
            active,
            self.layout,
            cert_policy,
            f"{self.step_id}:tgs-certificate",
            static_friction=prepared.mu_s,
            torsional_friction=mu_tors,
            normal_bias=bias,
            box_lower=lo,
            box_upper=hi,
            mechanical_available=prepared.block_avail,
        )
        return certify_contact_cone_impulse(prog, p_final)

    def _init_substep_carry(
        self,
        prepared: _TGSPreparedBlocks,
        inputs: _TGSStepInputs,
        v_start: Array,
        /,
    ) -> _TGSSubstepCarry:
        """Initialize fixed-shape state threaded across TGS micro-steps."""

        dtype = self.dtype
        nv = self.articulation.nv
        width = self.block_width
        m_total = self.block_count
        c_cap = self.contact_capacity
        has_em_dyn = (
            self.electromechanical_motors is not None
            and inputs.motor_voltage is not None
            and inputs.motor_current is not None
        )
        motor_cur_0 = inputs.motor_current if has_em_dyn else None
        motor_ledger_0 = (
            _init_motor_ledger_accum(
                np.dtype(self.electromechanical_motors.inductance.inductance_h.dtype)
            )
            if (has_em_dyn and self.electromechanical_motors is not None)
            else None
        )
        return _TGSSubstepCarry(
            q_lifted=inputs.q0_lifted,
            v=v_start,
            v_free_unconstrained=v_start,
            tau_accum_prev=jnp.zeros((nv,), dtype=dtype),
            dq_accum=jnp.zeros((nv,), dtype=dtype),
            p_accum=jnp.zeros((m_total, width), dtype=dtype),
            p_baked_total=jnp.zeros((m_total, width), dtype=dtype),
            bounced=jnp.zeros((c_cap,), dtype=jnp.bool_),
            pending_closing=jnp.zeros((c_cap,), dtype=dtype),
            motor_current=motor_cur_0,
            motor_ledger=motor_ledger_0,
            last_d6_limits=prepared.d6_limits_0,
            last_md_vel=prepared.md_vel_0,
            last_v_sub_free=v_start,
            last_bounced_now=jnp.zeros((c_cap,), dtype=jnp.bool_),
            last_v_target=jnp.zeros((c_cap,), dtype=dtype),
            last_sep=jnp.zeros((c_cap,), dtype=dtype),
            last_active=jnp.zeros((m_total,), dtype=jnp.bool_),
            last_comp=jnp.zeros((m_total,), dtype=dtype),
            last_mu_tors=jnp.zeros((m_total,), dtype=dtype),
            last_lo=jnp.zeros((m_total, width), dtype=dtype),
            last_hi=jnp.zeros((m_total, width), dtype=dtype),
            last_bias=jnp.zeros((m_total,), dtype=dtype),
            tau_total_ext=jnp.zeros((nv,), dtype=dtype),
            solver_ok=jnp.asarray(True),
        )

    def _solve_substep_constraints(
        self,
        carry: _TGSSubstepCarry,
        v_free_unc_s: Array,
        v_sub_free: Array,
        v_live_raw: Array,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        inv_mass_op: AbstractLinearOperator,
        rows: ArticulatedRouteGeometry | None,
        prepared: _TGSPreparedBlocks,
        row_op: FunctionLinearOperator,
        inputs: _TGSStepInputs,
        /,
    ) -> tuple[
        MultiDOFJointLimitRows | None,
        MultiDOFJointLimitRows | None,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        """Refresh live Jacobians, run one substep PGS sweep, and update baked/accum impulses."""

        dtype = self.dtype
        nv = self.articulation.nv
        c_cap = self.contact_capacity
        extras = self.extra_counts
        zero = jnp.asarray(0.0, dtype=dtype)
        has_bi = bilateral is not None and bilateral.row_count > 0

        d6_live = (
            self.multidof_limits.evaluate(
                carry.q_lifted, margin=self.policy.speculative_margin
            )
            if (self.multidof_limits is not None and extras.multidof_limit > 0)
            else None
        )
        md_vel_live = (
            self.multidof_velocity_limits.evaluate_rows(v_live_raw)
            if (
                self.multidof_velocity_limits is not None
                and extras.multidof_velocity_limit > 0
            )
            else None
        )
        has_live_jacs = d6_live is not None or md_vel_live is not None
        prepared_s = (
            self._refresh_live_prepared_blocks(
                prepared, sparse_mass, bilateral, d6_live, md_vel_live
            )
            if has_live_jacs
            else prepared
        )
        row_op_s = (
            self._row_operator(rows, inputs.q0_lifted, prepared_s)
            if has_live_jacs
            else row_op
        )
        free_rates = row_op_s.mv(v_sub_free)
        live_rates = row_op_s.mv(v_live_raw)
        (
            active,
            bias,
            comp,
            mu_tors,
            lo,
            hi,
            sep_c,
            bounced_now,
            pending_next,
            v_tgt,
            constraints_ok,
        ) = self._assemble_substep_constraints(
            rows,
            prepared_s,
            carry.q_lifted,
            v_live_raw,
            live_rates,
            carry.bounced,
            carry.pending_closing,
            d6_live,
            md_vel_live,
            inputs,
            sparse_mass,
        )
        p_sub, y_sub = self._run_whitened_sweep(
            prepared_s,
            rows,
            free_rates,
            active,
            bias,
            comp,
            mu_tors,
            lo,
            hi,
            carry.p_accum,
            self.policy.substep_pgs_iterations,
        )
        if has_bi:
            v_next = v_sub_free + inv_mass_op.mv(row_op_s.transpose_mv(p_sub))
        else:
            v_next = v_sub_free + sparse_mass.generalized_velocity_delta(y_sub)
        bake_mask = prepared_s.is_baked_mask
        if c_cap > 0:
            bake_mask = bake_mask.at[:c_cap].set(bake_mask[:c_cap] | bounced_now)
        p_bake_sub = jnp.where(bake_mask[:, None], p_sub, zero)
        p_accum_next = jnp.where(bake_mask[:, None], zero, p_sub)
        p_baked_total_next = carry.p_baked_total + p_bake_sub
        tau_bake_sub = row_op_s.transpose_mv(p_bake_sub)
        v_free_unc_next = v_free_unc_s + sparse_mass.apply_inverse(tau_bake_sub)
        tau_accum_next = (
            row_op_s.transpose_mv(p_accum_next)
            if has_bi
            else jnp.zeros((nv,), dtype=dtype)
        )
        bounced_next = carry.bounced | bounced_now
        solve_ok = (
            constraints_ok
            & prepared_s.evals_ok
            & jnp.all(jnp.isfinite(p_sub))
            & jnp.all(jnp.isfinite(v_next))
        )
        return (
            d6_live,
            md_vel_live,
            p_accum_next,
            p_baked_total_next,
            v_free_unc_next,
            tau_accum_next,
            bounced_next,
            pending_next,
            v_next,
            bounced_now,
            v_tgt,
            sep_c,
            active,
            comp,
            mu_tors,
            lo,
            hi,
            bias,
            solve_ok,
        )

    def _execute_one_substep(
        self,
        idx: Array,
        carry: _TGSSubstepCarry,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        inv_mass_op: AbstractLinearOperator,
        rows: ArticulatedRouteGeometry | None,
        prepared: _TGSPreparedBlocks,
        row_op: FunctionLinearOperator | None,
        inputs: _TGSStepInputs,
        a_grav_coriolis: Array,
        /,
    ) -> _TGSSubstepCarry:
        """Advance one TGS micro-step with single-projection bilateral coupling."""

        dtype = self.dtype
        nv = self.articulation.nv
        m_total = self.block_count
        h = inputs.step_dt
        has_bi = bilateral is not None and bilateral.row_count > 0

        effort_live, eff_ok, motor_cur_next, sub_ledger = self._substep_live_effort(
            carry.q_lifted, carry.v, carry.motor_current, inputs
        )
        ledger_next = (
            _update_motor_ledger_accum(carry.motor_ledger, sub_ledger, idx)
            if (carry.motor_ledger is not None and sub_ledger is not None)
            else carry.motor_ledger
        )
        dv_live = sparse_mass.apply_inverse(h * effort_live)
        dv_grav = (
            h * a_grav_coriolis
            if self.policy.per_substep_external_forces
            else jnp.zeros((nv,), dtype=dtype)
        )
        v_free_unc_s = carry.v_free_unconstrained + dv_grav + dv_live
        if has_bi and bilateral is not None:
            bi_free = recover_bilateral_impulses(
                bilateral, v_free_unc_s, jnp.zeros((nv,), dtype=dtype)
            )
            v_sub_free = bi_free.post_velocity
            v_live_raw = v_sub_free + inv_mass_op.mv(carry.tau_accum_prev)
            bi_ok = bi_free.successful
        else:
            v_sub_free = v_free_unc_s
            v_live_raw = carry.v + dv_grav + dv_live
            bi_ok = jnp.asarray(True)

        if row_op is not None and m_total > 0:
            (
                d6_live,
                md_vel_live,
                p_accum_next,
                p_baked_total_next,
                v_free_unc_next,
                tau_accum_next,
                bounced_next,
                pending_next,
                v_next,
                bounced_now,
                v_tgt,
                sep_c,
                active,
                comp,
                mu_tors,
                lo,
                hi,
                bias,
                solve_ok,
            ) = self._solve_substep_constraints(
                carry,
                v_free_unc_s,
                v_sub_free,
                v_live_raw,
                sparse_mass,
                bilateral,
                inv_mass_op,
                rows,
                prepared,
                row_op,
                inputs,
            )
            sub_ok = eff_ok & bi_ok & solve_ok
        else:
            d6_live = carry.last_d6_limits
            md_vel_live = carry.last_md_vel
            p_accum_next = carry.p_accum
            p_baked_total_next = carry.p_baked_total
            v_free_unc_next = v_free_unc_s
            tau_accum_next = carry.tau_accum_prev
            bounced_next = carry.bounced
            pending_next = carry.pending_closing
            v_next = v_sub_free
            bounced_now = carry.last_bounced_now
            v_tgt = carry.last_v_target
            sep_c = carry.last_sep
            active = carry.last_active
            comp = carry.last_comp
            mu_tors = carry.last_mu_tors
            lo = carry.last_lo
            hi = carry.last_hi
            bias = carry.last_bias
            sub_ok = eff_ok & bi_ok & jnp.all(jnp.isfinite(v_next))

        q_next = self._advance_lifted(carry.q_lifted, v_next, h)
        dq_next = carry.dq_accum + h * v_next
        tau_ext_next = carry.tau_total_ext + h * effort_live
        return _TGSSubstepCarry(
            q_lifted=q_next,
            v=v_next,
            v_free_unconstrained=v_free_unc_next,
            tau_accum_prev=tau_accum_next,
            dq_accum=dq_next,
            p_accum=p_accum_next,
            p_baked_total=p_baked_total_next,
            bounced=bounced_next,
            pending_closing=pending_next,
            motor_current=motor_cur_next,
            motor_ledger=ledger_next,
            last_d6_limits=d6_live,
            last_md_vel=md_vel_live,
            last_v_sub_free=v_sub_free,
            last_bounced_now=bounced_now,
            last_v_target=v_tgt,
            last_sep=sep_c,
            last_active=active,
            last_comp=comp,
            last_mu_tors=mu_tors,
            last_lo=lo,
            last_hi=hi,
            last_bias=bias,
            tau_total_ext=tau_ext_next,
            solver_ok=carry.solver_ok & sub_ok,
        )

    def _run_post_substep_velocity_iterations(
        self,
        final_carry: _TGSSubstepCarry,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        inv_mass_op: AbstractLinearOperator,
        rows: ArticulatedRouteGeometry | None,
        prepared: _TGSPreparedBlocks,
        row_op: FunctionLinearOperator | None,
        inputs: _TGSStepInputs,
        /,
    ) -> tuple[
        _TGSPreparedBlocks,
        FunctionLinearOperator | None,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        """Run unbiased post-substep velocity sweeps keeping springs and bounces frozen."""

        dtype = self.dtype
        nv = self.articulation.nv
        m_total = self.block_count
        c_cap = self.contact_capacity
        zero = jnp.asarray(0.0, dtype=dtype)
        h = inputs.step_dt
        has_bi = bilateral is not None and bilateral.row_count > 0

        has_live_jacs = (
            final_carry.last_d6_limits is not None
            and self.extra_counts.multidof_limit > 0
        ) or (
            final_carry.last_md_vel is not None
            and self.extra_counts.multidof_velocity_limit > 0
        )
        prepared_final = (
            self._refresh_live_prepared_blocks(
                prepared,
                sparse_mass,
                bilateral,
                final_carry.last_d6_limits,
                final_carry.last_md_vel,
            )
            if has_live_jacs
            else prepared
        )
        row_op_final = (
            self._row_operator(rows, inputs.q0_lifted, prepared_final)
            if (has_live_jacs and m_total > 0)
            else row_op
        )

        # Freeze any residual impulse accumulated on bounced contacts into the base
        # velocity so post-substep velocity iterations never snap bounced velocities back.
        if c_cap > 0 and row_op_final is not None:
            bounced_full = (
                jnp.zeros((m_total,), dtype=jnp.bool_).at[:c_cap].set(final_carry.bounced)
            )
            p_bounced_extra = jnp.where(bounced_full[:, None], final_carry.p_accum, zero)
            p_baked_all = final_carry.p_baked_total + p_bounced_extra
            p_warm_vel = jnp.where(bounced_full[:, None], zero, final_carry.p_accum)
            v_unc_cert_base = (
                final_carry.v_free_unconstrained
                + sparse_mass.apply_inverse(row_op_final.transpose_mv(p_bounced_extra))
            )
        else:
            p_baked_all = final_carry.p_baked_total
            p_warm_vel = final_carry.p_accum
            v_unc_cert_base = final_carry.v_free_unconstrained

        if has_bi and bilateral is not None:
            bi_cert = recover_bilateral_impulses(
                bilateral, v_unc_cert_base, jnp.zeros((nv,), dtype=dtype)
            )
            cert_base = bi_cert.post_velocity
            vel_iter_ok = bi_cert.successful
        else:
            cert_base = v_unc_cert_base
            vel_iter_ok = jnp.asarray(True)

        v_final = final_carry.v
        p_vel_final = p_warm_vel
        p_total_final = p_baked_all + p_warm_vel
        cert_active = final_carry.last_active & (~prepared_final.is_baked_mask)
        if c_cap > 0:
            cert_active = cert_active.at[:c_cap].set(
                cert_active[:c_cap] & (~final_carry.bounced)
            )
        cert_bias = final_carry.last_bias
        if (
            self.policy.velocity_iterations > 0
            and row_op_final is not None
            and m_total > 0
        ):
            pos_unbiased = jnp.maximum(final_carry.last_bias, zero)
            cert_bias = jnp.where(
                cert_active,
                jnp.where(
                    prepared_final.is_vel_limit_mask, final_carry.last_bias, pos_unbiased
                ),
                zero,
            )
            if c_cap > 0:
                c_unbiased = jnp.maximum(final_carry.last_sep, zero) / h
                cert_bias = cert_bias.at[:c_cap].set(
                    jnp.where(cert_active[:c_cap], c_unbiased, zero)
                )
            vel_rates = row_op_final.mv(cert_base)
            p_vel, y_vel = self._run_whitened_sweep(
                prepared_final,
                rows,
                vel_rates,
                cert_active,
                cert_bias,
                final_carry.last_comp,
                final_carry.last_mu_tors,
                final_carry.last_lo,
                final_carry.last_hi,
                p_warm_vel,
                self.policy.velocity_iterations,
            )
            if has_bi:
                v_final = cert_base + inv_mass_op.mv(row_op_final.transpose_mv(p_vel))
            else:
                v_final = cert_base + sparse_mass.generalized_velocity_delta(y_vel)
            p_vel_final = p_vel
            p_total_final = p_baked_all + p_vel
            vel_iter_ok = (
                vel_iter_ok
                & prepared_final.evals_ok
                & jnp.all(jnp.isfinite(p_vel))
                & jnp.all(jnp.isfinite(v_final))
            )
        return (
            prepared_final,
            row_op_final,
            v_final,
            p_vel_final,
            p_total_final,
            cert_base,
            cert_active,
            cert_bias,
            vel_iter_ok,
        )

    def _run_tgs_substeps(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        inv_mass_op: AbstractLinearOperator,
        rows: ArticulatedRouteGeometry | None,
        prepared: _TGSPreparedBlocks,
        row_op: FunctionLinearOperator | None,
        inputs: _TGSStepInputs,
        a_grav_coriolis: Array,
        v_start: Array,
        /,
    ) -> tuple[
        _TGSSubstepCarry,
        _TGSPreparedBlocks,
        FunctionLinearOperator | None,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        """Run ``substeps`` position micro-steps and ``velocity_iterations`` unbiased sweeps."""

        def substep_body(idx: Array, carry: _TGSSubstepCarry) -> _TGSSubstepCarry:
            return self._execute_one_substep(
                idx,
                carry,
                sparse_mass,
                bilateral,
                inv_mass_op,
                rows,
                prepared,
                row_op,
                inputs,
                a_grav_coriolis,
            )

        carry0 = self._init_substep_carry(prepared, inputs, v_start)
        n_sub = self.policy.substeps
        if self.policy.checkpoint_substeps:

            def scan_body(
                carry: _TGSSubstepCarry, idx: Array
            ) -> tuple[_TGSSubstepCarry, None]:
                return substep_body(idx, carry), None

            final_carry, _ = checkpointed_scan(
                scan_body,
                carry0,
                jnp.arange(n_sub, dtype=jnp.int32),
                length=n_sub,
                mode="step",
            )
        else:
            final_carry = jax.lax.fori_loop(0, n_sub, substep_body, carry0)

        (
            prepared_final,
            row_op_final,
            v_final,
            p_vel_final,
            p_total_final,
            cert_base,
            cert_active,
            cert_bias,
            vel_iter_ok,
        ) = self._run_post_substep_velocity_iterations(
            final_carry,
            sparse_mass,
            bilateral,
            inv_mass_op,
            rows,
            prepared,
            row_op,
            inputs,
        )
        return (
            final_carry,
            prepared_final,
            row_op_final,
            v_final,
            p_vel_final,
            p_total_final,
            cert_base,
            cert_active,
            cert_bias,
            vel_iter_ok,
        )

    def _prepare_step_dynamics_and_search(
        self,
        source: ArticulatedContactSource,
        inputs: _TGSStepInputs,
        /,
    ) -> tuple[
        Array,
        Array,
        Array,
        PreparedSparseArticulatedMass,
        Array,
        PreparedBilateralConstraints | None,
        Array,
        AbstractLinearOperator,
        ArticulatedRouteGeometry | None,
        ContactCandidateEpoch | None,
        ContactCapacityWatermarks | None,
        Array | None,
        Array,
        Array,
        Array,
        Array,
    ]:
        """Prepare free dynamics, frozen ``t_0`` sparse mass/bilateral, and contact epoch."""

        dtype = self.dtype
        nv = self.articulation.nv
        diag_aug, has_diag = self._substep_diagonal_augmentation(inputs)
        dyn_grav = reduced_forward_dynamics(
            self.articulation,
            inputs.q0_lifted,
            inputs.v0,
            jnp.zeros((nv,), dtype=dtype),
            inputs.grav,
            diagonal_augmentation=diag_aug if has_diag else None,
            residual_tolerance=self.policy.smooth.inverse_forward_tolerance,
        )
        _, v_grav_step, gyro_ok = _advance_reduced_step_state(
            self.articulation,
            inputs.q0_lifted,
            inputs.v0,
            dyn_grav,
            diag_aug,
            has_diag,
            inputs.safe_dt,
            self.policy.gyroscopic_mode,
        )
        a_grav_coriolis = (v_grav_step - inputs.v0) / inputs.safe_dt
        free_ok = dyn_grav.successful & gyro_ok & jnp.all(jnp.isfinite(a_grav_coriolis))

        sparse_mass = prepare_sparse_articulated_mass(
            self.articulation,
            inputs.q0_lifted,
            diagonal_augmentation=diag_aug,
            topology=self.sparse_topology,
        )
        mass_ok = sparse_mass.successful
        bilateral: PreparedBilateralConstraints | None = None
        bilateral_ok = jnp.asarray(True)
        inv_mass_op: AbstractLinearOperator = sparse_mass.inverse_mass_operator
        if self.loop_graph is not None or self.mimics is not None:
            bilateral = prepare_bilateral_constraints(
                self.articulation,
                sparse_mass,
                inputs.q0_lifted,
                inputs.v0,
                inputs.safe_dt,
                loop_graph=self.loop_graph,
                mimics=self.mimics,
                policy=self.policy.bilateral_policy,
                loop_row_indices=self.loop_row_indices,
            )
            bilateral_ok = bilateral.successful
            if bilateral.row_count > 0:
                inv_mass_op = bilateral.constrained_inverse_mass_operator

        eff_0, eff0_ok, _, _ = self._substep_live_effort(
            inputs.q0_lifted, inputs.v0, inputs.motor_current, inputs
        )
        v_pred = v_grav_step + sparse_mass.apply_inverse(inputs.safe_dt * eff_0)
        rows: ArticulatedRouteGeometry | None = None
        epoch: ContactCandidateEpoch | None = None
        watermarks: ContactCapacityWatermarks | None = None
        search_ok = jnp.asarray(True)
        narrow_ok = jnp.asarray(True)
        warm_history_ok = jnp.asarray(True)
        body_inflation: Array | None = None
        if self.geometry is not None and self.scene is not None:
            if self.policy.enable_speculative_ccd:
                body_inflation = _speculative_body_inflation(
                    self.articulation,
                    self.body_bound_radii,
                    inputs.q0_lifted,
                    v_pred,
                    inputs.safe_dt,
                    self.policy.speculative_margin,
                    self.policy.speculative_angular_factor,
                )
            traj = _scene_participant(self.scene).trajectory(
                inputs.q0_lifted, v_pred, inputs.safe_dt, revision=inputs.geom_rev
            )
            epoch, watermarks = self._search(traj, body_inflation)
            search_ok = (
                epoch.successful
                & ~watermarks.any_overflow
                & ~watermarks.traversal_exhausted
            )
            rows = self.route_geometry(epoch, inputs.q0_lifted)
            narrow_ok = rows.finite & ~jnp.any(rows.failed)
            if source.contact_history is not None:
                warm_obs = _se3_observation(
                    self.articulation,
                    rows,
                    inputs.q0_lifted,
                    inputs.geom_rev,
                    inputs.mat_rev,
                    self.catalogue_id,
                    self.policy.manifold.frame_transport,
                )
                warm_tr = update_contact_manifold(
                    source.contact_history, warm_obs, policy=self.policy.manifold
                )
                warm_history_ok = warm_tr.successful
        return (
            dyn_grav.acceleration,
            a_grav_coriolis,
            free_ok,
            sparse_mass,
            mass_ok,
            bilateral,
            bilateral_ok,
            inv_mass_op,
            rows,
            epoch,
            watermarks,
            body_inflation,
            eff0_ok,
            search_ok,
            narrow_ok,
            warm_history_ok,
        )

    def _compute_step_diagnostics(
        self,
        rows: ArticulatedRouteGeometry | None,
        rows_post: ArticulatedRouteGeometry | None,
        inputs: _TGSStepInputs,
        sparse_mass: PreparedSparseArticulatedMass,
        final_carry: _TGSSubstepCarry,
        q1_lifted: Array,
        v1: Array,
        a_grav_coriolis: Array,
        tau_full: Array,
        contact_imp: Array,
        contact_active: Array,
        stop_imp: Array,
        stop_active: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Compute penetration, complementarity, momentum residual, and energy diagnostics."""

        dtype = self.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        width = self.block_width
        max_pen = zero
        max_comp_work = zero
        pos_contact_work = zero
        if rows is not None and rows_post is not None:
            c_pen = jnp.where(rows_post.valid, jnp.maximum(-rows_post.gap, zero), zero)
            max_pen = jnp.maximum(max_pen, jnp.max(c_pen, initial=zero))
            rates_1 = self._contact_rates(
                rows, inputs.q0_lifted, v1, include_torsional=(width == 4)
            )
            c_comp_w = jnp.where(
                contact_active, jnp.abs(contact_imp[:, 0] * rates_1[:, 0]), zero
            )
            max_comp_work = jnp.maximum(max_comp_work, jnp.max(c_comp_w, initial=zero))
            c_signed = jnp.sum(contact_imp * rates_1, axis=-1)
            pos_contact_work = pos_contact_work + jnp.sum(
                jnp.where(contact_active, jnp.maximum(c_signed, zero), zero)
            )
        if self.stops is not None:
            s_post = self.stops.gaps(q1_lifted).astype(dtype)
            s_pen = jnp.where(self.stops.row_valid, jnp.maximum(-s_post, zero), zero)
            max_pen = jnp.maximum(max_pen, jnp.max(s_pen, initial=zero))
            s_rates = self.stops.row_velocity(v1).astype(dtype)
            s_signed = stop_imp * s_rates
            max_comp_work = jnp.maximum(
                max_comp_work,
                jnp.max(jnp.where(stop_active, jnp.abs(s_signed), zero), initial=zero),
            )
            pos_contact_work = pos_contact_work + jnp.sum(
                jnp.where(stop_active, jnp.maximum(s_signed, zero), zero)
            )
        dv_expected = inputs.safe_dt * a_grav_coriolis + sparse_mass.apply_inverse(
            final_carry.tau_total_ext
        )
        r_mom = sparse_mass.apply_mass((v1 - inputs.v0) - dv_expected) - tau_full
        mom_res_energy = jnp.maximum(
            half * jnp.vdot(r_mom, sparse_mass.apply_inverse(r_mom)).real, zero
        )
        e0 = reduced_energy(self.articulation, inputs.q0_lifted, inputs.v0, inputs.grav)
        e1 = reduced_energy(self.articulation, q1_lifted, v1, inputs.grav)
        source_work = jnp.vdot(final_carry.tau_total_ext, v1).real
        energy_defect = e1.total - e0.total - source_work
        diag_finite = (
            jnp.isfinite(max_pen)
            & jnp.isfinite(max_comp_work)
            & jnp.isfinite(pos_contact_work)
            & jnp.isfinite(mom_res_energy)
            & jnp.isfinite(energy_defect)
            & e0.finite
            & e1.finite
        )
        return (
            max_pen,
            max_comp_work,
            pos_contact_work,
            mom_res_energy,
            energy_defect,
            diag_finite,
        )

    def _recover_bilateral_and_post_geometry(
        self,
        source: ArticulatedContactSource,
        inputs: _TGSStepInputs,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        epoch: ContactCandidateEpoch | None,
        prepared_final: _TGSPreparedBlocks,
        row_op_final: FunctionLinearOperator | None,
        final_carry: _TGSSubstepCarry,
        v1: Array,
        p_last: Array,
        p_total: Array,
        cert_base: Array,
        cert_active: Array,
        cert_bias: Array,
        a_grav_coriolis: Array,
        /,
    ) -> tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        ArticulatedRouteGeometry | None,
        Array,
        Array,
        Array,
        Array,
        Array,
        ContactManifoldState | None,
        Array,
        ContactConeCertificate | None,
    ]:
        """Recover bilateral impulses, refresh post-step route geometry, and certify."""

        dtype = self.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        nv = self.articulation.nv
        width = self.block_width
        c_cap = self.contact_capacity
        s_cap = self.stop_capacity
        q1_lifted = final_carry.q_lifted

        tau_constraint_total = (
            row_op_final.transpose_mv(p_total)
            if row_op_final is not None
            else jnp.zeros((nv,), dtype=dtype)
        )
        bilateral_imp = jnp.zeros((0,), dtype=dtype)
        bilateral_res = zero
        bilateral_work = zero
        bilateral_rec_ok = jnp.asarray(True)
        tau_full = tau_constraint_total
        if bilateral is not None and bilateral.row_count > 0:
            v_unconstrained = (
                inputs.v0
                + inputs.safe_dt * a_grav_coriolis
                + sparse_mass.apply_inverse(final_carry.tau_total_ext)
            )
            bi_rec = recover_bilateral_impulses(
                bilateral, v_unconstrained, tau_constraint_total
            )
            bilateral_imp = bi_rec.impulses
            bilateral_res = bi_rec.constraint_residual
            bilateral_work = bi_rec.bilateral_work
            bilateral_rec_ok = bi_rec.successful
            tau_full = tau_constraint_total + contract(
                "mn,m->n", bilateral.jacobian, bilateral_imp
            )

        rows_post: ArticulatedRouteGeometry | None = None
        post_narrow_ok = jnp.asarray(True)
        if rows is not None and epoch is not None:
            rows_post = self.route_geometry(epoch, q1_lifted)
            post_narrow_ok = rows_post.finite & ~jnp.any(rows_post.failed)

        contact_imp = p_total[:c_cap] if c_cap > 0 else jnp.zeros((0, width), dtype=dtype)
        stop_imp = (
            p_total[c_cap : c_cap + s_cap, 0]
            if s_cap > 0
            else jnp.zeros((0,), dtype=dtype)
        )
        contact_active = (
            final_carry.last_active[:c_cap]
            if c_cap > 0
            else jnp.zeros((0,), dtype=jnp.bool_)
        )
        stop_active = (
            final_carry.last_active[c_cap : c_cap + s_cap]
            if s_cap > 0
            else jnp.zeros((0,), dtype=jnp.bool_)
        )
        next_history, post_hist_ok = self._update_manifold_state(
            source.contact_history,
            rows_post,
            q1_lifted,
            contact_imp,
            contact_active,
            inputs.safe_dt,
            v1,
            inputs.geom_rev,
            inputs.mat_rev,
        )
        cert: ContactConeCertificate | None = None
        if row_op_final is not None and self.block_count > 0:
            cert = self._certify_final_impulses(
                prepared_final,
                cert_base,
                row_op_final,
                p_last,
                cert_active,
                cert_bias,
                final_carry.last_comp,
                final_carry.last_mu_tors,
                final_carry.last_lo,
                final_carry.last_hi,
            )
        return (
            tau_full,
            bilateral_imp,
            bilateral_res,
            bilateral_work,
            bilateral_rec_ok,
            rows_post,
            post_narrow_ok,
            contact_imp,
            stop_imp,
            contact_active,
            stop_active,
            next_history,
            post_hist_ok,
            cert,
        )

    def _finalize_step_result(
        self,
        source: ArticulatedContactSource,
        inputs: _TGSStepInputs,
        sparse_mass: PreparedSparseArticulatedMass,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        epoch: ContactCandidateEpoch | None,
        watermarks: ContactCapacityWatermarks | None,
        prepared_final: _TGSPreparedBlocks,
        row_op_final: FunctionLinearOperator | None,
        final_carry: _TGSSubstepCarry,
        v1: Array,
        p_last: Array,
        p_total: Array,
        cert_base: Array,
        cert_active: Array,
        cert_bias: Array,
        a_grav_coriolis: Array,
        stage_flags: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
        /,
    ) -> TGSArticulatedStepResult:
        """Assemble diagnostics, evidence, status, and atomic rollback result."""

        (
            eff0_ok,
            free_ok,
            mass_ok,
            bilateral_ok,
            search_ok,
            narrow_ok,
            warm_history_ok,
            vel_iter_ok,
        ) = stage_flags
        q1_lifted = final_carry.q_lifted
        q1_principal, w1_state, split_valid = self.coordinates.split(q1_lifted)
        (
            tau_full,
            bilateral_imp,
            bilateral_res,
            bilateral_work,
            bilateral_rec_ok,
            rows_post,
            post_narrow_ok,
            contact_imp,
            stop_imp,
            contact_active,
            stop_active,
            next_history,
            post_hist_ok,
            cert,
        ) = self._recover_bilateral_and_post_geometry(
            source,
            inputs,
            sparse_mass,
            bilateral,
            rows,
            epoch,
            prepared_final,
            row_op_final,
            final_carry,
            v1,
            p_last,
            p_total,
            cert_base,
            cert_active,
            cert_bias,
            a_grav_coriolis,
        )
        narrow_ok = narrow_ok & post_narrow_ok
        (
            max_pen,
            max_comp_work,
            pos_contact_work,
            mom_res_energy,
            energy_defect,
            diag_finite,
        ) = self._compute_step_diagnostics(
            rows,
            rows_post,
            inputs,
            sparse_mass,
            final_carry,
            q1_lifted,
            v1,
            a_grav_coriolis,
            tau_full,
            contact_imp,
            contact_active,
            stop_imp,
            stop_active,
        )
        motor_ledger: ElectromechanicalMotorLedger | None = None
        em_final_ok = jnp.asarray(True)
        em_finite = jnp.asarray(True)
        if final_carry.motor_current is not None and final_carry.motor_ledger is not None:
            motor_ledger = _finalize_motor_ledger(
                final_carry.motor_ledger, inputs.safe_dt, self.policy.substeps
            )
            em_finite = (
                jnp.all(jnp.isfinite(final_carry.motor_current)) & motor_ledger.finite
            )
            em_final_ok = em_finite & motor_ledger.successful

        mat_ok = jnp.all(~final_carry.last_active | prepared_final.block_avail)
        out_finite = (
            jnp.all(jnp.isfinite(q1_principal))
            & jnp.all(jnp.isfinite(v1))
            & diag_finite
            & em_finite
        )
        status = _first_tgs_failure(
            (
                (inputs.input_ok & eff0_ok, TGSArticulatedStepStatus.INVALID_INPUT),
                (free_ok, TGSArticulatedStepStatus.FREE_DYNAMICS_FAILED),
                (mass_ok, TGSArticulatedStepStatus.MASS_RESPONSE_FAILED),
                (
                    bilateral_ok & bilateral_rec_ok,
                    TGSArticulatedStepStatus.BILATERAL_FAILED,
                ),
                (search_ok, TGSArticulatedStepStatus.SEARCH_INCOMPLETE),
                (narrow_ok, TGSArticulatedStepStatus.NARROW_PHASE_FAILED),
                (
                    prepared_final.evals_ok
                    & final_carry.solver_ok
                    & vel_iter_ok
                    & em_final_ok
                    & mat_ok,
                    TGSArticulatedStepStatus.SOLVER_FAILED,
                ),
                (
                    warm_history_ok & post_hist_ok,
                    TGSArticulatedStepStatus.HISTORY_FAILED,
                ),
                (out_finite & split_valid, TGSArticulatedStepStatus.NONFINITE_OUTPUT),
            )
        )
        successful = status == int(TGSArticulatedStepStatus.SUCCESS)
        validity = self._build_validity_report(
            max_pen, mom_res_energy, max_comp_work, out_finite, successful
        )
        stop_branches = jnp.where(
            stop_active,
            jnp.where(
                stop_imp > 0.0,
                int(ContactConeBranch.NORMAL_ACTIVE),
                int(ContactConeBranch.SEPARATING),
            ),
            int(ContactConeBranch.UNCLASSIFIED),
        ).astype(jnp.int8)
        candidate = ArticulatedContactSource(
            q1_principal,
            w1_state.winding,
            v1,
            next_history,
            stop_imp,
            stop_branches,
        )
        accepted = jax.tree.map(
            lambda new, old: (
                None if (new is None or old is None) else jnp.where(successful, new, old)
            ),
            candidate,
            source,
            is_leaf=lambda x: x is None,
        )
        accepted_motor_currents = (
            None
            if (final_carry.motor_current is None or inputs.motor_current is None)
            else jnp.where(successful, final_carry.motor_current, inputs.motor_current)
        )
        evidence = TGSStepEvidence(
            maximum_penetration=max_pen,
            maximum_complementarity_work=max_comp_work,
            positive_contact_work=pos_contact_work,
            momentum_residual_energy=mom_res_energy,
            energy_defect=energy_defect,
            bilateral_constraint_residual=bilateral_res,
            bilateral_work=bilateral_work,
            active_contact_count=jnp.sum(contact_active.astype(jnp.int32)),
            active_stop_count=jnp.sum(stop_active.astype(jnp.int32)),
            substeps_executed=jnp.asarray(self.policy.substeps, dtype=jnp.int32),
            velocity_iterations_executed=jnp.asarray(
                self.policy.velocity_iterations, dtype=jnp.int32
            ),
            certificate=cert,
            validity=validity,
            peak_watermarks=watermarks,
            finite=out_finite,
            successful=successful,
            status=status,
        )
        return TGSArticulatedStepResult(
            source=source,
            candidate=candidate,
            accepted=accepted,
            requested_duration=inputs.dt,
            evidence=evidence,
            contact_impulses=jnp.where(
                successful, contact_imp, jnp.zeros_like(contact_imp)
            ),
            stop_impulses=jnp.where(successful, stop_imp, jnp.zeros_like(stop_imp)),
            bilateral_impulses=jnp.where(
                successful, bilateral_imp, jnp.zeros_like(bilateral_imp)
            ),
            successful=successful,
            status=status,
            motor_currents=accepted_motor_currents,
            motor_ledger=motor_ledger,
        )

    def step(
        self,
        source: ArticulatedContactSource,
        actuation: ConvertibleToArray,
        gravity: ConvertibleToArray,
        step_size: ConvertibleToArray,
        /,
        *,
        drive_target_position: ConvertibleToArray | None = None,
        drive_target_velocity: ConvertibleToArray | None = None,
        multidof_drive_target_orientation: ConvertibleToArray | None = None,
        multidof_drive_target_angular_velocity: ConvertibleToArray | None = None,
        motor_voltage: ConvertibleToArray | None = None,
        motor_current: ConvertibleToArray | None = None,
        geometry_revision: ConvertibleToArray = 0,
        material_revision: ConvertibleToArray = 0,
    ) -> TGSArticulatedStepResult:
        """Execute one Temporal Gauss-Seidel step with atomic rollback on failure."""

        inputs = self._prepare_step_inputs(
            source,
            actuation,
            gravity,
            step_size,
            drive_target_position,
            drive_target_velocity,
            multidof_drive_target_orientation,
            multidof_drive_target_angular_velocity,
            motor_voltage,
            motor_current,
            geometry_revision,
            material_revision,
        )
        (
            a0_grav,
            a_grav_coriolis,
            free_ok,
            sparse_mass,
            mass_ok,
            bilateral,
            bilateral_ok,
            inv_mass_op,
            rows,
            epoch,
            watermarks,
            body_inflation,
            eff0_ok,
            search_ok,
            narrow_ok,
            warm_history_ok,
        ) = self._prepare_step_dynamics_and_search(source, inputs)

        prepared = self._prepare_t0_blocks(
            sparse_mass, bilateral, rows, inputs, a0_grav, body_inflation
        )
        row_op = (
            self._row_operator(rows, inputs.q0_lifted, prepared)
            if self.block_count > 0
            else None
        )
        v_loop_start = (
            inputs.v0
            if self.policy.per_substep_external_forces
            else (inputs.v0 + inputs.safe_dt * a_grav_coriolis)
        )
        (
            final_carry,
            prepared_final,
            row_op_final,
            v1,
            p_last,
            p_total,
            cert_base,
            cert_active,
            cert_bias,
            vel_iter_ok,
        ) = self._run_tgs_substeps(
            sparse_mass,
            bilateral,
            inv_mass_op,
            rows,
            prepared,
            row_op,
            inputs,
            a_grav_coriolis,
            v_loop_start,
        )
        return self._finalize_step_result(
            source,
            inputs,
            sparse_mass,
            bilateral,
            rows,
            epoch,
            watermarks,
            prepared_final,
            row_op_final,
            final_carry,
            v1,
            p_last,
            p_total,
            cert_base,
            cert_active,
            cert_bias,
            a_grav_coriolis,
            (
                eff0_ok,
                free_ok,
                mass_ok,
                bilateral_ok,
                search_ok,
                narrow_ok,
                warm_history_ok,
                vel_iter_ok,
            ),
        )


__all__ = [
    "ArticulatedPassOrder",
    "PreparedTGSArticulatedStep",
    "TGSArticulatedStepResult",
    "TGSArticulatedStepStatus",
    "TGSStepEvidence",
    "TemporalGaussSeidelPolicy",
]
