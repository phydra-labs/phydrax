#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Opt-in velocity-level articulated contact step with split impulses and PGS.

Provides :class:`VelocityLevelArticulatedStepPolicy` and
:class:`PreparedVelocityArticulatedStep` as a fixed-iteration, single-pass,
differentiable fast step distinct from the certified position-level
:class:`~phydrax.applications.contact._articulated_step.PreparedArticulatedContactStep`:

* Prepares ``M̃_0 = M(q_0) + diag(d)`` once per step (fill-free sparse Cholesky
  ``L, L⁻¹`` or block ABA) with optional bilateral Schur pre-elimination
  ``M_c⁻¹`` for closed loops and mimic couplings.
* Computes a gyroscopically stable free-velocity predictor (explicit, Cayley,
  or symplectic) with armature, implicit viscous damping, and implicit PD
  drives folded directly into ``diag(d)``.
* Runs one broad-phase contact epoch with optional speculative margin
  (``0 < gap <= speculative_margin``), restitution velocity threshold gating,
  speed-aware joint limits, and optional pooled-normal 2-anchor coplanar
  friction patches (strictly preserving every individual normal contact row).
* Resolves velocities with matrix-free block PGS (routing pure contact scenes
  through the world-batched Mosaic GPU whitened-PGS primitive
  :func:`~phydrax.applications.contact._pgs_mosaic.pgs_whitened_sweep`) and
  resolves residual penetration via a separate split-impulse position pass so
  position pushout injects zero artificial bounce energy into ``v_1``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from phydrax.ein import contract

from ..._admissibility import safe_norm
from ..._fingerprint import canonical_fingerprint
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
    ArticulatedMassFactor,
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
from ...discretization.particle._rigid_body import RigidBodyGyroscopicMode
from ...discretization.particle._rigid_joint_coordinates import (
    LiftedJointCoordinateState,
    PreparedLiftedJointCoordinates,
)
from ...discretization.particle._rigid_joint_laws import (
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
from ._articulated import build_delassus_operator
from ._articulated_step import (
    _prepare_contact,
    _right_vertex_column,
    _scene_participant,
    _validate_joint_laws,
    ArticulatedActuationMode,
    ArticulatedContactAdmissibility,
    ArticulatedContactSearchBackend,
    ArticulatedContactSearchPlan,
    ArticulatedContactSource,
    ArticulatedContactStepStatus,
    ArticulatedRouteGeometry,
)
from ._cone import (
    contact_cone_space,
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeBranch,
    ContactConeProgram,
)
from ._cone_pgs import (
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    PGSStageSchedule,
    solve_contact_pgs,
    solve_coulomb_2d_disk_subproblem,
    TongeActiveSlabPolicy,
)
from ._friction_patch import (
    build_coplanar_friction_patches,
    ContactFrictionPatchPolicy,
    ContactFrictionPatchResult,
)
from ._manifold import (
    ContactFrameTransport,
    ContactManifoldObservation,
    ContactManifoldPolicy,
    ContactManifoldState,
    record_contact_response,
    update_contact_manifold,
)
from ._participant_adapters import ArticulatedPrimitiveContactParticipant
from ._pgs_mosaic import pgs_whitened_sweep


type ArticulatedPassOrder = Literal["contacts-first", "articulation-contact-last"]


class VelocityLevelArticulatedStepStatus(IntEnum):
    """First failing stage of one opt-in velocity-level articulated contact step."""

    SUCCESS = 0
    INVALID_INPUT = 1
    FREE_DYNAMICS_FAILED = 2
    MASS_RESPONSE_FAILED = 3
    BILATERAL_FAILED = 4
    SEARCH_INCOMPLETE = 5
    NARROW_PHASE_FAILED = 6
    PATCH_OVERFLOW = 7
    SOLVER_FAILED = 8
    HISTORY_FAILED = 9
    NONFINITE_OUTPUT = 10


def _unit_interval_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float.")
    number = float(value)
    if not (math.isfinite(number) and 0.0 <= number <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1].")
    return number


def _nonnegative_real(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float.")
    number = float(value)
    if not (math.isfinite(number) and number >= 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return number


def _bounded_int(value: int, name: str, minimum: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _validate_velocity_policy_scalars(
    position_iterations: int,
    velocity_iterations: int,
    speculative_margin: float,
    baumgarte_beta: float,
    restitution: float,
    restitution_velocity_threshold: float,
    contact_compliance: float,
    distance_tolerance: float,
    gyroscopic_mode: RigidBodyGyroscopicMode,
    speed_aware_limit_margin: bool,
    use_sparse_mass: bool,
    use_mosaic_pgs: bool,
    /,
) -> tuple[int, int, float, float, float, float, float, float, RigidBodyGyroscopicMode]:
    pos_iters = _bounded_int(position_iterations, "position_iterations", 0)
    vel_iters = _bounded_int(velocity_iterations, "velocity_iterations", 1)
    spec_margin = _nonnegative_real(speculative_margin, "speculative_margin")
    beta = _unit_interval_float(baumgarte_beta, "baumgarte_beta")
    rest = _unit_interval_float(restitution, "restitution")
    rest_thresh = _nonnegative_real(
        restitution_velocity_threshold, "restitution_velocity_threshold"
    )
    comp = _nonnegative_real(contact_compliance, "contact_compliance")
    dist_tol = _nonnegative_real(distance_tolerance, "distance_tolerance")
    gyro = parse(gyroscopic_mode, RigidBodyGyroscopicMode, "gyroscopic_mode")
    for flag_name, flag_val in (
        ("speed_aware_limit_margin", speed_aware_limit_margin),
        ("use_sparse_mass", use_sparse_mass),
        ("use_mosaic_pgs", use_mosaic_pgs),
    ):
        if not isinstance(flag_val, bool):
            raise TypeError(f"{flag_name} must be a bool.")
    return (
        pos_iters,
        vel_iters,
        spec_margin,
        beta,
        rest,
        rest_thresh,
        comp,
        dist_tol,
        gyro,
    )


def _validate_velocity_policy_components(
    cone_solver: MatrixFreePGSContactSolverPlan | None,
    manifold: ContactManifoldPolicy | None,
    friction_patches: ContactFrictionPatchPolicy | None,
    bilateral_policy: BilateralSchurPolicy | None,
    smooth: ReducedSemiImplicitVelocityEulerStepPolicy | None,
    vel_iters: int,
    gyro: RigidBodyGyroscopicMode,
    /,
) -> tuple[
    MatrixFreePGSContactSolverPlan,
    ContactManifoldPolicy,
    ReducedSemiImplicitVelocityEulerStepPolicy,
]:
    solver = (
        MatrixFreePGSContactSolverPlan(
            maximum_iterations=vel_iters,
            local_solver="split-2d-disk",
            sweep_order="symmetric-gauss-seidel",
        )
        if cone_solver is None
        else cone_solver
    )
    if not isinstance(solver, MatrixFreePGSContactSolverPlan):
        raise TypeError("cone_solver must be MatrixFreePGSContactSolverPlan or None.")
    manifold_ = ContactManifoldPolicy() if manifold is None else manifold
    if not isinstance(manifold_, ContactManifoldPolicy):
        raise TypeError("manifold must be ContactManifoldPolicy or None.")
    if friction_patches is not None and not isinstance(
        friction_patches, ContactFrictionPatchPolicy
    ):
        raise TypeError("friction_patches must be ContactFrictionPatchPolicy or None.")
    if bilateral_policy is not None and not isinstance(
        bilateral_policy, BilateralSchurPolicy
    ):
        raise TypeError("bilateral_policy must be BilateralSchurPolicy or None.")
    smooth_ = (
        ReducedSemiImplicitVelocityEulerStepPolicy(gyroscopic_mode=gyro)
        if smooth is None
        else smooth
    )
    if not isinstance(smooth_, ReducedSemiImplicitVelocityEulerStepPolicy):
        raise TypeError(
            "smooth must be ReducedSemiImplicitVelocityEulerStepPolicy or None."
        )
    return solver, manifold_, smooth_


def _velocity_policy_fingerprint(
    solver: MatrixFreePGSContactSolverPlan,
    manifold: ContactManifoldPolicy,
    friction_patches: ContactFrictionPatchPolicy | None,
    bilateral_policy: BilateralSchurPolicy | None,
    smooth: ReducedSemiImplicitVelocityEulerStepPolicy,
    pos_iters: int,
    vel_iters: int,
    spec_margin: float,
    beta: float,
    rest: float,
    rest_thresh: float,
    comp: float,
    speed_aware_limit_margin: bool,
    gyro: RigidBodyGyroscopicMode,
    use_sparse_mass: bool,
    use_mosaic_pgs: bool,
    dist_tol: float,
    *,
    enable_speculative_ccd: bool,
    speculative_angular_factor: float,
    contact_damping: float,
    enable_torsional_friction: bool,
    min_torsional_patch_radius: float,
    torsional_patch_radius: float,
    pass_order: ArticulatedPassOrder,
    active_slab_policy: TongeActiveSlabPolicy | None,
) -> str:
    payload: dict[str, object] = {
        "kind": "velocity-level-articulated-step-policy",
        "cone_solver": solver.plan_id,
        "manifold": {
            "retention_steps": manifold.retention_steps,
            "frame_transport": int(manifold.frame_transport),
            "anchor_stiffness": (
                None
                if manifold.anchor_stiffness is None
                else float(manifold.anchor_stiffness).hex()
            ),
        },
        "friction_patches": (
            None if friction_patches is None else friction_patches.policy_id
        ),
        "bilateral_policy": (
            None if bilateral_policy is None else bilateral_policy.policy_id
        ),
        "smooth": smooth.plan_id,
        "position_iterations": pos_iters,
        "velocity_iterations": vel_iters,
        "speculative_margin": float(spec_margin).hex(),
        "baumgarte_beta": float(beta).hex(),
        "restitution": float(rest).hex(),
        "restitution_velocity_threshold": float(rest_thresh).hex(),
        "contact_compliance": float(comp).hex(),
        "speed_aware_limit_margin": speed_aware_limit_margin,
        "gyroscopic_mode": gyro,
        "use_sparse_mass": use_sparse_mass,
        "use_mosaic_pgs": use_mosaic_pgs,
        "distance_tolerance": float(dist_tol).hex(),
    }
    if (
        enable_speculative_ccd
        or speculative_angular_factor != 1.0
        or contact_damping != 0.0
        or enable_torsional_friction
        or min_torsional_patch_radius != 0.0
        or torsional_patch_radius != 0.0
        or pass_order != "contacts-first"
        or active_slab_policy is not None
    ):
        payload.update(
            {
                "enable_speculative_ccd": enable_speculative_ccd,
                "speculative_angular_factor": float(speculative_angular_factor).hex(),
                "contact_damping": float(contact_damping).hex(),
                "enable_torsional_friction": enable_torsional_friction,
                "min_torsional_patch_radius": float(min_torsional_patch_radius).hex(),
                "torsional_patch_radius": float(torsional_patch_radius).hex(),
                "pass_order": pass_order,
                "active_slab_policy": (
                    None if active_slab_policy is None else active_slab_policy.policy_id
                ),
            }
        )
    return canonical_fingerprint(payload)


@final
class VelocityLevelArticulatedStepPolicy(StrictModule, NonTrainableState):
    """Explicit opt-in policy for single-pass velocity-level articulated stepping."""

    cone_solver: MatrixFreePGSContactSolverPlan
    manifold: ContactManifoldPolicy
    friction_patches: ContactFrictionPatchPolicy | None
    bilateral_policy: BilateralSchurPolicy | None
    smooth: ReducedSemiImplicitVelocityEulerStepPolicy
    active_slab_policy: TongeActiveSlabPolicy | None
    position_iterations: int = eqx.field(static=True)
    velocity_iterations: int = eqx.field(static=True)
    speculative_margin: float = eqx.field(static=True)
    enable_speculative_ccd: bool = eqx.field(static=True)
    speculative_angular_factor: float = eqx.field(static=True)
    baumgarte_beta: float = eqx.field(static=True)
    restitution: float = eqx.field(static=True)
    restitution_velocity_threshold: float = eqx.field(static=True)
    contact_compliance: float = eqx.field(static=True)
    contact_damping: float = eqx.field(static=True)
    enable_torsional_friction: bool = eqx.field(static=True)
    min_torsional_patch_radius: float = eqx.field(static=True)
    torsional_patch_radius: float = eqx.field(static=True)
    pass_order: ArticulatedPassOrder = eqx.field(static=True)
    speed_aware_limit_margin: bool = eqx.field(static=True)
    gyroscopic_mode: RigidBodyGyroscopicMode = eqx.field(static=True)
    use_sparse_mass: bool = eqx.field(static=True)
    use_mosaic_pgs: bool = eqx.field(static=True)
    distance_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        cone_solver: MatrixFreePGSContactSolverPlan | None = None,
        manifold: ContactManifoldPolicy | None = None,
        friction_patches: ContactFrictionPatchPolicy | None = None,
        bilateral_policy: BilateralSchurPolicy | None = None,
        smooth: ReducedSemiImplicitVelocityEulerStepPolicy | None = None,
        position_iterations: int = 8,
        velocity_iterations: int = 24,
        speculative_margin: float = 0.0,
        enable_speculative_ccd: bool = False,
        speculative_angular_factor: float = 1.0,
        baumgarte_beta: float = 0.2,
        restitution: float = 0.0,
        restitution_velocity_threshold: float = 0.5,
        contact_compliance: float = 0.0,
        contact_damping: float = 0.0,
        enable_torsional_friction: bool = False,
        min_torsional_patch_radius: float = 0.0,
        torsional_patch_radius: float = 0.0,
        pass_order: ArticulatedPassOrder = "contacts-first",
        active_slab_policy: TongeActiveSlabPolicy | None = None,
        speed_aware_limit_margin: bool = True,
        gyroscopic_mode: RigidBodyGyroscopicMode = "cayley",
        use_sparse_mass: bool = True,
        use_mosaic_pgs: bool = True,
        distance_tolerance: float = 1.0e-12,
        policy_id: str | None = None,
    ) -> None:
        (
            pos_iters,
            vel_iters,
            spec_margin,
            beta,
            rest,
            rest_thresh,
            comp,
            dist_tol,
            gyro,
        ) = _validate_velocity_policy_scalars(
            position_iterations,
            velocity_iterations,
            speculative_margin,
            baumgarte_beta,
            restitution,
            restitution_velocity_threshold,
            contact_compliance,
            distance_tolerance,
            gyroscopic_mode,
            speed_aware_limit_margin,
            use_sparse_mass,
            use_mosaic_pgs,
        )
        for flag_name, flag_val in (
            ("enable_speculative_ccd", enable_speculative_ccd),
            ("enable_torsional_friction", enable_torsional_friction),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"{flag_name} must be a bool.")
        ang_factor = _nonnegative_real(
            speculative_angular_factor, "speculative_angular_factor"
        )
        c_damp = _nonnegative_real(contact_damping, "contact_damping")
        min_r_tors = _nonnegative_real(
            min_torsional_patch_radius, "min_torsional_patch_radius"
        )
        r_patch = _nonnegative_real(torsional_patch_radius, "torsional_patch_radius")
        order_ = parse(pass_order, ArticulatedPassOrder, "pass_order")
        if active_slab_policy is not None and not isinstance(
            active_slab_policy, TongeActiveSlabPolicy
        ):
            raise TypeError("active_slab_policy must be TongeActiveSlabPolicy or None.")
        solver, manifold_, smooth_ = _validate_velocity_policy_components(
            cone_solver,
            manifold,
            friction_patches,
            bilateral_policy,
            smooth,
            vel_iters,
            gyro,
        )
        generated = _velocity_policy_fingerprint(
            solver,
            manifold_,
            friction_patches,
            bilateral_policy,
            smooth_,
            pos_iters,
            vel_iters,
            spec_margin,
            beta,
            rest,
            rest_thresh,
            comp,
            speed_aware_limit_margin,
            gyro,
            use_sparse_mass,
            use_mosaic_pgs,
            dist_tol,
            enable_speculative_ccd=enable_speculative_ccd,
            speculative_angular_factor=ang_factor,
            contact_damping=c_damp,
            enable_torsional_friction=enable_torsional_friction,
            min_torsional_patch_radius=min_r_tors,
            torsional_patch_radius=r_patch,
            pass_order=order_,
            active_slab_policy=active_slab_policy,
        )
        identifier = generated if policy_id is None else str(policy_id)
        if not identifier:
            raise ValueError("policy_id must be nonempty.")
        self.cone_solver = solver
        self.manifold = manifold_
        self.friction_patches = friction_patches
        self.bilateral_policy = bilateral_policy
        self.smooth = smooth_
        self.active_slab_policy = active_slab_policy
        self.position_iterations = pos_iters
        self.velocity_iterations = vel_iters
        self.speculative_margin = spec_margin
        self.enable_speculative_ccd = enable_speculative_ccd
        self.speculative_angular_factor = ang_factor
        self.baumgarte_beta = beta
        self.restitution = rest
        self.restitution_velocity_threshold = rest_thresh
        self.contact_compliance = comp
        self.contact_damping = c_damp
        self.enable_torsional_friction = enable_torsional_friction
        self.min_torsional_patch_radius = min_r_tors
        self.torsional_patch_radius = r_patch
        self.pass_order = order_
        self.speed_aware_limit_margin = speed_aware_limit_margin
        self.gyroscopic_mode = gyro
        self.use_sparse_mass = use_sparse_mass
        self.use_mosaic_pgs = use_mosaic_pgs
        self.distance_tolerance = dist_tol
        self.policy_id = identifier


@final
class VelocityStepEvidence(StrictModule):
    """Honest post-step physical, solver, and capacity diagnostics."""

    maximum_penetration: Array
    maximum_complementarity_work: Array
    positive_contact_work: Array
    momentum_residual_energy: Array
    energy_defect: Array
    split_position_correction_norm: Array
    bilateral_constraint_residual: Array
    bilateral_work: Array
    active_contact_count: Array
    active_stop_count: Array
    patch_count: Array
    patch_margin: Array
    peak_watermarks: ContactCapacityWatermarks | None
    cone_iterations: Array
    finite: Array
    successful: Array
    status: Array


@final
class VelocityArticulatedStepResult(StrictModule):
    """Atomic result of one opt-in velocity-level articulated contact step."""

    source: ArticulatedContactSource
    candidate: ArticulatedContactSource
    accepted: ArticulatedContactSource
    requested_duration: Array
    evidence: VelocityStepEvidence
    contact_impulses: Array
    stop_impulses: Array
    bilateral_impulses: Array
    successful: Array
    status: Array


class _ExtraBlockCounts(NamedTuple):
    drive_box: int
    friction_box: int
    velocity_limit: int
    multidof_limit: int = 0
    multidof_drive_box: int = 0
    multidof_friction_box: int = 0
    multidof_velocity_limit: int = 0
    fixed_tendon_spring: int = 0
    fixed_tendon_limit: int = 0
    spatial_tendon_spring: int = 0
    spatial_tendon_limit: int = 0

    @property
    def total(self) -> int:
        return (
            self.drive_box
            + self.friction_box
            + self.velocity_limit
            + self.multidof_limit
            + self.multidof_drive_box
            + self.multidof_friction_box
            + self.multidof_velocity_limit
            + self.fixed_tendon_spring
            + self.fixed_tendon_limit
            + self.spatial_tendon_spring
            + self.spatial_tendon_limit
        )

    @property
    def position_limit_total(self) -> int:
        return self.multidof_limit + self.fixed_tendon_limit + self.spatial_tendon_limit


class _VelocityStepInputs(NamedTuple):
    v0: Array
    act: Array
    grav: Array
    dt: Array
    safe_dt: Array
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


class _MultidofTendonEvaluations(NamedTuple):
    d6_limits: MultiDOFJointLimitRows | None
    md_drive_box: MultiDOFDriveBoxRows | None
    md_vel_limits: MultiDOFJointLimitRows | None
    fixed_tendon_rows: TendonConstraintRows | None
    spatial_tendon_rows: TendonConstraintRows | None


class _MassBilateralOutcome(NamedTuple):
    a0: Array
    v_free: Array
    v_free_eff: Array
    mass_factor: ArticulatedMassFactor
    sparse_mass: PreparedSparseArticulatedMass | None
    bilateral: PreparedBilateralConstraints | None
    inv_mass_op: AbstractLinearOperator
    free_ok: Array
    mass_ok: Array
    bilateral_ok: Array


class _SearchWarmstartOutcome(NamedTuple):
    rows: ArticulatedRouteGeometry | None
    epoch: ContactCandidateEpoch | None
    watermarks: ContactCapacityWatermarks | None
    warm_contacts: Array
    body_inflation: Array | None
    search_ok: Array
    narrow_ok: Array
    warm_history_ok: Array


class _VelocitySolveOutcome(NamedTuple):
    v1: Array
    dv_pos: Array
    contact_imp: Array
    stop_imp: Array
    drive_imp: Array
    bilateral_imp: Array
    contact_active: Array
    stop_active: Array
    patch_count: Array
    patch_margin: Array
    patch_overflow: Array
    bilateral_res: Array
    bilateral_work: Array
    tau_full: Array
    solver_ok: Array
    bilateral_rec_ok: Array


class _StepDiagnostics(NamedTuple):
    max_pen: Array
    max_comp_work: Array
    pos_contact_work: Array
    mom_res_energy: Array
    energy_defect: Array
    split_corr_norm: Array
    out_finite: Array


def _first_velocity_failure(
    stages: tuple[tuple[Array, VelocityLevelArticulatedStepStatus], ...], /
) -> Array:
    status = jnp.asarray(int(VelocityLevelArticulatedStepStatus.SUCCESS), dtype=jnp.int32)
    for passed, failure in stages:
        status = jnp.where(
            (status == int(VelocityLevelArticulatedStepStatus.SUCCESS)) & ~passed,
            jnp.asarray(int(failure), dtype=jnp.int32),
            status,
        )
    return status


def _validate_velocity_joint_laws(
    articulation: PreparedReducedArticulation,
    armature: PreparedJointArmature | None,
    drives: PreparedImplicitJointDrives | None,
    joint_friction: PreparedJointFriction | None,
    velocity_limits: PreparedJointVelocityLimits | None,
    /,
) -> None:
    if armature is not None:
        if not isinstance(armature, PreparedJointArmature):
            raise TypeError("armature must be PreparedJointArmature or None.")
        if armature.nv != articulation.nv:
            raise ValueError("armature belongs to another articulation.")
    if drives is not None:
        if not isinstance(drives, PreparedImplicitJointDrives):
            raise TypeError("drives must be PreparedImplicitJointDrives or None.")
        if drives.nv != articulation.nv or drives.nq != articulation.nq:
            raise ValueError("drives belong to another articulation.")
    if joint_friction is not None:
        if not isinstance(joint_friction, PreparedJointFriction):
            raise TypeError("joint_friction must be PreparedJointFriction or None.")
        if joint_friction.nv != articulation.nv:
            raise ValueError("joint_friction belongs to another articulation.")
    if velocity_limits is not None:
        if not isinstance(velocity_limits, PreparedJointVelocityLimits):
            raise TypeError(
                "velocity_limits must be PreparedJointVelocityLimits or None."
            )
        if velocity_limits.nv != articulation.nv:
            raise ValueError("velocity_limits belong to another articulation.")


def _validate_velocity_bilateral_laws(
    articulation: PreparedReducedArticulation,
    loop_graph: PreparedRigidJointGraph | None,
    mimics: MimicJointCouplingPlan | None,
    /,
) -> None:
    if loop_graph is not None:
        if not isinstance(loop_graph, PreparedRigidJointGraph):
            raise TypeError("loop_graph must be PreparedRigidJointGraph or None.")
        if loop_graph.bodies.prepared_id != articulation.graph.bodies.prepared_id:
            raise ValueError("loop_graph belongs to another articulation body set.")
    if mimics is not None and not isinstance(mimics, MimicJointCouplingPlan):
        raise TypeError("mimics must be MimicJointCouplingPlan or None.")


def _validate_optional_velocity_laws(
    articulation: PreparedReducedArticulation,
    armature: PreparedJointArmature | None,
    drives: PreparedImplicitJointDrives | None,
    joint_friction: PreparedJointFriction | None,
    velocity_limits: PreparedJointVelocityLimits | None,
    loop_graph: PreparedRigidJointGraph | None,
    mimics: MimicJointCouplingPlan | None,
    /,
) -> None:
    _validate_velocity_joint_laws(
        articulation, armature, drives, joint_friction, velocity_limits
    )
    _validate_velocity_bilateral_laws(articulation, loop_graph, mimics)


def _validate_velocity_owners(
    articulation: PreparedReducedArticulation,
    coordinates: PreparedLiftedJointCoordinates,
    policy: VelocityLevelArticulatedStepPolicy,
    armature: PreparedJointArmature | None,
    drives: PreparedImplicitJointDrives | None,
    joint_friction: PreparedJointFriction | None,
    velocity_limits: PreparedJointVelocityLimits | None,
    loop_graph: PreparedRigidJointGraph | None,
    mimics: MimicJointCouplingPlan | None,
    /,
) -> None:
    if not isinstance(articulation, PreparedReducedArticulation):
        raise TypeError("articulation must be PreparedReducedArticulation.")
    if not isinstance(coordinates, PreparedLiftedJointCoordinates):
        raise TypeError("coordinates must be PreparedLiftedJointCoordinates.")
    if coordinates.articulation_id != articulation.prepared_id:
        raise ValueError("Lifted coordinates belong to another articulation.")
    if not isinstance(policy, VelocityLevelArticulatedStepPolicy):
        raise TypeError("policy must be VelocityLevelArticulatedStepPolicy.")
    _validate_optional_velocity_laws(
        articulation,
        armature,
        drives,
        joint_friction,
        velocity_limits,
        loop_graph,
        mimics,
    )


def _d6_limit_row_count(limits: PreparedD6JointLimits, /) -> int:
    match limits.plan.angular_limit_kind:
        case "twist-pair":
            swing = 0
        case "swing-cone":
            swing = 1
        case "swing-pyramid":
            swing = 4
        case unknown:
            assert_never(unknown)
    return (8 + swing) * limits.plan.count


def _multidof_vel_limit_row_count(limits: PreparedMultiDOFVelocityLimits, /) -> int:
    return limits.axis_capacity + limits.plan.count


def _check_optional_law_owner(
    value: object | None,
    expected_type: type[object],
    name: str,
    /,
    *,
    matches_articulation: bool,
    singular: bool = False,
) -> None:
    if value is None:
        return
    if not isinstance(value, expected_type):
        raise TypeError(f"{name} must be {expected_type.__name__} or None.")
    if not matches_articulation:
        verb = "belongs" if singular else "belong"
        raise ValueError(f"{name} {verb} to another articulation.")


def _validate_multidof_and_tendon_laws(
    articulation: PreparedReducedArticulation,
    multidof_limits: PreparedD6JointLimits | None,
    multidof_drives: PreparedMultiDOFJointDrives | None,
    multidof_damping: PreparedMultiDOFJointDamping | None,
    multidof_friction: PreparedMultiDOFJointFriction | None,
    multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None,
    fixed_tendons: PreparedFixedTendon | None,
    spatial_tendons: PreparedSpatialTendon | None,
    electromechanical_motors: PreparedElectromechanicalJointMotors | None,
    /,
) -> None:
    _check_optional_law_owner(
        multidof_limits,
        PreparedD6JointLimits,
        "multidof_limits",
        matches_articulation=(
            isinstance(multidof_limits, PreparedD6JointLimits)
            and multidof_limits.nq == articulation.nq
            and multidof_limits.nv == articulation.nv
        ),
    )
    _check_optional_law_owner(
        multidof_drives,
        PreparedMultiDOFJointDrives,
        "multidof_drives",
        matches_articulation=(
            isinstance(multidof_drives, PreparedMultiDOFJointDrives)
            and multidof_drives.nq == articulation.nq
            and multidof_drives.nv == articulation.nv
        ),
    )
    _check_optional_law_owner(
        multidof_damping,
        PreparedMultiDOFJointDamping,
        "multidof_damping",
        matches_articulation=(
            isinstance(multidof_damping, PreparedMultiDOFJointDamping)
            and multidof_damping.nv == articulation.nv
        ),
        singular=True,
    )
    _check_optional_law_owner(
        multidof_friction,
        PreparedMultiDOFJointFriction,
        "multidof_friction",
        matches_articulation=(
            isinstance(multidof_friction, PreparedMultiDOFJointFriction)
            and multidof_friction.nv == articulation.nv
        ),
        singular=True,
    )
    _check_optional_law_owner(
        multidof_velocity_limits,
        PreparedMultiDOFVelocityLimits,
        "multidof_velocity_limits",
        matches_articulation=(
            isinstance(multidof_velocity_limits, PreparedMultiDOFVelocityLimits)
            and multidof_velocity_limits.nv == articulation.nv
        ),
    )
    _check_optional_law_owner(
        fixed_tendons,
        PreparedFixedTendon,
        "fixed_tendons",
        matches_articulation=(
            isinstance(fixed_tendons, PreparedFixedTendon)
            and fixed_tendons.articulation_id == articulation.prepared_id
        ),
    )
    _check_optional_law_owner(
        spatial_tendons,
        PreparedSpatialTendon,
        "spatial_tendons",
        matches_articulation=(
            isinstance(spatial_tendons, PreparedSpatialTendon)
            and spatial_tendons.articulation.prepared_id == articulation.prepared_id
        ),
    )
    _check_optional_law_owner(
        electromechanical_motors,
        PreparedElectromechanicalJointMotors,
        "electromechanical_motors",
        matches_articulation=(
            isinstance(electromechanical_motors, PreparedElectromechanicalJointMotors)
            and electromechanical_motors.nv == articulation.nv
        ),
    )


def _extra_block_counts(
    drives: PreparedImplicitJointDrives | None,
    joint_friction: PreparedJointFriction | None,
    velocity_limits: PreparedJointVelocityLimits | None,
    multidof_limits: PreparedD6JointLimits | None = None,
    multidof_drives: PreparedMultiDOFJointDrives | None = None,
    multidof_friction: PreparedMultiDOFJointFriction | None = None,
    multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None = None,
    fixed_tendons: PreparedFixedTendon | None = None,
    spatial_tendons: PreparedSpatialTendon | None = None,
    /,
) -> _ExtraBlockCounts:
    drive_box = (
        drives.plan.count
        if (drives is not None and drives.plan.mode == "box-constrained")
        else 0
    )
    friction_box = 0 if joint_friction is None else joint_friction.plan.count
    vel_lim = 0 if velocity_limits is None else velocity_limits.capacity
    md_lim = 0 if multidof_limits is None else _d6_limit_row_count(multidof_limits)
    md_drive = (
        6 * multidof_drives.plan.count
        if (
            multidof_drives is not None and multidof_drives.plan.mode == "box-constrained"
        )
        else 0
    )
    md_fric = 0 if multidof_friction is None else multidof_friction.dof_count
    md_vel = (
        0
        if multidof_velocity_limits is None
        else _multidof_vel_limit_row_count(multidof_velocity_limits)
    )
    ft_spr = 0 if fixed_tendons is None else fixed_tendons.tendon_count
    ft_lim = 0 if fixed_tendons is None else 2 * fixed_tendons.tendon_count
    st_spr = 0 if spatial_tendons is None else spatial_tendons.tendon_count
    st_lim = 0 if spatial_tendons is None else 2 * spatial_tendons.tendon_count
    return _ExtraBlockCounts(
        drive_box,
        friction_box,
        vel_lim,
        md_lim,
        md_drive,
        md_fric,
        md_vel,
        ft_spr,
        ft_lim,
        st_spr,
        st_lim,
    )


def _build_coupled_layout(
    contact_capacity: int,
    stop_capacity: int,
    extra: _ExtraBlockCounts,
    /,
    *,
    contacts_normal_only: bool,
    enable_torsional_friction: bool = False,
) -> ContactBlockLayout | None:
    total = contact_capacity + stop_capacity + extra.total
    if total == 0:
        return None
    width = 4 if (enable_torsional_friction and not contacts_normal_only) else 3
    scalar_mask = (True,) + (False,) * (width - 1)
    laws: list[int] = []
    identities: list[int] = []
    masks: list[tuple[bool, ...]] = []
    families: list[int] = []
    if contacts_normal_only:
        contact_law = int(ContactBlockLaw.NORMAL_ONLY)
        contact_mask = scalar_mask
    elif enable_torsional_friction:
        contact_law = int(ContactBlockLaw.COULOMB_TORSIONAL)
        contact_mask = (True, True, True, True)
    else:
        contact_law = int(ContactBlockLaw.COULOMB)
        contact_mask = (True, True, True)
    for _ in range(contact_capacity):
        laws.append(contact_law)
        identities.append(int(ContactBlockIdentity.CONTACT_ROUTE))
        masks.append(contact_mask)
        families.append(0)
    for _ in range(stop_capacity):
        laws.append(int(ContactBlockLaw.NORMAL_ONLY))
        identities.append(int(ContactBlockIdentity.JOINT_STOP))
        masks.append(scalar_mask)
        families.append(0)
    for count_i, law_i, id_i in (
        (extra.drive_box, ContactBlockLaw.BOX, ContactBlockIdentity.JOINT_DRIVE),
        (extra.friction_box, ContactBlockLaw.BOX, ContactBlockIdentity.JOINT_FRICTION),
        (
            extra.velocity_limit,
            ContactBlockLaw.NORMAL_ONLY,
            ContactBlockIdentity.JOINT_VELOCITY_LIMIT,
        ),
        (
            extra.multidof_limit,
            ContactBlockLaw.NORMAL_ONLY,
            ContactBlockIdentity.JOINT_STOP,
        ),
        (
            extra.multidof_drive_box,
            ContactBlockLaw.BOX,
            ContactBlockIdentity.JOINT_DRIVE,
        ),
        (
            extra.multidof_friction_box,
            ContactBlockLaw.BOX,
            ContactBlockIdentity.JOINT_FRICTION,
        ),
        (
            extra.multidof_velocity_limit,
            ContactBlockLaw.NORMAL_ONLY,
            ContactBlockIdentity.JOINT_VELOCITY_LIMIT,
        ),
        (
            extra.fixed_tendon_spring,
            ContactBlockLaw.BOX,
            ContactBlockIdentity.JOINT_DRIVE,
        ),
        (
            extra.fixed_tendon_limit,
            ContactBlockLaw.NORMAL_ONLY,
            ContactBlockIdentity.JOINT_STOP,
        ),
        (
            extra.spatial_tendon_spring,
            ContactBlockLaw.BOX,
            ContactBlockIdentity.JOINT_DRIVE,
        ),
        (
            extra.spatial_tendon_limit,
            ContactBlockLaw.NORMAL_ONLY,
            ContactBlockIdentity.JOINT_STOP,
        ),
    ):
        for _ in range(count_i):
            laws.append(int(law_i))
            identities.append(int(id_i))
            masks.append(scalar_mask)
            families.append(0)
    return ContactBlockLayout(
        np.asarray(laws, dtype=np.int32),
        np.asarray(identities, dtype=np.int32),
        np.asarray(masks, dtype=np.bool_),
        np.asarray(families, dtype=np.int32),
        family_count=1,
    )


def _velocity_certificate_policy(dtype: DTypeLike, /) -> ContactCertificatePolicy:
    one = jnp.asarray([1.0], dtype=dtype)
    tol = jnp.asarray([1.0e-6], dtype=dtype)
    scalar_tol = jnp.asarray(1.0e-6, dtype=dtype)
    return ContactCertificatePolicy(
        ("velocity-step",),
        reference_velocity=one,
        impulse_tolerance=tol,
        law_velocity_tolerance=tol,
        slip_speed_tolerance=tol,
        complementarity_work_tolerance=scalar_tol,
        friction_work_tolerance=scalar_tol,
    )


def _compute_body_bound_radii(
    articulation: PreparedReducedArticulation,
    geometry: ArticulatedCollisionGeometry | None,
    scene: ContactParticipantScene | None,
    /,
) -> Array:
    """Per-body conservative bounding radius ``R_bounds`` from collision primitives."""
    dtype = articulation.reference_position.dtype
    cap = articulation.graph.bodies.capacity
    if geometry is None or scene is None or geometry.vertex_count == 0:
        return jnp.zeros((cap,), dtype=dtype)
    v_bodies = np.asarray(geometry.vertex_bodies, dtype=np.int32)
    v_local = np.asarray(geometry.vertex_local_positions, dtype=np.float64)
    v_rad = np.asarray(
        scene.feature_physical_radius[: geometry.vertex_count], dtype=np.float64
    )
    v_extent = np.linalg.norm(v_local, axis=-1) + v_rad
    radii = np.zeros((cap,), dtype=np.float64)
    for b_idx, ext in zip(v_bodies.tolist(), v_extent.tolist(), strict=True):
        if 0 <= b_idx < cap and ext > radii[b_idx]:
            radii[b_idx] = ext
    return jnp.asarray(radii, dtype=dtype)


def _speculative_body_inflation(
    articulation: PreparedReducedArticulation,
    body_bound_radii: Array,
    q_lifted: Array,
    v_free: Array,
    dt: Array,
    contact_offset: float,
    angular_factor: float,
    /,
) -> Array:
    """Per-body speculative CCD sweep inflation ``offset + |v|*dt + k*|w|*dt*R``."""
    dtype = q_lifted.dtype
    body_vel = articulation.body_velocity_action(q_lifted, v_free)
    lin_spd = safe_norm(body_vel[:, :3])
    ang_spd = safe_norm(body_vel[:, 3:])
    offset = jnp.asarray(contact_offset, dtype=dtype)
    ang_fac = jnp.asarray(angular_factor, dtype=dtype)
    return offset + lin_spd * dt + ang_fac * ang_spd * dt * body_bound_radii.astype(dtype)


def _pair_speculative_margins(
    body_inflation: Array,
    left_body: Array,
    right_body: Array,
    base_margin: Array,
    /,
) -> Array:
    """Per-contact pair speculative activation margin from body sweep inflations."""
    cap = body_inflation.shape[0]
    zero = jnp.asarray(0.0, dtype=body_inflation.dtype)
    l_valid = (left_body >= 0) & (left_body < cap)
    r_valid = (right_body >= 0) & (right_body < cap)
    l_inf = jnp.where(
        l_valid, body_inflation[jnp.clip(left_body, 0, max(cap - 1, 0))], zero
    )
    r_inf = jnp.where(
        r_valid, body_inflation[jnp.clip(right_body, 0, max(cap - 1, 0))], zero
    )
    return jnp.maximum(base_margin, l_inf + r_inf)


def _concat_whitened_rows(
    parts: Sequence[MassWhitenedRows],
    target_width: int,
    dof_count: int,
    dtype: DTypeLike,
    /,
) -> MassWhitenedRows:
    """Pad and concatenate heterogeneous ``MassWhitenedRows`` blocks into one owner."""
    dt = jnp.dtype(dtype)
    nonempty = [part for part in parts if part.contact_count > 0]
    if not nonempty:
        return MassWhitenedRows(
            z_values=jnp.zeros((0, target_width, 0), dtype=dt),
            z_dofs=jnp.zeros((0, 0), dtype=jnp.int32),
            z_mask=jnp.zeros((0, 0), dtype=jnp.bool_),
            diagonal_blocks=jnp.zeros((0, target_width, target_width), dtype=dt),
            valid=jnp.zeros((0,), dtype=jnp.bool_),
            dof_count=dof_count,
            finite=jnp.asarray(True),
        )
    max_nnz = max(part.max_row_nnz for part in nonempty)
    z_vals: list[Array] = []
    z_dofs: list[Array] = []
    z_masks: list[Array] = []
    diags: list[Array] = []
    valids: list[Array] = []
    finite = jnp.asarray(True)
    for part in nonempty:
        w = part.width
        k = part.max_row_nnz
        zv = part.z_values.astype(dt)
        zd = part.z_dofs.astype(jnp.int32)
        zm = part.z_mask.astype(jnp.bool_)
        db = part.diagonal_blocks.astype(dt)
        if w < target_width:
            zv = jnp.pad(zv, ((0, 0), (0, target_width - w), (0, 0)))
            db = jnp.pad(db, ((0, 0), (0, target_width - w), (0, target_width - w)))
        if k < max_nnz:
            zv = jnp.pad(zv, ((0, 0), (0, 0), (0, max_nnz - k)))
            zd = jnp.pad(zd, ((0, 0), (0, max_nnz - k)), constant_values=-1)
            zm = jnp.pad(zm, ((0, 0), (0, max_nnz - k)), constant_values=False)
        z_vals.append(zv)
        z_dofs.append(zd)
        z_masks.append(zm)
        diags.append(db)
        valids.append(part.valid.astype(jnp.bool_))
        finite = finite & part.finite
    return MassWhitenedRows(
        z_values=jnp.concatenate(z_vals, axis=0),
        z_dofs=jnp.concatenate(z_dofs, axis=0),
        z_mask=jnp.concatenate(z_masks, axis=0),
        diagonal_blocks=jnp.concatenate(diags, axis=0),
        valid=jnp.concatenate(valids, axis=0),
        dof_count=dof_count,
        finite=finite,
    )


def _whiten_dense_jacobian_rows(
    sparse_mass: PreparedSparseArticulatedMass,
    jacobian: Array,
    valid: Array,
    /,
) -> MassWhitenedRows:
    """Whiten general dense scalar rows ``(m, nv)`` via ``L⁻¹ P Jᵀ``."""
    m = jacobian.shape[0]
    nv = sparse_mass.nv
    dtype = sparse_mass.velocity_space.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    valid_b = valid.astype(jnp.bool_)
    if m == 0 or nv == 0:
        return MassWhitenedRows(
            z_values=jnp.zeros((m, 1, 0), dtype=dtype),
            z_dofs=jnp.full((m, 0), -1, dtype=jnp.int32),
            z_mask=jnp.zeros((m, 0), dtype=jnp.bool_),
            diagonal_blocks=jnp.zeros((m, 1, 1), dtype=dtype),
            valid=valid_b,
            dof_count=nv,
            finite=sparse_mass.finite & jnp.all(jnp.isfinite(jacobian)),
        )
    j_perm_t = jacobian.astype(dtype).T[sparse_mass.topology.perm_array]
    z_perm = sparse_mass.solve_L(j_perm_t).T
    z_masked = jnp.where(valid_b[:, None], z_perm, zero)
    z_values = z_masked[:, None, :]
    all_dofs = jnp.broadcast_to(jnp.arange(nv, dtype=jnp.int32)[None, :], (m, nv))
    z_mask = jnp.broadcast_to(valid_b[:, None], (m, nv))
    z_dofs = jnp.where(z_mask, all_dofs, jnp.asarray(-1, dtype=jnp.int32))
    diag = jnp.sum(z_masked * z_masked, axis=-1)[:, None, None]
    finite = (
        sparse_mass.finite
        & jnp.all(jnp.isfinite(jacobian))
        & jnp.all(jnp.isfinite(z_values))
        & jnp.all(jnp.isfinite(diag))
    )
    return MassWhitenedRows(
        z_values=z_values,
        z_dofs=z_dofs,
        z_mask=z_mask,
        diagonal_blocks=diag,
        valid=valid_b,
        dof_count=nv,
        finite=finite,
    )


def _compute_torsional_friction_coefficients(
    gaps: Array,
    mu_d: Array,
    mu_tors_table: Array,
    min_patch_radius: float,
    patch_radius: float | Array,
    /,
) -> Array:
    """Compute CONDIM4 torsional friction limit in ``[m]``.

    Uses explicit ``mu_tors_table`` directly (units ``[m]``, matching
    ``|tau_n| <= mu_spin * p_n``) wherever ``mu_tors_table > 0``, and falls
    back to Hertzian ``mu_d * max(min_patch_radius, sqrt(pen * patch_radius))``
    (dimensionless ``* [m] = [m]``) where ``mu_tors_table == 0``.
    """
    dtype = gaps.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    pen = jnp.maximum(-gaps, zero)
    r_p = jnp.maximum(jnp.asarray(patch_radius, dtype=dtype), zero)
    prod = pen * r_p
    hertz = jnp.where(prod > zero, jnp.sqrt(jnp.where(prod > zero, prod, one)), zero)
    r_tors = jnp.maximum(jnp.asarray(min_patch_radius, dtype=dtype), hertz)
    return jnp.where(mu_tors_table > zero, mu_tors_table, mu_d * r_tors)


def _contact_body_jacobian_blocks(
    body_positions: Array,
    rows: ArticulatedRouteGeometry,
    /,
    *,
    include_torsional: bool = False,
) -> tuple[Array, Array]:
    """Assemble local 6D spatial blocks ``(C, 3 or 4, 6)`` for left and right endpoints."""

    dtype = body_positions.dtype
    capacity = body_positions.shape[0]
    dirs = jnp.concatenate(
        (rows.normal[:, None, :], jnp.swapaxes(rows.tangent_basis, -1, -2)),
        axis=1,
    )  # (C, 3, 3)

    def endpoint_blocks(body_ids: Array, points: Array, sign: float) -> Array:
        valid_body = (body_ids >= 0) & (body_ids < capacity)
        safe_body = jnp.clip(body_ids, 0, max(capacity - 1, 0))
        lever = points - body_positions[safe_body]
        angular = jnp.cross(lever[:, None, :], dirs)
        block3 = jnp.asarray(sign, dtype=dtype) * jnp.concatenate(
            (dirs, angular), axis=-1
        )
        if include_torsional:
            zero_lin = jnp.zeros_like(rows.normal)
            spin_row = jnp.asarray(sign, dtype=dtype) * jnp.concatenate(
                (zero_lin, rows.normal), axis=-1
            )
            block = jnp.concatenate((block3, spin_row[:, None, :]), axis=1)
        else:
            block = block3
        active = rows.valid & valid_body
        return jnp.where(active[:, None, None], block, jnp.asarray(0.0, dtype=dtype))

    return (
        endpoint_blocks(rows.left_body, rows.left_point, 1.0),
        endpoint_blocks(rows.right_body, rows.right_point, -1.0),
    )


def _contact_biases_and_restitution(
    v_n0: Array,
    gaps: Array,
    active: Array,
    step_size: Array,
    policy: VelocityLevelArticulatedStepPolicy,
    /,
    *,
    v_n_free: Array | None = None,
) -> tuple[Array, Array]:
    """Return ``(normal_bias, effective_compliance)`` with speculative CCD and damper gating.

    Separated speculative contacts (``gaps >= 0``) always keep unscaled
    ``gaps / step_size`` bias (never scaled by ``baumgarte_beta``) and gate
    compliant dampers strictly off whenever ``gaps + step_size * v_n >= 0``
    so bodies experience zero phantom air-damping.
    """

    dtype = gaps.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    rest = jnp.asarray(policy.restitution, dtype=dtype)
    thresh = jnp.asarray(policy.restitution_velocity_threshold, dtype=dtype)
    beta = jnp.asarray(policy.baumgarte_beta, dtype=dtype)
    comp_base = jnp.asarray(policy.contact_compliance, dtype=dtype)
    damp_base = jnp.asarray(policy.contact_damping, dtype=dtype)
    v_pred = v_n0 if v_n_free is None else v_n_free
    closing = jnp.maximum(-v_n0, zero)
    penetrating = gaps < zero
    touching_or_pen = gaps <= zero
    e_eff = jnp.where(touching_or_pen & (closing >= thresh), rest, zero)
    restitution_bias = e_eff * v_n0
    speculative_bias = gaps / step_size
    damper_active = active & (penetrating | ((gaps + step_size * v_pred) < zero))
    damp_denom = one + jnp.where(damper_active, damp_base, zero)
    comp_eff = jnp.where(damper_active, comp_base / damp_denom, zero)
    if policy.position_iterations > 0:
        pen_bias = restitution_bias
    else:
        pen_bias = restitution_bias + (beta / (step_size * damp_denom)) * gaps
    raw = jnp.where(
        penetrating, pen_bias, jnp.where(gaps == zero, restitution_bias, speculative_bias)
    )
    return jnp.where(active, raw, zero), comp_eff


def _stop_biases_and_activity(
    stops: PreparedReducedJointStops,
    q_lifted: Array,
    velocity: Array,
    step_size: Array,
    policy: VelocityLevelArticulatedStepPolicy,
    /,
) -> tuple[Array, Array, Array]:
    """Return ``(gaps, active_mask, normal_bias)`` for unilateral joint stops."""

    dtype = velocity.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    gaps = stops.gaps(q_lifted).astype(dtype)
    rates = stops.row_velocity(velocity).astype(dtype)
    margin = jnp.asarray(policy.speculative_margin, dtype=dtype)
    if policy.speed_aware_limit_margin:
        effective_gap = gaps - step_size * jnp.maximum(-rates, zero)
    else:
        effective_gap = gaps
    active = stops.row_valid & (effective_gap <= margin)
    beta = jnp.asarray(policy.baumgarte_beta, dtype=dtype)
    penetrating = gaps <= zero
    if policy.position_iterations > 0:
        pen_bias = zero
    else:
        pen_bias = (beta / step_size) * gaps
    raw = jnp.where(penetrating, pen_bias, gaps / step_size)
    return gaps, active, jnp.where(active, raw, zero)


def _se3_observation(
    articulation: PreparedReducedArticulation,
    rows: ArticulatedRouteGeometry,
    q_lifted: Array,
    geometry_revision: Array,
    material_revision: Array,
    catalogue_id: str,
    transport: ContactFrameTransport,
    /,
) -> ContactManifoldObservation:
    """Build manifold observation, attaching SE(3) anchors when SE3_ANCHORED."""

    if transport != ContactFrameTransport.SE3_ANCHORED:
        return ContactManifoldObservation(
            rows.route_keys.astype(jnp.int64),
            rows.valid,
            rows.normal,
            rows.tangent_basis,
            jnp.stack((rows.left_point, rows.right_point), axis=1),
            material_revision,
            geometry_revision,
            catalogue_id=catalogue_id,
        )
    kin = articulation.forward_kinematics(q_lifted)
    pos = kin.bodies.position
    quat = kin.bodies.orientation
    rot = kin.body_transforms[:, :3, :3]
    dtype = pos.dtype
    cap = pos.shape[0]
    ident_pose = jnp.array((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), dtype=dtype)

    def endpoint_anchor(body_ids: Array, world_pt: Array) -> tuple[Array, Array]:
        has_body = (body_ids >= 0) & (body_ids < cap)
        safe = jnp.clip(body_ids, 0, max(cap - 1, 0))
        b_pos = pos[safe]
        b_quat = quat[safe]
        b_rot = rot[safe]
        pose_body = jnp.concatenate((b_pos, b_quat), axis=-1)
        pose = jnp.where(has_body[:, None], pose_body, ident_pose[None, :])
        local = contract("cji,cj->ci", b_rot, world_pt - b_pos)
        anchor = jnp.where(has_body[:, None], local, world_pt)
        return anchor, pose

    left_anchor, left_pose = endpoint_anchor(rows.left_body, rows.left_point)
    right_anchor, right_pose = endpoint_anchor(rows.right_body, rows.right_point)
    return ContactManifoldObservation(
        rows.route_keys.astype(jnp.int64),
        rows.valid,
        rows.normal,
        rows.tangent_basis,
        jnp.stack((rows.left_point, rows.right_point), axis=1),
        material_revision,
        geometry_revision,
        catalogue_id=catalogue_id,
        left_local_anchor=left_anchor,
        right_local_anchor=right_anchor,
        left_pose=left_pose,
        right_pose=right_pose,
    )


def _distribute_patch_impulses_to_contacts(
    anchor_impulses: Array,
    anchor_valid: Array,
    anchor_tangent_basis: Array,
    member: Array,
    member_count: Array,
    normal_weights: Array,
    contact_tangent_basis_rows: Array,
    contact_active: Array,
    /,
) -> Array:
    """Distribute patch anchor tangential impulses back to member contact slots."""

    dtype = anchor_impulses.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    p_count = member.shape[0]
    masked_anchors = jnp.where(anchor_valid[:, None], anchor_impulses, zero)
    anchor_world = contract("aji,ai->aj", anchor_tangent_basis, masked_anchors)
    patch_world = jnp.sum(anchor_world.reshape((p_count, 2, 3)), axis=1)
    member_weights = jnp.where(member, normal_weights[None, :], zero)
    patch_weight_sum = jnp.sum(member_weights, axis=-1)
    has_weight = patch_weight_sum > zero
    safe_weight_sum = jnp.where(has_weight, patch_weight_sum, one)
    fractions = jnp.where(
        has_weight[:, None],
        member_weights / safe_weight_sum[:, None],
        jnp.where(member, one / member_count[:, None], zero),
    )
    contact_world = contract("pc,pj->cj", fractions, patch_world)
    contact_local = contract("cji,cj->ci", contact_tangent_basis_rows, contact_world)
    return jnp.where(contact_active[:, None], contact_local, zero)


def _anchor_tangent_body_blocks(
    body_positions: Array,
    left_body: Array,
    right_body: Array,
    anchor_pos: Array,
    t_basis: Array,
    anchor_valid: Array,
    /,
) -> tuple[Array, Array]:
    """Assemble ``(A, 2, 6)`` tangential body Jacobian blocks for patch anchors."""
    dtype = body_positions.dtype
    capacity = body_positions.shape[0]
    dirs = jnp.swapaxes(t_basis, -1, -2)  # (A, 2, 3)

    def endpoint(body_ids: Array, sign: float) -> Array:
        valid_b = (body_ids >= 0) & (body_ids < capacity)
        safe_b = jnp.clip(body_ids, 0, max(capacity - 1, 0))
        lever = anchor_pos - body_positions[safe_b]
        angular = jnp.cross(lever[:, None, :], dirs)
        block = jnp.asarray(sign, dtype=dtype) * jnp.concatenate((dirs, angular), axis=-1)
        return jnp.where(
            (anchor_valid & valid_b)[:, None, None], block, jnp.asarray(0.0, dtype=dtype)
        )

    return endpoint(left_body, 1.0), endpoint(right_body, -1.0)


def _project_2d_disk_vec(vec: Array, radius: Array, /) -> Array:
    """Radially project a 2D vector onto the closed disk ``||v||_2 <= radius``."""

    dtype = vec.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    norm_sq = jnp.sum(vec * vec)
    pos = norm_sq > zero
    norm = jnp.where(pos, jnp.sqrt(jnp.where(pos, norm_sq, one)), zero)
    r_pos = radius > zero
    exceeds = norm > radius
    scale = jnp.where(
        exceeds,
        jnp.where(r_pos & pos, radius / jnp.where(pos, norm, one), zero),
        one,
    )
    return vec * scale


def _patch_anchor_local_update(
    g_i: Array,
    v_i: Array,
    p_old: Array,
    radius_i: Array,
    valid_i: Array,
    omega: Array,
    reg: float,
    over_relaxed: bool,
    /,
) -> Array:
    """One relaxed 2D Coulomb-disk local update with feasibility projection for SOR."""

    zero = jnp.asarray(0.0, dtype=p_old.dtype)
    b_i = v_i - contract("ij,j->i", g_i, p_old)
    exact = solve_coulomb_2d_disk_subproblem(g_i, b_i, radius_i, regularization=reg)
    p_cand = p_old + omega * (exact - p_old)
    if over_relaxed:
        p_cand = _project_2d_disk_vec(p_cand, radius_i)
    return jnp.where(valid_i, p_cand, zero)


def _solve_patch_anchors_whitened(
    sparse_mass: PreparedSparseArticulatedMass,
    bilateral: PreparedBilateralConstraints | None,
    left_body: Array,
    right_body: Array,
    anchor_pos: Array,
    t_basis: Array,
    anchor_valid: Array,
    anchor_radius: Array,
    v_free_t: Array,
    iters: int,
    relaxation: float,
    reg: float,
    /,
) -> Array:
    """Run ``O(row_nnz + bilateral_rows)`` whitened PGS sweeps over 2D patch anchors."""

    dtype = v_free_t.dtype
    n_anchors = anchor_valid.shape[0]
    omega = jnp.asarray(relaxation, dtype=dtype)
    over_relaxed = relaxation > 1.0
    left_b, right_b = _anchor_tangent_body_blocks(
        sparse_mass.body_positions,
        left_body,
        right_body,
        anchor_pos,
        t_basis,
        anchor_valid,
    )
    w_rows = whiten_constraint_rows(
        sparse_mass,
        left_body,
        right_body,
        (left_b, right_b),
        valid=anchor_valid,
    )
    p0 = jnp.zeros((n_anchors, 2), dtype=dtype)
    if bilateral is not None and bilateral.row_count > 0:
        c_rows = whiten_bilateral_schur_rows(w_rows, bilateral)
        g_diag = c_rows.diagonal_blocks
        st0_bi = c_rows.initial_state(p0)

        def sweep_bi(
            idx: Array, carry: tuple[Array, tuple[Array, Array]]
        ) -> tuple[Array, tuple[Array, Array]]:
            p_t, st = carry
            p_old = p_t[idx]
            v_i = v_free_t[idx] + c_rows.block_velocity(st, idx)
            p_new = _patch_anchor_local_update(
                g_diag[idx],
                v_i,
                p_old,
                anchor_radius[idx],
                anchor_valid[idx],
                omega,
                reg,
                over_relaxed,
            )
            return p_t.at[idx].set(p_new), c_rows.update_state(st, idx, p_new - p_old)

        def outer_bi(
            _: Array, carry: tuple[Array, tuple[Array, Array]]
        ) -> tuple[Array, tuple[Array, Array]]:
            return jax.lax.fori_loop(0, n_anchors, sweep_bi, carry)

        p_final, _ = jax.lax.fori_loop(0, iters, outer_bi, (p0, st0_bi))
        return p_final

    resp = MassWhitenedContactResponse(w_rows)
    g_diag = w_rows.diagonal_blocks
    st0 = resp.initial_state(p0)

    def sweep_mw(idx: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        p_t, st = carry
        p_old = p_t[idx]
        v_i = v_free_t[idx] + resp.block_velocity(st, idx)
        p_new = _patch_anchor_local_update(
            g_diag[idx],
            v_i,
            p_old,
            anchor_radius[idx],
            anchor_valid[idx],
            omega,
            reg,
            over_relaxed,
        )
        return p_t.at[idx].set(p_new), resp.update_state(st, idx, p_new - p_old)

    def outer_mw(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        return jax.lax.fori_loop(0, n_anchors, sweep_mw, carry)

    p_final, _ = jax.lax.fori_loop(0, iters, outer_mw, (p0, st0))
    return p_final


def _solve_patch_anchors_probed(
    inv_mass_op: AbstractLinearOperator,
    v_after_normal: Array,
    anchor_valid: Array,
    anchor_radius: Array,
    anchor_tangent_vel: Callable[[Array], Array],
    anchor_pullback: Callable[[Array], Array],
    iters: int,
    relaxation: float,
    reg: float,
    /,
) -> Array:
    """Fallback operator-probed PGS sweeps over 2D patch anchors."""

    dtype = v_after_normal.dtype
    n_anchors = anchor_valid.shape[0]
    omega = jnp.asarray(relaxation, dtype=dtype)
    over_relaxed = relaxation > 1.0

    def probe_anchor(idx: Array) -> Array:
        e0 = jnp.zeros((n_anchors, 2), dtype=dtype).at[idx, 0].set(1.0)
        e1 = jnp.zeros((n_anchors, 2), dtype=dtype).at[idx, 1].set(1.0)
        c0 = anchor_tangent_vel(inv_mass_op.mv(anchor_pullback(e0)))[idx]
        c1 = anchor_tangent_vel(inv_mass_op.mv(anchor_pullback(e1)))[idx]
        return jnp.stack((c0, c1), axis=-1)

    g_diag = jax.lax.map(probe_anchor, jnp.arange(n_anchors, dtype=jnp.int32))

    def sweep_anchor(idx: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        p_t, vel = carry
        p_old = p_t[idx]
        v_i = anchor_tangent_vel(vel)[idx]
        p_new = _patch_anchor_local_update(
            g_diag[idx],
            v_i,
            p_old,
            anchor_radius[idx],
            anchor_valid[idx],
            omega,
            reg,
            over_relaxed,
        )
        delta_all = jnp.zeros_like(p_t).at[idx].set(p_new - p_old)
        vel_next = vel + inv_mass_op.mv(anchor_pullback(delta_all))
        return p_t.at[idx].set(p_new), vel_next

    def outer(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        return jax.lax.fori_loop(0, n_anchors, sweep_anchor, carry)

    p_final, _ = jax.lax.fori_loop(
        0, iters, outer, (jnp.zeros((n_anchors, 2), dtype=dtype), v_after_normal)
    )
    return p_final


def _solve_patch_anchor_friction(
    articulation: PreparedReducedArticulation,
    geometry: ArticulatedCollisionGeometry,
    inv_mass_op: AbstractLinearOperator,
    q_lifted: Array,
    v_after_normal: Array,
    patches: ContactFrictionPatchResult,
    contact_mu: Array,
    contact_active: Array,
    normal_weights: Array,
    contact_tangent_basis_rows: Array,
    policy: VelocityLevelArticulatedStepPolicy,
    /,
    *,
    sparse_mass: PreparedSparseArticulatedMass | None = None,
    bilateral: PreparedBilateralConstraints | None = None,
) -> tuple[Array, Array, Array]:
    """Solve pooled 2-anchor tangential friction impulses on coplanar patches.

    When ``sparse_mass`` is available, runs in ``O(row_nnz + bilateral_rows)``
    via whitened factored state updates rather than O(A²) Delassus probing.
    """

    dtype = v_after_normal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    p_count = patches.patch_valid.shape[0]
    c_cap = contact_active.shape[0]
    n_anchors = p_count * 2
    if n_anchors == 0:
        return (
            jnp.zeros((articulation.nv,), dtype=dtype),
            jnp.zeros((c_cap, 2), dtype=dtype),
            jnp.asarray(True),
        )

    patch_ids = jnp.arange(p_count, dtype=jnp.int32)[:, None]
    member = (
        patches.patch_valid[:, None]
        & contact_active[None, :]
        & (patches.contact_to_patch[None, :] == patch_ids)
    )
    member_count = jnp.maximum(jnp.sum(member.astype(dtype), axis=-1), 1.0)
    patch_mu = (
        jnp.sum(jnp.where(member, contact_mu[None, :], zero), axis=-1) / member_count
    )

    anchor_valid = patches.anchor_valid.reshape((n_anchors,))
    anchor_pos = patches.anchor_positions.reshape((n_anchors, 3))
    anchor_mu = jnp.repeat(patch_mu, 2)
    anchor_radius = anchor_mu * jnp.maximum(
        patches.anchor_normal_weights.reshape((n_anchors,)), zero
    )
    left_body = jnp.repeat(patches.patch_body_pairs[:, 0], 2)
    right_body = jnp.repeat(patches.patch_body_pairs[:, 1], 2)
    normals = jnp.repeat(patches.patch_normal, 2, axis=0)
    safe_n = jnp.where(
        anchor_valid[:, None],
        normals,
        jnp.broadcast_to(jnp.array((0.0, 0.0, 1.0), dtype=dtype), (n_anchors, 3)),
    )
    t_basis = contact_tangent_basis(safe_n)  # (A, 3, 2)

    def anchor_tangent_vel(vel: Array) -> Array:
        v_l = geometry.point_velocities(
            articulation, q_lifted, vel, left_body, anchor_pos
        )
        v_r = geometry.point_velocities(
            articulation, q_lifted, vel, right_body, anchor_pos
        )
        vt = contract("aji,aj->ai", t_basis, v_l - v_r)
        return jnp.where(anchor_valid[:, None], vt, zero)

    def anchor_pullback(imp_t: Array) -> Array:
        masked = jnp.where(anchor_valid[:, None], imp_t, zero)
        force = contract("aji,ai->aj", t_basis, masked)
        return geometry.point_force_pullback(
            articulation,
            q_lifted,
            jnp.concatenate((left_body, right_body)),
            jnp.concatenate((anchor_pos, anchor_pos)),
            jnp.concatenate((force, -force)),
        )

    reg = float(policy.cone_solver.regularization)
    relax = float(policy.cone_solver.relaxation)
    iters = max(1, policy.velocity_iterations // 2)
    if sparse_mass is not None:
        p_final = _solve_patch_anchors_whitened(
            sparse_mass,
            bilateral,
            left_body,
            right_body,
            anchor_pos,
            t_basis,
            anchor_valid,
            anchor_radius,
            anchor_tangent_vel(v_after_normal),
            iters,
            relax,
            reg,
        )
    else:
        p_final = _solve_patch_anchors_probed(
            inv_mass_op,
            v_after_normal,
            anchor_valid,
            anchor_radius,
            anchor_tangent_vel,
            anchor_pullback,
            iters,
            relax,
            reg,
        )
    tau_friction = anchor_pullback(p_final)
    contact_t_imp = _distribute_patch_impulses_to_contacts(
        p_final,
        anchor_valid,
        t_basis,
        member,
        member_count,
        normal_weights,
        contact_tangent_basis_rows,
        contact_active,
    )
    ok = jnp.all(jnp.isfinite(tau_friction)) & jnp.all(jnp.isfinite(contact_t_imp))
    return tau_friction, contact_t_imp, ok


def _prepare_velocity_layouts(
    contact_capacity: int,
    stop_capacity: int,
    extra: _ExtraBlockCounts,
    has_geometry: bool,
    has_friction_patches: bool,
    enable_torsional_friction: bool,
    history_capacity: int | None,
    /,
) -> tuple[ContactBlockLayout | None, ContactBlockLayout | None, int]:
    layout = _build_coupled_layout(
        contact_capacity,
        stop_capacity,
        extra,
        contacts_normal_only=has_friction_patches,
        enable_torsional_friction=enable_torsional_friction,
    )
    pos_extra = _ExtraBlockCounts(
        0,
        0,
        0,
        multidof_limit=extra.multidof_limit,
        fixed_tendon_limit=extra.fixed_tendon_limit,
        spatial_tendon_limit=extra.spatial_tendon_limit,
    )
    normal_only_layout = _build_coupled_layout(
        contact_capacity,
        stop_capacity,
        pos_extra,
        contacts_normal_only=True,
        enable_torsional_friction=False,
    )
    history = (
        0
        if not has_geometry
        else (contact_capacity if history_capacity is None else int(history_capacity))
    )
    if has_geometry and history < 1:
        raise ValueError("history_capacity must be positive.")
    return layout, normal_only_layout, history


def _velocity_step_fingerprint(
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
    loop_graph: PreparedRigidJointGraph | None,
    mimics: MimicJointCouplingPlan | None,
    policy: VelocityLevelArticulatedStepPolicy,
    mode: ArticulatedActuationMode,
    history: int,
    /,
    *,
    multidof_limits: PreparedD6JointLimits | None = None,
    multidof_drives: PreparedMultiDOFJointDrives | None = None,
    multidof_damping: PreparedMultiDOFJointDamping | None = None,
    multidof_friction: PreparedMultiDOFJointFriction | None = None,
    multidof_velocity_limits: PreparedMultiDOFVelocityLimits | None = None,
    fixed_tendons: PreparedFixedTendon | None = None,
    spatial_tendons: PreparedSpatialTendon | None = None,
    electromechanical_motors: PreparedElectromechanicalJointMotors | None = None,
) -> str:
    payload: dict[str, object] = {
        "kind": "prepared-velocity-articulated-step",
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
        "loop_graph": None if loop_graph is None else loop_graph.prepared_id,
        "mimics": None if mimics is None else mimics.plan_id,
        "policy": policy.policy_id,
        "actuation_mode": int(mode),
        "history_capacity": history,
    }
    if any(
        owner is not None
        for owner in (
            multidof_limits,
            multidof_drives,
            multidof_damping,
            multidof_friction,
            multidof_velocity_limits,
            fixed_tendons,
            spatial_tendons,
            electromechanical_motors,
        )
    ):
        payload.update(
            {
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
            }
        )
    return canonical_fingerprint(payload)


def _normalize_torsional_table(
    torsional_friction: ConvertibleToArray | None,
    shape: tuple[int, int],
    dtype: np.dtype,
    /,
) -> Array:
    if torsional_friction is None:
        return jnp.zeros(shape, dtype=dtype)
    raw = np.asarray(torsional_friction, dtype=np.float64)
    if raw.ndim == 0:
        table = np.full(shape, float(raw), dtype=np.float64)
    elif raw.shape == shape:
        table = raw
    else:
        raise ValueError(
            "torsional_friction must be scalar or match material table shape."
        )
    if np.any(~np.isfinite(table)) or np.any(table < 0.0):
        raise ValueError("torsional_friction entries must be finite and nonnegative.")
    return jnp.asarray(table, dtype=dtype)


@final
class PreparedVelocityArticulatedStep(StrictModule, NonTrainableState):
    """Prepared opt-in velocity-level articulated contact step."""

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
    sparse_topology: ArticulatedSparseTopology | None
    policy: VelocityLevelArticulatedStepPolicy
    layout: ContactBlockLayout | None
    normal_only_layout: ContactBlockLayout | None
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
        policy: VelocityLevelArticulatedStepPolicy,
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
        _validate_velocity_owners(
            articulation,
            coordinates,
            policy,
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
        contact_capacity = contact.contact_capacity
        stop_capacity = 0 if stops is None else stops.capacity
        extra = _extra_block_counts(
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
        use_torsional = (
            policy.enable_torsional_friction and policy.friction_patches is None
        )
        layout, normal_only_layout, history = _prepare_velocity_layouts(
            contact_capacity,
            stop_capacity,
            extra,
            contact.geometry is not None,
            policy.friction_patches is not None,
            use_torsional,
            history_capacity,
        )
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
        self.sparse_topology = (
            ArticulatedSparseTopology.from_articulation(articulation)
            if policy.use_sparse_mass
            else None
        )
        self.policy = policy
        self.layout, self.normal_only_layout = layout, normal_only_layout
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
        self.contact_capacity, self.stop_capacity = contact_capacity, stop_capacity
        self.extra_counts, self.history_capacity = extra, history
        self.block_width = 4 if use_torsional else 3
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
        self.step_id = _velocity_step_fingerprint(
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
            loop_graph,
            mimics,
            policy,
            mode,
            history,
            multidof_limits=multidof_limits,
            multidof_drives=multidof_drives,
            multidof_damping=multidof_damping,
            multidof_friction=multidof_friction,
            multidof_velocity_limits=multidof_velocity_limits,
            fixed_tendons=fixed_tendons,
            spatial_tendons=spatial_tendons,
            electromechanical_motors=electromechanical_motors,
        )

    @property
    def participant(self) -> ArticulatedPrimitiveContactParticipant | None:
        return None if self.scene is None else _scene_participant(self.scene)

    @property
    def articulation(self) -> PreparedReducedArticulation:
        participant = self.participant
        if participant is None:
            if self._articulation is None:
                raise RuntimeError("A contact-free step must own its articulation.")
            return self._articulation
        if self._articulation is not None:
            raise RuntimeError(
                "A step with a contact scene must not store a second articulation."
            )
        return participant.articulation

    @property
    def geometry(self) -> ArticulatedCollisionGeometry | None:
        participant = self.participant
        return None if participant is None else participant.geometry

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

    def _held_efforts_and_diagonal(
        self,
        q_lifted: Array,
        velocity: Array,
        actuation: Array,
        step_size: Array,
        drive_target_position: Array | None,
        drive_target_velocity: Array | None,
        /,
        *,
        md_drive_q_tgt: Array | None = None,
        md_drive_v_tgt: Array | None = None,
        motor_voltage: Array | None = None,
        motor_current: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        dtype = velocity.dtype
        nv = self.articulation.nv
        effort = jnp.zeros((nv,), dtype=dtype)
        diag = jnp.zeros((nv,), dtype=dtype)
        ok = jnp.asarray(True)
        match self.actuation_mode:
            case ArticulatedActuationMode.MAPPED_MOTORS:
                if self.motors is None:
                    raise RuntimeError("Mapped actuation has no prepared motor law.")
                motor = self.motors.evaluate(actuation, velocity)
                effort = effort + motor.generalized_effort.astype(dtype)
                ok = ok & motor.successful
            case ArticulatedActuationMode.GENERALIZED_EFFORT:
                effort = effort + actuation.astype(dtype)
                ok = ok & jnp.all(jnp.isfinite(actuation))
            case ArticulatedActuationMode.AUTONOMOUS:
                pass
            case unknown:
                assert_never(unknown)
        if self.damping is not None:
            damp = self.damping.evaluate(velocity)
            effort = effort + damp.generalized_effort.astype(dtype)
            ok = ok & damp.successful
            if self.damping.plan.implicit:
                diag = diag + self.damping.diagonal_augmentation(step_size).astype(dtype)
        if self.multidof_damping is not None:
            md_damp = self.multidof_damping.evaluate(velocity)
            effort = effort + md_damp.generalized_effort.astype(dtype)
            ok = ok & md_damp.successful
            if self.multidof_damping.plan.implicit:
                diag = diag + self.multidof_damping.diagonal_augmentation(
                    step_size
                ).astype(dtype)
        if self.armature is not None:
            diag = diag + self.armature.diagonal_augmentation(dtype)
        if self.drives is not None and self.drives.plan.mode == "implicit-diagonal":
            count = self.drives.plan.count
            q_tgt = (
                jnp.zeros((count,), dtype=dtype)
                if drive_target_position is None
                else jnp.asarray(drive_target_position, dtype=dtype)
            )
            v_tgt = (
                jnp.zeros((count,), dtype=dtype)
                if drive_target_velocity is None
                else jnp.asarray(drive_target_velocity, dtype=dtype)
            )
            d_drive, e_drive = self.drives.implicit_terms(
                q_lifted, velocity, q_tgt, v_tgt, step_size
            )
            diag = diag + d_drive.astype(dtype)
            effort = effort + e_drive.astype(dtype)
            ok = ok & jnp.all(jnp.isfinite(q_tgt)) & jnp.all(jnp.isfinite(v_tgt))
        if (
            self.multidof_drives is not None
            and self.multidof_drives.plan.mode == "implicit-diagonal"
        ):
            d_md, e_md = self.multidof_drives.implicit_terms(
                q_lifted,
                velocity,
                step_size,
                target_orientation=md_drive_q_tgt,
                target_angular_velocity=md_drive_v_tgt,
            )
            diag = diag + d_md.astype(dtype)
            effort = effort + e_md.astype(dtype)
        if self.electromechanical_motors is not None and motor_voltage is not None:
            if motor_current is not None:
                em_dyn = self.electromechanical_motors.step_dynamic(
                    motor_current, motor_voltage, velocity, step_size
                )
                effort = effort + em_dyn.generalized_effort.astype(dtype)
                ok = ok & em_dyn.successful
            else:
                em_qs = self.electromechanical_motors.evaluate_quasistatic(
                    motor_voltage, velocity
                )
                effort = effort + em_qs.generalized_effort.astype(dtype)
                ok = ok & em_qs.successful
        return effort, diag, ok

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

    def _trajectory(
        self, start: Array, velocity: Array, step_size: Array, revision: Array, /
    ) -> ArticulatedContactTrajectory:
        participant = self.participant
        if participant is None:
            raise RuntimeError("Contact trajectories require a prepared participant.")
        return participant.trajectory(start, velocity, step_size, revision=revision)

    def _search(
        self,
        trajectory: ArticulatedContactTrajectory,
        /,
        *,
        body_inflation: Array | None = None,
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

    def _eval_multidof_and_tendon_rows(
        self,
        q_lifted: Array,
        v0: Array,
        dt: Array,
        mass_factor: ArticulatedMassFactor,
        md_drive_q_tgt: Array | None,
        md_drive_v_tgt: Array | None,
        /,
    ) -> _MultidofTendonEvaluations:
        d6_lim = (
            None
            if self.multidof_limits is None
            else self.multidof_limits.evaluate(
                q_lifted, margin=self.policy.speculative_margin
            )
        )
        md_box = (
            None
            if (
                self.multidof_drives is None
                or self.multidof_drives.plan.mode != "box-constrained"
            )
            else self.multidof_drives.box_constraint_rows(
                q_lifted,
                v0,
                dt,
                target_orientation=md_drive_q_tgt,
                target_angular_velocity=md_drive_v_tgt,
            )
        )
        md_vel = (
            None
            if self.multidof_velocity_limits is None
            else self.multidof_velocity_limits.evaluate_rows(v0)
        )
        ft_rows = (
            None
            if self.fixed_tendons is None
            else self.fixed_tendons.constraint_rows(
                q_lifted,
                v0,
                dt,
                mass_factor,
                articulation=self.articulation,
                activation_margin=self.policy.speculative_margin,
            )
        )
        st_rows = (
            None
            if self.spatial_tendons is None
            else self.spatial_tendons.constraint_rows(
                q_lifted,
                v0,
                dt,
                mass_factor,
                activation_margin=self.policy.speculative_margin,
            )
        )
        return _MultidofTendonEvaluations(d6_lim, md_box, md_vel, ft_rows, st_rows)

    def _eval_extra_row_blocks(
        self,
        velocity: Array,
        extras: _ExtraBlockCounts,
        evals: _MultidofTendonEvaluations,
        width: int,
        /,
    ) -> list[Array]:
        dtype = velocity.dtype
        blocks: list[Array] = []

        def pad_scalar(rate: Array) -> Array:
            return jnp.zeros((rate.shape[0], width), dtype=dtype).at[:, 0].set(rate)

        if self.drives is not None and extras.drive_box > 0:
            blocks.append(pad_scalar(velocity[self.drives.v_dof_indices]))
        if self.joint_friction is not None and extras.friction_box > 0:
            blocks.append(pad_scalar(velocity[self.joint_friction.v_dof_indices]))
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            blocks.append(pad_scalar(self.velocity_limits.row_velocity(velocity)))
        if evals.d6_limits is not None and extras.multidof_limit > 0:
            blocks.append(
                pad_scalar(
                    contract("mn,n->m", evals.d6_limits.jacobian.astype(dtype), velocity)
                )
            )
        if evals.md_drive_box is not None and extras.multidof_drive_box > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m", evals.md_drive_box.jacobian.astype(dtype), velocity
                    )
                )
            )
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            blocks.append(pad_scalar(velocity[self.multidof_friction.v_dof_indices]))
        if evals.md_vel_limits is not None and extras.multidof_velocity_limit > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m", evals.md_vel_limits.jacobian.astype(dtype), velocity
                    )
                )
            )
        if evals.fixed_tendon_rows is not None and extras.fixed_tendon_spring > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m",
                        evals.fixed_tendon_rows.spring_jacobian.astype(dtype),
                        velocity,
                    )
                )
            )
        if evals.fixed_tendon_rows is not None and extras.fixed_tendon_limit > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m",
                        evals.fixed_tendon_rows.limit_jacobian.astype(dtype),
                        velocity,
                    )
                )
            )
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_spring > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m",
                        evals.spatial_tendon_rows.spring_jacobian.astype(dtype),
                        velocity,
                    )
                )
            )
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_limit > 0:
            blocks.append(
                pad_scalar(
                    contract(
                        "mn,n->m",
                        evals.spatial_tendon_rows.limit_jacobian.astype(dtype),
                        velocity,
                    )
                )
            )
        return blocks

    def _pullback_extra_row_blocks(
        self,
        impulse: Array,
        cursor: int,
        extras: _ExtraBlockCounts,
        evals: _MultidofTendonEvaluations,
        nv: int,
        /,
    ) -> Array:
        dtype = impulse.dtype
        effort = jnp.zeros((nv,), dtype=dtype)
        if self.drives is not None and extras.drive_box > 0:
            effort = effort.at[self.drives.v_dof_indices].add(
                impulse[cursor : cursor + extras.drive_box, 0]
            )
            cursor += extras.drive_box
        if self.joint_friction is not None and extras.friction_box > 0:
            effort = effort.at[self.joint_friction.v_dof_indices].add(
                impulse[cursor : cursor + extras.friction_box, 0]
            )
            cursor += extras.friction_box
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            effort = effort + self.velocity_limits.generalized_impulse(
                impulse[cursor : cursor + extras.velocity_limit, 0]
            )
            cursor += extras.velocity_limit
        if evals.d6_limits is not None and extras.multidof_limit > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.d6_limits.jacobian.astype(dtype),
                impulse[cursor : cursor + extras.multidof_limit, 0],
            )
            cursor += extras.multidof_limit
        if evals.md_drive_box is not None and extras.multidof_drive_box > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.md_drive_box.jacobian.astype(dtype),
                impulse[cursor : cursor + extras.multidof_drive_box, 0],
            )
            cursor += extras.multidof_drive_box
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            effort = effort.at[self.multidof_friction.v_dof_indices].add(
                impulse[cursor : cursor + extras.multidof_friction_box, 0]
            )
            cursor += extras.multidof_friction_box
        if evals.md_vel_limits is not None and extras.multidof_velocity_limit > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.md_vel_limits.jacobian.astype(dtype),
                impulse[cursor : cursor + extras.multidof_velocity_limit, 0],
            )
            cursor += extras.multidof_velocity_limit
        if evals.fixed_tendon_rows is not None and extras.fixed_tendon_spring > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.fixed_tendon_rows.spring_jacobian.astype(dtype),
                impulse[cursor : cursor + extras.fixed_tendon_spring, 0],
            )
            cursor += extras.fixed_tendon_spring
        if evals.fixed_tendon_rows is not None and extras.fixed_tendon_limit > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.fixed_tendon_rows.limit_jacobian.astype(dtype),
                impulse[cursor : cursor + extras.fixed_tendon_limit, 0],
            )
            cursor += extras.fixed_tendon_limit
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_spring > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.spatial_tendon_rows.spring_jacobian.astype(dtype),
                impulse[cursor : cursor + extras.spatial_tendon_spring, 0],
            )
            cursor += extras.spatial_tendon_spring
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_limit > 0:
            effort = effort + contract(
                "mn,m->n",
                evals.spatial_tendon_rows.limit_jacobian.astype(dtype),
                impulse[cursor : cursor + extras.spatial_tendon_limit, 0],
            )
        return effort

    def _row_operator(
        self,
        rows: ArticulatedRouteGeometry | None,
        configuration: Array,
        evals: _MultidofTendonEvaluations,
        include_extras: bool,
        /,
    ) -> FunctionLinearOperator:
        dtype = self.dtype
        nv = self.articulation.nv
        contacts = self.contact_capacity
        stops = self.stop_capacity
        if include_extras:
            extras = self.extra_counts
            width = self.block_width
        else:
            extras = _ExtraBlockCounts(
                0,
                0,
                0,
                multidof_limit=self.extra_counts.multidof_limit,
                fixed_tendon_limit=self.extra_counts.fixed_tendon_limit,
                spatial_tendon_limit=self.extra_counts.spatial_tendon_limit,
            )
            width = 3
        include_tors = width == 4
        total_blocks = contacts + stops + extras.total
        space = contact_cone_space(total_blocks, width, dtype)

        def action(velocity: Array) -> Array:
            blocks: list[Array] = []
            if rows is not None:
                blocks.append(
                    self._contact_rates(
                        rows, configuration, velocity, include_torsional=include_tors
                    )
                )
            if self.stops is not None:
                rate = self.stops.row_velocity(velocity)
                blocks.append(
                    jnp.zeros((stops, width), dtype=velocity.dtype).at[:, 0].set(rate)
                )
            blocks.extend(self._eval_extra_row_blocks(velocity, extras, evals, width))
            return jnp.concatenate(blocks, axis=0)

        def transpose_action(impulse: Array) -> Array:
            effort = jnp.zeros((nv,), dtype=impulse.dtype)
            cursor = 0
            if rows is not None:
                effort = effort + self._contact_pullback(
                    rows,
                    configuration,
                    impulse[cursor : cursor + contacts],
                    include_torsional=include_tors,
                )
                cursor += contacts
            if self.stops is not None:
                effort = effort + self.stops.generalized_impulse(
                    impulse[cursor : cursor + stops, 0]
                )
                cursor += stops
            effort = effort + self._pullback_extra_row_blocks(
                impulse, cursor, extras, evals, nv
            )
            return effort

        return FunctionLinearOperator(
            action,
            source=self.articulation.generalized_velocity_space,
            target=space,
            transpose_action=transpose_action,
            operator_id=f"{self.step_id}:velocity-rows:{int(include_extras)}:{width}",
        )

    def _whiten_extra_rows(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        extras: _ExtraBlockCounts,
        evals: _MultidofTendonEvaluations,
        valid_vec: Array,
        cursor: int,
        /,
    ) -> list[MassWhitenedRows]:
        dtype = sparse_mass.velocity_space.dtype
        parts: list[MassWhitenedRows] = []
        if self.drives is not None and extras.drive_box > 0:
            n = extras.drive_box
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.drives.v_dof_indices,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if self.joint_friction is not None and extras.friction_box > 0:
            n = extras.friction_box
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.joint_friction.v_dof_indices,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            n = extras.velocity_limit
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.velocity_limits.row_dof,
                    dof_weights=self.velocity_limits.row_sign.astype(dtype),
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if evals.d6_limits is not None and extras.multidof_limit > 0:
            n = extras.multidof_limit
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=evals.d6_limits.dof_indices,
                    dof_weights=evals.d6_limits.dof_weights.astype(dtype),
                    dof_mask=evals.d6_limits.dof_mask,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if evals.md_drive_box is not None and extras.multidof_drive_box > 0:
            n = extras.multidof_drive_box
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=evals.md_drive_box.dof_indices,
                    dof_weights=evals.md_drive_box.dof_weights.astype(dtype),
                    dof_mask=evals.md_drive_box.dof_mask,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            n = extras.multidof_friction_box
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.multidof_friction.v_dof_indices,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if evals.md_vel_limits is not None and extras.multidof_velocity_limit > 0:
            n = extras.multidof_velocity_limit
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=evals.md_vel_limits.dof_indices,
                    dof_weights=evals.md_vel_limits.dof_weights.astype(dtype),
                    dof_mask=evals.md_vel_limits.dof_mask,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if (
            self.fixed_tendons is not None
            and evals.fixed_tendon_rows is not None
            and extras.fixed_tendon_spring > 0
        ):
            n = extras.fixed_tendon_spring
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.fixed_tendons.v_dof_indices,
                    dof_weights=self.fixed_tendons.coefficients.astype(dtype),
                    dof_mask=self.fixed_tendons.slot_mask,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if (
            self.fixed_tendons is not None
            and evals.fixed_tendon_rows is not None
            and extras.fixed_tendon_limit > 0
        ):
            n = extras.fixed_tendon_limit
            t_cnt = self.fixed_tendons.tendon_count
            ft_idx = jnp.repeat(self.fixed_tendons.v_dof_indices, 2, axis=0)
            ft_mask = jnp.repeat(self.fixed_tendons.slot_mask, 2, axis=0)
            signs = jnp.tile(jnp.asarray((1.0, -1.0), dtype=dtype), t_cnt)[:, None]
            ft_w = (
                jnp.repeat(self.fixed_tendons.coefficients.astype(dtype), 2, axis=0)
                * signs
            )
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=ft_idx,
                    dof_weights=ft_w,
                    dof_mask=ft_mask,
                    valid=valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_spring > 0:
            n = extras.spatial_tendon_spring
            parts.append(
                _whiten_dense_jacobian_rows(
                    sparse_mass,
                    evals.spatial_tendon_rows.spring_jacobian,
                    valid_vec[cursor : cursor + n],
                )
            )
            cursor += n
        if evals.spatial_tendon_rows is not None and extras.spatial_tendon_limit > 0:
            n = extras.spatial_tendon_limit
            parts.append(
                _whiten_dense_jacobian_rows(
                    sparse_mass,
                    evals.spatial_tendon_rows.limit_jacobian,
                    valid_vec[cursor : cursor + n],
                )
            )
        return parts

    def _whiten_block_rows(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        rows: ArticulatedRouteGeometry | None,
        evals: _MultidofTendonEvaluations,
        valid_vec: Array,
        include_extras: bool,
        /,
    ) -> MassWhitenedRows:
        dtype = sparse_mass.velocity_space.dtype
        if include_extras:
            extras = self.extra_counts
            width = self.block_width
        else:
            extras = _ExtraBlockCounts(
                0,
                0,
                0,
                multidof_limit=self.extra_counts.multidof_limit,
                fixed_tendon_limit=self.extra_counts.fixed_tendon_limit,
                spatial_tendon_limit=self.extra_counts.spatial_tendon_limit,
            )
            width = 3
        parts: list[MassWhitenedRows] = []
        cursor = 0
        if rows is not None and self.contact_capacity > 0:
            c_cap = self.contact_capacity
            left_b, right_b = _contact_body_jacobian_blocks(
                sparse_mass.body_positions, rows, include_torsional=(width == 4)
            )
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    rows.left_body,
                    rows.right_body,
                    (left_b, right_b),
                    valid=valid_vec[:c_cap],
                )
            )
            cursor += c_cap
        if self.stops is not None and self.stop_capacity > 0:
            s_cap = self.stop_capacity
            parts.append(
                whiten_constraint_rows(
                    sparse_mass,
                    dof_indices=self.stops.row_dof,
                    dof_weights=self.stops.row_sign.astype(dtype),
                    valid=valid_vec[cursor : cursor + s_cap],
                )
            )
            cursor += s_cap
        parts.extend(
            self._whiten_extra_rows(sparse_mass, extras, evals, valid_vec, cursor)
        )
        return _concat_whitened_rows(parts, width, sparse_mass.nv, dtype)

    def _solve_mosaic_contact_path(
        self,
        sparse_mass: PreparedSparseArticulatedMass,
        rows: ArticulatedRouteGeometry,
        q_lifted: Array,
        v0: Array,
        v_free: Array,
        dt: Array,
        warm_start: Array,
        body_inflation: Array | None,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Run pure-contact velocity + split-impulse solves via Mosaic-lowered PGS."""

        dtype = v_free.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        c_cap = self.contact_capacity
        width = self.block_width
        include_tors = width == 4
        base_margin = jnp.asarray(self.policy.speculative_margin, dtype=dtype)
        pair_margin = (
            base_margin
            if body_inflation is None
            else _pair_speculative_margins(
                body_inflation, rows.left_body, rows.right_body, base_margin
            )
        )
        contact_active = rows.valid & (rows.gap <= pair_margin)
        mu_s = self.static_friction_table[rows.left_material, rows.right_material]
        mu_d = self.dynamic_friction_table[rows.left_material, rows.right_material]
        mu_tors_tbl = self.torsional_friction_table[
            rows.left_material, rows.right_material
        ]
        mat_ok = jnp.all(
            ~contact_active
            | self.material_available[rows.left_material, rows.right_material]
        )
        left_b, right_b = _contact_body_jacobian_blocks(
            sparse_mass.body_positions, rows, include_torsional=include_tors
        )
        whitened = whiten_constraint_rows(
            sparse_mass,
            rows.left_body,
            rows.right_body,
            (left_b, right_b),
            valid=contact_active,
        )
        rates_0 = self._contact_rates(rows, q_lifted, v0, include_torsional=include_tors)
        rates_free = self._contact_rates(
            rows, q_lifted, v_free, include_torsional=include_tors
        )
        bias_n, comp_eff = _contact_biases_and_restitution(
            rates_0[:, 0],
            rows.gap,
            contact_active,
            dt,
            self.policy,
            v_n_free=rates_free[:, 0],
        )
        free_vel = rates_free.at[:, 0].add(bias_n)
        compliance = jnp.zeros((c_cap, width), dtype=dtype).at[:, 0].set(comp_eff)
        adhesion = jnp.zeros((c_cap,), dtype=dtype)
        symmetric = self.policy.cone_solver.sweep_order == "symmetric-gauss-seidel"
        slab_scale: Array | None = None
        if (
            self.policy.active_slab_policy is not None
            and self.policy.active_slab_policy.enable_dynamic_mass_splitting
        ):
            slab_scale = compute_active_slab_scales(
                rows.left_body,
                rows.right_body,
                contact_active,
                max_slabs=self.policy.active_slab_policy.max_slabs,
                body_count=self.articulation.graph.bodies.capacity,
                dtype=dtype,
            )
        law_kinds = (
            jnp.full((c_cap,), int(ContactBlockLaw.COULOMB_TORSIONAL), dtype=jnp.int32)
            if include_tors
            else None
        )
        mu_tors = (
            _compute_torsional_friction_coefficients(
                rows.gap,
                mu_d,
                mu_tors_tbl,
                self.policy.min_torsional_patch_radius,
                self.policy.torsional_patch_radius,
            )
            if include_tors
            else None
        )
        impulses, y_mom = pgs_whitened_sweep(
            whitened.z_values,
            whitened.z_dofs,
            whitened.z_mask,
            whitened.diagonal_blocks,
            free_vel,
            compliance,
            mu_d,
            adhesion,
            contact_active,
            warm_start,
            dof_count=sparse_mass.nv,
            iterations=self.policy.velocity_iterations,
            relaxation=self.policy.cone_solver.relaxation,
            regularization=self.policy.cone_solver.regularization,
            symmetric=symmetric,
            law_kinds=law_kinds,
            static_friction=mu_s if self._has_distinct_static_friction else None,
            torsional_friction=mu_tors,
            slab_scale=slab_scale,
            local_solver=self.policy.cone_solver.local_solver,
        )
        dv_vel = sparse_mass.generalized_velocity_delta(y_mom)
        dv_pos = jnp.zeros((sparse_mass.nv,), dtype=dtype)
        if self.policy.position_iterations > 0:
            pen_active = contact_active & (rows.gap < zero)
            pos_bias = jnp.where(
                pen_active,
                jnp.asarray(self.policy.baumgarte_beta, dtype=dtype) * (rows.gap / dt),
                zero,
            )
            pos_free = jnp.zeros((c_cap, 3), dtype=dtype).at[:, 0].set(pos_bias)
            _, y_pos = pgs_whitened_sweep(
                whitened.z_values[:, :3, :],
                whitened.z_dofs,
                whitened.z_mask,
                whitened.diagonal_blocks[:, :3, :3],
                pos_free,
                jnp.zeros((c_cap, 3), dtype=dtype),
                jnp.zeros((c_cap,), dtype=dtype),
                adhesion,
                pen_active,
                jnp.zeros((c_cap, 3), dtype=dtype),
                dof_count=sparse_mass.nv,
                iterations=self.policy.position_iterations,
                relaxation=self.policy.cone_solver.relaxation,
                regularization=self.policy.cone_solver.regularization,
                symmetric=symmetric,
                slab_scale=slab_scale,
            )
            dv_pos = sparse_mass.generalized_velocity_delta(y_pos)
        ok = (
            mat_ok
            & whitened.finite
            & jnp.all(jnp.isfinite(impulses))
            & jnp.all(jnp.isfinite(dv_vel))
            & jnp.all(jnp.isfinite(dv_pos))
        )
        return impulses, dv_vel, dv_pos, contact_active, ok

    def _build_coupled_block_parts(
        self,
        rows: ArticulatedRouteGeometry | None,
        q_lifted: Array,
        v0: Array,
        v_free_eff: Array,
        a0: Array,
        gravity: Array,
        dt: Array,
        warm_contacts: Array,
        warm_stops: Array,
        drive_target_position: Array | None,
        drive_target_velocity: Array | None,
        body_inflation: Array | None,
        evals: _MultidofTendonEvaluations,
        /,
    ) -> tuple[
        dict[str, list[Array]],
        Array,
        Array,
        Array,
        Array,
    ]:
        dtype = v0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        width = self.block_width
        include_tors = width == 4
        c_cap = self.contact_capacity
        s_cap = self.stop_capacity
        parts: dict[str, list[Array]] = {
            "keys": [],
            "valid": [],
            "bias": [],
            "comp": [],
            "mu_s": [],
            "mu_d": [],
            "mu_tors": [],
            "lo": [],
            "hi": [],
            "avail": [],
            "warm": [],
        }
        contact_active = jnp.zeros((c_cap,), dtype=jnp.bool_)
        contact_mu_d = jnp.zeros((c_cap,), dtype=dtype)
        stop_active = jnp.zeros((s_cap,), dtype=jnp.bool_)
        stop_gaps = jnp.zeros((s_cap,), dtype=dtype)

        if rows is not None:
            base_margin = jnp.asarray(self.policy.speculative_margin, dtype=dtype)
            pair_margin = (
                base_margin
                if body_inflation is None
                else _pair_speculative_margins(
                    body_inflation, rows.left_body, rows.right_body, base_margin
                )
            )
            contact_active = rows.valid & (rows.gap <= pair_margin)
            rates_0 = self._contact_rates(
                rows, q_lifted, v0, include_torsional=include_tors
            )
            rates_free = self._contact_rates(
                rows, q_lifted, v_free_eff, include_torsional=include_tors
            )
            c_bias, c_comp = _contact_biases_and_restitution(
                rates_0[:, 0],
                rows.gap,
                contact_active,
                dt,
                self.policy,
                v_n_free=rates_free[:, 0],
            )
            mu_s = self.static_friction_table[rows.left_material, rows.right_material]
            mu_d = self.dynamic_friction_table[rows.left_material, rows.right_material]
            mu_tors_tbl = self.torsional_friction_table[
                rows.left_material, rows.right_material
            ]
            mu_tors = (
                _compute_torsional_friction_coefficients(
                    rows.gap,
                    mu_d,
                    mu_tors_tbl,
                    self.policy.min_torsional_patch_radius,
                    self.policy.torsional_patch_radius,
                )
                if include_tors
                else jnp.zeros((c_cap,), dtype=dtype)
            )
            contact_mu_d = mu_d
            parts["keys"].append(rows.route_keys.astype(jnp.int64))
            parts["valid"].append(contact_active)
            parts["bias"].append(c_bias)
            parts["comp"].append(c_comp)
            parts["mu_s"].append(mu_s)
            parts["mu_d"].append(mu_d)
            parts["mu_tors"].append(mu_tors)
            parts["lo"].append(jnp.full((c_cap, width), -inf_val, dtype=dtype))
            parts["hi"].append(jnp.full((c_cap, width), inf_val, dtype=dtype))
            parts["avail"].append(
                self.material_available[rows.left_material, rows.right_material]
            )
            parts["warm"].append(
                jnp.zeros((c_cap, width), dtype=dtype).at[:, 0].set(warm_contacts[:, 0])
                if self.policy.friction_patches is not None
                else warm_contacts
            )

        if self.stops is not None:
            stop_gaps, stop_active, s_bias = _stop_biases_and_activity(
                self.stops, q_lifted, v0, dt, self.policy
            )
            self._append_scalar_block_part(
                parts,
                count=s_cap,
                width=width,
                valid=stop_active,
                bias=s_bias,
                comp=jnp.zeros((s_cap,), dtype=dtype),
                lo=jnp.full((s_cap,), -inf_val, dtype=dtype),
                hi=jnp.full((s_cap,), inf_val, dtype=dtype),
                warm_n=warm_stops,
            )

        self._append_extra_block_parts(
            parts,
            q_lifted,
            v0,
            a0,
            gravity,
            dt,
            drive_target_position,
            drive_target_velocity,
            evals,
            zero,
            inf_val,
        )
        return parts, contact_active, contact_mu_d, stop_active, stop_gaps

    @staticmethod
    def _append_scalar_block_part(
        parts: dict[str, list[Array]],
        /,
        *,
        count: int,
        width: int,
        valid: Array,
        bias: Array,
        comp: Array,
        lo: Array,
        hi: Array,
        warm_n: Array | None = None,
    ) -> None:
        dtype = bias.dtype
        inf_val = jnp.asarray(jnp.inf, dtype=dtype)
        parts["keys"].append(jnp.arange(count, dtype=jnp.int64))
        parts["valid"].append(valid)
        parts["bias"].append(bias)
        parts["comp"].append(comp)
        parts["mu_s"].append(jnp.zeros((count,), dtype=dtype))
        parts["mu_d"].append(jnp.zeros((count,), dtype=dtype))
        parts["mu_tors"].append(jnp.zeros((count,), dtype=dtype))
        parts["lo"].append(
            jnp.full((count, width), -inf_val, dtype=dtype).at[:, 0].set(lo)
        )
        parts["hi"].append(
            jnp.full((count, width), inf_val, dtype=dtype).at[:, 0].set(hi)
        )
        parts["avail"].append(jnp.ones((count,), dtype=jnp.bool_))
        warm = jnp.zeros((count, width), dtype=dtype)
        if warm_n is not None:
            warm = warm.at[:, 0].set(warm_n)
        parts["warm"].append(warm)

    def _append_extra_block_parts(
        self,
        parts: dict[str, list[Array]],
        q_lifted: Array,
        v0: Array,
        a0: Array,
        gravity: Array,
        dt: Array,
        drive_target_position: Array | None,
        drive_target_velocity: Array | None,
        evals: _MultidofTendonEvaluations,
        zero: Array,
        inf_val: Array,
        /,
    ) -> None:
        dtype = v0.dtype
        width = self.block_width
        extras = self.extra_counts
        beta = jnp.asarray(self.policy.baumgarte_beta, dtype=dtype)
        wrenches: Array | None = None
        if (self.joint_friction is not None and extras.friction_box > 0) or (
            self.multidof_friction is not None and extras.multidof_friction_box > 0
        ):
            wrenches = reduced_joint_reaction_wrenches(
                self.articulation, q_lifted, v0, a0, gravity
            )
        if self.drives is not None and extras.drive_box > 0:
            n_d = extras.drive_box
            q_tgt = (
                jnp.zeros((n_d,), dtype=dtype)
                if drive_target_position is None
                else jnp.asarray(drive_target_position, dtype=dtype)
            )
            v_tgt = (
                jnp.zeros((n_d,), dtype=dtype)
                if drive_target_velocity is None
                else jnp.asarray(drive_target_velocity, dtype=dtype)
            )
            d_rows = self.drives.box_constraint_rows(q_lifted, v0, q_tgt, v_tgt, dt)
            self._append_scalar_block_part(
                parts,
                count=n_d,
                width=width,
                valid=d_rows.valid,
                bias=d_rows.free_bias.astype(dtype),
                comp=d_rows.compliance.astype(dtype),
                lo=d_rows.impulse_lower.astype(dtype),
                hi=d_rows.impulse_upper.astype(dtype),
            )
        if self.joint_friction is not None and extras.friction_box > 0:
            n_f = extras.friction_box
            f_lo, f_hi = self.joint_friction.impulse_bounds(dt, wrenches)
            self._append_scalar_block_part(
                parts,
                count=n_f,
                width=width,
                valid=jnp.ones((n_f,), dtype=jnp.bool_),
                bias=jnp.zeros((n_f,), dtype=dtype),
                comp=jnp.zeros((n_f,), dtype=dtype),
                lo=f_lo.astype(dtype),
                hi=f_hi.astype(dtype),
            )
        if self.velocity_limits is not None and extras.velocity_limit > 0:
            n_v = extras.velocity_limit
            v_bias = -self.velocity_limits.row_sign.astype(
                dtype
            ) * self.velocity_limits.row_bound.astype(dtype)
            self._append_scalar_block_part(
                parts,
                count=n_v,
                width=width,
                valid=self.velocity_limits.row_valid,
                bias=jnp.where(self.velocity_limits.row_valid, v_bias, zero),
                comp=jnp.zeros((n_v,), dtype=dtype),
                lo=jnp.full((n_v,), -inf_val, dtype=dtype),
                hi=jnp.full((n_v,), inf_val, dtype=dtype),
            )
        if evals.d6_limits is not None and extras.multidof_limit > 0:
            n_l = extras.multidof_limit
            gaps = evals.d6_limits.gap.astype(dtype)
            pen = gaps <= zero
            pen_bias = zero if self.policy.position_iterations > 0 else (beta / dt) * gaps
            d6_bias = jnp.where(
                evals.d6_limits.active_mask,
                jnp.where(pen, pen_bias, gaps / dt),
                zero,
            )
            self._append_scalar_block_part(
                parts,
                count=n_l,
                width=width,
                valid=evals.d6_limits.active_mask,
                bias=d6_bias,
                comp=jnp.zeros((n_l,), dtype=dtype),
                lo=jnp.full((n_l,), -inf_val, dtype=dtype),
                hi=jnp.full((n_l,), inf_val, dtype=dtype),
            )
        if evals.md_drive_box is not None and extras.multidof_drive_box > 0:
            n_md = extras.multidof_drive_box
            self._append_scalar_block_part(
                parts,
                count=n_md,
                width=width,
                valid=evals.md_drive_box.valid,
                bias=evals.md_drive_box.free_bias.astype(dtype),
                comp=evals.md_drive_box.compliance.astype(dtype),
                lo=evals.md_drive_box.impulse_lower.astype(dtype),
                hi=evals.md_drive_box.impulse_upper.astype(dtype),
            )
        if self.multidof_friction is not None and extras.multidof_friction_box > 0:
            n_mf = extras.multidof_friction_box
            mf_lo, mf_hi = self.multidof_friction.impulse_bounds(dt, wrenches)
            self._append_scalar_block_part(
                parts,
                count=n_mf,
                width=width,
                valid=jnp.ones((n_mf,), dtype=jnp.bool_),
                bias=jnp.zeros((n_mf,), dtype=dtype),
                comp=jnp.zeros((n_mf,), dtype=dtype),
                lo=mf_lo.astype(dtype),
                hi=mf_hi.astype(dtype),
            )
        if evals.md_vel_limits is not None and extras.multidof_velocity_limit > 0:
            n_mv = extras.multidof_velocity_limit
            mv_jv = contract("mn,n->m", evals.md_vel_limits.jacobian.astype(dtype), v0)
            mv_bias = jnp.where(
                evals.md_vel_limits.valid,
                evals.md_vel_limits.gap.astype(dtype) - mv_jv,
                zero,
            )
            self._append_scalar_block_part(
                parts,
                count=n_mv,
                width=width,
                valid=evals.md_vel_limits.valid,
                bias=mv_bias,
                comp=jnp.zeros((n_mv,), dtype=dtype),
                lo=jnp.full((n_mv,), -inf_val, dtype=dtype),
                hi=jnp.full((n_mv,), inf_val, dtype=dtype),
            )
        for t_rows, n_spr, n_lim in (
            (
                evals.fixed_tendon_rows,
                extras.fixed_tendon_spring,
                extras.fixed_tendon_limit,
            ),
            (
                evals.spatial_tendon_rows,
                extras.spatial_tendon_spring,
                extras.spatial_tendon_limit,
            ),
        ):
            if t_rows is not None and n_spr > 0:
                self._append_scalar_block_part(
                    parts,
                    count=n_spr,
                    width=width,
                    valid=t_rows.spring_active,
                    bias=t_rows.spring_free_bias.astype(dtype),
                    comp=t_rows.spring_compliance.astype(dtype),
                    lo=t_rows.spring_impulse_lower.astype(dtype),
                    hi=t_rows.spring_impulse_upper.astype(dtype),
                )
            if t_rows is not None and n_lim > 0:
                t_comp = t_rows.limit_compliance.astype(dtype)
                t_bias = t_rows.limit_free_bias.astype(dtype)
                if self.policy.position_iterations > 0:
                    t_bias = jnp.where(
                        (t_comp == zero) & (t_rows.limit_gap <= zero), zero, t_bias
                    )
                self._append_scalar_block_part(
                    parts,
                    count=n_lim,
                    width=width,
                    valid=t_rows.limit_active,
                    bias=t_bias,
                    comp=t_comp,
                    lo=jnp.full((n_lim,), -inf_val, dtype=dtype),
                    hi=jnp.full((n_lim,), inf_val, dtype=dtype),
                )

    def _solve_friction_patch_stage(
        self,
        inv_mass_op: AbstractLinearOperator,
        rows: ArticulatedRouteGeometry,
        q_lifted: Array,
        v_free_eff: Array,
        tau_normal: Array,
        contact_imp: Array,
        contact_mu_d: Array,
        contact_active: Array,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        dtype = v_free_eff.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        if self.policy.friction_patches is None or self.geometry is None:
            return (
                contact_imp,
                tau_normal,
                jnp.asarray(0, dtype=jnp.int32),
                zero,
                jnp.asarray(False),
                jnp.asarray(True),
            )
        midpoints = 0.5 * (rows.left_point + rows.right_point)
        body_pairs = jnp.stack((rows.left_body, rows.right_body), axis=-1)
        normal_weights = jnp.maximum(contact_imp[:, 0], zero)
        patches = build_coplanar_friction_patches(
            self.policy.friction_patches,
            body_pairs,
            midpoints,
            rows.normal,
            normal_weights,
            contact_active,
        )
        patch_count = jnp.sum(patches.patch_valid.astype(jnp.int32))
        patch_margin = patches.patch_margin.astype(dtype)
        patch_overflow = patches.overflow
        v_after_n = v_free_eff + inv_mass_op.mv(tau_normal)
        tau_fric, contact_t_imp, fric_ok = _solve_patch_anchor_friction(
            self.articulation,
            self.geometry,
            inv_mass_op,
            q_lifted,
            v_after_n,
            patches,
            contact_mu_d,
            contact_active,
            normal_weights,
            rows.tangent_basis,
            self.policy,
            sparse_mass=sparse_mass,
            bilateral=bilateral,
        )
        updated_contact_imp = contact_imp.at[:, 1:3].set(contact_t_imp)
        return (
            updated_contact_imp,
            tau_normal + tau_fric,
            patch_count,
            patch_margin,
            patch_overflow,
            patches.successful & fric_ok,
        )

    def _solve_split_position_pass(
        self,
        inv_mass_op: AbstractLinearOperator,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        evals: _MultidofTendonEvaluations,
        q_lifted: Array,
        dt: Array,
        contact_active: Array,
        stop_active: Array,
        stop_gaps: Array,
        /,
    ) -> tuple[Array, Array]:
        dtype = q_lifted.dtype
        nv = self.articulation.nv
        zero = jnp.asarray(0.0, dtype=dtype)
        if self.policy.position_iterations == 0 or self.normal_only_layout is None:
            return jnp.zeros((nv,), dtype=dtype), jnp.asarray(True)
        pos_valid_parts: list[Array] = []
        pos_bias_parts: list[Array] = []
        pos_keys_parts: list[Array] = []
        beta = jnp.asarray(self.policy.baumgarte_beta, dtype=dtype)
        if rows is not None:
            c_pen = contact_active & (rows.gap < zero)
            pos_valid_parts.append(c_pen)
            pos_bias_parts.append(jnp.where(c_pen, beta * (rows.gap / dt), zero))
            pos_keys_parts.append(rows.route_keys.astype(jnp.int64))
        if self.stops is not None:
            s_pen = stop_active & (stop_gaps < zero)
            pos_valid_parts.append(s_pen)
            pos_bias_parts.append(jnp.where(s_pen, beta * (stop_gaps / dt), zero))
            pos_keys_parts.append(jnp.arange(self.stop_capacity, dtype=jnp.int64))
        if evals.d6_limits is not None and self.extra_counts.multidof_limit > 0:
            d6_gaps = evals.d6_limits.gap.astype(dtype)
            d6_pen = evals.d6_limits.active_mask & (d6_gaps < zero)
            pos_valid_parts.append(d6_pen)
            pos_bias_parts.append(jnp.where(d6_pen, beta * (d6_gaps / dt), zero))
            pos_keys_parts.append(
                jnp.arange(self.extra_counts.multidof_limit, dtype=jnp.int64)
            )
        for t_rows, n_lim in (
            (evals.fixed_tendon_rows, self.extra_counts.fixed_tendon_limit),
            (evals.spatial_tendon_rows, self.extra_counts.spatial_tendon_limit),
        ):
            if t_rows is not None and n_lim > 0:
                t_gaps = t_rows.limit_gap.astype(dtype)
                t_hard = t_rows.limit_compliance.astype(dtype) == zero
                t_pen = t_rows.limit_active & t_hard & (t_gaps < zero)
                pos_valid_parts.append(t_pen)
                pos_bias_parts.append(jnp.where(t_pen, beta * (t_gaps / dt), zero))
                pos_keys_parts.append(jnp.arange(n_lim, dtype=jnp.int64))
        pos_valid = jnp.concatenate(pos_valid_parts)
        pos_bias = jnp.concatenate(pos_bias_parts)
        pos_keys = jnp.concatenate(pos_keys_parts)
        pos_op = self._row_operator(rows, q_lifted, evals, False)
        pos_count = pos_valid.shape[0]
        if sparse_mass is not None:
            whitened = self._whiten_block_rows(sparse_mass, rows, evals, pos_valid, False)
            has_bi = bilateral is not None and bilateral.row_count > 0
            c_rows = (
                whiten_bilateral_schur_rows(whitened, bilateral)
                if (has_bi and bilateral is not None)
                else None
            )
            slab_scale = self._block_slab_scales(rows, pos_valid, pos_count, dtype)
            if (
                self.policy.use_mosaic_pgs
                and self.policy.cone_solver.sweep_order != "colored"
            ):
                pos_free = jnp.zeros((pos_count, 3), dtype=dtype).at[:, 0].set(pos_bias)
                symmetric = (
                    self.policy.cone_solver.sweep_order == "symmetric-gauss-seidel"
                )
                pos_imp, y_pos = pgs_whitened_sweep(
                    whitened.z_values,
                    whitened.z_dofs,
                    whitened.z_mask,
                    c_rows.diagonal_blocks
                    if c_rows is not None
                    else whitened.diagonal_blocks,
                    pos_free,
                    jnp.zeros((pos_count, 3), dtype=dtype),
                    jnp.zeros((pos_count,), dtype=dtype),
                    jnp.zeros((pos_count,), dtype=dtype),
                    pos_valid,
                    jnp.zeros((pos_count, 3), dtype=dtype),
                    dof_count=sparse_mass.nv,
                    iterations=self.policy.position_iterations,
                    relaxation=self.policy.cone_solver.relaxation,
                    regularization=self.policy.cone_solver.regularization,
                    symmetric=symmetric,
                    law_kinds=self.normal_only_layout.law,
                    component_mask=self.normal_only_layout.component_mask,
                    slab_scale=slab_scale,
                    schur_coupling=None if c_rows is None else c_rows.schur_coupling,
                    schur_solved=None if c_rows is None else c_rows.schur_solved,
                )
                dv_pos = (
                    inv_mass_op.mv(pos_op.transpose_mv(pos_imp))
                    if c_rows is not None
                    else sparse_mass.generalized_velocity_delta(y_pos)
                )
                w_ok = whitened.finite if c_rows is None else c_rows.finite
                return dv_pos, w_ok & jnp.all(jnp.isfinite(dv_pos))
            pos_resp: (
                AbstractLinearOperator
                | MassWhitenedContactResponse
                | ConstrainedMassWhitenedContactResponse
            ) = (
                ConstrainedMassWhitenedContactResponse(c_rows)
                if c_rows is not None
                else MassWhitenedContactResponse(whitened)
            )
        else:
            pos_resp = build_delassus_operator(pos_op, inv_mass_op)
        pos_prog = ContactConeProgram(
            pos_resp,
            jnp.zeros((pos_count, 3), dtype=dtype),
            jnp.zeros((pos_count,), dtype=dtype),
            jnp.zeros((pos_count,), dtype=dtype),
            pos_keys,
            pos_valid,
            self.normal_only_layout,
            _velocity_certificate_policy(dtype),
            f"{self.step_id}:split-position",
            normal_bias=pos_bias,
        )
        pos_plan = MatrixFreePGSContactSolverPlan(
            maximum_iterations=self.policy.position_iterations,
            tolerance=self.policy.cone_solver.tolerance,
            relaxation=self.policy.cone_solver.relaxation,
            local_solver=self.policy.cone_solver.local_solver,
            sweep_order=self.policy.cone_solver.sweep_order,
            regularization=self.policy.cone_solver.regularization,
            active_slab_policy=self.policy.active_slab_policy,
        )
        pos_pairs = self._block_body_pairs(rows, pos_count)
        pos_res = solve_contact_pgs(
            pos_prog,
            solver=pos_plan,
            block_body_pairs=pos_pairs,
            body_count=self.articulation.graph.bodies.capacity,
        )
        dv_pos = inv_mass_op.mv(pos_op.transpose_mv(pos_res.candidate_impulse))
        return dv_pos, pos_res.evidence.finite & jnp.all(jnp.isfinite(dv_pos))

    def _block_body_pairs(
        self, rows: ArticulatedRouteGeometry | None, total_blocks: int, /
    ) -> tuple[Array, Array] | None:
        if (
            self.policy.active_slab_policy is None
            or not self.policy.active_slab_policy.enable_dynamic_mass_splitting
        ):
            return None
        left = jnp.full((total_blocks,), -1, dtype=jnp.int32)
        right = jnp.full((total_blocks,), -1, dtype=jnp.int32)
        if rows is not None and self.contact_capacity > 0:
            left = left.at[: self.contact_capacity].set(rows.left_body)
            right = right.at[: self.contact_capacity].set(rows.right_body)
        return left, right

    def _block_slab_scales(
        self,
        rows: ArticulatedRouteGeometry | None,
        valid_vec: Array,
        total_blocks: int,
        dtype: DTypeLike,
        /,
    ) -> Array | None:
        pairs = self._block_body_pairs(rows, total_blocks)
        if pairs is None or self.policy.active_slab_policy is None:
            return None
        return compute_active_slab_scales(
            pairs[0],
            pairs[1],
            valid_vec,
            max_slabs=self.policy.active_slab_policy.max_slabs,
            body_count=self.articulation.graph.bodies.capacity,
            dtype=dtype,
        )

    def _coupled_stage_schedule(self, total_blocks: int, /) -> PGSStageSchedule | None:
        match self.policy.pass_order:
            case "contacts-first":
                return None
            case "articulation-contact-last":
                if 0 < self.contact_capacity < total_blocks:
                    return PGSStageSchedule.articulation_contact_last(
                        self.contact_capacity, total_blocks
                    )
                return None
            case unknown:
                assert_never(unknown)

    def _run_coupled_cone_pgs(
        self,
        operator: FunctionLinearOperator,
        inv_mass_op: AbstractLinearOperator,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        evals: _MultidofTendonEvaluations,
        v_free_eff: Array,
        parts: dict[str, list[Array]],
        /,
    ) -> tuple[Array, Array]:
        if self.layout is None:
            raise RuntimeError("Coupled cone solve requires a prepared layout.")
        dtype = v_free_eff.dtype
        width = self.block_width
        valid_vec = jnp.concatenate(parts["valid"])
        comp_vec = jnp.concatenate(parts["comp"])
        mu_s_vec = jnp.concatenate(parts["mu_s"])
        mu_d_vec = jnp.concatenate(parts["mu_d"])
        mu_tors_vec = jnp.concatenate(parts["mu_tors"])
        bias_vec = jnp.concatenate(parts["bias"])
        lo_mat = jnp.concatenate(parts["lo"], axis=0)
        hi_mat = jnp.concatenate(parts["hi"], axis=0)
        avail_vec = jnp.concatenate(parts["avail"])
        warm_mat = jnp.concatenate(parts["warm"], axis=0)
        keys_vec = jnp.concatenate(parts["keys"])
        total_blocks = valid_vec.shape[0]
        schedule = self._coupled_stage_schedule(total_blocks)
        free_vel = operator.mv(v_free_eff)
        mat_ok = jnp.all(~valid_vec | avail_vec)

        if sparse_mass is not None:
            whitened = self._whiten_block_rows(sparse_mass, rows, evals, valid_vec, True)
            has_bi = bilateral is not None and bilateral.row_count > 0
            c_rows = (
                whiten_bilateral_schur_rows(whitened, bilateral)
                if (has_bi and bilateral is not None)
                else None
            )
            if (
                self.policy.use_mosaic_pgs
                and self.policy.cone_solver.sweep_order != "colored"
            ):
                slab_scale = self._block_slab_scales(rows, valid_vec, total_blocks, dtype)
                law_free = free_vel.at[:, 0].add(bias_vec)
                comp_mat = (
                    jnp.zeros((total_blocks, width), dtype=dtype).at[:, 0].set(comp_vec)
                )
                # Keep contacts strictly last on every sweep when articulation-contact-last.
                symmetric = (
                    self.policy.cone_solver.sweep_order == "symmetric-gauss-seidel"
                    and schedule is None
                )
                impulses, _ = pgs_whitened_sweep(
                    whitened.z_values,
                    whitened.z_dofs,
                    whitened.z_mask,
                    c_rows.diagonal_blocks
                    if c_rows is not None
                    else whitened.diagonal_blocks,
                    law_free,
                    comp_mat,
                    mu_d_vec,
                    jnp.zeros((total_blocks,), dtype=dtype),
                    valid_vec,
                    warm_mat,
                    dof_count=sparse_mass.nv,
                    iterations=self.policy.velocity_iterations,
                    relaxation=self.policy.cone_solver.relaxation,
                    regularization=self.policy.cone_solver.regularization,
                    symmetric=symmetric,
                    law_kinds=self.layout.law,
                    component_mask=self.layout.component_mask,
                    box_lower=lo_mat,
                    box_upper=hi_mat,
                    static_friction=mu_s_vec
                    if self._has_distinct_static_friction
                    else None,
                    torsional_friction=mu_tors_vec if width == 4 else None,
                    block_order=None if schedule is None else schedule.block_order,
                    slab_scale=slab_scale,
                    schur_coupling=None if c_rows is None else c_rows.schur_coupling,
                    schur_solved=None if c_rows is None else c_rows.schur_solved,
                    local_solver=self.policy.cone_solver.local_solver,
                )
                w_ok = whitened.finite if c_rows is None else c_rows.finite
                return impulses, mat_ok & w_ok & jnp.all(jnp.isfinite(impulses))
            response: (
                AbstractLinearOperator
                | MassWhitenedContactResponse
                | ConstrainedMassWhitenedContactResponse
            ) = (
                ConstrainedMassWhitenedContactResponse(c_rows)
                if c_rows is not None
                else MassWhitenedContactResponse(whitened)
            )
        else:
            response = build_delassus_operator(operator, inv_mass_op)

        program = ContactConeProgram(
            response,
            free_vel,
            comp_vec,
            mu_d_vec,
            keys_vec,
            valid_vec,
            self.layout,
            _velocity_certificate_policy(dtype),
            f"{self.step_id}:velocity-program",
            static_friction=mu_s_vec,
            torsional_friction=mu_tors_vec,
            normal_bias=bias_vec,
            box_lower=lo_mat,
            box_upper=hi_mat,
            mechanical_available=avail_vec,
        )
        sweep_order = (
            "gauss-seidel"
            if (
                schedule is not None
                and self.policy.cone_solver.sweep_order == "symmetric-gauss-seidel"
            )
            else self.policy.cone_solver.sweep_order
        )
        pgs_plan = MatrixFreePGSContactSolverPlan(
            maximum_iterations=self.policy.velocity_iterations,
            tolerance=self.policy.cone_solver.tolerance,
            relaxation=self.policy.cone_solver.relaxation,
            local_solver=self.policy.cone_solver.local_solver,
            sweep_order=sweep_order,
            regularization=self.policy.cone_solver.regularization,
            active_slab_policy=self.policy.active_slab_policy,
        )
        pairs = self._block_body_pairs(rows, total_blocks)
        result = solve_contact_pgs(
            program,
            solver=pgs_plan,
            initial_impulse=warm_mat,
            stage_schedule=schedule,
            block_body_pairs=pairs,
            body_count=self.articulation.graph.bodies.capacity,
        )
        return result.candidate_impulse, result.evidence.finite

    def _solve_coupled_pgs_path(
        self,
        inv_mass_op: AbstractLinearOperator,
        mass_factor: ArticulatedMassFactor,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        rows: ArticulatedRouteGeometry | None,
        q_lifted: Array,
        v0: Array,
        v_free_eff: Array,
        a0: Array,
        gravity: Array,
        dt: Array,
        warm_contacts: Array,
        warm_stops: Array,
        drive_target_position: Array | None,
        drive_target_velocity: Array | None,
        md_drive_q_tgt: Array | None,
        md_drive_v_tgt: Array | None,
        body_inflation: Array | None,
        /,
    ) -> tuple[
        Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
    ]:
        """Solve coupled contacts, stops, drives, joint friction, limits, tendons, and patches."""

        dtype = v_free_eff.dtype
        nv = self.articulation.nv
        width = self.block_width
        zero = jnp.asarray(0.0, dtype=dtype)
        c_cap, s_cap, d_cap = (
            self.contact_capacity,
            self.stop_capacity,
            self.extra_counts.drive_box,
        )
        if self.layout is None:
            return (
                jnp.zeros((c_cap, width), dtype=dtype),
                jnp.zeros((s_cap,), dtype=dtype),
                jnp.zeros((d_cap,), dtype=dtype),
                jnp.zeros((nv,), dtype=dtype),
                jnp.zeros((nv,), dtype=dtype),
                jnp.zeros((c_cap,), dtype=jnp.bool_),
                jnp.zeros((s_cap,), dtype=jnp.bool_),
                jnp.asarray(0, dtype=jnp.int32),
                zero,
                jnp.asarray(False),
                jnp.asarray(True),
            )

        evals = self._eval_multidof_and_tendon_rows(
            q_lifted, v0, dt, mass_factor, md_drive_q_tgt, md_drive_v_tgt
        )
        evals_ok = jnp.asarray(True)
        if evals.d6_limits is not None:
            evals_ok = evals_ok & evals.d6_limits.finite
        if evals.md_drive_box is not None:
            evals_ok = evals_ok & evals.md_drive_box.finite
        if evals.md_vel_limits is not None:
            evals_ok = evals_ok & evals.md_vel_limits.finite
        if evals.fixed_tendon_rows is not None:
            evals_ok = evals_ok & evals.fixed_tendon_rows.successful
        if evals.spatial_tendon_rows is not None:
            evals_ok = evals_ok & evals.spatial_tendon_rows.successful

        parts, contact_active, contact_mu_d, stop_active, stop_gaps = (
            self._build_coupled_block_parts(
                rows,
                q_lifted,
                v0,
                v_free_eff,
                a0,
                gravity,
                dt,
                warm_contacts,
                warm_stops,
                drive_target_position,
                drive_target_velocity,
                body_inflation,
                evals,
            )
        )
        operator = self._row_operator(rows, q_lifted, evals, True)
        impulses, cone_finite = self._run_coupled_cone_pgs(
            operator,
            inv_mass_op,
            sparse_mass,
            bilateral,
            rows,
            evals,
            v_free_eff,
            parts,
        )
        tau_total = operator.transpose_mv(impulses)
        contact_imp = (
            impulses[:c_cap] if c_cap > 0 else jnp.zeros((0, width), dtype=dtype)
        )
        stop_imp = (
            impulses[c_cap : c_cap + s_cap, 0]
            if s_cap > 0
            else jnp.zeros((0,), dtype=dtype)
        )
        drive_start = c_cap + s_cap
        drive_imp = (
            impulses[drive_start : drive_start + d_cap, 0]
            if d_cap > 0
            else jnp.zeros((0,), dtype=dtype)
        )
        patch_count = jnp.asarray(0, dtype=jnp.int32)
        patch_margin = zero
        patch_overflow = jnp.asarray(False)
        patch_ok = jnp.asarray(True)
        if self.policy.friction_patches is not None and rows is not None:
            (
                contact_imp,
                tau_total,
                patch_count,
                patch_margin,
                patch_overflow,
                patch_ok,
            ) = self._solve_friction_patch_stage(
                inv_mass_op,
                rows,
                q_lifted,
                v_free_eff,
                tau_total,
                contact_imp,
                contact_mu_d,
                contact_active,
                sparse_mass,
                bilateral,
            )
        dv_pos, pos_ok = self._solve_split_position_pass(
            inv_mass_op,
            sparse_mass,
            bilateral,
            rows,
            evals,
            q_lifted,
            dt,
            contact_active,
            stop_active,
            stop_gaps,
        )
        ok = evals_ok & cone_finite & patch_ok & pos_ok & jnp.all(jnp.isfinite(tau_total))
        return (
            contact_imp,
            stop_imp,
            drive_imp,
            tau_total,
            dv_pos,
            contact_active,
            stop_active,
            patch_count,
            patch_margin,
            patch_overflow,
            ok,
        )

    def _prepare_mass_and_bilateral(
        self,
        q_lifted: Array,
        v0: Array,
        effort_base: Array,
        diag_aug: Array,
        gravity: Array,
        dt: Array,
        /,
    ) -> _MassBilateralOutcome:
        has_diag = (
            self.armature is not None
            or (self.damping is not None and self.damping.plan.implicit)
            or (self.drives is not None and self.drives.plan.mode == "implicit-diagonal")
            or (self.multidof_damping is not None and self.multidof_damping.plan.implicit)
            or (
                self.multidof_drives is not None
                and self.multidof_drives.plan.mode == "implicit-diagonal"
            )
        )
        dyn = reduced_forward_dynamics(
            self.articulation,
            q_lifted,
            v0,
            effort_base,
            gravity,
            diagonal_augmentation=diag_aug if has_diag else None,
            residual_tolerance=self.policy.smooth.inverse_forward_tolerance,
        )
        _, v_free, gyro_ok = _advance_reduced_step_state(
            self.articulation,
            q_lifted,
            v0,
            dyn,
            diag_aug,
            has_diag,
            dt,
            self.policy.gyroscopic_mode,
        )
        free_ok = dyn.successful & gyro_ok & jnp.all(jnp.isfinite(v_free))
        sparse_mass: PreparedSparseArticulatedMass | None = None
        mass_factor: ArticulatedMassFactor
        if self.policy.use_sparse_mass:
            sparse_mass = prepare_sparse_articulated_mass(
                self.articulation,
                q_lifted,
                diagonal_augmentation=diag_aug,
                topology=self.sparse_topology,
            )
            mass_factor = sparse_mass
            mass_ok = sparse_mass.successful
        else:
            mass_factor = dyn.mass
            mass_ok = dyn.mass.successful

        bilateral: PreparedBilateralConstraints | None = None
        bilateral_ok = jnp.asarray(True)
        inv_mass_op: AbstractLinearOperator = mass_factor.inverse_mass_operator
        v_free_eff = v_free
        if self.loop_graph is not None or self.mimics is not None:
            bilateral = prepare_bilateral_constraints(
                self.articulation,
                mass_factor,
                q_lifted,
                v0,
                dt,
                loop_graph=self.loop_graph,
                mimics=self.mimics,
                policy=self.policy.bilateral_policy,
                loop_row_indices=self.loop_row_indices,
            )
            bilateral_ok = bilateral.successful
            if bilateral.row_count > 0:
                inv_mass_op = bilateral.constrained_inverse_mass_operator
                free_rec = recover_bilateral_impulses(
                    bilateral,
                    v_free,
                    jnp.zeros((self.articulation.nv,), dtype=self.dtype),
                )
                v_free_eff = free_rec.post_velocity
                bilateral_ok = bilateral_ok & free_rec.successful
        return _MassBilateralOutcome(
            dyn.acceleration,
            v_free,
            v_free_eff,
            mass_factor,
            sparse_mass,
            bilateral,
            inv_mass_op,
            free_ok,
            mass_ok,
            bilateral_ok,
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

    def admissibility(
        self, source: ArticulatedContactSource, /
    ) -> ArticulatedContactAdmissibility:
        """Check static finiteness, winding, search headroom, and gaps at rest."""

        dtype = self.dtype
        principal = source.configuration.astype(dtype)
        winding = source.winding
        lifted = self.coordinates.lift(principal, LiftedJointCoordinateState(winding))
        _, _, in_range = self.coordinates.split(lifted)
        principal_chart = jnp.all(
            ~self.coordinates.hinge_mask
            | (jnp.abs(principal) <= jnp.pi + self.coordinates.lift_resolution)
        )
        winding_valid = (
            in_range
            & principal_chart
            & jnp.all(self.coordinates.hinge_mask | (winding == 0))
            & jnp.all(jnp.abs(winding) <= self.coordinates.maximum_turns)
        )
        finite = jnp.all(jnp.isfinite(principal)) & jnp.all(jnp.isfinite(source.velocity))
        epoch: ContactCandidateEpoch | None = None
        contact_gap = jnp.asarray(jnp.inf, dtype=dtype)
        search_ok = jnp.asarray(True)
        narrow_ok = jnp.asarray(True)
        if self.geometry is not None:
            trajectory = self._trajectory(
                lifted,
                jnp.zeros_like(source.velocity, dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
                jnp.asarray(0, dtype=jnp.int64),
            )
            epoch, _ = self._search(trajectory)
            rows = self.route_geometry(epoch, lifted)
            search_ok = epoch.successful
            narrow_ok = ~jnp.any(rows.failed) & rows.finite
            contact_gap = jnp.min(
                jnp.where(rows.valid, rows.gap, jnp.inf), initial=jnp.inf
            )
        stop_gap = jnp.asarray(jnp.inf, dtype=dtype)
        if self.stops is not None:
            gaps = self.stops.gaps(lifted)
            stop_gap = jnp.min(
                jnp.where(self.stops.row_valid, gaps, jnp.inf), initial=jnp.inf
            )
        status = jnp.asarray(int(ArticulatedContactStepStatus.SUCCESS), dtype=jnp.int32)
        for ok_flag, code in (
            (finite, ArticulatedContactStepStatus.INVALID_INPUT),
            (winding_valid, ArticulatedContactStepStatus.WINDING_RANGE_EXCEEDED),
            (search_ok, ArticulatedContactStepStatus.SEARCH_INCOMPLETE),
            (narrow_ok, ArticulatedContactStepStatus.NARROW_PHASE_FAILED),
        ):
            status = jnp.where(
                (status == int(ArticulatedContactStepStatus.SUCCESS)) & ~ok_flag,
                jnp.asarray(int(code), dtype=jnp.int32),
                status,
            )
        return ArticulatedContactAdmissibility(
            epoch,
            None,
            contact_gap,
            stop_gap,
            winding_valid,
            finite,
            status == int(ArticulatedContactStepStatus.SUCCESS),
            status,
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
    ) -> _VelocityStepInputs:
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

        drive_q, dq_ok = sanitize(drive_target_position)
        drive_v, dv_ok = sanitize(drive_target_velocity)
        md_q, mq_ok = sanitize(md_drive_q_tgt)
        md_v, mv_ok = sanitize(md_drive_v_tgt)
        m_volt, volt_ok = sanitize(motor_voltage)
        m_curr, curr_ok = sanitize(motor_current)
        input_ok = input_ok & dq_ok & dv_ok & mq_ok & mv_ok & volt_ok & curr_ok
        safe_dt = jnp.where(input_ok, dt, jnp.asarray(1.0, dtype=dtype))
        q0_lifted = self.coordinates.lift(q0, LiftedJointCoordinateState(w0))
        return _VelocityStepInputs(
            v0,
            act,
            grav,
            dt,
            safe_dt,
            q0_lifted,
            drive_q,
            drive_v,
            md_q,
            md_v,
            m_volt,
            m_curr,
            geom_rev,
            mat_rev,
            input_ok,
        )

    def _search_and_warmstart(
        self,
        source: ArticulatedContactSource,
        q0_lifted: Array,
        v_free_eff: Array,
        safe_dt: Array,
        geom_rev: Array,
        mat_rev: Array,
        /,
    ) -> _SearchWarmstartOutcome:
        dtype = self.dtype
        width = self.block_width
        rows: ArticulatedRouteGeometry | None = None
        epoch: ContactCandidateEpoch | None = None
        watermarks: ContactCapacityWatermarks | None = None
        search_ok = jnp.asarray(True)
        narrow_ok = jnp.asarray(True)
        warm_contacts = jnp.zeros((self.contact_capacity, width), dtype=dtype)
        warm_history_ok = jnp.asarray(True)
        body_inflation: Array | None = None
        if self.geometry is not None:
            if self.policy.enable_speculative_ccd:
                body_inflation = _speculative_body_inflation(
                    self.articulation,
                    self.body_bound_radii,
                    q0_lifted,
                    v_free_eff,
                    safe_dt,
                    self.policy.speculative_margin,
                    self.policy.speculative_angular_factor,
                )
            traj = self._trajectory(q0_lifted, v_free_eff, safe_dt, geom_rev)
            epoch, watermarks = self._search(traj, body_inflation=body_inflation)
            search_ok = (
                epoch.successful
                & ~watermarks.any_overflow
                & ~watermarks.traversal_exhausted
            )
            rows = self.route_geometry(epoch, q0_lifted)
            narrow_ok = rows.finite & ~jnp.any(rows.failed)
            if source.contact_history is not None:
                warm_obs = _se3_observation(
                    self.articulation,
                    rows,
                    q0_lifted,
                    geom_rev,
                    mat_rev,
                    self.catalogue_id,
                    self.policy.manifold.frame_transport,
                )
                warm_transition = update_contact_manifold(
                    source.contact_history,
                    warm_obs,
                    policy=self.policy.manifold,
                )
                warm3 = warm_transition.warm_start.astype(dtype)
                warm_contacts = (
                    jnp.pad(warm3, ((0, 0), (0, width - 3))) if width > 3 else warm3
                )
                warm_history_ok = warm_transition.successful
        return _SearchWarmstartOutcome(
            rows,
            epoch,
            watermarks,
            warm_contacts,
            body_inflation,
            search_ok,
            narrow_ok,
            warm_history_ok,
        )

    def _can_use_mosaic_pgs(
        self,
        rows: ArticulatedRouteGeometry | None,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        /,
    ) -> bool:
        pure_contact = (
            self.policy.friction_patches is None
            and self.stop_capacity == 0
            and self.extra_counts.total == 0
            and (bilateral is None or bilateral.row_count == 0)
        )
        solver_compatible = (
            self.policy.use_mosaic_pgs
            and self.policy.cone_solver.sweep_order != "colored"
        )
        return (
            rows is not None
            and sparse_mass is not None
            and pure_contact
            and solver_compatible
        )

    def _dispatch_velocity_solve(
        self,
        source: ArticulatedContactSource,
        mass_factor: ArticulatedMassFactor,
        sparse_mass: PreparedSparseArticulatedMass | None,
        bilateral: PreparedBilateralConstraints | None,
        inv_mass_op: AbstractLinearOperator,
        search: _SearchWarmstartOutcome,
        inputs: _VelocityStepInputs,
        v_free: Array,
        v_free_eff: Array,
        a0: Array,
        /,
    ) -> _VelocitySolveOutcome:
        dtype = self.dtype
        width = self.block_width
        zero = jnp.asarray(0.0, dtype=dtype)
        nv = self.articulation.nv
        warm_stops = (
            jnp.asarray(source.stop_impulse, dtype=dtype)
            if self.stop_capacity > 0
            else jnp.zeros((0,), dtype=dtype)
        )
        patch_count = jnp.asarray(0, dtype=jnp.int32)
        patch_margin = zero
        patch_overflow = jnp.asarray(False)
        stop_active = jnp.zeros((self.stop_capacity,), dtype=jnp.bool_)
        contact_active = jnp.zeros((self.contact_capacity,), dtype=jnp.bool_)
        stop_imp = jnp.zeros((self.stop_capacity,), dtype=dtype)
        drive_imp = jnp.zeros((self.extra_counts.drive_box,), dtype=dtype)
        contact_imp = jnp.zeros((self.contact_capacity, width), dtype=dtype)
        if (
            self._can_use_mosaic_pgs(search.rows, sparse_mass, bilateral)
            and search.rows is not None
            and sparse_mass is not None
        ):
            contact_imp, dv_vel, dv_pos, contact_active, solver_ok = (
                self._solve_mosaic_contact_path(
                    sparse_mass,
                    search.rows,
                    inputs.q0_lifted,
                    inputs.v0,
                    v_free_eff,
                    inputs.safe_dt,
                    search.warm_contacts,
                    search.body_inflation,
                )
            )
            tau_constraint = self._contact_pullback(
                search.rows,
                inputs.q0_lifted,
                contact_imp,
                include_torsional=(width == 4),
            )
            v1 = v_free_eff + dv_vel
        elif self.block_count > 0:
            (
                contact_imp,
                stop_imp,
                drive_imp,
                tau_constraint,
                dv_pos,
                contact_active,
                stop_active,
                patch_count,
                patch_margin,
                patch_overflow,
                solver_ok,
            ) = self._solve_coupled_pgs_path(
                inv_mass_op,
                mass_factor,
                sparse_mass,
                bilateral,
                search.rows,
                inputs.q0_lifted,
                inputs.v0,
                v_free_eff,
                a0,
                inputs.grav,
                inputs.safe_dt,
                search.warm_contacts,
                warm_stops,
                inputs.drive_q_tgt,
                inputs.drive_v_tgt,
                inputs.md_drive_q_tgt,
                inputs.md_drive_v_tgt,
                search.body_inflation,
            )
            v1 = v_free_eff + inv_mass_op.mv(tau_constraint)
        else:
            tau_constraint = jnp.zeros((nv,), dtype=dtype)
            dv_pos = jnp.zeros((nv,), dtype=dtype)
            v1 = v_free_eff
            solver_ok = jnp.asarray(True)

        bilateral_rec_ok = jnp.asarray(True)
        if bilateral is not None and bilateral.row_count > 0:
            recovery = recover_bilateral_impulses(bilateral, v_free, tau_constraint)
            v1 = recovery.post_velocity
            bilateral_imp = recovery.impulses
            bilateral_res = recovery.constraint_residual
            bilateral_work = recovery.bilateral_work
            bilateral_rec_ok = recovery.successful
            tau_full = tau_constraint + contract(
                "mn,m->n", bilateral.jacobian, bilateral_imp
            )
        else:
            bilateral_imp = jnp.zeros((0,), dtype=dtype)
            bilateral_res = zero
            bilateral_work = zero
            tau_full = tau_constraint

        return _VelocitySolveOutcome(
            v1,
            dv_pos,
            contact_imp,
            stop_imp,
            drive_imp,
            bilateral_imp,
            contact_active,
            stop_active,
            patch_count,
            patch_margin,
            patch_overflow,
            bilateral_res,
            bilateral_work,
            tau_full,
            solver_ok,
            bilateral_rec_ok,
        )

    def _evaluate_step_diagnostics(
        self,
        mass_factor: ArticulatedMassFactor,
        rows: ArticulatedRouteGeometry | None,
        rows_post: ArticulatedRouteGeometry | None,
        inputs: _VelocityStepInputs,
        q1_lifted: Array,
        q1_principal: Array,
        v_free: Array,
        effort_base: Array,
        diag_aug: Array,
        solved: _VelocitySolveOutcome,
        /,
    ) -> _StepDiagnostics:
        dtype = self.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        nv = self.articulation.nv

        max_pen = zero
        max_comp_work = zero
        pos_contact_work = zero
        if rows is not None and rows_post is not None:
            c_pen = jnp.where(rows_post.valid, jnp.maximum(-rows_post.gap, zero), zero)
            max_pen = jnp.maximum(max_pen, jnp.max(c_pen, initial=zero))
            rates_1 = self._contact_rates(
                rows,
                inputs.q0_lifted,
                solved.v1,
                include_torsional=(self.block_width == 4),
            )
            c_comp = jnp.where(
                solved.contact_active,
                jnp.abs(solved.contact_imp[:, 0] * rates_1[:, 0]),
                zero,
            )
            max_comp_work = jnp.maximum(max_comp_work, jnp.max(c_comp, initial=zero))
            c_signed = jnp.sum(solved.contact_imp * rates_1, axis=-1)
            pos_contact_work = pos_contact_work + jnp.sum(
                jnp.where(solved.contact_active, jnp.maximum(c_signed, zero), zero)
            )
        if self.stops is not None:
            s_post = self.stops.gaps(q1_lifted).astype(dtype)
            s_pen = jnp.where(self.stops.row_valid, jnp.maximum(-s_post, zero), zero)
            max_pen = jnp.maximum(max_pen, jnp.max(s_pen, initial=zero))
            s_rates_1 = self.stops.row_velocity(solved.v1).astype(dtype)
            s_signed = solved.stop_imp * s_rates_1
            s_comp = jnp.where(solved.stop_active, jnp.abs(s_signed), zero)
            max_comp_work = jnp.maximum(max_comp_work, jnp.max(s_comp, initial=zero))
            pos_contact_work = pos_contact_work + jnp.sum(
                jnp.where(solved.stop_active, jnp.maximum(s_signed, zero), zero)
            )

        dv_actual = solved.v1 - v_free
        if isinstance(mass_factor, PreparedSparseArticulatedMass):
            r_mom = mass_factor.apply_mass(dv_actual) - solved.tau_full
            m_inv_r = mass_factor.apply_inverse(r_mom)
        else:
            r_mom = mass_factor.mass_operator.mv(dv_actual) - solved.tau_full
            m_inv_r = mass_factor.inverse_mass_operator.mv(r_mom)
        mom_res_energy = jnp.maximum(half * jnp.vdot(r_mom, m_inv_r).real, zero)

        arm_diag = (
            jnp.zeros((nv,), dtype=dtype)
            if self.armature is None
            else self.armature.diagonal_augmentation(dtype)
        )
        arm_e0 = half * jnp.sum(arm_diag * inputs.v0 * inputs.v0)
        arm_e1 = half * jnp.sum(arm_diag * solved.v1 * solved.v1)
        e0 = reduced_energy(self.articulation, inputs.q0_lifted, inputs.v0, inputs.grav)
        e1 = reduced_energy(self.articulation, q1_lifted, solved.v1, inputs.grav)
        if self.policy.position_iterations > 0:
            q1_vel_lifted = self._advance_lifted(
                inputs.q0_lifted, solved.v1, inputs.safe_dt
            )
            e1_vel = reduced_energy(
                self.articulation, q1_vel_lifted, solved.v1, inputs.grav
            )
        else:
            e1_vel = e1
        split_potential_work = e1.potential - e1_vel.potential
        box_drive_work = (
            jnp.sum(solved.drive_imp * solved.v1[self.drives.v_dof_indices])
            if (self.drives is not None and self.extra_counts.drive_box > 0)
            else zero
        )
        source_work = (
            inputs.safe_dt * jnp.vdot(effort_base, solved.v1).real
            - jnp.sum((diag_aug - arm_diag) * (solved.v1 - inputs.v0) * solved.v1)
            + box_drive_work
        )
        energy_defect = (
            (e1.total + arm_e1) - (e0.total + arm_e0) - source_work - split_potential_work
        )
        split_corr_norm = inputs.safe_dt * jnp.sqrt(
            jnp.maximum(jnp.sum(solved.dv_pos * solved.dv_pos), zero)
        )
        out_finite = (
            jnp.all(jnp.isfinite(q1_principal))
            & jnp.all(jnp.isfinite(solved.v1))
            & jnp.isfinite(max_pen)
            & jnp.isfinite(max_comp_work)
            & jnp.isfinite(pos_contact_work)
            & jnp.isfinite(mom_res_energy)
            & jnp.isfinite(energy_defect)
            & jnp.isfinite(split_corr_norm)
            & e0.finite
            & e1.finite
            & e1_vel.finite
        )
        return _StepDiagnostics(
            max_pen,
            max_comp_work,
            pos_contact_work,
            mom_res_energy,
            energy_defect,
            split_corr_norm,
            out_finite,
        )

    def _assemble_step_result(
        self,
        source: ArticulatedContactSource,
        dt: Array,
        q1_principal: Array,
        w1_winding: Array,
        next_history: ContactManifoldState | None,
        watermarks: ContactCapacityWatermarks | None,
        solved: _VelocitySolveOutcome,
        diag: _StepDiagnostics,
        status: Array,
        /,
    ) -> VelocityArticulatedStepResult:
        successful = status == int(VelocityLevelArticulatedStepStatus.SUCCESS)
        stop_branches = jnp.where(
            solved.stop_active,
            jnp.where(
                solved.stop_imp > 0.0,
                int(ContactConeBranch.NORMAL_ACTIVE),
                int(ContactConeBranch.SEPARATING),
            ),
            int(ContactConeBranch.UNCLASSIFIED),
        ).astype(jnp.int8)
        candidate = ArticulatedContactSource(
            q1_principal,
            w1_winding,
            solved.v1,
            next_history,
            solved.stop_imp,
            stop_branches,
        )
        accepted = jax.tree.map(
            lambda new, old: None if new is None else jnp.where(successful, new, old),
            candidate,
            source,
            is_leaf=lambda x: x is None,
        )
        evidence = VelocityStepEvidence(
            maximum_penetration=diag.max_pen,
            maximum_complementarity_work=diag.max_comp_work,
            positive_contact_work=diag.pos_contact_work,
            momentum_residual_energy=diag.mom_res_energy,
            energy_defect=diag.energy_defect,
            split_position_correction_norm=diag.split_corr_norm,
            bilateral_constraint_residual=solved.bilateral_res,
            bilateral_work=solved.bilateral_work,
            active_contact_count=jnp.sum(solved.contact_active.astype(jnp.int32)),
            active_stop_count=jnp.sum(solved.stop_active.astype(jnp.int32)),
            patch_count=solved.patch_count,
            patch_margin=solved.patch_margin,
            peak_watermarks=watermarks,
            cone_iterations=jnp.asarray(self.policy.velocity_iterations, dtype=jnp.int32),
            finite=diag.out_finite,
            successful=successful,
            status=status,
        )
        return VelocityArticulatedStepResult(
            source=source,
            candidate=candidate,
            accepted=accepted,
            requested_duration=dt,
            evidence=evidence,
            contact_impulses=jnp.where(
                successful, solved.contact_imp, jnp.zeros_like(solved.contact_imp)
            ),
            stop_impulses=jnp.where(
                successful, solved.stop_imp, jnp.zeros_like(solved.stop_imp)
            ),
            bilateral_impulses=jnp.where(
                successful, solved.bilateral_imp, jnp.zeros_like(solved.bilateral_imp)
            ),
            successful=successful,
            status=status,
        )

    @staticmethod
    def _step_failure_status(
        *,
        input_ok: Array,
        effort_ok: Array,
        free_ok: Array,
        mass_ok: Array,
        bilateral_ok: Array,
        search_ok: Array,
        narrow_ok: Array,
        patch_overflow: Array,
        solver_ok: Array,
        history_ok: Array,
        out_finite: Array,
        split_valid: Array,
    ) -> Array:
        return _first_velocity_failure(
            (
                (
                    input_ok & effort_ok,
                    VelocityLevelArticulatedStepStatus.INVALID_INPUT,
                ),
                (free_ok, VelocityLevelArticulatedStepStatus.FREE_DYNAMICS_FAILED),
                (mass_ok, VelocityLevelArticulatedStepStatus.MASS_RESPONSE_FAILED),
                (bilateral_ok, VelocityLevelArticulatedStepStatus.BILATERAL_FAILED),
                (search_ok, VelocityLevelArticulatedStepStatus.SEARCH_INCOMPLETE),
                (narrow_ok, VelocityLevelArticulatedStepStatus.NARROW_PHASE_FAILED),
                (~patch_overflow, VelocityLevelArticulatedStepStatus.PATCH_OVERFLOW),
                (solver_ok, VelocityLevelArticulatedStepStatus.SOLVER_FAILED),
                (history_ok, VelocityLevelArticulatedStepStatus.HISTORY_FAILED),
                (
                    out_finite & split_valid,
                    VelocityLevelArticulatedStepStatus.NONFINITE_OUTPUT,
                ),
            )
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
    ) -> VelocityArticulatedStepResult:
        """Execute one opt-in velocity-level step with atomic rollback on failure."""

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
        effort_base, diag_aug, effort_ok = self._held_efforts_and_diagonal(
            inputs.q0_lifted,
            inputs.v0,
            inputs.act,
            inputs.safe_dt,
            inputs.drive_q_tgt,
            inputs.drive_v_tgt,
            md_drive_q_tgt=inputs.md_drive_q_tgt,
            md_drive_v_tgt=inputs.md_drive_v_tgt,
            motor_voltage=inputs.motor_voltage,
            motor_current=inputs.motor_current,
        )
        mass_bi = self._prepare_mass_and_bilateral(
            inputs.q0_lifted,
            inputs.v0,
            effort_base,
            diag_aug,
            inputs.grav,
            inputs.safe_dt,
        )
        search = self._search_and_warmstart(
            source,
            inputs.q0_lifted,
            mass_bi.v_free_eff,
            inputs.safe_dt,
            inputs.geom_rev,
            inputs.mat_rev,
        )
        solved = self._dispatch_velocity_solve(
            source,
            mass_bi.mass_factor,
            mass_bi.sparse_mass,
            mass_bi.bilateral,
            mass_bi.inv_mass_op,
            search,
            inputs,
            mass_bi.v_free,
            mass_bi.v_free_eff,
            mass_bi.a0,
        )
        q1_lifted = self._advance_lifted(
            inputs.q0_lifted, solved.v1 + solved.dv_pos, inputs.safe_dt
        )
        q1_principal, w1_state, split_valid = self.coordinates.split(q1_lifted)
        narrow_ok = search.narrow_ok
        rows_post: ArticulatedRouteGeometry | None = None
        if search.rows is not None and search.epoch is not None:
            rows_post = self.route_geometry(search.epoch, q1_lifted)
            narrow_ok = narrow_ok & rows_post.finite & ~jnp.any(rows_post.failed)
        next_history, post_history_ok = self._update_manifold_state(
            source.contact_history,
            rows_post,
            q1_lifted,
            solved.contact_imp,
            solved.contact_active,
            inputs.safe_dt,
            solved.v1,
            inputs.geom_rev,
            inputs.mat_rev,
        )
        diag = self._evaluate_step_diagnostics(
            mass_bi.mass_factor,
            search.rows,
            rows_post,
            inputs,
            q1_lifted,
            q1_principal,
            mass_bi.v_free,
            effort_base,
            diag_aug,
            solved,
        )
        status = self._step_failure_status(
            input_ok=inputs.input_ok,
            effort_ok=effort_ok,
            free_ok=mass_bi.free_ok,
            mass_ok=mass_bi.mass_ok,
            bilateral_ok=mass_bi.bilateral_ok & solved.bilateral_rec_ok,
            search_ok=search.search_ok,
            narrow_ok=narrow_ok,
            patch_overflow=solved.patch_overflow,
            solver_ok=solved.solver_ok,
            history_ok=search.warm_history_ok & post_history_ok,
            out_finite=diag.out_finite,
            split_valid=split_valid,
        )
        return self._assemble_step_result(
            source,
            inputs.dt,
            q1_principal,
            w1_state.winding,
            next_history,
            search.watermarks,
            solved,
            diag,
            status,
        )


__all__ = [
    "ArticulatedPassOrder",
    "PreparedVelocityArticulatedStep",
    "VelocityArticulatedStepResult",
    "VelocityLevelArticulatedStepPolicy",
    "VelocityLevelArticulatedStepStatus",
    "VelocityStepEvidence",
]
