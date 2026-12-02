#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntFlag
from math import isfinite
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_add_scaled, tree_allfinite, tree_where
from ...discretization.contact._ccd import (
    CertifiedAABBCCDPlan,
    collision_free_step_limit,
    ContactSafetyEvidence,
    InclusionCCDPlan,
)
from ...discretization.contact._compiled_search import (
    CompiledContactSearchPlan,
    LBVHContactSearchPlan,
)
from ...discretization.contact._guarantee import ContactCapability, ContactGuaranteeLevel
from ...discretization.contact._participant import (
    ContactParticipantScene,
    LinearContactParticipant,
)
from ...discretization.contact._precision import ContactPrecisionPolicy
from ...discretization.contact._search import (
    ContactCandidateEpoch,
    DenseContactSearchPlan,
    SweepAndPruneContactSearchPlan,
)
from ...discretization.contact._stencils import ContactPrimitiveProfile
from ...linalg import (
    ArraySpace,
    BlockSpace,
    DualSpace,
    FunctionLinearOperator,
    GMRES,
    LinearSolveControl,
    LinearSolveStatus,
    LinearSystem,
    solve as solve_linear,
)
from ...nonlinear._implicit import _implicit_root_result, implicit_root_result
from ...nonlinear._newton import NewtonForcingPolicy, NewtonKrylov
from ...nonlinear._types import (
    NonlinearDiagnostics,
    NonlinearProvenance,
    NonlinearResult,
    NonlinearStatus,
    NonlinearSystemProblem,
    NonlinearTermination,
)
from ...typing import checked, parse
from ..solid_mechanics._fem_dynamics import (
    FiniteElementDynamicsState,
    ImplicitNewmarkMethod,
)
from ._affine_body import (
    AffineBodyParticipant,
    AffineBodyPlan,
    prepare_affine_body_participant,
)
from ._friction import (
    ContactFrictionEvaluation,
    ContactFrictionState,
    FrictionCouplingMode,
    PreparedLaggedCoulombFriction,
)
from ._iga_contact_participant import (
    _direct_nurbs_contact_energy,
    direct_nurbs_contact_step_limit,
    DirectNURBSContactBinding,
    DirectNURBSContactEvaluation,
    evaluate_direct_nurbs_contact,
    ImplicitIGAContactParticipant,
)
from ._implicit_participant import (
    AbstractImplicitContactParticipant,
    ContactKinematicLinearization,
    ContactMeritMode,
    ContactParticipantEvaluation,
    ContactParticipantStepLimit,
    linearize_contact_kinematics,
    participant_residual,
)
from ._potential import ContactPotentialEvaluation, PreparedConvergentContactPotential


ContactCCDPlan = InclusionCCDPlan | CertifiedAABBCCDPlan
type ContactCoordinates = tuple[PyTree[Array], ...]
type ContactConvergenceNorm = Literal["step-inf", "particle-physical"]
type ContactForcingStrategy = Literal["fixed", "eisenstat-walker"]


def eisenstat_walker_forcing_term(
    previous_eta: ArrayLike,
    previous_residual_norm: ArrayLike,
    current_residual_norm: ArrayLike,
    /,
    *,
    gamma: float = 0.9,
    eta_min: float = 1.0e-8,
    eta_max: float = 0.5,
) -> Array:
    """Quadratic Eisenstat-Walker forcing term with safeguard ``eta_k >= gamma * eta_{k-1}^2``."""
    prev_eta = jnp.asarray(previous_eta)
    dtype = prev_eta.dtype
    prev_r = jnp.asarray(previous_residual_norm, dtype=dtype)
    curr_r = jnp.asarray(current_residual_norm, dtype=dtype)
    g = float(gamma)
    lo = float(eta_min)
    hi = float(eta_max)
    if (
        not isfinite(g)
        or not (0.0 < g <= 1.0)
        or not isfinite(lo)
        or not isfinite(hi)
        or not (0.0 < lo <= hi < 1.0)
    ):
        raise ValueError(
            "Eisenstat-Walker parameters must satisfy 0 < eta_min <= eta_max < 1 and 0 < gamma <= 1."
        )
    ratio = curr_r / jnp.maximum(prev_r, jnp.asarray(1.0e-30, dtype=dtype))
    g_arr = jnp.asarray(g, dtype=dtype)
    predicted = g_arr * (ratio * ratio)
    safeguarded = jnp.maximum(predicted, g_arr * (prev_eta * prev_eta))
    return jnp.clip(
        safeguarded,
        jnp.asarray(lo, dtype=dtype),
        jnp.asarray(hi, dtype=dtype),
    )


def particle_physical_step_norm(
    previous_positions: ArrayLike,
    candidate_positions: ArrayLike,
    step_size: ArrayLike | None,
    /,
    *,
    reference_velocity: float = 1.0,
) -> Array:
    """Material-point / boundary-node motion norm ``max_p ||Delta x_p|| / (dt * v_ref)``."""
    prev = jnp.asarray(previous_positions)
    cand = jnp.asarray(candidate_positions, dtype=prev.dtype)
    if prev.shape != cand.shape or prev.ndim < 2:
        raise ValueError("Positions must share shape (..., N, d).")
    v_ref = float(reference_velocity)
    if not isfinite(v_ref) or v_ref <= 0.0:
        raise ValueError("reference_velocity must be finite and positive.")
    disp = jnp.linalg.norm(cand - prev, axis=-1)
    max_disp = jnp.max(disp, initial=jnp.asarray(0.0, dtype=prev.dtype))
    scale = jnp.asarray(v_ref, dtype=prev.dtype)
    if step_size is not None:
        scale = scale * jnp.asarray(step_size, dtype=prev.dtype)
    return max_disp / jnp.maximum(scale, jnp.finfo(prev.dtype).tiny)


def grid_dof_inf_step_norm(
    previous_coordinates: ContactCoordinates,
    candidate_coordinates: ContactCoordinates,
    step_size: ArrayLike | None,
    /,
    *,
    reference_velocity: float = 1.0,
) -> Array:
    """Raw unscaled DOF infinity norm ``max_I |Delta q_I| / (dt * v_ref)``."""
    v_ref = float(reference_velocity)
    if not isfinite(v_ref) or v_ref <= 0.0:
        raise ValueError("reference_velocity must be finite and positive.")
    leaves_prev = jax.tree.leaves(previous_coordinates)
    leaves_cand = jax.tree.leaves(candidate_coordinates)
    dtype = leaves_prev[0].dtype
    max_delta = jnp.asarray(0.0, dtype=dtype)
    for left, right in zip(leaves_prev, leaves_cand, strict=True):
        max_delta = jnp.maximum(
            max_delta,
            jnp.max(jnp.abs(right - left), initial=jnp.asarray(0.0, dtype=dtype)),
        )
    scale = jnp.asarray(v_ref, dtype=dtype)
    if step_size is not None:
        scale = scale * jnp.asarray(step_size, dtype=dtype)
    return max_delta / jnp.maximum(scale, jnp.finfo(dtype).tiny)


def _broadcast_platen_vector(
    value: ArrayLike | Sequence[float], bodies: int, name: str, /
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3,):
        arr = np.broadcast_to(arr[None, :], (bodies, 3)).copy()
    if arr.shape != (bodies, 3) or np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must be finite with shape {(bodies, 3)}.")
    return arr


def _broadcast_platen_scalar(
    value: ArrayLike, bodies: int, name: str, /, *, positive: bool
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == ():
        arr = np.full((bodies,), float(arr), dtype=np.float64)
    if arr.shape != (bodies,) or np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must be finite per platen body.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive per platen body.")
    return arr


@final
class PressureControlledABDPlatenPlan(StrictModule, NonTrainableState):
    """Force-controlled confining pressure load for Affine Body Dynamics platens.

    Applies ``F_platen = -p_target * A_platen * n_platen`` at the consistent mass
    centroid so the normal translation DOF is strictly force-controlled while
    lateral and/or affine drift modes orthogonal to ``n_platen`` remain locked
    with identically zero bias along ``n_platen``.
    """

    affine_plan: AffineBodyPlan
    platen_normal: Array
    platen_area: Array
    target_pressure: Array
    constraint_stiffness: Array
    prescribed_lateral_displacement: Array
    centroid_weights: Array
    constrain_lateral: bool = eqx.field(static=True)
    constrain_affine: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        affine_plan: AffineBodyPlan,
        platen_normal: ArrayLike | Sequence[float],
        platen_area: ArrayLike,
        target_pressure: ArrayLike,
        /,
        *,
        constraint_stiffness: ArrayLike = 1.0e6,
        prescribed_lateral_displacement: ArrayLike | Sequence[float] | None = None,
        constrain_lateral: bool = True,
        constrain_affine: bool = True,
        plan_id: str | None = None,
    ) -> None:
        bodies = affine_plan.reference_controls.shape[0]
        normal = _broadcast_platen_vector(platen_normal, bodies, "platen_normal")
        norms = np.linalg.norm(normal, axis=-1)
        if np.any(norms <= 1.0e-12):
            raise ValueError("platen_normal vectors must be nonzero.")
        unit_normal = normal / norms[:, None]
        area = _broadcast_platen_scalar(platen_area, bodies, "platen_area", positive=True)
        pressure = _broadcast_platen_scalar(
            target_pressure, bodies, "target_pressure", positive=False
        )
        stiff = _broadcast_platen_scalar(
            constraint_stiffness, bodies, "constraint_stiffness", positive=True
        )
        if prescribed_lateral_displacement is None:
            lateral = np.zeros((bodies, 3), dtype=np.float64)
        else:
            raw_lat = _broadcast_platen_vector(
                prescribed_lateral_displacement,
                bodies,
                "prescribed_lateral_displacement",
            )
            lateral = (
                raw_lat
                - np.sum(raw_lat * unit_normal, axis=-1, keepdims=True) * unit_normal
            )

        mass_host = np.asarray(affine_plan.control_mass, dtype=np.float64)
        lumped = np.sum(mass_host, axis=-1)
        centroid = lumped / np.sum(lumped, axis=-1, keepdims=True)
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "pressure-controlled-abd-platen",
                    "affine": affine_plan.plan_id,
                    "normal": array_tree_fingerprint(unit_normal),
                    "area": array_tree_fingerprint(area),
                    "pressure": array_tree_fingerprint(pressure),
                    "stiffness": array_tree_fingerprint(stiff),
                    "lateral": array_tree_fingerprint(lateral),
                    "constrain_lateral": bool(constrain_lateral),
                    "constrain_affine": bool(constrain_affine),
                }
            )
            if plan_id is None
            else str(plan_id)
        )
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.affine_plan = affine_plan
        self.platen_normal = jnp.asarray(unit_normal, dtype=jnp.float64)
        self.platen_area = jnp.asarray(area, dtype=jnp.float64)
        self.target_pressure = jnp.asarray(pressure, dtype=jnp.float64)
        self.constraint_stiffness = jnp.asarray(stiff, dtype=jnp.float64)
        self.prescribed_lateral_displacement = jnp.asarray(lateral, dtype=jnp.float64)
        self.centroid_weights = jnp.asarray(centroid, dtype=jnp.float64)
        self.constrain_lateral = bool(constrain_lateral)
        self.constrain_affine = bool(constrain_affine)
        self.plan_id = identifier

    def platen_force(self, target_pressure: ArrayLike | None = None, /) -> Array:
        """Exact confining platen load ``F_platen = -p_target * A_platen * n_platen``."""
        pressure = (
            self.target_pressure
            if target_pressure is None
            else jnp.broadcast_to(
                jnp.asarray(target_pressure, dtype=self.platen_normal.dtype),
                self.target_pressure.shape,
            )
        )
        return -(pressure * self.platen_area)[:, None] * self.platen_normal

    def prepare(
        self,
        /,
        *,
        method: ImplicitNewmarkMethod | None = None,
        precision: ContactPrecisionPolicy | None = None,
    ) -> PressureControlledABDPlatenParticipant:
        return prepare_pressure_controlled_abd_platen(
            self, method=method, precision=precision
        )


@final
class PressureControlledABDPlatenParticipant(AbstractImplicitContactParticipant):
    """Force-controlled zero-drift ABD platen participant for monolithic contact."""

    plan: PressureControlledABDPlatenPlan
    base: AffineBodyParticipant
    _participant_id: str = eqx.field(static=True)

    @property
    def participant_id(self) -> str:
        return self._participant_id

    @property
    def geometry(self) -> LinearContactParticipant:
        return self.base.geometry

    @property
    def dof_space(self) -> ArraySpace:
        return self.base.dof_space

    @property
    def has_potential(self) -> bool:
        return True

    def _platen_energy(self, state: Array, args: Any, /) -> Array:
        dtype = state.dtype
        pressure = self.plan.target_pressure.astype(dtype)
        lateral_target = self.plan.prescribed_lateral_displacement.astype(dtype)
        if isinstance(args, Mapping):
            if "target_pressure" in args:
                pressure = jnp.broadcast_to(
                    jnp.asarray(args["target_pressure"], dtype=dtype),
                    pressure.shape,
                )
            if "prescribed_lateral_displacement" in args:
                raw_lat = jnp.broadcast_to(
                    jnp.asarray(args["prescribed_lateral_displacement"], dtype=dtype),
                    lateral_target.shape,
                )
                n_unit = self.plan.platen_normal.astype(dtype)
                lateral_target = (
                    raw_lat - jnp.sum(raw_lat * n_unit, axis=-1, keepdims=True) * n_unit
                )
        n_unit = self.plan.platen_normal.astype(dtype)
        area = self.plan.platen_area.astype(dtype)
        weights = self.plan.centroid_weights.astype(dtype)
        u_bar = jnp.sum(weights[:, :, None] * state, axis=1)
        u_n_scalar = jnp.sum(u_bar * n_unit, axis=-1)
        # External dead-load potential E_p = -F_platen . u_bar = +p * A * (u_bar . n).
        energy = jnp.sum(pressure * area * u_n_scalar)
        k_c = self.plan.constraint_stiffness.astype(dtype)
        if self.plan.constrain_lateral and self.plan.constrain_affine:
            target = (
                u_n_scalar[:, None, None] * n_unit[:, None, :]
                + lateral_target[:, None, :]
            )
            diff = state - target
            energy = energy + 0.5 * jnp.sum(k_c[:, None, None] * diff * diff)
        elif self.plan.constrain_lateral:
            u_t = u_bar - u_n_scalar[:, None] * n_unit - lateral_target
            energy = energy + 0.5 * jnp.sum(k_c[:, None] * u_t * u_t)
        elif self.plan.constrain_affine:
            affine_diff = state - u_bar[:, None, :]
            energy = energy + 0.5 * jnp.sum(
                k_c[:, None, None] * affine_diff * affine_diff
            )
        return energy

    def potential(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        value = self.dof_space.validate(state)
        return self.base.potential(
            value, committed_history, accepted_state, time, step_size, args
        ) + self._platen_energy(value, args)

    def evaluate(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantEvaluation:
        value = self.dof_space.validate(state)
        base_eval = self.base.evaluate(
            value, committed_history, accepted_state, time, step_size, args
        )
        extra_energy, extra_grad = jax.value_and_grad(self._platen_energy)(value, args)
        total_residual = base_eval.residual + extra_grad
        total_energy = (
            extra_energy
            if base_eval.potential_energy is None
            else base_eval.potential_energy + extra_energy
        )
        finite = (
            base_eval.successful
            & jnp.isfinite(extra_energy)
            & jnp.all(jnp.isfinite(total_residual))
        )
        return ContactParticipantEvaluation(
            total_residual,
            base_eval.trial_history,
            total_energy,
            finite,
            base_eval.admissible & finite,
            base_eval.tangent_successful & finite,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.zeros((), dtype=value.dtype),
            base_eval.suggested_step,
            jnp.where(finite, jnp.int32(0), jnp.int32(1)),
            base_eval.diagnostics,
        )

    def residual_jvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        value = self.dof_space.validate(state)
        tangent = self.dof_space.validate(direction)
        base_jvp = self.base.residual_jvp(
            value, tangent, committed_history, accepted_state, time, step_size, args
        )
        extra_jvp = jax.jvp(
            lambda q: jax.grad(self._platen_energy)(q, args), (value,), (tangent,)
        )[1]
        return base_jvp + extra_jvp

    def potential_hvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        return self.residual_jvp(
            state, direction, committed_history, accepted_state, time, step_size, args
        )

    def step_limit(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantStepLimit:
        return self.base.step_limit(
            state, direction, accepted_state, time, step_size, args
        )

    def contact_velocity(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array,
        args: Any,
        /,
    ) -> Array:
        return self.base.contact_velocity(
            state, committed_history, accepted_state, time, step_size, args
        )

    def contact_velocity_scale(self, step_size: Array, /) -> Array:
        return self.base.contact_velocity_scale(step_size)


@checked
def prepare_pressure_controlled_abd_platen(
    plan: PressureControlledABDPlatenPlan,
    /,
    *,
    method: ImplicitNewmarkMethod | None = None,
    precision: ContactPrecisionPolicy | None = None,
) -> PressureControlledABDPlatenParticipant:
    """Prepare one force-controlled zero-drift ABD platen contact participant."""
    base = prepare_affine_body_participant(
        plan.affine_plan, method=method, precision=precision
    )
    return PressureControlledABDPlatenParticipant(
        plan, base, f"{plan.plan_id}:platen-mechanics"
    )


@checked
def platen_normal_stress(
    plan: PressureControlledABDPlatenPlan, control_effort: ArrayLike, /
) -> Array:
    """Compute achieved platen normal confining stress ``(sum_a f_a . n) / A``."""
    effort = jnp.asarray(control_effort, dtype=plan.platen_normal.dtype)
    expected = plan.affine_plan.reference_controls.shape
    if effort.shape != expected:
        raise ValueError(f"control_effort must have shape {expected}.")
    net_force = jnp.sum(effort, axis=1)
    normal_reaction = jnp.sum(net_force * plan.platen_normal, axis=-1)
    return normal_reaction / plan.platen_area


class ContactRejectionReason(IntFlag):
    NONE = 0
    SEARCH = 1 << 0
    CCD = 1 << 1
    PARTICIPANT = 1 << 2
    NONLINEAR = 1 << 3
    CONTACT = 1 << 4
    NONFINITE = 1 << 5
    FRICTION = 1 << 6
    ENVELOPE = 1 << 7
    POTENTIAL = 1 << 8


@final
class ContactSolvePolicy(StrictModule, NonTrainableState):
    __strict_contract__ = True
    merit: ContactMeritMode = eqx.field(static=True)
    method: NewtonKrylov
    termination: NonlinearTermination
    maximum_lag_iterations: int = eqx.field(static=True)
    lag_tolerance: float = eqx.field(static=True)
    friction_coupling: FrictionCouplingMode = eqx.field(static=True)
    convergence_norm: ContactConvergenceNorm = eqx.field(static=True)
    reference_velocity: float = eqx.field(static=True)
    physical_step_tolerance: float = eqx.field(static=True)
    forcing_strategy: ContactForcingStrategy = eqx.field(static=True)
    forcing_gamma: float = eqx.field(static=True)
    forcing_eta_min: float = eqx.field(static=True)
    forcing_eta_max: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        merit: ContactMeritMode = "automatic",
        method: NewtonKrylov | None = None,
        termination: NonlinearTermination | None = None,
        maximum_lag_iterations: int = 4,
        lag_tolerance: float = 1e-8,
        friction_coupling: FrictionCouplingMode = "lagged",
        convergence_norm: ContactConvergenceNorm = "step-inf",
        reference_velocity: float = 1.0,
        physical_step_tolerance: float = 1e-6,
        forcing_strategy: ContactForcingStrategy = "fixed",
        forcing_gamma: float = 0.9,
        forcing_eta_min: float = 1e-8,
        forcing_eta_max: float = 0.5,
    ) -> None:
        merit_ = parse(merit, ContactMeritMode, "merit")
        coupling_ = parse(friction_coupling, FrictionCouplingMode, "friction_coupling")
        norm_ = parse(convergence_norm, ContactConvergenceNorm, "convergence_norm")
        forcing_ = parse(forcing_strategy, ContactForcingStrategy, "forcing_strategy")
        method_ = NewtonKrylov() if method is None else method
        termination_ = NonlinearTermination() if termination is None else termination
        if not isinstance(method_, NewtonKrylov):
            raise TypeError("method must be NewtonKrylov.")
        if not isinstance(method_.linear_policy.method, GMRES):
            raise ValueError("Monolithic contact requires nonsymmetric GMRES.")
        if not isinstance(termination_, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination.")
        if maximum_lag_iterations < 1:
            raise ValueError("maximum_lag_iterations must be positive.")
        if not isfinite(lag_tolerance) or lag_tolerance <= 0:
            raise ValueError("lag_tolerance must be finite and positive.")
        v_ref = float(reference_velocity)
        phys_tol = float(physical_step_tolerance)
        gamma_v = float(forcing_gamma)
        eta_min_v = float(forcing_eta_min)
        eta_max_v = float(forcing_eta_max)
        if not isfinite(v_ref) or v_ref <= 0.0:
            raise ValueError("reference_velocity must be finite and positive.")
        if not isfinite(phys_tol) or phys_tol <= 0.0:
            raise ValueError("physical_step_tolerance must be finite and positive.")
        if (
            not isfinite(gamma_v)
            or not (0.0 < gamma_v <= 1.0)
            or not isfinite(eta_min_v)
            or not isfinite(eta_max_v)
            or not (0.0 < eta_min_v <= eta_max_v < 1.0)
        ):
            raise ValueError(
                "Forcing parameters must satisfy 0 < forcing_gamma <= 1 and 0 < forcing_eta_min <= forcing_eta_max < 1."
            )
        self.merit = merit_
        self.method = method_
        self.termination = termination_
        self.maximum_lag_iterations = maximum_lag_iterations
        self.lag_tolerance = lag_tolerance
        self.friction_coupling = coupling_
        self.convergence_norm = norm_
        self.reference_velocity = v_ref
        self.physical_step_tolerance = phys_tol
        self.forcing_strategy = forcing_
        self.forcing_gamma = gamma_v
        self.forcing_eta_min = eta_min_v
        self.forcing_eta_max = eta_max_v


def _validate_nurbs_contacts(
    nurbs_contacts: Sequence[DirectNURBSContactBinding],
    members: tuple[AbstractImplicitContactParticipant, ...],
    contact_scene: ContactParticipantScene,
    /,
) -> tuple[DirectNURBSContactBinding, ...]:
    bindings = tuple(nurbs_contacts)
    for binding in bindings:
        if not isinstance(binding, DirectNURBSContactBinding):
            raise TypeError("nurbs_contacts entries must be DirectNURBSContactBinding.")
        if binding.query_geometry_index >= len(contact_scene.participants):
            raise ValueError("NURBS contact query_geometry_index is out of bounds.")
        if contact_scene.ambient_dimension != 3:
            raise ValueError("Direct Point-NURBS contact requires a 3-D collision scene.")
        if binding.iga_participant_index is not None:
            if binding.iga_participant_index >= len(members):
                raise ValueError("NURBS contact iga_participant_index is out of bounds.")
            owner = members[binding.iga_participant_index]
            if not isinstance(owner, ImplicitIGAContactParticipant):
                raise TypeError(
                    "iga_participant_index must reference an ImplicitIGAContactParticipant."
                )
            if owner.surface.surface_id != binding.surface.surface_id:
                raise ValueError("NURBS binding surface does not match IGA participant.")
    return bindings


def _validate_geometry_owners(
    contact_scene: ContactParticipantScene,
    members: tuple[AbstractImplicitContactParticipant, ...],
    owners: tuple[int | None, ...],
    fixed: tuple[PyTree[Array] | None, ...],
    /,
) -> tuple[tuple[PyTree[Array] | None, ...], bool]:
    if len(owners) != len(contact_scene.participants) or len(fixed) != len(owners):
        raise ValueError("Each geometry participant requires an explicit owner binding.")
    validated_fixed: list[PyTree[Array] | None] = []
    for geometry, owner, value in zip(
        contact_scene.participants, owners, fixed, strict=True
    ):
        if owner is None:
            if value is None:
                raise ValueError("Fixed geometry requires an explicit configuration.")
            validated_fixed.append(geometry.source_space.validate(value))
        else:
            if owner < 0 or owner >= len(members) or value is not None:
                raise ValueError("Geometry owner index/fixed state is invalid.")
            if not geometry.source_space.compatible(
                members[owner].dof_space
            ) or not geometry.tangent_space.compatible(members[owner].dof_space):
                raise ValueError("Geometry and mechanics DOF spaces must agree.")
            validated_fixed.append(None)
        if owner is not None and not geometry.capabilities & (
            ContactCapability.LINEAR_TRAJECTORY | ContactCapability.NONLINEAR_TRAJECTORY
        ):
            raise ValueError(
                "Nonlinear monolithic geometry requires a conservative full-path provider."
            )
    linear_trajectory = all(
        owner is None or bool(geometry.capabilities & ContactCapability.LINEAR_TRAJECTORY)
        for geometry, owner in zip(contact_scene.participants, owners, strict=True)
    )
    return tuple(validated_fixed), linear_trajectory


def _validate_monolithic_components(
    contact_scene: ContactParticipantScene,
    contact: PreparedConvergentContactPotential,
    search: (
        DenseContactSearchPlan
        | SweepAndPruneContactSearchPlan
        | CompiledContactSearchPlan
        | LBVHContactSearchPlan
    ),
    ccd: ContactCCDPlan,
    friction: PreparedLaggedCoulombFriction | None,
    linear_trajectory: bool,
    /,
) -> None:
    if not linear_trajectory and isinstance(ccd, CertifiedAABBCCDPlan):
        raise ValueError(
            "Nonlinear enclosure paths cannot claim rounding-certified CCD without a rounding certificate."
        )
    if contact.scene.scene_id != contact_scene.scene_id:
        raise ValueError("Contact potential must belong to this participant scene.")
    if search.activation_distance != contact.plan.activation_distance:
        raise ValueError("Search and barrier activation distances must agree.")
    if (
        isinstance(search, (CompiledContactSearchPlan, LBVHContactSearchPlan))
        and search.scene_id != contact_scene.scene_id
    ):
        raise ValueError("Device contact search must be prepared for this scene.")
    if search.primitive_profile != ContactPrimitiveProfile.MESH:
        raise ValueError("Monolithic barrier contact uses the mesh route profile.")
    if friction is not None and friction.scene.scene_id != contact_scene.scene_id:
        raise ValueError("Friction must belong to this participant scene.")


@final
class MonolithicContactPlan(StrictModule, NonTrainableState):
    participants: tuple[AbstractImplicitContactParticipant, ...]
    contact_scene: ContactParticipantScene
    contact: PreparedConvergentContactPotential
    search: (
        DenseContactSearchPlan
        | SweepAndPruneContactSearchPlan
        | CompiledContactSearchPlan
        | LBVHContactSearchPlan
    )
    ccd: ContactCCDPlan
    geometry_owner_indices: tuple[int | None, ...] = eqx.field(static=True)
    fixed_geometry_states: tuple[PyTree[Array] | None, ...]
    friction: PreparedLaggedCoulombFriction | None
    policy: ContactSolvePolicy
    dof_space: BlockSpace
    linear_trajectory: bool = eqx.field(static=True)
    nurbs_contacts: tuple[DirectNURBSContactBinding, ...]
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        participants: Sequence[AbstractImplicitContactParticipant],
        contact_scene: ContactParticipantScene,
        contact: PreparedConvergentContactPotential,
        search: (
            DenseContactSearchPlan
            | SweepAndPruneContactSearchPlan
            | CompiledContactSearchPlan
            | LBVHContactSearchPlan
        ),
        ccd: ContactCCDPlan,
        /,
        *,
        geometry_owner_indices: Sequence[int | None],
        fixed_geometry_states: Sequence[PyTree[Array] | None],
        friction: PreparedLaggedCoulombFriction | None = None,
        policy: ContactSolvePolicy | None = None,
        nurbs_contacts: Sequence[DirectNURBSContactBinding] = (),
    ) -> None:
        members = tuple(participants)
        if not members or not all(
            isinstance(p, AbstractImplicitContactParticipant) for p in members
        ):
            raise TypeError("participants must contain mechanics participants.")
        ids = tuple(p.participant_id for p in members)
        if len(set(ids)) != len(ids):
            raise ValueError("Mechanics participant IDs must be unique.")
        owners = tuple(geometry_owner_indices)
        validated_fixed, linear_trajectory = _validate_geometry_owners(
            contact_scene, members, owners, tuple(fixed_geometry_states)
        )
        _validate_monolithic_components(
            contact_scene, contact, search, ccd, friction, linear_trajectory
        )
        nurbs_bindings = _validate_nurbs_contacts(nurbs_contacts, members, contact_scene)
        policy_ = ContactSolvePolicy() if policy is None else policy
        if policy_.merit == "potential" and not all(p.has_potential for p in members):
            raise ValueError(
                "Potential merit requires every mechanics contribution to have a verified potential."
            )
        space = BlockSpace(tuple(p.dof_space for p in members), names=ids)
        self.participants = members
        self.contact_scene = contact_scene
        self.contact = contact
        self.search = search
        self.ccd = ccd
        self.geometry_owner_indices = owners
        self.fixed_geometry_states = validated_fixed
        self.friction = friction
        self.policy = policy_
        self.dof_space = space
        self.linear_trajectory = linear_trajectory
        self.nurbs_contacts = nurbs_bindings
        self.plan_id = canonical_fingerprint(
            {
                "kind": "monolithic-contact",
                "participants": ids,
                "scene": contact_scene.scene_id,
                "contact": contact.prepared_id,
                "search": search.plan_id,
                "ccd": ccd.plan_id,
                "owners": owners,
                "friction": None if friction is None else friction.prepared_id,
                "merit": policy_.merit,
                "friction_coupling": policy_.friction_coupling,
                "convergence_norm": policy_.convergence_norm,
                "forcing_strategy": policy_.forcing_strategy,
                "nurbs_contacts": tuple(b.binding_id for b in nurbs_bindings),
                "method": policy_.method.method_id,
                "termination": repr(policy_.termination),
                "lag": (policy_.maximum_lag_iterations, policy_.lag_tolerance),
                "numeric": array_tree_fingerprint((members, contact, validated_fixed)),
                "method_settings": repr(policy_.method),
            }
        )

    def geometry_states(self, coordinates: ContactCoordinates, /) -> ContactCoordinates:
        values: list[PyTree[Array]] = []
        for owner, fixed in zip(
            self.geometry_owner_indices, self.fixed_geometry_states, strict=True
        ):
            if owner is None:
                if fixed is None:
                    raise ValueError("Missing fixed geometry state.")
                values.append(fixed)
            else:
                values.append(coordinates[owner])
        return tuple(values)


@final
class MonolithicContactState(StrictModule, NonTrainableState):
    coordinates: ContactCoordinates
    histories: tuple[PyTree[Array], ...]
    time: Array
    step: Array
    state_version: Array
    friction_state: ContactFrictionState | None
    plan_id: str = eqx.field(static=True)
    state_id: str = eqx.field(static=True)


@checked
def initialize_monolithic_contact_state(
    plan: MonolithicContactPlan,
    coordinates: Sequence[PyTree[Array]],
    histories: Sequence[PyTree[Array]],
    /,
    *,
    time: ArrayLike = 0.0,
) -> MonolithicContactState:
    q = plan.dof_space.validate(tuple(coordinates))
    history = tuple(histories)
    if len(history) != len(q):
        raise ValueError("Each mechanics participant requires a committed history.")
    dtype = jax.tree.leaves(q)[0].dtype
    time_ = jnp.asarray(time, dtype=dtype)
    if time_.shape != () or not np.isfinite(np.asarray(time_)).all():
        raise ValueError("time must be one finite scalar.")
    frame = None
    if plan.friction is not None:
        positions = plan.contact_scene.positions(plan.geometry_states(q))
        epoch = plan.search.build(plan.contact_scene, positions)
        frame = plan.friction.build_state(positions, epoch, state_version=0)
    return MonolithicContactState(
        q,
        history,
        time_,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        frame,
        plan.plan_id,
        canonical_fingerprint({"kind": "monolithic-contact-state", "plan": plan.plan_id}),
    )


def _kinematic_linearizations(
    plan: MonolithicContactPlan, coordinates: ContactCoordinates, /
) -> tuple[ContactKinematicLinearization, ...]:
    return tuple(
        linearize_contact_kinematics(geometry, q)
        for geometry, q in zip(
            plan.contact_scene.participants,
            plan.geometry_states(coordinates),
            strict=True,
        )
    )


@final
class _ContactEvaluation(StrictModule):
    participants: tuple[ContactParticipantEvaluation, ...]
    contact: ContactPotentialEvaluation
    friction: ContactFrictionEvaluation | None
    successful: Array
    nurbs: tuple[DirectNURBSContactEvaluation, ...] = ()


@final
class _ContactTrajectory(StrictModule):
    plan: MonolithicContactPlan
    coordinates: ContactCoordinates
    direction: ContactCoordinates

    def __call__(
        self, lower_time: Array, upper_time: Array, /
    ) -> tuple[Array, Array, Array]:
        first = jax.tree.map(
            lambda q, dq: q + lower_time.astype(q.dtype) * dq,
            self.coordinates,
            self.direction,
        )
        second = jax.tree.map(
            lambda q, dq: q + upper_time.astype(q.dtype) * dq,
            self.coordinates,
            self.direction,
        )
        first_states = self.plan.geometry_states(first)
        second_states = self.plan.geometry_states(second)
        lower: list[Array] = []
        upper: list[Array] = []
        successful = jnp.asarray(True, dtype=jnp.bool_)
        for geometry, owner, q0, q1 in zip(
            self.plan.contact_scene.participants,
            self.plan.geometry_owner_indices,
            first_states,
            second_states,
            strict=True,
        ):
            if owner is None:
                positions = geometry.positions(q0)
                lower.append(positions)
                upper.append(positions)
            else:
                evidence = geometry.trajectory_bounds(q0, q1)
                lower.append(evidence.lower)
                upper.append(evidence.upper)
                successful = (
                    successful
                    & evidence.finite
                    & evidence.successful
                    & (
                        evidence.guarantee_level
                        >= int(ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE)
                    )
                )
        return (
            jnp.concatenate(tuple(lower), axis=0),
            jnp.concatenate(tuple(upper), axis=0),
            successful,
        )


def _nonlinear_envelope_limit(
    epoch: ContactCandidateEpoch, trajectory: _ContactTrajectory, maximum: Array, /
) -> Array:
    zero = jnp.zeros_like(maximum)

    def enclosed(rate: Array) -> Array:
        lower, upper, successful = trajectory(zero, rate)
        return successful & epoch.covers(lower, upper)

    def bisect(_: None) -> Array:
        def body(index: int, bracket: tuple[Array, Array]) -> tuple[Array, Array]:
            del index
            lower, upper = bracket
            midpoint = (lower + upper) * 0.5
            valid = enclosed(midpoint)
            return jnp.where(valid, midpoint, lower), jnp.where(valid, upper, midpoint)

        lower, _ = jax.lax.fori_loop(0, 40, body, (zero, maximum))
        return lower

    limit = jax.lax.cond(enclosed(maximum), lambda _: maximum, bisect, None)
    return jnp.where(enclosed(zero), limit, zero)


def _dynamic_friction_coefficient(args: Any, /) -> Array | None:
    if isinstance(args, Mapping) and "friction_coefficient" in args:
        return jnp.asarray(args["friction_coefficient"])
    return None


def _nurbs_control_points(
    plan: MonolithicContactPlan,
    binding: DirectNURBSContactBinding,
    coordinates: ContactCoordinates,
    /,
) -> Array:
    if binding.iga_participant_index is None:
        if binding.fixed_control_points is None:
            raise ValueError("Fixed NURBS binding missing fixed_control_points.")
        return binding.fixed_control_points
    owner = plan.participants[binding.iga_participant_index]
    if not isinstance(owner, ImplicitIGAContactParticipant):
        raise TypeError("NURBS binding must reference ImplicitIGAContactParticipant.")
    return owner.current_control_points(coordinates[binding.iga_participant_index])


def _evaluate_nurbs_bindings(
    plan: MonolithicContactPlan,
    coordinates: ContactCoordinates,
    positions: Array,
    velocity: Array | None,
    rates: ContactCoordinates | None,
    dynamic_mu: Array | None,
    /,
) -> tuple[DirectNURBSContactEvaluation, ...]:
    results: list[DirectNURBSContactEvaluation] = []
    for binding in plan.nurbs_contacts:
        begin, end = plan.contact_scene.vertex_offsets[
            binding.query_geometry_index : binding.query_geometry_index + 2
        ]
        q_pos = positions[begin:end]
        q_vel = None if velocity is None else velocity[begin:end]
        ctrl = _nurbs_control_points(plan, binding, coordinates)
        c_vel = (
            None
            if rates is None or binding.iga_participant_index is None
            else rates[binding.iga_participant_index]
        )
        mu_override = dynamic_mu if binding.friction_coefficient is not None else None
        results.append(
            evaluate_direct_nurbs_contact(
                binding,
                q_pos,
                ctrl,
                query_velocities=q_vel,
                control_velocities=c_vel,
                friction_coefficient=mu_override,
            )
        )
    return tuple(results)


def _merge_nurbs_contact_potential(
    contact: ContactPotentialEvaluation,
    nurbs_evals: tuple[DirectNURBSContactEvaluation, ...],
    /,
) -> ContactPotentialEvaluation:
    if not nurbs_evals:
        return contact
    energy = contact.energy
    min_gap = contact.minimum_gap
    active = contact.active_contacts
    action_reaction = contact.action_reaction_residual
    finite = contact.finite
    nonneg = contact.nonnegative_energy
    successful = contact.successful
    for item in nurbs_evals:
        energy = energy + item.energy
        min_gap = jnp.minimum(min_gap, item.minimum_gap)
        active = active + item.active_contacts
        action_reaction = jnp.maximum(action_reaction, item.action_reaction_residual)
        finite = finite & item.finite
        nonneg = nonneg & (item.energy >= 0.0)
        successful = successful & item.successful
    return eqx.tree_at(
        lambda c: (
            c.energy,
            c.minimum_gap,
            c.active_contacts,
            c.action_reaction_residual,
            c.finite,
            c.nonnegative_energy,
            c.successful,
        ),
        contact,
        (energy, min_gap, active, action_reaction, finite, nonneg, successful),
    )


@final
class _ContactRuntime(StrictModule):
    plan: MonolithicContactPlan
    accepted: MonolithicContactState
    epoch: ContactCandidateEpoch
    step_size: Array | None
    friction_state: ContactFrictionState | None
    potential_merit: bool = eqx.field(static=True)

    def __call__(
        self, coordinates: ContactCoordinates, args: Any, /
    ) -> tuple[ContactCoordinates, _ContactEvaluation]:
        return self.residual(coordinates, args)

    def _velocities(
        self,
        coordinates: ContactCoordinates,
        geometry: ContactCoordinates,
        args: Any,
        /,
    ) -> tuple[ContactCoordinates, Array]:
        if self.step_size is None:
            raise ValueError("Contact velocities require a positive step_size.")
        rates = tuple(
            p.contact_velocity(q, h, qn, self.accepted.time, self.step_size, args)
            for p, q, h, qn in zip(
                self.plan.participants,
                coordinates,
                self.accepted.histories,
                self.accepted.coordinates,
                strict=True,
            )
        )
        geometry_rates = tuple(
            geometry_member.tangent_space.zeros() if owner is None else rates[owner]
            for geometry_member, owner in zip(
                self.plan.contact_scene.participants,
                self.plan.geometry_owner_indices,
                strict=True,
            )
        )
        return rates, self.plan.contact_scene.velocities(geometry, geometry_rates)

    def evaluations(
        self, coordinates: ContactCoordinates, args: Any, /
    ) -> _ContactEvaluation:
        values = tuple(
            p.evaluate(q, h, qn, self.accepted.time, self.step_size, args)
            for p, q, h, qn in zip(
                self.plan.participants,
                coordinates,
                self.accepted.histories,
                self.accepted.coordinates,
                strict=True,
            )
        )
        geometry = self.plan.geometry_states(coordinates)
        positions = self.plan.contact_scene.positions(geometry)
        contact = self.plan.contact.evaluate(
            positions, self.epoch, participant_states=geometry
        )
        dynamic_mu = _dynamic_friction_coefficient(args)
        need_nurbs_vel = bool(self.plan.nurbs_contacts) and (
            any(b.friction_coefficient is not None for b in self.plan.nurbs_contacts)
            or dynamic_mu is not None
        )
        rates: ContactCoordinates | None = None
        velocity: Array | None = None
        if self.plan.friction is not None or (
            need_nurbs_vel and self.step_size is not None
        ):
            rates, velocity = self._velocities(coordinates, geometry, args)
        friction: ContactFrictionEvaluation | None = None
        if self.plan.friction is not None:
            if self.step_size is None or velocity is None:
                raise ValueError("Incremental friction requires a positive step size.")
            match self.plan.policy.friction_coupling:
                case "lagged":
                    if self.friction_state is None:
                        raise ValueError(
                            "Lagged friction requires a frozen friction frame."
                        )
                    friction = self.plan.friction.evaluate(
                        velocity, self.friction_state, participant_states=geometry
                    )
                case "fully-implicit":
                    friction = self.plan.friction.evaluate_fully_implicit(
                        positions,
                        velocity,
                        self.epoch,
                        coefficient=dynamic_mu,
                        participant_states=geometry,
                    )
                case unreachable:
                    assert_never(unreachable)
        nurbs_evals = _evaluate_nurbs_bindings(
            self.plan, coordinates, positions, velocity, rates, dynamic_mu
        )
        merged_contact = _merge_nurbs_contact_potential(contact, nurbs_evals)
        successful = merged_contact.successful & self.epoch.successful
        for value in values:
            successful = (
                successful
                & value.successful
                & value.admissible
                & value.tangent_successful
            )
            if self.potential_merit:
                successful = (
                    successful
                    & value.potential_consistency_checked
                    & jnp.isfinite(value.potential_consistency_defect)
                    & (
                        value.potential_consistency_defect
                        <= self.plan.policy.lag_tolerance
                    )
                )
        if friction is not None:
            successful = successful & friction.successful
        return _ContactEvaluation(
            values, merged_contact, friction, successful, nurbs_evals
        )

    def residual(
        self, coordinates: ContactCoordinates, args: Any, /
    ) -> tuple[ContactCoordinates, _ContactEvaluation]:
        evidence = self.evaluations(coordinates, args)
        residual = tuple(
            participant_residual(p, q, h, qn, self.accepted.time, self.step_size, args)
            for p, q, h, qn in zip(
                self.plan.participants,
                coordinates,
                self.accepted.histories,
                self.accepted.coordinates,
                strict=True,
            )
        )
        result = list(residual)
        linearizations = _kinematic_linearizations(self.plan, coordinates)
        for force in (
            evidence.contact.surface_force,
            None if evidence.friction is None else evidence.friction.surface_force,
        ):
            if force is not None:
                for index, (owner, linearization) in enumerate(
                    zip(self.plan.geometry_owner_indices, linearizations, strict=True)
                ):
                    if owner is not None:
                        begin, end = self.plan.contact_scene.vertex_offsets[
                            index : index + 2
                        ]
                        value = linearization.tangent.transpose_mv(force[begin:end])
                        result[owner] = tree_add_scaled(result[owner], value, -1.0)
        for binding, nurbs_eval in zip(
            self.plan.nurbs_contacts, evidence.nurbs, strict=True
        ):
            q_owner = self.plan.geometry_owner_indices[binding.query_geometry_index]
            if q_owner is not None:
                total_q_force = nurbs_eval.query_force + nurbs_eval.friction_query_force
                pulled = linearizations[
                    binding.query_geometry_index
                ].tangent.transpose_mv(total_q_force)
                result[q_owner] = tree_add_scaled(result[q_owner], pulled, -1.0)
            if binding.iga_participant_index is not None:
                total_c_force = (
                    nurbs_eval.control_force + nurbs_eval.friction_control_force
                )
                result[binding.iga_participant_index] = tree_add_scaled(
                    result[binding.iga_participant_index], total_c_force, -1.0
                )
        return tuple(result), evidence

    def potential(self, coordinates: ContactCoordinates, args: Any, /) -> Array:
        geometry = self.plan.geometry_states(coordinates)
        positions = self.plan.contact_scene.positions(geometry)
        energy = self.plan.contact.energy(positions, self.epoch)
        for binding in self.plan.nurbs_contacts:
            begin, end = self.plan.contact_scene.vertex_offsets[
                binding.query_geometry_index : binding.query_geometry_index + 2
            ]
            ctrl = _nurbs_control_points(self.plan, binding, coordinates)
            energy = energy + _direct_nurbs_contact_energy(
                binding, positions[begin:end], ctrl
            )
        for p, q, h, qn in zip(
            self.plan.participants,
            coordinates,
            self.accepted.histories,
            self.accepted.coordinates,
            strict=True,
        ):
            contribution = p.potential(q, h, qn, self.accepted.time, self.step_size, args)
            if contribution is None:
                raise ValueError(
                    "Potential merit encountered a nonconservative contribution."
                )
            energy = energy + contribution
        if self.plan.friction is not None:
            match self.plan.policy.friction_coupling:
                case "lagged":
                    evidence = self.evaluations(coordinates, args)
                    if evidence.friction is None or self.step_size is None:
                        raise ValueError("Missing friction merit contribution.")
                    scale = self.plan.participants[0].contact_velocity_scale(
                        self.step_size
                    )
                    if scale is None:
                        raise ValueError(
                            "Friction has no conservative incremental potential."
                        )
                    energy = energy + evidence.friction.energy / scale
                case "fully-implicit":
                    raise ValueError(
                        "Fully implicit nonsymmetric friction has no scalar potential."
                    )
                case unreachable:
                    assert_never(unreachable)
        return energy

    def limits(
        self, coordinates: ContactCoordinates, direction: ContactCoordinates, args: Any, /
    ) -> tuple[ContactSafetyEvidence, tuple[ContactParticipantStepLimit, ...], Array]:
        proposed = tree_add_scaled(coordinates, direction, 1.0)
        start = self.plan.contact_scene.positions(self.plan.geometry_states(coordinates))
        end = self.plan.contact_scene.positions(self.plan.geometry_states(proposed))
        trajectory = (
            None
            if self.plan.linear_trajectory
            else _ContactTrajectory(self.plan, coordinates, direction)
        )
        safety = collision_free_step_limit(
            self.plan.ccd,
            self.plan.contact_scene,
            self.epoch,
            start,
            end,
            trajectory_bounds=trajectory,
        )
        for binding in self.plan.nurbs_contacts:
            begin, end_idx = self.plan.contact_scene.vertex_offsets[
                binding.query_geometry_index : binding.query_geometry_index + 2
            ]
            ctrl0 = _nurbs_control_points(self.plan, binding, coordinates)
            ctrl1 = _nurbs_control_points(self.plan, binding, proposed)
            nurbs_toi, nurbs_ok = direct_nurbs_contact_step_limit(
                binding, start[begin:end_idx], end[begin:end_idx], ctrl0, ctrl1
            )
            safety = eqx.tree_at(
                lambda s: (s.step_size, s.minimum_time_of_impact, s.status, s.finite),
                safety,
                (
                    jnp.minimum(safety.step_size, nurbs_toi),
                    jnp.minimum(safety.minimum_time_of_impact, nurbs_toi),
                    jnp.where(nurbs_ok, safety.status, jnp.asarray(1, dtype=jnp.int32)),
                    safety.finite & nurbs_ok,
                ),
            )
        limits = tuple(
            p.step_limit(q, dq, qn, self.accepted.time, self.step_size, args)
            for p, q, dq, qn in zip(
                self.plan.participants,
                coordinates,
                direction,
                self.accepted.coordinates,
                strict=True,
            )
        )
        alpha = jnp.where(safety.successful & safety.conservative, safety.step_size, 0.0)
        for limit in limits:
            valid = (
                limit.successful
                & limit.conservative
                & limit.guarantee.successful
                & jnp.isfinite(limit.maximum_step)
                & (limit.maximum_step >= 0.0)
                & (limit.maximum_step <= 1.0)
            )
            alpha = jnp.minimum(alpha, jnp.where(valid, limit.maximum_step, 0.0))
        if trajectory is not None:
            return (
                safety,
                limits,
                _nonlinear_envelope_limit(self.epoch, trajectory, alpha),
            )
        # Exact exit time from the frozen search envelope for each linear sample.
        offset = start - self.epoch.reference_positions
        movement = end - start
        a = jnp.sum(movement * movement, axis=-1)
        b = jnp.sum(offset * movement, axis=-1)
        c = jnp.sum(offset * offset, axis=-1) - self.epoch.envelope_radius**2
        safe_a = jnp.where(a > 0.0, a, 1.0)
        discriminant = b * b - a * c
        exits = (-b + jnp.sqrt(jnp.maximum(discriminant, 0.0))) / safe_a
        exits = jnp.where(a > 0.0, exits, 1.0)
        envelope_valid = jnp.all(c <= 0.0) & jnp.all(jnp.isfinite(exits))
        envelope_alpha = jnp.where(
            envelope_valid, jnp.minimum(1.0, jnp.min(exits, initial=1.0)), 0.0
        )
        return safety, limits, jnp.minimum(alpha, envelope_alpha)

    def step_limit(
        self, coordinates: ContactCoordinates, direction: ContactCoordinates, args: Any, /
    ) -> Array:
        return self.limits(coordinates, direction, args)[2]

    def problem(self) -> NonlinearSystemProblem:
        identifier = f"{self.plan.plan_id}/{self.epoch.epoch_id}"
        return NonlinearSystemProblem(
            self,
            state_space=self.plan.dof_space,
            residual_space=DualSpace(self.plan.dof_space),
            has_aux=True,
            validity=_contact_validity,
            potential=_ContactPotentialAction(self) if self.potential_merit else None,
            potential_id=f"{identifier}/potential" if self.potential_merit else None,
            step_limit=_ContactStepLimitAction(self),
            step_limit_id=f"{identifier}/safe-step",
            problem_id=identifier,
        )


def _contact_validity(
    coordinates: ContactCoordinates,
    residual: ContactCoordinates,
    evidence: _ContactEvaluation,
    args: Any,
    /,
) -> Array:
    del coordinates, residual, args
    return evidence.successful


@final
class _ContactPotentialAction(StrictModule):
    runtime: _ContactRuntime

    def __call__(self, coordinates: ContactCoordinates, args: Any, /) -> Array:
        return self.runtime.potential(coordinates, args)


@final
class _ContactStepLimitAction(StrictModule):
    runtime: _ContactRuntime

    def __call__(
        self, coordinates: ContactCoordinates, direction: ContactCoordinates, args: Any, /
    ) -> Array:
        return self.runtime.step_limit(coordinates, direction, args)


def _friction_potential_compatible(
    plan: MonolithicContactPlan, step_size: Array | None, /
) -> bool:
    if plan.friction is None:
        return True
    match plan.policy.friction_coupling:
        case "lagged":
            if step_size is None:
                raise ValueError("Lagged friction is incremental-only.")
            scales = tuple(p.contact_velocity_scale(step_size) for p in plan.participants)
            if not (
                plan.linear_trajectory and all(scale is not None for scale in scales)
            ):
                return False
            host = tuple(np.asarray(scale) for scale in scales)
            return all(
                np.isfinite(value).all() and np.array_equal(value, host[0])
                for value in host
            )
        case "fully-implicit":
            if step_size is None:
                raise ValueError("Fully implicit friction is incremental-only.")
            return False
        case unreachable:
            assert_never(unreachable)


def _potential_mode(plan: MonolithicContactPlan, step_size: Array | None, /) -> bool:
    compatible = (
        all(p.has_potential for p in plan.participants)
        and not any(b.friction_coefficient is not None for b in plan.nurbs_contacts)
        and _friction_potential_compatible(plan, step_size)
    )
    match plan.policy.merit:
        case "automatic":
            return compatible
        case "potential":
            if not compatible:
                raise ValueError(
                    "Potential merit requires compatible conservative contributions."
                )
            return True
        case "residual":
            return False
        case unreachable:
            assert_never(unreachable)


@final
class PreparedMonolithicContactStep(StrictModule, NonTrainableState):
    plan: MonolithicContactPlan
    accepted: MonolithicContactState
    step_size: Array
    args: Any
    candidate_epoch: ContactCandidateEpoch
    runtime: _ContactRuntime
    prepared_id: str = eqx.field(static=True)

    def kinematic_linearizations(
        self, coordinates: ContactCoordinates, /
    ) -> tuple[ContactKinematicLinearization, ...]:
        return _kinematic_linearizations(self.plan, coordinates)

    @property
    def problem(self) -> NonlinearSystemProblem:
        return self.runtime.problem()

    def residual_jvp(
        self,
        coordinates: ContactCoordinates,
        direction: ContactCoordinates,
        args: Any = None,
        /,
    ) -> ContactCoordinates:
        arguments = self.args if args is None else args
        return jax.jvp(
            lambda q: self.problem.residual(q, arguments), (coordinates,), (direction,)
        )[1]


@final
class PreparedMonolithicContactEquilibrium(StrictModule, NonTrainableState):
    plan: MonolithicContactPlan
    initial: MonolithicContactState
    args: Any
    candidate_epoch: ContactCandidateEpoch
    runtime: _ContactRuntime
    prepared_id: str = eqx.field(static=True)

    def kinematic_linearizations(
        self, coordinates: ContactCoordinates, /
    ) -> tuple[ContactKinematicLinearization, ...]:
        return _kinematic_linearizations(self.plan, coordinates)

    @property
    def problem(self) -> NonlinearSystemProblem:
        return self.runtime.problem()

    def residual_jvp(
        self,
        coordinates: ContactCoordinates,
        direction: ContactCoordinates,
        args: Any = None,
        /,
    ) -> ContactCoordinates:
        arguments = self.args if args is None else args
        return jax.jvp(
            lambda q: self.problem.residual(q, arguments), (coordinates,), (direction,)
        )[1]


def _prepare_runtime(
    plan: MonolithicContactPlan,
    accepted: MonolithicContactState,
    step_size: Array | None,
    args: Any,
    /,
) -> tuple[_ContactRuntime, str]:
    if accepted.plan_id != plan.plan_id:
        raise ValueError("Accepted state belongs to another monolithic plan.")
    plan.dof_space.validate(accepted.coordinates)
    potential = _potential_mode(plan, step_size)
    if potential:
        for participant, q, history in zip(
            plan.participants, accepted.coordinates, accepted.histories, strict=True
        ):
            evidence = participant.evaluate(q, history, q, accepted.time, step_size, args)
            consistent = (
                np.asarray(evidence.potential_consistency_checked)
                & np.isfinite(np.asarray(evidence.potential_consistency_defect))
                & (
                    np.asarray(evidence.potential_consistency_defect)
                    <= plan.policy.lag_tolerance
                )
            )
            if not consistent:
                if plan.policy.merit == "potential":
                    raise ValueError(
                        "Potential merit requires verified residual-energy consistency."
                    )
                potential = False
                break
    positions = plan.contact_scene.positions(plan.geometry_states(accepted.coordinates))
    epoch = plan.search.build(plan.contact_scene, positions)
    frame = None
    if plan.friction is not None:
        frame = plan.friction.build_state(
            positions, epoch, state_version=accepted.state_version
        )
    runtime = _ContactRuntime(plan, accepted, epoch, step_size, frame, potential)
    return runtime, canonical_fingerprint(
        {
            "kind": "prepared-monolithic-contact",
            "plan": plan.plan_id,
            "epoch": epoch.epoch_id,
            "mode": "equilibrium" if step_size is None else "incremental",
        }
    )


@checked
def prepare_monolithic_contact_step(
    plan: MonolithicContactPlan,
    accepted: MonolithicContactState,
    step_size: ArrayLike,
    /,
    *,
    args: Any = None,
) -> PreparedMonolithicContactStep:
    dt = jnp.asarray(step_size, dtype=accepted.time.dtype)
    if dt.shape != () or not np.isfinite(np.asarray(dt)).all() or np.asarray(dt) <= 0:
        raise ValueError("step_size must be one finite positive scalar.")
    runtime, identifier = _prepare_runtime(plan, accepted, dt, args)
    return PreparedMonolithicContactStep(
        plan, accepted, dt, args, runtime.epoch, runtime, identifier
    )


@checked
def prepare_monolithic_contact_equilibrium(
    plan: MonolithicContactPlan, initial: MonolithicContactState, /, *, args: Any = None
) -> PreparedMonolithicContactEquilibrium:
    runtime, identifier = _prepare_runtime(plan, initial, None, args)
    return PreparedMonolithicContactEquilibrium(
        plan, initial, args, runtime.epoch, runtime, identifier
    )


@final
class ContactSolveDiagnostics(StrictModule):
    converged: Array
    iterations: Array
    residual_evaluations: Array
    jvp_actions: Array
    linear_iterations: Array
    line_search_evaluations: Array
    initial_residual_norm: Array
    final_residual_norm: Array
    accepted_step_size: Array
    lag_iterations: Array
    lag_residual: Array
    candidate_count: Array
    overflow_count: Array
    minimum_gap: Array
    minimum_feature_margin: Array
    potential_merit_used: Array
    status_reason: Array
    physical_step_norm: Array


@final
class MonolithicContactResult(StrictModule):
    """Atomic candidate and device-selected state with a host commit boundary.

    ``accepted_state`` selects every numerical field but retains staged FEM
    material trials and their previous static revisions, as standalone FEM
    dynamics does. Use ``commit()`` before preparing the next material-bearing
    step; candidates and participant evidence remain uncommitted.
    """

    previous: MonolithicContactState
    candidate: MonolithicContactState
    accepted_state: MonolithicContactState
    accepted: Array
    rollback_applied: Array
    diagnostics: ContactSolveDiagnostics
    participant_evidence: tuple[ContactParticipantEvaluation, ...]
    contact: ContactPotentialEvaluation
    friction: ContactFrictionEvaluation | None
    safety: ContactSafetyEvidence
    participant_step_limits: tuple[ContactParticipantStepLimit, ...]
    rejection_reasons: Array
    candidate_epoch: ContactCandidateEpoch
    step_size: Array | None
    arguments: Any
    nonlinear: NonlinearResult
    plan_id: str = eqx.field(static=True)

    def commit(self, /) -> MonolithicContactState:
        """Commit accepted FEM material trials and their static host revisions."""
        if not any(
            isinstance(history, FiniteElementDynamicsState)
            and history.materials is not None
            for history in self.candidate.histories
        ):
            return self.accepted_state
        # Static material revisions cannot share a device conditional's PyTree
        # with the previous revision. Numerical solving remains transformable.
        if not bool(self.accepted):
            return self.previous
        histories: list[PyTree[Array]] = []
        for history in self.candidate.histories:
            if (
                isinstance(history, FiniteElementDynamicsState)
                and history.materials is not None
            ):
                history = eqx.tree_at(
                    lambda value: value.materials, history, history.materials.commit()
                )
            histories.append(history)
        return eqx.tree_at(
            lambda value: value.histories, self.candidate, tuple(histories)
        )

    def rollback(self, /) -> MonolithicContactState:
        return self.previous


def _rejection_bit(condition: Array, reason: ContactRejectionReason, /) -> Array:
    return jnp.where(
        condition,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(int(reason), dtype=jnp.int32),
    )


def _accumulate_work(
    previous: NonlinearDiagnostics, current: NonlinearDiagnostics, /
) -> NonlinearDiagnostics:
    return eqx.tree_at(
        lambda d: (
            d.iterations,
            d.residual_evaluations,
            d.jvp_evaluations,
            d.jacobian_preparations,
            d.linear_iterations,
            d.accepted_steps,
            d.rejected_steps,
        ),
        previous,
        (
            previous.iterations + current.iterations,
            previous.residual_evaluations + current.residual_evaluations,
            previous.jvp_evaluations + current.jvp_evaluations,
            previous.jacobian_preparations + current.jacobian_preparations,
            previous.linear_iterations + current.linear_iterations,
            previous.accepted_steps + current.accepted_steps,
            previous.rejected_steps + current.rejected_steps,
        ),
    )


def _resolve_newton_method(policy: ContactSolvePolicy, /) -> NewtonKrylov:
    match policy.forcing_strategy:
        case "fixed":
            fixed_eta = float(
                min(max(policy.method.linear_policy.tolerance.relative, 1.0e-12), 0.99)
            )
            forcing = NewtonForcingPolicy(
                "constant",
                initial=fixed_eta,
                minimum=min(fixed_eta, policy.forcing_eta_min),
                maximum=max(fixed_eta, policy.forcing_eta_max),
                gamma=policy.forcing_gamma,
                exponent=2.0,
            )
        case "eisenstat-walker":
            forcing = NewtonForcingPolicy(
                "eisenstat-walker",
                initial=policy.forcing_eta_max,
                minimum=policy.forcing_eta_min,
                maximum=policy.forcing_eta_max,
                gamma=policy.forcing_gamma,
                exponent=2.0,
            )
        case unreachable:
            assert_never(unreachable)
    return eqx.tree_at(lambda m: m.forcing_policy, policy.method, forcing)


def _linear_status_usable(status: Array, /) -> Array:
    code = jnp.asarray(status, dtype=jnp.int32)
    return (
        (code == int(LinearSolveStatus.SUCCESS))
        | (code == int(LinearSolveStatus.MAXIMUM_STEPS_REACHED))
        | (code == int(LinearSolveStatus.STAGNATION))
        | (code == int(LinearSolveStatus.CONDITION_LIMIT_REACHED))
    )


@final
class _ParticlePhysicalCarry(StrictModule):
    q: ContactCoordinates
    res: ContactCoordinates
    res_norm: Array
    prev_pos: Array
    eta: Array
    last_phys: Array
    iters: Array
    res_evals: Array
    jvp_evals: Array
    lin_iters: Array
    accepted_count: Array
    converged: Array
    failed: Array


@final
class _LineSearchCarry(StrictModule):
    alpha: Array
    q: ContactCoordinates
    res: ContactCoordinates
    norm: Array
    pos: Array
    accepted: Array
    evals: Array


def _particle_physical_line_search(
    runtime: _ContactRuntime,
    dual_space: DualSpace,
    q: ContactCoordinates,
    res: ContactCoordinates,
    res_norm: Array,
    prev_pos: Array,
    dq: ContactCoordinates,
    alpha_cap: Array,
    base_merit: Array,
    args: Any,
    /,
) -> _LineSearchCarry:
    """Backtracking Armijo merit line search (strict merit decrease; no alpha-shrink override)."""
    plan = runtime.plan
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def ls_body(_: int, ls_carry: _LineSearchCarry) -> _LineSearchCarry:
        def attempt(_: None) -> _LineSearchCarry:
            cand_q = tree_add_scaled(q, dq, ls_carry.alpha)
            cand_res, cand_ev = runtime.residual(cand_q, args)
            cand_norm = jnp.sqrt(jnp.real(dual_space.inner(cand_res, cand_res)))
            cand_pos = plan.contact_scene.positions(plan.geometry_states(cand_q))
            cand_merit = (
                runtime.potential(cand_q, args)
                if runtime.potential_merit
                else 0.5 * cand_norm**2
            )
            finite = (
                tree_allfinite(cand_q)
                & tree_allfinite(cand_res)
                & jnp.isfinite(cand_merit)
            )
            decrease = cand_merit <= base_merit + 1.0e-12 * jnp.maximum(
                1.0, jnp.abs(base_merit)
            )
            ok = finite & cand_ev.successful & decrease
            return _LineSearchCarry(
                alpha=jnp.where(ok, ls_carry.alpha, 0.5 * ls_carry.alpha),
                q=tree_where(ok, cand_q, ls_carry.q),
                res=tree_where(ok, cand_res, ls_carry.res),
                norm=jnp.where(ok, cand_norm, ls_carry.norm),
                pos=jnp.where(ok, cand_pos, ls_carry.pos),
                accepted=ok,
                evals=ls_carry.evals + one_i32,
            )

        return jax.lax.cond(
            (~ls_carry.accepted) & (ls_carry.alpha > 1.0e-12),
            attempt,
            lambda _: ls_carry,
            operand=None,
        )

    return jax.lax.fori_loop(
        0,
        16,
        ls_body,
        _LineSearchCarry(
            alpha=alpha_cap,
            q=q,
            res=res,
            norm=res_norm,
            pos=prev_pos,
            accepted=jnp.asarray(False, dtype=jnp.bool_),
            evals=zero_i32,
        ),
    )


def _finalize_particle_physical_result(
    runtime: _ContactRuntime,
    final: _ParticlePhysicalCarry,
    initial_norm: Array,
    args: Any,
    /,
) -> tuple[ContactCoordinates, NonlinearResult, Array]:
    status = jnp.where(
        final.converged,
        jnp.asarray(int(NonlinearStatus.SUCCESS), dtype=jnp.int32),
        jnp.where(
            final.failed,
            jnp.asarray(int(NonlinearStatus.LINE_SEARCH_FAILED), dtype=jnp.int32),
            jnp.asarray(int(NonlinearStatus.MAXIMUM_STEPS_REACHED), dtype=jnp.int32),
        ),
    )
    _, aux_final = runtime.residual(final.q, args)
    diag = NonlinearDiagnostics(
        initial_residual_norm=initial_norm,
        final_residual_norm=final.res_norm,
        final_step_norm=final.last_phys,
        iterations=final.iters,
        residual_evaluations=final.res_evals,
        jvp_evaluations=final.jvp_evals,
        jacobian_preparations=final.iters,
        linear_solves=final.iters,
        linear_iterations=final.lin_iters,
        accepted_steps=final.accepted_count,
        final_forcing=final.eta,
    )
    prov = NonlinearProvenance(
        problem_id=f"{runtime.plan.plan_id}/{runtime.epoch.epoch_id}",
        method_id="newton-krylov-particle-physical",
        derivative_id="jvp",
        globalization_id="potential-armijo"
        if runtime.potential_merit
        else "residual-armijo",
    )
    return (
        final.q,
        NonlinearResult(
            state=final.q,
            residual=final.res,
            auxiliary=aux_final,
            status=status,
            diagnostics=diag,
            provenance=prov,
        ),
        final.last_phys,
    )


def _solve_particle_physical_newton(
    runtime: _ContactRuntime,
    method: NewtonKrylov,
    initial_q: ContactCoordinates,
    args: Any,
    /,
) -> tuple[ContactCoordinates, NonlinearResult, Array]:
    """Inexact Newton-GMRES with particle-referenced physical step convergence."""
    plan = runtime.plan
    policy = plan.policy
    term = policy.termination
    dof_space = plan.dof_space
    dual_space = DualSpace(dof_space)
    dtype = runtime.accepted.time.dtype
    initial_res, initial_ev = runtime.residual(initial_q, args)
    initial_norm = jnp.sqrt(jnp.real(dual_space.inner(initial_res, initial_res)))
    res_thresh = term.residual_threshold(initial_norm)
    phys_thresh = jnp.asarray(policy.physical_step_tolerance, dtype=dtype)
    initial_pos = plan.contact_scene.positions(plan.geometry_states(initial_q))
    match policy.forcing_strategy:
        case "fixed":
            init_eta = jnp.asarray(
                min(max(method.linear_policy.tolerance.relative, 1.0e-12), 0.99),
                dtype=dtype,
            )
        case "eisenstat-walker":
            init_eta = jnp.asarray(policy.forcing_eta_max, dtype=dtype)
        case unreachable:
            assert_never(unreachable)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    already_converged = initial_ev.successful & (initial_norm <= res_thresh)
    max_lin = (
        method.linear_policy.tolerance.max_steps
        if term.maximum_linear_iterations is None
        else min(
            method.linear_policy.tolerance.max_steps or term.maximum_linear_iterations,
            term.maximum_linear_iterations,
        )
    )
    max_lin_steps = max(1, 64 if max_lin is None else max_lin)

    init_carry = _ParticlePhysicalCarry(
        q=initial_q,
        res=initial_res,
        res_norm=initial_norm,
        prev_pos=initial_pos,
        eta=init_eta,
        last_phys=jnp.asarray(jnp.inf, dtype=dtype),
        iters=zero_i32,
        res_evals=one_i32,
        jvp_evals=zero_i32,
        lin_iters=zero_i32,
        accepted_count=zero_i32,
        converged=already_converged,
        failed=~initial_ev.successful,
    )

    def cond(carry: _ParticlePhysicalCarry) -> Array:
        return (~carry.converged) & (~carry.failed) & (carry.iters < term.maximum_steps)

    def body(carry: _ParticlePhysicalCarry) -> _ParticlePhysicalCarry:
        q = carry.q
        neg_res = jax.tree.map(jnp.negative, carry.res)
        jvp_op = FunctionLinearOperator(
            lambda dq: jax.jvp(lambda x: runtime.residual(x, args)[0], (q,), (dq,))[1],
            source=dof_space,
            target=dof_space,
            operator_id=f"{plan.plan_id}:phys-newton-jvp",
        )
        abs_tol = jnp.minimum(
            jnp.asarray(method.linear_policy.tolerance.absolute, dtype=dtype),
            0.5 * (1.0 - carry.eta) * carry.res_norm,
        )
        control = LinearSolveControl(
            relative_tolerance=carry.eta,
            absolute_tolerance=abs_tol,
            maximum_steps=jnp.asarray(max_lin_steps, dtype=jnp.int32),
        )
        lin_res = solve_linear(
            LinearSystem(jvp_op),
            neg_res,
            policy=method.linear_policy,
            control=control,
        )
        dq = dof_space.validate(lin_res.value)
        lin_ok = _linear_status_usable(lin_res.status) & tree_allfinite(dq)
        lin_steps = jnp.sum(lin_res.diagnostics.iterations, dtype=jnp.int32)
        # Measure particle-physical convergence from the UNSCALED full Newton step
        # (alpha = 1) so line-search backtracking can never fabricate convergence.
        full_trial_q = tree_add_scaled(q, dq, jnp.ones((), dtype=dtype))
        full_trial_pos = plan.contact_scene.positions(plan.geometry_states(full_trial_q))
        full_newton_phys = jnp.where(
            lin_ok,
            particle_physical_step_norm(
                carry.prev_pos,
                full_trial_pos,
                runtime.step_size,
                reference_velocity=policy.reference_velocity,
            ),
            jnp.asarray(jnp.inf, dtype=dtype),
        )
        alpha_cap = jnp.where(
            lin_ok, runtime.step_limit(q, dq, args), jnp.zeros((), dtype=dtype)
        )
        base_merit = (
            runtime.potential(q, args)
            if runtime.potential_merit
            else 0.5 * carry.res_norm**2
        )
        ls_out = _particle_physical_line_search(
            runtime,
            dual_space,
            q,
            carry.res,
            carry.res_norm,
            carry.prev_pos,
            dq,
            alpha_cap,
            base_merit,
            args,
        )
        match policy.forcing_strategy:
            case "fixed":
                next_eta = carry.eta
            case "eisenstat-walker":
                next_eta = eisenstat_walker_forcing_term(
                    carry.eta,
                    carry.res_norm,
                    ls_out.norm,
                    gamma=policy.forcing_gamma,
                    eta_min=policy.forcing_eta_min,
                    eta_max=policy.forcing_eta_max,
                )
            case unreachable:
                assert_never(unreachable)
        next_phys = jnp.where(ls_out.accepted, full_newton_phys, carry.last_phys)
        step_converged = ls_out.accepted & (
            (ls_out.norm <= res_thresh) | (full_newton_phys <= phys_thresh)
        )
        step_failed = (~lin_ok) | (~ls_out.accepted)
        return _ParticlePhysicalCarry(
            q=ls_out.q,
            res=ls_out.res,
            res_norm=ls_out.norm,
            prev_pos=ls_out.pos,
            eta=next_eta,
            last_phys=next_phys,
            iters=carry.iters + one_i32,
            res_evals=carry.res_evals + ls_out.evals,
            jvp_evals=carry.jvp_evals + lin_steps,
            lin_iters=carry.lin_iters + lin_steps,
            accepted_count=carry.accepted_count + ls_out.accepted.astype(jnp.int32),
            converged=step_converged,
            failed=step_failed,
        )

    final = jax.lax.while_loop(cond, body, init_carry)
    return _finalize_particle_physical_result(runtime, final, initial_norm, args)


def _stop_inexact_tree(tree: PyTree[Any], /) -> PyTree[Any]:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _solve_monolithic_inner(
    runtime: _ContactRuntime,
    method: NewtonKrylov,
    initial_q: ContactCoordinates,
    args: Any,
    /,
    *,
    implicit_diff: bool,
) -> tuple[ContactCoordinates, NonlinearResult, Array]:
    plan = runtime.plan
    policy = plan.policy
    match policy.convergence_norm:
        case "step-inf":
            if implicit_diff:
                result = implicit_root_result(
                    runtime.problem(),
                    initial_q,
                    method=method,
                    termination=policy.termination,
                    args=args,
                )
            else:
                result = method.solve(
                    runtime.problem(),
                    initial_q,
                    termination=policy.termination,
                    args=args,
                )
            q_out = plan.dof_space.validate(result.state)
            pos_prev = plan.contact_scene.positions(plan.geometry_states(initial_q))
            pos_out = plan.contact_scene.positions(plan.geometry_states(q_out))
            phys_norm = particle_physical_step_norm(
                pos_prev,
                pos_out,
                runtime.step_size,
                reference_velocity=policy.reference_velocity,
            )
            return q_out, result, phys_norm
        case "particle-physical":
            if implicit_diff:
                _, primal_result, phys_norm = _solve_particle_physical_newton(
                    _stop_inexact_tree(runtime),
                    method,
                    _stop_inexact_tree(initial_q),
                    _stop_inexact_tree(args),
                )
                result = _implicit_root_result(
                    runtime.problem(),
                    initial_q,
                    method,
                    policy.termination,
                    args,
                    None,
                    None,
                    primal_result,
                )
                q_out = plan.dof_space.validate(result.state)
                return q_out, result, phys_norm
            return _solve_particle_physical_newton(runtime, method, initial_q, args)
        case unreachable:
            assert_never(unreachable)


def _validate_step_mechanics(
    runtime: _ContactRuntime,
    evidence: _ContactEvaluation,
    limits: tuple[ContactParticipantStepLimit, ...],
    /,
) -> tuple[Array, Array]:
    mechanics_valid = jnp.asarray(True, dtype=jnp.bool_)
    potential_valid = jnp.asarray(True, dtype=jnp.bool_)
    for participant, limit in zip(evidence.participants, limits, strict=True):
        mechanics_valid = (
            mechanics_valid
            & participant.successful
            & participant.admissible
            & participant.tangent_successful
            & limit.successful
            & limit.conservative
            & limit.guarantee.successful
            & (limit.maximum_step == 1.0)
        )
        if runtime.potential_merit:
            potential_valid = (
                potential_valid
                & participant.potential_consistency_checked
                & jnp.isfinite(participant.potential_consistency_defect)
                & (
                    jnp.abs(participant.potential_consistency_defect)
                    <= runtime.plan.policy.lag_tolerance
                )
            )
    return mechanics_valid, potential_valid


def _run_friction_outer_update(
    runtime: _ContactRuntime,
    method: NewtonKrylov,
    q: ContactCoordinates,
    frame: ContactFrictionState | None,
    root_result: NonlinearResult,
    sums: NonlinearDiagnostics,
    phys_step_norm: Array,
    args: Any,
    /,
) -> tuple[
    ContactCoordinates,
    ContactFrictionState | None,
    NonlinearResult,
    NonlinearDiagnostics,
    Array,
    Array,
    Array,
    Array,
]:
    plan = runtime.plan
    policy = plan.policy
    previous = runtime.accepted
    zero = jnp.asarray(0, dtype=previous.time.dtype)
    lag_count = jnp.asarray(1, dtype=jnp.int32)
    if plan.friction is None:
        return (
            q,
            frame,
            root_result,
            sums,
            lag_count,
            zero,
            jnp.asarray(True, dtype=jnp.bool_),
            phys_step_norm,
        )
    friction = plan.friction
    match policy.friction_coupling:
        case "fully-implicit":
            q_cert_pos = plan.contact_scene.positions(
                plan.geometry_states(jax.lax.stop_gradient(q))
            )
            snapshot = friction.build_state(
                q_cert_pos, runtime.epoch, state_version=previous.state_version + 1
            )
            return (
                q,
                snapshot,
                root_result,
                sums,
                lag_count,
                zero,
                jnp.asarray(True, dtype=jnp.bool_),
                phys_step_norm,
            )
        case "lagged":
            if frame is None:
                raise ValueError("Missing frozen friction frame.")
            refreshed = friction.build_state(
                plan.contact_scene.positions(plan.geometry_states(q)),
                runtime.epoch,
                state_version=previous.state_version + 1,
            )
            lag_residual = friction.lag_residual(frame, refreshed)

            def condition(
                carry: tuple[
                    ContactCoordinates,
                    ContactFrictionState,
                    NonlinearResult,
                    NonlinearDiagnostics,
                    Array,
                    Array,
                    Array,
                ],
            ) -> Array:
                _, _, result, _, count, defect, _ = carry
                return (
                    result.successful
                    & (count < policy.maximum_lag_iterations)
                    & (defect > policy.lag_tolerance)
                )

            def body(
                carry: tuple[
                    ContactCoordinates,
                    ContactFrictionState,
                    NonlinearResult,
                    NonlinearDiagnostics,
                    Array,
                    Array,
                    Array,
                ],
            ) -> tuple[
                ContactCoordinates,
                ContactFrictionState,
                NonlinearResult,
                NonlinearDiagnostics,
                Array,
                Array,
                Array,
            ]:
                coordinates, current_frame, _, work, count, _, _ = carry
                current_runtime = eqx.tree_at(
                    lambda r: r.friction_state, runtime, current_frame
                )
                candidate_q, result, step_phys = _solve_monolithic_inner(
                    current_runtime, method, coordinates, args, implicit_diff=False
                )
                candidate_frame = friction.build_state(
                    plan.contact_scene.positions(plan.geometry_states(candidate_q)),
                    runtime.epoch,
                    state_version=previous.state_version + 1,
                )
                defect = friction.lag_residual(current_frame, candidate_frame)
                updated_work = _accumulate_work(work, result.diagnostics)
                return (
                    candidate_q,
                    candidate_frame,
                    result,
                    updated_work,
                    count + 1,
                    defect,
                    step_phys,
                )

            (
                q_out,
                frame_out,
                res_out,
                sums_out,
                count_out,
                defect_out,
                phys_out,
            ) = jax.lax.while_loop(
                condition,
                body,
                (
                    q,
                    refreshed,
                    root_result,
                    sums,
                    lag_count,
                    lag_residual,
                    phys_step_norm,
                ),
            )
            return (
                q_out,
                frame_out,
                res_out,
                sums_out,
                count_out,
                defect_out,
                defect_out <= policy.lag_tolerance,
                phys_out,
            )
        case unreachable:
            assert_never(unreachable)


def _solve(runtime: _ContactRuntime, args: Any, /) -> MonolithicContactResult:
    plan = runtime.plan
    policy = plan.policy
    previous = runtime.accepted
    zero = jnp.asarray(0, dtype=previous.time.dtype)
    method = _resolve_newton_method(policy)
    has_nurbs_friction = bool(plan.nurbs_contacts) and (
        any(b.friction_coefficient is not None for b in plan.nurbs_contacts)
        or _dynamic_friction_coefficient(args) is not None
    )
    use_implicit_root = (
        plan.friction is not None and policy.friction_coupling == "fully-implicit"
    ) or has_nurbs_friction
    q, root_result, phys_step_norm = _solve_monolithic_inner(
        runtime, method, previous.coordinates, args, implicit_diff=use_implicit_root
    )
    (
        q,
        frame,
        root_result,
        sums,
        lag_count,
        lag_residual,
        converged_lag,
        phys_step_norm,
    ) = _run_friction_outer_update(
        runtime,
        method,
        q,
        runtime.friction_state,
        root_result,
        root_result.diagnostics,
        phys_step_norm,
        args,
    )
    final_runtime = eqx.tree_at(
        lambda r: r.friction_state, runtime, frame, is_leaf=lambda item: item is None
    )
    residual, evidence = final_runtime.residual(q, args)
    final_norm = jnp.sqrt(jnp.real(DualSpace(plan.dof_space).inner(residual, residual)))
    res_converged = final_norm <= policy.termination.residual_threshold(
        sums.initial_residual_norm
    )
    match policy.convergence_norm:
        case "step-inf":
            physical_converged = res_converged
        case "particle-physical":
            physical_converged = res_converged | (
                phys_step_norm
                <= jnp.asarray(policy.physical_step_tolerance, dtype=final_norm.dtype)
            )
        case unreachable:
            assert_never(unreachable)
    q_cert = jax.lax.stop_gradient(q)
    prev_cert = jax.lax.stop_gradient(previous.coordinates)
    direction_cert = jax.tree.map(lambda value, old: value - old, q_cert, prev_cert)
    safety, limits, alpha = runtime.limits(
        prev_cert, direction_cert, jax.lax.stop_gradient(args)
    )
    mechanics_valid, potential_valid = _validate_step_mechanics(runtime, evidence, limits)
    trajectory = _ContactTrajectory(plan, prev_cert, direction_cert)
    lower, upper, bounds_valid = trajectory(jnp.zeros_like(alpha), jnp.ones_like(alpha))
    envelope_valid = bounds_valid & runtime.epoch.covers(lower, upper)
    rejection = _rejection_bit(runtime.epoch.successful, ContactRejectionReason.SEARCH)
    rejection = rejection | _rejection_bit(
        root_result.successful & physical_converged, ContactRejectionReason.NONLINEAR
    )
    rejection = rejection | _rejection_bit(
        mechanics_valid, ContactRejectionReason.PARTICIPANT
    )
    rejection = rejection | _rejection_bit(
        evidence.contact.successful, ContactRejectionReason.CONTACT
    )
    rejection = rejection | _rejection_bit(
        safety.successful & safety.conservative & (safety.step_size >= 1.0),
        ContactRejectionReason.CCD,
    )
    rejection = rejection | _rejection_bit(
        envelope_valid, ContactRejectionReason.ENVELOPE
    )
    rejection = rejection | _rejection_bit(
        potential_valid, ContactRejectionReason.POTENTIAL
    )
    friction_valid = converged_lag & (
        jnp.asarray(True, dtype=jnp.bool_)
        if evidence.friction is None
        else evidence.friction.successful
    )
    rejection = rejection | _rejection_bit(
        friction_valid, ContactRejectionReason.FRICTION
    )
    rejection = rejection | _rejection_bit(
        tree_allfinite(q) & tree_allfinite(residual), ContactRejectionReason.NONFINITE
    )
    accepted = rejection == 0
    advance = zero if runtime.step_size is None else runtime.step_size
    candidate = MonolithicContactState(
        q,
        tuple(value.trial_history for value in evidence.participants),
        previous.time + advance,
        previous.step + jnp.asarray(runtime.step_size is not None, dtype=jnp.int32),
        previous.state_version + 1,
        frame,
        plan.plan_id,
        previous.state_id,
    )
    selected = tree_where(accepted, candidate, previous)
    overflow = sum(
        (batch.overflow.astype(jnp.int32) for batch in runtime.epoch.active_batches),
        jnp.asarray(0, dtype=jnp.int32),
    )
    diagnostics = ContactSolveDiagnostics(
        accepted,
        sums.iterations,
        sums.residual_evaluations,
        sums.jvp_evaluations,
        sums.linear_iterations,
        sums.residual_evaluations - sums.jacobian_preparations,
        sums.initial_residual_norm,
        final_norm,
        alpha,
        lag_count,
        lag_residual,
        runtime.epoch.candidate_count,
        overflow,
        evidence.contact.minimum_gap,
        evidence.contact.minimum_feature_margin,
        jnp.asarray(runtime.potential_merit, dtype=jnp.bool_),
        root_result.status,
        phys_step_norm,
    )
    return MonolithicContactResult(
        previous,
        candidate,
        selected,
        accepted,
        ~accepted,
        diagnostics,
        evidence.participants,
        evidence.contact,
        evidence.friction,
        safety,
        limits,
        rejection,
        runtime.epoch,
        runtime.step_size,
        args,
        root_result,
        plan.plan_id,
    )


@eqx.filter_jit
@checked
def solve_monolithic_contact_step(
    prepared: PreparedMonolithicContactStep, /
) -> MonolithicContactResult:
    """Solve one step; call ``result.commit()`` to promote FEM material revisions."""
    return _solve(prepared.runtime, prepared.args)


@eqx.filter_jit
@checked
def solve_monolithic_contact_equilibrium(
    prepared: PreparedMonolithicContactEquilibrium, /
) -> MonolithicContactResult:
    """Solve equilibrium; call ``result.commit()`` to promote FEM material revisions."""
    return _solve(prepared.runtime, prepared.args)


__all__ = [
    "ContactConvergenceNorm",
    "ContactForcingStrategy",
    "ContactRejectionReason",
    "ContactSolveDiagnostics",
    "ContactSolvePolicy",
    "MonolithicContactPlan",
    "MonolithicContactResult",
    "MonolithicContactState",
    "PreparedMonolithicContactEquilibrium",
    "PreparedMonolithicContactStep",
    "PressureControlledABDPlatenParticipant",
    "PressureControlledABDPlatenPlan",
    "eisenstat_walker_forcing_term",
    "grid_dof_inf_step_norm",
    "initialize_monolithic_contact_state",
    "particle_physical_step_norm",
    "platen_normal_stress",
    "prepare_monolithic_contact_equilibrium",
    "prepare_monolithic_contact_step",
    "prepare_pressure_controlled_abd_platen",
    "solve_monolithic_contact_equilibrium",
    "solve_monolithic_contact_step",
]
