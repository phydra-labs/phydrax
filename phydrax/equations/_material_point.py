#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._differentiation import ComponentAuthority
from .._fingerprint import canonical_fingerprint
from .._model import AbstractComponentSlot
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import (
    DiscretizationBundle,
    DiscretizationKey,
    DiscretizationRecord,
    DiscretizationRole,
)
from ..discretization.mpm import (
    AbstractMPMNodalStoragePlan,
    ExplicitMPMMethodPlan,
    LysmerKuhlemeyerDashpot,
    MPMClaimTuple,
    MPMIntendedUse,
    MPMNodalFieldPlan,
    MPMParticleDomainPlan,
    MPMResourcePolicy,
    MPMRuntimeState,
    MPMSupportDecision,
    PreparedMPMBoundaryLoad,
    PreparedMPMDynamics,
    PrescribedGridVelocityPlan,
    RigidMPMContactPlan,
    SparseBoxBoundaryPlan,
)
from ..discretization.particle import ParticleDiscretization
from ..discretization.splatting import PreparedParticleGridSplat
from ..typing import checked


if TYPE_CHECKING:
    from ..applications.solid_mechanics._loads import MechanicalLoadState


MPMKinematics: TypeAlias = Literal[
    "one_dimensional",
    "plane_strain",
    "plane_stress",
    "three_dimensional",
]


class MPMConstitutiveCapabilities(StrictModule, NonTrainableState):
    stateful: bool = eqx.field(static=True)
    has_free_energy: bool = eqx.field(static=True)
    has_algorithmic_tangent: bool = eqx.field(static=True)
    has_dissipation: bool = eqx.field(static=True)
    has_tension_compression_split: bool = eqx.field(static=True)
    supports_implicit: bool = eqx.field(static=True)
    capability_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        stateful: bool,
        has_free_energy: bool,
        has_algorithmic_tangent: bool,
        has_dissipation: bool,
        has_tension_compression_split: bool = False,
        supports_implicit: bool,
    ) -> None:
        values = {
            "stateful": bool(stateful),
            "has_free_energy": bool(has_free_energy),
            "has_algorithmic_tangent": bool(has_algorithmic_tangent),
            "has_dissipation": bool(has_dissipation),
            "has_tension_compression_split": bool(has_tension_compression_split),
            "supports_implicit": bool(supports_implicit),
        }
        self.stateful = values["stateful"]
        self.has_free_energy = values["has_free_energy"]
        self.has_algorithmic_tangent = values["has_algorithmic_tangent"]
        self.has_dissipation = values["has_dissipation"]
        self.has_tension_compression_split = values["has_tension_compression_split"]
        self.supports_implicit = values["supports_implicit"]
        self.capability_id = canonical_fingerprint(
            {"kind": "mpm-constitutive-capabilities", **values}
        )


class MPMConstitutiveResponse(StrictModule):
    """One particle-local first-Piola response and candidate material history."""

    first_piola: Array
    trial_state: Array
    reference_energy_density: Array
    maximum_wave_speed: Array
    dissipation_increment: Array
    branch_code: Array
    suggested_step: Array
    successful: Array
    admissible: Array
    diagnostics: Mapping[str, Array]

    def __init__(
        self,
        first_piola: ArrayLike,
        trial_state: ArrayLike,
        reference_energy_density: ArrayLike,
        maximum_wave_speed: ArrayLike,
        /,
        *,
        dissipation_increment: ArrayLike = 0.0,
        branch_code: ArrayLike = 0,
        suggested_step: ArrayLike = jnp.inf,
        successful: ArrayLike,
        admissible: ArrayLike,
        diagnostics: Mapping[str, ArrayLike] | None = None,
    ) -> None:
        stress = jnp.asarray(first_piola)
        history = jnp.asarray(trial_state)
        energy = jnp.asarray(reference_energy_density)
        speed = jnp.asarray(maximum_wave_speed)
        successful_ = jnp.asarray(successful, dtype=jnp.bool_)
        admissible_ = jnp.asarray(admissible, dtype=jnp.bool_)
        if stress.ndim < 2 or stress.shape[-1] != stress.shape[-2]:
            raise ValueError("First-Piola stress must end in one square tensor.")
        batch_shape = stress.shape[:-2]
        energy = jnp.broadcast_to(energy, batch_shape)
        speed = jnp.broadcast_to(speed, batch_shape)
        dissipation = jnp.broadcast_to(
            jnp.asarray(dissipation_increment, dtype=energy.dtype), batch_shape
        )
        branch = jnp.broadcast_to(jnp.asarray(branch_code, dtype=jnp.int32), batch_shape)
        suggested = jnp.broadcast_to(
            jnp.asarray(suggested_step, dtype=energy.dtype), batch_shape
        )
        successful_ = jnp.broadcast_to(successful_, batch_shape)
        admissible_ = jnp.broadcast_to(admissible_, batch_shape)
        self.first_piola = stress
        self.trial_state = history
        self.reference_energy_density = energy
        self.maximum_wave_speed = speed
        self.dissipation_increment = dissipation
        self.branch_code = branch
        self.suggested_step = suggested
        self.successful = successful_
        self.admissible = admissible_
        self.diagnostics = (
            {}
            if diagnostics is None
            else {str(name): jnp.asarray(value) for name, value in diagnostics.items()}
        )


class MPMLinearizedConstitutiveResponse(StrictModule):
    response: MPMConstitutiveResponse
    algorithmic_tangent: Array
    tangent_successful: Array


class AbstractMPMConstitutivePlan(AbstractComponentSlot):
    """Fixed-shape material update required by explicit material-point dynamics.

    The slot confers `MODEL` authority and is neutral: built-in analytic plans
    are `NonTrainableState` leaves, wrapper plans hold their base plan as a
    child, and a learned plan holds its model as a trainable child.
    """

    component_authority: ClassVar[ComponentAuthority] = ComponentAuthority.MODEL
    slot_semantic_id: ClassVar[str] = "phydrax.equations.mpm-constitutive-plan"

    dimension: eqx.AbstractVar[int]
    kinematics: eqx.AbstractVar[MPMKinematics]
    state_shape: eqx.AbstractVar[tuple[int, ...]]
    capabilities: eqx.AbstractVar[MPMConstitutiveCapabilities]
    plan_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def initialize_state(self, batch_shape: tuple[int, ...], dtype: Any, /) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def evaluate(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMConstitutiveResponse:
        raise NotImplementedError


class AbstractImplicitMPMConstitutivePlan(AbstractMPMConstitutivePlan):
    """MPM material update that also supplies its algorithmic tangent `dP/dF`."""

    slot_semantic_id: ClassVar[str] = "phydrax.equations.implicit-mpm-constitutive-plan"

    @abc.abstractmethod
    def evaluate_linearized(
        self,
        deformation_gradient: ArrayLike,
        committed_state: ArrayLike,
        reference_density: ArrayLike,
        parameters: Any,
        time: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> MPMLinearizedConstitutiveResponse:
        raise NotImplementedError


ExternalMPMAcceleration = Callable[[Array, Array, Array, Any], ArrayLike]


class MaterialPointArguments(StrictModule):
    """Dynamic material and external-load arguments for one MPM rollout."""

    material_parameters: Any
    external_arguments: Any
    mechanical_load_states: tuple[MechanicalLoadState, ...]
    boundary_arguments: Any

    def __init__(
        self,
        material_parameters: Any,
        external_arguments: Any = None,
        /,
        *,
        mechanical_load_states: tuple[MechanicalLoadState, ...] = (),
        boundary_arguments: Any = None,
    ) -> None:
        from ..applications.solid_mechanics._loads import MechanicalLoadState

        if not isinstance(mechanical_load_states, tuple):
            raise TypeError("mechanical_load_states must be a tuple.")
        if any(
            not isinstance(state, MechanicalLoadState) for state in mechanical_load_states
        ):
            raise TypeError("mechanical_load_states must contain MechanicalLoadState.")
        self.material_parameters = material_parameters
        self.external_arguments = external_arguments
        self.mechanical_load_states = mechanical_load_states
        self.boundary_arguments = boundary_arguments


class MaterialPointProblemIR(StrictModule):
    """One homogeneous constitutive family with canonical boundary and body loads."""

    name: str = eqx.field(static=True)
    material: AbstractMPMConstitutivePlan
    external_acceleration: ExternalMPMAcceleration | None
    external_acceleration_id: str | None = eqx.field(static=True)
    intended_use: MPMIntendedUse | None
    claim: MPMClaimTuple | None
    problem_id: str = eqx.field(static=True)
    boundary_loads: tuple[PreparedMPMBoundaryLoad, ...]
    dashpots: tuple[LysmerKuhlemeyerDashpot, ...]

    @checked
    def __init__(
        self,
        name: str,
        material: AbstractMPMConstitutivePlan,
        /,
        *,
        external_acceleration: ExternalMPMAcceleration | None = None,
        external_acceleration_id: str | None = None,
        intended_use: MPMIntendedUse | None = None,
        claim: MPMClaimTuple | None = None,
        problem_id: str | None = None,
        boundary_loads: tuple[PreparedMPMBoundaryLoad, ...] = (),
        dashpots: tuple[LysmerKuhlemeyerDashpot, ...] = (),
    ) -> None:
        name_ = str(name)
        if not name_:
            raise ValueError("Material-point problem name must be non-empty.")
        if external_acceleration is not None and not callable(external_acceleration):
            raise TypeError("external_acceleration must be callable or None.")
        if external_acceleration is None and external_acceleration_id is not None:
            raise ValueError("external_acceleration_id requires external acceleration.")
        if external_acceleration is not None and not external_acceleration_id:
            raise ValueError("External acceleration requires a stable non-empty ID.")
        if (intended_use is None) != (claim is None):
            raise ValueError(
                "MPM intended use and claim tuple must be supplied together."
            )
        if intended_use is not None and not isinstance(intended_use, MPMIntendedUse):
            raise TypeError("intended_use must be MPMIntendedUse or None.")
        if claim is not None and not isinstance(claim, MPMClaimTuple):
            raise TypeError("claim must be MPMClaimTuple or None.")
        if not isinstance(boundary_loads, tuple) or not isinstance(dashpots, tuple):
            raise TypeError("boundary_loads and dashpots must be tuples.")
        if any(not isinstance(load, PreparedMPMBoundaryLoad) for load in boundary_loads):
            raise TypeError("boundary_loads must contain PreparedMPMBoundaryLoad.")
        if any(not isinstance(dashpot, LysmerKuhlemeyerDashpot) for dashpot in dashpots):
            raise TypeError("dashpots must contain LysmerKuhlemeyerDashpot.")
        generated = canonical_fingerprint(
            {
                "kind": "material-point-problem-ir",
                "name": name_,
                "material": material.plan_id,
                "external_acceleration": external_acceleration_id,
                "intended_use": (
                    None if intended_use is None else intended_use.intended_use_id
                ),
                "claim": None if claim is None else claim.claim_id,
                "boundary_loads": tuple(load.prepared_id for load in boundary_loads),
                "dashpots": tuple(dashpot.prepared_id for dashpot in dashpots),
            }
        )
        identifier = generated if problem_id is None else str(problem_id)
        if not identifier:
            raise ValueError("problem_id must be non-empty.")
        self.name = name_
        self.material = material
        self.external_acceleration = external_acceleration
        self.external_acceleration_id = external_acceleration_id
        self.intended_use = intended_use
        self.claim = claim
        self.problem_id = identifier
        self.boundary_loads = boundary_loads
        self.dashpots = dashpots


class CompiledMaterialPointProblem(StrictModule):
    problem: MaterialPointProblemIR
    dynamics: PreparedMPMDynamics
    discretization_bundle: DiscretizationBundle
    claim_id: str = eqx.field(static=True)
    intended_use_id: str | None = eqx.field(static=True)
    support_decision_id: str | None = eqx.field(static=True)
    compilation_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        problem: MaterialPointProblemIR,
        dynamics: PreparedMPMDynamics,
        discretization_bundle: DiscretizationBundle,
        /,
        *,
        support_decision: MPMSupportDecision | None = None,
    ) -> None:
        if support_decision is not None:
            if not isinstance(support_decision, MPMSupportDecision):
                raise TypeError("support_decision must be MPMSupportDecision or None.")
            support_decision.require_supported()
            if (
                problem.claim is None
                or support_decision.claim.claim_id != problem.claim.claim_id
            ):
                raise ValueError("Support decision does not match the problem claim.")
        elif problem.claim is not None:
            raise ValueError("Claimed MPM problems require an explicit support decision.")
        self.problem = problem
        self.dynamics = dynamics
        self.discretization_bundle = discretization_bundle
        self.claim_id = (
            "experimental-unclaimed" if problem.claim is None else problem.claim.claim_id
        )
        self.intended_use_id = (
            None if problem.intended_use is None else problem.intended_use.intended_use_id
        )
        self.support_decision_id = (
            None if support_decision is None else support_decision.decision_id
        )
        self.compilation_id = canonical_fingerprint(
            {
                "kind": "compiled-material-point-problem",
                "problem": problem.problem_id,
                "dynamics": dynamics.prepared_id,
                "bundle": discretization_bundle.bundle_id,
                "claim": self.claim_id,
                "intended_use": self.intended_use_id,
                "support_decision": self.support_decision_id,
            }
        )

    @checked
    def initialize_state(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        reference_volume: ArrayLike,
        arguments: MaterialPointArguments,
        /,
        **kwargs: Any,
    ) -> MPMRuntimeState:
        return self.dynamics.initialize_state(
            position,
            velocity,
            reference_volume,
            arguments,
            **kwargs,
        )


def compile_material_point_problem(
    problem: MaterialPointProblemIR,
    particles: ParticleDiscretization,
    splat: PreparedParticleGridSplat,
    method: ExplicitMPMMethodPlan,
    particle_domain: MPMParticleDomainPlan,
    /,
    *,
    boundary: PrescribedGridVelocityPlan | None = None,
    sparse_boundary: SparseBoxBoundaryPlan | None = None,
    contact: RigidMPMContactPlan | None = None,
    nodal_fields: MPMNodalFieldPlan | None = None,
    nodal_storage: AbstractMPMNodalStoragePlan | None = None,
    resource_policy: MPMResourcePolicy | None = None,
    support_decision: MPMSupportDecision | None = None,
) -> CompiledMaterialPointProblem:
    if not isinstance(problem, MaterialPointProblemIR):
        raise TypeError("problem must be MaterialPointProblemIR.")
    dynamics = PreparedMPMDynamics(
        particles,
        splat,
        method,
        problem.material,
        particle_domain,
        boundary=boundary,
        sparse_boundary=sparse_boundary,
        contact=contact,
        nodal_fields=nodal_fields,
        nodal_storage=nodal_storage,
        external_acceleration=problem.external_acceleration,
        external_acceleration_id=problem.external_acceleration_id,
        resource_policy=resource_policy,
        boundary_loads=problem.boundary_loads,
        dashpots=problem.dashpots,
    )
    transfer_key = DiscretizationKey(
        "mpm-particle-grid",
        DiscretizationRole.AUXILIARY,
        domain_labels=("material_point", "background_grid"),
    )
    particle_record = DiscretizationRecord(
        particles.key,
        "particle-support",
        particles.prepared_id,
        numeric_version=particles.numeric_version,
        resource_evidence_id=particles.resource_evidence_id,
    )
    transfer_record = DiscretizationRecord(
        transfer_key,
        splat.artifact_kind,
        splat.prepared_id,
        dependency_key_ids=(particles.key.key_id,),
        precision_evidence_id=splat.precision_evidence.evidence_id,
        resource_evidence_id=splat.resource_evidence_id,
    )
    method_record = DiscretizationRecord(
        dynamics.key,
        "explicit-mpm-dynamics",
        dynamics.prepared_id,
        dependency_key_ids=(particles.key.key_id, transfer_key.key_id),
        precision_evidence_id=dynamics.precision_evidence.evidence_id,
        resource_evidence_id=dynamics.resource_evidence_id,
    )
    bundle = DiscretizationBundle((particle_record, transfer_record, method_record))
    return CompiledMaterialPointProblem(
        problem,
        dynamics,
        bundle,
        support_decision=support_decision,
    )


__all__ = [
    "AbstractImplicitMPMConstitutivePlan",
    "AbstractMPMConstitutivePlan",
    "CompiledMaterialPointProblem",
    "ExternalMPMAcceleration",
    "MPMConstitutiveCapabilities",
    "MPMConstitutiveResponse",
    "MPMKinematics",
    "MPMLinearizedConstitutiveResponse",
    "MaterialPointArguments",
    "MaterialPointProblemIR",
    "compile_material_point_problem",
]
