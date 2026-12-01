#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable substepped XPBD soft-robotics plant and hybrid attachment port.

Wraps ``PreparedXPBDTetrahedral`` and ``PreparedXPBDShellCloth`` under the
canonical ``AbstractDiscretePlant`` transactional contract with:
- Optional deformable tetrahedral/surface skinning with exact transpose pullback.
- Optional ``PreparedDeformableElementFilter`` exclusion for cloth self-collision
  and deformable-vs-SDF obstacle contact.
- Optional ``PreparedUnifiedDeformableAttachment`` bilateral mass-splitting
  projection (world, rigid-body, or articulation-link anchors).
- Optional two-way analytical/quantized SDF obstacle contact via
  ``SubgridSDFContactGeometry`` with normal + position-level Coulomb friction and
  exact Newton-3rd-law reaction wrench accounting.
- Explicit ``case_ndim`` ``vmap`` batching, atomic candidate/accepted rollback,
  ``ValidityReport`` + ``XPBDDeformableEvidence``, differentiable
  ``checkpointed_scan`` rollouts, and ``PreparedXPBDDeformablePlantPort`` for
  exact virtual-work composition inside ``HybridRigidSoftPlant``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum
from math import isfinite
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._admissibility import (
    AdmissibilityHeader,
    domain_guard,
    safe_norm,
    switch_where,
    SwitchDeclaration,
    ValidityReport,
)
from ..._array_tree import ArrayPyTreeSchema
from ..._fingerprint import canonical_fingerprint
from ..._identity import ExecutableSignature, NumericRevision, SemanticProvenance
from ..._numerics._checkpointed_scan import checkpointed_scan, CheckpointedScanMode
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState
from ...discretization.contact._element_filter import (
    pack_element_filter_keys,
    PreparedDeformableElementFilter,
)
from ...discretization.contact._sdf_narrowphase import (
    SDFNarrowphasePolicy,
    SubgridSDFContactGeometry,
    vertex_sdf_contact,
)
from ...discretization.fem._deformable_skinning import (
    evaluate_skinned_positions,
    PreparedSurfaceSkinning,
    PreparedTetrahedralSkinning,
    pullback_skinned_forces,
)
from ...discretization.fem._rigid_coupling import (
    PreparedUnifiedDeformableAttachment,
    UnifiedAttachmentProjectionResult,
    UnifiedAttachmentSidePullback,
    UnifiedAttachmentSideState,
)
from ...discretization.particle._rigid_body import RigidBodyLoad
from ...dynamics._plant import (
    AbstractDiscretePlant,
    PlantParameters,
    PlantProposal,
    PlantRuntimeState,
    PlantStepContext,
)
from ...typing import checked, parse
from ..solid_mechanics._xpbd_deformables import (
    _build_xpbd_evidence,
    _evaluate_tet_energy_and_det,
    _hinge_momentum_conserving_damping,
    _in_plane_momentum_conserving_damping,
    _linear_blend_velocity_averaging,
    PreparedXPBDShellCloth,
    PreparedXPBDTetrahedral,
    project_cloth_self_collisions,
    XPBDDeformableEvidence,
    XPBDShellClothMaterial,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralState,
)
from ._backend import (
    ROBOTICS_OPERATIONS,
    RoboticsBackendProfile,
    RoboticsOperation,
    RoboticsOperationCapability,
    RoboticsOperationEvidence,
    RoboticsOperationStatus,
)
from ._hybrid_soft import (
    AbstractHybridPlantPort,
    AttachmentFrameState,
    DeformableAttachmentFrameBinding,
    FrameWrench,
    SynchronizedStepPolicy,
)


type XPBDSoftProfileKind = Literal["tetrahedral", "shell-cloth"]
type XPBDAttachmentSide = Literal["left", "right"]

XPBD_SOFT_BACKEND_ID: str = "phydrax-soft-xpbd"
XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.solver.tetrahedral-substepped-compliance.canonical"
)
XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.solver.discrete-shell-cloth-substepped-compliance.canonical"
)
XPBD_SOFT_NODAL_FORCE_ACTUATION_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.actuation.nodal-force-and-acceleration.canonical"
)
XPBD_SOFT_SKINNING_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.geometry.deformable-skinning.canonical"
)
XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.contact.element-exclusion-filter.canonical"
)
XPBD_SOFT_UNIFIED_ATTACHMENT_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.coupling.unified-deformable-attachment.canonical"
)
XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.contact.subgrid-sdf-obstacle.canonical"
)
XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.transaction.atomic-rollback.canonical"
)
XPBD_SOFT_DIFFERENTIABLE_CAPABILITY_ID: str = (
    "phydrax.soft-xpbd.differentiation.checkpointed-ad.canonical"
)

XPBD_SDF_CONTACT_SWITCH = SwitchDeclaration(
    "robotics.soft_xpbd.sdf_contact_activation",
    "contact_offset - signed_distance > 0",
    smoothness="kink",
    route_note="Unilateral XPBD normal contact projection against SubgridSDFContactGeometry.",
)
XPBD_SDF_FRICTION_SWITCH = SwitchDeclaration(
    "robotics.soft_xpbd.sdf_coulomb_friction",
    "tangential slip norm > eps under active SDF contact",
    smoothness="kink",
    route_note="Position-level Coulomb friction clamped to static slip impulse.",
)

_DEFORMABLE_ANCHOR_KINDS = frozenset(
    ("vertex", "triangle-barycentric", "tetrahedron-barycentric")
)


class XPBDSoftStatus(IntEnum):
    """Canonical step status codes for ``XPBDSoftPlant``."""

    SUCCESS = 0
    NONFINITE_STATE = 1
    INVALID_COMMAND = 2
    INVALID_PARAMETERS = 3
    INVERTED_OR_DEGENERATE_ELEMENT = 4


def _identifier(value: str, owner: str, /) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{owner} must be a non-empty string.")
    return text


def _nonnegative_int(value: int, owner: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner} must be an integer.")
    if value < 0:
        raise ValueError(f"{owner} must be nonnegative.")
    return value


def _nonnegative_float(value: float, owner: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"{owner} must be finite and nonnegative.")
    return val


def _broadcast_tree[T](tree: T, case_shape: tuple[int, ...], /) -> T:
    if not case_shape:
        return tree
    return jax.tree_util.tree_map(
        lambda leaf: jnp.broadcast_to(leaf, case_shape + leaf.shape), tree
    )


def _apply_casewise[**P, R](
    fn: Callable[P, R],
    case_shape: tuple[int, ...],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    if not case_shape:
        return fn(*args, **kwargs)
    mapped: Callable[P, R] = fn
    for _ in range(len(case_shape)):
        mapped = jax.vmap(mapped)
    return mapped(*args, **kwargs)


def _tree_where_case[T](selector: Array, chosen: T, fallback: T, /) -> T:
    case_ndim = selector.ndim

    def select_leaf(c_leaf: Array, f_leaf: Array) -> Array:
        extra = c_leaf.ndim - case_ndim
        mask = jnp.reshape(selector, selector.shape + (1,) * extra)
        return jnp.where(mask, c_leaf, f_leaf)

    return jax.tree_util.tree_map(select_leaf, chosen, fallback)


def _build_xpbd_backend_profile(
    profile_kind: XPBDSoftProfileKind,
    device: str,
    dtype: str,
    *,
    has_sdf_contact: bool,
    has_self_collision: bool,
    has_element_filter: bool,
) -> RoboticsBackendProfile:
    solver_tag = (
        "xpbd-tetrahedral" if profile_kind == "tetrahedral" else "xpbd-shell-cloth"
    )
    contact_features: list[str] = []
    if has_sdf_contact:
        contact_features.append("subgrid-sdf")
    if has_self_collision:
        contact_features.append("cloth-self-collision")
    if has_element_filter:
        contact_features.append("element-exclusion-filter")
    has_contact = has_sdf_contact or has_self_collision

    operations: list[RoboticsOperationCapability] = []
    for op in ROBOTICS_OPERATIONS:
        op_typed: RoboticsOperation = op
        if op_typed == "step":
            operations.append(
                RoboticsOperationCapability(
                    "step",
                    supported=True,
                    implementation="XPBDSoftPlant.propose_step",
                    devices=(device,),
                    dtypes=(dtype,),
                    differentiability="conditional",
                    solvers=(solver_tag,),
                )
            )
        elif op_typed == "sensors":
            operations.append(
                RoboticsOperationCapability(
                    "sensors",
                    supported=True,
                    implementation="XPBDSoftPlant.observe",
                    devices=(device,),
                    dtypes=(dtype,),
                    differentiability="conditional",
                )
            )
        elif op_typed in ("jit", "vmap", "jvp", "vjp"):
            operations.append(
                RoboticsOperationCapability(
                    op_typed,
                    supported=True,
                    implementation=f"XPBDSoftPlant.{op_typed}",
                    devices=(device,),
                    dtypes=(dtype,),
                    differentiability="conditional",
                )
            )
        elif op_typed == "contact":
            if has_contact:
                operations.append(
                    RoboticsOperationCapability(
                        "contact",
                        supported=True,
                        implementation="XPBDSoftPlant.propose_step",
                        devices=(device,),
                        dtypes=(dtype,),
                        differentiability="conditional",
                        contact_features=tuple(contact_features),
                    )
                )
            else:
                operations.append(
                    RoboticsOperationCapability(
                        "contact",
                        supported=False,
                        implementation="XPBDSoftPlant",
                        reason=(
                            "no SDF obstacle geometry or cloth self-collision is bound "
                            "to this XPBDSoftPlant instance"
                        ),
                    )
                )
        else:
            operations.append(
                RoboticsOperationCapability(
                    op_typed,
                    supported=False,
                    implementation="XPBDSoftPlant",
                    reason="the XPBD soft plant exposes no callable for this operation",
                )
            )
    return RoboticsBackendProfile(
        backend=XPBD_SOFT_BACKEND_ID,
        implementation="XPBDSoftPlant",
        operations=tuple(operations),
    )


# ---------------------------------------------------------------------------
# Public State, Command, Parameter, Observation, Manifest, and Evidence Types
# ---------------------------------------------------------------------------


@final
class XPBDSoftState(StrictModule):
    """Complete dynamic state of an ``XPBDSoftPlant``."""

    positions: Array
    velocities: Array
    multipliers: Array
    attachment_multipliers: Array
    obstacle_reaction_force: Array
    obstacle_reaction_torque: Array
    step_index: Array


@final
class XPBDSoftCommand(StrictModule):
    """Dynamic nodal-force and body-acceleration command for ``XPBDSoftPlant``."""

    nodal_forces: Array
    external_acceleration: Array

    def __init__(
        self,
        nodal_forces: ArrayLike,
        external_acceleration: ArrayLike,
        /,
    ) -> None:
        forces = jnp.asarray(nodal_forces)
        accel = jnp.asarray(external_acceleration)
        if not (
            jnp.issubdtype(forces.dtype, jnp.floating)
            and jnp.issubdtype(accel.dtype, jnp.floating)
        ):
            raise TypeError(
                "XPBDSoftCommand nodal_forces and external_acceleration must be "
                "floating-point arrays."
            )
        if forces.dtype != accel.dtype:
            raise TypeError(
                "XPBDSoftCommand nodal_forces and external_acceleration must share one dtype."
            )
        self.nodal_forces = forces
        self.external_acceleration = accel


@final
class XPBDSoftParameters(StrictModule):
    """Dynamic constitutive and contact parameters for ``XPBDSoftPlant``."""

    young_modulus: Array
    poisson_ratio: Array
    density: Array
    damping: Array
    linear_damping: Array
    young_weft: Array | None = None
    shear_modulus: Array | None = None
    thickness: Array | None = None
    bending_modulus: Array | None = None
    bending_damping: Array | None = None
    contact_compliance: Array | None = None
    contact_friction: Array | None = None

    @classmethod
    @checked
    def from_tetrahedral_material(
        cls,
        material: XPBDTetrahedralMaterial,
        /,
        *,
        contact_compliance: ArrayLike | None = None,
        contact_friction: ArrayLike | None = None,
    ) -> XPBDSoftParameters:
        dtype = material.young_modulus.dtype
        return cls(
            young_modulus=material.young_modulus,
            poisson_ratio=material.poisson_ratio,
            density=material.density,
            damping=material.rayleigh_damping,
            linear_damping=material.linear_damping,
            contact_compliance=(
                None
                if contact_compliance is None
                else jnp.asarray(contact_compliance, dtype=dtype)
            ),
            contact_friction=(
                None
                if contact_friction is None
                else jnp.asarray(contact_friction, dtype=dtype)
            ),
        )

    @classmethod
    @checked
    def from_cloth_material(
        cls,
        material: XPBDShellClothMaterial,
        /,
        *,
        contact_compliance: ArrayLike | None = None,
        contact_friction: ArrayLike | None = None,
    ) -> XPBDSoftParameters:
        dtype = material.young_warp.dtype
        return cls(
            young_modulus=material.young_warp,
            poisson_ratio=material.poisson_warp_weft,
            density=material.density,
            damping=material.in_plane_damping,
            linear_damping=material.linear_damping,
            young_weft=None if material.is_isotropic else material.young_weft,
            shear_modulus=None if material.is_isotropic else material.shear_modulus,
            thickness=material.thickness,
            bending_modulus=None if material.is_isotropic else material.bending_modulus,
            bending_damping=material.bending_damping,
            contact_compliance=(
                None
                if contact_compliance is None
                else jnp.asarray(contact_compliance, dtype=dtype)
            ),
            contact_friction=(
                None
                if contact_friction is None
                else jnp.asarray(contact_friction, dtype=dtype)
            ),
        )


@final
class XPBDSoftObservation(StrictModule):
    """State-current kinematic, skinned-geometry, and obstacle-reaction observation."""

    positions: Array
    velocities: Array
    center_of_mass: Array
    linear_momentum: Array
    skinned_positions: Array | None
    obstacle_reaction_force: Array
    obstacle_reaction_torque: Array
    finite: Array
    successful: Array
    status: Array


@final
class XPBDSoftCapabilityManifest(StrictModule, NonTrainableState):
    """Closed, content-addressed capability set for one ``XPBDSoftPlant``."""

    capability_ids: tuple[str, ...] = eqx.field(static=True)
    profile_kind: XPBDSoftProfileKind = eqx.field(static=True)
    manifest_id: str = eqx.field(static=True)

    def __init__(
        self,
        capability_ids: Sequence[str],
        profile_kind: XPBDSoftProfileKind,
        /,
    ) -> None:
        kind = parse(profile_kind, XPBDSoftProfileKind, "profile_kind")
        caps = tuple(
            sorted(_identifier(cid, "XPBD capability ID") for cid in capability_ids)
        )
        if len(set(caps)) != len(caps):
            raise ValueError("XPBDSoftCapabilityManifest capability_ids must be unique.")
        self.capability_ids = caps
        self.profile_kind = kind
        self.manifest_id = canonical_fingerprint(
            {
                "kind": "xpbd-soft-capability-manifest",
                "profile_kind": kind,
                "capabilities": list(caps),
            }
        )

    def supports(self, capability_id: str, /) -> bool:
        return str(capability_id) in self.capability_ids

    def require(self, capability_ids: Sequence[str], /) -> XPBDSoftCapabilityManifest:
        missing = tuple(
            _identifier(cid, "required XPBD capability ID")
            for cid in capability_ids
            if str(cid).strip() not in self.capability_ids
        )
        if missing:
            raise ValueError(f"XPBD soft capabilities are unavailable: {missing}.")
        return self


@final
class XPBDSoftResetEvidence(StrictModule):
    """Reset evidence retaining initial state, observation, and validity report."""

    initial_state: XPBDSoftState
    observation: XPBDSoftObservation
    validity_report: ValidityReport
    capability_ids: tuple[str, ...] = eqx.field(static=True)


@final
class XPBDSoftStepEvidence(StrictModule):
    """Complete per-step XPBD solver, admissibility, contact, and attachment evidence."""

    xpbd: XPBDDeformableEvidence
    validity_report: ValidityReport
    active_sdf_contacts: Array
    max_sdf_penetration: Array
    obstacle_reaction_force: Array
    obstacle_reaction_torque: Array
    attachment_projection: UnifiedAttachmentProjectionResult | None
    candidate_observation: XPBDSoftObservation
    accepted_observation: XPBDSoftObservation
    operation: RoboticsOperationEvidence


# ---------------------------------------------------------------------------
# Pure-JAX Coupled Contact, Attachment, and Substep Kernels
# ---------------------------------------------------------------------------


def _eval_tet_material(
    params: XPBDSoftParameters,
    fallback: XPBDTetrahedralMaterial,
    material_id: str,
    dtype: jnp.dtype,
    /,
) -> tuple[XPBDTetrahedralMaterial, Array]:
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    young = params.young_modulus.astype(dtype)
    nu = params.poisson_ratio.astype(dtype)
    rho = params.density.astype(dtype)
    rayleigh = params.damping.astype(dtype)
    lin_damp = params.linear_damping.astype(dtype)
    valid = (
        jnp.isfinite(young)
        & jnp.isfinite(nu)
        & jnp.isfinite(rho)
        & jnp.isfinite(rayleigh)
        & jnp.isfinite(lin_damp)
        & (young > zero)
        & (nu >= zero)
        & (nu <= half)
        & (rho > zero)
        & (rayleigh >= zero)
        & (lin_damp >= zero)
    )
    mat = XPBDTetrahedralMaterial(
        jnp.where(valid, young, fallback.young_modulus.astype(dtype)),
        jnp.where(valid, nu, fallback.poisson_ratio.astype(dtype)),
        jnp.where(valid, rho, fallback.density.astype(dtype)),
        constitutive=fallback.constitutive,
        rayleigh_damping=jnp.where(
            valid, rayleigh, fallback.rayleigh_damping.astype(dtype)
        ),
        linear_damping=jnp.where(valid, lin_damp, fallback.linear_damping.astype(dtype)),
        material_id=material_id,
    )
    return mat, valid


def _eval_cloth_material(
    params: XPBDSoftParameters,
    fallback: XPBDShellClothMaterial,
    isotropic_bending_scale: float,
    material_id: str,
    dtype: jnp.dtype,
    /,
) -> tuple[XPBDShellClothMaterial, Array]:
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    e1 = params.young_modulus.astype(dtype)
    nu12 = params.poisson_ratio.astype(dtype)
    rho = params.density.astype(dtype)
    d_in = params.damping.astype(dtype)
    d_lin = params.linear_damping.astype(dtype)
    h = (
        fallback.thickness.astype(dtype)
        if params.thickness is None
        else params.thickness.astype(dtype)
    )
    d_bend = (
        fallback.bending_damping.astype(dtype)
        if params.bending_damping is None
        else params.bending_damping.astype(dtype)
    )
    base_valid = (
        jnp.isfinite(e1)
        & jnp.isfinite(nu12)
        & jnp.isfinite(rho)
        & jnp.isfinite(h)
        & jnp.isfinite(d_in)
        & jnp.isfinite(d_bend)
        & jnp.isfinite(d_lin)
        & (e1 > zero)
        & (rho > zero)
        & (h > zero)
        & (d_in >= zero)
        & (d_bend >= zero)
        & (d_lin >= zero)
    )
    if fallback.is_isotropic:
        valid = base_valid & (nu12 > -one) & (nu12 < one)
        mat = XPBDShellClothMaterial.isotropic(
            jnp.where(valid, e1, fallback.young_warp.astype(dtype)),
            jnp.where(valid, nu12, fallback.poisson_warp_weft.astype(dtype)),
            thickness=jnp.where(valid, h, fallback.thickness.astype(dtype)),
            density=jnp.where(valid, rho, fallback.density.astype(dtype)),
            bending_scale=jnp.asarray(isotropic_bending_scale, dtype=dtype),
            in_plane_damping=jnp.where(
                valid, d_in, fallback.in_plane_damping.astype(dtype)
            ),
            bending_damping=jnp.where(
                valid, d_bend, fallback.bending_damping.astype(dtype)
            ),
            linear_damping=jnp.where(valid, d_lin, fallback.linear_damping.astype(dtype)),
            material_id=material_id,
        )
        return mat, valid

    e2 = (
        fallback.young_weft.astype(dtype)
        if params.young_weft is None
        else params.young_weft.astype(dtype)
    )
    g12 = (
        fallback.shear_modulus.astype(dtype)
        if params.shear_modulus is None
        else params.shear_modulus.astype(dtype)
    )
    bend = (
        fallback.bending_modulus.astype(dtype)
        if params.bending_modulus is None
        else params.bending_modulus.astype(dtype)
    )
    safe_e1 = domain_guard(e1 > zero, e1, one)
    nu21 = nu12 * (e2 / safe_e1)
    denom = one - nu12 * nu21
    valid = (
        base_valid
        & jnp.isfinite(e2)
        & jnp.isfinite(g12)
        & jnp.isfinite(bend)
        & (e2 > zero)
        & (g12 > zero)
        & (bend >= zero)
        & (denom > zero)
    )
    mat = XPBDShellClothMaterial.anisotropic(
        jnp.where(valid, e1, fallback.young_warp.astype(dtype)),
        jnp.where(valid, e2, fallback.young_weft.astype(dtype)),
        jnp.where(valid, g12, fallback.shear_modulus.astype(dtype)),
        jnp.where(valid, nu12, fallback.poisson_warp_weft.astype(dtype)),
        thickness=jnp.where(valid, h, fallback.thickness.astype(dtype)),
        density=jnp.where(valid, rho, fallback.density.astype(dtype)),
        bending_modulus=jnp.where(valid, bend, fallback.bending_modulus.astype(dtype)),
        in_plane_damping=jnp.where(valid, d_in, fallback.in_plane_damping.astype(dtype)),
        bending_damping=jnp.where(valid, d_bend, fallback.bending_damping.astype(dtype)),
        linear_damping=jnp.where(valid, d_lin, fallback.linear_damping.astype(dtype)),
        material_id=material_id,
    )
    return mat, valid


def _skinned_inverse_masses(
    skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning,
    inv_mass: Array,
    /,
) -> Array:
    """Compute effective barycentric inverse mass ``sum_c b_c^2 w_c`` per skinned vertex."""
    dtype = inv_mass.dtype
    if isinstance(skinning, PreparedTetrahedralSkinning):
        bary = skinning.barycentric.astype(dtype)
        return jnp.sum((bary * bary) * inv_mass[skinning.tet_vertex_indices], axis=1)
    uv = skinning.barycentric_uv.astype(dtype)
    w2 = jnp.asarray(1.0, dtype=dtype) - uv[:, 0] - uv[:, 1]
    bary = jnp.stack((uv[:, 0], uv[:, 1], w2), axis=1)
    return jnp.sum((bary * bary) * inv_mass[skinning.triangle_vertex_indices], axis=1)


class _SDFContactConfig(NamedTuple):
    """Immutable per-substep SDF obstacle contact configuration."""

    obstacles: tuple[SubgridSDFContactGeometry, ...]
    obstacle_body_ids: tuple[int, ...]
    body_id: int
    dt_sub: Array
    contact_offset: Array
    contact_compliance: Array
    contact_friction: Array
    sdf_policy: SDFNarrowphasePolicy
    element_filter: PreparedDeformableElementFilter | None
    skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning | None
    collide_skinned_surface: bool


def _sdf_query_allowed_mask(
    obs_body_id: int,
    q_count: int,
    config: _SDFContactConfig,
    /,
) -> Array:
    """Resolve element-filter exclusion mask in the owning simulation index space."""
    if config.element_filter is None:
        return jnp.ones((q_count,), dtype=jnp.bool_)
    obs_keys = pack_element_filter_keys(obs_body_id, "body", 0)
    skin = config.skinning
    if config.collide_skinned_surface and skin is not None:
        if isinstance(skin, PreparedTetrahedralSkinning):
            elem_keys = pack_element_filter_keys(
                config.body_id, "tetrahedron", skin.tet_indices
            )
            elem_excl = config.element_filter.is_excluded(elem_keys, obs_keys)
            v_keys = pack_element_filter_keys(
                config.body_id, "vertex", skin.tet_vertex_indices
            )
            v_excl = config.element_filter.is_excluded(v_keys, obs_keys)
            tol = jnp.asarray(1.0e-9, dtype=skin.barycentric.dtype)
            active_support = jnp.abs(skin.barycentric) > tol
            support_excl = jnp.all(v_excl | (~active_support), axis=1)
            return ~(elem_excl | support_excl)
        elem_keys = pack_element_filter_keys(
            config.body_id, "triangle", skin.triangle_indices
        )
        elem_excl = config.element_filter.is_excluded(elem_keys, obs_keys)
        v_keys = pack_element_filter_keys(
            config.body_id, "vertex", skin.triangle_vertex_indices
        )
        v_excl = config.element_filter.is_excluded(v_keys, obs_keys)
        uv = skin.barycentric_uv
        w2 = jnp.asarray(1.0, dtype=uv.dtype) - uv[:, 0] - uv[:, 1]
        bary = jnp.stack((uv[:, 0], uv[:, 1], w2), axis=1)
        tol = jnp.asarray(1.0e-9, dtype=uv.dtype)
        active_support = jnp.abs(bary) > tol
        support_excl = jnp.all(v_excl | (~active_support), axis=1)
        return ~(elem_excl | support_excl)
    v_keys = pack_element_filter_keys(
        config.body_id, "vertex", jnp.arange(q_count, dtype=jnp.int32)
    )
    return ~config.element_filter.is_excluded(v_keys, obs_keys)


def _compute_coulomb_friction_impulse(
    dx: Array,
    normal: Array,
    eff_mass: Array,
    active_lam: Array,
    fric_budget: Array,
    contact_friction: Array,
    /,
) -> tuple[Array, Array]:
    """Compute position-level Coulomb tangential impulse and consumed friction budget."""
    dtype = dx.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    dx_t = dx - jnp.sum(dx * normal, axis=-1, keepdims=True) * normal
    dist_t = safe_norm(dx_t, axis=-1)
    fric_active = (
        active_lam & (contact_friction > zero) & (dist_t > eps) & (fric_budget > zero)
    )
    safe_dt = domain_guard(fric_active, dist_t, one)
    t_hat = jnp.where(fric_active[:, None], dx_t / safe_dt[:, None], zero)
    imp_t_mag = jnp.minimum(fric_budget, eff_mass * dist_t)
    imp_t = switch_where(
        XPBD_SDF_FRICTION_SWITCH.owner,
        fric_active[:, None],
        -imp_t_mag[:, None] * t_hat,
        jnp.zeros_like(dx),
        indicator=dist_t - eps,
    )
    used = jnp.where(fric_active, imp_t_mag, zero)
    return imp_t, used


def _project_single_sdf_obstacle(
    positions: Array,
    prev_positions: Array,
    masses: Array,
    inv_mass: Array,
    mobile: Array,
    obstacle: SubgridSDFContactGeometry,
    obs_body_id: int,
    lam_n_prev: Array,
    lam_t_prev: Array,
    config: _SDFContactConfig,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Project unilateral XPBD normal + Coulomb friction against one SDF obstacle."""
    dtype = positions.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    dt2 = config.dt_sub * config.dt_sub
    alpha_tilde = config.contact_compliance / dt2

    skin = config.skinning
    use_skin = config.collide_skinned_surface and skin is not None
    if use_skin and skin is not None:
        query_pts = evaluate_skinned_positions(skin, positions)
        q_inv_mass = _skinned_inverse_masses(skin, inv_mass)
        q_count = skin.skinned_vertex_count
    else:
        query_pts = positions
        q_inv_mass = inv_mass
        q_count = positions.shape[0]

    witness = vertex_sdf_contact(obstacle, query_pts, policy=config.sdf_policy)
    allowed = _sdf_query_allowed_mask(obs_body_id, q_count, config)

    pen = config.contact_offset - witness.signed_distance.astype(dtype)
    normal = witness.normal.astype(dtype)
    denom = q_inv_mass + alpha_tilde
    valid_q = allowed & jnp.isfinite(pen) & (q_inv_mass > zero) & (denom > eps)
    safe_denom = domain_guard(valid_q, denom, one)
    cand_lam = lam_n_prev + (pen - alpha_tilde * lam_n_prev) / safe_denom
    active_lam = valid_q & (cand_lam > zero)
    lam_n_new = switch_where(
        XPBD_SDF_CONTACT_SWITCH.owner,
        active_lam,
        cand_lam,
        zero,
        indicator=cand_lam,
    )
    dl_n = jnp.where(valid_q, lam_n_new - lam_n_prev, zero)
    imp_n = dl_n[:, None] * normal
    fric_budget = jnp.maximum(config.contact_friction * lam_n_new - lam_t_prev, zero)

    if use_skin and skin is not None:
        sim_imp_n = pullback_skinned_forces(skin, imp_n, sim_positions=positions)
        p_after_n = jnp.where(
            mobile, positions + inv_mass[:, None] * sim_imp_n, positions
        )
        q_after_n = evaluate_skinned_positions(skin, p_after_n)
        q_prev = evaluate_skinned_positions(skin, prev_positions)
        safe_qw = domain_guard(q_inv_mass > eps, q_inv_mass, one)
        q_eff_mass = jnp.where(q_inv_mass > eps, one / safe_qw, zero)
        imp_t, fric_used = _compute_coulomb_friction_impulse(
            q_after_n - q_prev,
            normal,
            q_eff_mass,
            active_lam,
            fric_budget,
            config.contact_friction,
        )
        sim_imp_t = pullback_skinned_forces(skin, imp_t, sim_positions=p_after_n)
        next_pos = jnp.where(mobile, p_after_n + inv_mass[:, None] * sim_imp_t, positions)
        total_imp_q = imp_n + imp_t
    else:
        p_after_n = positions + inv_mass[:, None] * imp_n
        imp_t, fric_used = _compute_coulomb_friction_impulse(
            p_after_n - prev_positions,
            normal,
            masses,
            active_lam,
            fric_budget,
            config.contact_friction,
        )
        total_imp_q = imp_n + imp_t
        next_pos = jnp.where(
            mobile, positions + inv_mass[:, None] * total_imp_q, positions
        )

    lam_t_new = jnp.where(active_lam, lam_t_prev + fric_used, zero)
    # Exact Newton 3rd-law two-way reaction wrench exerted BY deformable ON obstacle.
    obs_origin = obstacle.position.astype(dtype)
    levers = witness.surface_point.astype(dtype) - obs_origin[None, :]
    reaction_force = -jnp.sum(total_imp_q, axis=0) / dt2
    reaction_torque = -jnp.sum(jnp.cross(levers, total_imp_q), axis=0) / dt2
    hit_pen = valid_q & (pen > zero)
    active_count = jnp.sum(hit_pen, dtype=jnp.int32)
    max_pen = jnp.max(jnp.where(hit_pen, pen, zero), initial=zero)
    return (
        next_pos,
        lam_n_new,
        lam_t_new,
        reaction_force,
        reaction_torque,
        active_count,
        max_pen,
    )


def _project_all_sdf_obstacles(
    positions: Array,
    prev_positions: Array,
    masses: Array,
    inv_mass: Array,
    mobile: Array,
    lam_n: Array,
    lam_t: Array,
    config: _SDFContactConfig,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    dtype = positions.dtype
    obs_count = len(config.obstacles)
    if obs_count == 0:
        return (
            positions,
            lam_n,
            lam_t,
            jnp.zeros((0, 3), dtype=dtype),
            jnp.zeros((0, 3), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=dtype),
        )
    pos_cur = positions
    next_lam_n: list[Array] = []
    next_lam_t: list[Array] = []
    forces: list[Array] = []
    torques: list[Array] = []
    total_hits = jnp.asarray(0, dtype=jnp.int32)
    max_pen = jnp.asarray(0.0, dtype=dtype)
    for idx, (obs, obs_bid) in enumerate(
        zip(config.obstacles, config.obstacle_body_ids, strict=True)
    ):
        pos_cur, ln_k, lt_k, f_k, t_k, hits_k, pen_k = _project_single_sdf_obstacle(
            pos_cur,
            prev_positions,
            masses,
            inv_mass,
            mobile,
            obs,
            obs_bid,
            lam_n[idx],
            lam_t[idx],
            config,
        )
        next_lam_n.append(ln_k)
        next_lam_t.append(lt_k)
        forces.append(f_k)
        torques.append(t_k)
        total_hits = total_hits + hits_k
        max_pen = jnp.maximum(max_pen, pen_k)
    return (
        pos_cur,
        jnp.stack(tuple(next_lam_n), axis=0),
        jnp.stack(tuple(next_lam_t), axis=0),
        jnp.stack(tuple(forces), axis=0),
        jnp.stack(tuple(torques), axis=0),
        total_hits,
        max_pen,
    )


def _add_optional_array(a: Array | None, b: Array | None, /) -> Array | None:
    if a is None or b is None:
        return b
    return a + b


def _accumulate_side_pullback(
    acc: UnifiedAttachmentSidePullback,
    cur: UnifiedAttachmentSidePullback,
    /,
) -> UnifiedAttachmentSidePullback:
    rigid_load = (
        None
        if acc.rigid_load is None or cur.rigid_load is None
        else RigidBodyLoad(
            acc.rigid_load.force + cur.rigid_load.force,
            acc.rigid_load.torque + cur.rigid_load.torque,
        )
    )
    return UnifiedAttachmentSidePullback(
        deformable_force=_add_optional_array(acc.deformable_force, cur.deformable_force),
        rigid_load=rigid_load,
        generalized_effort=_add_optional_array(
            acc.generalized_effort, cur.generalized_effort
        ),
        articulation_duality=cur.articulation_duality,
        anchor_positions=cur.anchor_positions,
        anchor_levers=cur.anchor_levers,
    )


def _accumulate_attachment_projection(
    acc: UnifiedAttachmentProjectionResult,
    cur: UnifiedAttachmentProjectionResult,
    /,
) -> UnifiedAttachmentProjectionResult:
    """Accumulate applied impulses/deltas while keeping latest residual & validity."""
    return UnifiedAttachmentProjectionResult(
        constraint_residual=cur.constraint_residual,
        impulse=acc.impulse + cur.impulse,
        updated_multipliers=cur.updated_multipliers,
        left_position_delta=_add_optional_array(
            acc.left_position_delta, cur.left_position_delta
        ),
        right_position_delta=_add_optional_array(
            acc.right_position_delta, cur.right_position_delta
        ),
        left_velocity_delta=_add_optional_array(
            acc.left_velocity_delta, cur.left_velocity_delta
        ),
        right_velocity_delta=_add_optional_array(
            acc.right_velocity_delta, cur.right_velocity_delta
        ),
        left_pullback=_accumulate_side_pullback(acc.left_pullback, cur.left_pullback),
        right_pullback=_accumulate_side_pullback(acc.right_pullback, cur.right_pullback),
        force_balance=acc.force_balance + cur.force_balance,
        moment_balance=acc.moment_balance + cur.moment_balance,
        finite=acc.finite & cur.finite,
        valid=acc.valid & cur.valid,
    )


def _init_attachment_projection_carry(
    positions: Array,
    velocities: Array,
    inv_mass: Array,
    mobile: Array,
    att_init: Array,
    dt_sub: Array,
    attachment: PreparedUnifiedDeformableAttachment,
    deformable_side: XPBDAttachmentSide,
    counterpart_state: UnifiedAttachmentSideState,
    /,
) -> UnifiedAttachmentProjectionResult:
    """Construct zero-impulse carry matching the exact attachment projection PyTree."""
    proj_shape = jax.eval_shape(
        lambda p, v, l: _project_internal_attachment(
            p,
            v,
            inv_mass,
            mobile,
            l,
            dt_sub,
            attachment,
            deformable_side,
            counterpart_state,
        )[2],
        positions,
        velocities,
        att_init,
    )
    zero_proj = jax.tree_util.tree_map(
        lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), proj_shape
    )
    return eqx.tree_at(
        lambda item: (item.finite, item.valid),
        zero_proj,
        (jnp.asarray(True, dtype=jnp.bool_), jnp.asarray(True, dtype=jnp.bool_)),
    )


def _project_internal_attachment(
    positions: Array,
    velocities: Array,
    inv_mass: Array,
    mobile: Array,
    att_lam: Array,
    dt_sub: Array,
    attachment: PreparedUnifiedDeformableAttachment,
    deformable_side: XPBDAttachmentSide,
    counterpart_state: UnifiedAttachmentSideState,
    /,
) -> tuple[Array, Array, UnifiedAttachmentProjectionResult]:
    def_state = UnifiedAttachmentSideState(
        positions=positions,
        velocities=velocities,
        inverse_masses=inv_mass,
    )
    match deformable_side:
        case "left":
            proj = attachment.project(
                def_state,
                counterpart_state,
                dt_sub,
                previous_multipliers=att_lam,
                is_tgs=False,
            )
            dp_def = proj.left_position_delta
        case "right":
            proj = attachment.project(
                counterpart_state,
                def_state,
                dt_sub,
                previous_multipliers=att_lam,
                is_tgs=False,
            )
            dp_def = proj.right_position_delta
        case _ as unreachable:
            assert_never(unreachable)
    pos_next = (
        positions
        if dp_def is None
        else jnp.where(mobile, positions + dp_def.astype(positions.dtype), positions)
    )
    return pos_next, proj.updated_multipliers.astype(positions.dtype), proj


# ---------------------------------------------------------------------------
# XPBDSoftPlant
# ---------------------------------------------------------------------------


def _resolve_attachment_side(
    attachment: PreparedUnifiedDeformableAttachment,
    side: XPBDAttachmentSide | None,
    /,
) -> XPBDAttachmentSide:
    if side is not None:
        return parse(side, XPBDAttachmentSide, "attachment_deformable_side")
    l_def = attachment.plan.left.kind in _DEFORMABLE_ANCHOR_KINDS
    r_def = attachment.plan.right.kind in _DEFORMABLE_ANCHOR_KINDS
    if l_def and not r_def:
        return "left"
    if r_def and not l_def:
        return "right"
    if l_def and r_def:
        raise ValueError(
            "Specify attachment_deformable_side='left' or 'right' when both "
            "sides of attachment are deformable."
        )
    raise ValueError(
        "Unified attachment on XPBDSoftPlant must have at least one deformable side."
    )


def _resolve_attachment_config(
    attachment: PreparedUnifiedDeformableAttachment | None,
    side: XPBDAttachmentSide | None,
    counterpart: UnifiedAttachmentSideState | None,
    vertex_count: int,
    /,
) -> tuple[XPBDAttachmentSide | None, UnifiedAttachmentSideState | None]:
    if attachment is None:
        if side is not None or counterpart is not None:
            raise ValueError(
                "attachment_deformable_side and attachment_counterpart_state "
                "require an attachment."
            )
        return None, None
    resolved_side = _resolve_attachment_side(attachment, side)
    def_spec = attachment.plan.left if resolved_side == "left" else attachment.plan.right
    other_spec = (
        attachment.plan.right if resolved_side == "left" else attachment.plan.left
    )
    if def_spec.kind not in _DEFORMABLE_ANCHOR_KINDS:
        raise ValueError(
            f"attachment {resolved_side!r} side is not deformable (got {def_spec.kind!r})."
        )
    if def_spec.vertex_count != vertex_count:
        raise ValueError(
            f"Attachment deformable vertex_count ({def_spec.vertex_count}) does not "
            f"match XPBD solver vertex_count ({vertex_count})."
        )
    if other_spec.kind == "world":
        return resolved_side, (
            UnifiedAttachmentSideState() if counterpart is None else counterpart
        )
    if counterpart is None:
        raise ValueError(
            f"attachment_counterpart_state is required when counterpart side has "
            f"kind {other_spec.kind!r}."
        )
    return resolved_side, counterpart


def _resolve_sdf_obstacles(
    sdf_obstacles: Sequence[SubgridSDFContactGeometry],
    obstacle_body_ids: Sequence[int] | None,
    /,
) -> tuple[tuple[SubgridSDFContactGeometry, ...], tuple[int, ...]]:
    obs_tuple = tuple(sdf_obstacles)
    if any(not isinstance(obs, SubgridSDFContactGeometry) for obs in obs_tuple):
        raise TypeError("sdf_obstacles must contain only SubgridSDFContactGeometry.")
    if obstacle_body_ids is None:
        body_ids = tuple(
            int(np.asarray(obs.feature_policy.body_ids, dtype=np.int64).reshape((-1,))[0])
            for obs in obs_tuple
        )
    else:
        body_ids = tuple(
            _nonnegative_int(bid, "obstacle_body_ids entry") for bid in obstacle_body_ids
        )
        if len(body_ids) != len(obs_tuple):
            raise ValueError(
                "obstacle_body_ids must have the same length as sdf_obstacles."
            )
    return obs_tuple, body_ids


class _ValidatedSoftPlantOptions(NamedTuple):
    profile_kind: XPBDSoftProfileKind
    att_side: XPBDAttachmentSide | None
    att_counterpart: UnifiedAttachmentSideState | None
    obs_tuple: tuple[SubgridSDFContactGeometry, ...]
    obs_bids: tuple[int, ...]
    policy: SDFNarrowphasePolicy
    contact_offset: float
    contact_compliance: float
    contact_friction: float
    body_id: int
    case_ndim: int
    param_case_ndim: int
    max_nodal_force: float | None
    checkpoint_mode: CheckpointedScanMode


class _SoftPlantDefaults(NamedTuple):
    initial_state: XPBDSoftState
    default_params: XPBDSoftParameters
    state_schema: ArrayPyTreeSchema
    control_schema: ArrayPyTreeSchema
    parameter_schema: ArrayPyTreeSchema
    bound_params: XPBDSoftParameters
    iso_bend_scale: float
    default_mat_id: str
    has_self_collision: bool


class _SoftPlantIdentity(NamedTuple):
    capabilities: XPBDSoftCapabilityManifest
    profile: RoboticsBackendProfile
    semantic: SemanticProvenance
    numeric: NumericRevision
    signature: ExecutableSignature
    parameters: PlantParameters
    device: str
    dtype_name: str
    plant_id: str


def _validate_soft_plant_scalars(
    contact_offset: float,
    contact_compliance: float,
    contact_friction: float,
    body_id: int,
    case_ndim: int,
    parameter_case_ndim: int,
    max_nodal_force: float | None,
    checkpoint_mode: CheckpointedScanMode,
    block_size: int | None,
    /,
) -> tuple[float, float, float, int, int, int, float | None, CheckpointedScanMode]:
    c_off = _nonnegative_float(contact_offset, "contact_offset")
    c_comp = _nonnegative_float(contact_compliance, "contact_compliance")
    c_fric = _nonnegative_float(contact_friction, "contact_friction")
    body_id_ = _nonnegative_int(body_id, "body_id")
    case_ndim_ = _nonnegative_int(case_ndim, "case_ndim")
    param_case_ndim_ = _nonnegative_int(parameter_case_ndim, "parameter_case_ndim")
    if param_case_ndim_ not in (0, case_ndim_):
        raise ValueError("parameter_case_ndim must be 0 or equal to case_ndim.")
    max_force_ = (
        None
        if max_nodal_force is None
        else _nonnegative_float(max_nodal_force, "max_nodal_force")
    )
    if max_force_ is not None and max_force_ <= 0.0:
        raise ValueError("max_nodal_force must be strictly positive or None.")
    ckpt_mode = parse(checkpoint_mode, CheckpointedScanMode, "checkpoint_mode")
    if block_size is not None and (
        isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer or None.")
    return (
        c_off,
        c_comp,
        c_fric,
        body_id_,
        case_ndim_,
        param_case_ndim_,
        max_force_,
        ckpt_mode,
    )


def _build_soft_plant_defaults(
    solver: PreparedXPBDTetrahedral | PreparedXPBDShellCloth,
    initial_positions: ArrayLike | None,
    initial_velocities: ArrayLike | None,
    attachment: PreparedUnifiedDeformableAttachment | None,
    opts: _ValidatedSoftPlantOptions,
    /,
) -> _SoftPlantDefaults:
    raw_state = solver.initial_state(
        positions=initial_positions, velocities=initial_velocities
    )
    dtype = raw_state.positions.dtype
    mult_init = (
        raw_state.multipliers
        if isinstance(raw_state, XPBDTetrahedralState)
        else jnp.zeros((0, 2), dtype=dtype)
    )
    att_count = 0 if attachment is None else attachment.attachment_count
    obs_count = len(opts.obs_tuple)
    initial_state = XPBDSoftState(
        positions=raw_state.positions,
        velocities=raw_state.velocities,
        multipliers=mult_init,
        attachment_multipliers=jnp.zeros((att_count, 3), dtype=dtype),
        obstacle_reaction_force=jnp.zeros((obs_count, 3), dtype=dtype),
        obstacle_reaction_torque=jnp.zeros((obs_count, 3), dtype=dtype),
        step_index=jnp.asarray(0, dtype=jnp.int32),
    )
    if not bool(
        np.asarray(
            jnp.all(jnp.isfinite(initial_state.positions))
            & jnp.all(jnp.isfinite(initial_state.velocities))
        )
    ):
        raise ValueError("Initial XPBD soft positions and velocities must be finite.")

    has_obs = obs_count > 0
    c_comp_arg = jnp.asarray(opts.contact_compliance, dtype=dtype) if has_obs else None
    c_fric_arg = jnp.asarray(opts.contact_friction, dtype=dtype) if has_obs else None
    if isinstance(solver, PreparedXPBDTetrahedral):
        mat_tet = solver.plan.material
        default_params = XPBDSoftParameters.from_tetrahedral_material(
            mat_tet, contact_compliance=c_comp_arg, contact_friction=c_fric_arg
        )
        iso_bend_scale = 1.0
        default_mat_id = mat_tet.material_id
        has_self_coll = False
    else:
        mat_cloth = solver.plan.material
        default_params = XPBDSoftParameters.from_cloth_material(
            mat_cloth, contact_compliance=c_comp_arg, contact_friction=c_fric_arg
        )
        if mat_cloth.is_isotropic:
            e_val = float(np.asarray(mat_cloth.young_warp))
            nu_val = float(np.asarray(mat_cloth.poisson_warp_weft))
            base_bend = e_val / (12.0 * (1.0 - nu_val * nu_val))
            iso_bend_scale = float(np.asarray(mat_cloth.bending_modulus)) / base_bend
        else:
            iso_bend_scale = 1.0
        default_mat_id = mat_cloth.material_id
        has_self_coll = bool(
            solver.plan.enable_self_collision and solver.plan.contact_thickness > 0.0
        )

    probe_shape = (1,) * opts.case_ndim
    param_probe_shape = (1,) * opts.param_case_ndim
    state_schema = ArrayPyTreeSchema.from_tree(
        _broadcast_tree(initial_state, probe_shape), case_ndim=opts.case_ndim
    )
    zero_cmd = XPBDSoftCommand(
        jnp.zeros((solver.vertex_count, 3), dtype=dtype),
        jnp.zeros((3,), dtype=dtype),
    )
    control_schema = ArrayPyTreeSchema.from_tree(
        _broadcast_tree(zero_cmd, probe_shape), case_ndim=opts.case_ndim
    )
    parameter_schema = ArrayPyTreeSchema.from_tree(
        _broadcast_tree(default_params, param_probe_shape),
        case_ndim=opts.param_case_ndim,
    )
    bound_params = (
        default_params
        if opts.param_case_ndim == 0
        else _broadcast_tree(default_params, param_probe_shape)
    )
    return _SoftPlantDefaults(
        initial_state=initial_state,
        default_params=default_params,
        state_schema=state_schema,
        control_schema=control_schema,
        parameter_schema=parameter_schema,
        bound_params=bound_params,
        iso_bend_scale=iso_bend_scale,
        default_mat_id=default_mat_id,
        has_self_collision=has_self_coll,
    )


def _build_soft_plant_capabilities(
    profile_kind: XPBDSoftProfileKind,
    skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning | None,
    element_filter: PreparedDeformableElementFilter | None,
    attachment: PreparedUnifiedDeformableAttachment | None,
    obs_count: int,
    /,
) -> XPBDSoftCapabilityManifest:
    cap_ids: list[str] = [
        (
            XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID
            if profile_kind == "tetrahedral"
            else XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID
        ),
        XPBD_SOFT_NODAL_FORCE_ACTUATION_CAPABILITY_ID,
        XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID,
        XPBD_SOFT_DIFFERENTIABLE_CAPABILITY_ID,
    ]
    if skinning is not None:
        cap_ids.append(XPBD_SOFT_SKINNING_CAPABILITY_ID)
    if element_filter is not None:
        cap_ids.append(XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID)
    if attachment is not None:
        cap_ids.append(XPBD_SOFT_UNIFIED_ATTACHMENT_CAPABILITY_ID)
    if obs_count > 0:
        cap_ids.append(XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID)
    return XPBDSoftCapabilityManifest(cap_ids, profile_kind)


def _build_soft_plant_signature(
    solver: PreparedXPBDTetrahedral | PreparedXPBDShellCloth,
    defaults: _SoftPlantDefaults,
    capabilities: XPBDSoftCapabilityManifest,
    opts: _ValidatedSoftPlantOptions,
    att_count: int,
    device: str,
    dtype_name: str,
    /,
) -> ExecutableSignature:
    schemas = (
        ("state", defaults.state_schema),
        ("control", defaults.control_schema),
        ("parameter", defaults.parameter_schema),
    )
    shapes = tuple(
        (f"{prefix}:{leaf.path}", leaf.shape)
        for prefix, schema in schemas
        for leaf in schema.leaves
    )
    dtypes = tuple(
        (f"{prefix}:{leaf.path}", leaf.dtype)
        for prefix, schema in schemas
        for leaf in schema.leaves
    )
    return ExecutableSignature(
        shapes=shapes,
        dtypes=dtypes,
        space_ids={
            "state": defaults.state_schema.schema_id,
            "control": defaults.control_schema.schema_id,
            "parameters": defaults.parameter_schema.schema_id,
        },
        topology_ids={"solver": solver.prepared_id},
        capacities={
            "vertices": solver.vertex_count,
            "substeps": solver.plan.substeps,
            "solver_iterations": solver.plan.solver_iterations,
            "sdf_obstacles": len(opts.obs_tuple),
            "attachments": att_count,
        },
        algorithm_facts={
            "profile_kind": opts.profile_kind,
            "capabilities": capabilities.capability_ids,
            "checkpoint_mode": opts.checkpoint_mode,
        },
        backend_facts={
            "backend": XPBD_SOFT_BACKEND_ID,
            "device": device,
            "dtype": dtype_name,
        },
    )


def _build_soft_plant_identity(
    solver: PreparedXPBDTetrahedral | PreparedXPBDShellCloth,
    skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning | None,
    element_filter: PreparedDeformableElementFilter | None,
    attachment: PreparedUnifiedDeformableAttachment | None,
    collide_skinned_surface: bool,
    reject_inverted_elements: bool,
    opts: _ValidatedSoftPlantOptions,
    defaults: _SoftPlantDefaults,
    /,
) -> _SoftPlantIdentity:
    obs_count = len(opts.obs_tuple)
    att_count = 0 if attachment is None else attachment.attachment_count
    capabilities = _build_soft_plant_capabilities(
        opts.profile_kind, skinning, element_filter, attachment, obs_count
    )
    device = next(iter(defaults.initial_state.positions.devices())).platform
    dtype_name = np.dtype(defaults.initial_state.positions.dtype).name
    profile = _build_xpbd_backend_profile(
        opts.profile_kind,
        device,
        dtype_name,
        has_sdf_contact=obs_count > 0,
        has_self_collision=defaults.has_self_collision,
        has_element_filter=element_filter is not None,
    )
    semantic = SemanticProvenance(
        {
            "kind": "xpbd-soft-plant",
            "profile_kind": opts.profile_kind,
            "solver_id": solver.prepared_id,
            "solver_capability": solver.capability_id,
            "skinning_id": None if skinning is None else skinning.prepared_id,
            "element_filter_id": (
                None if element_filter is None else element_filter.prepared_id
            ),
            "attachment_id": None if attachment is None else attachment.prepared_id,
            "attachment_deformable_side": opts.att_side,
            "sdf_obstacle_ids": [obs.geometry_id for obs in opts.obs_tuple],
            "obstacle_body_ids": list(opts.obs_bids),
            "sdf_policy_id": opts.policy.policy_id,
            "collide_skinned_surface": collide_skinned_surface,
            "body_id": opts.body_id,
            "case_ndim": opts.case_ndim,
            "parameter_case_ndim": opts.param_case_ndim,
            "reject_inverted_elements": reject_inverted_elements,
            "capability_manifest_id": capabilities.manifest_id,
        }
    )
    numeric = NumericRevision(
        semantic,
        {
            "initial_state": defaults.initial_state,
            "default_parameters": defaults.default_params,
            "contact_offset": float(opts.contact_offset).hex(),
            "max_nodal_force": (
                None
                if opts.max_nodal_force is None
                else float(opts.max_nodal_force).hex()
            ),
        },
    )
    signature = _build_soft_plant_signature(
        solver, defaults, capabilities, opts, att_count, device, dtype_name
    )
    parameters = PlantParameters(
        defaults.bound_params, defaults.parameter_schema.schema_id, numeric
    )
    plant_id = canonical_fingerprint(
        {
            "kind": "xpbd-soft-plant",
            "semantic": semantic.semantic_id,
            "numeric": numeric.revision_id,
            "execution": signature.signature_id,
        }
    )
    return _SoftPlantIdentity(
        capabilities=capabilities,
        profile=profile,
        semantic=semantic,
        numeric=numeric,
        signature=signature,
        parameters=parameters,
        device=device,
        dtype_name=dtype_name,
        plant_id=plant_id,
    )


@final
class XPBDSoftPlant(AbstractDiscretePlant, NonTrainableState):
    """Atomic, differentiable, ``vmap``-batchable XPBD tetrahedral or shell-cloth plant."""

    solver: PreparedXPBDTetrahedral | PreparedXPBDShellCloth
    skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning | None
    element_filter: PreparedDeformableElementFilter | None
    attachment: PreparedUnifiedDeformableAttachment | None
    attachment_counterpart_state: UnifiedAttachmentSideState | None
    sdf_obstacles: tuple[SubgridSDFContactGeometry, ...]
    sdf_contact_policy: SDFNarrowphasePolicy
    initial_state: XPBDSoftState
    default_parameters: XPBDSoftParameters
    parameters: PlantParameters
    capabilities: XPBDSoftCapabilityManifest
    profile: RoboticsBackendProfile
    state_schema: ArrayPyTreeSchema = fixed_field()
    control_schema: ArrayPyTreeSchema = fixed_field()
    parameter_schema: ArrayPyTreeSchema = fixed_field()
    reset_fallback: XPBDSoftState
    semantic_provenance: SemanticProvenance = fixed_field()
    numeric_revision: NumericRevision = fixed_field()
    execution_signature: ExecutableSignature = fixed_field()
    require_finite_state: bool = eqx.field(static=True)
    require_finite_controls: bool = eqx.field(static=True)
    require_finite_parameters: bool = eqx.field(static=True)
    profile_kind: XPBDSoftProfileKind = eqx.field(static=True)
    attachment_deformable_side: XPBDAttachmentSide | None = eqx.field(static=True)
    obstacle_body_ids: tuple[int, ...] = eqx.field(static=True)
    contact_offset: float = eqx.field(static=True)
    collide_skinned_surface: bool = eqx.field(static=True)
    body_id: int = eqx.field(static=True)
    case_ndim: int = eqx.field(static=True)
    parameter_case_ndim: int = eqx.field(static=True)
    reject_inverted_elements: bool = eqx.field(static=True)
    max_nodal_force: float | None = eqx.field(static=True)
    checkpoint_mode: CheckpointedScanMode = eqx.field(static=True)
    block_size: int | None = eqx.field(static=True)
    isotropic_bending_scale: float = eqx.field(static=True)
    default_material_id: str = eqx.field(static=True)
    device: str = eqx.field(static=True)
    dtype_name: str = eqx.field(static=True)
    plant_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        solver: PreparedXPBDTetrahedral | PreparedXPBDShellCloth,
        /,
        *,
        initial_positions: ArrayLike | None = None,
        initial_velocities: ArrayLike | None = None,
        skinning: PreparedTetrahedralSkinning | PreparedSurfaceSkinning | None = None,
        element_filter: PreparedDeformableElementFilter | None = None,
        attachment: PreparedUnifiedDeformableAttachment | None = None,
        attachment_deformable_side: XPBDAttachmentSide | None = None,
        attachment_counterpart_state: UnifiedAttachmentSideState | None = None,
        sdf_obstacles: Sequence[SubgridSDFContactGeometry] = (),
        obstacle_body_ids: Sequence[int] | None = None,
        sdf_contact_policy: SDFNarrowphasePolicy | None = None,
        contact_offset: float = 0.0,
        contact_compliance: float = 0.0,
        contact_friction: float = 0.0,
        collide_skinned_surface: bool = False,
        body_id: int = 0,
        case_ndim: int = 0,
        parameter_case_ndim: int = 0,
        reject_inverted_elements: bool = False,
        max_nodal_force: float | None = None,
        checkpoint_mode: CheckpointedScanMode = "full",
        block_size: int | None = None,
    ) -> None:
        is_tet = isinstance(solver, PreparedXPBDTetrahedral)
        profile_kind: XPBDSoftProfileKind = "tetrahedral" if is_tet else "shell-cloth"
        if skinning is not None and skinning.sim_vertex_count != solver.vertex_count:
            raise ValueError(
                f"skinning sim_vertex_count ({skinning.sim_vertex_count}) does not "
                f"match solver vertex_count ({solver.vertex_count})."
            )
        if not isinstance(collide_skinned_surface, bool):
            raise TypeError("collide_skinned_surface must be a bool.")
        if collide_skinned_surface and skinning is None:
            raise ValueError("collide_skinned_surface=True requires skinning.")
        if not isinstance(reject_inverted_elements, bool):
            raise TypeError("reject_inverted_elements must be a bool.")

        att_side, att_counterpart = _resolve_attachment_config(
            attachment,
            attachment_deformable_side,
            attachment_counterpart_state,
            solver.vertex_count,
        )
        obs_tuple, obs_bids = _resolve_sdf_obstacles(sdf_obstacles, obstacle_body_ids)
        (
            c_off,
            c_comp,
            c_fric,
            body_id_,
            case_ndim_,
            param_case_ndim_,
            max_force_,
            ckpt_mode,
        ) = _validate_soft_plant_scalars(
            contact_offset,
            contact_compliance,
            contact_friction,
            body_id,
            case_ndim,
            parameter_case_ndim,
            max_nodal_force,
            checkpoint_mode,
            block_size,
        )
        policy = (
            SDFNarrowphasePolicy(contact_distance=c_off)
            if sdf_contact_policy is None
            else sdf_contact_policy
        )
        opts = _ValidatedSoftPlantOptions(
            profile_kind=profile_kind,
            att_side=att_side,
            att_counterpart=att_counterpart,
            obs_tuple=obs_tuple,
            obs_bids=obs_bids,
            policy=policy,
            contact_offset=c_off,
            contact_compliance=c_comp,
            contact_friction=c_fric,
            body_id=body_id_,
            case_ndim=case_ndim_,
            param_case_ndim=param_case_ndim_,
            max_nodal_force=max_force_,
            checkpoint_mode=ckpt_mode,
        )
        defaults = _build_soft_plant_defaults(
            solver, initial_positions, initial_velocities, attachment, opts
        )
        identity = _build_soft_plant_identity(
            solver,
            skinning,
            element_filter,
            attachment,
            collide_skinned_surface,
            reject_inverted_elements,
            opts,
            defaults,
        )

        self.solver = solver
        self.skinning = skinning
        self.element_filter = element_filter
        self.attachment = attachment
        self.attachment_counterpart_state = opts.att_counterpart
        self.sdf_obstacles = opts.obs_tuple
        self.sdf_contact_policy = opts.policy
        self.initial_state = defaults.initial_state
        self.default_parameters = defaults.default_params
        self.parameters = identity.parameters
        self.capabilities = identity.capabilities
        self.profile = identity.profile
        self.state_schema = defaults.state_schema
        self.control_schema = defaults.control_schema
        self.parameter_schema = defaults.parameter_schema
        self.reset_fallback = defaults.initial_state
        self.semantic_provenance = identity.semantic
        self.numeric_revision = identity.numeric
        self.execution_signature = identity.signature
        self.require_finite_state = True
        self.require_finite_controls = True
        self.require_finite_parameters = True
        self.profile_kind = opts.profile_kind
        self.attachment_deformable_side = opts.att_side
        self.obstacle_body_ids = opts.obs_bids
        self.contact_offset = opts.contact_offset
        self.collide_skinned_surface = collide_skinned_surface
        self.body_id = opts.body_id
        self.case_ndim = opts.case_ndim
        self.parameter_case_ndim = opts.param_case_ndim
        self.reject_inverted_elements = reject_inverted_elements
        self.max_nodal_force = opts.max_nodal_force
        self.checkpoint_mode = opts.checkpoint_mode
        self.block_size = block_size
        self.isotropic_bending_scale = defaults.iso_bend_scale
        self.default_material_id = defaults.default_mat_id
        self.device = identity.device
        self.dtype_name = identity.dtype_name
        self.plant_id = identity.plant_id

    @property
    def vertex_count(self) -> int:
        return self.solver.vertex_count

    @property
    def dtype(self) -> jnp.dtype:
        return self.initial_state.positions.dtype

    def zero_command(self, *, case_shape: Sequence[int] = ()) -> XPBDSoftCommand:
        """Return a zero-force, zero-acceleration command matching this plant."""
        shape = tuple(int(s) for s in case_shape)
        if len(shape) != self.case_ndim:
            raise ValueError(
                f"case_shape must have length {self.case_ndim}; got {shape}."
            )
        return XPBDSoftCommand(
            jnp.zeros(shape + (self.vertex_count, 3), dtype=self.dtype),
            jnp.zeros(shape + (3,), dtype=self.dtype),
        )

    def command(
        self,
        *,
        nodal_forces: ArrayLike | None = None,
        external_acceleration: ArrayLike | None = None,
        case_shape: Sequence[int] = (),
    ) -> XPBDSoftCommand:
        """Build a schema-compatible ``XPBDSoftCommand`` with explicit dtype casting."""
        shape = tuple(int(s) for s in case_shape)
        if len(shape) != self.case_ndim:
            raise ValueError(
                f"case_shape must have length {self.case_ndim}; got {shape}."
            )
        forces = (
            jnp.zeros(shape + (self.vertex_count, 3), dtype=self.dtype)
            if nodal_forces is None
            else jnp.broadcast_to(
                jnp.asarray(nodal_forces, dtype=self.dtype),
                shape + (self.vertex_count, 3),
            )
        )
        accel = (
            jnp.zeros(shape + (3,), dtype=self.dtype)
            if external_acceleration is None
            else jnp.broadcast_to(
                jnp.asarray(external_acceleration, dtype=self.dtype),
                shape + (3,),
            )
        )
        cmd = XPBDSoftCommand(forces, accel)
        self.control_schema.validate(cmd)
        return cmd

    def command_from_skinned_forces(
        self,
        skinned_forces: ArrayLike,
        /,
        *,
        sim_positions: ArrayLike | None = None,
        external_acceleration: ArrayLike | None = None,
    ) -> XPBDSoftCommand:
        """Pull skinned nodal forces back to simulation vertices via exact duality."""
        if self.skinning is None:
            raise ValueError(
                "command_from_skinned_forces requires skinning to be configured."
            )
        if self.case_ndim != 0:
            raise ValueError(
                "command_from_skinned_forces supports unbatched (case_ndim=0) plants."
            )
        forces_arr = jnp.asarray(skinned_forces, dtype=self.dtype)
        nodal = pullback_skinned_forces(
            self.skinning, forces_arr, sim_positions=sim_positions
        ).astype(self.dtype)
        return self.command(
            nodal_forces=nodal, external_acceleration=external_acceleration
        )

    def bind_parameters(
        self, values: XPBDSoftParameters | None = None, /
    ) -> PlantParameters:
        """Bind dynamic ``XPBDSoftParameters`` to this plant's schema and revision."""
        resolved = self.default_parameters if values is None else values
        if not isinstance(resolved, XPBDSoftParameters):
            raise TypeError("values must be XPBDSoftParameters or None.")
        self.parameter_schema.validate(resolved)
        return PlantParameters(
            resolved, self.parameter_schema.schema_id, self.numeric_revision
        )

    def parameters_with(
        self,
        /,
        *,
        young_modulus: ArrayLike | None = None,
        poisson_ratio: ArrayLike | None = None,
        density: ArrayLike | None = None,
        damping: ArrayLike | None = None,
        linear_damping: ArrayLike | None = None,
        contact_compliance: ArrayLike | None = None,
        contact_friction: ArrayLike | None = None,
    ) -> PlantParameters:
        """Return differentiable ``PlantParameters`` overriding selected scalar leaves."""
        base = self.parameters.values
        dtype = self.dtype

        def _upd(old: Array | None, new: ArrayLike | None, name: str) -> Array | None:
            if new is None:
                return old
            if old is None:
                raise ValueError(
                    f"Parameter {name!r} is not part of this plant's parameter schema."
                )
            return jnp.broadcast_to(jnp.asarray(new, dtype=dtype), old.shape)

        updated = XPBDSoftParameters(
            young_modulus=base.young_modulus
            if young_modulus is None
            else jnp.broadcast_to(
                jnp.asarray(young_modulus, dtype=dtype), base.young_modulus.shape
            ),
            poisson_ratio=base.poisson_ratio
            if poisson_ratio is None
            else jnp.broadcast_to(
                jnp.asarray(poisson_ratio, dtype=dtype), base.poisson_ratio.shape
            ),
            density=base.density
            if density is None
            else jnp.broadcast_to(jnp.asarray(density, dtype=dtype), base.density.shape),
            damping=base.damping
            if damping is None
            else jnp.broadcast_to(jnp.asarray(damping, dtype=dtype), base.damping.shape),
            linear_damping=base.linear_damping
            if linear_damping is None
            else jnp.broadcast_to(
                jnp.asarray(linear_damping, dtype=dtype), base.linear_damping.shape
            ),
            young_weft=base.young_weft,
            shear_modulus=base.shear_modulus,
            thickness=base.thickness,
            bending_modulus=base.bending_modulus,
            bending_damping=base.bending_damping,
            contact_compliance=_upd(
                base.contact_compliance, contact_compliance, "contact_compliance"
            ),
            contact_friction=_upd(
                base.contact_friction, contact_friction, "contact_friction"
            ),
        )
        return self.bind_parameters(updated)

    def require_capabilities(
        self, capability_ids: Sequence[str], /
    ) -> XPBDSoftCapabilityManifest:
        return self.capabilities.require(capability_ids)

    def _observe_single_case(
        self,
        payload: XPBDSoftState,
        masses: Array,
        /,
    ) -> XPBDSoftObservation:
        dtype = payload.positions.dtype
        m = masses.astype(dtype)
        m_total = jnp.maximum(jnp.sum(m), jnp.asarray(1.0e-30, dtype=dtype))
        com = jnp.sum(m[:, None] * payload.positions, axis=0) / m_total
        lin_mom = jnp.sum(m[:, None] * payload.velocities, axis=0)
        skinned = (
            None
            if self.skinning is None
            else evaluate_skinned_positions(self.skinning, payload.positions)
        )
        finite = (
            jnp.all(jnp.isfinite(payload.positions))
            & jnp.all(jnp.isfinite(payload.velocities))
            & jnp.all(jnp.isfinite(payload.obstacle_reaction_force))
            & jnp.all(jnp.isfinite(payload.obstacle_reaction_torque))
            & (
                jnp.asarray(True, dtype=jnp.bool_)
                if skinned is None
                else jnp.all(jnp.isfinite(skinned))
            )
        )
        status = jnp.where(
            finite,
            jnp.asarray(int(RoboticsOperationStatus.SUCCESS), dtype=jnp.int32),
            jnp.asarray(int(RoboticsOperationStatus.NONFINITE), dtype=jnp.int32),
        )
        return XPBDSoftObservation(
            positions=payload.positions,
            velocities=payload.velocities,
            center_of_mass=com,
            linear_momentum=lin_mom,
            skinned_positions=skinned,
            obstacle_reaction_force=payload.obstacle_reaction_force,
            obstacle_reaction_torque=payload.obstacle_reaction_torque,
            finite=finite,
            successful=finite,
            status=status,
        )

    def _runtime_payload(
        self, state: PlantRuntimeState, /
    ) -> tuple[XPBDSoftState, tuple[int, ...]]:
        observed = (
            state.semantic_provenance_id,
            state.numeric_revision_id,
            state.state_schema_id,
            state.execution_signature_id,
        )
        expected = (
            self.semantic_provenance.semantic_id,
            self.numeric_revision.revision_id,
            self.state_schema.schema_id,
            self.execution_signature.signature_id,
        )
        if observed != expected:
            raise ValueError("Runtime state belongs to a different XPBDSoftPlant.")
        if not isinstance(state.payload, XPBDSoftState):
            raise TypeError("XPBDSoftPlant payload must be XPBDSoftState.")
        case_shape = self.state_schema.validate(state.payload)
        return state.payload, case_shape

    @checked
    def observe(self, state: PlantRuntimeState, /) -> XPBDSoftObservation:
        """Observe current vertex kinematics, skinned mesh, and reaction wrenches."""
        payload, case_shape = self._runtime_payload(state)
        masses, _ = self.solver.nodal_masses()
        return _apply_casewise(
            lambda p: self._observe_single_case(p, masses),
            case_shape,
            payload,
        )

    def evaluate_skinned_positions(
        self, state_or_positions: PlantRuntimeState | ArrayLike, /
    ) -> Array:
        """Evaluate skinned vertex coordinates from a runtime state or position array."""
        if self.skinning is None:
            raise ValueError("No skinning operator is bound to this XPBDSoftPlant.")
        if isinstance(state_or_positions, PlantRuntimeState):
            payload, case_shape = self._runtime_payload(state_or_positions)
            skin = self.skinning
            return _apply_casewise(
                lambda p: evaluate_skinned_positions(skin, p),
                case_shape,
                payload.positions,
            )
        return evaluate_skinned_positions(self.skinning, state_or_positions)

    def _contact_params(
        self, params: XPBDSoftParameters, dtype: jnp.dtype, /
    ) -> tuple[Array, Array, Array]:
        zero = jnp.asarray(0.0, dtype=dtype)
        c_comp = (
            zero
            if params.contact_compliance is None
            else params.contact_compliance.astype(dtype)
        )
        c_fric = (
            zero
            if params.contact_friction is None
            else params.contact_friction.astype(dtype)
        )
        valid = (
            jnp.isfinite(c_comp)
            & jnp.isfinite(c_fric)
            & (c_comp >= zero)
            & (c_fric >= zero)
        )
        return jnp.where(valid, c_comp, zero), jnp.where(valid, c_fric, zero), valid

    def _sdf_contact_config(
        self,
        dt_sub: Array,
        c_comp: Array,
        c_fric: Array,
        dtype: jnp.dtype,
        /,
    ) -> _SDFContactConfig:
        return _SDFContactConfig(
            obstacles=self.sdf_obstacles,
            obstacle_body_ids=self.obstacle_body_ids,
            body_id=self.body_id,
            dt_sub=dt_sub,
            contact_offset=jnp.asarray(self.contact_offset, dtype=dtype),
            contact_compliance=c_comp,
            contact_friction=c_fric,
            sdf_policy=self.sdf_contact_policy,
            element_filter=self.element_filter,
            skinning=self.skinning,
            collide_skinned_surface=self.collide_skinned_surface,
        )

    def _sdf_query_count(self) -> int:
        if self.collide_skinned_surface and self.skinning is not None:
            return self.skinning.skinned_vertex_count
        return self.solver.vertex_count

    def _maybe_init_attachment_carry(
        self,
        p_pred: Array,
        v_pred: Array,
        inv_mass: Array,
        mobile: Array,
        att_init: Array,
        dt_sub: Array,
        /,
    ) -> UnifiedAttachmentProjectionResult | None:
        if (
            self.attachment is None
            or self.attachment_deformable_side is None
            or self.attachment_counterpart_state is None
        ):
            return None
        return _init_attachment_projection_carry(
            p_pred,
            v_pred,
            inv_mass,
            mobile,
            att_init,
            dt_sub,
            self.attachment,
            self.attachment_deformable_side,
            self.attachment_counterpart_state,
        )

    def _apply_internal_attachment_iter(
        self,
        p_c: Array,
        v_est: Array,
        inv_mass: Array,
        mobile: Array,
        att_i: Array,
        dt_sub: Array,
        proj_acc: UnifiedAttachmentProjectionResult | None,
        /,
    ) -> tuple[Array, Array, UnifiedAttachmentProjectionResult | None]:
        if (
            self.attachment is None
            or self.attachment_deformable_side is None
            or self.attachment_counterpart_state is None
            or proj_acc is None
        ):
            return p_c, att_i, proj_acc
        p_next, att_next, proj_k = _project_internal_attachment(
            p_c,
            v_est,
            inv_mass,
            mobile,
            att_i,
            dt_sub,
            self.attachment,
            self.attachment_deformable_side,
            self.attachment_counterpart_state,
        )
        return p_next, att_next, _accumulate_attachment_projection(proj_acc, proj_k)

    def _tet_iteration_step(
        self,
        solver: PreparedXPBDTetrahedral,
        inner: tuple[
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
            UnifiedAttachmentProjectionResult | None,
        ],
        p_start: Array,
        masses: Array,
        inv_mass: Array,
        mobile: Array,
        mat: XPBDTetrahedralMaterial,
        sdf_config: _SDFContactConfig,
        /,
    ) -> tuple[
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
        UnifiedAttachmentProjectionResult | None,
    ]:
        (
            p_i,
            v_i,
            l_i,
            tau_i,
            att_i,
            ln_i,
            lt_i,
            rf_acc,
            rt_acc,
            hits_acc,
            pen_acc,
            _prev_res,
            proj_acc,
        ) = inner
        dtype = p_start.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        dt_sub = sdf_config.dt_sub
        solve_fn = (
            solver._solve_conforming_iteration
            if solver.plan.topology == "conforming-tet"
            else solver._solve_hex_iteration
        )
        p_e, v_e, l_e, tau_e, res_e = solve_fn(
            p_i,
            v_i,
            inv_mass,
            l_i,
            tau_i,
            dt_sub,
            mat.young_modulus.astype(dtype),
            mat.poisson_ratio.astype(dtype),
            mat.rayleigh_damping.astype(dtype),
            mat.constitutive,
        )
        p_c, ln_next, lt_next, rf_k, rt_k, hits_k, pen_k = _project_all_sdf_obstacles(
            p_e, p_start, masses, inv_mass, mobile, ln_i, lt_i, sdf_config
        )
        p_c, att_next, proj_next = self._apply_internal_attachment_iter(
            p_c, v_e, inv_mass, mobile, att_i, dt_sub, proj_acc
        )
        p_c = jnp.where(mobile, p_c, p_start)
        v_c = jnp.where(mobile, (p_c - p_start) / dt_sub, zero)
        return (
            p_c,
            v_c,
            l_e,
            tau_e,
            att_next,
            ln_next,
            lt_next,
            rf_acc + rf_k,
            rt_acc + rt_k,
            hits_acc + hits_k,
            jnp.maximum(pen_acc, pen_k),
            res_e,
            proj_next,
        )

    def _tet_substep(
        self,
        solver: PreparedXPBDTetrahedral,
        p_start: Array,
        v_start: Array,
        masses: Array,
        inv_mass: Array,
        ext_accel: Array,
        ext_forces: Array,
        mat: XPBDTetrahedralMaterial,
        sdf_config: _SDFContactConfig,
        /,
    ) -> tuple[
        tuple[Array, Array],
        tuple[
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            UnifiedAttachmentProjectionResult | None,
        ],
    ]:
        dtype = p_start.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        dt_sub = sdf_config.dt_sub
        mobile = (~solver.fixed_mask)[:, None]
        accel = ext_accel + inv_mass[:, None] * ext_forces
        damp_factor = jnp.maximum(one - mat.linear_damping.astype(dtype) * dt_sub, zero)
        v_pred = jnp.where(mobile, v_start * damp_factor + dt_sub * accel, zero)
        p_pred = p_start + dt_sub * v_pred

        obs_count = len(self.sdf_obstacles)
        q_count = self._sdf_query_count()
        att_count = 0 if self.attachment is None else self.attachment.attachment_count
        att_init = jnp.zeros((att_count, 3), dtype=dtype)
        att_proj_init = self._maybe_init_attachment_carry(
            p_pred, v_pred, inv_mass, mobile, att_init, dt_sub
        )
        init_carry = (
            p_pred,
            v_pred,
            jnp.zeros((solver.tet_count, 2), dtype=dtype),
            jnp.zeros((solver.tet_count, 3, 3), dtype=dtype),
            att_init,
            jnp.zeros((obs_count, q_count), dtype=dtype),
            jnp.zeros((obs_count, q_count), dtype=dtype),
            jnp.zeros((obs_count, 3), dtype=dtype),
            jnp.zeros((obs_count, 3), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            zero,
            zero,
            att_proj_init,
        )
        (
            p_new,
            _,
            lams_final,
            _,
            att_final,
            _,
            _,
            rf_sub,
            rt_sub,
            hits_sub,
            pen_sub,
            max_res,
            att_proj_sub,
        ) = jax.lax.fori_loop(
            0,
            solver.plan.solver_iterations,
            lambda _, inner: self._tet_iteration_step(
                solver, inner, p_start, masses, inv_mass, mobile, mat, sdf_config
            ),
            init_carry,
        )
        p_new = jnp.where(mobile, p_new, p_start)
        v_pos = jnp.where(mobile, (p_new - p_start) / dt_sub, zero)
        match solver.plan.velocity_averaging:
            case "none":
                v_new = v_pos
            case "linear-blend":
                v_new = jnp.where(
                    mobile,
                    _linear_blend_velocity_averaging(
                        v_pos, v_pred, solver.plan.solver_iterations
                    ),
                    zero,
                )
            case _ as unreachable:
                assert_never(unreachable)
        return (p_new, v_new), (
            lams_final,
            att_final,
            rf_sub,
            rt_sub,
            hits_sub,
            pen_sub,
            max_res,
            att_proj_sub,
        )

    def _step_tet_case(
        self,
        solver: PreparedXPBDTetrahedral,
        source: XPBDSoftState,
        command: XPBDSoftCommand,
        params: XPBDSoftParameters,
        dt: Array,
        /,
    ) -> tuple[
        XPBDSoftState,
        XPBDDeformableEvidence,
        Array,
        Array,
        UnifiedAttachmentProjectionResult | None,
        Array,
        Array,
    ]:
        dtype = source.positions.dtype
        mat, mat_valid = _eval_tet_material(
            params, solver.plan.material, self.default_material_id, dtype
        )
        c_comp, c_fric, contact_valid = self._contact_params(params, dtype)
        params_valid = mat_valid & contact_valid

        masses, inv_mass = solver.nodal_masses(material=mat)
        masses = masses.astype(dtype)
        inv_mass = inv_mass.astype(dtype)
        ext_accel = jnp.broadcast_to(
            command.external_acceleration.astype(dtype)[None, :], (solver.vertex_count, 3)
        )
        ext_forces = command.nodal_forces.astype(dtype)
        dt_sub = dt.astype(dtype) / jnp.asarray(solver.plan.substeps, dtype=dtype)
        sdf_config = self._sdf_contact_config(dt_sub, c_comp, c_fric, dtype)

        xs = jnp.arange(solver.plan.substeps, dtype=jnp.int32)
        (
            (pos_final, vel_final),
            (
                lams_hist,
                att_hist,
                rf_hist,
                rt_hist,
                hits_hist,
                pen_hist,
                res_hist,
                att_proj_hist,
            ),
        ) = checkpointed_scan(
            lambda carry, _: self._tet_substep(
                solver,
                carry[0],
                carry[1],
                masses,
                inv_mass,
                ext_accel,
                ext_forces,
                mat,
                sdf_config,
            ),
            (source.positions, source.velocities),
            xs,
            length=solver.plan.substeps,
            mode=self.checkpoint_mode,
            block_size=self.block_size,
        )

        att_proj: UnifiedAttachmentProjectionResult | None = (
            None
            if att_proj_hist is None
            else jax.tree_util.tree_map(lambda a: a[-1], att_proj_hist)
        )
        kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            masses * jnp.sum(vel_final * vel_final, axis=-1)
        )
        potential, min_det, inverted = _evaluate_tet_energy_and_det(
            pos_final,
            solver.tetrahedra,
            solver.rest_shape_inverse.astype(dtype),
            solver.rest_volume.astype(dtype),
            mat.young_modulus.astype(dtype),
            mat.poisson_ratio.astype(dtype),
            mat.constitutive,
        )
        xpbd_ev = _build_xpbd_evidence(
            solver.capability_id,
            solver.prepared_id,
            solver.plan.substeps,
            solver.plan.solver_iterations,
            jnp.max(res_hist),
            min_det,
            inverted,
            kinetic,
            potential,
            pos_final,
            vel_final,
        )
        candidate = XPBDSoftState(
            positions=pos_final,
            velocities=vel_final,
            multipliers=lams_hist[-1],
            attachment_multipliers=att_hist[-1],
            obstacle_reaction_force=jnp.mean(rf_hist, axis=0),
            obstacle_reaction_torque=jnp.mean(rt_hist, axis=0),
            step_index=source.step_index + jnp.asarray(1, dtype=jnp.int32),
        )
        return (
            candidate,
            xpbd_ev,
            jnp.sum(hits_hist, dtype=jnp.int32),
            jnp.max(pen_hist),
            att_proj,
            masses,
            params_valid,
        )

    def _cloth_iteration_step(
        self,
        solver: PreparedXPBDShellCloth,
        inner: tuple[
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
            UnifiedAttachmentProjectionResult | None,
        ],
        p_start: Array,
        masses: Array,
        inv_mass: Array,
        mobile: Array,
        compliance_mat: Array,
        thickness: Array,
        bending_rigidity: Array,
        sdf_config: _SDFContactConfig,
        /,
    ) -> tuple[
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
        UnifiedAttachmentProjectionResult | None,
    ]:
        (
            p_i,
            m_l,
            h_l,
            att_i,
            ln_i,
            lt_i,
            rf_acc,
            rt_acc,
            hits_acc,
            pen_acc,
            _prev_res,
            proj_acc,
        ) = inner
        dtype = p_start.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        dt_sub = sdf_config.dt_sub
        p_e, m_next, h_next, res_i = solver._solve_cloth_iteration(
            p_i,
            inv_mass,
            m_l,
            h_l,
            dt_sub,
            compliance_mat,
            thickness,
            bending_rigidity,
        )
        if solver.plan.enable_self_collision and solver.plan.contact_thickness > 0.0:
            p_e, _self_hits = project_cloth_self_collisions(
                solver,
                p_e,
                inv_mass,
                jnp.asarray(solver.plan.contact_thickness, dtype=dtype),
                element_filter=self.element_filter,
                body_id=self.body_id,
            )
        p_c, ln_next, lt_next, rf_k, rt_k, hits_k, pen_k = _project_all_sdf_obstacles(
            p_e, p_start, masses, inv_mass, mobile, ln_i, lt_i, sdf_config
        )
        v_est = jnp.where(mobile, (p_c - p_start) / dt_sub, zero)
        p_c, att_next, proj_next = self._apply_internal_attachment_iter(
            p_c, v_est, inv_mass, mobile, att_i, dt_sub, proj_acc
        )
        p_c = jnp.where(mobile, p_c, p_start)
        return (
            p_c,
            m_next,
            h_next,
            att_next,
            ln_next,
            lt_next,
            rf_acc + rf_k,
            rt_acc + rt_k,
            hits_acc + hits_k,
            jnp.maximum(pen_acc, pen_k),
            res_i,
            proj_next,
        )

    def _cloth_substep(
        self,
        solver: PreparedXPBDShellCloth,
        p_start: Array,
        v_start: Array,
        masses: Array,
        inv_mass: Array,
        ext_accel: Array,
        ext_forces: Array,
        mat: XPBDShellClothMaterial,
        compliance_mat: Array,
        sdf_config: _SDFContactConfig,
        /,
    ) -> tuple[
        tuple[Array, Array],
        tuple[
            Array,
            Array,
            Array,
            Array,
            Array,
            Array,
            UnifiedAttachmentProjectionResult | None,
        ],
    ]:
        dtype = p_start.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        dt_sub = sdf_config.dt_sub
        mobile = (~solver.fixed_mask)[:, None]
        thickness = mat.thickness.astype(dtype)
        bending_rigidity = mat.bending_modulus.astype(dtype) * (thickness**3)
        accel = ext_accel + inv_mass[:, None] * ext_forces
        damp = jnp.maximum(one - mat.linear_damping.astype(dtype) * dt_sub, zero)
        v_pred = jnp.where(mobile, v_start * damp + dt_sub * accel, zero)
        p_pred = p_start + dt_sub * v_pred

        obs_count = len(self.sdf_obstacles)
        q_count = self._sdf_query_count()
        att_count = 0 if self.attachment is None else self.attachment.attachment_count
        att_init = jnp.zeros((att_count, 3), dtype=dtype)
        att_proj_init = self._maybe_init_attachment_carry(
            p_pred, v_pred, inv_mass, mobile, att_init, dt_sub
        )
        init_carry = (
            p_pred,
            jnp.zeros((solver.triangle_count, 3), dtype=dtype),
            jnp.zeros((solver.hinge_count,), dtype=dtype),
            att_init,
            jnp.zeros((obs_count, q_count), dtype=dtype),
            jnp.zeros((obs_count, q_count), dtype=dtype),
            jnp.zeros((obs_count, 3), dtype=dtype),
            jnp.zeros((obs_count, 3), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            zero,
            zero,
            att_proj_init,
        )
        (
            p_new,
            _,
            _,
            att_final,
            _,
            _,
            rf_sub,
            rt_sub,
            hits_sub,
            pen_sub,
            max_res,
            att_proj_sub,
        ) = jax.lax.fori_loop(
            0,
            solver.plan.solver_iterations,
            lambda _, inner: self._cloth_iteration_step(
                solver,
                inner,
                p_start,
                masses,
                inv_mass,
                mobile,
                compliance_mat,
                thickness,
                bending_rigidity,
                sdf_config,
            ),
            init_carry,
        )
        p_new = jnp.where(mobile, p_new, p_start)
        v_new = jnp.where(mobile, (p_new - p_start) / dt_sub, zero)
        v_new = _in_plane_momentum_conserving_damping(
            p_new,
            v_new,
            masses,
            inv_mass,
            solver.fixed_mask,
            solver.triangles,
            mat.in_plane_damping.astype(dtype),
            dt_sub,
        )
        v_new = _hinge_momentum_conserving_damping(
            p_new,
            v_new,
            inv_mass,
            solver.hinge_stencils,
            mat.bending_damping.astype(dtype),
            dt_sub,
        )
        return (p_new, v_new), (
            att_final,
            rf_sub,
            rt_sub,
            hits_sub,
            pen_sub,
            max_res,
            att_proj_sub,
        )

    def _step_cloth_case(
        self,
        solver: PreparedXPBDShellCloth,
        source: XPBDSoftState,
        command: XPBDSoftCommand,
        params: XPBDSoftParameters,
        dt: Array,
        /,
    ) -> tuple[
        XPBDSoftState,
        XPBDDeformableEvidence,
        Array,
        Array,
        UnifiedAttachmentProjectionResult | None,
        Array,
        Array,
    ]:
        dtype = source.positions.dtype
        mat, mat_valid = _eval_cloth_material(
            params,
            solver.plan.material,
            self.isotropic_bending_scale,
            self.default_material_id,
            dtype,
        )
        c_comp, c_fric, contact_valid = self._contact_params(params, dtype)
        params_valid = mat_valid & contact_valid

        masses, inv_mass = solver.nodal_masses(material=mat)
        masses = masses.astype(dtype)
        inv_mass = inv_mass.astype(dtype)
        compliance_mat = solver._compliance_matrix(mat, dtype)
        ext_accel = jnp.broadcast_to(
            command.external_acceleration.astype(dtype)[None, :], (solver.vertex_count, 3)
        )
        ext_forces = command.nodal_forces.astype(dtype)
        dt_sub = dt.astype(dtype) / jnp.asarray(solver.plan.substeps, dtype=dtype)
        sdf_config = self._sdf_contact_config(dt_sub, c_comp, c_fric, dtype)

        xs = jnp.arange(solver.plan.substeps, dtype=jnp.int32)
        (
            (pos_final, vel_final),
            (
                att_hist,
                rf_hist,
                rt_hist,
                hits_hist,
                pen_hist,
                res_hist,
                att_proj_hist,
            ),
        ) = checkpointed_scan(
            lambda carry, _: self._cloth_substep(
                solver,
                carry[0],
                carry[1],
                masses,
                inv_mass,
                ext_accel,
                ext_forces,
                mat,
                compliance_mat,
                sdf_config,
            ),
            (source.positions, source.velocities),
            xs,
            length=solver.plan.substeps,
            mode=self.checkpoint_mode,
            block_size=self.block_size,
        )

        att_proj: UnifiedAttachmentProjectionResult | None = (
            None
            if att_proj_hist is None
            else jax.tree_util.tree_map(lambda a: a[-1], att_proj_hist)
        )
        kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            masses * jnp.sum(vel_final * vel_final, axis=-1)
        )
        potential, min_area_ratio, degenerate = (
            solver._evaluate_cloth_energy_and_area_ratio(pos_final, mat)
        )
        xpbd_ev = _build_xpbd_evidence(
            solver.capability_id,
            solver.prepared_id,
            solver.plan.substeps,
            solver.plan.solver_iterations,
            jnp.max(res_hist),
            min_area_ratio,
            degenerate,
            kinetic,
            potential,
            pos_final,
            vel_final,
        )
        candidate = XPBDSoftState(
            positions=pos_final,
            velocities=vel_final,
            multipliers=jnp.zeros((0, 2), dtype=dtype),
            attachment_multipliers=att_hist[-1],
            obstacle_reaction_force=jnp.mean(rf_hist, axis=0),
            obstacle_reaction_torque=jnp.mean(rt_hist, axis=0),
            step_index=source.step_index + jnp.asarray(1, dtype=jnp.int32),
        )
        return (
            candidate,
            xpbd_ev,
            jnp.sum(hits_hist, dtype=jnp.int32),
            jnp.max(pen_hist),
            att_proj,
            masses,
            params_valid,
        )

    def _step_single_case(
        self,
        source: XPBDSoftState,
        command: XPBDSoftCommand,
        params: XPBDSoftParameters,
        dt: Array,
        /,
    ) -> tuple[
        XPBDSoftState,
        XPBDSoftState,
        Array,
        Array,
        XPBDSoftStepEvidence,
    ]:
        dtype = source.positions.dtype
        cmd_valid = jnp.all(jnp.isfinite(command.nodal_forces)) & jnp.all(
            jnp.isfinite(command.external_acceleration)
        )
        if self.max_nodal_force is not None:
            force_norms = safe_norm(command.nodal_forces, axis=-1)
            cmd_valid = cmd_valid & jnp.all(
                force_norms <= jnp.asarray(self.max_nodal_force, dtype=dtype)
            )
        safe_cmd = XPBDSoftCommand(
            jnp.where(
                cmd_valid, command.nodal_forces, jnp.zeros_like(command.nodal_forces)
            ),
            jnp.where(
                cmd_valid,
                command.external_acceleration,
                jnp.zeros_like(command.external_acceleration),
            ),
        )

        if isinstance(self.solver, PreparedXPBDTetrahedral):
            candidate, xpbd_ev, hits, max_pen, att_proj, masses, params_valid = (
                self._step_tet_case(self.solver, source, safe_cmd, params, dt)
            )
        else:
            candidate, xpbd_ev, hits, max_pen, att_proj, masses, params_valid = (
                self._step_cloth_case(self.solver, source, safe_cmd, params, dt)
            )

        inverted_ok = (
            xpbd_ev.inverted_element_count == jnp.asarray(0, dtype=jnp.int32)
            if self.reject_inverted_elements
            else jnp.asarray(True, dtype=jnp.bool_)
        )
        state_finite = (
            xpbd_ev.finite
            & jnp.all(jnp.isfinite(candidate.positions))
            & jnp.all(jnp.isfinite(candidate.velocities))
            & jnp.all(jnp.isfinite(candidate.obstacle_reaction_force))
            & jnp.all(jnp.isfinite(candidate.obstacle_reaction_torque))
        )
        successful = cmd_valid & params_valid & state_finite & inverted_ok
        status = jnp.where(
            ~cmd_valid,
            jnp.asarray(int(XPBDSoftStatus.INVALID_COMMAND), dtype=jnp.int32),
            jnp.where(
                ~params_valid,
                jnp.asarray(int(XPBDSoftStatus.INVALID_PARAMETERS), dtype=jnp.int32),
                jnp.where(
                    ~state_finite,
                    jnp.asarray(int(XPBDSoftStatus.NONFINITE_STATE), dtype=jnp.int32),
                    jnp.where(
                        ~inverted_ok,
                        jnp.asarray(
                            int(XPBDSoftStatus.INVERTED_OR_DEGENERATE_ELEMENT),
                            dtype=jnp.int32,
                        ),
                        jnp.asarray(int(XPBDSoftStatus.SUCCESS), dtype=jnp.int32),
                    ),
                ),
            ),
        )
        accepted = _tree_where_case(successful, candidate, source)
        cand_obs = self._observe_single_case(candidate, masses)
        acc_obs = self._observe_single_case(accepted, masses)
        op_status = jnp.where(
            successful,
            jnp.asarray(int(RoboticsOperationStatus.SUCCESS), dtype=jnp.int32),
            jnp.where(
                ~state_finite,
                jnp.asarray(int(RoboticsOperationStatus.NONFINITE), dtype=jnp.int32),
                jnp.asarray(int(RoboticsOperationStatus.INVALID_STATE), dtype=jnp.int32),
            ),
        )
        operation = RoboticsOperationEvidence(
            status=op_status,
            finite=state_finite,
            backend=XPBD_SOFT_BACKEND_ID,
            operation="step",
            implementation="XPBDSoftPlant.propose_step",
            device=self.device,
            dtype=self.dtype_name,
            detail=(
                "substepped compliance-regularized XPBD with atomic rollback, "
                "optional skinning, element filter, SDF obstacle contact, and attachment"
            ),
        )
        evidence = XPBDSoftStepEvidence(
            xpbd=xpbd_ev,
            validity_report=xpbd_ev.validity_report,
            active_sdf_contacts=hits,
            max_sdf_penetration=max_pen,
            obstacle_reaction_force=candidate.obstacle_reaction_force,
            obstacle_reaction_torque=candidate.obstacle_reaction_torque,
            attachment_projection=att_proj,
            candidate_observation=cand_obs,
            accepted_observation=acc_obs,
            operation=operation,
        )
        return candidate, accepted, successful, status, evidence

    def _masses_for_parameters(
        self, params: XPBDSoftParameters, /
    ) -> tuple[Array, Array]:
        if isinstance(self.solver, PreparedXPBDTetrahedral):
            mat, mat_valid = _eval_tet_material(
                params, self.solver.plan.material, self.default_material_id, self.dtype
            )
            masses, _ = self.solver.nodal_masses(material=mat)
        else:
            mat, mat_valid = _eval_cloth_material(
                params,
                self.solver.plan.material,
                self.isotropic_bending_scale,
                self.default_material_id,
                self.dtype,
            )
            masses, _ = self.solver.nodal_masses(material=mat)
        _, _, contact_valid = self._contact_params(params, self.dtype)
        return masses.astype(self.dtype), mat_valid & contact_valid

    def propose_reset(
        self,
        keys: Array,
        parameters: XPBDSoftParameters,
        /,
        *,
        case_shape: tuple[int, ...],
        initial_time: Array,
    ) -> PlantProposal:
        del keys, initial_time
        param_case_shape = self.parameter_schema.validate(parameters)
        payload = _broadcast_tree(self.initial_state, case_shape)
        resolved_params = (
            _broadcast_tree(parameters, case_shape)
            if param_case_shape == () and case_shape != ()
            else parameters
        )

        def reset_case(
            state: XPBDSoftState,
            case_params: XPBDSoftParameters,
        ) -> tuple[XPBDSoftObservation, ValidityReport, Array]:
            masses, params_valid = self._masses_for_parameters(case_params)
            obs = self._observe_single_case(state, masses)
            admissibility = AdmissibilityHeader(
                jnp.asarray(1.0, dtype=self.dtype),
                jnp.asarray(0, dtype=jnp.uint64),
                self.solver.prepared_id,
                f"{self.solver.prepared_id}:xpbd-reset-admissibility",
            )
            report = ValidityReport(
                self.solver.prepared_id,
                (),
                admissibility,
                declared_assumptions=(
                    "Compliance-regularized substepped XPBD time integration.",
                ),
                neglected_terms=("Global implicit Newmark-beta tangent assembly.",),
            )
            return obs, report, params_valid

        observation, validity_report, params_valid = _apply_casewise(
            reset_case, case_shape, payload, resolved_params
        )
        attempted = jnp.ones(case_shape, dtype=jnp.bool_)
        successful = attempted & observation.successful & params_valid
        status = jnp.where(
            ~params_valid,
            jnp.asarray(int(XPBDSoftStatus.INVALID_PARAMETERS), dtype=jnp.int32),
            jnp.where(
                successful,
                jnp.asarray(int(XPBDSoftStatus.SUCCESS), dtype=jnp.int32),
                jnp.asarray(int(XPBDSoftStatus.NONFINITE_STATE), dtype=jnp.int32),
            ),
        )
        evidence = XPBDSoftResetEvidence(
            initial_state=payload,
            observation=observation,
            validity_report=validity_report,
            capability_ids=self.capabilities.capability_ids,
        )
        return PlantProposal(
            payload,
            payload,
            attempted,
            successful,
            status,
            status,
            evidence,
        )

    @checked
    def propose_step(
        self,
        context: PlantStepContext,
        source: XPBDSoftState,
        commands: XPBDSoftCommand | None,
        parameters: XPBDSoftParameters,
        keys: Array,
        /,
    ) -> PlantProposal:
        del keys
        if commands is None:
            raise ValueError("XPBDSoftPlant requires explicit XPBDSoftCommand.")
        case_shape = self.state_schema.validate(source)
        cmd_case_shape = self.control_schema.validate(commands)
        param_case_shape = self.parameter_schema.validate(parameters)
        resolved_cmd = (
            _broadcast_tree(commands, case_shape)
            if cmd_case_shape == () and case_shape != ()
            else commands
        )
        resolved_params = (
            _broadcast_tree(parameters, case_shape)
            if param_case_shape == () and case_shape != ()
            else parameters
        )
        candidate, accepted, successful, status, evidence = _apply_casewise(
            self._step_single_case,
            case_shape,
            source,
            resolved_cmd,
            resolved_params,
            context.duration,
        )
        attempted = jnp.ones(case_shape, dtype=jnp.bool_)
        return PlantProposal(
            candidate,
            accepted,
            attempted,
            successful,
            status,
            status,
            evidence,
        )

    @checked
    def rollout_scan(
        self,
        initial_state: PlantRuntimeState,
        dt: ArrayLike,
        step_count: int,
        /,
        *,
        command: XPBDSoftCommand | None = None,
        parameters: PlantParameters | None = None,
        checkpoint_mode: CheckpointedScanMode | None = None,
        block_size: int | None = None,
    ) -> tuple[PlantRuntimeState, XPBDSoftStepEvidence]:
        """Differentiable ``checkpointed_scan`` rollout over ``step_count`` plant steps."""
        if (
            isinstance(step_count, bool)
            or not isinstance(step_count, int)
            or step_count < 1
        ):
            raise ValueError("step_count must be a positive integer.")
        _, case_shape = self._runtime_payload(initial_state)
        cmd = self.zero_command(case_shape=case_shape) if command is None else command
        params = self.parameters if parameters is None else parameters
        dt_arr = jnp.broadcast_to(
            jnp.asarray(dt, dtype=initial_state.time.dtype), case_shape
        )
        mode = (
            self.checkpoint_mode
            if checkpoint_mode is None
            else parse(checkpoint_mode, CheckpointedScanMode, "checkpoint_mode")
        )
        blk = self.block_size if block_size is None else block_size

        def scan_body(
            carry: PlantRuntimeState, _: Array
        ) -> tuple[PlantRuntimeState, XPBDSoftStepEvidence]:
            ctx = PlantStepContext(carry.time, carry.time + dt_arr, carry.step_index)
            res = self.step(ctx, carry, cmd, params)
            return res.accepted_state, res.evidence

        xs = jnp.arange(step_count, dtype=jnp.int32)
        return checkpointed_scan(
            scan_body,
            initial_state,
            xs,
            length=step_count,
            mode=mode,
            block_size=blk,
        )


# ---------------------------------------------------------------------------
# Hybrid Rigid-Soft Attachment Port for XPBDSoftPlant
# ---------------------------------------------------------------------------


@final
class PreparedXPBDDeformablePlantPort(AbstractHybridPlantPort, NonTrainableState):
    """Exact virtual-work attachment frame and wrench port for ``XPBDSoftPlant``."""

    plant: XPBDSoftPlant
    bindings: tuple[DeformableAttachmentFrameBinding, ...]
    semantic_provenance_id: str = eqx.field(static=True)
    numeric_revision_id: str = eqx.field(static=True)
    state_schema_id: str = eqx.field(static=True)
    control_schema_id: str | None = eqx.field(static=True)
    execution_signature_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    step_policy_id: str = eqx.field(static=True)
    frame_ids: tuple[str, ...] = eqx.field(static=True)
    supports_external_wrenches: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plant: XPBDSoftPlant,
        step_policy: SynchronizedStepPolicy,
        frame_bindings: Sequence[DeformableAttachmentFrameBinding],
        /,
    ) -> None:
        bindings = tuple(frame_bindings)
        if not bindings or any(
            not isinstance(item, DeformableAttachmentFrameBinding) for item in bindings
        ):
            raise ValueError(
                "frame_bindings must be a non-empty sequence of "
                "DeformableAttachmentFrameBinding values."
            )
        frame_ids = tuple(item.frame_id for item in bindings)
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("PreparedXPBDDeformablePlantPort frame_ids must be unique.")
        for binding in bindings:
            if binding.anchor_spec.vertex_count != plant.vertex_count:
                raise ValueError(
                    f"Frame binding {binding.frame_id!r} vertex_count "
                    f"({binding.anchor_spec.vertex_count}) does not match "
                    f"XPBDSoftPlant vertex_count ({plant.vertex_count})."
                )

        self.plant = plant
        self.bindings = bindings
        self.semantic_provenance_id = plant.semantic_provenance.semantic_id
        self.numeric_revision_id = plant.numeric_revision.revision_id
        self.state_schema_id = plant.state_schema.schema_id
        self.control_schema_id = plant.control_schema.schema_id
        self.execution_signature_id = plant.execution_signature.signature_id
        self.topology_id = canonical_fingerprint(
            {
                "kind": "prepared-xpbd-deformable-hybrid-port",
                "solver": plant.solver.prepared_id,
                "plant": plant.plant_id,
                "bindings": [item.binding_id for item in bindings],
            }
        )
        self.step_policy_id = step_policy.policy_id
        self.frame_ids = frame_ids
        self.supports_external_wrenches = True

    @property
    def supports_unified_attachments(self) -> bool:
        return True

    def _binding_for(self, frame_id: str, /) -> DeformableAttachmentFrameBinding:
        if frame_id not in self.frame_ids:
            raise ValueError(f"Unknown XPBD deformable attachment frame {frame_id!r}.")
        return self.bindings[self.frame_ids.index(frame_id)]

    @checked
    def frame_state(
        self, payload: XPBDSoftState, frame_id: str, /
    ) -> AttachmentFrameState:
        case_shape = self.plant.state_schema.validate(payload)
        binding = self._binding_for(frame_id)
        return _apply_casewise(
            binding.frame_state,
            case_shape,
            payload.positions,
            payload.velocities,
        )

    @checked
    def apply_frame_wrenches(
        self,
        payload: XPBDSoftState,
        commands: XPBDSoftCommand | None,
        wrenches: tuple[FrameWrench, ...],
        /,
    ) -> XPBDSoftCommand:
        if not isinstance(commands, XPBDSoftCommand):
            raise TypeError("commands must be XPBDSoftCommand.")
        case_shape = self.plant.state_schema.validate(payload)
        self.plant.control_schema.validate(commands)
        resolved_bindings = tuple(self._binding_for(w.frame_id) for w in wrenches)
        forces = tuple(jnp.asarray(w.force) for w in wrenches)
        moments = tuple(jnp.asarray(w.moment) for w in wrenches)
        for f_vec, m_vec in zip(forces, moments, strict=True):
            if f_vec.shape != case_shape + (3,) or m_vec.shape != case_shape + (3,):
                raise ValueError(
                    "XPBD frame wrench force and moment must have shape case_shape + (3,)."
                )
            if f_vec.dtype != commands.nodal_forces.dtype or (
                m_vec.dtype != commands.nodal_forces.dtype
            ):
                raise TypeError(
                    "XPBD frame wrench dtype must match XPBDSoftCommand dtype."
                )

        def pull_case(
            pos: Array,
            base_nodal: Array,
            fs: tuple[Array, ...],
            ms: tuple[Array, ...],
        ) -> Array:
            accum = base_nodal
            for binding, f_v, m_v in zip(resolved_bindings, fs, ms, strict=True):
                accum = accum + binding.pullback_wrench(pos, f_v, m_v)
            return accum

        updated_nodal = _apply_casewise(
            pull_case,
            case_shape,
            payload.positions,
            commands.nodal_forces,
            forces,
            moments,
        )
        result = XPBDSoftCommand(updated_nodal, commands.external_acceleration)
        self.plant.control_schema.validate(result)
        return result

    def topology_unchanged(
        self,
        source: XPBDSoftState,
        candidate: XPBDSoftState,
        /,
    ) -> Array:
        if not isinstance(source, XPBDSoftState) or not isinstance(
            candidate, XPBDSoftState
        ):
            raise TypeError("XPBD deformable payloads must be XPBDSoftState.")
        case_shape = self.plant.state_schema.validate(source)
        self.plant.state_schema.validate(candidate)
        return jnp.ones(case_shape, dtype=jnp.bool_)

    @checked
    def unified_attachment_side_state(
        self, payload: XPBDSoftState, /
    ) -> UnifiedAttachmentSideState:
        _, inv_mass = self.plant.solver.nodal_masses()
        return UnifiedAttachmentSideState(
            positions=payload.positions,
            velocities=payload.velocities,
            inverse_masses=inv_mass.astype(payload.positions.dtype),
        )

    def apply_unified_attachment_pullback(
        self,
        commands: XPBDSoftCommand | None,
        pullback: UnifiedAttachmentSidePullback,
        dt: Array,
        /,
    ) -> XPBDSoftCommand:
        if not isinstance(commands, XPBDSoftCommand):
            raise TypeError("commands must be XPBDSoftCommand.")
        if pullback.deformable_force is None:
            return commands
        dtype = commands.nodal_forces.dtype
        inv_dt2 = jnp.asarray(1.0, dtype=dtype) / (dt.astype(dtype) ** 2)
        nodal_force = pullback.deformable_force.astype(dtype) * inv_dt2
        result = XPBDSoftCommand(
            commands.nodal_forces + nodal_force, commands.external_acceleration
        )
        self.plant.control_schema.validate(result)
        return result


__all__ = [
    "XPBD_SDF_CONTACT_SWITCH",
    "XPBD_SDF_FRICTION_SWITCH",
    "XPBD_SOFT_ATOMIC_ROLLBACK_CAPABILITY_ID",
    "XPBD_SOFT_BACKEND_ID",
    "XPBD_SOFT_DIFFERENTIABLE_CAPABILITY_ID",
    "XPBD_SOFT_ELEMENT_FILTER_CAPABILITY_ID",
    "XPBD_SOFT_NODAL_FORCE_ACTUATION_CAPABILITY_ID",
    "XPBD_SOFT_SDF_CONTACT_CAPABILITY_ID",
    "XPBD_SOFT_SHELL_CLOTH_CAPABILITY_ID",
    "XPBD_SOFT_SKINNING_CAPABILITY_ID",
    "XPBD_SOFT_TETRAHEDRAL_CAPABILITY_ID",
    "XPBD_SOFT_UNIFIED_ATTACHMENT_CAPABILITY_ID",
    "PreparedXPBDDeformablePlantPort",
    "XPBDAttachmentSide",
    "XPBDSoftCapabilityManifest",
    "XPBDSoftCommand",
    "XPBDSoftObservation",
    "XPBDSoftParameters",
    "XPBDSoftPlant",
    "XPBDSoftProfileKind",
    "XPBDSoftResetEvidence",
    "XPBDSoftState",
    "XPBDSoftStatus",
    "XPBDSoftStepEvidence",
]
