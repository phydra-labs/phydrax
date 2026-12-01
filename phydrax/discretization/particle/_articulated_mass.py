#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Configuration-bound articulated inertia and its true-dual mass actions.

The articulated-body algorithm (ABA) is split into one configuration/inertia
preparation and reusable right-hand-side substitutions. Preparation at ``q``
stores parent-to-child twist transforms ``X_e``, motion subspaces ``S_e``,
articulated spatial inertias ``I^A``, projected columns ``U_e = I^A S_e``,
pivots ``D_e = S_eᵀ U_e + diag(d_e)`` and factorization data as dynamic leaves.
The reverse sweep visits edges in reverse-topological order and substitution
visits them in topological order, so the factor is the tree-ordered
``LDLᵀ``-type factorization of ``M̃(q) = M(q) + diag(d)`` and never forms a
dense matrix.

Scalar fixed-base trees dispatch to the coarse scalar sweep primitives of
``_articulated_sweeps``; multi-DOF joints (``BALL``, ``D6``), floating-base
roots (``FREE``), and multi-root forests dispatch to the block Cholesky sweep
primitives of ``_articulated_sweeps``.

The inverse mass maps the generalized effort dual space into the generalized
velocity space. The mass action ``M̃(q)x = Σ_b J_bᵀ G_b J_b x + diag(d) x`` is
evaluated by an independent composite recursion that uses the same edge
geometry but not the articulated pivots; it certifies inverse actions through
their relative energy-norm residual without materializing ``M̃``.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DualSpace,
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
)
from ._articulated_kinematics import compute_link_rw
from ._articulated_sweeps import (
    factor_articulated_inertia,
    factor_articulated_inertia_blocks,
    reduce_articulated_forces,
    reduce_articulated_forces_blocks,
    solve_articulated_factor,
    solve_articulated_factor_blocks,
)
from ._reduced_articulation import ArticulationKinematics, PreparedReducedArticulation
from ._rigid_joints import RigidJointKind


class ArticulatedMassStatus(IntEnum):
    """Preparation and action status of one configuration-bound articulated mass."""

    SUCCESS = 0
    NONFINITE_INPUT = 1
    CAPABILITY_REJECTED = 2
    PIVOT_NOT_POSITIVE = 3
    NONFINITE_FACTOR = 4
    NONFINITE_OUTPUT = 5
    RESIDUAL_TOO_LARGE = 6
    STALE_BINDING = 7
    PREPARATION_FAILED = 8
    INVALID_INPUT = 9


def _require_articulation(
    articulation: PreparedReducedArticulation, /
) -> PreparedReducedArticulation:
    """Require a three-dimensional prepared reduced articulation."""

    if not isinstance(articulation, PreparedReducedArticulation):
        raise TypeError("articulation must be PreparedReducedArticulation.")
    if articulation.graph.bodies.ambient_dimension != 3:
        raise ValueError("Reduced rigid dynamics supports three-dimensional bodies only.")
    return articulation


def _capability_supported(articulation: PreparedReducedArticulation, /) -> Array:
    """Return whether all roots and joints lie in the supported 3D articulated profile."""

    kinds = articulation.joint_kinds
    supported_kind = (
        (kinds == int(RigidJointKind.FIXED))
        | (kinds == int(RigidJointKind.HINGE))
        | (kinds == int(RigidJointKind.PRISMATIC))
        | (kinds == int(RigidJointKind.BALL))
        | (kinds == int(RigidJointKind.D6))
    )
    fixed_mask = articulation.graph.bodies.fixed_mask
    roots_ok = jnp.asarray(True, dtype=jnp.bool_)
    for root_idx, motion in zip(
        articulation.root_indices, articulation.root_motions, strict=True
    ):
        match motion:
            case "fixed":
                roots_ok = roots_ok & fixed_mask[root_idx]
            case "free":
                roots_ok = roots_ok & ~fixed_mask[root_idx]
            case unknown:
                assert_never(unknown)
    return roots_ok & jnp.all(supported_kind)


def _skew(value: Array, /) -> Array:
    x, y, z = value[..., 0], value[..., 1], value[..., 2]
    zero = jnp.zeros_like(x)
    return jnp.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero),
        axis=-1,
    ).reshape(value.shape[:-1] + (3, 3))


def _world_body_inertia(
    articulation: PreparedReducedArticulation,
    rotation: Array,
    /,
) -> tuple[Array, Array]:
    """Return body masses and world-frame COM inertias ``R I_com Rᵀ``."""

    properties = articulation.graph.bodies.mass_properties
    inertia_com = properties.inertia_com.astype(rotation.dtype)
    inertia = rotation @ inertia_com @ jnp.swapaxes(rotation, -1, -2)
    mass = properties.masses.astype(rotation.dtype)
    return mass, inertia


def _edge_motion_geometry(
    articulation: PreparedReducedArticulation,
    position: Array,
    rotation: Array,
    /,
    *,
    configuration: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Return ``X_e``, ``S_e`` and the moving-edge mask for scalar-joint trees.

    Twists are ``(COM linear velocity, angular velocity)`` in world axes.
    ``X_e`` maps the parent twist to the child COM, and ``S_e`` is the twist
    of the child per unit joint rate. Fixed edges have a zero subspace.
    """

    parent = articulation.parent_indices
    child = articulation.child_indices
    parent_rotation = rotation[parent]
    child_rotation = rotation[child]
    dtype = position.dtype
    parent_axes = articulation.parent_axes.astype(dtype)
    parent_anchors = articulation.parent_anchors.astype(dtype)
    child_anchors = articulation.child_anchors.astype(dtype)
    axes = contract("eij,ej->ei", parent_rotation, parent_axes)
    hinge = articulation.joint_kinds == int(RigidJointKind.HINGE)
    prismatic = articulation.joint_kinds == int(RigidJointKind.PRISMATIC)
    if configuration is not None:
        q_pad = jnp.concatenate(
            (configuration.astype(dtype), jnp.zeros((1,), dtype=dtype))
        )
        edge_q_idx = jnp.asarray(
            [
                q0 if qw > 0 else articulation.nq
                for q0, qw in zip(
                    articulation._edge_q_offsets,
                    articulation.edge_q_widths,
                    strict=True,
                )
            ],
            dtype=jnp.int32,
        )
        q_edge = q_pad[edge_q_idx]
        slide_w = jnp.where(prismatic[:, None], axes * q_edge[:, None], 0.0)
        slide_c = contract("eji,ej->ei", child_rotation, slide_w)
        displacement = compute_link_rw(
            parent_rotation, child_rotation, parent_anchors, child_anchors, slide_c
        )
    else:
        rw_no_slide = compute_link_rw(
            parent_rotation, child_rotation, parent_anchors, child_anchors
        )
        displacement = jnp.where(
            prismatic[:, None], position[child] - position[parent], rw_no_slide
        )
    edge_count = articulation.edge_count
    identity = jnp.broadcast_to(jnp.eye(6, dtype=dtype), (edge_count, 6, 6))
    motion_transform = identity.at[:, :3, 3:].set(-_skew(displacement))
    child_lever = -contract("eij,ej->ei", child_rotation, child_anchors)
    linear = jnp.where(
        hinge[:, None],
        jnp.cross(axes, child_lever),
        jnp.where(prismatic[:, None], axes, 0.0),
    )
    angular = jnp.where(hinge[:, None], axes, 0.0)
    motion_subspace = jnp.concatenate((linear, angular), axis=-1)
    return motion_transform, motion_subspace, hinge | prismatic


def _normalize_diagonal_augmentation(
    articulation: PreparedReducedArticulation,
    diagonal_augmentation: ArrayLike | None,
    dtype: np.dtype,
    /,
) -> tuple[Array, bool]:
    """Validate static shape of optional ``(nv,)`` diagonal augmentation."""

    if diagonal_augmentation is None:
        return jnp.zeros((articulation.nv,), dtype=dtype), False
    if isinstance(diagonal_augmentation, bool):
        raise TypeError("diagonal_augmentation must be numeric.")
    raw = jnp.asarray(diagonal_augmentation)
    if jnp.issubdtype(raw.dtype, jnp.bool_):
        raise TypeError("diagonal_augmentation must be numeric.")
    if raw.shape != (articulation.nv,):
        raise ValueError(
            f"diagonal_augmentation must have velocity shape {(articulation.nv,)}; "
            f"got {raw.shape}."
        )
    return raw.astype(dtype), True


@final
class ArticulatedMassPolicy(StrictModule):
    """Immutable pivot, certification and right-hand-side resource policy.

    ``relative_pivot_tolerance`` requires every moving pivot to satisfy
    ``D_e > tol * |S_e|ᵀ|I^A||S_e|``; ``None`` selects ``16 eps``.
    ``residual_tolerance`` bounds the relative energy-norm inverse residual
    ``sqrt(rᵀM⁻¹r / fᵀM⁻¹f)`` with ``r = M x - f``; ``None`` selects
    ``sqrt(eps)``. ``maximum_rhs`` bounds the columns of one multiple
    right-hand-side action.
    """

    relative_pivot_tolerance: float | None = eqx.field(static=True)
    residual_tolerance: float | None = eqx.field(static=True)
    maximum_rhs: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_pivot_tolerance: float | None = None,
        residual_tolerance: float | None = None,
        maximum_rhs: int = 64,
    ) -> None:
        pivot = (
            None if relative_pivot_tolerance is None else float(relative_pivot_tolerance)
        )
        residual = None if residual_tolerance is None else float(residual_tolerance)
        if pivot is not None and (not math.isfinite(pivot) or pivot < 0.0):
            raise ValueError("relative_pivot_tolerance must be finite and non-negative.")
        if residual is not None and (not math.isfinite(residual) or residual < 0.0):
            raise ValueError("residual_tolerance must be finite and non-negative.")
        if isinstance(maximum_rhs, bool) or not isinstance(maximum_rhs, int):
            raise TypeError("maximum_rhs must be an integer.")
        if maximum_rhs < 1:
            raise ValueError("maximum_rhs must be positive.")
        self.relative_pivot_tolerance = pivot
        self.residual_tolerance = residual
        self.maximum_rhs = maximum_rhs

    def resolved_pivot_tolerance(self, dtype: np.dtype, /) -> float:
        """Return the relative pivot tolerance for one floating dtype."""

        if self.relative_pivot_tolerance is not None:
            return self.relative_pivot_tolerance
        return 16.0 * float(jnp.finfo(dtype).eps)

    def resolved_residual_tolerance(self, dtype: np.dtype, /) -> float:
        """Return the relative energy-norm residual tolerance for one dtype."""

        if self.residual_tolerance is not None:
            return self.residual_tolerance
        return math.sqrt(float(jnp.finfo(dtype).eps))


@final
class ArticulatedMassBinding(StrictModule, NonTrainableState):
    """Exact numerical provenance of one articulated-mass preparation.

    The static identities name the prepared topology and mass-property schema;
    they do not prove equal numbers. Every numerical leaf that enters the
    factor — including ``diagonal_augmentation`` — is retained so a consumer
    can reject stale factors after a state, frame, material, armature,
    damping, or drive change without host fingerprints.
    """

    configuration: Array
    masses: Array
    inertia_com: Array
    reference_position: Array
    reference_orientation: Array
    parent_reference_translation: Array
    parent_reference_orientation: Array
    parent_axes: Array
    parent_anchors: Array
    parent_frames: Array
    diagonal_augmentation: Array
    articulation_id: str = eqx.field(static=True)
    mass_properties_id: str = eqx.field(static=True)

    def _leaves(self, /) -> tuple[Array, ...]:
        return (
            self.configuration,
            self.masses,
            self.inertia_com,
            self.reference_position,
            self.reference_orientation,
            self.parent_reference_translation,
            self.parent_reference_orientation,
            self.parent_axes,
            self.parent_anchors,
            self.parent_frames,
            self.diagonal_augmentation,
        )

    def matches(self, other: ArticulatedMassBinding, /) -> Array:
        """Return exact equality of every bound numerical leaf.

        Foreign topology or mass-property identities raise. A binding that
        contains any NaN or infinite leaf never matches, even against an
        identical copy of itself.
        """

        if not isinstance(other, ArticulatedMassBinding):
            raise TypeError("other must be ArticulatedMassBinding.")
        if (
            other.articulation_id != self.articulation_id
            or other.mass_properties_id != self.mass_properties_id
        ):
            raise ValueError("Articulated-mass bindings use different identities.")
        result = jnp.asarray(True)
        for left, right in zip(self._leaves(), other._leaves(), strict=True):
            if left.shape != right.shape:
                raise ValueError("Articulated-mass bindings have different shapes.")
            result = (
                result
                & jnp.all(left == right)
                & jnp.all(jnp.isfinite(left))
                & jnp.all(jnp.isfinite(right))
            )
        return result


def _bind(
    articulation: PreparedReducedArticulation,
    configuration: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
) -> tuple[ArticulatedMassBinding, bool]:
    """Capture the exact numerical state that defines ``M̃(q) = M(q) + diag(d)``."""

    articulation = _require_articulation(articulation)
    dtype = np.dtype(articulation.reference_position.dtype)
    q = jnp.asarray(configuration, dtype=dtype)
    if q.shape != (articulation.nq,):
        raise ValueError("configuration must have articulation configuration shape.")
    diag, has_diagonal = _normalize_diagonal_augmentation(
        articulation, diagonal_augmentation, dtype
    )
    properties = articulation.graph.bodies.mass_properties
    binding = ArticulatedMassBinding(
        q,
        properties.masses,
        properties.inertia_com,
        articulation.reference_position,
        articulation.reference_orientation,
        articulation.parent_reference_translation,
        articulation.parent_reference_orientation,
        articulation.parent_axes,
        articulation.parent_anchors,
        articulation.parent_frames,
        diag,
        articulation.prepared_id,
        properties.properties_id,
    )
    return binding, has_diagonal


@final
class ArticulatedInertiaFactor(StrictModule, NonTrainableState):
    """Dynamic ABA factors of ``M̃(q)`` in the articulation's topological edge order.

    For scalar fixed-base trees ``is_block`` is ``False`` and the factor holds
    scalar per-edge subspaces ``(E, 6)``, pivots ``(E,)``, and reciprocal pivots
    ``(E,)``. For multi-DOF joints, floating roots, and multi-root forests
    ``is_block`` is ``True`` and the factor holds block subspaces
    ``(E, 6, max_d)``, block Cholesky factors ``(E, max_d, max_d)``, and
    free-root Cholesky factors ``(R_free, 6, 6)``.
    """

    motion_transforms: Array
    motion_subspaces: Array
    moving: Array
    body_masses: Array
    world_inertia: Array
    articulated_inertia: Array
    projected_columns: Array
    pivots: Array
    pivot_scales: Array
    reciprocal_pivots: Array
    parent_indices: Array
    child_indices: Array
    dof_edge_indices: Array
    diagonal_augmentation: Array
    dof_widths: Array | None
    block_cholesky_l: Array | None
    root_cholesky_l: Array | None
    edge_positive: Array | None
    root_positive: Array | None
    edge_dof_indices: Array | None
    edge_dof_mask: Array | None
    root_dof_indices: Array | None
    active_edge_e: Array | None
    active_edge_j: Array | None
    active_edge_dof: Array | None
    is_block: bool = eqx.field(static=True)
    has_diagonal: bool = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    max_edge_width: int = eqx.field(static=True)
    free_root_indices: tuple[int, ...] = eqx.field(static=True)

    @property
    def edge_count(self) -> int:
        return self.motion_transforms.shape[0]

    @property
    def body_capacity(self) -> int:
        return self.articulated_inertia.shape[0]


def _spatial_inertia(mass: Array, world_inertia: Array, /) -> Array:
    capacity = mass.shape[0]
    dtype = world_inertia.dtype
    spatial = jnp.zeros((capacity, 6, 6), dtype=dtype)
    spatial = spatial.at[:, :3, :3].set(
        mass[:, None, None] * jnp.eye(3, dtype=dtype)[None, :, :]
    )
    return spatial.at[:, 3:, 3:].set(world_inertia)


def _block_index_tables(
    articulation: PreparedReducedArticulation, /
) -> tuple[Array, Array, Array, Array, Array, Array, Array, int, tuple[int, ...]]:
    """Build static index tables for vectorized generalized-DOF block pack/unpack."""

    edge_count = articulation.edge_count
    max_d = max(1, articulation.max_edge_velocity_width)
    edge_dof_idx = np.zeros((edge_count, max_d), dtype=np.int32)
    edge_dof_mask = np.zeros((edge_count, max_d), dtype=np.bool_)
    active_e: list[int] = []
    active_j: list[int] = []
    active_dof: list[int] = []
    for edge in range(edge_count):
        v_slice = articulation.joint_velocity_slices[edge]
        width = v_slice.stop - v_slice.start
        for local in range(width):
            dof = v_slice.start + local
            edge_dof_idx[edge, local] = dof
            edge_dof_mask[edge, local] = True
            active_e.append(edge)
            active_j.append(local)
            active_dof.append(dof)

    free_roots: list[int] = []
    root_rows: list[np.ndarray] = []
    for root_idx, motion, v_slice in zip(
        articulation.root_indices,
        articulation.root_motions,
        articulation.root_v_slices,
        strict=True,
    ):
        if motion == "free":
            free_roots.append(root_idx)
            root_rows.append(np.arange(v_slice.start, v_slice.stop, dtype=np.int32))
    root_dof_idx = (
        np.stack(root_rows, axis=0) if root_rows else np.zeros((0, 6), dtype=np.int32)
    )
    return (
        jnp.asarray(articulation.edge_v_widths, dtype=jnp.int32),
        jnp.asarray(edge_dof_idx),
        jnp.asarray(edge_dof_mask),
        jnp.asarray(root_dof_idx),
        jnp.asarray(active_e, dtype=jnp.int32),
        jnp.asarray(active_j, dtype=jnp.int32),
        jnp.asarray(active_dof, dtype=jnp.int32),
        max_d,
        tuple(free_roots),
    )


def _pack_block_columns(
    values: Array,
    edge_dof_indices: Array,
    edge_dof_mask: Array,
    root_dof_indices: Array,
    /,
) -> tuple[Array, Array]:
    """Pack ``(nv, K)`` generalized columns into ``(E, max_d, K)`` and ``(R_free, 6, K)``."""

    dtype = values.dtype
    columns = values.shape[-1]
    edges, max_d = edge_dof_indices.shape
    roots = root_dof_indices.shape[0]
    if values.shape[0] == 0:
        return (
            jnp.zeros((edges, max_d, columns), dtype=dtype),
            jnp.zeros((roots, 6, columns), dtype=dtype),
        )
    edge_block = jnp.where(
        edge_dof_mask[:, :, None],
        values[edge_dof_indices],
        jnp.asarray(0.0, dtype=dtype),
    )
    root_block = (
        values[root_dof_indices] if roots > 0 else jnp.zeros((0, 6, columns), dtype=dtype)
    )
    return edge_block, root_block


def _unpack_block_columns(
    edge_block: Array,
    root_block: Array,
    nv: int,
    root_dof_indices: Array,
    active_edge_e: Array,
    active_edge_j: Array,
    active_edge_dof: Array,
    dtype: np.dtype,
    /,
) -> Array:
    """Unpack ``(E, max_d, K)`` and ``(R_free, 6, K)`` blocks into ``(nv, K)``."""

    columns = edge_block.shape[-1]
    out = jnp.zeros((nv, columns), dtype=dtype)
    if root_dof_indices.shape[0] > 0:
        out = out.at[root_dof_indices].set(root_block.astype(dtype))
    if active_edge_dof.shape[0] > 0:
        out = out.at[active_edge_dof].set(
            edge_block[active_edge_e, active_edge_j].astype(dtype)
        )
    return out


def _prepare_scalar_factor(
    articulation: PreparedReducedArticulation,
    configuration: Array,
    position: Array,
    rotation: Array,
    diagonal_augmentation: Array,
    has_diagonal: bool,
    /,
) -> ArticulatedInertiaFactor:
    motion_transform, motion_subspace, moving = _edge_motion_geometry(
        articulation, position, rotation, configuration=configuration
    )
    mass, world_inertia = _world_body_inertia(articulation, rotation)
    parent = articulation.parent_indices
    child = articulation.child_indices
    edge_diag: Array | None = None
    if has_diagonal:
        edge_diag = (
            jnp.zeros((articulation.edge_count,), dtype=diagonal_augmentation.dtype)
            .at[articulation.dof_joint_indices]
            .set(diagonal_augmentation)
        )
    articulated, projected, pivots, scales, reciprocal = factor_articulated_inertia(
        _spatial_inertia(mass, world_inertia),
        motion_transform,
        motion_subspace,
        moving,
        parent,
        child,
        diagonal_augmentation=edge_diag,
    )
    return ArticulatedInertiaFactor(
        motion_transform,
        motion_subspace,
        moving,
        mass,
        world_inertia,
        articulated,
        projected,
        pivots,
        scales,
        reciprocal,
        parent,
        child,
        articulation.dof_joint_indices,
        diagonal_augmentation,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        has_diagonal,
        articulation.nv,
        1,
        (),
    )


def _prepare_block_factor(
    articulation: PreparedReducedArticulation,
    configuration: Array,
    position: Array,
    orientation: Array,
    rotation: Array,
    diagonal_augmentation: Array,
    has_diagonal: bool,
    /,
) -> ArticulatedInertiaFactor:
    subspaces, transforms = articulation.joint_subspaces_world(
        configuration, position, orientation
    )
    mass, world_inertia = _world_body_inertia(articulation, rotation)
    parent = articulation.parent_indices
    child = articulation.child_indices
    (
        dof_widths,
        edge_dof_idx,
        edge_dof_mask,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
        max_d,
        free_roots,
    ) = _block_index_tables(articulation)
    edge_diag_col, root_diag_col = _pack_block_columns(
        diagonal_augmentation[:, None], edge_dof_idx, edge_dof_mask, root_dof_idx
    )
    edge_diag = edge_diag_col[..., 0] if has_diagonal else None
    root_diag = root_diag_col[..., 0] if has_diagonal else None
    (
        articulated,
        projected_u,
        block_pivots_d,
        block_chol_l,
        pivot_scales,
        edge_positive,
        root_chol_l,
        root_positive,
    ) = factor_articulated_inertia_blocks(
        _spatial_inertia(mass, world_inertia),
        transforms,
        subspaces,
        dof_widths,
        parent,
        child,
        diagonal_augmentation=edge_diag,
        free_root_indices=free_roots,
        free_root_diagonal=root_diag,
    )
    moving = dof_widths > 0
    return ArticulatedInertiaFactor(
        transforms,
        subspaces,
        moving,
        mass,
        world_inertia,
        articulated,
        projected_u,
        block_pivots_d,
        pivot_scales,
        block_chol_l,
        parent,
        child,
        articulation.dof_joint_indices,
        diagonal_augmentation,
        dof_widths,
        block_chol_l,
        root_chol_l,
        edge_positive,
        root_positive,
        edge_dof_idx,
        edge_dof_mask,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
        True,
        has_diagonal,
        articulation.nv,
        max_d,
        free_roots,
    )


def _prepare_factor(
    articulation: PreparedReducedArticulation,
    configuration: Array,
    position: Array,
    orientation: Array,
    rotation: Array,
    diagonal_augmentation: Array,
    has_diagonal: bool,
    /,
) -> ArticulatedInertiaFactor:
    if articulation.is_scalar_fixed_tree:
        return _prepare_scalar_factor(
            articulation,
            configuration,
            position,
            rotation,
            diagonal_augmentation,
            has_diagonal,
        )
    return _prepare_block_factor(
        articulation,
        configuration,
        position,
        orientation,
        rotation,
        diagonal_augmentation,
        has_diagonal,
    )


def _require_block_tables(
    factor: ArticulatedInertiaFactor, /
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    if (
        factor.dof_widths is None
        or factor.block_cholesky_l is None
        or factor.root_cholesky_l is None
        or factor.edge_dof_indices is None
        or factor.edge_dof_mask is None
        or factor.root_dof_indices is None
        or factor.active_edge_e is None
        or factor.active_edge_j is None
        or factor.active_edge_dof is None
    ):
        raise ValueError("Block articulated inertia factor is missing block metadata.")
    return (
        factor.dof_widths,
        factor.block_cholesky_l,
        factor.root_cholesky_l,
        factor.edge_dof_indices,
        factor.edge_dof_mask,
        factor.root_dof_indices,
        factor.active_edge_e,
        factor.active_edge_j,
        factor.active_edge_dof,
    )


def _articulated_solve(
    factor: ArticulatedInertiaFactor,
    generalized_effort: Array,
    /,
    *,
    body_bias: Array | None = None,
    edge_convective: Array | None = None,
) -> Array:
    """Substitute ``(nv, K)`` effort columns through one prepared ABA factor.

    ``body_bias`` ``(C, 6, K)`` and ``edge_convective`` ``(E, 6, K)`` are the
    optional velocity/force terms of forward dynamics; without them this is
    the pure inverse-mass action ``M̃(q)⁻¹ f``.
    """

    dtype = np.dtype(factor.articulated_inertia.dtype)
    if not factor.is_block:
        edge_count = factor.edge_count
        columns = generalized_effort.shape[-1]
        edge_effort = (
            jnp.zeros((edge_count, columns), dtype=dtype)
            .at[factor.dof_edge_indices]
            .set(generalized_effort)
        )
        edge_acceleration = solve_articulated_factor(
            factor.articulated_inertia,
            factor.motion_transforms,
            factor.motion_subspaces,
            factor.projected_columns,
            factor.reciprocal_pivots,
            factor.parent_indices,
            factor.child_indices,
            edge_effort,
            body_bias,
            edge_convective,
        )
        return edge_acceleration[factor.dof_edge_indices]

    (
        dof_widths,
        block_chol_l,
        root_chol_l,
        edge_dof_idx,
        edge_dof_mask,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
    ) = _require_block_tables(factor)
    edge_eff, root_eff = _pack_block_columns(
        generalized_effort, edge_dof_idx, edge_dof_mask, root_dof_idx
    )
    edge_acc, root_acc = solve_articulated_factor_blocks(
        factor.articulated_inertia,
        factor.motion_transforms,
        factor.motion_subspaces,
        dof_widths,
        factor.projected_columns,
        block_chol_l,
        factor.parent_indices,
        factor.child_indices,
        edge_eff,
        body_bias=body_bias,
        edge_convective=edge_convective,
        free_root_indices=factor.free_root_indices,
        root_cholesky_L=root_chol_l,
        free_root_effort=root_eff,
    )
    return _unpack_block_columns(
        edge_acc,
        root_acc,
        factor.nv,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
        dtype,
    )


def _forward_body_twists(factor: ArticulatedInertiaFactor, velocity: Array, /) -> Array:
    """Propagate ``(nv, K)`` generalized velocity columns to ``(C, 6, K)`` body twists."""

    edge_count = factor.edge_count
    columns = velocity.shape[-1]
    dtype = factor.articulated_inertia.dtype
    parent = factor.parent_indices
    child = factor.child_indices
    transform = factor.motion_transforms
    subspace = factor.motion_subspaces
    twist0 = jnp.zeros((factor.body_capacity, 6, columns), dtype=dtype)

    if not factor.is_block:
        edge_rate = (
            jnp.zeros((edge_count, columns), dtype=dtype)
            .at[factor.dof_edge_indices]
            .set(velocity)
        )

        def forward_scalar(edge: Array, twist: Array) -> Array:
            return twist.at[child[edge]].set(
                transform[edge] @ twist[parent[edge]]
                + subspace[edge][:, None] * edge_rate[edge][None, :]
            )

        return jax.lax.fori_loop(0, edge_count, forward_scalar, twist0)

    (
        dof_widths,
        _,
        _,
        edge_dof_idx,
        edge_dof_mask,
        root_dof_idx,
        _,
        _,
        _,
    ) = _require_block_tables(factor)
    edge_rate, root_rate = _pack_block_columns(
        velocity, edge_dof_idx, edge_dof_mask, root_dof_idx
    )
    if factor.free_root_indices:
        root_idx = jnp.asarray(factor.free_root_indices, dtype=jnp.int32)
        twist0 = twist0.at[root_idx].set(root_rate.astype(dtype))
    if edge_count == 0:
        return twist0
    max_d = factor.max_edge_width

    def forward_block(edge: Array, twist: Array) -> Array:
        active = jnp.arange(max_d, dtype=dof_widths.dtype) < dof_widths[edge]
        sub = jnp.where(
            active[None, :], subspace[edge], jnp.asarray(0.0, dtype=subspace.dtype)
        )
        child_twist = transform[edge] @ twist[parent[edge]] + sub @ edge_rate[edge]
        return twist.at[child[edge]].set(child_twist.astype(twist.dtype))

    return jax.lax.fori_loop(0, edge_count, forward_block, twist0)


def _pullback_body_wrenches(
    factor: ArticulatedInertiaFactor, body_wrenches: Array, /
) -> Array:
    """Pull ``(C, 6, K)`` body wrenches back through ``J(q)ᵀ`` to ``(nv, K)`` efforts."""

    dtype = np.dtype(factor.articulated_inertia.dtype)
    if not factor.is_block:
        edge_effort = reduce_articulated_forces(
            factor.motion_transforms,
            factor.motion_subspaces,
            factor.parent_indices,
            factor.child_indices,
            body_wrenches,
        )
        return edge_effort[factor.dof_edge_indices].astype(dtype)

    (
        dof_widths,
        _,
        _,
        _,
        _,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
    ) = _require_block_tables(factor)
    edge_effort, root_effort = reduce_articulated_forces_blocks(
        factor.motion_transforms,
        factor.motion_subspaces,
        dof_widths,
        factor.parent_indices,
        factor.child_indices,
        body_wrenches,
        free_root_indices=factor.free_root_indices,
    )
    return _unpack_block_columns(
        edge_effort,
        root_effort,
        factor.nv,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
        dtype,
    )


def _mass_columns(factor: ArticulatedInertiaFactor, velocity: Array, /) -> Array:
    """Evaluate ``M̃(q)x = Jᵀ G J x + diag(d) x`` for ``(nv, K)`` columns without pivots."""

    twist = _forward_body_twists(factor, velocity)
    momentum = jnp.concatenate(
        (
            factor.body_masses[:, None, None] * twist[:, :3],
            contract("bij,bjk->bik", factor.world_inertia, twist[:, 3:]),
        ),
        axis=1,
    )
    result = _pullback_body_wrenches(factor, momentum)
    if factor.has_diagonal:
        result = result + factor.diagonal_augmentation[:, None] * velocity
    return result


@final
class ArticulatedInverseMassOperator(AbstractLinearOperator):
    """``M̃(q)⁻¹``: generalized effort dual space to generalized velocity space.

    The map is symmetric by construction, so its algebraic transpose is the
    same substitution. Validity is the preparing ``PreparedArticulatedMass``
    evidence; this operator never materializes a dense inverse.
    """

    factor: ArticulatedInertiaFactor

    def __init__(
        self,
        factor: ArticulatedInertiaFactor,
        velocity_space: ArraySpace,
        effort_space: DualSpace,
        /,
        *,
        operator_id: str,
    ) -> None:
        if not isinstance(factor, ArticulatedInertiaFactor):
            raise TypeError("factor must be ArticulatedInertiaFactor.")
        if not isinstance(velocity_space, ArraySpace) or not isinstance(
            effort_space, DualSpace
        ):
            raise TypeError(
                "Inverse mass requires ArraySpace velocity and DualSpace effort."
            )
        if not effort_space.primal.compatible(velocity_space):
            raise ValueError("effort_space must be the dual of velocity_space.")
        self.factor = factor
        self.source = effort_space
        self.target = velocity_space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = str(operator_id)

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(_articulated_solve(self.factor, value[:, None])[:, 0])

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(_articulated_solve(self.factor, value[:, None])[:, 0])

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Articulated inverse mass does not materialize a dense matrix."
        )


@final
class ArticulatedMassOperator(AbstractLinearOperator):
    """``M̃(q)``: generalized velocity space to generalized effort dual space.

    Evaluated as the composite ``Jᵀ G J + diag(d)`` recursion over the prepared
    edge geometry, independently of the articulated pivots.
    """

    factor: ArticulatedInertiaFactor

    def __init__(
        self,
        factor: ArticulatedInertiaFactor,
        velocity_space: ArraySpace,
        effort_space: DualSpace,
        /,
        *,
        operator_id: str,
    ) -> None:
        if not isinstance(factor, ArticulatedInertiaFactor):
            raise TypeError("factor must be ArticulatedInertiaFactor.")
        if not isinstance(velocity_space, ArraySpace) or not isinstance(
            effort_space, DualSpace
        ):
            raise TypeError("Mass requires ArraySpace velocity and DualSpace effort.")
        if not effort_space.primal.compatible(velocity_space):
            raise ValueError("effort_space must be the dual of velocity_space.")
        self.factor = factor
        self.source = velocity_space
        self.target = effort_space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = str(operator_id)

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(_mass_columns(self.factor, value[:, None])[:, 0])

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(_mass_columns(self.factor, value[:, None])[:, 0])

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Articulated mass does not materialize a dense matrix."
        )


@final
class ArticulatedMassEvidence(StrictModule):
    """Finite, pivot and capability evidence of one articulated-mass preparation.

    ``minimum_pivot`` and ``minimum_relative_pivot`` are taken over moving
    pivots and are infinite when ``nv == 0``. A positive pivot certificate
    means every moving pivot is finite and exceeds ``relative_pivot_tolerance``
    times its magnitude scale; it is not an eigenvalue bound.
    """

    pivots: Array
    pivot_scales: Array
    moving: Array
    minimum_pivot: Array
    minimum_relative_pivot: Array
    relative_pivot_tolerance: Array
    input_finite: Array
    factor_finite: Array
    pivots_positive: Array
    capability_supported: Array
    successful: Array
    status: Array


@final
class ArticulatedMassActionResult(StrictModule):
    """Certified inverse-mass action for one vector or explicit RHS columns.

    ``relative_residual`` is ``sqrt(rᵀM̃⁻¹r / fᵀM̃⁻¹f)`` per column with the
    independent residual ``r = M̃ x - f``; it is scalar for a vector action.
    It is zero only for an exactly zero residual and infinite when the
    residual is not certifiable (nonpositive effort energy, or a nonzero
    residual with vanishing measured energy). Acceptance also requires a
    successful preparation. ``value`` is ``candidate`` on success and zero
    otherwise.
    """

    candidate: Array
    value: Array
    relative_residual: Array
    finite: Array
    current: Array
    successful: Array
    status: Array


@final
class ArticulatedMassProductResult(StrictModule):
    """Independent mass action ``M̃(q)x`` with binding and finiteness status."""

    candidate: Array
    value: Array
    finite: Array
    current: Array
    successful: Array
    status: Array


@final
class ArticulatedMassAdjointEvidence(StrictModule):
    """Measured symmetry ``⟨f₁, M̃⁻¹f₂⟩ = ⟨f₂, M̃⁻¹f₁⟩`` of two effort covectors.

    ``scale`` is the Cauchy-Schwarz bound ``sqrt(⟨f₁,M̃⁻¹f₁⟩⟨f₂,M̃⁻¹f₂⟩)``.
    """

    first_pairing: Array
    second_pairing: Array
    residual: Array
    scale: Array
    finite: Array
    valid: Array


@final
class ActiveBodyMobilityResult(StrictModule):
    """Exact active-body spatial inverse-inertia mobility ``B_{ab} = J_a M̃⁻¹ J_bᵀ``.

    Twists follow the world-frame COM convention ``(linear_3, angular_3)`` of
    ``PreparedReducedArticulation.body_jacobian_operator``.
    """

    mobility: Array
    diagonal_mobility: Array
    active_body_indices: Array
    finite: Array
    successful: Array


def _action_status(
    *,
    current: Array,
    prepared: Array,
    input_finite: Array,
    output_finite: Array,
    residual_accepted: Array,
) -> Array:
    status = jnp.asarray(int(ArticulatedMassStatus.SUCCESS), dtype=jnp.int32)
    status = jnp.where(
        ~residual_accepted, int(ArticulatedMassStatus.RESIDUAL_TOO_LARGE), status
    )
    status = jnp.where(
        ~output_finite, int(ArticulatedMassStatus.NONFINITE_OUTPUT), status
    )
    status = jnp.where(~input_finite, int(ArticulatedMassStatus.NONFINITE_INPUT), status)
    status = jnp.where(~prepared, int(ArticulatedMassStatus.PREPARATION_FAILED), status)
    return jnp.where(~current, int(ArticulatedMassStatus.STALE_BINDING), status).astype(
        jnp.int32
    )


def _positive_sqrt(value: Array, /) -> Array:
    positive = value > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)


@final
class PreparedArticulatedMass(StrictModule, NonTrainableState):
    """Configuration-bound articulated inertia with true-dual mass actions.

    Construct with `prepare_articulated_mass`. ``mass_id`` is the static
    topology/mass-schema/policy identity; ``binding`` holds the exact dynamic
    numbers. Operators do not gate on ``successful``; consumers must combine
    it with their own result status.
    """

    binding: ArticulatedMassBinding
    factor: ArticulatedInertiaFactor
    evidence: ArticulatedMassEvidence
    policy: ArticulatedMassPolicy
    velocity_space: ArraySpace
    effort_space: DualSpace
    mass_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.evidence.successful

    @property
    def status(self) -> Array:
        return self.evidence.status

    @property
    def inverse_mass_operator(self) -> ArticulatedInverseMassOperator:
        return ArticulatedInverseMassOperator(
            self.factor,
            self.velocity_space,
            self.effort_space,
            operator_id=f"{self.mass_id}:inverse-mass",
        )

    @property
    def mass_operator(self) -> ArticulatedMassOperator:
        return ArticulatedMassOperator(
            self.factor,
            self.velocity_space,
            self.effort_space,
            operator_id=f"{self.mass_id}:mass",
        )

    def is_current(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        /,
        *,
        diagonal_augmentation: ArrayLike | None = None,
    ) -> Array:
        """Return whether ``(articulation, configuration, diagonal_augmentation)`` matches."""

        binding, _ = _bind(
            articulation,
            configuration,
            diagonal_augmentation=diagonal_augmentation,
        )
        return self.binding.matches(binding)

    def _columns(self, value: ArrayLike, rhs_axis: int | None, name: str, /) -> Array:
        array = jnp.asarray(value, dtype=self.velocity_space.dtype)
        size = self.velocity_space.shape[0]
        if rhs_axis is None:
            if array.shape != (size,):
                raise ValueError(f"{name} must have generalized shape {(size,)}.")
            return array[:, None]
        if isinstance(rhs_axis, bool) or not isinstance(rhs_axis, int):
            raise TypeError("rhs_axis must be an integer or None.")
        if array.ndim != 2 or rhs_axis not in (-2, -1, 0, 1):
            raise ValueError(
                f"{name} with rhs_axis must be rank 2 with axis in {{0, 1}}."
            )
        columns = array if rhs_axis % 2 == 1 else array.T
        if columns.shape[0] != size:
            raise ValueError(f"{name} must have generalized extent {size}.")
        if columns.shape[1] > self.policy.maximum_rhs:
            raise ValueError(
                f"{name} has {columns.shape[1]} right-hand sides; the declared "
                f"maximum_rhs resource bound is {self.policy.maximum_rhs}."
            )
        return columns

    @staticmethod
    def _restore(columns: Array, rhs_axis: int | None, /) -> Array:
        if rhs_axis is None:
            return columns[:, 0]
        return columns if rhs_axis % 2 == 1 else columns.T

    def apply_inverse(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        effort: ArrayLike,
        /,
        *,
        rhs_axis: int | None = None,
        diagonal_augmentation: ArrayLike | None = None,
    ) -> ArticulatedMassActionResult:
        """Apply ``M̃(q)⁻¹`` to effort covectors and certify the residual.

        ``rhs_axis`` selects the column axis of a rank-2 effort; the result
        keeps the same layout. The supplied state must equal the bound state.
        """

        current = self.is_current(
            articulation,
            configuration,
            diagonal_augmentation=diagonal_augmentation,
        )
        columns = self._columns(effort, rhs_axis, "effort")
        input_finite = jnp.all(jnp.isfinite(columns))
        candidate = _articulated_solve(self.factor, columns)
        residual = _mass_columns(self.factor, candidate) - columns
        correction = _articulated_solve(self.factor, residual)
        residual_energy = jnp.abs(jnp.sum(residual * correction, axis=0))
        effort_energy = jnp.sum(columns * candidate, axis=0)
        exact = jnp.all(residual == 0.0, axis=0)
        positive = effort_energy > 0.0
        ratio = residual_energy / jnp.where(positive, effort_energy, 1.0)
        relative = jnp.where(
            exact,
            0.0,
            jnp.where(positive & (ratio > 0.0), _positive_sqrt(ratio), jnp.inf),
        )
        finite = (
            jnp.all(jnp.isfinite(candidate))
            & jnp.all(jnp.isfinite(residual))
            & jnp.all(jnp.isfinite(correction))
        )
        tolerance = self.policy.resolved_residual_tolerance(self.velocity_space.dtype)
        residual_accepted = self.successful & jnp.all(relative <= tolerance)
        successful = current & self.successful & input_finite & finite & residual_accepted
        value = jnp.where(successful, candidate, jnp.zeros_like(candidate))
        return ArticulatedMassActionResult(
            self._restore(candidate, rhs_axis),
            self._restore(value, rhs_axis),
            relative[0] if rhs_axis is None else relative,
            finite,
            current,
            successful,
            _action_status(
                current=current,
                prepared=self.successful,
                input_finite=input_finite,
                output_finite=finite,
                residual_accepted=residual_accepted,
            ),
        )

    def apply_mass(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        velocity: ArrayLike,
        /,
        *,
        rhs_axis: int | None = None,
        diagonal_augmentation: ArrayLike | None = None,
    ) -> ArticulatedMassProductResult:
        """Apply the independent ``M̃(q)`` action to generalized velocities."""

        current = self.is_current(
            articulation,
            configuration,
            diagonal_augmentation=diagonal_augmentation,
        )
        columns = self._columns(velocity, rhs_axis, "velocity")
        input_finite = jnp.all(jnp.isfinite(columns))
        candidate = _mass_columns(self.factor, columns)
        finite = jnp.all(jnp.isfinite(candidate))
        successful = current & self.successful & input_finite & finite
        value = jnp.where(successful, candidate, jnp.zeros_like(candidate))
        return ArticulatedMassProductResult(
            self._restore(candidate, rhs_axis),
            self._restore(value, rhs_axis),
            finite,
            current,
            successful,
            _action_status(
                current=current,
                prepared=self.successful,
                input_finite=input_finite,
                output_finite=finite,
                residual_accepted=jnp.asarray(True),
            ),
        )

    def adjoint_evidence(
        self, first_effort: ArrayLike, second_effort: ArrayLike, /
    ) -> ArticulatedMassAdjointEvidence:
        """Measure the virtual-work symmetry of the inverse mass on two covectors."""

        first = self.effort_space.validate(
            jnp.asarray(first_effort, dtype=self.velocity_space.dtype)
        )
        second = self.effort_space.validate(
            jnp.asarray(second_effort, dtype=self.velocity_space.dtype)
        )
        responses = _articulated_solve(self.factor, jnp.stack((first, second), axis=1))
        first_response = self.velocity_space.validate(responses[:, 0])
        second_response = self.velocity_space.validate(responses[:, 1])
        first_pairing = self.effort_space.pair(first, second_response)
        second_pairing = self.effort_space.pair(second, first_response)
        residual = first_pairing - second_pairing
        scale = _positive_sqrt(
            jnp.abs(self.effort_space.pair(first, first_response))
            * jnp.abs(self.effort_space.pair(second, second_response))
        )
        dtype = self.velocity_space.dtype
        tolerance = float(jnp.finfo(dtype).eps) * 64.0 * max(1, self.factor.nv)
        finite = jnp.all(
            jnp.isfinite(jnp.stack((first_pairing, second_pairing, residual, scale)))
        )
        return ArticulatedMassAdjointEvidence(
            first_pairing,
            second_pairing,
            residual,
            scale,
            finite,
            finite & (jnp.abs(residual) <= tolerance * scale),
        )


def _scalar_pivot_evidence(
    factor: ArticulatedInertiaFactor,
    pivot_tolerance: float,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    moving = factor.moving
    pivots = factor.pivots
    scales = factor.pivot_scales
    infinity = jnp.asarray(jnp.inf, dtype=dtype)
    minimum_pivot = jnp.min(jnp.where(moving, pivots, infinity), initial=jnp.inf)
    has_scale = scales > 0.0
    relative = jnp.where(has_scale, pivots / jnp.where(has_scale, scales, 1.0), 0.0)
    minimum_relative = jnp.min(jnp.where(moving, relative, infinity), initial=jnp.inf)
    pivots_positive = jnp.all(
        ~moving
        | (
            jnp.isfinite(pivots)
            & jnp.isfinite(scales)
            & (pivots > 0.0)
            & (pivots > pivot_tolerance * scales)
        )
    )
    return pivots, scales, moving, minimum_pivot, minimum_relative, pivots_positive


def _block_pivot_evidence(
    factor: ArticulatedInertiaFactor,
    pivot_tolerance: float,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    (
        _,
        block_chol_l,
        root_chol_l,
        _,
        _,
        root_dof_idx,
        active_e,
        active_j,
        active_dof,
    ) = _require_block_tables(factor)
    if factor.edge_positive is None or factor.root_positive is None:
        raise ValueError("Block articulated inertia factor is missing pivot flags.")
    dof_pivots = jnp.zeros((factor.nv,), dtype=dtype)
    dof_scales = jnp.zeros((factor.nv,), dtype=dtype)
    if factor.free_root_indices:
        root_idx = jnp.asarray(factor.free_root_indices, dtype=jnp.int32)
        root_aug = (
            factor.diagonal_augmentation[root_dof_idx]
            if factor.has_diagonal
            else jnp.zeros((len(factor.free_root_indices), 6), dtype=dtype)
        )
        root_base_diag = jnp.diagonal(
            factor.articulated_inertia[root_idx], axis1=-2, axis2=-1
        )
        root_raw_diag = root_base_diag + root_aug
        root_scale = jnp.abs(root_base_diag) + jnp.abs(root_aug)
        root_chol_piv = jnp.diagonal(root_chol_l, axis1=-2, axis2=-1) ** 2
        root_eff_piv = jnp.where(
            factor.root_positive[:, None],
            root_chol_piv,
            jnp.minimum(root_raw_diag, jnp.asarray(0.0, dtype=dtype)),
        )
        dof_pivots = dof_pivots.at[root_dof_idx].set(root_eff_piv.astype(dtype))
        dof_scales = dof_scales.at[root_dof_idx].set(root_scale.astype(dtype))
    if active_dof.shape[0] > 0:
        edge_raw_diag = jnp.diagonal(factor.pivots, axis1=-2, axis2=-1)
        edge_chol_piv = jnp.diagonal(block_chol_l, axis1=-2, axis2=-1) ** 2
        edge_eff_piv = jnp.where(
            factor.edge_positive[:, None],
            edge_chol_piv,
            jnp.minimum(edge_raw_diag, jnp.asarray(0.0, dtype=dtype)),
        )
        dof_pivots = dof_pivots.at[active_dof].set(
            edge_eff_piv[active_e, active_j].astype(dtype)
        )
        dof_scales = dof_scales.at[active_dof].set(
            factor.pivot_scales[active_e, active_j].astype(dtype)
        )
    moving = jnp.ones((factor.nv,), dtype=jnp.bool_)
    minimum_pivot = jnp.min(dof_pivots, initial=jnp.asarray(jnp.inf, dtype=dtype))
    has_scale = dof_scales > 0.0
    relative = jnp.where(
        has_scale, dof_pivots / jnp.where(has_scale, dof_scales, 1.0), 0.0
    )
    minimum_relative = jnp.min(relative, initial=jnp.asarray(jnp.inf, dtype=dtype))
    pivots_positive = (
        jnp.all(factor.edge_positive)
        & jnp.all(factor.root_positive)
        & jnp.all(
            jnp.isfinite(dof_pivots)
            & jnp.isfinite(dof_scales)
            & (dof_pivots > 0.0)
            & (dof_pivots > pivot_tolerance * dof_scales)
        )
    )
    return (
        dof_pivots,
        dof_scales,
        moving,
        minimum_pivot,
        minimum_relative,
        pivots_positive,
    )


def _factor_is_finite(
    kinematics: ArticulationKinematics, factor: ArticulatedInertiaFactor, /
) -> Array:
    finite = (
        kinematics.finite
        & jnp.all(jnp.isfinite(factor.motion_transforms))
        & jnp.all(jnp.isfinite(factor.motion_subspaces))
        & jnp.all(jnp.isfinite(factor.world_inertia))
        & jnp.all(jnp.isfinite(factor.articulated_inertia))
        & jnp.all(jnp.isfinite(factor.projected_columns))
        & jnp.all(jnp.isfinite(factor.reciprocal_pivots))
    )
    if factor.root_cholesky_l is not None:
        finite = finite & jnp.all(jnp.isfinite(factor.root_cholesky_l))
    return finite


def prepare_articulated_mass(
    articulation: PreparedReducedArticulation,
    configuration: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
    policy: ArticulatedMassPolicy | None = None,
) -> PreparedArticulatedMass:
    """Prepare the ABA inertia factors of ``M̃(q) = M(q) + diag(d)`` once at ``q``.

    Velocity, bias, force and right-hand-side work are excluded. Failure is
    reported by status; pivots are never jittered or sign-repaired.
    """

    articulation = _require_articulation(articulation)
    policy_ = ArticulatedMassPolicy() if policy is None else policy
    if not isinstance(policy_, ArticulatedMassPolicy):
        raise TypeError("policy must be ArticulatedMassPolicy or None.")
    binding, has_diagonal = _bind(
        articulation, configuration, diagonal_augmentation=diagonal_augmentation
    )
    q = binding.configuration
    kinematics = articulation.forward_kinematics(q)
    return _prepare_mass_from_kinematics(
        articulation, policy_, binding, kinematics, has_diagonal=has_diagonal
    )


def _prepare_mass_from_kinematics(
    articulation: PreparedReducedArticulation,
    policy_: ArticulatedMassPolicy,
    binding: ArticulatedMassBinding,
    kinematics: ArticulationKinematics,
    /,
    *,
    has_diagonal: bool = False,
) -> PreparedArticulatedMass:
    """Certify one factor using the owner's already evaluated zero-rate geometry."""

    q = binding.configuration
    rotation = kinematics.body_transforms[:, :3, :3]
    factor = _prepare_factor(
        articulation,
        q,
        kinematics.bodies.position,
        kinematics.bodies.orientation,
        rotation,
        binding.diagonal_augmentation,
        has_diagonal,
    )
    dtype = np.dtype(q.dtype)
    pivot_tolerance = policy_.resolved_pivot_tolerance(dtype)
    if factor.is_block:
        (
            pivots,
            scales,
            moving,
            minimum_pivot,
            minimum_relative,
            pivots_positive,
        ) = _block_pivot_evidence(factor, pivot_tolerance, dtype)
    else:
        (
            pivots,
            scales,
            moving,
            minimum_pivot,
            minimum_relative,
            pivots_positive,
        ) = _scalar_pivot_evidence(factor, pivot_tolerance, dtype)
    core_input_finite = (
        jnp.all(jnp.isfinite(q))
        & jnp.all(jnp.isfinite(binding.masses))
        & jnp.all(jnp.isfinite(binding.inertia_com))
    )
    diag = binding.diagonal_augmentation
    diag_finite = jnp.all(jnp.isfinite(diag))
    diag_valid = diag_finite & jnp.all(diag >= 0.0)
    input_finite = core_input_finite & diag_finite
    factor_finite = _factor_is_finite(kinematics, factor)
    capability = _capability_supported(articulation)
    successful = (
        core_input_finite & diag_valid & capability & pivots_positive & factor_finite
    )
    status = jnp.asarray(int(ArticulatedMassStatus.SUCCESS), dtype=jnp.int32)
    status = jnp.where(
        ~factor_finite, int(ArticulatedMassStatus.NONFINITE_FACTOR), status
    )
    status = jnp.where(
        ~pivots_positive, int(ArticulatedMassStatus.PIVOT_NOT_POSITIVE), status
    )
    status = jnp.where(
        ~capability, int(ArticulatedMassStatus.CAPABILITY_REJECTED), status
    )
    status = jnp.where(~diag_valid, int(ArticulatedMassStatus.INVALID_INPUT), status)
    status = jnp.where(
        ~core_input_finite, int(ArticulatedMassStatus.NONFINITE_INPUT), status
    ).astype(jnp.int32)
    evidence = ArticulatedMassEvidence(
        pivots,
        scales,
        moving,
        minimum_pivot,
        minimum_relative,
        jnp.asarray(pivot_tolerance, dtype=dtype),
        input_finite,
        factor_finite,
        pivots_positive,
        capability,
        successful,
        status,
    )
    mass_id = canonical_fingerprint(
        {
            "kind": "prepared-articulated-mass",
            "articulation": articulation.prepared_id,
            "mass_properties": binding.mass_properties_id,
            "dtype": dtype.str,
            "policy": {
                "relative_pivot_tolerance": pivot_tolerance,
                "residual_tolerance": policy_.resolved_residual_tolerance(dtype),
                "maximum_rhs": policy_.maximum_rhs,
            },
        }
    )
    return PreparedArticulatedMass(
        binding,
        factor,
        evidence,
        policy_,
        articulation.generalized_velocity_space,
        articulation.generalized_effort_space,
        mass_id,
    )


def _validate_active_body_indices(
    active_body_indices: ArrayLike, capacity: int, /
) -> Array:
    indices = jnp.asarray(active_body_indices)
    if indices.ndim != 1:
        raise ValueError("active_body_indices must be a rank-1 integer array.")
    if jnp.issubdtype(indices.dtype, jnp.bool_) or not jnp.issubdtype(
        indices.dtype, jnp.integer
    ):
        raise TypeError("active_body_indices must contain integers.")
    if not isinstance(indices, jax_core.Tracer):
        host = np.asarray(indices, dtype=np.int64)
        if np.any((host < 0) | (host >= capacity)):
            raise ValueError(
                f"active_body_indices must lie within body capacity [0, {capacity})."
            )
    return indices.astype(jnp.int32)


def extract_active_body_mobility(
    prepared_mass: PreparedArticulatedMass,
    articulation: PreparedReducedArticulation,
    configuration: ArrayLike,
    active_body_indices: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
) -> ActiveBodyMobilityResult:
    """Compute exact ``6x6`` spatial mobility blocks ``B_{ab} = J_a M̃⁻¹ J_bᵀ``.

    Uses chunked multi-column inverse-mass substitutions bounded by
    ``prepared_mass.policy.maximum_rhs`` without materializing dense ``M̃``.
    """

    if not isinstance(prepared_mass, PreparedArticulatedMass):
        raise TypeError("prepared_mass must be PreparedArticulatedMass.")
    articulation = _require_articulation(articulation)
    capacity = articulation.graph.bodies.capacity
    active = _validate_active_body_indices(active_body_indices, capacity)
    dtype = prepared_mass.velocity_space.dtype
    diag_check = (
        prepared_mass.binding.diagonal_augmentation
        if diagonal_augmentation is None
        else diagonal_augmentation
    )
    active_count = active.shape[0]
    if active_count == 0:
        current = prepared_mass.is_current(
            articulation, configuration, diagonal_augmentation=diag_check
        )
        ok = current & prepared_mass.successful
        return ActiveBodyMobilityResult(
            jnp.zeros((0, 0, 6, 6), dtype=dtype),
            jnp.zeros((0, 6, 6), dtype=dtype),
            active,
            ok,
            ok,
        )
    in_bounds = jnp.all((active >= 0) & (active < capacity))
    safe_active = jnp.clip(active, 0, max(capacity - 1, 0))
    total_columns = 6 * active_count
    chunk_limit = prepared_mass.policy.maximum_rhs
    twist_chunks: list[Array] = []
    all_successful = in_bounds
    all_finite = jnp.asarray(True, dtype=jnp.bool_)
    for start in range(0, total_columns, chunk_limit):
        stop = min(start + chunk_limit, total_columns)
        chunk_width = stop - start
        cols = jnp.arange(start, stop, dtype=jnp.int32)
        body_slots = safe_active[cols // 6]
        twist_comp = cols % 6
        local_col = jnp.arange(chunk_width, dtype=jnp.int32)
        unit_wrenches = (
            jnp.zeros((capacity, 6, chunk_width), dtype=dtype)
            .at[body_slots, twist_comp, local_col]
            .set(jnp.asarray(1.0, dtype=dtype))
        )
        efforts = _pullback_body_wrenches(prepared_mass.factor, unit_wrenches)
        solved = prepared_mass.apply_inverse(
            articulation,
            configuration,
            efforts,
            rhs_axis=1,
            diagonal_augmentation=diag_check,
        )
        twists = _forward_body_twists(prepared_mass.factor, solved.value)[safe_active]
        twist_chunks.append(twists)
        all_successful = all_successful & solved.successful
        all_finite = all_finite & solved.finite & jnp.all(jnp.isfinite(twists))
    combined = jnp.concatenate(twist_chunks, axis=-1)
    raw_mobility = combined.reshape((active_count, 6, active_count, 6)).transpose(
        (0, 2, 1, 3)
    )
    finite = all_finite & jnp.all(jnp.isfinite(raw_mobility))
    successful = all_successful & finite
    mobility = jnp.where(successful, raw_mobility, jnp.zeros_like(raw_mobility))
    diag_idx = jnp.arange(active_count, dtype=jnp.int32)
    diagonal_mobility = mobility[diag_idx, diag_idx]
    return ActiveBodyMobilityResult(
        mobility,
        diagonal_mobility,
        active,
        finite,
        successful,
    )


__all__ = [
    "ActiveBodyMobilityResult",
    "ArticulatedInertiaFactor",
    "ArticulatedInverseMassOperator",
    "ArticulatedMassActionResult",
    "ArticulatedMassAdjointEvidence",
    "ArticulatedMassBinding",
    "ArticulatedMassEvidence",
    "ArticulatedMassOperator",
    "ArticulatedMassPolicy",
    "ArticulatedMassProductResult",
    "ArticulatedMassStatus",
    "PreparedArticulatedMass",
    "extract_active_body_mobility",
    "prepare_articulated_mass",
]
