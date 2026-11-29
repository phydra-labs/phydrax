#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Iterable, Sequence
from itertools import product
from math import prod
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation import GatherStencil
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...sparse import align_key_groups, KeyGroupPlan, KeyGroupState
from ...typing import checked, ConvertibleToArray, parse
from ..spatial import (
    SparseBlockBuildEvidence,
    SparseBlockTopologyPlan,
    SparseBlockTopologyState,
)
from ..splatting import (
    AbstractStructuredSplatAssignment,
    BoundaryModifiedBSplineBasis,
    MultilinearSplatAssignment,
    ParticleGridSplatState,
    PreparedParticleGridSplat,
    QuadraticBernsteinBasis,
    SplatDepositResult,
    SplatRouteScatterResult,
    TensorBSplineSplatAssignment,
)
from ._boundary import PrescribedGridVelocityPlan, PrescribedGridVelocityResult


BoxFaceBoundaryKind: TypeAlias = Literal["free", "slip", "stick"]


def _unit_closure_offsets(dimension: int, /) -> tuple[tuple[int, ...], ...]:
    return tuple(product((0, 1), repeat=dimension))


def _expand_block_coordinates(
    base_coordinates: Array,
    base_active: Array,
    offsets: Array,
    block_grid_shape: tuple[int, ...],
    periodic_axes: tuple[bool, ...],
) -> tuple[Array, Array]:
    expanded = base_coordinates[:, None, :] + offsets[None, :, :]
    expanded_valid = jnp.broadcast_to(base_active[:, None], expanded.shape[:-1])
    resolved_axes = []
    for axis, size in enumerate(block_grid_shape):
        coordinate = expanded[..., axis]
        if periodic_axes[axis]:
            coordinate = jnp.mod(coordinate, size)
        else:
            expanded_valid = expanded_valid & (coordinate >= 0) & (coordinate < size)
            coordinate = jnp.clip(coordinate, 0, size - 1)
        resolved_axes.append(coordinate)
    return jnp.stack(tuple(resolved_axes), axis=-1), expanded_valid


def _parse_face_kinds(
    value: BoxFaceBoundaryKind | Sequence[BoxFaceBoundaryKind],
    dimension: int,
    name: str,
) -> tuple[BoxFaceBoundaryKind, ...]:
    if isinstance(value, str):
        parsed = parse(value, BoxFaceBoundaryKind, name)
        return (parsed,) * dimension
    items = tuple(value)
    if len(items) != dimension:
        raise ValueError(f"{name} must provide one boundary kind per spatial axis.")
    return tuple(parse(item, BoxFaceBoundaryKind, name) for item in items)


def _face_component_mask(
    face_kind: BoxFaceBoundaryKind, axis: int, dimension: int
) -> Array:
    match face_kind:
        case "free":
            return jnp.zeros((dimension,), dtype=jnp.bool_)
        case "slip":
            return jnp.arange(dimension, dtype=jnp.int32) == axis
        case "stick":
            return jnp.ones((dimension,), dtype=jnp.bool_)
        case _:
            assert_never(face_kind)


@final
class SparseBoxBoundaryPlan(StrictModule, NonTrainableState):
    """Coordinate-predicate box boundary operating directly on O(N_active_nodes) nodes.

    Evaluates lower/upper box-face predicates (``free``, ``slip``, or ``stick``)
    directly from sparse nodal coordinates without materializing or indexing a
    dense grid mask array.
    """

    lower_bounds: Array
    upper_bounds: Array
    lower_faces: tuple[BoxFaceBoundaryKind, ...] = eqx.field(static=True)
    upper_faces: tuple[BoxFaceBoundaryKind, ...] = eqx.field(static=True)
    lower_values: Array
    upper_values: Array
    tolerance: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        lower_bounds: ConvertibleToArray,
        upper_bounds: ConvertibleToArray,
        /,
        *,
        lower_faces: BoxFaceBoundaryKind | Sequence[BoxFaceBoundaryKind] = "slip",
        upper_faces: BoxFaceBoundaryKind | Sequence[BoxFaceBoundaryKind] = "slip",
        lower_values: ConvertibleToArray = 0.0,
        upper_values: ConvertibleToArray = 0.0,
        tolerance: float = 1.0e-12,
    ) -> None:
        lower = np.asarray(lower_bounds, dtype=np.float64)
        upper = np.asarray(upper_bounds, dtype=np.float64)
        if lower.ndim != 1 or upper.shape != lower.shape or lower.size not in (1, 2, 3):
            raise ValueError(
                "Box boundary bounds must be matching 1D arrays of length 1, 2, or 3."
            )
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("Box boundary bounds must be finite.")
        if np.any(upper <= lower):
            raise ValueError("Box boundary upper_bounds must exceed lower_bounds.")
        dimension = lower.size
        lower_faces_ = _parse_face_kinds(lower_faces, dimension, "lower_faces")
        upper_faces_ = _parse_face_kinds(upper_faces, dimension, "upper_faces")
        lower_vals = np.broadcast_to(
            np.asarray(lower_values, dtype=np.float64), (dimension, dimension)
        ).copy()
        upper_vals = np.broadcast_to(
            np.asarray(upper_values, dtype=np.float64), (dimension, dimension)
        ).copy()
        if np.any(~np.isfinite(lower_vals)) or np.any(~np.isfinite(upper_vals)):
            raise ValueError("Box boundary prescribed velocities must be finite.")
        tol = float(tolerance)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError("Box boundary tolerance must be finite and nonnegative.")
        self.lower_bounds = jnp.asarray(lower, dtype=jnp.float64)
        self.upper_bounds = jnp.asarray(upper, dtype=jnp.float64)
        self.lower_faces = lower_faces_
        self.upper_faces = upper_faces_
        self.lower_values = jnp.asarray(lower_vals, dtype=jnp.float64)
        self.upper_values = jnp.asarray(upper_vals, dtype=jnp.float64)
        self.tolerance = tol
        self.dimension = dimension
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-box-boundary-plan",
                "lower_bounds": array_tree_fingerprint(lower),
                "upper_bounds": array_tree_fingerprint(upper),
                "lower_faces": list(lower_faces_),
                "upper_faces": list(upper_faces_),
                "lower_values": array_tree_fingerprint(lower_vals),
                "upper_values": array_tree_fingerprint(upper_vals),
                "tolerance": tol,
            }
        )

    def evaluate_mask_and_values(
        self,
        coordinates: ArrayLike,
        node_valid: ArrayLike | None = None,
        /,
    ) -> tuple[Array, Array]:
        """Evaluate prescribed component masks and values directly on node coordinates."""
        coords = jnp.asarray(coordinates)
        if coords.ndim < 2 or coords.shape[-1] != self.dimension:
            raise ValueError(
                f"coordinates must have shape (..., {self.dimension}); got {coords.shape}."
            )
        dtype = coords.dtype
        lower = self.lower_bounds.astype(dtype)
        upper = self.upper_bounds.astype(dtype)
        tol = jnp.asarray(self.tolerance, dtype=dtype)
        lower_vals = self.lower_values.astype(dtype)
        upper_vals = self.upper_values.astype(dtype)
        mask = jnp.zeros(coords.shape, dtype=jnp.bool_)
        values = jnp.zeros(coords.shape, dtype=dtype)
        prefix_ones = (1,) * (coords.ndim - 1)
        for axis in range(self.dimension):
            lower_components = _face_component_mask(
                self.lower_faces[axis], axis, self.dimension
            ).reshape(prefix_ones + (self.dimension,))
            on_lower = (coords[..., axis] <= lower[axis] + tol)[
                ..., None
            ] & lower_components
            mask = mask | on_lower
            values = jnp.where(
                on_lower,
                lower_vals[axis].reshape(prefix_ones + (self.dimension,)),
                values,
            )
            upper_components = _face_component_mask(
                self.upper_faces[axis], axis, self.dimension
            ).reshape(prefix_ones + (self.dimension,))
            on_upper = (coords[..., axis] >= upper[axis] - tol)[
                ..., None
            ] & upper_components
            mask = mask | on_upper
            values = jnp.where(
                on_upper,
                upper_vals[axis].reshape(prefix_ones + (self.dimension,)),
                values,
            )
        if node_valid is not None:
            valid = jnp.asarray(node_valid, dtype=jnp.bool_)
            if valid.shape != coords.shape[:-1]:
                raise ValueError("node_valid must match coordinates prefix shape.")
            mask = mask & valid[..., None]
        return mask, values

    def apply_coordinates(
        self,
        coordinates: ArrayLike,
        velocity: ArrayLike,
        mass: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        node_valid: ArrayLike | None = None,
    ) -> PrescribedGridVelocityResult:
        """Apply box boundary conditions directly on sparse or dense nodal arrays."""
        coords = jnp.asarray(coordinates)
        value = jnp.asarray(velocity)
        mass_ = jnp.asarray(mass)
        if coords.ndim < 2 or coords.shape[-1] != self.dimension:
            raise ValueError(
                f"coordinates must have trailing dimension {self.dimension}."
            )
        if value.shape != coords.shape:
            raise ValueError("velocity must match nodal coordinates shape.")
        if mass_.shape != coords.shape[:-1]:
            raise ValueError("mass must match nodal coordinates prefix shape.")
        mask, prescribed = self.evaluate_mask_and_values(coords, node_valid)
        dt = jnp.asarray(step_size, dtype=value.dtype)
        if dt.shape != ():
            raise ValueError(f"step_size must be a scalar; got shape {dt.shape}.")
        next_velocity = jnp.where(mask, prescribed.astype(value.dtype), value)
        delta = mass_[..., None] * (next_velocity - value)
        impulse = compensated_sum(delta.reshape((-1, self.dimension)), axis=0)
        kinetic_change = (
            0.5
            * mass_
            * (
                jnp.sum(next_velocity * next_velocity, axis=-1)
                - jnp.sum(value * value, axis=-1)
            )
        )
        work = compensated_sum(kinetic_change.reshape((-1,)))
        successful = (
            jnp.isfinite(dt)
            & (dt > 0.0)
            & jnp.all(jnp.isfinite(next_velocity))
            & jnp.all(jnp.isfinite(impulse))
            & jnp.isfinite(work)
        )
        return PrescribedGridVelocityResult(next_velocity, impulse, work, successful)

    def to_dense_plan(self, grid_coordinates: ArrayLike, /) -> PrescribedGridVelocityPlan:
        """Materialize the equivalent dense ``PrescribedGridVelocityPlan`` on a grid."""
        mask, values = self.evaluate_mask_and_values(grid_coordinates)
        return PrescribedGridVelocityPlan(np.asarray(mask), np.asarray(values))


@final
class BlockSparseMPMStorageState(StrictModule, NonTrainableState):
    """Canonical sparse block topology paired with its precomputed mapped stencil."""

    topology: SparseBlockTopologyState
    mapped_stencil: GatherStencil


def _unwrap_topology(
    state: SparseBlockTopologyState | BlockSparseMPMStorageState, /
) -> SparseBlockTopologyState:
    if isinstance(state, BlockSparseMPMStorageState):
        return state.topology
    return state


class AbstractMPMNodalStoragePlan(StrictModule, NonTrainableState):
    """Static MPM nodal placement policy."""

    storage_id: eqx.AbstractVar[str]

    @property
    @abc.abstractmethod
    def storage_capacity(self) -> int:
        raise NotImplementedError

    @abc.abstractmethod
    def pack(self, dense: Array, topology: SparseBlockTopologyState | None, /) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def unpack(
        self, compact: Array, topology: SparseBlockTopologyState | None, /
    ) -> Array:
        raise NotImplementedError


class DenseMPMNodalStoragePlan(AbstractMPMNodalStoragePlan):
    """Identity storage over the complete logical nodal grid."""

    grid_shape: tuple[int, ...] = eqx.field(static=True)
    storage_id: str = eqx.field(static=True)

    def __init__(self, grid_shape: Iterable[int], /) -> None:
        shape = tuple(grid_shape)
        if not shape or any(size <= 0 for size in shape):
            raise ValueError("grid_shape must contain positive dimensions.")
        self.grid_shape = shape
        self.storage_id = canonical_fingerprint(
            {"kind": "dense-mpm-nodal-storage", "grid_shape": shape}
        )

    @property
    def storage_capacity(self) -> int:
        return prod(self.grid_shape)

    def pack(self, dense: Array, topology: SparseBlockTopologyState | None, /) -> Array:
        del topology
        return jnp.asarray(dense)

    def unpack(
        self, compact: Array, topology: SparseBlockTopologyState | None, /
    ) -> Array:
        del topology
        return jnp.asarray(compact)


def _assignment_closure_info(
    assignment: AbstractStructuredSplatAssignment | None,
    dimension: int,
    /,
) -> tuple[bool, tuple[int, ...] | None]:
    """Return whether ``assignment`` has fixed compact cell spans and per-axis widths."""
    if assignment is None:
        return True, None
    if isinstance(assignment, MultilinearSplatAssignment):
        return True, (2,) * dimension
    if isinstance(assignment, QuadraticBernsteinBasis):
        return True, (3,) * dimension
    if isinstance(
        assignment, (TensorBSplineSplatAssignment, BoundaryModifiedBSplineBasis)
    ):
        degrees = (
            (assignment.degree,) * dimension
            if isinstance(assignment.degree, int)
            else assignment.degree
        )
        if len(degrees) != dimension:
            return False, None
        return True, tuple(degree + 1 for degree in degrees)
    # Deforming-domain assignments (GIMP, CPDI, CPDI2) can stretch across > 2 blocks.
    return False, None


def _site_parts_strict(
    plan: SparseBlockTopologyPlan,
    logical_indices: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Rank-promotion-safe block key, local slot, block coordinate, and domain mask."""
    integer, in_domain = plan.layout.integer_coordinates(logical_indices)
    prefix = (1,) * (integer.ndim - 1)
    block_shape = jnp.asarray(plan.block_shape, dtype=jnp.int32).reshape(
        prefix + (plan.dimension,)
    )
    local_strides = jnp.asarray(plan.local_strides, dtype=jnp.int32).reshape(
        prefix + (plan.dimension,)
    )
    block_coordinates = integer // block_shape
    local_coordinates = integer % block_shape
    keys = _encode_block_coordinates_strict(plan, block_coordinates)
    local_slots = jnp.sum(local_coordinates * local_strides, axis=-1).astype(jnp.int32)
    return keys, local_slots, block_coordinates, in_domain


def _encode_block_coordinates_strict(
    plan: SparseBlockTopologyPlan,
    coordinates: Array,
    /,
) -> Array:
    """Rank-promotion-safe wrapper for encoding block coordinates into canonical keys."""
    if plan.key_ordering == "morton":
        return plan._encode_block_coordinates(coordinates)
    prefix = (1,) * (coordinates.ndim - 1)
    strides = jnp.asarray(plan.block_strides, dtype=jnp.int64).reshape(
        prefix + (plan.dimension,)
    )
    return jnp.sum(coordinates.astype(jnp.int64) * strides, axis=-1)


def _compute_base_block_geometry(
    plan: SparseBlockTopologyPlan,
    indices: Array,
    requested: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Compute per-particle base block coordinates, unit deltas, and span admissibility."""
    block_grid_shape = plan.block_grid_shape
    particle_count = indices.shape[0]
    _, local_slots, stencil_block_coords, in_domain = _site_parts_strict(plan, indices)
    slot_valid = requested & in_domain
    particle_valid = jnp.any(slot_valid, axis=-1)
    first_valid = jnp.argmax(slot_valid, axis=-1)
    particle_arange = jnp.arange(particle_count, dtype=jnp.int32)

    base_axes = []
    span_axes = []
    delta_axes = []
    for axis, block_count in enumerate(block_grid_shape):
        axis_blocks = stencil_block_coords[..., axis]
        ref_block = axis_blocks[particle_arange, first_valid]
        if plan.periodic_axes[axis] and block_count > 1:
            half = block_count // 2
            signed_delta = (
                jnp.mod(axis_blocks - ref_block[:, None] + half, block_count) - half
            )
            min_delta = jnp.min(jnp.where(slot_valid, signed_delta, block_count), axis=-1)
            max_delta = jnp.max(
                jnp.where(slot_valid, signed_delta, -block_count), axis=-1
            )
            base_axis = jnp.where(
                particle_valid, jnp.mod(ref_block + min_delta, block_count), 0
            )
            span_axis = jnp.where(particle_valid, max_delta - min_delta, 0)
            offset_axis = jnp.where(
                slot_valid, jnp.mod(axis_blocks - base_axis[:, None], block_count), 0
            )
        else:
            min_block = jnp.min(jnp.where(slot_valid, axis_blocks, block_count), axis=-1)
            max_block = jnp.max(jnp.where(slot_valid, axis_blocks, -1), axis=-1)
            base_axis = jnp.where(particle_valid, min_block, 0)
            span_axis = jnp.where(particle_valid, max_block - min_block, 0)
            offset_axis = jnp.where(slot_valid, axis_blocks - base_axis[:, None], 0)
        base_axes.append(base_axis.astype(jnp.int32))
        span_axes.append(span_axis.astype(jnp.int32))
        delta_axes.append(offset_axis.astype(jnp.int32))

    base_block_coords = jnp.stack(tuple(base_axes), axis=-1)
    block_spans = jnp.stack(tuple(span_axes), axis=-1)
    slot_block_deltas = jnp.stack(tuple(delta_axes), axis=-1)
    fits_unit_closure = jnp.all(~particle_valid | jnp.all(block_spans <= 1, axis=-1))
    return (
        local_slots,
        slot_valid,
        particle_valid,
        base_block_coords,
        slot_block_deltas,
        fits_unit_closure,
        in_domain,
    )


def _expand_touched_closure_groups(
    plan: SparseBlockTopologyPlan,
    base_groups: KeyGroupState,
    slot_block_deltas: Array,
    slot_valid: Array,
    extra_logical_indices: Array | None,
    extra_valid: Array | None,
    /,
) -> tuple[
    Array,
    Array,
    KeyGroupState,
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
    """Track only touched ``{0, 1}^d`` offsets per base block before closure expansion."""
    dimension = plan.dimension
    block_grid_shape = plan.block_grid_shape
    safe_base_keys = jnp.where(base_groups.group_active, base_groups.group_keys, 0)
    unique_base_coords = plan._decode_block_keys(safe_base_keys)

    bit_weights = jnp.asarray(
        tuple(2 ** (dimension - 1 - axis) for axis in range(dimension)),
        dtype=jnp.int32,
    )
    delta_in_unit = jnp.all((slot_block_deltas >= 0) & (slot_block_deltas <= 1), axis=-1)
    neighbor_index = jnp.sum(
        jnp.clip(slot_block_deltas, 0, 1) * bit_weights[None, None, :], axis=-1
    )
    base_slot = jnp.clip(base_groups.item_group_slots, 0, plan.block_capacity - 1)
    base_slot_valid = base_groups.item_group_slots >= 0
    slot_touch_valid = slot_valid & delta_in_unit & base_slot_valid[:, None]

    # O(N_p * R) scatter-OR tracks ONLY the actually touched unit offsets per base block,
    # eliminating 2^d phantom block over-allocation for interior particles.
    touched_unit = jnp.zeros((plan.block_capacity, 1 << dimension), dtype=jnp.bool_)
    touched_unit = touched_unit.at[
        jnp.broadcast_to(base_slot[:, None], neighbor_index.shape).reshape((-1,)),
        neighbor_index.reshape((-1,)),
    ].max(slot_touch_valid.reshape((-1,)))
    touched_unit = touched_unit & base_groups.group_active[:, None]

    unit_offsets = jnp.asarray(_unit_closure_offsets(dimension), dtype=jnp.int32)
    unit_coords, unit_in_bounds = _expand_block_coordinates(
        unique_base_coords,
        base_groups.group_active,
        unit_offsets,
        block_grid_shape,
        plan.periodic_axes,
    )
    unit_valid = unit_in_bounds & touched_unit
    unit_keys = _encode_block_coordinates_strict(plan, unit_coords)

    raw_keys_in = unit_keys.reshape((-1,))
    raw_valid_in = unit_valid.reshape((-1,))
    extra_requested_count = jnp.asarray(0, dtype=jnp.int32)
    extra_valid_count = jnp.asarray(0, dtype=jnp.int32)
    extra_invalid_count = jnp.asarray(0, dtype=jnp.int32)
    extra_domain_success = jnp.asarray(True)
    extra_raw_success = jnp.asarray(True)
    extra_raw_overflow = jnp.asarray(False)
    if extra_logical_indices is not None and extra_valid is not None:
        extra_keys, _, _, extra_in_domain = _site_parts_strict(
            plan, extra_logical_indices
        )
        extra_site_valid = extra_valid & extra_in_domain
        extra_groups = KeyGroupPlan(
            extra_logical_indices.size,
            plan.block_capacity,
            plan.key_upper_bound,
        ).build(extra_keys, extra_site_valid)
        raw_keys_in = jnp.concatenate((raw_keys_in, extra_groups.group_keys))
        raw_valid_in = jnp.concatenate((raw_valid_in, extra_groups.group_active))
        extra_requested_count = jnp.sum(extra_valid, dtype=jnp.int32)
        extra_valid_count = jnp.sum(extra_site_valid, dtype=jnp.int32)
        extra_invalid_count = jnp.sum(extra_valid & ~extra_in_domain, dtype=jnp.int32)
        extra_domain_success = jnp.all(~extra_valid | extra_in_domain)
        extra_raw_success = extra_groups.evidence.successful
        extra_raw_overflow = extra_groups.evidence.group_overflow

    raw_groups = KeyGroupPlan(
        raw_keys_in.size,
        plan.block_capacity,
        plan.key_upper_bound,
    ).build(raw_keys_in, raw_valid_in)
    safe_raw_keys = jnp.where(raw_groups.group_active, raw_groups.group_keys, 0)
    raw_coords = plan._decode_block_keys(safe_raw_keys)
    expanded_coords, expanded_valid_2d = _expand_block_coordinates(
        raw_coords,
        raw_groups.group_active,
        plan.closure_offsets.astype(jnp.int32),
        block_grid_shape,
        plan.periodic_axes,
    )
    expanded_keys = _encode_block_coordinates_strict(plan, expanded_coords).reshape((-1,))
    expanded_valid = expanded_valid_2d.reshape((-1,))
    closure_groups = KeyGroupPlan(
        expanded_keys.size,
        plan.block_capacity,
        plan.key_upper_bound,
    ).build(expanded_keys, expanded_valid)
    raw_success = (
        base_groups.evidence.successful
        & raw_groups.evidence.successful
        & extra_raw_success
    )
    raw_overflow = (
        base_groups.evidence.group_overflow
        | raw_groups.evidence.group_overflow
        | extra_raw_overflow
    )
    return (
        unit_keys,
        unit_valid,
        closure_groups,
        raw_groups.evidence.required_groups,
        raw_success,
        raw_overflow,
        extra_requested_count,
        extra_valid_count,
        extra_invalid_count,
        extra_domain_success,
        delta_in_unit,
        neighbor_index,
        base_slot,
    )


def _assemble_sparse_topology(
    plan: SparseBlockTopologyPlan,
    closure_groups: KeyGroupState,
    previous: SparseBlockTopologyState | None,
    *,
    requested_sites: Array,
    valid_sites: Array,
    invalid_sites: Array,
    raw_required_blocks: Array,
    raw_success: Array,
    raw_overflow: Array,
    domain_success: Array,
    extra_closure_ok: Array,
) -> SparseBlockTopologyState:
    """Assemble canonical ``SparseBlockTopologyState`` and generation transition."""
    closure_success = closure_groups.evidence.successful
    successful = raw_success & closure_success & domain_success & extra_closure_ok
    safe_block_keys = jnp.where(
        closure_groups.group_active & successful,
        closure_groups.group_keys,
        0,
    )
    block_coordinates = plan._decode_block_keys(safe_block_keys)
    local_coordinates = jnp.asarray(
        tuple(product(*(range(size) for size in plan.block_shape))),
        dtype=jnp.int32,
    )
    logical_coordinates = (
        block_coordinates[:, None, :]
        * jnp.asarray(plan.block_shape, dtype=jnp.int32)[None, None, :]
        + local_coordinates[None, :, :]
    )
    logical_node_ids, node_in_domain = plan.layout.flat_indices(logical_coordinates)
    node_valid = closure_groups.group_active[:, None] & node_in_domain & successful
    logical_node_ids = jnp.where(node_valid, logical_node_ids, 0)

    generation = jnp.asarray(0, dtype=jnp.int32)
    if previous is not None:
        if previous.plan.plan_id != plan.plan_id:
            raise ValueError("previous topology belongs to another plan.")
        key_transition = align_key_groups(previous.groups, closure_groups)
        generation = previous.generation + (
            key_transition.topology_changed & successful
        ).astype(jnp.int32)

    evidence = SparseBlockBuildEvidence(
        requested_sites=requested_sites,
        valid_sites=valid_sites,
        invalid_sites=invalid_sites,
        raw_required_blocks=raw_required_blocks,
        required_blocks=closure_groups.evidence.required_groups,
        block_capacity=jnp.asarray(plan.block_capacity, dtype=jnp.int32),
        closure_complete=raw_success & closure_success & extra_closure_ok,
        overflow=raw_overflow | closure_groups.evidence.group_overflow,
        successful=successful,
    )
    return SparseBlockTopologyState(
        plan=plan,
        groups=closure_groups,
        block_coordinates=block_coordinates,
        logical_node_ids=logical_node_ids,
        node_valid=node_valid,
        generation=generation,
        evidence=evidence,
    )


class BlockSparseMPMNodalStoragePlan(AbstractMPMNodalStoragePlan):
    """Operational MPM storage on canonical sparse tensor blocks."""

    topology_plan: SparseBlockTopologyPlan
    storage_id: str = eqx.field(static=True)

    @checked
    def __init__(self, topology_plan: SparseBlockTopologyPlan, /) -> None:
        self.topology_plan = topology_plan
        self.storage_id = canonical_fingerprint(
            {
                "kind": "block-sparse-mpm-storage",
                "topology": topology_plan.plan_id,
            }
        )

    @property
    def storage_capacity(self) -> int:
        return self.topology_plan.storage_capacity

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return self.topology_plan.layout.shape

    def _supports_base_block_closure(
        self,
        route_width: int,
        /,
        *,
        axis_stencil_widths: tuple[int, ...] | None = None,
        allow_base_block_closure: bool = True,
    ) -> bool:
        if not allow_base_block_closure:
            return False
        plan = self.topology_plan
        block_shape = plan.block_shape
        grid_shape = plan.layout.shape
        block_grid_shape = plan.block_grid_shape
        for g_size, b_size, b_count, is_periodic in zip(
            grid_shape, block_shape, block_grid_shape, plan.periodic_axes, strict=True
        ):
            if is_periodic and b_count > 1 and g_size % b_size != 0:
                return False
        if axis_stencil_widths is not None:
            if len(axis_stencil_widths) != plan.dimension:
                return False
            return all(
                b_size >= max(2, width - 1)
                for b_size, width in zip(block_shape, axis_stencil_widths, strict=True)
            )
        dimension = plan.dimension
        width = round(route_width ** (1.0 / dimension))
        if width < 1 or width**dimension != route_width:
            return False
        return all(b_size >= max(2, width - 1) for b_size in block_shape)

    def _build_general_state(
        self,
        routes: ParticleGridSplatState,
        previous: SparseBlockTopologyState | None,
        extra_logical_indices: Array | None,
        extra_valid: Array | None,
    ) -> BlockSparseMPMStorageState:
        plan = self.topology_plan
        logical = routes.stencil.indices.reshape((-1,))
        requested = routes.stencil.valid.reshape((-1,))
        if extra_logical_indices is not None and extra_valid is not None:
            logical = jnp.concatenate((logical, extra_logical_indices))
            requested = jnp.concatenate((requested, extra_valid))
        keys, _, _, in_domain = _site_parts_strict(plan, logical)
        site_valid = requested & in_domain
        raw_groups = KeyGroupPlan(
            logical.size, plan.block_capacity, plan.key_upper_bound
        ).build(keys, site_valid)
        safe_raw_keys = jnp.where(raw_groups.group_active, raw_groups.group_keys, 0)
        raw_coords = plan._decode_block_keys(safe_raw_keys)
        expanded_coords, expanded_valid_2d = _expand_block_coordinates(
            raw_coords,
            raw_groups.group_active,
            plan.closure_offsets.astype(jnp.int32),
            plan.block_grid_shape,
            plan.periodic_axes,
        )
        expanded_keys = _encode_block_coordinates_strict(plan, expanded_coords).reshape(
            (-1,)
        )
        expanded_valid = expanded_valid_2d.reshape((-1,))
        closure_groups = KeyGroupPlan(
            expanded_keys.size, plan.block_capacity, plan.key_upper_bound
        ).build(expanded_keys, expanded_valid)
        topology = _assemble_sparse_topology(
            plan,
            closure_groups,
            previous,
            requested_sites=jnp.sum(requested, dtype=jnp.int32),
            valid_sites=jnp.sum(site_valid, dtype=jnp.int32),
            invalid_sites=jnp.sum(requested & ~in_domain, dtype=jnp.int32),
            raw_required_blocks=raw_groups.evidence.required_groups,
            raw_success=raw_groups.evidence.successful,
            raw_overflow=raw_groups.evidence.group_overflow,
            domain_success=jnp.all(~requested | in_domain),
            extra_closure_ok=jnp.asarray(True),
        )
        mapped = self.mapped_stencil(routes, topology)
        return BlockSparseMPMStorageState(topology=topology, mapped_stencil=mapped)

    def _build_unit_closure_state(
        self,
        routes: ParticleGridSplatState,
        previous: SparseBlockTopologyState | None,
        extra_logical_indices: Array | None,
        extra_valid: Array | None,
        local_slots: Array,
        slot_valid: Array,
        particle_valid: Array,
        base_block_coords: Array,
        slot_block_deltas: Array,
        fits_unit_closure: Array,
        in_domain: Array,
    ) -> BlockSparseMPMStorageState:
        plan = self.topology_plan
        requested = routes.stencil.valid
        particle_count = routes.stencil.indices.shape[0]
        base_keys = _encode_block_coordinates_strict(plan, base_block_coords)
        base_groups = KeyGroupPlan(
            particle_count,
            plan.block_capacity,
            plan.key_upper_bound,
        ).build(base_keys, particle_valid)
        (
            unit_keys,
            unit_valid,
            closure_groups,
            raw_required_blocks,
            raw_success,
            raw_overflow,
            extra_requested_count,
            extra_valid_count,
            extra_invalid_count,
            extra_domain_success,
            delta_in_unit,
            neighbor_index,
            base_slot,
        ) = _expand_touched_closure_groups(
            plan,
            base_groups,
            slot_block_deltas,
            slot_valid,
            extra_logical_indices,
            extra_valid,
        )
        topology = _assemble_sparse_topology(
            plan,
            closure_groups,
            previous,
            requested_sites=jnp.sum(requested, dtype=jnp.int32) + extra_requested_count,
            valid_sites=jnp.sum(slot_valid, dtype=jnp.int32) + extra_valid_count,
            invalid_sites=jnp.sum(requested & ~in_domain, dtype=jnp.int32)
            + extra_invalid_count,
            raw_required_blocks=raw_required_blocks,
            raw_success=raw_success,
            raw_overflow=raw_overflow,
            domain_success=jnp.all(~requested | in_domain) & extra_domain_success,
            extra_closure_ok=fits_unit_closure,
        )
        successful = topology.evidence.successful

        # Look up only block_capacity * 2^d touched neighbor block keys, then map
        # all N_p * R stencil slots to compact storage indices in O(1) gather.
        neighbor_lookup = closure_groups.lookup(unit_keys, valid=unit_valid)
        base_slot_valid = base_groups.item_group_slots >= 0
        slot_block_slots = neighbor_lookup.group_slots[base_slot[:, None], neighbor_index]
        slot_supported = (
            base_slot_valid[:, None]
            & neighbor_lookup.supported[base_slot[:, None], neighbor_index]
            & slot_valid
            & delta_in_unit
            & successful
        )
        storage_slots = jnp.where(
            slot_supported,
            slot_block_slots * plan.sites_per_block + local_slots,
            0,
        ).astype(jnp.int32)
        mapped = GatherStencil(
            indices=storage_slots,
            weights=routes.stencil.weights,
            source_size=self.storage_capacity,
            valid=requested & slot_supported,
            support=routes.stencil.support
            & jnp.all(~requested | slot_supported, axis=-1),
            case_shape=routes.stencil.case_shape,
        )
        return BlockSparseMPMStorageState(topology=topology, mapped_stencil=mapped)

    def _build_base_block_state(
        self,
        routes: ParticleGridSplatState,
        previous: SparseBlockTopologyState | None,
        extra_logical_indices: Array | None,
        extra_valid: Array | None,
    ) -> BlockSparseMPMStorageState:
        (
            local_slots,
            slot_valid,
            particle_valid,
            base_block_coords,
            slot_block_deltas,
            fits_unit_closure,
            in_domain,
        ) = _compute_base_block_geometry(
            self.topology_plan, routes.stencil.indices, routes.stencil.valid
        )
        return jax.lax.cond(
            fits_unit_closure,
            lambda _: self._build_unit_closure_state(
                routes,
                previous,
                extra_logical_indices,
                extra_valid,
                local_slots,
                slot_valid,
                particle_valid,
                base_block_coords,
                slot_block_deltas,
                fits_unit_closure,
                in_domain,
            ),
            lambda _: self._build_general_state(
                routes, previous, extra_logical_indices, extra_valid
            ),
            operand=None,
        )

    def build_state(
        self,
        routes: ParticleGridSplatState,
        previous: SparseBlockTopologyState | BlockSparseMPMStorageState | None = None,
        /,
        *,
        extra_logical_indices: ArrayLike | None = None,
        extra_valid: ArrayLike | None = None,
        assignment: AbstractStructuredSplatAssignment | None = None,
    ) -> BlockSparseMPMStorageState:
        """Build canonical active blocks and precompute ``mapped_stencil`` once."""
        prev_topology = None if previous is None else _unwrap_topology(previous)
        extra_idx = (
            None
            if extra_logical_indices is None
            else jnp.asarray(extra_logical_indices, dtype=jnp.int32).reshape((-1,))
        )
        extra_mask = (
            None
            if extra_valid is None
            else jnp.asarray(extra_valid, dtype=jnp.bool_).reshape((-1,))
        )
        if (extra_idx is None) != (extra_mask is None):
            raise ValueError(
                "extra_logical_indices and extra_valid must be supplied together."
            )
        allow_closure, axis_widths = _assignment_closure_info(
            assignment, self.topology_plan.dimension
        )
        if self._supports_base_block_closure(
            routes.stencil.indices.shape[1],
            axis_stencil_widths=axis_widths,
            allow_base_block_closure=allow_closure,
        ):
            return self._build_base_block_state(
                routes, prev_topology, extra_idx, extra_mask
            )
        return self._build_general_state(routes, prev_topology, extra_idx, extra_mask)

    def build(
        self,
        routes: ParticleGridSplatState,
        previous: SparseBlockTopologyState | BlockSparseMPMStorageState | None = None,
        /,
    ) -> SparseBlockTopologyState:
        """Build canonical sparse block topology via base-block ``{0, 1}^d`` expansion."""
        return self.build_state(routes, previous).topology

    def mapped_stencil(
        self,
        routes: ParticleGridSplatState,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState,
        /,
    ) -> GatherStencil:
        topology_ = _unwrap_topology(topology)
        plan = self.topology_plan
        requested = routes.stencil.valid
        keys, local_slots, _, in_domain = _site_parts_strict(plan, routes.stencil.indices)
        group_lookup = topology_.groups.lookup(keys, valid=requested & in_domain)
        supported = (
            group_lookup.supported & requested & in_domain & topology_.evidence.successful
        )
        storage_slots = jnp.where(
            supported,
            group_lookup.group_slots * plan.sites_per_block + local_slots,
            0,
        ).astype(jnp.int32)
        return GatherStencil(
            indices=storage_slots,
            weights=routes.stencil.weights,
            source_size=self.storage_capacity,
            valid=requested & supported,
            support=routes.stencil.support & jnp.all(~requested | supported, axis=-1),
            case_shape=routes.stencil.case_shape,
        )

    def mapped_routes(
        self,
        routes: ParticleGridSplatState,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState,
        /,
        *,
        mapped_stencil: GatherStencil | None = None,
    ) -> ParticleGridSplatState:
        topology_ = _unwrap_topology(topology)
        if mapped_stencil is not None:
            stencil = mapped_stencil
        elif isinstance(topology, BlockSparseMPMStorageState):
            stencil = topology.mapped_stencil
        else:
            stencil = self.mapped_stencil(routes, topology_)
        successful = (
            routes.successful
            & topology_.evidence.successful
            & jnp.all(~routes.stencil.valid | stencil.valid)
        )
        mapped = eqx.tree_at(lambda value: value.stencil, routes, stencil)
        return eqx.tree_at(lambda value: value.successful, mapped, successful)

    def target_measure(
        self, topology: SparseBlockTopologyState | BlockSparseMPMStorageState, /
    ) -> Array:
        topology_ = _unwrap_topology(topology)
        logical = topology_.logical_node_ids.reshape((-1,))
        valid = topology_.node_valid.reshape((-1,))
        measure, supported = self.topology_plan.layout.measure_at(logical)
        return jnp.where(valid & supported, measure, 1.0)

    def coordinates(
        self, topology: SparseBlockTopologyState | BlockSparseMPMStorageState, /
    ) -> Array:
        topology_ = _unwrap_topology(topology)
        logical = topology_.logical_node_ids.reshape((-1,))
        valid = topology_.node_valid.reshape((-1,))
        coordinates, supported = self.topology_plan.layout.coordinates_at(logical)
        return jnp.where((valid & supported)[:, None], coordinates, 0.0)

    def deposit_content(
        self,
        splat: PreparedParticleGridSplat,
        routes: ParticleGridSplatState,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState,
        content: ArrayLike,
        /,
        *,
        mapped_stencil: GatherStencil | None = None,
    ) -> SplatDepositResult:
        topology_ = _unwrap_topology(topology)
        if mapped_stencil is not None:
            mapped = mapped_stencil
        elif isinstance(topology, BlockSparseMPMStorageState):
            mapped = topology.mapped_stencil
        else:
            mapped = self.mapped_stencil(routes, topology_)
        return splat.deposit_content_mapped(
            routes,
            content,
            mapped,
            self.target_measure(topology_),
            target_valid=topology_.node_valid.reshape((-1,)),
        )

    def scatter_route_payload(
        self,
        splat: PreparedParticleGridSplat,
        routes: ParticleGridSplatState,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState,
        payload: ArrayLike,
        /,
        *,
        mapped_stencil: GatherStencil | None = None,
    ) -> SplatRouteScatterResult:
        topology_ = _unwrap_topology(topology)
        if mapped_stencil is not None:
            mapped = mapped_stencil
        elif isinstance(topology, BlockSparseMPMStorageState):
            mapped = topology.mapped_stencil
        else:
            mapped = self.mapped_stencil(routes, topology_)
        return splat.scatter_route_payload_mapped(
            routes,
            payload,
            mapped,
        )

    def pack(
        self,
        dense: ArrayLike,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState | None,
        /,
    ) -> Array:
        if topology is None:
            raise ValueError("Block-sparse packing requires a topology state.")
        topology_ = _unwrap_topology(topology)
        value = jnp.asarray(dense)
        if value.shape[: len(self.grid_shape)] != self.grid_shape:
            raise ValueError("Dense MPM storage has the wrong grid prefix.")
        trailing = value.shape[len(self.grid_shape) :]
        flat = value.reshape((prod(self.grid_shape),) + trailing)
        logical = topology_.logical_node_ids.reshape((-1,))
        valid = topology_.node_valid.reshape((-1,))
        packed = flat[logical]
        return jnp.where(
            valid.reshape(valid.shape + (1,) * len(trailing)),
            packed,
            jnp.zeros((), dtype=packed.dtype),
        )

    def unpack(
        self,
        compact: ArrayLike,
        topology: SparseBlockTopologyState | BlockSparseMPMStorageState | None,
        /,
    ) -> Array:
        if topology is None:
            raise ValueError("Block-sparse unpacking requires a topology state.")
        topology_ = _unwrap_topology(topology)
        value = jnp.asarray(compact)
        if value.ndim < 1 or value.shape[0] != self.storage_capacity:
            raise ValueError("Compact MPM storage has the wrong storage capacity.")
        logical = topology_.logical_node_ids.reshape((-1,))
        valid = topology_.node_valid.reshape((-1,))
        trailing = value.shape[1:]
        flat = jnp.zeros((prod(self.grid_shape),) + trailing, dtype=value.dtype)
        payload = jnp.where(
            valid.reshape(valid.shape + (1,) * len(trailing)),
            value,
            jnp.zeros((), dtype=value.dtype),
        )
        flat = flat.at[jnp.where(valid, logical, 0)].add(payload)
        return flat.reshape(self.grid_shape + trailing)


__all__ = [
    "AbstractMPMNodalStoragePlan",
    "BlockSparseMPMNodalStoragePlan",
    "BlockSparseMPMStorageState",
    "BoxFaceBoundaryKind",
    "DenseMPMNodalStoragePlan",
    "SparseBoxBoundaryPlan",
]
