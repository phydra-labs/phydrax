#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import prod
from typing import Any, assert_never, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jax.typing import ArrayLike

from phydrax import ein

from ..._execution_runtime import ExecutionGroup
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, parse
from .._conservation_boundary import PrescribedNormalFluxBoundary
from ._closure import FaceFluxContext
from ._dynamics import (
    evaluate_cartesian_numerical_flux,
    PreparedFiniteVolumeDynamics,
    reconstruct_cartesian_ghosted_axis,
)
from ._halo import (
    _extend_face_slice_along_padded_axes,
    _full_halo_axis_order,
    _is_no_slip_wall_boundary,
    _system_momentum_slice,
)
from ._high_resolution import NonuniformWENOReconstructionPlan
from ._mapped import MappedFiniteVolumeDiscretization
from ._physical_boundaries import PrescribedHeatFluxWallBoundary
from ._rarefied_wall import MaxwellSmoluchowskiContinuumWallPlan
from ._riemann import AbstractArbitraryNormalNumericalFluxPlan, AbstractNumericalFluxPlan
from ._viscous import (
    _cell_gradient_from_diamond_faces,
    _cell_gradient_from_thin_layer_faces,
    _diamond_face_gradients_from_full_halo,
    _face_scoped_system,
    _solve_mapped_least_squares_gradient,
    _thin_layer_face_data,
    _WALL_DISTANCE_FLOOR,
)


DistributedHaloMode: TypeAlias = Literal["shard-map", "gspmd"]


class _ShardMeshSpec(NamedTuple):
    dimension: int
    split_factors: tuple[int, ...]
    mesh_axis_names: tuple[str, ...]


class _AxisFaces(NamedTuple):
    centers: Array
    measures: Array
    areas: Array


class _LocalShardGeometry(NamedTuple):
    cell_centers: Array
    cell_volumes: Array
    effective_volumes: Array
    coords: tuple[Array, ...]
    widths: tuple[Array, ...]
    face_centers: tuple[Array, ...]
    face_measures: tuple[Array, ...]
    face_areas: tuple[Array, ...]


class _PreparedShardInputs(NamedTuple):
    cell_spec: PartitionSpec
    vec_spec: PartitionSpec
    axis_coords: tuple[Array, ...]
    axis_widths: tuple[Array, ...]
    axis_specs: tuple[PartitionSpec, ...]
    fm_lower: tuple[Array, ...]
    fc_lower: tuple[Array, ...]
    fa_lower: tuple[Array, ...]
    fm_upper: tuple[Array | None, ...]
    fc_upper: tuple[Array | None, ...]
    fa_upper: tuple[Array | None, ...]
    fm_upper_specs: tuple[PartitionSpec | None, ...]
    vec_upper_specs: tuple[PartitionSpec | None, ...]
    dynamic_args: Any
    static_args: Any
    args_spec: Any


@eqx.filter_jit
def _distributed_residual(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    state: Array,
    args: Any,
    /,
) -> Array:
    return dynamics(time, state, args)


@eqx.filter_jit
def _shard_map_distributed_residual(
    decomposition: PreparedFiniteVolumeDecomposition,
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    state: Array,
    args: Any,
    /,
) -> Array:
    discretization = dynamics.discretization
    dimension = len(decomposition.plan.global_shape)
    prepared = decomposition._prepare_shard_map_inputs(dynamics, args)
    mesh_spec = _ShardMeshSpec(
        dimension=dimension,
        split_factors=decomposition.plan.split_factors,
        mesh_axis_names=decomposition.mesh_axis_names,
    )

    def _local_kernel(
        local_time: Array,
        local_state: Array,
        local_cell_centers: Array,
        local_cell_volumes: Array,
        local_effective_volumes: Array,
        local_coords: tuple[Array, ...],
        local_widths: tuple[Array, ...],
        local_fm_lower: tuple[Array, ...],
        local_fc_lower: tuple[Array, ...],
        local_fa_lower: tuple[Array, ...],
        local_fm_upper: tuple[Array | None, ...],
        local_fc_upper: tuple[Array | None, ...],
        local_fa_upper: tuple[Array | None, ...],
        local_dynamic_args: Any,
    ) -> Array:
        geometry = _build_local_geometry(
            dynamics,
            mesh_spec,
            local_cell_centers,
            local_cell_volumes,
            local_effective_volumes,
            local_coords,
            local_widths,
            local_fm_lower,
            local_fc_lower,
            local_fa_lower,
            local_fm_upper,
            local_fc_upper,
            local_fa_upper,
        )
        return _evaluate_local_shard_residual(
            dynamics,
            mesh_spec,
            prepared.static_args,
            local_time,
            local_state,
            geometry,
            local_dynamic_args,
        )

    mapped_fn = jax.shard_map(
        _local_kernel,
        mesh=decomposition.mesh,
        in_specs=(
            PartitionSpec(),
            prepared.vec_spec,
            prepared.vec_spec,
            prepared.cell_spec,
            prepared.cell_spec,
            prepared.axis_specs,
            prepared.axis_specs,
            (prepared.cell_spec,) * dimension,
            (prepared.vec_spec,) * dimension,
            (prepared.vec_spec,) * dimension,
            prepared.fm_upper_specs,
            prepared.vec_upper_specs,
            prepared.vec_upper_specs,
            prepared.args_spec,
        ),
        out_specs=prepared.vec_spec,
        check_vma=False,
    )
    return mapped_fn(
        time,
        state,
        discretization.cell_centers,
        discretization.cell_volumes,
        dynamics.effective_volumes,
        prepared.axis_coords,
        prepared.axis_widths,
        prepared.fm_lower,
        prepared.fc_lower,
        prepared.fa_lower,
        prepared.fm_upper,
        prepared.fc_upper,
        prepared.fa_upper,
        prepared.dynamic_args,
    )


def _build_local_geometry(
    dynamics: PreparedFiniteVolumeDynamics,
    mesh_spec: _ShardMeshSpec,
    local_cell_centers: Array,
    local_cell_volumes: Array,
    local_effective_volumes: Array,
    local_coords: tuple[Array, ...],
    local_widths: tuple[Array, ...],
    local_fm_lower: tuple[Array, ...],
    local_fc_lower: tuple[Array, ...],
    local_fa_lower: tuple[Array, ...],
    local_fm_upper: tuple[Array | None, ...],
    local_fc_upper: tuple[Array | None, ...],
    local_fa_upper: tuple[Array | None, ...],
    /,
) -> _LocalShardGeometry:
    axes = dynamics.discretization.grid.structured_axes
    face_measures = tuple(
        _assemble_local_faces(
            local_fm_lower[axis],
            local_fm_upper[axis],
            axis,
            mesh_spec.split_factors[axis],
            mesh_spec.mesh_axis_names[axis],
            axes[axis].periodic,
        )
        for axis in range(mesh_spec.dimension)
    )
    face_centers = tuple(
        _assemble_local_faces(
            local_fc_lower[axis],
            local_fc_upper[axis],
            axis,
            mesh_spec.split_factors[axis],
            mesh_spec.mesh_axis_names[axis],
            axes[axis].periodic,
        )
        for axis in range(mesh_spec.dimension)
    )
    face_areas = tuple(
        _assemble_local_faces(
            local_fa_lower[axis],
            local_fa_upper[axis],
            axis,
            mesh_spec.split_factors[axis],
            mesh_spec.mesh_axis_names[axis],
            axes[axis].periodic,
        )
        for axis in range(mesh_spec.dimension)
    )
    return _LocalShardGeometry(
        cell_centers=local_cell_centers,
        cell_volumes=local_cell_volumes,
        effective_volumes=local_effective_volumes,
        coords=local_coords,
        widths=local_widths,
        face_centers=face_centers,
        face_measures=face_measures,
        face_areas=face_areas,
    )


def _evaluate_local_shard_residual(
    dynamics: PreparedFiniteVolumeDynamics,
    mesh_spec: _ShardMeshSpec,
    static_args: Any,
    local_time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    local_dynamic_args: Any,
    /,
) -> Array:
    local_args = eqx.combine(local_dynamic_args, static_args)
    precision = dynamics.precision
    time_dec = precision.decision(local_time)
    recon_state = precision.reconstruction(local_state)
    residual = jnp.zeros(local_state.shape, dtype=jnp.dtype(precision.reduction_dtype))
    for axis in range(mesh_spec.dimension):
        normal_flux = _local_axis_inviscid_flux(
            dynamics,
            local_time,
            local_state,
            recon_state,
            geometry,
            axis,
            mesh_spec,
            local_args,
        )
        integrated = precision.reduction(normal_flux) * precision.reduction(
            geometry.face_measures[axis][..., None]
        )
        difference = _face_difference(integrated, axis)
        residual = precision.reduction(
            residual
            - precision.reduction(difference) / geometry.effective_volumes[..., None]
        )
    residual = precision.reduction(precision.storage(residual))
    if dynamics.source is not None:
        source_val = precision.storage(
            precision.flux(
                dynamics.source(
                    time_dec,
                    precision.flux(local_state),
                    precision.flux(geometry.cell_centers),
                    local_args,
                )
            )
        )
        residual = residual + precision.reduction(source_val)
    if dynamics.method.viscous is not None:
        viscous_res = _local_viscous_residual(
            dynamics,
            local_time,
            precision.flux(local_state),
            geometry,
            mesh_spec,
            local_args,
        )
        residual = residual + precision.reduction(viscous_res)
    return precision.storage(residual)


def _face_difference(integrated: Array, axis: int, /) -> Array:
    low = [slice(None)] * integrated.ndim
    high = [slice(None)] * integrated.ndim
    low[axis] = slice(0, integrated.shape[axis] - 1)
    high[axis] = slice(1, integrated.shape[axis])
    return integrated[tuple(high)] - integrated[tuple(low)]


def _ppermute_neighbor_slices(
    moved: Array,
    depth: int,
    split: int,
    mesh_axis: str,
    /,
) -> tuple[Array, Array]:
    perm_right = tuple((index, (index + 1) % split) for index in range(split))
    perm_left = tuple((index, (index - 1) % split) for index in range(split))
    recv_lower = jax.lax.ppermute(moved[-depth:], mesh_axis, perm_right)
    recv_upper = jax.lax.ppermute(moved[:depth], mesh_axis, perm_left)
    return recv_lower, recv_upper


def _assemble_local_faces(
    lower: Array,
    upper: Array | None,
    axis: int,
    split: int,
    mesh_axis: str,
    periodic: bool,
    /,
) -> Array:
    first_slice = tuple(
        slice(0, 1) if ax == axis else slice(None) for ax in range(lower.ndim)
    )
    if split == 1:
        if periodic:
            top = lower[first_slice]
        else:
            if upper is None:
                raise RuntimeError("Bounded local face assembly requires upper face.")
            top = upper
    else:
        perm_left = tuple((index, (index - 1) % split) for index in range(split))
        recv_top = jax.lax.ppermute(lower[first_slice], mesh_axis, perm_left)
        if periodic:
            top = recv_top
        else:
            if upper is None:
                raise RuntimeError("Bounded local face assembly requires upper face.")
            top = jnp.where(jax.lax.axis_index(mesh_axis) == split - 1, upper, recv_top)
    return jnp.concatenate((lower, top), axis=axis)


def _local_unit_normals(
    area_vector: Array,
    measure: Array,
    allow_degenerate: bool,
    /,
) -> Array:
    if allow_degenerate:
        nonzero = measure > 0.0
        safe_measure = jnp.where(nonzero, measure, jnp.ones_like(measure))
        return jnp.where(
            nonzero[..., None],
            area_vector / safe_measure[..., None],
            jnp.zeros_like(area_vector),
        )
    return area_vector / measure[..., None]


def _local_outward_normal(
    discretization: Any,
    faces: _AxisFaces,
    axis: int,
    side: str,
    allow_degenerate: bool,
    /,
) -> Array:
    if not isinstance(discretization, MappedFiniteVolumeDiscretization):
        return discretization.outward_normal(axis, side)
    face_idx = 0 if side == "lower" else faces.centers.shape[axis] - 1
    face_area = jnp.take(faces.areas, face_idx, axis=axis)
    face_measure = jnp.take(faces.measures, face_idx, axis=axis)
    sign = -1.0 if side == "lower" else 1.0
    if allow_degenerate:
        nonzero = face_measure > 0.0
        safe_measure = jnp.where(nonzero, face_measure, jnp.ones_like(face_measure))
        fallback = jnp.broadcast_to(
            sign * jax.nn.one_hot(axis, face_area.shape[-1], dtype=face_area.dtype),
            face_area.shape,
        )
        return jnp.where(
            nonzero[..., None],
            sign * face_area / safe_measure[..., None],
            fallback,
        )
    return sign * face_area / face_measure[..., None]


def _pad_sharded_coords(
    local_coords: Array | None,
    structured_axis: Any,
    depth: int,
    split: int,
    mesh_axis: str,
    /,
) -> Array | None:
    if local_coords is None:
        return None
    extent = structured_axis.bounds[1] - structured_axis.bounds[0]
    if split == 1:
        if structured_axis.periodic:
            lo = local_coords[-depth:] - extent
            hi = local_coords[:depth] + extent
        else:
            lo = (2.0 * structured_axis.bounds[0] - local_coords[:depth])[::-1]
            hi = (2.0 * structured_axis.bounds[1] - local_coords[-depth:])[::-1]
        return jnp.concatenate((lo, local_coords, hi))
    recv_lo, recv_hi = _ppermute_neighbor_slices(local_coords, depth, split, mesh_axis)
    shard_idx = jax.lax.axis_index(mesh_axis)
    if structured_axis.periodic:
        lo = jnp.where(shard_idx == 0, recv_lo - extent, recv_lo)
        hi = jnp.where(shard_idx == split - 1, recv_hi + extent, recv_hi)
    else:
        lo = jnp.where(
            shard_idx == 0,
            (2.0 * structured_axis.bounds[0] - local_coords[:depth])[::-1],
            recv_lo,
        )
        hi = jnp.where(
            shard_idx == split - 1,
            (2.0 * structured_axis.bounds[1] - local_coords[-depth:])[::-1],
            recv_hi,
        )
    return jnp.concatenate((lo, local_coords, hi))


def _pad_sharded_widths(
    local_widths: Array | None,
    periodic: bool,
    depth: int,
    split: int,
    mesh_axis: str,
    /,
) -> Array | None:
    if local_widths is None:
        return None
    if split == 1:
        if periodic:
            return jnp.concatenate(
                (local_widths[-depth:], local_widths, local_widths[:depth])
            )
        return jnp.concatenate(
            (local_widths[:depth][::-1], local_widths, local_widths[-depth:][::-1])
        )
    recv_lo, recv_hi = _ppermute_neighbor_slices(local_widths, depth, split, mesh_axis)
    if periodic:
        return jnp.concatenate((recv_lo, local_widths, recv_hi))
    shard_idx = jax.lax.axis_index(mesh_axis)
    lo = jnp.where(shard_idx == 0, local_widths[:depth][::-1], recv_lo)
    hi = jnp.where(shard_idx == split - 1, local_widths[-depth:][::-1], recv_hi)
    return jnp.concatenate((lo, local_widths, hi))


def _extend_sharded_face_slice(
    face_centers: Array,
    outward_normal: Array,
    adjacent_centers: Array,
    axis: int,
    padded_axes: tuple[int, ...],
    depth: int,
    mesh_spec: _ShardMeshSpec,
    /,
) -> tuple[Array, Array]:
    extended_centers = face_centers
    extended_normal = outward_normal
    for position, other_axis in enumerate(padded_axes):
        face_axis = other_axis if other_axis < axis else other_axis - 1
        ref_slice: list[slice] = [slice(None)] * adjacent_centers.ndim
        for remaining_axis in padded_axes[position + 1 :]:
            rem_face_axis = (
                remaining_axis if remaining_axis < axis else remaining_axis - 1
            )
            count = adjacent_centers.shape[rem_face_axis] - 2 * depth
            ref_slice[rem_face_axis] = slice(depth, depth + count)
        ref_centers = adjacent_centers[tuple(ref_slice)]
        ext_c_ref, ext_n_ref = _extend_face_slice_along_padded_axes(
            extended_centers,
            extended_normal,
            ref_centers,
            axis,
            (other_axis,),
            depth,
        )
        other_split = mesh_spec.split_factors[other_axis]
        if other_split == 1:
            extended_centers = ext_c_ref
            extended_normal = ext_n_ref
            continue
        other_mesh = mesh_spec.mesh_axis_names[other_axis]
        extended_centers = _merge_sharded_extension(
            extended_centers, ext_c_ref, face_axis, depth, other_split, other_mesh
        )
        if extended_normal.ndim > 1:
            extended_normal = _merge_sharded_extension(
                extended_normal, ext_n_ref, face_axis, depth, other_split, other_mesh
            )
    return extended_centers, extended_normal


def _merge_sharded_extension(
    interior: Array,
    reflected: Array,
    face_axis: int,
    depth: int,
    split: int,
    mesh_axis: str,
    /,
) -> Array:
    idx = jax.lax.axis_index(mesh_axis)
    moved = jnp.moveaxis(interior, face_axis, 0)
    ref_moved = jnp.moveaxis(reflected, face_axis, 0)
    recv_lo, recv_hi = _ppermute_neighbor_slices(moved, depth, split, mesh_axis)
    lo = jnp.where(idx == 0, ref_moved[:depth], recv_lo)
    hi = jnp.where(idx == split - 1, ref_moved[-depth:], recv_hi)
    return jnp.moveaxis(jnp.concatenate((lo, moved, hi), axis=0), 0, face_axis)


def _compute_sharded_boundary_side(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    moved: Array,
    c_moved: Array,
    faces: _AxisFaces,
    axis: int,
    side: str,
    depth: int,
    mesh_spec: _ShardMeshSpec,
    padded_axes: tuple[int, ...],
    local_args: Any,
    /,
) -> tuple[Array, Array]:
    discretization = dynamics.discretization
    allow_degenerate = (
        isinstance(discretization, MappedFiniteVolumeDiscretization)
        and discretization.allow_degenerate_faces
    )
    pair = dynamics.boundaries.pairs[axis]
    if pair is None:
        raise RuntimeError("Bounded sharded axis is missing a boundary pair.")
    boundary = pair.lower if side == "lower" else pair.upper
    face_idx = 0 if side == "lower" else faces.centers.shape[axis] - 1
    face_center = jnp.take(faces.centers, face_idx, axis=axis)
    normal = _local_outward_normal(discretization, faces, axis, side, allow_degenerate)
    if padded_axes:
        adj_centers = c_moved[0] if side == "lower" else c_moved[-1]
        face_center, normal = _extend_sharded_face_slice(
            face_center, normal, adj_centers, axis, padded_axes, depth, mesh_spec
        )
    state_layers: list[Array] = []
    center_layers: list[Array] = []
    for layer in range(depth):
        cell_idx = (
            min(layer, moved.shape[0] - 1)
            if side == "lower"
            else max(0, moved.shape[0] - 1 - layer)
        )
        interior = moved[cell_idx]
        ghost = (
            interior
            if isinstance(boundary, PrescribedNormalFluxBoundary)
            else boundary.exterior_state(
                dynamics.system,
                time,
                interior,
                face_center,
                normal,
                axis,
                local_args,
            )
        )
        state_layers.append(ghost)
        center_layers.append(2.0 * face_center - c_moved[cell_idx])
    if side == "lower":
        return (
            jnp.stack(tuple(reversed(state_layers)), axis=0),
            jnp.stack(tuple(reversed(center_layers)), axis=0),
        )
    return (
        jnp.stack(tuple(state_layers), axis=0),
        jnp.stack(tuple(center_layers), axis=0),
    )


def _pad_sharded_periodic_ends(
    dynamics: PreparedFiniteVolumeDynamics,
    moved: Array,
    c_moved: Array,
    axis: int,
    depth: int,
    mesh_spec: _ShardMeshSpec,
    /,
) -> tuple[Array, Array, Array, Array]:
    discretization = dynamics.discretization
    mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
    structured_axis = discretization.grid.structured_axes[axis]
    extent = structured_axis.bounds[1] - structured_axis.bounds[0]
    split = mesh_spec.split_factors[axis]
    mesh_axis = mesh_spec.mesh_axis_names[axis]
    if split == 1:
        lower = moved[-depth:]
        upper = moved[:depth]
        lower_c = c_moved[-depth:]
        upper_c = c_moved[:depth]
        if mapped:
            matching = tuple(
                seam for seam in discretization.periodic_seams if seam.axis == axis
            )
            if matching:
                seam = matching[0]
                mom_slice = _system_momentum_slice(dynamics.system)
                lower = seam.transform_conserved(
                    lower, inverse=True, momentum_slice=mom_slice
                )
                upper = seam.transform_conserved(upper, momentum_slice=mom_slice)
                lower_c = seam.image(lower_c, inverse=True)
                upper_c = seam.image(upper_c)
        else:
            shift = (
                jax.nn.one_hot(axis, mesh_spec.dimension, dtype=c_moved.dtype) * extent
            )
            lower_c = lower_c - shift
            upper_c = upper_c + shift
        return lower, upper, lower_c, upper_c
    lower, upper = _ppermute_neighbor_slices(moved, depth, split, mesh_axis)
    recv_lower_c, recv_upper_c = _ppermute_neighbor_slices(
        c_moved, depth, split, mesh_axis
    )
    if mapped:
        return lower, upper, recv_lower_c, recv_upper_c
    shard_idx = jax.lax.axis_index(mesh_axis)
    shift = jax.nn.one_hot(axis, mesh_spec.dimension, dtype=c_moved.dtype) * extent
    lower_c = jnp.where(shard_idx == 0, recv_lower_c - shift, recv_lower_c)
    upper_c = jnp.where(shard_idx == split - 1, recv_upper_c + shift, recv_upper_c)
    return lower, upper, lower_c, upper_c


def _pad_sharded_axis(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    padded_values: Array,
    padded_centers: Array,
    local_coords: Array | None,
    local_widths: Array | None,
    faces: _AxisFaces,
    axis: int,
    depth: int,
    mesh_spec: _ShardMeshSpec,
    padded_axes: tuple[int, ...],
    local_args: Any,
    /,
) -> tuple[Array, Array, Array | None, Array | None]:
    structured_axis = dynamics.discretization.grid.structured_axes[axis]
    split = mesh_spec.split_factors[axis]
    mesh_axis = mesh_spec.mesh_axis_names[axis]
    moved = jnp.moveaxis(padded_values, axis, 0)
    c_moved = jnp.moveaxis(padded_centers, axis, 0)
    if structured_axis.periodic:
        lower, upper, lower_c, upper_c = _pad_sharded_periodic_ends(
            dynamics, moved, c_moved, axis, depth, mesh_spec
        )
    elif split == 1:
        lower, lower_c = _compute_sharded_boundary_side(
            dynamics,
            time,
            moved,
            c_moved,
            faces,
            axis,
            "lower",
            depth,
            mesh_spec,
            padded_axes,
            local_args,
        )
        upper, upper_c = _compute_sharded_boundary_side(
            dynamics,
            time,
            moved,
            c_moved,
            faces,
            axis,
            "upper",
            depth,
            mesh_spec,
            padded_axes,
            local_args,
        )
    else:
        recv_lower, recv_upper = _ppermute_neighbor_slices(moved, depth, split, mesh_axis)
        recv_lower_c, recv_upper_c = _ppermute_neighbor_slices(
            c_moved, depth, split, mesh_axis
        )
        shard_idx = jax.lax.axis_index(mesh_axis)
        lower, lower_c = jax.lax.cond(
            shard_idx == 0,
            lambda _: _compute_sharded_boundary_side(
                dynamics,
                time,
                moved,
                c_moved,
                faces,
                axis,
                "lower",
                depth,
                mesh_spec,
                padded_axes,
                local_args,
            ),
            lambda _: (recv_lower, recv_lower_c),
            operand=None,
        )
        upper, upper_c = jax.lax.cond(
            shard_idx == split - 1,
            lambda _: _compute_sharded_boundary_side(
                dynamics,
                time,
                moved,
                c_moved,
                faces,
                axis,
                "upper",
                depth,
                mesh_spec,
                padded_axes,
                local_args,
            ),
            lambda _: (recv_upper, recv_upper_c),
            operand=None,
        )
    coords = _pad_sharded_coords(local_coords, structured_axis, depth, split, mesh_axis)
    widths = _pad_sharded_widths(
        local_widths, structured_axis.periodic, depth, split, mesh_axis
    )
    ghosted = jnp.moveaxis(jnp.concatenate((lower, moved, upper), axis=0), 0, axis)
    centers = jnp.moveaxis(jnp.concatenate((lower_c, c_moved, upper_c), axis=0), 0, axis)
    return ghosted, centers, coords, widths


def _sharded_face_args(
    local_args: Any,
    axis: int,
    split: int,
    mesh_axis: str,
    periodic: bool,
    pair: Any,
    /,
) -> Any:
    from ...equations._spalart_allmaras import SpalartAllmarasArguments

    if not isinstance(local_args, SpalartAllmarasArguments):
        return local_args
    distance = local_args.wall_distance
    floor = jnp.asarray(_WALL_DISTANCE_FLOOR, dtype=distance.dtype)
    if distance.ndim == 0:
        return SpalartAllmarasArguments(
            jnp.maximum(distance, floor), local_args.transport_args
        )
    moved = jnp.moveaxis(distance, axis, 0)
    if split == 1:
        lower_n = moved[-1:] if periodic else moved[:1]
        upper_n = moved[:1] if periodic else moved[-1:]
    else:
        lower_n, upper_n = _ppermute_neighbor_slices(moved, 1, split, mesh_axis)
    interior = 0.5 * (moved[:-1] + moved[1:])
    lower_face = 0.5 * (lower_n + moved[:1])
    upper_face = 0.5 * (moved[-1:] + upper_n)
    if not periodic:
        lower_is_wall = pair is not None and _is_no_slip_wall_boundary(pair.lower)
        upper_is_wall = pair is not None and _is_no_slip_wall_boundary(pair.upper)
        phys_lower = (
            jnp.full_like(moved[:1], floor)
            if lower_is_wall
            else jnp.maximum(moved[:1], floor)
        )
        phys_upper = (
            jnp.full_like(moved[-1:], floor)
            if upper_is_wall
            else jnp.maximum(moved[-1:], floor)
        )
        if split == 1:
            lower_face = phys_lower
            upper_face = phys_upper
        else:
            shard_idx = jax.lax.axis_index(mesh_axis)
            lower_face = jnp.where(shard_idx == 0, phys_lower, lower_face)
            upper_face = jnp.where(shard_idx == split - 1, phys_upper, upper_face)
    faces = jnp.concatenate((lower_face, interior, upper_face), axis=0)
    return SpalartAllmarasArguments(
        jnp.moveaxis(jnp.maximum(faces, floor), 0, axis),
        local_args.transport_args,
    )


def _override_wall_viscous_side(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    local_cell_grad: Array,
    geometry: _LocalShardGeometry,
    flux_array: Array,
    axis: int,
    side: str,
    boundary: MaxwellSmoluchowskiContinuumWallPlan | PrescribedHeatFluxWallBoundary,
    local_args: Any,
    /,
) -> Array:
    discretization = dynamics.discretization
    allow_degenerate = (
        isinstance(discretization, MappedFiniteVolumeDiscretization)
        and discretization.allow_degenerate_faces
    )
    face_index = 0 if side == "lower" else flux_array.shape[axis] - 1
    cell_index = 0 if side == "lower" else local_state.shape[axis] - 1
    sign = -1.0 if side == "lower" else 1.0
    interior = jnp.take(local_state, cell_index, axis=axis)
    interior_grad = jnp.take(local_cell_grad, cell_index, axis=axis)
    coordinates = jnp.take(geometry.face_centers[axis], face_index, axis=axis)
    faces = _AxisFaces(
        geometry.face_centers[axis],
        geometry.face_measures[axis],
        geometry.face_areas[axis],
    )
    normal = _local_outward_normal(discretization, faces, axis, side, allow_degenerate)
    face_flux = jnp.take(flux_array, face_index, axis=axis)
    if isinstance(boundary, MaxwellSmoluchowskiContinuumWallPlan):
        cell_center = jnp.take(geometry.cell_centers, cell_index, axis=axis)
        wall_distance = jnp.abs(jnp.sum((coordinates - cell_center) * normal, axis=-1))
        evaluation = boundary.evaluate_normal_flux(
            dynamics.system,
            interior,
            interior_grad,
            wall_distance,
            normal,
            local_args,
        )
        replacement = sign * evaluation.normal_diffusive_flux
    else:
        outward_heat = boundary.normal_heat_flux(
            time, interior, coordinates, normal, local_args
        )
        traction = face_flux[..., dynamics.system.momentum_slice]
        mechanical = jnp.sum(boundary.wall_velocity * traction, axis=-1)
        replacement = face_flux.at[..., dynamics.system.energy_index].set(
            mechanical + sign * outward_heat
        )
    idx: list[slice | int] = [slice(None)] * flux_array.ndim
    idx[axis] = face_index
    return flux_array.at[tuple(idx)].set(replacement)


def _apply_local_wall_viscous_overrides(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    local_cell_grad: Array,
    geometry: _LocalShardGeometry,
    face_fluxes: tuple[Array, ...],
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> tuple[Array, ...]:
    output = list(face_fluxes)
    for axis, pair in enumerate(dynamics.boundaries.pairs):
        if pair is None:
            continue
        split = mesh_spec.split_factors[axis]
        mesh_axis = mesh_spec.mesh_axis_names[axis]
        for side, boundary in (("lower", pair.lower), ("upper", pair.upper)):
            if not isinstance(
                boundary,
                (MaxwellSmoluchowskiContinuumWallPlan, PrescribedHeatFluxWallBoundary),
            ):
                continue
            current_flux = output[axis]
            if split == 1:
                output[axis] = _override_wall_viscous_side(
                    dynamics,
                    time,
                    local_state,
                    local_cell_grad,
                    geometry,
                    current_flux,
                    axis,
                    side,
                    boundary,
                    local_args,
                )
            else:
                target_shard = 0 if side == "lower" else split - 1
                output[axis] = jax.lax.cond(
                    jax.lax.axis_index(mesh_axis) == target_shard,
                    lambda flux_arr, _ax=axis, _s=side, _b=boundary: (
                        _override_wall_viscous_side(
                            dynamics,
                            time,
                            local_state,
                            local_cell_grad,
                            geometry,
                            flux_arr,
                            _ax,
                            _s,
                            _b,
                            local_args,
                        )
                    ),
                    lambda value: value,
                    current_flux,
                )
    return tuple(output)


def _local_mapped_cell_gradient(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> Array:
    dimension = mesh_spec.dimension
    local_shape = local_state.shape[:-1]
    matrix = jnp.zeros(local_shape + (dimension, dimension), dtype=local_state.dtype)
    rhs = jnp.zeros(
        local_shape + (dynamics.system.component_count, dimension),
        dtype=local_state.dtype,
    )
    for axis in range(dimension):
        faces = _AxisFaces(
            geometry.face_centers[axis],
            geometry.face_measures[axis],
            geometry.face_areas[axis],
        )
        g_vals, g_centers, _, _ = _pad_sharded_axis(
            dynamics,
            time,
            local_state,
            geometry.cell_centers,
            None,
            None,
            faces,
            axis,
            1,
            mesh_spec,
            (),
            local_args,
        )
        m_vals = jnp.moveaxis(g_vals, axis, 0)
        m_centers = jnp.moveaxis(g_centers, axis, 0)
        count = local_shape[axis]
        cur_v = m_vals[1 : 1 + count]
        cur_c = m_centers[1 : 1 + count]
        for offset in (-1, 1):
            nbr_v = m_vals[1 + offset : 1 + count + offset]
            nbr_c = m_centers[1 + offset : 1 + count + offset]
            disp = jnp.moveaxis(nbr_c - cur_c, 0, axis)
            diff = jnp.moveaxis(nbr_v - cur_v, 0, axis)
            matrix = matrix + disp[..., :, None] * disp[..., None, :]
            rhs = rhs + diff[..., :, None] * disp[..., None, :]
    return _solve_mapped_least_squares_gradient(matrix, rhs, dimension)


def _local_structured_cell_gradient(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> Array:
    local_shape = local_state.shape[:-1]
    derivatives: list[Array] = []
    for axis in range(mesh_spec.dimension):
        faces = _AxisFaces(
            geometry.face_centers[axis],
            geometry.face_measures[axis],
            geometry.face_areas[axis],
        )
        g_vals, _, g_coords, _ = _pad_sharded_axis(
            dynamics,
            time,
            local_state,
            geometry.cell_centers,
            geometry.coords[axis],
            None,
            faces,
            axis,
            1,
            mesh_spec,
            (),
            local_args,
        )
        if g_coords is None:
            raise RuntimeError("Structured cell-averaged gradient needs coords.")
        m_vals = jnp.moveaxis(g_vals, axis, 0)
        count = local_shape[axis]
        denom = g_coords[2 : 2 + count] - g_coords[:count]
        shape = (count,) + (1,) * (m_vals.ndim - 1)
        grad_a = (m_vals[2 : 2 + count] - m_vals[:count]) / denom.reshape(shape)
        derivatives.append(jnp.moveaxis(grad_a, 0, axis))
    return jnp.stack(tuple(derivatives), axis=-1)


def _local_cell_averaged_viscous(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> tuple[tuple[Array, ...], Array, Array]:
    discretization = dynamics.discretization
    mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
    allow_degenerate = mapped and discretization.allow_degenerate_faces
    cell_grad = (
        _local_mapped_cell_gradient(
            dynamics, time, local_state, geometry, mesh_spec, local_args
        )
        if mapped
        else _local_structured_cell_gradient(
            dynamics, time, local_state, geometry, mesh_spec, local_args
        )
    )
    equation = dynamics.system.diffusion_evaluation(local_state, cell_grad, local_args)
    face_fluxes: list[Array] = []
    for axis in range(mesh_spec.dimension):
        split = mesh_spec.split_factors[axis]
        mesh_axis = mesh_spec.mesh_axis_names[axis]
        periodic = discretization.grid.structured_axes[axis].periodic
        m_flux = jnp.moveaxis(equation.flux, axis, 0)
        if split == 1:
            lo_n = m_flux[-1:] if periodic else m_flux[:1]
            hi_n = m_flux[:1] if periodic else m_flux[-1:]
        else:
            lo_n, hi_n = _ppermute_neighbor_slices(m_flux, 1, split, mesh_axis)
            if not periodic:
                idx = jax.lax.axis_index(mesh_axis)
                lo_n = jnp.where(idx == 0, m_flux[:1], lo_n)
                hi_n = jnp.where(idx == split - 1, m_flux[-1:], hi_n)
        tensor = jnp.moveaxis(
            jnp.concatenate(
                (
                    0.5 * (lo_n + m_flux[:1]),
                    0.5 * (m_flux[:-1] + m_flux[1:]),
                    0.5 * (m_flux[-1:] + hi_n),
                ),
                axis=0,
            ),
            0,
            axis,
        )
        if mapped:
            normal = _local_unit_normals(
                geometry.face_areas[axis],
                geometry.face_measures[axis],
                allow_degenerate,
            )
            face_fluxes.append(ein.contract("...cd,...d->...c", tensor, normal))
        else:
            face_fluxes.append(tensor[..., axis])
    return tuple(face_fluxes), cell_grad, equation.source


def _local_diamond_viscous(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> tuple[tuple[Array, ...], Array, Array]:
    discretization = dynamics.discretization
    system = dynamics.system
    mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
    allow_degenerate = mapped and discretization.allow_degenerate_faces
    dimension = mesh_spec.dimension
    axis_order = _full_halo_axis_order(discretization, dynamics.boundaries)
    padded_u = local_state
    padded_x = geometry.cell_centers
    padded_axes: list[int] = []
    for axis in axis_order:
        faces = _AxisFaces(
            geometry.face_centers[axis],
            geometry.face_measures[axis],
            geometry.face_areas[axis],
        )
        padded_u, padded_x, _, _ = _pad_sharded_axis(
            dynamics,
            time,
            padded_u,
            padded_x,
            None,
            None,
            faces,
            axis,
            1,
            mesh_spec,
            tuple(padded_axes),
            local_args,
        )
        padded_axes.append(axis)
    face_counts = tuple(count + 1 for count in local_state.shape[:-1])
    face_states, face_grads = _diamond_face_gradients_from_full_halo(
        padded_u, padded_x, face_counts
    )
    cell_grad = _cell_gradient_from_diamond_faces(
        face_grads, geometry.face_measures, (False,) * dimension
    )
    face_fluxes: list[Array] = []
    for axis in range(dimension):
        periodic = discretization.grid.structured_axes[axis].periodic
        face_args = _sharded_face_args(
            local_args,
            axis,
            mesh_spec.split_factors[axis],
            mesh_spec.mesh_axis_names[axis],
            periodic,
            dynamics.boundaries.pairs[axis],
        )
        face_system = _face_scoped_system(
            system, axis, periodic, include_periodic_endpoint=True
        )
        face_eval = face_system.diffusion_evaluation(
            face_states[axis], face_grads[axis], face_args
        )
        if mapped:
            normal = _local_unit_normals(
                geometry.face_areas[axis],
                geometry.face_measures[axis],
                allow_degenerate,
            )
            face_fluxes.append(ein.contract("...cd,...d->...c", face_eval.flux, normal))
        else:
            face_fluxes.append(face_eval.flux[..., axis])
    cell_source = system.diffusion_evaluation(local_state, cell_grad, local_args).source
    return tuple(face_fluxes), cell_grad, cell_source


def _local_thin_layer_viscous(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> tuple[tuple[Array, ...], Array, Array]:
    discretization = dynamics.discretization
    system = dynamics.system
    mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
    allow_degenerate = mapped and discretization.allow_degenerate_faces
    dimension = mesh_spec.dimension
    local_shape = local_state.shape[:-1]
    face_fluxes: list[Array] = []
    normal_derivs: list[Array] = []
    face_normals: list[Array] = []
    for axis in range(dimension):
        faces = _AxisFaces(
            geometry.face_centers[axis],
            geometry.face_measures[axis],
            geometry.face_areas[axis],
        )
        g_vals, g_centers, _, _ = _pad_sharded_axis(
            dynamics,
            time,
            local_state,
            geometry.cell_centers,
            None,
            None,
            faces,
            axis,
            1,
            mesh_spec,
            (),
            local_args,
        )
        nf = local_shape[axis] + 1
        u_m = jnp.moveaxis(g_vals, axis, 0)
        x_m = jnp.moveaxis(g_centers, axis, 0)
        u_l = jnp.moveaxis(u_m[:nf], 0, axis)
        u_r = jnp.moveaxis(u_m[1 : nf + 1], 0, axis)
        x_l = jnp.moveaxis(x_m[:nf], 0, axis)
        x_r = jnp.moveaxis(x_m[1 : nf + 1], 0, axis)
        if mapped:
            unit_normal = _local_unit_normals(
                geometry.face_areas[axis],
                geometry.face_measures[axis],
                allow_degenerate,
            )
        else:
            unit_normal = jnp.broadcast_to(
                jax.nn.one_hot(axis, dimension, dtype=local_state.dtype),
                geometry.face_measures[axis].shape + (dimension,),
            )
        u_f, grad_f, normal_deriv = _thin_layer_face_data(u_l, u_r, x_l, x_r, unit_normal)
        normal_derivs.append(normal_deriv)
        face_normals.append(unit_normal)
        periodic = discretization.grid.structured_axes[axis].periodic
        face_args = _sharded_face_args(
            local_args,
            axis,
            mesh_spec.split_factors[axis],
            mesh_spec.mesh_axis_names[axis],
            periodic,
            dynamics.boundaries.pairs[axis],
        )
        face_system = _face_scoped_system(
            system, axis, periodic, include_periodic_endpoint=True
        )
        face_eval = face_system.diffusion_evaluation(u_f, grad_f, face_args)
        if mapped:
            face_fluxes.append(
                ein.contract("...cd,...d->...c", face_eval.flux, unit_normal)
            )
        else:
            face_fluxes.append(face_eval.flux[..., axis])
    cell_grad = _cell_gradient_from_thin_layer_faces(
        tuple(normal_derivs),
        tuple(face_normals),
        geometry.face_measures,
        (False,) * dimension,
    )
    cell_source = system.diffusion_evaluation(local_state, cell_grad, local_args).source
    return tuple(face_fluxes), cell_grad, cell_source


def _local_viscous_residual(
    dynamics: PreparedFiniteVolumeDynamics,
    time: Array,
    local_state: Array,
    geometry: _LocalShardGeometry,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> Array:
    viscous = dynamics.method.viscous
    if viscous is None:
        return jnp.zeros_like(local_state)
    match viscous.gradient_scheme:
        case "cell-averaged":
            face_fluxes, cell_grad, cell_source = _local_cell_averaged_viscous(
                dynamics, time, local_state, geometry, mesh_spec, local_args
            )
        case "diamond":
            face_fluxes, cell_grad, cell_source = _local_diamond_viscous(
                dynamics, time, local_state, geometry, mesh_spec, local_args
            )
        case "thin-layer":
            face_fluxes, cell_grad, cell_source = _local_thin_layer_viscous(
                dynamics, time, local_state, geometry, mesh_spec, local_args
            )
        case invalid:
            assert_never(invalid)
    face_fluxes = _apply_local_wall_viscous_overrides(
        dynamics,
        time,
        local_state,
        cell_grad,
        geometry,
        face_fluxes,
        mesh_spec,
        local_args,
    )
    residual = cell_source
    for axis, flux in enumerate(face_fluxes):
        integrated = flux * geometry.face_measures[axis][..., None]
        difference = _face_difference(integrated, axis)
        residual = residual + difference / geometry.cell_volumes[..., None]
    return residual


def _local_mapped_inviscid_flux(
    dynamics: PreparedFiniteVolumeDynamics,
    left: Array,
    right: Array,
    faces: _AxisFaces,
    axis: int,
    local_args: Any,
    /,
) -> Array:
    discretization = dynamics.discretization
    precision = dynamics.precision
    allow_degenerate = (
        isinstance(discretization, MappedFiniteVolumeDiscretization)
        and discretization.allow_degenerate_faces
    )
    solver = dynamics.method.interface_solver
    if not isinstance(solver, AbstractArbitraryNormalNumericalFluxPlan):
        raise RuntimeError("Mapped distributed FV requires arbitrary-normal flux.")
    left_f = precision.flux(left)
    right_f = precision.flux(right)
    if allow_degenerate:
        nonzero: Array | None = faces.measures > 0.0
        safe_m = jnp.where(nonzero, faces.measures, jnp.ones_like(faces.measures))
        unit_default = jax.nn.one_hot(
            axis, faces.areas.shape[-1], dtype=faces.areas.dtype
        )
        normal = precision.flux(
            jnp.where(nonzero[..., None], faces.areas / safe_m[..., None], unit_default)
        )
    else:
        nonzero = None
        normal = precision.flux(faces.areas / faces.measures[..., None])
    normal_flux = solver.normal_face_flux(
        dynamics.system, left_f, right_f, normal, local_args
    ).normal_flux
    if nonzero is not None:
        normal_flux = jnp.where(
            nonzero[..., None], normal_flux, jnp.zeros_like(normal_flux)
        )
    if dynamics.method.closure is not None:
        context = FaceFluxContext(
            normal,
            precision.flux(faces.measures),
            geometry_id=discretization.prepared_id,
        )
        normal_flux = dynamics.method.closure.apply(
            dynamics.system, left_f, right_f, normal_flux, context, local_args
        )
        if nonzero is not None:
            normal_flux = jnp.where(
                nonzero[..., None], normal_flux, jnp.zeros_like(normal_flux)
            )
    return normal_flux


def _override_prescribed_normal_flux_side(
    dynamics: PreparedFiniteVolumeDynamics,
    local_time: Array,
    local_state: Array,
    flux_arr: Array,
    faces: _AxisFaces,
    axis: int,
    side: str,
    boundary: PrescribedNormalFluxBoundary,
    local_args: Any,
    /,
) -> Array:
    discretization = dynamics.discretization
    allow_degenerate = (
        isinstance(discretization, MappedFiniteVolumeDiscretization)
        and discretization.allow_degenerate_faces
    )
    f_idx = 0 if side == "lower" else flux_arr.shape[axis] - 1
    c_idx = 0 if side == "lower" else local_state.shape[axis] - 1
    sign = -1.0 if side == "lower" else 1.0
    interior = jnp.take(local_state, c_idx, axis=axis)
    coords = jnp.take(faces.centers, f_idx, axis=axis)
    n_out = _local_outward_normal(discretization, faces, axis, side, allow_degenerate)
    outward = boundary.normal_flux(local_time, interior, coords, n_out, local_args)
    idx: list[slice | int] = [slice(None)] * flux_arr.ndim
    idx[axis] = f_idx
    return flux_arr.at[tuple(idx)].set(sign * outward)


def _apply_local_prescribed_normal_flux(
    dynamics: PreparedFiniteVolumeDynamics,
    local_time: Array,
    local_state: Array,
    normal_flux: Array,
    faces: _AxisFaces,
    axis: int,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> Array:
    pair = dynamics.boundaries.pairs[axis]
    if pair is None:
        return normal_flux
    split = mesh_spec.split_factors[axis]
    mesh_axis = mesh_spec.mesh_axis_names[axis]
    for side, boundary in (("lower", pair.lower), ("upper", pair.upper)):
        if not isinstance(boundary, PrescribedNormalFluxBoundary):
            continue
        if split == 1:
            normal_flux = _override_prescribed_normal_flux_side(
                dynamics,
                local_time,
                local_state,
                normal_flux,
                faces,
                axis,
                side,
                boundary,
                local_args,
            )
        else:
            target = 0 if side == "lower" else split - 1
            normal_flux = jax.lax.cond(
                jax.lax.axis_index(mesh_axis) == target,
                lambda flux_arr, _s=side, _b=boundary: (
                    _override_prescribed_normal_flux_side(
                        dynamics,
                        local_time,
                        local_state,
                        flux_arr,
                        faces,
                        axis,
                        _s,
                        _b,
                        local_args,
                    )
                ),
                lambda value: value,
                normal_flux,
            )
    return normal_flux


def _local_axis_inviscid_flux(
    dynamics: PreparedFiniteVolumeDynamics,
    local_time: Array,
    local_state: Array,
    recon_state: Array,
    geometry: _LocalShardGeometry,
    axis: int,
    mesh_spec: _ShardMeshSpec,
    local_args: Any,
    /,
) -> Array:
    discretization = dynamics.discretization
    precision = dynamics.precision
    mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
    depth = dynamics.halo.depth_by_axis[axis]
    faces = _AxisFaces(
        geometry.face_centers[axis],
        geometry.face_measures[axis],
        geometry.face_areas[axis],
    )
    ghosted_vals, _, ghosted_coords, ghosted_widths = _pad_sharded_axis(
        dynamics,
        precision.decision(local_time),
        recon_state,
        geometry.cell_centers,
        geometry.coords[axis],
        geometry.widths[axis],
        faces,
        axis,
        depth,
        mesh_spec,
        (),
        local_args,
    )
    if ghosted_coords is None or ghosted_widths is None:
        raise RuntimeError("Local FV axis reconstruction needs coordinates and widths.")
    left, right = reconstruct_cartesian_ghosted_axis(
        dynamics.method,
        dynamics.system,
        precision,
        ghosted_vals,
        axis,
        reconstruction=dynamics.axis_reconstructions[axis],
        interior_cell_count=local_state.shape[axis],
        ghost_depth=depth,
        periodic=False,
        axis_coordinates=ghosted_coords,
        cell_widths=ghosted_widths,
    )
    if mapped:
        normal_flux = _local_mapped_inviscid_flux(
            dynamics, left, right, faces, axis, local_args
        )
    else:
        normal_flux, _ = evaluate_cartesian_numerical_flux(
            dynamics.method,
            dynamics.system,
            precision,
            left,
            right,
            axis,
            local_args,
            face_measure=faces.measures,
            geometry_id=discretization.prepared_id,
        )
    return _apply_local_prescribed_normal_flux(
        dynamics,
        local_time,
        local_state,
        precision.flux(normal_flux),
        faces,
        axis,
        mesh_spec,
        local_args,
    )


def _has_global_cell_leaf(pytree: Any, global_shape: tuple[int, ...], /) -> bool:
    dynamic, _ = eqx.partition(pytree, eqx.is_array)
    rank = len(global_shape)
    return any(
        isinstance(leaf, Array) and leaf.shape[:rank] == global_shape
        for leaf in jax.tree.leaves(dynamic)
    )


class FiniteVolumeHaloRoute(StrictModule, NonTrainableState):
    axis: int = eqx.field(static=True)
    side: str = eqx.field(static=True)
    mesh_axis: str = eqx.field(static=True)
    neighbor_offset: int = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    periodic: bool = eqx.field(static=True)
    route_id: str = eqx.field(static=True)


class FiniteVolumeShardingReport(StrictModule, NonTrainableState):
    global_shape: tuple[int, ...] = eqx.field(static=True)
    local_shape: tuple[int, ...] = eqx.field(static=True)
    split_factors: tuple[int, ...] = eqx.field(static=True)
    device_count: int = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    report_id: str = eqx.field(static=True)


class FiniteVolumeDecompositionPlan(StrictModule, NonTrainableState):
    """Cartesian named-sharding plan with explicit local extent validation."""

    global_shape: tuple[int, ...] = eqx.field(static=True)
    split_factors: tuple[int, ...] = eqx.field(static=True)
    axis_names: tuple[str, ...] = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    periodic: tuple[bool, ...] = eqx.field(static=True)
    grid_revision: str | None = eqx.field(static=True)
    halo_mode: DistributedHaloMode = eqx.field(static=True)

    def __init__(
        self,
        global_shape: Sequence[int],
        split_factors: Sequence[int],
        axis_names: Sequence[str],
        /,
        *,
        halo_width: int,
        periodic: Sequence[bool] | None = None,
        grid_revision: str | None = None,
        halo_mode: DistributedHaloMode = "shard-map",
    ) -> None:
        shape = tuple(global_shape)
        splits = tuple(split_factors)
        names = tuple(str(value) for value in axis_names)
        width = int(halo_width)
        periodic_ = (True,) * len(shape) if periodic is None else tuple(periodic)
        mode = parse(halo_mode, DistributedHaloMode, "halo_mode")
        if len(periodic_) != len(shape) or any(
            not isinstance(value, (bool, np.bool_)) for value in periodic_
        ):
            raise ValueError("One Boolean periodic flag is required per FV axis.")
        if grid_revision is not None and (
            not isinstance(grid_revision, str) or not grid_revision
        ):
            raise ValueError("FV grid_revision must be a non-empty identity or None.")
        if (
            not shape
            or len(shape) != len(splits)
            or len(shape) != len(names)
            or any(value <= 0 for value in shape + splits)
            or any(not name for name in names)
            or len(set(names)) != len(names)
            or width < 0
        ):
            raise ValueError("Finite-volume decomposition metadata is invalid.")
        if any(size % split for size, split in zip(shape, splits, strict=True)):
            raise ValueError("Global FV shape must divide exactly by split factors.")
        local = tuple(size // split for size, split in zip(shape, splits, strict=True))
        if any(size < max(1, 2 * width) for size in local):
            raise ValueError("Local FV extent is smaller than the required halo reach.")
        self.global_shape = shape
        self.split_factors = splits
        self.axis_names = names
        self.halo_width = width
        self.periodic = tuple(bool(value) for value in periodic_)
        self.grid_revision = grid_revision
        self.halo_mode = mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-volume-decomposition",
                "global_shape": list(shape),
                "split_factors": list(splits),
                "axis_names": list(names),
                "halo_width": width,
                "periodic": list(self.periodic),
                "grid_revision": grid_revision,
                "halo_mode": mode,
            }
        )

    def prepare(
        self,
        devices: Sequence[jax.Device] | None = None,
        /,
        *,
        execution_group: ExecutionGroup | None = None,
    ) -> PreparedFiniteVolumeDecomposition:
        if devices is not None and execution_group is not None:
            raise ValueError("devices and execution_group are mutually exclusive")
        return PreparedFiniteVolumeDecomposition(
            self,
            devices=devices,
            execution_group=execution_group,
        )


class PreparedFiniteVolumeDecomposition(StrictModule, NonTrainableState):
    plan: FiniteVolumeDecompositionPlan
    mesh: Mesh
    cell_sharding: NamedSharding
    local_shape: tuple[int, ...] = eqx.field(static=True)
    mesh_axis_names: tuple[str, ...] = eqx.field(static=True)
    report: FiniteVolumeShardingReport
    halo_routes: tuple[FiniteVolumeHaloRoute, ...]
    execution_group_id: str | None = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: FiniteVolumeDecompositionPlan,
        /,
        *,
        devices: Sequence[jax.Device] | None = None,
        execution_group: ExecutionGroup | None = None,
    ) -> None:
        if execution_group is not None:
            available = tuple(execution_group.devices)
        elif devices is not None:
            available = tuple(devices)
        else:
            available = tuple(jax.devices())
        required = prod(plan.split_factors)
        if execution_group is not None and len(available) != required:
            raise ValueError(
                "FV split factors must consume the complete assigned execution group."
            )
        if len(available) < required:
            raise ValueError(
                f"FV decomposition requires {required} devices, found {len(available)}."
            )
        selected = np.asarray(available[:required], dtype=object).reshape(
            plan.split_factors
        )
        mesh_axis_names = tuple(f"fv_{name}" for name in plan.axis_names)
        mesh = Mesh(selected, mesh_axis_names)
        partition = tuple(
            mesh_axis_names[axis] if split > 1 else None
            for axis, split in enumerate(plan.split_factors)
        ) + (None,)
        sharding = NamedSharding(mesh, PartitionSpec(*partition))
        routes = tuple(
            FiniteVolumeHaloRoute(
                axis=axis,
                side=side,
                mesh_axis=mesh_axis_names[axis],
                neighbor_offset=-1 if side == "lower" else 1,
                halo_width=plan.halo_width,
                periodic=plan.periodic[axis],
                route_id=canonical_fingerprint(
                    {
                        "kind": "finite-volume-halo-route",
                        "plan": plan.plan_id,
                        "axis": axis,
                        "side": side,
                    }
                ),
            )
            for axis, split in enumerate(plan.split_factors)
            if split > 1
            for side in ("lower", "upper")
        )
        local = tuple(
            size // split
            for size, split in zip(plan.global_shape, plan.split_factors, strict=True)
        )
        report_id = canonical_fingerprint(
            {
                "kind": "finite-volume-sharding-report",
                "plan": plan.plan_id,
                "local_shape": list(local),
                "device_count": required,
            }
        )
        report = FiniteVolumeShardingReport(
            global_shape=plan.global_shape,
            local_shape=local,
            split_factors=plan.split_factors,
            device_count=required,
            halo_width=plan.halo_width,
            report_id=report_id,
        )
        self.plan = plan
        self.mesh = mesh
        self.cell_sharding = sharding
        self.local_shape = local
        self.mesh_axis_names = mesh_axis_names
        self.report = report
        self.execution_group_id = (
            None if execution_group is None else execution_group.spec.group_id
        )
        self.halo_routes = routes
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-finite-volume-decomposition",
                "plan": plan.plan_id,
                "execution_group_id": self.execution_group_id,
                "report": report_id,
            }
        )

    def shard_state(self, state: ArrayLike, /) -> Array:
        value = jnp.asarray(state)
        if value.shape[:-1] != self.plan.global_shape:
            raise ValueError("Distributed FV state does not match global shape.")
        return jax.device_put(value, self.cell_sharding)

    def periodic_halo(self, state: Array, axis: int, /) -> Array:
        axis_ = int(axis)
        width = self.plan.halo_width
        if not 0 <= axis_ < len(self.plan.global_shape):
            raise ValueError("Distributed FV halo axis is out of range.")
        if not self.plan.periodic[axis_]:
            raise ValueError("Periodic halo exchange requires a periodic FV axis.")
        if width == 0:
            return state
        lower = jnp.take(
            state,
            jnp.arange(state.shape[axis_] - width, state.shape[axis_]),
            axis=axis_,
        )
        upper = jnp.take(state, jnp.arange(width), axis=axis_)
        return jnp.concatenate((lower, state, upper), axis=axis_)

    def materialize_periodic_halos(self, state: Array, /) -> tuple[Array, ...]:
        return tuple(
            self.periodic_halo(state, axis) for axis in range(len(self.plan.global_shape))
        )

    @checked
    def _validate_dynamics(self, dynamics: PreparedFiniteVolumeDynamics, /) -> None:
        if dynamics.discretization.cell_shape != self.plan.global_shape:
            raise ValueError("Distributed FV dynamics and decomposition shapes differ.")
        if (
            self.plan.grid_revision is not None
            and canonical_fingerprint(
                array_tree_fingerprint(dynamics.discretization.grid)
            )
            != self.plan.grid_revision
        ):
            raise ValueError(
                "Distributed FV dynamics use a stale or different grid revision."
            )
        if (
            tuple(axis.periodic for axis in dynamics.discretization.grid.structured_axes)
            != self.plan.periodic
        ):
            raise ValueError(
                "Distributed FV dynamics and decomposition periodicity differ."
            )

    def _supports_shard_map(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        args: Any,
        /,
    ) -> bool:
        from ...equations._spalart_allmaras import SpalartAllmarasArguments

        match self.plan.halo_mode:
            case "gspmd":
                return False
            case "shard-map":
                pass
            case invalid:
                assert_never(invalid)
        if not isinstance(dynamics.method.interface_solver, AbstractNumericalFluxPlan):
            return False
        if isinstance(dynamics.method.reconstruction, NonuniformWENOReconstructionPlan):
            return False
        discretization = dynamics.discretization
        if isinstance(discretization, MappedFiniteVolumeDiscretization):
            if any(
                self.plan.split_factors[seam.axis] > 1
                or not np.allclose(
                    np.asarray(seam.rotation),
                    np.eye(seam.rotation.shape[0]),
                    atol=seam.tolerance,
                    rtol=0.0,
                )
                for seam in discretization.periodic_seams
            ):
                return False
        if any(
            self.local_shape[axis] < max(depth, 1)
            for axis, depth in enumerate(dynamics.halo.depth_by_axis)
        ):
            return False
        if prod(self.plan.split_factors) > 1:
            if _has_global_cell_leaf(dynamics.system, self.plan.global_shape):
                return False
            args_to_check = (
                args.transport_args
                if isinstance(args, SpalartAllmarasArguments)
                else args
            )
            if _has_global_cell_leaf(args_to_check, self.plan.global_shape):
                return False
        return True

    def resolved_halo_mode(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        args: Any = None,
        /,
    ) -> DistributedHaloMode:
        """Return the concrete execution mode selected for `dynamics` and `args`."""
        self._validate_dynamics(dynamics)
        return "shard-map" if self._supports_shard_map(dynamics, args) else "gspmd"

    def _prepare_shard_map_inputs(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        args: Any,
        /,
    ) -> _PreparedShardInputs:
        from ...equations._spalart_allmaras import SpalartAllmarasArguments

        discretization = dynamics.discretization
        dimension = len(self.plan.global_shape)
        spatial_axes = tuple(
            self.mesh_axis_names[axis] if self.plan.split_factors[axis] > 1 else None
            for axis in range(dimension)
        )
        cell_spec = PartitionSpec(*spatial_axes)
        vec_spec = PartitionSpec(*spatial_axes, None)
        axis_coords = tuple(
            structured_axis.interval_centers
            for structured_axis in discretization.grid.structured_axes
        )
        axis_widths = tuple(
            structured_axis.interval_widths
            for structured_axis in discretization.grid.structured_axes
        )
        axis_specs = tuple(PartitionSpec(spatial_axes[axis]) for axis in range(dimension))
        fm_lower: list[Array] = []
        fc_lower: list[Array] = []
        fa_lower: list[Array] = []
        fm_upper: list[Array | None] = []
        fc_upper: list[Array | None] = []
        fa_upper: list[Array | None] = []
        fm_upper_specs: list[PartitionSpec | None] = []
        vec_upper_specs: list[PartitionSpec | None] = []
        for axis in range(dimension):
            n_axis = self.plan.global_shape[axis]
            low_slice = tuple(
                slice(0, n_axis) if ax == axis else slice(None) for ax in range(dimension)
            )
            fm_lower.append(discretization.face_measures[axis][low_slice])
            fc_lower.append(discretization.face_centers[axis][low_slice])
            fa_lower.append(discretization.face_area_vectors[axis][low_slice])
            if discretization.grid.structured_axes[axis].periodic:
                fm_upper.append(None)
                fc_upper.append(None)
                fa_upper.append(None)
                fm_upper_specs.append(None)
                vec_upper_specs.append(None)
            else:
                up_slice = tuple(
                    slice(n_axis, n_axis + 1) if ax == axis else slice(None)
                    for ax in range(dimension)
                )
                fm_upper.append(discretization.face_measures[axis][up_slice])
                fc_upper.append(discretization.face_centers[axis][up_slice])
                fa_upper.append(discretization.face_area_vectors[axis][up_slice])
                up_spec = PartitionSpec(
                    *(None if ax == axis else spatial_axes[ax] for ax in range(dimension))
                )
                fm_upper_specs.append(up_spec)
                vec_upper_specs.append(PartitionSpec(*up_spec, None))
        dynamic_args, static_args = eqx.partition(args, eqx.is_array)
        if (
            isinstance(args, SpalartAllmarasArguments)
            and args.wall_distance.shape == self.plan.global_shape
        ):
            args_spec = eqx.tree_at(
                lambda item: item.wall_distance,
                jax.tree.map(lambda _: PartitionSpec(), dynamic_args),
                cell_spec,
            )
        else:
            args_spec = jax.tree.map(lambda _: PartitionSpec(), dynamic_args)
        return _PreparedShardInputs(
            cell_spec=cell_spec,
            vec_spec=vec_spec,
            axis_coords=axis_coords,
            axis_widths=axis_widths,
            axis_specs=axis_specs,
            fm_lower=tuple(fm_lower),
            fc_lower=tuple(fc_lower),
            fa_lower=tuple(fa_lower),
            fm_upper=tuple(fm_upper),
            fc_upper=tuple(fc_upper),
            fa_upper=tuple(fa_upper),
            fm_upper_specs=tuple(fm_upper_specs),
            vec_upper_specs=tuple(vec_upper_specs),
            dynamic_args=dynamic_args,
            static_args=static_args,
            args_spec=args_spec,
        )

    def compile_residual(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        time: ArrayLike,
        args: Any = None,
        /,
    ) -> Callable[[Array], Array]:
        self._validate_dynamics(dynamics)
        time_ = jnp.asarray(time)
        if self._supports_shard_map(dynamics, args):
            return jax.jit(
                lambda value: _shard_map_distributed_residual(
                    self, dynamics, time_, value, args
                ),
                in_shardings=self.cell_sharding,
                out_shardings=self.cell_sharding,
            )
        return jax.jit(
            lambda value: dynamics(time_, value, args),
            in_shardings=self.cell_sharding,
            out_shardings=self.cell_sharding,
        )

    def residual(
        self,
        dynamics: PreparedFiniteVolumeDynamics,
        time: ArrayLike,
        state: Array,
        args: Any = None,
        /,
    ) -> Array:
        self._validate_dynamics(dynamics)
        time_ = jnp.asarray(time)
        if self._supports_shard_map(dynamics, args):
            return _shard_map_distributed_residual(self, dynamics, time_, state, args)
        return _distributed_residual(dynamics, time_, state, args)


__all__ = [
    "DistributedHaloMode",
    "FiniteVolumeDecompositionPlan",
    "FiniteVolumeHaloRoute",
    "FiniteVolumeShardingReport",
    "PreparedFiniteVolumeDecomposition",
]
