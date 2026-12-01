#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from itertools import product
from math import ceil

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from .._tensor_support import PreparedTensorGrid
from ..finite_volume._mac_interface_state import MACFreeSurfaceGeometryState
from ..particle._surface_extraction import (
    ExtractedSurfaceMesh,
    PreparedSparseIsosurfaceExtraction,
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
)
from ..spatial._halo_sparse_blocks import HaloSparseBlockTopologyState


def _central(value: Array, axis: int, spacing: float, periodic: bool) -> Array:
    if periodic:
        return (jnp.roll(value, -1, axis=axis) - jnp.roll(value, 1, axis=axis)) / (
            2.0 * spacing
        )
    forward = jnp.roll(value, -1, axis=axis)
    backward = jnp.roll(value, 1, axis=axis)
    derivative = (forward - backward) / (2.0 * spacing)
    lower: list[slice | int] = [slice(None)] * value.ndim
    upper: list[slice | int] = [slice(None)] * value.ndim
    lower[axis], upper[axis] = 0, value.shape[axis] - 1
    derivative = derivative.at[tuple(lower)].set(
        (jnp.take(value, 1, axis=axis) - jnp.take(value, 0, axis=axis)) / spacing
    )
    derivative = derivative.at[tuple(upper)].set(
        (jnp.take(value, -1, axis=axis) - jnp.take(value, -2, axis=axis)) / spacing
    )
    return derivative


def _forward_neighbor(value: Array, axis: int, periodic: bool) -> Array:
    neighbor = jnp.roll(value, -1, axis=axis)
    if periodic:
        return neighbor
    upper: list[slice | int] = [slice(None)] * value.ndim
    upper[axis] = value.shape[axis] - 1
    return neighbor.at[tuple(upper)].set(value[tuple(upper)])


class ParticleLevelSetPlan(StrictModule, NonTrainableState):
    """Fixed-band union-of-particle-spheres level-set reconstruction."""

    grid: PreparedTensorGrid
    particle_radius: float = eqx.field(static=True)
    narrow_band_cells: int = eqx.field(static=True)
    minimum_ghost_fraction: float = eqx.field(static=True)
    points: Array
    stencil_offsets: Array
    spacing: tuple[float, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: PreparedTensorGrid,
        particle_radius: float,
        /,
        *,
        narrow_band_cells: int = 4,
        minimum_ghost_fraction: float = 1.0e-2,
    ) -> None:
        radius = float(particle_radius)
        band = int(narrow_band_cells)
        minimum = float(minimum_ghost_fraction)
        if radius <= 0.0 or band <= 0 or not 0.0 < minimum <= 1.0:
            raise ValueError("Particle level-set policy is invalid.")
        cells = grid.cells()
        mesh = jnp.meshgrid(*cells.coordinates_by_axis, indexing="ij")
        points = jnp.stack(tuple(value.reshape((-1,)) for value in mesh), axis=-1)
        spacing = tuple(
            float(jnp.min(axis.interval_widths)) for axis in grid.structured_axes
        )
        maximum_spacing = max(spacing)
        support = radius + band * maximum_spacing
        reach = tuple(int(np.ceil(support / value)) + 1 for value in spacing)
        offset_axes = tuple(
            np.arange(-extent, extent + 1, dtype=np.int32) for extent in reach
        )
        offset_mesh = np.meshgrid(*offset_axes, indexing="ij")
        stencil_offsets = np.stack(
            tuple(value.reshape((-1,)) for value in offset_mesh),
            axis=-1,
        )
        self.grid = grid
        self.particle_radius = radius
        self.narrow_band_cells = band
        self.minimum_ghost_fraction = minimum
        self.points = points
        self.stencil_offsets = jnp.asarray(stencil_offsets)
        self.spacing = spacing
        self.plan_id = canonical_fingerprint(
            {
                "kind": "particle-level-set",
                "grid": grid.prepared_id,
                "radius": radius,
                "band": band,
                "stencil_reach": list(reach),
                "minimum_ghost_fraction": minimum,
            }
        )

    def evaluate(
        self, position: ArrayLike, active_mask: ArrayLike, /
    ) -> MACFreeSurfaceGeometryState:
        particles = jnp.asarray(position, dtype=self.points.dtype)
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        if particles.ndim != 2 or particles.shape[1] != len(self.grid.shape):
            raise ValueError("Particle level-set positions have incompatible dimension.")
        if active.shape != (particles.shape[0],):
            raise ValueError("Particle level-set activity must preserve capacity.")
        shape = self.grid.cells().shape
        maximum_spacing = max(self.spacing)
        band_width = self.narrow_band_cells * maximum_spacing
        candidate_indices = []
        candidate_coordinates = []
        route_valid = active[:, None]
        for axis, structured_axis in enumerate(self.grid.structured_axes):
            coordinates = structured_axis.coordinates("interval").astype(particles.dtype)
            base = jnp.searchsorted(coordinates, particles[:, axis], side="left")
            indices = base[:, None] + self.stencil_offsets[None, :, axis]
            if structured_axis.periodic:
                indices = jnp.mod(indices, shape[axis])
            else:
                route_valid = route_valid & ((indices >= 0) & (indices < shape[axis]))
                indices = jnp.clip(indices, 0, shape[axis] - 1)
            coordinate = coordinates[indices]
            delta = coordinate - particles[:, None, axis]
            if structured_axis.periodic:
                length = structured_axis.bounds[1] - structured_axis.bounds[0]
                delta = delta - length * jnp.round(delta / length)
            candidate_indices.append(indices)
            candidate_coordinates.append(delta)
        delta = jnp.stack(tuple(candidate_coordinates), axis=-1)
        distance = jnp.sqrt(jnp.sum(delta * delta, axis=-1)) - self.particle_radius
        route_valid = route_valid & (distance <= band_width)
        strides = tuple(int(np.prod(shape[axis + 1 :])) for axis in range(len(shape)))
        flat_indices = candidate_indices[0] * strides[0]
        for indices, stride in zip(candidate_indices[1:], strides[1:], strict=True):
            flat_indices = flat_indices + indices * stride
        phi_flat = jnp.full((int(np.prod(shape)),), band_width, dtype=particles.dtype)
        phi_flat = phi_flat.at[flat_indices.reshape((-1,))].min(
            jnp.where(route_valid, distance, band_width).reshape((-1,))
        )
        empty = ~jnp.any(active)
        phi_flat = jnp.where(empty, band_width, phi_flat)
        phi = phi_flat.reshape(shape)
        valid_band = jnp.abs(phi) <= band_width
        liquid = phi <= 0.0
        cell_fraction = jnp.clip(0.5 - phi / (2.0 * maximum_spacing), 0.0, 1.0)
        gradients = tuple(
            _central(phi, axis, self.spacing[axis], grid_axis.periodic)
            for axis, grid_axis in enumerate(self.grid.structured_axes)
        )
        gradient = jnp.stack(gradients, axis=-1)
        norm = jnp.sqrt(jnp.sum(gradient * gradient, axis=-1))
        normal = gradient / jnp.maximum(norm[..., None], 1.0e-30)
        curvature = sum(
            (
                _central(normal[..., axis], axis, self.spacing[axis], grid_axis.periodic)
                for axis, grid_axis in enumerate(self.grid.structured_axes)
            ),
            jnp.zeros((), dtype=phi.dtype),
        )
        face_fraction = []
        ghost_fraction = []
        interfaces = []
        clamped = jnp.asarray(0, dtype=jnp.int32)
        minimum_unclamped = jnp.asarray(jnp.inf, dtype=phi.dtype)
        for axis, grid_axis in enumerate(self.grid.structured_axes):
            neighbor_phi = _forward_neighbor(phi, axis, grid_axis.periodic)
            neighbor_fraction = _forward_neighbor(cell_fraction, axis, grid_axis.periodic)
            face_fraction.append(0.5 * (cell_fraction + neighbor_fraction))
            crossing = (phi <= 0.0) != (neighbor_phi <= 0.0)
            raw = jnp.abs(phi) / jnp.maximum(
                jnp.abs(phi) + jnp.abs(neighbor_phi), 1.0e-30
            )
            minimum_unclamped = jnp.minimum(
                minimum_unclamped,
                jnp.min(jnp.where(crossing, raw, jnp.inf)),
            )
            clamped = clamped + jnp.sum(
                crossing & (raw < self.minimum_ghost_fraction), dtype=jnp.int32
            )
            ghost_fraction.append(
                jnp.where(
                    crossing,
                    jnp.maximum(raw, self.minimum_ghost_fraction),
                    1.0,
                )
            )
            interfaces.append(crossing)
        finite = (
            jnp.all(jnp.isfinite(phi))
            & jnp.all(jnp.isfinite(normal))
            & jnp.all(jnp.isfinite(curvature))
        )
        return MACFreeSurfaceGeometryState(
            phi,
            liquid,
            valid_band,
            cell_fraction,
            tuple(face_fraction),
            tuple(ghost_fraction),
            tuple(interfaces),
            normal,
            curvature,
            minimum_unclamped,
            clamped,
            finite,
            finite & ~empty,
            self.plan_id,
        )


def _build_particle_halo_state(
    plan: SparseIsosurfaceExtractionPlan,
    positions: Array,
    active_mask: Array,
    /,
) -> HaloSparseBlockTopologyState:
    """Allocate sparse halo blocks covering every active particle's splat & MC stencil."""
    halo_plan = plan.halo_plan
    dtype = positions.dtype
    lower = halo_plan.domain_lower(dtype=dtype)
    spacing = halo_plan.voxel_spacing(dtype=dtype)
    bx, by, bz = halo_plan.block_shape
    gx, gy, gz = halo_plan.block_grid_shape

    v_ijk = jnp.floor((positions - lower[None, :]) / spacing[None, :]).astype(jnp.int32)
    b_shape = jnp.asarray((bx, by, bz), dtype=jnp.int32)
    p_block = v_ijk // b_shape[None, :]
    # Margin covers particle splatting radius, separable filter passes, and 1-voxel MC cells.
    voxel_margin = plan.splat_half_width + len(plan.filter_ops) + 1
    pad_axes = tuple(
        min(max(1, int(ceil(voxel_margin / b_size))), g_size - 1)
        for b_size, g_size in zip((bx, by, bz), (gx, gy, gz), strict=True)
    )
    offsets = jnp.asarray(
        tuple(product(*(range(-pad, pad + 1) for pad in pad_axes))),
        dtype=jnp.int32,
    )
    cand_blocks = p_block[:, None, :] + offsets[None, :, :]
    in_bounds = (
        active_mask[:, None]
        & (cand_blocks[..., 0] >= jnp.asarray(0, dtype=jnp.int32))
        & (cand_blocks[..., 0] < jnp.asarray(gx, dtype=jnp.int32))
        & (cand_blocks[..., 1] >= jnp.asarray(0, dtype=jnp.int32))
        & (cand_blocks[..., 1] < jnp.asarray(gy, dtype=jnp.int32))
        & (cand_blocks[..., 2] >= jnp.asarray(0, dtype=jnp.int32))
        & (cand_blocks[..., 2] < jnp.asarray(gz, dtype=jnp.int32))
    )
    return halo_plan.build_from_block_coordinates(
        cand_blocks.reshape((-1, 3)),
        in_bounds.reshape((-1,)),
        boundary_mode=plan.boundary_mode,
    )


@checked
def extract_flip_isosurface(
    positions: ArrayLike,
    active_mask: ArrayLike,
    extraction_plan: SparseIsosurfaceExtractionPlan | PreparedSparseIsosurfaceExtraction,
    /,
    *,
    anisotropy_plan: YuTurkAnisotropyPlan | None = None,
    halo_state: HaloSparseBlockTopologyState | None = None,
) -> ExtractedSurfaceMesh:
    """Extract a sparse FLIP free-surface mesh via optional Yu-Turk anisotropy & MC/DC."""
    pos = jnp.asarray(positions)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(
            f"positions must have shape (particle_count, 3); got {pos.shape}."
        )
    if jnp.issubdtype(pos.dtype, jnp.bool_) or jnp.issubdtype(
        pos.dtype, jnp.complexfloating
    ):
        raise TypeError("positions must contain real numerical coordinates.")
    if not jnp.issubdtype(pos.dtype, jnp.floating):
        pos = pos.astype(jnp.float64)
    active = jnp.asarray(active_mask, dtype=jnp.bool_)
    if active.shape != (pos.shape[0],):
        raise ValueError(
            f"active_mask must have shape ({pos.shape[0]},); got {active.shape}."
        )

    if isinstance(extraction_plan, PreparedSparseIsosurfaceExtraction):
        prepared = extraction_plan
        plan = extraction_plan.plan
    else:
        plan = extraction_plan
        prepared = extraction_plan.prepare()

    anisotropy = (
        None
        if anisotropy_plan is None
        else anisotropy_plan.evaluate(pos, active_mask=active)
    )
    splat_positions = pos if anisotropy is None else anisotropy.smoothed_positions
    if halo_state is None:
        resolved_halo = _build_particle_halo_state(plan, splat_positions, active)
    else:
        if halo_state.plan.plan_id != plan.halo_plan.plan_id:
            raise ValueError("halo_state belongs to another HaloSparseBlockTopologyPlan.")
        resolved_halo = halo_state

    mesh, _ = prepared.extract_from_particles(
        resolved_halo,
        splat_positions,
        active_mask=active,
        anisotropy=anisotropy,
    )
    return mesh


__all__ = [
    "MACFreeSurfaceGeometryState",
    "ParticleLevelSetPlan",
    "extract_flip_isosurface",
]
