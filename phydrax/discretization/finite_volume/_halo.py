#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, final, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from .._conservation_boundary import PrescribedNormalFluxBoundary, ReflectiveBoundary
from ._boundary import FiniteVolumeBoundarySet
from ._high_resolution import (
    CharacteristicReconstructionPlan,
    HighResolutionReconstructionPlan,
    NonuniformWENOReconstructionPlan,
)
from ._mapped import MappedFiniteVolumeDiscretization
from ._physical_boundaries import (
    MovingSlipWallBoundary,
    NoSlipAdiabaticWallBoundary,
    NoSlipIsothermalWallBoundary,
    PrescribedHeatFluxWallBoundary,
    SlipWallBoundary,
)
from ._rarefied_wall import MaxwellSmoluchowskiContinuumWallPlan
from ._reconstruction import AbstractFaceReconstructionPlan
from ._structured import FiniteVolumeDiscretization
from ._weno import WENOReconstructionPlan


_NO_SLIP_WALL_BOUNDARY_TYPES = (
    NoSlipAdiabaticWallBoundary,
    NoSlipIsothermalWallBoundary,
    PrescribedHeatFluxWallBoundary,
    MaxwellSmoluchowskiContinuumWallPlan,
)

_PHYSICAL_WALL_BOUNDARY_TYPES = (
    SlipWallBoundary,
    MovingSlipWallBoundary,
    *_NO_SLIP_WALL_BOUNDARY_TYPES,
    ReflectiveBoundary,
)


def _padded_axis_widths(structured_axis: Any, depth: int, /) -> Array:
    widths = structured_axis.interval_widths
    if structured_axis.periodic:
        return jnp.concatenate((widths[-depth:], widths, widths[:depth]))
    return jnp.concatenate((widths[:depth][::-1], widths, widths[-depth:][::-1]))


def _system_momentum_slice(system: Any, /) -> slice | None:
    from ...equations._gas_dynamics import (
        HomogeneousMixtureCompressibleNavierStokesSystem,
        HomogeneousMixtureEulerSystem,
    )
    from ...equations._hyperbolic_systems import (
        CompressibleNavierStokesSystem,
        EulerSystem,
    )
    from ...equations._spalart_allmaras import SpalartAllmarasCompressibleSystem

    if isinstance(
        system,
        (
            EulerSystem,
            CompressibleNavierStokesSystem,
            HomogeneousMixtureEulerSystem,
            HomogeneousMixtureCompressibleNavierStokesSystem,
            SpalartAllmarasCompressibleSystem,
        ),
    ):
        return system.momentum_slice
    return None


@runtime_checkable
class _GasWallBoundaryWrapper(Protocol):
    """Structural protocol for wall wrappers such as SpalartAllmarasWallBoundary."""

    @property
    def gas_boundary(
        self,
    ) -> NoSlipAdiabaticWallBoundary | NoSlipIsothermalWallBoundary: ...


def _is_no_slip_wall_boundary(boundary: Any, /) -> bool:
    if isinstance(boundary, _NO_SLIP_WALL_BOUNDARY_TYPES):
        return True
    if isinstance(boundary, _GasWallBoundaryWrapper):
        return isinstance(boundary.gas_boundary, _NO_SLIP_WALL_BOUNDARY_TYPES)
    return False


def _is_physical_wall_boundary(boundary: Any, /) -> bool:
    if isinstance(boundary, _PHYSICAL_WALL_BOUNDARY_TYPES):
        return True
    return isinstance(boundary, _GasWallBoundaryWrapper) and isinstance(
        boundary.gas_boundary, _PHYSICAL_WALL_BOUNDARY_TYPES
    )


def _is_physical_wall_pair(pair: Any, /) -> bool:
    return pair is not None and (
        _is_physical_wall_boundary(pair.lower) or _is_physical_wall_boundary(pair.upper)
    )


def _full_halo_axis_order(
    discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
    boundaries: FiniteVolumeBoundarySet,
    /,
) -> tuple[int, ...]:
    wall_axes: list[int] = []
    other_bounded_axes: list[int] = []
    periodic_axes: list[int] = []
    for axis, structured_axis in enumerate(discretization.grid.structured_axes):
        if structured_axis.periodic:
            periodic_axes.append(axis)
        elif _is_physical_wall_pair(boundaries.pairs[axis]):
            wall_axes.append(axis)
        else:
            other_bounded_axes.append(axis)
    return tuple(wall_axes + other_bounded_axes + periodic_axes)


def _extend_face_slice_along_padded_axes(
    face_centers: Array,
    outward_normal: Array,
    adjacent_centers: Array,
    axis: int,
    padded_axes: tuple[int, ...],
    depth: int,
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
        f_moved = jnp.moveaxis(extended_centers, face_axis, 0)
        c_moved = jnp.moveaxis(ref_centers, face_axis, 0)
        count = f_moved.shape[0]
        lower_layers: list[Array] = []
        upper_layers: list[Array] = []
        for layer in range(depth):
            lower_mirror = min(layer, count - 1)
            upper_mirror = max(0, count - 1 - layer)
            lower_delta = c_moved[depth - 1 - layer] - c_moved[depth + lower_mirror]
            upper_delta = c_moved[depth + count + layer] - c_moved[depth + upper_mirror]
            lower_layers.append(f_moved[lower_mirror] + lower_delta)
            upper_layers.append(f_moved[upper_mirror] + upper_delta)
        lower_pad = jnp.stack(tuple(reversed(lower_layers)), axis=0)
        upper_pad = jnp.stack(tuple(upper_layers), axis=0)
        extended_centers = jnp.moveaxis(
            jnp.concatenate((lower_pad, f_moved, upper_pad), axis=0),
            0,
            face_axis,
        )
        if extended_normal.ndim > 1:
            n_moved = jnp.moveaxis(extended_normal, face_axis, 0)
            n_lower = jnp.broadcast_to(n_moved[:1], (depth,) + n_moved.shape[1:])
            n_upper = jnp.broadcast_to(n_moved[-1:], (depth,) + n_moved.shape[1:])
            extended_normal = jnp.moveaxis(
                jnp.concatenate((n_lower, n_moved, n_upper), axis=0),
                0,
                face_axis,
            )
    return extended_centers, extended_normal


def reconstruction_ghost_width(reconstruction: Any, /) -> int:
    if isinstance(reconstruction, AbstractFaceReconstructionPlan):
        return reconstruction.ghost_width
    if isinstance(reconstruction, CharacteristicReconstructionPlan):
        return reconstruction.reconstruction.radius
    if isinstance(reconstruction, HighResolutionReconstructionPlan):
        return reconstruction.radius
    if isinstance(reconstruction, NonuniformWENOReconstructionPlan):
        return 3
    if isinstance(reconstruction, WENOReconstructionPlan):
        return (reconstruction.order + 1) // 2
    raise TypeError("Unsupported reconstruction for finite-volume halo planning.")


class FiniteVolumeHaloPlan(StrictModule, NonTrainableState):
    """Symbolic physical/periodic halo requirements for one FV method."""

    discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization
    reconstruction: Any
    boundaries: FiniteVolumeBoundarySet
    depth: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        reconstruction: Any,
        boundaries: FiniteVolumeBoundarySet,
        /,
    ) -> None:
        if not isinstance(
            discretization,
            (FiniteVolumeDiscretization, MappedFiniteVolumeDiscretization),
        ):
            raise TypeError("Halo planning requires finite-volume geometry.")
        if boundaries.axis_names != discretization.grid.axis_names:
            raise ValueError("Halo boundary axes must match finite-volume geometry.")
        depth = reconstruction_ghost_width(reconstruction)
        for axis, count in enumerate(discretization.cell_shape):
            if count < 2 * depth:
                raise ValueError(
                    f"Axis {discretization.grid.axis_names[axis]!r} has {count} cells, "
                    f"but reconstruction halo depth {depth} requires at least {2 * depth}."
                )
            periodic = discretization.grid.structured_axes[axis].periodic
            pair = boundaries.pairs[axis]
            if periodic != (pair is None):
                raise ValueError("Grid periodicity and halo boundary ownership disagree.")
        self.discretization = discretization
        self.reconstruction = reconstruction
        self.boundaries = boundaries
        self.depth = depth
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finite-volume-halo-plan",
                "discretization": discretization.prepared_id,
                "reconstruction": reconstruction.plan_id,
                "boundaries": boundaries.boundary_set_id,
                "depth": depth,
            }
        )

    def prepare(self, /) -> "PreparedFiniteVolumeHaloPlan":
        return PreparedFiniteVolumeHaloPlan(self)


class FiniteVolumeGhostedAxis(StrictModule):
    """One axis-local ghosted state and its physical axis coordinates."""

    values: Array
    physical_centers: Array
    axis_coordinates: Array
    axis: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    interior_slice: slice = eqx.field(static=True)


@final
class FiniteVolumeFullHalo(StrictModule):
    """Multi-axis ghosted state and physical centers including corner ghosts."""

    values: Array
    physical_centers: Array
    depth: int = eqx.field(static=True)
    interior_slices: tuple[slice, ...] = eqx.field(static=True)


class PreparedFiniteVolumeHaloPlan(StrictModule, NonTrainableState):
    """Executable physical/periodic face halo authority."""

    plan: FiniteVolumeHaloPlan
    depth_by_axis: tuple[int, ...] = eqx.field(static=True)
    interior_slices: tuple[slice, ...] = eqx.field(static=True)
    needs_edge_halos: bool = eqx.field(static=True)
    needs_vertex_halos: bool = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: FiniteVolumeHaloPlan, /) -> None:
        dimension = len(plan.discretization.cell_shape)
        depths = (plan.depth,) * dimension
        self.plan = plan
        self.depth_by_axis = depths
        self.interior_slices = tuple(
            slice(depth, depth + count)
            for depth, count in zip(depths, plan.discretization.cell_shape, strict=True)
        )
        self.needs_edge_halos = dimension > 1 and plan.depth > 1
        self.needs_vertex_halos = dimension == 3 and plan.depth > 1
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-finite-volume-halo",
                "plan": plan.plan_id,
                "depths": list(depths),
                "needs_edges": self.needs_edge_halos,
                "needs_vertices": self.needs_vertex_halos,
            }
        )

    def boundary_states(
        self,
        system: Any,
        time: Array,
        state: Array,
        axis: int,
        args: Any = None,
        /,
    ) -> tuple[Array | None, Array | None]:
        axis_ = int(axis)
        discretization = self.plan.discretization
        structured_axis = discretization.grid.structured_axes[axis_]
        if structured_axis.periodic:
            return None, None
        pair = self.plan.boundaries.pairs[axis_]
        if pair is None:
            raise ValueError("Bounded halo axis is missing a boundary pair.")
        lower_interior = jnp.take(state, 0, axis=axis_)
        upper_interior = jnp.take(state, state.shape[axis_] - 1, axis=axis_)
        lower_coordinates = jnp.take(discretization.face_centers[axis_], 0, axis=axis_)
        upper_coordinates = jnp.take(
            discretization.face_centers[axis_],
            discretization.face_layouts[axis_].shape[axis_] - 1,
            axis=axis_,
        )
        lower = (
            lower_interior
            if isinstance(pair.lower, PrescribedNormalFluxBoundary)
            else pair.lower.exterior_state(
                system,
                time,
                lower_interior,
                lower_coordinates,
                discretization.outward_normal(axis_, "lower"),
                axis_,
                args,
            )
        )
        upper = (
            upper_interior
            if isinstance(pair.upper, PrescribedNormalFluxBoundary)
            else pair.upper.exterior_state(
                system,
                time,
                upper_interior,
                upper_coordinates,
                discretization.outward_normal(axis_, "upper"),
                axis_,
                args,
            )
        )
        return lower, upper

    def _pad_periodic_axis_arrays(
        self,
        system: Any,
        moved: Array,
        center_values: Array,
        axis: int,
        depth: int,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        discretization = self.plan.discretization
        structured_axis = discretization.grid.structured_axes[axis]
        centers = structured_axis.interval_centers
        dimension = len(discretization.cell_shape)
        extent = structured_axis.bounds[1] - structured_axis.bounds[0]
        lower = moved[-depth:]
        upper = moved[:depth]
        lower_coordinates = centers[-depth:] - extent
        upper_coordinates = centers[:depth] + extent
        lower_physical = center_values[-depth:]
        upper_physical = center_values[:depth]
        if isinstance(discretization, MappedFiniteVolumeDiscretization):
            matching = tuple(
                seam for seam in discretization.periodic_seams if seam.axis == axis
            )
            if matching:
                seam = matching[0]
                momentum_slice = _system_momentum_slice(system)
                lower = seam.transform_conserved(
                    lower, inverse=True, momentum_slice=momentum_slice
                )
                upper = seam.transform_conserved(upper, momentum_slice=momentum_slice)
                lower_physical = seam.image(lower_physical, inverse=True)
                upper_physical = seam.image(upper_physical)
        else:
            shift = jax.nn.one_hot(axis, dimension, dtype=center_values.dtype) * extent
            lower_physical = lower_physical - shift
            upper_physical = upper_physical + shift
        return (
            lower,
            upper,
            lower_physical,
            upper_physical,
            lower_coordinates,
            upper_coordinates,
        )

    def _pad_bounded_axis_arrays(
        self,
        system: Any,
        time: Array,
        moved: Array,
        center_values: Array,
        axis: int,
        depth: int,
        args: Any,
        padded_axes: tuple[int, ...],
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        discretization = self.plan.discretization
        structured_axis = discretization.grid.structured_axes[axis]
        centers = structured_axis.interval_centers
        pair = self.plan.boundaries.pairs[axis]
        if pair is None:
            raise ValueError("Bounded halo axis is missing a boundary pair.")
        lower_face = jnp.take(discretization.face_centers[axis], 0, axis=axis)
        upper_face = jnp.take(
            discretization.face_centers[axis],
            discretization.face_layouts[axis].shape[axis] - 1,
            axis=axis,
        )
        lower_normal = discretization.outward_normal(axis, "lower")
        upper_normal = discretization.outward_normal(axis, "upper")
        if padded_axes:
            lower_face, lower_normal = _extend_face_slice_along_padded_axes(
                lower_face, lower_normal, center_values[0], axis, padded_axes, depth
            )
            upper_face, upper_normal = _extend_face_slice_along_padded_axes(
                upper_face, upper_normal, center_values[-1], axis, padded_axes, depth
            )
        lower_layers: list[Array] = []
        upper_layers: list[Array] = []
        lower_center_layers: list[Array] = []
        upper_center_layers: list[Array] = []
        for layer in range(depth):
            lower_index = min(layer, moved.shape[0] - 1)
            upper_index = max(0, moved.shape[0] - 1 - layer)
            lower_interior = moved[lower_index]
            upper_interior = moved[upper_index]
            lower_layers.append(
                lower_interior
                if isinstance(pair.lower, PrescribedNormalFluxBoundary)
                else pair.lower.exterior_state(
                    system,
                    time,
                    lower_interior,
                    lower_face,
                    lower_normal,
                    axis,
                    args,
                )
            )
            upper_layers.append(
                upper_interior
                if isinstance(pair.upper, PrescribedNormalFluxBoundary)
                else pair.upper.exterior_state(
                    system,
                    time,
                    upper_interior,
                    upper_face,
                    upper_normal,
                    axis,
                    args,
                )
            )
            lower_center_layers.append(2.0 * lower_face - center_values[lower_index])
            upper_center_layers.append(2.0 * upper_face - center_values[upper_index])
        return (
            jnp.stack(tuple(reversed(lower_layers)), axis=0),
            jnp.stack(tuple(upper_layers), axis=0),
            jnp.stack(tuple(reversed(lower_center_layers)), axis=0),
            jnp.stack(tuple(upper_center_layers), axis=0),
            (2.0 * structured_axis.bounds[0] - centers[:depth])[::-1],
            (2.0 * structured_axis.bounds[1] - centers[-depth:])[::-1],
        )

    def _pad_axis_arrays(
        self,
        system: Any,
        time: Array,
        padded_values: Array,
        padded_centers: Array,
        axis: int,
        depth: int,
        args: Any,
        padded_axes: tuple[int, ...],
        /,
    ) -> tuple[Array, Array, Array]:
        discretization = self.plan.discretization
        moved = jnp.moveaxis(padded_values, axis, 0)
        center_values = jnp.moveaxis(padded_centers, axis, 0)
        structured_axis = discretization.grid.structured_axes[axis]
        if structured_axis.periodic:
            (
                lower,
                upper,
                lower_physical,
                upper_physical,
                lower_coordinates,
                upper_coordinates,
            ) = self._pad_periodic_axis_arrays(system, moved, center_values, axis, depth)
        else:
            (
                lower,
                upper,
                lower_physical,
                upper_physical,
                lower_coordinates,
                upper_coordinates,
            ) = self._pad_bounded_axis_arrays(
                system, time, moved, center_values, axis, depth, args, padded_axes
            )
        ghosted = jnp.concatenate((lower, moved, upper), axis=0)
        coordinates = jnp.concatenate(
            (lower_coordinates, structured_axis.interval_centers, upper_coordinates)
        )
        physical_centers = jnp.concatenate(
            (lower_physical, center_values, upper_physical), axis=0
        )
        return (
            jnp.moveaxis(ghosted, 0, axis),
            jnp.moveaxis(physical_centers, 0, axis),
            coordinates,
        )

    def materialize_axis(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        axis: int,
        args: Any = None,
        /,
        *,
        depth: int | None = None,
    ) -> FiniteVolumeGhostedAxis:
        values = jnp.asarray(state)
        axis_ = int(axis)
        depth_ = self.depth_by_axis[axis_] if depth is None else int(depth)
        if depth_ < 1:
            raise ValueError("Halo depth must be positive.")
        if depth_ > values.shape[axis_]:
            raise ValueError(
                f"Halo depth {depth_} exceeds axis extent {values.shape[axis_]}."
            )
        ghosted, physical_centers, coordinates = self._pad_axis_arrays(
            system,
            time,
            values,
            self.plan.discretization.cell_centers,
            axis_,
            depth_,
            args,
            (),
        )
        return FiniteVolumeGhostedAxis(
            values=ghosted,
            physical_centers=physical_centers,
            axis_coordinates=coordinates,
            axis=axis_,
            depth=depth_,
            interior_slice=slice(depth_, depth_ + values.shape[axis_]),
        )

    def materialize_full(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        args: Any = None,
        /,
        *,
        depth: int = 1,
    ) -> FiniteVolumeFullHalo:
        """Materialize full multi-axis halos including deterministic corner ghosts."""
        values = jnp.asarray(state)
        discretization = self.plan.discretization
        if values.shape[:-1] != discretization.cell_shape:
            raise ValueError(
                f"Full halo state spatial shape {values.shape[:-1]} does not match "
                f"discretization cell_shape {discretization.cell_shape}."
            )
        if depth < 1:
            raise ValueError("Full halo depth must be positive.")
        for axis, count in enumerate(discretization.cell_shape):
            if count < depth:
                raise ValueError(
                    f"Axis {discretization.grid.axis_names[axis]!r} has {count} cells, "
                    f"but full halo depth {depth} requires at least {depth}."
                )
        axis_order = _full_halo_axis_order(discretization, self.plan.boundaries)
        padded_values = values
        padded_centers = discretization.cell_centers
        padded_axes: list[int] = []
        for axis in axis_order:
            padded_values, padded_centers, _ = self._pad_axis_arrays(
                system,
                time,
                padded_values,
                padded_centers,
                axis,
                depth,
                args,
                tuple(padded_axes),
            )
            padded_axes.append(axis)
        interior_slices = tuple(
            slice(depth, depth + count) for count in discretization.cell_shape
        )
        return FiniteVolumeFullHalo(
            values=padded_values,
            physical_centers=padded_centers,
            depth=depth,
            interior_slices=interior_slices,
        )

    def ghosted_axis(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        axis: int,
        args: Any = None,
        /,
    ) -> Array:
        return self.materialize_axis(system, time, state, axis, args).values


__all__ = [
    "FiniteVolumeFullHalo",
    "FiniteVolumeGhostedAxis",
    "FiniteVolumeHaloPlan",
    "PreparedFiniteVolumeHaloPlan",
    "reconstruction_ghost_width",
]
