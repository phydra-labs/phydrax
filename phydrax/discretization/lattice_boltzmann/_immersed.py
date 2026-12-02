#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._discretization import LatticeBoltzmannDiscretization


_ForcingCarry: TypeAlias = tuple[Array, Array, Array, Array]


class ImmersedBoundaryForceLedger(StrictModule):
    """Equal-and-opposite fluid/body load, torque, and work accounting."""

    fluid_force: Array
    body_force: Array
    body_torque: Array
    body_work: Array
    force_balance_residual: Array


class ImmersedBoundaryForcingEvidence(StrictModule):
    """Regularized interpolation, partition, and direct-forcing residuals."""

    interpolated_velocity: Array
    target_velocity: Array
    velocity_residual: Array
    maximum_velocity_residual: Array
    partition_of_unity_residual: Array
    force_balance_residual: Array
    iteration_count: Array
    converged: Array
    successful: Array


class ImmersedBoundaryForcingResult(StrictModule):
    force_density: Array
    marker_force: Array
    marker_acceleration: Array
    ledger: ImmersedBoundaryForceLedger
    evidence: ImmersedBoundaryForcingEvidence


def _immersed_body_reaction(
    centers: Array,
    positions: Array,
    indices: Array,
    marker_force: Array,
    target: Array,
    force_density: Array,
    cell_measure: Array,
    dimension: int,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Reduce the equal-and-opposite marker reaction into body force, torque and work."""
    body_count = centers.shape[0]
    body_force = (
        jnp.zeros((body_count, dimension), dtype=dtype).at[indices].add(-marker_force)
    )
    radius = positions - centers[indices]
    if dimension == 2:
        marker_torque = (
            radius[:, 0] * (-marker_force[:, 1]) - radius[:, 1] * (-marker_force[:, 0])
        )[:, None]
    else:
        negative_force = -marker_force
        marker_torque = jnp.stack(
            (
                radius[:, 1] * negative_force[:, 2] - radius[:, 2] * negative_force[:, 1],
                radius[:, 2] * negative_force[:, 0] - radius[:, 0] * negative_force[:, 2],
                radius[:, 0] * negative_force[:, 1] - radius[:, 1] * negative_force[:, 0],
            ),
            axis=-1,
        )
    body_torque = (
        jnp.zeros(
            (body_count, marker_torque.shape[-1]),
            dtype=dtype,
        )
        .at[indices]
        .add(marker_torque)
    )
    marker_work = -ein.contract("md,md->m", marker_force, target)
    body_work = jnp.zeros((body_count,), dtype=dtype).at[indices].add(marker_work)
    grid_force = jnp.sum(force_density, axis=0) * cell_measure
    force_balance = grid_force + jnp.sum(body_force, axis=0)
    force_balance_residual = jnp.sqrt(jnp.sum(force_balance**2))
    return grid_force, body_force, body_torque, body_work, force_balance_residual


class ImmersedBoundaryForcingPlan(StrictModule, NonTrainableState):
    """Fixed-iteration regularized direct forcing for Lagrangian markers.

    Marker measures convert the interpolated acceleration correction into a total
    marker force. Spreading divides by Cartesian cell measure, so the integrated
    Eulerian force is exactly equal and opposite to the reported body load.
    """

    discretization: LatticeBoltzmannDiscretization
    iteration_count: int = eqx.field(static=True)
    kernel_radius: float = eqx.field(static=True)
    convergence_tolerance: float = eqx.field(static=True)
    stencil_offsets: Array
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        discretization: LatticeBoltzmannDiscretization,
        /,
        *,
        iteration_count: int = 4,
        kernel_radius: float = 2.0,
        convergence_tolerance: float = 1.0e-6,
    ) -> None:
        iterations = int(iteration_count)
        radius = float(kernel_radius)
        tolerance = float(convergence_tolerance)
        if iterations < 1:
            raise ValueError("iteration_count must be positive.")
        if not np.isfinite(radius) or radius <= 1.0:
            raise ValueError("kernel_radius must be finite and greater than one.")
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("convergence_tolerance must be finite and positive.")
        reach = int(np.ceil(radius))
        offset_axes = tuple(
            np.arange(-reach, reach + 1, dtype=np.int32)
            for _ in range(discretization.velocity_set.dimension)
        )
        offset_mesh = np.meshgrid(*offset_axes, indexing="ij")
        stencil_offsets = np.stack(
            tuple(value.reshape((-1,)) for value in offset_mesh),
            axis=-1,
        )
        self.discretization = discretization
        self.iteration_count = iterations
        self.kernel_radius = radius
        self.convergence_tolerance = tolerance
        self.stencil_offsets = jnp.asarray(stencil_offsets)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "immersed-boundary-lattice-boltzmann-forcing",
                "discretization": discretization.prepared_id,
                "iteration_count": iterations,
                "kernel_radius": radius,
                "convergence_tolerance": tolerance,
            }
        )

    def _weights(
        self,
        marker_positions: Array,
        fluid_mask: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        grid = self.discretization.grid
        grid_shape = grid.shape
        cell_size = jnp.asarray(
            self.discretization.cell_size,
            dtype=marker_positions.dtype,
        )
        indices_by_axis: list[Array] = []
        scaled_components = []
        valid = jnp.ones(
            (marker_positions.shape[0], self.stencil_offsets.shape[0]),
            dtype=jnp.bool_,
        )
        for axis, (grid_axis, periodic) in enumerate(
            zip(grid.structured_axes, self.discretization.periodic, strict=True)
        ):
            coordinates = grid_axis.coordinates("interval").astype(marker_positions.dtype)
            base = jnp.searchsorted(
                coordinates,
                marker_positions[:, axis],
                side="left",
            )
            indices = base[:, None] + self.stencil_offsets[None, :, axis]
            if periodic:
                indices = jnp.mod(indices, grid_shape[axis])
            else:
                valid = valid & ((indices >= 0) & (indices < grid_shape[axis]))
                indices = jnp.clip(indices, 0, grid_shape[axis] - 1)
            difference = coordinates[indices] - marker_positions[:, None, axis]
            if periodic:
                length = cell_size * grid_shape[axis]
                difference = difference - jnp.round(difference / length) * length
            indices_by_axis.append(indices)
            scaled_components.append(jnp.abs(difference / cell_size))
        scaled = jnp.stack(tuple(scaled_components), axis=-1)
        kernel = jnp.where(
            scaled < self.kernel_radius,
            0.5
            / self.kernel_radius
            * (1.0 + jnp.cos(jnp.pi * scaled / self.kernel_radius)),
            0.0,
        )
        strides = tuple(
            int(np.prod(grid_shape[axis + 1 :])) for axis in range(len(grid_shape))
        )
        flat_indices = indices_by_axis[0] * strides[0]
        for indices, stride in zip(indices_by_axis[1:], strides[1:], strict=True):
            flat_indices = flat_indices + indices * stride
        flat_mask = fluid_mask.reshape((-1,))
        valid = valid & flat_mask[flat_indices]
        raw = jnp.where(valid, jnp.prod(kernel, axis=-1), 0.0)
        partition = jnp.sum(raw, axis=-1)
        partition = eqx.error_if(
            partition,
            jnp.any(partition <= 0.0),
            "Every immersed marker must overlap at least one active fluid cell.",
        )
        weights = raw / partition[:, None]
        residual = jnp.max(jnp.abs(jnp.sum(weights, axis=-1) - 1.0))
        return flat_indices, weights, residual

    def apply(
        self,
        fluid_velocity: ArrayLike,
        density: ArrayLike,
        marker_positions: ArrayLike,
        target_velocity: ArrayLike,
        marker_measures: ArrayLike,
        time_step: ArrayLike,
        /,
        *,
        fluid_mask: ArrayLike | None = None,
        body_indices: ArrayLike | None = None,
        body_centers: ArrayLike | None = None,
    ) -> ImmersedBoundaryForcingResult:
        dimension = self.discretization.velocity_set.dimension
        grid_shape = self.discretization.grid.shape
        velocity = jnp.asarray(fluid_velocity)
        rho = jnp.asarray(density, dtype=velocity.dtype)
        positions = jnp.asarray(marker_positions, dtype=velocity.dtype)
        target = jnp.asarray(target_velocity, dtype=velocity.dtype)
        measures = jnp.asarray(marker_measures, dtype=velocity.dtype)
        dt = jnp.asarray(time_step, dtype=velocity.dtype)
        if velocity.shape != grid_shape + (dimension,):
            raise ValueError("fluid_velocity must match grid shape and dimension.")
        if rho.shape != grid_shape:
            raise ValueError("density must match grid shape.")
        if positions.ndim != 2 or positions.shape[1] != dimension:
            raise ValueError("marker_positions must have shape (marker, dimension).")
        marker_count = positions.shape[0]
        if marker_count == 0:
            raise ValueError("At least one immersed marker is required.")
        if target.shape != positions.shape or measures.shape != (marker_count,):
            raise ValueError(
                "Marker target velocities and measures have incompatible shapes."
            )
        if fluid_mask is None:
            mask = jnp.ones(grid_shape, dtype=jnp.bool_)
        else:
            mask = jnp.asarray(fluid_mask, dtype=jnp.bool_)
            if mask.shape != grid_shape:
                raise ValueError("fluid_mask must match grid shape.")
        velocity = eqx.error_if(
            velocity,
            jnp.any(~jnp.isfinite(velocity)),
            "fluid_velocity must be finite.",
        )
        rho = eqx.error_if(
            rho,
            jnp.any(mask & (~jnp.isfinite(rho) | (rho <= 0.0))),
            "density must be finite and positive on active fluid cells.",
        )
        positions = eqx.error_if(
            positions,
            jnp.any(~jnp.isfinite(positions)) | jnp.any(~jnp.isfinite(target)),
            "Immersed marker positions and target velocities must be finite.",
        )
        if (body_indices is None) != (body_centers is None):
            raise ValueError("body_indices and body_centers must be supplied together.")
        if body_indices is None:
            indices = jnp.zeros((marker_count,), dtype=jnp.int32)
            centers = jnp.zeros((1, dimension), dtype=velocity.dtype)
        else:
            indices = jnp.asarray(body_indices, dtype=jnp.int32)
            centers = jnp.asarray(body_centers, dtype=velocity.dtype)
            if indices.shape != (marker_count,) or centers.ndim != 2:
                raise ValueError("Body indices or centers have incompatible shapes.")
            if centers.shape[1] != dimension or centers.shape[0] == 0:
                raise ValueError("body_centers must have shape (body, dimension).")
            indices = eqx.error_if(
                indices,
                jnp.any(indices < 0) | jnp.any(indices >= centers.shape[0]),
                "Every marker body index must name a prepared body.",
            )
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt <= 0.0),
            "Immersed-boundary time_step must be finite and positive.",
        )
        measures = eqx.error_if(
            measures,
            jnp.any(~jnp.isfinite(measures)) | jnp.any(measures <= 0.0),
            "marker_measures must be finite and positive.",
        )

        route_indices, weights, partition_residual = self._weights(positions, mask)
        flat_velocity = velocity.reshape((-1, dimension))
        flat_density = rho.reshape((-1,))
        marker_density = jnp.sum(
            weights * flat_density[route_indices],
            axis=-1,
        )
        cell_measure = jnp.asarray(
            self.discretization.cell_size**dimension, dtype=velocity.dtype
        )
        initial_carry = (
            jnp.zeros_like(flat_velocity),
            jnp.zeros_like(target),
            jnp.zeros_like(target),
            flat_velocity,
        )

        def forcing_step(_: int, carry: _ForcingCarry) -> _ForcingCarry:
            force_density_, marker_force_, _previous, corrected_velocity_ = carry
            interpolated_ = jnp.sum(
                weights[..., None] * corrected_velocity_[route_indices],
                axis=1,
            )
            marker_acceleration_ = (target - interpolated_) / dt
            increment = marker_density[:, None] * measures[:, None] * marker_acceleration_
            marker_force_ = marker_force_ + increment
            spread = (
                jnp.zeros_like(flat_velocity)
                .at[route_indices.reshape((-1,))]
                .add(
                    (weights[..., None] * increment[:, None, :]).reshape((-1, dimension))
                )
                / cell_measure
            )
            force_density_ = force_density_ + spread
            corrected_velocity_ = corrected_velocity_ + dt * spread / jnp.maximum(
                flat_density[:, None],
                jnp.finfo(velocity.dtype).tiny,
            )
            return (
                force_density_,
                marker_force_,
                marker_acceleration_,
                corrected_velocity_,
            )

        (
            force_density,
            marker_force,
            marker_acceleration,
            corrected_velocity,
        ) = jax.lax.fori_loop(
            0,
            self.iteration_count,
            forcing_step,
            initial_carry,
        )

        interpolated = jnp.sum(
            weights[..., None] * corrected_velocity[route_indices],
            axis=1,
        )
        velocity_residual = interpolated - target
        maximum_residual = jnp.max(jnp.abs(velocity_residual))
        grid_force, body_force, body_torque, body_work, force_balance_residual = (
            _immersed_body_reaction(
                centers,
                positions,
                indices,
                marker_force,
                target,
                force_density,
                cell_measure,
                dimension,
                velocity.dtype,
            )
        )
        finite = (
            jnp.all(jnp.isfinite(force_density))
            & jnp.all(jnp.isfinite(marker_force))
            & jnp.all(jnp.isfinite(velocity_residual))
        )
        convergence = maximum_residual <= self.convergence_tolerance
        balance_tolerance = (
            128.0
            * jnp.finfo(velocity.dtype).eps
            * jnp.maximum(jnp.sqrt(jnp.sum(grid_force**2)), 1.0)
        )
        successful = finite & (force_balance_residual <= balance_tolerance)
        ledger = ImmersedBoundaryForceLedger(
            grid_force,
            body_force,
            body_torque,
            body_work,
            force_balance_residual,
        )
        evidence = ImmersedBoundaryForcingEvidence(
            interpolated,
            target,
            velocity_residual,
            maximum_residual,
            partition_residual,
            force_balance_residual,
            jnp.asarray(self.iteration_count, dtype=jnp.int32),
            convergence,
            successful,
        )
        return ImmersedBoundaryForcingResult(
            force_density.reshape(grid_shape + (dimension,)),
            marker_force,
            marker_acceleration,
            ledger,
            evidence,
        )


__all__ = [
    "ImmersedBoundaryForceLedger",
    "ImmersedBoundaryForcingEvidence",
    "ImmersedBoundaryForcingPlan",
    "ImmersedBoundaryForcingResult",
]
