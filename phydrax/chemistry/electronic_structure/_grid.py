#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Moving atom-centered radial–Lebedev molecular integration grids."""

from __future__ import annotations

from enum import StrEnum
from math import isfinite

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._polynomial._cubature import lebedev_rule_data
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...atomistic import AtomisticSystemPlan
from ...typing import checked


_MAX_BECKE_PAIRWISE_ELEMENTS = 4_194_304


class AtomicRadialGridKind(StrEnum):
    MURA_KNOWLES = "mura-knowles"
    RATIONAL = "rational"


class AtomicRadialGridPlan(StrictModule, NonTrainableState):
    kind: AtomicRadialGridKind = eqx.field(static=True)
    point_count: int = eqx.field(static=True)
    radial_scale: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        point_count: int = 50,
        /,
        *,
        kind: AtomicRadialGridKind = AtomicRadialGridKind.MURA_KNOWLES,
        radial_scale: float = 1.0,
    ) -> None:
        count = int(point_count)
        scale = float(radial_scale)
        if not isinstance(kind, AtomicRadialGridKind):
            raise TypeError("kind must be AtomicRadialGridKind.")
        if count < 2 or not isfinite(scale) or scale <= 0.0:
            raise ValueError("Radial point count and scale must be positive.")
        self.kind = kind
        self.point_count = count
        self.radial_scale = scale
        self.plan_id = canonical_fingerprint(
            {
                "kind": "atomic-radial-grid-plan",
                "radial_kind": kind.value,
                "point_count": count,
                "radial_scale": scale,
            }
        )

    def rule(self, dtype: DTypeLike = np.float64, /) -> tuple[np.ndarray, np.ndarray]:
        x = (np.arange(self.point_count, dtype=dtype) + 0.5) / self.point_count
        if self.kind is AtomicRadialGridKind.MURA_KNOWLES:
            denominator = np.maximum(1.0 - x**3, np.finfo(dtype).tiny)
            radius = -self.radial_scale * np.log(denominator)
            derivative = 3.0 * self.radial_scale * x**2 / denominator
        else:
            denominator = np.maximum(1.0 - x, np.finfo(dtype).tiny)
            radius = self.radial_scale * x**2 / denominator
            derivative = self.radial_scale * x * (2.0 - x) / denominator**2
        weights = radius**2 * derivative / self.point_count
        return radius, weights


class MolecularGridEvaluation(StrictModule):
    points: Array
    weights: Array
    owner_indices: Array
    partition_sum_residual: Array
    minimum_interatomic_distance: Array
    successful: Array
    prepared_id: str = eqx.field(static=True)


class MolecularDFTGridPlan(StrictModule, NonTrainableState):
    system: AtomisticSystemPlan
    radial: AtomicRadialGridPlan
    angular_degree: int = eqx.field(static=True)
    becke_iterations: int = eqx.field(static=True)
    maximum_points: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        system: AtomisticSystemPlan,
        radial: AtomicRadialGridPlan | None = None,
        /,
        *,
        angular_degree: int = 17,
        becke_iterations: int = 3,
        maximum_points: int = 2_000_000,
    ) -> None:
        radial_ = AtomicRadialGridPlan() if radial is None else radial
        if not isinstance(radial_, AtomicRadialGridPlan):
            raise TypeError("radial must be AtomicRadialGridPlan or None.")
        degree = int(angular_degree)
        iterations = int(becke_iterations)
        capacity = int(maximum_points)
        if degree < 1 or iterations < 1 or iterations > 5 or capacity <= 0:
            raise ValueError(
                "Molecular DFT angular, Becke, or point capacity is invalid."
            )
        angular = lebedev_rule_data(degree)
        active = np.asarray(system.active_mask) & np.asarray(system.element_mask)
        total = (
            int(np.count_nonzero(active)) * radial_.point_count * angular.points.shape[0]
        )
        if total <= 0 or total > capacity:
            raise ValueError("Molecular DFT grid exceeds its fixed point capacity.")
        self.system = system
        self.radial = radial_
        self.angular_degree = degree
        self.becke_iterations = iterations
        self.maximum_points = capacity
        self.plan_id = canonical_fingerprint(
            {
                "kind": "molecular-dft-grid-plan",
                "system": system.system_id,
                "radial": radial_.plan_id,
                "angular_degree": degree,
                "angular_source": angular.source_id,
                "becke_iterations": iterations,
                "maximum_points": capacity,
            }
        )

    def prepare(self) -> PreparedMolecularDFTGrid:
        return PreparedMolecularDFTGrid(self)


class PreparedMolecularDFTGrid(StrictModule, NonTrainableState):
    plan: MolecularDFTGridPlan
    owner_indices: Array
    local_points: Array
    product_weights: Array
    angular_source_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: MolecularDFTGridPlan, /) -> None:
        angular = lebedev_rule_data(plan.angular_degree)
        radial, radial_weights = plan.radial.rule()
        local = (radial[:, None, None] * np.asarray(angular.points)[None, :, :]).reshape(
            (-1, 3)
        )
        weights = (
            radial_weights[:, None] * np.asarray(angular.weights)[None, :]
        ).reshape((-1,))
        active = np.flatnonzero(
            np.asarray(plan.system.active_mask) & np.asarray(plan.system.element_mask)
        )
        self.plan = plan
        self.owner_indices = jnp.repeat(
            jnp.asarray(active, dtype=jnp.int32), local.shape[0]
        )
        self.local_points = jnp.asarray(np.tile(local, (active.size, 1)))
        self.product_weights = jnp.asarray(np.tile(weights, active.size))
        self.angular_source_id = angular.source_id
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-molecular-dft-grid",
                "plan": plan.plan_id,
                "angular_source": angular.source_id,
                "arrays": array_tree_fingerprint(
                    {
                        "owner_indices": np.repeat(active, local.shape[0]),
                        "local_points": np.tile(local, (active.size, 1)),
                        "product_weights": np.tile(weights, active.size),
                    }
                ),
            }
        )

    @staticmethod
    def _switch(value: Array, iterations: int, /) -> Array:
        result = jnp.clip(value, -1.0, 1.0)
        for _ in range(iterations):
            result = 1.5 * result - 0.5 * result**3
        return result

    def evaluate(self, positions: ArrayLike, /) -> MolecularGridEvaluation:
        coordinate = jnp.asarray(positions, dtype=self.local_points.dtype)
        expected = (self.plan.system.particle_ids.shape[0], 3)
        if coordinate.shape != expected:
            raise ValueError(f"DFT geometry must have shape {expected}.")
        active_indices = jnp.asarray(
            np.flatnonzero(
                np.asarray(self.plan.system.active_mask)
                & np.asarray(self.plan.system.element_mask)
            ),
            dtype=jnp.int32,
        )
        centers = coordinate[active_indices]
        points = coordinate[self.owner_indices] + self.local_points
        num_points = points.shape[0]
        num_atoms = centers.shape[0]
        zero = jnp.asarray(0.0, dtype=points.dtype)
        one = jnp.asarray(1.0, dtype=points.dtype)
        diagonal = jnp.eye(num_atoms, dtype=jnp.bool_)
        point_displacement = points[:, None, :] - centers[None, :, :]
        point_sq = jnp.sum(point_displacement**2, axis=2)
        point_zero = point_sq == zero
        distances = jnp.where(
            point_zero, zero, jnp.sqrt(jnp.where(point_zero, one, point_sq))
        )
        center_displacement = centers[:, None, :] - centers[None, :, :]
        center_sq = jnp.sum(center_displacement**2, axis=2)
        safe_distance = jnp.sqrt(jnp.where(diagonal, one, center_sq))
        center_distance = jnp.where(diagonal, zero, safe_distance)
        if num_points * num_atoms * num_atoms <= _MAX_BECKE_PAIRWISE_ELEMENTS:
            mu = (distances[:, :, None] - distances[:, None, :]) / safe_distance[
                None, :, :
            ]
            factors = jnp.where(
                diagonal[None, :, :],
                one,
                0.5 * (1.0 - self._switch(mu, self.plan.becke_iterations)),
            )
            raw = jnp.prod(factors, axis=2)
        else:

            def atom_product(_carry: None, atom_index: Array) -> tuple[None, Array]:
                mu = (distances[:, atom_index][:, None] - distances) / safe_distance[
                    atom_index
                ][None, :]
                factors = jnp.where(
                    diagonal[atom_index][None, :],
                    one,
                    0.5 * (1.0 - self._switch(mu, self.plan.becke_iterations)),
                )
                return None, jnp.prod(factors, axis=1)

            _, raw_transposed = jax.lax.scan(
                atom_product, None, jnp.arange(num_atoms, dtype=jnp.int32)
            )
            raw = raw_transposed.T
        denominator = jnp.sum(raw, axis=1)
        partition = raw / denominator[:, None]
        owner_ordinals = jnp.searchsorted(active_indices, self.owner_indices)
        owner_partition = jnp.take_along_axis(partition, owner_ordinals[:, None], axis=1)[
            :, 0
        ]
        weights = self.product_weights * owner_partition
        off_diagonal = jnp.where(diagonal, jnp.inf, center_distance)
        minimum_distance = jnp.min(off_diagonal, initial=jnp.inf)
        residual = jnp.max(jnp.abs(jnp.sum(partition, axis=1) - 1.0), initial=0.0)
        successful = (
            jnp.all(jnp.isfinite(points))
            & jnp.all(jnp.isfinite(weights))
            & jnp.all(weights >= 0.0)
            & (jnp.sum(weights) > 0.0)
            & jnp.isfinite(residual)
            & (residual <= 1.0e-10)
            & (minimum_distance > 0.0)
        )
        return MolecularGridEvaluation(
            points,
            weights,
            self.owner_indices,
            residual,
            minimum_distance,
            successful,
            self.prepared_id,
        )


__all__ = [
    "AtomicRadialGridKind",
    "AtomicRadialGridPlan",
    "MolecularDFTGridPlan",
    "MolecularGridEvaluation",
    "PreparedMolecularDFTGrid",
]
