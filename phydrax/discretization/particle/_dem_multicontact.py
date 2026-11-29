#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState


@final
class DEMMulticontactCorrection(StrictModule):
    gap_correction: Array
    endpoint_deformation: Array
    residual: Array
    regularity_margin: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


class AbstractDEMContactGraphCorrectionPlan(StrictModule, NonTrainableState):
    plan_id: eqx.AbstractVar[str]
    iterations: eqx.AbstractVar[int]
    convergence_tolerance: eqx.AbstractVar[float]

    @abc.abstractmethod
    def evaluate(
        self,
        left_indices: ArrayLike,
        right_indices: ArrayLike,
        contact_points: ArrayLike,
        contact_normals: ArrayLike,
        compressive_force: ArrayLike,
        material_ids: ArrayLike,
        materials: Any,
        valid: ArrayLike,
        /,
    ) -> DEMMulticontactCorrection:
        raise NotImplementedError


@final
class ElasticHalfSpaceMulticontactPlan(AbstractDEMContactGraphCorrectionPlan):
    """Directional Boussinesq-Cerruti elastic half-space multicontact model.

    Implements the Brodu et al. (2015) normal-to-normal surface displacement
    coupling on each sphere: positive ``endpoint_deformation`` represents
    outward radial expansion (e.g., lateral Poisson bulging near 90 degrees or
    opposite-pole push), while negative values represent inward indentation
    adjacent to a nearby compressive contact.
    """

    geometric_prefactor: float = eqx.field(static=True)
    distance_regularization: float = eqx.field(static=True)
    iterations: int = eqx.field(static=True)
    convergence_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        geometric_prefactor: float = 1.0,
        distance_regularization: float = 1.0e-6,
        iterations: int = 2,
        convergence_tolerance: float = 1.0e-6,
        plan_id: str | None = None,
    ) -> None:
        prefactor = float(geometric_prefactor)
        regularization = float(distance_regularization)
        count = int(iterations)
        tolerance = float(convergence_tolerance)
        if (
            not np.isfinite(prefactor)
            or prefactor <= 0.0
            or not np.isfinite(regularization)
            or regularization <= 0.0
            or count <= 0
            or not np.isfinite(tolerance)
            or tolerance <= 0.0
        ):
            raise ValueError("Multicontact controls must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "elastic-half-space-multicontact",
                "geometric_prefactor": prefactor,
                "distance_regularization": regularization,
                "iterations": count,
                "convergence_tolerance": tolerance,
            }
        )
        self.geometric_prefactor = prefactor
        self.distance_regularization = regularization
        self.iterations = count
        self.convergence_tolerance = tolerance
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def evaluate(
        self,
        left_indices: ArrayLike,
        right_indices: ArrayLike,
        contact_points: ArrayLike,
        contact_normals: ArrayLike,
        compressive_force: ArrayLike,
        material_ids: ArrayLike,
        materials: Any,
        valid: ArrayLike,
        /,
    ) -> DEMMulticontactCorrection:
        left = jnp.asarray(left_indices, dtype=jnp.int32)
        right = jnp.asarray(right_indices, dtype=jnp.int32)
        points = jnp.asarray(contact_points)
        normal = jnp.asarray(contact_normals)
        force = jnp.asarray(compressive_force, dtype=points.dtype)
        mask = jnp.asarray(valid, dtype=jnp.bool_)
        if (
            left.shape != right.shape
            or left.ndim != 1
            or points.ndim != 2
            or points.shape[0] != left.shape[0]
            or points.shape[1] not in (2, 3)
            or normal.shape != points.shape
            or force.shape != left.shape
            or mask.shape != left.shape
        ):
            raise ValueError("Multicontact pair data has inconsistent shapes.")
        edge_count = left.shape[0]
        if edge_count == 0:
            empty = jnp.zeros((0,), dtype=points.dtype)
            return DEMMulticontactCorrection(
                empty,
                empty,
                jnp.zeros((), dtype=points.dtype),
                jnp.asarray(jnp.inf, dtype=points.dtype),
                jnp.asarray(True),
                self.plan_id,
            )
        endpoint_owner = jnp.concatenate((left, right))
        endpoint_edge = jnp.concatenate(
            (
                jnp.arange(edge_count, dtype=jnp.int32),
                jnp.arange(edge_count, dtype=jnp.int32),
            )
        )
        endpoint_point = jnp.concatenate((points, points), axis=0)
        # Contact normal points from right toward left; outward unit normals from
        # each grain center toward the contact point are -normal (left) and +normal (right).
        endpoint_normal = jnp.concatenate((-normal, normal), axis=0)
        endpoint_force = jnp.concatenate((force, force))
        endpoint_valid = jnp.concatenate((mask, mask))
        owner_material = jnp.asarray(material_ids, dtype=jnp.int32)[endpoint_owner]
        young = materials.young_modulus[owner_material].astype(points.dtype)
        poisson = materials.poisson_ratio[owner_material].astype(points.dtype)

        def row(index: Array) -> tuple[Array, Array]:
            displacement = endpoint_point[index][None, :] - endpoint_point
            squared_distance = jnp.sum(displacement * displacement, axis=-1)
            nonzero = squared_distance > 0.0
            distance = jnp.where(
                nonzero,
                jnp.sqrt(jnp.where(nonzero, squared_distance, 1.0)),
                0.0,
            )
            safe_distance = jnp.maximum(distance, self.distance_regularization)
            unit_sep = jnp.where(
                nonzero[:, None],
                displacement / jnp.where(nonzero, distance, 1.0)[:, None],
                0.0,
            )
            same_owner = endpoint_owner[index] == endpoint_owner
            distinct_contact = endpoint_edge[index] != endpoint_edge
            active = (
                same_owner & distinct_contact & endpoint_valid[index] & endpoint_valid
            )
            target_normal = endpoint_normal[index]
            source_normal = endpoint_normal
            nk_dot_nc = jnp.sum(source_normal * target_normal[None, :], axis=-1)
            u_dot_nc = jnp.sum(unit_sep * target_normal[None, :], axis=-1)
            u_dot_nk = jnp.sum(unit_sep * source_normal, axis=-1)
            nu = poisson[index]
            prefactor = (
                -self.geometric_prefactor
                * (1.0 + nu)
                / (2.0 * jnp.pi * young[index] * safe_distance)
            )
            leading = (3.0 - 4.0 * nu) * nk_dot_nc + u_dot_nk * u_dot_nc
            # On any convex sphere, u_{k->c} points into the solid so u_dot_nk <= 0
            # and 1 - u_dot_nk >= 1.0. Clamping below 0.5 avoids the unphysical
            # exterior line singularity along u_{k->c} = +n_k cleanly and smoothly.
            divisor = jnp.maximum(1.0 - u_dot_nk, 0.5)
            surface_term = -(1.0 - 2.0 * nu) * (nk_dot_nc - u_dot_nc) / divisor
            kernel = prefactor * (leading + surface_term)
            influence = jnp.where(active, kernel * endpoint_force, 0.0)
            # Keep the complete, left-then-right source axis in each reduction.
            # Only target rows are tiled; summing source tiles would change order.
            return jnp.sum(influence), jnp.min(jnp.where(active, distance, jnp.inf))

        endpoint_count = endpoint_owner.shape[0]
        # Conservative live-array admission: displacement/norm products, scalar
        # pair fields, and masks. One row is the indivisible reduction workspace.
        pair_itemsize = jnp.result_type(points.dtype, normal.dtype).itemsize
        row_bytes = endpoint_count * ((4 * points.shape[1] + 10) * pair_itemsize + 4)
        batch_size = max(1, 1_048_576 // max(1, row_bytes))
        indices = jnp.arange(endpoint_count, dtype=jnp.int32)
        if endpoint_count <= batch_size:
            endpoint_deformation, regularity = jax.vmap(row)(indices)
        else:
            # Binary row batches retain uniform vectorized reduction kernels.
            batch_size = 1 << (batch_size.bit_length() - 1)
            endpoint_deformation, regularity = jax.lax.map(
                row, indices, batch_size=batch_size
            )
        gap_correction = (
            endpoint_deformation[:edge_count] + endpoint_deformation[edge_count:]
        )
        regularity_margin = jnp.min(
            jnp.concatenate(
                (
                    regularity,
                    jnp.asarray([jnp.inf], dtype=points.dtype),
                )
            )
        )
        finite = jnp.all(jnp.isfinite(gap_correction)) & jnp.all(
            jnp.isfinite(endpoint_deformation)
        )
        return DEMMulticontactCorrection(
            gap_correction,
            endpoint_deformation,
            jnp.zeros((), dtype=points.dtype),
            regularity_margin,
            finite,
            self.plan_id,
        )


__all__ = [
    "AbstractDEMContactGraphCorrectionPlan",
    "DEMMulticontactCorrection",
    "ElasticHalfSpaceMulticontactPlan",
]
