#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from enum import StrEnum
from typing import final, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._free_surface import FreeSurfaceState
from ._pairwise import ParticleBox
from ._smoothing import AbstractSPHSmoothingKernel, WendlandC2SPHKernel
from ._wall import PreparedWallParticles


class _ProjectedBoundaryGeometry(Protocol):
    def signed_distance(self, points: Array, /) -> Array: ...

    def boundary_normal(self, points: Array, /) -> Array: ...


class BoundaryFeatureKind(StrEnum):
    SMOOTH_FACE = "smooth-face"
    CONVEX_EDGE = "convex-edge"
    CONCAVE_EDGE = "concave-edge"
    CORNER = "corner"
    THIN_GAP = "thin-gap"
    NON_MANIFOLD = "non-manifold"


def _safe_norm(vectors: Array, /) -> Array:
    sq = jnp.sum(vectors * vectors, axis=-1)
    zero = jnp.asarray(0.0, dtype=sq.dtype)
    one = jnp.asarray(1.0, dtype=sq.dtype)
    return jnp.where(sq > zero, jnp.sqrt(jnp.where(sq > zero, sq, one)), zero)


@final
class BoundaryFeatureState(StrictModule):
    kind_code: Array
    normal_variation: Array
    minimum_separation: Array
    ambiguous: Array


def classify_boundary_features(
    wall: PreparedWallParticles,
    /,
    *,
    edge_angle: float = 0.35,
    corner_angle: float = 0.8,
) -> BoundaryFeatureState:
    def row(index: Array) -> tuple[Array, Array]:
        displacement = wall.positions[index] - wall.positions
        distance = _safe_norm(displacement)
        neighbor = (distance > 0.0) & (distance < 2.5 * wall.quality.minimum_spacing)
        normal_dot = jnp.sum(wall.normals[index] * wall.normals, axis=-1)
        angle = jnp.arccos(jnp.clip(normal_dot, -1.0, 1.0))
        return (
            jnp.max(jnp.where(neighbor, angle, 0.0)),
            jnp.min(jnp.where(distance > 0.0, distance, jnp.inf)),
        )

    count, dimension = wall.positions.shape
    if count == 0:
        raise ValueError(
            "zero-size array to reduction operation max which has no identity"
        )
    # Admit parallel rows within one MiB of conservative pair workspace. Keep
    # every source in each row so distances/angles and reduction order are intact.
    pair_itemsize = np.result_type(
        wall.positions.dtype, wall.normals.dtype, np.float32
    ).itemsize
    row_bytes = count * ((3 * dimension + 4) * pair_itemsize + 2)
    batch_size = max(1, 1_048_576 // max(1, row_bytes))
    indices = jnp.arange(count, dtype=jnp.int32)
    if count <= batch_size:
        variation, minimum = jax.vmap(row)(indices)
    else:
        batch_size = 1 << (batch_size.bit_length() - 1)
        variation, minimum = jax.lax.map(row, indices, batch_size=batch_size)
    kind = jnp.where(
        variation >= corner_angle,
        3,
        jnp.where(variation >= edge_angle, 1, 0),
    ).astype(jnp.int32)
    ambiguous = ~jnp.isfinite(minimum) | (minimum < 0.25 * wall.quality.minimum_spacing)
    return BoundaryFeatureState(kind, variation, minimum, ambiguous)


@final
class WallRelaxationPlan(StrictModule, NonTrainableState):
    iterations: int = eqx.field(static=True)
    step_fraction: float = eqx.field(static=True)
    target_spacing: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        target_spacing: float,
        /,
        *,
        iterations: int = 20,
        step_fraction: float = 0.1,
    ) -> None:
        if target_spacing <= 0.0 or iterations <= 0 or not 0.0 < step_fraction <= 0.5:
            raise ValueError("Wall relaxation parameters are invalid.")
        self.iterations = int(iterations)
        self.step_fraction = float(step_fraction)
        self.target_spacing = float(target_spacing)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "wall-relaxation-plan",
                "iterations": iterations,
                "step_fraction": step_fraction,
                "target_spacing": target_spacing,
            }
        )

    def relax(
        self, geometry: _ProjectedBoundaryGeometry, positions: ArrayLike, /
    ) -> Array:
        initial = jnp.asarray(positions)

        def body(_: Array, current: Array) -> Array:
            displacement = current[:, None, :] - current[None, :, :]
            distance = _safe_norm(displacement)
            mask = (distance > 0.0) & (distance < 1.5 * self.target_spacing)
            direction = displacement / jnp.where(distance > 0.0, distance, 1.0)[..., None]
            strength = jnp.where(
                mask,
                (self.target_spacing - distance) / self.target_spacing,
                0.0,
            )
            update = (
                self.step_fraction
                * self.target_spacing
                * jnp.sum(strength[..., None] * direction, axis=1)
            )
            normal = geometry.boundary_normal(current)
            tangential = update - jnp.sum(update * normal, axis=-1)[:, None] * normal
            candidate = current + tangential
            field = geometry.signed_distance(candidate)
            return candidate - field[:, None] * geometry.boundary_normal(candidate)

        return jax.lax.fori_loop(0, self.iterations, body, initial)


@final
class WallMomentCertification(StrictModule):
    zeroth_moment_error: Array
    first_moment_error: Array
    volume_coefficient_of_variation: Array
    normal_defect: Array
    successful: Array


def certify_wall_moments(
    wall: PreparedWallParticles,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    /,
    *,
    zeroth_tolerance: float = 0.2,
    first_tolerance: float = 0.2,
) -> WallMomentCertification:
    displacement = wall.positions[:, None, :] - wall.positions[None, :, :]
    distance = _safe_norm(displacement)
    weight = kernel.value(distance, smoothing_length)
    zeroth = jnp.sum(wall.volumes[None, :] * weight, axis=1)
    first = jnp.sum(
        wall.volumes[None, :, None] * displacement * weight[..., None], axis=1
    )
    zeroth_error = jnp.max(jnp.abs(zeroth - 1.0))
    first_error = jnp.max(_safe_norm(first)) / smoothing_length
    volume_cv = jnp.std(wall.volumes) / jnp.maximum(jnp.mean(wall.volumes), 1e-14)
    normal_norm = _safe_norm(wall.normals)
    normal_defect = jnp.max(jnp.abs(normal_norm - 1.0))
    successful = (
        (zeroth_error <= zeroth_tolerance)
        & (first_error <= first_tolerance)
        & jnp.all(jnp.isfinite(wall.volumes))
    )
    return WallMomentCertification(
        zeroth_error, first_error, volume_cv, normal_defect, successful
    )


@final
class FreeSurfaceReconstructionPlan(StrictModule, NonTrainableState):
    maximum_fit_residual: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, maximum_fit_residual: float = 0.25, /) -> None:
        if maximum_fit_residual <= 0.0:
            raise ValueError("maximum_fit_residual must be positive.")
        self.maximum_fit_residual = float(maximum_fit_residual)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "free-surface-reconstruction",
                "maximum_fit_residual": maximum_fit_residual,
            }
        )


@final
class FreeSurfaceGeometryState(StrictModule):
    surface_point: Array
    normal: Array
    curvature: Array
    signed_distance: Array
    kernel_volume_fraction: Array
    fit_residual: Array
    confidence: Array
    successful: Array


def reconstruct_free_surface(
    plan: FreeSurfaceReconstructionPlan,
    position: ArrayLike,
    surface: FreeSurfaceState,
    smoothing_length: float,
    /,
    *,
    kernel: AbstractSPHSmoothingKernel | None = None,
    volumes: ArrayLike | None = None,
    box: ParticleBox | None = None,
    minimum_normal_magnitude: float = 1e-6,
) -> FreeSurfaceGeometryState:
    position_ = jnp.asarray(position)
    if position_.ndim != 2:
        raise ValueError("Free-surface positions must have shape (particles, dimension).")
    normal = surface.normal
    signed_distance = smoothing_length * (surface.completeness - 0.5)
    point = position_ - signed_distance[:, None] * normal
    dimension = position_.shape[1]
    kernel_ = WendlandC2SPHKernel(dimension) if kernel is None else kernel
    displacement = position_[:, None, :] - position_[None, :, :]
    if box is not None:
        displacement = box.minimum_image(displacement)
    distance = _safe_norm(displacement)
    support = kernel_.support_radius(smoothing_length)
    if volumes is None:
        weight_matrix = jnp.where(
            distance < support, kernel_.value(distance, smoothing_length), 0.0
        )
        weight_sum = jnp.sum(weight_matrix, axis=1)
        safe_weight_sum = jnp.where(weight_sum > 0.0, weight_sum, 1.0)
        volumes_ = jnp.where(
            weight_sum > 0.0,
            jnp.maximum(surface.completeness, 0.0) / safe_weight_sum,
            0.0,
        )
    else:
        volumes_ = jnp.asarray(volumes, dtype=position_.dtype)
    grad_w = kernel_.gradient(displacement, distance, smoothing_length)
    valid_normal = surface.normal_magnitude > minimum_normal_magnitude
    neighbor_mask = (distance > 0.0) & (distance < support) & valid_normal[None, :]
    normal_diff = normal[:, None, :] - normal[None, :, :]
    # Adami (2010) reproducing-divergence curvature (same-phase phi_ab = +1).
    # Note x_ab . grad_a W_ab = r W'(r) <= 0, so denom_abs = -x_ab . grad_a W_ab >= 0.
    numer = jnp.sum(
        jnp.where(
            neighbor_mask,
            jnp.sum(normal_diff * grad_w, axis=-1) * volumes_[None, :],
            0.0,
        ),
        axis=1,
    )
    denom_abs = jnp.sum(
        jnp.where(
            neighbor_mask,
            -jnp.sum(displacement * grad_w, axis=-1) * volumes_[None, :],
            0.0,
        ),
        axis=1,
    )
    eps = jnp.asarray(1e-12, dtype=position_.dtype)
    kappa = (
        jnp.asarray(dimension, dtype=position_.dtype)
        * (-numer)
        / jnp.maximum(denom_abs, eps)
    )
    curvature = jnp.where(valid_normal & (denom_abs > eps), kappa, 0.0)
    residual = jnp.abs(surface.completeness - 0.5)
    confidence = surface.smooth_weight * jnp.exp(-residual)
    successful = surface.hard_mask & (residual <= plan.maximum_fit_residual)
    return FreeSurfaceGeometryState(
        point,
        normal,
        curvature,
        signed_distance,
        jnp.clip(surface.completeness, 0.0, 1.0),
        residual,
        confidence,
        successful,
    )


@final
class TruncatedKernelMomentState(StrictModule):
    zeroth_fraction: Array
    first_normal_moment: Array
    correction: Array
    successful: Array


def truncated_kernel_moments(
    geometry: FreeSurfaceGeometryState,
    /,
    *,
    minimum_fraction: float = 0.1,
) -> TruncatedKernelMomentState:
    fraction = jnp.clip(geometry.kernel_volume_fraction, minimum_fraction, 1.0)
    first = (1.0 - fraction)[:, None] * geometry.normal
    correction = 1.0 / fraction
    return TruncatedKernelMomentState(
        fraction, first, correction, geometry.successful & jnp.isfinite(correction)
    )


@final
class ContactAnglePlan(StrictModule, NonTrainableState):
    angle: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, angle: float, /) -> None:
        angle_ = float(angle)
        if not 0.0 < angle_ < np.pi:
            raise ValueError("Contact angle must be in (0, pi).")
        self.angle = angle_
        self.plan_id = canonical_fingerprint(
            {"kind": "contact-angle-plan", "angle": angle_}
        )

    def apply(self, interface_normal: ArrayLike, wall_normal: ArrayLike, /) -> Array:
        interface = jnp.asarray(interface_normal)
        wall = jnp.asarray(wall_normal)
        tangent = interface - jnp.sum(interface * wall, axis=-1)[:, None] * wall
        tangent_norm = _safe_norm(tangent)
        zero = jnp.asarray(0.0, dtype=tangent_norm.dtype)
        one = jnp.asarray(1.0, dtype=tangent_norm.dtype)
        tangent = tangent / jnp.where(tangent_norm > zero, tangent_norm, one)[:, None]
        return jnp.cos(self.angle) * wall + jnp.sin(self.angle) * tangent


__all__ = [
    "BoundaryFeatureKind",
    "BoundaryFeatureState",
    "ContactAnglePlan",
    "FreeSurfaceGeometryState",
    "FreeSurfaceReconstructionPlan",
    "TruncatedKernelMomentState",
    "WallMomentCertification",
    "WallRelaxationPlan",
    "certify_wall_moments",
    "classify_boundary_features",
    "reconstruct_free_surface",
    "truncated_kernel_moments",
]
