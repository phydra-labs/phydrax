#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._cell_polynomial import PreparedCellPolynomialReconstruction
from ._collocated_schemes import (
    _require_real_float,
    cell_limited_gradient as _cell_limited_gradient,
    compute_collocated_face_metrics,
    ddt_flux_correction as _ddt_flux_correction,
    face_flux_courant_number as _face_flux_courant_number,
    gauss_green_gradient as _gauss_green_gradient,
    GradientLimiterKind,
    GradientSchemeKind,
    interpolate_cell_to_face as _interpolate_cell_to_face,
    prepare_cell_face_gather_table,
    prepare_reconstruct_gram_factors,
    reconstruct_cell_vector as _reconstruct_cell_vector,
    TemporalSchemeKind,
)
from ._unstructured import UnstructuredFiniteVolumeDiscretization


@final
class UnstructuredCollocatedOperatorReport(StrictModule):
    minimum_projected_distance: Array
    maximum_projected_distance: Array
    maximum_nonorthogonality_degrees: Array


@final
class PreparedUnstructuredCollocatedOperators(StrictModule, NonTrainableState):
    """Geometry-only collocated divergence, gradient, gauge, and Rhie--Chow actions."""

    discretization: UnstructuredFiniteVolumeDiscretization
    gradient: PreparedCellPolynomialReconstruction
    unit_normals: Array
    projected_distances: Array
    interior_faces: Array
    report: UnstructuredCollocatedOperatorReport
    prepared_id: str = eqx.field(static=True)
    interpolation_weights: Array
    orthogonal_delta_coeffs: Array
    nonorthogonal_correction_vectors: Array
    skewness_vectors: Array
    owner_to_face: Array
    neighbor_to_face: Array
    cell_face_indices: Array
    cell_face_is_owner: Array
    cell_face_valid: Array
    reconstruct_gram_inverse: Array
    nonorthogonality_clamp: float = eqx.field(static=True)
    regularization_tolerance: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        discretization: UnstructuredFiniteVolumeDiscretization,
        gradient: PreparedCellPolynomialReconstruction,
        /,
        *,
        nonorthogonality_clamp: float = 0.05,
        regularization_tolerance: float = 1e-9,
    ) -> None:
        if gradient.basis.degree != 1:
            raise ValueError("Collocated operators require a degree-one gradient.")
        if gradient.discretization.prepared_id != discretization.prepared_id:
            raise ValueError("Collocated gradient belongs to a different geometry.")
        clamp = _require_real_float(nonorthogonality_clamp, "nonorthogonality_clamp")
        reg_tol = _require_real_float(
            regularization_tolerance, "regularization_tolerance"
        )
        (
            interpolation_weights,
            orthogonal_delta_coeffs,
            nonorthogonal_correction_vectors,
            skewness_vectors,
            owner_to_face,
            neighbor_to_face,
        ) = compute_collocated_face_metrics(discretization, nonorthogonality_clamp=clamp)
        (
            cell_face_indices,
            cell_face_is_owner,
            cell_face_valid,
        ) = prepare_cell_face_gather_table(discretization)
        reconstruct_gram_inverse = prepare_reconstruct_gram_factors(
            discretization, regularization_tolerance=reg_tol
        )
        owner = discretization.owner_cells
        neighbor = discretization.neighbor_cells
        interior = neighbor >= 0
        safe_neighbor = jnp.maximum(neighbor, 0)
        normals = discretization.area_vectors / discretization.face_measures[:, None]
        connector = (
            discretization.cell_centers[safe_neighbor]
            - discretization.cell_centers[owner]
        )
        if discretization.periodic_face_translations is not None:
            connector = connector - discretization.periodic_face_translations.astype(
                connector.dtype
            )
        owner_to_face_vec = (
            discretization.face_centers - discretization.cell_centers[owner]
        )
        interior_distance = jnp.sum(connector * normals, axis=-1)
        boundary_distance = 2.0 * jnp.sum(owner_to_face_vec * normals, axis=-1)
        distance = jnp.where(interior, interior_distance, boundary_distance)
        distance = eqx.error_if(
            distance,
            jnp.any(~jnp.isfinite(distance) | (distance <= 0.0)),
            "Collocated operators require positive normal-projected distances.",
        )
        connector_norm = jnp.linalg.norm(connector, axis=-1)
        cosine = jnp.sum(connector * normals, axis=-1) / jnp.where(
            connector_norm > 0.0, connector_norm, 1.0
        )
        angle = jnp.degrees(jnp.arccos(jnp.clip(cosine, 0.0, 1.0)))
        self.discretization = discretization
        self.gradient = gradient
        self.unit_normals = normals
        self.projected_distances = distance
        self.interior_faces = interior
        self.report = UnstructuredCollocatedOperatorReport(
            minimum_projected_distance=jnp.min(distance),
            maximum_projected_distance=jnp.max(distance),
            maximum_nonorthogonality_degrees=jnp.max(jnp.where(interior, angle, 0.0)),
        )
        identity: dict[str, str | float] = {
            "kind": "prepared-unstructured-collocated-operators",
            "geometry": discretization.prepared_id,
            "gradient": gradient.prepared_id,
        }
        if clamp != 0.05:
            identity["nonorthogonality_clamp"] = clamp
        if reg_tol != 1e-9:
            identity["regularization_tolerance"] = reg_tol
        self.prepared_id = canonical_fingerprint(identity)
        self.interpolation_weights = interpolation_weights
        self.orthogonal_delta_coeffs = orthogonal_delta_coeffs
        self.nonorthogonal_correction_vectors = nonorthogonal_correction_vectors
        self.skewness_vectors = skewness_vectors
        self.owner_to_face = owner_to_face
        self.neighbor_to_face = neighbor_to_face
        self.cell_face_indices = cell_face_indices
        self.cell_face_is_owner = cell_face_is_owner
        self.cell_face_valid = cell_face_valid
        self.reconstruct_gram_inverse = reconstruct_gram_inverse
        self.nonorthogonality_clamp = clamp
        self.regularization_tolerance = reg_tol

    def validate_cell_scalar(self, value: ArrayLike, name: str, /) -> Array:
        array = jnp.asarray(value)
        if array.shape != (self.discretization.cell_count,):
            raise ValueError(
                f"{name} must have shape {(self.discretization.cell_count,)}."
            )
        return array

    def validate_cell_velocity(self, velocity: ArrayLike, /) -> Array:
        value = jnp.asarray(velocity)
        shape = (
            self.discretization.cell_count,
            self.discretization.cell_dimension,
        )
        if value.shape != shape:
            raise ValueError(f"Cell velocity must have shape {shape}.")
        return value

    def validate_cell_field(self, value: ArrayLike, name: str, /) -> Array:
        array = jnp.asarray(value)
        if array.ndim < 1 or array.shape[0] != self.discretization.cell_count:
            raise ValueError(
                f"{name} must begin with cell count {self.discretization.cell_count}."
            )
        return array

    def validate_face_scalar(self, value: ArrayLike, name: str, /) -> Array:
        array = jnp.asarray(value)
        shape = (self.discretization.face_measures.size,)
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}.")
        return array

    def gauge_project(self, pressure: ArrayLike, /) -> Array:
        value = self.validate_cell_scalar(pressure, "Pressure")
        volumes = self.discretization.cell_volumes.astype(value.dtype)
        mean = jnp.sum(volumes * value) / jnp.sum(volumes)
        return value - mean

    def cell_gradient(self, pressure: ArrayLike, /) -> Array:
        value = self.validate_cell_scalar(pressure, "Pressure")
        return self.cell_field_gradient(value, "Pressure")

    def cell_field_gradient(self, value: ArrayLike, name: str, /) -> Array:
        field = self.validate_cell_field(value, name)
        if not jnp.issubdtype(field.dtype, jnp.inexact):
            field = field.astype(inexact_result_type(field))
        coefficients = self.gradient.coefficients(field)
        lengths = self.gradient.characteristic_lengths.astype(field.dtype)
        scale_shape = (field.shape[0],) + (1,) * field.ndim
        return coefficients / lengths.reshape(scale_shape)

    def nonorthogonal_face_gradient(self, value: ArrayLike, name: str, /) -> Array:
        """Return over-relaxed face gradients with explicit skew correction."""

        field = self.validate_cell_field(value, name)
        if not jnp.issubdtype(field.dtype, jnp.inexact):
            field = field.astype(inexact_result_type(field))
        cell_gradient = self.cell_field_gradient(field, name)
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        normal = self.unit_normals.astype(field.dtype)
        connector = (
            self.discretization.cell_centers[safe_neighbor]
            - self.discretization.cell_centers[owner]
        ).astype(field.dtype)
        if self.discretization.periodic_face_translations is not None:
            connector = connector - self.discretization.periodic_face_translations.astype(
                field.dtype
            )
        distance = self.projected_distances.astype(field.dtype)
        tangential = connector - distance[:, None] * normal
        owner_gradient = cell_gradient[owner]
        average_gradient = 0.5 * (owner_gradient + cell_gradient[safe_neighbor])
        face_count = average_gradient.shape[0]
        vector_shape = (
            (face_count,)
            + (1,) * (average_gradient.ndim - 2)
            + (self.discretization.cell_dimension,)
        )
        face_shape = (face_count,) + (1,) * (field.ndim - 1)
        tangential_derivative = jnp.sum(
            average_gradient * tangential.reshape(vector_shape),
            axis=-1,
        )
        normal_derivative = (
            field[safe_neighbor] - field[owner] - tangential_derivative
        ) / distance.reshape(face_shape)
        current_normal_derivative = jnp.sum(
            average_gradient * normal.reshape(vector_shape),
            axis=-1,
        )
        corrected = average_gradient + (normal_derivative - current_normal_derivative)[
            ..., None
        ] * normal.reshape(vector_shape)
        interior_shape = (face_count,) + (1,) * (corrected.ndim - 1)
        return jnp.where(
            self.interior_faces.reshape(interior_shape),
            corrected,
            owner_gradient,
        )

    def face_normal_gradient(self, pressure: ArrayLike, /) -> Array:
        value = self.validate_cell_scalar(pressure, "Pressure")
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        distance = self.projected_distances.astype(value.dtype)
        interior_gradient = (value[safe_neighbor] - value[owner]) / distance
        return jnp.where(self.interior_faces, interior_gradient, 0.0)

    def divergence(self, face_normal_velocity: ArrayLike, /) -> Array:
        velocity = self.validate_face_scalar(face_normal_velocity, "Face-normal velocity")
        measures = self.discretization.face_measures.astype(velocity.dtype)
        volumes = self.discretization.cell_volumes.astype(velocity.dtype)
        integrated = velocity * measures
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        divergence = jnp.zeros((self.discretization.cell_count,), dtype=velocity.dtype)
        divergence = divergence.at[owner].add(integrated)
        divergence = divergence.at[safe_neighbor].add(
            jnp.where(self.interior_faces, -integrated, 0.0)
        )
        return divergence / volumes

    def interpolate_normal_velocity(self, velocity: ArrayLike, /) -> Array:
        value = self.validate_cell_velocity(velocity)
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        average = 0.5 * (value[owner] + value[safe_neighbor])
        average = jnp.where(self.interior_faces[:, None], average, value[owner])
        return jnp.sum(average * self.unit_normals.astype(value.dtype), axis=-1)

    def interpolate_inverse_momentum(
        self, inverse_momentum_diagonal: ArrayLike, /
    ) -> Array:
        inverse = self.validate_cell_scalar(
            inverse_momentum_diagonal, "Inverse momentum diagonal"
        )
        inverse = eqx.error_if(
            inverse,
            jnp.any(~jnp.isfinite(inverse) | (inverse <= 0.0)),
            "Inverse momentum diagonal must be positive and finite.",
        )
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        average = 0.5 * (inverse[owner] + inverse[safe_neighbor])
        return jnp.where(self.interior_faces, average, inverse[owner])

    def rhie_chow_face_velocity(
        self,
        velocity: ArrayLike,
        pressure: ArrayLike,
        inverse_momentum_diagonal: ArrayLike,
        /,
    ) -> Array:
        value = self.validate_cell_velocity(velocity)
        pressure_ = self.validate_cell_scalar(pressure, "Pressure")
        face_inverse = self.interpolate_inverse_momentum(inverse_momentum_diagonal)
        owner = self.discretization.owner_cells
        neighbor = self.discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        cell_gradient = self.cell_gradient(pressure_)
        average_gradient = 0.5 * (cell_gradient[owner] + cell_gradient[safe_neighbor])
        interpolated_normal_gradient = jnp.sum(
            average_gradient * self.unit_normals.astype(pressure_.dtype), axis=-1
        )
        two_point_gradient = self.face_normal_gradient(pressure_)
        correction = face_inverse * (two_point_gradient - interpolated_normal_gradient)
        correction = jnp.where(self.interior_faces, correction, 0.0)
        return self.interpolate_normal_velocity(value) - correction

    def laplacian(self, pressure: ArrayLike, /) -> Array:
        return self.divergence(self.face_normal_gradient(pressure))

    def weighted_laplacian(
        self, pressure: ArrayLike, face_inverse_momentum: ArrayLike, /
    ) -> Array:
        inverse = self.validate_face_scalar(
            face_inverse_momentum, "Face inverse momentum"
        )
        inverse = eqx.error_if(
            inverse,
            jnp.any(~jnp.isfinite(inverse) | (inverse <= 0.0)),
            "Face inverse momentum must be positive and finite.",
        )
        return self.divergence(inverse * self.face_normal_gradient(pressure))

    def positive_gauged_weighted_laplacian(
        self, pressure: ArrayLike, face_inverse_momentum: ArrayLike, /
    ) -> Array:
        value = self.validate_cell_scalar(pressure, "Pressure")
        volumes = self.discretization.cell_volumes.astype(value.dtype)
        mean = jnp.sum(volumes * value) / jnp.sum(volumes)
        projected = value - mean
        return -self.weighted_laplacian(projected, face_inverse_momentum) + mean

    def positive_gauged_laplacian(self, pressure: ArrayLike, /) -> Array:
        value = self.validate_cell_scalar(pressure, "Pressure")
        unit_inverse = jnp.ones(
            (self.discretization.face_measures.size,), dtype=value.dtype
        )
        return self.positive_gauged_weighted_laplacian(value, unit_inverse)

    def interpolate_cell_to_face(
        self,
        field: ArrayLike,
        *,
        boundary_values: ArrayLike | None = None,
    ) -> Array:
        return _interpolate_cell_to_face(self, field, boundary_values=boundary_values)

    def interpolate_inverse_momentum_weighted(
        self,
        inverse_diagonal: ArrayLike,
        *,
        boundary_values: ArrayLike | None = None,
    ) -> Array:
        inverse = self.validate_cell_scalar(inverse_diagonal, "Inverse momentum diagonal")
        inverse = eqx.error_if(
            inverse,
            jnp.any(~jnp.isfinite(inverse) | (inverse <= 0.0)),
            "Inverse momentum diagonal must be positive and finite.",
        )
        face_inverse = _interpolate_cell_to_face(
            self, inverse, boundary_values=boundary_values
        )
        return eqx.error_if(
            face_inverse,
            jnp.any(~jnp.isfinite(face_inverse) | (face_inverse <= 0.0)),
            "Face inverse momentum diagonal must be positive and finite.",
        )

    def gauss_green_gradient(
        self,
        field: ArrayLike,
        *,
        boundary_values: ArrayLike | None = None,
        skewness_corrected: bool = False,
    ) -> Array:
        return _gauss_green_gradient(
            self,
            field,
            boundary_values=boundary_values,
            skewness_corrected=skewness_corrected,
        )

    def cell_limited_gradient(
        self,
        field: ArrayLike,
        *,
        base_scheme: GradientSchemeKind = "wlsq",
        limiter: GradientLimiterKind = "barth-jespersen",
        relaxation: float = 1.0,
        venkatakrishnan_k: float = 1.0,
        boundary_values: ArrayLike | None = None,
    ) -> Array:
        return _cell_limited_gradient(
            self,
            field,
            base_scheme=base_scheme,
            limiter=limiter,
            relaxation=relaxation,
            venkatakrishnan_k=venkatakrishnan_k,
            boundary_values=boundary_values,
        )

    def reconstruct_cell_vector(self, face_flux: ArrayLike) -> Array:
        return _reconstruct_cell_vector(self, face_flux)

    def ddt_flux_correction(
        self,
        velocity_old: ArrayLike,
        face_flux_old: ArrayLike,
        dt: ArrayLike,
        *,
        scheme: TemporalSchemeKind = "bdf1",
        velocity_old2: ArrayLike | None = None,
        face_flux_old2: ArrayLike | None = None,
        history_depth: int | ArrayLike = 1,
        zero_boundary_mask: ArrayLike | None = None,
    ) -> Array:
        return _ddt_flux_correction(
            self,
            velocity_old,
            face_flux_old,
            dt,
            scheme=scheme,
            velocity_old2=velocity_old2,
            face_flux_old2=face_flux_old2,
            history_depth=history_depth,
            zero_boundary_mask=zero_boundary_mask,
        )

    def courant_number(
        self, face_flux: ArrayLike, dt: ArrayLike
    ) -> tuple[Array, Array, Array]:
        return _face_flux_courant_number(self, face_flux, dt)


__all__ = [
    "PreparedUnstructuredCollocatedOperators",
    "UnstructuredCollocatedOperatorReport",
]
